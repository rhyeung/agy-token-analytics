#!/usr/bin/env python3
"""
Antigravity Token Analytics & Visualisation Dashboard.

A zero-dependency Python CLI tool that parses, aggregates, and caches conversation
transcript logs from ~/.gemini/antigravity-cli/brain/ into a local SQLite database,
and generates a self-contained, terminal dark-mode interactive HTML report with Apache ECharts.
"""

import argparse
import datetime
import http.client
import json
import math
import os
import re
import sqlite3
import sys
import urllib.error
import urllib.request
import webbrowser

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
USD_AUD_FX_URL = "https://api.frankfurter.app/latest?from=USD&to=AUD"

# Strict regex matching base model name and reasoning tier suffix
MODEL_TIER_REGEX = re.compile(r"^(?P<base>.+?)-(?P<tier>high|medium|low)$")

# Deterministic terminal palette
TERMINAL_PALETTE = [
    "#38bdf8",  # Sky / Cyan
    "#34d399",  # Emerald
    "#a78bfa",  # Purple
    "#f59e0b",  # Amber
    "#fb7185",  # Rose
    "#818cf8",  # Indigo
    "#2dd4bf",  # Teal
    "#e879f9",  # Fuchsia
    "#fb923c",  # Orange
    "#60a5fa",  # Blue
]


def normalise_path(path: str) -> str:
    """Expand user tilde first, then resolve absolute path."""
    return os.path.abspath(os.path.expanduser(path))


def format_model_name(raw_name: str | None) -> tuple[str, str]:
    """
    Parse a raw model string into a clean model title and reasoning tier.
    Returns (clean_model_title, reasoning_tier).
    """
    if not raw_name:
        return ("Unknown", "default")

    match = MODEL_TIER_REGEX.match(raw_name)
    if match:
        base = match.group("base")
        tier = match.group("tier").lower()
    else:
        base = raw_name
        tier = "default"

    # Clean and title-case known patterns
    clean = base.replace("-", " ").replace("_", " ")
    parts = clean.split()
    formatted_parts = []
    for p in parts:
        lower = p.lower()
        if lower in ("gpt", "gemini", "claude", "llm", "ai"):
            formatted_parts.append(p.upper() if lower in ("gpt", "llm", "ai") else p.capitalize())
        elif re.match(r"^\d+(\.\d+)?$", p):
            formatted_parts.append(p)
        else:
            formatted_parts.append(p.capitalize())
    clean_title = " ".join(formatted_parts)
    return (clean_title, tier)


def parse_timestamp_local(iso_str: str | None) -> tuple[str, int]:
    """
    Convert an ISO 8601 UTC timestamp string to local date (YYYY-MM-DD) and hour (0-23).
    Attaches UTC timezone if string is naive.
    """
    if not iso_str:
        now = datetime.datetime.now().astimezone()
        return (now.strftime("%Y-%m-%d"), now.hour)

    clean_iso = iso_str.strip()
    if clean_iso.endswith("Z"):
        clean_iso = clean_iso[:-1] + "+00:00"

    try:
        dt = datetime.datetime.fromisoformat(clean_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
    except Exception:
        now = datetime.datetime.now().astimezone()
        return (now.strftime("%Y-%m-%d"), now.hour)

    local_dt = dt.astimezone()
    return (local_dt.strftime("%Y-%m-%d"), local_dt.hour)


def init_db(cache_path: str, rebuild: bool = False) -> sqlite3.Connection:
    """
    Initialise the SQLite cache database with PRAGMA foreign_keys = ON.
    If rebuild=True, execute atomic purge of file_meta (cascades into file_aggregates).
    """
    if dir_name := os.path.dirname(cache_path):
        os.makedirs(dir_name, exist_ok=True)

    conn = sqlite3.connect(cache_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS file_meta (
                file_path TEXT PRIMARY KEY,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                processed_at TEXT NOT NULL
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS file_aggregates (
                file_path TEXT NOT NULL,
                date TEXT NOT NULL,
                hour INTEGER NOT NULL,
                model TEXT NOT NULL,
                reasoning_tier TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                cache_read_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                turns INTEGER NOT NULL,
                FOREIGN KEY(file_path) REFERENCES file_meta(file_path) ON DELETE CASCADE
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_file_aggregates_date ON file_aggregates(date);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_file_aggregates_file_path ON file_aggregates(file_path);")

        if rebuild:
            conn.execute("DELETE FROM file_meta;")

    return conn


def discover_transcript_files(brain_dir: str) -> list[str]:
    """
    Discover all transcript.jsonl files under brain_dir, gracefully catching
    PermissionError and OSError.
    """
    files: list[str] = []
    if not os.path.exists(brain_dir):
        return files

    try:
        for root, dirs, fnames in os.walk(brain_dir):
            if "transcript.jsonl" in fnames:
                p = os.path.join(root, "transcript.jsonl")
                files.append(p)
    except (PermissionError, OSError) as e:
        sys.stderr.write(f"Warning: Directory discovery error at {brain_dir}: {e}\n")

    return sorted(files)


def parse_transcript_file(file_path: str) -> list[dict]:
    """
    Stream a transcript.jsonl line-by-line, extracting valid MODEL interaction turns.
    Returns aggregated records for this file.
    """
    file_records: dict[tuple[str, int, str, str], dict] = {}

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                line_str = line.strip()
                if not line_str or ('"source":"MODEL"' not in line_str and '"source": "MODEL"' not in line_str):
                    continue

                try:
                    data = json.loads(line_str)
                except Exception:
                    continue

                if not isinstance(data, dict):
                    continue

                if data.get("source") != "MODEL" or data.get("status") != "DONE":
                    continue

                in_tok = data.get("input_tokens")
                cached_tok = data.get("cache_read_tokens")
                out_tok = data.get("output_tokens")

                # Skip records completely lacking token counts
                if in_tok is None and cached_tok is None and out_tok is None:
                    continue

                try:
                    input_tokens = int(in_tok or 0)
                    cache_read_tokens = int(cached_tok or 0)
                    output_tokens = int(out_tok or 0)
                except (ValueError, TypeError):
                    continue

                total_tokens = input_tokens + cache_read_tokens + output_tokens

                model_name, reasoning_tier = format_model_name(data.get("model"))
                date_str, hour_int = parse_timestamp_local(data.get("created_at"))

                key = (date_str, hour_int, model_name, reasoning_tier)
                if key not in file_records:
                    file_records[key] = {
                        "file_path": file_path,
                        "date": date_str,
                        "hour": hour_int,
                        "model": model_name,
                        "reasoning_tier": reasoning_tier,
                        "input_tokens": 0,
                        "cache_read_tokens": 0,
                        "output_tokens": 0,
                        "total_tokens": 0,
                        "turns": 0,
                    }

                rec = file_records[key]
                rec["input_tokens"] += input_tokens
                rec["cache_read_tokens"] += cache_read_tokens
                rec["output_tokens"] += output_tokens
                rec["total_tokens"] += total_tokens
                rec["turns"] += 1
    except (PermissionError, OSError) as e:
        sys.stderr.write(f"Warning: Could not read {file_path}: {e}\n")

    return list(file_records.values())


def sync_transcripts_to_db(conn: sqlite3.Connection, brain_dir: str) -> None:
    """
    Synchronise disk transcripts into SQLite:
    - Incremental mtime & size checks.
    - Atomic replacement for modified files.
    - Symmetric orphan pruning for deleted files.
    """
    disk_files = discover_transcript_files(brain_dir)
    disk_file_set = set(disk_files)

    with conn:
        # 1. Symmetric orphan pruning
        cur = conn.cursor()
        cur.execute("SELECT file_path FROM file_meta;")
        cached_files = {row[0] for row in cur.fetchall()}
        orphans = cached_files - disk_file_set
        if orphans:
            cur.executemany("DELETE FROM file_meta WHERE file_path = ?;", [(p,) for p in orphans])

        # 2. Check each disk file
        files_to_process: list[tuple[str, float, int]] = []
        for fpath in disk_files:
            try:
                st = os.stat(fpath)
                mtime = st.st_mtime
                size = st.st_size
            except (PermissionError, OSError) as e:
                sys.stderr.write(f"Warning: Cannot stat {fpath}: {e}\n")
                continue

            cur.execute("SELECT mtime, size FROM file_meta WHERE file_path = ?;", (fpath,))
            row = cur.fetchone()
            if row is None or row[0] != mtime or row[1] != size:
                files_to_process.append((fpath, mtime, size))

        # 3. Process modified or new files
        now_iso = datetime.datetime.now().astimezone().isoformat()
        for fpath, mtime, size in files_to_process:
            records = parse_transcript_file(fpath)

            # Delete prior record (cascades into file_aggregates)
            cur.execute("DELETE FROM file_meta WHERE file_path = ?;", (fpath,))
            cur.execute(
                "INSERT INTO file_meta (file_path, mtime, size, processed_at) VALUES (?, ?, ?, ?);",
                (fpath, mtime, size, now_iso),
            )

            if records:
                cur.executemany(
                    """
                    INSERT INTO file_aggregates (
                        file_path, date, hour, model, reasoning_tier,
                        input_tokens, cache_read_tokens, output_tokens, total_tokens, turns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            r["file_path"],
                            r["date"],
                            r["hour"],
                            r["model"],
                            r["reasoning_tier"],
                            r["input_tokens"],
                            r["cache_read_tokens"],
                            r["output_tokens"],
                            r["total_tokens"],
                            r["turns"],
                        )
                        for r in records
                    ],
                )


def query_analytics_data(conn: sqlite3.Connection) -> dict:
    """
    Query SQLite and format pre-aggregated payload:
    - daily: { date: { series_key: { input_tokens, cache_read_tokens, output_tokens, total_tokens, turns } } }
    - hourly: { date: { "HH": { series_key: { input_tokens, cache_read_tokens, output_tokens, total_tokens, turns } } } }
    - models: [ { "key": str, "model": str, "tier": str, "color": str } ]
    """
    cur = conn.cursor()
    cur.execute("""
        SELECT date, hour, model, reasoning_tier,
               SUM(input_tokens), SUM(cache_read_tokens), SUM(output_tokens), SUM(total_tokens), SUM(turns)
        FROM file_aggregates
        GROUP BY date, hour, model, reasoning_tier
        ORDER BY date ASC, hour ASC;
    """)
    rows = cur.fetchall()

    daily_map: dict[str, dict[str, dict[str, int]]] = {}
    hourly_map: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    detected_models_set: set[tuple[str, str]] = set()

    for date_str, hour_int, model, tier, inp, cached, out, tot, trn in rows:
        detected_models_set.add((model, tier))
        series_key = f"{model} ({tier})" if tier != "default" else model
        hour_key = f"{hour_int:02d}"

        # Populate daily
        if date_str not in daily_map:
            daily_map[date_str] = {}
        if series_key not in daily_map[date_str]:
            daily_map[date_str][series_key] = {
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "turns": 0,
            }
        d_rec = daily_map[date_str][series_key]
        d_rec["input_tokens"] += int(inp or 0)
        d_rec["cache_read_tokens"] += int(cached or 0)
        d_rec["output_tokens"] += int(out or 0)
        d_rec["total_tokens"] += int(tot or 0)
        d_rec["turns"] += int(trn or 0)

        # Populate hourly with dense 24-hour pre-initialisation
        if date_str not in hourly_map:
            hourly_map[date_str] = {f"{h:02d}": {} for h in range(24)}
        if series_key not in hourly_map[date_str][hour_key]:
            hourly_map[date_str][hour_key][series_key] = {
                "input_tokens": 0,
                "cache_read_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "turns": 0,
            }
        h_rec = hourly_map[date_str][hour_key][series_key]
        h_rec["input_tokens"] += int(inp or 0)
        h_rec["cache_read_tokens"] += int(cached or 0)
        h_rec["output_tokens"] += int(out or 0)
        h_rec["total_tokens"] += int(tot or 0)
        h_rec["turns"] += int(trn or 0)

    # Sort models deterministically
    sorted_pairs = sorted(list(detected_models_set), key=lambda x: (x[0], x[1]))
    models_list = []
    for idx, (m, t) in enumerate(sorted_pairs):
        s_key = f"{m} ({t})" if t != "default" else m
        color = TERMINAL_PALETTE[idx % len(TERMINAL_PALETTE)]
        models_list.append({"key": s_key, "model": m, "tier": t, "color": color})

    return {
        "daily": daily_map,
        "hourly": hourly_map,
        "models": models_list,
        "generated_at": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def _parse_non_negative_rate(val: object) -> str | None:
    """Parse a pricing value as a finite non-negative float string, rejecting bools and negatives."""
    if isinstance(val, bool) or not isinstance(val, (str, int, float)):
        return None
    try:
        num = float(val)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(num) or num < 0:
        return None
    return val.strip() if isinstance(val, str) else str(num)


def fetch_openrouter_models(timeout: float = 10.0) -> list[dict]:
    """
    Fetch OpenRouter's public model catalog and pricing.
    Returns a sanitised list of {id, name, context_length, pricing} dicts,
    or [] on any network, HTTP, or JSON parsing failure.
    """
    req = urllib.request.Request(
        OPENROUTER_MODELS_URL,
        headers={"User-Agent": "antigravity-token-analytics/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, json.JSONDecodeError, ValueError, OSError) as e:
        sys.stderr.write(f"Warning: Could not fetch OpenRouter models: {e}\n")
        return []

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        sys.stderr.write("Warning: Unexpected OpenRouter response shape (missing 'data' list).\n")
        return []

    models: list[dict] = []
    for item in payload["data"]:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        model_id = model_id.strip()

        raw_name = item.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else model_id

        pricing = item.get("pricing")
        if not isinstance(pricing, dict):
            continue
        prompt_rate = _parse_non_negative_rate(pricing.get("prompt"))
        completion_rate = _parse_non_negative_rate(pricing.get("completion"))
        if prompt_rate is None or completion_rate is None:
            continue

        clean_pricing: dict[str, str] = {
            "prompt": prompt_rate,
            "completion": completion_rate,
        }
        cache_rate = _parse_non_negative_rate(pricing.get("input_cache_read"))
        if cache_rate is not None:
            clean_pricing["input_cache_read"] = cache_rate

        ctx = item.get("context_length")
        context_length = ctx if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0 else None

        models.append({
            "id": model_id,
            "name": name,
            "context_length": context_length,
            "pricing": clean_pricing,
        })

    return models


def fetch_usd_aud_rate(timeout: float = 5.0) -> float | None:
    """
    Fetch the current USD -> AUD exchange rate from Frankfurter.
    Returns a positive finite float, or None on network/HTTP/JSON/schema errors.
    """
    req = urllib.request.Request(
        USD_AUD_FX_URL,
        headers={"User-Agent": "antigravity-token-analytics/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, json.JSONDecodeError, ValueError, OSError) as e:
        sys.stderr.write(f"Warning: Could not fetch USD->AUD FX rate: {e}\n")
        return None

    if not isinstance(payload, dict) or not isinstance(payload.get("rates"), dict):
        sys.stderr.write("Warning: Unexpected FX response shape (missing 'rates' dict).\n")
        return None

    aud_raw = payload["rates"].get("AUD")
    if isinstance(aud_raw, bool) or not isinstance(aud_raw, (str, int, float)):
        return None
    try:
        rate = float(aud_raw)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(rate) or rate <= 0:
        return None
    return rate


def generate_html_report(data: dict, output_path: str) -> None:
    """Generate self-contained HTML report with embedded Apache ECharts and dark terminal styling."""
    if dir_name := os.path.dirname(output_path):
        os.makedirs(dir_name, exist_ok=True)
    or_models = data.get("openrouter_models")
    raw_fx = data.get("fx_rates")
    clean_aud = None
    if isinstance(raw_fx, dict):
        aud_val = raw_fx.get("AUD")
        if not isinstance(aud_val, bool) and isinstance(aud_val, (str, int, float)):
            try:
                parsed_aud = float(aud_val)
                if math.isfinite(parsed_aud) and parsed_aud > 0:
                    clean_aud = parsed_aud
            except (ValueError, TypeError):
                clean_aud = None
    payload = {
        **data,
        "openrouter_models": or_models if isinstance(or_models, list) else [],
        "fx_rates": {"USD": 1.0, "AUD": clean_aud},
    }
    json_data_str = json.dumps(payload).replace("<", "\\u003c")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Antigravity // Token Analytics</title>
  <!-- Apache ECharts via CDN -->
  <script src="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"></script>
  <style>
    :root {{
      --bg: #090d16;
      --card-bg: #111827;
      --border: #1f2937;
      --border-focus: #374151;
      --text: #f3f4f6;
      --text-muted: #9ca3af;
      --text-dim: #6b7280;
      --cyan: #38bdf8;
      --emerald: #34d399;
      --amber: #f59e0b;
      --purple: #a78bfa;
      --rose: #fb7185;
      --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
    }}
    * {{
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }}
    html, body {{
      height: 100%;
      background-color: var(--bg);
      color: var(--text);
      font-family: var(--font-mono);
      font-size: 12px;
      line-height: 1.4;
    }}
    a {{
      color: var(--cyan);
      text-decoration: none;
    }}
    .container {{
      width: 100%;
      height: 100vh;
      padding: 12px 16px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      overflow: hidden;
    }}
    /* Top Header Bar */
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      padding: 8px 14px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      gap: 10px;
      flex-shrink: 0;
    }}
    .logo-area {{
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .logo-tag {{
      background: rgba(56, 189, 248, 0.12);
      color: var(--cyan);
      border: 1px solid rgba(56, 189, 248, 0.3);
      padding: 2px 7px;
      border-radius: 4px;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 0.5px;
    }}
    .logo-title {{
      font-size: 14px;
      font-weight: 700;
      letter-spacing: -0.2px;
      color: #fff;
    }}
    .nav-controls {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }}
    .btn {{
      background: #1f2937;
      color: var(--text);
      border: 1px solid var(--border-focus);
      padding: 4px 9px;
      border-radius: 5px;
      font-family: inherit;
      font-size: 11px;
      cursor: pointer;
      transition: all 0.15s ease;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .btn:hover {{
      background: #374151;
      border-color: var(--cyan);
    }}
    .btn-active {{
      background: rgba(56, 189, 248, 0.15);
      border-color: var(--cyan);
      color: var(--cyan);
    }}
    input[type="date"], .search-input, .model-select {{
      background: #1f2937;
      border: 1px solid var(--border-focus);
      color: var(--text);
      padding: 4px 8px;
      border-radius: 5px;
      font-family: inherit;
      font-size: 11px;
      outline: none;
    }}
    input[type="date"]:focus, .search-input:focus, .model-select:focus {{
      border-color: var(--cyan);
    }}
    /* Slim Top KPI Strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: 1.15fr repeat(5, 1fr);
      gap: 10px;
      flex-shrink: 0;
    }}
    .kpi-card {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 8px 12px;
      display: flex;
      flex-direction: column;
      justify-content: center;
      gap: 2px;
      position: relative;
      overflow: hidden;
    }}
    .kpi-card.active-day-card {{
      border-left: 3px solid var(--cyan);
      background: rgba(31, 41, 55, 0.45);
    }}
    .kpi-title {{
      font-size: 10px;
      text-transform: uppercase;
      letter-spacing: 0.5px;
      color: var(--text-muted);
    }}
    .kpi-val {{
      font-size: 17px;
      font-weight: 700;
      color: #fff;
    }}
    .kpi-sub {{
      font-size: 10px;
      color: var(--text-dim);
    }}
    /* Main Symmetric 2-Column Workspace */
    .workspace {{
      flex: 1;
      min-height: 0;
      display: grid;
      grid-template-columns: 360px 1fr;
      gap: 12px;
      align-items: stretch;
    }}
    .left-rail {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 0;
      height: 100%;
      overflow-y: auto;
    }}
    .right-stage {{
      display: flex;
      flex-direction: column;
      gap: 10px;
      min-height: 0;
      height: 100%;
    }}
    .panel {{
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      display: flex;
      flex-direction: column;
    }}
    .panel-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      flex-shrink: 0;
    }}
    .panel-title {{
      font-size: 11px;
      font-weight: 700;
      color: var(--text-muted);
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }}
    /* Compact Month Calendar */
    .cal-month-title {{
      font-size: 13px;
      font-weight: 700;
      color: var(--text);
    }}
    .cal-grid {{
      display: grid;
      grid-template-columns: repeat(7, 1fr);
      gap: 4px;
    }}
    .cal-day-name {{
      text-align: center;
      font-size: 10px;
      color: var(--text-dim);
      font-weight: 600;
      padding-bottom: 2px;
    }}
    .cal-cell {{
      height: 36px;
      border-radius: 5px;
      border: 1px solid var(--border);
      background: #131b2e;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      align-items: center;
      padding: 3px 2px;
      cursor: pointer;
      transition: all 0.12s ease;
    }}
    .cal-cell:hover {{
      border-color: var(--cyan);
      transform: translateY(-1px);
    }}
    .cal-cell.empty {{
      background: transparent;
      border-color: transparent;
      cursor: default;
    }}
    .cal-cell.empty:hover {{
      transform: none;
    }}
    .cal-cell.has-data {{
      background: rgba(56, 189, 248, 0.08);
      border-color: rgba(56, 189, 248, 0.25);
    }}
    .cal-cell.med-data {{
      background: rgba(56, 189, 248, 0.16);
      border-color: rgba(56, 189, 248, 0.4);
    }}
    .cal-cell.high-data {{
      background: rgba(56, 189, 248, 0.28);
      border-color: rgba(56, 189, 248, 0.65);
    }}
    .cal-cell.active-day {{
      outline: 2px solid var(--cyan);
      border-color: var(--cyan);
      box-shadow: 0 0 8px rgba(56, 189, 248, 0.45);
    }}
    .cal-num {{
      font-size: 10px;
      font-weight: 600;
      color: var(--text-muted);
      line-height: 1;
    }}
    .cal-cell.active-day .cal-num {{
      color: #fff;
    }}
    .cal-stars {{
      font-size: 8px;
      letter-spacing: -1px;
      color: var(--amber);
      line-height: 1;
      height: 9px;
    }}
    .cal-legend {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-top: 8px;
      padding-top: 6px;
      border-top: 1px solid var(--border);
      font-size: 10px;
      color: var(--text-dim);
    }}
    /* OpenRouter Cost Simulator */
    .sim-card {{
      gap: 8px;
      border-color: rgba(52, 211, 153, 0.3);
      flex-shrink: 0;
    }}
    .sim-badge {{
      background: rgba(52, 211, 153, 0.12);
      color: var(--emerald);
      border: 1px solid rgba(52, 211, 153, 0.3);
      padding: 1px 6px;
      border-radius: 4px;
      font-size: 9px;
      font-weight: 700;
    }}
    .currency-toggle {{
      display: inline-flex;
      border: 1px solid var(--border-focus);
      border-radius: 4px;
      overflow: hidden;
    }}
    .curr-btn {{
      background: #1f2937;
      color: var(--text-muted);
      border: none;
      padding: 1px 6px;
      font-family: inherit;
      font-size: 9px;
      font-weight: 700;
      cursor: pointer;
    }}
    .curr-btn.active {{
      background: rgba(56, 189, 248, 0.2);
      color: var(--cyan);
    }}
    .curr-btn:disabled {{
      opacity: 0.4;
      cursor: not-allowed;
    }}
    .sim-controls {{
      display: flex;
      flex-direction: column;
      gap: 5px;
    }}
    .search-input, .model-select {{
      width: 100%;
    }}
    .sim-rates {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 4px;
      background: #0d1322;
      border: 1px solid var(--border);
      border-radius: 5px;
      padding: 5px 6px;
      font-size: 10px;
      text-align: center;
    }}
    .rate-lbl {{
      color: var(--text-dim);
      font-size: 9px;
      display: block;
    }}
    .rate-val {{
      color: var(--text);
      font-weight: 600;
    }}
    .rate-val.rate-missing {{
      color: var(--amber);
    }}
    .sim-totals {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 6px;
    }}
    .sim-box {{
      background: #131b2e;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 6px 7px;
    }}
    .sim-box-title {{
      font-size: 9px;
      color: var(--text-muted);
      text-transform: uppercase;
    }}
    .sim-box-cost {{
      font-size: 14px;
      font-weight: 700;
      color: var(--emerald);
      margin: 2px 0;
    }}
    .sim-box-break {{
      font-size: 9px;
      color: var(--text-dim);
      line-height: 1.35;
    }}
    /* Filter Card */
    .filter-card {{
      flex: 1;
      min-height: 150px;
    }}
    .filter-chips {{
      display: flex;
      flex-direction: column;
      gap: 5px;
      overflow-y: auto;
      padding-right: 2px;
    }}
    .chip {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 5px 9px;
      background: #1f2937;
      border: 1px solid var(--border-focus);
      border-radius: 5px;
      font-size: 11px;
      cursor: pointer;
      user-select: none;
      transition: all 0.15s ease;
    }}
    .chip-left {{
      display: flex;
      align-items: center;
      gap: 7px;
    }}
    .chip.active {{
      border-color: currentColor;
      background: rgba(255, 255, 255, 0.05);
    }}
    .chip.inactive {{
      opacity: 0.4;
      border-color: transparent;
      background: #111827;
      text-decoration: line-through;
    }}
    .chip-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      flex-shrink: 0;
    }}
    /* Symmetric Chart Cards */
    .chart-card {{
      flex: 1;
      min-height: 0;
      padding: 12px 16px;
    }}
    .chart-title {{
      font-size: 13px;
      font-weight: 600;
      color: var(--text);
    }}
    .chart-sub {{
      font-size: 10px;
      color: var(--text-dim);
    }}
    .chart-box {{
      flex: 1;
      min-height: 0;
      width: 100%;
    }}
    .empty-banner {{
      padding: 40px;
      text-align: center;
      color: var(--text-dim);
      font-size: 14px;
      border: 1px dashed var(--border);
      border-radius: 8px;
      margin: 20px 0;
    }}
    @media (max-width: 1024px) {{
      .container {{
        height: auto;
        overflow: visible;
      }}
      .kpi-grid {{
        grid-template-columns: repeat(3, 1fr);
      }}
      .workspace {{
        grid-template-columns: 1fr;
      }}
      .left-rail {{
        overflow-y: visible;
      }}
      .chart-box {{
        min-height: 240px;
      }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <!-- Header -->
    <header class="header">
      <div class="logo-area">
        <span class="logo-tag">AGY // METRICS</span>
        <span class="logo-title">Antigravity Token Analytics</span>
      </div>
      <div class="nav-controls">
        <button class="btn" id="btn-prev-year">&lt;&lt; Year</button>
        <button class="btn" id="btn-prev-week">&lt; Week</button>
        <button class="btn btn-active" id="btn-today">Today</button>
        <button class="btn" id="btn-next-week">Week &gt;</button>
        <button class="btn" id="btn-next-year">Year &gt;&gt;</button>
        <input type="date" id="date-picker">
      </div>
    </header>

    <!-- Slim Top KPI Strip -->
    <div class="kpi-grid">
      <div class="kpi-card active-day-card">
        <span class="kpi-title">Selected Day</span>
        <span class="kpi-val" id="lbl-active-date" style="color: var(--cyan); font-size: 15px;">----</span>
        <span class="kpi-sub" id="lbl-iso-week">ISO Week --</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-title">Total Tokens</span>
        <span class="kpi-val" id="kpi-total">0</span>
        <span class="kpi-sub">Prompt + Cached + Out</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-title">Fresh Prompt</span>
        <span class="kpi-val" id="kpi-prompt" style="color: var(--cyan);">0</span>
        <span class="kpi-sub">input_tokens</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-title">Cached Tokens</span>
        <span class="kpi-val" id="kpi-cached" style="color: var(--emerald);">0</span>
        <span class="kpi-sub" id="kpi-cache-rate">Hit Rate: 0.0%</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-title">Output Tokens</span>
        <span class="kpi-val" id="kpi-output" style="color: var(--purple);">0</span>
        <span class="kpi-sub">generation tokens</span>
      </div>
      <div class="kpi-card">
        <span class="kpi-title">Turns</span>
        <span class="kpi-val" id="kpi-turns" style="color: var(--amber);">0</span>
        <span class="kpi-sub">model responses</span>
      </div>
    </div>

    <!-- Main Symmetric 2-Column Workspace -->
    <div class="workspace">
      <!-- Left Rail -->
      <aside class="left-rail">
        <!-- 1. Compact Calendar -->
        <div class="panel">
          <div class="panel-header">
            <div class="cal-month-title" id="cal-month-title">Month YYYY</div>
            <div style="display: flex; gap: 4px;">
              <button class="btn" style="padding: 2px 7px;" id="cal-prev-month">&lt;</button>
              <button class="btn" style="padding: 2px 7px;" id="cal-next-month">&gt;</button>
            </div>
          </div>
          <div class="cal-grid" id="cal-grid-container"></div>
          <div class="cal-legend">
            <span>★ Low</span>
            <span>★★ Med</span>
            <span>★★★ High</span>
            <span style="color: var(--text-muted)">Hover = exact</span>
          </div>
        </div>

        <!-- 2. OpenRouter What-If Cost Simulator -->
        <div class="panel sim-card">
          <div class="panel-header" style="margin-bottom: 2px;">
            <span class="panel-title" style="color: var(--emerald);">OpenRouter Cost Simulator</span>
            <div style="display: flex; align-items: center; gap: 6px; flex-shrink: 0;">
              <div class="currency-toggle" id="currency-toggle">
                <button class="curr-btn" data-curr="USD">USD</button>
                <button class="curr-btn" data-curr="AUD">AUD</button>
              </div>
              <span class="sim-badge" id="sim-model-count">0 models</span>
            </div>
          </div>
          <div class="sim-controls">
            <input type="text" class="search-input" id="or-search" placeholder="Search OpenRouter model (e.g. claude, gemini, gpt)...">
            <select class="model-select" id="or-select"></select>
          </div>
          <div class="sim-rates">
            <div><span class="rate-lbl">Input / 1M</span><span class="rate-val" id="or-rate-in">$0.00</span></div>
            <div><span class="rate-lbl">Cache / 1M</span><span class="rate-val" id="or-rate-cache">$0.00</span></div>
            <div><span class="rate-lbl">Output / 1M</span><span class="rate-val" id="or-rate-out">$0.00</span></div>
          </div>
          <div class="sim-totals">
            <div class="sim-box">
              <div class="sim-box-title">Day</div>
              <div class="sim-box-cost" id="sim-day-cost">$0.00</div>
              <div class="sim-box-break" id="sim-day-break">In: $0.00<br>Cache: $0.00<br>Out: $0.00</div>
            </div>
            <div class="sim-box">
              <div class="sim-box-title">Week</div>
              <div class="sim-box-cost" id="sim-week-cost">$0.00</div>
              <div class="sim-box-break" id="sim-week-break">In: $0.00<br>Cache: $0.00<br>Out: $0.00</div>
            </div>
            <div class="sim-box">
              <div class="sim-box-title" id="sim-month-title">Month (Est)</div>
              <div class="sim-box-cost" id="sim-month-cost">$0.00</div>
              <div class="sim-box-break" id="sim-month-break">In: $0.00<br>Cache: $0.00<br>Out: $0.00</div>
            </div>
          </div>
        </div>

        <!-- 3. Local Model Filters -->
        <div class="panel filter-card">
          <div class="panel-header">
            <span class="panel-title">Local Usage Filter</span>
            <div style="display: flex; gap: 4px;">
              <button class="btn" style="padding: 2px 6px; font-size: 10px;" id="btn-select-all">All</button>
              <button class="btn" style="padding: 2px 6px; font-size: 10px;" id="btn-deselect-all">None</button>
            </div>
          </div>
          <div class="filter-chips" id="filter-chips-container"></div>
        </div>
      </aside>

      <!-- Right Stage: Symmetric Equal-Height Charts -->
      <main class="right-stage">
        <div class="panel chart-card">
          <div class="panel-header">
            <div class="chart-title">Weekly Overview (Mon – Sun)</div>
            <div class="chart-sub">Click any bar to switch active day</div>
          </div>
          <div id="weekly-chart" class="chart-box"></div>
        </div>

        <div class="panel chart-card">
          <div class="panel-header">
            <div class="chart-title">Hourly Detail (00:00 – 23:00)</div>
            <div class="chart-sub" id="hourly-subtitle">Breakdown for selected day</div>
          </div>
          <div id="hourly-chart" class="chart-box"></div>
        </div>
      </main>
    </div>
  </div>

  <script>
    // Embedded Payload
    const DATA = {json_data_str};

    // State
    const activeFilters = new Set((DATA.models || []).map(m => m.key));
    const orModels = Array.isArray(DATA.openrouter_models) ? DATA.openrouter_models : [];
    let selectedOrId = orModels.length > 0 ? orModels[0].id : null;
    const fxRates = (DATA.fx_rates && typeof DATA.fx_rates === 'object') ? DATA.fx_rates : {{ USD: 1.0 }};
    function parseFiniteRate(val) {{
      if (val === undefined || val === null || val === '' || typeof val === 'boolean') return null;
      const n = Number(val);
      return Number.isFinite(n) && n >= 0 ? n : null;
    }}
    const parsedAud = parseFiniteRate(fxRates.AUD);
    const hasAud = parsedAud !== null && parsedAud > 0;
    let activeCurrency = hasAud ? 'AUD' : 'USD';

    function formatLocalDate(d) {{
      const year = d.getFullYear();
      const month = String(d.getMonth() + 1).padStart(2, '0');
      const day = String(d.getDate()).padStart(2, '0');
      return `${{year}}-${{month}}-${{day}}`;
    }}

    function parseLocalDate(dateStr) {{
      const parts = dateStr.split('-');
      return new Date(parseInt(parts[0], 10), parseInt(parts[1], 10) - 1, parseInt(parts[2], 10));
    }}

    let activeDate = DATA.daily && Object.keys(DATA.daily).length > 0 
      ? Object.keys(DATA.daily).sort().pop() 
      : formatLocalDate(new Date());
    let viewMonth = parseLocalDate(activeDate);

    // Chart instances
    let weeklyChart = null;
    let hourlyChart = null;

    // Helpers
    function fmt(n) {{
      return (n || 0).toLocaleString();
    }}

    function currMult() {{
      return activeCurrency === 'AUD' && hasAud ? parsedAud : 1.0;
    }}

    function currSym() {{
      return activeCurrency === 'AUD' && hasAud ? 'A$' : '$';
    }}

    function syncCurrencyButtons() {{
      const toggle = document.getElementById('currency-toggle');
      toggle.title = hasAud ? `1 USD = ${{parsedAud.toFixed(4)}} AUD` : 'AUD rate unavailable';
      toggle.querySelectorAll('.curr-btn').forEach(btn => {{
        const curr = btn.dataset.curr;
        if (curr === 'AUD') {{
          btn.disabled = !hasAud;
          btn.title = hasAud ? `1 USD = ${{parsedAud.toFixed(4)}} AUD` : 'AUD rate unavailable';
        }}
        btn.classList.toggle('active', curr === activeCurrency);
      }});
    }}

    function fmtMoney(v) {{
      const val = v * currMult();
      if (!Number.isFinite(val) || val <= 0) return currSym() + '0.00';
      return currSym() + (val < 0.01 ? val.toFixed(4) : val.toFixed(2));
    }}

    function fmtRate1M(val) {{
      const n = parseFiniteRate(val);
      return n === null ? 'N/A' : currSym() + (n * 1_000_000 * currMult()).toFixed(2);
    }}

    function sumTokensForDates(dates) {{
      let prompt = 0, cached = 0, output = 0, total = 0, turns = 0;
      dates.forEach(ds => {{
        for (const [key, m] of Object.entries(DATA.daily[ds] || {{}})) {{
          if (activeFilters.has(key)) {{
            prompt += m.input_tokens || 0;
            cached += m.cache_read_tokens || 0;
            output += m.output_tokens || 0;
            total += m.total_tokens || 0;
            turns += m.turns || 0;
          }}
        }}
      }});
      return {{ prompt, cached, output, total, turns }};
    }}

    function renderOpenRouterOptions(query = '') {{
      const sel = document.getElementById('or-select');
      const q = query.trim().toLowerCase();
      const filtered = orModels.filter(m =>
        !q || (m.id && m.id.toLowerCase().includes(q)) || (m.name && m.name.toLowerCase().includes(q))
      );
      document.getElementById('sim-model-count').textContent = `${{filtered.length}} models`;
      sel.innerHTML = '';
      if (filtered.length === 0) {{
        const opt = document.createElement('option');
        opt.value = '';
        opt.disabled = true;
        opt.selected = true;
        opt.textContent = 'No matching models';
        sel.appendChild(opt);
        selectedOrId = null;
        updateCostSimulator();
        return;
      }}
      filtered.forEach(m => {{
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.name || m.id;
        if (m.id === selectedOrId) opt.selected = true;
        sel.appendChild(opt);
      }});
      if (!filtered.some(m => m.id === selectedOrId)) {{
        selectedOrId = filtered[0].id;
        sel.value = selectedOrId;
      }}
      updateCostSimulator();
    }}

    function updateCostSimulator() {{
      const model = selectedOrId ? orModels.find(m => m.id === selectedOrId) : null;
      const cacheRateEl = document.getElementById('or-rate-cache');
      if (!model || !model.pricing) {{
        const activeDt = parseLocalDate(activeDate);
        const daysInMonth = new Date(activeDt.getFullYear(), activeDt.getMonth() + 1, 0).getDate();
        const z = currSym() + '0.00';
        document.getElementById('sim-month-title').textContent = `Month (${{daysInMonth}}d)`;
        document.getElementById('or-rate-in').textContent = 'N/A';
        cacheRateEl.textContent = 'N/A';
        cacheRateEl.classList.remove('rate-missing');
        cacheRateEl.title = '';
        document.getElementById('or-rate-out').textContent = 'N/A';
        ['day', 'week', 'month'].forEach(scope => {{
          document.getElementById(`sim-${{scope}}-cost`).textContent = z;
          document.getElementById(`sim-${{scope}}-break`).innerHTML = `In: ${{z}}<br>Cache: ${{z}}<br>Out: ${{z}}`;
        }});
        return;
      }}

      const pIn = parseFiniteRate(model.pricing.prompt) ?? 0;
      const pCache = parseFiniteRate(model.pricing.input_cache_read);
      const pOut = parseFiniteRate(model.pricing.completion) ?? 0;

      document.getElementById('or-rate-in').textContent = fmtRate1M(model.pricing.prompt);
      if (pCache !== null) {{
        cacheRateEl.textContent = fmtRate1M(model.pricing.input_cache_read);
        cacheRateEl.classList.remove('rate-missing');
        cacheRateEl.title = '';
      }} else {{
        cacheRateEl.textContent = `⚠ N/A (${{currSym()}}0)`;
        cacheRateEl.classList.add('rate-missing');
        cacheRateEl.title = 'Cache read pricing not published by OpenRouter for this model';
      }}
      document.getElementById('or-rate-out').textContent = fmtRate1M(model.pricing.completion);

      const calc = (tok) => {{
        const cIn = tok.prompt * pIn;
        const cCache = pCache !== null ? tok.cached * pCache : 0;
        const cOut = tok.output * pOut;
        return {{ total: cIn + cCache + cOut, cIn, cCache, cOut }};
      }};
      const cacheBreakHtml = (cCache) => pCache !== null
        ? `Cache: ${{fmtMoney(cCache)}}`
        : `<span style="color: var(--amber);" title="Cache read pricing not published by OpenRouter">Cache: N/A</span>`;

      const dayCost = calc(sumTokensForDates([activeDate]));
      document.getElementById('sim-day-cost').textContent = fmtMoney(dayCost.total);
      document.getElementById('sim-day-break').innerHTML =
        `In: ${{fmtMoney(dayCost.cIn)}}<br>${{cacheBreakHtml(dayCost.cCache)}}<br>Out: ${{fmtMoney(dayCost.cOut)}}`;

      const weekCost = calc(sumTokensForDates(getWeekRange(activeDate)));
      document.getElementById('sim-week-cost').textContent = fmtMoney(weekCost.total);
      document.getElementById('sim-week-break').innerHTML =
        `In: ${{fmtMoney(weekCost.cIn)}}<br>${{cacheBreakHtml(weekCost.cCache)}}<br>Out: ${{fmtMoney(weekCost.cOut)}}`;

      const activeDt = parseLocalDate(activeDate);
      const daysInMonth = new Date(activeDt.getFullYear(), activeDt.getMonth() + 1, 0).getDate();
      document.getElementById('sim-month-title').textContent = `Month (${{daysInMonth}}d)`;
      document.getElementById('sim-month-cost').textContent = fmtMoney(dayCost.total * daysInMonth);
      document.getElementById('sim-month-break').innerHTML =
        `In: ${{fmtMoney(dayCost.cIn * daysInMonth)}}<br>${{cacheBreakHtml(dayCost.cCache * daysInMonth)}}<br>Out: ${{fmtMoney(dayCost.cOut * daysInMonth)}}`;
    }}

    function getISOWeek(dateStr) {{
      const d = parseLocalDate(dateStr);
      d.setDate(d.getDate() + 4 - (d.getDay() || 7));
      const yearStart = new Date(d.getFullYear(), 0, 1);
      return Math.ceil((((d - yearStart) / 86400000) + 1) / 7);
    }}

    function getWeekRange(dateStr) {{
      const d = parseLocalDate(dateStr);
      const day = d.getDay() || 7; // 1 (Mon) to 7 (Sun)
      d.setDate(d.getDate() - (day - 1));
      const days = [];
      for (let i = 0; i < 7; i++) {{
        const cur = new Date(d);
        cur.setDate(d.getDate() + i);
        days.push(formatLocalDate(cur));
      }}
      return days;
    }}

    // Filter Chips
    function renderFilterChips() {{
      const container = document.getElementById('filter-chips-container');
      container.innerHTML = '';
      if (!DATA.models || DATA.models.length === 0) {{
        container.innerHTML = '<span style="color: var(--text-dim); font-size: 11px;">No models detected</span>';
        return;
      }}
      DATA.models.forEach(m => {{
        const chip = document.createElement('div');
        const isActive = activeFilters.has(m.key);
        chip.className = 'chip ' + (isActive ? 'active' : 'inactive');
        chip.style.color = m.color;
        chip.innerHTML = `<div class="chip-left"><span class="chip-dot" style="background:${{m.color}}"></span><span>${{m.key}}</span></div>`;
        chip.onclick = () => {{
          if (activeFilters.has(m.key)) {{
            activeFilters.delete(m.key);
          }} else {{
            activeFilters.add(m.key);
          }}
          renderFilterChips();
          updateAllViews();
        }};
        container.appendChild(chip);
      }});
    }}

    // KPI Cards
    function updateKPIs() {{
      const dayData = DATA.daily[activeDate] || {{}};
      let prompt = 0, cached = 0, output = 0, total = 0, turns = 0;
      for (const [key, metrics] of Object.entries(dayData)) {{
        if (activeFilters.has(key)) {{
          prompt += metrics.input_tokens || 0;
          cached += metrics.cache_read_tokens || 0;
          output += metrics.output_tokens || 0;
          total += metrics.total_tokens || 0;
          turns += metrics.turns || 0;
        }}
      }}
      const promptTot = prompt + cached;
      const hitRate = promptTot > 0 ? ((cached / promptTot) * 100).toFixed(1) : '0.0';

      document.getElementById('kpi-total').textContent = fmt(total);
      document.getElementById('kpi-prompt').textContent = fmt(prompt);
      document.getElementById('kpi-cached').textContent = fmt(cached);
      document.getElementById('kpi-cache-rate').textContent = `Cache Hit Rate: ${{hitRate}}%`;
      document.getElementById('kpi-output').textContent = fmt(output);
      document.getElementById('kpi-turns').textContent = fmt(turns);

      document.getElementById('lbl-active-date').textContent = activeDate;
      document.getElementById('lbl-iso-week').textContent = `ISO Week ${{getISOWeek(activeDate)}}`;
      document.getElementById('hourly-subtitle').textContent = `Breakdown for ${{activeDate}} (00:00 – 23:00)`;
      document.getElementById('date-picker').value = activeDate;
    }}

    // Calendar Heatmap Strip
    function renderCalendarStrip() {{
      const container = document.getElementById('cal-grid-container');
      container.innerHTML = '';
      
      const year = viewMonth.getFullYear();
      const month = viewMonth.getMonth();
      const monthNames = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
      document.getElementById('cal-month-title').textContent = `${{monthNames[month]}} ${{year}}`;

      const dayHeaders = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
      dayHeaders.forEach(dh => {{
        const el = document.createElement('div');
        el.className = 'cal-day-name';
        el.textContent = dh;
        container.appendChild(el);
      }});

      const firstDay = new Date(year, month, 1);
      const startDay = (firstDay.getDay() || 7) - 1; // 0 for Mon
      const lastDate = new Date(year, month + 1, 0).getDate();

      // Empty cells before start
      for (let i = 0; i < startDay; i++) {{
        const emptyCell = document.createElement('div');
        emptyCell.className = 'cal-cell empty';
        container.appendChild(emptyCell);
      }}

      // Compute deterministic active-day tertile thresholds in viewed month
      const dayTotals = {{}};
      const activeVals = [];
      for (let d = 1; d <= lastDate; d++) {{
        const ds = `${{year}}-${{String(month + 1).padStart(2, '0')}}-${{String(d).padStart(2, '0')}}`;
        const dayMap = DATA.daily[ds] || {{}};
        let dayTok = 0;
        for (const [k, m] of Object.entries(dayMap)) {{
          if (activeFilters.has(k)) dayTok += (m.total_tokens || 0);
        }}
        dayTotals[ds] = dayTok;
        if (dayTok > 0) activeVals.push(dayTok);
      }}
      activeVals.sort((a, b) => a - b);
      const nActive = activeVals.length;
      const minVal = nActive > 0 ? activeVals[0] : 0;
      const maxVal = nActive > 0 ? activeVals[nActive - 1] : 0;
      const t1 = nActive >= 3 ? activeVals[Math.floor(nActive * 0.33)] : 0;
      const t2 = nActive >= 3 ? activeVals[Math.floor(nActive * 0.66)] : 0;

      // Date cells
      for (let d = 1; d <= lastDate; d++) {{
        const ds = `${{year}}-${{String(month + 1).padStart(2, '0')}}-${{String(d).padStart(2, '0')}}`;
        const cell = document.createElement('div');
        cell.className = 'cal-cell';
        if (ds === activeDate) cell.classList.add('active-day');

        const dayTok = dayTotals[ds];
        let stars = '';
        if (dayTok > 0) {{
          if (nActive === 1 || minVal === maxVal) {{
            cell.classList.add('med-data');
            stars = '★★';
          }} else if (nActive === 2) {{
            if (dayTok === maxVal) {{
              cell.classList.add('high-data');
              stars = '★★★';
            }} else {{
              cell.classList.add('has-data');
              stars = '★';
            }}
          }} else {{
            if (dayTok > t2) {{
              cell.classList.add('high-data');
              stars = '★★★';
            }} else if (dayTok > t1) {{
              cell.classList.add('med-data');
              stars = '★★';
            }} else {{
              cell.classList.add('has-data');
              stars = '★';
            }}
          }}
          cell.title = `${{ds}}: ${{dayTok.toLocaleString()}} tokens`;
        }} else {{
          cell.title = `${{ds}}: No usage`;
        }}

        cell.innerHTML = `
          <span class="cal-num">${{d}}</span>
          <span class="cal-stars">${{stars}}</span>
        `;

        cell.onclick = () => {{
          activeDate = ds;
          updateAllViews();
        }};
        container.appendChild(cell);
      }}
    }}

    // Weekly Chart (Level 2)
    function renderWeeklyChart() {{
      const chartBox = document.getElementById('weekly-chart');
      if (!DATA.models || DATA.models.length === 0) {{
        chartBox.innerHTML = '<div class="empty-banner">> NO CONVERSATION TRANSCRIPTS DETECTED IN BRAIN STORE &lt;</div>';
        return;
      }}

      if (!weeklyChart) {{
        weeklyChart = echarts.init(chartBox, 'dark');
        weeklyChart.on('click', params => {{
          if (params.name) {{
            const dStr = params.name.split(' ')[0];
            if (dStr && /^\\d{{4}}-\\d{{2}}-\\d{{2}}$/.test(dStr)) {{
              activeDate = dStr;
              viewMonth = parseLocalDate(activeDate);
              updateAllViews();
            }}
          }}
        }});
      }}

      const weekDays = getWeekRange(activeDate);
      const dayNames = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
      const xLabels = weekDays.map((ds, idx) => `${{ds}} (${{dayNames[idx]}})`);

      const series = DATA.models.filter(m => activeFilters.has(m.key)).map(m => {{
        const vals = weekDays.map(ds => {{
          const metrics = (DATA.daily[ds] || {{}})[m.key];
          return metrics ? metrics.total_tokens : 0;
        }});
        return {{
          name: m.key,
          type: 'bar',
          stack: 'total',
          data: vals,
          itemStyle: {{ color: m.color }}
        }};
      }});

      const option = {{
        backgroundColor: 'transparent',
        tooltip: {{
          trigger: 'axis',
          axisPointer: {{ type: 'shadow' }},
          backgroundColor: '#111827',
          borderColor: '#374151',
          textStyle: {{ color: '#f3f4f6', fontFamily: 'monospace', fontSize: 12 }},
          formatter: function(params) {{
            if (!params || params.length === 0) return '';
            let tip = `<div style="font-weight:700; margin-bottom:6px; color:#38bdf8;">${{params[0].axisValue}}</div>`;
            let sum = 0;
            params.forEach(p => {{
              if (p.value > 0) {{
                tip += `<div style="display:flex; justify-content:space-between; gap:16px;">
                  <span style="color:${{p.color}}">● ${{p.seriesName}}:</span>
                  <span style="font-weight:600;">${{p.value.toLocaleString()}}</span>
                </div>`;
                sum += p.value;
              }}
            }});
            tip += `<div style="margin-top:6px; border-top:1px solid #374151; padding-top:4px; display:flex; justify-content:space-between;">
              <span style="color:#9ca3af;">Total:</span>
              <span style="font-weight:700; color:#fff;">${{sum.toLocaleString()}}</span>
            </div>`;
            return tip;
          }}
        }},
        grid: {{ left: 55, right: 20, top: 20, bottom: 40 }},
        xAxis: {{
          type: 'category',
          data: xLabels,
          axisLine: {{ lineStyle: {{ color: '#374151' }} }},
          axisLabel: {{
            color: function(val) {{
              return val.startsWith(activeDate) ? '#38bdf8' : '#9ca3af';
            }},
            fontWeight: function(val) {{
              return val.startsWith(activeDate) ? 'bold' : 'normal';
            }},
            fontFamily: 'monospace'
          }}
        }},
        yAxis: {{
          type: 'value',
          axisLine: {{ lineStyle: {{ color: '#374151' }} }},
          splitLine: {{ lineStyle: {{ color: '#1f2937' }} }},
          axisLabel: {{ color: '#9ca3af', fontFamily: 'monospace' }}
        }},
        series: series.length > 0 ? series : [{{ type: 'bar', data: [0,0,0,0,0,0,0] }}]
      }};

      weeklyChart.setOption(option, true);
    }}

    // Hourly Chart (Level 3)
    function renderHourlyChart() {{
      const chartBox = document.getElementById('hourly-chart');
      if (!DATA.models || DATA.models.length === 0) {{
        chartBox.innerHTML = '<div class="empty-banner">> NO CONVERSATION TRANSCRIPTS DETECTED IN BRAIN STORE &lt;</div>';
        return;
      }}

      if (!hourlyChart) {{
        hourlyChart = echarts.init(chartBox, 'dark');
      }}

      const hours = Array.from({{ length: 24 }}, (_, i) => String(i).padStart(2, '0'));
      const xLabels = hours.map(h => `${{h}}:00`);
      const dayHourly = DATA.hourly[activeDate] || {{}};

      const series = DATA.models.filter(m => activeFilters.has(m.key)).map(m => {{
        const vals = hours.map(h => {{
          const metrics = (dayHourly[h] || {{}})[m.key];
          return metrics ? metrics.total_tokens : 0;
        }});
        return {{
          name: m.key,
          type: 'bar',
          stack: 'total',
          data: vals,
          itemStyle: {{ color: m.color }}
        }};
      }});

      const option = {{
        backgroundColor: 'transparent',
        tooltip: {{
          trigger: 'axis',
          axisPointer: {{ type: 'shadow' }},
          backgroundColor: '#111827',
          borderColor: '#374151',
          textStyle: {{ color: '#f3f4f6', fontFamily: 'monospace', fontSize: 12 }},
          formatter: function(params) {{
            if (!params || params.length === 0) return '';
            const hourKey = params[0].axisValue.slice(0, 2);
            let tip = `<div style="font-weight:700; margin-bottom:6px; color:#38bdf8;">${{activeDate}} @ ${{params[0].axisValue}}</div>`;
            let hourTotal = 0, totalPrompt = 0, totalCached = 0, totalOutput = 0, totalTurns = 0;

            params.forEach(p => {{
              const metrics = ((dayHourly[hourKey] || {{}})[p.seriesName]);
              if (metrics && metrics.total_tokens > 0) {{
                const pTot = (metrics.input_tokens || 0) + (metrics.cache_read_tokens || 0);
                const rate = pTot > 0 ? ((metrics.cache_read_tokens / pTot) * 100).toFixed(1) : '0.0';
                tip += `<div style="margin-top:4px; padding:4px 0; border-bottom:1px dashed #1f2937;">
                  <span style="color:${{p.color}}; font-weight:600;">● ${{p.seriesName}}</span>: ${{metrics.total_tokens.toLocaleString()}} tokens
                  <div style="font-size:11px; color:#9ca3af; padding-left:12px;">
                    Prompt: ${{metrics.input_tokens.toLocaleString()}} | Cached: ${{metrics.cache_read_tokens.toLocaleString()}} (${{rate}}%) | Out: ${{metrics.output_tokens.toLocaleString()}} | Turns: ${{metrics.turns}}
                  </div>
                </div>`;
                hourTotal += metrics.total_tokens;
                totalPrompt += metrics.input_tokens;
                totalCached += metrics.cache_read_tokens;
                totalOutput += metrics.output_tokens;
                totalTurns += metrics.turns;
              }}
            }});

            if (hourTotal > 0) {{
              const pTot = totalPrompt + totalCached;
              const rate = pTot > 0 ? ((totalCached / pTot) * 100).toFixed(1) : '0.0';
              tip += `<div style="margin-top:6px; padding-top:4px; border-top:1px solid #374151; font-weight:700;">
                Hour Total: ${{hourTotal.toLocaleString()}} tokens (${{totalTurns}} turns, ${{rate}}% cache hit)
              </div>`;
            }} else {{
              tip += `<div style="color:#6b7280; font-size:11px;">No model activity in this hour</div>`;
            }}
            return tip;
          }}
        }},
        grid: {{ left: 55, right: 20, top: 20, bottom: 40 }},
        xAxis: {{
          type: 'category',
          data: xLabels,
          axisLine: {{ lineStyle: {{ color: '#374151' }} }},
          axisLabel: {{ color: '#9ca3af', fontFamily: 'monospace' }}
        }},
        yAxis: {{
          type: 'value',
          axisLine: {{ lineStyle: {{ color: '#374151' }} }},
          splitLine: {{ lineStyle: {{ color: '#1f2937' }} }},
          axisLabel: {{ color: '#9ca3af', fontFamily: 'monospace' }}
        }},
        series: series.length > 0 ? series : [{{ type: 'bar', data: new Array(24).fill(0) }}]
      }};

      hourlyChart.setOption(option, true);
    }}

    function updateAllViews() {{
      updateKPIs();
      renderCalendarStrip();
      updateCostSimulator();
      renderWeeklyChart();
      renderHourlyChart();
    }}

    // Navigation Listeners
    document.querySelectorAll('#currency-toggle .curr-btn').forEach(btn => {{
      btn.onclick = () => {{
        if (btn.disabled) return;
        activeCurrency = btn.dataset.curr;
        syncCurrencyButtons();
        updateCostSimulator();
      }};
    }});
    document.getElementById('or-search').oninput = (e) => renderOpenRouterOptions(e.target.value);
    document.getElementById('or-select').onchange = (e) => {{
      selectedOrId = e.target.value;
      updateCostSimulator();
    }};
    document.getElementById('btn-today').onclick = () => {{
      activeDate = formatLocalDate(new Date());
      viewMonth = parseLocalDate(activeDate);
      updateAllViews();
    }};

    document.getElementById('btn-prev-week').onclick = () => {{
      const d = parseLocalDate(activeDate);
      d.setDate(d.getDate() - 7);
      activeDate = formatLocalDate(d);
      viewMonth = parseLocalDate(activeDate);
      updateAllViews();
    }};

    document.getElementById('btn-next-week').onclick = () => {{
      const d = parseLocalDate(activeDate);
      d.setDate(d.getDate() + 7);
      activeDate = formatLocalDate(d);
      viewMonth = parseLocalDate(activeDate);
      updateAllViews();
    }};

    document.getElementById('btn-prev-year').onclick = () => {{
      const d = parseLocalDate(activeDate);
      d.setFullYear(d.getFullYear() - 1);
      activeDate = formatLocalDate(d);
      viewMonth = parseLocalDate(activeDate);
      updateAllViews();
    }};

    document.getElementById('btn-next-year').onclick = () => {{
      const d = parseLocalDate(activeDate);
      d.setFullYear(d.getFullYear() + 1);
      activeDate = formatLocalDate(d);
      viewMonth = parseLocalDate(activeDate);
      updateAllViews();
    }};

    document.getElementById('date-picker').onchange = (e) => {{
      if (e.target.value) {{
        activeDate = e.target.value;
        viewMonth = parseLocalDate(activeDate);
        updateAllViews();
      }}
    }};

    document.getElementById('cal-prev-month').onclick = () => {{
      viewMonth.setDate(1);
      viewMonth.setMonth(viewMonth.getMonth() - 1);
      renderCalendarStrip();
    }};

    document.getElementById('cal-next-month').onclick = () => {{
      viewMonth.setDate(1);
      viewMonth.setMonth(viewMonth.getMonth() + 1);
      renderCalendarStrip();
    }};

    document.getElementById('btn-select-all').onclick = () => {{
      DATA.models.forEach(m => activeFilters.add(m.key));
      renderFilterChips();
      updateAllViews();
    }};

    document.getElementById('btn-deselect-all').onclick = () => {{
      activeFilters.clear();
      renderFilterChips();
      updateAllViews();
    }};

    window.addEventListener('resize', () => {{
      if (weeklyChart) weeklyChart.resize();
      if (hourlyChart) hourlyChart.resize();
    }});

    // Boot
    renderFilterChips();
    syncCurrencyButtons();
    renderOpenRouterOptions();
    updateAllViews();
  </script>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as fp:
        fp.write(html_content)


def main() -> int:
    parser = argparse.ArgumentParser(description="Antigravity Token Analytics CLI")
    parser.add_argument(
        "--brain-dir",
        default="~/.gemini/antigravity-cli/brain",
        help="Path to brain directory containing conversation logs (default: ~/.gemini/antigravity-cli/brain)",
    )
    parser.add_argument(
        "--output",
        default="~/.gemini/antigravity-cli/token_analytics.html",
        help="Output HTML path (default: ~/.gemini/antigravity-cli/token_analytics.html)",
    )
    parser.add_argument(
        "--cache-file",
        default=None,
        help="Path to SQLite cache file (default: <brain-dir>/.token_cache.sqlite3)",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Force complete purge and re-parse of all transcripts into cache",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not open HTML in default browser automatically",
    )

    args = parser.parse_args()

    brain_dir = normalise_path(args.brain_dir)
    output_path = normalise_path(args.output)
    if args.cache_file:
        cache_path = normalise_path(args.cache_file)
    else:
        cache_path = os.path.join(brain_dir, ".token_cache.sqlite3")

    print(f"[*] Brain directory: {brain_dir}")
    print(f"[*] SQLite cache:    {cache_path}")
    print(f"[*] Output report:   {output_path}")

    conn = init_db(cache_path, rebuild=args.rebuild_cache)
    sync_transcripts_to_db(conn, brain_dir)
    data = query_analytics_data(conn)
    conn.close()

    aud_rate = fetch_usd_aud_rate()
    data["openrouter_models"] = fetch_openrouter_models()
    data["fx_rates"] = {"USD": 1.0, "AUD": aud_rate}
    generate_html_report(data, output_path)

    total_tokens_all_time = sum(
        sum(m["total_tokens"] for m in series_map.values()) for series_map in data["daily"].values()
    )
    days_recorded = len(data["daily"])
    models_detected = len(data["models"])
    fx_label = f"1 USD = {aud_rate:.4f} AUD" if aud_rate is not None else "unavailable (USD fallback)"

    print(f"\n[+] Ingestion Complete:")
    print(f"    - Days with activity: {days_recorded}")
    print(f"    - Models detected:    {models_detected}")
    print(f"    - Total tokens:       {total_tokens_all_time:,}")
    print(f"    - USD/AUD FX rate:    {fx_label}")
    print(f"[+] Generated Dashboard:  file://{output_path}")

    if not args.no_open:
        try:
            webbrowser.open(f"file://{output_path}")
        except Exception as e:
            sys.stderr.write(f"Note: Could not open browser automatically: {e}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
