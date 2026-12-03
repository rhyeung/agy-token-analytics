#!/usr/bin/env python3
"""
Antigravity Token Analytics & Visualisation Dashboard.

A zero-dependency Python CLI tool that parses, aggregates, and caches conversation
transcript logs from ~/.qwen/projects/** into a local SQLite database,
and generates a terminal dark-mode interactive HTML report with Apache ECharts (loaded from CDN).

This is a copy of the Antigravity Token Analytics script, extended to support a second
provider tab for Qwen Code usage alongside a read-only Antigravity snapshot.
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
import urllib.parse
import urllib.request
import webbrowser

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
USD_AUD_FX_URL = "https://api.frankfurter.app/latest?from=USD&to=AUD"

# Strict regex matching base model name and reasoning tier suffix
MODEL_TIER_REGEX = re.compile(r"^(?P<base>.+?)-(?P<tier>high|medium|low)$")

# Qwen Code model ids look like "provider/model:variant" (e.g. "deepseek/deepseek-v4-flash",
# "qwen/qwen3-coder:free", "~deepseek/deepseek-pro-latest:floor"). Strip the provider prefix and
# the variant tag before formatting; Qwen Code exposes no reasoning tier.
QWEN_MODEL_VARIANT_REGEX = re.compile(r":(?:free|floor|beta|experimental)$", re.IGNORECASE)
# Transcript directories under ~/.qwen/projects/<project>/ that carry usageMetadata. Sidechain
# (sub-agent) usage is not copied into the parent chat file, so both are ingested.
QWEN_TRANSCRIPT_DIRS = frozenset({"chats", "subagents"})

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


def format_qwen_model_name(raw_name: object) -> tuple[str, str]:
    """
    Normalise a Qwen Code model id into (clean_model_title, "default").
    Strips vendor prefix and variant tag; Qwen Code reports no reasoning tier.
    """
    if not isinstance(raw_name, str) or not raw_name.strip():
        return ("Unknown", "default")

    name = raw_name.strip().lstrip("~")
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    name = QWEN_MODEL_VARIANT_REGEX.sub("", name)

    formatted_parts = []
    for p in name.replace("-", " ").replace("_", " ").split():
        lower = p.lower()
        if lower in ("gpt", "llm", "ai"):
            formatted_parts.append(p.upper())
        elif lower in ("gemini", "claude", "qwen"):
            formatted_parts.append(p.capitalize())
        elif re.match(r"^\d+(\.\d+)?$", p):
            formatted_parts.append(p)
        else:
            formatted_parts.append(p.capitalize())

    return (" ".join(formatted_parts) or "Unknown", "default")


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

def verify_schema(conn: sqlite3.Connection, db_path: str = "<db>") -> None:
    """
    Verify that an existing SQLite database matches schema version 1.
    Raises RuntimeError on legacy or mismatched schemas before any DDL/queries.
    """
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table';").fetchall()
    }
    if "file_meta" not in tables or "file_aggregates" not in tables:
        raise RuntimeError(
            f"Database at {db_path} is missing required tables (file_meta, file_aggregates)."
        )

    cols = {row[1] for row in conn.execute("PRAGMA table_info(file_meta);").fetchall()}
    if "cli_name" not in cols:
        raise RuntimeError(
            f"Legacy database at {db_path} lacks the cli_name column. "
            "Run with --migrate-from ~/.gemini/antigravity-cli/brain/.token_cache.sqlite3 to import data."
        )

    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version != 1:
        raise RuntimeError(
            f"Database at {db_path} has unsupported schema version {version}. "
            "Expected version 1. Run with --migrate-from ~/.gemini/antigravity-cli/brain/.token_cache.sqlite3."
        )


def init_db(cache_path: str) -> sqlite3.Connection:
    """
    Initialise the SQLite cache database with PRAGMA foreign_keys = ON and busy_timeout = 5000.
    The unified DB supports multiple providers via the cli_name column.
    """
    if cache_path != ":memory:":
        if dir_name := os.path.dirname(cache_path):
            os.makedirs(dir_name, exist_ok=True)

    conn = sqlite3.connect(cache_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")

    with conn:
        has_file_meta = (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='file_meta';"
            ).fetchone()
            is not None
        )

        if has_file_meta:
            verify_schema(conn, cache_path)
        else:
            conn.execute("""
                CREATE TABLE file_meta (
                    cli_name     TEXT NOT NULL,
                    file_path    TEXT NOT NULL,
                    origin       TEXT NOT NULL DEFAULT 'discovered' CHECK (origin IN ('discovered', 'imported')),
                    mtime        REAL NOT NULL,
                    size         INTEGER NOT NULL,
                    processed_at TEXT NOT NULL,
                    PRIMARY KEY (cli_name, file_path)
                );
            """)
            conn.execute("""
                CREATE TABLE file_aggregates (
                    cli_name          TEXT NOT NULL,
                    file_path         TEXT NOT NULL,
                    date              TEXT NOT NULL,
                    hour              INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
                    model             TEXT NOT NULL,
                    reasoning_tier    TEXT NOT NULL,
                    input_tokens      INTEGER NOT NULL,
                    cache_read_tokens INTEGER NOT NULL,
                    output_tokens     INTEGER NOT NULL,
                    total_tokens      INTEGER GENERATED ALWAYS AS (input_tokens + cache_read_tokens + output_tokens) VIRTUAL,
                    turns             INTEGER NOT NULL,
                    PRIMARY KEY (cli_name, file_path, date, hour, model, reasoning_tier),
                    FOREIGN KEY (cli_name, file_path)
                        REFERENCES file_meta(cli_name, file_path) ON DELETE CASCADE
                );
            """)
            conn.execute("CREATE INDEX idx_file_aggregates_cli_date ON file_aggregates(cli_name, date);")
            conn.execute("CREATE INDEX idx_file_aggregates_file_path ON file_aggregates(file_path);")
            conn.execute("PRAGMA user_version = 1;")

    return conn
def _sync_files_to_db(
    conn: sqlite3.Connection,
    disk_files: list[str],
    parser,
    cli_name: str = "agy",
    rebuild: bool = False,
    discovery_complete: bool = True,
) -> None:
    """
    Synchronise a set of transcript files into SQLite:
    - Rebuild purge scoped to cli_name and origin='discovered'.
    - Orphan pruning scoped to cli_name and origin='discovered' (skipped if discovery_complete=False).
    - Provenance flip (imported -> discovered) before the stat gate.
    - Incremental mtime & size checks scoped to cli_name.
    - Re-parse delete preserves prior aggregates (and leaves mtime/size unchanged) when parser yields zero records.
    """
    disk_file_set = set(disk_files)
    now_iso = datetime.datetime.now().astimezone().isoformat()

    with conn:
        cur = conn.cursor()

        if rebuild:
            cur.execute(
                "DELETE FROM file_meta WHERE cli_name = ? AND origin = 'discovered';",
                (cli_name,),
            )

        # 1. Symmetric orphan pruning scoped to provider and origin='discovered'
        if discovery_complete:
            cur.execute(
                "SELECT file_path FROM file_meta WHERE cli_name = ? AND origin = 'discovered';",
                (cli_name,),
            )
            discovered_cached = {row[0] for row in cur.fetchall()}
            orphans = discovered_cached - disk_file_set
            if orphans:
                cur.executemany(
                    "DELETE FROM file_meta WHERE file_path = ? AND cli_name = ? AND origin = 'discovered';",
                    [(f, cli_name) for f in orphans],
                )
        else:
            sys.stderr.write(
                f"Warning: Incomplete directory discovery for '{cli_name}'; skipping orphan pruning.\n"
            )

        # 2. Check each disk file, flip provenance before stat gate, then apply stat gate
        files_to_process: list[tuple[str, float, int]] = []
        for fpath in disk_files:
            other_owner = cur.execute(
                "SELECT cli_name FROM file_meta WHERE file_path = ? AND cli_name != ? LIMIT 1;",
                (fpath, cli_name),
            ).fetchone()
            if other_owner:
                sys.stderr.write(
                    f"Warning: Path {fpath} discovered for '{cli_name}' is also owned by '{other_owner[0]}'.\n"
                )

            try:
                st = os.stat(fpath)
                mtime = st.st_mtime
                size = st.st_size
            except (PermissionError, OSError) as e:
                sys.stderr.write(f"Warning: Cannot stat {fpath}: {e}\n")
                continue

            cur.execute(
                "SELECT mtime, size, origin FROM file_meta WHERE file_path = ? AND cli_name = ?;",
                (fpath, cli_name),
            )
            row = cur.fetchone()
            if row is not None and row[2] == "imported":
                cur.execute(
                    "UPDATE file_meta SET origin = 'discovered' WHERE file_path = ? AND cli_name = ?;",
                    (fpath, cli_name),
                )

            if row is None or rebuild or row[0] != mtime or row[1] != size:
                files_to_process.append((fpath, mtime, size))

        # 3. Process modified or new files
        for fpath, mtime, size in files_to_process:
            records = parser(fpath)
            has_prior_aggregates = (
                cur.execute(
                    "SELECT 1 FROM file_aggregates WHERE file_path = ? AND cli_name = ? LIMIT 1;",
                    (fpath, cli_name),
                ).fetchone()
                is not None
            )

            if records:
                cur.execute(
                    """
                    INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at)
                    VALUES (?, ?, 'discovered', ?, ?, ?)
                    ON CONFLICT(cli_name, file_path) DO UPDATE SET
                        origin = 'discovered',
                        mtime = excluded.mtime,
                        size = excluded.size,
                        processed_at = excluded.processed_at;
                    """,
                    (cli_name, fpath, mtime, size, now_iso),
                )
                cur.execute(
                    "DELETE FROM file_aggregates WHERE file_path = ? AND cli_name = ?;",
                    (fpath, cli_name),
                )
                cur.executemany(
                    """
                    INSERT INTO file_aggregates (
                        cli_name, file_path, date, hour, model, reasoning_tier,
                        input_tokens, cache_read_tokens, output_tokens, turns
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    [
                        (
                            r["cli_name"],
                            r["file_path"],
                            r["date"],
                            r["hour"],
                            r["model"],
                            r["reasoning_tier"],
                            r["input_tokens"],
                            r["cache_read_tokens"],
                            r["output_tokens"],
                            r["turns"],
                        )
                        for r in records
                    ],
                )
            elif has_prior_aggregates:
                sys.stderr.write(
                    f"Warning: Parser yielded zero records for {fpath}, keeping existing aggregates.\n"
                )
            else:
                cur.execute(
                    """
                    INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at)
                    VALUES (?, ?, 'discovered', ?, ?, ?)
                    ON CONFLICT(cli_name, file_path) DO UPDATE SET
                        origin = 'discovered',
                        mtime = excluded.mtime,
                        size = excluded.size,
                        processed_at = excluded.processed_at;
                    """,
                    (cli_name, fpath, mtime, size, now_iso),
                )
def discover_transcript_files(brain_dir: str, errors: list[str] | None = None) -> list[str]:
    """
    Discover all transcript.jsonl files under brain_dir, gracefully catching
    PermissionError and OSError via os.walk onerror.
    """
    files: list[str] = []
    if not os.path.exists(brain_dir):
        return files

    def _on_error(err: OSError) -> None:
        msg = f"Warning: Directory discovery error at {getattr(err, 'filename', brain_dir)}: {err}\n"
        sys.stderr.write(msg)
        if errors is not None:
            errors.append(str(err))

    try:
        for root, dirs, fnames in os.walk(brain_dir, onerror=_on_error):
            if "transcript.jsonl" in fnames:
                p = os.path.join(root, "transcript.jsonl")
                files.append(p)
    except (PermissionError, OSError) as e:
        sys.stderr.write(f"Warning: Directory discovery error at {brain_dir}: {e}\n")
        if errors is not None:
            errors.append(str(e))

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

    records = list(file_records.values())
    for r in records:
        r["cli_name"] = "agy"
    return records




def discover_qwen_chat_files(qwen_dir: str, errors: list[str] | None = None) -> list[str]:
    """
    Discover Qwen Code transcripts under qwen_dir, gracefully catching PermissionError/OSError.

    Qwen Code writes session logs to projects/<project>/chats/<session>.jsonl and sub-agent
    sidechains to projects/<project>/subagents/<session>/agent-*.jsonl. Both carry usageMetadata
    and sidechain usage is not duplicated into the parent chat file, so both are ingested. The
    per-request ledger under usage/ is an aggregate, not a transcript, and is excluded.
    """
    files: list[str] = []
    if not os.path.exists(qwen_dir):
        return files

    def _on_error(err: OSError) -> None:
        msg = f"Warning: Directory discovery error at {getattr(err, 'filename', qwen_dir)}: {err}\n"
        sys.stderr.write(msg)
        if errors is not None:
            errors.append(str(err))

    try:
        for root, dirs, fnames in os.walk(qwen_dir, onerror=_on_error):
            parts = os.path.relpath(root, qwen_dir).split(os.sep)
            if not QWEN_TRANSCRIPT_DIRS.intersection(parts):
                continue
            for fname in fnames:
                if fname.endswith(".jsonl"):
                    files.append(os.path.join(root, fname))
    except (PermissionError, OSError) as e:
        sys.stderr.write(f"Warning: Directory discovery error at {qwen_dir}: {e}\n")
        if errors is not None:
            errors.append(str(e))

    return sorted(files)


def _qwen_event_is_final_answer(event: dict) -> bool:
    """True when an assistant event carries visible answer text and no pending tool call."""
    message = event.get("message")
    if not isinstance(message, dict):
        return False
    parts = message.get("parts")
    if not isinstance(parts, list):
        return False

    has_visible_text = False
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("functionCall") or part.get("function_call"):
            return False
        text = part.get("text")
        if isinstance(text, str) and text.strip() and not part.get("thought"):
            has_visible_text = True
    return has_visible_text


def parse_qwen_chat_file(file_path: str) -> list[dict]:
    """
    Stream a Qwen Code transcript and aggregate assistant usageMetadata per (date, hour, model).

    Mapping (verified against real records): totalTokenCount == promptTokenCount +
    candidatesTokenCount, cachedContentTokenCount is a subset of promptTokenCount, and
    thoughtsTokenCount is a subset of candidatesTokenCount. Therefore input = prompt - cached,
    cache_read = cached, output = candidates (thoughts already included).

    Every assistant event carrying usageMetadata contributes tokens, including thought-only and
    tool-call steps; only a visible final answer (no pending functionCall) increments turns.
    """
    file_records: dict[tuple[str, int, str, str], dict] = {}

    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as fp:
            for line in fp:
                line_str = line.strip()
                if not line_str or '"usageMetadata"' not in line_str:
                    continue

                try:
                    event = json.loads(line_str)
                except Exception:
                    continue

                if not isinstance(event, dict) or event.get("type") != "assistant":
                    continue

                usage = event.get("usageMetadata")
                if not isinstance(usage, dict):
                    continue

                try:
                    prompt_tokens = int(usage.get("promptTokenCount") or 0)
                    cached_tokens = int(usage.get("cachedContentTokenCount") or 0)
                    candidate_tokens = int(usage.get("candidatesTokenCount") or 0)
                    reported_total = int(usage.get("totalTokenCount") or 0)
                except (ValueError, TypeError):
                    continue

                if prompt_tokens == 0 and cached_tokens == 0 and candidate_tokens == 0:
                    continue

                input_tokens = max(0, prompt_tokens - cached_tokens)
                cache_read_tokens = max(0, cached_tokens)
                output_tokens = max(0, candidate_tokens)
                total_tokens = reported_total if reported_total > 0 else (prompt_tokens + candidate_tokens)

                raw_model = event.get("model")
                if not isinstance(raw_model, str) or not raw_model.strip():
                    message = event.get("message")
                    if isinstance(message, dict):
                        raw_model = message.get("model")
                model_name, reasoning_tier = format_qwen_model_name(raw_model)

                date_str, hour_int = parse_timestamp_local(event.get("timestamp"))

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
                if _qwen_event_is_final_answer(event):
                    rec["turns"] += 1
    except (PermissionError, OSError) as e:
        sys.stderr.write(f"Warning: Could not read {file_path}: {e}\n")

    records = list(file_records.values())
    for r in records:
        r["cli_name"] = "qwen"
    return records


PROVIDER_REGISTRY = {
    "agy": {
        "display_name": "Antigravity",
        "badge": "AGY // METRICS",
        "empty_state": "NO ANTIGRAVITY TRANSCRIPTS DETECTED",
        "color": "#3498db",
        "default_dir": "~/.gemini/antigravity-cli/brain",
        "discover": discover_transcript_files,
        "parser": parse_transcript_file,
    },
    "qwen": {
        "display_name": "Qwen",
        "badge": "QWEN // METRICS",
        "empty_state": "NO QWEN CODE TRANSCRIPTS DETECTED",
        "color": "#2ecc71",
        "default_dir": "~/.qwen/projects",
        "discover": discover_qwen_chat_files,
        "parser": parse_qwen_chat_file,
    },
}



def query_analytics_data_with_providers(conn, providers=None):
    """Query SQLite and format pre-aggregated payload per provider in registry order (DB-only last)."""
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT cli_name FROM file_aggregates ORDER BY cli_name;")
    db_providers = [row[0] for row in cur.fetchall()]
    selected = set(db_providers) if providers is None else (set(providers) & set(db_providers))

    registry_order = list(PROVIDER_REGISTRY.keys())
    ordered_providers = [p for p in registry_order if p in selected] + sorted(
        p for p in selected if p not in PROVIDER_REGISTRY
    )

    result = {"providers": {}, "generated_at": datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")}

    for cli_name in ordered_providers:
        meta = PROVIDER_REGISTRY.get(cli_name, {})
        display_name = meta.get("display_name", cli_name.capitalize())
        badge = meta.get("badge", f"{cli_name.upper()} // METRICS")
        empty_state = meta.get("empty_state", f"NO {cli_name.upper()} TRANSCRIPTS DETECTED")
        color = meta.get("color", "#888")
        
        cur.execute("""
            SELECT date, hour, model, reasoning_tier,
                   SUM(input_tokens), SUM(cache_read_tokens), SUM(output_tokens), SUM(total_tokens), SUM(turns)
            FROM file_aggregates
            WHERE cli_name = ?
            GROUP BY date, hour, model, reasoning_tier
            ORDER BY date ASC, hour ASC;
        """, (cli_name,))
        rows = cur.fetchall()
        
        daily_map, hourly_map, detected_models = {}, {}, set()
        for ds, h, m, t, inp, cached, out, tot, trn in rows:
            detected_models.add((m, t))
            sk = f"{m} ({t})" if t != "default" else m
            hk = f"{h:02d}"
            if ds not in daily_map: daily_map[ds] = {}
            if sk not in daily_map[ds]:
                daily_map[ds][sk] = {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "total_tokens": 0, "turns": 0}
            dr = daily_map[ds][sk]
            dr["input_tokens"] += int(inp or 0); dr["cache_read_tokens"] += int(cached or 0)
            dr["output_tokens"] += int(out or 0); dr["total_tokens"] += int(tot or 0); dr["turns"] += int(trn or 0)
            if ds not in hourly_map: hourly_map[ds] = {f"{x:02d}": {} for x in range(24)}
            if sk not in hourly_map[ds][hk]:
                hourly_map[ds][hk][sk] = {"input_tokens": 0, "cache_read_tokens": 0, "output_tokens": 0, "total_tokens": 0, "turns": 0}
            hr = hourly_map[ds][hk][sk]
            hr["input_tokens"] += int(inp or 0); hr["cache_read_tokens"] += int(cached or 0)
            hr["output_tokens"] += int(out or 0); hr["total_tokens"] += int(tot or 0); hr["turns"] += int(trn or 0)
        
        sm = sorted(detected_models, key=lambda x: (x[0], x[1]))
        models = []
        for idx, (m, t) in enumerate(sm):
            sk = f"{m} ({t})" if t != "default" else m
            col = TERMINAL_PALETTE[idx % len(TERMINAL_PALETTE)]
            models.append({"key": sk, "model": m, "tier": t, "color": col})
        
        result["providers"][cli_name] = {
            "display_name": display_name, "badge": badge, "empty_state": empty_state, "color": color,
            "daily": daily_map, "hourly": hourly_map, "models": models, "generated_at": result["generated_at"]
        }
    return result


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


def _normalise_providers(data: dict) -> dict[str, dict]:
    """Return the {provider: dataset} map; flat payloads without 'providers' are rejected."""
    if not isinstance(data, dict) or not isinstance(data.get("providers"), dict):
        raise ValueError("Analytics payload must contain a 'providers' dict.")
    return {str(key): val for key, val in data["providers"].items() if isinstance(val, dict)}


def generate_html_report(data: dict, output_path: str) -> None:
    """Generate terminal dark-mode HTML report with Apache ECharts (loaded from jsDelivr CDN)."""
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
        "providers": _normalise_providers(data),
        "openrouter_models": or_models if isinstance(or_models, list) else [],
        "fx_rates": {"USD": 1.0, "AUD": clean_aud},
    }
    json_data_str = json.dumps(payload).replace("<", "\\u003c")

    tpl_candidates = [
        os.path.join(os.path.dirname(os.path.realpath(__file__)), "template.html"),
        os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "token-analytics", "template.html"),
    ]
    tpl_path = next((p for p in tpl_candidates if os.path.isfile(p)), None)
    if not tpl_path:
        raise FileNotFoundError(f"HTML template not found in: {', '.join(tpl_candidates)}")
    with open(tpl_path, "r", encoding="utf-8") as fp:
        html_content = fp.read().replace("__DATA_JSON__", json_data_str)
    with open(output_path, "w", encoding="utf-8") as fp:
        fp.write(html_content)


def _open_read_only_cache(cache_path: str) -> sqlite3.Connection:
    """Open an existing SQLite database strictly read-only via percent-encoded URI."""
    abs_path = normalise_path(cache_path)
    encoded = urllib.parse.quote(abs_path, safe="/")
    conn = sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def migrate_from_legacy_agy(
    target_conn: sqlite3.Connection,
    migrate_path: str,
    force: bool = False,
) -> None:
    """
    Replay legacy AGY data from brain/.token_cache.sqlite3 into target_conn
    with cli_name='agy' and origin='imported'. Source is opened strictly read-only.
    """
    resolved = normalise_path(migrate_path)
    if os.path.isdir(resolved):
        src_path = os.path.join(resolved, ".token_cache.sqlite3")
    else:
        src_path = resolved

    if not os.path.isfile(src_path):
        raise RuntimeError(f"Migration source not found: {src_path}")

    try:
        src_conn = _open_read_only_cache(src_path)
    except sqlite3.Error as e:
        raise RuntimeError(f"Cannot open migration source {src_path}: {e}") from e

    try:
        tables = {
            r[0]
            for r in src_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        if "file_meta" not in tables or "file_aggregates" not in tables:
            raise RuntimeError(
                f"Migration source {src_path} is missing file_meta or file_aggregates."
            )

        meta_cols = {r[1] for r in src_conn.execute("PRAGMA table_info(file_meta);").fetchall()}
        agg_cols = {r[1] for r in src_conn.execute("PRAGMA table_info(file_aggregates);").fetchall()}
        req_meta = {"file_path", "mtime", "size", "processed_at"}
        req_agg = {
            "file_path", "date", "hour", "model", "reasoning_tier",
            "input_tokens", "cache_read_tokens", "output_tokens", "turns",
        }
        if not req_meta.issubset(meta_cols) or not req_agg.issubset(agg_cols):
            raise RuntimeError(
                f"Migration source {src_path} lacks required legacy columns."
            )

        if not force:
            has_discovered = (
                target_conn.execute(
                    "SELECT 1 FROM file_meta WHERE cli_name = 'agy' AND origin = 'discovered' LIMIT 1;"
                ).fetchone()
                is not None
            )
            if has_discovered:
                raise RuntimeError(
                    "Refusing migration: target DB already has 'discovered' AGY rows. "
                    "Pass --force-migrate (with 'agy' in --sync) to overwrite."
                )
            target_max = target_conn.execute(
                "SELECT MAX(processed_at) FROM file_meta WHERE cli_name = 'agy';"
            ).fetchone()[0]
            src_max = src_conn.execute("SELECT MAX(processed_at) FROM file_meta;").fetchone()[0]
            if target_max and src_max and target_max > src_max:
                raise RuntimeError(
                    f"Refusing migration: target DB processed_at ({target_max}) is newer than "
                    f"source ({src_max}). Pass --force-migrate to override."
                )

        meta_rows = src_conn.execute(
            "SELECT file_path, mtime, size, processed_at FROM file_meta;"
        ).fetchall()
        valid_meta: list[tuple[str, str, float, int, str]] = []
        meta_paths: set[str] = set()
        for fpath, mtime, size, processed_at in meta_rows:
            if fpath is None:
                raise RuntimeError(f"Invalid NULL file_path in {src_path} file_meta.")
            meta_paths.add(fpath)
            valid_meta.append(("agy", fpath, float(mtime or 0.0), int(size or 0), str(processed_at or "")))

        agg_rows = src_conn.execute(
            """
            SELECT file_path, date, hour, model, reasoning_tier,
                   input_tokens, cache_read_tokens, output_tokens, turns
            FROM file_aggregates;
            """
        ).fetchall()

        grouped: dict[tuple[str, str, int, str, str], list[int]] = {}
        for fpath, dt, hr, mdl, tier, inp, cache_r, out, trn in agg_rows:
            if fpath not in meta_paths:
                sys.stderr.write(
                    f"Warning: Skipping orphan file_aggregates row in {src_path} for missing file_path={fpath!r}\n"
                )
                continue
            if fpath is None or dt is None or hr is None or mdl is None or tier is None:
                raise RuntimeError(
                    f"Invalid NULL PK column in {src_path} file_aggregates: "
                    f"({fpath!r}, {dt!r}, {hr!r}, {mdl!r}, {tier!r})"
                )
            if not isinstance(hr, int) or hr < 0 or hr > 23:
                raise RuntimeError(
                    f"Out-of-range hour {hr!r} in {src_path} file_aggregates for {fpath!r}"
                )
            key = (fpath, str(dt), hr, str(mdl), str(tier))
            if key not in grouped:
                grouped[key] = [0, 0, 0, 0]
            b = grouped[key]
            b[0] += int(inp or 0)
            b[1] += int(cache_r or 0)
            b[2] += int(out or 0)
            b[3] += int(trn or 0)
    finally:
        src_conn.close()

    with target_conn:
        target_conn.execute("DELETE FROM file_meta WHERE cli_name = 'agy';")
        target_conn.executemany(
            """
            INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at)
            VALUES (?, ?, 'imported', ?, ?, ?);
            """,
            valid_meta,
        )
        target_conn.executemany(
            """
            INSERT INTO file_aggregates (
                cli_name, file_path, date, hour, model, reasoning_tier,
                input_tokens, cache_read_tokens, output_tokens, turns
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                ("agy", k[0], k[1], k[2], k[3], k[4], v[0], v[1], v[2], v[3])
                for k, v in grouped.items()
            ],
        )


def _parse_provider_flag(raw: str, allowed: set[str], flag_name: str, allow_none: bool = False, allow_empty: bool = False) -> set[str]:
    val = raw.strip()
    if not val:
        if allow_empty:
            return set()
        raise ValueError(f"{flag_name} cannot be empty.")
    if val == "all":
        return set(allowed)
    if val == "none":
        if allow_none:
            return set()
        raise ValueError(f"{flag_name} does not accept 'none'.")
    parts = {p.strip() for p in val.split(",") if p.strip()}
    unknown = parts - allowed
    if unknown:
        raise ValueError(f"Unknown provider(s) for {flag_name}: {', '.join(sorted(unknown))}")
    return parts


def main() -> int:
    xdg_data_home = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    default_data_dir = os.path.join(xdg_data_home, "token-analytics")

    parser = argparse.ArgumentParser(description="Token Analytics CLI — Antigravity + Qwen Code")
    parser.add_argument(
        "--data-dir",
        default=default_data_dir,
        help=f"Data directory for unified DB (default: {default_data_dir})",
    )
    parser.add_argument("--db", default=None, help="Override DB path (default: <data-dir>/db.sqlite3)")
    parser.add_argument(
        "--sync",
        default="all",
        help="Providers to sync: 'all', 'none', 'agy', 'qwen', or comma-separated list (default: all)",
    )
    parser.add_argument(
        "--mode",
        default="all",
        help="Providers to display: 'all', 'agy', 'qwen', or comma-separated list (default: all)",
    )
    parser.add_argument(
        "--exclude-tabs",
        default="",
        help="Providers to exclude from tabs: 'agy', 'qwen', or comma-separated list (default: none)",
    )
    parser.add_argument(
        "--migrate-from",
        default=None,
        help="Replay legacy AGY data from brain/.token_cache.sqlite3 (file or brain/ directory)",
    )
    parser.add_argument(
        "--force-migrate",
        action="store_true",
        help="Allow --migrate-from to overwrite existing discovered/newer AGY rows (requires 'agy' in --sync)",
    )
    parser.add_argument(
        "--rebuild",
        default="",
        help="Providers to rebuild: 'all', 'none', 'agy', 'qwen', or comma-separated list (default: none)",
    )
    parser.add_argument("--agy-dir", default=None, help="Override AGY transcript directory")
    parser.add_argument("--qwen-dir", default=None, help="Override Qwen transcript directory")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip network fetches (OpenRouter models, FX rate)",
    )
    parser.add_argument("--output", default=None, help="Output HTML path (default: <data-dir>/token_analytics.html)")
    parser.add_argument("--no-open", action="store_true", help="Do not open HTML in default browser automatically")

    args = parser.parse_args()

    data_dir = normalise_path(args.data_dir)
    db_path = normalise_path(args.db) if args.db else os.path.join(data_dir, "db.sqlite3")
    output_path = normalise_path(args.output) if args.output else os.path.join(data_dir, "token_analytics.html")

    registry_ids = set(PROVIDER_REGISTRY.keys())
    is_sync_none = args.sync.strip() == "none"

    try:
        sync_providers = _parse_provider_flag(args.sync, registry_ids, "--sync", allow_none=True)
        rebuild_providers = _parse_provider_flag(
            args.rebuild, registry_ids, "--rebuild", allow_none=True, allow_empty=True
        )
    except ValueError as e:
        sys.stderr.write(f"Error: {e}\n")
        return 1

    if is_sync_none and (rebuild_providers or args.migrate_from):
        sys.stderr.write("Error: --sync=none cannot be combined with --rebuild or --migrate-from\n")
        return 1

    if args.force_migrate:
        if not args.migrate_from:
            sys.stderr.write("Error: --force-migrate requires --migrate-from\n")
            return 1
        if "agy" not in sync_providers:
            sys.stderr.write("Error: --force-migrate requires 'agy' to be included in --sync\n")
            return 1

    source_dirs: dict[str, str] = {}
    explicit_dirs = {"agy": args.agy_dir, "qwen": args.qwen_dir}
    for pid, meta in PROVIDER_REGISTRY.items():
        if explicit_dirs.get(pid):
            d = normalise_path(explicit_dirs[pid])
            if not os.path.isdir(d):
                sys.stderr.write(f"Error: Explicit --{pid}-dir does not exist: {d}\n")
                return 1
            source_dirs[pid] = d
        else:
            source_dirs[pid] = normalise_path(meta["default_dir"])

    print(f"[*] Data directory:  {data_dir}")
    print(f"[*] Unified DB:      {db_path}")

    if is_sync_none:
        if not os.path.isfile(db_path):
            sys.stderr.write(f"Error: Database not found at {db_path} (required for --sync=none)\n")
            return 1
        try:
            conn = _open_read_only_cache(db_path)
            verify_schema(conn, db_path)
        except (sqlite3.Error, RuntimeError) as e:
            sys.stderr.write(f"Error: {e}\n")
            return 1
    else:
        os.makedirs(data_dir, exist_ok=True)
        try:
            conn = init_db(db_path)
        except (sqlite3.Error, RuntimeError) as e:
            sys.stderr.write(f"Error: {e}\n")
            return 1

        try:
            if args.migrate_from:
                print(f"[*] Migrating from:  {normalise_path(args.migrate_from)}")
                migrate_from_legacy_agy(conn, args.migrate_from, force=args.force_migrate)

            # Runtime order: migration -> rebuild -> sync
            for pid in rebuild_providers:
                sdir = source_dirs[pid]
                if os.path.isdir(sdir):
                    print(f"[*] Rebuilding {pid} from: {sdir}")
                    errs: list[str] = []
                    files = PROVIDER_REGISTRY[pid]["discover"](sdir, errors=errs)
                    _sync_files_to_db(
                        conn,
                        files,
                        PROVIDER_REGISTRY[pid]["parser"],
                        cli_name=pid,
                        rebuild=True,
                        discovery_complete=(len(errs) == 0),
                    )
                else:
                    sys.stderr.write(f"Warning: {pid} source directory not found: {sdir}; skipping rebuild.\n")

            for pid in sync_providers - rebuild_providers:
                sdir = source_dirs[pid]
                if os.path.isdir(sdir):
                    print(f"[*] Syncing {pid} from: {sdir}")
                    errs = []
                    files = PROVIDER_REGISTRY[pid]["discover"](sdir, errors=errs)
                    _sync_files_to_db(
                        conn,
                        files,
                        PROVIDER_REGISTRY[pid]["parser"],
                        cli_name=pid,
                        rebuild=False,
                        discovery_complete=(len(errs) == 0),
                    )
                else:
                    sys.stderr.write(f"Warning: {pid} source directory not found: {sdir}; skipping sync.\n")
        except (sqlite3.Error, RuntimeError) as e:
            conn.close()
            sys.stderr.write(f"Error: {e}\n")
            return 1

    try:
        db_providers = {
            r[0] for r in conn.execute("SELECT DISTINCT cli_name FROM file_aggregates;").fetchall()
        }
        display_allowed = registry_ids | db_providers
        mode_providers = _parse_provider_flag(args.mode, display_allowed, "--mode")
        exclude_providers = _parse_provider_flag(
            args.exclude_tabs, display_allowed, "--exclude-tabs", allow_empty=True
        )
        data = query_analytics_data_with_providers(conn, mode_providers - exclude_providers)
    except (sqlite3.Error, ValueError) as e:
        conn.close()
        sys.stderr.write(f"Error: {e}\n")
        return 1
    finally:
        conn.close()

    if not data.get("providers"):
        data = {
            "providers": {},
            "openrouter_models": [],
            "fx_rates": {"USD": 1.0, "AUD": None},
        }

    if args.offline:
        print("[*] Offline mode: skipping network fetches")
        openrouter_models = []
        fx_rates = {"USD": 1.0, "AUD": None}
    else:
        openrouter_models = fetch_openrouter_models()
        aud_rate = fetch_usd_aud_rate()
        fx_rates = {"USD": 1.0, "AUD": aud_rate}

    data["openrouter_models"] = openrouter_models
    data["fx_rates"] = fx_rates

    generate_html_report(data, output_path)
    print(f"[*] Output report:   {output_path}")

    if not args.no_open:
        try:
            webbrowser.open(f"file://{output_path}")
        except Exception as e:
            sys.stderr.write(f"Note: Could not open browser automatically: {e}\n")

    return 0

if __name__ == "__main__":
    sys.exit(main())
