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

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Token Analytics // Antigravity + Qwen</title>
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
      flex-direction: column;
      align-items: stretch;
      padding: 8px 14px;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 8px;
      gap: 8px;
      flex-shrink: 0;
    }}
    .header-row {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }}
    /* Provider Tab Strip */
    .tabs {{
      display: flex;
      align-items: center;
      gap: 6px;
      padding-bottom: 7px;
      border-bottom: 1px solid var(--border);
    }}
    .tab {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 3px 10px;
      border: 1px solid var(--border-focus);
      border-radius: 5px;
      background: #131b2e;
      color: var(--text-muted);
      font-family: inherit;
      font-size: 11px;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab:hover {{
      border-color: var(--cyan);
      color: var(--text);
    }}
    .tab .dot {{
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--text-dim);
    }}
    .tab[data-provider="qwen"] .dot {{
      background: var(--purple);
    }}
    .tab.active {{
      border-color: var(--cyan);
      background: rgba(56, 189, 248, 0.12);
      color: #fff;
      font-weight: 700;
    }}
    .tab.active .dot {{
      background: var(--cyan);
    }}
    .tab[data-provider="qwen"].active {{
      border-color: var(--purple);
      background: rgba(167, 139, 250, 0.14);
    }}
    .tab[data-provider="qwen"].active .dot {{
      background: var(--purple);
    }}
    .tabs-hint {{
      margin-left: auto;
      font-size: 10px;
      color: var(--text-dim);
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
      <div class="tabs" id="provider-tabs">
        <span class="tabs-hint">tab switch swaps dataset + model list</span>
      </div>
      <div class="header-row">
        <div class="logo-area">
          <span class="logo-tag" id="logo-tag">AGY // METRICS</span>
          <span class="logo-title" id="logo-title">Token Analytics</span>
        </div>
        <div class="nav-controls">
          <button class="btn" id="btn-prev-year">&lt;&lt; Year</button>
          <button class="btn" id="btn-prev-week">&lt; Week</button>
          <button class="btn btn-active" id="btn-today">Today</button>
          <button class="btn" id="btn-next-week">Week &gt;</button>
          <button class="btn" id="btn-next-year">Year &gt;&gt;</button>
          <input type="date" id="date-picker">
        </div>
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

    // Provider datasets
    const PROVIDERS = (DATA.providers && typeof DATA.providers === 'object') ? DATA.providers : {{}};
    function getProviderMeta(key) {{
      if (!key) {{
        return {{ label: 'No Data', badge: 'NO DATA // METRICS', empty: 'NO PROVIDER DATA AVAILABLE', color: '#888' }};
      }}
      const ds = PROVIDERS[key];
      if (ds && typeof ds === 'object') {{
        return {{
          label: ds.display_name || key,
          badge: ds.badge || `${{key.toUpperCase()}} // METRICS`,
          empty: ds.empty_state || `NO ${{key.toUpperCase()}} TRANSCRIPTS DETECTED`,
          color: ds.color || '#888'
        }};
      }}
      return {{
        label: key,
        badge: `${{key.toUpperCase()}} // METRICS`,
        empty: `NO ${{key.toUpperCase()}} TRANSCRIPTS DETECTED`,
        color: '#888'
      }};
    }}
    let activeProvider = Object.keys(PROVIDERS)[0] || null;

    function providerData() {{
      const ds = activeProvider ? PROVIDERS[activeProvider] : null;
      return {{
        daily: (ds && ds.daily) || {{}},
        hourly: (ds && ds.hourly) || {{}},
        models: (ds && ds.models) || []
      }};
    }}

    // State (provider-scoped; rebuilt on tab switch)
    let activeFilters = new Set(providerData().models.map(m => m.key));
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

    let activeDate = (() => {{
      const dates = Object.keys(providerData().daily);
      return dates.length > 0 ? dates.sort().pop() : formatLocalDate(new Date());
    }})();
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
      const daily = providerData().daily;
      dates.forEach(ds => {{
        for (const [key, m] of Object.entries(daily[ds] || {{}})) {{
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
      const models = providerData().models;
      if (models.length === 0) {{
        container.innerHTML = '<span style="color: var(--text-dim); font-size: 11px;">No models detected</span>';
        return;
      }}
      models.forEach(m => {{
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
      const dayData = providerData().daily[activeDate] || {{}};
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
      const daily = providerData().daily;
      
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
        const dayMap = daily[ds] || {{}};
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
      const models = providerData().models;
      if (models.length === 0) {{
        chartBox.innerHTML = `<div class="empty-banner">> ${{getProviderMeta(activeProvider).empty}} &lt;</div>`;
        return;
      }}
      if (typeof echarts === 'undefined') {{
        chartBox.innerHTML = `<div class="empty-banner">> CHARTS UNAVAILABLE (ECHARTS CDN NOT LOADED) &lt;</div>`;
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

      const series = models.filter(m => activeFilters.has(m.key)).map(m => {{
        const vals = weekDays.map(ds => {{
          const metrics = (providerData().daily[ds] || {{}})[m.key];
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
        grid: {{ left: 12, right: 20, top: 20, bottom: 24, containLabel: true }},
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
      const models = providerData().models;
      if (models.length === 0) {{
        chartBox.innerHTML = `<div class="empty-banner">> ${{getProviderMeta(activeProvider).empty}} &lt;</div>`;
        return;
      }}
      if (typeof echarts === 'undefined') {{
        chartBox.innerHTML = `<div class="empty-banner">> CHARTS UNAVAILABLE (ECHARTS CDN NOT LOADED) &lt;</div>`;
        return;
      }}

      if (!hourlyChart) {{
        hourlyChart = echarts.init(chartBox, 'dark');
      }}

      const hours = Array.from({{ length: 24 }}, (_, i) => String(i).padStart(2, '0'));
      const xLabels = hours.map(h => `${{h}}:00`);
      const dayHourly = providerData().hourly[activeDate] || {{}};

      const series = models.filter(m => activeFilters.has(m.key)).map(m => {{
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
        grid: {{ left: 12, right: 20, top: 20, bottom: 24, containLabel: true }},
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
      providerData().models.forEach(m => activeFilters.add(m.key));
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

    // Provider switch
    function switchProvider(key) {{
      if (!PROVIDERS[key] || key === activeProvider) return;
      activeProvider = key;

      // Reset provider-scoped view state
      activeFilters = new Set(providerData().models.map(m => m.key));
      const dates = Object.keys(providerData().daily);
      activeDate = dates.length > 0 ? dates.sort().pop() : formatLocalDate(new Date());
      viewMonth = parseLocalDate(activeDate);

      // Dispose instead of re-using: stale series/options must not leak across providers
      if (weeklyChart) {{ weeklyChart.dispose(); weeklyChart = null; }}
      if (hourlyChart) {{ hourlyChart.dispose(); hourlyChart = null; }}
      document.getElementById('weekly-chart').innerHTML = '';
      document.getElementById('hourly-chart').innerHTML = '';

      document.querySelectorAll('#provider-tabs .tab').forEach(tab => {{
        tab.classList.toggle('active', tab.dataset.provider === activeProvider);
      }});
      document.getElementById('logo-tag').textContent = getProviderMeta(activeProvider).badge;

      renderFilterChips();
      updateAllViews();
    }}

    function renderProviderTabs() {{
      const container = document.getElementById('provider-tabs');
      if (!container) return;
      const hint = container.querySelector('.tabs-hint');
      container.querySelectorAll('.tab').forEach(el => el.remove());
      const keys = Object.keys(PROVIDERS);
      keys.forEach(k => {{
        const meta = getProviderMeta(k);
        const btn = document.createElement('button');
        btn.className = 'tab' + (k === activeProvider ? ' active' : '');
        btn.dataset.provider = k;
        btn.id = `tab-${{k}}`;
        btn.innerHTML = `<span class="dot" style="background:${{meta.color}}"></span>${{meta.label}}`;
        btn.onclick = () => switchProvider(k);
        if (hint) container.insertBefore(btn, hint);
        else container.appendChild(btn);
      }});
    }}

    // Boot
    renderProviderTabs();
    document.getElementById('logo-tag').textContent = getProviderMeta(activeProvider).badge;
    if (activeProvider === null) {{
      const wk = document.getElementById('weekly-chart');
      const hr = document.getElementById('hourly-chart');
      if (wk) wk.innerHTML = `<div class="empty-banner">> ${{getProviderMeta(null).empty}} &lt;</div>`;
      if (hr) hr.innerHTML = `<div class="empty-banner">> ${{getProviderMeta(null).empty}} &lt;</div>`;
    }} else {{
      renderFilterChips();
      syncCurrencyButtons();
      renderOpenRouterOptions();
      updateAllViews();
    }}
  </script>
</body>
</html>
"""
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
