# Token Analytics

A zero-dependency Python CLI tool that parses, aggregates, and caches conversation transcript logs from multiple AI coding CLIs (Antigravity and Qwen Code) into a unified SQLite database (`~/.local/share/token-analytics/db.sqlite3`) and generates an interactive dark-mode HTML dashboard (`~/.local/share/token-analytics/token_analytics.html`).

> **Note:** Charts are rendered with Apache ECharts loaded from jsDelivr CDN, so network access is required in the browser for charts. `--offline` skips only the Python OpenRouter pricing and USD/AUD FX rate fetches.

## Usage

```bash
# Default: sync all available providers and open the HTML report
token-analytics

# Read-only report generation (no DB writes)
token-analytics --sync=none --offline --no-open

# Sync a single provider
token-analytics --sync=qwen --no-open

# Display specific tabs or exclude tabs
token-analytics --sync=none --mode=agy,qwen
token-analytics --sync=none --exclude-tabs=qwen

# Replay legacy Antigravity cache (read-only source)
token-analytics --migrate-from ~/.gemini/antigravity-cli/brain/.token_cache.sqlite3
```

## Tests

```bash
python3 test_token_analytics.py -v
```
