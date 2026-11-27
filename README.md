# Antigravity CLI (`agy`) Token Analytics & Cost Simulator

A lightweight, self-contained usage analytics dashboard and "what-if" API cost simulator built for **Antigravity CLI (`agy`)**. It turns local `agy` conversation transcript logs into an interactive, zero-scroll visual report and lets you benchmark your token consumption against live pay-as-you-go OpenRouter model pricing in AUD or USD.

---

## Screenshot

![Antigravity CLI Token Analytics Dashboard](./ui.png)

---

## How It Works

1. **Collects `agy` Transcript Telemetry & Caches Locally**
   - Scans Antigravity CLI (`agy`) conversation directories for JSONL transcript files (`transcript.jsonl`) and extracts completed model turns (`input_tokens`, `cache_read_tokens`, `output_tokens`, model, reasoning tier, and timestamp).
   - Stores pre-aggregated hourly and daily rollups in a local SQLite database using file modification times and sizes, so repeat runs only parse new or updated transcripts and automatically prune deleted ones.

2. **Adapting to Other AI Tools & Apps**
   - While tuned out of the box for `agy`'s `transcript.jsonl` format, the ingestion layer is intentionally decoupled from the SQLite cache and dashboard generator.
   - Any other AI CLI, IDE assistant, or custom app that emits JSONL telemetry (or exposes similar timestamp, model, and token fields) can adopt the same pipeline and dashboard simply by mapping its log fields into the parser.

3. **Fetches Live External Market Data (Run-Time Only)**
   - **OpenRouter Model Catalog:** Pulls the latest public models and per-token pricing (`prompt`, `completion`, and `input_cache_read` where published).
   - **Live Exchange Rate:** Fetches the current `USD → AUD` rate so costs can be viewed in Australian Dollars by default.
   - **Offline Resilience:** If either external service is unreachable, the script warns cleanly and still generates the full dashboard (falling back to USD if the exchange rate is unavailable).

4. **Generates a Standalone HTML Dashboard**
   - Bundles your aggregated usage metrics, OpenRouter pricing catalog, and FX rate into a single self-contained HTML file powered by Apache ECharts—no backend server required to view or share.

---

## Dashboard UI Features

### Top Summary & Navigation
- **Date Navigation:** Jump across weeks, years, today, or any specific date via the header controls.
- **KPI Strip:** Displays the active date alongside **Total Tokens**, **Fresh Prompt**, **Cached Tokens** (with Cache Hit Rate percentage), **Output Tokens**, and **Interaction Turns**.

### Left Control Rail
- **Compact Month Calendar Heatmap:** Displays daily activity at a glance using a **3-star rating** (`★` Low, `★★` Medium, `★★★` High) calculated from active-day percentiles within the viewed month. Hovering any day reveals its exact token count, and clicking jumps straight to that day.
- **OpenRouter Cost Simulator:**
  - **Searchable Model Picker:** Filter across all available OpenRouter models by name or ID.
  - **AUD / USD Currency Toggle:** Defaults to **AUD** (`A$`) when live FX data is available, with one-click switching to **USD** (`$`), or automatic USD fallback if offline.
  - **Per-1M Token Rates:** Shows `Input / 1M`, `Cache / 1M`, and `Output / 1M` rates for the selected model. Models that do not publish cache-read pricing display an amber **`⚠ N/A`** indicator so missing discounts are immediately obvious.
  - **Day, Week & Month Projections:** Estimates **Day**, **Week** (Mon–Sun), and **Month** (selected day's cost × days in that month) totals with individual `In`, `Cache`, and `Out` cost breakdowns.
- **Local Usage Filter:** Toggle individual `agy` models or reasoning tiers on and off; every KPI, calendar cell, chart, and cost calculation updates dynamically.

### Right Chart Stage
- **Symmetric Zero-Scroll Layout:** Both charts sit cleanly in a full-viewport layout aligned with the left rail, so clicking any calendar day updates everything on screen without scrolling.
- **Weekly Overview (Mon–Sun):** Stacked bar chart broken down by model/tier; clicking any bar selects that day and keeps the calendar synchronised.
- **Hourly Detail (00:00–23:00):** Stacked 24-hour breakdown for the selected day with detailed per-model tooltips (prompt, cached, hit rate, output, and turns).
