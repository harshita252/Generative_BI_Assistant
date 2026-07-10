# Generative BI Enterprise AI Chat Assistant

A text-to-SQL business intelligence chat assistant. Ask plain-English business questions and
get back a generated SQL query, an executive summary, and an interactive chart — all grounded
in a real PostgreSQL warehouse loaded from the [Olist Brazilian E-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

No Docker, no mock data — the warehouse is built from the real Olist CSVs with proper primary
and foreign keys, and every answer is generated live from that data.

## How it works

1. **Schema ingestion** — the agent introspects `information_schema` at request time to build a
   live description of the warehouse (tables, columns, keys, sample values). Nothing about the
   schema is hardcoded into the prompts.
2. **SQL generation** — an LLM (via OpenRouter) writes a single read-only PostgreSQL query
   against that schema, plus a plain-English explanation of what the query does.
3. **Execution & self-correction** — the query passes through a security guardrail (single
   SELECT/CTE statement only, no DDL/DML keywords, executed under a dedicated read-only
   Postgres role) and runs against the warehouse. If it fails, the error is fed back to the LLM
   for up to `MAX_RETRIES` correction attempts.
4. **Synthesis** — the result rows are summarized into an executive bullet-point answer and
   rendered as an interactive Plotly chart.

This flow is implemented as a [LangGraph](https://github.com/langchain-ai/langgraph)
`StateGraph` in `agent.py`, with a [Streamlit](https://streamlit.io) front end in `app.py`. See
`Architecture_Specs.md` for the full technical design and `PRD.md` for the product requirements.

## Features

- Conversational follow-ups (e.g. "now break that down by state")
- Sidebar filters (state, category, date range) and period-over-period comparison
- Row-count trust note and plain-English SQL explanation on every answer
- Click-to-drill-down: click a chart bar to see the underlying rows
- Clarifying questions when a request is genuinely ambiguous (metric or timeframe), with a
  sensible default used whenever one exists (e.g. defaults to top 10 without asking)
- Answer caching and a confidence indicator based on self-correction retry count

## Setup

### Prerequisites

- Python 3.11+
- PostgreSQL, running locally
- An [OpenRouter](https://openrouter.ai/keys) API key (free tier is supported)
- The 9 Olist CSVs from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce),
  placed in `./data/`

### Steps

1. Create and activate a virtual environment, then install dependencies:
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in your own values:
   ```
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   OPENROUTER_MODEL=openrouter/free
   PG_HOST=localhost
   PG_PORT=5432
   PG_DB=olist_warehouse
   PG_ADMIN_USER=postgres
   PG_ADMIN_PASSWORD=your_postgres_password
   PG_READONLY_USER=olist_readonly
   PG_READONLY_PASSWORD=choose_a_password
   DATA_DIR=./data
   MAX_RETRIES=3
   ```
3. Load the warehouse (creates the database, tables, constraints, and the read-only role, then
   loads all 9 CSVs):
   ```
   python etl_loader.py
   ```
4. Launch the app:
   ```
   streamlit run app.py
   ```
5. Ask a business question, e.g. *"What are the top 5 product categories by revenue?"*

To stop the app, go back to the terminal running it and press `Ctrl+C`. After any code change,
fully restart Streamlit (stop and re-run `streamlit run app.py`) rather than just refreshing the
browser — Python caches modules per process, so edits won't take effect otherwise.

## LLM provider

The agent talks to an LLM through `langchain-openai`'s `ChatOpenAI` client, pointed at
OpenRouter's OpenAI-compatible endpoint (`https://openrouter.ai/api/v1`) rather than OpenAI
directly. The model is configurable via `OPENROUTER_MODEL` in `.env`.

The default, `openrouter/free`, is OpenRouter's own router across its pool of free models —
it avoids getting stuck on one specific free model's rate limits, at the cost of occasional
inconsistency in instruction-following since different requests may be served by different
underlying models. Pinning to a single model (e.g. `qwen/qwen3-coder:free`) trades that
consistency back in exchange for being subject to that one model's own congestion.

Both the SQL-generation and synthesis LLM calls are wrapped in a LangGraph `RetryPolicy` with
exponential backoff, so transient `429` rate-limit responses from the free tier are retried
automatically before surfacing as an error.

## Deploying to production

Streamlit needs a persistent process (not a serverless platform like Vercel), and the
warehouse needs a reachable Postgres instance, so the deployment pairs
[Streamlit Community Cloud](https://streamlit.io/cloud) (free, deploys straight from this
GitHub repo) with a managed Postgres such as [Neon](https://neon.tech) (free tier).

1. Create a Neon project. Use the default database it gives you (typically `neondb`) rather
   than creating a new one — simpler, and avoids relying on `CREATE DATABASE` permissions
   against a managed provider.
2. Point `.env` at Neon (host/port/user/password from Neon's connection string) with
   `PG_DB=neondb` and `PG_SSLMODE=require` (Neon mandates SSL), then run `python etl_loader.py`
   once locally to load the warehouse into Neon.
3. Push the repo to GitHub (already excludes `.env` and the CSVs via `.gitignore`).
4. On Streamlit Community Cloud, create a new app pointed at this repo/branch and `app.py`.
5. In the app's "Secrets" settings, paste the same key/value pairs as your local `.env`
   (`OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, `PG_HOST`, `PG_PORT`, `PG_DB=neondb`,
   `PG_READONLY_USER`, `PG_READONLY_PASSWORD`, `PG_SSLMODE=require`) as flat TOML
   `KEY = "value"` lines — Streamlit Cloud exposes root-level secrets as environment variables
   automatically, so no code changes are needed for `os.getenv` to pick them up.
6. Deploy. Streamlit Cloud rebuilds from `requirements.txt` and restarts on every push to the
   watched branch.

## Data note

Olist's real order volume drops to near-zero in September–October 2018 — a genuine artifact
of the source dataset, not a bug. Dashboard KPIs anchor on the most recent month with at least
100 orders rather than the literal last date in the data, to avoid a misleading trend caused by
that tail-end drop-off. Because the dataset is a fixed historical snapshot (2016–2018) rather
than a live feed, the SQL-generation prompt is explicitly instructed to resolve relative time
phrases (e.g. "last quarter") against the data's own most recent date, not the real-world
clock.

## Security

- Every query is checked against a regex blocklist (`DROP`, `DELETE`, `UPDATE`, `INSERT`,
  `ALTER`, `TRUNCATE`, `GRANT`, `REVOKE`, `CREATE`) before execution.
- Only single SELECT/CTE statements are permitted — no multi-statement or DDL/DML queries.
- All queries execute under a dedicated read-only Postgres role (`PG_READONLY_USER`), separate
  from the admin credentials used only by the ETL loader.
