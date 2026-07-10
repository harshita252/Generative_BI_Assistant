# Technical Architecture & System Design Specification

### 1. Technology Stack
*   **Frontend UI:** Streamlit (v1.x+)
*   **Agentic Orchestration Framework:** LangGraph (StateGraph compilation)
*   **LLM Integration & Routing:** LangChain OpenAI-compatible client (`langchain-openai` `ChatOpenAI`), pointed at the OpenRouter API (`https://openrouter.ai/api/v1`), model configurable via `OPENROUTER_MODEL` (defaults to `openrouter/free`, OpenRouter's free-tier router)
*   **Database Engine & Driver:** PostgreSQL using `psycopg2-binary` or `SQLAlchemy`
*   **Data Manipulation & Visuals:** Pandas, Plotly / Altair

### 2. State & Node Architecture (LangGraph Execution)
The architecture must track conversation state using an explicit Pydantic-based `AgentState`.

               [ User Input ]
                      │
                      ▼
             ┌─────────────────┐
             │ 1. Ingest Schema│
             └────────┬────────┘
                      │
                      ▼
             ┌─────────────────┐
             │ 2. Generate SQL ◄─────────────────────────┐
             └────────┬────────┘                         │
                      │                                  │
                      ▼                                  │
             ┌─────────────────┐                         │
             │3. Execute & Validate                      │
             └────────┬────────┘                         │
                      │                                  │
             (Is SQL Valid?)                             │
              /           \                              │
            Yes            No (Error Detected) ──────────┘
            /
           ▼
 ┌──────────────────┐
 │ 4. Synthesize UI │
 └────────┬─────────┘
          │
          ▼
   [ Streamlit Render ]

*   **State Schema:**
    *   `user_question`: str
    *   `schema_metadata`: str
    *   `generated_sql`: str
    *   `query_results`: list (or DataFrame records)
    *   `error_log`: str (stores execution tracking traces)
    *   `retry_count`: int
    *   `text_response`: str
    *   `chart_spec`: dict

*   **Node Responsibilities:**
    *   **Node 1: Schema Ingestion:** Executes system catalog queries on `information_schema` to build a clean string mapping out primary keys, foreign keys, table structures, and sample distinct values for categorical fields.
    *   **Node 2: SQL Generator:** System-prompted LLM node (via OpenRouter) tasked to write syntactically pristine PostgreSQL code. It only responds with standard ANSI/PostgreSQL SQL blocks. Because the underlying dataset is a fixed historical snapshot rather than a live feed, this node is explicitly instructed to anchor any relative time phrase (e.g. "last quarter", "recent") to `MAX(order_purchase_timestamp)` in the data rather than the real-world clock date.
    *   **Node 3: Execution Engine:** Connects via connection pooling, evaluates the query string for malicious keywords, and executes. Catches database exceptions. If an error is caught, it increments the retry count and populates the error log.
    *   **Node 4: Presentation Engine:** Takes the resulting DataFrame and executes two parallel tracks: one calls the LLM to write a corporate summary bullet list; the second dynamically creates a schema-aware Plotly object.

*   **Node-Level Resiliency:** The `generate_sql` and `synthesize` nodes (in both the main and drill-down graphs) are wrapped with a LangGraph `RetryPolicy` (`langgraph.types.RetryPolicy`) using exponential backoff (5s initial interval, 2x factor, 5 max attempts, ~75s cumulative window), so transient upstream rate-limit responses from the free-tier LLM endpoint are retried automatically instead of surfacing as a hard failure.

### 3. Security Boundary Controls
Before sending any SQL text to the database cursor, it must pass an automated parsing check:
*   Regex token check blocking strings containing: `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `GRANT`.
*   Enforce connection execution through a specific read-only database user profile.