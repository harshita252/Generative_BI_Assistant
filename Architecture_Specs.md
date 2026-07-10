# Technical Architecture & System Design Specification

### 1. Technology Stack
*   **Frontend UI:** Streamlit (v1.x+)
*   **Agentic Orchestration Framework:** LangGraph (StateGraph compilation)
*   **LLM Integration & Routing:** LangChain Google Gemini API (`langchain-google-genai`)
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
    *   **Node 2: SQL Generator:** System-prompted Gemini node tasked to write syntactically pristine PostgreSQL code. It only responds with standard ANSI/PostgreSQL SQL blocks.
    *   **Node 3: Execution Engine:** Connects via connection pooling, evaluates the query string for malicious keywords, and executes. Catches database exceptions. If an error is caught, it increments the retry count and populates the error log.
    *   **Node 4: Presentation Engine:** Takes the resulting DataFrame and executes two parallel tracks: one calls Gemini to write a corporate summary bullet list; the second dynamically creates a schema-aware Plotly object.

### 3. Security Boundary Controls
Before sending any SQL text to the database cursor, it must pass an automated parsing check:
*   Regex token check blocking strings containing: `DROP`, `DELETE`, `UPDATE`, `INSERT`, `ALTER`, `TRUNCATE`, `GRANT`.
*   Enforce connection execution through a specific read-only database user profile.