# Product Requirements Document (PRD)
## Generative BI Enterprise AI Chat Assistant (Text-to-SQL)

### 1. Product Overview
The Generative BI Assistant is an intelligent chat interface designed for executives and non-technical stakeholders to talk directly to a relational data warehouse. The application accepts natural language business questions, dynamically discovers the database schema, handles autonomous agentic SQL generation and self-correction, executes the query safely, and yields an executive summary alongside interactive visual charts.

### 2. Core Features & Capabilities
*   **Natural Language Querying:** Interprets free-form English questions regarding business metrics (e.g., revenue trends, product performance, geographical order distributions).
*   **Dynamic Schema Context Ingestion:** Discovers the target database catalog (tables, columns, types, foreign keys) dynamically to create context for the LLM without hardcoded strings.
*   **Self-Correction Loop:** If the database engine returns a syntax or structural error (e.g., missing column or invalid join), the agent reflects on the error message, inspects the schema, corrects the query, and re-executes.
*   **Dual-Format Response Generation:** Transforms raw SQL output tables into a clean, text-based executive summary alongside an interactive chart.
*   **Enterprise Security Guardrails:** Strict read-only query sanitization to prevent unauthorized data manipulation or structural injection.

### 3. Target Data & Schema Environment
*   **Dataset:** Olist Brazilian E-commerce Dataset (Real-world production relational data).
*   **Core Entities:** `customers`, `orders`, `order_items`, `order_payments`, `order_reviews`, `products`, `sellers`, `product_category_name_translation`.

### 4. Non-Functional Requirements
*   **Zero Containerization/Docker:** Application must run directly in a standard Python virtual environment using local host services.
*   **Production Code Standards:** All generated code must be clean, highly modular, self-documenting, and free from repetitive comments.