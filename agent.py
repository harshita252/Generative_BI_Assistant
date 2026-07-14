import json
import os
import re
import time
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any, Optional

import pandas as pd
import plotly.express as px
from dateutil.relativedelta import relativedelta
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.types import RetryPolicy
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "olist_warehouse")
PG_READONLY_USER = os.getenv("PG_READONLY_USER", "olist_readonly")
PG_READONLY_PASSWORD = os.getenv("PG_READONLY_PASSWORD", "change_me_readonly")
PG_SSLMODE = os.getenv("PG_SSLMODE", "")

MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "5"))

DATABASE_URL = (
    f"postgresql+psycopg2://{PG_READONLY_USER}:{PG_READONLY_PASSWORD}"
    f"@{PG_HOST}:{PG_PORT}/{PG_DB}"
    + (f"?sslmode={PG_SSLMODE}" if PG_SSLMODE else "")
)
engine = create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)

llm = ChatOpenAI(
    model=OPENROUTER_MODEL,
    api_key=OPENROUTER_API_KEY,
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
    default_headers={
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Generative BI Enterprise Assistant",
    },
)

LLM_RETRY_POLICY = RetryPolicy(
    retry_on=Exception, max_attempts=5, initial_interval=5.0, backoff_factor=2.0
)

FORBIDDEN_PATTERN = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|GRANT|REVOKE|CREATE)\b", re.IGNORECASE
)

KNOWN_TABLE_NAMES: tuple[str, ...] = (
    "customers",
    "orders",
    "order_items",
    "order_payments",
    "order_reviews",
    "products",
    "sellers",
    "geolocation",
    "product_category_name_translation",
)

SQL_SYSTEM_PROMPT = (
    "You are a senior PostgreSQL analyst embedded in an enterprise BI assistant. "
    "You write syntactically correct, read-only PostgreSQL SELECT queries and nothing else. "
    "You must only reference tables and columns present in the schema provided below. "
    "Always wrap your final query in a single ```sql code block with no additional commentary "
    "outside it. Immediately after the closing ``` of that code block, on its own new line, "
    "write exactly one line beginning with the literal text 'EXPLANATION:' followed by a "
    "single plain-English sentence describing what the query does in business terms (for "
    "example, which tables it joins, what it filters, and what it aggregates), with no SQL "
    "keywords, markdown, or additional lines after it. "
    "If a question does not specify how many results to return (for example, 'top products' "
    "with no number given), default to 10 without asking — never ask a clarifying question "
    "just to pin down a row count. "
    "If the business question is genuinely ambiguous about which METRIC to rank or aggregate "
    "by, in a way that would materially change the query or its results (for example, 'top "
    "products' without specifying by revenue, units sold, or order count — only ever propose "
    "metrics that actually exist in the schema below; this dataset has no cost data, so never "
    "propose or compute a profit/margin metric), or if it references a vague relative time "
    "period with no defined range, do not guess — instead respond with only a single line "
    "starting with the literal text 'CLARIFICATION_NEEDED:' followed by one concise "
    "clarifying question about the metric or timeframe (never about row count), and do not "
    "include any SQL code block or EXPLANATION line. Only do this when a reasonable default "
    "interpretation does not exist; prefer answering directly whenever one does. "
    "This database is a fixed historical snapshot of real e-commerce orders; it is not live "
    "and is never updated with new rows. Never use CURRENT_DATE, CURRENT_TIMESTAMP, NOW(), or "
    "any other reference to today's real-world date when resolving a relative time phrase "
    "(for example 'this month', 'last quarter', 'recent', 'year to date'). Instead, always "
    "compute MAX(order_purchase_timestamp) from the orders table within the same query and "
    "treat that value as the effective 'today' for any such relative time calculation. "
    "The products table has no product name field — only product_id, product_category_name, "
    "product_name_lenght, product_description_lenght (the last two are integer character "
    "counts, not text, and must never be selected or treated as a label), and physical "
    "dimensions. Whenever a query's result rows represent individual products (product_id is "
    "a selected or grouped-by column), also join product_category_name_translation and include "
    "its English category column aliased exactly as product_category, alongside product_id, so "
    "results remain human-readable."
    "\n\nDatabase schema:\n{schema}"
)

SUMMARY_SYSTEM_PROMPT = (
    "You are a corporate business intelligence analyst. Summarize the query result data into a "
    "concise executive bullet-point summary (4-6 bullets) that directly answers the business "
    "question. Use plain business language, cite concrete numbers from the data, and avoid "
    "mentioning SQL or databases. If precomputed comparison figures are provided in the user "
    "message, use those exact figures rather than recalculating them yourself. When result rows "
    "include both a product_id-style column and a product_category-style column, refer to each "
    "product by its category plus a short distinguishing fragment of its ID (for example, 'a "
    "Telefonia product, ID ending in f28b'), never the full raw ID string — this dataset has no "
    "separate product name field."
)


class AgentState(BaseModel):
    user_question: str
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    filter_context: str = ""
    comparison_mode: Optional[str] = None
    comparison_periods: dict[str, Any] = Field(default_factory=dict)
    schema_metadata: str = ""
    generated_sql: str = ""
    sql_explanation: str = ""
    clarification_question: Optional[str] = None
    llm_latency_ms: float = 0.0
    execution_time_ms: float = 0.0
    query_results: list[dict[str, Any]] = Field(default_factory=list)
    referenced_tables: list[str] = Field(default_factory=list)
    error_log: Optional[str] = None
    retry_count: int = 0
    text_response: str = ""
    chart_spec: dict[str, Any] = Field(default_factory=dict)
    chart_axis_fields: dict[str, str] = Field(default_factory=dict)


def ingest_schema_node(state: AgentState) -> dict[str, Any]:
    with engine.connect() as connection:
        tables = connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            )
        ).scalars().all()

        columns_by_table: dict[str, list[tuple[str, str]]] = {}
        columns_result = connection.execute(
            text(
                "SELECT table_name, column_name, data_type FROM information_schema.columns "
                "WHERE table_schema = 'public' ORDER BY table_name, ordinal_position"
            )
        )
        for table_name, column_name, data_type in columns_result:
            columns_by_table.setdefault(table_name, []).append((column_name, data_type))

        primary_keys: dict[str, set[str]] = {}
        pk_result = connection.execute(
            text(
                "SELECT tc.table_name, kcu.column_name "
                "FROM information_schema.table_constraints tc "
                "JOIN information_schema.key_column_usage kcu "
                "ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema "
                "WHERE tc.constraint_type = 'PRIMARY KEY' AND tc.table_schema = 'public'"
            )
        )
        for table_name, column_name in pk_result:
            primary_keys.setdefault(table_name, set()).add(column_name)

        foreign_keys: dict[str, list[tuple[str, str, str]]] = {}
        fk_result = connection.execute(
            text(
                "SELECT tc.table_name, kcu.column_name, ccu.table_name AS ref_table, "
                "ccu.column_name AS ref_column "
                "FROM information_schema.table_constraints tc "
                "JOIN information_schema.key_column_usage kcu "
                "ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema "
                "JOIN information_schema.constraint_column_usage ccu "
                "ON tc.constraint_name = ccu.constraint_name AND tc.table_schema = ccu.table_schema "
                "WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = 'public'"
            )
        )
        for table_name, column_name, ref_table, ref_column in fk_result:
            foreign_keys.setdefault(table_name, []).append((column_name, ref_table, ref_column))

        lines: list[str] = []
        for table_name in tables:
            lines.append(f"Table: {table_name}")
            for column_name, data_type in columns_by_table.get(table_name, []):
                tags: list[str] = []
                if column_name in primary_keys.get(table_name, set()):
                    tags.append("PRIMARY KEY")
                for fk_column, ref_table, ref_column in foreign_keys.get(table_name, []):
                    if fk_column == column_name:
                        tags.append(f"FK -> {ref_table}.{ref_column}")

                sample_note = ""
                if data_type in ("character varying", "text", "character"):
                    distinct_count = connection.execute(
                        text(f'SELECT COUNT(DISTINCT "{column_name}") FROM "{table_name}"')
                    ).scalar()
                    if distinct_count is not None and distinct_count <= 20:
                        sample_values = connection.execute(
                            text(f'SELECT DISTINCT "{column_name}" FROM "{table_name}" LIMIT 10')
                        ).scalars().all()
                        sample_note = f" Sample values: {sample_values}"

                tag_note = f" [{', '.join(tags)}]" if tags else ""
                lines.append(f"  - {column_name} ({data_type}){tag_note}{sample_note}")

        schema_metadata = "\n".join(lines)

    return {"schema_metadata": schema_metadata}


def get_filter_metadata() -> dict[str, Any]:
    with engine.connect() as connection:
        customer_states = connection.execute(
            text("SELECT DISTINCT customer_state FROM customers ORDER BY customer_state")
        ).scalars().all()

        category_rows = connection.execute(
            text(
                "SELECT product_category_name, product_category_name_english "
                "FROM product_category_name_translation "
                "ORDER BY product_category_name_english"
            )
        ).all()

        date_min, date_max = connection.execute(
            text(
                "SELECT MIN(order_purchase_timestamp)::date, MAX(order_purchase_timestamp)::date "
                "FROM orders"
            )
        ).one()

    return {
        "customer_states": list(customer_states),
        "category_lookup": [(row[0], row[1]) for row in category_rows],
        "date_min": date_min,
        "date_max": date_max,
    }


def get_table_row_counts(table_names: Sequence[str] = KNOWN_TABLE_NAMES) -> dict[str, int]:
    with engine.connect() as connection:
        return {
            table_name: connection.execute(text(f'SELECT COUNT(*) FROM "{table_name}"')).scalar()
            for table_name in table_names
        }


MIN_RELIABLE_MONTHLY_ORDERS = 100


def get_dashboard_kpis() -> dict[str, Any]:
    with engine.connect() as connection:
        monthly_counts = connection.execute(
            text(
                "SELECT DATE_TRUNC('month', order_purchase_timestamp)::date AS month, COUNT(*) "
                "FROM orders GROUP BY 1 ORDER BY 1"
            )
        ).all()

    reliable_months = [month for month, count in monthly_counts if count >= MIN_RELIABLE_MONTHLY_ORDERS]
    anchor_month = reliable_months[-1] if reliable_months else monthly_counts[-1][0]
    anchor_date = anchor_month + relativedelta(months=1) - timedelta(days=1)

    periods = compute_comparison_periods("previous_period", anchor_date)

    def period_metrics(start: str, end: str) -> dict[str, float]:
        with engine.connect() as connection:
            revenue, order_count = connection.execute(
                text(
                    "SELECT SUM(oi.price), COUNT(DISTINCT o.order_id) "
                    "FROM orders o JOIN order_items oi ON oi.order_id = o.order_id "
                    "WHERE o.order_purchase_timestamp BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).one()
            customer_count = connection.execute(
                text(
                    "SELECT COUNT(DISTINCT c.customer_unique_id) "
                    "FROM orders o JOIN customers c ON c.customer_id = o.customer_id "
                    "WHERE o.order_purchase_timestamp BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar()
            avg_review_score = connection.execute(
                text(
                    "SELECT AVG(r.review_score) FROM order_reviews r "
                    "JOIN orders o ON o.order_id = r.order_id "
                    "WHERE o.order_purchase_timestamp BETWEEN :start AND :end"
                ),
                {"start": start, "end": end},
            ).scalar()

        revenue = float(revenue or 0)
        order_count = int(order_count or 0)
        return {
            "revenue": revenue,
            "orders": order_count,
            "customers": int(customer_count or 0),
            "aov": revenue / order_count if order_count else 0.0,
            "review_score": float(avg_review_score or 0),
        }

    current = period_metrics(periods["current_start"], periods["current_end"])
    previous = period_metrics(periods["comparison_start"], periods["comparison_end"])

    def percent_change(current_value: float, previous_value: float) -> Optional[float]:
        if previous_value == 0:
            return None
        return ((current_value - previous_value) / previous_value) * 100

    deltas = {key: percent_change(current[key], previous[key]) for key in current}

    return {
        "current": current,
        "previous": previous,
        "deltas": deltas,
        "period_label": periods["current_label"],
    }


def get_confidence_level(retry_count: int) -> str:
    if retry_count <= 0:
        return "High"
    if retry_count == 1:
        return "Medium"
    return "Low"


def extract_referenced_tables(
    sql_text: str, known_table_names: Sequence[str] = KNOWN_TABLE_NAMES
) -> list[str]:
    known_lower = {name.lower() for name in known_table_names}

    cte_names = {
        name.lower()
        for name in re.findall(r'\bWITH\s+"?(\w+)"?\s+AS\s*\(', sql_text, re.IGNORECASE)
    }
    cte_names |= {
        name.lower()
        for name in re.findall(r',\s*"?(\w+)"?\s+AS\s*\(', sql_text, re.IGNORECASE)
    }

    candidates = re.findall(
        r'\b(?:FROM|JOIN)\s+(?:"?\w+"?\.)?"?(\w+)"?', sql_text, re.IGNORECASE
    )

    referenced: list[str] = []
    for candidate in candidates:
        lowered = candidate.lower()
        if lowered in known_lower and lowered not in cte_names and lowered not in referenced:
            referenced.append(lowered)

    return referenced


def format_row_count_note(referenced_tables: list[str], table_row_counts: dict[str, int]) -> str:
    parts = [
        f"{table_row_counts[table]:,} rows in {table}"
        for table in referenced_tables
        if table in table_row_counts
    ]
    if not parts:
        return ""
    return "Based on " + ", ".join(parts) + "."


def format_conversation_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "No prior questions in this conversation."
    return "\n\n".join(f"Q: {turn['question']}\nSQL: {turn['sql']}" for turn in history)


def format_filter_context(
    customer_states: list[str],
    category_raw_values: list[str],
    start_date: Optional[str],
    end_date: Optional[str],
) -> str:
    if not customer_states and not category_raw_values and not (start_date and end_date):
        return (
            "No dashboard filters are currently active; answer using the full dataset "
            "unless the question specifies otherwise."
        )

    lines = [
        "The analyst has set the following dashboard filters. Apply all of them as WHERE "
        "conditions, joining to the relevant tables as needed, unless the question explicitly "
        "requests different scope:"
    ]
    if customer_states:
        state_list = ", ".join(f"'{state}'" for state in customer_states)
        lines.append(
            f"- Customer state(s): {', '.join(customer_states)} -> filter using "
            f"customers.customer_state IN ({state_list})"
        )
    if category_raw_values:
        category_list = ", ".join(f"'{category}'" for category in category_raw_values)
        lines.append(
            f"- Product category (raw values): {', '.join(category_raw_values)} -> filter "
            f"using products.product_category_name IN ({category_list})"
        )
    if start_date and end_date:
        lines.append(
            f"- Order purchase date range: {start_date} to {end_date} -> filter using "
            f"orders.order_purchase_timestamp BETWEEN '{start_date}' AND '{end_date}'"
        )

    return "\n".join(lines)


def generate_sql_node(state: AgentState) -> dict[str, Any]:
    system_content = SQL_SYSTEM_PROMPT.format(schema=state.schema_metadata)
    history_block = format_conversation_history(state.conversation_history)
    human_content = (
        f"Conversation so far (most recent last):\n{history_block}\n\n"
        f"{state.filter_context}\n\n"
    )

    if state.comparison_mode and state.comparison_periods:
        periods = state.comparison_periods
        mode_description = (
            "the same calendar dates exactly one year earlier"
            if state.comparison_mode == "same_period_last_year"
            else "the immediately preceding period of equal length"
        )
        human_content += (
            f"Comparison mode is active: compare the current period against {mode_description}.\n"
            f"Current period: {periods['current_start']} to {periods['current_end']}\n"
            f"Comparison period: {periods['comparison_start']} to {periods['comparison_end']}\n"
            "Write a single query that returns exactly two rows, one per period. Use "
            "conditional aggregation (CASE WHEN the date column BETWEEN ... THEN ... END) or "
            "UNION ALL branches, each independently filtered to its own date range. The result "
            "must include a text column named exactly period_label with values exactly "
            "'current' and 'comparison', plus one clearly named numeric metric column "
            "answering the business question. Do not filter the final result down to just one "
            "period. Apply any dashboard filters above identically to both periods.\n\n"
        )

    human_content += (
        f"New business question: {state.user_question}\n"
        "If the new question refers back to the conversation (words like 'that', 'it', "
        "'now by state', 'same but for last month'), resolve the reference using the prior "
        "questions and SQL above, then write one complete, standalone SQL query that fully "
        "answers the new question on its own."
    )
    if state.error_log:
        human_content += (
            f"\n\nThe previous query failed with this database error:\n{state.error_log}\n"
            f"Previous query was:\n{state.generated_sql}\n"
            "Correct the query and try again."
        )

    call_started_at = time.perf_counter()
    response = llm.invoke(
        [SystemMessage(content=system_content), HumanMessage(content=human_content)]
    )
    elapsed_ms = (time.perf_counter() - call_started_at) * 1000
    accumulated_latency_ms = state.llm_latency_ms + elapsed_ms

    raw_text = response.content if isinstance(response.content, str) else str(response.content)

    clarification_match = re.match(
        r"\s*CLARIFICATION_NEEDED:\s*(.+)", raw_text, re.IGNORECASE | re.DOTALL
    )
    if clarification_match:
        return {
            "clarification_question": clarification_match.group(1).strip(),
            "generated_sql": "",
            "sql_explanation": "",
            "llm_latency_ms": accumulated_latency_ms,
        }

    match = re.search(r"```sql\s*(.*?)```", raw_text, re.DOTALL | re.IGNORECASE)
    sql_candidate = match.group(1).strip() if match else raw_text.strip()

    explanation_scope = raw_text[match.end():] if match else raw_text
    explanation_match = re.search(r"EXPLANATION:\s*(.+)", explanation_scope, re.IGNORECASE)
    sql_explanation = explanation_match.group(1).strip() if explanation_match else ""

    return {
        "generated_sql": sql_candidate,
        "sql_explanation": sql_explanation,
        "llm_latency_ms": accumulated_latency_ms,
    }


def execute_sql_node(state: AgentState) -> dict[str, Any]:
    sql_text = state.generated_sql.strip().rstrip(";")

    if FORBIDDEN_PATTERN.search(sql_text):
        return {
            "error_log": "Query rejected: contains a forbidden write/DDL keyword.",
            "retry_count": state.retry_count + 1,
            "query_results": [],
        }

    if not re.match(r"^\s*(SELECT|WITH)\b", sql_text, re.IGNORECASE):
        return {
            "error_log": "Query rejected: only SELECT/CTE read queries are permitted.",
            "retry_count": state.retry_count + 1,
            "query_results": [],
        }

    if ";" in sql_text:
        return {
            "error_log": "Query rejected: multiple statements are not permitted.",
            "retry_count": state.retry_count + 1,
            "query_results": [],
        }

    query_started_at = time.perf_counter()
    try:
        with engine.connect() as connection:
            result = connection.execute(text(sql_text))
            records = [dict(row) for row in result.mappings().all()]
        elapsed_ms = (time.perf_counter() - query_started_at) * 1000
        return {
            "query_results": records,
            "error_log": None,
            "execution_time_ms": state.execution_time_ms + elapsed_ms,
        }
    except SQLAlchemyError as exc:
        elapsed_ms = (time.perf_counter() - query_started_at) * 1000
        return {
            "error_log": str(exc),
            "retry_count": state.retry_count + 1,
            "query_results": [],
            "execution_time_ms": state.execution_time_ms + elapsed_ms,
        }


def compute_comparison_periods(
    comparison_mode: str,
    data_max_date: date,
    active_date_filter: Optional[tuple[date, date]] = None,
) -> dict[str, Any]:
    if active_date_filter:
        current_start, current_end = active_date_filter
    else:
        month_start = data_max_date.replace(day=1)
        last_day_of_month = month_start + relativedelta(months=1) - timedelta(days=1)
        if data_max_date < last_day_of_month:
            current_end = month_start - timedelta(days=1)
            current_start = current_end.replace(day=1)
        else:
            current_start = month_start
            current_end = last_day_of_month

    if comparison_mode == "same_period_last_year":
        comparison_start = current_start - relativedelta(years=1)
        comparison_end = current_end - relativedelta(years=1)
    else:
        period_length = current_end - current_start
        comparison_end = current_start - timedelta(days=1)
        comparison_start = comparison_end - period_length

    return {
        "current_start": current_start.isoformat(),
        "current_end": current_end.isoformat(),
        "current_label": f"{current_start.isoformat()} to {current_end.isoformat()}",
        "comparison_start": comparison_start.isoformat(),
        "comparison_end": comparison_end.isoformat(),
        "comparison_label": f"{comparison_start.isoformat()} to {comparison_end.isoformat()}",
    }


def compute_period_delta(df: pd.DataFrame, metric_column: Optional[str] = None) -> Optional[dict[str, Any]]:
    if "period_label" not in df.columns:
        return None

    working_df = df.copy()
    for column in working_df.columns:
        if column != "period_label":
            working_df[column] = pd.to_numeric(working_df[column], errors="coerce")

    current_rows = working_df[working_df["period_label"] == "current"]
    comparison_rows = working_df[working_df["period_label"] == "comparison"]
    if len(current_rows) != 1 or len(comparison_rows) != 1:
        return None

    numeric_columns = working_df.select_dtypes(include="number").columns.tolist()
    if not numeric_columns:
        return None

    selected_column = metric_column if metric_column in numeric_columns else numeric_columns[0]
    current_value = current_rows.iloc[0][selected_column]
    comparison_value = comparison_rows.iloc[0][selected_column]

    if pd.isna(current_value) or pd.isna(comparison_value):
        return None

    percent_change = (
        None
        if comparison_value == 0
        else ((current_value - comparison_value) / comparison_value) * 100
    )

    return {
        "metric_column": selected_column,
        "current_value": float(current_value),
        "comparison_value": float(comparison_value),
        "percent_change": percent_change,
    }


def build_chart_spec(df: pd.DataFrame) -> tuple[dict[str, Any], dict[str, str]]:
    if df.empty:
        return {}, {}

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    datetime_columns = df.select_dtypes(include="datetime").columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

    figure = None
    axis_fields: dict[str, str] = {}
    if datetime_columns and numeric_columns:
        plot_df = df.sort_values(datetime_columns[0])
        figure = px.line(plot_df, x=datetime_columns[0], y=numeric_columns[0])
        axis_fields = {"x": datetime_columns[0], "y": numeric_columns[0], "chart_type": "line"}
    elif categorical_columns and numeric_columns:
        id_column = next((c for c in categorical_columns if c.lower().endswith("_id")), None)
        label_column = next(
            (c for c in categorical_columns if c != id_column and "categor" in c.lower() and "english" in c.lower()),
            None,
        ) or next(
            (c for c in categorical_columns if c != id_column and "categor" in c.lower()),
            None,
        )
        x_column = id_column if id_column else categorical_columns[0]
        plot_df = df.sort_values(numeric_columns[0], ascending=False).head(20)
        figure = px.bar(plot_df, x=x_column, y=numeric_columns[0])
        axis_fields = {"x": x_column, "y": numeric_columns[0], "chart_type": "bar"}
        if id_column and label_column:
            short_ids = plot_df[x_column].astype(str).str[-4:]
            pretty_labels = plot_df[label_column].astype(str).str.replace("_", " ", regex=False).str.title()
            display_labels = (pretty_labels + " (…" + short_ids + ")").tolist()
            figure.update_xaxes(tickvals=plot_df[x_column].tolist(), ticktext=display_labels)
            figure.update_traces(
                customdata=list(zip(pretty_labels, short_ids)),
                hovertemplate="%{customdata[0]} (…%{customdata[1]})<br>"
                + numeric_columns[0]
                + ": %{y}<extra></extra>",
            )
    elif len(numeric_columns) >= 2:
        figure = px.scatter(df, x=numeric_columns[0], y=numeric_columns[1])
        axis_fields = {"x": numeric_columns[0], "y": numeric_columns[1], "chart_type": "scatter"}

    if figure is None:
        return {}, {}

    figure.update_layout(
        template="plotly_dark",
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F9FAFB"),
        colorway=["#4F46E5", "#10B981", "#F59E0B", "#EF4444", "#38BDF8", "#166534"],
    )
    return json.loads(figure.to_json()), axis_fields


def synthesize_output_node(state: AgentState) -> dict[str, Any]:
    df = pd.DataFrame(state.query_results)
    preview_records = df.head(50).to_dict(orient="records")
    human_content = (
        f"Business question: {state.user_question}\n\n"
        f"Query result data (JSON records): {json.dumps(preview_records, default=str)}"
    )

    if state.comparison_mode:
        period_delta = compute_period_delta(df)
        if period_delta is not None:
            current_label = state.comparison_periods.get("current_label", "current period")
            comparison_label = state.comparison_periods.get("comparison_label", "comparison period")
            change_text = (
                f"{period_delta['percent_change']:+.1f}%"
                if period_delta["percent_change"] is not None
                else "undefined (comparison period value was zero)"
            )
            human_content += (
                f"\n\nPrecomputed comparison figures (use these exact numbers, do not "
                f"recalculate): {current_label} value = {period_delta['current_value']:,.2f}; "
                f"{comparison_label} value = {period_delta['comparison_value']:,.2f}; "
                f"percent change = {change_text}."
            )

    call_started_at = time.perf_counter()
    response = llm.invoke(
        [SystemMessage(content=SUMMARY_SYSTEM_PROMPT), HumanMessage(content=human_content)]
    )
    elapsed_ms = (time.perf_counter() - call_started_at) * 1000

    text_response = response.content if isinstance(response.content, str) else str(response.content)
    chart_spec, chart_axis_fields = build_chart_spec(df)
    referenced_tables = extract_referenced_tables(state.generated_sql)

    return {
        "text_response": text_response,
        "chart_spec": chart_spec,
        "chart_axis_fields": chart_axis_fields,
        "referenced_tables": referenced_tables,
        "llm_latency_ms": state.llm_latency_ms + elapsed_ms,
    }


def handle_failure_node(state: AgentState) -> dict[str, Any]:
    text_response = (
        "I was unable to produce a valid query for this question after multiple attempts. "
        f"Last database error: {state.error_log}"
    )
    return {"text_response": text_response, "chart_spec": {}}


def route_after_execution(state: AgentState) -> str:
    if state.error_log:
        if state.retry_count >= MAX_RETRIES:
            return "fail"
        return "retry"
    return "synthesize"


def route_after_generation(state: AgentState) -> str:
    if state.clarification_question:
        return "clarify"
    return "execute"


def ask_clarification_node(state: AgentState) -> dict[str, Any]:
    return {
        "text_response": state.clarification_question,
        "chart_spec": {},
        "chart_axis_fields": {},
    }


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("ingest_schema", ingest_schema_node)
    graph.add_node("generate_sql", generate_sql_node, retry_policy=LLM_RETRY_POLICY)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("synthesize", synthesize_output_node, retry_policy=LLM_RETRY_POLICY)
    graph.add_node("handle_failure", handle_failure_node)
    graph.add_node("ask_clarification", ask_clarification_node)

    graph.set_entry_point("ingest_schema")
    graph.add_edge("ingest_schema", "generate_sql")
    graph.add_conditional_edges(
        "generate_sql",
        route_after_generation,
        {"clarify": "ask_clarification", "execute": "execute_sql"},
    )
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execution,
        {"retry": "generate_sql", "synthesize": "synthesize", "fail": "handle_failure"},
    )
    graph.add_edge("synthesize", END)
    graph.add_edge("handle_failure", END)
    graph.add_edge("ask_clarification", END)

    return graph.compile()


compiled_graph = build_graph()


def run_agent(
    user_question: str,
    conversation_history: Optional[list[dict[str, str]]] = None,
    filter_context: Optional[str] = None,
    comparison_mode: Optional[str] = None,
    comparison_periods: Optional[dict[str, Any]] = None,
) -> AgentState:
    initial_state = AgentState(
        user_question=user_question,
        conversation_history=(conversation_history or [])[-MAX_HISTORY_TURNS:],
        filter_context=filter_context or "",
        comparison_mode=comparison_mode,
        comparison_periods=comparison_periods or {},
    )
    result = compiled_graph.invoke(initial_state)
    if isinstance(result, AgentState):
        return result
    return AgentState(**result)


def build_drilldown_graph():
    graph = StateGraph(AgentState)
    graph.add_node("ingest_schema", ingest_schema_node)
    graph.add_node("generate_sql", generate_sql_node, retry_policy=LLM_RETRY_POLICY)
    graph.add_node("execute_sql", execute_sql_node)
    graph.add_node("ask_clarification", ask_clarification_node)

    graph.set_entry_point("ingest_schema")
    graph.add_edge("ingest_schema", "generate_sql")
    graph.add_conditional_edges(
        "generate_sql",
        route_after_generation,
        {"clarify": "ask_clarification", "execute": "execute_sql"},
    )
    graph.add_conditional_edges(
        "execute_sql",
        route_after_execution,
        {"retry": "generate_sql", "synthesize": END, "fail": END},
    )
    graph.add_edge("ask_clarification", END)

    return graph.compile()


compiled_drilldown_graph = build_drilldown_graph()


def run_drilldown_query(
    drilldown_question: str,
    conversation_history: list[dict[str, str]],
    filter_context: str = "",
) -> AgentState:
    initial_state = AgentState(
        user_question=drilldown_question,
        conversation_history=conversation_history,
        filter_context=filter_context,
    )
    result = compiled_drilldown_graph.invoke(initial_state)
    if isinstance(result, AgentState):
        return result
    return AgentState(**result)
