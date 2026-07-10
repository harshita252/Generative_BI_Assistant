import html
import json
import time
import uuid
from datetime import datetime
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from agent import (
    AgentState,
    OPENROUTER_MODEL,
    MAX_HISTORY_TURNS,
    MAX_RETRIES,
    PG_DB,
    compute_comparison_periods,
    format_filter_context,
    format_row_count_note,
    get_confidence_level,
    get_dashboard_kpis,
    get_filter_metadata,
    get_table_row_counts,
    ingest_schema_node,
    run_agent,
    run_drilldown_query,
)

ENVIRONMENT_LABEL = "Local Development"
ANSWER_CACHE_TTL_SECONDS = 3600
_answer_cache: dict[tuple, tuple[float, AgentState]] = {}

SAMPLE_QUESTIONS = [
    "What were our top-selling products last quarter?",
    "Show monthly revenue trends.",
    "Compare this year's sales with last year.",
    "What is our average delivery time by state?",
    "What regions generated the highest revenue?",
]

QUERY_TEMPLATES = [
    ("Revenue leaders", "What are the top 10 product categories by total revenue?"),
    ("Customer growth", "How has the number of unique customers changed month over month?"),
    ("Delivery performance", "What is the average delivery time by customer state?"),
    ("Review quality", "Which product categories have the lowest average review score?"),
    ("Payment mix", "What is the breakdown of orders by payment type?"),
    ("Seller performance", "Which sellers generated the most revenue?"),
]

ICONS = {
    "chat": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 4h16v12H8l-4 4V4z"/></svg>',
    "history": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="8"/><path d="M12 8v4l3 2"/></svg>',
    "bookmark": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M6 3h12v18l-6-4-6 4V3z"/></svg>',
    "sparkles": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2 2M16 16l2 2M6 18l2-2M16 8l2-2"/></svg>',
    "database": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/></svg>',
    "template": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M9 21V9"/></svg>',
    "settings": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="3.2"/><path d="M12 2v3M12 19v3M4.2 4.2l2.1 2.1M17.7 17.7l2.1 2.1M2 12h3M19 12h3M4.2 19.8l2.1-2.1M17.7 6.3l2.1-2.1"/></svg>',
    "filter": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 5h16M7 12h10M10 19h4"/></svg>',
    "plus": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 5v14M5 12h14"/></svg>',
    "revenue": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 1v22M17 5H9.5a3.5 3.5 0 000 7h5a3.5 3.5 0 010 7H6"/></svg>',
    "orders": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M6 2l1.5 4h9L18 2M4 6h16l-1.5 13a2 2 0 01-2 1.8H7.5a2 2 0 01-2-1.8L4 6z"/></svg>',
    "customers": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="9" cy="8" r="3.2"/><path d="M2.5 20c0-3.6 2.9-6.5 6.5-6.5s6.5 2.9 6.5 6.5"/><circle cx="17.5" cy="8.5" r="2.4"/><path d="M15.7 13.8c2.7.5 4.8 2.9 4.8 5.9"/></svg>',
    "aov": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="6" width="18" height="13" rx="2"/><path d="M3 10h18M7 15h4"/></svg>',
    "star": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M12 2.5l2.9 6 6.6.8-4.8 4.6 1.2 6.6-5.9-3.2-5.9 3.2 1.2-6.6-4.8-4.6 6.6-.8L12 2.5z"/></svg>',
    "up": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M5 15l7-7 7 7"/></svg>',
    "down": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="M19 9l-7 7-7-7"/></svg>',
    "user": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="8" r="4"/><path d="M4 20c0-4.4 3.6-8 8-8s8 3.6 8 8"/></svg>',
    "clock": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/></svg>',
    "rows": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 5h18M3 12h18M3 19h18"/></svg>',
    "gauge": '<svg width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 18a8 8 0 1116 0"/><path d="M12 18l4-5"/></svg>',
}


def icon(name: str, size: int = 18) -> str:
    return ICONS.get(name, "").format(s=size)


def format_currency(value: float) -> str:
    return f"R$ {value:,.0f}"


def format_number(value: float) -> str:
    return f"{value:,.0f}"


def format_percent(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:+.1f}%"


def build_cache_key(
    user_question: str,
    conversation_history: list[dict[str, str]],
    filter_context: str,
    comparison_mode: Optional[str],
    comparison_periods: Optional[dict[str, Any]],
) -> tuple:
    return (
        user_question.strip().lower(),
        json.dumps(conversation_history, sort_keys=True),
        filter_context,
        comparison_mode,
        json.dumps(comparison_periods or {}, sort_keys=True),
    )


def get_cached_answer(cache_key: tuple) -> Optional[AgentState]:
    entry = _answer_cache.get(cache_key)
    if entry is None:
        return None
    cached_at, state = entry
    if time.time() - cached_at > ANSWER_CACHE_TTL_SECONDS:
        del _answer_cache[cache_key]
        return None
    return state


def store_cached_answer(cache_key: tuple, state: AgentState) -> None:
    _answer_cache[cache_key] = (time.time(), state)


THEME_CSS = """
<style>
:root {
    --color-primary: #4F46E5;
    --color-accent: #166534;
    --color-success: #10B981;
    --color-warning: #F59E0B;
    --color-danger: #EF4444;
    --color-bg: #0B1220;
    --color-card: #111827;
    --color-border: #1F2937;
    --color-text: #F9FAFB;
    --color-text-secondary: #9CA3AF;
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

html, body, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 15% 0%, #14192b 0%, var(--color-bg) 45%) !important;
    color: var(--color-text);
    font-family: "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
}

[data-testid="stAppViewContainer"] > .main { padding-top: 0.5rem; }

[data-testid="stSidebar"] {
    background: #0D1424;
    border-right: 1px solid var(--color-border);
}

[data-testid="stSidebar"] * { color: var(--color-text); }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: var(--color-bg); }
::-webkit-scrollbar-thumb { background: var(--color-border); border-radius: 8px; }

@keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
@keyframes shimmer { 0% { background-position: -400px 0; } 100% { background-position: 400px 0; } }
@keyframes pulseGlow { 0%, 100% { box-shadow: 0 0 0 rgba(79,70,229,0.0); } 50% { box-shadow: 0 0 24px rgba(79,70,229,0.35); } }

.fade-in { animation: fadeIn 0.45s ease-out; }

.skeleton {
    height: 14px;
    border-radius: 8px;
    background: linear-gradient(90deg, #16203a 0px, #1c2b4d 40px, #16203a 80px);
    background-size: 800px 100%;
    animation: shimmer 1.4s infinite linear;
    margin-bottom: 8px;
}

.topnav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 22px;
    border-radius: 16px;
    border: 1px solid var(--color-border);
    background: linear-gradient(135deg, rgba(79,70,229,0.16), rgba(17,24,39,0.9));
    margin-bottom: 18px;
}
.topnav-left { display: flex; align-items: center; gap: 12px; }
.topnav-logo {
    width: 36px; height: 36px; border-radius: 10px;
    background: linear-gradient(135deg, var(--color-primary), var(--color-accent));
    display: flex; align-items: center; justify-content: center; color: white;
    box-shadow: 0 0 18px rgba(22,101,52,0.45);
}
.topnav-title { font-size: 16px; font-weight: 700; color: var(--color-text); line-height: 1.1; }
.topnav-subtitle { font-size: 11.5px; color: var(--color-text-secondary); }
.topnav-right { display: flex; align-items: center; gap: 8px; }
.topnav-avatar {
    width: 32px; height: 32px; border-radius: 50%;
    background: linear-gradient(135deg, var(--color-accent), var(--color-primary));
    display: flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 700; color: white;
}

.badge {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
    border: 1px solid var(--color-border); color: var(--color-text-secondary);
    background: rgba(255,255,255,0.03);
}
.badge-success { color: var(--color-success); border-color: rgba(16,185,129,0.35); background: rgba(16,185,129,0.08); }
.badge-primary { color: #A5B4FC; border-color: rgba(79,70,229,0.4); background: rgba(79,70,229,0.1); }
.badge-warning { color: var(--color-warning); border-color: rgba(245,158,11,0.35); background: rgba(245,158,11,0.08); }
.badge-danger { color: var(--color-danger); border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.08); }
.badge-muted { color: var(--color-text-secondary); }

.hero-wrap { padding: 26px 6px 10px 6px; }
.hero-title {
    font-size: 32px; font-weight: 800; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #E0E7FF, #A7F3D0 60%, #A5F3FC);
    -webkit-background-clip: text; background-clip: text; color: transparent;
    margin-bottom: 6px;
    text-shadow: 0 0 28px rgba(22,101,52,0.25);
}
.hero-subtitle { color: var(--color-text-secondary); font-size: 14.5px; }

.kpi-card {
    border-radius: 16px; padding: 16px 18px; border: 1px solid var(--color-border);
    background: linear-gradient(160deg, rgba(79,70,229,0.14), rgba(17,24,39,0.95));
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.kpi-card:hover { transform: translateY(-4px); box-shadow: 0 18px 36px rgba(79,70,229,0.22), 0 0 20px rgba(22,101,52,0.15); }
.kpi-icon {
    width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, var(--color-primary), var(--color-accent)); color: white; margin-bottom: 10px;
    box-shadow: 0 0 14px rgba(22,101,52,0.4);
}
.kpi-label { font-size: 12px; color: var(--color-text-secondary); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 22px; font-weight: 800; color: var(--color-text); margin: 4px 0 8px 0; }
.kpi-trend { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; font-weight: 700; }
.kpi-trend-up { color: var(--color-success); }
.kpi-trend-down { color: var(--color-danger); }
.kpi-trend-flat { color: var(--color-text-secondary); }

.chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 14px 0; }
.chip {
    padding: 7px 13px; border-radius: 999px; font-size: 12.5px; font-weight: 600;
    border: 1px solid var(--color-border); color: var(--color-text-secondary);
    background: rgba(255,255,255,0.03); cursor: default;
}

.msg-header { display: flex; align-items: center; gap: 10px; margin-bottom: 6px; }
.msg-avatar {
    width: 30px; height: 30px; border-radius: 50%; display: flex; align-items: center; justify-content: center; color: white; flex-shrink: 0;
}
.msg-avatar-user { background: linear-gradient(135deg, #6366F1, #4F46E5); }
.msg-avatar-assistant { background: linear-gradient(135deg, var(--color-accent), #14532D); }
.msg-name { font-weight: 700; font-size: 13.5px; }
.msg-time { font-size: 11px; color: var(--color-text-secondary); margin-left: auto; }

.metric-chip { display: inline-flex; align-items: center; gap: 5px; font-size: 11.5px; color: var(--color-text-secondary); }

div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border: 1px solid var(--color-border) !important;
    background: rgba(17,24,39,0.72) !important;
}

[data-testid="stChatInput"] {
    background: transparent !important;
}
[data-testid="stChatInput"] > div {
    border-radius: 16px !important;
    border: 1.5px solid rgba(22,101,52,0.4) !important;
    background: transparent !important;
    backdrop-filter: blur(12px);
    box-shadow: 0 0 18px rgba(22,101,52,0.12);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stChatInput"] > div:focus-within {
    border-color: rgba(22,101,52,0.85) !important;
    box-shadow: 0 0 28px rgba(22,101,52,0.28) !important;
}
[data-testid="stChatInputTextArea"] {
    background: transparent !important;
    color: var(--color-text) !important;
    outline: none !important;
}
[data-testid="stChatInputTextArea"]::placeholder {
    color: var(--color-text-secondary) !important;
}

.stButton button, .stDownloadButton button {
    border-radius: 12px !important;
    border: 1px solid rgba(79,70,229,0.4) !important;
    background: linear-gradient(135deg, var(--color-primary), var(--color-accent)) !important;
    color: white !important;
    font-weight: 600 !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 18px rgba(79,70,229,0.3);
}

[data-testid="stSidebar"] .stButton button:not([kind="primary"]) {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid var(--color-border) !important;
    border-left: 3px solid transparent !important;
    color: var(--color-text) !important;
    text-align: left !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    transition: background 0.18s ease, border-color 0.18s ease, transform 0.12s ease !important;
}
[data-testid="stSidebar"] .stButton button:not([kind="primary"]):hover {
    background: rgba(22,101,52,0.18) !important;
    border-color: rgba(22,101,52,0.45) !important;
    border-left: 3px solid var(--color-accent) !important;
    transform: translateX(2px);
}
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    box-shadow: 0 0 16px rgba(22,101,52,0.35);
}

[data-testid="stExpander"] {
    border-radius: 14px !important;
    border: 1px solid var(--color-border) !important;
    background: rgba(255,255,255,0.02) !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255,255,255,0.025) !important;
    border: 1px solid var(--color-border) !important;
    margin-bottom: 8px;
    transition: border-color 0.18s ease;
}
[data-testid="stSidebar"] [data-testid="stExpander"]:hover {
    border-color: rgba(22,101,52,0.4) !important;
}
[data-testid="stSidebar"] summary {
    font-weight: 600 !important;
    font-size: 13.5px !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-testid="stDateInput"] input {
    background: linear-gradient(135deg, rgba(79,70,229,0.10), rgba(22,101,52,0.10)), rgba(17,24,39,0.6) !important;
    border: 1px solid var(--color-border) !important;
    border-radius: 10px !important;
    color: var(--color-text) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div:hover,
[data-testid="stSidebar"] [data-baseweb="input"] input:hover,
[data-testid="stSidebar"] [data-testid="stDateInput"] input:hover,
[data-testid="stSidebar"] [data-baseweb="select"] > div:focus-within,
[data-testid="stSidebar"] [data-testid="stDateInput"] input:focus {
    border-color: rgba(22,101,52,0.55) !important;
    box-shadow: 0 0 12px rgba(22,101,52,0.2) !important;
}
[data-testid="stSidebar"] [data-baseweb="tag"] {
    background: linear-gradient(135deg, var(--color-primary), var(--color-accent)) !important;
    border-radius: 8px !important;
}

[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid var(--color-border); }

.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; }

[data-testid="stAlert"] { border-radius: 12px !important; }

.sidebar-section-title {
    font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--color-text-secondary); margin: 18px 0 8px 2px;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)


st.set_page_config(
    page_title="Enterprise AI Business Intelligence Assistant",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "drilldown_cache" not in st.session_state:
    st.session_state.drilldown_cache = {}
if "saved_queries" not in st.session_state:
    st.session_state.saved_queries = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None


@st.cache_data(ttl=3600, show_spinner=False)
def load_filter_metadata() -> dict:
    return get_filter_metadata()


@st.cache_data(ttl=None, show_spinner=False)
def load_table_row_counts() -> dict:
    return get_table_row_counts()


@st.cache_data(ttl=3600, show_spinner=False)
def load_dashboard_kpis() -> dict:
    return get_dashboard_kpis()


@st.cache_data(ttl=3600, show_spinner=False)
def load_schema_overview() -> str:
    result = ingest_schema_node(AgentState(user_question=""))
    return result["schema_metadata"]


filter_metadata = load_filter_metadata()
table_row_counts = load_table_row_counts()
category_english_to_raw = {english: raw for raw, english in filter_metadata["category_lookup"]}

COMPARISON_MODE_OPTIONS = {
    "None": None,
    "vs Previous Period": "previous_period",
    "vs Same Period Last Year": "same_period_last_year",
}


def render_top_nav() -> None:
    st.markdown(
        f"""
        <div class="topnav fade-in">
            <div class="topnav-left">
                <div class="topnav-logo">{icon('sparkles', 20)}</div>
                <div>
                    <div class="topnav-title">Enterprise BI Assistant</div>
                    <div class="topnav-subtitle">Generative Analytics Platform</div>
                </div>
            </div>
            <div class="topnav-right">
                <span class="badge badge-muted">{icon('gauge', 13)} {html.escape(ENVIRONMENT_LABEL)}</span>
                <span class="badge badge-primary">{icon('database', 13)} {html.escape(PG_DB)}</span>
                <span class="badge badge-success">{icon('sparkles', 13)} {html.escape(OPENROUTER_MODEL)}</span>
                <div class="topnav-avatar" title="Analyst">AN</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def resolve_active_filters() -> tuple[str, Optional[str], Optional[dict]]:
    selected_date_range = st.session_state.selected_date_range
    full_range = (filter_metadata["date_min"], filter_metadata["date_max"])
    active_date_filter = None
    if (
        isinstance(selected_date_range, (tuple, list))
        and len(selected_date_range) == 2
        and tuple(selected_date_range) != full_range
    ):
        active_date_filter = tuple(selected_date_range)

    selected_raw_categories = [
        category_english_to_raw[label] for label in st.session_state.selected_categories_english
    ]

    comparison_mode = COMPARISON_MODE_OPTIONS[st.session_state.comparison_mode_label]
    comparison_periods = None
    date_filter_for_prompt = active_date_filter
    if comparison_mode:
        comparison_periods = compute_comparison_periods(
            comparison_mode, filter_metadata["date_max"], active_date_filter
        )
        date_filter_for_prompt = None

    filter_context = format_filter_context(
        customer_states=st.session_state.selected_states,
        category_raw_values=selected_raw_categories,
        start_date=date_filter_for_prompt[0].isoformat() if date_filter_for_prompt else None,
        end_date=date_filter_for_prompt[1].isoformat() if date_filter_for_prompt else None,
    )

    return filter_context, comparison_mode, comparison_periods


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            f"""<div style="display:flex;align-items:center;gap:10px;padding:4px 0 14px 0;">
            <div class="topnav-logo">{icon('sparkles', 18)}</div>
            <div class="topnav-title">Enterprise BI</div>
            </div>""",
            unsafe_allow_html=True,
        )

        if st.button(
            "New Chat",
            key="new_chat_btn",
            use_container_width=True,
            type="primary",
            icon=":material/edit_square:",
        ):
            st.session_state.messages = []
            st.session_state.conversation_history = []
            st.session_state.drilldown_cache = {}
            st.toast("Started a new chat", icon="✨")
            st.rerun()

        st.divider()

        st.markdown(
            f'<div class="sidebar-section-title">{icon("filter", 12)} Filters</div>',
            unsafe_allow_html=True,
        )
        st.multiselect("State", options=sorted(filter_metadata["customer_states"]), key="selected_states")
        st.multiselect(
            "Category",
            options=sorted(category_english_to_raw.keys()),
            key="selected_categories_english",
        )
        st.date_input(
            "Order date range",
            value=(filter_metadata["date_min"], filter_metadata["date_max"]),
            min_value=filter_metadata["date_min"],
            max_value=filter_metadata["date_max"],
            key="selected_date_range",
        )
        st.selectbox("Compare to", options=list(COMPARISON_MODE_OPTIONS.keys()), key="comparison_mode_label")

        st.divider()

        st.markdown(
            f'<div class="sidebar-section-title">{icon("chat", 12)} Sample Questions</div>',
            unsafe_allow_html=True,
        )
        for index, question in enumerate(SAMPLE_QUESTIONS):
            if st.button(
                question,
                key=f"sample_{index}",
                use_container_width=True,
                icon=":material/lightbulb:",
            ):
                st.session_state.pending_question = question
                st.rerun()

        st.divider()

        with st.expander("Saved Queries", icon=":material/bookmark:"):
            if not st.session_state.saved_queries:
                st.caption("Save a response to pin it here.")
            else:
                for index, saved in enumerate(st.session_state.saved_queries):
                    label = saved[:42] + ("..." if len(saved) > 42 else "")
                    if st.button(
                        label,
                        key=f"saved_{index}",
                        use_container_width=True,
                        icon=":material/bookmark:",
                    ):
                        st.session_state.pending_question = saved
                        st.rerun()

        st.markdown(
            f'<div class="sidebar-section-title">{icon("history", 12)} Chat History</div>',
            unsafe_allow_html=True,
        )
        past_questions = [m for m in st.session_state.messages if m["role"] == "user"]
        if not past_questions:
            st.caption("No questions yet this session.")
        else:
            for entry in past_questions[-8:][::-1]:
                label = entry["content"][:42] + ("..." if len(entry["content"]) > 42 else "")
                if st.button(
                    label,
                    key=f"history_{entry['id']}",
                    use_container_width=True,
                    icon=":material/history:",
                ):
                    st.session_state.pending_question = entry["content"]
                    st.rerun()

        with st.expander("Query Templates", icon=":material/description:"):
            for index, (label, question) in enumerate(QUERY_TEMPLATES):
                if st.button(
                    label,
                    key=f"template_{index}",
                    use_container_width=True,
                    icon=":material/description:",
                ):
                    st.session_state.pending_question = question
                    st.rerun()

        with st.expander("Database Schema", icon=":material/schema:"):
            st.code(load_schema_overview(), language="text")

        with st.expander("Settings", icon=":material/settings:"):
            st.caption(f"Model: {OPENROUTER_MODEL}")
            st.caption(f"Database: {PG_DB}")
            st.caption(f"Self-correction retry limit: {MAX_RETRIES}")
            st.caption(f"Conversation memory: {MAX_HISTORY_TURNS} turns")
            st.caption(f"Answer cache TTL: {ANSWER_CACHE_TTL_SECONDS // 60} minutes")


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero-wrap fade-in">
            <div class="hero-title">Enterprise AI Business Intelligence Assistant</div>
            <div class="hero-subtitle">Ask questions in natural language and receive instant SQL-powered business insights.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_row(kpis: dict) -> None:
    cards = [
        ("revenue", "Revenue", format_currency(kpis["current"]["revenue"]), kpis["deltas"]["revenue"]),
        ("orders", "Orders", format_number(kpis["current"]["orders"]), kpis["deltas"]["orders"]),
        ("customers", "Customers", format_number(kpis["current"]["customers"]), kpis["deltas"]["customers"]),
        ("aov", "Avg Order Value", format_currency(kpis["current"]["aov"]), kpis["deltas"]["aov"]),
        ("star", "Avg Review Score", f"{kpis['current']['review_score']:.2f} / 5", kpis["deltas"]["review_score"]),
    ]
    columns = st.columns(5)
    for column, (icon_name, label, value, delta) in zip(columns, cards):
        if delta is None:
            trend_class, trend_icon, trend_text = "kpi-trend-flat", "", "n/a"
        elif delta >= 0:
            trend_class, trend_icon, trend_text = "kpi-trend-up", icon("up", 12), format_percent(delta)
        else:
            trend_class, trend_icon, trend_text = "kpi-trend-down", icon("down", 12), format_percent(delta)
        with column:
            st.markdown(
                f"""
                <div class="kpi-card fade-in">
                    <div class="kpi-icon">{icon(icon_name, 18)}</div>
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value">{html.escape(value)}</div>
                    <div class="kpi-trend {trend_class}">{trend_icon} {html.escape(trend_text)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.caption(f"Trend compares the most recent reliable month to the prior month ({kpis['period_label']}).")


def render_quick_prompts() -> None:
    st.markdown('<div class="chip-row">', unsafe_allow_html=True)
    columns = st.columns(len(SAMPLE_QUESTIONS))
    for column, question in zip(columns, SAMPLE_QUESTIONS):
        with column:
            if st.button(question, key=f"chip_{hash(question)}", use_container_width=True):
                st.session_state.pending_question = question
                st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


def reveal_lines_effect(text: str, placeholder) -> None:
    lines = text.split("\n")
    delay = min(0.12, 1.2 / max(len(lines), 1))
    revealed = ""
    for line in lines:
        revealed += line + "\n"
        placeholder.markdown(revealed)
        time.sleep(delay)


def render_metric_chips(message: dict) -> None:
    row_count = message.get("row_count")
    execution_ms = message.get("execution_time_ms")
    latency_ms = message.get("llm_latency_ms")
    confidence = message.get("confidence_level")

    chips = []
    if row_count is not None:
        chips.append(f'<span class="metric-chip">{icon("rows", 13)} {row_count:,} rows returned</span>')
    if execution_ms is not None:
        chips.append(f'<span class="metric-chip">{icon("clock", 13)} {execution_ms:.0f} ms query time</span>')
    if latency_ms is not None:
        chips.append(f'<span class="metric-chip">{icon("sparkles", 13)} {latency_ms:.0f} ms LLM latency</span>')
    if confidence:
        badge_class = {"High": "badge-success", "Medium": "badge-warning", "Low": "badge-danger"}.get(
            confidence, "badge-muted"
        )
        chips.append(f'<span class="badge {badge_class}">{icon("gauge", 12)} {confidence} confidence</span>')

    if chips:
        st.markdown(" &nbsp; ".join(chips), unsafe_allow_html=True)


def render_message(message: dict, animate: bool = False) -> Optional[dict]:
    click_event = None
    role_label = "You" if message["role"] == "user" else "Assistant"
    avatar_class = "msg-avatar-user" if message["role"] == "user" else "msg-avatar-assistant"
    avatar_icon = icon("user", 15) if message["role"] == "user" else icon("sparkles", 15)

    with st.container(border=(message["role"] == "assistant")):
        st.markdown(
            f"""
            <div class="msg-header">
                <div class="msg-avatar {avatar_class}">{avatar_icon}</div>
                <div class="msg-name">{html.escape(role_label)}</div>
                <div class="msg-time">{html.escape(message.get("timestamp", ""))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if animate and message["role"] == "assistant":
            placeholder = st.empty()
            reveal_lines_effect(message["content"], placeholder)
        else:
            st.markdown(message["content"])

        if message["role"] == "assistant":
            render_metric_chips(message)

            if message.get("was_cached"):
                st.markdown(
                    f'<span class="badge badge-primary">{icon("clock", 12)} Instant answer (cached)</span>',
                    unsafe_allow_html=True,
                )
            if message.get("row_count_note"):
                st.caption(message["row_count_note"])
            if message.get("explanation"):
                st.caption(f"Query logic: {message['explanation']}")
            if message.get("confidence_note"):
                st.warning(message["confidence_note"])

            if message.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(message["sql"], language="sql")
                    st.download_button(
                        "Export SQL",
                        data=message["sql"],
                        file_name="query.sql",
                        mime="text/sql",
                        key=f"export_sql_{message['id']}",
                    )

            if message.get("chart") or message.get("row_count"):
                chart_tab, data_tab = st.tabs(["Chart", "Data"])
                with chart_tab:
                    if message.get("chart"):
                        axis_fields = message.get("chart_axis_fields") or {}
                        if axis_fields.get("chart_type") == "bar":
                            click_event = st.plotly_chart(
                                go.Figure(message["chart"]),
                                use_container_width=True,
                                key=message["id"],
                                on_select="rerun",
                                selection_mode="points",
                            )
                        else:
                            st.plotly_chart(go.Figure(message["chart"]), use_container_width=True, key=message["id"])
                    else:
                        st.caption("No chart available for this result shape.")
                with data_tab:
                    result_rows = message.get("query_results") or []
                    if result_rows:
                        result_df = pd.DataFrame(result_rows)
                        st.dataframe(result_df, use_container_width=True)
                        st.download_button(
                            "Download CSV",
                            data=result_df.to_csv(index=False).encode("utf-8"),
                            file_name="query_results.csv",
                            mime="text/csv",
                            key=f"export_csv_{message['id']}",
                        )
                    else:
                        st.caption("No rows to display.")

            if message.get("content") and not message.get("is_clarification"):
                if st.button("Save this query", key=f"save_{message['id']}"):
                    if message["content"] not in st.session_state.saved_queries:
                        st.session_state.saved_queries.append(message.get("source_question", ""))
                        st.toast("Saved to Saved Queries", icon="\U0001F516")

    return click_event


def handle_drilldown(message: dict, click_event: Optional[dict]) -> None:
    axis_fields = message.get("chart_axis_fields") or {}
    if axis_fields.get("chart_type") != "bar":
        return

    points = []
    if click_event is not None:
        selection = (
            click_event.get("selection")
            if isinstance(click_event, dict)
            else getattr(click_event, "selection", None)
        )
        if selection:
            points = (
                selection.get("points")
                if isinstance(selection, dict)
                else getattr(selection, "points", [])
            )

    if not points:
        return

    first_point = points[0]
    clicked_x_value = (
        first_point.get("x") if isinstance(first_point, dict) else getattr(first_point, "x", None)
    )
    if clicked_x_value is None:
        return

    x_field = axis_fields.get("x", "the selected field")
    cache_key = (message["id"], clicked_x_value)

    if cache_key not in st.session_state.drilldown_cache:
        drilldown_question = (
            f"Show up to 200 individual underlying rows (do not aggregate) that make up the "
            f"data point where {x_field} = '{clicked_x_value}' from your previous answer. "
            "Add LIMIT 200 to the query."
        )
        conversation_history = [
            {"question": message.get("source_question", ""), "sql": message.get("sql", "")}
        ]
        filter_context, _, _ = resolve_active_filters()

        with st.spinner(f"Loading rows for {clicked_x_value}..."):
            drill_state = run_drilldown_query(drilldown_question, conversation_history, filter_context)

        if drill_state.error_log:
            st.session_state.drilldown_cache[cache_key] = {"error": drill_state.error_log}
        elif not drill_state.query_results:
            fallback_note = drill_state.text_response or "No underlying rows were returned."
            st.session_state.drilldown_cache[cache_key] = {"empty": fallback_note}
        else:
            st.session_state.drilldown_cache[cache_key] = {"rows": drill_state.query_results[:200]}

    cached_result = st.session_state.drilldown_cache[cache_key]
    st.markdown(
        f'<span class="badge badge-primary">Drill-down: {html.escape(str(x_field))} = {html.escape(str(clicked_x_value))}</span>',
        unsafe_allow_html=True,
    )
    if "error" in cached_result:
        st.warning(f"Could not load underlying rows: {cached_result['error']}")
    elif "empty" in cached_result:
        st.info(cached_result["empty"])
    else:
        drill_df = pd.DataFrame(cached_result["rows"])
        st.dataframe(drill_df, use_container_width=True)
        st.download_button(
            "Download CSV",
            data=drill_df.to_csv(index=False).encode("utf-8"),
            file_name="drilldown_results.csv",
            mime="text/csv",
            key=f"export_drilldown_{message['id']}_{clicked_x_value}",
        )


def auto_scroll() -> None:
    components.html(
        """
        <script>
        const doc = window.parent.document;
        const body = doc.body;
        if (body) { body.scrollTo({top: body.scrollHeight, behavior: "smooth"}); }
        </script>
        """,
        height=0,
    )


render_top_nav()
render_sidebar()
render_hero()

try:
    dashboard_kpis = load_dashboard_kpis()
    render_kpi_row(dashboard_kpis)
except Exception as exc:
    st.info(f"KPI dashboard unavailable: {exc}")

for message in st.session_state.messages:
    click_event = render_message(message)
    handle_drilldown(message, click_event)

render_quick_prompts()

typed_question = st.chat_input("Ask a question about revenue, orders, products, or customers...")
question_to_process = st.session_state.pending_question or typed_question
st.session_state.pending_question = None

if question_to_process:
    user_question = question_to_process
    user_message = {
        "id": str(uuid.uuid4()),
        "role": "user",
        "content": user_question,
        "timestamp": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages.append(user_message)
    render_message(user_message)

    filter_context, comparison_mode, comparison_periods = resolve_active_filters()

    cache_key = build_cache_key(
        user_question,
        st.session_state.conversation_history,
        filter_context,
        comparison_mode,
        comparison_periods,
    )
    final_state = get_cached_answer(cache_key)
    was_cached = final_state is not None

    if final_state is None:
        skeleton = st.empty()
        with skeleton.container():
            st.markdown('<div class="skeleton" style="width:70%;"></div>', unsafe_allow_html=True)
            st.markdown('<div class="skeleton" style="width:90%;"></div>', unsafe_allow_html=True)
            st.markdown('<div class="skeleton" style="width:55%;"></div>', unsafe_allow_html=True)
        final_state = run_agent(
            user_question,
            st.session_state.conversation_history,
            filter_context=filter_context,
            comparison_mode=comparison_mode,
            comparison_periods=comparison_periods,
        )
        skeleton.empty()
        if final_state.error_log is None:
            store_cached_answer(cache_key, final_state)

    row_count_note = format_row_count_note(final_state.referenced_tables, table_row_counts)

    confidence_note = ""
    if final_state.error_log is None and final_state.retry_count > 0:
        attempts = final_state.retry_count + 1
        confidence_note = (
            f"This took {attempts} attempts to get right — you may want to double-check this one."
        )

    assistant_message = {
        "id": str(uuid.uuid4()),
        "role": "assistant",
        "content": final_state.text_response,
        "sql": final_state.generated_sql,
        "explanation": final_state.sql_explanation,
        "row_count_note": row_count_note,
        "confidence_note": confidence_note,
        "was_cached": was_cached,
        "chart": final_state.chart_spec or None,
        "chart_axis_fields": final_state.chart_axis_fields,
        "source_question": user_question,
        "query_results": final_state.query_results,
        "row_count": len(final_state.query_results),
        "execution_time_ms": final_state.execution_time_ms,
        "llm_latency_ms": final_state.llm_latency_ms,
        "confidence_level": get_confidence_level(final_state.retry_count) if final_state.error_log is None else None,
        "is_clarification": bool(final_state.clarification_question),
        "timestamp": datetime.now().strftime("%H:%M"),
    }
    st.session_state.messages.append(assistant_message)
    click_event = render_message(assistant_message, animate=True)
    handle_drilldown(assistant_message, click_event)

    if final_state.error_log is None:
        sql_for_history = final_state.generated_sql or (
            f"(clarification requested: {final_state.clarification_question})"
        )
        st.session_state.conversation_history.append(
            {"question": user_question, "sql": sql_for_history}
        )
        st.toast("Answer ready", icon="✅")

    auto_scroll()
