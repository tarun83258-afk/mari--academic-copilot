"""
Custom purple-and-white academic theme and reusable UI helpers.
"""

from html import escape

import streamlit as st


def apply_custom_theme() -> None:
    """Inject responsive purple-and-white academic CSS styling."""
    st.markdown(
        """
        <style>
        /* Main page background and clean typography */
        .stApp {
            background-color: #faf8ff;
            color: #1f1638;
        }
        [data-testid="stAppViewContainer"] {
            background-color: #faf8ff;
            color: #1f1638;
        }
        [data-testid="stBottom"] > div {
            background-color: #faf8ff !important;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #2e1065 0%, #4c1d95 55%, #5b21b6 100%);
            color: #ffffff;
        }
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #f5f3ff !important;
        }
        section[data-testid="stSidebar"] .stRadio label span {
            color: #f5f3ff !important;
        }
        section[data-testid="stSidebar"] [data-baseweb="select"] > div {
            background-color: #ffffff !important;
            border-color: #ddd6fe !important;
        }
        section[data-testid="stSidebar"] [data-baseweb="select"] span,
        section[data-testid="stSidebar"] [data-baseweb="select"] div,
        section[data-testid="stSidebar"] [data-baseweb="select"] svg,
        section[data-testid="stSidebar"] [data-baseweb="select"] svg path {
            color: #1f1638 !important;
            fill: #1f1638 !important;
            stroke: #1f1638 !important;
        }
        section[data-testid="stSidebar"] input {
            background-color: #ffffff !important;
            color: #1f1638 !important;
            border-color: #ddd6fe !important;
        }
        section[data-testid="stSidebar"] button {
            background-color: rgba(255, 255, 255, 0.14) !important;
            border: 1px solid rgba(255, 255, 255, 0.28) !important;
            color: #ffffff !important;
        }
        section[data-testid="stSidebar"] button:hover {
            background-color: rgba(255, 255, 255, 0.24) !important;
        }

        /* Hero / Page Banner */
        .rc-hero {
            background: linear-gradient(135deg, #4c1d95 0%, #6d28d9 60%, #7c3aed 100%);
            color: #ffffff;
            padding: 1.5rem 1.85rem;
            border-radius: 16px;
            margin-bottom: 1.35rem;
            box-shadow: 0 8px 24px rgba(76, 29, 149, 0.16);
        }
        .rc-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.7rem;
            font-weight: 700;
            color: #ffffff;
        }
        .rc-hero p {
            margin: 0;
            font-size: 0.98rem;
            color: #ede9fe;
        }

        /* White elevated cards */
        .rc-card {
            background-color: #ffffff;
            border: 1px solid #e9d5ff;
            border-radius: 14px;
            padding: 1.15rem 1.3rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(91, 33, 182, 0.06);
        }
        .rc-card h3, .rc-card h4 {
            margin-top: 0;
            color: #4c1d95;
        }

        /* Soft lavender info cards */
        .rc-soft-card {
            background-color: #f5f3ff;
            border: 1px solid #ddd6fe;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            margin-bottom: 1rem;
        }

        /* Status badge */
        .rc-badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background-color: #ede9fe;
            color: #5b21b6;
            border: 1px solid #ddd6fe;
        }
        .rc-badge-ok {
            background-color: #dcfce7;
            color: #166534;
            border-color: #bbf7d0;
        }
        .rc-badge-warn {
            background-color: #fef3c7;
            color: #92400e;
            border-color: #fde68a;
        }

        /* Primary and secondary button contrast */
        .stButton > button[kind="primary"] {
            background-color: #6d28d9;
            border-color: #6d28d9;
            color: #ffffff;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #5b21b6;
            border-color: #5b21b6;
        }
        [data-testid="stMain"] .stButton > button[kind="secondary"] {
            background-color: #ffffff;
            border: 1px solid #c4b5fd;
            color: #4c1d95;
        }
        [data-testid="stMain"] .stButton > button[kind="secondary"]:hover {
            background-color: #f5f3ff;
            border-color: #7c3aed;
            color: #4c1d95;
        }
        textarea:disabled {
            color: #1f1638 !important;
            -webkit-text-fill-color: #1f1638 !important;
            background-color: #ffffff !important;
            opacity: 1 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent purple-and-white header banner for any page."""
    safe_title = escape(title)
    safe_subtitle = escape(subtitle)
    st.markdown(
        f"""
        <div class="rc-hero">
            <h1>{safe_title}</h1>
            <p>{safe_subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_phase_notice(target_phase: str, capability: str) -> None:
    """Inform users clearly when an AI backend feature belongs to a later phase."""
    st.info(
        f"**Frontend Ready ({target_phase} Backend Pending):** {capability} "
        "No placeholder or fabricated AI results are generated in Phase 2."
    )


def render_execution_trace(execution_log: list[dict], errors: list[str] | None = None) -> None:
    """Render LangGraph agent execution status logs and errors consistently."""
    if errors:
        for err in errors:
            st.warning(err)
    if not execution_log:
        return
    with st.expander(f"🔀 LangGraph Execution Trace ({len(execution_log)} step(s))", expanded=False):
        import pandas as pd

        rows = [
            {
                "Step": idx,
                "Agent": step.get("agent_name", step.get("node", "")),
                "Status": step.get("status", ""),
                "Duration (ms)": step.get("duration_ms", 0.0),
                "Summary": step.get("summary", ""),
            }
            for idx, step in enumerate(execution_log, start=1)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
