"""
Multi-Agent Research Intelligence & Academic Copilot
Phase 2: Modular Streamlit Application Entry Point
"""

import streamlit as st

from config.settings import APP_SHORT_TITLE, PAGES, get_system_status
from ui.comparison import render_comparison_page
from ui.dashboard import render_dashboard
from ui.fact_check import render_fact_check_page
from ui.literature_review import render_literature_review_page
from ui.presentation import render_presentation_page
from ui.research_chat import render_chat_page
from ui.research_summary import render_research_summary_page
from ui.session_state import get_active_project, init_session_state
from ui.styles import apply_custom_theme
from ui.upload import render_upload_page
from ui.viva import render_viva_page

st.set_page_config(
    page_title=APP_SHORT_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGE_ICONS = {
    "Home Dashboard": "🏠",
    "Upload Research Paper": "📄",
    "Research Summary": "🔎",
    "AI Chatbot": "💬",
    "Literature Review": "📚",
    "Research Comparison": "⚖️",
    "Fact Verification": "✅",
    "PPT Generator": "📊",
    "Viva Preparation": "🎯",
}

PAGE_RENDERERS = {
    "Home Dashboard": render_dashboard,
    "Upload Research Paper": render_upload_page,
    "Research Summary": render_research_summary_page,
    "AI Chatbot": render_chat_page,
    "Literature Review": render_literature_review_page,
    "Research Comparison": render_comparison_page,
    "Fact Verification": render_fact_check_page,
    "PPT Generator": render_presentation_page,
    "Viva Preparation": render_viva_page,
}


def render_sidebar() -> str:
    """Render sidebar project switcher, navigation menu, and safe status summary."""
    with st.sidebar:
        st.markdown("## 🎓 Research Copilot")
        st.caption("Multi-Agent Academic Assistant")
        st.divider()

        project_names = list(st.session_state["projects"].keys())
        active_idx = project_names.index(st.session_state["active_project"])
        selected_project = st.selectbox(
            "Active Research Project",
            options=project_names,
            index=active_idx,
        )
        if selected_project != st.session_state["active_project"]:
            st.session_state["active_project"] = selected_project
            st.rerun()

        st.divider()
        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="current_page",
            format_func=lambda name: f"{PAGE_ICONS.get(name, '')}  {name}",
        )

        st.divider()
        status = get_system_status()
        project = get_active_project()
        key_label = "Configured" if status["gemini_ready"] else "Not Set"
        st.caption(f"Gemini Key: **{key_label}**")
        st.caption(f"Uploaded PDFs: **{len(project['papers'])}**")
        st.caption("Phase 6: SQLite, Citations & Comparison Active")

    return selected_page


def main() -> None:
    apply_custom_theme()
    init_session_state()
    selected_page = render_sidebar()
    renderer = PAGE_RENDERERS.get(selected_page, render_dashboard)
    renderer()


if __name__ == "__main__":
    main()
