"""
Home Dashboard page: project overview, quick actions, agent status, and Phase 1 check.
"""

from html import escape

import streamlit as st

from config.settings import AGENT_CATALOG, APP_TITLE, get_system_status
from graph.workflow import run_research_workflow
from ui.session_state import (
    clear_project_memory,
    create_project,
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    navigate_to,
    record_workflow_run,
    save_project_config,
)
from ui.styles import render_execution_trace, render_page_header


def render_dashboard() -> None:
    """Render the Home Dashboard page."""
    render_page_header(
        APP_TITLE,
        "Academic workspace for paper discovery, RAG Q&A, literature reviews, fact-checking, PPTs & viva prep.",
    )

    project_name = get_active_project_name()
    project = get_active_project()
    status = get_system_status()

    # Project Management Row
    with st.container():
        st.subheader("Active Research Project")
        col_info, col_create = st.columns([1.2, 1])

        with col_info:
            desc_html = (
                f'<div style="margin:0.4rem 0; color:#374151;">{escape(project["description"])}</div>'
                if project.get("description")
                else ""
            )
            st.markdown(
                f"""
                <div class="rc-card">
                    <strong>Current Project:</strong> <code>{escape(project_name)}</code>
                    {desc_html}
                    <div style="margin-top:0.35rem; font-size:0.85rem; color:#6b7280;">
                        Created: {escape(project['created_at'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_create:
            with st.expander("➕ Create a New Research Project", expanded=False):
                with st.form("create_project_form", clear_on_submit=True):
                    new_name = st.text_input(
                        "Project Name",
                        placeholder="e.g., Federated Learning Healthcare Survey",
                    )
                    new_desc = st.text_input(
                        "Short Description (Optional)",
                        placeholder="e.g., Comparing privacy-preserving medical AI papers",
                    )
                    submitted = st.form_submit_button("Create Project", type="primary")
                    if submitted:
                        ok, msg = create_project(new_name, new_desc)
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

    # Project Statistics
    st.subheader("Project Statistics")
    papers = project["papers"]
    processed_count = sum(1 for p in papers if p.get("processed", False))
    total_projects = len(st.session_state["projects"])
    chat_queries = sum(1 for m in project["chat_history"] if m["role"] == "user")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Research Projects", total_projects)
    with m2:
        st.metric("Uploaded Papers", len(papers))
    with m3:
        st.metric("Processed Papers", processed_count)
    with m4:
        st.metric("Session Questions", chat_queries)

    # Quick Actions
    st.subheader("Quick Actions")
    qa1, qa2, qa3, qa4 = st.columns(4)
    with qa1:
        st.button(
            "📄 Upload Papers",
            use_container_width=True,
            type="primary",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )
    with qa2:
        st.button(
            "💬 AI Chatbot",
            use_container_width=True,
            on_click=navigate_to,
            args=("AI Chatbot",),
        )
    with qa3:
        st.button(
            "📚 Literature Review",
            use_container_width=True,
            on_click=navigate_to,
            args=("Literature Review",),
        )
    with qa4:
        st.button(
            "📊 PPT Generator",
            use_container_width=True,
            on_click=navigate_to,
            args=("PPT Generator",),
        )

    st.divider()

    # Agent Status & Recent Activity
    left_col, right_col = st.columns([1.3, 1])

    with left_col:
        st.subheader("Multi-Agent System Status")
        for agent in AGENT_CATALOG:
            is_active = bool(agent.get("active", False))
            badge_class = "rc-badge rc-badge-ok" if is_active else "rc-badge rc-badge-warn"
            badge_text = agent["phase"] if is_active else f"Scheduled: {agent['phase']}"
            st.markdown(
                f"""
                <div class="rc-card">
                    <strong>{escape(agent['name'])}</strong>
                    <span class="{badge_class}" style="float:right;">
                        {escape(badge_text)}
                    </span>
                    <div style="margin-top:0.35rem; font-size:0.9rem; color:#4b5563;">
                        {escape(agent['purpose'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with right_col:
        st.subheader("Recent Activities")
        activity_items = "".join(
            f"<li style='margin-bottom:0.3rem;'>{escape(entry)}</li>"
            for entry in project["activity_log"][:8]
        )
        st.markdown(
            f'<div class="rc-card"><ul style="margin:0; padding-left:1.2rem;">{activity_items}</ul></div>',
            unsafe_allow_html=True,
        )

        st.subheader("Environment & API Key Check (Phase 1)")
        gemini_line = (
            "✅ <strong>Google Gemini Key:</strong> <code>Configured</code> (value hidden)"
            if status["gemini_ready"]
            else "⚠️ <strong>Google Gemini Key:</strong> <code>Not Set</code> — add <code>GOOGLE_API_KEY</code> in <code>.env</code>"
        )
        groq_line = (
            "✅ <strong>Groq Key (Optional):</strong> <code>Configured</code>"
            if status["groq_ready"]
            else "ℹ️ <strong>Groq Key (Optional):</strong> <code>Not Set</code>"
        )
        s2_line = (
            "✅ <strong>Semantic Scholar Key (Optional):</strong> <code>Configured</code>"
            if status["semantic_scholar_ready"]
            else "ℹ️ <strong>Semantic Scholar Key (Optional):</strong> <code>Not Set</code>"
        )
        st.markdown(
            f"""
            <div class="rc-soft-card">
                <div style="margin-bottom:0.35rem;">✅ <strong>Python:</strong> <code>{escape(status['python_version'])}</code></div>
                <div style="margin-bottom:0.35rem;">✅ <strong>Streamlit:</strong> <code>{escape(st.__version__)}</code></div>
                <div style="margin-bottom:0.35rem;">{gemini_line}</div>
                <div style="margin-bottom:0.35rem;">{groq_line}</div>
                <div>{s2_line}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.subheader("🤖 LangGraph Multi-Agent Workflow Runner")
    st.caption(
        "Coordinate multiple specialized agents using shared state and conditional routing."
    )
    workflow_labels = {
        "Full Multi-Agent Research Pipeline (All Agents)": "full_research_pipeline",
        "Literature Review + Fact-Check Pipeline": "literature_review",
        "Side-by-Side Paper Comparison Matrix": "comparison",
        "RAG Q&A + Fact Verification": "fact_check",
        "Presentation Outline Pipeline": "presentation",
        "Viva Preparation Pipeline": "viva",
        "Academic Paper Discovery": "discovery",
    }
    with st.form("langgraph_dashboard_form"):
        selected_label = st.selectbox("Select Workflow Mode", list(workflow_labels.keys()))
        workflow_query = st.text_input(
            "Topic, Question, or Claim (Optional for document pipelines)",
            placeholder="e.g., Multi-agent retrieval-augmented generation in healthcare",
        )
        run_btn = st.form_submit_button("Run LangGraph Workflow", type="primary")
        if run_btn:
            task_type = workflow_labels[selected_label]
            with st.spinner("Executing LangGraph multi-agent workflow..."):
                wf_result = run_research_workflow(
                    project_name=project_name,
                    task_type=task_type,
                    query=workflow_query,
                    vector_store=get_vector_store(),
                )
            save_project_config("last_workflow", wf_result)
            record_workflow_run(task_type, workflow_query, wf_result)
            log_activity(f"Ran LangGraph workflow '{task_type}' ({wf_result['status']})")

    last_wf = project["saved_configs"].get("last_workflow")
    if last_wf:
        st.caption(
            f"Last Workflow Status: **{last_wf.get('status', 'unknown')}** | "
            f"Route: `{' -> '.join(last_wf.get('route_plan') or ['none'])}`"
        )
        render_execution_trace(last_wf.get("execution_log", []), last_wf.get("errors"))
        if last_wf.get("final_summary"):
            with st.expander("📄 View Combined Workflow Output", expanded=True):
                st.markdown(last_wf["final_summary"])

    st.divider()
    col_mem_info, col_mem_btn = st.columns([3, 1])
    with col_mem_info:
        wf_count = len(project.get("workflow_history", []))
        st.caption(
            f"Persistent SQLite Project Memory: **{wf_count} saved workflow run(s)** | "
            f"**{len(project['chat_history'])} chat message(s)**."
        )
    with col_mem_btn:
        if st.button("🧹 Clear Project History", use_container_width=True):
            clear_project_memory()
            st.success("Cleared project chat, workflow history, and saved outputs.")
            st.rerun()
