"""
Viva Preparation page wired to LangGraph Viva Preparation Agent.
"""

import streamlit as st

from graph.workflow import run_research_workflow
from ui.session_state import (
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    navigate_to,
    record_workflow_run,
    save_project_config,
)
from ui.styles import render_execution_trace, render_page_header


def render_viva_page() -> None:
    """Render the Viva Preparation page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Viva & Exam Preparation (LangGraph)",
        f"Project: {project_name} — Generate grounded viva Q&A, MCQs, and simple explanations.",
    )

    paper_names = [p["filename"] for p in project["papers"]]
    if not paper_names:
        st.info("Upload your project PDFs so viva questions can be grounded directly in your papers.")
        st.button(
            "Upload Research Paper",
            key="viva_go_upload",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )

    with st.form("viva_config_form"):
        practice_mode = st.selectbox(
            "Practice Mode",
            [
                "Structured Viva Questions & Answers",
                "Examiner-Style Follow-Up Questions",
                "Multiple Choice Questions (MCQs)",
                "Technical Term Simplifier",
            ],
        )
        difficulty = st.radio(
            "Difficulty Level",
            ["Basic", "Intermediate", "Advanced", "Mixed (All Levels)"],
            horizontal=True,
        )
        num_questions = st.slider("Number of Questions", min_value=3, max_value=20, value=8)
        target_papers = st.multiselect(
            "Papers to Cover",
            options=paper_names,
            default=paper_names,
        )
        submitted = st.form_submit_button("Generate Viva Questions (LangGraph)", type="primary")
        if submitted:
            with st.spinner("Generating viva study set via LangGraph Viva Agent..."):
                wf = run_research_workflow(
                    project_name=project_name,
                    task_type="viva",
                    selected_papers=target_papers,
                    options={
                        "viva_mode": practice_mode,
                        "viva_difficulty": difficulty,
                        "viva_num_questions": num_questions,
                    },
                    vector_store=vector_store,
                )
            save_project_config("viva_result", wf)
            record_workflow_run("viva", practice_mode, wf)
            log_activity(f"Generated Viva Q&A ({difficulty}, {num_questions} items)")

    viva_wf = project["saved_configs"].get("viva_result")
    if viva_wf:
        render_execution_trace(viva_wf.get("execution_log", []), viva_wf.get("errors"))
        viva_out = viva_wf.get("viva_output") or {}
        if viva_out.get("content_markdown"):
            st.subheader(f"Generated Viva Material — {viva_out.get('difficulty', '')}")
            st.markdown(viva_out["content_markdown"])
