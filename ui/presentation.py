"""
PPT Generator page wired to LangGraph Presentation Generation Agent.
"""

import streamlit as st

from agents.presentation_agent import DEFAULT_SLIDE_SECTIONS
from graph.workflow import run_research_workflow
from ui.session_state import (
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    record_workflow_run,
    save_project_config,
)
from ui.styles import render_execution_trace, render_page_header


def render_presentation_page() -> None:
    """Render the PPT Generator page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "PowerPoint Presentation Generator (LangGraph)",
        f"Project: {project_name} — Generate a structured slide outline now; `.pptx` file download connects in Phase 7.",
    )
    st.info(
        "**Phase 5 Active / Phase 7 Export Pending:** LangGraph generates your slide-by-slide outline from uploaded papers. "
        "Downloadable `.pptx` deck generation (`python-pptx`) will be added in **Phase 7**."
    )

    with st.form("ppt_config_form"):
        deck_title = st.text_input(
            "Presentation Title",
            value=project["saved_configs"].get("ppt", {}).get("title", project_name),
        )
        presenter_name = st.text_input(
            "Student / Presenter Name",
            value=project["saved_configs"].get("ppt", {}).get("presenter", ""),
            placeholder="e.g., Tarun (Final Year CSDS)",
        )
        slide_count = st.slider("Number of Slides", min_value=5, max_value=15, value=12)
        sections = st.multiselect(
            "Slide Sections to Include",
            options=DEFAULT_SLIDE_SECTIONS,
            default=DEFAULT_SLIDE_SECTIONS[:slide_count],
        )
        submitted = st.form_submit_button("Generate Slide Outline (LangGraph)", type="primary")
        if submitted:
            if not deck_title.strip():
                st.error("Please enter a presentation title.")
            else:
                save_project_config(
                    "ppt",
                    {
                        "title": deck_title.strip(),
                        "presenter": presenter_name.strip(),
                        "slide_count": slide_count,
                        "sections": sections,
                    },
                )
                with st.spinner("Generating slide outline via LangGraph Presentation Agent..."):
                    wf = run_research_workflow(
                        project_name=project_name,
                        task_type="presentation",
                        options={
                            "ppt_title": deck_title.strip(),
                            "presenter": presenter_name.strip(),
                            "slide_count": slide_count,
                            "ppt_sections": sections,
                        },
                        vector_store=vector_store,
                    )
                save_project_config("ppt_result", wf)
                record_workflow_run("presentation", deck_title.strip(), wf)
                log_activity(f"Generated {slide_count}-slide outline via LangGraph")

    ppt_wf = project["saved_configs"].get("ppt_result")
    if ppt_wf:
        render_execution_trace(ppt_wf.get("execution_log", []), ppt_wf.get("errors"))
        ppt_out = ppt_wf.get("presentation_output") or {}
        if ppt_out.get("outline_markdown"):
            st.subheader("Generated Slide Outline")
            st.markdown(ppt_out["outline_markdown"])
