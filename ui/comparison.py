"""
Research Comparison page: side-by-side matrix across multiple papers via LangGraph.
"""

import pandas as pd
import streamlit as st

from agents.comparison_agent import DEFAULT_COMPARISON_DIMENSIONS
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


def render_comparison_page() -> None:
    """Render the Research Comparison Matrix page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Research Paper Comparison Matrix (LangGraph)",
        f"Project: {project_name} — Compare methods, datasets, findings, and limitations side by side.",
    )

    paper_names = [p["filename"] for p in project["papers"]]
    if len(paper_names) < 2:
        st.warning("Upload at least 2 PDFs to perform a side-by-side comparison.")
        st.button(
            "Go to Upload Research Paper",
            key="cmp_go_upload",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )
        return

    with st.form("comparison_form"):
        selected_papers = st.multiselect(
            "Select Papers to Compare (2 or more)",
            options=paper_names,
            default=paper_names[: min(4, len(paper_names))],
        )
        criteria = st.multiselect(
            "Comparison Dimensions",
            options=DEFAULT_COMPARISON_DIMENSIONS,
            default=["Methodology", "Datasets", "Key Findings", "Limitations"],
        )
        submitted = st.form_submit_button("Compare Papers (LangGraph)", type="primary")
        if submitted:
            if len(selected_papers) < 2:
                st.error("Please select at least 2 papers to compare.")
            elif not criteria:
                st.error("Please select at least 1 comparison dimension.")
            else:
                with st.spinner("Running LangGraph RAG + Research Comparison pipeline..."):
                    wf = run_research_workflow(
                        project_name=project_name,
                        task_type="comparison",
                        selected_papers=selected_papers,
                        options={"comparison_dimensions": criteria},
                        vector_store=vector_store,
                    )
                save_project_config("comparison_result", wf)
                record_workflow_run("comparison", ", ".join(selected_papers), wf)
                log_activity(f"Ran comparison matrix across {len(selected_papers)} papers")

    cmp_wf = project["saved_configs"].get("comparison_result")
    if cmp_wf:
        render_execution_trace(cmp_wf.get("execution_log", []), cmp_wf.get("errors"))
        cmp_out = cmp_wf.get("comparison_output") or {}
        rows = cmp_out.get("rows") or []
        if rows:
            df = pd.DataFrame(rows)
            st.subheader("Side-by-Side Comparison Matrix")
            st.dataframe(df, use_container_width=True, hide_index=True)

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Comparison Table (.csv)",
                data=csv_bytes,
                file_name="research_comparison_matrix.csv",
                mime="text/csv",
            )

        if cmp_out.get("summary_markdown"):
            st.subheader("Comparative Synthesis")
            st.markdown(cmp_out["summary_markdown"])
        if cmp_out.get("citations"):
            st.caption("Sources checked: " + " • ".join(cmp_out["citations"]))
