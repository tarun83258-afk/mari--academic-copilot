"""
Fact Verification page wired to LangGraph Fact-Checking & Peer Review Agent.
"""

from html import escape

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


def render_fact_check_page() -> None:
    """Render the Fact Verification & Peer Review page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Fact Verification & Peer Review (LangGraph)",
        f"Project: {project_name} — Verify paper claims against ChromaDB evidence without fabrication.",
    )

    paper_names = [p["filename"] for p in project["papers"]]
    if not paper_names:
        st.info("Upload PDFs first so claims can be checked directly against your document evidence.")
        st.button(
            "Upload Research Paper",
            key="fc_go_upload",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )

    with st.form("fact_check_form"):
        target_paper = st.selectbox(
            "Target Paper (Optional)",
            options=["All Uploaded Papers"] + paper_names,
        )
        claim_text = st.text_area(
            "Research Claim to Verify",
            placeholder="Paste a claim from a paper (e.g., 'Model X achieves 98% accuracy on Dataset Y').",
            height=120,
        )
        col_q, col_r = st.columns(2)
        with col_q:
            queue_only = st.form_submit_button("Queue Claim")
        with col_r:
            run_now = st.form_submit_button("Verify Claim Now (LangGraph)", type="primary")

        if queue_only or run_now:
            if not claim_text.strip():
                st.error("Please enter a claim to verify.")
            else:
                claims = list(project["saved_configs"].get("queued_claims", []))
                claims.append(
                    {
                        "paper": target_paper,
                        "claim": claim_text.strip(),
                        "status": "Queued" if queue_only else "Verified via LangGraph",
                    }
                )
                save_project_config("queued_claims", claims)
                log_activity("Submitted claim to Fact Verification")
                if queue_only:
                    st.success("Claim queued!")

                if run_now:
                    selected = [] if target_paper == "All Uploaded Papers" else [target_paper]
                    with st.spinner("Running RAG + Fact-Checking LangGraph pipeline..."):
                        wf = run_research_workflow(
                            project_name=project_name,
                            task_type="fact_check",
                            query=claim_text.strip(),
                            selected_papers=selected,
                            options={"claims": [claim_text.strip()]},
                            vector_store=vector_store,
                        )
                    save_project_config("fact_check_result", wf)
                    record_workflow_run("fact_check", claim_text.strip(), wf)

    fc_wf = project["saved_configs"].get("fact_check_result")
    if fc_wf:
        render_execution_trace(fc_wf.get("execution_log", []), fc_wf.get("errors"))
        fc_out = fc_wf.get("fact_check_output") or {}
        if fc_out.get("report_markdown"):
            st.subheader("Fact-Check & Peer Review Report")
            st.markdown(fc_out["report_markdown"])
            if fc_out.get("citations"):
                st.caption("Evidence checked: " + " • ".join(fc_out["citations"]))

    queued_claims = project["saved_configs"].get("queued_claims", [])
    if queued_claims:
        st.subheader(f"Submitted Claims ({len(queued_claims)})")
        for idx, item in enumerate(queued_claims, start=1):
            st.markdown(
                f"""
                <div class="rc-card">
                    <strong>Claim #{idx}</strong>
                    <span class="rc-badge rc-badge-warn" style="float:right;">{escape(item['status'])}</span>
                    <div style="margin-top:0.4rem;">{escape(item['claim'])}</div>
                    <div style="margin-top:0.25rem; font-size:0.85rem; color:#6b7280;">
                        Scope: {escape(item['paper'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
