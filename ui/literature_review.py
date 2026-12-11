"""
Literature Review & APA 7th Edition Citation Manager page.
"""

import streamlit as st

from graph.workflow import run_research_workflow
from services.citation_service import (
    build_citation_from_discovered,
    build_citation_from_paper,
    export_apa_markdown,
    export_apa_text,
)
from ui.session_state import (
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    navigate_to,
    record_workflow_run,
    save_project_config,
    update_paper_citation_metadata,
)
from ui.styles import render_execution_trace, render_page_header


def render_literature_review_page() -> None:
    """Render the Literature Review & APA Citations page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Literature Review & APA Citations",
        f"Project: {project_name} — Synthesize themes, methods, gaps, and export verified APA 7th references.",
    )

    paper_names = [p["filename"] for p in project["papers"]]
    if len(paper_names) < 2:
        st.warning(
            f"A literature review compares multiple papers. You currently have **{len(paper_names)}** uploaded PDF(s)."
        )
        st.button(
            "Upload More Papers",
            key="lit_go_upload",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )

    with st.form("lit_review_config_form"):
        selected = st.multiselect(
            "Select Papers to Include",
            options=paper_names,
            default=paper_names,
        )
        sections = st.multiselect(
            "Required Review Sections",
            options=[
                "Common Research Themes",
                "Methodology Comparison",
                "Datasets & Evaluation Metrics",
                "Key Results & Agreements",
                "Contradictions & Differences",
                "Research Gaps",
            ],
            default=[
                "Common Research Themes",
                "Methodology Comparison",
                "Datasets & Evaluation Metrics",
                "Research Gaps",
            ],
        )
        focus_query = st.text_input(
            "Optional Focus Question / Theme",
            placeholder="e.g., Compare accuracy and latency trade-offs across models",
        )
        include_peer_review = st.checkbox("Run Fact-Checking & Peer Review verification step", value=True)
        submitted = st.form_submit_button("Generate Literature Review (LangGraph)", type="primary")
        if submitted:
            if not selected:
                st.error("Please select at least one paper (two or more recommended).")
            else:
                with st.spinner("Coordinating RAG, Literature Review, and Fact-Checker agents..."):
                    wf = run_research_workflow(
                        project_name=project_name,
                        task_type="literature_review",
                        query=focus_query,
                        selected_papers=selected,
                        options={
                            "review_sections": sections,
                            "skip_fact_check": not include_peer_review,
                        },
                        vector_store=vector_store,
                    )
                save_project_config("literature_result", wf)
                record_workflow_run("literature_review", focus_query, wf)
                log_activity(f"Ran Literature Review workflow across {len(selected)} paper(s)")

    lit_wf = project["saved_configs"].get("literature_result")
    if lit_wf:
        render_execution_trace(lit_wf.get("execution_log", []), lit_wf.get("errors"))
        lit_out = lit_wf.get("literature_output") or {}
        if lit_out.get("review_markdown"):
            st.subheader("Structured Literature Review")
            st.markdown(lit_out["review_markdown"])
            if lit_out.get("citations"):
                st.caption("Sources referenced: " + " • ".join(lit_out["citations"]))
        fc_out = lit_wf.get("fact_check_output") or {}
        if fc_out.get("report_markdown"):
            with st.expander("✅ Peer-Review & Claim Verification Notes", expanded=False):
                st.markdown(fc_out["report_markdown"])

    st.divider()
    st.subheader("📖 APA 7th Edition Citation Manager")
    st.caption(
        "Generates references strictly from verified paper metadata without fabricating authors, years, or DOIs."
    )

    citation_entries = [build_citation_from_paper(p) for p in project["papers"]]
    discovered_papers = (
        (project["saved_configs"].get("discovery_result") or {})
        .get("discovery_output", {})
        .get("papers", [])
    )
    for d_paper in discovered_papers:
        citation_entries.append(build_citation_from_discovered(d_paper))

    if not citation_entries:
        st.info("Upload PDFs or search papers in Research Summary to generate APA 7th Edition references.")
    else:
        for idx, entry in enumerate(citation_entries, start=1):
            st.markdown(f"**{idx}.** {entry.apa_citation}")
            if not entry.metadata_complete:
                st.caption(
                    f"⚠️ Incomplete metadata ({', '.join(entry.missing_fields)}) — never fabricated; "
                    "you can add verified details below."
                )

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                "⬇️ Download APA References (.txt)",
                data=export_apa_text(citation_entries),
                file_name="apa_references.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                "⬇️ Download APA References (.md)",
                data=export_apa_markdown(citation_entries),
                file_name="apa_references.md",
                mime="text/markdown",
                use_container_width=True,
            )

    if project["papers"]:
        with st.expander("✏️ Edit Verified Metadata for Uploaded PDF", expanded=False):
            paper_map = {p["filename"]: p for p in project["papers"]}
            edit_fname = st.selectbox("Select Uploaded PDF", list(paper_map.keys()), key="cit_edit_pdf")
            target_p = paper_map[edit_fname]
            with st.form("edit_citation_meta_form"):
                title_in = st.text_input("Paper Title", value=target_p.get("pdf_title", ""))
                author_in = st.text_input(
                    "Author(s) (separate multiple authors with `;`)",
                    value=target_p.get("pdf_author", ""),
                    placeholder="e.g., Ashish Vaswani; Noam Shazeer",
                )
                year_in = st.text_input("Publication Year", value=target_p.get("pdf_year", ""), placeholder="e.g., 2024")
                doi_in = st.text_input("DOI (Optional)", value=target_p.get("doi", ""), placeholder="e.g., 10.18653/v1/...")
                url_in = st.text_input("Source URL (Optional)", value=target_p.get("source_url", ""))
                if st.form_submit_button("Save Verified Metadata", type="primary"):
                    update_paper_citation_metadata(
                        target_p["id"], title_in, author_in, year_in, doi_in, url_in
                    )
                    st.success(f"Saved verified citation metadata for '{edit_fname}'.")
                    st.rerun()
