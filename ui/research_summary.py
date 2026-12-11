"""
Research Summary & Paper Discovery page wired to LangGraph agents.
"""

import streamlit as st

from graph.workflow import run_research_workflow
from services.citation_service import build_citation_from_discovered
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


def render_research_summary_page() -> None:
    """Render the Research Summary & Discovery workspace."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Research Summary & Discovery",
        f"Project: {project_name} — Summarize uploaded papers via RAG or discover verified papers via OpenAlex & Semantic Scholar.",
    )

    tab_paper, tab_discover = st.tabs(
        ["📄 Summarize Uploaded Paper", "🔎 Discover Related Papers"]
    )

    with tab_paper:
        paper_names = [p["filename"] for p in project["papers"]]
        if not paper_names:
            st.warning("No PDFs uploaded in this project yet.")
            st.button(
                "Go to Upload Research Paper",
                key="sum_go_upload",
                on_click=navigate_to,
                args=("Upload Research Paper",),
            )
        else:
            selected_paper = st.selectbox("Select an uploaded PDF", paper_names)
            detail_level = st.radio(
                "Summary Detail Level",
                ["Executive Brief", "Structured Academic Summary", "Methodology & Results Focus"],
                horizontal=True,
            )
            if st.button("Generate Paper Summary (LangGraph)", type="primary", key="run_sum_btn"):
                prompt = (
                    f"Provide a {detail_level} of '{selected_paper}', covering objectives, "
                    "methodology, datasets, key results, and limitations with page citations."
                )
                with st.spinner("Summarizing paper via LangGraph RAG Agent..."):
                    wf = run_research_workflow(
                        project_name=project_name,
                        task_type="rag_qa",
                        query=prompt,
                        selected_papers=[selected_paper],
                        top_k=6,
                        vector_store=vector_store,
                    )
                save_project_config("summary_result", wf)
                record_workflow_run("rag_qa", prompt, wf)
                log_activity(f"Ran summary workflow for '{selected_paper}'")

            sum_wf = project["saved_configs"].get("summary_result")
            if sum_wf:
                render_execution_trace(sum_wf.get("execution_log", []), sum_wf.get("errors"))
                rag_out = sum_wf.get("rag_output") or {}
                if rag_out.get("answer"):
                    st.markdown(rag_out["answer"])

    with tab_discover:
        with st.form("discovery_query_form"):
            topic = st.text_input(
                "Research Topic or Question",
                value=project["saved_configs"].get("discovery_topic", ""),
                placeholder="e.g., Retrieval-Augmented Generation for clinical decision support",
            )
            source = st.selectbox(
                "Preferred Academic Source",
                ["OpenAlex API", "Semantic Scholar API", "Both Sources"],
            )
            max_results = st.slider("Maximum Papers to Fetch", min_value=3, max_value=15, value=8)
            submitted = st.form_submit_button("Search Academic Papers (LangGraph)", type="primary")
            if submitted:
                if not topic.strip():
                    st.error("Please enter a research topic or question.")
                else:
                    save_project_config("discovery_topic", topic.strip())
                    with st.spinner("Searching academic papers via Research Discovery Agent..."):
                        wf = run_research_workflow(
                            project_name=project_name,
                            task_type="discovery",
                            query=topic.strip(),
                            options={"preferred_source": source, "max_results": max_results},
                            vector_store=vector_store,
                        )
                    save_project_config("discovery_result", wf)
                    record_workflow_run("discovery", topic.strip(), wf)
                    log_activity(f"Searched papers for '{topic.strip()}' via {source}")

        disc_wf = project["saved_configs"].get("discovery_result")
        if disc_wf:
            render_execution_trace(disc_wf.get("execution_log", []), disc_wf.get("errors"))
            papers = (disc_wf.get("discovery_output") or {}).get("papers") or []
            if papers:
                st.subheader(f"Discovered Papers ({len(papers)})")
                for idx, paper in enumerate(papers, start=1):
                    authors = ", ".join(paper.get("authors") or []) or "Unknown authors"
                    year = paper.get("year") or "N/A"
                    cit_entry = build_citation_from_discovered(paper)
                    with st.expander(f"{idx}. {paper['title']} ({year}) [{paper.get('source', '')}]"):
                        st.write(f"**Authors:** {authors}")
                        if paper.get("doi"):
                            st.write(f"**DOI:** {paper['doi']}")
                        if paper.get("url"):
                            st.write(f"**Source Link:** {paper['url']}")
                        if paper.get("abstract"):
                            st.write(f"**Abstract:** {paper['abstract']}")
                        st.caption(f"**APA 7th:** {cit_entry.apa_citation}")
