"""
AI Chatbot page: LangGraph-coordinated RAG Q&A with optional Fact-Check verification.
"""

from datetime import datetime

import streamlit as st

from config.settings import DEFAULT_RAG_TOP_K, get_system_status
from graph.workflow import run_research_workflow
from ui.session_state import (
    clear_chat_history,
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    navigate_to,
    record_workflow_run,
    save_chat_message,
)
from ui.styles import render_execution_trace, render_page_header


def _render_citations(citations: list[dict], show_excerpts: bool) -> None:
    """Display unique source document + page references and optional retrieved excerpts."""
    if not citations:
        return

    seen: set[tuple[str, int]] = set()
    ref_labels: list[str] = []
    for item in citations:
        key = (item["filename"], int(item["page_number"]))
        if key not in seen:
            seen.add(key)
            ref_labels.append(f"`{item['filename']} (Page {item['page_number']})`")

    st.markdown("**Sources Cited / Checked:** " + " • ".join(ref_labels))

    if show_excerpts:
        with st.expander(f"🔎 View Retrieved Chunks ({len(citations)})", expanded=False):
            for idx, item in enumerate(citations, start=1):
                st.markdown(
                    f"**#{idx} — {item['filename']} | Page {item['page_number']}** "
                    f"(Similarity: `{item['similarity']:.2f}`)"
                )
                st.caption(item["excerpt"])


def render_chat_page() -> None:
    """Render the LangGraph-powered RAG AI Research Chatbot page."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()
    status = get_system_status()

    render_page_header(
        "AI Research Chatbot (RAG + LangGraph)",
        f"Project: {project_name} — Ask grounded questions with page citations and optional fact verification.",
    )

    indexed_count = vector_store.count_chunks(project_name)
    paper_names = [p["filename"] for p in project["papers"]]

    if status["gemini_ready"] or status["groq_ready"]:
        st.success(
            f"**RAG Agent Ready:** `{indexed_count}` vector chunk(s) indexed across `{len(paper_names)}` paper(s)."
        )
    else:
        st.warning(
            "**API Key Not Set:** Semantic retrieval from ChromaDB works right now, "
            "and adding `GOOGLE_API_KEY` (or optional `GROQ_API_KEY`) in `.env` enables answer synthesis."
        )

    c_scope, c_topk, c_clear = st.columns([2.2, 1.2, 1])
    with c_scope:
        selected_papers = st.multiselect(
            "Filter Papers (leave empty for all indexed papers)",
            options=paper_names,
            default=[],
        )
    with c_topk:
        top_k = st.slider("Top-K Chunks", min_value=2, max_value=10, value=DEFAULT_RAG_TOP_K)
    with c_clear:
        st.write("")
        st.write("")
        if st.button("Clear Chat History", use_container_width=True):
            clear_chat_history()
            st.rerun()

    col_opt1, col_opt2 = st.columns(2)
    with col_opt1:
        show_excerpts = st.checkbox("Show retrieved source excerpts under answers", value=True)
    with col_opt2:
        verify_with_fc = st.checkbox(
            "Verify answer with Fact-Checker Agent (LangGraph)",
            value=False,
        )

    st.caption(
        f"Active project documents: **{len(paper_names)} PDF(s)** | "
        f"Indexed chunks: **{indexed_count}** | "
        f"Messages in session: **{len(project['chat_history'])}**"
    )

    if not paper_names or indexed_count == 0:
        st.info("Upload and process at least one text-readable PDF to start asking RAG questions.")
        st.button(
            "Go to Upload Research Paper",
            key="chat_go_upload",
            on_click=navigate_to,
            args=("Upload Research Paper",),
        )

    for message in project["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("error"):
                st.error(message["error"])
            if message.get("citations"):
                _render_citations(message["citations"], show_excerpts=show_excerpts)
            if message.get("fact_check"):
                with st.expander("✅ Fact-Checker Peer Verification", expanded=False):
                    st.markdown(message["fact_check"])
            if message.get("execution_log"):
                render_execution_trace(message["execution_log"])
            meta_parts = []
            if message.get("model_used"):
                meta_parts.append(f"Model: {message['model_used']}")
            if message.get("timestamp"):
                meta_parts.append(message["timestamp"])
            if meta_parts:
                st.caption(" | ".join(meta_parts))

    prompt = st.chat_input("Ask a question about your uploaded research papers...")
    if prompt:
        now = datetime.now().strftime("%H:%M:%S")
        prior_history = list(project["chat_history"])
        save_chat_message({"role": "user", "content": prompt, "timestamp": now})

        with st.spinner("Running LangGraph RAG workflow..."):
            wf_state = run_research_workflow(
                project_name=project_name,
                task_type="rag_qa",
                query=prompt,
                selected_papers=selected_papers,
                top_k=top_k,
                chat_history=prior_history,
                options={"verify_claims": verify_with_fc},
                vector_store=vector_store,
            )

        rag_out = wf_state.get("rag_output") or {}
        fc_out = wf_state.get("fact_check_output") or {}
        answer_text = rag_out.get("answer") or wf_state.get("final_summary") or "No answer generated."
        combined_error = rag_out.get("error") or (
            wf_state["errors"][0] if not rag_out and wf_state.get("errors") else ""
        )

        save_chat_message(
            {
                "role": "assistant",
                "content": answer_text,
                "citations": rag_out.get("citations") or [],
                "fact_check": fc_out.get("report_markdown", ""),
                "execution_log": wf_state.get("execution_log") or [],
                "model_used": rag_out.get("model_used", ""),
                "error": combined_error,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }
        )
        record_workflow_run("rag_qa", prompt, wf_state)
        log_activity(f"Asked RAG Chatbot: '{prompt[:50]}'")
        st.rerun()
