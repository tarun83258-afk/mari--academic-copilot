"""
Upload Research Paper page: multi-PDF upload, validation, extraction, and ChromaDB indexing.
"""

import uuid

import pandas as pd
import streamlit as st

from config.settings import MAX_PDF_SIZE_MB
from document_processing.chunker import DocumentChunk, chunk_pages
from document_processing.pdf_loader import (
    extract_pages_from_pdf,
    save_pdf_to_project_dir,
    validate_pdf_bytes,
)
from ui.session_state import (
    add_processed_paper,
    clear_uploaded_papers,
    get_active_project,
    get_active_project_name,
    get_vector_store,
    log_activity,
    remove_uploaded_paper,
)
from ui.styles import render_page_header


def render_upload_page() -> None:
    """Render the Upload Research Paper page with Phase 3 extraction & Phase 4 ChromaDB indexing."""
    project_name = get_active_project_name()
    project = get_active_project()
    vector_store = get_vector_store()

    render_page_header(
        "Upload & Process Research Papers",
        f"Project: {project_name} — Extract text, chunk, and index PDFs in ChromaDB (max {MAX_PDF_SIZE_MB} MB each).",
    )
    st.info(
        "**Phase 4 Active:** Uploaded PDFs are validated, extracted page-by-page (PyMuPDF), chunked, embedded, "
        "and stored in ChromaDB automatically. Ask cited questions on the **AI Chatbot** page."
    )

    with st.expander("⚙️ Text Chunking Settings", expanded=False):
        c_size, c_overlap = st.columns(2)
        with c_size:
            chunk_size = st.slider(
                "Chunk Size (characters)", min_value=300, max_value=2000, value=1000, step=100
            )
        with c_overlap:
            max_overlap = max(0, chunk_size - 100)
            chunk_overlap = st.slider(
                "Chunk Overlap (characters)",
                min_value=0,
                max_value=min(500, max_overlap),
                value=min(200, max_overlap),
                step=50,
            )

    uploaded_files = st.file_uploader(
        "Select one or more academic research papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help=f"Accepted format: valid, non-encrypted PDF files up to {MAX_PDF_SIZE_MB} MB each.",
    )

    if uploaded_files:
        existing_names = {p["filename"] for p in project["papers"]}
        if st.button("Process & Index Selected PDFs", type="primary"):
            progress = st.progress(0, text="Starting PDF processing and indexing...")
            total = len(uploaded_files)
            added_count = 0
            errors: list[str] = []
            warnings: list[str] = []

            for idx, file_obj in enumerate(uploaded_files, start=1):
                progress.progress(
                    int((idx - 1) / total * 100),
                    text=f"Processing & embedding {file_obj.name} ({idx}/{total})...",
                )
                if file_obj.name in existing_names:
                    warnings.append(f"Skipped '{file_obj.name}' — already exists in this project.")
                    continue

                raw_bytes = file_obj.getvalue()
                valid, err_msg = validate_pdf_bytes(file_obj.name, raw_bytes)
                if not valid:
                    errors.append(err_msg)
                    continue

                try:
                    paper_id = str(uuid.uuid4())[:8]
                    extraction = extract_pages_from_pdf(raw_bytes, filename=file_obj.name)
                    chunks = chunk_pages(
                        extraction.pages,
                        filename=extraction.filename,
                        paper_id=paper_id,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    saved_path = save_pdf_to_project_dir(
                        project_name=project_name,
                        filename=extraction.filename,
                        data=raw_bytes,
                    )
                    indexed_count = 0
                    if chunks:
                        try:
                            indexed_count = vector_store.add_chunks(project_name, chunks)
                        except Exception as vec_exc:
                            warnings.append(
                                f"{extraction.filename}: Extracted text, but ChromaDB indexing failed ({vec_exc})."
                            )

                    add_processed_paper(
                        filename=extraction.filename,
                        size_bytes=len(raw_bytes),
                        extraction=extraction,
                        chunks=chunks,
                        saved_path=saved_path,
                        paper_id=paper_id,
                        indexed_chunks=indexed_count,
                    )
                    existing_names.add(extraction.filename)
                    added_count += 1
                    for warn in extraction.warnings:
                        warnings.append(f"{extraction.filename}: {warn}")
                except Exception as exc:
                    errors.append(f"Failed to process '{file_obj.name}': {exc}")

            progress.progress(100, text="Completed PDF processing and indexing.")
            for warn in warnings:
                st.warning(warn)
            for err in errors:
                st.error(err)
            if added_count:
                st.success(
                    f"Successfully processed and indexed {added_count} PDF file(s) in '{project_name}'."
                )
                st.rerun()

    st.divider()
    total_vectors = vector_store.count_chunks(project_name)
    st.subheader(
        f"Uploaded & Indexed Documents ({len(project['papers'])}) — {total_vectors} ChromaDB Vector(s)"
    )

    if not project["papers"]:
        st.info(
            "No research papers uploaded in this project yet. Select one or more PDF files above "
            "and click **Process & Index Selected PDFs**."
        )
        return

    # Allow indexing any extracted papers that were not yet stored in ChromaDB
    unindexed = [p for p in project["papers"] if p.get("chunks") and not p.get("indexed_in_chroma")]
    if unindexed:
        if st.button(f"Index {len(unindexed)} Unindexed Paper(s) in ChromaDB"):
            for paper in unindexed:
                chunk_models = [DocumentChunk(**c) for c in paper["chunks"]]
                added = vector_store.add_chunks(project_name, chunk_models)
                paper["indexed_chunks"] = added
                paper["indexed_in_chroma"] = added > 0
                paper["status"] = f"Indexed ({paper['page_count']} pages, {added} vectors)"
            log_activity(f"Indexed {len(unindexed)} existing PDF(s) into ChromaDB")
            st.rerun()

    table_rows = [
        {
            "ID": paper["id"],
            "File Name": paper["filename"],
            "Size (KB)": paper["size_kb"],
            "Pages": paper.get("page_count", 0),
            "Words": paper.get("total_words", 0),
            "Chunks": paper.get("chunk_count", 0),
            "Vectors": paper.get("indexed_chunks", 0),
            "Status": paper["status"],
        }
        for paper in project["papers"]
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # Page-wise & chunk inspection for real extracted PDF content
    st.subheader("Inspect Extracted PDF Content")
    paper_lookup = {paper["filename"]: paper for paper in project["papers"]}
    selected_name = st.selectbox("Choose a processed document to inspect", list(paper_lookup.keys()))
    selected_paper = paper_lookup[selected_name]

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Pages", selected_paper.get("page_count", 0))
    with m2:
        st.metric("Words Extracted", selected_paper.get("total_words", 0))
    with m3:
        st.metric("Chunks Created", selected_paper.get("chunk_count", 0))
    with m4:
        st.metric("Indexed Vectors", selected_paper.get("indexed_chunks", 0))

    if selected_paper.get("pdf_title") or selected_paper.get("pdf_author"):
        st.caption(
            f"PDF Metadata — Title: {selected_paper.get('pdf_title') or 'N/A'} | "
            f"Author: {selected_paper.get('pdf_author') or 'N/A'}"
        )

    for warn in selected_paper.get("warnings", []):
        st.warning(warn)

    pages = selected_paper.get("pages", [])
    chunks = selected_paper.get("chunks", [])
    tab_pages, tab_chunks = st.tabs(["📃 Page-Wise Extracted Text", "🧩 Generated Chunks"])

    with tab_pages:
        if not pages:
            st.warning("No page records found for this file.")
        else:
            page_numbers = [p["page_number"] for p in pages]
            selected_page_num = st.selectbox(
                "Select Page Number",
                options=page_numbers,
                format_func=lambda n: f"Page {n}",
            )
            page_obj = next(p for p in pages if p["page_number"] == selected_page_num)
            st.caption(
                f"Page {page_obj['page_number']} — {page_obj['word_count']} words, {page_obj['char_count']} characters"
            )
            st.text_area(
                "Cleaned Page Text",
                value=page_obj["text"] or "(No selectable text found on this page.)",
                height=280,
                disabled=True,
                key=f"page_preview_{selected_paper['id']}_{selected_page_num}",
            )

    with tab_chunks:
        if not chunks:
            st.warning("No text chunks were generated (no selectable text found).")
        else:
            chunk_idx = st.number_input(
                "Select Chunk Index",
                min_value=0,
                max_value=len(chunks) - 1,
                value=0,
                step=1,
            )
            chunk_obj = chunks[int(chunk_idx)]
            st.caption(
                f"Chunk ID: `{chunk_obj['chunk_id']}` | Source Page: {chunk_obj['page_number']} | "
                f"Length: {chunk_obj['char_count']} characters"
            )
            st.text_area(
                "Chunk Text",
                value=chunk_obj["text"],
                height=220,
                disabled=True,
                key=f"chunk_preview_{selected_paper['id']}_{int(chunk_idx)}",
            )

    st.divider()
    st.markdown("**Manage Uploaded Files**")
    for paper in project["papers"]:
        c1, c2, c3 = st.columns([3, 2, 1])
        with c1:
            st.write(f"📄 **{paper['filename']}** ({paper['size_kb']} KB)")
        with c2:
            st.caption(paper["status"])
        with c3:
            if st.button("Delete", key=f"del_{paper['id']}", use_container_width=True):
                remove_uploaded_paper(paper["id"])
                st.rerun()

    st.divider()
    if st.button("🗑️ Clear All Uploaded PDFs in Project"):
        clear_uploaded_papers()
        st.rerun()
