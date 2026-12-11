"""
Shared Streamlit session-state management backed by SQLite & ChromaDB persistence.
"""

from datetime import datetime
from pathlib import Path
from typing import Any
import uuid

import streamlit as st

from config.settings import DATA_DIR, PAGES
from database.sqlite_db import SQLiteDatabase
from database.vector_store import ChromaVectorStore
from document_processing.chunker import DocumentChunk
from document_processing.pdf_loader import PDFExtractionResult


@st.cache_resource
def get_vector_store() -> ChromaVectorStore:
    """Return a cached ChromaDB PersistentClient wrapper across Streamlit reruns."""
    return ChromaVectorStore()


@st.cache_resource
def get_db() -> SQLiteDatabase:
    """Return a cached SQLiteDatabase instance across Streamlit reruns."""
    return SQLiteDatabase()


def _now_label() -> str:
    """Return a readable local timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _safe_unlink_upload(saved_path: str | None) -> None:
    """Delete a stored upload file only if it resides inside DATA_DIR/uploads."""
    if not saved_path:
        return
    try:
        target = Path(saved_path).resolve()
        uploads_root = (DATA_DIR / "uploads").resolve()
        if target.is_relative_to(uploads_root) and target.is_file():
            target.unlink()
    except OSError:
        pass


def _load_project_from_db(db: SQLiteDatabase, project_row: dict[str, Any]) -> dict[str, Any]:
    """Hydrate an in-memory project dict from SQLite tables."""
    name = project_row["name"]
    return {
        "created_at": project_row["created_at"],
        "description": project_row["description"],
        "papers": db.load_papers(name),
        "chat_history": db.load_chat_history(name),
        "activity_log": db.load_activities(name) or [f"{project_row['created_at']} — Project initialized"],
        "saved_configs": db.load_configs(name),
        "workflow_history": db.load_workflow_runs(name),
    }


def init_session_state() -> None:
    """Initialize Streamlit session state from SQLite on first run in a session."""
    if "current_page" not in st.session_state or st.session_state["current_page"] not in PAGES:
        st.session_state["current_page"] = "Home Dashboard"

    if "projects" not in st.session_state:
        db = get_db()
        project_rows = db.list_projects()
        st.session_state["projects"] = {
            row["name"]: _load_project_from_db(db, row) for row in project_rows
        }

    if (
        "active_project" not in st.session_state
        or st.session_state["active_project"] not in st.session_state["projects"]
    ):
        st.session_state["active_project"] = next(iter(st.session_state["projects"]))


def navigate_to(page_name: str) -> None:
    """Switch the active page safely."""
    if page_name in PAGES:
        st.session_state["current_page"] = page_name


def get_active_project_name() -> str:
    """Return the currently selected project name."""
    init_session_state()
    return st.session_state["active_project"]


def get_active_project() -> dict[str, Any]:
    """Return the dictionary representing the active project."""
    init_session_state()
    return st.session_state["projects"][st.session_state["active_project"]]


def log_activity(message: str) -> None:
    """Prepend a timestamped activity entry in session state and persist to SQLite."""
    project_name = get_active_project_name()
    project = get_active_project()
    entry = f"{_now_label()} — {message}"
    project["activity_log"].insert(0, entry)
    project["activity_log"] = project["activity_log"][:25]
    get_db().append_activity(project_name, entry)


def create_project(name: str, description: str = "") -> tuple[bool, str]:
    """Create, persist, and activate a new research project if valid and unique."""
    init_session_state()
    clean_name = " ".join(name.strip().split())
    if not clean_name:
        return False, "Please enter a project name."
    if len(clean_name) > 80:
        return False, "Project name must be 80 characters or fewer."
    if clean_name in st.session_state["projects"]:
        return False, f"A project named '{clean_name}' already exists."

    row = get_db().create_project(clean_name, description)
    st.session_state["projects"][clean_name] = _load_project_from_db(get_db(), row)
    st.session_state["active_project"] = clean_name
    return True, f"Created and switched to project '{clean_name}'."


def add_processed_paper(
    filename: str,
    size_bytes: int,
    extraction: PDFExtractionResult,
    chunks: list[DocumentChunk],
    saved_path: Path,
    paper_id: str | None = None,
    indexed_chunks: int = 0,
) -> dict[str, Any]:
    """Store a validated, extracted, and Chroma-indexed PDF record in memory and SQLite."""
    project_name = get_active_project_name()
    project = get_active_project()
    pid = paper_id or str(uuid.uuid4())[:8]
    has_text = not extraction.is_likely_scanned and extraction.total_chars > 0

    if not has_text:
        status = f"Uploaded ({extraction.page_count} pages — no selectable text)"
    elif indexed_chunks > 0:
        status = f"Indexed ({extraction.page_count} pages, {indexed_chunks} vectors)"
    else:
        status = f"Extracted ({extraction.page_count} pages — not indexed yet)"

    record = {
        "id": pid,
        "filename": filename,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 1),
        "uploaded_at": _now_label(),
        "saved_path": str(saved_path),
        "processed": has_text,
        "indexed_in_chroma": indexed_chunks > 0,
        "indexed_chunks": indexed_chunks,
        "status": status,
        "page_count": extraction.page_count,
        "total_words": extraction.total_words,
        "total_chars": extraction.total_chars,
        "chunk_count": len(chunks),
        "pdf_title": extraction.pdf_title,
        "pdf_author": extraction.pdf_author,
        "pdf_year": "",
        "doi": "",
        "source_url": "",
        "warnings": extraction.warnings,
        "pages": [p.model_dump() for p in extraction.pages],
        "chunks": [c.model_dump() for c in chunks],
    }
    project["papers"].append(record)
    get_db().save_paper(project_name, record)
    log_activity(
        f"Processed & indexed '{filename}' ({extraction.page_count} pages, {indexed_chunks} vectors)"
        if indexed_chunks > 0
        else f"Processed PDF '{filename}' ({extraction.page_count} pages, {len(chunks)} chunks)"
    )
    return record


def update_paper_citation_metadata(
    paper_id: str,
    pdf_title: str,
    pdf_author: str,
    pdf_year: str,
    doi: str,
    source_url: str,
) -> None:
    """Update verified citation metadata for an uploaded paper in session and SQLite."""
    project = get_active_project()
    for paper in project["papers"]:
        if paper["id"] == paper_id:
            paper["pdf_title"] = pdf_title.strip()
            paper["pdf_author"] = pdf_author.strip()
            paper["pdf_year"] = pdf_year.strip()
            paper["doi"] = doi.strip()
            paper["source_url"] = source_url.strip()
            break
    get_db().update_paper_citation_metadata(paper_id, pdf_title, pdf_author, pdf_year, doi, source_url)
    log_activity("Updated verified citation metadata for an uploaded paper")


def remove_uploaded_paper(paper_id: str) -> None:
    """Delete an uploaded PDF record, stored file, SQLite row, and ChromaDB vectors."""
    project_name = get_active_project_name()
    project = get_active_project()
    removed = [p for p in project["papers"] if p["id"] == paper_id]
    project["papers"] = [p for p in project["papers"] if p["id"] != paper_id]
    if removed:
        _safe_unlink_upload(removed[0].get("saved_path"))
        get_db().delete_paper(paper_id)
        try:
            get_vector_store().delete_paper(project_name, paper_id)
        except Exception:
            pass
        log_activity(f"Removed PDF '{removed[0]['filename']}' and its vectors")


def clear_uploaded_papers() -> None:
    """Remove all uploaded PDFs, stored files, SQLite rows, and ChromaDB vectors."""
    project_name = get_active_project_name()
    project = get_active_project()
    count = len(project["papers"])
    for paper in project["papers"]:
        _safe_unlink_upload(paper.get("saved_path"))
    project["papers"] = []
    get_db().clear_papers(project_name)
    try:
        get_vector_store().clear_project(project_name)
    except Exception:
        pass
    if count:
        log_activity(f"Cleared {count} uploaded PDF(s) and ChromaDB vectors")


def save_chat_message(msg: dict[str, Any]) -> None:
    """Append a chat message to session state and persist to SQLite."""
    project_name = get_active_project_name()
    project = get_active_project()
    project["chat_history"].append(msg)
    get_db().add_chat_message(project_name, msg)


def clear_chat_history() -> None:
    """Clear chat history for the active project in session state and SQLite."""
    project_name = get_active_project_name()
    project = get_active_project()
    project["chat_history"] = []
    get_db().clear_chat_history(project_name)
    log_activity("Cleared AI Chatbot session history")


def save_project_config(config_key: str, value: Any) -> None:
    """Store a configuration or agent output in session state and SQLite."""
    project_name = get_active_project_name()
    project = get_active_project()
    project["saved_configs"][config_key] = value
    get_db().set_config(project_name, config_key, value)


def record_workflow_run(task_type: str, query: str, wf_state: dict[str, Any]) -> None:
    """Persist a LangGraph workflow run to SQLite and refresh in-memory history."""
    project_name = get_active_project_name()
    project = get_active_project()
    db = get_db()
    db.save_workflow_run(project_name, task_type, query, wf_state)
    project["workflow_history"] = db.load_workflow_runs(project_name)


def clear_project_memory() -> None:
    """Clear chat history, workflow history, saved configs, and activities (keeps uploaded PDFs)."""
    project_name = get_active_project_name()
    project = get_active_project()
    db = get_db()
    db.clear_project_memory(project_name)
    project["chat_history"] = []
    project["saved_configs"] = {}
    project["workflow_history"] = []
    project["activity_log"] = db.load_activities(project_name)
