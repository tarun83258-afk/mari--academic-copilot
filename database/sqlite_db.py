"""
SQLite persistence layer for projects, uploaded paper metadata, chat history,
workflow history, and saved project configurations.
"""

from datetime import datetime
import json
from pathlib import Path
import sqlite3
from typing import Any

from config.settings import SQLITE_DB_PATH


def _now_iso() -> str:
    """Return a readable local timestamp string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class SQLiteDatabase:
    """Manages SQLite storage for Multi-Agent Research Intelligence & Academic Copilot."""

    def __init__(self, db_path: Path = SQLITE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with foreign-key enforcement enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        """Create required tables if they do not yet exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    name TEXT PRIMARY KEY,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS papers (
                    id TEXT PRIMARY KEY,
                    project_name TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    size_kb REAL NOT NULL,
                    uploaded_at TEXT NOT NULL,
                    saved_path TEXT NOT NULL DEFAULT '',
                    processed INTEGER NOT NULL DEFAULT 0,
                    indexed_in_chroma INTEGER NOT NULL DEFAULT 0,
                    indexed_chunks INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT '',
                    page_count INTEGER NOT NULL DEFAULT 0,
                    total_words INTEGER NOT NULL DEFAULT 0,
                    total_chars INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    pdf_title TEXT NOT NULL DEFAULT '',
                    pdf_author TEXT NOT NULL DEFAULT '',
                    pdf_year TEXT NOT NULL DEFAULT '',
                    doi TEXT NOT NULL DEFAULT '',
                    source_url TEXT NOT NULL DEFAULT '',
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    pages_json TEXT NOT NULL DEFAULT '[]',
                    chunks_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (project_name) REFERENCES projects(name) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    fact_check TEXT NOT NULL DEFAULT '',
                    execution_log_json TEXT NOT NULL DEFAULT '[]',
                    model_used TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (project_name) REFERENCES projects(name) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS workflow_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_name TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    query TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    route_plan_json TEXT NOT NULL DEFAULT '[]',
                    state_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (project_name) REFERENCES projects(name) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS activity_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_name TEXT NOT NULL,
                    entry TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (project_name) REFERENCES projects(name) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS project_configs (
                    project_name TEXT NOT NULL,
                    config_key TEXT NOT NULL,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (project_name, config_key),
                    FOREIGN KEY (project_name) REFERENCES projects(name) ON DELETE CASCADE
                );
                """
            )

    def ensure_default_project(self) -> None:
        """Create the starter project if no projects exist yet."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM projects").fetchone()
            if row and row["cnt"] == 0:
                now = _now_iso()
                conn.execute(
                    "INSERT INTO projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (
                        "Default Research Project",
                        "Starter workspace for your academic papers and analyses.",
                        now,
                        now,
                    ),
                )
                conn.execute(
                    "INSERT INTO activity_logs (project_name, entry, created_at) VALUES (?, ?, ?)",
                    ("Default Research Project", f"{now} — Project initialized", now),
                )

    def list_projects(self) -> list[dict[str, Any]]:
        """Return all persisted projects ordered by creation timestamp."""
        self.ensure_default_project()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT name, description, created_at, updated_at FROM projects ORDER BY created_at ASC, name ASC"
            ).fetchall()
            return [dict(row) for row in rows]

    def create_project(self, name: str, description: str = "") -> dict[str, Any]:
        """Insert a new project and initial activity log."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO projects (name, description, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (name, description.strip(), now, now),
            )
            conn.execute(
                "INSERT INTO activity_logs (project_name, entry, created_at) VALUES (?, ?, ?)",
                (name, f"{now} — Project initialized", now),
            )
        return {
            "name": name,
            "description": description.strip(),
            "created_at": now,
            "updated_at": now,
        }

    def save_paper(self, project_name: str, record: dict[str, Any]) -> None:
        """Persist or update an uploaded/processed paper record."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (
                    id, project_name, filename, size_bytes, size_kb, uploaded_at, saved_path,
                    processed, indexed_in_chroma, indexed_chunks, status,
                    page_count, total_words, total_chars, chunk_count,
                    pdf_title, pdf_author, pdf_year, doi, source_url,
                    warnings_json, pages_json, chunks_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    indexed_in_chroma = excluded.indexed_in_chroma,
                    indexed_chunks = excluded.indexed_chunks,
                    status = excluded.status,
                    pdf_title = excluded.pdf_title,
                    pdf_author = excluded.pdf_author,
                    pdf_year = excluded.pdf_year,
                    doi = excluded.doi,
                    source_url = excluded.source_url
                """,
                (
                    record["id"],
                    project_name,
                    record["filename"],
                    int(record["size_bytes"]),
                    float(record["size_kb"]),
                    record["uploaded_at"],
                    record.get("saved_path", ""),
                    1 if record.get("processed") else 0,
                    1 if record.get("indexed_in_chroma") else 0,
                    int(record.get("indexed_chunks", 0)),
                    record.get("status", ""),
                    int(record.get("page_count", 0)),
                    int(record.get("total_words", 0)),
                    int(record.get("total_chars", 0)),
                    int(record.get("chunk_count", 0)),
                    record.get("pdf_title", ""),
                    record.get("pdf_author", ""),
                    record.get("pdf_year", ""),
                    record.get("doi", ""),
                    record.get("source_url", ""),
                    json.dumps(record.get("warnings", [])),
                    json.dumps(record.get("pages", [])),
                    json.dumps(record.get("chunks", [])),
                ),
            )

    def update_paper_citation_metadata(
        self,
        paper_id: str,
        pdf_title: str,
        pdf_author: str,
        pdf_year: str,
        doi: str,
        source_url: str,
    ) -> None:
        """Update user-verified citation metadata for a paper without altering extracted text."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE papers
                SET pdf_title = ?, pdf_author = ?, pdf_year = ?, doi = ?, source_url = ?
                WHERE id = ?
                """,
                (
                    pdf_title.strip(),
                    pdf_author.strip(),
                    pdf_year.strip(),
                    doi.strip(),
                    source_url.strip(),
                    paper_id,
                ),
            )

    def load_papers(self, project_name: str) -> list[dict[str, Any]]:
        """Load all paper records for a project."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM papers WHERE project_name = ? ORDER BY uploaded_at ASC",
                (project_name,),
            ).fetchall()
            papers: list[dict[str, Any]] = []
            for row in rows:
                papers.append(
                    {
                        "id": row["id"],
                        "filename": row["filename"],
                        "size_bytes": row["size_bytes"],
                        "size_kb": row["size_kb"],
                        "uploaded_at": row["uploaded_at"],
                        "saved_path": row["saved_path"],
                        "processed": bool(row["processed"]),
                        "indexed_in_chroma": bool(row["indexed_in_chroma"]),
                        "indexed_chunks": row["indexed_chunks"],
                        "status": row["status"],
                        "page_count": row["page_count"],
                        "total_words": row["total_words"],
                        "total_chars": row["total_chars"],
                        "chunk_count": row["chunk_count"],
                        "pdf_title": row["pdf_title"],
                        "pdf_author": row["pdf_author"],
                        "pdf_year": row["pdf_year"],
                        "doi": row["doi"],
                        "source_url": row["source_url"],
                        "warnings": json.loads(row["warnings_json"] or "[]"),
                        "pages": json.loads(row["pages_json"] or "[]"),
                        "chunks": json.loads(row["chunks_json"] or "[]"),
                    }
                )
            return papers

    def delete_paper(self, paper_id: str) -> None:
        """Delete a single paper record by ID."""
        with self._connect() as conn:
            conn.execute("DELETE FROM papers WHERE id = ?", (paper_id,))

    def clear_papers(self, project_name: str) -> None:
        """Delete all paper records for a project."""
        with self._connect() as conn:
            conn.execute("DELETE FROM papers WHERE project_name = ?", (project_name,))

    def add_chat_message(self, project_name: str, msg: dict[str, Any]) -> None:
        """Persist a chat message (user or assistant) to SQLite."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    project_name, role, content, citations_json, fact_check,
                    execution_log_json, model_used, error, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_name,
                    msg["role"],
                    msg["content"],
                    json.dumps(msg.get("citations") or []),
                    msg.get("fact_check", ""),
                    json.dumps(msg.get("execution_log") or []),
                    msg.get("model_used", ""),
                    msg.get("error", ""),
                    msg.get("timestamp", _now_iso()),
                ),
            )

    def load_chat_history(self, project_name: str) -> list[dict[str, Any]]:
        """Load persisted chat history for a project in chronological order."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_messages WHERE project_name = ? ORDER BY id ASC",
                (project_name,),
            ).fetchall()
            messages: list[dict[str, Any]] = []
            for row in rows:
                messages.append(
                    {
                        "role": row["role"],
                        "content": row["content"],
                        "citations": json.loads(row["citations_json"] or "[]"),
                        "fact_check": row["fact_check"],
                        "execution_log": json.loads(row["execution_log_json"] or "[]"),
                        "model_used": row["model_used"],
                        "error": row["error"],
                        "timestamp": row["timestamp"],
                    }
                )
            return messages

    def clear_chat_history(self, project_name: str) -> None:
        """Delete all chat messages for a project."""
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE project_name = ?", (project_name,))

    def append_activity(self, project_name: str, entry: str) -> None:
        """Persist an activity feed entry for a project."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_logs (project_name, entry, created_at) VALUES (?, ?, ?)",
                (project_name, entry, _now_iso()),
            )

    def load_activities(self, project_name: str, limit: int = 25) -> list[str]:
        """Return newest activity entries first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT entry FROM activity_logs WHERE project_name = ? ORDER BY id DESC LIMIT ?",
                (project_name, limit),
            ).fetchall()
            return [row["entry"] for row in rows]

    def set_config(self, project_name: str, config_key: str, value: Any) -> None:
        """Persist a JSON-serializable config or agent output under a project."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO project_configs (project_name, config_key, value_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(project_name, config_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (project_name, config_key, json.dumps(value), now),
            )

    def load_configs(self, project_name: str) -> dict[str, Any]:
        """Load all saved configuration and result entries for a project."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT config_key, value_json FROM project_configs WHERE project_name = ?",
                (project_name,),
            ).fetchall()
            return {row["config_key"]: json.loads(row["value_json"]) for row in rows}

    def save_workflow_run(
        self,
        project_name: str,
        task_type: str,
        query: str,
        wf_state: dict[str, Any],
    ) -> None:
        """Record a LangGraph workflow execution run in SQLite."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workflow_runs (
                    project_name, task_type, query, status, route_plan_json, state_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_name,
                    task_type,
                    query,
                    wf_state.get("status", "unknown"),
                    json.dumps(wf_state.get("route_plan") or []),
                    json.dumps(wf_state),
                    now,
                ),
            )

    def load_workflow_runs(self, project_name: str, limit: int = 10) -> list[dict[str, Any]]:
        """Load recent LangGraph workflow runs for a project."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, task_type, query, status, route_plan_json, state_json, created_at
                FROM workflow_runs
                WHERE project_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (project_name, limit),
            ).fetchall()
            return [
                {
                    "id": row["id"],
                    "task_type": row["task_type"],
                    "query": row["query"],
                    "status": row["status"],
                    "route_plan": json.loads(row["route_plan_json"] or "[]"),
                    "state": json.loads(row["state_json"] or "{}"),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def clear_project_memory(self, project_name: str) -> None:
        """Clear chat history, workflow history, saved configs, and activities (keeps uploaded PDFs)."""
        now = _now_iso()
        with self._connect() as conn:
            conn.execute("DELETE FROM chat_messages WHERE project_name = ?", (project_name,))
            conn.execute("DELETE FROM workflow_runs WHERE project_name = ?", (project_name,))
            conn.execute("DELETE FROM project_configs WHERE project_name = ?", (project_name,))
            conn.execute("DELETE FROM activity_logs WHERE project_name = ?", (project_name,))
            conn.execute(
                "INSERT INTO activity_logs (project_name, entry, created_at) VALUES (?, ?, ?)",
                (project_name, f"{now} — Cleared project history & memory", now),
            )
