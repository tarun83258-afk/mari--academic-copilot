"""
Unit and integration tests for Phase 6: SQLite persistence, APA 7th Edition
citation generator, and LangGraph Research Comparison Matrix.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.comparison_agent import ComparisonAgent
from database.sqlite_db import SQLiteDatabase
from database.vector_store import ChromaVectorStore
from document_processing.chunker import chunk_pages
from document_processing.pdf_loader import extract_pages_from_pdf
from graph.workflow import run_research_workflow
from services.citation_service import (
    build_citation_from_discovered,
    build_citation_from_paper,
    export_apa_markdown,
    export_apa_text,
    format_apa_authors,
)


def _make_pdf_bytes(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_sqlite_persistence_across_restarts_and_memory_clear(tmp_path: Path) -> None:
    db_file = tmp_path / "copilot.db"
    db1 = SQLiteDatabase(db_path=db_file)
    projects = db1.list_projects()
    assert len(projects) == 1
    assert projects[0]["name"] == "Default Research Project"

    db1.create_project("SQLite Survey", "Testing persistence")
    paper_rec = {
        "id": "p100",
        "filename": "study.pdf",
        "size_bytes": 2048,
        "size_kb": 2.0,
        "uploaded_at": "2026-12-06 23:40:00",
        "saved_path": "data/uploads/study.pdf",
        "processed": True,
        "indexed_in_chroma": True,
        "indexed_chunks": 2,
        "status": "Indexed (1 pages, 2 vectors)",
        "page_count": 1,
        "total_words": 20,
        "total_chars": 120,
        "chunk_count": 2,
        "pdf_title": "Original Title",
        "pdf_author": "",
        "pdf_year": "",
        "doi": "",
        "source_url": "",
        "warnings": [],
        "pages": [{"page_number": 1, "text": "Hello", "char_count": 5, "word_count": 1}],
        "chunks": [],
    }
    db1.save_paper("SQLite Survey", paper_rec)
    db1.update_paper_citation_metadata(
        "p100", "Verified Paper Title", "Jane Doe; John Smith", "2025", "10.1000/xyz", ""
    )
    db1.add_chat_message(
        "SQLite Survey",
        {"role": "user", "content": "What dataset was used?", "timestamp": "23:41:00"},
    )
    db1.set_config("SQLite Survey", "discovery_topic", "multi-agent RAG")
    db1.save_workflow_run(
        "SQLite Survey",
        "comparison",
        "study.pdf",
        {"status": "completed", "route_plan": ["rag_agent", "comparison_agent"]},
    )

    # Simulate app restart with a fresh SQLiteDatabase instance
    db2 = SQLiteDatabase(db_path=db_file)
    loaded_papers = db2.load_papers("SQLite Survey")
    assert len(loaded_papers) == 1
    assert loaded_papers[0]["pdf_title"] == "Verified Paper Title"
    assert loaded_papers[0]["pdf_year"] == "2025"

    loaded_chat = db2.load_chat_history("SQLite Survey")
    assert len(loaded_chat) == 1
    assert loaded_chat[0]["content"] == "What dataset was used?"
    assert db2.load_configs("SQLite Survey")["discovery_topic"] == "multi-agent RAG"
    assert len(db2.load_workflow_runs("SQLite Survey")) == 1

    # Clearing project memory removes chat/workflows/configs while preserving uploaded papers
    db2.clear_project_memory("SQLite Survey")
    assert db2.load_chat_history("SQLite Survey") == []
    assert db2.load_configs("SQLite Survey") == {}
    assert db2.load_workflow_runs("SQLite Survey") == []
    assert len(db2.load_papers("SQLite Survey")) == 1


def test_apa_citation_formatting_and_no_fabrication() -> None:
    assert format_apa_authors(["Alice Brown"]) == "Brown, A."
    assert format_apa_authors(["Alice Brown", "Bob Green"]) == "Brown, A., & Green, B."
    assert (
        format_apa_authors(["Alice Brown", "Bob Green", "Carol White"])
        == "Brown, A., Green, B., & White, C."
    )

    incomplete_pdf = {"filename": "raw_upload.pdf", "pdf_title": "", "pdf_author": ""}
    entry_incomplete = build_citation_from_paper(incomplete_pdf)
    assert "(n.d.)." in entry_incomplete.apa_citation
    assert entry_incomplete.metadata_complete is False
    assert "authors" in entry_incomplete.missing_fields
    assert "year" in entry_incomplete.missing_fields

    discovered = {
        "title": "Retrieval-Augmented Generation for Science",
        "authors": ["Jane Doe", "Alan Turing"],
        "year": 2024,
        "doi": "10.1234/rag.2024",
        "url": "https://example.org",
        "source": "OpenAlex",
    }
    entry_complete = build_citation_from_discovered(discovered)
    assert entry_complete.metadata_complete is True
    assert "Doe, J., & Turing, A. (2024). Retrieval-Augmented Generation for Science. https://doi.org/10.1234/rag.2024" == entry_complete.apa_citation

    txt_out = export_apa_text([entry_complete, entry_incomplete])
    md_out = export_apa_markdown([entry_complete])
    assert "References (APA 7th Edition)" in txt_out
    assert "https://doi.org/10.1234/rag.2024" in md_out


def test_comparison_agent_and_langgraph_comparison_route(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")

    for pid, fname, text in [
        ("p1", "alpha.pdf", "Alpha uses graph neural networks on PubMed with 89% accuracy."),
        ("p2", "beta.pdf", "Beta uses dense passage retrieval on SciFact; small sample size."),
    ]:
        ext = extract_pages_from_pdf(_make_pdf_bytes([text]), filename=fname)
        chunks = chunk_pages(ext.pages, filename=fname, paper_id=pid, chunk_size=400, chunk_overlap=40)
        store.add_chunks("Compare Project", chunks)

    # Guard against comparing fewer than 2 papers
    agent_single = ComparisonAgent(vector_store=store)
    res_single = agent_single.compare_papers("Compare Project", filenames=["alpha.pdf"])
    assert "At least 2 indexed papers" in res_single.error

    class _FakeModels:
        def generate_content(self, model: str, contents: str, config=None):
            if "Dimensions:" in contents:
                return SimpleNamespace(
                    text=(
                        '{"rows": ['
                        '{"Paper": "alpha.pdf", "Methodology": "Graph neural networks [Page 1]", "Datasets": "PubMed [Page 1]"}, '
                        '{"Paper": "beta.pdf", "Methodology": "Dense passage retrieval [Page 1]", "Datasets": "SciFact [Page 1]"}'
                        '], "summary": "Alpha evaluates GNNs on PubMed while Beta tests dense retrieval on SciFact."}'
                    )
                )
            return SimpleNamespace(text="Alpha uses GNNs [alpha.pdf, Page 1]; Beta uses dense retrieval [beta.pdf, Page 1].")

    fake_client = SimpleNamespace(models=_FakeModels())
    state = run_research_workflow(
        project_name="Compare Project",
        task_type="comparison",
        selected_papers=["alpha.pdf", "beta.pdf"],
        options={"comparison_dimensions": ["Methodology", "Datasets", "Limitations"]},
        vector_store=store,
        llm_client=fake_client,
    )

    assert state["status"] == "completed"
    assert state["route_plan"] == ["rag_agent", "comparison_agent"]
    rows = state["comparison_output"]["rows"]
    assert len(rows) == 2
    assert rows[0]["Paper"] == "alpha.pdf"
    assert rows[0]["Methodology"] == "Graph neural networks [Page 1]"
    assert rows[0]["Limitations"] == "Not reported in extracted text"
