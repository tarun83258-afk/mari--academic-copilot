"""
Unit and integration tests for Phase 5: LangGraph shared state, conditional
routing, 6-agent collaboration, execution logs, and error handling.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.research_agent import DiscoveredPaper
from database.vector_store import ChromaVectorStore
from document_processing.chunker import chunk_pages
from document_processing.pdf_loader import extract_pages_from_pdf
from graph.workflow import run_research_workflow


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Build an in-memory PDF for workflow tests."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _seed_project(store: ChromaVectorStore, project_name: str) -> None:
    """Index two academic PDFs into ChromaDB for multi-agent tests."""
    p1 = _make_pdf_bytes(
        [
            "Introduction: Multi-agent frameworks coordinate specialized LLM roles for literature synthesis.",
            "Results: Our prototype achieved 92.5% accuracy on the AcademicQA dataset.",
        ]
    )
    p2 = _make_pdf_bytes(
        [
            "Methodology: ChromaDB cosine retrieval grounds claims in exact PDF page numbers.",
        ]
    )
    for pid, fname, raw in [("p1", "paper_a.pdf", p1), ("p2", "paper_b.pdf", p2)]:
        ext = extract_pages_from_pdf(raw, filename=fname)
        chunks = chunk_pages(ext.pages, filename=fname, paper_id=pid, chunk_size=500, chunk_overlap=50)
        store.add_chunks(project_name, chunks)


class _RecordingModels:
    def __init__(self, raise_exc: Exception | None = None) -> None:
        self.calls: list[str] = []
        self.raise_exc = raise_exc

    def generate_content(self, model: str, contents: str, config=None):
        self.calls.append(contents)
        if self.raise_exc is not None:
            raise self.raise_exc
        if "Presentation Title:" in contents:
            return SimpleNamespace(text="Slide 1: Title\n- Multi-Agent Copilot [paper_a.pdf, Page 1]")
        if "Papers to compare" in contents:
            return SimpleNamespace(
                text='{"rows": [{"Paper": "paper_a.pdf", "Methodology": "Multi-agent LLM [Page 1]", "Key Findings": "92.5% [Page 2]"}, {"Paper": "paper_b.pdf", "Methodology": "ChromaDB cosine [Page 1]", "Key Findings": "Grounded citations [Page 1]"}], "summary": "Both papers combine retrieval and agents [paper_a.pdf, Page 1; paper_b.pdf, Page 1]."}'
            )
        if "Difficulty Level:" in contents:
            return SimpleNamespace(text="Q1 (Basic): What accuracy was achieved? 92.5% [paper_a.pdf, Page 2].")
        if "Verify each of the following" in contents or "Extract the key empirical" in contents:
            return SimpleNamespace(text="Claim: 92.5% accuracy — Status: Supported [paper_a.pdf, Page 2].")
        if "Required structured sections:" in contents:
            return SimpleNamespace(text="Theme 1: Grounded RAG synthesis [paper_a.pdf, Page 1; paper_b.pdf, Page 1].")
        return SimpleNamespace(text="The prototype achieved 92.5% accuracy on AcademicQA [paper_a.pdf, Page 2].")


class _RecordingGeminiClient:
    def __init__(self, raise_exc: Exception | None = None) -> None:
        self.models = _RecordingModels(raise_exc=raise_exc)


def _fake_search_fn(query: str, max_results: int, source: str) -> list[DiscoveredPaper]:
    return [
        DiscoveredPaper(
            title="Verified Multi-Agent Academic Survey",
            authors=["A. Researcher", "B. Mentor"],
            year=2025,
            abstract="Survey on coordinated academic agents.",
            doi="https://doi.org/10.1000/test-doi",
            url="https://doi.org/10.1000/test-doi",
            source="OpenAlex",
        )
    ]


def test_conditional_routing_stops_cleanly_without_indexed_pdfs(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    client = _RecordingGeminiClient()

    state = run_research_workflow(
        project_name="Empty Project",
        task_type="literature_review",
        vector_store=store,
        llm_client=client,
    )

    assert state["status"] == "failed"
    assert state["route_plan"] == []
    assert len(state["errors"]) == 1
    assert state["execution_log"][0]["node"] == "supervisor"
    assert state["execution_log"][0]["status"] == "error"
    assert len(client.models.calls) == 0


def test_conditional_routing_runs_discovery_only_when_no_pdfs_in_full_pipeline(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    client = _RecordingGeminiClient()

    state = run_research_workflow(
        project_name="Discovery Only",
        task_type="full_research_pipeline",
        query="multi-agent RAG",
        vector_store=store,
        llm_client=client,
        search_fn=_fake_search_fn,
    )

    assert state["route_plan"] == ["research_agent"]
    assert state["status"] == "completed_with_warnings"
    assert len(state["discovery_output"]["papers"]) == 1
    assert state["discovery_output"]["papers"][0]["title"] == "Verified Multi-Agent Academic Survey"


def test_full_six_agent_pipeline_shares_state_and_logs_execution(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _seed_project(store, "Full Pipeline Project")
    client = _RecordingGeminiClient()

    state = run_research_workflow(
        project_name="Full Pipeline Project",
        task_type="full_research_pipeline",
        query="multi-agent literature synthesis accuracy",
        options={"slide_count": 6, "viva_difficulty": "Basic", "viva_num_questions": 4},
        vector_store=store,
        llm_client=client,
        search_fn=_fake_search_fn,
    )

    assert state["status"] == "completed"
    assert state["route_plan"] == [
        "research_agent",
        "rag_agent",
        "literature_agent",
        "comparison_agent",
        "fact_checker_agent",
        "presentation_agent",
        "viva_agent",
    ]

    logged_nodes = [entry["node"] for entry in state["execution_log"]]
    assert logged_nodes == [
        "supervisor",
        "research_agent",
        "rag_agent",
        "literature_agent",
        "comparison_agent",
        "fact_checker_agent",
        "presentation_agent",
        "viva_agent",
    ]
    assert all(entry["status"] == "completed" for entry in state["execution_log"])
    assert len(state["comparison_output"]["rows"]) == 2

    # Verify downstream agents received prior agent outputs in shared state
    assert len(state["retrieved_chunks"]) > 0
    assert "92.5%" in state["rag_output"]["answer"]
    assert "Grounded RAG synthesis" in state["literature_output"]["review_markdown"]
    assert "Supported" in state["fact_check_output"]["report_markdown"]
    assert "Slide 1" in state["presentation_output"]["outline_markdown"]
    assert "Q1 (Basic)" in state["viva_output"]["content_markdown"]

    # Confirm Literature Agent & Fact-Checker received shared findings from earlier agents
    assert any("<prior_agent_findings>" in call for call in client.models.calls)
    assert any("<multi_agent_findings>" in call for call in client.models.calls)


def test_conditional_options_modify_agent_route(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _seed_project(store, "Conditional Project")
    client = _RecordingGeminiClient()

    rag_verified = run_research_workflow(
        project_name="Conditional Project",
        task_type="rag_qa",
        query="What accuracy did the prototype achieve?",
        options={"verify_claims": True},
        vector_store=store,
        llm_client=client,
    )
    assert rag_verified["route_plan"] == ["rag_agent", "fact_checker_agent"]
    assert rag_verified["status"] == "completed"
    assert "Supported" in rag_verified["fact_check_output"]["report_markdown"]

    lit_no_fc = run_research_workflow(
        project_name="Conditional Project",
        task_type="literature_review",
        options={"skip_fact_check": True},
        vector_store=store,
        llm_client=client,
    )
    assert lit_no_fc["route_plan"] == ["rag_agent", "literature_agent"]
    assert lit_no_fc["fact_check_output"] == {}


def test_workflow_handles_agent_and_api_errors_gracefully(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _seed_project(store, "Faulty Project")
    failing_client = _RecordingGeminiClient(raise_exc=RuntimeError("429 quota exceeded"))

    def failing_search(q: str, n: int, s: str):
        raise ConnectionError("network offline")

    state = run_research_workflow(
        project_name="Faulty Project",
        task_type="full_research_pipeline",
        query="test fault tolerance",
        vector_store=store,
        llm_client=failing_client,
        search_fn=failing_search,
    )

    assert state["status"] == "failed"
    assert len(state["errors"]) >= 4
    assert len(state["execution_log"]) == 8
    assert any(entry["status"] == "warning" for entry in state["execution_log"])
