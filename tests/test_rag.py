"""
Unit and integration tests for Phase 4: embeddings, ChromaDB vector store,
semantic retrieval, multi-paper filtering, and RAG Document Analysis Agent.
"""

from pathlib import Path
import sys
from types import SimpleNamespace

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.rag_agent import RAGDocumentAnalysisAgent
from database.vector_store import ChromaVectorStore
from document_processing.chunker import chunk_pages
from document_processing.embeddings import embed_texts
from document_processing.pdf_loader import extract_pages_from_pdf


def _make_pdf_bytes(pages: list[str]) -> bytes:
    """Create a real in-memory PDF document using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def _index_sample_papers(store: ChromaVectorStore, project_name: str) -> None:
    """Extract, chunk, and index two distinct sample PDFs into ChromaDB."""
    pdf_one = _make_pdf_bytes(
        [
            "Introduction: Transformer architectures revolutionized natural language processing.",
            "Experimental Results: Our RAG model achieved 94.2% precision on the SciQ benchmark.",
        ]
    )
    pdf_two = _make_pdf_bytes(
        [
            "Dataset Overview: The PubMedQA corpus contains 1,000 expert-annotated biomedical questions.",
        ]
    )

    ext1 = extract_pages_from_pdf(pdf_one, filename="rag_study.pdf")
    chunks1 = chunk_pages(ext1.pages, filename="rag_study.pdf", paper_id="p1", chunk_size=500, chunk_overlap=50)
    ext2 = extract_pages_from_pdf(pdf_two, filename="pubmed_study.pdf")
    chunks2 = chunk_pages(ext2.pages, filename="pubmed_study.pdf", paper_id="p2", chunk_size=500, chunk_overlap=50)

    store.add_chunks(project_name, chunks1 + chunks2)


class _FakeModels:
    def __init__(self, reply_text: str = "", raise_exc: Exception | None = None) -> None:
        self.reply_text = reply_text
        self.raise_exc = raise_exc
        self.last_contents = ""

    def generate_content(self, model: str, contents: str, config=None):
        self.last_contents = contents
        if self.raise_exc is not None:
            raise self.raise_exc
        return SimpleNamespace(text=self.reply_text)


class _FakeGeminiClient:
    def __init__(self, reply_text: str = "", raise_exc: Exception | None = None) -> None:
        self.models = _FakeModels(reply_text=reply_text, raise_exc=raise_exc)


def test_embed_texts_returns_consistent_384_dim_vectors() -> None:
    vectors = embed_texts(["Retrieval augmented generation", "ChromaDB vector search"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 384
    assert len(vectors[1]) == 384


def test_vector_store_multi_paper_indexing_filtering_and_deletion(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _index_sample_papers(store, "Project Alpha")

    assert store.count_chunks("Project Alpha") == 3
    assert store.count_chunks("Project Alpha", paper_id="p1") == 2
    assert store.count_chunks("Project Alpha", paper_id="p2") == 1

    # Query across all papers
    results = store.query("Project Alpha", "What precision did the RAG model achieve on SciQ?", top_k=2)
    assert len(results) >= 1
    assert results[0].filename == "rag_study.pdf"
    assert results[0].page_number == 2

    # Filter strictly to the second paper
    filtered = store.query(
        "Project Alpha",
        "How many biomedical questions are in PubMedQA?",
        top_k=3,
        filenames=["pubmed_study.pdf"],
    )
    assert len(filtered) == 1
    assert filtered[0].filename == "pubmed_study.pdf"
    assert filtered[0].page_number == 1

    # Verify persistence on disk with a new client instance
    reloaded_store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    assert reloaded_store.count_chunks("Project Alpha") == 3

    # Delete a single paper and then clear the project
    reloaded_store.delete_paper("Project Alpha", "p1")
    assert reloaded_store.count_chunks("Project Alpha") == 1
    reloaded_store.clear_project("Project Alpha")
    assert reloaded_store.count_chunks("Project Alpha") == 0


def test_rag_agent_handles_empty_question_and_empty_index(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    agent = RAGDocumentAnalysisAgent(vector_store=store, client=_FakeGeminiClient("unused"))

    empty_q = agent.answer_question("Empty Project", "   ")
    assert empty_q.error == "Empty question."

    no_docs = agent.answer_question("Empty Project", "What is the accuracy?")
    assert no_docs.found_in_documents is False
    assert "No indexed document chunks" in no_docs.answer


def test_rag_agent_grounded_answer_with_citations_and_history(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _index_sample_papers(store, "Grounded Project")

    fake_client = _FakeGeminiClient(
        "The RAG model achieved 94.2% precision on SciQ [rag_study.pdf, Page 2]."
    )
    agent = RAGDocumentAnalysisAgent(vector_store=store, client=fake_client)

    result = agent.answer_question(
        project_name="Grounded Project",
        question="What precision did the model achieve?",
        top_k=2,
        chat_history=[{"role": "user", "content": "Tell me about the RAG study."}],
    )

    assert result.error == ""
    assert result.found_in_documents is True
    assert "94.2%" in result.answer
    assert len(result.citations) == 2
    assert any(c.filename == "rag_study.pdf" and c.page_number == 2 for c in result.citations)
    assert "Tell me about the RAG study." in fake_client.models.last_contents
    assert "Document: rag_study.pdf | Page: 2" in fake_client.models.last_contents


def test_rag_agent_marks_missing_answer_and_handles_api_errors(tmp_path: Path) -> None:
    store = ChromaVectorStore(persist_dir=tmp_path / "chroma")
    _index_sample_papers(store, "Error Test Project")

    missing_client = _FakeGeminiClient(
        "I could not find the answer in the uploaded research papers."
    )
    agent_missing = RAGDocumentAnalysisAgent(vector_store=store, client=missing_client)
    res_missing = agent_missing.answer_question("Error Test Project", "What is the stock price?")
    assert res_missing.found_in_documents is False
    assert len(res_missing.citations) > 0

    rate_limit_client = _FakeGeminiClient(raise_exc=RuntimeError("429 RESOURCE_EXHAUSTED quota"))
    agent_err = RAGDocumentAnalysisAgent(vector_store=store, client=rate_limit_client)
    res_err = agent_err.answer_question("Error Test Project", "Summarize the benchmark results.")
    assert res_err.found_in_documents is False
    assert "rate limit" in res_err.error.lower()
    assert len(res_err.citations) > 0
