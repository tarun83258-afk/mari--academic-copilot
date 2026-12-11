"""
Unit tests for Phase 3 PDF validation, cleaning, page-wise extraction, and chunking.
"""

from pathlib import Path
import sys

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from document_processing.chunker import chunk_pages
from document_processing.pdf_loader import (
    extract_pages_from_pdf,
    save_pdf_to_project_dir,
    validate_pdf_bytes,
)
from document_processing.text_cleaner import clean_extracted_text


def _build_pdf_bytes(page_texts: list[str], password: str | None = None) -> bytes:
    """Create a real in-memory PDF with PyMuPDF for testing."""
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 520, 720), text)

    if password:
        raw = doc.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def test_clean_extracted_text_joins_hyphenated_words_and_normalizes_whitespace() -> None:
    raw = "Multi-agent architec-\nture   for\x00 academic\r\n\r\n\r\nresearch."
    cleaned = clean_extracted_text(raw)
    assert cleaned == "Multi-agent architecture for academic\n\nresearch."


def test_validate_pdf_bytes_accepts_valid_pdf() -> None:
    pdf_bytes = _build_pdf_bytes(["Hello research world"])
    valid, msg = validate_pdf_bytes("paper.pdf", pdf_bytes)
    assert valid is True
    assert msg == ""


def test_validate_pdf_bytes_rejects_bad_extension_empty_oversize_and_corrupt() -> None:
    assert validate_pdf_bytes("notes.txt", b"%PDF-1.4")[0] is False
    assert validate_pdf_bytes("empty.pdf", b"")[0] is False
    assert validate_pdf_bytes("corrupt.pdf", b"%PDF-not-actually-valid")[0] is False

    pdf_bytes = _build_pdf_bytes(["Small text"])
    valid, msg = validate_pdf_bytes("big.pdf", pdf_bytes, max_size_bytes=10)
    assert valid is False
    assert "size limit" in msg


def test_validate_pdf_bytes_rejects_encrypted_pdf() -> None:
    encrypted_pdf = _build_pdf_bytes(["Secret page"], password="secret123")
    valid, msg = validate_pdf_bytes("locked.pdf", encrypted_pdf)
    assert valid is False
    assert "password-protected" in msg


def test_extract_pages_from_pdf_preserves_page_numbers_and_counts() -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one introduces transformer architec-\nture.",
            "Page two evaluates accuracy on benchmark datasets.",
        ]
    )
    result = extract_pages_from_pdf(pdf_bytes, filename="survey.pdf")

    assert result.page_count == 2
    assert result.is_likely_scanned is False
    assert result.pages[0].page_number == 1
    assert "architecture" in result.pages[0].text
    assert result.pages[1].page_number == 2
    assert "benchmark datasets" in result.pages[1].text
    assert result.total_words > 0
    assert result.total_chars > 0


def test_extract_pages_flags_blank_scanned_pdf_without_inventing_text() -> None:
    blank_pdf = _build_pdf_bytes([""])
    result = extract_pages_from_pdf(blank_pdf, filename="scanned.pdf")

    assert result.page_count == 1
    assert result.total_chars == 0
    assert result.is_likely_scanned is True
    assert len(result.warnings) == 1
    assert "scanned" in result.warnings[0].lower()


def test_chunk_pages_creates_overlapping_chunks_with_metadata() -> None:
    long_page = "Sentence about multi-agent retrieval systems. " * 40
    pdf_bytes = _build_pdf_bytes([long_page, "Second page short conclusion."])
    result = extract_pages_from_pdf(pdf_bytes, filename="rag_paper.pdf")

    chunks = chunk_pages(
        result.pages,
        filename="rag_paper.pdf",
        paper_id="abc123",
        chunk_size=300,
        chunk_overlap=50,
    )

    assert len(chunks) >= 3
    assert chunks[0].paper_id == "abc123"
    assert chunks[0].filename == "rag_paper.pdf"
    assert chunks[0].page_number == 1
    assert chunks[-1].page_number == 2
    assert all(c.char_count <= 300 for c in chunks)


def test_chunk_pages_validates_overlap_configuration() -> None:
    with pytest.raises(ValueError):
        chunk_pages([], filename="a.pdf", paper_id="1", chunk_size=200, chunk_overlap=200)


def test_save_pdf_to_project_dir_sanitizes_traversal_paths(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_bytes(["Safe storage test"])
    saved = save_pdf_to_project_dir(
        project_name="../../My Project!",
        filename="../../evil_name.pdf",
        data=pdf_bytes,
        base_data_dir=tmp_path,
    )
    assert saved.exists()
    assert saved.parent.parent == tmp_path / "uploads"
    assert saved.name == "evil_name.pdf"
