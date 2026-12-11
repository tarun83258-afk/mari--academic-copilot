"""
PDF validation, safe project storage, and page-wise text extraction using PyMuPDF.
"""

from pathlib import Path
import re

import pymupdf
from pydantic import BaseModel, Field

from config.settings import DATA_DIR, MAX_PDF_SIZE_BYTES, MAX_PDF_SIZE_MB
from document_processing.text_cleaner import clean_extracted_text


class ExtractedPage(BaseModel):
    """Cleaned text and statistics for a single PDF page (1-indexed)."""

    page_number: int
    text: str
    char_count: int
    word_count: int


class PDFExtractionResult(BaseModel):
    """Structured result of validating and extracting text from a PDF file."""

    filename: str
    page_count: int = 0
    pages: list[ExtractedPage] = Field(default_factory=list)
    total_chars: int = 0
    total_words: int = 0
    empty_pages: list[int] = Field(default_factory=list)
    is_likely_scanned: bool = False
    pdf_title: str = ""
    pdf_author: str = ""
    warnings: list[str] = Field(default_factory=list)


def sanitize_name(raw_name: str, fallback: str = "item") -> str:
    """Convert an arbitrary project or file name into a safe filesystem component."""
    base = Path(raw_name).name.strip()
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return safe or fallback


def validate_pdf_bytes(
    filename: str,
    data: bytes,
    max_size_bytes: int = MAX_PDF_SIZE_BYTES,
) -> tuple[bool, str]:
    """Validate PDF filename, size limit, %PDF header, and PyMuPDF readability."""
    clean_name = Path(filename).name.strip()
    if not clean_name or not clean_name.lower().endswith(".pdf"):
        return False, f"'{clean_name or filename}' is not a .pdf file."
    if not data:
        return False, f"'{clean_name}' is empty (0 bytes)."
    if len(data) > max_size_bytes:
        return False, f"'{clean_name}' exceeds the {MAX_PDF_SIZE_MB} MB file size limit."
    if not data.lstrip()[:5].startswith(b"%PDF-"):
        return False, f"'{clean_name}' does not have a valid %PDF header."

    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                return False, f"'{clean_name}' is password-protected and cannot be read."
            if doc.page_count < 1:
                return False, f"'{clean_name}' contains 0 pages."
    except Exception as exc:
        return False, f"'{clean_name}' could not be opened as a valid PDF ({exc})."

    return True, ""


def save_pdf_to_project_dir(
    project_name: str,
    filename: str,
    data: bytes,
    base_data_dir: Path = DATA_DIR,
) -> Path:
    """Persist validated PDF bytes safely under data/uploads/<project_slug>/."""
    project_slug = sanitize_name(project_name, fallback="default_project")
    safe_filename = sanitize_name(filename, fallback="document.pdf")
    if not safe_filename.lower().endswith(".pdf"):
        safe_filename = f"{safe_filename}.pdf"

    target_dir = base_data_dir / "uploads" / project_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / safe_filename
    target_path.write_bytes(data)
    return target_path


def extract_pages_from_pdf(data: bytes, filename: str = "document.pdf") -> PDFExtractionResult:
    """Extract and clean text page by page from a validated PDF byte buffer."""
    clean_name = Path(filename).name.strip() or "document.pdf"
    valid, err = validate_pdf_bytes(clean_name, data)
    if not valid:
        raise ValueError(err)

    pages: list[ExtractedPage] = []
    empty_pages: list[int] = []
    warnings: list[str] = []

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        metadata = doc.metadata or {}
        pdf_title = (metadata.get("title") or "").strip()
        pdf_author = (metadata.get("author") or "").strip()
        page_count = doc.page_count

        for idx in range(page_count):
            page_num = idx + 1
            raw_text = doc.load_page(idx).get_text("text") or ""
            cleaned = clean_extracted_text(raw_text)
            char_count = len(cleaned)
            word_count = len(cleaned.split()) if cleaned else 0

            if char_count == 0:
                empty_pages.append(page_num)

            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text=cleaned,
                    char_count=char_count,
                    word_count=word_count,
                )
            )

    total_chars = sum(p.char_count for p in pages)
    total_words = sum(p.word_count for p in pages)
    is_likely_scanned = page_count > 0 and total_chars == 0

    if is_likely_scanned:
        warnings.append(
            "No selectable text was found on any page. This PDF appears to be scanned/image-only (OCR support is optional for a future enhancement)."
        )
    elif empty_pages:
        page_list = ", ".join(str(p) for p in empty_pages[:10])
        suffix = "..." if len(empty_pages) > 10 else ""
        warnings.append(
            f"Pages with no extractable text: {page_list}{suffix}."
        )

    return PDFExtractionResult(
        filename=clean_name,
        page_count=page_count,
        pages=pages,
        total_chars=total_chars,
        total_words=total_words,
        empty_pages=empty_pages,
        is_likely_scanned=is_likely_scanned,
        pdf_title=pdf_title,
        pdf_author=pdf_author,
        warnings=warnings,
    )
