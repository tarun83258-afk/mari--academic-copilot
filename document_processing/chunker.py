"""
Page-aware text chunker for preparing extracted PDF pages for retrieval.
"""

from pydantic import BaseModel

from document_processing.pdf_loader import ExtractedPage


class DocumentChunk(BaseModel):
    """A single overlapping text chunk linked to its source paper and page."""

    chunk_id: str
    paper_id: str
    filename: str
    page_number: int
    chunk_index: int
    char_count: int
    text: str


def _split_page_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single page's cleaned text into overlapping segments on natural boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    segments: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer splitting on paragraph, sentence, or whitespace boundary
            boundary = -1
            search_start = start + max(chunk_size // 2, 1)
            for sep in ("\n\n", "\n", ". ", " "):
                pos = text.rfind(sep, search_start, end)
                if pos != -1:
                    boundary = pos + (0 if sep.startswith("\n") else len(sep.rstrip()))
                    break
            if boundary > start:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            segments.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return segments


def chunk_pages(
    pages: list[ExtractedPage],
    filename: str,
    paper_id: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[DocumentChunk]:
    """Divide cleaned page-wise text into overlapping DocumentChunk objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for page in pages:
        if not page.text.strip():
            continue
        for segment in _split_page_text(page.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{paper_id}_p{page.page_number}_c{chunk_index}",
                    paper_id=paper_id,
                    filename=filename,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    char_count=len(segment),
                    text=segment,
                )
            )
            chunk_index += 1

    return chunks
