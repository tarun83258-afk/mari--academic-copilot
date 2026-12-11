"""Application service modules (citations, exports, and integrations)."""

from services.citation_service import (
    CitationEntry,
    build_citation_from_discovered,
    build_citation_from_paper,
    export_apa_markdown,
    export_apa_text,
    format_apa_authors,
    normalize_doi,
)

__all__ = [
    "CitationEntry",
    "build_citation_from_discovered",
    "build_citation_from_paper",
    "export_apa_markdown",
    "export_apa_text",
    "format_apa_authors",
    "normalize_doi",
]
