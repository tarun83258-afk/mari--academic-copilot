"""
APA 7th Edition Citation Generator and Exporter.

Strictly formats only verified metadata from uploaded PDFs or academic search
APIs; never fabricates missing authors, publication years, venues, or DOIs.
"""

import re
from typing import Any

from pydantic import BaseModel, Field


class CitationEntry(BaseModel):
    """Structured APA 7th Edition citation and completeness report."""

    source_label: str
    apa_citation: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: str = ""
    doi: str = ""
    url: str = ""
    metadata_complete: bool = False
    missing_fields: list[str] = Field(default_factory=list)


def _format_single_author(raw_name: str) -> str:
    """Convert an author name into APA 7th `Surname, I. M.` format."""
    name = " ".join(raw_name.strip().split())
    if not name:
        return ""

    if "," in name:
        last, rest = [part.strip() for part in name.split(",", 1)]
        initials = " ".join(f"{tok[0].upper()}." for tok in rest.split() if tok and tok[0].isalpha())
        return f"{last}, {initials}".strip(", ")

    parts = name.split()
    if len(parts) == 1:
        return parts[0]

    surname = parts[-1]
    initials = " ".join(f"{tok[0].upper()}." for tok in parts[:-1] if tok and tok[0].isalpha())
    return f"{surname}, {initials}".strip(", ")


def parse_author_string(raw_authors: str | list[str] | None) -> list[str]:
    """Split semicolon- or `and`-separated author strings into clean individual names."""
    if not raw_authors:
        return []
    if isinstance(raw_authors, list):
        return [a.strip() for a in raw_authors if a and a.strip()]

    text = raw_authors.strip()
    if not text:
        return []
    if ";" in text:
        return [part.strip() for part in text.split(";") if part.strip()]
    if " and " in text:
        return [part.strip() for part in text.split(" and ") if part.strip()]
    # Single "Last, First" or comma-separated list of multiple "First Last"
    if "," in text and len(text.split(",")) > 2:
        return [part.strip() for part in text.split(",") if part.strip()]
    return [text]


def format_apa_authors(authors: list[str]) -> str:
    """Format 1..N authors according to APA 7th Edition rules."""
    formatted = [_format_single_author(a) for a in authors if a and a.strip()]
    formatted = [a for a in formatted if a]
    if not formatted:
        return ""
    if len(formatted) == 1:
        return formatted[0]
    if len(formatted) == 2:
        return f"{formatted[0]}, & {formatted[1]}"
    if len(formatted) <= 20:
        return ", ".join(formatted[:-1]) + f", & {formatted[-1]}"
    return ", ".join(formatted[:19]) + f", ... {formatted[-1]}"


def normalize_doi(raw_doi: str) -> str:
    """Normalize a verified DOI string into a canonical https://doi.org/ URL."""
    clean = raw_doi.strip()
    if not clean:
        return ""
    clean = re.sub(r"^doi:\s*", "", clean, flags=re.IGNORECASE)
    if clean.startswith("http://") or clean.startswith("https://"):
        return clean
    if clean.startswith("10."):
        return f"https://doi.org/{clean}"
    return clean


def _format_apa_string(
    title: str,
    authors: list[str],
    year: str,
    doi: str,
    url: str,
    source: str = "",
) -> str:
    """Assemble an APA 7th Edition reference string from verified components."""
    author_part = format_apa_authors(authors)
    year_part = f"({year.strip()})." if year.strip() else "(n.d.)."
    clean_title = title.strip().rstrip(".")
    title_part = f"{clean_title}." if clean_title else "Untitled document."

    locator = normalize_doi(doi) or url.strip()
    source_part = f" {source.strip()}." if source.strip() and not locator else ""

    if author_part:
        base = f"{author_part} {year_part} {title_part}{source_part}"
    else:
        # APA 7th rule when author is unknown: Title moves to author position
        base = f"{title_part} {year_part}{source_part}"

    if locator:
        return f"{base} {locator}".strip()
    return base.strip()


def build_citation_from_paper(paper: dict[str, Any]) -> CitationEntry:
    """Build an APA 7th citation from an uploaded paper record without inventing missing fields."""
    authors = parse_author_string(paper.get("pdf_author", ""))
    title = (paper.get("pdf_title") or "").strip() or str(paper.get("filename", "Uploaded PDF"))
    year = str(paper.get("pdf_year") or "").strip()
    doi = normalize_doi(str(paper.get("doi") or ""))
    url = str(paper.get("source_url") or "").strip()

    missing: list[str] = []
    if not authors:
        missing.append("authors")
    if not year:
        missing.append("year")
    if not (paper.get("pdf_title") or "").strip():
        missing.append("title")
    if not (doi or url):
        missing.append("DOI/URL")

    apa = _format_apa_string(title=title, authors=authors, year=year, doi=doi, url=url)
    return CitationEntry(
        source_label=str(paper.get("filename", title)),
        apa_citation=apa,
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        url=url,
        metadata_complete=(len(missing) == 0),
        missing_fields=missing,
    )


def build_citation_from_discovered(paper: dict[str, Any]) -> CitationEntry:
    """Build an APA 7th citation from a verified OpenAlex / Semantic Scholar paper."""
    authors = parse_author_string(paper.get("authors") or [])
    title = str(paper.get("title") or "Untitled").strip()
    year_val = paper.get("year")
    year = str(year_val).strip() if year_val else ""
    doi = normalize_doi(str(paper.get("doi") or ""))
    url = str(paper.get("url") or "").strip()
    source = str(paper.get("source") or "").strip()

    missing: list[str] = []
    if not authors:
        missing.append("authors")
    if not year:
        missing.append("year")
    if not (doi or url):
        missing.append("DOI/URL")

    apa = _format_apa_string(
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        url=url,
        source=source,
    )
    return CitationEntry(
        source_label=title,
        apa_citation=apa,
        title=title,
        authors=authors,
        year=year,
        doi=doi,
        url=url,
        metadata_complete=(len(missing) == 0),
        missing_fields=missing,
    )


def export_apa_text(entries: list[CitationEntry]) -> str:
    """Export APA 7th Edition references as alphabetically sorted plain text."""
    sorted_entries = sorted(entries, key=lambda e: e.apa_citation.lower())
    lines = ["References (APA 7th Edition)", "=" * 30, ""]
    for entry in sorted_entries:
        lines.append(entry.apa_citation)
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def export_apa_markdown(entries: list[CitationEntry]) -> str:
    """Export APA 7th Edition references as Markdown."""
    sorted_entries = sorted(entries, key=lambda e: e.apa_citation.lower())
    lines = ["## References (APA 7th Edition)", ""]
    for idx, entry in enumerate(sorted_entries, start=1):
        lines.append(f"{idx}. {entry.apa_citation}")
    return "\n".join(lines).strip() + "\n"
