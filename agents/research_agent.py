"""
Agent 1: Research Discovery Agent

Searches OpenAlex or Semantic Scholar for real academic papers by topic or
research question without ever inventing paper details or citations.
"""

import os
from typing import Any, Callable

from pydantic import BaseModel, Field
import requests

from config.settings import is_key_configured


class DiscoveredPaper(BaseModel):
    """Verified academic paper metadata returned by an external search API."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    doi: str = ""
    url: str = ""
    source: str = ""


class ResearchDiscoveryResult(BaseModel):
    """Structured output from the Research Discovery Agent."""

    query: str
    source_used: str = ""
    papers: list[DiscoveredPaper] = Field(default_factory=list)
    error: str = ""


def _reconstruct_openalex_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuild plain abstract text from OpenAlex inverted-index format."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for pos in idxs:
            positions.append((pos, word))
    positions.sort(key=lambda pair: pair[0])
    return " ".join(word for _, word in positions)


def _search_openalex(query: str, max_results: int) -> list[DiscoveredPaper]:
    """Query the public OpenAlex works endpoint for academic papers."""
    params: dict[str, Any] = {
        "search": query,
        "per-page": min(max(1, max_results), 25),
    }
    if is_key_configured("OPENALEX_EMAIL"):
        params["mailto"] = os.getenv("OPENALEX_EMAIL", "").strip()

    resp = requests.get("https://api.openalex.org/works", params=params, timeout=20)
    resp.raise_for_status()
    items = resp.json().get("results") or []

    papers: list[DiscoveredPaper] = []
    for item in items:
        authors = [
            a.get("author", {}).get("display_name", "").strip()
            for a in (item.get("authorships") or [])[:6]
            if a.get("author", {}).get("display_name")
        ]
        doi = (item.get("doi") or "").strip()
        landing = (item.get("primary_location") or {}).get("landing_page_url") or ""
        papers.append(
            DiscoveredPaper(
                title=(item.get("title") or "Untitled").strip(),
                authors=authors,
                year=item.get("publication_year"),
                abstract=_reconstruct_openalex_abstract(item.get("abstract_inverted_index")),
                doi=doi,
                url=doi or landing or (item.get("id") or ""),
                source="OpenAlex",
            )
        )
    return papers


def _search_semantic_scholar(query: str, max_results: int) -> list[DiscoveredPaper]:
    """Query the Semantic Scholar Graph API for academic papers."""
    headers = {}
    if is_key_configured("SEMANTIC_SCHOLAR_API_KEY"):
        headers["x-api-key"] = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()

    params = {
        "query": query,
        "limit": min(max(1, max_results), 25),
        "fields": "title,authors,year,abstract,externalIds,url",
    }
    resp = requests.get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params=params,
        headers=headers,
        timeout=20,
    )
    resp.raise_for_status()
    items = resp.json().get("data") or []

    papers: list[DiscoveredPaper] = []
    for item in items:
        authors = [a.get("name", "").strip() for a in (item.get("authors") or [])[:6] if a.get("name")]
        ext_ids = item.get("externalIds") or {}
        doi_raw = (ext_ids.get("DOI") or "").strip()
        doi = f"https://doi.org/{doi_raw}" if doi_raw and not doi_raw.startswith("http") else doi_raw
        papers.append(
            DiscoveredPaper(
                title=(item.get("title") or "Untitled").strip(),
                authors=authors,
                year=item.get("year"),
                abstract=(item.get("abstract") or "").strip(),
                doi=doi,
                url=(item.get("url") or doi or "").strip(),
                source="Semantic Scholar",
            )
        )
    return papers


class ResearchDiscoveryAgent:
    """Discovers verified academic papers from OpenAlex or Semantic Scholar."""

    def __init__(
        self,
        search_fn: Callable[[str, int, str], list[DiscoveredPaper]] | None = None,
    ) -> None:
        self._search_fn = search_fn

    def discover_papers(
        self,
        query: str,
        max_results: int = 8,
        preferred_source: str = "OpenAlex API",
    ) -> ResearchDiscoveryResult:
        """Search academic APIs for real papers; never fabricates entries."""
        clean_query = query.strip()
        if not clean_query:
            return ResearchDiscoveryResult(query=query, error="Please enter a research topic or question.")

        if self._search_fn is not None:
            try:
                papers = self._search_fn(clean_query, max_results, preferred_source)
                return ResearchDiscoveryResult(
                    query=clean_query,
                    source_used=preferred_source,
                    papers=papers,
                )
            except Exception as exc:
                return ResearchDiscoveryResult(
                    query=clean_query,
                    source_used=preferred_source,
                    error=f"Paper discovery failed: {exc}",
                )

        try:
            if "Semantic Scholar" in preferred_source:
                try:
                    papers = _search_semantic_scholar(clean_query, max_results)
                    return ResearchDiscoveryResult(
                        query=clean_query,
                        source_used="Semantic Scholar API",
                        papers=papers,
                    )
                except Exception as s2_exc:
                    if "Both" not in preferred_source:
                        return ResearchDiscoveryResult(
                            query=clean_query,
                            source_used="Semantic Scholar API",
                            error=f"Semantic Scholar search error: {s2_exc}",
                        )
                    papers = _search_openalex(clean_query, max_results)
                    return ResearchDiscoveryResult(
                        query=clean_query,
                        source_used="OpenAlex API (fallback)",
                        papers=papers,
                    )

            papers = _search_openalex(clean_query, max_results)
            return ResearchDiscoveryResult(
                query=clean_query,
                source_used="OpenAlex API",
                papers=papers,
            )
        except Exception as exc:
            return ResearchDiscoveryResult(
                query=clean_query,
                source_used=preferred_source,
                error=f"Could not reach academic search API ({exc}). Check your internet connection or try again.",
            )
