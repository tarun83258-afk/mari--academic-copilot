"""Specialized AI agents package."""

from agents.comparison_agent import ComparisonAgent, ComparisonMatrixResult
from agents.fact_checker_agent import FactCheckResult, FactCheckerAgent
from agents.literature_agent import LiteratureReviewAgent, LiteratureReviewResult
from agents.presentation_agent import PresentationAgent, PresentationOutlineResult
from agents.rag_agent import CitationReference, RAGAnswerResult, RAGDocumentAnalysisAgent
from agents.research_agent import DiscoveredPaper, ResearchDiscoveryAgent, ResearchDiscoveryResult
from agents.viva_agent import VivaAgent, VivaPrepResult

__all__ = [
    "CitationReference",
    "ComparisonAgent",
    "ComparisonMatrixResult",
    "DiscoveredPaper",
    "FactCheckResult",
    "FactCheckerAgent",
    "LiteratureReviewAgent",
    "LiteratureReviewResult",
    "PresentationAgent",
    "PresentationOutlineResult",
    "RAGAnswerResult",
    "RAGDocumentAnalysisAgent",
    "ResearchDiscoveryAgent",
    "ResearchDiscoveryResult",
    "VivaAgent",
    "VivaPrepResult",
]
