"""
Application settings and safe environment checks.

Loads environment variables from `.env` without ever exposing raw API keys
to the frontend UI.
"""

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
SQLITE_DB_PATH = DATA_DIR / "research_copilot.db"
OUTPUTS_DIR = BASE_DIR / "outputs"

load_dotenv(BASE_DIR / ".env")

APP_TITLE = "Multi-Agent Research Intelligence & Academic Copilot"
APP_SHORT_TITLE = "Research Copilot"
MAX_PDF_SIZE_MB = 25
MAX_PDF_SIZE_BYTES = MAX_PDF_SIZE_MB * 1024 * 1024
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
DEFAULT_RAG_TOP_K = 5

PAGES = [
    "Home Dashboard",
    "Upload Research Paper",
    "Research Summary",
    "AI Chatbot",
    "Literature Review",
    "Research Comparison",
    "Fact Verification",
    "PPT Generator",
    "Viva Preparation",
]

AGENT_CATALOG = [
    {
        "name": "Research Discovery Agent",
        "purpose": "Searches OpenAlex & Semantic Scholar for verified academic papers.",
        "phase": "Active (LangGraph)",
        "active": True,
    },
    {
        "name": "RAG Document Analysis Agent",
        "purpose": "Reads uploaded PDFs and answers questions with page citations.",
        "phase": "Active (LangGraph)",
        "active": True,
    },
    {
        "name": "Literature Review Agent",
        "purpose": "Synthesizes themes, methods, datasets, and research gaps.",
        "phase": "Active (LangGraph)",
        "active": True,
    },
    {
        "name": "Fact-Checking & Peer Review Agent",
        "purpose": "Evaluates claims against evidence and flags limitations.",
        "phase": "Active (LangGraph)",
        "active": True,
    },
    {
        "name": "Presentation Generation Agent",
        "purpose": "Builds structured slide outlines (PPTX file export in Phase 7).",
        "phase": "Active (LangGraph)",
        "active": True,
    },
    {
        "name": "Viva Preparation Agent",
        "purpose": "Creates tiered viva Q&A, MCQs, and simplified term explanations.",
        "phase": "Active (LangGraph)",
        "active": True,
    },
]


def is_key_configured(env_name: str, placeholder_prefix: str = "your_") -> bool:
    """Return True only when an environment variable is set to a non-placeholder value."""
    value = os.getenv(env_name, "").strip()
    return bool(value) and not value.startswith(placeholder_prefix)


def get_system_status() -> dict:
    """Return safe, non-secret runtime and API configuration status."""
    py_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return {
        "python_version": py_version,
        "python_ok": sys.version_info >= (3, 11),
        "gemini_ready": is_key_configured("GOOGLE_API_KEY"),
        "groq_ready": is_key_configured("GROQ_API_KEY"),
        "semantic_scholar_ready": is_key_configured("SEMANTIC_SCHOLAR_API_KEY"),
        "openalex_email_ready": is_key_configured("OPENALEX_EMAIL"),
    }
