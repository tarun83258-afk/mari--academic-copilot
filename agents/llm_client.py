"""
Shared LLM client helper supporting Google Gemini (primary) and Groq (optional).

Keeps API key loading, error classification, and chunk formatting in one place
so all six specialized agents follow identical safety and citation rules.
"""

import os
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel
import requests

from config.settings import BASE_DIR, DEFAULT_GEMINI_MODEL, is_key_configured
from database.vector_store import RetrievedChunk

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


class LLMResponse(BaseModel):
    """Standardized response returned by the shared LLM helper."""

    text: str = ""
    model_used: str = ""
    error: str = ""


def classify_llm_error(exc: Exception) -> str:
    """Convert raw SDK/HTTP exceptions into clear, safe user messages."""
    text = str(exc).lower()
    if "api_key" in text or "api key" in text or "permission" in text or "401" in text or "403" in text:
        return "LLM authentication failed. Please verify your API key in `.env`."
    if "429" in text or "quota" in text or "rate" in text or "resource_exhausted" in text:
        return "API rate limit or free-tier quota reached. Please wait a moment and try again."
    if "timeout" in text or "connect" in text or "network" in text or "getaddrinfo" in text:
        return "Could not reach the LLM API due to a network error. Please check your internet connection."
    return f"LLM API error: {exc}"


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved ChromaDB chunks with explicit source document and page tags."""
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Excerpt {idx} | Document: {chunk.filename} | Page: {chunk.page_number}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def unique_citation_labels(chunks: list[RetrievedChunk]) -> list[str]:
    """Return deduplicated `filename (Page X)` labels preserving retrieval order."""
    seen: set[tuple[str, int]] = set()
    labels: list[str] = []
    for chunk in chunks:
        key = (chunk.filename, int(chunk.page_number))
        if key not in seen:
            seen.add(key)
            labels.append(f"{chunk.filename} (Page {chunk.page_number})")
    return labels


def _call_groq_fallback(
    system_instruction: str,
    user_prompt: str,
    temperature: float,
) -> LLMResponse:
    """Optional Groq REST fallback when GROQ_API_KEY is configured."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": DEFAULT_GROQ_MODEL,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
        if not text:
            return LLMResponse(model_used=DEFAULT_GROQ_MODEL, error="Groq returned an empty response.")
        return LLMResponse(text=text, model_used=f"groq/{DEFAULT_GROQ_MODEL}")
    except Exception as exc:
        return LLMResponse(model_used=f"groq/{DEFAULT_GROQ_MODEL}", error=classify_llm_error(exc))


def generate_grounded_text(
    system_instruction: str,
    user_prompt: str,
    temperature: float = 0.2,
    client: Any | None = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> LLMResponse:
    """Run grounded generation using Gemini (primary) or Groq (optional fallback)."""
    if client is not None:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return LLMResponse(model_used=model_name, error="Empty LLM response.")
            return LLMResponse(text=text, model_used=model_name)
        except Exception as exc:
            return LLMResponse(model_used=model_name, error=classify_llm_error(exc))

    load_dotenv(BASE_DIR / ".env", override=True)

    if is_key_configured("GOOGLE_API_KEY"):
        api_key = os.getenv("GOOGLE_API_KEY", "").strip()
        try:
            gemini_client = genai.Client(api_key=api_key)
            response = gemini_client.models.generate_content(
                model=model_name,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=temperature,
                ),
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                return LLMResponse(model_used=model_name, error="Gemini returned an empty response.")
            return LLMResponse(text=text, model_used=model_name)
        except Exception as exc:
            return LLMResponse(model_used=model_name, error=classify_llm_error(exc))

    if is_key_configured("GROQ_API_KEY"):
        return _call_groq_fallback(system_instruction, user_prompt, temperature)

    return LLMResponse(
        error=(
            "GOOGLE_API_KEY is not configured in `.env` (and optional GROQ_API_KEY is not set). "
            "Add a valid key in `.env` to run AI synthesis."
        )
    )
