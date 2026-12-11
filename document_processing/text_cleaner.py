"""
Utilities for cleaning raw text extracted from academic PDF pages.
"""

import re

# Matches non-printable ASCII control characters except tab (\x09) and newline (\x0a)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Joins words broken across lines with a trailing hyphen (e.g., "architec-\nture")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")
# Collapses runs of spaces/tabs on the same line
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")
# Limits consecutive blank lines to at most two newlines
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_extracted_text(raw_text: str) -> str:
    """Clean extracted PDF page text while preserving paragraph structure."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)

    cleaned_lines = [
        _HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")
    ]
    text = "\n".join(cleaned_lines)
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)
    return text.strip()
