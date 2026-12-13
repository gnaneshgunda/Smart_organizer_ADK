"""keywords.py — extract meaningful topic words from filenames."""

import re
from pathlib import Path

_STOPWORDS = {
    "module", "part", "the", "and", "for", "of", "in", "to", "a", "an",
    "with", "on", "is", "are", "was", "pdf", "pptx", "ppt", "docx", "doc",
    "updated", "new", "final", "v1", "v2", "notes", "note", "lec", "lecture",
    "topic", "week", "lab", "assignment", "solutions", "solution", "questions",
    "question", "tut", "tutorial", "sheet", "intro", "introduction", "basics",
    "fundamentals", "p1", "p2", "p3", "p4", "q1", "q2", "q3",
}


def extract_keywords(filenames: list[str], max_keywords: int = 30) -> list[str]:
    """Pull meaningful topic words out of a list of filenames.

    Splits on non-alpha characters and camelCase boundaries, drops short
    tokens and stopwords, and deduplicates while preserving order.

    Args:
        filenames:    List of bare filenames (with or without extensions).
        max_keywords: Maximum number of keywords to return.

    Returns:
        Ordered list of unique topic keywords.
    """
    seen: set[str] = set()
    keywords: list[str] = []

    for name in filenames:
        stem = Path(name).stem
        tokens = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
        tokens = re.split(r"[^a-zA-Z]+", tokens)
        for tok in tokens:
            tok = tok.strip()
            if len(tok) < 3:
                continue
            if tok.lower() in _STOPWORDS:
                continue
            if tok.lower() not in seen:
                seen.add(tok.lower())
                keywords.append(tok)

    return keywords[:max_keywords]
