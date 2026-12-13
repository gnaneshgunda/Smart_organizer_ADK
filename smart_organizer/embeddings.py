"""embeddings.py — vector index build, persist, and retrieval for folder routing."""

import json
import math
import time
from pathlib import Path

from google import genai

from .config import EMBED_MODEL, FOLDER_INDEX_FILE, FOLDER_META_FILE, META_SEARCH_ROOTS


# ── low-level helpers ─────────────────────────────────────────────────────────

def embed(text: str) -> list[float]:
    """Return the embedding vector for a text string using EMBED_MODEL."""
    client = genai.Client()
    r = client.models.embed_content(model=EMBED_MODEL, contents=text)
    return r.embeddings[0].values


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


# ── index persistence ─────────────────────────────────────────────────────────

def load_index() -> dict[str, list[float]]:
    """Load the vector index from disk. Returns {} if missing or corrupt."""
    if FOLDER_INDEX_FILE.is_file():
        try:
            return json.loads(FOLDER_INDEX_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def save_index(index: dict[str, list[float]]) -> None:
    """Persist the vector index to disk."""
    FOLDER_INDEX_FILE.write_text(json.dumps(index), encoding="utf-8")


# ── public API ────────────────────────────────────────────────────────────────

def build_folder_index() -> str:
    """Walk all META_SEARCH_ROOTS (no depth limit), embed every folder_description,
    and save the vector index to FOLDER_INDEX_FILE.

    Cache key is ``"<path>||<description>"`` so any rename or description edit
    forces a re-embed while unchanged entries are reused.

    Returns:
        Summary: folders embedded / cached / failed.
    """
    existing  = load_index()
    desc_map: dict[str, str] = {}

    def _walk(path: Path) -> None:
        try:
            entries = list(path.iterdir())
        except PermissionError:
            return
        meta = path / FOLDER_META_FILE
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                desc = data.get("folder_description", "").strip()
                if desc:
                    desc_map[str(path)] = desc
            except (json.JSONDecodeError, OSError):
                pass
        for e in entries:
            if e.is_dir() and not e.name.startswith("."):
                _walk(e)

    for root in META_SEARCH_ROOTS:
        if root.is_dir():
            _walk(root)

    new_index: dict[str, list[float]] = {}
    indexed = skipped = failed = 0

    for path, desc in desc_map.items():
        cache_key = f"{path}||{desc}"
        if cache_key in existing:
            new_index[cache_key] = existing[cache_key]
            skipped += 1
            continue
        try:
            new_index[cache_key] = embed(f"{Path(path).name}: {desc}")
            indexed += 1
            time.sleep(0.1)   # stay within 1500 RPM embedding limit
        except Exception:
            failed += 1

    save_index(new_index)
    return (
        f"Folder index built: {indexed} embedded, {skipped} cached, "
        f"{failed} failed. Total: {len(new_index)}."
    )


def retrieve_top_k(file_description: str, k: int = 5) -> list[tuple[str, str]]:
    """Embed file_description and return the top-k (path, description) pairs
    ranked by cosine similarity against the stored folder index.

    Args:
        file_description: Content description of the incoming file.
        k:                Number of candidates to return.

    Returns:
        List of (absolute_path, folder_description) tuples, best first.
        Empty list if the index has not been built yet.
    """
    index = load_index()
    if not index:
        return []

    query_vec = embed(file_description)

    scored: list[tuple[float, str, str]] = []
    for cache_key, vec in index.items():
        path, desc = cache_key.split("||", 1)
        scored.append((cosine(query_vec, vec), path, desc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(path, desc) for _, path, desc in scored[:k]]
