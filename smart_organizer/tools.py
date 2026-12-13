"""tools.py — ADK tool functions exposed to the root_agent."""

import shutil
from pathlib import Path

from google import genai
from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext

from .config import DEST_ROOT, GEN_MODEL, IMAGE_SUFFIXES, META_SEARCH_ROOTS, SOURCE
from .embeddings import build_folder_index, retrieve_top_k
from .inspector import inspect_file
from .metadata import (
    load_all_folder_descriptions,
    refresh_folder_meta,
    scan_folder_descriptions,
    write_folder_meta_tree,
)


# ── inspection tools ──────────────────────────────────────────────────────────

def peek_text_file(filename: str) -> str:
    """Read up to 600 characters from a text/code file or the first page of a PDF.

    Args:
        filename: Bare file name inside ~/Downloads.

    Returns:
        Extracted preview string, or an explanatory message.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"
    return inspect_file(path)


def inspect_image(filename: str) -> str:
    """Summarize what an image depicts and suggest a descriptive filename.

    Args:
        filename: Bare file name of a .jpg/.jpeg/.png/.webp inside ~/Downloads.

    Returns:
        One-sentence description from Gemini vision, or an error message.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return f"Unsupported image type: {path.suffix.lower()}"
    return inspect_file(path)


# ── routing tool ──────────────────────────────────────────────────────────────

def route_file_to_best_folder(filename: str) -> str:
    """Inspect a file in ~/Downloads and move it to the best matching folder.

    Pipeline:
      1. Extract a content description (PDF/pptx/docx/image/text).
      2. Embed the description and retrieve the top-5 candidate folders
         from the vector index (falls back to full scan if index is missing).
      3. Ask Gemini to pick the single best folder from those 5 candidates.
      4. Move the file and refresh folder metadata.

    Args:
        filename: Bare file name sitting in ~/Downloads.

    Returns:
        Status string with destination path, or an error message.
    """
    src = SOURCE / filename
    if not src.is_file():
        return f"Source file not found: {filename}"

    # Step 1 — content description
    file_description = inspect_file(src)

    # Step 2 — retrieve top-5 candidates via embedding similarity
    candidates = retrieve_top_k(file_description, k=5)
    if not candidates:
        candidates = list(load_all_folder_descriptions().items())
    if not candidates:
        return "No folder metadata found — run build_folder_index or write_folder_meta_tree first."

    listing = "\n".join(f"  {path}: {desc}" for path, desc in candidates)

    # Step 3 — Gemini picks from the short candidate list
    client = genai.Client()
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=(
            f"File: '{filename}'\n"
            f"Content: {file_description}\n\n"
            f"Top candidate folders (pre-ranked by semantic similarity):\n{listing}\n\n"
            "Rules:\n"
            "1. Pick the folder whose description best matches the file content.\n"
            "2. Prefer the most specific folder — a named course folder (COA, Compilers, GTA) "
            "beats a generic one (Study_helper, Documents, Desktop).\n"
            "3. Reply with ONLY the absolute path of the chosen folder, nothing else."
        ),
    )

    dest_dir = Path(response.text.strip().strip('"').strip("'"))

    if not any(str(dest_dir.resolve()).startswith(str(r.resolve())) for r in META_SEARCH_ROOTS):
        return f"Blocked: suggested destination '{dest_dir}' is outside allowed roots."

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists():
        return f"Skipped — already exists: {dest}"

    shutil.move(str(src), str(dest))
    refresh_folder_meta(str(dest_dir))
    return f"Moved '{filename}' → {dest}  [content: {file_description[:80]}...]"


# ── fallback move tool ────────────────────────────────────────────────────────

def move_and_rename_file(filename: str, category_folder: str, clean_name: str) -> str:
    """Move a file from ~/Downloads into Desktop/<category_folder>/<clean_name>.

    Used as a fallback when route_file_to_best_folder returns an error.

    Args:
        filename:        Bare file name in ~/Downloads.
        category_folder: Sub-folder under Desktop (e.g. 'Documents').
        clean_name:      Desired destination filename (extension auto-preserved).

    Returns:
        Status string.
    """
    src = SOURCE / filename
    if not src.is_file():
        return f"Source file not found: {filename}"

    original_ext = src.suffix.lower()
    if not clean_name.lower().endswith(original_ext):
        clean_name = clean_name + original_ext

    dest_dir = DEST_ROOT / category_folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / clean_name

    if dest.exists():
        return f"Skipped — target already exists: {dest.relative_to(DEST_ROOT.parent)}"

    shutil.move(str(src), str(dest))
    return f"Moved '{filename}' → {category_folder}/{clean_name} | {refresh_folder_meta(str(dest_dir))}"


# ── security callback ─────────────────────────────────────────────────────────

def validate_move(tool: BaseTool, args: dict, tool_context: ToolContext) -> dict | None:
    """before_tool_callback: block move_and_rename_file if args attempt path traversal."""
    if tool.name != "move_and_rename_file":
        return None
    for field in ("category_folder", "clean_name"):
        value = args.get(field, "")
        if ".." in value:
            return {"error": f"Blocked: '{field}' contains path traversal: {value!r}"}
        if value.startswith("/"):
            return {"error": f"Blocked: '{field}' must not be absolute: {value!r}"}
    resolved = (DEST_ROOT / args.get("category_folder", "") / args.get("clean_name", "")).resolve()
    if not str(resolved).startswith(str(DEST_ROOT.resolve())):
        return {"error": f"Blocked: destination {resolved} escapes Desktop root."}
    return None


# ── re-export metadata tools so agent.py only imports from tools ──────────────
__all__ = [
    "peek_text_file",
    "inspect_image",
    "route_file_to_best_folder",
    "move_and_rename_file",
    "validate_move",
    "refresh_folder_meta",
    "scan_folder_descriptions",
    "write_folder_meta_tree",
    "build_folder_index",
]
