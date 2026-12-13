"""tools.py — ADK tool functions exposed to the root_agent."""

import json
import shutil
from datetime import datetime
from pathlib import Path

from google import genai
from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext

from .config import (
    DEST_ROOT, GEN_MODEL, IMAGE_SUFFIXES, META_SEARCH_ROOTS,
    MOVE_LOG_FILE, SOURCE,
)
from .embeddings import build_folder_index, cosine, embed, retrieve_top_k
from .inspector import inspect_file
from .metadata import (
    infer_folder_description,
    load_all_folder_descriptions,
    refresh_folder_meta,
    scan_folder_descriptions,
    write_folder_meta_tree,
)


# ── move log ──────────────────────────────────────────────────────────────────

def _log_move(filename: str, dest: Path, content_preview: str) -> None:
    """Append one entry to ~/.smart_organizer_moves.json."""
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename":  filename,
        "dest":      str(dest),
        "preview":   content_preview[:120],
    }
    records: list[dict] = []
    if MOVE_LOG_FILE.is_file():
        try:
            records = json.loads(MOVE_LOG_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    records.append(entry)
    MOVE_LOG_FILE.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def find_file(query: str) -> str:
    """Find a previously moved file by filename fragment OR content description.

    Searches the move log semantically — the query can be a partial filename
    or any topic/content description (e.g. "pipelining notes", "DMA lecture").
    Filename matches are always returned; remaining records are ranked by
    cosine similarity between the query and the stored content preview.

    Args:
        query: Partial filename or free-text description of the file's content.

    Returns:
        Top matching log entries as a formatted string, newest first.
    """
    if not MOVE_LOG_FILE.is_file():
        return "Move log is empty — no files have been routed yet."
    try:
        records = json.loads(MOVE_LOG_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return "Move log is unreadable."
    if not records:
        return "Move log is empty — no files have been routed yet."

    needle = query.lower()
    exact, rest = [], []
    for r in records:
        (exact if needle in r["filename"].lower() else rest).append(r)

    # Semantic rank the non-exact records against the query
    if rest:
        q_vec = embed(query)
        scored = sorted(
            ((r, cosine(q_vec, embed(r["preview"]))) for r in rest),
            key=lambda x: x[1],
            reverse=True,
        )
        rest = [r for r, s in scored if s > 0.6]

    matches = exact + rest
    if not matches:
        return f"No move record found matching '{query}'."

    lines = []
    for r in reversed(matches[:5]):
        lines.append(
            f"{r['timestamp']}  {r['filename']}\n"
            f"  → {r['dest']}\n"
            f"  preview: {r['preview']}"
        )
    return "\n\n".join(lines)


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
      3. Ask Gemini to pick the best folder OR suggest a new folder name if
         none of the candidates are a good match.
      4. If a new folder is suggested: create it, write metadata, re-embed.
      5. Move the file, refresh folder metadata, append to move log.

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

    # Step 3 — Gemini picks an existing folder OR proposes a new one
    client = genai.Client()
    response = client.models.generate_content(
        model=GEN_MODEL,
        contents=(
            f"File: '{filename}'\n"
            f"Content: {file_description}\n\n"
            f"Top candidate folders (pre-ranked by semantic similarity):\n{listing}\n\n"
            "Rules:\n"
            "1. If one of the candidates is a strong match, reply with just its absolute path.\n"
            "2. Prefer the most specific folder — a named course/project folder beats a generic one.\n"
            "3. If NONE of the candidates are a good match (similarity feels weak), reply with:\n"
            "   NEW:<parent_absolute_path>/<suggested_folder_name>\n"
            "   where parent_absolute_path is the most logical parent from the candidates list.\n"
            "4. Reply with ONLY the path or NEW:path — nothing else."
        ),
    )

    raw_dest = response.text.strip().strip('"').strip("'")

    # Step 4 — handle new folder creation
    if raw_dest.startswith("NEW:"):
        new_path = Path(raw_dest[4:].strip())
        # Safety check
        if not any(str(new_path.resolve()).startswith(str(r.resolve())) for r in META_SEARCH_ROOTS):
            return f"Blocked: suggested new folder '{new_path}' is outside allowed roots."
        new_path.mkdir(parents=True, exist_ok=True)
        # Write metadata with sibling context
        try:
            sibling_names = [
                e.name for e in new_path.parent.iterdir()
                if e.is_dir() and not e.name.startswith(".") and e != new_path
            ]
        except OSError:
            sibling_names = []
        desc = infer_folder_description(new_path.name, [filename], sibling_names)
        from .config import FOLDER_META_FILE
        (new_path / FOLDER_META_FILE).write_text(
            json.dumps({"folder_description": desc, "files": {}}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        build_folder_index()   # re-embed so the new folder is known next time
        dest_dir = new_path
        new_folder_note = f" [new folder created: {new_path.name}]"
    else:
        dest_dir = Path(raw_dest)
        new_folder_note = ""

    if not any(str(dest_dir.resolve()).startswith(str(r.resolve())) for r in META_SEARCH_ROOTS):
        return f"Blocked: suggested destination '{dest_dir}' is outside allowed roots."

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    if dest.exists():
        return f"Skipped — already exists: {dest}"

    shutil.move(str(src), str(dest))
    refresh_folder_meta(str(dest_dir))
    _log_move(filename, dest, file_description)
    return f"Moved '{filename}' → {dest}{new_folder_note}  [content: {file_description[:80]}...]"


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
    _log_move(filename, dest, f"manual move to {category_folder}")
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


# ── re-exports ────────────────────────────────────────────────────────────────
__all__ = [
    "peek_text_file",
    "inspect_image",
    "route_file_to_best_folder",
    "move_and_rename_file",
    "find_file",
    "validate_move",
    "refresh_folder_meta",
    "scan_folder_descriptions",
    "write_folder_meta_tree",
    "build_folder_index",
]
