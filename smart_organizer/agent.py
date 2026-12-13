import json
import math
import os
import re
import shutil
import time
from pathlib import Path

from google import genai
from google.genai import types
from google.adk.agents import Agent
from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext

BASE_ROOT     = Path.home()
DOWNLOADS_DIR = BASE_ROOT / "Downloads"
SOURCE        = DOWNLOADS_DIR
DEST_ROOT     = BASE_ROOT / "Desktop"

FOLDER_META_FILE  = ".folder_meta.json"
FOLDER_INDEX_FILE = BASE_ROOT / ".smart_organizer_index.json"
META_SEARCH_ROOTS = [
    BASE_ROOT / "Desktop",
    BASE_ROOT / "Documents",
]

_EMBED_MODEL    = "models/gemini-embedding-001"
_SKIP_SUFFIXES  = {".crdownload", ".tmp"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_MIME_MAP       = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
_TEXT_SUFFIXES  = {
    ".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml",
    ".py", ".js", ".ts", ".html", ".css", ".sh", ".log", ".ini", ".toml",
}

# Words that carry no topic signal — stripped before keyword extraction
_STOPWORDS = {
    "module", "part", "the", "and", "for", "of", "in", "to", "a", "an",
    "with", "on", "is", "are", "was", "pdf", "pptx", "ppt", "docx", "doc",
    "updated", "new", "final", "v1", "v2", "notes", "note", "lec", "lecture",
    "topic", "week", "lab", "assignment", "solutions", "solution", "questions",
    "question", "tut", "tutorial", "sheet", "intro", "introduction", "basics",
    "fundamentals", "p1", "p2", "p3", "p4", "q1", "q2", "q3",
}


# ── keyword extraction ────────────────────────────────────────────────────────

def _extract_keywords(filenames: list[str]) -> list[str]:
    """Pull meaningful topic words out of a list of filenames."""
    seen: set[str] = set()
    keywords: list[str] = []
    for name in filenames:
        stem = Path(name).stem
        # split on non-alpha boundaries, camelCase, and underscores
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
    return keywords[:30]


# ── embedding helpers ─────────────────────────────────────────────────────────

def _embed(text: str) -> list[float]:
    client = genai.Client()
    r = client.models.embed_content(model=_EMBED_MODEL, contents=text)
    return r.embeddings[0].values


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na  = math.sqrt(sum(x * x for x in a))
    nb  = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na and nb else 0.0


# ── folder index ──────────────────────────────────────────────────────────────

def _load_index() -> dict[str, list[float]]:
    if FOLDER_INDEX_FILE.is_file():
        try:
            return json.loads(FOLDER_INDEX_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_index(index: dict[str, list[float]]) -> None:
    FOLDER_INDEX_FILE.write_text(json.dumps(index), encoding="utf-8")


def build_folder_index() -> str:
    """Walk all META_SEARCH_ROOTS (no depth limit), embed every folder_description,
    and save the vector index to ~/.smart_organizer_index.json.

    Call this once after writing/updating folder metadata, and again whenever
    new folders are added.  Existing entries whose description has not changed
    are reused from the cache to avoid redundant API calls.

    Returns:
        Summary string: how many folders indexed / skipped / failed.
    """
    existing = _load_index()
    # Build a map of path → current description so we can detect changes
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

    # Encode path+description together so a rename or description edit forces re-embed
    for path, desc in desc_map.items():
        cache_key = f"{path}||{desc}"
        if cache_key in existing:
            new_index[cache_key] = existing[cache_key]
            skipped += 1
            continue
        try:
            new_index[cache_key] = _embed(f"{Path(path).name}: {desc}")
            indexed += 1
            time.sleep(0.1)   # stay well within 1500 RPM embedding limit
        except Exception as exc:
            failed += 1

    _save_index(new_index)
    return f"Folder index built: {indexed} embedded, {skipped} cached, {failed} failed. Total: {len(new_index)}."


def _retrieve_top_k(file_description: str, k: int = 5) -> list[tuple[str, str]]:
    """Embed file_description and return the top-k (path, description) pairs by cosine similarity."""
    index = _load_index()
    if not index:
        return []

    query_vec = _embed(file_description)

    scored: list[tuple[float, str, str]] = []
    for cache_key, vec in index.items():
        path, desc = cache_key.split("||", 1)
        score = _cosine(query_vec, vec)
        scored.append((score, path, desc))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [(path, desc) for _, path, desc in scored[:k]]


# ── folder description inference ──────────────────────────────────────────────

def _infer_folder_description(
    folder_name: str,
    filenames: list[str],
    sibling_names: list[str] | None = None,
) -> str:
    """Ask Gemini for a rich, keyword-dense description of a folder.

    The prompt includes topic keywords extracted from filenames so the
    description embeds discriminating terms (e.g. 'pipelining', 'DMA')
    rather than generic phrases like 'lecture slides and notes'.

    Args:
        folder_name:   Bare name of the folder (e.g. 'COA').
        filenames:     Non-hidden files currently in the folder.
        sibling_names: Names of sibling folders (same parent) so Gemini can
                       write an exclusion clause distinguishing this folder.

    Returns:
        A 2–3 sentence description string, or '' on failure.
    """
    keywords = _extract_keywords(filenames)
    kw_str   = ", ".join(keywords) if keywords else "(no files yet)"
    sib_str  = ", ".join(sibling_names) if sibling_names else "none"

    client = genai.Client()
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Folder name: '{folder_name}'\n"
                f"Topic keywords extracted from filenames: {kw_str}\n"
                f"Sibling folders (same parent): {sib_str}\n\n"
                "Write a 2-sentence description for this folder that:\n"
                "1. States exactly what subject/project this folder is for.\n"
                "2. Lists the specific topic keywords above so they appear verbatim in the description.\n"
                "3. If sibling folders exist, ends with 'Does NOT contain: <sibling topics>'.\n"
                "Be specific and dense with topic terms. No generic phrases like "
                "'study materials' or 'lecture slides' alone — always name the actual subject.\n"
                "Reply with only the description, no quotes, no bullet points."
            ),
        )
        time.sleep(4)   # 15 RPM free-tier guard
        return response.text.strip()
    except Exception:
        time.sleep(4)
        return ""


# ── file content inspection ───────────────────────────────────────────────────

def _inspect_file(src: Path) -> str:
    """Return a content description string for any supported file type."""
    ext = src.suffix.lower()

    if ext in _IMAGE_SUFFIXES:
        try:
            client = genai.Client()
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[
                    "In one sentence describe what this image shows and what it is used for.",
                    types.Part.from_bytes(data=src.read_bytes(), mime_type=_MIME_MAP[ext]),
                ],
            )
            return response.text.strip()
        except Exception:
            return f"Image file: {src.name}"

    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
            text = PdfReader(str(src)).pages[0].extract_text() or ""
            return text[:600] if text else f"PDF file: {src.name}"
        except Exception:
            return f"PDF file: {src.name}"

    if ext in {".pptx", ".ppt"}:
        try:
            from pptx import Presentation  # type: ignore
            prs = Presentation(str(src))
            texts = []
            for i, slide in enumerate(prs.slides):
                if i >= 5:
                    break
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        texts.append(shape.text.strip())
            return " | ".join(texts)[:600] or f"PowerPoint file: {src.name}"
        except ImportError:
            return f"PowerPoint file: {src.name}"
        except Exception:
            return f"PowerPoint file: {src.name}"

    if ext in {".docx", ".doc"}:
        try:
            from docx import Document  # type: ignore
            doc = Document(str(src))
            return " ".join(p.text for p in doc.paragraphs[:8] if p.text.strip())[:600]
        except ImportError:
            return f"Word document: {src.name}"
        except Exception:
            return f"Word document: {src.name}"

    if ext in _TEXT_SUFFIXES:
        try:
            return src.read_text(encoding="utf-8", errors="replace")[:600]
        except Exception:
            return f"Text file: {src.name}"

    return f"File '{src.name}' with extension '{ext}'"


# ── tools ─────────────────────────────────────────────────────────────────────

def peek_text_file(filename: str) -> str:
    """Read up to 600 characters from a text/code file or the first page of a PDF.

    Args:
        filename: Bare file name inside the source folder.

    Returns:
        Extracted preview string, or an explanatory message.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"
    return _inspect_file(path)


def inspect_image(filename: str) -> str:
    """Summarize what an image depicts and suggest a descriptive filename.

    Args:
        filename: Bare file name of a .jpg/.jpeg/.png/.webp inside the source folder.

    Returns:
        Model description + filename suggestion, or an error message.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"
    ext = path.suffix.lower()
    if ext not in _IMAGE_SUFFIXES:
        return f"Unsupported image type: {ext}"
    return _inspect_file(path)


def route_file_to_best_folder(filename: str) -> str:
    """Inspect a file in ~/Downloads and move it to the best matching folder.

    Steps:
      1. Extract content description from the file (PDF/pptx/docx/image/text).
      2. Embed the description and retrieve the top-5 candidate folders from
         the vector index (falls back to full scan if index is missing).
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
    file_description = _inspect_file(src)

    # Step 2 — retrieve top-5 candidates via embedding similarity
    candidates = _retrieve_top_k(file_description, k=5)

    # Fallback: if index is empty, load all descriptions directly
    if not candidates:
        candidates = list(_load_all_folder_descriptions().items())
    if not candidates:
        return "No folder metadata found — run build_folder_index or write_folder_meta_tree first."

    listing = "\n".join(f"  {path}: {desc}" for path, desc in candidates)

    # Step 3 — Gemini picks from the short candidate list
    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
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


def _load_all_folder_descriptions() -> dict[str, str]:
    """Walk META_SEARCH_ROOTS (no depth limit) and return {path: description}."""
    mapping: dict[str, str] = {}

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
                    mapping[str(path)] = desc
            except (json.JSONDecodeError, OSError):
                pass
        for e in entries:
            if e.is_dir() and not e.name.startswith("."):
                _walk(e)

    for root in META_SEARCH_ROOTS:
        if root.is_dir():
            _walk(root)
    return mapping


def refresh_folder_meta(folder_path: str) -> str:
    """Update .folder_meta.json inside a folder after files are moved in.

    Preserves existing folder_description and file entries; adds new files;
    prunes removed files.

    Args:
        folder_path: Absolute path to the destination folder.

    Returns:
        Status string.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        return f"Folder not found: {folder_path}"

    meta_path = folder / FOLDER_META_FILE
    existing: dict = {}
    if meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass

    current_files = [
        e.name for e in folder.iterdir()
        if e.is_file() and not e.name.startswith(".") and e.name != FOLDER_META_FILE
    ]

    folder_description = existing.get("folder_description") or \
        _infer_folder_description(folder.name, current_files)

    files_meta = existing.get("files", existing)
    if "folder_description" in files_meta:
        files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

    merged_files = {
        name: files_meta.get(name, {"description": "", "size_kb": round((folder / name).stat().st_size / 1024, 2)})
        for name in current_files
    }

    output = {"folder_description": folder_description, "files": merged_files}
    meta_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"Updated {FOLDER_META_FILE} in '{folder.name}' — {len(merged_files)} file(s) tracked."


def write_folder_meta_tree(root_path: str, dry_run: bool = False) -> str:
    """Walk a directory tree (no depth limit) and write .folder_meta.json into every folder.

    Generates rich, keyword-dense descriptions by extracting topic terms from
    filenames and passing sibling folder names so each description explicitly
    states what the folder does NOT contain.

    Existing user-written descriptions are preserved unless force=True is
    simulated by deleting the meta file first.

    Args:
        root_path: Absolute path of the directory tree to process.
        dry_run:   If True, report what would be written without touching disk.

    Returns:
        Summary of folders processed.
    """
    root = Path(root_path)
    if not root.is_dir():
        return f"Folder not found: {root_path}"

    lines: list[str] = []

    def _walk(path: Path) -> None:
        try:
            entries = list(path.iterdir())
        except PermissionError:
            return

        files = [
            e for e in entries
            if e.is_file() and not e.name.startswith(".") and e.name != FOLDER_META_FILE
        ]
        subdirs = [e for e in entries if e.is_dir() and not e.name.startswith(".")]

        meta_path = path / FOLDER_META_FILE
        existing: dict = {}
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

        # Sibling folder names help Gemini write the "Does NOT contain" clause
        try:
            sibling_names = [
                e.name for e in path.parent.iterdir()
                if e.is_dir() and not e.name.startswith(".") and e != path
            ]
        except (PermissionError, OSError):
            sibling_names = []

        folder_description = existing.get("folder_description") or \
            _infer_folder_description(path.name, [f.name for f in files], sibling_names)

        files_meta = existing.get("files", existing)
        if "folder_description" in files_meta:
            files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

        merged = {
            f.name: files_meta.get(f.name, {"description": "", "size_kb": round(f.stat().st_size / 1024, 2)})
            for f in files
        }

        output = {"folder_description": folder_description, "files": merged}
        tag = "[dry-run]" if dry_run else "wrote"
        lines.append(f"{tag} {path} — {folder_description[:80]!r} ({len(merged)} files)")

        if not dry_run:
            meta_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

        for sub in subdirs:
            _walk(sub)

    _walk(root)
    return "\n".join(lines) if lines else "No writable folders found."


def scan_folder_descriptions(folder_path: str) -> str:
    """Recursively scan a folder tree and return a summary of .folder_meta.json files found.

    Args:
        folder_path: Root folder to start scanning from.

    Returns:
        Formatted string listing each folder with its description and file count.
    """
    root = Path(folder_path)
    if not root.is_dir():
        return f"Folder not found: {folder_path}"

    results: list[str] = []

    def _walk(path: Path) -> None:
        try:
            entries = list(path.iterdir())
        except PermissionError:
            return
        meta = path / FOLDER_META_FILE
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                desc = data.get("folder_description", "")[:80]
                results.append(f"{path} — {desc!r} ({len(data.get('files', {}))} files)")
            except (json.JSONDecodeError, OSError):
                results.append(f"{path} — meta unreadable")
        for e in entries:
            if e.is_dir() and not e.name.startswith("."):
                _walk(e)

    _walk(root)
    return "\n".join(results) if results else "No .folder_meta.json files found."


def move_and_rename_file(filename: str, category_folder: str, clean_name: str) -> str:
    """Move a file from ~/Downloads into Desktop/<category_folder>/<clean_name>.

    Args:
        filename:        Bare file name in the source folder.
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
    meta_status = refresh_folder_meta(str(dest_dir))
    return f"Moved '{filename}' → {category_folder}/{clean_name} | {meta_status}"


def _validate_move(tool: BaseTool, args: dict, tool_context: ToolContext) -> dict | None:
    """Block move_and_rename_file if args attempt path traversal."""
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


root_agent = Agent(
    model="gemini-2.5-flash",
    name="smart_organizer",
    description="Automatically routes new files from ~/Downloads into the best matching folder.",
    instruction=(
        "You are a smart file-routing assistant.\n"
        f"Watch folder  : {SOURCE}\n"
        f"Search roots  : {[str(r) for r in META_SEARCH_ROOTS]}\n\n"
        "When a new file arrives in Downloads:\n"
        "1. Call route_file_to_best_folder(filename) ONCE — it inspects content "
        "and moves the file automatically using embedding-based retrieval.\n"
        "2. Do NOT call any other tool before or after — do not retry on success.\n"
        "3. Only if route_file_to_best_folder returns a Blocked/error message, "
        "fall back to move_and_rename_file().\n\n"
        "When asked to rebuild the folder index, call build_folder_index().\n"
        "When asked to write/refresh folder metadata, call write_folder_meta_tree().\n"
        "Always preserve file extensions. Never invent filenames."
    ),
    tools=[
        peek_text_file, inspect_image,
        route_file_to_best_folder, move_and_rename_file,
        refresh_folder_meta, scan_folder_descriptions,
        write_folder_meta_tree, build_folder_index,
    ],
    before_tool_callback=_validate_move,
)
