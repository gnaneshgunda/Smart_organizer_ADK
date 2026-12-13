"""metadata.py — read, write, and infer .folder_meta.json across the folder tree."""

import json
import time
from pathlib import Path

from google import genai

from .config import FOLDER_META_FILE, GEN_MODEL, META_SEARCH_ROOTS
from .keywords import extract_keywords


# ── description inference ─────────────────────────────────────────────────────

def infer_folder_description(
    folder_name: str,
    filenames: list[str],
    sibling_names: list[str] | None = None,
) -> str:
    """Ask Gemini to write a keyword-dense description for a folder.

    The prompt passes topic keywords extracted from filenames so the
    description embeds discriminating terms (e.g. 'pipelining', 'DMA')
    rather than generic phrases.  Sibling folder names are included so
    Gemini can write a 'Does NOT contain' exclusion clause.

    Args:
        folder_name:   Bare folder name (e.g. 'COA').
        filenames:     Non-hidden files currently in the folder.
        sibling_names: Names of sibling folders at the same level.

    Returns:
        2-sentence description string, or '' on API failure.
    """
    kw_str  = ", ".join(extract_keywords(filenames)) or "(no files yet)"
    sib_str = ", ".join(sibling_names) if sibling_names else "none"

    client = genai.Client()
    try:
        response = client.models.generate_content(
            model=GEN_MODEL,
            contents=(
                f"Folder name: '{folder_name}'\n"
                f"Topic keywords extracted from filenames: {kw_str}\n"
                f"Sibling folders (same parent): {sib_str}\n\n"
                "Write a 2-sentence description for this folder that:\n"
                "1. States exactly what subject/project this folder is for.\n"
                "2. Lists the specific topic keywords above so they appear verbatim.\n"
                "3. If sibling folders exist, ends with 'Does NOT contain: <sibling topics>'.\n"
                "Be specific and dense with topic terms. Never use generic phrases like "
                "'study materials' or 'lecture slides' alone — always name the actual subject.\n"
                "Reply with only the description, no quotes, no bullet points."
            ),
        )
        time.sleep(4)   # 15 RPM free-tier guard
        return response.text.strip()
    except Exception:
        time.sleep(4)
        return ""


# ── single-folder metadata ────────────────────────────────────────────────────

def refresh_folder_meta(folder_path: str) -> str:
    """Update .folder_meta.json inside a folder after files are moved in.

    Preserves existing folder_description and per-file entries; adds new
    files; prunes files that no longer exist.

    Args:
        folder_path: Absolute path to the folder.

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
        infer_folder_description(folder.name, current_files)

    files_meta = existing.get("files", existing)
    if "folder_description" in files_meta:
        files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

    merged_files = {
        name: files_meta.get(
            name,
            {"description": "", "size_kb": round((folder / name).stat().st_size / 1024, 2)},
        )
        for name in current_files
    }

    meta_path.write_text(
        json.dumps({"folder_description": folder_description, "files": merged_files},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return f"Updated {FOLDER_META_FILE} in '{folder.name}' — {len(merged_files)} file(s) tracked."


# ── tree-wide metadata ────────────────────────────────────────────────────────

def write_folder_meta_tree(root_path: str, dry_run: bool = False) -> str:
    """Walk a directory tree (no depth limit) and write .folder_meta.json into every folder.

    Generates rich, keyword-dense descriptions by extracting topic terms from
    filenames and passing sibling folder names for the exclusion clause.
    Existing descriptions are preserved (not overwritten).

    Args:
        root_path: Absolute path of the root directory to process.
        dry_run:   If True, report what would be written without touching disk.

    Returns:
        One line per folder processed.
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

        files   = [e for e in entries if e.is_file() and not e.name.startswith(".") and e.name != FOLDER_META_FILE]
        subdirs = [e for e in entries if e.is_dir()  and not e.name.startswith(".")]

        meta_path = path / FOLDER_META_FILE
        existing: dict = {}
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

        try:
            sibling_names = [
                e.name for e in path.parent.iterdir()
                if e.is_dir() and not e.name.startswith(".") and e != path
            ]
        except (PermissionError, OSError):
            sibling_names = []

        folder_description = existing.get("folder_description") or \
            infer_folder_description(path.name, [f.name for f in files], sibling_names)

        files_meta = existing.get("files", existing)
        if "folder_description" in files_meta:
            files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

        merged = {
            f.name: files_meta.get(f.name, {"description": "", "size_kb": round(f.stat().st_size / 1024, 2)})
            for f in files
        }

        tag = "[dry-run]" if dry_run else "wrote"
        lines.append(f"{tag} {path} — {folder_description[:80]!r} ({len(merged)} files)")

        if not dry_run:
            meta_path.write_text(
                json.dumps({"folder_description": folder_description, "files": merged},
                           indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        for sub in subdirs:
            _walk(sub)

    _walk(root)
    return "\n".join(lines) if lines else "No writable folders found."


def scan_folder_descriptions(folder_path: str) -> str:
    """Recursively scan a folder tree and summarise all .folder_meta.json files found.

    Args:
        folder_path: Root folder to start scanning from.

    Returns:
        One line per folder: path, truncated description, file count.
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


def load_all_folder_descriptions() -> dict[str, str]:
    """Walk META_SEARCH_ROOTS (no depth limit) and return {abs_path: description}."""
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
