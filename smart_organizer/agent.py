import json
import os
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
SOURCE        = DOWNLOADS_DIR / "Test_Sandbox"
DEST_ROOT     = SOURCE / "Organized"

FOLDER_META_FILE = ".folder_meta.json"

_SKIP_SUFFIXES = {".crdownload", ".tmp"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
_MIME_MAP = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
_TEXT_SUFFIXES = {
    ".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml",
    ".py", ".js", ".ts", ".html", ".css", ".sh", ".log", ".ini", ".toml",
}


def list_files() -> list[dict]:
    """Return metadata for every non-hidden, completed file in the source folder.

    Skips files whose extension is in {.crdownload, .tmp} and any file whose
    name starts with a dot.

    Returns:
        A list of dicts, each with keys:
            - filename (str): bare file name including extension.
            - extension (str): lower-cased extension, e.g. ".pdf".
            - size_kb (float): file size rounded to 2 decimal places.
    """
    results = []
    for entry in SOURCE.iterdir():
        if not entry.is_file():
            continue
        if entry.name.startswith("."):
            continue
        if entry.suffix.lower() in _SKIP_SUFFIXES:
            continue
        results.append({
            "filename": entry.name,
            "extension": entry.suffix.lower(),
            "size_kb": round(entry.stat().st_size / 1024, 2),
        })
    return results


def peek_text_file(filename: str) -> str:
    """Read up to 600 characters from a text/code file, or the first page of a PDF.

    For PDF files, attempts to extract text via pypdf; falls back to a notice
    if pypdf is not installed or the PDF has no extractable text.
    For all other recognised text/code extensions, reads raw UTF-8 content.

    Args:
        filename: Bare file name (no path) of a file inside the source folder.

    Returns:
        A string containing the extracted preview, or an explanatory message
        if the file type is unsupported or unreadable.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"

    ext = path.suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
            reader = PdfReader(str(path))
            text = reader.pages[0].extract_text() or ""
            return text[:600] if text else "[PDF has no extractable text on page 1]"
        except ImportError:
            return "[pypdf not installed — cannot preview PDF content]"
        except Exception as exc:
            return f"[PDF read error: {exc}]"

    if ext in _TEXT_SUFFIXES:
        try:
            return path.read_text(encoding="utf-8", errors="replace")[:600]
        except Exception as exc:
            return f"[Read error: {exc}]"

    return f"[Unsupported file type for preview: {ext}]"


def inspect_image(filename: str) -> str:
    """Summarize what an image depicts and suggest a descriptive filename.

    Reads the raw bytes of a .jpg, .jpeg, .png, or .webp file from the source
    folder and sends them to gemini-2.5-flash via the Gemini API.  The model
    returns a short description of the image content (e.g. receipt, code
    screenshot, lecture slide, photo) and a suggested snake_case filename
    without extension.

    Args:
        filename: Bare file name (no path) of an image inside the source folder.

    Returns:
        A string with the model's description and filename suggestion, or an
        explanatory error message if the file is missing or the type is unsupported.
    """
    path = SOURCE / filename
    if not path.is_file():
        return f"File not found: {filename}"

    ext = path.suffix.lower()
    if ext not in _IMAGE_SUFFIXES:
        return f"Unsupported image type: {ext}. Supported: {sorted(_IMAGE_SUFFIXES)}"

    image_bytes = path.read_bytes()
    mime_type = _MIME_MAP[ext]

    client = genai.Client()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            "Describe what this image depicts in one or two sentences "
            "(e.g. receipt, code screenshot, lecture slide, nature photo, diagram). "
            "Then suggest a concise descriptive filename in snake_case without extension.",
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ],
    )
    return response.text


def _infer_folder_description(folder_name: str, sample_files: list[str]) -> str:
    """Ask Gemini for a one-line description of what a folder is for."""
    sample = ", ".join(sample_files[:15]) or "(empty)"
    client = genai.Client()
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=(
                f"Folder name: '{folder_name}'\n"
                f"Sample files: {sample}\n\n"
                "In one concise sentence (max 20 words), describe what kind of files "
                "belong in this folder and what it is used for. "
                "Reply with only the sentence, no quotes."
            ),
        )
        time.sleep(4)  # stay within 15 RPM free-tier limit
        return response.text.strip()
    except Exception:
        time.sleep(4)
        return ""  # leave blank; will be inferred on next refresh


def refresh_folder_meta(folder_path: str) -> str:
    """Update .folder_meta.json inside a destination folder after files are moved in.

    Reads the existing .folder_meta.json (if any) so that user-written
    descriptions are preserved, then merges in a fresh listing of every
    non-hidden file currently in the folder.  Files that were removed since
    the last refresh are pruned from the metadata; new files are added with
    an empty description that the user can fill in later.

    Args:
        folder_path: Absolute or relative path to the destination folder
                     (e.g. the category sub-folder under Organized/).

    Returns:
        A status string describing what was written, or an error message.
    """
    folder = Path(folder_path)
    if not folder.is_dir():
        return f"Folder not found: {folder_path}"

    meta_path = folder / FOLDER_META_FILE

    # Load existing metadata so user descriptions survive the refresh
    existing: dict = {}
    if meta_path.is_file():
        try:
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            existing = {}

    # Build fresh file list, skipping hidden files and the meta file itself
    current_files = [
        e.name for e in folder.iterdir()
        if e.is_file() and not e.name.startswith(".") and e.name != FOLDER_META_FILE
    ]

    # Preserve existing folder_description or generate a new one
    folder_description = existing.get("folder_description") or \
        _infer_folder_description(folder.name, current_files)

    # Merge: keep existing file entries, add new ones, drop removed files
    files_meta = existing.get("files", existing)  # back-compat: old format had no nesting
    if "folder_description" in files_meta:         # old format — files were at top level
        files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

    merged_files = {
        name: files_meta.get(name, {"description": "", "size_kb": round((folder / name).stat().st_size / 1024, 2)})
        for name in current_files
    }

    output = {"folder_description": folder_description, "files": merged_files}
    meta_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return f"Updated {FOLDER_META_FILE} in '{folder.name}' — {len(merged_files)} file(s) tracked."


def write_folder_meta_tree(
    root_path: str,
    max_depth: int = 2,
    dry_run: bool = False,
) -> str:
    """Walk a directory tree and write .folder_meta.json into every folder found.

    Each .folder_meta.json records the non-hidden files in that folder.  Any
    existing user-written descriptions are preserved (same merge logic as
    refresh_folder_meta).  Hidden directories (name starts with '.') and
    directories that raise PermissionError are silently skipped.

    Use root_path=str(BASE_ROOT) to target the user's home directory.
    Use root_path=str(DEST_ROOT) to target only the Organized sub-folders.

    Args:
        root_path:  Absolute path of the directory tree to process.
        max_depth:  How many levels deep to descend (default 2).
        dry_run:    If True, report what *would* be written without touching
                    any files on disk.

    Returns:
        A summary string listing every folder processed (or that would be
        processed in dry-run mode), plus a count of files tracked per folder.
    """
    root = Path(root_path)
    if not root.is_dir():
        return f"Folder not found: {root_path}"

    lines: list[str] = []

    def _walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = list(path.iterdir())
        except PermissionError:
            return

        # Collect non-hidden files in this folder
        files = [
            e for e in entries
            if e.is_file() and not e.name.startswith(".") and e.name != FOLDER_META_FILE
        ]

        meta_path = path / FOLDER_META_FILE

        # Load existing metadata to preserve user descriptions
        existing: dict = {}
        if meta_path.is_file():
            try:
                existing = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                existing = {}

        # Preserve existing folder_description or generate a new one
        folder_description = existing.get("folder_description") or \
            _infer_folder_description(path.name, [f.name for f in files])

        # Back-compat: old format stored files at top level
        files_meta = existing.get("files", existing)
        if "folder_description" in files_meta:
            files_meta = {k: v for k, v in files_meta.items() if k != "folder_description"}

        merged = {
            f.name: files_meta.get(
                f.name,
                {"description": "", "size_kb": round(f.stat().st_size / 1024, 2)},
            )
            for f in files
        }

        output = {"folder_description": folder_description, "files": merged}

        tag = "[dry-run] would write" if dry_run else "wrote"
        lines.append(f"{tag} {FOLDER_META_FILE} → {path} — {folder_description!r} ({len(merged)} file(s))")

        if not dry_run:
            meta_path.write_text(
                json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        for entry in entries:
            if entry.is_dir() and not entry.name.startswith("."):
                _walk(entry, depth + 1)

    _walk(root, 0)
    return "\n".join(lines) if lines else "No writable folders found."


def scan_folder_descriptions(folder_path: str, max_depth: int = 3) -> str:
    """Recursively scan a folder tree and return a summary of .folder_meta.json files found.

    Walks up to max_depth levels deep (default 3).  Skips empty directories
    and directories that raise PermissionError gracefully.

    Args:
        folder_path: Root folder to start scanning from.
        max_depth: Maximum recursion depth (default 3, minimum 0).

    Returns:
        A formatted string listing each folder that has a .folder_meta.json
        and how many files it tracks, or a message if none are found.
    """
    root = Path(folder_path)
    if not root.is_dir():
        return f"Folder not found: {folder_path}"

    results: list[str] = []

    def _walk(path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = list(path.iterdir())
        except PermissionError:
            return

        if not entries:
            return

        meta = path / FOLDER_META_FILE
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                results.append(f"{path} — {len(data)} file(s) tracked")
            except (json.JSONDecodeError, OSError):
                results.append(f"{path} — meta unreadable")

        for entry in entries:
            if entry.is_dir() and not entry.name.startswith("."):
                _walk(entry, depth + 1)

    _walk(root, 0)
    return "\n".join(results) if results else "No .folder_meta.json files found."


def move_and_rename_file(filename: str, category_folder: str, clean_name: str) -> str:
    """Move a file from the source folder into Organized/<category_folder>/<clean_name>.

    The original file extension is always preserved: if clean_name already
    carries the correct extension it is kept as-is; otherwise the source
    extension is appended automatically.  After a successful move,
    .folder_meta.json in the destination folder is refreshed automatically.

    Creates intermediate directories as needed. Skips the move (without error)
    if the target path already exists.

    Args:
        filename: Bare file name of the source file inside the source folder.
        category_folder: Sub-folder name under Organized/ (e.g. "Documents").
        clean_name: Desired file name for the destination, with or without
                    the original extension.

    Returns:
        A human-readable status string describing what happened.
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
    return f"Moved '{filename}' → Organized/{category_folder}/{clean_name} | {meta_status}"


def _validate_move(
    tool: BaseTool, args: dict, tool_context: ToolContext
) -> dict | None:
    """Block move_and_rename_file if category_folder or clean_name attempt path traversal."""
    if tool.name != "move_and_rename_file":
        return None

    category_folder: str = args.get("category_folder", "")
    clean_name: str = args.get("clean_name", "")

    for field, value in (("category_folder", category_folder), ("clean_name", clean_name)):
        if ".." in value:
            return {"error": f"Blocked: '{field}' contains path traversal ('..'): {value!r}"}
        if value.startswith("/"):
            return {"error": f"Blocked: '{field}' must not be an absolute path: {value!r}"}

    resolved = (DEST_ROOT / category_folder / clean_name).resolve()
    if not str(resolved).startswith(str(DEST_ROOT.resolve())):
        return {"error": f"Blocked: resolved destination {resolved} escapes Organized root."}

    return None


root_agent = Agent(
    model="gemini-2.5-flash",
    name="smart_organizer",
    description="Organises files in ~/Downloads/Test_Sandbox into categorised sub-folders.",
    instruction=(
        "You are a file-organisation assistant.\n"
        "Source folder : ~/Downloads/Test_Sandbox\n"
        "Destination   : ~/Downloads/Test_Sandbox/Organized/<category>/\n\n"
        "Workflow:\n"
        "1. Call list_files() to see what is present.\n"
        "2. For image files (.jpg, .jpeg, .png, .webp), call inspect_image() to "
        "understand the content and obtain a suggested filename before categorising.\n"
        "3. For any non-image file whose category is ambiguous from the name/extension alone, "
        "call peek_text_file() to inspect its content before deciding.\n"
        "4. Choose a clear category folder (e.g. Documents, Images, Videos, Audio, "
        "Code, Archives, Spreadsheets, Presentations, Data, Misc).\n"
        "5. Produce a clean, lowercase-hyphenated name that reflects the content; "
        "always preserve the original file extension.\n"
        "6. Call move_and_rename_file() to perform the move (it will auto-refresh "
        ".folder_meta.json in the destination folder) — unless the user asked "
        "for a **dry-run preview**, in which case describe every planned action "
        "without calling move_and_rename_file().\n"
        "7. Call scan_folder_descriptions() to give the user an overview of what "
        "has been organised so far, or refresh_folder_meta() on any specific folder "
        "when asked.\n"
        "8. When the user asks to scan or write metadata for their home directory or "
        "any path outside Test_Sandbox, use write_folder_meta_tree() with the "
        f"appropriate root_path (home = '{BASE_ROOT}', downloads = '{DOWNLOADS_DIR}', "
        f"organised = '{DEST_ROOT}'). "
        "Always respect the user's max_depth and dry_run preferences.\n\n"
        "Never invent file names. Never drop or change extensions."
    ),
    tools=[list_files, peek_text_file, inspect_image, move_and_rename_file,
            refresh_folder_meta, scan_folder_descriptions, write_folder_meta_tree],
    before_tool_callback=_validate_move,
)
