import os
import shutil
from pathlib import Path

from google import genai
from google.genai import types
from google.adk.agents import Agent
from google.adk.tools import BaseTool
from google.adk.tools.tool_context import ToolContext

SOURCE = Path.home() / "Downloads" / "Test_Sandbox"
DEST_ROOT = SOURCE / "Organized"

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


def move_and_rename_file(filename: str, category_folder: str, clean_name: str) -> str:
    """Move a file from the source folder into Organized/<category_folder>/<clean_name>.

    The original file extension is always preserved: if clean_name already
    carries the correct extension it is kept as-is; otherwise the source
    extension is appended automatically.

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
    return f"Moved '{filename}' → Organized/{category_folder}/{clean_name}"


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
        "6. Call move_and_rename_file() to perform the move — unless the user asked "
        "for a **dry-run preview**, in which case describe every planned action "
        "without calling move_and_rename_file().\n\n"
        "Never invent file names. Never drop or change extensions."
    ),
    tools=[list_files, peek_text_file, inspect_image, move_and_rename_file],
    before_tool_callback=_validate_move,
)
