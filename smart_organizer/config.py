"""config.py — all path constants and file-type sets for smart_organizer."""

from pathlib import Path

BASE_ROOT     = Path.home()
DOWNLOADS_DIR = BASE_ROOT / "Downloads"
SOURCE        = DOWNLOADS_DIR
DEST_ROOT     = BASE_ROOT / "Desktop"

FOLDER_META_FILE  = ".folder_meta.json"
FOLDER_INDEX_FILE = BASE_ROOT / ".smart_organizer_index.json"
MOVE_LOG_FILE     = BASE_ROOT / ".smart_organizer_moves.json"

META_SEARCH_ROOTS = [
    BASE_ROOT / "Desktop",
    BASE_ROOT / "Documents",
]

EMBED_MODEL = "models/gemini-embedding-001"
GEN_MODEL   = "gemini-2.5-flash"

SKIP_SUFFIXES  = {".crdownload", ".tmp"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
MIME_MAP       = {
    ".jpg":  "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png":  "image/png",
    ".webp": "image/webp",
}
TEXT_SUFFIXES = {
    ".txt", ".md", ".csv", ".json", ".xml", ".yaml", ".yml",
    ".py", ".js", ".ts", ".html", ".css", ".sh", ".log", ".ini", ".toml",
}
