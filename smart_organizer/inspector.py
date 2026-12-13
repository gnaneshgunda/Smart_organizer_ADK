"""inspector.py — extract a text description from any supported file type."""

from pathlib import Path

from google import genai
from google.genai import types

from .config import GEN_MODEL, IMAGE_SUFFIXES, MIME_MAP, TEXT_SUFFIXES


def inspect_file(src: Path) -> str:
    """Return a content description string for a file.

    Dispatch table:
      - Images (.jpg/.jpeg/.png/.webp) → Gemini vision one-sentence summary
      - PDF                            → first-page text via pypdf (up to 600 chars)
      - PowerPoint (.pptx/.ppt)        → text from first 5 slides via python-pptx
      - Word (.docx/.doc)              → first 8 paragraphs via python-docx
      - Text/code                      → raw UTF-8 read (up to 600 chars)
      - Anything else                  → filename + extension notice

    Args:
        src: Absolute Path to the file.

    Returns:
        String description of the file content.
    """
    ext = src.suffix.lower()

    if ext in IMAGE_SUFFIXES:
        return _inspect_image(src, ext)

    if ext == ".pdf":
        return _inspect_pdf(src)

    if ext in {".pptx", ".ppt"}:
        return _inspect_pptx(src)

    if ext in {".docx", ".doc"}:
        return _inspect_docx(src)

    if ext in TEXT_SUFFIXES:
        try:
            return src.read_text(encoding="utf-8", errors="replace")[:600]
        except Exception:
            return f"Text file: {src.name}"

    return f"File '{src.name}' with extension '{ext}'"


# ── private helpers ───────────────────────────────────────────────────────────

def _inspect_image(src: Path, ext: str) -> str:
    try:
        client = genai.Client()
        response = client.models.generate_content(
            model=GEN_MODEL,
            contents=[
                "In one sentence describe what this image shows and what it is used for.",
                types.Part.from_bytes(data=src.read_bytes(), mime_type=MIME_MAP[ext]),
            ],
        )
        return response.text.strip()
    except Exception:
        return f"Image file: {src.name}"


def _inspect_pdf(src: Path) -> str:
    try:
        from pypdf import PdfReader  # type: ignore
        text = PdfReader(str(src)).pages[0].extract_text() or ""
        return text[:600] if text else f"PDF file: {src.name}"
    except Exception:
        return f"PDF file: {src.name}"


def _inspect_pptx(src: Path) -> str:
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


def _inspect_docx(src: Path) -> str:
    try:
        from docx import Document  # type: ignore
        doc = Document(str(src))
        return " ".join(p.text for p in doc.paragraphs[:8] if p.text.strip())[:600]
    except ImportError:
        return f"Word document: {src.name}"
    except Exception:
        return f"Word document: {src.name}"
