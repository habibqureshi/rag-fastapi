"""
Document loader -- extracts text from uploaded files and raw content.

Supported formats: PDF, DOCX, TXT, Markdown, CSV.
Returns LangChain Document objects ready for splitting.
"""

import io
from pathlib import Path

from fastapi import UploadFile
from langchain_core.documents import Document

from custom_logger import get_logger_no_request

logger = get_logger_no_request(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md", ".csv"}


def _extract_pdf(content: bytes) -> str:
    from PyPDF2 import PdfReader

    reader = PdfReader(io.BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _extract_docx(content: bytes) -> str:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(content))
    return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract_text(content: bytes) -> str:
    return content.decode("utf-8", errors="replace")


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".doc": _extract_docx,
    ".txt": _extract_text,
    ".md": _extract_text,
    ".csv": _extract_text,
}


async def load_upload_file(file: UploadFile) -> Document:
    """Read an uploaded file, extract text, and return a LangChain Document."""
    filename = file.filename or "unknown"
    ext = Path(filename).suffix.lower()
    try:
        if ext not in _EXTRACTORS:
            raise ValueError(
                f"Unsupported file type: {ext}. "
                f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )

        content_bytes = await file.read()
        if not content_bytes:
            raise ValueError("Uploaded file is empty")

        text = _EXTRACTORS[ext](content_bytes)
        if not text.strip():
            raise ValueError(f"No text could be extracted from {filename}")

        logger.info("load_upload_file extracted %d chars from '%s'", len(text), filename)
        return Document(page_content=text, metadata={"source": filename})
    except ValueError:
        raise
    except Exception as e:
        logger.exception("load_upload_file failed filename=%s: %s", filename, e)
        raise


def load_text_content(text: str, source: str = "api") -> Document:
    """Wrap raw text content into a LangChain Document."""
    return Document(page_content=text, metadata={"source": source})
