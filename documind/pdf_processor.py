"""
PDF Processing Module for DocuMind.
Extracts text from PDF documents using PyMuPDF (fitz), preserving page numbers
and document metadata.
"""

import io
from pathlib import Path
from typing import List, Dict, Any, Union
import pymupdf as fitz
from shared.utils import get_logger, clean_text_basic

logger = get_logger("PDFProcessor")


class DocumentPage:
    """Represents an extracted page from a document."""
    def __init__(self, doc_name: str, page_number: int, text: str, total_pages: int):
        self.doc_name = doc_name
        self.page_number = page_number
        self.text = text
        self.total_pages = total_pages
        self.char_count = len(text)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "text": self.text,
            "total_pages": self.total_pages,
            "char_count": self.char_count,
        }


def extract_text_from_pdf(
    source: Union[str, Path, bytes, io.BytesIO],
    doc_name: str = "document.pdf",
    min_page_length: int = 5,
) -> List[DocumentPage]:
    """
    Extract text from a PDF file or bytes, preserving page numbers and metadata.

    Args:
        source: File path (str/Path) or bytes/BytesIO of PDF.
        doc_name: Human-readable name of the document.
        min_page_length: Minimum character length to consider page non-empty.

    Returns:
        List of DocumentPage objects.
    """
    pages: List[DocumentPage] = []

    try:
        if isinstance(source, (str, Path)):
            file_path = Path(source)
            if not file_path.exists():
                raise FileNotFoundError(f"PDF not found at {file_path}")
            doc = fitz.open(file_path)
            doc_name = file_path.name
        elif isinstance(source, bytes):
            doc = fitz.open(stream=source, filetype="pdf")
        elif isinstance(source, io.BytesIO):
            doc = fitz.open(stream=source.getvalue(), filetype="pdf")
        else:
            raise TypeError("Unsupported source type for PDF extraction.")

        total_pages = len(doc)
        if total_pages == 0:
            logger.warning(f"PDF '{doc_name}' contains 0 pages.")
            return []

        for page_idx in range(total_pages):
            page = doc[page_idx]
            page_text = page.get_text("text") or ""
            cleaned = clean_text_basic(page_text)
            
            # Record page even if empty (marked accordingly)
            page_obj = DocumentPage(
                doc_name=doc_name,
                page_number=page_idx + 1,  # 1-indexed
                text=cleaned,
                total_pages=total_pages,
            )
            pages.append(page_obj)

        doc.close()
        non_empty = sum(1 for p in pages if len(p.text) >= min_page_length)
        logger.info(f"Extracted {total_pages} pages from '{doc_name}' ({non_empty} non-empty).")
        return pages

    except Exception as e:
        logger.error(f"Error extracting text from PDF '{doc_name}': {e}")
        raise
