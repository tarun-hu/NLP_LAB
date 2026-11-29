"""
Text Chunking Module for DocuMind.
Splits extracted document pages into overlapping text chunks while
preserving page numbers, document attribution, and chunk offsets.
"""

import re
from typing import List, Dict, Any
from documind.pdf_processor import DocumentPage
from shared.utils import get_logger

logger = get_logger("Chunking")


class TextChunk:
    """Represents an overlapping text chunk with metadata."""
    def __init__(
        self,
        chunk_id: str,
        doc_name: str,
        page_number: int,
        text: str,
        chunk_index: int,
        start_char: int = 0,
        end_char: int = 0,
    ):
        self.chunk_id = chunk_id
        self.doc_name = doc_name
        self.page_number = page_number
        self.text = text
        self.chunk_index = chunk_index
        self.start_char = start_char
        self.end_char = end_char

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_name": self.doc_name,
            "page_number": self.page_number,
            "text": self.text,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "char_count": len(self.text),
        }


def chunk_document_pages(
    pages: List[DocumentPage],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    min_chunk_length: int = 20,
) -> List[TextChunk]:
    """
    Chunk document pages with sliding window overlap.
    Maintains document metadata and page attribution.

    Args:
        pages: List of DocumentPage objects.
        chunk_size: Target character length per chunk.
        chunk_overlap: Overlap in characters between consecutive chunks.
        min_chunk_length: Discard chunks shorter than this threshold.

    Returns:
        List of TextChunk objects.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})")

    chunks: List[TextChunk] = []
    global_chunk_idx = 0

    for page in pages:
        text = page.text
        if not text or len(text.strip()) < min_chunk_length:
            continue

        step = chunk_size - chunk_overlap
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)
            
            # Snap to word boundary if not at the very end
            if end < text_len:
                space_pos = text.rfind(" ", start, end)
                if space_pos > start + int(chunk_size * 0.6):
                    end = space_pos

            chunk_content = text[start:end].strip()
            if len(chunk_content) >= min_chunk_length:
                chunk_id = f"{page.doc_name}_p{page.page_number}_c{global_chunk_idx}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_name=page.doc_name,
                        page_number=page.page_number,
                        text=chunk_content,
                        chunk_index=global_chunk_idx,
                        start_char=start,
                        end_char=end,
                    )
                )
                global_chunk_idx += 1

            if end >= text_len:
                break
            start += step

    logger.info(f"Generated {len(chunks)} chunks across {len(pages)} pages.")
    return chunks
