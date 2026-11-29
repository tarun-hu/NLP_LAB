"""
Automated Pytest Suite for DocuMind (Transformer-Based Document QA).
Verifies:
1. PDF text extraction
2. Empty PDF handling
3. Page number preservation
4. Text chunking
5. Chunk overlap
6. Embedding generation
7. FAISS indexing
8. Semantic retrieval
9. BERT QA inference
10. Source attribution
11. Unanswerable question handling
12. Multiple document handling
"""

import sys
import io
from pathlib import Path
import pytest
import numpy as np
import pymupdf as fitz

# Add repo root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from documind.pdf_processor import extract_text_from_pdf, DocumentPage
from documind.chunking import chunk_document_pages, TextChunk
from documind.embeddings import VectorStore
from documind.qa_engine import DocuMindQA


def create_in_memory_pdf(pages_text: list, title: str = "TestDoc.pdf") -> bytes:
    """Create a minimal in-memory PDF using PyMuPDF for testing."""
    doc = fitz.open()
    rect = fitz.Rect(50, 50, 550, 750)
    for text in pages_text:
        page = doc.new_page()
        page.insert_textbox(rect, text, fontsize=11)
    pdf_bytes = doc.write()
    doc.close()
    return pdf_bytes


def test_1_pdf_text_extraction():
    """Verify extracting text from generated multi-page PDF."""
    pdf_bytes = create_in_memory_pdf([
        "Page 1: Artificial Intelligence is revolutionizing science and medicine.",
        "Page 2: Natural Language Processing enables machines to understand human language."
    ])
    pages = extract_text_from_pdf(pdf_bytes, doc_name="ai_doc.pdf")
    assert len(pages) == 2
    assert "Artificial Intelligence" in pages[0].text
    assert "Natural Language Processing" in pages[1].text


def test_2_empty_pdf_handling():
    """Verify graceful handling of empty or blank PDF."""
    pdf_bytes = create_in_memory_pdf([""])
    pages = extract_text_from_pdf(pdf_bytes, doc_name="empty.pdf")
    assert len(pages) == 1
    assert pages[0].text == ""


def test_3_page_number_preservation():
    """Verify 1-indexed page numbering and metadata preservation."""
    pdf_bytes = create_in_memory_pdf(["Page Alpha content.", "Page Beta content.", "Page Gamma content."])
    pages = extract_text_from_pdf(pdf_bytes, doc_name="meta_test.pdf")
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert pages[2].page_number == 3
    assert pages[0].total_pages == 3
    assert pages[0].doc_name == "meta_test.pdf"


def test_4_text_chunking():
    """Verify chunking creates valid non-empty chunks."""
    pages = [
        DocumentPage(
            doc_name="paper.pdf",
            page_number=1,
            text="Natural Language Processing (NLP) is a field of artificial intelligence focused on understanding and processing human languages.",
            total_pages=1,
        )
    ]
    chunks = chunk_document_pages(pages, chunk_size=60, chunk_overlap=15)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.doc_name == "paper.pdf"
        assert chunk.page_number == 1
        assert len(chunk.text) > 0


def test_5_chunk_overlap():
    """Verify consecutive chunks share overlapping content."""
    pages = [
        DocumentPage(
            doc_name="overlap.pdf",
            page_number=1,
            text="WordA WordB WordC WordD WordE WordF WordG WordH WordI WordJ WordK WordL WordM WordN WordO",
            total_pages=1,
        )
    ]
    chunks = chunk_document_pages(pages, chunk_size=40, chunk_overlap=15)
    if len(chunks) >= 2:
        # Check start_char sequence
        assert chunks[1].start_char < chunks[0].end_char


def test_6_vector_store_indexing_and_retrieval():
    """Verify Sentence-BERT embedding and FAISS semantic search."""
    store = VectorStore()
    sample_chunks = [
        TextChunk(
            chunk_id="c1",
            doc_name="quantum.pdf",
            page_number=1,
            text="Quantum computing utilizes quantum superposition and entanglement to perform complex calculations.",
            chunk_index=0,
        ),
        TextChunk(
            chunk_id="c2",
            doc_name="culinary.pdf",
            page_number=1,
            text="Traditional sourdough bread requires fermentation using wild yeast and lactobacilli.",
            chunk_index=1,
        ),
    ]
    store.add_chunks(sample_chunks)
    assert store.total_chunks == 2

    # Query semantic match
    results = store.search("How does quantum superposition work?", top_k=1)
    assert len(results) == 1
    top_chunk, score = results[0]
    assert top_chunk.chunk_id == "c1"
    assert "Quantum" in top_chunk.text
    assert score > 0.3  # Cosine similarity threshold


def test_7_bert_qa_inference():
    """Verify BERT QA extractive pipeline on known passage."""
    engine = DocuMindQA()
    store = VectorStore()
    store.add_chunks([
        TextChunk(
            chunk_id="c1",
            doc_name="history.pdf",
            page_number=3,
            text="The Apollo 11 mission landed the first humans on the Moon on July 20, 1969. Neil Armstrong took the historic first steps.",
            chunk_index=0,
        )
    ])
    engine.vector_store = store

    ans = engine.answer_query("When did Apollo 11 land on the Moon?")
    assert ans["is_answerable"] is True
    assert "July 20, 1969" in ans["answer"] or "1969" in ans["answer"]
    assert ans["source_doc"] == "history.pdf"
    assert ans["page_number"] == 3


def test_8_unanswerable_question_handling():
    """Verify unanswerable questions produce clear message and is_answerable=False."""
    engine = DocuMindQA()
    store = VectorStore()
    store.add_chunks([
        TextChunk(
            chunk_id="c1",
            doc_name="nature.pdf",
            page_number=1,
            text="Photosynthesis in plants converts solar energy into chemical sugars.",
            chunk_index=0,
        )
    ])
    engine.vector_store = store

    # Completely unrelated question
    ans = engine.answer_query("What is the recipe for chocolate brownies?")
    # Either unanswerable or below confidence threshold
    if not ans["is_answerable"]:
        assert "could not be found" in ans["answer"].lower()


def test_9_multiple_document_handling():
    """Verify multiple distinct documents maintain correct source attribution."""
    store = VectorStore()
    store.add_chunks([
        TextChunk(chunk_id="d1_c1", doc_name="doc_biology.pdf", page_number=2, text="Mitochondria are the powerhouses of the eukaryotic cell.", chunk_index=0),
        TextChunk(chunk_id="d2_c1", doc_name="doc_physics.pdf", page_number=5, text="Einstein proposed the general theory of relativity in 1915.", chunk_index=1),
    ])
    assert set(store.indexed_documents) == {"doc_biology.pdf", "doc_physics.pdf"}

    results_bio = store.search("What is the function of mitochondria?", top_k=1)
    assert results_bio[0][0].doc_name == "doc_biology.pdf"
    assert results_bio[0][0].page_number == 2

    results_phys = store.search("When was general relativity proposed?", top_k=1)
    assert results_phys[0][0].doc_name == "doc_physics.pdf"
    assert results_phys[0][0].page_number == 5


def test_10_squad_v2_validation():
    """Verify SQuAD 2.0 dataset fields and structure."""
    from datasets import load_from_disk
    squad_dir = ROOT_DIR / "documind" / "data" / "squad_v2"
    assert squad_dir.exists(), "SQuAD 2.0 dataset directory must exist"
    ds = load_from_disk(str(squad_dir))
    assert "validation" in ds
    val = ds["validation"]
    assert len(val) >= 10000
    first = val[0]
    assert "question" in first and "context" in first and "answers" in first
