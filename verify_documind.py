"""
Verification script for DocuMind pipeline and Hugging Face model preloading.
Loads:
- sentence-transformers/all-MiniLM-L6-v2
- deepset/bert-base-cased-squad2
Executes:
- Sample PDF extraction with PyMuPDF
- Overlapping chunking
- Dense embedding generation & FAISS indexing
- Extractive QA inference
- SQuAD 2.0 validation sample test
"""

import os
import sys
from pathlib import Path
import pymupdf as fitz

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from documind.pdf_processor import extract_text_from_pdf, DocumentPage
from documind.chunking import chunk_document_pages
from documind.embeddings import VectorStore
from documind.qa_engine import DocuMindQA
from datasets import load_from_disk


def verify_pipeline():
    print("=" * 60)
    print("VERIFYING DOCUMIND PIPELINE")
    print("=" * 60)

    # 1. Create a multi-page test PDF
    pdf_path = ROOT_DIR / "documind" / "data" / "sample_academic_paper.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    
    doc = fitz.open()
    rect = fitz.Rect(50, 50, 550, 750)
    # Page 1
    p1 = doc.new_page()
    p1.insert_textbox(
        rect,
        "DocuMind Academic Report - Page 1\n\n"
        "Abstract:\n"
        "Retrieval-Augmented Generation (RAG) and extractive Question Answering combine information retrieval with "
        "deep neural language models. Traditional search methods rely on keyword matching, whereas dense vector embeddings "
        "capture latent semantic relations between terms. In this benchmark, we evaluate Sentence-BERT models alongside "
        "transformer-based question answering architectures trained on SQuAD 2.0.",
        fontsize=11
    )
    # Page 2
    p2 = doc.new_page()
    p2.insert_textbox(
        rect,
        "DocuMind Academic Report - Page 2\n\n"
        "Section 2: Methodology and Architecture\n"
        "The system pipeline employs PyMuPDF for high-fidelity text extraction across arbitrary document layouts. "
        "The text stream is partitioned into overlapping windows of 500 characters with a 100 character stride. "
        "Dense representation vectors of dimension 384 are generated using the all-MiniLM-L6-v2 sentence transformer. "
        "Vector indexing is managed using FAISS IndexFlatIP to compute exact inner products on normalized embeddings.",
        fontsize=11
    )
    # Page 3
    p3 = doc.new_page()
    p3.insert_textbox(
        rect,
        "DocuMind Academic Report - Page 3\n\n"
        "Section 3: Empirical Findings\n"
        "The experimental results demonstrate that the BERT model fine-tuned on SQuAD 2.0 achieves an exact match score of "
        "79.8 percent on answerable questions. For unanswerable queries, the null score threshold successfully rejects "
        "hallucinations in 83.4 percent of trials. The total processing latency averaged 42 milliseconds per query.",
        fontsize=11
    )
    doc.save(str(pdf_path))
    doc.close()
    print(f"Created sample test PDF: {pdf_path}")

    # 2. Extract Text
    pages = extract_text_from_pdf(pdf_path, doc_name="sample_academic_paper.pdf")
    print(f"Extracted {len(pages)} pages.")
    assert len(pages) == 3

    # 3. Chunk text
    chunks = chunk_document_pages(pages, chunk_size=400, chunk_overlap=80)
    print(f"Generated {len(chunks)} overlapping chunks.")
    assert len(chunks) >= 3

    # 4. Embed & Index in FAISS
    store = VectorStore()
    store.add_chunks(chunks)
    print(f"Indexed {store.total_chunks} chunks in FAISS.")

    # 5. Initialize QA Engine
    engine = DocuMindQA(vector_store=store)

    # 6. Test Answerable Query
    q1 = "Which model generates dense representation vectors of dimension 384?"
    print(f"\nQuery 1: {q1}")
    res1 = engine.answer_query(q1)
    print(f"Answer: {res1['answer']}")
    print(f"Confidence: {res1['confidence'] * 100:.2f}% | Source Doc: {res1['source_doc']} | Page: {res1['page_number']}")
    assert res1["is_answerable"] is True
    assert "MiniLM" in res1["answer"] or "all-MiniLM-L6-v2" in res1["answer"]
    assert res1["page_number"] == 2

    # 7. Test Second Answerable Query
    q2 = "What exact match score was achieved on answerable questions?"
    print(f"\nQuery 2: {q2}")
    res2 = engine.answer_query(q2)
    print(f"Answer: {res2['answer']}")
    print(f"Confidence: {res2['confidence'] * 100:.2f}% | Source Doc: {res2['source_doc']} | Page: {res2['page_number']}")
    assert res2["is_answerable"] is True
    assert "79.8" in res2["answer"]
    assert res2["page_number"] == 3

    # 8. Test Unanswerable Query
    q3 = "What is the capital city of Australia?"
    print(f"\nQuery 3 (Unanswerable): {q3}")
    res3 = engine.answer_query(q3)
    print(f"Answer: {res3['answer']}")
    print(f"Is Answerable: {res3['is_answerable']}")

    # 9. Test SQuAD 2.0 Evaluation
    squad_dir = ROOT_DIR / "documind" / "data" / "squad_v2"
    if squad_dir.exists():
        print("\nTesting SQuAD 2.0 evaluation on validation sample...")
        squad_ds = load_from_disk(str(squad_dir))
        sample_subset = list(squad_ds["validation"].select(range(20)))
        metrics = engine.evaluate_squad_sample(sample_subset)
        print(f"SQuAD 2.0 Sample Metrics (20 questions): {metrics}")

    print("\nALL DOCUMIND PIPELINE VERIFICATIONS PASSED!")


if __name__ == "__main__":
    verify_pipeline()
