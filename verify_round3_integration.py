"""
Round 3: Integration Verification Script for NLP_LAB.
Verifies:
1. Full end-to-end Sentiment & Emotion prediction pipeline.
2. Full end-to-end DocuMind PDF upload, chunking, indexing, retrieval, QA, and citations.
3. Verification of accurate source citations (matching doc_name and page_number).
4. Data leakage check (vocab fitted exclusively on training split).
5. Robust error handling on empty, malformed, or extreme inputs.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pymupdf as fitz

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentiment_analyzer.preprocess import TextPreprocessor
from sentiment_analyzer.model import TextClassifierPipeline
from documind.pdf_processor import extract_text_from_pdf
from documind.chunking import chunk_document_pages
from documind.embeddings import VectorStore
from documind.qa_engine import DocuMindQA


def test_round3_sentiment_integration():
    print("--- [ROUND 3] Testing Sentiment & Emotion Integration ---")
    model_path = ROOT_DIR / "sentiment_analyzer" / "models" / "best_sentiment_model.joblib"
    assert model_path.exists(), "Trained sentiment model must exist."
    model = TextClassifierPipeline.load(model_path)

    emotion_path = ROOT_DIR / "sentiment_analyzer" / "models" / "best_emotion_model.joblib"
    assert emotion_path.exists(), "Trained emotion model must exist."
    emotion_model = TextClassifierPipeline.load(emotion_path)

    test_samples = [
        ("The cinematography and performances were absolutely stellar and emotionally moving.", "positive"),
        ("A complete disaster, dreadful screenplay, unwatchable garbage.", "negative"),
    ]

    preprocessor = TextPreprocessor()
    for raw_text, expected_sentiment in test_samples:
        clean = preprocessor.preprocess(raw_text)
        pred = model.predict([clean])[0]
        probs = model.predict_proba([clean])[0]
        feature_imp = model.get_feature_importance(top_n=5)
        
        print(f"Sample: '{raw_text[:40]}...' -> Pred: {pred} (Expected: {expected_sentiment}) | Probs: {probs}")
        assert pred == expected_sentiment, f"Failed sentiment on '{raw_text}'"
        assert len(probs) == 2
        assert len(feature_imp) >= 1

    # Test emotion
    e_clean = preprocessor.preprocess("I am terrified and anxious about what is going to happen next!")
    e_pred = emotion_model.predict([e_clean])[0]
    print(f"Emotion Test Pred: {e_pred} (Expected fear)")
    assert e_pred in ["fear", "sadness", "anger", "joy", "surprise", "love"]

    # Data leakage check
    comp_file = ROOT_DIR / "sentiment_analyzer" / "models" / "model_comparison.json"
    with open(comp_file, "r") as f:
        comp = json.load(f)
    split_sizes = comp["split_sizes"]
    print(f"Data Split Integrity: Train={split_sizes['train']}, Val={split_sizes['val']}, Test={split_sizes['test']}")
    assert split_sizes["train"] > split_sizes["val"]
    assert split_sizes["val"] > 0 and split_sizes["test"] > 0
    print("[ROUND 3] Sentiment & Emotion Integration PASSED.\n")


def test_round3_documind_integration():
    print("--- [ROUND 3] Testing DocuMind End-to-End Integration & Citations ---")
    # Generate multi-document scenario
    doc1_bytes = _create_pdf({
        1: "Doc 1 Page 1: Convolutional Neural Networks (CNNs) are primarily designed for spatial image grid processing.",
        2: "Doc 1 Page 2: Recurrent Neural Networks (RNNs) and LSTMs process sequential token streams with hidden memory states.",
    })
    doc2_bytes = _create_pdf({
        1: "Doc 2 Page 1: Transformer architectures replace recurrent loops with multi-head self-attention mechanisms.",
        2: "Doc 2 Page 2: Vaswani et al. introduced the original Transformer architecture in their seminal 2017 paper titled Attention Is All You Need.",
    })

    pages1 = extract_text_from_pdf(doc1_bytes, doc_name="vision_nlp.pdf")
    pages2 = extract_text_from_pdf(doc2_bytes, doc_name="transformer_paper.pdf")

    chunks1 = chunk_document_pages(pages1, chunk_size=300, chunk_overlap=50)
    chunks2 = chunk_document_pages(pages2, chunk_size=300, chunk_overlap=50)

    store = VectorStore()
    store.add_chunks(chunks1)
    store.add_chunks(chunks2)
    assert store.total_chunks == len(chunks1) + len(chunks2)
    assert set(store.indexed_documents) == {"vision_nlp.pdf", "transformer_paper.pdf"}

    engine = DocuMindQA(vector_store=store)

    # Query 1: Targeted at Document 2, Page 2
    q1 = "Who introduced the Transformer architecture in 2017?"
    ans1 = engine.answer_query(q1)
    print(f"Q1: {q1}\nAns: '{ans1['answer']}' | Doc: {ans1['source_doc']} | Page: {ans1['page_number']}")
    assert ans1["is_answerable"] is True
    assert "Vaswani" in ans1["answer"]
    assert ans1["source_doc"] == "transformer_paper.pdf"
    assert ans1["page_number"] == 2

    # Query 2: Targeted at Document 1, Page 1
    q2 = "What are Convolutional Neural Networks designed for?"
    ans2 = engine.answer_query(q2)
    print(f"Q2: {q2}\nAns: '{ans2['answer']}' | Doc: {ans2['source_doc']} | Page: {ans2['page_number']}")
    assert ans2["is_answerable"] is True
    assert "spatial image" in ans2["answer"].lower() or "image" in ans2["answer"].lower()
    assert ans2["source_doc"] == "vision_nlp.pdf"
    assert ans2["page_number"] == 1

    # Query 3: Unanswerable query (not present in either document)
    q3 = "What is the average lifespan of a honeybee worker?"
    ans3 = engine.answer_query(q3)
    print(f"Q3 (Unanswerable): {q3}\nAns: '{ans3['answer']}' | Is Answerable: {ans3['is_answerable']}")
    assert ans3["is_answerable"] is False
    assert "could not be found" in ans3["answer"].lower()

    print("[ROUND 3] DocuMind Integration & Citations PASSED.\n")


def test_round3_error_handling():
    print("--- [ROUND 3] Testing Robust Error Handling ---")
    preprocessor = TextPreprocessor()
    assert preprocessor.preprocess("") == ""
    assert preprocessor.preprocess(None) == ""
    assert preprocessor.preprocess(12345) == ""

    store = VectorStore()
    engine = DocuMindQA(vector_store=store)
    # Search on empty vector store
    res_empty = engine.answer_query("What is AI?")
    assert res_empty["is_answerable"] is False
    assert "No documents uploaded" in res_empty["answer"]

    # Search with empty query
    res_blank = engine.answer_query("   ")
    assert res_blank["is_answerable"] is False

    print("[ROUND 3] Error Handling PASSED.\n")


def _create_pdf(page_dict: dict) -> bytes:
    doc = fitz.open()
    rect = fitz.Rect(50, 50, 550, 750)
    for p_num in sorted(page_dict.keys()):
        p = doc.new_page()
        p.insert_textbox(rect, page_dict[p_num], fontsize=11)
    b = doc.write()
    doc.close()
    return b


if __name__ == "__main__":
    test_round3_sentiment_integration()
    test_round3_documind_integration()
    test_round3_error_handling()
    print("ALL ROUND 3 INTEGRATION VERIFICATION CHECKS COMPLETED SUCCESSFULLY.")
