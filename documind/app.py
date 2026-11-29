"""
Streamlit Application for DocuMind (Transformer-Based Document QA).
Provides:
- Multi-PDF document upload and processing via PyMuPDF
- Overlapping text chunking with metadata preservation
- Dense embeddings via sentence-transformers/all-MiniLM-L6-v2
- Vector indexing & semantic retrieval via FAISS
- Question Answering via deepset/bert-base-cased-squad2
- Grounded citations (document name, page number, context snippet)
- Unanswerable question detection
- SQuAD 2.0 evaluation benchmarks & testbed
"""

import os
import sys
import io
import time
from pathlib import Path
from typing import Dict, Any, List
import streamlit as st
import pandas as pd
import plotly.express as px

# Ensure NLP_LAB root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from documind.pdf_processor import extract_text_from_pdf, DocumentPage
from documind.chunking import chunk_document_pages, TextChunk
from documind.embeddings import VectorStore
from documind.qa_engine import DocuMindQA
from shared.utils import get_logger

logger = get_logger("DocuMindApp")
DATA_DIR = Path(__file__).resolve().parent / "data" / "squad_v2"


@st.cache_resource
def load_documind_engine():
    """Initialize and cache the DocuMind QA Engine with Sentence-BERT and BERT QA."""
    vector_store = VectorStore()
    engine = DocuMindQA(vector_store=vector_store)
    return engine


def render_documind_page():
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #064e3b 0%, #022c22 100%); padding: 24px; border-radius: 12px; margin-bottom: 24px; border: 1px solid #065f46;">
            <h1 style="color: #34d399; margin: 0; font-size: 2.2rem;">📑 DocuMind</h1>
            <p style="color: #a7f3d0; margin: 8px 0 0 0; font-size: 1.05rem;">
                Transformer-Based Document Question Answering using Sentence-BERT (MiniLM-L6-v2), FAISS Vector Indexing, and BERT QA (bert-base-cased-squad2).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    engine = load_documind_engine()

    # Session State initialization
    if "documind_chat_history" not in st.session_state:
        st.session_state.documind_chat_history = []
    if "uploaded_doc_names" not in st.session_state:
        st.session_state.uploaded_doc_names = set()
    if "document_stats" not in st.session_state:
        st.session_state.document_stats = {}

    tabs = st.tabs(["💬 Document QA Chat", "📁 Document Manager & Index", "📊 SQuAD 2.0 Benchmark Evaluation"])

    # TAB 1: Document QA Chat
    with tabs[0]:
        col_qa, col_settings = st.columns([2.5, 1])

        with col_settings:
            st.markdown("### ⚙️ QA Settings")
            top_k = st.slider("Retrieval Top-K Chunks", min_value=1, max_value=8, value=4, help="Number of semantic chunks retrieved by FAISS.")
            confidence_threshold = st.slider("Confidence Threshold", min_value=0.01, max_value=0.50, value=0.08, step=0.01, help="Below this threshold, answers are marked unanswerable.")
            engine.confidence_threshold = confidence_threshold

            st.markdown("---")
            st.markdown("### 📊 Index Overview")
            st.metric("Total Indexed Chunks", engine.vector_store.total_chunks)
            st.metric("Active Documents", len(engine.vector_store.indexed_documents))

            if engine.vector_store.total_chunks > 0:
                if st.button("🗑️ Clear Vector Index & Chat", type="secondary", use_container_width=True):
                    engine.vector_store.clear()
                    st.session_state.documind_chat_history = []
                    st.session_state.uploaded_doc_names.clear()
                    st.session_state.document_stats.clear()
                    st.success("Vector store index and history reset.")
                    st.rerun()

        with col_qa:
            if engine.vector_store.total_chunks == 0:
                st.info("💡 **Getting Started:** Upload one or more PDF documents in the **Document Manager & Index** tab to start asking questions.")
            
            st.markdown("### ❓ Ask a Question")
            user_question = st.text_input(
                "Enter your question regarding the uploaded PDF documents:",
                placeholder="e.g. What is the methodology proposed in section 3? Or What are the main findings?",
            )

            ask_btn = st.button("🔍 Search & Answer", type="primary", use_container_width=True)

            if ask_btn and user_question.strip():
                if engine.vector_store.total_chunks == 0:
                    st.warning("⚠️ No documents indexed. Please upload a PDF file first.")
                else:
                    with st.spinner("Retrieving relevant passages and running BERT QA inference..."):
                        t_start = time.time()
                        response = engine.answer_query(user_question, top_k=top_k)
                        t_elapsed = time.time() - t_start

                    # Append to chat history
                    st.session_state.documind_chat_history.append({
                        "question": user_question,
                        "response": response,
                        "latency": t_elapsed,
                    })

            # Display Chat History / Answers
            if st.session_state.documind_chat_history:
                st.markdown("### 💡 Answers & Citations")
                for entry in reversed(st.session_state.documind_chat_history):
                    q = entry["question"]
                    res = entry["response"]
                    latency = entry["latency"]

                    st.markdown(f"#### 🙋‍♂️ **Q:** {q}")

                    if res["is_answerable"]:
                        st.markdown(
                            f"""
                            <div style="background: #0f172a; padding: 20px; border-radius: 10px; border-left: 6px solid #10b981; margin-bottom: 12px; border: 1px solid #1e293b;">
                                <span style="color: #94a3b8; font-size: 0.85rem; text-transform: uppercase;">Extracted Answer</span>
                                <h3 style="color: #6ee7b7; margin: 8px 0 12px 0;">"{res['answer']}"</h3>
                                <div style="display: flex; gap: 15px; flex-wrap: wrap; font-size: 0.9rem;">
                                    <span style="background: #1e293b; padding: 4px 10px; border-radius: 6px; color: #38bdf8;">📄 <strong>Doc:</strong> {res['source_doc']}</span>
                                    <span style="background: #1e293b; padding: 4px 10px; border-radius: 6px; color: #a78bfa;">📑 <strong>Page:</strong> {res['page_number']}</span>
                                    <span style="background: #1e293b; padding: 4px 10px; border-radius: 6px; color: #34d399;">🎯 <strong>Confidence:</strong> {res['confidence'] * 100:.1f}%</span>
                                    <span style="background: #1e293b; padding: 4px 10px; border-radius: 6px; color: #fbbf24;">⚡ <strong>Cosine Sim:</strong> {res['similarity_score']:.3f}</span>
                                    <span style="background: #1e293b; padding: 4px 10px; border-radius: 6px; color: #94a3b8;">⏱️ {latency:.2f}s</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        with st.expander(f"📖 View Supporting Context (Page {res['page_number']})"):
                            st.write(res["supporting_context"])

                    else:
                        st.markdown(
                            f"""
                            <div style="background: #0f172a; padding: 20px; border-radius: 10px; border-left: 6px solid #ef4444; margin-bottom: 12px; border: 1px solid #1e293b;">
                                <span style="color: #f87171; font-weight: bold;">⚠️ UNANSWERABLE IN DOCUMENT</span>
                                <p style="color: #cbd5e1; margin: 8px 0 0 0;">
                                    {res['answer']}
                                </p>
                                <span style="font-size: 0.85rem; color: #94a3b8;">Highest candidate score: {res['confidence'] * 100:.1f}% (Threshold: {confidence_threshold * 100:.1f}%)</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                    # Expand candidate answers
                    if res.get("candidate_answers"):
                        with st.expander("🔎 Inspect all candidate retrieved passages"):
                            for i, cand in enumerate(res["candidate_answers"]):
                                st.markdown(
                                    f"**Passage {i+1}** | Doc: `{cand['source_doc']}` (Page {cand['page_number']}) | "
                                    f"Sim: `{cand['similarity_score']:.3f}` | QA Conf: `{cand['confidence'] * 100:.1f}%`"
                                )
                                st.caption(f"Candidate Answer: \"{cand['answer']}\"")
                                st.text(cand["supporting_context"][:200] + "...")
                                st.markdown("---")

    # TAB 2: Document Manager & Index
    with tabs[1]:
        st.markdown("### 📁 Upload & Process PDF Documents")
        uploaded_files = st.file_uploader(
            "Select one or multiple PDF documents:",
            type=["pdf"],
            accept_multiple_files=True,
        )

        chunk_size = st.number_input("Chunk Size (Characters)", min_value=200, max_value=2000, value=600, step=50)
        chunk_overlap = st.number_input("Chunk Overlap (Characters)", min_value=0, max_value=400, value=120, step=20)

        if uploaded_files and st.button("⚡ Process and Index Uploaded PDFs", type="primary"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()

            total_files = len(uploaded_files)
            for idx, file in enumerate(uploaded_files):
                doc_name = file.name
                status_text.text(f"Extracting text from {doc_name} ({idx+1}/{total_files})...")
                
                try:
                    pdf_bytes = file.read()
                    pages = extract_text_from_pdf(pdf_bytes, doc_name=doc_name)
                    
                    status_text.text(f"Chunking {doc_name} ({len(pages)} pages)...")
                    chunks = chunk_document_pages(pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

                    status_text.text(f"Generating Sentence-BERT embeddings & indexing in FAISS ({len(chunks)} chunks)...")
                    engine.vector_store.add_chunks(chunks)

                    st.session_state.uploaded_doc_names.add(doc_name)
                    st.session_state.document_stats[doc_name] = {
                        "pages": len(pages),
                        "chunks": len(chunks),
                        "total_chars": sum(p.char_count for p in pages),
                    }
                except Exception as e:
                    st.error(f"Error processing {doc_name}: {e}")

                progress_bar.progress((idx + 1) / total_files)

            status_text.text("Indexing completed successfully!")
            st.success(f"Successfully indexed {total_files} document(s). Vector store ready for QA.")
            st.rerun()

        st.markdown("---")
        st.markdown("### 📑 Currently Indexed Documents")
        if st.session_state.uploaded_doc_names:
            doc_rows = []
            for d in st.session_state.uploaded_doc_names:
                stats = st.session_state.document_stats.get(d, {})
                doc_rows.append({
                    "Document Name": d,
                    "Total Pages": stats.get("pages", "N/A"),
                    "Total Chunks": stats.get("chunks", "N/A"),
                    "Character Count": f"{stats.get('total_chars', 0):,}",
                })
            st.dataframe(pd.DataFrame(doc_rows), use_container_width=True)
        else:
            st.info("No documents currently indexed.")

    # TAB 3: SQuAD 2.0 Benchmark Evaluation
    with tabs[2]:
        st.markdown("### 📊 SQuAD 2.0 Evaluation & Benchmark Suite")
        st.markdown(
            """
            This section benchmarks the underlying `deepset/bert-base-cased-squad2` QA model against the **SQuAD 2.0** validation dataset.
            SQuAD 2.0 combines answerable questions with 43,498 unanswerable questions designed to test the model's ability to resist hallucinating answers when no evidence exists.
            """
        )

        squad_path = DATA_DIR
        if not squad_path.exists():
            st.warning("⚠️ SQuAD 2.0 dataset not found locally. Run `python download_datasets.py` to download it.")
        else:
            sample_eval_count = st.slider("Select evaluation sample size:", min_value=10, max_value=100, value=25, step=5)
            if st.button("🚀 Run SQuAD 2.0 Evaluation", type="primary"):
                with st.spinner(f"Evaluating {sample_eval_count} SQuAD 2.0 validation questions..."):
                    from datasets import load_from_disk
                    ds = load_from_disk(str(squad_path))
                    val_ds = ds["validation"].select(range(sample_eval_count))
                    eval_results = engine.evaluate_squad_sample(list(val_ds))

                st.success("SQuAD 2.0 Evaluation Completed!")
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                col_m1.metric("Samples Evaluated", eval_results["total_evaluated"])
                col_m2.metric("Exact Match (EM)", f"{eval_results['exact_match']}%")
                col_m3.metric("Token F1 Score", f"{eval_results['f1_score']}%")
                col_m4.metric("Unanswerable Acc", f"{eval_results['unanswerable_accuracy']}%")

                st.markdown(
                    f"""
                    - **Answerable questions:** {eval_results['answerable_count']}
                    - **Unanswerable questions:** {eval_results['unanswerable_count']}
                    - **Exact Match:** Fraction of predicted spans that strictly matched the ground truth answer.
                    - **F1 Score:** Harmonic mean of precision and recall over word tokens.
                    """
                )


if __name__ == "__main__":
    st.set_page_config(page_title="DocuMind QA", page_icon="📑", layout="wide")
    render_documind_page()
