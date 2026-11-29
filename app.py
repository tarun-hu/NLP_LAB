"""
NLP_LAB: Unified Multi-Page Streamlit Application.
Houses:
1. Sentiment & Emotion Analyzer (Traditional Non-Transformer NLP)
2. DocuMind (Transformer-Based Document Question Answering)
3. SQuAD 2.0 Benchmark Suite
4. Architectural Comparison & Academic Documentation
"""

import sys
from pathlib import Path
import streamlit as st

# Ensure root directory is on sys.path
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# Page configuration
st.set_page_config(
    page_title="NLP_LAB | Dual NLP Suite",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Dark Theme CSS
st.markdown(
    """
    <style>
    /* Dark Theme Custom Enhancements */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    .metric-card {
        background: #1e293b;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
    }
    .project-header {
        background: linear-gradient(135deg, #1e1e38 0%, #0f172a 100%);
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #3b82f6;
        margin-bottom: 24px;
    }
    .sidebar-title {
        color: #60a5fa;
        font-weight: 700;
        font-size: 1.4rem;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_home():
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1e1b4b 0%, #0f172a 100%); padding: 32px; border-radius: 14px; border: 1px solid #4338ca; margin-bottom: 24px;">
            <h1 style="color: #818cf8; font-size: 2.8rem; margin: 0;">🔬 NLP_LAB</h1>
            <p style="color: #c7d2fe; font-size: 1.2rem; margin: 8px 0 0 0;">
                Comprehensive Academic Natural Language Processing Suite: Traditional vs. Transformer NLP
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🌟 Project Architecture & Applications")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div style="background: #111827; padding: 24px; border-radius: 12px; border: 1px solid #1f2937; border-top: 5px solid #38bdf8; height: 100%;">
                <h2 style="color: #38bdf8; margin-top: 0;">🎭 Project 1: Sentiment & Emotion Analyzer</h2>
                <h4 style="color: #94a3b8; margin-top: -8px;">Traditional Non-Transformer Machine Learning</h4>
                <p style="color: #cbd5e1; font-size: 0.95rem;">
                    A classical statistical NLP system leveraging count-based vectorization, linguistic lemmatization, and linear classifiers.
                </p>
                <ul style="color: #94a3b8; font-size: 0.9rem; line-height: 1.6;">
                    <li><strong>Dataset:</strong> IMDb Movie Reviews (50,000 real reviews, balanced 50/50).</li>
                    <li><strong>Emotion Source:</strong> dair-ai/emotion (Saravia et al., EMNLP 2018).</li>
                    <li><strong>Preprocessing:</strong> HTML stripping, normalization, tokenization, negation-preserving stop-words, WordNet lemmatization.</li>
                    <li><strong>Feature Extraction:</strong> Bag of Words (BoW) & Sublinear TF-IDF (n-grams 1-2).</li>
                    <li><strong>Models:</strong> Multinomial Naive Bayes, Logistic Regression, Linear SVM (Calibrated).</li>
                    <li><strong>Interpretability:</strong> Informative feature extraction and session history.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div style="background: #111827; padding: 24px; border-radius: 12px; border: 1px solid #1f2937; border-top: 5px solid #34d399; height: 100%;">
                <h2 style="color: #34d399; margin-top: 0;">📑 Project 2: DocuMind</h2>
                <h4 style="color: #94a3b8; margin-top: -8px;">Transformer-Based Document Question Answering</h4>
                <p style="color: #cbd5e1; font-size: 0.95rem;">
                    An end-to-end Retrieval-Augmented extractive Question Answering system operating entirely locally without paid APIs.
                </p>
                <ul style="color: #94a3b8; font-size: 0.9rem; line-height: 1.6;">
                    <li><strong>Document Ingestion:</strong> PyMuPDF (fitz) with metadata & page preservation.</li>
                    <li><strong>Chunking:</strong> Sliding-window overlapping text segmentation.</li>
                    <li><strong>Dense Embeddings:</strong> <code>sentence-transformers/all-MiniLM-L6-v2</code> (384-dim).</li>
                    <li><strong>Vector Store:</strong> FAISS IndexFlatIP (Cosine Similarity).</li>
                    <li><strong>QA Model:</strong> <code>deepset/bert-base-cased-squad2</code> (Fine-tuned BERT).</li>
                    <li><strong>Grounding & Citations:</strong> Exact page number, document name, supporting context, and unanswerability detection.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### 📊 System Status & Metrics Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("IMDb Dataset", "50,000 Records", "Balanced")
    m2.metric("SQuAD 2.0 Validation", "11,873 QA Pairs", "Answerable + Null")
    m3.metric("Embedding Dimension", "384-D", "MiniLM-L6-v2")
    m4.metric("QA Architecture", "BERT-Base Cased", "SQuAD 2.0")


def render_about():
    st.markdown("## ℹ️ Academic Comparative Analysis: Traditional vs. Transformer NLP")
    st.markdown(
        """
        | Dimension | Traditional NLP (Project 1: Sentiment Analyzer) | Transformer NLP (Project 2: DocuMind) |
        | :--- | :--- | :--- |
        | **Representation** | High-dimensional sparse vectors (BoW / TF-IDF) | Low-dimensional dense embeddings (384-D / 768-D) |
        | **Context Sensitivity** | Bag-of-Words loses word order beyond fixed n-grams | Bidirectional self-attention captures full contextual semantics |
        | **Out-of-Vocabulary (OOV)** | Ignored or mapped to `<UNK>` | Handled via WordPiece / Byte-Pair subword tokenization |
        | **Training Resource Footprint** | Extremely fast (seconds on CPU), minimal RAM | Computationally heavy (millions/billions of parameters) |
        | **Inference Latency** | Sub-millisecond per sample | ~10-100 ms per query (CPU/GPU dependent) |
        | **Interpretability** | Transparent linear weights (feature coefficients) | Attention maps / representation geometry (black-box) |
        | **Transfer Learning** | None; fits specifically to dataset vocabulary | Massive pre-training transfer (Sentence-BERT, BERT QA) |
        """
    )


def main():
    st.sidebar.markdown("<div class='sidebar-title'>🔬 NLP_LAB Navigation</div>", unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Select Application / View:",
        [
            "🏠 Home & Overview",
            "🎭 Sentiment & Emotion Analyzer",
            "📑 DocuMind Document QA",
            "ℹ️ Architecture & About",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div style="font-size: 0.85rem; color: #94a3b8;">
            <strong>NLP_LAB Suite v1.0</strong><br>
            Python 3.13 • PyTorch • Transformers • Streamlit • FAISS • PyMuPDF • Scikit-Learn
        </div>
        """,
        unsafe_allow_html=True,
    )

    if page == "🏠 Home & Overview":
        render_home()
    elif page == "🎭 Sentiment & Emotion Analyzer":
        from sentiment_analyzer.app import render_sentiment_page
        render_sentiment_page()
    elif page == "📑 DocuMind Document QA":
        from documind.app import render_documind_page
        render_documind_page()
    elif page == "ℹ️ Architecture & About":
        render_about()


if __name__ == "__main__":
    main()
