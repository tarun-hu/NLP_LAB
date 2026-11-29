# NLP_LAB: Dual Natural Language Processing Suite

**NLP_LAB** is a comprehensive academic Natural Language Processing repository featuring two distinct applications that contrast classical statistical machine learning techniques against modern transformer architectures:

1. **Sentiment & Emotion Analyzer** — Traditional Non-Transformer NLP using count/frequency feature extraction (Bag of Words, Sublinear TF-IDF), linguistic text preprocessing (tokenization, negation preservation, lemmatization), and linear classifiers (Naive Bayes, Logistic Regression, Linear SVM).
2. **DocuMind** — Transformer-Based Document Question Answering utilizing local Sentence-BERT dense embeddings (`sentence-transformers/all-MiniLM-L6-v2`), FAISS vector similarity indexing, and an extractive question-answering model (`deepset/bert-base-cased-squad2`) with grounding and unanswerability rejection.

---

## 🏛️ Repository Architecture

```
NLP_LAB/
│
├── app.py                         # Unified multi-page Streamlit portal
├── README.md                      # Comprehensive academic documentation
├── requirements.txt               # Locked project dependencies
├── download_datasets.py           # Automated dataset downloader & validator
├── verify_documind.py             # DocuMind verification and preload script
├── verify_round3_integration.py   # Integration verification script
│
├── shared/
│   ├── __init__.py
│   └── utils.py                   # Logging, timing, and text sanitizers
│
├── sentiment_analyzer/
│   ├── __init__.py
│   ├── app.py                     # Standalone Sentiment Analyzer Streamlit app
│   ├── train.py                   # Model training, validation & comparison
│   ├── preprocess.py              # Preprocessing pipeline (lemmatize, negation)
│   ├── model.py                   # Pipeline classes (NB, LogReg, Linear SVM)
│   ├── evaluate.py                # Metric calculators and confusion matrix
│   ├── data/
│   │   ├── IMDb Dataset.csv       # 50,000 real IMDb reviews (Zenodo / Hugging Face)
│   │   └── emotion_dataset.csv    # 20,000 emotion tweets (dair-ai/emotion)
│   └── models/
│       ├── best_sentiment_model.joblib
│       ├── linear_svm_tfidf_model.joblib
│       ├── logistic_regression_tfidf_model.joblib
│       ├── naive_bayes_tfidf_model.joblib
│       ├── naive_bayes_bow_model.joblib
│       ├── best_emotion_model.joblib
│       ├── model_comparison.json
│       └── emotion_metrics.json
│
├── documind/
│   ├── __init__.py
│   ├── app.py                     # Standalone DocuMind Streamlit app
│   ├── pdf_processor.py           # PyMuPDF text extractor with page tracking
│   ├── chunking.py                # Overlapping text chunker with metadata
│   ├── embeddings.py              # SentenceTransformer & FAISS vector store
│   ├── qa_engine.py               # BERT QA engine & SQuAD 2.0 evaluation
│   └── data/
│       ├── sample_academic_paper.pdf
│       └── squad_v2/              # SQuAD 2.0 benchmark splits (142,192 pairs)
│
└── tests/
    ├── __init__.py
    ├── test_app.py                # Application & structural integration tests
    ├── test_sentiment.py          # Sentiment preprocessing, training & metrics tests
    └── test_documind.py           # PDF, chunking, FAISS, and BERT QA tests
```

---

## 🔬 Traditional NLP vs. Transformer NLP: Academic Comparison

| Characteristic | Traditional NLP (Project 1: Sentiment Analyzer) | Transformer NLP (Project 2: DocuMind) |
| :--- | :--- | :--- |
| **Model Type** | Non-Transformer Linear Classifiers (SVM, LogReg, Naive Bayes) | Deep Self-Attention Network (BERT, Sentence-BERT) |
| **Text Representation** | Sparse High-Dimensional Vectors (BoW: 25,000, TF-IDF: 30,000) | Dense Low-Dimensional Continuous Vectors (384-D) |
| **Feature Extraction** | Frequency & n-gram counts ($TF \times IDF$, n-grams 1–2) | Bidirectional contextual embeddings (multi-head attention) |
| **Context Window** | Local n-grams (loses long-range dependency and word order) | Full sequence bidirectional context (up to 384/512 tokens) |
| **Interpretability** | Transparent linear weights (feature coefficients) | Latent attention representations (black-box) |
| **Training Speed** | Fast: ~18–20 seconds on CPU for 34,707 reviews | Computationally demanding (pre-trained on gigabytes of text) |
| **Inference Latency** | Sub-millisecond ($< 1$ ms) per sample | ~20–40 ms per chunk on CPU |
| **Out-of-Vocabulary** | Dropped or mapped to zero features | Subword tokenization (WordPiece / Byte-Pair) |

---

## 📊 Dataset Sources, Attribution & Statistics

### 1. IMDb Movie Reviews Dataset
- **Purpose:** Sentiment classification (Traditional NLP).
- **Primary Source:** Zenodo Record 7928582 (`https://zenodo.org/records/7928582`).
- **Secondary Source:** Hugging Face `stanfordnlp/imdb` (`https://huggingface.co/datasets/stanfordnlp/imdb`).
- **Total Records:** 50,000 reviews (49,582 unique records after deduplication).
- **Label Balance:** Perfectly balanced: 24,884 positive (50.2%), 24,698 negative (49.8%).
- **Split Scheme:** Stratified 70% Train (34,707), 15% Validation (7,437), 15% Test (7,438). Fixed `random_state=42`.

### 2. SQuAD 2.0 (Stanford Question Answering Dataset 2.0)
- **Purpose:** Transformer extractive QA evaluation and unanswerability benchmark.
- **Source:** Hugging Face `rajpurkar/squad_v2` (`load_dataset("rajpurkar/squad_v2")`).
- **Dataset Sizes:**
  - Training Split: 130,319 question-context pairs.
  - Validation Split: 11,873 question-context pairs.
- **Answerability Distribution (Validation Split):**
  - Answerable questions: 5,928 (49.93%)
  - Unanswerable (null) questions: 5,945 (50.07%)

### 3. Emotion Dataset
- **Purpose:** Separate multi-class emotion classification.
- **Source:** `dair-ai/emotion` (Saravia et al., "CARER: Contextualized Affect Representations for Emotion Recognition", EMNLP 2018).
- **Total Records:** 20,000 tweets across 6 distinct emotion categories:
  - Joy: 6,761 (33.8%)
  - Sadness: 5,797 (29.0%)
  - Anger: 2,709 (13.5%)
  - Fear: 2,373 (11.9%)
  - Love: 1,641 (8.2%)
  - Surprise: 719 (3.6%)
- *Note:* The IMDb dataset model and Emotion model are completely separate pipelines. The IMDb model does not predict emotions.

---

## 📈 Actual Model Evaluation Metrics

### Sentiment Analyzer Model Comparison (Held-Out Test Set: 7,438 samples)

All models were evaluated on the held-out test split (15%) without data leakage:

| Model | Feature Type | Val Accuracy | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Training Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM** | Sublinear TF-IDF (1, 2) | **89.66%** | **90.32%** | **0.9006** | **0.9073** | **0.9039** | 19.48s |
| **Logistic Regression** | Sublinear TF-IDF (1, 2) | 89.28% | 90.04% | 0.8928 | 0.9102 | 0.9014 | 18.12s |
| **Multinomial Naive Bayes** | Sublinear TF-IDF (1, 2) | 87.29% | 87.67% | 0.8729 | 0.8819 | 0.8774 | 18.49s |
| **Multinomial Naive Bayes** | Bag of Words (Count) | 86.15% | 86.85% | 0.8615 | 0.8784 | 0.8699 | 17.51s |

**Best Model Selected:** Linear SVM with Sublinear TF-IDF and Calibrated Probability Estimates.

#### Confusion Matrix (Best Model — Linear SVM on Test Set):
```
                Pred: Negative    Pred: Positive
True: Negative       3,331              374
True: Positive         346            3,387
```

### Emotion Classifier Performance (`dair-ai/emotion` Test Set)
- **Architecture:** Logistic Regression with Sublinear TF-IDF (15,000 features, unigram + bigram)
- **Test Accuracy:** **88.48%**
- **Test Macro F1-Score:** **82.09%**

---

## 🚀 Setup & Execution Instructions (Windows)

### 1. Environment Setup
```powershell
# Create Python virtual environment
python -m venv .venv

# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Upgrade pip and install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Automated Dataset Download & Verification
Downloads IMDb from Zenodo/Hugging Face, SQuAD 2.0, and dair-ai/emotion:
```powershell
python download_datasets.py
```

### 3. Model Training & Benchmarking
Trains Naive Bayes (BoW & TF-IDF), Logistic Regression, Linear SVM, and Emotion Classifier:
```powershell
python sentiment_analyzer/train.py
```

### 4. Running the Applications

#### Option A: Run Unified Multi-Page Portal (Recommended)
```powershell
streamlit run app.py
```
Access at: `http://localhost:8501`

#### Option B: Run Sentiment Analyzer Standalone
```powershell
streamlit run sentiment_analyzer/app.py
```
Access at: `http://localhost:8502`

#### Option C: Run DocuMind Standalone
```powershell
streamlit run documind/app.py
```
Access at: `http://localhost:8503`

---

## 🧪 Automated Testing & Verification

Run the entire automated test suite (29 tests across 3 test modules):
```powershell
pytest -v
```

Run test categories individually:
```powershell
# Sentiment Analyzer tests
pytest -v tests/test_sentiment.py

# DocuMind Document QA tests
pytest -v tests/test_documind.py

# Structural and application integration tests
pytest -v tests/test_app.py
```

Run end-to-end integration verification:
```powershell
python verify_round3_integration.py
```

---

## 🔍 Preprocessing & QA Pipeline Details

### Project 1: Sentiment Preprocessing Pipeline
1. **HTML & Tag Stripping:** Regular expression removal of `<br />`, `<p>`, and HTML entities.
2. **Unicode Normalization:** NFKD decomposition to standard ASCII equivalents.
3. **Case Folding:** Lowercasing all characters.
4. **Tokenization:** Word boundary regex `\b[a-z]+(?:'[a-z]+)?\b` preserving contractions.
5. **Stop-word Removal with Negation Preservation:** Standard NLTK English stopwords filtered while strictly retaining negation terms (`not`, `no`, `never`, `hardly`, `scarcely`, `barely`, `neither`, `nor`, `isn't`, `wasn't`, `didn't`, `doesn't`).
6. **WordNet Lemmatization:** Morphological reduction to base dictionary forms.
7. **Feature Matrix:** Sublinear TF-IDF scaling ($1 + \log(TF)$) over unigrams and bigrams.

### Project 2: DocuMind Document QA Pipeline
1. **Document Ingestion:** High-fidelity page extraction with PyMuPDF (`pymupdf`), maintaining page numbers and document names.
2. **Text Chunking:** Overlapping sliding window (chunk size 600 chars, overlap 120 chars) snapped to word boundaries.
3. **Dense Embedding:** `sentence-transformers/all-MiniLM-L6-v2` encodes text chunks into 384-dimensional unit vectors.
4. **Vector Indexing:** FAISS `IndexFlatIP` computes inner products on normalized vectors (equivalent to cosine similarity).
5. **Semantic Retrieval:** Top-$K$ relevant chunks retrieved for user query.
6. **BERT QA Inference:** `deepset/bert-base-cased-squad2` computes start/end logits over candidate context.
7. **Joint Probability Scoring:** Vectorized outer product `torch.outer(start_probs, end_probs)` calculates exact span probabilities.
8. **Unanswerability Gate:** Evaluates the `[CLS]` null probability. If $(1.0 - P_{\text{null}}) < \text{threshold}$, the system explicitly reports that the answer is not present in the document.
9. **Source Grounding:** Exact document name, page number, confidence percentage, similarity score, and excerpt displayed.

---

## ⚠️ Known Limitations & Future Improvements

### Known Limitations
1. **Extractive vs. Generative QA:** DocuMind utilizes an extractive QA model (`deepset/bert-base-cased-squad2`). It extracts exact answer spans present in the document; it does not synthesize multi-sentence abstractive summaries.
2. **Scanned PDF Handling:** PyMuPDF extracts text streams from digital PDFs. Scanned image-only PDFs without OCR text layers require an OCR preprocessing step (e.g., Tesseract).
3. **CPU Latency on Large Documents:** Dense embedding of 1,000+ pages on CPU takes several seconds; GPU acceleration (`torch.cuda`) is supported when available.

### Future Improvements
1. Integration of an abstractive generative model (e.g., lightweight local Gemma or Flan-T5) for multi-document synthesis.
2. Hybrid sparse-dense retrieval combining BM25 and FAISS (Reciprocal Rank Fusion).
3. OCR integration using Tesseract/PaddleOCR for scanned document ingestion.
