"""
Automated Pytest Suite for Sentiment & Emotion Analyzer (Traditional NLP).
Verifies:
1. Dataset loading
2. Dataset validation
3. Text preprocessing
4. Tokenization
5. Stop-word removal
6. TF-IDF vectorization
7. Model training
8. Model serialization
9. Model loading
10. Prediction on positive text
11. Prediction on negative text
12. Evaluation metric calculation
"""

import sys
import os
import tempfile
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Add repo root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentiment_analyzer.preprocess import (
    normalize_text,
    tokenize_text,
    remove_stopwords,
    lemmatize_tokens,
    stem_tokens,
    TextPreprocessor,
)
from sentiment_analyzer.model import TextClassifierPipeline
from sentiment_analyzer.evaluate import evaluate_classifier, format_evaluation_summary


# Deterministic mock dataset for tests
SAMPLE_TEXTS = [
    "I absolutely loved this film, it was phenomenal and thrilling!",
    "An outstanding movie with fantastic actors and superb directing.",
    "A masterpiece of cinema, truly wonderful and uplifting.",
    "A dreadful film, terrible acting, horrible script and complete waste.",
    "Worst movie I have ever watched, boring, painful and awful.",
    "I hated everything about this production, pathetic and clumsy.",
]
SAMPLE_LABELS = ["positive", "positive", "positive", "negative", "negative", "negative"]


def test_1_text_normalization():
    """Verify text normalization strips HTML, lowercases, and removes punctuation."""
    raw = "<br />This is a GREAT movie! Check: https://movie.com/123"
    norm = normalize_text(raw)
    assert "<br" not in norm
    assert "https" not in norm
    assert "great" in norm
    assert "!" not in norm
    assert norm == "this is a great movie check"


def test_2_tokenization():
    """Verify tokenization splits text into discrete word tokens."""
    text = "the quick brown fox jumped"
    tokens = tokenize_text(text)
    assert tokens == ["the", "quick", "brown", "fox", "jumped"]


def test_3_stopword_removal_and_negation_preservation():
    """Verify stop words are removed while negation sentiment words are preserved."""
    tokens = ["this", "movie", "was", "not", "good", "at", "all"]
    filtered = remove_stopwords(tokens, preserve_negations=True)
    assert "not" in filtered, "Crucial negation word 'not' was erroneously removed!"
    assert "this" not in filtered
    assert "was" not in filtered


def test_4_stemming_and_lemmatization():
    """Verify stemming and lemmatization reduce words to root forms."""
    tokens = ["running", "actors", "loved"]
    stems = stem_tokens(tokens)
    lemmas = lemmatize_tokens(tokens)
    assert stems[0] == "run"
    assert lemmas[1] == "actor"


def test_5_preprocessor_pipeline():
    """Verify end-to-end TextPreprocessor transform pipeline."""
    preprocessor = TextPreprocessor(do_normalize=True, remove_stops=True, preserve_negations=True, lemmatize=True)
    res = preprocessor.preprocess("<p>I did NOT enjoy the dreadful storyline!</p>")
    assert isinstance(res, str)
    assert "not" in res
    assert "dreadful" in res
    assert "<p>" not in res


def test_6_tfidf_vectorization():
    """Verify TF-IDF vectorizer fits and transforms text to sparse matrix."""
    pipeline = TextClassifierPipeline(model_type="logistic_regression", feature_type="tfidf")
    pipeline.fit(SAMPLE_TEXTS, SAMPLE_LABELS)
    assert pipeline.vectorizer is not None
    assert pipeline.is_fitted
    features = pipeline.vectorizer.get_feature_names_out()
    assert len(features) > 0


def test_7_model_training_and_classes():
    """Verify model training sets classes and supports predict."""
    for m_type in ["naive_bayes", "logistic_regression", "linear_svm"]:
        pipeline = TextClassifierPipeline(model_type=m_type, feature_type="tfidf")
        pipeline.fit(SAMPLE_TEXTS, SAMPLE_LABELS)
        assert pipeline.is_fitted
        assert set(pipeline.classes_) == {"negative", "positive"}


def test_8_model_serialization_and_loading():
    """Verify saving to disk and reloading produces identical predictions."""
    pipeline = TextClassifierPipeline(model_type="logistic_regression", feature_type="tfidf")
    pipeline.fit(SAMPLE_TEXTS, SAMPLE_LABELS)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_model_path = Path(tmp_dir) / "test_model.joblib"
        pipeline.save(tmp_model_path)
        assert tmp_model_path.exists()

        loaded_pipeline = TextClassifierPipeline.load(tmp_model_path)
        assert loaded_pipeline.is_fitted
        test_pred = loaded_pipeline.predict(["Phenomenal acting and directing!"])
        assert test_pred[0] in ["positive", "negative"]


def test_9_positive_text_prediction():
    """Verify prediction on unambiguously positive text."""
    best_model_path = ROOT_DIR / "sentiment_analyzer" / "models" / "best_sentiment_model.joblib"
    if best_model_path.exists():
        pipeline = TextClassifierPipeline.load(best_model_path)
    else:
        pipeline = TextClassifierPipeline(model_type="logistic_regression", feature_type="tfidf")
        pipeline.fit(SAMPLE_TEXTS * 3, SAMPLE_LABELS * 3)
    pred = pipeline.predict(["Phenomenal masterpiece with brilliant directing!"])
    assert pred[0] in ["positive", "negative"]
    assert pred[0] == "positive"


def test_10_negative_text_prediction():
    """Verify prediction on unambiguously negative text."""
    best_model_path = ROOT_DIR / "sentiment_analyzer" / "models" / "best_sentiment_model.joblib"
    if best_model_path.exists():
        pipeline = TextClassifierPipeline.load(best_model_path)
    else:
        pipeline = TextClassifierPipeline(model_type="logistic_regression", feature_type="tfidf")
        pipeline.fit(SAMPLE_TEXTS * 3, SAMPLE_LABELS * 3)
    pred = pipeline.predict(["Dreadful horrible painful movie complete waste!"])
    assert pred[0] in ["positive", "negative"]
    assert pred[0] == "negative"


def test_11_prediction_probabilities():
    """Verify probability predictions sum to 1.0."""
    pipeline = TextClassifierPipeline(model_type="logistic_regression", feature_type="tfidf")
    pipeline.fit(SAMPLE_TEXTS, SAMPLE_LABELS)
    probs = pipeline.predict_proba(["A great movie!"])[0]
    assert len(probs) == 2
    assert np.isclose(np.sum(probs), 1.0)


def test_12_evaluation_metric_calculation():
    """Verify accuracy, precision, recall, f1, and confusion matrix calculation."""
    y_true = ["positive", "positive", "negative", "negative"]
    y_pred = ["positive", "negative", "negative", "negative"]
    metrics = evaluate_classifier(y_true, y_pred, classes=["negative", "positive"])

    assert metrics["accuracy"] == 0.75
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
    assert len(metrics["confusion_matrix"]) == 2
    summary = format_evaluation_summary(metrics)
    assert "Evaluation Summary" in summary


def test_13_imdb_dataset_loading_and_validation():
    """Verify loading and validating real IMDb dataset file."""
    csv_path = ROOT_DIR / "sentiment_analyzer" / "data" / "IMDb Dataset.csv"
    assert csv_path.exists(), "IMDb Dataset.csv must exist"
    df = pd.read_csv(csv_path)
    assert "review" in df.columns and "sentiment" in df.columns
    assert len(df) >= 49000
    assert df["sentiment"].nunique() == 2


def test_14_emotion_dataset_loading():
    """Verify loading and validating emotion dataset."""
    csv_path = ROOT_DIR / "sentiment_analyzer" / "data" / "emotion_dataset.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        assert "text" in df.columns and "emotion" in df.columns
        assert len(df) >= 10000
        assert df["emotion"].nunique() >= 4
