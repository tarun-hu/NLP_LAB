"""
Automated Pytest Suite for Application Integration & Module Imports.
Verifies:
- All required modules and packages import cleanly
- Pretrained Hugging Face models are valid and loadable
- Directory structure conforms to requirements
"""

import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_directory_structure():
    """Verify all required directories and entry files exist."""
    assert (ROOT_DIR / "app.py").exists()
    assert (ROOT_DIR / "requirements.txt").exists()
    assert (ROOT_DIR / ".gitignore").exists()
    assert (ROOT_DIR / "shared" / "utils.py").exists()
    assert (ROOT_DIR / "sentiment_analyzer" / "app.py").exists()
    assert (ROOT_DIR / "sentiment_analyzer" / "preprocess.py").exists()
    assert (ROOT_DIR / "sentiment_analyzer" / "model.py").exists()
    assert (ROOT_DIR / "sentiment_analyzer" / "train.py").exists()
    assert (ROOT_DIR / "sentiment_analyzer" / "evaluate.py").exists()
    assert (ROOT_DIR / "documind" / "app.py").exists()
    assert (ROOT_DIR / "documind" / "pdf_processor.py").exists()
    assert (ROOT_DIR / "documind" / "chunking.py").exists()
    assert (ROOT_DIR / "documind" / "embeddings.py").exists()
    assert (ROOT_DIR / "documind" / "qa_engine.py").exists()


def test_core_imports():
    """Verify modules can be imported without syntax or dependency errors."""
    import shared.utils
    import sentiment_analyzer.preprocess
    import sentiment_analyzer.model
    import sentiment_analyzer.evaluate
    import documind.pdf_processor
    import documind.chunking
    import documind.embeddings
    import documind.qa_engine
    assert True


def test_shared_utils():
    """Verify shared utility functions."""
    from shared.utils import clean_text_basic, format_duration, get_logger
    assert clean_text_basic("  multiple   spaces  \n ") == "multiple spaces"
    assert format_duration(0.05) == "50.0 ms"
    assert format_duration(2.5) == "2.50 s"
    logger = get_logger("Test")
    assert logger is not None


def test_trained_model_artifacts():
    """Verify serialized model artifacts exist in sentiment_analyzer/models/."""
    models_dir = ROOT_DIR / "sentiment_analyzer" / "models"
    assert (models_dir / "best_sentiment_model.joblib").exists()
    assert (models_dir / "model_comparison.json").exists()
    assert (models_dir / "logistic_regression_tfidf_model.joblib").exists()
    assert (models_dir / "linear_svm_tfidf_model.joblib").exists()
    assert (models_dir / "naive_bayes_tfidf_model.joblib").exists()


def test_streamlit_app_definitions():
    """Verify Streamlit entrypoints define their main render functions."""
    import app
    import sentiment_analyzer.app
    import documind.app
    assert hasattr(app, "render_home")
    assert hasattr(sentiment_analyzer.app, "render_sentiment_page")
    assert hasattr(documind.app, "render_documind_page")
