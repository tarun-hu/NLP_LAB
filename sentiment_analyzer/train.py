"""
Model Training & Comparison Script for Sentiment and Emotion Analysis.
Trains:
1. Multinomial Naive Bayes (BoW & TF-IDF)
2. Logistic Regression (TF-IDF)
3. Linear Support Vector Machine (TF-IDF with Calibrated Probabilities)

Performs:
- Stratified train/val/test splitting
- Hyperparameter evaluation on validation set
- Independent test set evaluation
- Best model selection and serialization using Joblib
- Detailed comparison metrics export
- Optional Emotion Classifier training if emotion dataset exists
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add root directory to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sentiment_analyzer.preprocess import TextPreprocessor
from sentiment_analyzer.model import TextClassifierPipeline
from sentiment_analyzer.evaluate import evaluate_classifier, format_evaluation_summary
from shared.utils import get_logger

logger = get_logger("Train")
DATA_DIR = Path(__file__).resolve().parent / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"


def load_and_validate_imdb() -> pd.DataFrame:
    """Load and validate the IMDb dataset."""
    csv_path = DATA_DIR / "IMDb Dataset.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"IMDb dataset not found at {csv_path}. Run download_datasets.py first.")

    logger.info(f"Loading IMDb dataset from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Validate structure
    assert "review" in df.columns and "sentiment" in df.columns, "Missing review or sentiment columns!"
    
    # Clean nulls
    init_len = len(df)
    df = df.dropna(subset=["review", "sentiment"])
    if len(df) < init_len:
        logger.warning(f"Dropped {init_len - len(df)} null records.")

    # Drop duplicates
    dup_count = df.duplicated(subset=["review"]).sum()
    if dup_count > 0:
        logger.info(f"Found {dup_count} duplicate reviews; dropping duplicates to prevent data contamination.")
        df = df.drop_duplicates(subset=["review"]).reset_index(drop=True)

    dist = df["sentiment"].value_counts().to_dict()
    logger.info(f"IMDb Dataset validated: {len(df):,} records. Distribution: {dist}")
    return df


def train_sentiment_models(
    sample_size: int = None,
    save_all: bool = True
) -> Dict[str, Any]:
    """
    Train Naive Bayes, Logistic Regression, and Linear SVM models.
    Compare on validation set, select best, and evaluate on test set.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_validate_imdb()

    if sample_size and sample_size < len(df):
        logger.info(f"Subsampling {sample_size:,} records for training efficiency...")
        df = df.groupby("sentiment", group_keys=False).apply(
            lambda x: x.sample(n=sample_size // 2, random_state=42)
        ).reset_index(drop=True)

    logger.info("Preprocessing reviews...")
    preprocessor = TextPreprocessor(
        do_normalize=True,
        remove_stops=True,
        preserve_negations=True,
        lemmatize=True,
    )

    t0 = time.time()
    clean_texts = [preprocessor.preprocess(r) for r in df["review"]]
    logger.info(f"Preprocessing completed in {time.time() - t0:.2f} seconds.")

    labels = df["sentiment"].tolist()

    # Stratified Split: 70% Train, 15% Validation, 15% Test
    X_train_raw, X_temp, y_train, y_temp = train_test_split(
        clean_texts, labels, test_size=0.30, random_state=42, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    logger.info(f"Data Splits: Train={len(X_train_raw):,}, Val={len(X_val):,}, Test={len(X_test):,}")

    # Model configurations to evaluate
    configurations = {
        "naive_bayes_bow": {
            "name": "Naive Bayes (BoW)",
            "model_type": "naive_bayes",
            "feature_type": "bow",
            "max_features": 25000,
        },
        "naive_bayes_tfidf": {
            "name": "Naive Bayes (TF-IDF)",
            "model_type": "naive_bayes",
            "feature_type": "tfidf",
            "max_features": 25000,
        },
        "logistic_regression_tfidf": {
            "name": "Logistic Regression (TF-IDF)",
            "model_type": "logistic_regression",
            "feature_type": "tfidf",
            "max_features": 30000,
        },
        "linear_svm_tfidf": {
            "name": "Linear SVM (TF-IDF)",
            "model_type": "linear_svm",
            "feature_type": "tfidf",
            "max_features": 30000,
        },
    }

    trained_pipelines = {}
    val_results = {}
    test_results = {}

    for key, config in configurations.items():
        logger.info(f"\n--- Training {config['name']} ---")
        pipeline = TextClassifierPipeline(
            model_type=config["model_type"],
            feature_type=config["feature_type"],
            max_features=config["max_features"],
            ngram_range=(1, 2),
            random_state=42,
        )
        
        train_start = time.time()
        pipeline.fit(X_train_raw, y_train)
        train_time = time.time() - train_start

        # Validate
        val_preds = pipeline.predict(X_val)
        val_eval = evaluate_classifier(y_val, val_preds, classes=["negative", "positive"])
        val_eval["train_time"] = train_time
        val_results[key] = val_eval

        # Test
        test_preds = pipeline.predict(X_test)
        test_eval = evaluate_classifier(y_test, test_preds, classes=["negative", "positive"])
        test_eval["train_time"] = train_time
        test_results[key] = test_eval

        logger.info(f"{config['name']} | Val Acc: {val_eval['accuracy']:.4f} | Test Acc: {test_eval['accuracy']:.4f}")
        trained_pipelines[key] = pipeline

        if save_all:
            save_path = MODELS_DIR / f"{key}_model.joblib"
            pipeline.save(save_path)
            logger.info(f"Saved {config['name']} to {save_path}")

    # Select best model based on validation F1 score
    best_key = max(val_results, key=lambda k: val_results[k]["f1"])
    best_pipeline = trained_pipelines[best_key]
    best_config = configurations[best_key]

    logger.info(f"\nBEST MODEL: {best_config['name']} (Validation F1: {val_results[best_key]['f1']:.4f})")
    print(format_evaluation_summary(test_results[best_key], model_name=f"BEST MODEL [Test Set] - {best_config['name']}"))

    # Save best model to standard path
    best_model_path = MODELS_DIR / "best_sentiment_model.joblib"
    best_pipeline.save(best_model_path)
    logger.info(f"Saved best sentiment model to {best_model_path}")

    # Export comparison JSON
    comparison_data = {
        "dataset_records": len(df),
        "split_sizes": {"train": len(X_train_raw), "val": len(X_val), "test": len(X_test)},
        "best_model_key": best_key,
        "best_model_name": best_config["name"],
        "models": {}
    }

    for key, config in configurations.items():
        comparison_data["models"][key] = {
            "name": config["name"],
            "model_type": config["model_type"],
            "feature_type": config["feature_type"],
            "train_time_sec": round(val_results[key]["train_time"], 3),
            "val_accuracy": round(val_results[key]["accuracy"], 4),
            "val_f1": round(val_results[key]["f1"], 4),
            "test_accuracy": round(test_results[key]["accuracy"], 4),
            "test_precision": round(test_results[key]["precision"], 4),
            "test_recall": round(test_results[key]["recall"], 4),
            "test_f1": round(test_results[key]["f1"], 4),
            "test_confusion_matrix": test_results[key]["confusion_matrix"],
            "classification_report": test_results[key]["classification_report"],
        }

    comparison_path = MODELS_DIR / "model_comparison.json"
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)
    logger.info(f"Exported model comparison metrics to {comparison_path}")

    return {
        "best_pipeline": best_pipeline,
        "best_key": best_key,
        "comparison": comparison_data,
        "test_results": test_results,
    }


def train_emotion_model():
    """Train emotion classifier on dair-ai/emotion dataset if available."""
    emotion_csv = DATA_DIR / "emotion_dataset.csv"
    if not emotion_csv.exists():
        logger.info("Emotion dataset not found. Skipping emotion model training.")
        return None

    logger.info(f"Loading emotion dataset from {emotion_csv}...")
    df = pd.read_csv(emotion_csv)
    df = df.dropna(subset=["text", "emotion"])

    logger.info(f"Emotion dataset: {len(df):,} records. Classes: {df['emotion'].unique().tolist()}")

    preprocessor = TextPreprocessor(
        do_normalize=True,
        remove_stops=True,
        preserve_negations=True,
        lemmatize=True,
    )
    clean_texts = [preprocessor.preprocess(t) for t in df["text"]]
    labels = df["emotion"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        clean_texts, labels, test_size=0.20, random_state=42, stratify=labels
    )

    logger.info("Training Emotion Classifier (Logistic Regression TF-IDF)...")
    pipeline = TextClassifierPipeline(
        model_type="logistic_regression",
        feature_type="tfidf",
        max_features=15000,
        ngram_range=(1, 2),
        random_state=42,
    )
    pipeline.fit(X_train, y_train)

    test_preds = pipeline.predict(X_test)
    eval_metrics = evaluate_classifier(y_test, test_preds, classes=sorted(list(set(labels))))
    logger.info(f"Emotion Classifier Test Accuracy: {eval_metrics['accuracy']:.4f} | F1: {eval_metrics['f1']:.4f}")

    save_path = MODELS_DIR / "best_emotion_model.joblib"
    pipeline.save(save_path)

    metrics_path = MODELS_DIR / "emotion_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "source": "dair-ai/emotion (Saravia et al., EMNLP 2018)",
            "accuracy": eval_metrics["accuracy"],
            "precision": eval_metrics["precision"],
            "recall": eval_metrics["recall"],
            "f1": eval_metrics["f1"],
            "confusion_matrix": eval_metrics["confusion_matrix"],
            "classes": eval_metrics["labels"],
        }, f, indent=2)
    logger.info(f"Saved emotion model to {save_path} and metrics to {metrics_path}")
    return pipeline


if __name__ == "__main__":
    train_sentiment_models()
    train_emotion_model()
