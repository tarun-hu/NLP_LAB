"""
Traditional NLP Model Architectures for Sentiment & Emotion Analysis.
Supports:
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM (with probability calibration via CalibratedClassifierCV)
- Feature extraction: Bag of Words (CountVectorizer) & TF-IDF (TfidfVectorizer)
- Serialization & Loading via Joblib
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import joblib
import numpy as np

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV


class TextClassifierPipeline:
    """
    Encapsulates vectorizer + classifier for traditional NLP classification.
    """
    def __init__(
        self,
        model_type: str = "logistic_regression",
        feature_type: str = "tfidf",
        max_features: int = 25000,
        ngram_range: Tuple[int, int] = (1, 2),
        random_state: int = 42,
    ):
        self.model_type = model_type.lower()
        self.feature_type = feature_type.lower()
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.random_state = random_state

        # Initialize vectorizer
        if self.feature_type == "bow":
            self.vectorizer = CountVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=2,
            )
        else:
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=2,
                sublinear_tf=True,
            )

        # Initialize classifier
        if self.model_type == "naive_bayes":
            self.classifier = MultinomialNB(alpha=1.0)
        elif self.model_type == "linear_svm":
            # Calibrated LinearSVC provides predict_proba support
            base_svc = LinearSVC(C=1.0, random_state=self.random_state, dual="auto")
            self.classifier = CalibratedClassifierCV(estimator=base_svc, cv=3)
        elif self.model_type == "logistic_regression":
            self.classifier = LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=self.random_state,
                solver="lbfgs",
            )
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

        self.classes_: Optional[np.ndarray] = None
        self.is_fitted: bool = False

    def fit(self, X_train: List[str], y_train: List[Any]):
        """Fit vectorizer on training text and train classifier."""
        X_vec = self.vectorizer.fit_transform(X_train)
        self.classifier.fit(X_vec, y_train)
        self.classes_ = np.array(self.classifier.classes_)
        self.is_fitted = True
        return self

    def predict(self, texts: List[str]) -> np.ndarray:
        """Predict labels for input texts."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before predict.")
        X_vec = self.vectorizer.transform(texts)
        return self.classifier.predict(X_vec)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probabilities for input texts."""
        if not self.is_fitted:
            raise RuntimeError("Pipeline must be fitted before predict_proba.")
        X_vec = self.vectorizer.transform(texts)
        if hasattr(self.classifier, "predict_proba"):
            return self.classifier.predict_proba(X_vec)
        elif hasattr(self.classifier, "decision_function"):
            # Fallback sigmoid for decision function
            df = self.classifier.decision_function(X_vec)
            probs = 1 / (1 + np.exp(-df))
            if probs.ndim == 1:
                return np.vstack([1 - probs, probs]).T
            return probs / probs.sum(axis=1, keepdims=True)
        else:
            raise NotImplementedError("Classifier does not support probability estimates.")

    def get_feature_importance(self, top_n: int = 15) -> Dict[str, List[Tuple[str, float]]]:
        """
        Extract top informative features (words/n-grams) for binary or multi-class models.
        """
        if not self.is_fitted:
            return {}
        
        feature_names = self.vectorizer.get_feature_names_out()
        results: Dict[str, List[Tuple[str, float]]] = {}

        if self.model_type == "logistic_regression":
            coefs = self.classifier.coef_
            if len(self.classes_) == 2:
                # Binary classification
                neg_indices = np.argsort(coefs[0])[:top_n]
                pos_indices = np.argsort(coefs[0])[-top_n:][::-1]
                results[str(self.classes_[0])] = [(feature_names[i], float(coefs[0][i])) for i in neg_indices]
                results[str(self.classes_[1])] = [(feature_names[i], float(coefs[0][i])) for i in pos_indices]
            else:
                for idx, c in enumerate(self.classes_):
                    top_idx = np.argsort(coefs[idx])[-top_n:][::-1]
                    results[str(c)] = [(feature_names[i], float(coefs[idx][i])) for i in top_idx]

        elif self.model_type == "naive_bayes":
            log_prob = self.classifier.feature_log_prob_
            if len(self.classes_) == 2:
                diff = log_prob[1] - log_prob[0]
                neg_indices = np.argsort(diff)[:top_n]
                pos_indices = np.argsort(diff)[-top_n:][::-1]
                results[str(self.classes_[0])] = [(feature_names[i], float(-diff[i])) for i in neg_indices]
                results[str(self.classes_[1])] = [(feature_names[i], float(diff[i])) for i in pos_indices]
            else:
                for idx, c in enumerate(self.classes_):
                    top_idx = np.argsort(log_prob[idx])[-top_n:][::-1]
                    results[str(c)] = [(feature_names[i], float(log_prob[idx][i])) for i in top_idx]

        elif self.model_type == "linear_svm":
            # CalibratedClassifierCV averages coefficients over calibrated folds
            if hasattr(self.classifier, "calibrated_classifiers_"):
                coefs_list = []
                for calibrated in self.classifier.calibrated_classifiers_:
                    estimator = getattr(calibrated, "estimator", None) or getattr(calibrated, "base_estimator", None)
                    if estimator and hasattr(estimator, "coef_"):
                        coefs_list.append(estimator.coef_)
                if coefs_list:
                    avg_coef = np.mean(coefs_list, axis=0)
                    if len(self.classes_) == 2:
                        neg_indices = np.argsort(avg_coef[0])[:top_n]
                        pos_indices = np.argsort(avg_coef[0])[-top_n:][::-1]
                        results[str(self.classes_[0])] = [(feature_names[i], float(avg_coef[0][i])) for i in neg_indices]
                        results[str(self.classes_[1])] = [(feature_names[i], float(avg_coef[0][i])) for i in pos_indices]
        return results

    def save(self, filepath: str or Path):
        """Save pipeline to disk via joblib."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str or Path) -> "TextClassifierPipeline":
        """Load pipeline from disk via joblib."""
        return joblib.load(filepath)
