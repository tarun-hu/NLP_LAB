"""
Model Evaluation and Metrics Module for Traditional NLP.
Computes:
- Accuracy, Precision, Recall, F1-Score (macro & weighted)
- Confusion Matrix
- Classification Report
- Formatted metrics summaries
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_classifier(
    y_true: List[Any],
    y_pred: List[Any],
    classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Comprehensive evaluation of classifier predictions against ground truth.
    """
    labels = classes if classes is not None else sorted(list(set(y_true) | set(y_pred)))
    
    acc = float(accuracy_score(y_true, y_pred))
    
    # Calculate binary or multiclass precision/recall/f1
    average_type = "binary" if len(labels) == 2 else "macro"
    pos_label = "positive" if "positive" in labels else (labels[1] if len(labels) == 2 else None)

    if len(labels) == 2 and pos_label:
        prec = float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        rec = float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0))
    else:
        prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
        rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"True: {c}" for c in labels], columns=[f"Pred: {c}" for c in labels])

    # Detailed report dict
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_df": cm_df,
        "classification_report": report,
        "labels": labels,
    }


def format_evaluation_summary(metrics: Dict[str, Any], model_name: str = "Model") -> str:
    """Format evaluation metrics into a clean text summary."""
    lines = [
        f"=================== {model_name} Evaluation Summary ===================",
        f"Accuracy:    {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)",
        f"Precision:   {metrics['precision']:.4f}",
        f"Recall:      {metrics['recall']:.4f}",
        f"F1-Score:    {metrics['f1']:.4f}",
        f"F1-Weighted: {metrics['f1_weighted']:.4f}",
        "\nConfusion Matrix:",
        str(metrics['confusion_matrix_df']),
        "=====================================================================",
    ]
    return "\n".join(lines)
