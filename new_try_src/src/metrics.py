"""Evaluation helpers, with validation-only threshold selection."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score


def metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= threshold).astype(int)
    has_both = np.unique(y_true).size == 2
    return {
        "auprc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "auroc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def validation_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, dict]:
    candidates = np.arange(0.05, 0.951, 0.01)
    score = [metrics(y_true, y_prob, float(t))["mcc"] for t in candidates]
    threshold = float(candidates[int(np.argmax(score))])
    return threshold, metrics(y_true, y_prob, threshold)
