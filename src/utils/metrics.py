"""Classification metrics in pure NumPy.

No scikit-learn needed, so evaluation also runs on machines where security
policies block compiled scientific packages. tests/test_metrics.py checks these
against scikit-learn.
"""

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def quadratic_weighted_kappa(y_true, y_pred, num_classes: int = None) -> float:
    """Cohen's kappa with quadratic weights - the standard metric for ordinal DR grading."""
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    if num_classes is None:
        num_classes = int(max(y_true.max(initial=0), y_pred.max(initial=0))) + 1
    observed = confusion_matrix(y_true, y_pred, num_classes).astype(np.float64)
    n = observed.sum()
    if n == 0:
        return 0.0
    i, j = np.indices((num_classes, num_classes))
    weights = (i - j) ** 2 / max((num_classes - 1) ** 2, 1)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    denominator = (weights * expected).sum()
    if denominator == 0:
        return 1.0
    return float(1.0 - (weights * observed).sum() / denominator)


def per_class_scores(cm: np.ndarray):
    """Precision, recall, F1 and support for every class (0 where undefined)."""
    tp = np.diag(cm).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    support = cm.sum(axis=1)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return precision, recall, f1, support


def summarize(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "qwk": quadratic_weighted_kappa(y_true, y_pred),
    }
