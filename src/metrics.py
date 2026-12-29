"""Performance measures computed with scikit-learn."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    multilabel_confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from . import config

LABELS = list(range(config.N_CLASSES))

# ==== Single measures ====


def harmonic_mean(a, b):
    """Harmonic mean of two non-negative numbers (zero when both are zero)."""
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def macro_f1(y_true, y_pred):
    """Macro F1 as defined in the course: harmonic mean of macro precision and macro sensitivity."""
    precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
    return harmonic_mean(precision, recall)


def specificity_per_class(y_true, y_pred):
    """One-vs-rest specificity TN / (TN + FP) of every class."""
    matrices = multilabel_confusion_matrix(y_true, y_pred, labels=LABELS)
    tn, fp = matrices[:, 0, 0], matrices[:, 0, 1]
    return tn / np.maximum(tn + fp, 1)


def one_vs_rest_auc(y_true, scores):
    """One-vs-rest ROC-AUC of every class from continuous classifier scores."""
    y_true = np.asarray(y_true)
    return np.array([roc_auc_score(y_true == k, scores[:, k]) for k in LABELS])


def aggregated_confusion_matrix(y_true, y_pred):
    """Confusion matrix with true classes as rows and predicted classes as columns."""
    return confusion_matrix(y_true, y_pred, labels=LABELS)


# ==== Full evaluation ====


def classification_metrics(y_true, y_pred, scores=None):
    """Accuracy, macro measures and per-class measures of one prediction set."""
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    specificity = specificity_per_class(y_true, y_pred)
    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_sensitivity": recall.mean(),
        "macro_specificity": specificity.mean(),
        "macro_precision": precision.mean(),
        "macro_f1": harmonic_mean(precision.mean(), recall.mean()),
        "macro_f1_per_class_mean": f1.mean(),
    }
    for code, name in enumerate(config.CLASS_NAMES):
        results[f"sensitivity_{name}"] = recall[code]
        results[f"specificity_{name}"] = specificity[code]
        results[f"precision_{name}"] = precision[code]
        results[f"f1_{name}"] = f1[code]
    if scores is not None:
        aucs = one_vs_rest_auc(y_true, scores)
        results["macro_auc"] = aucs.mean()
        for code, name in enumerate(config.CLASS_NAMES):
            results[f"auc_{name}"] = aucs[code]
    return results


def describe_sample(values):
    """Mean, standard deviation, median, quartiles and IQR of a sample."""
    series = pd.Series(values, dtype=float)
    q1, median, q3 = series.quantile([0.25, 0.5, 0.75])
    return {
        "mean": series.mean(),
        "std": series.std(ddof=1) if len(series) > 1 else 0.0,
        "median": median,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
    }
