"""Hyperparameter selection on the validation set for every classifier."""

import itertools

import numpy as np

from . import config
from .classifiers import build_classifier
from .metrics import macro_f1

# ==== Helpers ====


def format_params(params):
    """Readable 'name=value' string of a hyperparameter dictionary."""
    if not params:
        return "-"
    parts = []
    for key, value in params.items():
        if isinstance(value, (float, np.floating)):
            parts.append(f"{key}={float(value):.4g}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts)


def expand_grid(**options):
    """Cartesian product of hyperparameter options as a list of dictionaries."""
    keys = list(options)
    return [dict(zip(keys, values)) for values in itertools.product(*options.values())]


def rbf_grid(X_train):
    """C x gamma grid where gamma is a multiple of the 1/(D * Var(X)) reference width."""
    reference_gamma = 1.0 / (X_train.shape[1] * X_train.var())
    return [
        {"C": c, "gamma_factor": factor, "gamma": factor * reference_gamma}
        for c in config.SVM_RBF_C
        for factor in config.SVM_RBF_GAMMA_FACTORS
    ]


# ==== Generic grid search ====


def grid_search(name, grid, X_train, y_train, X_val, y_val, seed, train_scores=True):
    """Fit every configuration and keep the one with the best validation macro-F1."""
    rows, best = [], None
    for params in grid:
        model = build_classifier(name, params, seed).fit(X_train, y_train)
        val_score = macro_f1(y_val, model.predict(X_val))
        train_score = macro_f1(y_train, model.predict(X_train)) if train_scores else np.nan
        rows.append({**params, "train_score": train_score, "val_score": val_score})
        if best is None or val_score > best[0]:
            best = (val_score, params, model)
    return best[2], best[1], rows


# ==== Classifier-specific searches ====


def neighbour_votes(neighbour_labels, k):
    """Class vote counts among the first k neighbours of every sample."""
    return np.stack([(neighbour_labels[:, :k] == label).sum(axis=1) for label in range(config.N_CLASSES)], axis=1)


def tune_knn(X_train, y_train, X_val, y_val, seed):
    """Evaluate every k from one scikit-learn neighbour search and keep the best one."""
    k_values = [k for k in config.KNN_K_VALUES if k <= len(X_train)]
    searcher = build_classifier("kNN", {"k": max(k_values)}, seed).fit(X_train, y_train)
    train_labels = y_train[searcher.kneighbors(X_train, return_distance=False)]
    val_labels = y_train[searcher.kneighbors(X_val, return_distance=False)]
    rows, best = [], None
    for k in k_values:
        train_score = macro_f1(y_train, np.argmax(neighbour_votes(train_labels, k), axis=1))
        val_score = macro_f1(y_val, np.argmax(neighbour_votes(val_labels, k), axis=1))
        rows.append({"k": k, "train_score": train_score, "val_score": val_score})
        if best is None or val_score > best[0]:
            best = (val_score, k)
    model = build_classifier("kNN", {"k": best[1]}, seed).fit(X_train, y_train)
    return model, {"k": best[1]}, rows


def tune_adaboost(X_train, y_train, X_val, y_val, seed):
    """Track validation macro-F1 along the boosting stages for each learning rate."""
    max_estimators = max(config.ADA_STAGES)
    rows, best = [], None
    for learning_rate in config.ADA_LEARNING_RATES:
        model = build_classifier("AdaBoost", {"n_estimators": max_estimators, "learning_rate": learning_rate}, seed)
        model.fit(X_train, y_train)
        train_stages = list(model.staged_predict(X_train))
        val_stages = list(model.staged_predict(X_val))
        for n_estimators in config.ADA_STAGES:
            stage = min(n_estimators, len(val_stages)) - 1
            val_score = macro_f1(y_val, val_stages[stage])
            rows.append({
                "learning_rate": learning_rate,
                "n_estimators": n_estimators,
                "train_score": macro_f1(y_train, train_stages[stage]),
                "val_score": val_score,
            })
            if best is None or val_score > best[0]:
                best = (val_score, {"learning_rate": learning_rate, "n_estimators": n_estimators})
    model = build_classifier("AdaBoost", best[1], seed).fit(X_train, y_train)
    return model, best[1], rows


def tune_classifier(name, X_train, y_train, X_val, y_val, seed):
    """Select hyperparameters of a classifier on the validation set and return the fitted model."""
    if name == "kNN":
        return tune_knn(X_train, y_train, X_val, y_val, seed)
    if name == "AdaBoost":
        return tune_adaboost(X_train, y_train, X_val, y_val, seed)
    if name == "SVM-RBF":
        return grid_search(name, rbf_grid(X_train), X_train, y_train, X_val, y_val, seed, train_scores=False)
    grids = {
        "SVM-Linear": expand_grid(C=config.SVM_LINEAR_C),
        "Decision Tree": expand_grid(max_depth=config.DT_MAX_DEPTH),
        "Random Forest": expand_grid(max_depth=config.RF_MAX_DEPTH),
    }
    return grid_search(name, grids.get(name, [{}]), X_train, y_train, X_val, y_val, seed)
