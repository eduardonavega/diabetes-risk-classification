"""Minimum-risk decisions: Bayes rule with class-dependent costs applied to posterior probabilities."""

import itertools

import numpy as np
from sklearn.svm import SVC

from . import config
from .metrics import macro_f1

# ==== Minimum-risk rule ====


def has_posteriors(model):
    """True when the classifier returns posterior probabilities."""
    return hasattr(model, "predict_proba") and not isinstance(model, SVC)


def weighted_decision(posteriors, weights):
    """Decide the class with the largest cost-weighted posterior, lambda_k P(w_k | x)."""
    return np.argmax(posteriors * np.asarray(weights), axis=1)


def candidate_weights(grid=config.RISK_WEIGHT_GRID):
    """Cost vectors (1, lambda_moderate, lambda_high), ordered from the plain Bayes rule outwards."""
    pairs = sorted(itertools.product(grid, grid), key=lambda w: abs(np.log(w[0])) + abs(np.log(w[1])))
    return [np.array([1.0, a, b]) for a, b in pairs]


def choose_risk_weights(posteriors, y):
    """Cost vector that maximises validation macro-F1 (ties keep the weights closest to equal costs)."""
    best_weights, best_score = None, -1.0
    for weights in candidate_weights():
        score = macro_f1(y, weighted_decision(posteriors, weights))
        if score > best_score + 1e-12:
            best_weights, best_score = weights, score
    return best_weights


def format_weights(weights):
    """Readable 'lambda' string of a cost vector."""
    return "/".join(f"{w:.1f}" for w in weights)
