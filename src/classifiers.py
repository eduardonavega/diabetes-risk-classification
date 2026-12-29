"""Classifiers studied in the course, built from scikit-learn estimators."""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from . import config

# ==== Factory ====


def build_classifier(name, params=None, seed=config.RANDOM_SEED):
    """Instantiate a course classifier by name with the given hyperparameters."""
    params = dict(params or {})
    equal_priors = np.full(config.N_CLASSES, 1.0 / config.N_CLASSES)
    if name == "MDC-Euclidean":
        return NearestCentroid()
    if name == "MDC-Mahalanobis":
        return LinearDiscriminantAnalysis(solver="lsqr", priors=equal_priors)
    if name == "Fisher LDA":
        return make_pipeline(LinearDiscriminantAnalysis(solver="eigen"), NearestCentroid())
    if name == "Bayes":
        return QuadraticDiscriminantAnalysis()
    if name == "kNN":
        return KNeighborsClassifier(n_neighbors=params.get("k", config.SELECTION_KNN_K), metric=params.get("metric", config.KNN_METRIC))
    if name == "SVM-Linear":
        return SVC(kernel="linear", C=params.get("C", 1.0))
    if name == "SVM-RBF":
        return SVC(kernel="rbf", C=params.get("C", 1.0), gamma=params.get("gamma", "scale"))
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=params.get("max_depth"), random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", config.RF_N_ESTIMATORS),
            max_depth=params.get("max_depth"),
            random_state=seed,
            n_jobs=1,
        )
    if name == "AdaBoost":
        return AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1),
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 1.0),
            random_state=seed,
        )
    raise ValueError(f"Unknown classifier: {name}")


# ==== Scores for ROC analysis ====


def classifier_scores(model, X):
    """Continuous class scores for ROC analysis: posteriors when available, otherwise discriminants."""
    if hasattr(model, "predict_proba") and not isinstance(model, SVC):
        return np.asarray(model.predict_proba(X), dtype=float)
    return np.asarray(model.decision_function(X), dtype=float)
