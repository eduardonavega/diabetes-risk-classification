"""Feature selection: Kruskal-Wallis, ROC-AUC ranking and correlation-based redundancy removal."""

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score

from . import config

# ==== Relevance: Kruskal-Wallis and ROC-AUC ====


def kruskal_wallis_ranking(X, y, feature_names):
    """Rank all features by decreasing Kruskal-Wallis H statistic (SciPy)."""
    rows = []
    for column, name in enumerate(feature_names):
        groups = [X[y == label, column] for label in np.unique(y)]
        try:
            h_statistic, p_value = kruskal(*groups)
        except ValueError:
            h_statistic, p_value = 0.0, 1.0
        rows.append({"feature": name, "H": h_statistic, "p_value": p_value})
    ranking = pd.DataFrame(rows).sort_values("H", ascending=False).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking


def feature_auc(values, y):
    """One-vs-rest ROC-AUC of a single feature for every class, corrected for direction."""
    aucs = np.array([roc_auc_score(y == k, values) for k in range(config.N_CLASSES)])
    return np.maximum(aucs, 1.0 - aucs)


def auc_ranking(X, y, feature_names):
    """Rank all features by decreasing macro one-vs-rest ROC-AUC."""
    rows = []
    for column, name in enumerate(feature_names):
        aucs = feature_auc(X[:, column], y)
        row = {"feature": name, "macro_auc": aucs.mean()}
        row.update({f"auc_{class_name}": aucs[code] for code, class_name in enumerate(config.CLASS_NAMES)})
        rows.append(row)
    ranking = pd.DataFrame(rows).sort_values("macro_auc", ascending=False).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking


def ranking_agreement(kw_ranking, auc_rank_table):
    """Spearman correlation between the Kruskal-Wallis and ROC-AUC feature ranks."""
    merged = kw_ranking[["feature", "rank"]].merge(auc_rank_table[["feature", "rank"]], on="feature", suffixes=("_kw", "_auc"))
    rho = spearmanr(merged["rank_kw"], merged["rank_auc"]).statistic
    return float(rho), merged


# ==== Redundancy: correlation analysis ====


def correlation_table(X, feature_names):
    """Pearson correlation matrix as a labelled table."""
    return pd.DataFrame(np.corrcoef(X, rowvar=False), index=feature_names, columns=feature_names)


def highly_correlated_pairs(correlation, threshold=config.CORRELATION_THRESHOLD):
    """Feature pairs whose absolute correlation reaches the threshold."""
    upper = correlation.where(np.triu(np.ones(correlation.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("r").reset_index()
    pairs.columns = ["feature_a", "feature_b", "r"]
    return pairs[pairs["r"].abs() >= threshold].reset_index(drop=True)


def remove_redundant(ordered_features, correlation, threshold=config.CORRELATION_THRESHOLD):
    """Keep ranked features whose |r| with every already kept feature is below the threshold."""
    kept, removed = [], []
    for feature in ordered_features:
        partners = [other for other in kept if abs(correlation.loc[feature, other]) >= threshold]
        if partners:
            removed.append({"removed": feature, "kept_instead": partners[0], "r": correlation.loc[feature, partners[0]]})
        else:
            kept.append(feature)
    return kept, pd.DataFrame(removed, columns=["removed", "kept_instead", "r"])


# ==== Subset size selection ====


def choose_subset_size(curve, tolerance=config.SELECTION_TOLERANCE):
    """Smallest subset size whose mean validation score is within tolerance of the best."""
    mean_curve = curve.groupby("n_features")["val_score"].mean()
    best = mean_curve.max()
    return int(mean_curve[mean_curve >= best - tolerance].index.min())
