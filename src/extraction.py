"""Feature extraction for the KW+Ext space: ranked features, extra features and interaction terms."""

import numpy as np
from sklearn.preprocessing import StandardScaler

from . import config

# ==== Extended feature space ====


def extended_feature_names(kw_ranking):
    """Top Kruskal-Wallis features followed by the configured extra features."""
    base = list(kw_ranking["feature"].head(config.EXTENDED_TOP_FEATURES))
    return base + [name for name in config.EXTENDED_EXTRA_FEATURES if name not in base]


def interaction_names():
    """Readable names of the configured interaction terms."""
    return [f"{a} x {b}" for a, b in config.INTERACTION_PAIRS]


def extend_matrix(X, feature_names, selected):
    """Selected standardised columns plus the products of the configured feature pairs."""
    column = {name: index for index, name in enumerate(feature_names)}
    base = X[:, [column[name] for name in selected]]
    products = np.column_stack([X[:, column[a]] * X[:, column[b]] for a, b in config.INTERACTION_PAIRS])
    return np.hstack([base, products])


def build_extended_space(X_train, X_val, X_test, feature_names, kw_ranking):
    """Project all partitions onto the extended space, standardised with training statistics."""
    selected = extended_feature_names(kw_ranking)
    parts = [extend_matrix(X, feature_names, selected) for X in (X_train, X_val, X_test)]
    scaler = StandardScaler().fit(parts[0])
    return tuple(scaler.transform(part) for part in parts), selected + interaction_names()
