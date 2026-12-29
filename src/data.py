"""Data loading (default CSV or generated dataset), preprocessing and partitioning."""

import importlib.util

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config

# ==== Loading ====


def generate_dataset(n_samples=config.GENERATOR_SAMPLES, seed=config.GENERATOR_SEED):
    """Create a dataset with the generate_data function of generate_dataset.py."""
    spec = importlib.util.spec_from_file_location("generate_dataset", config.GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_data(n=n_samples, seed=seed)


def load_dataset():
    """Load the default CSV dataset, or the generated one when config.GENERATED is True."""
    if config.GENERATED:
        return generate_dataset()
    return pd.read_csv(config.DATA_PATH)


def split_features_target(df):
    """Separate the raw predictors from the integer-coded target."""
    class_codes = {name: code for code, name in enumerate(config.CLASS_NAMES)}
    y = df[config.TARGET_COLUMN].map(class_codes).to_numpy()
    X = df.drop(columns=[config.TARGET_COLUMN, config.ID_COLUMN])
    return X, y


# ==== Preprocessing ====


def build_preprocessor(scale=True):
    """ColumnTransformer that imputes, encodes and (optionally) standardises every raw column."""
    ordinal_maps = {**config.BINARY_FEATURES, **config.ORDINAL_FEATURES}
    ordinal_levels = [list(mapping) for mapping in ordinal_maps.values()]
    scaler = [StandardScaler()] if scale else []
    transformers = [
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), *scaler), config.NUMERIC_FEATURES),
        ("ordinal", make_pipeline(SimpleImputer(strategy="most_frequent"), OrdinalEncoder(categories=ordinal_levels), *scaler), list(ordinal_maps)),
        ("missing", make_pipeline(MissingIndicator(features="all"), *scaler), config.MISSING_INDICATOR_FEATURES),
        ("nominal", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(drop="first", sparse_output=False), *scaler), config.NOMINAL_FEATURES),
    ]
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def feature_names(preprocessor):
    """Readable output feature names of a fitted preprocessor."""
    names = []
    for name in preprocessor.get_feature_names_out():
        if name.startswith("missingindicator_"):
            name = name.replace("missingindicator_", "") + "_missing"
        names.append(name)
    return names


def encoded_dataframe(X):
    """Imputed and encoded (non-standardised) table of all rows, for descriptive analysis."""
    preprocessor = build_preprocessor(scale=False)
    values = preprocessor.fit_transform(X).astype(float)
    return pd.DataFrame(values, columns=feature_names(preprocessor), index=X.index)


# ==== Partitioning ====


def stratified_split(y, fractions, seed):
    """Stratified training, validation and test indices (two successive stratified hold-outs)."""
    indices = np.arange(len(y))
    train_idx, rest_idx = train_test_split(indices, train_size=fractions[0], stratify=y, random_state=seed)
    val_share = fractions[1] / (fractions[1] + fractions[2])
    val_idx, test_idx = train_test_split(rest_idx, train_size=val_share, stratify=y[rest_idx], random_state=seed)
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def prepare_partitions(X_raw, y, run_id):
    """Split one run's data and preprocess it with statistics from the training set only."""
    train_idx, val_idx, test_idx = stratified_split(y, config.SPLIT_FRACTIONS, config.RANDOM_SEED + run_id)
    preprocessor = build_preprocessor().fit(X_raw.iloc[train_idx])
    return {
        "indices": (train_idx, val_idx, test_idx),
        "preprocessor": preprocessor,
        "feature_names": feature_names(preprocessor),
        "X_train": preprocessor.transform(X_raw.iloc[train_idx]),
        "X_val": preprocessor.transform(X_raw.iloc[val_idx]),
        "X_test": preprocessor.transform(X_raw.iloc[test_idx]),
        "y_train": y[train_idx],
        "y_val": y[val_idx],
        "y_test": y[test_idx],
    }


def partition_summary(y, splits):
    """Tabulate class counts and proportions in each data partition."""
    rows = []
    for split_name, indices in zip(["train", "validation", "test"], splits):
        counts = np.bincount(y[indices], minlength=config.N_CLASSES)
        for code, class_name in enumerate(config.CLASS_NAMES):
            rows.append({
                "split": split_name,
                "class": class_name,
                "count": int(counts[code]),
                "proportion": counts[code] / counts.sum(),
            })
    return pd.DataFrame(rows)
