"""Repeated train/validation/test experiments over feature spaces and classifiers."""

import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config
from .classifiers import build_classifier, classifier_scores
from .data import prepare_partitions
from .feature_selection import (
    auc_ranking,
    choose_subset_size,
    correlation_table,
    kruskal_wallis_ranking,
    remove_redundant,
)
from .decision import choose_risk_weights, format_weights, has_posteriors, weighted_decision
from .extraction import build_extended_space
from .metrics import classification_metrics, macro_f1
from .progress import elapsed, log
from .reduction import fit_lda, fit_pca, kaiser_components, pca_transform
from .tuning import format_params, tune_classifier

# ==== Fast validation curves ====


def fast_validation_scores(X_train, y_train, X_val, y_val, seed):
    """Validation macro-F1 of the parameter-free (fast) classifiers on one feature set."""
    scores = {}
    for name in config.FAST_CLASSIFIERS:
        model = build_classifier(name, {"k": config.SELECTION_KNN_K}, seed).fit(X_train, y_train)
        scores[name] = macro_f1(y_val, model.predict(X_val))
    return scores


def subset_size_curve(X_train, y_train, X_val, y_val, ordered_columns, seed):
    """Validation macro-F1 as ranked features are added one at a time."""
    rows = []
    for n_features in range(1, len(ordered_columns) + 1):
        columns = ordered_columns[:n_features]
        scores = fast_validation_scores(X_train[:, columns], y_train, X_val[:, columns], y_val, seed)
        rows.extend({"n_features": n_features, "classifier": name, "val_score": score} for name, score in scores.items())
    return pd.DataFrame(rows)


def pca_size_curve(pca, X_train, y_train, X_val, y_val, seed):
    """Validation macro-F1 as principal components are added one at a time."""
    rows = []
    Z_train, Z_val = pca.transform(X_train), pca.transform(X_val)
    for n_components in range(1, Z_train.shape[1] + 1):
        scores = fast_validation_scores(Z_train[:, :n_components], y_train, Z_val[:, :n_components], y_val, seed)
        rows.extend({"n_features": n_components, "classifier": name, "val_score": score} for name, score in scores.items())
    return pd.DataFrame(rows)


# ==== Feature space construction ====


def build_feature_spaces(partitions, seed, label=""):
    """Fit every selection/reduction method on training data and project all partitions."""
    X_train, X_val, X_test = partitions["X_train"], partitions["X_val"], partitions["X_test"]
    y_train, y_val = partitions["y_train"], partitions["y_val"]
    feature_names = partitions["feature_names"]
    names = np.array(feature_names)

    start = time.time()
    kw_ranking = kruskal_wallis_ranking(X_train, y_train, feature_names)
    auc_table = auc_ranking(X_train, y_train, feature_names)
    correlation = correlation_table(X_train, feature_names)
    kw_order = [feature_names.index(name) for name in kw_ranking["feature"]]
    non_redundant, removed = remove_redundant(list(kw_ranking["feature"]), correlation)
    corr_order = [feature_names.index(name) for name in non_redundant]
    log(f"{label}rankings done ({elapsed(start)}): KW top-3 = {', '.join(kw_ranking['feature'].head(3))}; removed as redundant = {', '.join(removed['removed']) or 'none'}")

    start = time.time()
    kw_curve = subset_size_curve(X_train, y_train, X_val, y_val, kw_order, seed)
    corr_curve = subset_size_curve(X_train, y_train, X_val, y_val, corr_order, seed)
    kw_size = choose_subset_size(kw_curve)
    corr_size = choose_subset_size(corr_curve)
    kw_columns = kw_order[:kw_size]
    corr_columns = corr_order[:corr_size]
    log(f"{label}subset-size curves done ({elapsed(start)}): KW keeps {kw_size} features, KW+Corr keeps {corr_size}")

    start = time.time()
    pca = fit_pca(X_train)
    pca_size = kaiser_components(pca)
    pca_curve = pca_size_curve(pca, X_train, y_train, X_val, y_val, seed)
    lda = fit_lda(X_train, y_train)
    log(f"{label}PCA/LDA done ({elapsed(start)}): Kaiser keeps {pca_size} components, LDA keeps {spaces_dimension(lda, X_train)} directions")
    extended, extended_names = build_extended_space(X_train, X_val, X_test, feature_names, kw_ranking)

    spaces = {
        "All": (X_train, X_val, X_test),
        "KW": (X_train[:, kw_columns], X_val[:, kw_columns], X_test[:, kw_columns]),
        "KW+Corr": (X_train[:, corr_columns], X_val[:, corr_columns], X_test[:, corr_columns]),
        "KW+Ext": extended,
        "PCA": tuple(pca_transform(pca, part, pca_size) for part in (X_train, X_val, X_test)),
        "LDA": tuple(lda.transform(part) for part in (X_train, X_val, X_test)),
    }
    details = {
        "kw_ranking": kw_ranking,
        "auc_ranking": auc_table,
        "correlation": correlation,
        "removed": removed,
        "pca": pca,
        "pca_size": pca_size,
        "lda": lda,
        "curves": pd.concat([
            kw_curve.assign(space="KW", chosen=kw_size),
            corr_curve.assign(space="KW+Corr", chosen=corr_size),
            pca_curve.assign(space="PCA", chosen=pca_size),
        ], ignore_index=True),
        "descriptions": {
            "All": list(names),
            "KW": list(names[kw_columns]),
            "KW+Corr": list(names[corr_columns]),
            "KW+Ext": extended_names,
            "PCA": [f"PC{i + 1}" for i in range(pca_size)],
            "LDA": [f"LD{i + 1}" for i in range(spaces_dimension(lda, X_train))],
        },
    }
    return spaces, details


def spaces_dimension(lda, X_train):
    """Number of discriminant directions produced by a fitted LDA."""
    return lda.transform(X_train[:1]).shape[1]


# ==== Single run ====


def evaluate_split(model, X, y):
    """Predictions, scores and metrics of a fitted model on one partition."""
    predictions = model.predict(X)
    scores = classifier_scores(model, X)
    return predictions, scores, classification_metrics(y, predictions, scores)


def run_single(run_id, X_raw, y, n_runs=config.N_RUNS):
    """Execute one complete experiment: split, preprocess, select, tune and assess."""
    warnings.filterwarnings("ignore", message="Variables are collinear")
    warnings.filterwarnings("ignore", message="A NumPy version")
    run_start = time.time()
    label = f"run {run_id + 1}/{n_runs} | "
    log(f"{label}started")
    seed = config.RANDOM_SEED + run_id
    partitions = prepare_partitions(X_raw, y, run_id)
    y_train, y_val, y_test = partitions["y_train"], partitions["y_val"], partitions["y_test"]
    test_idx = partitions["indices"][2]
    spaces, details = build_feature_spaces(partitions, seed, label)

    metric_rows, tuning_rows, param_rows, prediction_frames = [], [], [], []
    for space_name in config.FEATURE_SPACES:
        Z_train, Z_val, Z_test = spaces[space_name]
        space_start = time.time()
        for classifier_name in config.CLASSIFIERS:
            fit_start = time.time()
            model, params, curve = tune_classifier(classifier_name, Z_train, y_train, Z_val, y_val, seed)
            seconds = time.time() - fit_start
            tuning_rows.extend({"run": run_id, "space": space_name, "classifier": classifier_name, **row} for row in curve)
            param_rows.append({
                "run": run_id,
                "space": space_name,
                "classifier": classifier_name,
                "params": format_params(params),
                "n_dims": Z_train.shape[1],
                "seconds": seconds,
            })
            for split_name, Z, y_split in (("train", Z_train, y_train), ("validation", Z_val, y_val), ("test", Z_test, y_test)):
                predictions, scores, results = evaluate_split(model, Z, y_split)
                metric_rows.append({"run": run_id, "space": space_name, "classifier": classifier_name, "split": split_name, **results})
                if split_name == "test":
                    prediction_frames.append(pd.DataFrame({
                        "run": run_id,
                        "space": space_name,
                        "classifier": classifier_name,
                        "index": test_idx,
                        "y_true": y_test,
                        "y_pred": predictions,
                        "score_Low": scores[:, 0],
                        "score_Moderate": scores[:, 1],
                        "score_High": scores[:, 2],
                    }))
            val_f1, test_f1 = metric_rows[-2]["macro_f1"], metric_rows[-1]["macro_f1"]
            param_rows[-1]["risk_weights"] = "-"
            if has_posteriors(model):
                weights = choose_risk_weights(model.predict_proba(Z_val), y_val)
                test_posteriors = model.predict_proba(Z_test)
                risk_results = classification_metrics(y_test, weighted_decision(test_posteriors, weights), test_posteriors)
                metric_rows.append({"run": run_id, "space": space_name, "classifier": classifier_name, "split": "test_minrisk", **risk_results})
                param_rows[-1]["risk_weights"] = format_weights(weights)
            log(f"{label}{space_name:<7} | {classifier_name:<15} {seconds:6.1f}s  val F1 {val_f1:.3f}  test F1 {test_f1:.3f}  [{format_params(params)}]  min-risk {param_rows[-1]['risk_weights']}")
        log(f"{label}feature space {space_name} finished in {elapsed(space_start)}")

    log(f"{label}finished in {elapsed(run_start)}")
    space_rows = [
        {"run": run_id, "space": name, "n_dims": len(features), "features": ", ".join(features)}
        for name, features in details["descriptions"].items()
    ]
    return {
        "run": run_id,
        "seconds": time.time() - run_start,
        "metrics": pd.DataFrame(metric_rows),
        "tuning": pd.DataFrame(tuning_rows),
        "params": pd.DataFrame(param_rows),
        "spaces": pd.DataFrame(space_rows),
        "curves": details["curves"].assign(run=run_id),
        "kw_ranking": details["kw_ranking"].assign(run=run_id),
        "auc_ranking": details["auc_ranking"].assign(run=run_id),
        "removed": details["removed"].assign(run=run_id),
        "predictions": pd.concat(prediction_frames, ignore_index=True),
    }


# ==== Repeated runs ====


def run_experiments(X_raw, y, n_runs=config.N_RUNS, n_jobs=config.N_JOBS):
    """Run the full experiment several times in parallel and stack the results."""
    outputs = Parallel(n_jobs=n_jobs, verbose=10 if config.LOG else 0)(
        delayed(run_single)(run_id, X_raw, y, n_runs) for run_id in range(n_runs)
    )
    stacked = {key: pd.concat([output[key] for output in outputs], ignore_index=True) for key in outputs[0] if isinstance(outputs[0][key], pd.DataFrame)}
    stacked["run_seconds"] = pd.DataFrame({"run": [o["run"] for o in outputs], "seconds": [o["seconds"] for o in outputs]})
    return stacked
