"""Feature analysis, tuning, performance and error reporting: figures, printed numbers and key tables."""

import numpy as np
import pandas as pd

from . import config, plots
from .feature_selection import highly_correlated_pairs, ranking_agreement
from .metrics import aggregated_confusion_matrix, describe_sample
from .progress import frame_lines, mean_std_text

# ==== Aggregation helpers ====


def summarize_metrics(metrics):
    """Mean, std, median and IQR of every reported metric per split, space and classifier."""
    rows = []
    for (split, space, classifier), group in metrics.groupby(["split", "space", "classifier"]):
        row = {"split": split, "space": space, "classifier": classifier, "n_runs": len(group)}
        for metric in config.SUMMARY_METRICS:
            stats = describe_sample(group[metric])
            row.update({f"{metric}_{key}": value for key, value in stats.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def pivot_text(summary, metric, statistic="mean_std", split="test"):
    """Classifier x space table of 'mean +/- std' or 'median [IQR]' strings for one metric."""
    frame = summary[summary["split"] == split].copy()
    if statistic == "mean_std":
        frame["text"] = [mean_std_text(m, s) for m, s in zip(frame[f"{metric}_mean"], frame[f"{metric}_std"])]
    else:
        frame["text"] = [f"{m:.3f} [{i:.3f}]" for m, i in zip(frame[f"{metric}_median"], frame[f"{metric}_iqr"])]
    return frame.pivot(index="classifier", columns="space", values="text").loc[config.CLASSIFIERS, config.FEATURE_SPACES]


def select_best_pipeline(summary):
    """Pipeline with the highest mean validation macro-F1 (selection never uses the test set)."""
    validation = summary[summary["split"] == "validation"]
    best = validation.loc[validation["macro_f1_mean"].idxmax()]
    return best["space"], best["classifier"]


def per_class_table(metrics, space, classifier):
    """Per-class test sensitivity, specificity, precision, F1 and AUC (mean and std over runs)."""
    frame = metrics[(metrics["split"] == "test") & (metrics["space"] == space) & (metrics["classifier"] == classifier)]
    rows = []
    for name in config.CLASS_NAMES:
        row = {"class": name}
        for measure in ("sensitivity", "specificity", "precision", "f1", "auc"):
            row[f"{measure}_mean"] = frame[f"{measure}_{name}"].mean()
            row[f"{measure}_std"] = frame[f"{measure}_{name}"].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def split_summary(metrics, space, metric="macro_f1"):
    """Mean and std of a metric on train, validation and test for each classifier of one space."""
    frame = metrics[metrics["space"] == space]
    return frame.groupby(["split", "classifier"])[metric].agg(["mean", "std"]).reset_index()


def selection_frequency(spaces, feature_names, n_runs):
    """Fraction of runs in which each feature entered the KW and KW+Corr subsets."""
    frequency = pd.DataFrame(0.0, index=feature_names, columns=["KW", "KW+Corr"])
    for space in ("KW", "KW+Corr"):
        for features in spaces.loc[spaces["space"] == space, "features"]:
            for feature in features.split(", "):
                frequency.loc[feature, space] += 1.0 / n_runs
    return frequency


def chosen_parameters(params):
    """Most frequently selected hyperparameters per space and classifier."""
    grouped = params.groupby(["space", "classifier"], sort=False)
    table = grouped["params"].agg(lambda values: values.value_counts().index[0]).to_frame("most_frequent_params")
    table["times"] = grouped["params"].agg(lambda values: values.value_counts().iloc[0])
    table["mean_seconds"] = grouped["seconds"].mean()
    return table.reset_index()


def curve_peak_lines(curves):
    """Chosen subset size and validation macro-F1 of each fast classifier at that size."""
    lines = []
    for space, frame in curves.groupby("space", sort=False):
        chosen = frame.groupby("run")["chosen"].first()
        mean_curve = frame.groupby(["classifier", "n_features"])["val_score"].mean().unstack()
        at_chosen = mean_curve[int(chosen.median())]
        lines.append(
            f"  {space:<8} size chosen: median {chosen.median():.0f} (range {chosen.min()}-{chosen.max()}); "
            f"mean val F1 at that size: " + ", ".join(f"{name} {at_chosen[name]:.3f}" for name in config.FAST_CLASSIFIERS)
        )
        lines.append(
            f"  {'':<8} best mean val F1 over all sizes: " + ", ".join(f"{name} {mean_curve.loc[name].max():.3f} (size {int(mean_curve.loc[name].idxmax())})" for name in config.FAST_CLASSIFIERS)
        )
    return lines


# ==== Reference-run feature analysis ====


def reference_feature_analysis(partitions, details, figures_dir):
    """Feature ranking, redundancy, PCA and LDA figures on the reference training set, with printed values."""
    X, y, names = partitions["X_train"], partitions["y_train"], partitions["feature_names"]
    kw, auc, correlation = details["kw_ranking"], details["auc_ranking"], details["correlation"]
    pca, kaiser, lda = details["pca"], details["pca_size"], details["lda"]
    selected = details["descriptions"]["KW"]
    rho, merged = ranking_agreement(kw, auc)
    pairs = highly_correlated_pairs(correlation)
    eigenvalues = pca.explained_variance_
    loadings = pca.components_.T
    scalings = lda.scalings_[:, :config.N_CLASSES - 1]

    top_features = list(kw["feature"].head(10))
    plots.plot_feature_relevance(kw, auc, selected, figures_dir / "10_feature_relevance.png")
    plots.plot_auc_heatmap(auc, figures_dir / "12_roc_auc_per_class.png")
    plots.plot_rank_comparison(merged, rho, figures_dir / "13_ranking_agreement.png")
    plots.plot_feature_roc(X, y, names, list(kw["feature"].head(5)), figures_dir / "14_roc_top_features.png")
    plots.plot_correlation_heatmap(correlation.loc[top_features, top_features], figures_dir / "15_correlation_top_features.png", "Correlation of the 10 highest-ranked features", annotate=True)
    plots.plot_scree(eigenvalues, pca.explained_variance_ratio_, kaiser, figures_dir / "16_pca_scree.png")
    plots.plot_loadings(loadings, names, kaiser, figures_dir / "17_pca_loadings.png")
    plots.plot_projection(pca.transform(X)[:, :2], y, figures_dir / "18_pca_projection.png", "First two principal components", ["PC1", "PC2"])
    plots.plot_projection(lda.transform(X), y, figures_dir / "19_lda_projection.png", "The two LDA directions", ["LD1", "LD2"])
    plots.plot_lda_weights(scalings, names, figures_dir / "20_lda_coefficients.png")
    plots.plot_selection_curves(details["curves"].assign(run=config.REFERENCE_RUN), figures_dir / "21_selection_curves_reference_run.png")

    scree = pd.DataFrame({
        "eigenvalue": eigenvalues,
        "explained_%": pca.explained_variance_ratio_ * 100,
        "cumulative_%": np.cumsum(pca.explained_variance_ratio_) * 100,
    }, index=[f"PC{i + 1}" for i in range(len(eigenvalues))])
    top_loadings = [
        f"  PC{i + 1}: " + ", ".join(f"{names[j]} {loadings[j, i]:+.2f}" for j in np.argsort(-np.abs(loadings[:, i]))[:4])
        for i in range(min(5, kaiser))
    ]
    top_lda = [
        f"  LD{i + 1} ({lda.explained_variance_ratio_[i]:.1%} of the between-class variance): "
        + ", ".join(f"{names[j]} {scalings[j, i] / np.abs(scalings[:, i]).max():+.2f}" for j in np.argsort(-np.abs(scalings[:, i]))[:6])
        for i in range(scalings.shape[1])
    ]
    lines = [
        "Kruskal-Wallis ranking on the training set (fig. 10; blue = selected KW subset):",
        *frame_lines(kw[["feature", "H", "p_value"]].set_index("feature"), "{:.4g}"),
        "One-vs-rest ROC-AUC ranking, direction corrected (figs. 10, 12, 14), top 15:",
        *frame_lines(auc.head(15)[["feature", "macro_auc", "auc_Low", "auc_Moderate", "auc_High"]].set_index("feature"), "{:.3f}"),
        f"Spearman correlation between KW and AUC ranks (fig. 13): {rho:.3f}",
        f"Redundant pairs with |r| >= {config.CORRELATION_THRESHOLD} (fig. 15) and the feature removed from each:",
        *frame_lines(pairs, "{:.3f}"),
        *frame_lines(details["removed"], "{:.3f}"),
        f"PCA (fig. 16): Kaiser criterion keeps {kaiser} components, {pca.explained_variance_ratio_[:kaiser].sum():.1%} of the variance; first 10 eigenvalues:",
        *frame_lines(scree.head(10), "{:.3f}"),
        "Largest PCA loadings (fig. 17):",
        *top_loadings,
        "LDA directions and largest normalised coefficients (figs. 19-20):",
        *top_lda,
        "Subset-size selection on the reference run (fig. 21):",
        *curve_peak_lines(details["curves"].assign(run=config.REFERENCE_RUN)),
        f"Reference-run KW subset: {', '.join(selected)}",
        f"Reference-run KW+Corr subset: {', '.join(details['descriptions']['KW+Corr'])}",
    ]
    return {"pca": pca, "kaiser": kaiser, "lda": lda, "lines": lines}


def selection_stability_lines(frequency, spaces):
    """Selection frequency of features and dimensionality of each space over runs (figure 28)."""
    used = frequency[(frequency > 0).any(axis=1)].sort_values(["KW", "KW+Corr"], ascending=False)
    dims = spaces.groupby("space")["n_dims"].agg(["median", "min", "max"]).loc[config.FEATURE_SPACES]
    return [
        "Fraction of runs in which each feature was selected (fig. 28):",
        *frame_lines(used, "{:.1f}"),
        "Dimensionality of each feature space over runs:",
        *frame_lines(dims, "{:.0f}"),
    ]


# ==== Tuning report ====


def compact_value(value):
    """Readable hyperparameter value: 'None' for missing, integers without decimals."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "None"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value


def tuning_pivot(tuning, classifier, parameter, score="val_score", values=None):
    """Space-wise mean score for each value of one hyperparameter."""
    frame = tuning[tuning["classifier"] == classifier].copy()
    frame[parameter] = [compact_value(value) for value in frame[parameter]]
    if values is not None:
        frame = frame[frame[parameter].isin(values)]
    table = frame.pivot_table(index=parameter, columns="space", values=score, aggfunc="mean", sort=False)
    return table[[space for space in config.FEATURE_SPACES if space in table.columns]]


def report_tuning(results, figures_dir, tables_dir):
    """Plot selection and tuning curves, store the chosen hyperparameters and print the curves' values."""
    tuning, curves = results["tuning"], results["curves"]
    chosen = chosen_parameters(results["params"])
    results["params"].to_csv(tables_dir / "hyperparameters_per_run.csv", index=False)

    plots.plot_selection_curves(curves, figures_dir / "21_selection_curves_all_runs.png")
    plots.plot_tuning_train_val(tuning, "kNN", "k", figures_dir / "22_tuning_knn.png", "k (number of neighbours)")
    plots.plot_tuning_train_val(tuning, "SVM-Linear", "C", figures_dir / "23_tuning_svm_linear.png", "C (soft-margin penalty)", log_x=True)
    plots.plot_rbf_heatmaps(tuning, figures_dir / "24_tuning_svm_rbf.png")
    plots.plot_tuning_train_val(tuning, "Decision Tree", "max_depth", figures_dir / "25_tuning_decision_tree.png", "max_depth")
    plots.plot_tuning_train_val(tuning, "Random Forest", "max_depth", figures_dir / "26_tuning_random_forest.png", "max_depth")
    plots.plot_tuning_groups(tuning, "AdaBoost", "n_estimators", "learning_rate", figures_dir / "27_tuning_adaboost.png", "Number of weak learners (stumps)", "learning rate", log_x=True)

    rbf = tuning[tuning["classifier"] == "SVM-RBF"].pivot_table(index=["C", "gamma_factor"], columns="space", values="val_score", aggfunc="mean")[config.FEATURE_SPACES]
    ada = tuning[tuning["classifier"] == "AdaBoost"].pivot_table(index=["learning_rate", "n_estimators"], columns="space", values="val_score", aggfunc="mean")[config.FEATURE_SPACES]
    ada.index = ada.index.set_levels(ada.index.levels[1].astype(int), level=1)
    lines = [
        "Most frequently selected hyperparameters (times selected out of all runs, mean tuning time):",
        *frame_lines(chosen.set_index(["space", "classifier"]), "{:.1f}"),
        "Subset-size curves over all runs (fig. 21):",
        *curve_peak_lines(curves),
        "kNN mean validation macro F1 per k (fig. 22):",
        *frame_lines(tuning_pivot(tuning, "kNN", "k", values=[1, 3, 5, 9, 15, 25, 35, 51, 75, 101]), "{:.3f}"),
        "kNN mean training macro F1 per k (fig. 22):",
        *frame_lines(tuning_pivot(tuning, "kNN", "k", "train_score", values=[1, 3, 5, 9, 15, 25, 35, 51, 75, 101]), "{:.3f}"),
        "Linear SVM mean validation macro F1 per C (fig. 23):",
        *frame_lines(tuning_pivot(tuning, "SVM-Linear", "C"), "{:.3f}"),
        "RBF SVM mean validation macro F1 per (C, gamma multiple of 1/(D Var X)) (fig. 24):",
        *frame_lines(rbf, "{:.3f}"),
        "Decision tree mean validation / training macro F1 per max_depth (fig. 25):",
        *frame_lines(tuning_pivot(tuning, "Decision Tree", "max_depth"), "{:.3f}"),
        *frame_lines(tuning_pivot(tuning, "Decision Tree", "max_depth", "train_score"), "{:.3f}"),
        "Random forest mean validation / training macro F1 per max_depth (fig. 26):",
        *frame_lines(tuning_pivot(tuning, "Random Forest", "max_depth"), "{:.3f}"),
        *frame_lines(tuning_pivot(tuning, "Random Forest", "max_depth", "train_score"), "{:.3f}"),
        "AdaBoost mean validation macro F1 per (learning rate, number of stumps) (fig. 27):",
        *frame_lines(ada, "{:.3f}"),
    ]
    return lines


# ==== Performance report ====


def report_performance(results, figures_dir, tables_dir):
    """Summarise metrics over runs, draw the comparison figures, store key tables and print the values."""
    metrics = results["metrics"]
    summary = summarize_metrics(metrics)
    best_space, best_classifier = select_best_pipeline(summary)
    test_summary = summary[summary["split"] == "test"]
    per_class = per_class_table(metrics, best_space, best_classifier)
    fit = split_summary(metrics, best_space)
    best_row = test_summary[(test_summary["space"] == best_space) & (test_summary["classifier"] == best_classifier)].iloc[0]

    metrics.to_csv(tables_dir / "metrics_per_run.csv", index=False)
    summary.to_csv(tables_dir / "metrics_summary.csv", index=False)
    per_class.to_csv(tables_dir / "best_pipeline_per_class.csv", index=False)
    best_space_predictions = results["predictions"][results["predictions"]["space"] == best_space]
    best_space_predictions[["run", "classifier", "index", "y_true", "y_pred"]].to_csv(tables_dir / "test_predictions_best_space.csv.gz", index=False, compression="gzip")

    plots.plot_metric_heatmap(test_summary, "macro_f1", figures_dir / "30_heatmap_test_macro_f1.png")
    plots.plot_metric_heatmap(test_summary, "macro_auc", figures_dir / "31_heatmap_test_macro_auc.png")
    plots.plot_metric_heatmap(test_summary, "accuracy", figures_dir / "32_heatmap_test_accuracy.png")
    plots.plot_test_boxplots(metrics, "macro_f1", figures_dir / "33_boxplots_test_macro_f1.png")
    for index, space in enumerate(config.FEATURE_SPACES):
        plots.plot_metric_bars(test_summary[test_summary["space"] == space], space, figures_dir / f"34_{index}_metrics_{space.replace('+', '_')}.png")
    plots.plot_fit_analysis(fit, best_space, figures_dir / "35_fit_analysis_best_space.png")
    reference_predictions = results["predictions"]
    reference_predictions = reference_predictions[
        (reference_predictions["space"] == best_space)
        & (reference_predictions["classifier"] == best_classifier)
        & (reference_predictions["run"] == config.REFERENCE_RUN)
    ]
    plots.plot_roc_curves(reference_predictions, f"{best_space} + {best_classifier} (run {config.REFERENCE_RUN})", figures_dir / "36_roc_best_pipeline.png")

    all_metrics = test_summary.set_index(["space", "classifier"]).loc[[(s, c) for s in config.FEATURE_SPACES for c in config.CLASSIFIERS]]
    all_metrics_text = pd.DataFrame({
        config.METRIC_LABELS[m]: [mean_std_text(a, b) for a, b in zip(all_metrics[f"{m}_mean"], all_metrics[f"{m}_std"])]
        for m in config.SUMMARY_METRICS
    }, index=all_metrics.index)
    fit_table = fit.pivot(index="classifier", columns="split", values="mean").loc[config.CLASSIFIERS, ["train", "validation", "test"]]
    lines = [
        "Test macro F1, mean +/- std over runs (fig. 30):",
        *frame_lines(pivot_text(summary, "macro_f1")),
        "Test macro ROC-AUC, mean +/- std over runs (fig. 31):",
        *frame_lines(pivot_text(summary, "macro_auc")),
        "Test accuracy, mean +/- std over runs (fig. 32):",
        *frame_lines(pivot_text(summary, "accuracy")),
        "Test macro F1, median [IQR] over runs (fig. 33):",
        *frame_lines(pivot_text(summary, "macro_f1", "median_iqr")),
        "All test metrics, mean +/- std over runs (figs. 34_x):",
        *frame_lines(all_metrics_text),
        f"Mean macro F1 on training / validation / test sets in the {best_space} space (fig. 35):",
        *frame_lines(fit_table, "{:.3f}"),
        f"Best pipeline (highest mean validation macro F1): {best_space} + {best_classifier}",
        *[
            f"  {config.METRIC_LABELS[m]:<18} mean {best_row[f'{m}_mean']:.4f} +/- {best_row[f'{m}_std']:.4f}   "
            f"median {best_row[f'{m}_median']:.4f} [IQR {best_row[f'{m}_iqr']:.4f}]"
            for m in config.SUMMARY_METRICS
        ],
        "Per-class test metrics of the best pipeline (fig. 36 for the AUC):",
        *frame_lines(per_class.set_index("class"), "{:.3f}"),
        *minimum_risk_report(metrics, summary, results["params"], figures_dir),
    ]
    return summary, best_space, best_classifier, lines


# ==== Minimum-risk report ====


def minimum_risk_report(metrics, summary, params, figures_dir):
    """Compare plain (argmax) and minimum-risk decisions; draw figure 38 and return the printed values."""
    with_posteriors = summary.loc[summary["split"] == "test_minrisk", "classifier"].unique()
    best_space, best_classifier = select_best_pipeline(summary[summary["classifier"].isin(with_posteriors)])
    plain = summary[summary["split"] == "test"].set_index(["space", "classifier"])
    risk = summary[summary["split"] == "test_minrisk"].set_index(["space", "classifier"])
    pairs = [(s, c) for s in config.FEATURE_SPACES for c in config.CLASSIFIERS if (s, c) in risk.index]
    change = pd.DataFrame({
        "plain F1": [plain.loc[p, "macro_f1_mean"] for p in pairs],
        "min-risk F1": [risk.loc[p, "macro_f1_mean"] for p in pairs],
        "plain accuracy": [plain.loc[p, "accuracy_mean"] for p in pairs],
        "min-risk accuracy": [risk.loc[p, "accuracy_mean"] for p in pairs],
    }, index=pd.MultiIndex.from_tuples(pairs, names=["space", "classifier"]))
    change["F1 gain"] = change["min-risk F1"] - change["plain F1"]

    best = metrics[(metrics["space"] == best_space) & (metrics["classifier"] == best_classifier)]
    sensitivity = pd.DataFrame({
        decision: [best.loc[best["split"] == split, f"sensitivity_{name}"].mean() for name in config.CLASS_NAMES]
        for decision, split in (("plain", "test"), ("min-risk", "test_minrisk"))
    }, index=config.CLASS_NAMES)
    weights = params[(params["space"] == best_space) & (params["classifier"] == best_classifier)]["risk_weights"]

    space_rows = change.xs(best_space, level="space")
    plots.plot_minimum_risk(space_rows, sensitivity, f"{best_space} + {best_classifier}", best_space, figures_dir / "38_minimum_risk.png")
    best_gain = change.loc[(best_space, best_classifier)]
    return [
        "Minimum-risk decision: decide argmax lambda_k P(w_k|x), costs (1, lambda_M, lambda_H) tuned on validation (fig. 38).",
        "Test macro F1 and accuracy, plain vs minimum-risk, for every classifier with posterior probabilities:",
        *frame_lines(change, "{:.4f}"),
        f"Largest gains: " + ", ".join(f"{s} + {c} {g:+.4f}" for (s, c), g in change["F1 gain"].nlargest(5).items()),
        f"Best pipeline with posteriors ({best_space} + {best_classifier}): F1 {best_gain['plain F1']:.4f} -> {best_gain['min-risk F1']:.4f}, "
        f"accuracy {best_gain['plain accuracy']:.4f} -> {best_gain['min-risk accuracy']:.4f}; most frequent costs {weights.value_counts().index[0]} "
        f"({weights.value_counts().iloc[0]}/{len(weights)} runs)",
        "Per-class test sensitivity of the best pipeline, plain vs minimum-risk:",
        *frame_lines(sensitivity, "{:.3f}"),
    ]


# ==== Error analysis ====


def aggregated_confusion(predictions, space, classifier):
    """Confusion matrix of one pipeline summed over the test sets of all runs."""
    frame = predictions[(predictions["space"] == space) & (predictions["classifier"] == classifier)]
    return aggregated_confusion_matrix(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy())


def error_type_table(matrix):
    """Share of each (true -> predicted) confusion among all errors."""
    rows = []
    total_errors = matrix.sum() - np.trace(matrix)
    for i, true_name in enumerate(config.CLASS_NAMES):
        for j, predicted_name in enumerate(config.CLASS_NAMES):
            if i != j:
                rows.append({
                    "true": true_name,
                    "predicted": predicted_name,
                    "count": int(matrix[i, j]),
                    "%_of_errors": matrix[i, j] / total_errors * 100,
                    "%_of_true_class": matrix[i, j] / matrix[i].sum() * 100,
                    "adjacent": abs(i - j) == 1,
                })
    return pd.DataFrame(rows)


def classifier_agreement(predictions, space):
    """Number of classifiers (of one space) that misclassify each test prediction instance."""
    frame = predictions[predictions["space"] == space].assign(wrong=lambda t: t["y_true"] != t["y_pred"])
    return frame.groupby(["run", "index"]).agg(n_wrong=("wrong", "sum"), y_true=("y_true", "first")).reset_index()


def error_profile(df, predictions, space, classifier, features):
    """Raw feature values of test patients flagged as correctly or wrongly classified."""
    frame = predictions[(predictions["space"] == space) & (predictions["classifier"] == classifier)]
    profile = df.loc[frame["index"], features].reset_index(drop=True)
    profile["true_class"] = [config.CLASS_NAMES[c] for c in frame["y_true"]]
    profile["predicted_class"] = [config.CLASS_NAMES[c] for c in frame["y_pred"]]
    profile["correct"] = frame["y_true"].to_numpy() == frame["y_pred"].to_numpy()
    profile["run"] = frame["run"].to_numpy()
    profile["index"] = frame["index"].to_numpy()
    return profile


def error_rate_along_axis(axis_values, wrong, n_bins=10):
    """Error rate inside equal-count bins of a one-dimensional score."""
    bins = pd.qcut(axis_values, n_bins)
    return pd.DataFrame({"bin": bins, "wrong": wrong}).groupby("bin", observed=True)["wrong"].agg(["mean", "size"]).rename(columns={"mean": "error_rate", "size": "n"})


def run_error_analysis(df, predictions, reference, best_space, best_classifier, figures_dir):
    """Inspect where and why the selected pipeline fails; draw figures and return printed values."""
    features = config.KEY_FEATURES + ["family_history_diabetes", "waist_circumference_cm", "blood_pressure_systolic"]
    numeric_features = [f for f in features if f != "family_history_diabetes"]
    matrices = {name: aggregated_confusion(predictions, best_space, name) for name in config.CLASSIFIERS}
    best_matrix = matrices[best_classifier]
    errors = error_type_table(best_matrix)
    agreement = classifier_agreement(predictions, best_space)
    agreement_counts = agreement["n_wrong"].value_counts().sort_index()
    profile = error_profile(df, predictions, best_space, best_classifier, features)
    medians = profile.groupby(["true_class", "predicted_class"])[numeric_features].median()
    medians["n"] = profile.groupby(["true_class", "predicted_class"]).size()
    family = profile.assign(fh=profile["family_history_diabetes"].eq("Yes")).groupby(["true_class", "correct"])["fh"].mean().mul(100).unstack()

    reference_run = profile[profile["run"] == config.REFERENCE_RUN].copy()
    test_rows = pd.Series(np.arange(len(reference["indices"][2])), index=reference["indices"][2])
    reference_rows = reference["X_test"][test_rows.loc[reference_run["index"]].to_numpy()]
    ld_scores = reference["lda"].transform(reference_rows)[:, 0]
    y_reference = np.array([config.CLASS_NAMES.index(c) for c in reference_run["true_class"]])
    if np.corrcoef(ld_scores, y_reference)[0, 1] < 0:
        ld_scores = -ld_scores
    wrong_reference = ~reference_run["correct"].to_numpy()
    hard = agreement[agreement["n_wrong"] == len(config.CLASSIFIERS)]

    plots.plot_confusion_matrices(matrices, figures_dir / "40_confusion_matrices_best_space.png")
    plots.plot_error_scatter(reference_run, "fasting_blood_sugar", "hba1c_level", f"{best_space} + {best_classifier} (test set, run {config.REFERENCE_RUN})", figures_dir / "41_errors_hba1c_fbs.png")
    plots.plot_error_scatter(reference_run, "age", "bmi", f"{best_space} + {best_classifier} (test set, run {config.REFERENCE_RUN})", figures_dir / "42_errors_age_bmi.png")
    plots.plot_error_feature_boxplots(profile, ["hba1c_level", "fasting_blood_sugar", "age", "bmi"], figures_dir / "43_errors_feature_boxplots.png")
    plots.plot_error_along_axis(ld_scores, y_reference, wrong_reference, "First LDA direction (LD1, oriented Low -> High)", figures_dir / "44_errors_along_ld1.png")
    plots.plot_classifier_agreement(agreement_counts, len(config.CLASSIFIERS), figures_dir / "45_classifier_error_agreement.png")

    row_percent = pd.DataFrame(best_matrix / best_matrix.sum(axis=1, keepdims=True) * 100, index=[f"true {n}" for n in config.CLASS_NAMES], columns=[f"pred {n}" for n in config.CLASS_NAMES])
    diagonals = pd.DataFrame({name: np.diag(m) / m.sum(axis=1) * 100 for name, m in matrices.items()}, index=config.CLASS_NAMES).T
    lines = [
        f"Confusion matrix of {best_space} + {best_classifier}, all test sets, % of each true class (fig. 40):",
        *frame_lines(row_percent, "{:.1f}"),
        f"Correctly classified % per true class for every classifier of the {best_space} space (fig. 40):",
        *frame_lines(diagonals, "{:.1f}"),
        "Error types of the best pipeline:",
        *frame_lines(errors.set_index(["true", "predicted"]), "{:.2f}"),
        f"Errors between adjacent risk levels: {errors.loc[errors['adjacent'], '%_of_errors'].sum():.1f}%",
        "Median feature values by true and predicted class (figs. 41-43):",
        *frame_lines(medians, "{:.1f}"),
        "Family history (% Yes) by true class for wrong (False) and correct (True) predictions:",
        *frame_lines(family, "{:.1f}"),
        f"Error rate along LD1 in 10 equal-count bins, test set of run {config.REFERENCE_RUN} (fig. 44):",
        *frame_lines(error_rate_along_axis(ld_scores, wrong_reference), "{:.3f}"),
        f"Number of {best_space}-space classifiers that misclassify each test prediction (fig. 45):",
        *frame_lines((agreement_counts / agreement_counts.sum() * 100).rename("% of predictions").to_frame(), "{:.1f}"),
        f"Predictions misclassified by all {len(config.CLASSIFIERS)} classifiers: {len(hard) / len(agreement):.1%}",
    ]
    return lines
