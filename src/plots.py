"""Plotting helpers; every figure is written to disk under results/figures."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import auc, roc_curve

from . import config
from .progress import log

# ==== Style ====

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CLASS_COLORS = dict(zip(config.CLASS_NAMES, SERIES[:3]))
SPLIT_COLORS = {"train": SERIES[0], "validation": SERIES[1], "test": SERIES[2]}
HIGHLIGHT = SERIES[0]
DIMMED = "#c3c2b7"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "sequential_blue", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
DIVERGING = LinearSegmentedColormap.from_list("diverging_blue_red", ["#184f95", "#6da7ec", NEUTRAL, "#ec8f8e", "#a8302f"])


def apply_style():
    """Set a quiet, consistent matplotlib style for every figure."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_SECONDARY,
        "axes.titlecolor": INK,
        "axes.titlesize": 14.5,
        "axes.titleweight": "semibold",
        "axes.labelsize": 13.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "text.color": INK,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 13,
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.fontsize": 12,
        "legend.title_fontsize": 12,
        "figure.titlesize": 15.5,
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def save_figure(fig, path):
    """Write a figure to disk and release its memory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    log(f"saved figure {path.parent.name}/{path.name}")


def subplot_grid(n_panels, n_columns, panel_size=(3.6, 2.8)):
    """Create a grid of axes large enough for n panels, hiding unused ones."""
    n_rows = int(np.ceil(n_panels / n_columns))
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(panel_size[0] * n_columns, panel_size[1] * n_rows), squeeze=False)
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes.flat[:n_panels]


def draw_boxplots(ax, data, labels, colors, orientation="vertical"):
    """Draw thin boxplots with one fill colour per box."""
    parts = ax.boxplot(
        data,
        tick_labels=labels,
        orientation=orientation,
        patch_artist=True,
        widths=0.55,
        flierprops={"marker": "o", "markersize": 2, "markerfacecolor": MUTED, "markeredgecolor": "none", "alpha": 0.4},
        medianprops={"color": INK, "linewidth": 1.4},
        whiskerprops={"color": INK_SECONDARY, "linewidth": 0.9},
        capprops={"color": INK_SECONDARY, "linewidth": 0.9},
        boxprops={"edgecolor": SURFACE, "linewidth": 1.0},
    )
    for patch, color in zip(parts["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    return parts


def draw_heatmap(ax, matrix, row_labels, column_labels, cmap, vmin, vmax, fmt="{:.2f}", annotate=True, font_size=11):
    """Draw an annotated heatmap with ink colour chosen for legibility."""
    values = np.asarray(matrix, dtype=float)
    image = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(column_labels)), column_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate:
        span = vmax - vmin if vmax > vmin else 1.0
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                if np.isnan(values[i, j]):
                    continue
                if cmap is DIVERGING:
                    dark = abs(values[i, j] - (vmin + vmax) / 2) / span > 0.3
                else:
                    dark = (values[i, j] - vmin) / span > 0.55
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=font_size, color="#ffffff" if dark else INK)
    return image


def class_handles():
    """Legend handles for the three risk classes."""
    return [plt.Line2D([0], [0], marker="o", linestyle="", markersize=7, markerfacecolor=CLASS_COLORS[name], markeredgecolor=SURFACE) for name in config.CLASS_NAMES]


def class_legend(ax, location="best"):
    """Add a legend that names the three risk classes."""
    ax.legend(class_handles(), config.CLASS_NAMES, title="Risk", loc=location, title_fontsize=12)


def figure_legend(fig, ax, n_columns=5, top=0.965):
    """Place the legend of one axis above all panels of a figure."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=n_columns, bbox_to_anchor=(0.5, top))


def figure_class_legend(fig):
    """Place a single risk-class legend above all panels of a figure."""
    fig.legend(class_handles(), config.CLASS_NAMES, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.965), title=None)


# ==== Exploratory analysis plots ====


def plot_class_distribution(counts, path):
    """Bar chart of the number of patients in each risk class."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    values = [counts[name] for name in config.CLASS_NAMES]
    bars = ax.bar(config.CLASS_NAMES, values, color=[CLASS_COLORS[name] for name in config.CLASS_NAMES], width=0.6, edgecolor=SURFACE, linewidth=2)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value} ({value / sum(values):.0%})", ha="center", va="bottom", fontsize=11.5, color=INK_SECONDARY)
    ax.set_ylabel("Patients")
    ax.set_title("Class distribution (diabetes risk)")
    ax.grid(axis="x", visible=False)
    save_figure(fig, path)


def plot_missing_values(df, path):
    """Missing-value percentages and the dependence of alcohol missingness on gender and age."""
    missing = df.isna().mean().mul(100)
    missing = missing[missing > 0].sort_values()
    alcohol_missing = df["alcohol_consumption"].isna()
    by_gender = alcohol_missing.groupby(df["gender"]).mean().mul(100)
    age_groups = pd.cut(df["age"], bins=[0, 30, 40, 50, 60, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"])
    by_age = alcohol_missing.groupby(age_groups, observed=True).mean().mul(100)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    axes[0].barh(missing.index, missing.values, color=HIGHLIGHT, height=0.55)
    axes[0].set_xlabel("Missing (%)")
    axes[0].set_title("Missing values per feature")
    axes[1].bar(by_gender.index, by_gender.values, color=HIGHLIGHT, width=0.55)
    axes[1].set_ylabel("Alcohol missing (%)")
    axes[1].set_title("Alcohol missingness by gender")
    axes[2].bar(by_age.index.astype(str), by_age.values, color=HIGHLIGHT, width=0.55)
    axes[2].set_ylabel("Alcohol missing (%)")
    axes[2].set_title("Alcohol missingness by age")
    for ax in axes:
        ax.grid(axis="x" if ax is not axes[0] else "y", visible=False)
    save_figure(fig, path)


def plot_numeric_histograms(df, path):
    """Class-conditional histograms (densities) of every numeric feature."""
    fig, axes = subplot_grid(len(config.NUMERIC_FEATURES), 3, panel_size=(3.1, 2.4))
    for ax, feature in zip(axes, config.NUMERIC_FEATURES):
        bins = np.histogram_bin_edges(df[feature], bins=40)
        for name in config.CLASS_NAMES:
            ax.hist(df.loc[df[config.TARGET_COLUMN] == name, feature], bins=bins, density=True, histtype="step", linewidth=1.6, color=CLASS_COLORS[name], label=name)
        ax.set_title(feature)
        ax.set_ylabel("Density")
    fig.suptitle("Distribution of numeric features per risk class", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figure_class_legend(fig)
    save_figure(fig, path)


def plot_numeric_boxplots(df, path):
    """Class-conditional box plots of every numeric feature."""
    fig, axes = subplot_grid(len(config.NUMERIC_FEATURES), 3, panel_size=(3.1, 2.4))
    for ax, feature in zip(axes, config.NUMERIC_FEATURES):
        data = [df.loc[df[config.TARGET_COLUMN] == name, feature] for name in config.CLASS_NAMES]
        draw_boxplots(ax, data, config.CLASS_NAMES, [CLASS_COLORS[name] for name in config.CLASS_NAMES])
        ax.set_title(feature)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Box plots of numeric features per risk class", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_categorical_by_class(df, path):
    """Stacked class proportions within each level of every categorical feature."""
    features = config.CATEGORICAL_FEATURES
    fig, axes = subplot_grid(len(features), 3, panel_size=(4.2, 3.0))
    for ax, feature in zip(axes, features):
        values = df[feature].fillna("Missing")
        table = pd.crosstab(values, df[config.TARGET_COLUMN], normalize="index")[config.CLASS_NAMES]
        table = table.sort_values("High")
        left = np.zeros(len(table))
        for name in config.CLASS_NAMES:
            ax.barh(table.index.astype(str), table[name], left=left, color=CLASS_COLORS[name], height=0.7, edgecolor=SURFACE, linewidth=1)
            left += table[name].to_numpy()
        ax.set_xlim(0, 1)
        ax.set_title(feature)
        ax.set_xlabel("Proportion of patients")
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Risk class proportions per category", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figure_class_legend(fig)
    save_figure(fig, path)


def plot_correlation_heatmap(correlation, path, title, annotate=False):
    """Diverging heatmap of a Pearson correlation matrix."""
    size = max(5.0, 0.32 * len(correlation) + 2.0)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    image = draw_heatmap(ax, correlation.to_numpy(), list(correlation.index), list(correlation.columns), DIVERGING, -1, 1, annotate=annotate, font_size=8.5)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Pearson r")
    ax.set_title(title)
    save_figure(fig, path)


def plot_scatter_matrix(df, features, path, max_points=3000, seed=config.RANDOM_SEED):
    """Pairwise scatter plots of key features coloured by risk class."""
    sample = df.sample(min(max_points, len(df)), random_state=seed)
    n = len(features)
    fig, axes = plt.subplots(n, n, figsize=(2.4 * n, 2.4 * n))
    for i, row_feature in enumerate(features):
        for j, column_feature in enumerate(features):
            ax = axes[i, j]
            for name in config.CLASS_NAMES:
                subset = sample[sample[config.TARGET_COLUMN] == name]
                if i == j:
                    ax.hist(subset[row_feature], bins=30, density=True, histtype="step", color=CLASS_COLORS[name], linewidth=1.4)
                else:
                    ax.scatter(subset[column_feature], subset[row_feature], s=4, alpha=0.45, color=CLASS_COLORS[name], linewidths=0)
            if i == n - 1:
                ax.set_xlabel(column_feature)
            if j == 0:
                ax.set_ylabel(row_feature)
    fig.suptitle("Scatter matrix of the most relevant features", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    figure_class_legend(fig)
    save_figure(fig, path)


def plot_scatter_3d(df, features, path, max_points=3000, seed=config.RANDOM_SEED):
    """Three-dimensional scatter plot of three features coloured by risk class."""
    sample = df.sample(min(max_points, len(df)), random_state=seed)
    fig = plt.figure(figsize=(6.4, 5.4))
    ax = fig.add_subplot(projection="3d")
    for name in config.CLASS_NAMES:
        subset = sample[sample[config.TARGET_COLUMN] == name]
        ax.scatter(subset[features[0]], subset[features[1]], subset[features[2]], s=4, alpha=0.5, color=CLASS_COLORS[name], label=name, linewidths=0)
    ax.set_xlabel(features[0])
    ax.set_ylabel(features[1])
    ax.set_zlabel(features[2])
    ax.legend(title="Risk", markerscale=3)
    ax.set_title("3D view of the key clinical features")
    save_figure(fig, path)


# ==== Feature selection plots ====


def plot_feature_relevance(kw_table, auc_table, selected, path):
    """Kruskal-Wallis H and macro ROC-AUC of every feature side by side, highlighting the selected subset."""
    ordered = kw_table.sort_values("H", ascending=False)
    features = list(ordered["feature"])
    auc_values = auc_table.set_index("feature").loc[features, "macro_auc"]
    colors = [HIGHLIGHT if feature in selected else DIMMED for feature in features]
    positions = np.arange(len(features))
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 6.2), sharex=True)
    axes[0].bar(positions, ordered["H"], color=colors, width=0.7)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("KW H (log)")
    axes[0].set_title("Kruskal-Wallis test")
    axes[1].bar(positions, auc_values - 0.5, bottom=0.5, color=colors, width=0.7)
    axes[1].set_ylim(0.5, 0.9)
    axes[1].set_ylabel("Macro AUC")
    axes[1].set_title("One-vs-rest ROC-AUC")
    axes[1].set_xticks(positions, features, rotation=90)
    axes[1].tick_params(axis="x", labelsize=11.5)
    for ax in axes:
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.7, len(features) - 0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, color=HIGHLIGHT), plt.Rectangle((0, 0), 1, 1, color=DIMMED)]
    axes[0].legend(handles, ["Selected (KW subset)", "Not selected"], loc="upper right")
    fig.suptitle("Feature relevance on the training set (sorted by H)", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_auc_heatmap(table, path, top=20):
    """Heatmap of the one-vs-rest AUC of each feature for each class."""
    top_table = table.head(top)
    columns = [f"auc_{name}" for name in config.CLASS_NAMES] + ["macro_auc"]
    fig, ax = plt.subplots(figsize=(5.2, 0.28 * len(top_table) + 1.6))
    image = draw_heatmap(ax, top_table[columns].to_numpy(), list(top_table["feature"]), config.CLASS_NAMES + ["Macro"], SEQUENTIAL, 0.5, 1.0)
    fig.colorbar(image, ax=ax, shrink=0.7, label="AUC (direction corrected)")
    ax.set_title(f"One-vs-rest ROC-AUC (top {len(top_table)} features)")
    save_figure(fig, path)


def plot_rank_comparison(merged, rho, path, label_top=8):
    """Scatter of Kruskal-Wallis rank against AUC rank for every feature."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([1, len(merged)], [1, len(merged)], color=AXIS, linewidth=1)
    ax.scatter(merged["rank_kw"], merged["rank_auc"], s=28, color=HIGHLIGHT, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    for _, row in merged.nsmallest(label_top, "rank_kw").iterrows():
        ax.annotate(row["feature"], (row["rank_kw"], row["rank_auc"]), xytext=(5, -2), textcoords="offset points", fontsize=11, color=INK_SECONDARY)
    ax.set_xlabel("Kruskal-Wallis rank")
    ax.set_ylabel("ROC-AUC rank")
    ax.set_title(f"Feature ranking agreement (Spearman rho = {rho:.3f})")
    save_figure(fig, path)


def plot_feature_roc(X, y, feature_names, features, path):
    """One-vs-rest ROC curves of individual features (one panel per class)."""
    fig, axes = plt.subplots(1, config.N_CLASSES, figsize=(11.5, 3.8))
    for code, (ax, class_name) in enumerate(zip(axes, config.CLASS_NAMES)):
        positives = y == code
        for color, feature in zip(SERIES, features):
            values = X[:, feature_names.index(feature)]
            fpr, tpr, _ = roc_curve(positives, values)
            if auc(fpr, tpr) < 0.5:
                fpr, tpr, _ = roc_curve(positives, -values)
            ax.plot(fpr, tpr, color=color, linewidth=1.8, label=f"{feature} ({auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
        ax.set_title(f"{class_name} vs rest")
        ax.set_xlabel("1 - Specificity (FPR)")
        ax.set_ylabel("Sensitivity (TPR)")
        ax.legend(loc="lower right", fontsize=11)
    fig.suptitle("ROC curves of the top-ranked features", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_selection_frequency(frequency, path):
    """How often each feature is selected across runs, for both selection pipelines."""
    ordered = frequency.sort_values(["KW", "KW+Corr"])
    positions = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(6.4, max(4.0, 0.22 * len(ordered) + 1.2)))
    ax.barh(positions + 0.2, ordered["KW"], height=0.38, color=SERIES[0], label="KW")
    ax.barh(positions - 0.2, ordered["KW+Corr"], height=0.38, color=SERIES[1], label="KW+Corr")
    ax.set_yticks(positions, ordered.index)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Fraction of runs in which the feature was selected")
    ax.set_title("Feature selection stability across runs")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save_figure(fig, path)


# ==== Dimensionality reduction plots ====


def plot_scree(eigenvalues, explained_ratio, kaiser_components, path):
    """Scree plot with the Kaiser line and the cumulative explained variance."""
    components = np.arange(1, len(eigenvalues) + 1)
    cumulative = np.cumsum(explained_ratio) * 100
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3))
    axes[0].plot(components, eigenvalues, marker="o", color=HIGHLIGHT, markersize=4)
    axes[0].axhline(1.0, color=SERIES[1], linewidth=1.2)
    axes[0].text(len(components), 1.12, "Kaiser line", ha="right", va="bottom", fontsize=11, color=INK_SECONDARY)
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Eigenvalue (variance)")
    axes[0].set_title(f"Scree plot (Kaiser: {kaiser_components} PCs)")
    axes[1].plot(components, cumulative, marker="o", color=HIGHLIGHT, markersize=4)
    axes[1].axvline(kaiser_components, color=SERIES[1], linewidth=1.2)
    axes[1].text(kaiser_components + 0.4, 5, f"{cumulative[kaiser_components - 1]:.1f}% retained", fontsize=11, color=INK_SECONDARY)
    axes[1].set_ylim(0, 102)
    axes[1].set_xlabel("Number of principal components")
    axes[1].set_ylabel("Cumulative variance (%)")
    axes[1].set_title("Variance preserved")
    save_figure(fig, path)


def plot_projection(Z, y, path, title, axis_labels, max_points=4000, seed=config.RANDOM_SEED):
    """Two-dimensional scatter of projected data coloured by risk class."""
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(Z), size=min(max_points, len(Z)), replace=False)
    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    for code, name in enumerate(config.CLASS_NAMES):
        mask = y[keep] == code
        ax.scatter(Z[keep][mask, 0], Z[keep][mask, 1], s=6, alpha=0.5, color=CLASS_COLORS[name], linewidths=0)
    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_title(title)
    class_legend(ax)
    save_figure(fig, path)


def plot_loadings(eigenvectors, feature_names, n_components, path):
    """Heatmap of the principal component loadings (eigenvector coefficients)."""
    n_components = min(n_components, eigenvectors.shape[1])
    fig, ax = plt.subplots(figsize=(0.45 * n_components + 4.0, 0.24 * len(feature_names) + 1.6))
    image = draw_heatmap(ax, eigenvectors[:, :n_components], feature_names, [f"PC{i + 1}" for i in range(n_components)], DIVERGING, -1, 1, annotate=False)
    fig.colorbar(image, ax=ax, shrink=0.6, label="Loading")
    ax.tick_params(axis="y", labelsize=11)
    ax.set_title("PCA loadings of the retained components")
    save_figure(fig, path)


def plot_lda_weights(scalings, feature_names, path, top=15):
    """Bar chart of the largest LDA discriminant coefficients for each direction."""
    fig, axes = plt.subplots(1, scalings.shape[1], figsize=(5.2 * scalings.shape[1], 0.26 * top + 1.6))
    for index, ax in enumerate(np.atleast_1d(axes)):
        weights = pd.Series(scalings[:, index] / np.abs(scalings[:, index]).max(), index=feature_names)
        weights = weights.reindex(weights.abs().sort_values().index[-top:])
        ax.barh(weights.index, weights.values, color=[SERIES[0] if value >= 0 else SERIES[7] for value in weights.values], height=0.6)
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(f"LD{index + 1} coefficients (normalised)")
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save_figure(fig, path)


# ==== Tuning and selection curve plots ====


def band_line(ax, frame, x_column, y_column, color, label, positions=None):
    """Plot the mean across runs with a shaded +/- one standard deviation band."""
    grouped = frame.groupby(x_column, dropna=False)[y_column].agg(["mean", "std"]).reset_index()
    x_values = positions if positions is not None else grouped[x_column]
    ax.plot(x_values, grouped["mean"], color=color, marker="o", markersize=3.5, label=label)
    ax.fill_between(x_values, grouped["mean"] - grouped["std"].fillna(0), grouped["mean"] + grouped["std"].fillna(0), color=color, alpha=0.15, linewidth=0)
    return grouped


def plot_selection_curves(curves, path):
    """Validation macro-F1 versus number of retained features or components."""
    spaces = ["KW", "KW+Corr", "PCA"]
    titles = {"KW": "KW ranking", "KW+Corr": "KW without redundancy", "PCA": "Principal components"}
    fig, axes = plt.subplots(1, len(spaces), figsize=(10.0, 3.7), sharey=True)
    for ax, space in zip(axes, spaces):
        subset = curves[curves["space"] == space]
        for color, name in zip(SERIES, config.FAST_CLASSIFIERS):
            band_line(ax, subset[subset["classifier"] == name], "n_features", "val_score", color, name)
        chosen = subset.groupby("run")["chosen"].first()
        ax.axvline(chosen.median(), color=INK_SECONDARY, linewidth=1)
        criterion = "Kaiser" if space == "PCA" else "chosen"
        ax.text(chosen.median() + 0.6, ax.get_ylim()[0] + 0.015, f"{criterion}: {chosen.median():.0f} ({chosen.min()}-{chosen.max()})", fontsize=11, color=INK_SECONDARY)
        ax.set_title(titles[space])
        ax.set_xlabel("Number of features" if space != "PCA" else "Number of components")
    axes[0].set_ylabel("Validation macro F1")
    fig.suptitle("Validation performance of the parameter-free classifiers versus subset size", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    figure_legend(fig, axes[0], top=0.935)
    save_figure(fig, path)


def plot_tuning_train_val(tuning, classifier, parameter, path, xlabel, log_x=False):
    """Training and validation macro-F1 versus one hyperparameter, one panel per feature space."""
    subset = tuning[tuning["classifier"] == classifier].copy()
    subset[parameter] = subset[parameter].astype(object).where(subset[parameter].notna(), "None")
    levels = list(dict.fromkeys(subset[parameter]))
    numeric_levels = all(isinstance(level, (int, float, np.integer, np.floating)) for level in levels)
    fig, axes = subplot_grid(len(config.FEATURE_SPACES), 3, panel_size=(3.3, 2.6))
    for ax, space in zip(axes, config.FEATURE_SPACES):
        frame = subset[subset["space"] == space]
        positions = levels if numeric_levels else list(range(len(levels)))
        mapping = dict(zip(levels, positions))
        frame = frame.assign(position=frame[parameter].map(mapping))
        band_line(ax, frame, "position", "train_score", SPLIT_COLORS["train"], "Training")
        band_line(ax, frame, "position", "val_score", SPLIT_COLORS["validation"], "Validation")
        if log_x:
            ax.set_xscale("log")
        if not numeric_levels:
            labels = [f"{level:g}" if isinstance(level, (int, float, np.integer, np.floating)) else str(level) for level in levels]
            ax.set_xticks(positions, labels)
        ax.set_title(space)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Macro F1")
    fig.suptitle(f"{classifier}: model fit versus {xlabel}", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figure_legend(fig, axes[0])
    save_figure(fig, path)


def plot_tuning_groups(tuning, classifier, parameter, group, path, xlabel, group_label, log_x=False):
    """Validation macro-F1 versus one hyperparameter, one line per value of another."""
    subset = tuning[tuning["classifier"] == classifier]
    fig, axes = subplot_grid(len(config.FEATURE_SPACES), 3, panel_size=(3.3, 2.6))
    for ax, space in zip(axes, config.FEATURE_SPACES):
        frame = subset[subset["space"] == space]
        for color, level in zip(SERIES, sorted(frame[group].unique())):
            band_line(ax, frame[frame[group] == level], parameter, "val_score", color, f"{group_label} = {level}")
        if log_x:
            ax.set_xscale("log")
        ax.set_title(space)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Validation macro F1")
    fig.suptitle(f"{classifier}: validation performance", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figure_legend(fig, axes[0])
    save_figure(fig, path)


def plot_rbf_heatmaps(tuning, path):
    """Mean validation macro-F1 over the (C, gamma) grid of the RBF SVM per feature space."""
    subset = tuning[tuning["classifier"] == "SVM-RBF"]
    fig, axes = subplot_grid(len(config.FEATURE_SPACES), 3, panel_size=(3.4, 2.7))
    vmin, vmax = subset.groupby(["space", "C", "gamma_factor"])["val_score"].mean().agg(["min", "max"])
    for ax, space in zip(axes, config.FEATURE_SPACES):
        table = subset[subset["space"] == space].pivot_table(index="C", columns="gamma_factor", values="val_score", aggfunc="mean")
        draw_heatmap(ax, table.to_numpy(), [f"C={c:g}" for c in table.index], [f"{g:g} x ref" for g in table.columns], SEQUENTIAL, vmin, vmax, fmt="{:.3f}")
        ax.set_xticklabels([f"{g:g} x ref" for g in table.columns], rotation=0, ha="center")
        ax.set_title(space)
        ax.set_xlabel("gamma (multiple of 1 / (D Var X))")
    fig.suptitle("SVM-RBF: mean validation macro F1", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


# ==== Performance plots ====


def plot_metric_heatmap(summary, metric, path):
    """Classifier x feature space heatmap of the mean test metric (+/- std)."""
    mean_table = summary.pivot(index="classifier", columns="space", values=f"{metric}_mean").loc[config.CLASSIFIERS, config.FEATURE_SPACES]
    std_table = summary.pivot(index="classifier", columns="space", values=f"{metric}_std").loc[config.CLASSIFIERS, config.FEATURE_SPACES]
    fig, ax = plt.subplots(figsize=(1.25 * len(config.FEATURE_SPACES) + 2.4, 5.6))
    vmin, vmax = np.nanmin(mean_table.to_numpy()), np.nanmax(mean_table.to_numpy())
    image = draw_heatmap(ax, mean_table.to_numpy(), config.CLASSIFIERS, config.FEATURE_SPACES, SEQUENTIAL, vmin, vmax, annotate=False)
    span = vmax - vmin if vmax > vmin else 1.0
    for i in range(mean_table.shape[0]):
        for j in range(mean_table.shape[1]):
            value = mean_table.iloc[i, j]
            ax.text(j, i, f"{value:.3f}\n+/-{std_table.iloc[i, j]:.3f}", ha="center", va="center", fontsize=11, color="#ffffff" if (value - vmin) / span > 0.55 else INK)
    ax.set_xticklabels(config.FEATURE_SPACES, rotation=0, ha="center")
    fig.colorbar(image, ax=ax, shrink=0.8, label=f"Mean test {config.METRIC_LABELS[metric]}")
    ax.set_title(f"Test {config.METRIC_LABELS[metric]} (mean +/- std over runs)")
    save_figure(fig, path)


def plot_test_boxplots(metrics, metric, path):
    """Distribution over runs of a test metric per classifier and space."""
    test = metrics[metrics["split"] == "test"]
    fig, axes = subplot_grid(len(config.FEATURE_SPACES), 3, panel_size=(4.6, 3.4))
    low, high = test[metric].min(), test[metric].max()
    for ax, space in zip(axes, config.FEATURE_SPACES):
        frame = test[test["space"] == space]
        data = [frame.loc[frame["classifier"] == name, metric] for name in config.CLASSIFIERS]
        draw_boxplots(ax, data, config.CLASSIFIERS, [HIGHLIGHT] * len(data), orientation="horizontal")
        ax.set_xlim(low - 0.01, high + 0.01)
        ax.invert_yaxis()
        ax.set_title(space)
        ax.set_xlabel(f"Test {config.METRIC_LABELS[metric]}")
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Test {config.METRIC_LABELS[metric]} across runs", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_metric_bars(summary_space, space, path):
    """Mean +/- std of every reported test metric for each classifier in one feature space."""
    fig, axes = subplot_grid(len(config.SUMMARY_METRICS), 3, panel_size=(4.0, 3.2))
    frame = summary_space.set_index("classifier").loc[config.CLASSIFIERS]
    for ax, metric in zip(axes, config.SUMMARY_METRICS):
        means, stds = frame[f"{metric}_mean"], frame[f"{metric}_std"]
        ax.barh(config.CLASSIFIERS, means, xerr=stds, color=HIGHLIGHT, height=0.6, error_kw={"ecolor": INK_SECONDARY, "elinewidth": 1, "capsize": 2})
        ax.set_xlim(max(0.0, means.min() - 0.1), min(1.0, (means + stds).max() + 0.02))
        ax.invert_yaxis()
        ax.set_title(config.METRIC_LABELS[metric])
        ax.tick_params(axis="y", labelsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Test performance in the {space} feature space (mean +/- std)", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_fit_analysis(split_summary, space, path):
    """Training, validation and test macro-F1 for each classifier (over/under-fitting check)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    positions = np.arange(len(config.CLASSIFIERS))
    offsets = {"train": -0.22, "validation": 0.0, "test": 0.22}
    for split, offset in offsets.items():
        frame = split_summary[split_summary["split"] == split].set_index("classifier").loc[config.CLASSIFIERS]
        ax.errorbar(frame["mean"], positions + offset, xerr=frame["std"], fmt="o", markersize=6, color=SPLIT_COLORS[split], markeredgecolor=SURFACE, ecolor=SPLIT_COLORS[split], elinewidth=1, label=split.capitalize())
    ax.set_yticks(positions, config.CLASSIFIERS)
    ax.invert_yaxis()
    ax.set_xlabel("Macro F1 (mean +/- std over runs)")
    ax.set_title(f"Model fit in the {space} feature space")
    ax.legend(loc="lower left")
    save_figure(fig, path)


def plot_roc_curves(predictions, title, path):
    """One-vs-rest ROC curves of a classifier's test scores."""
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for code, name in enumerate(config.CLASS_NAMES):
        fpr, tpr, _ = roc_curve(predictions["y_true"].to_numpy() == code, predictions[f"score_{name}"].to_numpy())
        ax.plot(fpr, tpr, color=CLASS_COLORS[name], label=f"{name} vs rest (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    ax.set_xlabel("1 - Specificity (FPR)")
    ax.set_ylabel("Sensitivity (TPR)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    save_figure(fig, path)


def plot_confusion_matrices(matrices, path, n_columns=5):
    """Row-normalised confusion matrices (small multiples)."""
    fig, axes = subplot_grid(len(matrices), n_columns, panel_size=(3.0, 2.8))
    for ax, (title, matrix) in zip(axes, matrices.items()):
        normalised = matrix / matrix.sum(axis=1, keepdims=True)
        draw_heatmap(ax, normalised, config.CLASS_NAMES, config.CLASS_NAMES, SEQUENTIAL, 0, 1, fmt="{:.2f}", font_size=12.5)
        ax.set_xticklabels(config.CLASS_NAMES, rotation=0, ha="center")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    fig.suptitle("Confusion matrices on the test sets (all runs, row-normalised)", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def dumbbell(ax, labels, before, after, colors=None):
    """Horizontal dumbbells from a 'before' value (grey) to an 'after' value (accent)."""
    positions = np.arange(len(labels))
    for p, a, b in zip(positions, before, after):
        ax.plot([a, b], [p, p], color=AXIS, linewidth=2.5, zorder=1)
    ax.scatter(before, positions, s=70, color=DIMMED, edgecolors=SURFACE, linewidths=1.5, zorder=2, label="Plain Bayes rule (argmax)")
    ax.scatter(after, positions, s=80, color=SERIES[0], edgecolors=SURFACE, linewidths=1.5, zorder=3, label="Minimum-risk rule")
    ax.set_yticks(positions, labels)
    if colors:
        for tick, color in zip(ax.get_yticklabels(), colors):
            tick.set_color(color)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def plot_minimum_risk(space_rows, sensitivity, best_label, space, path):
    """Macro-F1 of each classifier and per-class sensitivity of the best pipeline, plain vs minimum-risk."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.35, 1]})
    dumbbell(axes[0], list(space_rows.index), space_rows["plain F1"], space_rows["min-risk F1"])
    axes[0].set_xlabel("Test macro F1 (mean over runs)")
    axes[0].set_title(f"Classifiers in the {space} space")
    dumbbell(axes[1], list(sensitivity.index), sensitivity["plain"], sensitivity["min-risk"], [CLASS_COLORS[name] for name in sensitivity.index])
    axes[1].set_xlabel("Test sensitivity (mean over runs)")
    axes[1].set_title(f"Per class: {best_label}")
    fig.suptitle("Minimum-risk decision with costs tuned on validation", fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    figure_legend(fig, axes[0], n_columns=2, top=0.93)
    save_figure(fig, path)


# ==== Error analysis plots ====


def plot_error_scatter(frame, x_feature, y_feature, title, path):
    """Test patients in a two-feature plane, with misclassified patients highlighted."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), sharex=True, sharey=True)
    for name in config.CLASS_NAMES:
        subset = frame[frame["true_class"] == name]
        axes[0].scatter(subset[x_feature], subset[y_feature], s=6, alpha=0.5, color=CLASS_COLORS[name], linewidths=0)
    correct = frame[frame["correct"]]
    wrong = frame[~frame["correct"]]
    axes[1].scatter(correct[x_feature], correct[y_feature], s=5, color=DIMMED, alpha=0.5, linewidths=0, label="Correct")
    for name in config.CLASS_NAMES:
        subset = wrong[wrong["true_class"] == name]
        axes[1].scatter(subset[x_feature], subset[y_feature], s=14, marker="x", color=CLASS_COLORS[name], linewidths=1.1, label=f"Missed {name}")
    axes[0].set_title("True risk class")
    axes[1].set_title("Misclassified patients (colour = true class)")
    for ax in axes:
        ax.set_xlabel(x_feature)
    axes[0].set_ylabel(y_feature)
    class_legend(axes[0], "upper left")
    axes[1].legend(loc="upper left", markerscale=1.5)
    fig.suptitle(title, fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_error_feature_boxplots(frame, features, path):
    """Feature distributions of correctly and wrongly classified patients within each true class."""
    fig, axes = subplot_grid(len(features), 2, panel_size=(5.0, 3.2))
    for ax, feature in zip(axes, features):
        data, labels, colors = [], [], []
        for name in config.CLASS_NAMES:
            for correct in (True, False):
                subset = frame[(frame["true_class"] == name) & (frame["correct"] == correct)]
                data.append(subset[feature])
                labels.append(f"{name}\n{'ok' if correct else 'error'}")
                colors.append(CLASS_COLORS[name] if correct else DIMMED)
        draw_boxplots(ax, data, labels, colors)
        ax.set_title(feature)
        ax.tick_params(axis="x", labelsize=11)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Correct vs misclassified patients per true class (grey = errors)", fontweight="semibold")
    fig.tight_layout()
    save_figure(fig, path)


def plot_error_along_axis(axis_values, y_true, wrong, axis_label, path, n_bins=30):
    """Class densities along a discriminant axis and the error rate in each bin."""
    edges = np.quantile(axis_values, np.linspace(0, 1, n_bins + 1))
    centres = (edges[:-1] + edges[1:]) / 2
    bins = np.clip(np.digitize(axis_values, edges[1:-1]), 0, n_bins - 1)
    error_rate = np.array([wrong[bins == b].mean() if np.any(bins == b) else np.nan for b in range(n_bins)])
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
    hist_edges = np.histogram_bin_edges(axis_values, bins=60)
    for code, name in enumerate(config.CLASS_NAMES):
        axes[0].hist(axis_values[y_true == code], bins=hist_edges, histtype="step", linewidth=1.6, color=CLASS_COLORS[name], label=name)
    axes[0].set_ylabel("Patients")
    axes[0].set_title("Class overlap along the discriminant axis")
    class_legend(axes[0], "upper right")
    axes[1].plot(centres, error_rate * 100, color=SERIES[7], marker="o", markersize=3.5)
    axes[1].set_ylabel("Error rate (%)")
    axes[1].set_xlabel(axis_label)
    axes[1].set_title("Where the classifier fails")
    save_figure(fig, path)


def plot_classifier_agreement(counts, n_classifiers, path):
    """Histogram of how many classifiers misclassify each test patient."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    values = counts.reindex(range(n_classifiers + 1), fill_value=0)
    ax.bar(values.index, values.values / values.values.sum() * 100, color=HIGHLIGHT, width=0.7)
    ax.set_xticks(values.index)
    ax.set_xlabel("Number of classifiers that misclassify the patient")
    ax.set_ylabel("Test predictions (%)")
    ax.set_title("Agreement of errors across classifiers")
    ax.grid(axis="x", visible=False)
    save_figure(fig, path)
