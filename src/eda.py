"""Exploratory data analysis: figures plus the printed numbers behind them."""

import pandas as pd

from . import config, plots
from .data import encoded_dataframe, split_features_target
from .feature_selection import correlation_table, highly_correlated_pairs
from .progress import frame_lines

# ==== Descriptive summaries ====


def class_distribution_lines(df):
    """Class counts and proportions (figure 01)."""
    counts = df[config.TARGET_COLUMN].value_counts().reindex(config.CLASS_NAMES)
    return ["Class distribution (fig. 01): " + ", ".join(f"{name} = {count} ({count / len(df):.1%})" for name, count in counts.items())]


def missing_value_lines(df):
    """Missing percentages and alcohol missingness by gender and age group (figure 02)."""
    missing = df.isna().mean().mul(100)
    missing = missing[missing > 0].round(2)
    alcohol_missing = df["alcohol_consumption"].isna()
    by_gender = alcohol_missing.groupby(df["gender"]).mean().mul(100)
    age_groups = pd.cut(df["age"], bins=[0, 30, 40, 50, 60, 120], labels=["<30", "30-39", "40-49", "50-59", "60+"])
    by_age = alcohol_missing.groupby(age_groups, observed=True).mean().mul(100)
    return [
        "Missing values (fig. 02): " + ", ".join(f"{name} = {value:.2f}%" for name, value in missing.items()),
        "  alcohol missing by gender: " + ", ".join(f"{name} {value:.1f}%" for name, value in by_gender.items()),
        "  alcohol missing by age:    " + ", ".join(f"{name} {value:.1f}%" for name, value in by_age.items()),
    ]


def numeric_summary_lines(df):
    """Overall statistics and per-class medians [Q1-Q3] of numeric features (figures 03-04)."""
    overall = df[config.NUMERIC_FEATURES].describe().T[["mean", "std", "min", "max"]]
    overall["skewness"] = df[config.NUMERIC_FEATURES].skew()
    quartiles = df.groupby(config.TARGET_COLUMN)[config.NUMERIC_FEATURES].quantile([0.25, 0.5, 0.75])
    per_class = pd.DataFrame(index=config.NUMERIC_FEATURES)
    for name in config.CLASS_NAMES:
        per_class[name] = [
            f"{quartiles.loc[(name, 0.5), f]:.1f} [{quartiles.loc[(name, 0.25), f]:.1f}-{quartiles.loc[(name, 0.75), f]:.1f}]"
            for f in config.NUMERIC_FEATURES
        ]
    outliers = {}
    for feature in config.NUMERIC_FEATURES:
        q1, q3 = df[feature].quantile([0.25, 0.75])
        iqr = q3 - q1
        mild = ((df[feature] < q1 - 1.5 * iqr) | (df[feature] > q3 + 1.5 * iqr)).sum()
        extreme = ((df[feature] < q1 - 3 * iqr) | (df[feature] > q3 + 3 * iqr)).sum()
        outliers[feature] = f"{mild} / {extreme}"
    overall["outliers (1.5 IQR / 3 IQR)"] = pd.Series(outliers)
    return [
        "Numeric features, overall statistics and outliers (figs. 03-04):",
        *frame_lines(overall, "{:.2f}"),
        "Numeric features, median [Q1-Q3] per class (fig. 04):",
        *frame_lines(per_class),
    ]


def categorical_lines(df):
    """Risk-class percentages for each level of the categorical features (figure 05)."""
    lines = ["Categorical features, % Low / Moderate / High per level (fig. 05):"]
    for feature in config.CATEGORICAL_FEATURES:
        values = df[feature].fillna("Missing")
        table = pd.crosstab(values, df[config.TARGET_COLUMN], normalize="index")[config.CLASS_NAMES] * 100
        if feature == "city":
            lines.append(f"  {feature}: High-risk share ranges from {table['High'].min():.1f}% ({table['High'].idxmin()}) to {table['High'].max():.1f}% ({table['High'].idxmax()}) across {len(table)} cities")
            continue
        levels = ", ".join(f"{level} {row['Low']:.0f}/{row['Moderate']:.0f}/{row['High']:.0f}" for level, row in table.iterrows())
        lines.append(f"  {feature}: {levels}")
    return lines


def correlation_lines(correlation, pairs):
    """Numeric correlation matrix and highly correlated encoded pairs (figures 06-07)."""
    numeric = correlation.loc[config.NUMERIC_FEATURES, config.NUMERIC_FEATURES]
    return [
        "Pearson correlation between numeric features (fig. 06):",
        *frame_lines(numeric, "{:.2f}"),
        f"Encoded feature pairs with |r| >= {config.CORRELATION_THRESHOLD} (fig. 07):",
        *frame_lines(pairs, "{:.3f}"),
    ]


# ==== Orchestration ====


def run_eda(df, figures_dir):
    """Draw every exploratory figure and return the printed lines that describe them."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    X, _ = split_features_target(df)
    encoded = encoded_dataframe(X)
    correlation = correlation_table(encoded.to_numpy(), list(encoded.columns))
    pairs = highly_correlated_pairs(correlation)

    plots.plot_class_distribution(df[config.TARGET_COLUMN].value_counts(), figures_dir / "01_class_distribution.png")
    plots.plot_missing_values(df, figures_dir / "02_missing_values.png")
    plots.plot_numeric_histograms(df, figures_dir / "03_numeric_histograms.png")
    plots.plot_numeric_boxplots(df, figures_dir / "04_numeric_boxplots.png")
    plots.plot_categorical_by_class(df, figures_dir / "05_categorical_by_class.png")
    plots.plot_correlation_heatmap(correlation.loc[config.NUMERIC_FEATURES, config.NUMERIC_FEATURES], figures_dir / "06_correlation_numeric.png", "Correlation between numeric features", annotate=True)
    plots.plot_correlation_heatmap(correlation, figures_dir / "07_correlation_all_encoded.png", "Correlation between all encoded features")
    plots.plot_scatter_matrix(df, config.KEY_FEATURES, figures_dir / "08_scatter_matrix.png")
    plots.plot_scatter_3d(df, ["fasting_blood_sugar", "hba1c_level", "age"], figures_dir / "09_scatter_3d.png")
    return [
        f"Dataset: {config.DATA_SOURCE}  Patients: {len(df)}  Columns: {df.shape[1]} (17 features, patient_id, target)",
        *class_distribution_lines(df),
        *missing_value_lines(df),
        *numeric_summary_lines(df),
        *categorical_lines(df),
        *correlation_lines(correlation, pairs),
    ]
