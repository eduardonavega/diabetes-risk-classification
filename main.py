"""Diabetes risk prediction: complete machine learning pipeline (Machine Learning 2026/2027).

Generative AI disclosure: the generative AI assistant Claude (Anthropic) was used in this project.
"""

import argparse
import time
import warnings

import pandas as pd

from src import config, plots
from src.analysis import (
    reference_feature_analysis,
    report_performance,
    report_tuning,
    run_error_analysis,
    selection_frequency,
    selection_stability_lines,
)
from src.data import load_dataset, partition_summary, prepare_partitions, split_features_target
from src.eda import run_eda
from src.experiment import build_feature_spaces, run_experiments
from src.progress import elapsed, frame_lines, log, reset_log, section

# ==== Command line ====


def parse_arguments():
    """Read the number of runs, parallel jobs and optional skips from the command line."""
    parser = argparse.ArgumentParser(description="Diabetes risk prediction pipeline")
    parser.add_argument("--runs", type=int, default=config.N_RUNS, help="number of repeated train/validation/test runs")
    parser.add_argument("--jobs", type=int, default=config.N_JOBS, help="number of runs executed in parallel")
    parser.add_argument("--skip-eda", action="store_true", help="skip the exploratory analysis figures")
    return parser.parse_args()


# ==== Output folders ====


def prepare_output_folders():
    """Create the results folder tree and return the figure and table locations."""
    folders = {
        "eda": config.FIGURES_DIR / "1_eda",
        "features": config.FIGURES_DIR / "2_feature_analysis",
        "tuning": config.FIGURES_DIR / "3_tuning",
        "performance": config.FIGURES_DIR / "4_performance",
        "errors": config.FIGURES_DIR / "5_error_analysis",
        "tables": config.TABLES_DIR,
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    return folders


# ==== Main pipeline ====


def main():
    """Run EDA, feature analysis, repeated experiments, reporting and error analysis."""
    warnings.filterwarnings("ignore", message="Variables are collinear")
    start = time.time()
    args = parse_arguments()
    plots.apply_style()
    folders = prepare_output_folders()
    reset_log()
    blocks = []
    log(f"pipeline started | dataset = {config.DATA_SOURCE} | runs = {args.runs} | parallel jobs = {args.jobs}")

    stage = time.time()
    df = load_dataset()
    X_raw, y = split_features_target(df)
    log(f"[1/7] dataset loaded ({config.DATA_SOURCE}): {df.shape[0]} patients x {df.shape[1]} columns ({elapsed(stage)})")

    if not args.skip_eda:
        stage = time.time()
        log("[2/7] exploratory data analysis started")
        blocks.append(section("1. Exploratory data analysis (figures 1_eda)", run_eda(df, folders["eda"])))
        log(f"[2/7] exploratory data analysis finished ({elapsed(stage)})")

    stage = time.time()
    log("[3/7] feature analysis on the reference run started")
    reference = prepare_partitions(X_raw, y, config.REFERENCE_RUN)
    partitions = partition_summary(y, reference["indices"]).pivot(index="split", columns="class", values="count")
    blocks.append(section("2. Data partitioning (stratified 60/20/20 hold-out, reference run)", frame_lines(partitions.loc[["train", "validation", "test"], config.CLASS_NAMES])))
    _, details = build_feature_spaces(reference, config.RANDOM_SEED + config.REFERENCE_RUN, "reference run | ")
    feature_facts = reference_feature_analysis(reference, details, folders["features"])
    blocks.append(section("3. Feature selection and reduction, reference training set (figures 2_feature_analysis)", feature_facts["lines"]))
    log(f"[3/7] feature analysis finished ({elapsed(stage)})")

    stage = time.time()
    log(f"[4/7] repeated experiments started: {args.runs} runs x {len(config.FEATURE_SPACES)} feature spaces x {len(config.CLASSIFIERS)} classifiers")
    results = run_experiments(X_raw, y, n_runs=args.runs, n_jobs=args.jobs)
    frequency = selection_frequency(results["spaces"], reference["feature_names"], args.runs)
    plots.plot_selection_frequency(frequency, folders["features"] / "28_selection_frequency.png")
    blocks.append(section("4. Feature selection stability over runs (figure 28)", selection_stability_lines(frequency, results["spaces"])))
    log(f"[4/7] repeated experiments finished ({elapsed(stage)})")

    stage = time.time()
    log("[5/7] tuning report started")
    blocks.append(section("5. Hyperparameter tuning on the validation sets (figures 3_tuning)", report_tuning(results, folders["tuning"], folders["tables"])))
    log(f"[5/7] tuning report finished ({elapsed(stage)})")

    stage = time.time()
    log("[6/7] performance report started")
    summary, best_space, best_classifier, performance_lines = report_performance(results, folders["performance"], folders["tables"])
    blocks.append(section(f"6. Test performance over {args.runs} runs (figures 4_performance)", performance_lines))
    log(f"[6/7] performance report finished ({elapsed(stage)})")

    stage = time.time()
    log("[7/7] error analysis started")
    error_lines = run_error_analysis(df, results["predictions"], {**reference, "lda": feature_facts["lda"]}, best_space, best_classifier, folders["errors"])
    blocks.append(section("7. Error analysis of the best pipeline (figures 5_error_analysis)", error_lines))
    log(f"[7/7] error analysis finished ({elapsed(stage)})")

    run_times = results["run_seconds"]["seconds"]
    blocks.append(section("8. Runtime and outputs", [
        f"Mean time per run: {run_times.mean():.1f} s  Total wall time: {time.time() - start:.1f} s",
        f"Figures: {config.FIGURES_DIR}",
        f"Tables:  {config.TABLES_DIR}",
    ]))
    (config.RESULTS_DIR / "summary.txt").write_text("\n".join(blocks) + "\n", encoding="utf-8")
    log(f"pipeline finished in {elapsed(start)} | summary written to {config.RESULTS_DIR / 'summary.txt'}")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    main()
