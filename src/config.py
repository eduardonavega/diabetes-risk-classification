"""Global configuration for the diabetes risk prediction project."""

import os
from pathlib import Path

# ==== Run switches ====

LOG = True
GENERATED = False
GENERATOR_SAMPLES = 15000
GENERATOR_SEED = 42

# ==== Paths ====

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "diabetes_risk.csv"
GENERATOR_PATH = ROOT_DIR / "generate_dataset.py"
DATA_SOURCE = "generated" if GENERATED else "default"
RESULTS_DIR = ROOT_DIR / "results" / DATA_SOURCE
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
PROGRESS_LOG = RESULTS_DIR / "progress.log"

# ==== Dataset definition ====

TARGET_COLUMN = "diabetes_risk"
ID_COLUMN = "patient_id"
CLASS_NAMES = ["Low", "Moderate", "High"]
N_CLASSES = len(CLASS_NAMES)

NUMERIC_FEATURES = [
    "age",
    "bmi",
    "hours_sleep_per_night",
    "stress_level",
    "fasting_blood_sugar",
    "hba1c_level",
    "blood_pressure_systolic",
    "blood_pressure_diastolic",
    "waist_circumference_cm",
]
BINARY_FEATURES = {"family_history_diabetes": {"No": 0, "Yes": 1}}
ORDINAL_FEATURES = {
    "physical_activity_level": {"Sedentary": 0, "Moderate": 1, "Active": 2},
    "smoking_status": {"Never": 0, "Former": 1, "Current": 2},
    "alcohol_consumption": {"Never": 0, "Occasional": 1, "Regular": 2},
    "income_bracket": {"Low": 0, "Middle": 1, "High": 2},
}
NOMINAL_FEATURES = ["gender", "city", "diet_type"]
MISSING_INDICATOR_FEATURES = ["alcohol_consumption"]
CATEGORICAL_FEATURES = list(BINARY_FEATURES) + list(ORDINAL_FEATURES) + NOMINAL_FEATURES
KEY_FEATURES = ["hba1c_level", "fasting_blood_sugar", "age", "bmi"]

# ==== Experimental protocol ====

RANDOM_SEED = 42
N_RUNS = 10
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
N_JOBS = max(1, min(N_RUNS, (os.cpu_count() or 2) - 2))
REFERENCE_RUN = 0
SELECTION_METRIC = "macro_f1"
CORRELATION_THRESHOLD = 0.9
SELECTION_TOLERANCE = 0.005

# ==== Feature spaces and classifiers ====

FEATURE_SPACES = ["All", "KW", "KW+Corr", "KW+Ext", "PCA", "LDA"]
CLASSIFIERS = [
    "MDC-Euclidean",
    "MDC-Mahalanobis",
    "Fisher LDA",
    "Bayes",
    "kNN",
    "SVM-Linear",
    "SVM-RBF",
    "Decision Tree",
    "Random Forest",
    "AdaBoost",
]
FAST_CLASSIFIERS = ["MDC-Euclidean", "MDC-Mahalanobis", "Fisher LDA", "Bayes", "kNN"]
SELECTION_KNN_K = 15

# ==== Feature extraction (KW+Ext space) ====

EXTENDED_TOP_FEATURES = 4
EXTENDED_EXTRA_FEATURES = ["family_history_diabetes"]
INTERACTION_PAIRS = [("fasting_blood_sugar", "hba1c_level"), ("age", "bmi")]

# ==== Minimum-risk decision ====

RISK_WEIGHT_GRID = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4, 2.6]

# ==== Hyperparameter grids ====

KNN_K_VALUES = list(range(1, 102, 2))
KNN_METRIC = "euclidean"
SVM_LINEAR_C = [0.01, 0.1, 1.0, 10.0]
SVM_RBF_C = [0.1, 1.0, 10.0, 100.0]
SVM_RBF_GAMMA_FACTORS = [0.1, 1.0, 10.0]
DT_MAX_DEPTH = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, None]
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = [4, 6, 8, 10, 12, 16, None]
ADA_LEARNING_RATES = [0.1, 0.5, 1.0]
ADA_STAGES = [10, 25, 50, 100, 200, 300, 400]

# ==== Metrics reported ====

SUMMARY_METRICS = [
    "accuracy",
    "macro_sensitivity",
    "macro_specificity",
    "macro_precision",
    "macro_f1",
    "macro_auc",
]
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_sensitivity": "Macro sensitivity",
    "macro_specificity": "Macro specificity",
    "macro_precision": "Macro precision",
    "macro_f1": "Macro F1",
    "macro_auc": "Macro ROC-AUC",
}
