# Diabetes Risk Classification

Comparison of 60 machine learning pipelines that classify 15,000 synthetic patients into low, moderate or high risk of diabetes. By **Eduardo Navega** and **Rodrigo Ceia** for the Machine Learning course at the University of Coimbra (2026/27).

The project combines six feature spaces with ten classifiers:

- **Feature spaces:** all features, Kruskal-Wallis selection, selection without correlated features, selection with interaction features, PCA and LDA
- **Classifiers:** minimum distance (Euclidean and Mahalanobis), Fisher LDA, Gaussian Bayes, k-NN, linear and RBF SVM, decision tree, random forest and AdaBoost

Each pipeline runs on ten stratified training, validation and test splits. All choices use the validation set, and the test set is used once per run.

The full method and error analysis are in the [report](docs/report.pdf).

## Results

| Pipeline | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| LDA + random forest, best on validation | 0.793 ± 0.005 | 0.754 ± 0.006 | 0.912 ± 0.004 |
| Interaction features + Fisher LDA | 0.749 ± 0.008 | 0.759 ± 0.006 | 0.914 ± 0.003 |
| LDA + random forest, minimum-risk rule | 0.778 ± 0.009 | 0.760 ± 0.005 | 0.912 ± 0.004 |

![Test macro F1 of every classifier in every feature space](docs/macro-f1.png)

For the best pipeline, 98.6% of the errors are between neighbouring risk levels, where the classes overlap:

![Patients by true class and misclassified patients](docs/errors.png)

## Run

Requires Python 3.10+.

1. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/mansiaggarwal88/diabetes-risk-prediction) and put `diabetes_risk.csv` in this folder.
2. Install the dependencies and start the pipeline:

```bash
pip install -r requirements.txt
python main.py
```

Figures, tables and a text summary are written to `results`. One run takes about 9 minutes on one core. For a shorter test, use `python main.py --runs 1`.

The data is synthetic, and the models are not suitable for medical use.
