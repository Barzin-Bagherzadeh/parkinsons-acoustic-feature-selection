# Parkinson's Disease Detection Using Acoustic Feature Selection

A machine-learning research project investigating whether selecting a smaller subset of speech-acoustic features can reduce dimensionality while maintaining or improving Parkinson's disease (PD) classification performance.

The project compares baseline classifiers trained on all acoustic predictors with classifiers trained on feature subsets selected using three methods. It also examines how consistently each method selects the same features across cross-validation folds.

## Project Overview

Speech and voice characteristics can change in people with Parkinson's disease. This project uses acoustic measurements extracted from sustained vowel phonations to study binary classification of PD and healthy-control recordings.

The main research questions are:

1. Can a smaller subset of acoustic features maintain performance close to models trained on all available acoustic features?
2. How does the number of selected features affect classification performance?
3. How do different feature-selection methods compare across classifiers and evaluation metrics?
4. How stable are the selected feature sets across cross-validation folds?

This repository contains the Jupyter notebooks, experiment outputs, result tables, and visualizations used in the study.

## Dataset

The project uses the **Parkinson's Disease Classification** dataset from the UCI Machine Learning Repository.

- **Recordings:** 756
- **Participants:** 252
- **Recordings per participant:** 3
- **Acoustic predictors used:** 752
- **Target:** `class` (binary classification)
- **Participant identifier:** `id`

The dataset contains a participant identifier, a gender column, acoustic measurements, and the target class. For model training:

- `id` is used only to group recordings from the same participant during cross-validation.
- `gender` is excluded from the model predictors.
- `class` is used as the target variable.
- The remaining 752 columns are used as acoustic predictors.

### Download and place the data

The raw dataset is not included in this repository. Download `pd_speech_features.csv` from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification) and place it at:

```text
data/raw/pd_speech_features.csv
```

The notebooks load the file using `header=1`, so keep the original CSV file format.

## Methodology

### 1. Exploratory Data Analysis

`01_dataset_understanding.ipynb` examines the dataset structure, class distribution, missing values, duplicate rows, participant identifiers, number of recordings per participant, and class-label consistency within participants.

### 2. Data Preparation

`02_data_preparation.ipynb` separates the acoustic predictors, target labels, and participant groups. It also creates and checks the cross-validation folds.

### 3. Baseline Classification

`03_baseline_models.ipynb` evaluates five classifiers using all 752 acoustic predictors:

- Logistic Regression
- Support Vector Machine (SVM)
- k-Nearest Neighbors (KNN)
- Random Forest
- XGBoost

Standard scaling is applied to Logistic Regression, SVM, and KNN within their training pipelines. Random Forest and XGBoost are used without feature scaling.

### 4. Feature-Selection Experiments

`04_feature_selection_experiments.ipynb` compares three feature-selection methods:

- **ANOVA:** univariate feature ranking using the ANOVA F-test.
- **Mutual Information:** feature ranking based on estimated mutual information with the target.
- **Random Forest:** model-based feature selection using Random Forest feature importance.

The following feature subset sizes are evaluated:

```text
K = 10, 25, 50, 100, 200
```

Each selected subset is evaluated with the same five classifiers used in the baseline experiments. Feature selection is fitted on each training fold as part of the pipeline, rather than being performed once on the full dataset.

### 5. Feature-Stability Analysis

`05_feature_stability_analysis.ipynb` records the features selected by each method in each fold. It calculates feature-selection frequencies and pairwise Jaccard similarity between the selected feature sets.

For two selected-feature sets \(A\) and \(B\), Jaccard similarity is:

\[
J(A,B) = \frac{|A \cap B|}{|A \cup B|}
\]

A higher Jaccard score indicates greater overlap between the feature sets selected in different folds. This measures feature-selection stability, not classification performance.

### 6. Results Visualization

`06_results_visualization.ipynb` loads the saved result tables and creates visualizations comparing baseline and feature-selection performance changes, as well as feature-selection stability.

## Experimental Setup

### Cross-validation

All model experiments use **5-fold Stratified Group K-Fold cross-validation** with:

```python
StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

The participant identifier (`id`) is supplied as the group variable. Therefore, recordings from the same participant are kept in one fold and do not appear in both the training and test partitions of a fold. Stratification is used to maintain similar class proportions across folds.

### Evaluation metrics

The classifiers are evaluated using six metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Matthews Correlation Coefficient (MCC)

For ROC-AUC, the SVM decision function is used; the other classifiers use predicted probabilities for the positive class.

### Experiment scale

The feature-selection experiments include:

- 3 feature-selection methods
- 5 feature subset sizes
- 5 classifiers
- 5 cross-validation folds

This results in **375 feature-selection model fits**. Each fit is evaluated using the six metrics listed above.

## Selected Results

The tables below report the mean and standard deviation across the five test folds. The best feature-selection configuration shown for each metric is the highest-mean configuration among the combinations evaluated in this project.

### Baseline results

Baseline models use all 752 acoustic predictors.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7613 ± 0.0724 | 0.8405 ± 0.0482 | 0.8401 ± 0.0542 | 0.8400 ± 0.0480 | 0.7760 ± 0.0830 | 0.3694 ± 0.1999 |
| SVM | 0.8238 ± 0.0367 | 0.8229 ± 0.0296 | 0.9750 ± 0.0214 | 0.8922 ± 0.0205 | 0.8053 ± 0.0801 | 0.4758 ± 0.1514 |
| KNN | 0.7868 ± 0.0380 | 0.8139 ± 0.0251 | 0.9271 ± 0.0398 | 0.8664 ± 0.0236 | 0.7740 ± 0.0556 | 0.3695 ± 0.1429 |
| Random Forest | 0.8092 ± 0.0599 | 0.8300 ± 0.0491 | 0.9395 ± 0.0347 | 0.8807 ± 0.0350 | 0.8367 ± 0.0696 | 0.4279 ± 0.2189 |
| XGBoost | 0.8330 ± 0.0658 | 0.8550 ± 0.0588 | 0.9396 ± 0.0214 | 0.8946 ± 0.0375 | 0.8518 ± 0.0820 | 0.5040 ± 0.2474 |

### Best feature-selection results

| Metric | Feature selector | Classifier | Selected features (K) | Mean ± SD | Feature reduction |
|---|---|---|---:|---:|---:|
| Accuracy | Random Forest | XGBoost | 200 | 0.8357 ± 0.0538 | 73.4% |
| Precision | Mutual Information | XGBoost | 100 | 0.8583 ± 0.0444 | 86.7% |
| Recall | ANOVA | SVM | 200 | 0.9430 ± 0.0414 | 73.4% |
| F1-score | Random Forest | XGBoost | 200 | 0.8958 ± 0.0314 | 73.4% |
| ROC-AUC | Random Forest | XGBoost | 200 | 0.8521 ± 0.0732 | 73.4% |
| MCC | Random Forest | XGBoost | 200 | 0.5226 ± 0.1945 | 73.4% |

Selecting 200 out of 752 features corresponds to a 73.4% reduction. Selecting 100 features corresponds to an 86.7% reduction.

### Feature-selection stability

The highest mean Jaccard similarity in the stability experiments was obtained by ANOVA with 200 selected features:

| Feature selector | K | Mean Jaccard | Standard deviation |
|---|---:|---:|---:|
| ANOVA | 200 | 0.8111 | 0.0271 |
| Mutual Information | 200 | 0.5708 | 0.0245 |
| Random Forest | 50 | 0.4250 | 0.0644 |

These values describe overlap between feature sets selected across folds. They should not be interpreted as classification scores.

**Interpretation:** Feature selection did not improve every classifier and metric. The results indicate that some reduced feature sets can retain performance close to the baseline, but the best configuration depends on the evaluation metric.

## Repository Structure

```text
parkinsons-acoustic-feature-selection/
├── notebooks/
│   ├── 01_dataset_understanding.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_feature_selection_experiments.ipynb
│   ├── 05_feature_stability_analysis.ipynb
│   └── 06_results_visualization.ipynb
├── results/
│   ├── figures/
│   └── tables/
├── reports/
│   └── research_paper.md
├── data/
│   └── raw/
│       └── pd_speech_features.csv   # Download separately; not tracked by Git
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Barzin-Bagherzadeh/parkinsons-acoustic-feature-selection.git
cd parkinsons-acoustic-feature-selection
```

Create and activate a virtual environment.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name parkinsons-acoustic-feature-selection --display-name "Python (Parkinsons Feature Selection)"
```

Download the dataset and place it in `data/raw/pd_speech_features.csv` as described in the Dataset section.

## Running the Notebooks

Open Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

Run the notebooks in the following order:

1. `01_dataset_understanding.ipynb`
2. `02_data_preparation.ipynb`
3. `03_baseline_models.ipynb`
4. `04_feature_selection_experiments.ipynb`
5. `05_feature_stability_analysis.ipynb`
6. `06_results_visualization.ipynb`

Run the notebooks from their existing locations inside the `notebooks/` directory. Their relative data and results paths assume this project structure.

The baseline and feature-selection notebooks save their output tables under `results/tables/`. The visualization notebooks save figures under `results/figures/`.

## Output Files

### Result tables

The `results/tables/` directory contains:

- `baseline_fold_results.csv` — baseline metrics for each model and fold.
- `baseline_summary.csv` — mean and standard deviation of baseline metrics.
- `feature_selection_fold_results.csv` — fold-level metrics for all feature-selection experiments.
- `feature_selection_summary.csv` — mean and standard deviation for each selector, subset size, model, and metric.
- `baseline_feature_selection_comparison.csv` — fold-level comparison between feature-selection and corresponding baseline results.
- `feature_selection_delta_summary.csv` — summarized performance differences from baseline.
- `best_feature_selection_experiments.csv` — highest-mean feature-selection configuration for each metric.
- `best_accuracy_results.csv`, `best_precision_results.csv`, `best_recall_results.csv`, `best_roc_auc_results.csv`, `best_mcc_results.csv`, and `best_feature_selection_results.csv` — best configurations grouped by selector and classifier for the corresponding metric.
- `selected_features_by_fold.csv` — selected feature names for each selector, subset size, and fold.
- `feature_selection_frequency.csv` — number and percentage of folds in which each feature was selected.
- `feature_stability_summary.csv` — summary counts of unique, stable, and frequently selected features.
- `jaccard_similarity_pairs.csv` — pairwise Jaccard similarity between folds.
- `jaccard_similarity_summary.csv` — mean and standard deviation of Jaccard similarity for each selector and subset size.

### Figures

The `results/figures/` directory contains:

- Performance-versus-feature-count plots for ANOVA, Mutual Information, and Random Forest selection across the six evaluation metrics.
- `baseline_feature_selection_delta.png` — performance changes relative to baseline models.
- `feature_selection_stability_jaccard.png` — feature-selection stability across folds.

## Reproducibility Notes

- The cross-validation splitter uses `random_state=42`.
- Random Forest and XGBoost estimators use fixed random seeds in the experiment code.
- Mutual Information feature scoring uses `random_state=42`.
- The same grouped cross-validation design is recreated in the feature-stability notebook.
- Result tables and figures are saved in the repository to make the reported experiments easier to inspect.

## Limitations

- The experiments use one dataset and do not include external validation on an independent cohort.
- Evaluation metrics are calculated at the recording level, although participant-level grouping is used to prevent recordings from the same participant crossing between training and test folds.
- The best configurations are selected from the tested configurations using the same cross-validation results. Their scores should therefore be treated as exploratory model-selection results, not as unbiased estimates from nested cross-validation.
- Feature-selection stability and classification performance measure different properties.
- One exact duplicate row was identified during exploratory analysis and was not automatically removed from the modeling workflow.

The results are intended for research and educational purposes. They do not establish clinical diagnostic performance and should not be used as a substitute for professional medical assessment.