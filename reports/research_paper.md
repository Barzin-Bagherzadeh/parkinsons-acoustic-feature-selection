# Investigating the Effect of Acoustic Feature Selection on Machine Learning-Based Parkinson's Disease Detection
## Abstract
Parkinson's disease (PD) is associated with changes in speech production, making acoustic analysis a potential non-invasive source of information for computer-aided screening. This study investigates whether feature selection can reduce the dimensionality of acoustic data while maintaining or improving the performance of machine-learning classifiers for PD detection. The UCI Parkinson's Disease Classification dataset was used. It contains 756 speech recordings from 252 participants, with three sustained /a/ phonations per participant. After excluding the participant identifier, gender, and target label, 752 acoustic predictors were used. Five classifiers—Logistic Regression, Support Vector Machine (SVM), k-Nearest Neighbors (KNN), Random Forest, and XGBoost—were evaluated using five-fold Stratified Group K-Fold cross-validation, with participant identifiers used as groups to prevent recordings from the same participant appearing in both training and test partitions. Three feature-selection approaches (ANOVA F-test, mutual information, and Random Forest feature importance) were evaluated at subset sizes of 10, 25, 50, 100, and 200 features. Performance was assessed using accuracy, precision, recall, F1-score, ROC-AUC, and Matthews correlation coefficient (MCC). The best feature-selection configuration for F1-score was Random Forest selection with 200 features and XGBoost (mean F1-score = 0.8958 ± 0.0314), compared with 0.8946 ± 0.0375 for the best baseline model, XGBoost. This result was achieved with a 73.4% reduction in the number of acoustic predictors. However, feature selection did not consistently improve all metrics or configurations; the highest baseline recall (SVM: 0.9750 ± 0.0214) exceeded the best recall among feature-selection configurations (0.9430 ± 0.0414). Feature-selection stability was also examined across folds using pairwise Jaccard similarity. ANOVA with 200 features showed the highest mean Jaccard similarity (0.8111 ± 0.0271). Overall, the findings suggest that substantial dimensionality reduction can be achieved while preserving performance close to the baseline in selected configurations. The results are internal, recording-level estimates based on grouped cross-validation and should not be interpreted as evidence of clinical readiness or external generalization.
**Keywords:** Parkinson's disease; speech acoustics; feature selection; machine learning; grouped cross-validation; feature stability; Jaccard similarity.
## 1. Introduction
Parkinson's disease is a progressive neurological disorder that can affect motor and non-motor functions. Changes in speech and voice are among the manifestations associated with the disease, motivating research into acoustic measurements as potential signals for computer-aided assessment. Speech-based approaches are attractive because voice recordings can be collected non-invasively and may support accessible monitoring workflows. Prior research has investigated a range of speech-processing techniques and machine-learning methods for distinguishing people with PD from healthy controls.
Acoustic datasets used in this field can contain hundreds of predictors extracted from speech recordings. Although a large feature set may capture diverse characteristics of the voice signal, it can also increase computational cost, introduce redundant information, and complicate model interpretation. Feature selection is therefore a relevant step: it aims to identify a smaller subset of predictors that retains useful information for classification.
A methodological issue arises when multiple recordings are available from each participant. Recordings from the same person are not independent observations. If recordings from one participant are split between training and test sets, a model may benefit from participant-specific characteristics and produce an overly optimistic estimate of performance. Group-aware validation is consequently important for this dataset.
The present study examines the relationship between acoustic feature selection, classification performance, and feature-selection stability. Specifically, it compares three feature-selection approaches across five subset sizes and five machine-learning classifiers. All experiments use participant-grouped cross-validation. The study addresses three questions:
1. How does the number of selected acoustic features affect classification performance?
2. Do feature-selection methods improve performance relative to models trained with all 752 acoustic features?
3. How consistently do the feature-selection methods select the same features across cross-validation folds?
The study focuses on controlled comparisons within one public dataset. It does not aim to establish a clinically deployable diagnostic system.
## 2. Materials and Methods
### 3.1. Dataset
The study used the Parkinson's Disease Classification dataset available from the UCI Machine Learning Repository (dataset 470). The dataset contains 756 recordings collected from 252 participants: 188 participants with PD and 64 healthy controls. Each participant produced three sustained phonations of the vowel /a/, recorded using a microphone at a sampling rate of 44.1 kHz.
The distributed table contains a participant identifier (`id`), a gender field, acoustic measurements, and a binary class label. In the project data, 752 acoustic predictor columns were used after excluding `id`, `gender`, and `class`. The participant identifier was retained separately for grouped data splitting and was not used as a model predictor. The target label was `class`; the dataset documentation identifies the PD class as 1 and the healthy-control class as 0.
The exploratory notebook checked the table dimensions, missing values, duplicate rows, class distribution, number of unique participants, recordings per participant, and consistency of class labels within participants. The project analysis reported no missing values, 252 unique participants, and three recordings per participant. One exact duplicate row was detected during exploratory analysis. It was not automatically removed in the modeling workflow.
### 3.2. Data Preparation and Validation Strategy
The predictors were defined as all columns except `id`, `gender`, and `class`. The target variable was `class`, and `id` was used as the grouping variable.
A five-fold `StratifiedGroupKFold` splitter was used with shuffling enabled and `random_state=42`. This strategy attempts to preserve class proportions while keeping all recordings from a participant within a single fold. The project explicitly checked the intersection between participant identifiers in the training and test partitions and found no participant overlap. Model performance was calculated at the recording level; the grouping strategy was used to prevent participant-level leakage between partitions.
All model comparisons used the same set of cross-validation folds. The reported means and standard deviations are calculated across the five test folds. No independent external test cohort was used.
### 3.3. Baseline Classifiers
Five classifiers were evaluated without feature selection:
- Logistic Regression (`max_iter=2000`, `random_state=42`);
- Support Vector Machine (SVM; `random_state=42`);
- k-Nearest Neighbors (KNN), using the scikit-learn default estimator settings;
- Random Forest (`n_estimators=200`, `random_state=42`);
- XGBoost (`n_estimators=200`, `random_state=42`, `eval_metric="logloss"`).
For Logistic Regression, SVM, and KNN, `StandardScaler` was applied within a scikit-learn Pipeline. Random Forest and XGBoost were fitted without standardization. Each pipeline was fitted separately on each training fold and evaluated on the corresponding test fold.
### 3.4. Feature-Selection Methods
Three feature-selection approaches were evaluated:
**ANOVA F-test.** `SelectKBest` with the `f_classif` score function ranked predictors using the univariate ANOVA F-statistic and retained the top \(K\) features.
**Mutual information.** `SelectKBest` with `mutual_info_classif` ranked predictors according to estimated mutual information with the target. The mutual-information estimator used `random_state=42`.
**Random Forest feature importance.** `SelectFromModel` used a Random Forest estimator with 200 trees, `random_state=42`, and `n_jobs=-1`. The selector retained at most \(K\) features using `max_features=K` and `threshold=-np.inf`, thereby selecting the highest-ranked features up to the specified subset size.
The tested subset sizes were \(K \in \{10, 25, 50, 100, 200\}\). Each selector was fitted only on the training portion of each fold as part of a Pipeline. Thus, feature selection was repeated independently within each training fold rather than being performed once on the complete dataset for the main evaluation.
### 3.5. Classification Pipelines and Experimental Design
For each combination of feature-selection method, subset size, classifier, and fold, a pipeline was constructed. Feature selection was the first step. StandardScaler was added after feature selection for Logistic Regression, SVM, and KNN; no scaler was used for Random Forest or XGBoost. The classifier was the final pipeline step.
The full experiment therefore comprised:
- 3 feature-selection methods;
- 5 feature subset sizes;
- 5 classifiers;
- 5 cross-validation folds.
This resulted in 375 feature-selection model fits. Each fit produced six evaluation metrics.
### 3.6. Evaluation Metrics
The following metrics were calculated for each test fold:
- **Accuracy:** proportion of correctly classified recordings.
- **Precision:** proportion of predicted PD recordings that were labeled PD.
- **Recall:** proportion of PD recordings correctly identified.
- **F1-score:** harmonic mean of precision and recall.
- **ROC-AUC:** area under the receiver operating characteristic curve.
- **Matthews correlation coefficient (MCC):** a correlation-based measure of binary classification quality that incorporates all four confusion-matrix outcomes.
The positive class was the PD label (class 1). For ROC-AUC, the SVM decision function was used because the SVM was configured without probability estimation; the other classifiers used their predicted probability for class 1. Precision, recall, and F1-score were computed with `zero_division=0`.
### 3.7. Baseline Comparison
For each feature-selection configuration, its fold-level metric was matched to the corresponding baseline classifier and fold. The performance difference was calculated as:
\[
\Delta = \text{Score}_{\text{feature selection}} -
\text{Score}_{\text{baseline}}
\]
Positive values indicate that the feature-selection configuration outperformed its corresponding baseline result on that fold; negative values indicate a decrease. Mean differences and standard deviations were summarized across the five folds. The number of folds with improvements, decreases, and no change was also counted.
### 3.8. Feature-Selection Stability
To examine whether a selector repeatedly identified the same predictors, the selected feature names were recorded separately for each method, subset size, and fold. A feature was classified as **stable** when it was selected in all five folds (100% selection frequency). A feature was classified as **frequently selected** when it appeared in at least four of the five folds.
Pairwise Jaccard similarity was calculated between the selected feature sets from every pair of folds. For two sets \(A\) and \(B\), Jaccard similarity is:
\[
J(A,B)=\frac{|A\cap B|}{|A\cup B|}
\]
For each selector and subset size, the mean and standard deviation were calculated across the ten pairwise comparisons among the five folds. Higher Jaccard similarity indicates greater overlap between selected feature sets. This is a measure of selection stability, not predictive performance.
## 3. Results
### 4.1. Baseline Model Performance
Table 1 reports the baseline mean and standard deviation across five folds. XGBoost achieved the highest baseline accuracy (0.8330), F1-score (0.8946), ROC-AUC (0.8518), and MCC (0.5040). SVM achieved the highest baseline recall (0.9750), while XGBoost achieved the highest baseline precision (0.8550).
**Table 1. Baseline performance using all 752 acoustic features (mean ± standard deviation across five folds).**
| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7613 ± 0.0724 | 0.8405 ± 0.0482 | 0.8401 ± 0.0542 | 0.8400 ± 0.0480 | 0.7760 ± 0.0830 | 0.3694 ± 0.1999 |
| SVM | 0.8238 ± 0.0367 | 0.8229 ± 0.0296 | 0.9750 ± 0.0214 | 0.8922 ± 0.0205 | 0.8053 ± 0.0801 | 0.4758 ± 0.1514 |
| KNN | 0.7869 ± 0.0380 | 0.8139 ± 0.0251 | 0.9271 ± 0.0398 | 0.8664 ± 0.0236 | 0.7740 ± 0.0556 | 0.3695 ± 0.1429 |
| Random Forest | 0.8092 ± 0.0599 | 0.8300 ± 0.0491 | 0.9395 ± 0.0347 | 0.8807 ± 0.0350 | 0.8367 ± 0.0696 | 0.4279 ± 0.2189 |
| XGBoost | 0.8330 ± 0.0658 | 0.8550 ± 0.0588 | 0.9396 ± 0.0214 | 0.8946 ± 0.0375 | 0.8518 ± 0.0820 | 0.5040 ± 0.2474 |
### 4.2. Best Feature-Selection Configurations
Table 2 shows the best feature-selection configuration for each metric, selected by the highest mean score across the tested configurations. When means were tied, the lower standard deviation was preferred. The best configuration varied by metric, although XGBoost with Random Forest-based selection and 200 features produced the highest values for four of the six metrics.
**Table 2. Highest mean score for each metric among the feature-selection experiments.**
| Metric | Selector | Classifier | K | Mean ± SD | Feature reduction |
|---|---|---|---:|---:|---:|
| Accuracy | Random Forest | XGBoost | 200 | 0.8357 ± 0.0538 | 73.4% |
| Precision | Mutual Information | XGBoost | 100 | 0.8583 ± 0.0444 | 86.7% |
| Recall | ANOVA | SVM | 200 | 0.9430 ± 0.0414 | 73.4% |
| F1-score | Random Forest | XGBoost | 200 | 0.8958 ± 0.0314 | 73.4% |
| ROC-AUC | Random Forest | XGBoost | 200 | 0.8521 ± 0.0732 | 73.4% |
| MCC | Random Forest | XGBoost | 200 | 0.5226 ± 0.1945 | 73.4% |
The reduction percentage was calculated relative to the original 752 acoustic predictors. Selecting 200 features corresponds to a 73.4% reduction, while selecting 100 features corresponds to an 86.7% reduction.
### 4.3. Comparison with Baseline Models
The best feature-selection F1-score was 0.8958 ± 0.0314, compared with 0.8946 ± 0.0375 for baseline XGBoost. The difference between these means was small. The best feature-selection accuracy (0.8357 ± 0.0538) was also close to baseline XGBoost accuracy (0.8330 ± 0.0658). Similarly, the best feature-selection ROC-AUC (0.8521 ± 0.0732) was close to the baseline XGBoost ROC-AUC (0.8518 ± 0.0820).
The highest recall among feature-selection configurations was 0.9430 ± 0.0414, whereas baseline SVM achieved 0.9750 ± 0.0214. Thus, feature selection did not preserve the highest baseline recall in the tested configurations.
Across the 75 feature-selection configurations for each metric (3 selectors × 5 subset sizes × 5 classifiers), the mean configuration-level performance difference was negative for all six metrics. The number of configurations with a positive mean difference was 24 for accuracy, 33 for precision, 17 for recall, 19 for F1-score, 28 for ROC-AUC, and 29 for MCC. These counts indicate that improvements were configuration-dependent rather than universal.
### 4.4. Feature-Selection Stability
Table 3 presents the mean pairwise Jaccard similarity across folds. ANOVA with 200 features achieved the highest mean similarity (0.8111 ± 0.0271), indicating that its selected feature sets overlapped more consistently across folds than those of the other tested configurations. Mutual Information showed increasing mean Jaccard similarity as \(K\) increased, from 0.1236 at \(K=10\) to 0.5708 at \(K=200\). Random Forest feature selection showed moderate stability, with its highest mean Jaccard similarity at \(K=50\) (0.4250).
**Table 3. Mean Jaccard similarity (mean ± SD) between feature sets selected in different folds.**
| Selector | K=10 | K=25 | K=50 | K=100 | K=200 |
|---|---:|---:|---:|---:|---:|
| ANOVA | 0.3719 ± 0.3125 | 0.5176 ± 0.1081 | 0.5344 ± 0.0713 | 0.5317 ± 0.0904 | **0.8111 ± 0.0271** |
| Mutual Information | 0.1236 ± 0.0916 | 0.2064 ± 0.0780 | 0.2794 ± 0.0741 | 0.4182 ± 0.0352 | 0.5708 ± 0.0245 |
| Random Forest | 0.3022 ± 0.0706 | 0.3657 ± 0.1067 | 0.4250 ± 0.0644 | 0.3620 ± 0.0271 | 0.4168 ± 0.0238 |
The feature-frequency analysis also showed that the number of features selected in all five folds depended on both the selection method and \(K\). For example, ANOVA selected 157 features consistently across all five folds at \(K=200\), compared with 95 for Mutual Information and 60 for Random Forest. These counts are descriptive and should be interpreted alongside the Jaccard results; they do not indicate that the consistently selected features are necessarily the most predictive.
## 4. Discussion
This study examined whether feature selection could reduce the dimensionality of acoustic data while retaining classification performance for PD detection. The results provide a qualified answer. In the best F1-score configuration, Random Forest-based feature selection retained 200 of the original 752 acoustic predictors and achieved a mean F1-score close to that of the best baseline model. The reduction of approximately 73.4% in the number of predictors is substantial, while the observed F1-score remained similar to the baseline result.
However, the results do not support the conclusion that feature selection generally improves classification. Across the 75 configurations for each metric, more configurations had a negative than a positive mean performance difference for accuracy, recall, and F1-score. The highest baseline recall was also higher than the best recall obtained after feature selection. Therefore, the practical value of feature selection depends on the metric and the selected combination of method, subset size, and classifier.
The strongest feature-selection results were frequently obtained with XGBoost. This pattern was observed for accuracy, F1-score, ROC-AUC, and MCC, while the highest precision was achieved using Mutual Information with 100 features and the highest recall using ANOVA with SVM and 200 features. This variation suggests that there is no single feature-selection configuration that is optimal for every evaluation objective.
The stability analysis adds a separate perspective. ANOVA with 200 features had the highest mean Jaccard similarity, indicating substantial overlap between the selected feature sets across folds. Mutual Information was less stable at small subset sizes but became more consistent as more features were retained. Random Forest-based selection showed moderate stability across the tested subset sizes. These findings demonstrate that predictive performance and feature-selection stability are distinct properties: a method may achieve a competitive score without selecting exactly the same features in every fold.
The use of Stratified Group K-Fold cross-validation is an important design choice because each participant contributed three recordings. Keeping participant identifiers within a single fold reduces the risk that a model is evaluated on recordings from individuals it has already encountered during training. Nevertheless, the estimates remain internal to this dataset and do not establish performance on a new population, a different language, or recordings collected under different conditions.
## 5. Limitations
Several limitations should be considered.
1. **Single dataset.** The experiments used one public dataset. No external cohort or independent dataset was used to test generalization.
2. **Limited number of participants.** Although the dataset contains 756 recordings, these represent 252 participants. The recordings are not independent at the participant level.
3. **Recording-level outcomes.** Metrics were calculated for individual recordings, not after aggregating the three recordings into one participant-level prediction. The results therefore describe recording-level classification under participant-grouped splitting.
4. **Configuration selection and optimism.** The best configurations were selected by comparing their mean scores across the same five folds used for evaluation. The reported best values are therefore exploratory model-selection results, not unbiased final estimates from nested cross-validation.
5. **No statistical significance testing.** The study reports fold means and standard deviations and descriptive performance differences. It does not establish statistical significance between models or selectors.
6. **Class imbalance.** The dataset contains more PD recordings than healthy-control recordings. Although several metrics beyond accuracy were reported, no class-rebalancing strategy or threshold-optimization procedure was evaluated.
7. **Duplicate observation.** One exact duplicate row was detected during exploratory analysis and was not automatically removed. Its potential influence was not evaluated through a separate sensitivity analysis.
8. **No clinical or prospective validation.** The models were evaluated on an existing dataset and were not tested in a clinical workflow. The results should not be interpreted as a diagnostic tool or as a substitute for clinical assessment.
## 6. Conclusion
This study compared three acoustic feature-selection methods, five feature subset sizes, and five machine-learning classifiers for Parkinson's disease detection using participant-grouped five-fold cross-validation. The results show that feature selection can substantially reduce the number of acoustic predictors while maintaining performance close to the baseline in selected configurations. In particular, Random Forest-based selection with 200 features and XGBoost achieved the highest feature-selection F1-score (0.8958 ± 0.0314), compared with 0.8946 ± 0.0375 for baseline XGBoost, while reducing the feature count by 73.4%.
The results also show that feature selection does not consistently improve every metric or model. Baseline SVM achieved a higher recall than any feature-selection configuration. In the stability analysis, ANOVA with 200 features produced the highest mean Jaccard similarity across folds. Taken together, these findings suggest that feature selection should be evaluated in relation to both predictive performance and selection stability rather than assumed to provide universal improvement.
Future work should evaluate the selected configurations using nested cross-validation or an independent external dataset, examine participant-level aggregation of repeated recordings, and assess whether the findings remain consistent across different recording conditions and populations.