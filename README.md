# Sampling Assignment: Impact of Sampling Techniques on ML Model Performance

## Objective

To understand the importance of sampling techniques in handling imbalanced datasets and to analyze how different sampling strategies affect the performance of various machine learning models.

---

## Problem Statement

We are given a highly imbalanced credit card fraud detection dataset where the majority class (Non-Fraud) vastly outnumbers the minority class (Fraud). The task is to:

1. Balance the dataset
2. Create five samples using different sampling techniques
3. Apply five different ML models on each sample
4. Determine which sampling technique gives higher accuracy on which model

---

## Dataset

- **Source**: [Creditcard_data.csv](https://github.com/AnjulaMehto/Sampling_Assignment/blob/main/Creditcard_data.csv)
- **Total Records**: 772
- **Features**: 30 (Time, V1-V28, Amount)
- **Target**: `Class` (0 = Non-Fraud, 1 = Fraud)
- **Original Class Distribution**: 763 Non-Fraud vs 9 Fraud (ratio ~84.8:1)

---

## Step-by-Step Methodology

### Step 1: Exploratory Data Analysis

We explored the dataset to understand its structure, checked for missing values (none found), and visualized the severe class imbalance.

![Class Distribution Before Balancing](results/class_distribution_before.png)

The pie chart confirms the extreme imbalance -- Fraud cases represent barely 1.17% of the data.

![Amount Distribution by Class](results/amount_distribution_by_class.png)

We also examined the transaction amount distributions for both classes and generated a correlation heatmap to understand feature relationships.

![Correlation Heatmap](results/correlation_heatmap.png)

![Top 10 Correlated Features with Class](results/top_correlated_features.png)

---

### Step 2: Balancing the Dataset using SMOTE

Since the dataset is highly imbalanced (763 vs 9), training a model directly would bias it toward the majority class. We used **SMOTE (Synthetic Minority Oversampling Technique)** to generate synthetic samples for the minority class (Fraud), creating a balanced dataset of **763 Non-Fraud + 763 Fraud = 1526 records**.

![Before vs After Balancing](results/before_vs_after_balancing.png)

![Class Distribution After SMOTE](results/class_distribution_after_smote.png)

---

### Step 3: Sample Size Determination

We calculated the appropriate sample size using the statistical formula:

**n = (Z^2 x p x (1-p)) / E^2** with finite population correction

| Parameter | Value |
|-----------|-------|
| Z (Confidence Level 95%) | 1.96 |
| p (Maximum Variability) | 0.5 |
| E (Margin of Error) | 0.05 |
| N (Population Size) | 1526 |

**Calculated Sample Size: ~307 samples**

---

### Step 4: Five Sampling Techniques Applied

From the balanced dataset, we drew samples using five different techniques:

| # | Technique | Description |
|---|-----------|-------------|
| Sampling 1 | **Simple Random Sampling** | Every observation has an equal probability of being selected. Straightforward but may not perfectly preserve class proportions. |
| Sampling 2 | **Systematic Sampling** | A random starting point is chosen, then every k-th element is selected (k = population/sample size). Provides even spread but can introduce bias with periodic data patterns. |
| Sampling 3 | **Stratified Sampling** | The population is divided into strata (classes), and samples are drawn proportionally from each stratum. Guarantees class balance is maintained in the sample. |
| Sampling 4 | **Cluster Sampling** | The population is divided into 10 random clusters. 5 clusters are randomly selected, and observations are drawn from them. Efficient but may have higher sampling error. |
| Sampling 5 | **Cross-Validation (K-Fold)** | Data is split into 5 folds using K-Fold. The held-out test fold is used as the sample. Ensures the sample is an unseen partition of the data. |

![Class Distribution Across All 5 Sampling Techniques](results/sampling_class_distributions.png)

---

### Step 5: Five ML Models Applied

Each sample was split into 75% training and 25% testing sets, features were standardized using `StandardScaler`, and the following models were trained and evaluated:

| Model ID | Algorithm | Key Characteristics |
|----------|-----------|-------------------|
| M1 | **Logistic Regression** | Linear classifier, good baseline, works well on linearly separable data |
| M2 | **Decision Tree** | Non-linear, interpretable, prone to overfitting |
| M3 | **Random Forest** | Ensemble of decision trees, reduces overfitting, robust |
| M4 | **SVM (RBF Kernel)** | Finds optimal hyperplane, effective in high-dimensional spaces |
| M5 | **Gradient Boosting** | Sequential ensemble method, typically high accuracy |

---

## Results

### Accuracy Table (%)

|  | Sampling1 (Simple Random) | Sampling2 (Systematic) | Sampling3 (Stratified) | Sampling4 (Cluster) | Sampling5 (Cross-Val) |
|---|---|---|---|---|---|
| **M1 - Logistic Regression** | 83.12 | **93.51** | 93.51 | 84.42 | 100.00 |
| **M2 - Decision Tree** | 89.61 | 90.91 | **93.51** | 87.01 | 100.00 |
| **M3 - Random Forest** | **97.40** | 97.40 | 97.40 | 96.10 | 100.00 |
| **M4 - SVM** | 92.21 | 90.91 | **96.10** | 92.21 | 100.00 |
| **M5 - Gradient Boosting** | 93.51 | **96.10** | 94.81 | 96.10 | 100.00 |

> Bold values indicate the best sampling technique for each model (excluding Sampling5).

![Accuracy Heatmap](results/accuracy_heatmap.png)

![Grouped Bar Chart](results/grouped_bar_chart.png)

![Accuracy Line Plot](results/accuracy_line_plot.png)

![Radar Chart](results/radar_chart.png)

---

### Accuracy Distribution Analysis

![Box Plot - Per Sampling Technique](results/boxplot_sampling.png)

![Box Plot - Per Model](results/boxplot_models.png)

---

## Key Findings

### Best Sampling Technique for Each Model

| Model | Best Sampling Technique | Accuracy |
|-------|------------------------|----------|
| M1 - Logistic Regression | Sampling 2 (Systematic) | 93.51% |
| M2 - Decision Tree | Sampling 3 (Stratified) | 93.51% |
| M3 - Random Forest | Sampling 1 (Simple Random) | 97.40% |
| M4 - SVM | Sampling 3 (Stratified) | 96.10% |
| M5 - Gradient Boosting | Sampling 2 (Systematic) | 96.10% |

![Best Sampling per Model](results/best_sampling_per_model.png)

### Best Model for Each Sampling Technique

| Sampling Technique | Best Model | Accuracy |
|-------------------|------------|----------|
| Sampling 1 (Simple Random) | M3 - Random Forest | 97.40% |
| Sampling 2 (Systematic) | M3 - Random Forest | 97.40% |
| Sampling 3 (Stratified) | M3 - Random Forest | 97.40% |
| Sampling 4 (Cluster) | M3 - Random Forest | 96.10% |
| Sampling 5 (Cross-Val) | M3 - Random Forest | 97.40% |

**Random Forest (M3) is consistently the best-performing model across all sampling techniques**, achieving 96.10-97.40% accuracy regardless of how the sample was drawn.

---

## Discussion

1. **Class Imbalance Handling**: The original dataset had a 84.8:1 imbalance ratio. SMOTE effectively addressed this by generating synthetic minority class samples, creating a perfectly balanced dataset of 1526 records before any sampling was applied.

2. **Sampling Technique Impact**: Different sampling techniques produce samples with different characteristics:
   - **Stratified Sampling** performed best for Decision Tree and SVM because it preserves the exact class ratio, providing both models with well-represented training data.
   - **Systematic Sampling** worked best for Logistic Regression and Gradient Boosting, likely because the evenly-spaced selection captured a broad range of data patterns.
   - **Simple Random Sampling** gave the best results for Random Forest, which is already robust to sample variation due to its ensemble nature.
   - **Cluster Sampling** generally showed lower performance due to potential cluster-level bias -- some clusters may not represent the full data distribution.

3. **Model Robustness**: Random Forest consistently outperformed all other models across every sampling technique. This is expected because:
   - It aggregates predictions from multiple decision trees, reducing variance
   - It is inherently robust to noise and overfitting
   - It handles high-dimensional data (30 features) effectively

4. **No Single Best Sampling Technique**: The results demonstrate that no single sampling method universally outperforms others. The optimal choice depends on the model being used, reinforcing the importance of experimenting with multiple sampling strategies.

---

## Conclusion

This assignment demonstrates that the choice of sampling technique has a measurable impact on machine learning model performance. While Random Forest proved to be the most robust model regardless of sampling method, other models showed significant sensitivity to how training data was sampled. For imbalanced datasets, the combination of SMOTE for balancing followed by Stratified Sampling for sample selection provides the most reliable results across different model types.

---

## How to Run

```bash
pip install -r requirements.txt
```

Open `Sampling_Assignment.ipynb` in Google Colab or Jupyter Notebook and run all cells sequentially.

---

## Tech Stack

| Library | Purpose |
|---------|---------|
| pandas | Data manipulation |
| numpy | Numerical computing |
| scikit-learn | ML models, sampling, evaluation |
| imbalanced-learn | SMOTE oversampling |
| matplotlib | Visualizations |
| seaborn | Statistical plots |
