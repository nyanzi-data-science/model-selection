# Thera Bank Credit Card Churn Prediction

An end-to-end machine learning classification pipeline built to identify customers likely to churn from Thera Bank's credit card services. This repository showcases a structured approach to **data preprocessing, feature selection, handling class imbalance, multi-model evaluation, and hyperparameter tuning** using `scikit-learn`, `imbalanced-learn`, and `XGBoost`.

View the [Project Presentation](./reports/thera_bank_churn_presentation.pdf).

---

## Table of Contents
- [Problem Statement & Business Context](#problem-statement--business-context)
- [Dataset Overview](#dataset-overview)
- [Project Architecture](#project-architecture)
- [Key Technical Highlights](#key-technical-highlights)
  - [1. Data Preprocessing & Feature Selection](#1-data-preprocessing--feature-selection)
  - [2. Handling Class Imbalance](#2-handling-class-imbalance)
  - [3. Model Evaluation Strategy](#3-model-evaluation-strategy)
  - [4. Hyperparameter Tuning](#4-hyperparameter-tuning)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Tech Stack](#tech-stack)

---

## Problem Statement & Business Context

Thera Bank has experienced a steep decline in active credit card users. Because credit cards generate significant revenue through annual fees, balance transfers, cash advances, late payments, and foreign transaction fees, customer attrition directly impacts the bank's bottom line.

**Objective:** Build a robust binary classification model to predict whether a customer will leave (`Attrited Customer`) or stay (`Existing Customer`), enabling the bank to proactively improve services and retain at-risk cardholders.

---

## Dataset Overview

* **Source:** `BankChurners.csv`
* **Dimensions:** `10,127` rows × `21` columns (`0` duplicate records)
* **Target Variable:** `Attrition_Flag` (Binary encoded: `0` = Existing Customer, `1` = Attrited Customer)
* **Class Distribution:** Imbalanced — `8,500` Existing Customers (~83.9%) vs. `1,627` Attrited Customers (~16.1%)

### Data Quality Findings
| Column | Missing / Anomaly | Notes |
| :--- | :--- | :--- |
| `Education_Level` | **15.0%** missing | Categorical (`Graduate`, `High School`, `Uneducated`, `College`, `Post-Graduate`, `Doctorate`) |
| `Marital_Status` | **7.4%** missing | Categorical (`Married`, `Single`, `Divorced`) |
| `Income_Category` | `1,112` entries labeled `"abc"` | Requires treatment/imputation during preprocessing |
| `CLIENTNUM` | Unique Identifier | Dropped prior to modeling |

### Notable Feature Relationships
$$\left(\frac{\text{Avg\_Open\_To\_Buy}}{\text{Credit\_Limit}}\right) + \text{Avg\_Utilization\_Ratio} = 1$$

---

## Project Architecture

```mermaid
flowchart LR
    A[Raw Data\n10,127 × 21] --> B[EDA & Data\nQuality Audit]
    B --> C[Feature Selection\n& Engineering]
    C --> D[Pipeline & ColumnTransformer\nImputation · Scaling · OHE]
    D --> E[Resampling\nSMOTE / RandomUnderSampler]
    E --> F[Model Comparison\nStratifiedKFold CV]
    F --> G[Hyperparameter Tuning\nRandomizedSearchCV]
    G --> H[Final Evaluation\nRecall · F1 · ROC-AUC]
```

---

## Key Technical Highlights

### 1. Data Preprocessing & Feature Selection
* **Identifier Removal:** Dropped `CLIENTNUM` to prevent data leakage and eliminate non-predictive noise.
* **Leakage-Free Pipelines:** Structured transformations using `sklearn.pipeline.Pipeline` and `ColumnTransformer`, applying `SimpleImputer` for missing values, `StandardScaler` / `MinMaxScaler` for numerical scaling, and `OneHotEncoder` for categorical variables.
* **Domain-Aware EDA:** Custom visualization helpers (`histogram_boxplot`, `labeled_barplot`, `stacked_barplot`, `distribution_plot_wrt_target`) to inspect skewness, outliers (e.g., right-skewed `Credit_Limit` ranging from $1,438 to $34,516), and target separability before selecting final features.

### 2. Handling Class Imbalance
With only **16.1%** of accounts churning, accuracy alone is misleading. Both oversampling and undersampling strategies from `imblearn` are integrated into the experimentation workflow:
* **`SMOTE`** (Synthetic Minority Over-sampling Technique)
* **`RandomUnderSampler`**

### 3. Model Evaluation Strategy
Evaluated a diverse suite of linear, tree-based, bagging, and boosting classifiers using **Stratified K-Fold Cross-Validation** (`StratifiedKFold` & `cross_val_score`) to preserve class proportions across folds:
* Logistic Regression (`LogisticRegression`)
* Decision Tree (`DecisionTreeClassifier`)
* Bagging Classifier (`BaggingClassifier`)
* Random Forest (`RandomForestClassifier`)
* AdaBoost (`AdaBoostClassifier`)
* Gradient Boosting (`GradientBoostingClassifier`)
* XGBoost (`XGBClassifier`)

**Evaluation Metrics Tracked:**
* **Recall** *(primary focus to minimize missed churners / False Negatives)*
* **Precision & F1-Score**
* **ROC-AUC Score**
* **Confusion Matrix** (`ConfusionMatrixDisplay`)
* **Accuracy** *(reference only)*

### 4. Hyperparameter Tuning
* Systematically optimized top-performing candidate models using **`RandomizedSearchCV`** to balance search breadth across ensemble hyperparameters with computational efficiency.

---

## Repository Structure

```text
├── notebooks/
│   └── thera_bank_churn_prediction.ipynb   # Full EDA, preprocessing, modeling & tuning notebook
├── data/
│   └── BankChurners.csv                    # Dataset (or instructions to download)
├── docs/
│   └── thera_bank_churn_presentation.pdf   # Executive presentation / slide deck
├── README.md                               # Project documentation
└── requirements.txt                        # Python dependencies
```

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/nyanzi-data-science/model-selection.git
   cd model-selection
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Core packages: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `imbalanced-learn`, `xgboost`)*

3. **Run the notebook:**
   Update the dataset path in the loading cell to point to your local copy of `BankChurners.csv` (e.g., `./data/BankChurners.csv`), then run all cells sequentially in Jupyter or Google Colab.

---

## Tech Stack
* **Data Manipulation:** `pandas`, `numpy`
* **Visualization:** `matplotlib`, `seaborn`
* **Modeling & Pipelines:** `scikit-learn`, `xgboost`, `imbalanced-learn`