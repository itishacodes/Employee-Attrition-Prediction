# Employee Attrition Prediction: Decision Tree vs. Random Forest

A comparison of Decision Tree and Random Forest classifiers for predicting whether an employee is likely to leave an organization, based on demographic, professional, and work-related attributes. The project shows why accuracy alone is a misleading metric on an imbalanced dataset.

## Objective

Build and compare two tree-based classification models for employee attrition, and evaluate them on the class that matters to the business: employees who actually leave.

## Dataset

- **Source:** [Kaggle: IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- **Size:** 1,470 records, 35 columns
- **Target variable:** `Attrition` (Yes/No), imbalanced with about 16% of employees leaving
- **Numerical features:** Age, DailyRate, DistanceFromHome, MonthlyIncome, TotalWorkingYears, YearsAtCompany, and other job and satisfaction-related columns
- **Categorical features:** BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime
- **Dropped columns:** `EmployeeCount`, `StandardHours`, `Over18` (constant for all rows) and `EmployeeNumber` (non-predictive ID)

## Methodology

### 1. Data Understanding
Inspected the records, identified numerical and categorical features and the target, and reviewed summary statistics and class balance.

### 2. Preprocessing
- Checked for missing values (none found).
- Removed constant and ID columns.
- **Encoding:** label encoding for `Attrition`, `OverTime`, and `Gender`; one-hot encoding for `BusinessTravel`, `Department`, `EducationField`, `JobRole`, and `MaritalStatus`.
- **Split:** 80% training, 20% testing, stratified, with `random_state=42`.

### 3. Model Development
- **Model 1:** `DecisionTreeClassifier`.
- **Model 2:** `RandomForestClassifier` with 100 estimators.
- Both were trained on the same training set and evaluated on the same test set for a fair comparison.

### 4. Evaluation
Accuracy, precision, recall, and F1-score, a confusion matrix for each model, a Random Forest feature importance plot, and a side-by-side metric comparison.

## Results

Metrics for the attrition ("Yes") class are shown, since it is the class of business interest.

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Accuracy (overall) | 0.759 | 0.827 |
| Precision (Yes) | 0.293 | 0.300 |
| Recall (Yes) | 0.362 | 0.064 |
| F1-score (Yes) | 0.324 | 0.105 |

## Key Findings

- **Random Forest has higher accuracy (82.7% vs. 75.9%), but much lower recall on attrition (6.4% vs. 36.2%).** Its accuracy advantage comes mostly from predicting the majority "No" class well, a direct effect of the roughly 16% attrition rate.
- **Accuracy is misleading here.** If the goal is to catch employees likely to leave, the model that looks better on accuracy performs worse on the class that matters most.
- **Important features:** the Random Forest feature importances rank `MonthlyIncome`, `Age`, `TotalWorkingYears`, `DailyRate`, `OverTime`, and `YearsAtCompany` among the most influential predictors, which fits common HR intuition about compensation, tenure, and workload.
- **Both models miss many true attrition cases**, so neither is reliable enough for real HR decisions without further work.

## Model Trade-offs

| | Decision Tree | Random Forest |
|---|---|---|
| Strength | Interpretable; higher recall on attrition in this experiment | Averages many trees, which reduces variance and overfitting |
| Limitation | Prone to overfitting; unstable to small data changes | Less interpretable; biased toward the majority class on imbalanced data; higher computational cost |

## Future Work

- Handle class imbalance with `class_weight='balanced'`, or with resampling such as SMOTE or undersampling.
- Tune the classification threshold to favor recall on the attrition class.
- Tune hyperparameters (tree depth, number of estimators) with cross-validation.
- Evaluate with precision-recall curves and ROC-AUC rather than accuracy.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn

## Repository Contents

- `Assignment-5.ipynb`: full notebook with code, outputs, and plots
- `README.md`: this file

## How to Run

```bash
git clone <repository-url>
cd <repository-folder>
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook Assignment-5.ipynb
```

Download the dataset from the Kaggle link above and place it in the project folder before running the notebook.
