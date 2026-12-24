---
slug: missing-values
summary: Missing data is the norm, and how it's missing (completely at random, at random, or not at random) decides what's safe to do. Learn deletion, simple and model-based imputation, missing indicators, models that handle NaN natively, and how to evaluate imputation without leaking information.
difficulty: intermediate
minutes: 40
prerequisites: [data-cleaning, scikit-learn]
visualizations: []
next: outlier-detection
tags: [missing values, imputation, mcar, mar, mnar, missing indicator, knn imputer, iterative imputer]
practice:
  - q: "Income is missing for 15% of loan applicants, mostly for self-employed people. Is this MCAR, MAR or MNAR, and what would you do?"
    solution: "Missingness depends on an observed variable (employment type), so it's at least MAR — possibly MNAR if people with low or irregular incomes are less likely to report. Impute using related features (e.g. median by employment type or IterativeImputer), and add an 'income_missing' indicator so the model can learn from the missingness itself. Don't drop these rows: that would under-represent self-employed applicants."
  - q: "Why must the imputer be fitted on the training set only?"
    solution: "Imputation statistics (means, medians, model parameters) computed on all data include test-set information, leaking it into training and producing optimistic evaluation. Fit it on training data (inside a Pipeline during cross-validation) and apply the learned values to validation/test/production data."
  - q: "A column is 85% missing. What are your options?"
    solution: "Investigate why. If the missingness itself is informative (e.g. 'has_secondary_phone'), replace the column with a binary indicator (plus maybe the value where present). If it's random and uninformative, drop it. If the values matter where present, keep an indicator plus imputed value, or use a model with native missing-value handling. Avoid sophisticated imputation of mostly-missing columns — it fabricates most of the data."
interview:
  - q: "Explain MCAR, MAR and MNAR."
    a: "MCAR (missing completely at random): missingness is unrelated to any data, e.g. random sensor dropouts; deleting rows only loses efficiency. MAR (missing at random): missingness depends on observed variables, e.g. older patients skip a question more often; imputation conditioned on those variables gives unbiased results. MNAR (missing not at random): missingness depends on the unobserved value itself, e.g. high earners hide income; no standard imputation fully fixes it — use domain knowledge, missing indicators, sensitivity analysis or explicit modelling of the missingness."
  - q: "Mean imputation vs model-based imputation — trade-offs?"
    a: "Mean/median imputation is simple, fast, robust and leak-free in a pipeline, but shrinks variance, distorts distributions and correlations, and ignores relationships with other features. Model-based imputation (KNN, iterative/MICE, random-forest based) uses other features to predict missing values, preserving relationships better, but is slower, can overfit, and must be fitted only on training data. For prediction tasks with tree ensembles, simple imputation plus a missing indicator — or native NaN handling — often performs as well as complex methods; for statistical inference, multiple imputation matters more."
quiz:
  - kind: mcq
    prompt: "People with very high incomes refusing to report income is:"
    options: ["MCAR", "MAR", "MNAR", "Not missing data"]
    answer: 2
    explanation: "Missingness depends on the missing value itself."
  - kind: mcq
    prompt: "A missing-value indicator feature helps because:"
    options: ["It removes NaNs", "Missingness itself can carry predictive signal", "It scales the data", "It's required by sklearn"]
    answer: 1
    explanation: "SimpleImputer(add_indicator=True) adds it."
  - kind: mcq
    prompt: "Which models can handle NaN inputs natively?"
    options: ["LinearRegression", "HistGradientBoosting, LightGBM, XGBoost", "SVC", "KNeighborsClassifier"]
    answer: 1
    explanation: "They learn which branch missing values should go to."
  - kind: mcq
    prompt: "Mean imputation tends to:"
    options: ["Increase the variance of the feature", "Reduce the variance and weaken correlations", "Have no effect on distributions", "Create outliers"]
    answer: 1
    explanation: "Many identical values pile up at the mean."
  - kind: mcq
    prompt: "For a time series of sensor readings with gaps, a natural imputation is:"
    options: ["Global mean", "Forward fill or interpolation within each sensor", "Random values", "Dropping the sensor"]
    answer: 1
    explanation: "Use the temporal structure (without using future values in real-time settings)."
---

## [overview] What are missing values?

**Missing values** are absent entries: NaN/None/null in data, or disguised placeholders (empty strings, 0, −1, 999, "unknown"). How to handle them depends on **why** they're missing:

| Mechanism | Meaning | Example | Consequence |
|---|---|---|---|
| **MCAR** | unrelated to anything | random sensor failures | deleting rows loses data but doesn't bias |
| **MAR** | depends on *observed* variables | older users skip a survey question | impute using those variables |
| **MNAR** | depends on the *missing value itself* | high earners hide income | bias unless modelled; indicators help |

## [why] Why this matters for AI engineers

- Most models (linear, SVM, k-NN, neural networks, sklearn random forests) can't accept NaN at all.
- **Dropping rows** can throw away most of the data and bias it towards complete-information users.
- **Missingness is often predictive**: a missing phone number or an unanswered question can signal risk or disengagement.
- **Production data has new missingness patterns** (a broken upstream feed); pipelines must handle them gracefully and monitoring must catch them.

## [intuition] The intuition

Missing data is like a survey with blank answers. If blanks are random coffee spills (MCAR), you can ignore them. If younger people skip the income question more often (MAR), you can estimate their income from their age and job. If people skip the income question *because* their income is unusual (MNAR), the blank itself is information — and guessing "average" will mislead you.

## [technical] How it works

### 1. Find and quantify

```pysnippet
df.replace({-1: np.nan, 999: np.nan, "": np.nan, "unknown": np.nan}, inplace=True)  # disguised missing
df.isna().mean().sort_values(ascending=False)          # missing rate per column
df.isna().groupby(df["segment"]).mean()                 # does missingness differ by segment?
df[col].isna().astype(int).corr(target)                 # is missingness predictive?
```

### 2. Strategies

| Strategy | When | Tool |
|---|---|---|
| Drop rows | few missing, MCAR, lots of data | `dropna(subset=...)` |
| Drop column | mostly missing and uninformative | `drop(columns=...)` |
| Constant / "missing" category | categorical features | `SimpleImputer(strategy="constant")` |
| Mean / median / mode | quick, robust baseline | `SimpleImputer` |
| Group-wise statistics | missingness related to a group | `groupby().transform("median")` (fit on train) |
| Missing indicator | missingness informative (MNAR, MAR) | `add_indicator=True`, `MissingIndicator` |
| KNN imputation | local similarity between rows | `KNNImputer` |
| Iterative / MICE | relationships between features | `IterativeImputer` |
| Time-series fill | sequential data | `ffill`, `interpolate` (no future leakage) |
| Native handling | tree boosting | HistGradientBoosting, LightGBM, XGBoost, CatBoost |

### 3. Avoid leakage

Fit imputers on training data only — inside a `Pipeline` evaluated with cross-validation. In time series, never fill from the future (`bfill`) in features used for real-time prediction.

### 4. Evaluate imputation

- **Downstream**: compare model performance with different strategies via cross-validation (what matters for prediction).
- **Reconstruction**: hide known values artificially, impute, and measure error (RMSE) — useful for comparing imputers.
- Check imputed distributions against observed ones.

### 5. Multiple imputation (for inference)

When estimating effects or uncertainty (statistics, causal analysis), impute several times with randomness (MICE), analyse each, and pool the results, so uncertainty from missingness is reflected.

## [simple] A simple program to start with

An empty cell is called a missing value. You can drop it or fill it.

```python
import pandas as pd

marks = pd.Series([60, None, 80, None, 100])

print("Missing:", marks.isna().sum())
print("Dropped:", marks.dropna().tolist())
print("Filled:", marks.fillna(marks.median()).tolist())
```

```output
Missing: 2
Dropped: [60.0, 80.0, 100.0]
Filled: [60.0, 80.0, 80.0, 80.0, 100.0]
```

**What it does:** Two values are missing. Dropping them loses two rows. Filling puts the middle value (80) in the gaps and keeps all the rows.

## [example] Worked example: credit applications

- `income`: 12% missing, higher for self-employed (MAR/MNAR). → median imputation by employment type + `income_missing` indicator.
- `previous_loans`: missing means "never had a loan" (structural) → fill with 0 (domain knowledge), not the median.
- `secondary_phone`: 70% missing → replace with `has_secondary_phone` binary.
- `employer_name`: 5% missing → category "MISSING".
- Model comparison with 5-fold CV (ROC-AUC): drop rows with any missing 0.71 (and 30% of data lost); median only 0.75; median + indicators 0.77; HistGradientBoosting with native NaN 0.78.

The indicator for income turned out to be one of the top-10 features — missingness was informative.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
n = 3000
age = rng.uniform(20, 70, n)
income = 20 + 0.8 * age + rng.normal(0, 8, n)            # depends on age
debt = rng.gamma(2, 10, n)
logit = -2 + 0.06 * debt - 0.04 * income + 0.02 * age
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X_full = np.column_stack([age, income, debt])

# MNAR-ish: low incomes are more likely to be missing; defaulters skip more often too
X = X_full.copy()
p_missing = 0.05 + 0.35 * (income < np.percentile(income, 30)) + 0.1 * y
missing = rng.random(n) < p_missing
X[missing, 1] = np.nan
print(f"income missing: {missing.mean():.1%}; default rate missing {y[missing].mean():.2f} vs observed {y[~missing].mean():.2f}")
print(f"mean income observed {np.nanmean(X[:, 1]):.1f} vs true {income.mean():.1f}  <- complete-case bias")

# Reconstruction error of different imputers on the hidden values
for name, imp in [("mean", SimpleImputer(strategy="mean")), ("median", SimpleImputer(strategy="median")),
                  ("knn", KNNImputer(n_neighbors=10)), ("iterative", IterativeImputer(random_state=0))]:
    filled = imp.fit_transform(X)
    rmse = np.sqrt(np.mean((filled[missing, 1] - income[missing]) ** 2))
    print(f"{name:9s} imputation RMSE on missing incomes: {rmse:6.2f}  | std after imputation {filled[:, 1].std():.1f}")
print(f"true income std {income.std():.1f}")

# Downstream model performance (imputation fitted inside each CV fold)
def cv_auc(model, data, target):
    return cross_val_score(model, data, target, cv=5, scoring="roc_auc").mean()
complete = ~np.isnan(X).any(axis=1)
print(f"\ndrop rows ({complete.mean():.0%} kept): AUC {cv_auc(make_pipeline(StandardScaler(), LogisticRegression()), X[complete], y[complete]):.3f}")
print(f"median imputation:        AUC {cv_auc(make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression()), X, y):.3f}")
print(f"median + indicator:       AUC {cv_auc(make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(), LogisticRegression()), X, y):.3f}")
print(f"iterative + indicator:    AUC {cv_auc(make_pipeline(IterativeImputer(random_state=0, add_indicator=True), StandardScaler(), LogisticRegression()), X, y):.3f}")
print(f"HistGB native NaN:        AUC {cv_auc(HistGradientBoostingClassifier(max_depth=3, random_state=0), X, y):.3f}")

# Time-series gaps: forward fill and interpolation within each sensor
ts = pd.DataFrame({"sensor": ["a"] * 6 + ["b"] * 6,
                   "value": [1.0, np.nan, np.nan, 4.0, 5.0, np.nan, 10, 11, np.nan, 13, np.nan, 15]})
ts["ffill"] = ts.groupby("sensor")["value"].ffill()
ts["interp"] = ts.groupby("sensor")["value"].transform(lambda s: s.interpolate(limit_area="inside"))
print("\n", ts)
```

## [mistakes] Common mistakes

- **Dropping rows by default**, losing data and biasing towards complete records.
- **Missing disguised missing values** (0, −1, 999, "", "unknown").
- **Fitting imputers on the full dataset** before splitting.
- **Imputing structural missingness** with statistics (no loans → 0, not the median).
- **Forgetting missing indicators** when missingness is informative.
- **Backward-filling time series** with future values for real-time features.
- **Not monitoring missing rates in production** — a spike usually means a broken upstream feed.

## [summary] Key takeaways

- Understand why data is missing: MCAR, MAR or MNAR — and look for disguised missing values.
- Options: drop, simple imputation, group-wise, KNN/iterative imputation, time-series filling, native NaN handling.
- Add missing indicators when missingness may carry signal.
- Fit imputers on training data inside pipelines and evaluate strategies by downstream cross-validated performance.
