---
slug: data-preprocessing
summary: Preprocessing turns raw data into model-ready inputs — fixing types, cleaning, imputing, encoding, scaling, transforming and splitting — in a fixed order that avoids leakage. Learn the standard pipeline, what each model family needs, and how to package preprocessing so training and serving match.
difficulty: beginner
minutes: 40
prerequisites: [data-types, scikit-learn]
visualizations: []
next: data-cleaning
tags: [preprocessing, pipeline, scaling, encoding, imputation, train test split, leakage, transformation]
practice:
  - q: "Put these steps in the correct order: impute missing values, split into train/test, fit the model, one-hot encode, remove exact duplicate rows, standardise."
    solution: "1) Remove exact duplicates (and other cleaning that uses no statistics) on the full dataset, 2) split into train/test, 3) impute, 4) one-hot encode, 5) standardise — steps 3–5 fitted on the training set only, typically inside a Pipeline — 6) fit the model. Imputing/encoding/scaling before the split would leak test statistics."
  - q: "Which preprocessing does a random forest need compared with logistic regression?"
    solution: "Random forest: no scaling needed (splits are scale-invariant); it needs numeric input in sklearn (encode categoricals, ordinal encoding often works fine) and imputation (or use HistGradientBoosting which handles NaN). Logistic regression: imputation, one-hot encoding of nominal features, scaling (important for regularisation and convergence), and possibly transforms of skewed features and interaction terms."
  - q: "A feature 'income' is extremely right-skewed. What transformations would you try?"
    solution: "log1p(income) (handles zeros), Box-Cox (positive values only) or Yeo-Johnson (any values) via PowerTransformer, quantile transform to uniform/normal, or binning. Fit parameterised transforms on training data only."
interview:
  - q: "What is data leakage in preprocessing and how do you prevent it?"
    a: "When preprocessing uses information unavailable at prediction time or from the evaluation data — e.g. scaling with statistics computed on the full dataset, imputing with global means, target encoding without out-of-fold computation, or feature selection on all data before cross-validation. It inflates evaluation scores. Prevent it by splitting first, fitting every learned transformation only on training folds (Pipelines inside cross-validation), and using time-aware splits for temporal data."
  - q: "Why package preprocessing with the model?"
    a: "So the exact same transformations — with the same fitted parameters (means, categories, vocabularies) — are applied at serving time. Separate re-implementations cause training/serving skew, one of the most common production ML bugs. A serialised sklearn Pipeline, a TF/Keras preprocessing layer, or a shared feature library/feature store guarantees consistency and simplifies deployment."
quiz:
  - kind: mcq
    prompt: "Which models are generally insensitive to feature scaling?"
    options: ["k-NN", "SVM with RBF kernel", "Decision trees and tree ensembles", "Logistic regression with L2"]
    answer: 2
    explanation: "Splits depend only on the order of values."
  - kind: mcq
    prompt: "StandardScaler transforms each feature to:"
    options: ["Range [0, 1]", "Mean 0, standard deviation 1", "Median 0", "Integer values"]
    answer: 1
    explanation: "MinMaxScaler gives [0, 1]."
  - kind: mcq
    prompt: "The correct moment to split data into train and test sets is:"
    options: ["After all preprocessing", "Before fitting any learned preprocessing", "After training", "Never"]
    answer: 1
    explanation: "Fit transformations on training data only."
  - kind: mcq
    prompt: "A log transform is most useful for:"
    options: ["Categorical features", "Right-skewed positive features like income or counts", "Already normal features", "Binary features"]
    answer: 1
    explanation: "It compresses the long tail."
---

## [overview] What is data preprocessing?

**Data preprocessing** converts raw data into a clean numeric representation a model can learn from. A standard order:

1. **Understand and fix types** (numbers stored as text, dates, categories).
2. **Clean** (duplicates, invalid values, inconsistent labels, units).
3. **Split** into train / validation / test (by time or group when needed).
4. **Impute** missing values.
5. **Handle outliers** (cap, transform, or flag).
6. **Encode** categorical variables.
7. **Transform** skewed features (log, power transforms).
8. **Scale** numeric features.
9. **Engineer / select** features.
10. **Package** everything learned in steps 4–9 into a pipeline fitted on training data.

Steps 1–2 use only per-row logic and can be applied to all data; steps 4–9 **learn parameters** and must be fitted on training data only.

## [why] Why this matters for AI engineers

- Models assume numeric, complete, well-scaled inputs; raw data is none of these.
- **Preprocessing choices often matter more than model choice** on tabular data.
- **Leakage** from preprocessing is the most common reason offline metrics don't hold in production.
- **Training/serving skew** comes from preprocessing implemented twice.
- Even for LLM and deep learning systems, preprocessing (text normalisation, tokenisation, image resizing) must match between training and inference.

## [intuition] The intuition

Preprocessing is preparing ingredients before cooking: wash (clean), peel and chop to a consistent size (encode and scale), and replace missing ingredients sensibly (impute). The recipe must be written down so every cook prepares ingredients the same way — and you can't taste the dish meant for the judges (test set) while preparing yours.

## [technical] How it works

### What each model family needs

| Model | Scaling | Encoding | Missing values | Skew transforms |
|---|---|---|---|---|
| Linear / logistic regression | yes | one-hot | impute | helpful |
| k-NN, SVM, k-means, PCA | essential | one-hot | impute | helpful |
| Neural networks | essential | one-hot or embeddings | impute | helpful |
| Decision trees / random forest | no | ordinal OK | impute (sklearn RF) | not needed |
| Gradient boosting (HistGB, LightGBM, XGBoost, CatBoost) | no | native categorical support (varies) | native | not needed |

### Scaling

- `StandardScaler`: $(x - \mu) / \sigma$.
- `MinMaxScaler`: to [0, 1]; sensitive to outliers.
- `RobustScaler`: $(x - \text{median}) / \text{IQR}$; robust to outliers.

### Transformations

`np.log1p`, `PowerTransformer` (Box-Cox, Yeo-Johnson), `QuantileTransformer`, binning (`KBinsDiscretizer`), polynomial and interaction features (`PolynomialFeatures`), spline features.

### Encoding

`OneHotEncoder(handle_unknown="ignore", min_frequency=...)`, `OrdinalEncoder` (ordered categories), `TargetEncoder` (cross-fitted), hashing, embeddings for deep models.

### Splitting

`train_test_split(stratify=y)`, `GroupShuffleSplit` (no user in both sets), time-based cut-offs for temporal data. Keep the test set untouched until the end.

### Pipelines

```pysnippet
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), PowerTransformer(), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat_cols),
])
model = make_pipeline(pre, LogisticRegression(max_iter=1000))
```

Fitted pipelines store learned parameters (medians, category lists, lambdas, means) and apply them identically to new data.

### Unstructured data preprocessing

- Text: Unicode normalisation, lowercasing (model-dependent), removing boilerplate, tokenisation with the model's tokenizer.
- Images: resize/crop, convert colour space, normalise with the training mean/std, augment only in training.
- Audio: resample, trim silence, compute spectrograms.

## [simple] A simple program to start with

Preprocessing gets raw data ready for a model.

```python
import pandas as pd

raw = pd.DataFrame({"city": [" chennai", "DELHI", "Delhi "], "age": [20, None, 40]})

raw["city"] = raw["city"].str.strip().str.title()
raw["age"] = raw["age"].fillna(raw["age"].mean())
print(raw)
```

```output
      city   age
0  Chennai  20.0
1    Delhi  30.0
2    Delhi  40.0
```

**What it does:** We remove extra spaces, make the capital letters the same, and fill the empty age with the average (30).

## [example] Worked example: a leakage-free pipeline

Dataset: 10,000 loan applications, 12 numeric + 5 categorical features, 8% missing incomes, skewed amounts, 6% defaults.

1. Fix types (dates, currency strings), drop exact duplicates.
2. Stratified 80/20 split → test set set aside.
3. Pipeline: median imputation + missing indicator, Yeo-Johnson transform, standard scaling for numerics; most-frequent imputation + one-hot (min_frequency=20) for categoricals; logistic regression with class weights.
4. 5-fold stratified CV on the training set: ROC-AUC 0.78 ± 0.01. A version that scaled and imputed before splitting reported 0.80 — the difference is optimism from leakage plus noise; trust the pipeline version.
5. Fit on all training data, evaluate once on test (0.77), serialise the whole pipeline.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler, RobustScaler, MinMaxScaler

rng = np.random.default_rng(0)
n = 4000
df = pd.DataFrame({
    "income": rng.lognormal(10.5, 0.8, n),
    "loan_amount": rng.lognormal(9, 1.0, n),
    "age": rng.integers(18, 75, n).astype(float),
    "employment": rng.choice(["salaried", "self-employed", "unemployed", "retired"], n, p=[0.6, 0.2, 0.1, 0.1]),
    "region": rng.choice(["north", "south", "east", "west", "islands"], n, p=[0.3, 0.3, 0.2, 0.19, 0.01]),
})
logit = -3 + 1.2 * np.log(df.loan_amount / df.income + 1e-9) * 0.5 + 1.0 * (df.employment == "unemployed")
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df.loc[rng.random(n) < 0.08, "income"] = np.nan
print(f"default rate {y.mean():.3f}, missing income {df.income.isna().mean():.3f}, income skew {df.income.skew():.2f}")

# Scalers compared on a feature with an outlier
x = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
for scaler in (StandardScaler(), MinMaxScaler(), RobustScaler()):
    print(f"{type(scaler).__name__:15s}", scaler.fit_transform(x).ravel().round(2))

# Split FIRST, then fit preprocessing inside a pipeline
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=0)
num, cat = ["income", "loan_amount", "age"], ["employment", "region"]
pre = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), PowerTransformer(), StandardScaler()), num),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", min_frequency=50)), cat),
])
model = make_pipeline(pre, LogisticRegression(max_iter=1000, class_weight="balanced"))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
print(f"\npipeline CV ROC-AUC {scores.mean():.3f} ± {scores.std():.3f}")

model.fit(X_train, y_train)
from sklearn.metrics import roc_auc_score
print("test ROC-AUC:", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
print("output features:", list(model[0].get_feature_names_out())[:8], "...")

# The fitted pipeline remembers its learned parameters
imputer = model[0].named_transformers_["num"][0]
print("learned medians:", dict(zip(num, imputer.statistics_.round(1))))

# New data with an unseen category and missing value works at serving time
new = pd.DataFrame([{"income": np.nan, "loan_amount": 25000.0, "age": 30.0, "employment": "student", "region": "north"}])
print("prediction for unseen category:", model.predict_proba(new)[0, 1].round(3))
```

## [mistakes] Common mistakes

- **Fitting scalers, imputers or encoders before splitting** (leakage).
- **Scaling for tree models** (harmless but pointless) — and forgetting it for distance-based models (harmful).
- **One-hot encoding high-cardinality features** into thousands of sparse columns without grouping rare levels.
- **MinMax scaling with outliers**, squashing most values into a tiny range.
- **Re-implementing preprocessing in the serving code.**
- **Augmenting validation/test images**, or normalising images with statistics different from training.

## [summary] Key takeaways

- Preprocessing: fix types → clean → split → impute → handle outliers → encode → transform → scale → engineer.
- Anything that learns parameters is fitted on training data only.
- Different models need different preprocessing; trees need the least, distance-based and linear models the most.
- Package preprocessing with the model (Pipeline) so training and serving always match.
