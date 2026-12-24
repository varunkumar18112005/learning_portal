---
slug: cross-validation
summary: Cross-validation estimates generalisation by training and evaluating a model on several different splits of the data. Learn k-fold, stratified, grouped and time-series CV, how to put preprocessing inside the folds, nested CV for honest hyperparameter tuning, how to read the variance of fold scores, and the cost trade-offs.
difficulty: intermediate
minutes: 40
prerequisites: [train-val-test, data-leakage]
visualizations: []
next: regression-metrics
tags: [cross validation, k fold, stratified k fold, group k fold, time series split, nested cross validation, hyperparameter tuning, leakage]
practice:
  - q: "With 5-fold CV on 1,000 rows, how many rows are used for training and validation in each fold, and how many models are trained?"
    solution: "Each fold holds out 200 rows for validation and trains on 800. Five models are trained; every row is used for validation exactly once. The CV score is the mean of the 5 validation scores (report the standard deviation too)."
  - q: "You tune 50 hyperparameter configurations with 5-fold CV and report the best mean CV score. Why is it optimistic and how does nested CV fix it?"
    solution: "Selecting the maximum of 50 noisy CV estimates is biased upward (you partly fit the noise of the folds). Nested CV wraps the whole tuning procedure in an outer CV: in each outer fold, an inner CV selects hyperparameters using only the outer training data, and the chosen model is evaluated on the untouched outer fold. The outer scores estimate the performance of the procedure 'tune then train'."
  - q: "Fold scores are 0.91, 0.62, 0.89, 0.90, 0.88. What should you investigate?"
    solution: "One fold is much worse — high variance across folds. Check whether that fold contains a distinct subgroup, time period or rare-class distribution (stratification/grouping issues), data quality problems or duplicates, and whether the model is unstable. Report mean ± std, and consider repeated CV, grouped/time-based splits matching deployment, or more data."
interview:
  - q: "How do you choose the right cross-validation scheme?"
    a: "Mirror deployment. i.i.d. data: KFold (shuffled) or StratifiedKFold for classification (preserves class ratios, especially for imbalance). Multiple rows per entity (users, patients, sessions): GroupKFold/StratifiedGroupKFold so an entity never appears in both training and validation. Temporal data or drift: TimeSeriesSplit or rolling/expanding windows, possibly with a gap to avoid leakage from overlapping features. Small data: more folds or repeated CV; large data: a single holdout may suffice. Always fit preprocessing inside folds via pipelines."
  - q: "Why must preprocessing be inside the cross-validation loop?"
    a: "Any step that learns from data — scaling statistics, imputation values, target encoding, feature selection, oversampling (SMOTE), PCA — leaks validation-fold information if fitted on the full dataset before splitting, inflating scores. Label-dependent steps (feature selection, target encoding, resampling) can inflate them dramatically. Putting them in a Pipeline passed to cross_val_score refits them on each training fold only, mimicking deployment."
quiz:
  - kind: mcq
    prompt: "In k-fold CV, each example is used for validation:"
    options: ["Never", "Exactly once", "k times", "Randomly"]
    answer: 1
    explanation: "And for training k − 1 times."
  - kind: mcq
    prompt: "For a dataset with many rows per customer, use:"
    options: ["KFold without shuffling", "GroupKFold by customer", "LeaveOneOut", "No validation"]
    answer: 1
    explanation: "Prevents identity leakage across folds."
  - kind: mcq
    prompt: "TimeSeriesSplit ensures:"
    options: ["Random folds", "Validation data always comes after training data", "Balanced classes", "Equal fold sizes always"]
    answer: 1
    explanation: "Train on the past, validate on the future."
  - kind: mcq
    prompt: "Nested cross-validation is used to:"
    options: ["Speed up training", "Get an unbiased estimate of performance when hyperparameters are tuned", "Increase training data", "Avoid scaling"]
    answer: 1
    explanation: "Inner loop tunes, outer loop evaluates."
  - kind: numeric
    prompt: "How many model fits does nested CV with 5 outer folds, 3 inner folds and 10 configurations need (excluding refits)?"
    answer: 150
    tolerance: 0
    explanation: "5 × 3 × 10."
---

## [overview] What is cross-validation?

**Cross-validation (CV)** evaluates a model by splitting data into $k$ **folds**: train on $k - 1$ folds, validate on the remaining one, repeat $k$ times so each fold is the validation set once, and average the scores.

$$\text{CV score} = \frac{1}{k}\sum_{j=1}^{k} \text{score}_j \qquad (\text{report} \pm \text{std})$$

Variants:

| Scheme | When |
|---|---|
| `KFold(shuffle=True)` | i.i.d. regression data |
| `StratifiedKFold` | classification; keeps class proportions per fold |
| `GroupKFold`, `StratifiedGroupKFold` | several rows per user/patient/document |
| `TimeSeriesSplit` | temporal data: train on past, validate on future |
| `RepeatedStratifiedKFold` | small data; reduce variance of the estimate |
| `LeaveOneOut` | tiny data (expensive, high variance) |

## [why] Why this matters for AI engineers

- A single train/validation split is **noisy**, especially with small or imbalanced data — CV gives a more reliable estimate and its uncertainty.
- CV is the backbone of **model selection and hyperparameter tuning** (`GridSearchCV`, `RandomizedSearchCV`, Optuna).
- Wrong CV (random folds for grouped or time data, preprocessing outside folds) is one of the most common sources of **leakage and over-optimistic results**.
- Out-of-fold predictions power **stacking**, **target encoding** and **error analysis** on every row.

## [intuition] The intuition

Judging a cook by a single dish is unreliable — maybe that recipe happened to suit them. Ask them to cook five different menus, each judged by a different panel, and average: you learn both how good they are and how consistent. CV does this with your data: every part of it gets a turn as the "judging panel".

## [technical] How it works

### Bias and variance of the estimate

- Larger $k$: more training data per fold (less pessimistic bias), more compute, fold scores more correlated.
- $k = 5$ or $10$ are standard. Repeated CV with different shuffles reduces variance.
- Fold-score **standard deviation** shows stability; differences between models smaller than this noise aren't meaningful.

### Preprocessing inside folds

```pysnippet
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_validate, StratifiedKFold
pipe = make_pipeline(SimpleImputer(), StandardScaler(), SelectKBest(k=20), LogisticRegression())
res = cross_validate(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                     scoring=["roc_auc", "average_precision"], return_train_score=True)
```

### Hyperparameter tuning and nested CV

- `GridSearchCV(pipe, grid, cv=5)` chooses hyperparameters by mean CV score, then refits on all data.
- Its `best_score_` is **optimistic** (selection bias). For an honest estimate, use **nested CV**: outer folds evaluate, inner folds tune — or keep a separate test set.

### Time series CV

`TimeSeriesSplit(n_splits, gap=...)`: expanding training window, validation on the following period. Use a **gap** when features use windows that could overlap the validation period. Rolling windows (fixed length) mimic retraining on recent data.

### Grouped CV

`GroupKFold(groups=user_id)`: all rows of a group in the same fold. `StratifiedGroupKFold` additionally balances classes.

### Out-of-fold predictions

`cross_val_predict` returns a prediction for every row from the model that didn't see it — for stacking, calibration analysis and finding systematically mispredicted segments.

### Cost

$k$ times the training cost (and $k_{\text{outer}} \times k_{\text{inner}} \times \#\text{configs}$ for nested CV). For large data or deep learning, a single well-designed holdout is usually enough.

## [simple] A simple program to start with

Test the model several times, each time on a different part of the data.

```python
from sklearn.model_selection import KFold

students = ["Asha", "Ben", "Chen", "Dev", "Eva", "Farid"]

for train, test in KFold(n_splits=3).split(students):
    print("Learn from:", [students[i] for i in train], "Test on:", [students[i] for i in test])
```

```output
Learn from: ['Chen', 'Dev', 'Eva', 'Farid'] Test on: ['Asha', 'Ben']
Learn from: ['Asha', 'Ben', 'Eva', 'Farid'] Test on: ['Chen', 'Dev']
Learn from: ['Asha', 'Ben', 'Chen', 'Dev'] Test on: ['Eva', 'Farid']
```

**What it does:** Everyone is used for testing exactly once. You take the average of the 3 scores, which is more reliable than one test.

## [example] Worked example: why one split isn't enough

A 300-row dataset (the one in the code below): logistic regression evaluated with 20 different random 80/20 splits gives accuracies from 0.63 to 0.78 — a 15-point range from luck alone. A single 5-fold run gives fold scores between 0.65 and 0.78 (mean 0.71 ± 0.05); 5-fold CV repeated 5 times gives 0.72 ± 0.05.

A random forest scores 0.83 ± 0.05 under the same repeated CV. The +0.11 difference is about twice the fold-to-fold spread, so it's a real improvement. A gap of 0.02 would not have been: always compare differences with the noise.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, GroupKFold, KFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, TimeSeriesSplit, cross_val_predict, cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = make_classification(n_samples=300, n_features=20, n_informative=5, flip_y=0.1, random_state=1)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

# Single splits are noisy
single = []
for s in range(20):
    X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=s)
    single.append(lr.fit(X_tr, y_tr).score(X_va, y_va))
print(f"20 random 80/20 splits: accuracy {min(single):.2f} to {max(single):.2f}")

scores = cross_val_score(lr, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
print("5-fold scores:", scores.round(3), f"mean {scores.mean():.3f} ± {scores.std():.3f}")
rep = cross_val_score(lr, X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0))
print(f"repeated 5x5 CV: {rep.mean():.3f} ± {rep.std():.3f}")
rf = cross_val_score(RandomForestClassifier(200, random_state=0, n_jobs=1), X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0))
print(f"random forest repeated CV: {rf.mean():.3f} ± {rf.std():.3f}  -> difference vs LR {rf.mean() - rep.mean():+.3f}")

# Leakage: feature selection outside vs inside the folds (noise-only data)
rng = np.random.default_rng(0)
Xn, yn = rng.normal(size=(200, 5000)), rng.integers(0, 2, 200)
chosen = SelectKBest(f_classif, k=20).fit(Xn, yn).get_support()
outside = cross_val_score(LogisticRegression(max_iter=1000), Xn[:, chosen], yn, cv=5).mean()
inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), Xn, yn, cv=5).mean()
print(f"\npure noise: selection outside CV {outside:.3f} | inside pipeline {inside:.3f} (truth 0.5)")

# Nested CV: honest estimate of 'tune then train'. Pure-noise data and 30 configurations,
# so any score above 0.5 is selection bias from picking the luckiest configuration.
rng_n = np.random.default_rng(0)
Xs_n, ys_n = rng_n.normal(size=(80, 300)), rng_n.integers(0, 2, 80)
pipe = make_pipeline(SelectKBest(f_classif), LogisticRegression(max_iter=500))
grid = {"selectkbest__k": [1, 2, 5, 10, 20, 50], "logisticregression__C": [0.01, 0.1, 1, 10, 100]}
search = GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=0))
best = search.fit(Xs_n, ys_n).best_score_
nested = cross_val_score(search, Xs_n, ys_n, cv=StratifiedKFold(5, shuffle=True, random_state=1))
print(f"GridSearchCV best_score_ {best:.3f} (optimistic) | nested CV {nested.mean():.3f} ± {nested.std():.3f} (truth 0.5)")

# Grouped data: rows from the same user must stay together
users = np.repeat(np.arange(60), 10)
user_effect = rng.normal(0, 2, 60)[users]                       # hidden per-user tendency, not a feature
fingerprint = rng.normal(size=(60, 3))[users] + rng.normal(0, 0.05, (600, 3))   # device/profile values that identify a user
Xg = np.column_stack([fingerprint, rng.normal(size=(600, 2))])
yg = (user_effect + rng.normal(0, 1, 600) > 0).astype(int)
model = RandomForestClassifier(200, random_state=0, n_jobs=1)
print(f"\ngrouped data: KFold {cross_val_score(model, Xg, yg, cv=KFold(5, shuffle=True, random_state=0)).mean():.3f} | "
      f"GroupKFold {cross_val_score(model, Xg, yg, cv=GroupKFold(5), groups=users).mean():.3f}  (new users are unpredictable here)")

# Time series: folds always validate on the future
for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=4, gap=2).split(np.arange(30))):
    print(f"time fold {i}: train 0-{tr.max()}, gap, validate {va.min()}-{va.max()}")

# Out-of-fold predictions for error analysis
oof = cross_val_predict(lr, X, y, cv=5, method="predict_proba")[:, 1]
print(f"\nout-of-fold predictions for all {len(oof)} rows; most confidently wrong rows: {np.argsort(-np.abs(oof - y))[:5].tolist()}")
```

## [mistakes] Common mistakes

- **Preprocessing or feature selection before CV** instead of inside a pipeline.
- **Random KFold on grouped or time-ordered data.**
- **Reporting GridSearchCV's best_score_ as final performance.**
- **Ignoring fold-score variance** and declaring winners within noise.
- **Not shuffling** ordered i.i.d. data (sorted by label) with plain KFold.
- **Tuning on CV and never testing on a held-out set** that mimics deployment.

## [summary] Key takeaways

- k-fold CV trains k models, validating each fold once; report mean ± std.
- Match the scheme to deployment: stratified, grouped, time-series.
- Keep all learned preprocessing inside folds with pipelines.
- Use nested CV (or a final test set) for honest estimates after tuning; use out-of-fold predictions for stacking and error analysis.
