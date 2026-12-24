---
slug: feature-selection
summary: Not every feature helps. Feature selection removes irrelevant, redundant or leaky features to improve generalisation, speed and interpretability. Learn filter methods (variance, correlation, mutual information), wrapper methods (RFE, sequential selection), embedded methods (L1, tree importance) and permutation importance — and how to select without leaking.
difficulty: intermediate
minutes: 40
prerequisites: [feature-engineering, mutual-information, regularization]
visualizations: []
next: eda
tags: [feature selection, mutual information, rfe, l1, lasso, permutation importance, multicollinearity, curse of dimensionality]
practice:
  - q: "You have 20,000 features and 500 samples. You select the 50 features most correlated with the target on all data, then run cross-validation and get 95% accuracy. What's wrong?"
    solution: "Selection used the labels of every sample, including those later used as validation folds, so the CV score is heavily optimistic — with this many features, some correlate with the target by chance. Feature selection must happen inside each training fold (put SelectKBest in the Pipeline and cross-validate the whole pipeline). Expect a much lower honest score."
  - q: "Two features have correlation 0.98. What happens if you keep both in a linear model, and what can you do?"
    solution: "Multicollinearity: coefficients become unstable and hard to interpret (their split between the two is arbitrary), though predictions may be fine. Options: drop one, combine them (average or PCA), or use ridge regularisation which stabilises coefficients. For tree models it mainly splits importance between them."
  - q: "Why is permutation importance computed on a validation set preferable to impurity-based importance from a random forest?"
    solution: "Impurity (MDI) importance is computed on training data and is biased toward high-cardinality and continuous features, even random ones. Permutation importance measures the drop in a validation metric when a feature is shuffled, reflecting actual contribution to generalisation, and works for any model. Caveat: correlated features share importance, so shuffling one may barely hurt."
interview:
  - q: "Compare filter, wrapper and embedded feature selection."
    a: "Filter methods score features independently of a model (variance threshold, correlation, chi-squared, ANOVA F, mutual information) — fast and scalable but ignore interactions and redundancy. Wrapper methods search feature subsets by training a model (recursive feature elimination, forward/backward sequential selection) — capture interactions but are expensive and can overfit the validation data. Embedded methods select during training (L1/lasso shrinking coefficients to zero, tree-based importances, gradient boosting with feature sampling) — a good balance. In all cases, selection must be inside the cross-validation loop."
  - q: "Why select features at all if regularised models and trees handle many features?"
    a: "To improve generalisation when samples are few relative to features, reduce noise and overfitting, cut training and inference cost and latency, simplify data pipelines (each feature is a dependency that can break or drift), improve interpretability, remove leaky or unstable features, and meet privacy/regulatory requirements (not using sensitive attributes)."
quiz:
  - kind: mcq
    prompt: "L1 (lasso) regularisation performs feature selection because it:"
    options: ["Squares coefficients", "Drives some coefficients exactly to zero", "Removes rows", "Normalises features"]
    answer: 1
    explanation: "The L1 penalty's corners produce sparse solutions."
  - kind: mcq
    prompt: "Mutual information can detect relationships that correlation misses because it:"
    options: ["Is faster", "Captures non-linear dependence", "Only works for linear data", "Uses labels from the test set"]
    answer: 1
    explanation: "e.g. y = x² has zero correlation but high MI."
  - kind: mcq
    prompt: "Recursive Feature Elimination (RFE):"
    options: ["Adds random features", "Repeatedly fits a model and removes the least important features", "Uses only variance", "Clusters features"]
    answer: 1
    explanation: "A wrapper method; RFECV picks the number of features by CV."
  - kind: mcq
    prompt: "A feature with near-perfect predictive power that's only known after the outcome is:"
    options: ["The best feature", "A leaky feature to remove", "A redundant feature", "A low-variance feature"]
    answer: 1
    explanation: "e.g. 'refund_issued' when predicting complaints."
---

## [overview] What is feature selection?

**Feature selection** chooses a subset of features to use in a model, removing those that are:

- **irrelevant** (no relationship to the target),
- **redundant** (duplicating information in other features),
- **noisy or unstable** (unreliable, drifting),
- **leaky** (unavailable at prediction time or derived from the target),
- **costly or sensitive** (expensive to compute, privacy-restricted).

Three families:

| Family | How | Examples |
|---|---|---|
| Filter | score each feature with a statistic | variance threshold, correlation, chi², ANOVA F, mutual information |
| Wrapper | search subsets using model performance | RFE/RFECV, sequential forward/backward selection |
| Embedded | selection happens during training | L1/lasso, elastic net, tree importances, boosting |

Plus **permutation importance** and SHAP for model-agnostic assessment.

## [why] Why this matters for AI engineers

- **Better generalisation** when features outnumber samples (genomics, text, sensor data) — the curse of dimensionality.
- **Simpler, cheaper systems**: every feature is a pipeline dependency that can break, drift or add latency.
- **Interpretability** for stakeholders and regulators.
- **Finding leakage**: suspiciously important features are often leaks.
- **Faster experiments** with smaller feature sets.

## [intuition] The intuition

Packing for a trip: bringing everything "just in case" makes the suitcase heavy and you can't find what you need. Some items are useless (irrelevant), some duplicate each other (two identical jackets — redundant), and some would get you in trouble at customs (leaky or prohibited). Feature selection packs only what earns its place.

## [technical] How it works

### Filter methods

- **Variance threshold**: drop constant or near-constant features.
- **Correlation with the target** (Pearson/Spearman) for numeric features; **ANOVA F** for numeric features vs categorical target; **chi²** for non-negative counts.
- **Mutual information**: captures non-linear dependence; `mutual_info_classif/regression`.
- **Redundancy**: drop one of each highly correlated pair (|r| > 0.9) or check variance inflation factors (VIF) for linear models.

Fast, but evaluate features one at a time — they miss features useful only in combination.

### Wrapper methods

- **RFE**: fit a model, drop the least important feature(s), repeat. `RFECV` chooses the count by cross-validation.
- **Sequential feature selection**: greedily add (forward) or remove (backward) the feature that most improves CV score.

Expensive: many model fits; risk of overfitting the selection to the validation folds — use nested CV for honest estimates.

### Embedded methods

- **L1 / lasso**: penalty $\lambda\sum|w_j|$ drives coefficients to exactly zero; `SelectFromModel(LogisticRegression(penalty="l1"))`. Scale features first.
- **Tree-based importance**: impurity decrease (biased toward high-cardinality features) or gain in boosting.

### Permutation importance

Shuffle one feature in the **validation** set and measure the metric drop. Model-agnostic, reflects generalisation. Correlated features share credit — shuffle groups of correlated features together or cluster features first.

### The golden rule: select inside the CV loop

Any selection that looks at labels is part of training. Put it in a `Pipeline` so each fold selects using only its training portion:

```pysnippet
pipe = make_pipeline(StandardScaler(), SelectKBest(mutual_info_classif, k=20), LogisticRegression())
cross_val_score(pipe, X, y, cv=5)
```

## [simple] A simple program to start with

Keep the columns that help and drop the ones that do not.

```python
import pandas as pd

data = pd.DataFrame({
    "hours_studied": [1, 2, 3, 4, 5],
    "shoe_size":     [8, 6, 9, 6, 8],
    "marks":         [40, 50, 60, 72, 80],
})
print(data.corr()["marks"].round(2))
```

```output
hours_studied    1.00
shoe_size       -0.03
marks            1.00
Name: marks, dtype: float64
```

**What it does:** A number close to 1 means the column is strongly linked to the marks. `hours_studied` is useful. `shoe_size` is close to 0, so we can drop it.

## [example] Worked example: selection bias with many features

500 samples, 2,000 purely random features, random binary labels — there is **nothing** to learn; honest accuracy is 50%.

- **Wrong**: select the 20 features most correlated with the label on all 500 samples, then 5-fold CV → roughly 65–70% accuracy. Pure illusion: the selection saw the validation labels.
- **Right**: the same selection inside a pipeline → about 50% (chance).

This exact mistake has produced published "biomarker" results that failed to replicate.

## [python_full] Full program (longer)

```python
import warnings
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV, SelectFromModel, SelectKBest, VarianceThreshold, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)   # newer sklearn renames penalty="l1" to l1_ratio=1
warnings.filterwarnings("ignore", category=UserWarning)
rng = np.random.default_rng(0)

# 1) Selection bias: random data, random labels
X_noise = rng.normal(size=(500, 2000))
y_noise = rng.integers(0, 2, 500)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
top = SelectKBest(f_classif, k=20).fit(X_noise, y_noise).get_support()
wrong = cross_val_score(LogisticRegression(max_iter=1000), X_noise[:, top], y_noise, cv=cv).mean()
right = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=1000)), X_noise, y_noise, cv=cv).mean()
print(f"pure noise -> selection outside CV: {wrong:.3f} (illusion) | inside pipeline: {right:.3f}")

# 2) A realistic dataset: 8 informative, 4 redundant, 28 noise features, plus a constant one
X, y = make_classification(n_samples=1500, n_features=40, n_informative=8, n_redundant=4, n_repeated=0, shuffle=False, random_state=1)
X = np.column_stack([X, np.full(len(X), 3.0)])
names = [f"inf{i}" for i in range(8)] + [f"red{i}" for i in range(4)] + [f"noise{i}" for i in range(28)] + ["constant"]
print("\nvariance threshold drops:", [names[i] for i in np.where(~VarianceThreshold(1e-8).fit(X).get_support())[0]])

mi = mutual_info_classif(X, y, random_state=0)
print("top-10 by mutual information:", [names[i] for i in np.argsort(mi)[::-1][:10]])

l1 = make_pipeline(StandardScaler(), SelectFromModel(LogisticRegression(penalty="l1", C=0.05, solver="liblinear"))).fit(X, y)
kept = [names[i] for i in np.where(l1[-1].get_support())[0]]
print(f"L1 keeps {len(kept)} features; noise kept: {sum(k.startswith('noise') for k in kept)}")

rfecv = RFECV(LogisticRegression(max_iter=2000), step=2, cv=cv, scoring="roc_auc").fit(StandardScaler().fit_transform(X), y)
print("RFECV chose", rfecv.n_features_, "features")

# 3) Compare CV scores: all features vs selection inside the pipeline
for name, model in [("all features", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                    ("SelectKBest(MI, 12)", make_pipeline(StandardScaler(), SelectKBest(mutual_info_classif, k=12), LogisticRegression(max_iter=2000)))]:
    print(f"{name:20s} CV ROC-AUC {cross_val_score(model, X, y, cv=cv, scoring='roc_auc').mean():.3f}")

# 4) Impurity importance vs permutation importance (on held-out data)
m = 2000
strong = rng.normal(size=m)
weak = rng.normal(size=m)
y4 = (strong + 0.3 * weak + rng.normal(0, 1, m) > 0).astype(int)
X4 = np.column_stack([strong, weak, rng.integers(0, 2, m), rng.integers(0, 100_000, m)])   # last two are pure noise
cols = ["strong", "weak", "random_binary", "random_id"]
X_tr, X_va, y_tr, y_va = train_test_split(X4, y4, test_size=0.3, random_state=0)
rf = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
perm = permutation_importance(rf, X_va, y_va, n_repeats=10, random_state=0, scoring="roc_auc")
print("\nfeature         impurity  permutation(validation)")
for c, mdi, pi in zip(cols, rf.feature_importances_, perm.importances_mean):
    print(f"{c:14s}  {mdi:8.3f}  {pi:10.4f}")
print("impurity importance rewards the random high-cardinality ID; permutation importance shows it adds nothing")
```

## [mistakes] Common mistakes

- **Selecting features on the full dataset** before cross-validation.
- **Trusting impurity importances**, which favour high-cardinality and continuous features (even random IDs).
- **Dropping features that are weak alone but strong in combination** (filter methods).
- **Removing one of two correlated features based on a single noisy run** — check stability across folds/bootstraps.
- **Ignoring leakage signals**: a single feature that's "too good" deserves investigation, not celebration.
- **Selecting for metric gains within noise**, adding complexity for nothing.

## [summary] Key takeaways

- Remove irrelevant, redundant, noisy, leaky and costly features.
- Filter (fast, univariate), wrapper (model-based search, expensive), embedded (L1, trees) methods each have trade-offs.
- Prefer permutation importance on validation data over impurity importance.
- Any label-aware selection belongs inside the cross-validation pipeline.
