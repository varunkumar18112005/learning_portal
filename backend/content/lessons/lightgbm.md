---
slug: lightgbm
summary: LightGBM is a fast gradient-boosting library built for large datasets — histogram-based splits, leaf-wise tree growth, gradient-based one-side sampling (GOSS), exclusive feature bundling and native categorical handling. Learn how each speeds training, how leaf-wise growth changes tuning (num_leaves, min_data_in_leaf), and when to pick LightGBM.
difficulty: intermediate
minutes: 40
prerequisites: [gradient-boosting, xgboost]
visualizations: [decision-tree]
next: catboost
tags: [lightgbm, histogram, leaf wise growth, num_leaves, goss, exclusive feature bundling, categorical features, gradient boosting]
practice:
  - q: "Why must num_leaves be tuned together with max_depth in LightGBM?"
    solution: "LightGBM grows trees leaf-wise (best-first): it always splits the leaf with the largest gain, so trees can become very deep and unbalanced. Complexity is controlled mainly by num_leaves; a rule of thumb is num_leaves < 2^max_depth (e.g. max_depth 7 → num_leaves ≤ 127, often 31–63). Large num_leaves with small min_data_in_leaf overfits small datasets."
  - q: "What does GOSS do and why does it preserve accuracy?"
    solution: "Gradient-based One-Side Sampling keeps all examples with large gradients (top a%, poorly fitted, informative) and randomly samples b% of the small-gradient examples, up-weighting the sampled ones by (1−a)/b so gradient statistics remain approximately unbiased. Training is faster because fewer rows are scanned, while the informative examples are kept."
  - q: "A dataset has 10 million rows and a categorical feature with 5,000 categories. Why might LightGBM be a good choice?"
    solution: "Histogram-based, leaf-wise boosting with multi-threading is fast and memory-efficient on millions of rows. Native categorical splitting (categorical_feature) finds splits that group categories by their gradient statistics, avoiding a 5,000-column one-hot expansion — though high-cardinality categories need regularisation (min_data_per_group, cat_smooth, max_cat_threshold) to avoid overfitting."
interview:
  - q: "Compare level-wise and leaf-wise tree growth."
    a: "Level-wise (depth-wise) growth, the default in classic GBMs and XGBoost, splits all leaves at the current depth, producing balanced trees; it's more conservative. Leaf-wise (best-first) growth, LightGBM's default, repeatedly splits the single leaf with the highest gain; for the same number of leaves it reduces loss more, often giving better accuracy and faster convergence, but it can create deep, overfitted branches on small data, so it's regularised with num_leaves, max_depth, min_data_in_leaf and min_gain_to_split."
  - q: "How do XGBoost, LightGBM and CatBoost differ?"
    a: "All are gradient-boosted decision trees with similar accuracy after tuning. XGBoost: regularised objective, level-wise growth by default, mature ecosystem, strong GPU support. LightGBM: leaf-wise growth, histogram + GOSS + feature bundling, usually the fastest on large data and memory-efficient, native categorical splits. CatBoost: ordered target statistics for categorical features and ordered boosting to reduce target leakage, symmetric (oblivious) trees for fast, robust inference, good results with default parameters, especially with many categoricals."
quiz:
  - kind: mcq
    prompt: "LightGBM's default tree growth strategy is:"
    options: ["Level-wise", "Leaf-wise (best-first)", "Random", "Symmetric"]
    answer: 1
    explanation: "Splits the leaf with the maximum gain."
  - kind: mcq
    prompt: "The main parameter controlling LightGBM tree complexity is:"
    options: ["n_jobs", "num_leaves", "verbosity", "seed"]
    answer: 1
    explanation: "Together with min_data_in_leaf and max_depth."
  - kind: mcq
    prompt: "Exclusive Feature Bundling speeds training by:"
    options: ["Dropping features", "Merging mutually exclusive sparse features into single features", "Using GPUs", "Sampling rows"]
    answer: 1
    explanation: "e.g. one-hot columns that are never non-zero together."
  - kind: numeric
    prompt: "With max_depth = 6, what is the maximum number of leaves of a full binary tree?"
    answer: 64
    tolerance: 0
    explanation: "2^6; keep num_leaves below this."
---

## [overview] What is LightGBM?

**LightGBM** (Microsoft) is a gradient-boosting framework designed for speed and scale. Its key techniques:

| Technique | What it does | Benefit |
|---|---|---|
| **Histogram-based splits** | bins features into ≤ 255 buckets (`max_bin`) | fast split search, low memory |
| **Leaf-wise growth** | split the leaf with the highest gain | lower loss per leaf, faster convergence |
| **GOSS** | keep large-gradient rows, sample small-gradient rows | fewer rows per iteration |
| **Exclusive Feature Bundling (EFB)** | merge sparse features that are rarely non-zero together | fewer effective features |
| **Native categorical splits** | partition categories by gradient statistics | no huge one-hot expansions |
| **Histogram subtraction** | sibling histogram = parent − child | halves histogram work |

It supports regression, classification, ranking (LambdaRank), quantile and custom objectives; distributed and GPU training.

## [why] Why this matters for AI engineers

- Often the **fastest option for large tabular data** (millions of rows, hundreds of features) — important for frequent retraining and large hyperparameter searches.
- Widely used in industry for ads, recommendations, fraud and ranking.
- Leaf-wise growth changes how you regularise — a common source of overfitting when parameters are copied from XGBoost.
- scikit-learn's `HistGradientBoosting*` is inspired by LightGBM, so the concepts transfer.

## [intuition] The intuition

Level-wise growth is like renovating a house floor by floor, even rooms that don't need work. Leaf-wise growth renovates whichever room gives the biggest improvement next — more efficient, but you might end up spending everything on one wing (a deep, overfitted branch) unless you set a budget (num_leaves) and minimum room sizes (min_data_in_leaf).

## [technical] How it works

### Histogram split finding

Each feature is discretised into bins once. For a node, accumulate gradient/Hessian sums per bin ($O(n)$), then scan bins ($O(\text{bins})$) to find the best threshold. Histogram subtraction computes one child's histogram from the parent and its sibling.

### Leaf-wise growth

At each step, choose the leaf (across the whole tree) with maximum split gain. Controls:

| Parameter | Effect | Typical |
|---|---|---|
| `num_leaves` | max leaves per tree — main complexity knob | 15–255 (default 31) |
| `max_depth` | limit depth (−1 = none) | 5–12 or −1 |
| `min_data_in_leaf` (`min_child_samples`) | min rows per leaf | 20–500 for large data |
| `min_sum_hessian_in_leaf` | like min_child_weight | 1e-3+ |
| `min_gain_to_split` | like gamma | 0–1 |

### Sampling and regularisation

`bagging_fraction` + `bagging_freq` (row subsampling), `feature_fraction` (column sampling), `lambda_l1`, `lambda_l2`, `learning_rate`, `n_estimators` with early stopping. `boosting="goss"` (or `data_sample_strategy="goss"` in v4) enables GOSS; `"dart"` uses dropout-style boosting.

### Categorical features

Pass integer-coded or pandas `category` columns with `categorical_feature`. LightGBM sorts categories by their gradient statistics and finds the best partition — more powerful than one-hot for high cardinality, but needs `min_data_per_group`, `cat_smooth`, `cat_l2` to prevent overfitting.

### Typical usage

```pysnippet
import lightgbm as lgb
model = lgb.LGBMClassifier(
    n_estimators=5000, learning_rate=0.05, num_leaves=63, min_child_samples=50,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], eval_metric="auc",
          categorical_feature=["country", "device"],
          callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
print(model.best_iteration_)
```

## [example] Worked example: histogram binning cost

A feature with 10 million distinct values:

- **Exact split search**: sort values and evaluate up to 10M thresholds per node.
- **Histogram (255 bins)**: one pass to fill 255 bins with gradient sums, then evaluate 254 thresholds.

With 200 features and a tree of 63 leaves, histogram subtraction means only the smaller child of each split is built from data; the larger is parent − smaller. Typical speed-ups are 10–20× with negligible accuracy loss, because thresholds between neighbouring quantiles rarely matter.

## [python] In code

### Use LightGBM

Install it first with `pip install lightgbm scikit-learn`.

```python
import lightgbm as lgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=0)

model = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.05, num_leaves=15, verbose=-1)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
          callbacks=[lgb.early_stopping(30, verbose=False)])

print("accuracy:", model.score(X_val, y_val))
print("best number of trees:", model.best_iteration_)
```

`num_leaves` is the most important setting: more leaves means a more complex model.

### How it works inside

Below is LightGBM's ideas (histograms, sampling and leaf-wise trees), built so you can run them in the browser.
