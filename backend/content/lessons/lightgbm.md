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

## [simple] A simple program to start with

LightGBM is fast because it puts numbers into a few groups (bins) before it looks for a good split.

```python
ages = [18, 19, 22, 25, 31, 34, 42, 45, 58, 61]

groups = [age // 10 * 10 for age in ages]
print("Ages:", ages)
print("Groups:", groups)
print("Places to check:", len(set(ages)), "->", len(set(groups)))
```

```output
Ages: [18, 19, 22, 25, 31, 34, 42, 45, 58, 61]
Groups: [10, 10, 20, 20, 30, 30, 40, 40, 50, 60]
Places to check: 10 -> 6
```

**What it does:** `age // 10 * 10` turns 22 into 20 and 45 into 40. The model has to check only 6 places instead of 10. With millions of rows, this saves a lot of time.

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

## [python_full] How it works inside

Below is LightGBM's ideas (histograms, sampling and leaf-wise trees), built so you can run them in the browser.

```python
import time
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Histogram binning: quantile bins capture split points with few thresholds
rng = np.random.default_rng(0)
x = rng.lognormal(0, 1, 1_000_000)
edges = np.quantile(x, np.linspace(0, 1, 256)[1:-1])
binned = np.searchsorted(edges, x)
print(f"distinct values {len(np.unique(x)):,} -> {len(np.unique(binned))} bins")

# Exact vs histogram split search for one feature: find the best threshold for a step target
y = (x > 2.7).astype(float) + rng.normal(0, 0.3, len(x))
def best_split_hist(bins, target, n_bins=255):
    s = np.bincount(bins, weights=target, minlength=n_bins)
    c = np.bincount(bins, minlength=n_bins)
    cs, cc = np.cumsum(s)[:-1], np.cumsum(c)[:-1]
    tot_s, tot_c = s.sum(), c.sum()
    gain = cs ** 2 / np.maximum(cc, 1) + (tot_s - cs) ** 2 / np.maximum(tot_c - cc, 1)
    return int(np.argmax(gain))
t0 = time.perf_counter()
b = best_split_hist(binned, y)
t_hist = time.perf_counter() - t0
print(f"histogram split: threshold ≈ {edges[b]:.3f} (true 2.7) found in {t_hist * 1000:.0f} ms over 255 bins")

# GOSS: keep top-a large-gradient rows, sample b of the rest, reweight -> nearly unbiased gradient sums
grad = rng.standard_t(3, 100_000) + 0.05
a, b_frac, n = 0.2, 0.1, len(grad)
order = np.argsort(-np.abs(grad))
top, small = order[: int(a * n)], order[int(a * n):]
goss, uniform = [], []
for _ in range(300):
    rest = rng.choice(small, int(b_frac * n), replace=False)
    goss.append(grad[top].sum() + grad[rest].sum() * (1 - a) / b_frac)          # keep big gradients, reweight the rest
    uni = rng.choice(n, int((a + b_frac) * n), replace=False)
    uniform.append(grad[uni].sum() / (a + b_frac))                              # same budget, plain random sampling
print(f"\nGOSS uses {int((a + b_frac) * n):,} of {n:,} rows per iteration; true gradient sum {grad.sum():.0f}")
print(f"  GOSS estimate:            mean {np.mean(goss):.0f}, std {np.std(goss):.0f}")
print(f"  uniform 30% sample:       mean {np.mean(uniform):.0f}, std {np.std(uniform):.0f}  <- same cost, noisier")

# Exclusive feature bundling: one-hot columns are mutually exclusive -> one bundled column
onehot = np.eye(50)[rng.integers(0, 50, 10)]
bundled = onehot.argmax(axis=1)
print(f"EFB: {onehot.shape[1]} sparse one-hot columns -> 1 bundled column, e.g. {bundled[:8]}")

# Leaf-wise growth with max_leaf_nodes (sklearn's HistGradientBoosting grows best-first like LightGBM)
X, yc = make_classification(n_samples=30_000, n_features=40, n_informative=12, flip_y=0.05, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, yc, test_size=0.3, random_state=0)
t0 = time.perf_counter()
hist = HistGradientBoostingClassifier(max_leaf_nodes=31, learning_rate=0.1, max_iter=300, early_stopping=True, random_state=0).fit(X_tr, y_tr)
t_h = time.perf_counter() - t0
t0 = time.perf_counter()
exact = GradientBoostingClassifier(max_depth=4, learning_rate=0.1, n_estimators=100, random_state=0).fit(X_tr[:5000], y_tr[:5000])
t_e = time.perf_counter() - t0
print(f"\nhistogram boosting on 21k rows: {t_h:.1f}s, {hist.n_iter_} rounds, test AUC {roc_auc_score(y_te, hist.predict_proba(X_te)[:, 1]):.3f}")
print(f"exact GradientBoosting on only 5k rows: {t_e:.1f}s, test AUC {roc_auc_score(y_te, exact.predict_proba(X_te)[:, 1]):.3f}")

# num_leaves: the main complexity knob
for leaves in [4, 15, 63, 255]:
    m = HistGradientBoostingClassifier(max_leaf_nodes=leaves, min_samples_leaf=20, max_iter=150, random_state=0).fit(X_tr, y_tr)
    print(f"num_leaves={leaves:3d}: train AUC {roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1]):.3f}  test AUC {roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]):.3f}")
```

## [mistakes] Common mistakes

- **Copying XGBoost depth settings**: with leaf-wise growth, tune `num_leaves` (and `min_data_in_leaf`), not just `max_depth`.
- **Large num_leaves on small data** → overfitting.
- **Treating integer IDs as numeric** when they're categorical (or vice versa).
- **High-cardinality categoricals without regularisation** (cat_smooth, min_data_per_group).
- **No early stopping**; tuning on the test set.
- **Train/serve category mismatch**: unseen or re-coded categories at inference.

## [summary] Key takeaways

- LightGBM is a fast, memory-efficient GBDT: histograms, leaf-wise growth, GOSS and feature bundling.
- Leaf-wise growth lowers loss quickly but needs `num_leaves`, `min_data_in_leaf` and `max_depth` limits.
- Native categorical splits avoid huge one-hot encodings but need regularisation.
- Pick LightGBM for large datasets and fast iteration; accuracy is similar to XGBoost and CatBoost after tuning.
