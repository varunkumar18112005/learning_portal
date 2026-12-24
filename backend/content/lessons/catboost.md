---
slug: catboost
summary: CatBoost is a gradient-boosting library built for categorical data. It uses ordered target statistics to encode categories without target leakage, ordered boosting to reduce prediction shift, and symmetric (oblivious) trees for robust, fast inference. Learn how these work, feature combinations, key parameters, and when CatBoost is the best choice.
difficulty: intermediate
minutes: 40
prerequisites: [gradient-boosting, encoding]
visualizations: [decision-tree]
next: kmeans
tags: [catboost, categorical features, ordered target statistics, ordered boosting, oblivious trees, symmetric trees, target encoding]
practice:
  - q: "Rows in a random permutation have category 'A' with targets 1, 0, 1, 1 (in that order). With prior p = 0.5 and prior weight a = 1, compute CatBoost's ordered target statistic for each row."
    solution: "TS = (sum of previous targets for 'A' + a·p) / (count of previous 'A' rows + a). Row 1: (0 + 0.5)/(0 + 1) = 0.5. Row 2: (1 + 0.5)/(1 + 1) = 0.75. Row 3: (1 + 0.5)/(2 + 1) = 0.5. Row 4: (2 + 0.5)/(3 + 1) = 0.625. Each row's encoding uses only earlier rows, never its own target."
  - q: "Why does naive target encoding (mean target per category on all training data) cause problems for boosting?"
    solution: "Each row's encoding includes its own label, so rare categories' encodings nearly equal their labels — target leakage. The model trusts the feature too much in training (overfits), and at inference the encoding behaves differently (prediction shift). CatBoost avoids this with ordered statistics computed from preceding rows in random permutations (similar in spirit to out-of-fold encoding)."
  - q: "What is an oblivious (symmetric) tree and what are its pros and cons?"
    solution: "Every node at the same depth uses the same split (feature and threshold), so a depth-d tree is a lookup table of 2^d leaves indexed by d binary tests. Pros: very fast, vectorisable inference, strong regularisation and less overfitting, good default performance. Cons: less flexible per tree than asymmetric trees, so it may need more trees or depth to capture some interactions."
interview:
  - q: "How does CatBoost handle categorical features?"
    a: "You pass categorical columns directly (cat_features). For low-cardinality features it can one-hot encode (one_hot_max_size). Otherwise it computes ordered target statistics: for a random permutation of rows, each row's category is encoded with the smoothed mean target of earlier rows with the same category, (sum + a·prior)/(count + a), so a row's own label never leaks into its encoding. Several permutations are used to reduce variance. It also builds combinations of categorical features greedily (e.g. country × device) as new features. At inference, statistics from all training data are used."
  - q: "When would you choose CatBoost over XGBoost or LightGBM?"
    a: "When data has many categorical features, especially high-cardinality ones (merchant, product, city), because native ordered encoding is accurate and leak-free without manual preprocessing; when you want strong results with default parameters and less tuning; and when fast, stable CPU inference matters (symmetric trees). Training can be slower than LightGBM on large purely numeric data, and the model behaviour differs (symmetric trees), so benchmark on your data."
quiz:
  - kind: mcq
    prompt: "CatBoost's ordered target statistics prevent:"
    options: ["Missing values", "Target leakage when encoding categorical features", "Class imbalance", "Slow inference"]
    answer: 1
    explanation: "Each row is encoded using only preceding rows."
  - kind: mcq
    prompt: "In an oblivious tree:"
    options: ["Each node chooses its own split", "All nodes at the same depth share the same split", "There's only one leaf", "Splits are random"]
    answer: 1
    explanation: "Symmetric structure → fast lookup inference."
  - kind: numeric
    prompt: "Ordered TS for a row whose category has previous targets 1, 1 (two rows), with prior 0.2 and a = 1? (2 decimals)"
    answer: 0.73
    tolerance: 0.01
    explanation: "(2 + 0.2)/(2 + 1) = 0.733."
  - kind: mcq
    prompt: "In CatBoost, categorical columns are specified with:"
    options: ["scale_pos_weight", "cat_features", "num_leaves", "max_bin only"]
    answer: 1
    explanation: "Pass column names or indices; no manual encoding needed."
---

## [overview] What is CatBoost?

**CatBoost** (Yandex) is a gradient-boosting library with three distinctive ideas:

1. **Ordered target statistics** — leak-free encoding of categorical features.
2. **Ordered boosting** — computing residuals for each example with models that didn't see it, reducing prediction shift.
3. **Symmetric (oblivious) trees** — the same split at every node of a level.

Also: automatic **categorical feature combinations**, text and embedding features, GPU training, good defaults, built-in overfitting detector (early stopping), SHAP values, and model export.

## [why] Why this matters for AI engineers

- Real business data is full of **categorical features** — merchant, product, city, device, campaign — often with thousands of values. CatBoost handles them natively and safely.
- It demonstrates a crucial principle: **encoding with the target leaks unless done out-of-sample** — relevant to all target encoding.
- **Strong defaults** reduce tuning time; symmetric trees give **fast, predictable inference**.

## [intuition] The intuition

To guess whether a new restaurant customer will tip, you look at how previous customers from the same city tipped. Fine — but when scoring *historical* customers for training, you must only use customers who came *before* them; otherwise each customer's own tip leaks into their "city tipping rate". CatBoost processes rows in a random order and encodes each row using only the rows before it, like reviewing history without peeking ahead.

## [technical] How it works

### Ordered target statistics

For a random permutation σ of training rows, the encoding of row $i$ with category $c$:

$$\text{TS}_i = \frac{\sum_{j: \sigma(j) < \sigma(i),\, x_j = c} y_j + a \cdot p}{\#\{j: \sigma(j) < \sigma(i),\, x_j = c\} + a}$$

- $p$: prior (e.g. global mean target), $a$: prior weight (smoothing).
- Early rows in the permutation have noisy encodings; using several permutations averages this out.
- At inference, statistics use all training data.

For multi-class and regression, CatBoost computes analogous statistics (per class / quantised targets) and counter features (frequency).

### Feature combinations

When building trees, CatBoost greedily combines categorical features already used in the tree (e.g. `country × device`) into new categorical features with their own target statistics — capturing interactions automatically.

### Ordered boosting

Classic boosting computes residuals with a model trained on the same examples, causing a subtle bias (prediction shift). Ordered boosting maintains models trained on prefixes of a permutation so each example's gradient comes from a model that didn't see it. (`boosting_type="Ordered"`; "Plain" is faster on large data.)

### Symmetric trees

A depth-$d$ oblivious tree applies the same $d$ tests to every example → leaf index is a $d$-bit number. Inference is a few comparisons and a table lookup — very fast and SIMD-friendly. The structure also regularises.

### Key parameters

| Parameter | Meaning | Typical |
|---|---|---|
| `iterations` + `early_stopping_rounds` | rounds | 1000–10000 with ES |
| `learning_rate` | step size (auto-chosen if unset) | 0.03–0.1 |
| `depth` | symmetric tree depth | 4–10 (default 6) |
| `l2_leaf_reg` | L2 on leaf values | 1–10 (default 3) |
| `cat_features` | categorical columns | list |
| `one_hot_max_size` | one-hot if cardinality ≤ this | 2–10 |
| `auto_class_weights` | imbalance | `Balanced` |
| `bootstrap_type`, `subsample` | sampling (Bayesian, Bernoulli, MVS) | default |

### Typical usage

```pysnippet
from catboost import CatBoostClassifier, Pool
train = Pool(X_train, y_train, cat_features=["merchant", "country", "device"])
valid = Pool(X_val, y_val, cat_features=["merchant", "country", "device"])
model = CatBoostClassifier(iterations=5000, learning_rate=0.05, depth=6, l2_leaf_reg=3,
                           eval_metric="AUC", early_stopping_rounds=200, verbose=0)
model.fit(train, eval_set=valid, use_best_model=True)
print(model.get_best_iteration(), model.get_feature_importance(prettified=True).head())
```

## [simple] A simple program to start with

CatBoost turns words into numbers. A simple way is to use the average result of each word.

```python
orders = [("Delhi", 1), ("Delhi", 0), ("Pune", 1), ("Pune", 1)]     # 1 = returned

for city in ["Delhi", "Pune"]:
    results = [returned for name, returned in orders if name == city]
    print(city, "->", sum(results) / len(results))
```

```output
Delhi -> 0.5
Pune -> 1.0
```

**What it does:** In Delhi, 1 of 2 orders came back, so Delhi becomes 0.5. In Pune, both came back, so Pune becomes 1.0. CatBoost does this in a more careful way, so that the answer does not leak.

## [example] Worked example: ordered statistics vs naive encoding

Category "rare_merchant" appears 3 times with targets 1, 1, 0; prior p = 0.1, a = 1.

- **Naive mean encoding** (all rows): every row gets 2/3 = 0.67 — including each row's own label. The single-row category "solo" with target 1 would get 1.0 — a perfect leak.
- **Ordered TS** (permutation order 1, 1, 0): row 1: (0 + 0.1)/(0 + 1) = 0.10; row 2: (1 + 0.1)/(1 + 1) = 0.55; row 3: (2 + 0.1)/(2 + 1) = 0.70. "solo" gets (0 + 0.1)/1 = 0.10 — the prior, since nothing earlier is known.

The ordered encodings carry no information about each row's own label, so the model learns how much to trust the statistic honestly.

## [python] In code

### Use CatBoost

Install it first with `pip install catboost`.

```python
import pandas as pd
from catboost import CatBoostClassifier

orders = pd.DataFrame({
    "city": ["Delhi", "Mumbai", "Delhi", "Chennai", "Mumbai", "Chennai"] * 20,
    "payment": ["card", "cash", "cash", "card", "card", "cash"] * 20,
    "amount": [250, 90, 120, 400, 310, 60] * 20,
    "returned": [0, 1, 1, 0, 0, 1] * 20,
})

X = orders[["city", "payment", "amount"]]
y = orders["returned"]

model = CatBoostClassifier(iterations=100, depth=4, verbose=0)
model.fit(X, y, cat_features=["city", "payment"])

new_order = pd.DataFrame({"city": ["Delhi"], "payment": ["cash"], "amount": [100]})
print("will it be returned?", model.predict(new_order))
```

You pass text columns such as `city` as they are. CatBoost encodes them for you.

## [python_full] How it works inside

Below is how CatBoost turns categories into numbers without leaking the answer, in a version you can run in the browser.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

def ordered_ts(categories, y, prior, a=1.0, seed=0):
    """CatBoost-style ordered target statistic: each row uses only rows earlier in a random permutation."""
    order = np.random.default_rng(seed).permutation(len(y))
    sums, counts, out = {}, {}, np.empty(len(y))
    for i in order:
        c = categories[i]
        out[i] = (sums.get(c, 0.0) + a * prior) / (counts.get(c, 0) + a)
        sums[c] = sums.get(c, 0.0) + y[i]
        counts[c] = counts.get(c, 0) + 1
    return out

# Practice question: rows in permutation order with targets 1, 0, 1, 1
cats, ys, sums, cnt, res = ["A"] * 4, [1, 0, 1, 1], 0.0, 0, []
for t in ys:
    res.append((sums + 0.5) / (cnt + 1))
    sums += t
    cnt += 1
print("ordered TS for A with targets 1,0,1,1:", np.round(res, 3).tolist())

# Simulated payments data: a high-cardinality merchant feature with real but noisy signal
rng = np.random.default_rng(0)
n, n_merchants = 30_000, 6000
merchant_rate = rng.beta(0.5, 8, n_merchants)
merchant = rng.zipf(1.3, n) % n_merchants
amount = rng.lognormal(3, 1, n)
p = np.clip(merchant_rate[merchant] + 0.02 * (amount > 100), 0, 1)
y = (rng.random(n) < p).astype(int)
df = pd.DataFrame({"merchant": merchant, "amount": amount})
tr_idx, te_idx = train_test_split(np.arange(n), test_size=0.3, random_state=0)
tr, te = df.iloc[tr_idx].copy(), df.iloc[te_idx].copy()
y_tr, y_te = y[tr_idx], y[te_idx]
prior = y_tr.mean()

# 1) naive target encoding: each training row's own label leaks into its feature
stats = pd.DataFrame({"m": tr.merchant.values, "y": y_tr}).groupby("m").y.agg(["sum", "count"])
naive_map = (stats["sum"] + prior) / (stats["count"] + 1)
tr["te_naive"] = tr.merchant.map(naive_map).values
te["te"] = te.merchant.map(naive_map).fillna(prior).values
# 2) ordered target statistics (CatBoost), averaged over 4 permutations
tr["te_ordered"] = np.mean([ordered_ts(tr.merchant.values, y_tr, prior, seed=s) for s in range(4)], axis=0)

print(f"\n{'encoding':18s} train AUC  test AUC")
for col in ["te_naive", "te_ordered"]:
    m = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(tr[[col, "amount"]].values, y_tr)
    tr_auc = roc_auc_score(y_tr, m.predict_proba(tr[[col, "amount"]].values)[:, 1])
    te_auc = roc_auc_score(y_te, m.predict_proba(te[["te", "amount"]].values)[:, 1])
    print(f"{col:18s} {tr_auc:9.3f} {te_auc:9.3f}")
print("naive encoding looks great in training but generalises worse: its training feature contains the label")

# Symmetric (oblivious) tree inference: d tests -> d-bit leaf index -> table lookup
features = np.array([[120.0, 1, 0.3], [15.0, 0, 0.9], [300.0, 1, 0.05]])
tests = [(0, 100.0), (1, 0.5), (2, 0.2)]                    # (feature, threshold) shared by every node at each depth
leaf_values = np.linspace(-0.4, 0.4, 2 ** len(tests))
idx = sum(((features[:, f] > thr).astype(int) << d) for d, (f, thr) in enumerate(tests))
print("\noblivious tree leaf indices:", idx.tolist(), "-> values", leaf_values[idx].round(3).tolist())
```

## [mistakes] Common mistakes

- **One-hot or label-encoding high-cardinality categoricals before passing them to CatBoost** — pass raw categories via `cat_features`.
- **Naive target encoding** elsewhere in the pipeline — leaks the target.
- **Mismatched category types** (int in training, string in serving).
- **Ignoring early stopping** or using the test set as eval set.
- **Using Ordered boosting on huge data** when Plain is much faster with similar accuracy — benchmark.

## [summary] Key takeaways

- CatBoost encodes categoricals with ordered target statistics — each row uses only earlier rows, so no target leakage.
- Ordered boosting reduces prediction shift; symmetric trees give fast, regularised models.
- It automatically combines categorical features and performs well with defaults.
- Choose it for data rich in (high-cardinality) categorical features; benchmark against LightGBM/XGBoost.
