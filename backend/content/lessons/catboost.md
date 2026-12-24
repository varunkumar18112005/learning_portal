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

### How it works inside

Below is how CatBoost turns categories into numbers without leaking the answer, in a version you can run in the browser.
