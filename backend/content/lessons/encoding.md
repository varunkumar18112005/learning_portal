---
slug: encoding
summary: Models need numbers, so categories must be encoded. Learn one-hot, ordinal, frequency, target, binary/hashing and embedding encodings — when each fits, how cardinality and model type change the choice, and how to avoid leakage and unseen-category crashes.
difficulty: beginner
minutes: 35
prerequisites: [data-types, data-preprocessing]
visualizations: []
next: feature-scaling
tags: [encoding, one-hot, ordinal encoding, target encoding, frequency encoding, hashing trick, embeddings, high cardinality]
practice:
  - q: "Choose an encoding for: (a) payment method (4 values) for logistic regression, (b) education level (5 ordered levels) for a tree model, (c) merchant ID (80,000 values) for gradient boosting, (d) user ID for a deep recommender."
    solution: "(a) one-hot; (b) ordinal integers preserving the order; (c) target encoding (out-of-fold, smoothed) or frequency encoding, or native categorical support in LightGBM/CatBoost; (d) a learned embedding layer."
  - q: "One-hot encoding produced 'country_XX' columns during training. In production a new country 'YY' appears. What happens with OneHotEncoder(handle_unknown='error') vs 'ignore'?"
    solution: "With 'error' the transform raises an exception and the prediction request fails. With 'ignore' the unknown category is encoded as all zeros (the model treats it like the baseline), so the service keeps working; log and monitor unknown-category rates and retrain when new categories become common. 'infrequent_if_exist' with min_frequency maps rare/unknown values to a shared 'infrequent' column."
  - q: "Compute the smoothed target encoding for category 'A' with 4 rows and target mean 0.75, global mean 0.2, smoothing m = 10."
    solution: "enc = (n·mean_c + m·global) / (n + m) = (4·0.75 + 10·0.2) / 14 = (3 + 2) / 14 ≈ 0.357. With few rows, the estimate is pulled strongly towards the global mean."
interview:
  - q: "What's the dummy variable trap and when does it matter?"
    a: "With one-hot encoding of k categories plus an intercept, the k columns always sum to 1, creating perfect multicollinearity — the linear model's coefficients aren't uniquely identifiable. Fix by dropping one category (drop='first') so it becomes the baseline, or use regularisation (which makes the solution unique). It matters for unregularised linear/statistical models and interpretation; tree models and regularised models are unaffected in practice."
  - q: "Why does naive target encoding leak and how do you fix it?"
    a: "Each row's encoding includes its own target value, so the feature partially contains the label — especially for rare categories (a category seen once gets exactly that row's label). The model learns to trust it and overfits, and CV scores are inflated. Fix with out-of-fold encoding (compute each row's value from other folds), smoothing towards the global mean, adding noise, or ordered target statistics as in CatBoost. sklearn's TargetEncoder cross-fits automatically in fit_transform."
quiz:
  - kind: mcq
    prompt: "One-hot encoding a feature with 10,000 categories mainly causes:"
    options: ["Faster training", "Very high dimensionality and sparsity", "Leakage", "Ordering problems"]
    answer: 1
    explanation: "Prefer target/frequency/hashing/embeddings for high cardinality."
  - kind: mcq
    prompt: "Ordinal encoding (A→0, B→1, C→2) of a NOMINAL feature in a linear model:"
    options: ["Is ideal", "Imposes a fake order and equal spacing", "Has no effect", "Prevents overfitting"]
    answer: 1
    explanation: "Trees cope with it; linear models are misled."
  - kind: mcq
    prompt: "The hashing trick:"
    options: ["Encrypts categories", "Maps categories to a fixed number of columns via a hash function", "Sorts categories", "Removes rare categories"]
    answer: 1
    explanation: "Handles unseen values with no vocabulary; collisions are possible."
  - kind: numeric
    prompt: "A category has 2 rows with target mean 1.0; global mean is 0.1; smoothing m = 8. Smoothed target encoding? (2 decimals)"
    answer: 0.28
    tolerance: 0.01
    explanation: "(2·1.0 + 8·0.1) / 10 = 0.28."
---

## [overview] What is categorical encoding?

Most models need numeric input, so categorical variables must be **encoded**:

| Encoding | Output | Best for |
|---|---|---|
| **One-hot** | one binary column per category | nominal, low cardinality; linear models, neural nets |
| **Ordinal** | integer per category (order preserved) | ordinal features; tree models (even nominal) |
| **Frequency / count** | how common the category is | high cardinality; trees |
| **Target (mean) encoding** | smoothed mean target per category, out-of-fold | high cardinality; strong signal |
| **Binary / hashing** | fixed number of columns via binary codes or hash | very high cardinality, streaming, unknown vocabularies |
| **Embeddings** | learned dense vectors | deep learning, recommender systems, IDs |
| **Native categorical support** | handled inside the model | CatBoost, LightGBM, HistGradientBoosting |

## [why] Why this matters for AI engineers

- The wrong encoding makes models **learn fake structure** (ordinal codes for nominal data in linear models) or **explode in dimension** (one-hot for IDs).
- **Leakage** from naive target encoding is a classic cause of models that collapse in production.
- **Unseen categories** in production crash or silently mis-predict if encoders aren't configured for them.
- **Embeddings** — the deep learning version of encoding — are central to recommenders, NLP and LLMs (token embeddings are an encoding of a categorical vocabulary).

## [intuition] The intuition

Encoding is translating labels into a language the model speaks. One-hot gives each category its own switch. Ordinal encoding puts categories on a ruler — fine if they have a natural order (small < medium < large), misleading if not (Paris isn't "between" Berlin and Tokyo). Target encoding replaces each category with "how this group usually behaves". Embeddings let the model *learn* where to place each category in a space so that similar categories end up close together.

## [technical] How it works

### One-hot

```pysnippet
OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=True)
```

- $k$ categories → $k$ columns (or $k-1$ with `drop="first"` for unregularised linear models — the dummy variable trap).
- Group rare categories (`min_frequency`, `max_categories`) to control dimensionality.

### Ordinal

```pysnippet
OrdinalEncoder(categories=[["low", "medium", "high"]], handle_unknown="use_encoded_value", unknown_value=-1)
```

Natural for ordered categories; for tree models, arbitrary integer codes work reasonably for nominal features too.

### Frequency encoding

Replace a category with its count or share in the training data. Captures "popularity"; different categories with the same frequency collide.

### Target encoding

Smoothed mean of the target per category:

$$\text{enc}(c) = \frac{n_c\,\bar{y}_c + m\,\bar{y}}{n_c + m}$$

- $m$ controls shrinkage towards the global mean $\bar{y}$ for rare categories.
- **Must be computed out-of-fold** on training data; the full-training-data mapping is applied to test/production data.
- For multi-class targets, encode one column per class.

```pysnippet
from sklearn.preprocessing import TargetEncoder
enc = TargetEncoder(smooth="auto", cv=5)
X_train_enc = enc.fit_transform(X_train[["merchant"]], y_train)   # cross-fitted (out-of-fold)
X_test_enc = enc.transform(X_test[["merchant"]])
```

### Hashing

`FeatureHasher(n_features=2**18)` maps categories (or token strings) to column indices with a hash function: constant memory, no vocabulary, unseen values handled automatically, but collisions and no inverse mapping.

### Embeddings

In neural networks, an embedding layer maps each category index to a trainable vector of dimension $d$ (rule of thumb: $d \approx \min(50, \sqrt[4]{k}\times\text{small factor})$ or tuned). Learned embeddings capture similarity (similar products get similar vectors) and can be reused as features elsewhere.

### Choosing

| Cardinality | Linear / NN | Trees / boosting |
|---|---|---|
| low (< ~15) | one-hot | one-hot or ordinal or native |
| medium | one-hot with rare grouping, target encoding | ordinal/native, target encoding |
| high (thousands+) | target, hashing, embeddings | target, frequency, native (CatBoost) |

## [simple] A simple program to start with

Models need numbers, so we turn words into numbers.

```python
import pandas as pd

shirts = pd.DataFrame({"colour": ["red", "blue", "red"], "size": ["S", "L", "M"]})

shirts["size_number"] = shirts["size"].map({"S": 1, "M": 2, "L": 3})
print(shirts[["size", "size_number"]])

print(pd.get_dummies(shirts["colour"]).astype(int))
```

```output
  size  size_number
0    S            1
1    L            3
2    M            2
   blue  red
0     0    1
1     1    0
2     0    1
```

**What it does:** Sizes have an order, so 1, 2, 3 is fine. Colours have no order, so each colour gets its own column with 1 for yes and 0 for no.

## [example] Worked example: merchant category in fraud detection

80,000 merchants, 0.5% fraud rate.

- **One-hot**: 80,000 sparse columns; most merchants appear rarely; slow and overfits.
- **Naive target encoding** (mean fraud rate per merchant on all training data): CV AUC 0.97 — merchants with one fraudulent transaction get encoding 1.0, so the feature literally contains those rows' labels. Production AUC: 0.86. The team had promised stakeholders 0.97 and had picked this model over better candidates because of the inflated score.
- **Out-of-fold smoothed target encoding** ($m = 50$): CV AUC 0.87, production 0.86 — the offline estimate is honest, so model selection and expectations are right.
- **Plus frequency encoding**: rare merchants are themselves a risk signal → 0.88.

The main damage from leakage here is not always a worse model — it's a **wrong estimate**, which leads to wrong decisions.

## [python_full] Full program (longer)

```python
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

warnings.filterwarnings("ignore", category=UserWarning)   # OneHotEncoder warns about the unseen 'giftcard' (on purpose)

# One-hot, ordinal, unseen categories
df = pd.DataFrame({"pay": ["card", "paypal", "card", "crypto", "bank"], "size": ["S", "L", "M", "S", "XL"]})
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[["pay"]])
print(ohe.get_feature_names_out(), "\n", ohe.transform(pd.DataFrame({"pay": ["card", "giftcard"]})))   # unseen -> zeros
ord_enc = OrdinalEncoder(categories=[["S", "M", "L", "XL"]]).fit(df[["size"]])
print("ordinal sizes:", ord_enc.transform(df[["size"]]).ravel())

# Smoothed target encoding by hand (matches the practice problem)
def smoothed(n, mean_c, global_mean, m):
    return (n * mean_c + m * global_mean) / (n + m)
print("smoothed encoding:", round(smoothed(4, 0.75, 0.2, 10), 3), round(smoothed(2, 1.0, 0.1, 8), 3))

# High-cardinality merchant feature: naive vs out-of-fold target encoding
rng = np.random.default_rng(0)
n, n_merchants = 30_000, 8_000
merchant_risk = rng.beta(0.3, 10, n_merchants)                     # most merchants low risk, a few risky
merchant = rng.zipf(1.2, n) % n_merchants                           # skewed popularity: many rare merchants
amount = rng.lognormal(3.5, 1.0, n)
p = np.clip(merchant_risk[merchant] + 0.03 * (amount > 300), 0, 1)
y = (rng.random(n) < p).astype(int)
data = pd.DataFrame({"merchant": merchant.astype(str), "amount": amount})
X_tr, X_te, y_tr, y_te = train_test_split(data, y, test_size=0.3, random_state=0, stratify=y)
print(f"\nfraud rate {y.mean():.4f}, merchants in train {X_tr.merchant.nunique()}")

def evaluate(train_feat, test_feat, label):
    model = HistGradientBoostingClassifier(max_depth=4, random_state=0)
    cv = cross_val_score(model, train_feat, y_tr, cv=5, scoring="roc_auc").mean()
    test = roc_auc_score(y_te, model.fit(train_feat, y_tr).predict_proba(test_feat)[:, 1])
    print(f"{label:28s} CV AUC {cv:.3f} | test AUC {test:.3f} | CV optimism {cv - test:+.3f}")

# Naive: per-merchant mean target on ALL training rows (includes each row's own label)
naive_map = pd.Series(y_tr, index=X_tr.index).groupby(X_tr.merchant).mean()
gmean = y_tr.mean()
naive_tr = np.column_stack([X_tr.merchant.map(naive_map), X_tr.amount])
naive_te = np.column_stack([X_te.merchant.map(naive_map).fillna(gmean), X_te.amount])
evaluate(naive_tr, naive_te, "naive target encoding")

# Out-of-fold, smoothed (sklearn TargetEncoder cross-fits in fit_transform)
te = TargetEncoder(smooth="auto", cv=5)
oof_tr = np.column_stack([te.fit_transform(X_tr[["merchant"]], y_tr).ravel(), X_tr.amount])
oof_te = np.column_stack([te.transform(X_te[["merchant"]]).ravel(), X_te.amount])
evaluate(oof_tr, oof_te, "out-of-fold target encoding")

# Frequency encoding adds a 'rare merchant' signal
freq = X_tr.merchant.value_counts()
f_tr = np.column_stack([oof_tr, X_tr.merchant.map(freq)])
f_te = np.column_stack([oof_te, X_te.merchant.map(freq).fillna(0)])
evaluate(f_tr, f_te, "OOF target + frequency")

# Hashing trick: fixed width, no vocabulary needed
hasher = FeatureHasher(n_features=16, input_type="string")
H = hasher.transform([[f"merchant={m}"] for m in ["123", "456", "never_seen_before"]]).toarray()
print("\nhashed vectors (16 columns):\n", H.astype(int))
```

## [mistakes] Common mistakes

- **Ordinal-encoding nominal features for linear models.**
- **One-hot encoding high-cardinality IDs.**
- **Naive target encoding** without out-of-fold computation and smoothing.
- **Fitting encoders on all data**, or re-fitting them on production data (category-to-column mapping changes!).
- **`handle_unknown="error"` in production pipelines.**
- **Not grouping rare categories**, creating thousands of near-empty columns.

## [summary] Key takeaways

- One-hot for low-cardinality nominal features; ordinal for ordered ones (and for trees).
- High cardinality: target encoding (out-of-fold + smoothing), frequency, hashing, native categorical support or embeddings.
- Fit encoders on training data only, configure unknown-category handling, and group rare levels.
- Embeddings are learned encodings — the foundation of deep recommenders and language models.
