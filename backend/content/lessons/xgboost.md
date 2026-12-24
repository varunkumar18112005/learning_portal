---
slug: xgboost
summary: XGBoost is an optimised, regularised gradient-boosting library that uses second-order gradients, an explicit penalty on tree complexity, sparsity-aware split finding and fast histogram methods. Learn its objective and gain formula, the key hyperparameters, early stopping, handling imbalance and missing values, and a practical tuning recipe.
difficulty: intermediate
minutes: 45
prerequisites: [gradient-boosting]
visualizations: [decision-tree]
next: lightgbm
tags: [xgboost, gradient boosting, regularization, hessian, split gain, early stopping, scale_pos_weight, hyperparameter tuning]
practice:
  - q: "A leaf contains examples with gradient sum G = −12 and Hessian sum H = 4. With λ = 2, what is the optimal leaf weight?"
    solution: "w* = −G / (H + λ) = 12 / 6 = 2."
  - q: "A split produces left (G_L = −8, H_L = 3) and right (G_R = 4, H_R = 2). With λ = 1 and γ = 0.5, compute the gain. Is the split made?"
    solution: "Score(G,H) = G²/(H+λ). Left: 64/4 = 16. Right: 16/3 = 5.333. Parent: G = −4, H = 5 → 16/6 = 2.667. Gain = ½(16 + 5.333 − 2.667) − γ = ½(18.667) − 0.5 = 9.333 − 0.5 = 8.833 > 0 → split."
  - q: "A fraud dataset has 1% positives. Which XGBoost settings and metrics would you use?"
    solution: "Set scale_pos_weight ≈ negatives/positives (≈ 99) or tune it (or keep 1 and adjust the decision threshold), use eval_metric='aucpr' (PR-AUC) or logloss for early stopping, stratified/time-based validation, and calibrate probabilities if they're used for decisions; choose the threshold from business costs."
interview:
  - q: "What makes XGBoost different from classic gradient boosting?"
    a: "Its objective adds explicit regularisation of the tree: γ per leaf and L2 (λ) / L1 (α) penalties on leaf weights. It uses a second-order Taylor approximation of the loss (gradients and Hessians), giving closed-form optimal leaf weights −G/(H+λ) and a principled split gain. Engineering: sparsity-aware split finding that learns a default direction for missing values, histogram and approximate quantile split finding, column-block parallelism, cache-aware access, out-of-core training, GPU support, and built-in early stopping, custom objectives, monotonic and interaction constraints."
  - q: "How would you tune XGBoost?"
    a: "Fix a moderate learning rate (0.05–0.1) and use early stopping to choose the number of trees. Tune tree complexity (max_depth 3–10, min_child_weight), then sampling (subsample, colsample_bytree 0.5–1.0), then regularisation (lambda, alpha, gamma). Use cross-validation or a validation set mimicking deployment (time split). Finally, lower the learning rate (e.g. 0.02) and retrain with more rounds via early stopping. Bayesian optimisation (Optuna) speeds the search."
quiz:
  - kind: numeric
    prompt: "Optimal leaf weight with G = 6, H = 2, λ = 1?"
    answer: -2
    tolerance: 0.001
    explanation: "−G/(H+λ) = −6/3."
  - kind: mcq
    prompt: "In XGBoost, gamma (min_split_loss) is:"
    options: ["The learning rate", "The minimum gain required to make a split", "The number of trees", "The L1 penalty"]
    answer: 1
    explanation: "Higher γ → more conservative trees."
  - kind: mcq
    prompt: "XGBoost handles missing values by:"
    options: ["Requiring imputation", "Learning a default direction for missing values at each split", "Dropping rows", "Setting them to zero"]
    answer: 1
    explanation: "Sparsity-aware split finding."
  - kind: mcq
    prompt: "eta in XGBoost is:"
    options: ["Tree depth", "The learning rate (shrinkage)", "Regularisation on weights", "Subsample ratio"]
    answer: 1
    explanation: "Default 0.3; lower values with more rounds generalise better."
---

## [overview] What is XGBoost?

**XGBoost (eXtreme Gradient Boosting)** is a high-performance gradient-boosting library. Beyond the basic algorithm it adds:

- A **regularised objective** penalising tree complexity.
- **Second-order optimisation** (gradients and Hessians).
- **Sparsity-aware** handling of missing values.
- Fast **histogram** split finding, parallelism, GPU training, out-of-core data.
- Early stopping, custom objectives/metrics, monotonic and interaction constraints, native categorical support (recent versions).

APIs: native (`xgb.train` with `DMatrix`) and scikit-learn style (`XGBClassifier`, `XGBRegressor`, `XGBRanker`).

## [why] Why this matters for AI engineers

- XGBoost became famous by winning many Kaggle competitions and remains a **default production model** for tabular problems (risk, fraud, pricing, ranking).
- Its hyperparameters appear in interviews and real tuning work; the gain formula explains what they do.
- It integrates with SHAP for explanations, with Spark/Dask for distributed training, and exports to ONNX or its own format for serving.

## [intuition] The intuition

Plain gradient boosting asks "what's the steepest way down?" XGBoost also asks "how curved is the ground here?" (the Hessian), so it can take a better-sized step in each leaf. And it charges a "fee" for every new leaf and for large leaf values, so trees only grow when the improvement is worth the cost — built-in regularisation.

## [technical] How it works

### Regularised objective

$$\mathcal{L} = \sum_i l(y_i, \hat{y}_i) + \sum_k \Omega(f_k), \qquad \Omega(f) = \gamma T + \tfrac{1}{2}\lambda \sum_{j=1}^{T} w_j^2 + \alpha \sum_j |w_j|$$

where $T$ is the number of leaves and $w_j$ the leaf weights.

### Second-order approximation

At round $t$, with gradients $g_i = \partial_{\hat{y}} l$ and Hessians $h_i = \partial^2_{\hat{y}} l$, the loss for a tree is approximated by $\sum_i [g_i f(x_i) + \tfrac12 h_i f(x_i)^2] + \Omega(f)$. For a leaf $j$ with $G_j = \sum g_i$, $H_j = \sum h_i$:

$$w_j^* = -\frac{G_j}{H_j + \lambda}, \qquad \text{score} = -\frac{1}{2}\sum_j \frac{G_j^2}{H_j + \lambda} + \gamma T$$

**Split gain**:

$$\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$$

Split only if Gain > 0. For log loss, $g = p - y$ and $h = p(1-p)$; `min_child_weight` is a minimum on $H$ in a leaf.

### Key hyperparameters

| Parameter | Meaning | Typical |
|---|---|---|
| `n_estimators` + early stopping | rounds | up to thousands |
| `learning_rate` (eta) | shrinkage | 0.01–0.1 (default 0.3) |
| `max_depth` | tree depth | 3–10 (default 6) |
| `min_child_weight` | min Hessian sum in a leaf | 1–20 |
| `gamma` | min split gain | 0–5 |
| `subsample` | row sampling per tree | 0.5–1.0 |
| `colsample_bytree` / `bylevel` / `bynode` | feature sampling | 0.5–1.0 |
| `reg_lambda`, `reg_alpha` | L2 / L1 on leaf weights | 1 / 0 defaults |
| `scale_pos_weight` | imbalance | ≈ neg/pos |
| `tree_method` | `hist` (default), `approx`, `exact`; `device="cuda"` for GPU | `hist` |
| `monotone_constraints` | enforce monotonic effects | domain-driven |

### Typical usage

```pysnippet
import xgboost as xgb
model = xgb.XGBClassifier(
    n_estimators=2000, learning_rate=0.05, max_depth=6, min_child_weight=5,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
    eval_metric="aucpr", early_stopping_rounds=50,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print(model.best_iteration, model.best_score)
proba = model.predict_proba(X_test)[:, 1]
```

### Tuning recipe

1. learning_rate 0.1, early stopping → baseline rounds.
2. Tune `max_depth`, `min_child_weight`.
3. Tune `subsample`, `colsample_bytree`.
4. Tune `reg_lambda`, `reg_alpha`, `gamma`.
5. Lower learning_rate (0.02–0.05), retrain with early stopping.

## [simple] A simple program to start with

XGBoost builds small trees one after another. Each new tree repairs what is still wrong.

```python
real_price = 100
guess = 0

for tree in range(1, 6):
    mistake = real_price - guess
    guess = guess + mistake * 0.5       # fix half of the mistake
    print("After tree", tree, "the guess is", guess)
```

```output
After tree 1 the guess is 50.0
After tree 2 the guess is 75.0
After tree 3 the guess is 87.5
After tree 4 the guess is 93.75
After tree 5 the guess is 96.875
```

**What it does:** The first tree brings us to 50, the next to 75, and so on. 0.5 is the learning rate: it says how much of the mistake each tree may fix.

## [example] Worked example: computing a split's gain

Squared-error loss: $g_i = \hat{y}_i - y_i$, $h_i = 1$. Current predictions are 0 for four examples with targets $(-2, -1, 3, 4)$, so $g = (2, 1, -3, -4)$, $h = (1, 1, 1, 1)$. λ = 1, γ = 0.

- Parent: $G = -4$, $H = 4$ → $G^2/(H+\lambda) = 16/5 = 3.2$.
- Split {1, 2} | {3, 4}: left $G = 3, H = 2$ → $9/3 = 3$; right $G = -7, H = 2$ → $49/3 = 16.33$.
- Gain = ½(3 + 16.33 − 3.2) = **8.07** → split.
- Leaf weights: left $-3/3 = -1$, right $7/3 = 2.33$ (shrunk from the means −1.5 and 3.5 by λ — regularisation).

## [python] In code

### Use XGBoost

Install it first with `pip install xgboost scikit-learn`.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

model = XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3)
model.fit(X_train, y_train)

print("accuracy:", model.score(X_test, y_test))
print("probability of class 1:", model.predict_proba(X_test[:1])[0, 1])
```

### Let XGBoost choose the number of trees

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(X, y, stratify=y, random_state=0)

model = XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=3,
                      eval_metric="logloss", early_stopping_rounds=30)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
print("best number of trees:", model.best_iteration + 1)
```

Training stops when 30 new trees in a row bring no improvement.

## [python_full] How it works inside

Below is the parts that make XGBoost special, built from scratch so you can run them in the browser.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# Split gain and leaf weights, exactly as XGBoost computes them
def score(G, H, lam):
    return G ** 2 / (H + lam)
def gain(GL, HL, GR, HR, lam=1.0, gamma=0.0):
    return 0.5 * (score(GL, HL, lam) + score(GR, HR, lam) - score(GL + GR, HL + HR, lam)) - gamma
g = np.array([2, 1, -3, -4.0])
h = np.ones(4)
print(f"worked example gain: {gain(g[:2].sum(), 2, g[2:].sum(), 2):.2f}")
print(f"leaf weights: left {-g[:2].sum() / (2 + 1):.2f}, right {-g[2:].sum() / (2 + 1):.2f}")
print(f"practice: gain {gain(-8, 3, 4, 2, lam=1, gamma=0.5):.3f}, leaf weight {12 / (4 + 2):.1f}")
for lam in [0, 1, 10]:
    print(f"lambda={lam:2d}: right leaf weight {7 / (2 + lam):.2f}   (larger lambda shrinks leaf values)")

# A minimal XGBoost-style booster for log loss: second-order leaf values with L2 penalty
X, y = make_classification(n_samples=6000, n_features=20, n_informative=8, weights=[0.95], flip_y=0.02, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def newton_boost(X_tr, y_tr, X_val, rounds=150, eta=0.1, depth=4, lam=1.0, min_child_weight=1.0):
    base = np.log(y_tr.mean() / (1 - y_tr.mean()))
    F_tr, F_val = np.full(len(y_tr), base), np.full(len(X_val), base)
    for _ in range(rounds):
        p = sigmoid(F_tr)
        grad, hess = p - y_tr, p * (1 - p)
        # structure: a regression tree on -g/h weighted by h (the standard Newton-boosting trick)
        tree = DecisionTreeRegressor(max_depth=depth, min_weight_fraction_leaf=0.0, random_state=0)
        tree.fit(X_tr, -grad / hess, sample_weight=hess)
        leaves_tr, leaves_val = tree.apply(X_tr), tree.apply(X_val)
        # leaf values: w* = -G / (H + lambda), skipping leaves with too little Hessian
        values = {}
        for leaf in np.unique(leaves_tr):
            m = leaves_tr == leaf
            G, H = grad[m].sum(), hess[m].sum()
            values[leaf] = -G / (H + lam) if H >= min_child_weight else 0.0
        F_tr += eta * np.array([values[l] for l in leaves_tr])
        F_val += eta * np.array([values.get(l, 0.0) for l in leaves_val])
    return sigmoid(F_val)

for lam in [0.0, 1.0, 10.0]:
    p_val = newton_boost(X_tr, y_tr, X_val, lam=lam)
    print(f"Newton boosting lambda={lam:4}: val ROC-AUC {roc_auc_score(y_val, p_val):.3f}, PR-AUC {average_precision_score(y_val, p_val):.3f}")

# Gradients and Hessians of log loss: confident correct predictions contribute little
p = np.array([0.01, 0.5, 0.99])
yy = np.array([0, 1, 1])
print("\nlog loss: p =", p, "y =", yy, "-> g =", (p - yy).round(3), "h =", (p * (1 - p)).round(4))
print(f"scale_pos_weight suggestion for this data: {(y_tr == 0).sum() / (y_tr == 1).sum():.1f}")
```

## [mistakes] Common mistakes

- **Leaving eta at 0.3 and n_estimators at 100** without early stopping.
- **Early stopping on the test set.**
- **Using accuracy as eval metric for imbalanced data** — use logloss, AUC or PR-AUC.
- **Huge max_depth** with tiny min_child_weight on noisy data.
- **Mismatched preprocessing** or feature order between training and serving.
- **Grid-searching everything at once** instead of a staged or Bayesian search.

## [summary] Key takeaways

- XGBoost = gradient boosting with a regularised objective (γ, λ, α) and second-order (Newton) updates.
- Leaf weights $-G/(H+\lambda)$ and split gain formulas explain the main hyperparameters.
- Sparsity-aware splits handle missing values; histogram/GPU training scales to large data.
- Tune with early stopping: depth/min_child_weight → sampling → regularisation → lower learning rate.
