---
slug: gradient-boosting
summary: Gradient boosting builds a strong model by adding small trees one at a time, each fitted to the errors (negative gradients of the loss) of the ensemble so far. Learn the algorithm from scratch, the learning rate–number of trees trade-off, shrinkage, subsampling, early stopping, loss functions, and why boosted trees dominate tabular ML.
difficulty: intermediate
minutes: 50
prerequisites: [decision-trees, gradient-descent, bias-variance]
visualizations: [gradient-descent, decision-tree]
next: xgboost
tags: [gradient boosting, boosting, gbm, residuals, learning rate, shrinkage, early stopping, histogram gradient boosting]
practice:
  - q: "Targets are 10, 20, 30. The initial prediction is the mean (20). A first tree predicts the residuals perfectly. With learning rate 0.1, what are the new predictions?"
    solution: "Residuals: −10, 0, +10. Update: 20 + 0.1·(−10) = 19, 20 + 0 = 20, 20 + 0.1·10 = 21. Predictions 19, 20, 21 — the ensemble moves 10% of the way toward the targets each round."
  - q: "How do learning rate and number of trees interact?"
    solution: "A smaller learning rate takes smaller steps, so more trees are needed to reach the same training loss, but the final model usually generalises better (shrinkage acts as regularisation). Practical recipe: pick a small learning rate (0.03–0.1), then choose the number of trees with early stopping on a validation set."
  - q: "Why are boosting trees typically shallow (depth 3–8) whereas random-forest trees are deep?"
    solution: "Boosting reduces bias by adding many weak learners sequentially; each tree only needs to capture a bit of the remaining structure (depth controls the interaction order). Deep trees would overfit each round and increase variance. Random forests average independent deep trees, which have low bias and high variance, so averaging reduces variance."
interview:
  - q: "Explain gradient boosting."
    a: "Gradient boosting fits an additive model F(x) = F₀ + η Σ hₘ(x) stagewise. Start with a constant (e.g. the mean or log-odds). At each round compute the negative gradient of the loss with respect to the current predictions for each training example — for squared error these are just residuals — fit a small regression tree to them, and add it scaled by the learning rate η (optionally with optimal leaf values via a line search or Newton step). It's gradient descent in function space. Regularisation comes from shrinkage, tree size limits, row/column subsampling, and early stopping."
  - q: "Bagging vs boosting?"
    a: "Bagging (random forests) trains models independently in parallel on bootstrap samples and averages them; it mainly reduces variance and is hard to overfit by adding models. Boosting trains models sequentially, each correcting the previous ones' errors; it mainly reduces bias, typically reaches higher accuracy, but can overfit with too many rounds or too high a learning rate, so it needs early stopping and tuning. Boosting is also sensitive to label noise since it keeps chasing hard examples."
quiz:
  - kind: mcq
    prompt: "Each new tree in gradient boosting for squared error is fitted to:"
    options: ["The original targets", "The residuals of the current ensemble", "Random labels", "The test set"]
    answer: 1
    explanation: "Residuals = negative gradient of ½(y − F)²."
  - kind: mcq
    prompt: "Lowering the learning rate usually requires:"
    options: ["Fewer trees", "More trees", "Deeper trees only", "No change"]
    answer: 1
    explanation: "Smaller steps, more of them."
  - kind: mcq
    prompt: "Boosting primarily reduces:"
    options: ["Variance", "Bias", "Irreducible error", "Data size"]
    answer: 1
    explanation: "Sequentially fitting remaining errors."
  - kind: mcq
    prompt: "The standard way to choose the number of boosting rounds is:"
    options: ["Always 100", "Early stopping on a validation set", "Training loss reaching zero", "Number of features"]
    answer: 1
    explanation: "Stop when validation loss stops improving."
  - kind: numeric
    prompt: "Current prediction 50, target 60, learning rate 0.2, tree predicts the residual exactly. New prediction?"
    answer: 52
    tolerance: 0
    explanation: "50 + 0.2·10."
---

## [overview] What is gradient boosting?

**Gradient boosting** builds an ensemble of weak learners (usually shallow decision trees) **sequentially**:

$$F_M(x) = F_0 + \eta \sum_{m=1}^{M} h_m(x)$$

1. Start with a constant prediction $F_0$ (mean for regression, log-odds for classification).
2. For $m = 1 \dots M$: compute **pseudo-residuals** $r_i = -\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)}$; fit a small tree $h_m$ to them; update $F \leftarrow F + \eta\, h_m$.
3. Predict with the sum.

It's **gradient descent in function space**: each tree is a step in the direction that most reduces the loss.

Popular implementations: scikit-learn `GradientBoosting*` and `HistGradientBoosting*`, **XGBoost**, **LightGBM**, **CatBoost**.

## [why] Why this matters for AI engineers

- Gradient-boosted trees are **the state of the art for tabular data** — fraud, credit risk, churn, ranking, ads, forecasting — and win most tabular Kaggle competitions.
- They handle nonlinearity, interactions, mixed feature types and missing values with little preprocessing.
- Understanding the algorithm explains its **hyperparameters** (learning rate, rounds, depth, subsampling) and failure modes (overfitting, noisy labels).
- Boosting is the backbone of **learning-to-rank** systems in search and recommendations.

## [intuition] The intuition

A team of tutors coaching a student for an exam. The first tutor teaches the basics. The second focuses only on what the student still gets wrong. The third focuses on the mistakes that remain after that, and so on. Each tutor is modest — but together, each fixing the remaining errors with a careful, small correction (learning rate), they produce excellent results. Too many tutors obsessing over tiny remaining mistakes, though, and the student memorises quirks of the practice questions (overfitting).

## [technical] How it works

### Loss functions and pseudo-residuals

| Task | Loss | Negative gradient |
|---|---|---|
| regression | squared error $\tfrac12(y - F)^2$ | $y - F$ (residual) |
| robust regression | absolute / Huber | $\operatorname{sign}(y - F)$ / clipped residual |
| binary classification | log loss | $y - \sigma(F)$ |
| multi-class | softmax cross-entropy | $y_k - p_k$ per class |
| ranking | LambdaMART pairwise/listwise | lambda gradients |
| quantiles | pinball loss | quantile-weighted sign |

Modern libraries also use **second-order (Newton) information**: leaf values $= -\frac{\sum g_i}{\sum h_i + \lambda}$ with gradients $g$ and Hessians $h$.

### Key hyperparameters

| Hyperparameter | Role | Typical |
|---|---|---|
| `learning_rate` (η) | shrinkage per tree | 0.01–0.1 |
| `n_estimators` | rounds | hundreds–thousands, via early stopping |
| `max_depth` / `max_leaf_nodes` | interaction complexity | depth 3–8 / 15–63 leaves |
| `min_samples_leaf` / `min_child_weight` | leaf size regularisation | 20+ for noisy data |
| `subsample` | row sampling per tree (stochastic GB) | 0.5–0.9 |
| column sampling | features per tree/split | 0.5–0.9 |
| L1/L2 on leaf weights | regularisation | library-specific |

### Early stopping

Hold out a validation set; stop adding trees when validation loss hasn't improved for N rounds. This picks `n_estimators` automatically and is the most important guard against overfitting.

### Histogram-based boosting

Binning continuous features into ≤ 255 buckets makes split finding fast ($O(\text{bins})$ instead of $O(n)$ per feature), enabling millions of rows. Used by LightGBM, XGBoost `hist`, and sklearn's `HistGradientBoosting*` (which also handles missing values and categoricals natively).

### Strengths and limitations

| Strengths | Limitations |
|---|---|
| top accuracy on tabular data | sequential training (per round) |
| flexible losses (ranking, quantiles, custom) | more tuning than random forests |
| handles missing values, mixed types | can overfit noisy labels |
| feature importance, SHAP support | not suited to raw images/text/audio |
| fast inference | can't extrapolate beyond training targets |

## [simple] A simple program to start with

Boosting builds small models one by one. Each new one repairs the mistakes that are left.

```python
real = [10, 20, 60]
guess = [30, 30, 30]             # start with the average

for round_number in range(1, 4):
    mistakes = [r - g for r, g in zip(real, guess)]
    guess = [g + 0.5 * m for g, m in zip(guess, mistakes)]
    print("Round", round_number, guess)
```

```output
Round 1 [20.0, 25.0, 45.0]
Round 2 [15.0, 22.5, 52.5]
Round 3 [12.5, 21.25, 56.25]
```

**What it does:** In every round we see how wrong we are and fix half of it. The guesses move closer and closer to 10, 20 and 60. In the real method, a small tree predicts the mistakes.

## [example] Worked example: boosting by hand

Targets: $y = (10, 20, 30, 40)$ for $x = (1, 2, 3, 4)$. Learning rate η = 0.5, trees are stumps (one split).

- **Round 0**: $F_0 = 25$. Residuals: $(-15, -5, 5, 15)$.
- **Round 1**: best stump splits $x \le 2.5$: left mean $-10$, right mean $+10$. Update: $F = 25 + 0.5 \cdot (\pm 10)$ → $(20, 20, 30, 30)$. New residuals: $(-10, 0, 0, 10)$.
- **Round 2**: best stump, e.g. $x \le 1.5$: left $-10$, right mean of $(0, 0, 10) = 3.33$. Update: $(15, 21.67, 31.67, 31.67)$. Residuals: $(-5, -1.67, -1.67, 8.33)$.

Squared error falls each round: 500 → 200 → 100 (sum of squared residuals). That's boosting: repeatedly fitting what's left.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import log_loss, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

# Worked example: boosting with stumps by hand
x = np.array([[1], [2], [3], [4]], dtype=float)
y = np.array([10, 20, 30, 40], dtype=float)
F = np.full(4, y.mean())
eta = 0.5
print(f"round 0: predictions {F}, SSE {np.sum((y - F) ** 2):.1f}")
for m in range(1, 4):
    stump = DecisionTreeRegressor(max_depth=1).fit(x, y - F)
    F = F + eta * stump.predict(x)
    print(f"round {m}: split x <= {stump.tree_.threshold[0]:.1f}, predictions {F.round(2)}, SSE {np.sum((y - F) ** 2):.1f}")

# Gradient boosting from scratch on a real regression problem
X, y = make_friedman1(n_samples=1500, noise=1.0, random_state=0)
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.3, random_state=0)
def boost(X_tr, y_tr, X_val, n_rounds=300, lr=0.1, depth=3):
    F_tr, F_val = np.full(len(y_tr), y_tr.mean()), np.full(len(X_val), y_tr.mean())
    val_curve = []
    for _ in range(n_rounds):
        tree = DecisionTreeRegressor(max_depth=depth).fit(X_tr, y_tr - F_tr)   # fit the residuals
        F_tr += lr * tree.predict(X_tr)
        F_val += lr * tree.predict(X_val)
        val_curve.append(mean_squared_error(y_val, F_val))
    return np.array(val_curve), mean_squared_error(y_tr, F_tr)
curve, train_mse = boost(X_tr, y_tr, X_val)
print(f"\nfrom scratch: val MSE after 10/100/300 trees {curve[9]:.2f} / {curve[99]:.2f} / {curve[299]:.2f} (train {train_mse:.2f})")
sk = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=3, random_state=0).fit(X_tr, y_tr)
print(f"sklearn GradientBoostingRegressor val MSE {mean_squared_error(y_val, sk.predict(X_val)):.2f}")
rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr, y_tr)
print(f"random forest val MSE {mean_squared_error(y_val, rf.predict(X_val)):.2f} (noise floor = 1.00)")

# Learning rate vs number of trees
print()
for lr in [1.0, 0.3, 0.1]:
    curve, _ = boost(X_tr, y_tr, X_val, n_rounds=400, lr=lr)
    print(f"lr={lr:<4}: best val MSE {curve.min():.2f} at {curve.argmin() + 1:3d} trees; after 400 trees {curve[-1]:.2f}")

# Tree depth controls interaction order
for depth in [1, 3, 6, 10]:
    curve, _ = boost(X_tr, y_tr, X_val, n_rounds=200, lr=0.1, depth=depth)
    print(f"depth {depth:2d}: best val MSE {curve.min():.2f}")

# Early stopping with HistGradientBoosting (fast, handles missing values natively)
Xc, yc = make_classification(n_samples=8000, n_features=30, n_informative=10, flip_y=0.1, random_state=0)
Xc[np.random.default_rng(0).random(Xc.shape) < 0.05] = np.nan              # 5% missing values, no imputation needed
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=0)
hgb = HistGradientBoostingClassifier(learning_rate=0.1, max_iter=2000, early_stopping=True,
                                     validation_fraction=0.15, n_iter_no_change=20, random_state=0).fit(Xc_tr, yc_tr)
print(f"\nHistGradientBoosting stopped after {hgb.n_iter_} of 2000 rounds; test accuracy {hgb.score(Xc_te, yc_te):.3f}, "
      f"log loss {log_loss(yc_te, hgb.predict_proba(Xc_te)):.3f}")
```

## [mistakes] Common mistakes

- **No early stopping** — too many rounds overfit, especially with high learning rates.
- **Learning rate too high** (≥ 0.3) for final models.
- **Deep trees** in boosting (depth 10+) without strong regularisation.
- **Tuning on the test set** or early-stopping on the test set.
- **Expecting extrapolation** for regression (predictions stay within the training range).
- **Noisy labels**: boosting chases them; use larger leaves, subsampling, robust losses.
- **Leaky features** — boosting finds them fastest of all.

## [summary] Key takeaways

- Gradient boosting adds shallow trees sequentially, each fitting the negative gradient (residuals) of the loss.
- Learning rate × number of trees is the core trade-off; use a small rate and early stopping.
- Depth, leaf size, subsampling and L1/L2 regularise; histogram methods make it fast at scale.
- Boosted trees are the go-to model for tabular data; XGBoost, LightGBM and CatBoost are optimised implementations.
