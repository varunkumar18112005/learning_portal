---
slug: regularization
summary: Regularisation is any technique that stops a model from memorising its training data so that it generalises to new data. L1 and L2 penalties, early stopping, dropout, data augmentation and weight decay all trade a little training accuracy for much better test performance.
difficulty: intermediate
minutes: 45
prerequisites: [loss-functions, map-estimation]
visualizations: [polynomial-fit, linear-regression]
next: entropy
tags: [optimization, regularization, l1, l2, ridge, lasso, weight decay, early stopping, overfitting]
practice:
  - q: "Write the ridge regression objective and its closed-form solution. What happens as λ → 0 and λ → ∞?"
    solution: "J(w) = ‖Xw − y‖² + λ‖w‖². Solution w = (XᵀX + λI)⁻¹Xᵀy. λ → 0 gives ordinary least squares; λ → ∞ shrinks all weights to 0."
  - q: "Why does L1 regularisation produce exactly-zero weights while L2 doesn't?"
    solution: "The L1 penalty's gradient has constant magnitude λ (sign(w)), so it keeps pushing small weights all the way to 0 and holds them there unless the data gradient exceeds λ. L2's gradient 2λw shrinks with w, so weights get small but rarely exactly zero. Geometrically, the L1 ball has corners on the axes where the loss contours tend to touch it first."
  - q: "Your model has 99% training accuracy and 72% validation accuracy. List four regularisation measures to try."
    solution: "Increase weight decay / L2; add dropout; use data augmentation or more data; early stopping on validation loss; reduce model size or depth; for trees, limit depth or require more samples per leaf."
interview:
  - q: "Compare L1 and L2 regularisation."
    a: "L2 (ridge, weight decay) adds λΣw², shrinking all weights smoothly toward zero; it handles correlated features by spreading weight across them, and corresponds to a Gaussian prior. L1 (lasso) adds λΣ|w|, driving many weights exactly to zero, giving sparse models and built-in feature selection; it corresponds to a Laplace prior, but can pick one of a group of correlated features arbitrarily. Elastic net combines both."
  - q: "How does early stopping act as regularisation?"
    a: "Training starts from small weights; each step lets the model fit more complex patterns. Validation loss typically falls then rises as the model starts fitting noise. Stopping at the validation minimum limits how far weights can move from initialisation, which for linear models is approximately equivalent to L2 regularisation with strength inversely related to the number of steps × learning rate."
quiz:
  - kind: mcq
    prompt: "Regularisation primarily reduces:"
    options: ["Bias", "Variance (overfitting)", "Training time", "Dataset size"]
    answer: 1
    explanation: "It accepts a bit more bias for lower variance."
  - kind: mcq
    prompt: "Which penalty tends to give sparse weights (many exact zeros)?"
    options: ["L2", "L1", "Dropout", "Batch norm"]
    answer: 1
    explanation: "Lasso performs feature selection."
  - kind: mcq
    prompt: "Increasing λ in ridge regression will:"
    options: ["Increase weight magnitudes", "Shrink weights toward zero", "Remove the intercept", "Make it non-convex"]
    answer: 1
    explanation: "Larger penalty, smaller weights."
  - kind: mcq
    prompt: "Before applying L1/L2 penalties, features should be:"
    options: ["Standardised to similar scales", "Sorted", "One-hot encoded always", "Left untouched"]
    answer: 0
    explanation: "Otherwise the penalty treats features unfairly depending on their units."
  - kind: mcq
    prompt: "Which is NOT a regularisation technique?"
    options: ["Dropout", "Data augmentation", "Early stopping", "Increasing the number of parameters without any constraint"]
    answer: 3
    explanation: "That increases capacity."
---

## [overview] What is regularisation?

A model **overfits** when it fits the training data, including its noise, so closely that it performs poorly on new data. **Regularisation** is any modification that makes a model prefer simpler explanations, reducing overfitting.

The classic form adds a penalty to the loss:

$$J(\theta) = \underbrace{\frac1n\sum_i\ell(f(\mathbf{x}_i;\theta), y_i)}_{\text{fit the data}} + \underbrace{\lambda\,R(\theta)}_{\text{stay simple}}$$

- **L2** (ridge / weight decay): $R = \|\mathbf{w}\|_2^2 = \sum w_j^2$.
- **L1** (lasso): $R = \|\mathbf{w}\|_1 = \sum|w_j|$.
- **Elastic net**: a mix of both.

$\lambda$ controls the trade-off: 0 means no regularisation; large values force very simple models.

Other regularisers don't touch the loss directly: **early stopping**, **dropout**, **data augmentation**, **noise injection**, **label smoothing** and **limiting model size**.

## [why] Why this matters for AI engineers

- Almost every production model is regularised: weight decay in AdamW, dropout in transformers, depth limits in gradient-boosted trees, augmentation in vision.
- A big gap between training and validation performance is the most common training problem; regularisation is the first tool to reach for.
- L1 gives **sparse, interpretable** linear models and acts as feature selection.
- Choosing $\lambda$ (and dropout rate, etc.) via validation is a standard tuning task.

## [intuition] The intuition

Give a student the exam questions in advance and they can memorise every answer without understanding anything. Regularisation is like requiring them to explain their answers in a few words: they can't memorise every quirk, so they must learn the general rules.

Mathematically: large weights let a model build wild, wiggly functions that pass through every noisy point. Penalising weight size forces smoother functions.

::viz[polynomial-fit]

Fit a high-degree polynomial in the simulation: without regularisation it threads every point and swings wildly between them. Regularisation keeps the curve smooth.

## [technical] How it works

### L2 / ridge

$$\mathbf{w}^* = (\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$$

Adding $\lambda\mathbf{I}$ also makes the matrix invertible when features are collinear. In gradient descent the penalty adds $2\lambda\mathbf{w}$ to the gradient, so each step multiplies the weights by $(1 - 2\eta\lambda)$: hence **weight decay**. Bayesian view: a Gaussian prior on the weights.

### L1 / lasso

The penalty's (sub)gradient is $\lambda\,\text{sign}(w)$, a constant push toward zero. Weights whose data gradient is weaker than $\lambda$ become exactly 0. No closed form; solved by coordinate descent or proximal methods (soft-thresholding). Bayesian view: a Laplace prior.

### Geometry

Minimising loss + penalty equals minimising loss subject to $R(\mathbf{w})\le t$. The L2 constraint region is a ball (round); the L1 region is a diamond with corners on the axes. Elliptical loss contours usually first touch the diamond at a corner, where some weights are exactly zero.

### Other regularisers

| Technique | How it regularises |
|---|---|
| Early stopping | limits how far weights travel from initialisation |
| Dropout | randomly zeroes activations; prevents co-adaptation, acts like an ensemble |
| Data augmentation | shows transformed copies (flips, crops, paraphrases) → invariances |
| Label smoothing | softens targets; prevents overconfident logits |
| Max-norm / gradient clipping | caps weight or gradient size |
| Smaller model / pruning | reduces capacity directly |
| Tree limits | max depth, min samples per leaf, learning rate × n_estimators |

### Practical rules

- **Standardise features** before L1/L2, or the penalty depends on units.
- **Don't penalise the intercept/bias.**
- Tune $\lambda$ on a **log scale** (1e-4 … 1e2) with cross-validation.
- Regularisation helps most when data are scarce relative to model capacity; with abundant data, you need less.

## [simple] A simple program to start with

Regularization stops a model from using very large weights.

```python
from sklearn.linear_model import LinearRegression, Ridge

x = [[1], [2], [3], [4]]
y = [10, 20, 30, 40]

plain = LinearRegression().fit(x, y)
careful = Ridge(alpha=5).fit(x, y)

print("Plain weight:", round(plain.coef_[0], 1))
print("Regularized weight:", round(careful.coef_[0], 1))
```

```output
Plain weight: 10.0
Regularized weight: 5.0
```

**What it does:** `Ridge` keeps the weight smaller. `alpha` sets how strong that is. With messy data and many columns, smaller weights often work better on new data.

## [example] Worked example: ridge in one dimension

Data with $\sum x_i^2 = 10$ and $\sum x_iy_i = 20$. Model $y = wx$.

- OLS: $w = 20/10 = 2$.
- Ridge: $w = \frac{\sum x_iy_i}{\sum x_i^2 + \lambda}$.
  - $\lambda = 1$: $w = 20/11\approx1.82$.
  - $\lambda = 10$: $w = 20/20 = 1.0$.
  - $\lambda = 100$: $w = 20/110\approx0.18$.

Lasso, for the same problem (minimising $\frac12\sum(y - wx)^2 + \lambda|w|$): $w = \max(0, 20 - \lambda)/10$. At $\lambda = 5$: $w = 1.5$; at $\lambda\ge20$: $w = 0$ exactly. That's soft-thresholding.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)
n, d = 60, 30                                  # few examples, many features
X = rng.normal(size=(n, d))
w_true = np.zeros(d)
w_true[:5] = [3, -2, 1.5, 0, 1]   # only a few matter
y = X @ w_true + rng.normal(0, 1, n)
Xte = rng.normal(size=(2000, d))
yte = Xte @ w_true + rng.normal(0, 1, 2000)

def ridge(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)

def lasso(X, y, lam, iters=300):                # coordinate descent with soft-thresholding
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        for j in range(X.shape[1]):
            r = y - X @ w + X[:, j] * w[j]
            rho = X[:, j] @ r
            w[j] = np.sign(rho) * max(abs(rho) - lam, 0) / (X[:, j] @ X[:, j])
    return w

mse = lambda w: np.mean((Xte @ w - yte) ** 2)
print("OLS   test MSE:", round(mse(np.linalg.lstsq(X, y, rcond=None)[0]), 3))
for lam in (0.1, 1, 10, 100):
    print(f"ridge lambda={lam:<5} test MSE: {mse(ridge(X, y, lam)):.3f}")
for lam in (1, 10, 30):
    w = lasso(X, y, lam)
    print(f"lasso lambda={lam:<3} test MSE: {mse(w):.3f}  non-zero weights: {np.sum(np.abs(w) > 1e-8)}")

# Early stopping: track validation loss while running gradient descent
Xva = rng.normal(size=(500, d))
yva = Xva @ w_true + rng.normal(0, 1, 500)
w = np.zeros(d)
best = (np.inf, 0)
for step in range(1, 3001):
    w -= 0.01 * 2 * X.T @ (X @ w - y) / n
    val = np.mean((Xva @ w - yva) ** 2)
    if val < best[0]:
        best = (val, step)
print(f"best validation MSE {best[0]:.3f} at step {best[1]}; final {val:.3f} at step 3000")
```

## [mistakes] Common mistakes

- **Not scaling features** before applying penalties.
- **Choosing λ on the test set** instead of validation/cross-validation.
- **Penalising the bias term** or normalisation parameters.
- **Stacking every regulariser at maximum strength** and underfitting; check training performance too.
- **Using L1 on groups of highly correlated features** and over-interpreting which one survived.

## [summary] Key takeaways

- Regularisation trades a little bias for much lower variance, improving generalisation.
- L2/weight decay shrinks weights smoothly (Gaussian prior); L1 zeroes them out (Laplace prior, feature selection).
- Early stopping, dropout, augmentation and label smoothing are regularisers too.
- Standardise features, never penalise the bias, and tune the strength on validation data.
