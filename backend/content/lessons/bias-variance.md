---
slug: bias-variance
summary: Prediction error comes from bias (wrong assumptions, underfitting), variance (sensitivity to the training sample, overfitting) and irreducible noise. Learn the decomposition, how model complexity trades one for the other, how to diagnose each from learning curves, the fixes for each, and how deep learning's double descent fits in.
difficulty: intermediate
minutes: 40
prerequisites: [train-val-test, expectation-variance]
visualizations: [polynomial-fit]
next: generalization
tags: [bias variance tradeoff, overfitting, underfitting, model complexity, learning curves, regularization, double descent]
practice:
  - q: "Training error 2%, validation error 15%. Bias or variance problem? List three remedies."
    solution: "High variance (overfitting): large gap between training and validation error. Remedies: more training data or augmentation, stronger regularisation (L2, dropout, smaller trees, min_samples_leaf), simpler model or fewer features, early stopping, bagging/ensembles."
  - q: "Training error 20%, validation error 21%, human error about 2%. What's the problem and what helps?"
    solution: "High bias (underfitting): both errors are high and close together, far from achievable performance. Remedies: more expressive model (deeper trees, boosting, neural network), better features, less regularisation, train longer. More data alone won't help much."
  - q: "Why does averaging many deep decision trees (a random forest) reduce error?"
    solution: "Each deep tree has low bias but high variance. Averaging B trees with pairwise correlation ρ reduces the variance from σ² to ρσ² + (1−ρ)σ²/B while leaving bias roughly unchanged; random feature subsets lower ρ, so the ensemble's total error drops."
interview:
  - q: "Explain the bias-variance trade-off."
    a: "For squared error, expected test error = bias² + variance + irreducible noise. Bias is error from the model's assumptions being too simple to capture the true relationship (systematic error, underfitting). Variance is error from sensitivity to the particular training sample — the model would change a lot with different data (overfitting). Increasing model complexity typically lowers bias and raises variance; the best model balances them. Regularisation, data size, ensembling and feature choices move this balance."
  - q: "How do large neural networks fit into the bias-variance picture?"
    a: "Very large networks can interpolate training data yet generalise well, and test error can follow a 'double descent': it rises near the interpolation threshold (where the model just barely fits the data) and then decreases again as capacity grows further. Implicit regularisation from SGD, architecture inductive biases, data augmentation, weight decay and early stopping keep effective variance low. The classical trade-off still describes behaviour at fixed training procedure and around the threshold, and diagnosing train vs validation gaps remains the practical tool."
quiz:
  - kind: mcq
    prompt: "A linear model fitted to a strongly curved relationship mainly suffers from:"
    options: ["High variance", "High bias", "Irreducible error only", "Data leakage"]
    answer: 1
    explanation: "Its assumptions are too restrictive."
  - kind: mcq
    prompt: "Adding more training data mostly reduces:"
    options: ["Bias", "Variance", "Irreducible noise", "All errors equally"]
    answer: 1
    explanation: "Bias stays if the model family can't represent the truth."
  - kind: mcq
    prompt: "Increasing regularisation strength typically:"
    options: ["Increases variance", "Increases bias and decreases variance", "Has no effect", "Decreases both always"]
    answer: 1
    explanation: "It constrains the model."
  - kind: mcq
    prompt: "Irreducible error comes from:"
    options: ["A bad model", "Noise in the data generation that no model can predict", "Too little regularisation", "Wrong features only"]
    answer: 1
    explanation: "It's a floor for any model with these inputs."
---

## [overview] What is the bias-variance trade-off?

For a regression target $y = f(x) + \varepsilon$ with noise variance $\sigma^2$, the expected squared error of a learned model $\hat{f}$ at $x$ (averaged over training sets) decomposes as:

$$\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \underbrace{\big(\mathbb{E}[\hat{f}(x)] - f(x)\big)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}\big[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2\big]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible}}$$

- **Bias**: how far the *average* model is from the truth — wrong assumptions → **underfitting**.
- **Variance**: how much the model changes with a different training sample → **overfitting**.
- **Irreducible error**: noise no model can predict from these features.

## [why] Why this matters for AI engineers

- It tells you **what to do next**: more data, a bigger model, more regularisation, better features — the right choice depends on whether bias or variance dominates.
- It explains why **ensembles, regularisation, dropout, early stopping and data augmentation** work.
- It frames hyperparameter tuning: tree depth, k in k-NN, polynomial degree, regularisation strength all move along the bias-variance axis.
- Avoids wasted effort: collecting more data won't fix an underfitting model.

## [intuition] The intuition

Archery: **bias** is aiming at the wrong spot — your arrows cluster tightly but off-centre. **Variance** is a shaky hand — arrows are centred on average but scattered widely. A simple model is a steady archer aiming slightly wrong; a very flexible model is an archer who adjusts wildly to every gust of wind in the training data.

## [technical] How it works

### Complexity controls the trade-off

| Model knob | Low complexity (bias ↑) | High complexity (variance ↑) |
|---|---|---|
| polynomial degree | 1 | 15 |
| tree depth / min leaf size | depth 2 / large leaves | unlimited / leaf size 1 |
| k in k-NN | large k | k = 1 |
| regularisation λ | large λ | λ ≈ 0 |
| neural network | small, heavy dropout | huge, no regularisation |
| number of features | few | many relative to samples |

Test error vs complexity is typically **U-shaped**: falling as bias drops, then rising as variance grows.

### Diagnosing with errors

| Training error | Validation error | Diagnosis |
|---|---|---|
| high | high (close to training) | high bias |
| low | much higher | high variance |
| high | much higher | both |
| low | low (close) | good fit |

Compare with a reference: human-level or best-known performance (an estimate of irreducible error).

### Learning curves

Plot training and validation error against **training-set size**:

- **High bias**: both curves plateau at a high error and converge quickly → more data won't help.
- **High variance**: a large gap that narrows as data grows → more data helps.

### Remedies

| High bias | High variance |
|---|---|
| more expressive model | more data / augmentation |
| better features, interactions | regularisation (L1/L2, dropout, weight decay) |
| less regularisation | simpler model, fewer features |
| train longer / better optimisation | early stopping |
| boosting | bagging / random forests / averaging |

### Ensembles

- **Bagging** (random forests) averages high-variance models → lower variance.
- **Boosting** adds weak learners sequentially → lower bias (with regularisation to control variance).

### Beyond the classic U-curve: double descent

In heavily over-parameterised models (deep nets, wide linear models), test error can peak around the **interpolation threshold** and then fall again as capacity grows further. Modern deep learning lives past that threshold, with implicit and explicit regularisation keeping effective variance under control. The practical diagnostics above still apply.

## [simple] A simple program to start with

A model can be too simple or too complicated.

```python
import numpy as np

x = np.array([1, 2, 3, 4, 5, 6])
y = np.array([1, 4, 9, 16, 25, 36]) + np.array([1, -1, 1, -1, 1, -1])
new_x = 7
real_answer = 49

for degree in [1, 2, 5]:
    curve = np.polyfit(x, y, degree)
    guess = np.polyval(curve, new_x)
    print("degree", degree, "guess", round(guess), "real", real_answer)
```

```output
degree 1 guess 39 real 49
degree 2 guess 48 real 49
degree 5 guess -14 real 49
```

**What it does:** Degree 1 is a straight line: too simple (high **bias**). Degree 5 passes through every point, mistakes included, so it is far wrong on new data (high **variance**). Degree 2 is the best balance.

## [example] Worked example: polynomial degrees on noisy data

True function $f(x) = \sin(2\pi x)$, 20 noisy training points, many simulated training sets:

| Degree | Bias² | Variance | Test MSE (≈ bias² + var + σ²) |
|---|---|---|---|
| 1 | high (≈ 0.14) | small (≈ 0.03) | ≈ 0.26 |
| 3 | ≈ 0.003 | ≈ 0.02 | **≈ 0.11 (lowest)** |
| 5 | ≈ 0 | ≈ 0.07 | ≈ 0.16 |
| 7 | grows again (unstable fits) | huge (≈ 13) | very high |

Degree 1 is a steady but misaimed archer; degree 7 on only 20 points hits every training point yet swings wildly between them. The code below estimates these numbers by simulation.

## [python_full] Full program (longer)

```python
import numpy as np
from numpy.polynomial import Polynomial
from sklearn.model_selection import learning_curve
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(0)
f = lambda x: np.sin(2 * np.pi * x)
sigma = 0.3
x_test = np.linspace(0.1, 0.9, 50)

# Estimate bias^2 and variance by refitting on many independent training sets
print(f"{'degree':>6} {'bias^2':>8} {'variance':>9} {'test MSE':>9}")
for degree in [1, 3, 5, 7]:
    preds = []
    for _ in range(300):
        x = rng.uniform(0, 1, 20)
        y = f(x) + rng.normal(0, sigma, 20)
        preds.append(Polynomial.fit(x, y, degree)(x_test))
    preds = np.array(preds)
    bias2 = np.mean((preds.mean(axis=0) - f(x_test)) ** 2)
    var = np.mean(preds.var(axis=0))
    print(f"{degree:6d} {bias2:8.3f} {var:9.3f} {bias2 + var + sigma ** 2:9.3f}")

# Diagnose from training vs validation error: tree depth sweep
X = rng.uniform(0, 1, (600, 1))
y = f(X[:, 0]) + rng.normal(0, sigma, 600)
X_tr, y_tr, X_va, y_va = X[:400], y[:400], X[400:], y[400:]
print(f"\n{'depth':>5} {'train MSE':>10} {'val MSE':>8}  diagnosis")
for depth in [1, 2, 4, 6, 10, None]:
    m = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(X_tr, y_tr)
    tr, va = np.mean((m.predict(X_tr) - y_tr) ** 2), np.mean((m.predict(X_va) - y_va) ** 2)
    diag = "high bias" if tr > 1.5 * sigma ** 2 else ("high variance" if va - tr > 0.05 else "good balance")
    print(f"{str(depth):>5} {tr:10.3f} {va:8.3f}  {diag}")
print(f"irreducible error (noise variance) = {sigma ** 2:.3f}")

# Learning curves: does more data help?
for name, model in [("depth 1 (biased)", DecisionTreeRegressor(max_depth=1)), ("unlimited (high variance)", DecisionTreeRegressor())]:
    sizes, tr_scores, va_scores = learning_curve(model, X, y, train_sizes=[0.1, 0.3, 0.6, 1.0], cv=5,
                                                 scoring="neg_mean_squared_error", shuffle=True, random_state=0)
    print(f"\n{name}: train sizes {sizes.tolist()}")
    print("   train MSE", (-tr_scores.mean(axis=1)).round(3).tolist())
    print("   valid MSE", (-va_scores.mean(axis=1)).round(3).tolist())

# Bagging reduces variance: average many deep trees trained on bootstrap samples
single, bagged = [], []
for _ in range(50):
    xb = rng.uniform(0, 1, (200, 1))
    yb = f(xb[:, 0]) + rng.normal(0, sigma, 200)
    single.append(DecisionTreeRegressor().fit(xb, yb).predict(x_test[:, None]))
    trees = []
    for _ in range(25):
        i = rng.integers(0, 200, 200)
        trees.append(DecisionTreeRegressor().fit(xb[i], yb[i]).predict(x_test[:, None]))
    bagged.append(np.mean(trees, axis=0))
print(f"\nvariance of predictions: single deep tree {np.mean(np.var(single, axis=0)):.3f} vs bagged {np.mean(np.var(bagged, axis=0)):.3f}")
```

## [mistakes] Common mistakes

- **Collecting more data to fix underfitting.**
- **Adding model complexity to fix overfitting.**
- **Diagnosing from the validation score alone** without comparing training error and a reference level.
- **Ignoring irreducible error** — chasing improvements that the noise floor makes impossible.
- **Assuming bigger is always worse** — in deep learning, larger models with proper regularisation often generalise better.

## [summary] Key takeaways

- Expected error = bias² + variance + irreducible noise.
- Bias = underfitting from wrong assumptions; variance = overfitting from sensitivity to the sample.
- Diagnose with training vs validation error and learning curves; fix bias with capacity/features, variance with data/regularisation/ensembles.
- Complexity knobs (depth, degree, k, λ) move models along the trade-off; double descent refines the picture for huge models.
