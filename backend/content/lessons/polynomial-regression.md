---
slug: polynomial-regression
summary: Polynomial regression fits curved relationships by adding powers (and products) of features to an ordinary linear model. Learn the feature expansion, why it is still linear in the parameters, how degree controls the bias-variance trade-off, why scaling and regularisation matter, and alternatives such as splines.
difficulty: beginner
minutes: 35
prerequisites: [linear-regression, bias-variance]
visualizations: [polynomial-fit]
next: logistic-regression
tags: [polynomial regression, polynomial features, nonlinear regression, ridge, interactions, splines, model complexity]
practice:
  - q: "How many features does PolynomialFeatures(degree=2, include_bias=False) create from 3 input features?"
    solution: "Original 3 + squares 3 + pairwise products 3 = 9. In general, degree-d expansion of p features gives C(p+d, d) − 1 features excluding the bias: C(5,2) − 1 = 9."
  - q: "Fit y = a + bx + cx² to the points (−1, 2), (0, 1), (1, 2). What are a, b, c?"
    solution: "Three points determine the quadratic exactly. x = 0 gives a = 1. x = 1: 1 + b + c = 2; x = −1: 1 − b + c = 2. Adding: 2 + 2c = 4 → c = 1, so b = 0. y = 1 + x²."
  - q: "A degree-12 polynomial fits training data almost perfectly but cross-validated error is high. Give two fixes."
    solution: "Choose the degree by cross-validation (likely much lower), add ridge (L2) regularisation on scaled polynomial features with alpha tuned by CV, collect more data, or use splines, which are local and better behaved than high-degree global polynomials."
interview:
  - q: "Why is polynomial regression considered a linear model?"
    a: "Because the prediction is linear in the parameters: ŷ = w₀ + w₁x + w₂x² + … is a weighted sum of fixed basis functions of x. We transform features (x → [x, x², x³]) and then run ordinary least squares, which has the same closed-form solution and convexity. Nonlinearity is in the features, not in how the weights combine."
  - q: "What are the problems with high-degree polynomials?"
    a: "High variance and overfitting (wiggles between points — Runge's phenomenon), wild extrapolation outside the training range because polynomials explode, numerical ill-conditioning since x, x², x¹⁰ are highly correlated and differ hugely in scale, and an explosion of features with many inputs (interactions grow combinatorially). Remedies: low degrees chosen by CV, scaling, ridge regularisation, orthogonal polynomials, or splines/GAMs/tree models."
quiz:
  - kind: mcq
    prompt: "Polynomial regression is fitted with:"
    options: ["Gradient boosting", "Ordinary least squares on expanded features", "k-means", "Decision trees"]
    answer: 1
    explanation: "Expand features, then fit a linear model."
  - kind: mcq
    prompt: "Increasing polynomial degree tends to:"
    options: ["Increase bias", "Decrease bias and increase variance", "Decrease both", "Have no effect"]
    answer: 1
    explanation: "More flexible curves."
  - kind: numeric
    prompt: "How many features does a degree-2 expansion of 2 inputs create (excluding the bias)?"
    answer: 5
    tolerance: 0
    explanation: "x1, x2, x1², x1·x2, x2²."
  - kind: mcq
    prompt: "Polynomial models are risky for extrapolation because:"
    options: ["They are always constant", "High-order terms grow rapidly outside the training range", "They cannot fit curves", "They require classification labels"]
    answer: 1
    explanation: "Trust them only inside the range of the data."
---

## [overview] What is polynomial regression?

**Polynomial regression** models a curved relationship by including powers of the input:

$$\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d$$

With several inputs, a degree-$d$ expansion adds all powers and **interaction terms** up to total degree $d$ (e.g. $x_1^2$, $x_1 x_2$, $x_2^2$).

Key idea: it's still **linear regression** — linear in the weights — applied to **transformed features**. Fit with least squares, ridge or lasso.

## [why] Why this matters for AI engineers

- Many real relationships are curved: diminishing returns of ad spend, temperature vs energy use, dose–response.
- It's the clearest illustration of **feature transformations** and of **model complexity vs overfitting** — the degree is a single, visible complexity knob.
- **Interaction terms** capture effects that depend on combinations of features (price × season).
- Understanding basis expansions prepares you for splines, kernels (SVMs) and neural networks, which learn their own basis functions.

## [intuition] The intuition

A straight ruler can't trace a hill. A polynomial is a flexible ruler you can bend: degree 2 gives one bend, degree 3 gives two. Too few bends and you miss the shape (underfitting); too many and the ruler wiggles through every noisy point and flies off wildly at the ends (overfitting).

## [technical] How it works

### Feature expansion

For one feature with degree $d$, the design matrix becomes $[1, x, x^2, \dots, x^d]$. For $p$ features, the number of terms (excluding bias) is $\binom{p+d}{d} - 1$ — it grows quickly: 10 features at degree 3 give 285 terms.

### Fitting

Same as linear regression: $\hat{w} = (X^\top X)^{-1} X^\top y$, or ridge $\hat{w} = (X^\top X + \alpha I)^{-1} X^\top y$.

```pysnippet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
model = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), StandardScaler(), Ridge(alpha=1.0))
```

### Practical considerations

- **Scale** features: $x^5$ for $x = 100$ is $10^{10}$ — ill-conditioned and bad for regularisation.
- **Choose degree with cross-validation**; degrees 2–3 are typical.
- **Regularise** (ridge) to tame high-order coefficients.
- **Extrapolation** is dangerous: polynomials diverge outside the data range.
- **Interpretation**: the effect of $x$ is now $w_1 + 2w_2 x + \dots$ — it depends on $x$.

### Alternatives

| Method | Advantage |
|---|---|
| splines (`SplineTransformer`) | piecewise low-degree curves, local, stable at the edges |
| log / square-root transforms | simple, monotonic curves with interpretable effects |
| GAMs | additive smooth functions per feature, interpretable |
| tree ensembles | automatic nonlinearity and interactions |

## [simple] A simple program to start with

When the points make a curve, a straight line is not enough.

```python
import numpy as np

time = [0, 1, 2, 3, 4]
height = [0, 15, 20, 15, 0]          # a ball thrown up

line = np.polyfit(time, height, 1)
curve = np.polyfit(time, height, 2)

print("Real height at time 2: 20")
print("Line says:", round(np.polyval(line, 2)))
print("Curve says:", round(np.polyval(curve, 2)))
```

```output
Real height at time 2: 20
Line says: 10
Curve says: 20
```

**What it does:** A ball goes up and comes down. The number 2 allows an `x²` part, so the curve can bend and match the real path.

## [example] Worked example: fitting a parabola

Points $(-1, 2), (0, 1), (1, 2), (2, 5)$ lie exactly on $y = 1 + x^2$.

- A straight line by least squares: mean $x$ = 0.5, mean $y$ = 2.5; slope = $\sum(x-\bar{x})(y-\bar{y}) / \sum(x-\bar{x})^2 = 5/5 = 1$; intercept $2.5 - 1 \cdot 0.5 = 2$. So $\hat{y} = 2 + x$, with residuals $(1, -1, -1, 1)$ — systematic: positive at the ends, negative in the middle — the signature of a missing curve.
- Adding $x^2$ gives the exact fit $y = 1 + 0x + 1x^2$, residuals zero.

Residual patterns (U-shapes) are the classic sign that a polynomial term is needed.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

# Worked example: a line vs a parabola
x = np.array([-1, 0, 1, 2], dtype=float)
y = np.array([2, 1, 2, 5], dtype=float)
line = LinearRegression().fit(x[:, None], y)
print(f"line: y = {line.intercept_:.2f} + {line.coef_[0]:.2f}x, residuals {np.round(y - line.predict(x[:, None]), 2)}")
quad = make_pipeline(PolynomialFeatures(2, include_bias=False), LinearRegression()).fit(x[:, None], y)
lr = quad[-1]
print(f"quadratic: y = {lr.intercept_:.2f} + {lr.coef_[0]:.2f}x + {lr.coef_[1]:.2f}x^2")

# Feature expansion size
for p, d in [(2, 2), (3, 2), (10, 3)]:
    n = PolynomialFeatures(d, include_bias=False).fit(np.zeros((1, p))).n_output_features_
    print(f"{p} features, degree {d}: {n} terms")

# Choosing the degree with cross-validation on noisy curved data
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, (60, 1))
y = 0.5 * X[:, 0] ** 3 - X[:, 0] ** 2 + 2 + rng.normal(0, 2, 60)
print(f"\n{'degree':>6} {'train MSE':>10} {'CV MSE':>8}")
for d in [1, 2, 3, 5, 9, 15]:
    model = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())
    cv = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_squared_error").mean()
    train = np.mean((model.fit(X, y).predict(X) - y) ** 2)
    print(f"{d:6d} {train:10.2f} {cv:8.2f}")
print("training MSE always falls; CV MSE is noisy on 60 points, so prefer the simplest degree close to the best (here 3,")
print("the true degree) and note how degree 15 explodes")

# Ridge tames a high degree
for alpha in [1e-6, 0.1, 10]:
    model = make_pipeline(PolynomialFeatures(15, include_bias=False), StandardScaler(), Ridge(alpha=alpha))
    cv = -cross_val_score(model, X, y, cv=5, scoring="neg_mean_squared_error").mean()
    print(f"degree 15 + ridge alpha={alpha:<6}: CV MSE {cv:.2f}")

# Extrapolation danger: predictions outside the training range [-3, 3]
deg9 = make_pipeline(PolynomialFeatures(9, include_bias=False), StandardScaler(), LinearRegression()).fit(X, y)
spline = make_pipeline(SplineTransformer(n_knots=6, degree=3), Ridge(alpha=0.1)).fit(X, y)
for x0 in [2.5, 4.0, 5.0]:
    truth = 0.5 * x0 ** 3 - x0 ** 2 + 2
    print(f"x={x0}: truth {truth:7.1f} | degree 9 {deg9.predict([[x0]])[0]:9.1f} | spline {spline.predict([[x0]])[0]:7.1f}")
print("neither should be trusted outside the data range; the degree-9 polynomial diverges fastest")
```

## [mistakes] Common mistakes

- **Choosing the degree by training error** — it always decreases with degree.
- **Not scaling** before expansion/regularisation, causing numerical issues and uneven penalties.
- **Extrapolating** polynomial fits beyond the training range.
- **Expanding many features to high degree**, creating thousands of correlated terms.
- **Interpreting individual coefficients** of correlated polynomial terms as independent effects.

## [summary] Key takeaways

- Polynomial regression = linear regression on powers and interactions of features.
- Degree controls flexibility: pick it by cross-validation; 2–3 is usually enough.
- Scale, regularise (ridge) and avoid extrapolation; consider splines for stable flexible curves.
- U-shaped residual patterns signal a missing nonlinear term.
