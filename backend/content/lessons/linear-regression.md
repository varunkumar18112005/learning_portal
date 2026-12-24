---
slug: linear-regression
summary: Linear regression predicts a number as a weighted sum of input features, choosing the weights that minimise the squared prediction error — the foundation of almost every other model.
difficulty: beginner
minutes: 60
prerequisites: [vectors-matrices, matrix-multiplication, derivatives, gradient-descent]
visualizations: [linear-regression, polynomial-fit]
next: logistic-regression
tags: [regression, least squares, normal equation, OLS, MSE, R squared]
practice:
  - q: "Fit y = w₀ + w₁x by hand to the points (1, 2), (2, 4), (3, 5). Use w₁ = Σ(x−x̄)(y−ȳ)/Σ(x−x̄)² and w₀ = ȳ − w₁x̄."
    solution: "x̄ = 2, ȳ = 11/3 ≈ 3.667. Deviations: x−x̄ = (−1, 0, 1); y−ȳ = (−1.667, 0.333, 1.333). Σ(x−x̄)(y−ȳ) = 1.667 + 0 + 1.333 = 3. Σ(x−x̄)² = 2. w₁ = 1.5, w₀ = 3.667 − 1.5·2 = 0.667. Line: ŷ = 0.667 + 1.5x."
  - q: "For the line above compute the residuals, the MSE, and R²."
    solution: "Predictions: 2.167, 3.667, 5.167. Residuals: −0.167, 0.333, −0.167. SSE = 0.0278 + 0.1111 + 0.0278 = 0.1667; MSE = 0.0556. SST = Σ(y−ȳ)² = 2.778 + 0.111 + 1.778 = 4.667. R² = 1 − 0.1667/4.667 ≈ 0.964."
  - q: "Why does adding a feature never decrease training R², and what metric fixes this?"
    solution: "The model with the extra feature can always set its weight to 0 and reproduce the old fit, so the minimised SSE can only stay equal or fall. Adjusted R² = 1 − (1−R²)(n−1)/(n−p−1) penalises extra parameters; better still, evaluate on held-out data."
  - q: "Write NumPy code that fits linear regression with gradient descent on standardised features and checks it against np.linalg.lstsq."
    solution: "Xs = (X - X.mean(0)) / X.std(0); Xb = np.c_[np.ones(len(X)), Xs]; w = np.zeros(Xb.shape[1])\nfor _ in range(5000): w -= 0.1 * Xb.T @ (Xb @ w - y) * 2 / len(y)\nprint(np.allclose(w, np.linalg.lstsq(Xb, y, rcond=None)[0], atol=1e-4))"
interview:
  - q: "What are the assumptions of linear regression, and which ones matter for prediction vs inference?"
    a: "Linearity of the relationship, independent errors, constant error variance (homoscedasticity), no perfect multicollinearity, and (for exact tests and confidence intervals) normally distributed errors. For pure prediction, mostly linearity and a stable data distribution matter. For inference on coefficients (p-values, CIs), independence, homoscedasticity, normality and low multicollinearity are crucial."
  - q: "What happens with multicollinearity?"
    a: "When features are highly correlated, XᵀX is nearly singular. Coefficients become unstable (large variance, signs can flip with small data changes), while predictions can remain fine. Remedies: drop or combine features, use PCA, or use Ridge regression, which adds λI to XᵀX and stabilises the inverse."
  - q: "Closed-form solution vs gradient descent — when would you use each?"
    a: "The normal equation w = (XᵀX)⁻¹Xᵀy (computed via QR/SVD) is exact and fast for up to a few thousand features. It costs roughly O(nd² + d³). For very many features, streaming data, or when combined with non-quadratic regularisers, use (stochastic) gradient descent."
  - q: "Why minimise squared error rather than absolute error?"
    a: "Squared error is differentiable everywhere, gives a closed-form solution, and is the maximum-likelihood estimator under Gaussian noise. It estimates the conditional mean. Absolute error is more robust to outliers and estimates the conditional median, but needs iterative solvers."
quiz:
  - kind: mcq
    prompt: "The ordinary least squares solution minimises:"
    options: ["Σ|yᵢ − ŷᵢ|", "Σ(yᵢ − ŷᵢ)²", "max |yᵢ − ŷᵢ|", "Σ(yᵢ − ŷᵢ)"]
    answer: 1
    explanation: "OLS minimises the sum of squared residuals."
  - kind: numeric
    prompt: "A model has SSE = 20 and the target's total sum of squares SST = 100. What is R²?"
    answer: 0.8
    tolerance: 0.001
    explanation: "R² = 1 − SSE/SST = 1 − 0.2 = 0.8."
  - kind: numeric
    prompt: "Fitted model: ŷ = 3 + 2x₁ − 0.5x₂. Predict for x₁ = 4, x₂ = 6."
    answer: 8
    tolerance: 0.001
    explanation: "3 + 8 − 3 = 8."
  - kind: mcq
    prompt: "The normal equation for the weights is:"
    options: ["w = Xᵀy", "w = (XXᵀ)⁻¹y", "w = (XᵀX)⁻¹Xᵀy", "w = X⁻¹y always"]
    answer: 2
    explanation: "Setting the gradient 2Xᵀ(Xw − y) to zero gives XᵀXw = Xᵀy."
  - kind: mcq
    prompt: "Residuals fan out (get larger) as predictions increase. This violates:"
    options: ["Linearity", "Homoscedasticity", "Independence of features", "Normality of X"]
    answer: 1
    explanation: "Constant error variance (homoscedasticity) is violated; a log-transform of the target often helps."
  - kind: mcq
    prompt: "Which is TRUE about adding Ridge (L2) regularisation?"
    options: ["It can set coefficients exactly to zero", "It adds λI to XᵀX, making it invertible and shrinking weights", "It always increases training R²", "It removes the need to scale features"]
    answer: 1
    explanation: "Ridge solves (XᵀX + λI)w = Xᵀy. Shrinkage depends on scale, so features should be standardised."
---

## [overview] Concept overview

Linear regression models a numeric target as a **weighted sum of features plus an intercept**:

$$\hat{y} = w_0 + w_1x_1 + w_2x_2 + \dots + w_dx_d = \mathbf{w}^\top\mathbf{x}$$

Training chooses the weights that make predictions as close as possible to the true values, measured by the **sum of squared errors**. It is the simplest supervised model, has an exact solution, is fully interpretable, and is the building block of logistic regression, neural network layers (a linear layer *is* linear regression) and many statistical methods.

## [problem] What problem does it solve?

You have examples of inputs and a numeric outcome — square footage and price, ad spend and sales, engine size and fuel consumption — and you want to:

1. **predict** the outcome for new inputs, and
2. **understand** how much each input moves the outcome ("each extra 10 m² adds €15k, holding everything else fixed").

Linear regression gives both, with a closed-form answer and quantified uncertainty.

## [why] Why should an AI Engineer learn it?

- It is the **baseline** you should always fit first. If a gradient-boosted model or neural network barely beats it, the complex model isn't worth its cost.
- Every dense layer `nn.Linear` computes $\mathbf{W}\mathbf{x} + \mathbf{b}$ — linear regression with many outputs.
- Concepts introduced here — loss functions, residuals, overfitting, regularisation, R², feature scaling — reappear in every later model.
- It is a top interview topic (assumptions, multicollinearity, closed form vs gradient descent).

## [easy] Easy explanation

Plot your data as dots: house size on the x-axis, price on the y-axis. Linear regression draws the **straight line that passes as close as possible to all the dots**.

"Close" is measured by the vertical gaps between each dot and the line — the **residuals**. We square each gap (so negatives don't cancel positives, and big misses count extra) and add them up. The best line is the one with the smallest total.

With more features, the "line" becomes a flat plane (two features) or a hyperplane (many features), but the idea is the same.

## [simple] A simple program to start with

Linear regression finds the straight line that fits the points best.

```python
from sklearn.linear_model import LinearRegression

size = [[50], [80], [100], [120]]        # square metres
price = [105, 160, 205, 240]             # in thousands

model = LinearRegression()
model.fit(size, price)

print("Price per metre:", round(model.coef_[0], 2))
print("Price of a 90 m2 house:", round(model.predict([[90]])[0]))
```

```output
Price per metre: 1.95
Price of a 90 m2 house: 182
```

**What it does:** The model learned that every extra square metre adds about 1.95 thousand. It uses that line to guess the price of a house it has not seen.

## [analogy] Real-world analogy

A taxi fare is roughly a **fixed start fee plus a price per kilometre**. If you collected 100 receipts with distances and fares, linear regression would recover both numbers: the intercept ($w_0$, the start fee) and the slope ($w_1$, price per km). Receipts that don't sit exactly on the line — traffic jams, tips — are the noise the model can't explain.

## [technical] Detailed technical explanation

**Model.** Stack the $n$ training examples into a design matrix $X \in \mathbb{R}^{n\times(d+1)}$ whose first column is all ones (for the intercept), and targets $\mathbf{y}\in\mathbb{R}^n$. Predictions are $\hat{\mathbf{y}} = X\mathbf{w}$.

**Loss.** Mean squared error:
$$L(\mathbf{w}) = \frac{1}{n}\|X\mathbf{w} - \mathbf{y}\|^2 = \frac{1}{n}\sum_{i=1}^n (\mathbf{x}_i^\top\mathbf{w} - y_i)^2$$

The loss is a convex quadratic bowl in $\mathbf{w}$, so it has a single global minimum (unique if $X$ has full column rank).

**Solving.**
- *Normal equation:* $\mathbf{w}^* = (X^\top X)^{-1}X^\top\mathbf{y}$. In practice compute it with QR or SVD (`np.linalg.lstsq`), never by explicitly inverting $X^\top X$, which squares the condition number.
- *Gradient descent:* $\nabla L = \frac{2}{n}X^\top(X\mathbf{w} - \mathbf{y})$. Used when $d$ is huge or data streams in.

**Geometry.** $X\mathbf{w}^*$ is the **orthogonal projection** of $\mathbf{y}$ onto the column space of $X$. The residual vector is perpendicular to every feature column: $X^\top(\mathbf{y} - X\mathbf{w}^*) = 0$. This is exactly the normal equation.

**Evaluation.** $R^2 = 1 - \frac{SSE}{SST}$ is the fraction of target variance explained (1 = perfect, 0 = no better than predicting the mean, negative on test data = worse than the mean). Report RMSE/MAE in the target's units, on **held-out data**.

**Interpretation.** $w_j$ is the expected change in $y$ for a one-unit increase in $x_j$ **holding the other features fixed**. Correlated features make individual coefficients unstable even when predictions are fine.

**Regularisation.** Ridge adds $\lambda\|\mathbf{w}\|^2$ → $\mathbf{w} = (X^\top X + \lambda I)^{-1}X^\top\mathbf{y}$; Lasso adds $\lambda\|\mathbf{w}\|_1$ and produces sparse weights. Both require standardised features.

**Non-linear relationships.** "Linear" refers to linearity in the *weights*. You can include $x^2$, $\log x$ or interaction terms $x_1x_2$ as features — polynomial regression is still linear regression.

## [math] Mathematical explanation

$$\mathbf{w}^* = \arg\min_{\mathbf{w}} \|X\mathbf{w} - \mathbf{y}\|^2 = (X^\top X)^{-1}X^\top\mathbf{y}$$

| Symbol | Meaning | Shape |
|---|---|---|
| $X$ | design matrix (rows = examples, first column = 1s) | $n \times (d+1)$ |
| $\mathbf{y}$ | targets | $n$ |
| $\mathbf{w}$ | weights, $w_0$ = intercept | $d+1$ |
| $X^\top X$ | Gram matrix (feature covariances, unnormalised) | $(d+1)\times(d+1)$ |
| $\hat{\mathbf{y}} = X\mathbf{w}$ | predictions | $n$ |

**Simple regression (one feature)** has the familiar formulas
$$w_1 = \frac{\sum_i (x_i - \bar{x})(y_i - \bar{y})}{\sum_i (x_i - \bar{x})^2} = \frac{\text{Cov}(x,y)}{\text{Var}(x)}, \qquad w_0 = \bar{y} - w_1\bar{x}.$$

So the line always passes through the point of means $(\bar x, \bar y)$, and the slope is the correlation scaled by the ratio of standard deviations: $w_1 = r\,\frac{s_y}{s_x}$.

## [derivation] Step-by-step derivation

1. Expand the loss: $L(\mathbf{w}) = (X\mathbf{w}-\mathbf{y})^\top(X\mathbf{w}-\mathbf{y}) = \mathbf{w}^\top X^\top X\mathbf{w} - 2\mathbf{y}^\top X\mathbf{w} + \mathbf{y}^\top\mathbf{y}$.
2. Differentiate using $\nabla_\mathbf{w}(\mathbf{w}^\top A\mathbf{w}) = 2A\mathbf{w}$ for symmetric $A$, and $\nabla_\mathbf{w}(\mathbf{b}^\top\mathbf{w}) = \mathbf{b}$:
$$\nabla L = 2X^\top X\mathbf{w} - 2X^\top\mathbf{y}.$$
3. Set to zero: $X^\top X\mathbf{w} = X^\top\mathbf{y}$ — the **normal equations**.
4. If $X^\top X$ is invertible (features linearly independent): $\mathbf{w}^* = (X^\top X)^{-1}X^\top\mathbf{y}$.
5. It is a minimum because the Hessian $2X^\top X$ is positive semi-definite ($\mathbf{v}^\top X^\top X\mathbf{v} = \|X\mathbf{v}\|^2 \ge 0$), so the loss is convex.

**Probabilistic view.** Assume $y_i = \mathbf{x}_i^\top\mathbf{w} + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0,\sigma^2)$ independent. The log-likelihood is $-\frac{n}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i(y_i - \mathbf{x}_i^\top\mathbf{w})^2$. Maximising it over $\mathbf{w}$ is **exactly** minimising squared error. Ridge regression is the MAP estimate under a Gaussian prior $\mathbf{w}\sim\mathcal{N}(0,\tau^2 I)$ with $\lambda = \sigma^2/\tau^2$.

## [example] Solved numerical example

Data: hours studied $x$ = (1, 2, 3, 4), exam score $y$ = (52, 58, 65, 69).

1. Means: $\bar{x} = 2.5$, $\bar{y} = 61$.
2. Deviations: $x-\bar x$ = (−1.5, −0.5, 0.5, 1.5); $y - \bar y$ = (−9, −3, 4, 8).
3. $\sum (x-\bar x)(y-\bar y) = 13.5 + 1.5 + 2 + 12 = 29$; $\sum(x-\bar x)^2 = 2.25+0.25+0.25+2.25 = 5$.
4. Slope $w_1 = 29/5 = 5.8$ points per hour; intercept $w_0 = 61 - 5.8\cdot 2.5 = 46.5$.
5. Predictions: 52.3, 58.1, 63.9, 69.7 → residuals −0.3, −0.1, 1.1, −0.7.
6. SSE = 0.09 + 0.01 + 1.21 + 0.49 = 1.8; SST = 81+9+16+64 = 170; $R^2 = 1 - 1.8/170 \approx 0.989$.

Interpretation: each extra hour of study is associated with about 5.8 more points. A student who studies 0 hours is predicted 46.5 — an extrapolation outside the data, so treat it with caution.

## [visual] Graphical representation

Picture a scatter of points and a line through them, with small vertical segments from each point to the line: those segments are the residuals, and least squares minimises the total area of the squares built on them. In feature space with two inputs, the fitted model is a tilted plane, and the residuals are vertical sticks from each point to the plane.

## [simulation] Interactive simulation

Click on the canvas to add points, drag them, and watch the least-squares line, residuals and R² update instantly. Add one extreme outlier and notice how much it pulls the line — squared error weights large misses heavily.

::viz[linear-regression]

Now increase the polynomial degree and compare training and test error — the same least-squares machinery, overfitting as complexity grows:

::viz[polynomial-fit]

## [python_full] Full program (longer)

From scratch with NumPy, checked against scikit-learn:

```python
import numpy as np

rng = np.random.default_rng(0)
n = 200
X = rng.normal(size=(n, 2))
true_w = np.array([4.0, 2.5, -1.5])            # intercept, w1, w2
y = true_w[0] + X @ true_w[1:] + rng.normal(0, 0.5, n)

# 1) Normal equation via least squares (stable)
Xb = np.column_stack([np.ones(n), X])
w_ls = np.linalg.lstsq(Xb, y, rcond=None)[0]

# 2) Gradient descent on MSE
w_gd = np.zeros(3)
lr = 0.1
for step in range(2000):
    grad = 2 / n * Xb.T @ (Xb @ w_gd - y)
    w_gd -= lr * grad

pred = Xb @ w_ls
r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
print("least squares :", np.round(w_ls, 3))
print("gradient desc.:", np.round(w_gd, 3))
print("true weights  :", true_w)
print(f"R² = {r2:.3f}")
```

With scikit-learn and a proper train/test split:

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

rng = np.random.default_rng(1)
X = rng.uniform(0, 10, size=(300, 1))
y = 3 + 2 * X[:, 0] + rng.normal(0, 2, 300)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)
model = LinearRegression().fit(X_tr, y_tr)
pred = model.predict(X_te)
print(f"intercept={model.intercept_:.2f}  slope={model.coef_[0]:.2f}")
print(f"test RMSE={mean_squared_error(y_te, pred) ** 0.5:.2f}  test R²={r2_score(y_te, pred):.3f}")
```

## [walkthrough] Code walkthrough

- `np.column_stack([np.ones(n), X])` adds the intercept column so $w_0$ is learned like any other weight.
- `np.linalg.lstsq` solves $\min\|X\mathbf{w} - \mathbf{y}\|$ with an SVD — robust even if columns are nearly collinear.
- The gradient `2/n * Xb.T @ (Xb @ w - y)` is the derivative we derived; `Xb @ w - y` is the residual vector.
- Both methods converge to the same weights (convex problem, single minimum). Gradient descent needs well-scaled features; here the features are already standard normal.
- In the scikit-learn version, metrics are computed on the **test** split. Training R² always looks optimistic.

## [usecase] Practical AI application

- **Demand and revenue forecasting** with engineered features (seasonality dummies, lags, promotions) — often a surprisingly hard baseline to beat.
- **A/B-test analysis** (CUPED, regression adjustment) to reduce variance in experiment metrics.
- **Calibration / correction layers**: fitting a linear map from a model's scores to observed outcomes.
- **Linear probes** in deep learning: train a linear regressor/classifier on frozen embeddings to measure what information a representation contains.
- **Neural networks**: the output layer of a regression network is literally linear regression on learned features.

## [mistakes] Common mistakes

- **Reporting training R².** Always evaluate on held-out data.
- **Interpreting coefficients causally.** A coefficient is an association conditional on the other features, not a causal effect.
- **Ignoring multicollinearity** when interpreting coefficients (signs can flip).
- **Extrapolating** far outside the training range.
- **Not scaling features** before Ridge/Lasso or gradient descent.
- **Forgetting non-linearity**: plot residuals vs predictions; curved patterns mean you need transformed or interaction features.
- **Letting outliers dominate**: squared loss is sensitive — consider Huber loss or MAE.
- **Inverting $X^\top X$ explicitly** — numerically unstable; use `lstsq`/QR.

## [summary] Summary and revision notes

- Model: $\hat y = X\mathbf{w}$; loss: MSE; solution: $\mathbf{w} = (X^\top X)^{-1}X^\top\mathbf{y}$ (via `lstsq`).
- Geometric meaning: orthogonal projection of $\mathbf{y}$ onto the column space of $X$.
- Probabilistic meaning: maximum likelihood under Gaussian noise; Ridge = Gaussian prior.
- Simple regression: slope = Cov(x,y)/Var(x); the line passes through $(\bar x, \bar y)$.
- Evaluate with held-out RMSE/MAE/R²; check residual plots.
- Regularise (Ridge/Lasso) when features are many or correlated.

## [research] Research-level notes

- **Gauss–Markov theorem:** under uncorrelated, homoscedastic, zero-mean errors, OLS is the **best linear unbiased estimator** (minimum variance among linear unbiased estimators). Ridge trades a little bias for lower variance and can have lower MSE.
- **High-dimensional regime ($d > n$):** infinitely many interpolating solutions; gradient descent from zero converges to the **minimum-norm** solution $X^+\mathbf{y}$. This connects to **double descent**: test error can fall again as model size grows past the interpolation threshold (Belkin et al., 2019; Hastie et al., 2022).
- **Robust regression:** Huber and quantile losses; RANSAC for gross outliers.
- **Bayesian linear regression** gives full posterior distributions over weights and predictive intervals in closed form.
- **Generalised linear models** extend the idea to other noise distributions via link functions — logistic regression (next lesson) is the Bernoulli case.
