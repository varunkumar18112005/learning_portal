---
slug: feature-scaling
summary: Normalization and standardization put features on comparable scales so distance-based models, regularization and gradient descent behave well. Learn standardization, min-max, robust scaling, max-abs, unit-norm and quantile transforms — which models need them, and why scalers must be fit on training data only.
difficulty: beginner
minutes: 30
prerequisites: [data-preprocessing, gradient-descent]
visualizations: [knn, gradient-descent]
next: data-pipelines
tags: [feature scaling, standardization, normalization, min-max, robust scaler, z-score, l2 normalization]
practice:
  - q: "Standardize the values 2, 4, 6, 8 (use the population standard deviation)."
    solution: "Mean = 5; deviations −3, −1, 1, 3; variance = (9+1+1+9)/4 = 5; σ = √5 ≈ 2.236. z = −1.342, −0.447, 0.447, 1.342."
  - q: "k-NN on [income in dollars, age in years] performs poorly. Why, and how do you fix it?"
    solution: "Euclidean distance is dominated by income (differences of thousands) while age (differences of tens) barely matters, so neighbours are effectively chosen by income alone. Scale both features (StandardScaler or RobustScaler) so each contributes comparably, fitted on training data inside a pipeline."
  - q: "Min-max scale 10, 20, 30, 1000 to [0, 1]. What problem do you see and what would you use instead?"
    solution: "(x − 10)/(1000 − 10): 0, 0.0101, 0.0202, 1. The outlier squashes the normal values into a tiny range. Use RobustScaler (median/IQR), clip outliers first, or apply a log transform before scaling."
interview:
  - q: "Normalization vs standardization — what's the difference?"
    a: "Standardization (z-score) rescales each feature to mean 0 and standard deviation 1: (x − μ)/σ; unbounded and less sensitive to outliers than min-max, the default for most models. Min-max normalization rescales to a fixed range, usually [0, 1]: (x − min)/(max − min); useful when bounded inputs are required (image pixels, some neural net inputs) but very sensitive to outliers. 'Normalization' also sometimes means scaling each sample (row) to unit norm, as with TF-IDF vectors and embeddings before cosine similarity."
  - q: "Why does feature scaling speed up gradient descent?"
    a: "With features on very different scales, the loss surface becomes an elongated valley: the gradient is steep in the direction of large-scale features and shallow for small-scale ones. A single learning rate is either too large for the steep direction (oscillation/divergence) or too small for the shallow one (slow progress). Scaling makes the surface more round (better conditioned), so gradient descent converges in far fewer steps."
quiz:
  - kind: mcq
    prompt: "Which model is LEAST affected by feature scaling?"
    options: ["k-NN", "SVM with RBF kernel", "Random forest", "Logistic regression with L2 penalty"]
    answer: 2
    explanation: "Tree splits depend only on value order within a feature."
  - kind: numeric
    prompt: "A feature has mean 50 and standard deviation 10. What is the standardized value of 75?"
    answer: 2.5
    tolerance: 0.001
    explanation: "(75 − 50) / 10."
  - kind: mcq
    prompt: "RobustScaler uses:"
    options: ["Mean and standard deviation", "Median and interquartile range", "Min and max", "L2 norm"]
    answer: 1
    explanation: "Outliers barely affect the median and IQR."
  - kind: mcq
    prompt: "Before computing cosine similarity between embeddings, a common step is:"
    options: ["Min-max scaling each column", "L2-normalizing each vector (row)", "One-hot encoding", "Log transform"]
    answer: 1
    explanation: "Then the dot product equals cosine similarity."
---

## [overview] What is feature scaling?

**Feature scaling** transforms numeric features to comparable ranges. Main methods:

| Method | Formula | Result | Notes |
|---|---|---|---|
| **Standardization** (z-score) | $(x - \mu)/\sigma$ | mean 0, SD 1 | default choice |
| **Min-max normalization** | $(x - \min)/(\max - \min)$ | [0, 1] | outlier-sensitive |
| **Robust scaling** | $(x - \text{median})/\text{IQR}$ | median 0 | robust to outliers |
| **Max-abs scaling** | $x / \max|x|$ | [−1, 1] | keeps sparsity (zeros stay zero) |
| **Unit-norm (row) normalization** | $\mathbf{x} / \lVert \mathbf{x} \rVert_2$ | each sample has length 1 | text vectors, embeddings |
| **Quantile / power transforms** | rank-based or Box-Cox/Yeo-Johnson | uniform or normal-like | also fix skew |

## [why] Why this matters for AI engineers

- **Distance-based models** (k-NN, k-means, SVM with RBF kernel) and **PCA** are dominated by large-scale features without scaling.
- **Regularization** (L1/L2) penalizes coefficients — unscaled features get unfairly different penalties.
- **Gradient descent** converges much faster on scaled features; **neural networks** train poorly with unscaled inputs.
- **Embedding similarity** relies on unit-normalized vectors.
- Scaling is a **learned transformation**: it's a classic source of leakage and training/serving skew.

## [intuition] The intuition

Comparing a house's price in dollars (hundreds of thousands) and its number of bedrooms (1–5) is like measuring one in millimetres and the other in kilometres — any "distance" is decided by the bigger numbers. Scaling puts every feature into the same units ("how many standard deviations from typical?") so each gets a fair say.

## [technical] How it works

### Which models need scaling?

| Needs scaling | Doesn't |
|---|---|
| k-NN, k-means, SVM, PCA, LDA | decision trees, random forests |
| linear/logistic regression with regularization | gradient boosting (XGBoost, LightGBM, HistGB) |
| neural networks, gradient descent methods | naive Bayes (mostly) |

### Fit on training data only

```pysnippet
scaler = StandardScaler().fit(X_train)       # learns mean_ and scale_
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)          # uses TRAINING statistics
```

In cross-validation, put the scaler in a `Pipeline`. Save the fitted scaler with the model; production inputs must use the same statistics.

### Choosing a scaler

- Roughly symmetric data → `StandardScaler`.
- Outliers → `RobustScaler` (or clip/log first).
- Bounded inputs required (pixels, some activations) → `MinMaxScaler` (images: divide by 255, then often standardize with dataset mean/std per channel).
- Sparse data (TF-IDF, one-hot) → `MaxAbsScaler` or no centering (centering destroys sparsity).
- Skewed data → `PowerTransformer` / log, then scale.
- Vectors compared by cosine → L2 row normalization.

### Scaling and interpretation

Standardized coefficients in linear models are comparable: "+1 SD in feature j changes the log-odds by w_j". Remember to transform new data identically and to invert scaling for targets you scaled.

### Batch normalization and layer normalization

Inside neural networks, normalization layers standardize activations during training (BatchNorm over the batch, LayerNorm over features — used in transformers). They complement, not replace, input scaling.

## [simple] A simple program to start with

Scaling puts all the columns on the same range.

```python
ages = [20, 40, 60]
salaries = [20000, 50000, 80000]

def scale(numbers):
    smallest = min(numbers)
    largest = max(numbers)
    return [(n - smallest) / (largest - smallest) for n in numbers]

print("Ages:", scale(ages))
print("Salaries:", scale(salaries))
```

```output
Ages: [0.0, 0.5, 1.0]
Salaries: [0.0, 0.5, 1.0]
```

**What it does:** The smallest value becomes 0 and the largest becomes 1. Without this, a model may think that salary matters more only because its numbers are bigger.

## [example] Worked example: k-NN with and without scaling

Customers described by `income` (20,000–150,000) and `age` (18–80); target: buys premium product, which depends mostly on age.

- Unscaled k-NN (k = 15): distance ≈ income difference; age is ignored → accuracy about 0.52 (no better than chance).
- Standardized: both features contribute → accuracy 0.86.
- Plain gradient descent on logistic regression: unscaled features didn't converge in 20,000 iterations (the learning rate had to be tiny to avoid divergence); standardized features converged in about 200.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, Normalizer, RobustScaler, StandardScaler

x = np.array([[2.0], [4.0], [6.0], [8.0]])
print("standardized 2,4,6,8:", StandardScaler().fit_transform(x).ravel().round(3))
outl = np.array([[10.0], [20.0], [30.0], [1000.0]])
for s in (MinMaxScaler(), StandardScaler(), RobustScaler(), MaxAbsScaler()):
    print(f"{type(s).__name__:14s}", s.fit_transform(outl).ravel().round(3))

# k-NN with features on very different scales
rng = np.random.default_rng(0)
n = 1500
income = rng.uniform(20_000, 150_000, n)
age = rng.uniform(18, 80, n)
y = (rng.random(n) < 1 / (1 + np.exp(-(age - 45) / 6))).astype(int)      # depends on age only
X = np.column_stack([income, age])
for name, model in [("k-NN unscaled", KNeighborsClassifier(15)),
                    ("k-NN standardized", make_pipeline(StandardScaler(), KNeighborsClassifier(15)))]:
    print(f"{name:18s} CV accuracy {cross_val_score(model, X, y, cv=5).mean():.3f}")

# Gradient descent convergence: plain batch GD on logistic loss, same learning rate
def gd_iterations(Xd, yd, lr=0.1, tol=1e-4, max_iter=20000):
    Xb = np.column_stack([np.ones(len(Xd)), Xd])
    w = np.zeros(Xb.shape[1])
    for i in range(1, max_iter + 1):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        grad = Xb.T @ (p - yd) / len(yd)
        w -= lr * grad
        if np.linalg.norm(grad) < tol:
            return i
    return f">{max_iter} (not converged)"
X_small = np.column_stack([income / 1000, age])          # income in thousands: still very different scales
print("\nGD iterations, unscaled (income in $k, age):", gd_iterations(X_small, y, lr=1e-4))
print("GD iterations, standardized:              ", gd_iterations(StandardScaler().fit_transform(X), y, lr=1.0))

# Leakage-free usage: the scaler is fit inside each CV fold
pipe = make_pipeline(StandardScaler(), LogisticRegression())
print("\npipeline CV accuracy:", cross_val_score(pipe, X, y, cv=5).mean().round(3))
pipe.fit(X, y)
print("learned means:", pipe[0].mean_.round(1), "scales:", pipe[0].scale_.round(1))

# Row-wise L2 normalization: dot product becomes cosine similarity
emb = np.array([[3.0, 4.0], [6.0, 8.0], [4.0, -3.0]])
unit = Normalizer().fit_transform(emb)
print("\nunit vectors:\n", unit, "\ncosine(0,1) =", unit[0] @ unit[1], " cosine(0,2) =", unit[0] @ unit[2])
```

## [mistakes] Common mistakes

- **Fitting the scaler on all data** (or on test data) — leakage.
- **Re-fitting the scaler on production data** instead of reusing the training scaler.
- **Min-max scaling with outliers.**
- **Centering sparse matrices**, turning them dense and blowing up memory.
- **Scaling the target and forgetting to invert predictions.**
- **Scaling for tree models** expecting improvements (harmless, but no gain) — and forgetting it for k-NN/SVM/neural nets.

## [summary] Key takeaways

- Standardize by default; use robust scaling with outliers, min-max for bounded inputs, max-abs for sparse data, L2 row normalization for cosine similarity.
- Distance-based, regularized and gradient-trained models need scaling; tree ensembles don't.
- Scaling makes gradient descent converge much faster by improving conditioning.
- Fit scalers on training data only, inside pipelines, and ship them with the model.
