---
slug: svm
summary: Support vector machines find the decision boundary with the widest margin between classes, and with kernels they draw nonlinear boundaries without explicitly computing high-dimensional features. Learn margins, support vectors, the soft-margin C parameter, hinge loss, the kernel trick (RBF, polynomial), gamma, scaling, and when SVMs are still the right tool.
difficulty: intermediate
minutes: 45
prerequisites: [logistic-regression, dot-product, feature-scaling]
visualizations: [logistic-regression]
next: naive-bayes
tags: [support vector machine, svm, margin, kernel trick, rbf kernel, hinge loss, support vectors, regularization]
practice:
  - q: "For a linear SVM with weight vector w = (3, 4) and bias b = −5, what is the margin width, and how is the point (1, 1) classified?"
    solution: "Margin width = 2/‖w‖ = 2/5 = 0.4. Decision value: w·x + b = 3 + 4 − 5 = 2 > 0, so class +1. Since 2 ≥ 1, the point lies outside the margin on the positive side (functional margin ≥ 1)."
  - q: "What happens to the margin and to training errors as C increases?"
    solution: "Large C penalises margin violations heavily: the model tries to classify every training point correctly, giving a narrower margin, fewer violations, and higher variance (overfitting risk). Small C allows more violations for a wider margin: smoother, more regularised, higher bias. Tune C (and gamma) with cross-validation."
  - q: "For the RBF kernel, what do very large and very small gamma do?"
    solution: "Large gamma: each support vector influences only a tiny neighbourhood → very wiggly boundary that can isolate individual points (overfitting). Small gamma: wide influence → nearly linear, smooth boundary (underfitting if too small). gamma interacts with C; search both on a log grid."
interview:
  - q: "Explain the kernel trick."
    a: "Many algorithms, including the SVM dual, use data only through dot products xᵢ·xⱼ. A kernel function K(xᵢ, xⱼ) = φ(xᵢ)·φ(xⱼ) computes the dot product in a (possibly infinite-dimensional) feature space without explicitly computing φ(x). So an SVM can learn a linear separator in that space — a nonlinear boundary in the original space — at the cost of computing kernels between points. RBF K = exp(−γ‖x−x'‖²) corresponds to an infinite-dimensional feature space; polynomial kernels to all monomials up to degree d."
  - q: "When would you use an SVM today?"
    a: "SVMs work well for small-to-medium datasets (up to tens of thousands of rows) with many features, clear margins, or nonlinear but smooth boundaries — e.g. text classification with linear SVMs on TF-IDF, bioinformatics, small image or sensor datasets, and as classifiers on top of fixed embeddings. Drawbacks: kernel SVM training scales roughly quadratically to cubically with n, needs feature scaling and tuning of C/gamma, and doesn't output calibrated probabilities natively. For large tabular data, gradient boosting usually wins; for raw images/text, deep learning."
quiz:
  - kind: mcq
    prompt: "Support vectors are:"
    options: ["All training points", "Training points on or inside the margin that determine the boundary", "The weights", "Misclassified test points"]
    answer: 1
    explanation: "Removing other points doesn't change the solution."
  - kind: numeric
    prompt: "For a linear SVM with ‖w‖ = 4, what is the margin width 2/‖w‖?"
    answer: 0.5
    tolerance: 0.001
    explanation: "Maximising the margin = minimising ‖w‖."
  - kind: mcq
    prompt: "The hinge loss for a correctly classified point with y·f(x) = 2 is:"
    options: ["0", "1", "2", "−1"]
    answer: 0
    explanation: "max(0, 1 − 2) = 0: beyond the margin, no loss."
  - kind: mcq
    prompt: "SVMs with RBF kernels require feature scaling because:"
    options: ["They use trees", "Distances in the kernel are dominated by large-scale features", "Scaling adds support vectors", "It's not required"]
    answer: 1
    explanation: "Same reason as k-NN."
---

## [overview] What is a support vector machine?

A **support vector machine (SVM)** is a classifier that finds the **maximum-margin** hyperplane separating two classes:

$$f(x) = w^\top x + b, \qquad \text{predict } \operatorname{sign}(f(x))$$

- The **margin** is the distance between the boundary and the closest points of each class: $2 / \lVert w \rVert$ between the two margin lines $f(x) = \pm 1$.
- The closest points — on or inside the margin — are the **support vectors**; they alone define the boundary.
- With **kernels**, SVMs learn nonlinear boundaries.

Variants: SVC (classification), SVR (regression with an ε-insensitive tube), one-class SVM (novelty detection), LinearSVC (fast linear).

## [why] Why this matters for AI engineers

- Strong performance on **small and medium datasets**, high-dimensional sparse data (text) and as classifiers on **embeddings**.
- The **margin** idea underlies robust classification and influenced metric learning and contrastive losses.
- The **kernel trick** is a fundamental idea: implicitly working in high-dimensional feature spaces — related to Gaussian processes and the attention-as-kernel view.
- **Hinge loss** vs logistic loss illustrates how loss functions shape models.

## [intuition] The intuition

Separate red and blue marbles on a table with a stick. Many positions work, but the safest is the one that leaves the **widest street** between the colours: a new marble near the boundary is then least likely to land on the wrong side. Only the marbles at the edge of the street matter — move any other marble and the stick stays put. Kernels are like lifting the marbles into 3D, where a flat sheet can separate colours that no straight stick could on the table.

## [technical] How it works

### Hard margin

For separable data with labels $y_i \in \{-1, +1\}$:

$$\min_{w,b} \tfrac{1}{2}\lVert w \rVert^2 \quad \text{s.t. } y_i(w^\top x_i + b) \ge 1$$

### Soft margin and hinge loss

Real data overlap. Allow violations with slack, controlled by $C$:

$$\min_{w,b} \tfrac{1}{2}\lVert w \rVert^2 + C \sum_i \max\big(0,\, 1 - y_i(w^\top x_i + b)\big)$$

The term $\max(0, 1 - y f(x))$ is the **hinge loss**: zero for points safely beyond the margin, linear for violations.

- **Large C**: few violations, narrow margin, risk of overfitting.
- **Small C**: wider margin, more violations, more regularisation.

### The kernel trick

The dual solution depends only on dot products: $f(x) = \sum_i \alpha_i y_i K(x_i, x) + b$, where only support vectors have $\alpha_i > 0$.

| Kernel | $K(x, x')$ | Notes |
|---|---|---|
| linear | $x^\top x'$ | text, high-dimensional data |
| polynomial | $(\gamma x^\top x' + r)^d$ | interactions up to degree $d$ |
| RBF (Gaussian) | $\exp(-\gamma \lVert x - x' \rVert^2)$ | default for nonlinear problems |
| sigmoid | $\tanh(\gamma x^\top x' + r)$ | rarely used |

RBF **gamma** sets each support vector's reach: large γ → local, wiggly boundaries; small γ → smooth.

### Practicalities

- **Scale features** (StandardScaler) — kernels use distances/dot products.
- **Tune C and γ** together on a log grid with cross-validation.
- **Probabilities**: `SVC(probability=True)` uses Platt scaling via internal CV (slower); or `CalibratedClassifierCV`.
- **Multi-class**: one-vs-one (SVC) or one-vs-rest (LinearSVC).
- **Scale limits**: kernel SVM training is $O(n^2)$–$O(n^3)$; for large n use LinearSVC/SGD with hinge loss, or kernel approximations (Nystroem, random Fourier features).

## [simple] A simple program to start with

An SVM draws the line that leaves the widest gap between two groups.

```python
from sklearn.svm import SVC

points = [[1, 1], [2, 1], [1, 2], [6, 6], [7, 6], [6, 7]]
colours = ["red", "red", "red", "blue", "blue", "blue"]

model = SVC(kernel="linear")
model.fit(points, colours)

print("Point (2, 2):", model.predict([[2, 2]])[0])
print("Point (5, 6):", model.predict([[5, 6]])[0])
print("Points next to the gap:", model.support_vectors_.tolist())
```

```output
Point (2, 2): red
Point (5, 6): blue
Points next to the gap: [[6.0, 6.0], [2.0, 1.0], [1.0, 2.0]]
```

**What it does:** Imagine a road between the red and the blue points, as wide as possible. The points at the edge of the road are the **support vectors**.

## [example] Worked example: margin and hinge loss by hand

A linear SVM has $w = (3, 4)$, $b = -5$. $\lVert w \rVert = 5$, margin width $= 2/5 = 0.4$.

| Point | Label | $f(x) = 3x_1 + 4x_2 - 5$ | $y f(x)$ | Hinge loss | Status |
|---|---|---|---|---|---|
| (1, 1) | +1 | 2 | 2 | 0 | correct, outside margin |
| (1, 0.5) | +1 | 0 | 0 | 1 | on the boundary |
| (0.5, 0.5) | −1 | −1.5 | 1.5 | 0 | correct, outside margin |
| (1, 0.75) | −1 | 1 | −1 | 2 | misclassified |

Only points with $y f(x) \le 1$ (rows 2 and 4 here) influence the solution — they're the support vectors.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_circles, make_classification
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

# Worked example: decision values and hinge loss
w, b = np.array([3.0, 4.0]), -5.0
pts = np.array([[1, 1], [1, 0.5], [0.5, 0.5], [1, 0.75]])
ys = np.array([1, 1, -1, -1])
f = pts @ w + b
print("margin width:", 2 / np.linalg.norm(w))
print("f(x):", f, "| y*f(x):", ys * f, "| hinge:", np.maximum(0, 1 - ys * f))

# A linear SVM: support vectors and the effect of C
X, y = make_classification(n_samples=300, n_features=2, n_redundant=0, n_informative=2,
                           n_clusters_per_class=1, class_sep=1.2, random_state=3)
for C in [0.01, 1, 100]:
    m = make_pipeline(StandardScaler(), SVC(kernel="linear", C=C)).fit(X, y)
    svc = m[-1]
    print(f"C={C:<5}: margin width {2 / np.linalg.norm(svc.coef_):.3f}, support vectors {svc.n_support_.sum():3d}, "
          f"train acc {m.score(X, y):.3f}")

# Nonlinear data: linear kernel fails, RBF succeeds
Xc, yc = make_circles(n_samples=500, factor=0.4, noise=0.1, random_state=0)
for name, model in [("linear", SVC(kernel="linear")), ("poly d=2", SVC(kernel="poly", degree=2)), ("rbf", SVC(kernel="rbf"))]:
    acc = cross_val_score(make_pipeline(StandardScaler(), model), Xc, yc, cv=5).mean()
    print(f"circles, {name:8s} kernel: CV accuracy {acc:.3f}")

# The kernel trick: polynomial kernel equals a dot product of explicit features
a, c = np.array([1.0, 2.0]), np.array([3.0, 0.5])
phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
print(f"\n(a.c)^2 = {(a @ c) ** 2:.2f}  vs  phi(a).phi(c) = {phi(a) @ phi(c):.2f}  (same, without building phi)")

# Tuning C and gamma jointly
grid = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                    {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.01, 0.1, 1, 10]}, cv=5).fit(Xc, yc)
print("best params:", grid.best_params_, "CV accuracy", round(grid.best_score_, 3))
for g in [0.01, 1, 100]:
    acc = cross_val_score(make_pipeline(StandardScaler(), SVC(gamma=g, C=10)), Xc, yc, cv=5).mean()
    n_sv = make_pipeline(StandardScaler(), SVC(gamma=g, C=10)).fit(Xc, yc)[-1].n_support_.sum()
    print(f"gamma={g:<5}: CV accuracy {acc:.3f}, support vectors {n_sv}")

# Scaling matters
Xs, ys2 = make_classification(n_samples=600, n_features=10, n_informative=5, random_state=0)
Xs[:, 0] *= 1000
print(f"\nRBF SVM unscaled {cross_val_score(SVC(), Xs, ys2, cv=5).mean():.3f} vs scaled "
      f"{cross_val_score(make_pipeline(StandardScaler(), SVC()), Xs, ys2, cv=5).mean():.3f}")
lin = cross_val_score(make_pipeline(StandardScaler(), LinearSVC(C=1.0)), Xs, ys2, cv=5).mean()
print(f"LinearSVC (fast, scales to large n): {lin:.3f}")
```

## [mistakes] Common mistakes

- **Forgetting to scale features.**
- **Tuning C or gamma alone** — they interact; search both on log scales.
- **Using kernel SVMs on very large datasets** (hundreds of thousands of rows) — use linear SVMs, kernel approximations or boosting.
- **Treating decision-function values as probabilities.**
- **Defaulting to RBF on sparse text** where a linear SVM is faster and as accurate.

## [summary] Key takeaways

- SVMs maximise the margin $2/\lVert w \rVert$; support vectors alone define the boundary.
- Soft margins use hinge loss; C trades margin width against violations.
- Kernels (RBF, polynomial) give nonlinear boundaries via dot products in implicit feature spaces; gamma controls locality.
- Scale features, tune C and γ together, and prefer SVMs for small/medium or high-dimensional data.
