---
slug: orthogonality
summary: Orthogonal vectors are perpendicular — their dot product is zero. Orthogonality gives clean projections, stable computations and independent features, and appears in PCA, least squares, QR decomposition and weight initialisation.
difficulty: intermediate
minutes: 35
prerequisites: [dot-product, basis-vector-spaces]
visualizations: [dot-product]
next: dot-product
tags: [linear algebra, orthogonal, projection, orthonormal, gram-schmidt, qr]
practice:
  - q: "Are (2, −1, 3) and (1, 5, 1) orthogonal?"
    solution: "Dot product = 2·1 + (−1)·5 + 3·1 = 2 − 5 + 3 = 0. Yes, they are orthogonal."
  - q: "Project b = (3, 4) onto a = (1, 0) and onto u = (1, 1). Give each projection and the remaining (orthogonal) part."
    solution: "Onto a: (b·a / a·a)·a = 3·(1, 0) = (3, 0); remainder (0, 4). Onto u: (7/2)·(1, 1) = (3.5, 3.5); remainder (−0.5, 0.5), which is perpendicular to u since −0.5 + 0.5 = 0."
  - q: "Apply Gram–Schmidt to v1 = (1, 1, 0), v2 = (1, 0, 1)."
    solution: "q1 = v1/|v1| = (1, 1, 0)/√2. w2 = v2 − (v2·q1)q1 = (1, 0, 1) − (1/√2)(1, 1, 0)/√2 = (1, 0, 1) − (0.5, 0.5, 0) = (0.5, −0.5, 1). q2 = w2/|w2| = (0.5, −0.5, 1)/√1.5 ≈ (0.408, −0.408, 0.816)."
interview:
  - q: "What is an orthogonal matrix and why is it useful?"
    a: "A square matrix Q with orthonormal columns, so QᵀQ = I and Q⁻¹ = Qᵀ. It represents a rotation or reflection: it preserves lengths, angles and dot products, and its determinant is ±1. That makes it numerically stable (condition number 1) and cheap to invert. Uses: QR decomposition for least squares, PCA/SVD bases, and orthogonal initialisation of RNN/deep network weights so signals neither explode nor vanish early in training."
  - q: "How does orthogonality explain least squares?"
    a: "Least squares finds the point Xw in the column space of X closest to y. At the optimum, the residual y − Xw is orthogonal to every column of X: Xᵀ(y − Xw) = 0, which gives the normal equations XᵀXw = Xᵀy. Geometrically, the prediction is the orthogonal projection of y onto the column space."
quiz:
  - kind: mcq
    prompt: "Two non-zero vectors are orthogonal when their dot product is:"
    options: ["1", "0", "−1", "Equal to their lengths multiplied"]
    answer: 1
    explanation: "cos 90° = 0."
  - kind: mcq
    prompt: "For an orthogonal matrix Q, Q⁻¹ equals:"
    options: ["Q", "Qᵀ", "−Q", "I"]
    answer: 1
    explanation: "QᵀQ = I."
  - kind: numeric
    prompt: "Project (4, 2) onto the x-axis direction (1, 0). What is the length of the projection?"
    answer: 4
    tolerance: 0
    explanation: "(4·1 + 2·0)/1 = 4."
  - kind: mcq
    prompt: "In least squares, the residual y − Xŵ is:"
    options: ["Parallel to y", "Orthogonal to the columns of X", "Always zero", "Equal to ŵ"]
    answer: 1
    explanation: "Xᵀ(y − Xŵ) = 0."
---

## [overview] What is orthogonality?

Two vectors are **orthogonal** (perpendicular) when their dot product is zero:

$$\mathbf{a}\perp\mathbf{b} \iff \mathbf{a}\cdot\mathbf{b} = 0$$

A set of vectors is **orthonormal** if they are pairwise orthogonal **and** each has length 1. A square matrix whose columns are orthonormal is an **orthogonal matrix** $\mathbf{Q}$, satisfying $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$.

The **projection** of $\mathbf{b}$ onto $\mathbf{a}$ is the "shadow" of $\mathbf{b}$ on the line through $\mathbf{a}$:

$$\text{proj}_{\mathbf{a}}\mathbf{b} = \frac{\mathbf{a}\cdot\mathbf{b}}{\mathbf{a}\cdot\mathbf{a}}\,\mathbf{a}$$

## [why] Why this matters for AI engineers

- **PCA** produces orthogonal directions, so the new features are uncorrelated.
- **Least squares** is an orthogonal projection of the targets onto the space spanned by the features.
- **Numerical stability**: orthogonal matrices never amplify errors, which is why QR and SVD are preferred over naive methods.
- **Weight initialisation**: orthogonal initialisation keeps signal norms stable through deep and recurrent networks.
- **Embeddings**: orthogonal (dot product 0) embeddings have cosine similarity 0, i.e. "unrelated".

## [intuition] The intuition

Perpendicular directions don't interfere with each other. Moving east doesn't change how far north you are. That's why orthogonal coordinates are so convenient: you can measure each one separately.

A projection answers "how much of b points along a?" Shine a light straight down onto the line through a; the shadow of b is its projection. What's left over, $\mathbf{b} - \text{proj}_{\mathbf{a}}\mathbf{b}$, is perpendicular to a.

::viz[dot-product]

Drag the vectors in the simulation: when they are perpendicular, the dot product and the projection both become zero.

## [technical] How it works

### Orthogonal matrices

$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$, so $\mathbf{Q}^{-1} = \mathbf{Q}^\top$. They preserve lengths and angles:

$$\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|, \qquad (\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}\cdot\mathbf{y}$$

Their determinant is ±1 (rotation or reflection), and their condition number is 1, the best possible.

### Projection onto a subspace

To project $\mathbf{y}$ onto the column space of $\mathbf{X}$:

$$\hat{\mathbf{y}} = \mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y} = \mathbf{P}\mathbf{y}$$

$\mathbf{P}$ is the projection ("hat") matrix; it satisfies $\mathbf{P}^2 = \mathbf{P}$. The residual $\mathbf{y} - \hat{\mathbf{y}}$ is orthogonal to every column of $\mathbf{X}$. This is exactly linear regression.

If $\mathbf{Q}$ has orthonormal columns, the formula simplifies to $\hat{\mathbf{y}} = \mathbf{Q}\mathbf{Q}^\top\mathbf{y}$.

### Gram–Schmidt and QR

Gram–Schmidt turns any independent vectors into an orthonormal set: take each vector, subtract its projections onto the ones already processed, then normalise. Written as matrices this is the **QR decomposition** $\mathbf{A} = \mathbf{Q}\mathbf{R}$ ($\mathbf{Q}$ orthonormal, $\mathbf{R}$ upper triangular). Solving least squares via QR ($\mathbf{R}\mathbf{w} = \mathbf{Q}^\top\mathbf{y}$) is more stable than forming $\mathbf{X}^\top\mathbf{X}$.

### Orthogonal vs uncorrelated

For **centred** data vectors, orthogonality is the same as zero correlation: the covariance is proportional to the dot product.

## [simple] A simple program to start with

Two vectors are orthogonal (at a right angle) when their dot product is 0.

```python
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]

east = [1, 0]
north = [0, 1]
north_east = [1, 1]

print("east and north:", dot(east, north))
print("east and north-east:", dot(east, north_east))
```

```output
east and north: 0
east and north-east: 1
```

**What it does:** East and north form a right angle, so the answer is 0. East and north-east partly point the same way, so the answer is not 0.

## [example] Worked example: regression as projection

Fit $y = w x$ (no intercept) to points $x = (1, 2, 3)$, $y = (2, 3, 7)$.

1. Projection coefficient: $w = \frac{\mathbf{x}\cdot\mathbf{y}}{\mathbf{x}\cdot\mathbf{x}} = \frac{2 + 6 + 21}{1 + 4 + 9} = \frac{29}{14} \approx 2.071$.
2. Prediction: $\hat{\mathbf{y}} = 2.071\,(1, 2, 3) = (2.071, 4.143, 6.214)$.
3. Residual: $\mathbf{r} = (-0.071, -1.143, 0.786)$.
4. Check orthogonality: $\mathbf{r}\cdot\mathbf{x} = -0.071 - 2.286 + 2.357 = 0$ ✓.

The least-squares fit is exactly the projection that leaves a perpendicular residual.

## [python_full] Full program (longer)

```python
import numpy as np

a, b = np.array([2, -1, 3]), np.array([1, 5, 1])
print("a . b =", a @ b, "-> orthogonal" if a @ b == 0 else "")

def project(b, a):
    return (a @ b) / (a @ a) * a

b = np.array([3.0, 4.0])
u = np.array([1.0, 1.0])
p = project(b, u)
print("projection:", p, " remainder:", b - p, " remainder . u =", (b - p) @ u)

def gram_schmidt(V):
    Q = []
    for v in V.T:
        w = v - sum((q @ v) * q for q in Q)
        Q.append(w / np.linalg.norm(w))
    return np.column_stack(Q)

V = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])   # columns (1,1,0), (1,0,1)
Q = gram_schmidt(V)
print("Q:\n", Q.round(3))
print("Q^T Q = I ?", np.allclose(Q.T @ Q, np.eye(2)))

# Orthogonal matrices preserve length
Qr, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(4, 4)))
x = np.array([1.0, 2.0, 3.0, 4.0])
print("|x| =", np.linalg.norm(x).round(4), " |Qx| =", np.linalg.norm(Qr @ x).round(4))

# Regression as projection: residual is orthogonal to the features
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 3.0, 7.0])
w = (x @ y) / (x @ x)
r = y - w * x
print("w =", round(w, 4), " residual . x =", round(r @ x, 10))
```

## [mistakes] Common mistakes

- **Calling a matrix orthogonal when its columns are only orthogonal, not unit length.** Then $\mathbf{Q}^\top\mathbf{Q}$ is diagonal, not $\mathbf{I}$.
- **Using classical Gram–Schmidt on nearly dependent vectors.** It loses orthogonality numerically; use `np.linalg.qr` (Householder) instead.
- **Equating orthogonal with uncorrelated for uncentred data.** The equivalence needs centred vectors.
- **Forgetting to divide by $\mathbf{a}\cdot\mathbf{a}$** when projecting onto a non-unit vector.

## [summary] Key takeaways

- Orthogonal ⇔ dot product 0; orthonormal adds unit length.
- Orthogonal matrices satisfy $\mathbf{Q}^{-1} = \mathbf{Q}^\top$ and preserve lengths and angles.
- Projections split a vector into a part along a subspace and a perpendicular remainder; least squares is a projection.
- Gram–Schmidt/QR build orthonormal bases and give stable least-squares solutions.
