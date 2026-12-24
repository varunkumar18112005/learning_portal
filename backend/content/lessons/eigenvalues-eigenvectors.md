---
slug: eigenvalues-eigenvectors
summary: Eigenvectors are the special directions a matrix only stretches, never turns; eigenvalues are the stretch factors. They power PCA, PageRank, stability analysis and the study of how gradients grow or vanish.
difficulty: intermediate
minutes: 45
prerequisites: [matrix-multiplication, determinants]
visualizations: [vector-transform, pca]
next: svd
tags: [linear algebra, eigenvalues, eigenvectors, eigendecomposition, pca, spectral]
practice:
  - q: "Find the eigenvalues and eigenvectors of A = [[2, 1], [1, 2]]."
    solution: "det(A − λI) = (2 − λ)² − 1 = 0 → λ = 3 or λ = 1. For λ = 3: (A − 3I)v = 0 → −v1 + v2 = 0 → v = (1, 1). For λ = 1: v1 + v2 = 0 → v = (1, −1)."
  - q: "A = [[3, 0], [0, 0.5]]. What happens to the vector (1, 1) after applying A ten times?"
    solution: "A is diagonal with eigenvalues 3 and 0.5 along the axes. A¹⁰(1, 1) = (3¹⁰, 0.5¹⁰) ≈ (59049, 0.00098). The direction with |λ| > 1 explodes, the one with |λ| < 1 vanishes: the same mechanism behind exploding/vanishing gradients in RNNs."
  - q: "Check that the trace equals the sum of eigenvalues and the determinant equals their product for A = [[4, 1], [2, 3]]."
    solution: "Characteristic polynomial λ² − 7λ + 10 = 0 → λ = 5, 2. Trace = 4 + 3 = 7 = 5 + 2 ✓. det = 12 − 2 = 10 = 5·2 ✓."
interview:
  - q: "Explain eigenvalues and eigenvectors intuitively and give two ML uses."
    a: "An eigenvector v of A is a direction that A maps onto itself, only scaled: Av = λv, where λ is the eigenvalue. Uses: (1) PCA — the eigenvectors of the covariance matrix are the principal directions and the eigenvalues are the variances along them. (2) Training dynamics — the eigenvalues of the Hessian describe curvature, setting the maximum stable learning rate (≈ 2/λ_max), and the eigenvalues of recurrent weight matrices determine whether gradients explode (|λ| > 1) or vanish (|λ| < 1). Also PageRank and spectral clustering."
  - q: "Why are eigenvectors of a symmetric matrix special?"
    a: "By the spectral theorem, a real symmetric matrix has real eigenvalues and orthogonal eigenvectors, so it can be written A = QΛQᵀ with orthogonal Q. Covariance matrices and Hessians are symmetric, which is why PCA directions are perpendicular and why the decomposition is numerically stable (use np.linalg.eigh)."
quiz:
  - kind: mcq
    prompt: "v is an eigenvector of A if:"
    options: ["Av = 0", "Av = λv for some scalar λ", "Av is perpendicular to v", "|Av| = 1"]
    answer: 1
    explanation: "The direction is preserved; only the length (and possibly sign) changes."
  - kind: numeric
    prompt: "What is the largest eigenvalue of [[2, 1], [1, 2]]?"
    answer: 3
    tolerance: 0
    explanation: "(2 − λ)² = 1 → λ = 3 or 1."
  - kind: mcq
    prompt: "The eigenvalues of a diagonal matrix are:"
    options: ["All 1", "Its diagonal entries", "Its row sums", "Zero"]
    answer: 1
    explanation: "Each axis direction is scaled by the corresponding diagonal entry."
  - kind: numeric
    prompt: "A 2×2 matrix has trace 7 and determinant 12. What is its larger eigenvalue?"
    answer: 4
    tolerance: 0
    explanation: "λ² − 7λ + 12 = 0 → λ = 4, 3."
  - kind: mcq
    prompt: "In PCA, the first principal component is:"
    options: ["The eigenvector of the covariance matrix with the largest eigenvalue", "The mean of the data", "The smallest eigenvalue", "A random direction"]
    answer: 0
    explanation: "It's the direction of greatest variance."
---

## [overview] What are eigenvalues and eigenvectors?

Most vectors change direction when you multiply them by a matrix. A few special ones don't: the matrix only stretches, shrinks or flips them. Those are **eigenvectors**, and the stretch factor is the **eigenvalue**:

$$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}, \qquad \mathbf{v} \neq \mathbf{0}$$

- $\lambda = 2$: the eigenvector is doubled in length.
- $\lambda = 0.5$: halved.
- $\lambda = -1$: flipped to point the opposite way.
- $\lambda = 0$: squashed to zero (the matrix is singular).

## [why] Why this matters for AI engineers

- **PCA**: principal components are eigenvectors of the covariance matrix; eigenvalues tell how much variance each component explains.
- **Training stability**: eigenvalues of the loss Hessian measure curvature. Gradient descent is stable only if the learning rate is below about $2/\lambda_{\max}$.
- **Exploding and vanishing gradients**: repeatedly multiplying by a recurrent weight matrix amplifies directions with $|\lambda| > 1$ and kills those with $|\lambda| < 1$.
- **Graphs**: PageRank is the top eigenvector of a link matrix; spectral clustering uses eigenvectors of a graph Laplacian.

## [intuition] The intuition

Imagine stretching a rubber sheet with a grid drawn on it. Most arrows drawn on the sheet get rotated a little as the sheet stretches. But along certain lines, the arrows stay on the same line and just get longer or shorter. Those lines are the eigen-directions.

Repeating a transformation many times makes this vivid: any starting vector gradually lines up with the eigenvector that has the largest $|\lambda|$, because that component grows fastest. That's how "power iteration" finds the top eigenvector, and how Google's PageRank works.

::viz[vector-transform]

The simulation draws the eigenvectors of your matrix. Notice that vectors on those lines stay on them after the transformation.

## [technical] How it works

### Finding eigenvalues

$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ means $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ has a non-zero solution, which requires the matrix to be singular:

$$\det(\mathbf{A} - \lambda\mathbf{I}) = 0$$

This **characteristic polynomial** has degree n, so an $n\times n$ matrix has n eigenvalues (possibly repeated or complex). For each $\lambda$, solve $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$ to get its eigenvector(s).

For 2×2: $\lambda^2 - \text{tr}(\mathbf{A})\lambda + \det(\mathbf{A}) = 0$.

### Useful facts

- $\sum\lambda_i = \text{trace}(\mathbf{A})$ and $\prod\lambda_i = \det(\mathbf{A})$.
- Triangular or diagonal matrix: eigenvalues are the diagonal entries.
- $\mathbf{A}^k$ has eigenvalues $\lambda^k$ with the same eigenvectors.
- Rotations (other than 0° and 180°) have no real eigenvectors: every direction turns.

### Eigendecomposition

If $\mathbf{A}$ has n independent eigenvectors, collect them in $\mathbf{V}$ and the eigenvalues in a diagonal $\boldsymbol\Lambda$:

$$\mathbf{A} = \mathbf{V}\boldsymbol\Lambda\mathbf{V}^{-1}$$

Then $\mathbf{A}^k = \mathbf{V}\boldsymbol\Lambda^k\mathbf{V}^{-1}$: powers become trivial.

### Symmetric matrices (the spectral theorem)

If $\mathbf{A} = \mathbf{A}^\top$ (covariances, Hessians, kernel matrices), then all eigenvalues are real, eigenvectors are orthogonal, and $\mathbf{A} = \mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$ with $\mathbf{Q}$ orthogonal. If additionally all $\lambda \ge 0$, the matrix is **positive semi-definite**; every covariance matrix is.

::viz[pca]

In PCA, the arrows shown are the eigenvectors of the data's covariance matrix, scaled by the square roots of their eigenvalues.

## [simple] A simple program to start with

An eigenvector keeps its direction when the matrix multiplies it. It only gets longer or shorter.

```python
import numpy as np

matrix = np.array([[2, 0], [0, 3]])
vector = np.array([0, 1])

result = matrix @ vector
print("Before:", vector)
print("After:", result)
```

```output
Before: [0 1]
After: [0 3]
```

**What it does:** The vector still points up; it is only 3 times longer. So `[0, 1]` is an **eigenvector**, and 3 is its **eigenvalue**.

## [example] Worked example

$\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}$

1. Characteristic polynomial: $(2 - \lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 3)(\lambda - 1)$. So $\lambda_1 = 3$, $\lambda_2 = 1$.
2. $\lambda = 3$: $\begin{bmatrix} -1 & 1 \\ 1 & -1 \end{bmatrix}\mathbf{v} = 0 \Rightarrow \mathbf{v}_1 = (1, 1)$.
3. $\lambda = 1$: $\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}\mathbf{v} = 0 \Rightarrow \mathbf{v}_2 = (1, -1)$.
4. Check: $\mathbf{A}(1, 1) = (3, 3) = 3(1, 1)$ ✓. The eigenvectors are perpendicular, as expected for a symmetric matrix.
5. Trace 4 = 3 + 1 ✓; determinant 3 = 3 × 1 ✓.

Interpretation: A stretches space by 3 along the diagonal $y = x$ and leaves the anti-diagonal unchanged.

## [python_full] Full program (longer)

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
vals, vecs = np.linalg.eigh(A)        # eigh: for symmetric matrices (sorted ascending)
print("eigenvalues:", vals)
print("eigenvectors (columns):\n", vecs.round(4))
for lam, v in zip(vals, vecs.T):
    print(f"A v = {A @ v}, lambda v = {lam * v}")

# Reconstruct A = Q Λ Q^T
print("Q Λ Q^T == A:", np.allclose(vecs @ np.diag(vals) @ vecs.T, A))

# Power iteration: repeated multiplication finds the top eigenvector
x = np.array([1.0, 0.0])
for _ in range(25):
    x = A @ x
    x /= np.linalg.norm(x)
print("power iteration direction:", x.round(4), " Rayleigh quotient:", round(x @ A @ x, 4))

# Exploding / vanishing: repeated multiplication by a diagonal matrix
D = np.diag([1.5, 0.5])
v = np.array([1.0, 1.0])
for step in (1, 10, 30):
    print(step, np.linalg.matrix_power(D, step) @ v)

# PCA via eigendecomposition of the covariance matrix
rng = np.random.default_rng(0)
X = rng.normal(size=(500, 2)) @ np.array([[3.0, 0.0], [1.5, 0.5]])
C = np.cov(X, rowvar=False)
lam, Q = np.linalg.eigh(C)
print("explained variance ratio:", (lam[::-1] / lam.sum()).round(3))
```

## [mistakes] Common mistakes

- **Using `eig` on symmetric matrices.** Use `eigh`: it's faster, guarantees real results and orthonormal eigenvectors.
- **Forgetting eigenvectors are only defined up to scale (and sign).** Different libraries may return $-\mathbf{v}$; both are correct.
- **Assuming every matrix is diagonalisable.** Some (e.g. [[1, 1], [0, 1]]) don't have enough independent eigenvectors.
- **Mixing up sort order.** `eigh` returns eigenvalues in ascending order; PCA wants descending.

## [summary] Key takeaways

- $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$: eigenvectors keep their direction; eigenvalues are the scale factors.
- Find them with $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$; trace = sum, determinant = product.
- Symmetric matrices have real eigenvalues and orthogonal eigenvectors: $\mathbf{A} = \mathbf{Q}\boldsymbol\Lambda\mathbf{Q}^\top$.
- They explain PCA, learning-rate limits, and exploding/vanishing gradients.
