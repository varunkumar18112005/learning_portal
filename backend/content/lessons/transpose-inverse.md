---
slug: transpose-inverse
summary: The transpose flips a matrix over its diagonal; the inverse undoes a transformation. Together they appear in the normal equation of linear regression, in backpropagation, and in solving linear systems.
difficulty: beginner
minutes: 35
prerequisites: [matrix-multiplication]
visualizations: [vector-transform]
next: determinants
tags: [linear algebra, transpose, inverse, identity, linear systems]
practice:
  - q: "Find the inverse of A = [[4, 7], [2, 6]] and verify that A·A⁻¹ = I."
    solution: "det = 4·6 − 7·2 = 10. A⁻¹ = (1/10)·[[6, −7], [−2, 4]] = [[0.6, −0.7], [−0.2, 0.4]]. Check row 1 × column 1: 4·0.6 + 7·(−0.2) = 2.4 − 1.4 = 1."
  - q: "Why does B = [[1, 2], [2, 4]] have no inverse?"
    solution: "Its determinant is 1·4 − 2·2 = 0: the second row is twice the first, so B squashes the plane onto a line and information is lost. No matrix can undo that."
  - q: "If X has shape (100, 3), what are the shapes of Xᵀ, XᵀX and (XᵀX)⁻¹Xᵀ?"
    solution: "Xᵀ is (3, 100); XᵀX is (3, 3); (XᵀX)⁻¹ is (3, 3); (XᵀX)⁻¹Xᵀ is (3, 100). Multiplying it by y (100,) gives the 3 regression weights."
interview:
  - q: "Why do we usually avoid computing a matrix inverse explicitly in numerical code?"
    a: "Explicit inversion is slower and less numerically stable than solving the system directly. To get x from Ax = b you call a solver (np.linalg.solve, which uses an LU factorisation) or, for least squares, np.linalg.lstsq (QR/SVD). These are more accurate, especially when A is ill-conditioned, and cost less."
  - q: "What does it mean for a matrix to be singular, and how does it show up in ML?"
    a: "A singular matrix has determinant zero and no inverse: it maps some non-zero vector to zero, collapsing a dimension. In linear regression, XᵀX becomes singular when features are perfectly collinear (e.g. one-hot encoding every category plus an intercept). Fixes are dropping a column, using the pseudo-inverse, or adding L2 regularisation (XᵀX + λI is always invertible for λ > 0)."
quiz:
  - kind: mcq
    prompt: "If A has shape (2, 5), Aᵀ has shape:"
    options: ["(2, 5)", "(5, 2)", "(5, 5)", "(2, 2)"]
    answer: 1
    explanation: "Transposing swaps rows and columns."
  - kind: mcq
    prompt: "(AB)ᵀ equals:"
    options: ["AᵀBᵀ", "BᵀAᵀ", "BA", "AB"]
    answer: 1
    explanation: "The order reverses."
  - kind: numeric
    prompt: "What is the determinant of [[2, 1], [4, 3]]? (Non-zero means invertible.)"
    answer: 2
    tolerance: 0
    explanation: "2·3 − 1·4 = 2."
  - kind: mcq
    prompt: "Which matrices can have an inverse?"
    options: ["Any matrix", "Only square matrices with non-zero determinant", "Only diagonal matrices", "Only symmetric matrices"]
    answer: 1
    explanation: "The inverse exists only for square, non-singular matrices."
  - kind: mcq
    prompt: "Best practice for solving Ax = b in NumPy is:"
    options: ["np.linalg.inv(A) @ b", "np.linalg.solve(A, b)", "A / b", "b @ A"]
    answer: 1
    explanation: "solve is faster and numerically more stable."
---

## [overview] What are the transpose and the inverse?

The **transpose** $\mathbf{A}^\top$ flips a matrix over its main diagonal: rows become columns.

$$\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}^\top = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$$

The **inverse** $\mathbf{A}^{-1}$ of a square matrix undoes what $\mathbf{A}$ does: $\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$, where $\mathbf{I}$ is the **identity matrix** (1s on the diagonal, 0s elsewhere), the matrix that changes nothing.

## [why] Why this matters for AI engineers

- **Linear regression's closed-form solution** is $\mathbf{w} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$.
- **Backpropagation** through a linear layer $\mathbf{y} = \mathbf{W}\mathbf{x}$ sends gradients back with $\mathbf{W}^\top$.
- **Attention** uses $\mathbf{Q}\mathbf{K}^\top$: a transpose turns "compare every query with every key" into one matrix multiply.
- **Covariance matrices** ($\frac{1}{n}\mathbf{X}^\top\mathbf{X}$ for centred data) and **Gaussian models** use transposes and inverses.
- Knowing when a matrix is **not** invertible explains instabilities such as collinear features.

## [intuition] The intuition

**Transpose**: you turn the table on its side. If rows were customers and columns were features, after transposing the rows are features and the columns are customers. Nothing is lost; it's a re-arrangement.

**Inverse**: if a matrix is a machine that transforms vectors (rotate 30°, stretch ×2), the inverse is the machine that runs it backwards (stretch ×½, rotate −30°). Some machines cannot be reversed: if a matrix squashes the whole plane onto a line, many different inputs land on the same output, and you can't tell which one you started from. Those matrices are **singular**.

::viz[vector-transform]

Try the matrix [[1, 2], [2, 4]] in the simulation: the grid collapses onto a line and the determinant shows 0. That matrix has no inverse.

## [technical] How it works

### Transpose rules

- $(\mathbf{A}^\top)_{ij} = A_{ji}$, shape $(m\times n) \rightarrow (n\times m)$.
- $(\mathbf{A}^\top)^\top = \mathbf{A}$ and $(\mathbf{A} + \mathbf{B})^\top = \mathbf{A}^\top + \mathbf{B}^\top$.
- $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$ (order reverses).
- A matrix with $\mathbf{A}^\top = \mathbf{A}$ is **symmetric**. $\mathbf{X}^\top\mathbf{X}$ is always symmetric, which is why covariance matrices are symmetric.
- The dot product can be written $\mathbf{a}\cdot\mathbf{b} = \mathbf{a}^\top\mathbf{b}$.

### Inverse of a 2×2 matrix

$$\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$$

The number $ad - bc$ is the **determinant**. If it is 0, the inverse does not exist.

### When does an inverse exist?

For a square $n\times n$ matrix, these statements are all equivalent:

- $\mathbf{A}$ is invertible.
- $\det(\mathbf{A}) \neq 0$.
- The columns are linearly independent (rank $n$).
- $\mathbf{A}\mathbf{x} = \mathbf{0}$ only for $\mathbf{x} = \mathbf{0}$.

### Inverse rules

$(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$ and $(\mathbf{A}^\top)^{-1} = (\mathbf{A}^{-1})^\top$.

### Solving linear systems

$\mathbf{A}\mathbf{x} = \mathbf{b}$ has the solution $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$. In code, **don't compute the inverse**: call a solver (`np.linalg.solve`) that factorises A. It is faster and more accurate.

For non-square or singular matrices there is the **pseudo-inverse** $\mathbf{A}^+$ (computed with SVD), which gives the least-squares solution.

## [simple] A simple program to start with

The transpose turns rows into columns. The inverse undoes a matrix.

```python
import numpy as np

table = np.array([[1, 2, 3], [4, 5, 6]])
print("Transpose:")
print(table.T)

a = np.array([[2, 0], [0, 4]])
inverse = np.linalg.inv(a)
print("Inverse:")
print(inverse)
print("Matrix times inverse:")
print(a @ inverse)
```

```output
Transpose:
[[1 4]
 [2 5]
 [3 6]]
Inverse:
[[0.5  0.  ]
 [0.   0.25]]
Matrix times inverse:
[[1. 0.]
 [0. 1.]]
```

**What it does:** The row `1 2 3` becomes the first column. A matrix times its inverse gives the **identity** matrix (1s on the diagonal, 0s elsewhere), just as 4 × 1/4 = 1.

## [example] Worked example: solving a system

Solve:
$$2x + y = 5, \qquad x + 3y = 10$$

As a matrix equation: $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$, $\mathbf{b} = (5, 10)$.

1. Determinant: $2\cdot3 - 1\cdot1 = 5 \neq 0$, so an inverse exists.
2. Inverse: $\frac{1}{5}\begin{bmatrix} 3 & -1 \\ -1 & 2 \end{bmatrix}$.
3. $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b} = \frac{1}{5}(3\cdot5 - 1\cdot10,\ -1\cdot5 + 2\cdot10) = \frac{1}{5}(5, 15) = (1, 3)$.

Check: $2(1) + 3 = 5$ ✓ and $1 + 3(3) = 10$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np

A = np.array([[1, 2, 3], [4, 5, 6]])
print("A shape", A.shape, "-> A.T shape", A.T.shape)
print(A.T)

# (AB)^T = B^T A^T
B = np.random.default_rng(0).normal(size=(3, 2))
print("(AB)^T == B^T A^T:", np.allclose((A @ B).T, B.T @ A.T))

# Inverse and solving
M = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([5.0, 10.0])
M_inv = np.linalg.inv(M)
print("M^-1 =\n", M_inv)
print("M @ M^-1 = I ?", np.allclose(M @ M_inv, np.eye(2)))
print("solve:", np.linalg.solve(M, b))      # preferred

# Singular matrix
S = np.array([[1.0, 2.0], [2.0, 4.0]])
print("det(S) =", np.linalg.det(S))
try:
    np.linalg.inv(S)
except np.linalg.LinAlgError as e:
    print("Cannot invert:", e)
print("pseudo-inverse instead:\n", np.linalg.pinv(S).round(3))

# Normal equation for linear regression
rng = np.random.default_rng(1)
X = np.c_[np.ones(100), rng.normal(size=(100, 2))]
y = X @ np.array([1.0, 2.0, -3.0]) + rng.normal(scale=0.1, size=100)
w = np.linalg.solve(X.T @ X, X.T @ y)
print("recovered weights:", w.round(2))
```

## [mistakes] Common mistakes

- **Calling `inv` to solve systems.** Use `solve` or `lstsq`.
- **Forgetting that the order reverses** in $(AB)^\top$ and $(AB)^{-1}$.
- **Trying to invert a non-square matrix.** Use the pseudo-inverse or least squares instead.
- **Ignoring near-singular matrices.** A matrix that is almost singular (ill-conditioned) makes results explode numerically. Check `np.linalg.cond(A)`; regularisation helps.

## [summary] Key takeaways

- Transpose swaps rows and columns; $(AB)^\top = B^\top A^\top$.
- The inverse undoes a transformation; it exists only for square matrices with non-zero determinant.
- Singular matrices collapse space and lose information.
- In practice, solve systems with `np.linalg.solve` / `lstsq` instead of computing inverses.
