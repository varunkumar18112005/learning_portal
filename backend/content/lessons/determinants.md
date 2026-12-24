---
slug: determinants
summary: The determinant is one number that tells you how much a matrix scales area or volume, whether it flips orientation, and whether it can be inverted.
difficulty: beginner
minutes: 30
prerequisites: [transpose-inverse]
visualizations: [vector-transform]
next: matrix-rank
tags: [linear algebra, determinant, volume, invertibility]
practice:
  - q: "Compute det [[3, 1], [2, 4]] and interpret it geometrically."
    solution: "3·4 − 1·2 = 10. The matrix maps the unit square to a parallelogram of area 10, and because the sign is positive it keeps orientation."
  - q: "Compute the determinant of [[1, 2, 3], [0, 1, 4], [5, 6, 0]] by cofactor expansion along the first row."
    solution: "1·(1·0 − 4·6) − 2·(0·0 − 4·5) + 3·(0·6 − 1·5) = −24 + 40 − 15 = 1."
  - q: "If det(A) = 3 and det(B) = −2 for 3×3 matrices, find det(AB), det(Aᵀ), det(2A) and det(A⁻¹)."
    solution: "det(AB) = 3·(−2) = −6. det(Aᵀ) = 3. det(2A) = 2³·3 = 24. det(A⁻¹) = 1/3."
interview:
  - q: "What does a determinant of zero mean?"
    a: "The transformation squashes space into a lower dimension (a plane onto a line, or 3-D onto a plane), so volume becomes zero. The columns are linearly dependent, the matrix has no inverse, and Ax = 0 has non-zero solutions. In ML this shows up as perfectly collinear features making XᵀX singular."
  - q: "Where do determinants appear in machine learning?"
    a: "In the multivariate Gaussian density (the normalising constant contains det Σ), in normalising flows (the change-of-variables formula needs log|det J| of each transformation's Jacobian), and in Gaussian-process and Bayesian computations via log-determinants, usually computed stably with a Cholesky factorisation."
quiz:
  - kind: numeric
    prompt: "det [[5, 2], [3, 1]] = ?"
    answer: -1
    tolerance: 0
    explanation: "5·1 − 2·3 = −1."
  - kind: mcq
    prompt: "A negative determinant means the transformation:"
    options: ["Shrinks area", "Flips orientation", "Is not invertible", "Is a rotation"]
    answer: 1
    explanation: "The sign tells orientation; the magnitude tells the area scaling."
  - kind: mcq
    prompt: "det(AB) equals:"
    options: ["det(A) + det(B)", "det(A)·det(B)", "det(A)/det(B)", "Always 1"]
    answer: 1
    explanation: "Scalings multiply when transformations are composed."
  - kind: numeric
    prompt: "A 2×2 matrix A has det(A) = 4. What is det(3A)?"
    answer: 36
    tolerance: 0
    explanation: "Each of the 2 rows is scaled by 3: 3² · 4 = 36."
---

## [overview] What is a determinant?

The **determinant** $\det(\mathbf{A})$ (also written $|\mathbf{A}|$) is a single number computed from a square matrix. It answers three questions at once:

1. **How much does the matrix scale area (2-D) or volume (3-D and up)?** That's $|\det \mathbf{A}|$.
2. **Does it flip orientation (make a mirror image)?** That's the sign.
3. **Can it be inverted?** Only if $\det \mathbf{A} \neq 0$.

## [why] Why this matters for AI engineers

- **Invertibility checks**: a zero determinant warns that a system has no unique solution, e.g. collinear features in regression.
- **Multivariate Gaussians**: the density $\mathcal{N}(\mathbf{x}; \boldsymbol\mu, \boldsymbol\Sigma)$ divides by $\sqrt{(2\pi)^d \det\boldsymbol\Sigma}$.
- **Normalising flows** (a family of generative models) track how each layer stretches probability using $\log|\det \mathbf{J}|$.
- Determinants connect to **eigenvalues**: $\det \mathbf{A}$ equals the product of the eigenvalues.

## [intuition] The intuition

Draw the unit square (1 × 1) and apply a matrix to it. The square becomes a parallelogram. The determinant is that parallelogram's **area**, with a minus sign if the shape got mirrored.

- $\det = 2$: everything doubles in area.
- $\det = 0.5$: everything halves.
- $\det = -1$: same area, but mirrored.
- $\det = 0$: the square is crushed flat into a line. Many points land on top of each other, so you can never undo it.

::viz[vector-transform]

Change the matrix entries in the simulation and watch the determinant readout alongside the shape of the grid.

## [technical] How it works

### 2×2 formula

$$\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$$

### 3×3 (cofactor expansion along the first row)

$$\det\begin{bmatrix} a & b & c \\ d & e & f \\ g & h & i \end{bmatrix} = a(ei - fh) - b(di - fg) + c(dh - eg)$$

For larger matrices, computers use **LU decomposition**: factor $\mathbf{A} = \mathbf{L}\mathbf{U}$ into triangular matrices, then multiply the diagonal of $\mathbf{U}$. That's $O(n^3)$, while cofactor expansion is $O(n!)$.

### Key properties

| Property | Formula |
|---|---|
| Product | $\det(\mathbf{AB}) = \det\mathbf{A}\det\mathbf{B}$ |
| Transpose | $\det(\mathbf{A}^\top) = \det\mathbf{A}$ |
| Inverse | $\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$ |
| Scaling ($n\times n$) | $\det(c\mathbf{A}) = c^n\det\mathbf{A}$ |
| Triangular matrix | product of diagonal entries |
| Swap two rows | sign flips |
| Two equal rows | determinant is 0 |
| Eigenvalues | $\det\mathbf{A} = \prod_i \lambda_i$ |

### Numerical tip

Determinants of big matrices overflow or underflow quickly (a 200×200 matrix with 0.5 on the diagonal has det $= 0.5^{200} \approx 6\times10^{-61}$). Use `np.linalg.slogdet`, which returns the sign and the log of the absolute value.

## [simple] A simple program to start with

For a 2 × 2 matrix, the determinant is `a*d - b*c`.

```python
def determinant(a, b, c, d):
    return a * d - b * c

print(determinant(3, 0, 0, 2))
print(determinant(1, 2, 2, 4))
```

```output
6
0
```

**What it does:** The first matrix makes areas 6 times bigger. The second gives 0: its second row (2, 4) is only twice its first row (1, 2), so it squashes everything onto a line and cannot be undone.

## [example] Worked example

Let $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 1 & 3 \end{bmatrix}$.

1. $\det\mathbf{A} = 2\cdot3 - 1\cdot1 = 5$. The unit square becomes a parallelogram with corners (0,0), (2,1), (3,4), (1,3) and area 5.
2. Positive, so no flip.
3. Non-zero, so invertible, with $\det(\mathbf{A}^{-1}) = 1/5$.
4. The eigenvalues are $\frac{5 \pm \sqrt{5}}{2} \approx 3.618$ and $1.382$; their product is $5$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 3.0]])
print("det(A) =", round(np.linalg.det(A), 6))
print("product of eigenvalues =", round(float(np.prod(np.linalg.eigvalsh(A))), 6))

# Area of the transformed unit square = |det|  (shoelace formula)
corners = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]).T
p = (A @ corners).T
x, y = p[:, 0], p[:, 1]
area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
print("area of transformed square =", area)

# Properties
B = np.array([[0.0, 1.0], [1.0, 0.0]])          # a reflection
print("det(B) =", np.linalg.det(B), "(negative: orientation flips)")
print("det(AB) == det(A)det(B):", np.isclose(np.linalg.det(A @ B), np.linalg.det(A) * np.linalg.det(B)))

# Singular matrix
S = np.array([[1.0, 2.0], [2.0, 4.0]])
print("det(S) =", np.linalg.det(S))

# Large matrices: use slogdet
big = 0.5 * np.eye(200)
print("det(big) =", np.linalg.det(big))
sign, logdet = np.linalg.slogdet(big)
print("slogdet:", sign, round(logdet, 2), " = 200*log(0.5) =", round(200 * np.log(0.5), 2))
```

## [mistakes] Common mistakes

- **Using the determinant to judge how close to singular a matrix is.** It depends on scale: $0.1\mathbf{I}_{100}$ has det $10^{-100}$ yet is perfectly well-conditioned. Use the **condition number** instead.
- **Computing det for non-square matrices.** It's only defined for square ones.
- **Forgetting the $c^n$ rule.** Scaling an $n\times n$ matrix by c scales the determinant by $c^n$, not c.
- **Computing raw determinants of large matrices.** Use `slogdet` to avoid underflow and overflow.

## [summary] Key takeaways

- $|\det\mathbf{A}|$ is the area/volume scale factor; the sign tells whether orientation flips.
- $\det\mathbf{A} = 0$ ⇔ space is collapsed ⇔ no inverse ⇔ dependent columns.
- $\det(\mathbf{AB}) = \det\mathbf{A}\det\mathbf{B}$, and $\det\mathbf{A}$ is the product of the eigenvalues.
- Use LU-based routines and `slogdet` in practice.
