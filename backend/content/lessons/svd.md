---
slug: svd
summary: The Singular Value Decomposition factors any matrix into rotate → stretch → rotate. It is the most useful decomposition in applied ML, behind PCA, low-rank compression, recommendation systems, LoRA and the pseudo-inverse.
difficulty: intermediate
minutes: 45
prerequisites: [eigenvalues-eigenvectors, orthogonality]
visualizations: [pca, vector-transform]
next: pca
tags: [linear algebra, svd, low-rank, compression, pseudo-inverse, recommendation]
practice:
  - q: "A has singular values 10, 4, 1, 0.1. What is its rank, and what fraction of the 'energy' (sum of squared singular values) does the best rank-2 approximation keep?"
    solution: "All four are non-zero, so rank 4. Energy = 100 + 16 + 1 + 0.01 = 117.01. Rank 2 keeps (100 + 16)/117.01 ≈ 99.1%."
  - q: "An image is a 1000 × 800 matrix. How many numbers do you store for a rank-50 SVD approximation, and what is the compression ratio?"
    solution: "k(m + n + 1) = 50·(1000 + 800 + 1) = 90,050 numbers vs 800,000: about 8.9× smaller."
  - q: "How are the singular values of A related to the eigenvalues of AᵀA?"
    solution: "AᵀA = VΣ²Vᵀ, so its eigenvalues are the squared singular values σᵢ², and its eigenvectors are the right singular vectors (columns of V)."
interview:
  - q: "What is SVD and how does it relate to PCA?"
    a: "Any m×n matrix A can be written A = UΣVᵀ with orthogonal U (m×m), orthogonal V (n×n) and diagonal Σ of non-negative singular values in decreasing order. For a centred data matrix X, the right singular vectors V are the principal directions and σᵢ²/(n−1) are the variances along them. Computing PCA via SVD of X is preferred over eigendecomposing XᵀX because it avoids squaring the condition number."
  - q: "Give three practical uses of SVD in ML systems."
    a: "(1) Low-rank compression: keep the top-k singular triplets (Eckart–Young gives the best rank-k approximation), used to compress embeddings and weight matrices. (2) Recommender systems / latent semantic analysis: factor user–item or term–document matrices into latent factors. (3) Least squares and the pseudo-inverse: A⁺ = VΣ⁺Uᵀ solves ill-posed systems stably; small singular values reveal multicollinearity. LoRA and some LLM compression methods also rely on low-rank structure."
quiz:
  - kind: mcq
    prompt: "SVD exists for:"
    options: ["Only square matrices", "Only symmetric matrices", "Every real matrix", "Only invertible matrices"]
    answer: 2
    explanation: "That universality is what makes SVD so useful."
  - kind: mcq
    prompt: "Singular values are always:"
    options: ["Negative", "Non-negative real numbers", "Complex", "Equal to the eigenvalues of A"]
    answer: 1
    explanation: "σᵢ ≥ 0, sorted in decreasing order."
  - kind: numeric
    prompt: "A matrix has singular values 5, 3, 0, 0. What is its rank?"
    answer: 2
    tolerance: 0
    explanation: "Rank = number of non-zero singular values."
  - kind: mcq
    prompt: "The best rank-k approximation of A (in Frobenius norm) is obtained by:"
    options: ["Keeping the k largest singular values and their vectors", "Keeping k random columns", "Rounding entries", "Keeping the k smallest singular values"]
    answer: 0
    explanation: "This is the Eckart–Young theorem."
  - kind: mcq
    prompt: "The eigenvalues of AᵀA equal:"
    options: ["The singular values", "The squared singular values", "Their square roots", "Unrelated numbers"]
    answer: 1
    explanation: "AᵀA = VΣ²Vᵀ."
---

## [overview] What is the SVD?

The **Singular Value Decomposition** writes any matrix $\mathbf{A}$ ($m\times n$) as a product of three simple matrices:

$$\mathbf{A} = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$$

- $\mathbf{V}^\top$ ($n\times n$, orthogonal): a **rotation** (possibly with a reflection) of the input space.
- $\boldsymbol\Sigma$ ($m\times n$, diagonal): a **stretch** along each axis by the **singular values** $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$.
- $\mathbf{U}$ ($m\times m$, orthogonal): a **rotation** of the output space.

Unlike eigendecomposition, SVD works for **every** matrix: rectangular, singular, anything.

## [why] Why this matters for AI engineers

- **PCA** is computed with SVD.
- **Compression**: keep only the top singular values to shrink images, embedding tables or weight matrices.
- **Recommendation systems**: a user × item ratings matrix is approximated by a few latent "taste" factors.
- **Latent semantic analysis**: SVD of a term–document matrix finds topics.
- **Stable least squares and the pseudo-inverse**: small singular values reveal ill-conditioning.
- **LoRA and model compression** exploit the fact that weight updates are approximately low-rank.

## [intuition] The intuition

Every linear transformation, however complicated it looks, does three simple things in order:

1. **Rotate** the input so the important directions line up with the axes ($\mathbf{V}^\top$).
2. **Stretch** each axis by its own factor ($\boldsymbol\Sigma$); some axes may be squashed to zero.
3. **Rotate** into the output space ($\mathbf{U}$).

A circle of input vectors becomes an ellipse. The singular values are the lengths of the ellipse's axes; the columns of $\mathbf{U}$ point along those axes.

The second view: SVD splits a matrix into a sum of simple rank-1 "layers", ordered from most to least important:

$$\mathbf{A} = \sigma_1\mathbf{u}_1\mathbf{v}_1^\top + \sigma_2\mathbf{u}_2\mathbf{v}_2^\top + \dots$$

Keep the first few layers and you keep most of the structure: that's compression.

::viz[vector-transform]

## [technical] How it works

### Shapes and the thin SVD

For $\mathbf{A} \in \mathbb{R}^{m\times n}$ with $r = \min(m, n)$, the **thin (economy) SVD** keeps only what's needed: $\mathbf{U}$ is $m\times r$, $\boldsymbol\Sigma$ is $r\times r$, $\mathbf{V}^\top$ is $r\times n$. In NumPy: `np.linalg.svd(A, full_matrices=False)`.

### Connection to eigenvalues

$$\mathbf{A}^\top\mathbf{A} = \mathbf{V}\boldsymbol\Sigma^2\mathbf{V}^\top, \qquad \mathbf{A}\mathbf{A}^\top = \mathbf{U}\boldsymbol\Sigma^2\mathbf{U}^\top$$

So the right singular vectors are the eigenvectors of $\mathbf{A}^\top\mathbf{A}$ and $\sigma_i^2$ are its eigenvalues.

### What the singular values tell you

- **Rank** = number of non-zero $\sigma_i$.
- **Size**: $\|\mathbf{A}\|_2 = \sigma_1$ (the largest stretch) and $\|\mathbf{A}\|_F^2 = \sum\sigma_i^2$.
- **Condition number** $= \sigma_1/\sigma_r$. Large ⇒ the matrix is nearly singular and solutions are sensitive to noise.

### Low-rank approximation (Eckart–Young)

$$\mathbf{A}_k = \sum_{i=1}^{k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$$

is the best rank-k approximation, with error $\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k}\sigma_i^2$.

### Pseudo-inverse

$\mathbf{A}^+ = \mathbf{V}\boldsymbol\Sigma^+\mathbf{U}^\top$, where $\boldsymbol\Sigma^+$ inverts the non-zero singular values. $\mathbf{x} = \mathbf{A}^+\mathbf{b}$ is the minimum-norm least-squares solution, even when $\mathbf{A}$ is singular or rectangular.

### PCA via SVD

Centre the data, $\mathbf{X}_c = \mathbf{X} - \bar{\mathbf{x}}$, and take $\mathbf{X}_c = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$. Then the rows of $\mathbf{V}^\top$ are the principal directions, variances are $\sigma_i^2/(n-1)$, and the projected data is $\mathbf{U}\boldsymbol\Sigma$.

::viz[pca]

## [simple] A simple program to start with

SVD breaks a table into simple patterns, ordered from most to least important.

```python
import numpy as np

ratings = np.array([
    [5, 5, 1],
    [4, 4, 1],
    [1, 1, 5],
])
U, sizes, V = np.linalg.svd(ratings)
print("Importance of each pattern:", sizes.round(2))
```

```output
Importance of each pattern: [9.5  4.56 0.  ]
```

**What it does:** Rows are people and columns are films. The first two numbers are large and the last is 0, so two patterns are enough to describe the whole table.

## [example] Worked example: a tiny recommender

Ratings of 4 users for 3 films (two users like action, two like romance):

$$\mathbf{R} = \begin{bmatrix} 5 & 4 & 0 \\ 4 & 5 & 1 \\ 0 & 1 & 5 \\ 1 & 0 & 4 \end{bmatrix}$$

The SVD gives singular values of roughly 9.26, 6.19 and 1.40. The first two capture $\frac{9.26^2 + 6.19^2}{9.26^2 + 6.19^2 + 1.40^2} \approx 98.5\%$ of the energy. So a rank-2 model, with an "action" factor and a "romance" factor, explains almost everything. Each user becomes a 2-number taste vector and each film a 2-number profile; a predicted rating is their dot product. Run the code below to see the exact numbers.

## [python_full] Full program (longer)

```python
import numpy as np

R = np.array([[5, 4, 0], [4, 5, 1], [0, 1, 5], [1, 0, 4]], dtype=float)
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print("singular values:", s.round(3))
print("energy kept by rank 2:", round((s[:2]**2).sum() / (s**2).sum(), 4))
R2 = (U[:, :2] * s[:2]) @ Vt[:2]
print("rank-2 reconstruction:\n", R2.round(2))
print("user taste vectors:\n", (U[:, :2] * s[:2]).round(2))

# Compression of a structured "image"
x = np.linspace(0, 1, 200)
img = np.sin(6 * x)[:, None] * np.cos(4 * x)[None, :] + 0.5 * np.outer(x, x**2)
img += 0.02 * np.random.default_rng(0).normal(size=img.shape)
U, s, Vt = np.linalg.svd(img, full_matrices=False)
for k in (1, 2, 5, 20):
    approx = (U[:, :k] * s[:k]) @ Vt[:k]
    err = np.linalg.norm(img - approx) / np.linalg.norm(img)
    print(f"k={k:2d}  relative error={err:.4f}  stored={k * (200 + 200 + 1):6d} of {img.size}")

# Pseudo-inverse solves an over-determined system (least squares)
A = np.c_[np.ones(6), np.arange(6)]
b = np.array([1.1, 2.9, 5.2, 7.1, 8.8, 11.2])
print("least-squares fit [intercept, slope]:", (np.linalg.pinv(A) @ b).round(3))
print("condition number of A:", round(np.linalg.cond(A), 2))
```

## [mistakes] Common mistakes

- **Forgetting to centre data before SVD-based PCA.** Without centring, the first component points at the mean instead of the direction of greatest spread.
- **Using full SVD on large matrices.** Use `full_matrices=False`, or randomised/truncated SVD (`sklearn.decomposition.TruncatedSVD`) when you only need the top k.
- **Confusing singular values with eigenvalues.** They coincide only for symmetric positive semi-definite matrices.
- **Reading meaning into signs.** Singular vectors are defined up to a simultaneous sign flip of $\mathbf{u}_i$ and $\mathbf{v}_i$.

## [summary] Key takeaways

- $\mathbf{A} = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ = rotate, stretch, rotate; it exists for every matrix.
- Singular values give rank, norm and condition number.
- Truncating to the top k terms gives the best rank-k approximation, the basis of compression and recommendation.
- PCA, the pseudo-inverse and low-rank methods such as LoRA all rest on SVD.
