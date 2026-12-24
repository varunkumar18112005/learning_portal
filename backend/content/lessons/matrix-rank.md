---
slug: matrix-rank
summary: The rank of a matrix counts how many truly independent directions its rows or columns contain. It explains redundant features, why some systems have no unique solution, and why low-rank tricks like LoRA work.
difficulty: intermediate
minutes: 35
prerequisites: [linear-independence, determinants]
visualizations: [vector-transform]
next: linear-independence
tags: [linear algebra, rank, low-rank, lora, column space]
practice:
  - q: "What is the rank of [[1, 2, 3], [2, 4, 6], [1, 0, 1]]?"
    solution: "Row 2 = 2 × row 1, so it adds nothing. Rows 1 and 3 are not multiples of each other, so rank = 2."
  - q: "A dataset has columns price_usd, price_eur (= 0.92 × price_usd) and weight_kg. What is the maximum rank of the data matrix, and what does that imply for linear regression?"
    solution: "price_eur is a multiple of price_usd, so there are at most 2 independent columns: rank ≤ 2 although there are 3 columns. XᵀX is singular, so ordinary least squares has no unique solution; drop one price column or regularise."
  - q: "A weight matrix W is 4096 × 4096. LoRA replaces its update ΔW with B·A where B is 4096 × 8 and A is 8 × 4096. What is the maximum rank of ΔW, and how many parameters does it use compared with a full update?"
    solution: "rank(BA) ≤ 8. Parameters: 4096·8 + 8·4096 = 65,536 versus 4096² = 16,777,216, i.e. 256× fewer."
interview:
  - q: "What is matrix rank and why does it matter in ML?"
    a: "Rank is the number of linearly independent columns (equivalently rows): the dimension of the space the matrix's outputs span. A rank-deficient data matrix means redundant features (multicollinearity), so least squares has no unique solution. Low rank also enables compression: truncated SVD keeps the top-k singular directions, recommender systems model ratings as low-rank, and LoRA fine-tunes LLMs with low-rank weight updates."
  - q: "How is rank computed numerically?"
    a: "With the SVD: the rank is the number of singular values above a tolerance (np.linalg.matrix_rank uses σ_max · max(m, n) · machine epsilon). Exact Gaussian elimination is unreliable in floating point because tiny round-off errors turn zeros into small non-zeros."
quiz:
  - kind: mcq
    prompt: "The rank of a 5×3 matrix is at most:"
    options: ["5", "3", "15", "8"]
    answer: 1
    explanation: "rank ≤ min(rows, columns) = 3."
  - kind: numeric
    prompt: "What is the rank of [[1, 1], [2, 2]]?"
    answer: 1
    tolerance: 0
    explanation: "The second row is twice the first."
  - kind: mcq
    prompt: "An n×n matrix is invertible exactly when its rank is:"
    options: ["0", "1", "n", "n − 1"]
    answer: 2
    explanation: "Full rank ⇔ non-zero determinant ⇔ invertible."
  - kind: mcq
    prompt: "rank(AB) is always:"
    options: ["≥ rank(A)", "≤ min(rank(A), rank(B))", "rank(A) + rank(B)", "equal to rank(A)"]
    answer: 1
    explanation: "A product cannot create new independent directions."
  - kind: mcq
    prompt: "Why does LoRA use a low-rank update?"
    options: ["Low-rank matrices train slower", "Fine-tuning updates tend to be low-rank, so few parameters capture them", "It increases model size", "It removes the need for gradients"]
    answer: 1
    explanation: "A rank-r update BA needs far fewer parameters and works well in practice."
---

## [overview] What is matrix rank?

The **rank** of a matrix is the number of **linearly independent** columns it has (always equal to the number of independent rows). It measures how many genuinely different directions the matrix contains.

- A 3×3 matrix with rank 3 is **full rank**: it uses all three dimensions.
- If one column is a combination of others (for example col3 = col1 + col2), the rank drops to 2: the matrix only reaches a plane.
- For an $m\times n$ matrix, $\text{rank} \le \min(m, n)$.

## [why] Why this matters for AI engineers

- **Redundant features**: if a column can be computed from others (price in USD and in EUR), the data matrix is rank-deficient and linear regression has no unique answer.
- **Compression**: a low-rank matrix can be stored as the product of two thin matrices. This underlies truncated SVD, PCA and matrix factorisation for recommendations.
- **LoRA fine-tuning of LLMs** trains only a low-rank update $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, cutting trainable parameters by 100× or more.
- **Attention**: the score matrix $\mathbf{Q}\mathbf{K}^\top$ has rank at most the head dimension.

## [intuition] The intuition

Imagine giving directions using a set of arrows. If one arrow can be made from the others ("go 1 step along A, then 1 along B"), it adds no new place you can reach. Rank counts the arrows that **do** add something new.

Think of a dataset where two columns say the same thing in different units. You have 3 columns, but only 2 pieces of real information. The rank is 2.

A rank-1 matrix is the simplest kind: every row is a multiple of the same row. Such a matrix is an outer product $\mathbf{u}\mathbf{v}^\top$ and carries only $m + n$ numbers' worth of information in an $m\times n$ grid.

::viz[vector-transform]

In the simulation, a 2×2 matrix with determinant 0 has rank 1: it collapses the plane onto a line.

## [technical] How it works

### Definitions

- **Column space**: all vectors $\mathbf{A}\mathbf{x}$, i.e. all combinations of the columns.
- **Rank** = dimension of the column space = dimension of the row space.
- **Null space**: all $\mathbf{x}$ with $\mathbf{A}\mathbf{x} = \mathbf{0}$.
- **Rank–nullity theorem**: for $\mathbf{A} \in \mathbb{R}^{m\times n}$, $\text{rank}(\mathbf{A}) + \dim(\text{null}(\mathbf{A})) = n$.

### Useful facts

- $\text{rank}(\mathbf{A}^\top) = \text{rank}(\mathbf{A})$.
- $\text{rank}(\mathbf{AB}) \le \min(\text{rank}\,\mathbf{A}, \text{rank}\,\mathbf{B})$.
- $\text{rank}(\mathbf{X}^\top\mathbf{X}) = \text{rank}(\mathbf{X})$, so $\mathbf{X}^\top\mathbf{X}$ is invertible exactly when the columns of $\mathbf{X}$ are independent.
- Square $n\times n$: rank $n$ ⇔ invertible ⇔ $\det \neq 0$.

### Computing rank

By hand: row-reduce to echelon form and count the non-zero rows. On a computer: compute the **SVD** $\mathbf{A} = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ and count singular values above a small tolerance. Real data is rarely *exactly* rank-deficient, but it is often **approximately low-rank**: a few large singular values and many tiny ones.

### Low-rank approximation

The best rank-k approximation (the Eckart–Young theorem) keeps the top k singular values: $\mathbf{A}_k = \sum_{i=1}^{k} \sigma_i \mathbf{u}_i\mathbf{v}_i^\top$. Storage drops from $mn$ numbers to $k(m + n + 1)$.

## [simple] A simple program to start with

Rank counts how many rows bring new information.

```python
import numpy as np

useful = np.array([[1, 2], [3, 5]])
repeated = np.array([[1, 2], [2, 4]])

print("Rank of first:", np.linalg.matrix_rank(useful))
print("Rank of second:", np.linalg.matrix_rank(repeated))
```

```output
Rank of first: 2
Rank of second: 1
```

**What it does:** In the second matrix, row 2 is row 1 multiplied by 2. It tells us nothing new, so the rank is 1 and not 2.

## [example] Worked example

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 1 & 0 & 1 \end{bmatrix}$$

1. Row 2 − 2·Row 1 = (0, 0, 0). Row 3 − Row 1 = (0, −2, −2).
2. The echelon form has two non-zero rows: (1, 2, 3) and (0, −2, −2). **Rank = 2.**
3. Rank–nullity: the null space has dimension 3 − 2 = 1. Indeed $\mathbf{x} = (1, 1, -1)$ gives $\mathbf{A}\mathbf{x} = (1 + 2 - 3,\ 2 + 4 - 6,\ 1 + 0 - 1) = \mathbf{0}$.
4. Consequence: column 3 = column 1 + column 2. One column is redundant.

## [python_full] Full program (longer)

```python
import numpy as np

A = np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]], dtype=float)
print("rank(A) =", np.linalg.matrix_rank(A))
print("singular values:", np.linalg.svd(A, compute_uv=False).round(4))

# A redundant feature makes X^T X singular
rng = np.random.default_rng(0)
usd = rng.uniform(10, 100, 50)
X = np.c_[usd, 0.92 * usd, rng.uniform(1, 5, 50)]
print("columns:", X.shape[1], " rank:", np.linalg.matrix_rank(X))
print(f"cond(X^T X) = {np.linalg.cond(X.T @ X):.2e}")

# Low-rank approximation of a nearly rank-2 matrix
U = rng.normal(size=(100, 2))
V = rng.normal(size=(2, 80))
M = U @ V + 0.01 * rng.normal(size=(100, 80))
Uf, sf, Vtf = np.linalg.svd(M, full_matrices=False)
print("top 4 singular values:", sf[:4].round(2))
M2 = (Uf[:, :2] * sf[:2]) @ Vtf[:2]
err = np.linalg.norm(M - M2) / np.linalg.norm(M)
print(f"rank-2 approximation relative error: {err:.4f}")
print("numbers stored: full", M.size, "vs rank-2", 2 * (100 + 80 + 1))

# LoRA-style parameter count
d, r = 4096, 8
print("full update params:", d * d, " LoRA params:", 2 * d * r)
```

## [mistakes] Common mistakes

- **Testing rank with exact zero checks in floating point.** Use `matrix_rank` (SVD with a tolerance).
- **Assuming more columns means more information.** Derived or duplicated features don't raise the rank.
- **The dummy-variable trap.** One-hot encoding every category plus an intercept gives perfectly dependent columns. Drop one category (or rely on regularisation).
- **Confusing rank with size.** A 1000×1000 matrix can have rank 1.

## [summary] Key takeaways

- Rank = number of independent columns = number of independent rows ≤ min(m, n).
- Rank deficiency means redundancy, a singular $\mathbf{X}^\top\mathbf{X}$ and non-unique solutions.
- Rank + nullity = number of columns.
- Low-rank structure powers compression, PCA/SVD and LoRA.
