---
slug: matrix-multiplication
summary: Matrix multiplication combines rows and columns through dot products. It is the single most important operation in deep learning — every dense layer, attention head and embedding lookup is built from it.
difficulty: beginner
minutes: 40
prerequisites: [matrix-operations, dot-product]
visualizations: [vector-transform]
next: transpose-inverse
tags: [linear algebra, matmul, linear layer, shapes, composition]
practice:
  - q: "Compute AB for A = [[1, 2], [3, 4]] and B = [[0, 1], [1, 0]]. Then compute BA. Are they equal?"
    solution: "AB = [[1·0+2·1, 1·1+2·0], [3·0+4·1, 3·1+4·0]] = [[2, 1], [4, 3]] (columns swapped). BA = [[3, 4], [1, 2]] (rows swapped). Not equal: matrix multiplication is not commutative."
  - q: "X has shape (64, 784), W1 has shape (784, 256), W2 has shape (256, 10). What is the shape of X @ W1 @ W2? How many multiply-adds does X @ W1 take?"
    solution: "(64, 784)@(784, 256) → (64, 256); @(256, 10) → (64, 10). X @ W1 needs 64 × 256 × 784 ≈ 12.8 million multiply-adds."
  - q: "Write a pure-Python function matmul(A, B) for lists of lists, and check it against NumPy."
    solution: "def matmul(A, B):\n    n, k, m = len(A), len(B), len(B[0])\n    assert len(A[0]) == k\n    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]"
interview:
  - q: "State the shape rule for matrix multiplication and the cost of multiplying an (n×k) by a (k×m) matrix."
    a: "Inner dimensions must match: (n×k)(k×m) → (n×m). Each of the n·m outputs is a dot product of length k, so the cost is n·m·k multiply-adds (O(n·m·k)). For square n×n matrices that's O(n³). This is why model FLOPs scale with layer widths multiplied together."
  - q: "Why is matrix multiplication so central to deep learning, and why are GPUs good at it?"
    a: "Dense layers, convolutions (via im2col), attention (QKᵀ and the weighted sum with V) and embedding projections are all matmuls, so they dominate compute. Each output entry is independent, so the work parallelises across thousands of GPU cores; tensor cores do small matrix multiplies in hardware; and highly tuned BLAS/cuBLAS kernels reuse data in fast on-chip memory."
  - q: "Is matrix multiplication commutative? Associative? Why does associativity matter in practice?"
    a: "Not commutative (AB ≠ BA in general) but associative ((AB)C = A(BC)). Associativity lets us choose the cheapest order: for a vector v, A(Bv) costs two matrix-vector products, while (AB)v first builds a full matrix product, which can be far more expensive. Frameworks and compilers exploit this."
quiz:
  - kind: mcq
    prompt: "A is (3, 5) and B is (5, 2). The shape of AB is:"
    options: ["(5, 5)", "(3, 2)", "(2, 3)", "Undefined"]
    answer: 1
    explanation: "Inner dims (5) match; outer dims give (3, 2)."
  - kind: mcq
    prompt: "Which product is undefined?"
    options: ["(2,3)·(3,4)", "(4,1)·(1,4)", "(3,2)·(3,2)", "(1,5)·(5,1)"]
    answer: 2
    explanation: "(3,2)·(3,2): inner dimensions 2 and 3 differ."
  - kind: numeric
    prompt: "[[1, 2], [3, 4]] @ [1, 1] gives a vector. What is its second entry?"
    answer: 7
    tolerance: 0
    explanation: "Row 2 · (1, 1) = 3 + 4 = 7."
  - kind: mcq
    prompt: "In general, which property does matrix multiplication have?"
    options: ["Commutative only", "Associative only", "Both", "Neither"]
    answer: 1
    explanation: "(AB)C = A(BC), but AB ≠ BA in general."
  - kind: numeric
    prompt: "How many multiply-adds does a (10×20) @ (20×30) product take?"
    answer: 6000
    tolerance: 0
    explanation: "n·k·m = 10 × 20 × 30 = 6000."
---

## [overview] What is matrix multiplication?

Matrix multiplication $\mathbf{C} = \mathbf{A}\mathbf{B}$ produces a new matrix where **each entry is a dot product** of a row of $\mathbf{A}$ with a column of $\mathbf{B}$:

$$C_{ij} = \sum_{t=1}^{k} A_{it} B_{tj}$$

It only works when the number of **columns of A equals the number of rows of B**:

$$(n \times k) \cdot (k \times m) \rightarrow (n \times m)$$

## [why] Why this matters for AI engineers

- A **dense (linear) layer** is $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{b}$: one matrix multiplication transforms a whole batch.
- **Attention** in transformers computes $\mathbf{Q}\mathbf{K}^\top$ and then multiplies by $\mathbf{V}$.
- **Embeddings**, **linear regression** predictions ($\mathbf{X}\mathbf{w}$) and **similarity search** (queries @ documents.T) are matmuls.
- Model **speed and cost** (FLOPs, GPU memory) are mostly determined by the sizes of the matrices being multiplied.

## [intuition] The intuition

There are three helpful ways to picture $\mathbf{A}\mathbf{B}$:

1. **Rows meet columns.** Entry (i, j) measures how well row i of A "matches" column j of B (a dot product, a similarity score).
2. **Weighted mixtures.** Each row of the result is a weighted combination of the rows of B, with weights taken from a row of A. Attention is exactly this: each output token is a weighted mix of value vectors.
3. **Transformations in sequence.** Multiplying a vector by B and then by A is the same as multiplying by the single matrix AB. Matrices compose transformations, the way a neural network stacks layers.

::viz[vector-transform]

## [technical] How it works

### Step by step

$$
\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}
\begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}
=
\begin{bmatrix} 1\cdot5 + 2\cdot7 & 1\cdot6 + 2\cdot8 \\ 3\cdot5 + 4\cdot7 & 3\cdot6 + 4\cdot8 \end{bmatrix}
=
\begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}
$$

### Matrix–vector product

$\mathbf{A}\mathbf{x}$ (shape $(m \times n)(n) \rightarrow (m)$) is the same rule with a single column. It equals a weighted sum of A's columns: $\mathbf{A}\mathbf{x} = x_1 \mathbf{a}_1 + x_2 \mathbf{a}_2 + \dots$

### Properties

| Property | Holds? |
|---|---|
| Associative $(AB)C = A(BC)$ | Yes |
| Distributive $A(B + C) = AB + AC$ | Yes |
| Commutative $AB = BA$ | **No** (in general) |
| Identity $AI = IA = A$ | Yes |
| Transpose $(AB)^\top = B^\top A^\top$ | Yes (order reverses) |

### Cost

Each of the $n \cdot m$ outputs needs $k$ multiply-adds, so the cost is $n \cdot k \cdot m$. A layer mapping 4096 → 4096 features for a batch of 2048 tokens costs about $2048 \times 4096 \times 4096 \approx 3.4 \times 10^{10}$ multiply-adds. This is why GPUs, which run thousands of these in parallel, are essential.

## [simple] A simple program to start with

Matrix multiplication can work out several bills at once.

```python
import numpy as np

quantities = np.array([
    [2, 1],      # Asha buys 2 pens, 1 book
    [0, 3],      # Ben buys 0 pens, 3 books
])
prices = np.array([10, 50])

bills = quantities @ prices
print(bills)
```

```output
[ 70 150]
```

**What it does:** The `@` sign multiplies each row by the prices and adds the results. Asha: 2×10 + 1×50 = 70. Ben: 0×10 + 3×50 = 150.

## [example] Worked example: a tiny neural layer

A batch of 2 inputs with 3 features each passes through a layer with 2 outputs:

$$
\mathbf{X} = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{bmatrix}_{(2\times3)} \quad
\mathbf{W} = \begin{bmatrix} 1 & -1 \\ 2 & 0 \\ 0 & 1 \end{bmatrix}_{(3\times2)} \quad
\mathbf{b} = (0.5, -0.5)
$$

Row 1: $(1\cdot1 + 0\cdot2 + 2\cdot0,\ 1\cdot(-1) + 0\cdot0 + 2\cdot1) = (1, 1)$.
Row 2: $(0 + 2 + 0,\ 0 + 0 + 1) = (2, 1)$.

Add the bias (broadcast): $\mathbf{Y} = \begin{bmatrix} 1.5 & 0.5 \\ 2.5 & 0.5 \end{bmatrix}$, shape (2, 2). One matrix multiplication processed the whole batch.

## [python_full] Full program (longer)

```python
import numpy as np

def matmul(A, B):
    """Matrix multiplication from scratch (lists of lists)."""
    n, k, m = len(A), len(B), len(B[0])
    assert len(A[0]) == k, "inner dimensions must match"
    return [[sum(A[i][t] * B[t][j] for t in range(k)) for j in range(m)] for i in range(n)]

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]
print("from scratch:", matmul(A, B))
print("numpy       :", (np.array(A) @ np.array(B)).tolist())

# Not commutative
A, B = np.array(A), np.array(B)
print("AB == BA ?", np.array_equal(A @ B, B @ A))

# A dense layer on a batch
X = np.array([[1, 0, 2], [0, 1, 1]], dtype=float)
W = np.array([[1, -1], [2, 0], [0, 1]], dtype=float)
b = np.array([0.5, -0.5])
Y = X @ W + b
print("layer output shape:", Y.shape)
print(Y)

# Shape error you will meet in practice
try:
    np.ones((32, 128)) @ np.ones((64, 10))
except ValueError as e:
    print("Shape error:", str(e)[:80])
```

## [mistakes] Common mistakes

- **Assuming AB = BA.** Order matters. `X @ W` and `W @ X` are completely different (and usually only one is defined).
- **Using `*` instead of `@`.** `*` is element-wise.
- **Forgetting that the transpose reverses order**: $(AB)^\top = B^\top A^\top$.
- **Wrong weight orientation.** PyTorch's `nn.Linear` stores W as (out, in) and computes `x @ W.T`. Mixing conventions creates shape errors.

## [summary] Key takeaways

- $C_{ij}$ = dot product of row i of A and column j of B; shapes $(n\times k)(k\times m) \rightarrow (n\times m)$.
- Associative and distributive, but **not** commutative.
- Cost is $n \cdot k \cdot m$ multiply-adds, which dominates deep learning compute.
- Dense layers, attention and similarity search are all matrix multiplications.
