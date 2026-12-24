---
slug: matrix-operations
summary: Addition, scaling, element-wise products and broadcasting are the everyday matrix operations behind feature scaling, loss computation and neural network layers.
difficulty: beginner
minutes: 30
prerequisites: [vectors-matrices]
visualizations: []
next: matrix-multiplication
tags: [linear algebra, matrix addition, hadamard product, broadcasting]
practice:
  - q: "Let A = [[1, 2], [3, 4]] and B = [[5, 0], [-1, 2]]. Compute A + B, 2A − B and the element-wise product A ⊙ B."
    solution: "A + B = [[6, 2], [2, 6]]. 2A − B = [[2−5, 4−0], [6+1, 8−2]] = [[-3, 4], [7, 6]]. A ⊙ B = [[5, 0], [-3, 8]]."
  - q: "You have X of shape (1000, 4) and the column means mu of shape (4,). Write the NumPy expression that centres every column, and explain why it works."
    solution: "X − mu. Broadcasting treats mu as shape (1, 4) and stretches it over all 1000 rows, subtracting the right mean from each column without a loop."
  - q: "Can you add matrices of shape (3, 2) and (2, 3)? Why or why not?"
    solution: "No. Matrix addition needs identical shapes (or shapes that broadcast). (3,2) and (2,3) are neither equal nor broadcast-compatible: comparing trailing axes, 2 vs 3 differ and neither is 1."
interview:
  - q: "What is the difference between element-wise multiplication and matrix multiplication?"
    a: "Element-wise (Hadamard) multiplication A ⊙ B multiplies matching entries and needs equal (or broadcastable) shapes; the result has the same shape. Matrix multiplication AB combines rows of A with columns of B via dot products, needs A's column count to equal B's row count, and gives shape (rows of A, columns of B). In NumPy, * is element-wise and @ is matrix multiplication."
  - q: "Where do element-wise operations appear in neural networks?"
    a: "Activation functions are applied element-wise; dropout multiplies by a 0/1 mask element-wise; gating in LSTMs/GRUs multiplies gates with states element-wise; batch normalisation subtracts means and divides by standard deviations element-wise with broadcasting; and losses like squared error are element-wise before being averaged."
quiz:
  - kind: mcq
    prompt: "Which pair of shapes can be added directly (without broadcasting)?"
    options: ["(2, 3) and (3, 2)", "(2, 3) and (2, 3)", "(2, 3) and (3,)", "(1, 3) and (3, 1)"]
    answer: 1
    explanation: "Plain matrix addition requires identical shapes."
  - kind: numeric
    prompt: "A = [[1, 2], [3, 4]], B = [[2, 2], [2, 2]]. What is the bottom-right entry of A ⊙ B (element-wise product)?"
    answer: 8
    tolerance: 0
    explanation: "4 × 2 = 8."
  - kind: mcq
    prompt: "In NumPy, the operator * between two arrays means:"
    options: ["Matrix multiplication", "Element-wise multiplication", "Dot product", "Outer product"]
    answer: 1
    explanation: "* is element-wise; @ is matrix multiplication."
  - kind: mcq
    prompt: "What shape results from adding arrays of shape (5, 1) and (1, 4)?"
    options: ["Error", "(5, 4)", "(1, 1)", "(5, 1)"]
    answer: 1
    explanation: "Each size-1 axis is stretched: (5, 4)."
---

## [overview] What are matrix operations?

Once data lives in matrices, we need to combine and transform them. The basic operations are:

- **Addition / subtraction**: combine two matrices of the same shape entry by entry.
- **Scalar multiplication**: multiply every entry by one number.
- **Element-wise (Hadamard) product** $\mathbf{A} \odot \mathbf{B}$: multiply matching entries.
- **Broadcasting**: a rule (used by NumPy and PyTorch) that lets arrays of different but compatible shapes be combined, for example subtracting a row of means from every row of a dataset.

Matrix *multiplication* is different and important enough to get its own lesson next.

## [why] Why this matters for AI engineers

- **Feature scaling** ($\frac{X - \mu}{\sigma}$) is subtraction and division with broadcasting.
- **Losses** such as mean squared error are element-wise operations followed by an average.
- **Activations, dropout masks and gates** in neural networks are element-wise operations.
- **Gradient updates** $\mathbf{W} \leftarrow \mathbf{W} - \eta \nabla \mathbf{W}$ are a scalar multiplication and a subtraction.

## [intuition] The intuition

Picture two spreadsheets of the same size laid on top of each other. Addition adds each cell to the cell directly beneath it. Element-wise multiplication multiplies each cell with the one beneath it. Nothing "mixes" between different positions.

Broadcasting is like a rubber stamp. If you have a single row of numbers (say, the average of each column) you can stamp it onto every row of a big table without physically copying it.

## [technical] How it works

### Addition and scalar multiplication

For $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$:

$$(\mathbf{A} + \mathbf{B})_{ij} = A_{ij} + B_{ij}, \qquad (c\mathbf{A})_{ij} = c \, A_{ij}$$

These obey the usual rules: $\mathbf{A} + \mathbf{B} = \mathbf{B} + \mathbf{A}$, $c(\mathbf{A} + \mathbf{B}) = c\mathbf{A} + c\mathbf{B}$.

### Element-wise (Hadamard) product

$$(\mathbf{A} \odot \mathbf{B})_{ij} = A_{ij} B_{ij}$$

Same shape in, same shape out. In NumPy this is `A * B`.

### Broadcasting rules

Compare shapes from the **last** axis backwards. Two axes are compatible if they are **equal** or one of them is **1**. Missing leading axes count as 1. Size-1 axes are virtually stretched.

| Shape A | Shape B | Result |
|---|---|---|
| (1000, 4) | (4,) | (1000, 4) |
| (5, 1) | (1, 4) | (5, 4) |
| (32, 10) | (32, 1) | (32, 10) |
| (3, 2) | (3,) | error (2 vs 3) |

### Reductions

Sums and means "collapse" an axis: `X.mean(axis=0)` averages over rows, giving one value per column. `X.sum(axis=1)` sums each row. Reductions plus broadcasting is how most preprocessing is written.

## [simple] A simple program to start with

Adding matrices works on the numbers that are in the same place.

```python
import numpy as np

monday = np.array([[5, 3], [2, 4]])
tuesday = np.array([[1, 2], [6, 1]])

print("Both days:")
print(monday + tuesday)
print("Monday doubled:")
print(monday * 2)
```

```output
Both days:
[[6 5]
 [8 5]]
Monday doubled:
[[10  6]
 [ 4  8]]
```

**What it does:** Each table shows items sold: rows are shops and columns are products. `monday + tuesday` adds 5 + 1, 3 + 2 and so on. `monday * 2` doubles every number.

## [example] Worked example: standardising features

Data (3 examples × 2 features):

$$\mathbf{X} = \begin{bmatrix} 2 & 100 \\ 4 & 300 \\ 6 & 200 \end{bmatrix}$$

1. Column means: $\boldsymbol{\mu} = (4, 200)$.
2. Centre: $\mathbf{X} - \boldsymbol{\mu} = \begin{bmatrix} -2 & -100 \\ 0 & 100 \\ 2 & 0 \end{bmatrix}$ (broadcast subtraction).
3. Standard deviations (population): $\sigma_1 = \sqrt{(4 + 0 + 4)/3} \approx 1.633$, $\sigma_2 = \sqrt{(10000 + 10000 + 0)/3} \approx 81.65$.
4. Divide each column by its σ (broadcast division): both columns now have mean 0 and standard deviation 1, so neither feature dominates distances or gradients.

## [python_full] Full program (longer)

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 0], [-1, 2]])
print("A + B =\n", A + B)
print("2A - B =\n", 2 * A - B)
print("A * B (element-wise) =\n", A * B)

# Broadcasting: standardise columns
X = np.array([[2, 100], [4, 300], [6, 200]], dtype=float)
mu = X.mean(axis=0)          # shape (2,)
sigma = X.std(axis=0)        # shape (2,)
Z = (X - mu) / sigma         # (3,2) with (2,) -> (3,2)
print("means:", mu, " stds:", sigma.round(3))
print("standardised:\n", Z.round(3))
print("new means:", Z.mean(axis=0).round(6), " new stds:", Z.std(axis=0))

# Broadcasting an outer sum: (3,1) + (1,4) -> (3,4)
print((np.arange(3)[:, None] + np.arange(4)[None, :]))

# Shapes that do not broadcast raise an error
try:
    np.ones((3, 2)) + np.ones(3)
except ValueError as e:
    print("Error:", e)
```

## [mistakes] Common mistakes

- **Using `*` when you meant matrix multiplication.** `A * B` is element-wise; use `A @ B` for matrix products.
- **Accidental broadcasting.** Subtracting shape `(n,)` from shape `(n, 1)` silently gives an `(n, n)` matrix. A classic bug when computing errors `y_pred - y`. Check shapes.
- **Reducing over the wrong axis.** `axis=0` goes down the rows (per column); `axis=1` goes across columns (per row).
- **Computing statistics on the test set.** Means and standard deviations for scaling must come from the training data only.

## [summary] Key takeaways

- Addition, subtraction and element-wise products need equal shapes and work entry by entry.
- Broadcasting stretches size-1 axes so a row or column can be applied to a whole matrix.
- `*` is element-wise, `@` is matrix multiplication.
- Reductions (`sum`, `mean`) with an `axis` plus broadcasting express most data preprocessing.
