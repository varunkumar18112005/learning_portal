---
slug: numpy
summary: NumPy provides fast n-dimensional arrays with vectorised operations and broadcasting — the numerical foundation under pandas, scikit-learn, PyTorch and nearly all AI code in Python.
difficulty: beginner
minutes: 60
prerequisites: [python-collections, python-functions, vectors-matrices]
visualizations: [vector-transform]
next: pandas
tags: [numpy, arrays, vectorization, broadcasting, indexing, linear algebra, performance]
practice:
  - q: "Create a 3×4 array of the numbers 0–11, then extract (a) the second row, (b) the last column, (c) every element greater than 5."
    solution: "A = np.arange(12).reshape(3, 4). (a) A[1] → [4 5 6 7]. (b) A[:, -1] → [3 7 11]. (c) A[A > 5] → [6 7 8 9 10 11]."
  - q: "What are the shapes of the results of: (3,1)+(1,4), (5,3)+(3,), (2,3)+(2,)? Which one fails?"
    solution: "(3,1)+(1,4) → (3,4). (5,3)+(3,) → (5,3). (2,3)+(2,) fails: trailing dims 3 and 2 differ and neither is 1. Fix with b[:, None] → shape (2,1)."
  - q: "Normalise each row of a matrix X to unit L2 length without loops, safely handling zero rows."
    solution: "n = np.linalg.norm(X, axis=1, keepdims=True); Xn = X / np.where(n == 0, 1, n). keepdims keeps shape (n, 1) so division broadcasts per row."
  - q: "Explain why b = A[:, 0]; b[0] = 99 modifies A, but c = A[[0, 1], 0]; c[0] = 99 does not."
    solution: "Basic slicing returns a view sharing A's memory, so writes go through. Fancy (integer-array) indexing returns a copy. Use .copy() whenever you need independence, and np.shares_memory to check."
interview:
  - q: "Why is NumPy faster than Python lists for numeric work?"
    a: "Arrays store elements of one dtype contiguously in memory, not as pointers to boxed Python objects. Operations run as compiled C loops (often SIMD, with BLAS/LAPACK for linear algebra) instead of interpreted bytecode with per-element type checks. Vectorised code also has much less function-call overhead. Typical speedups are 10–100×."
  - q: "Explain broadcasting rules."
    a: "Compare shapes from the trailing dimension backwards. Two dimensions are compatible if they're equal or one of them is 1; missing leading dimensions are treated as 1. The size-1 dimensions are stretched virtually, without copying, to match. If any pair is incompatible, NumPy raises an error. Example: (n, d) − (d,) subtracts a per-column vector from every row."
  - q: "What's the difference between a view and a copy, and why does it matter?"
    a: "A view shares the underlying buffer (slicing, reshape when possible, transpose), so modifying it changes the original, and it's free to create. A copy has its own memory (fancy/boolean indexing, .copy(), many arithmetic results). Bugs arise when preprocessing modifies a view of the raw data, or when code assumes it got a copy. Memory blow-ups arise from unnecessary copies of large arrays."
  - q: "How would you compute pairwise distances between 10k query vectors and 1M database vectors?"
    a: "Not with broadcasting (10k×1M×d intermediate would need terabytes). Use ‖a−b‖² = ‖a‖² + ‖b‖² − 2a·b with a matrix multiplication, processing the database in chunks to bound memory, using float32, and keeping a running top-k with np.argpartition. At that scale, use FAISS or another ANN library."
quiz:
  - kind: mcq
    prompt: "np.zeros((3, 4)).shape is:"
    options: ["(4, 3)", "(3, 4)", "12", "(3,)"]
    answer: 1
    explanation: "Shape is (rows, columns) = (3, 4)."
  - kind: mcq
    prompt: "What is the result shape of A @ B for A (2, 3) and B (3, 5)?"
    options: ["(3, 3)", "(2, 5)", "(5, 2)", "Error"]
    answer: 1
    explanation: "Inner dimensions (3) must match; the result is (2, 5)."
  - kind: numeric
    prompt: "np.arange(10)[2:8:2].sum() = ?"
    answer: 12
    tolerance: 0
    explanation: "Elements 2, 4, 6 → sum 12."
  - kind: mcq
    prompt: "X has shape (100, 5). X.mean(axis=0) has shape:"
    options: ["(100,)", "(5,)", "(1,)", "(100, 5)"]
    answer: 1
    explanation: "axis=0 reduces over rows, leaving one value per column."
  - kind: mcq
    prompt: "Which operation returns a view (shares memory) rather than a copy?"
    options: ["A[[0, 2]]", "A[A > 0]", "A[1:3]", "A.copy()"]
    answer: 2
    explanation: "Basic slicing returns a view; fancy and boolean indexing return copies."
  - kind: mcq
    prompt: "Adding arrays of shapes (4, 1) and (3,) gives:"
    options: ["Error", "(4, 3)", "(3, 4)", "(4,)"]
    answer: 1
    explanation: "(3,) is treated as (1, 3); (4,1) and (1,3) broadcast to (4, 3)."
---

## [overview] Concept overview

**NumPy** is Python's library for fast numerical computing. Its core object, the **ndarray**, is a grid of values of one type (e.g. `float32`) with a **shape** such as `(batch, features)`. Operations act on whole arrays at once — **vectorisation** — and arrays of different shapes combine automatically through **broadcasting**.

Every major AI library speaks NumPy's language: pandas columns are NumPy arrays, scikit-learn takes arrays as input, and PyTorch tensors mirror NumPy's API almost exactly. Fluency in shapes, axes, indexing and broadcasting is the most practical skill in day-to-day AI engineering.

## [problem] What problem does it solve?

Pure Python is slow for numbers: a list of a million floats is a million separate Python objects, and a `for` loop over them executes interpreted bytecode for every element. Machine learning needs millions to billions of arithmetic operations on vectors and matrices. NumPy stores numbers compactly and runs the loops in optimised compiled code, often 10–100× faster, with concise mathematical syntax.

## [why] Why should an AI Engineer learn it?

- Data preprocessing, feature engineering, metrics, embeddings and similarity search are all array manipulations.
- **Shape bugs** are the most common errors in ML code; understanding axes and broadcasting prevents them.
- PyTorch/JAX tensors follow the same rules — learn once, use everywhere.
- Vectorised thinking is essential for writing code that scales, and it's tested in coding interviews.

## [easy] Easy explanation

A Python list is like a bag of separately wrapped items: flexible, but you must unwrap each one to work on it. A NumPy array is like an egg carton: every slot holds the same kind of thing, neatly in a row, so a machine can process the whole carton in one go.

Instead of writing "for each number, multiply by 2", you write `a * 2` and NumPy does it for every element at machine speed. If you add a row of 3 numbers to a 1000×3 table, NumPy automatically adds that row to every one of the 1000 rows — that's broadcasting.

## [analogy] Real-world analogy

A spreadsheet. Applying a formula to an entire column at once is vectorisation. Copying one "tax rate" cell down across every row without actually duplicating it is broadcasting. Selecting rows where `amount > 100` is boolean indexing. NumPy is a programmable, very fast spreadsheet engine without the GUI.

## [technical] Detailed technical explanation

**The ndarray**
- `dtype`: element type (`float64` default, `float32` common in ML, `int64`, `bool`).
- `shape`: tuple of dimension sizes; `ndim` = number of axes; `size` = total elements.
- `strides`: bytes to step along each axis — how views like transposes and slices are free.

**Creating arrays:** `np.array(list)`, `np.zeros`, `np.ones`, `np.full`, `np.arange`, `np.linspace`, `np.eye`, `rng = np.random.default_rng(seed)` then `rng.normal(size=...)`.

**Indexing**
- Basic: `A[i, j]`, slices `A[1:3, ::2]` → **views**.
- Fancy: `A[[0, 2, 5]]`, `A[rows, cols]` → **copies**.
- Boolean masks: `A[A > 0]`, `np.where(cond, x, y)` → copies.
- `None` / `np.newaxis` inserts an axis of size 1: `v[:, None]` turns shape `(n,)` into `(n, 1)`.

**Axes and reductions.** `A.sum(axis=0)` collapses rows (one result per column); `axis=1` collapses columns. `keepdims=True` keeps the reduced axis with size 1 so results broadcast back.

**Broadcasting rules**
1. Align shapes on the right; pad the shorter one with 1s on the left.
2. Each dimension pair must be equal, or one of them must be 1.
3. Size-1 dimensions stretch virtually.

| A | B | Result |
|---|---|---|
| (n, d) | (d,) | (n, d) — per-column operation |
| (n, 1) | (1, m) | (n, m) — outer operation |
| (b, n, d) | (d, d) for `@` | (b, n, d) — batched matmul |
| (n, d) | (n,) | ❌ error → use `v[:, None]` |

**Linear algebra:** `A @ B` (matmul), `A.T`, `np.linalg.solve`, `lstsq`, `inv` (avoid), `eigh`, `svd`, `norm`. `np.einsum` expresses any contraction: `np.einsum("bij,bjk->bik", A, B)`.

**Performance tips**
- Vectorise; avoid Python loops over elements.
- Prefer `float32` for large ML arrays (half the memory).
- Pre-allocate instead of repeatedly appending (`np.append` copies everything).
- Beware huge broadcast intermediates; chunk large computations.
- Use `np.argpartition` for top-k instead of full sorting.

## [math] Mathematical explanation

NumPy maps directly onto linear-algebra notation:

| Math | NumPy |
|---|---|
| $\mathbf{x}\cdot\mathbf{y}$ | `x @ y` or `np.dot(x, y)` |
| $A\mathbf{x}$ | `A @ x` |
| $AB$ | `A @ B` |
| $A^\top$ | `A.T` |
| $\|\mathbf{x}\|_2$ | `np.linalg.norm(x)` |
| $\mathbf{x}\odot\mathbf{y}$ (element-wise) | `x * y` |
| $\mathbf{x}\mathbf{y}^\top$ (outer) | `np.outer(x, y)` or `x[:, None] * y[None, :]` |
| $\sum_i x_i$ | `x.sum()` |
| $\frac{1}{n}\sum_i \mathbf{x}_i$ (column means) | `X.mean(axis=0)` |

Note: `*` is **element-wise**, `@` is **matrix multiplication** — confusing the two is a classic bug.

## [derivation] Step-by-step derivation

**Deriving the vectorised pairwise-distance formula** (used in k-NN, k-means, retrieval).

1. For vectors $\mathbf{a}, \mathbf{b}$: $\|\mathbf{a}-\mathbf{b}\|^2 = (\mathbf{a}-\mathbf{b})\cdot(\mathbf{a}-\mathbf{b}) = \|\mathbf{a}\|^2 - 2\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2$.
2. For all pairs between rows of $A$ ($n\times d$) and $B$ ($m\times d$): $D_{ij} = \|\mathbf{a}_i\|^2 + \|\mathbf{b}_j\|^2 - 2\,\mathbf{a}_i\cdot\mathbf{b}_j$.
3. The squared norms are vectors: `(A**2).sum(1)` has shape (n,), `(B**2).sum(1)` has shape (m,).
4. All dot products at once: $AB^\top$ (n × m).
5. Broadcast: `sqA[:, None] + sqB[None, :] - 2 * A @ B.T` → (n, m).
6. Memory: the naive broadcast `A[:, None, :] - B[None, :, :]` creates an n×m×d array; the identity needs only n×m — a factor of $d$ less memory, and the matmul runs in optimised BLAS.

## [example] Solved numerical example

Standardise a small feature matrix and verify with broadcasting by hand:

$$X = \begin{bmatrix}1 & 200\\ 2 & 400\\ 3 & 600\end{bmatrix}$$

1. Column means `X.mean(axis=0)` = (2, 400) — shape (2,).
2. Column stds (population) `X.std(axis=0)` = (0.8165, 163.30).
3. `X - mean` broadcasts (3, 2) − (2,) → $\begin{bmatrix}-1 & -200\\ 0 & 0\\ 1 & 200\end{bmatrix}$.
4. Divide by std → $\begin{bmatrix}-1.2247 & -1.2247\\ 0 & 0\\ 1.2247 & 1.2247\end{bmatrix}$.

Both features now have mean 0 and std 1, so gradient descent and distance-based models treat them equally, even though the raw scales differed by 200×.

## [visual] Graphical representation

Picture shapes as boxes: a (3, 1) column and a (1, 4) row. Broadcasting stretches the column sideways and the row downwards until both fill a 3 × 4 grid, then combines them cell by cell. Reducing with `axis=0` squashes the grid vertically into one row; `axis=1` squashes it horizontally into one column.

## [simulation] Interactive simulation

Arrays are matrices, and matrices transform space. Edit the 2×2 matrix below — the same `A @ v` you write in NumPy — and watch the grid, determinant and eigenvectors change.

::viz[vector-transform]

## [python] Python implementation

A tour of the operations you'll use daily, with a timing comparison:

```python
import numpy as np, time

# --- creation, shape, dtype
A = np.arange(12).reshape(3, 4)
print(A, A.shape, A.dtype, sep="\n")

# --- indexing: views vs copies
row = A[1]            # view
cols = A[:, [0, 2]]   # copy (fancy indexing)
mask = A[A % 2 == 0]  # copy (boolean mask)
print("row:", row, " cols:\n", cols, "\n evens:", mask)
print("row shares memory with A:", np.shares_memory(row, A))

# --- reductions over axes
print("column sums:", A.sum(axis=0), " row means:", A.mean(axis=1))

# --- broadcasting: standardise columns
X = np.array([[1, 200], [2, 400], [3, 600]], dtype=float)
Z = (X - X.mean(axis=0)) / X.std(axis=0)
print("standardised:\n", np.round(Z, 4))

# --- outer operations and pairwise distances
P = np.random.default_rng(0).normal(size=(4, 3))
Q = np.random.default_rng(1).normal(size=(2, 3))
D = np.sqrt(np.maximum((P**2).sum(1)[:, None] + (Q**2).sum(1)[None, :] - 2 * P @ Q.T, 0))
print("pairwise distance matrix shape:", D.shape)
print("matches brute force:", np.allclose(D, [[np.linalg.norm(p - q) for q in Q] for p in P]))

# --- vectorised vs loop timing
x = np.random.default_rng(2).random(1_000_000)
t0 = time.perf_counter(); s_loop = sum(v * v for v in x); t1 = time.perf_counter()
s_vec = float(x @ x); t2 = time.perf_counter()
print(f"loop: {t1 - t0:.3f}s  vectorised: {t2 - t1:.5f}s  speed-up ≈ {(t1 - t0) / max(t2 - t1, 1e-9):.0f}×  equal: {np.isclose(s_loop, s_vec)}")

# --- top-k without full sort
scores = np.random.default_rng(3).random(20)
k = 3
top = np.argpartition(-scores, k)[:k]
top = top[np.argsort(-scores[top])]
print("top-3 indices:", top, "scores:", np.round(scores[top], 3))
```

A visual check with matplotlib — the softmax of a vector at different temperatures:

```python
import numpy as np
import matplotlib.pyplot as plt

logits = np.array([2.0, 1.0, 0.5, -1.0])
fig, ax = plt.subplots(figsize=(6, 3))
for T in [0.5, 1.0, 2.0]:
    z = logits / T
    p = np.exp(z - z.max()); p /= p.sum()
    ax.plot(p, marker="o", label=f"T={T}")
ax.set_xticks(range(4)); ax.set_xlabel("token"); ax.set_ylabel("probability"); ax.legend()
ax.set_title("Softmax temperature with NumPy")
plt.show()
```

## [walkthrough] Code walkthrough

- `np.arange(12).reshape(3, 4)` creates and reshapes without copying data.
- `A[1]` is a view (`np.shares_memory` → True); fancy and boolean indexing return copies.
- `axis=0` reduces down the rows (one value per column); `axis=1` across columns.
- Standardisation uses broadcasting of the (2,) mean/std vectors over the (3, 2) matrix — matching the solved example.
- The distance computation uses the identity from the derivation; `np.maximum(…, 0)` clamps tiny negative rounding errors before `sqrt`.
- The timing shows the loop vs `x @ x` gap — usually 100× or more.
- `np.argpartition` finds the top-k in O(n), then we sort only those k.
- The plot shows how dividing logits by a temperature flattens or sharpens softmax — the same knob LLM sampling exposes.

## [usecase] Practical AI application

- **Feature engineering**: scaling, clipping, log transforms, rolling statistics.
- **Embeddings**: cosine similarity, normalisation, top-k retrieval for RAG prototypes.
- **Metrics**: confusion matrices, precision/recall, ROC curves from score arrays.
- **Image data**: images are (H, W, C) arrays; augmentations are array operations.
- **Model internals**: implementing attention, softmax, gradient descent from scratch to understand them — and as the mental model for PyTorch tensors.

## [mistakes] Common mistakes

- Confusing `*` (element-wise) with `@` (matrix multiplication).
- Shape `(n,)` vs `(n, 1)` vs `(1, n)` mix-ups causing silent broadcasting into an (n, n) matrix.
- Forgetting `keepdims=True`, then failing to broadcast a reduction back.
- Mutating a **view** and corrupting the original data.
- Integer division and overflow with integer dtypes (`np.array([1, 2]) / 2` is fine, but `int8` arithmetic wraps around).
- Comparing floats with `==` instead of `np.isclose`.
- Growing arrays with `np.append` in a loop (quadratic time).
- Using the legacy global `np.random.seed` instead of `np.random.default_rng(seed)` generators.

## [summary] Summary and revision notes

- ndarray = typed, contiguous, n-dimensional; key attributes: `shape`, `dtype`, `ndim`.
- Vectorise: operations on whole arrays run in compiled code.
- Broadcasting: align right; dims equal or 1; size-1 dims stretch.
- `axis=k` reduces that axis; `keepdims=True` to broadcast back.
- Slices are views; fancy/boolean indexing returns copies.
- `@` matmul, `*` element-wise; `np.linalg` for solvers and decompositions.

## [research] Research-level notes

- **Array programming paradigm:** Harris et al., "Array programming with NumPy", *Nature* (2020) describes the design and ecosystem role.
- **Array API standard:** a common API across NumPy, CuPy, PyTorch, JAX and Dask lets the same code run on CPUs/GPUs.
- **Memory layout and performance:** C vs Fortran order, cache-friendly strides, and why `einsum` path optimisation matters for large tensor contractions.
- **Beyond NumPy:** JAX adds autodiff and XLA compilation to NumPy semantics; Numba JIT-compiles loops; CuPy runs NumPy on GPUs.
