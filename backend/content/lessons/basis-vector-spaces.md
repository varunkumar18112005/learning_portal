---
slug: basis-vector-spaces
summary: A vector space is a set of vectors closed under addition and scaling; a basis is a minimal set of directions that describes every vector in it. Changing basis is what PCA, embeddings and many model layers do.
difficulty: intermediate
minutes: 35
prerequisites: [linear-independence]
visualizations: [vector-transform]
next: eigenvalues-eigenvectors
tags: [linear algebra, basis, dimension, subspace, change of basis, coordinates]
practice:
  - q: "Is {(1, 1), (1, −1)} a basis of ℝ²? Find the coordinates of v = (3, 1) in this basis."
    solution: "Yes: two independent vectors in ℝ². Solve a(1, 1) + b(1, −1) = (3, 1): a + b = 3, a − b = 1 → a = 2, b = 1. Coordinates (2, 1)."
  - q: "Is the set of vectors (x, y, z) with x + y + z = 0 a subspace of ℝ³? What is its dimension?"
    solution: "Yes: it contains 0, and sums and scalar multiples still satisfy x + y + z = 0. It is a plane through the origin, dimension 2, with basis e.g. (1, −1, 0) and (1, 0, −1)."
  - q: "Is the set {(x, y): y = x + 1} a subspace of ℝ²?"
    solution: "No: it doesn't contain the zero vector (0 ≠ 0 + 1). Lines that don't pass through the origin are not subspaces."
interview:
  - q: "What is a basis, and why is the choice of basis important in ML?"
    a: "A basis is a set of linearly independent vectors that spans the space, so every vector has exactly one coordinate representation in it. The same data can look very different in different bases: PCA rotates to a basis where coordinates are uncorrelated and ordered by variance; the Fourier basis turns signals into frequencies; a neural layer learns a new basis (features) in which the task becomes easier, ideally linearly separable."
  - q: "What is the dimension of a vector space?"
    a: "The number of vectors in any basis of it (all bases of a space have the same size). ℝⁿ has dimension n. The embeddings of a model with d_model = 768 live in a 768-dimensional space, although the data may lie near a much lower-dimensional subspace or manifold."
quiz:
  - kind: mcq
    prompt: "A basis of a vector space must be:"
    options: ["Orthogonal", "Linearly independent and spanning", "Made of unit vectors", "Infinite"]
    answer: 1
    explanation: "Orthogonal and unit-length are nice extras (an orthonormal basis), not requirements."
  - kind: numeric
    prompt: "How many vectors are in any basis of ℝ⁴?"
    answer: 4
    tolerance: 0
    explanation: "Dimension = size of any basis."
  - kind: mcq
    prompt: "Which of these is a subspace of ℝ²?"
    options: ["The line y = 2x", "The line y = 2x + 1", "The unit circle", "The first quadrant"]
    answer: 0
    explanation: "Only the line through the origin is closed under addition and scaling."
  - kind: mcq
    prompt: "In the standard basis of ℝ³, the coordinates of (4, −2, 7) are:"
    options: ["(1, 1, 1)", "(4, −2, 7)", "(7, −2, 4)", "Undefined"]
    answer: 1
    explanation: "Standard-basis coordinates are just the entries."
---

## [overview] What are vector spaces and bases?

A **vector space** is a collection of vectors where you can add any two and scale any one by a number, and you always stay inside the collection. $\mathbb{R}^n$ (all lists of n real numbers) is the main example.

A **subspace** is a vector space sitting inside a bigger one, such as a plane through the origin in $\mathbb{R}^3$.

A **basis** is a set of vectors that is:

1. **linearly independent** (no redundancy), and
2. **spanning** (combinations of them reach every vector in the space).

Every vector then has **exactly one** set of **coordinates** in that basis. The number of basis vectors is the **dimension**.

## [why] Why this matters for AI engineers

- **Features are coordinates in a basis.** Choosing a better basis can make a problem easy. PCA picks the basis of maximum variance; a neural network layer learns its own basis.
- **Embedding spaces** (word, sentence, image embeddings) are vector spaces; directions in them can carry meaning (e.g. a "gender" or "sentiment" direction).
- **Dimensionality**: knowing the real dimension of your data tells you how much you can compress it.
- **Change of basis** is the language behind eigendecomposition, SVD, Fourier transforms and whitening.

## [intuition] The intuition

A basis is like a coordinate system or a set of measuring sticks. The standard basis in 2-D is "1 step east" $\mathbf{e}_1 = (1, 0)$ and "1 step north" $\mathbf{e}_2 = (0, 1)$. The point (3, 2) means "3 east, 2 north".

But you could measure with different sticks, say "north-east" (1, 1) and "south-east" (1, −1). The **same point** now has different coordinates: (3, 1) becomes 2 × north-east + 1 × south-east. The point didn't move; only the description changed.

Machine learning is often about finding the right sticks: a basis in which the pattern you care about is simple.

::viz[vector-transform]

In the simulation, the columns of the matrix are where the basis arrows $\mathbf{e}_1$ and $\mathbf{e}_2$ are sent. A matrix *is* a description of a new basis.

## [technical] How it works

### Vector space axioms (informally)

Closed under addition and scalar multiplication, contains a zero vector, and the usual algebra rules hold (associativity, distributivity, etc.).

**Subspace test**: a subset $S$ is a subspace if it contains $\mathbf{0}$ and is closed under addition and scalar multiplication. Lines and planes **through the origin** pass; shifted lines, circles and quadrants fail.

### Coordinates and change of basis

Put basis vectors as columns of a matrix $\mathbf{B} = [\mathbf{b}_1 \cdots \mathbf{b}_n]$. If $\mathbf{c}$ holds the coordinates of $\mathbf{v}$ in that basis:

$$\mathbf{v} = \mathbf{B}\mathbf{c} \quad\Longleftrightarrow\quad \mathbf{c} = \mathbf{B}^{-1}\mathbf{v}$$

If the basis is **orthonormal** (perpendicular unit vectors), $\mathbf{B}^{-1} = \mathbf{B}^\top$ and each coordinate is just a dot product: $c_i = \mathbf{b}_i \cdot \mathbf{v}$. That's why orthonormal bases (as in PCA) are so convenient.

### Four fundamental subspaces of a matrix A (m × n)

| Subspace | Lives in | Dimension |
|---|---|---|
| Column space (all $\mathbf{A}\mathbf{x}$) | $\mathbb{R}^m$ | r |
| Null space ($\mathbf{A}\mathbf{x} = 0$) | $\mathbb{R}^n$ | n − r |
| Row space | $\mathbb{R}^n$ | r |
| Left null space | $\mathbb{R}^m$ | m − r |

where r is the rank.

## [simple] A simple program to start with

Basis vectors are the building blocks from which you can make every other vector.

```python
import numpy as np

right = np.array([1, 0])
up = np.array([0, 1])

point = 3 * right + 2 * up
print(point)
```

```output
[3 2]
```

**What it does:** Take 3 steps to the right and 2 steps up, and you reach the point (3, 2). With only `right` and `up`, you can reach any point on the page.

## [example] Worked example

Basis $\mathbf{b}_1 = (1, 1)$, $\mathbf{b}_2 = (1, -1)$. Find the coordinates of $\mathbf{v} = (3, 1)$.

1. $\mathbf{B} = \begin{bmatrix} 1 & 1 \\ 1 & -1 \end{bmatrix}$, $\det\mathbf{B} = -2 \ne 0$, so it is a valid basis.
2. $\mathbf{B}^{-1} = \frac{1}{-2}\begin{bmatrix} -1 & -1 \\ -1 & 1 \end{bmatrix} = \begin{bmatrix} 0.5 & 0.5 \\ 0.5 & -0.5 \end{bmatrix}$.
3. $\mathbf{c} = \mathbf{B}^{-1}\mathbf{v} = (0.5\cdot3 + 0.5\cdot1,\ 0.5\cdot3 - 0.5\cdot1) = (2, 1)$.
4. Check: $2(1, 1) + 1(1, -1) = (3, 1)$ ✓.

Normalising the basis to unit length, $\frac{1}{\sqrt2}(1, 1)$ and $\frac{1}{\sqrt2}(1, -1)$, makes it orthonormal; then coordinates are dot products: $(3 + 1)/\sqrt2 \approx 2.83$ and $(3 - 1)/\sqrt2 \approx 1.41$.

## [python_full] Full program (longer)

```python
import numpy as np

B = np.array([[1.0, 1.0], [1.0, -1.0]])        # basis vectors as columns
v = np.array([3.0, 1.0])
c = np.linalg.solve(B, v)                       # coordinates in basis B
print("coordinates in B:", c, " reconstruct:", B @ c)

# Orthonormal basis: coordinates are dot products, B^-1 = B^T
Q = B / np.linalg.norm(B, axis=0)
print("Q^T Q = I ?", np.allclose(Q.T @ Q, np.eye(2)))
print("coordinates in Q:", (Q.T @ v).round(4))

# Data that lives in a 2-D subspace of R^3
rng = np.random.default_rng(0)
basis = np.array([[1, -1, 0], [1, 0, -1]], dtype=float)   # x + y + z = 0 plane
points = rng.normal(size=(200, 2)) @ basis
print("ambient dimension:", points.shape[1], " rank of data:", np.linalg.matrix_rank(points))
print("every point satisfies x+y+z=0:", np.allclose(points.sum(axis=1), 0))

# Find an orthonormal basis of that subspace with SVD
_, s, Vt = np.linalg.svd(points, full_matrices=False)
print("singular values:", s.round(3))
print("orthonormal basis of the plane:\n", Vt[:2].round(3))
```

## [mistakes] Common mistakes

- **Thinking a basis must be perpendicular.** Any independent spanning set works; orthonormal bases are just convenient.
- **Calling a shifted line or plane a subspace.** It must pass through the origin.
- **Confusing the data's ambient dimension with its intrinsic dimension.** 768-dimensional embeddings may effectively occupy far fewer dimensions.
- **Inverting a non-orthogonal basis matrix by transposing it.** $\mathbf{B}^{-1} = \mathbf{B}^\top$ only for orthonormal bases.

## [summary] Key takeaways

- A vector space is closed under addition and scaling; a subspace must contain the origin.
- A basis is independent and spanning; its size is the dimension.
- Coordinates depend on the basis: $\mathbf{v} = \mathbf{B}\mathbf{c}$.
- Orthonormal bases make coordinates simple dot products. PCA, SVD and learned features are all changes of basis.
