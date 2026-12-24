---
slug: vectors-matrices
summary: Scalars, vectors, matrices and tensors are the containers every AI model uses for data, weights and predictions. Learn what each one is, how to read its shape, and how they represent real data.
difficulty: beginner
minutes: 35
prerequisites: []
visualizations: [vector-transform]
next: matrix-operations
tags: [linear algebra, vectors, matrices, tensors, shapes]
practice:
  - q: "A dataset has 500 customers and 12 features per customer. What is the shape of the data matrix X? What does X[3] represent? What does X[:, 0] represent?"
    solution: "X has shape (500, 12): one row per customer, one column per feature. X[3] is the 12-number feature vector of the fourth customer. X[:, 0] is the first feature for all 500 customers (a vector of length 500)."
  - q: "A batch of 32 colour images of size 64×64 is stored as a tensor. Give its shape in the (batch, height, width, channels) layout and count how many numbers it holds."
    solution: "Shape (32, 64, 64, 3). Number of values = 32 × 64 × 64 × 3 = 393,216."
  - q: "Write the vector from point A = (1, 2) to point B = (4, 6) and compute its length."
    solution: "B − A = (3, 4). Length = sqrt(3² + 4²) = sqrt(25) = 5."
interview:
  - q: "What is the difference between a vector, a matrix and a tensor?"
    a: "A scalar is a single number (0 dimensions). A vector is an ordered list of numbers (1 axis), a matrix is a 2-D grid (rows × columns), and a tensor generalises this to any number of axes. In deep learning, 'tensor' just means an n-dimensional array: a batch of images is a 4-D tensor (batch, channels, height, width)."
  - q: "Why do we represent data as vectors in machine learning?"
    a: "Vectors let us treat each example as a point in space, so similarity becomes distance or angle, learning becomes geometry (finding a separating plane or a direction of maximum variance), and computation becomes fast matrix arithmetic on GPUs. Text, images and audio are all converted to vectors (embeddings, pixel arrays, spectrograms) before a model can use them."
  - q: "In a linear layer y = Wx + b with 784 inputs and 128 outputs, what are the shapes of W, x, b and y?"
    a: "x is (784,), W is (128, 784), b is (128,) and y is (128,). With a batch of n examples stored as rows, X is (n, 784) and we compute X Wᵀ + b giving (n, 128)."
quiz:
  - kind: mcq
    prompt: "Which object has exactly two axes?"
    options: ["Scalar", "Vector", "Matrix", "3-D tensor"]
    answer: 2
    explanation: "A matrix has rows and columns: two axes."
  - kind: mcq
    prompt: "A matrix with shape (4, 7) has:"
    options: ["4 columns and 7 rows", "4 rows and 7 columns", "28 rows", "11 entries"]
    answer: 1
    explanation: "Shape is always (rows, columns). It has 28 entries."
  - kind: numeric
    prompt: "What is the length (L2 norm) of the vector (6, 8)?"
    answer: 10
    tolerance: 0
    explanation: "sqrt(36 + 64) = sqrt(100) = 10."
  - kind: mcq
    prompt: "In a tabular dataset stored as matrix X, a single row usually represents:"
    options: ["One feature across all examples", "One example (sample)", "The labels", "The model weights"]
    answer: 1
    explanation: "Convention: rows are examples, columns are features."
  - kind: numeric
    prompt: "How many numbers are stored in a tensor of shape (2, 3, 4)?"
    answer: 24
    tolerance: 0
    explanation: "2 × 3 × 4 = 24."
---

## [overview] What are scalars, vectors and matrices?

Everything a machine learning model touches is a collection of numbers. Linear algebra gives those collections names and rules.

- A **scalar** is a single number: a temperature (21.5), a learning rate (0.001), a loss value (0.37).
- A **vector** is an ordered list of numbers: $\mathbf{x} = (x_1, x_2, \dots, x_n)$. A house can be described by the vector (size, bedrooms, age) = (120, 3, 15).
- A **matrix** is a rectangular grid of numbers with rows and columns. A whole dataset of houses, one house per row, is a matrix.
- A **tensor** is the general name for a grid with any number of axes. A colour image is a 3-D tensor (height × width × colour channels); a batch of images is 4-D.

The single most useful habit in AI engineering is always knowing the **shape** of your data: how many axes it has and how long each axis is.

## [why] Why this matters for AI engineers

- **Data is stored this way.** A spreadsheet of customers is a matrix; a sentence becomes a matrix of token embeddings; an image is a tensor.
- **Models are made of matrices.** A neural network layer is a weight matrix plus a bias vector. GPT-style models are mostly huge matrices.
- **Shape bugs are the most common bugs.** "Shapes (32, 128) and (64, 10) not aligned" is an error you will see constantly. Understanding shapes lets you fix it in seconds.
- **Similarity search, recommendation and RAG** all rely on representing items as vectors and comparing them.

## [intuition] The intuition

Think of a vector in two ways at once:

1. **As a list of attributes.** (height = 170, weight = 65) describes a person.
2. **As an arrow or point in space.** The same numbers are coordinates: 170 along the first axis, 65 along the second.

The second view is powerful. Two similar people are two nearby points. A group of similar customers forms a cluster. A classifier is a line (or plane) that separates points of different classes. Machine learning is, to a large degree, geometry on these points.

A matrix can also be read two ways:

1. **As a table**: rows are examples, columns are features.
2. **As a transformation**: multiplying a vector by a matrix moves, rotates, stretches or squashes it. That is exactly what a neural network layer does to its input.

::viz[vector-transform]

Use the simulation above: edit the 2×2 matrix and watch how it transforms the whole grid. Every point (vector) moves according to the same rule.

## [technical] How they work

### Notation

- Scalars: lowercase italic, $a$, $\lambda$.
- Vectors: lowercase bold, $\mathbf{x} \in \mathbb{R}^n$ means "x is a list of n real numbers". By convention vectors are **column vectors**.
- Matrices: uppercase bold, $\mathbf{A} \in \mathbb{R}^{m \times n}$ means m rows and n columns. $A_{ij}$ is the entry in row $i$, column $j$.

$$
\mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix} \qquad
\mathbf{A} = \begin{bmatrix} 1 & 2 & 0 \\ 4 & -1 & 5 \end{bmatrix} \in \mathbb{R}^{2 \times 3}
$$

### Basic vector operations

- **Addition** (same length): add element by element. $(1, 2) + (3, 4) = (4, 6)$. Geometrically: place arrows head to tail.
- **Scalar multiplication**: multiply every element. $3 \cdot (1, 2) = (3, 6)$. Geometrically: stretch the arrow.
- **Length (norm)**: $\|\mathbf{x}\| = \sqrt{x_1^2 + \dots + x_n^2}$. The Pythagorean theorem in n dimensions.
- **Difference**: $\mathbf{b} - \mathbf{a}$ is the arrow from point a to point b; its length is the distance between them.

### Shapes in real AI data

| Data | Typical shape | Meaning |
|---|---|---|
| Tabular dataset | (n_samples, n_features) | rows = examples |
| Labels | (n_samples,) | one target per example |
| Grayscale image | (28, 28) | height × width |
| Batch of colour images (PyTorch) | (batch, 3, H, W) | channels first |
| Tokenised text batch | (batch, seq_len) | token ids |
| Embedded text batch | (batch, seq_len, d_model) | one vector per token |
| Linear layer weights | (out_features, in_features) | PyTorch convention |

### Rows are examples

The convention "rows = examples, columns = features" is used by NumPy, pandas, scikit-learn and PyTorch. `X[i]` is example i; `X[:, j]` is feature j for every example. Keeping this straight prevents most shape bugs.

## [simple] A simple program to start with

A vector is a list of numbers. A matrix is a table of numbers.

```python
import numpy as np

house = np.array([120, 3, 15])      # size, bedrooms, age
print("One house:", house)
print("Size:", house[0])

houses = np.array([
    [120, 3, 15],
    [85, 2, 40],
])
print("Rows and columns:", houses.shape)
print("Second house:", houses[1])
print("All sizes:", houses[:, 0])
```

```output
One house: [120   3  15]
Size: 120
Rows and columns: (2, 3)
Second house: [85  2 40]
All sizes: [120  85]
```

**What it does:** `house` is a vector and `houses` is a matrix with one row for each house. `houses[1]` takes the second row, because counting starts at 0. `houses[:, 0]` takes the first column.

## [example] Worked example

Three houses, each with (size in m², bedrooms, age in years):

$$
\mathbf{X} = \begin{bmatrix} 120 & 3 & 15 \\ 85 & 2 & 40 \\ 200 & 5 & 2 \end{bmatrix}
$$

1. **Shape**: 3 rows (houses) × 3 columns (features) → (3, 3).
2. **Second house**: row 2 = (85, 2, 40).
3. **All sizes**: column 1 = (120, 85, 200).
4. **Difference between house 1 and house 2**: (120−85, 3−2, 15−40) = (35, 1, −25).
5. **Distance**: $\sqrt{35^2 + 1^2 + 25^2} = \sqrt{1225 + 1 + 625} = \sqrt{1851} \approx 43.0$.

Notice the distance is dominated by size and age because they have large numbers. This is why we **scale features** before using distances (see feature scaling).

## [python_full] Full program (longer)

```python
import numpy as np

# scalar, vector, matrix, tensor
lr = 0.001
x = np.array([2.0, -1.0, 3.0])            # vector, shape (3,)
X = np.array([[120, 3, 15],
              [85, 2, 40],
              [200, 5, 2]], dtype=float)  # matrix, shape (3, 3)
images = np.zeros((32, 64, 64, 3))        # batch of images, 4-D tensor

print("x shape:", x.shape, " ndim:", x.ndim)
print("X shape:", X.shape, " ndim:", X.ndim)
print("images shape:", images.shape, " numbers stored:", images.size)

print("house 2:", X[1])
print("all sizes:", X[:, 0])

diff = X[0] - X[1]
print("difference:", diff)
print("distance:", round(np.linalg.norm(diff), 2))

# vector arithmetic
a, b = np.array([1, 2]), np.array([3, 4])
print("a + b =", a + b, "  3a =", 3 * a, "  |b| =", np.linalg.norm(b))
```

## [mistakes] Common mistakes

- **Mixing up (rows, columns).** Shape (4, 7) is 4 rows, 7 columns. Read shapes aloud: "4 by 7".
- **Confusing a 1-D vector with a 2-D column.** In NumPy, shape `(3,)` is not the same as `(3, 1)`. Many broadcasting surprises come from this.
- **Comparing vectors with very different scales.** Distances get dominated by the feature with the biggest numbers.
- **Forgetting the batch axis.** Models expect a batch dimension even for one example: shape `(1, n_features)`, not `(n_features,)`.

## [summary] Key takeaways

- Scalar = 0 axes, vector = 1 axis, matrix = 2 axes, tensor = any number of axes.
- A vector is both a list of attributes and a point/arrow in space; ML uses that geometry.
- A matrix is both a table of data and a transformation applied to vectors.
- Rows are examples, columns are features. Always know your shapes.
