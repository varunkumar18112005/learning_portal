---
slug: linear-independence
summary: Vectors are linearly independent when none of them can be built from the others. This idea defines dimension, explains redundant features, and underpins bases, rank and invertibility.
difficulty: beginner
minutes: 30
prerequisites: [vectors-matrices, matrix-multiplication]
visualizations: [vector-transform]
next: basis-vector-spaces
tags: [linear algebra, linear combination, span, independence, multicollinearity]
practice:
  - q: "Are (1, 2) and (3, 6) independent? What about (1, 2) and (2, 1)?"
    solution: "(3, 6) = 3·(1, 2), so the first pair is dependent. (2, 1) is not a multiple of (1, 2), so the second pair is independent (det [[1, 2], [2, 1]] = −3 ≠ 0)."
  - q: "Show that (1, 0, 1), (0, 1, 1) and (1, 1, 2) are dependent by finding the coefficients."
    solution: "(1, 1, 2) = 1·(1, 0, 1) + 1·(0, 1, 1). So 1·v1 + 1·v2 − 1·v3 = 0 with non-zero coefficients: dependent."
  - q: "Can 4 vectors in ℝ³ be independent?"
    solution: "No. ℝ³ has dimension 3, so any set of more than 3 vectors in it is dependent."
interview:
  - q: "Define linear independence and give an ML example where it fails."
    a: "Vectors v1..vk are independent if c1v1 + ... + ckvk = 0 only when all ci = 0, i.e. none is a combination of the others. It fails with redundant features: a length stored in both cm and m, or all one-hot dummy columns together with an intercept (they sum to the intercept column). Regression coefficients are then not unique and become unstable."
  - q: "How would you detect near-dependent features in a dataset?"
    a: "Look at the correlation matrix for pairs close to ±1, compute variance inflation factors (VIF above 5–10 is a warning), check the condition number of the standardised XᵀX, or inspect the singular values of the standardised data: very small ones indicate near-dependence."
quiz:
  - kind: mcq
    prompt: "Vectors are linearly dependent if:"
    options: ["They are all non-zero", "At least one is a linear combination of the others", "They are orthogonal", "They have different lengths"]
    answer: 1
    explanation: "That is the definition."
  - kind: mcq
    prompt: "Any set containing the zero vector is:"
    options: ["Independent", "Dependent", "A basis", "Orthogonal"]
    answer: 1
    explanation: "1·0 = 0 is a non-trivial combination giving zero."
  - kind: numeric
    prompt: "What is the maximum number of linearly independent vectors in ℝ⁵?"
    answer: 5
    tolerance: 0
    explanation: "The dimension of the space."
  - kind: mcq
    prompt: "A square matrix A has independent columns. Then:"
    options: ["det(A) = 0", "A is invertible", "A has rank 0", "A is symmetric"]
    answer: 1
    explanation: "Independent columns ⇔ full rank ⇔ invertible."
---

## [overview] What is linear independence?

A **linear combination** of vectors $\mathbf{v}_1, \dots, \mathbf{v}_k$ is any sum $c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \dots + c_k\mathbf{v}_k$ with scalar weights $c_i$.

The vectors are **linearly independent** if the only way to make the zero vector is with all weights zero:

$$c_1\mathbf{v}_1 + \dots + c_k\mathbf{v}_k = \mathbf{0} \;\Rightarrow\; c_1 = \dots = c_k = 0$$

Otherwise they are **dependent**: at least one vector can be written using the others, so it is redundant.

The **span** of a set of vectors is everything you can reach with linear combinations of them.

## [why] Why this matters for AI engineers

- **Multicollinearity**: dependent (or nearly dependent) features make linear model coefficients unstable or undefined.
- **Dimension and rank** are defined by counting independent vectors.
- **Embeddings** of dimension d can hold at most d independent directions, which limits what a model can encode linearly.
- **Invertibility**: a square matrix can be inverted exactly when its columns are independent.

## [intuition] The intuition

Think of each vector as a "move" you're allowed to make.

- With one move, "go east", you can only reach points on a line.
- Add "go north" and you can reach the whole plane: the two moves are independent.
- Add "go north-east" (= east + north) and you reach nothing new. The third move is redundant, so the set is dependent.

In data terms: storing a length in both centimetres and metres gives you the same information twice. Those two columns are dependent.

::viz[vector-transform]

In the simulation, the matrix's columns are where the two basis arrows land. When they point along the same line they're dependent, and the grid collapses.

## [technical] How it works

### Tests for independence

For vectors in $\mathbb{R}^n$, stack them as the columns of a matrix $\mathbf{V}$:

- They are independent ⇔ $\mathbf{V}\mathbf{c} = \mathbf{0}$ has only the solution $\mathbf{c} = \mathbf{0}$ ⇔ $\text{rank}(\mathbf{V}) = k$ (the number of vectors).
- If $\mathbf{V}$ is square: independent ⇔ $\det\mathbf{V} \neq 0$.

### Rules of thumb

- Two vectors are dependent ⇔ one is a scalar multiple of the other.
- Any set containing $\mathbf{0}$ is dependent.
- More than $n$ vectors in $\mathbb{R}^n$ are always dependent.
- Non-zero **orthogonal** vectors are always independent.

### Near-dependence in real data

Real features are rarely *exactly* dependent but are often **nearly** so (correlation 0.99). The symptoms are the same, only milder: huge, unstable coefficients and large standard errors. Detect it with the **condition number** or the **variance inflation factor**:

$$\text{VIF}_j = \frac{1}{1 - R_j^2}$$

where $R_j^2$ is the R² from regressing feature j on all the other features. A VIF above 5–10 is a warning sign.

## [simple] A simple program to start with

Two vectors are dependent when one is only a multiple of the other.

```python
def are_independent(a, b):
    return a[0] * b[1] - a[1] * b[0] != 0

print(are_independent([1, 0], [0, 1]))
print(are_independent([1, 2], [3, 6]))
```

```output
True
False
```

**What it does:** `[3, 6]` is 3 times `[1, 2]`, so it points in the same direction and the answer is `False`. The first pair points in two different directions, so it is `True`.

## [example] Worked example

Are $\mathbf{v}_1 = (1, 0, 1)$, $\mathbf{v}_2 = (0, 1, 1)$, $\mathbf{v}_3 = (1, 1, 2)$ independent?

Solve $c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + c_3\mathbf{v}_3 = \mathbf{0}$:

- First coordinate: $c_1 + c_3 = 0$
- Second: $c_2 + c_3 = 0$
- Third: $c_1 + c_2 + 2c_3 = 0$

From the first two: $c_1 = c_2 = -c_3$. Substitute into the third: $-2c_3 + 2c_3 = 0$, which is true for **any** $c_3$. Pick $c_3 = -1$: then $c_1 = c_2 = 1$. So $\mathbf{v}_1 + \mathbf{v}_2 - \mathbf{v}_3 = \mathbf{0}$: **dependent**. Their span is only a plane, not all of $\mathbb{R}^3$.

## [python_full] Full program (longer)

```python
import numpy as np

def independent(*vectors):
    V = np.column_stack(vectors)
    return np.linalg.matrix_rank(V) == V.shape[1]

print(independent([1, 2], [3, 6]))                   # False: multiple
print(independent([1, 2], [2, 1]))                   # True
print(independent([1, 0, 1], [0, 1, 1], [1, 1, 2]))  # False: v3 = v1 + v2

# Variance inflation factors for near-dependent features
rng = np.random.default_rng(0)
n = 300
a = rng.normal(size=n)
b = a + 0.05 * rng.normal(size=n)     # almost a copy of a
c = rng.normal(size=n)
X = np.c_[a, b, c]

def vif(X, j):
    y = X[:, j]
    others = np.c_[np.ones(len(X)), np.delete(X, j, axis=1)]
    coef, *_ = np.linalg.lstsq(others, y, rcond=None)
    resid = y - others @ coef
    r2 = 1 - resid.var() / y.var()
    return 1 / (1 - r2)

for j, name in enumerate("abc"):
    print(f"VIF({name}) = {vif(X, j):8.1f}")
print("correlation(a, b) =", round(np.corrcoef(a, b)[0, 1], 4))
```

## [mistakes] Common mistakes

- **Only checking pairs.** Three vectors can be dependent even when no two are multiples of each other (as in the example). Use rank, not pairwise checks.
- **Treating high correlation as harmless.** Near-dependence inflates coefficient variance and makes interpretations unreliable.
- **One-hot encoding with an intercept and all categories** (the dummy-variable trap).
- **Confusing linear independence with statistical independence.** Linear independence is about vectors; statistical independence is about random variables.

## [summary] Key takeaways

- Independent means no vector is a combination of the others; only the all-zero combination gives zero.
- Test with rank (or the determinant for square matrices).
- At most n independent vectors fit in $\mathbb{R}^n$.
- Dependent or nearly dependent features cause unstable models; detect them with condition numbers or VIF.
