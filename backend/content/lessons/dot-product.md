---
slug: dot-product
summary: The dot product multiplies two vectors into one number that measures how much they point the same way. It is the core of cosine similarity, semantic search, attention scores and every neuron's weighted sum.
difficulty: beginner
minutes: 30
prerequisites: [vectors-matrices]
visualizations: [dot-product]
next: norms-distances
tags: [linear algebra, dot product, cosine similarity, projection, embeddings]
practice:
  - q: "Compute a·b and the angle between a = (1, 2, 2) and b = (2, 0, 1)."
    solution: "a·b = 2 + 0 + 2 = 4. |a| = 3, |b| = √5 ≈ 2.236. cos θ = 4/(3·2.236) ≈ 0.596, θ ≈ 53.4°."
  - q: "A neuron has weights w = (0.5, −1, 2) and bias 0.1. What is its pre-activation for x = (2, 1, 0.5)?"
    solution: "w·x + b = 0.5·2 + (−1)·1 + 2·0.5 + 0.1 = 1 − 1 + 1 + 0.1 = 1.1."
  - q: "Three document embeddings (already unit length) are d1 = (0.6, 0.8), d2 = (1, 0), d3 = (0, 1). Rank them by cosine similarity to the query q = (0.8, 0.6)."
    solution: "q·d1 = 0.48 + 0.48 = 0.96, q·d2 = 0.8, q·d3 = 0.6. Ranking: d1, d2, d3."
interview:
  - q: "What is cosine similarity and why is it preferred over raw dot product for embeddings?"
    a: "cos(a, b) = a·b / (|a||b|), the cosine of the angle between the vectors, in [−1, 1]. It ignores vector length and compares only direction. Raw dot products favour long vectors (e.g. frequent words, long documents) regardless of meaning. Many systems L2-normalise embeddings once so that the dot product equals cosine similarity and can use fast inner-product search."
  - q: "Where does the dot product appear inside a transformer?"
    a: "Attention scores are scaled dot products between queries and keys, QKᵀ/√d_k, measuring how relevant each token is to each other token. Every linear layer computes dot products between inputs and weight rows. The final logits are dot products between the hidden state and each vocabulary embedding."
quiz:
  - kind: numeric
    prompt: "(1, 2, 3) · (4, −5, 6) = ?"
    answer: 12
    tolerance: 0
    explanation: "4 − 10 + 18 = 12."
  - kind: mcq
    prompt: "If a·b < 0, the angle between a and b is:"
    options: ["Less than 90°", "Exactly 90°", "More than 90°", "0°"]
    answer: 2
    explanation: "cos θ < 0 ⇒ obtuse angle: they point in broadly opposite directions."
  - kind: numeric
    prompt: "Cosine similarity of (3, 4) and (6, 8)?"
    answer: 1
    tolerance: 0.001
    explanation: "Same direction, so cosine = 1."
  - kind: mcq
    prompt: "Why divide attention scores by √d_k?"
    options: ["To make them positive", "To keep their variance from growing with dimension, so softmax doesn't saturate", "To normalise the vectors", "To save memory"]
    answer: 1
    explanation: "Dot products of random d-dimensional vectors have variance ∝ d."
---

## [overview] What is the dot product?

The **dot product** of two vectors of the same length multiplies matching entries and adds them up:

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \dots + a_nb_n$$

It also has a geometric form:

$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$$

where $\theta$ is the angle between the vectors. Dividing out the lengths gives **cosine similarity**:

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

## [why] Why this matters for AI engineers

- **Every neuron** computes a dot product: $z = \mathbf{w}\cdot\mathbf{x} + b$.
- **Semantic search and RAG** rank documents by the cosine similarity between query and document embeddings.
- **Attention** scores tokens with dot products of queries and keys.
- **Recommendation**: predicted rating = user vector · item vector.
- **Matrix multiplication** is just many dot products at once.

## [intuition] The intuition

The dot product measures **agreement**.

- Vectors pointing the same way → large positive number.
- Perpendicular → zero (they have nothing in common).
- Opposite directions → negative.

Think of a shopping list scored against your preferences: multiply how much you want each item by how much the store has of it, and add up. High score means a good match. A neuron does the same: it scores how well the input matches the pattern stored in its weights.

::viz[dot-product]

Drag the two vectors and watch the dot product, the angle, the cosine similarity and the projection change together.

## [technical] How it works

### Properties

- Commutative: $\mathbf{a}\cdot\mathbf{b} = \mathbf{b}\cdot\mathbf{a}$.
- Distributive: $\mathbf{a}\cdot(\mathbf{b} + \mathbf{c}) = \mathbf{a}\cdot\mathbf{b} + \mathbf{a}\cdot\mathbf{c}$.
- Scaling: $(k\mathbf{a})\cdot\mathbf{b} = k(\mathbf{a}\cdot\mathbf{b})$.
- Self dot product = squared length: $\mathbf{a}\cdot\mathbf{a} = \|\mathbf{a}\|^2$.
- In matrix notation: $\mathbf{a}\cdot\mathbf{b} = \mathbf{a}^\top\mathbf{b}$.

### Projection

The length of $\mathbf{b}$'s shadow on the direction of $\mathbf{a}$ is $\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|}$. If $\mathbf{a}$ is a unit vector, the dot product *is* that length.

### Cosine similarity vs dot product vs distance

| Measure | Range | Sensitive to length? |
|---|---|---|
| Dot product | $(-\infty, \infty)$ | yes |
| Cosine similarity | $[-1, 1]$ | no |
| Euclidean distance | $[0, \infty)$ | yes |

For **unit vectors** all three agree: $\|\mathbf{a} - \mathbf{b}\|^2 = 2 - 2\,\mathbf{a}\cdot\mathbf{b}$. That's why vector databases often normalise embeddings and use inner-product search.

### Scaled dot-product attention

$$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}$$

The $\sqrt{d_k}$ keeps the scores' variance about 1: the dot product of two random vectors with unit-variance entries has variance $d_k$.

## [simple] A simple program to start with

Multiply the matching numbers, then add the results.

```python
quantities = [2, 1, 3]
prices = [10, 50, 5]

total = 0
for quantity, price in zip(quantities, prices):
    total = total + quantity * price

print("Total bill:", total)
```

```output
Total bill: 85
```

**What it does:** `zip` takes one number from each list at a time. 2×10 + 1×50 + 3×5 = 85. A shopping bill is a dot product.

## [example] Worked example: semantic search

Query embedding $\mathbf{q} = (0.8, 0.6)$. Documents (unit length): $\mathbf{d}_1 = (0.6, 0.8)$, $\mathbf{d}_2 = (1, 0)$, $\mathbf{d}_3 = (-0.6, 0.8)$.

| Doc | $\mathbf{q}\cdot\mathbf{d}$ | Angle |
|---|---|---|
| d1 | 0.48 + 0.48 = **0.96** | 16.3° |
| d2 | 0.80 | 36.9° |
| d3 | −0.48 + 0.48 = 0.00 | 90° |

The search returns d1 first. d3 is unrelated (perpendicular).

## [python_full] Full program (longer)

```python
import numpy as np

a, b = np.array([1.0, 2.0, 2.0]), np.array([2.0, 0.0, 1.0])
dot = a @ b                      # same as np.dot(a, b) or (a * b).sum()
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print("dot:", dot, " cosine:", round(cos, 4), " angle:", round(np.degrees(np.arccos(cos)), 1), "deg")

# A neuron is a dot product plus bias
w, bias = np.array([0.5, -1.0, 2.0]), 0.1
x = np.array([2.0, 1.0, 0.5])
print("neuron pre-activation:", w @ x + bias)

# Semantic search: rank documents by cosine similarity
docs = np.array([[0.6, 0.8], [1.0, 0.0], [-0.6, 0.8]])
q = np.array([0.8, 0.6])
docs_n = docs / np.linalg.norm(docs, axis=1, keepdims=True)
scores = docs_n @ (q / np.linalg.norm(q))
print("scores:", scores.round(3), " ranking:", np.argsort(-scores))

# Why attention divides by sqrt(d)
rng = np.random.default_rng(0)
for d in (16, 256, 4096):
    Q, K = rng.normal(size=(2000, d)), rng.normal(size=(2000, d))
    raw = (Q * K).sum(axis=1)
    print(f"d={d:5d}  var(q.k)={raw.var():8.1f}  var(q.k/sqrt(d))={(raw / np.sqrt(d)).var():.2f}")
```

## [mistakes] Common mistakes

- **Comparing un-normalised embeddings with a raw dot product** when you meant cosine similarity: long vectors win unfairly.
- **Dot products of vectors of different lengths (dimensions)**: undefined; check shapes.
- **Thinking a dot product of 0 means one vector is zero.** It means they are perpendicular.
- **Forgetting the √d scaling** when implementing attention from scratch: softmax saturates and gradients vanish.

## [summary] Key takeaways

- $\mathbf{a}\cdot\mathbf{b} = \sum a_ib_i = \|\mathbf{a}\|\|\mathbf{b}\|\cos\theta$.
- Positive = similar direction, zero = perpendicular, negative = opposite.
- Cosine similarity removes length; for unit vectors dot product = cosine.
- Neurons, attention, search and recommenders are all built on dot products.
