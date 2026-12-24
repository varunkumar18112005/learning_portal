---
slug: norms-distances
summary: Norms measure the size of a vector; distances measure how far apart two vectors are. Choosing L1, L2, L∞ or cosine distance shapes how k-NN, clustering, regularisation and vector search behave.
difficulty: beginner
minutes: 30
prerequisites: [dot-product]
visualizations: [knn]
next: functions-graphs
tags: [linear algebra, norms, l1, l2, euclidean, manhattan, cosine distance]
practice:
  - q: "For x = (3, −4, 0), compute the L1, L2 and L∞ norms."
    solution: "L1 = 3 + 4 + 0 = 7. L2 = √(9 + 16) = 5. L∞ = max(3, 4, 0) = 4."
  - q: "Compute the Euclidean and Manhattan distances between p = (1, 2) and q = (4, 6)."
    solution: "Differences (3, 4). Euclidean = 5. Manhattan = 7."
  - q: "Why does L1 regularisation produce sparse weights while L2 does not?"
    solution: "The L1 penalty λ|w| has a constant-size gradient (±λ) no matter how small w is, so it pushes small weights all the way to exactly 0. The L2 penalty λw² has gradient 2λw, which shrinks as w → 0, so weights get small but rarely exactly zero. Geometrically, the L1 ball has corners on the axes where the optimum tends to land."
interview:
  - q: "Which distance metric would you use for text embeddings, and why?"
    a: "Cosine distance (or the dot product on L2-normalised vectors). Embedding magnitude often reflects things like word frequency or text length, while direction encodes meaning. Normalising also makes Euclidean distance equivalent: |a − b|² = 2 − 2cos θ for unit vectors."
  - q: "What is the curse of dimensionality in terms of distances?"
    a: "In high dimensions, distances between random points concentrate: the nearest and farthest neighbours are almost the same distance away, so the contrast (max − min)/min shrinks toward 0. Distance-based methods like k-NN and k-means lose discriminative power unless the data lies on a lower-dimensional structure or features are reduced/learned."
quiz:
  - kind: numeric
    prompt: "L2 norm of (5, 12)?"
    answer: 13
    tolerance: 0
    explanation: "√(25 + 144) = 13."
  - kind: numeric
    prompt: "Manhattan (L1) distance between (0, 0) and (−2, 5)?"
    answer: 7
    tolerance: 0
    explanation: "|−2| + |5| = 7."
  - kind: mcq
    prompt: "Which regulariser tends to set weights exactly to zero?"
    options: ["L2 (ridge)", "L1 (lasso)", "L∞", "None"]
    answer: 1
    explanation: "L1 promotes sparsity."
  - kind: mcq
    prompt: "Before computing Euclidean distances on features measured in different units you should:"
    options: ["Square them", "Scale/standardise the features", "Sort them", "Nothing"]
    answer: 1
    explanation: "Otherwise large-unit features dominate."
---

## [overview] What are norms and distances?

A **norm** $\|\mathbf{x}\|$ measures the size (length) of a vector. The most common ones:

| Norm | Formula | Name |
|---|---|---|
| $L_2$ | $\sqrt{\sum x_i^2}$ | Euclidean length |
| $L_1$ | $\sum \lvert x_i \rvert$ | Manhattan / taxicab |
| $L_\infty$ | $\max_i \lvert x_i \rvert$ | max / Chebyshev |
| $L_p$ | $\left(\sum \lvert x_i\rvert^p\right)^{1/p}$ | general family |

A **distance** between two vectors is the norm of their difference: $d(\mathbf{a}, \mathbf{b}) = \|\mathbf{a} - \mathbf{b}\|$.

**Cosine distance** $1 - \cos\theta$ compares directions instead of positions.

## [why] Why this matters for AI engineers

- **k-NN, k-means, DBSCAN** and **vector databases** are built on a distance function; the choice changes the results.
- **Regularisation**: L2 (ridge, weight decay) and L1 (lasso) penalties are norms of the weight vector.
- **Losses**: MSE is a squared L2 norm of the errors; MAE is an L1 norm.
- **Gradient clipping** limits the L2 norm of the gradient to stabilise training.
- **Normalisation layers** and embedding normalisation use norms.

## [intuition] The intuition

Picture walking from one corner to another in a city:

- **L2 (Euclidean)**: as the crow flies, straight line.
- **L1 (Manhattan)**: walking along the street grid, east then north.
- **L∞**: only the single biggest difference counts (like a king's moves on a chessboard).

The "unit circle" (all points at distance 1) looks different for each: a circle for L2, a diamond for L1, a square for L∞. That diamond shape, with corners on the axes, is why L1 regularisation pushes weights to exactly zero.

::viz[knn]

In the k-NN simulation, the class of a new point depends on which training points are "nearest", and that depends on the distance you use and on how the features are scaled.

## [technical] How it works

### What makes something a norm

1. $\|\mathbf{x}\| \ge 0$, and $= 0$ only for $\mathbf{x} = \mathbf{0}$.
2. $\|c\mathbf{x}\| = |c|\,\|\mathbf{x}\|$.
3. Triangle inequality: $\|\mathbf{x} + \mathbf{y}\| \le \|\mathbf{x}\| + \|\mathbf{y}\|$.

### Relationships

$\|\mathbf{x}\|_\infty \le \|\mathbf{x}\|_2 \le \|\mathbf{x}\|_1 \le \sqrt{n}\,\|\mathbf{x}\|_2$.

For unit vectors: $\|\mathbf{a} - \mathbf{b}\|_2^2 = 2(1 - \cos\theta)$, so Euclidean and cosine distance rank neighbours identically.

### Matrix norms

- **Frobenius norm** $\|\mathbf{A}\|_F = \sqrt{\sum A_{ij}^2}$, used in weight decay and reconstruction errors.
- **Spectral norm** $\|\mathbf{A}\|_2 = \sigma_{\max}$, the largest stretch; used in spectral normalisation for GANs.

### Other useful distances

- **Mahalanobis**: $\sqrt{(\mathbf{x} - \boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol\mu)}$, which accounts for correlations and scales (good for anomaly detection).
- **Hamming**: number of positions that differ (binary codes, strings).
- **Jaccard**: $1 - \frac{|A\cap B|}{|A\cup B|}$ for sets.

### Scaling matters

If one feature is income (0–200,000) and another is age (0–100), Euclidean distance is almost entirely income. **Standardise** features before using distance-based methods.

## [simple] A simple program to start with

There are two common ways to measure the distance between two points.

```python
import math

home = (0, 0)
school = (3, 4)

across = school[0] - home[0]
up = school[1] - home[1]

straight_line = math.sqrt(across**2 + up**2)
by_road = abs(across) + abs(up)

print("Straight line:", straight_line)
print("Along the streets:", by_road)
```

```output
Straight line: 5.0
Along the streets: 7
```

**What it does:** The straight line is called **Euclidean** distance (5). Walking along the streets is called **Manhattan** distance (3 + 4 = 7).

## [example] Worked example

Two customers: $\mathbf{a} = (\text{age } 25, \text{ income } 50{,}000)$, $\mathbf{b} = (\text{age } 60, \text{ income } 51{,}000)$.

- Raw Euclidean distance: $\sqrt{35^2 + 1000^2} \approx 1000.6$. The 35-year age gap barely registers.
- Standardise with typical std devs (age 15, income 20,000): differences become $35/15 \approx 2.33$ and $1000/20000 = 0.05$. Distance $\approx 2.33$, now driven by age, which is what really differs.

Scaling changed which feature matters by a factor of more than 40.

## [python_full] Full program (longer)

```python
import numpy as np

x = np.array([3.0, -4.0, 0.0])
print("L1:", np.linalg.norm(x, 1), " L2:", np.linalg.norm(x), " Linf:", np.linalg.norm(x, np.inf))

p, q = np.array([1.0, 2.0]), np.array([4.0, 6.0])
print("euclidean:", np.linalg.norm(p - q), " manhattan:", np.abs(p - q).sum())

def cosine_distance(a, b):
    return 1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("cosine distance (1,0) vs (1,1):", round(cosine_distance(np.array([1., 0.]), np.array([1., 1.])), 4))

# Scaling changes neighbours
a, b = np.array([25.0, 50_000.0]), np.array([60.0, 51_000.0])
std = np.array([15.0, 20_000.0])
print("raw distance:", round(np.linalg.norm(a - b), 1), " scaled:", round(np.linalg.norm((a - b) / std), 3))

# Curse of dimensionality: nearest and farthest become similar
rng = np.random.default_rng(0)
for d in (2, 10, 100, 1000):
    pts = rng.uniform(size=(500, d))
    dist = np.linalg.norm(pts - pts[0], axis=1)[1:]
    print(f"d={d:4d}  (max-min)/min = {(dist.max() - dist.min()) / dist.min():.3f}")
```

## [mistakes] Common mistakes

- **Forgetting to scale features** before k-NN, k-means or SVM with an RBF kernel.
- **Using Euclidean distance on raw embeddings** whose lengths vary a lot; normalise or use cosine.
- **Confusing squared L2 with L2.** MSE uses squared errors; this changes how strongly outliers are penalised.
- **Trusting distances in very high dimensions** without dimensionality reduction or learned representations.

## [summary] Key takeaways

- Norms measure size: L2 (straight line), L1 (sum of absolute values), L∞ (largest component).
- Distance = norm of the difference; cosine distance compares direction only.
- L1 encourages sparsity, L2 encourages small weights.
- Always scale features before distance-based methods, and beware the curse of dimensionality.
