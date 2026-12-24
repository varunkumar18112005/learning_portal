---
slug: kmeans
summary: k-means partitions data into k clusters by alternately assigning points to the nearest centroid and moving centroids to the mean of their points. Learn the objective (inertia), Lloyd's algorithm, k-means++ initialisation, choosing k (elbow, silhouette), scaling, its assumptions and failure modes, and uses such as segmentation, vector quantisation and IVF indexes.
difficulty: beginner
minutes: 40
prerequisites: [vectors-matrices, feature-scaling, ml-types]
visualizations: [kmeans]
next: hierarchical-clustering
tags: [k means, clustering, centroid, inertia, k means plus plus, elbow method, silhouette score, unsupervised learning]
practice:
  - q: "Points 1, 2, 3, 10, 11, 12 on a line; k = 2 with initial centroids 1 and 2. Run k-means until convergence."
    solution: "Iteration 1 assignment: point 1 → centroid 1; points 2, 3, 10, 11, 12 → centroid 2 (closer to 2). Update: c1 = 1, c2 = (2+3+10+11+12)/5 = 7.6. Iteration 2: points 1, 2, 3 are closer to 1 than 7.6 (3 is 2 from 1 and 4.6 from 7.6); 10, 11, 12 → 7.6. Update: c1 = 2, c2 = 11. Iteration 3: assignments unchanged → converged: clusters {1,2,3} and {10,11,12}, centroids 2 and 11."
  - q: "Why must features be scaled before k-means?"
    solution: "k-means uses Euclidean distances, so features with large numeric ranges (income in dollars) dominate those with small ranges (age, rates). Clusters would be formed almost entirely on the large-range feature. Standardise (or otherwise scale based on domain meaning) inside a pipeline."
  - q: "Describe two data shapes where k-means fails and an alternative for each."
    solution: "(1) Non-convex shapes such as concentric rings or crescents: k-means cuts them with straight boundaries — use DBSCAN, spectral or agglomerative (single linkage) clustering. (2) Clusters of very different sizes/densities or elongated (anisotropic) clusters: k-means prefers equal-sized spherical clusters — use Gaussian mixture models with full covariances, or DBSCAN/HDBSCAN for density differences."
interview:
  - q: "Explain the k-means algorithm and its objective."
    a: "k-means minimises within-cluster sum of squared distances (inertia) Σᵢ ‖xᵢ − μ_{c(i)}‖². Lloyd's algorithm alternates two steps: assign each point to its nearest centroid, then update each centroid to the mean of its assigned points. Each step can't increase the objective, so it converges, but to a local minimum that depends on initialisation; k-means++ picks spread-out initial centroids and we run multiple initialisations (n_init), keeping the lowest inertia. Complexity is O(n·k·d) per iteration."
  - q: "How do you choose k?"
    a: "Combine quantitative and practical criteria: the elbow method (inertia vs k, look for diminishing returns), silhouette score (cohesion vs separation, higher is better), Davies-Bouldin or Calinski-Harabasz indices, gap statistic, stability of clusters across bootstrap samples or seeds, and above all usefulness: can the business act on the segments, are they interpretable and large enough? There's often no single 'true' k."
quiz:
  - kind: mcq
    prompt: "In the update step, each centroid moves to:"
    options: ["A random point", "The mean of the points assigned to it", "The median of all data", "The farthest point"]
    answer: 1
    explanation: "The mean minimises squared distances."
  - kind: mcq
    prompt: "k-means++ improves:"
    options: ["The choice of k", "Initialisation, spreading out initial centroids", "Distance metrics", "Scaling"]
    answer: 1
    explanation: "Better starts → better local optima, faster convergence."
  - kind: mcq
    prompt: "Inertia always decreases as k increases, so:"
    options: ["Pick the largest k", "Don't choose k by minimising inertia alone", "k-means is broken", "Use k = 1"]
    answer: 1
    explanation: "k = n gives inertia 0."
  - kind: numeric
    prompt: "Centroid of points (0,0), (2,0), (1,3): what is its y-coordinate?"
    answer: 1
    tolerance: 0
    explanation: "(0 + 0 + 3)/3."
  - kind: mcq
    prompt: "k-means implicitly assumes clusters are:"
    options: ["Any shape", "Roughly spherical and similar in size", "Ring-shaped", "Hierarchical"]
    answer: 1
    explanation: "Voronoi partitions of centroids."
---

## [overview] What is k-means?

**k-means** groups $n$ points into $k$ clusters, each represented by a **centroid** $\mu_j$, minimising the **inertia** (within-cluster sum of squares):

$$J = \sum_{i=1}^{n} \lVert x_i - \mu_{c(i)} \rVert^2$$

**Lloyd's algorithm**:

1. Initialise $k$ centroids (k-means++).
2. **Assign** each point to its nearest centroid.
3. **Update** each centroid to the mean of its points.
4. Repeat 2–3 until assignments stop changing.

## [why] Why this matters for AI engineers

- **Customer and user segmentation**, grouping products, documents or embeddings into topics.
- **Vector quantisation**: compressing data (colour palettes, product quantisation in vector databases).
- **IVF indexes** in vector search use k-means centroids to partition embedding space for fast retrieval.
- **Feature engineering**: cluster IDs or distances to centroids as features; sampling representative examples for labelling.
- It's fast and scalable (MiniBatchKMeans) — a first tool for exploring unlabelled data.

## [intuition] The intuition

Place k pizza shops in a city to minimise customers' walking distance. Start with guesses; each customer goes to the nearest shop; then move each shop to the centre of its customers; customers re-pick their nearest shop; repeat. Shops settle where they serve their neighbourhoods best — but where they end up depends on where you started.

## [technical] How it works

### Convergence and local minima

Both steps never increase $J$, so the algorithm converges (usually in tens of iterations) — but to a **local** minimum. Remedies: **k-means++** initialisation (choose each new centroid with probability ∝ squared distance to the nearest existing one) and multiple restarts (`n_init`), keeping the best $J$.

### Choosing k

| Method | Idea |
|---|---|
| Elbow | plot inertia vs k; look for the bend |
| Silhouette | $s = \frac{b - a}{\max(a, b)}$: $a$ = mean distance within own cluster, $b$ = to nearest other cluster; mean $s$ near 1 is good |
| Davies-Bouldin (lower better), Calinski-Harabasz (higher better) | separation vs compactness ratios |
| Stability | similar clusters across seeds/bootstraps |
| Business usefulness | interpretable, actionable, big enough segments |

### Preprocessing

- **Scale** features; consider log transforms for skewed variables.
- Reduce dimensions (PCA) for high-dimensional data; use cosine geometry (normalise vectors) for embeddings.
- Outliers pull centroids — consider removing them or k-medoids.

### Assumptions and limitations

- Clusters are **convex, roughly spherical, similar in size and density** (Voronoi cells).
- $k$ must be chosen in advance.
- Every point is assigned — no notion of noise.
- Euclidean distance; categorical data needs k-modes/k-prototypes.

### Variants

MiniBatchKMeans (large data), k-medoids (robust, any distance), spherical k-means (cosine), bisecting k-means, k-means as initialisation for GMMs.

### Complexity

$O(n \cdot k \cdot d)$ per iteration; scales to millions of points with mini-batches.

## [simple] A simple program to start with

K-means puts similar things into groups.

```python
from sklearn.cluster import KMeans

spending = [[10], [12], [15], [200], [210], [220]]

model = KMeans(n_clusters=2, n_init=10, random_state=0)
groups = model.fit_predict(spending)

for amount, group in zip(spending, groups):
    print(amount[0], "is in group", group)
```

```output
10 is in group 1
12 is in group 1
15 is in group 1
200 is in group 0
210 is in group 0
220 is in group 0
```

**What it does:** We asked for 2 groups. The small spenders are together and the big spenders are together. The group numbers are only names; 0 is not better than 1.

## [example] Worked example: k-means on a line

Points 1, 2, 3, 10, 11, 12; k = 2; bad initial centroids 1 and 2.

| Iteration | Assignment | Updated centroids | Inertia after update |
|---|---|---|---|
| 1 | {1} {2, 3, 10, 11, 12} | 1, 7.6 | 0 + 89.2 = 89.2 |
| 2 | {1, 2, 3} {10, 11, 12} | 2, 11 | 2 + 2 = 4 |
| 3 | unchanged | 2, 11 | 4 → converged |

Iteration 1, second cluster: (2−7.6)² + (3−7.6)² + (10−7.6)² + (11−7.6)² + (12−7.6)² = 31.36 + 21.16 + 5.76 + 11.56 + 19.36 = 89.2. A bad start cost one extra iteration here; in higher dimensions it can trap k-means in a poor local minimum.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# Lloyd's algorithm from scratch on the worked example
x = np.array([1, 2, 3, 10, 11, 12], dtype=float)
c = np.array([1.0, 2.0])
for it in range(1, 10):
    assign = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
    new_c = np.array([x[assign == j].mean() for j in range(2)])
    inertia = np.sum((x - new_c[assign]) ** 2)
    print(f"iteration {it}: clusters {[x[assign == j].tolist() for j in range(2)]}, "
          f"centroids {new_c}, inertia {inertia:.1f}")
    if np.allclose(new_c, c):
        break
    c = new_c

# Choosing k: inertia (elbow) and silhouette
X, y_true = make_blobs(n_samples=1500, centers=4, cluster_std=1.0, random_state=7)
print(f"\n{'k':>2} {'inertia':>9} {'silhouette':>10}")
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    print(f"{k:2d} {km.inertia_:9.0f} {silhouette_score(X, km.labels_):10.3f}")

# Initialisation matters: random init with a single run vs k-means++ with restarts
Xh, _ = make_blobs(n_samples=3000, centers=15, cluster_std=0.6, random_state=3)
bad = [KMeans(15, init="random", n_init=1, random_state=s).fit(Xh).inertia_ for s in range(10)]
good = KMeans(15, init="k-means++", n_init=10, random_state=0).fit(Xh).inertia_
print(f"\nrandom init, 1 run: inertia ranges {min(bad):.0f}-{max(bad):.0f}; k-means++ with 10 restarts: {good:.0f}")

# Scaling: income in dollars swamps age in years
rng = np.random.default_rng(0)
age = np.r_[rng.normal(25, 3, 300), rng.normal(60, 4, 300)]
income = rng.normal(50_000, 15_000, 600)                       # income unrelated to the two age groups
Xs = np.column_stack([age, income])
groups = np.r_[np.zeros(300), np.ones(300)]
raw = KMeans(2, n_init=10, random_state=0).fit_predict(Xs)
scaled = KMeans(2, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(Xs))
print(f"recovering the age groups (ARI): unscaled {adjusted_rand_score(groups, raw):.2f}, scaled {adjusted_rand_score(groups, scaled):.2f}")

# Failure mode: non-convex shapes
Xm, ym = make_moons(n_samples=600, noise=0.06, random_state=0)
print(f"two moons, k-means ARI: {adjusted_rand_score(ym, KMeans(2, n_init=10, random_state=0).fit_predict(Xm)):.2f} (DBSCAN handles this; see next lessons)")

# Vector quantisation: compress 100k 'pixels' to a 16-colour palette
pixels = rng.random((100_000, 3)) ** 2
mbk = MiniBatchKMeans(16, batch_size=4096, n_init=3, random_state=0).fit(pixels)
recon = mbk.cluster_centers_[mbk.predict(pixels)]
print(f"16-colour palette: mean reconstruction error {np.mean(np.linalg.norm(pixels - recon, axis=1)):.3f}, "
      f"storage {pixels.size * 4 / 1e6:.1f} MB -> {(len(pixels) * 0.5 + 16 * 12) / 1e6:.2f} MB (4-bit indices)")
```

## [mistakes] Common mistakes

- **Not scaling features.**
- **Choosing k by inertia alone** (always lower for larger k).
- **Single initialisation**; trusting one run's result.
- **Applying k-means to non-spherical, varied-density or categorical data.**
- **Over-interpreting clusters** as natural categories — validate stability and usefulness.
- **Letting outliers drag centroids.**

## [summary] Key takeaways

- k-means minimises within-cluster squared distance by alternating assignment and mean-update steps.
- It converges to local minima: use k-means++ and multiple restarts.
- Choose k with elbow, silhouette, stability and business sense; always scale features.
- Best for compact, spherical clusters; use DBSCAN/GMM/hierarchical methods for other shapes.
