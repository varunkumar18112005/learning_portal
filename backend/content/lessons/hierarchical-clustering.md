---
slug: hierarchical-clustering
summary: Hierarchical clustering builds a tree of nested clusters — merging the closest groups step by step (agglomerative) — so you can cut it at any level. Learn linkage criteria (single, complete, average, Ward), dendrograms, choosing where to cut, distance metrics, complexity limits, and when a hierarchy is more useful than a flat partition.
difficulty: intermediate
minutes: 35
prerequisites: [kmeans]
visualizations: [kmeans]
next: dbscan
tags: [hierarchical clustering, agglomerative clustering, dendrogram, linkage, ward linkage, single linkage, complete linkage, cophenetic]
practice:
  - q: "Points on a line: 1, 2, 6, 7, 15. Perform agglomerative clustering with single linkage and list the merge order and merge distances."
    solution: "Distances: 1–2 = 1, 6–7 = 1 (tie; merge either first), then {1,2}–{6,7} single-link distance = 6 − 2 = 4, then {1,2,6,7}–{15} = 15 − 7 = 8. Merges: {1,2} at 1, {6,7} at 1, {1,2,6,7} at 4, all at 8. Cutting between 4 and 8 gives two clusters {1,2,6,7} and {15}; cutting between 1 and 4 gives three."
  - q: "Which linkage would you choose for (a) elongated, chain-like clusters, (b) compact clusters of similar size?"
    solution: "(a) Single linkage — it follows chains because it merges on the closest pair of points (but it's sensitive to noise 'bridges'). (b) Ward or complete linkage — Ward merges clusters that least increase within-cluster variance, producing compact, balanced clusters similar to k-means."
  - q: "Why is agglomerative clustering impractical for 1 million points, and what would you do instead?"
    solution: "Standard implementations need the O(n²) pairwise distance matrix (10¹² entries — terabytes) and O(n²)–O(n³) time. Alternatives: cluster a sample or k-means micro-clusters (e.g. 1,000 centroids) and run hierarchical clustering on those, use connectivity constraints/sparse neighbour graphs, BIRCH, or HDBSCAN."
interview:
  - q: "Compare hierarchical clustering with k-means."
    a: "Hierarchical clustering doesn't need k up front — it produces a dendrogram you can cut at any level, it's deterministic, works with any distance/similarity, and can find non-spherical clusters with single linkage. But it's O(n²) memory and at least O(n²) time, merges are greedy and never undone, and it's sensitive to noise depending on linkage. k-means scales to millions of points, but needs k, random restarts and spherical clusters. Use hierarchical clustering for small/medium data, when the hierarchy itself is meaningful (taxonomies, gene expression), or to explore k."
  - q: "Explain the different linkage criteria."
    a: "They define the distance between clusters A and B. Single: minimum distance between any pair — finds chains, prone to chaining through noise. Complete: maximum pairwise distance — compact clusters, sensitive to outliers. Average (UPGMA): mean pairwise distance — a compromise. Ward: the increase in total within-cluster sum of squares from merging — compact, similar-sized clusters, requires Euclidean distance. Centroid/median linkages exist but can produce non-monotonic dendrograms."
quiz:
  - kind: mcq
    prompt: "Agglomerative clustering starts with:"
    options: ["One cluster containing all points", "Each point as its own cluster", "k random centroids", "A density estimate"]
    answer: 1
    explanation: "Then repeatedly merges the closest clusters (bottom-up)."
  - kind: mcq
    prompt: "A dendrogram's vertical axis shows:"
    options: ["Number of features", "The distance at which clusters were merged", "Time", "Accuracy"]
    answer: 1
    explanation: "Cut horizontally to obtain flat clusters."
  - kind: mcq
    prompt: "Ward linkage merges the pair of clusters that:"
    options: ["Are farthest apart", "Least increase the total within-cluster variance", "Have the most points", "Share the most features"]
    answer: 1
    explanation: "Similar objective to k-means."
  - kind: numeric
    prompt: "Single-linkage distance between clusters {1, 2} and {6, 7} on a line?"
    answer: 4
    tolerance: 0
    explanation: "Closest pair: 2 and 6."
---

## [overview] What is hierarchical clustering?

**Hierarchical clustering** builds a tree (a **dendrogram**) of nested clusters.

- **Agglomerative** (bottom-up, the common one): start with each point as a cluster; repeatedly merge the two closest clusters until one remains.
- **Divisive** (top-down): start with one cluster and split recursively (e.g. bisecting k-means).

Cutting the dendrogram at a height gives a flat clustering; different heights give coarser or finer groupings.

**Linkage** defines the distance between clusters $A$ and $B$:

| Linkage | Distance | Tends to produce |
|---|---|---|
| single | $\min_{a \in A, b \in B} d(a, b)$ | chains, elongated clusters; sensitive to noise bridges |
| complete | $\max d(a, b)$ | compact clusters of similar diameter |
| average | mean of all pairwise $d(a, b)$ | compromise |
| Ward | increase in within-cluster sum of squares | compact, balanced clusters (Euclidean only) |

## [why] Why this matters for AI engineers

- Many domains are **naturally hierarchical**: product taxonomies, topics and subtopics, organisational structures, species, gene families.
- The dendrogram lets you **explore cluster structure at multiple resolutions** without fixing k.
- It works with **any distance or similarity** (cosine for embeddings, edit distance for strings, custom business distances).
- Useful for **deduplication and grouping of near-duplicate documents**, organising embeddings, and building browseable taxonomies for RAG corpora.

## [intuition] The intuition

Think of a family tree built backwards. Start with individuals; join the two most similar into a pair; keep joining the most similar groups — siblings into families, families into clans, clans into a tribe. The dendrogram records every merge and how dissimilar the groups were when they joined. Decide afterwards whether you care about families or clans by choosing where to cut.

## [technical] How it works

### Algorithm (agglomerative)

1. Compute pairwise distances between all $n$ points.
2. Treat each point as a cluster.
3. Merge the two closest clusters (by linkage); update distances (Lance–Williams formula).
4. Repeat until one cluster; record merge heights.

### Choosing the cut

- A **fixed number of clusters** (`n_clusters`).
- A **distance threshold** (`distance_threshold`): cut where merge distances jump — big vertical gaps in the dendrogram indicate natural clusters.
- Silhouette scores of different cuts, stability, and domain meaning.

### Evaluating the tree

**Cophenetic correlation**: correlation between original pairwise distances and the dendrogram distances (the height where two points first join). Values near 1 mean the tree preserves the data's distances well.

### Complexity

$O(n^2)$ memory for distances and $O(n^2 \log n)$ to $O(n^3)$ time — practical up to roughly 10–50 thousand points. For more data: cluster k-means centroids, use connectivity constraints (sparse k-NN graph), BIRCH, or HDBSCAN.

### Tools

```pysnippet
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, cophenet
Z = linkage(X, method="ward")                 # (n-1) x 4 merge table
labels = fcluster(Z, t=3, criterion="maxclust")
dendrogram(Z, truncate_mode="lastp", p=20)     # plot the top 20 merges
```

scikit-learn's `AgglomerativeClustering` (used below) gives flat labels and, with `compute_distances=True`, the merge distances.

## [simple] A simple program to start with

Start with each item alone, and join the two closest groups again and again.

```python
groups = [[1], [2], [9], [10], [25]]

while len(groups) > 1:
    gaps = [groups[i + 1][0] - groups[i][-1] for i in range(len(groups) - 1)]
    i = gaps.index(min(gaps))
    groups[i:i + 2] = [groups[i] + groups[i + 1]]
    print(groups)
```

```output
[[1, 2], [9], [10], [25]]
[[1, 2], [9, 10], [25]]
[[1, 2, 9, 10], [25]]
[[1, 2, 9, 10, 25]]
```

**What it does:** `gaps` holds the distance between neighbouring groups. The smallest gap is joined first: 1 with 2, then 9 with 10, and so on until there is one big group. You can stop at any step.

## [example] Worked example: single linkage on a line

Points 1, 2, 6, 7, 15.

| Step | Merge | Distance | Clusters after |
|---|---|---|---|
| 1 | {1} + {2} | 1 | {1,2} {6} {7} {15} |
| 2 | {6} + {7} | 1 | {1,2} {6,7} {15} |
| 3 | {1,2} + {6,7} | 4 (2 to 6) | {1,2,6,7} {15} |
| 4 | {1,2,6,7} + {15} | 8 (7 to 15) | all |

The biggest gap in merge heights is between 4 and 8 — so 2 clusters is natural; the gap between 1 and 4 suggests 3 clusters is also reasonable. Complete linkage would give step 3 distance 6 (1 to 7) and step 4 distance 14 (1 to 15).

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

# Worked example: merge distances for single vs complete linkage
x = np.array([[1.0], [2.0], [6.0], [7.0], [15.0]])
for link in ["single", "complete"]:
    m = AgglomerativeClustering(n_clusters=None, distance_threshold=0, linkage=link, compute_distances=True).fit(x)
    print(f"{link:8s} merge distances: {m.distances_.tolist()}  merges (children): {m.children_.tolist()}")

# Agglomerative clustering from scratch (single linkage) to see the mechanics
clusters = [[v] for v in [1, 2, 6, 7, 15]]
while len(clusters) > 1:
    best = min(((i, j) for i in range(len(clusters)) for j in range(i + 1, len(clusters))),
               key=lambda p: min(abs(a - b) for a in clusters[p[0]] for b in clusters[p[1]]))
    i, j = best
    d = min(abs(a - b) for a in clusters[i] for b in clusters[j])
    merged = sorted(clusters[i] + clusters[j])
    clusters = [c for k, c in enumerate(clusters) if k not in best] + [merged]
    print(f"merge at distance {d}: {merged}")

# Linkage matters: chain-shaped moons vs compact blobs
Xm, ym = make_moons(n_samples=400, noise=0.05, random_state=0)
Xb, yb = make_blobs(n_samples=400, centers=3, cluster_std=[1.0, 2.5, 0.5], random_state=1)
noisy_b = Xb.copy()
print(f"\n{'linkage':9s} moons ARI  blobs ARI")
for link in ["single", "complete", "average", "ward"]:
    a1 = adjusted_rand_score(ym, AgglomerativeClustering(2, linkage=link).fit_predict(Xm))
    a2 = adjusted_rand_score(yb, AgglomerativeClustering(3, linkage=link).fit_predict(Xb))
    print(f"{link:9s} {a1:9.2f} {a2:10.2f}")
print(f"k-means   {adjusted_rand_score(ym, KMeans(2, n_init=10, random_state=0).fit_predict(Xm)):9.2f} "
      f"{adjusted_rand_score(yb, KMeans(3, n_init=10, random_state=0).fit_predict(Xb)):10.2f}")

# Choosing the cut: look for a big jump in merge distances (Ward on 4 blobs)
X4, _ = make_blobs(n_samples=300, centers=[[0, 0], [6, 0], [0, 6], [6, 6]], cluster_std=0.8, random_state=5)
ward = AgglomerativeClustering(n_clusters=None, distance_threshold=0, linkage="ward", compute_distances=True).fit(X4)
last = ward.distances_[-6:][::-1]
print("\nlast six merge heights (top of the dendrogram):", last.round(1).tolist())
ratios = last[:-1] / last[1:]                     # ratio i compares the merge into i+1 clusters with the one into i+2
print("height ratios between consecutive merges:", ratios.round(2).tolist())
print("biggest jump -> cut to get", int(np.argmax(ratios)) + 2, "clusters")
for k in [2, 3, 4, 5, 6]:
    lab = AgglomerativeClustering(k, linkage="ward").fit_predict(X4)
    print(f"k={k}: silhouette {silhouette_score(X4, lab):.3f}")

# Cosine distance for embeddings (Ward needs Euclidean, so use average linkage)
rng = np.random.default_rng(0)
topics = rng.normal(size=(3, 32))
emb = np.vstack([t + 0.4 * rng.normal(size=(50, 32)) for t in topics])
lab = AgglomerativeClustering(3, metric="cosine", linkage="average").fit_predict(emb)
print("\ncosine/average on 'embeddings', ARI vs true topics:", round(adjusted_rand_score(np.repeat([0, 1, 2], 50), lab), 2))
```

## [mistakes] Common mistakes

- **Running it on very large data** without sampling or micro-clustering.
- **Using Ward with non-Euclidean distances.**
- **Using single linkage on noisy data** — one stray point can chain clusters together.
- **Not scaling features** before Euclidean distances.
- **Reading meaning into the order of leaves** in a dendrogram (left–right order is arbitrary).
- **Choosing the cut height arbitrarily** without checking gaps, silhouettes or domain sense.

## [summary] Key takeaways

- Agglomerative clustering merges the closest clusters step by step, producing a dendrogram.
- Linkage (single, complete, average, Ward) defines cluster distance and the shapes found.
- Cut the dendrogram where merge distances jump, or at a chosen number of clusters.
- Works with any distance and reveals multi-level structure, but needs O(n²) memory.
