---
slug: dbscan
summary: DBSCAN finds clusters as dense regions separated by sparse ones, discovers arbitrary shapes, needs no number of clusters and labels outliers as noise. Learn core, border and noise points, the eps and min_samples parameters, the k-distance plot for choosing eps, its weakness with varying densities, and HDBSCAN.
difficulty: intermediate
minutes: 35
prerequisites: [kmeans, knn]
visualizations: [kmeans]
next: gmm
tags: [dbscan, density based clustering, eps, min_samples, core points, noise, hdbscan, outliers]
practice:
  - q: "Points on a line: 1, 2, 3, 8, 9, 20. With eps = 1.5 and min_samples = 2 (counting the point itself), label each point."
    solution: "Neighbourhoods within 1.5: 1 → {1,2}; 2 → {1,2,3}; 3 → {2,3}; 8 → {8,9}; 9 → {8,9}; 20 → {20}. Core points (≥ 2): 1, 2, 3, 8, 9. Clusters: {1,2,3} (connected cores) and {8,9}. 20 has only itself → noise."
  - q: "How would you choose eps for DBSCAN?"
    solution: "Use the k-distance plot: for each point compute the distance to its k-th nearest neighbour (k = min_samples), sort these distances and plot them. Choose eps near the 'knee' where distances start rising sharply — points to the right are in sparse regions (noise). Then verify with domain sense, cluster counts, noise fraction and silhouette-like checks. Scale features first."
  - q: "A dataset has one very dense cluster and one sparse cluster. Why does DBSCAN struggle and what can you use instead?"
    solution: "A single global eps can't fit both densities: a small eps finds the dense cluster but marks the sparse cluster as noise; a large eps merges the dense cluster with nearby points or the other cluster. HDBSCAN handles varying densities by building a hierarchy over eps values and selecting stable clusters; OPTICS is another option."
interview:
  - q: "How does DBSCAN work and what are its advantages?"
    a: "For each point, count neighbours within radius eps. Points with at least min_samples neighbours are core points. Clusters are formed by connecting core points within eps of each other (density-reachability) plus the border points within eps of a core point; everything else is noise. Advantages: no need to specify k, finds arbitrarily shaped clusters, robust to outliers which it labels as noise, and deterministic for core points. Drawbacks: sensitive to eps/min_samples and scaling, struggles with varying densities and high dimensions."
  - q: "When would you choose HDBSCAN over DBSCAN?"
    a: "Almost whenever densities vary or eps is hard to pick. HDBSCAN runs DBSCAN-like clustering across all eps values, builds a cluster hierarchy, and keeps the clusters that persist (are stable) over a range of densities. You set mainly min_cluster_size; it handles clusters of different densities, gives membership probabilities and outlier scores. It's widely used for clustering embeddings (e.g. BERTopic topic modelling)."
quiz:
  - kind: mcq
    prompt: "A core point in DBSCAN has:"
    options: ["The largest coordinate", "At least min_samples points within distance eps", "No neighbours", "The cluster centroid"]
    answer: 1
    explanation: "Core points seed and expand clusters."
  - kind: mcq
    prompt: "DBSCAN labels noise points as:"
    options: ["Cluster 0", "−1", "The nearest cluster", "NaN"]
    answer: 1
    explanation: "In scikit-learn, label −1 means noise."
  - kind: mcq
    prompt: "Which shape can DBSCAN find that k-means cannot?"
    options: ["Spherical blobs", "Two interleaved crescents (moons)", "Only one cluster", "None"]
    answer: 1
    explanation: "Density-connected regions of any shape."
  - kind: mcq
    prompt: "The k-distance plot helps choose:"
    options: ["k for k-means", "eps", "The learning rate", "The number of features"]
    answer: 1
    explanation: "Look for the knee."
---

## [overview] What is DBSCAN?

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) defines clusters as **dense regions** of points.

Two parameters:

- **eps (ε)**: neighbourhood radius.
- **min_samples**: minimum number of points (including itself) within ε for a point to be "dense".

Point types:

| Type | Definition |
|---|---|
| **core** | has ≥ min_samples points within ε |
| **border** | not core, but within ε of a core point |
| **noise** | neither — labelled −1 |

Clusters = groups of core points connected through ε-neighbourhoods, plus their border points.

## [why] Why this matters for AI engineers

- Finds **arbitrarily shaped clusters** (geographic hotspots, trajectories, manifolds of embeddings).
- **No need to pick k**, and it **flags outliers** — useful for anomaly detection and data cleaning.
- **Geospatial analysis**: clustering GPS points into places (with haversine distance).
- Its successor **HDBSCAN** is a standard tool for clustering text embeddings (topic modelling).

## [intuition] The intuition

Look at a city at night from a plane: bright, dense neighbourhoods are clusters, whatever their shape; scattered lone houses are noise. DBSCAN walks from house to house: if a house has enough neighbours close by, it's part of a neighbourhood, and the neighbourhood grows through every connected dense area. Isolated houses don't belong anywhere.

## [technical] How it works

### Algorithm

1. For each unvisited point, find its ε-neighbourhood.
2. If it has fewer than min_samples points, mark it as noise (it may later become a border point).
3. Otherwise start a new cluster and expand: add all density-reachable points; neighbours that are core points continue the expansion.
4. Repeat until all points are visited.

With a spatial index, complexity is about $O(n \log n)$ in low dimensions; worst case $O(n^2)$.

### Choosing parameters

- **min_samples**: rule of thumb ≥ dimensions + 1; often 2 × dimensions, larger for noisy data.
- **eps**: the **k-distance plot** (distance to the min_samples-th nearest neighbour, sorted); pick the knee.
- **Scale** features first; choose a meaningful metric (haversine for lat/lon, cosine for embeddings).

### Limitations

- **Varying densities**: one ε can't fit all clusters.
- **High dimensions**: distances concentrate, density becomes ill-defined — reduce dimensions first (PCA/UMAP).
- **Border points** shared by two clusters are assigned to whichever is found first.
- **Parameter sensitivity**: small ε changes can merge or split clusters.

### HDBSCAN and OPTICS

- **HDBSCAN** (`sklearn.cluster.HDBSCAN`): builds a hierarchy across densities and extracts stable clusters; main parameter `min_cluster_size`.
- **OPTICS**: orders points by reachability distance; extracts clusters at multiple densities.

## [simple] A simple program to start with

DBSCAN groups points that are close together and marks lonely points as noise.

```python
from sklearn.cluster import DBSCAN

positions = [[1], [2], [3], [20], [21], [22], [100]]

groups = DBSCAN(eps=2, min_samples=2).fit_predict(positions)

for position, group in zip(positions, groups):
    print(position[0], "noise" if group == -1 else "group " + str(group))
```

```output
1 group 0
2 group 0
3 group 0
20 group 1
21 group 1
22 group 1
100 noise
```

**What it does:** `eps=2` means that points up to 2 apart are neighbours. We did not say how many groups there are; it found 2 by itself. 100 is far from everything, so it is noise.

## [example] Worked example: DBSCAN on a line

Points 1, 2, 3, 8, 9, 20; eps = 1.5; min_samples = 2.

| Point | Neighbours within 1.5 | Count | Type |
|---|---|---|---|
| 1 | 1, 2 | 2 | core |
| 2 | 1, 2, 3 | 3 | core |
| 3 | 2, 3 | 2 | core |
| 8 | 8, 9 | 2 | core |
| 9 | 8, 9 | 2 | core |
| 20 | 20 | 1 | noise |

Clusters: {1, 2, 3} and {8, 9}; noise: {20}. With min_samples = 3, only point 2 is core: cluster {1, 2, 3} (1 and 3 as border points), while 8, 9 and 20 become noise.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# Worked example
x = np.array([[1], [2], [3], [8], [9], [20]], dtype=float)
for ms in [2, 3]:
    db = DBSCAN(eps=1.5, min_samples=ms).fit(x)
    core = np.zeros(len(x), bool)
    core[db.core_sample_indices_] = True
    print(f"min_samples={ms}: labels {db.labels_.tolist()}, core {x[core, 0].tolist()}")

# Arbitrary shapes plus noise: moons with scattered outliers
Xm, ym = make_moons(n_samples=600, noise=0.06, random_state=0)
rng = np.random.default_rng(0)
outliers = rng.uniform([-1.5, -1.0], [2.5, 1.5], (30, 2))
X = np.vstack([Xm, outliers])
y = np.r_[ym, np.full(30, -1)]
db = DBSCAN(eps=0.15, min_samples=5).fit(X)
km = KMeans(2, n_init=10, random_state=0).fit(X)
print(f"\nmoons + 30 outliers: DBSCAN found {len(set(db.labels_)) - (-1 in db.labels_)} clusters, "
      f"{np.sum(db.labels_ == -1)} noise points ({np.sum((db.labels_ == -1) & (y == -1))} of them true outliers)")
inl = y != -1
print(f"ARI on the moon points: DBSCAN {adjusted_rand_score(y[inl], db.labels_[inl]):.2f} | k-means {adjusted_rand_score(y[inl], km.labels_[inl]):.2f}")

# Choosing eps with the k-distance plot (values instead of a chart)
k = 5
dist = np.sort(NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1])
for q in [50, 80, 90, 95, 98]:
    print(f"  {q}th percentile of {k}-NN distance: {np.percentile(dist, q):.3f}")
print("  the sharp rise near the top marks sparse points -> eps around 0.12-0.2")

# eps sensitivity
for eps in [0.05, 0.1, 0.15, 0.3, 0.6]:
    lab = DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    print(f"eps={eps:<4}: clusters {len(set(lab)) - (-1 in lab)}, noise {np.sum(lab == -1)}")

# Varying densities: DBSCAN's weakness, HDBSCAN's strength
Xv, yv = make_blobs(n_samples=[400, 400, 200], centers=[[0, 0], [5, 0], [2.5, 5]], cluster_std=[0.2, 1.6, 0.5], random_state=0)
Xv = StandardScaler().fit_transform(Xv)
print("\nvarying densities (one tight, one diffuse, one medium cluster):")
for eps in [0.05, 0.1, 0.2, 0.3, 0.4]:
    lab = DBSCAN(eps=eps, min_samples=10).fit_predict(Xv)
    print(f"  DBSCAN eps={eps:<4}: clusters {len(set(lab)) - (-1 in lab)}, noise {np.sum(lab == -1):3d}, ARI {adjusted_rand_score(yv, lab):.2f}")
print("  small eps throws the diffuse cluster away as noise; large eps merges clusters - only a narrow band works")
hl = HDBSCAN(min_cluster_size=30).fit_predict(Xv)
print(f"HDBSCAN: clusters {len(set(hl)) - (-1 in hl)}, noise {np.sum(hl == -1)}, ARI {adjusted_rand_score(yv, hl):.2f}")
```

## [mistakes] Common mistakes

- **Not scaling features** — ε is a distance in feature units.
- **Picking ε by guesswork** instead of the k-distance plot.
- **Applying DBSCAN to high-dimensional raw data** — reduce dimensions first.
- **Using it with very different densities** — use HDBSCAN.
- **Treating all noise as anomalies** without review; noise depends on parameters.
- **Wrong metric for coordinates** (use haversine on radians for lat/lon).

## [summary] Key takeaways

- DBSCAN clusters dense regions: core, border and noise points from ε and min_samples.
- Finds arbitrary shapes, needs no k, and labels outliers (−1).
- Choose ε with the k-distance plot after scaling; it struggles with varying densities and high dimensions.
- HDBSCAN extends it across densities and is the go-to for embedding clustering.
