---
slug: knn
summary: k-nearest neighbours predicts by looking up the k most similar training examples and voting (classification) or averaging (regression). Learn distance metrics, choosing k, why scaling is essential, weighted voting, the curse of dimensionality, fast neighbour search, and how the same idea powers vector search in RAG.
difficulty: beginner
minutes: 35
prerequisites: [vectors-matrices, feature-scaling, bias-variance]
visualizations: [knn]
next: decision-trees
tags: [k nearest neighbors, knn, distance metric, euclidean distance, cosine similarity, curse of dimensionality, lazy learning, vector search]
practice:
  - q: "Training points: A(1,1) class red, B(2,1) red, C(4,4) blue, D(5,4) blue, E(4,5) blue. Classify the query (3,3) with k = 3 using Euclidean distance."
    solution: "Distances: A √8 ≈ 2.83, B √5 ≈ 2.24, C √2 ≈ 1.41, D √5 ≈ 2.24, E √5 ≈ 2.24. Nearest is C (1.41), then a three-way tie at 2.24 (B, D, E). Any two of the tied points complete the neighbourhood: at least one is blue, so blue wins in every case (2–1 or 3–0). Ties like this are why implementations define tie-breaking (by order or distance weighting)."
  - q: "Features are income (20,000–200,000) and age (18–80). Without scaling, which feature dominates the distance and why does that matter?"
    solution: "Income: its differences are thousands of times larger than age differences, so Euclidean distance is essentially income distance, and age is ignored. Standardise or min-max scale features (inside a pipeline) so each contributes comparably — unless domain knowledge says otherwise."
  - q: "How does k affect bias and variance?"
    solution: "Small k (k=1): very flexible, follows noise → low bias, high variance (jagged decision boundary). Large k: averages over many neighbours → smoother, higher bias, lower variance; k = n predicts the majority class everywhere. Choose k by cross-validation; odd k avoids ties in binary problems."
interview:
  - q: "What are the pros and cons of k-NN?"
    a: "Pros: no training (lazy), simple, naturally multi-class, nonparametric decision boundaries, easy to update by adding data, interpretable by showing neighbours. Cons: prediction is slow and memory heavy (store all data, compute distances) unless using indexes; sensitive to feature scaling, irrelevant features and the distance metric; degrades in high dimensions (curse of dimensionality); no probabilistic calibration by default; struggles with imbalanced classes."
  - q: "How does k-NN relate to vector databases and RAG?"
    a: "Retrieval in RAG is a nearest-neighbour search: documents are embedded as vectors, the query is embedded, and the system returns the k most similar vectors by cosine similarity or dot product. At scale, exact search is too slow, so vector databases use approximate nearest neighbour (ANN) indexes like HNSW graphs, IVF clustering and product quantisation, trading a little recall for orders-of-magnitude speed. The same issues apply: the embedding space (metric) defines similarity, and k and filters matter."
quiz:
  - kind: mcq
    prompt: "k-NN is called a lazy learner because:"
    options: ["It's inaccurate", "It does no work at training time and defers computation to prediction", "It uses small k", "It ignores data"]
    answer: 1
    explanation: "It just stores the training data."
  - kind: mcq
    prompt: "Feature scaling for k-NN is:"
    options: ["Optional", "Essential, because distances depend on feature scales", "Harmful", "Only for regression"]
    answer: 1
    explanation: "Unscaled large-range features dominate."
  - kind: mcq
    prompt: "With k = 1, the model typically has:"
    options: ["High bias, low variance", "Low bias, high variance", "Zero training error and good generalisation always", "No decision boundary"]
    answer: 1
    explanation: "Training accuracy is 100% (each point is its own neighbour)."
  - kind: numeric
    prompt: "Euclidean distance between (0, 0) and (3, 4)?"
    answer: 5
    tolerance: 0
    explanation: "√(9 + 16)."
  - kind: mcq
    prompt: "In very high dimensions, nearest-neighbour methods suffer because:"
    options: ["Distances become nearly equal for all points", "Computers can't store vectors", "k must be 1", "Cosine similarity is undefined"]
    answer: 0
    explanation: "The curse of dimensionality: contrast between near and far shrinks."
---

## [overview] What is k-nearest neighbours?

**k-NN** makes predictions directly from stored examples:

1. Compute the distance from the query to every training point.
2. Take the **k nearest** neighbours.
3. **Classification**: majority vote (optionally distance-weighted). **Regression**: average of neighbours' targets.

There's no training beyond storing the data — it's a **lazy, instance-based, non-parametric** method.

Common distances:

| Metric | Formula | Use |
|---|---|---|
| Euclidean | $\sqrt{\sum (a_i - b_i)^2}$ | continuous features (scaled) |
| Manhattan | $\sum \lvert a_i - b_i \rvert$ | grid-like or robust to outliers |
| Minkowski | $(\sum \lvert a_i-b_i \rvert^p)^{1/p}$ | generalises both |
| Cosine | $1 - \frac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$ | text, embeddings |
| Hamming | fraction of differing positions | binary / categorical |

## [why] Why this matters for AI engineers

- **Similarity search is everywhere**: recommendations ("users like you"), duplicate detection, anomaly scores, and **vector retrieval in RAG** are nearest-neighbour problems.
- k-NN is a strong, transparent **baseline** — and its predictions are explainable by showing the neighbours.
- It teaches crucial lessons: **feature scaling**, **distance choice**, and the **curse of dimensionality**.
- Scaling nearest-neighbour search (ANN indexes) is a core infrastructure topic for embeddings.

## [intuition] The intuition

To guess a house's price, look at the most similar houses that sold recently nearby and average their prices. To decide if a mushroom is poisonous, compare it to the ones in your field guide that look most alike. "You are like your neighbours" — but you must decide what "similar" means and how many neighbours to ask.

## [technical] How it works

### Choosing k

- Small k → flexible, noisy boundaries (high variance).
- Large k → smooth boundaries (high bias).
- Choose by cross-validation; common starting points: 5–15, odd for binary tasks.
- **Weighted voting** (`weights="distance"`) gives closer neighbours more say.

### Scaling and features

Distances treat all features equally after scaling, so:

- **Standardise or min-max scale** inside a pipeline.
- **Remove irrelevant features** — they add noise to distances.
- Encode categoricals thoughtfully (one-hot, or distance metrics for mixed types).

### Curse of dimensionality

As dimensions grow, data becomes sparse and the ratio of nearest to farthest distance approaches 1 — "nearest" neighbours aren't much nearer than anyone else. Remedies: dimensionality reduction (PCA), feature selection, learned embeddings where semantic similarity is meaningful.

### Computational cost

Brute-force prediction is $O(n \cdot d)$ per query. Faster:

- **KD-trees / ball trees**: exact, effective in low dimensions (< ~20).
- **Approximate nearest neighbour (ANN)**: HNSW, IVF, product quantisation (FAISS, vector databases) for millions of high-dimensional embeddings.

### Probabilities and imbalance

Class probability = fraction of neighbours in each class (coarse with small k). For imbalanced data, majority classes dominate neighbourhoods — consider distance weighting, resampling or adjusted thresholds.

## [simple] A simple program to start with

KNN looks at the closest examples and copies the most common answer.

```python
from sklearn.neighbors import KNeighborsClassifier

# weight in grams, and the fruit
fruit_weights = [[100], [110], [120], [900], [1000], [1100]]
names = ["apple", "apple", "apple", "melon", "melon", "melon"]

model = KNeighborsClassifier(n_neighbors=3)
model.fit(fruit_weights, names)

print("130 g:", model.predict([[130]])[0])
print("950 g:", model.predict([[950]])[0])
```

```output
130 g: apple
950 g: melon
```

**What it does:** For 130 g, the 3 nearest fruits are all apples, so the answer is apple. `n_neighbors=3` means "ask 3 neighbours".

## [example] Worked example: classifying a query point

Training points: A(1,1) red, B(2,1) red, C(4,4) blue, D(5,4) blue, E(4,5) blue. Query Q(3,2).

Distances from Q: A √(4+1) = 2.24, B √(1+1) = 1.41, C √(1+4) = 2.24, D √(4+4) = 2.83, E √(1+9) = 3.16.

- **k = 1**: nearest is B → **red**.
- **k = 3**: B (1.41), then A and C tied at 2.24 → red, red, blue → **red**.
- **k = 5**: 2 red, 3 blue → **blue** (the larger class takes over).
- **Distance-weighted, k = 5**: weights 1/d: red = 1/1.41 + 1/2.24 = 0.71 + 0.45 = 1.16; blue = 0.45 + 0.35 + 0.32 = 1.12 → **red**.

## [python_full] Full program (longer)

```python
import time
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Worked example: k-NN from scratch
pts = np.array([[1, 1], [2, 1], [4, 4], [5, 4], [4, 5]], dtype=float)
labels = np.array(["red", "red", "blue", "blue", "blue"])
q = np.array([3, 2], dtype=float)
d = np.linalg.norm(pts - q, axis=1)
print("distances:", d.round(2))
for k in [1, 3, 5]:
    nearest = np.argsort(d, kind="stable")[:k]
    votes = {c: int(np.sum(labels[nearest] == c)) for c in ["red", "blue"]}
    weighted = {c: round(float(np.sum(1 / d[nearest][labels[nearest] == c])), 2) for c in ["red", "blue"]}
    print(f"k={k}: votes {votes} -> {max(votes, key=votes.get)} | distance-weighted {weighted} -> {max(weighted, key=weighted.get)}")

# Scaling matters: wine features range from ~0.1 to ~1,600
X, y = load_wine(return_X_y=True)
print("\nfeature ranges:", X.min(axis=0).round(1)[[0, 4, 12]], "to", X.max(axis=0).round(1)[[0, 4, 12]])
raw = cross_val_score(KNeighborsClassifier(5), X, y, cv=5).mean()
scaled = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X, y, cv=5).mean()
print(f"k-NN accuracy unscaled {raw:.3f} vs scaled {scaled:.3f}")

# Choosing k by cross-validation
for k in [1, 3, 5, 11, 21, 51]:
    acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(k)), X, y, cv=5).mean()
    print(f"k={k:2d}: CV accuracy {acc:.3f}")

# Irrelevant features hurt: add 30 random noise columns
rng = np.random.default_rng(0)
X_noisy = np.hstack([X, rng.normal(size=(len(X), 30))])
noisy = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), X_noisy, y, cv=5).mean()
print(f"\nwith 30 irrelevant features: {noisy:.3f}")

# Curse of dimensionality: nearest vs farthest distance ratio
for dim in [2, 10, 100, 1000]:
    P = rng.uniform(size=(1000, dim))
    query = rng.uniform(size=dim)
    dist = np.linalg.norm(P - query, axis=1)
    print(f"dim {dim:4d}: nearest/farthest distance ratio {dist.min() / dist.max():.2f}")

# Vector search: cosine nearest neighbours over 'embeddings' (as in RAG retrieval)
emb = rng.normal(size=(20_000, 64))
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
query = emb[123] + 0.05 * rng.normal(size=64)
query /= np.linalg.norm(query)
t0 = time.perf_counter()
top = np.argsort(emb @ query)[::-1][:5]
t_brute = time.perf_counter() - t0
print(f"\nbrute-force cosine top-5 over 20k vectors: {top.tolist()} in {t_brute * 1000:.1f} ms (index 123 should be first)")
nn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(emb)
print("sklearn NearestNeighbors agrees:", nn.kneighbors(query[None])[1][0].tolist())
```

## [mistakes] Common mistakes

- **Not scaling features** — the most common k-NN bug.
- **Including irrelevant or redundant features** that swamp the distance.
- **Using k-NN on very high-dimensional raw data** (pixels, one-hot text) instead of good embeddings or reduced dimensions.
- **Choosing k by training accuracy** (k = 1 always wins on training data).
- **Brute-force search at scale** without an index.
- **Fitting the scaler on all data** before cross-validation.

## [summary] Key takeaways

- k-NN predicts from the k most similar training points: vote for classes, average for values.
- The distance metric and feature scaling define "similar" — scale features and drop irrelevant ones.
- k controls bias-variance; choose it with cross-validation; distance weighting often helps.
- High dimensions weaken distances; vector search with ANN indexes applies the same idea to embeddings in RAG.
