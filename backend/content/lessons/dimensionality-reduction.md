---
slug: dimensionality-reduction
summary: Dimensionality reduction maps high-dimensional data to fewer dimensions while keeping the structure that matters. Learn why it's needed (curse of dimensionality, speed, visualisation, noise), linear methods (PCA, truncated SVD, random projection, LDA), nonlinear manifold methods (t-SNE, UMAP, autoencoders), how to choose and evaluate them, and their pitfalls.
difficulty: intermediate
minutes: 45
prerequisites: [pca, kmeans]
visualizations: [pca]
next: anomaly-detection
tags: [dimensionality reduction, pca, t-sne, umap, truncated svd, random projection, lda, manifold learning, embeddings]
practice:
  - q: "PCA on 50 standardised features gives eigenvalues whose cumulative explained variance reaches 95% at 12 components. What does that mean and how would you use it?"
    solution: "The first 12 principal components capture 95% of the total variance, so projecting onto them keeps most of the linear structure while reducing 50 → 12 dimensions. Use PCA(n_components=0.95) inside a pipeline (fitted on training data) before models sensitive to dimensionality, or for compression; verify downstream performance, since high variance isn't always the predictive signal."
  - q: "A t-SNE plot shows two clusters far apart and one cluster much bigger than another. What can and can't you conclude?"
    solution: "You can conclude points within each t-SNE cluster are locally similar in the original space. You can't reliably read distances between clusters, cluster sizes/areas or densities — t-SNE preserves local neighbourhoods, not global geometry, and results depend on perplexity and random seed. Check with several perplexities/seeds and with the original-space metrics."
  - q: "Why use TruncatedSVD instead of PCA for TF-IDF text matrices?"
    solution: "TF-IDF matrices are huge and sparse. PCA requires centring, which makes the matrix dense (memory explosion). TruncatedSVD works directly on the sparse matrix without centring (this is Latent Semantic Analysis), computing the top singular vectors efficiently."
interview:
  - q: "Compare PCA, t-SNE and UMAP."
    a: "PCA is linear, deterministic, fast, preserves global variance structure, gives an invertible projection usable for new data, and its components can be interpreted via loadings — good for preprocessing, compression and denoising. t-SNE is nonlinear, preserves local neighbourhoods via matching neighbour probability distributions, excellent for 2-D visualisation of clusters, but slow, stochastic, sensitive to perplexity, doesn't preserve global distances, and has no natural transform for new points. UMAP is also nonlinear, typically faster than t-SNE, preserves local structure and somewhat more global structure, supports transforming new data and higher-dimensional outputs, and is popular for embedding visualisation and as preprocessing for clustering (e.g. HDBSCAN)."
  - q: "When should you not reduce dimensions?"
    a: "When the model already handles high dimensions well (tree ensembles, regularised linear models on sparse text, deep networks), when interpretability of original features matters, when the predictive signal lies in low-variance directions that PCA would discard, or when the extra pipeline complexity and information loss outweigh speed gains. Always compare downstream metrics with and without reduction using proper cross-validation."
quiz:
  - kind: mcq
    prompt: "PCA finds directions that:"
    options: ["Maximise class separation", "Maximise the variance of the projected data", "Minimise the number of samples", "Preserve only local neighbourhoods"]
    answer: 1
    explanation: "LDA maximises class separation (supervised)."
  - kind: mcq
    prompt: "t-SNE is mainly used for:"
    options: ["Feature preprocessing for production models", "2-D/3-D visualisation of local structure", "Compression of images", "Regression"]
    answer: 1
    explanation: "Distances between clusters in t-SNE plots are not meaningful."
  - kind: mcq
    prompt: "For a sparse 1M × 100k TF-IDF matrix, the practical choice is:"
    options: ["PCA with full covariance", "TruncatedSVD", "t-SNE on raw data", "LDA"]
    answer: 1
    explanation: "No centring, works on sparse input."
  - kind: mcq
    prompt: "Random projection preserves pairwise distances approximately because of:"
    options: ["The Johnson–Lindenstrauss lemma", "Bayes' theorem", "The central limit theorem", "Gradient descent"]
    answer: 0
    explanation: "Distances are preserved within (1 ± ε) with O(log n / ε²) dimensions."
---

## [overview] What is dimensionality reduction?

**Dimensionality reduction** transforms data with $d$ features into $k \ll d$ features that retain the important structure.

Two families:

| Family | Methods | Preserves |
|---|---|---|
| **Linear projections** | PCA, truncated SVD (LSA), random projection, LDA (supervised), ICA, NMF | global linear structure / variance |
| **Nonlinear (manifold) methods** | t-SNE, UMAP, Isomap, autoencoders | local neighbourhoods, curved manifolds |

Also **feature selection** (keep a subset of original features) — covered in the feature-selection lesson — vs **feature extraction** (create new combined features), covered here.

## [why] Why this matters for AI engineers

- **Visualising embeddings** (documents, images, users) in 2-D to inspect clusters, errors and drift.
- **Speed and memory**: smaller vectors mean faster training, retrieval and storage (e.g. reducing 1536-d embeddings).
- **Fighting the curse of dimensionality** for distance-based methods (k-NN, clustering).
- **Noise reduction and compression**; decorrelating features for linear models.
- Understanding **embeddings** themselves: learned low-dimensional representations are the heart of modern deep learning.

## [intuition] The intuition

A photograph is a 2-D shadow of a 3-D world — some information is lost, but a well-chosen angle shows almost everything that matters. Dimensionality reduction chooses the best "camera angle" (PCA: the angle showing the most spread) or, for nonlinear methods, gently unrolls a crumpled sheet of paper so neighbouring points stay neighbours.

## [technical] How it works

### PCA (recap)

Centre (and usually standardise) data; compute the covariance's eigenvectors (or SVD of $X$). Project onto the top $k$ components. **Explained variance ratio** guides $k$ (e.g. 90–95%). Reconstruction error measures information loss. Variants: IncrementalPCA (streaming), KernelPCA (nonlinear), sparse PCA.

### Truncated SVD

$X \approx U_k \Sigma_k V_k^\top$ without centring — works on sparse matrices. Applied to TF-IDF it's **Latent Semantic Analysis**.

### Random projection

Multiply by a random Gaussian or sparse matrix $R \in \mathbb{R}^{d \times k}$. The **Johnson–Lindenstrauss lemma**: $k = O(\log n / \varepsilon^2)$ dimensions preserve all pairwise distances within $(1 \pm \varepsilon)$. Extremely cheap, data-independent.

### LDA (Linear Discriminant Analysis)

Supervised: finds up to $C - 1$ directions maximising between-class over within-class variance. Good preprocessing for classification.

### t-SNE

Converts distances into neighbour probabilities (Gaussian in high-d, Student-t in 2-D) and minimises their KL divergence. **Perplexity** (5–50) ≈ effective number of neighbours. Preserves local structure; global distances, cluster sizes and densities aren't meaningful. $O(n \log n)$ with Barnes–Hut; mostly for visualisation.

### UMAP

Builds a fuzzy k-nearest-neighbour graph and optimises a low-dimensional layout preserving it. Parameters: `n_neighbors` (local vs global balance), `min_dist` (how tightly points pack). Faster than t-SNE, has `transform` for new data, often used before HDBSCAN.

### Autoencoders

Neural networks compressing input to a bottleneck code and reconstructing it; nonlinear, scalable, can be tailored to images/text. Pretrained embedding models are a form of learned dimensionality reduction.

### Choosing a method

| Goal | Method |
|---|---|
| preprocessing / compression of dense numeric data | PCA |
| sparse text matrices | TruncatedSVD |
| very high-d, need speed | random projection |
| visualisation of clusters | UMAP or t-SNE |
| supervised separation | LDA |
| complex data (images), lots of data | autoencoders / pretrained embeddings |

### Evaluating

Explained variance / reconstruction error, **trustworthiness** (are low-d neighbours true neighbours?), downstream model performance (cross-validated, reduction fitted inside folds), and visual sanity checks across seeds/parameters.

## [simple] A simple program to start with

Many columns often say nearly the same thing. We can use fewer.

```python
from sklearn.decomposition import PCA

# height in cm, height in inches, weight in kg
people = [[150, 59, 50], [160, 63, 58], [170, 67, 69], [180, 71, 80]]

for columns in [1, 2]:
    pca = PCA(n_components=columns).fit(people)
    kept = pca.explained_variance_ratio_.sum() * 100
    print(columns, "column(s) keep", round(kept, 1), "% of the information")
```

```output
1 column(s) keep 99.9 % of the information
2 column(s) keep 100.0 % of the information
```

**What it does:** Height in cm and in inches is the same thing written twice, and weight grows with height. So one new column can replace all three.

## [example] Worked example: how many components?

Digits (8 × 8 images = 64 features), standardised. PCA explained variance: first 10 components ≈ 59%, 20 ≈ 79%, 30 ≈ 89%, 40 ≈ 95%.

Downstream logistic regression accuracy (5-fold CV, PCA fitted inside each fold): 64 raw features ≈ 0.92; 30 components ≈ 0.91; 10 components ≈ 0.84; 2 components ≈ 0.54 — but those 2 components are still useful for a scatter plot.

Pick ~30 components for a 2× smaller input with about one point of accuracy lost; use 2-D t-SNE/UMAP only for looking at the data (on these digits, t-SNE's 2-D map keeps neighbourhoods far better than 2-D PCA: trustworthiness ≈ 0.98 vs 0.81). The code below computes these values.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection, johnson_lindenstrauss_min_dim

X, y = load_digits(return_X_y=True)
pca = PCA().fit(StandardScaler().fit_transform(X))
cum = np.cumsum(pca.explained_variance_ratio_)
for k in [2, 10, 20, 30, 40]:
    print(f"{k:2d} components: {cum[k - 1]:.1%} of variance")

# Downstream accuracy: reduction fitted inside each CV fold
print()
for k in [None, 30, 10, 2]:
    steps = [StandardScaler()] + ([PCA(k)] if k else []) + [LogisticRegression(max_iter=3000)]
    acc = cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()
    print(f"{'raw 64' if k is None else f'PCA {k}':7s} features: CV accuracy {acc:.3f}")
lda = cross_val_score(make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=9), KNeighborsClassifier()), X, y, cv=5).mean()
print(f"LDA 9 (supervised) + kNN: CV accuracy {lda:.3f}")

# Reconstruction error: what PCA throws away
Xs = StandardScaler().fit_transform(X)
for k in [5, 20, 40]:
    p = PCA(k).fit(Xs)
    err = np.mean((Xs - p.inverse_transform(p.transform(Xs))) ** 2)
    print(f"PCA {k:2d}: mean squared reconstruction error {err:.3f}")

# 2-D views: PCA vs t-SNE, compared by trustworthiness (local neighbourhood preservation)
sub = np.random.default_rng(0).choice(len(X), 600, replace=False)
Xsub = Xs[sub]
emb_pca = PCA(2).fit_transform(Xsub)
emb_tsne = TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(Xsub)
for name, emb in [("PCA", emb_pca), ("t-SNE", emb_tsne)]:
    knn_acc = cross_val_score(KNeighborsClassifier(5), emb, y[sub], cv=5).mean()
    print(f"\n2-D {name:5s}: trustworthiness {trustworthiness(Xsub, emb, n_neighbors=10):.3f}, kNN accuracy in 2-D {knn_acc:.3f}")

# Random projection: Johnson-Lindenstrauss
rng = np.random.default_rng(0)
H = rng.normal(size=(500, 10_000))
k = johnson_lindenstrauss_min_dim(500, eps=0.3)
P = GaussianRandomProjection(k, random_state=0).fit_transform(H)
i, j = rng.integers(0, 500, (2, 2000))
mask = i != j
ratio = np.linalg.norm(P[i[mask]] - P[j[mask]], axis=1) / np.linalg.norm(H[i[mask]] - H[j[mask]], axis=1)
print(f"\nrandom projection 10,000 -> {k} dims: distance ratios in [{ratio.min():.2f}, {ratio.max():.2f}] (JL bound 0.7-1.3)")

# Truncated SVD (LSA) on sparse TF-IDF text
docs = ["the model training loss decreased", "gradient descent minimises the loss", "neural network training on gpus",
        "the recipe needs flour and sugar", "bake the cake with sugar and eggs", "flour eggs and butter for pastry"]
tfidf = TfidfVectorizer().fit_transform(docs)
lsa = TruncatedSVD(2, random_state=0).fit_transform(tfidf)
print(f"TF-IDF {tfidf.shape} sparse -> LSA 2-D:")
for d, v in zip(docs, lsa):
    print(f"  {v.round(2)}  {d}")
```

## [mistakes] Common mistakes

- **Fitting PCA on all data before splitting** — fit inside pipelines.
- **Not standardising** before PCA when features have different units.
- **Reading global structure from t-SNE/UMAP plots** (cluster distances, sizes).
- **Using t-SNE output as model features** — no transform for new data, unstable.
- **Assuming variance = signal**: PCA may discard low-variance but predictive directions.
- **Dense PCA on sparse text** — use TruncatedSVD.

## [summary] Key takeaways

- Dimensionality reduction keeps important structure in fewer dimensions: for speed, visualisation, denoising and fighting the curse of dimensionality.
- Linear: PCA (variance), TruncatedSVD (sparse), random projection (fast, JL guarantee), LDA (supervised).
- Nonlinear: t-SNE and UMAP preserve local neighbourhoods — mainly for visualisation; autoencoders learn compact codes.
- Evaluate with explained variance, trustworthiness and cross-validated downstream performance.
