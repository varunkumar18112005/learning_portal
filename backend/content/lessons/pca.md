---
slug: pca
summary: Principal Component Analysis finds the orthogonal directions along which data varies most and projects the data onto the top few, compressing it with minimal loss of variance.
difficulty: intermediate
minutes: 70
prerequisites: [vectors-matrices, eigenvalues-eigenvectors, svd, expectation-variance]
visualizations: [pca, vector-transform]
next: svd
tags: [dimensionality reduction, eigenvectors, covariance, SVD, explained variance, unsupervised]
practice:
  - q: "The covariance matrix of 2-D data is [[3, 1], [1, 3]]. Find the principal components and the share of variance explained by PC1."
    solution: "Eigenvalues: det([[3−λ, 1], [1, 3−λ]]) = (3−λ)² − 1 = 0 → λ = 4, 2. Eigenvectors: λ=4 → (1, 1)/√2; λ=2 → (1, −1)/√2. PC1 explains 4/(4+2) = 66.7% of the variance."
  - q: "Project the centred point x = (2, 0) onto PC1 = (1, 1)/√2 and reconstruct it. What is the reconstruction error?"
    solution: "Score z = x·u = 2/√2 = 1.414. Reconstruction x̂ = z·u = (1, 1). Error vector (1, −1), squared error 2 — equal to the variance along PC2 that we discarded for this point."
  - q: "Why must you standardise features before PCA when they're measured in different units?"
    solution: "PCA maximises variance, which depends on scale. A feature in grams (variance 10⁶) would dominate one in kilograms (variance 1) and become PC1 purely because of units. Standardising (PCA on the correlation matrix) puts features on equal footing."
  - q: "Using the SVD X = UΣVᵀ of centred data (n = 101 rows) with singular values (20, 10, 2), compute the explained-variance ratios."
    solution: "Eigenvalues of the covariance = σ²/(n−1): 400/100 = 4, 100/100 = 1, 4/100 = 0.04. Total 5.04. Ratios: 0.794, 0.198, 0.008 — two components keep 99.2% of the variance."
interview:
  - q: "Explain PCA in plain words and say when you'd use it."
    a: "PCA rotates the coordinate system so the first axis points in the direction of maximum variance, the second in the direction of maximum remaining variance orthogonal to the first, and so on. Keeping the top k axes compresses the data while preserving as much variance as possible. Use it for visualisation, removing noise and collinearity, speeding up downstream models, and compressing embeddings — but not when the predictive signal lives in low-variance directions, or when relationships are strongly non-linear."
  - q: "How is PCA computed in practice?"
    a: "Centre the data (and usually standardise it), then take the SVD of the data matrix: the right singular vectors are the principal directions, and the squared singular values divided by n−1 are the variances. This avoids forming the covariance matrix, which is numerically worse. For huge data, use randomised SVD or incremental PCA."
  - q: "PCA vs t-SNE/UMAP?"
    a: "PCA is linear, deterministic and fast; it preserves global variance structure and gives a reusable projection for new data. t-SNE and UMAP are non-linear, preserve local neighbourhoods, and produce better-looking 2-D cluster visualisations, but distances between clusters and cluster sizes aren't meaningful, results depend on hyper-parameters, and t-SNE can't easily transform new points. A common pipeline is PCA to 50 dimensions, then UMAP to 2."
  - q: "Is PCA a feature selection method?"
    a: "No. It creates new features (linear combinations of all the originals) rather than selecting a subset, so the components can be hard to interpret. Loadings show how much each original feature contributes. If you need to keep original features, use feature selection (Lasso, mutual information, permutation importance)."
quiz:
  - kind: mcq
    prompt: "The first principal component is:"
    options: ["The feature with the largest mean", "The unit direction maximising the variance of the projected data", "The direction of the smallest variance", "Always one of the original axes"]
    answer: 1
    explanation: "PC1 = argmax over unit vectors u of Var(Xu)."
  - kind: mcq
    prompt: "Principal directions are eigenvectors of:"
    options: ["The data matrix X", "The covariance matrix of the centred data", "The identity", "The correlation between rows"]
    answer: 1
    explanation: "Eigenvectors of Σ = XᵀX/(n−1) for centred X."
  - kind: numeric
    prompt: "Eigenvalues of the covariance are 6, 3, 1. What fraction of variance do the first two components explain?"
    answer: 0.9
    tolerance: 0.001
    explanation: "(6 + 3)/10 = 0.9."
  - kind: mcq
    prompt: "Skipping mean-centring before PCA will:"
    options: ["Have no effect", "Make PC1 tend to point toward the data mean instead of the direction of greatest spread", "Make components non-orthogonal", "Double every eigenvalue"]
    answer: 1
    explanation: "Without centring you analyse second moments about the origin, not variance."
  - kind: mcq
    prompt: "Principal components are mutually:"
    options: ["Parallel", "Orthogonal", "Equal in variance", "Sparse"]
    answer: 1
    explanation: "Eigenvectors of a symmetric matrix can be chosen orthonormal."
  - kind: numeric
    prompt: "How many principal components can 2-D data have at most?"
    answer: 2
    tolerance: 0
    explanation: "At most min(n − 1, d) components with non-zero variance."
---

## [overview] Concept overview

**Principal Component Analysis (PCA)** is the classic method for **dimensionality reduction**. It finds new axes — the **principal components** — that are:

- **orthogonal** to each other,
- ordered by how much of the data's **variance** they capture.

Projecting onto the first $k$ components gives the best $k$-dimensional linear summary of the data, in the sense of keeping the most variance (equivalently, the smallest squared reconstruction error).

## [problem] What problem does it solve?

Real datasets often have many correlated features: hundreds of sensor readings that move together, thousands of pixel values, 1,536-dimensional embeddings. High dimensions cause slow training, overfitting, multicollinearity, storage cost, and make the data impossible to visualise. Much of that dimensionality is redundant. PCA finds a few directions that carry most of the information.

## [why] Why should an AI Engineer learn it?

- Fast, reliable **baseline** for compression, denoising and visualisation of embeddings.
- It is the gateway to **eigenvectors and SVD**, which underpin LoRA (low-rank updates), recommender matrix factorisation, latent semantic analysis and spectral methods.
- Used in practice to shrink vector-search indexes, decorrelate features, detect anomalies (reconstruction error) and inspect what representations encode.
- A favourite interview topic connecting linear algebra and ML.

## [easy] Easy explanation

Imagine a cloud of points shaped like a flattened rugby ball floating in 3-D. Most of the spread is along the long axis, some along the width, almost none along the thickness.

PCA finds these natural axes of the cloud: the longest one first (PC1), then the next longest at a right angle (PC2), and so on. If the ball is very flat, you can describe each point using just its position along PC1 and PC2 — two numbers instead of three — and lose almost nothing.

## [simple] A simple program to start with

PCA turns many columns into fewer columns and keeps most of the information.

```python
from sklearn.decomposition import PCA

# maths marks, science marks
students = [[50, 52], [60, 61], [70, 69], [80, 82], [90, 91]]

pca = PCA(n_components=1)
smaller = pca.fit_transform(students)

print("Before:", len(students[0]), "columns")
print("After:", len(smaller[0]), "column")
print("Information kept:", round(pca.explained_variance_ratio_[0] * 100, 1), "%")
```

```output
Before: 2 columns
After: 1 column
Information kept: 99.9 %
```

**What it does:** A student with high maths marks here also has high science marks. So one number per student is almost as good as two.

## [analogy] Real-world analogy

Photographing a sculpture: you want a single photo that shows as much of its shape as possible. You walk around it and pick the angle where the sculpture looks **widest and most spread out** — a photo from the end would show only a small blob. PCA picks the "camera angle" (projection) that preserves the most spread.

## [technical] Detailed technical explanation

**Algorithm**
1. **Centre** the data: subtract the column means, $X_c = X - \bar{\mathbf{x}}$. Usually also **standardise** each feature to unit variance if units differ.
2. Compute the **covariance matrix** $\Sigma = \frac{1}{n-1}X_c^\top X_c$ ($d\times d$, symmetric, positive semi-definite).
3. **Eigendecompose**: $\Sigma = V\Lambda V^\top$, with eigenvalues $\lambda_1\ge\lambda_2\ge\dots\ge 0$ and orthonormal eigenvectors $\mathbf{v}_1, \mathbf{v}_2, \dots$ (the principal directions, or loadings).
4. **Project**: scores $Z = X_cV_k$ ($n\times k$), using the top $k$ eigenvectors.
5. **Reconstruct** (optional): $\hat{X} = ZV_k^\top + \bar{\mathbf{x}}$.

**Via SVD (how libraries do it).** $X_c = U S V^\top$. Then $\Sigma = V\frac{S^2}{n-1}V^\top$, so the right singular vectors are the principal directions and $\lambda_i = s_i^2/(n-1)$. Scores are $Z = U_kS_k$. SVD is more stable than forming $\Sigma$.

**Choosing $k$**
- Explained-variance ratio $\lambda_i/\sum_j\lambda_j$; keep enough components for, say, 90–99% cumulative variance.
- Scree plot "elbow".
- Downstream validation: choose $k$ that maximises the downstream model's validation score.

**Properties and limitations**
- Linear: it can't unfold curved manifolds (use kernel PCA, autoencoders, UMAP).
- Variance ≠ importance: the label-relevant signal might sit in a low-variance direction (PCA is unsupervised).
- Sensitive to scale and outliers (robust PCA exists).
- Components are dense mixtures of features — less interpretable (sparse PCA helps).
- Fit PCA on **training data only**; apply the same transform to validation/test data.

**Whitening**: dividing scores by $\sqrt{\lambda_i}$ gives uncorrelated unit-variance features.

## [math] Mathematical explanation

**Objective (maximum variance):**
$$\mathbf{v}_1 = \arg\max_{\|\mathbf{u}\|=1}\text{Var}(X_c\mathbf{u}) = \arg\max_{\|\mathbf{u}\|=1}\mathbf{u}^\top\Sigma\mathbf{u}$$

**Equivalent objective (minimum reconstruction error):**
$$\min_{V_k^\top V_k = I}\ \sum_i\|\mathbf{x}_i - V_kV_k^\top\mathbf{x}_i\|^2$$
The minimum equals $(n-1)\sum_{j>k}\lambda_j$ — the discarded variance.

| Symbol | Meaning |
|---|---|
| $\Sigma$ | covariance matrix of the centred features |
| $\mathbf{v}_j$ | $j$-th principal direction (unit eigenvector, "loadings") |
| $\lambda_j$ | variance of the data along $\mathbf{v}_j$ |
| $\mathbf{z}_i = V_k^\top\mathbf{x}_i$ | scores (coordinates of point $i$ in the new axes) |

**Eckart–Young theorem:** truncating the SVD to rank $k$ gives the best rank-$k$ approximation of $X_c$ in Frobenius norm — the theoretical reason PCA is optimal among linear projections.

## [derivation] Step-by-step derivation

Maximise $\mathbf{u}^\top\Sigma\mathbf{u}$ subject to $\mathbf{u}^\top\mathbf{u} = 1$.

1. Variance of projections: $\text{Var}(X_c\mathbf{u}) = \frac{1}{n-1}\|X_c\mathbf{u}\|^2 = \mathbf{u}^\top\Sigma\mathbf{u}$ (the projections have mean 0 because the data is centred).
2. Lagrangian: $\mathcal{L}(\mathbf{u},\lambda) = \mathbf{u}^\top\Sigma\mathbf{u} - \lambda(\mathbf{u}^\top\mathbf{u} - 1)$.
3. Set the gradient to zero: $2\Sigma\mathbf{u} - 2\lambda\mathbf{u} = 0 \Rightarrow \Sigma\mathbf{u} = \lambda\mathbf{u}$. So $\mathbf{u}$ must be an **eigenvector** of $\Sigma$.
4. At such a point the objective equals $\mathbf{u}^\top\Sigma\mathbf{u} = \lambda\mathbf{u}^\top\mathbf{u} = \lambda$.
5. Therefore the maximum is achieved by the eigenvector with the **largest eigenvalue**, and the variance captured is that eigenvalue.
6. For PC2, add the constraint $\mathbf{u}\perp\mathbf{v}_1$; the same argument gives the eigenvector with the second-largest eigenvalue, and so on.

## [example] Solved numerical example

Five centred 2-D points: (2, 1.8), (1, 1.2), (0, −0.2), (−1, −0.8), (−2, −2).

1. Covariance ($n-1 = 4$): $\sum x^2 = 10$, $\sum y^2 = 3.24 + 1.44 + 0.04 + 0.64 + 4 = 9.36$, $\sum xy = 3.6 + 1.2 + 0 + 0.8 + 4 = 9.6$.
   $\Sigma = \frac14\begin{bmatrix}10 & 9.6\\ 9.6 & 9.36\end{bmatrix} = \begin{bmatrix}2.5 & 2.4\\ 2.4 & 2.34\end{bmatrix}$.
2. Eigenvalues: trace $= 4.84$, det $= 2.5\cdot2.34 - 2.4^2 = 0.09$. $\lambda = \frac{4.84 \pm\sqrt{4.84^2 - 4\cdot0.09}}{2} = \frac{4.84 \pm 4.803}{2}$ → $\lambda_1 = 4.821$, $\lambda_2 = 0.019$.
3. PC1 direction: solve $(\Sigma - 4.821I)\mathbf{v} = 0$ → $-2.321v_1 + 2.4v_2 = 0$ → $\mathbf{v}_1 \propto (2.4, 2.321)$ → normalised (0.719, 0.695).
4. Explained variance: $4.821/4.84 = 99.6\%$. The data is essentially one-dimensional along the diagonal.
5. Score of the first point: $(2, 1.8)\cdot(0.719, 0.695) = 1.438 + 1.251 = 2.689$.

## [visual] Graphical representation

A tilted elliptical cloud with two arrows from its centre: a long arrow along the major axis (PC1, length ∝ $\sqrt{\lambda_1}$) and a short perpendicular one (PC2). Projecting each point onto the long arrow collapses the ellipse onto a line; the short perpendicular segments are the reconstruction errors.

## [simulation] Interactive simulation

Generate correlated 2-D data, rotate and stretch it, and watch the principal axes, the explained-variance bars and the projection onto PC1 update. Increase noise in the minor direction to see PC2's share grow.

::viz[pca]

PCA's directions are eigenvectors; explore what eigenvectors mean geometrically with a matrix transformation:

::viz[vector-transform]

## [python_full] Full program (longer)

PCA from scratch via eigendecomposition and via SVD, verified against scikit-learn:

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)          # 1797 images of 8x8 = 64 pixels
Xc = X - X.mean(axis=0)

# 1) Eigendecomposition of the covariance matrix
cov = Xc.T @ Xc / (len(X) - 1)
evals, evecs = np.linalg.eigh(cov)            # ascending order for symmetric matrices
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:, order]

# 2) SVD of the centred data
U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
print("eigenvalues == S²/(n−1):", np.allclose(evals[:10], (S[:10] ** 2) / (len(X) - 1)))

ratio = evals / evals.sum()
k = int(np.searchsorted(np.cumsum(ratio), 0.90) + 1)
print(f"components for 90% variance: {k} of 64")

# 3) Project and reconstruct with k components
Z = Xc @ evecs[:, :k]
X_hat = Z @ evecs[:, :k].T + X.mean(axis=0)
print(f"mean squared reconstruction error: {((X - X_hat) ** 2).mean():.3f}")

# 4) Compare with scikit-learn (signs of components may flip)
sk = PCA(n_components=k).fit(X)
print("same explained variance:", np.allclose(sk.explained_variance_, evals[:k]))
print("same subspace:", np.allclose(np.abs(sk.components_ @ evecs[:, :k]), np.eye(k), atol=1e-6))
```

Visualising digits in 2-D:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA

X, y = load_digits(return_X_y=True)
Z = PCA(n_components=2).fit_transform(X)
plt.figure(figsize=(6, 5))
sc = plt.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=8)
plt.colorbar(sc, label="digit")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Digits projected onto the first two principal components")
plt.show()
```

## [walkthrough] Code walkthrough

- `X - X.mean(axis=0)` centres every pixel column; PCA is meaningless without it.
- `np.linalg.eigh` is the solver for symmetric matrices (faster and more accurate than `eig`); it returns ascending eigenvalues, so we reverse the order.
- The SVD check confirms $\lambda_i = s_i^2/(n-1)$.
- `np.searchsorted(np.cumsum(ratio), 0.90)` finds the smallest $k$ reaching 90% cumulative variance (about 21 of 64 for digits).
- Reconstruction maps scores back with $V_k^\top$ and re-adds the mean.
- The scikit-learn comparison checks the subspace rather than raw components, because eigenvector **signs are arbitrary**.
- The plot shows digit classes partially separating in just two linear dimensions.

## [usecase] Practical AI application

- **Embedding compression**: reduce 1,536-d text embeddings to 256-d to cut vector-index memory and latency, checking retrieval recall afterwards.
- **Visualisation** of embeddings, activations or customer segments.
- **Denoising**: reconstruct signals or images from the top components.
- **Anomaly detection**: points with large reconstruction error don't follow the normal correlation structure (used for sensor and fraud monitoring).
- **Preprocessing** for models sensitive to collinearity, and for speeding up k-NN/clustering.
- **Finance**: yield-curve factors (level, slope, curvature) are the first three PCs of interest rates.
- **Drift monitoring**: track the data's projection onto training PCs over time.

## [mistakes] Common mistakes

- **Not centring** (or not scaling when units differ).
- **Fitting PCA on the full dataset** before the train/test split — leakage.
- Assuming top-variance components are the most **predictive**.
- Interpreting component **signs** — they are arbitrary.
- Using PCA output for interpretability without examining loadings.
- Applying PCA to **sparse** data (centring destroys sparsity) — use TruncatedSVD instead.
- Expecting PCA to separate clusters that differ non-linearly.

## [summary] Summary and revision notes

- Centre (and usually standardise) → covariance → eigenvectors sorted by eigenvalue → project.
- PCs are orthonormal directions of maximum variance; $\lambda_j$ = variance along PC $j$.
- Max variance ⇔ min reconstruction error; optimal by Eckart–Young.
- Compute with SVD: $V$ = directions, $s^2/(n-1)$ = variances, $Z = US$.
- Choose $k$ by cumulative explained variance or downstream validation.
- Linear, unsupervised, scale-sensitive; fit on training data only.

## [research] Research-level notes

- **Probabilistic PCA** (Tipping & Bishop, 1999) frames PCA as a latent Gaussian model, enabling likelihoods, missing-data handling and mixtures; factor analysis allows per-feature noise.
- **Kernel PCA** (Schölkopf et al., 1998) performs PCA in a feature space defined by a kernel, capturing non-linear structure.
- **Robust PCA** (Candès et al., 2011) decomposes a matrix into low-rank plus sparse parts.
- **Randomised SVD** (Halko, Martinsson & Tropp, 2011) computes top components of huge matrices efficiently.
- **High-dimensional theory:** when $d/n$ is not small, sample eigenvalues are biased (Marchenko–Pastur law); spiked covariance models predict when PCs are detectable (BBP phase transition).
- **Low-rank structure in deep learning:** the success of LoRA and of compressing weight matrices by truncated SVD reflects how much low-rank structure trained networks contain.
