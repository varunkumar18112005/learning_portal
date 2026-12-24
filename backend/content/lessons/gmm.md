---
slug: gmm
summary: A Gaussian mixture model describes data as a weighted sum of Gaussian distributions and assigns each point a probability of belonging to each component. Learn the model, the EM algorithm (E-step responsibilities, M-step updates), covariance types, choosing the number of components with BIC, soft clustering, density estimation and anomaly scoring.
difficulty: intermediate
minutes: 45
prerequisites: [kmeans, probability-distributions, expectation-variance]
visualizations: [distributions, kmeans]
next: dimensionality-reduction
tags: [gaussian mixture model, gmm, expectation maximization, em algorithm, soft clustering, bic, covariance, density estimation]
practice:
  - q: "A 1-D mixture has two components with equal weights: N(0, 1) and N(4, 1). For x = 1, compute the responsibility of component 1. (Density of N(μ,1) at x is ∝ exp(−(x−μ)²/2).)"
    solution: "Unnormalised: component 1: 0.5·exp(−0.5) = 0.5·0.6065 = 0.3033; component 2: 0.5·exp(−4.5) = 0.5·0.0111 = 0.00555. Responsibility r₁ = 0.3033/(0.3033 + 0.00555) ≈ 0.982."
  - q: "How does a GMM differ from k-means?"
    solution: "GMM gives soft assignments (probabilities) instead of hard labels, models each cluster's covariance (elongated, rotated, differently sized clusters) and mixture weights (different cluster sizes), and is a full probabilistic density model, giving likelihoods for anomaly detection and principled model selection via BIC. k-means is the limit of a GMM with equal spherical covariances shrinking to zero and hard assignments."
  - q: "You fit GMMs with 1–8 components and get BIC values 5200, 4300, 4100, 4120, 4150, 4190, 4230, 4280. How many components do you choose?"
    solution: "Lowest BIC is 4100 at 3 components. BIC penalises the number of parameters, so beyond 3 the extra likelihood doesn't justify the added complexity."
interview:
  - q: "Explain the EM algorithm for Gaussian mixtures."
    a: "EM maximises the likelihood of a model with latent variables (which component generated each point). E-step: given current parameters, compute responsibilities r_ik = π_k N(x_i|μ_k,Σ_k) / Σ_j π_j N(x_i|μ_j,Σ_j), the posterior probability that point i came from component k. M-step: update parameters using responsibilities as soft counts: N_k = Σ_i r_ik, π_k = N_k/n, μ_k = Σ_i r_ik x_i / N_k, Σ_k = Σ_i r_ik (x_i − μ_k)(x_i − μ_k)ᵀ / N_k. Each iteration never decreases the likelihood; it converges to a local maximum, so initialise well (k-means) and use several restarts."
  - q: "What problems can occur when fitting GMMs and how are they handled?"
    a: "Local optima (use multiple inits, k-means initialisation), singular covariances when a component collapses onto one point or a few points making the likelihood infinite (add a regularisation term reg_covar to the diagonal, use simpler covariance types), too many parameters in high dimensions with full covariances (use diagonal/tied covariances or reduce dimensions), and choosing the number of components (BIC/AIC, cross-validated likelihood, or a Bayesian GMM with a Dirichlet process prior that prunes components)."
quiz:
  - kind: mcq
    prompt: "In a GMM, a responsibility is:"
    options: ["A mixture weight", "The posterior probability that a component generated a given point", "A covariance matrix", "The number of components"]
    answer: 1
    explanation: "Computed in the E-step."
  - kind: mcq
    prompt: "Lower BIC indicates:"
    options: ["A worse model", "A better trade-off between fit and complexity", "More components always", "Overfitting"]
    answer: 1
    explanation: "BIC = −2 log L + p log n."
  - kind: mcq
    prompt: "covariance_type='spherical' means each component has:"
    options: ["A full covariance matrix", "A single variance shared by all dimensions", "No variance", "The same covariance as all others"]
    answer: 1
    explanation: "'tied' means all components share one full covariance."
  - kind: mcq
    prompt: "GMMs can be used for anomaly detection by:"
    options: ["Flagging points with low likelihood under the fitted mixture", "Counting components", "Using the largest weight", "Sorting by x"]
    answer: 0
    explanation: "score_samples gives log-density."
---

## [overview] What is a Gaussian mixture model?

A **Gaussian mixture model (GMM)** assumes data are generated from $K$ Gaussian components:

$$p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x \mid \mu_k, \Sigma_k), \qquad \sum_k \pi_k = 1$$

- $\pi_k$: mixture weight (component size).
- $\mu_k$: mean; $\Sigma_k$: covariance (shape, orientation, spread).

Each point gets **soft assignments** — probabilities of belonging to each component — and the model provides a full **density** $p(x)$.

## [why] Why this matters for AI engineers

- **Soft clustering** with uncertainty: a customer can be 70% "bargain hunter", 30% "premium".
- **Elliptical, differently sized clusters** that k-means can't model.
- **Density estimation and anomaly detection**: low $p(x)$ → unusual point.
- **EM** is a fundamental algorithm for latent-variable models (HMMs, topic models, missing data, VAEs' conceptual cousin).
- Classic uses: speaker identification, background subtraction in video, generative models of features.

## [intuition] The intuition

Heights of a mixed group of adults form one lumpy distribution. A GMM explains it as two overlapping bell curves (say, two populations) with their own averages and spreads. A person of 172 cm might be 60% likely from one bell and 40% from the other — the GMM doesn't force a hard choice. EM figures out the bells: guess them, softly assign people, re-estimate the bells from those soft assignments, repeat.

## [technical] How it works

### EM algorithm

Initialise (often from k-means), then iterate:

**E-step** — responsibilities:

$$r_{ik} = \frac{\pi_k \mathcal{N}(x_i \mid \mu_k, \Sigma_k)}{\sum_j \pi_j \mathcal{N}(x_i \mid \mu_j, \Sigma_j)}$$

**M-step** — weighted updates with $N_k = \sum_i r_{ik}$:

$$\pi_k = \frac{N_k}{n}, \quad \mu_k = \frac{1}{N_k}\sum_i r_{ik} x_i, \quad \Sigma_k = \frac{1}{N_k}\sum_i r_{ik}(x_i - \mu_k)(x_i - \mu_k)^\top$$

The log-likelihood $\sum_i \log p(x_i)$ never decreases; stop when it changes less than a tolerance. Converges to a local maximum → multiple initialisations (`n_init`).

### Covariance types

| Type | Shape | Parameters per component (d dims) |
|---|---|---|
| `full` | any ellipse, own orientation | $d(d+1)/2$ |
| `tied` | all components share one full covariance | shared |
| `diag` | axis-aligned ellipses | $d$ |
| `spherical` | circles, one variance | 1 |

### Choosing K

- **BIC** $= -2\log L + p \log n$ (lower is better); **AIC** $= -2 \log L + 2p$.
- Held-out log-likelihood.
- **Bayesian GMM** (`BayesianGaussianMixture`) with a Dirichlet process prior shrinks unneeded components' weights to ~0.

### GMM vs k-means

| | k-means | GMM |
|---|---|---|
| assignment | hard | soft (probabilities) |
| cluster shape | spherical, equal size | ellipses, any size |
| output | centroids | full density model |
| cost | cheaper | more parameters, slower |

### Practical issues

Scale features; regularise covariances (`reg_covar`); reduce dimensions for high-d data; beware components collapsing on duplicates.

## [simple] A simple program to start with

A Gaussian mixture gives a chance for each group instead of one fixed answer.

```python
from sklearn.mixture import GaussianMixture

heights = [[148], [150], [152], [155], [175], [178], [180], [183]]

model = GaussianMixture(n_components=2, random_state=0)
model.fit(heights)

for height in [150, 165, 180]:
    chances = model.predict_proba([[height]])[0]
    print(height, "->", [round(float(c) * 100) for c in chances], "%")
```

```output
150 -> [0, 100] %
165 -> [92, 8] %
180 -> [100, 0] %
```

**What it does:** 150 and 180 clearly belong to one group each. K-means must also put 165 fully in one group, but a mixture can say how sure it is.

## [example] Worked example: one EM step in 1-D

Data: 1, 2, 3, 7, 8, 9. Start: $\mu_1 = 2$, $\mu_2 = 6$, $\sigma^2 = 1$ for both, $\pi = (0.5, 0.5)$.

**E-step** for x = 7: densities ∝ $\exp(-(7-2)^2/2) = e^{-12.5} ≈ 3.7 \times 10^{-6}$ and $\exp(-(7-6)^2/2) = e^{-0.5} = 0.61$ → $r_{2} ≈ 1.0$. For x = 3: $e^{-0.5} = 0.61$ vs $e^{-4.5} = 0.011$ → $r_1 = 0.982$.

Responsibilities for component 1 are ≈ (1.0, 1.0, 0.982, 0.0, 0.0, 0.0).

**M-step**: $N_1 ≈ 2.98$; $\mu_1 = (1 + 2 + 0.982 \cdot 3)/2.98 ≈ 1.99$; $\mu_2 = (0.018 \cdot 3 + 7 + 8 + 9)/3.02 ≈ 7.97$. The second mean jumps from 6 to ≈ 8 in one step; a few more iterations converge to means 2 and 8.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

# EM from scratch in 1-D (the worked example)
x = np.array([1, 2, 3, 7, 8, 9], dtype=float)
mu, var, pi = np.array([2.0, 6.0]), np.array([1.0, 1.0]), np.array([0.5, 0.5])
def normal_pdf(x, m, v):
    return np.exp(-(x - m) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
for it in range(1, 6):
    dens = pi * normal_pdf(x[:, None], mu, var)                      # E-step
    r = dens / dens.sum(axis=1, keepdims=True)
    loglik = np.sum(np.log(dens.sum(axis=1)))
    Nk = r.sum(axis=0)                                              # M-step
    mu = (r * x[:, None]).sum(axis=0) / Nk
    var = (r * (x[:, None] - mu) ** 2).sum(axis=0) / Nk + 1e-6
    pi = Nk / len(x)
    if it in (1, 2, 5):
        print(f"iteration {it}: log-lik {loglik:.3f}, r(component 1) {r[:, 0].round(3)}, means {mu.round(2)}, variances {var.round(2)}")

# Practice question: responsibility for x = 1 with N(0,1), N(4,1)
a, b = 0.5 * np.exp(-0.5), 0.5 * np.exp(-4.5)
print(f"\nresponsibility of component 1 for x=1: {a / (a + b):.3f}")

# Elongated, differently sized clusters: GMM (full covariance) vs k-means
X, y = make_blobs(n_samples=[600, 200, 200], centers=[[0, 0], [4, 4], [0, 6]], random_state=0)
X = X @ np.array([[0.6, -0.6], [-0.4, 0.9]])                     # stretch and rotate
km = KMeans(3, n_init=10, random_state=0).fit_predict(X)
print(f"\n{'model':22s} ARI")
print(f"{'k-means':22s} {adjusted_rand_score(y, km):.3f}")
for cov in ["spherical", "diag", "tied", "full"]:
    g = GaussianMixture(3, covariance_type=cov, n_init=3, random_state=0).fit(X)
    print(f"{'GMM ' + cov:22s} {adjusted_rand_score(y, g.predict(X)):.3f}   BIC {g.bic(X):8.1f}")

# Choosing the number of components with BIC
print()
for k in range(1, 7):
    g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=0).fit(X)
    print(f"K={k}: BIC {g.bic(X):8.1f}")

# Soft assignments: points between clusters get split probabilities
g = GaussianMixture(3, covariance_type="full", n_init=3, random_state=0).fit(X)
proba = g.predict_proba(X)
uncertain = np.sum(proba.max(axis=1) < 0.8)
print(f"\nweights {g.weights_.round(2)}; {uncertain} of {len(X)} points have max membership < 0.8")

# Density for anomaly detection: flag the least likely 1%
log_dens = g.score_samples(X)
threshold = np.percentile(log_dens, 1)
new_points = np.array([[0.0, 0.0], [10.0, -10.0]])
for p, s in zip(new_points, g.score_samples(new_points)):
    print(f"point {p}: log-density {s:7.2f} -> {'ANOMALY' if s < threshold else 'normal'}")

# Bayesian GMM prunes unneeded components automatically
bg = BayesianGaussianMixture(n_components=10, weight_concentration_prior=0.01, max_iter=500, random_state=0).fit(X)
print("Bayesian GMM weights (10 allowed):", np.sort(bg.weights_)[::-1].round(3))
```

## [mistakes] Common mistakes

- **Unscaled features** with spherical/diagonal covariances.
- **Full covariances in high dimensions** with little data → singular or overfitted components.
- **Single initialisation** — EM finds local maxima.
- **Choosing K by likelihood alone** (always increases) — use BIC or held-out likelihood.
- **Assuming Gaussian shape** for heavily skewed or non-convex clusters.
- **Interpreting soft probabilities as calibrated certainties** when the model is misspecified.

## [summary] Key takeaways

- A GMM models data as a weighted sum of Gaussians, giving soft memberships and a density.
- EM alternates computing responsibilities (E) and weighted parameter updates (M).
- Covariance type controls cluster shapes; choose K with BIC or a Bayesian GMM.
- Use GMMs for elliptical clusters, soft segmentation and likelihood-based anomaly detection.
