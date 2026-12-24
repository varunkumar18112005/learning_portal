---
slug: mutual-information
summary: Mutual information measures how much knowing one variable tells you about another — capturing any kind of dependence, not just linear correlation. It is used for feature selection, contrastive representation learning and understanding what models encode.
difficulty: advanced
minutes: 35
prerequisites: [kl-divergence, covariance-correlation]
visualizations: [entropy]
next: information-gain
tags: [information theory, mutual information, feature selection, dependence, contrastive learning]
practice:
  - q: "Joint table: P(X=0,Y=0)=0.4, P(X=0,Y=1)=0.1, P(X=1,Y=0)=0.1, P(X=1,Y=1)=0.4. Compute I(X;Y) in bits."
    solution: "Marginals are all 0.5. I = Σ p(x,y) log₂(p(x,y)/(p(x)p(y))) = 2·0.4·log₂(1.6) + 2·0.1·log₂(0.4) = 0.8·0.678 + 0.2·(−1.322) = 0.542 − 0.264 ≈ 0.278 bits."
  - q: "X is uniform on {−2, −1, 1, 2} and Y = X². What is the Pearson correlation? The mutual information?"
    solution: "Correlation is 0 by symmetry. Y takes values 1 or 4 with probability 0.5 each and is fully determined by X, so I(X;Y) = H(Y) = 1 bit. MI detects the dependence that correlation misses."
  - q: "Why might mutual-information feature selection pick redundant features, and how does mRMR address this?"
    solution: "Ranking features by I(feature; target) independently can select several near-copies of the same informative feature. mRMR (minimum redundancy, maximum relevance) adds features that have high MI with the target but low MI with features already selected."
interview:
  - q: "How does mutual information differ from correlation?"
    a: "Pearson correlation only measures linear association and can be zero for strongly dependent variables (e.g. Y = X²). Mutual information I(X;Y) = KL(p(x,y)‖p(x)p(y)) is zero if and only if X and Y are independent, and captures any form of dependence. It's harder to estimate for continuous data (needs binning, k-NN or neural estimators) and has no sign or direction."
  - q: "How is mutual information connected to contrastive learning?"
    a: "Contrastive objectives like InfoNCE (used in CLIP, SimCLR and sentence-embedding training) classify the true positive pair among many negatives. The InfoNCE loss gives a lower bound on the mutual information between the two views' representations (bounded by log of the number of negatives + 1), so training maximises shared information between, e.g., an image and its caption."
quiz:
  - kind: mcq
    prompt: "I(X;Y) = 0 if and only if:"
    options: ["X and Y are uncorrelated", "X and Y are independent", "X = Y", "H(X) = 0"]
    answer: 1
    explanation: "MI captures all dependence."
  - kind: mcq
    prompt: "Which identity is correct?"
    options: ["I(X;Y) = H(X) + H(Y|X)", "I(X;Y) = H(X) − H(X|Y)", "I(X;Y) = H(X, Y)", "I(X;Y) = KL(p(x)‖p(y))"]
    answer: 1
    explanation: "Reduction in uncertainty about X from knowing Y."
  - kind: mcq
    prompt: "Mutual information is:"
    options: ["Asymmetric", "Symmetric: I(X;Y) = I(Y;X)", "Always ≤ 0", "Only for continuous variables"]
    answer: 1
    explanation: "Unlike KL, it's symmetric."
  - kind: numeric
    prompt: "Y is an exact copy of X, which is a fair coin. I(X;Y) in bits?"
    answer: 1
    tolerance: 0
    explanation: "I = H(X) = 1."
---

## [overview] What is mutual information?

**Mutual information** (MI) measures how much information two random variables share, or equivalently, how much knowing one **reduces uncertainty** about the other:

$$I(X; Y) = H(X) - H(X\mid Y) = H(Y) - H(Y\mid X)$$

It can also be written as the KL divergence between the joint distribution and the product of marginals (what the joint would be if they were independent):

$$I(X; Y) = \sum_{x, y}p(x, y)\log\frac{p(x, y)}{p(x)\,p(y)} = \text{KL}\big(p(x, y)\,\|\,p(x)p(y)\big)$$

- $I\ge0$, and $I = 0$ **iff** $X$ and $Y$ are independent.
- Symmetric: $I(X;Y) = I(Y;X)$.
- $I(X;X) = H(X)$.

## [why] Why this matters for AI engineers

- **Feature selection**: rank features by MI with the target (scikit-learn's `mutual_info_classif` / `mutual_info_regression`), catching non-linear relationships correlation misses.
- **Decision trees**: information gain is the MI between a split and the label.
- **Contrastive learning**: InfoNCE (CLIP, SimCLR, embedding models) maximises a lower bound on MI between paired views.
- **Representation analysis**: the information-bottleneck view, probing what a layer encodes.
- **Data understanding**: detecting redundant features and hidden dependencies.

## [intuition] The intuition

Draw two overlapping circles: one is the uncertainty in $X$ ($H(X)$), the other the uncertainty in $Y$. The **overlap** is the mutual information: the part of the uncertainty they share. If the circles don't overlap, knowing one tells you nothing about the other. If one circle sits inside the other, knowing the larger tells you everything about the smaller.

Example: knowing today's weather tells you a lot about whether people carry umbrellas (high MI), and almost nothing about tomorrow's lottery numbers (MI ≈ 0).

::viz[entropy]

## [technical] How it works

### Entropy relationships

$$I(X;Y) = H(X) + H(Y) - H(X, Y)$$

- $H(X\mid Y)$: uncertainty left in $X$ after seeing $Y$.
- $H(X, Y)$: joint uncertainty.

### MI vs correlation

| | Pearson $r$ | Mutual information |
|---|---|---|
| Detects | linear dependence | any dependence |
| Zero means | no linear relationship | independence |
| Scale | $[-1, 1]$ | $[0, \min(H(X), H(Y))]$ for discrete |
| Easy to estimate | yes | harder for continuous data |

For jointly Gaussian variables: $I = -\frac12\log(1 - \rho^2)$.

### Estimating MI

- **Discrete**: plug counts into the formula (biased upward for small samples).
- **Continuous**: binning (sensitive to bin choice), **k-nearest-neighbour estimators** (Kraskov; used by scikit-learn), or neural estimators (MINE, InfoNCE bounds).

### Normalised variants

MI's scale depends on entropies. **Normalised MI** (NMI), e.g. $\frac{2I}{H(X) + H(Y)}$, lies in $[0, 1]$ and is used to compare clusterings against labels.

### Data processing inequality

If $X\to Y\to Z$ form a chain (Z computed from Y only), then $I(X;Z)\le I(X;Y)$: processing can't create information about $X$. A network layer can't know more about the input than the previous layer.

## [simple] A simple program to start with

Mutual information tells you how much one thing helps you to guess another.

```python
from sklearn.metrics import mutual_info_score

umbrella = [1, 1, 1, 0, 0, 0, 1, 0]
rain     = [1, 1, 1, 0, 0, 0, 1, 0]
coin     = [1, 0, 1, 0, 1, 0, 0, 1]

print("Umbrella and rain:", round(mutual_info_score(umbrella, rain), 2))
print("Coin and rain:", round(mutual_info_score(coin, rain), 2))
```

```output
Umbrella and rain: 0.69
Coin and rain: 0.0
```

**What it does:** Seeing an umbrella tells you a lot about the rain. A coin toss tells you nothing, so its score is 0.

## [example] Worked example

Weather $W$ and umbrella $U$:

| | $U$ = yes | $U$ = no |
|---|---|---|
| rain | 0.25 | 0.05 |
| dry | 0.05 | 0.65 |

Marginals: $P(\text{rain}) = 0.3$, $P(U = \text{yes}) = 0.3$.

$$I = 0.25\log_2\frac{0.25}{0.09} + 0.05\log_2\frac{0.05}{0.21} + 0.05\log_2\frac{0.05}{0.21} + 0.65\log_2\frac{0.65}{0.49}$$
$$\approx 0.25(1.474) + 2\times0.05(-2.070) + 0.65(0.408) \approx 0.368 - 0.207 + 0.265 = 0.426\text{ bits}$$

$H(W) = H(0.3)\approx0.881$ bits, so seeing the umbrella removes about half the uncertainty about the weather.

## [python_full] Full program (longer)

```python
import numpy as np

def mutual_information(joint):
    joint = np.asarray(joint, float)
    joint /= joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log2(joint[nz] / (px @ py)[nz])))

print("umbrella/weather MI:", round(mutual_information([[0.25, 0.05], [0.05, 0.65]]), 3), "bits")
print("independent table   :", round(mutual_information([[0.15, 0.15], [0.35, 0.35]]), 3))
print("copy of a fair coin :", mutual_information([[0.5, 0], [0, 0.5]]))

# Correlation misses Y = X^2; MI does not
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 50_000)
y = x**2 + rng.normal(0, 0.02, x.size)
noise = rng.uniform(-1, 1, x.size)

def mi_binned(a, b, bins=20):
    joint, _, _ = np.histogram2d(a, b, bins=bins)
    return mutual_information(joint)

print("corr(x, x^2) =", round(np.corrcoef(x, y)[0, 1], 3), "  MI =", round(mi_binned(x, y), 3), "bits")
print("corr(x, noise) =", round(np.corrcoef(x, noise)[0, 1], 3), "  MI =", round(mi_binned(x, noise), 3), "bits (small positive bias from binning)")

# Feature ranking by MI with a binary label
n = 20_000
f_linear = rng.normal(size=n)
f_quad = rng.normal(size=n)
f_useless = rng.normal(size=n)
label = ((f_linear + f_quad**2 + rng.normal(0, 0.5, n)) > 1).astype(int)
for name, f in [("linear", f_linear), ("quadratic", f_quad), ("useless", f_useless)]:
    joint, _, _ = np.histogram2d(f, label, bins=[20, 2])
    print(f"{name:9s} MI = {mutual_information(joint):.3f} bits   |corr| = {abs(np.corrcoef(f, label)[0, 1]):.3f}")
```

## [mistakes] Common mistakes

- **Trusting raw MI estimates on small samples.** Discrete plug-in estimates are biased upward; independent variables show small positive MI.
- **Comparing MI across features with different numbers of categories** without normalising (high-cardinality features look artificially informative).
- **Using MI ranking alone** and selecting redundant features.
- **Forgetting that MI has no direction or sign.** It tells you that variables are related, not how.

## [summary] Key takeaways

- $I(X;Y) = H(X) - H(X\mid Y)$ = shared information = KL(joint ‖ product of marginals).
- Zero iff independent; symmetric; captures non-linear dependence.
- Used for feature selection, decision trees, clustering evaluation (NMI) and contrastive learning (InfoNCE).
- Estimation for continuous data is tricky: use k-NN or binning with care.
