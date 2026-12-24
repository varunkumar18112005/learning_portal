---
slug: map-estimation
summary: Maximum A Posteriori estimation combines the likelihood of the data with a prior belief about the parameters. It explains why L2 and L1 regularisation work — they are Gaussian and Laplace priors in disguise.
difficulty: intermediate
minutes: 35
prerequisites: [mle, bayes-theorem]
visualizations: [bayes, polynomial-fit]
next: loss-functions
tags: [statistics, map, prior, posterior, regularization, bayesian]
practice:
  - q: "A coin shows 3 heads in 3 flips. With a Beta(2, 2) prior on p, what is the MAP estimate? Compare with the MLE."
    solution: "Posterior is Beta(2 + 3, 2 + 0) = Beta(5, 2). Its mode (MAP) is (5 − 1)/(5 + 2 − 2) = 4/5 = 0.8. The MLE is 3/3 = 1.0; the prior pulls the estimate toward 0.5."
  - q: "Show that MAP with a Gaussian prior w ~ N(0, τ²) on linear regression weights (Gaussian noise σ²) gives ridge regression. What is λ?"
    solution: "−log posterior = (1/2σ²)Σ(yᵢ − wᵀxᵢ)² + (1/2τ²)‖w‖² + const. Multiplying by 2σ² gives Σ(yᵢ − wᵀxᵢ)² + (σ²/τ²)‖w‖², so λ = σ²/τ². A stronger prior (smaller τ) means more regularisation."
  - q: "Which prior corresponds to L1 (lasso) regularisation, and why does it give sparse solutions?"
    solution: "A Laplace prior p(w) ∝ exp(−|w|/b). Its sharp peak at zero puts a lot of prior mass exactly at 0, and its −log is the L1 norm, whose constant gradient pushes small weights to exactly zero."
interview:
  - q: "What is the difference between MLE, MAP and full Bayesian inference?"
    a: "MLE maximises p(data|θ). MAP maximises p(θ|data) ∝ p(data|θ)p(θ), adding a prior, which acts as regularisation; it still returns a single point estimate. Full Bayesian inference keeps the entire posterior distribution and averages predictions over it, giving calibrated uncertainty, but it is usually intractable, so it is approximated with MCMC, variational inference, Laplace approximations or ensembles."
  - q: "Why is weight decay described as a Gaussian prior?"
    a: "Adding (λ/2)‖w‖² to the loss equals adding −log of a zero-mean Gaussian prior with variance 1/λ (up to a constant). Minimising the regularised loss is therefore MAP estimation: it prefers small weights unless the data strongly support large ones."
quiz:
  - kind: mcq
    prompt: "MAP maximises:"
    options: ["p(data | θ)", "p(θ | data)", "p(θ)", "p(data)"]
    answer: 1
    explanation: "The posterior, ∝ likelihood × prior."
  - kind: mcq
    prompt: "L2 regularisation corresponds to which prior on the weights?"
    options: ["Uniform", "Gaussian centred at 0", "Laplace", "Poisson"]
    answer: 1
    explanation: "−log N(0, τ²) ∝ ‖w‖²."
  - kind: mcq
    prompt: "As the amount of data grows very large, the MAP estimate:"
    options: ["Ignores the data", "Approaches the MLE", "Becomes the prior mean", "Becomes undefined"]
    answer: 1
    explanation: "The likelihood dominates the fixed prior."
  - kind: numeric
    prompt: "With a Beta(1, 1) (uniform) prior and 7 heads in 10 flips, what is the MAP estimate of p?"
    answer: 0.7
    tolerance: 0.001
    explanation: "A uniform prior makes MAP equal to MLE."
---

## [overview] What is MAP estimation?

**Maximum A Posteriori (MAP)** estimation picks the parameters that are most probable **after** seeing the data, combining the evidence with a **prior** belief:

$$\hat\theta_{\text{MAP}} = \arg\max_\theta\ p(\theta\mid\text{data}) = \arg\max_\theta\ \underbrace{p(\text{data}\mid\theta)}_{\text{likelihood}}\ \underbrace{p(\theta)}_{\text{prior}}$$

(The evidence $p(\text{data})$ doesn't depend on $\theta$, so it drops out.) In log form:

$$\hat\theta_{\text{MAP}} = \arg\min_\theta\ \Big[\underbrace{-\log p(\text{data}\mid\theta)}_{\text{data loss}}\ \underbrace{-\log p(\theta)}_{\text{regulariser}}\Big]$$

## [why] Why this matters for AI engineers

- It explains **regularisation**: L2 weight decay = Gaussian prior, L1 = Laplace prior.
- It tells you how to **set regularisation strength**: it encodes how strongly you believe weights should be small, relative to noise.
- It **fixes MLE's overconfidence** with small data (no more probability-zero events).
- **Smoothing** in language models and Naive Bayes (add-one / Laplace smoothing) is MAP with a Dirichlet prior.
- It's the bridge between classical ML and Bayesian deep learning.

## [intuition] The intuition

A new restaurant has two reviews, both 5 stars. MLE says "this is a perfect restaurant". Your experience says most restaurants are around 3.5–4 stars (the prior). MAP blends the two: "probably good, maybe 4.3, but two reviews isn't much". After 500 reviews averaging 4.8, the data overwhelm the prior and MAP ≈ MLE.

The prior acts like **imaginary data** you've already seen. A Beta(2, 2) prior on a coin is like having seen 1 head and 1 tail before you start.

::viz[bayes]

## [technical] How it works

### Coin example with a Beta prior

Prior $p\sim\text{Beta}(\alpha, \beta)$. After $k$ heads in $n$ flips, the posterior is $\text{Beta}(\alpha + k, \beta + n - k)$ (the Beta prior is **conjugate** to the Bernoulli likelihood). Its mode is

$$\hat p_{\text{MAP}} = \frac{k + \alpha - 1}{n + \alpha + \beta - 2}$$

With $\alpha = \beta = 1$ (uniform prior) this is the MLE $k/n$. With $\alpha = \beta = 2$ it's $\frac{k + 1}{n + 2}$ (Laplace smoothing).

### Linear regression: priors are regularisers

Gaussian noise $y = \mathbf{w}^\top\mathbf{x} + \varepsilon$, $\varepsilon\sim\mathcal{N}(0, \sigma^2)$:

| Prior on $\mathbf{w}$ | $-\log p(\mathbf{w})$ | Resulting method |
|---|---|---|
| none / uniform | const | ordinary least squares (MLE) |
| $\mathcal{N}(0, \tau^2\mathbf{I})$ | $\frac{1}{2\tau^2}\|\mathbf{w}\|_2^2$ | **ridge** (L2), $\lambda = \sigma^2/\tau^2$ |
| Laplace$(0, b)$ | $\frac{1}{b}\|\mathbf{w}\|_1$ | **lasso** (L1), sparse weights |

### Limits of MAP

- It's still a **point estimate**: no uncertainty about $\theta$ is retained.
- It depends on the **parameterisation** (the mode moves if you transform $\theta$).
- Full Bayesian inference averages predictions over the posterior instead; approximations include MCMC, variational inference and deep ensembles.

::viz[polynomial-fit]

In the polynomial-fit simulation, a high-degree fit without regularisation chases noise. A prior preferring small coefficients (ridge) tames the curve, the same bias–variance trade-off seen from the Bayesian side.

## [simple] A simple program to start with

MAP uses the data **and** what you believed before.

```python
heads = 3
tosses = 3
print("From data only:", heads / tosses)

# Belief: coins are normally fair. Add 5 imaginary heads and 5 tails.
print("With the belief:", round((heads + 5) / (tosses + 10), 2))
```

```output
From data only: 1.0
With the belief: 0.62
```

**What it does:** Three heads in a row does not mean that the coin always gives heads. Adding our belief gives a more sensible answer, 0.62. With more real tosses, the belief matters less.

## [example] Worked example: smoothing a click-through rate

New ad: 0 clicks in 20 impressions. Historical ads average about 2% CTR.

1. MLE: $0/20 = 0$. The ad would never be shown again, which is clearly overconfident.
2. Encode the prior as Beta(2, 98): mean $2/100 = 2\%$, worth about 100 "virtual impressions".
3. Posterior: Beta(2 + 0, 98 + 20) = Beta(2, 118). MAP $= \frac{2 - 1}{2 + 118 - 2} = 1/118 \approx 0.85\%$; posterior mean $= 2/120\approx1.7\%$.
4. The estimate is lowered by the evidence but not collapsed to zero. After thousands of impressions, the data will dominate.

## [python_full] Full program (longer)

```python
import numpy as np

# Coin: MLE vs MAP with Beta priors after 3 heads in 3 flips
k, n = 3, 3
for a, b in [(1, 1), (2, 2), (10, 10)]:
    map_est = (k + a - 1) / (n + a + b - 2)
    print(f"Beta({a},{b}) prior -> MAP = {map_est:.3f}   (MLE = {k / n:.3f})")

# MAP converges to MLE as data grows (true p = 0.7, strong Beta(10,10) prior)
rng = np.random.default_rng(0)
for n in (5, 50, 500, 5000):
    k = rng.binomial(n, 0.7)
    print(f"n={n:5d}  MLE={k / n:.3f}  MAP={(k + 9) / (n + 18):.3f}")

# Ridge regression = MAP with a Gaussian prior; compare with OLS on few noisy points
x = np.linspace(-1, 1, 12)
y = np.sin(3 * x) + rng.normal(0, 0.3, x.size)
X = np.vander(x, 10, increasing=True)                 # degree-9 polynomial features
w_ols = np.linalg.lstsq(X, y, rcond=None)[0]
lam = 0.1
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
xt = np.linspace(-1, 1, 200)
Xt = np.vander(xt, 10, increasing=True)
truth = np.sin(3 * xt)
print("max |weight|  OLS: %.1f   ridge: %.2f" % (np.abs(w_ols).max(), np.abs(w_ridge).max()))
print("test RMSE     OLS: %.3f   ridge: %.3f" % (np.sqrt(np.mean((Xt @ w_ols - truth) ** 2)), np.sqrt(np.mean((Xt @ w_ridge - truth) ** 2))))

# CTR smoothing with a Beta(2, 98) prior
clicks, imps = 0, 20
print("MLE CTR:", clicks / imps, " MAP:", round((clicks + 1) / (imps + 2 + 98 - 2), 4), " posterior mean:", round((clicks + 2) / (imps + 100), 4))
```

## [mistakes] Common mistakes

- **Treating the prior as optional decoration.** It materially changes results when data are scarce.
- **Choosing an overly strong prior** that the data can't overcome (equivalent to over-regularising).
- **Reporting MAP as if it carried uncertainty.** It's still a single point.
- **Regularising the bias/intercept** with the same prior as the weights, which usually isn't intended.

## [summary] Key takeaways

- MAP maximises likelihood × prior: data loss + regulariser.
- Gaussian prior ⇒ L2/ridge/weight decay; Laplace prior ⇒ L1/lasso; Beta/Dirichlet priors ⇒ smoothing.
- With lots of data, MAP → MLE; with little data, the prior prevents overconfidence.
- Full Bayesian inference goes further by keeping the whole posterior.
