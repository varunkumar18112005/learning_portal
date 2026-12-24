---
slug: normal-distribution
summary: The normal (Gaussian) distribution is the bell curve defined by a mean and a standard deviation. Thanks to the central limit theorem it appears everywhere — in noise models, weight initialisation, standardisation, confidence intervals and diffusion models.
difficulty: beginner
minutes: 40
prerequisites: [probability-distributions]
visualizations: [distributions, confidence-intervals]
next: expectation-variance
tags: [probability, normal, gaussian, z-score, central limit theorem, standardisation]
practice:
  - q: "Exam scores are N(μ = 70, σ = 10). What fraction of students score above 90? Between 60 and 80?"
    solution: "90 is z = 2 → P(Z > 2) ≈ 0.0228. 60–80 is z from −1 to 1 → ≈ 0.6827."
  - q: "A latency monitor learned normal latency ~ N(200 ms, 15 ms). Is a 260 ms request anomalous under a 3-sigma rule?"
    solution: "z = (260 − 200)/15 = 4 > 3, so yes: under a normal model such a value occurs with probability ≈ 3 × 10⁻⁵ (one-sided)."
  - q: "If X ~ N(2, 3²) and Y ~ N(−1, 4²) are independent, what is the distribution of X + Y?"
    solution: "Means add: 2 + (−1) = 1. Variances add: 9 + 16 = 25. So X + Y ~ N(1, 5²)."
interview:
  - q: "Why is the normal distribution so common?"
    a: "The central limit theorem: sums and averages of many independent random variables with finite variance tend toward a normal distribution, regardless of the original distribution. Many quantities (measurement noise, averaged metrics, gradient noise in mini-batches) are such sums. It is also the maximum-entropy distribution for a given mean and variance, and it's mathematically convenient: closed under linear transformations and sums."
  - q: "How does the normal distribution connect to mean squared error?"
    a: "If y = f(x) + ε with ε ~ N(0, σ²), the likelihood of the data is Π exp(−(yᵢ − f(xᵢ))²/2σ²). Maximising the log-likelihood is the same as minimising Σ(yᵢ − f(xᵢ))². So least squares is maximum-likelihood estimation under Gaussian noise, which also explains MSE's sensitivity to outliers (Gaussian tails are thin)."
quiz:
  - kind: numeric
    prompt: "About what percentage of a normal distribution lies within ±2σ of the mean? (round to a whole number)"
    answer: 95
    tolerance: 1
    explanation: "68–95–99.7 rule."
  - kind: numeric
    prompt: "X ~ N(50, 5²). What is the z-score of x = 62.5?"
    answer: 2.5
    tolerance: 0.001
    explanation: "(62.5 − 50)/5."
  - kind: mcq
    prompt: "The central limit theorem says the distribution of the sample mean approaches normal as:"
    options: ["The population becomes normal", "The sample size grows", "The variance shrinks to zero", "Only for coin flips"]
    answer: 1
    explanation: "For any population with finite variance."
  - kind: mcq
    prompt: "Standardising a feature (z = (x − μ)/σ) gives a feature with:"
    options: ["Mean 0, standard deviation 1", "Range [0, 1]", "A normal distribution", "No outliers"]
    answer: 0
    explanation: "It rescales but doesn't change the shape: skewed data stays skewed."
---

## [overview] What is the normal distribution?

The **normal** (or **Gaussian**) distribution is the symmetric bell-shaped curve:

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right), \qquad X\sim\mathcal{N}(\mu, \sigma^2)$$

- $\mu$ (mean) sets the centre.
- $\sigma$ (standard deviation) sets the width.

The **standard normal** $Z\sim\mathcal{N}(0, 1)$ has $\mu = 0$, $\sigma = 1$. Any normal variable can be converted with the **z-score** $z = \frac{x - \mu}{\sigma}$.

The **68–95–99.7 rule**: about 68% of values lie within 1σ of the mean, 95% within 2σ, and 99.7% within 3σ.

## [why] Why this matters for AI engineers

- **Noise model**: linear regression with MSE assumes Gaussian noise.
- **Standardisation** (z-scores) is the default feature preprocessing step.
- **Weight initialisation** (Xavier/He) draws from normal distributions with carefully chosen variance.
- **Batch/layer normalisation** pushes activations toward mean 0, variance 1.
- **Anomaly detection**: values beyond 3σ are flagged.
- **Diffusion models and VAEs** add and model Gaussian noise; Gaussian processes and Kalman filters are built on it.
- **Confidence intervals** for metrics rely on the normal approximation.

## [intuition] The intuition

Many tiny independent nudges, some up and some down, tend to cancel out, so most results land near the middle and extreme results are rare. That pile-up of results is the bell curve. A Galton board, where balls bounce left or right off many pegs, produces exactly this shape.

That's the **central limit theorem** (CLT): add up enough independent random effects and the total is approximately normal, whatever each effect's own distribution looks like.

::viz[distributions]

Set the normal distribution's μ and σ in the simulation and read off the probability of an interval as the shaded area.

## [technical] How it works

### Key properties

- Symmetric about $\mu$; mean = median = mode.
- **Linear transformations stay normal**: if $X\sim\mathcal{N}(\mu, \sigma^2)$ then $aX + b\sim\mathcal{N}(a\mu + b, a^2\sigma^2)$.
- **Sums of independent normals are normal**: means add and variances add.
- The tails decay like $e^{-x^2/2}$, very fast, so extreme values are rarer than in many real datasets.

### Central limit theorem

For i.i.d. $X_1, \dots, X_n$ with mean $\mu$ and variance $\sigma^2$, the sample mean satisfies

$$\bar{X}_n \approx \mathcal{N}\!\left(\mu, \frac{\sigma^2}{n}\right) \quad\text{for large } n.$$

The **standard error** $\sigma/\sqrt{n}$ shrinks with more data, which is the basis of confidence intervals.

::viz[confidence-intervals]

### Multivariate normal

For vectors: $\mathbf{x}\sim\mathcal{N}(\boldsymbol\mu, \boldsymbol\Sigma)$, with density

$$p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^d\det\boldsymbol\Sigma}}\exp\!\left(-\tfrac12(\mathbf{x} - \boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol\mu)\right)$$

The covariance matrix $\boldsymbol\Sigma$ describes the ellipse-shaped spread and correlations. Gaussian mixture models, LDA and Gaussian processes use it.

### Log-likelihood and MSE

$$-\log p(y\mid\hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \log(\sigma\sqrt{2\pi})$$

Minimising the negative log-likelihood with fixed $\sigma$ is minimising squared error.

## [simple] A simple program to start with

In a normal distribution, most values are close to the average.

```python
import random
random.seed(1)

heights = [random.gauss(165, 10) for i in range(10000)]

near = [h for h in heights if 155 <= h <= 175]
wide = [h for h in heights if 145 <= h <= 185]

print("Within 10 cm of the average:", round(len(near) / 100), "%")
print("Within 20 cm of the average:", round(len(wide) / 100), "%")
```

```output
Within 10 cm of the average: 68 %
Within 20 cm of the average: 96 %
```

**What it does:** `random.gauss(165, 10)` makes heights with an average of 165 and a spread (standard deviation) of 10. About 68% are within one spread and about 95% are within two.

## [example] Worked example

API latency is roughly $\mathcal{N}(200\text{ ms}, 15^2)$.

1. $P(\text{latency} < 230) $: $z = (230 - 200)/15 = 2$ → about 97.7%.
2. $P(170 < \text{latency} < 230)$: z from −2 to 2 → about 95.4%.
3. 3σ alert threshold: $200 + 3\times15 = 245$ ms. Under the model, about 0.13% of normal requests exceed it, roughly 13 false alarms per 10,000 requests.
4. Reality check: real latencies are usually right-skewed with heavy tails, so far more than 0.13% will exceed 245 ms. Use percentiles (p95, p99) from data rather than trusting the normal tail.

## [python_full] Full program (longer)

```python
import numpy as np
from math import erf, sqrt

def normal_cdf(x, mu=0.0, sigma=1.0):
    return 0.5 * (1 + erf((x - mu) / (sigma * sqrt(2))))

print("P(score > 90) =", round(1 - normal_cdf(90, 70, 10), 4))
print("P(60 < score < 80) =", round(normal_cdf(80, 70, 10) - normal_cdf(60, 70, 10), 4))
for k in (1, 2, 3):
    print(f"within {k} sigma: {normal_cdf(k) - normal_cdf(-k):.4f}")

# Central limit theorem: averages of skewed (exponential) samples become normal
rng = np.random.default_rng(0)
for n in (1, 5, 50):
    means = rng.exponential(1.0, size=(50_000, n)).mean(axis=1)
    skew = np.mean(((means - means.mean()) / means.std()) ** 3)
    print(f"n={n:3d}  mean={means.mean():.3f}  std={means.std():.3f} (theory {1/np.sqrt(n):.3f})  skewness={skew:.3f}")

# Sums of independent normals: means and variances add
x = rng.normal(2, 3, 200_000)
y = rng.normal(-1, 4, 200_000)
print("X+Y mean %.3f std %.3f (theory 1, 5)" % ((x + y).mean(), (x + y).std()))

# Standardisation and 3-sigma anomaly detection
latency = np.r_[rng.normal(200, 15, 1000), [260, 300]]
z = (latency - latency.mean()) / latency.std()
print("anomalies:", latency[np.abs(z) > 3].round(1))
```

## [mistakes] Common mistakes

- **Assuming data are normal without checking.** Plot a histogram or Q–Q plot; skewed data often need a log transform.
- **Thinking standardisation makes data normal.** It only shifts and rescales.
- **Using the 3σ rule on heavy-tailed data**, which produces far more "anomalies" than predicted.
- **Confusing σ and σ²** in library calls: NumPy's `normal(loc, scale)` takes the standard deviation.

## [summary] Key takeaways

- $\mathcal{N}(\mu, \sigma^2)$ is the bell curve; z-scores convert to the standard normal.
- 68–95–99.7% lie within 1, 2, 3 σ.
- The CLT makes averages approximately normal, with standard error $\sigma/\sqrt{n}$.
- Gaussian noise ⇔ MSE loss; normals also drive initialisation, normalisation, diffusion models and confidence intervals.
