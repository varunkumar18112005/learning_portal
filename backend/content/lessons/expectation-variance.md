---
slug: expectation-variance
summary: Expectation is the long-run average of a random variable; variance measures how spread out it is. They define risk, loss, the bias–variance trade-off, initialisation scales and why averaging more samples gives more reliable estimates.
difficulty: beginner
minutes: 35
prerequisites: [random-variables]
visualizations: [distributions, polynomial-fit]
next: covariance-correlation
tags: [probability, expectation, variance, standard deviation, linearity, estimators]
practice:
  - q: "A lottery ticket costs $2 and pays $100 with probability 0.01, otherwise $0. What is the expected profit?"
    solution: "E[payout] = 100·0.01 = $1. Expected profit = 1 − 2 = −$1 per ticket."
  - q: "X has E[X] = 3 and Var(X) = 4. Find E[2X + 5], Var(2X + 5) and the standard deviation of 2X + 5."
    solution: "E = 2·3 + 5 = 11. Var = 2²·4 = 16 (the +5 doesn't change spread). SD = 4."
  - q: "You average n independent measurements, each with variance σ². What is the variance of the average? How many measurements halve its standard deviation?"
    solution: "Var(mean) = σ²/n, SD = σ/√n. To halve the SD you need 4× as many measurements."
interview:
  - q: "Why does mini-batch size affect training noise?"
    a: "The mini-batch gradient is an average of per-example gradients, an unbiased estimate of the full gradient. Its variance is roughly σ²/B for batch size B, so the noise in each step's direction falls as 1/√B. Larger batches give smoother but more expensive steps (and often need a larger learning rate); small batches are noisy, which can help escape sharp minima."
  - q: "How does variance appear in weight initialisation schemes?"
    a: "For a layer z = Σ wᵢxᵢ with n inputs, independent zero-mean weights and inputs give Var(z) = n·Var(w)·Var(x). To keep activations from growing or shrinking layer after layer, set Var(w) ≈ 1/n (Xavier/LeCun, for tanh/linear) or 2/n (He, for ReLU, since ReLU zeroes half the signal)."
quiz:
  - kind: numeric
    prompt: "A fair six-sided die: E[X] = ?"
    answer: 3.5
    tolerance: 0.001
    explanation: "(1+2+3+4+5+6)/6."
  - kind: numeric
    prompt: "Var(X) = 9. What is Var(3X − 1)?"
    answer: 81
    tolerance: 0
    explanation: "Var(aX + b) = a²Var(X) = 9·9."
  - kind: mcq
    prompt: "E[X + Y] = E[X] + E[Y] holds:"
    options: ["Only if X and Y are independent", "Always", "Only for normal variables", "Never"]
    answer: 1
    explanation: "Linearity of expectation needs no independence."
  - kind: mcq
    prompt: "Var(X + Y) = Var(X) + Var(Y) holds when X and Y are:"
    options: ["Any variables", "Uncorrelated (e.g. independent)", "Equal", "Positive"]
    answer: 1
    explanation: "In general Var(X+Y) = Var(X) + Var(Y) + 2Cov(X,Y)."
  - kind: numeric
    prompt: "Bernoulli(p = 0.2): what is its variance?"
    answer: 0.16
    tolerance: 0.001
    explanation: "p(1 − p) = 0.2·0.8."
---

## [overview] What are expectation and variance?

The **expectation** (expected value, mean) $\mathbb{E}[X]$ is the probability-weighted average of a random variable, what you'd get on average over many repetitions:

$$\mathbb{E}[X] = \sum_x x\,P(X = x) \quad\text{(discrete)}, \qquad \mathbb{E}[X] = \int x\,p(x)\,dx \quad\text{(continuous)}$$

The **variance** measures spread: the expected squared distance from the mean:

$$\text{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

The **standard deviation** $\sigma = \sqrt{\text{Var}(X)}$ is in the same units as $X$.

## [why] Why this matters for AI engineers

- **Training minimises an expectation**: the expected loss (risk) $\mathbb{E}_{(\mathbf{x},y)}[\ell(f(\mathbf{x}), y)]$, estimated by the average loss on data.
- **Stochastic gradients** are unbiased estimates (correct expectation) with variance that falls as batch size grows.
- **Bias–variance trade-off**: expected test error splits into bias², variance and noise.
- **Initialisation and normalisation** are about controlling the variance of activations.
- **Reinforcement learning** maximises expected return; **A/B tests** compare expected conversion rates.

## [intuition] The intuition

Expectation is the **balance point**: if you placed weights proportional to probability along a ruler, the ruler would balance at the mean.

Variance is **how wobbly** things are around that balance point. Two investments can have the same expected return but very different variance (risk). Two models can have the same average error but one is far less consistent.

Averaging reduces wobble: one measurement is noisy; the average of 100 is 10× less noisy (in standard deviation).

::viz[polynomial-fit]

In the polynomial-fit simulation, increasing the degree lowers training error but makes the fitted curve swing wildly between datasets: that swing is variance, and a curve too simple to follow the truth has high bias.

## [technical] How it works

### Rules for expectation

- **Linearity** (always holds): $\mathbb{E}[aX + bY + c] = a\mathbb{E}[X] + b\mathbb{E}[Y] + c$.
- Function of a variable: $\mathbb{E}[g(X)] = \sum_x g(x)P(X = x)$. In general $\mathbb{E}[g(X)] \ne g(\mathbb{E}[X])$.
- Independent variables: $\mathbb{E}[XY] = \mathbb{E}[X]\,\mathbb{E}[Y]$.

### Rules for variance

- $\text{Var}(aX + b) = a^2\,\text{Var}(X)$. Shifting doesn't change spread; scaling by $a$ scales variance by $a^2$.
- $\text{Var}(X + Y) = \text{Var}(X) + \text{Var}(Y) + 2\,\text{Cov}(X, Y)$; the covariance term vanishes for independent variables.
- **Variance of an average** of $n$ i.i.d. variables: $\text{Var}(\bar{X}) = \sigma^2/n$.

### Estimating from data

- Sample mean $\bar{x} = \frac1n\sum x_i$ is an **unbiased** estimate of $\mathbb{E}[X]$.
- Sample variance $s^2 = \frac{1}{n-1}\sum(x_i - \bar{x})^2$ divides by $n - 1$ (Bessel's correction) to be unbiased. NumPy's `var` uses $n$ by default; pass `ddof=1` for $n - 1$.

### Bias–variance decomposition

For a model trained on random datasets, the expected squared error at a point is

$$\mathbb{E}[(y - \hat{f}(x))^2] = \underbrace{(\mathbb{E}[\hat f(x)] - f(x))^2}_{\text{bias}^2} + \underbrace{\text{Var}(\hat f(x))}_{\text{variance}} + \underbrace{\sigma^2}_{\text{noise}}$$

Simple models have high bias; flexible models have high variance.

## [simple] A simple program to start with

Expectation is the average you expect. Variance tells you how spread out the values are.

```python
marks_a = [50, 50, 50]
marks_b = [20, 50, 80]

def average(numbers):
    return sum(numbers) / len(numbers)

def variance(numbers):
    middle = average(numbers)
    return average([(n - middle) ** 2 for n in numbers])

print("A: average", average(marks_a), "variance", variance(marks_a))
print("B: average", average(marks_b), "variance", variance(marks_b))
```

```output
A: average 50.0 variance 0.0
B: average 50.0 variance 600.0
```

**What it does:** Both groups have an average of 50. Group A has no spread, so its variance is 0. Group B is very spread out, so its variance is large.

## [example] Worked example: is a bet worth it?

A recommendation slot shows product A (profit \$5, purchase probability 0.10) or product B (profit \$20, purchase probability 0.03).

1. $\mathbb{E}[\text{profit}_A] = 5\times0.10 = \$0.50$ per view.
2. $\mathbb{E}[\text{profit}_B] = 20\times0.03 = \$0.60$ per view. B wins on average.
3. Variances (profit is $v$ with probability $p$, else 0): $\text{Var} = v^2p(1 - p)$.
   - A: $25\times0.09 = 2.25$, SD \$1.50.
   - B: $400\times0.0291 = 11.64$, SD \$3.41.
4. B earns more on average but is much more volatile. Over 10,000 views, the standard deviation of total profit is $\sqrt{10000}\times3.41 \approx \$341$ against an expected \$6,000, which is acceptable.

## [python_full] Full program (longer)

```python
import numpy as np

# Expectation and variance of a fair die, exactly and by simulation
vals = np.arange(1, 7)
probs = np.full(6, 1 / 6)
mean = (vals * probs).sum()
var = ((vals - mean) ** 2 * probs).sum()
rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, 100_000)
print(f"exact mean {mean:.3f} var {var:.3f} | simulated mean {rolls.mean():.3f} var {rolls.var():.3f}")

# Linearity and scaling rules
x = rng.normal(3, 2, 200_000)
print("E[2X+5] ~", (2 * x + 5).mean().round(3), " Var(2X+5) ~", (2 * x + 5).var().round(3))

# Variance of an average shrinks as sigma^2 / n
for n in (1, 4, 16, 64):
    means = rng.normal(0, 1, size=(20_000, n)).mean(axis=1)
    print(f"n={n:3d}  std of mean = {means.std():.4f}  theory = {1/np.sqrt(n):.4f}")

# Expected profit vs risk of two products
for name, v, p in [("A", 5, 0.10), ("B", 20, 0.03)]:
    print(name, "E =", v * p, " SD =", round(np.sqrt(v**2 * p * (1 - p)), 3))

# Bessel's correction: ddof=1 gives an unbiased variance estimate on small samples
small = rng.normal(0, 1, size=(100_000, 5))
print("avg var ddof=0:", small.var(axis=1).mean().round(3), " ddof=1:", small.var(axis=1, ddof=1).mean().round(3), " true 1.0")

# Weight initialisation: variance of a pre-activation with n inputs
n = 512
xin = rng.normal(0, 1, (1000, n))
for name, std in [("N(0,1)", 1.0), ("Xavier 1/n", np.sqrt(1 / n))]:
    W = rng.normal(0, std, (n, n))
    print(f"{name:12s} Var(z) = {(xin @ W).var():.2f}")
```

## [mistakes] Common mistakes

- **Assuming $\mathbb{E}[g(X)] = g(\mathbb{E}[X])$.** False for non-linear g (e.g. $\mathbb{E}[X^2] \ne (\mathbb{E}[X])^2$).
- **Adding variances of correlated variables** without the covariance term.
- **Forgetting that variance scales with $a^2$**, not $a$.
- **Using the biased variance estimator on tiny samples**, or forgetting which one a library uses.

## [summary] Key takeaways

- Expectation = probability-weighted average; it's linear, always.
- Variance = expected squared deviation; $\text{Var}(aX + b) = a^2\text{Var}(X)$.
- Averages of $n$ independent samples have variance $\sigma^2/n$.
- Training minimises expected loss; mini-batch noise, initialisation and the bias–variance trade-off are all about variance.
