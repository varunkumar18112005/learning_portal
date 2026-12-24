---
slug: integration
summary: Integration adds up infinitely many tiny pieces — the area under a curve. In AI it turns probability densities into probabilities, defines expectations, and underlies Monte Carlo estimation, normalising constants and diffusion models.
difficulty: intermediate
minutes: 35
prerequisites: [derivatives]
visualizations: [distributions]
next: probability-fundamentals
tags: [calculus, integration, area, expectation, monte carlo, probability density]
practice:
  - q: "Compute ∫₀² (3x² + 1) dx."
    solution: "Antiderivative x³ + x. Evaluate: (8 + 2) − 0 = 10."
  - q: "A random variable has density p(x) = 2x on [0, 1]. Check it integrates to 1 and compute P(X < 0.5) and E[X]."
    solution: "∫₀¹ 2x dx = [x²]₀¹ = 1 ✓. P(X < 0.5) = [x²]₀^0.5 = 0.25. E[X] = ∫₀¹ x·2x dx = [2x³/3]₀¹ = 2/3."
  - q: "Estimate ∫₀¹ e^(−x²) dx with Monte Carlo: how does the error shrink when you go from 100 to 10,000 samples?"
    solution: "The Monte Carlo estimate is the average of e^(−U²) for uniform U. The standard error scales as 1/√N, so 100× more samples shrinks the error by about 10×. The true value is ≈ 0.7468."
interview:
  - q: "Why is integration important in probabilistic machine learning?"
    a: "Probabilities of continuous events are integrals of densities, expectations are integrals (E[f(X)] = ∫ f(x)p(x)dx), and Bayesian inference needs the evidence ∫ p(data|θ)p(θ)dθ to normalise the posterior. These integrals are usually intractable in high dimensions, which motivates Monte Carlo methods, MCMC, variational inference (which optimises a bound instead of integrating), and conjugate priors where the integral has a closed form."
  - q: "What is Monte Carlo integration and why does it work in high dimensions?"
    a: "Write the integral as an expectation, draw N samples and average: ∫ f(x)p(x)dx ≈ (1/N)Σ f(xᵢ), xᵢ ~ p. By the law of large numbers it converges, and its standard error is σ/√N regardless of dimension, unlike grid-based quadrature whose cost grows exponentially with dimension. Variance-reduction tricks (importance sampling, control variates) improve σ."
quiz:
  - kind: numeric
    prompt: "∫₀³ 2x dx = ?"
    answer: 9
    tolerance: 0
    explanation: "[x²]₀³ = 9."
  - kind: mcq
    prompt: "For a continuous random variable, P(a < X < b) equals:"
    options: ["p(b) − p(a)", "The integral of the density from a to b", "The density at the midpoint", "Always 0"]
    answer: 1
    explanation: "Probability is area under the density curve."
  - kind: mcq
    prompt: "The Monte Carlo error typically decreases as:"
    options: ["1/N", "1/√N", "1/N²", "e^(−N)"]
    answer: 1
    explanation: "Standard error ∝ 1/√N."
  - kind: mcq
    prompt: "The Fundamental Theorem of Calculus says integration and differentiation are:"
    options: ["Unrelated", "Inverse operations", "The same operation", "Only defined for polynomials"]
    answer: 1
    explanation: "d/dx ∫ₐˣ f(t)dt = f(x)."
---

## [overview] What is integration?

**Integration** adds up a quantity that changes continuously. The **definite integral** $\int_a^b f(x)\,dx$ is the (signed) **area under the curve** $f(x)$ between $a$ and $b$.

It's built by slicing the area into thin rectangles of width $\Delta x$ and adding them up, then letting the width shrink to zero:

$$\int_a^b f(x)\,dx = \lim_{n\to\infty}\sum_{i=1}^{n} f(x_i)\,\Delta x$$

An **antiderivative** $F$ of $f$ satisfies $F' = f$. The **Fundamental Theorem of Calculus** connects the two ideas:

$$\int_a^b f(x)\,dx = F(b) - F(a)$$

## [why] Why this matters for AI engineers

- **Probabilities from densities**: for continuous variables, $P(a < X < b) = \int_a^b p(x)\,dx$, and every density integrates to 1.
- **Expectations**: $\mathbb{E}[f(X)] = \int f(x)p(x)\,dx$. Expected loss, the mean, the variance and entropy of continuous distributions are integrals.
- **Bayesian inference**: the evidence $\int p(\text{data}\mid\theta)p(\theta)\,d\theta$ is usually impossible to compute exactly, which is why MCMC and variational inference exist.
- **Monte Carlo**: approximating integrals by averaging samples is everywhere, from dropout uncertainty to reinforcement learning returns.
- **AUC** (area under the ROC curve) is literally an integral; **diffusion models** integrate differential equations to generate images.

## [intuition] The intuition

If a derivative is a speedometer (rate), the integral is the odometer (accumulated total). Drive at 60 km/h for 2 hours and the area under the speed–time graph is 120 km.

For probability: a density curve tells you where values are concentrated, but the height itself isn't a probability. The **area** under a slice of the curve is.

::viz[distributions]

In the distributions simulation, the shaded area under the normal curve between two points is the probability that a sample lands between them.

## [technical] How it works

### Basic antiderivatives

| $f(x)$ | $\int f(x)\,dx$ |
|---|---|
| $x^n$ ($n\ne-1$) | $\frac{x^{n+1}}{n+1} + C$ |
| $1/x$ | $\ln\lvert x\rvert + C$ |
| $e^x$ | $e^x + C$ |
| $e^{ax}$ | $\frac{1}{a}e^{ax} + C$ |

Integrals are linear: $\int(af + bg) = a\int f + b\int g$. Substitution reverses the chain rule; integration by parts reverses the product rule.

### Integrals in probability

- Normalisation: $\int_{-\infty}^{\infty} p(x)\,dx = 1$.
- CDF: $F(x) = P(X\le x) = \int_{-\infty}^{x}p(t)\,dt$.
- Mean: $\mu = \int x\,p(x)\,dx$. Variance: $\int(x - \mu)^2p(x)\,dx$.
- The Gaussian $\frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ has no elementary antiderivative; its CDF is computed numerically (the error function).

### Numerical integration

- **Trapezoid / Simpson's rule**: accurate in 1–3 dimensions, but grids need $k^d$ points in $d$ dimensions.
- **Monte Carlo**: write the integral as an expectation and average samples. The error falls as $1/\sqrt{N}$ **independent of dimension**, which is why ML relies on it.

$$\int_0^1 g(x)\,dx = \mathbb{E}_{U\sim\text{Uniform}(0,1)}[g(U)] \approx \frac1N\sum_{i=1}^{N} g(u_i)$$

## [simple] A simple program to start with

Integration adds up many small pieces.

```python
def speed(time):
    return 2 * time

distance = 0
step = 0.01
time = 0
while time < 3:
    distance = distance + speed(time) * step
    time = time + step

print("Distance:", round(distance, 1))
```

```output
Distance: 9.0
```

**What it does:** In each tiny piece of time we add speed × time. After 3 seconds the total is about 9. Smaller steps give a more exact answer.

## [example] Worked example

Density $p(x) = 2x$ on $[0, 1]$ (values near 1 are more likely).

1. Valid density? $\int_0^1 2x\,dx = [x^2]_0^1 = 1$ ✓.
2. $P(X < 0.5) = [x^2]_0^{0.5} = 0.25$. Half the range, but only a quarter of the probability.
3. Mean: $\mathbb{E}[X] = \int_0^1 x\cdot2x\,dx = \left[\tfrac{2x^3}{3}\right]_0^1 = \tfrac23$.
4. $\mathbb{E}[X^2] = \int_0^1 2x^3\,dx = \tfrac12$, so $\text{Var}(X) = \tfrac12 - \tfrac49 = \tfrac1{18}$.

## [python_full] Full program (longer)

```python
import numpy as np

# Riemann sums converge to the exact integral of 3x^2 + 1 on [0, 2] (= 10)
f = lambda x: 3 * x**2 + 1
for n in (4, 40, 400, 4000):
    x = np.linspace(0, 2, n + 1)
    mid = (x[:-1] + x[1:]) / 2
    print(f"n={n:5d} midpoint sum = {np.sum(f(mid) * (2 / n)):.6f}")

# Probability from a density p(x) = 2x on [0, 1]
x = np.linspace(0, 1, 100_001)
p = 2 * x
print("total probability:", np.trapezoid(p, x).round(6))
print("P(X < 0.5):", np.trapezoid(p[x <= 0.5], x[x <= 0.5]).round(6))
print("E[X]:", np.trapezoid(x * p, x).round(6))

# Monte Carlo integration of e^(-x^2) on [0, 1]; error ~ 1/sqrt(N)
rng = np.random.default_rng(0)
true = 0.746824132812427
for N in (100, 10_000, 1_000_000):
    est = np.exp(-rng.uniform(size=N) ** 2).mean()
    print(f"N={N:9,d}  estimate={est:.5f}  error={abs(est - true):.5f}")

# Expectation by sampling: E[X^2] for X ~ N(0, 1) should be 1
print("E[X^2] ~", (rng.normal(size=1_000_000) ** 2).mean().round(4))
```

## [mistakes] Common mistakes

- **Reading a density value as a probability.** $p(x)$ can exceed 1; only areas are probabilities.
- **Forgetting the constant of integration** for indefinite integrals (it cancels in definite ones).
- **Using grids in high dimensions.** Cost explodes; use Monte Carlo.
- **Underestimating Monte Carlo noise.** Report the standard error, and use more samples or variance reduction when precision matters.

## [summary] Key takeaways

- The definite integral is the area under a curve: a continuous sum.
- Integration reverses differentiation: $\int_a^b f = F(b) - F(a)$.
- In ML, integrals turn densities into probabilities and define expectations.
- Monte Carlo approximates integrals by averaging samples, with error $\propto 1/\sqrt{N}$ in any dimension.
