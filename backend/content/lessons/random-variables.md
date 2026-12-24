---
slug: random-variables
summary: A random variable turns uncertain outcomes into numbers so we can compute with them. Discrete variables have probability mass functions, continuous ones have densities, and both have CDFs — the vocabulary for describing data, noise and model outputs.
difficulty: beginner
minutes: 35
prerequisites: [probability-fundamentals]
visualizations: [distributions]
next: probability-distributions
tags: [probability, random variable, pmf, pdf, cdf, joint distribution]
practice:
  - q: "X is the number of heads in 2 fair coin flips. Write its PMF and CDF."
    solution: "P(X=0) = 1/4, P(X=1) = 1/2, P(X=2) = 1/4. CDF: F(x) = 0 for x < 0, 1/4 for 0 ≤ x < 1, 3/4 for 1 ≤ x < 2, 1 for x ≥ 2."
  - q: "X ~ Uniform(0, 10). What is P(2 ≤ X ≤ 5)? What is P(X = 3)?"
    solution: "Density 1/10 on [0, 10]. P(2 ≤ X ≤ 5) = 3/10 = 0.3. P(X = 3) = 0: a single point has zero probability for a continuous variable."
  - q: "Joint PMF: P(X=0,Y=0)=0.3, P(X=0,Y=1)=0.2, P(X=1,Y=0)=0.1, P(X=1,Y=1)=0.4. Find the marginal P(X=1), and P(Y=1 | X=1). Are X and Y independent?"
    solution: "P(X=1) = 0.1 + 0.4 = 0.5. P(Y=1|X=1) = 0.4/0.5 = 0.8. P(Y=1) = 0.6 ≠ 0.8, so they are not independent."
interview:
  - q: "What is the difference between a PMF, a PDF and a CDF?"
    a: "A PMF gives P(X = x) for a discrete variable; values sum to 1. A PDF p(x) describes a continuous variable: probabilities are areas, P(a<X<b) = ∫p, the density itself can exceed 1, and any single point has probability 0. The CDF F(x) = P(X ≤ x) works for both, is non-decreasing from 0 to 1, and for continuous variables its derivative is the PDF."
  - q: "How are random variables used to describe a supervised learning problem?"
    a: "Inputs X and targets Y are random variables with an unknown joint distribution p(x, y). The training set is a sample of i.i.d. draws from it. A probabilistic model estimates the conditional p(y | x); the expected loss (risk) is an expectation over the joint distribution, and we approximate it with the average loss on samples (empirical risk)."
quiz:
  - kind: mcq
    prompt: "The number of emails received in an hour is best modelled as a:"
    options: ["Continuous random variable", "Discrete random variable", "Constant", "Vector"]
    answer: 1
    explanation: "Counts take values 0, 1, 2, …"
  - kind: mcq
    prompt: "For a continuous random variable, P(X = 2.5) is:"
    options: ["The density at 2.5", "0", "1", "Undefined"]
    answer: 1
    explanation: "Single points have zero area."
  - kind: numeric
    prompt: "A PMF has P(X=1)=0.2, P(X=2)=0.5, P(X=3)=c. What is c?"
    answer: 0.3
    tolerance: 0.001
    explanation: "Probabilities must sum to 1."
  - kind: mcq
    prompt: "A CDF F(x) is always:"
    options: ["Decreasing", "Non-decreasing, from 0 to 1", "Between −1 and 1", "Equal to the PDF"]
    answer: 1
    explanation: "It accumulates probability."
---

## [overview] What is a random variable?

A **random variable** is a rule that assigns a **number** to each outcome of a random experiment. Despite the name, it's a function, not a variable.

- Flip two coins and let $X$ = number of heads. Outcomes HH, HT, TH, TT map to 2, 1, 1, 0.
- Let $T$ = time until a server responds, in milliseconds.

Two kinds:

| Type | Values | Described by |
|---|---|---|
| **Discrete** | countable (0, 1, 2, …; class labels) | probability mass function (PMF) $P(X = x)$ |
| **Continuous** | any value in an interval | probability density function (PDF) $p(x)$ |

Both have a **cumulative distribution function** (CDF): $F(x) = P(X \le x)$.

## [why] Why this matters for AI engineers

- **Data are random variables**: features, labels, measurement noise, user behaviour.
- **Model outputs are distributions over random variables**: a classifier's softmax is a PMF over classes; a regression model with Gaussian noise describes a PDF.
- **Losses are expectations of random variables**; training minimises an average over samples.
- **Joint and conditional distributions** describe relationships between features and targets: $p(\mathbf{x}, y)$ and $p(y\mid\mathbf{x})$.

## [intuition] The intuition

A random variable is a measurement taken on a random event. Before the event happens you can't know the value, but you can describe **how likely each value is**: that description is its distribution.

- Discrete: a bar chart; the bar heights are probabilities and add up to 1.
- Continuous: a smooth curve; probabilities are areas under the curve, and the total area is 1.
- The CDF is a running total: how much probability has piled up by the time you reach $x$.

::viz[distributions]

Switch between discrete and continuous distributions in the simulation and compare bar heights with areas.

## [technical] How it works

### PMF (discrete)

$p(x) = P(X = x)$, with $p(x)\ge0$ and $\sum_x p(x) = 1$.

### PDF (continuous)

$p(x)\ge0$, $\int p(x)\,dx = 1$, and $P(a\le X\le b) = \int_a^b p(x)\,dx$. The density can be larger than 1 (a uniform on [0, 0.5] has density 2), and $P(X = x) = 0$ for every single point.

### CDF

$F(x) = P(X\le x)$, non-decreasing, $F(-\infty) = 0$, $F(\infty) = 1$, and $P(a < X\le b) = F(b) - F(a)$. For continuous variables $p(x) = F'(x)$.

The inverse CDF (quantile function) is used for sampling: if $U\sim\text{Uniform}(0,1)$, then $F^{-1}(U)$ has distribution $F$.

### Several random variables

- **Joint distribution** $p(x, y)$: probabilities of pairs.
- **Marginal**: $p(x) = \sum_y p(x, y)$ (or integrate).
- **Conditional**: $p(y\mid x) = p(x, y)/p(x)$.
- **Independent** ⇔ $p(x, y) = p(x)\,p(y)$ for all $x, y$.
- **i.i.d.**: independent and identically distributed, the standard assumption about training examples.

### Functions of random variables

If $X$ is random, so is $g(X)$: a model's loss on a random example is itself a random variable. Its average over the data distribution is the **expected risk**.

## [simple] A simple program to start with

A random variable is a number that depends on chance.

```python
import random
random.seed(3)

def heads_in_three_tosses():
    heads = 0
    for toss in range(3):
        if random.choice(["head", "tail"]) == "head":
            heads = heads + 1
    return heads

for game in range(5):
    print("Game", game + 1, "- heads:", heads_in_three_tosses())
```

```output
Game 1 - heads: 2
Game 2 - heads: 2
Game 3 - heads: 1
Game 4 - heads: 1
Game 5 - heads: 2
```

**What it does:** Before each game we do not know the number of heads. It can be 0, 1, 2 or 3. That number is a random variable.

## [example] Worked example

Joint PMF of $X$ = "user clicked" and $Y$ = "user bought":

| | $Y=0$ | $Y=1$ |
|---|---|---|
| $X=0$ | 0.60 | 0.02 |
| $X=1$ | 0.28 | 0.10 |

1. Marginals: $P(X=1) = 0.28 + 0.10 = 0.38$; $P(Y=1) = 0.02 + 0.10 = 0.12$.
2. Conditional: $P(Y=1\mid X=1) = 0.10/0.38 \approx 0.263$; $P(Y=1\mid X=0) = 0.02/0.62 \approx 0.032$.
3. Independence check: $P(X=1)P(Y=1) = 0.0456 \ne 0.10$, so not independent. Clicking makes buying about 8× more likely, which is useful information for a purchase-prediction model.

## [python_full] Full program (longer)

```python
import numpy as np

# PMF of the number of heads in 2 flips, by enumeration and by simulation
pmf = {0: 0.25, 1: 0.5, 2: 0.25}
rng = np.random.default_rng(0)
sims = rng.integers(0, 2, size=(100_000, 2)).sum(axis=1)
print("exact PMF:", pmf)
print("simulated:", {k: round(np.mean(sims == k), 4) for k in pmf})

# CDF and probabilities for a continuous variable: Uniform(0, 10)
u = rng.uniform(0, 10, 100_000)
print("P(2 <= X <= 5) ~", np.mean((u >= 2) & (u <= 5)).round(4), " exact 0.3")
print("P(X == 3.0) ~", np.mean(u == 3.0))

# Inverse-CDF sampling: Exponential(rate=2) from uniforms
rate = 2.0
samples = -np.log(1 - rng.uniform(size=100_000)) / rate
print("exponential mean ~", samples.mean().round(4), " exact", 1 / rate)

# Joint, marginal and conditional from a table
joint = np.array([[0.60, 0.02], [0.28, 0.10]])     # rows X, columns Y
px, py = joint.sum(axis=1), joint.sum(axis=0)
print("P(X), P(Y):", px, py)
print("P(Y=1 | X=1) =", round(joint[1, 1] / px[1], 4), " P(Y=1 | X=0) =", round(joint[0, 1] / px[0], 4))
print("independent?", np.allclose(joint, np.outer(px, py)))
```

## [mistakes] Common mistakes

- **Treating a PDF value as a probability.** Only areas are probabilities.
- **Assuming i.i.d. data when it isn't** (time series, repeated users): random splits then leak information.
- **Forgetting that marginal independence doesn't imply conditional independence** (or vice versa).
- **Mixing up the PMF and the CDF** when reading library output (`pmf`/`pdf` vs `cdf` methods).

## [summary] Key takeaways

- A random variable maps outcomes to numbers; its distribution says how likely each value is.
- Discrete → PMF (sums to 1); continuous → PDF (integrates to 1, probabilities are areas).
- The CDF $F(x) = P(X\le x)$ works for both.
- Joint, marginal and conditional distributions describe relationships; ML models estimate $p(y\mid\mathbf{x})$.
