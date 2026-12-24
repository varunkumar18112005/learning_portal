---
slug: probability-distributions
summary: A handful of named distributions — Bernoulli, binomial, categorical, Poisson, uniform, normal and exponential — model almost every kind of uncertainty you will meet. Know their shapes, parameters, means and where each appears in ML.
difficulty: beginner
minutes: 45
prerequisites: [random-variables]
visualizations: [distributions]
next: normal-distribution
tags: [probability, bernoulli, binomial, poisson, uniform, normal, exponential, categorical]
practice:
  - q: "A model is 90% accurate on each example independently. Out of 10 examples, what is the probability it gets exactly 9 right? At least 9?"
    solution: "Binomial(n=10, p=0.9). P(9) = C(10,9)·0.9⁹·0.1 = 10·0.3874·0.1 ≈ 0.387. P(10) = 0.9¹⁰ ≈ 0.349. P(≥9) ≈ 0.736."
  - q: "A support inbox receives on average 4 tickets per hour. What is the probability of receiving no tickets in an hour? Exactly 4?"
    solution: "Poisson(λ=4). P(0) = e⁻⁴ ≈ 0.0183. P(4) = e⁻⁴·4⁴/4! = 0.0183·256/24 ≈ 0.195."
  - q: "Which distribution would you use for: (a) whether a user clicks, (b) the class predicted among 10 classes, (c) the number of typos per page, (d) measurement noise in a sensor?"
    solution: "(a) Bernoulli. (b) Categorical (the softmax output). (c) Poisson. (d) Normal (Gaussian)."
interview:
  - q: "Which distributions underlie the common loss functions?"
    a: "Mean squared error is the negative log-likelihood of a Gaussian with fixed variance; binary cross-entropy is the NLL of a Bernoulli (sigmoid output); categorical cross-entropy is the NLL of a categorical distribution (softmax output); Poisson regression's loss is the Poisson NLL for count targets; mean absolute error corresponds to a Laplace distribution. Choosing a loss is choosing a noise model."
  - q: "When is a Poisson distribution appropriate, and what's a sign it's wrong?"
    a: "For counts of independent events in a fixed interval with a constant average rate (requests per second, defects per item). It has mean = variance = λ. If the observed variance is much larger than the mean (overdispersion), common with bursty traffic, a negative binomial model fits better."
quiz:
  - kind: mcq
    prompt: "The number of successes in n independent yes/no trials with the same p follows a:"
    options: ["Poisson", "Binomial", "Normal", "Uniform"]
    answer: 1
    explanation: "Binomial(n, p)."
  - kind: numeric
    prompt: "Mean of a Binomial(n = 20, p = 0.25)?"
    answer: 5
    tolerance: 0
    explanation: "np = 5."
  - kind: numeric
    prompt: "Variance of a Poisson distribution with λ = 7?"
    answer: 7
    tolerance: 0
    explanation: "For Poisson, mean = variance = λ."
  - kind: mcq
    prompt: "A softmax layer outputs the parameters of a:"
    options: ["Normal distribution", "Categorical distribution", "Poisson distribution", "Uniform distribution"]
    answer: 1
    explanation: "One probability per class, summing to 1."
  - kind: numeric
    prompt: "Mean of Uniform(2, 8)?"
    answer: 5
    tolerance: 0
    explanation: "(a + b)/2."
---

## [overview] What are probability distributions?

A **probability distribution** describes all the values a random variable can take and how likely each is. A few **named families** cover most real situations; each is controlled by one or two **parameters**.

| Distribution | Type | Models | Parameters | Mean | Variance |
|---|---|---|---|---|---|
| Bernoulli | discrete | one yes/no trial | $p$ | $p$ | $p(1-p)$ |
| Binomial | discrete | # successes in $n$ trials | $n, p$ | $np$ | $np(1-p)$ |
| Categorical | discrete | one of $K$ classes | $p_1..p_K$ | — | — |
| Poisson | discrete | # events in an interval | $\lambda$ | $\lambda$ | $\lambda$ |
| Uniform | continuous | equally likely in $[a, b]$ | $a, b$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ |
| Normal | continuous | sums of many small effects | $\mu, \sigma$ | $\mu$ | $\sigma^2$ |
| Exponential | continuous | waiting time between events | $\lambda$ | $1/\lambda$ | $1/\lambda^2$ |

## [why] Why this matters for AI engineers

- **Losses are distributions in disguise**: MSE ↔ Normal, binary cross-entropy ↔ Bernoulli, categorical cross-entropy ↔ Categorical, Poisson loss ↔ count data.
- **Model outputs**: sigmoid gives a Bernoulli parameter, softmax gives Categorical probabilities, LLMs sample tokens from a Categorical.
- **Initialisation and noise**: weights are initialised from Normal or Uniform distributions; dropout is Bernoulli; diffusion models add Gaussian noise.
- **Monitoring**: request counts (Poisson), latencies (often skewed, exponential-like), A/B conversions (Binomial).

## [intuition] The intuition

Each distribution tells a story about how the data were generated:

- **Bernoulli**: a single coin flip with bias $p$ (click or no click).
- **Binomial**: flip that coin $n$ times and count heads (correct answers out of 10).
- **Categorical**: roll a loaded die with $K$ faces (which word comes next).
- **Poisson**: rare events arriving randomly at a steady average rate (emails per hour).
- **Uniform**: no value in a range is preferred (a random seed, a random crop position).
- **Normal**: many small independent influences add up (measurement error, heights).
- **Exponential**: how long until the next random event (time between requests).

::viz[distributions]

Change the parameters in the simulation to see how each shape responds: increase $n$ in the binomial and watch it start to look normal.

## [technical] How it works

### Formulas

- **Bernoulli**: $P(X=1) = p$, $P(X=0) = 1-p$, compactly $p^x(1-p)^{1-x}$.
- **Binomial**: $P(X=k) = \binom{n}{k}p^k(1-p)^{n-k}$.
- **Categorical**: $P(X=k) = p_k$, with $\sum_k p_k = 1$.
- **Poisson**: $P(X=k) = \frac{e^{-\lambda}\lambda^k}{k!}$.
- **Uniform**: $p(x) = \frac{1}{b-a}$ on $[a, b]$.
- **Normal**: $p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$.
- **Exponential**: $p(x) = \lambda e^{-\lambda x}$ for $x\ge0$.

### Relationships

- Binomial = sum of $n$ independent Bernoullis.
- Binomial with large $n$ and small $p$ ≈ Poisson($\lambda = np$).
- Binomial and Poisson with large means ≈ Normal (central limit theorem).
- Poisson counts per interval ↔ Exponential gaps between events.

### Choosing a distribution

Ask: is the variable discrete or continuous? Bounded? A count? Symmetric or skewed? Then **check against data**: compare histograms, means and variances (e.g. Poisson requires mean ≈ variance).

### Heavy tails

Real data (incomes, latencies, word frequencies) often have **heavier tails** than the normal: extreme values occur far more often. Log-normal, power-law (Zipf) and Student-t distributions model these. Assuming normality where tails are heavy underestimates the risk of extremes.

## [simple] A simple program to start with

A distribution shows how often each result happens.

```python
import random
random.seed(1)

counts = {}
for i in range(1000):
    total = random.randint(1, 6) + random.randint(1, 6)
    counts[total] = counts.get(total, 0) + 1

for total in range(2, 13):
    print(total, "#" * (counts[total] // 10))
```

```output
2 ##
3 #####
4 #######
5 ###########
6 ##############
7 ################
8 #############
9 ###########
10 #######
11 #######
12 ##
```

**What it does:** We roll two dice 1000 times and count each total. A total of 7 is the most common, because there are many ways to make it. The picture is the distribution.

## [example] Worked example: is the model reliable?

A classifier has 90% accuracy per example, independently. On a batch of 10:

1. Number correct $X\sim\text{Binomial}(10, 0.9)$; mean 9, standard deviation $\sqrt{10\cdot0.9\cdot0.1}\approx0.95$.
2. $P(X = 10) = 0.9^{10} \approx 0.349$.
3. $P(X = 9) = 10\cdot0.9^9\cdot0.1\approx0.387$.
4. $P(X\le7) \approx 0.070$: about 7% of batches will look "bad" (≤ 70%) purely by chance. Don't panic about a single small batch.

## [python_full] Full program (longer)

```python
import numpy as np
from math import comb, exp, factorial

# Binomial: probability a 90%-accurate model gets k of 10 right
n, p = 10, 0.9
pmf = [comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)]
print("P(X=10)=%.3f  P(X=9)=%.3f  P(X<=7)=%.3f" % (pmf[10], pmf[9], sum(pmf[:8])))

# Poisson: tickets per hour with rate 4
lam = 4
poisson = lambda k: exp(-lam) * lam**k / factorial(k)
print("P(0 tickets)=%.4f  P(4 tickets)=%.4f" % (poisson(0), poisson(4)))

# Sampling each distribution and checking mean/variance
rng = np.random.default_rng(0)
N = 200_000
samples = {
    "Bernoulli(0.3)": (rng.random(N) < 0.3).astype(float),
    "Binomial(20,0.25)": rng.binomial(20, 0.25, N),
    "Poisson(7)": rng.poisson(7, N),
    "Uniform(2,8)": rng.uniform(2, 8, N),
    "Normal(5,2)": rng.normal(5, 2, N),
    "Exponential(rate 2)": rng.exponential(1 / 2, N),
}
for name, s in samples.items():
    print(f"{name:20s} mean={s.mean():7.3f}  var={s.var():7.3f}")

# Categorical: sample next tokens from softmax probabilities
logits = np.array([2.0, 1.0, 0.1])
probs = np.exp(logits) / np.exp(logits).sum()
draws = rng.choice(["the", "a", "cat"], size=10_000, p=probs)
print("softmax:", probs.round(3), " sampled freq:", {w: round(np.mean(draws == w), 3) for w in ["the", "a", "cat"]})
```

## [mistakes] Common mistakes

- **Assuming everything is normal.** Counts, durations and money are usually skewed or bounded.
- **Using a Poisson model on overdispersed counts** (variance ≫ mean).
- **Forgetting the independence assumption** behind the binomial (correlated errors make extreme outcomes more likely).
- **Confusing the parameterisation**: NumPy's exponential takes the scale $1/\lambda$, not the rate $\lambda$.

## [summary] Key takeaways

- Learn the core families: Bernoulli, Binomial, Categorical, Poisson, Uniform, Normal, Exponential.
- Each tells a generating story and has known mean and variance.
- Choosing a loss function is choosing a noise distribution.
- Check assumptions (independence, mean–variance relation, tails) against real data.
