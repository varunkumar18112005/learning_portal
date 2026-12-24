---
slug: sampling
summary: Sampling is how we learn about a large population from a small subset. Random, stratified and bootstrap sampling — and the biases that break them — decide whether your training data, test set and evaluation numbers can be trusted.
difficulty: beginner
minutes: 35
prerequisites: [expectation-variance, normal-distribution]
visualizations: [confidence-intervals]
next: hypothesis-testing
tags: [statistics, sampling, stratified, bootstrap, bias, train test split]
practice:
  - q: "A fraud dataset has 1% fraud. You take a random 1,000-row test set. How many fraud cases do you expect, and why is stratified sampling better here?"
    solution: "About 10, but random variation could give 4 or 17. Stratified sampling keeps exactly 1% fraud in every split, so metrics like recall aren't distorted by chance."
  - q: "A survey of a product's users is sent only to people who logged in this week. What bias does this introduce?"
    solution: "Selection bias: it over-represents engaged users and misses churned or occasional users, who probably have different opinions."
  - q: "Describe how to bootstrap a 95% confidence interval for a model's accuracy on a 500-example test set."
    solution: "Repeat B = 1000+ times: draw 500 examples with replacement from the test set and compute accuracy. Take the 2.5th and 97.5th percentiles of the B accuracies as the interval."
interview:
  - q: "How should you split data for a time-series forecasting model?"
    a: "By time, not randomly: train on the past and validate/test on later periods (or use rolling-origin / walk-forward validation). Random splits leak future information into training, because neighbouring time points are correlated, and give over-optimistic estimates. Also compute features only from data available at prediction time."
  - q: "What is the bootstrap and why is it useful in ML?"
    a: "Resampling the dataset with replacement to create many pseudo-datasets of the same size, then recomputing a statistic on each to estimate its sampling distribution. It gives confidence intervals for metrics without distributional assumptions, compares models via paired bootstrap, and is the 'B' in bagging (random forests train each tree on a bootstrap sample)."
quiz:
  - kind: mcq
    prompt: "Stratified sampling ensures that:"
    options: ["Every sample is identical", "Subgroups (e.g. classes) keep their population proportions", "Only the majority class is sampled", "Samples are drawn with replacement"]
    answer: 1
    explanation: "It samples within each stratum proportionally."
  - kind: mcq
    prompt: "A bootstrap sample is drawn:"
    options: ["Without replacement, half size", "With replacement, same size as the data", "From a normal distribution", "Only from the test set"]
    answer: 1
    explanation: "Some rows appear several times, others not at all (~36.8% left out)."
  - kind: numeric
    prompt: "A sample of n = 400 has standard deviation 20. What is the standard error of the mean?"
    answer: 1
    tolerance: 0
    explanation: "20/√400 = 1."
  - kind: mcq
    prompt: "Training a model only on users who opted into tracking is an example of:"
    options: ["Stratification", "Selection bias", "The bootstrap", "Random sampling"]
    answer: 1
    explanation: "The sample isn't representative of all users."
---

## [overview] What is sampling?

A **population** is everything you care about (all users, all emails ever sent). A **sample** is the subset you actually observe. **Sampling** is the process of choosing that subset, and **statistics** computed on it (a mean, an accuracy) are used to estimate the population's true values (**parameters**).

Main methods:

| Method | How | When |
|---|---|---|
| Simple random | every item equally likely | default |
| Stratified | sample separately within groups, proportionally | imbalanced classes, key subgroups |
| Cluster | randomly pick whole groups | when items come in natural groups |
| Systematic | every k-th item | streams, logs |
| Bootstrap | resample your data **with replacement** | estimating uncertainty |

## [why] Why this matters for AI engineers

- **Your training data is a sample.** If it isn't representative of production traffic, the model won't be either.
- **Train/validation/test splits** are samples; their design decides whether evaluation numbers are honest.
- **Class imbalance** needs stratified splits and sometimes over/under-sampling.
- **Uncertainty**: a metric from 200 test examples is noisy. Bootstrapping or standard errors quantify how noisy.
- **Mini-batches** in SGD are random samples of the data; **random forests** train on bootstrap samples.
- **LLM generation** samples tokens from a distribution (temperature, top-k, top-p).

## [intuition] The intuition

To check if a pot of soup is salty, you don't drink the whole pot; you stir it and taste a spoonful. **Stirring** is random sampling: it makes the spoonful representative. Skimming from the top without stirring is **biased** sampling, and tasting more spoonfuls from the top won't fix it.

Bigger samples reduce **random error** (the noise shrinks like $1/\sqrt{n}$), but they **don't** fix **bias**. A huge biased dataset gives a precise wrong answer.

::viz[confidence-intervals]

Draw repeated samples in the simulation: each sample mean lands somewhere different, and larger samples land closer to the truth.

## [technical] How it works

### Sampling distribution and standard error

A statistic computed from a random sample is itself random. The sample mean of $n$ i.i.d. values has standard deviation (its **standard error**)

$$\text{SE}(\bar x) = \frac{\sigma}{\sqrt n}$$

and, by the CLT, is approximately normal. To halve the error you need 4× the data.

### Common biases

- **Selection bias**: the sampling mechanism favours some units (only active users, only labelled examples that were easy to label).
- **Survivorship bias**: only the "survivors" are observed (loan outcomes only for approved applicants).
- **Non-response bias**: who answers differs from who doesn't.
- **Temporal bias / drift**: training data from last year, production data from today.
- **Leakage through duplicates**: the same user or near-duplicate text in both train and test.

### Splitting data properly

- **Random split** for i.i.d. data; **stratified** by label for classification.
- **Group split** (e.g. by user or patient) when examples from the same entity are correlated.
- **Time-based split** for forecasting and anything time-dependent.
- Keep the **test set untouched** until the end.

### The bootstrap

Draw $n$ rows **with replacement** from your $n$ rows, compute the statistic, and repeat $B$ times. The spread of the $B$ results estimates the statistic's sampling variability. Each bootstrap sample contains about 63.2% of the distinct original rows ($1 - 1/e$); the remaining 36.8% are "out-of-bag".

### Resampling for imbalance

Oversample the minority class (or synthesise examples, e.g. SMOTE), undersample the majority, or use class weights. Apply these **only to the training set**, never to the test set.

## [simple] A simple program to start with

A sample is a small group that we use to learn about a big group.

```python
import random
random.seed(1)

everyone = [random.randint(150, 180) for i in range(10000)]
sample = random.sample(everyone, 100)

print("Average of everyone:", round(sum(everyone) / len(everyone), 1))
print("Average of 100 people:", round(sum(sample) / len(sample), 1))
```

```output
Average of everyone: 165.0
Average of 100 people: 164.8
```

**What it does:** We measured only 100 people and got nearly the same answer. This works because the people were chosen at random.

## [example] Worked example: how noisy is my accuracy?

A model gets 170/200 test examples right: accuracy 0.85.

1. Each example is a Bernoulli trial with $p\approx0.85$. Standard error $= \sqrt{0.85\times0.15/200}\approx0.025$.
2. A rough 95% interval: $0.85\pm1.96\times0.025 = [0.80, 0.90]$.
3. A second model scoring 0.87 is **not** clearly better: the difference is within the noise. You'd need a paired comparison on the same examples, or more test data.
4. With 2,000 test examples the standard error drops to about 0.008.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Random vs stratified split on an imbalanced label (1% positives)
y = (rng.random(100_000) < 0.01).astype(int)
random_rates = [y[rng.choice(len(y), 1000, replace=False)].mean() for _ in range(1000)]
print("random 1000-row test sets: positives per set from", int(min(random_rates) * 1000), "to", int(max(random_rates) * 1000))

def stratified_sample(y, n, rng):
    idx = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        k = round(n * len(cls_idx) / len(y))
        idx.extend(rng.choice(cls_idx, k, replace=False))
    return np.array(idx)

s = stratified_sample(y, 1000, rng)
print("stratified test set positives:", y[s].sum())

# Standard error shrinks like 1/sqrt(n); bias does not shrink
population = rng.exponential(10, 1_000_000)
for n in (100, 1_000, 10_000):
    means = [rng.choice(population, n).mean() for _ in range(300)]
    print(f"n={n:6d}  SE ~ {np.std(means):.3f}  theory {population.std() / np.sqrt(n):.3f}")
biased = population[population < 20]          # e.g. only 'small' values were logged
print("true mean %.2f, biased-sample mean %.2f (more data won't fix this)" % (population.mean(), biased.mean()))

# Bootstrap confidence interval for accuracy (170/200 correct)
correct = np.r_[np.ones(170), np.zeros(30)]
boot = [rng.choice(correct, len(correct), replace=True).mean() for _ in range(5000)]
print("bootstrap 95% CI for accuracy:", np.percentile(boot, [2.5, 97.5]).round(3))

# Fraction of distinct rows in a bootstrap sample
n = 10_000
print("distinct fraction:", round(len(np.unique(rng.integers(0, n, n))) / n, 3), " theory", round(1 - np.exp(-1), 3))
```

## [mistakes] Common mistakes

- **Random splits on grouped or time-series data**, which leaks information.
- **Resampling or scaling before splitting**, so the test set influences training.
- **Believing more data fixes a biased sample.**
- **Reporting a single metric without its uncertainty** on a small test set.

## [summary] Key takeaways

- Samples estimate population quantities; random error shrinks as $1/\sqrt n$, bias doesn't.
- Use stratified, group or time-based splits when the data call for them.
- Watch for selection, survivorship and temporal bias.
- The bootstrap estimates uncertainty by resampling with replacement and powers bagging.
