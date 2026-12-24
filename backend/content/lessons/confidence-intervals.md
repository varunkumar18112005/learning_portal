---
slug: confidence-intervals
summary: A confidence interval gives a range of plausible values for an unknown quantity — a model's true accuracy, a conversion rate, a latency percentile — together with how confident the procedure is. It is the honest way to report any metric.
difficulty: intermediate
minutes: 35
prerequisites: [sampling, normal-distribution]
visualizations: [confidence-intervals]
next: mle
tags: [statistics, confidence interval, standard error, bootstrap, uncertainty, evaluation]
practice:
  - q: "A model gets 860/1000 test examples right. Give an approximate 95% confidence interval for its true accuracy."
    solution: "p̂ = 0.86, SE = √(0.86·0.14/1000) ≈ 0.011. 95% CI ≈ 0.86 ± 1.96·0.011 = [0.838, 0.882]."
  - q: "How many test examples do you need so that the 95% CI half-width for an accuracy near 0.9 is about ±1%?"
    solution: "Half-width = 1.96·√(0.9·0.1/n) = 0.01 → n = 1.96²·0.09/0.0001 ≈ 3,457 examples."
  - q: "Two models' 95% CIs for accuracy are [0.81, 0.86] and [0.84, 0.89]. Can you conclude anything? What's a better approach?"
    solution: "Overlapping intervals don't settle it either way. Because both models are evaluated on the same examples, compute a CI for the paired difference (e.g. paired bootstrap); if it excludes 0, the difference is significant."
interview:
  - q: "What does a 95% confidence interval actually mean?"
    a: "It's a property of the procedure: if we repeated the data collection many times and built an interval each time, about 95% of those intervals would contain the true value. For one computed interval, the true value is either inside or not; the 95% refers to the long-run coverage. (A Bayesian credible interval is the one that directly says there's a 95% probability the parameter lies inside, given the prior and data.)"
  - q: "How would you put error bars on a metric like F1 or AUC that has no simple formula?"
    a: "Bootstrap: resample the test set with replacement thousands of times, recompute the metric on each resample, and take the 2.5th and 97.5th percentiles (percentile bootstrap, or BCa for better accuracy). If examples are grouped (several per user), resample groups, not rows."
quiz:
  - kind: mcq
    prompt: "To halve the width of a confidence interval you need roughly:"
    options: ["2× the data", "4× the data", "Half the data", "The same data at 90% confidence"]
    answer: 1
    explanation: "Width ∝ 1/√n."
  - kind: mcq
    prompt: "Going from a 95% to a 99% confidence level makes the interval:"
    options: ["Narrower", "Wider", "Unchanged", "Centred elsewhere"]
    answer: 1
    explanation: "More confidence requires a wider net (z from 1.96 to 2.58)."
  - kind: numeric
    prompt: "Sample mean 50, standard error 2. What is the upper end of the 95% CI (using 1.96)?"
    answer: 53.92
    tolerance: 0.01
    explanation: "50 + 1.96·2."
  - kind: mcq
    prompt: "The percentile bootstrap CI is useful because:"
    options: ["It needs no data", "It works for metrics without a closed-form standard error", "It is always narrower", "It removes bias in the data"]
    answer: 1
    explanation: "F1, AUC, medians, percentiles…"
---

## [overview] What is a confidence interval?

A single number like "accuracy = 0.86" hides how uncertain it is. A **confidence interval** (CI) reports a range:

$$\text{estimate} \pm \text{(critical value)} \times \text{(standard error)}$$

For a 95% CI with a roughly normal estimate, the critical value is 1.96:

$$\hat\theta \pm 1.96\cdot\text{SE}(\hat\theta)$$

The **confidence level** (95%) describes the method: if you repeated the experiment many times, about 95% of the intervals built this way would contain the true value.

## [why] Why this matters for AI engineers

- **Honest reporting**: "accuracy 0.86 [0.84, 0.88]" tells readers whether a 1-point improvement matters.
- **Test set sizing**: decide how many examples you need for the precision you want.
- **A/B tests and dashboards**: CIs on conversion rates, latencies and costs prevent overreacting to noise.
- **LLM evaluations**: with 100–200 eval prompts, CIs are often ±5–7 points wide, wider than many claimed improvements.

## [intuition] The intuition

Fishing with a net: the true value is a fish you can't see. Each experiment throws a net (the interval) centred on your estimate. A 95% procedure catches the fish 95% of the time. Wider nets (99%) catch it more often but tell you less precisely where it is. More data gives a tighter net with the same catch rate.

::viz[confidence-intervals]

The simulation draws many samples and their intervals. Count how many intervals miss the true mean: about 5% at the 95% level. Increase the sample size and the intervals shrink.

## [technical] How it works

### For a mean

$$\bar x \pm t_{n-1}\cdot\frac{s}{\sqrt n}$$

The t critical value is ≈ 1.96 for large $n$, larger for small samples (e.g. 2.26 for $n = 10$).

### For a proportion (accuracy, conversion rate)

**Wald interval**: $\hat p \pm 1.96\sqrt{\hat p(1 - \hat p)/n}$. Simple, but poor near 0 or 1 or for small $n$. The **Wilson interval** behaves better:

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1 - \hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$

### For anything else: the bootstrap

Resample the data with replacement, recompute the statistic, and repeat thousands of times. The **percentile interval** is the 2.5th to 97.5th percentiles of the bootstrap distribution. It works for medians, F1, AUC, p95 latency and differences between models.

### Width and sample size

Width $\propto 1/\sqrt n$. Required $n$ for half-width $h$ on a proportion near $p$:

$$n \approx \frac{1.96^2\,p(1 - p)}{h^2}$$

### Comparing two models

Compute a CI for the **difference** (paired, if the same test examples were used). If it excludes 0, the difference is significant at the matching level. Overlap of two separate CIs is not a reliable test.

### Confidence vs credible intervals

A Bayesian **credible interval** directly states "95% probability the parameter is in here" given a prior. With lots of data and weak priors the two usually agree numerically.

## [simple] A simple program to start with

An average from a sample is not exact, so we give a range.

```python
import math
import statistics

marks = [62, 70, 58, 75, 66, 71, 64, 69, 73, 60] * 4

average = statistics.mean(marks)
spread = statistics.stdev(marks)
margin = 1.96 * spread / math.sqrt(len(marks))

print("Average:", average)
print("Range:", round(average - margin, 1), "to", round(average + margin, 1))
```

```output
Average: 66.8
Range: 65.1 to 68.5
```

**What it does:** The range is a 95% confidence interval: a range made this way contains the true average about 95 times out of 100. More students make the range smaller.

## [example] Worked example

An LLM classifier scores 860/1000 on a test set.

1. $\hat p = 0.86$, $\text{SE} = \sqrt{0.86\times0.14/1000}\approx0.0110$.
2. 95% Wald CI: $0.86\pm0.0215 = [0.838, 0.882]$.
3. A new prompt scores 0.87. Its interval also spans about ±2 points, so a 1-point gain could easily be noise. A paired bootstrap on the same 1,000 examples is the right check.
4. To measure accuracy within ±1 point you'd need about $1.96^2\times0.86\times0.14/0.01^2\approx4{,}600$ examples.

## [python_full] Full program (longer)

```python
import numpy as np
from math import sqrt

def wald(k, n, z=1.96):
    p = k / n
    se = sqrt(p * (1 - p) / n)
    return p - z * se, p + z * se

def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half

print("Wald   CI 860/1000:", np.round(wald(860, 1000), 4))
print("Wilson CI 860/1000:", np.round(wilson(860, 1000), 4))
print("Wald   CI 3/20    :", np.round(wald(3, 20), 4), "<- can go negative-ish / poor for small n")
print("Wilson CI 3/20    :", np.round(wilson(3, 20), 4))

# Coverage check: how often does the 95% interval contain the truth?
rng = np.random.default_rng(0)
true_p, n, hits = 0.86, 200, 0
for _ in range(5000):
    k = rng.binomial(n, true_p)
    lo, hi = wilson(k, n)
    hits += lo <= true_p <= hi
print("Wilson coverage:", hits / 5000)

# Paired bootstrap CI for the accuracy difference between two models
correct_a = rng.random(1000) < 0.86
correct_b = correct_a.copy()
flip = rng.random(1000) < 0.05
correct_b[flip] = ~correct_b[flip]                # B differs from A on ~5% of examples
diffs = []
for _ in range(5000):
    idx = rng.integers(0, 1000, 1000)
    diffs.append(correct_b[idx].mean() - correct_a[idx].mean())
print("acc A %.3f, acc B %.3f, 95%% CI of difference %s" % (correct_a.mean(), correct_b.mean(), np.percentile(diffs, [2.5, 97.5]).round(4)))

# Sample size for a +/-1 point interval
print("n needed:", int(np.ceil(1.96**2 * 0.86 * 0.14 / 0.01**2)))
```

## [mistakes] Common mistakes

- **Saying "95% probability the true value is in this interval"** for a frequentist CI (that's the credible-interval interpretation).
- **Using the Wald interval for small samples or extreme proportions.** Prefer Wilson or the bootstrap.
- **Judging significance by whether two CIs overlap.** Build a CI for the difference.
- **Bootstrapping rows when data are grouped** (several examples per user), which makes intervals too narrow.

## [summary] Key takeaways

- CI = estimate ± critical value × standard error; it quantifies uncertainty.
- 95% refers to the long-run coverage of the procedure.
- Width shrinks as $1/\sqrt n$: 4× the data halves the width.
- Use Wilson for proportions, the bootstrap for complex metrics, and paired CIs to compare models.
