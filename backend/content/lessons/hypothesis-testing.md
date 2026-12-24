---
slug: hypothesis-testing
summary: Hypothesis testing decides whether an observed difference — a new model's higher accuracy, a variant's higher click rate — is real or could be random noise. Learn null hypotheses, p-values, significance, power and the traps of multiple testing.
difficulty: intermediate
minutes: 45
prerequisites: [sampling, normal-distribution]
visualizations: [confidence-intervals, distributions]
next: confidence-intervals
tags: [statistics, hypothesis testing, p-value, a/b testing, t-test, significance, power]
practice:
  - q: "An A/B test: control converts 200/10,000 (2.0%), variant 250/10,000 (2.5%). Is the difference significant at α = 0.05?"
    solution: "Pooled p = 450/20,000 = 0.0225. SE = √(0.0225·0.9775·(2/10,000)) ≈ 0.0021. z = 0.005/0.0021 ≈ 2.39. Two-sided p ≈ 0.017 < 0.05, so it's significant."
  - q: "A p-value is 0.03. A colleague says 'there's a 3% chance the null hypothesis is true'. What's wrong?"
    solution: "A p-value is P(data at least this extreme | H0 true), not P(H0 true | data). Getting the latter needs Bayes' theorem and a prior."
  - q: "You test 20 independent features for correlation with the target at α = 0.05, and none truly matters. What's the chance of at least one false positive? What's the Bonferroni-corrected threshold?"
    solution: "1 − 0.95²⁰ ≈ 0.64. Bonferroni: 0.05/20 = 0.0025 per test."
interview:
  - q: "Explain p-values, Type I and Type II errors, and statistical power."
    a: "Under the null hypothesis H0 (no effect), the p-value is the probability of seeing a result at least as extreme as observed. If p < α we reject H0. A Type I error is rejecting a true H0 (false positive), with rate α. A Type II error is failing to reject a false H0 (false negative), with rate β. Power = 1 − β, the chance of detecting a real effect of a given size; it grows with sample size and effect size and should be planned before running the test."
  - q: "How would you test whether model B is really better than model A on the same test set?"
    a: "Use a paired test, since both models are evaluated on the same examples: McNemar's test on the disagreements for accuracy, a paired t-test or Wilcoxon test on per-example losses, or a paired bootstrap of the metric difference. Paired tests remove the shared example difficulty and are much more sensitive than comparing two independent accuracies. Also report the effect size and a confidence interval, not just p."
quiz:
  - kind: mcq
    prompt: "The null hypothesis usually states that:"
    options: ["The new model is better", "There is no effect or no difference", "The data are normal", "The p-value is small"]
    answer: 1
    explanation: "We look for evidence against 'no effect'."
  - kind: mcq
    prompt: "A Type I error is:"
    options: ["Missing a real effect", "Declaring an effect that isn't real", "Using the wrong test", "A small sample"]
    answer: 1
    explanation: "A false positive; its rate is α."
  - kind: mcq
    prompt: "Which increases statistical power?"
    options: ["Smaller sample", "Larger sample", "Smaller α only", "More noise"]
    answer: 1
    explanation: "More data shrinks the standard error."
  - kind: numeric
    prompt: "With 10 independent tests at α = 0.05 and no real effects, what is the probability of at least one false positive? (2 decimals)"
    answer: 0.40
    tolerance: 0.01
    explanation: "1 − 0.95¹⁰ ≈ 0.40."
  - kind: mcq
    prompt: "A tiny p-value from a huge A/B test proves the effect is:"
    options: ["Large and important", "Statistically detectable, but possibly tiny", "Causal for all users", "Reproducible forever"]
    answer: 1
    explanation: "Statistical significance is not practical significance; look at the effect size."
---

## [overview] What is hypothesis testing?

**Hypothesis testing** is a procedure for deciding whether data provide enough evidence against a default assumption.

1. **Null hypothesis** $H_0$: no effect ("the new model is no better", "both variants convert equally").
2. **Alternative** $H_1$: there is an effect.
3. Choose a **significance level** $\alpha$ (commonly 0.05): the false-positive rate you'll accept.
4. Compute a **test statistic** from the data and its **p-value**: the probability, assuming $H_0$ is true, of a result at least as extreme as the one observed.
5. If $p < \alpha$, **reject** $H_0$. Otherwise, you **fail to reject** it (which is not proof that $H_0$ is true).

## [why] Why this matters for AI engineers

- **A/B tests** decide whether to ship a new model, prompt or ranking change.
- **Model comparison**: is 0.912 vs 0.905 accuracy a real improvement or noise from the test sample?
- **Feature analysis** and **drift detection** (has the input distribution changed?) use statistical tests (KS test, chi-squared, PSI with thresholds).
- **Avoiding false discoveries**: trying many prompts, seeds or features and reporting the best one inflates results unless you correct for it.

## [intuition] The intuition

A courtroom: the defendant is presumed innocent ($H_0$) until the evidence is strong enough to convict "beyond reasonable doubt" ($p < \alpha$). An acquittal doesn't prove innocence; it only says the evidence wasn't strong enough.

The p-value asks: *if nothing were really going on, how surprising would my data be?* If very surprising (small p), "nothing is going on" becomes hard to believe.

::viz[confidence-intervals]

## [technical] How it works

### Errors and power

| | $H_0$ true | $H_0$ false |
|---|---|---|
| Reject $H_0$ | **Type I error** (rate α) | correct (power $1 - \beta$) |
| Don't reject | correct | **Type II error** (rate β) |

**Power** depends on the effect size, the sample size, the noise and α. Plan the sample size **before** the experiment so that a meaningful effect would be detected (commonly 80% power).

### Common tests

| Situation | Test |
|---|---|
| Compare two proportions (conversion rates) | two-proportion z-test / chi-squared |
| Compare two means, independent groups | Welch's t-test |
| Same examples, two models (paired) | paired t-test, Wilcoxon, McNemar (accuracy), paired bootstrap |
| Distribution changed? | Kolmogorov–Smirnov, chi-squared |
| No distributional assumptions | permutation test |

### Two-proportion z-test

With conversion rates $\hat p_A$, $\hat p_B$, pooled rate $\hat p$:

$$z = \frac{\hat p_B - \hat p_A}{\sqrt{\hat p(1 - \hat p)\left(\frac{1}{n_A} + \frac{1}{n_B}\right)}}$$

Compare $|z|$ with 1.96 for a two-sided test at α = 0.05.

### Permutation test

If $H_0$ says group labels don't matter, shuffle the labels many times and recompute the difference. The p-value is the fraction of shuffles giving a difference at least as large as the observed one. Simple, assumption-light and great for ML metrics.

### Multiple testing

Run 20 tests at α = 0.05 with no real effects and you expect one false positive. Corrections: **Bonferroni** (use α/m), or **Benjamini–Hochberg** (controls the false discovery rate). Also beware **peeking**: stopping an A/B test as soon as p dips below 0.05 inflates false positives.

### Statistical vs practical significance

With millions of users, a 0.01% lift can be "significant". Always report the **effect size** and a **confidence interval**, and decide whether the effect is worth its cost.

## [simple] A simple program to start with

Is a coin unfair, or was it only luck? Pretend the coin is fair and see how often luck gives this result.

```python
import random
random.seed(1)

# We tossed a coin 20 times and got 16 heads.
lucky = 0
for experiment in range(10000):
    heads = sum(random.randint(0, 1) for toss in range(20))
    if heads >= 16:
        lucky = lucky + 1

p_value = lucky / 10000
print("p-value:", p_value)
print("Coin looks unfair" if p_value < 0.05 else "It could be luck")
```

```output
p-value: 0.0052
Coin looks unfair
```

**What it does:** A fair coin almost never gives 16 or more heads. This small chance is called the **p-value**. When it is below 0.05, we usually say the result is not only luck.

## [example] Worked example: an A/B test

Control: 200 conversions / 10,000. Variant: 250 / 10,000.

1. $\hat p_A = 0.020$, $\hat p_B = 0.025$; pooled $\hat p = 0.0225$.
2. SE $= \sqrt{0.0225\times0.9775\times(2/10000)}\approx0.00210$.
3. $z = 0.005/0.00210\approx2.38$; two-sided $p\approx0.017$.
4. $p < 0.05$: reject $H_0$. The relative lift is 25%, with a 95% CI for the absolute difference of about $0.005\pm1.96\times0.0021 = [0.0009, 0.0091]$.

## [python_full] Full program (longer)

```python
import numpy as np
from math import erf, sqrt

def two_sided_p(z):
    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))

# Two-proportion z-test
cA, nA, cB, nB = 200, 10_000, 250, 10_000
pA, pB, pooled = cA / nA, cB / nB, (cA + cB) / (nA + nB)
se = sqrt(pooled * (1 - pooled) * (1 / nA + 1 / nB))
z = (pB - pA) / se
print(f"z = {z:.3f}, p = {two_sided_p(z):.4f}")

# Permutation test for the same data
rng = np.random.default_rng(0)
outcomes = np.r_[np.ones(cA), np.zeros(nA - cA), np.ones(cB), np.zeros(nB - cB)]
observed = pB - pA
diffs = []
for _ in range(2000):
    rng.shuffle(outcomes)
    diffs.append(outcomes[nA:].mean() - outcomes[:nA].mean())
print("permutation p ~", np.mean(np.abs(diffs) >= observed).round(4))

# Paired comparison of two models on the same 500 examples (McNemar-style counts)
truth_difficulty = rng.random(500)
a_correct = truth_difficulty < 0.85
b_correct = (truth_difficulty < 0.85) | (rng.random(500) < 0.06)
b_only, a_only = np.sum(b_correct & ~a_correct), np.sum(a_correct & ~b_correct)
z_mcnemar = (b_only - a_only) / sqrt(b_only + a_only)
print(f"acc A {a_correct.mean():.3f}, acc B {b_correct.mean():.3f}, McNemar z = {z_mcnemar:.2f}, p = {two_sided_p(z_mcnemar):.4f}")

# Multiple testing: 20 useless features, how many look 'significant'?
false_hits = 0
for _ in range(1000):
    pvals = rng.uniform(size=20)               # p-values are uniform under H0
    false_hits += (pvals < 0.05).any()
print("P(at least one false positive in 20 tests) ~", false_hits / 1000, " theory", round(1 - 0.95**20, 3))
```

## [mistakes] Common mistakes

- **Interpreting p as the probability that $H_0$ is true.**
- **Treating "not significant" as "no effect".** The test may simply lack power.
- **Peeking and stopping early**, or testing many variants and reporting the best.
- **Using unpaired tests for paired data** (two models on the same test set), wasting power.
- **Ignoring effect size**: significant but trivial differences aren't worth shipping.

## [summary] Key takeaways

- Start from $H_0$ (no effect); the p-value measures how surprising the data are under it.
- α controls false positives; power ($1 - \beta$) is the chance of catching a real effect. Plan sample sizes.
- Use paired tests, permutation tests or bootstrap for model comparisons.
- Correct for multiple comparisons and report effect sizes with confidence intervals.
