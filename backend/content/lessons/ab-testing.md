---
slug: ab-testing
summary: Running trustworthy A/B tests end to end — hypotheses and metrics (primary, secondary, guardrail), randomisation units, sample size and power, minimum detectable effect, test duration, sample ratio mismatch checks, analysis with confidence intervals, the peeking problem, novelty effects, segment analysis and making the launch decision.
difficulty: intermediate
minutes: 60
prerequisites: [regression-analysis]
visualizations: [confidence-intervals]
next: da-python-variables
tags: [a/b testing, experimentation, sample size, power, minimum detectable effect, srm, peeking, guardrail metrics, confidence interval, z-test]
practice:
  - q: "Baseline conversion is 4%. You want to detect a relative lift of 10% (to 4.4%) with α = 0.05 (two-sided) and 80% power. Roughly how many users per group do you need?"
    solution: "n ≈ (z₀.₉₇₅ + z₀.₈)² · [p₁(1−p₁) + p₂(1−p₂)] / (p₂ − p₁)² = (1.96 + 0.84)² · (0.0384 + 0.04206) / 0.0016 ≈ 7.84 · 0.08046 / 0.0016 ≈ 39,400 users per group."
  - q: "You planned a 50/50 split but got 50,700 users in A and 49,300 in B. Is this a problem?"
    solution: "Run a chi-square goodness-of-fit (sample ratio mismatch) test: expected 50,000 each; χ² = (700² + 700²)/50,000 = 19.6, p ≈ 0.00001. That's an SRM — assignment or logging is broken (bot filtering, redirects, a crash in one variant). Don't trust the results until it's explained."
  - q: "After 3 days the test shows p = 0.03. The PM wants to stop and ship. What do you say?"
    solution: "Stopping when p first dips below 0.05 ('peeking') inflates the false-positive rate well above 5%. Keep the pre-planned sample size/duration (full weeks to cover weekly cycles and novelty effects), or use a sequential testing method designed for early stopping. Also check guardrails and that the effect is stable."
interview:
  - q: "How do you design an A/B test?"
    a: "Define the hypothesis and decision; pick a primary metric (sensitive, aligned with the goal) plus guardrails (e.g. revenue per user, latency, refunds); choose the randomisation unit (usually user) and split; compute sample size from baseline, minimum detectable effect, α and power, and convert to duration in full weeks; check instrumentation (A/A test); during the test monitor SRM and guardrails without peeking for significance; analyse with effect sizes and CIs; decide based on statistical and practical significance and risks; document learnings."
  - q: "What is the minimum detectable effect (MDE)?"
    a: "The smallest true effect the test has a good chance (its power, e.g. 80%) of detecting as significant with the planned sample size. It's set by business relevance and traffic: halving the MDE needs about four times the sample. If the realistic effect is below the MDE, the test is likely to be inconclusive — either get more traffic, a more sensitive metric, variance reduction (CUPED), or don't run it."
quiz:
  - kind: mcq
    prompt: "Why randomise users rather than page views?"
    options: ["It's faster", "So each person consistently sees one variant and observations are less dependent", "Page views can't be counted", "It increases conversion"]
    answer: 1
    explanation: "Mixing variants for the same user contaminates the comparison."
  - kind: mcq
    prompt: "A guardrail metric is:"
    options: ["The metric you want to improve", "A metric that must not get worse (e.g. latency, refunds)", "The sample size", "The p-value threshold"]
    answer: 1
    explanation: "It protects against wins that harm the business elsewhere."
  - kind: mcq
    prompt: "Halving the minimum detectable effect requires roughly:"
    options: ["Half the sample", "The same sample", "Twice the sample", "Four times the sample"]
    answer: 3
    explanation: "Sample size scales with 1/MDE²."
  - kind: mcq
    prompt: "Repeatedly checking results and stopping as soon as p < 0.05:"
    options: ["Is best practice", "Inflates the false-positive rate", "Reduces false positives", "Has no effect"]
    answer: 1
    explanation: "Each look is another chance for noise to cross the threshold."
  - kind: mcq
    prompt: "A sample ratio mismatch (SRM) indicates:"
    options: ["A large effect", "A problem with assignment or logging", "Too much power", "A successful test"]
    answer: 1
    explanation: "Investigate before trusting any metric."
---

## [overview] What is an A/B test?

An **A/B test** (randomised controlled experiment) randomly splits users between a **control** (A, current experience) and one or more **treatments** (B, the change), then compares outcomes. Because assignment is random, the groups are alike on average in everything except the change — so differences in outcomes can be attributed to the change, up to random noise that statistics quantifies.

Workflow:
1. **Design** — hypothesis, metrics, unit, sample size, duration.
2. **Run** — check instrumentation, monitor health (SRM, guardrails), don't peek.
3. **Analyse** — effect size, confidence interval, significance, guardrails, pre-planned segments.
4. **Decide** — ship, iterate or stop; document learnings.

## [why] Why experiments are the gold standard

Observational analysis is plagued by confounding: users who adopt a feature are different from those who don't. Randomisation breaks that link. Companies run thousands of experiments a year because intuition about what works is wrong surprisingly often — and many changes have small effects that only careful testing can detect. Analysts design, monitor and analyse these tests, and an incorrectly run test is worse than none: it gives false confidence.

## [intuition] A fair coin decides

Imagine flipping a coin for each visitor: heads → new checkout, tails → old. The coin doesn't care about age, device or mood, so both groups get the same mix of people. If the new group converts more, the only systematic difference is the checkout.

But each group's conversion rate also wiggles randomly — like flipping 1,000 coins and getting 512 heads. Statistics tells us how big a difference must be before it's unlikely to be just that wiggle — and **power analysis** tells us how many users we need to see a difference of the size we care about.

## [technical] Designing and analysing tests

### Metrics
- **Primary (OEC)**: the one metric that decides — sensitive, timely, aligned with long-term value (e.g. purchases per user).
- **Secondary**: help explain the result.
- **Guardrails**: must not degrade — revenue per user, latency, errors, unsubscribes, refunds.
- Ratio metrics with a different unit than randomisation (e.g. revenue per **session** when randomising **users**) need the delta method or bootstrap for correct variance.

### Randomisation unit
Usually **user** (consistent experience); sometimes session, page, store, or region (cluster randomisation when users interact, e.g. marketplaces).

### Sample size and power
For proportions, per group:
n ≈ (z₁₋α/₂ + z₁₋β)² · [p₁(1−p₁) + p₂(1−p₂)] / (p₂ − p₁)²
- α = 0.05 (false-positive rate), power 1 − β = 0.8.
- **MDE**: the smallest effect worth detecting. n ∝ 1 / MDE².
- Convert to **duration** using traffic; run **whole weeks** (weekday effects) and at least 1–2 business cycles.

### Before launch
- **A/A test** or instrumentation checks: two identical groups should show no difference.
- Pre-register the analysis: metrics, segments, duration.

### During the test
- **Sample ratio mismatch (SRM)**: chi-square test on group sizes; an SRM means broken assignment or logging.
- Monitor guardrails for harm; **don't stop early for significance** (peeking). If early stopping is needed, use sequential methods (e.g. group-sequential boundaries, always-valid p-values).

### Analysis
- Difference in means/proportions, **relative lift**, **95% CI**, p-value (z-test/t-test; bootstrap for complex metrics).
- Guardrails and secondary metrics.
- **Segments**: only pre-planned ones; treat surprising segment effects as hypotheses for new tests (multiple comparisons).
- **Novelty/primacy effects**: plot the effect by day — a fading effect suggests novelty.
- **Variance reduction**: CUPED uses pre-experiment behaviour as a covariate to shrink variance.

### Decision
Ship when the effect is statistically significant **and** practically meaningful, guardrails are fine, and the result is consistent. Inconclusive ≠ no effect: report the CI ("between −0.2% and +1.1%").

::viz[confidence-intervals]

## [simple] A simple program to start with

Show version A to half of the visitors and version B to the other half, then compare.

```python
a_visitors, a_buyers = 1000, 50
b_visitors, b_buyers = 1000, 80

a_rate = a_buyers / a_visitors
b_rate = b_buyers / b_visitors
both = (a_buyers + b_buyers) / (a_visitors + b_visitors)
error = (both * (1 - both) * (1 / a_visitors + 1 / b_visitors)) ** 0.5
z = (b_rate - a_rate) / error

print("A:", a_rate * 100, "%   B:", b_rate * 100, "%")
print("z =", round(z, 2), "->", "B is better" if z > 1.96 else "not sure yet")
```

```output
A: 5.0 %   B: 8.0 %
z = 2.72 -> B is better
```

**What it does:** `z` says how big the difference is compared with normal luck. Above 1.96, we are fairly sure that the difference is real.

## [example] Worked example: a new checkout button

- Baseline conversion 4.0%, MDE 10% relative → ≈ 39,500 users per group (see practice question); with 12,000 eligible users per day split in two, that's about 7 days → run **14 days** (two full weeks).
- Result: A 4.02% (n = 84,000), B 4.43% (n = 84,100); SRM p = 0.8 (healthy).
- Lift +0.41 pp (+10.2% relative), 95% CI roughly +0.22 to +0.60 pp, p < 0.001. Revenue per user guardrail flat.
- Decision: ship; monitor for two weeks after launch.

The simulation below draws its own random sample with a true +10% lift, so its observed numbers differ from this example — which is itself a useful reminder of how much results vary from test to test.

## [python_full] Full program (longer)

```python
import numpy as np
from scipy import stats

def sample_size(p1, rel_mde, alpha=0.05, power=0.8):
    p2 = p1 * (1 + rel_mde)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil((z_a + z_b) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p2 - p1) ** 2))

for mde in (0.05, 0.10, 0.20):
    print(f"Baseline 4%, relative MDE {mde:.0%}: {sample_size(0.04, mde):,} users per group")

# Simulate a test with a true +10% relative lift
rng = np.random.default_rng(2024)
n_a, n_b = 84_000, 84_100
conv_a = rng.binomial(n_a, 0.040)
conv_b = rng.binomial(n_b, 0.044)

# 1. SRM check (planned 50/50)
srm_p = stats.chisquare([n_a, n_b]).pvalue
print(f"\nSRM p-value: {srm_p:.3f}  ({'OK' if srm_p > 0.001 else 'MISMATCH - investigate'})")

# 2. Effect, CI and z-test
p_a, p_b = conv_a / n_a, conv_b / n_b
diff = p_b - p_a
se_unpooled = np.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
pool = (conv_a + conv_b) / (n_a + n_b)
z = diff / np.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
p_value = 2 * stats.norm.sf(abs(z))
print(f"A: {p_a:.4%}  B: {p_b:.4%}  lift: {diff * 100:+.2f} pp ({diff / p_a:+.1%} relative)")
print(f"95% CI for difference: [{(diff - 1.96 * se_unpooled) * 100:+.2f}, {(diff + 1.96 * se_unpooled) * 100:+.2f}] pp, "
      f"z = {z:.2f}, p = {p_value:.2g}")

# 3. The peeking problem: A/A tests (no true difference) checked daily for 14 days
def false_positive_rate(peek, sims=2000, daily=3000, days=14, p=0.04):
    hits = 0
    for _ in range(sims):
        a = rng.binomial(daily, p, days).cumsum()
        b = rng.binomial(daily, p, days).cumsum()
        n = daily * np.arange(1, days + 1)
        pooled = (a + b) / (2 * n)
        zs = (b - a) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
        sig = np.abs(zs) > 1.96
        hits += sig.any() if peek else sig[-1]
    return hits / sims

print(f"\nA/A false-positive rate, analysing once at the end: {false_positive_rate(False):.1%}")
print(f"A/A false-positive rate, stopping at the first daily p < 0.05: {false_positive_rate(True):.1%}")
```

The sample-size table shows why small effects are expensive: halving the MDE roughly quadruples the users needed. The simulated test passes the SRM check and shows a lift whose confidence interval excludes zero — although the observed lift is smaller than the true 10%, a reminder that a single test's estimate is noisy. The A/A simulation is the key lesson: with **no real difference at all**, analysing once keeps false positives near 5%, but stopping at the first "significant" daily look produces false positives several times as often.

## [mistakes] Common mistakes

- **No pre-defined primary metric** — then picking whichever metric looks good.
- **Underpowered tests** — "no significant difference" from a test that could never detect a realistic effect.
- **Peeking and early stopping**; running less than a full week.
- **Ignoring SRM** — results from broken assignment are meaningless.
- **Randomising one unit but analysing another** without the right variance method.
- **Fishing in segments** after the fact.
- **Ignoring guardrails, novelty effects and long-term impact.**
- **Network effects / interference** (marketplaces, social features) violating independence.

## [summary] Summary

- Randomisation makes A/B tests the most reliable way to measure causal impact.
- Design: hypothesis, primary/guardrail metrics, randomisation unit, sample size from baseline + MDE + α + power, full-week duration.
- Run: A/A/instrumentation checks, SRM monitoring, no peeking (or sequential methods).
- Analyse: effect size, CI, p-value, guardrails, pre-planned segments, novelty.
- Decide on statistical **and** practical significance; inconclusive is not "no effect".
