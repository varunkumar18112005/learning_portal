---
slug: statistical-tests
summary: Choosing and running the right statistical test — t-tests (one-sample, Welch two-sample, paired), proportion z-tests, chi-square tests of independence and goodness of fit, one-way ANOVA, non-parametric alternatives (Mann-Whitney, Kruskal-Wallis), effect sizes, assumptions, and multiple-comparison corrections.
difficulty: intermediate
minutes: 55
prerequisites: [da-hypothesis-testing]
visualizations: [distributions]
next: da-correlation
tags: [t-test, welch, paired t-test, chi-square, anova, mann-whitney, kruskal-wallis, effect size, cohen's d, multiple comparisons, bonferroni, scipy]
practice:
  - q: "Which test? (a) Average basket size before vs after a redesign for the same 40 stores; (b) conversion rate of two landing pages; (c) customer satisfaction (1–5) across 4 regions; (d) whether plan type and churn are related."
    solution: "(a) Paired t-test (same stores measured twice) or Wilcoxon signed-rank if differences are very non-normal. (b) Two-proportion z-test (or chi-square on the 2×2 table). (c) Kruskal-Wallis (ordinal scores) or one-way ANOVA if treating scores as interval, with post-hoc comparisons. (d) Chi-square test of independence on the plan × churned contingency table."
  - q: "A test with 200,000 users per group finds a 0.1% relative lift in conversion with p = 0.01. Should you ship?"
    solution: "Statistically significant but probably not practically significant — with huge samples tiny effects become significant. Look at the effect size and its confidence interval, the business value of the change, costs and risks. Decide based on whether the lift is worth it, not on p alone."
  - q: "You compare 10 customer segments pairwise (45 tests) at α = 0.05. Roughly how many false positives would you expect if there were no real differences, and what do you do?"
    solution: "About 45 × 0.05 ≈ 2.25 false positives. Correct for multiple comparisons: Bonferroni (α/45 ≈ 0.0011), Holm, or control the false discovery rate (Benjamini-Hochberg); better, pre-specify the few comparisons that matter, or use ANOVA/Kruskal-Wallis first then post-hoc tests with correction."
interview:
  - q: "Why use Welch's t-test instead of Student's t-test?"
    a: "Student's two-sample t-test assumes equal variances in both groups; Welch's doesn't and adjusts the degrees of freedom. When variances are equal, Welch loses almost nothing; when they differ (common in business data, especially with unequal group sizes), Student's test can give misleading p-values. So Welch is a safe default."
  - q: "When would you use a non-parametric test?"
    a: "When assumptions of parametric tests are badly violated and samples are small — heavily skewed data, outliers, ordinal data like ratings. Mann-Whitney U (two groups) and Kruskal-Wallis (several groups) compare ranks, so they test whether one group tends to have larger values rather than comparing means. With large samples, t-tests are fairly robust thanks to the central limit theorem, and bootstrapping is another flexible option."
quiz:
  - kind: mcq
    prompt: "The same customers are surveyed before and after a change. Which t-test?"
    options: ["Welch two-sample", "Paired", "One-sample against 0 on raw scores", "ANOVA"]
    answer: 1
    explanation: "Paired tests use within-subject differences."
  - kind: mcq
    prompt: "A chi-square test of independence is used for:"
    options: ["Two numeric variables", "Two categorical variables", "One numeric and many groups", "Time series"]
    answer: 1
    explanation: "It compares observed vs expected counts in a contingency table."
  - kind: mcq
    prompt: "ANOVA with a significant result tells you:"
    options: ["Which groups differ", "At least one group mean differs from the others", "All groups differ", "The effect is large"]
    answer: 1
    explanation: "Use post-hoc tests (e.g. Tukey HSD) to find which."
  - kind: mcq
    prompt: "Cohen's d measures:"
    options: ["Statistical significance", "Standardised difference between two means", "Correlation", "Sample size"]
    answer: 1
    explanation: "Difference in means divided by a pooled SD — an effect size."
  - kind: numeric
    prompt: "With 20 independent tests at α = 0.05 and no true effects, the probability of at least one false positive is about (as a decimal, 2 places)?"
    answer: 0.64
    tolerance: 0.01
    explanation: "1 − 0.95^20 ≈ 0.64."
---

## [overview] A toolbox of tests

Hypothesis testing (covered in the previous lesson) gives the logic: assume no effect (H₀), compute how surprising the data would be, and judge with a p-value. This lesson is about **choosing and running the right test**:

| Data and question | Test |
|---|---|
| One mean vs a target | one-sample t-test |
| Two independent means | **Welch's t-test** (or Mann-Whitney U) |
| Same units measured twice | **paired t-test** (or Wilcoxon signed-rank) |
| Two proportions | **two-proportion z-test** / chi-square 2×2 |
| Two categorical variables | **chi-square test of independence** |
| Observed vs expected distribution | chi-square goodness of fit |
| Means of 3+ groups | **one-way ANOVA** (Welch ANOVA; Kruskal-Wallis non-parametric) |

## [why] Why choosing correctly matters

The wrong test gives the wrong p-value. Treating paired data as independent throws away information (less power); assuming equal variances when they differ inflates false positives; running dozens of pairwise tests without correction "finds" differences that don't exist. And a p-value without an **effect size** can't tell a meaningful difference from a trivial one.

## [intuition] Signal vs noise

Every test computes a ratio of **signal** to **noise**:
- t-test: (difference in means) / (standard error of the difference).
- Chi-square: how far observed counts are from the counts expected if the variables were unrelated.
- ANOVA: variation **between** group means relative to variation **within** groups.

A large ratio means the signal is unlikely to be noise alone → small p-value. More data shrinks the noise, so even small signals become detectable.

## [technical] The tests

### t-tests (means)
- **One-sample**: is the mean different from μ₀? `stats.ttest_1samp`.
- **Welch two-sample**: `stats.ttest_ind(a, b, equal_var=False)`. Assumes independent observations; robust to non-normality with moderate n (CLT).
- **Paired**: `stats.ttest_rel(before, after)` — tests whether the mean of differences is 0.
- **Effect size**: Cohen's d = (x̄₁ − x̄₂) / s_pooled (0.2 small, 0.5 medium, 0.8 large, as rough guides) — plus a confidence interval for the difference in original units.

### Proportions
Two-proportion z-test: z = (p̂₁ − p̂₂) / √(p̂(1−p̂)(1/n₁ + 1/n₂)) with pooled p̂. Equivalent to chi-square on the 2×2 table (without continuity correction).

### Chi-square tests (counts)
- **Independence**: `stats.chi2_contingency(table)` — expected counts = row total × column total / grand total. Needs expected counts ≥ ~5 per cell (otherwise Fisher's exact test).
- **Goodness of fit**: `stats.chisquare(observed, expected)` — e.g. are support tickets uniform across weekdays?
- Effect size: **Cramér's V**.

### ANOVA (3+ means)
`stats.f_oneway(g1, g2, g3)`. Significant → at least one mean differs; follow with **post-hoc** tests (Tukey HSD, or pairwise Welch tests with correction). Effect size: η² (share of variance explained by group).

### Non-parametric alternatives
- **Mann-Whitney U** (`stats.mannwhitneyu`) — two independent groups, compares ranks.
- **Wilcoxon signed-rank** — paired.
- **Kruskal-Wallis** (`stats.kruskal`) — 3+ groups.
- **Bootstrap** — resample to get a CI for any statistic (median, ratio).

### Multiple comparisons
With m tests at α, P(at least one false positive) = 1 − (1 − α)^m. Corrections: **Bonferroni** (α/m, conservative), **Holm** (step-down), **Benjamini-Hochberg** (controls false discovery rate). Best: pre-register a small number of comparisons.

### Checklist
1. What's the outcome type (numeric, binary, categorical)?
2. How many groups? Independent or paired?
3. Check assumptions (independence, expected counts, extreme skew/outliers).
4. Run the test; report **effect size + CI + p-value**.
5. Correct for multiple comparisons; interpret practically.

## [simple] A simple program to start with

Is the difference between two groups real, or only luck?

```python
from scipy import stats

old_page = [20, 22, 19, 21, 20, 23]
new_page = [27, 29, 26, 30, 28, 27]

result = stats.ttest_ind(old_page, new_page)
print("p-value:", round(result.pvalue, 5))
print("Real difference" if result.pvalue < 0.05 else "Could be luck")
```

```output
p-value: 1e-05
Real difference
```

**What it does:** A t-test compares two averages. The p-value is very small, so luck alone would almost never make such a big difference.

## [example] Worked example: four business questions

1. Did a new onboarding email increase first-week spend? (Welch t-test + Mann-Whitney check)
2. Did the same 30 stores sell more after a layout change? (paired t-test)
3. Is churn related to plan type? (chi-square of independence + Cramér's V)
4. Does delivery time differ across 3 carriers? (ANOVA + Kruskal-Wallis)

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(42)

# 1. Welch t-test: first-week spend, control vs email (skewed data)
control = rng.gamma(2.0, 25, 400)
email = rng.gamma(2.0, 28, 380)
t, p = stats.ttest_ind(email, control, equal_var=False)
diff = email.mean() - control.mean()
se = np.sqrt(email.var(ddof=1) / len(email) + control.var(ddof=1) / len(control))
pooled = np.sqrt((email.var(ddof=1) + control.var(ddof=1)) / 2)
print(f"1. Welch: diff={diff:.2f}, 95% CI [{diff - 1.96 * se:.2f}, {diff + 1.96 * se:.2f}], "
      f"t={t:.2f}, p={p:.4f}, Cohen's d={diff / pooled:.2f}")
print(f"   Mann-Whitney p={stats.mannwhitneyu(email, control).pvalue:.4f}")

# 2. Paired t-test: same 30 stores before/after
before = rng.normal(1000, 150, 30)
after = before + rng.normal(30, 40, 30)          # stores differ a lot; the change is small but consistent
print(f"2. Paired t-test p={stats.ttest_rel(after, before).pvalue:.4f} | "
      f"(wrongly) independent Welch p={stats.ttest_ind(after, before, equal_var=False).pvalue:.4f}")

# 3. Chi-square independence: plan type vs churn
table = pd.DataFrame({"churned": [120, 60, 20], "stayed": [380, 440, 280]},
                     index=["Monthly", "Annual", "Enterprise"])
chi2, p, dof, expected = stats.chi2_contingency(table)
cramers_v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
print(f"3. Chi-square={chi2:.1f}, dof={dof}, p={p:.2e}, Cramér's V={cramers_v:.2f}")
print("   churn rate by plan:", (table["churned"] / table.sum(axis=1)).round(3).to_dict())

# 4. ANOVA and Kruskal-Wallis: delivery days by carrier
a, b, c = rng.normal(3.0, 0.8, 60), rng.normal(3.1, 0.8, 60), rng.normal(3.6, 0.9, 60)
F, p_anova = stats.f_oneway(a, b, c)
all_vals = np.concatenate([a, b, c])
eta_sq = sum(len(g) * (g.mean() - all_vals.mean()) ** 2 for g in (a, b, c)) / ((all_vals - all_vals.mean()) ** 2).sum()
print(f"4. ANOVA F={F:.2f}, p={p_anova:.2e}, eta²={eta_sq:.2f}; Kruskal p={stats.kruskal(a, b, c).pvalue:.2e}")
pairs = {"A-B": (a, b), "A-C": (a, c), "B-C": (b, c)}
raw = {k: stats.ttest_ind(x, y, equal_var=False).pvalue for k, (x, y) in pairs.items()}
print("   post-hoc Welch p (Bonferroni x3):", {k: round(float(min(1, 3 * v)), 4) for k, v in raw.items()})

# Multiple comparisons: 20 tests on pure noise
false_pos = np.mean([np.any([stats.ttest_ind(rng.normal(size=50), rng.normal(size=50)).pvalue < 0.05
                             for _ in range(20)]) for _ in range(1000)])
print(f"\nSimulated P(at least one false positive in 20 tests) = {false_pos:.2f} (theory {1 - 0.95**20:.2f})")
```

Points to notice in the output: the email test is **not** significant at 5% — the confidence interval for the difference includes 0 and Cohen's d is small — so the honest conclusion is "no clear effect detected with this sample", not "the email doesn't work". The **paired** test detects the consistent store improvement that the (wrong) independent test misses, because store-to-store variation is removed. The chi-square result is highly significant and Cramér's V quantifies how strong the association is. Post-hoc tests show the difference is driven by carrier C, not A vs B. And the simulation confirms that running 20 tests on pure noise produces at least one "significant" result most of the time.

## [mistakes] Common mistakes

- **Independent tests on paired data** (or vice versa).
- **Student's t-test with unequal variances** — default to Welch.
- **Chi-square on percentages** instead of counts, or with tiny expected counts.
- **Many pairwise tests** without correction ("p-hacking").
- **Reporting p-values only** — always add effect size and a CI.
- **"Not significant" = "no difference"** — maybe the test was underpowered.
- **Ignoring dependence** — repeated measurements of the same customer counted as independent observations.

## [summary] Summary

- Pick the test from the outcome type, number of groups and pairing.
- Means: Welch t-test, paired t-test, ANOVA; proportions: z-test/chi-square; categories: chi-square of independence.
- Non-parametric options (Mann-Whitney, Wilcoxon, Kruskal-Wallis) and bootstrap for skewed/ordinal data.
- Report effect sizes (Cohen's d, Cramér's V, η²) and confidence intervals, not just p-values.
- Correct for multiple comparisons or pre-specify the comparisons.
