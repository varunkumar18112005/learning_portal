---
slug: descriptive-statistics
summary: "Describe a long list of numbers with just a few."
difficulty: beginner
minutes: 45
prerequisites: [sql-aggregation]
visualizations: [distributions]
next: da-probability
tags: [descriptive statistics, mean, median, mode, standard deviation, variance, iqr, percentiles, skewness, z-score, box plot]
practice:
  - q: "Delivery times (days): 2, 3, 3, 4, 4, 4, 5, 6, 21. Compute mean, median, mode and IQR (use the median-of-halves method). Which centre would you report?"
    solution: "Mean = 52/9 ≈ 5.8; median = 4; mode = 4. Lower half 2,3,3,4 → Q1 = 3; upper half 4,5,6,21 → Q3 = 5.5; IQR = 2.5. Report the median (4 days) because the 21-day outlier pulls the mean up; add p90 to describe the tail."
  - q: "Two stores have average daily sales of 1,000. Store A's standard deviation is 50, store B's is 400. What does this tell a manager?"
    solution: "Same typical level but B is far more volatile: B's day-to-day sales vary much more (coefficient of variation 40% vs 5%), so B needs more flexible staffing/stock and its averages are less predictive of any single day."
  - q: "A customer's spend is 450 when the mean is 300 and the standard deviation is 60. What is the z-score and how unusual is it?"
    solution: "z = (450 − 300) / 60 = 2.5 — two and a half standard deviations above the mean; unusual if the distribution is roughly normal (about 0.6% of values lie above z = 2.5), but for skewed spend data check percentiles instead."
interview:
  - q: "When is the median better than the mean?"
    a: "When the data is skewed or has outliers — income, order values, session lengths, delivery times. The mean is pulled toward extreme values, so it may describe almost no one; the median is the middle value and is robust. The mean is still needed when you care about totals (total = mean × count). Reporting both, plus percentiles like p25/p75/p90, gives a fuller picture."
  - q: "What's the difference between standard deviation and standard error?"
    a: "Standard deviation measures spread of individual values in the data. Standard error measures the uncertainty of an estimate (such as the sample mean) across repeated samples: SE of the mean = SD / √n. SD doesn't shrink with more data; SE does."
quiz:
  - kind: mcq
    prompt: "Which measure is most affected by a single extreme value?"
    options: ["Median", "Mean", "Mode", "IQR"]
    answer: 1
    explanation: "Every value contributes to the mean in proportion to its size."
  - kind: mcq
    prompt: "In a right-skewed distribution (long tail to the right), typically:"
    options: ["Mean < median", "Mean > median", "Mean = median", "There is no median"]
    answer: 1
    explanation: "The tail pulls the mean upward."
  - kind: mcq
    prompt: "The interquartile range is:"
    options: ["Max − min", "Q3 − Q1", "Mean − median", "The 50th percentile"]
    answer: 1
    explanation: "The spread of the middle 50%."
  - kind: numeric
    prompt: "Values 2, 4, 4, 4, 5, 5, 7, 9 have mean 5. What is the population standard deviation?"
    answer: 2
    tolerance: 0.001
    explanation: "Squared deviations sum to 32; 32/8 = 4; √4 = 2."
  - kind: mcq
    prompt: "A common rule flags outliers as values beyond:"
    options: ["Q1 − 1.5×IQR or Q3 + 1.5×IQR", "Mean ± 0.5×SD", "The median", "The mode"]
    answer: 0
    explanation: "Tukey's fences — the whiskers of a box plot."
---

## [overview] Describing data with a few numbers
You cannot read 1,000 numbers. **Descriptive statistics** describe them with a few:

- **Mean:** the average. Add all the numbers and divide by how many there are.
- **Median:** the middle number, when they are sorted.
- **Range:** the biggest minus the smallest.
- **Standard deviation:** how far the numbers usually are from the average.

One very big number can pull the mean up a lot, but it hardly moves the median. That is why salaries are often described with the median.

## [why] Why they matter for analysts

Almost every number you report is a descriptive statistic — average order value, median delivery time, share of customers by segment. Choosing the wrong one misleads: an "average salary" or "average order" can describe nobody if a few extreme values dominate. Knowing spread is equally important: two products with the same average rating can have very different customer experiences.

## [intuition] Centre and spread

Imagine ten friends' commute times: 20, 22, 25, 25, 27, 28, 30, 32, 35 minutes — and one who commutes 180 minutes.
- **Mean** ≈ 42 min — dragged up by one person; describes no one.
- **Median** = 27.5 min — the middle; describes a typical friend.
- **IQR** — the range of the middle half: robust to the 180.
- **Standard deviation** — inflated by the outlier.

Rule of thumb: for skewed data, **median + IQR/percentiles**; for roughly symmetric data, **mean + SD**.

## [technical] Formulas and definitions
### More detail about this topic

**Descriptive statistics** summarise a dataset so humans can understand it:

| Question | Measures |
|---|---|
| What's typical? (**centre**) | mean, median, mode, trimmed mean |
| How varied? (**spread**) | range, IQR, variance, standard deviation, coefficient of variation |
| Where does a value sit? (**position**) | percentiles, quartiles, z-scores |
| What shape? (**distribution**) | skewness, modality, outliers |

Plus **frequency tables** and **proportions** for categorical data. These are the building blocks of every report, dashboard and statistical test.


### Centre
- **Mean**: x̄ = Σxᵢ / n.
- **Median**: middle value of sorted data (average of the two middle values when n is even).
- **Mode**: most frequent value — useful for categories.
- **Trimmed mean**: mean after removing e.g. the top and bottom 5% — a compromise between mean and median.
- **Weighted mean**: Σwᵢxᵢ / Σwᵢ (e.g. average price weighted by quantity).

### Spread
- **Range** = max − min (sensitive to outliers).
- **Variance**: s² = Σ(xᵢ − x̄)² / (n − 1) for a **sample** (n for a whole population).
- **Standard deviation** s = √s² — in the data's units.
- **IQR** = Q3 − Q1 — robust spread.
- **Coefficient of variation** = s / x̄ — spread relative to the mean, comparable across scales.
- **MAD** (median absolute deviation) — a robust alternative to SD.

### Position
- **Percentile** p: the value below which p% of data falls (p50 = median, p90 for "tail" metrics like latency or delivery time).
- **z-score**: z = (x − x̄) / s — how many SDs from the mean.

### Shape
- **Skewness**: right (positive) skew — long right tail, mean > median (income, order values, time-to-event). Left skew — the opposite.
- **Modality**: two peaks may indicate two populations mixed together (e.g. weekday vs weekend).
- **Outliers**: Tukey fences — below Q1 − 1.5·IQR or above Q3 + 1.5·IQR. Investigate before removing.

### Categorical data
Counts, proportions, mode; contingency tables (cross-tabs) for two categories.

### Empirical rule (normal data only)
≈68% within ±1 SD, 95% within ±2 SD, 99.7% within ±3 SD. Don't apply it to skewed data.

::viz[distributions]

## [simple] A simple program to start with

A few numbers can describe a whole list.

```python
import statistics

salaries = [30, 32, 35, 38, 400]

print("Mean:", statistics.mean(salaries))
print("Median:", statistics.median(salaries))
print("Smallest and largest:", min(salaries), max(salaries))
```

```output
Mean: 107
Median: 35
Smallest and largest: 30 400
```

**What it does:** The mean is 107, but nobody earns about 107. One very high salary pulls it up. The median (the middle value, 35) describes a normal worker much better.

## [example] Worked example: describing order values

An online shop's order values are right-skewed: most orders 20–80, a few corporate orders over 1,000. A good summary:

> "The median order is 46 (IQR 33–64); the mean is 80 because of a small number of large corporate orders. 90% of orders are below 91."

These are exactly the numbers produced by the simulated order data in the Python section below.

This tells the reader the typical order, the usual range and the tail, and explains why mean and median differ.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(12)
orders = np.concatenate([rng.lognormal(mean=3.8, sigma=0.5, size=980),     # regular customers
                         rng.uniform(600, 2500, size=20)])                  # a few corporate orders
s = pd.Series(orders.round(2), name="order_value")

q1, q3 = s.quantile([0.25, 0.75])
iqr = q3 - q1
summary = {
    "n": len(s),
    "mean": s.mean(), "median": s.median(),
    "trimmed_mean_5pct": stats.trim_mean(s, 0.05),
    "std": s.std(), "IQR": iqr, "CV": s.std() / s.mean(),
    "p90": s.quantile(0.9), "max": s.max(),
    "skewness": s.skew(),
}
for k, v in summary.items():
    print(f"{k:>18}: {v:,.2f}" if isinstance(v, float) else f"{k:>18}: {v}")

upper_fence = q3 + 1.5 * iqr
outliers = s[s > upper_fence]
print(f"\nTukey upper fence: {upper_fence:.2f} -> {len(outliers)} outliers "
      f"({outliers.sum() / s.sum():.1%} of revenue)")

# z-scores are only meaningful-ish for roughly symmetric data: compare on log scale
z_raw = (s - s.mean()) / s.std()
z_log = (np.log(s) - np.log(s).mean()) / np.log(s).std()
print(f"Share with |z| > 2 -> raw: {(z_raw.abs() > 2).mean():.1%}, log scale: {(z_log.abs() > 2).mean():.1%}")

# Frequency table for a categorical variable
segment = pd.cut(s, bins=[0, 25, 50, 100, 250, np.inf], labels=["<25", "25-50", "50-100", "100-250", "250+"])
table = segment.value_counts().sort_index().to_frame("orders")
table["share_%"] = (100 * table["orders"] / table["orders"].sum()).round(1)
table["revenue_%"] = (100 * s.groupby(segment, observed=False).sum() / s.sum()).round(1)
print("\n", table)
```

The output tells a typical business story: the mean is well above the median, a small number of orders are flagged as outliers yet carry a disproportionate share of revenue, and the frequency table shows that the largest order band is a tiny share of orders but a large share of revenue. That's why "remove outliers" is a business decision: here they're your most valuable customers.

## [mistakes] Common mistakes

- **Reporting only the mean** for skewed data.
- **Mean ± 2 SD intervals** for skewed or bounded data (they can go negative).
- **Deleting outliers automatically** — they may be errors *or* the most important observations.
- **Comparing SDs across very different scales** — use the coefficient of variation.
- **Averages of percentages** without weights.
- **Ignoring the distribution shape** — always plot a histogram or box plot.

## [summary] Summary
- The mean is the average, and the median is the middle.
- If a few values are very big, the median is usually the better choice.
- Also say how spread out the numbers are, not only the average.
