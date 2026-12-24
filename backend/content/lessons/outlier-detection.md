---
slug: outlier-detection
summary: Outliers can be errors to fix, rare events to model, or exactly what you're looking for (fraud, failures). Learn univariate rules (z-score, IQR, MAD), multivariate methods (Mahalanobis distance, Isolation Forest, Local Outlier Factor), and how to decide whether to remove, cap, transform or keep outliers.
difficulty: intermediate
minutes: 40
prerequisites: [normal-distribution, data-cleaning]
visualizations: [distributions]
next: feature-engineering
tags: [outliers, iqr, z-score, mad, isolation forest, lof, mahalanobis, winsorizing, robust statistics]
practice:
  - q: "Data: 10, 12, 12, 13, 14, 15, 16, 18, 95. Find outliers with the IQR rule (Q1 = 12, Q3 = 16)."
    solution: "IQR = 16 − 12 = 4. Fences: Q1 − 1.5·IQR = 6 and Q3 + 1.5·IQR = 22. Only 95 lies outside, so it's flagged."
  - q: "Why can the z-score rule fail to detect outliers in small samples with an extreme value?"
    solution: "The extreme value inflates both the mean and especially the standard deviation it's measured against (masking), so its own z-score shrinks. With n points, the maximum possible |z| is (n−1)/√n — for n = 9 that's 2.67, so a |z| > 3 rule can never fire. Use robust statistics (median and MAD) instead."
  - q: "A transaction amount of $48,000 appears in a dataset where the 99th percentile is $900. List questions to ask before removing it."
    solution: "Is it an error (unit/cents bug, test transaction, duplicate)? Is it a legitimate rare event (business purchase)? Is it what we want to detect (fraud)? How will the model see such values in production? If legitimate, keep it and use robust methods (log transform, capping for linear models, tree models, robust loss); if an error, fix or set to missing; never delete targets like fraud."
interview:
  - q: "How do you handle outliers in features versus in the target?"
    a: "In features: decide if they're errors (fix/set missing) or real; for real ones, use log/power transforms, winsorising (cap at percentiles fitted on train), robust scalers, or models insensitive to scale (trees). In the target (regression): extreme targets heavily influence squared-error models — consider log-transforming the target, robust losses (Huber, quantile/MAE), or modelling extremes separately; never drop high-value targets in the test set to make metrics look better. Report metrics by segment so outliers' effects are visible."
  - q: "How does Isolation Forest work?"
    a: "It builds many random trees that repeatedly pick a random feature and a random split value between its min and max. Anomalies are few and different, so they get isolated in fewer splits — shorter average path length from root to leaf. The anomaly score is based on the average path length normalised by the expected path length for n points. It's fast (sub-sampling), works in high dimensions, needs no distance metric, and the contamination parameter sets the score threshold."
quiz:
  - kind: mcq
    prompt: "Which statistic is most robust to outliers?"
    options: ["Mean", "Standard deviation", "Median", "Range"]
    answer: 2
    explanation: "Up to 50% of points can be corrupted before the median breaks down."
  - kind: numeric
    prompt: "Q1 = 20, Q3 = 30. What is the upper IQR fence (Q3 + 1.5·IQR)?"
    answer: 45
    tolerance: 0
    explanation: "IQR = 10; 30 + 15 = 45."
  - kind: mcq
    prompt: "A point with normal values on each feature separately but an unusual combination (e.g. height 150 cm, weight 120 kg) is best caught by:"
    options: ["Univariate z-scores", "Multivariate methods like Mahalanobis distance or Isolation Forest", "Sorting", "Counting"]
    answer: 1
    explanation: "Contextual/multivariate outliers need joint analysis."
  - kind: mcq
    prompt: "Winsorising means:"
    options: ["Deleting outliers", "Capping values at chosen percentiles", "Log transforming", "Standardising"]
    answer: 1
    explanation: "e.g. clip to the 1st and 99th percentiles of the training data."
  - kind: mcq
    prompt: "In fraud detection, outliers should usually be:"
    options: ["Removed from training", "Kept — they may be the signal you're detecting", "Replaced with the mean", "Ignored in evaluation"]
    answer: 1
    explanation: "Don't delete the phenomenon you're modelling."
---

## [overview] What are outliers?

An **outlier** is an observation that differs markedly from the rest. It can be:

- an **error** (typo, unit bug, sensor glitch, test transaction) — fix or set missing;
- a **legitimate rare value** (a billionaire's income, a viral post) — keep, but handle robustly;
- **the signal itself** (fraud, intrusion, machine failure) — the target of anomaly detection.

Types:

| Type | Description | Example |
|---|---|---|
| Univariate (global) | extreme in one feature | age = 140 |
| Multivariate | normal individually, unusual combination | 150 cm and 120 kg |
| Contextual | unusual for its context | 30 °C in January in Oslo |
| Collective | a group of points unusual together | a burst of logins from one IP |

## [why] Why this matters for AI engineers

- **Squared-error models and statistics are dominated by outliers**: a single extreme point can move a regression line or a mean dramatically.
- **Scaling** (StandardScaler, MinMaxScaler) is distorted by outliers.
- **Errors masquerading as outliers** teach models false patterns.
- **Anomaly detection** is a product in itself: fraud, monitoring, quality control, security, data validation, and detecting out-of-distribution inputs to ML models.

## [intuition] The intuition

In a class photo, the teacher standing at the back is an "outlier" in height — legitimate, just different. A photo-editing glitch that makes one student 5 metres tall is an error. A stranger who isn't in the class at all is what security wants to spot. Same statistical oddness, three different actions. Statistics flag the unusual; domain knowledge decides what it means.

## [technical] How it works

### Univariate rules

- **Z-score**: $z = (x - \bar{x})/s$; flag $|z| > 3$. Assumes roughly normal data; the mean and SD are themselves distorted by outliers (masking).
- **Robust z-score (MAD)**: $z^* = 0.6745\,(x - \text{median}) / \text{MAD}$, with $\text{MAD} = \text{median}(|x - \text{median}|)$; flag $|z^*| > 3.5$.
- **IQR rule (Tukey's fences)**: flag $x < Q_1 - 1.5\,\text{IQR}$ or $x > Q_3 + 1.5\,\text{IQR}$ (3·IQR for "extreme"). The boxplot whiskers use this rule.
- **Percentiles**: flag beyond the 0.5th/99.5th percentiles; domain thresholds (valid ranges).
- For skewed data, apply rules on a log scale.

### Multivariate methods

| Method | Idea | Notes |
|---|---|---|
| Mahalanobis distance | distance from the mean accounting for covariance | assumes elliptical data; use robust covariance (MinCovDet) |
| Isolation Forest | anomalies are isolated by fewer random splits | fast, scalable, high-dimensional |
| Local Outlier Factor (LOF) | density lower than neighbours' | finds local outliers in clusters of different density |
| One-Class SVM | boundary around normal data | sensitive to scaling and parameters |
| DBSCAN | points not in any dense cluster are noise | also a clustering method |
| Autoencoders | high reconstruction error = anomaly | images, sequences, high-dimensional data |
| Model residuals | large prediction error | contextual outliers in time series/regression |

### What to do with outliers

| Action | When |
|---|---|
| Correct | the true value is recoverable (unit error) |
| Set missing (+ flag) | invalid and not recoverable |
| Remove | clearly not part of the population (test data, bots) |
| Cap / winsorise | real but extreme feature values for sensitive models (fit caps on train) |
| Transform | skewed distributions: log, Box-Cox, ranks |
| Robust methods | median, RobustScaler, Huber/quantile loss, tree models |
| Keep and model | rare events of interest; anomaly detection |

Never remove outliers from the test set to improve metrics: production will contain them.

## [simple] A simple program to start with

An outlier is a value that is far away from the others.

```python
import pandas as pd

salaries = pd.Series([30, 32, 35, 31, 33, 34, 500])

low = salaries.quantile(0.25)
high = salaries.quantile(0.75)
gap = high - low

outliers = salaries[salaries > high + 1.5 * gap]
print("Outliers:", outliers.tolist())
print("Average with it:", round(salaries.mean(), 1))
print("Average without it:", salaries.drop(outliers.index).mean())
```

```output
Outliers: [500]
Average with it: 99.3
Average without it: 32.5
```

**What it does:** Half of the values lie between `low` and `high`. Anything far above that range is an outlier. One strange value changed the average from 32.5 to 99.3.

## [example] Worked example: the IQR rule and a sensor dataset

Temperature readings (°C) from a machine: 61, 63, 62, 64, 65, 63, 62, 210, 64, 63, 66, 62.

- Q1 = 62, Q3 ≈ 64.25 → IQR ≈ 2.25; fences ≈ 58.6 and 67.6 → **210 flagged**. The maintenance log shows a sensor reset at that time: an error → set missing.
- With the z-score rule: mean ≈ 75.4, SD ≈ 42.4 → z(210) ≈ 3.2, only barely flagged, because the outlier inflated the mean and SD it's measured against (masking). With 9 readings it couldn't be flagged at all (the maximum possible |z| would be 2.67).
- Later a reading of 69 °C appears during a heavy load — beyond the fence but physically plausible. Kept, and a multivariate model (temperature vs load) shows it's normal *given the load*: a contextual check prevents a false alarm.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

def iqr_outliers(x, k=1.5):
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    return (x < q1 - k * iqr) | (x > q3 + k * iqr), (q1 - k * iqr, q3 + k * iqr)

def z_outliers(x, t=3.0):
    return np.abs((x - x.mean()) / x.std(ddof=1)) > t

def mad_outliers(x, t=3.5):
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    return np.abs(0.6745 * (x - med) / mad) > t

temps = np.array([61, 63, 62, 64, 65, 63, 62, 210, 64, 63, 66, 62], dtype=float)
flag, fences = iqr_outliers(temps)
print("IQR fences", fences, "-> flagged", temps[flag])
z = (temps - temps.mean()) / temps.std(ddof=1)
print(f"z-score of 210: {z[7]:.2f} (mean {temps.mean():.1f}, sd {temps.std(ddof=1):.1f}) -> flagged by |z|>3: {temps[z_outliers(temps)]}")
print("MAD rule flags:", temps[mad_outliers(temps)])

# Masking: in small samples the z-score rule can never fire
small = np.array([10, 12, 12, 13, 14, 15, 16, 18, 95], dtype=float)
n = len(small)
print(f"\nn={n}: max possible |z| = {(n - 1) / np.sqrt(n):.2f}; z of 95 = {((95 - small.mean()) / small.std(ddof=1)):.2f}")
print("IQR flags:", small[iqr_outliers(small)[0]], "| MAD flags:", small[mad_outliers(small)])

# Effect of one outlier on statistics and on a regression fit
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 50)
yv = 2 * x + 1 + rng.normal(0, 1, 50)
x_o, y_o = np.append(x, 9.5), np.append(yv, -60)
print(f"\nslope without outlier {np.polyfit(x, yv, 1)[0]:.2f}, with one outlier {np.polyfit(x_o, y_o, 1)[0]:.2f}")
print(f"mean {y_o.mean():.2f} vs median {np.median(y_o):.2f}")

# Multivariate outliers: normal individually, unusual together (height vs weight)
height = rng.normal(170, 10, 500)
weight = 0.9 * height - 85 + rng.normal(0, 6, 500)
X = np.column_stack([height, weight])
X = np.vstack([X, [[150, 105], [195, 60]]])          # unusual combinations
print("\nunivariate IQR flags on the two planted points:",
      iqr_outliers(X[:, 0])[0][-2:].tolist(), iqr_outliers(X[:, 1])[0][-2:].tolist())
mcd = MinCovDet(random_state=0).fit(X)
d2 = mcd.mahalanobis(X)
print("robust Mahalanobis d² of planted points:", d2[-2:].round(1), "| 99th pct of the rest:", np.percentile(d2[:-2], 99).round(1))

iso = IsolationForest(contamination=0.01, random_state=0).fit(X)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.01)
lof_labels = lof.fit_predict(X)
print("Isolation Forest flags planted points:", (iso.predict(X)[-2:] == -1).tolist())
print("LOF flags planted points:", (lof_labels[-2:] == -1).tolist())

# Winsorising with caps learned on training data
train = rng.lognormal(3, 1, 1000)
lo, hi = np.percentile(train, [1, 99])
new = np.array([0.5, 20, 400, 5000])
print(f"\ncaps from train [{lo:.1f}, {hi:.1f}] -> new values capped:", np.clip(new, lo, hi).round(1))
```

## [mistakes] Common mistakes

- **Automatically deleting all statistical outliers** — removing the rare events you care about.
- **Z-scores on skewed or small samples** (masking); prefer IQR/MAD or log scales.
- **Univariate checks only**, missing unusual combinations.
- **Removing outliers from the test set** to improve reported metrics.
- **Computing caps or detectors on all data** before splitting (leakage).
- **No domain review**: statistics can't tell an error from a legitimate extreme.

## [summary] Key takeaways

- Outliers can be errors, legitimate extremes, or the signal itself — domain knowledge decides.
- Univariate: z-score (fragile), robust MAD z-score, IQR fences; use log scales for skewed data.
- Multivariate: robust Mahalanobis distance, Isolation Forest, LOF, autoencoders.
- Handle by correcting, setting missing, capping, transforming, using robust models — or keeping and modelling them.
