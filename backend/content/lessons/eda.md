---
slug: eda
summary: Exploratory Data Analysis is the structured investigation of a dataset before modelling — its shape, quality, distributions, relationships, target behaviour and segments. Learn a repeatable EDA checklist that surfaces data problems, leakage, imbalance and promising features, and how to turn findings into modelling decisions.
difficulty: beginner
minutes: 40
prerequisites: [pandas, seaborn, data-cleaning]
visualizations: [distributions]
next: data-visualization
tags: [eda, exploratory data analysis, profiling, distributions, correlation, class imbalance, target analysis]
practice:
  - q: "Write the first five checks you'd run on a new tabular dataset with a binary target."
    solution: "1) df.shape, df.dtypes, df.head() — size and types. 2) df.isna().mean() and disguised missing values. 3) df.duplicated().sum() and key uniqueness. 4) Target balance: y.value_counts(normalize=True), and over time. 5) describe() for numeric ranges plus value_counts() for categoricals to spot impossible values and high cardinality."
  - q: "During EDA you find a feature that predicts the target with 99.5% accuracy. What do you do?"
    solution: "Suspect leakage. Find out when and how the feature is created — is it recorded after the outcome (e.g. 'account_closed_date' for churn), derived from the target, or a proxy of the label process? Check its timestamp against the prediction time. If it isn't available at prediction time, remove it."
  - q: "Average order value rose for every customer segment, but the overall average fell. How is that possible?"
    solution: "Simpson's paradox: the segment mix changed — e.g. many more customers in a low-value segment. Each segment's mean increased, but the weighted overall mean decreased. EDA should always look at segment-level as well as aggregate statistics."
interview:
  - q: "What do you look for in EDA before building a model?"
    a: "Data quality (missingness, duplicates, invalid values, types), the target (distribution, imbalance, label noise, how it's defined and changes over time), univariate distributions (skew, outliers, cardinality), bivariate relationships with the target (which features look predictive, non-linear shapes), relationships among features (redundancy, multicollinearity), segments and time trends (drift, seasonality, Simpson's paradox), and leakage candidates. The output is a list of decisions: cleaning rules, transformations, feature ideas, split strategy and evaluation metric."
  - q: "How does EDA differ for unstructured or LLM data?"
    a: "For text: length distributions (tokens), languages, duplicates and near-duplicates, label distribution, vocabulary and topics (clustering embeddings), PII, toxic content, and reading many random samples. For images: resolution, aspect ratios, class balance, corrupted files, lighting/backgrounds, duplicates across splits. For LLM evaluation and production logs: input categories, conversation lengths, failure types, cost and latency distributions. Manually reading samples is essential in all cases."
quiz:
  - kind: mcq
    prompt: "The first thing to check about a classification target is usually:"
    options: ["Its correlation with IDs", "Its class balance (and how it's defined)", "Its font", "Its scaling"]
    answer: 1
    explanation: "Imbalance changes the metrics and the split strategy."
  - kind: mcq
    prompt: "Spearman correlation is preferred over Pearson when:"
    options: ["Relationships are linear and normal", "Relationships are monotonic but non-linear, or there are outliers", "Data is categorical nominal", "Never"]
    answer: 1
    explanation: "It correlates ranks."
  - kind: mcq
    prompt: "A trend that reverses when data is split into groups is called:"
    options: ["Overfitting", "Simpson's paradox", "Data drift", "Regularisation"]
    answer: 1
    explanation: "Always look at segments."
  - kind: mcq
    prompt: "Reading random raw examples during EDA is:"
    options: ["A waste of time", "Essential — it reveals problems summary statistics hide", "Only for images", "Only after modelling"]
    answer: 1
    explanation: "Especially for text and labels."
---

## [overview] What is EDA?

**Exploratory Data Analysis (EDA)** is investigating a dataset with summary statistics, plots and raw samples to understand it before modelling. A practical checklist:

1. **Shape and types** — rows, columns, dtypes, keys, time range.
2. **Quality** — missingness, duplicates, invalid values, disguised placeholders.
3. **Target** — definition, distribution, imbalance, trend over time, label noise.
4. **Univariate** — distributions, skew, outliers, cardinality of categoricals.
5. **Bivariate with the target** — which features relate to it and how (linear? monotonic? thresholds?).
6. **Feature–feature** — correlations, redundancy, multicollinearity.
7. **Segments and time** — behaviour by group, drift, seasonality, Simpson's paradox.
8. **Leakage hunt** — features that are too predictive or recorded after the outcome.
9. **Raw samples** — read actual rows, texts, images.
10. **Decisions** — cleaning rules, features, split strategy, metric, baseline.

## [why] Why this matters for AI engineers

- **Problems found before modelling are cheap; problems found in production are expensive.**
- EDA determines **the split strategy** (time-based? grouped?), **the metric** (imbalance → PR-AUC), and **preprocessing**.
- It generates **feature ideas** and reveals **leakage**.
- It sets **expectations**: if the target barely relates to any feature, no model will work miracles.
- For LLM apps, exploring real user inputs and failure cases shapes prompts, retrieval and evaluation sets.

## [intuition] The intuition

EDA is a detective's first walk through the crime scene: look at everything before forming a theory. Note what's there, what's missing, what doesn't fit, and what looks suspiciously convenient. Jumping straight to modelling is like naming a suspect before entering the room.

## [technical] How it works

### Quick profile

```pysnippet
df.shape
df.dtypes
df.head()
df.describe(include="all").T
df.isna().mean().sort_values(ascending=False).head(20)
df.nunique().sort_values()
df.duplicated(subset=key_cols).sum()
y.value_counts(normalize=True)
```

Automated profilers (ydata-profiling, sweetviz) give a fast overview; still do targeted analysis.

### Univariate

Numeric: histogram/KDE, boxplot, skewness, percentiles (1, 5, 50, 95, 99). Categorical: value counts, rare levels, cardinality. Dates: range, gaps, events per day.

### Target relationships

| Feature type | Classification target | Regression target |
|---|---|---|
| numeric | distributions per class; target rate by quantile bin | scatter + smoothed trend; binned means |
| categorical | target rate per category (with counts) | box/violin per category |

Rank features by a quick univariate metric (mutual information or single-feature AUC) as a sanity check and leakage detector.

### Correlations

Pearson (linear), Spearman (monotonic, robust), Cramér's V (categorical–categorical), correlation ratio η (categorical–numeric). Heatmaps reveal redundant groups.

### Time and segments

Plot the target rate and key features over time (drift, seasonality, pipeline changes). Compare segments (country, device, channel); check whether aggregate trends hold within segments (Simpson's paradox).

### Leakage signals

- Single-feature AUC near 1.
- Features with timestamps after the prediction time.
- IDs or row order that predict the target (data sorted by label).
- Duplicates across intended train/test boundaries.

### Output: an EDA summary

Document findings as decisions: "drop 2% duplicate rows; log-transform income; target rate drifted from 6% to 9% → time-based split; `refund_amount` is leaky → remove; PR-AUC as the main metric".

## [simple] A simple program to start with

Look at your data before you do anything else.

```python
import pandas as pd

sales = pd.DataFrame({
    "city": ["Delhi", "Delhi", "Pune", "Pune", "Pune"],
    "amount": [100, 200, 50, 70, 60],
})
print("Rows:", len(sales))
print("Smallest and largest:", sales["amount"].min(), sales["amount"].max())
print(sales.groupby("city")["amount"].mean())
```

```output
Rows: 5
Smallest and largest: 50 200
city
Delhi    150.0
Pune      60.0
Name: amount, dtype: float64
```

**What it does:** Three simple questions: how much data is there, what is the range, and how do the groups differ? Delhi has bigger sales on average.

## [example] Worked example: Simpson's paradox in EDA

| Segment | 2023 customers | 2023 avg order | 2024 customers | 2024 avg order |
|---|---|---|---|---|
| Enterprise | 800 | $500 | 900 | $520 |
| Small business | 200 | $100 | 2,100 | $110 |
| **Overall** | 1,000 | **$420** | 3,000 | **$233** |

Both segments' averages rose, but the overall average fell by 45% because the mix shifted toward small businesses. A model or dashboard built on the aggregate alone would draw the wrong conclusion; EDA by segment reveals the truth.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
n = 5000
df = pd.DataFrame({
    "signup": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 540, n), unit="D"),
    "plan": rng.choice(["basic", "standard", "premium"], n, p=[0.55, 0.3, 0.15]),
    "country": rng.choice(["DE", "FR", "US", "IN", "BR"], n),
    "tenure_m": rng.gamma(2, 8, n).round(1),
    "monthly_spend": rng.lognormal(3.3, 0.6, n).round(2),
    "tickets": rng.poisson(1.0, n),
})
logit = -2.2 - 0.05 * df.tenure_m + 0.5 * df.tickets + 0.4 * (df.plan == "basic") + 0.004 * (df.signup - df.signup.min()).dt.days / 10
df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df["account_closed"] = np.where(df.churned == 1, rng.random(n) < 0.97, rng.random(n) < 0.01).astype(int)   # leaky!
df.loc[rng.random(n) < 0.04, "monthly_spend"] = np.nan
df.loc[rng.random(n) < 0.01, "tenure_m"] = -1          # disguised invalid values
df = pd.concat([df, df.sample(40, random_state=0)])     # duplicates

print("1. shape", df.shape, "| time range", df.signup.min().date(), "->", df.signup.max().date())
print("2. missing:", df.isna().mean()[df.isna().mean() > 0].round(3).to_dict(), "| duplicates:", df.duplicated().sum(),
      "| invalid tenure:", (df.tenure_m < 0).sum())
df = df.drop_duplicates()
df.loc[df.tenure_m < 0, "tenure_m"] = np.nan
print(f"3. churn rate {df.churned.mean():.3f}")
print("   churn by signup quarter:", df.groupby(df.signup.dt.to_period("Q")).churned.mean().round(3).to_dict())
print("4. skew:", df[["tenure_m", "monthly_spend", "tickets"]].skew().round(2).to_dict())

# 5. Relationship with the target: rate by category and by quantile bin
print("5. churn by plan:\n", df.groupby("plan").churned.agg(["mean", "size"]).round(3))
print("   churn by tenure quintile:", df.groupby(pd.qcut(df.tenure_m, 5), observed=True).churned.mean().round(3).tolist())

# 6. Single-feature AUC as a quick predictive signal and leakage detector
for col in ["tenure_m", "monthly_spend", "tickets", "account_closed"]:
    ok = df[col].notna()
    auc = roc_auc_score(df.churned[ok], df[col][ok])
    print(f"   single-feature AUC {col:15s} {max(auc, 1 - auc):.3f}" + ("   <- suspicious: leakage?" if max(auc, 1 - auc) > 0.95 else ""))

# 7. Correlations: Pearson vs Spearman
num = df[["tenure_m", "monthly_spend", "tickets", "churned"]]
print("7. Pearson vs Spearman (tenure, churned):", round(num.corr().loc["tenure_m", "churned"], 3), round(num.corr("spearman").loc["tenure_m", "churned"], 3))

# 8. Simpson's paradox from the worked example
seg = pd.DataFrame({"year": [2023, 2023, 2024, 2024], "segment": ["enterprise", "small", "enterprise", "small"],
                    "customers": [800, 200, 900, 2100], "avg_order": [500, 100, 520, 110]})
overall = seg.assign(rev=seg.customers * seg.avg_order).groupby("year").apply(lambda g: g.rev.sum() / g.customers.sum(), include_groups=False)
print("8. per-segment avg order:\n", seg.pivot(index="segment", columns="year", values="avg_order"), "\n   overall:", overall.round(0).to_dict())

# 9. Always read raw rows
print("9. random sample:\n", df.sample(3, random_state=1))
```

## [mistakes] Common mistakes

- **Skipping EDA** and discovering data problems after deployment.
- **Only looking at aggregates**, missing segment effects and Simpson's paradox.
- **Never reading raw examples** (texts, images, rows).
- **Ignoring time**: drift and pipeline changes show up only in time plots.
- **Treating "too good" features as wins** instead of investigating leakage.
- **EDA on the test set** that influences modelling decisions — explore the training portion.
- **No written conclusions** — EDA should end in decisions.

## [summary] Key takeaways

- EDA is a structured investigation: shape, quality, target, distributions, relationships, segments, time, leakage, raw samples.
- It drives decisions on cleaning, features, splits, metrics and baselines.
- Look at segments and over time, not only aggregates.
- Suspiciously predictive features are leakage until proven otherwise.
