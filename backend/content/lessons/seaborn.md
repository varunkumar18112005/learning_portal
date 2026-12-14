---
slug: seaborn
summary: Seaborn makes statistical plots from pandas DataFrames in one line — distributions, relationships, categorical comparisons, correlation heatmaps and pair plots — with sensible defaults. It is the fastest route from a dataset to insight during EDA.
difficulty: beginner
minutes: 30
prerequisites: [matplotlib, pandas]
visualizations: []
next: plotly
tags: [seaborn, visualization, eda, histplot, boxplot, heatmap, pairplot, statistical plots]
practice:
  - q: "Plot the distribution of 'price' separately for each 'category' as overlapping density curves."
    solution: "sns.kdeplot(data=df, x='price', hue='category', common_norm=False) — common_norm=False normalises each group separately so small groups are visible. sns.histplot(..., hue='category', stat='density', element='step') is an alternative."
  - q: "Show a correlation heatmap of the numeric columns of df with values annotated and a diverging colour map centred at 0."
    solution: "corr = df.select_dtypes('number').corr()\nsns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0)"
  - q: "Which seaborn function would you use to compare model accuracy across 5 random seeds for 3 different models?"
    solution: "A categorical plot of a long-format DataFrame with columns model, seed, accuracy: sns.boxplot or sns.stripplot(data=df, x='model', y='accuracy'), or sns.barplot (shows the mean with a confidence interval). Plotting individual seeds (strip/swarm) shows the spread honestly."
interview:
  - q: "How does seaborn differ from matplotlib?"
    a: "Seaborn is a high-level layer on top of matplotlib designed for statistical graphics from tidy DataFrames: you pass data=df and column names for x, y, hue, col/row, and it handles grouping, aggregation, confidence intervals, legends and styling. Matplotlib is lower-level and fully flexible. Seaborn returns matplotlib Axes (or a FacetGrid), so you can customise with matplotlib afterwards."
  - q: "What is 'tidy' (long-format) data and why does seaborn want it?"
    a: "Tidy data has one row per observation and one column per variable (e.g. columns model, seed, metric, value) rather than wide tables with a column per model. Seaborn maps columns to visual roles (x, y, hue, col), so long format lets one call split and colour by any variable. pandas' melt converts wide to long."
quiz:
  - kind: mcq
    prompt: "Which seaborn function shows pairwise relationships between all numeric columns?"
    options: ["heatmap", "pairplot", "lineplot", "countplot"]
    answer: 1
    explanation: "A grid of scatter plots with distributions on the diagonal."
  - kind: mcq
    prompt: "The hue parameter:"
    options: ["Sets the figure size", "Colours elements by a categorical (or numeric) column", "Changes the plot type", "Sets the title"]
    answer: 1
    explanation: "Groups by another variable via colour."
  - kind: mcq
    prompt: "sns.countplot(data=df, x='label') is a quick way to check:"
    options: ["Correlations", "Class balance", "Missing values", "Model accuracy"]
    answer: 1
    explanation: "Counts per category."
  - kind: mcq
    prompt: "A boxplot's box spans:"
    options: ["Minimum to maximum", "Mean ± standard deviation", "The interquartile range (25th–75th percentile)", "The 95% confidence interval"]
    answer: 2
    explanation: "The line inside is the median; whiskers extend to 1.5×IQR."
---

## [overview] What is seaborn?

**Seaborn** is a statistical visualisation library built on Matplotlib. You give it a pandas DataFrame and column names; it handles grouping, aggregation, colouring, legends and attractive defaults.

```pysnippet
import seaborn as sns
sns.histplot(data=df, x="age", hue="churned", kde=True)
sns.boxplot(data=df, x="plan", y="monthly_spend")
sns.heatmap(df.select_dtypes("number").corr(), annot=True, cmap="RdBu_r", center=0)
```

Plot families:

| Family | Functions | Shows |
|---|---|---|
| Distributions | `histplot`, `kdeplot`, `ecdfplot`, `displot` | shape, spread, skew |
| Relationships | `scatterplot`, `lineplot`, `regplot`, `relplot` | how variables move together |
| Categorical | `boxplot`, `violinplot`, `stripplot`, `barplot`, `countplot`, `catplot` | comparisons across groups |
| Matrices | `heatmap`, `clustermap` | correlations, confusion matrices |
| Multi-plot grids | `pairplot`, `jointplot`, `FacetGrid` | many variables at once |

## [why] Why this matters for AI engineers

- **EDA speed**: answer "how does the target vary with each feature?" in a line per plot.
- **Class balance, missingness, outliers and correlations** — the standard pre-modelling checks.
- **Comparing experiments**: metric distributions across seeds, models or hyperparameters with error bars.
- **Error analysis**: performance by segment (`barplot` of accuracy by language, device, data source).

## [intuition] The intuition

Matplotlib is a box of drawing tools; seaborn is a set of ready-made chart templates for statistics. You say *what* to compare ("spend by plan, coloured by churn") and it figures out *how* to draw it, including the averaging and confidence intervals you'd otherwise compute yourself.

## [technical] How it works

### The data → aesthetics mapping

Every function takes `data=` plus column names mapped to roles:

- `x`, `y`: positions.
- `hue`: colour by a variable.
- `size`, `style`: marker size/shape.
- `col`, `row` (figure-level functions): small multiples.

### Axes-level vs figure-level functions

- **Axes-level** (`histplot`, `boxplot`, `scatterplot`, `heatmap`) draw onto one Matplotlib `Axes` (`ax=` argument) — combine them in your own subplots.
- **Figure-level** (`displot`, `relplot`, `catplot`, `pairplot`) create their own figure (a `FacetGrid`), handy for faceting with `col=`/`row=`.

### Statistical estimation

`barplot` and `lineplot` aggregate (mean by default) and draw **confidence intervals** via bootstrapping (`errorbar=("ci", 95)`; or `"sd"`, `"se"`, `"pi"`). Always know what the bars and bands represent.

### Distribution options

`histplot(stat="density", common_norm=False, element="step", log_scale=True)`; `kdeplot(bw_adjust=...)` controls smoothing; `ecdfplot` avoids binning choices entirely.

### Styling

`sns.set_theme(style="whitegrid", context="notebook")`, `palette="colorblind"`. Customise further via the returned Matplotlib axes: `ax.set(...)`.

### Long-format data

Use `df.melt(id_vars=[...], var_name="metric", value_name="value")` to convert wide experiment tables to the tidy format seaborn expects.

## [example] Worked example: EDA for a churn dataset

1. `sns.countplot(data=df, x="churned")` → 8% churn: imbalanced; use stratified splits and PR-AUC.
2. `sns.histplot(data=df, x="tenure_months", hue="churned", stat="density", common_norm=False)` → churners concentrate in the first 6 months.
3. `sns.boxplot(data=df, x="plan", y="monthly_spend", hue="churned")` → churn on the premium plan comes from high spenders.
4. `sns.heatmap(df.corr(numeric_only=True), annot=True, center=0)` → `total_spend` and `tenure` correlate at 0.92: redundant for linear models.
5. `sns.barplot(data=df, x="support_tickets_bin", y="churned")` → churn rate rises steeply with support tickets: a strong feature.

Five lines of plotting, five modelling decisions.

## [python] In code

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

rng = np.random.default_rng(0)
n = 1500
df = pd.DataFrame({
    "tenure_months": rng.gamma(2.0, 10.0, n).round(),
    "plan": rng.choice(["basic", "standard", "premium"], n, p=[0.5, 0.35, 0.15]),
    "support_tickets": rng.poisson(1.2, n),
})
df["monthly_spend"] = (df["plan"].map({"basic": 15, "standard": 35, "premium": 70}) + rng.normal(0, 6, n)).round(2)
logit = -1.5 - 0.06 * df["tenure_months"] + 0.5 * df["support_tickets"] + 0.01 * df["monthly_spend"]
df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

sns.set_theme(style="whitegrid", palette="colorblind")
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.countplot(data=df, x="churned", ax=axes[0, 0]).set_title(f"Class balance ({df.churned.mean():.0%} churn)")
sns.histplot(data=df, x="tenure_months", hue="churned", stat="density", common_norm=False, element="step", ax=axes[0, 1])
axes[0, 1].set_title("Tenure by churn")
sns.boxplot(data=df, x="plan", y="monthly_spend", hue="churned", order=["basic", "standard", "premium"], ax=axes[1, 0])
axes[1, 0].set_title("Spend by plan and churn")
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, ax=axes[1, 1])
axes[1, 1].set_title("Correlations")
fig.tight_layout()
plt.show()

# Churn rate by number of support tickets, with bootstrap 95% CIs
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(data=df.assign(tickets=df.support_tickets.clip(upper=4)), x="tickets", y="churned", errorbar=("ci", 95), ax=ax)
ax.set(xlabel="support tickets (4 = 4+)", ylabel="churn rate", title="Churn rate vs support tickets")
plt.show()

# Comparing models across seeds: long-format data + stripplot over boxplot
runs = pd.DataFrame([(m, s, acc + rng.normal(0, 0.01)) for m, acc in [("logreg", 0.81), ("rf", 0.84), ("gbm", 0.85)] for s in range(5)],
                    columns=["model", "seed", "accuracy"])
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=runs, x="model", y="accuracy", color="lightgray", ax=ax)
sns.stripplot(data=runs, x="model", y="accuracy", size=7, ax=ax)
ax.set_title("Accuracy across 5 seeds")
plt.show()
print(runs.groupby("model")["accuracy"].agg(["mean", "std"]).round(3))
```

## [mistakes] Common mistakes

- **Not knowing what error bars mean** (CI vs SD vs SE) when reading `barplot`/`lineplot`.
- **Bar charts of means hiding distributions** — add strip/box plots.
- **`common_norm=True` (the default)** making small groups' histograms look flat.
- **Wide-format data** that forces repetitive plotting code; melt to long format.
- **Pair plots on dozens of columns** (unreadable and slow) — select a few key features.
- **Correlation heatmaps on categorical codes** treated as numbers.

## [summary] Key takeaways

- Seaborn maps DataFrame columns to plot roles (`x`, `y`, `hue`, `col`) with statistical defaults.
- Families: distributions, relationships, categorical comparisons, matrices, multi-plot grids.
- It returns Matplotlib objects for further customisation.
- Ideal for EDA, experiment comparison and segment-level error analysis.
