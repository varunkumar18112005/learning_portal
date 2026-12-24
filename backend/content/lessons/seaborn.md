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

## [simple] A simple program to start with

Seaborn draws charts from a table and calculates the averages for you. Here is what it does, step by step, with Matplotlib.

```python
import matplotlib.pyplot as plt
import pandas as pd

bills = pd.DataFrame({"day": ["Sat", "Sat", "Sun", "Sun"], "bill": [100, 200, 300, 400]})

averages = bills.groupby("day")["bill"].mean()
print(averages)

plt.bar(averages.index, averages.values)
plt.title("Average bill")
plt.show()
```

```output
day
Sat    150.0
Sun    350.0
Name: bill, dtype: float64
```

**What it does:** With seaborn, the grouping and the drawing are one line: `sns.barplot(data=bills, x="day", y="bill")`.

## [example] Worked example: EDA for a churn dataset

1. `sns.countplot(data=df, x="churned")` → 8% churn: imbalanced; use stratified splits and PR-AUC.
2. `sns.histplot(data=df, x="tenure_months", hue="churned", stat="density", common_norm=False)` → churners concentrate in the first 6 months.
3. `sns.boxplot(data=df, x="plan", y="monthly_spend", hue="churned")` → churn on the premium plan comes from high spenders.
4. `sns.heatmap(df.corr(numeric_only=True), annot=True, center=0)` → `total_spend` and `tenure` correlate at 0.92: redundant for linear models.
5. `sns.barplot(data=df, x="support_tickets_bin", y="churned")` → churn rate rises steeply with support tickets: a strong feature.

Five lines of plotting, five modelling decisions.

## [python] Programs for seaborn

Seaborn is not available in the browser. To run these on your computer, first install it with `pip install seaborn`.

### Bar chart of averages

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

bills = pd.DataFrame({
    "day": ["Fri", "Fri", "Sat", "Sat", "Sun", "Sun"],
    "bill": [300, 420, 550, 610, 480, 530],
})

sns.barplot(data=bills, x="day", y="bill")
plt.title("Average bill per day")
plt.show()
```

You give seaborn the table and the column names. It works out the averages for you.

### Histogram split by group

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

rng = np.random.default_rng(0)
data = pd.DataFrame({
    "minutes": np.concatenate([rng.normal(25, 5, 200), rng.normal(40, 7, 200)]),
    "delivery": ["express"] * 200 + ["normal"] * 200,
})

sns.histplot(data=data, x="minutes", hue="delivery")
plt.title("Delivery time")
plt.show()
```

`hue` gives each group its own colour.

### Box plot: compare the spread of groups

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

marks = pd.DataFrame({
    "class": ["A"] * 5 + ["B"] * 5,
    "marks": [55, 62, 70, 74, 80, 40, 58, 66, 85, 95],
})

sns.boxplot(data=marks, x="class", y="marks")
plt.title("Marks by class")
plt.show()
```

The line in the box is the middle mark, and the box holds the middle half of the students. Class B is much more spread out.

### Scatter plot with a trend line

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

data = pd.DataFrame({
    "hours": [1, 2, 3, 4, 5, 6, 7],
    "marks": [35, 45, 50, 62, 70, 74, 88],
})

sns.regplot(data=data, x="hours", y="marks")
plt.title("Study time and marks")
plt.show()
```

`regplot` draws the dots and also the straight line that fits them best.

### Heatmap of correlations

```python
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

shop = pd.DataFrame({
    "temperature": [22, 25, 28, 31, 34],
    "ice_cream": [20, 35, 50, 70, 95],
    "soup": [80, 70, 45, 30, 15],
})

sns.heatmap(shop.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("What sells together?")
plt.show()
```

Values near 1 rise together. Values near -1 move in opposite directions.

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
