---
slug: data-visualization
summary: Choosing the right chart is choosing what question it answers. Learn which chart fits comparisons, distributions, relationships, compositions and trends; the perception principles that make charts honest and readable; and the visualizations that matter most for ML — learning curves, residuals, calibration and error analysis.
difficulty: beginner
minutes: 35
prerequisites: [matplotlib, eda]
visualizations: []
next: encoding
tags: [data visualization, chart selection, perception, honest charts, dashboards, ml diagnostics, color]
practice:
  - q: "Which chart would you use for: (a) model accuracy across 6 models, (b) distribution of response latency, (c) daily active users over a year, (d) relationship between ad spend and revenue, (e) share of traffic by device (3 devices)?"
    solution: "(a) horizontal bar chart sorted by value (dot plot with error bars if from CV), (b) histogram or ECDF, log x-axis if long-tailed, plus percentile markers (p50/p95/p99), (c) line chart, maybe with a 7-day rolling average, (d) scatter plot with a trend line, (e) a single stacked bar or simple bar chart (a pie chart is acceptable for 2–3 parts, but bars compare more precisely)."
  - q: "A dashboard shows a bar chart of churn rate where the y-axis starts at 9% and ends at 10%, making a 0.3-point difference look huge. What's the problem and fix?"
    solution: "Bar length encodes value, so truncating the axis exaggerates differences and misleads. Start bar charts at zero; if the small difference matters, show it explicitly (annotate values, use a dot plot with a non-zero axis clearly labelled, or plot the difference with confidence intervals)."
  - q: "Why plot residuals versus predictions for a regression model?"
    solution: "Patterns in residuals reveal model problems hidden by a single metric: curvature (missing non-linearity), funnel shapes (heteroscedasticity — error grows with prediction, suggesting a log target), clusters (missing categorical features), and outliers. Ideally residuals look like structureless noise around zero."
interview:
  - q: "What makes a good visualization?"
    a: "It answers a specific question for a specific audience; uses the most accurately perceived encoding for the key comparison (position on a common scale > length > angle/area > colour intensity); has labelled axes with units, a clear title stating the takeaway, and honest scales (zero baseline for bars, consistent axes across panels); minimises clutter; uses colour purposefully and accessibly; shows uncertainty when relevant; and directly labels series instead of relying on distant legends."
  - q: "Which plots do you use to communicate model performance to non-technical stakeholders?"
    a: "Business-framed plots: precision/recall at chosen thresholds expressed as counts ('of 1,000 flagged transactions, 820 are fraud'), lift or gain charts (how many positives are captured in the top 10%), cost-benefit curves vs threshold, before/after comparisons against the current process, performance by important segments, and example predictions. Avoid jargon-heavy ROC curves unless the audience knows them."
quiz:
  - kind: mcq
    prompt: "Which visual encoding is perceived most accurately for comparing quantities?"
    options: ["Colour hue", "Area", "Position along a common scale", "Angle"]
    answer: 2
    explanation: "That's why bar and dot plots beat pies and bubbles."
  - kind: mcq
    prompt: "For a long-tailed latency distribution, a good choice is:"
    options: ["Pie chart", "Histogram/ECDF with a log axis and percentile markers", "3-D bar chart", "Mean only"]
    answer: 1
    explanation: "p95/p99 matter more than the mean."
  - kind: mcq
    prompt: "Bar charts should generally:"
    options: ["Start at zero", "Start at the minimum value", "Use 3-D effects", "Use random colours"]
    answer: 0
    explanation: "Bar length encodes the value."
  - kind: mcq
    prompt: "A reliability (calibration) diagram plots:"
    options: ["Loss per epoch", "Predicted probability vs observed frequency", "Feature importance", "Residuals vs features"]
    answer: 1
    explanation: "A calibrated model lies on the diagonal."
---

## [overview] What is data visualization?

**Data visualization** maps data to visual properties (position, length, colour, shape) so people can see patterns, compare values and communicate findings. The key decision: **what question does this chart answer?**

| Question | Chart |
|---|---|
| Compare categories | bar chart (sorted), dot plot |
| Distribution of one variable | histogram, KDE, boxplot, violin, ECDF |
| Compare distributions across groups | boxplots, violins, overlapping KDEs, small multiples |
| Relationship between two numerics | scatter (+ trend line), hexbin for many points |
| Trend over time | line chart |
| Part of a whole | stacked bar; pie only for 2–3 parts |
| Matrix of values | heatmap (correlations, confusion matrix) |
| Many variables | pair plot, parallel coordinates, small multiples |
| Geography | choropleth or point maps |
| High-dimensional embeddings | 2-D projection (PCA, UMAP) scatter |

## [why] Why this matters for AI engineers

- **Exploration**: patterns, outliers and data errors jump out of plots, not tables (Anscombe's quartet: identical statistics, completely different data).
- **Model diagnosis**: learning curves, residual plots, calibration diagrams, confusion matrices, error slices.
- **Monitoring**: dashboards of drift, latency, cost and quality metrics.
- **Communication**: decisions get made from charts in slide decks — a misleading chart leads to bad decisions.

## [intuition] The intuition

A chart is an argument. The best charts make the important comparison effortless: things to compare are placed side by side on the same scale, the eye is drawn to the key difference, and nothing distracts. If you need a paragraph to explain how to read your chart, the chart isn't doing its job.

## [technical] How it works

### Perception ranking (most to least accurate)

1. Position on a common scale (dot plots, bars, scatter)
2. Position on non-aligned scales (small multiples)
3. Length
4. Angle, slope
5. Area
6. Colour intensity / saturation
7. Colour hue (good for categories, poor for quantities)

### Principles of honest, clear charts

- **Titles that state the takeaway** ("Churn doubled after the price change").
- **Labelled axes with units**; readable font sizes.
- **Zero baseline for bars**; consistent scales across panels being compared.
- **Show uncertainty**: error bars, confidence bands, individual points.
- **Direct labels** instead of far-away legends; limit categories (≤ 7 colours).
- **Remove chart junk**: 3-D effects, heavy gridlines, decorative backgrounds.
- **Sort categories** by value unless they have a natural order.
- **Log scales** for data spanning orders of magnitude — and say so.
- **Colour**: sequential palettes for ordered values, diverging for values around a midpoint, qualitative for categories; colour-blind-safe palettes; don't encode meaning only in red vs green.

### Visualizations for ML

| Plot | Reveals |
|---|---|
| Learning curves (loss vs epoch) | over/underfitting, LR problems |
| Learning curve vs training-set size | whether more data helps |
| Residuals vs predicted | non-linearity, heteroscedasticity, outliers |
| Predicted vs actual | systematic bias |
| Confusion matrix (normalised) | which classes are confused |
| ROC and PR curves | threshold trade-offs |
| Reliability diagram | calibration of probabilities |
| Metric by segment (bar + CI) | fairness and failure slices |
| Feature importance / SHAP summary | what drives predictions |
| Embedding projection | cluster structure, mislabelled points |
| Drift: feature distribution train vs live | data drift |

### Dashboards

Lead with a few key metrics; put details behind drill-downs; use consistent time ranges and colours; show targets/thresholds as reference lines; annotate deployments and incidents.

## [simple] A simple program to start with

A picture shows a pattern faster than a table.

```python
import matplotlib.pyplot as plt

months = ["Jan", "Feb", "Mar", "Apr"]
sales = [100, 120, 90, 160]

plt.bar(months, sales)
plt.title("Sales by month")
plt.ylabel("Sales")
plt.show()
```

**What it does:** `plt.bar` draws one bar for each month. You can see at once that April was the best month and March the worst.

## [example] Worked example: Anscombe's quartet

Four datasets, each with 11 points, share nearly identical summary statistics: mean of x = 9, mean of y ≈ 7.50, variance of x = 11, correlation ≈ 0.816, and the regression line y ≈ 3 + 0.5x. Plotted:

1. a noisy linear relationship (the regression is appropriate),
2. a perfect curve (needs a non-linear model),
3. a perfect line with one outlier dragging the fit,
4. all x identical except one point that alone creates the "correlation".

Same numbers, four entirely different stories — the reason to always plot data before trusting summaries.

## [python_full] Full program (longer)

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Anscombe's quartet: identical statistics, different data
x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], dtype=float)
ys = {
    "I":   [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68],
    "II":  [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74],
    "III": [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73],
}
x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], dtype=float)
y4 = np.array([6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89])
datasets = [(x, np.array(v), k) for k, v in ys.items()] + [(x4, y4, "IV")]

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for ax, (xi, yi, name) in zip(axes, datasets):
    slope, intercept = np.polyfit(xi, yi, 1)
    print(f"{name:4s} mean x {xi.mean():.2f}  mean y {yi.mean():.2f}  var x {xi.var(ddof=1):.2f}  corr {np.corrcoef(xi, yi)[0, 1]:.3f}  fit y = {intercept:.2f} + {slope:.3f}x")
    ax.scatter(xi, yi)
    xs = np.linspace(3, 20, 2)
    ax.plot(xs, intercept + slope * xs, color="gray", ls="--")
    ax.set_title(f"Dataset {name}")
    ax.set_xlabel("x")
axes[0].set_ylabel("y")
fig.suptitle("Same statistics, different stories: always plot your data")
fig.tight_layout()
plt.show()

# Residual diagnostics: a funnel shape reveals heteroscedasticity
rng = np.random.default_rng(0)
xr = rng.uniform(1, 10, 300)
yr = np.exp(0.3 * xr) * rng.lognormal(0, 0.25, 300)
coef = np.polyfit(xr, yr, 1)
pred = np.polyval(coef, xr)
resid = yr - pred
coef_log = np.polyfit(xr, np.log(yr), 1)
resid_log = np.log(yr) - np.polyval(coef_log, xr)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
a1.scatter(pred, resid, s=8, alpha=0.6)
a1.axhline(0, color="k", lw=1)
a1.set(title="Linear model on raw y: curve + funnel", xlabel="predicted", ylabel="residual")
a2.scatter(np.polyval(coef_log, xr), resid_log, s=8, alpha=0.6)
a2.axhline(0, color="k", lw=1)
a2.set(title="Model on log(y): structureless", xlabel="predicted log y", ylabel="residual")
fig.tight_layout()
plt.show()
lo, hi = pred < np.median(pred), pred >= np.median(pred)
print(f"\nresidual SD raw model: low predictions {resid[lo].std():.2f} vs high {resid[hi].std():.2f}")
print(f"residual SD log model: low {resid_log[lo].std():.3f} vs high {resid_log[hi].std():.3f}")

# Honest vs misleading axis for a small difference
rates = {"control": 0.094, "variant": 0.097}
fig, (b1, b2) = plt.subplots(1, 2, figsize=(9, 3.5))
b1.bar(rates.keys(), rates.values())
b1.set_ylim(0.093, 0.098)
b1.set_title("Misleading: truncated axis")
b2.bar(rates.keys(), rates.values())
b2.set_ylim(0, 0.12)
b2.set_title("Honest: zero baseline")
for b in (b1, b2):
    for i, v in enumerate(rates.values()):
        b.text(i, v, f"{v:.1%}", ha="center", va="bottom")
fig.tight_layout()
plt.show()
print("relative difference:", f"{rates['variant'] / rates['control'] - 1:.1%}")
```

## [mistakes] Common mistakes

- **Pie charts with many slices, 3-D charts, dual y-axes** that distort comparisons.
- **Truncated bar axes** exaggerating small differences.
- **Trusting summary statistics without plotting** (Anscombe).
- **Overplotting** large scatter plots — use transparency, hexbins or sampling.
- **Rainbow colour maps** and red/green-only encodings.
- **Missing labels, units and uncertainty.**
- **Charts without a question** — decoration rather than insight.

## [summary] Key takeaways

- Pick the chart for the question: comparison, distribution, relationship, trend, composition.
- Position on a common scale is perceived best; use honest baselines and consistent scales.
- Title with the takeaway, label axes and units, show uncertainty, use accessible colour.
- ML diagnostics — learning curves, residuals, calibration, confusion matrices, segment metrics — are visual tools first.
