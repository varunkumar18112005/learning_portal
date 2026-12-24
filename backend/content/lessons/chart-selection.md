---
slug: chart-selection
summary: Picking the right chart for the question — comparison, change over time, part-to-whole, distribution, relationship, ranking, deviation and geography — with when to use bar, line, scatter, histogram, box, stacked, small multiples, heatmaps, waterfalls and maps, and which popular charts to avoid.
difficulty: beginner
minutes: 40
prerequisites: [da-data-visualization]
visualizations: []
next: visualization-design
tags: [chart selection, bar chart, line chart, scatter plot, histogram, box plot, pie chart, small multiples, waterfall, heatmap, visualization]
practice:
  - q: "Choose a chart for each: (a) market share of 3 brands this year; (b) monthly revenue for 5 regions over 3 years; (c) how profit bridges from last year to this year through price, volume and cost effects; (d) the distribution of response times for 4 support teams."
    solution: "(a) A sorted bar chart (or a pie/donut with 3 slices if only the part-to-whole message matters). (b) Small multiples of line charts (one panel per region, shared axes) or one line chart with the key region highlighted. (c) A waterfall chart. (d) Box plots (or violin/strip plots) side by side, with a log scale if heavily skewed."
  - q: "Why is a line chart wrong for revenue by product category?"
    solution: "Lines imply continuity and order between points (as with time). Categories have no natural order or in-between values, so a line suggests a trend that doesn't exist; use bars."
interview:
  - q: "How do you choose a chart type?"
    a: "Start from the message and the question type: comparison across categories → bar; change over time → line (or column for few periods); part-to-whole → stacked bar or 100% bar (pie only for very few parts); distribution → histogram, box or violin; relationship → scatter (bubble for a third variable); ranking → sorted bar or dot plot; deviation from target → diverging bar or bullet chart; flow → waterfall/sankey; geography → choropleth or symbol map, only if location matters. Then consider audience and data size, and prefer charts that use position and length, which people read most accurately."
quiz:
  - kind: mcq
    prompt: "Which visual encoding do people judge most accurately?"
    options: ["Area", "Colour hue", "Position on a common scale", "Angle"]
    answer: 2
    explanation: "Position > length > angle/area > colour intensity (Cleveland & McGill)."
  - kind: mcq
    prompt: "The best chart to show how a total changes step by step through positive and negative contributions:"
    options: ["Pie", "Waterfall", "Scatter", "Histogram"]
    answer: 1
    explanation: "Waterfalls (bridges) show additive contributions."
  - kind: mcq
    prompt: "To compare trends of 8 product lines without spaghetti:"
    options: ["One line chart with 8 colours", "Small multiples with shared axes", "A pie per month", "A 3-D surface"]
    answer: 1
    explanation: "Small multiples keep each series readable."
  - kind: mcq
    prompt: "A histogram shows:"
    options: ["Categories compared", "The distribution of one numeric variable", "A relationship between two variables", "Parts of a whole"]
    answer: 1
    explanation: "Bars are bins of a continuous variable."
---

## [overview] Charts answer questions

Every chart should answer a specific **question**. The question type determines the chart:

| Question | Typical charts |
|---|---|
| **Compare** categories | bar (horizontal for long labels), dot plot, grouped bar |
| **Change over time** | line, column (few periods), area (for totals) |
| **Part-to-whole** | stacked / 100% bar, treemap, pie/donut (2–4 parts) |
| **Distribution** | histogram, box plot, violin, strip/beeswarm |
| **Relationship** | scatter, bubble, heatmap of correlations |
| **Ranking** | sorted bar, lollipop, slope chart (two time points) |
| **Deviation / target** | diverging bar, bullet chart, variance bar |
| **Flow / bridge** | waterfall, sankey, funnel |
| **Geography** | choropleth, symbol map — only when location matters |

## [why] Why chart choice matters

The same data can be clear or confusing depending on the chart. Readers decode charts by comparing **positions, lengths, angles, areas and colours** — and they're much better at some than others. A good chart makes the key comparison effortless; a poor one hides it or, worse, implies something false (a line between unordered categories, a pie with 12 slices, a 3-D bar distorting values).

## [intuition] The perception ladder

Research by Cleveland & McGill ranked how accurately people compare values encoded as:
1. **Position on a common scale** (dot plots, bar ends, line points) — most accurate
2. Position on non-aligned scales (small multiples)
3. **Length** (bars)
4. Angle, slope (pies, lines)
5. **Area** (bubbles, treemaps)
6. Volume, colour saturation, hue — least accurate

So: use bars and dots for precise comparisons; use colour to **highlight** or **group**, not to encode the key numbers.

## [technical] Chart-by-chart guidance

### Bar charts
- Start at **zero** (length encodes value).
- **Sort** by value unless categories have a natural order (sizes, age bands).
- Horizontal for long labels or many categories.
- Grouped bars for 2–3 series; beyond that use small multiples.

### Line charts
- For continuous ordered data, usually time.
- The y-axis may start above zero if clearly labelled (you're showing change, not size).
- More than ~4 lines → highlight one and grey the rest, or small multiples.

### Part-to-whole
- **100% stacked bars** compare composition across groups.
- **Pie/donut**: only for a single whole with 2–4 parts and a simple message ("two-thirds of revenue is online"). Never for comparisons between pies.
- Treemaps for hierarchical parts (category → product), accepting less precision.

### Distributions
- **Histogram**: shape (skew, modes); choose bin width carefully.
- **Box plot**: median, IQR and outliers — compact for comparing groups.
- **Violin / strip plots**: show the full shape or every point for small data.

### Relationships
- **Scatter**: one point per entity; add a trend line; use transparency for many points; log axes for skewed data.
- **Heatmap**: matrices (correlations, cohort retention, weekday × hour).

### Special-purpose
- **Waterfall**: bridge from one total to another (profit last year → this year).
- **Funnel**: sequential conversion steps (or a bar chart of step conversion).
- **Bullet chart**: actual vs target with qualitative bands — great for KPIs.
- **Slope chart**: change between two points in time for several items.
- **Small multiples**: same chart repeated per category with shared axes.

### Avoid
3-D charts, dual axes with unrelated scales, pies with many slices, radar charts for precise comparison, stacked areas with many layers (only the bottom layer has a flat baseline), word clouds for analysis.

## [simple] A simple program to start with

The question tells you which chart to use.

```python
import matplotlib.pyplot as plt

fig, (left, right) = plt.subplots(1, 2, figsize=(8, 3))

left.bar(["A", "B", "C"], [30, 50, 20])
left.set_title("Compare shops: bars")

right.plot([1, 2, 3, 4], [10, 15, 13, 20])
right.set_title("Change over time: line")

plt.show()
```

**What it does:** Use **bars** to compare things and a **line** to show change over time. If you are not sure, a bar chart is usually a safe choice.

## [example] Worked example: one dataset, four questions

Regional monthly revenue:
1. "Which region is largest this year?" → sorted horizontal bar.
2. "How did each region trend?" → small multiples of lines.
3. "What is each region's share?" → 100% stacked bar by year.
4. "Is any month unusual?" → heatmap of region × month vs last year.

The code draws a gallery of the core chart types so you can compare them side by side.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(4)
regions = ["North", "South", "East", "West", "Central"]
months = pd.period_range("2023-01", periods=24, freq="M")
data = pd.DataFrame([{"month": m, "region": r, "revenue": (100 + 20 * i) * (1 + 0.015 * k) * rng.normal(1, 0.06)}
                     for k, m in enumerate(months) for i, r in enumerate(regions)])
year24 = data[data["month"].dt.year == 2024].groupby("region")["revenue"].sum().sort_values()

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
grey, accent = "#b0b7c3", "#0969da"

ax = axes[0, 0]   # Comparison: sorted bar, highlight the leader
ax.barh(year24.index, year24.values, color=[grey] * 4 + [accent])
ax.set_title("Compare: sorted bar")

ax = axes[0, 1]   # Time: highlight one line, grey the rest
for r in regions:
    s = data[data["region"] == r].set_index("month")["revenue"]
    ax.plot(s.index.to_timestamp(), s.values, color=accent if r == "Central" else grey, lw=2.5 if r == "Central" else 1)
ax.set_title("Trend: highlight one line")

ax = axes[0, 2]   # Part-to-whole across years: 100% stacked bar
share = data.assign(year=data["month"].dt.year).pivot_table(index="year", columns="region", values="revenue", aggfunc="sum")
share = share.div(share.sum(axis=1), axis=0)
bottom = np.zeros(len(share))
for r in regions:
    ax.bar(share.index.astype(str), share[r], bottom=bottom, label=r)
    bottom += share[r].to_numpy()
ax.set_title("Part-to-whole: 100% stacked")
ax.legend(fontsize=7, loc="upper right")

ax = axes[1, 0]   # Distribution: histogram of skewed order values
orders = rng.lognormal(3.5, 0.6, 3000)
ax.hist(orders, bins=40, color=accent)
ax.set_title("Distribution: histogram")

ax = axes[1, 1]   # Distribution by group: box plots
groups = [rng.lognormal(1.0 + 0.15 * i, 0.4, 300) for i in range(4)]
ax.boxplot(groups)
ax.set_xticks(range(1, 5), ["Team A", "Team B", "Team C", "Team D"])
ax.set_title("Compare distributions: box")

ax = axes[1, 2]   # Bridge: waterfall from last year's profit to this year's
steps = {"2023 profit": 500, "Volume": 120, "Price": 60, "Costs": -140, "FX": -25}
running, xs = 0, list(steps) + ["2024 profit"]
for i, (k, v) in enumerate(steps.items()):
    base = 0 if i == 0 else running
    ax.bar(k, v, bottom=base if v >= 0 else base + v, color=grey if i == 0 else ("#1a7f37" if v > 0 else "#cf222e"))
    running = v if i == 0 else running + v
ax.bar("2024 profit", running, color=accent)
ax.set_title("Bridge: waterfall")
ax.tick_params(axis="x", labelsize=7)

for a in axes.flat:
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()
print("2024 revenue by region:", year24.round(0).to_dict())
print("Waterfall end value:", running)
```

Compare the panels: the sorted bar makes ranking instant; greying all but one line keeps the trend chart readable; the 100% stacked bar shows composition shifting between years; the histogram reveals skew that an average would hide; box plots compare spread across teams; and the waterfall explains *why* profit changed, step by step.

## [mistakes] Common mistakes

- **Choosing the chart before the question.**
- **Pies with many slices** or comparing several pies.
- **Lines connecting unordered categories.**
- **Unsorted bars** forcing readers to search.
- **Bar charts not starting at zero.**
- **Too many series** in one chart — use highlighting or small multiples.
- **Dual axes** implying relationships that depend on arbitrary scaling.
- **Maps for non-geographic questions** (big regions dominate visually).

## [summary] Summary

- Start with the question type: compare, trend, part-to-whole, distribution, relationship, ranking, deviation, flow, geography.
- Prefer encodings people read accurately: position and length.
- Bars (sorted, zero-based) for categories; lines for time; histograms/box plots for distributions; scatter for relationships; waterfalls for bridges.
- Use small multiples and highlighting instead of cluttered charts; avoid 3-D, many-slice pies and dual axes.
