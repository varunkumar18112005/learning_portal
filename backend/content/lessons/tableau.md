---
slug: tableau
summary: Visual analytics in Tableau — connecting to data (live vs extract), dimensions vs measures and discrete vs continuous fields, building views with shelves and Show Me, calculated fields, table calculations, level-of-detail (LOD) expressions, filters and the order of operations, parameters, dashboards with actions, stories, and publishing to Tableau Public/Server/Cloud.
difficulty: intermediate
minutes: 55
prerequisites: [dax]
visualizations: []
next: da-bi-modeling
tags: [tableau, lod expressions, fixed, include, exclude, table calculations, calculated fields, parameters, dashboard actions, tableau public]
practice:
  - q: "Write an LOD calculation for each customer's first order date and use it to define cohorts by month."
    solution: "First Order Date: { FIXED [Customer ID] : MIN([Order Date]) }\nCohort Month: DATETRUNC('month', [First Order Date])\nPut Cohort Month on Rows and MONTH(Order Date) (or months since cohort: DATEDIFF('month', [First Order Date], [Order Date])) on Columns with COUNTD([Customer ID])."
  - q: "Show each sub-category's sales as a percentage of its category total in a crosstab."
    solution: "Either a table calculation: SUM([Sales]) / TOTAL(SUM([Sales])) computed along Sub-Category (Compute Using: Sub-Category), or an LOD: SUM([Sales]) / SUM({ FIXED [Category] : SUM([Sales]) }) — note FIXED ignores dimension filters unless they're context filters."
  - q: "Why does a FIXED LOD value not change when you filter Region with a normal dimension filter?"
    solution: "In Tableau's order of operations, FIXED LODs are computed before dimension filters (after context filters). Add the Region filter to context (right-click → Add to Context) if the FIXED calculation should respect it, or use INCLUDE/EXCLUDE, which are computed after dimension filters."
interview:
  - q: "What's the difference between dimensions and measures, and discrete and continuous fields?"
    a: "Dimensions are qualitative fields used to slice data (category, region, date parts); measures are quantitative fields that get aggregated (sales, profit). Separately, discrete fields (blue pills) create headers/distinct values, while continuous fields (green pills) create axes. A date can be discrete (MONTH as a header) or continuous (exact date as an axis)."
  - q: "When do you use table calculations vs LOD expressions?"
    a: "Table calculations operate on the aggregated results already in the view — running totals, percent of total, rank, moving averages, difference from previous — and depend on the view's layout (addressing and partitioning). LOD expressions compute aggregates at a specified level of detail independent of the view (FIXED) or relative to it (INCLUDE/EXCLUDE), computed in the data source query — e.g. customer-level metrics like first purchase date. Use LODs when you need a different granularity than the view; table calcs for computations across the visible marks."
quiz:
  - kind: mcq
    prompt: "In Tableau, green pills represent:"
    options: ["Discrete fields", "Continuous fields", "Filters only", "Parameters"]
    answer: 1
    explanation: "Continuous fields create axes; blue (discrete) create headers."
  - kind: mcq
    prompt: "{ FIXED [Customer ID] : SUM([Sales]) } computes:"
    options: ["Total sales in the view", "Each customer's total sales regardless of the view's dimensions", "A running total", "Sales for one customer only"]
    answer: 1
    explanation: "FIXED sets the level of detail explicitly."
  - kind: mcq
    prompt: "Running totals and percent-of-total across the visible marks are usually built with:"
    options: ["Table calculations", "Data source filters", "Extracts", "Sets only"]
    answer: 0
    explanation: "Quick table calculations make these easy."
  - kind: mcq
    prompt: "A dashboard action that filters other sheets when a user clicks a mark is a:"
    options: ["Filter action", "Parameter", "Extract", "Data blend"]
    answer: 0
    explanation: "Highlight, URL, parameter and set actions also exist."
---

## [overview] What is Tableau?

**Tableau** is a leading visual analytics platform. Its core idea: you build views by **dragging fields onto shelves** (Rows, Columns, Color, Size, Label, Detail, Tooltip, Filters), and Tableau generates the query and the chart. Products:

- **Tableau Desktop** — authoring.
- **Tableau Public** — free authoring and public sharing (great for portfolios).
- **Tableau Server / Tableau Cloud** — governed sharing, refresh schedules, permissions.
- **Tableau Prep** — visual data preparation.

## [why] Why learn it

Tableau is widely used in analytics teams, especially for exploratory visual analysis and polished dashboards. Tableau Public is one of the best places to publish portfolio projects that recruiters can open in a browser. Its concepts — dimensions/measures, levels of detail, order of operations — deepen your understanding of aggregation in any tool.

## [intuition] The view's level of detail

Every Tableau view has a **level of detail (LOD)**: the combination of dimensions in the view. Put Region on Rows and the view has one mark per region; add Category to Columns and there's one mark per region × category. Measures are aggregated to that level automatically (`SUM(Sales)`).

Sometimes you need a number at a **different** level than the view — e.g. each customer's first order date while the view shows months. **LOD expressions** compute that: `{ FIXED [Customer ID] : MIN([Order Date]) }`.

## [technical] Key concepts

### Connecting
- **Live** connection (queries source each time) vs **Extract** (.hyper snapshot, fast, scheduled refresh).
- Relationships ("noodles") between logical tables; joins inside a physical table; unions; blending (secondary sources).

### Fields
- **Dimensions** (blue, typically discrete) vs **measures** (green, continuous) — though any field can be discrete or continuous.
- Dates: discrete parts (YEAR, MONTH as headers) vs continuous (exact date as an axis).
- Hierarchies for drill-down; groups, sets, bins.

### Building views
Drag to Rows/Columns; Marks card (Color, Size, Label, Detail, Tooltip, Shape); **Show Me** suggests chart types; dual-axis and combined axes; reference lines and bands; trend lines; forecasting.

### Calculated fields
```text
Profit Ratio      : SUM([Profit]) / SUM([Sales])          // aggregate calculation (ratio of sums)
Order Size        : IF [Sales] >= 500 THEN "Large" ELSEIF [Sales] >= 100 THEN "Medium" ELSE "Small" END
Days to Ship      : DATEDIFF('day', [Order Date], [Ship Date])
```
Row-level vs aggregate calculations must not be mixed in one expression without aggregating (`SUM([Profit]) / SUM([Sales])` vs `[Profit] / [Sales]`).

### Table calculations
Computed on the aggregated results in the view: running total, difference, % difference, percent of total, rank, percentile, moving average, YTD. Control with **Compute Using** (addressing/partitioning). Functions: `RUNNING_SUM`, `WINDOW_AVG`, `LOOKUP`, `RANK`, `TOTAL`, `INDEX`.

### LOD expressions
- `{ FIXED [dim] : AGG(expr) }` — at the specified dimensions, independent of the view.
- `{ INCLUDE [dim] : AGG(expr) }` — finer than the view (e.g. average of per-customer sales by region).
- `{ EXCLUDE [dim] : AGG(expr) }` — coarser than the view (e.g. region total next to sub-category rows).

### Order of operations (simplified)
Extract filters → data source filters → **context filters** → **FIXED LODs** → dimension filters → **INCLUDE/EXCLUDE LODs** → measure filters → **table calculations** → table calc filters. This explains most "why doesn't my filter affect this number?" questions.

### Parameters and actions
- **Parameters**: user inputs (top N, scenario values, metric switcher) used in calculations and filters.
- **Dashboard actions**: filter, highlight, URL, go-to-sheet, parameter and set actions for interactivity.
- **Stories**: sequences of dashboards/sheets with captions for guided narratives.

### Publishing
Tableau Public (public), Tableau Server/Cloud (permissions, schedules, subscriptions, data-driven alerts).

## [example] Worked example: customer cohorts in Tableau

1. `First Order Date = { FIXED [Customer ID] : MIN([Order Date]) }`.
2. `Cohort = DATETRUNC('quarter', [First Order Date])` on Rows.
3. `Quarters Since First = DATEDIFF('quarter', [First Order Date], [Order Date])` on Columns.
4. `COUNTD([Customer ID])` on Text; a table calculation `/ first value in row` for retention %, coloured as a heatmap.

## [python] Calculations in practice

### In Tableau: common calculated fields

Choose **Analysis → Create Calculated Field** and enter one formula per field:

```text
Profit ratio        SUM([Profit]) / SUM([Sales])
Order size          IF [Sales] >= 500 THEN "Large" ELSE "Small" END
Days to ship        DATEDIFF('day', [Order Date], [Ship Date])
Sales per customer  { FIXED [Customer] : SUM([Sales]) }
First order         { FIXED [Customer] : MIN([Order Date]) }
Percent of total    SUM([Sales]) / TOTAL(SUM([Sales]))
```

The formulas in `{ }` are level-of-detail expressions. `FIXED [Customer]` gives one answer per customer, whatever the chart shows.

### The same idea in Python

Below is the same calculations in pandas, which you can run in the browser.
