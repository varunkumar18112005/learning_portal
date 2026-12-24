---
slug: excel-dashboards
summary: Building a one-page interactive dashboard in Excel or Google Sheets — KPI cards with comparisons, the right chart for each question, pivot charts, slicers and timelines, layout and formatting rules, sparklines and conditional formatting, and keeping the dashboard refreshable and trustworthy.
difficulty: intermediate
minutes: 45
prerequisites: [spreadsheet-data-cleaning]
visualizations: []
next: what-if-analysis
tags: [excel dashboard, charts, kpi cards, slicers, sparklines, pivot charts, google sheets, reporting]
practice:
  - q: "List the sheets you'd create for a monthly sales dashboard workbook and what each contains."
    solution: "README (purpose, sources, refresh steps, definitions); Data (raw export as an Excel Table, untouched); Calc (pivot tables / SUMIFS feeding the dashboard, with check cells); Dashboard (KPI cards, charts, slicers — no raw data); optionally Lookups (targets, region managers)."
  - q: "Write a KPI card formula showing month-to-date revenue vs the same period last month as a % change, using a Table Sales[Date], Sales[Revenue] and the reporting date in B1."
    solution: "MTD: =SUMIFS(Sales[Revenue], Sales[Date], \">=\"&EOMONTH(B1,-1)+1, Sales[Date], \"<=\"&B1). Prior: =SUMIFS(Sales[Revenue], Sales[Date], \">=\"&EOMONTH(B1,-2)+1, Sales[Date], \"<=\"&EDATE(B1,-1)). Change: =MTD/Prior-1, formatted as +0.0%;-0.0% with conditional colour."
interview:
  - q: "How do you build an interactive Excel dashboard?"
    a: "Clean data in an Excel Table (or Power Query), pivot tables or SUMIFS formulas on a calculation sheet, then a dashboard sheet with KPI cards (value, comparison, trend), pivot charts or regular charts linked to the calculations, and slicers/timelines connected to all pivots via Report Connections. I keep a consistent grid layout, minimal colours, clear titles that state the message, a last-refreshed date and definitions, and test that every slicer updates every element."
  - q: "What makes a dashboard KPI card useful?"
    a: "A clear label and definition, the current value, a comparison (vs target, previous period or last year) with direction and colour, and ideally a small trend (sparkline). A number without a comparison doesn't tell the reader whether it's good or bad."
quiz:
  - kind: mcq
    prompt: "Which element lets a user filter several pivot tables at once?"
    options: ["A slicer connected to all of them", "Freeze panes", "A sparkline", "Conditional formatting"]
    answer: 0
    explanation: "Use Report Connections to link a slicer to multiple pivots."
  - kind: mcq
    prompt: "The best chart for revenue over 18 months is usually:"
    options: ["Pie chart", "Line chart", "3-D column chart", "Doughnut chart"]
    answer: 1
    explanation: "Lines show trends over time."
  - kind: mcq
    prompt: "A KPI shows 'Revenue: 1.2M'. What's missing to make it actionable?"
    options: ["A 3-D effect", "A comparison such as vs target or vs last period", "More decimals", "A pie chart"]
    answer: 1
    explanation: "Context tells the reader whether the value is good or bad."
  - kind: mcq
    prompt: "Sparklines are:"
    options: ["Animated charts", "Tiny charts inside a cell showing a trend", "A type of pivot table", "Slicer buttons"]
    answer: 1
    explanation: "Insert → Sparklines (Line, Column, Win/Loss)."
---

## [overview] What is a spreadsheet dashboard?

A **dashboard** is a single screen that shows the most important metrics for a purpose — monitoring sales, operations, marketing — so readers can see status and spot problems at a glance.

A good spreadsheet dashboard has:
- **KPI cards**: value + comparison + trend.
- A few **charts** each answering one question.
- **Slicers/timelines** for interactivity.
- A clean **layout** with consistent formatting.
- A **refreshable** data pipeline behind it.

## [why] Why build dashboards in spreadsheets?

Not every team has Power BI or Tableau. Excel and Google Sheets dashboards are quick to build, easy to share, and familiar to business users. They're also a great prototype: once the metrics and layout are agreed, the same design can move to a BI tool.

## [intuition] A car dashboard

A car's dashboard shows speed, fuel and warnings — not engine sensor logs. Each gauge has **context** (the speed limit, the "empty" mark) and warnings light up only when action is needed. A business dashboard should work the same way: few metrics, each with context, and visual emphasis only where attention is needed.

## [technical] Building blocks

### 1. Workbook architecture
`README` → `Data` (Table/Power Query, untouched) → `Calc` (pivots, SUMIFS, checks) → `Dashboard` (outputs only). The dashboard never contains raw data or hard-coded numbers.

### 2. KPI cards
- **Value**: `=SUMIFS(...)` or `=GETPIVOTDATA(...)`.
- **Comparison**: vs target, previous period or last year: `=Current/Previous-1`.
- **Format**: custom number format `▲ 0.0%;▼ 0.0%` and conditional colour (green/red — consider colour-blind-friendly blue/orange).
- **Trend**: a **sparkline** of the last 12 months.

### 3. Choosing charts
| Question | Chart |
|---|---|
| Trend over time | Line (or column for few periods) |
| Compare categories | Bar (sorted), horizontal for long labels |
| Part of whole (few parts) | Stacked bar / 100% bar; pie only for 2–4 parts |
| Actual vs target | Bullet chart or bar + target marker |
| Distribution | Histogram / box plot |
| Two measures | Scatter |

### 4. Interactivity
- **Slicers** (Insert → Slicer) for categories; **Timeline** for dates.
- Connect one slicer to many pivots: Slicer → **Report Connections**.
- Dropdown cells (Data Validation) driving `SUMIFS` formulas also work for formula-based dashboards and in Google Sheets.

### 5. Layout and formatting rules
- Most important KPIs **top-left**; detail below/right.
- Align everything to a grid; consistent sizes and fonts.
- Remove chart junk: gridlines, 3-D, heavy borders, unnecessary legends (label lines directly).
- One accent colour for emphasis; grey for context.
- Titles state the **message**: "North drives 60% of growth" rather than "Revenue by region".
- Show **last refreshed** date and metric definitions.

### 6. Refresh and trust
Data → Refresh All updates Power Query and pivots. Check cells (`=SUM(Data[Revenue])=GETPIVOTDATA(...)`) should all show TRUE before publishing.

## [simple] A simple program to start with

A dashboard starts with a few important numbers and shows how they changed.

```python
last_month = {"Revenue": 1000, "Orders": 50}
this_month = {"Revenue": 1200, "Orders": 48}

for name in this_month:
    change = (this_month[name] - last_month[name]) / last_month[name] * 100
    arrow = "up" if change > 0 else "down"
    print(name, this_month[name], "-", arrow, abs(round(change)), "%")
```

```output
Revenue 1200 - up 20 %
Orders 48 - down 4 %
```

**What it does:** A number alone says little. "1200, up 20%" tells a story. In Excel, you put these in big cells at the top of the page.

## [example] Worked example: a sales dashboard layout

```text
┌─────────────┬─────────────┬─────────────┬─────────────┐
│ Revenue     │ Orders      │ Avg order   │ Margin %    │   ← KPI cards: value, ▲/▼ vs last month, sparkline
│ 1.24M ▲4.1% │ 9,812 ▲2.0% │ 126 ▲2.1%   │ 18.3% ▼0.4pt│
├─────────────┴─────────────┼─────────────┴─────────────┤
│ Monthly revenue vs target │ Revenue by region (bar)   │
│ (line + target line)      │ sorted, current vs LY     │
├───────────────────────────┼───────────────────────────┤
│ Top 10 products (table    │ Slicers: Year | Region |  │
│ with data bars)           │ Category                  │
└───────────────────────────┴───────────────────────────┘
```

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(8)
months = pd.period_range("2023-07", "2024-06", freq="M")
regions = ["North", "South", "West", "East"]
rows = [{"month": m, "region": r,
         "revenue": rng.normal([310, 260, 180, 120][i] * (1 + 0.02 * k), 15)}
        for k, m in enumerate(months) for i, r in enumerate(regions)]
df = pd.DataFrame(rows)
df["revenue"] = df["revenue"].round(1)              # thousands
monthly = df.groupby("month")["revenue"].sum()
target = pd.Series(np.linspace(860, 1000, len(months)), index=months)

cur, prev = monthly.iloc[-1], monthly.iloc[-2]
by_region = df[df["month"] == months[-1]].set_index("region")["revenue"].sort_values()

fig = plt.figure(figsize=(11, 6))
grid = fig.add_gridspec(2, 4, height_ratios=[1, 2.4], hspace=0.45, wspace=0.35)
cards = [("Revenue (k)", cur, cur / prev - 1),
         ("vs target", cur - target.iloc[-1], (cur - target.iloc[-1]) / target.iloc[-1]),
         (f"{by_region.index[-1]} (k)", by_region.iloc[-1],
          by_region.iloc[-1] / df[(df["month"] == months[-2]) & (df["region"] == by_region.index[-1])]["revenue"].item() - 1),
         ("12-month total (k)", monthly.sum(), monthly.iloc[-6:].sum() / monthly.iloc[:6].sum() - 1)]
for i, (label, value, change) in enumerate(cards):
    ax = fig.add_subplot(grid[0, i])
    ax.axis("off")
    colour = "#1a7f37" if change >= 0 else "#cf222e"
    ax.text(0, 0.75, label, fontsize=10, color="#57606a")
    ax.text(0, 0.30, f"{value:,.0f}", fontsize=20, weight="bold")
    ax.text(0, 0.02, f"{'▲' if change >= 0 else '▼'} {abs(change):.1%}", fontsize=10, color=colour)

ax1 = fig.add_subplot(grid[1, :2])
x = monthly.index.strftime("%b")
ax1.plot(x, monthly.values, color="#0969da", lw=2.5, label="Revenue")
ax1.plot(x, target.values, color="#8c959f", ls="--", lw=1.5, label="Target")
ax1.set_title("Revenue reached target in recent months", loc="left", fontsize=11)
ax1.spines[["top", "right"]].set_visible(False)
ax1.legend(frameon=False)

ax2 = fig.add_subplot(grid[1, 2:])
colours = ["#8c959f"] * (len(by_region) - 1) + ["#0969da"]
ax2.barh(by_region.index, by_region.values, color=colours)
for y, v in enumerate(by_region.values):
    ax2.text(v + 3, y, f"{v:,.0f}", va="center", fontsize=9)
ax2.set_title(f"{by_region.index[-1]} is the largest region ({months[-1].strftime('%b %Y')})", loc="left", fontsize=11)
ax2.spines[["top", "right", "bottom"]].set_visible(False)
ax2.set_xticks([])
plt.show()

print("Card values:", {c[0]: round(float(c[1]), 1) for c in cards})
```

The layout follows the rules above: KPI cards with a comparison (vs last month, vs target, or the last six months vs the first six) and colour-coded direction, a trend chart with a target line, a **sorted** bar chart with direct labels instead of an axis, one accent colour, and titles that state the message.

## [mistakes] Common mistakes

- **Too many metrics** — if everything is highlighted, nothing is.
- **Numbers without comparisons** — readers can't tell good from bad.
- **Pie charts with many slices** and **3-D charts** — hard to read accurately.
- **Hard-coded values** on the dashboard that don't refresh.
- **Slicers that don't control every element** — inconsistent numbers on one page.
- **Red/green only** for status — inaccessible to colour-blind readers; add ▲/▼ symbols.
- **No definitions or refresh date** — readers don't trust what they can't verify.

## [summary] Summary

- Structure: Data → Calc → Dashboard, with README and check cells.
- KPI cards = value + comparison + trend; charts chosen by the question.
- Slicers/timelines (connected to all pivots) make it interactive.
- Clean layout: grid, few colours, message titles, last-refreshed date.
- Prototype in a spreadsheet; move to a BI tool when it needs to scale.
