---
slug: dax
summary: DAX for analysts — measures vs calculated columns, row context and filter context, aggregation and iterator functions (SUM vs SUMX), CALCULATE and filter modifiers (ALL, REMOVEFILTERS, KEEPFILTERS), context transition, time intelligence (YTD, same period last year, rolling windows), DIVIDE, variables, and common patterns like % of total and ranking.
difficulty: advanced
minutes: 60
prerequisites: [power-query]
visualizations: []
next: tableau
tags: [dax, power bi, measures, calculate, filter context, row context, sumx, time intelligence, all, removefilters, variables]
practice:
  - q: "Write measures for Revenue, Revenue last year, and YoY % growth, safe against division by zero."
    solution: "Revenue = SUM ( Sales[Amount] )\nRevenue LY = CALCULATE ( [Revenue], SAMEPERIODLASTYEAR ( 'Date'[Date] ) )\nYoY % = DIVIDE ( [Revenue] - [Revenue LY], [Revenue LY] )"
  - q: "Write a measure for each product's share of its category's revenue, which still works when a slicer filters regions."
    solution: "Share of Category =\nDIVIDE (\n    [Revenue],\n    CALCULATE ( [Revenue], REMOVEFILTERS ( 'Product'[Product Name] ) )\n)\n— removes only the product filter, keeping category, region and date filters."
  - q: "Sales has Quantity and Unit Price but no Amount column. Write a Revenue measure."
    solution: "Revenue = SUMX ( Sales, Sales[Quantity] * Sales[Unit Price] ) — SUMX iterates rows (row context), computes the product for each row, then sums. SUM(Sales[Quantity]) * SUM(Sales[Unit Price]) would be wrong."
interview:
  - q: "Explain filter context and row context in DAX."
    a: "Filter context is the set of filters applied when a measure is evaluated — from slicers, visual rows/columns, page/report filters and CALCULATE. Row context exists when DAX iterates a table row by row — in calculated columns and iterator functions like SUMX or FILTER — giving access to the current row's values. Row context does not filter other tables by itself; CALCULATE (or calling a measure inside an iterator) converts it into filter context through context transition."
  - q: "What does CALCULATE do?"
    a: "It evaluates an expression in a modified filter context. Its filter arguments can add filters (Product[Color] = \"Red\"), replace existing filters on the same columns, or remove them (ALL/REMOVEFILTERS), and modifiers like KEEPFILTERS, USERELATIONSHIP and CROSSFILTER change how filters apply. It also performs context transition when used in a row context. Almost every non-trivial measure — % of total, YoY, filtered metrics — uses CALCULATE."
quiz:
  - kind: mcq
    prompt: "Which should usually be a measure rather than a calculated column?"
    options: ["Customer age band used in a slicer", "Total revenue", "Product category from a lookup", "Full name concatenation"]
    answer: 1
    explanation: "Aggregations evaluated per filter context are measures."
  - kind: mcq
    prompt: "SUMX(Sales, Sales[Qty] * Sales[Price]) is an:"
    options: ["Aggregator over a single column", "Iterator that evaluates an expression per row then sums", "Time-intelligence function", "Filter modifier"]
    answer: 1
    explanation: "X-functions iterate."
  - kind: mcq
    prompt: "CALCULATE([Revenue], ALL('Product')) returns:"
    options: ["Revenue for the selected product", "Revenue ignoring all filters on the Product table", "An error", "Revenue for no products"]
    answer: 1
    explanation: "Used as a denominator for % of total."
  - kind: mcq
    prompt: "Time-intelligence functions such as TOTALYTD require:"
    options: ["A text date column", "A contiguous date table related to the fact and marked as a date table", "DirectQuery mode", "Nothing special"]
    answer: 1
    explanation: "Gaps or missing date tables break them."
  - kind: mcq
    prompt: "Why use DIVIDE(a, b) instead of a / b?"
    options: ["It's faster to type", "It returns BLANK (or an alternate result) instead of an error when b is 0", "It rounds results", "It's required in calculated columns"]
    answer: 1
    explanation: "Safe division for ratios."
---

## [overview] What is DAX?

**DAX** (Data Analysis Expressions) is the formula language of Power BI, Analysis Services and Power Pivot in Excel. You use it to create:

- **Measures** — calculations evaluated at query time for each cell of a visual (Revenue, Margin %, YoY growth).
- **Calculated columns** — values computed per row at refresh and stored in the model.
- **Calculated tables** — e.g. a date table.

```text
Revenue      = SUM ( Sales[Amount] )
Margin %     = DIVIDE ( [Revenue] - [Cost], [Revenue] )
Revenue LY   = CALCULATE ( [Revenue], SAMEPERIODLASTYEAR ( 'Date'[Date] ) )
Revenue YTD  = TOTALYTD ( [Revenue], 'Date'[Date] )
```

DAX looks like Excel formulas, but works on **tables and filters**, not cells.

## [why] Why it matters

Measures are the business logic of a Power BI model. Getting them right means every visual shows correct numbers at every level of detail — totals, subtotals, filtered views. DAX is also a common interview topic for BI and analyst roles, especially **filter context** and **CALCULATE**.

## [intuition] A measure is a question asked once per cell

Picture a matrix with regions as rows and years as columns. Power BI asks the measure `[Revenue]` **separately for each cell**, each time with different filters: "Revenue where Region = North and Year = 2024". Slicers and page filters add more filters. That set of filters is the **filter context**.

`CALCULATE` lets a measure **change the question**: "Revenue for this cell's region, but for *last year*", or "Revenue for this cell's region, but ignoring the product filter" (for % of total).

## [technical] Core concepts

### Measures vs calculated columns
| | Measure | Calculated column |
|---|---|---|
| Computed | at query time, per filter context | at refresh, per row |
| Stored | no | yes (uses memory) |
| Use for | aggregations, ratios, KPIs | attributes to slice/filter/relate by |
| Context | filter context | row context |

### Aggregators vs iterators
- `SUM(Sales[Amount])`, `AVERAGE`, `MIN`, `MAX`, `COUNTROWS(Sales)`, `DISTINCTCOUNT(Sales[CustomerID])`.
- **Iterators** (`SUMX`, `AVERAGEX`, `MAXX`, `COUNTX`, `RANKX`) loop over a table, evaluate an expression per row (row context), then aggregate: `SUMX(Sales, Sales[Qty] * Sales[Price])`.

### CALCULATE and filter modifiers
```text
Red Revenue       = CALCULATE ( [Revenue], 'Product'[Color] = "Red" )          -- replaces color filter
All Products Rev  = CALCULATE ( [Revenue], REMOVEFILTERS ( 'Product' ) )      -- remove product filters
% of Total        = DIVIDE ( [Revenue], CALCULATE ( [Revenue], ALL ( 'Product' ) ) )
Red (keep)        = CALCULATE ( [Revenue], KEEPFILTERS ( 'Product'[Color] = "Red" ) )  -- intersect
Shipped Revenue   = CALCULATE ( [Revenue], USERELATIONSHIP ( Sales[ShipDate], 'Date'[Date] ) )
```
- `ALL`/`REMOVEFILTERS` remove filters; `ALLEXCEPT(Table, col)` keeps only some; `ALLSELECTED` respects outer slicers (visual totals).
- `FILTER(table, condition)` as an argument for complex conditions (row by row; use sparingly on large tables).

### Context transition
Inside an iterator (row context), calling a measure or `CALCULATE` turns the current row into filters. E.g. `AVERAGEX(VALUES(Customer[ID]), [Revenue])` = average revenue per customer.

### Time intelligence (needs a marked, contiguous Date table)
`TOTALYTD`, `DATESYTD`, `SAMEPERIODLASTYEAR`, `DATEADD('Date'[Date], -1, MONTH)`, `DATESINPERIOD` for rolling windows:
```text
Rolling 3M = CALCULATE ( [Revenue], DATESINPERIOD ( 'Date'[Date], MAX ( 'Date'[Date] ), -3, MONTH ) )
```

### Variables and readability
```text
YoY % =
VAR Cur = [Revenue]
VAR Prev = [Revenue LY]
RETURN DIVIDE ( Cur - Prev, Prev )
```
Variables are evaluated once, make formulas readable and faster.

### Useful patterns
- **% of total / parent**: `DIVIDE([Revenue], CALCULATE([Revenue], ALL(...)))`.
- **Ranking**: `RANKX(ALL('Product'[Name]), [Revenue])`.
- **Top N**: TOPN in a filter or visual-level Top N filter.
- **New vs returning customers**: compare first purchase date with the period.
- **Totals that sum rows**: `SUMX(VALUES('Store'[Store]), [Measure])` when the total must equal the sum of displayed rows (e.g. for non-additive logic).

## [simple] A simple program to start with

In DAX, `CALCULATE` works out a formula again with a different filter.

```python
sales = [("North", 100), ("South", 50), ("North", 200)]

total = sum(amount for region, amount in sales)
north = sum(amount for region, amount in sales if region == "North")

print("SUM(Sales[Amount]) =", total)
print('CALCULATE(SUM(Sales[Amount]), Region = "North") =', north)
print("Share of North:", round(north / total * 100), "%")
```

```output
SUM(Sales[Amount]) = 350
CALCULATE(SUM(Sales[Amount]), Region = "North") = 300
Share of North: 86 %
```

**What it does:** The first line adds everything. The second adds only the rows for North. Dividing one by the other gives the share.

## [example] Worked example: margin done right

Sales has Qty, UnitPrice, UnitCost.
- Wrong: a calculated column `Margin% = (UnitPrice - UnitCost) / UnitPrice` then averaging it → average of ratios.
- Right: `Revenue = SUMX(Sales, Sales[Qty] * Sales[UnitPrice])`, `Cost = SUMX(Sales, Sales[Qty] * Sales[UnitCost])`, `Margin % = DIVIDE([Revenue] - [Cost], [Revenue])` → ratio of sums, correct at every level.

## [python] DAX in practice

### In Power BI: common DAX formulas

```text
Revenue        = SUM ( Sales[Amount] )
Orders         = COUNTROWS ( Sales )
Average order  = DIVIDE ( [Revenue], [Orders] )

Coffee revenue = CALCULATE ( [Revenue], 'Product'[Category] = "Coffee" )
Share of total = DIVIDE ( [Revenue], CALCULATE ( [Revenue], ALL ( 'Product' ) ) )

Last year      = CALCULATE ( [Revenue], SAMEPERIODLASTYEAR ( 'Date'[Date] ) )
Growth         = DIVIDE ( [Revenue] - [Last year], [Last year] )
```

`CALCULATE` works out a measure again with a different filter. Most DAX formulas build on this one idea.

## [python_full] The same idea in Python

Below is how DAX filters work, shown in pandas so you can run it in the browser.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(14)
n = 5000
products = pd.DataFrame({"product": list("ABCDEF"), "category": ["Coffee"] * 3 + ["Tea"] * 3,
                         "price": [3.0, 4.5, 6.0, 2.5, 3.5, 8.0], "cost": [1.0, 1.5, 4.5, 0.8, 1.2, 6.5]})
sales = pd.DataFrame({"date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
                      "product": rng.choice(list("ABCDEF"), n), "region": rng.choice(["North", "South"], n),
                      "qty": rng.integers(1, 6, n)}).merge(products, on="product")
sales["year"] = sales["date"].dt.year

def measure_revenue(ctx):                       # Revenue = SUMX(Sales, Qty * Price)
    d = sales
    for col, val in ctx.items():
        d = d[d[col].isin(val if isinstance(val, list) else [val])]
    return (d["qty"] * d["price"]).sum()

def measure_cost(ctx):
    d = sales
    for col, val in ctx.items():
        d = d[d[col].isin(val if isinstance(val, list) else [val])]
    return (d["qty"] * d["cost"]).sum()

def calculate(measure, ctx, remove=(), set_=None):  # CALCULATE(measure, REMOVEFILTERS(...), col = value)
    new = {k: v for k, v in ctx.items() if k not in remove}
    new.update(set_ or {})
    return measure(new)

rows = []
for cat in ["Coffee", "Tea"]:
    for prod in products.loc[products["category"] == cat, "product"]:
        ctx = {"year": 2024, "region": "North", "category": cat, "product": prod}   # one matrix cell
        rev = measure_revenue(ctx)
        rows.append({
            "category": cat, "product": prod, "Revenue": rev,
            "Share of category": rev / calculate(measure_revenue, ctx, remove=["product"]),   # REMOVEFILTERS(Product[product])
            "Revenue LY": calculate(measure_revenue, ctx, set_={"year": 2023}),               # SAMEPERIODLASTYEAR
            "Margin %": 1 - measure_cost(ctx) / rev,                                           # ratio of sums
        })
cells = pd.DataFrame(rows)
cells["YoY %"] = 100 * (cells["Revenue"] / cells["Revenue LY"] - 1)
print(cells.round(3).to_string(index=False))
print("\nShares sum to 1 within each category:", cells.groupby("category")["Share of category"].sum().round(6).tolist())

# Ratio of sums vs average of row-level ratios (the calculated-column mistake)
ctx = {"year": 2024}
right = 1 - measure_cost(ctx) / measure_revenue(ctx)
wrong = (1 - sales.loc[sales["year"] == 2024, "cost"] / sales.loc[sales["year"] == 2024, "price"]).mean()
print(f"\nMargin % (measure, ratio of sums): {right:.1%} | average of row margins (column): {wrong:.1%}")
```

Every value in the table is the same measure evaluated under a different filter context: "Share of category" removes only the product filter (keeping year, region and category), and "Revenue LY" swaps the year filter — exactly what `REMOVEFILTERS` and `SAMEPERIODLASTYEAR` do inside `CALCULATE`. The final line shows why margin must be a measure: averaging row-level margins weights cheap and expensive products equally and gives a different, wrong answer.

## [mistakes] Common mistakes

- **Calculated columns for aggregations** (wrong totals, bloated models).
- **`SUM(a) * SUM(b)`** where `SUMX(table, a * b)` is needed.
- **`/` instead of `DIVIDE`** → errors on zero denominators.
- **Removing too many filters** (`ALL(Sales)`) when only one column's filter should go.
- **Time intelligence without a proper Date table** or using the fact table's date column.
- **FILTER over entire large tables** inside CALCULATE when a simple column predicate works.
- **Bidirectional relationships** used to "fix" measures, causing ambiguity.

## [summary] Summary

- DAX measures are evaluated per **filter context** (slicers, rows, columns, filters).
- Iterators (SUMX…) create **row context**; CALCULATE modifies filter context and performs context transition.
- Use ALL/REMOVEFILTERS/ALLEXCEPT/KEEPFILTERS deliberately; DIVIDE for ratios; VAR for readability.
- Time intelligence needs a marked, contiguous Date table.
- Compute ratios as ratios of sums; keep aggregations in measures.
