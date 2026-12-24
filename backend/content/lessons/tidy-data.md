---
slug: tidy-data
summary: "The simple table shape that makes data easy to filter, add up and chart."
difficulty: beginner
minutes: 40
prerequisites: [da-data-types]
visualizations: []
next: spreadsheet-fundamentals
tags: [tidy data, grain, wide format, long format, melt, normalization, table design, data modeling]
practice:
  - q: "A sheet has columns: Product, Jan Sales, Feb Sales, Mar Sales. Is it tidy? How would you restructure it?"
    solution: "No — the month is a variable stored in the column headers. Tidy version: three columns Product, Month, Sales with one row per product-month (12 rows for 4 products × 3 months). In pandas: df.melt(id_vars='Product', var_name='Month', value_name='Sales'); in Excel/Power Query: Unpivot Columns."
  - q: "A column 'Customer' contains values like 'Ana Silva (Lisbon)'. What's untidy and how do you fix it?"
    solution: "Two variables (name and city) share one column. Split into Customer_Name and City (Text to Columns / str.extract), so each can be filtered, grouped and joined separately."
  - q: "State the grain of: (a) a table with one row per order line, (b) a daily sales summary by store."
    solution: "(a) one row per order line (order_id + line_number) — a single product within an order. (b) one row per store per day."
interview:
  - q: "What is tidy data and why does it matter?"
    a: "Tidy data (Hadley Wickham) means each variable is a column, each observation is a row and each type of observational unit is a table. It matters because tools — SQL, pandas, pivot tables, BI tools — assume it: filtering, grouping, joining and charting become simple and consistent. Messy layouts (values in headers, merged cells, multiple variables in one column, totals mixed with data) force manual work and cause errors."
  - q: "What does the 'grain' of a table mean?"
    a: "The grain is what a single row represents — e.g. one order, one order line, one customer per day. Knowing the grain tells you which aggregations are valid and how joins will behave; joining tables of different grain without aggregating first causes duplicated rows and double counting."
quiz:
  - kind: mcq
    prompt: "In tidy data, each column is:"
    options: ["A time period", "A variable", "An observation", "A chart"]
    answer: 1
    explanation: "Each row is an observation; each column a variable."
  - kind: mcq
    prompt: "Which layout is NOT tidy?"
    options: ["date, store, sales", "store, sales_2023, sales_2024", "order_id, product_id, quantity", "customer_id, signup_date, country"]
    answer: 1
    explanation: "Year is a variable stored in headers."
  - kind: mcq
    prompt: "Converting wide columns into rows is called:"
    options: ["Pivoting / spreading", "Melting / unpivoting", "Joining", "Filtering"]
    answer: 1
    explanation: "melt (pandas) or Unpivot (Power Query)."
  - kind: mcq
    prompt: "Why should you remove 'Total' rows from a raw data table?"
    options: ["They make the file larger", "They get double counted when the data is summed or pivoted", "They are always wrong", "Excel cannot read them"]
    answer: 1
    explanation: "Totals belong in reports, not in data tables."
---

## [overview] What is tidy data?
**Tidy data** is a table with a simple shape:

- Each **column** is one kind of information, such as shop, month or sales.
- Each **row** is one record, such as "Shop A, January, 10".

A table with one column for each month looks nice on paper, but it is hard to filter and add up. In a tidy table, the month is just one column, and every tool can work with it.

## [why] Why it matters

Spreadsheets are often built for **human reading**: months across the top, merged header cells, subtotals between groups, colour-coded status. That's fine for a printed report, but terrible for analysis:

- You can't filter or group by "month" if months are column headers.
- Subtotals get double counted when you sum a column.
- Merged cells break sorting and copying.
- Colour carries information no formula can read.

Restructuring into tidy form once makes every later step — pivots, charts, joins, dashboards — simple and reliable.

## [intuition] Report layout vs data layout

**Messy (report layout)**:

| Region | Jan | Feb | Mar |
|---|---|---|---|
| North | 120 | 135 | 150 |
| South | 90 | 95 | 110 |
| **Total** | **210** | **230** | **260** |

**Tidy (data layout)**:

| region | month | sales |
|---|---|---|
| North | Jan | 120 |
| North | Feb | 135 |
| ... | ... | ... |

The tidy version is longer, but any summary — by region, by month, a chart, a filter — is one pivot away. The report layout is an **output** you produce from tidy data, never the storage format.

## [technical] Principles and common problems
### More detail about this topic

**Tidy data** is a standard way of arranging data in tables, described by statistician Hadley Wickham:

1. **Each variable is a column.**
2. **Each observation is a row.**
3. **Each type of observational unit is a table.**

Plus the related idea of **grain**: a clear statement of what one row represents ("one row per order line", "one row per customer per day").

Tidy tables work naturally with SQL, pandas, pivot tables and BI tools. Messy tables — the kind made for printing — require manual work every time.


### Five common messy patterns (and fixes)

| Problem | Example | Fix |
|---|---|---|
| Values as column headers | `Jan`, `Feb`, `Mar` columns | **Melt / unpivot** to `month`, `value` |
| Multiple variables in one column | `"M_25-34"` (gender + age) | **Split** into two columns |
| Variables stored in rows | a `metric` column with "price"/"qty" rows | **Pivot / spread** to columns |
| Several observational units in one table | customer details repeated on each order | **Split into tables** (customers, orders) and join by key |
| Totals, notes and blank rows in data | "Total", "*provisional" | **Remove**; compute totals in reports |

### Grain
State the grain of every table you create or use:
- `orders`: one row per order (`order_id`).
- `order_items`: one row per order line (`order_id`, `line_no`).
- `daily_store_sales`: one row per store per day.

Aggregations and joins only make sense when you know the grain. Joining `orders` (per order) to `order_items` (per line) repeats each order's values once per line — summing order-level shipping fees after that join double counts.

### Wide vs long
- **Long (tidy)** format: one row per observation — best for storage, analysis, BI tools.
- **Wide** format: one column per category — sometimes needed for specific outputs (a report table, a correlation matrix, model features). Convert with **pivot**.

### Table design checklist
- One header row with short, consistent, machine-friendly names (`order_date`, not `Order Date (UTC!!)`).
- One data type per column; dates stored as real dates.
- A unique **key** column.
- No merged cells, no blank rows/columns, no totals, no colour-as-data.
- Codes and lookup values in separate tables (products, regions).

## [simple] A simple program to start with

In tidy data, each row is one fact. It is easier to work with.

```python
import pandas as pd

wide = pd.DataFrame({"shop": ["A", "B"], "Jan": [10, 20], "Feb": [30, 40]})
tidy = wide.melt(id_vars="shop", var_name="month", value_name="sales")

print(tidy)
print("Total for Feb:", tidy[tidy["month"] == "Feb"]["sales"].sum())
```

```output
  shop month  sales
0    A   Jan     10
1    B   Jan     20
2    A   Feb     30
3    B   Feb     40
Total for Feb: 70
```

**What it does:** `melt` turns the month columns into rows. Now each row says: this shop, this month, this amount.

## [example] Worked example: tidying a sales report

A regional manager sends a sheet with months as columns, a "Total" row, and a column mixing product and size ("Latte-L"). Steps:

1. Remove the total row.
2. Split "Latte-L" into `product` and `size`.
3. Melt months into rows.
4. Convert month names to real dates.
5. Now any question is a simple group-by — and the totals can be **checked** against the original total row.

## [python_full] Full program (longer)

```python
import pandas as pd

messy = pd.DataFrame({
    "Item":  ["Latte-L", "Latte-M", "Mocha-L", "Mocha-M", "Total"],
    "Jan":   [120, 80, 60, 40, 300],
    "Feb":   [130, 85, 55, 45, 315],
    "Mar":   [150, 90, 70, 50, 360],
})
print("Messy:\n", messy, "\n")

# 1. Keep the report total aside for a reconciliation check, then drop it
report_total = messy.loc[messy["Item"] == "Total", ["Jan", "Feb", "Mar"]].sum(axis=1).item()
data = messy[messy["Item"] != "Total"].copy()

# 2. Split two variables stored in one column
data[["product", "size"]] = data["Item"].str.split("-", expand=True)
data = data.drop(columns="Item")

# 3. Melt month columns into rows (wide -> long)
tidy = data.melt(id_vars=["product", "size"], var_name="month", value_name="units")

# 4. Real dates instead of month names
tidy["month"] = pd.to_datetime("2024-" + tidy["month"], format="%Y-%b")
print("Tidy (first rows):\n", tidy.head(6), "\n")
print("Grain: one row per product x size x month ->", len(tidy), "rows")

# 5. Any summary is now one line - and totals reconcile with the report
print("\nUnits by product:\n", tidy.groupby("product")["units"].sum())
print("\nReconciles with report total:", tidy["units"].sum() == report_total)

# Going back to wide for a presentation table is a pivot
print("\n", tidy.pivot_table(index="product", columns=tidy["month"].dt.strftime("%b"),
                             values="units", aggfunc="sum")[["Jan", "Feb", "Mar"]])
```

The reconciliation check at the end is a habit worth building: after restructuring, confirm the grand total matches the source. If it doesn't, a row was lost or duplicated.

## [mistakes] Common mistakes

- **Storing data in report layout** and re-building pivots by hand every month.
- **Leaving total or subtotal rows** in the data and double counting them.
- **Mixed types in one column** — numbers and text like "n/a" or "approx 50".
- **Encoding meaning in formatting** (red cells = overdue) instead of a status column.
- **Not stating the grain**, leading to double counting after joins.

## [summary] Summary
- One kind of information in each column, one record in each row.
- Know what one row means before you use a table.
- Keep data tidy, and make the nice-looking report from it at the end.
