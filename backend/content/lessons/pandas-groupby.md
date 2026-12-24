---
slug: pandas-groupby
summary: "Make groups in Python and calculate something for each one."
difficulty: intermediate
minutes: 50
prerequisites: [da-pandas]
visualizations: []
next: pandas-merge-reshape
tags: [pandas, groupby, agg, transform, filter, split-apply-combine, value_counts, crosstab, cut, qcut]
practice:
  - q: "From orders(customer_id, region, amount), compute per region: number of orders, number of unique customers, total and median amount, using named aggregation."
    solution: "orders.groupby('region').agg(\n    orders=('amount', 'size'),\n    customers=('customer_id', 'nunique'),\n    revenue=('amount', 'sum'),\n    median_order=('amount', 'median'),\n).reset_index()"
  - q: "Add a column with each order's share of its customer's total spend."
    solution: "orders['share_of_customer'] = orders['amount'] / orders.groupby('customer_id')['amount'].transform('sum') — transform returns a value aligned to every row, so no merge is needed."
  - q: "Keep only customers with at least 3 orders (all their rows)."
    solution: "orders.groupby('customer_id').filter(lambda g: len(g) >= 3) — or faster: orders[orders.groupby('customer_id')['amount'].transform('size') >= 3]."
interview:
  - q: "What's the difference between agg, transform and apply in a pandas groupby?"
    a: "agg reduces each group to one row (sum, mean, multiple named aggregations). transform returns an object the same length as the input, broadcasting a group result back to every row — e.g. group mean for demeaning or share of group total. apply runs an arbitrary function on each group DataFrame and can return anything; it's the most flexible but slowest, so prefer built-in agg/transform when possible."
  - q: "How does groupby treat NaN keys by default?"
    a: "Rows whose grouping key is NaN are dropped from the result by default (dropna=True), which can silently remove data — e.g. orders with a missing region disappear from the regional summary. Use groupby(..., dropna=False) or fill the key (fillna('Unknown')) first. Aggregations like mean and sum skip NaN values in the aggregated column."
quiz:
  - kind: mcq
    prompt: "df.groupby('region')['sales'].transform('mean') returns:"
    options: ["One row per region", "A Series with the region mean on every original row", "A scalar", "A DataFrame of regions"]
    answer: 1
    explanation: "transform aligns group results with the original rows."
  - kind: mcq
    prompt: "Which method counts unique values per group?"
    options: ["count", "size", "nunique", "unique"]
    answer: 2
    explanation: "count = non-null values, size = rows (including NaN), nunique = distinct values."
  - kind: mcq
    prompt: "By default, rows with a NaN group key are:"
    options: ["Put in a 'NaN' group", "Dropped from the result", "Raise an error", "Assigned to the first group"]
    answer: 1
    explanation: "Use dropna=False to keep them."
  - kind: mcq
    prompt: "pd.qcut(x, 4) creates:"
    options: ["4 equal-width bins", "4 bins with roughly equal numbers of observations", "4 random groups", "Quarterly dates"]
    answer: 1
    explanation: "qcut uses quantiles; cut uses fixed edges."
---

## [overview] Split-apply-combine
**pandas** is the Python tool for tables. With `groupby` you make groups and calculate something for each group.

"What did we sell in each city?" is one line:

```pysnippet
sales.groupby("city")["amount"].sum()
```

Three things happen: pandas **splits** the rows by city, **adds up** each group, and **puts the results together** in a new small table.

It is the same idea as a pivot table in Excel or `GROUP BY` in SQL.

## [why] Why analysts use it constantly

Every segmented question — revenue by month, conversion by channel, average delivery time by carrier, top products per category, each customer's share of spend — is a groupby. Python adds flexibility beyond SQL and spreadsheets: custom functions, group-wise transforms, and seamless plotting and statistics afterwards.

## [intuition] Three kinds of answers

For a table of orders grouped by customer:
- **Aggregate**: "What is each customer's total?" → one row per customer.
- **Transform**: "Next to each order, show that customer's total" → same rows as before, new column.
- **Filter**: "Keep only customers with 3+ orders" → a subset of the original rows, whole groups kept or dropped.

Choosing the right one avoids awkward merges and loops.

## [technical] The groupby toolkit
### More detail about this topic

`groupby` is pandas' engine for summarising data by category, the equivalent of SQL's `GROUP BY` and spreadsheet pivot tables:

1. **Split** the DataFrame into groups by one or more keys.
2. **Apply** a function to each group — aggregate, transform or filter.
3. **Combine** the results.

```pysnippet
orders.groupby("region").agg(revenue=("amount", "sum"),
                             customers=("customer_id", "nunique"))
```


### Grouping
```pysnippet
df.groupby("region")                       # one key
df.groupby(["region", "channel"])          # several keys -> MultiIndex
df.groupby(df["date"].dt.to_period("M"))    # derived key
df.groupby("region", dropna=False)          # keep NaN keys
df.groupby("region", as_index=False)        # keys as columns
df.groupby("segment", observed=True)        # categoricals: only observed combos
```

### Aggregation
- Single: `.sum()`, `.mean()`, `.median()`, `.size()`, `.count()`, `.nunique()`, `.min()`, `.max()`, `.std()`, `.quantile(0.9)`, `.first()`, `.last()`.
- **Named aggregation** (clear output names):
  ```pysnippet
  df.groupby("region").agg(orders=("order_id", "size"),
                           revenue=("amount", "sum"),
                           p90=("amount", lambda s: s.quantile(0.9)))
  ```
- Ratios: aggregate the components, then divide (`revenue.sum() / orders`), never average ratios.

### Transform
`df["share"] = df["amount"] / df.groupby("customer_id")["amount"].transform("sum")`
Also: group z-scores, rank within group (`groupby(...).rank()`), cumulative sums (`groupby(...).cumsum()`), lagged values (`groupby(...).shift()`), filling missing values with the group median.

### Filter
`df.groupby("customer_id").filter(lambda g: g["amount"].sum() > 500)` — or the faster mask with `transform`.

### Apply
Arbitrary per-group logic: `df.groupby("category").apply(lambda g: g.nlargest(3, "revenue"))`. Flexible but slow; try built-ins first (`sort_values` + `groupby().head(3)` is faster for top-N).

### Counting helpers
- `s.value_counts(normalize=True)` — shares of each value.
- `pd.crosstab(df.region, df.channel, normalize="index")` — two-way table of shares.
- `pd.cut(x, bins=[0, 50, 100, np.inf])` — fixed bins; `pd.qcut(x, 4)` — quartile bins.

### Gotchas
- `count` excludes NaN; `size` includes all rows.
- NaN keys dropped by default.
- Categorical keys show all categories unless `observed=True`.
- Results have the keys as index — `reset_index()` to flatten.

## [simple] A simple program to start with

`groupby` puts equal rows together and calculates something for each group.

```python
import pandas as pd

sales = pd.DataFrame({
    "city": ["Delhi", "Pune", "Delhi", "Pune"],
    "amount": [100, 50, 200, 70],
})
print(sales.groupby("city")["amount"].sum())
print(sales.groupby("city")["amount"].agg(["count", "mean"]))
```

```output
city
Delhi    300
Pune     120
Name: amount, dtype: int64
       count   mean
city               
Delhi      2  150.0
Pune       2   60.0
```

**What it does:** Read it as: "group by city, take the amount, add it up". With `agg` you can ask for several results at once.

## [example] Worked example: customer and channel analysis

Questions about an online shop:
1. Orders, customers, revenue and median order per channel.
2. Each order's share of the customer's lifetime spend.
3. Customers with 3+ orders and their share of revenue.
4. Top 2 products per category.
5. Spend quartiles and channel mix within each quartile.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(10)
n = 1500
orders = pd.DataFrame({
    "order_id": range(1, n + 1),
    "customer_id": rng.integers(1, 400, n),
    "channel": rng.choice(["web", "app", "store", None], n, p=[0.45, 0.35, 0.17, 0.03]),
    "category": rng.choice(["Coffee", "Tea", "Bakery"], n),
    "product": rng.choice(list("ABCDEF"), n),
    "amount": rng.gamma(2.2, 12, n).round(2),
})

# 1. Named aggregation, keeping missing channels visible
by_channel = (orders.assign(channel=orders["channel"].fillna("unknown"))
              .groupby("channel")
              .agg(orders=("order_id", "size"), customers=("customer_id", "nunique"),
                   revenue=("amount", "sum"), median_order=("amount", "median")))
by_channel["aov"] = by_channel["revenue"] / by_channel["orders"]
print(by_channel.round(2), "\n")
print("Rows lost if NaN keys are dropped:", n - orders.groupby("channel")["order_id"].size().sum())

# 2. transform: each order's share of its customer's total
orders["cust_total"] = orders.groupby("customer_id")["amount"].transform("sum")
orders["share_of_customer"] = orders["amount"] / orders["cust_total"]
print("\nShares sum to 1 per customer:",
      np.allclose(orders.groupby("customer_id")["share_of_customer"].sum(), 1))

# 3. filter: repeat customers (3+ orders) and their share of revenue
repeat = orders[orders.groupby("customer_id")["order_id"].transform("size") >= 3]
print(f"Customers with 3+ orders: {repeat['customer_id'].nunique()} of {orders['customer_id'].nunique()}, "
      f"revenue share {repeat['amount'].sum() / orders['amount'].sum():.1%}")

# 4. Top 2 products per category (sort + groupby.head is faster than apply)
prod = orders.groupby(["category", "product"], as_index=False)["amount"].sum()
top2 = prod.sort_values(["category", "amount"], ascending=[True, False]).groupby("category").head(2)
print("\nTop 2 products per category:\n", top2.round(2).to_string(index=False))

# 5. Customer spend quartiles and channel mix in each
cust = orders.groupby("customer_id").agg(spend=("amount", "sum"),
                                         main_channel=("channel", lambda s: s.mode().iat[0] if s.notna().any() else "unknown"))
cust["spend_quartile"] = pd.qcut(cust["spend"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
print("\nChannel mix by spend quartile (row %):")
print((100 * pd.crosstab(cust["spend_quartile"], cust["main_channel"], normalize="index")).round(1))
```

Every pattern is a single expression: named aggregations give readable summaries, `fillna` before grouping keeps the orders with a missing channel instead of silently dropping them, `transform` puts group totals on each row without a merge, and `qcut` + `crosstab` profile customers by spend. The "rows lost" line shows exactly how many orders a plain `groupby("channel")` would have discarded.

## [mistakes] Common mistakes

- **Silently dropping NaN keys** — fill or use `dropna=False`.
- **Averaging ratios** (mean of per-row margins) instead of ratio of sums.
- **Using apply for everything** — slow; prefer agg/transform/vectorised code.
- **count vs size vs nunique** confusion.
- **Merging group results back** when `transform` would do.
- **Forgetting `observed=True`** with categoricals → many empty combinations.
- **MultiIndex confusion** — use `as_index=False` or `reset_index()`.

## [summary] Summary
- `groupby` makes one group for each different value.
- After it, choose a column and a calculation, such as `sum`, `mean` or `count`.
- Use `agg` when you want more than one calculation.
