---
slug: sql-aggregation
summary: Summarising data with SQL — aggregate functions (COUNT, SUM, AVG, MIN, MAX), COUNT(*) vs COUNT(col) vs COUNT(DISTINCT), GROUP BY on one or many columns, HAVING, the logical order of execution, ratios and averages done correctly, and ROLLUP-style subtotals.
difficulty: beginner
minutes: 45
prerequisites: [sql-filtering-sorting]
visualizations: []
next: sql-joins
tags: [sql, group by, having, count, sum, avg, count distinct, aggregation, rollup]
practice:
  - q: "From orders(order_id, customer_id, status, amount, order_date), return for each month of 2024: number of orders, number of distinct customers, revenue from paid orders and average paid order value."
    solution: "SELECT strftime('%Y-%m', order_date) AS month,\n       COUNT(*) AS orders,\n       COUNT(DISTINCT customer_id) AS customers,\n       SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END) AS paid_revenue,\n       AVG(CASE WHEN status = 'paid' THEN amount END) AS avg_paid_order\nFROM orders\nWHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'\nGROUP BY month\nORDER BY month;"
  - q: "List customers who placed at least 3 orders and spent more than 500 in total."
    solution: "SELECT customer_id, COUNT(*) AS n_orders, SUM(amount) AS total\nFROM orders\nGROUP BY customer_id\nHAVING COUNT(*) >= 3 AND SUM(amount) > 500\nORDER BY total DESC;"
  - q: "Why might AVG(discount) differ from SUM(discount)/COUNT(*)?"
    solution: "AVG ignores NULLs, so it divides by the number of non-NULL discounts; SUM/COUNT(*) divides by all rows, treating NULL as 0. Which is right depends on whether NULL means 'no discount' (use COALESCE(discount, 0)) or 'unknown'."
interview:
  - q: "What's the difference between COUNT(*), COUNT(column) and COUNT(DISTINCT column)?"
    a: "COUNT(*) counts rows. COUNT(column) counts rows where that column is not NULL. COUNT(DISTINCT column) counts unique non-NULL values. For example, on an orders table COUNT(*) is the number of orders, COUNT(coupon_code) the number of orders with a coupon, and COUNT(DISTINCT customer_id) the number of customers who ordered."
  - q: "Can you select a column that's not in GROUP BY?"
    a: "Standard SQL says no — every selected column must be grouped or aggregated, because a group may contain several different values. PostgreSQL enforces this (except for columns functionally dependent on a grouped primary key); SQLite and old MySQL modes allow it but return an arbitrary row's value, which is a bug waiting to happen. Aggregate it (MIN/MAX) or add it to GROUP BY."
quiz:
  - kind: mcq
    prompt: "COUNT(email) counts:"
    options: ["All rows", "Rows where email is not NULL", "Distinct emails", "Rows where email is NULL"]
    answer: 1
    explanation: "Aggregates other than COUNT(*) ignore NULLs."
  - kind: mcq
    prompt: "Which clause filters groups after aggregation?"
    options: ["WHERE", "HAVING", "ORDER BY", "GROUP BY"]
    answer: 1
    explanation: "HAVING can use aggregate expressions."
  - kind: mcq
    prompt: "Average order value per customer segment should be computed as:"
    options: ["AVG of per-customer averages", "SUM(amount) / COUNT(orders) within each segment", "MAX(amount)", "COUNT(DISTINCT amount)"]
    answer: 1
    explanation: "An average of averages weights small customers the same as large ones."
  - kind: numeric
    prompt: "Amounts in a group are 10, NULL, 30. What does AVG(amount) return?"
    answer: 20
    tolerance: 0
    explanation: "NULL is ignored: (10 + 30) / 2."
  - kind: mcq
    prompt: "In the logical order of a query, GROUP BY runs:"
    options: ["Before WHERE", "After WHERE and before HAVING", "After ORDER BY", "After LIMIT"]
    answer: 1
    explanation: "FROM → WHERE → GROUP BY → HAVING → SELECT → ORDER BY → LIMIT."
---

## [overview] From rows to summaries

Aggregation collapses many rows into summary values. Combined with `GROUP BY`, it produces one row per group:

```sql
SELECT region,
       COUNT(*)                    AS orders,
       COUNT(DISTINCT customer_id) AS customers,
       SUM(amount)                 AS revenue,
       ROUND(AVG(amount), 2)       AS avg_order
FROM orders
WHERE status = 'paid'
GROUP BY region
HAVING SUM(amount) > 1000
ORDER BY revenue DESC;
```

This single pattern answers a huge share of business questions: revenue by month, customers by country, tickets by category, conversion by channel.

## [why] Why it matters

Dashboards, KPI reports and almost every analysis rest on aggregation. Getting it right requires understanding subtle points — how NULLs are treated, the difference between counting rows and counting entities, and how to compute ratios and averages correctly. These are exactly the points interviewers test.

## [intuition] Split → apply → combine

`GROUP BY` does three things:
1. **Split** the rows into groups that share the same values of the grouping columns.
2. **Apply** an aggregate function within each group.
3. **Combine** the results into one row per group.

`WHERE` filters rows *before* the split; `HAVING` filters groups *after* the combine.

## [technical] Aggregation reference

### Functions
| Function | Notes |
|---|---|
| `COUNT(*)` | rows |
| `COUNT(col)` | non-NULL values |
| `COUNT(DISTINCT col)` | unique non-NULL values |
| `SUM`, `AVG`, `MIN`, `MAX` | ignore NULLs; `SUM` of no rows is NULL (wrap in `COALESCE(...,0)`) |
| `STDDEV`, `VARIANCE` | not in SQLite; available in PostgreSQL, BigQuery, Snowflake |
| `GROUP_CONCAT` / `STRING_AGG` | concatenate values |

### GROUP BY rules
- Every selected column must be grouped or aggregated.
- Group by expressions: `GROUP BY strftime('%Y-%m', order_date)` (or `DATE_TRUNC('month', ...)` in PostgreSQL).
- Many databases allow `GROUP BY 1, 2` (column positions) — convenient but fragile.

### HAVING vs WHERE
- `WHERE status = 'paid'` — row filter (faster; reduces rows before grouping).
- `HAVING COUNT(*) >= 3` — group filter.

### Ratios and averages done right
- **Ratio of sums**, not average of ratios: margin = `SUM(profit) / SUM(revenue)`.
- **Integer division**: in SQLite/PostgreSQL `3/4 = 0`. Multiply by `1.0` or `CAST` first.
- **Division by zero**: `x / NULLIF(y, 0)`.
- **Weighted averages**: `SUM(price * qty) / SUM(qty)`.

### Subtotals
- PostgreSQL/SQL Server/BigQuery: `GROUP BY ROLLUP(region, category)` adds subtotal and grand-total rows; `GROUPING SETS` and `CUBE` generalise it.
- In SQLite, combine queries with `UNION ALL`.

## [simple] A simple program to start with

`GROUP BY` makes groups, and then you can count or add up each group.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (city TEXT, amount INTEGER)")
db.execute("INSERT INTO orders VALUES ('Delhi', 100), ('Pune', 50), ('Delhi', 200)")

query = """
SELECT city, COUNT(*), SUM(amount)
FROM orders
GROUP BY city
"""
for city, count, total in db.execute(query):
    print(city, "- orders:", count, "- total:", total)
```

```output
Delhi - orders: 2 - total: 300
Pune - orders: 1 - total: 50
```

**What it does:** Three rows become two, one for each city. `COUNT(*)` counts the rows and `SUM` adds the amounts.

## [example] Worked example: a monthly scorecard

Question: "For each month, how many orders and distinct customers did we have, what was paid revenue, and what share of orders used a coupon?"

```sql
SELECT strftime('%Y-%m', order_date)                    AS month,
       COUNT(*)                                        AS orders,
       COUNT(DISTINCT customer_id)                     AS customers,
       SUM(CASE WHEN status = 'paid' THEN amount END)  AS paid_revenue,
       ROUND(100.0 * COUNT(coupon) / COUNT(*), 1)       AS coupon_pct
FROM orders
GROUP BY month
ORDER BY month;
```

`COUNT(coupon)` counts only orders where a coupon was used; `100.0` avoids integer division.

## [python_full] Full program (longer)

```python
import sqlite3
import numpy as np

rng = np.random.default_rng(4)
con = sqlite3.connect(":memory:")
con.execute("""CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INT, region TEXT,
               status TEXT, amount REAL, coupon TEXT, order_date TEXT)""")
rows = []
for i in range(1, 301):
    cust = int(rng.integers(1, 80))
    region = ["North", "South", "West"][cust % 3]
    status = "paid" if rng.random() < 0.9 else "refunded"
    amount = round(float(rng.gamma(2, 40)), 2)
    coupon = "SPRING" if rng.random() < 0.25 else None
    day = f"2024-{int(rng.integers(1, 4)):02d}-{int(rng.integers(1, 29)):02d}"
    rows.append((i, cust, region, status, amount, coupon, day))
con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", rows)

print("month   | orders | customers | paid_revenue | coupon_%")
for r in con.execute("""
    SELECT strftime('%Y-%m', order_date) AS month, COUNT(*), COUNT(DISTINCT customer_id),
           ROUND(SUM(CASE WHEN status = 'paid' THEN amount END), 2),
           ROUND(100.0 * COUNT(coupon) / COUNT(*), 1)
    FROM orders GROUP BY month ORDER BY month"""):
    print(" | ".join(str(x) for x in r))

print("\nRegions with > 25 distinct customers (HAVING):")
print(con.execute("""SELECT region, COUNT(DISTINCT customer_id) AS customers FROM orders
                     GROUP BY region HAVING COUNT(DISTINCT customer_id) > 25""").fetchall())

# Trap 1: integer division
print("\nInteger division 3/4:", con.execute("SELECT 3/4, 3*1.0/4").fetchone())

# Trap 2: average of per-customer averages vs overall average order value
overall = con.execute("SELECT AVG(amount) FROM orders").fetchone()[0]
avg_of_avgs = con.execute("""SELECT AVG(cust_avg) FROM
                             (SELECT customer_id, AVG(amount) AS cust_avg FROM orders GROUP BY customer_id)""").fetchone()[0]
print(f"Average order value: {overall:.2f} | average of customer averages: {avg_of_avgs:.2f}")

# Trap 3: COUNT(*) vs COUNT(col) vs COUNT(DISTINCT col)
print("COUNT(*), COUNT(coupon), COUNT(DISTINCT customer_id):",
      con.execute("SELECT COUNT(*), COUNT(coupon), COUNT(DISTINCT customer_id) FROM orders").fetchone())

# Subtotals without ROLLUP: UNION ALL
print("\nRevenue by region with a grand total:")
for r in con.execute("""SELECT region, ROUND(SUM(amount), 2) FROM orders GROUP BY region
                        UNION ALL SELECT 'TOTAL', ROUND(SUM(amount), 2) FROM orders"""):
    print("  ", r)
```

The output makes the traps concrete: `3/4` is `0` in integer arithmetic, the "average of averages" differs from the true average order value (each customer counts equally regardless of how many orders they placed), and the three COUNT variants answer three different questions.

## [mistakes] Common mistakes

- Selecting non-aggregated columns not in GROUP BY (SQLite silently picks a value).
- Filtering aggregates in WHERE (`WHERE SUM(x) > 10` is an error — use HAVING).
- Integer division in rates; division by zero — use `1.0 *` and `NULLIF`.
- Averages of averages and averages of ratios.
- `COUNT(*)` when you meant distinct customers.
- `SUM` returning NULL for empty groups — `COALESCE(SUM(x), 0)`.

## [summary] Summary

- `GROUP BY` = split → apply → combine; `WHERE` filters rows before, `HAVING` filters groups after.
- `COUNT(*)`, `COUNT(col)`, `COUNT(DISTINCT col)` answer different questions; aggregates ignore NULLs.
- Compute ratios as ratios of sums; avoid integer division and divide-by-zero.
- Use ROLLUP/GROUPING SETS (or UNION ALL) for subtotals.
