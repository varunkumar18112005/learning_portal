---
slug: sql-window-functions
summary: "Add running totals and places to your rows, and keep every row."
difficulty: intermediate
minutes: 55
prerequisites: [sql-subqueries-ctes]
visualizations: []
next: sql-conditional-logic
tags: [sql, window functions, over, partition by, row_number, rank, dense_rank, lag, lead, running total, moving average, frames]
practice:
  - q: "Return the top 2 products by revenue in each category from product_sales(category, product, revenue)."
    solution: "WITH ranked AS (\n  SELECT category, product, revenue,\n         ROW_NUMBER() OVER (PARTITION BY category ORDER BY revenue DESC) AS rn\n  FROM product_sales)\nSELECT category, product, revenue FROM ranked WHERE rn <= 2;"
  - q: "From monthly(month, revenue), compute month-over-month growth in %."
    solution: "SELECT month, revenue,\n       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY month)) / LAG(revenue) OVER (ORDER BY month), 1) AS mom_pct\nFROM monthly ORDER BY month;"
  - q: "Keep only the latest record per customer from customer_updates(customer_id, email, updated_at)."
    solution: "WITH r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY updated_at DESC) AS rn FROM customer_updates)\nSELECT customer_id, email, updated_at FROM r WHERE rn = 1;"
  - q: "Compute a 7-day moving average of daily revenue."
    solution: "SELECT day, revenue,\n       AVG(revenue) OVER (ORDER BY day ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS ma7\nFROM daily ORDER BY day;   -- requires one row per day (fill gaps with a date spine first)"
interview:
  - q: "Explain ROW_NUMBER, RANK and DENSE_RANK."
    a: "All number rows within a partition by an ordering. ROW_NUMBER gives unique consecutive numbers (ties broken arbitrarily unless you add a tie-breaker). RANK gives ties the same number and skips the following ranks (1, 1, 3). DENSE_RANK gives ties the same number without gaps (1, 1, 2). Use ROW_NUMBER for deduplication/top-1, DENSE_RANK for 'Nth highest value' questions."
  - q: "What's the difference between ROWS and RANGE frames?"
    a: "ROWS counts physical rows (ROWS BETWEEN 6 PRECEDING AND CURRENT ROW = this row and the 6 before). RANGE works on values of the ORDER BY column, so all peers with the same value are included together; the default frame with ORDER BY is RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, which makes running totals jump over tied rows. Specify ROWS explicitly for running totals and moving averages."
quiz:
  - kind: mcq
    prompt: "Window functions differ from GROUP BY because they:"
    options: ["Are slower", "Keep every input row", "Can't use ORDER BY", "Only work on numbers"]
    answer: 1
    explanation: "They add a computed column without collapsing rows."
  - kind: mcq
    prompt: "Scores 90, 90, 80 ranked by RANK() descending give:"
    options: ["1, 2, 3", "1, 1, 2", "1, 1, 3", "2, 2, 3"]
    answer: 2
    explanation: "RANK skips after ties; DENSE_RANK would give 1, 1, 2."
  - kind: mcq
    prompt: "LAG(revenue) OVER (ORDER BY month) returns:"
    options: ["Next month's revenue", "Previous month's revenue", "Total revenue", "The first month's revenue"]
    answer: 1
    explanation: "LEAD looks forward."
  - kind: mcq
    prompt: "Why can't you write WHERE ROW_NUMBER() OVER (...) = 1 directly?"
    options: ["It's allowed everywhere", "Window functions are computed after WHERE, so filter in an outer query/CTE (or QUALIFY where supported)", "ROW_NUMBER needs GROUP BY", "Only HAVING can use it"]
    answer: 1
    explanation: "Snowflake/BigQuery/DuckDB support QUALIFY as a shortcut."
  - kind: mcq
    prompt: "revenue / SUM(revenue) OVER (PARTITION BY region) gives:"
    options: ["Running total", "Each row's share of its region's total", "Rank", "Moving average"]
    answer: 1
    explanation: "An empty ORDER BY inside OVER means the whole partition."
---

## [overview] What are window functions?
`GROUP BY` turns many rows into one. Sometimes you want to **keep every row** and still see a total next to it. A **window function** does that.

```sql
SELECT day, amount, SUM(amount) OVER (ORDER BY day) AS total_so_far
FROM sales;
```

The word `OVER` makes it a window function. Here each day also shows the total up to that day.

You can also use it to give each row a place (1st, 2nd, 3rd) or to look at the row before.

## [why] Why analysts love them

Window functions solve many of the most common analytical tasks in one readable query:
- top N per group, latest record per entity (deduplication),
- running totals, moving averages, cumulative shares,
- period-over-period change (MoM, YoY),
- percent of total, rank, percentile buckets,
- sessionisation and gaps between events.

They're a staple of analyst interviews for exactly this reason.

## [intuition] Looking through a window at your neighbours

Imagine the result table sorted by region and month. For each row, you open a "window" onto some of the other rows:
- `PARTITION BY region` — only rows of the same region are visible.
- `ORDER BY month` — they're lined up in time.
- `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` — you look at yourself and the two rows before you.

The function (SUM, AVG, LAG…) is computed over what's visible, and the answer is written next to **your** row. Every row keeps its identity.

## [technical] Function families and frames
### More detail about this topic

A **window function** computes a value for each row using a set of related rows — its **window** — *without collapsing* the rows like `GROUP BY` does.

```sql
SELECT region, month, revenue,
       SUM(revenue) OVER (PARTITION BY region)                       AS region_total,
       revenue * 1.0 / SUM(revenue) OVER (PARTITION BY region)       AS share_of_region,
       RANK() OVER (PARTITION BY month ORDER BY revenue DESC)        AS rank_in_month,
       LAG(revenue) OVER (PARTITION BY region ORDER BY month)        AS prev_month,
       SUM(revenue) OVER (PARTITION BY region ORDER BY month
                          ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total
FROM monthly_sales;
```

`OVER (...)` defines the window: **PARTITION BY** (groups), **ORDER BY** (order inside each group) and an optional **frame** (which rows around the current one).


### Ranking
| Function | Ties (90, 90, 80) |
|---|---|
| `ROW_NUMBER()` | 1, 2, 3 (arbitrary order among ties) |
| `RANK()` | 1, 1, 3 |
| `DENSE_RANK()` | 1, 1, 2 |
| `NTILE(4)` | splits rows into 4 buckets (quartiles) |
| `PERCENT_RANK()`, `CUME_DIST()` | relative position 0–1 |

### Offset / value
- `LAG(col, n, default)` / `LEAD(col, n, default)` — value n rows before/after.
- `FIRST_VALUE(col)`, `LAST_VALUE(col)`, `NTH_VALUE(col, n)` — mind the frame (LAST_VALUE needs `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`).

### Aggregates as windows
`SUM`, `AVG`, `COUNT`, `MIN`, `MAX` with `OVER (...)`.

### Frames
- `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` — running total.
- `ROWS BETWEEN 6 PRECEDING AND CURRENT ROW` — 7-row moving window.
- `ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING` — centred smoothing.
- Default when ORDER BY is present: `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` — ties ("peers") are included together. Specify `ROWS` explicitly to avoid surprises.
- Moving windows over **rows** assume no gaps — fill missing days with a date spine first.

### Execution order and filtering
Window functions are computed after WHERE/GROUP BY/HAVING and before ORDER BY/LIMIT. To filter on them, wrap in a CTE (or use `QUALIFY` in Snowflake, BigQuery, DuckDB).

### Windows over aggregates
You can window over a grouped result: `SUM(SUM(amount)) OVER ()` gives the grand total next to each group — useful for shares.

## [simple] A simple program to start with

A window function calculates over many rows but keeps every row.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE sales (day INTEGER, amount INTEGER)")
db.execute("INSERT INTO sales VALUES (1, 100), (2, 50), (3, 70)")

query = """
SELECT day, amount, SUM(amount) OVER (ORDER BY day) AS total_so_far
FROM sales
"""
for row in db.execute(query):
    print(row)
```

```output
(1, 100, 100)
(2, 50, 150)
(3, 70, 220)
```

**What it does:** `GROUP BY` would give one total. `OVER` gives a running total on every row: 100, then 150, then 220.

## [example] Worked example: a monthly regional report

From `sales(region, month, revenue)` produce, in one query: MoM growth per region, running year-to-date revenue, each region's share of the month's total, and the region rank within the month. Then filter to each month's top region with a CTE.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE sales (region TEXT, month TEXT, revenue REAL);
INSERT INTO sales VALUES
 ('North','2024-01',120), ('North','2024-02',135), ('North','2024-03',150), ('North','2024-04',140),
 ('South','2024-01',100), ('South','2024-02',100), ('South','2024-03',130), ('South','2024-04',160),
 ('West', '2024-01', 80), ('West', '2024-02', 95), ('West', '2024-03',150), ('West', '2024-04', 90);
CREATE TABLE scores (player TEXT, score INT);
INSERT INTO scores VALUES ('A',90), ('B',90), ('C',80), ('D',70);
""")

print("region | month | revenue | prev | mom% | running | share% | rank")
for r in con.execute("""
    SELECT region, month, revenue,
           LAG(revenue) OVER w AS prev,
           ROUND(100.0 * (revenue - LAG(revenue) OVER w) / LAG(revenue) OVER w, 1) AS mom_pct,
           SUM(revenue) OVER (PARTITION BY region ORDER BY month
                              ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running,
           ROUND(100.0 * revenue / SUM(revenue) OVER (PARTITION BY month), 1) AS share_pct,
           RANK() OVER (PARTITION BY month ORDER BY revenue DESC) AS rnk
    FROM sales
    WINDOW w AS (PARTITION BY region ORDER BY month)
    ORDER BY region, month"""):
    print(" | ".join("" if v is None else str(v) for v in r))

print("\nTop region per month (filter on a window via CTE):")
print(con.execute("""WITH r AS (SELECT month, region, revenue,
                        ROW_NUMBER() OVER (PARTITION BY month ORDER BY revenue DESC, region) AS rn FROM sales)
                     SELECT month, region, revenue FROM r WHERE rn = 1 ORDER BY month""").fetchall())

print("\nRanking functions on ties:")
for r in con.execute("""SELECT player, score, ROW_NUMBER() OVER (ORDER BY score DESC, player) AS row_num,
                        RANK() OVER (ORDER BY score DESC) AS rnk, DENSE_RANK() OVER (ORDER BY score DESC) AS dense
                        FROM scores"""):
    print("  ", r)

print("\nRunning total: default RANGE frame vs explicit ROWS frame on tied months:")
con.executescript("""CREATE TABLE daily (day TEXT, amount INT);
INSERT INTO daily VALUES ('d1',10), ('d2',20), ('d2',5), ('d3',30);""")
for r in con.execute("""SELECT day, amount,
        SUM(amount) OVER (ORDER BY day) AS default_range,
        SUM(amount) OVER (ORDER BY day ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rows_frame
        FROM daily"""):
    print("  ", r)
```

Read the last table carefully: with the **default RANGE frame**, both `d2` rows show 35, because rows with the same ORDER BY value are "peers" and are added together. The **ROWS frame** gives a true row-by-row running total. Also note West's March spike: share-of-month and rank expose it immediately, while the LAG column shows the reversal in April.

## [mistakes] Common mistakes

- **Filtering on a window function in WHERE** — use a CTE or QUALIFY.
- **Relying on the default frame** for running totals with duplicate ORDER BY values.
- **Moving averages over rows with gaps** — fill missing dates first.
- **ROW_NUMBER without a tie-breaker** — non-deterministic results between runs.
- **LAST_VALUE returning the current row** — the default frame ends at the current row.
- **Integer division** in shares and growth — multiply by 1.0 / 100.0.

## [summary] Summary
- A window function adds a result to each row and keeps all the rows.
- `ORDER BY` inside `OVER` sets the order, and `PARTITION BY` starts again for each group.
- `RANK` gives places, and `LAG` shows the value from the row before.
