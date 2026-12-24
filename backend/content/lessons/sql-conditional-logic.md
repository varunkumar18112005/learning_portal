---
slug: sql-conditional-logic
summary: Conditional logic in SQL — searched and simple CASE expressions, bucketing and labelling, conditional aggregation (pivoting rows into columns with SUM(CASE…)/FILTER), COALESCE and NULLIF, safe division, boolean flags, and custom sort orders.
difficulty: intermediate
minutes: 40
prerequisites: [sql-window-functions]
visualizations: []
next: sql-dates-strings
tags: [sql, case when, conditional aggregation, pivot, coalesce, nullif, filter clause, bucketing]
practice:
  - q: "Label each order 'Small' (< 50), 'Medium' (50–199) or 'Large' (≥ 200) and count orders per label."
    solution: "SELECT CASE WHEN amount >= 200 THEN 'Large'\n            WHEN amount >= 50 THEN 'Medium'\n            ELSE 'Small' END AS size_band,\n       COUNT(*) AS orders\nFROM orders GROUP BY size_band;"
  - q: "Pivot revenue by region into one row per month with columns north, south, west."
    solution: "SELECT month,\n  SUM(CASE WHEN region = 'North' THEN revenue ELSE 0 END) AS north,\n  SUM(CASE WHEN region = 'South' THEN revenue ELSE 0 END) AS south,\n  SUM(CASE WHEN region = 'West'  THEN revenue ELSE 0 END) AS west\nFROM sales GROUP BY month ORDER BY month;"
  - q: "Compute the refund rate per product safely, returning NULL when a product has no orders."
    solution: "SELECT product_id,\n  1.0 * SUM(CASE WHEN status = 'refunded' THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0) AS refund_rate\nFROM orders GROUP BY product_id;"
interview:
  - q: "What is conditional aggregation and when do you use it?"
    a: "It's putting a CASE expression inside an aggregate — SUM(CASE WHEN condition THEN value ELSE 0 END) or COUNT(CASE WHEN ... THEN 1 END) — to compute several filtered metrics in one pass: e.g. paid revenue, refunded revenue and refund rate per month in one query, or pivoting categories into columns. PostgreSQL also supports the cleaner FILTER clause: SUM(amount) FILTER (WHERE status = 'paid')."
  - q: "What's the difference between COALESCE and NULLIF?"
    a: "COALESCE(a, b, c) returns the first non-NULL argument — used to substitute defaults (COALESCE(discount, 0)). NULLIF(a, b) returns NULL if a equals b, otherwise a — mainly used to avoid division by zero: x / NULLIF(y, 0) returns NULL instead of an error."
quiz:
  - kind: mcq
    prompt: "A CASE expression without ELSE returns what when no condition matches?"
    options: ["0", "An error", "NULL", "The first value"]
    answer: 2
    explanation: "Add ELSE when NULL isn't what you want."
  - kind: mcq
    prompt: "COUNT(CASE WHEN status = 'paid' THEN 1 END) counts:"
    options: ["All rows", "Paid rows", "Non-paid rows", "NULL rows"]
    answer: 1
    explanation: "Non-matching rows produce NULL, which COUNT ignores."
  - kind: mcq
    prompt: "WHEN conditions in a searched CASE are evaluated:"
    options: ["All at once, last match wins", "In order; the first TRUE one wins", "Randomly", "Alphabetically"]
    answer: 1
    explanation: "Order your conditions from most to least specific."
  - kind: mcq
    prompt: "100 / NULLIF(0, 0) returns:"
    options: ["0", "An error", "NULL", "100"]
    answer: 2
    explanation: "NULLIF turns the zero into NULL, so the division yields NULL."
---

## [overview] If-then logic inside queries

SQL's `CASE` expression is its if-then-else:

```sql
CASE
    WHEN amount >= 200 THEN 'Large'
    WHEN amount >= 50  THEN 'Medium'
    ELSE 'Small'
END
```

It can appear anywhere an expression can: SELECT, WHERE, GROUP BY, ORDER BY — and **inside aggregates**, which unlocks *conditional aggregation*. Together with `COALESCE` and `NULLIF`, it handles labelling, bucketing, pivoting, defaults and safe division.

## [why] Why it matters

Business logic is full of rules: segments, tiers, status mappings, "count only paid orders", "treat missing discount as zero". Without CASE you'd need many separate queries and manual stitching. With it, one query can produce a full scorecard: paid revenue, refunds, refund rate, large-order share — per month, in one pass over the data.

## [intuition] Sorting mail into labelled trays

CASE is a mail sorter: each letter (row) is checked against rules in order and dropped into the first matching tray. Conditional aggregation is having several counters at once — "count letters in the red tray", "sum the value of the blue tray" — all updated as each letter passes through.

## [technical] Forms and patterns

### Searched vs simple CASE
```sql
-- searched: any conditions, checked in order
CASE WHEN country IN ('DE','FR','ES') THEN 'EU' WHEN country = 'GB' THEN 'UK' ELSE 'Other' END
-- simple: equality against one expression
CASE status WHEN 'P' THEN 'Paid' WHEN 'R' THEN 'Refunded' ELSE 'Unknown' END
```

### Bucketing
Ranges for histograms or segments: order bands, age groups, tenure buckets. Check thresholds from the top (or bottom) consistently, and make sure every value lands somewhere (ELSE).

### Conditional aggregation
```sql
SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END)        AS paid_revenue,
COUNT(CASE WHEN status = 'refunded' THEN 1 END)             AS refunds,
AVG(CASE WHEN channel = 'web' THEN amount END)              AS avg_web_order,   -- no ELSE: non-web are NULL, ignored by AVG
1.0 * COUNT(CASE WHEN status = 'refunded' THEN 1 END) / COUNT(*) AS refund_rate
```
PostgreSQL/DuckDB: `SUM(amount) FILTER (WHERE status = 'paid')`.

**ELSE 0 vs no ELSE** matters for AVG: `AVG(CASE WHEN web THEN amount ELSE 0 END)` averages over *all* orders (zeros included) — usually wrong.

### Pivoting
One `SUM(CASE WHEN category = 'X' THEN value END)` column per category turns rows into columns. (Some databases have a `PIVOT` operator; CASE works everywhere.)

### NULL helpers
- `COALESCE(a, b, ...)` — first non-NULL.
- `NULLIF(a, b)` — NULL if equal: `revenue / NULLIF(orders, 0)`.
- `CASE WHEN x IS NULL THEN ... END` — explicit missing-value logic.

### Flags and custom sort orders
- Boolean flag: `CASE WHEN delivered > promised THEN 1 ELSE 0 END AS is_late` — then `AVG(is_late)` is the late rate.
- Custom order: `ORDER BY CASE priority WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END`.

## [simple] A simple program to start with

`CASE` is the "if" of SQL.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE students (name TEXT, marks INTEGER)")
db.execute("INSERT INTO students VALUES ('Asha', 90), ('Ben', 35), ('Chen', 60)")

query = """
SELECT name,
       CASE
           WHEN marks >= 80 THEN 'great'
           WHEN marks >= 40 THEN 'pass'
           ELSE 'fail'
       END
FROM students
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 'great')
('Ben', 'fail')
('Chen', 'pass')
```

**What it does:** SQL checks from top to bottom and stops at the first line that is true, just like `if`, `elif` and `else` in Python.

## [example] Worked example: a support scorecard

From `tickets(id, team, priority, status, opened, closed)`:
- one row per team,
- open tickets, closed tickets, % closed within 24 h,
- high-priority share,
- teams sorted by a custom priority order.

All of it is one `GROUP BY team` with conditional aggregates.

## [python_full] Full program (longer)

```python
import sqlite3
import numpy as np

rng = np.random.default_rng(9)
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE orders (order_id INT, month TEXT, channel TEXT, status TEXT, amount REAL, discount REAL)")
rows = []
for i in range(1, 241):
    month = f"2024-0{int(rng.integers(1, 4))}"
    channel = str(rng.choice(["web", "app", "store"]))
    status = "refunded" if rng.random() < 0.08 else "paid"
    discount = None if rng.random() < 0.6 else round(float(rng.uniform(2, 15)), 2)
    rows.append((i, month, channel, status, round(float(rng.gamma(2, 45)), 2), discount))
con.executemany("INSERT INTO orders VALUES (?,?,?,?,?,?)", rows)

print("Size bands:")
print(con.execute("""SELECT CASE WHEN amount >= 200 THEN 'Large' WHEN amount >= 50 THEN 'Medium' ELSE 'Small' END AS band,
                            COUNT(*) FROM orders GROUP BY band
                     ORDER BY CASE band WHEN 'Large' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END""").fetchall())

print("\nMonthly scorecard via conditional aggregation:")
print("month | paid_rev | refunds | refund_% | web | app | store")
for r in con.execute("""
    SELECT month,
           ROUND(SUM(CASE WHEN status = 'paid' THEN amount ELSE 0 END), 0),
           COUNT(CASE WHEN status = 'refunded' THEN 1 END),
           ROUND(100.0 * COUNT(CASE WHEN status = 'refunded' THEN 1 END) / NULLIF(COUNT(*), 0), 1),
           ROUND(SUM(CASE WHEN channel = 'web'   THEN amount ELSE 0 END), 0),
           ROUND(SUM(CASE WHEN channel = 'app'   THEN amount ELSE 0 END), 0),
           ROUND(SUM(CASE WHEN channel = 'store' THEN amount ELSE 0 END), 0)
    FROM orders GROUP BY month ORDER BY month"""):
    print(" | ".join(str(v) for v in r))

print("\nAverage web order: no ELSE vs ELSE 0 (wrong):")
print(con.execute("""SELECT ROUND(AVG(CASE WHEN channel = 'web' THEN amount END), 2),
                            ROUND(AVG(CASE WHEN channel = 'web' THEN amount ELSE 0 END), 2) FROM orders""").fetchone())

print("\nAverage discount: ignoring NULLs vs treating NULL as 'no discount' (0):")
print(con.execute("SELECT ROUND(AVG(discount), 2), ROUND(AVG(COALESCE(discount, 0)), 2) FROM orders").fetchone())
```

The last two comparisons show why you must think about what NULL and ELSE mean. `ELSE 0` inside `AVG` divides web revenue by *all* orders. And the "average discount" depends on whether a missing discount means "no discount given" (use `COALESCE(discount, 0)`) or "unknown" (leave NULL) — a business decision, not a technical one.

## [mistakes] Common mistakes

- **Wrong WHEN order** — `WHEN amount >= 50` before `WHEN amount >= 200` puts everything ≥ 50 in the first bucket.
- **Missing ELSE** creating unexpected NULL labels (or groups).
- **`ELSE 0` inside AVG** when you meant to exclude rows.
- **Integer division** in rates; division by zero — use `1.0 *` and `NULLIF`.
- **Repeating long CASE expressions** — compute once in a CTE and reference the alias.
- **Hard-coding pivot columns** that go stale when new categories appear — document or generate them.

## [summary] Summary

- `CASE` is SQL's if-then-else; WHEN clauses are checked in order.
- Use it to bucket, label, flag and custom-sort.
- **Conditional aggregation** (`SUM(CASE…)`, `COUNT(CASE…)`, `FILTER`) computes many filtered metrics in one pass and pivots rows into columns.
- `COALESCE` supplies defaults; `NULLIF` prevents division by zero.
- Decide deliberately what NULL and ELSE should mean for each metric.
