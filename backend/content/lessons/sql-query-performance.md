---
slug: sql-query-performance
summary: Writing SQL that runs fast and cheaply — how engines execute queries, reading EXPLAIN plans, indexes in row stores, partitioning, clustering and column pruning in cloud warehouses, sargable filters, join and aggregation strategies, avoiding repeated work, and cost control in pay-per-scan warehouses.
difficulty: intermediate
minutes: 45
prerequisites: [sql-dates-strings]
visualizations: []
next: dimensional-modeling
tags: [sql, performance, explain, index, partitioning, clustering, columnar, sargable, query optimization, bigquery cost]
practice:
  - q: "Rewrite to allow index/partition use: WHERE strftime('%Y', order_date) = '2024' AND LOWER(email) = 'ana@example.com'."
    solution: "WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01' AND email = 'ana@example.com' — compare the raw column with a range; store emails normalised (lower-case) at load time, or create an expression index on LOWER(email) where supported."
  - q: "A BigQuery query SELECT * FROM events WHERE event_date = '2024-05-01' scans 2 TB. How do you reduce cost?"
    solution: "Select only the needed columns (BigQuery is columnar and bills by bytes in the columns read); make sure the table is partitioned by event_date and the filter uses the partition column directly so other partitions are pruned; cluster by commonly filtered columns; check the dry-run estimate before running; for dashboards, query a pre-aggregated table instead of raw events."
  - q: "Which index would help: SELECT * FROM orders WHERE customer_id = ? ORDER BY order_date DESC LIMIT 10?"
    solution: "A composite index on (customer_id, order_date): the engine seeks to the customer's entries, already sorted by date, and reads only 10 rows — no full scan and no sort."
interview:
  - q: "A query is slow. How do you approach it?"
    a: "Measure first: run EXPLAIN (or EXPLAIN ANALYZE / the warehouse query profile) to see where time goes — full scans, huge joins, spills, skew. Then reduce data early: filter on partition/indexed columns with sargable predicates, select fewer columns, pre-aggregate before joins, avoid fan-out and unnecessary DISTINCT/ORDER BY, replace correlated subqueries with joins or window functions. Add indexes (row stores) or partitioning/clustering (warehouses), and materialise expensive intermediate results. Verify the result is unchanged and the plan improved."
  - q: "What does 'sargable' mean?"
    a: "Search-ARGument-able: a predicate the engine can answer using an index or partition pruning, typically 'column operator constant' (order_date >= '2024-01-01'). Wrapping the column in a function (YEAR(order_date) = 2024), leading wildcards (LIKE '%abc'), or implicit type conversions usually make it non-sargable, forcing a full scan."
quiz:
  - kind: mcq
    prompt: "Which tool shows how the database plans to execute a query?"
    options: ["DESCRIBE", "EXPLAIN", "VACUUM", "GRANT"]
    answer: 1
    explanation: "EXPLAIN (ANALYZE) shows scans, joins, sorts and estimated/actual costs."
  - kind: mcq
    prompt: "In columnar warehouses billed by bytes scanned, the cheapest change is usually:"
    options: ["Adding ORDER BY", "Selecting only needed columns and filtering on partition columns", "Using SELECT *", "Adding DISTINCT"]
    answer: 1
    explanation: "Column pruning plus partition pruning."
  - kind: mcq
    prompt: "Which predicate is sargable?"
    options: ["WHERE YEAR(order_date) = 2024", "WHERE order_date >= '2024-01-01' AND order_date < '2025-01-01'", "WHERE name LIKE '%son'", "WHERE CAST(id AS TEXT) = '42'"]
    answer: 1
    explanation: "The raw column is compared with constants."
  - kind: mcq
    prompt: "Indexes speed up reads but:"
    options: ["Have no cost", "Slow down writes and take storage", "Delete data", "Only work for text"]
    answer: 1
    explanation: "Every insert/update must maintain each index."
---

## [overview] Why some queries take seconds and others hours

Two queries can return the same answer while one reads 1,000 rows and the other reads a billion. Performance depends on **how much data the engine must read and move**, which you control through:

- **Filters** that let the engine skip data (indexes, partitions),
- **Columns** you select (columnar warehouses),
- **Join and aggregation order** (reduce rows early, avoid fan-out),
- **Avoiding repeated work** (materialise reused results).

Analysts don't need to be database administrators, but knowing these levers saves hours of waiting — and real money in pay-per-query warehouses.

## [why] Why analysts should care

- **Speed** — faster iteration means better analysis; dashboards that load in 2 seconds get used.
- **Cost** — BigQuery on-demand pricing bills by bytes scanned, so one careless `SELECT *` on a large event table can cost more than a day of careful work.
- **Reliability** — heavy queries time out, block shared resources and fail scheduled reports.
- **Interviews** — "how would you speed up this query?" is a common question.

## [intuition] Finding a word in a book

- **Full scan**: read every page until you find it.
- **Index**: look it up in the index at the back, jump straight to the page.
- **Partitioning**: the book is split into volumes by year; if you want 2024, you open only that volume.
- **Columnar storage**: the book stores each "column" (all dates, all amounts) separately; if you only need amounts, you never touch the other columns.

Every optimisation is a way to read fewer pages.

## [technical] How engines execute and how to help them

### Execution plans
`EXPLAIN` (SQLite: `EXPLAIN QUERY PLAN`, PostgreSQL: `EXPLAIN ANALYZE`, warehouses: query profile/execution details) shows:
- **Scans**: full table scan vs index seek/scan, partitions read.
- **Joins**: nested loop (good for small inputs with an index), hash join (large unsorted inputs), merge join (sorted inputs).
- **Sorts and aggregations**, spills to disk, estimated vs actual rows.

### Row stores (PostgreSQL, MySQL, SQLite): indexes
- B-tree indexes on columns used in `WHERE`, `JOIN` and `ORDER BY`.
- **Composite indexes** follow the leftmost-prefix rule: `(customer_id, order_date)` helps filters on customer_id, or customer_id + date, but not date alone.
- **Covering indexes** contain all needed columns → no table lookup.
- Costs: storage and slower writes; too many indexes hurt.

### Columnar warehouses (BigQuery, Snowflake, Redshift, Databricks)
- **Column pruning**: only selected columns are read → avoid `SELECT *`.
- **Partitioning** (usually by date): filters on the partition column skip partitions.
- **Clustering/sort keys**: co-locate rows with similar values so blocks can be skipped.
- **Pre-aggregated / materialised tables** for dashboards.
- Check the **bytes-scanned estimate** before running (BigQuery dry run).

### Sargable predicates
- Good: `order_date >= '2024-01-01' AND order_date < '2025-01-01'`.
- Bad: `YEAR(order_date) = 2024`, `DATE(ts) = ...`, `LOWER(email) = ...`, `LIKE '%term'`, comparing a text column with a number (implicit cast).

### Query-shape tips
- Filter early; aggregate **before** joining large tables.
- Avoid fan-out joins and `DISTINCT` used as a patch.
- Replace correlated subqueries with joins or window functions.
- `UNION ALL` instead of `UNION` when duplicates are impossible (UNION sorts/deduplicates).
- `EXISTS` instead of `COUNT(*) > 0`.
- Avoid `ORDER BY` in subqueries/CTEs (only the final order matters).
- Approximate functions (`APPROX_COUNT_DISTINCT`) for big exploratory counts.

### Avoid repeated work
Temp tables, materialised views or dbt models for expensive steps reused by many queries; incremental models that process only new data.

## [simple] A simple program to start with

An index works like the index of a book: the database can go straight to the right place.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE users (id INTEGER, email TEXT)")
query = "EXPLAIN QUERY PLAN SELECT * FROM users WHERE email = 'a@x.com'"

print("Without index:", db.execute(query).fetchone()[3])
db.execute("CREATE INDEX idx_email ON users(email)")
print("With index:", db.execute(query).fetchone()[3])
```

```output
Without index: SCAN users
With index: SEARCH users USING INDEX idx_email (email=?)
```

**What it does:** `EXPLAIN QUERY PLAN` shows how the database will search. **SCAN** means it reads every row. **SEARCH** means it uses the index and jumps to the answer.

## [example] Worked example: speeding up a customer lookup

Query: the 10 latest orders for one customer on a 200,000-row table.
1. No index → full scan + sort.
2. Index on `customer_id` → seek to the customer's rows, then sort.
3. Composite index on `(customer_id, order_date)` → seek and read already-sorted rows; stop after 10.

The code shows the plans and timings, plus the non-sargable trap.

## [python_full] Full program (longer)

```python
import sqlite3, time
import numpy as np

rng = np.random.default_rng(1)
n = 200_000
con = sqlite3.connect(":memory:")
con.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INT, order_date TEXT, amount REAL)")
days = np.datetime64("2022-01-01") + rng.integers(0, 3 * 365, n)
con.executemany("INSERT INTO orders VALUES (?,?,?,?)",
                ((i, int(c), str(d), float(a)) for i, (c, d, a) in
                 enumerate(zip(rng.integers(1, 20_000, n), days, rng.gamma(2, 40, n).round(2)))))

query = "SELECT order_id, order_date, amount FROM orders WHERE customer_id = 4242 ORDER BY order_date DESC LIMIT 10"
def timed(sql, reps=30):
    t = time.perf_counter()
    for _ in range(reps):
        con.execute(sql).fetchall()
    return 1000 * (time.perf_counter() - t) / reps

def plan(sql):
    return [row[-1] for row in con.execute("EXPLAIN QUERY PLAN " + sql)]

print("No index      :", plan(query), f"{timed(query):.2f} ms")
con.execute("CREATE INDEX ix_cust ON orders(customer_id)")
print("customer index:", plan(query), f"{timed(query):.2f} ms")
con.execute("CREATE INDEX ix_cust_date ON orders(customer_id, order_date)")
print("composite     :", plan(query), f"{timed(query):.2f} ms")

con.execute("CREATE INDEX ix_date ON orders(order_date)")
sargable = "SELECT COUNT(*) FROM orders WHERE order_date >= '2024-03-01' AND order_date < '2024-04-01'"
non_sargable = "SELECT COUNT(*) FROM orders WHERE strftime('%Y-%m', order_date) = '2024-03'"
print("\nSame answer?", con.execute(sargable).fetchone() == con.execute(non_sargable).fetchone())
print("range filter   :", plan(sargable), f"{timed(sargable, 10):.2f} ms")
print("function filter:", plan(non_sargable), f"{timed(non_sargable, 10):.2f} ms")
```

Read the plans rather than the exact milliseconds (timings depend on your machine): without an index SQLite **SCANs** the whole table and uses a temporary B-tree to sort; with the composite index it **SEARCHes** using `(customer_id=?)` and needs no separate sort step. The range filter uses the date index, while wrapping `order_date` in `strftime` forces a scan of every row — same answer, far more work.

## [mistakes] Common mistakes

- **Optimising without measuring** — always look at the plan/profile first.
- **`SELECT *`** in columnar warehouses — pays for every column.
- **Functions on filter columns** — breaks index use and partition pruning.
- **Joining raw event tables** before aggregating.
- **Indexing everything** — slows writes, wastes storage; index what queries actually filter/join/sort on.
- **Forgetting partition filters** on huge date-partitioned tables (some warehouses can require them).
- **Changing results while optimising** — compare outputs before and after.

## [summary] Summary

- Performance = how much data is read and moved; read the **EXPLAIN** plan before changing anything.
- Row stores: B-tree and composite indexes for filters, joins and sorts.
- Warehouses: column pruning, partition pruning, clustering, pre-aggregated tables, cost estimates.
- Write **sargable** predicates (ranges on raw columns).
- Reduce rows early, avoid fan-out, materialise reused expensive steps — and verify results don't change.
