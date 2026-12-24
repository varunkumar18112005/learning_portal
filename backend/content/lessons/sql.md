---
slug: sql
summary: SQL is how you get data out of databases and warehouses — where most training data, features, logs and evaluation results live. Learn SELECT, filtering, joins, GROUP BY, window functions and CTEs, and the query patterns behind feature engineering and analytics.
difficulty: beginner
minutes: 50
prerequisites: [pandas]
visualizations: []
next: git
tags: [sql, databases, select, join, group by, window functions, cte, sqlite, feature engineering]
practice:
  - q: "Table orders(order_id, customer_id, amount, created_at). Write a query returning each customer's number of orders and total amount, only for customers with more than 3 orders, highest total first."
    solution: "SELECT customer_id, COUNT(*) AS n_orders, SUM(amount) AS total\nFROM orders\nGROUP BY customer_id\nHAVING COUNT(*) > 3\nORDER BY total DESC;"
  - q: "Find customers who have never placed an order, given customers(customer_id, name) and orders(order_id, customer_id, ...)."
    solution: "SELECT c.customer_id, c.name\nFROM customers c\nLEFT JOIN orders o ON o.customer_id = c.customer_id\nWHERE o.order_id IS NULL;   -- or: WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)"
  - q: "For each order, compute the customer's previous order amount and a running total of their spend, using window functions."
    solution: "SELECT order_id, customer_id, amount,\n  LAG(amount) OVER (PARTITION BY customer_id ORDER BY created_at) AS prev_amount,\n  SUM(amount) OVER (PARTITION BY customer_id ORDER BY created_at ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_total\nFROM orders;"
interview:
  - q: "What's the difference between WHERE and HAVING?"
    a: "WHERE filters individual rows before grouping and can't use aggregate functions. HAVING filters groups after GROUP BY and can use aggregates (HAVING COUNT(*) > 3). The logical order of a query is FROM/JOIN → WHERE → GROUP BY → HAVING → SELECT → window functions → ORDER BY → LIMIT."
  - q: "How do you build point-in-time correct features in SQL to avoid leakage?"
    a: "Each training example has a prediction timestamp; features must only use data before it. Join events to examples with a condition like events.created_at < examples.prediction_time (and often a lookback window), then aggregate per example. Window functions with ORDER BY time and frames like ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING compute 'history so far' without including the current or future rows. Feature stores automate these point-in-time joins."
quiz:
  - kind: mcq
    prompt: "A LEFT JOIN returns:"
    options: ["Only matching rows", "All rows from the left table, with NULLs where the right has no match", "All rows from both tables", "Only non-matching rows"]
    answer: 1
    explanation: "INNER JOIN keeps only matches."
  - kind: mcq
    prompt: "COUNT(column) differs from COUNT(*) because it:"
    options: ["Counts distinct values", "Ignores NULLs in that column", "Is faster", "Counts columns"]
    answer: 1
    explanation: "COUNT(*) counts rows."
  - kind: mcq
    prompt: "Which clause filters on an aggregate like SUM(amount) > 100?"
    options: ["WHERE", "HAVING", "ORDER BY", "LIMIT"]
    answer: 1
    explanation: "HAVING runs after grouping."
  - kind: mcq
    prompt: "ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts DESC) = 1 selects:"
    options: ["The first user", "Each user's most recent row", "Random rows", "Duplicate rows"]
    answer: 1
    explanation: "A classic deduplication / latest-record pattern."
  - kind: mcq
    prompt: "Why use parameterised queries (placeholders) instead of string formatting?"
    options: ["They're shorter", "They prevent SQL injection and handle quoting correctly", "They're required by SQLite", "They return more rows"]
    answer: 1
    explanation: "Never build SQL from untrusted strings."
---

## [overview] What is SQL?

**SQL** (Structured Query Language) is the language for querying and manipulating **relational databases**: data stored in **tables** of rows and typed columns, linked by **keys**.

```sql
SELECT country, COUNT(*) AS users, AVG(monthly_spend) AS avg_spend
FROM users
WHERE signup_date >= '2024-01-01'
GROUP BY country
HAVING COUNT(*) > 100
ORDER BY avg_spend DESC
LIMIT 10;
```

The same SQL (with small dialect differences) works on SQLite, PostgreSQL, MySQL, and cloud warehouses such as BigQuery, Snowflake, Redshift and Databricks; DuckDB runs SQL directly on Parquet/CSV files and pandas DataFrames.

## [why] Why this matters for AI engineers

- **Training data lives in databases and warehouses**: you'll write SQL to extract labelled examples, join tables and compute features.
- **Feature engineering at scale**: aggregations over billions of rows run far faster in a warehouse than in pandas.
- **Analytics and evaluation**: model predictions, A/B test results and LLM call logs are queried with SQL.
- **Application backends** (user data, conversation history, metadata for RAG documents) use relational databases; **pgvector** adds vector search to PostgreSQL.
- **Text-to-SQL** is a major LLM application — you need SQL to build and evaluate it.

## [intuition] The intuition

Each table is a spreadsheet with strict column types. A query describes the result you want — "from these tables, matching these conditions, grouped like this" — and the database figures out how to compute it efficiently. You describe *what*, not *how* (SQL is declarative).

Joins connect spreadsheets through shared IDs, like linking an orders sheet to a customers sheet via customer ID.

## [technical] How it works

### Logical order of evaluation

```text
FROM / JOIN → WHERE → GROUP BY → HAVING → SELECT → window functions → DISTINCT → ORDER BY → LIMIT
```

This explains why you can't use a `SELECT` alias in `WHERE`, or an aggregate in `WHERE`.

### Filtering

`WHERE amount > 100 AND country IN ('DE', 'FR')`, `BETWEEN`, `LIKE 'abc%'`, `IS NULL` / `IS NOT NULL` (never `= NULL`).

### Aggregation

`COUNT(*)`, `COUNT(DISTINCT user_id)`, `SUM`, `AVG`, `MIN`, `MAX`, with `GROUP BY` the non-aggregated columns. Conditional aggregation: `SUM(CASE WHEN status = 'refund' THEN 1 ELSE 0 END)`.

### Joins

| Join | Keeps |
|---|---|
| `INNER JOIN` | rows with matches in both |
| `LEFT JOIN` | all left rows; NULLs if no match |
| `FULL OUTER JOIN` | all rows from both |
| `CROSS JOIN` | every combination |

Joining on non-unique keys multiplies rows — check counts.

### CTEs and subqueries

```sql
WITH recent AS (
    SELECT * FROM orders WHERE created_at >= DATE('now', '-30 day')
)
SELECT customer_id, SUM(amount) FROM recent GROUP BY customer_id;
```

CTEs (`WITH`) make multi-step queries readable.

### Window functions

Compute over related rows **without collapsing them**:

```sql
SELECT user_id, ts, amount,
       ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY ts DESC) AS rn,
       LAG(amount) OVER (PARTITION BY user_id ORDER BY ts) AS prev_amount,
       AVG(amount) OVER (PARTITION BY user_id ORDER BY ts ROWS BETWEEN 6 PRECEDING AND CURRENT ROW) AS avg_last_7
FROM orders;
```

Use `ROW_NUMBER() ... = 1` for "latest record per user" deduplication; `LAG`/`LEAD` for previous/next values; running sums and moving averages for time features.

### Modifying data and schema

`INSERT`, `UPDATE`, `DELETE`, `CREATE TABLE`, `ALTER TABLE`, constraints (`PRIMARY KEY`, `FOREIGN KEY`, `NOT NULL`, `UNIQUE`), **indexes** for fast lookups, **transactions** (`BEGIN` … `COMMIT` / `ROLLBACK`) for all-or-nothing changes.

### SQL from Python

```pysnippet
import sqlite3
conn = sqlite3.connect("app.db")
rows = conn.execute("SELECT * FROM users WHERE country = ?", (country,)).fetchall()   # parameterised
df = pd.read_sql_query("SELECT * FROM orders", conn)
```

Always use **placeholders** for values to prevent SQL injection — especially in text-to-SQL or agent tools that execute queries.

### Performance basics

Filter early, select only needed columns, index columns used in joins and filters, and inspect plans with `EXPLAIN`. In columnar warehouses, scanning fewer columns and partitions (e.g. by date) reduces cost.

## [simple] A simple program to start with

SQL is a language for asking questions about tables.

```python
import sqlite3

db = sqlite3.connect(":memory:")                       # a small, temporary database
db.execute("CREATE TABLE students (name TEXT, marks INTEGER)")
db.execute("INSERT INTO students VALUES ('Asha', 90), ('Ben', 35)")

for row in db.execute("SELECT name FROM students WHERE marks > 50"):
    print(row)
```

```output
('Asha',)
```

**What it does:**

- `CREATE TABLE` makes an empty table.
- `INSERT INTO` adds two rows.
- `SELECT name FROM students WHERE marks > 50` asks: "give me the names of the students with more than 50 marks".

## [example] Worked example: churn training set

Goal: one row per customer as of 2024-06-01 with features from before that date and a label for churn in the next 30 days.

```sql
WITH hist AS (
    SELECT customer_id,
           COUNT(*) AS n_orders_90d,
           SUM(amount) AS spend_90d,
           MAX(created_at) AS last_order
    FROM orders
    WHERE created_at >= '2024-03-03' AND created_at < '2024-06-01'   -- only the past
    GROUP BY customer_id
),
label AS (
    SELECT DISTINCT customer_id, 1 AS ordered_next_30d
    FROM orders
    WHERE created_at >= '2024-06-01' AND created_at < '2024-07-01'   -- only the future
)
SELECT c.customer_id, c.plan,
       COALESCE(h.n_orders_90d, 0) AS n_orders_90d,
       COALESCE(h.spend_90d, 0) AS spend_90d,
       CASE WHEN l.customer_id IS NULL THEN 1 ELSE 0 END AS churned
FROM customers c
LEFT JOIN hist h ON h.customer_id = c.customer_id
LEFT JOIN label l ON l.customer_id = c.customer_id
WHERE c.signup_date < '2024-06-01';
```

Features use only pre-cutoff data; the label uses only post-cutoff data — no leakage.

## [python] Programs for SQL

SQLite comes with Python, so these programs run real SQL right here. Each one builds the same small shop table first.

### Create a table and read from it

```python
import sqlite3

db = sqlite3.connect(":memory:")            # a temporary database
db.execute("CREATE TABLE orders (id INTEGER, customer TEXT, city TEXT, amount INTEGER)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (1, "Asha", "Chennai", 250),
    (2, "Ben", "Delhi", 100),
    (3, "Asha", "Chennai", 400),
    (4, "Chen", "Mumbai", 150),
    (5, "Ben", "Delhi", 300),
])

for row in db.execute("SELECT customer, amount FROM orders"):
    print(row)
```

```output
('Asha', 250)
('Ben', 100)
('Asha', 400)
('Chen', 150)
('Ben', 300)
```

`executemany` adds all five rows. `SELECT customer, amount` shows only these two columns.

### WHERE, ORDER BY and LIMIT

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (id INTEGER, customer TEXT, city TEXT, amount INTEGER)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (1, "Asha", "Chennai", 250), (2, "Ben", "Delhi", 100), (3, "Asha", "Chennai", 400),
    (4, "Chen", "Mumbai", 150), (5, "Ben", "Delhi", 300),
])

query = """
SELECT customer, amount
FROM orders
WHERE amount > 120
ORDER BY amount DESC
LIMIT 3
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 400)
('Ben', 300)
('Asha', 250)
```

Keep amounts above 120, sort from high to low (`DESC`), and show only the first 3.

### GROUP BY: a total for each customer

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (id INTEGER, customer TEXT, city TEXT, amount INTEGER)")
db.executemany("INSERT INTO orders VALUES (?, ?, ?, ?)", [
    (1, "Asha", "Chennai", 250), (2, "Ben", "Delhi", 100), (3, "Asha", "Chennai", 400),
    (4, "Chen", "Mumbai", 150), (5, "Ben", "Delhi", 300),
])

query = """
SELECT customer, COUNT(*) AS orders, SUM(amount) AS total
FROM orders
GROUP BY customer
HAVING SUM(amount) > 200
ORDER BY total DESC
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 2, 650)
('Ben', 2, 400)
```

`WHERE` filters rows before grouping. `HAVING` filters the groups afterwards.

### JOIN: combine two tables

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE customers (id INTEGER, name TEXT);
CREATE TABLE orders (id INTEGER, customer_id INTEGER, amount INTEGER);
INSERT INTO customers VALUES (1, 'Asha'), (2, 'Ben'), (3, 'Chen');
INSERT INTO orders VALUES (10, 1, 250), (11, 2, 100), (12, 1, 400);
""")

print("INNER JOIN: only customers with orders")
for row in db.execute("""
    SELECT c.name, o.amount
    FROM customers c JOIN orders o ON o.customer_id = c.id
    ORDER BY o.id"""):
    print(row)

print("LEFT JOIN: every customer")
for row in db.execute("""
    SELECT c.name, COUNT(o.id)
    FROM customers c LEFT JOIN orders o ON o.customer_id = c.id
    GROUP BY c.id"""):
    print(row)
```

```output
INNER JOIN: only customers with orders
('Asha', 250)
('Ben', 100)
('Asha', 400)
LEFT JOIN: every customer
('Asha', 2)
('Ben', 1)
('Chen', 0)
```

`JOIN` keeps only customers with orders. `LEFT JOIN` keeps everybody, so Chen is there with 0 orders.

### Change and delete rows

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE products (name TEXT, price INTEGER);
INSERT INTO products VALUES ('pen', 10), ('bag', 750), ('old lamp', 320);
""")

db.execute("UPDATE products SET price = 12 WHERE name = 'pen'")
db.execute("DELETE FROM products WHERE name = 'old lamp'")
print(db.execute("SELECT * FROM products").fetchall())
```

```output
[('pen', 12), ('bag', 750)]
```

Without a `WHERE`, `UPDATE` and `DELETE` change **every** row.

### Put user input into a query safely

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE users (name TEXT, email TEXT);
INSERT INTO users VALUES ('asha', 'asha@example.com'), ('ben', 'ben@example.com');
""")

typed = "x' OR '1'='1"          # what an attacker might type

unsafe = f"SELECT * FROM users WHERE name = '{typed}'"
print("unsafe:", len(db.execute(unsafe).fetchall()), "rows leaked")

safe = "SELECT * FROM users WHERE name = ?"
print("safe:  ", len(db.execute(safe, (typed,)).fetchall()), "rows")
```

```output
unsafe: 2 rows leaked
safe:   0 rows
```

Always pass values with `?`. Never paste them into the query text.

### Load a query result into pandas

```python
import sqlite3
import pandas as pd

db = sqlite3.connect(":memory:")
db.executescript("""
CREATE TABLE sales (month TEXT, amount INTEGER);
INSERT INTO sales VALUES ('Jan', 120), ('Jan', 80), ('Feb', 200);
""")

table = pd.read_sql_query("SELECT month, SUM(amount) AS total FROM sales GROUP BY month", db)
print(table)
```

```output
  month  total
0   Feb    200
1   Jan    200
```

SQL does the adding up, and pandas gives you a table that you can use further in Python.

## [mistakes] Common mistakes

- **`= NULL` instead of `IS NULL`**, and forgetting that `NULL` makes comparisons unknown.
- **Join explosions** from non-unique keys; check row counts before and after joins.
- **Filtering a LEFT JOIN's right table in `WHERE`**, which turns it into an inner join (put the condition in `ON`).
- **Leaky features**: aggregating events after the prediction time.
- **String-formatted SQL with user input** (SQL injection).
- **`SELECT *` on wide warehouse tables**, scanning (and paying for) unneeded columns.

## [summary] Key takeaways

- SQL declaratively queries tables: `SELECT … FROM … WHERE … GROUP BY … HAVING … ORDER BY … LIMIT`.
- Joins combine tables; know inner vs left joins and watch for duplicated keys.
- CTEs structure complex queries; window functions compute per-row history (LAG, running totals, latest-per-user).
- Build point-in-time correct features, and always parameterise queries.
