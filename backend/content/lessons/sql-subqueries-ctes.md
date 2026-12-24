---
slug: sql-subqueries-ctes
summary: "Break a hard question into small, named steps."
difficulty: intermediate
minutes: 45
prerequisites: [sql-joins]
visualizations: []
next: sql-window-functions
tags: [sql, subquery, cte, with, correlated subquery, exists, recursive cte, derived table, query structure]
practice:
  - q: "Return orders whose amount is above the overall average order amount."
    solution: "SELECT order_id, amount FROM orders\nWHERE amount > (SELECT AVG(amount) FROM orders);"
  - q: "Return orders whose amount is above their own customer's average (correlated subquery and CTE versions)."
    solution: "Correlated: SELECT o.order_id, o.customer_id, o.amount FROM orders o\nWHERE o.amount > (SELECT AVG(o2.amount) FROM orders o2 WHERE o2.customer_id = o.customer_id);\n\nCTE: WITH cust AS (SELECT customer_id, AVG(amount) AS avg_amt FROM orders GROUP BY customer_id)\nSELECT o.order_id, o.customer_id, o.amount FROM orders o JOIN cust USING (customer_id)\nWHERE o.amount > cust.avg_amt;"
  - q: "Use a recursive CTE to generate every date in January 2024."
    solution: "WITH RECURSIVE days(d) AS (\n  SELECT DATE('2024-01-01')\n  UNION ALL\n  SELECT DATE(d, '+1 day') FROM days WHERE d < '2024-01-31'\n)\nSELECT d FROM days;   -- PostgreSQL: generate_series('2024-01-01'::date, '2024-01-31', interval '1 day')"
interview:
  - q: "What is a CTE and why use one instead of a subquery?"
    a: "A common table expression (WITH name AS (...)) defines a named, temporary result set for one query. CTEs make complex logic readable as a sequence of steps, can be referenced multiple times, can be tested piece by piece, and support recursion. Performance is usually similar to the equivalent subquery — modern optimisers inline them — though some engines materialise CTEs. Use subqueries for small, one-off expressions like a scalar comparison."
  - q: "What is a correlated subquery?"
    a: "A subquery that references columns from the outer query, so it is logically evaluated once per outer row — e.g. comparing each order with its own customer's average. They're expressive (and EXISTS/NOT EXISTS are correlated by nature), but can be slow on large tables; often rewritten as a join to a pre-aggregated CTE or with window functions."
quiz:
  - kind: mcq
    prompt: "A subquery that returns a single value used in a comparison is a:"
    options: ["Scalar subquery", "Recursive CTE", "Cross join", "View"]
    answer: 0
    explanation: "E.g. WHERE amount > (SELECT AVG(amount) FROM orders)."
  - kind: mcq
    prompt: "Which keyword starts a common table expression?"
    options: ["FROM", "WITH", "AS", "USING"]
    answer: 1
    explanation: "WITH cte_name AS (SELECT ...)."
  - kind: mcq
    prompt: "A recursive CTE needs:"
    options: ["Only a SELECT *", "An anchor query, UNION ALL, and a recursive part that references the CTE with a stopping condition", "A window function", "A view"]
    answer: 1
    explanation: "Without a stopping condition it would loop forever."
  - kind: mcq
    prompt: "A correlated subquery is evaluated (logically):"
    options: ["Once in total", "Once per row of the outer query", "Only when NULL", "Never"]
    answer: 1
    explanation: "It depends on the current outer row."
---

## [overview] Queries inside queries
Some questions need two steps. For example: "Which students are above the average?" First you find the average. Then you compare.

`WITH` lets you give step 1 a name and use it in step 2:

```sql
WITH class AS (SELECT AVG(marks) AS average FROM students)
SELECT name FROM students, class WHERE marks > class.average;
```

This is called a **CTE** (common table expression). A **subquery** does the same job, but you write step 1 inside step 2.

## [why] Why structure matters

A 200-line query written as one block is unreadable and nearly impossible to debug. CTEs let you build analyses like a pipeline: **clean → aggregate → combine → final answer**, where each step can be run and checked on its own. This is how professional analysts and analytics engineers (dbt) write SQL.

## [intuition] Steps in a recipe

A CTE chain reads like a recipe:

```text
WITH cleaned  AS (...remove test orders...),
     monthly  AS (...revenue per customer per month from cleaned...),
     ranked   AS (...rank customers within each month from monthly...)
SELECT * FROM ranked WHERE rnk <= 3;
```

Each step has a name and depends only on earlier steps. To debug, run `SELECT * FROM monthly` and check it before moving on.

## [technical] Types of subqueries and CTEs
### More detail about this topic

Real questions often need several steps: *compute each customer's average, then compare each order with it*; *find the first purchase month, then count retention*. SQL offers two ways to build multi-step logic:

- **Subqueries** — a query nested inside another (in `WHERE`, `FROM` or `SELECT`).
- **Common table expressions (CTEs)** — named steps declared with `WITH`, read top to bottom.

```sql
WITH customer_avg AS (
    SELECT customer_id, AVG(amount) AS avg_amount
    FROM orders GROUP BY customer_id
)
SELECT o.order_id, o.amount, c.avg_amount
FROM orders o JOIN customer_avg c USING (customer_id)
WHERE o.amount > 2 * c.avg_amount;
```


### Subquery positions
| Position | Returns | Example |
|---|---|---|
| `WHERE x > (subquery)` | one value (scalar) | above-average orders |
| `WHERE x IN (subquery)` | a list | customers in a segment |
| `WHERE EXISTS (subquery)` | true/false per row | customers with any refund |
| `FROM (subquery) AS t` | a table (derived table) | aggregate then filter |
| `SELECT (subquery)` | one value per row | latest order date per customer |

### Correlated subqueries
Reference the outer query: `WHERE o.amount > (SELECT AVG(amount) FROM orders o2 WHERE o2.customer_id = o.customer_id)`. Logically run per row; often rewritten as a join to an aggregated CTE or a window function (`AVG(amount) OVER (PARTITION BY customer_id)`).

### CTEs
- Syntax: `WITH a AS (...), b AS (... FROM a ...) SELECT ... FROM b`.
- Can be referenced multiple times in the main query.
- Scope: only the single statement that follows.
- Engines may inline or materialise CTEs; PostgreSQL ≥ 12 inlines by default unless `MATERIALIZED` is specified.

### Recursive CTEs
```sql
WITH RECURSIVE chain(emp_id, name, manager_id, depth) AS (
    SELECT emp_id, name, manager_id, 0 FROM employees WHERE manager_id IS NULL   -- anchor
    UNION ALL
    SELECT e.emp_id, e.name, e.manager_id, c.depth + 1
    FROM employees e JOIN chain c ON e.manager_id = c.emp_id                   -- recursive step
)
SELECT * FROM chain;
```
Used for org charts, category trees, bill-of-materials, and **date spines** (a row for every day, so days with zero sales still appear).

### Subquery or CTE or temp table?
- **Scalar/EXISTS checks** → subquery.
- **Multi-step logic, reused steps** → CTEs.
- **Expensive intermediate results reused across many queries** → temporary table or a materialised model.

## [simple] A simple program to start with

A CTE gives a name to a small result, so you can use it in the next step.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE students (name TEXT, marks INTEGER)")
db.execute("INSERT INTO students VALUES ('Asha', 90), ('Ben', 40), ('Chen', 80)")

query = """
WITH class AS (
    SELECT AVG(marks) AS average FROM students
)
SELECT name, marks
FROM students, class
WHERE marks > class.average
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 90)
('Chen', 80)
```

**What it does:** Step 1 (`WITH`) finds the average, which is 70. Step 2 shows the students above it. Two small steps are easier to read than one big query.

## [example] Worked example: daily sales with zero days

A dashboard shows daily revenue, but days without sales are missing, making the line chart misleading. Fix: a recursive CTE generates a **date spine**, LEFT JOIN the aggregated sales, and `COALESCE` zeros. Then a second CTE flags days below 50% of the average.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE orders (order_id INT, customer_id INT, amount REAL, order_date TEXT);
INSERT INTO orders VALUES
 (1, 1, 40, '2024-01-01'), (2, 1, 260, '2024-01-01'), (3, 2, 90, '2024-01-02'),
 (4, 3, 30, '2024-01-04'), (5, 2, 110, '2024-01-04'), (6, 3, 35, '2024-01-05'),
 (7, 1, 50, '2024-01-07'), (8, 2, 100, '2024-01-07');
CREATE TABLE employees (emp_id INT, name TEXT, manager_id INT);
INSERT INTO employees VALUES (1,'Maya',NULL), (2,'Omar',1), (3,'Lena',1), (4,'Jon',2), (5,'Ivy',4);
""")
run = lambda sql: con.execute(sql).fetchall()

print("Scalar subquery - orders above the overall average:")
print(run("SELECT order_id, amount FROM orders WHERE amount > (SELECT AVG(amount) FROM orders)"))

print("\nCorrelated subquery - orders above their customer's own average:")
print(run("""SELECT o.order_id, o.customer_id, o.amount FROM orders o
             WHERE o.amount > (SELECT AVG(o2.amount) FROM orders o2 WHERE o2.customer_id = o.customer_id)"""))

print("\nSame result with a CTE + join:")
print(run("""WITH cust AS (SELECT customer_id, AVG(amount) AS avg_amt FROM orders GROUP BY customer_id)
             SELECT o.order_id, o.customer_id, o.amount FROM orders o JOIN cust USING (customer_id)
             WHERE o.amount > cust.avg_amt ORDER BY o.order_id"""))

print("\nDate spine with a recursive CTE (zero-sales days included), low days flagged:")
for row in run("""
    WITH RECURSIVE days(d) AS (
        SELECT '2024-01-01' UNION ALL SELECT DATE(d, '+1 day') FROM days WHERE d < '2024-01-07'
    ),
    daily AS (SELECT order_date AS d, SUM(amount) AS revenue FROM orders GROUP BY order_date),
    filled AS (SELECT days.d, COALESCE(daily.revenue, 0) AS revenue FROM days LEFT JOIN daily USING (d)),
    stats AS (SELECT AVG(revenue) AS avg_rev FROM filled)
    SELECT d, revenue, CASE WHEN revenue < 0.5 * avg_rev THEN 'LOW' ELSE '' END AS flag
    FROM filled, stats ORDER BY d"""):
    print("  ", row)

print("\nOrg chart with a recursive CTE:")
for row in run("""
    WITH RECURSIVE chain(emp_id, name, depth, path) AS (
        SELECT emp_id, name, 0, name FROM employees WHERE manager_id IS NULL
        UNION ALL
        SELECT e.emp_id, e.name, c.depth + 1, c.path || ' > ' || e.name
        FROM employees e JOIN chain c ON e.manager_id = c.emp_id)
    SELECT depth, path FROM chain ORDER BY path"""):
    print("  ", "  " * row[0] + row[1])
```

Note how the date spine reveals days 3 and 6 with **zero** revenue — they would simply be missing from a plain `GROUP BY order_date`, and a line chart would draw a straight line across them. The average used for the "LOW" flag is also correct only because the zero days are included.

## [mistakes] Common mistakes

- **One giant nested query** instead of named CTE steps.
- **Scalar subqueries that return more than one row** → runtime error.
- **`NOT IN (subquery)` with NULLs** → no rows; use NOT EXISTS.
- **Recursive CTEs without a stopping condition** → infinite loops (most engines stop with an error).
- **Correlated subqueries on huge tables** → slow; pre-aggregate or use window functions.
- **Forgetting zero days/periods** — use a date spine for time series.

## [summary] Summary
- Break a hard question into small steps.
- `WITH name AS (...)` gives a step a name, so the query is easy to read.
- Run each step alone first, to check that it is right.
