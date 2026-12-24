---
slug: sql-filtering-sorting
summary: "Choose the rows you want from a database, and put them in order."
difficulty: beginner
minutes: 40
prerequisites: [da-sql]
visualizations: []
next: sql-aggregation
tags: [sql, where, order by, null, is null, coalesce, like, in, between, distinct, limit]
practice:
  - q: "Return orders from 2024 Q1 with status 'paid' or 'shipped' and amount at least 100, newest first."
    solution: "SELECT * FROM orders\nWHERE order_date >= '2024-01-01' AND order_date < '2024-04-01'\n  AND status IN ('paid', 'shipped')\n  AND amount >= 100\nORDER BY order_date DESC;"
  - q: "Why does WHERE status <> 'cancelled' miss some orders, and how do you fix it?"
    solution: "Rows where status IS NULL evaluate to UNKNOWN for <>, so they're excluded. Fix: WHERE status <> 'cancelled' OR status IS NULL, or WHERE COALESCE(status, '') <> 'cancelled'."
  - q: "What's wrong with: WHERE region = 'North' OR region = 'South' AND amount > 100?"
    solution: "AND binds tighter than OR, so it means region = 'North' OR (region = 'South' AND amount > 100) — all North orders regardless of amount. Use parentheses: WHERE (region = 'North' OR region = 'South') AND amount > 100, or region IN ('North','South')."
interview:
  - q: "How does SQL treat NULL in comparisons?"
    a: "SQL uses three-valued logic: TRUE, FALSE and UNKNOWN. Any comparison with NULL (=, <>, <, >) yields UNKNOWN, and WHERE keeps only TRUE rows, so NULLs drop out of both 'x = 1' and 'x <> 1'. Use IS NULL / IS NOT NULL, COALESCE to substitute defaults, and be careful with NOT IN: if the list or subquery contains a NULL, NOT IN returns no rows — prefer NOT EXISTS."
  - q: "How would you get the 10 most recent orders per page for page 3 of results?"
    a: "ORDER BY order_date DESC, order_id DESC LIMIT 10 OFFSET 20 — with a unique tie-breaker so pages are stable. For large tables, keyset pagination (WHERE (order_date, order_id) < (last_seen_date, last_seen_id) ... LIMIT 10) is faster than large offsets."
quiz:
  - kind: mcq
    prompt: "Which condition correctly finds rows with a missing email?"
    options: ["email = NULL", "email IS NULL", "email = ''", "email == NULL"]
    answer: 1
    explanation: "= NULL is UNKNOWN for every row."
  - kind: mcq
    prompt: "In WHERE a OR b AND c, which is evaluated first?"
    options: ["a OR b", "b AND c", "Left to right", "It's random"]
    answer: 1
    explanation: "AND has higher precedence than OR — use parentheses."
  - kind: mcq
    prompt: "LIKE 'A_%' matches:"
    options: ["Exactly 'A_'", "Strings starting with A followed by at least one character", "Strings containing A", "Strings ending in A"]
    answer: 1
    explanation: "_ is one character, % is zero or more."
  - kind: mcq
    prompt: "x NOT IN (1, 2, NULL) returns rows:"
    options: ["Where x is 3", "None — the comparison with NULL makes every result UNKNOWN or FALSE", "All rows", "Only NULL rows"]
    answer: 1
    explanation: "Use NOT EXISTS or filter NULLs out of the list."
  - kind: mcq
    prompt: "BETWEEN 10 AND 20 includes:"
    options: ["10 and 20", "Neither endpoint", "Only 10", "Only 20"]
    answer: 0
    explanation: "BETWEEN is inclusive on both ends — careful with dates and timestamps."
---

## [overview] Choosing the right rows
**SQL** is the language you use to ask a database for data. A table may have a million rows, but you usually need only a few.

```sql
SELECT name, marks
FROM students
WHERE marks >= 40
ORDER BY marks DESC;
```

Read it line by line:

- `SELECT`: show these columns.
- `FROM`: use this table.
- `WHERE`: keep only the rows that match.
- `ORDER BY`: sort them. `DESC` means the biggest first.

## [why] Why precision matters

A filter decides which data your conclusion is based on. Small mistakes change results silently:
- `<>` dropping NULL rows,
- `OR`/`AND` precedence including rows you meant to exclude,
- `BETWEEN` on timestamps missing the last day,
- case-sensitive text matches missing "north".

There's no error message — just a wrong number. Knowing exactly how filters behave is what makes your numbers trustworthy.

## [intuition] A sieve with three outcomes

Picture `WHERE` as a sieve that keeps only rows where the condition is definitely **TRUE**. For most rows, a condition is TRUE or FALSE. But when a value is **NULL** (unknown), the answer to "is the status not cancelled?" is "I don't know" — **UNKNOWN** — and the sieve discards it. That's **three-valued logic**, and it explains nearly every NULL surprise.

## [technical] Filtering and sorting reference
### More detail about this topic

Most analysis questions start by **selecting a subset** of rows: paid orders in March, customers in the EU, tickets still open. In SQL that's the `WHERE` clause, followed by `ORDER BY` to sort and `LIMIT` to cap the output.

```sql
SELECT order_id, customer_id, amount, order_date
FROM orders
WHERE status = 'paid'
  AND order_date >= '2024-03-01' AND order_date < '2024-04-01'
ORDER BY amount DESC
LIMIT 10;
```

This lesson covers every filtering tool, the **NULL** traps that catch even experienced analysts, and sorting rules.


### Comparison and range
- `=`, `<>` (or `!=`), `<`, `<=`, `>`, `>=`.
- `BETWEEN a AND b` — inclusive on both ends. For dates/timestamps prefer half-open ranges: `ts >= '2024-03-01' AND ts < '2024-04-01'`.
- `IN ('paid', 'shipped')` — shorthand for several `=` joined by OR.

### Pattern matching
- `LIKE 'INV-%'` — `%` any number of characters, `_` exactly one.
- Case sensitivity depends on the database: SQLite's LIKE is case-insensitive for ASCII; PostgreSQL's isn't (use `ILIKE` or `LOWER(col) LIKE ...`).
- Leading wildcards (`'%abc'`) can't use normal indexes → slower.

### Logical operators and precedence
`NOT` > `AND` > `OR`. When mixing AND and OR, **always use parentheses**.

### NULL handling
| Expression | Result when x is NULL |
|---|---|
| `x = 5`, `x <> 5` | UNKNOWN (row dropped) |
| `x IS NULL` | TRUE |
| `COALESCE(x, 0)` | 0 |
| `NULLIF(x, 0)` | NULL if x = 0 (handy for safe division) |
| `x NOT IN (1, NULL)` | never TRUE |

### DISTINCT
`SELECT DISTINCT region FROM customers` — unique rows across all selected columns. Using DISTINCT to "fix" duplicate rows from a bad join hides the real problem.

### ORDER BY
- Multiple keys: `ORDER BY region ASC, amount DESC`.
- NULL position varies (SQLite/MySQL: first in ASC; PostgreSQL: last) — control it with `NULLS LAST` where supported or `ORDER BY x IS NULL, x`.
- Add a **unique tie-breaker** (`order_id`) for deterministic order.
- Without ORDER BY, row order is **not guaranteed**.

### LIMIT / OFFSET
`LIMIT 10 OFFSET 20` → rows 21–30. Called `TOP` in SQL Server and `FETCH FIRST n ROWS ONLY` in standard SQL.

### Logical query order
`FROM → WHERE → GROUP BY → HAVING → SELECT → DISTINCT → ORDER BY → LIMIT`. That's why a column alias defined in SELECT can be used in ORDER BY but not in WHERE.

## [simple] A simple program to start with

`WHERE` chooses rows, and `ORDER BY` sorts them.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE students (name TEXT, marks INTEGER)")
db.execute("INSERT INTO students VALUES ('Asha', 90), ('Ben', 35), ('Chen', 70)")

query = """
SELECT name, marks
FROM students
WHERE marks >= 40
ORDER BY marks DESC
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 90)
('Chen', 70)
```

**What it does:** Ben has fewer than 40 marks, so he is not in the result. `DESC` puts the highest marks first.

## [example] Worked example: three NULL and precedence traps

On an `orders` table where some statuses are NULL (not yet set):
1. "Orders that aren't cancelled" with `status <> 'cancelled'` silently excludes NULL statuses.
2. `region = 'North' OR region = 'South' AND amount > 100` returns *all* North orders.
3. `customer_id NOT IN (SELECT customer_id FROM blocked)` returns nothing if `blocked` contains a NULL.

The code runs each trap and its fix.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INT, region TEXT,
                     status TEXT, amount REAL, order_date TEXT);
INSERT INTO orders VALUES
 (1, 10, 'North', 'paid',      50,  '2024-03-01'),
 (2, 11, 'North', 'cancelled', 300, '2024-03-05'),
 (3, 12, 'South', 'paid',      150, '2024-03-09'),
 (4, 13, 'South', NULL,        80,  '2024-03-15'),
 (5, 14, 'West',  'shipped',   220, '2024-03-31 18:30:00'),
 (6, NULL,'North', NULL,       120, '2024-04-01');
CREATE TABLE blocked (customer_id INT);
INSERT INTO blocked VALUES (11), (NULL);
""")
q = lambda sql: [r[0] for r in con.execute(sql)]

print("1. <> 'cancelled'               :", q("SELECT order_id FROM orders WHERE status <> 'cancelled'"))
print("   fix with IS NULL             :", q("SELECT order_id FROM orders WHERE status <> 'cancelled' OR status IS NULL"))

print("2. OR/AND without parentheses   :", q("SELECT order_id FROM orders WHERE region = 'North' OR region = 'South' AND amount > 100"))
print("   with parentheses             :", q("SELECT order_id FROM orders WHERE (region = 'North' OR region = 'South') AND amount > 100"))

print("3. NOT IN with a NULL in list   :", q("SELECT order_id FROM orders WHERE customer_id NOT IN (SELECT customer_id FROM blocked)"))
print("   NOT EXISTS                   :", q("""SELECT order_id FROM orders o WHERE NOT EXISTS
                                             (SELECT 1 FROM blocked b WHERE b.customer_id = o.customer_id)"""))

print("4. BETWEEN dates (misses 18:30) :", q("SELECT order_id FROM orders WHERE order_date BETWEEN '2024-03-01' AND '2024-03-31'"))
print("   half-open range              :", q("SELECT order_id FROM orders WHERE order_date >= '2024-03-01' AND order_date < '2024-04-01'"))

print("\nTop 3 by amount, ties broken by id, NULL status shown as 'pending':")
for row in con.execute("""SELECT order_id, COALESCE(status, 'pending') AS status, amount
                          FROM orders ORDER BY amount DESC, order_id LIMIT 3"""):
    print("  ", row)
```

Each pair shows a silent difference — no error, just different rows. Order 4 (NULL status) disappears from the first query, order 1 (a small North order) sneaks into the second, the third returns **nothing at all**, and the `BETWEEN` version loses order 5 placed at 18:30 on 31 March because `'2024-03-31 18:30:00'` sorts after `'2024-03-31'`.

## [mistakes] Common mistakes

- `= NULL` instead of `IS NULL`.
- `<>`/`NOT IN` silently excluding NULLs.
- Mixing AND/OR without parentheses.
- `BETWEEN` with timestamps; use half-open ranges.
- Relying on default row order without ORDER BY.
- Filtering on a SELECT alias in WHERE (not allowed — WHERE runs before SELECT).
- Using `DISTINCT` to hide duplicates from a faulty join.

## [summary] Summary
- `WHERE` chooses rows, and `ORDER BY` sorts them.
- Use `AND` when both rules must be true, and `OR` when one is enough.
- An empty value is called `NULL`. Find it with `IS NULL`, not with `= NULL`.
