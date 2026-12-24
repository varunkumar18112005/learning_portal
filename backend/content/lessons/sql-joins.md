---
slug: sql-joins
summary: "Put two tables together with a column that they share."
difficulty: intermediate
minutes: 50
prerequisites: [sql-aggregation]
visualizations: []
next: sql-subqueries-ctes
tags: [sql, joins, inner join, left join, full outer join, self join, anti join, fan-out, double counting, keys]
practice:
  - q: "customers(customer_id, name) and orders(order_id, customer_id, amount). Return every customer with their number of orders and total spend, including customers with zero orders (show 0, not NULL)."
    solution: "SELECT c.customer_id, c.name, COUNT(o.order_id) AS n_orders, COALESCE(SUM(o.amount), 0) AS total\nFROM customers c\nLEFT JOIN orders o ON o.customer_id = c.customer_id\nGROUP BY c.customer_id, c.name;"
  - q: "employees(emp_id, name, manager_id). List each employee with their manager's name."
    solution: "SELECT e.name AS employee, m.name AS manager\nFROM employees e\nLEFT JOIN employees m ON m.emp_id = e.manager_id;  -- LEFT keeps the CEO (no manager)"
  - q: "You LEFT JOIN customers to orders and add WHERE o.status = 'paid'. Customers with no orders disappear. Why, and how do you fix it?"
    solution: "For customers without orders, o.status is NULL, so the WHERE condition is UNKNOWN and the row is removed — the LEFT JOIN behaves like an INNER JOIN. Move the condition into the join: LEFT JOIN orders o ON o.customer_id = c.customer_id AND o.status = 'paid'."
interview:
  - q: "What is join fan-out and how do you avoid double counting?"
    a: "When a row on one side matches several rows on the other (one-to-many), the join repeats it once per match. Joining orders to both order_items and payments multiplies items × payments for each order, so sums of amounts are inflated. Avoid it by knowing each table's grain and aggregating child tables to the join key (in a CTE or subquery) before joining, and by checking row counts and totals before and after joins."
  - q: "How do you find records in A that have no match in B?"
    a: "An anti-join: LEFT JOIN B ON key WHERE B.key IS NULL, or WHERE NOT EXISTS (SELECT 1 FROM B WHERE B.key = A.key). NOT EXISTS is usually clearest and avoids the NOT IN NULL trap. Example: customers who never ordered."
quiz:
  - kind: mcq
    prompt: "Which join returns all rows from both tables, matched where possible?"
    options: ["INNER", "LEFT", "FULL OUTER", "CROSS"]
    answer: 2
    explanation: "Unmatched rows from either side appear with NULLs."
  - kind: mcq
    prompt: "A table with 10 rows CROSS JOINed with a table of 5 rows gives:"
    options: ["5 rows", "10 rows", "15 rows", "50 rows"]
    answer: 3
    explanation: "Every combination."
  - kind: mcq
    prompt: "orders (1,000 rows) LEFT JOIN order_items (avg 3 items per order). The result has about:"
    options: ["1,000 rows", "3,000 rows", "333 rows", "1,003 rows"]
    answer: 1
    explanation: "One row per matching item — the order rows fan out."
  - kind: mcq
    prompt: "To keep customers with no orders while counting only paid orders, put status = 'paid':"
    options: ["In WHERE", "In the ON clause of the LEFT JOIN", "In ORDER BY", "In GROUP BY"]
    answer: 1
    explanation: "WHERE on the right table turns the LEFT JOIN into an INNER JOIN."
---

## [overview] Joins combine related tables
Data is often kept in more than one table. One table has the customers, and another has the orders. A **join** puts them together.

It needs a column that both tables share, such as the customer number:

```sql
SELECT customers.name, orders.item
FROM customers
JOIN orders ON customers.id = orders.customer_id;
```

- `JOIN` shows only customers who have an order.
- `LEFT JOIN` shows **all** customers, even those without an order.

## [why] Why joins are critical — and dangerous

Almost every real question needs more than one table: revenue by customer segment (orders + customers), margin by category (order_items + products), conversion by campaign (sessions + campaigns). Joins are also the #1 source of wrong numbers: lost rows (inner join where a left join was needed) and **double counting** (one-to-many fan-out). Mastering joins means mastering both.

## [intuition] Matching cards

Imagine two stacks of cards: customers and orders. A join walks through every pair that satisfies the condition and glues them together.
- **INNER**: only pairs that match.
- **LEFT**: every customer card, glued to each matching order — or to a blank card if none.
- If a customer has 3 orders, their card appears **3 times** in the result. That's fan-out — correct for listing orders, but wrong if you then sum a customer-level field like credit limit.

## [technical] Join types and patterns
### More detail about this topic

Relational data is split across tables to avoid duplication: `customers`, `orders`, `order_items`, `products`. **Joins** combine them using **keys**:

- a **primary key** uniquely identifies a row (`customers.customer_id`);
- a **foreign key** references a primary key in another table (`orders.customer_id`).

```sql
SELECT o.order_id, c.name, o.amount
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id;
```


| Join | Returns |
|---|---|
| `INNER JOIN` | matching pairs only |
| `LEFT JOIN` | all left rows + matches (NULLs if none) |
| `RIGHT JOIN` | all right rows + matches (rarely used; swap tables instead) |
| `FULL OUTER JOIN` | all rows from both sides (SQLite ≥ 3.39, PostgreSQL) |
| `CROSS JOIN` | every combination (n × m rows) — date spines, scenario grids |

### Relationship cardinality
- **One-to-one**: customer ↔ customer_profile.
- **One-to-many**: customer → orders (most common).
- **Many-to-many**: orders ↔ products via a bridge table (order_items).
Know the cardinality before joining — it determines the row count of the result.

### Patterns
- **Anti-join** (A without B): `LEFT JOIN ... WHERE b.key IS NULL` or `NOT EXISTS`.
- **Semi-join** (A with at least one B, no duplication): `WHERE EXISTS (SELECT 1 FROM b WHERE ...)`.
- **Self-join**: a table joined to itself (employee → manager, consecutive events).
- **Non-equi join**: `ON o.order_date BETWEEN p.valid_from AND p.valid_to` (price valid at order time).
- **Multiple keys**: `ON a.store_id = b.store_id AND a.date = b.date`.

### ON vs WHERE in outer joins
Conditions on the **right** table of a LEFT JOIN belong in `ON` if you want to keep unmatched left rows. A `WHERE` on right-table columns removes them.

### Fan-out and the fix
If `orders` joins to both `order_items` (3 per order) and `payments` (2 per order), each order appears 3 × 2 = 6 times. Fix: **aggregate each child table to the order grain first**, then join one-to-one.

### Validation habits
- Count rows before and after each join.
- Check key uniqueness: `SELECT key, COUNT(*) FROM t GROUP BY key HAVING COUNT(*) > 1`.
- Reconcile totals with an independent query.

## [simple] A simple program to start with

A join puts two tables together with a column that they share.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE customers (id INTEGER, name TEXT)")
db.execute("CREATE TABLE orders (customer_id INTEGER, item TEXT)")
db.execute("INSERT INTO customers VALUES (1, 'Asha'), (2, 'Ben')")
db.execute("INSERT INTO orders VALUES (1, 'pen'), (1, 'book')")

query = """
SELECT customers.name, orders.item
FROM customers
LEFT JOIN orders ON customers.id = orders.customer_id
ORDER BY customers.name, orders.item
"""
for row in db.execute(query):
    print(row)
```

```output
('Asha', 'book')
('Asha', 'pen')
('Ben', None)
```

**What it does:** Asha has two orders, so she is there twice. Ben has none. `LEFT JOIN` keeps him with an empty item (`None`); a normal `JOIN` would leave him out.

## [example] Worked example: revenue per customer with items and payments

Tables: `customers`, `orders`, `order_items` (price × qty), `payments` (split payments). The naive query joins everything and sums item revenue — and overstates it for every order with more than one payment. The fixed query aggregates items and payments per order in CTEs first.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE customers (customer_id INT PRIMARY KEY, name TEXT);
CREATE TABLE orders (order_id INT PRIMARY KEY, customer_id INT, status TEXT);
CREATE TABLE order_items (order_id INT, product TEXT, qty INT, price REAL);
CREATE TABLE payments (order_id INT, method TEXT, paid REAL);
INSERT INTO customers VALUES (1,'Ana'), (2,'Ben'), (3,'Chloe'), (4,'Dev');
INSERT INTO orders VALUES (100,1,'paid'), (101,1,'paid'), (102,2,'cancelled'), (103,3,'paid');
INSERT INTO order_items VALUES (100,'Desk',1,200), (100,'Lamp',2,25),
                               (101,'Chair',1,80), (103,'Desk',1,200), (103,'Pen',10,1.5);
INSERT INTO payments VALUES (100,'card',150), (100,'voucher',100), (101,'card',80),
                            (103,'card',115), (103,'card',100);
""")
show = lambda title, sql: print(title, con.execute(sql).fetchall())

show("INNER (customers with orders):",
     "SELECT c.name, o.order_id FROM customers c JOIN orders o ON o.customer_id = c.customer_id")
show("LEFT (everyone):",
     "SELECT c.name, o.order_id FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id")
show("Anti-join (never ordered):",
     "SELECT name FROM customers c WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.customer_id = c.customer_id)")

# ON vs WHERE in a LEFT JOIN
show("\nPaid orders per customer, filter in WHERE:",
     """SELECT c.name, COUNT(o.order_id) FROM customers c LEFT JOIN orders o
        ON o.customer_id = c.customer_id WHERE o.status = 'paid' GROUP BY c.name""")
show("Paid orders per customer, filter in ON:   ",
     """SELECT c.name, COUNT(o.order_id) FROM customers c LEFT JOIN orders o
        ON o.customer_id = c.customer_id AND o.status = 'paid' GROUP BY c.name""")

# Fan-out: items x payments
true_rev = con.execute("SELECT SUM(qty * price) FROM order_items").fetchone()[0]
naive = con.execute("""SELECT SUM(i.qty * i.price) FROM orders o
                       JOIN order_items i ON i.order_id = o.order_id
                       JOIN payments p ON p.order_id = o.order_id""").fetchone()[0]
fixed = con.execute("""
    WITH items AS (SELECT order_id, SUM(qty * price) AS item_rev FROM order_items GROUP BY order_id),
         pays  AS (SELECT order_id, SUM(paid) AS paid FROM payments GROUP BY order_id)
    SELECT SUM(items.item_rev), SUM(pays.paid) FROM orders o
    JOIN items ON items.order_id = o.order_id
    LEFT JOIN pays ON pays.order_id = o.order_id""").fetchone()
print(f"\nTrue item revenue: {true_rev} | naive 3-table join: {naive} | aggregate-then-join: {fixed[0]} (paid {fixed[1]})")
print("Row counts -> orders:", con.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
      "| orders x items x payments:", con.execute("""SELECT COUNT(*) FROM orders o
        JOIN order_items i ON i.order_id = o.order_id JOIN payments p ON p.order_id = o.order_id""").fetchone()[0])
```

The output shows each pitfall: the `WHERE` version silently drops Ben (cancelled order only) and Dev (no orders), while the `ON` version keeps them with 0. The naive three-table join inflates revenue because orders 100 and 103 have two items **and** two payments each, so every item is counted twice. Aggregating each child table to one row per order first gives the true figure.

## [mistakes] Common mistakes

- **INNER JOIN when you need LEFT** — customers/products without activity vanish from reports.
- **WHERE on the right table** after a LEFT JOIN.
- **Joining two one-to-many children** of the same parent → multiplied sums.
- **Joining on non-unique keys** (e.g. a product table with history rows) without a validity condition.
- **Mismatched key types** (`'0042'` text vs `42` integer) silently producing no matches.
- **Using DISTINCT to hide duplicate rows** instead of fixing the join.

## [summary] Summary
- A join connects two tables with a shared column.
- `JOIN` keeps only matches, and `LEFT JOIN` keeps every row of the first table.
- A customer with three orders appears three times, so be careful when you add things up.
