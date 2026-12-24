---
slug: analytics-engineering
summary: Building reliable, reusable analytics models the dbt way — layered models (staging, intermediate, marts), SQL-based transformations with refs and lineage, materialisations (view, table, incremental), tests (unique, not null, relationships, accepted values), documentation, version control and code review, and a shared metrics layer.
difficulty: intermediate
minutes: 50
prerequisites: [da-data-validation]
visualizations: []
next: data-governance-privacy
tags: [analytics engineering, dbt, data modeling, staging, marts, data tests, lineage, incremental models, version control, elt]
practice:
  - q: "Design dbt-style layers for an e-commerce warehouse with raw orders, order_items, customers and payments tables."
    solution: "Staging (one per source table, light cleaning: rename, cast types, standardise statuses): stg_orders, stg_order_items, stg_customers, stg_payments. Intermediate: int_order_totals (items aggregated per order joined to payments). Marts: fct_orders (one row per order with revenue, discount, payment status, customer_id, order_date) and dim_customers (one row per customer with first_order_date, lifetime orders, segment). Tests: unique/not_null on primary keys, relationships from fct_orders.customer_id to dim_customers, accepted_values on status."
  - q: "Write a dbt-style data test (as a SQL query) that fails if any order's payments don't sum to its order total within 0.01."
    solution: "SELECT o.order_id, o.order_total, SUM(p.amount) AS paid\nFROM {{ ref('fct_orders') }} o\nJOIN {{ ref('stg_payments') }} p USING (order_id)\nGROUP BY o.order_id, o.order_total\nHAVING ABS(o.order_total - SUM(p.amount)) > 0.01\n— a dbt singular test passes when the query returns zero rows."
interview:
  - q: "What is analytics engineering?"
    a: "It's the discipline of transforming raw data into clean, tested, documented, reusable data models that analysts and BI tools can trust — applying software engineering practices (version control, code review, testing, CI, modular code) to analytics SQL. Tools like dbt let you write SELECT-based models with dependencies (ref), build them in the warehouse (ELT), test assumptions (unique, not null, relationships), generate documentation and lineage, and define shared metrics."
  - q: "Why layer models into staging, intermediate and marts?"
    a: "Staging isolates source-specific cleaning in one place per source table, so changes upstream are fixed once. Intermediate models hold reusable business logic. Marts are business-facing facts and dimensions optimised for analysis and BI. Layering avoids duplicated logic, makes lineage clear, keeps models small and testable, and lets many reports reuse the same trusted definitions."
quiz:
  - kind: mcq
    prompt: "In dbt, `{{ ref('stg_orders') }}` is used to:"
    options: ["Hard-code a table name", "Reference another model so dbt builds dependencies and lineage", "Create a Python function", "Delete a table"]
    answer: 1
    explanation: "ref builds the DAG."
  - kind: mcq
    prompt: "Which materialisation only processes new or changed rows on each run?"
    options: ["view", "table", "incremental", "ephemeral"]
    answer: 2
    explanation: "Good for large, append-heavy facts."
  - kind: mcq
    prompt: "A generic test that every value of fct_orders.customer_id exists in dim_customers is:"
    options: ["unique", "not_null", "relationships", "accepted_values"]
    answer: 2
    explanation: "Referential integrity."
  - kind: mcq
    prompt: "Staging models should mainly:"
    options: ["Contain complex business logic and joins", "Do light, source-specific cleaning (rename, cast, standardise)", "Be dashboards", "Be skipped"]
    answer: 1
    explanation: "Keep business logic downstream."
---

## [overview] From scripts to a data product

**Analytics engineering** sits between data engineering (moving data) and analysis (answering questions). It turns raw tables loaded into a warehouse into **clean, tested, documented models** — facts and dimensions — that every analyst and dashboard can reuse.

The best-known tool is **dbt** (data build tool): you write SQL `SELECT` statements as *models*, reference other models with `ref()`, and dbt builds them in the right order in your warehouse, runs **tests**, and generates **documentation and lineage**.

```text
raw (loaded by ETL/ELT tools)
  → staging      stg_orders, stg_customers      (rename, cast, clean — 1:1 with sources)
  → intermediate int_order_totals               (reusable logic)
  → marts        fct_orders, dim_customers       (business-facing facts & dimensions)
  → BI / notebooks / reverse ETL
```

## [why] Why analysts should care

In many teams, analysts own the SQL that defines key tables. Without structure you get copy-pasted queries with slightly different logic, broken dashboards when a source changes, and nobody knowing where a number comes from. Analytics engineering practices give you **one trusted definition**, **automated checks**, **clear lineage** and **reviewed changes** — and "analytics engineer" is a common career step for SQL-strong analysts.

## [intuition] A professional kitchen's mise en place

Ingredients (raw data) are washed and cut once at prep stations (staging), combined into base sauces (intermediate), then plated into dishes (marts). Every chef uses the same base sauce recipe; the head chef tastes it (tests) before service. Nobody improvises a different tomato sauce per plate.

## [technical] Core practices

### Layers and naming
- `stg_<source>__<table>`: one per source table; rename columns, cast types, standardise values, no joins (or minimal).
- `int_<description>`: reusable joins/aggregations.
- `fct_<event>` (one row per event/transaction) and `dim_<entity>` (one row per entity) in marts.

### Models and refs
Each model is a `SELECT`. `ref('model')` declares dependencies, so dbt builds a **DAG** and you get lineage graphs. `source('app', 'orders')` declares raw tables (with freshness checks).

### Materialisations
| Type | Behaviour | Use for |
|---|---|---|
| view | query stored, computed on read | light staging models |
| table | rebuilt fully each run | marts of moderate size |
| incremental | append/merge new rows only | large event/fact tables |
| ephemeral | inlined as CTE | small helper logic |

### Tests
- Generic: `unique`, `not_null`, `relationships`, `accepted_values` (declared in YAML).
- Singular: custom SQL that returns failing rows (e.g. payments ≠ order total).
- Source freshness; row-count and anomaly checks; contracts on column types.

### Documentation
YAML descriptions for models and columns; generated docs site with lineage. Document grain ("one row per order"), keys and metric definitions.

### Engineering workflow
Git version control, branches and pull requests with code review, CI that builds and tests changed models, separate dev/prod environments, scheduled production runs (dbt Cloud, Airflow, etc.).

### Metrics / semantic layer
Define metrics (revenue, active customers) once in code so BI tools query consistent definitions.

## [simple] A simple program to start with

Clean the data once, test it, and let everyone use the same table.

```python
raw = [{"id": 1, "state": " PAID "}, {"id": 2, "state": "open"}]

clean = [{"id": row["id"], "status": row["state"].strip().lower()} for row in raw]
print(clean)

ids = [row["id"] for row in clean]
print("Each id is there once:", len(ids) == len(set(ids)))
print("Only known statuses:", all(row["status"] in {"paid", "open"} for row in clean))
```

```output
[{'id': 1, 'status': 'paid'}, {'id': 2, 'status': 'open'}]
Each id is there once: True
Only known statuses: True
```

**What it does:** The first part cleans the text. The last two lines are tests that run every day. dbt is a tool that does this with SQL.

## [example] Worked example

Problem: three dashboards compute "orders" differently. Solution: build `fct_orders` with one row per order (grain documented), net revenue logic, status standardised in `stg_orders`, and tests (unique order_id, not null customer_id, relationships to dim_customers, accepted status values). Point all dashboards to `fct_orders`. A source system renames `state` to `status` → only `stg_orders` changes, tests confirm everything still holds.

```sql
-- models/staging/stg_shop__orders.sql
select
    id                         as order_id,
    customer                   as customer_id,
    cast(created_at as date)   as order_date,
    lower(trim(state))         as status,
    amount_cents / 100.0       as gross_amount
from {{ source('shop', 'orders') }}
where not is_test
```

## [python_full] Full program (longer)

```python
import sqlite3
import graphlib

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE raw_orders (id INT, customer INT, created_at TEXT, state TEXT, amount_cents INT, is_test INT);
INSERT INTO raw_orders VALUES (1,10,'2024-05-01 10:00',' Paid',2500,0),(2,11,'2024-05-01 12:00','paid',4000,0),
  (3,10,'2024-05-02 09:00','REFUNDED',1500,0),(4,12,'2024-05-03 15:00','paid',9900,1),(5,13,'2024-05-03 16:00','paid',3000,0);
CREATE TABLE raw_customers (id INT, name TEXT, country TEXT);
INSERT INTO raw_customers VALUES (10,'Ana','PT'),(11,'Ben','UK'),(12,'QA bot','US');
""")

models = {   # name -> SQL using {ref:name}
    "stg_orders": """SELECT id AS order_id, customer AS customer_id, DATE(created_at) AS order_date,
                     LOWER(TRIM(state)) AS status, amount_cents / 100.0 AS gross_amount
                     FROM raw_orders WHERE is_test = 0""",
    "stg_customers": "SELECT id AS customer_id, name, country FROM raw_customers",
    "dim_customers": """SELECT c.customer_id, c.name, c.country, MIN(o.order_date) AS first_order_date,
                        COUNT(o.order_id) AS orders
                        FROM {ref:stg_customers} c LEFT JOIN {ref:stg_orders} o USING (customer_id)
                        GROUP BY c.customer_id, c.name, c.country""",
    "fct_orders": """SELECT order_id, customer_id, order_date, status,
                     CASE WHEN status = 'refunded' THEN 0 ELSE gross_amount END AS net_amount
                     FROM {ref:stg_orders}""",
}
deps = {m: {d for d in models if "{ref:" + d + "}" in sql} for m, sql in models.items()}
order = list(graphlib.TopologicalSorter(deps).static_order())
print("Build order (DAG):", " -> ".join(order))
for m in order:
    sql = models[m]
    for d in deps[m]:
        sql = sql.replace("{ref:" + d + "}", d)
    con.execute(f"CREATE VIEW {m} AS {sql}")

tests = {
    "unique fct_orders.order_id": "SELECT order_id FROM fct_orders GROUP BY order_id HAVING COUNT(*) > 1",
    "not_null fct_orders.customer_id": "SELECT * FROM fct_orders WHERE customer_id IS NULL",
    "accepted_values fct_orders.status": "SELECT * FROM fct_orders WHERE status NOT IN ('paid','refunded','cancelled')",
    "relationships fct_orders.customer_id -> dim_customers": """SELECT f.* FROM fct_orders f
        LEFT JOIN dim_customers d USING (customer_id) WHERE d.customer_id IS NULL""",
}
for name, sql in tests.items():
    failing = con.execute(sql).fetchall()
    print(f"{'PASS' if not failing else 'FAIL'}  {name}" + (f"  -> failing rows: {failing}" if failing else ""))

print("\nfct_orders:", con.execute("SELECT * FROM fct_orders").fetchall())
print("dim_customers:", con.execute("SELECT * FROM dim_customers").fetchall())
```

The script does in miniature what dbt does: it reads each model's `ref`s, builds them in dependency order, and runs generic tests that return failing rows. The standardised statuses (" Paid" → "paid") pass `accepted_values`, but the `relationships` test **fails** — order 5 belongs to customer 13, who is missing from the customers source. That's exactly the kind of silent data problem tests are for: you'd fix the source sync (or add an "unknown customer" row) before the dashboard undercounts customers.

## [mistakes] Common mistakes

- **Business logic in staging** or duplicated across marts.
- **Undocumented grain** → double counting in joins.
- **No tests** on primary keys and relationships.
- **Hard-coded table names** instead of `ref`/`source` (no lineage, wrong environments).
- **Full rebuilds of huge tables** where incremental models fit.
- **Changing production models without review/CI.**

## [summary] Summary

- Analytics engineering turns raw data into tested, documented, reusable models.
- Layer models: staging → intermediate → marts (facts and dimensions).
- dbt-style `ref()` builds a DAG with lineage; choose view/table/incremental materialisations.
- Test keys, relationships, accepted values and freshness; document grain and definitions.
- Use version control, code review, CI and a shared metrics layer.
