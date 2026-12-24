---
slug: etl-elt
summary: ETL transforms data before loading it into a warehouse; ELT loads raw data first and transforms it inside the warehouse with SQL. Learn both patterns, incremental loading, change data capture, slowly changing dimensions, the modern ELT stack (dbt) and which to choose for analytics and ML.
difficulty: intermediate
minutes: 35
prerequisites: [data-pipelines, sql]
visualizations: []
next: data-warehouses
tags: [etl, elt, dbt, incremental loading, change data capture, cdc, slowly changing dimensions, upsert]
practice:
  - q: "Your source table has 500 million rows; about 200,000 change per day. How do you load it efficiently every day?"
    solution: "Incremental loading: extract only rows changed since the last successful run using a reliable updated_at watermark (or change data capture from the database log, which also captures deletes), then MERGE/upsert them into the target on the primary key. Store the watermark; reprocess with a small overlap window to catch late commits; periodically reconcile counts or do full refreshes."
  - q: "A customer moves from Berlin to Paris. In a warehouse you need both current and historical analysis (sales by the city the customer lived in at the time). Which technique?"
    solution: "Slowly Changing Dimension Type 2: keep one row per version of the customer with valid_from, valid_to and is_current columns. The Berlin row gets valid_to = move date; a new Paris row starts then. Facts join to the dimension version valid at the transaction time (or via a surrogate key captured at load time)."
  - q: "When would you still choose ETL over ELT?"
    solution: "When data must be transformed before it may be stored centrally — e.g. removing or pseudonymising PII for compliance; when the destination has limited compute or isn't SQL-capable; when transformations need non-SQL processing (parsing binaries, ML enrichment, image processing) before loading; or to reduce volume (filtering/aggregating huge raw streams) before expensive storage."
interview:
  - q: "Explain ETL vs ELT and why ELT became popular."
    a: "ETL extracts from sources, transforms on a separate processing engine, and loads the cleaned results into the warehouse. ELT extracts and loads raw data into the warehouse first, then transforms it there using the warehouse's SQL engine. ELT became popular with cheap, elastic cloud warehouses (BigQuery, Snowflake, Databricks) that separate storage and compute: raw data is preserved for reprocessing, transformations are versioned SQL models (dbt) that analysts can own, and new use cases don't require new extraction jobs. ETL remains useful for compliance-driven pre-load transformations and non-SQL processing."
  - q: "What is change data capture (CDC)?"
    a: "CDC captures inserts, updates and deletes from a source database as they happen, typically by reading its transaction log (e.g. Debezium reading PostgreSQL WAL or MySQL binlog) and publishing change events to a stream (Kafka) or directly to the warehouse. Compared with polling on updated_at, it captures deletes, every intermediate change, and has low latency and low load on the source. Consumers apply the changes to keep replicas or warehouse tables in sync."
quiz:
  - kind: mcq
    prompt: "In ELT, transformations run:"
    options: ["Before loading, on a separate server", "Inside the destination warehouse, after loading raw data", "On the source database only", "Never"]
    answer: 1
    explanation: "Typically as SQL models (dbt)."
  - kind: mcq
    prompt: "A high-water mark (watermark) in incremental loading is:"
    options: ["The largest table", "The last processed updated_at/ID, used to extract only newer changes", "A data quality score", "A backup"]
    answer: 1
    explanation: "Store it after each successful run."
  - kind: mcq
    prompt: "Which captures DELETED source rows reliably?"
    options: ["Polling updated_at", "Log-based change data capture", "SELECT * daily without keys", "Sampling"]
    answer: 1
    explanation: "Deleted rows have no updated_at to poll."
  - kind: mcq
    prompt: "dbt is mainly used for:"
    options: ["Training models", "Managing SQL transformations in the warehouse with tests, docs and dependencies", "Streaming", "Storing files"]
    answer: 1
    explanation: "The 'T' in ELT."
---

## [overview] What are ETL and ELT?

Both move data from operational **sources** into an analytical **destination** (warehouse or lake). The difference is *where and when transformation happens*:

| | ETL (Extract → Transform → Load) | ELT (Extract → Load → Transform) |
|---|---|---|
| Transform where | separate engine (Python, Spark, ETL tool) | inside the warehouse (SQL) |
| Raw data kept? | often not | yes, in raw/staging tables |
| Typical era | on-premise warehouses with scarce compute | cloud warehouses with elastic compute |
| Strengths | pre-load compliance (PII removal), non-SQL processing, smaller loads | flexibility, reprocessing, analyst ownership, simpler ingestion |
| Tools | Spark, Python, Informatica, Glue | Fivetran/Airbyte (EL) + dbt (T) in Snowflake/BigQuery/Databricks |

## [why] Why this matters for AI engineers

- **Training data and features come from these pipelines**; their correctness determines model quality.
- ELT keeps **raw history**, letting you rebuild features or labels with new logic — vital for ML experimentation.
- **Incremental loading and CDC** decide data freshness for features and RAG corpora.
- **Slowly changing dimensions** matter for point-in-time correct training data (what was the customer's plan *at that time*?).
- Many AI-adjacent tasks (embedding pipelines, LLM enrichment of records) are ETL steps.

## [intuition] The intuition

ETL is cooking at home and bringing finished dishes to a party: the kitchen at the venue (warehouse) is small, so everything is prepared beforehand. ELT is bringing raw ingredients to a venue with a huge professional kitchen: you store ingredients there and cook whatever is needed, when needed — and you can cook something new later from the same ingredients.

## [technical] How it works

### Extract

- **Full extract**: copy everything each run — simple, expensive for big tables.
- **Incremental**: extract rows with `updated_at > last_watermark`; store the watermark; allow a small overlap for late commits; deletes need soft-delete flags or CDC.
- **CDC**: stream inserts/updates/deletes from the database log (Debezium, cloud DMS) to Kafka or the warehouse.
- **APIs and files**: pagination, rate limits, schema drift, retries.

### Load

- Append to raw tables with load metadata (`_loaded_at`, `_source_file`).
- **Upsert/MERGE** on primary keys for mutable entities:

```sql
MERGE INTO customers t
USING staging_customers s ON t.customer_id = s.customer_id
WHEN MATCHED THEN UPDATE SET email = s.email, plan = s.plan, updated_at = s.updated_at
WHEN NOT MATCHED THEN INSERT (customer_id, email, plan, updated_at) VALUES (s.customer_id, s.email, s.plan, s.updated_at);
```

- Partition-overwrite for event tables (idempotent by date).

### Transform (layers)

A common layered structure (names vary — bronze/silver/gold or staging/intermediate/marts):

1. **Raw / bronze**: data as received.
2. **Staging / silver**: cleaned, typed, deduplicated, renamed, one model per source table.
3. **Marts / gold**: business entities, facts and dimensions, aggregates, ML feature tables.

### dbt in brief

Each model is a `SELECT` in a file; dbt builds dependency graphs from `ref()` calls, materialises models as views/tables/incremental tables, runs tests (`unique`, `not_null`, `accepted_values`, `relationships`), and generates documentation and lineage.

```sql
-- models/marts/fct_orders.sql
{{ config(materialized="incremental", unique_key="order_id") }}
SELECT o.order_id, o.customer_id, o.amount, o.created_at
FROM {{ ref("stg_orders") }} o
{% if is_incremental() %}
WHERE o.updated_at > (SELECT MAX(updated_at) FROM {{ this }})
{% endif %}
```

### Slowly changing dimensions (SCD)

| Type | Behaviour |
|---|---|
| Type 1 | overwrite (no history) |
| Type 2 | new row per change with `valid_from`, `valid_to`, `is_current` |
| Type 3 | keep previous value in an extra column |

Type 2 enables point-in-time joins: join facts to the dimension row valid at the event time.

## [simple] A simple program to start with

ETL means Extract, Transform, Load: take the data, change it, save it.

```python
# Extract: take the raw data
raw = [("pen", "10"), ("book", "50")]

# Transform: change the text prices into numbers
clean = []
for item, price in raw:
    clean.append((item, int(price)))

# Load: save it in the final place
warehouse = {}
for item, price in clean:
    warehouse[item] = price

print(warehouse)
```

```output
{'pen': 10, 'book': 50}
```

**What it does:** In ELT, the last two steps change places: you save the raw data first and change it later, inside the warehouse.

## [example] Worked example: incremental customer sync with SCD2

Day 1: full load of 1M customers into `dim_customer` (all `is_current = true`, `valid_from = signup`).

Day 2: extract 3,200 rows with `updated_at > watermark`. For each changed customer whose tracked attributes (plan, city) changed:

1. Close the current row: `valid_to = change time`, `is_current = false`.
2. Insert a new row with the new attributes, `valid_from = change time`, `valid_to = NULL`, `is_current = true`.
3. Customers with only untracked changes (e.g. last_login) are updated in place (Type 1).

A churn model's training table now joins each prediction date to the customer's plan **at that date**, not today's plan — eliminating a subtle leakage where customers who downgraded before churning looked like "basic plan churners" from day one.

## [python_full] Full program (longer)

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect(":memory:")
conn.executescript("""
CREATE TABLE src_customers (customer_id INTEGER PRIMARY KEY, city TEXT, plan TEXT, updated_at TEXT);
CREATE TABLE dim_customer (sk INTEGER PRIMARY KEY AUTOINCREMENT, customer_id INTEGER, city TEXT, plan TEXT,
                           valid_from TEXT, valid_to TEXT, is_current INTEGER);
CREATE TABLE etl_state (name TEXT PRIMARY KEY, watermark TEXT);
""")
conn.executemany("INSERT INTO src_customers VALUES (?, ?, ?, ?)", [
    (1, "Berlin", "basic", "2024-01-10"), (2, "Paris", "premium", "2024-01-12"), (3, "Madrid", "basic", "2024-01-15")])

def incremental_scd2_load(conn, run_ts):
    wm = conn.execute("SELECT watermark FROM etl_state WHERE name='customers'").fetchone()
    wm = wm[0] if wm else "1900-01-01"
    changed = conn.execute("SELECT * FROM src_customers WHERE updated_at > ?", (wm,)).fetchall()   # extract
    for cid, city, plan, upd in changed:
        cur = conn.execute("SELECT sk, city, plan FROM dim_customer WHERE customer_id=? AND is_current=1", (cid,)).fetchone()
        if cur and (cur[1], cur[2]) == (city, plan):
            continue                                            # no tracked change
        if cur:                                                 # close the old version
            conn.execute("UPDATE dim_customer SET valid_to=?, is_current=0 WHERE sk=?", (upd, cur[0]))
        conn.execute("INSERT INTO dim_customer (customer_id, city, plan, valid_from, valid_to, is_current) VALUES (?, ?, ?, ?, NULL, 1)",
                     (cid, city, plan, upd))
    new_wm = max([c[3] for c in changed], default=wm)
    conn.execute("INSERT INTO etl_state VALUES ('customers', ?) ON CONFLICT(name) DO UPDATE SET watermark=excluded.watermark", (new_wm,))
    conn.commit()
    print(f"run {run_ts}: extracted {len(changed)} changed rows (watermark {wm} -> {new_wm})")

incremental_scd2_load(conn, "2024-02-01")
# Source changes: customer 1 moves to Paris, customer 2 downgrades, customer 3 only touched (no tracked change)
conn.execute("UPDATE src_customers SET city='Paris', updated_at='2024-03-05' WHERE customer_id=1")
conn.execute("UPDATE src_customers SET plan='basic', updated_at='2024-03-20' WHERE customer_id=2")
conn.execute("UPDATE src_customers SET updated_at='2024-03-21' WHERE customer_id=3")
incremental_scd2_load(conn, "2024-04-01")
incremental_scd2_load(conn, "2024-04-02")                     # rerun: nothing new, idempotent

print(pd.read_sql_query("SELECT * FROM dim_customer ORDER BY customer_id, valid_from", conn))

# Point-in-time join: which plan/city did each customer have at the time of each order?
conn.executescript("""
CREATE TABLE fct_orders (order_id INTEGER, customer_id INTEGER, amount REAL, ordered_at TEXT);
INSERT INTO fct_orders VALUES (10, 1, 50, '2024-02-15'), (11, 1, 70, '2024-03-10'), (12, 2, 90, '2024-03-01'), (13, 2, 20, '2024-04-01');
""")
print(pd.read_sql_query("""
SELECT o.order_id, o.customer_id, o.ordered_at, d.city, d.plan
FROM fct_orders o JOIN dim_customer d
  ON d.customer_id = o.customer_id
 AND o.ordered_at >= d.valid_from AND (d.valid_to IS NULL OR o.ordered_at < d.valid_to)
ORDER BY o.order_id""", conn))
```

## [mistakes] Common mistakes

- **Full reloads of huge tables** every run (slow and costly) — or incremental loads that **miss deletes and late updates**.
- **Watermarks updated before the load succeeds**, silently skipping data after a failure.
- **Overwriting dimensions without history** when analyses or ML need point-in-time values.
- **Transformations scattered across scripts** without tests or lineage (use dbt-style models).
- **Loading PII into the warehouse unprotected** when it should be masked first.
- **Non-idempotent loads** that duplicate rows on retries.

## [summary] Key takeaways

- ETL transforms before loading; ELT loads raw data and transforms in the warehouse — the modern default.
- Load incrementally with watermarks or CDC; upsert with MERGE; keep loads idempotent.
- Structure transformations in layers (raw → staging → marts) as tested SQL models (dbt).
- Use SCD Type 2 to preserve history for point-in-time correct analytics and ML datasets.
