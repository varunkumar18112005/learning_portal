---
slug: data-warehouses
summary: A data warehouse is a central, structured, query-optimized store for analytics. Learn columnar storage, separation of storage and compute, star schemas with facts and dimensions, partitioning and clustering, cost-aware querying, and how warehouses serve ML training data and features.
difficulty: intermediate
minutes: 35
prerequisites: [sql, etl-elt]
visualizations: []
next: data-lakes
tags: [data warehouse, star schema, fact table, dimension table, columnar storage, olap, partitioning, bigquery, snowflake]
practice:
  - q: "Design a star schema for an e-commerce business that wants revenue by day, product category, customer country and marketing channel."
    solution: "Fact table fct_order_items (grain: one row per order item) with foreign keys date_key, product_key, customer_key, channel_key and measures quantity, revenue, discount. Dimensions: dim_date (date, weekday, month, holiday flag), dim_product (name, category, brand), dim_customer (country, segment — SCD2 if history matters), dim_channel (source, campaign). Queries join the fact to the needed dimensions and aggregate."
  - q: "A query `SELECT * FROM events WHERE user_id = 42` on a 20 TB BigQuery table is slow and expensive. Why, and how do you improve it?"
    solution: "Columnar warehouses charge for and scan every selected column across all partitions; SELECT * reads all columns of all 20 TB. Select only needed columns, filter on the partition column (e.g. event_date in a range) so partitions are pruned, and cluster the table by user_id so the engine skips blocks; for frequent point lookups, use an operational database or a precomputed table."
  - q: "Why are columnar formats faster for analytics than row-based formats?"
    solution: "Analytical queries read few columns over many rows. Columnar storage reads only the needed columns, compresses each column very well (similar values together, run-length/dictionary encoding), and enables vectorised processing and min/max statistics to skip blocks. Row stores read entire rows, wasting I/O on unused columns."
interview:
  - q: "OLTP vs OLAP?"
    a: "OLTP (online transaction processing) systems — PostgreSQL, MySQL — handle many small reads/writes of individual rows with transactions, low latency and normalised schemas; they run applications. OLAP (online analytical processing) systems — warehouses like BigQuery, Snowflake, Redshift, ClickHouse — handle large scans and aggregations over many rows with columnar storage, denormalised star schemas and massive parallelism; they power analytics, BI and ML training data. Data is copied from OLTP to OLAP via ETL/ELT or CDC so analytics don't load the production database."
  - q: "How do warehouses support machine learning?"
    a: "They hold the clean, historical, joined data needed to build training sets (with point-in-time joins and SCD2 dimensions), compute features at scale with SQL, store batch predictions for downstream use, and increasingly run ML in place (BigQuery ML, Snowflake Cortex/Snowpark, Databricks). They also store evaluation results, experiment metadata and monitoring metrics. Feature stores often use the warehouse as their offline store."
quiz:
  - kind: mcq
    prompt: "In a star schema, the fact table contains:"
    options: ["Descriptive attributes only", "Measurements/events with foreign keys to dimensions", "Only dates", "Raw JSON"]
    answer: 1
    explanation: "Dimensions hold the descriptive context."
  - kind: mcq
    prompt: "Partition pruning means:"
    options: ["Deleting partitions", "Skipping partitions that can't match the query's filter", "Splitting columns", "Compressing data"]
    answer: 1
    explanation: "Filter on the partition column to benefit."
  - kind: mcq
    prompt: "Separation of storage and compute in cloud warehouses allows:"
    options: ["Storing data without disks", "Scaling query compute independently of stored data, and many engines on the same data", "Faster OLTP writes", "No need for SQL"]
    answer: 1
    explanation: "Pay for storage and compute separately."
  - kind: mcq
    prompt: "The 'grain' of a fact table is:"
    options: ["Its size", "What one row represents (e.g. one order item)", "Its compression", "Its column order"]
    answer: 1
    explanation: "Declare it first when designing."
---

## [overview] What is a data warehouse?

A **data warehouse** is a central repository of cleaned, integrated, historical data optimised for **analytical queries** (aggregations and scans over many rows). Examples: Snowflake, BigQuery, Amazon Redshift, Azure Synapse, Databricks SQL, ClickHouse.

Key characteristics:

- **Columnar storage** with heavy compression.
- **Massively parallel processing (MPP)**: queries split across many workers.
- **Separation of storage and compute** (cloud): scale independently, pay per use.
- **Schema-on-write**: data is typed and modelled when loaded.
- **Dimensional modelling** (star schemas) for understandable, fast analytics.
- SQL interface for BI tools, analysts, data scientists and ML pipelines.

## [why] Why this matters for AI engineers

- The warehouse is often **the source of truth for training data** and labels.
- **Feature computation** at scale is done with warehouse SQL.
- **Batch predictions** are written back for business use.
- **Cost awareness**: careless queries over terabytes are expensive.
- Warehouses increasingly run **ML and LLM functions in-database** (BigQuery ML, Snowflake Cortex, Databricks AI functions).

## [intuition] The intuition

An operational database is a busy shop counter: fast at serving one customer at a time. A warehouse is the company's archive and analytics department: it holds every receipt ever issued, organised so you can answer "what were total sales per region per month for the last five years?" in seconds — but you wouldn't serve customers from it.

## [technical] How it works

### Columnar storage

Each column is stored separately and compressed (dictionary, run-length, delta encoding). Queries read only the referenced columns; per-block min/max statistics let engines skip irrelevant data. That's why `SELECT *` is costly and selecting 3 of 200 columns is cheap.

### Dimensional modelling (Kimball)

1. **Choose the business process** (orders, sessions, claims).
2. **Declare the grain** (one row per order item).
3. **Identify dimensions** (date, customer, product, channel) — descriptive context.
4. **Identify facts** (quantity, revenue) — numeric measures.

**Star schema**: a central fact table with foreign keys to denormalised dimension tables. **Snowflake schema**: dimensions further normalised (product → category table). Star schemas are simpler and usually faster for BI.

Also common: **wide denormalised tables** ("one big table") for specific use cases, and data vault for raw integration layers.

### Partitioning and clustering

- **Partition** large tables by date (or ingestion time) so queries filtering on date scan only relevant partitions.
- **Cluster / sort** by frequently filtered columns (user_id, country) to skip blocks within partitions.
- **Materialised views** and aggregate tables precompute expensive queries.

### Cost and performance hygiene

- Select only needed columns; filter on partition columns.
- Preview with `LIMIT` doesn't always reduce scanned bytes (engine-dependent) — check the query plan/estimate.
- Avoid repeated heavy joins: build intermediate tables.
- Use approximate functions (`APPROX_COUNT_DISTINCT`) for exploration.

### Warehouse vs lake vs lakehouse

| | Warehouse | Lake | Lakehouse |
|---|---|---|---|
| Data | structured, modelled | any format, raw | open table formats on lake storage |
| Schema | on write | on read | enforced tables + flexibility |
| Users | BI, analysts | data science, ML, engineering | both |
| Examples | Snowflake, BigQuery | S3/ADLS + Spark | Databricks (Delta), Iceberg, Hudi |

## [simple] A simple program to start with

A warehouse keeps clean data from many places so that you can ask questions about it.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE sales (city TEXT, amount INTEGER)")
db.execute("INSERT INTO sales VALUES ('Delhi', 100), ('Pune', 50), ('Delhi', 200)")

rows = db.execute("SELECT city, SUM(amount) FROM sales GROUP BY city")
for city, total in rows:
    print(city, total)
```

```output
Delhi 300
Pune 50
```

**What it does:** We make a table, put three sales in it and ask for the total of each city. This small database works like a tiny warehouse.

## [example] Worked example: revenue by category and country

```sql
SELECT d.month, p.category, c.country, SUM(f.revenue) AS revenue
FROM fct_order_items f
JOIN dim_date d ON f.date_key = d.date_key
JOIN dim_product p ON f.product_key = p.product_key
JOIN dim_customer c ON f.customer_key = c.customer_key
WHERE d.date BETWEEN '2024-01-01' AND '2024-06-30'       -- partition pruning on the fact's date
GROUP BY 1, 2, 3
ORDER BY revenue DESC;
```

On a 5-billion-row fact table partitioned by date and clustered by product_key, the query scans 6 months × 5 columns ≈ 120 GB instead of 4 TB, and finishes in seconds.

For ML, the same model provides features like "customer's revenue in category X over 90 days" with a few `GROUP BY`s.

## [python_full] Full program (longer)

```python
import sqlite3, zlib, json
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
conn = sqlite3.connect(":memory:")

# Dimensions
dates = pd.date_range("2024-01-01", "2024-06-30", freq="D")
dim_date = pd.DataFrame({"date_key": dates.strftime("%Y%m%d").astype(int), "date": dates.strftime("%Y-%m-%d"),
                         "month": dates.strftime("%Y-%m"), "weekday": dates.day_name()})
dim_product = pd.DataFrame({"product_key": range(1, 9), "name": [f"product {i}" for i in range(1, 9)],
                            "category": ["books", "books", "electronics", "electronics", "toys", "toys", "garden", "garden"]})
dim_customer = pd.DataFrame({"customer_key": range(1, 201), "country": rng.choice(["DE", "FR", "US", "IN"], 200)})
# Fact table at the grain: one row per order item
n = 20_000
fct = pd.DataFrame({"date_key": rng.choice(dim_date.date_key, n), "product_key": rng.integers(1, 9, n),
                    "customer_key": rng.integers(1, 201, n), "quantity": rng.integers(1, 4, n)})
price = dim_product.set_index("product_key").category.map({"books": 15, "electronics": 220, "toys": 30, "garden": 45})
fct["revenue"] = (fct.quantity * fct.product_key.map(price) * rng.uniform(0.8, 1.2, n)).round(2)
for name, df in [("dim_date", dim_date), ("dim_product", dim_product), ("dim_customer", dim_customer), ("fct_order_items", fct)]:
    df.to_sql(name, conn, index=False)

print(pd.read_sql_query("""
SELECT d.month, p.category, ROUND(SUM(f.revenue)) AS revenue
FROM fct_order_items f
JOIN dim_date d ON f.date_key = d.date_key
JOIN dim_product p ON f.product_key = p.product_key
JOIN dim_customer c ON f.customer_key = c.customer_key
WHERE c.country = 'DE' AND d.month IN ('2024-05', '2024-06')
GROUP BY d.month, p.category ORDER BY d.month, revenue DESC""", conn))

# Feature for ML from the warehouse: each customer's electronics spend share
print(pd.read_sql_query("""
SELECT f.customer_key,
       ROUND(SUM(CASE WHEN p.category = 'electronics' THEN f.revenue ELSE 0 END) / SUM(f.revenue), 3) AS electronics_share
FROM fct_order_items f JOIN dim_product p USING (product_key)
GROUP BY f.customer_key ORDER BY electronics_share DESC LIMIT 5""", conn))

# Why columnar storage compresses well and reads less: compare row-wise vs column-wise serialisation
big = fct.merge(dim_product, on="product_key").merge(dim_customer, on="customer_key")
row_bytes = zlib.compress("\n".join(json.dumps(r) for r in big.astype(str).to_dict("records")).encode())
col_bytes = sum(len(zlib.compress("\n".join(big[c].astype(str)).encode())) for c in big.columns)
print(f"\ncompressed size  row-oriented: {len(row_bytes) / 1e3:.0f} KB | column-oriented: {col_bytes / 1e3:.0f} KB")
needed = ["category", "revenue"]
read_cols = sum(len(zlib.compress("\n".join(big[c].astype(str)).encode())) for c in needed)
print(f"query touching {needed}: columnar reads {read_cols / 1e3:.0f} KB vs row store {len(row_bytes) / 1e3:.0f} KB")

# Partition pruning: data split by month, query reads only matching partitions
partitions = {m: g for m, g in big.merge(dim_date, on="date_key").groupby("month")}
wanted = ["2024-06"]
scanned = sum(len(partitions[m]) for m in wanted)
print(f"rows scanned with pruning: {scanned} of {len(big)} ({scanned / len(big):.0%})")
```

## [mistakes] Common mistakes

- **Using the warehouse as an application database** (point lookups, high-frequency writes).
- **`SELECT *` over huge tables** and filters that don't use partition columns.
- **Unclear grain** in fact tables, causing double counting when joining.
- **Joining facts to the current dimension version** when history (SCD2) is needed.
- **Copy-pasted metric definitions** across dashboards and notebooks — define them once in models.
- **Running analytical queries against production OLTP databases.**

## [summary] Key takeaways

- Warehouses are columnar, parallel, SQL stores optimised for analytics (OLAP), separate from operational databases (OLTP).
- Model data as star schemas: facts at a declared grain plus descriptive dimensions.
- Partition and cluster large tables, select only needed columns, and watch query costs.
- Warehouses supply training data, features and batch predictions — and increasingly run ML in place.
