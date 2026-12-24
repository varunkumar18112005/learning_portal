---
slug: data-lakes
summary: A data lake stores raw data of any type cheaply in object storage — logs, JSON, Parquet, images, audio — for analytics and ML. Learn lake layers, file formats (Parquet, Avro, JSON), partitioning, open table formats (Delta Lake, Iceberg, Hudi) that create the lakehouse, and how to avoid the data swamp.
difficulty: intermediate
minutes: 35
prerequisites: [data-warehouses, structured-unstructured]
visualizations: []
next: batch-processing
tags: [data lake, lakehouse, parquet, object storage, s3, delta lake, iceberg, partitioning, medallion architecture]
practice:
  - q: "Design the folder layout for raw clickstream events landing in S3 hourly, to be queried mostly by date."
    solution: "s3://company-lake/bronze/clickstream/event_date=2024-06-01/hour=13/part-0000.parquet (Hive-style partitions on the most common filter), with files of ~128 MB–1 GB, compacted regularly. Register the table in a catalog (Glue/Unity/Hive metastore) so engines can prune partitions; consider an open table format (Iceberg/Delta) for schema evolution, ACID updates and time travel."
  - q: "Why is Parquet preferred over CSV for analytics in a lake?"
    solution: "Parquet is columnar (read only needed columns), compressed (often 5–10× smaller), typed with an embedded schema (no parsing ambiguity), and stores per-row-group statistics for skipping data. CSV must be fully parsed as text, has no types or schema, is larger and can't skip columns."
  - q: "Your lake has 2 million tiny 10 KB files per day. What problems does this cause and how do you fix it?"
    solution: "The 'small files problem': listing and opening millions of files dominates query time, metadata overhead grows, and engines parallelise poorly. Fix by buffering writes into larger files, running compaction jobs (OPTIMIZE in Delta, rewrite_data_files in Iceberg) to target ~128 MB–1 GB files, and choosing coarser partitions."
interview:
  - q: "Data lake vs data warehouse vs lakehouse?"
    a: "A lake stores raw data of any type in cheap object storage with schema-on-read — flexible and ideal for ML and unstructured data, but without governance it becomes a swamp and lacks ACID transactions. A warehouse stores modelled, structured data with schema-on-write, strong SQL performance and governance, but is less suited to unstructured data and open-format access. A lakehouse adds a transactional table layer (Delta Lake, Apache Iceberg, Hudi) on top of lake files, providing ACID updates, schema enforcement/evolution, time travel and warehouse-like performance, so BI and ML can share one copy of data in open formats."
  - q: "What do open table formats like Delta Lake and Iceberg add on top of Parquet files?"
    a: "A transaction log/metadata layer that tracks which files make up each table version, enabling ACID transactions (concurrent readers and writers see consistent snapshots), updates/deletes/merges (needed for CDC and GDPR deletion), schema enforcement and evolution, time travel (query a past version for reproducibility), partition evolution and hidden partitioning, file-level statistics for skipping, and compaction. Engines like Spark, Trino, Flink, DuckDB and warehouses can read them."
quiz:
  - kind: mcq
    prompt: "Data lakes typically use:"
    options: ["Schema-on-write", "Schema-on-read", "No storage", "Only CSV"]
    answer: 1
    explanation: "Structure is applied when reading."
  - kind: mcq
    prompt: "In the medallion architecture, the 'gold' layer contains:"
    options: ["Raw ingested data", "Cleaned, conformed data", "Business-level aggregates and features ready for consumption", "Backups"]
    answer: 2
    explanation: "Bronze = raw, silver = cleaned, gold = curated."
  - kind: mcq
    prompt: "Time travel in Delta Lake/Iceberg lets you:"
    options: ["Predict the future", "Query a table as of a past version or timestamp", "Speed up writes", "Delete history"]
    answer: 1
    explanation: "Great for reproducible training datasets."
  - kind: mcq
    prompt: "A 'data swamp' is:"
    options: ["A fast lake", "A lake with undocumented, ungoverned, untrusted data nobody can find or use", "A type of file format", "A streaming system"]
    answer: 1
    explanation: "Catalogs, ownership and quality checks prevent it."
---

## [overview] What is a data lake?

A **data lake** is a storage repository that holds large volumes of **raw data in its native format** — structured, semi-structured and unstructured — usually on **object storage** (Amazon S3, Azure Data Lake Storage, Google Cloud Storage).

```text
s3://company-lake/
  bronze/   (raw, as ingested)       clickstream/event_date=2024-06-01/part-000.json.gz
  silver/   (cleaned, typed)         clickstream/event_date=2024-06-01/part-000.parquet
  gold/     (curated, aggregated)    daily_user_features/dt=2024-06-01/...
  unstructured/                      support_calls/2024/06/01/call_123.wav, docs/contracts/*.pdf
```

Data is processed by engines that read files directly: Spark, Trino/Presto, Athena, Flink, DuckDB, Polars, and ML frameworks.

## [why] Why this matters for AI engineers

- **ML needs data warehouses don't handle well**: images, audio, documents, raw logs, embeddings, model checkpoints.
- **Cheap storage** makes it feasible to keep full raw history for reprocessing and retraining.
- **Open formats** (Parquet, Delta, Iceberg) can be read by Spark, pandas, PyTorch data loaders and warehouses alike.
- **Lakehouses** let BI, data engineering and ML share one copy of data with ACID guarantees and time travel — great for reproducible training sets.
- LLM training corpora and RAG document stores typically live in lakes.

## [intuition] The intuition

A warehouse is a library: books are catalogued, shelved by subject and easy to find — but only books are accepted. A lake is a vast storage depot that accepts everything: books, boxes of photos, tapes, crates of raw notes. Cheap and flexible — but without labels and a catalogue it becomes a swamp where nobody can find anything. A lakehouse adds a librarian and a catalogue to the depot.

## [technical] How it works

### File formats

| Format | Type | Strengths | Use |
|---|---|---|---|
| CSV | row, text | universal, human-readable | small exchanges |
| JSON / JSONL | row, text | nested, flexible | raw events, APIs, LLM data |
| Avro | row, binary | schema evolution, fast writes | streaming, ingestion |
| **Parquet** | columnar, binary | compression, column pruning, statistics | analytics, ML features |
| ORC | columnar | similar to Parquet | Hive ecosystems |
| Images/audio/PDF | binary | native | unstructured ML |
| TFRecord, WebDataset, Arrow | binary | fast ML data loading | training pipelines |

### Partitioning

Hive-style folders (`event_date=2024-06-01/`) let engines skip irrelevant data. Partition by the most common filter (usually date) with moderate cardinality; avoid partitioning by high-cardinality IDs (millions of tiny folders).

### File sizing

Target ~128 MB–1 GB files. Compact small files produced by streaming or frequent writes.

### Catalog and governance

A **metastore/catalog** (AWS Glue, Hive Metastore, Unity Catalog, Polaris/Nessie for Iceberg) records tables, schemas, partitions and locations, plus permissions, lineage and ownership. Without it, the lake becomes a swamp.

### Open table formats → lakehouse

**Delta Lake, Apache Iceberg, Apache Hudi** add a metadata/transaction layer over Parquet files:

- ACID transactions and consistent snapshots;
- `UPDATE`, `DELETE`, `MERGE` (CDC, GDPR deletions);
- schema enforcement and evolution;
- **time travel**: `SELECT * FROM t VERSION AS OF 42` / `TIMESTAMP AS OF '2024-06-01'`;
- file statistics for data skipping, compaction, partition evolution.

### Medallion architecture

- **Bronze**: raw data, append-only, as received.
- **Silver**: cleaned, deduplicated, typed, conformed.
- **Gold**: business aggregates, feature tables, ML-ready datasets.

### Reading lake data in Python

```pysnippet
import pandas as pd, duckdb
df = pd.read_parquet("s3://lake/silver/orders/", columns=["order_id", "amount"],
                     filters=[("order_date", ">=", "2024-06-01")])
duckdb.sql("SELECT country, SUM(amount) FROM 'lake/silver/orders/*/*.parquet' GROUP BY country")
```

## [simple] A simple program to start with

A data lake stores every kind of file just as it is. You decide how to read it later.

```python
import json

lake = {
    "sales.csv": "pen,10\nbook,50",
    "user.json": '{"name": "Asha", "age": 20}',
}

for name, content in lake.items():
    if name.endswith(".csv"):
        print(name, "->", [line.split(",") for line in content.split("\n")])
    else:
        print(name, "->", json.loads(content))
```

```output
sales.csv -> [['pen', '10'], ['book', '50']]
user.json -> {'name': 'Asha', 'age': 20}
```

**What it does:** The lake holds a CSV file and a JSON file together. Only when we read a file do we look at its kind and choose how to open it.

## [example] Worked example: reproducible training data with time travel

A team trains a fraud model monthly from a Delta table `silver.transactions` that receives late updates (chargebacks) and GDPR deletions.

1. Each training run records the table version: `version = 1842`.
2. The training set is read with `VERSION AS OF 1842`, so it can be regenerated exactly months later for audits or debugging.
3. Chargebacks arriving later update labels via `MERGE`; the next training run uses version 1907 with corrected labels.
4. A GDPR deletion request removes a customer's rows with `DELETE`; old versions are vacuumed after the retention period, so time travel respects deletion obligations.

## [python_full] Full program (longer)

```python
import os, tempfile, hashlib, json
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
lake = tempfile.mkdtemp(prefix="lake_")

# Bronze: raw JSONL events written per date partition (Hive-style folders)
events = pd.DataFrame({
    "event_id": range(3000),
    "event_date": rng.choice(pd.date_range("2024-06-01", "2024-06-05").strftime("%Y-%m-%d"), 3000),
    "user": rng.integers(1, 300, 3000),
    "event": rng.choice(["view", "click", "purchase"], 3000, p=[0.7, 0.25, 0.05]),
    "value": rng.gamma(2, 20, 3000).round(2),
})
for date, part in events.groupby("event_date"):
    folder = os.path.join(lake, "bronze", "events", f"event_date={date}")
    os.makedirs(folder, exist_ok=True)
    part.drop(columns="event_date").to_json(os.path.join(folder, "part-000.jsonl"), orient="records", lines=True)

def list_files(root):
    return sorted(os.path.relpath(os.path.join(d, f), lake) for d, _, fs in os.walk(root) for f in fs)
print("bronze files:", list_files(os.path.join(lake, "bronze"))[:3], "...")

# Read with partition pruning: only open folders matching the filter
def read_partitioned(table_root, date_from, date_to):
    frames = []
    for name in sorted(os.listdir(table_root)):
        date = name.split("=")[1]
        if date_from <= date <= date_to:                     # pruning happens before reading files
            path = os.path.join(table_root, name, "part-000.jsonl")
            frames.append(pd.read_json(path, lines=True).assign(event_date=date))
    return pd.concat(frames, ignore_index=True)
subset = read_partitioned(os.path.join(lake, "bronze", "events"), "2024-06-04", "2024-06-05")
print(f"read {len(subset)} rows from 2 of 5 partitions")

# Silver: cleaned, typed, deduplicated; Gold: user-level daily features
silver = subset.drop_duplicates("event_id").astype({"user": "int32", "value": "float32"})
gold = silver.pivot_table(index="user", columns="event", values="event_id", aggfunc="count", fill_value=0)
gold["purchase_rate"] = (gold.get("purchase", 0) / gold.sum(axis=1)).round(3)
print(gold.head())

# A minimal 'table format': a transaction log of file versions enables time travel
class TinyTable:
    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)
        self.log = []
    def commit(self, df, note):
        version = len(self.log)
        path = os.path.join(self.root, f"v{version}.json")
        df.to_json(path, orient="records")
        self.log.append({"version": version, "file": path, "note": note, "rows": len(df),
                         "sha": hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]})
    def read(self, version=None):
        entry = self.log[-1 if version is None else version]
        return pd.read_json(entry["file"], orient="records")

labels = TinyTable(os.path.join(lake, "silver", "fraud_labels"))
base = pd.DataFrame({"tx": [1, 2, 3, 4], "fraud": [0, 0, 1, 0]})
labels.commit(base, "initial load")
labels.commit(base.assign(fraud=[0, 1, 1, 0]), "chargeback arrived for tx 2")
labels.commit(base.assign(fraud=[0, 1, 1, 0]).query("tx != 4"), "GDPR deletion of tx 4")
print("\ntransaction log:", json.dumps([{k: e[k] for k in ("version", "note", "rows", "sha")} for e in labels.log], indent=1))
print("training run pinned to version 0:\n", labels.read(0).T, "\nlatest:\n", labels.read().T)
```

## [mistakes] Common mistakes

- **Dumping data without a catalog, owners or documentation** — the data swamp.
- **CSV/JSON for large analytical datasets** instead of Parquet.
- **Over-partitioning** (by user ID or by minute), creating millions of small files.
- **No compaction** for streaming writes.
- **Mutating raw (bronze) data** instead of keeping it immutable and reprocessing.
- **No time travel or version pinning** for training data, breaking reproducibility.
- **Ignoring access control and PII** because "it's just files".

## [summary] Key takeaways

- Lakes store raw data of any type in object storage with schema-on-read; ideal for ML and unstructured data.
- Use Parquet for analytics, sensible date partitions, large files, and a catalog for discovery and governance.
- Open table formats (Delta, Iceberg, Hudi) add ACID, updates, schema evolution and time travel — the lakehouse.
- Organise in bronze/silver/gold layers and pin dataset versions for reproducible training.
