---
slug: batch-processing
summary: Batch processing handles large, bounded datasets on a schedule — nightly feature builds, training-set generation, batch scoring, embedding whole corpora. Learn the MapReduce idea, Spark's DataFrames and lazy execution, partitioning and shuffles, data skew, and when batch beats real-time.
difficulty: intermediate
minutes: 40
prerequisites: [data-pipelines, data-lakes]
visualizations: []
next: stream-processing
tags: [batch processing, spark, mapreduce, distributed computing, shuffle, partitioning, data skew, batch inference]
practice:
  - q: "Count word frequencies across 10 TB of text using the MapReduce model. Describe the map, shuffle and reduce phases."
    solution: "Map: each worker reads a split of the files and emits (word, 1) for every word (often pre-aggregated locally with a combiner to (word, count)). Shuffle: pairs are partitioned by hash(word) so all counts for the same word go to the same reducer. Reduce: each reducer sums counts per word and writes results. In Spark: spark.read.text(...).select(explode(split(...))).groupBy('word').count()."
  - q: "A Spark job joining events (5 TB) with users (200 MB) is slow because of a huge shuffle. How do you speed it up?"
    solution: "Broadcast the small table: send the 200 MB users table to every executor (broadcast hash join, F.broadcast(users)), so the 5 TB table doesn't need to be shuffled by user_id. Also filter and select columns before the join, and check for skewed keys."
  - q: "When should you score a model in batch rather than in real time?"
    solution: "When predictions don't need fresh request-time inputs and can be computed ahead: daily churn scores, weekly recommendations for email campaigns, risk scores refreshed nightly, embeddings for a document corpus. Batch is cheaper (throughput-optimised hardware, spot instances), simpler to operate and easier to monitor; real time is needed when inputs only exist at request time or latency matters (fraud on a payment, search ranking)."
interview:
  - q: "What is a shuffle in Spark and why is it expensive?"
    a: "A shuffle redistributes data across the cluster so that rows with the same key end up in the same partition — required by wide transformations such as groupBy, join (non-broadcast), distinct and repartition. It involves serialising data, writing to local disk, transferring over the network and reading back, so it dominates the cost of many jobs. Minimise shuffles by filtering and projecting early, broadcasting small tables, pre-partitioning/bucketing data on join keys, and avoiding unnecessary repartitions."
  - q: "What is data skew and how do you handle it?"
    a: "Skew is when a few keys hold a disproportionate share of rows (e.g. a 'null' user_id or one huge customer), so the partitions holding them take far longer and the whole stage waits for those stragglers. Mitigations: filter or handle null keys separately, salting (append a random suffix to hot keys to spread them over partitions, then aggregate in two stages), broadcast joins, Spark's adaptive query execution skew-join handling, and splitting hot keys into a separate job."
quiz:
  - kind: mcq
    prompt: "Spark transformations like filter and select are lazy, meaning:"
    options: ["They run immediately", "They build an execution plan that runs only when an action (count, write, collect) is called", "They are slow", "They can't be optimised"]
    answer: 1
    explanation: "Laziness lets the optimiser combine and reorder steps."
  - kind: mcq
    prompt: "Which operation typically causes a shuffle?"
    options: ["filter", "select", "groupBy().agg()", "withColumn"]
    answer: 2
    explanation: "Rows with the same key must be co-located."
  - kind: mcq
    prompt: "Batch processing is best when:"
    options: ["Results are needed within milliseconds", "Large bounded datasets are processed on a schedule and some latency is acceptable", "Data arrives continuously and must be reacted to immediately", "Data is tiny"]
    answer: 1
    explanation: "Throughput over latency."
  - kind: mcq
    prompt: "Calling .collect() on a 2 TB Spark DataFrame:"
    options: ["Is efficient", "Tries to bring all data to the driver and will likely crash it", "Writes to S3", "Samples the data"]
    answer: 1
    explanation: "Write results to storage or aggregate first."
---

## [overview] What is batch processing?

**Batch processing** runs computations over a **bounded** dataset — everything that arrived up to some point — typically on a schedule (hourly, nightly) and optimised for **throughput** rather than latency.

Typical AI/ML batch jobs:

- building daily feature tables and training datasets;
- training and evaluating models;
- **batch inference**: scoring all customers nightly;
- embedding an entire document corpus for RAG;
- deduplicating and filtering LLM training data;
- computing evaluation metrics and reports.

Engines: **Apache Spark** (most common), Dask, Ray Data, Beam, Flink (batch mode), warehouse SQL, DuckDB/Polars for single-machine "big enough" data, and cloud services (EMR, Dataproc, Databricks, Glue).

## [why] Why this matters for AI engineers

- Training data and features are usually produced by batch jobs over months of history.
- **Batch inference** is the simplest, cheapest way to deploy many models.
- Corpus-scale LLM work (embedding, filtering, deduplication) is distributed batch processing.
- Understanding partitions, shuffles and skew is the difference between a 10-minute job and a 10-hour one.

## [intuition] The intuition

Batch processing is doing laundry once a week instead of washing each sock the moment it's dirty. You wait until there's a full load, then process it efficiently in one go. Distributed batch is a laundromat with 100 machines: split the pile (partition), wash in parallel (map), then sort everything by owner (shuffle) and fold each person's clothes together (reduce).

## [technical] How it works

### MapReduce

1. **Map**: each worker processes its split of the input independently, emitting key–value pairs.
2. **Shuffle**: pairs are redistributed so all values for a key go to the same worker.
3. **Reduce**: each worker aggregates values per key.

Spark generalises this into DAGs of transformations with in-memory processing.

### Spark essentials

```pysnippet
from pyspark.sql import SparkSession, functions as F
spark = SparkSession.builder.appName("features").getOrCreate()

events = spark.read.parquet("s3://lake/silver/events/").where(F.col("event_date") >= "2024-03-01")
users = spark.read.parquet("s3://lake/silver/users/")

feats = (events.groupBy("user_id")
               .agg(F.count("*").alias("n_events"),
                    F.sum(F.when(F.col("event") == "purchase", 1).otherwise(0)).alias("n_purchases"))
               .join(F.broadcast(users.select("user_id", "country")), "user_id"))
feats.write.mode("overwrite").partitionBy("country").parquet("s3://lake/gold/user_features/dt=2024-06-01/")
```

- **Lazy evaluation**: transformations (`where`, `select`, `groupBy`, `join`) build a plan; **actions** (`write`, `count`, `collect`) execute it. The Catalyst optimiser pushes filters down and prunes columns.
- **Narrow transformations** (filter, map) stay within partitions; **wide transformations** (groupBy, join, distinct) need a **shuffle**.
- **Partitions** are the unit of parallelism: aim for partitions of ~100–200 MB; too few → idle cores, too many → overhead.
- **Driver vs executors**: never `collect()` big data to the driver.

### Performance tools

| Problem | Fix |
|---|---|
| reading too much | partition pruning, column selection, Parquet |
| large shuffles | broadcast joins for small tables, bucketing, pre-aggregation |
| skewed keys | salting, adaptive query execution, handle nulls separately |
| Python UDF slowness | built-in functions, vectorised pandas UDFs |
| small output files | `coalesce`/`repartition` before writing |
| recomputation | `cache()`/`persist()` reused DataFrames |

### Batch inference at scale

- Load the model once per executor/worker, not per row (`mapInPandas`, pandas UDFs, Ray Data `map_batches`).
- Score in batches sized for the hardware (GPU batch size).
- Write predictions with model version and timestamp.
- Make jobs idempotent and partitioned by date.

### Single-machine alternatives

Data under ~100 GB often fits a single large machine: DuckDB and Polars process it fast with far less complexity than a cluster.

## [simple] A simple program to start with

Batch processing collects work and does it all together.

```python
orders = [100, 50, 70, 30, 60, 90]
batch_size = 2

for start in range(0, len(orders), batch_size):
    batch = orders[start:start + batch_size]
    print("Batch", batch, "total", sum(batch))
```

```output
Batch [100, 50] total 150
Batch [70, 30] total 100
Batch [60, 90] total 150
```

**What it does:** Six orders are handled two at a time. A shop that adds up all its sales every night is doing batch processing.

## [example] Worked example: embedding a 50-million-document corpus

1. Read document IDs and text from Parquet in the lake (500 partitions).
2. Ray Data `map_batches` with an embedding model on 16 GPUs; each worker loads the model once, processes batches of 256 texts.
3. Throughput ≈ 2,000 docs/s per GPU → 32,000 docs/s → about 26 minutes for 50M documents.
4. Write `(doc_id, embedding, model_version)` to Parquet; bulk-load into the vector index.
5. Nightly incremental batch: only new or changed documents (by content hash) are embedded.

Doing the same with one request per document to a single online endpoint would take days.

## [python_full] Full program (longer)

```python
from collections import Counter, defaultdict
import time
import numpy as np
import pandas as pd

# MapReduce word count, simulated across 'workers'
docs = ["the model learns patterns", "the data feeds the model", "patterns in the data",
        "batch jobs process the data", "the model scores customers nightly"] * 200
splits = np.array_split(np.array(docs, dtype=object), 4)               # 4 input splits

def map_phase(split):                                                   # map + local combiner
    return Counter(word for doc in split for word in doc.split())

def shuffle(mapped, n_reducers=3):
    buckets = [defaultdict(list) for _ in range(n_reducers)]
    for counter in mapped:
        for word, count in counter.items():
            buckets[hash(word) % n_reducers][word].append(count)       # same word -> same reducer
    return buckets

def reduce_phase(bucket):
    return {word: sum(counts) for word, counts in bucket.items()}

mapped = [map_phase(s) for s in splits]
reduced = {}
for bucket in shuffle(mapped):
    reduced.update(reduce_phase(bucket))
print("top words:", sorted(reduced.items(), key=lambda kv: -kv[1])[:4])
print("matches single-machine count:", reduced == dict(Counter(w for d in docs for w in d.split())))

# Data skew: one hot key makes one partition the straggler
rng = np.random.default_rng(0)
keys = np.where(rng.random(100_000) < 0.4, "null_user", rng.integers(0, 5000, 100_000).astype(str))
part_sizes = pd.Series(keys).map(lambda k: hash(k) % 8).value_counts().sort_index()
print("\nrows per partition (skewed):", part_sizes.tolist())
salted = [k + f"#{rng.integers(0, 8)}" if k == "null_user" else k for k in keys]   # salting the hot key
print("rows per partition (salted): ", pd.Series(salted).map(lambda k: hash(k) % 8).value_counts().sort_index().tolist())

# Broadcast join vs shuffle join, conceptually: small table copied to every worker
users = pd.DataFrame({"user": range(5000), "country": rng.choice(["DE", "FR", "US"], 5000)})
events = pd.DataFrame({"user": rng.integers(0, 5000, 200_000), "value": rng.random(200_000)})
lookup = dict(zip(users.user, users.country))                          # 'broadcast' the small side
event_parts = [events.iloc[i::4] for i in range(4)]           # 4 partitions of the big table
joined = pd.concat([p.assign(country=p.user.map(lookup)) for p in event_parts])
print("\nrevenue by country (broadcast join):", joined.groupby("country").value.sum().round(0).to_dict())

# Batch inference: load the model once per worker, score in batches
class Model:
    def __init__(self):
        time.sleep(0.05)                                                # expensive load (weights, GPU init)
        self.w = np.array([0.8, -0.5, 0.3])
    def predict(self, X):
        return 1 / (1 + np.exp(-X @ self.w))

X_all = rng.normal(size=(40_000, 3))
def score_partition(part):
    model = Model()                                                     # once per partition/worker
    return np.concatenate([model.predict(b) for b in np.array_split(part, max(1, len(part) // 1024))])
t = time.perf_counter()
preds = np.concatenate([score_partition(p) for p in np.array_split(X_all, 4)])   # each call = one worker's partition
print(f"\nscored {len(preds)} rows in {time.perf_counter() - t:.2f}s with 4 model loads")
t = time.perf_counter()
_ = [Model().predict(x[None]) for x in X_all[:40]]
print(f"per-row model loading: 40 rows took {time.perf_counter() - t:.2f}s  <- never do this")
```

## [mistakes] Common mistakes

- **Collecting big data to the driver** or converting huge Spark DataFrames to pandas.
- **Row-by-row Python UDFs** where built-in functions or vectorised UDFs exist.
- **Shuffle joins with small tables** instead of broadcasting.
- **Ignoring skew**, leaving one task running for hours.
- **Loading models per row** in batch inference.
- **Using a cluster for data that fits on one machine.**
- **Non-idempotent outputs** (appending) that duplicate on reruns.

## [summary] Key takeaways

- Batch processing handles bounded data on schedules, optimised for throughput.
- MapReduce: map → shuffle by key → reduce; Spark generalises it with lazy, optimised DataFrame plans.
- Performance comes from reading less, avoiding shuffles (broadcast small tables), handling skew and right-sizing partitions.
- Batch inference and corpus embedding load models once per worker and process data in large batches.
