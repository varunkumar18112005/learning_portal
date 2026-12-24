---
slug: distributed-ml
summary: Distributed machine learning processes data and trains or tunes models across many machines when one isn't enough. Learn the data-parallel processing model (partitioning, map/reduce, shuffles, skew) used by Spark, Dask and Ray, mergeable statistics and algorithms (sufficient statistics, sketches), distributed feature engineering and batch inference, communication-efficient training (parameter servers, all-reduce, one-shot averaging, local SGD), distributed hyperparameter search, and fault tolerance. Also covered is when not to distribute (a big single machine or smarter sampling is often enough). Partition-based algorithms are implemented and verified against single-machine results, with skew and shuffle costs quantified.
difficulty: advanced
minutes: 45
prerequisites: [distributed-training, pandas]
visualizations: [kmeans]
next: federated-learning
tags: [distributed machine learning, spark, dask, ray, mapreduce, partitioning, data skew, shuffle, mergeable statistics, parameter server, local sgd, distributed hyperparameter tuning, batch inference]
practice:
  - q: "How do you compute a global mean and variance over 100 partitions without moving all data to one machine?"
    solution: "Each partition computes (count n, sum s, sum of squares q), or better (n, mean, M2) to be numerically stable. These are mergeable: combine pairwise with Chan's parallel algorithm, where n = n_a + n_b, δ = mean_b − mean_a, mean = mean_a + δ·n_b/n, and M2 = M2_a + M2_b + δ²·n_a·n_b/n. The variance is M2/n (or M2/(n − 1)). Only a few numbers per partition move over the network."
  - q: "Your Spark job is slow because one task takes 40 minutes while others take 1 minute. What's happening and how do you fix it?"
    solution: "Data skew: one key (e.g. a 'null' customer ID or one huge customer) holds a disproportionate share of rows after a groupBy or join, so a single task processes most of the data. Fixes: filter or handle the hot keys separately; salt keys (append a random suffix, aggregate twice); broadcast the small side of joins; enable adaptive query execution with skew-join handling; repartition by a better key."
interview:
  - q: "You need to generate embeddings for 2 billion documents weekly. Design the pipeline."
    a: "Treat it as distributed batch inference. Store documents in partitioned Parquet in object storage. Use Ray Data or Spark with GPU workers: read partitions, tokenize on CPU workers, then batch-embed on GPU actors that each load the model once (actor pool sized to the GPUs), with large batches sorted by length to reduce padding. Write embeddings back as Parquet keyed by document ID and content hash. Process incrementally, re-embedding only new or changed documents (by hash) instead of all 2B each week. Make it fault tolerant with idempotent writes per partition and retries, track progress per partition, use spot instances with checkpointed progress, and autoscale the cluster. Validate with sample-based checks (norms, duplicate rates, retrieval recall on a benchmark) before swapping the index. Estimate throughput (docs/s per GPU) to size the cluster for the time window and cost."
quiz:
  - kind: mcq
    prompt: "A 'shuffle' in Spark/Dask is expensive because:"
    options: ["It uses GPUs", "It redistributes data across the network by key, with disk and network I/O", "It sorts files alphabetically", "It deletes partitions"]
    answer: 1
    explanation: "Minimise wide transformations."
  - kind: mcq
    prompt: "Mergeable statistics allow:"
    options: ["Exact results only on one machine", "Computing per-partition summaries and combining them into the global result", "Skipping data validation", "Avoiding partitioning"]
    answer: 1
    explanation: "Counts, sums, sketches (HyperLogLog, t-digest)."
  - kind: mcq
    prompt: "Before distributing a 50 GB tabular training job you should first consider:"
    options: ["A larger single machine, efficient formats, sampling, or out-of-core libraries", "Always using 100 nodes", "Rewriting in Java", "Removing validation"]
    answer: 0
    explanation: "Distribution adds complexity and overhead."
---

## [overview] Distributed ML building blocks

| Layer | Tools | Pattern |
|---|---|---|
| Data processing / features | **Spark** (PySpark, Spark SQL), **Dask**, **Ray Data**, Beam/Dataflow, Polars streaming | partition → map → shuffle/reduce |
| Distributed training (classic ML) | Spark MLlib, XGBoost/LightGBM distributed, Dask-ML | data-parallel with histogram/gradient aggregation |
| Distributed deep learning | DDP/FSDP via Ray Train, TorchDistributor | see *Distributed training* |
| Hyperparameter tuning | Ray Tune, Optuna (distributed storage), Katib | many independent trials + early stopping |
| Batch inference | Ray Data actors, Spark pandas UDFs, Dataflow | load model once per worker, batch |
| Orchestration | Airflow, Dagster, Prefect, Kubeflow Pipelines | DAGs of distributed steps |

Core ideas: partitioning, data locality, **narrow vs wide transformations** (shuffles), **skew**, mergeable summaries, idempotent tasks and retries.

## [why] Why this matters for AI engineers

- Feature pipelines, embedding backfills and evaluations often exceed one machine.
- Most distributed-job pain comes from shuffles, skew and serialization — not the ML.
- Knowing when *not* to distribute saves enormous complexity.

## [intuition] The intuition

Counting votes in a country: each polling station counts its own ballots (map), sends only totals (small summaries), and the centre adds them up (reduce). You never ship every ballot to the capital. The slow part is when ballots must be re-sorted between stations (shuffle), or one station has ten times more voters (skew).

## [technical] How it works

- **Mergeable algorithms**: sums, counts, mean/variance (Chan), min/max, histograms, HyperLogLog (distinct counts), t-digest/KLL (quantiles), Count-Min (frequencies), gradient sums, k-means sufficient statistics (per-cluster sums and counts).
- **Distributed GBMs**: workers build gradient histograms per feature; histograms are all-reduced; split decisions are global.
- **Communication-efficient optimisation**: parameter servers (async), all-reduce (sync), local SGD / periodic averaging, one-shot averaging (works for convex models; fails for independently trained non-convex models such as neural nets).
- **Skew handling**: salting, broadcast joins, AQE, custom partitioners.
- **Fault tolerance**: lineage recomputation (Spark), task retries (Ray), checkpointing, idempotent outputs.

```pysnippet
# PySpark: distributed feature engineering + pandas UDF batch inference
from pyspark.sql import functions as F
df = spark.read.parquet("s3://lake/events/")
feats = df.groupBy("user_id").agg(F.count("*").alias("n_events"), F.avg("amount").alias("avg_amount"))
@F.pandas_udf("double")
def score(n_events: pd.Series, avg_amount: pd.Series) -> pd.Series:
    return pd.Series(model.predict_proba(pd.concat([n_events, avg_amount], axis=1))[:, 1])   # model broadcast once per worker
feats.withColumn("churn_score", score("n_events", "avg_amount")).write.parquet("s3://lake/scores/")
# Ray Data: ds.map_batches(EmbedderActor, concurrency=8, num_gpus=1, batch_size=256)
```

## [simple] A simple program to start with

Split a big job, let each computer do a part, then join the results.

```python
texts = ["cat dog cat", "dog dog", "cat bird"]        # one per computer

def count_words(text):                                # map
    counts = {}
    for word in text.split():
        counts[word] = counts.get(word, 0) + 1
    return counts

total = {}
for part in map(count_words, texts):                  # reduce
    for word, count in part.items():
        total[word] = total.get(word, 0) + count

print(total)
```

```output
{'cat': 3, 'dog': 3, 'bird': 1}
```

**What it does:** Each computer counts its own text (**map**), and then the counts are added together (**reduce**). Spark works in this way with huge data.

## [example] Worked example: shuffle cost

A join of 2 TB with 10 GB: shuffling both moves ~2 TB across the network; broadcasting the 10 GB table to 100 executors moves 1 TB but avoids shuffling 2 TB and the sort — and if the small side is 1 GB, broadcast moves only 100 GB. Choose broadcast when the small side fits in executor memory.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
data = rng.lognormal(3, 1, 1_000_000)
partitions = np.array_split(data, 64)                                     # 64 'workers'

# 1) Mergeable mean/variance (Chan et al.) vs single machine
def summarize(x):
    return (len(x), x.mean(), ((x - x.mean()) ** 2).sum())
def merge(a, b):
    n = a[0] + b[0]
    d = b[1] - a[1]
    return (n, a[1] + d * b[0] / n, a[2] + b[2] + d * d * a[0] * b[0] / n)
total = summarize(partitions[0])
for p in partitions[1:]:
    total = merge(total, summarize(p))
print(f"distributed mean {total[1]:.6f} var {total[2] / total[0]:.4f} | single machine mean {data.mean():.6f} var {data.var():.4f}")
print(f"bytes moved: {64 * 3 * 8} (summaries) vs {data.nbytes:,} (raw data)")

# 2) Distributed k-means: workers send per-cluster (sum, count); driver updates centroids
X = np.r_[rng.normal((0, 0), 1, (30000, 2)), rng.normal((6, 6), 1, (30000, 2)), rng.normal((0, 8), 1, (30000, 2))]
rng.shuffle(X)
parts = np.array_split(X, 16)
C = X[rng.choice(len(X), 3, replace=False)]
for it in range(10):
    sums, counts = np.zeros_like(C), np.zeros(3)
    for P in parts:                                                       # map (on each worker)
        lab = np.argmin(((P[:, None] - C) ** 2).sum(-1), 1)
        for k in range(3):
            sums[k] += P[lab == k].sum(0)
            counts[k] += (lab == k).sum()
    C = sums / counts[:, None]                                            # reduce (on the driver)
print("distributed k-means centroids:", np.round(C[np.argsort(C[:, 0] + C[:, 1])], 2).tolist())

# 3) Data skew: task time is driven by the biggest partition
keys = np.where(rng.random(1_000_000) < 0.3, 0, rng.integers(1, 10_000, 1_000_000))   # 30% of rows share key 0 (e.g. 'null')
def task_sizes(keys, n_tasks=100, salt=1):
    k = keys * salt + (rng.integers(0, salt, len(keys)) if salt > 1 else 0)
    return np.bincount(k % n_tasks, minlength=n_tasks)
for salt in (1, 20):
    sizes = task_sizes(keys, salt=salt)
    print(f"salt {salt:2d}: largest task {sizes.max():,} rows vs median {int(np.median(sizes)):,} -> stage time ~{sizes.max() / np.median(sizes):.1f}x the median task")

# 4) One-shot model averaging vs full-data training (logistic regression), IID vs non-IID partitions
from sklearn.datasets import make_classification
Xc, yc = make_classification(20000, 20, n_informative=10, random_state=0)
Xt, yt, Xv, yv = Xc[:16000], yc[:16000], Xc[16000:], yc[16000:]
full = LogisticRegression(max_iter=2000).fit(Xt, yt).score(Xv, yv)
def averaged(parts):
    ms = [LogisticRegression(max_iter=2000).fit(Xt[p], yt[p]) for p in parts]
    avg = LogisticRegression()
    avg.classes_ = ms[0].classes_
    avg.coef_ = np.mean([m.coef_ for m in ms], 0)
    avg.intercept_ = np.mean([m.intercept_ for m in ms], 0)
    return avg.score(Xv, yv)
iid = np.array_split(rng.permutation(16000), 8)
pos, neg = rng.permutation(np.where(yt == 1)[0]), rng.permutation(np.where(yt == 0)[0])
non_iid = [np.r_[pos[i * 900:(i + 1) * 900], neg[i * 100:(i + 1) * 100]] if i % 2 == 0 else
           np.r_[neg[i * 900:(i + 1) * 900], pos[i * 100:(i + 1) * 100]] for i in range(8)]   # each worker ~90% one class
print(f"\nfull data {full:.3f} | one-shot average IID partitions {averaged(iid):.3f} | non-IID partitions {averaged(non_iid):.3f}")
print("averaging works for this convex model, even on label-skewed partitions. Non-convex models are different:")

# 5) Averaging two independently trained neural nets (same architecture) breaks: hidden units don't line up
import warnings
warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPClassifier
nets = [MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, random_state=s).fit(Xt[p], yt[p]) for s, p in enumerate(iid[:2])]
avg_net = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1, random_state=0).fit(Xt[:100], yt[:100])
avg_net.coefs_ = [(a + b) / 2 for a, b in zip(nets[0].coefs_, nets[1].coefs_)]
avg_net.intercepts_ = [(a + b) / 2 for a, b in zip(nets[0].intercepts_, nets[1].intercepts_)]
print(f"MLP worker accuracies {nets[0].score(Xv, yv):.3f}, {nets[1].score(Xv, yv):.3f} -> weight-averaged MLP {avg_net.score(Xv, yv):.3f}")
print("(this is why federated/local SGD averages frequently from a SHARED starting point instead of once at the end)")
```

## [mistakes] Common mistakes

- **Distributing too early** — a 64-core machine with Polars/DuckDB often beats a small cluster.
- **Collecting large data to the driver** (`.collect()`, `.toPandas()`).
- **Ignoring skew**; repeated shuffles; tiny files (millions of small partitions).
- **Loading the model per row** in UDFs instead of once per worker.
- **Non-idempotent writes** that duplicate results on retries.
- **Averaging independently trained neural networks** (hidden units are permuted between runs).

## [summary] Key takeaways

- Distributed ML = partition data, compute locally, move small summaries, combine.
- Use mergeable statistics and sufficient statistics to make algorithms distributable and exact.
- Shuffles and skew dominate cost — broadcast small tables, salt hot keys, use AQE.
- Use Spark/Dask/Ray for processing, tuning and batch inference — but only when a single machine isn't enough.
