---
slug: data-pipelines
summary: Data pipelines move and transform data automatically and reliably — from sources through cleaning and features to models and dashboards. Learn pipeline design as DAGs, orchestration (Airflow, Prefect, Dagster), idempotency, backfills, retries, scheduling and monitoring, and how ML pipelines extend data pipelines.
difficulty: intermediate
minutes: 40
prerequisites: [software-engineering, sql]
visualizations: []
next: etl-elt
tags: [data pipelines, dag, orchestration, airflow, idempotency, backfill, scheduling, ml pipelines]
practice:
  - q: "A daily job appends yesterday's orders to a table. It failed halfway and was retried, creating duplicates. How do you make it idempotent?"
    solution: "Make each run produce a deterministic result for its partition regardless of how often it runs: write to a date partition and overwrite it (delete-then-insert or INSERT OVERWRITE for dt = run_date), or MERGE/upsert on the primary key, ideally inside a transaction or by writing to a staging location and atomically swapping. Then retries and backfills are safe."
  - q: "Draw the DAG (as a list of dependencies) for: ingest clicks, ingest orders, clean both, join into sessions, compute features, train model, evaluate, deploy if better."
    solution: "ingest_clicks → clean_clicks; ingest_orders → clean_orders; (clean_clicks, clean_orders) → build_sessions → compute_features → train_model → evaluate_model → deploy_if_better. The two ingestion branches run in parallel."
  - q: "What should a pipeline alert on?"
    solution: "Task failures and retries exhausted; runs that miss their SLA (late data, long runtimes); data-quality check failures (row counts far from normal, null rates, schema changes, duplicate keys, freshness — the newest timestamp is too old); and for ML pipelines, evaluation metrics below thresholds and feature drift."
interview:
  - q: "What properties make a data pipeline reliable?"
    a: "Idempotent, deterministic tasks (rerunning a partition gives the same result); atomic writes (no half-written outputs visible); clear dependencies as a DAG; retries with backoff for transient failures; data-quality checks between stages that stop bad data propagating; parameterisation by logical date so backfills are easy; observability (logs, metrics, lineage, alerts on failure, lateness and quality); version-controlled code and configs with tests; and separation of environments (dev/staging/prod)."
  - q: "How does an ML pipeline differ from a data pipeline?"
    a: "It extends a data pipeline with ML stages: dataset/feature generation with point-in-time correctness, training with tracked parameters and artifacts, evaluation against baselines and gates, model registration and versioning, deployment (batch scoring or serving), and monitoring of predictions, drift and performance that may trigger retraining. It must also version data, code and models together for reproducibility, and handle non-determinism and long-running GPU jobs."
quiz:
  - kind: mcq
    prompt: "An idempotent pipeline task:"
    options: ["Runs only once ever", "Produces the same result no matter how many times it's run for the same input", "Never fails", "Runs in parallel"]
    answer: 1
    explanation: "Essential for safe retries and backfills."
  - kind: mcq
    prompt: "A DAG in orchestration means:"
    options: ["A database", "A directed acyclic graph of tasks and dependencies", "A data format", "A distributed file system"]
    answer: 1
    explanation: "No cycles, so there's always a valid execution order."
  - kind: mcq
    prompt: "A backfill is:"
    options: ["Deleting old data", "Running the pipeline for past dates (e.g. after a bug fix or for new features)", "Filling missing values", "A type of index"]
    answer: 1
    explanation: "Parameterising tasks by date makes backfills easy."
  - kind: mcq
    prompt: "Which tool is a workflow orchestrator?"
    options: ["Apache Airflow", "NumPy", "PostgreSQL", "Matplotlib"]
    answer: 0
    explanation: "Also Prefect, Dagster, Kubeflow Pipelines, Argo."
---

## [overview] What is a data pipeline?

A **data pipeline** is an automated sequence of steps that moves data from sources to destinations, transforming it along the way:

```text
sources (DBs, APIs, events, files)
   → ingest → validate → clean/transform → aggregate/features → store (warehouse, lake, feature store)
   → consumers (dashboards, ML training, batch predictions, apps)
```

Pipelines are modelled as **DAGs** (directed acyclic graphs): tasks are nodes, dependencies are edges. An **orchestrator** (Airflow, Prefect, Dagster, Kubeflow Pipelines, Argo, cloud schedulers) runs tasks in dependency order on a schedule or trigger, with retries, logging and alerting.

## [why] Why this matters for AI engineers

- Models need **fresh, correct data continuously** — for retraining, batch scoring and features.
- A model is only as reliable as the pipelines feeding it; **most production ML incidents are data incidents**.
- **ML pipelines** (data → features → training → evaluation → deployment) are built on the same principles.
- **RAG systems** need ingestion pipelines: fetch documents, parse, chunk, embed, index, and refresh on changes.
- You'll be expected to write tasks that are idempotent, testable and observable.

## [intuition] The intuition

A pipeline is a factory assembly line. Raw materials arrive (data sources), stations perform one job each (tasks), conveyor belts connect stations in a fixed order (the DAG), and quality inspectors stop the line when parts are defective (validation). If a station breaks, you fix it and rerun just that station and the ones after it — without producing duplicate products (idempotency).

## [technical] How it works

### Design principles

1. **Small, single-purpose tasks** with clear inputs and outputs.
2. **Idempotency**: rerunning a task for the same logical date gives the same result — overwrite partitions or upsert, never blind appends.
3. **Atomicity**: write to a temporary location and swap, or use transactions, so consumers never see half-written data.
4. **Parameterise by logical date** (`run_date`), not "now", so backfills reproduce history.
5. **Validate between stages**: row counts, schema, nulls, uniqueness, freshness.
6. **Retries with backoff** for transient failures; fail loudly for logic errors.
7. **Observability**: task logs, durations, data volumes, lineage, alerts.
8. **Code in version control, tested**, deployed through CI.

### Scheduling and triggers

- **Time-based**: cron-like schedules (`@daily`, `0 2 * * *`).
- **Event-based**: new file arrives, upstream table updated, message on a queue.
- **Sensors** wait for conditions (upstream data available).
- **SLAs**: alerts when data isn't ready by a deadline.

### An Airflow-style DAG

```pysnippet
from airflow.decorators import dag, task
import pendulum

@dag(schedule="@daily", start_date=pendulum.datetime(2024, 1, 1), catchup=True)
def orders_pipeline():
    @task
    def extract(ds=None):                   # ds = logical date
        return fetch_orders(date=ds)
    @task
    def validate(path):
        check_row_count_and_schema(path)
        return path
    @task
    def load(path, ds=None):
        overwrite_partition("orders", dt=ds, source=path)   # idempotent
    load(validate(extract()))

orders_pipeline()
```

### Backfills

When logic changes or a new feature is added, rerun past dates: `airflow dags backfill -s 2024-01-01 -e 2024-03-31`. Possible only if tasks are idempotent and date-parameterised.

### ML pipeline stages

| Stage | Output | Checks |
|---|---|---|
| build dataset | point-in-time training table | row counts, label rate |
| features | feature tables / feature store | drift vs previous run |
| train | model artifact + metrics (tracked) | training succeeded |
| evaluate | metrics vs baseline/champion | quality gates |
| register | versioned model in registry | approval |
| deploy / batch score | endpoint or prediction table | smoke tests |
| monitor | drift, performance dashboards | alerts, retraining triggers |

Tools: Kubeflow Pipelines, Vertex AI / SageMaker Pipelines, Metaflow, ZenML, MLflow, plus general orchestrators.

## [simple] A simple program to start with

A pipeline is a set of steps that always run in the same order.

```python
def load():
    return [" 10", "20 ", "bad", "30"]

def clean(values):
    return [int(v) for v in values if v.strip().isdigit()]

def summarise(numbers):
    return sum(numbers)

raw = load()
numbers = clean(raw)
print("Clean data:", numbers)
print("Total:", summarise(numbers))
```

```output
Clean data: [10, 20, 30]
Total: 60
```

**What it does:** The output of each step is the input of the next one: load → clean → summarise. Each step is a small function that you can test on its own.

## [example] Worked example: a nightly churn-scoring pipeline

1. `02:00` sensor waits for the `events` partition for yesterday (SLA 03:00).
2. `extract_events(ds)` and `extract_customers(ds)` run in parallel.
3. `validate`: row count within ±30% of the 7-day average; no null customer IDs; schema unchanged.
4. `build_features(ds)`: point-in-time features as of `ds`, written to `features/dt=ds` (overwrite).
5. `score(ds)`: loads the production model version from the registry, writes `churn_scores/dt=ds`.
6. `publish`: atomically swaps the CRM's "latest scores" view to the new partition.
7. `monitor`: compares score distribution with last week's (PSI); alerts if PSI > 0.2.

When a bug in feature logic was found, the team fixed it and backfilled 90 days in an hour, because every task was idempotent and date-parameterised.

## [python_full] Full program (longer)

```python
from collections import deque
import random, time

class Pipeline:
    """A tiny orchestrator: DAG of tasks, topological execution, retries, idempotent partition writes."""
    def __init__(self):
        self.tasks, self.deps = {}, {}
    def task(self, name, depends_on=(), retries=2):
        def wrap(fn):
            self.tasks[name] = (fn, retries)
            self.deps[name] = list(depends_on)
            return fn
        return wrap
    def order(self):
        indeg = {t: len(d) for t, d in self.deps.items()}
        children = {t: [c for c, ds in self.deps.items() if t in ds] for t in self.deps}
        q, out = deque(t for t, k in indeg.items() if k == 0), []
        while q:
            t = q.popleft()
            out.append(t)
            for c in children[t]:
                indeg[c] -= 1
                if indeg[c] == 0:
                    q.append(c)
        if len(out) != len(self.tasks):
            raise ValueError("cycle detected: not a DAG")
        return out
    def run(self, ds):
        results = {}
        for name in self.order():
            fn, retries = self.tasks[name]
            for attempt in range(retries + 1):
                try:
                    results[name] = fn(ds, *[results[d] for d in self.deps[name]])
                    print(f"[{ds}] {name:15s} ok (attempt {attempt + 1})")
                    break
                except ConnectionError as e:
                    print(f"[{ds}] {name:15s} transient failure: {e}; retrying")
                    time.sleep(0.01)
            else:
                raise RuntimeError(f"{name} failed after {retries + 1} attempts")
        return results

warehouse = {}                       # table -> {partition_date: rows}
random.seed(3)
p = Pipeline()

@p.task("extract_orders")
def extract_orders(ds):
    if random.random() < 0.4:
        raise ConnectionError("source API timeout")
    return [{"order_id": f"{ds}-{i}", "amount": round(random.uniform(5, 200), 2)} for i in range(5)]

@p.task("extract_users")
def extract_users(ds):
    return {"active_users": 120}

@p.task("validate", depends_on=["extract_orders"])
def validate(ds, orders):
    assert len(orders) > 0, "no orders"
    assert len({o["order_id"] for o in orders}) == len(orders), "duplicate order ids"
    return orders

@p.task("load", depends_on=["validate"])
def load(ds, orders):
    warehouse.setdefault("orders", {})[ds] = orders     # overwrite the partition -> idempotent
    return len(orders)

@p.task("daily_metrics", depends_on=["load", "extract_users"])
def daily_metrics(ds, n_orders, users):
    revenue = sum(o["amount"] for o in warehouse["orders"][ds])
    warehouse.setdefault("metrics", {})[ds] = {"orders": n_orders, "revenue": round(revenue, 2),
                                               "orders_per_user": round(n_orders / users["active_users"], 3)}
    return warehouse["metrics"][ds]

print("execution order:", p.order())
p.run("2024-06-01")
p.run("2024-06-01")                  # rerun (e.g. after a retry or bug fix): no duplicates
print("partitions:", {k: len(v) for k, v in warehouse["orders"].items()}, "| rows in 2024-06-01:", len(warehouse["orders"]["2024-06-01"]))

# Backfill: run past dates in order
for day in ["2024-05-29", "2024-05-30", "2024-05-31"]:
    p.run(day)
print("metrics:", warehouse["metrics"])

# Contrast: a non-idempotent append duplicates data on rerun
append_table = []
for _ in range(2):
    append_table += [{"order_id": "2024-06-01-0"}]
print("append-only rerun rows:", len(append_table), "<- duplicates")
```

## [mistakes] Common mistakes

- **Blind appends**, so retries and backfills duplicate data.
- **Using "now" instead of the logical run date**, making backfills impossible.
- **No validation between stages** — bad data flows silently into models and dashboards.
- **Huge monolithic tasks** that must be rerun entirely on any failure.
- **Hidden dependencies** (task B reads a table task A writes, but the DAG doesn't say so).
- **No alerting on lateness or data quality**, only on crashes.
- **Business logic in notebooks run by hand** instead of tested, scheduled code.

## [summary] Key takeaways

- Pipelines are DAGs of small tasks run by orchestrators on schedules or events.
- Make tasks idempotent, atomic and parameterised by logical date so retries and backfills are safe.
- Validate data between stages and monitor failures, lateness and quality.
- ML pipelines add training, evaluation gates, registration, deployment and monitoring.
