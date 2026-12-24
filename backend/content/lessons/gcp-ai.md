---
slug: gcp-ai
summary: A practical map of Google Cloud for AI engineers. It covers Vertex AI (Model Garden with Gemini and partner models including Claude, Agent Builder, RAG Engine and Vector Search, custom training, pipelines, the model registry, online and batch prediction, model monitoring, evaluation), BigQuery ML and BigQuery's vector search, Cloud Run (including GPUs) and GKE for serving, TPUs and GPUs, Document AI and other prebuilt APIs, and controls (IAM service accounts, VPC Service Controls, CMEK, quotas). Batch prediction sizing, a TPU/GPU choice heuristic and a serving-option chooser are implemented, with SDK usage shown as reference snippets.
difficulty: intermediate
minutes: 40
prerequisites: [cloud-deployment]
visualizations: []
next: gpu-fundamentals
tags: [google cloud, gcp, vertex ai, model garden, gemini, vector search, bigquery ml, cloud run, gke, tpu, document ai, vpc service controls]
practice:
  - q: "When would you use BigQuery ML instead of Vertex AI custom training?"
    solution: "When the data already lives in BigQuery and the model is a standard type (linear or logistic regression, boosted trees, k-means, matrix factorisation, ARIMA_PLUS time series, or calling remote models and embeddings). BigQuery ML lets analysts train and predict with SQL, without moving data or managing infrastructure. Use Vertex custom training when you need custom architectures, deep learning frameworks, GPUs or TPUs, or complex pipelines."
  - q: "What does VPC Service Controls add beyond IAM?"
    solution: "IAM decides who can call an API. VPC Service Controls create a service perimeter around projects and services (BigQuery, Cloud Storage, Vertex AI), so data cannot be copied out of the perimeter even by an identity with valid credentials, for example from a stolen token used outside the corporate network. It mitigates data exfiltration risk for sensitive ML data."
interview:
  - q: "Design a scalable semantic product search on Google Cloud."
    a: "Product data lives in BigQuery. Generate embeddings with a Vertex AI text or multimodal embedding model in a scheduled pipeline (batch prediction or a Dataflow job), writing vectors back to BigQuery and Cloud Storage. Index them in Vertex AI Vector Search (ANN with metadata filtering for category and availability), or use BigQuery VECTOR_SEARCH for simpler, lower-QPS cases. Serve a query API on Cloud Run: embed the query, run an ANN search with filters, optionally rerank, and apply business rules, with caching in Memorystore. Update the index incrementally with streaming updates for stock changes. Use IAM service accounts per component, VPC Service Controls around data projects, and CMEK if required. Monitor latency and recall with Cloud Monitoring and an offline evaluation set, and run A/B tests on click-through. Infrastructure in Terraform, CI/CD with Cloud Build or GitHub Actions using Workload Identity Federation."
quiz:
  - kind: mcq
    prompt: "TPUs are best suited to:"
    options: ["General web hosting", "Large-scale matrix-heavy training/inference (especially JAX/TensorFlow, also PyTorch/XLA)", "Relational databases", "Small scripts"]
    answer: 1
    explanation: "Google's ML accelerators."
  - kind: mcq
    prompt: "Vertex AI Model Garden offers:"
    options: ["Only Google models", "A catalogue of first-party, open and partner models to deploy or call", "Data labelling only", "Billing reports"]
    answer: 1
    explanation: "Gemini, Gemma, Llama, Claude and more."
  - kind: mcq
    prompt: "Cloud Run is:"
    options: ["A data warehouse", "A serverless container platform (scale to zero, optional GPUs)", "A TPU type", "An IAM role"]
    answer: 1
    explanation: "Great for model APIs."
---

## [overview] Google Cloud for AI engineers

| Need | Services |
|---|---|
| Foundation models & agents | **Vertex AI**: Gemini API, **Model Garden** (Gemma, Llama, Claude, Mistral…), Agent Builder / Agent Engine, RAG Engine, grounding with Google Search, evaluation service |
| Retrieval | **Vertex AI Vector Search**, BigQuery `VECTOR_SEARCH`, AlloyDB/Cloud SQL pgvector |
| Custom ML | Vertex AI Workbench, custom training (GPUs/TPUs), hyperparameter tuning, **Pipelines** (Kubeflow), Model Registry, Feature Store, Experiments |
| Inference | Vertex online prediction endpoints, batch prediction, **Cloud Run** (with GPUs), GKE (GPU/TPU node pools) |
| Analytics ML | **BigQuery ML** (SQL training/prediction, remote models, embeddings) |
| Prebuilt AI | Document AI, Speech-to-Text, Text-to-Speech, Vision, Translation |
| Data | Cloud Storage, BigQuery, Dataflow, Pub/Sub, Dataproc |
| Security & ops | IAM + service accounts, Workload Identity Federation, VPC Service Controls, CMEK, Secret Manager, Cloud Logging/Monitoring |

## [why] Why this matters for AI engineers

- Google Cloud offers TPUs, Gemini and strong data tooling (BigQuery) — common for data-heavy AI teams.
- Vertex AI provides managed MLOps across the lifecycle.
- Cloud Run is one of the simplest ways to deploy containerised model APIs.

## [intuition] The intuition

Google Cloud's AI stack revolves around data gravity: BigQuery is a huge lake where your data already sits, Vertex AI is the boathouse for building, launching and monitoring models on that lake, and Cloud Run is the quick ferry that gets your model API to users.

## [technical] How it works

```pysnippet
from google import genai
client = genai.Client(vertexai=True, project="my-proj", location="us-central1")
resp = client.models.generate_content(model="gemini-2.5-flash", contents="Summarise this incident report: ...")

# Claude on Vertex AI (partner model) via the Anthropic SDK's Vertex client
from anthropic import AnthropicVertex
claude = AnthropicVertex(project_id="my-proj", region="us-east5")
msg = claude.messages.create(model="claude-...", max_tokens=300, messages=[{"role": "user", "content": "Hello"}])

# BigQuery ML: train and predict with SQL
# CREATE OR REPLACE MODEL ds.churn OPTIONS(model_type='BOOSTED_TREE_CLASSIFIER', input_label_cols=['churned']) AS SELECT * FROM ds.train;
# SELECT * FROM ML.PREDICT(MODEL ds.churn, TABLE ds.current_customers);

# Cloud Run with a GPU for a small open model server
# gcloud run deploy llm --image=... --gpu=1 --gpu-type=nvidia-l4 --cpu=8 --memory=32Gi --max-instances=3 --no-allow-unauthenticated
```

## [simple] A simple program to start with

On Google Cloud, data often lives in BigQuery, and Vertex AI trains and serves the model. Here is the idea without an account.

```python
import sqlite3

bigquery = sqlite3.connect(":memory:")                 # in place of BigQuery
bigquery.execute("CREATE TABLE sales (day INTEGER, amount INTEGER)")
bigquery.execute("INSERT INTO sales VALUES (1, 100), (2, 120), (3, 140)")

average = bigquery.execute("SELECT AVG(amount) FROM sales").fetchone()[0]
print("Average sales from SQL:", average)
```

```output
Average sales from SQL: 120.0
```

**What it does:** In BigQuery you ask questions with SQL, just like this. Here a small local database takes its place.

## [example] Worked example: batch prediction sizing

Embed 20M product descriptions at ~1,500 per second per worker: one worker needs 20e6/1500 ≈ 3.7 hours; 8 workers ≈ 28 minutes — a scheduled batch job is far cheaper than keeping an online endpoint for this.

## [python_full] Full program (longer)

```python
import math

# 1) Batch job sizing: workers needed to meet a deadline
def batch_plan(items, per_worker_per_s, deadline_min, cost_per_worker_hour):
    one_worker_h = items / per_worker_per_s / 3600
    workers = max(1, math.ceil(one_worker_h * 60 / deadline_min))
    wall_min = one_worker_h * 60 / workers
    return workers, wall_min, workers * math.ceil(wall_min / 60 * 4) / 4 * cost_per_worker_hour   # billed per 15 min (illustrative)
for deadline in (240, 60, 30):
    w, t, c = batch_plan(20_000_000, 1500, deadline, 0.9)
    print(f"deadline {deadline:3d} min -> {w:2d} workers, {t:5.1f} min wall-clock, ~${c:.2f}")

print("for embarrassingly parallel batch work, more workers cost about the same in total - they just finish sooner")

# 2) Accelerator heuristic (rules of thumb, not benchmarks): what to try first
def choose_accelerator(job):
    if job["framework"] in ("jax", "tensorflow") and job["scale"] == "large":
        return "TPU (v5e for cost-efficient, v5p/Trillium for largest training)"
    if job["task"] == "inference" and job["params_b"] <= 8:
        return "NVIDIA L4 (Cloud Run GPU or GKE) - cost-efficient inference"
    if job["task"] == "inference":
        return "A100/H100 80GB (GKE/Vertex) or TPU v5e for large-model serving"
    if job["params_b"] >= 30:
        return "H100/H200 multi-node (A3 VMs) or TPU v5p pods"
    return "A100 40/80GB or L4 for small fine-tunes"
jobs = {"Gemma 2B chatbot API": {"framework": "pytorch", "task": "inference", "params_b": 2, "scale": "small"},
        "70B model serving": {"framework": "pytorch", "task": "inference", "params_b": 70, "scale": "large"},
        "JAX pretraining run": {"framework": "jax", "task": "training", "params_b": 7, "scale": "large"},
        "LoRA fine-tune 8B": {"framework": "pytorch", "task": "training", "params_b": 8, "scale": "small"}}
print()
for name, j in jobs.items():
    print(f"{name:22s} -> {choose_accelerator(j)}")

# 3) Serving option chooser for GCP
def choose_serving(rps_peak, needs_gpu, team_has_k8s, data_in_bq_only):
    if data_in_bq_only:
        return "BigQuery ML batch predictions (no serving infra)"
    if needs_gpu and rps_peak > 50:
        return "GKE with GPU node pools (or Vertex endpoint) - sustained GPU load"
    if not team_has_k8s or rps_peak < 50:
        return "Cloud Run" + (" with GPU" if needs_gpu else "") + " - scale to zero, simple ops"
    return "GKE / Vertex online prediction"
print()
for args in [(5, False, False, False), (20, True, False, False), (300, True, True, False), (0, False, False, True)]:
    print(f"peak {args[0]:3d} rps, gpu={args[1]!s:5s}, k8s team={args[2]!s:5s}, bq-only={args[3]!s:5s} -> {choose_serving(*args)}")
```

## [mistakes] Common mistakes

- **Using service account keys** (JSON files) instead of attached service accounts / Workload Identity Federation.
- **Running online endpoints for batch workloads.**
- **Moving data out of BigQuery** unnecessarily when BigQuery ML or SQL embeddings suffice.
- **Ignoring regional availability** of models, GPUs and TPUs; not requesting quota early.
- **No VPC Service Controls/CMEK** for regulated data.
- **Picking TPUs for PyTorch code** without checking XLA compatibility effort.

## [summary] Key takeaways

- Vertex AI covers models (Gemini, Model Garden incl. partner models), agents, RAG, training, pipelines, registry and endpoints.
- BigQuery ML and vector search bring ML to where data lives; Cloud Run is the simplest serving path.
- Choose GPUs vs TPUs by framework, scale and workload; plan quotas and regions.
- Secure with service accounts, Workload Identity Federation, VPC Service Controls and CMEK.
