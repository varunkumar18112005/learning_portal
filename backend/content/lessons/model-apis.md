---
slug: model-apis
summary: Most models reach users through an HTTP API. Learn to design and build model-serving APIs with FastAPI, covering request and response schemas with Pydantic validation, loading the model once at startup, sync versus async endpoints, batching, health and readiness checks, versioning, error handling, timeouts, authentication and rate limiting, and observability (latency histograms, request IDs). It also covers testing (unit, contract and load tests) and when to use a dedicated serving framework instead (Triton, TorchServe, BentoML, vLLM). A framework-free request pipeline with validation, micro-batching and latency percentiles is implemented and measured.
difficulty: intermediate
minutes: 45
prerequisites: [model-serialization, async-python, type-hints]
visualizations: []
next: docker
tags: [fastapi, model serving, rest api, pydantic, uvicorn, batching, health checks, api versioning, rate limiting, latency, p95, bentoml, triton]
practice:
  - q: "Why should a model be loaded at application startup rather than inside the request handler?"
    solution: "Loading weights can take seconds and lots of memory. Doing it per request adds that latency to every call and can exhaust memory under concurrency. Load once in the lifespan/startup hook, keep it in app state, and report readiness only after loading succeeds, so the orchestrator doesn't route traffic to an instance that isn't ready."
  - q: "Your FastAPI endpoint is declared 'async def' and calls a CPU-heavy model.predict(). What goes wrong, and how do you fix it?"
    solution: "Inside an async def handler, the blocking CPU call runs on the event loop thread, so while one prediction runs, every other request (including health checks) stalls. Fixes: declare the endpoint with plain def (FastAPI runs it in a threadpool); offload with run_in_threadpool or a process pool; or run inference in a separate model server or worker. Scale with multiple worker processes."
interview:
  - q: "Design a production API for a fraud-scoring model with a 50 ms p99 latency budget."
    a: "Define a versioned contract (POST /v1/score) with Pydantic schemas: typed fields, ranges, required features, and a response containing the score, decision, model version and request ID. Load the model and feature transformers at startup; precompute heavy features in a feature store so the request path only does lookups and inference. Keep inference CPU-efficient (a compiled booster or ONNX Runtime) in sync handlers or a threadpool, with several workers per container sized to the cores. Set strict timeouts on downstream calls, with a fallback decision (rules) if the feature store is slow. Add /health (liveness) and /ready (model loaded, dependencies reachable) endpoints. Secure it with mTLS or OAuth and rate limits. Emit structured logs and metrics (latency histograms, error rates, score distribution) and traces. Test with unit tests, contract tests, golden-request tests and load tests (Locust or k6) at peak RPS to verify p99. Deploy behind a load balancer with autoscaling and canary releases comparing score distributions."
quiz:
  - kind: mcq
    prompt: "Pydantic models in FastAPI provide:"
    options: ["GPU acceleration", "Request/response validation and automatic OpenAPI docs", "Model training", "Database migrations"]
    answer: 1
    explanation: "Invalid input → 422 with details."
  - kind: mcq
    prompt: "A readiness probe should report ready when:"
    options: ["The process starts", "The model is loaded and dependencies are reachable", "After the first request", "Never"]
    answer: 1
    explanation: "Liveness = process alive; readiness = can serve."
  - kind: mcq
    prompt: "Dynamic (micro-)batching improves:"
    options: ["Single-request latency always", "Throughput on accelerators, at the cost of a small queueing delay", "Model accuracy", "Security"]
    answer: 1
    explanation: "Trade latency for throughput."
---

## [overview] What is a model API?

A network service that accepts inputs, runs the model, and returns predictions under a stable contract.

```text
client → load balancer → [API container: auth → validate → preprocess → model → postprocess → response]
                                   ↘ logs / metrics / traces       ↘ feature store / cache
```

| Concern | Practice |
|---|---|
| Contract | versioned routes (`/v1/predict`), Pydantic schemas, OpenAPI docs |
| Lifecycle | load model at startup; `/health` (liveness) and `/ready` (readiness) |
| Concurrency | sync handlers in threadpool for CPU work; multiple workers; async for I/O |
| Performance | batching, caching, ONNX/compiled models, warm-up requests |
| Reliability | timeouts, retries upstream, fallbacks, graceful shutdown |
| Security | authN/Z, rate limits, input size limits, no PII in logs |
| Observability | request IDs, latency histograms (p50/p95/p99), error rates, prediction distributions |

Dedicated servers: **Triton** (multi-framework, dynamic batching), **TorchServe**, **BentoML**, **Ray Serve**, **KServe**; for LLMs **vLLM**, **TGI**, SGLang.

## [why] Why this matters for AI engineers

- The API is where model quality meets latency, cost and reliability requirements.
- Most "model is slow/broken in prod" incidents are API engineering issues (blocking calls, no batching, schema drift).
- A clean contract lets teams iterate on models without breaking clients.

## [intuition] The intuition

The model is a chef; the API is the restaurant's front counter. The counter checks orders are valid (validation), keeps the chef ready before opening (startup loading), groups similar orders when busy (batching), tells customers when the kitchen is closed (health checks), and keeps a log of every order and how long it took (observability).

## [technical] How it works

```pysnippet
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib, time, uuid

class PredictRequest(BaseModel):
    age: int = Field(ge=18, le=120)
    income: float = Field(ge=0)
    tenure_months: int = Field(ge=0)

class PredictResponse(BaseModel):
    score: float
    decision: str
    model_version: str
    request_id: str

state = {}
@asynccontextmanager
async def lifespan(app):
    state["model"] = joblib.load("model.joblib")
    state["version"] = "1.3.0"
    yield

app = FastAPI(title="churn-api", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    return {"status": "ready", "model_version": state["version"]}

@app.post("/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest):                       # plain def -> runs in threadpool
    x = [[req.age, req.income, req.tenure_months]]
    score = float(state["model"].predict_proba(x)[0, 1])
    return PredictResponse(score=score, decision="retain-offer" if score > 0.6 else "none",
                           model_version=state["version"], request_id=str(uuid.uuid4()))
# run: uvicorn app:app --workers 4 ; test: fastapi.testclient.TestClient(app).post("/v1/predict", json={...})
```

## [simple] A simple program to start with

An API lets other programs ask your model a question.

```python
def predict_price(size):
    return 2 * size

def handle_request(request):
    if "size" not in request:
        return {"status": 400, "error": "size is missing"}
    return {"status": 200, "price": predict_price(request["size"])}

print(handle_request({"size": 100}))
print(handle_request({"colour": "blue"}))
```

```output
{'status': 200, 'price': 200}
{'status': 400, 'error': 'size is missing'}
```

**What it does:** A request comes in, we check it, call the model and send an answer. 200 means "ok" and 400 means "your request has a mistake". FastAPI does the same over the internet.

## [example] Worked example: batching arithmetic

A GPU model takes 20 ms for a batch of 1 and 30 ms for a batch of 16. Unbatched: 50 requests/s per GPU stream. Batched (16 per 30 ms) ≈ 533 requests/s, at the cost of waiting up to the batch window (e.g. 5 ms) — a 10× throughput gain for a small latency cost.

## [python_full] Full program (longer)

```python
import json, time, uuid
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
X, y = load_breast_cancer(return_X_y=True)
MODEL = {"pipe": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X, y), "version": "1.0.0"}

# A framework-free version of what FastAPI + Pydantic do: validate -> predict -> structured response/errors
SCHEMA = {"features": {"type": list, "len": 30}}
def validate(body):
    errors = []
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None, [{"loc": "body", "msg": "invalid JSON"}]
    feats = payload.get("features")
    if not isinstance(feats, list):
        errors.append({"loc": "features", "msg": "field required (list of 30 numbers)"})
    elif len(feats) != 30:
        errors.append({"loc": "features", "msg": f"expected 30 values, got {len(feats)}"})
    elif not all(isinstance(v, (int, float)) and np.isfinite(v) for v in feats):
        errors.append({"loc": "features", "msg": "values must be finite numbers"})
    return payload, errors
def handle(body):
    rid = str(uuid.uuid4())[:8]
    t0 = time.perf_counter()
    payload, errors = validate(body)
    if errors:
        return 422, {"detail": errors, "request_id": rid}
    score = float(MODEL["pipe"].predict_proba([payload["features"]])[0, 1])
    return 200, {"score": round(score, 4), "label": "benign" if score > 0.5 else "malignant", "model_version": MODEL["version"],
                 "request_id": rid, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
print(handle(json.dumps({"features": X[0].tolist()})))
print(handle(json.dumps({"features": X[0].tolist()[:5]})))
print(handle('{"features": [1, 2,'))

# Per-request vs micro-batched inference: latency percentiles and throughput
requests = [X[i % len(X)] for i in range(2000)]
t0 = time.perf_counter()
lat_single = []
for r in requests:
    s = time.perf_counter()
    MODEL["pipe"].predict_proba(r[None])
    lat_single.append((time.perf_counter() - s) * 1000)
single_total = time.perf_counter() - t0
t0 = time.perf_counter()
lat_batch = []
for i in range(0, len(requests), 32):
    batch = np.array(requests[i:i + 32])
    s = time.perf_counter()
    MODEL["pipe"].predict_proba(batch)
    lat_batch += [(time.perf_counter() - s) * 1000] * len(batch)
batch_total = time.perf_counter() - t0
p = lambda a, q: float(np.percentile(a, q))
print(f"\none-by-one : {len(requests) / single_total:8.0f} req/s, p50 {p(lat_single, 50):.3f} ms, p99 {p(lat_single, 99):.3f} ms")
print(f"batches(32): {len(requests) / batch_total:8.0f} req/s, p50 {p(lat_batch, 50):.3f} ms per batch (+ queue wait in a real server)")

# Simulated server: arrivals at 300 req/s, batch window 5 ms, per-call cost 2 ms + 0.05 ms/item
arrivals = np.cumsum(rng.exponential(1 / 300, 3000)) * 1000
def simulate(window_ms, max_batch):
    t_free, waits, i = 0.0, [], 0
    while i < len(arrivals):
        start = max(arrivals[i], t_free)
        j = i
        while j < len(arrivals) and arrivals[j] <= start + window_ms and j - i < max_batch:
            j += 1
        j = max(j, i + 1)
        launch = max(start, arrivals[j - 1]) if window_ms else start
        done = launch + 2 + 0.05 * (j - i)
        waits += list(done - arrivals[i:j])
        t_free = done
        i = j
    return p(waits, 50), p(waits, 99)
for w, mb in [(0, 1), (2, 16), (5, 32)]:
    p50, p99 = simulate(w, mb)
    print(f"window {w} ms, max batch {mb:2d}: latency p50 {p50:6.1f} ms, p99 {p99:6.1f} ms")
print("one-at-a-time queues up under load (long p99 tail); a short batch window cuts the tail; a longer window adds wait")
print(f"\nworked example throughput: unbatched {1000 / 20:.0f}/s vs batched {16 * 1000 / 30:.0f}/s")
```

## [mistakes] Common mistakes

- **Loading the model per request** or lazily on the first request without warm-up.
- **Blocking CPU work inside `async def`**, freezing the event loop.
- **No input limits** (huge payloads, images, texts) → memory blowups and DoS.
- **Unversioned contracts** that break clients when features change.
- **Logging raw PII** or full payloads.
- **Measuring averages only** — track p95/p99 and error rates.

## [summary] Key takeaways

- Build APIs with explicit schemas (Pydantic), startup model loading, and health/readiness endpoints.
- Mind concurrency: sync handlers/threadpools for CPU inference, workers per core, async for I/O.
- Batching trades a little latency for large throughput gains on accelerators.
- Add auth, limits, timeouts, versioning, and observability; load-test against p99 targets.
