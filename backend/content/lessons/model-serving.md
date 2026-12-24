---
slug: model-serving
summary: Model serving is the runtime layer that loads trained models and answers prediction requests reliably. Learn the serving patterns (online, batch, streaming, edge), serving frameworks (FastAPI/BentoML for custom logic, Triton, TorchServe, TF Serving, KServe/Seldon on Kubernetes, vLLM/TGI/SGLang for LLMs, ONNX Runtime and TensorRT for optimised execution), what a production server needs (model loading and warm-up, health and readiness probes, versioned endpoints, request validation, pre- and post-processing, multi-model hosting, timeouts, graceful shutdown), and safe rollout patterns (shadow, canary, blue/green, A/B). Also covered are feature consistency between training and serving and the operational metrics to track. A model server with versioned hot-swapping, readiness, shadow traffic comparison and a multi-model LRU cache is implemented.
difficulty: advanced
minutes: 45
prerequisites: [model-apis, scalable-inference]
visualizations: []
next: gpu-optimization
tags: [model serving, triton, torchserve, kserve, bentoml, vllm, tgi, onnx runtime, tensorrt, shadow deployment, canary, blue green, multi-model serving, readiness probe, warm-up, training serving skew]
practice:
  - q: "What is the difference between liveness and readiness probes for a model server?"
    solution: "Liveness asks whether the process is alive or wedged; a failure restarts the container. Readiness asks whether the server can take traffic now: the model is loaded and warmed up, and dependencies are reachable. A failure removes the pod from the load balancer without restarting it. Model servers must report not-ready until the model has loaded (which can take minutes for large models), or users get errors and timeouts during startup and deploys."
  - q: "What is training–serving skew and how do you prevent it?"
    solution: "A mismatch between how features or inputs are computed in training and in serving (different code paths, unit conventions, missing-value handling, tokenizer versions, time windows), which silently degrades accuracy. Prevent it by sharing one feature-transformation library or a feature store for both, packaging pre-processing with the model (pipelines, signatures), logging served features and comparing their distributions with training, golden-input tests in CI, and point-in-time correct feature joins."
interview:
  - q: "How would you roll out a new ranking model to production safely?"
    a: "Pre-deploy: offline evaluation on recent data and slices, a latency and memory benchmark on production hardware, golden-input tests (the same outputs as the training pipeline), and registration in the model registry with lineage. Deploy as a new versioned endpoint behind the router. Shadow phase: mirror production traffic to the new model asynchronously (users see only the old model's results), comparing latency, error rates, prediction distributions and agreement, and fixing skew issues. Canary: route 1–5% of users with automated guardrails (errors, p99, business metrics such as CTR and conversions), with automatic rollback on breach. Then an A/B test at sufficient power for the primary metric, and gradual ramp-up. Keep the old version warm for instant rollback (blue/green). Monitor drift and feedback after full rollout, and document the decision."
quiz:
  - kind: mcq
    prompt: "In a shadow deployment:"
    options: ["Users see the new model's outputs", "The new model receives a copy of live traffic but its outputs are not returned to users", "The old model is deleted", "Only batch predictions run"]
    answer: 1
    explanation: "Safe comparison on real traffic."
  - kind: mcq
    prompt: "NVIDIA Triton Inference Server is notable for:"
    options: ["Only serving scikit-learn", "Multi-framework serving with dynamic batching, concurrent model execution and ensembles", "Training models", "Data labelling"]
    answer: 1
    explanation: "TensorRT, ONNX, PyTorch, TF, Python backends."
  - kind: mcq
    prompt: "A model server should report ready:"
    options: ["As soon as the process starts", "After the model is loaded and warmed up", "Never", "Only after the first request"]
    answer: 1
    explanation: "Avoid routing traffic to cold servers."
---

## [overview] Serving patterns and tools

| Pattern | When | Tools |
|---|---|---|
| **Online (request/response)** | interactive predictions, ms–s latency | FastAPI/BentoML, Triton, TorchServe, TF Serving, KServe, vLLM/TGI |
| **Batch** | scores for many items on a schedule | Spark, Ray Data, cloud batch transform |
| **Streaming** | events from Kafka/Kinesis, near-real-time | Flink, Kafka consumers, Spark Structured Streaming |
| **Edge / on-device** | offline, privacy, latency | ONNX Runtime, TFLite/LiteRT, Core ML, ExecuTorch |

| Framework | Strength |
|---|---|
| FastAPI / BentoML | custom Python logic, simple deployments |
| **Triton** | multi-framework, dynamic batching, ensembles, GPU efficiency |
| TorchServe / TF Serving | framework-native serving |
| **KServe / Seldon** | Kubernetes-native, autoscaling, canaries, transformers |
| **vLLM / TGI / SGLang** | LLM serving: continuous batching, paged KV cache, OpenAI-compatible API |
| ONNX Runtime / TensorRT | optimised execution engines |

## [why] Why this matters for AI engineers

- A model creates value only when served reliably to users and systems.
- Most production incidents are serving issues: skew, cold starts, version mix-ups, timeouts.
- Safe rollout patterns let you ship improvements frequently without outages.

## [intuition] The intuition

A trained model is a recipe; serving is running the restaurant kitchen. You prep before opening (load and warm up), only seat guests when the kitchen is ready (readiness), keep the menu versioned, try new dishes on a few tables first (canary), or let a new chef cook in parallel without serving the food (shadow) to compare quality.

## [technical] How it works

- **Startup**: download artifact (verify hash), load, warm up (compile kernels, populate caches), then mark ready.
- **Request path**: validate → pre-process → (batch) → infer → post-process → log features/predictions (sampled) → respond.
- **Versioning**: `/v1/models/{name}/versions/{v}`; aliases (`prod`, `canary`); atomic swap.
- **Multi-model serving**: many models per server with LRU loading (per-tenant models), memory limits.
- **Rollouts**: shadow (mirror), canary (small %), blue/green (two full stacks, switch), A/B (experiment), progressive delivery with automated analysis.
- **Operations**: timeouts and deadlines, concurrency limits, graceful shutdown (drain in-flight), structured logs with model version, metrics (latency, errors, batch size, GPU memory), traces.

```pysnippet
# Triton model repository: models/ranker/config.pbtxt
# name: "ranker"  backend: "onnxruntime"  max_batch_size: 64
# dynamic_batching { preferred_batch_size: [16, 32] max_queue_delay_microseconds: 2000 }
# instance_group [{ count: 2 kind: KIND_GPU }]

# KServe InferenceService with canary
# spec: predictor: {canaryTrafficPercent: 10, model: {modelFormat: {name: sklearn}, storageUri: "s3://models/churn/v7"}}
```

## [simple] A simple program to start with

Try a new model with a few users first. This is called a canary release.

```python
import random
random.seed(1)

def old_model():
    return "old"

def new_model():
    return "new"

answers = []
for user in range(1000):
    model = new_model if random.random() < 0.05 else old_model
    answers.append(model())

print("Old model:", answers.count("old"), "users")
print("New model:", answers.count("new"), "users")
```

```output
Old model: 946 users
New model: 54 users
```

**What it does:** Only about 5% of the users get the new model. If it has a problem, few people notice, and you can stop it. If it works well, you raise the number.

## [example] Worked example: shadow comparison

Shadow run over 50,000 requests: new model p99 82 ms vs 75 ms (OK, budget 100 ms), error rate equal, top-1 agreement 93%. The 7% disagreements are sampled for human review before the canary.

## [python_full] Full program (longer)

```python
import time, hashlib, threading
from collections import OrderedDict
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier

X, y = make_classification(6000, 12, n_informative=6, random_state=0)
v1 = LogisticRegression(max_iter=1000).fit(X[:4000], y[:4000])
v2 = GradientBoostingClassifier(random_state=0).fit(X[:4000], y[:4000])

class ModelServer:
    def __init__(self):
        self.versions, self.aliases, self.ready, self.lock = {}, {}, False, threading.Lock()
        self.shadow_log = []
    def load(self, name, version, model, warmup_rows):
        t0 = time.perf_counter()
        model.predict_proba(warmup_rows)                    # warm-up before exposing
        with self.lock:
            self.versions[(name, version)] = model
        return time.perf_counter() - t0
    def set_alias(self, name, alias, version):
        with self.lock:
            self.aliases[(name, alias)] = version                           # atomic swap
    def readiness(self):
        return {"ready": self.ready and bool(self.aliases)}
    def predict(self, name, rows, alias="prod", shadow_alias=None):
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or rows.shape[1] != 12:
            return {"status": 422, "error": f"expected (n, 12) features, got {rows.shape}"}
        with self.lock:
            v = self.aliases[(name, alias)]
            model = self.versions[(name, v)]
        t0 = time.perf_counter()
        p = model.predict_proba(rows)[:, 1]
        lat = time.perf_counter() - t0
        if shadow_alias:                                                                 # mirror; result not returned
            with self.lock:
                sv = self.aliases[(name, shadow_alias)]
                sm = self.versions[(name, sv)]
            t1 = time.perf_counter()
            sp = sm.predict_proba(rows)[:, 1]
            self.shadow_log.append((p, sp, lat, time.perf_counter() - t1))
        return {"status": 200, "model_version": v, "scores": np.round(p, 3).tolist()}

srv = ModelServer()
print("readiness before load:", srv.readiness())
print(f"loaded v1 (warm-up {srv.load('churn', 1, v1, X[:64]) * 1000:.1f} ms), v2 (warm-up {srv.load('churn', 2, v2, X[:64]) * 1000:.1f} ms)")
srv.set_alias("churn", "prod", 1)
srv.set_alias("churn", "shadow", 2)
srv.ready = True
print("readiness after load:", srv.readiness())
print("bad request:", srv.predict("churn", [[1, 2, 3]]))
print("good request:", srv.predict("churn", X[4000:4002]))

# Shadow traffic: compare v2 against prod v1 on live requests
for i in range(4000, 6000, 20):
    srv.predict("churn", X[i:i + 20], shadow_alias="shadow")
P = np.concatenate([a for a, *_ in srv.shadow_log])
S = np.concatenate([b for _, b, *_ in srv.shadow_log])
lat_p = np.array([c for *_, c, _ in srv.shadow_log]) * 1000
lat_s = np.array([d for *_, d in srv.shadow_log]) * 1000
yt = y[4000:6000]
print(f"\nshadow report on {len(P)} requests: decision agreement {np.mean((P > 0.5) == (S > 0.5)):.1%}; "
      f"accuracy (labels arrive later) prod {np.mean((P > 0.5) == yt):.3f} vs shadow {np.mean((S > 0.5) == yt):.3f}")
print(f"batch latency p99: prod {np.percentile(lat_p, 99):.2f} ms, shadow {np.percentile(lat_s, 99):.2f} ms")

# Promote with an atomic alias swap; rollback is the same operation
srv.set_alias("churn", "prod", 2)
print("after promotion:", srv.predict("churn", X[:1])["model_version"])
srv.set_alias("churn", "prod", 1)
print("after rollback :", srv.predict("churn", X[:1])["model_version"])

# Multi-model serving: LRU cache of per-tenant models with a memory budget
class LRUModelCache:
    def __init__(self, capacity):
        self.cap, self.cache, self.loads = capacity, OrderedDict(), 0
    def get(self, tenant):
        if tenant in self.cache:
            self.cache.move_to_end(tenant)
            return self.cache[tenant]
        self.loads += 1
        model = f"model-{tenant}"                                      # (pretend: load from storage)
        self.cache[tenant] = model
        if len(self.cache) > self.cap:
            self.cache.popitem(last=False)
        return model
rng = np.random.default_rng(0)
tenants = rng.zipf(1.5, 20000) % 200                  # skewed tenant popularity
for cap in (10, 25, 50):
    c = LRUModelCache(cap)
    [c.get(t) for t in tenants]
    print(f"LRU capacity {cap:2d} models: hit rate {1 - c.loads / len(tenants):.1%} over 200 tenants")

digest = hashlib.sha256(str(v1.coef_.tolist()).encode()).hexdigest()[:12]
print(f"\nlog every response with model version + artifact hash (e.g. churn v1 sha256:{digest}...)")
```

## [mistakes] Common mistakes

- **Ready before warm** — first users hit cold, slow, or failing servers.
- **Pre-processing re-implemented** differently in serving (skew).
- **No version in responses/logs**, making incidents impossible to debug.
- **Big-bang deploys** without shadow/canary and instant rollback.
- **No timeouts or concurrency limits**; graceful shutdown missing (dropped in-flight requests).
- **Using a generic web server for heavy GPU models** without batching.

## [summary] Key takeaways

- Choose serving pattern (online, batch, streaming, edge) and framework by latency, scale and model type.
- Production servers need warm-up, readiness, validation, versioning, timeouts, logging and metrics.
- Roll out with shadow → canary → A/B, keeping the previous version warm for rollback.
- Prevent training–serving skew by sharing transformations and monitoring served features.
