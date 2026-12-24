---
slug: logging-observability
summary: Observability is the ability to understand a system's behaviour from its outputs, built on three pillars (logs, metrics, traces) plus ML- and LLM-specific telemetry. Learn structured logging with correlation IDs, log levels and sampling, metrics types (counters, gauges, histograms) and percentile latency, SLIs, SLOs and error budgets, distributed tracing with OpenTelemetry spans, LLM and agent tracing (prompts, tool calls, tokens, cost), privacy-safe logging (PII redaction), and dashboards and alerting. A structured logger, latency histogram, trace spans for a RAG request and an SLO error-budget calculator are implemented.
difficulty: intermediate
minutes: 40
prerequisites: [model-apis, model-monitoring]
visualizations: []
next: cloud-deployment
tags: [observability, logging, structured logging, metrics, tracing, opentelemetry, prometheus, grafana, slo, error budget, llm tracing, pii redaction, langfuse]
practice:
  - q: "Why are histograms preferred over averages for latency metrics?"
    solution: "Latency distributions are skewed, with a long tail. An average hides the slow requests users actually notice: 1% of requests taking 5 s barely moves the mean but ruins the experience for those users. Histograms let you compute p50/p95/p99, and they can be aggregated across instances (you can't average percentiles across pods meaningfully, but you can sum histogram buckets and then compute percentiles)."
  - q: "Your SLO is 99.5% of requests succeeding within 800 ms over 30 days. How many 'bad' requests does the error budget allow at 10M requests/month?"
    solution: "Error budget = 0.5% × 10,000,000 = 50,000 requests that may fail or be slow. Burn-rate alerts fire when you're consuming that budget too fast, e.g. at 14× the sustainable rate over 1 hour."
interview:
  - q: "What would you trace and log in an LLM-powered RAG application?"
    a: "Use a trace per user request with a correlation ID across services, and spans for each step: input guardrails, query rewriting, embedding call, vector search (top-k IDs, scores, filters, latency), reranking, prompt assembly (template version, token counts), LLM call (model, parameters, input/output tokens, latency including time to first token, cost, finish reason), tool calls (name, arguments, results summary, errors), output guardrails and the response. Record the model and prompt versions and the retrieval index version. Attach user feedback and eval scores (faithfulness, relevance) asynchronously. Redact or hash PII and secrets before storage, sample full payloads, and apply retention limits. Metrics: request rate, error rate, latency percentiles, tokens and cost per request and tenant, cache hit rate, retrieval empty-result rate, refusal and guardrail trigger rates. Use OpenTelemetry semantic conventions for GenAI or tools like Langfuse, LangSmith or MLflow tracing, and dashboards with SLO-based alerting."
quiz:
  - kind: mcq
    prompt: "The three classic pillars of observability are:"
    options: ["CPU, RAM, disk", "Logs, metrics, traces", "Train, validate, test", "Dev, staging, prod"]
    answer: 1
    explanation: "Plus profiles/events in modern stacks."
  - kind: mcq
    prompt: "A correlation (request) ID lets you:"
    options: ["Encrypt logs", "Join logs/traces for one request across services", "Reduce latency", "Train models"]
    answer: 1
    explanation: "Essential for debugging."
  - kind: mcq
    prompt: "Structured logs are:"
    options: ["Free-text sentences", "Machine-parseable key-value records (e.g. JSON)", "Binary files", "Only errors"]
    answer: 1
    explanation: "Queryable and aggregatable."
---

## [overview] What is observability?

| Signal | What | Tools |
|---|---|---|
| **Logs** | discrete events with context (JSON) | stdout → Fluent Bit/Vector → Loki/Elastic/CloudWatch |
| **Metrics** | numeric time series (counters, gauges, histograms) | Prometheus, Grafana, Datadog, Cloud Monitoring |
| **Traces** | request path as spans with timing and attributes | **OpenTelemetry**, Jaeger, Tempo, X-Ray |
| ML telemetry | features, predictions, model version, drift | Evidently, Arize, WhyLabs |
| LLM telemetry | prompts, completions, tokens, cost, tool calls, evals | Langfuse, LangSmith, MLflow tracing, OpenLLMetry |

**SLI** (indicator, e.g. % requests < 800 ms) → **SLO** (target, 99.5% over 30 days) → **error budget** (0.5%) → burn-rate alerts.

## [why] Why this matters for AI engineers

- AI systems are pipelines (retrieval, models, tools) — you need traces to see where time, cost and errors come from.
- LLM costs scale with tokens; without telemetry, bills surprise you.
- Debugging non-deterministic behaviour requires recorded inputs, versions and outputs.

## [intuition] The intuition

Logs are the diary ("what happened"), metrics are the vital signs ("how much, how fast"), traces are the GPS track of a single journey ("where did this request spend its time"). Together they let you answer new questions about a system without shipping new code.

## [technical] How it works

- **Structured logs**: JSON with timestamp, level, service, request_id, model_version, event, duration_ms; avoid logging secrets/PII (redact/hash); sample verbose logs.
- **Metrics**: counters (`requests_total{status}`), gauges (`queue_depth`), histograms (`latency_seconds_bucket`); keep label cardinality bounded (no user IDs as labels).
- **Tracing**: W3C trace context propagated via headers; spans with attributes and events; sampling (head/tail).
- **Alerting**: SLO burn rates (multi-window), symptom-based, routed with runbooks.

```pysnippet
from opentelemetry import trace
tracer = trace.get_tracer("rag-service")
with tracer.start_as_current_span("rag.request") as span:
    span.set_attribute("request.id", rid)
    with tracer.start_as_current_span("retrieval.search") as s:
        docs = index.search(q, k=8)
        s.set_attribute("retrieval.k", 8)
        s.set_attribute("retrieval.top_score", docs[0].score)
    with tracer.start_as_current_span("llm.generate") as s:
        resp = llm(prompt)
        s.set_attribute("gen_ai.usage.input_tokens", resp.usage.input_tokens)
# prometheus_client: Histogram("predict_latency_seconds", buckets=(.01,.025,.05,.1,.25,.5,1,2.5))
```

## [simple] A simple program to start with

Logs are a diary of your program. They tell you what happened and when.

```python
log = []

def write_log(level, message):
    log.append((level, message))

write_log("INFO", "program started")
write_log("INFO", "request took 0.2 s")
write_log("ERROR", "file not found")

for level, message in log:
    if level == "ERROR":
        print("Problem:", message)
print("Lines in the log:", len(log))
```

```output
Problem: file not found
Lines in the log: 3
```

**What it does:** We save every event and later look only for the errors. Python has a ready-made `logging` module that also adds the time.

## [example] Worked example: burn rate

SLO 99.9% → budget 0.1%. If the last hour's error rate is 1.44%, burn rate = 1.44/0.1 = 14.4× → at this pace the 30-day budget is gone in ~2 days (30/14.4 ≈ 2.1) → page.

## [python_full] Full program (longer)

```python
import json, re, time, uuid, random
import numpy as np

random.seed(1)
rng = np.random.default_rng(1)

# 1) Structured logging with correlation IDs and PII redaction
PII = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"), (re.compile(r"\b\d{3}[- ]?\d{3}[- ]?\d{4}\b"), "<phone>")]
def redact(text):
    for pat, repl in PII:
        text = pat.sub(repl, text)
    return text
def log(level, event, **fields):
    rec = {"ts": round(time.time(), 3), "level": level, "service": "rag-api", "event": event,
           **{k: redact(v) if isinstance(v, str) else v for k, v in fields.items()}}
    print(json.dumps(rec))
    return rec
rid = uuid.uuid4().hex[:12]
log("INFO", "request.received", request_id=rid, query="refund for order 1234, contact me at jane.doe@example.com or 555-123-4567")
log("INFO", "request.completed", request_id=rid, model_version="rag-2.1", status=200, duration_ms=842, input_tokens=1830, output_tokens=212)

# 2) Trace spans for one RAG request (a tiny tracer)
class Tracer:
    def __init__(self):
        self.spans, self.stack = [], []
    def span(self, name, **attrs):
        tracer = self
        class _S:
            def __enter__(s):
                s.t0 = time.perf_counter()
                s.rec = {"name": name, "parent": tracer.stack[-1] if tracer.stack else None, **attrs}
                tracer.stack.append(name)
                return s.rec
            def __exit__(s, *exc):
                s.rec["ms"] = round((time.perf_counter() - s.t0) * 1000, 1)
                tracer.stack.pop()
                tracer.spans.append(s.rec)
        return _S()
def work(ms):
    time.sleep(ms / 1000)          # stands in for real I/O
tr = Tracer()
with tr.span("rag.request", request_id=rid):
    with tr.span("embed.query", model="embed-v3"):
        work(12)
    with tr.span("vector.search", k=8) as s:
        work(25)
        s["top_score"] = 0.83
    with tr.span("rerank", candidates=8):
        work(40)
    with tr.span("llm.generate", model="llm-large", input_tokens=1830, output_tokens=212) as s:
        work(160)
        s["cost_usd"] = round(1830 * 3e-6 + 212 * 15e-6, 5)
print()
for s in sorted(tr.spans, key=lambda s: s["parent"] is not None):
    indent = "  " if s["parent"] else ""
    print(f"{indent}{s['name']:16s} {s['ms']:7.1f} ms  {', '.join(f'{k}={v}' for k, v in s.items() if k not in ('name', 'parent', 'ms'))}")

# 3) Histogram metrics: why averages lie, and aggregating across pods
buckets = np.array([0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, np.inf])
def observe(lat):
    return np.histogram(lat, np.r_[0, buckets])[0]
pod_a = rng.lognormal(np.log(0.12), 0.4, 5000)
pod_b = np.r_[rng.lognormal(np.log(0.12), 0.4, 4900), rng.uniform(2, 5, 100)]   # pod B has a slow tail
def pct_from_hist(counts, q):
    cum = np.cumsum(counts) / counts.sum()
    return buckets[np.searchsorted(cum, q)]
total = observe(pod_a) + observe(pod_b)
all_lat = np.r_[pod_a, pod_b]
print(f"\nmean latency {all_lat.mean() * 1000:.0f} ms | true p50 {np.percentile(all_lat, 50) * 1000:.0f} ms, p99 {np.percentile(all_lat, 99) * 1000:.0f} ms")
print(f"p99 from summed histogram buckets: <= {pct_from_hist(total, 0.99)} s  | naive average of per-pod p99s: "
      f"{(np.percentile(pod_a, 99) + np.percentile(pod_b, 99)) / 2 * 1000:.0f} ms (meaningless)")

# 4) SLO error budget and burn rate
slo, monthly_requests = 0.995, 10_000_000
print(f"\nerror budget: {(1 - slo) * monthly_requests:,.0f} bad requests / 30 days")
hour_error_rate = 0.0144
burn = hour_error_rate / (1 - 0.999)
print(f"SLO 99.9%, last-hour error rate 1.44% -> burn rate {burn:.1f}x, budget exhausted in {30 / burn:.1f} days -> PAGE")
```

## [mistakes] Common mistakes

- **Unstructured print statements** that can't be queried.
- **Logging PII, secrets or full prompts** without redaction and retention policy.
- **High-cardinality metric labels** (user IDs) that explode metrics storage.
- **Averages instead of percentiles**; averaging percentiles across instances.
- **No correlation IDs** → can't follow a request across services.
- **Alerting on causes instead of user-facing symptoms** (SLO burn).

## [summary] Key takeaways

- Logs, metrics and traces answer what happened, how much/fast, and where time went.
- Use structured JSON logs with request IDs and redaction; histograms for latency; OpenTelemetry for traces.
- Define SLIs/SLOs and alert on error-budget burn rates.
- For LLM apps, trace every step with tokens, cost, versions and eval signals.
