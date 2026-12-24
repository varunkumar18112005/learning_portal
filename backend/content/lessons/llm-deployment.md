---
slug: llm-deployment
summary: Deploying LLM applications means turning a prompt that works in a notebook into a reliable, secure, observable and affordable service. The lesson covers architecture (an API gateway, an LLM gateway or router, streaming), reliability (timeouts, retries with backoff, fallbacks, circuit breakers), rate limiting and quotas, caching, cost tracking, guardrails, observability, versioning prompts and models with canary releases, and hosting options. Each reliability pattern is implemented and simulated.
difficulty: intermediate
minutes: 45
prerequisites: [inference-optimization, llm-evaluation]
visualizations: []
next: rag
tags: [llm deployment, llmops, gateway, streaming, retries, fallbacks, rate limiting, caching, observability, guardrails, canary, cost tracking]
practice:
  - q: "Your LLM provider returns HTTP 429 and 529 errors at peak times. What do you implement?"
    solution: "Retries with exponential backoff and jitter, honouring any retry-after header and capping the number of attempts. Client-side rate limiting (a token bucket on requests and tokens per minute) to stay under quota. Fallbacks to another model, region or provider for overflow, a queue for non-interactive work (batch APIs), and alerting on error rates. Also reduce load with caching and smaller models for easy requests."
  - q: "Why stream LLM responses to users?"
    solution: "Generation takes seconds. Streaming tokens as they are produced (Server-Sent Events or WebSockets) shows the first words after the time to first token instead of after full completion, which greatly improves perceived latency. It also lets users cancel early. You must still handle partial outputs, errors mid-stream and post-hoc validation for structured outputs."
interview:
  - q: "Design the production architecture for an LLM-powered feature used by 1M users."
    a: "Client → API backend (auth, per-user quotas) → an LLM gateway service that owns prompt templates (versioned), model routing (cheap model for easy requests, stronger for hard ones), provider SDK calls with timeouts, retries with backoff, fallbacks and circuit breakers, response caching (exact match on normalised prompts; prompt caching for stable prefixes), streaming to clients, input and output guardrails (PII redaction, injection and abuse filters, schema validation), and structured logging or tracing of prompts, outputs, tokens, cost, latency and model version (with privacy controls). Supporting pieces: RAG retrieval services and vector DB; async queues and batch APIs for offline jobs; feature flags and canary releases for prompt or model changes gated by offline evals; dashboards and alerts on error rate, p95 latency, cost per request and quality signals (thumbs, escalations); budgets and kill switches; secrets in a vault; regional data residency. Load-test before launch and keep runbooks for provider outages."
quiz:
  - kind: mcq
    prompt: "Exponential backoff with jitter prevents:"
    options: ["Hallucinations", "Synchronized retry storms that overload the service", "Token waste", "Prompt injection"]
    answer: 1
    explanation: "Spread retries over time."
  - kind: mcq
    prompt: "A circuit breaker:"
    options: ["Encrypts prompts", "Stops sending requests to a failing dependency for a cool-down period", "Caches outputs", "Counts tokens"]
    answer: 1
    explanation: "Fail fast, then probe."
  - kind: mcq
    prompt: "Before rolling out a new prompt version to all users you should:"
    options: ["Deploy immediately", "Pass offline evals, then canary to a small % and compare metrics", "Delete the old version", "Raise temperature"]
    answer: 1
    explanation: "Gradual, measured rollout."
---

## [overview] What does deploying an LLM app involve?

```text
client ──▶ API backend (auth, quotas) ──▶ LLM gateway ──▶ model providers / self-hosted models
                                           │  prompts (versioned), routing, retries, fallbacks,
                                           │  caching, guardrails, streaming, logging/tracing, cost
                                           └─▶ retrieval services, tools, queues (batch jobs)
```

| Concern | Practices |
|---|---|
| Latency | streaming, smaller models, prompt caching, parallel calls |
| Reliability | timeouts, retries + backoff + jitter, fallbacks, circuit breakers, idempotency |
| Capacity | rate limiting, queues, batch APIs, autoscaling (self-hosted) |
| Cost | routing, caching, token budgets, per-feature/user tracking, alerts |
| Safety/security | input/output guardrails, PII handling, secrets management, least-privilege tools |
| Quality | offline evals in CI, canary/A-B releases, online feedback |
| Observability | traces of prompts/outputs/tool calls, tokens, latency, errors, model+prompt versions |

Hosting options: provider APIs (incl. cloud marketplaces such as Bedrock, Vertex AI, Azure), managed endpoints for open models, or self-hosting (vLLM/TGI on Kubernetes).

## [why] Why this matters for AI engineers

- Most LLM projects fail between demo and production: **flaky providers, runaway costs, latency, unsafe outputs, silent quality regressions**.
- LLM calls are slow, expensive, rate-limited and non-deterministic — standard web patterns need adapting.
- Reliable deployment practices let you ship changes to prompts and models **safely and quickly**.

## [intuition] The intuition

Treat the LLM like an external, brilliant but occasionally unavailable contractor charged by the word. You call ahead with a clear brief (versioned prompt), don't wait forever (timeouts), call again politely later if busy (backoff), have a backup contractor (fallback), avoid asking the same question twice (cache), keep receipts (cost tracking) and check the work before passing it on (guardrails and evals).

## [technical] How it works

### Reliability patterns

- **Timeouts** per call (and overall deadline per request).
- **Retries** only for retryable errors (429, 5xx, timeouts) with exponential backoff + jitter; respect `retry-after`.
- **Fallbacks**: secondary model/provider/region; degraded mode (cached or simpler answer).
- **Circuit breaker**: after N failures, stop calling for a cool-down, then probe.
- **Idempotency** for side-effecting tool actions.

### Rate limiting

Token bucket per user/tenant on requests and tokens; queue or reject with clear messages; separate interactive from batch traffic.

### Caching

Exact-match response cache (normalised prompt + model + params), semantic cache (embedding similarity — risky for factual variance), provider prompt caching for long stable prefixes.

### Releases

Prompts and model versions in source control; offline eval gate in CI; canary (1–5% traffic) with online metrics; instant rollback via feature flags.

```pysnippet
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import anthropic
app, client = FastAPI(), anthropic.AsyncAnthropic(max_retries=3, timeout=30.0)
@app.post("/chat")
async def chat(req: dict):
    async def events():
        async with client.messages.stream(model="claude-sonnet-5-5", max_tokens=1024,
                                          messages=[{"role": "user", "content": req["message"]}]) as stream:
            async for text in stream.text_stream:
                yield f"data: {text}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")
```

## [simple] A simple program to start with

A request can fail, so try again and wait a little longer each time.

```python
answers = ["busy", "busy", "Hello!"]        # what the server says

wait = 1
for answer in answers:
    if answer == "busy":
        print("Busy. Wait", wait, "second(s) and try again")
        wait = wait * 2
    else:
        print("Answer:", answer)
        break
```

```output
Busy. Wait 1 second(s) and try again
Busy. Wait 2 second(s) and try again
Answer: Hello!
```

**What it does:** The waiting time doubles: 1 second, then 2. This gives a busy server time to recover. It is called **exponential backoff**.

## [example] Worked example: backoff schedule

Base delay 0.5 s, factor 2, cap 8 s, full jitter: attempt 1 waits U(0, 0.5), attempt 2 U(0, 1), attempt 3 U(0, 2), attempt 4 U(0, 4), attempt 5 U(0, 8). Expected total wait over 5 retries ≈ (0.5 + 1 + 2 + 4 + 8)/2 = 7.75 s — set the request deadline accordingly, and fall back before the user gives up.

## [python_full] Full program (longer)

```python
import numpy as np, hashlib, time

rng = np.random.default_rng(0)

# Simulated providers (failure rates and latencies are made up for the simulation)
class Provider:
    def __init__(self, name, fail_rate, latency, cost_per_1k):
        self.name, self.fail_rate, self.latency, self.cost_per_1k = name, fail_rate, latency, cost_per_1k
    def call(self, prompt):
        if rng.random() < self.fail_rate:
            raise RuntimeError("429 overloaded")
        return f"[{self.name}] answer to: {prompt[:30]}", self.latency * rng.uniform(0.7, 1.5), len(prompt) / 4 + 200

class CircuitBreaker:
    def __init__(self, threshold=5, cooldown=20):
        self.failures, self.threshold, self.cooldown, self.open_until = 0, threshold, cooldown, -1
    def allow(self, t):
        return t >= self.open_until
    def record(self, ok, t):
        self.failures = 0 if ok else self.failures + 1
        if self.failures >= self.threshold:
            self.open_until, self.failures = t + self.cooldown, 0

class TokenBucket:
    def __init__(self, rate_per_s, capacity):
        self.rate, self.capacity, self.tokens, self.last = rate_per_s, capacity, capacity, 0.0
    def take(self, t, n=1):
        self.tokens = min(self.capacity, self.tokens + (t - self.last) * self.rate)
        self.last = t
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False

class Gateway:
    def __init__(self, providers):
        self.providers, self.breakers = providers, {p.name: CircuitBreaker() for p in providers}
        self.cache, self.stats = {}, {"calls": 0, "cache_hits": 0, "fallbacks": 0, "failures": 0, "cost": 0.0, "latency": []}
    def ask(self, prompt, t, max_retries=3):
        key = hashlib.sha256(" ".join(prompt.lower().split()).encode()).hexdigest()
        if key in self.cache:
            self.stats["cache_hits"] += 1
            self.stats["latency"].append(0.01)
            return self.cache[key]
        waited = 0.0
        for i, p in enumerate(self.providers):
            if not self.breakers[p.name].allow(t):
                continue
            for attempt in range(max_retries):
                self.stats["calls"] += 1
                try:
                    text, lat, tokens = p.call(prompt)
                    self.breakers[p.name].record(True, t)
                    self.stats["cost"] += tokens / 1000 * p.cost_per_1k
                    self.stats["latency"].append(waited + lat)
                    if i > 0:
                        self.stats["fallbacks"] += 1
                    self.cache[key] = text
                    return text
                except RuntimeError:
                    self.breakers[p.name].record(False, t)
                    waited += rng.uniform(0, min(8, 0.5 * 2 ** attempt))            # exponential backoff, full jitter
        self.stats["failures"] += 1
        return "Sorry, the assistant is busy - please try again."

questions = [f"How do I reset my password? variant {i % 300}" for i in range(600)]       # repeated questions -> cache hits
for name, providers in [("single provider, no fallback", [Provider("primary", 0.4, 1.2, 0.003)]),
                        ("primary + fallback", [Provider("primary", 0.4, 1.2, 0.003), Provider("backup", 0.05, 2.0, 0.006)])]:
    gw, bucket, served, limited = Gateway(providers), TokenBucket(rate_per_s=5, capacity=10), 0, 0
    for t, q in enumerate(questions):
        if not bucket.take(t * 0.15):
            limited += 1
            continue
        served += 1
        gw.ask(q, t)
    s = gw.stats
    print(f"{name}:\n  served {served}, rate-limited {limited}, cache hits {s['cache_hits']}, provider calls {s['calls']}, "
          f"fallbacks {s['fallbacks']}, user-visible failures {s['failures']}, cost ${s['cost']:.3f}, p95 latency {np.percentile(s['latency'], 95):.1f}s")

print("the fallback removes user-visible failures at the price of higher cost and tail latency (slower backup model)")

# Expected backoff
print(f"\nexpected total backoff over 5 retries (base 0.5s, cap 8s, full jitter): {sum(min(8, 0.5 * 2 ** a) for a in range(5)) / 2:.2f}s")
```

## [mistakes] Common mistakes

- **No timeouts** — requests hang for minutes.
- **Retrying non-retryable errors** (400 invalid request) or retrying without backoff → retry storms.
- **No cost visibility** until the invoice arrives; no per-user limits → abuse.
- **Logging full prompts with PII** without retention controls.
- **Shipping prompt changes without evals** or a rollback path.
- **Semantic caching for personalised or time-sensitive answers.**
- **Single provider dependency** for a critical feature.

## [summary] Key takeaways

- Put an LLM gateway between your app and models: prompts, routing, retries, fallbacks, caching, guardrails, logging.
- Stream responses; set timeouts; retry with exponential backoff and jitter; use circuit breakers.
- Rate-limit per user/tenant, track tokens and cost per feature, and alert on anomalies.
- Version prompts and models, gate releases with evals, canary, and keep instant rollback.
