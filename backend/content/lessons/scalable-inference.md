---
slug: scalable-inference
summary: Scalable inference means serving model predictions to growing traffic within latency and cost targets. Learn the core quantities (throughput, latency percentiles, utilisation, and Little's law), queueing behaviour near saturation, batching (static, dynamic and continuous batching for LLMs), horizontal and vertical scaling with autoscaling on the right signals, load balancing (round-robin, least-outstanding, power of two choices), caching (exact, semantic, KV and prefix caches), model routing and cascades, admission control, backpressure and load shedding, and capacity planning with headroom. A discrete-event simulator for an inference service measures how latency explodes near saturation, how batching and smarter load balancing change it, and how much capacity a target p99 needs.
difficulty: advanced
minutes: 50
prerequisites: [ai-system-design, gpu-fundamentals]
visualizations: []
next: model-serving
tags: [scalable inference, throughput, latency, p99, littles law, queueing, dynamic batching, continuous batching, load balancing, power of two choices, autoscaling, caching, model cascade, load shedding, capacity planning]
practice:
  - q: "A service handles 400 requests/s with an average latency of 250 ms. How many requests are in flight on average?"
    solution: "Little's law: L = λ·W = 400 × 0.25 = 100 concurrent requests. That's the concurrency your servers, connection pools and GPU batch slots must support (plus headroom for bursts)."
  - q: "Why does p99 latency explode as utilisation approaches 100%, and what utilisation should you target?"
    solution: "Queueing theory: waiting time grows roughly as ρ/(1 − ρ). At 50% utilisation waits are modest, at 90% they are about 9× the service time, and near 100% they diverge. Random arrivals cluster, so queues build even when average capacity suffices. Most latency-sensitive services target 50–70% utilisation at peak, using autoscaling with headroom, so p99 stays within SLO and bursts or instance failures can be absorbed."
interview:
  - q: "Your LLM endpoint's p99 latency spikes every afternoon although average GPU utilisation is only 60%. How do you investigate and fix it?"
    a: "Look at per-instance metrics, not averages: queue depth, batch sizes, tokens in flight, KV-cache usage and preemptions, and how requests are distributed. Likely causes: (1) imbalanced load balancing, where round-robin ignores that long prompts or long generations occupy replicas much longer, so use least-outstanding-requests or token-aware routing; (2) bursty arrivals, since the afternoon peak is above the per-minute average, so autoscale on queue depth or tokens in flight (not CPU or GPU utilisation) with warm capacity, because scale-up takes minutes when loading models; (3) KV-cache exhaustion causing preemption and recomputation, so limit max concurrent sequences or tokens and enable prefix caching; (4) a few very long requests (head-of-line blocking), so cap max tokens, use chunked prefill, or route long contexts to a separate pool. Add admission control so that overload returns fast 429s with retry-after instead of timeouts, and validate the fixes with load tests that replay the real request-length distribution."
quiz:
  - kind: numeric
    prompt: "Little's law: arrival rate 200/s, average time in system 0.05 s. Average requests in system?"
    answer: 10
    tolerance: 0
    explanation: "L = λW."
  - kind: mcq
    prompt: "Continuous (in-flight) batching for LLMs improves throughput by:"
    options: ["Waiting for a full batch before starting", "Adding/removing sequences from the running batch at each decoding step", "Using CPU only", "Disabling the KV cache"]
    answer: 1
    explanation: "No waiting for the longest sequence."
  - kind: mcq
    prompt: "A good autoscaling signal for a GPU inference service is usually:"
    options: ["CPU utilisation", "Queue depth / in-flight requests or tokens per replica", "Disk usage", "Number of log lines"]
    answer: 1
    explanation: "Reflects actual load on the model."
---

## [overview] Levers for scaling inference

| Lever | Effect | Watch out for |
|---|---|---|
| **Batching** (dynamic, continuous) | higher throughput per GPU | added wait, tail latency |
| **Horizontal scaling** + autoscaling | more replicas for more traffic | cold starts (model load), cost |
| **Load balancing** (least-outstanding, P2C, token-aware) | even load, lower tail | sticky sessions, cache locality |
| **Caching** (response, semantic, prefix/KV) | skip or shorten work | staleness, privacy, hit-rate |
| **Model routing / cascades** | cheap model for easy requests | routing errors |
| **Model optimisation** (quantise, distil, compile) | faster per request | quality regression |
| **Admission control / load shedding** | protect latency under overload | user-facing errors |
| **Async / batch paths** | move non-interactive work offline | freshness |

Key equations: **Little's law** L = λW; utilisation ρ = λ/(c·μ); M/M/1 wait ≈ ρ/(μ(1 − ρ)).

## [why] Why this matters for AI engineers

- Inference is where most production compute cost goes.
- Tail latency (p99) drives user experience and SLOs; averages hide it.
- Poor scaling choices (wrong autoscaling signal, naive load balancing) waste GPUs and still miss SLOs.

## [intuition] The intuition

Think of a supermarket. Little's law: customers in store = arrival rate × time spent. When cashiers are 95% busy, any small rush creates long lines (queues explode near saturation). Express lanes (routing), letting a cashier scan several baskets together (batching), sending shoppers to the shortest line (load balancing), and opening more lanes before the rush (autoscaling) all keep the line short.

## [technical] How it works

- **Dynamic batching**: collect requests up to max batch size or max wait; amortises per-call overhead.
- **Continuous batching (LLMs)**: scheduler admits new sequences each decode step; paged KV cache (vLLM) avoids fragmentation; chunked prefill keeps decode smooth.
- **Load balancing**: round-robin ignores load; least-outstanding-requests tracks in-flight; **power of two choices** (sample 2 replicas, pick the less loaded) gives near-optimal results cheaply.
- **Autoscaling**: target in-flight per replica or queue time; scale-up lead time = provisioning + model load; keep warm pools / min replicas; scale-to-zero only where cold starts are acceptable.
- **Overload**: bounded queues, deadlines, 429/503 with Retry-After, priority classes, graceful degradation (smaller model).
- **Capacity planning**: measure per-replica throughput at the target p99 under realistic request mixes; replicas = peak QPS / that throughput × (1 + headroom), N+1 for failures.

```pysnippet
# vLLM server flags (continuous batching, paged attention, prefix caching)
# vllm serve meta-llama/Llama-3.1-8B-Instruct --max-num-seqs 128 --max-num-batched-tokens 8192 \
#     --enable-prefix-caching --gpu-memory-utilization 0.9
# Kubernetes HPA on a custom metric (in-flight requests per pod)
# metrics: [{type: Pods, pods: {metric: {name: inflight_requests}, target: {type: AverageValue, averageValue: "24"}}}]
```

## [simple] A simple program to start with

How many servers do you need at the busiest time?

```python
import math

requests_per_second = 300
one_server_handles = 40

needed = math.ceil(requests_per_second / one_server_handles)
with_spare = math.ceil(needed * 1.3)

print("Needed:", needed)
print("With 30% extra:", with_spare)
```

```output
Needed: 8
With 30% extra: 11
```

**What it does:** 300 ÷ 40 = 7.5, so we need 8. We add some extra servers, because one may fail or more people may come than expected.

## [example] Worked example: capacity plan

Peak 300 req/s. Load test: one replica sustains 40 req/s at p99 < 800 ms. Replicas = 300/40 = 7.5 → 8, plus 30% headroom → 10.4 → **11**, plus 1 for failure tolerance → **12**.

## [python_full] Full program (longer)

```python
import heapq
import numpy as np

def simulate(rate, n_replicas, service_mean=0.05, policy="random", max_batch=1, batch_wait=0.0,
             n_requests=20000, seed=0, heavy_tail=True):
    """Discrete-event simulation of an inference service (a model of reality, not a measurement).
    Each replica processes batches; batch time = overhead + per-item cost (batching amortises overhead)."""
    rng = np.random.default_rng(seed)
    arrivals = np.cumsum(rng.exponential(1 / rate, n_requests))
    sizes = rng.lognormal(0, 0.8, n_requests) if heavy_tail else np.ones(n_requests)   # request 'length' varies
    sizes = sizes / sizes.mean()
    overhead, per_item = 0.6 * service_mean, 0.4 * service_mean
    free_at = np.zeros(n_replicas)
    queues = [[] for _ in range(n_replicas)]
    outstanding = np.zeros(n_replicas)
    latencies = []
    events = [(t, 0, i) for i, t in enumerate(arrivals)]
    heapq.heapify(events)
    def start_batch(r, now):
        if not queues[r] or free_at[r] > now:
            return
        batch = queues[r][:max_batch]
        del queues[r][:max_batch]
        dur = overhead + per_item * sum(sizes[i] for i in batch) * (1 if max_batch == 1 else 0.5)   # batched items share compute
        free_at[r] = now + dur
        heapq.heappush(events, (now + dur, 1, (r, batch)))
    while events:
        t, kind, payload = heapq.heappop(events)
        if kind == 0:
            if policy == "random":
                r = rng.integers(n_replicas)
            elif policy == "p2c":
                a, b = rng.choice(n_replicas, 2, replace=False)
                r = a if outstanding[a] <= outstanding[b] else b
            else:
                r = int(np.argmin(outstanding))                                          # least outstanding
            queues[r].append(payload)
            outstanding[r] += 1
            if max_batch > 1 and batch_wait and len(queues[r]) < max_batch:
                heapq.heappush(events, (t + batch_wait, 2, r))
            else:
                start_batch(r, t)
        elif kind == 1:
            r, batch = payload
            for i in batch:
                latencies.append(t - arrivals[i])
                outstanding[r] -= 1
            start_batch(r, t)
        else:
            start_batch(payload, t)
    lat = np.array(latencies) * 1000
    return np.percentile(lat, 50), np.percentile(lat, 99)

cap = 8 / 0.05                                                       # 8 replicas x 20 req/s each (unbatched)
print(f"{'utilisation':>11s} {'p50 ms':>7s} {'p99 ms':>7s}   (8 replicas, random routing, no batching)")
for util in (0.3, 0.5, 0.7, 0.85, 0.95):
    p50, p99 = simulate(util * cap, 8)
    print(f"{util:11.0%} {p50:7.0f} {p99:7.0f}")

print("\nload balancing at 85% utilisation:")
for pol in ("random", "p2c", "least"):
    p50, p99 = simulate(0.85 * cap, 8, policy=pol)
    print(f"  {pol:7s} p50 {p50:5.0f} ms  p99 {p99:6.0f} ms")

print("\ndynamic batching at 140% of the unbatched capacity (unbatched would be overloaded):")
for mb, wait in ((1, 0.0), (4, 0.005), (8, 0.01)):
    p50, p99 = simulate(1.4 * cap, 8, policy="least", max_batch=mb, batch_wait=wait)
    print(f"  max batch {mb}, wait {wait * 1000:3.0f} ms: p50 {p50:6.0f} ms  p99 {p99:7.0f} ms")

# Capacity planning: smallest replica count meeting p99 <= 200 ms at 300 req/s
for n in range(12, 30):
    p50, p99 = simulate(300, n, policy="least")
    if p99 <= 200:
        print(f"\n300 req/s needs {n} replicas for p99 <= 200 ms (p99 {p99:.0f} ms; utilisation {300 / (n * 20):.0%})")
        break
print("(88% is only safe here because least-outstanding routing is used; with random routing it would need far more,")
print(" and real plans add headroom for bursts and replica failures on top)")
print(f"Little's law: 400 req/s x 0.25 s = {400 * 0.25:.0f} in flight; worked example replicas = {int(np.ceil(np.ceil(300 / 40) * 1.3)) + 1}")
```

## [mistakes] Common mistakes

- **Planning on averages** — size for p99 at peak with headroom.
- **Running near 100% utilisation** to save money; tails explode.
- **Round-robin for variable-cost requests** (LLM prompts vary 100×).
- **Autoscaling on CPU** for GPU services; ignoring model load time.
- **Unbounded queues** — overload turns into timeouts for everyone instead of fast rejections.
- **Load tests with uniform synthetic requests** instead of real length distributions.

## [summary] Key takeaways

- Little's law and queueing explain why latency explodes near saturation — keep headroom.
- Batching (dynamic/continuous) multiplies throughput; tune wait vs tail latency.
- Load-aware balancing (least-outstanding, power of two choices) cuts tail latency for free.
- Autoscale on load signals, cache, route, shed load gracefully, and plan capacity from measured p99 throughput.
