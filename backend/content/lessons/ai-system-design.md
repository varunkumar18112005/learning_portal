---
slug: ai-system-design
summary: AI system design is the craft of turning a fuzzy product need into an architecture that meets quality, latency, cost, reliability and safety targets. Learn a repeatable framework (clarify requirements and success metrics, estimate scale, choose the approach from rules through classical ML to LLMs, design the data and feature flows, the training and evaluation loop, serving, monitoring and feedback, then the trade-offs and failure modes), along with the common building blocks (feature stores, vector databases, caches, queues, model gateways, guardrails, human review). Back-of-the-envelope estimation for capacity, cost, latency budgets and availability is implemented and applied to two worked designs, a RAG support assistant and a real-time fraud scorer.
difficulty: advanced
minutes: 55
prerequisites: [model-monitoring, rag, cloud-deployment]
visualizations: [rag-pipeline]
next: scalable-inference
tags: [ai system design, ml system design, architecture, requirements, capacity planning, latency budget, cost estimation, availability, feature store, vector database, caching, guardrails, interview]
practice:
  - q: "What questions do you ask first in an AI system design interview?"
    solution: "Users and use case (who, what decision or task, what happens with the output). Success metrics: business (resolution rate, revenue, losses) and model metrics (precision/recall, groundedness), plus guardrail metrics. Scale: users, requests/s, data volume and growth. Latency and freshness requirements. Constraints: budget, privacy and compliance, on-prem vs cloud, languages, explainability. Available data and labels. Error costs (FP vs FN, harm). Integration points and existing systems. These drive every later decision."
  - q: "Three components in series have 99.9%, 99.5% and 99.95% availability. What is the end-to-end availability, and how would you improve it?"
    solution: "In series, availabilities multiply: 0.999 × 0.995 × 0.9995 ≈ 0.9935, i.e. 99.35% (about 4.7 hours of downtime/month). Improve it by adding redundancy to the weakest component (two independent replicas at 99.5% give 1 − 0.005² = 99.9975%), adding fallbacks (rules or a cached answer when the model is down), timeouts with graceful degradation, and removing unnecessary dependencies from the critical path."
interview:
  - q: "Design a customer-support assistant that answers from the company knowledge base and can create tickets."
    a: "Requirements: answer product and policy questions from about 50k documents, create or update tickets, multilingual, 2,000 concurrent users at peak, p95 under 4 s to first token, groundedness at least 95%, safe escalation to humans, PII protected. Architecture: (1) Ingestion: connectors pull docs, parse and chunk by structure, embed, and index into a hybrid vector + BM25 store with metadata (product, locale, ACL), refreshed incrementally. (2) Query path: auth, PII redaction and input guardrails, then query rewriting with conversation context, hybrid retrieval with ACL filters, reranking, prompt assembly with citations, and an LLM via a gateway (model routing: a small model for simple FAQs, a large one for complex cases; streaming; prompt caching), then output guardrails (groundedness check, policy filters), then the response with citations. (3) Tools: a create_ticket function with schema validation and user confirmation, using the user's own permissions. (4) Escalation: low confidence or a user request hands off to a human with the conversation summary. (5) Evaluation: an offline golden set (retrieval recall, answer correctness, faithfulness), LLM-judge plus human review, and online CSAT, deflection and escalation rates. (6) Ops: tracing per step, cost per conversation, caching, rate limits, fallbacks between providers, and incident playbooks. Trade-offs: cost vs quality via routing; freshness vs indexing cost; automation vs risk."
quiz:
  - kind: mcq
    prompt: "The first step in designing an AI system should be:"
    options: ["Choosing the largest model", "Clarifying requirements, users and success metrics", "Setting up Kubernetes", "Fine-tuning"]
    answer: 1
    explanation: "Everything follows from requirements."
  - kind: numeric
    prompt: "End-to-end availability of two 99.9% services in series? (percent, 2 decimals)"
    answer: 99.8
    tolerance: 0.01
    explanation: "0.999² ≈ 0.998."
  - kind: mcq
    prompt: "When is a non-ML solution (rules/heuristics) preferable?"
    options: ["Never", "When the logic is simple, stable, must be fully explainable, or there's little data — often as a baseline", "Only for images", "When latency doesn't matter"]
    answer: 1
    explanation: "Start simple; ML when it clearly beats the baseline."
---

## [overview] A repeatable framework

1. **Clarify**: users, task, inputs/outputs, success metrics (business + model + guardrails), constraints (latency, cost, privacy, compliance), error costs.
2. **Estimate scale**: QPS (avg/peak), data volume, tokens, storage, growth.
3. **Choose the approach**: rules → classical ML → deep learning → LLM prompting → RAG → fine-tuning → agents (least complex that meets the bar).
4. **Data**: sources, labelling, features (offline/online parity), freshness, privacy.
5. **Model & evaluation**: baselines, offline metrics, slices, golden sets, A/B plan.
6. **Serving**: online vs batch vs streaming; latency budget per component; caching; fallbacks.
7. **Monitoring & feedback**: drift, quality, cost, human feedback loops, retraining.
8. **Trade-offs & risks**: failure modes, abuse, safety, scaling bottlenecks, roadmap.

Building blocks: API gateway, model gateway/router, feature store (online/offline), vector DB + BM25, cache (exact/semantic), queue/stream (Kafka), batch scheduler, model registry, guardrails, human review queue, observability stack.

## [why] Why this matters for AI engineers

- Senior AI engineering interviews and real projects are mostly system design.
- The model is often <20% of the work; data, serving, evaluation and operations dominate.
- Early estimates prevent architectures that can't meet cost or latency targets.

## [intuition] The intuition

Designing an AI system is like planning a restaurant, not just a recipe. You need to know how many guests come at peak, how fast they must be served, what each dish costs, what happens when the oven breaks, and how you'll learn which dishes people like. The recipe (model) matters, but the kitchen layout (system) decides if the restaurant works.

## [technical] How it works

- **Back-of-envelope**: QPS = daily requests / 86,400 × peak factor (2–5×); tokens/s = QPS × tokens per request; cost = tokens × price; storage = items × bytes.
- **Latency budget**: sum of sequential steps (p95s don't add exactly, but budgets do); parallelise independent steps; stream LLM output.
- **Availability**: series multiply; parallel redundancy 1 − Π(1 − aᵢ).
- **Cost levers**: model routing, caching, prompt compression, batch APIs, smaller fine-tuned models, distillation.
- **Fraud-style systems**: real-time features (velocity counters) from streams + batch features from warehouse; model + rules; threshold by cost; human review queue; feedback labels delayed (chargebacks).

## [simple] A simple program to start with

Before you build, estimate the size and the cost.

```python
users = 10000
questions_per_day = 5
price_per_question = 0.002

questions = users * questions_per_day
seconds_in_a_day = 24 * 60 * 60

print("Questions per day:", questions)
print("Questions per second:", round(questions / seconds_in_a_day, 2))
print("Cost per day:", questions * price_per_question)
```

```output
Questions per day: 50000
Questions per second: 0.58
Cost per day: 100.0
```

**What it does:** Less than one question per second is easy for one server. The daily cost is the more important number here. (The price is only an example.)

## [example] Worked example: scale estimate

1M conversations/day, 4 turns each, 3,000 input + 300 output tokens per turn → 4M LLM calls/day ≈ 46/s average, ~140/s at 3× peak. Tokens/day: 12B input + 1.2B output. At $3/M input and $15/M output: $36k + $18k = **$54k/day** — routing 70% of turns to a model 10× cheaper and caching 20% would cut this dramatically (computed below).

## [python_full] Full program (longer)

```python
import numpy as np

# 1) Capacity + cost estimate for an LLM assistant (prices are illustrative)
def llm_estimate(convos_per_day, turns, in_tok, out_tok, price_in, price_out, peak=3.0, cache_hit=0.0, route_small=0.0, small_factor=0.1):
    calls = convos_per_day * turns * (1 - cache_hit)
    qps = calls / 86400
    tin, tout = calls * in_tok, calls * out_tok
    big = (1 - route_small)
    cost = (tin * price_in + tout * price_out) / 1e6 * (big + route_small * small_factor)
    return qps, qps * peak, tin, tout, cost
for label, kw in [("baseline: one large model", {}), ("+20% cache hits", {"cache_hit": 0.2}),
                  ("+70% routed to 10x-cheaper model", {"cache_hit": 0.2, "route_small": 0.7})]:
    qps, peak, tin, tout, cost = llm_estimate(1_000_000, 4, 3000, 300, 3.0, 15.0, **kw)
    print(f"{label:34s} avg {qps:5.1f} calls/s, peak {peak:5.1f}/s, tokens/day in {tin / 1e9:4.1f}B out {tout / 1e9:4.2f}B, cost ${cost:,.0f}/day")

# 2) Latency budget for the RAG query path (p95 ms per step), sequential vs parallelised
steps = {"auth + guardrails": 40, "query rewrite (small LLM)": 350, "embedding": 30, "vector search": 60, "BM25 search": 40,
         "rerank": 120, "LLM time-to-first-token": 900, "output guardrail (streamed, overlapped)": 0}
sequential = sum(steps.values())
parallel = sequential - min(steps["vector search"], steps["BM25 search"])            # run both searches concurrently
print(f"\ntime to first token: sequential {sequential} ms; with parallel retrieval {parallel} ms (budget 2000 ms)")
print(f"largest items: {sorted(steps.items(), key=lambda kv: -kv[1])[:2]} -> first optimisation targets")

# 3) Availability: series vs redundancy vs fallback
a = {"gateway": 0.9995, "retrieval": 0.999, "llm_provider": 0.995}
series = np.prod(list(a.values()))
llm_redundant = 1 - (1 - 0.995) * (1 - 0.995)                                       # two independent providers
with_fallback = a["gateway"] * a["retrieval"] * llm_redundant
print(f"\navailability in series {series:.4%} (~{(1 - series) * 730:.1f} h down/month); with 2nd LLM provider {with_fallback:.4%} "
      f"(~{(1 - with_fallback) * 730 * 60:.0f} min/month)")

# 4) Fraud scorer: choose the decision threshold by expected cost, not accuracy
rng = np.random.default_rng(0)
n = 200_000
fraud = rng.random(n) < 0.004
score = np.clip(np.where(fraud, rng.beta(5, 2, n), rng.beta(1.2, 8, n)), 0, 1)
avg_fraud_loss, review_cost, friction_cost = 180.0, 4.0, 1.5                        # $ per missed fraud / manual review / false decline
best = None
for t in np.linspace(0.3, 0.95, 66):
    flagged = score >= t
    cost = avg_fraud_loss * np.sum(fraud & ~flagged) + review_cost * flagged.sum() + friction_cost * np.sum(flagged & ~fraud)
    if best is None or cost < best[1]:
        best = (t, cost, flagged.mean(), (fraud & flagged).sum() / fraud.sum())
t, cost, rate, recall = best
print(f"\nfraud threshold {t:.2f}: review rate {rate:.2%}, fraud recall {recall:.1%}, expected cost ${cost:,.0f} per {n:,} transactions")
print(f"capacity check: {rate * 2_000_000:,.0f} reviews/day at 2M transactions/day -> ~{rate * 2_000_000 / 400:.0f} analysts at 400 reviews each")
```

## [mistakes] Common mistakes

- **Jumping to a model** (or an LLM) before clarifying requirements and baselines.
- **No numbers**: designs that ignore QPS, tokens, latency budgets and cost.
- **Single points of failure** (one provider, no fallback).
- **No evaluation or feedback loop**; no monitoring plan.
- **Ignoring human processes** (review queues, escalation capacity).
- **Over-engineering** — agents and fine-tuning where retrieval + prompting suffice.

## [summary] Key takeaways

- Follow a framework: requirements → scale → approach → data → model/eval → serving → monitoring → trade-offs.
- Do back-of-envelope estimates for throughput, tokens, cost, latency and availability.
- Choose the simplest approach that meets the bar; add routing, caching and fallbacks for cost and reliability.
- Design for evaluation, feedback, safety and operations from the start.
