---
slug: stream-processing
summary: Stream processing handles unbounded data continuously as events arrive — enabling real-time features, fraud detection, monitoring and live RAG updates. Learn event streams and Kafka, windows (tumbling, sliding, session), event time vs processing time, watermarks, state, and delivery guarantees.
difficulty: advanced
minutes: 40
prerequisites: [batch-processing]
visualizations: []
next: data-validation
tags: [stream processing, kafka, flink, windows, watermarks, event time, exactly-once, real-time features]
practice:
  - q: "Compute 'number of transactions per card in the last 10 minutes' as a real-time fraud feature. Which window type and why?"
    solution: "A sliding (hopping) window of 10 minutes advancing frequently (e.g. every 1 minute), or better, a per-event rolling window keyed by card_id that counts events in the 10 minutes before each transaction (state per key with expiry). Tumbling windows would reset at fixed boundaries and miss bursts that straddle them."
  - q: "Events can arrive up to 2 minutes late due to mobile connectivity. How do you produce correct 1-minute click counts by event time?"
    solution: "Use event-time windows with a watermark that trails the maximum seen event time by ~2 minutes: a window [12:00, 12:01) is finalised only when the watermark passes 12:01 (i.e. events up to 12:03 have been seen). Events later than the allowed lateness go to a side output or trigger updates/corrections, depending on requirements."
  - q: "Your consumer crashes after writing results to the database but before committing its Kafka offset. What happens on restart, and how do you avoid incorrect results?"
    solution: "It re-reads the events since the last committed offset and processes them again (at-least-once delivery), so the writes happen twice. Make the sink idempotent (upsert keyed by event_id or window key), or use transactional exactly-once processing (e.g. Kafka transactions, Flink two-phase-commit sinks) that commits outputs and offsets atomically."
interview:
  - q: "Event time vs processing time — why does it matter?"
    a: "Event time is when the event actually happened (timestamp in the event); processing time is when the system processes it. They differ because of network delays, retries, offline devices and backfills, and events arrive out of order. Aggregating by processing time gives results that depend on system delays and can't be reproduced; event-time processing with watermarks produces correct, deterministic results matching what a batch job over the same data would compute — critical for consistent training and serving features."
  - q: "How do you keep real-time features consistent with training features?"
    a: "Define features once and compute them with the same logic for both paths: either the streaming engine writes features to an online store and also logs them (log-and-wait — train on the logged values), or a feature platform generates both batch (backfilled, point-in-time) and streaming versions from one definition. Use event time and identical windows, validate parity by comparing online values with offline recomputation, and monitor skew."
quiz:
  - kind: mcq
    prompt: "A tumbling window of 5 minutes:"
    options: ["Overlaps with the previous window", "Divides time into fixed, non-overlapping 5-minute intervals", "Depends on user activity gaps", "Never closes"]
    answer: 1
    explanation: "Sliding windows overlap; session windows are activity-based."
  - kind: mcq
    prompt: "A watermark in stream processing:"
    options: ["Encrypts events", "Estimates how far event time has progressed, deciding when windows can be finalised", "Counts messages", "Is a Kafka partition"]
    answer: 1
    explanation: "It trades latency for completeness."
  - kind: mcq
    prompt: "In Kafka, ordering is guaranteed:"
    options: ["Across the whole topic", "Within a partition", "Never", "Only for consumers in different groups"]
    answer: 1
    explanation: "Key events (e.g. by user_id) to keep per-key order."
  - kind: mcq
    prompt: "At-least-once delivery means:"
    options: ["Events may be lost", "Events are never duplicated", "Events are not lost but may be processed more than once", "Events are processed exactly once automatically"]
    answer: 2
    explanation: "Pair it with idempotent sinks."
  - kind: mcq
    prompt: "Session windows group events:"
    options: ["By fixed clock intervals", "By periods of activity separated by gaps of inactivity", "By partition", "By size"]
    answer: 1
    explanation: "e.g. a user session ends after 30 minutes of inactivity."
---

## [overview] What is stream processing?

**Stream processing** computes over **unbounded** data continuously, as events arrive, with latency from milliseconds to seconds.

```text
producers (apps, payments, sensors, CDC)
   → event log / message broker (Kafka, Kinesis, Pub/Sub, Pulsar)
   → stream processor (Flink, Spark Structured Streaming, Kafka Streams, Beam/Dataflow)
   → sinks (online feature store, alerts, databases, dashboards, lake)
```

| | Batch | Stream |
|---|---|---|
| Data | bounded | unbounded |
| Latency | minutes–hours | milliseconds–seconds |
| Typical use | training data, reports, batch scoring | real-time features, fraud, monitoring, alerts |
| Complexity | lower | higher (state, ordering, late data) |

## [why] Why this matters for AI engineers

- **Real-time ML features**: "transactions in the last 10 minutes", "items viewed this session".
- **Online decisions**: fraud scoring, recommendations, dynamic pricing, anomaly alerts.
- **Model monitoring**: streaming prediction logs into drift and performance metrics.
- **Fresh RAG indexes**: CDC streams update embeddings when documents change.
- **LLM apps** stream tokens and events; agent systems often communicate through event queues.

## [intuition] The intuition

Batch is reading yesterday's newspaper; streaming is watching the live ticker. The ticker never ends, so you can't "wait for all the data" — instead you summarise over windows ("trades in the last minute") and decide how long to wait for stragglers before publishing a number.

## [technical] How it works

### Event logs (Kafka)

- **Topics** split into **partitions**: append-only, ordered logs; ordering is guaranteed within a partition, so key messages by entity (user_id) to keep per-entity order.
- **Consumers** in a **consumer group** share partitions; each tracks its **offset** (position).
- Retention lets consumers replay history — the log is a source of truth for reprocessing.

### Windows

| Window | Definition | Example |
|---|---|---|
| Tumbling | fixed, non-overlapping | clicks per minute |
| Sliding / hopping | fixed size, overlapping, advancing by a step | 10-minute counts every minute |
| Session | activity separated by inactivity gaps | user sessions with 30-min timeout |
| Global/rolling per key | per-event lookback | transactions in the 10 min before this one |

### Event time, lateness and watermarks

Events carry an **event time**; they arrive out of order and late. A **watermark** says "event time has progressed to T; we don't expect (many) earlier events". Windows ending before the watermark are finalised. **Allowed lateness** controls whether late events update results; later ones go to a side output.

Trade-off: a bigger watermark delay → more complete results, higher latency.

### State

Aggregations, joins and deduplication need **state** per key (counts, last values, seen IDs), stored in the processor (RocksDB in Flink) and **checkpointed** for fault tolerance. Use TTLs to expire old state.

### Delivery guarantees

- **At-most-once**: may lose events.
- **At-least-once**: no loss, possible duplicates → idempotent sinks (upsert by key/event ID).
- **Exactly-once (effectively-once)**: checkpointed state + transactional or idempotent sinks (Flink, Kafka transactions).

### Stream joins

Stream–table joins (enrich events with the latest user profile from a compacted topic or cache) and stream–stream joins within time bounds (impression joined to a click within 30 minutes).

### Kappa vs Lambda architecture

- **Lambda**: separate batch and streaming paths, merged at serving — duplication of logic.
- **Kappa**: one streaming path; reprocess history by replaying the log. Modern engines (Flink, Beam) run the same code in batch and streaming modes.

## [simple] A simple program to start with

Stream processing handles each item as soon as it arrives.

```python
def sensor():
    for temperature in [30, 31, 45, 32]:
        yield temperature

for temperature in sensor():
    if temperature > 40:
        print(temperature, "- too hot, send an alert!")
    else:
        print(temperature, "- ok")
```

```output
30 - ok
31 - ok
45 - too hot, send an alert!
32 - ok
```

**What it does:** `yield` gives one reading at a time. The program does not wait for the end of the day; it warns at once when it sees 45.

## [example] Worked example: real-time card-fraud features

Payment events (card_id, amount, merchant, event_time) flow through Kafka, keyed by card_id.

1. Flink job keeps per-card state: timestamps and amounts of the last hour.
2. For each new payment it computes `tx_count_10m`, `amount_sum_1h`, `distinct_merchants_1h`, `seconds_since_last_tx` — using only events *before* this one by event time.
3. Features are written to the online feature store (Redis) keyed by card_id and also logged with the payment ID.
4. The scoring service reads features in < 5 ms and calls the model; total decision latency < 50 ms.
5. Training uses the **logged** feature values joined to later fraud labels — guaranteeing the model is trained on exactly what it saw in production.

Late events (up to 2 min, via watermark) update state; events later than that are logged for the nightly batch correction.

## [python_full] Full program (longer)

```python
from collections import defaultdict, deque
import heapq
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
# Simulated click events: event_time (seconds) with network delay -> out-of-order arrival
n = 300
event_time = np.sort(rng.uniform(0, 300, n))
arrival = event_time + rng.exponential(3, n) + (rng.random(n) < 0.05) * rng.uniform(20, 90, n)   # some very late
events = pd.DataFrame({"user": rng.choice(["u1", "u2", "u3"], n), "event_time": event_time, "arrival": arrival}).sort_values("arrival")

# Tumbling 60s windows by EVENT time with a watermark (max event time seen - 10s)
WINDOW, DELAY = 60, 10
open_windows, results, late = defaultdict(int), {}, []
max_event = 0.0
for _, e in events.iterrows():
    max_event = max(max_event, e.event_time)
    watermark = max_event - DELAY
    w = int(e.event_time // WINDOW) * WINDOW
    if w + WINDOW <= watermark and w in results:
        late.append(e.event_time)
        continue            # window already finalised -> side output
    open_windows[w] += 1
    for start in sorted(list(open_windows)):           # finalise windows the watermark has passed
        if start + WINDOW <= watermark:
            results[start] = open_windows.pop(start)
for start, c in open_windows.items():                   # end of stream: flush
    results[start] = c
true_counts = pd.Series(event_time // WINDOW * WINDOW).value_counts().sort_index()
print("event-time window counts:", dict(sorted(results.items())))
print("true counts (batch):     ", {int(k): int(v) for k, v in true_counts.items()})
print("late events sent to side output:", len(late))

# Processing-time windows give different, non-reproducible answers
proc = pd.Series(events.arrival // WINDOW * WINDOW).value_counts().sort_index()
print("processing-time counts:  ", {int(k): int(v) for k, v in proc.items()})

# Per-key rolling feature: transactions in the previous 60s for each event (state with expiry)
state = defaultdict(deque)
feature = []
for _, e in events.sort_values("event_time").iterrows():
    q = state[e.user]
    while q and q[0] < e.event_time - 60:               # expire old state
        q.popleft()
    feature.append(len(q))                              # count BEFORE adding the current event
    q.append(e.event_time)
print("\nrolling 60s count feature, first 10:", feature[:10], "| max:", max(feature))

# Session windows: split a user's activity on inactivity gaps > 10s
u1 = events[events.user == "u1"].event_time.sort_values().to_numpy()
sessions = np.split(u1, np.where(np.diff(u1) > 10)[0] + 1)
print("u1 sessions:", len(sessions), "| sizes:", [len(s) for s in sessions][:8])

# At-least-once delivery + idempotent sink: duplicates don't change results
sink = {}
deliveries = [("evt-1", 10), ("evt-2", 5), ("evt-2", 5), ("evt-3", 7)]   # evt-2 redelivered after a crash
for event_id, value in deliveries:
    sink[event_id] = value                              # upsert keyed by event_id
print("idempotent sink total:", sum(sink.values()), "| naive append total:", sum(v for _, v in deliveries))
```

## [mistakes] Common mistakes

- **Aggregating by processing time** when results must reflect when events happened.
- **No watermark/lateness strategy**, either dropping late data silently or never finalising windows.
- **Unbounded state** (no TTL), growing until the job crashes.
- **Non-idempotent sinks with at-least-once delivery**, double-counting after failures.
- **Different feature logic in streaming and training**, causing training/serving skew.
- **Choosing streaming when batch would do** — extra complexity with no business benefit.
- **Keying by the wrong field**, losing per-entity ordering across partitions.

## [summary] Key takeaways

- Streams are unbounded; processors compute continuously over windows with managed state.
- Use event time with watermarks and allowed lateness for correct, reproducible results.
- Kafka partitions give per-key ordering and replayable history; consumers track offsets.
- Get exactly-once results via checkpoints plus idempotent or transactional sinks, and keep streaming features consistent with training.
