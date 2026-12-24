---
slug: model-monitoring
summary: Model monitoring watches deployed models so you find out about failures before users or the business do. Learn the layers to monitor (service health, data quality, input and prediction drift, model performance once labels arrive, business KPIs), how to handle delayed labels with proxy metrics, choosing statistics and thresholds, alerting without alert fatigue, dashboards, and the response playbook (investigate, roll back, retrain). LLM-specific monitoring (quality evals, hallucination and safety rates, cost and tokens) is also covered. A monitoring job is implemented over simulated production traffic with a silent data bug, gradual drift and delayed labels, showing which signal fires first.
difficulty: intermediate
minutes: 45
prerequisites: [model-apis, classification-metrics]
visualizations: [distributions]
next: model-drift
tags: [model monitoring, ml observability, data quality, prediction drift, delayed labels, alerting, dashboards, slos, evidently, llm monitoring, production ml]
practice:
  - q: "Labels for a loan-default model arrive 90 days after prediction. What can you monitor in the meantime?"
    solution: "Service health (latency, errors, throughput). Data quality (schema, null rates, ranges, category cardinality, freshness of features). Input drift per feature (PSI or KS against the training reference). Prediction drift (score distribution, approval rate). Proxy and early outcome signals (30-day delinquency, early payment behaviour, manual review overrides). Segment-level monitoring. Once labels arrive, track actual performance (AUC, calibration, default rate by score band) with a backfilled timeline."
  - q: "How do you reduce alert fatigue in ML monitoring?"
    solution: "Alert on actionable symptoms tied to impact (performance drops, data pipeline breakages, KPI deviations) rather than every feature wiggle. Use thresholds calibrated on historical variability and require persistence (several consecutive windows), with severity levels. Aggregate related alerts and route them to owners with runbooks. Put drift on many low-importance features into dashboards or reports instead of pages, and review alert quality regularly, removing or tuning noisy alerts."
interview:
  - q: "Design monitoring for a production recommendation model."
    a: "Layer 1, system: latency p50/p95/p99, error rates, throughput, resource usage and cache hit rates, with SLOs and paging. Layer 2, data: feature freshness and pipeline lag, schema and null checks, volume anomalies, and drift of key features vs the training window (PSI) and vs last week. Layer 3, model outputs: score distributions, catalogue coverage and diversity, popularity bias, share of cold-start fallbacks, and the version served. Layer 4, outcomes (fast labels): CTR, add-to-cart and conversion by model version and segment, and online ranking metrics from logged impressions. Layer 5, business: revenue per session and retention, with guardrails. Log predictions and features with request IDs for joins. Build dashboards per layer; page only on SLO breaches and large KPI or data-pipeline anomalies that persist; send weekly drift and slice reports. Document a runbook: check data pipelines, compare with the previous version, roll back via the registry alias, and trigger retraining. Periodically evaluate against holdout traffic (a random or exploration slice) to measure true quality without feedback-loop bias."
quiz:
  - kind: mcq
    prompt: "Which monitoring signal is available immediately, even without labels?"
    options: ["Accuracy", "Prediction (score) distribution drift", "Precision@k on true outcomes", "Calibration vs outcomes"]
    answer: 1
    explanation: "Outputs are known at serving time."
  - kind: mcq
    prompt: "A sudden spike of nulls in one feature most likely indicates:"
    options: ["Concept drift", "A data pipeline/integration bug", "Better model", "Seasonality"]
    answer: 1
    explanation: "Data quality issue — check upstream."
  - kind: mcq
    prompt: "Requiring an alert condition to persist for several windows mainly:"
    options: ["Detects issues faster", "Reduces false alarms from noise", "Improves accuracy", "Saves storage"]
    answer: 1
    explanation: "Trade a little delay for precision."
---

## [overview] What is model monitoring?

| Layer | Examples | Needs labels? |
|---|---|---|
| Service | latency, errors, throughput, CPU/GPU, cost | no |
| Data quality | schema, nulls, ranges, freshness, volumes | no |
| Input drift | PSI/KS/JS per feature vs reference | no |
| Prediction drift | score distribution, class mix, decision rates | no |
| Performance | accuracy, AUC, calibration, error by slice | **yes** (often delayed) |
| Business | conversion, losses, complaints, override rates | partly |
| LLM-specific | eval scores, hallucination/safety flags, refusal rate, tokens & cost | partly |

Tools: Prometheus + Grafana (service), Evidently, WhyLabs, Arize, Fiddler, NannyML (performance estimation without labels), cloud-native (SageMaker Model Monitor, Vertex AI Model Monitoring, Azure ML), LLM observability (Langfuse, LangSmith, MLflow tracing).

## [why] Why this matters for AI engineers

- Models fail **silently**: the API returns 200 OK while predictions become garbage.
- Data pipelines break more often than models — monitoring catches upstream bugs.
- Regulated and high-stakes systems require ongoing performance evidence.

## [intuition] The intuition

A model in production is like a pilot flying through changing weather. Instruments show engine health (service), fuel quality (data), the route compared with the plan (drift), and, only after landing, whether you arrived on time (labels). Good pilots watch the early instruments because the final answer comes too late.

## [technical] How it works

- **Logging**: request ID, timestamp, model version, features (or hashes/aggregates), prediction, latency; later join labels.
- **Reference windows**: training data or a stable recent production window.
- **Windows & statistics**: hourly/daily aggregates; PSI (rule of thumb: <0.1 stable, 0.1–0.25 moderate, >0.25 major), KS tests (beware p-values at large n), null-rate deltas.
- **Thresholds**: from historical variability (e.g. mean ± 3σ of the statistic), persistence rules, severity.
- **Performance with delayed labels**: backfill; proxy labels; estimation (confidence-based) for classifiers.
- **Response**: runbooks — verify data pipeline → compare versions → rollback → retrain → post-mortem.

```pysnippet
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
report = Report([DataDriftPreset(), DataSummaryPreset()])
snapshot = report.run(reference_data=train_df, current_data=last_week_df)
snapshot.save_html("drift_report.html")
# Prometheus metrics in the API: Histogram("predict_latency_seconds"), Counter("predictions_total", ["model_version"]),
# Gauge("score_mean") ; alert rules in Prometheus/Grafana with 'for: 30m' persistence.
```

## [simple] A simple program to start with

Watch the model every day and warn someone when it gets worse.

```python
accuracy_each_day = [0.92, 0.91, 0.93, 0.78]
limit = 0.85

for day, accuracy in enumerate(accuracy_each_day, start=1):
    status = "ok" if accuracy >= limit else "ALERT - check the model!"
    print("Day", day, accuracy, status)
```

```output
Day 1 0.92 ok
Day 2 0.91 ok
Day 3 0.93 ok
Day 4 0.78 ALERT - check the model!
```

**What it does:** A model can work well for days and then fail when the world changes. A simple limit is enough to notice it on day 4.

## [example] Worked example: PSI

Score bins (reference → current share): [0.25, 0.25, 0.25, 0.25] → [0.10, 0.20, 0.30, 0.40]. PSI = Σ (c − r) ln(c/r) = (−0.15)ln(0.4) + (−0.05)ln(0.8) + 0.05 ln(1.2) + 0.15 ln(1.6) = 0.137 + 0.011 + 0.009 + 0.071 = **0.228** → moderate shift, investigate.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
X, y = make_classification(n_samples=40000, n_features=6, n_informative=4, random_state=0)
Xtr, ytr = X[:10000], y[:10000]
model = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
ref_scores = model.predict_proba(Xtr)[:, 1]
base_auc = roc_auc_score(y[10000:15000], model.predict_proba(X[10000:15000])[:, 1])     # validation AUC at deployment
print(f"validation AUC at deployment {base_auc:.3f}; performance alert if a day's AUC < {base_auc - 0.03:.3f}")

def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-4
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-4
    return float(np.sum((c - r) * np.log(c / r)))

# 30 days of traffic: day 10 a pipeline bug fills feature 2 with 0 for 40% of rows; from day 18 gradual drift in feature 0
days = []
for d in range(30):
    idx = rng.choice(np.arange(15000, 40000), 1000, replace=False)
    Xd, yd = X[idx].copy(), y[idx].copy()
    if 10 <= d < 13:
        Xd[rng.random(1000) < 0.4, 2] = 0.0                         # silent data bug (fixed on day 13)
    if d >= 18:
        shift = 0.15 * (d - 17)
        Xd[:, 0] += shift                                 # covariate drift...
        flip = rng.random(1000) < 0.02 * (d - 17)
        yd[flip] = 1 - yd[flip]          # ...and the relationship changes (concept drift)
    days.append((Xd, yd))

LABEL_DELAY = 7
hist = {"null_like": [], "psi_f0": [], "psi_score": []}
print(f"{'day':>3s} {'zeros f2':>8s} {'PSI f0':>7s} {'PSI score':>9s} {'AUC (labels known)':>19s}  alerts")
for d, (Xd, yd) in enumerate(days):
    s = model.predict_proba(Xd)[:, 1]
    zero_rate = float(np.mean(Xd[:, 2] == 0.0))
    p0 = psi(Xtr[:, 0], Xd[:, 0])
    ps = psi(ref_scores, s)
    alerts = []
    if zero_rate > 0.05:
        alerts.append("DATA QUALITY: f2 zero-rate")
    hist["psi_f0"].append(p0 > 0.25)
    hist["psi_score"].append(ps > 0.1)
    if len(hist["psi_f0"]) >= 2 and all(hist["psi_f0"][-2:]):
        alerts.append("INPUT DRIFT f0 (2 days)")
    if len(hist["psi_score"]) >= 2 and all(hist["psi_score"][-2:]):
        alerts.append("PREDICTION DRIFT (2 days)")
    auc_txt = ""
    if d - LABEL_DELAY >= 0:                                                      # labels for day d-7 arrive today
        Xl, yl = days[d - LABEL_DELAY]
        auc = roc_auc_score(yl, model.predict_proba(Xl)[:, 1])
        auc_txt = f"day {d - LABEL_DELAY:2d}: {auc:.3f}"
        if auc < base_auc - 0.03:
            alerts.append(f"PERFORMANCE (day {d - LABEL_DELAY})")
    if d % 3 == 0 or alerts:
        print(f"{d:3d} {zero_rate:8.2f} {p0:7.3f} {ps:9.3f} {auc_txt:>19s}  {', '.join(alerts)}")

print("the data bug fires a data-quality alert the same day; in AUC it appears 7 days later and only faintly (one day dips).")
print("drift alerts fire on day 23, four days before delayed labels confirm the performance drop on day 27")

# Worked example PSI
r, c = np.array([.25, .25, .25, .25]), np.array([.10, .20, .30, .40])
print(f"\nworked example PSI = {np.sum((c - r) * np.log(c / r)):.3f}")
```

## [mistakes] Common mistakes

- **Only monitoring infrastructure** (200 OK ≠ correct predictions).
- **Not logging model version and request IDs**, making joins and comparisons impossible.
- **Alerting on every drift statistic** → fatigue; or on p-values with huge samples (everything "significant").
- **Waiting for labels** without proxy or drift signals.
- **No runbook or owner** for alerts.
- **Ignoring segments** — overall metrics hide localised failures.

## [summary] Key takeaways

- Monitor in layers: service, data quality, input/prediction drift, performance, business.
- Data-quality and drift signals arrive immediately; performance often lags with labels.
- Calibrate thresholds, require persistence, and attach runbooks to alerts.
- Log everything needed to join predictions with outcomes by model version and segment.
