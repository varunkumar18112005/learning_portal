---
slug: anomaly-detection
summary: Anomaly detection finds rare observations that differ from normal behaviour — fraud, failures, intrusions, data errors. Learn the types of anomalies, statistical, distance, density, isolation-based and reconstruction-based detectors, supervised vs unsupervised setups, setting thresholds with alert budgets, evaluating with precision@k and PR-AUC, and production concerns.
difficulty: intermediate
minutes: 45
prerequisites: [outlier-detection, gmm, knn]
visualizations: [distributions]
next: roc-auc
tags: [anomaly detection, isolation forest, local outlier factor, one class svm, autoencoder, novelty detection, fraud detection, precision at k]
practice:
  - q: "Why is accuracy a poor metric for anomaly detection with 0.1% anomalies, and what would you use instead?"
    solution: "Predicting 'normal' for everything gives 99.9% accuracy while catching nothing. Use precision/recall at the operating threshold, precision@k (k = number of alerts investigators can handle), PR-AUC (average precision), recall at a fixed false-positive rate, and business cost metrics (money saved per alert)."
  - q: "A monitoring system flags CPU at 90% as anomalous at 3 a.m. but not at 3 p.m. What type of anomaly is this and what does the detector need?"
    solution: "A contextual anomaly: the value is normal in one context (business hours) but unusual in another (night). The detector needs context features (hour of day, day of week, deployments) or per-context baselines/seasonal models (e.g. comparing to the same hour's historical distribution), rather than a global threshold."
  - q: "You have 2 million transactions, no fraud labels, and an investigations team that can review 200 cases per day. Describe an approach."
    solution: "Engineer behavioural features (amount relative to user history, velocity, new device/merchant, geography). Train unsupervised detectors (Isolation Forest, or density/reconstruction-based models, possibly per segment) on recent data, score daily, and send the top 200 to investigators (alert budget). Collect investigator outcomes as labels, measure precision@200, and over time train a supervised or semi-supervised model combining anomaly scores with labels. Monitor drift and adversarial adaptation."
interview:
  - q: "How does Isolation Forest work?"
    a: "It builds many random trees: each tree recursively picks a random feature and a random split value between that feature's min and max, until points are isolated. Anomalies are few and different, so they get isolated in fewer splits — short average path length across trees. The anomaly score normalises the average path length by the expected path length of a random binary search tree, c(n). It's fast (sub-sampling, linear time), works in moderately high dimensions, needs no distance metric, and the contamination parameter sets the threshold."
  - q: "Supervised classification vs unsupervised anomaly detection — when to use which?"
    a: "If you have enough labelled anomalies and future anomalies resemble past ones, supervised models (gradient boosting with class weights) usually perform much better. Unsupervised detection is for when labels are scarce, anomalies are novel or adversarial, or you need to catch unknown failure modes. In practice, combine them: unsupervised scores as features for a supervised model, unsupervised detection to find new patterns, investigator feedback to grow labels (semi-supervised / active learning)."
quiz:
  - kind: mcq
    prompt: "Isolation Forest scores a point as anomalous when it:"
    options: ["Needs many splits to isolate", "Is isolated with few random splits (short path length)", "Is near the centroid", "Has many neighbours"]
    answer: 1
    explanation: "Few and different → easy to isolate."
  - kind: mcq
    prompt: "Local Outlier Factor compares a point's density with:"
    options: ["The global mean", "The densities of its neighbours", "A Gaussian", "The label"]
    answer: 1
    explanation: "LOF ≫ 1 means much sparser than its neighbourhood."
  - kind: mcq
    prompt: "A reconstruction-based detector (autoencoder/PCA) flags points with:"
    options: ["Low reconstruction error", "High reconstruction error", "Many features", "Zero variance"]
    answer: 1
    explanation: "The model learned to reconstruct normal data."
  - kind: mcq
    prompt: "Novelty detection differs from outlier detection in that:"
    options: ["It needs labels", "Training data is assumed clean, and new points are scored", "It's only for images", "There is no difference"]
    answer: 1
    explanation: "Outlier detection finds anomalies within the training data itself."
---

## [overview] What is anomaly detection?

**Anomaly detection** identifies observations that deviate significantly from normal behaviour.

Types of anomalies:

| Type | Description | Example |
|---|---|---|
| **point** | a single unusual value or row | a $9,000 purchase on a card that usually spends $30 |
| **contextual** | unusual given context | 90% CPU at 3 a.m.; heating usage in summer |
| **collective** | a group of points unusual together | a sequence of small transfers; a flat-lined sensor |

Settings:

- **Unsupervised**: no labels; model "normal" and score deviations.
- **Semi-supervised / novelty detection**: train on clean normal data, score new data.
- **Supervised**: labelled anomalies → imbalanced classification.

## [why] Why this matters for AI engineers

- **Fraud, intrusion and abuse detection**, **predictive maintenance**, **monitoring of systems and ML models** (data drift, broken pipelines), **quality control**, healthcare alerts.
- Labels are rare and anomalies evolve (often adversarially), so unsupervised methods and human feedback loops are essential.
- Production systems must balance **alert fatigue** against missed incidents — a thresholding and evaluation problem as much as a modelling one.

## [intuition] The intuition

A security guard who has watched a building for months knows what normal looks like: who comes when, through which door. They don't need a list of every possible crime — anything that doesn't fit the usual pattern earns a second look. Anomaly detectors learn "normal" and measure how surprising each new observation is; the guard can only check so many alarms per night, so only the most surprising get escalated.

## [technical] How it works

### Families of detectors

| Family | Methods | Idea | Notes |
|---|---|---|---|
| statistical | z-score, robust z (median/MAD), IQR, Gaussian/GMM likelihood | far from the typical distribution | simple, interpretable; univariate or parametric |
| distance-based | k-NN distance | far from neighbours | needs scaling; slow at scale without indexes |
| density-based | Local Outlier Factor (LOF), KDE, DBSCAN noise | sparser than neighbourhood | handles varying density (LOF) |
| isolation-based | **Isolation Forest** | easy to isolate with random splits | fast, robust default for tabular |
| boundary-based | One-Class SVM | outside a learned boundary around normal data | kernel; scale-sensitive; slow on large n |
| reconstruction-based | PCA residuals, autoencoders | poorly reconstructed by a model of normal data | images, sensors, high-d data |
| time-series | seasonal baselines, forecasting residuals, change-point detection | deviation from expected value | context-aware |

### Isolation Forest

Random trees with random splits; anomaly score $s(x) = 2^{-E[h(x)]/c(n)}$ where $h(x)$ is the path length and $c(n)$ the average path length of an unsuccessful search in a binary tree. Scores near 1 → anomaly; ≤ 0.5 → normal.

### Local Outlier Factor

Compares the local reachability density of a point with that of its k neighbours: LOF ≈ 1 normal, ≫ 1 outlier. Good when clusters have different densities.

### Thresholds and alert budgets

Detectors output scores; you choose a threshold:

- **Contamination / percentile**: flag the top p% of scores.
- **Alert budget**: flag the top k per day that investigators can handle.
- **Cost-based**: maximise (value of caught anomalies − review costs).

### Evaluation

With labels (even partial): **precision@k**, **recall@k**, **PR-AUC**, recall at fixed false-positive rate, time-to-detection. Without labels: manual review of top-scored items, injecting synthetic anomalies, stability across runs.

### Production concerns

- **Concept drift and seasonality**: retrain regularly; contextual baselines.
- **Feedback loops**: investigator outcomes become labels.
- **Explainability**: which features made it anomalous (per-feature z-scores, SHAP on Isolation Forest).
- **Adversaries** adapt: combine rules, supervised models and anomaly scores; monitor.

## [simple] A simple program to start with

An anomaly is something that does not look like the rest.

```python
import statistics

payments = [20, 25, 22, 30, 24, 28, 26]
average = statistics.mean(payments)
spread = statistics.stdev(payments)

for new_payment in [27, 500]:
    distance = abs(new_payment - average) / spread
    print(new_payment, "->", "strange!" if distance > 3 else "normal")
```

```output
27 -> normal
500 -> strange!
```

**What it does:** We learn what normal payments look like. A new payment that is more than 3 spreads away from the average is marked as strange, so the bank can check it.

## [example] Worked example: alert budget and precision@k

10,000 transactions, 20 frauds (0.2%). An Isolation Forest scores them; investigators can review 50 per day.

- Top 50 contain 12 frauds → **precision@50 = 24%** (120× the 0.2% base rate), **recall@50 = 60%**.
- Doubling the budget to 100 catches 15 frauds: precision 15%, recall 75% — diminishing returns.
- Adding a feature "amount / user's median amount" raises the top-50 catch to 16 frauds.

The business decision is where to set the budget; feature engineering usually moves the needle more than the detector choice.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

rng = np.random.default_rng(0)

# Synthetic transactions: 3 behaviour segments + 0.5% anomalies of several kinds
n_normal = 9950
seg = rng.integers(0, 3, n_normal)
log_amount = rng.normal(np.array([3.0, 4.5, 2.0])[seg], 0.4)
hour = (np.array([12, 19, 9])[seg] + rng.normal(0, 2.5, n_normal)) % 24
velocity = rng.poisson(np.array([2, 1, 4])[seg])
distance_km = rng.gamma(2, np.array([3, 10, 1])[seg])
normal = np.column_stack([log_amount, hour, velocity, distance_km])
anoms = np.vstack([
    np.column_stack([rng.normal(7.5, 0.3, 20), rng.uniform(0, 24, 20), rng.poisson(2, 20), rng.gamma(2, 3, 20)]),   # huge amounts
    np.column_stack([rng.normal(3, 0.4, 15), rng.normal(3.5, 0.5, 15), rng.poisson(15, 15), rng.gamma(2, 3, 15)]),  # night + high velocity
    np.column_stack([rng.normal(4.5, 0.4, 15), rng.normal(19, 2, 15), rng.poisson(1, 15), rng.gamma(2, 150, 15)]),  # far away
])
X = np.vstack([normal, anoms])
y = np.r_[np.zeros(n_normal), np.ones(len(anoms))]
Xs = StandardScaler().fit_transform(X)
print(f"{len(X)} transactions, {int(y.sum())} anomalies ({y.mean():.1%})")

def precision_at_k(scores, k=50):
    top = np.argsort(scores)[::-1][:k]
    return y[top].mean()

# Baseline: robust z-score of each feature, take the max
med = np.median(X, axis=0)
mad = np.median(np.abs(X - med), axis=0) * 1.4826
robust_z = np.max(np.abs((X - med) / mad), axis=1)

scores = {
    "max robust z-score": robust_z,
    "kNN distance (k=10)": NearestNeighbors(n_neighbors=11).fit(Xs).kneighbors(Xs)[0][:, -1],
    "Local Outlier Factor": -LocalOutlierFactor(n_neighbors=30).fit(Xs).negative_outlier_factor_,
    "Isolation Forest": -IsolationForest(n_estimators=300, random_state=0).fit(Xs).score_samples(Xs),
    "One-Class SVM": -OneClassSVM(nu=0.01, gamma="scale").fit(Xs).score_samples(Xs),
}
pca = PCA(2).fit(Xs)
scores["PCA reconstruction error"] = np.sum((Xs - pca.inverse_transform(pca.transform(Xs))) ** 2, axis=1)

print(f"\n{'detector':26s} PR-AUC  precision@50  recall@50")
for name, s in scores.items():
    p50 = precision_at_k(s, 50)
    print(f"{name:26s} {average_precision_score(y, s):6.3f} {p50:13.2f} {p50 * 50 / y.sum():10.2f}")
print(f"(random ranking: PR-AUC ≈ {y.mean():.3f})")
print("no detector wins everywhere: here the anomalies sit in empty regions between segments, which neighbour-based")
print("methods (kNN, LOF) catch best; Isolation Forest is a fast default, not a guaranteed winner - always compare")

# Alert budget trade-off with Isolation Forest
s = scores["Isolation Forest"]
for k in [25, 50, 100, 200]:
    p = precision_at_k(s, k)
    print(f"budget {k:3d}/day: precision {p:.2f}, recall {p * k / y.sum():.2f}")

# Isolation path lengths: anomalies are isolated in fewer random splits
iso = IsolationForest(n_estimators=300, random_state=0).fit(Xs)
depths = np.mean([t.decision_path(Xs[:, f]).sum(axis=1).A1 - 1 for t, f in zip(iso.estimators_, iso.estimators_features_)], axis=0)
print(f"\naverage isolation depth: normal {depths[y == 0].mean():.1f} splits, anomalies {depths[y == 1].mean():.1f} splits")

# Explain one alert with per-feature robust z-scores
top = int(np.argmax(s))
names = ["log_amount", "hour", "velocity", "distance_km"]
z = (X[top] - med) / mad
print("top alert:", {n: round(float(v), 1) for n, v in zip(names, X[top])}, "| robust z:", {n: round(float(v), 1) for n, v in zip(names, z)})
```

## [mistakes] Common mistakes

- **Using accuracy** as the metric.
- **Global thresholds for contextual data** (time of day, segment, seasonality).
- **Not scaling features** for distance- and SVM-based methods.
- **Setting contamination arbitrarily** instead of from alert budgets or label estimates.
- **Training a "normal" model on data full of anomalies** (for novelty detection) without cleaning.
- **No feedback loop** — investigator outcomes are the most valuable labels you'll get.
- **Ignoring drift** — yesterday's anomalies are today's normal (and vice versa).

## [summary] Key takeaways

- Anomalies can be point, contextual or collective; detection can be unsupervised, novelty-based or supervised.
- Detector families: statistical, distance, density (LOF), isolation (Isolation Forest), boundary (One-Class SVM), reconstruction (PCA, autoencoders).
- Thresholds come from alert budgets and costs; evaluate with precision@k, recall@k and PR-AUC.
- Feature engineering, context, feedback loops and drift monitoring matter more than the specific algorithm.
