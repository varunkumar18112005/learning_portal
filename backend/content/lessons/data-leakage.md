---
slug: data-leakage
summary: Data leakage is when information unavailable at prediction time sneaks into training or evaluation, producing models that look excellent offline and fail in production. Learn the main forms — target leakage, train-test contamination, temporal and group leakage, preprocessing leakage — how to detect them, and how to design pipelines that prevent them.
difficulty: intermediate
minutes: 40
prerequisites: [train-val-test, data-preprocessing]
visualizations: []
next: polynomial-regression
tags: [data leakage, target leakage, train test contamination, temporal leakage, group leakage, point in time correctness, benchmark contamination]
practice:
  - q: "A model predicting hospital readmission uses the feature 'number of follow-up appointments scheduled in the 30 days after discharge'. Is this a problem?"
    solution: "Yes — target leakage. Follow-ups after discharge are unknown at prediction time (discharge) and are influenced by whether the patient deteriorates or is readmitted. The feature makes offline metrics excellent but is unusable in production. Use only information available at discharge."
  - q: "Which of these leak? (a) scaling with statistics from the full dataset, (b) using customer_id as a feature with a random row split, (c) a lag-1 sales feature in forecasting, (d) target encoding computed on all training rows including each row's own label."
    solution: "(a) leaks test statistics (preprocessing leakage); (b) leaks identity across splits — the model can memorise customers seen in both sets (group leakage); (c) fine if lag-1 is actually known at forecast time (shifted correctly); (d) leaks the label into the feature (target leakage) — use out-of-fold encoding."
  - q: "Your evaluation shows 0.99 AUC on a problem experts consider hard. List three checks you'd run."
    solution: "1) Single-feature importance: is one feature (or a few) near-perfectly predictive? Investigate how and when it's generated. 2) Timeline audit: are all features available at prediction time, is the split time-aware? 3) Duplicate/group check: are the same entities or near-duplicate rows in train and test? Also verify preprocessing is fitted inside the training folds."
interview:
  - q: "What is data leakage and why is it dangerous?"
    a: "Leakage is when the training or evaluation process uses information that won't be available when the model makes real predictions — future data, the target itself or proxies of it, or test-set information. It inflates offline metrics, so teams ship models that collapse in production, make wrong model choices, and lose trust. It's dangerous because nothing errors: everything looks great until deployment."
  - q: "How do you prevent leakage in an ML pipeline?"
    a: "Define the prediction time for each example and build features only from data before it (point-in-time joins, shifted windows, SCD2 dimensions). Split by time and by entity to mimic deployment. Fit all preprocessing, encoding and feature selection inside training folds via pipelines. Remove target proxies after reviewing every feature's provenance with domain experts. Deduplicate across splits. Check for suspiciously strong features and compare offline metrics with a shadow deployment or recent out-of-time data. For LLM evaluation, guard against benchmark contamination in pretraining data and prompt development."
quiz:
  - kind: mcq
    prompt: "Target leakage is:"
    options: ["Missing labels", "A feature that contains information about the target that wouldn't be available at prediction time", "Class imbalance", "Low variance"]
    answer: 1
    explanation: "e.g. 'refund_issued' when predicting complaints."
  - kind: mcq
    prompt: "Fitting a StandardScaler on all data before splitting causes:"
    options: ["Target leakage", "Train-test contamination through preprocessing statistics", "Concept drift", "Nothing"]
    answer: 1
    explanation: "Usually small, but systematic — and severe for target-aware steps."
  - kind: mcq
    prompt: "The best way to make feature engineering leak-free is to:"
    options: ["Use more features", "Compute features as of each example's prediction time (point-in-time)", "Shuffle rows", "Use bigger models"]
    answer: 1
    explanation: "Only past information."
  - kind: mcq
    prompt: "Benchmark contamination for LLMs means:"
    options: ["The benchmark has typos", "Test questions (or answers) appeared in the model's training data", "The model is too small", "The benchmark is multilingual"]
    answer: 1
    explanation: "Scores then measure memorisation, not ability."
---

## [overview] What is data leakage?

**Data leakage** occurs when information that would **not be available at prediction time** — or information from the evaluation data — is used during training or model selection. The model looks excellent in evaluation and disappoints in production.

Main types:

| Type | What happens | Example |
|---|---|---|
| **Target leakage** | a feature is caused by or derived from the target | `chargeback_filed` predicting fraud; "treatment given" predicting diagnosis |
| **Temporal leakage** | future information used for past predictions | random splits in forecasting; aggregates including future events |
| **Train–test contamination** | test information influences training | duplicates across splits; preprocessing fitted on all data |
| **Group leakage** | same entity in train and test | multiple images per patient split randomly |
| **Preprocessing / selection leakage** | label-aware steps on all data | feature selection or target encoding before CV |
| **Evaluation leakage** | repeatedly tuning on the test set | test set used as validation |
| **Benchmark contamination** (LLMs) | test items in pretraining data or prompt development | inflated benchmark scores |

## [why] Why this matters for AI engineers

- Leakage is **the most common reason for "too good to be true" results** — in industry, Kaggle and published research.
- It produces **silent failures**: no errors, just a model that doesn't work after launch.
- Leakage-free design (point-in-time features, realistic splits, pipelines) is a core engineering skill.
- In LLM work, contamination undermines benchmark comparisons and prompt evaluations.

## [intuition] The intuition

Leakage is a student who saw the answer key before the exam. The score is perfect, and it says nothing about what the student can actually do. The tricky part is that the "answer key" often hides in innocent-looking places: a column filled in after the event, a statistic computed over everything, or the same patient appearing twice.

## [technical] How it works

### The timeline test

For each example, define the **prediction time** $t$. Every feature must be computable from information available strictly before $t$. Ask for every feature: *When is this value created? By whom? Could it be influenced by the outcome?*

Common culprits: status fields updated after the event, "last modified" timestamps, IDs assigned in order of outcome, aggregates over all time, labels' downstream effects (refunds, cancellations, treatments).

### Leak-free data pipelines

- **Point-in-time joins**: join features as of $t$ (SCD2 dimensions, event filtering `event_time < t`).
- **Shifted windows**: rolling features use `shift(1)`.
- **Time-based splits**: train on past, validate/test on future.
- **Grouped splits**: by user, patient, device, document.
- **Pipelines**: all fitted transformations (scaling, imputation, encoding, selection, resampling such as SMOTE) inside cross-validation folds.
- **Deduplication** across splits (exact and near-duplicates).

### Detecting leakage

1. **Too-good metrics** relative to domain expectations or baselines.
2. **Feature importance**: one feature dominating; single-feature AUC near 1.
3. **Provenance review** of top features with domain experts.
4. **Out-of-time validation**: performance on the most recent period drops sharply.
5. **Shadow deployment**: compare live predictions with outcomes before launch.
6. **Adversarial validation**: train a classifier to distinguish train from test rows; if it succeeds easily, the splits differ (possibly leakage or shift).

### LLM-specific leakage

- Evaluation sets copied from public benchmarks likely seen in pretraining.
- Prompt engineering iterated on the test set.
- Few-shot examples overlapping with test items.
- Retrieval corpora containing the evaluation answers.

Mitigate with private, freshly written evaluation sets, n-gram/embedding overlap checks, separate dev and test sets, and version control of eval data.

## [simple] A simple program to start with

Leakage means the model sees something that it will not have in real life.

```python
import pandas as pd

patients = pd.DataFrame({
    "age":            [30, 60, 45, 70],
    "takes_medicine": [0, 1, 0, 1],
    "is_ill":         [0, 1, 0, 1],
})

same = (patients["takes_medicine"] == patients["is_ill"]).mean()
print("Medicine column matches the answer:", same * 100, "%")
```

```output
Medicine column matches the answer: 100.0 %
```

**What it does:** 100% looks wonderful, but it is a trap. People get the medicine **after** the doctor finds the illness. For a new patient this column is still empty, so we must remove it.

## [example] Worked example: three leaks in a churn model

A churn model reports AUC 0.97. Investigation finds:

1. `account_status_reason` includes "closed: customer request" — filled in when the customer churns → **target leakage**, removed.
2. `support_tickets_total` counted tickets over all time, including the cancellation call → **temporal leakage**; replaced with tickets in the 90 days before the prediction date.
3. Monthly snapshots of the same customers were split randomly → **group/temporal leakage**; replaced with a split by customer and by time.

Honest AUC: 0.78 — still useful, and it matched production performance within one point after launch.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
n = 4000
df = pd.DataFrame({"tenure": rng.gamma(2, 10, n), "tickets_90d": rng.poisson(1, n), "spend": rng.lognormal(3, 0.5, n)})
logit = -1.5 - 0.05 * df.tenure + 0.6 * df.tickets_90d
df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
# Target leakage: a field filled in when the customer cancels
df["closure_reason_filled"] = np.where(df.churned == 1, rng.random(n) < 0.9, rng.random(n) < 0.02).astype(int)
# Temporal leakage: ticket count over ALL time, including the cancellation call
df["tickets_all_time"] = df.tickets_90d + df.churned * rng.poisson(2, n)

def auc_for(cols):
    X_tr, X_te, y_tr, y_te = train_test_split(df[cols], df.churned, test_size=0.3, random_state=0, stratify=df.churned)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    return roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])

honest = ["tenure", "tickets_90d", "spend"]
print(f"honest features:                  AUC {auc_for(honest):.3f}")
print(f"+ tickets over all time (temporal): AUC {auc_for(honest + ['tickets_all_time']):.3f}")
print(f"+ closure reason (target leakage):  AUC {auc_for(honest + ['closure_reason_filled']):.3f}")

# Detection: single-feature AUC flags suspicious columns
for col in ["tenure", "tickets_90d", "spend", "tickets_all_time", "closure_reason_filled"]:
    a = roc_auc_score(df.churned, df[col])
    a = max(a, 1 - a)
    print(f"   single-feature AUC {col:22s} {a:.3f}" + ("  <- investigate" if a > 0.85 else ""))

# Selection leakage: choosing features on all data before CV, with pure-noise features
Xn = rng.normal(size=(300, 3000))
yn = rng.integers(0, 2, 300)
leaky_cols = SelectKBest(f_classif, k=15).fit(Xn, yn).get_support()
leaky = cross_val_score(LogisticRegression(max_iter=1000), Xn[:, leaky_cols], yn, cv=5, scoring="roc_auc").mean()
clean = cross_val_score(make_pipeline(SelectKBest(f_classif, k=15), LogisticRegression(max_iter=1000)), Xn, yn, cv=5, scoring="roc_auc").mean()
print(f"\nnoise data: selection outside CV AUC {leaky:.3f} | inside pipeline AUC {clean:.3f} (truth 0.5)")

# Adversarial validation: can a model tell training rows from test rows?
old = pd.DataFrame({"amount": rng.lognormal(3, 0.5, 2000), "hour": rng.integers(0, 24, 2000)})
new = pd.DataFrame({"amount": rng.lognormal(3.4, 0.5, 2000), "hour": rng.integers(0, 24, 2000)})
X_adv = pd.concat([old, new])
y_adv = np.r_[np.zeros(2000), np.ones(2000)]
adv_auc = cross_val_score(LogisticRegression(), X_adv, y_adv, cv=5, scoring="roc_auc").mean()
print(f"adversarial validation AUC {adv_auc:.3f} (0.5 = indistinguishable; higher = splits differ)")
```

## [mistakes] Common mistakes

- **Celebrating "too good" results** instead of investigating them.
- **Random splits for temporal or grouped data.**
- **Fitting preprocessing, encoders, resampling or feature selection on all data.**
- **Features recorded after the outcome** (status fields, follow-ups, refunds).
- **Duplicate or near-duplicate examples** across train and test.
- **Iterating prompts or hyperparameters on the test set.**

## [summary] Key takeaways

- Leakage uses information unavailable at prediction time (or test information) and inflates offline metrics.
- Types: target, temporal, contamination, group, preprocessing/selection, evaluation, benchmark contamination.
- Prevent with point-in-time features, deployment-like splits, pipelines inside CV, deduplication and feature provenance reviews.
- Detect with suspicion of great results, single-feature checks, out-of-time tests and adversarial validation.
