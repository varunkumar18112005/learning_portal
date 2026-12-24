---
slug: train-val-test
summary: Splitting data into training, validation and test sets is how you get an honest estimate of real-world performance. Learn what each split is for, split ratios, stratified, grouped and time-based splits, why the test set must be used once, and how to avoid the subtle ways splits leak information.
difficulty: beginner
minutes: 35
prerequisites: [what-is-ml]
visualizations: []
next: bias-variance
tags: [train test split, validation set, test set, stratified split, group split, time series split, holdout, overfitting the validation set]
practice:
  - q: "You tune 200 hyperparameter configurations on the validation set and report the best validation accuracy as your model's performance. What's wrong?"
    solution: "Choosing the maximum of 200 noisy estimates overfits the validation set: the best score is optimistically biased (selection bias). Report performance on a separate, untouched test set (or use nested cross-validation)."
  - q: "A medical dataset has several scans per patient. How should you split it and why?"
    solution: "Group by patient (GroupShuffleSplit/GroupKFold) so all scans from one patient are in the same split. Otherwise the model can recognise patient-specific features seen in training, inflating test performance compared with new patients."
  - q: "For a model predicting next week's sales, why is a random split wrong and what should you do?"
    solution: "A random split lets the model train on data from after the test period (future information) and on neighbouring days that are highly correlated, overestimating performance. Use a time-based split: train on the past, validate and test on later periods (and rolling/expanding-window validation)."
interview:
  - q: "What is the purpose of each of the train, validation and test sets?"
    a: "Training set: fit model parameters. Validation set: compare models, select features and tune hyperparameters, decide early stopping and thresholds — any decision made by looking at results. Test set: a final, unbiased estimate of performance on unseen data, used once after all decisions are made. If you use the test set to make decisions, it effectively becomes a validation set and you lose your unbiased estimate."
  - q: "How large should the validation and test sets be?"
    a: "Large enough that the metric's uncertainty is small relative to the differences you care about. For accuracy p on n examples, the standard error is about sqrt(p(1−p)/n): 1,000 examples at 90% accuracy give ±1.9% (95% CI), 10,000 give ±0.6%. With small datasets use cross-validation instead of a single small validation set; with millions of examples, 1–2% each may suffice. Rare classes need enough positives, not just enough rows."
quiz:
  - kind: mcq
    prompt: "Hyperparameters should be chosen using:"
    options: ["The test set", "The validation set (or cross-validation on training data)", "The training loss", "Random choice"]
    answer: 1
    explanation: "Keep the test set for the final estimate."
  - kind: mcq
    prompt: "Stratified splitting ensures:"
    options: ["Equal sizes", "Each split has (approximately) the same class proportions", "Time order is preserved", "No duplicates"]
    answer: 1
    explanation: "Important for imbalanced classes."
  - kind: numeric
    prompt: "Accuracy is 0.90 on a test set of 900 examples. What is the approximate standard error? (3 decimals)"
    answer: 0.01
    tolerance: 0.001
    explanation: "sqrt(0.9·0.1/900) = 0.01."
  - kind: mcq
    prompt: "For a fraud model deployed on future transactions, the most realistic test set is:"
    options: ["A random 20% of all transactions", "The most recent period, after the training period", "The oldest transactions", "Training data"]
    answer: 1
    explanation: "Mimic deployment: train on the past, test on the future."
---

## [overview] What are train, validation and test sets?

To estimate how a model will perform on **new** data, we hold some data out:

| Split | Used for | Touch how often |
|---|---|---|
| **Training** | fitting parameters (weights, splits) | constantly |
| **Validation** (dev) | model selection, hyperparameters, features, early stopping, thresholds | many times |
| **Test** (holdout) | final, unbiased performance estimate | **once**, at the end |

Typical ratios: 70/15/15 or 80/10/10 for moderate data; 98/1/1 for millions of examples; **cross-validation** instead of a fixed validation set for small data.

## [why] Why this matters for AI engineers

- **Every metric you report is only as honest as your split.** Wrong splits are the most common reason "95% accurate" models fail in production.
- The split must **mimic deployment**: new users, future time periods, new hospitals, new documents.
- **LLM evaluation sets** follow the same logic: a fixed, versioned, uncontaminated test set; separate dev sets for prompt iteration.
- Decisions about release go/no-go are made on test results.

## [intuition] The intuition

Training is studying with practice questions. Validation is the mock exams you take to decide how to study (which textbook, how many hours). The test is the real exam — taken once. If you peek at the real exam and adjust your studying, your score no longer tells anyone how well you'd do on a new exam.

## [technical] How it works

### Basic split

```pysnippet
from sklearn.model_selection import train_test_split
X_trval, X_test, y_trval, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_trval, y_trval, test_size=0.15 / 0.85, stratify=y_trval, random_state=42)
```

### Choosing the split strategy

| Data situation | Split | sklearn |
|---|---|---|
| i.i.d. rows, balanced | random | `train_test_split` |
| imbalanced classes | stratified | `stratify=y`, `StratifiedKFold` |
| multiple rows per entity (user, patient, document) | grouped | `GroupShuffleSplit`, `GroupKFold` |
| time-ordered, forecasting, any drift | time-based (train past → test future) | `TimeSeriesSplit`, manual cut-off |
| deployment to new locations/domains | split by location/domain | grouped by site |
| near-duplicate content (web text, images) | deduplicate across splits first | hashing / embeddings |

Combine as needed: e.g. time-based **and** grouped (new users in a future period).

### How much data in each?

The validation/test sets must be large enough for precise metrics. For a proportion metric, standard error $\approx \sqrt{p(1-p)/n}$; a 95% interval is about ±2 SE. Ensure enough **positives** for rare classes.

### Overfitting the validation set

Every decision based on validation scores leaks a bit of information. Many experiments → the best validation score is optimistic. Remedies: a final untouched test set, nested cross-validation, limiting the number of comparisons, and refreshing validation data periodically.

### After model selection

Common practice: retrain the chosen configuration on train + validation, then evaluate once on test. Or keep the trained model as is; either way, don't iterate on test results.

### Preprocessing and splits

Fit scalers, imputers, encoders and feature selection on training data only; apply to validation and test (pipelines do this automatically).

## [simple] A simple program to start with

Keep some data hidden, so that you can test the model fairly.

```python
from sklearn.model_selection import train_test_split

data = list(range(1, 11))

train, rest = train_test_split(data, test_size=0.4, random_state=0)
validation, test = train_test_split(rest, test_size=0.5, random_state=0)

print("Learn from:", train)
print("Choose settings with:", validation)
print("Final exam:", test)
```

```output
Learn from: [2, 7, 8, 4, 1, 6]
Choose settings with: [9, 3]
Final exam: [5, 10]
```

**What it does:** It is like school: you study with the exercises (train), practise with a mock test (validation) and then take the real exam (test). You must not see the exam questions before.

## [example] Worked example: three ways to split the same data

A churn dataset: 50,000 rows, one row per customer-month, 10,000 customers, two years.

1. **Random row split**: same customer's months appear in train and test; future months train the model. Test AUC 0.91.
2. **Grouped by customer**: test customers unseen. AUC 0.85.
3. **Grouped + time-based** (train on year 1, test on new customers in the last quarter of year 2): AUC 0.81.

Production AUC after launch: 0.80. Only the third split predicted reality; the first overstated performance by 11 points. The code below reproduces the same pattern on simulated data (random split ≈ 0.76, grouped ≈ 0.60).

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, TimeSeriesSplit, train_test_split

rng = np.random.default_rng(0)

# 1,000 customers x 24 monthly snapshots. Each customer has a stable profile (which acts like a
# fingerprint) and an unobserved personal churn propensity; the effect of x0 weakens after month 12.
n_customers, months = 1000, 24
trait = rng.normal(size=(n_customers, 4))
hidden = rng.normal(0, 1.5, n_customers)
rows, groups, t_idx, ys = [], [], [], []
for c in range(n_customers):
    for m in range(months):
        x = trait[c] + rng.normal(0, 0.1, 4)
        w = 1.0 if m < 12 else 0.4
        logit = w * x[0] - 0.5 * x[1] + hidden[c] - 1.0
        rows.append(x)
        groups.append(c)
        t_idx.append(m)
        ys.append(rng.random() < 1 / (1 + np.exp(-logit)))
X, y, groups, t_idx = np.array(rows), np.array(ys, dtype=int), np.array(groups), np.array(t_idx)

def auc(train_idx, test_idx):
    m = RandomForestClassifier(n_estimators=150, min_samples_leaf=3, random_state=0, n_jobs=1).fit(X[train_idx], y[train_idx])
    return roc_auc_score(y[test_idx], m.predict_proba(X[test_idx])[:, 1])

idx = np.arange(len(y))
tr, te = train_test_split(idx, test_size=0.2, random_state=0)
print(f"random row split:        AUC {auc(tr, te):.3f}")
tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(X, y, groups))
print(f"grouped by customer:     AUC {auc(tr, te):.3f}")
test_customers = rng.choice(n_customers, 200, replace=False)
is_test_c = np.isin(groups, test_customers)
tr = idx[(~is_test_c) & (t_idx < 12)]
te = idx[is_test_c & (t_idx >= 18)]
print(f"grouped + future months: AUC {auc(tr, te):.3f}   <- closest to deployment")
print("the random split lets the forest recognise customers it saw in training (their snapshots look alike)")

# Standard errors: how big should a test set be?
for n in [100, 1000, 10_000]:
    se = np.sqrt(0.9 * 0.1 / n)
    print(f"accuracy 0.90 on n={n:6d}: ±{1.96 * se:.3f} (95% CI)")

# Overfitting the validation set: pick the best of many random 'models' on a small validation set
y_val = rng.integers(0, 2, 200)
y_test = rng.integers(0, 2, 200)
val_scores, test_scores = [], []
for _ in range(300):                                 # 300 useless random classifiers
    val_scores.append(np.mean(rng.integers(0, 2, 200) == y_val))
    test_scores.append(np.mean(rng.integers(0, 2, 200) == y_test))
best = int(np.argmax(val_scores))
print(f"\nbest of 300 random models: validation acc {val_scores[best]:.3f}, its test acc {test_scores[best]:.3f} (truth: 0.5)")

# Time-series cross-validation: always train on the past
for fold, (tr, te) in enumerate(TimeSeriesSplit(n_splits=4).split(np.arange(24))):
    print(f"fold {fold}: train months {tr.min()}-{tr.max()}, test months {te.min()}-{te.max()}")
```

## [mistakes] Common mistakes

- **Tuning on the test set** or looking at it repeatedly.
- **Random splits for grouped or time-ordered data.**
- **Preprocessing before splitting** (scalers, imputers, target encoders, feature selection on all data).
- **Tiny validation/test sets** whose noise exceeds the differences being compared.
- **Duplicates or near-duplicates across splits** (common in web text, images and LLM evaluation sets).
- **Changing the test set between model versions**, making comparisons meaningless.

## [summary] Key takeaways

- Train fits parameters; validation guides decisions; test gives a final unbiased estimate — used once.
- The split must mimic deployment: stratified for imbalance, grouped for entities, time-based for temporal data.
- Size evaluation sets for the precision you need; use cross-validation for small data.
- Many decisions on one validation set overfit it — keep a clean test set.
