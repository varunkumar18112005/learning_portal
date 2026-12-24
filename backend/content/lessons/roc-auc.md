---
slug: roc-auc
summary: The ROC curve shows a classifier's true-positive rate against its false-positive rate across every threshold, and AUC summarises it as the probability that a random positive is ranked above a random negative. Learn how to build the curve, interpret AUC, choose thresholds, and when precision-recall curves are the better choice.
difficulty: intermediate
minutes: 40
prerequisites: [classification-metrics]
visualizations: [roc]
next: cross-validation
tags: [roc curve, auc, true positive rate, false positive rate, threshold, precision recall curve, average precision, imbalanced data]
practice:
  - q: "Scores: positives 0.9, 0.7, 0.4; negatives 0.8, 0.3, 0.2. Compute AUC as the fraction of positive–negative pairs ranked correctly."
    solution: "Pairs (3 × 3 = 9). 0.9 beats 0.8, 0.3, 0.2 → 3. 0.7 beats 0.3, 0.2 (not 0.8) → 2. 0.4 beats 0.3, 0.2 → 2. Correct = 7 of 9 → AUC = 0.778."
  - q: "At threshold 0.5, a model has TP = 80, FN = 20, FP = 90, TN = 9810. Compute TPR, FPR and precision. What does this say about ROC vs PR analysis?"
    solution: "TPR = 80/100 = 0.80. FPR = 90/9900 = 0.009. Precision = 80/170 = 0.47. The ROC point (0.009, 0.80) looks excellent, but less than half of alerts are true positives — with heavy imbalance, FPR hides large numbers of false positives, so precision-recall curves are more informative."
  - q: "Model A has AUC 0.85, model B AUC 0.83. B has higher recall at FPR = 1%, which is where you'll operate. Which do you choose?"
    solution: "Model B — AUC averages over all thresholds, including irrelevant operating regions. Compare models on the part of the curve you'll use (partial AUC, TPR at fixed FPR, precision at the operating recall) and confirm the difference is statistically meaningful."
interview:
  - q: "What does AUC mean intuitively, and what are its limitations?"
    a: "AUC is the probability that the classifier scores a randomly chosen positive higher than a randomly chosen negative (equivalent to the normalised Mann–Whitney U statistic). 0.5 is random ranking, 1.0 perfect. It's threshold-independent and insensitive to class balance. Limitations: it measures ranking only, not calibration; it averages over thresholds you'll never use; with heavy imbalance it can look high while precision is poor; and two models with equal AUC can behave very differently at the operating point."
  - q: "When would you use a precision-recall curve instead of ROC?"
    a: "When positives are rare and you care about the quality of positive predictions — fraud, disease screening, retrieval, alerts. PR curves plot precision vs recall; the baseline precision equals the positive rate, so improvements on rare classes are visible, whereas ROC's FPR denominator is dominated by the huge negative class and hides many false positives. Summarise with average precision (PR-AUC) and report precision at the operating recall or precision@k."
quiz:
  - kind: mcq
    prompt: "The ROC curve plots:"
    options: ["Precision vs recall", "True-positive rate vs false-positive rate", "Accuracy vs threshold", "Loss vs epochs"]
    answer: 1
    explanation: "One point per threshold."
  - kind: numeric
    prompt: "What AUC does a random classifier have?"
    answer: 0.5
    tolerance: 0
    explanation: "The diagonal."
  - kind: mcq
    prompt: "AUC is unchanged if you:"
    options: ["Apply any strictly increasing transformation to the scores", "Change the labels", "Reverse the scores", "Remove all positives"]
    answer: 0
    explanation: "It only depends on the ranking."
  - kind: mcq
    prompt: "For a fraud model with 0.1% positives, the more informative curve is usually:"
    options: ["ROC", "Precision-recall", "Calibration only", "Learning curve"]
    answer: 1
    explanation: "Precision exposes the false-positive burden."
  - kind: numeric
    prompt: "TP = 30, FN = 10, FP = 60, TN = 900. What is the FPR? (3 decimals)"
    answer: 0.0625
    tolerance: 0.0005
    explanation: "60 / (60 + 900)."
---

## [overview] What are the ROC curve and AUC?

A classifier outputs a **score** (probability); a **threshold** turns it into a decision. Each threshold gives:

- **True-positive rate** (TPR, recall, sensitivity) $= \frac{TP}{TP + FN}$
- **False-positive rate** (FPR) $= \frac{FP}{FP + TN} = 1 -$ specificity

The **ROC curve** plots TPR (y) vs FPR (x) as the threshold moves from high to low — from (0, 0) (predict nothing positive) to (1, 1) (predict everything positive).

**AUC** (area under the ROC curve):

- 1.0 — perfect ranking; 0.5 — random; < 0.5 — worse than random (scores inverted).
- **Probabilistic meaning**: $\text{AUC} = P(\text{score}(x^+) > \text{score}(x^-))$ for a random positive and random negative (ties count ½).

## [why] Why this matters for AI engineers

- AUC is the standard **threshold-free** metric for comparing ranking quality of classifiers (credit, fraud, churn, CTR, medical tests).
- The ROC/PR curves are how you **choose an operating threshold** that balances catches vs false alarms.
- Knowing when ROC-AUC **misleads** (heavy imbalance, irrelevant regions) prevents shipping models that drown teams in false positives.
- Ranking metrics also evaluate **retrieval and reranking** in RAG systems.

## [intuition] The intuition

Line up all cases from highest to lowest score. A perfect model puts every positive ahead of every negative. AUC asks: if I pick one positive and one negative at random, how often is the positive ahead? The ROC curve walks down the line: each positive moves you up, each negative moves you right. A good model climbs steeply before moving right.

## [technical] How it works

### Building the curve

1. Sort examples by score descending.
2. For each threshold (between distinct scores), compute TPR and FPR.
3. Connect the points; area via the trapezoidal rule.

Equivalent AUC calculation: count correctly ordered positive–negative pairs (Mann–Whitney U): $\text{AUC} = \frac{U}{n_+ n_-}$.

### Choosing a threshold

- **Youden's J**: maximise TPR − FPR.
- **Cost-based**: minimise $C_{FP} \cdot FP + C_{FN} \cdot FN$ — depends on class balance and business costs.
- **Constraint-based**: maximise TPR subject to FPR ≤ 1% (or precision ≥ 90%), or alert budget (top k).
- Choose thresholds on validation data, then report test performance at that fixed threshold.

### Precision-recall curve

Plots precision vs recall; baseline precision = positive rate. **Average precision** (AP, PR-AUC) summarises it. With rare positives, PR curves reveal differences ROC hides.

| | ROC-AUC | PR-AUC |
|---|---|---|
| baseline | 0.5 | positive rate (e.g. 0.001) |
| sensitivity to imbalance | low | high |
| focus | overall ranking | quality of top-ranked positives |
| use | balanced-ish problems, general ranking | rare positives, alerts, retrieval |

### Properties and caveats

- **Ranking only**: AUC is invariant to monotonic score transformations — it says nothing about calibration.
- **Partial AUC** / TPR at fixed FPR focuses on relevant operating regions.
- **Uncertainty**: compute confidence intervals (bootstrap, DeLong) before declaring a winner.
- **Multi-class**: one-vs-rest or one-vs-one averaging (macro/weighted).

## [simple] A simple program to start with

AUC asks: does the model give a higher score to the ill person than to the healthy one?

```python
ill = [0.9, 0.8, 0.4]
healthy = [0.5, 0.3, 0.1]

good_pairs = 0
for a in ill:
    for b in healthy:
        if a > b:
            good_pairs = good_pairs + 1

print("Good pairs:", good_pairs, "of", len(ill) * len(healthy))
print("AUC:", round(good_pairs / (len(ill) * len(healthy)), 2))
```

```output
Good pairs: 8 of 9
AUC: 0.89
```

**What it does:** We compare every ill person with every healthy person. An AUC of 1 is perfect. 0.5 is the same as guessing.

## [example] Worked example: ROC by hand

Scores and labels (sorted): 0.9 (+), 0.8 (−), 0.7 (+), 0.4 (+), 0.3 (−), 0.2 (−). 3 positives, 3 negatives.

| Threshold ≥ | Predicted + | TP | FP | TPR | FPR |
|---|---|---|---|---|---|
| ∞ | none | 0 | 0 | 0 | 0 |
| 0.9 | 0.9 | 1 | 0 | 0.33 | 0 |
| 0.8 | +0.8 | 1 | 1 | 0.33 | 0.33 |
| 0.7 | +0.7 | 2 | 1 | 0.67 | 0.33 |
| 0.4 | +0.4 | 3 | 1 | 1.0 | 0.33 |
| 0.3 | +0.3 | 3 | 2 | 1.0 | 0.67 |
| 0.2 | all | 3 | 3 | 1.0 | 1.0 |

Area: from FPR 0 to 0.33 the curve is at TPR 0.33 → 0.111; from 0.33 to 1.0 at TPR 1.0 → 0.667. **AUC = 0.778** = 7/9 correctly ordered pairs.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

# Worked example: AUC three ways
scores = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2])
labels = np.array([1, 0, 1, 1, 0, 0])
pos, neg = scores[labels == 1], scores[labels == 0]
pairs = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
fpr, tpr, thr = roc_curve(labels, scores)
print("ROC points (FPR, TPR):", list(zip(fpr.round(2).tolist(), tpr.round(2).tolist())))
print(f"AUC: pairwise {pairs:.3f} | trapezoid {auc(fpr, tpr):.3f} | sklearn {roc_auc_score(labels, scores):.3f}")
print(f"AUC after squaring scores (monotonic transform): {roc_auc_score(labels, scores ** 2):.3f}")

# Imbalanced problem: ROC-AUC looks great, precision tells the real story
X, y = make_classification(n_samples=60_000, n_features=20, n_informative=6, weights=[0.995], flip_y=0.001, class_sep=1.0, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, stratify=y, random_state=0)
p = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print(f"\npositive rate {y_te.mean():.3%}; ROC-AUC {roc_auc_score(y_te, p):.3f}; PR-AUC (average precision) {average_precision_score(y_te, p):.3f}")

fpr, tpr, thr = roc_curve(y_te, p)
for target_fpr in [0.001, 0.01, 0.05]:
    i = np.searchsorted(fpr, target_fpr, side="right") - 1
    t = thr[i]
    tn, fp, fn, tp = confusion_matrix(y_te, p >= t).ravel()
    print(f"FPR ≤ {target_fpr:<5}: threshold {t:.3f}, TPR {tp / (tp + fn):.2f}, precision {tp / max(tp + fp, 1):.2f}, false alarms {fp}")

# Threshold choice: Youden's J vs cost-based
j = tpr - fpr
youden_t = thr[np.argmax(j)]
cost_fp, cost_fn = 5, 200
costs = [(cost_fp * np.sum((p >= t) & (y_te == 0)) + cost_fn * np.sum((p < t) & (y_te == 1)), t) for t in np.linspace(0.01, 0.9, 90)]
best_cost, cost_t = min(costs)
print(f"\nYouden threshold {youden_t:.3f}; cost-optimal threshold (FP=$5, FN=$200) {cost_t:.2f} with total cost ${best_cost:,}")

# Equal AUC, different behaviour where it matters
rng = np.random.default_rng(0)
n = 20_000
yy = rng.random(n) < 0.1
a = np.where(yy, rng.normal(1.2, 1, n), rng.normal(0, 1, n))                    # good everywhere
b = np.where(yy, np.where(rng.random(n) < 0.3, rng.normal(4, 0.3, n), rng.normal(0.6, 1, n)), rng.normal(0, 1, n))  # great at the top only
for name, s in [("model A", a), ("model B", b)]:
    f, t, _ = roc_curve(yy, s)
    print(f"{name}: AUC {roc_auc_score(yy, s):.3f}, TPR at FPR=1% {t[np.searchsorted(f, 0.01, side='right') - 1]:.2f}")

# Bootstrap confidence interval for AUC
boot = []
for _ in range(200):
    idx = rng.integers(0, len(y_te), len(y_te))
    if y_te[idx].sum() > 0:
        boot.append(roc_auc_score(y_te[idx], p[idx]))
print(f"\ntest AUC 95% bootstrap CI: [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]")
```

## [mistakes] Common mistakes

- **Reporting ROC-AUC alone for rare-event problems** — add PR-AUC and precision at the operating point.
- **Treating AUC as calibration** — a model can rank perfectly with terrible probabilities.
- **Choosing thresholds on the test set.**
- **Comparing AUCs without confidence intervals** on small test sets.
- **Using the default 0.5 threshold** regardless of costs and class balance.
- **Computing AUC on hard predictions** (0/1) instead of scores.

## [summary] Key takeaways

- ROC plots TPR vs FPR over thresholds; AUC = probability a random positive outranks a random negative.
- AUC is threshold-free and ranking-only: insensitive to calibration and monotonic transforms.
- With rare positives, use precision-recall curves, average precision and precision at the operating recall.
- Choose thresholds on validation data from costs or constraints, and quantify uncertainty.
