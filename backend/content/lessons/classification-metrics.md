---
slug: classification-metrics
summary: Accuracy, precision, recall and F1 — all derived from the confusion matrix — measure different kinds of classification errors; choosing the right one depends on class balance and the cost of each mistake.
difficulty: beginner
minutes: 50
prerequisites: [logistic-regression, bayes-theorem]
visualizations: [roc]
next: roc-auc
tags: [evaluation, confusion matrix, precision, recall, F1, accuracy, imbalanced data, threshold]
practice:
  - q: "A cancer screening test on 1,000 patients: TP = 40, FN = 10, FP = 90, TN = 860. Compute accuracy, precision, recall, specificity and F1."
    solution: "Accuracy = 900/1000 = 0.90. Precision = 40/130 = 0.308. Recall = 40/50 = 0.80. Specificity = 860/950 = 0.905. F1 = 2·0.308·0.8/(1.108) = 0.444."
  - q: "A model predicts 'not fraud' for every transaction in a dataset with 0.3% fraud. What are its accuracy, recall and precision?"
    solution: "Accuracy = 99.7%. Recall = 0/positives = 0. Precision is undefined (no positive predictions; scikit-learn reports 0 with zero_division=0). High accuracy, useless model."
  - q: "Compute macro-F1 and micro-F1 for 3 classes with per-class (TP, FP, FN): A (50, 10, 5), B (10, 5, 20), C (5, 2, 3)."
    solution: "Per class F1 = 2TP/(2TP+FP+FN): A 100/115 = 0.870, B 20/45 = 0.444, C 10/15 = 0.667. Macro = 0.660. Micro: TP = 65, FP = 17, FN = 28 → 130/(130+45) = 0.743. Micro is pulled toward the big class A."
  - q: "Missing a fraud costs $500 and a false alarm costs $5. At which predicted fraud probability should you flag a transaction?"
    solution: "Flag when expected cost of not flagging > cost of flagging: p·500 > (1−p)·5 → p > 5/505 ≈ 0.0099. Flag anything above ~1% probability (assuming calibrated probabilities)."
interview:
  - q: "When would you optimise for precision vs recall?"
    a: "Precision when false positives are expensive: spam filtering (losing a real email), recommending risky actions, auto-blocking users. Recall when false negatives are expensive: cancer screening, fraud detection with cheap review, safety-critical defect detection. In practice you pick a threshold that meets a constraint on one (e.g. precision ≥ 95%) and maximise the other, ideally with an explicit cost model."
  - q: "Why is F1 the harmonic mean rather than the arithmetic mean?"
    a: "The harmonic mean is dominated by the smaller value: precision 1.0 and recall 0.01 gives an arithmetic mean of 0.505 but F1 ≈ 0.02. F1 is only high when both are high, so a classifier can't look good by sacrificing one entirely. Fβ weights recall β times as much as precision."
  - q: "Macro vs micro vs weighted averaging?"
    a: "Macro averages per-class metrics equally — it highlights performance on rare classes. Micro pools all TP/FP/FN — it equals accuracy for single-label multi-class problems and is dominated by frequent classes. Weighted averages per-class metrics by support. Report macro when minority classes matter."
  - q: "Your precision is high in offline evaluation but users complain about false alarms in production. Why?"
    a: "Precision depends on the base rate: if the positive rate in production is lower than in the (possibly balanced or older) test set, the same classifier yields more false positives per true positive. Also possible: distribution shift, a threshold tuned on different data, or label leakage offline. Re-evaluate on recent production-like data and recalibrate the threshold."
quiz:
  - kind: numeric
    prompt: "TP = 30, FP = 10, FN = 20. What is precision?"
    answer: 0.75
    tolerance: 0.001
    explanation: "30 / (30 + 10)."
  - kind: numeric
    prompt: "Same numbers (TP 30, FP 10, FN 20). What is recall?"
    answer: 0.6
    tolerance: 0.001
    explanation: "30 / (30 + 20)."
  - kind: numeric
    prompt: "Precision 0.75, recall 0.6. F1 (3 decimals)?"
    answer: 0.667
    tolerance: 0.002
    explanation: "2·0.75·0.6/1.35 = 0.667."
  - kind: mcq
    prompt: "Raising the decision threshold of a classifier usually:"
    options: ["Raises recall and lowers precision", "Raises precision and lowers recall", "Raises both", "Changes neither"]
    answer: 1
    explanation: "Fewer, more confident positive predictions → fewer false positives, more false negatives."
  - kind: mcq
    prompt: "For a disease affecting 0.5% of people, which metric is least informative on its own?"
    options: ["Recall", "Precision", "Accuracy", "F1"]
    answer: 2
    explanation: "Predicting 'healthy' for everyone gives 99.5% accuracy."
  - kind: mcq
    prompt: "Specificity is:"
    options: ["TP/(TP+FN)", "TN/(TN+FP)", "TP/(TP+FP)", "TN/(TN+FN)"]
    answer: 1
    explanation: "The true negative rate — recall of the negative class."
---

## [overview] Concept overview

A classifier can be wrong in two different ways: it can raise a **false alarm** (false positive) or **miss** a real case (false negative). Almost every classification metric is a ratio built from four counts in the **confusion matrix**:

|  | Predicted positive | Predicted negative |
|---|---|---|
| **Actually positive** | True Positive (TP) | False Negative (FN) |
| **Actually negative** | False Positive (FP) | True Negative (TN) |

- **Accuracy** = (TP + TN) / all
- **Precision** = TP / (TP + FP) — of the alarms, how many were real?
- **Recall** (sensitivity, TPR) = TP / (TP + FN) — of the real cases, how many did we catch?
- **F1** = harmonic mean of precision and recall.

## [problem] What problem does it solve?

A single number like "95% accurate" can hide a useless model. If 95% of emails are legitimate, a model that never flags spam is 95% accurate. Real decisions depend on **which** mistakes happen and **what they cost**. These metrics separate the error types so you can choose models and thresholds that match the business problem.

## [why] Why should an AI Engineer learn it?

- Choosing the wrong metric is one of the most common causes of models that look great offline and fail in production.
- Every model review, A/B test and interview involves defending a metric choice.
- Threshold tuning, class imbalance, calibration and cost-sensitive decisions all build on these definitions.
- LLM evaluations (classification by judges, guardrail classifiers, retrieval relevance) use the same metrics.

## [easy] Easy explanation

Imagine a metal detector at an airport.

- **Precision**: when it beeps, how often is there really something dangerous? Low precision = lots of annoying false beeps.
- **Recall**: of all the dangerous items that passed through, how many made it beep? Low recall = dangerous items slip through.
- Turn the sensitivity **up** → it beeps more → catches more (recall ↑) but more false beeps (precision ↓). Turn it **down** → the opposite.

**F1** gives one score that is only good if both are good.

## [simple] A simple program to start with

Accuracy is not enough. Precision and recall show which kind of mistakes you make.

```python
real    = ["spam", "spam", "spam", "ok", "ok", "ok"]
guessed = ["spam", "spam", "ok",   "spam", "ok", "ok"]

pairs = list(zip(real, guessed))
correct = sum(r == g for r, g in pairs)
caught = pairs.count(("spam", "spam"))

print("Accuracy:", round(correct / len(real), 2))
print("Precision:", round(caught / guessed.count("spam"), 2))
print("Recall:", round(caught / real.count("spam"), 2))
```

```output
Accuracy: 0.67
Precision: 0.67
Recall: 0.67
```

**What it does:**

- **Precision**: when it says "spam", how often is it right? 2 of 3.
- **Recall**: of all the real spam, how much did it catch? 2 of 3.

## [analogy] Real-world analogy

A fishing net. **Recall** is the share of fish in the lake you caught. **Precision** is the share of your catch that is actually fish (not boots and weeds). A huge net with tiny holes catches every fish (high recall) and lots of junk (low precision). A spear catches only fish (high precision) but very few of them (low recall).

## [technical] Detailed technical explanation

**Core metrics**

| Metric | Formula | Question answered |
|---|---|---|
| Accuracy | $\frac{TP+TN}{TP+TN+FP+FN}$ | How often is the prediction right? |
| Precision (PPV) | $\frac{TP}{TP+FP}$ | When we predict positive, how often are we right? |
| Recall / Sensitivity / TPR | $\frac{TP}{TP+FN}$ | What fraction of positives do we catch? |
| Specificity / TNR | $\frac{TN}{TN+FP}$ | What fraction of negatives do we correctly clear? |
| False positive rate | $\frac{FP}{FP+TN} = 1 - \text{specificity}$ | How many negatives raise false alarms? |
| F1 | $\frac{2PR}{P+R} = \frac{2TP}{2TP+FP+FN}$ | Balance of precision and recall |
| $F_\beta$ | $\frac{(1+\beta^2)PR}{\beta^2P+R}$ | Recall weighted β times as much |

**Thresholds.** Probabilistic classifiers output scores; the confusion matrix depends on the threshold $t$. As $t$ increases, predicted positives shrink: precision tends to rise, recall falls. Precision–recall curves and ROC curves (next lesson) summarise all thresholds.

**Base-rate dependence.** Recall and specificity are properties of the classifier conditional on the true class, so they don't depend on prevalence. **Precision does**: by Bayes' rule,
$$\text{precision} = \frac{\text{TPR}\cdot\pi}{\text{TPR}\cdot\pi + \text{FPR}\cdot(1-\pi)}$$
where $\pi$ is the positive rate. With rare positives, even a small FPR destroys precision.

**Multi-class.** Compute per-class precision/recall one-vs-rest, then average:
- *macro*: unweighted mean across classes (each class equally important),
- *weighted*: mean weighted by class frequency,
- *micro*: pool counts across classes (equals accuracy for single-label problems).

**Choosing a metric — decision guide**
- Balanced classes, symmetric costs → accuracy is fine.
- Rare positives, you care about catching them → recall at acceptable precision, PR-AUC.
- False positives are costly → precision at a minimum recall.
- Need one number for model selection → F1 / Fβ, or better, **expected cost** with real costs.
- Ranking quality regardless of threshold → ROC-AUC (or PR-AUC under heavy imbalance).

## [math] Mathematical explanation

**Expected-cost decision rule.** If a false negative costs $c_{FN}$ and a false positive costs $c_{FP}$, and the model outputs a calibrated probability $p$, predict positive when the expected cost of saying "negative" exceeds that of saying "positive":
$$p\cdot c_{FN} > (1-p)\cdot c_{FP} \iff p > t^* = \frac{c_{FP}}{c_{FP} + c_{FN}}.$$
Equal costs give $t^* = 0.5$; expensive misses push the threshold down.

**F1 as a harmonic mean:**
$$F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}}$$
The harmonic mean is at most the geometric mean, which is at most the arithmetic mean, with equality only when $P = R$.

## [derivation] Step-by-step derivation

**Precision in terms of prevalence (why precision collapses for rare events).**

1. Precision is $P(\text{actual}+ \mid \text{pred}+)$.
2. Bayes: $P(\text{actual}+\mid\text{pred}+) = \frac{P(\text{pred}+\mid\text{actual}+)P(\text{actual}+)}{P(\text{pred}+)}$.
3. $P(\text{pred}+\mid\text{actual}+) = \text{TPR}$, $P(\text{actual}+) = \pi$.
4. $P(\text{pred}+) = \text{TPR}\cdot\pi + \text{FPR}\cdot(1-\pi)$ (law of total probability).
5. Therefore $\text{precision} = \frac{\text{TPR}\,\pi}{\text{TPR}\,\pi + \text{FPR}(1-\pi)}$.

Example: TPR = 0.9, FPR = 0.05. At $\pi = 50\%$: precision = 0.45/(0.45 + 0.025) = 0.947. At $\pi = 1\%$: 0.009/(0.009 + 0.0495) = **0.154**. Same classifier, very different precision.

## [example] Solved numerical example

A fraud model is scored on 10,000 transactions with 100 frauds. At threshold 0.5:

|  | Pred fraud | Pred legit |
|---|---|---|
| Fraud | 70 | 30 |
| Legit | 130 | 9,770 |

- Accuracy = (70 + 9,770)/10,000 = **98.4%** (the all-legit model scores 99.0% — accuracy misleads!)
- Precision = 70/200 = **0.35**; recall = 70/100 = **0.70**; F1 = 2·0.35·0.7/1.05 = **0.467**
- Specificity = 9,770/9,900 = 0.987

Costs: a missed fraud costs \$400, a review costs \$4. Cost at t = 0.5: 30·400 + 130·4 = \$12,520 (+ 70 reviews of true fraud, 280 — total \$12,800).

Lowering to t = 0.2 gives TP = 88, FN = 12, FP = 600: cost = 12·400 + (600 + 88)·4 = 4,800 + 2,752 = **\$7,552** — a much better operating point, despite precision dropping to 0.128. The cost-optimal threshold here is $4/404 ≈ 0.01$ if probabilities are calibrated.

## [visual] Graphical representation

Draw a histogram of predicted scores for negatives (large hump near 0) and positives (smaller hump near 1) on the same axis. A vertical threshold line splits each hump: the positive mass to the right is TP, to the left FN; the negative mass to the right is FP, to the left TN. Sliding the line trades FP against FN.

## [simulation] Interactive simulation

Move the threshold over the score distributions and watch the confusion matrix, precision, recall, F1 and the point on the ROC curve update together. Change class balance to see precision fall while recall and specificity stay the same.

::viz[roc]

## [python_full] Full program (longer)

Compute every metric from scratch, compare with scikit-learn, and find the cost-optimal threshold:

```python
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

rng = np.random.default_rng(0)
n = 5000
y = (rng.random(n) < 0.05).astype(int)                     # 5% positives
scores = np.clip(rng.normal(0.25 + 0.45 * y, 0.15), 0, 1)  # positives score higher on average

def metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, acc=round((tp + tn) / len(y), 4), precision=round(p, 4), recall=round(r, 4), f1=round(f1, 4))

pred = (scores >= 0.5).astype(int)
print("from scratch:", metrics(y, pred))
print("sklearn     :", dict(precision=round(precision_score(y, pred), 4), recall=round(recall_score(y, pred), 4), f1=round(f1_score(y, pred), 4)))
print("confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y, pred))

# Threshold sweep with a cost model: missed positive = 50, false alarm = 1
best = min(((t, 50 * metrics(y, (scores >= t).astype(int))["fn"] + metrics(y, (scores >= t).astype(int))["fp"]) for t in np.linspace(0.05, 0.95, 91)), key=lambda x: x[1])
print(f"cost-optimal threshold ≈ {best[0]:.2f} with total cost {best[1]}")
print("metrics there:", metrics(y, (scores >= best[0]).astype(int)))
```

## [walkthrough] Code walkthrough

- The synthetic data has 5% positives whose scores are shifted up — a realistic imperfect classifier.
- `metrics` builds the four confusion-matrix counts with boolean masks and guards zero denominators.
- scikit-learn's `confusion_matrix` orders rows/columns by label: `[[TN, FP], [FN, TP]]` for labels (0, 1) — a frequent source of confusion.
- The threshold sweep evaluates total cost (50 per miss, 1 per false alarm) over 91 thresholds and picks the cheapest. Because misses are expensive, the optimum is far below 0.5 and recall rises at the expense of precision.
- In production, choose the threshold on a **validation** set and confirm it on the test set.

## [usecase] Practical AI application

- **Fraud/abuse detection**: maximise recall within a fixed review budget (precision@k).
- **Medical screening**: high recall (sensitivity) first, then confirmatory tests improve precision.
- **Content moderation**: per-policy precision/recall with different thresholds for auto-removal vs human review.
- **Search & recommendation**: precision@k and recall@k of retrieved items; RAG retrieval evaluation.
- **LLM guardrails**: jailbreak/PII classifiers evaluated by precision (don't block good users) and recall (catch attacks).

## [mistakes] Common mistakes

- Reporting **accuracy on imbalanced data**.
- Comparing precision across datasets with **different base rates**.
- Tuning the threshold on the **test set**.
- Using **macro** vs **micro** averages without saying which.
- Forgetting that `predict()` uses a 0.5 threshold implicitly.
- Optimising F1 when the business has **asymmetric costs** — use expected cost.
- Ignoring **per-segment** metrics (a good average can hide a failing subgroup).

## [summary] Summary and revision notes

- Confusion matrix: TP, FP, FN, TN.
- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2PR/(P+R); specificity = TN/(TN+FP).
- Threshold ↑ → precision ↑, recall ↓ (typically).
- Precision depends on prevalence; recall and specificity don't.
- Cost-optimal threshold: $t^* = c_{FP}/(c_{FP}+c_{FN})$ for calibrated probabilities.
- Multi-class: macro (classes equal), micro (pooled), weighted (by support).

## [research] Research-level notes

- **PR vs ROC:** for imbalanced data, PR curves are more informative; ROC dominance implies PR dominance and vice versa (Davis & Goadrich, 2006). Interpolating PR curves linearly is incorrect.
- **F1 pitfalls:** F1 ignores TN and is not a proper scoring rule; the F1-optimal threshold is half the optimal F1 value for calibrated classifiers (Lipton et al., 2014).
- **Matthews correlation coefficient** uses all four cells and is robust to imbalance (Chicco & Jurman, 2020).
- **Cost-sensitive learning:** Elkan (2001) showed how to set thresholds and rebalance training under known costs.
- **Uncertainty:** report confidence intervals (bootstrap) for metrics, especially with few positives.
