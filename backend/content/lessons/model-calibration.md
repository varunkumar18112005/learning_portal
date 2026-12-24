---
slug: model-calibration
summary: A calibrated classifier's probabilities mean what they say — among cases predicted at 70%, about 70% are positive. Learn reliability diagrams, Brier score and expected calibration error, why models become miscalibrated, Platt scaling, isotonic regression and temperature scaling, calibrating without leakage, and when calibration matters for decisions and LLM confidence.
difficulty: intermediate
minutes: 40
prerequisites: [roc-auc, logistic-regression, cross-validation]
visualizations: [logistic-regression]
next: neural-networks-intro
tags: [calibration, reliability diagram, brier score, expected calibration error, platt scaling, isotonic regression, temperature scaling, probability]
practice:
  - q: "In a bin of 200 predictions with average predicted probability 0.8, 120 are positive. Is the model over- or under-confident there, and by how much?"
    solution: "Observed frequency = 120/200 = 0.6 < 0.8 predicted → overconfident by 0.2 in that bin. In a reliability diagram this point lies below the diagonal."
  - q: "Compute the Brier score for predictions 0.9, 0.2, 0.6 with outcomes 1, 0, 0."
    solution: "(0.9−1)² + (0.2−0)² + (0.6−0)² = 0.01 + 0.04 + 0.36 = 0.41; divided by 3 → 0.137."
  - q: "Your model's AUC is 0.92 but its probabilities are used to compute expected loss (probability × loan amount). Why does calibration matter, and how would you fix it?"
    solution: "AUC measures ranking only; expected-loss calculations need correct probability magnitudes, otherwise provisions and pricing are wrong even if ranking is excellent. Fit a calibrator (Platt/sigmoid or isotonic) on held-out data — CalibratedClassifierCV with cross-validation — then check the reliability diagram, Brier score and ECE on a separate test set. Recalibrate when base rates shift."
interview:
  - q: "Why are some models miscalibrated, and which are well-calibrated out of the box?"
    a: "Logistic regression optimises log loss and is usually reasonably calibrated when well-specified. Naive Bayes is overconfident because correlated features are double-counted. SVMs output margins, not probabilities. Random forests tend to be under-confident near 0 and 1 (averaging votes pulls probabilities toward the middle); boosted trees can be overconfident if overfitted. Modern deep networks are often overconfident due to overparameterisation and training past the point of minimal NLL. Resampling or class weights for imbalance also distort probabilities, as does a shift in base rates between training and deployment."
  - q: "Compare Platt scaling, isotonic regression and temperature scaling."
    a: "Platt (sigmoid) scaling fits a logistic regression on the model's scores: two parameters, works with little data, assumes a sigmoid-shaped distortion. Isotonic regression fits a non-decreasing piecewise-constant function: flexible, can fix any monotonic distortion, but needs more calibration data (overfits with small sets) and produces step functions. Temperature scaling divides logits by a single learned temperature T for (multi-class) neural networks: preserves accuracy and ranking, very data-efficient, standard for deep nets. All must be fitted on data not used to train the model."
quiz:
  - kind: mcq
    prompt: "A perfectly calibrated model's reliability diagram lies:"
    options: ["Above the diagonal", "On the diagonal", "Below the diagonal", "Horizontal"]
    answer: 1
    explanation: "Predicted probability = observed frequency."
  - kind: mcq
    prompt: "Calibration methods like Platt scaling generally change:"
    options: ["The ranking (AUC)", "The probability values, not the ranking (for monotonic methods)", "The labels", "The features"]
    answer: 1
    explanation: "Monotonic maps preserve order (isotonic can create ties)."
  - kind: numeric
    prompt: "Brier score of a single prediction 0.7 for a positive outcome? (2 decimals)"
    answer: 0.09
    tolerance: 0.001
    explanation: "(0.7 − 1)²."
  - kind: mcq
    prompt: "Isotonic calibration is risky when:"
    options: ["The calibration set is small", "The model is a neural network", "Classes are balanced", "AUC is high"]
    answer: 0
    explanation: "It overfits; prefer sigmoid with little data."
  - kind: mcq
    prompt: "Temperature scaling with T > 1:"
    options: ["Makes predictions more confident", "Softens (reduces) confidence", "Changes the predicted class", "Has no effect"]
    answer: 1
    explanation: "softmax(z / T) flattens probabilities."
---

## [overview] What is model calibration?

A classifier is **calibrated** if its predicted probabilities match observed frequencies:

$$P(Y = 1 \mid \hat{p}(X) = p) = p$$

Among all cases predicted at 0.3, about 30% should be positive.

Tools:

| Tool | What it shows |
|---|---|
| **Reliability diagram** | mean predicted probability vs observed positive rate per bin |
| **Brier score** | $\frac{1}{n}\sum (\hat{p}_i - y_i)^2$ — accuracy of probabilities (lower better) |
| **Log loss** | penalises confident mistakes heavily |
| **Expected Calibration Error (ECE)** | $\sum_b \frac{n_b}{n} \lvert \text{acc}_b - \text{conf}_b \rvert$ |

Calibration is separate from **discrimination** (ranking, AUC): a model can rank perfectly and be badly calibrated, or be calibrated but rank poorly.

## [why] Why this matters for AI engineers

- **Decisions use probability magnitudes**: expected loss in credit, risk-based pricing, medical triage, inventory, ad bidding (bid ∝ predicted CTR).
- **Thresholds and alerting** depend on probabilities meaning the same thing over time.
- **Combining models** (ensembles, multiplying probabilities in pipelines) requires calibrated inputs.
- **LLM and deep-network confidence**: deciding when to abstain, escalate to a human or retrieve more context needs trustworthy confidence scores.

## [intuition] The intuition

A weather forecaster who says "70% chance of rain" is calibrated if it rains on about 70% of those days. A forecaster who always says 95% or 5% may still order days correctly (rainier days get higher numbers) but you can't plan with their numbers. Calibration makes the numbers usable for decisions.

## [technical] How it works

### Why models are miscalibrated

| Model | Typical behaviour |
|---|---|
| logistic regression | usually well calibrated |
| naive Bayes | overconfident (near 0/1) |
| random forest | under-confident at extremes |
| boosted trees | varies; overconfident if overfitted |
| SVM | margins, not probabilities |
| deep networks | often overconfident |
| class weights / resampling | probabilities shifted toward the minority class |
| base-rate shift in production | systematically too high/low |

### Calibration methods

All fit a mapping $g(\text{score}) \to \text{probability}$ on **held-out data**:

- **Platt scaling (sigmoid)**: $g(s) = \sigma(a s + b)$. Few parameters; good with small calibration sets.
- **Isotonic regression**: monotonic step function; flexible; needs ~1,000+ calibration examples.
- **Temperature scaling** (neural nets): $\text{softmax}(z / T)$, one parameter $T$ minimising validation NLL; keeps argmax unchanged.
- **Prior correction** for known base-rate changes: adjust odds by $\frac{\pi_{new}/(1 - \pi_{new})}{\pi_{train}/(1 - \pi_{train})}$.

In scikit-learn: `CalibratedClassifierCV(model, method="sigmoid" | "isotonic", cv=5)` fits calibrators on out-of-fold predictions; or `cv="prefit"`-style fitting on a separate calibration split (`FrozenEstimator` in recent versions).

### Evaluating calibration

- Reliability diagram with 10–20 bins (or quantile bins), plus a histogram of predictions.
- Brier score and log loss (proper scoring rules — they reward both calibration and discrimination).
- ECE (sensitive to binning; report with bins).
- Calibration per segment (fairness, important subgroups).

### Multi-class

Reliability of the top-class confidence (confidence vs accuracy), per-class calibration, temperature or vector scaling.

## [simple] A simple program to start with

A well-calibrated model is honest: when it says 80%, it is right about 80% of the time.

```python
said = 0.9                                    # "I am 90% sure"
was_right = [1, 1, 0, 1, 0, 1, 1, 0, 1, 0]    # 1 = right

really = sum(was_right) / len(was_right)
print("The model said:", said)
print("It was really right:", really)
print("Too confident by:", round(said - really, 2))
```

```output
The model said: 0.9
It was really right: 0.6
Too confident by: 0.3
```

**What it does:** The model says 90% but it is right only 60% of the time. It is too confident, so we should correct its numbers before we trust them.

## [example] Worked example: ECE by hand

1,000 predictions in three bins:

| Bin | Count | Mean predicted | Observed positive rate | Gap |
|---|---|---|---|---|
| 0.0–0.33 | 500 | 0.10 | 0.08 | 0.02 |
| 0.33–0.66 | 300 | 0.50 | 0.40 | 0.10 |
| 0.66–1.0 | 200 | 0.90 | 0.70 | 0.20 |

ECE $= 0.5 \cdot 0.02 + 0.3 \cdot 0.10 + 0.2 \cdot 0.20 = 0.01 + 0.03 + 0.04 = 0.08$. The model is overconfident at high probabilities: when it says 90%, it's right only 70% of the time. A Platt or isotonic calibrator would map 0.9 → ~0.7.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return sum(np.mean(idx == b) * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if np.any(idx == b))

# Worked example: ECE from bin statistics
w, gaps = np.array([500, 300, 200]) / 1000, np.array([0.02, 0.10, 0.20])
print(f"worked example ECE: {np.sum(w * gaps):.2f}; Brier for (0.9,0.2,0.6) vs (1,0,0): {np.mean((np.array([0.9, 0.2, 0.6]) - [1, 0, 0]) ** 2):.3f}")

X, y = make_classification(n_samples=6000, n_features=20, n_informative=6, n_redundant=10, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
models = {
    "logistic regression": LogisticRegression(max_iter=2000),
    "naive Bayes": GaussianNB(),
    "random forest": RandomForestClassifier(60, min_samples_leaf=2, random_state=0, n_jobs=1),
}
print(f"\n{'model':32s} AUC    Brier   logloss  ECE")
for name, m in models.items():
    for label, est in [(name, m), (name + " + isotonic", CalibratedClassifierCV(m, method="isotonic", cv=3)),
                       (name + " + sigmoid", CalibratedClassifierCV(m, method="sigmoid", cv=3))]:
        p = est.fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
        print(f"{label:32s} {roc_auc_score(y_te, p):.3f}  {brier_score_loss(y_te, p):.4f}  {log_loss(y_te, np.clip(p, 1e-6, 1 - 1e-6)):.3f}   {ece(y_te, p):.3f}")
    if name != "random forest":
        print()

# Reliability diagram as a table: naive Bayes before and after calibration
p_nb = GaussianNB().fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
p_cal = CalibratedClassifierCV(GaussianNB(), method="isotonic", cv=5).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
print("\nnaive Bayes reliability (mean predicted -> observed):")
for label, p in [("raw", p_nb), ("isotonic", p_cal)]:
    frac, mean_pred = calibration_curve(y_te, p, n_bins=5, strategy="quantile")
    print(f"  {label:8s}", " | ".join(f"{a:.2f}->{b:.2f}" for a, b in zip(mean_pred, frac)))

# Class weights distort probabilities; prior correction / recalibration fixes them
Xi, yi = make_classification(n_samples=15_000, n_features=10, weights=[0.97], random_state=1)
Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.3, stratify=yi, random_state=0)
pw = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Xi_tr, yi_tr).predict_proba(Xi_te)[:, 1]
print(f"\nclass_weight='balanced': true positive rate {yi_te.mean():.3f}, mean predicted {pw.mean():.3f}, ECE {ece(yi_te, pw):.3f}")
odds = pw / (1 - pw) * (yi_tr.mean() / (1 - yi_tr.mean())) / 1.0      # balanced weights act like a 50/50 prior
pc = odds / (1 + odds)
print(f"after prior correction: mean predicted {pc.mean():.3f}, ECE {ece(yi_te, pc):.3f}, AUC unchanged {roc_auc_score(yi_te, pw):.3f} = {roc_auc_score(yi_te, pc):.3f}")

# Temperature scaling for an overconfident 'network': fit T on validation logits
rng = np.random.default_rng(0)
n, k = 5000, 5
true_cls = rng.integers(0, k, n)
logits = rng.normal(0, 1, (n, k))
logits[np.arange(n), true_cls] += 1.5
logits *= 3.0                                                         # overconfidence
val, test = slice(0, 2500), slice(2500, None)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)
def nll(T, sl):
    return -np.mean(np.log(softmax(logits[sl] / T)[np.arange(len(true_cls[sl])), true_cls[sl]]))
T_best = min(np.linspace(0.5, 6, 111), key=lambda T: nll(T, val))
for T in [1.0, T_best]:
    pr = softmax(logits[test] / T)
    conf = pr.max(axis=1)
    acc = (pr.argmax(axis=1) == true_cls[test]).mean()
    print(f"T={T:.2f}: accuracy {acc:.3f}, mean confidence {conf.mean():.3f}, test NLL {nll(T, test):.3f}")
```

## [mistakes] Common mistakes

- **Calibrating on the training data** (or the test set) — use held-out or cross-validated predictions.
- **Isotonic calibration on a few hundred examples** — overfits; use sigmoid.
- **Equating high AUC with good probabilities.**
- **Forgetting that resampling/class weights change probabilities.**
- **Not recalibrating after base-rate or distribution shifts.**
- **Using ECE alone** — report Brier/log loss and reliability diagrams, and check segments.

## [summary] Key takeaways

- Calibrated probabilities match observed frequencies; check with reliability diagrams, Brier score, log loss and ECE.
- Calibration is separate from ranking: monotonic calibrators leave AUC (almost) unchanged.
- Fix with Platt (sigmoid), isotonic regression or temperature scaling — always on held-out data.
- Calibration matters whenever probabilities drive decisions, thresholds, combinations or abstention.
