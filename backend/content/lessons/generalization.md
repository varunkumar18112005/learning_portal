---
slug: generalization
summary: Generalization is performing well on data a model hasn't seen — the whole point of ML. Learn the generalization gap, inductive bias, the i.i.d. assumption and when it breaks (distribution shift, covariate/label/concept drift, out-of-distribution inputs), and practical ways to build and verify models that generalize.
difficulty: intermediate
minutes: 40
prerequisites: [bias-variance]
visualizations: [polynomial-fit]
next: data-leakage
tags: [generalization, generalization gap, distribution shift, covariate shift, concept drift, out of distribution, inductive bias, robustness]
practice:
  - q: "A skin-lesion classifier trained on images from one hospital's dermatoscope performs poorly at another hospital. What type of problem is this and how would you address it?"
    solution: "Distribution (covariate/domain) shift: input images differ (device, lighting, patient population) while the label relationship is similar. Address with training data from multiple sites, augmentation simulating device differences, normalisation, domain adaptation or fine-tuning with a small labelled set from the new hospital, evaluation split by site, and monitoring per-site performance."
  - q: "Before COVID, a demand-forecasting model worked well; afterwards it failed even for the same inputs. Which kind of shift is this?"
    solution: "Concept drift: the relationship between inputs and the target P(y|x) changed (same features, different demand behaviour). Remedies: retraining on recent data with higher weights, shorter training windows, features capturing the new regime, monitoring of prediction error, and fallback/override processes."
  - q: "How can you detect at serving time that an input is unlike the training data?"
    solution: "Out-of-distribution detection: compare input feature distributions with training (drift statistics), compute distance of the input's embedding to its nearest training neighbours or density under a fitted model, use model uncertainty (low max probability, high entropy, ensemble disagreement, conformal prediction sets), and route uncertain inputs to fallbacks or human review."
interview:
  - q: "What assumptions does generalization rely on, and what happens when they're violated?"
    a: "Standard ML theory assumes training and test examples are drawn independently from the same distribution (i.i.d.). Then low training error plus controlled complexity implies low test error. In production, the distribution changes: covariate shift (P(x) changes), label/prior shift (P(y) changes, e.g. fraud rate), concept drift (P(y|x) changes), and samples may be correlated (time series, groups). Performance then degrades unpredictably; mitigations include realistic validation splits, robust features, reweighting, domain adaptation, monitoring and retraining."
  - q: "What is inductive bias and why is it necessary for generalization?"
    a: "Inductive bias is the set of assumptions a learning algorithm uses to prefer some hypotheses over others when many fit the data — e.g. linearity, smoothness, locality and translation equivariance in CNNs, sequential structure, sparsity, or the simplicity preference of regularisation. Without any bias, infinitely many functions fit the training data and nothing determines predictions on new inputs (no free lunch). Good inductive biases that match the problem's structure let models generalize from limited data."
quiz:
  - kind: mcq
    prompt: "The generalization gap is:"
    options: ["Test error minus training error", "The size of the test set", "The number of parameters", "Bias minus variance"]
    answer: 0
    explanation: "A large gap indicates overfitting."
  - kind: mcq
    prompt: "Covariate shift means:"
    options: ["P(y|x) changes", "P(x) changes while P(y|x) stays the same", "Labels are noisy", "The model is retrained"]
    answer: 1
    explanation: "e.g. new device types, new customer demographics."
  - kind: mcq
    prompt: "A fraud rate rising from 0.5% to 2% with fraud patterns unchanged is mainly:"
    options: ["Concept drift", "Label (prior) shift", "Covariate shift only", "Overfitting"]
    answer: 1
    explanation: "P(y) changes; probabilities and thresholds need recalibration."
  - kind: mcq
    prompt: "CNNs generalize well on images partly because of the inductive bias of:"
    options: ["Global connectivity", "Locality and weight sharing (translation equivariance)", "No assumptions", "Sorting pixels"]
    answer: 1
    explanation: "The same pattern detector applies everywhere in the image."
---

## [overview] What is generalization?

**Generalization** is a model's ability to perform well on **new data** — not just the data it was trained on.

- **Training error**: error on the data used for fitting.
- **Test (generalization) error**: expected error on new data from the deployment distribution.
- **Generalization gap** = test error − training error.

Generalization depends on: how representative the training data is, the model's capacity and **inductive bias**, regularisation, the amount of data, and whether deployment data comes from the **same distribution** as training data.

## [why] Why this matters for AI engineers

- A model's value lies entirely in its predictions on future inputs.
- In production, **distribution shift is the rule**: new users, products, devices, seasons, policies, adversaries.
- Many failures are generalization failures that evaluation missed: shortcut learning, spurious correlations, site-specific artefacts.
- LLM applications face the same issue: prompts tuned on a few examples, benchmark contamination, inputs unlike evaluation sets.

## [intuition] The intuition

A student who memorises past exam answers scores 100% on those papers and fails a new exam (no generalization). A student who learns the underlying concepts handles new questions. But even a good student struggles if the new exam covers a different syllabus — that's distribution shift: the problem changed, not the student.

## [technical] How it works

### The i.i.d. assumption

Classical guarantees assume training and test samples are independent and identically distributed. Under i.i.d. sampling, a held-out test set gives an unbiased estimate of generalization error, and the gap shrinks as data grows relative to model complexity.

### What controls the gap

- **Data size**: more representative data → smaller gap.
- **Capacity**: more flexible models can memorise → larger gap (unless regularised).
- **Regularisation**: L1/L2, dropout, early stopping, data augmentation, weight decay.
- **Inductive bias** matching the problem: CNNs for images (locality, weight sharing), transformers with pretraining for language, monotonic constraints for risk models.
- **Pretraining**: representations learned on huge diverse data generalize better than training from scratch on small data.

### When distributions shift

| Shift | What changes | Example | Typical response |
|---|---|---|---|
| Covariate shift | $P(x)$ | new phone cameras, new customer segment | reweighting, augmentation, broader training data |
| Label / prior shift | $P(y)$ | fraud rate rises | recalibrate probabilities, adjust thresholds |
| Concept drift | $P(y \mid x)$ | pandemic changes demand | retrain on recent data, new features |
| Domain shift | combination | another hospital, another language | domain adaptation, fine-tuning |
| Out-of-distribution (OOD) inputs | inputs unlike anything seen | gibberish, new product category | detect and route to fallbacks |

### Shortcut learning and spurious correlations

Models exploit any signal correlated with labels: hospital tags on X-rays, watermarks on images, background snow for "wolf". They score well on i.i.d. tests from the same source and fail elsewhere. Detect with error analysis, held-out sources, saliency/explanations and counterfactual tests.

### Estimating generalization honestly

- Splits that mimic deployment: future periods, new users, new sites.
- **Out-of-distribution test sets** (another region, another device).
- Stress tests: perturbations, rare cases, adversarial examples.
- Per-segment metrics.

### Detecting shift in production

Monitor input feature distributions (PSI, KS), prediction distributions, model confidence and, when labels arrive, performance. Use OOD scores (distance to training data, uncertainty) to flag risky inputs.

## [simple] A simple program to start with

A good model works on new data, not only on the data it has seen.

```python
seen = {(2, 3): 5, (1, 4): 5, (6, 2): 8}

def memoriser(a, b):
    return seen.get((a, b), "I don't know")

def learner(a, b):
    return a + b

print("Seen before:", memoriser(2, 3), learner(2, 3))
print("New question:", memoriser(7, 8), "/", learner(7, 8))
```

```output
Seen before: 5 5
New question: I don't know / 15
```

**What it does:** Both are correct on a question they have seen. Only the learner understood the rule, so only the learner can answer a new one. That is generalization.

## [example] Worked example: the shortcut that didn't generalize

A pneumonia classifier from chest X-rays achieves AUC 0.93 on a random test split. On images from a different hospital: AUC 0.71.

Investigation:

1. Explanation heatmaps highlight the corner of images, where hospital-specific text markers appear.
2. In training data, the hospital with more pneumonia cases used portable scanners with distinctive markers: the model learned "portable scanner marker → pneumonia".
3. Fixes: crop/mask markers, train on data from multiple hospitals with balanced prevalence, evaluate with **hospital-held-out** splits.
4. New results: random split AUC 0.89 (lower!), held-out-hospital AUC 0.86 — a model that actually generalizes.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

rng = np.random.default_rng(0)

def make_site(n, shortcut_strength, shift=0.0):
    """Real signal in x0, x1; a site-specific 'marker' x2 correlated with the label only at the training site."""
    y = rng.integers(0, 2, n)
    x0 = y * 1.0 + rng.normal(0, 1.0, n) + shift
    x1 = y * 0.8 + rng.normal(0, 1.0, n)
    marker = np.where(rng.random(n) < shortcut_strength, y, rng.integers(0, 2, n)) + rng.normal(0, 0.1, n)
    return np.column_stack([x0, x1, marker]), y

X_a, y_a = make_site(4000, shortcut_strength=0.95)        # training hospital: marker almost equals label
X_test_a, y_test_a = make_site(2000, shortcut_strength=0.95)
X_b, y_b = make_site(2000, shortcut_strength=0.0, shift=0.5)   # new hospital: marker meaningless, inputs shifted

shortcut = LogisticRegression().fit(X_a, y_a)
robust = LogisticRegression().fit(X_a[:, :2], y_a)          # drop the spurious feature
print(f"{'model':22s} same-site AUC  new-site AUC")
print(f"{'uses marker shortcut':22s} {roc_auc_score(y_test_a, shortcut.predict_proba(X_test_a)[:, 1]):13.3f} {roc_auc_score(y_b, shortcut.predict_proba(X_b)[:, 1]):13.3f}")
print(f"{'real signal only':22s} {roc_auc_score(y_test_a, robust.predict_proba(X_test_a[:, :2])[:, 1]):13.3f} {roc_auc_score(y_b, robust.predict_proba(X_b[:, :2])[:, 1]):13.3f}")
print("coefficients of the shortcut model [x0, x1, marker]:", shortcut.coef_.round(2))

# Label (prior) shift: same patterns, positives become 4x more common -> probabilities miscalibrated
def sample(n, prior):
    y = (rng.random(n) < prior).astype(int)
    return np.column_stack([y + rng.normal(0, 1, n), y * 0.8 + rng.normal(0, 1, n)]), y
X_tr, y_tr = sample(20_000, 0.05)
model = LogisticRegression().fit(X_tr, y_tr)
X_new, y_new = sample(20_000, 0.20)
p = model.predict_proba(X_new)[:, 1]
print(f"\nprior shift: true positive rate {y_new.mean():.3f}, mean predicted probability {p.mean():.3f} -> needs recalibration")
odds_ratio = (0.20 / 0.80) / (0.05 / 0.95)                  # prior correction (Bayes)
p_adj = p * odds_ratio / (p * odds_ratio + (1 - p))
print(f"after prior correction: mean predicted probability {p_adj.mean():.3f}; AUC unchanged {roc_auc_score(y_new, p):.3f}")

# Out-of-distribution detection: distance to nearest training points
nn = NearestNeighbors(n_neighbors=5).fit(X_tr)
threshold = np.percentile(nn.kneighbors(X_tr[:2000])[0].mean(axis=1), 99)
inputs = {"typical": np.array([[0.5, 0.3]]), "far away": np.array([[8.0, -6.0]])}
for name, x in inputs.items():
    d = nn.kneighbors(x)[0].mean()
    print(f"{name:9s} input: mean kNN distance {d:.2f} -> {'OOD: route to fallback' if d > threshold else 'in distribution'}")
```

## [mistakes] Common mistakes

- **Equating a high i.i.d. test score with real-world readiness.**
- **Evaluating only on data from the training source** (same site, period, device).
- **Missing shortcuts** — not inspecting what the model actually uses.
- **Ignoring prior shift**, leaving probabilities and thresholds miscalibrated.
- **No OOD handling**: confidently predicting on inputs unlike anything seen.
- **Never retraining** while the world drifts.

## [summary] Key takeaways

- Generalization = good performance on unseen data; the gap between training and test error measures overfitting.
- It relies on representative data, matched inductive bias, regularisation — and the i.i.d. assumption.
- Real deployments face covariate shift, prior shift, concept drift and OOD inputs; spurious shortcuts hide until the distribution changes.
- Evaluate with deployment-like and out-of-distribution splits, monitor shift, recalibrate and retrain.
