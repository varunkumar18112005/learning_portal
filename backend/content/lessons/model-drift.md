---
slug: model-drift
summary: Models degrade when the world changes. Learn the types of drift (covariate/data drift in P(X), prior/label shift in P(Y), concept drift in P(Y|X), and upstream data changes) and their patterns (sudden, gradual, recurring/seasonal). The lesson covers detection methods (PSI, KS and chi-squared tests, Jensen–Shannon and Wasserstein distances, domain classifiers, error-rate detectors like DDM and ADWIN), estimating performance without labels, and responses (retraining strategies and windows, importance weighting, online learning, label-shift correction). Detectors are implemented and compared on simulated streams with each type of drift, including a case where input drift doesn't hurt and one where concept drift is invisible in the inputs.
difficulty: advanced
minutes: 50
prerequisites: [model-monitoring, hypothesis-testing]
visualizations: [distributions]
next: logging-observability
tags: [model drift, concept drift, data drift, covariate shift, label shift, psi, ks test, domain classifier, adwin, ddm, retraining, importance weighting]
practice:
  - q: "Classify each scenario: (a) a new marketing campaign brings younger users; (b) fraudsters change tactics, so the same transaction features now mean fraud; (c) flu season raises the share of positive test cases; (d) an upstream service starts sending income in thousands instead of units."
    solution: "(a) Covariate (data) drift: P(X) changes, and P(Y|X) may stay the same. (b) Concept drift: P(Y|X) changes. (c) Prior/label shift: P(Y) changes, with P(X|Y) roughly stable. (d) A data quality or pipeline bug, which looks like abrupt covariate drift but is a schema/unit change and should be fixed upstream, not by retraining."
  - q: "What is a domain classifier drift test?"
    solution: "Label reference rows 0 and current rows 1, train a classifier to tell them apart, and measure its cross-validated AUC. An AUC near 0.5 means the distributions are indistinguishable. A high AUC means drift, and the classifier's feature importances show which features changed, including multivariate changes that per-feature tests miss."
interview:
  - q: "How do you decide when to retrain a model and on what data window?"
    a: "Combine schedule and trigger. A baseline schedule matched to how fast the domain changes (weekly for ads, quarterly for credit) keeps models fresh. Triggers fire on performance drops once labels arrive, on significant drift of important features or predictions, or on known events (product launches, regulations). Choose the window by trading recency against data volume: sliding windows (the last N weeks) adapt to concept drift, while expanding windows maximise data under stable concepts. Weight recent data more, or include seasonal analogues for recurring patterns, and validate the choice with backtests that replay history to compare strategies by simulated production performance. Always gate retrained models against the current champion on recent holdout data and slices. Retraining is no fix for data bugs (fix the pipeline) or for label shift that can be handled by recalibration or prior adjustment."
quiz:
  - kind: mcq
    prompt: "Concept drift means a change in:"
    options: ["P(X)", "P(Y|X)", "Model size", "Latency"]
    answer: 1
    explanation: "The input→output relationship changes."
  - kind: mcq
    prompt: "Input (covariate) drift always reduces model accuracy."
    options: ["True", "False — it may not matter if the model generalises and P(Y|X) is unchanged"]
    answer: 1
    explanation: "Drift is a warning, not proof of harm."
  - kind: mcq
    prompt: "With very large samples, KS-test p-values for drift:"
    options: ["Are always reliable impact measures", "Become tiny for trivial differences — use effect sizes/distances and thresholds", "Are always 1", "Cannot be computed"]
    answer: 1
    explanation: "Statistical vs practical significance."
---

## [overview] What is model drift?

$P(X, Y) = P(Y|X)P(X) = P(X|Y)P(Y)$ — any factor can change.

| Type | What changes | Example | Detect without labels? |
|---|---|---|---|
| **Covariate / data drift** | P(X) | new user demographics, new camera | yes |
| **Prior / label shift** | P(Y) | seasonal disease prevalence | partly (prediction mix) |
| **Concept drift** | P(Y\|X) | fraud tactics, user tastes, policy changes | mostly **no** — need labels |
| **Upstream/data bugs** | schema, units, missing values | unit change, broken join | yes (data quality) |

Patterns: sudden, gradual, incremental, recurring (seasonal), and outliers (not drift).

| Detector | For |
|---|---|
| PSI, Jensen–Shannon, Wasserstein | magnitude of univariate shift |
| KS (numeric), χ² (categorical) | statistical tests (careful at large n) |
| Domain classifier, MMD | multivariate shift |
| DDM, EDDM, ADWIN, Page–Hinkley | error-rate/stream changes (need labels) |
| Performance estimation (CBPE) | expected accuracy from calibrated confidences |

## [why] Why this matters for AI engineers

- Every model's accuracy is a statement about the data it was evaluated on — drift silently invalidates it.
- Different drift types need different responses (fix pipeline, recalibrate, retrain, redesign).
- Over-reacting to harmless drift wastes effort; under-reacting loses money.

## [intuition] The intuition

A spam filter trained last year: if people now send more emails (P(X) changes) the filter may still work. If spammers start writing like your friends (P(Y|X) changes), the same words now mean something else — the filter fails even though inputs look normal. Drift detection tells you the weather changed; only outcomes tell you whether you got wet.

## [technical] How it works

- **Reference**: training data or a known-good production window; compare current windows.
- **Univariate**: PSI per feature (bins from reference quantiles); KS statistic D; JS distance.
- **Multivariate**: domain classifier AUC; MMD with kernels; embedding drift for text/images.
- **Label-based**: DDM tracks error rate p and std s; warning when p + s > p_min + 2 s_min, drift at 3 s_min. ADWIN adaptively shrinks a window when sub-window means differ.
- **Responses**: fix data bugs; recalibrate or adjust priors for label shift ($p'(y|x) \propto p(y|x) \cdot \pi'_y / \pi_y$); importance weighting $w(x) = p_{new}(x)/p_{old}(x)$ (estimated via domain classifier odds) for covariate shift; retrain on recent window for concept drift; online/incremental learning for fast-changing streams.

## [simple] A simple program to start with

Drift means the new data no longer looks like the data the model learned from.

```python
training_ages = [20, 22, 25, 23, 21]
new_ages = [45, 50, 48, 52, 47]

def average(numbers):
    return sum(numbers) / len(numbers)

difference = abs(average(new_ages) - average(training_ages))
print("Training average:", average(training_ages))
print("New average:", average(new_ages))
print("Drift!" if difference > 10 else "Looks the same")
```

```output
Training average: 22.2
New average: 48.4
Drift!
```

**What it does:** The model learned from young people and now gets older people. Its answers may be wrong, so we should train it again with new data.

## [example] Worked example: prior shift correction

Model trained with 10% positives outputs p = 0.5 for a case. In production, prevalence is 30%. Adjusted odds = 1 × (0.3/0.7)/(0.1/0.9) = 3.857 → p' = 3.857/4.857 = **0.794**.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

rng = np.random.default_rng(0)
def sample(n, mean=(0, 0), concept=0.0, prior=None):
    X = rng.normal(mean, 1, (n, 2))
    logit = 2 * X[:, 0] - 1.5 * X[:, 1] + concept * (3 * X[:, 1])           # concept term flips the role of x1
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    if prior is not None:                                                     # resample to a target prevalence (label shift)
        pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
        k = int(prior * n)
        keep = np.r_[rng.choice(pos, k), rng.choice(neg, n - k)]
        X, y = X[keep], y[keep]
    return X, y
Xr, yr = sample(5000)
model = LogisticRegression().fit(Xr, yr)

def psi(r, c, bins=10):
    e = np.quantile(r, np.linspace(0, 1, bins + 1))
    e[0], e[-1] = -np.inf, np.inf
    a = np.histogram(r, e)[0] / len(r) + 1e-4
    b = np.histogram(c, e)[0] / len(c) + 1e-4
    return float(np.sum((b - a) * np.log(b / a)))
def ks(a, b):
    grid = np.sort(np.r_[a, b])
    return float(np.max(np.abs(np.searchsorted(np.sort(a), grid, "right") / len(a) - np.searchsorted(np.sort(b), grid, "right") / len(b))))
def domain_auc(A, B):
    X = np.r_[A, B]
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    return float(cross_val_score(GradientBoostingClassifier(n_estimators=50, max_depth=2), X, y, cv=3, scoring="roc_auc").mean())

scenarios = {"no drift": sample(3000), "covariate drift (x0 mean +1)": sample(3000, mean=(1, 0)),
             "label shift (15% positives)": sample(3000, prior=0.15), "concept drift (x1 role flips)": sample(3000, concept=1.0)}
print(f"{'scenario':30s} {'PSI x0':>7s} {'KS x0':>6s} {'PSI x1':>7s} {'domain AUC':>10s} {'pred. pos rate':>14s} {'accuracy':>8s}")
for name, (Xc, yc) in scenarios.items():
    print(f"{name:30s} {psi(Xr[:, 0], Xc[:, 0]):7.3f} {ks(Xr[:, 0], Xc[:, 0]):6.3f} {psi(Xr[:, 1], Xc[:, 1]):7.3f} "
          f"{domain_auc(Xr[:3000], Xc):10.3f} {model.predict(Xc).mean():14.3f} {accuracy_score(yc, model.predict(Xc)):8.3f}")
print(f"(reference accuracy {accuracy_score(yr, model.predict(Xr)):.3f}, reference positive rate {model.predict(Xr).mean():.3f})")
print("-> covariate drift is loud in the inputs but harmless here; concept drift is invisible in the inputs but destroys accuracy")

# DDM on a labelled stream: concept drift starts at t=3000
stream_X, stream_y = map(np.concatenate, zip(sample(3000), sample(3000, concept=1.0)))
errors = (model.predict(stream_X) != stream_y).astype(int)
p_min, s_min, warn_at, drift_at = np.inf, np.inf, None, None
for i, e in enumerate(errors, 1):
    p = errors[:i].mean()
    s = np.sqrt(p * (1 - p) / i)
    if i < 100:
        continue
    if p + s < p_min + s_min:
        p_min, s_min = p, s
    if warn_at is None and p + s > p_min + 2 * s_min:
        warn_at = i
    if p + s > p_min + 3 * s_min:
        drift_at = i
        break
print(f"\nDDM: drift begins at 3000; warning at {warn_at}, drift detected at {drift_at} ({drift_at - 3000} samples later)")
print("(a warning long before t=3000 is a false alarm from early noise - warnings are a cue to watch, drift is the trigger)")

# Responses: label-shift correction and retraining on a recent window
Xl, yl = scenarios["label shift (15% positives)"]
pi_old = yr.mean()
pi_new = 0.15
p = model.predict_proba(Xl)[:, 1]
odds = p / (1 - p) * (pi_new / (1 - pi_new)) / (pi_old / (1 - pi_old))
p_adj = odds / (1 + odds)
print(f"label shift: accuracy {accuracy_score(yl, p > 0.5):.3f} -> after prior correction {accuracy_score(yl, p_adj > 0.5):.3f} "
      f"(train prevalence {pi_old:.2f} -> 0.15)")
Xc, yc = scenarios["concept drift (x1 role flips)"]
recent = LogisticRegression().fit(Xc[:1000], yc[:1000])
print(f"concept drift: old model {accuracy_score(yc[1000:], model.predict(Xc[1000:])):.3f} vs retrained on 1000 recent labels "
      f"{accuracy_score(yc[1000:], recent.predict(Xc[1000:])):.3f}")
odds = 1 * (0.3 / 0.7) / (0.1 / 0.9)
print(f"worked example: p' = {odds / (1 + odds):.3f}")
```

## [mistakes] Common mistakes

- **Treating every drift alert as a reason to retrain** (or ignoring all of them).
- **Using p-values alone** on large samples — everything looks significant.
- **Retraining over a data bug** — the model learns the bug.
- **Assuming no input drift means no problem** — concept drift hides from input monitors.
- **Fixed retraining windows** never backtested against alternatives.
- **Ignoring seasonality** (recurring drift mistaken for permanent change).

## [summary] Key takeaways

- Drift types: covariate P(X), label P(Y), concept P(Y|X), plus data bugs — each needs a different response.
- Input/prediction drift is detectable without labels; concept drift usually needs labels.
- Use effect sizes (PSI, JS, domain-classifier AUC) with calibrated thresholds; stream detectors on errors.
- Respond appropriately: fix pipelines, recalibrate priors, reweight, or retrain on suitable windows.
