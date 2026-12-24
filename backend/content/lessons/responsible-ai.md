---
slug: responsible-ai
summary: Responsible AI is the practice of building AI systems that are fair, reliable, safe, transparent, private and accountable. Learn the sources of harm (biased data, proxies, feedback loops, misuse, hallucination), fairness definitions (demographic parity, equal opportunity, equalized odds, calibration) and why they conflict, bias measurement and mitigation (pre-, in- and post-processing), documentation (model cards, datasheets, impact assessments), human oversight, red-teaming and safety evaluation for LLMs, and governance and regulation (the EU AI Act's risk tiers and the NIST AI RMF). A fairness audit of a real classifier is implemented, including the threshold trade-offs between fairness criteria and a mitigation.
difficulty: intermediate
minutes: 45
prerequisites: [classification-metrics, explainable-ai]
visualizations: [roc]
next: ai-security
tags: [responsible ai, fairness, bias, demographic parity, equal opportunity, equalized odds, model cards, datasheets, eu ai act, nist ai rmf, red teaming, human oversight, ai governance]
practice:
  - q: "A hiring model selects 30% of group A applicants and 15% of group B. What is the disparate impact ratio, and does it pass the four-fifths rule?"
    solution: "DI = 0.15/0.30 = 0.50, below 0.8, so it fails the four-fifths rule of thumb. That signals potential adverse impact requiring investigation (which features drive it, whether it is justified by job-related factors, and mitigation). The rule of thumb is a screening heuristic, not a legal conclusion."
  - q: "Why can't a classifier generally satisfy calibration, equal false-positive rates and equal false-negative rates across groups at the same time?"
    solution: "When base rates differ between groups, impossibility results (Kleinberg et al.; Chouldechova) show that calibration within groups and balanced error rates (equalized odds) cannot all hold unless the predictor is perfect. Teams must therefore choose which fairness criterion matters for the context (e.g. equal opportunity for qualified candidates), justify it, and document the trade-offs."
interview:
  - q: "How would you run a responsible-AI review before launching a model that prioritises patients for follow-up care?"
    a: "Scope the intended use, users, affected groups and potential harms (missed care for underserved groups), and check regulatory obligations (high-risk under the EU AI Act; medical-device rules). Check the data: representativeness by demographic group and site, label quality, and proxies (historical cost as a proxy for need is a known source of racial bias). Evaluate performance and calibration per group, with equal opportunity (recall among truly high-need patients) as a primary fairness metric, plus intersectional slices. Use explanations to check for proxy reliance. Mitigate (better labels, reweighting, group-aware thresholds where lawful) and re-evaluate. Design human oversight: clinicians review recommendations, can override them, and overrides are logged. Document it all in a model card and impact assessment, with limitations and the monitoring plan. Red-team failure modes, set up monitoring of performance and fairness drift and an incident process, and get sign-off from clinical, legal and ethics stakeholders."
quiz:
  - kind: mcq
    prompt: "Equal opportunity requires equal ___ across groups:"
    options: ["Selection rates", "True positive rates (recall)", "Accuracy", "Precision"]
    answer: 1
    explanation: "Among actual positives."
  - kind: mcq
    prompt: "Removing the protected attribute from the features guarantees fairness."
    options: ["True", "False — proxies (zip code, name, purchase history) can encode it"]
    answer: 1
    explanation: "'Fairness through unawareness' fails."
  - kind: mcq
    prompt: "Under the EU AI Act, systems used for hiring or credit scoring are generally:"
    options: ["Prohibited", "High-risk with obligations (risk management, data governance, documentation, oversight)", "Minimal risk", "Unregulated"]
    answer: 1
    explanation: "Annex III use cases."
---

## [overview] Pillars of responsible AI

| Principle | Practices |
|---|---|
| **Fairness** | group metrics, bias audits, mitigation, intersectional analysis |
| **Reliability & safety** | robust evaluation, stress tests, red-teaming, guardrails, fallbacks |
| **Transparency** | model cards, datasheets, explanations, AI-use disclosure |
| **Privacy & security** | data minimisation, consent, privacy-preserving ML, threat modelling |
| **Accountability** | owners, approvals, audit logs, incident response, human oversight |
| **Societal impact** | impact assessments, stakeholder input, misuse prevention |

Fairness metrics (binary classifier, groups a/b):

| Metric | Equal across groups |
|---|---|
| Demographic parity | P(ŷ=1) (selection rate) |
| Equal opportunity | TPR |
| Equalized odds | TPR and FPR |
| Predictive parity | precision |
| Calibration | P(y=1 \| score) |

Regulation & frameworks: **EU AI Act** (prohibited / high-risk / limited / minimal tiers; GPAI obligations), **NIST AI RMF** (govern, map, measure, manage), ISO/IEC 42001, sector rules (credit, employment, healthcare).

## [why] Why this matters for AI engineers

- Harms are real: biased hiring tools, unequal healthcare algorithms, wrongful facial-recognition arrests.
- Legal and reputational risk: regulations now require documentation, testing and oversight.
- Engineers make many of the choices (data, metrics, thresholds) that determine outcomes.

## [intuition] The intuition

A model is a mirror of its data and objectives. If past decisions were unfair, the mirror reflects that — sometimes magnified. Responsible AI means checking the reflection for everyone it affects, choosing deliberately what "fair" means for this decision, and keeping humans able to question and correct it.

## [technical] How it works

### Measurement

Compute metrics per group and intersection with confidence intervals; disparate impact ratio = min selection rate / max selection rate (four-fifths rule of thumb).

### Mitigation

- **Pre-processing**: better/representative data, relabelling, reweighting, removing proxies.
- **In-processing**: fairness constraints/regularisers (e.g. Fairlearn reductions), adversarial debiasing.
- **Post-processing**: group-specific thresholds (where lawful), reject option classification.

### LLM-specific

Red-teaming (harmful content, jailbreaks, bias probes), safety evals, guardrails, refusal calibration, provenance/watermarking, transparency to users.

```pysnippet
from fairlearn.metrics import MetricFrame, selection_rate, true_positive_rate, false_positive_rate
mf = MetricFrame(metrics={"sel": selection_rate, "tpr": true_positive_rate, "fpr": false_positive_rate},
                 y_true=y_test, y_pred=y_pred, sensitive_features=group_test)
print(mf.by_group, mf.difference())
from fairlearn.postprocessing import ThresholdOptimizer
to = ThresholdOptimizer(estimator=model, constraints="equal_opportunity", prefit=True).fit(X_val, y_val, sensitive_features=g_val)
```

## [simple] A simple program to start with

Check that the model treats groups in the same way.

```python
decisions = [
    ("men", "yes"), ("men", "yes"), ("men", "yes"), ("men", "no"),
    ("women", "yes"), ("women", "no"), ("women", "no"), ("women", "no"),
]

for group in ["men", "women"]:
    answers = [answer for g, answer in decisions if g == group]
    print(group, "accepted:", answers.count("yes") / len(answers) * 100, "%")
```

```output
men accepted: 75.0 %
women accepted: 25.0 %
```

**What it does:** 75% against 25% is a warning sign. If the people are equally qualified, the model is unfair and must not be used like this.

## [example] Worked example: equal opportunity gap

Group A: 200 qualified, model selects 160 → TPR 0.80. Group B: 100 qualified, selects 60 → TPR 0.60. Equal-opportunity difference = 0.20 → qualified B candidates are 25% less likely to be selected.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
n = 8000
group = rng.random(n) < 0.35                                        # True = group B (minority)
skill = rng.normal(0, 1, n)
zip_proxy = group * 1.0 + rng.normal(0, 0.5, n)                    # proxy correlated with group
hist_bias = np.where(group, -0.6, 0.0)                             # historical labels under-credit group B
y = (rng.random(n) < 1 / (1 + np.exp(-(1.6 * skill + hist_bias)))).astype(int)
true_qualified = (skill > 0).astype(int)                           # what we'd ideally predict
X = np.c_[skill + rng.normal(0, 0.5, n), zip_proxy]                # NOTE: protected attribute not used directly
tr, te = np.arange(n) < 5000, np.arange(n) >= 5000
model = LogisticRegression().fit(X[tr], y[tr])
score = model.predict_proba(X[te])[:, 1]
g, yq = group[te], true_qualified[te]

def audit(pred, label="threshold 0.5"):
    out = {}
    for name, m in (("A", ~g), ("B", g)):
        out[name] = {"selection": pred[m].mean(), "TPR": pred[m & (yq == 1)].mean(), "FPR": pred[m & (yq == 0)].mean(),
                     "precision": yq[m & (pred == 1)].mean()}
    di = out["B"]["selection"] / out["A"]["selection"]
    print(f"{label:40s} " + " | ".join(f"{k} A {out['A'][k]:.2f} B {out['B'][k]:.2f}" for k in ("selection", "TPR", "FPR")) + f" | DI {di:.2f}")
    return out
print("audit against TRUE qualification (skill > 0); model trained on historically biased labels:")
print(f"model weight on zip proxy: {model.coef_[0][1]:+.2f} (the proxy carries the group signal)")
audit((score > 0.5).astype(int))

# Post-processing: group-specific thresholds to equalise TPR (equal opportunity)
def tpr_at(t, m):
    return (score[m & (yq == 1)] > t).mean()
target = tpr_at(0.5, ~g)
tB = min(np.linspace(0.05, 0.95, 181), key=lambda t: abs(tpr_at(t, g) - target))
pred_eo = np.where(g, score > tB, score > 0.5).astype(int)
audit(pred_eo, f"equal-opportunity thresholds (B: {tB:.2f})")

# Pre-processing alternative: drop the proxy feature
model2 = LogisticRegression().fit(X[tr][:, :1], y[tr])
s2 = model2.predict_proba(X[te][:, :1])[:, 1]
audit((s2 > 0.5).astype(int), "proxy removed (still biased labels)")
print("\nhere removing the single proxy closes the gap, because the biased labels could only reach the model through it.")
print("real data has many correlated proxies, so re-audit after any removal; fixing biased labels addresses the root cause")
print(f"overall accuracy vs true qualification: baseline {np.mean((score > 0.5) == yq):.3f}, "
      f"EO thresholds {np.mean(pred_eo == yq):.3f}, proxy removed {np.mean((s2 > 0.5) == yq):.3f}")
print(f"worked example: TPR gap {160 / 200 - 60 / 100:.2f}; disparate impact 0.15/0.30 = {0.15 / 0.30:.2f}")
```

## [mistakes] Common mistakes

- **"Fairness through unawareness"** — proxies reintroduce protected information.
- **Only aggregate metrics**, no group or intersectional analysis.
- **Choosing a fairness metric without context** or stakeholder input.
- **Treating mitigation as one-off** — fairness drifts like accuracy.
- **No documentation or human oversight** for high-stakes decisions.
- **Assuming LLM outputs are neutral** — test for stereotyping and harmful content.

## [summary] Key takeaways

- Responsible AI spans fairness, reliability, transparency, privacy, accountability and societal impact.
- Measure group metrics (selection rate, TPR, FPR, calibration); fairness definitions conflict — choose deliberately.
- Mitigate via data, constraints or thresholds; fix label bias at the root when possible.
- Document (model cards, impact assessments), keep humans in the loop, and comply with frameworks like the EU AI Act and NIST AI RMF.
