---
slug: privacy-preserving-ml
summary: Privacy-preserving ML lets you learn from sensitive data while limiting what can be learned about any individual. Learn the threats (re-identification, linkage, membership inference, memorisation in LLMs), data minimisation and de-identification (and why naive anonymisation fails), k-anonymity, differential privacy (the epsilon/delta definition, Laplace and Gaussian mechanisms, composition, DP-SGD with clipping and noise), federated learning, secure aggregation, homomorphic encryption and secure multi-party computation, trusted execution environments, synthetic data, and PII handling in LLM pipelines. DP counting queries, a linkage attack, DP-SGD and the privacy–utility trade-off are implemented.
difficulty: advanced
minutes: 50
prerequisites: [adversarial-attacks, probability-distributions]
visualizations: [distributions]
next: distributed-ml
tags: [privacy, differential privacy, dp-sgd, epsilon, laplace mechanism, k-anonymity, re-identification, homomorphic encryption, secure multiparty computation, synthetic data, pii redaction, gdpr]
practice:
  - q: "State the definition of ε-differential privacy in words."
    solution: "A randomised mechanism M is ε-DP if, for any two datasets differing in one person's record and any set of outputs S, P[M(D) ∈ S] ≤ e^ε · P[M(D′) ∈ S]. Whether or not your data is included, the output distribution barely changes (by at most a factor e^ε), so an observer learns little about any individual. Smaller ε means stronger privacy."
  - q: "Why did removing names fail to anonymise datasets like the Netflix Prize or medical records?"
    solution: "Quasi-identifiers (zip code, birth date, gender, movie ratings with dates) can be linked with public auxiliary data to re-identify individuals: 87% of Americans are unique by zip + birth date + sex. High-dimensional data (ratings, location traces) is especially unique. De-identification without formal guarantees is vulnerable to linkage attacks."
interview:
  - q: "A hospital network wants to train a readmission model across hospitals without pooling patient data. Propose an approach."
    a: "Use federated learning: each hospital trains locally on its own data and sends only model updates to a coordinator, which aggregates them (FedAvg). Add secure aggregation so the coordinator only sees the sum of updates, never an individual hospital's. Add differential privacy (clipping each update plus calibrated Gaussian noise, at user or record level) to bound what the final model reveals, tracking the privacy budget ε across rounds with an accountant. Handle non-IID data across hospitals (FedProx, personalisation layers) and validate per site. Keep governance in place: data-use agreements, ethics approval, audit logs, and a threat model covering honest-but-curious and malicious participants. Evaluate the utility loss from DP, choose ε with stakeholders, and test memorisation with membership inference before release. TEEs or SMPC can support evaluation on joint test sets."
quiz:
  - kind: mcq
    prompt: "In differential privacy, a smaller epsilon means:"
    options: ["Weaker privacy", "Stronger privacy (outputs depend less on any individual)", "Faster training", "More accuracy"]
    answer: 1
    explanation: "Typically more noise."
  - kind: mcq
    prompt: "DP-SGD protects privacy by:"
    options: ["Encrypting the model", "Clipping per-example gradients and adding Gaussian noise", "Removing names", "Using bigger batches only"]
    answer: 1
    explanation: "Bounded sensitivity + noise."
  - kind: numeric
    prompt: "Laplace mechanism for a counting query (sensitivity 1) at ε = 0.5: noise scale b = ?"
    answer: 2
    tolerance: 0
    explanation: "b = sensitivity/ε."
---

## [overview] The privacy toolbox

| Technique | Protects against | Trade-off |
|---|---|---|
| Data minimisation, access control, retention | over-collection, breaches | process discipline |
| De-identification / pseudonymisation | casual exposure | **not** robust to linkage |
| k-anonymity / l-diversity | linkage on quasi-identifiers | utility loss; weak for high-dimensional data |
| **Differential privacy (DP)** | inference about individuals (formal guarantee) | noise → utility loss; budget accounting |
| **Federated learning** | central data collection | updates can still leak → add DP/secure aggregation |
| Secure aggregation / **SMPC** | coordinator seeing individual inputs | communication overhead |
| **Homomorphic encryption** | compute on encrypted data | very high compute cost |
| Trusted execution environments (confidential computing) | infrastructure operator access | hardware trust, side channels |
| Synthetic data | sharing data | may leak if generator memorises; utility gaps |
| PII detection/redaction | LLM prompts, logs, training corpora | recall of detectors |

Regulations: GDPR (lawful basis, purpose limitation, data subject rights), HIPAA, CCPA; DPIAs for high-risk processing.

## [why] Why this matters for AI engineers

- Models memorise: LLMs can regurgitate training data; small models leak membership.
- Many valuable datasets (health, finance, behaviour) are only usable with strong privacy guarantees.
- Privacy failures carry legal penalties and destroy trust.

## [intuition] The intuition

Differential privacy is a promise to each person: "the result would look almost the same if you hadn't joined." It's achieved by adding just enough noise to hide any one person's influence while large patterns (averages over thousands) still shine through. The privacy budget ε is how much each question is allowed to reveal; every query spends some.

## [technical] How it works

- **Laplace mechanism**: release f(D) + Lap(Δf/ε), where sensitivity Δf = max change from one record.
- **Gaussian mechanism**: (ε, δ)-DP with σ ∝ Δf·√(2 ln(1.25/δ))/ε.
- **Composition**: budgets add up across queries (basic), tighter with advanced/RDP accountants.
- **DP-SGD**: per-example gradient clipping to norm C, add N(0, σ²C²) to the summed gradient, track ε with a moments/RDP accountant (Opacus, TensorFlow Privacy).
- **LLM pipelines**: redact PII before prompts and logs, avoid training on user data without consent, dedupe and scrub training corpora, test extraction attacks.

```pysnippet
from opacus import PrivacyEngine
engine = PrivacyEngine()
model, optimizer, loader = engine.make_private_with_epsilon(module=model, optimizer=optimizer, data_loader=loader,
                                                            target_epsilon=3.0, target_delta=1e-5, epochs=10, max_grad_norm=1.0)
# ... train normally ...; print(engine.get_epsilon(1e-5))
# PII redaction: presidio_analyzer.AnalyzerEngine().analyze(text, language="en") -> presidio_anonymizer
```

## [simple] A simple program to start with

Add a little noise to a result, so nobody can learn a secret about one person.

```python
import random
random.seed(1)

salaries = [30, 40, 50, 60, 70]
real_average = sum(salaries) / len(salaries)

for i in range(3):
    print("Shown:", round(real_average + random.uniform(-3, 3), 1))
print("Real (kept secret):", real_average)
```

```output
Shown: 47.8
Shown: 52.1
Shown: 51.6
Real (kept secret): 50.0
```

**What it does:** The shown number is close enough to be useful, but not exact. So comparing two reports does not show the salary of a person who has just joined. The careful version of this idea is **differential privacy**.

## [example] Worked example: DP count

True count of patients with condition = 1,000. ε = 0.5 → Laplace scale 2 → mean absolute error 2 (std ≈ 2.8). Useful. For a group of 5 patients, the same noise is an error of about 40% — DP protects small groups precisely by making them unreliable.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Linkage attack: 'anonymised' records re-identified by quasi-identifiers
n = 5000
zipc = rng.integers(10000, 10100, n)
birth_year = rng.integers(1940, 2005, n)
sex = rng.integers(0, 2, n)
qi = np.c_[zipc, birth_year, sex]
_, counts = np.unique(qi, axis=0, return_counts=True)
print(f"records unique on (zip, birth year, sex): {np.mean(counts == 1) * len(counts) / n:.0%} of {n} people -> linkable to a voter roll")
# k-anonymity by generalisation: zip -> 3-digit prefix, birth year -> decade
gen = np.c_[zipc // 100, birth_year // 10, sex]
_, c2 = np.unique(gen, axis=0, return_counts=True)
print(f"after generalisation, smallest group size k = {c2.min()} (k-anonymity), but rich data (e.g. ratings) defeats this")

# 2) Laplace mechanism for counts and the privacy-utility trade-off
def dp_count(true_count, eps):
    return true_count + rng.laplace(0, 1 / eps)
for eps in (0.1, 0.5, 1.0, 5.0):
    errs = [abs(dp_count(1000, eps) - 1000) for _ in range(2000)]
    print(f"eps {eps:4.1f}: noise scale {1 / eps:5.1f}, mean abs error {np.mean(errs):5.2f} on 1000, i.e. {np.mean(errs) / 5:.0%} on a group of 5")

# 3) Composition: answering many queries spends budget
print(f"\n10 queries at eps 0.5 each -> total eps {10 * 0.5} (basic composition); answer fewer, coarser queries")

# 4) DP-SGD for logistic regression: clip per-example gradients, add Gaussian noise
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
X = (X - X.mean(0)) / X.std(0)
X = np.c_[X, np.ones(len(X))]
idx = rng.permutation(len(y))
tr, te = idx[:400], idx[400:]
def dp_sgd(noise_multiplier, clip=1.0, epochs=30, lr=0.5, batch=50):
    w = np.zeros(X.shape[1])
    r = np.random.default_rng(1)
    for _ in range(epochs):
        for s in range(0, len(tr), batch):
            b = tr[r.permutation(len(tr))[:batch]]
            p = 1 / (1 + np.exp(-X[b] @ w))
            g = (p - y[b])[:, None] * X[b]                         # per-example gradients
            g = g / np.maximum(1, np.linalg.norm(g, axis=1, keepdims=True) / clip)                    # clip each to norm <= C
            noisy = g.sum(0) + r.normal(0, noise_multiplier * clip, g.shape[1])                        # add noise to the sum
            w -= lr * noisy / batch
    return np.mean(((X[te] @ w) > 0) == y[te])
print(f"\n{'noise multiplier':>16s} {'test accuracy':>14s}   (more noise = stronger privacy, lower epsilon)")
for nm in (0.0, 0.5, 1.0, 2.0, 4.0):
    print(f"{nm:16.1f} {dp_sgd(nm):14.3f}")
print("(computing the exact epsilon needs a privacy accountant, e.g. Opacus' RDP accountant, using sampling rate and steps)")

# 5) PII redaction before sending text to an LLM or logs
import re
text = "Patient Jane Roe, DOB 1984-03-12, phone 555-201-7788, email jane.roe@example.com, MRN 99231."
patterns = {"DATE": r"\b\d{4}-\d{2}-\d{2}\b", "PHONE": r"\b\d{3}-\d{3}-\d{4}\b", "EMAIL": r"[\w.+-]+@[\w-]+\.\w+", "MRN": r"\bMRN \d+\b"}
for label, pat in patterns.items():
    text = re.sub(pat, f"<{label}>", text)
print("\nredacted:", text, " <- note the NAME was missed: regexes are not enough; use NER-based detectors too")
```

## [mistakes] Common mistakes

- **Equating removing names with anonymisation.**
- **Picking ε without accounting** for composition across queries/epochs.
- **Federated learning assumed private by default** (updates leak without DP/secure aggregation).
- **Synthetic data shared without privacy evaluation.**
- **Sending raw PII to third-party APIs or logs.**
- **DP on tiny datasets** where noise destroys utility — consider other controls.

## [summary] Key takeaways

- Naive anonymisation fails against linkage; quasi-identifiers make people unique.
- Differential privacy offers formal guarantees via calibrated noise and budget accounting; DP-SGD brings it to training.
- Combine techniques: minimisation, FL + secure aggregation + DP, encryption/TEEs, and PII redaction.
- Privacy has a utility cost — choose ε and controls with stakeholders and test leakage empirically.
