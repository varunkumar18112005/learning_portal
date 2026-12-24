---
slug: model-versioning
summary: Model versioning makes every deployed model identifiable, reproducible and reversible. Learn what a model version really consists of (code, data, config, environment, weights), version identifiers (semantic versions, content hashes, registry versions and aliases), lineage and provenance, model cards, storage and promotion workflows (dev, staging, production), compatibility of input/output contracts, running versions side by side (A/B and shadow), rollback, and retention. A content-addressed model store with lineage, contract compatibility checks and an immutable promotion log is implemented.
difficulty: intermediate
minutes: 35
prerequisites: [mlflow, data-versioning]
visualizations: []
next: model-monitoring
tags: [model versioning, model registry, lineage, provenance, semantic versioning, content hashing, model card, rollback, champion challenger, reproducibility, governance]
practice:
  - q: "Two training runs used identical code and hyperparameters but produced different models. List possible reasons and how versioning prevents confusion."
    solution: "Different data snapshots (new rows, changed labels), unpinned dependency versions, non-deterministic GPU operations, different random seeds, or data ordering and sharding. Versioning the full tuple (code commit, data snapshot hash, config, environment image digest, seed) and storing the content hash of the resulting weights makes each model uniquely identifiable and explains any differences. Deterministic settings reduce, but don't always eliminate, variation."
  - q: "When should a model version change be 'major' in semantic versioning terms?"
    solution: "When the contract changes incompatibly: new required input features, removed or renamed features, a changed output meaning or format (e.g. probabilities to labels, new class set), or changed units. Clients must then update. 'Minor' covers compatible changes (retraining on new data with the same contract, new optional inputs), and 'patch' covers fixes with no behavioural contract change (e.g. a packaging fix)."
interview:
  - q: "An auditor asks you to explain a credit decision made 8 months ago. What must your versioning system provide?"
    a: "For the specific prediction you need the request ID linked to the model version that served it (logged at inference along with input features or a feature snapshot reference, the output and the threshold). From that version, the registry gives lineage: the training run, code commit, data snapshot IDs (with retained or reconstructible data), feature definitions and versions, preprocessing config, environment image digest, evaluation reports, fairness analyses, the model card, and approval records (who promoted it and when). The artifact itself must be retained and loadable, so you can re-run the exact prediction and produce explanations (e.g. SHAP values). Retention policies must match regulatory requirements, and logs and artifacts must be immutable or tamper-evident."
quiz:
  - kind: mcq
    prompt: "A complete model version should be traceable to:"
    options: ["Only the weights file", "Code, data, config, environment and the resulting weights", "The data scientist's laptop", "The deployment date only"]
    answer: 1
    explanation: "Full lineage."
  - kind: mcq
    prompt: "Content-addressed storage identifies an artifact by:"
    options: ["Its filename", "A hash of its bytes, so identical content has the same ID", "Upload time", "Its size"]
    answer: 1
    explanation: "Immutable and deduplicated."
  - kind: mcq
    prompt: "A model card documents:"
    options: ["Only accuracy", "Intended use, data, metrics (incl. slices), limitations and ethical considerations", "GPU drivers", "API keys"]
    answer: 1
    explanation: "Transparency and governance."
---

## [overview] What is model versioning?

A model version = **(code commit, data snapshot, config, environment, seed) → weights + metadata**, with a stable identifier and lineage.

| Identifier | Example | Use |
|---|---|---|
| Semantic version | `churn 2.3.1` | communicates contract compatibility |
| Registry version | `churn v17` | monotonically increasing per model name |
| Alias / stage | `@champion`, `@challenger`, staging/production | what serving loads |
| Content hash | `sha256:9f2c…` | immutable identity, integrity, dedup |
| Run ID | `mlflow run 3c53…` | link to training details |

Artefacts around a version: model card, evaluation report, signature/contract, approval record, deployment history.

## [why] Why this matters for AI engineers

- Rollbacks need an exact previous artifact — fast.
- Debugging production issues requires knowing exactly which model (and data) produced each prediction.
- Regulation (EU AI Act, model risk management such as SR 11-7) requires documentation and traceability.

## [intuition] The intuition

Software teams wouldn't ship code without git tags; models deserve the same. But a model is "compiled" from code **and** data, so its version must record both — like a wine label listing the vineyard, the year and the barrel, not just the bottle number.

## [technical] How it works

- **Lineage capture**: log git SHA, data snapshot IDs (DVC/lakeFS/Delta time travel), feature definitions version, config, container digest, seed.
- **Immutable storage**: write-once artifact stores; content hashes verified at load.
- **Contracts**: input/output schemas; compatibility checks (added optional field OK, removed field breaks).
- **Promotion**: candidate → staging → production via gated workflows; aliases moved, never artifacts overwritten.
- **Side-by-side**: champion/challenger, shadow, A/B by version label; log the version on every prediction.
- **Retention**: keep production versions and their data for audit windows; prune experiments.
- **Documentation**: model cards (intended use, training data, metrics by slice, limitations).

## [simple] A simple program to start with

Give each model a version, so you know which one is in use and can go back.

```python
models = {
    "v1": {"accuracy": 0.90},
    "v2": {"accuracy": 0.85},
}
live = "v2"
print("Live:", live, models[live])

if models["v2"]["accuracy"] < models["v1"]["accuracy"]:
    live = "v1"
    print("v2 is worse, go back to", live)
```

```output
Live: v2 {'accuracy': 0.85}
v2 is worse, go back to v1
```

**What it does:** We keep the old model and its score. When the new one is worse, going back takes one line. Without versions, the old model would be lost.

## [example] Worked example: compatibility

v2 contract inputs: `{age: int, income: float, region: str}`. v3 adds optional `tenure: int = 0` → minor (2→3 minor bump, compatible). v4 renames `income` → `annual_income` → **major** (clients break). v4 should be released as `3.0.0`-style major with a migration period (serve both routes).

## [python_full] Full program (longer)

```python
import hashlib, json, time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

class ModelStore:
    """Content-addressed, immutable model store with lineage, contracts, aliases and an append-only audit log."""
    def __init__(self):
        self.blobs, self.versions, self.aliases, self.audit = {}, {}, {}, []
    def put(self, name, weights, lineage, contract):
        blob = json.dumps({k: np.asarray(v).tolist() for k, v in weights.items()}, sort_keys=True).encode()
        digest = "sha256:" + hashlib.sha256(blob).hexdigest()[:16]
        self.blobs.setdefault(digest, blob)                          # identical content stored once
        vs = self.versions.setdefault(name, [])
        v = len(vs) + 1
        vs.append({"version": v, "digest": digest, "lineage": lineage, "contract": contract, "created": "2025-06-0" + str(v)})
        self.audit.append(("register", name, v, digest))
        return v
    def set_alias(self, name, alias, version, who):
        self.audit.append(("alias", name, alias, self.aliases.get((name, alias)), "->", version, "by", who))
        self.aliases[(name, alias)] = version
    def load(self, name, alias):
        rec = self.versions[name][self.aliases[(name, alias)] - 1]
        blob = self.blobs[rec["digest"]]
        assert "sha256:" + hashlib.sha256(blob).hexdigest()[:16] == rec["digest"], "integrity check failed"
        return rec, {k: np.array(v) for k, v in json.loads(blob).items()}

def compatibility(old, new):
    """Classify a contract change: patch / minor (compatible) / major (breaking)."""
    o, n = old["inputs"], new["inputs"]
    removed = [k for k in o if k not in n]
    changed = [k for k in o if k in n and o[k]["type"] != n[k]["type"]]
    new_required = [k for k in n if k not in o and n[k].get("required", True)]
    if removed or changed or new_required or old["outputs"] != new["outputs"]:
        return "MAJOR", {"removed": removed, "type_changed": changed, "new_required": new_required}
    if any(k not in o for k in n):
        return "MINOR", {"new_optional": [k for k in n if k not in o]}
    return "PATCH", {}

X, y = load_breast_cancer(return_X_y=True)
store = ModelStore()
contract_v1 = {"inputs": {"features": {"type": "float[30]"}}, "outputs": "probability"}
for i, (rows, C) in enumerate([(400, 1.0), (569, 1.0), (569, 1.0)]):
    m = LogisticRegression(C=C, max_iter=5000).fit(X[:rows] / X.max(0), y[:rows])
    lineage = {"git_sha": "abc1234", "data_snapshot": f"rows[:{rows}]", "config": {"C": C}, "image": "sha256:img42", "seed": 0}
    v = store.put("cancer-lr", {"coef": m.coef_.round(8), "intercept": m.intercept_.round(8)}, lineage, contract_v1)
    print(f"registered v{v}: digest {store.versions['cancer-lr'][-1]['digest']} lineage data={lineage['data_snapshot']}")
print(f"3 versions, {len(store.blobs)} unique blobs (v3 retrained identically -> same content hash, stored once)")

store.set_alias("cancer-lr", "champion", 1, "alice")
store.set_alias("cancer-lr", "champion", 2, "ci-gate")
rec, w = store.load("cancer-lr", "champion")
print(f"\nchampion -> v{rec['version']} ({rec['digest']}), data {rec['lineage']['data_snapshot']}")
store.set_alias("cancer-lr", "champion", 1, "oncall-bob")                          # rollback
print("after rollback champion ->", store.load("cancer-lr", "champion")[0]["version"])
store.blobs[store.versions["cancer-lr"][0]["digest"]] = b'{"coef": [[0]], "intercept": [0]}'   # simulate corruption
try:
    store.load("cancer-lr", "champion")
except AssertionError as e:
    print("load refused:", e)

print("\naudit log:")
[print("  ", *entry) for entry in store.audit]

v2 = {"inputs": {"age": {"type": "int"}, "income": {"type": "float"}, "region": {"type": "str"}}, "outputs": "probability"}
v3 = {"inputs": {**v2["inputs"], "tenure": {"type": "int", "required": False}}, "outputs": "probability"}
v4 = {"inputs": {"age": {"type": "int"}, "annual_income": {"type": "float"}, "region": {"type": "str"}, "tenure": {"type": "int", "required": False}}, "outputs": "probability"}
print("\nv2 -> v3:", compatibility(v2, v3))
print("v3 -> v4:", compatibility(v3, v4))
```

## [mistakes] Common mistakes

- **Versioning weights only**, not data/config/environment.
- **Overwriting artifacts in place** ("model_final_v2_new.pkl") instead of immutable versions.
- **Not logging the model version with each prediction.**
- **Breaking input contracts** without a major version and migration path.
- **Deleting old versions** that are needed for rollback or audit.
- **Manual, unrecorded promotions.**

## [summary] Key takeaways

- A model version ties weights to code, data, config, environment and seed — with full lineage.
- Use immutable, content-addressed artifacts; promote by moving aliases; log versions per prediction.
- Semantic versioning communicates contract compatibility; check it automatically.
- Model cards, audit logs and retention policies support governance and rollback.
