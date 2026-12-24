---
slug: ci-cd
summary: CI/CD automates testing and releasing software. For ML it must also validate data and models, so that every change is tested, every model is evaluated against quality gates, and releases are reproducible and reversible. Learn continuous integration (linting, type checks, unit and integration tests, data validation, training smoke tests), continuous delivery and deployment (building images, registries, staged rollouts, canary and shadow deployments, rollback) and ML-specific gates (metric thresholds against the production model, fairness slices, latency budgets). Pipelines are shown with GitHub Actions. A quality-gate evaluator and a canary analysis with statistical checks are implemented.
difficulty: intermediate
minutes: 45
prerequisites: [docker, git]
visualizations: []
next: mlflow
tags: [ci cd, continuous integration, continuous delivery, github actions, model quality gates, canary deployment, shadow deployment, rollback, testing ml, data validation, gitops]
practice:
  - q: "List tests that belong in CI for an ML training and serving repo."
    solution: "Code: lint, format and type checks; unit tests for feature transforms and pre/post-processing; API contract tests (schemas). Data: schema and expectation checks on sample or new data (types, ranges, null rates, label distribution). Model: a training smoke test on a tiny sample (the loss decreases and it runs end to end), golden-input prediction tests for the saved artifact, an evaluation against fixed test sets with metric thresholds and comparison to production, slice and fairness checks, and a latency or size budget. Integration: build the container and hit /health and /predict in a temporary environment. Security: dependency and image vulnerability scans and secret scanning."
  - q: "What is the difference between canary and shadow deployment for a new model?"
    solution: "In a canary, the new model serves a small percentage of real traffic and its responses reach users. You compare error rates, latency and business metrics to the current version, then ramp up or roll back. In shadow mode, the new model receives a copy of the traffic but its outputs are only logged, never returned. This is zero user risk and good for comparing predictions and latency, but you can't measure user-facing outcomes like clicks."
interview:
  - q: "Design the CI/CD pipeline for retraining and deploying a recommendation model weekly."
    a: "Trigger on a schedule or on data arrival. Validate the new data (schema, volumes, drift reports) and fail fast on anomalies. Train in a reproducible job (pinned image, data snapshot ID, seed, config in git), logging to the experiment tracker. Evaluate offline on a time-based holdout: ranking metrics, slices (new users, regions), calibration, latency and model size. Gate: the candidate must beat or match production within tolerance on primary metrics with no slice regression beyond a threshold, otherwise stop and alert. Register the model (MLflow registry) with lineage. CD: build and scan the serving image, deploy to staging, run integration and load tests, then shadow-deploy against live traffic and compare. Canary at 5%, with automated analysis of online metrics (CTR, latency, errors) for a fixed window, then progressive rollout. Automatic rollback on guardrail breaches. Everything is declarative (GitOps), and every deployed model is traceable to code commit, data snapshot and evaluation report."
quiz:
  - kind: mcq
    prompt: "A model quality gate in CI should:"
    options: ["Always pass", "Block promotion if the candidate's metrics fall below thresholds or regress vs production", "Only check code style", "Deploy directly to 100% traffic"]
    answer: 1
    explanation: "Automated evaluation before release."
  - kind: mcq
    prompt: "Shadow deployment:"
    options: ["Serves new model outputs to all users", "Runs the new model on mirrored traffic without affecting responses", "Deletes the old model", "Is a database backup"]
    answer: 1
    explanation: "Zero user impact comparison."
  - kind: mcq
    prompt: "GitOps means:"
    options: ["Using git for data only", "Declaring deployment state in git and having an agent reconcile the cluster to it", "Manual kubectl commands", "Committing models to git LFS"]
    answer: 1
    explanation: "Argo CD / Flux."
---

## [overview] What is CI/CD for ML?

```text
commit/PR ──► CI: lint · types · unit tests · data checks · train smoke test · eval gates · build image · scan
                     │ pass
                     ▼
              registry (image + model version) ──► CD: staging deploy · integration/load tests
                     ──► shadow ──► canary 5% ──► 25% ──► 100%      (auto-rollback on guardrails)
```

| ML-specific addition | Why |
|---|---|
| Data validation | bad data silently produces bad models |
| Model evaluation gates | code can pass tests while the model regresses |
| Comparison vs production (champion/challenger) | absolute thresholds aren't enough |
| Slice/fairness checks | averages hide regressions |
| Reproducibility (data/code/config versions) | audit and rollback |
| Continuous training (CT) | scheduled/triggered retraining pipelines |

Tools: GitHub Actions, GitLab CI, Jenkins, Azure DevOps; Argo CD/Flux (GitOps), Argo Rollouts/Flagger (canaries); Great Expectations/pandera (data tests); MLflow/W&B (tracking/registry); DVC (data versions).

## [why] Why this matters for AI engineers

- Manual model releases are slow, error-prone and unauditable.
- Quality gates catch regressions before users do; canaries limit blast radius.
- Regulated domains require traceability from prediction back to data and code.

## [intuition] The intuition

CI/CD is an assembly line with inspection stations. Every change passes the same inspections (tests, data checks, model scorecards). Only products that pass get shipped — first to a few customers (canary), then to everyone, with a big red "undo" button if complaints rise.

## [technical] How it works

```yaml
# .github/workflows/ml-ci.yml
name: ml-ci
on: [pull_request]
jobs:
  test-train-evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12", cache: pip}
      - run: pip install -r requirements.txt -r requirements-dev.txt
      - run: ruff check . && mypy src
      - run: pytest -q tests/unit
      - run: python -m src.validate_data --sample data/sample.parquet          # schema & expectations
      - run: python -m src.train --config configs/ci.yaml --max-rows 5000       # smoke training
      - run: python -m src.evaluate --candidate artifacts/model --baseline registry:prod --gates gates.yaml
      - uses: actions/upload-artifact@v4
        with: {name: eval-report, path: reports/}
  build:
    needs: test-train-evaluate
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t $REGISTRY/churn-api:${{ github.sha }} .
      - run: trivy image --exit-code 1 --severity CRITICAL $REGISTRY/churn-api:${{ github.sha }}
```

Secrets via the CI secret store/OIDC to cloud (no long-lived keys). Deployment via GitOps: CI updates the image tag in a deploy repo; Argo CD syncs.

## [simple] A simple program to start with

Each change goes through the same checks. If one fails, nothing goes live.

```python
def pipeline(tests_pass):
    print("1. Get the new code")
    if not tests_pass:
        print("2. Tests failed - STOP")
        return
    print("2. Tests passed")
    print("3. Put it on the website")

pipeline(tests_pass=True)
print()
pipeline(tests_pass=False)
```

```output
1. Get the new code
2. Tests passed
3. Put it on the website

1. Get the new code
2. Tests failed - STOP
```

**What it does:** The second change has a mistake, so it stops at step 2 and the users never see it. A tool such as GitHub Actions does this after every push.

## [example] Worked example: a gate decision

Production AUC 0.842; candidate 0.851 overall but 0.79 vs 0.83 on new users. Gate rules: overall ≥ prod − 0.005 ✔; no slice drops > 0.02 ✘ (−0.04) → **blocked**, with the slice report attached to the PR.

## [python] Pipelines in practice

### A first pipeline with GitHub Actions

Save this file as `.github/workflows/test.yml` in your repository. GitHub then runs your tests on every push.

```yaml
name: tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: pytest
```

### Release only when the tests pass

Add a second job under `jobs:`.

```yaml
  deploy:
    needs: test                                  # wait for the test job
    if: github.ref == 'refs/heads/main'          # only from the main branch
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: ./deploy.sh
        env:
          API_KEY: ${{ secrets.API_KEY }}        # stored in the repository settings
```

If `pytest` fails, `deploy` never starts.

## [python_full] How it works inside

Below is the checks a pipeline can make before it releases a model, which you can run in the browser.

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Quality gates: candidate vs production, overall and per slice, plus latency budget
GATES = {"min_auc": 0.80, "max_overall_drop": 0.005, "max_slice_drop": 0.02, "max_p95_ms": 50}
def evaluate_gates(cand, prod):
    results = []
    results.append(("absolute AUC >= 0.80", cand["auc"] >= GATES["min_auc"], f"{cand['auc']:.3f}"))
    results.append(("no overall regression", cand["auc"] >= prod["auc"] - GATES["max_overall_drop"], f"{cand['auc'] - prod['auc']:+.3f}"))
    for s in prod["slices"]:
        d = cand["slices"][s] - prod["slices"][s]
        results.append((f"slice '{s}' drop <= 0.02", d >= -GATES["max_slice_drop"], f"{d:+.3f}"))
    results.append(("p95 latency <= 50 ms", cand["p95_ms"] <= GATES["max_p95_ms"], f"{cand['p95_ms']} ms"))
    return results
prod = {"auc": 0.842, "slices": {"new users": 0.83, "returning": 0.85, "mobile": 0.84}, "p95_ms": 31}
cand = {"auc": 0.851, "slices": {"new users": 0.79, "returning": 0.87, "mobile": 0.85}, "p95_ms": 34}
res = evaluate_gates(cand, prod)
for name, ok, val in res:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} {val}")
print("DECISION:", "promote" if all(ok for _, ok, _ in res) else "BLOCK - see failed gates")

# 2) Automated canary analysis: compare error rates (two-proportion z-test) and latency over a window
def canary_analysis(base_err, can_err, n_base, n_can, base_lat, can_lat, alpha=0.01):
    e_b, e_c = rng.binomial(n_base, base_err) / n_base, rng.binomial(n_can, can_err) / n_can
    p = (e_b * n_base + e_c * n_can) / (n_base + n_can)
    se = np.sqrt(p * (1 - p) * (1 / n_base + 1 / n_can))
    z = (e_c - e_b) / se
    lb, lc = rng.lognormal(np.log(base_lat), 0.3, n_base), rng.lognormal(np.log(can_lat), 0.3, n_can)
    p95_b, p95_c = np.percentile(lb, 95), np.percentile(lc, 95)
    worse_err = z > 2.33                                   # one-sided at alpha = 0.01
    worse_lat = p95_c > 1.10 * p95_b
    verdict = "ROLLBACK" if worse_err or worse_lat else "PROMOTE to next step"
    return f"errors {e_b:.4f} -> {e_c:.4f} (z={z:+.2f}), p95 {p95_b:.0f} -> {p95_c:.0f} ms => {verdict}"
print("\ncanary (5% traffic, 1 hour):")
print("  healthy candidate :", canary_analysis(0.010, 0.010, 95000, 5000, 30, 30))
print("  error regression  :", canary_analysis(0.010, 0.018, 95000, 5000, 30, 30))
print("  latency regression:", canary_analysis(0.010, 0.010, 95000, 5000, 30, 36))
# Statistical power: how often is the 1.0% -> 1.8% error regression caught, by canary size? (200 repeated canaries)
for n in (500, 2000, 5000):
    caught = np.mean(["ROLLBACK" in canary_analysis(0.010, 0.018, 95000, n, 30, 30) for _ in range(200)])
    false_alarm = np.mean(["ROLLBACK" in canary_analysis(0.010, 0.010, 95000, n, 30, 30) for _ in range(200)])
    print(f"  canary with {n:5d} requests catches the regression {caught:.0%} of the time (false alarms on a healthy model {false_alarm:.0%})")

# 3) A data validation check that would run in CI
batch = {"age": rng.integers(18, 90, 1000).astype(float), "income": rng.normal(50000, 15000, 1000)}
batch["age"][:30] = np.nan
batch["income"][:5] = -1
checks = [("age null rate < 1%", np.isnan(batch["age"]).mean() < 0.01), ("income >= 0", (batch["income"] >= 0).all()),
          ("row count >= 500", len(batch["age"]) >= 500)]
print("\ndata validation:", [(n, "PASS" if ok else "FAIL") for n, ok in checks])
```

## [mistakes] Common mistakes

- **CI that tests code but never the model or data.**
- **Absolute metric thresholds only** — no comparison to production or slices.
- **Deploying straight to 100%** with no canary/shadow or rollback plan.
- **Underpowered canaries** (too little traffic/time to detect regressions).
- **Long-lived cloud keys in CI** instead of OIDC/short-lived credentials.
- **Non-reproducible training** in pipelines (unpinned data/code/environment).

## [summary] Key takeaways

- CI for ML = code tests + data validation + training smoke tests + model evaluation gates + security scans.
- CD ships immutable, versioned artifacts through staging, shadow, canary and progressive rollout.
- Gates compare to production and across slices; canaries need statistical power and auto-rollback.
- GitOps and lineage make releases auditable and reversible.
