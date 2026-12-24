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

### How it works inside

Below is the checks a pipeline can make before it releases a model, which you can run in the browser.
