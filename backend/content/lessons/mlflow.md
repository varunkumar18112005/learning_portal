---
slug: mlflow
summary: MLflow is the most widely used open-source platform for managing the ML lifecycle. It covers experiment tracking (parameters, metrics, artifacts, tags), autologging, comparing runs, the model format with signatures and environments, the model registry with versions, aliases and promotion, serving, and LLM features such as tracing, prompt versioning and GenAI evaluation. This lesson also covers deployment architecture (tracking server, backend store, artifact store) and good tracking practices. A minimal experiment tracker and registry with MLflow's concepts is implemented and used for a real hyperparameter search.
difficulty: intermediate
minutes: 45
prerequisites: [model-serialization, cross-validation]
visualizations: []
next: model-versioning
tags: [mlflow, experiment tracking, model registry, runs, metrics, artifacts, autolog, model signature, aliases, reproducibility, mlflow tracing, llm evaluation]
practice:
  - q: "What should you log for every training run to make it reproducible and comparable?"
    solution: "Parameters (hyperparameters, feature set, preprocessing options), the code version (git commit, dirty flag), the data version (dataset hash or snapshot ID, row counts), the environment (requirements or a container image digest), random seeds, metrics (training, validation and test, per epoch and final; slice metrics), artifacts (the model with its signature and input example, plots like confusion matrices and curves, evaluation reports), and tags (owner, purpose, ticket). Autologging covers much of this for common libraries."
  - q: "Why do registries use aliases (e.g. @champion) rather than hard-coding version numbers in serving?"
    solution: "Serving code loads 'models:/churn@champion'. Promoting a new version or rolling back is then a registry operation (move the alias), with no code change or redeploy of configuration. It decouples model lifecycle decisions from application releases, keeps an audit trail of which version held the alias when, and lets you run '@challenger' side by side for comparison."
interview:
  - q: "How would you set up MLflow for a team of 15 data scientists?"
    a: "Deploy a central tracking server (or use a managed MLflow on Databricks, SageMaker or Azure ML) with a production database backend (PostgreSQL) and an object-store artifact root (S3, GCS or Azure Blob), behind SSO and auth, with backups. Define conventions: one experiment per problem, required tags (owner, dataset version, git SHA), autologging enabled, standard metric names, evaluation reports logged as artifacts, and models logged with signatures and input examples. Use the model registry with aliases (champion and challenger) and permissions on who can promote, integrated into CI so that gated evaluations register candidates and promotions are auditable. Serving resolves models via aliases. Add tracing and evaluation for LLM applications. Clean up stale runs and artifacts with retention policies, and document the workflow in templates or a project cookiecutter."
quiz:
  - kind: mcq
    prompt: "In MLflow, a 'run' records:"
    options: ["Only the final model", "Parameters, metrics, artifacts and tags for one execution", "Only code", "Cluster logs"]
    answer: 1
    explanation: "Runs belong to experiments."
  - kind: mcq
    prompt: "A model signature describes:"
    options: ["The author", "The model's input and output schema", "The GPU type", "The license"]
    answer: 1
    explanation: "Used to validate inputs at serving time."
  - kind: mcq
    prompt: "The MLflow model registry provides:"
    options: ["Data labelling", "Versioned models with aliases/tags, lineage to runs, and promotion workflows", "Hyperparameter search algorithms", "Feature stores"]
    answer: 1
    explanation: "Central model lifecycle."
---

## [overview] What is MLflow?

| Component | What it does |
|---|---|
| **Tracking** | log params, metrics (with steps), artifacts, tags per run; UI to compare |
| **Autolog** | `mlflow.autolog()` for sklearn, PyTorch Lightning, XGBoost, transformers… |
| **Models** | standard format (`MLmodel` file) with flavours, **signature**, input example, environment |
| **Model Registry** | versions, **aliases** (`@champion`), tags, descriptions, lineage to runs |
| **Serving** | `mlflow models serve`, build Docker images, deploy to cloud platforms |
| **GenAI** | tracing of LLM/agent calls, prompt registry, evaluation with LLM judges |

Architecture: client SDK → tracking server → backend store (SQL DB for metadata) + artifact store (S3/GCS/Blob/local).

## [why] Why this matters for AI engineers

- Without tracking, results are lost in notebooks and nobody can answer "which data and code produced the production model?"
- Registries are the hand-off point between training and deployment.
- MLflow is available standalone and inside Databricks, Azure ML and SageMaker.

## [intuition] The intuition

MLflow is a lab notebook that fills itself in. Each experiment run gets a page: the settings you used, the scores you got, the charts and the trained model. The registry is the shelf of approved models, each with a version label and a sticky note ("champion") saying which one is in use.

## [technical] How it works

```pysnippet
import mlflow, mlflow.sklearn
from mlflow.models import infer_signature
mlflow.set_tracking_uri("http://mlflow.internal:5000")
mlflow.set_experiment("churn")
with mlflow.start_run(run_name="rf-depth8") as run:
    mlflow.set_tags({"git_sha": GIT_SHA, "data_version": "2025-06-01"})
    mlflow.log_params({"n_estimators": 300, "max_depth": 8})
    model.fit(X_train, y_train)
    mlflow.log_metric("val_auc", auc)
    for epoch, loss in enumerate(losses):
        mlflow.log_metric("train_loss", loss, step=epoch)
    mlflow.log_artifact("reports/confusion_matrix.png")
    mlflow.sklearn.log_model(model, name="model", signature=infer_signature(X_val, model.predict_proba(X_val)),
                             input_example=X_val[:5], registered_model_name="churn")
client = mlflow.MlflowClient()
client.set_registered_model_alias("churn", "champion", version=7)
model = mlflow.pyfunc.load_model("models:/churn@champion")
runs = mlflow.search_runs(experiment_names=["churn"], filter_string="metrics.val_auc > 0.85", order_by=["metrics.val_auc DESC"])
```

## [simple] A simple program to start with

MLflow writes down every experiment, so you can find the best one later.

```python
runs = []

def log_run(depth, accuracy):
    runs.append({"depth": depth, "accuracy": accuracy})

log_run(depth=2, accuracy=0.81)
log_run(depth=5, accuracy=0.88)
log_run(depth=9, accuracy=0.84)

best = max(runs, key=lambda run: run["accuracy"])
print("Runs:", len(runs))
print("Best run:", best)
```

```output
Runs: 3
Best run: {'depth': 5, 'accuracy': 0.88}
```

**What it does:** Without notes, you soon forget which setting gave 0.88. MLflow saves settings, results and the model file, and shows them on a web page.

## [example] Worked example: choosing a run

Search finds 24 runs; top by val AUC: run A 0.871 (depth 12, train AUC 0.99), run B 0.868 (depth 6, train AUC 0.90). Given the small validation gap, B is preferable (less overfit, smaller, faster) — tracking both train and val metrics makes this visible.

## [python] In code

### Track experiments with MLflow

Install it first with `pip install mlflow scikit-learn`.

```python
import mlflow
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

mlflow.set_experiment("wine")
for depth in [1, 3, 5]:
    with mlflow.start_run(run_name=f"depth-{depth}"):
        model = RandomForestClassifier(max_depth=depth, random_state=0)
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)

        mlflow.log_param("max_depth", depth)
        mlflow.log_metric("accuracy", accuracy)
        print("depth", depth, "accuracy", round(accuracy, 3))
```

Then look at all your runs side by side:

```bash
mlflow ui       # open http://127.0.0.1:5000
```

## [python_full] How it works inside

Below is a tiny experiment tracker that shows the idea and runs in the browser.

```python
import json, time, uuid, hashlib
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

class Tracker:
    """A minimal MLflow-like tracker: experiments -> runs (params, metrics, tags, artifacts) + a registry with aliases."""
    def __init__(self):
        self.runs, self.registry, self.aliases = [], {}, {}
    def start_run(self, experiment, name, tags=None):
        run = {"id": uuid.uuid4().hex[:8], "experiment": experiment, "name": name, "params": {}, "metrics": {}, "history": {},
               "tags": tags or {}, "artifacts": {}, "start": time.time()}
        self.runs.append(run)
        return run
    def log_params(self, run, **p):
        run["params"].update(p)
    def log_metric(self, run, key, value, step=None):
        run["metrics"][key] = float(value)
        run["history"].setdefault(key, []).append((step, float(value)))
    def log_artifact(self, run, name, content):
        run["artifacts"][name] = content
    def search(self, experiment, where=lambda r: True, order_by=None):
        rs = [r for r in self.runs if r["experiment"] == experiment and where(r)]
        return sorted(rs, key=lambda r: -r["metrics"][order_by]) if order_by else rs
    def register(self, name, run):
        versions = self.registry.setdefault(name, [])
        versions.append({"version": len(versions) + 1, "run_id": run["id"]})
        return len(versions)
    def set_alias(self, name, alias, version):
        self.aliases[(name, alias)] = version
    def resolve(self, uri):                                   # "models:/name@alias"
        name, alias = uri.split("/")[1].split("@")
        v = self.aliases[(name, alias)]
        return next(x for x in self.registry[name] if x["version"] == v)

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
data_version = hashlib.sha256(X.tobytes()).hexdigest()[:10]
mlf = Tracker()
for depth in (2, 4, 8, None):
    for n in (20, 200):
        run = mlf.start_run("cancer", f"rf-d{depth}-n{n}", tags={"data_version": data_version, "git_sha": "abc1234"})
        mlf.log_params(run, max_depth=depth, n_estimators=n, seed=0)
        model = RandomForestClassifier(n_estimators=n, max_depth=depth, random_state=0).fit(Xtr, ytr)
        mlf.log_metric(run, "train_auc", roc_auc_score(ytr, model.predict_proba(Xtr)[:, 1]))
        mlf.log_metric(run, "val_auc", roc_auc_score(yva, model.predict_proba(Xva)[:, 1]))
        mlf.log_artifact(run, "signature.json", json.dumps({"inputs": f"float[{X.shape[1]}]", "outputs": "float[2] probabilities"}))

print(f"{'run':14s} {'train_auc':>9s} {'val_auc':>8s} {'gap':>6s}")
for r in mlf.search("cancer", order_by="val_auc"):
    print(f"{r['name']:14s} {r['metrics']['train_auc']:9.4f} {r['metrics']['val_auc']:8.4f} {r['metrics']['train_auc'] - r['metrics']['val_auc']:6.4f}")

print("all val AUCs lie within 0.005 of each other - on 171 validation rows that is noise, so a smaller/faster model is a fair pick")

best = mlf.search("cancer", order_by="val_auc")[0]
v1 = mlf.register("cancer-rf", mlf.search("cancer", lambda r: r["params"]["max_depth"] == 2 and r["params"]["n_estimators"] == 20)[0])
v2 = mlf.register("cancer-rf", best)
mlf.set_alias("cancer-rf", "champion", v1)
print("\nserving models:/cancer-rf@champion ->", mlf.resolve("models:/cancer-rf@champion"))
mlf.set_alias("cancer-rf", "champion", v2)
print("after promotion           ->", mlf.resolve("models:/cancer-rf@champion"))
mlf.set_alias("cancer-rf", "champion", v1)
print("rollback = move the alias ->", mlf.resolve("models:/cancer-rf@champion"))
print("lineage of v2:", {k: best[k] for k in ("id", "name", "params", "tags")})
```

## [mistakes] Common mistakes

- **Logging only the final metric** (no params, data version or git SHA) → unreproducible.
- **Local `mlruns/` folders** on laptops instead of a shared server.
- **Models without signatures/input examples** → serving-time schema bugs.
- **Hard-coding model versions** in serving instead of aliases.
- **Choosing runs by test-set metrics** repeatedly (test-set overfitting).
- **Logging secrets or PII** in params/artifacts.

## [summary] Key takeaways

- MLflow tracks runs (params, metrics, artifacts, tags) and compares them in a UI or via search.
- The model format adds signatures and environments; the registry adds versions, aliases and lineage.
- Serve via aliases (`models:/name@champion`) so promotion and rollback are registry operations.
- Run a shared tracking server with SQL + object storage, conventions and access control.
