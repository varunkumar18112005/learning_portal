---
slug: software-engineering
summary: Good software engineering turns fragile notebooks into reliable ML systems. Learn testing (pytest), clean code and refactoring, configuration management, logging, code review, CI, and the ML-specific practices — reproducibility, data and model tests, and avoiding training/serving skew.
difficulty: intermediate
minutes: 45
prerequisites: [python-functions, modules-packages, git]
visualizations: []
next: dsa
tags: [software engineering, testing, pytest, clean code, logging, configuration, ci, reproducibility, code quality]
practice:
  - q: "Write pytest tests for a function normalize(values) that scales a list to [0, 1]. Include an edge case."
    solution: "def test_normalize_range():\n    out = normalize([2, 4, 6])\n    assert out == [0.0, 0.5, 1.0]\ndef test_normalize_constant_input():\n    # all values equal: avoid division by zero\n    assert normalize([3, 3, 3]) == [0.0, 0.0, 0.0]\ndef test_normalize_empty():\n    with pytest.raises(ValueError):\n        normalize([])"
  - q: "Your model performs well offline but poorly in production. The training code computes text features in a notebook; the API reimplements them. What's likely wrong and how do you prevent it?"
    solution: "Training/serving skew: the two implementations differ (e.g. lowercasing, tokenisation, missing-value handling). Put preprocessing in one shared, tested module (or inside the serialised sklearn Pipeline) used by both training and serving, add a test that runs both paths on the same inputs and compares outputs, and log production feature distributions to compare with training."
  - q: "List what you'd log for every LLM call in a production app."
    solution: "Request ID, timestamp, model name/version, prompt template version, input and output token counts, latency (and time to first token), cost, finish reason, errors/retries, tool calls, and a reference to inputs/outputs (stored with privacy controls/redaction), plus user feedback when available. Use structured (JSON) logs."
interview:
  - q: "How do you test machine learning code?"
    a: "Layered: unit tests for deterministic logic (feature functions, parsers, metrics) with small fixtures; data tests for schemas, ranges, nulls and distributions (pandera/Great Expectations); model tests — training runs on a tiny dataset and overfits it, outputs have the right shape and range, invariance and directional tests (e.g. changing a name shouldn't change sentiment), and minimum-performance tests on a fixed evaluation set; integration tests for the API; and regression tests comparing a new model to the current one before deployment."
  - q: "What makes code maintainable?"
    a: "Small, single-purpose functions with clear names; explicit inputs/outputs instead of global state; consistent style enforced by formatters and linters (ruff, black); type hints; tests that document behaviour; configuration separated from code; meaningful errors and logs; minimal duplication; and code review. In ML, also reproducibility: versioned data, configs, seeds and environments."
quiz:
  - kind: mcq
    prompt: "A unit test should ideally be:"
    options: ["Slow and comprehensive", "Fast, isolated and deterministic", "Dependent on network APIs", "Run manually only"]
    answer: 1
    explanation: "Mock or fake external services."
  - kind: mcq
    prompt: "Training/serving skew means:"
    options: ["The model is too big", "Features are computed differently in training and in production", "Training takes longer than serving", "Using different GPUs"]
    answer: 1
    explanation: "Share preprocessing code to avoid it."
  - kind: mcq
    prompt: "Hyperparameters and paths should live in:"
    options: ["Hard-coded constants scattered in code", "Configuration files / settings objects, versioned with the code", "Environment-specific notebooks", "Comments"]
    answer: 1
    explanation: "e.g. YAML + pydantic settings, Hydra."
  - kind: mcq
    prompt: "Continuous integration (CI) typically:"
    options: ["Deploys every commit to production", "Runs tests, linters and type checks automatically on every push/PR", "Trains the largest model", "Replaces code review"]
    answer: 1
    explanation: "Catches problems before merging."
  - kind: mcq
    prompt: "Which logging approach is best for production services?"
    options: ["print statements", "Structured logs (e.g. JSON) with levels and request IDs", "No logging", "Writing to a local text file only"]
    answer: 1
    explanation: "Searchable and aggregatable."
---

## [overview] What is software engineering for AI?

**Software engineering** is the discipline of building software that is correct, maintainable and reliable over time — by teams, not just individuals. For AI engineers it means turning experiments into systems: code that others can read, test, run, deploy and debug months later.

Core practices:

| Practice | Tools |
|---|---|
| Version control and code review | Git, pull requests |
| Automated testing | pytest, hypothesis, pandera |
| Code quality | ruff (lint + format), black, mypy/pyright |
| Project structure and packaging | src layout, pyproject.toml |
| Configuration management | YAML/TOML + pydantic settings, Hydra |
| Logging and observability | logging (structured), metrics, tracing |
| Continuous integration/delivery | GitHub Actions, GitLab CI |
| Documentation | docstrings, README, ADRs, model cards |

## [why] Why this matters for AI engineers

- Most ML failures in production are **software failures**: preprocessing bugs, skew between training and serving, unhandled inputs, silent exceptions, dependency drift.
- **Reproducibility** — the ability to rebuild a model exactly — requires versioned code, configs, data and environments.
- **LLM applications** are software systems: prompts, tools, retrieval and evaluation all need testing and versioning.
- Teams hire AI engineers who ship maintainable systems, not just notebooks with good metrics.

## [intuition] The intuition

A notebook is a chef cooking a great meal once. Software engineering is running a restaurant: written recipes (code and configs), quality checks on ingredients (data validation), taste tests before serving (tests and evaluation), a kitchen log (logging), and the ability for any trained cook to reproduce the dish on a busy Saturday.

## [technical] How it works

### Testing with pytest

```pysnippet
# tests/test_features.py
import pytest
from mlproj.features import clean_text

@pytest.mark.parametrize("raw, expected", [
    ("  Hello WORLD ", "hello world"),
    ("multiple   spaces", "multiple spaces"),
    ("", ""),
])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected

def test_clean_text_rejects_none():
    with pytest.raises(TypeError):
        clean_text(None)
```

Fixtures (`@pytest.fixture`) provide shared test data; `tmp_path` gives temporary directories; mocks/fakes replace LLM APIs and databases.

### What to test in ML systems

1. **Unit tests**: feature functions, parsers, metrics, prompt builders.
2. **Data tests**: schema, types, ranges, null rates, uniqueness, label distribution.
3. **Model tests**:
   - smoke test: train on a tiny dataset, loss decreases / it can overfit 10 examples;
   - output contracts: shapes, probability ranges, no NaNs;
   - behavioural tests: invariance (irrelevant changes don't change predictions), directional expectations, minimum functionality cases;
   - performance gate: metric on a fixed eval set ≥ threshold and not worse than production.
4. **Integration/API tests**: endpoints, auth, error handling.

### Clean code

- Functions that do one thing, with descriptive names and few parameters.
- No magic numbers; named constants or config.
- Pure functions where possible; side effects (I/O) at the edges.
- DRY (don't repeat yourself) — but don't abstract prematurely.
- Consistent formatting via tools, not debates (`ruff format`, `ruff check --fix`).
- Refactor in small steps with tests as a safety net.

### Configuration

Separate **what changes between runs** (hyperparameters, paths, model names) from code:

```pysnippet
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_path: str = "models/latest.joblib"
    threshold: float = 0.5
    openai_api_key: str          # read from the environment, never hard-coded
```

Log the full resolved config with every experiment.

### Logging

```pysnippet
import logging
logger = logging.getLogger(__name__)
logger.info("prediction served", extra={"request_id": rid, "latency_ms": 42, "model": "v3"})
```

Use levels (DEBUG/INFO/WARNING/ERROR), structured JSON logs in services, request IDs for tracing, and never log secrets or raw personal data.

### Reproducibility checklist

Pinned environment (lock file / Docker image), git commit hash, config file, data version/hash, random seeds, hardware notes — recorded by an experiment tracker (MLflow, W&B).

### CI pipeline

On every pull request: install from the lock file → lint/format check → type check → unit and data tests → small training smoke test → build Docker image. On merge to main: deploy to staging, run integration tests and evaluation gates, then promote.

### Avoiding training/serving skew

One shared preprocessing module (or a serialised pipeline containing preprocessing), the same library versions in training and serving images, and monitoring of live feature distributions.

## [example] Worked example: hardening a notebook model

1. **Extract** feature code into `features.py` functions; write 8 unit tests including edge cases (empty text, emoji, missing fields).
2. **Wrap** preprocessing + model in a scikit-learn `Pipeline`, so serving uses the identical transformation.
3. **Config**: move thresholds and paths into `config.yaml` loaded by a pydantic settings class.
4. **Data tests**: assert the training data's schema and that label prevalence is between 5% and 20%.
5. **Model gate**: CI trains on a 1% sample in 2 minutes and checks AUC > 0.70; the nightly full run must not drop more than 1 point below production.
6. **Logging**: the API logs request ID, model version, latency and prediction (no raw text).
7. **Result**: the next bug (a changed upstream column name) is caught by the data test in CI instead of by customers.

## [python] In code

```python
import io, json, logging, random
import numpy as np

# --- Code under test --------------------------------------------------------
def normalize(values):
    """Scale numbers to [0, 1]. Constant input maps to zeros; empty input is an error."""
    if not values:
        raise ValueError("values must be non-empty")
    lo, hi = min(values), max(values)
    if hi == lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]

def clean_text(text):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return " ".join(text.lower().split())

# --- A tiny pytest-style test runner (use real pytest in projects) -----------
def run_tests(tests):
    passed = 0
    for test in tests:
        try:
            test(); passed += 1; print(f"PASS {test.__name__}")
        except Exception as e:
            print(f"FAIL {test.__name__}: {type(e).__name__} {e}")
    print(f"{passed}/{len(tests)} passed")

def test_normalize_range():
    assert normalize([2, 4, 6]) == [0.0, 0.5, 1.0]
def test_normalize_constant():
    assert normalize([3, 3]) == [0.0, 0.0]
def test_normalize_empty_raises():
    try:
        normalize([]); raise AssertionError("expected ValueError")
    except ValueError:
        pass
def test_clean_text_cases():
    for raw, expected in [("  Hello WORLD ", "hello world"), ("a   b", "a b"), ("", "")]:
        assert clean_text(raw) == expected, (raw, clean_text(raw))
def test_model_can_overfit_tiny_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3)); y = (X[:, 0] > 0).astype(float)
    w = np.zeros(3)
    for _ in range(2000):
        p = 1 / (1 + np.exp(-X @ w)); w -= 0.5 * X.T @ (p - y) / len(y)
    assert ((X @ w > 0) == y.astype(bool)).mean() == 1.0
def test_data_schema():
    rows = [{"text": "hi", "label": 1}, {"text": "bye", "label": 0}]
    for r in rows:
        assert set(r) == {"text", "label"} and r["label"] in (0, 1)

run_tests([test_normalize_range, test_normalize_constant, test_normalize_empty_raises,
           test_clean_text_cases, test_model_can_overfit_tiny_data, test_data_schema])

# --- Structured JSON logging --------------------------------------------------
class JsonFormatter(logging.Formatter):
    def format(self, record):
        payload = {"level": record.levelname, "msg": record.getMessage(), "logger": record.name}
        payload.update(getattr(record, "fields", {}))
        return json.dumps(payload)

stream = io.StringIO()
handler = logging.StreamHandler(stream); handler.setFormatter(JsonFormatter())
logger = logging.getLogger("api"); logger.handlers = [handler]; logger.setLevel(logging.INFO); logger.propagate = False
logger.info("prediction served", extra={"fields": {"request_id": "a1b2", "model": "v3", "latency_ms": 41.7}})
logger.warning("slow request", extra={"fields": {"request_id": "c3d4", "latency_ms": 2380}})
print(stream.getvalue().strip())

# --- Reproducibility: seed everything you control -----------------------------
def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    return np.random.default_rng(seed)
print("same seed, same numbers:", set_seed(7).random(3).round(4), set_seed(7).random(3).round(4))
```

## [mistakes] Common mistakes

- **Logic only in notebooks**, untested and copy-pasted into services.
- **No tests for data**, so upstream schema changes silently corrupt training.
- **Hard-coded paths, thresholds and secrets.**
- **`print` debugging in production** instead of structured logging.
- **Swallowing exceptions** and returning defaults that hide failures.
- **Separate preprocessing implementations** for training and serving.
- **Giant pull requests** that can't be reviewed properly.

## [summary] Key takeaways

- Treat ML code as software: version control, review, tests, CI, packaging.
- Test at every layer: units, data, model behaviour and performance, APIs.
- Keep configuration out of code, log in structured form, and make every run reproducible.
- Share preprocessing between training and serving to avoid skew.
