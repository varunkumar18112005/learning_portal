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

## [simple] A simple program to start with

Good code has clear names, and a small test shows that it works.

```python
def add_tax(price):
    return price + price * 10 / 100

assert add_tax(100) == 110
assert add_tax(0) == 0
print("All tests passed")
```

```output
All tests passed
```

**What it does:** `assert` means "this must be true". If you break `add_tax` by accident tomorrow, the test stops with an error, and you find the mistake at once.

## [example] Worked example: hardening a notebook model

1. **Extract** feature code into `features.py` functions; write 8 unit tests including edge cases (empty text, emoji, missing fields).
2. **Wrap** preprocessing + model in a scikit-learn `Pipeline`, so serving uses the identical transformation.
3. **Config**: move thresholds and paths into `config.yaml` loaded by a pydantic settings class.
4. **Data tests**: assert the training data's schema and that label prevalence is between 5% and 20%.
5. **Model gate**: CI trains on a 1% sample in 2 minutes and checks AUC > 0.70; the nightly full run must not drop more than 1 point below production.
6. **Logging**: the API logs request ID, model version, latency and prediction (no raw text).
7. **Result**: the next bug (a changed upstream column name) is caught by the data test in CI instead of by customers.

## [python] Programs for better code

### Before and after: clear names and small functions

```python
# Before: what does this do?
def f(a, b):
    return a - a * b / 100

# After: the code explains itself
def price_after_discount(price, discount_percent):
    """Return the price after taking off a discount in percent."""
    return price - price * discount_percent / 100

print(f(200, 10))
print(price_after_discount(200, 10))
```

```output
180.0
180.0
```

Both give 180, but only the second one tells you what it does.

### Check the input and fail with a clear message

```python
def price_after_discount(price, discount_percent):
    if not 0 <= discount_percent <= 100:
        raise ValueError(f"discount must be from 0 to 100, got {discount_percent}")
    return price - price * discount_percent / 100

try:
    price_after_discount(200, 150)
except ValueError as error:
    print("Error:", error)
```

```output
Error: discount must be from 0 to 100, got 150
```

A discount of 150% makes no sense. It is better to stop with a clear message than to return a wrong price.

### Write tests

A test calls your function and checks the answer with `assert`. In a project, put tests in a file such as `test_prices.py` and run `pytest`.

```python
def price_after_discount(price, discount_percent):
    return price - price * discount_percent / 100

def test_normal_discount():
    assert price_after_discount(200, 10) == 180

def test_no_discount():
    assert price_after_discount(200, 0) == 200

def test_free():
    assert price_after_discount(200, 100) == 0

for test in [test_normal_discount, test_no_discount, test_free]:
    test()
    print("passed:", test.__name__)
```

```output
passed: test_normal_discount
passed: test_no_discount
passed: test_free
```

Each test checks one case. If all of them print "passed", the function does what we expect.

### See a test catch a mistake

```python
def average(numbers):
    return sum(numbers) / len(numbers)

def test_average_of_empty_list():
    assert average([]) == 0

try:
    test_average_of_empty_list()
    print("passed")
except Exception as error:
    print("failed:", type(error).__name__, "-", error)
```

```output
failed: ZeroDivisionError - division by zero
```

The test shows a case nobody thought about: what should the average of an empty list be?

### Use logging instead of print

```python
import logging
import sys

logging.basicConfig(level=logging.INFO, stream=sys.stdout, force=True,
                    format="%(levelname)s: %(message)s")

def load_orders(rows):
    good = [row for row in rows if row is not None]
    logging.debug("rows: %s", rows)                     # hidden at INFO level
    logging.info("loaded %d orders", len(good))
    if len(good) < len(rows):
        logging.warning("skipped %d empty rows", len(rows) - len(good))
    return good

load_orders([120, None, 85])
```

```output
INFO: loaded 2 orders
WARNING: skipped 1 empty rows
```

You can turn detail up or down by changing `level`, without deleting any lines.

### Keep settings out of the code

```python
import os

os.environ["SHOP_TAX"] = "18"               # normally set outside the program

tax = float(os.environ.get("SHOP_TAX", "0"))
print("price with tax:", 200 + 200 * tax / 100)
```

```output
price with tax: 236.0
```

Passwords and API keys belong in environment variables too, never in the code.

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
