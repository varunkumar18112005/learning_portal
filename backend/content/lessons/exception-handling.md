---
slug: exception-handling
summary: Exceptions signal that something went wrong; try/except/else/finally lets code recover or fail clearly. Robust AI systems need them for flaky APIs, malformed data and invalid model outputs — with retries, specific error types and no silent failures.
difficulty: beginner
minutes: 35
prerequisites: [python-functions]
visualizations: []
next: file-handling
tags: [python, exceptions, try, except, finally, raise, retries, error handling]
practice:
  - q: "Write a function safe_float(s) that returns float(s), or None if s can't be converted. Which exception should it catch?"
    solution: "def safe_float(s):\n    try:\n        return float(s)\n    except (ValueError, TypeError):\n        return None\nValueError covers strings like 'abc'; TypeError covers None or other non-numeric types. Don't use a bare except."
  - q: "Write call_with_retries(fn, retries=3) that retries on ConnectionError with exponential backoff and re-raises after the last attempt."
    solution: "import time\ndef call_with_retries(fn, retries=3, base=0.5):\n    for attempt in range(retries):\n        try:\n            return fn()\n        except ConnectionError:\n            if attempt == retries - 1:\n                raise\n            time.sleep(base * 2 ** attempt)"
  - q: "An LLM is asked for JSON but sometimes returns invalid JSON. Sketch the error handling."
    solution: "try: data = json.loads(text) except json.JSONDecodeError as e: log the raw text and error; re-prompt with the error message (bounded number of retries) or extract the JSON block with a regex and retry parsing; then validate the parsed object against a schema (e.g. pydantic) and handle ValidationError the same way. Never let the bad output silently pass through."
interview:
  - q: "What's wrong with `except Exception: pass`?"
    a: "It silently swallows every error, including bugs (TypeError, KeyError from typos), so programs continue in a corrupted state and failures become invisible and hard to debug. Catch the most specific exceptions you can actually handle, log or re-raise the rest, and if you must catch broadly (e.g. at a service boundary), log the full traceback and return a clear error."
  - q: "What are else and finally for in a try statement?"
    a: "else runs only if the try block raised no exception — put code there that should run on success but whose own errors shouldn't be caught by the except clauses. finally always runs (success, exception, return or break) and is used for cleanup: closing files, releasing locks, freeing GPU memory. Context managers (with) are the idiomatic way to guarantee cleanup."
quiz:
  - kind: mcq
    prompt: "int('abc') raises:"
    options: ["TypeError", "ValueError", "KeyError", "SyntaxError"]
    answer: 1
    explanation: "Right type (str), invalid value."
  - kind: mcq
    prompt: "{'a': 1}['b'] raises:"
    options: ["IndexError", "KeyError", "AttributeError", "LookupError only"]
    answer: 1
    explanation: "KeyError (a subclass of LookupError)."
  - kind: mcq
    prompt: "The finally block runs:"
    options: ["Only on success", "Only on error", "Always", "Only if there's an else"]
    answer: 2
    explanation: "Used for cleanup."
  - kind: mcq
    prompt: "Inside an except block, a bare `raise`:"
    options: ["Raises a new generic Exception", "Re-raises the current exception with its traceback", "Is a syntax error", "Suppresses the exception"]
    answer: 1
    explanation: "Useful after logging."
---

## [overview] What is exception handling?

When something goes wrong at runtime — a missing file, a network timeout, bad input — Python **raises an exception**. If nothing handles it, the program stops with a traceback.

```pysnippet
try:
    value = float(user_input)
except ValueError:
    value = None              # recover
else:
    print("parsed OK")        # runs only if no exception
finally:
    print("always runs")      # cleanup
```

You can also **raise** exceptions yourself to signal invalid states:

```pysnippet
if not 0 <= p <= 1:
    raise ValueError(f"probability must be in [0, 1], got {p}")
```

## [why] Why this matters for AI engineers

- **External services fail**: LLM APIs time out, hit rate limits (HTTP 429) or return 5xx errors. Retries with backoff are essential.
- **Data is messy**: malformed rows, missing fields, wrong types, corrupt images.
- **Model outputs are unreliable**: invalid JSON, hallucinated tool names, out-of-range values.
- **Long training jobs** must save checkpoints and clean up GPU resources even when they crash.
- Clear errors make pipelines debuggable; silent failures produce wrong results that look right.

## [intuition] The intuition

Exceptions are a fire alarm. When one goes off, normal execution stops and control jumps outward through the call stack until something says "I know how to handle this" (an `except` clause). If nobody does, the building is evacuated (the program crashes with a traceback showing where the fire started).

Good handling is specific: the kitchen staff deal with kitchen fires; they don't disable the alarm for the whole building.

## [technical] How it works

### The exception hierarchy (partial)

```text
BaseException
 ├── KeyboardInterrupt, SystemExit      (don't catch these casually)
 └── Exception
      ├── ValueError        (right type, bad value)
      ├── TypeError         (wrong type)
      ├── KeyError, IndexError  (LookupError)
      ├── AttributeError
      ├── FileNotFoundError, PermissionError  (OSError)
      ├── ConnectionError, TimeoutError       (OSError)
      ├── ZeroDivisionError (ArithmeticError)
      ├── json.JSONDecodeError (a ValueError)
      └── RuntimeError, NotImplementedError ...
```

`except X` also catches subclasses of X.

### try / except / else / finally

- Multiple handlers: `except (ValueError, TypeError) as e:`.
- Order handlers from most specific to most general.
- `else`: success-only code, kept outside the protected region.
- `finally`: cleanup that always runs.

### Raising and re-raising

```pysnippet
try:
    cfg = load_config(path)
except FileNotFoundError as e:
    raise RuntimeError(f"config missing: {path}") from e   # chain with context
```

A bare `raise` inside `except` re-raises the current exception unchanged (e.g. after logging).

### Custom exceptions

```pysnippet
class ModelOutputError(Exception):
    """The model returned output we couldn't use."""
```

Custom types let callers handle your domain errors specifically.

### Context managers

`with open(path) as f:` guarantees the file is closed even on errors. Locks, database sessions, temporary directories and `torch.no_grad()` use the same pattern.

### EAFP vs LBYL

Python favours **EAFP** ("easier to ask forgiveness than permission"): try the operation and handle the exception, rather than checking every precondition first (LBYL). It avoids race conditions (a file can disappear between the check and the open).

### Retries with exponential backoff

For transient errors (timeouts, 429, 503): retry after 1 s, 2 s, 4 s… plus random jitter, with a maximum number of attempts. Don't retry on permanent errors (400 bad request, 401 unauthorised). Libraries such as `tenacity` package this pattern.

### Logging

Use `logging.exception("message")` inside `except` to record the full traceback.

## [example] Worked example: robust record parsing

Parsing 1,000,000 CSV rows where a few are malformed:

1. Wrap each row's parsing in `try/except (ValueError, KeyError)`.
2. On failure, increment a counter, store the row number and error message, and **continue**.
3. After the loop, report: "parsed 999,812 rows, skipped 188 (0.02%)". If the error rate exceeds a threshold (say 1%), **raise** — something systematic is wrong (wrong delimiter, schema change).

This combines resilience to rare bad rows with loud failure on systemic problems.

## [python] In code

```python
import json, logging, random, time

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

def safe_float(s):
    try:
        return float(s)
    except (ValueError, TypeError):
        return None

print([safe_float(v) for v in ["3.5", "abc", None, "1e-3"]])

# try / except / else / finally flow
def divide(a, b):
    try:
        result = a / b
    except ZeroDivisionError:
        print(f"  cannot divide {a} by zero")
        return None
    else:
        print(f"  {a}/{b} ok")
        return result
    finally:
        print("  (cleanup ran)")

divide(6, 3); divide(1, 0)

# Robust parsing with an error budget
rows = ["1,0.5", "2,0.7", "3,oops", "4", "5,0.9"]
parsed, errors = [], []
for i, row in enumerate(rows):
    try:
        idx, score = row.split(",")
        parsed.append((int(idx), float(score)))
    except ValueError as e:
        errors.append((i, str(e)))
print("parsed:", parsed)
print("errors:", errors)
if len(errors) / len(rows) > 0.5:
    raise RuntimeError("too many bad rows")

# Retries with exponential backoff for a flaky service
random.seed(1)
def flaky_api():
    if random.random() < 0.6:
        raise ConnectionError("temporary network failure")
    return {"status": "ok"}

def call_with_retries(fn, retries=5, base=0.01):
    for attempt in range(retries):
        try:
            return fn()
        except ConnectionError as e:
            if attempt == retries - 1:
                raise
            wait = base * 2 ** attempt
            print(f"  attempt {attempt + 1} failed ({e}); retrying in {wait:.2f}s")
            time.sleep(wait)

print(call_with_retries(flaky_api))

# Handling invalid JSON from a model, with a custom exception
class ModelOutputError(Exception):
    pass

def parse_model_json(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise ModelOutputError(f"invalid JSON at position {e.pos}: {text[:40]!r}") from e
    if "answer" not in data:
        raise ModelOutputError("missing 'answer' field")
    return data

for out in ['{"answer": "Paris"}', "{answer: Paris}", '{"result": 1}']:
    try:
        print("ok:", parse_model_json(out))
    except ModelOutputError as e:
        logging.warning("bad model output: %s", e)
```

## [mistakes] Common mistakes

- **Bare `except:` or `except Exception: pass`**, hiding real bugs.
- **Wrapping too much code in one `try`**, so you can't tell what failed.
- **Retrying non-transient errors** (bad requests, auth failures) or retrying forever.
- **Losing the original error**: use `raise ... from e` and log tracebacks.
- **Catching `KeyboardInterrupt`** accidentally and making scripts impossible to stop.
- **Using exceptions for normal control flow** in hot loops when a simple check is clearer.

## [summary] Key takeaways

- Exceptions stop normal flow and propagate until handled.
- Catch specific exceptions; use `else` for success code and `finally`/`with` for cleanup.
- Raise clear errors (custom types when useful) and chain them with `from`.
- Retry transient failures with exponential backoff and a cap; fail loudly on systemic problems.
