---
slug: exception-handling
summary: "Errors happen: bad input, missing files, a slow network. Learn to handle them with try and except so your program can go on or fail clearly."
difficulty: beginner
minutes: 35
prerequisites: [python-functions]
visualizations: []
next: file-handling
tags: [python, exceptions, try, except, finally, raise, retries, error handling]
practice:
  - q: "Write a function safe_float(s) that returns float(s), or None if s can't be converted. Which exception should it catch?"
    solution: "def safe_float(s):\n    try:\n        return float(s)\n    except (ValueError, TypeError):\n        return None\nValueError covers strings like 'abc'; TypeError covers None or other non-numeric types. Don't use a bare except."
  - q: "Write a function that opens a file and returns its text, or returns an empty string if the file does not exist."
    solution: "def read_text(path):\n    try:\n        with open(path, encoding='utf-8') as file:\n            return file.read()\n    except FileNotFoundError:\n        return ''"
  - q: "Why is a bare `except:` that does nothing a bad idea?"
    solution: "It hides every error, including spelling mistakes in your own code, so the program goes on with wrong data and you never find out why. Catch only the errors you expect, such as ValueError."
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

An **exception** is an error that happens while the program is running, such as dividing by zero or opening a file that does not exist. Normally the program stops.

With `try` and `except`, you say what to do instead:

```pysnippet
try:
    answer = 10 / 0
except ZeroDivisionError:
    print("You cannot divide by zero")
```

- `try` holds the lines that might fail.
- `except` holds what to do if they fail.
- `finally` (optional) always runs at the end.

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

## [example] Worked example: safe division

```python
def divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return "cannot divide by zero"

print(divide(10, 2))
print(divide(10, 0))
print("The program is still running")
```

```output
5.0
cannot divide by zero
The program is still running
```

Without `try`, the second call would stop the whole program. With it, the program handles the problem and goes on.

## [python] Programs for handling errors

### Read the name of the error

```python
try:
    age = int("twenty")
except ValueError as error:
    print("Problem:", error)
    age = 0

print("age =", age)
```

```output
Problem: invalid literal for int() with base 10: 'twenty'
age = 0
```

`as error` keeps the message, so we can print it. Then we give `age` a safe value and the program goes on.

### Handle different errors in different ways

```python
prices = {"pen": 10, "book": "fifty"}

for item in ["pen", "book", "bag"]:
    try:
        print(item, prices[item] + 5)
    except KeyError:
        print(item, "is not in the price list")
    except TypeError:
        print(item, "has a price that is not a number")
```

```output
pen 15
book has a price that is not a number
bag is not in the price list
```

"pen" works. "book" has a word as its price, so adding 5 fails. "bag" is not in the dictionary. Each problem has its own message.

### else and finally

`else` runs only when there was no error. `finally` always runs.

```python
def read_number(text):
    try:
        number = int(text)
    except ValueError:
        print("not a number:", text)
    else:
        print("got the number", number)
    finally:
        print("finished checking")

read_number("25")
read_number("abc")
```

```output
got the number 25
finished checking
not a number: abc
finished checking
```

"25" works, so `else` runs. "abc" fails, so `except` runs. `finally` runs both times.

### Raise your own error

```python
def withdraw(balance, amount):
    if amount > balance:
        raise ValueError(f"balance is only {balance}")
    return balance - amount

print(withdraw(500, 200))

try:
    withdraw(500, 900)
except ValueError as error:
    print("Withdrawal refused:", error)
```

```output
300
Withdrawal refused: balance is only 500
```

`raise` stops the function and sends an error to the caller. Here we refuse to take 900 from an account that has only 500.

### Skip bad rows but remember them

```python
rows = ["120", "85", "n/a", "240", ""]
total = 0
bad_rows = []

for row in rows:
    try:
        total += int(row)
    except ValueError:
        bad_rows.append(row)

print("total:", total)
print("skipped:", bad_rows)
```

```output
total: 445
skipped: ['n/a', '']
```

Three rows are real numbers and are added. The two bad ones go into a list, so nothing is lost silently.

### Try again when something fails

```python
answers = ["busy", "busy", "ok"]      # what a slow server replies each time

for attempt in range(1, 4):
    try:
        reply = answers[attempt - 1]
        if reply == "busy":
            raise ConnectionError("server is busy")
        print("attempt", attempt, "worked")
        break
    except ConnectionError as error:
        print("attempt", attempt, "failed:", error)
```

```output
attempt 1 failed: server is busy
attempt 2 failed: server is busy
attempt 3 worked
```

The loop tries up to 3 times. The first two replies are "busy", which we treat as an error. The third works, and `break` ends the loop.

### Create a named error of your own

```python
class OutOfStockError(Exception):
    pass

def buy(item, stock):
    if stock.get(item, 0) == 0:
        raise OutOfStockError(f"{item} is sold out")
    return f"{item} added to cart"

stock = {"pen": 4, "bag": 0}
for item in ["pen", "bag"]:
    try:
        print(buy(item, stock))
    except OutOfStockError as error:
        print("Sorry,", error)
```

```output
pen added to cart
Sorry, bag is sold out
```

`OutOfStockError` is a new kind of error. Its name says exactly what went wrong, so we can catch only this one.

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
