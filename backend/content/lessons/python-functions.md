---
slug: python-functions
summary: Functions package reusable logic behind a name and a clear interface. Master parameters (positional, keyword, defaults, *args, **kwargs), return values, scope, closures and docstrings — the building blocks of clean ML pipelines.
difficulty: beginner
minutes: 35
prerequisites: [python-loops]
visualizations: []
next: python-strings
tags: [python, functions, parameters, args, kwargs, scope, closures, docstrings]
practice:
  - q: "What's wrong with def add_item(item, bucket=[]): bucket.append(item); return bucket — and how do you fix it?"
    solution: "The default list is created once, when the function is defined, so every call without a bucket shares and grows the same list. Fix: def add_item(item, bucket=None): if bucket is None: bucket = []; bucket.append(item); return bucket."
  - q: "Write a function normalize(values, *, method='minmax') that supports 'minmax' and 'zscore', and raises for anything else. Why use the bare *?"
    solution: "def normalize(values, *, method='minmax'):\n    if method == 'minmax':\n        lo, hi = min(values), max(values)\n        return [(v - lo) / (hi - lo) for v in values]\n    if method == 'zscore':\n        m = sum(values)/len(values); s = (sum((v-m)**2 for v in values)/len(values))**0.5\n        return [(v - m) / s for v in values]\n    raise ValueError(f'unknown method {method!r}')\nThe * makes method keyword-only, so calls read normalize(x, method='zscore') and can't pass it positionally by accident."
  - q: "Write make_scaler(factor) that returns a function multiplying its input by factor. What is this pattern called?"
    solution: "def make_scaler(factor):\n    def scale(x):\n        return x * factor\n    return scale\ndouble = make_scaler(2); double(5) → 10. It's a closure: the inner function remembers factor from the enclosing scope."
interview:
  - q: "Explain *args and **kwargs."
    a: "*args collects extra positional arguments into a tuple; **kwargs collects extra keyword arguments into a dict. They let functions accept variable numbers of arguments and forward them (def wrapper(*args, **kwargs): return fn(*args, **kwargs)), which is how decorators and wrapper APIs work. At call sites, * and ** unpack sequences and dicts into arguments: train(**config)."
  - q: "How does Python pass arguments — by value or by reference?"
    a: "Neither exactly: 'pass by object reference' (call by sharing). The function receives references to the same objects. Rebinding a parameter inside the function doesn't affect the caller, but mutating a mutable argument (list.append, dict update, in-place NumPy ops) is visible to the caller. Hence the advice not to mutate inputs unless that's the documented purpose."
quiz:
  - kind: mcq
    prompt: "A function with no return statement returns:"
    options: ["0", "None", "An empty string", "It raises an error"]
    answer: 1
    explanation: "Implicit return None."
  - kind: mcq
    prompt: "In def f(a, b=2, *args, c, **kwargs), the parameter c is:"
    options: ["Positional-only", "Keyword-only", "Optional with default None", "Part of args"]
    answer: 1
    explanation: "Parameters after *args must be passed by keyword."
  - kind: mcq
    prompt: "Default argument values are evaluated:"
    options: ["On every call", "Once, when the function is defined", "Lazily on first use", "Never"]
    answer: 1
    explanation: "That's why mutable defaults are dangerous."
  - kind: mcq
    prompt: "Python resolves names in which order?"
    options: ["Global, Local, Built-in", "Local, Enclosing, Global, Built-in", "Built-in, Global, Local", "Enclosing, Local, Global"]
    answer: 1
    explanation: "The LEGB rule."
---

## [overview] What are functions?

A **function** is a named, reusable block of code with inputs (**parameters**) and an output (**return value**):

```pysnippet
def accuracy(y_true, y_pred):
    """Fraction of predictions that match the labels."""
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    return correct / len(y_true)

acc = accuracy([1, 0, 1], [1, 1, 1])   # 0.666...
```

- `def` defines it; the **docstring** documents it.
- `return` sends a value back (without it, the function returns `None`).
- Functions are **objects**: you can store them in variables, pass them to other functions, and return them.

## [why] Why this matters for AI engineers

- ML code is a pipeline of steps — load, clean, featurise, train, evaluate — each best expressed as a small, testable function.
- APIs you use daily rely on function features: `train(**config)`, callbacks, `key=` functions, `*args/**kwargs` forwarding in wrappers and decorators.
- **Tools in LLM agents are functions**: their names, parameters, type hints and docstrings become the tool schema the model sees.
- Pure functions (no hidden side effects) make experiments reproducible and code easy to test.

## [intuition] The intuition

A function is a recipe card: a name ("pancakes"), a list of ingredients (parameters), steps (body) and a result (return value). Write the recipe once, then cook it many times with different ingredients. If a recipe needs a page of instructions, split it into smaller recipes.

## [technical] How it works

### Parameter kinds

```pysnippet
def f(a, b, /, c, d=4, *args, e, f=6, **kwargs):
    ...
```

| Kind | Example | Passed as |
|---|---|---|
| positional-only (before `/`) | `a, b` | position only |
| positional-or-keyword | `c, d=4` | either |
| var-positional | `*args` | extra positionals → tuple |
| keyword-only (after `*` or `*args`) | `e, f=6` | name only |
| var-keyword | `**kwargs` | extra keywords → dict |

Unpacking at the call site: `f(*my_list, **my_dict)`.

### Defaults are evaluated once

```pysnippet
def bad(x, seen=[]):     # one shared list for all calls!
def good(x, seen=None):
    if seen is None:
        seen = []
```

### Return values

Return multiple values as a tuple: `return mean, std` → `m, s = stats(x)`. For many values, return a dict or a dataclass.

### Scope: the LEGB rule

Names are looked up in **L**ocal → **E**nclosing → **G**lobal → **B**uilt-in scope. Assigning to a name inside a function makes it local unless declared `global` or `nonlocal` (use sparingly).

### Closures

An inner function that uses variables from its enclosing function "closes over" them, keeping them alive after the outer function returns. Closures power decorators, callbacks and factories.

### First-class functions and higher-order functions

```pysnippet
sorted(models, key=lambda m: m["val_loss"])
list(map(str.strip, lines))
callbacks = [log_metrics, save_checkpoint]
for cb in callbacks:
    cb(state)
```

### Argument passing: call by sharing

The function receives references to the caller's objects. Mutating a list/dict/array argument changes the caller's object; rebinding the parameter doesn't.

### Docstrings and type hints

```pysnippet
def split(data: list, ratio: float = 0.8) -> tuple[list, list]:
    """Split data into train and test parts.

    Args:
        data: The examples.
        ratio: Fraction that goes to the training set.
    Returns:
        (train, test)
    """
```

### Good function design

- **One job** per function; a name that says what it does (verb phrase).
- **Few parameters**; group related ones in a config object.
- **Avoid hidden side effects**: don't mutate inputs or globals unexpectedly.
- **Validate inputs** at boundaries and raise clear errors.

## [example] Worked example: a reusable metric function

```pysnippet
def precision_recall(y_true, y_pred, *, positive=1):
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall
```

For `y_true = [1, 0, 1, 1, 0]`, `y_pred = [1, 1, 0, 1, 0]`: TP = 2, FP = 1, FN = 1 → precision = recall = 2/3. The keyword-only `positive` makes calls like `precision_recall(t, p, positive="spam")` self-explanatory, and the zero-division guards make it safe.

## [python] In code

```python
def precision_recall(y_true, y_pred, *, positive=1):
    """Return (precision, recall) for the given positive label."""
    pairs = list(zip(y_true, y_pred))
    tp = sum(t == positive and p == positive for t, p in pairs)
    fp = sum(t != positive and p == positive for t, p in pairs)
    fn = sum(t == positive and p != positive for t, p in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall

p, r = precision_recall([1, 0, 1, 1, 0], [1, 1, 0, 1, 0])
print(f"precision={p:.3f} recall={r:.3f}")
print(precision_recall.__doc__)

# The mutable default trap
def bad_append(x, bucket=[]):
    bucket.append(x); return bucket
def good_append(x, bucket=None):
    if bucket is None:
        bucket = []
    bucket.append(x); return bucket
print("bad:", bad_append(1), bad_append(2), " good:", good_append(1), good_append(2))

# *args, **kwargs and unpacking
def train(model, *datasets, lr=1e-3, **extra):
    return f"{model}: {len(datasets)} datasets, lr={lr}, extra={extra}"
config = {"lr": 3e-4, "epochs": 5, "seed": 0}
print(train("bert", "train.csv", "aug.csv", **config))

# Closures and function factories
def make_scaler(factor):
    def scale(x):
        return x * factor
    return scale
double, to_percent = make_scaler(2), make_scaler(100)
print(double(21), to_percent(0.873))

def make_counter():
    count = 0
    def step():
        nonlocal count
        count += 1
        return count
    return step
c = make_counter(); c(); c()
print("counter:", c())

# Functions as values: sorting by a key function
runs = [{"name": "a", "val_loss": 0.41}, {"name": "b", "val_loss": 0.35}, {"name": "c", "val_loss": 0.52}]
print("best run:", min(runs, key=lambda r: r["val_loss"])["name"])

# Call by sharing: mutation is visible, rebinding is not
def mutate(lst): lst.append(99)
def rebind(lst): lst = [0]
data = [1, 2]; mutate(data); rebind(data)
print("after mutate + rebind:", data)
```

## [mistakes] Common mistakes

- **Mutable default arguments** (`=[]`, `={}`).
- **Functions that do too much** and are hard to test.
- **Relying on global variables** instead of parameters.
- **Silently mutating inputs** (e.g. a DataFrame passed in) when callers don't expect it.
- **Returning different types** in different branches (sometimes a list, sometimes None).
- **Missing docstrings and type hints** on functions others (or LLM agents) will call.

## [summary] Key takeaways

- Functions encapsulate logic behind a name, parameters and a return value.
- Know parameter kinds: positional, keyword, defaults, `*args`, keyword-only, `**kwargs`.
- Defaults are evaluated once: use `None` for mutable defaults.
- Scope follows LEGB; closures capture enclosing variables; functions are first-class values.
- Small, pure, documented functions make ML pipelines testable and reusable.
