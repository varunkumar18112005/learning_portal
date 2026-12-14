---
slug: lambda-functions
summary: Lambdas are small anonymous functions written in one expression. They shine as key functions for sorting, quick callbacks and pandas apply — and become a readability problem when they grow. Learn them alongside map, filter, sorted and functools.partial.
difficulty: beginner
minutes: 25
prerequisites: [python-functions]
visualizations: []
next: modules-packages
tags: [python, lambda, anonymous functions, sorted, key, map, filter, partial, functional]
practice:
  - q: "Sort a list of experiment dicts by validation accuracy (descending), breaking ties by training time (ascending)."
    solution: "sorted(runs, key=lambda r: (-r['val_acc'], r['train_time'])) — tuples compare element by element, and negating the accuracy reverses that part of the order."
  - q: "What does this print, and why? fns = [lambda: i for i in range(3)]; print([f() for f in fns])"
    solution: "[2, 2, 2]. Lambdas capture the variable i, not its value at creation (late binding); by the time they're called the loop has finished with i = 2. Fix: [lambda i=i: i for i in range(3)] binds the current value as a default argument."
  - q: "Rewrite list(map(lambda x: x * 2, filter(lambda x: x > 0, nums))) as a comprehension."
    solution: "[x * 2 for x in nums if x > 0] — usually clearer in Python."
interview:
  - q: "When should you use a lambda instead of def?"
    a: "For short, single-expression functions used once, inline, typically as an argument: sort keys, min/max keys, small callbacks, pandas .apply or .assign. Use def when the logic needs a name, a docstring, multiple statements, error handling, or will be reused or tested. PEP 8 discourages assigning a lambda to a name (f = lambda x: ...) — use def instead."
  - q: "What is functools.partial and when is it useful?"
    a: "partial(fn, *args, **kwargs) returns a new callable with some arguments pre-filled. It's useful for adapting a function to an interface that calls it with fewer arguments (callbacks, map, DataLoader collate_fn with extra settings, multiprocessing workers), and unlike a lambda it is picklable when the wrapped function is, which matters for multiprocessing."
quiz:
  - kind: mcq
    prompt: "A lambda body can contain:"
    options: ["Multiple statements", "A single expression", "A return statement", "Loops with for"]
    answer: 1
    explanation: "Only one expression, whose value is returned."
  - kind: mcq
    prompt: "sorted(words, key=len) sorts by:"
    options: ["Alphabetical order", "Word length", "Reverse length", "Number of vowels"]
    answer: 1
    explanation: "Any function of one argument can be a key — no lambda needed here."
  - kind: mcq
    prompt: "max(models, key=lambda m: m.score) returns:"
    options: ["The highest score", "The model with the highest score", "A sorted list", "The index"]
    answer: 1
    explanation: "max returns the element, not the key."
  - kind: mcq
    prompt: "Why might multiprocessing fail with a lambda?"
    options: ["Lambdas are slow", "Lambdas can't be pickled to send to worker processes", "Lambdas can't take arguments", "They return None"]
    answer: 1
    explanation: "Use a module-level def or functools.partial."
---

## [overview] What are lambda functions?

A **lambda** is an anonymous function defined in a single expression:

```pysnippet
square = lambda x: x * x          # works, but prefer def for named functions
square(4)                          # 16

sorted(words, key=lambda w: w.lower())
```

Syntax: `lambda parameters: expression`. The expression's value is returned automatically. Lambdas can take any number of parameters (including defaults and `*args`), but can't contain statements (`if` blocks, loops, `return`, assignments — though a conditional expression `a if c else b` is fine).

## [why] Why this matters for AI engineers

- **Sorting and selection**: pick the best checkpoint, sort runs by metric, find the most similar document.
- **pandas**: `df["len"] = df["text"].apply(lambda t: len(t.split()))`, `df.assign(...)`, `groupby(...).agg(lambda s: ...)`.
- **Callbacks** in training frameworks and UI code.
- **Learning-rate schedules**: PyTorch's `LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, step / 1000))`.
- Reading library code and tutorials that use them heavily.

## [intuition] The intuition

A lambda is a sticky note with a tiny instruction ("sort these by length") that you hand to someone else, instead of writing a full recipe card with a title. Perfect for one-off, obvious instructions; terrible for anything complicated, because sticky notes have no room for explanation.

## [technical] How it works

### Key functions

Many built-ins take a `key` function applied to each element:

```pysnippet
sorted(runs, key=lambda r: r["val_loss"])
max(docs, key=lambda d: d.score)
min(points, key=lambda p: (p.x - q.x) ** 2 + (p.y - q.y) ** 2)
sorted(items, key=lambda r: (-r["acc"], r["time"]))     # multi-level sort
```

Often you don't need a lambda at all: `key=len`, `key=str.lower`, or `operator.itemgetter("val_loss")` / `operator.attrgetter("score")` (faster and picklable).

### map and filter

```pysnippet
list(map(lambda x: x * 2, nums))
list(filter(lambda x: x > 0, nums))
```

In Python, comprehensions are usually clearer: `[x * 2 for x in nums]`, `[x for x in nums if x > 0]`.

### functools.reduce

`reduce(lambda acc, x: acc * x, nums, 1)` folds a sequence into one value — often clearer as a loop or `math.prod`.

### functools.partial

```pysnippet
from functools import partial
def tokenize(text, lower=True, max_len=512): ...
tok_cased = partial(tokenize, lower=False)
```

Pre-fills arguments; picklable, unlike lambdas.

### Late binding in closures

Lambdas (and nested defs) look up variables **when called**, not when defined. In a loop, all lambdas see the final value unless you bind it with a default argument: `lambda i=i: i`.

### Readability rules of thumb

- If it doesn't fit comfortably on one line, use `def`.
- Don't assign lambdas to names (`f = lambda ...`): use `def f(...)` for a proper name in tracebacks.
- Prefer comprehensions over `map`/`filter` with lambdas.

## [example] Worked example: choosing the best checkpoint

```pysnippet
checkpoints = [
    {"step": 1000, "val_loss": 0.52, "val_acc": 0.81},
    {"step": 2000, "val_loss": 0.47, "val_acc": 0.84},
    {"step": 3000, "val_loss": 0.47, "val_acc": 0.85},
]
best = min(checkpoints, key=lambda c: (c["val_loss"], -c["val_acc"]))
```

Steps 2000 and 3000 tie on loss; the second key (negative accuracy) breaks the tie in favour of step 3000. One readable line replaces a manual loop with comparisons.

## [python] In code

```python
from functools import partial, reduce
from operator import itemgetter
import math

checkpoints = [
    {"step": 1000, "val_loss": 0.52, "val_acc": 0.81},
    {"step": 2000, "val_loss": 0.47, "val_acc": 0.84},
    {"step": 3000, "val_loss": 0.47, "val_acc": 0.85},
]
best = min(checkpoints, key=lambda c: (c["val_loss"], -c["val_acc"]))
print("best checkpoint:", best["step"])
print("by step, descending:", [c["step"] for c in sorted(checkpoints, key=itemgetter("step"), reverse=True)])

words = ["Transformer", "attention", "GPU", "embedding"]
print(sorted(words), sorted(words, key=str.lower), sorted(words, key=len))

# map/filter vs comprehension
nums = [-2, -1, 0, 1, 2, 3]
print(list(map(lambda x: x * 2, filter(lambda x: x > 0, nums))), [x * 2 for x in nums if x > 0])
print("product:", reduce(lambda a, b: a * b, [1, 2, 3, 4], 1), math.prod([1, 2, 3, 4]))

# Late-binding gotcha and fix
late = [lambda: i for i in range(3)]
bound = [lambda i=i: i for i in range(3)]
print("late binding:", [f() for f in late], " bound:", [f() for f in bound])

# Warmup learning-rate schedule as a lambda (like torch LambdaLR)
warmup = lambda step: min(1.0, (step + 1) / 100)
print("lr multipliers:", [round(warmup(s), 2) for s in (0, 49, 99, 500)])

# partial: pre-fill arguments
def tokenize(text, lower=True, max_len=5):
    toks = (text.lower() if lower else text).split()
    return toks[:max_len]
tok_cased = partial(tokenize, lower=False, max_len=3)
print(tokenize("The Quick Brown Fox Jumps Over"), tok_cased("The Quick Brown Fox Jumps Over"))

# Nearest document by cosine similarity using a key function
docs = {"cats": [0.9, 0.1], "cars": [0.1, 0.95], "pets": [0.8, 0.3]}
query = [0.85, 0.2]
cos = lambda a, b: sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))
print("most similar:", max(docs, key=lambda name: cos(docs[name], query)))
```

## [mistakes] Common mistakes

- **Long, nested lambdas** that should be named functions.
- **Assigning a lambda to a variable** instead of using `def`.
- **Late binding bugs** when creating lambdas in loops.
- **`map(lambda ...)` where a comprehension is clearer.**
- **Lambdas in multiprocessing / pickled configs** (not picklable).
- **Forgetting that `max`/`min` return the element**, not the key value.

## [summary] Key takeaways

- `lambda args: expression` creates a small anonymous function.
- Best used inline as `key=` functions and short callbacks; use `def` for anything bigger.
- Prefer comprehensions to `map`/`filter`; prefer `itemgetter`/`attrgetter`/`partial` where they fit.
- Beware late binding in loops; bind values with default arguments.
