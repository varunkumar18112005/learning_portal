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

Read `lambda n: n * 10` as "take n, give back n times 10".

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

## [example] Worked example: sort products by price

```python
products = [("bag", 750), ("pen", 10), ("lamp", 320)]

cheapest_first = sorted(products, key=lambda product: product[1])
print(cheapest_first)

most_expensive = max(products, key=lambda product: product[1])
print(most_expensive)
```

```output
[('pen', 10), ('lamp', 320), ('bag', 750)]
('bag', 750)
```

`key` needs a function that says what to compare. `lambda product: product[1]` is that function: it takes a product and returns its price.

## [python] Programs for lambda functions

### The same function written two ways

```python
def double(n):
    return n * 2

double_lambda = lambda n: n * 2

print(double(5))
print(double_lambda(5))
```

```output
10
10
```

A lambda has no name and no `return`. The value after the colon is the result. If a function needs a name, use `def`.

### Several inputs

```python
area = lambda width, height: width * height
print(area(4, 5))
```

```output
20
```

Write the inputs before the colon, separated by commas. The result comes after the colon.

### Sort a list of dictionaries

```python
students = [
    {"name": "Asha", "marks": 82},
    {"name": "Ben", "marks": 67},
    {"name": "Chen", "marks": 91},
]

for s in sorted(students, key=lambda s: s["marks"], reverse=True):
    print(s["name"], s["marks"])
```

```output
Chen 91
Asha 82
Ben 67
```

The lambda tells `sorted` to compare the marks. `reverse=True` puts the highest first.

### Sort by two things

Highest marks first, and by name when the marks are equal:

```python
students = [("Ben", 82), ("Asha", 82), ("Chen", 91)]
print(sorted(students, key=lambda s: (-s[1], s[0])))
```

```output
[('Chen', 91), ('Asha', 82), ('Ben', 82)]
```

The minus sign in `-s[1]` turns the order round, so high marks come first. When the marks are equal, the name decides.

### map and filter

`map` changes every item. `filter` keeps the items that pass a test.

```python
numbers = [1, 2, 3, 4, 5, 6]

print(list(map(lambda n: n * 10, numbers)))
print(list(filter(lambda n: n % 2 == 0, numbers)))

# A list comprehension does the same and is often easier to read
print([n * 10 for n in numbers if n % 2 == 0])
```

```output
[10, 20, 30, 40, 50, 60]
[2, 4, 6]
[20, 40, 60]
```

### A small menu of actions

```python
actions = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
}

print(actions["add"](6, 3))
print(actions["multiply"](6, 3))
```

```output
9
18
```

Each word in the dictionary has a small function. `actions["add"]` finds the function, and `(6, 3)` runs it.

### A surprise with lambdas in a loop

```python
functions = [lambda: i for i in range(3)]
print([f() for f in functions])         # all of them see the last i

functions = [lambda i=i: i for i in range(3)]
print([f() for f in functions])         # i=i saves the current value
```

```output
[2, 2, 2]
[0, 1, 2]
```

In the first line, all three functions look at `i` only when they run, and by then `i` is 2. Writing `i=i` keeps the value from each round.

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
