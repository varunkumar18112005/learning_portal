---
slug: python-functions
summary: "A function is a named piece of code you can use again and again. Learn parameters, return values, default values and local variables."
difficulty: beginner
minutes: 35
prerequisites: [python-loops]
visualizations: []
next: python-strings
tags: [python, functions, parameters, args, kwargs, scope, closures, docstrings]
practice:
  - q: "What's wrong with def add_item(item, bucket=[]): bucket.append(item); return bucket — and how do you fix it?"
    solution: "The default list is created once, when the function is defined, so every call without a bucket shares and grows the same list. Fix: def add_item(item, bucket=None): if bucket is None: bucket = []; bucket.append(item); return bucket."
  - q: "Write a function is_even(n) that returns True or False, and use it to count the even numbers in [4, 7, 10, 3]."
    solution: "def is_even(n):\n    return n % 2 == 0\n\ncount = 0\nfor n in [4, 7, 10, 3]:\n    if is_even(n):\n        count += 1\nprint(count)  # 2"
  - q: "Write a function that converts a temperature from Celsius to Fahrenheit, with a second parameter digits=1 for rounding."
    solution: "def to_fahrenheit(celsius, digits=1):\n    return round(celsius * 9 / 5 + 32, digits)\n\nto_fahrenheit(37) gives 98.6."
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

## [example] Worked example: a bill calculator

```python
def bill_total(price, quantity, discount=0):
    """Return the amount to pay after a discount in percent."""
    amount = price * quantity
    amount = amount - amount * discount / 100
    return amount

print(bill_total(50, 4))
print(bill_total(50, 4, 10))
print(bill_total(price=120, quantity=1, discount=25))
```

```output
200.0
180.0
90.0
```

You write the calculation once and use it three times. `discount=0` is a default, so you can leave it out when there is no discount.

## [python] Programs for functions

### Define and call a function

```python
def greet(name):
    print("Hello,", name)

greet("Asha")
greet("Ben")
```

```output
Hello, Asha
Hello, Ben
```

### return gives a value back

`print` only shows a value. `return` hands it back so you can keep using it.

```python
def square(n):
    return n * n

answer = square(5)
print(answer)
print(square(3) + square(4))
```

```output
25
25
```

### Return more than one value

```python
def min_max(numbers):
    return min(numbers), max(numbers)

lowest, highest = min_max([28, 33, 31, 36])
print("lowest:", lowest)
print("highest:", highest)
```

```output
lowest: 28
highest: 36
```

### Local variables stay inside the function

```python
total = 100

def add_tax(amount):
    total = amount * 1.18      # a new, local variable
    return total

print(add_tax(200))
print(total)                   # the outer total has not changed
```

```output
236.0
100
```

### Any number of arguments

`*numbers` collects extra values, and `**details` collects extra named values.

```python
def add_all(*numbers):
    return sum(numbers)

def show_profile(name, **details):
    print(name, details)

print(add_all(1, 2, 3))
print(add_all(10, 20))
show_profile("Asha", city="Chennai", age=20)
```

```output
6
30
Asha {'city': 'Chennai', 'age': 20}
```

### Functions that use other functions

```python
def average(numbers):
    return sum(numbers) / len(numbers)

def result(marks):
    if average(marks) >= 40:
        return "Pass"
    return "Fail"

print(result([55, 62, 48]))
print(result([20, 35, 30]))
```

```output
Pass
Fail
```

### Avoid a list as a default value

```python
def add_item_wrong(item, cart=[]):
    cart.append(item)
    return cart

print(add_item_wrong("pen"))
print(add_item_wrong("book"))       # the pen is still there!

def add_item(item, cart=None):
    if cart is None:
        cart = []
    cart.append(item)
    return cart

print(add_item("pen"))
print(add_item("book"))
```

```output
['pen']
['pen', 'book']
['pen']
['book']
```

Python creates the default list only once, so every call shares it. Use `None` and make a new list inside.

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
