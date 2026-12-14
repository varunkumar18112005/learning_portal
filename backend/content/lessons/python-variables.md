---
slug: python-variables
summary: Variables are names that refer to objects, and every object has a type. Understanding Python's core data types — int, float, bool, str, None — plus mutability and dynamic typing prevents a whole class of bugs in data and ML code.
difficulty: beginner
minutes: 30
prerequisites: []
visualizations: []
next: python-operators
tags: [python, variables, data types, int, float, string, bool, none, mutability]
practice:
  - q: "What does this print, and why?  a = [1, 2]; b = a; b.append(3); print(a)"
    solution: "[1, 2, 3]. `b = a` makes b refer to the same list object; appending through b modifies the one shared list. Use b = a.copy() (or list(a)) for an independent copy."
  - q: "Why does 0.1 + 0.2 == 0.3 evaluate to False, and how should you compare floats?"
    solution: "Floats are binary approximations; 0.1 + 0.2 is 0.30000000000000004. Compare with a tolerance: math.isclose(0.1 + 0.2, 0.3) or abs(x − y) < 1e-9 (np.isclose / np.allclose for arrays)."
  - q: "Convert the string '42.5' to a number, round it to an integer, and build the string 'value=43'."
    solution: "x = float('42.5'); n = round(x)  # 42 (banker's rounding to even!) — use int(x + 0.5) or math.floor(x + 0.5) for half-up → 43; s = f'value={n}'. Note Python's round() rounds halves to the nearest even number."
interview:
  - q: "What is the difference between mutable and immutable types in Python? Why does it matter?"
    a: "Immutable objects (int, float, bool, str, tuple, frozenset, bytes) can't be changed after creation; 'modifying' them creates a new object. Mutable objects (list, dict, set, most class instances, NumPy arrays) can be changed in place, so every name referring to them sees the change. This matters for aliasing bugs, default arguments (def f(x=[]) shares one list across calls), dictionary keys (must be hashable, i.e. effectively immutable) and thread safety."
  - q: "What does it mean that Python is dynamically and strongly typed?"
    a: "Dynamic: names don't have types; the objects they refer to do, and a name can be rebound to an object of any type at runtime. Types are checked when operations run, not at compile time. Strong: Python won't silently convert between unrelated types; '3' + 4 raises TypeError rather than producing '34' or 7. Type hints add optional static checking with tools like mypy without changing runtime behaviour."
quiz:
  - kind: mcq
    prompt: "What is type(7 / 2) in Python 3?"
    options: ["int", "float", "str", "decimal"]
    answer: 1
    explanation: "/ is true division and always returns a float (3.5)."
  - kind: mcq
    prompt: "Which of these types is mutable?"
    options: ["tuple", "str", "list", "int"]
    answer: 2
    explanation: "Lists can be changed in place."
  - kind: mcq
    prompt: "What does bool('') evaluate to?"
    options: ["True", "False", "None", "An error"]
    answer: 1
    explanation: "Empty strings, 0, None and empty containers are falsy."
  - kind: mcq
    prompt: "The correct way to check whether x is None is:"
    options: ["x == None", "x is None", "x = None", "None(x)"]
    answer: 1
    explanation: "None is a singleton; use identity comparison."
---

## [overview] What are variables and data types?

A **variable** in Python is a **name that refers to an object**. Assignment binds the name:

```pysnippet
learning_rate = 0.001      # name -> float object
epochs = 10                # name -> int object
model_name = "bert-base"   # name -> str object
```

Every object has a **type** that decides what you can do with it. The core built-in types:

| Type | Example | Notes |
|---|---|---|
| `int` | `42`, `-7`, `10**100` | arbitrary precision |
| `float` | `3.14`, `1e-3`, `float('nan')` | 64-bit IEEE 754 |
| `bool` | `True`, `False` | a subclass of int (True == 1) |
| `str` | `"hello"`, `'a'` | immutable Unicode text |
| `NoneType` | `None` | "no value" |
| `complex` | `2+3j` | rarely used in ML |

Containers (`list`, `tuple`, `dict`, `set`) are covered in their own lesson.

## [why] Why this matters for AI engineers

- **Data pipelines break on types**: a numeric column read as strings, `None` vs `NaN`, integer division surprises.
- **Floating-point behaviour** affects losses, metrics and comparisons (`0.1 + 0.2 != 0.3`, NaN propagation).
- **Mutability and aliasing** cause some of the most confusing bugs: modifying a config dict or list in one place and seeing it change elsewhere.
- Config values, hyperparameters, API responses and file contents all arrive as these basic types.

## [intuition] The intuition

Think of objects as **boxes** in memory and variables as **sticky labels** on them. `x = 5` sticks the label `x` on a box containing 5. `y = x` sticks a second label on the **same** box; it doesn't copy the box.

For immutable boxes (numbers, strings) this never matters: you can't change their contents, only move labels. For mutable boxes (lists, dicts), changing the contents through one label is visible through every other label on that box.

## [technical] How it works

### Names, objects and identity

```pysnippet
a = [1, 2, 3]
b = a              # same object
c = list(a)        # a new object with equal contents
print(a is b, a is c, a == c)   # True False True
```

- `==` compares **values**; `is` compares **identity** (the same object).
- `id(x)` gives the object's identity.
- Use `is` only for singletons: `x is None`, `x is True`.

### Dynamic typing

A name can be rebound to any type: `x = 5` then `x = "five"`. Python checks types when operations happen: `"3" + 4` raises `TypeError` (strong typing: no silent conversion).

### Numbers

- `int` has unlimited precision: `2**200` works exactly.
- `/` always returns a float; `//` is floor division; `%` is the remainder.
- Floats follow IEEE 754: about 15–17 significant digits, special values `inf`, `-inf` and `nan`. `nan != nan` is True; test with `math.isnan`.
- `round()` uses **banker's rounding**: `round(2.5) == 2`, `round(3.5) == 4`.

### Type conversion

```pysnippet
int("42"), float("3.5"), str(10), bool(0), int(3.9)   # 42, 3.5, '10', False, 3
```

`int()` on a float truncates toward zero. Conversions of invalid strings raise `ValueError`.

### Truthiness

Falsy values: `False`, `None`, `0`, `0.0`, `""`, `[]`, `{}`, `set()`, `()`. Everything else is truthy. (A NumPy array with more than one element raises an error in a boolean context: use `.any()` or `.all()`.)

### Mutability

| Immutable | Mutable |
|---|---|
| int, float, bool, str, tuple, frozenset, bytes, None | list, dict, set, bytearray, most objects, NumPy arrays |

### Naming conventions (PEP 8)

`snake_case` for variables and functions, `UPPER_CASE` for constants, `PascalCase` for classes. Avoid shadowing built-ins (`list`, `id`, `type`, `input`, `sum`).

### Multiple assignment and unpacking

```pysnippet
x, y = 1, 2
x, y = y, x                      # swap
first, *rest = [10, 20, 30]      # first=10, rest=[20, 30]
```

## [example] Worked example: a config aliasing bug

```pysnippet
base_config = {"lr": 1e-3, "layers": [64, 64]}
experiment = base_config            # meant to be a copy!
experiment["lr"] = 1e-4
experiment["layers"].append(32)
```

Now `base_config["lr"]` is `1e-4` and its layers are `[64, 64, 32]`: both names point to one dict.

- `experiment = base_config.copy()` fixes `lr` (a new dict) but **not** `layers` (the inner list is still shared: a shallow copy).
- `import copy; experiment = copy.deepcopy(base_config)` copies everything.

## [python] In code

```python
import math, copy

# Types and conversions
values = [42, 3.14, True, "hello", None, 2 + 3j]
for v in values:
    print(f"{v!r:>10} -> {type(v).__name__}")
print(int("42") + float("0.5"), str(10) + "%", int(-3.9), round(2.5), round(3.5))

# Floating-point surprises
print(0.1 + 0.2, 0.1 + 0.2 == 0.3, math.isclose(0.1 + 0.2, 0.3))
nan = float("nan")
print("nan == nan:", nan == nan, " math.isnan:", math.isnan(nan), " inf > 1e308:", float("inf") > 1e308)
print("big int:", 2**100)

# Identity vs equality, and aliasing
a = [1, 2]; b = a; c = list(a)
b.append(3)
print("a:", a, " a is b:", a is b, " a == c:", a == c, " a is c:", a is c)

# Shallow vs deep copy of a config
base = {"lr": 1e-3, "layers": [64, 64]}
shallow, deep = base.copy(), copy.deepcopy(base)
shallow["layers"].append(32)
print("base after shallow-copy edit:", base)
print("deep copy unaffected:       ", deep)

# Truthiness
for v in [0, 0.0, "", [], {}, None, "0", [0], -1]:
    print(f"bool({v!r}) = {bool(v)}")

# Unpacking
first, *rest = [10, 20, 30, 40]
x, y = 1, 2; x, y = y, x
print(first, rest, x, y)
```

## [mistakes] Common mistakes

- **Assuming `b = a` copies** a list or dict.
- **Comparing floats with `==`**; use `math.isclose` / `np.isclose`.
- **Using `== None`** instead of `is None`.
- **Shadowing built-ins**: `list = [1, 2]` breaks `list(...)` later in the program.
- **Forgetting that `input()` and file reads return strings**: convert before arithmetic.
- **Mutable default arguments**: `def f(x=[])` shares the same list across calls.

## [summary] Key takeaways

- Variables are names bound to objects; objects carry the types.
- Core types: int (unbounded), float (IEEE 754), bool, str, None.
- `==` compares values, `is` compares identity; use `is None`.
- Know which types are mutable, and copy (shallow or deep) when you need independence.
