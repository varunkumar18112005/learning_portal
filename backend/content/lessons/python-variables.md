---
slug: python-variables
summary: "A variable is a name for a value. Learn the basic types (whole numbers, decimals, text and yes/no values), how to convert between them, and how names and copies behave."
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

A **variable** is a name for a value. You choose the name, write `=`, and then write the value:

```pysnippet
name = "Asha"      # text
age = 20           # a whole number
height = 1.62      # a number with a decimal point
is_student = True  # yes or no
```

After that, you can use the name instead of the value.

Every value has a **type**. The four basic types are:

| Type | What it holds | Example |
|---|---|---|
| `int` | whole numbers | `42`, `-7` |
| `float` | decimal numbers | `3.14` |
| `str` | text, in quotes | `"hello"` |
| `bool` | yes or no | `True`, `False` |

There is also `None`, which means "no value yet".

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

## [example] Worked example: a student record

Each fact about a student goes into its own variable, and each variable has a type that suits the fact.

```python
name = "Asha"         # text  -> str
age = 20              # whole number -> int
height = 1.62         # decimal number -> float
is_enrolled = True    # yes/no -> bool

print(name, "is", age, "years old and", height, "m tall")
print("Enrolled:", is_enrolled)

age = age + 1         # a birthday: the variable now holds a new value
print("Next year:", age)
```

```output
Asha is 20 years old and 1.62 m tall
Enrolled: True
Next year: 21
```

The name `age` first points to `20`, then to `21`. A variable is a name you can move to a new value at any time.

## [python] Programs for variables and types

### See the type of a value

```python
print(type(42))
print(type(3.14))
print(type("hello"))
print(type(True))
print(type(None))
```

```output
<class 'int'>
<class 'float'>
<class 'str'>
<class 'bool'>
<class 'NoneType'>
```

`type()` tells you what kind of value you have: `int` is a whole number, `float` is a decimal, `str` is text, `bool` is yes or no, and `NoneType` is "no value".

### Convert from one type to another

Text that looks like a number is still text. Convert it before you calculate.

```python
price = "250"          # text, for example typed into a form
quantity = 2

print(price * quantity)         # repeats the text
print(int(price) * quantity)    # real multiplication
print(float("9.5") + 1)
print(str(100) + "%")
```

```output
250250
500
10.5
100%
```

`"250" * 2` repeats the text, so you get `250250`. `int(price)` makes it a real number, and then `* 2` gives 500.

### Create several variables and swap them

```python
x, y = 5, 10
print("before:", x, y)

x, y = y, x
print("after: ", x, y)
```

```output
before: 5 10
after:  10 5
```

`x, y = 5, 10` puts 5 in `x` and 10 in `y`. `x, y = y, x` exchanges the two values in one step.

### Print variables inside text with an f-string

```python
city = "Chennai"
temperature = 31.456

print(f"It is {temperature:.1f} degrees in {city}")
```

```output
It is 31.5 degrees in Chennai
```

`:.1f` means "show one digit after the decimal point".

### Decimals are not always exact

```python
total = 0.1 + 0.2
print(total)
print(total == 0.3)
print(round(total, 2) == 0.3)
```

```output
0.30000000000000004
False
True
```

Computers store decimals in binary, so tiny errors appear. Round before you compare.

### Two names for the same list

```python
a = [1, 2]
b = a              # not a copy: both names point to the same list
c = a.copy()       # a real copy

b.append(3)
print("a:", a)
print("b:", b)
print("c:", c)
```

```output
a: [1, 2, 3]
b: [1, 2, 3]
c: [1, 2]
```

Changing `b` also changed `a`, but the copy `c` stayed the same.

### Which values count as True or False?

```python
print(bool(0), bool(""), bool([]), bool(None))
print(bool(7), bool("hi"), bool([1]))
```

```output
False False False False
True True True
```

Zero and empty values are false. Almost everything else is true.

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
