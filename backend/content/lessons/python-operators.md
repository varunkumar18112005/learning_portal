---
slug: python-operators
summary: Operators combine values — arithmetic, comparison, logical, membership, identity and bitwise. Knowing precedence, short-circuiting, integer vs true division and how NumPy overloads operators avoids subtle bugs in numerical code.
difficulty: beginner
minutes: 25
prerequisites: [python-variables]
visualizations: []
next: python-conditionals
tags: [python, operators, arithmetic, comparison, logical, precedence, short-circuit]
practice:
  - q: "Evaluate: 7 // 2, -7 // 2, 7 % 3, -7 % 3, 2 ** 3 ** 2."
    solution: "3, −4 (floor division rounds toward −∞), 1, 2 (result has the sign of the divisor), 512 (** is right-associative: 2 ** 9)."
  - q: "Rewrite `if x > 0 and x < 10:` more idiomatically. Then explain what `config.get('lr') or 1e-3` does and when it's a bug."
    solution: "`if 0 < x < 10:` (chained comparison). `or` returns the first truthy operand, so it returns the configured lr unless it's falsy. Bug: if lr is legitimately 0 (or 0.0), it's replaced by 1e-3. Use `config.get('lr', 1e-3)` or an explicit `is None` check."
  - q: "With NumPy arrays a and b, why does `a > 0 and b > 0` fail, and what's the fix?"
    solution: "`and` needs a single truth value, but `a > 0` is an array, which is ambiguous. Use element-wise operators with parentheses: (a > 0) & (b > 0), or np.logical_and(a > 0, b > 0)."
interview:
  - q: "What is short-circuit evaluation, and how can you use it?"
    a: "`and` stops at the first falsy operand and `or` at the first truthy operand, returning that operand (not necessarily a bool). This lets you guard expensive or unsafe operations: `if user is not None and user.is_active:` never accesses .is_active on None. `or` provides defaults (`name = arg or 'default'`), but be careful when valid values can be falsy, like 0 or an empty string."
  - q: "What's the difference between `is` and `==`?"
    a: "`==` calls __eq__ to compare values; `is` checks whether two names refer to the exact same object. Use `is` for singletons like None, True, False, and sentinel objects. Don't use `is` for numbers or strings: small ints and some strings are cached by CPython, so `is` may appear to work and then fail for other values."
quiz:
  - kind: numeric
    prompt: "What is -7 // 2 in Python?"
    answer: -4
    tolerance: 0
    explanation: "Floor division rounds toward negative infinity."
  - kind: numeric
    prompt: "What is 2 + 3 * 4 ** 2?"
    answer: 50
    tolerance: 0
    explanation: "** first (16), then * (48), then + (50)."
  - kind: mcq
    prompt: "What does `0 or 'default'` return?"
    options: ["0", "'default'", "True", "False"]
    answer: 1
    explanation: "`or` returns the first truthy operand."
  - kind: mcq
    prompt: "For NumPy boolean arrays, element-wise AND is written:"
    options: ["a and b", "a & b", "a && b", "a.and(b)"]
    answer: 1
    explanation: "Use & with parentheses around comparisons."
  - kind: mcq
    prompt: "The `@` operator in Python/NumPy means:"
    options: ["Decorator only", "Matrix multiplication", "Element-wise multiply", "Power"]
    answer: 1
    explanation: "a @ b is a matrix product (PEP 465)."
---

## [overview] What are operators?

**Operators** are symbols that combine or compare values. Python's main groups:

| Group | Operators | Example |
|---|---|---|
| Arithmetic | `+ - * / // % **` | `7 // 2 == 3` |
| Matrix | `@` | `A @ B` (NumPy, PyTorch) |
| Comparison | `== != < <= > >=` | `0 < x < 1` |
| Logical | `and or not` | `a and not b` |
| Membership | `in`, `not in` | `"cat" in words` |
| Identity | `is`, `is not` | `x is None` |
| Bitwise | `& \| ^ ~ << >>` | masks, NumPy boolean logic |
| Assignment | `= += -= *= /= ...` | `total += loss` |
| Walrus | `:=` | `while (line := f.readline()):` |

## [why] Why this matters for AI engineers

- Numerical code relies on exact operator semantics: `/` vs `//`, `%` with negatives, `**` precedence.
- **NumPy/pandas overload operators** to work element-wise: `&`, `|`, `~` filter DataFrames; `@` multiplies matrices.
- **Short-circuit evaluation** guards against `None` values from APIs and configs, and also causes default-value bugs when 0 is valid.
- Precedence mistakes silently produce wrong numbers, e.g. in loss formulas or mask logic.

## [intuition] The intuition

Operators are a tiny language for expressions, with grammar rules (precedence) like arithmetic in school: powers before multiplication before addition. When the rules aren't obvious to a reader, add parentheses — they cost nothing.

Logical operators in Python behave like a lazy assistant: `and` stops as soon as it finds a reason to say "no", and `or` stops as soon as it finds a "yes". They return the value that made the decision, not just True/False.

## [technical] How it works

### Arithmetic details

- `/` true division → float. `//` floor division → rounds toward −∞ (`-7 // 2 == -4`).
- `%` remainder has the sign of the divisor (`-7 % 3 == 2`); `a == (a // b) * b + a % b` always holds.
- `**` is right-associative: `2 ** 3 ** 2 == 2 ** 9`. `-2 ** 2 == -4` (unary minus binds weaker than `**`).
- `divmod(a, b)` returns `(a // b, a % b)`.

### Precedence (high → low)

1. `**`
2. unary `+x`, `-x`, `~x`
3. `* / // % @`
4. `+ -`
5. `<< >>`
6. `&`, then `^`, then `|`
7. comparisons, `in`, `is`
8. `not`, then `and`, then `or`
9. conditional expression `a if c else b`, then `lambda`, then `:=`

Note: `&` binds **tighter than** comparisons, so `a > 0 & b > 0` means `a > (0 & b) > 0`. Always write `(a > 0) & (b > 0)`.

### Chained comparisons

`0 < x < 10` means `0 < x and x < 10` (with `x` evaluated once).

### Logical operators return operands

```pysnippet
0 or "default"    # 'default'
"a" and "b"       # 'b'
None and 1/0      # None (1/0 never runs)
```

### Augmented assignment and mutability

`x += 1` on an int rebinds `x` to a new object. `lst += [4]` on a list **mutates it in place** (visible through aliases), while `lst = lst + [4]` creates a new list.

### Operator overloading

Classes define operators through special methods: `__add__`, `__mul__`, `__matmul__`, `__eq__`, `__lt__`, `__contains__`. That's how NumPy arrays support `a + b` element-wise and how PyTorch tensors build computation graphs.

### Membership cost

`x in list` scans the list (O(n)); `x in set` or `x in dict` is a hash lookup (O(1) on average). For repeated lookups, convert to a set.

## [example] Worked example: filtering a dataset

Keep rows where age is between 18 and 65 and the country is in a list:

```pysnippet
# Plain Python
keep = [r for r in rows if 18 <= r["age"] <= 65 and r["country"] in allowed]

# pandas / NumPy: element-wise operators and parentheses
mask = (df["age"] >= 18) & (df["age"] <= 65) & df["country"].isin(allowed)
```

Writing `df["age"] >= 18 and df["age"] <= 65` raises "The truth value of a Series is ambiguous", because `and` needs a single True/False.

## [python] In code

```python
import numpy as np

print("7/2 =", 7 / 2, " 7//2 =", 7 // 2, " -7//2 =", -7 // 2, " -7%3 =", -7 % 3, " divmod(17,5) =", divmod(17, 5))
print("2**3**2 =", 2 ** 3 ** 2, " -2**2 =", -2 ** 2, " (-2)**2 =", (-2) ** 2)
print("precedence 2 + 3 * 4 ** 2 =", 2 + 3 * 4 ** 2)

# Chained comparisons and short-circuiting
x = 5
print("0 < x < 10:", 0 < x < 10)
print("0 or 'default' ->", 0 or "default", "|  'a' and 'b' ->", "a" and "b")
config = {"lr": 0.0}
print("buggy default:", config.get("lr") or 1e-3, "  correct:", config.get("lr", 1e-3))

def expensive():
    print("  (expensive called)"); return True
print("False and expensive():", False and expensive())

# Membership: list vs set
import time
items = list(range(200_000)); s = set(items)
t = time.perf_counter(); _ = [199_999 in items for _ in range(200)]; t_list = time.perf_counter() - t
t = time.perf_counter(); _ = [199_999 in s for _ in range(200)]; t_set = time.perf_counter() - t
print(f"list lookup {t_list * 1e3:.1f} ms vs set lookup {t_set * 1e3:.3f} ms")

# In-place += on lists affects aliases
a = [1, 2]; b = a; a += [3]
c = [1, 2]; d = c; c = c + [3]
print("after += alias sees:", b, " | after c = c + [...] alias sees:", d)

# NumPy element-wise operators
ages = np.array([15, 22, 40, 70, 30])
mask = (ages >= 18) & (ages <= 65)
print("mask:", mask, " kept:", ages[mask], " not mask:", ages[~mask])
A = np.array([[1, 2], [3, 4]]); B = np.array([[0, 1], [1, 0]])
print("A * B (element-wise):\n", A * B, "\nA @ B (matrix):\n", A @ B)
```

## [mistakes] Common mistakes

- **Using `and`/`or` on arrays or Series** instead of `&`/`|`.
- **Missing parentheses around comparisons with `&`.**
- **`x or default` when 0, `""` or `[]` are valid values.**
- **Expecting `//` to truncate toward zero** for negative numbers.
- **Using `is` to compare numbers or strings.**
- **Repeated `in` checks on large lists** instead of sets.

## [summary] Key takeaways

- `/` returns floats, `//` floors toward −∞, `%` follows the divisor's sign, `**` is right-associative.
- `and`/`or` short-circuit and return operands; beware falsy valid values.
- Use `&`, `|`, `~` with parentheses for NumPy/pandas masks, and `@` for matrix multiplication.
- When precedence isn't obvious, add parentheses.
