---
slug: python-operators
summary: "Operators are the symbols that calculate and compare: + - * /, ==, >, and, or, not, in. Learn each group with a small program and see which operator runs first."
difficulty: beginner
minutes: 25
prerequisites: [python-variables]
visualizations: []
next: python-conditionals
tags: [python, operators, arithmetic, comparison, logical, precedence, short-circuit]
practice:
  - q: "Evaluate: 7 // 2, -7 // 2, 7 % 3, -7 % 3, 2 ** 3 ** 2."
    solution: "3, −4 (floor division rounds toward −∞), 1, 2 (result has the sign of the divisor), 512 (** is right-associative: 2 ** 9)."
  - q: "A shop packs 50 eggs into boxes of 12. Use operators to find how many full boxes there are and how many eggs are left over."
    solution: "boxes = 50 // 12 gives 4, and left = 50 % 12 gives 2."
  - q: "A person gets a discount if they are under 12 or over 60, but only on weekdays. Write the condition using age and is_weekend."
    solution: "(age < 12 or age > 60) and not is_weekend. The brackets are needed because `and` runs before `or`."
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

An **operator** is a symbol that does something with values. In `5 + 3`, the operator is `+`, and it adds the two numbers.

These are the groups you will use:

| Group | Symbols | Example | Result |
|---|---|---|---|
| Arithmetic (maths) | `+ - * / // % **` | `7 + 2` | `9` |
| Assignment (save a value) | `= += -=` | `total += 5` | adds 5 to `total` |
| Comparison (compare) | `== != < <= > >=` | `7 > 2` | `True` |
| Logical (join conditions) | `and or not` | `True and False` | `False` |
| Membership (is it inside?) | `in`, `not in` | `"a" in "cat"` | `True` |
| Identity (same object?) | `is`, `is not` | `x is None` | `True` or `False` |

Notice that `=` **saves** a value, and `==` **compares** two values.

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

## [example] Worked example: a shopping bill

You buy 3 notebooks at 45 each and 2 pens at 10 each. The shop takes 10% off, and you pay with a 200 note.

```python
notebooks = 3 * 45
pens = 2 * 10
total = notebooks + pens
discount = total * 10 / 100
to_pay = total - discount
change = 200 - to_pay

print("Total:", total)
print("Discount:", discount)
print("To pay:", to_pay)
print("Change:", change)
print("Is 200 enough?", 200 >= to_pay)
```

```output
Total: 155
Discount: 15.5
To pay: 139.5
Change: 60.5
Is 200 enough? True
```

- `*` and `+` build the total, `-` subtracts the discount.
- `/` always gives a decimal number, which is why the discount shows as `15.5`.
- `>=` compares two values and answers `True` or `False`.

## [python] Programs for each operator

Each program below shows one group of operators. Change the numbers and press **Run** again to see what happens.

### Arithmetic operators

```python
a = 17
b = 5

print("a + b  =", a + b)     # add
print("a - b  =", a - b)     # subtract
print("a * b  =", a * b)     # multiply
print("a / b  =", a / b)     # divide (always a decimal)
print("a // b =", a // b)    # divide and drop the decimal part
print("a % b  =", a % b)     # remainder
print("a ** b =", a ** b)    # power: 17 x 17 x 17 x 17 x 17
```

```output
a + b  = 22
a - b  = 12
a * b  = 85
a / b  = 3.4
a // b = 3
a % b  = 2
a ** b = 1419857
```

`//` and `%` work well together. For example, turning minutes into hours and minutes:

```python
minutes = 135
print(minutes // 60, "hours", minutes % 60, "minutes")
```

```output
2 hours 15 minutes
```

`/` gives the exact answer (3.4). `//` keeps only the whole part (3). `%` gives what is left over (17 = 3 × 5 + **2**).

### Assignment operators

`score += 5` is a short way to write `score = score + 5`.

```python
score = 10
score += 5
print("after += 5:", score)
score -= 3
print("after -= 3:", score)
score *= 2
print("after *= 2:", score)
score /= 4
print("after /= 4:", score)
```

```output
after += 5: 15
after -= 3: 12
after *= 2: 24
after /= 4: 6.0
```

Each line takes the current score, changes it and saves the new value back in `score`.

### Comparison operators

A comparison always gives `True` or `False`.

```python
marks = 72
pass_mark = 40

print("equal:           ", marks == pass_mark)
print("not equal:       ", marks != pass_mark)
print("greater than:    ", marks > pass_mark)
print("less than:       ", marks < pass_mark)
print("at least:        ", marks >= pass_mark)
print("between 60 and 80:", 60 <= marks <= 80)
```

```output
equal:            False
not equal:        True
greater than:     True
less than:        False
at least:         True
between 60 and 80: True
```

`marks` is 72 and `pass_mark` is 40, so "equal" is `False` and "greater than" is `True`. The last line asks if 72 is between 60 and 80.

### Logical operators

`and` needs both sides to be true, `or` needs at least one, and `not` reverses the answer.

```python
age = 20
has_ticket = True
is_member = False

print("can enter:   ", age >= 18 and has_ticket)
print("gets discount:", is_member or age < 12)
print("not a member:", not is_member)
```

```output
can enter:    True
gets discount: False
not a member: True
```

The person is 20 **and** has a ticket, so they can enter. They are not a member and not younger than 12, so there is no discount.

### Membership operators

`in` checks whether a value is inside a list or a piece of text.

```python
fruits = ["apple", "banana", "mango"]

print("banana" in fruits)
print("grape" in fruits)
print("grape" not in fruits)
print("cat" in "education")
```

```output
True
False
True
True
```

"banana" is in the list, so the answer is `True`. The last line finds the letters "cat" inside the word "edu**cat**ion".

### Identity operators

`==` asks "do they have the same value?". `is` asks "are they the very same object?".

```python
a = [1, 2, 3]
b = a            # b is another name for the same list
c = [1, 2, 3]    # c is a new list with the same values

print("a == c:", a == c)
print("a is c:", a is c)
print("a is b:", a is b)

result = None
print("no result yet:", result is None)
```

```output
a == c: True
a is c: False
a is b: True
no result yet: True
```

`a` and `c` look the same but are two separate lists, like two copies of the same book. `a` and `b` are one list with two names.

### Bitwise operators

These work on the binary digits (bits) of whole numbers. You will use them less often.

```python
a = 6     # 110 in binary
b = 3     # 011 in binary

print("a & b  =", a & b)      # 010: bits that are 1 in both
print("a | b  =", a | b)      # 111: bits that are 1 in either
print("a ^ b  =", a ^ b)      # 101: bits that are different
print("a << 1 =", a << 1)     # 1100: shift left, same as x 2
print("a >> 1 =", a >> 1)     # 011: shift right, same as // 2
```

```output
a & b  = 2
a | b  = 7
a ^ b  = 5
a << 1 = 12
a >> 1 = 3
```

Write 6 and 3 in binary, one above the other, and compare each column. For example, `&` keeps a 1 only where both numbers have a 1.

### Which operator runs first?

`**` runs first, then `* / // %`, then `+ -`. Brackets change the order.

```python
print(2 + 3 * 4)        # 3 * 4 first
print((2 + 3) * 4)      # brackets first
print(2 * 3 ** 2)       # 3 ** 2 first
```

```output
14
20
18
```

In the first line, 3 × 4 = 12 is done first, then 2 is added. When you are not sure, use brackets.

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
