---
slug: list-comprehensions
summary: "A comprehension builds a list, dictionary or set in one readable line. Learn how it matches an ordinary loop, and when a loop is the better choice."
difficulty: beginner
minutes: 25
prerequisites: [python-collections, python-loops]
visualizations: []
next: exception-handling
tags: [python, list comprehension, dict comprehension, set comprehension, generator expression]
practice:
  - q: "Given sentences (a list of strings), build a list of their lengths in words, keeping only sentences with more than 3 words."
    solution: "[len(s.split()) for s in sentences if len(s.split()) > 3] — or, to avoid splitting twice: [n for n in (len(s.split()) for s in sentences) if n > 3]."
  - q: "Turn {'pen': 10, 'bag': 750} around so that the prices become the keys."
    solution: "{price: item for item, price in prices.items()} gives {10: 'pen', 750: 'bag'}."
  - q: "Flatten [[1, 2], [3], [4, 5, 6]] into a single list with a comprehension. In which order do the for-clauses go?"
    solution: "[x for row in nested for x in row] → [1, 2, 3, 4, 5, 6]. The for-clauses appear in the same order as the equivalent nested loops (outer first)."
interview:
  - q: "When should you use a generator expression instead of a list comprehension?"
    a: "When you only iterate over the results once and don't need them all in memory: feeding sum(), max(), any(), ''.join(), or streaming large files. A generator expression (parentheses) yields items lazily, using O(1) memory, and can short-circuit (any() stops at the first True). Use a list when you need indexing, len(), multiple passes, or to materialise results."
  - q: "Are comprehensions faster than loops?"
    a: "Usually somewhat (often 10–50%) because the loop runs in specialised bytecode without repeated .append attribute lookups. But the main benefit is readability for simple map/filter operations. For numerical work, neither is fast: vectorised NumPy is far faster. For complex logic with multiple statements or side effects, a regular loop is clearer."
quiz:
  - kind: mcq
    prompt: "What does [x**2 for x in range(5) if x % 2 == 0] produce?"
    options: ["[0, 4, 16]", "[1, 9]", "[0, 1, 4, 9, 16]", "[4, 16]"]
    answer: 0
    explanation: "Even x = 0, 2, 4 → squares 0, 4, 16."
  - kind: mcq
    prompt: "(x * 2 for x in data) creates a:"
    options: ["Tuple", "List", "Generator", "Set"]
    answer: 2
    explanation: "Parentheses make a lazy generator expression."
  - kind: mcq
    prompt: "Where does a conditional expression (if-else) go to transform each element?"
    options: ["After the for clause", "Before the for clause", "Inside range()", "It's not allowed"]
    answer: 1
    explanation: "[a if cond else b for x in xs]; a trailing if filters instead."
  - kind: mcq
    prompt: "{len(w) for w in ['a', 'bb', 'cc']} evaluates to:"
    options: ["[1, 2, 2]", "{1, 2}", "{'a': 1}", "(1, 2, 2)"]
    answer: 1
    explanation: "A set comprehension removes duplicates."
---

## [overview] What are comprehensions?

A **list comprehension** is a short way to make a new list from an old one. These two programs do the same thing:

```pysnippet
# the long way
doubled = []
for number in [1, 2, 3]:
    doubled.append(number * 2)

# the short way
doubled = [number * 2 for number in [1, 2, 3]]
```

Read the short one like a sentence: "`number * 2` **for** each `number` **in** the list". You can add `if` at the end to keep only some items.

If the short form is hard to read, use the normal loop. Both are correct.

## [why] Why this matters for AI engineers

- Data preparation is full of map-and-filter steps: tokenising sentences, filtering short documents, extracting fields from JSON records, building vocabularies.
- Comprehensions appear constantly in library code and tutorials; you must read them fluently.
- **Generator expressions** stream large datasets with constant memory (`sum(len(line) for line in open(path))`).

## [intuition] The intuition

A comprehension reads almost like English or set-builder notation in maths: "the list of $x^2$ for each $x$ in the numbers, if $x$ is even" — $\{x^2 \mid x\in S, x \text{ even}\}$. It describes **what** you want, not the bookkeeping of building it.

## [technical] How it works

### Filtering vs transforming

```pysnippet
[x for x in xs if x > 0]                 # filter: keep some items
[x if x > 0 else 0 for x in xs]          # transform: conditional expression for every item
[min(x, 1) for x in xs if x is not None] # both
```

A trailing `if` filters; an `if ... else` before `for` chooses a value.

### Nested loops

```pysnippet
flat = [x for row in matrix for x in row]               # outer loop first
pairs = [(a, b) for a in A for b in B if a != b]
transposed = [[row[i] for row in matrix] for i in range(len(matrix[0]))]
```

### Dict and set comprehensions

```pysnippet
id_to_token = {i: t for t, i in vocab.items()}
label_counts = {lab: labels.count(lab) for lab in set(labels)}   # O(n·k); Counter is better
```

### Generator expressions

Parentheses create a lazy iterator: items are produced on demand, nothing is stored.

```pysnippet
any(len(doc) > 10_000 for doc in docs)     # stops at the first long doc
max(len(line) for line in open("data.txt", encoding="utf-8"))
```

### Scope

Comprehension variables are local to the comprehension (they don't leak into the surrounding scope in Python 3).

### The walrus operator inside comprehensions

```pysnippet
[n for s in sentences if (n := len(s.split())) > 3]    # compute once, use twice
```

### When not to use them

- When the body needs several statements, error handling or side effects (printing, writing files).
- When nesting goes beyond two levels or the line gets long.
- For heavy numerical work on arrays (use NumPy).

## [example] Worked example: passing marks

Start with the ordinary loop, then write the same thing in one line.

```python
marks = [72, 35, 90, 28, 55]

# With a loop
passed = []
for m in marks:
    if m >= 40:
        passed.append(m)
print(passed)

# With a list comprehension
passed = [m for m in marks if m >= 40]
print(passed)
```

```output
[72, 90, 55]
[72, 90, 55]
```

Read it as: "give me `m`, for each `m` in `marks`, if `m` is at least 40".

## [python] Programs for comprehensions

### Change every item

```python
numbers = [1, 2, 3, 4, 5]

squares = [n * n for n in numbers]
print(squares)

names = ["asha", "ben", "chen"]
print([name.title() for name in names])
```

```output
[1, 4, 9, 16, 25]
['Asha', 'Ben', 'Chen']
```

The part before `for` says what to do with each item: `n * n` gives the square, and `name.title()` makes the first letter big.

### Keep only some items

```python
numbers = range(1, 11)
even = [n for n in numbers if n % 2 == 0]
print(even)

words = ["sun", "elephant", "tea", "computer"]
print([w for w in words if len(w) > 4])
```

```output
[2, 4, 6, 8, 10]
['elephant', 'computer']
```

The `if` at the end is a filter. Only the numbers that are even, and only the words longer than 4 letters, go into the new list.

### Choose between two results

With `if ... else`, the condition goes **before** `for`.

```python
marks = [72, 35, 90]
print(["pass" if m >= 40 else "fail" for m in marks])
```

```output
['pass', 'fail', 'pass']
```

Every mark gives a result: "pass" for 72, "fail" for 35 and "pass" for 90.

### Dictionary and set comprehensions

```python
prices = {"pen": 10, "book": 50, "bag": 400}

with_tax = {item: price * 1.1 for item, price in prices.items()}
print({item: round(price, 2) for item, price in with_tax.items()})

words = ["tea", "sun", "book"]
print({len(w) for w in words})      # a set: each length once
```

```output
{'pen': 11.0, 'book': 55.0, 'bag': 440.0}
{3, 4}
```

Curly brackets with `item: price` make a dictionary. Curly brackets with single values make a set, so the length 3 ("tea" and "sun") is there only once.

### Flatten a list of lists

```python
rows = [[1, 2, 3], [4, 5, 6]]
print([n for row in rows for n in row])
```

```output
[1, 2, 3, 4, 5, 6]
```

The loops run left to right: first each `row`, then each `n` in that row.

### Generator expression: add up without building a list

Round brackets produce the values one at a time, which saves memory on large data.

```python
total = sum(n * n for n in range(1, 101))
print(total)
```

```output
338350
```

This adds 1×1 + 2×2 + 3×3 and so on up to 100×100.

### When a normal loop is better

If a comprehension needs several conditions or does not fit on one line, write a loop. Easy to read is more important than short.

## [mistakes] Common mistakes

- **Putting the filter `if` in the wrong place** (or forgetting `else` in a conditional expression before `for`).
- **Over-nesting**: three levels of `for` in one line is unreadable; use loops or helper functions.
- **Using comprehensions for side effects** (`[print(x) for x in xs]` builds a useless list).
- **Materialising huge lists** when a generator expression would do.
- **Re-iterating a generator** — it's exhausted after one pass.

## [summary] Key takeaways

- `[expr for x in it if cond]` combines map and filter in one readable line.
- Dict `{k: v for ...}` and set `{x for ...}` comprehensions work the same way.
- Generator expressions `( ... )` are lazy and memory-efficient for single passes.
- Keep them simple; switch to a loop when logic or side effects grow.
