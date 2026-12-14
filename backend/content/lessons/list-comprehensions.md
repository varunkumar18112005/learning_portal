---
slug: list-comprehensions
summary: Comprehensions build lists, dicts and sets in a single readable expression, and generator expressions do the same lazily. They are the idiomatic way to transform and filter data in Python — when they stay simple.
difficulty: beginner
minutes: 25
prerequisites: [python-collections, python-loops]
visualizations: []
next: exception-handling
tags: [python, list comprehension, dict comprehension, set comprehension, generator expression]
practice:
  - q: "Given sentences (a list of strings), build a list of their lengths in words, keeping only sentences with more than 3 words."
    solution: "[len(s.split()) for s in sentences if len(s.split()) > 3] — or, to avoid splitting twice: [n for n in (len(s.split()) for s in sentences) if n > 3]."
  - q: "Invert a vocabulary dict {token: id} into {id: token} with a comprehension."
    solution: "id_to_token = {i: tok for tok, i in vocab.items()}"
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

A **comprehension** builds a collection from an iterable in one expression:

```pysnippet
squares = [x * x for x in range(10)]                    # list
evens = [x for x in numbers if x % 2 == 0]               # with a filter
lengths = {word: len(word) for word in words}            # dict
unique_lengths = {len(word) for word in words}           # set
total = sum(x * x for x in range(10))                    # generator expression
```

General form: `[expression for item in iterable if condition]`.

It replaces the common pattern:

```pysnippet
result = []
for item in iterable:
    if condition:
        result.append(expression)
```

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

## [example] Worked example: preparing a text dataset

```pysnippet
records = [
    {"text": "Great movie!", "label": "pos"},
    {"text": "", "label": "neg"},
    {"text": "Terrible plot and acting.", "label": "neg"},
]
label_ids = {"neg": 0, "pos": 1}

clean = [
    (r["text"].lower().strip(), label_ids[r["label"]])
    for r in records
    if r["text"].strip()
]
# [('great movie!', 1), ('terrible plot and acting.', 0)]
```

One readable expression filters empty texts, normalises case and maps labels to integers.

## [python] In code

```python
import time

numbers = list(range(-5, 10))
print([x * x for x in numbers if x % 2 == 0])
print([x if x > 0 else 0 for x in numbers])              # ReLU as a comprehension

records = [{"text": "Great movie!", "label": "pos"},
           {"text": "   ", "label": "neg"},
           {"text": "Terrible plot and acting.", "label": "neg"}]
label_ids = {"neg": 0, "pos": 1}
clean = [(r["text"].lower().strip(), label_ids[r["label"]]) for r in records if r["text"].strip()]
print(clean)

# Dict and set comprehensions
vocab = {"<pad>": 0, "the": 1, "cat": 2}
print({i: t for t, i in vocab.items()})
words = ["apple", "fig", "kiwi", "plum", "banana"]
print({len(w) for w in words}, {w: len(w) for w in words if len(w) > 3})

# Nested: flatten and transpose
matrix = [[1, 2, 3], [4, 5, 6]]
print([x for row in matrix for x in row])
print([[row[i] for row in matrix] for i in range(len(matrix[0]))])

# Walrus: compute once inside a comprehension
sentences = ["a b", "the cat sat on the mat", "one two three four"]
print([n for s in sentences if (n := len(s.split())) > 3])

# Generator expression: lazy and memory-light
import sys
gen = (x * x for x in range(1_000_000))
lst = [x * x for x in range(1_000_000)]
print("generator size:", sys.getsizeof(gen), "bytes; list size:", sys.getsizeof(lst), "bytes")
print("sum via generator:", sum(x * x for x in range(1_000_000)))
print("any long word:", any(len(w) > 5 for w in words))

# Loop vs comprehension timing
data = list(range(1_000_000))
t = time.perf_counter(); out = []
for x in data:
    if x % 3 == 0:
        out.append(x * 2)
t_loop = time.perf_counter() - t
t = time.perf_counter(); out2 = [x * 2 for x in data if x % 3 == 0]; t_comp = time.perf_counter() - t
print(f"loop {t_loop * 1e3:.0f} ms vs comprehension {t_comp * 1e3:.0f} ms, equal: {out == out2}")
```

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
