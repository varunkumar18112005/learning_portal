---
slug: python-collections
summary: "Lists, tuples, sets and dictionaries hold many values together. Learn what each one is good for and how to choose between them."
difficulty: beginner
minutes: 40
prerequisites: [python-variables, python-loops]
visualizations: []
next: list-comprehensions
tags: [python, list, tuple, set, dict, collections, counter, defaultdict, complexity]
practice:
  - q: "Count word frequencies in a sentence and print the 3 most common words."
    solution: "from collections import Counter; Counter(text.lower().split()).most_common(3). Without Counter: counts = {}; for w in words: counts[w] = counts.get(w, 0) + 1; sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]."
  - q: "You have a list of 10,000 blocked phone numbers and must check every incoming call against it. Which collection should hold the numbers, and why?"
    solution: "A set. Checking `number in blocked` is almost instant in a set, while a list is searched from the start every time."
  - q: "Group the words ['tea', 'sun', 'book', 'pen', 'lamp'] by their length in a dictionary."
    solution: "groups = {}\nfor word in words:\n    groups.setdefault(len(word), []).append(word)\nprint(groups)  # {3: ['tea', 'sun', 'pen'], 4: ['book', 'lamp']}"
interview:
  - q: "Compare lists, tuples, sets and dicts."
    a: "List: ordered, mutable, allows duplicates; O(1) index and append, O(n) membership and insert at the front. Tuple: ordered, immutable, hashable if its contents are, lighter; used for fixed records and dict keys. Set: unordered, unique, mutable, O(1) average membership/add/remove, set algebra. Dict: key→value mapping with unique hashable keys, insertion-ordered (3.7+), O(1) average lookup/insert/delete."
  - q: "Why must dictionary keys be hashable, and why can't a list be a key?"
    a: "Dicts store entries in a hash table indexed by hash(key). If a key's contents could change after insertion, its hash would change and the entry would be lost in the wrong bucket. Lists are mutable, so they define no hash; tuples of immutable values (or frozensets) can be used instead."
quiz:
  - kind: mcq
    prompt: "Which structure gives O(1) average-time membership tests?"
    options: ["list", "tuple", "set", "string"]
    answer: 2
    explanation: "Sets (and dict keys) use hashing."
  - kind: mcq
    prompt: "Which can be used as a dictionary key?"
    options: ["[1, 2]", "{1, 2}", "(1, 2)", "{'a': 1}"]
    answer: 2
    explanation: "Tuples of hashable items are hashable."
  - kind: numeric
    prompt: "len({1, 2, 2, 3, 3, 3})?"
    answer: 3
    tolerance: 0
    explanation: "Sets keep unique elements."
  - kind: mcq
    prompt: "d.get('missing', 0) on a dict without that key returns:"
    options: ["KeyError", "None", "0", "'missing'"]
    answer: 2
    explanation: "get returns the default instead of raising."
  - kind: mcq
    prompt: "Since Python 3.7, dictionaries:"
    options: ["Are sorted by key", "Preserve insertion order", "Have random order", "Cannot be iterated"]
    answer: 1
    explanation: "Insertion order is guaranteed."
---

## [overview] What are Python's collections?

A **collection** holds many values under one name. Python has four main kinds:

| Kind | Written as | Use it for |
|---|---|---|
| **list** | `["pen", "book"]` | items in order that you may change |
| **tuple** | `(10, 20)` | a fixed group that does not change |
| **dictionary** | `{"pen": 10, "book": 50}` | looking up a value by its name |
| **set** | `{"red", "blue"}` | unique items, with no repeats |

If you are not sure which one to use, start with a list. Use a dictionary when each item has a name or a label.

## [why] Why this matters for AI engineers

- **Vocabularies** (token → id) are dicts; **stop-word lists** should be sets.
- **Configs, JSON API responses and LLM tool arguments** are nested dicts and lists.
- **Batches** of examples are lists; **shapes** and **coordinates** are tuples.
- **Counting** labels, tokens or errors is a `Counter` one-liner.
- Choosing a list where a set belongs can make a pipeline thousands of times slower.

## [intuition] The intuition

- A **list** is a numbered shopping list: order matters, you can cross items out or add more, and the same item can appear twice.
- A **tuple** is a sealed envelope with a fixed number of slots, like a (latitude, longitude) pair.
- A **set** is a guest list: either you're on it or you're not; no duplicates, and checking is instant.
- A **dict** is a phone book: look up a name (key) to get a number (value) instantly, without scanning every page.

## [technical] How it works

### Lists

```pysnippet
xs = [3, 1, 2]
xs.append(4)
xs.extend([5, 6])
xs.insert(0, 0)
xs.pop()
xs.remove(3)            # remove by index (end) / by value
xs.sort()
sorted(xs, reverse=True)
xs[1:3], len(xs), xs.index(2), xs.count(1)
```

A list is a dynamic array: O(1) indexing and amortised O(1) `append`, but O(n) `insert(0, x)`, `pop(0)` and `in`. For queues use `collections.deque` (O(1) at both ends).

### Tuples

```pysnippet
point = (3, 4)
x, y = point                      # unpacking
single = (5,)                     # note the comma
```

Immutable and hashable (if contents are), so they can be dict keys or set members. `namedtuple` or dataclasses give fields names.

### Sets

```pysnippet
a, b = {1, 2, 3}, {2, 3, 4}
a | b, a & b, a - b, a ^ b        # union, intersection, difference, symmetric difference
a.add(5)
a.discard(9)
```

`{}` is an empty **dict**; use `set()` for an empty set. Elements must be hashable.

### Dictionaries

```pysnippet
vocab = {"<pad>": 0, "hello": 1}
vocab["world"] = 2
vocab.get("missing", -1)
for token, idx in vocab.items(): ...
vocab.keys(), vocab.values()
{**defaults, **overrides}        # merge (later wins); also defaults | overrides
```

Hash-table lookups are O(1) on average. Keys must be hashable.

### The `collections` module

- `Counter(iterable)`: counts; `.most_common(k)`, arithmetic between counters.
- `defaultdict(list)`: missing keys get a default value automatically.
- `deque(maxlen=n)`: fast queue; a bounded deque is a sliding window / recent-history buffer (e.g. chat memory).
- `namedtuple("Point", "x y")`: lightweight records.

### Complexity cheat sheet (average)

| Operation | list | set / dict |
|---|---|---|
| `x in c` | O(n) | O(1) |
| add | append O(1) | O(1) |
| remove by value | O(n) | O(1) |
| index access | O(1) | – (dict by key O(1)) |

### Copies and nesting

`list(xs)`, `xs[:]`, `d.copy()` are **shallow**: nested lists/dicts are shared. Use `copy.deepcopy` for independent nested structures. Avoid `[[0] * 3] * 3` — it repeats the same inner list three times.

## [example] Worked example: a shopping cart

A dictionary links each item to its price, and a list holds what you put in the cart.

```python
prices = {"bread": 40, "milk": 30, "eggs": 60}
cart = ["milk", "bread", "milk"]

total = 0
for item in cart:
    total += prices[item]

print("Cart:", cart)
print("Total:", total)
print("Different items:", len(set(cart)))
```

```output
Cart: ['milk', 'bread', 'milk']
Total: 100
Different items: 2
```

- The **list** keeps the order and allows `milk` twice.
- The **dictionary** finds a price by name.
- The **set** keeps each item once.

## [python] Programs for each collection

### List: ordered, can change

```python
tasks = ["email", "report"]

tasks.append("call")          # add at the end
tasks.insert(0, "meeting")    # add at position 0
tasks.remove("email")         # remove by value
tasks[1] = "final report"     # replace by position

print(tasks)
print("first:", tasks[0], "| last:", tasks[-1], "| how many:", len(tasks))

numbers = [40, 10, 30]
numbers.sort()
print(numbers)
```

```output
['meeting', 'final report', 'call']
first: meeting | last: call | how many: 3
[10, 30, 40]
```

Follow the list line by line: add "call" at the end, put "meeting" at the start, remove "email", then change the second item.

### Tuple: ordered, cannot change

```python
point = (3, 7)
x, y = point

print("x is", x, "and y is", y)

try:
    point[0] = 5
except TypeError as error:
    print("Error:", error)
```

```output
x is 3 and y is 7
Error: 'tuple' object does not support item assignment
```

Use a tuple for values that belong together and should stay fixed, such as a position or a date.

### Set: no duplicates

```python
maths = {"Asha", "Ben", "Chen"}
physics = {"Ben", "Dev"}

print("both:       ", sorted(maths & physics))
print("either:     ", sorted(maths | physics))
print("only maths: ", sorted(maths - physics))

visits = ["Asha", "Ben", "Asha", "Asha"]
print("different visitors:", len(set(visits)))
```

```output
both:        ['Ben']
either:      ['Asha', 'Ben', 'Chen', 'Dev']
only maths:  ['Asha', 'Chen']
different visitors: 2
```

A set has no fixed order, so the program sorts the names before printing.

### Dictionary: look up a value by its key

```python
stock = {"pen": 20, "book": 5}

stock["bag"] = 3              # add a new key
stock["pen"] -= 2             # change a value

print(stock)
print(stock["book"])
print(stock.get("ruler", 0))  # 0 when the key is missing

for name, count in stock.items():
    print(name, "->", count)
```

```output
{'pen': 18, 'book': 5, 'bag': 3}
5
0
pen -> 18
book -> 5
bag -> 3
```

`stock["book"]` gives the value for "book". `get("ruler", 0)` gives 0 instead of an error, because there is no ruler.

### Count things with a dictionary

```python
votes = ["tea", "coffee", "tea", "juice", "tea", "coffee"]
counts = {}

for vote in votes:
    counts[vote] = counts.get(vote, 0) + 1

print(counts)
```

```output
{'tea': 3, 'coffee': 2, 'juice': 1}
```

Python has a ready-made tool for the same job:

```python
from collections import Counter

votes = ["tea", "coffee", "tea", "juice", "tea", "coffee"]
print(Counter(votes).most_common(1))
```

```output
[('tea', 3)]
```

`Counter` counts everything for you. `most_common(1)` gives the top item and how often it appears.

### Collections inside collections

```python
students = [
    {"name": "Asha", "marks": [80, 90]},
    {"name": "Ben", "marks": [60, 75]},
]

for student in students:
    average = sum(student["marks"]) / len(student["marks"])
    print(student["name"], average)
```

```output
Asha 85.0
Ben 67.5
```

`students` is a list of dictionaries. The loop takes one student at a time and calculates the average of that student's marks.

### Which one should you use?

| You need | Use |
|---|---|
| Items in order that may change | list `[ ]` |
| A few fixed values that belong together | tuple `( )` |
| Unique items, or fast "is it in there?" checks | set `{ }` |
| Find a value by a name or id | dictionary `{key: value}` |

## [mistakes] Common mistakes

- **Using a list for membership checks** on large collections.
- **`{}` for an empty set** (it's a dict).
- **`[[0] * n] * m`** creating shared inner lists.
- **Modifying a dict while iterating over it** (RuntimeError).
- **`d[key]` on possibly missing keys** — use `get`, `defaultdict` or `in` checks.
- **Shallow copies of nested configs** leading to shared state.

## [summary] Key takeaways

- list = ordered and mutable; tuple = fixed and hashable; set = unique with O(1) membership; dict = O(1) key → value lookup.
- `Counter`, `defaultdict`, `deque` and `namedtuple` solve common tasks in one line.
- Choose structures by the operations you need; membership on lists is O(n).
- Watch out for shallow copies and shared nested objects.
