---
slug: python-collections
summary: Lists, tuples, sets and dictionaries are Python's workhorse data structures. Choosing the right one — and knowing their costs — makes code faster and clearer, from building vocabularies to batching data and storing configs.
difficulty: beginner
minutes: 40
prerequisites: [python-variables, python-loops]
visualizations: []
next: list-comprehensions
tags: [python, list, tuple, set, dict, collections, counter, defaultdict, complexity]
practice:
  - q: "Count word frequencies in a sentence and print the 3 most common words."
    solution: "from collections import Counter; Counter(text.lower().split()).most_common(3). Without Counter: counts = {}; for w in words: counts[w] = counts.get(w, 0) + 1; sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:3]."
  - q: "You need to check, for each of 1 million incoming tokens, whether it's in a vocabulary of 50,000 words. Which data structure should hold the vocabulary and why?"
    solution: "A set (or dict mapping word → id). Membership is O(1) on average via hashing; a list would be O(n) per lookup — 50,000 comparisons each, ~5×10¹⁰ in total."
  - q: "Group a list of (label, text) pairs into a dict mapping each label to a list of texts."
    solution: "from collections import defaultdict; groups = defaultdict(list); for label, text in pairs: groups[label].append(text). Or with a plain dict: groups.setdefault(label, []).append(text)."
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

| Type | Syntax | Ordered | Mutable | Duplicates | Typical use |
|---|---|---|---|---|---|
| `list` | `[1, 2, 3]` | ✓ | ✓ | ✓ | sequences you add to / change |
| `tuple` | `(1, 2, 3)` | ✓ | ✗ | ✓ | fixed records, return values, dict keys |
| `set` | `{1, 2, 3}` | ✗ | ✓ | ✗ | uniqueness, fast membership, set algebra |
| `dict` | `{"a": 1}` | insertion order | ✓ | unique keys | mapping keys → values |

The `collections` module adds specialised versions: `Counter`, `defaultdict`, `deque`, `namedtuple`, `OrderedDict`.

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
xs.append(4); xs.extend([5, 6]); xs.insert(0, 0)
xs.pop(); xs.remove(3)            # remove by index (end) / by value
xs.sort(); sorted(xs, reverse=True)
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
a.add(5); a.discard(9)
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

## [example] Worked example: building a vocabulary

Corpus: `["the cat sat", "the dog sat", "a cat ran"]`.

1. Count tokens: `Counter` → the: 2, cat: 2, sat: 2, dog: 1, a: 1, ran: 1.
2. Keep tokens with count ≥ 2, add special tokens: `["<pad>", "<unk>", "the", "cat", "sat"]`.
3. Map to ids: `{tok: i for i, tok in enumerate(tokens)}` → `{"<pad>": 0, "<unk>": 1, "the": 2, "cat": 3, "sat": 4}`.
4. Encode "the dog sat": `[vocab.get(t, vocab["<unk>"]) for t in sentence.split()]` → `[2, 1, 4]`.

Every lookup is an O(1) dict access, so encoding millions of tokens stays fast.

## [python] In code

```python
from collections import Counter, defaultdict, deque, namedtuple
import time

corpus = ["the cat sat", "the dog sat", "a cat ran"]
counts = Counter(tok for line in corpus for tok in line.split())
print("counts:", counts.most_common(3))

tokens = ["<pad>", "<unk>"] + [t for t, c in counts.items() if c >= 2]
vocab = {tok: i for i, tok in enumerate(tokens)}
encode = lambda s: [vocab.get(t, vocab["<unk>"]) for t in s.split()]
print("vocab:", vocab, " encode('the dog sat'):", encode("the dog sat"))

# Grouping with defaultdict
pairs = [("spam", "win money"), ("ham", "see you at 5"), ("spam", "free prize")]
groups = defaultdict(list)
for label, text in pairs:
    groups[label].append(text)
print(dict(groups))

# Sets: uniqueness and algebra
a, b = {"cat", "dog", "fish"}, {"dog", "bird"}
print("union", a | b, "intersection", a & b, "difference", a - b)

# Tuples as dict keys (e.g. bigram counts)
bigrams = Counter(zip("the cat sat on the cat".split(), "the cat sat on the cat".split()[1:]))
print("bigram ('the','cat'):", bigrams[("the", "cat")])

# deque as a bounded chat history
history = deque(maxlen=3)
for msg in ["hi", "how are you", "tell me a joke", "another one"]:
    history.append(msg)
print("last 3 messages:", list(history))

Point = namedtuple("Point", "x y")
p = Point(3, 4)
print(p, p.x, (p.x**2 + p.y**2) ** 0.5)

# Membership speed: list vs set
vocab_list = [f"w{i}" for i in range(50_000)]; vocab_set = set(vocab_list)
queries = [f"w{i}" for i in range(0, 100_000, 50)]
t = time.perf_counter(); hits_l = sum(q in vocab_list for q in queries); tl = time.perf_counter() - t
t = time.perf_counter(); hits_s = sum(q in vocab_set for q in queries); ts = time.perf_counter() - t
print(f"list: {tl * 1e3:.1f} ms, set: {ts * 1e3:.3f} ms, same hits: {hits_l == hits_s}")

# The nested-list pitfall
grid_bad = [[0] * 3] * 3; grid_bad[0][0] = 1
grid_ok = [[0] * 3 for _ in range(3)]; grid_ok[0][0] = 1
print("bad:", grid_bad, " ok:", grid_ok)

# Merging configs
defaults = {"lr": 1e-3, "epochs": 10}; overrides = {"lr": 3e-4}
print({**defaults, **overrides}, defaults | overrides)
```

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
