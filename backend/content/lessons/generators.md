---
slug: generators
summary: Iterators produce values one at a time, and generators are the easy way to write them with yield. They stream huge datasets with constant memory, build lazy pipelines, batch data and power token-by-token LLM streaming.
difficulty: intermediate
minutes: 35
prerequisites: [python-functions, python-loops]
visualizations: []
next: lambda-functions
tags: [python, generators, iterators, yield, lazy evaluation, streaming, itertools]
practice:
  - q: "Write a generator batched(iterable, n) that yields lists of n items (the last batch may be shorter)."
    solution: "def batched(iterable, n):\n    batch = []\n    for item in iterable:\n        batch.append(item)\n        if len(batch) == n:\n            yield batch\n            batch = []\n    if batch:\n        yield batch\n(Python 3.12+ also has itertools.batched, which yields tuples.)"
  - q: "Write a generator read_jsonl(path) that yields parsed records one at a time and skips blank lines. Why is this better than json.load-ing everything?"
    solution: "def read_jsonl(path):\n    with open(path, encoding='utf-8') as f:\n        for line in f:\n            if line.strip():\n                yield json.loads(line)\nMemory stays constant regardless of file size, processing can start immediately, and it composes with other generators (filter, batch) lazily."
  - q: "What does this print? g = (x * x for x in range(3)); print(list(g)); print(list(g))"
    solution: "[0, 1, 4] then []. A generator is an iterator: once exhausted it produces nothing. Re-create it (or use a list) to iterate again."
interview:
  - q: "What's the difference between an iterable, an iterator and a generator?"
    a: "An iterable is anything you can loop over: it has __iter__ returning an iterator (lists, dicts, files). An iterator has __next__ (and __iter__ returning itself); it yields items until StopIteration and is consumed once. A generator is an iterator created by a function containing yield (or a generator expression); Python implements __iter__/__next__ for you and suspends/resumes the function's state between values."
  - q: "How are generators used for streaming LLM responses?"
    a: "The API returns tokens incrementally (server-sent events). A client library exposes them as an iterator/generator (or async generator) that yields each chunk as it arrives; your code loops over it, displaying or forwarding tokens immediately, which minimises time-to-first-token for users. Web frameworks (FastAPI StreamingResponse) accept generators to stream responses to browsers."
quiz:
  - kind: mcq
    prompt: "Calling a generator function (one that contains yield):"
    options: ["Runs it to completion", "Returns a generator object without running the body yet", "Raises StopIteration", "Returns a list"]
    answer: 1
    explanation: "The body runs lazily on each next()."
  - kind: mcq
    prompt: "When a generator has no more values, next() raises:"
    options: ["IndexError", "StopIteration", "ValueError", "GeneratorExit"]
    answer: 1
    explanation: "for loops handle it automatically."
  - kind: mcq
    prompt: "Memory used by sum(x for x in range(10**8)) is:"
    options: ["Proportional to 10⁸", "Roughly constant", "Zero", "It crashes"]
    answer: 1
    explanation: "Values are produced and discarded one at a time."
  - kind: mcq
    prompt: "`yield from sub()` inside a generator:"
    options: ["Returns sub's result once", "Yields every value produced by sub()", "Creates a thread", "Is a syntax error"]
    answer: 1
    explanation: "Delegates to a sub-generator."
---

## [overview] What are generators and iterators?

An **iterator** is an object that produces values one at a time via `next()`, raising `StopIteration` when done. A `for` loop is just repeated `next()` calls.

A **generator** is the easiest way to create an iterator: write a function that uses `yield` instead of `return`.

```pysnippet
def countdown(n):
    while n > 0:
        yield n          # pause here, hand out n
        n -= 1           # resume here on the next request

for x in countdown(3):
    print(x)             # 3, 2, 1
```

Each `yield` **suspends** the function, keeping its local variables, until the next value is requested. Nothing runs until someone asks for values — **lazy evaluation**.

**Generator expressions** are the comprehension form: `(x * x for x in data)`.

## [why] Why this matters for AI engineers

- **Datasets bigger than memory**: stream lines from a 100 GB corpus, rows from a database, files from object storage.
- **Data pipelines**: chain read → clean → filter → tokenize → batch lazily, processing one item at a time.
- **Batching** examples for inference or embedding APIs.
- **LLM streaming**: SDKs yield tokens as they arrive; FastAPI streams generators to clients.
- **PyTorch `IterableDataset`** and Hugging Face streaming datasets are built on iterators.

## [intuition] The intuition

A list is a printed book: every page exists at once and takes up shelf space. A generator is a storyteller: it tells you the next part only when you ask, remembering where it left off. A storyteller can tell an infinitely long story without needing an infinitely large shelf.

## [technical] How it works

### The iterator protocol

```pysnippet
it = iter([10, 20])
next(it)      # 10
next(it)      # 20
next(it)      # raises StopIteration
```

You can write iterator classes with `__iter__` and `__next__`, but generators are almost always simpler.

### Generator mechanics

- Calling a generator function returns a generator object; the body hasn't started.
- Each `next()` runs until the next `yield`, returns that value, and freezes the state.
- When the function ends (or hits `return`), `StopIteration` is raised.
- Generators are **single-pass**: once exhausted, they stay empty.

### Pipelines of generators

```pysnippet
def read_lines(path):
    with open(path, encoding="utf-8") as f:
        yield from f

def non_empty(lines):
    return (l.strip() for l in lines if l.strip())

def batched(items, n):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch

for batch in batched(non_empty(read_lines("corpus.txt")), 64):
    embed(batch)
```

Only one batch is in memory at a time, no matter how big the file is.

### `yield from`

Delegates to another iterable or generator, yielding all its values.

### `itertools` essentials

| Function | Does |
|---|---|
| `islice(it, n)` | take the first n items lazily |
| `chain(a, b)` | concatenate iterables |
| `count()`, `cycle()`, `repeat()` | infinite iterators |
| `groupby(it, key)` | group consecutive items |
| `accumulate(it)` | running totals |
| `batched(it, n)` (3.12+) | fixed-size tuples |
| `tee(it, n)` | split one iterator into n |

### Generators and resources

A generator that opens a file inside a `with` block closes it when the generator finishes or is garbage-collected. Close generators you abandon early (`gen.close()`) if they hold resources.

### Sending values and async generators

Generators can receive values via `gen.send(x)` (coroutine style; rarely needed now). `async def` functions with `yield` are **async generators**, consumed with `async for` — used for streaming API responses.

## [example] Worked example: memory comparison

Summing squares of 10 million numbers:

- **List**: `sum([x * x for x in range(10_000_000)])` builds a list of 10 million Python ints first: roughly 80 MB of pointers plus the int objects (hundreds of MB).
- **Generator**: `sum(x * x for x in range(10_000_000))` creates each square, adds it, and throws it away: a few hundred bytes regardless of size.

Both give the same answer; only one scales to arbitrarily large inputs.

## [python] In code

```python
import itertools, json, os, sys, tempfile, time

def countdown(n):
    print("  (generator started)")
    while n > 0:
        yield n
        n -= 1

gen = countdown(3)
print("created, nothing printed yet:", type(gen).__name__)
print(next(gen), next(gen), list(gen), list(gen))

# Lazy pipeline over a JSONL file
path = os.path.join(tempfile.mkdtemp(), "data.jsonl")
with open(path, "w", encoding="utf-8") as f:
    for i in range(10):
        f.write(json.dumps({"id": i, "text": "" if i % 4 == 0 else f"example number {i}"}) + "\n")

def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def with_text(records):
    return (r for r in records if r["text"])

def batched(items, n):
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch

for b in batched(with_text(read_jsonl(path)), 3):
    print("batch ids:", [r["id"] for r in b])

# Memory: list vs generator
lst = [x * x for x in range(1_000_000)]
gen_expr = (x * x for x in range(1_000_000))
print(f"list object: {sys.getsizeof(lst):,} bytes, generator: {sys.getsizeof(gen_expr)} bytes")

# Infinite generators + islice
def token_ids():
    i = 0
    while True:
        yield i
        i += 1
print("first 5 of an infinite stream:", list(itertools.islice(token_ids(), 5)))

# Simulated LLM token streaming
def stream_completion(text, delay=0.01):
    for token in text.split():
        time.sleep(delay)
        yield token + " "

t0 = time.perf_counter(); first = None; out = []
for tok in stream_completion("Generators let you show tokens as soon as they arrive"):
    if first is None:
        first = time.perf_counter() - t0
    out.append(tok)
print(f"time to first token {first * 1e3:.0f} ms, total {(time.perf_counter() - t0) * 1e3:.0f} ms:", "".join(out).strip())

# itertools helpers
print(list(itertools.chain([1, 2], (3, 4))), list(itertools.accumulate([0.5, 0.25, 0.25])))
for key, group in itertools.groupby(sorted(["cat", "car", "dog", "deer"]), key=lambda w: w[0]):
    print(key, list(group))
```

## [mistakes] Common mistakes

- **Iterating a generator twice** and getting nothing the second time.
- **Calling `len()` on a generator** (not supported) — count while iterating or use a list.
- **Accidentally materialising** a stream with `list(...)` on huge data.
- **Forgetting the final partial batch** in batching code.
- **Holding resources open** in abandoned generators.
- **Using generators where random access is needed** (indexing, shuffling) — use a list or a map-style dataset.

## [summary] Key takeaways

- Iterators produce values on demand; generators create them easily with `yield`.
- Generators are lazy, single-pass and memory-efficient — ideal for streaming data.
- Chain generators into pipelines (read → filter → batch) and use `itertools` for common patterns.
- LLM token streaming, `IterableDataset` and streaming datasets are generator-based.
