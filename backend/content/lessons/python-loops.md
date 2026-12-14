---
slug: python-loops
summary: Loops repeat work — for loops over iterables, while loops until a condition, plus enumerate, zip, range, break/continue and loop-else. Learn idiomatic iteration and when to replace Python loops with vectorised NumPy for 100× speed-ups.
difficulty: beginner
minutes: 30
prerequisites: [python-conditionals]
visualizations: []
next: python-functions
tags: [python, for, while, enumerate, zip, range, break, continue, iteration, vectorization]
practice:
  - q: "Given parallel lists names and scores, print 'rank. name: score' sorted by score descending, starting rank at 1."
    solution: "for rank, (name, score) in enumerate(sorted(zip(names, scores), key=lambda t: t[1], reverse=True), start=1):\n    print(f'{rank}. {name}: {score}')"
  - q: "Write a training loop skeleton that runs up to 100 epochs but stops early if validation loss hasn't improved for 5 epochs."
    solution: "best, patience, bad = float('inf'), 5, 0\nfor epoch in range(100):\n    train_one_epoch()\n    val = evaluate()\n    if val < best:\n        best, bad = val, 0\n    else:\n        bad += 1\n        if bad >= patience:\n            print(f'early stop at epoch {epoch}')\n            break"
  - q: "Why is removing items from a list while iterating over it a bug? Show a correct way to drop negative numbers."
    solution: "Removing shifts later elements left, so the iterator skips the element after each removal. Build a new list instead: nums = [x for x in nums if x >= 0] (or iterate over a copy: for x in nums[:]: ...)."
interview:
  - q: "Why are Python loops slow for numerical work, and what do you do about it?"
    a: "Each iteration runs interpreted bytecode, with dynamic type checks and boxed Python objects, costing tens of nanoseconds or more per element. Vectorised NumPy/pandas operations run the loop in compiled C over contiguous typed memory (often with SIMD), typically 10–100× faster. Replace element-wise loops with array operations, broadcasting and built-ins; if a loop is unavoidable, use Numba, Cython or move the work to PyTorch."
  - q: "What happens under the hood in a for loop?"
    a: "Python calls iter() on the object to get an iterator, then repeatedly calls next() until StopIteration is raised. Any object implementing __iter__ (lists, dicts, files, generators, DataLoaders) can be looped over. Iterators are consumed once; iterables like lists can produce fresh iterators each time."
quiz:
  - kind: numeric
    prompt: "How many numbers does range(2, 20, 3) produce?"
    answer: 6
    tolerance: 0
    explanation: "2, 5, 8, 11, 14, 17."
  - kind: mcq
    prompt: "What does `continue` do inside a loop?"
    options: ["Exits the loop", "Skips to the next iteration", "Restarts the loop from the beginning", "Pauses execution"]
    answer: 1
    explanation: "break exits; continue skips the rest of this iteration."
  - kind: mcq
    prompt: "The `else` block of a for loop runs when:"
    options: ["The loop body raises an error", "The loop finishes without hitting break", "The iterable is empty only", "Always"]
    answer: 1
    explanation: "Useful for search loops."
  - kind: mcq
    prompt: "zip([1, 2, 3], ['a', 'b']) yields:"
    options: ["3 pairs, padding with None", "2 pairs", "An error", "6 items"]
    answer: 1
    explanation: "zip stops at the shortest input (use strict=True to error on mismatch)."
---

## [overview] What are loops?

Loops repeat a block of code.

**`for` loops** iterate over any **iterable** (list, string, dict, file, range, generator, DataLoader):

```pysnippet
for word in ["data", "model", "loss"]:
    print(word.upper())
```

**`while` loops** repeat while a condition is true:

```pysnippet
while not converged:
    step()
```

Control statements:
- `break` — exit the loop now.
- `continue` — skip to the next iteration.
- `else` on a loop — runs only if the loop **wasn't** broken out of.

## [why] Why this matters for AI engineers

- **Training loops** (epochs × batches), **evaluation loops**, **retry loops** for API calls, **streaming** LLM tokens and **agent loops** (think → act → observe until done) are all loops.
- Knowing idioms (`enumerate`, `zip`, `dict.items()`) makes code shorter and less error-prone.
- Knowing **when not to loop** matters even more: vectorised NumPy/pandas code is often 10–100× faster than Python loops over elements.

## [intuition] The intuition

A `for` loop is "do this **for each** item in the box". A `while` loop is "keep doing this **until** something happens" — useful when you don't know the number of steps in advance (convergence, retries, an agent finishing its task).

Python loops are like processing paperwork one sheet at a time by hand; NumPy is a machine that stamps the whole stack at once. For a few hundred items it doesn't matter; for millions, it's the difference between a second and a minute.

## [technical] How it works

### Iteration helpers

```pysnippet
for i in range(5): ...                      # 0..4
for i in range(10, 0, -2): ...              # 10, 8, 6, 4, 2
for i, x in enumerate(items, start=1): ...  # index + value
for a, b in zip(xs, ys, strict=True): ...   # parallel iteration (3.10+: strict)
for key, value in config.items(): ...       # dict pairs
for x in reversed(items): ...
for x in sorted(items, key=len): ...
```

Avoid `for i in range(len(items)):` when you only need the values.

### The iterator protocol

`for x in obj` calls `iter(obj)`, then `next()` until `StopIteration`. Generators and file objects are **iterators**: they can be consumed only once.

### break, continue, else

```pysnippet
for path in candidates:
    if os.path.exists(path):
        found = path
        break
else:
    raise FileNotFoundError("no config found")
```

### while loops: always guarantee termination

```pysnippet
attempt = 0
while attempt < max_retries:
    try:
        return call_api()
    except TimeoutError:
        attempt += 1
        time.sleep(2 ** attempt)        # exponential backoff
```

Agent loops need a maximum number of steps as a safety net.

### Nested loops and complexity

Two nested loops over $n$ items do $n^2$ work: 10,000 items → 100 million iterations. Use sets/dicts for lookups, sorting, or vectorisation instead.

### Don't modify a list while iterating over it

Build a new list (comprehension) or iterate over a copy. Changing a dict's size during iteration raises `RuntimeError`.

### Vectorisation

```pysnippet
# loop
total = 0.0
for x in values:
    total += x * x
# vectorised
total = np.dot(values, values)
```

## [example] Worked example: early stopping

A training loop with patience 3, validation losses per epoch: 0.90, 0.75, 0.70, 0.71, 0.69, 0.72, 0.73, 0.74.

| epoch | val loss | best | epochs without improvement |
|---|---|---|---|
| 0 | 0.90 | 0.90 | 0 |
| 1 | 0.75 | 0.75 | 0 |
| 2 | 0.70 | 0.70 | 0 |
| 3 | 0.71 | 0.70 | 1 |
| 4 | 0.69 | 0.69 | 0 |
| 5 | 0.72 | 0.69 | 1 |
| 6 | 0.73 | 0.69 | 2 |
| 7 | 0.74 | 0.69 | 3 → **break** |

The best checkpoint is from epoch 4.

## [python] In code

```python
import time
import numpy as np

# Idiomatic iteration
names, scores = ["ana", "ben", "cy"], [0.81, 0.93, 0.77]
for rank, (name, score) in enumerate(sorted(zip(names, scores), key=lambda t: t[1], reverse=True), start=1):
    print(f"{rank}. {name}: {score}")
for key, value in {"lr": 1e-3, "epochs": 10}.items():
    print(f"{key} = {value}")

# Early stopping with break
val_losses = [0.90, 0.75, 0.70, 0.71, 0.69, 0.72, 0.73, 0.74]
best, best_epoch, bad, patience = float("inf"), -1, 0, 3
for epoch, loss in enumerate(val_losses):
    if loss < best:
        best, best_epoch, bad = loss, epoch, 0
    else:
        bad += 1
        if bad >= patience:
            print(f"early stop at epoch {epoch}; best {best} at epoch {best_epoch}")
            break

# for-else: search loop
for n in [4, 6, 9, 15]:
    if n % 7 == 0:
        print("found multiple of 7:", n); break
else:
    print("no multiple of 7 found")

# while loop with a safety cap (a toy 'agent' loop)
state, steps = 37, 0
while state != 1 and steps < 200:
    state = state // 2 if state % 2 == 0 else 3 * state + 1
    steps += 1
print("Collatz steps from 37:", steps)

# Modifying a list while iterating is a bug
nums = [-1, -2, 3, -4, 5]
buggy = nums.copy()
for x in buggy:
    if x < 0:
        buggy.remove(x)
print("buggy removal:", buggy, " correct:", [x for x in nums if x >= 0])

# Loop vs vectorised
values = np.random.default_rng(0).random(1_000_000)
t = time.perf_counter(); total = 0.0
for x in values:
    total += x * x
t_loop = time.perf_counter() - t
t = time.perf_counter(); total_vec = float(values @ values); t_vec = time.perf_counter() - t
print(f"loop {t_loop * 1e3:.0f} ms, vectorised {t_vec * 1e3:.2f} ms, same result: {np.isclose(total, total_vec)}")
```

## [mistakes] Common mistakes

- **`range(len(x))` everywhere** instead of iterating directly or with `enumerate`.
- **Mutating a collection while iterating over it.**
- **Infinite `while` loops** without a guaranteed exit or step cap.
- **Re-using an exhausted iterator** (a generator or file) and getting nothing the second time.
- **Element-wise Python loops over large arrays** instead of vectorised operations.
- **Silent truncation by `zip`** when lists have different lengths; use `strict=True`.

## [summary] Key takeaways

- `for` iterates over any iterable; `while` repeats until a condition fails.
- Use `enumerate`, `zip`, `.items()`, `sorted`, `reversed` for clean iteration.
- `break`, `continue` and loop-`else` control flow; always guarantee `while` loops terminate.
- For numerical work, replace element-wise loops with vectorised NumPy.
