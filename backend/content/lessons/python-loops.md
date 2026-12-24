---
slug: python-loops
summary: "Loops repeat work. Learn for and while loops, range, break, continue, enumerate and zip with small everyday programs."
difficulty: beginner
minutes: 30
prerequisites: [python-conditionals]
visualizations: []
next: python-functions
tags: [python, for, while, enumerate, zip, range, break, continue, iteration, vectorization]
practice:
  - q: "Given names = ['Asha', 'Ben'] and marks = [81, 93], print each name with its marks, numbered from 1."
    solution: "for number, (name, mark) in enumerate(zip(names, marks), start=1):\n    print(number, name, mark)"
  - q: "Add up the numbers 1, 2, 3, ... and stop as soon as the total is more than 50. Which number were you on?"
    solution: "total = 0\nn = 0\nwhile total <= 50:\n    n += 1\n    total += n\nprint(n, total)  # 10 55"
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

A **loop** repeats the same steps, so you do not have to write them many times.

A **`for` loop** repeats once for each item:

```pysnippet
for fruit in ["apple", "banana", "mango"]:
    print(fruit)
```

A **`while` loop** repeats as long as a condition is true:

```pysnippet
count = 1
while count <= 3:
    print(count)
    count = count + 1
```

Use `for` when you have a list of things or know how many times to repeat. Use `while` when you want to continue until something changes.

Two extra words: `break` stops the loop, and `continue` skips to the next round.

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

## [example] Worked example: total and average marks

```python
marks = [72, 85, 90, 64]

total = 0
for mark in marks:
    total = total + mark
    print("added", mark, "-> total is", total)

average = total / len(marks)
print("Average:", average)
```

```output
added 72 -> total is 72
added 85 -> total is 157
added 90 -> total is 247
added 64 -> total is 311
Average: 77.75
```

The loop body runs once for each mark. `total` starts at 0 and grows on every pass.

## [python] Programs for loops

### for with range: a multiplication table

```python
number = 7

for i in range(1, 6):
    print(number, "x", i, "=", number * i)
```

```output
7 x 1 = 7
7 x 2 = 14
7 x 3 = 21
7 x 4 = 28
7 x 5 = 35
```

`range(1, 6)` gives 1, 2, 3, 4, 5. The last number is not included.

### while: repeat until something changes

```python
savings = 1000
months = 0

while savings < 2000:
    savings = savings + 300
    months = months + 1

print("Goal reached after", months, "months with", savings)
```

```output
Goal reached after 4 months with 2200
```

Something inside a `while` loop must change the condition, or the loop never ends.

### break and continue

`break` leaves the loop. `continue` skips to the next item.

```python
numbers = [4, 9, -1, 7, 0, 5]

for n in numbers:
    if n == 0:
        print("found 0, stopping")
        break
    if n < 0:
        print("skipping", n)
        continue
    print("using", n)
```

```output
using 4
using 9
skipping -1
using 7
found 0, stopping
```

4 and 9 are used. -1 is skipped by `continue`. At 0, `break` ends the loop, so the 5 is never reached.

### enumerate and zip

`enumerate` gives you a position with each item. `zip` walks through two lists together.

```python
names = ["Asha", "Ben", "Chen"]
marks = [81, 93, 77]

for position, name in enumerate(names, start=1):
    print(position, name)

for name, mark in zip(names, marks):
    print(name, "scored", mark)
```

```output
1 Asha
2 Ben
3 Chen
Asha scored 81
Ben scored 93
Chen scored 77
```

`start=1` begins the count at 1. In the second loop, the first name goes with the first mark, the second with the second, and so on.

### A loop inside a loop

```python
for row in range(1, 5):
    line = ""
    for star in range(row):
        line = line + "*"
    print(line)
```

```output
*
**
***
****
```

For each `row`, the inner loop adds that many stars: 1 star in row 1, 2 stars in row 2, and so on.

### Find the largest value

```python
temperatures = [28, 33, 31, 36, 30]

highest = temperatures[0]
for t in temperatures:
    if t > highest:
        highest = t

print("Highest:", highest)
```

```output
Highest: 36
```

We remember the first value as the highest so far. When the loop finds a bigger one, it takes its place.

### Don't remove items from the list you are looping over

```python
numbers = [-1, -2, 3, -4, 5]

for n in numbers:
    if n < 0:
        numbers.remove(n)
print("wrong:", numbers)       # -2 was skipped

numbers = [-1, -2, 3, -4, 5]
positive = []
for n in numbers:
    if n >= 0:
        positive.append(n)
print("right:", positive)
```

```output
wrong: [-2, 3, 5]
right: [3, 5]
```

Removing an item shifts the rest, so the loop misses some. Build a new list instead.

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
