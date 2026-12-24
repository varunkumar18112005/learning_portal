---
slug: dsa
summary: Data structures and algorithms decide whether code finishes in milliseconds or hours. Learn Big-O analysis, arrays, hash maps, stacks, queues, heaps, trees and graphs, sorting, binary search, two pointers, BFS/DFS and dynamic programming — with the ML systems where each appears.
difficulty: intermediate
minutes: 55
prerequisites: [python-collections, python-functions]
visualizations: []
next: data-collection
tags: [dsa, algorithms, big o, hash map, heap, binary search, graphs, bfs, dfs, dynamic programming]
practice:
  - q: "Return the k most similar documents out of n similarity scores. Compare sorting with a heap in time complexity."
    solution: "Sorting all scores: O(n log n). heapq.nlargest(k, ...) keeps a min-heap of size k: O(n log k), much faster when k ≪ n (e.g. k = 10, n = 10⁷). NumPy's argpartition gives O(n) average selection followed by sorting just the top k."
  - q: "Given a list of numbers and a target, find two indices whose values sum to the target in O(n)."
    solution: "def two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return seen[target - x], i\n        seen[x] = i\n    return None\nA hash map gives O(1) lookups, so one pass suffices instead of O(n²) nested loops."
  - q: "Compute the edit (Levenshtein) distance between 'kitten' and 'sitting'. Which technique solves it efficiently?"
    solution: "Dynamic programming over a (len(a)+1) × (len(b)+1) table where d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1] + (a[i-1] != b[j-1])). The answer is 3 (k→s, e→i, insert g). Time O(mn)."
interview:
  - q: "What is Big-O notation and why does it matter?"
    a: "Big-O describes how an algorithm's running time or memory grows with input size n, ignoring constants: O(1) constant, O(log n) logarithmic (binary search), O(n) linear, O(n log n) (good sorting), O(n²) quadratic (nested loops over the same data). It predicts scalability: an O(n²) deduplication that takes 1 s on 10k rows takes ~3 hours on 1M rows, while an O(n) hash-based version takes ~100 s → 0.1 s scale. It guides choosing data structures (set vs list) and algorithms."
  - q: "How does approximate nearest-neighbour search relate to classic data structures?"
    a: "Exact k-NN over n vectors of dimension d is O(nd) per query. Vector databases use index structures that trade a little accuracy for big speed-ups: graph-based indexes (HNSW — navigable small-world graphs searched greedily, roughly logarithmic), inverted-file indexes (IVF — k-means clusters as buckets, search only the nearest few), tree structures for low dimensions (KD-trees), and product quantisation to compress vectors. They're applications of graphs, clustering, hashing and heaps."
quiz:
  - kind: mcq
    prompt: "Average time complexity of checking membership in a Python set?"
    options: ["O(n)", "O(log n)", "O(1)", "O(n log n)"]
    answer: 2
    explanation: "Hash table lookup."
  - kind: mcq
    prompt: "Binary search requires the data to be:"
    options: ["Unique", "Sorted", "Numeric", "Small"]
    answer: 1
    explanation: "Each step halves the sorted search range: O(log n)."
  - kind: numeric
    prompt: "About how many steps does binary search need for 1,000,000 sorted items? (worst case, rounded up)"
    answer: 20
    tolerance: 0
    explanation: "log₂(10⁶) ≈ 19.9."
  - kind: mcq
    prompt: "Which structure efficiently returns the smallest item repeatedly (e.g. a priority queue)?"
    options: ["List", "Heap", "Set", "String"]
    answer: 1
    explanation: "heapq: push/pop O(log n)."
  - kind: mcq
    prompt: "BFS on an unweighted graph finds:"
    options: ["The longest path", "Shortest paths (fewest edges) from the start node", "Cycles only", "A topological order only"]
    answer: 1
    explanation: "It explores level by level using a queue."
---

## [overview] What are data structures and algorithms?

A **data structure** organises data so certain operations are fast; an **algorithm** is a step-by-step procedure that solves a problem. **Complexity analysis** (Big-O) describes how time and memory grow with input size $n$.

| Big-O | Name | Example | n = 10⁶ (≈ ops) |
|---|---|---|---|
| O(1) | constant | dict lookup | 1 |
| O(log n) | logarithmic | binary search | 20 |
| O(n) | linear | one pass over data | 10⁶ |
| O(n log n) | linearithmic | sorting | 2×10⁷ |
| O(n²) | quadratic | all pairs | 10¹² (hours) |
| O(2ⁿ) | exponential | all subsets | impossible |

## [why] Why this matters for AI engineers

- **Data pipelines** process millions of rows: an accidental O(n²) step (nested loops, list membership) turns minutes into days.
- **ML and LLM systems are built from these ideas**: tokenisers (BPE merges with heaps/hash maps, tries), beam search (heaps), vector search (graphs, clustering, heaps), decision trees (sorting, greedy splits), RAG chunking (two pointers / sliding windows), agent planning (graph search), dependency DAGs in pipelines (topological sort), edit distance for evaluation (dynamic programming).
- **Technical interviews** for AI engineering roles include DSA questions.

## [intuition] The intuition

Finding a name in a phone book: reading every entry is O(n); opening the middle and halving each time is O(log n); having a friend who memorised everyone's number is O(1) (a hash map). The right structure changes the problem from "too slow to run" to "instant".

## [technical] How it works

### Core data structures (Python)

| Structure | Python | Fast operations |
|---|---|---|
| Dynamic array | `list` | index O(1), append O(1)*, pop end O(1) |
| Hash map / set | `dict`, `set` | insert/lookup/delete O(1) average |
| Stack (LIFO) | `list` append/pop | push/pop O(1) |
| Queue (FIFO) | `collections.deque` | append/popleft O(1) |
| Heap / priority queue | `heapq` | push/pop O(log n), peek min O(1) |
| Sorted array | `list` + `bisect` | search O(log n), insert O(n) |
| Tree | classes / dicts | hierarchical data; balanced BSTs O(log n) |
| Graph | adjacency dict `{node: [neighbours]}` | traversal O(V + E) |
| Trie | nested dicts | prefix lookup O(length) |

### Essential algorithms and patterns

- **Sorting**: Timsort in Python, O(n log n), stable. `sorted(xs, key=...)`.
- **Binary search**: on sorted data or on monotonic answers ("smallest batch size that fits"). `bisect`.
- **Hashing**: counting (`Counter`), deduplication, grouping, two-sum style lookups.
- **Two pointers / sliding window**: merging sorted lists, chunking text with overlap, longest substring with constraints — O(n).
- **Heaps**: top-k (`heapq.nlargest`), merging k sorted streams, Dijkstra, beam search.
- **Recursion and divide & conquer**: merge sort, tree traversal.
- **Graph traversal**: BFS (queue; shortest paths in unweighted graphs, level order), DFS (stack/recursion; connectivity, cycle detection), topological sort (DAG scheduling — e.g. pipeline steps), Dijkstra (weighted shortest paths).
- **Dynamic programming**: solve overlapping subproblems once and store results — edit distance, longest common subsequence, sequence alignment, Viterbi decoding (HMMs, CRFs).
- **Greedy algorithms**: locally optimal choices — decision-tree splits, BPE merges, Huffman coding.

### Analysing your code

Count how work grows: one loop over n → O(n); a loop with an `in list` check inside → O(n²); sorting inside a loop → O(n² log n). Memory matters too: materialising all pairs of 10⁵ items is 10¹⁰ entries.

### NumPy changes the constants, not the complexity

Vectorised NumPy makes O(n) work 10–100× faster, but O(n²) pairwise distance matrices for 10⁶ points still don't fit in memory — that's when you need smarter structures (ANN indexes, blocking, sampling).

## [simple] A simple program to start with

An algorithm is a list of steps. A good one needs fewer steps for the same answer.

```python
numbers = [3, 8, 15, 22, 40]          # sorted, smallest first
target = 22

steps = 0
for number in numbers:                # look at them one by one
    steps = steps + 1
    if number == target:
        break
print("One by one:", steps, "steps")

steps = 0
low, high = 0, len(numbers) - 1
while numbers[(low + high) // 2] != target:      # always look in the middle
    steps = steps + 1
    if numbers[(low + high) // 2] < target:
        low = (low + high) // 2 + 1
    else:
        high = (low + high) // 2 - 1
print("From the middle:", steps + 1, "steps")
```

```output
One by one: 4 steps
From the middle: 2 steps
```

**What it does:** Looking in the middle throws away half of the numbers each time, like finding a word in a dictionary. For 1000 numbers, this needs about 10 steps instead of up to 1000.

## [example] Worked example: deduplicating 1 million documents

Naive: for each document, compare with every other → $\binom{10^6}{2}\approx5\times10^{11}$ comparisons. Impossible.

1. **Exact duplicates**: hash each normalised document (`hashlib.sha1`) and keep a `set` of seen hashes → O(n), seconds.
2. **Near duplicates**: MinHash signatures + locality-sensitive hashing put similar documents in the same buckets; compare only within buckets → near-linear.
3. **Semantic duplicates**: embed documents, use an ANN index (HNSW) to find each document's nearest neighbours, and link pairs above a similarity threshold; connected components (BFS/union-find) form duplicate clusters.

Three data-structure choices turn an impossible job into minutes — this is exactly how LLM pre-training corpora are deduplicated.

## [python] Programs for common patterns

### Linear search and binary search

**Linear search** looks at the items one by one.

```python
def linear_search(items, target):
    steps = 0
    for item in items:
        steps = steps + 1
        if item == target:
            return steps

numbers = list(range(1000))          # 0, 1, 2 ... 999
print("steps:", linear_search(numbers, 900))
```

```output
steps: 901
```

**Binary search** looks in the middle and throws away the half that cannot contain the answer. The items must be sorted.

```python
def binary_search(items, target):
    low = 0
    high = len(items) - 1
    steps = 0
    while low <= high:
        steps = steps + 1
        middle = (low + high) // 2
        if items[middle] == target:
            return steps
        if items[middle] < target:
            low = middle + 1         # keep the right half
        else:
            high = middle - 1        # keep the left half

numbers = list(range(1000))
print("steps:", binary_search(numbers, 900))
```

```output
steps: 10
```

The first way needs 901 steps to find 900. The second needs only 10.

### Use a dictionary to avoid a second loop

Find two numbers that add up to a target:

```python
def two_sum(numbers, target):
    seen = {}                               # number -> position
    for position, number in enumerate(numbers):
        needed = target - number
        if needed in seen:
            return seen[needed], position
        seen[number] = position
    return None

print(two_sum([4, 9, 7, 2, 11], 13))
```

```output
(0, 1)
```

For each number, we ask: "have I already seen the number that is missing?" At 9 we need 4, and we saw 4 at position 0.

### Stack: last in, first out

```python
def brackets_match(text):
    pairs = {")": "(", "]": "[", "}": "{"}
    stack = []
    for letter in text:
        if letter in "([{":
            stack.append(letter)
        elif letter in pairs:
            if not stack or stack.pop() != pairs[letter]:
                return False
    return not stack

print(brackets_match("(a + [b * c])"))
print(brackets_match("(a + b]"))
```

```output
True
False
```

Each opening bracket goes on the pile. A closing bracket must match the one on top. In the second text, `]` meets `(`, so it is wrong.

### Queue: first in, first out

```python
from collections import deque

line = deque(["Asha", "Ben"])
line.append("Chen")                 # joins at the back
print(line.popleft(), "is served")  # leaves from the front
print(list(line))
```

```output
Asha is served
['Ben', 'Chen']
```

It works like a line in a shop: the person who came first is served first.

### Recursion: a function that calls itself

```python
def factorial(n):
    if n <= 1:                      # stop here
        return 1
    return n * factorial(n - 1)

print(factorial(5))
```

```output
120
```

`factorial(5)` is 5 × `factorial(4)`, which is 4 × `factorial(3)`, and so on, until it reaches 1.

### Sort by hand: bubble sort

```python
def bubble_sort(items):
    items = items.copy()
    for end in range(len(items) - 1, 0, -1):
        for i in range(end):
            if items[i] > items[i + 1]:
                items[i], items[i + 1] = items[i + 1], items[i]
    return items

print(bubble_sort([5, 2, 9, 1]))
print(sorted([5, 2, 9, 1]))         # in real code, use this
```

```output
[1, 2, 5, 9]
[1, 2, 5, 9]
```

Compare two neighbours and swap them if they are in the wrong order. After each round, the largest number is at the end.

### Shortest path in a network

We visit all places one step away, then two steps away, and so on. This is called **breadth-first search**.

```python
roads = {
    "Home": ["Shop", "Park"],
    "Shop": ["School"],
    "Park": ["Lake"],
    "School": ["Station"],
    "Lake": [],
    "Station": [],
}

paths = [["Home"]]                       # start with one short path
while paths:
    path = paths.pop(0)                  # take the shortest path
    place = path[-1]
    if place == "Station":
        print("Found:", path)
        break
    for next_place in roads[place]:
        paths.append(path + [next_place])
```

```output
Found: ['Home', 'Shop', 'School', 'Station']
```

We always take the shortest path from the front and make it one place longer. So the first path that reaches the station is the shortest one. If the roads can go in circles, you must also remember the places you have already visited.

### Heap: always get the smallest item

```python
import heapq

waiting = []
heapq.heappush(waiting, (2, "fever"))
heapq.heappush(waiting, (1, "heart attack"))
heapq.heappush(waiting, (3, "cold"))

while waiting:
    priority, patient = heapq.heappop(waiting)
    print(priority, patient)
```

```output
1 heart attack
2 fever
3 cold
```

Patients were added in a mixed order, but `heappop` always gives the lowest number first.

## [mistakes] Common mistakes

- **Membership tests on lists inside loops** (hidden O(n²)).
- **Sorting everything to get the top k.**
- **Repeated string concatenation or `list.insert(0, x)`** in loops.
- **Recursion without memoisation** on overlapping subproblems (exponential time) — or too deep recursion hitting Python's limit.
- **Ignoring memory complexity**: building all pairs or full distance matrices.
- **Premature micro-optimisation** before measuring; profile first (`cProfile`, `time.perf_counter`).

## [summary] Key takeaways

- Big-O tells you how code scales; aim for O(n) or O(n log n) on large data.
- Know the core structures: lists, hash maps/sets, deques, heaps, trees, graphs, tries.
- Know the core patterns: hashing, sorting + binary search, two pointers/sliding windows, heaps for top-k, BFS/DFS/topological sort, dynamic programming.
- These ideas power tokenisers, beam search, vector search, pipelines and deduplication in AI systems.
