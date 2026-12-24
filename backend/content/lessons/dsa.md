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

## [example] Worked example: deduplicating 1 million documents

Naive: for each document, compare with every other → $\binom{10^6}{2}\approx5\times10^{11}$ comparisons. Impossible.

1. **Exact duplicates**: hash each normalised document (`hashlib.sha1`) and keep a `set` of seen hashes → O(n), seconds.
2. **Near duplicates**: MinHash signatures + locality-sensitive hashing put similar documents in the same buckets; compare only within buckets → near-linear.
3. **Semantic duplicates**: embed documents, use an ANN index (HNSW) to find each document's nearest neighbours, and link pairs above a similarity threshold; connected components (BFS/union-find) form duplicate clusters.

Three data-structure choices turn an impossible job into minutes — this is exactly how LLM pre-training corpora are deduplicated.

## [python] Programs for common patterns

### Linear search and binary search

```python
def linear_search(items, target):
    steps = 0
    for position, item in enumerate(items):
        steps += 1
        if item == target:
            return position, steps
    return -1, steps

def binary_search(items, target):       # the items must be sorted
    low, high, steps = 0, len(items) - 1, 0
    while low <= high:
        steps += 1
        middle = (low + high) // 2
        if items[middle] == target:
            return middle, steps
        if items[middle] < target:
            low = middle + 1
        else:
            high = middle - 1
    return -1, steps

numbers = list(range(1000))
print("linear (position, steps):", linear_search(numbers, 900))
print("binary (position, steps):", binary_search(numbers, 900))
```

```output
linear (position, steps): (900, 901)
binary (position, steps): (900, 10)
```

Binary search throws away half of the list at every step.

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

### Shortest path in a network

Breadth-first search visits all places one step away, then two steps away, and so on.

```python
from collections import deque

roads = {
    "Home": ["Shop", "Park"],
    "Shop": ["School"],
    "Park": ["School", "Lake"],
    "School": ["Station"],
    "Lake": [],
    "Station": [],
}

def shortest_path(start, goal):
    queue = deque([[start]])
    visited = {start}
    while queue:
        path = queue.popleft()
        if path[-1] == goal:
            return path
        for place in roads[path[-1]]:
            if place not in visited:
                visited.add(place)
                queue.append(path + [place])
    return None

print(shortest_path("Home", "Station"))
```

```output
['Home', 'Shop', 'School', 'Station']
```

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
