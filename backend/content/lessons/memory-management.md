---
slug: memory-management
summary: Python manages memory with reference counting and a garbage collector, but large-data and GPU workloads still run out of memory. Learn how objects are stored, why NumPy is compact, how views and copies differ, and how to find and fix memory problems in ML code.
difficulty: advanced
minutes: 35
prerequisites: [python-collections, numpy]
visualizations: []
next: pandas
tags: [python, memory, garbage collection, reference counting, numpy, views, dtype, gpu memory]
practice:
  - q: "Estimate the memory of a float64 NumPy array of shape (1_000_000, 100). How would you halve it?"
    solution: "10⁸ elements × 8 bytes = 800 MB. Use float32 (400 MB), which is standard for ML; float16/bfloat16 halves it again where precision allows."
  - q: "A pandas DataFrame with a 'country' column of 10 million strings uses 700 MB. Suggest two ways to reduce memory."
    solution: "Convert to the category dtype (stores small integer codes plus one copy of each unique string), and/or use pyarrow-backed strings (dtype='string[pyarrow]'); also load only needed columns and downcast numeric columns."
  - q: "Why does GPU memory stay 'in use' after you delete a tensor in PyTorch, and how do you actually free memory between experiments?"
    solution: "PyTorch's caching allocator keeps freed blocks reserved for reuse, so nvidia-smi still shows them. Delete all references (including in lists, optimizer state, closures and the last output in a notebook), call gc.collect(), then torch.cuda.empty_cache() to release cached blocks to the driver."
interview:
  - q: "How does Python manage memory?"
    a: "CPython uses reference counting: each object tracks how many references point to it and is freed immediately when the count reaches zero. A cyclic garbage collector periodically finds groups of objects that reference each other but are unreachable. Small objects come from pymalloc arenas, which may not be returned to the OS promptly. Developers mostly manage memory by controlling references (scope, del, avoiding caches that grow) and by choosing compact data representations."
  - q: "How would you debug an out-of-memory error when training a model on GPU?"
    a: "Check the batch size and sequence length first (activation memory scales with them), then the model + optimizer state (Adam needs ~3× parameter memory plus gradients), then accidental retention (accumulating loss tensors with graphs instead of loss.item(), keeping outputs in lists). Fixes: smaller batches with gradient accumulation, mixed precision (bf16/fp16), gradient checkpointing, 8-bit optimizers, freezing layers / LoRA, and torch.no_grad() for evaluation. Use torch.cuda.memory_summary() or max_memory_allocated() to measure."
quiz:
  - kind: numeric
    prompt: "Bytes needed for 1,000,000 float32 values (in MB, 1 MB = 10⁶ bytes)?"
    answer: 4
    tolerance: 0
    explanation: "4 bytes each."
  - kind: mcq
    prompt: "In CPython, an object is freed immediately when:"
    options: ["The function returns", "Its reference count drops to zero", "gc.collect() runs", "The program exits"]
    answer: 1
    explanation: "Cycles need the garbage collector."
  - kind: mcq
    prompt: "arr[::2] on a NumPy array returns:"
    options: ["A copy", "A view sharing the same memory", "A list", "A generator"]
    answer: 1
    explanation: "Basic slicing makes views; fancy indexing makes copies."
  - kind: mcq
    prompt: "In a PyTorch training loop, `total_loss += loss` (instead of loss.item()) can cause:"
    options: ["Faster training", "Memory growth, because each loss keeps its computation graph alive", "A syntax error", "Lower accuracy only"]
    answer: 1
    explanation: "Use loss.item() or loss.detach() for logging."
---

## [overview] What is memory management?

**Memory management** is how a program obtains memory for objects and gives it back. In Python it is mostly automatic:

- **Reference counting**: every object counts the references pointing at it. When the count hits zero, the object is freed immediately.
- **Cyclic garbage collector** (`gc` module): finds groups of objects that only reference each other and frees them.

Automatic doesn't mean free. Python objects are **large** (a single `int` is ~28 bytes; a `float` 24 bytes; each list slot an 8-byte pointer), and ML workloads deal with millions of values, huge models and limited GPU memory.

## [why] Why this matters for AI engineers

- **Out-of-memory (OOM) errors** are among the most common failures: loading big datasets into pandas, building giant Python lists, GPU OOM during training or inference.
- Choosing **compact representations** (NumPy arrays, float32/bfloat16, categoricals, Parquet, memory-mapping) often decides whether a job fits on a machine at all.
- **Accidental retention** (caches, lists of tensors with graphs, notebook variables) causes slow memory leaks in long-running services.
- **LLM serving** is dominated by memory: weights, KV cache and batch size trade off directly.

## [intuition] The intuition

Each Python object is a parcel with a label listing how many people are holding a ticket for it. When the last ticket is torn up, the parcel is thrown away. A Python list of numbers is a shelf of tickets pointing to separately wrapped parcels; a NumPy array is one big box of tightly packed numbers. Same data, a fraction of the space — and much faster to process.

## [technical] How it works

### Python object overhead

| Object | Approx. size |
|---|---|
| `int` (small) | 28 bytes |
| `float` | 24 bytes |
| empty `list` | 56 bytes + 8 per element (pointers) |
| empty `dict` | ~64 bytes, grows with entries |
| `str` "hello" | ~54 bytes |

A list of 1 million floats ≈ 8 MB of pointers + 24 MB of float objects ≈ 32 MB. A float64 NumPy array: 8 MB. float32: 4 MB.

`sys.getsizeof(obj)` reports an object's own size (not what it references).

### NumPy dtypes, views and copies

- Choose dtypes deliberately: `float32` is standard for ML; `int8`/`uint8` for images and quantised data; `bool` is 1 byte per element.
- **Views** share memory: basic slicing (`a[1:5]`, `a[::2]`), `reshape` (usually), `transpose`. Modifying a view modifies the original.
- **Copies** allocate new memory: fancy indexing (`a[[1, 3]]`), boolean masks, `astype`, most arithmetic.
- In-place operations (`a *= 2`, `np.add(a, b, out=a)`) avoid temporary arrays.
- `np.memmap` maps a file into memory so you can work with arrays larger than RAM.

### pandas memory

- `df.memory_usage(deep=True)` shows true usage (strings are expensive).
- Use `category` for low-cardinality strings, downcast numerics (`float32`, `int32`), `string[pyarrow]` for text, read only needed columns (`usecols`) and process in chunks or with Parquet + column pruning.

### Garbage collection and leaks

- `del x` removes a reference; memory is freed only when **no** references remain.
- Common retention sources: global caches, unbounded `lru_cache`, lists that keep growing, closures, exception tracebacks, and notebook output history (`_`, `Out[n]`).
- `tracemalloc` shows where memory was allocated; `gc.collect()` forces a cycle collection.

### GPU memory (PyTorch)

Total ≈ **weights** + **gradients** + **optimizer state** + **activations** (scale with batch × sequence length) + workspace.

| Technique | Saves |
|---|---|
| Mixed precision (bf16/fp16) | ~½ activations and weights |
| Gradient accumulation | activations (smaller micro-batches) |
| Gradient checkpointing | activations (recompute in backward) |
| LoRA / freezing layers | gradients + optimizer state |
| 8-bit / paged optimizers | optimizer state |
| `torch.no_grad()` / `inference_mode()` in eval | no graph stored |
| Quantisation (8/4-bit) for inference | weights |

Rough rule for full fine-tuning with Adam in mixed precision: ~16–20 bytes per parameter before activations — a 7B model needs well over 100 GB, which is why LoRA/QLoRA exist.

## [example] Worked example: will it fit?

A dataset of 50 million rows × 20 numeric features.

- As a list of Python lists of floats: 10⁹ floats × ~32 bytes ≈ **32 GB** — impossible on a laptop.
- As a float64 NumPy array: 10⁹ × 8 bytes = **8 GB**.
- As float32: **4 GB** — fits.
- Stored as Parquet and loaded 5 columns at a time: **1 GB** per pass.

The same numbers, an 8–32× difference in memory, purely from representation.

## [python] In code

```python
import gc, sys, tracemalloc
import numpy as np

# Python objects vs NumPy arrays
n = 1_000_000
py_list = [float(i) for i in range(n)]
list_bytes = sys.getsizeof(py_list) + sum(sys.getsizeof(x) for x in py_list[:1000]) * (n / 1000)
arr64 = np.arange(n, dtype=np.float64)
arr32 = arr64.astype(np.float32)
print(f"list of floats ~{list_bytes / 1e6:.0f} MB | float64 array {arr64.nbytes / 1e6:.0f} MB | float32 {arr32.nbytes / 1e6:.0f} MB")
print("sizes of single objects:", {name: sys.getsizeof(v) for name, v in [("int", 1), ("float", 1.0), ("str", "hello"), ("list", []), ("dict", {})]})

# Reference counting
a = [1, 2, 3]
print("refcount (includes getrefcount's own arg):", sys.getrefcount(a))
b = a
print("after b = a:", sys.getrefcount(a)); del b
print("after del b:", sys.getrefcount(a))

# Views vs copies
x = np.arange(10)
view, copy = x[::2], x[[0, 2, 4]]
view[0] = 100
print("x after modifying view:", x[:3], "| shares memory:", np.shares_memory(x, view), np.shares_memory(x, copy))

# In-place operations avoid temporaries
big = np.ones(5_000_000, dtype=np.float32)
tracemalloc.start()
_ = big * 2 + 1                       # creates temporaries
peak_tmp = tracemalloc.get_traced_memory()[1]; tracemalloc.reset_peak()
big *= 2; big += 1                    # in place
peak_inplace = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
print(f"peak extra memory: with temporaries {peak_tmp / 1e6:.0f} MB, in-place {peak_inplace / 1e6:.0f} MB")

# A cycle that only the garbage collector can free
class Node:
    def __init__(self): self.other = None
n1, n2 = Node(), Node(); n1.other, n2.other = n2, n1
del n1, n2
print("objects collected by gc:", gc.collect())

# Leaky pattern: an ever-growing cache
cache = {}
def embed(text):
    if text not in cache:
        cache[text] = np.random.default_rng(len(text)).random(384).astype(np.float32)
    return cache[text]
for i in range(20_000):
    embed(f"unique text {i}")
print(f"cache holds {len(cache):,} vectors ≈ {len(cache) * 384 * 4 / 1e6:.0f} MB — bound it (e.g. lru_cache(maxsize=...))")

# Estimating GPU memory for training (very rough)
def training_gb(params_billion, bytes_per_param=16):
    return params_billion * 1e9 * bytes_per_param / 1e9
for p in (0.125, 1, 7):
    print(f"{p}B params: ~{training_gb(p):.0f} GB for weights+grads+Adam state (before activations)")
```

## [mistakes] Common mistakes

- **Large Python lists/dicts of numbers** instead of NumPy arrays.
- **float64 everywhere** when float32 suffices.
- **Assuming slices are copies** (or that fancy indexing is a view).
- **Keeping references** to big objects in caches, globals or notebook outputs.
- **Accumulating tensors with graphs** (`total += loss`) instead of `loss.item()`.
- **Evaluating without `torch.no_grad()`**, storing activations for nothing.
- **Loading whole datasets** when streaming or chunking would do.

## [summary] Key takeaways

- CPython frees objects when their reference count hits zero; `gc` cleans up cycles.
- Python objects carry big overhead; NumPy arrays with the right dtype are 4–8× smaller.
- Know views vs copies; use in-place operations and memory-mapping for large arrays.
- GPU memory = weights + gradients + optimizer state + activations; mixed precision, accumulation, checkpointing and LoRA reduce it.
