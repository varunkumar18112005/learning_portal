---
slug: decorators
summary: A decorator wraps a function to add behaviour — timing, caching, retries, logging, validation, registration — without changing its code. FastAPI routes, @torch.no_grad, @lru_cache, @dataclass and agent @tool definitions are all decorators.
difficulty: intermediate
minutes: 35
prerequisites: [python-functions]
visualizations: []
next: generators
tags: [python, decorators, closures, functools, wraps, lru_cache, retry, timing]
practice:
  - q: "Write a decorator @timed that prints how long the wrapped function took and returns its result unchanged."
    solution: "import functools, time\ndef timed(fn):\n    @functools.wraps(fn)\n    def wrapper(*args, **kwargs):\n        t0 = time.perf_counter()\n        try:\n            return fn(*args, **kwargs)\n        finally:\n            print(f'{fn.__name__} took {time.perf_counter() - t0:.4f}s')\n    return wrapper"
  - q: "Write a decorator factory @retry(times=3, exceptions=(ConnectionError,)) that retries the function on those exceptions."
    solution: "def retry(times=3, exceptions=(Exception,)):\n    def decorator(fn):\n        @functools.wraps(fn)\n        def wrapper(*args, **kwargs):\n            for attempt in range(times):\n                try:\n                    return fn(*args, **kwargs)\n                except exceptions:\n                    if attempt == times - 1:\n                        raise\n        return wrapper\n    return decorator"
  - q: "Why should you use functools.wraps in decorators?"
    solution: "Without it, the wrapper replaces the original's __name__, __doc__, signature info and __wrapped__, so logs, help(), debuggers, documentation tools and frameworks that inspect signatures (FastAPI, pytest, agent tool schemas) see 'wrapper' instead of the real function."
interview:
  - q: "Explain how a decorator works under the hood."
    a: "@decorator above def f is syntactic sugar for f = decorator(f). A decorator is a callable that takes a function and returns a (usually new) function — typically an inner wrapper closure that calls the original with *args/**kwargs and adds behaviour before/after. Decorators with arguments (@retry(3)) are factories: retry(3) returns the actual decorator. Class decorators take and return classes (e.g. @dataclass)."
  - q: "What are the risks of @functools.lru_cache?"
    a: "Arguments must be hashable; the cache holds references to arguments and results (memory growth, and for methods it keeps self alive); results are shared, so mutating a returned list corrupts the cache; it's per-process, not shared across workers; and it caches regardless of staleness, so it's wrong for functions depending on external state (time, files, APIs) unless that's intended. Set maxsize and call cache_clear() when needed."
quiz:
  - kind: mcq
    prompt: "@my_decorator above def f(): ... is equivalent to:"
    options: ["f = my_decorator", "f = my_decorator(f)", "my_decorator = f(my_decorator)", "f(my_decorator)"]
    answer: 1
    explanation: "The decorator receives the function and returns its replacement."
  - kind: mcq
    prompt: "A decorator that takes its own arguments, like @retry(times=3), is implemented as:"
    options: ["A class only", "A function returning a decorator (a factory)", "A generator", "It's impossible"]
    answer: 1
    explanation: "Three nested levels: factory → decorator → wrapper."
  - kind: mcq
    prompt: "@functools.lru_cache is useful for:"
    options: ["Pure functions called repeatedly with the same arguments", "Functions returning random numbers", "Functions that write files", "Async functions only"]
    answer: 0
    explanation: "Memoisation."
  - kind: mcq
    prompt: "When multiple decorators are stacked, the one closest to def is applied:"
    options: ["Last", "First", "Randomly", "Only if it's a class"]
    answer: 1
    explanation: "@a @b def f → f = a(b(f))."
---

## [overview] What are decorators?

A **decorator** is a function that takes another function and returns a modified version of it. The `@` syntax applies it:

```pysnippet
@timed
def train():
    ...
# is exactly the same as
def train():
    ...
train = timed(train)
```

Decorators add **cross-cutting behaviour** — logging, timing, caching, retries, access control, input validation, registration — without cluttering the function's own code.

## [why] Why this matters for AI engineers

You use decorators constantly:

| Decorator | Purpose |
|---|---|
| `@app.get("/predict")` (FastAPI) | register an HTTP route |
| `@torch.no_grad()` / `@torch.inference_mode()` | disable gradient tracking for inference |
| `@functools.lru_cache` / `@cache` | memoise expensive pure functions |
| `@dataclass` | generate `__init__`/`__repr__` for a class |
| `@property`, `@staticmethod`, `@classmethod` | method behaviour |
| `@pytest.fixture`, `@pytest.mark.parametrize` | testing |
| `@tool` (LangChain etc.) | turn a function into an LLM tool with a schema |
| `@retry` (tenacity) | retry flaky API calls |

Writing your own lets you add retries, rate limits, tracing or caching to LLM calls in one line.

## [intuition] The intuition

A decorator is gift wrapping. The present (your function) is unchanged inside, but the wrapping adds something: a timer that starts when you open it, a note logging who opened it, a rule that you can only open it once. You can wrap and unwrap without altering the present itself.

## [technical] How it works

### The basic pattern

```pysnippet
import functools

def log_calls(fn):
    @functools.wraps(fn)                  # keep fn's name, docstring, signature
    def wrapper(*args, **kwargs):
        print(f"calling {fn.__name__}")
        result = fn(*args, **kwargs)
        print(f"{fn.__name__} returned {result!r}")
        return result
    return wrapper
```

The wrapper is a **closure**: it remembers `fn` from the enclosing scope.

### Decorators with arguments (factories)

```pysnippet
def retry(times=3, exceptions=(Exception,)):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorator

@retry(times=5, exceptions=(ConnectionError,))
def call_llm(prompt): ...
```

### Stacking

```pysnippet
@timed
@retry(times=3)
def fetch(): ...
# fetch = timed(retry(times=3)(fetch)) — the innermost is applied first
```

Order matters: here the timing includes all retries.

### Registration decorators

Decorators can return the function unchanged but record it somewhere — how FastAPI routes, plugin systems and tool registries work:

```pysnippet
TOOLS = {}
def tool(fn):
    TOOLS[fn.__name__] = fn
    return fn
```

### Caching

`@functools.lru_cache(maxsize=1024)` stores results keyed by arguments (which must be hashable). `@functools.cache` is unbounded. Use for pure, deterministic functions (e.g. loading a tokenizer once, computing an embedding for repeated strings).

### Class-based decorators and class decorators

- A class with `__call__` can act as a decorator holding state (e.g. call counts).
- **Class decorators** receive a class: `@dataclass`, `@total_ordering`.

### Decorating methods and async functions

Wrappers with `*args, **kwargs` work for methods (self is just the first arg). For `async def` functions, the wrapper must itself be `async def` and `await fn(...)`.

## [example] Worked example: rate-limited, cached embedding calls

```pysnippet
@functools.lru_cache(maxsize=10_000)
@rate_limited(calls_per_second=5)
def embed(text: str) -> tuple[float, ...]:
    return tuple(api.embed(text))
```

- Repeated texts hit the cache instantly and cost nothing.
- New texts pass through the rate limiter, which sleeps if calls arrive too fast.
- The result is converted to a tuple so callers can't mutate cached values.
- `embed.cache_info()` reports hits and misses for monitoring.

## [python] In code

```python
import functools, time, random

def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"  {fn.__name__} took {(time.perf_counter() - t0) * 1e3:.2f} ms")
    return wrapper

def retry(times=3, exceptions=(Exception,), delay=0.0):
    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(1, times + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:
                    print(f"  attempt {attempt} failed: {e}")
                    if attempt == times:
                        raise
                    time.sleep(delay)
        return wrapper
    return decorator

random.seed(3)

@timed
@retry(times=4, exceptions=(ConnectionError,))
def flaky_llm_call(prompt):
    """Pretend to call an LLM API that sometimes fails."""
    if random.random() < 0.5:
        raise ConnectionError("503 service unavailable")
    return prompt.upper()

print(flaky_llm_call("hello"))
print("metadata preserved:", flaky_llm_call.__name__, "-", flaky_llm_call.__doc__)

# Caching an expensive pure function
@functools.lru_cache(maxsize=None)
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

t0 = time.perf_counter(); print("fib(80) =", fib(80), f"in {(time.perf_counter() - t0) * 1e3:.2f} ms"); print(fib.cache_info())

# A registration decorator: a tiny tool registry for an agent
TOOLS = {}
def tool(fn):
    TOOLS[fn.__name__] = {"fn": fn, "doc": (fn.__doc__ or "").strip()}
    return fn

@tool
def word_count(text: str) -> int:
    """Count words in a text."""
    return len(text.split())

@tool
def shout(text: str) -> str:
    """Upper-case a text."""
    return text.upper()

for name, spec in TOOLS.items():
    print(f"tool {name}: {spec['doc']}")
print(TOOLS["word_count"]["fn"]("decorators are just functions"))

# A stateful decorator implemented as a class
class CountCalls:
    def __init__(self, fn):
        functools.update_wrapper(self, fn)
        self.fn, self.calls = fn, 0
    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self.fn(*args, **kwargs)

@CountCalls
def predict(x):
    return x * 2
for i in range(3):
    predict(i)
print("predict called", predict.calls, "times")
```

## [mistakes] Common mistakes

- **Forgetting `functools.wraps`**, losing the function's name, docstring and signature.
- **Forgetting to `return` the result** inside the wrapper (the decorated function then returns `None`).
- **Calling the function at decoration time** (`return fn()` instead of returning `wrapper`).
- **Wrong stacking order** (e.g. caching outside a retry vs inside).
- **Caching impure functions** or returning mutable cached objects.
- **Using a sync wrapper on an `async` function.**

## [summary] Key takeaways

- `@decorator` means `f = decorator(f)`; a decorator returns a wrapper that adds behaviour.
- Use `*args, **kwargs` and `functools.wraps` in wrappers.
- Decorators with arguments are factories; stacked decorators apply bottom-up.
- Common uses: timing, retries, caching (`lru_cache`), registration (routes, tools), `no_grad`, `dataclass`.
