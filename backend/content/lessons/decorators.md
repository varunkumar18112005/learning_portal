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

## [simple] A simple program to start with

A decorator puts something around a function, like wrapping paper around a gift.

```python
def add_lines(function):
    def new_function():
        print("-----")
        function()
        print("-----")
    return new_function

@add_lines
def say_hello():
    print("Hello")

say_hello()
```

```output
-----
Hello
-----
```

**What it does:** 1. `add_lines` takes a function and makes a new one that prints a line before and after it.
2. `@add_lines` puts it around `say_hello`.
3. We call `say_hello()` as usual, but now the lines are there too.

## [example] Worked example: a decorator that times a function

```python
import functools
import time

def timed(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        seconds = time.perf_counter() - start
        print(f"{function.__name__} took {seconds:.4f} seconds")
        return result
    return wrapper

@timed
def add_up_to(n):
    return sum(range(n + 1))

print(add_up_to(1_000_000))
```

- `timed` receives the original function and gives back `wrapper`.
- `@timed` means the same as `add_up_to = timed(add_up_to)`.
- The time shown will be a little different on every run.

## [python] Programs for decorators

### A function can be passed around like a value

```python
def shout(text):
    return text.upper()

speak = shout               # no brackets: the function itself
print(speak("hello"))

def apply(function, text):
    return function(text)

print(apply(shout, "tea"))
```

```output
HELLO
TEA
```

This is what makes decorators possible.

### Your first decorator

```python
def with_border(function):
    def wrapper():
        print("==========")
        function()
        print("==========")
    return wrapper

@with_border
def greet():
    print("Hello!")

greet()
```

```output
==========
Hello!
==========
```

### Decorate a function that has arguments

`*args, **kwargs` pass on whatever arguments the function was given.

```python
import functools

def log_call(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        print("calling", function.__name__, "with", args)
        return function(*args, **kwargs)
    return wrapper

@log_call
def add(a, b):
    return a + b

print(add(2, 3))
print(add.__name__)
```

```output
calling add with (2, 3)
5
add
```

`functools.wraps` keeps the original name. Without it, the last line would print `wrapper`.

### A decorator with its own setting

```python
import functools

def repeat(times):
    def decorator(function):
        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            for _ in range(times):
                function(*args, **kwargs)
        return wrapper
    return decorator

@repeat(3)
def cheer(name):
    print("Go", name)

cheer("Asha")
```

```output
Go Asha
Go Asha
Go Asha
```

`@repeat(3)` gives the number 3 to the decorator, and the loop inside runs the function 3 times.

### Check something before the function runs

```python
import functools

def login_required(function):
    @functools.wraps(function)
    def wrapper(user):
        if not user["logged_in"]:
            return "please log in first"
        return function(user)
    return wrapper

@login_required
def show_orders(user):
    return f"orders for {user['name']}"

print(show_orders({"name": "Asha", "logged_in": True}))
print(show_orders({"name": "Ben", "logged_in": False}))
```

```output
orders for Asha
please log in first
```

The decorator looks at the user first. Asha is logged in, so the function runs. Ben is not, so he gets a message instead.

### A ready-made decorator: remember earlier answers

```python
import functools

@functools.lru_cache
def square(n):
    print("working out", n)
    return n * n

print(square(4))
print(square(4))        # answered from memory
```

```output
working out 4
16
16
```

The function runs only for the first `square(4)`. The second time, the saved answer is used, so "working out 4" is printed only once.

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
