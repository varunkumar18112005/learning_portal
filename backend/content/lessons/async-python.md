---
slug: async-python
summary: Async Python (asyncio, async/await) lets one thread juggle thousands of waiting tasks — perfect for calling LLM APIs, fetching data and serving requests concurrently. Learn coroutines, gather, semaphores for rate limits, timeouts, and when to use threads or processes instead.
difficulty: advanced
minutes: 40
prerequisites: [python-functions, exception-handling]
visualizations: []
next: memory-management
tags: [python, asyncio, async, await, concurrency, gather, semaphore, threads, multiprocessing]
practice:
  - q: "You need to send 1,000 prompts to an LLM API that allows 10 concurrent requests. Sketch the asyncio code."
    solution: "sem = asyncio.Semaphore(10)\nasync def one(p):\n    async with sem:\n        return await client.complete(p)\nasync def main(prompts):\n    return await asyncio.gather(*(one(p) for p in prompts))\nresults = asyncio.run(main(prompts))\nAdd retries with backoff and return_exceptions=True so one failure doesn't cancel the batch."
  - q: "Why doesn't wrapping a CPU-heavy function (e.g. tokenising a huge corpus) in async def make it faster?"
    solution: "asyncio is cooperative concurrency on one thread: it only helps when tasks wait (I/O) and yield control at await points. CPU-bound work never awaits, blocks the event loop, and still runs on one core. Use multiprocessing (ProcessPoolExecutor) or vectorised/compiled code for CPU-bound work."
  - q: "What happens if you call time.sleep(2) inside an async function in a FastAPI endpoint?"
    solution: "It blocks the entire event loop for 2 seconds, so no other requests on that worker are processed. Use await asyncio.sleep(2), async libraries (httpx.AsyncClient), or run blocking code in a thread with await asyncio.to_thread(fn)."
interview:
  - q: "Compare asyncio, threads and multiprocessing in Python."
    a: "asyncio: single-threaded cooperative multitasking; tasks yield at await; extremely cheap tasks; best for many concurrent I/O operations (HTTP calls, DB queries, websockets) with async-compatible libraries. Threads: preemptive, good for I/O with blocking libraries; limited for CPU work by the GIL (in standard CPython builds). Multiprocessing: separate processes with separate interpreters, true parallelism for CPU-bound work, but higher overhead and data must be pickled between processes."
  - q: "What's the difference between a coroutine and a task?"
    a: "Calling an async def function returns a coroutine object — it doesn't run until awaited or scheduled. asyncio.create_task(coro) wraps it in a Task and schedules it to run concurrently on the event loop right away; you can await the task later to get its result, cancel it, or add callbacks. asyncio.gather and TaskGroup create tasks for you."
quiz:
  - kind: mcq
    prompt: "Calling an async function without await:"
    options: ["Runs it synchronously", "Returns a coroutine object and doesn't run the body", "Raises SyntaxError", "Runs it in a thread"]
    answer: 1
    explanation: "Python warns 'coroutine was never awaited'."
  - kind: numeric
    prompt: "10 independent API calls each take 1 second of waiting. Roughly how many seconds does asyncio.gather on all of them take?"
    answer: 1
    tolerance: 0.2
    explanation: "They wait concurrently."
  - kind: mcq
    prompt: "asyncio.Semaphore(5) is used to:"
    options: ["Speed up CPU code", "Limit how many tasks run a section concurrently", "Create 5 threads", "Retry 5 times"]
    answer: 1
    explanation: "Typical for API rate/concurrency limits."
  - kind: mcq
    prompt: "Which workload benefits most from asyncio?"
    options: ["Matrix multiplication", "Training a model on GPU", "Many concurrent HTTP requests", "Image resizing in pure Python"]
    answer: 2
    explanation: "I/O-bound concurrency."
---

## [overview] What is asynchronous Python?

Most of an LLM application's time is spent **waiting**: for API responses, databases, files, the network. **Asynchronous programming** lets a single thread start many operations and switch between them while each one waits.

```pysnippet
import asyncio

async def fetch(i):
    await asyncio.sleep(1)          # stands in for a network call
    return f"result {i}"

async def main():
    return await asyncio.gather(*(fetch(i) for i in range(10)))

results = asyncio.run(main())       # ~1 second total, not 10
```

- `async def` defines a **coroutine function**.
- `await` pauses the coroutine until the awaited operation finishes, letting the **event loop** run other tasks meanwhile.
- `asyncio.run()` starts the event loop and runs the top-level coroutine.

## [why] Why this matters for AI engineers

- **Batch LLM calls**: evaluating 1,000 prompts sequentially at 3 s each takes 50 minutes; with 20 concurrent requests, under 3 minutes.
- **Serving**: FastAPI is async; one worker can handle many concurrent requests while they wait on models, vector databases or other APIs.
- **Agents and RAG pipelines** call multiple tools/retrievers in parallel.
- **Streaming** tokens to clients uses async generators.
- Knowing when *not* to use async (CPU-bound preprocessing, GPU training) avoids slow, confusing code.

## [intuition] The intuition

A chef making ten dishes doesn't stand watching one pot boil before starting the next. They put pasta on, start the sauce, chop vegetables while things simmer, and return to each dish when it needs attention. One chef (one thread), many dishes in progress (tasks), switching only at natural waiting points (`await`).

But if a dish needs 20 minutes of continuous chopping (CPU work), the chef can't do anything else meanwhile. For that you need more chefs (processes).

## [technical] How it works

### Coroutines, tasks and the event loop

- A coroutine object is created by calling an `async def` function; it runs only when awaited or wrapped in a task.
- `asyncio.create_task(coro)` schedules it to run concurrently.
- The event loop runs one task at a time; a task gives up control only at an `await`.

### Running things concurrently

```pysnippet
results = await asyncio.gather(*coros)                         # results in input order
results = await asyncio.gather(*coros, return_exceptions=True) # failures returned, not raised

async with asyncio.TaskGroup() as tg:                          # 3.11+: structured concurrency
    t1 = tg.create_task(retrieve(query))
    t2 = tg.create_task(search_web(query))
docs = t1.result() + t2.result()

for fut in asyncio.as_completed(coros):                        # handle results as they finish
    print(await fut)
```

### Limiting concurrency

```pysnippet
sem = asyncio.Semaphore(10)
async def limited(prompt):
    async with sem:                     # at most 10 inside at once
        return await call_llm(prompt)
```

Respect provider rate limits (requests/minute and tokens/minute) and add retries with exponential backoff on 429/5xx.

### Timeouts and cancellation

```pysnippet
async with asyncio.timeout(30):          # 3.11+
    answer = await call_llm(prompt)
# or: await asyncio.wait_for(call_llm(prompt), timeout=30)
```

On timeout the task is cancelled (`CancelledError` is raised inside it).

### Never block the event loop

Inside `async def`, avoid `time.sleep`, synchronous HTTP (`requests`), heavy CPU loops and blocking file/DB calls. Use async libraries (`httpx.AsyncClient`, `aiofiles`, async DB drivers, the async versions of LLM SDKs), or offload: `await asyncio.to_thread(blocking_fn, arg)`.

### Async generators

```pysnippet
async def stream_tokens(prompt):
    async for chunk in client.stream(prompt):
        yield chunk.text
```

Consumed with `async for`; FastAPI's `StreamingResponse` accepts them.

### Choosing a concurrency model

| Workload | Use |
|---|---|
| Many I/O waits, async libraries available | **asyncio** |
| I/O with blocking libraries | threads (`ThreadPoolExecutor`, `asyncio.to_thread`) |
| CPU-heavy Python code | processes (`ProcessPoolExecutor`, multiprocessing) |
| Numerical work | vectorised NumPy / PyTorch on GPU (they release the GIL internally) |

## [example] Worked example: make breakfast

Toast takes 0.2 seconds and coffee takes 0.3 seconds. While one is waiting, the other can go on.

```python
import asyncio

async def make(item, seconds):
    print("start", item)
    await asyncio.sleep(seconds)        # waiting, so others may run
    print(item, "ready")
    return item

async def main():
    done = await asyncio.gather(make("toast", 0.2), make("coffee", 0.3))
    print("breakfast:", done)

asyncio.run(main())
```

```output
start toast
start coffee
toast ready
coffee ready
breakfast: ['toast', 'coffee']
```

Both start straight away. The whole breakfast takes about 0.3 seconds, not 0.5.

## [python] Programs for async

### The smallest async program

```python
import asyncio

async def hello():
    print("hello")
    await asyncio.sleep(0.1)
    print("world")

asyncio.run(hello())
```

```output
hello
world
```

- `async def` makes a function that can pause.
- `await` is the place where it pauses.
- `asyncio.run` starts everything.

### One after another, or together

```python
import asyncio
import time

async def download(name):
    await asyncio.sleep(0.2)            # stands in for a slow website
    return name

async def main():
    files = ["a.txt", "b.txt", "c.txt"]

    start = time.perf_counter()
    for name in files:
        await download(name)
    print(f"one after another: {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    await asyncio.gather(*(download(name) for name in files))
    print(f"together:          {time.perf_counter() - start:.1f} s")

asyncio.run(main())
```

```output
one after another: 0.6 s
together:          0.2 s
```

One after another, the waits add up: 0.2 + 0.2 + 0.2. Together, all three wait at the same time, so it takes only 0.2.

### Give up when something takes too long

```python
import asyncio

async def slow_answer():
    await asyncio.sleep(2)
    return "finally!"

async def main():
    try:
        print(await asyncio.wait_for(slow_answer(), timeout=0.2))
    except asyncio.TimeoutError:
        print("too slow, giving up")

asyncio.run(main())
```

```output
too slow, giving up
```

The answer needs 2 seconds, but we allow only 0.2. `wait_for` stops waiting and raises a timeout error.

### One failure should not lose the other results

```python
import asyncio

async def fetch(number):
    await asyncio.sleep(0.05)
    if number == 2:
        raise ConnectionError("page 2 failed")
    return f"page {number}"

async def main():
    results = await asyncio.gather(fetch(1), fetch(2), fetch(3), return_exceptions=True)
    for result in results:
        print(repr(result))

asyncio.run(main())
```

```output
'page 1'
ConnectionError('page 2 failed')
'page 3'
```

With `return_exceptions=True`, the error comes back as a result, and pages 1 and 3 are still there.

### Limit how many run at once

Many websites refuse too many requests at the same time. A semaphore lets in only a few.

```python
import asyncio

async def fetch(number, limit):
    async with limit:
        print("start", number)
        await asyncio.sleep(0.1)
        print("end  ", number)

async def main():
    limit = asyncio.Semaphore(2)        # two at a time
    await asyncio.gather(*(fetch(n, limit) for n in range(1, 5)))

asyncio.run(main())
```

```output
start 1
start 2
end   1
end   2
start 3
start 4
end   3
end   4
```

The semaphore has 2 places. Tasks 3 and 4 can start only when 1 and 2 are finished.

## [mistakes] Common mistakes

- **Forgetting `await`** — you get a coroutine object and a "never awaited" warning.
- **Blocking calls inside async code** (`time.sleep`, `requests.get`), freezing the event loop.
- **Using async for CPU-bound work** and expecting speed-ups.
- **Unbounded concurrency** that overwhelms APIs or exhausts connections.
- **One failure cancelling everything** — use `return_exceptions=True` or handle errors per task.
- **Calling `asyncio.run()` inside an already-running loop** (Jupyter, FastAPI): use `await` there instead.

## [summary] Key takeaways

- `async def` + `await` give cooperative concurrency on one thread, switching at waiting points.
- `asyncio.gather`/`TaskGroup` run tasks concurrently; a `Semaphore` limits concurrency; add timeouts and retries.
- Never block the event loop; offload blocking work with `asyncio.to_thread`.
- asyncio for I/O-bound work, processes for CPU-bound work, GPUs/vectorisation for numerics.
