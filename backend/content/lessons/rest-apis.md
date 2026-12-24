---
slug: rest-apis
summary: REST APIs are how services talk over HTTP — and how you call LLMs, vector databases and cloud ML services, and expose your own models. Learn HTTP methods, status codes, headers, authentication, pagination, rate limits, retries and idempotency.
difficulty: beginner
minutes: 40
prerequisites: [python-functions, exception-handling]
visualizations: []
next: json
tags: [rest, api, http, status codes, authentication, rate limiting, retries, pagination]
practice:
  - q: "Which HTTP status codes should a client retry, and which should it not?"
    solution: "Retry with exponential backoff and jitter: 429 Too Many Requests (respect Retry-After), 500, 502, 503, 504, and network timeouts. Don't retry 400 (bad request — fix the payload), 401/403 (auth problem), 404, or 422 (validation error): retrying won't change the outcome."
  - q: "Design REST endpoints for a model-serving service that manages models and makes predictions."
    solution: "GET /v1/models (list), GET /v1/models/{model_id} (details), POST /v1/models/{model_id}/predictions (run inference; body has inputs), GET /v1/health (liveness), GET /v1/jobs/{job_id} for async batch jobs created with POST /v1/batch-jobs. Use nouns for resources, HTTP methods for actions, versioned paths, JSON bodies, and proper status codes (200, 201, 202, 400, 404, 422, 429, 500)."
  - q: "Why should a payment or 'charge' endpoint support an Idempotency-Key header?"
    solution: "If a client times out and retries a POST, the server might perform the action twice. With an idempotency key, the server stores the result of the first request with that key and returns the same response for retries instead of repeating the side effect."
interview:
  - q: "What makes an API RESTful?"
    a: "Resources identified by URLs (nouns like /users/42), manipulated with standard HTTP methods (GET read, POST create, PUT replace, PATCH update, DELETE remove), stateless requests (each carries everything needed, including auth), standard status codes, representations usually in JSON, and cacheable responses where appropriate. In practice, most 'REST' APIs are pragmatic HTTP+JSON APIs following these conventions."
  - q: "How do you handle rate limits when calling an LLM API at scale?"
    a: "Know the limits (requests/minute and tokens/minute), cap concurrency with a semaphore or token-bucket limiter, retry 429/5xx with exponential backoff plus jitter honouring Retry-After, batch where the API supports it (batch endpoints are often cheaper), cache repeated requests, spread load over time, and monitor rate-limit headers (remaining requests/tokens) to throttle proactively."
quiz:
  - kind: mcq
    prompt: "Which HTTP method should be used to retrieve data without side effects?"
    options: ["POST", "GET", "DELETE", "PATCH"]
    answer: 1
    explanation: "GET is safe and idempotent."
  - kind: mcq
    prompt: "Status code 429 means:"
    options: ["Not found", "Too many requests (rate limited)", "Server error", "Unauthorised"]
    answer: 1
    explanation: "Back off and retry later."
  - kind: mcq
    prompt: "401 vs 403:"
    options: ["They're identical", "401 = not authenticated (missing/invalid credentials); 403 = authenticated but not allowed", "401 = server error; 403 = client error", "401 = rate limit"]
    answer: 1
    explanation: "Authentication vs authorisation."
  - kind: mcq
    prompt: "Which methods are idempotent by definition?"
    options: ["POST only", "GET, PUT and DELETE", "PATCH and POST", "None"]
    answer: 1
    explanation: "Repeating them has the same effect as doing them once."
  - kind: mcq
    prompt: "API keys should be sent:"
    options: ["In the URL query string", "In a header such as Authorization: Bearer <key>, over HTTPS", "In the JSON body of GET requests", "In cookies only"]
    answer: 1
    explanation: "URLs end up in logs and browser history."
---

## [overview] What are REST APIs?

An **API** (Application Programming Interface) lets programs talk to each other. A **web API** does it over **HTTP**: the client sends a **request**, the server returns a **response**.

```text
POST /v1/chat/completions HTTP/1.1
Host: api.example.com
Authorization: Bearer sk-...
Content-Type: application/json

{"model": "some-model", "messages": [{"role": "user", "content": "Hello"}]}
```

```text
HTTP/1.1 200 OK
Content-Type: application/json
x-ratelimit-remaining-requests: 499

{"id": "chat_123", "choices": [{"message": {"role": "assistant", "content": "Hi!"}}]}
```

**REST** is a style for designing such APIs: **resources** at URLs, standard **methods**, **stateless** requests, standard **status codes**, JSON representations.

## [why] Why this matters for AI engineers

- **Every LLM provider, embedding service, vector database and cloud ML platform** is accessed via HTTP APIs (SDKs are thin wrappers around them).
- **You'll expose your own models** as APIs (FastAPI, Flask) for apps and other teams.
- **Agents call tools** that are often REST endpoints.
- Production reliability depends on handling **timeouts, rate limits, retries, pagination and auth** correctly.

## [intuition] The intuition

A REST API is a restaurant. The menu (documentation) lists dishes (resources). You place an order (request) with a verb — "bring me" (GET), "make a new" (POST), "replace" (PUT), "take away" (DELETE) — and the waiter returns your food plus a short status: "here you go" (200), "we've started cooking it" (202), "that's not on the menu" (404), "you ordered too fast, please wait" (429), "the kitchen is on fire" (500).

Statelessness means the waiter doesn't remember you: every order must include everything needed, including who you are (the API key).

## [technical] How it works

### Methods

| Method | Meaning | Idempotent? |
|---|---|---|
| GET | read a resource | yes (and safe) |
| POST | create / trigger an action | no |
| PUT | replace a resource | yes |
| PATCH | partially update | not necessarily |
| DELETE | remove | yes |

### Status codes

| Code | Meaning | Client action |
|---|---|---|
| 200 OK / 201 Created / 202 Accepted / 204 No Content | success | use result / poll async job |
| 400 Bad Request, 422 Unprocessable | invalid input | fix the request |
| 401 Unauthorized / 403 Forbidden | auth missing / not allowed | fix credentials or permissions |
| 404 Not Found | no such resource | check the URL/ID |
| 408 / 429 Too Many Requests | timeout / rate limited | back off, retry (honour `Retry-After`) |
| 500 / 502 / 503 / 504 | server-side failure | retry with backoff |

### Anatomy of a request

- **URL**: `https://api.example.com/v1/models/abc/predictions?version=2` (path parameters identify resources; query parameters filter/paginate).
- **Headers**: `Authorization`, `Content-Type: application/json`, `Accept`, `Idempotency-Key`, `User-Agent`.
- **Body**: JSON for POST/PUT/PATCH.

### Authentication

API keys or bearer tokens in the `Authorization` header (never in URLs), OAuth 2.0 for user-delegated access, signed requests (AWS SigV4), and mTLS for service-to-service. Always HTTPS. Keep keys in environment variables or secret managers.

### Reliability patterns

- **Timeouts** on every call (connect + read).
- **Retries with exponential backoff and jitter** for 429/5xx/timeouts; cap attempts.
- **Idempotency keys** so retried POSTs don't duplicate side effects.
- **Rate limiting** client-side (semaphores, token buckets) and reading rate-limit headers.
- **Circuit breakers / fallbacks** (e.g. switch to a backup model provider).

### Pagination

Large collections are returned in pages: `?limit=100&offset=200`, or cursor-based (`?after=cursor_xyz`, response includes `next_cursor`). Loop until no next page.

### Streaming

LLM APIs stream tokens via **Server-Sent Events** (`Content-Type: text/event-stream`), one `data: {...}` line per chunk; WebSockets are used for bidirectional real-time apps.

### Designing your own API

Version the path (`/v1/`), use nouns for resources, return consistent error bodies (`{"error": {"code": "...", "message": "..."}}`), validate inputs (422 with details), document with OpenAPI, and add health endpoints for load balancers.

## [simple] A simple program to start with

An API is like a waiter: you send a request, and it brings back an answer.

```python
menu = {"tea": 10, "coffee": 20}

def api(address):
    item = address.replace("/price/", "")
    if item in menu:
        return 200, menu[item]
    return 404, "not found"

print(api("/price/tea"))
print(api("/price/pizza"))
```

```output
(200, 10)
(404, 'not found')
```

**What it does:** You ask for an address and get two things: a **status code** and the data. 200 means "here it is", and 404 means "we do not have that".

## [example] Worked example: robust embedding client

Embedding 1 million documents through an API with a limit of 3,000 requests/minute, 100 texts per request:

1. 10,000 requests are needed; at ≤ 50 requests/second this takes about 3.5 minutes minimum.
2. Use a concurrency cap (e.g. 20 in flight) and a token-bucket limiter at 45 req/s for headroom.
3. Retry 429/5xx with backoff (0.5 s, 1 s, 2 s, 4 s + jitter), max 5 attempts; log and park permanent failures.
4. Write results to disk incrementally with document IDs, so a crash resumes instead of restarting.
5. Check the response headers for remaining quota; slow down when near zero.

## [python] Programs for calling an API

### Call a real API

Run this on your own computer, after `pip install requests`. The site used here is a free practice API.

```pysnippet
import requests

response = requests.get("https://jsonplaceholder.typicode.com/posts/1", timeout=10)
print(response.status_code)         # 200 means OK
print(response.json()["title"])

new_post = {"title": "Hello", "body": "My first post", "userId": 1}
response = requests.post("https://jsonplaceholder.typicode.com/posts", json=new_post, timeout=10)
print(response.status_code)         # 201 means created
```

`GET` asks for data. `POST` sends new data. Always set a `timeout`, or your program may wait for ever.

The programs below run in the browser. They use a small pretend server, so you can see both sides of the conversation.

### GET and POST

```python
books = {1: "Python Basics", 2: "Learn SQL"}

def server(method, path, body=None):
    """A pretend web server: returns a status code and some data."""
    if method == "GET" and path == "/books":
        return 200, books
    if method == "GET" and path.startswith("/books/"):
        book_id = int(path.split("/")[-1])
        if book_id in books:
            return 200, books[book_id]
        return 404, "no such book"
    if method == "POST" and path == "/books":
        new_id = max(books) + 1
        books[new_id] = body["title"]
        return 201, {"id": new_id}
    return 404, "unknown address"

print(server("GET", "/books/1"))
print(server("GET", "/books/9"))
print(server("POST", "/books", {"title": "Git Guide"}))
print(server("GET", "/books"))
```

```output
(200, 'Python Basics')
(404, 'no such book')
(201, {'id': 3})
(200, {1: 'Python Basics', 2: 'Learn SQL', 3: 'Git Guide'})
```

`GET` reads: book 1 exists (200), book 9 does not (404). `POST` adds a new book and answers with 201, "created".

### React to the status code

```python
def explain(status):
    if 200 <= status < 300:
        return "success"
    if status == 401:
        return "log in or check your API key"
    if status == 404:
        return "not found, check the address"
    if status == 429:
        return "too many requests, wait and try again"
    if 400 <= status < 500:
        return "your request has a mistake"
    return "the server has a problem, try again later"

for status in [200, 401, 404, 429, 500]:
    print(status, "->", explain(status))
```

```output
200 -> success
401 -> log in or check your API key
404 -> not found, check the address
429 -> too many requests, wait and try again
500 -> the server has a problem, try again later
```

Numbers from 200 to 299 mean success, 400 to 499 mean that your request has a problem, and 500 or more mean that the server has a problem.

### Try again when the server is busy

```python
import time

replies = iter([503, 503, 200])         # busy twice, then fine

def fetch_with_retry(max_tries=4):
    wait = 0.1
    for attempt in range(1, max_tries + 1):
        status = next(replies)
        if status == 200:
            return f"worked on try {attempt}"
        print(f"try {attempt}: status {status}, waiting {wait:.1f} s")
        time.sleep(wait)
        wait *= 2                       # wait longer each time
    return "gave up"

print(fetch_with_retry())
```

```output
try 1: status 503, waiting 0.1 s
try 2: status 503, waiting 0.2 s
worked on try 3
```

After each failure we wait twice as long as before. The third try works.

### Collect results that come in pages

```python
all_items = [f"item {n}" for n in range(1, 8)]

def get_page(page, size=3):
    start = (page - 1) * size
    return all_items[start:start + size]

page = 1
collected = []
while True:
    items = get_page(page)
    if not items:
        break                           # an empty page means we are done
    print("page", page, items)
    collected.extend(items)
    page += 1

print("total:", len(collected))
```

```output
page 1 ['item 1', 'item 2', 'item 3']
page 2 ['item 4', 'item 5', 'item 6']
page 3 ['item 7']
total: 7
```

We ask for page 1, 2, 3 and so on, until a page is empty. Then we have everything.

## [mistakes] Common mistakes

- **No timeouts**, so one hung connection blocks a worker forever.
- **Retrying everything** (including 400/401/422) or retrying without backoff, amplifying outages.
- **Ignoring pagination**, silently processing only the first page.
- **API keys in URLs, code or logs.**
- **Non-idempotent retries** of POSTs that create charges, emails or records.
- **Returning 200 with an error message** from your own APIs instead of proper status codes.

## [summary] Key takeaways

- REST: resources at URLs, HTTP methods as verbs, stateless requests, JSON bodies, standard status codes.
- Know the status codes and which to retry (429/5xx) vs fix (4xx).
- Authenticate with headers over HTTPS; keep keys in the environment.
- Add timeouts, backoff with jitter, idempotency keys, rate limiting and pagination loops to every client.
