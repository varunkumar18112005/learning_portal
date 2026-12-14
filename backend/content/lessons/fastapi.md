---
slug: fastapi
summary: FastAPI is the most popular Python framework for serving ML models and LLM apps as APIs. Type-hinted endpoints give you validation, automatic docs, async support and streaming — learn routes, pydantic models, dependency injection, model loading at startup, testing and deployment.
difficulty: intermediate
minutes: 45
prerequisites: [rest-apis, type-hints, async-python]
visualizations: []
next: flask
tags: [fastapi, api, pydantic, model serving, async, streaming, uvicorn, openapi]
practice:
  - q: "Write a FastAPI endpoint POST /predict that accepts {\"text\": str} (1–5,000 characters) and returns {\"label\": str, \"score\": float}."
    solution: "from fastapi import FastAPI\nfrom pydantic import BaseModel, Field\napp = FastAPI()\nclass PredictIn(BaseModel):\n    text: str = Field(min_length=1, max_length=5000)\nclass PredictOut(BaseModel):\n    label: str\n    score: float\n@app.post('/predict', response_model=PredictOut)\ndef predict(body: PredictIn) -> PredictOut:\n    score = model.predict_proba([body.text])[0, 1]\n    return PredictOut(label='positive' if score >= 0.5 else 'negative', score=float(score))"
  - q: "Where should you load a 2 GB model in a FastAPI app, and why not inside the endpoint?"
    solution: "Once at startup — in a lifespan handler (or module import) storing it on app.state — so every request reuses it. Loading inside the endpoint would re-read 2 GB from disk on every request, adding seconds of latency and huge memory churn."
  - q: "Your endpoint is `async def` and calls a CPU-heavy scikit-learn model. What problem does this cause and how do you fix it?"
    solution: "The CPU-bound call blocks the event loop, so all other requests on that worker stall. Either define the endpoint with plain def (FastAPI runs it in a thread pool), offload with await run_in_threadpool / asyncio.to_thread, or run several worker processes; for heavy models use a dedicated inference server or batching."
interview:
  - q: "What does FastAPI do with type hints?"
    a: "It reads the endpoint's parameter types and pydantic models to: parse path/query/header/body parameters, coerce types, validate constraints and return 422 errors with details; serialise and filter responses with response_model; and generate an OpenAPI schema with interactive docs at /docs and /redoc. Dependencies declared with Depends are also resolved from signatures."
  - q: "How would you serve an LLM chat endpoint that streams tokens?"
    a: "Use an async endpoint returning StreamingResponse(generator, media_type='text/event-stream'), where an async generator yields server-sent-event lines (data: {...}\\n\\n) as tokens arrive from the model or provider SDK. Handle client disconnects (check request.is_disconnected()), set timeouts, propagate errors as a final event, and put the actual model behind an inference server (vLLM, TGI) when self-hosting."
quiz:
  - kind: mcq
    prompt: "If a request body fails pydantic validation, FastAPI returns:"
    options: ["500 Internal Server Error", "422 Unprocessable Entity with error details", "200 with null", "404"]
    answer: 1
    explanation: "Validation errors are client errors."
  - kind: mcq
    prompt: "Interactive API documentation is available by default at:"
    options: ["/swagger.json only", "/docs", "/help", "/api"]
    answer: 1
    explanation: "Swagger UI at /docs, ReDoc at /redoc, schema at /openapi.json."
  - kind: mcq
    prompt: "In def get_item(item_id: int, q: str | None = None) with route /items/{item_id}, q is a:"
    options: ["Path parameter", "Query parameter", "Header", "Request body"]
    answer: 1
    explanation: "Parameters not in the path and not pydantic models become query parameters."
  - kind: mcq
    prompt: "Which ASGI server is typically used to run FastAPI?"
    options: ["gunicorn alone", "uvicorn", "Apache", "Flask"]
    answer: 1
    explanation: "uvicorn (optionally managed by gunicorn workers)."
  - kind: mcq
    prompt: "Depends() is used for:"
    options: ["Installing packages", "Dependency injection: shared logic like auth, DB sessions or settings", "Defining routes", "Background tasks only"]
    answer: 1
    explanation: "Reusable, testable request dependencies."
---

## [overview] What is FastAPI?

**FastAPI** is a modern Python web framework for building APIs. You write ordinary type-hinted functions; FastAPI turns them into HTTP endpoints with validation and documentation.

```pysnippet
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Sentiment API")

class Review(BaseModel):
    text: str

@app.post("/predict")
def predict(review: Review):
    score = len(review.text) % 10 / 10          # stand-in for a real model
    return {"label": "positive" if score > 0.5 else "negative", "score": score}
```

Run it with `uvicorn main:app --reload` and open `http://localhost:8000/docs` for interactive documentation.

Features: automatic request validation (pydantic), automatic OpenAPI docs, async support, dependency injection, streaming responses, WebSockets, background tasks — and high performance (built on Starlette and an ASGI server such as uvicorn).

## [why] Why this matters for AI engineers

- It's the default way to **serve ML models and LLM applications** in Python: prediction APIs, RAG backends, agent endpoints, webhooks.
- **Validation for free**: malformed inputs never reach your model.
- **Streaming** LLM tokens to front-ends (server-sent events).
- **Async** lets one process handle many concurrent requests that wait on LLM APIs or vector databases.
- Auto-generated docs make your service easy for other teams to integrate.

## [intuition] The intuition

FastAPI is a receptionist who reads the signature of each of your functions like a form template. When a request arrives, the receptionist checks the form is filled in correctly (types, required fields, limits), rejects bad forms with a clear note (422), passes good ones to your function, and packages your answer neatly. The receptionist also publishes a catalogue of all your forms (the `/docs` page).

## [technical] How it works

### Parameters

```pysnippet
@app.get("/models/{model_id}")
def get_model(model_id: str, version: int = 1, verbose: bool = False): ...
```

- In the path → **path parameter**.
- Simple types not in the path → **query parameters** (`?version=2&verbose=true`).
- Pydantic models → **JSON body**.
- `Header()`, `Cookie()`, `File()`/`UploadFile`, `Form()` for other sources.

### Request and response models

```pysnippet
from pydantic import BaseModel, Field

class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    top_k: int = Field(default=3, ge=1, le=20)

class PredictOut(BaseModel):
    labels: list[str]
    scores: list[float]
    model_version: str

@app.post("/v1/predict", response_model=PredictOut)
def predict(body: PredictIn) -> PredictOut: ...
```

Invalid input → **422** with a JSON description of every error. `response_model` validates and filters output (no accidental leaking of internal fields).

### Loading models once: lifespan

```pysnippet
from contextlib import asynccontextmanager

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model("model.joblib")     # startup
    yield
    # shutdown: release resources

app = FastAPI(lifespan=lifespan)
```

### Dependency injection

```pysnippet
from fastapi import Depends, Header, HTTPException

def require_api_key(x_api_key: str = Header()):
    if x_api_key not in VALID_KEYS:
        raise HTTPException(status_code=401, detail="invalid API key")

@app.post("/v1/predict", dependencies=[Depends(require_api_key)])
def predict(...): ...
```

Dependencies handle auth, DB sessions, settings, rate limits — and can be overridden in tests (`app.dependency_overrides`).

### sync vs async endpoints

- `async def`: for I/O with async libraries (`httpx.AsyncClient`, async LLM SDKs, async DB drivers). **Never block** inside.
- `def`: FastAPI runs it in a thread pool — fine for blocking libraries and modest CPU work.
- Heavy CPU/GPU inference: multiple worker processes, request batching, or a dedicated inference server (Triton, TorchServe, vLLM) behind your API.

### Streaming

```pysnippet
from fastapi.responses import StreamingResponse

@app.post("/v1/chat")
async def chat(body: ChatIn):
    async def events():
        async for token in llm.stream(body.messages):
            yield f"data: {json.dumps({'token': token})}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")
```

### Errors, middleware, CORS

Raise `HTTPException(status_code, detail)`; add exception handlers for consistent error bodies; middleware for request IDs, timing and logging; `CORSMiddleware` to allow browser front-ends on other origins.

### Testing

```pysnippet
from fastapi.testclient import TestClient
client = TestClient(app)
r = client.post("/v1/predict", json={"text": "great"})
assert r.status_code == 200
```

### Deployment

`uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4` (or gunicorn with uvicorn workers), inside a Docker image, behind a load balancer; add `/health` (liveness) and `/ready` (model loaded) endpoints, structured logs and metrics.

## [example] Worked example: a production-ready prediction service

1. `lifespan` loads the sklearn pipeline and its version string onto `app.state`.
2. `POST /v1/predict` takes `PredictIn` (text with length limits), returns `PredictOut` (label, score, model_version, request_id).
3. A `Depends(require_api_key)` dependency checks the `X-API-Key` header → 401 if wrong.
4. Middleware logs method, path, status and latency for each request.
5. `GET /health` returns `{"status": "ok"}`; `GET /ready` returns 503 until the model is loaded.
6. Tests with `TestClient` cover valid input, invalid input (422), missing key (401) and the health check; CI runs them before building the Docker image.

## [python] In code

```python
import time, uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

class KeywordModel:
    """Stand-in for a real model loaded from disk."""
    version = "kw-1.0"
    def predict_proba(self, text: str) -> float:
        t = text.lower()
        return 0.5 + 0.4 * ("great" in t or "love" in t) - 0.4 * ("awful" in t or "hate" in t)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = KeywordModel()          # load once at startup
    yield

app = FastAPI(title="Sentiment API", lifespan=lifespan)
VALID_KEYS = {"test-key"}

class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)

class PredictOut(BaseModel):
    label: str
    score: float
    model_version: str
    request_id: str

def require_api_key(x_api_key: str = Header(default="")):
    if x_api_key not in VALID_KEYS:
        raise HTTPException(status_code=401, detail="invalid or missing API key")

@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1e3:.2f}"
    return response

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/predict", response_model=PredictOut, dependencies=[Depends(require_api_key)])
def predict(body: PredictIn, request: Request) -> PredictOut:
    model = request.app.state.model
    score = model.predict_proba(body.text)
    return PredictOut(label="positive" if score >= 0.5 else "negative", score=round(score, 3),
                      model_version=model.version, request_id=str(uuid.uuid4())[:8])

with TestClient(app) as client:                 # runs the lifespan startup
    print("health:", client.get("/health").json())
    ok = client.post("/v1/predict", json={"text": "I love this product"}, headers={"X-API-Key": "test-key"})
    print(ok.status_code, ok.json(), "| time header:", ok.headers["X-Process-Time-ms"], "ms")
    bad = client.post("/v1/predict", json={"text": ""}, headers={"X-API-Key": "test-key"})
    print(bad.status_code, bad.json()["detail"][0]["msg"])
    noauth = client.post("/v1/predict", json={"text": "hello"})
    print(noauth.status_code, noauth.json())
    schema = client.get("/openapi.json").json()
    print("documented paths:", list(schema["paths"]))
```

## [mistakes] Common mistakes

- **Loading the model inside the endpoint** on every request.
- **Blocking calls in `async def` endpoints** (sync HTTP clients, `time.sleep`, heavy CPU inference).
- **No input limits** — huge texts or batches can exhaust memory or your LLM budget.
- **Returning internal objects** without a `response_model`, leaking fields or failing serialisation.
- **Secrets hard-coded in the app**; read them from environment variables/settings.
- **Running a single `--reload` dev server in production**; use multiple workers behind a proper server.

## [summary] Key takeaways

- FastAPI turns type-hinted functions into validated, documented HTTP endpoints.
- Pydantic models define request/response schemas; invalid input returns 422 automatically.
- Load models once (lifespan), use dependencies for auth and shared resources, and keep async endpoints non-blocking.
- Stream LLM output with `StreamingResponse`, test with `TestClient`, deploy with uvicorn workers in Docker.
