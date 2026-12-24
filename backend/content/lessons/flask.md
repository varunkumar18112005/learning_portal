---
slug: flask
summary: Flask is a minimal, mature Python web framework still widely used for model demos, internal tools and legacy ML services. Learn routes, request handling, JSON responses, blueprints, the application factory pattern, testing and how it compares with FastAPI.
difficulty: beginner
minutes: 30
prerequisites: [rest-apis]
visualizations: []
next: software-engineering
tags: [flask, web framework, api, wsgi, routes, blueprints, gunicorn, model serving]
practice:
  - q: "Write a Flask route POST /predict that reads JSON {\"features\": [floats]}, returns 400 if the field is missing, and otherwise returns {\"prediction\": value}."
    solution: "from flask import Flask, request, jsonify\napp = Flask(__name__)\n@app.post('/predict')\ndef predict():\n    data = request.get_json(silent=True) or {}\n    feats = data.get('features')\n    if not isinstance(feats, list):\n        return jsonify(error=\"'features' must be a list\"), 400\n    return jsonify(prediction=float(model.predict([feats])[0]))"
  - q: "Why is Flask's built-in server (app.run / flask run) not suitable for production, and what do you use instead?"
    solution: "It's a single-process development server without production hardening or performance tuning. Use a WSGI server such as gunicorn (gunicorn -w 4 -b 0.0.0.0:8000 'app:create_app()') or waitress on Windows, behind a reverse proxy/load balancer."
  - q: "How do you test a Flask endpoint without starting a server?"
    solution: "Use the test client: client = app.test_client(); r = client.post('/predict', json={...}); assert r.status_code == 200; r.get_json(). With an application factory you create a fresh app per test with test config."
interview:
  - q: "Compare Flask and FastAPI for serving ML models."
    a: "Flask is a minimal synchronous WSGI framework: simple, mature, huge ecosystem (templates, extensions), but validation, docs and async are add-ons. FastAPI is ASGI-based with native async, pydantic validation, automatic OpenAPI docs and streaming built in, so it's usually preferred for new ML/LLM APIs, especially I/O-heavy ones calling LLM providers. Flask remains fine for simple demos, server-rendered tools and existing services; performance for CPU-bound inference is similar since the model dominates."
  - q: "What is the application factory pattern?"
    a: "Instead of creating a global app at import time, define create_app(config=None) that builds the Flask app, loads config, registers blueprints and extensions, and returns it. This allows multiple instances with different configs (testing vs production), avoids import-time side effects and circular imports, and is what servers call: gunicorn 'pkg:create_app()'."
quiz:
  - kind: mcq
    prompt: "In Flask, request.get_json() returns:"
    options: ["The raw bytes", "The parsed JSON body as Python objects", "Query parameters", "Headers"]
    answer: 1
    explanation: "Use silent=True to return None instead of raising on bad JSON."
  - kind: mcq
    prompt: "@app.route('/items/<int:item_id>') makes item_id:"
    options: ["A query parameter", "A path parameter converted to int", "A header", "A form field"]
    answer: 1
    explanation: "URL converters: int, float, path, uuid."
  - kind: mcq
    prompt: "Flask's standard deployment interface is:"
    options: ["ASGI", "WSGI", "CGI", "gRPC"]
    answer: 1
    explanation: "Served by gunicorn, uWSGI, waitress."
  - kind: mcq
    prompt: "Blueprints are used to:"
    options: ["Draw diagrams", "Group related routes into modular components", "Validate JSON", "Run background jobs"]
    answer: 1
    explanation: "e.g. an /api/v1 blueprint and an /admin blueprint."
---

## [overview] What is Flask?

**Flask** is a lightweight Python web framework ("micro-framework"): it gives you routing, request/response handling and a development server, and leaves everything else (database, validation, auth) to extensions or your own code.

```pysnippet
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.get("/health")
def health():
    return jsonify(status="ok")

@app.post("/predict")
def predict():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not text:
        return jsonify(error="'text' is required"), 400
    return jsonify(label="positive" if "good" in text.lower() else "negative")
```

Run with `flask --app app run --debug` during development.

## [why] Why this matters for AI engineers

- **Many existing ML services and internal tools** are Flask apps; you'll maintain and extend them.
- It's a quick way to build **demos and simple dashboards** (with HTML templates).
- Its explicitness makes it a good way to **understand web fundamentals** (requests, responses, routing, status codes).
- Knowing both Flask and FastAPI lets you choose the right tool and migrate when needed.

## [intuition] The intuition

Flask is a small, well-made toolkit rather than a full workshop. You get a hammer and screwdriver (routes and requests) that work beautifully; if you want a power drill (validation, ORM, auth), you pick an extension. Great flexibility, a bit more assembly.

## [technical] How it works

### Routes and methods

```pysnippet
@app.route("/models/<model_id>", methods=["GET"])
def get_model(model_id): ...

@app.post("/models/<model_id>/predict")          # shorthand decorators: get, post, put, delete
def run(model_id): ...
```

URL converters: `<int:id>`, `<float:x>`, `<path:p>`, `<uuid:u>`.

### The request object

- `request.get_json(silent=True)` — parsed JSON body.
- `request.args.get("page", 1, type=int)` — query parameters.
- `request.form`, `request.files["image"]` — form data and uploads.
- `request.headers.get("X-API-Key")`.

### Responses

Return a dict (auto-JSON), `jsonify(...)`, a string, or a tuple `(body, status, headers)`. Use `abort(404)` or custom error handlers (`@app.errorhandler(404)`) for consistent errors.

### Validation

Flask doesn't validate inputs for you: check manually, or use pydantic / marshmallow inside the view, returning 400/422 with details.

### Application factory and blueprints

```pysnippet
from flask import Blueprint

api = Blueprint("api", __name__, url_prefix="/api/v1")

@api.post("/predict")
def predict(): ...

def create_app(config=None):
    app = Flask(__name__)
    app.config.update(config or {})
    app.extensions["model"] = load_model(app.config.get("MODEL_PATH"))   # load once
    app.register_blueprint(api)
    return app
```

Access the app in views with `current_app`; per-request data with `g`.

### Templates

`render_template("index.html", results=results)` renders Jinja2 HTML — handy for internal tools and demos.

### Deployment

Flask apps are **WSGI** applications. Serve with `gunicorn -w 4 -b 0.0.0.0:8000 "mlapp:create_app()"` (or `waitress` on Windows), in Docker, behind a load balancer. Async views exist (`async def`) but Flask still runs under WSGI; for heavy async workloads FastAPI/Quart (ASGI) fit better.

### Flask vs FastAPI

| | Flask | FastAPI |
|---|---|---|
| Interface | WSGI (sync) | ASGI (async-native) |
| Validation | manual / extensions | pydantic, automatic 422 |
| API docs | extensions | automatic OpenAPI `/docs` |
| Streaming / WebSockets | possible, less natural | built in |
| Templates, ecosystem | mature, extensive | API-focused |
| Best for | demos, server-rendered tools, legacy services | new ML/LLM APIs |

## [simple] A simple program to start with

A website connects each address with a function. Flask does this with `@app.get`.

```python
pages = {}

def home():
    return "Welcome!"

def about():
    return "We sell books."

pages["/"] = home
pages["/about"] = about

print(pages["/"]())
print(pages["/about"]())
```

```output
Welcome!
We sell books.
```

**What it does:** When somebody opens `/about`, the function `about` runs and its text goes to the browser. In Flask you write `@app.get("/about")` above the function.

## [example] Worked example: image classifier demo

1. `create_app()` loads a small image model once and registers a blueprint.
2. `GET /` renders an HTML upload form (Jinja2 template).
3. `POST /classify` reads `request.files["image"]`, checks the extension and size (≤ 5 MB), preprocesses with PIL, runs the model, and renders the top-3 labels with probabilities.
4. `POST /api/v1/classify` does the same but returns JSON for programmatic clients.
5. Tests use `app.test_client()` with a tiny test image; production runs `gunicorn -w 2 "demo:create_app()"` in Docker.

## [python] Programs for Flask

Flask is not available in the browser. To run these on your computer, first install it with `pip install flask`.

### The smallest website

```pysnippet
from flask import Flask

app = Flask(__name__)

@app.get("/")
def home():
    return "Hello from Flask!"

if __name__ == "__main__":
    app.run(debug=True)         # then open http://127.0.0.1:5000
```

The programs below use Flask's **test client**. It calls your app without starting a server, so you can see the replies straight away.

### Routes with a value in the address

```python
from flask import Flask

app = Flask(__name__)

@app.get("/")
def home():
    return "Welcome"

@app.get("/hello/<name>")
def hello(name):
    return f"Hello {name}"

client = app.test_client()
print(client.get("/").text)
print(client.get("/hello/Asha").text)
print(client.get("/nothing-here").status_code)
```

```output
Welcome
Hello Asha
404
```

`<name>` in the address becomes the input of the function. An address that does not exist gives 404.

### Return JSON

```python
from flask import Flask, jsonify, request

app = Flask(__name__)
products = [{"name": "pen", "price": 10}, {"name": "bag", "price": 750}]

@app.get("/products")
def list_products():
    limit = request.args.get("max_price", type=int)
    if limit is None:
        return jsonify(products)
    return jsonify([p for p in products if p["price"] <= limit])

client = app.test_client()
print(client.get("/products").get_json())
print(client.get("/products?max_price=100").get_json())
```

```output
[{'name': 'pen', 'price': 10}, {'name': 'bag', 'price': 750}]
[{'name': 'pen', 'price': 10}]
```

`request.args` holds the part after `?` in the address. With `max_price=100`, only the pen is left.

### Receive data and check it

```python
from flask import Flask, jsonify, request

app = Flask(__name__)

@app.post("/bmi")
def bmi():
    data = request.get_json(silent=True) or {}
    weight = data.get("weight")
    height = data.get("height")
    if not weight or not height:
        return jsonify(error="weight and height are required"), 400
    return jsonify(bmi=round(weight / height ** 2, 1))

client = app.test_client()

reply = client.post("/bmi", json={"weight": 60, "height": 1.65})
print(reply.status_code, reply.get_json())

reply = client.post("/bmi", json={"weight": 60})
print(reply.status_code, reply.get_json())
```

```output
200 {'bmi': 22.0}
400 {'error': 'weight and height are required'}
```

We read the data, check that both numbers are there, and only then calculate. If one is missing, the answer is 400.

### Show an HTML page

```python
from flask import Flask, render_template_string

app = Flask(__name__)
page = """<h1>Shopping list</h1>
<ul>{% for item in items %}<li>{{ item }}</li>{% endfor %}</ul>"""

@app.get("/list")
def shopping_list():
    return render_template_string(page, items=["milk", "bread"])

print(app.test_client().get("/list").text)
```

```output
<h1>Shopping list</h1>
<ul><li>milk</li><li>bread</li></ul>
```

In a real project, the HTML goes in a file inside the `templates` folder and you call `render_template("list.html", items=...)`.

## [mistakes] Common mistakes

- **Using the development server in production.**
- **No input validation** — Flask won't reject bad payloads for you.
- **Loading models per request** instead of once at app creation.
- **Global mutable state** shared across threads/workers without care.
- **Debug mode in production** (`debug=True` exposes an interactive debugger).
- **Returning 200 with an error payload** instead of 4xx/5xx codes.

## [summary] Key takeaways

- Flask is a minimal WSGI framework: routes, request/response, templates, extensions.
- Use `request.get_json`, `request.args`, `jsonify` and proper status codes; validate inputs yourself.
- Structure apps with an application factory and blueprints; load models once.
- Deploy with gunicorn/waitress; prefer FastAPI for new async, validated ML/LLM APIs.
