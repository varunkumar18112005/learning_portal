---
slug: json
summary: JSON is the universal format for APIs, configs, datasets and LLM structured outputs. Learn its types, Python's json module, JSON Lines, serialising tricky values, JSON Schema validation and robustly parsing JSON produced by language models.
difficulty: beginner
minutes: 30
prerequisites: [python-collections, file-handling]
visualizations: []
next: fastapi
tags: [json, jsonl, serialization, json schema, structured outputs, parsing, apis]
practice:
  - q: "json.dumps({'when': datetime.now()}) raises TypeError. Give two ways to fix it."
    solution: "Convert explicitly: {'when': datetime.now().isoformat()}; or pass a default handler: json.dumps(obj, default=lambda o: o.isoformat() if hasattr(o, 'isoformat') else str(o)). For NumPy values use .tolist() / float(x), or handle np.generic in the default function."
  - q: "An LLM returns: 'Sure! Here is the JSON:\\n```json\\n{\"name\": \"Ada\", \"age\": 36}\\n```'. Write code to extract and parse it."
    solution: "import json, re\nm = re.search(r'```(?:json)?\\s*(\\{.*?\\})\\s*```', text, re.S) or re.search(r'\\{.*\\}', text, re.S)\ndata = json.loads(m.group(1) if m.lastindex else m.group(0))\nThen validate the fields; better still, use the provider's structured-output/JSON mode or tool calling so parsing is guaranteed."
  - q: "Why is JSONL preferred over a single JSON array for large datasets?"
    solution: "Each line is an independent JSON object, so files can be streamed line by line with constant memory, appended to without rewriting, split and processed in parallel, and a corrupt line affects only one record. A single array must usually be loaded entirely and can't be appended to cheaply."
interview:
  - q: "How do you get reliable JSON out of an LLM?"
    a: "Prefer native structured outputs: JSON mode, schema-constrained decoding, or tool/function calling with a JSON Schema, which guarantee syntactically valid output matching the schema. Describe the schema and give an example in the prompt, validate the result with pydantic/JSON Schema, and on validation errors retry with the error message fed back (bounded retries). Keep schemas simple, use enums for categorical fields, and log failures for evaluation."
  - q: "What are JSON's limitations as a data format?"
    a: "No native types for dates, decimals, bytes, NaN/Infinity or tuples/sets; numbers are often parsed as floats (precision loss for big integers in JavaScript); no comments (configs often use YAML/TOML instead); verbose and slow for large numeric or tabular data compared with Parquet, Arrow or binary formats; and no schema unless you add JSON Schema."
quiz:
  - kind: mcq
    prompt: "Which is valid JSON?"
    options: ["{'a': 1}", "{\"a\": 1,}", "{\"a\": [1, 2, null]}", "{a: true}"]
    answer: 2
    explanation: "Double-quoted keys, no trailing commas, null (not None)."
  - kind: mcq
    prompt: "json.loads converts JSON null to Python:"
    options: ["0", "None", "''", "False"]
    answer: 1
    explanation: "true/false → True/False; null → None."
  - kind: mcq
    prompt: "json.dump(obj, f) differs from json.dumps(obj) because it:"
    options: ["Is faster", "Writes to a file object instead of returning a string", "Validates the data", "Pretty-prints"]
    answer: 1
    explanation: "load/loads mirror the same distinction."
  - kind: mcq
    prompt: "A Python tuple (1, 2) becomes, after json.dumps then json.loads:"
    options: ["(1, 2)", "[1, 2]", "{1, 2}", "An error"]
    answer: 1
    explanation: "JSON only has arrays."
---

## [overview] What is JSON?

**JSON** (JavaScript Object Notation) is a lightweight, human-readable text format for structured data:

```json
{
  "model": "classifier-v3",
  "threshold": 0.72,
  "labels": ["spam", "ham"],
  "active": true,
  "notes": null,
  "metrics": {"precision": 0.91, "recall": 0.87}
}
```

Six types:

| JSON | Python |
|---|---|
| object `{}` | `dict` (keys must be strings) |
| array `[]` | `list` |
| string `"..."` | `str` (double quotes only) |
| number | `int` / `float` |
| `true` / `false` | `True` / `False` |
| `null` | `None` |

No comments, no trailing commas, no single quotes.

## [why] Why this matters for AI engineers

- **APIs speak JSON**: every LLM request and response, tool call and webhook.
- **Structured LLM outputs**: extraction, classification and agents depend on the model producing valid JSON matching a schema.
- **Datasets**: fine-tuning data, evaluation sets and logs are JSON Lines.
- **Configs and metadata**: model cards, tokenizer configs, experiment parameters.
- **Tool definitions** for function calling are written in **JSON Schema**.

## [intuition] The intuition

JSON is the shipping container of data: a standard box shape every port (language, service) can load and unload. Inside you can nest boxes (objects) and lists of boxes (arrays), but only standard cargo types — no Python-specific objects, dates or NumPy arrays unless you repackage them first.

## [technical] How it works

### The json module

```pysnippet
import json
text = json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True)   # Python → JSON string
obj = json.loads(text)                                                 # JSON string → Python
with open("cfg.json", "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)                                        # to a file
with open("cfg.json", encoding="utf-8") as f:
    obj = json.load(f)                                                 # from a file
```

`ensure_ascii=False` keeps non-English text readable instead of `é` escapes.

### Serialising non-standard types

`datetime`, `Decimal`, `set`, NumPy numbers/arrays, dataclasses and pydantic models aren't JSON-serialisable by default:

```pysnippet
def to_jsonable(o):
    if hasattr(o, "isoformat"):
        return o.isoformat()
    if isinstance(o, set):
        return sorted(o)
    if hasattr(o, "tolist"):
        return o.tolist()        # NumPy arrays and scalars
    raise TypeError(f"not serialisable: {type(o)}")
json.dumps(obj, default=to_jsonable)
```

`dataclasses.asdict(x)` and pydantic's `model.model_dump_json()` handle their own types.

Beware: Python's `json` writes `NaN`/`Infinity`, which strict parsers reject; use `allow_nan=False` to catch them.

### JSON Lines (JSONL)

One JSON object per line — the standard for datasets and logs:

```text
{"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]}
{"messages": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]}
```

Stream it line by line; append new records; process in parallel.

### JSON Schema

A JSON document that describes valid JSON: types, required fields, enums, ranges, nested structures.

```json
{"type": "object",
 "properties": {"sentiment": {"enum": ["positive", "negative", "neutral"]},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
 "required": ["sentiment", "confidence"]}
```

Used for LLM tool definitions and structured outputs, API documentation (OpenAPI) and validation (`jsonschema` library, pydantic's `model_json_schema()`).

### Parsing LLM output robustly

1. Prefer structured-output / JSON mode / tool calling.
2. Otherwise extract the JSON block (strip code fences and chatter), then `json.loads`.
3. Validate against a schema; on failure, retry with the error message.
4. Never `eval()` model output.

### Performance and alternatives

`orjson` and `ujson` are much faster drop-in libraries. For big tabular/numeric data use Parquet/Arrow; for configs with comments, YAML or TOML.

## [simple] A simple program to start with

JSON is text that looks like a Python dictionary. Programs use it to send data to each other.

```python
import json

text = '{"name": "Asha", "age": 20}'      # this is text
person = json.loads(text)                 # now it is a dictionary

print(person["name"])
print(person["age"] + 1)
```

```output
Asha
21
```

**What it does:** `json.loads` turns the text into a dictionary, so you can take out single values. `json.dumps` does the opposite.

## [example] Worked example: extraction with validation

Task: extract `{"name": str, "email": str, "intent": "refund" | "question" | "complaint"}` from support emails.

1. Send the email with a tool definition whose parameters are that JSON Schema.
2. The model returns arguments: `{"name": "Ada", "email": "ada@example.com", "intent": "refund"}`.
3. `json.loads` → dict; validate: required keys present, `intent` in the enum, email contains `@`.
4. One response has `"intent": "billing"` → validation fails → re-ask: "intent must be one of refund, question, complaint". Second try succeeds.
5. Track the validation-failure rate as a quality metric for the prompt/model.

## [python] Programs for JSON

### Python to JSON and back

```python
import json

student = {"name": "Asha", "age": 20, "enrolled": True, "phone": None}

text = json.dumps(student)          # dictionary -> JSON text
print(text)
print(type(text))

back = json.loads(text)             # JSON text -> dictionary
print(back["name"], back["age"])
```

```output
{"name": "Asha", "age": 20, "enrolled": true, "phone": null}
<class 'str'>
Asha 20
```

JSON writes `true` and `null` where Python writes `True` and `None`.

### Print JSON neatly

```python
import json

order = {"id": 15, "items": ["pen", "bag"], "city": "Zürich"}
print(json.dumps(order, indent=2, ensure_ascii=False))
```

```output
{
  "id": 15,
  "items": [
    "pen",
    "bag"
  ],
  "city": "Zürich"
}
```

`ensure_ascii=False` keeps letters such as `ü` readable.

### Read nested JSON

Replies from web services often look like this:

```python
import json

reply = '''
{
  "city": "Chennai",
  "forecast": [
    {"day": "Mon", "high": 33},
    {"day": "Tue", "high": 31}
  ]
}
'''

data = json.loads(reply)
print(data["city"])
for day in data["forecast"]:
    print(day["day"], day["high"])
print(data.get("humidity", "not given"))
```

```output
Chennai
Mon 33
Tue 31
not given
```

### Save to a file and load it again

```python
import json

with open("cart.json", "w", encoding="utf-8") as file:
    json.dump({"pen": 2, "bag": 1}, file)

with open("cart.json", encoding="utf-8") as file:
    cart = json.load(file)

print(cart, "items:", sum(cart.values()))
```

```output
{'pen': 2, 'bag': 1} items: 3
```

`dump` and `load` work with files. `dumps` and `loads` work with text (the **s** means string).

First we write the cart to a file, and then we read it back.

### Handle broken JSON

```python
import json

for text in ['{"a": 1}', "{'a': 1}", '{"a": 1,}']:
    try:
        print(text, "->", json.loads(text))
    except json.JSONDecodeError:
        print(text, "-> not valid JSON")
```

```output
{"a": 1} -> {'a': 1}
{'a': 1} -> not valid JSON
{"a": 1,} -> not valid JSON
```

JSON needs double quotes and does not allow a comma after the last item.

### Save a type that JSON does not know

```python
import json
from datetime import date

event = {"title": "Exam", "day": date(2025, 3, 14)}

try:
    json.dumps(event)
except TypeError as error:
    print("Error:", error)

print(json.dumps(event, default=str))       # turn unknown types into text
```

```output
Error: Object of type date is not JSON serializable
{"title": "Exam", "day": "2025-03-14"}
```

JSON has no date type, so the first try fails. `default=str` tells Python to write such values as text.

### JSON Lines: one record per line

```python
import json

lines = '{"id": 1, "text": "good"}\n{"id": 2, "text": "bad"}'

for line in lines.splitlines():
    record = json.loads(line)
    print(record["id"], record["text"])
```

```output
1 good
2 bad
```

This format suits large data, because you can read one line at a time.

## [mistakes] Common mistakes

- **Single quotes, trailing commas, comments or `None`** in hand-written JSON.
- **Assuming tuples, sets, datetimes or NumPy types survive** a round trip.
- **Loading a multi-GB JSON array into memory** instead of streaming JSONL.
- **Trusting LLM JSON without validation**, or using `eval` to parse it.
- **Forgetting `ensure_ascii=False` and `encoding="utf-8"`**, mangling non-English text.
- **NaN values** in output that other systems reject.

## [summary] Key takeaways

- JSON has six types: object, array, string, number, boolean, null.
- `json.dumps/loads` work with strings; `json.dump/load` with files; convert non-standard types explicitly.
- JSONL (one object per line) is the format for datasets and logs.
- JSON Schema defines valid structures for tools, structured outputs and APIs; always validate model-generated JSON.
