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
    if hasattr(o, "isoformat"): return o.isoformat()
    if isinstance(o, set): return sorted(o)
    if hasattr(o, "tolist"): return o.tolist()        # NumPy arrays and scalars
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

## [example] Worked example: extraction with validation

Task: extract `{"name": str, "email": str, "intent": "refund" | "question" | "complaint"}` from support emails.

1. Send the email with a tool definition whose parameters are that JSON Schema.
2. The model returns arguments: `{"name": "Ada", "email": "ada@example.com", "intent": "refund"}`.
3. `json.loads` → dict; validate: required keys present, `intent` in the enum, email contains `@`.
4. One response has `"intent": "billing"` → validation fails → re-ask: "intent must be one of refund, question, complaint". Second try succeeds.
5. Track the validation-failure rate as a quality metric for the prompt/model.

## [python] In code

```python
import json, re
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import numpy as np

record = {"model": "classifier-v3", "threshold": 0.72, "labels": ["spam", "ham"], "active": True, "notes": None, "city": "Zürich"}
text = json.dumps(record, indent=2, ensure_ascii=False)
print(text)
back = json.loads(text)
print(back == record, type(back["notes"]))

# Non-standard types need converting
@dataclass
class Run:
    name: str
    started: datetime
    scores: np.ndarray
    tags: set

def to_jsonable(o):
    if hasattr(o, "isoformat"): return o.isoformat()
    if isinstance(o, set): return sorted(o)
    if hasattr(o, "tolist"): return o.tolist()
    raise TypeError(f"not serialisable: {type(o).__name__}")

run = Run("exp-42", datetime(2024, 5, 1, 12, 0, tzinfo=timezone.utc), np.array([0.81, 0.84]), {"bert", "lr-sweep"})
try:
    json.dumps(asdict(run))
except TypeError as e:
    print("TypeError:", e)
print(json.dumps(asdict(run), default=to_jsonable))
print("tuple round trip:", json.loads(json.dumps({"shape": (3, 4)})))

# JSONL: write and stream
lines = [json.dumps({"id": i, "text": t}, ensure_ascii=False) for i, t in enumerate(["héllo", "world"])]
jsonl = "\n".join(lines) + "\n"
print([json.loads(l)["text"] for l in jsonl.splitlines() if l.strip()])

# Robustly extract and validate JSON from an LLM reply
FENCE = "`" * 3                                         # a markdown code fence
reply = f'Sure! Here is the JSON:\n{FENCE}json\n{{"name": "Ada", "email": "ada@example.com", "intent": "billing"}}\n{FENCE}\nLet me know!'
SCHEMA = {"name": str, "email": str, "intent": {"refund", "question", "complaint"}}

def extract_json(text):
    m = re.search(r"`{3}(?:json)?\s*(\{.*?\})\s*`{3}", text, re.S) or re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object found")
    return json.loads(m.group(1) if m.lastindex else m.group(0))

def validate(obj):
    errors = []
    for key, rule in SCHEMA.items():
        if key not in obj:
            errors.append(f"missing '{key}'")
        elif isinstance(rule, set) and obj[key] not in rule:
            errors.append(f"'{key}' must be one of {sorted(rule)}, got {obj[key]!r}")
        elif isinstance(rule, type) and not isinstance(obj[key], rule):
            errors.append(f"'{key}' must be {rule.__name__}")
    return errors

data = extract_json(reply)
print("parsed:", data, "| errors:", validate(data))
fixed = dict(data, intent="refund")                     # what a retry with the error message might return
print("after retry:", validate(fixed) or "valid")

# Invalid JSON variants an LLM might produce
for bad in ["{'a': 1}", '{"a": 1,}', '{"a": NaN}']:
    try:
        json.loads(bad, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-standard constant {c}")))
        print(repr(bad), "parsed")
    except (json.JSONDecodeError, ValueError) as e:
        print(repr(bad), "->", type(e).__name__, str(e)[:45])
```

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
