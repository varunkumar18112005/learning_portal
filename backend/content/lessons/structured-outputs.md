---
slug: structured-outputs
summary: Structured outputs make LLMs return machine-readable data, such as JSON that matches a schema, that your code can trust. Learn the options (prompting with examples, JSON mode, schema-enforced structured output, tool calls as schemas, constrained decoding with grammars and finite-state machines), schema design, validation and repair loops, Pydantic and Zod models, and extraction patterns. Constrained decoding is implemented from scratch to show why it guarantees validity.
difficulty: intermediate
minutes: 40
prerequisites: [prompt-engineering, function-calling]
visualizations: []
next: llm-evaluation
tags: [structured outputs, json schema, json mode, constrained decoding, grammar, pydantic, extraction, validation, outlines, guided decoding]
practice:
  - q: "What is the difference between JSON mode and schema-enforced structured outputs?"
    solution: "JSON mode only guarantees syntactically valid JSON — keys, types and required fields may still be wrong. Schema-enforced structured outputs (constrained decoding against a JSON Schema) guarantee the output parses and matches the schema: required properties are present, enums are respected, types are correct. Semantic correctness (are the extracted values right?) still needs validation and evaluation."
  - q: "You extract invoice fields and the model sometimes invents a due date when none exists. How should the schema and prompt handle this?"
    solution: "Make the field nullable ('due_date': string in ISO format, or null) and instruct: 'If the document does not state a due date, return null — do not infer one.' Optionally add a 'source_quote' field per value to force grounding, plus validation (date format, due date ≥ invoice date). Evaluate on documents without due dates."
interview:
  - q: "How does constrained (guided) decoding work, and what are its pitfalls?"
    a: "At each decoding step, the runtime knows which tokens can legally continue the output under a grammar (JSON Schema compiled to a regex/FSM or a context-free grammar). It masks the logits of all other tokens (sets them to −∞) before sampling, so every generated string is valid by construction. Implementations (Outlines, XGrammar, llguidance, provider structured-output modes) precompute token masks per FSM state for speed. Pitfalls: tokenisation mismatches (tokens spanning grammar boundaries) need careful handling; forcing structure can lower quality if the model 'wanted' to say something else — e.g. forcing an answer field before reasoning removes chain-of-thought (put a reasoning field first, or reason before the structured call); very complex schemas (deep recursion, huge enums) can slow compilation; and validity ≠ correctness, so values still need semantic checks."
quiz:
  - kind: mcq
    prompt: "Constrained decoding guarantees schema validity by:"
    options: ["Retrying until valid", "Masking tokens that would violate the grammar at each step", "Using temperature 0", "Fine-tuning"]
    answer: 1
    explanation: "Invalid continuations get zero probability."
  - kind: mcq
    prompt: "To reduce invented values in extraction, make missing fields:"
    options: ["Required strings", "Nullable with an explicit instruction to return null", "Removed from the schema", "Random"]
    answer: 1
    explanation: "Give the model a valid way to say 'not present'."
  - kind: mcq
    prompt: "Schema-valid output can still be:"
    options: ["Unparseable", "Semantically wrong", "Missing required keys", "Wrong types"]
    answer: 1
    explanation: "Validate values and evaluate accuracy."
---

## [overview] What are structured outputs?

Applications need data, not prose. **Structured outputs** constrain an LLM to produce output in a defined format — usually **JSON matching a JSON Schema**.

| Approach | Guarantee | Notes |
|---|---|---|
| Prompt + examples | none | parse and validate; retry on failure |
| JSON mode | valid JSON syntax | schema not enforced |
| **Structured outputs (schema)** | valid JSON matching the schema | provider feature or local constrained decoding |
| Tool call as schema | arguments match tool schema | common pattern for extraction |
| Grammar-constrained decoding | any regex/CFG | Outlines, XGrammar, llama.cpp GBNF, vLLM guided decoding |

## [why] Why this matters for AI engineers

- Structured outputs connect LLMs to **databases, APIs, UIs and workflows** — extraction, classification, routing, form filling, agent actions.
- Unvalidated free-text parsing is a leading cause of **production failures**.
- Schema design strongly affects **accuracy** (field names, descriptions, nullability, order).

## [intuition] The intuition

Asking for JSON in a prompt is like asking someone to fill in a form by writing on blank paper — usually fine, sometimes a mess. Constrained decoding hands them the actual form with boxes and drop-down menus: they can only write valid entries. You still need to check that what they wrote is *true*.

## [technical] How it works

### Schema design tips

- Descriptive field names and `description`s (they're part of the prompt).
- `enum`s for categories; `null` allowed when information may be absent.
- Put a `reasoning` field **before** answer fields if you want thought before commitment.
- Keep nesting shallow; split huge extractions into steps.
- Include provenance (`source_quote`, page number) for verifiability.

### Validation and repair

Parse → validate types/required/enums → semantic checks (ranges, dates, cross-field rules) → on failure, retry with the error message (bounded) or route to a fallback/human.

```pysnippet
from pydantic import BaseModel, Field
from typing import Literal, Optional
import anthropic
class Invoice(BaseModel):
    vendor: str
    total: float = Field(description="Grand total including tax")
    currency: Literal["USD", "EUR", "GBP", "INR"]
    due_date: Optional[str] = Field(None, description="ISO date; null if not stated")
client = anthropic.Anthropic()
resp = client.messages.parse(model="claude-sonnet-5-5", max_tokens=1024, output_format=Invoice,
                             messages=[{"role": "user", "content": f"Extract the invoice fields:\n<doc>{text}</doc>"}])
invoice: Invoice = resp.parsed_output
# Local models: vLLM guided decoding  ->  extra_body={"guided_json": Invoice.model_json_schema()}
```

## [simple] A simple program to start with

Ask the model for JSON, so your program can use the answer.

```python
import json

answer = '{"name": "Asha", "age": 20}'      # the text from the model

person = json.loads(answer)
if isinstance(person["age"], int):
    print(person["name"], "will be", person["age"] + 1, "next year")
else:
    print("The age is not a number, ask again")
```

```output
Asha will be 21 next year
```

**What it does:** `json.loads` changes the text into a dictionary. We check it before we use it, because a model can make mistakes.

## [example] Worked example: masking one step

Schema: `{"sentiment": "positive" | "negative" | "neutral"}`. After generating `{"sentiment": "`, the only legal next characters are `p`, `n` (for negative/neutral). If the model's probabilities are p: 0.2, n: 0.1, `}`: 0.4, `x`: 0.3, masking leaves p: 0.2, n: 0.1 → renormalised p: 0.667, n: 0.333. After `ne`, the legal characters are `g` and `u` — the grammar tracks every prefix.

## [python_full] Full program (longer)

```python
import json, re
import numpy as np

rng = np.random.default_rng(0)

# 1) Constrained decoding from scratch: a character-level 'model' with random preferences
#    (it stands in for an LLM's next-token logits; the constraint logic is the real thing)
SENTIMENTS, CHARS = ["positive", "negative", "neutral"], sorted(set('{}":, abcdefghijklmnopqrstuvwxyz0123456789'))
valid_outputs = [json.dumps({"sentiment": s, "confidence": d}) for s in SENTIMENTS for d in range(1, 10)]   # the schema's language

def allowed_next(prefix):
    """Characters that keep the prefix on the path to some valid output (a trie over the schema's language)."""
    return {o[len(prefix)] for o in valid_outputs if o.startswith(prefix) and len(o) > len(prefix)}
def decode(constrained, max_len=60):
    out = ""
    while len(out) < max_len:
        if constrained and out in valid_outputs:
            break
        logits = rng.normal(size=len(CHARS)) * 2
        if constrained:
            ok = allowed_next(out)
            logits = np.where([c in ok for c in CHARS], logits, -np.inf)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out += CHARS[rng.choice(len(CHARS), p=p)]
        if not constrained and out.endswith("}"):
            break
    return out
def is_valid(s):
    try:
        d = json.loads(s)
    except json.JSONDecodeError:
        return False
    return set(d) == {"sentiment", "confidence"} and d["sentiment"] in SENTIMENTS and isinstance(d["confidence"], int) and 1 <= d["confidence"] <= 9
for mode in [False, True]:
    samples = [decode(mode) for _ in range(200)]
    print(f"{'constrained' if mode else 'unconstrained':13s}: {np.mean([is_valid(s) for s in samples]):.0%} valid, e.g. {samples[0]!r}")
print("allowed after '{\"sentiment\": \"ne':", sorted(allowed_next('{"sentiment": "ne')))

# Worked example: masking and renormalising one step
probs = {"p": 0.2, "n": 0.1, "}": 0.4, "x": 0.3}
legal = allowed_next('{"sentiment": "')
kept = {c: v for c, v in probs.items() if c in legal}
total = sum(kept.values())
print("renormalised:", {c: round(v / total, 3) for c, v in kept.items()})

# 2) Validate + repair loop for prompt-only JSON (outputs below are typical model replies, written by hand)
SCHEMA = {"vendor": str, "total": (int, float), "currency": {"USD", "EUR", "GBP", "INR"}, "due_date": (str, type(None))}
def validate(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, ["no JSON object found"]
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, [f"invalid JSON: {e.msg}"]
    errors = [f"missing '{k}'" for k in SCHEMA if k not in data]
    for k, rule in SCHEMA.items():
        if k in data:
            if isinstance(rule, set) and data[k] not in rule:
                errors.append(f"'{k}' must be one of {sorted(rule)}")
            elif not isinstance(rule, set) and not isinstance(data[k], rule):
                errors.append(f"'{k}' has wrong type")
    if isinstance(data.get("due_date"), str) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["due_date"]):
        errors.append("'due_date' must be YYYY-MM-DD or null")
    return (data if not errors else None), errors
replies = ['Here is the data: {"vendor": "Acme", "total": 120.5, "currency": "USD", "due_date": null}',
           '{"vendor": "Acme", "total": "120.50", "currency": "dollars"}',
           '{"vendor": "Acme", "total": 120.5, "currency": "USD", "due_date": "next Friday"}',
           "{'vendor': 'Acme'}"]
for r in replies:
    data, errors = validate(r)
    print(f"\n{r[:60]!r}\n  -> {'OK ' + str(data) if data else 'retry with feedback: ' + '; '.join(errors)}")
```

## [mistakes] Common mistakes

- **Relying on prompt-only JSON** in production without validation and retries.
- **Required fields for information that may not exist** → invented values.
- **Answer fields before reasoning** when the task needs thought.
- **Overly complex schemas** (deep nesting, dozens of optional fields) that confuse the model.
- **Treating schema validity as correctness** — evaluate extraction accuracy separately.
- **Silent coercion** (e.g. "120.50" → 120) that hides errors; log repairs.

## [summary] Key takeaways

- Use schema-enforced structured outputs or tool schemas instead of free-text parsing.
- Constrained decoding masks invalid tokens, guaranteeing syntax and schema compliance.
- Design schemas carefully: descriptions, enums, nullability, reasoning-first, provenance.
- Always validate semantics and measure extraction accuracy on an eval set.
