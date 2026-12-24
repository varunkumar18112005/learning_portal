---
slug: function-calling
summary: Function calling (tool use) lets an LLM request actions — search, database queries, calculations, API calls — by emitting structured calls that your code executes and returns results for. Learn the tool-use loop, writing tool schemas and descriptions, validating arguments, parallel and sequential calls, error handling, tool choice, security (least privilege, confirmations, injection via tool results), and building the application side of a tool runtime.
difficulty: intermediate
minutes: 45
prerequisites: [prompt-engineering]
visualizations: [agent-workflow]
next: structured-outputs
tags: [function calling, tool use, tool calling, json schema, tool loop, parallel tool calls, agents, api integration, tool security]
practice:
  - q: "Who executes the function in LLM function calling — the model or your application?"
    solution: "Your application. The model only outputs a structured request (tool name + JSON arguments). Your code validates the arguments, runs the function (with permissions and safeguards), and sends the result back as a tool-result message; the model then continues, possibly calling more tools or answering."
  - q: "A model keeps calling get_weather with city='NYC' but your API needs 'New York, US'. What do you change?"
    solution: "Improve the tool schema and description: say exactly what format is expected (e.g. 'City and ISO country code, like \"New York, US\"'), add an example, and possibly an enum or pattern. Also return a helpful error message from the tool when the city isn't found ('City not found; use format \"City, CC\"') so the model can self-correct on the next turn. Optionally normalise common aliases in your code."
  - q: "Name three security controls for an LLM with a send_email tool."
    solution: "(1) Human confirmation before sending (or restricted recipients/domains). (2) Least privilege: the tool can only send from a specific account, rate-limited, no attachments from arbitrary paths. (3) Treat tool inputs derived from untrusted content (web pages, emails) as potentially injected: validate recipients, log all calls, and block exfiltration patterns. Also audit logs and per-user authorisation."
interview:
  - q: "Design the tool layer for an LLM assistant that can look up orders and issue refunds."
    a: "Define narrow tools with JSON schemas: get_order(order_id), list_orders(customer_id, status?), issue_refund(order_id, amount, reason). Descriptions specify formats, when to use each and limits. The runtime authenticates the end user and injects customer_id server-side (never trust the model for identity), validates arguments against schemas and business rules (refund ≤ order total, within policy), and requires confirmation or human approval above thresholds. Tools are idempotent where possible (idempotency keys for refunds), with timeouts, retries and structured error messages the model can act on. Log every call and result for audit, cap iterations and tool calls per turn, and treat tool outputs as data — escape or delimit them to resist injection. Evaluate with scenario tests (correct tool choice, argument accuracy, refusals of out-of-policy requests)."
quiz:
  - kind: mcq
    prompt: "In function calling, the model outputs:"
    options: ["Executed results", "A tool name and arguments for your code to run", "Python bytecode", "Database rows"]
    answer: 1
    explanation: "Your app executes."
  - kind: mcq
    prompt: "The most important factor for correct tool selection is:"
    options: ["Tool count", "Clear tool names, descriptions and parameter schemas", "Temperature 1", "Long system prompts"]
    answer: 1
    explanation: "Descriptions are prompts."
  - kind: mcq
    prompt: "When a tool fails, you should:"
    options: ["Crash the app", "Return a clear error result so the model can retry or explain", "Hide it silently", "Restart the conversation"]
    answer: 1
    explanation: "is_error tool results."
---

## [overview] What is function calling?

**Function calling / tool use** gives an LLM a list of tools (name, description, JSON-Schema parameters). The model decides when to call one and emits a structured request; **your application executes it** and returns the result.

The loop:

1. Send user message + tool definitions.
2. Model responds with text and/or **tool-use blocks** `{name, input}` (stop reason: tool use).
3. Your code validates and executes each call.
4. Send **tool results** back (with matching IDs).
5. Repeat until the model answers without requesting tools.

| Concept | Meaning |
|---|---|
| tool choice | auto / any (must call one) / specific tool / none |
| parallel calls | several tool calls in one turn (independent lookups) |
| sequential calls | result of one informs the next |
| server tools | provider-executed tools (web search, code execution) |
| MCP | a standard protocol to expose tools from external servers |

## [why] Why this matters for AI engineers

- Tools turn LLMs from text generators into **systems that act**: query databases, call APIs, run code, retrieve documents — the basis of agents.
- Tools fix weaknesses: **exact maths, fresh data, private data, side effects**.
- Most production bugs and security risks in LLM apps live in the **tool layer**: bad schemas, missing validation, over-privileged actions.

## [intuition] The intuition

The LLM is a smart dispatcher who can't touch anything directly. You hand it a menu of buttons with clear labels ("get order status — needs order ID like ORD-123"). It decides which button to press and fills in the form; your system presses the button, checks it's allowed, and reports back what happened.

## [technical] How it works

### Good tool definitions

- **Names**: verb_noun, specific (`search_orders` not `do_stuff`).
- **Descriptions**: what it does, when to use it, when *not* to, formats, limits, examples.
- **Schemas**: types, enums, required fields, patterns, defaults; fewer optional knobs.
- **Results**: concise, relevant fields; structured errors with guidance.

### Runtime responsibilities

Validation, authorisation (inject identity server-side), timeouts and retries, idempotency, iteration caps, logging/tracing, confirmation for side effects, output size limits, and treating results as untrusted data.

```pysnippet
import anthropic, json
client = anthropic.Anthropic()
tools = [{"name": "get_order", "description": "Look up an order by ID (format ORD-123). Returns status and total.",
          "input_schema": {"type": "object", "properties": {"order_id": {"type": "string", "pattern": "^ORD-\\d+$"}},
                           "required": ["order_id"]}}]
messages = [{"role": "user", "content": "Where is order ORD-42?"}]
while True:
    resp = client.messages.create(model="claude-sonnet-5-5", max_tokens=1024, tools=tools, messages=messages)
    messages.append({"role": "assistant", "content": resp.content})
    if resp.stop_reason != "tool_use":
        break
    results = [{"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(run_tool(b.name, b.input))}
               for b in resp.content if b.type == "tool_use"]
    messages.append({"role": "user", "content": results})
print(resp.content[0].text)
```

## [simple] A simple program to start with

The model does not run code itself. It asks for a function, and your program runs it.

```python
def get_weather(city):
    return {"Chennai": "hot", "Oslo": "cold"}[city]

tools = {"get_weather": get_weather}

# what the model sends back for "What is the weather in Oslo?"
request = {"name": "get_weather", "input": {"city": "Oslo"}}

function = tools[request["name"]]
result = function(**request["input"])
print("Result:", result)
```

```output
Result: cold
```

**What it does:** The model answers with the name of a tool and its input. Your program finds that function, runs it and gives the result back to the model.

## [example] Worked example: a two-step tool sequence

User: "Refund the shipping fee on my last order."

1. Model → `list_orders({"status": "delivered", "limit": 1})` (customer ID injected by the server).
2. Result → `[{"order_id": "ORD-981", "shipping_fee": 4.99}]`.
3. Model → `issue_refund({"order_id": "ORD-981", "amount": 4.99, "reason": "shipping fee"})`.
4. Runtime checks the policy (amount ≤ fee, refunds allowed) → asks the user to confirm → executes → result `{"refund_id": "RF-77", "status": "done"}`.
5. Model: "Done — I've refunded $4.99 shipping on order ORD-981 (refund RF-77)."

## [python_full] Full program (longer)

```python
import inspect, json, re
from typing import Literal, get_args, get_origin

# A small tool runtime: schemas generated from Python signatures + docstrings, validation, dispatch, errors
TOOLS = {}
PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean"}
def tool(fn):
    sig = inspect.signature(fn)
    props, required = {}, []
    for name, p in sig.parameters.items():
        ann = p.annotation
        if get_origin(ann) is Literal:
            props[name] = {"type": "string", "enum": list(get_args(ann))}
        else:
            props[name] = {"type": PY_TO_JSON[ann]}
        if p.default is inspect.Parameter.empty:
            required.append(name)
        else:
            props[name]["default"] = p.default
    TOOLS[fn.__name__] = {"fn": fn, "schema": {"name": fn.__name__, "description": inspect.getdoc(fn),
                          "input_schema": {"type": "object", "properties": props, "required": required}}}
    return fn

ORDERS = {"ORD-981": {"status": "delivered", "total": 54.99, "shipping_fee": 4.99}, "ORD-982": {"status": "shipped", "total": 20.0, "shipping_fee": 0.0}}
@tool
def get_order(order_id: str) -> dict:
    """Look up one order by ID (format ORD-<digits>). Returns status, total and shipping fee."""
    if not re.fullmatch(r"ORD-\d+", order_id):
        raise ValueError("order_id must look like ORD-123")
    if order_id not in ORDERS:
        raise KeyError(f"no order {order_id}; ask the user to check the ID")
    return ORDERS[order_id]
@tool
def issue_refund(order_id: str, amount: float, reason: Literal["shipping fee", "damaged", "late"]) -> dict:
    """Refund part of an order. Amount must not exceed the order total. Requires user confirmation."""
    order = get_order(order_id)
    if amount > order["total"]:
        raise ValueError(f"amount {amount} exceeds order total {order['total']}")
    return {"refund_id": "RF-77", "order_id": order_id, "amount": amount, "status": "pending_confirmation"}

def validate(schema, args):
    props, errors = schema["input_schema"]["properties"], []
    for r in schema["input_schema"]["required"]:
        if r not in args:
            errors.append(f"missing required '{r}'")
    for k, v in args.items():
        if k not in props:
            errors.append(f"unknown argument '{k}'")
            continue
        expected = props[k]["type"]
        ok = {"string": isinstance(v, str), "integer": isinstance(v, int), "number": isinstance(v, (int, float)), "boolean": isinstance(v, bool)}[expected]
        if not ok:
            errors.append(f"'{k}' should be {expected}")
        if "enum" in props[k] and v not in props[k]["enum"]:
            errors.append(f"'{k}' must be one of {props[k]['enum']}")
    return errors

def run_tool_call(call):
    if call["name"] not in TOOLS:
        return {"is_error": True, "content": f"unknown tool {call['name']}"}
    entry = TOOLS[call["name"]]
    errors = validate(entry["schema"], call["input"])
    if errors:
        return {"is_error": True, "content": "; ".join(errors)}
    try:
        return {"is_error": False, "content": json.dumps(entry["fn"](**call["input"]))}
    except Exception as e:                                             # errors go back to the model, not a crash
        return {"is_error": True, "content": str(e)}

print("tool definitions sent to the model:")
for t in TOOLS.values():
    print(" ", json.dumps(t["schema"])[:150], "...")

# Example tool-use blocks of the kind a model emits (written by hand here; a real model produces them)
calls = [
    {"name": "get_order", "input": {"order_id": "ORD-981"}},
    {"name": "get_order", "input": {"order_id": "981"}},
    {"name": "issue_refund", "input": {"order_id": "ORD-981", "amount": 4.99, "reason": "shipping fee"}},
    {"name": "issue_refund", "input": {"order_id": "ORD-981", "amount": 500, "reason": "shipping fee"}},
    {"name": "issue_refund", "input": {"order_id": "ORD-981", "amount": "4.99", "reason": "because"}},
    {"name": "delete_account", "input": {}},
]
print("\nexecuting tool calls:")
for c in calls:
    print(f"  {c['name']}({c['input']}) -> {run_tool_call(c)}")
```

## [mistakes] Common mistakes

- **Vague tool descriptions** → wrong tool choice or malformed arguments.
- **Trusting model-supplied identity or permissions** (user IDs, roles) — inject them server-side.
- **No validation** of arguments against schemas and business rules.
- **Throwing exceptions instead of returning error results** the model can recover from.
- **Too many overlapping tools** — consolidate; or use tool search for large tool sets.
- **Side-effecting tools without confirmation or idempotency**.
- **Returning huge raw payloads** that flood the context.

## [summary] Key takeaways

- The model proposes tool calls; your application validates, authorises and executes them.
- Clear names, descriptions and JSON schemas drive correct tool use; errors should be informative results.
- Support parallel and sequential calls, cap iterations, log everything.
- Secure the tool layer: least privilege, server-side identity, confirmations, and treating tool output as untrusted.
