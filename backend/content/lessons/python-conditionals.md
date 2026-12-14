---
slug: python-conditionals
summary: Conditionals let code choose what to do — if/elif/else, conditional expressions and structural pattern matching with match/case. Clean branching makes data validation, routing and model post-processing readable and correct.
difficulty: beginner
minutes: 25
prerequisites: [python-operators]
visualizations: []
next: python-loops
tags: [python, if, elif, else, match, conditional expression, guard clauses]
practice:
  - q: "Write a function that converts a probability p into a label: 'positive' if p ≥ 0.7, 'uncertain' if 0.3 < p < 0.7, otherwise 'negative'. Validate that p is in [0, 1]."
    solution: "def label(p):\n    if not 0 <= p <= 1:\n        raise ValueError(f'p must be in [0, 1], got {p}')\n    if p >= 0.7:\n        return 'positive'\n    elif p > 0.3:\n        return 'uncertain'\n    return 'negative'"
  - q: "Refactor deeply nested ifs into guard clauses: if user: if user.active: if user.has_quota: run()."
    solution: "def handle(user):\n    if not user:\n        return\n    if not user.active:\n        return\n    if not user.has_quota:\n        return\n    run()  — or a single condition: if user and user.active and user.has_quota: run()."
  - q: "Use match/case to handle tool-call messages shaped like {'tool': 'search', 'query': q} and {'tool': 'calc', 'expr': e}, with a fallback."
    solution: "match msg:\n    case {'tool': 'search', 'query': str(q)}:\n        return search(q)\n    case {'tool': 'calc', 'expr': str(e)}:\n        return calc(e)\n    case _:\n        raise ValueError(f'unknown message {msg}')"
interview:
  - q: "When would you use match/case instead of if/elif?"
    a: "match/case (Python 3.10+) is structural pattern matching: it shines when branching on the shape of data — dicts with certain keys, tuples of a certain length, class instances with attributes — and destructuring it at the same time, e.g. routing JSON messages, parsing commands or ASTs. For simple value comparisons or ranges, if/elif is clearer. Note match is not just a switch: bare names in patterns capture values rather than compare against variables."
  - q: "How do you avoid long if/elif chains that map keys to behaviour?"
    a: "Use a dictionary dispatch table mapping keys to functions or values (handlers = {'csv': read_csv, 'json': read_json}; handlers[fmt](path)), polymorphism (each class implements the behaviour), or match/case for structured data. These are easier to extend and test than ever-growing elif chains."
quiz:
  - kind: mcq
    prompt: "What does `x = 'big' if n > 100 else 'small'` do when n = 100?"
    options: ["x = 'big'", "x = 'small'", "SyntaxError", "x = None"]
    answer: 1
    explanation: "100 > 100 is False."
  - kind: mcq
    prompt: "How many branches of an if/elif/else chain run?"
    options: ["All true ones", "At most one", "Exactly two", "Only the else"]
    answer: 1
    explanation: "The first true condition wins; the rest are skipped."
  - kind: mcq
    prompt: "In `match cmd: case x: ...`, the bare name x:"
    options: ["Compares cmd to the variable x", "Captures cmd into x and always matches", "Is a syntax error", "Matches only None"]
    answer: 1
    explanation: "Bare names are capture patterns; use dotted names or literals for comparisons."
  - kind: mcq
    prompt: "Which is the idiomatic check that a list `items` is non-empty?"
    options: ["if len(items) > 0 == True:", "if items:", "if items != None:", "if items is True:"]
    answer: 1
    explanation: "Empty containers are falsy."
---

## [overview] What are conditionals?

**Conditionals** run different code depending on whether conditions are true.

```pysnippet
if score >= 0.9:
    grade = "A"
elif score >= 0.8:
    grade = "B"
else:
    grade = "C"
```

- Conditions are checked **top to bottom**; the **first** true branch runs and the rest are skipped.
- `elif` and `else` are optional.
- Python uses **indentation** (4 spaces) to define blocks.

Other forms:

- **Conditional expression**: `label = "spam" if p > 0.5 else "ham"`.
- **Structural pattern matching** (Python 3.10+): `match` / `case`.

## [why] Why this matters for AI engineers

- **Data validation**: reject bad inputs early (missing fields, out-of-range values).
- **Post-processing**: thresholds turn probabilities into decisions; confidence rules route uncertain cases to humans.
- **Routing in LLM apps**: dispatch tool calls, handle different message types, choose models based on input length.
- **Readable branching** keeps training scripts and services maintainable as options multiply.

## [intuition] The intuition

A conditional is a fork in the road with signposts checked in order. Put the most specific or most important checks first: in a grading scheme, check "≥ 90" before "≥ 80", or everyone above 80 would get a B.

Guard clauses are bouncers at the door: deal with the invalid cases first and leave the main logic unindented and easy to read.

## [technical] How it works

### Truthiness in conditions

Any object can be a condition. Falsy: `False`, `None`, `0`, `0.0`, empty strings and containers. Write `if items:` rather than `if len(items) > 0:`, and `if x is None:` for None checks — but be careful: `if not value:` treats `0` and `""` the same as `None`.

### Guard clauses (early return)

```pysnippet
def predict(text):
    if not text:
        raise ValueError("empty input")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
    return model(text)
```

Flatter than nested `if` blocks and easier to follow.

### Conditional expression

`value_if_true if condition else value_if_false` — good for short choices; avoid nesting them.

### Dictionary dispatch

```pysnippet
loaders = {"csv": load_csv, "json": load_json, "parquet": load_parquet}
loader = loaders.get(fmt)
if loader is None:
    raise ValueError(f"unsupported format: {fmt}")
data = loader(path)
```

### Structural pattern matching

```pysnippet
match event:
    case {"type": "token", "text": str(t)}:
        buffer.append(t)
    case {"type": "tool_call", "name": name, "args": dict(args)}:
        run_tool(name, args)
    case {"type": "done"}:
        finish()
    case [x, y]:                 # a two-element sequence
        point = (x, y)
    case Point(x=0, y=0):        # class pattern
        origin()
    case _:                      # wildcard fallback
        log_unknown(event)
```

Patterns can match literals, sequences, mappings, classes, alternatives (`case "a" | "b":`), and add **guards** (`case int(n) if n > 0:`). Bare names **capture**; to compare against a constant use a dotted name (`case Color.RED:`) or a literal.

### `any()` and `all()`

`if any(p > 0.9 for p in probs):` and `if all(isinstance(x, str) for x in batch):` express conditions over collections concisely.

## [example] Worked example: routing model predictions

A moderation model outputs a probability $p$ that a post is harmful.

```pysnippet
def route(p, user_is_trusted):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"invalid probability {p}")
    if p >= 0.95:
        return "auto_remove"
    if p >= 0.6:
        return "human_review" if not user_is_trusted else "allow_with_flag"
    return "allow"
```

- $p = 0.97$ → auto_remove (checked first).
- $p = 0.7$, untrusted → human_review; trusted → allow_with_flag.
- $p = 0.2$ → allow.

Ordering matters: if the 0.6 check came first, nothing would ever reach auto_remove.

## [python] In code

```python
def route(p, trusted=False):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"invalid probability {p}")
    if p >= 0.95:
        return "auto_remove"
    if p >= 0.6:
        return "allow_with_flag" if trusted else "human_review"
    return "allow"

for p, t in [(0.97, False), (0.7, False), (0.7, True), (0.2, False)]:
    print(f"p={p}, trusted={t} -> {route(p, t)}")
try:
    route(1.3)
except ValueError as e:
    print("error:", e)

# Dictionary dispatch
def to_upper(s): return s.upper()
def reverse(s): return s[::-1]
ops = {"upper": to_upper, "reverse": reverse}
for op in ("upper", "reverse", "shout"):
    fn = ops.get(op)
    print(op, "->", fn("hello") if fn else f"unsupported op '{op}'")

# Structural pattern matching on LLM-style events
def handle(event):
    match event:
        case {"type": "token", "text": str(t)}:
            return f"append {t!r}"
        case {"type": "tool_call", "name": str(name), "args": dict(args)}:
            return f"call {name} with {args}"
        case {"type": "done"}:
            return "finish"
        case [x, y]:
            return f"point ({x}, {y})"
        case int(n) if n < 0:
            return "negative number"
        case _:
            return "unknown event"

events = [{"type": "token", "text": "Hi"}, {"type": "tool_call", "name": "search", "args": {"q": "llm"}},
          {"type": "done"}, (3, 4), -5, "???"]
for e in events:
    print(e, "->", handle(e))

# any / all
probs = [0.2, 0.95, 0.4]
print("any confident:", any(p > 0.9 for p in probs), " all valid:", all(0 <= p <= 1 for p in probs))
```

## [mistakes] Common mistakes

- **Wrong order of overlapping conditions** (broader check first hides specific ones).
- **`if x:` when 0 or `""` are valid values**; use `if x is not None:`.
- **Using `=` instead of `==`** (a SyntaxError in `if`, but easy to write in expressions with `:=`).
- **Deep nesting** instead of guard clauses.
- **Bare names in `case` patterns** expecting comparison with a variable.
- **Forgetting a fallback branch** (`else` / `case _`) for unexpected inputs.

## [summary] Key takeaways

- `if`/`elif`/`else` runs the first true branch; order checks from most to least specific.
- Use truthiness idiomatically, but explicitly check `is None` when falsy values are valid.
- Guard clauses and dictionary dispatch keep logic flat and extensible.
- `match`/`case` destructures structured data (dicts, sequences, classes) cleanly.
