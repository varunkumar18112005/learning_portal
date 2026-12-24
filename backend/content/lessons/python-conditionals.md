---
slug: python-conditionals
summary: "Conditions let a program choose what to do. Learn if, elif, else and match with programs for grades, ticket prices and logins."
difficulty: beginner
minutes: 25
prerequisites: [python-operators]
visualizations: []
next: python-loops
tags: [python, if, elif, else, match, conditional expression, guard clauses]
practice:
  - q: "Write code that prints 'cold' below 15 degrees, 'pleasant' from 15 to 28, and 'hot' above 28."
    solution: "if t < 15:\n    print('cold')\nelif t <= 28:\n    print('pleasant')\nelse:\n    print('hot')"
  - q: "Refactor deeply nested ifs into guard clauses: if user: if user.active: if user.has_quota: run()."
    solution: "def handle(user):\n    if not user:\n        return\n    if not user.active:\n        return\n    if not user.has_quota:\n        return\n    run()  — or a single condition: if user and user.active and user.has_quota: run()."
  - q: "Use match to print the number of days in a month: 'feb' has 28, 'apr', 'jun', 'sep' and 'nov' have 30, and the others have 31."
    solution: "match month:\n    case 'feb':\n        print(28)\n    case 'apr' | 'jun' | 'sep' | 'nov':\n        print(30)\n    case _:\n        print(31)"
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

A **conditional** lets your program make a decision: *if* something is true, do this; *otherwise*, do that.

```pysnippet
marks = 72

if marks >= 80:
    print("Grade A")
elif marks >= 60:
    print("Grade B")
else:
    print("Grade C")
```

- `if` checks the first condition.
- `elif` ("else if") checks another one, only if the ones above were false.
- `else` runs when none of them were true.

Python checks from top to bottom and runs only the **first** part that is true. Here 72 is not 80 or more, but it is 60 or more, so it prints `Grade B`. The indented lines belong to the condition above them.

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

## [example] Worked example: marks to grade

```python
marks = 78

if marks >= 90:
    grade = "A"
elif marks >= 75:
    grade = "B"
elif marks >= 40:
    grade = "C"
else:
    grade = "Fail"

print("Marks:", marks, "Grade:", grade)
```

```output
Marks: 78 Grade: B
```

Python checks from the top and stops at the **first** true condition. `78 >= 90` is false, `78 >= 75` is true, so the grade is B and the rest is skipped.

Order matters: if `marks >= 40` came first, nobody could ever get an A or a B.

## [python] Programs for making decisions

### if and else: even or odd

```python
number = 7

if number % 2 == 0:
    print(number, "is even")
else:
    print(number, "is odd")
```

```output
7 is odd
```

`number % 2` is the remainder after dividing by 2. An even number leaves 0. 7 leaves 1, so the `else` part runs.

### Combine conditions: ticket price

```python
age = 65
is_weekend = False

if age < 5:
    price = 0
elif age >= 60 and not is_weekend:
    price = 50
else:
    price = 100

print("Ticket price:", price)
```

```output
Ticket price: 50
```

The person is 65 and it is not a weekend, so both parts of the `elif` are true and the price is 50.

### An if inside another if: login check

```python
username = "asha"
password_ok = False

if username == "asha":
    if password_ok:
        print("Welcome!")
    else:
        print("Wrong password")
else:
    print("Unknown user")
```

```output
Wrong password
```

The first `if` checks the name. Only when the name is right does the second `if` check the password.

### Check that a value is valid

```python
score = 130

if 0 <= score <= 100:
    print("Score saved")
else:
    print("Error: score must be from 0 to 100, got", score)
```

```output
Error: score must be from 0 to 100, got 130
```

`0 <= score <= 100` asks if the score is between 0 and 100. 130 is not, so we see the error message.

### A one-line if

Use this only when the choice is short.

```python
temperature = 34
advice = "carry water" if temperature > 30 else "carry a jacket"
print(advice)
```

```output
carry water
```

Read it as: "carry water **if** it is over 30, **else** carry a jacket".

### Check for an empty value

```python
cart = []

if cart:
    print("Items in cart:", len(cart))
else:
    print("Your cart is empty")
```

```output
Your cart is empty
```

An empty list counts as false, so `if cart:` means "if there is something in the cart".

### match: pick one of several fixed choices

```python
day = "sat"

match day:
    case "sat" | "sun":
        print("Weekend")
    case "fri":
        print("Almost weekend")
    case _:
        print("Working day")
```

```output
Weekend
```

`case _` runs when nothing else matched, like `else`.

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
