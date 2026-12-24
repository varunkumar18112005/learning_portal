---
slug: type-hints
summary: Type hints document what types functions accept and return. Checked by mypy or pyright and enforced by pydantic, they catch bugs before runtime, power editor autocomplete, and define the schemas behind FastAPI endpoints and LLM tool calls.
difficulty: intermediate
minutes: 35
prerequisites: [python-functions, python-oop]
visualizations: []
next: async-python
tags: [python, type hints, typing, mypy, pydantic, dataclasses, generics, protocols]
practice:
  - q: "Add type hints: def top_k(scores, k=5): return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k] where scores maps document ids to floats."
    solution: "def top_k(scores: dict[str, float], k: int = 5) -> list[tuple[str, float]]: ..."
  - q: "A function returns a user record or None if not found. Write its signature and show how a type checker forces you to handle None."
    solution: "def find_user(user_id: int) -> User | None: ...\nuser = find_user(3)\nprint(user.name)  # checker error: 'None' has no attribute 'name'\nif user is not None:\n    print(user.name)  # OK: narrowed to User"
  - q: "Define a pydantic model for an LLM's structured output {answer: str, confidence: float between 0 and 1, sources: list of strings} and explain what happens with confidence=1.4."
    solution: "from pydantic import BaseModel, Field\nclass Answer(BaseModel):\n    answer: str\n    confidence: float = Field(ge=0, le=1)\n    sources: list[str] = []\nAnswer.model_validate({'answer': 'x', 'confidence': 1.4}) raises ValidationError explaining that confidence must be ≤ 1."
interview:
  - q: "Do type hints affect runtime behaviour in Python?"
    a: "No — the interpreter doesn't enforce them; they're stored in __annotations__ and otherwise ignored. Static checkers (mypy, pyright) analyse them before running, and editors use them for completion. Some libraries read them at runtime to act on them: pydantic validates/coerces data, FastAPI builds request parsing and OpenAPI docs, dataclasses generate __init__, and LLM tool frameworks build JSON schemas from signatures."
  - q: "What are Optional, Union, Literal, TypedDict and Protocol used for?"
    a: "Optional[X] (X | None) marks values that may be None. Union[A, B] (A | B) allows several types. Literal['train', 'val'] restricts to specific values. TypedDict types dicts with fixed keys (e.g. JSON payloads). Protocol describes structural interfaces (any object with these methods). Together they let you describe real data precisely so checkers catch mismatches."
quiz:
  - kind: mcq
    prompt: "def f(x: int) -> int: ...; f('a') at runtime:"
    options: ["Raises TypeError automatically", "Runs normally — hints are not enforced at runtime", "Converts 'a' to int", "Won't compile"]
    answer: 1
    explanation: "Only static checkers or validation libraries act on hints."
  - kind: mcq
    prompt: "In modern Python, list[int] | None means:"
    options: ["A list of ints or None", "A list containing ints and None", "An int or a list", "Syntax error"]
    answer: 0
    explanation: "PEP 604 union syntax (3.10+)."
  - kind: mcq
    prompt: "Which library validates data at runtime based on type hints?"
    options: ["mypy", "pydantic", "black", "pytest"]
    answer: 1
    explanation: "mypy is static; pydantic validates at runtime."
  - kind: mcq
    prompt: "Literal['adam', 'sgd'] as a parameter type means:"
    options: ["Any string", "Only the strings 'adam' or 'sgd'", "A list of two strings", "A constant"]
    answer: 1
    explanation: "Type checkers reject other values."
---

## [overview] What are type hints?

**Type hints** annotate the expected types of variables, parameters and return values:

```pysnippet
def accuracy(y_true: list[int], y_pred: list[int]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)

threshold: float = 0.5
```

Python **doesn't enforce** them at runtime. They are used by:

- **Static type checkers** (mypy, pyright) that find bugs before you run code.
- **Editors** for autocomplete, inline docs and refactoring.
- **Runtime libraries** that read them: pydantic (validation), FastAPI (request parsing, docs), dataclasses, and LLM tool frameworks (JSON schemas).

## [why] Why this matters for AI engineers

- **Data pipelines pass complex structures** (dicts of lists of arrays); hints make shapes and contents explicit.
- **FastAPI model-serving endpoints** derive validation and OpenAPI docs from type-hinted pydantic models.
- **Structured LLM outputs and tool calling**: pydantic models / typed functions become JSON schemas the model must follow, and responses are validated against them.
- **Large codebases** (training frameworks, agents) are far easier to refactor safely with type checking in CI.
- Catching `None` handling and wrong-argument bugs before a 10-hour training run crashes.

## [intuition] The intuition

Type hints are labels on the sockets and plugs of your functions: "this socket takes a list of strings; this plug gives out a float". Python will still let you force the wrong plug in, but a type checker is the electrician who inspects the wiring diagram before you switch the power on.

## [technical] How it works

### Basic syntax (Python 3.10+)

```pysnippet
def f(name: str, k: int = 5, scale: float | None = None) -> list[str]: ...
counts: dict[str, int] = {}
pairs: list[tuple[str, float]] = []
```

Built-in generics (`list[int]`, `dict[str, float]`) work since 3.9; `X | Y` since 3.10.

### The `typing` toolbox

| Construct | Meaning |
|---|---|
| `X \| None` / `Optional[X]` | may be None |
| `A \| B` / `Union[A, B]` | either type |
| `Any` | opt out of checking |
| `Literal["train", "val"]` | specific values only |
| `Callable[[int, str], float]` | function signature |
| `Iterable[T]`, `Iterator[T]`, `Sequence[T]`, `Mapping[K, V]` | abstract container types (accept more inputs) |
| `TypedDict` | dicts with known keys |
| `Protocol` | structural interfaces |
| `TypeVar` / `class Box[T]` (3.12) | generics |
| `Annotated[float, "meta"]` | attach metadata (used by pydantic/FastAPI) |
| `Final`, `ClassVar` | constants, class-level attributes |

### Narrowing

Checkers understand control flow: after `if x is not None:`, `x` is no longer optional; after `isinstance(x, str)`, it's a `str`.

### Dataclasses and pydantic

```pysnippet
from dataclasses import dataclass
from pydantic import BaseModel, Field

@dataclass
class TrainConfig:
    lr: float = 3e-4
    optimizer: Literal["adam", "sgd"] = "adam"

class ToolCall(BaseModel):
    name: str
    arguments: dict[str, str]
    confidence: float = Field(ge=0, le=1)
```

Dataclasses use hints to generate code but don't validate. Pydantic **validates and coerces** at runtime (`"0.5"` → `0.5`) and raises `ValidationError` with clear messages — ideal for API inputs and LLM outputs.

### Type hints and array shapes

NumPy offers `numpy.typing.NDArray[np.float32]`; shapes aren't checked statically by default (libraries like jaxtyping add shape annotations such as `Float[Array, "batch dim"]`). Document shapes in docstrings at minimum.

### Running a checker

`mypy src/` or `pyright`; add to CI. Start lenient and tighten (`--strict`) over time. Use `reveal_type(x)` to see what the checker infers.

### Gradual typing

You can add hints incrementally. Untyped code is treated as `Any`. Focus first on public functions and data models.

## [example] Worked example: hints on a bill function

```python
def bill_total(price: float, quantity: int) -> float:
    return price * quantity

print(bill_total(49.5, 2))
print(bill_total.__annotations__)
```

```output
99.0
{'price': <class 'float'>, 'quantity': <class 'int'>, 'return': <class 'float'>}
```

`price: float` says what goes in, and `-> float` says what comes out. Your editor uses this to warn you before you run the program.

## [python] Programs for type hints

### Hints on variables

```python
name: str = "Asha"
age: int = 20
height: float = 1.62
is_student: bool = True

print(name, age, height, is_student)
```

```output
Asha 20 1.62 True
```

The part after the colon is the type that you expect. It is a note for the reader and for your editor.

### Python does not check hints when it runs

```python
def double(n: int) -> int:
    return n * 2

print(double(4))
print(double("ab"))         # a mistake, but Python still runs it
```

```output
8
abab
```

To catch this mistake, use your editor or a checker such as `mypy`: `mypy my_file.py`.

### Lists, dictionaries and tuples

```python
def average(marks: list[int]) -> float:
    return sum(marks) / len(marks)

def cheapest(prices: dict[str, float]) -> tuple[str, float]:
    name = min(prices, key=prices.get)
    return name, prices[name]

print(average([70, 80, 90]))
print(cheapest({"pen": 10.0, "eraser": 5.0}))
```

```output
80.0
('eraser', 5.0)
```

`list[int]` means a list of whole numbers. `dict[str, float]` means that names are text and values are decimals.

### A value that may be missing

`str | None` means "text, or nothing". It reminds you to handle both.

```python
phone_book = {"Asha": "555-0101"}

def find_phone(name: str) -> str | None:
    return phone_book.get(name)

for person in ["Asha", "Ben"]:
    phone = find_phone(person)
    if phone is None:
        print(person, "has no number")
    else:
        print(person, phone)
```

```output
Asha 555-0101
Ben has no number
```

### Allow only certain values

```python
from typing import Literal

Size = Literal["small", "medium", "large"]

def coffee_price(size: Size) -> int:
    return {"small": 80, "medium": 100, "large": 120}[size]

print(coffee_price("medium"))
```

```output
100
```

An editor marks `coffee_price("huge")` as a mistake while you are typing.

### Hints in a dataclass

```python
from dataclasses import dataclass

@dataclass
class Product:
    name: str
    price: float
    tags: list[str]

lamp = Product("Lamp", 899.0, ["home", "light"])
print(lamp.name, lamp.price, lamp.tags)
```

```output
Lamp 899.0 ['home', 'light']
```

In a dataclass, the hints also say which values the class needs, so Python can write `__init__` for you.

## [mistakes] Common mistakes

- **Expecting hints to validate at runtime** — use pydantic (or explicit checks) at system boundaries.
- **Overusing `Any`**, which silently disables checking.
- **Mutable default with a hint** (`x: list = []`) — still the shared-default bug.
- **Too-narrow parameter types** (`list[str]` when any `Iterable[str]` would do).
- **Hints that drift from reality** because no checker runs in CI.
- **Forgetting to handle `None`** for `X | None` return types.

## [summary] Key takeaways

- Type hints document types; checkers (mypy/pyright) and editors use them, Python ignores them at runtime.
- Learn `X | None`, `Literal`, `Callable`, `TypedDict`, `Protocol`, generics and abstract containers.
- Pydantic and FastAPI turn hints into runtime validation and API schemas.
- LLM tool-calling and structured outputs are built on typed signatures and models.
