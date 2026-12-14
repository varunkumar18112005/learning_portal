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

## [example] Worked example: typed tool for an LLM

```pysnippet
def search_docs(query: str, top_k: int = 3, source: Literal["wiki", "docs"] = "docs") -> list[str]:
    """Search the knowledge base and return matching passages."""
```

A tool framework inspects this signature to generate:

```json
{"name": "search_docs",
 "parameters": {"type": "object",
   "properties": {"query": {"type": "string"},
                  "top_k": {"type": "integer", "default": 3},
                  "source": {"enum": ["wiki", "docs"], "default": "docs"}},
   "required": ["query"]}}
```

The model sees exactly which arguments are allowed; when it calls the tool, arguments are validated against the same types before your function runs.

## [python] In code

```python
import inspect, json
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypedDict, get_type_hints, get_args, get_origin

def top_k(scores: dict[str, float], k: int = 5) -> list[tuple[str, float]]:
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:k]

print(top_k({"doc1": 0.2, "doc2": 0.9, "doc3": 0.5}, k=2))
print("annotations:", top_k.__annotations__)

# Hints are not enforced at runtime
def double(x: int) -> int:
    return x * 2
print("double('ab') still runs:", double("ab"))

# Build a JSON schema from a function signature (what tool-calling frameworks do)
def search_docs(query: str, top_k: int = 3, source: Literal["wiki", "docs"] = "docs") -> list[str]:
    """Search the knowledge base and return matching passages."""
    return []

def schema_from_function(fn):
    hints = get_type_hints(fn)
    props, required = {}, []
    for name, param in inspect.signature(fn).parameters.items():
        tp = hints[name]
        if get_origin(tp) is Literal:
            spec = {"enum": list(get_args(tp))}
        else:
            spec = {"type": {str: "string", int: "integer", float: "number", bool: "boolean"}[tp]}
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            spec["default"] = param.default
        props[name] = spec
    return {"name": fn.__name__, "description": inspect.getdoc(fn),
            "parameters": {"type": "object", "properties": props, "required": required}}

print(json.dumps(schema_from_function(search_docs), indent=2))

# A minimal runtime validator driven by type hints (pydantic does this properly)
@dataclass
class Answer:
    answer: str
    confidence: float
    sources: list = field(default_factory=list)
    def __post_init__(self):
        for name, tp in get_type_hints(Answer).items():
            base = get_origin(tp) or tp
            if not isinstance(getattr(self, name), base):
                raise TypeError(f"{name} should be {base.__name__}, got {type(getattr(self, name)).__name__}")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0, 1]")

print(Answer("Paris", 0.92, ["wiki/France"]))
for bad in [dict(answer="Paris", confidence="high"), dict(answer="Paris", confidence=1.4)]:
    try:
        Answer(**bad)
    except (TypeError, ValueError) as e:
        print("rejected:", e)

# TypedDict and Protocol
class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str

class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

msgs: list[Message] = [{"role": "user", "content": "hi"}]
print("TypedDict keys:", list(Message.__annotations__))
```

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
