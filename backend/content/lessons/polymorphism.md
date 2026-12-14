---
slug: polymorphism
summary: Polymorphism lets different objects respond to the same method call in their own way. It is why one training loop can run any model, one sklearn Pipeline can chain any estimators, and one agent can call any tool — and Python achieves it mostly through duck typing.
difficulty: intermediate
minutes: 30
prerequisites: [inheritance]
visualizations: []
next: encapsulation
tags: [python, oop, polymorphism, duck typing, protocols, interfaces, operator overloading]
practice:
  - q: "Write a function evaluate(models, X, y) that works for any object with a predict(X) method and returns each model's accuracy. Which OOP concept makes this possible?"
    solution: "def evaluate(models, X, y):\n    return {type(m).__name__: sum(p == t for p, t in zip(m.predict(X), y)) / len(y) for m in models}\nPolymorphism via duck typing: the function only relies on the predict interface, not on specific classes."
  - q: "Define a Protocol Embedder with embed(texts: list[str]) -> list[list[float]], and two classes satisfying it without inheriting from it."
    solution: "from typing import Protocol\nclass Embedder(Protocol):\n    def embed(self, texts: list[str]) -> list[list[float]]: ...\nclass CharCount:\n    def embed(self, texts): return [[float(len(t))] for t in texts]\nclass VowelCount:\n    def embed(self, texts): return [[float(sum(c in 'aeiou' for c in t))] for t in texts]\nType checkers accept both wherever an Embedder is expected (structural typing)."
  - q: "Implement __add__ and __eq__ for a Vector2 class so v1 + v2 and v1 == v2 work."
    solution: "class Vector2:\n    def __init__(self, x, y): self.x, self.y = x, y\n    def __add__(self, o): return Vector2(self.x + o.x, self.y + o.y)\n    def __eq__(self, o): return isinstance(o, Vector2) and (self.x, self.y) == (o.x, o.y)"
interview:
  - q: "What is duck typing?"
    a: "'If it walks like a duck and quacks like a duck, it's a duck.' Python code relies on whether an object has the needed methods/attributes, not on its declared class. Anything with __len__ and __getitem__ works as a PyTorch map-style Dataset; anything with read() works as a file-like object. It makes code flexible; typing.Protocol adds static checking of these implicit interfaces."
  - q: "How does polymorphism show up in scikit-learn?"
    a: "All estimators share a common interface: fit(X, y), predict(X) / predict_proba(X), transform(X), get_params()/set_params(). Pipeline, GridSearchCV, cross_val_score and ColumnTransformer only call these methods, so they work with any estimator — built-in or custom — that follows the interface. Swapping LogisticRegression for RandomForestClassifier requires no other code changes."
quiz:
  - kind: mcq
    prompt: "Polymorphism means:"
    options: ["One class has many attributes", "The same interface (method call) behaves differently for different types", "A class inherits from many classes", "Hiding data"]
    answer: 1
    explanation: "Many forms, one interface."
  - kind: mcq
    prompt: "len() works on lists, strings, dicts and your own classes because:"
    options: ["They inherit from a common Sized class", "Each defines __len__", "Python special-cases them", "They are all sequences"]
    answer: 1
    explanation: "Duck typing via the __len__ protocol."
  - kind: mcq
    prompt: "typing.Protocol enables:"
    options: ["Runtime method dispatch", "Structural (duck) typing checked by static type checkers", "Multiple inheritance", "Private attributes"]
    answer: 1
    explanation: "Classes match a Protocol by having the right methods, without inheriting."
  - kind: mcq
    prompt: "In a training loop calling model(x), swapping an MLP for a CNN works because:"
    options: ["They have identical weights", "Both implement the same callable interface (nn.Module forward)", "PyTorch converts them", "It doesn't work"]
    answer: 1
    explanation: "The loop depends only on the interface."
---

## [overview] What is polymorphism?

**Polymorphism** ("many forms") means code can work with objects of different types through a **shared interface**, and each object responds in its own way.

```pysnippet
class Cat:
    def speak(self): return "meow"
class Dog:
    def speak(self): return "woof"

for animal in [Cat(), Dog()]:
    print(animal.speak())        # same call, different behaviour
```

Python supports polymorphism in several ways:

- **Method overriding** in subclasses (inheritance-based).
- **Duck typing**: any object with the right methods works, no common parent required.
- **Protocols / abstract base classes** to document and check interfaces.
- **Operator overloading** via dunder methods (`+`, `==`, `len()`, `[]`).
- **Single dispatch**: `functools.singledispatch` picks a function implementation by argument type.

## [why] Why this matters for AI engineers

- **Training loops are model-agnostic**: `loss = loss_fn(model(x), y)` works for any `nn.Module`.
- **scikit-learn's uniform API** (`fit`, `predict`, `transform`) lets pipelines, grid search and cross-validation work with any estimator.
- **LLM agents** call tools through a common interface (`name`, `description`, `run(args)`), so adding a tool needs no change to the agent loop.
- **Swappable components**: vector stores, embedding providers, LLM clients and retrievers behind one interface let you switch vendors with a config change.

## [intuition] The intuition

A universal remote's "power" button works on the TV, the soundbar and the projector. The remote doesn't know how each device turns on; each device implements "power" its own way. Write your code against the **button**, not the device, and new devices plug in without changes.

## [technical] How it works

### Duck typing

Python doesn't check types before calling a method; it just looks the method up on the object at runtime. If it exists, it runs. That's why "file-like objects", "iterables" and "datasets" are defined by behaviour, not ancestry.

### Built-in protocols

| You implement | Python gives you |
|---|---|
| `__len__` | `len(obj)`, truthiness |
| `__iter__` / `__getitem__` | `for x in obj`, unpacking, `list(obj)` |
| `__contains__` | `x in obj` |
| `__call__` | `obj(...)` |
| `__enter__` / `__exit__` | `with obj:` |
| `__add__`, `__mul__`, `__matmul__` | `+`, `*`, `@` |
| `__eq__`, `__lt__` (+ `functools.total_ordering`) | comparisons, `sorted` |

### Typing.Protocol: checked duck typing

```pysnippet
from typing import Protocol

class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[str]: ...

def answer(question: str, retriever: Retriever) -> str:
    docs = retriever.retrieve(question, k=3)
    ...
```

Any class with a matching `retrieve` method satisfies `Retriever` for type checkers like mypy — no inheritance needed. Add `@runtime_checkable` to allow `isinstance` checks.

### Overriding (inheritance-based polymorphism)

A base class defines a method; subclasses override it; callers use the base type. Abstract base classes (next lessons) force subclasses to implement required methods.

### `functools.singledispatch`

```pysnippet
from functools import singledispatch

@singledispatch
def to_text(x): return str(x)

@to_text.register
def _(x: list): return ", ".join(map(to_text, x))
```

### The Liskov substitution principle

Objects of a subtype should be usable wherever the base type is expected without surprising behaviour: same method signatures, compatible return types, no stricter preconditions. Violating it breaks polymorphic code.

## [example] Worked example: pluggable LLM tools

```pysnippet
class Calculator:
    name = "calculator"
    def run(self, arg): return str(eval(arg, {"__builtins__": {}}))   # toy only

class WordCount:
    name = "word_count"
    def run(self, arg): return str(len(arg.split()))

tools = {t.name: t for t in [Calculator(), WordCount()]}

def execute(tool_call):
    return tools[tool_call["name"]].run(tool_call["arg"])
```

The agent's `execute` function never changes when you add a `WebSearch` tool: it only depends on each tool having `name` and `run`. (In real systems, never `eval` model output; use a safe expression parser.)

## [python] In code

```python
from typing import Protocol
from functools import singledispatch

# Duck typing: any object with predict() works
class AlwaysOne:
    def predict(self, X): return [1] * len(X)
class Threshold:
    def __init__(self, t): self.t = t
    def predict(self, X): return [int(x[0] > self.t) for x in X]

def evaluate(models, X, y):
    return {type(m).__name__: sum(p == t for p, t in zip(m.predict(X), y)) / len(y) for m in models}

X = [[0.2], [0.8], [0.6], [0.1]]; y = [0, 1, 1, 0]
print(evaluate([AlwaysOne(), Threshold(0.5)], X, y))

# Protocol: structural typing for pluggable components
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

class CharCount:
    def embed(self, texts): return [[float(len(t))] for t in texts]
class VowelCount:
    def embed(self, texts): return [[float(sum(c in "aeiou" for c in t.lower()))] for t in texts]

def embed_all(embedder: Embedder, texts):
    return embedder.embed(texts)

for e in (CharCount(), VowelCount()):
    print(type(e).__name__, embed_all(e, ["hello", "AI engineer"]))

# Operator overloading
class Vector2:
    def __init__(self, x, y): self.x, self.y = x, y
    def __add__(self, o): return Vector2(self.x + o.x, self.y + o.y)
    def __mul__(self, k): return Vector2(self.x * k, self.y * k)
    def __eq__(self, o): return isinstance(o, Vector2) and (self.x, self.y) == (o.x, o.y)
    def __abs__(self): return (self.x**2 + self.y**2) ** 0.5
    def __repr__(self): return f"Vector2({self.x}, {self.y})"

v = Vector2(1, 2) + Vector2(3, 4)
print(v, v * 2, abs(Vector2(3, 4)), v == Vector2(4, 6))

# Pluggable tools for an agent loop
class WordCount:
    name = "word_count"
    def run(self, arg): return str(len(arg.split()))
class Reverse:
    name = "reverse"
    def run(self, arg): return arg[::-1]

tools = {t.name: t for t in (WordCount(), Reverse())}
for call in [{"name": "word_count", "arg": "agents call tools"}, {"name": "reverse", "arg": "llm"}]:
    print(call["name"], "->", tools[call["name"]].run(call["arg"]))

# singledispatch: choose implementation by type
@singledispatch
def describe(x): return f"object {x!r}"
@describe.register
def _(x: int): return f"integer {x}"
@describe.register
def _(x: list): return f"list of {len(x)} items"
print(describe(3), "|", describe([1, 2]), "|", describe("hi"))

# Built-in polymorphism: len() on many types
for obj in ("text", [1, 2, 3], {"a": 1}, range(10)):
    print(type(obj).__name__, len(obj))
```

## [mistakes] Common mistakes

- **Type-checking chains** (`if isinstance(m, A): ... elif isinstance(m, B): ...`) instead of a shared method.
- **Subclasses that change method signatures or semantics**, breaking substitutability.
- **Implicit interfaces nobody documented**: use a `Protocol` or ABC to make them explicit.
- **Overloading operators with surprising meanings** (e.g. `+` that mutates in place).
- **Defining `__eq__` without `__hash__`** when objects must be dict keys or set members.

## [summary] Key takeaways

- Polymorphism = one interface, many implementations.
- Python mostly uses duck typing: behaviour (methods) matters, not ancestry.
- `Protocol` documents and type-checks implicit interfaces; dunder methods hook into built-in syntax.
- Model-agnostic training loops, sklearn pipelines and agent tool systems all depend on polymorphism.
