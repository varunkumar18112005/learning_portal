---
slug: encapsulation
summary: Encapsulation keeps an object's internal state behind a controlled interface so it can't be put into an invalid state. In Python that means naming conventions, properties with validation and well-designed public methods.
difficulty: intermediate
minutes: 25
prerequisites: [python-oop]
visualizations: []
next: abstraction
tags: [python, oop, encapsulation, properties, private attributes, invariants, validation]
practice:
  - q: "Write a class Probability whose value attribute always stays within [0, 1]: setting it outside the range raises ValueError."
    solution: "class Probability:\n    def __init__(self, value): self.value = value\n    @property\n    def value(self): return self._value\n    @value.setter\n    def value(self, v):\n        if not 0 <= v <= 1:\n            raise ValueError(f'{v} not in [0, 1]')\n        self._value = v"
  - q: "What's the difference between _cache and __cache as attribute names?"
    solution: "_cache is a convention meaning 'internal, don't use from outside' — nothing enforces it. __cache triggers name mangling: inside class Foo it becomes _Foo__cache, preventing accidental clashes with subclass attributes. Neither is truly private."
  - q: "A class exposes self.history = [] publicly and callers append to it directly. What could go wrong, and how would you encapsulate it?"
    solution: "Callers can append malformed entries, clear it, or bypass bookkeeping (e.g. a max-length limit or token count). Keep it as self._history, provide add_message(role, content) that validates and trims, and expose a read-only view via a property returning a tuple or copy."
interview:
  - q: "Python has no private keyword. How is encapsulation achieved?"
    a: "By convention and design: a single leading underscore marks internal attributes ('we're all consenting adults'); double underscore name-mangling avoids clashes in subclasses; @property provides getters/setters with validation while keeping attribute syntax; and a small, clear public API of methods enforces invariants. Tools like linters and type checkers flag access to underscored names from outside."
  - q: "Why are properties preferable to Java-style get_x()/set_x() methods in Python?"
    a: "You can start with a plain public attribute and later turn it into a property (adding validation, lazy computation or caching) without changing any caller code, since access syntax stays obj.x. Explicit getters/setters add boilerplate up front for flexibility Python already provides."
quiz:
  - kind: mcq
    prompt: "A single leading underscore (self._x) means:"
    options: ["Python blocks external access", "By convention, internal — not part of the public API", "The attribute is static", "The attribute is constant"]
    answer: 1
    explanation: "It's a convention, not enforcement."
  - kind: mcq
    prompt: "Inside class Model, self.__secret is stored as:"
    options: ["__secret", "_Model__secret", "secret", "It raises an error"]
    answer: 1
    explanation: "Name mangling."
  - kind: mcq
    prompt: "A property setter is a good place to:"
    options: ["Validate values before storing them", "Define class attributes", "Import modules", "Start threads"]
    answer: 0
    explanation: "It protects the object's invariants."
  - kind: mcq
    prompt: "An invariant is:"
    options: ["A variable that never changes value", "A condition that must always hold for the object to be valid", "A private method", "A class attribute"]
    answer: 1
    explanation: "E.g. 'balance ≥ 0' or 'probabilities sum to 1'."
---

## [overview] What is encapsulation?

**Encapsulation** means bundling data with the methods that operate on it, and **controlling access** to that data so the object always stays valid.

The object exposes a **public interface** (methods and properties meant for callers) and hides **internal details** (how it stores and computes things). Callers use the interface; the internals can change freely.

Python doesn't enforce privacy. It relies on:

| Mechanism | Meaning |
|---|---|
| `name` | public |
| `_name` | internal by convention ("don't touch from outside") |
| `__name` | name-mangled to `_ClassName__name` (avoids subclass clashes) |
| `@property` | controlled access with attribute syntax, optional validation |

## [why] Why this matters for AI engineers

- **Invariants matter in ML code**: probabilities in [0, 1], learning rate > 0, token counts within the context window, shapes that match.
- **Stateful components** — conversation memory, caches, model registries, rate limiters — break if callers modify internals directly.
- **Library APIs**: scikit-learn marks learned attributes with a trailing underscore (`coef_`) and internals with a leading one; PyTorch's `_parameters` is internal, `parameters()` is the public interface.
- Encapsulation lets you change implementations (swap a list for a deque, add caching) without breaking callers.

## [intuition] The intuition

A car's dashboard is its public interface: steering wheel, pedals, speedometer. The engine's internals are hidden under the bonnet. You don't need to know how fuel injection works to drive, and the manufacturer can redesign the engine without changing how you drive. If drivers could set the fuel mixture directly, they could easily wreck the engine.

## [technical] How it works

### Properties with validation

```pysnippet
class Config:
    def __init__(self, lr):
        self.lr = lr                       # goes through the setter

    @property
    def lr(self):
        return self._lr

    @lr.setter
    def lr(self, value):
        if value <= 0:
            raise ValueError("learning rate must be positive")
        self._lr = value
```

Callers write `cfg.lr = 1e-3`, but validation always runs.

### Read-only and computed properties

Define only the getter to make an attribute read-only; compute values on demand (`@property def n_params(self)`). Use `functools.cached_property` for expensive values computed once.

### Exposing collections safely

Return a copy or an immutable view (`tuple(self._items)`) so callers can't mutate internal lists; provide methods (`add_message`, `clear`) that enforce rules.

### Name mangling

`self.__token` inside `class Client` becomes `self._Client__token`. It prevents accidental overriding in subclasses — not a security feature.

### Validating at construction

Check arguments in `__init__` (or `__post_init__` for dataclasses) so invalid objects can never exist. Frozen dataclasses (`@dataclass(frozen=True)`) prevent modification entirely. Pydantic models validate and coerce on creation.

### Keep the public surface small

Every public attribute/method is a promise to callers. Fewer promises → more freedom to refactor.

### Secrets

Encapsulation is not security: an `_api_key` attribute is still readable. Keep secrets out of logs and `__repr__`, and load them from environment variables or a secret manager.

## [example] Worked example: chat memory with a token budget

A conversation memory must never exceed a token budget, or the LLM call fails.

```pysnippet
class ChatMemory:
    def __init__(self, max_tokens):
        self._max_tokens = max_tokens
        self._messages = []

    def add(self, role, content):
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"bad role {role}")
        self._messages.append({"role": role, "content": content})
        self._trim()

    def _trim(self):                       # internal helper
        while self.tokens > self._max_tokens and len(self._messages) > 1:
            self._messages.pop(0)          # drop oldest

    @property
    def tokens(self):
        return sum(len(m["content"].split()) for m in self._messages)   # rough count

    @property
    def messages(self):
        return tuple(self._messages)       # read-only view
```

If callers could append to `_messages` directly, the budget invariant could be broken. Through `add`, it always holds. Later you can switch to a real tokenizer inside `tokens` without changing any caller.

## [python] In code

```python
from dataclasses import dataclass
from functools import cached_property

class Probability:
    def __init__(self, value):
        self.value = value
    @property
    def value(self):
        return self._value
    @value.setter
    def value(self, v):
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{v} is not a probability")
        self._value = v
    def __repr__(self):
        return f"Probability({self._value})"

p = Probability(0.3); p.value = 0.9
print(p)
try:
    p.value = 1.7
except ValueError as e:
    print("rejected:", e)

class ChatMemory:
    def __init__(self, max_tokens):
        self._max_tokens = max_tokens
        self._messages = []
    def add(self, role, content):
        if role not in {"user", "assistant", "system"}:
            raise ValueError(f"bad role {role!r}")
        self._messages.append({"role": role, "content": content})
        self._trim()
    def _trim(self):
        while self.tokens > self._max_tokens and len(self._messages) > 1:
            self._messages.pop(0)
    @property
    def tokens(self):
        return sum(len(m["content"].split()) for m in self._messages)
    @property
    def messages(self):
        return tuple(self._messages)

mem = ChatMemory(max_tokens=12)
for role, text in [("user", "hello there"), ("assistant", "hi how can I help you today"),
                   ("user", "explain encapsulation in one short sentence please")]:
    mem.add(role, text)
print(mem.tokens, [m["content"] for m in mem.messages])
try:
    mem.messages.append({"role": "user", "content": "sneaky"})
except AttributeError as e:
    print("read-only view:", type(e).__name__)

# Name mangling
class Client:
    def __init__(self, key):
        self.__key = key
    def masked(self):
        return self.__key[:3] + "***"
c = Client("sk-test-123")
print(c.masked(), [a for a in vars(c)])

# Cached, computed, read-only property
class Model:
    def __init__(self, layer_sizes):
        self._sizes = tuple(layer_sizes)
    @cached_property
    def n_params(self):
        print("  (computing n_params once)")
        return sum(a * b + b for a, b in zip(self._sizes, self._sizes[1:]))
m = Model([784, 128, 10])
print(m.n_params, m.n_params)

# Frozen dataclass with validation
@dataclass(frozen=True)
class TrainConfig:
    lr: float
    batch_size: int
    def __post_init__(self):
        if self.lr <= 0 or self.batch_size <= 0:
            raise ValueError("lr and batch_size must be positive")
cfg = TrainConfig(3e-4, 32)
try:
    cfg.lr = 1.0
except Exception as e:
    print("frozen:", type(e).__name__)
```

## [mistakes] Common mistakes

- **Exposing mutable internals** (returning the actual internal list or dict).
- **Validating only sometimes**, e.g. in `__init__` but not when attributes are reassigned.
- **Treating `_name` or `__name` as security** for secrets.
- **Getter/setter boilerplate for everything**; start with plain attributes and add properties when needed.
- **Accessing other objects' `_internal` attributes**, coupling your code to their implementation.

## [summary] Key takeaways

- Encapsulation protects invariants by routing changes through a controlled interface.
- Python uses conventions: `_internal`, `__mangled`, and `@property` for validated access.
- Return copies or read-only views of internal collections; validate at construction.
- A small public API lets you change implementations without breaking callers.
