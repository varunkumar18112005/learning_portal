---
slug: encapsulation
summary: "Encapsulation protects an object's data by letting it change only through safe methods. Learn internal names, properties and checks."
difficulty: intermediate
minutes: 25
prerequisites: [python-oop]
visualizations: []
next: abstraction
tags: [python, oop, encapsulation, properties, private attributes, invariants, validation]
practice:
  - q: "Write a class Thermostat whose temperature can only be set from 10 to 30."
    solution: "class Thermostat:\n    def __init__(self, temperature):\n        self.temperature = temperature\n\n    @property\n    def temperature(self):\n        return self._temperature\n\n    @temperature.setter\n    def temperature(self, value):\n        if not 10 <= value <= 30:\n            raise ValueError('must be from 10 to 30')\n        self._temperature = value"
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

## [example] Worked example: protect a bank balance

```python
class BankAccount:
    def __init__(self):
        self._balance = 0               # _ means "internal, please don't touch"

    def deposit(self, amount):
        if amount <= 0:
            raise ValueError("deposit must be more than 0")
        self._balance += amount

    @property
    def balance(self):
        return self._balance            # can be read, not changed

account = BankAccount()
account.deposit(500)
print("balance:", account.balance)

try:
    account.deposit(-100)
except ValueError as error:
    print("refused:", error)

try:
    account.balance = 1000000
except AttributeError:
    print("refused: balance cannot be set directly")
```

```output
balance: 500
refused: deposit must be more than 0
refused: balance cannot be set directly
```

All changes go through `deposit`, so the balance can never become wrong by accident.

## [python] Programs for encapsulation

### Public and internal names

```python
class Player:
    def __init__(self):
        self.name = "Asha"      # public: anyone may use it
        self._lives = 3         # internal: use the methods instead

    def lose_life(self):
        if self._lives > 0:
            self._lives -= 1

    def lives_left(self):
        return self._lives

p = Player()
for _ in range(5):
    p.lose_life()
print(p.name, "has", p.lives_left(), "lives")
```

```output
Asha has 0 lives
```

The method stops at 0, so nobody ends up with -2 lives.

### Check a value when it is set

```python
class Student:
    def __init__(self, marks):
        self.marks = marks              # this also runs the check below

    @property
    def marks(self):
        return self._marks

    @marks.setter
    def marks(self, value):
        if not 0 <= value <= 100:
            raise ValueError("marks must be from 0 to 100")
        self._marks = value

s = Student(75)
s.marks = 82
print(s.marks)

try:
    s.marks = 150
except ValueError as error:
    print("refused:", error)
```

```output
82
refused: marks must be from 0 to 100
```

From outside, `s.marks = 82` looks like an ordinary variable, but the check runs every time.

### A value calculated when you ask for it

```python
class Rectangle:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    @property
    def area(self):
        return self.width * self.height

r = Rectangle(4, 5)
print(r.area)
r.width = 10
print(r.area)           # always up to date
```

```output
20
50
```

### Double underscore: harder to reach by accident

```python
class Safe:
    def __init__(self, code):
        self.__code = code

    def open(self, attempt):
        return attempt == self.__code

safe = Safe("4821")
print(safe.open("0000"))
print(safe.open("4821"))

try:
    print(safe.__code)
except AttributeError as error:
    print("Error:", error)
```

```output
False
True
Error: 'Safe' object has no attribute '__code'
```

Python renames `__code` to `_Safe__code`. This prevents accidents, but it is not real security.

### Don't hand out your internal list

```python
class Team:
    def __init__(self):
        self._members = []

    def add(self, name):
        if name not in self._members:
            self._members.append(name)

    def members(self):
        return list(self._members)      # give away a copy

team = Team()
team.add("Asha")
team.add("Asha")
team.members().append("Stranger")       # changes only the copy
print(team.members())
```

```output
['Asha']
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
