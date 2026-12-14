---
slug: python-oop
summary: Object-oriented programming bundles data and the functions that act on it into classes. Classes, objects, __init__, methods, attributes, dunder methods and dataclasses are how PyTorch models, scikit-learn estimators and most AI libraries are built.
difficulty: intermediate
minutes: 40
prerequisites: [python-functions, python-collections]
visualizations: []
next: inheritance
tags: [python, oop, classes, objects, methods, init, self, dunder, dataclasses]
practice:
  - q: "Write a class RunningMean with add(x) and a mean property that tracks a running average without storing all values."
    solution: "class RunningMean:\n    def __init__(self):\n        self.n = 0\n        self.total = 0.0\n    def add(self, x):\n        self.n += 1\n        self.total += x\n    @property\n    def mean(self):\n        return self.total / self.n if self.n else 0.0"
  - q: "What's the difference between a class attribute and an instance attribute? Show a bug that comes from a mutable class attribute."
    solution: "Class attributes are shared by all instances; instance attributes (set via self.x in __init__) belong to one object. Bug: class Model: layers = [] — then m1.layers.append('conv') also shows up in m2.layers. Initialise mutable state in __init__: self.layers = []."
  - q: "Implement __len__ and __getitem__ on a TextDataset class wrapping a list of (text, label) pairs. Why are these two methods enough for PyTorch's DataLoader?"
    solution: "class TextDataset:\n    def __init__(self, pairs): self.pairs = pairs\n    def __len__(self): return len(self.pairs)\n    def __getitem__(self, i): return self.pairs[i]\nA map-style dataset only needs to report its size and return item i; the DataLoader handles shuffling, batching and workers using those two methods (duck typing)."
interview:
  - q: "What is `self` in Python methods?"
    a: "self is the instance the method was called on, passed automatically as the first argument: obj.method(x) is equivalent to Class.method(obj, x). It gives methods access to the object's attributes and other methods. It's a convention, not a keyword, but always use the name self."
  - q: "When would you use a dataclass instead of a regular class or a dict?"
    a: "For classes that mainly hold data — configs, records, API payloads. @dataclass auto-generates __init__, __repr__ and __eq__ from typed fields, supports defaults, frozen=True for immutability, and gives attribute access with type hints and IDE completion, unlike dicts, which allow typos in keys. For validation of external input, pydantic models add type coercion and validation on top of the same idea."
quiz:
  - kind: mcq
    prompt: "__init__ is called:"
    options: ["When the class is defined", "When a new instance is created", "When the object is deleted", "Only if you call it manually"]
    answer: 1
    explanation: "It initialises a newly created object."
  - kind: mcq
    prompt: "Which method controls what print(obj) shows?"
    options: ["__init__", "__str__ (falls back to __repr__)", "__call__", "__len__"]
    answer: 1
    explanation: "__repr__ is the developer-facing representation."
  - kind: mcq
    prompt: "Defining __call__ on a class lets you:"
    options: ["Delete instances", "Call instances like functions: obj(x)", "Compare instances", "Iterate over instances"]
    answer: 1
    explanation: "PyTorch modules use this: model(x) runs forward."
  - kind: mcq
    prompt: "A @property lets you:"
    options: ["Define a static method", "Access a computed value like an attribute (obj.mean)", "Make a class abstract", "Create a class attribute"]
    answer: 1
    explanation: "No parentheses needed; can add validation via a setter."
---

## [overview] What is object-oriented programming?

**Object-oriented programming (OOP)** organises code around **objects** that bundle **data** (attributes) with **behaviour** (methods). A **class** is the blueprint; an **object** (instance) is one thing built from it.

```pysnippet
class Counter:
    def __init__(self, start=0):      # constructor: set up the new object
        self.count = start            # instance attribute

    def increment(self, by=1):        # method
        self.count += by
        return self.count

c = Counter()          # create an instance
c.increment()          # 1
c.increment(5)         # 6
```

The four classic OOP principles — **encapsulation, abstraction, inheritance, polymorphism** — each get their own lesson next.

## [why] Why this matters for AI engineers

- **PyTorch models are classes**: you subclass `nn.Module`, define layers in `__init__` and computation in `forward`.
- **scikit-learn estimators** are objects with `fit`, `predict` and `transform` methods and learned attributes (`coef_`).
- **Datasets, tokenizers, callbacks, agents, tools and API clients** are all classes.
- Configs are commonly **dataclasses** or **pydantic models**.
- Reading library source code and extending frameworks requires fluent OOP.

## [intuition] The intuition

A class is a cookie cutter; objects are the cookies. Each cookie has its own decorations (instance attributes) but the same shape (methods). A `BankAccount` class describes what every account has (a balance) and can do (deposit, withdraw); your account and mine are separate objects with separate balances.

The big win: data and the code that's allowed to change it live together, so you don't pass loose variables around and accidentally break their rules.

## [technical] How it works

### Instances, `self` and `__init__`

`obj.method(x)` is shorthand for `Class.method(obj, x)`: `self` is the object. `__init__` runs right after the object is created and sets its starting state.

### Class vs instance attributes

```pysnippet
class Model:
    registry_name = "base"          # class attribute: shared by all instances
    def __init__(self, name):
        self.name = name            # instance attribute: per object
        self.layers = []            # mutable state belongs here, not at class level
```

### Kinds of methods

```pysnippet
class Temperature:
    def __init__(self, celsius):
        self.celsius = celsius

    @property
    def fahrenheit(self):                 # computed attribute
        return self.celsius * 9 / 5 + 32

    @classmethod
    def from_fahrenheit(cls, f):          # alternative constructor
        return cls((f - 32) * 5 / 9)

    @staticmethod
    def is_valid(c):                      # utility, no self/cls
        return c >= -273.15
```

### Dunder (magic) methods

Special methods let your objects work with Python syntax:

| Method | Enables |
|---|---|
| `__repr__`, `__str__` | `repr(obj)`, `print(obj)` |
| `__len__`, `__getitem__` | `len(obj)`, `obj[i]`, iteration |
| `__iter__`, `__next__` | `for x in obj` |
| `__call__` | `obj(x)` |
| `__eq__`, `__lt__`, `__hash__` | comparisons, sorting, dict keys |
| `__add__`, `__mul__`, `__matmul__` | operators |
| `__enter__`, `__exit__` | `with obj:` |

This is why `len(dataset)`, `dataset[i]` and `model(x)` work in PyTorch.

### Dataclasses

```pysnippet
from dataclasses import dataclass, field

@dataclass
class TrainConfig:
    lr: float = 3e-4
    epochs: int = 10
    layers: list[int] = field(default_factory=lambda: [64, 64])
```

Auto-generates `__init__`, `__repr__` and `__eq__`. `frozen=True` makes instances immutable (and hashable).

### Composition over inheritance

Build objects from other objects ("has-a") rather than deep inheritance trees ("is-a"). A `Trainer` *has* a model, an optimiser and a data loader.

## [example] Worked example: a tiny estimator in scikit-learn style

```pysnippet
class MeanRegressor:
    def fit(self, X, y):
        self.mean_ = sum(y) / len(y)     # learned attribute (trailing underscore)
        return self                      # allows chaining
    def predict(self, X):
        return [self.mean_] * len(X)
```

- `MeanRegressor().fit(X_train, y_train).predict(X_test)` works because `fit` returns `self`.
- The learned state lives on the object; you can save it, inspect `mean_`, or swap it for another estimator with the same interface — which is exactly why sklearn pipelines and grid search can treat all models uniformly.

## [python] In code

```python
from dataclasses import dataclass, field

class RunningMean:
    """Track a running average without storing every value."""
    def __init__(self):
        self.n, self.total = 0, 0.0
    def add(self, x):
        self.n += 1; self.total += x
        return self
    @property
    def mean(self):
        return self.total / self.n if self.n else 0.0
    def __repr__(self):
        return f"RunningMean(n={self.n}, mean={self.mean:.3f})"

rm = RunningMean()
for loss in [0.9, 0.7, 0.65, 0.6]:
    rm.add(loss)
print(rm, rm.mean)

class TextDataset:
    def __init__(self, pairs):
        self.pairs = list(pairs)
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, i):
        return self.pairs[i]

ds = TextDataset([("great film", 1), ("boring", 0), ("loved it", 1)])
print(len(ds), ds[0], [label for _, label in ds])        # iteration works via __getitem__

class Linear:
    """A callable object, like a PyTorch layer."""
    def __init__(self, w, b):
        self.w, self.b = w, b
    def __call__(self, x):
        return [self.w * xi + self.b for xi in x]

layer = Linear(2.0, 1.0)
print(layer([1, 2, 3]))

class MeanRegressor:
    def fit(self, X, y):
        self.mean_ = sum(y) / len(y)
        return self
    def predict(self, X):
        return [self.mean_] * len(X)

print(MeanRegressor().fit([[1], [2], [3]], [10, 20, 30]).predict([[4], [5]]))

@dataclass
class TrainConfig:
    lr: float = 3e-4
    epochs: int = 10
    layers: list = field(default_factory=lambda: [64, 64])

a, b = TrainConfig(), TrainConfig(lr=1e-3)
a.layers.append(32)
print(a, b, a == TrainConfig(layers=[64, 64, 32]))

# The shared mutable class attribute bug
class BadModel:
    layers = []
class GoodModel:
    def __init__(self):
        self.layers = []
m1, m2 = BadModel(), BadModel(); m1.layers.append("conv")
g1, g2 = GoodModel(), GoodModel(); g1.layers.append("conv")
print("bad shares state:", m2.layers, " good:", g2.layers)

class Temperature:
    def __init__(self, celsius): self.celsius = celsius
    @property
    def fahrenheit(self): return self.celsius * 9 / 5 + 32
    @classmethod
    def from_fahrenheit(cls, f): return cls((f - 32) * 5 / 9)
t = Temperature.from_fahrenheit(212)
print(t.celsius, t.fahrenheit)
```

## [mistakes] Common mistakes

- **Forgetting `self`** in a method definition or when accessing attributes.
- **Mutable class attributes** shared across instances.
- **Calling a method without parentheses** (`obj.method` is the bound method object, not its result).
- **God classes** that do everything; keep classes focused.
- **Deep inheritance hierarchies** where composition would be simpler.
- **No `__repr__`**, making debugging and logging painful.

## [summary] Key takeaways

- Classes bundle state (attributes) and behaviour (methods); objects are instances.
- `__init__` sets up state; `self` is the instance; keep mutable state per instance.
- Properties, classmethods and staticmethods cover computed values, alternative constructors and utilities.
- Dunder methods integrate objects with Python syntax — the reason `len(ds)`, `ds[i]` and `model(x)` work.
- Dataclasses are the clean way to define configs and records.
