---
slug: polymorphism
summary: "Polymorphism means different objects can answer the same method call in their own way, so one piece of code works with all of them."
difficulty: intermediate
minutes: 30
prerequisites: [inheritance]
visualizations: []
next: encapsulation
tags: [python, oop, polymorphism, duck typing, protocols, interfaces, operator overloading]
practice:
  - q: "Write a function total_area(shapes) that works for any objects with an area() method."
    solution: "def total_area(shapes):\n    return sum(shape.area() for shape in shapes)\n\nIt never checks the type, so new shapes work without changing it."
  - q: "Write two classes, Dog and Cat, that both have speak(), and a loop that calls it on a list holding both."
    solution: "class Dog:\n    def speak(self):\n        return 'woof'\n\nclass Cat:\n    def speak(self):\n        return 'meow'\n\nfor pet in [Dog(), Cat()]:\n    print(pet.speak())"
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
    def speak(self):
        return "meow"
class Dog:
    def speak(self):
        return "woof"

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
def to_text(x):
    return str(x)

@to_text.register
def _(x: list):
    return ", ".join(map(to_text, x))
```

### The Liskov substitution principle

Objects of a subtype should be usable wherever the base type is expected without surprising behaviour: same method signatures, compatible return types, no stricter preconditions. Violating it breaks polymorphic code.

## [example] Worked example: one checkout, many ways to pay

```python
class Cash:
    def pay(self, amount):
        print("Paid", amount, "in cash")

class Card:
    def pay(self, amount):
        print("Paid", amount, "by card")

class GiftVoucher:
    def pay(self, amount):
        print("Used a voucher for", amount)

def checkout(method, amount):
    method.pay(amount)          # works for any object that has pay()

for method in [Cash(), Card(), GiftVoucher()]:
    checkout(method, 250)
```

```output
Paid 250 in cash
Paid 250 by card
Used a voucher for 250
```

`checkout` never asks which type it got. To support a new way to pay, add a class with a `pay` method and leave `checkout` as it is.

## [python] Programs for polymorphism

### The same built-in works on many types

```python
print(len("hello"))
print(len([10, 20, 30]))
print(len({"a": 1, "b": 2}))

print(5 + 3)
print("tea" + "cup")
print([1, 2] + [3])
```

```output
5
3
2
8
teacup
[1, 2, 3]
```

`len` and `+` behave in the way that suits each type.

### Different classes, same method name

```python
class Circle:
    def __init__(self, radius):
        self.radius = radius

    def area(self):
        return 3.14159 * self.radius ** 2

class Square:
    def __init__(self, side):
        self.side = side

    def area(self):
        return self.side ** 2

shapes = [Circle(2), Square(3), Circle(1)]
for shape in shapes:
    print(type(shape).__name__, round(shape.area(), 2))

print("total area:", round(sum(shape.area() for shape in shapes), 2))
```

```output
Circle 12.57
Square 9
Circle 3.14
total area: 24.71
```

### Polymorphism with inheritance

```python
class Notification:
    def send(self, text):
        print("message:", text)

class Email(Notification):
    def send(self, text):
        print("emailing:", text)

class SMS(Notification):
    def send(self, text):
        print("texting:", text[:10])

for channel in [Email(), SMS(), Notification()]:
    channel.send("Your order has shipped")
```

```output
emailing: Your order has shipped
texting: Your order
message: Your order has shipped
```

### Make + and == work on your own class

```python
class Money:
    def __init__(self, amount):
        self.amount = amount

    def __add__(self, other):
        return Money(self.amount + other.amount)

    def __eq__(self, other):
        return self.amount == other.amount

    def __str__(self):
        return f"Rs {self.amount}"

total = Money(150) + Money(50)
print(total)
print(total == Money(200))
```

```output
Rs 200
True
```

### What happens when the method is missing

```python
class Cat:
    def speak(self):
        return "meow"

class Rock:
    pass

for thing in [Cat(), Rock()]:
    try:
        print(thing.speak())
    except AttributeError as error:
        print("Error:", error)
```

```output
meow
Error: 'Rock' object has no attribute 'speak'
```

Python only checks that the method exists at the moment you call it.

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
