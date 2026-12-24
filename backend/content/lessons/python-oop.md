---
slug: python-oop
summary: "A class groups data with the functions that work on it. Learn to write classes, create objects and give each object its own data."
difficulty: intermediate
minutes: 40
prerequisites: [python-functions, python-collections]
visualizations: []
next: inheritance
tags: [python, oop, classes, objects, methods, init, self, dunder, dataclasses]
practice:
  - q: "Write a class Counter with a method add() that increases a number by 1 and a method reset() that sets it back to 0."
    solution: "class Counter:\n    def __init__(self):\n        self.value = 0\n\n    def add(self):\n        self.value += 1\n\n    def reset(self):\n        self.value = 0"
  - q: "What's the difference between a class attribute and an instance attribute? Show a bug that comes from a mutable class attribute."
    solution: "Class attributes are shared by all instances; instance attributes (set via self.x in __init__) belong to one object. Bug: class Model: layers = [] — then m1.layers.append('conv') also shows up in m2.layers. Initialise mutable state in __init__: self.layers = []."
  - q: "Write a class Playlist that stores songs, can add a song, and works with len()."
    solution: "class Playlist:\n    def __init__(self):\n        self.songs = []\n\n    def add(self, song):\n        self.songs.append(song)\n\n    def __len__(self):\n        return len(self.songs)"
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

**Object-oriented programming** keeps the data and the actions that belong together in one place.

- A **class** is a plan, like the drawing of a house.
- An **object** is a real thing made from the plan, like the house itself.

```pysnippet
class Dog:
    def __init__(self, name):
        self.name = name

    def bark(self):
        print(self.name, "says woof")

my_dog = Dog("Rex")
my_dog.bark()
```

`__init__` runs when you make the object and saves its details. `self` means "this object". A function inside a class is called a **method**.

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

## [example] Worked example: a bank account

```python
class BankAccount:
    def __init__(self, owner, balance=0):
        self.owner = owner
        self.balance = balance

    def deposit(self, amount):
        self.balance += amount

    def withdraw(self, amount):
        if amount > self.balance:
            print("Not enough money")
        else:
            self.balance -= amount

asha = BankAccount("Asha", 500)
ben = BankAccount("Ben")

asha.deposit(200)
asha.withdraw(1000)
asha.withdraw(100)

print(asha.owner, asha.balance)
print(ben.owner, ben.balance)
```

```output
Not enough money
Asha 600
Ben 0
```

`BankAccount` is the **class** (the plan). `asha` and `ben` are **objects** made from it. Each object keeps its own balance.

## [python] Programs for classes and objects

### The smallest useful class

```python
class Dog:
    def __init__(self, name):
        self.name = name            # stored on this object

    def bark(self):
        print(self.name, "says woof")

first = Dog("Bruno")
second = Dog("Lucy")
first.bark()
second.bark()
```

```output
Bruno says woof
Lucy says woof
```

`__init__` runs when you create an object. `self` means "this object".

### Methods that calculate something

```python
class Rectangle:
    def __init__(self, width, height):
        self.width = width
        self.height = height

    def area(self):
        return self.width * self.height

    def perimeter(self):
        return 2 * (self.width + self.height)

room = Rectangle(5, 4)
print("area:", room.area())
print("perimeter:", room.perimeter())
```

```output
area: 20
perimeter: 18
```

The object remembers its width and height, so `room.area()` needs no input.

### Print an object in a readable way

```python
class Book:
    def __init__(self, title, pages):
        self.title = title
        self.pages = pages

    def __str__(self):
        return f"{self.title} ({self.pages} pages)"

    def __len__(self):
        return self.pages

book = Book("Python Basics", 320)
print(book)
print(len(book))
```

```output
Python Basics (320 pages)
320
```

Methods with double underscores let your object work with built-in functions like `print` and `len`.

### Shared data and own data

```python
class Student:
    school = "Green Valley"         # shared by every student

    def __init__(self, name):
        self.name = name            # different for each student
        self.marks = []             # a new list for each student

a = Student("Asha")
b = Student("Ben")
a.marks.append(90)

print(a.name, a.school, a.marks)
print(b.name, b.school, b.marks)
```

```output
Asha Green Valley [90]
Ben Green Valley []
```

Create lists inside `__init__`. A list written next to `school` would be shared by all students.

### Objects that hold other objects

```python
class Item:
    def __init__(self, name, price):
        self.name = name
        self.price = price

class Cart:
    def __init__(self):
        self.items = []

    def add(self, item):
        self.items.append(item)

    def total(self):
        return sum(item.price for item in self.items)

cart = Cart()
cart.add(Item("Pen", 10))
cart.add(Item("Bag", 750))
print("items:", len(cart.items), "total:", cart.total())
```

```output
items: 2 total: 760
```

The cart keeps a list of `Item` objects. `total()` goes through the list and adds up their prices.

### dataclass: less typing for classes that hold data

```python
from dataclasses import dataclass

@dataclass
class Product:
    name: str
    price: float
    in_stock: bool = True

p = Product("Lamp", 899.0)
print(p)
print(p == Product("Lamp", 899.0))
```

```output
Product(name='Lamp', price=899.0, in_stock=True)
True
```

Python writes `__init__`, the readable printout and the `==` check for you.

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
