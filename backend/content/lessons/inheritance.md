---
slug: inheritance
summary: "Inheritance lets one class build on another. Learn to reuse a parent class, change what you need and call the parent with super()."
difficulty: intermediate
minutes: 35
prerequisites: [python-oop]
visualizations: []
next: polymorphism
tags: [python, oop, inheritance, super, override, mro, mixins, nn.Module]
practice:
  - q: "Create a class Person with a name and a method introduce(). Then create Student, which also has a school and adds it to the introduction."
    solution: "class Person:\n    def __init__(self, name):\n        self.name = name\n\n    def introduce(self):\n        return f'I am {self.name}'\n\nclass Student(Person):\n    def __init__(self, name, school):\n        super().__init__(name)\n        self.school = school\n\n    def introduce(self):\n        return super().introduce() + f' from {self.school}'"
  - q: "A child class has its own __init__ but does not call super().__init__(). What goes wrong?"
    solution: "The parent's __init__ never runs, so the attributes it creates (such as self.name) do not exist. Using them later raises AttributeError."
  - q: "Given class A: def hi(self): return 'A'; class B(A): def hi(self): return 'B' + super().hi(); class C(A): def hi(self): return 'C' + super().hi(); class D(B, C): pass — what does D().hi() return? Why?"
    solution: "'BCA'. The MRO of D is D → B → C → A → object. B's super() refers to the next class in D's MRO (C, not A), and C's super() goes to A."
interview:
  - q: "What does super() do in Python?"
    a: "super() returns a proxy that delegates method calls to the next class in the instance's method resolution order (MRO). It's used to extend rather than replace parent behaviour — most commonly super().__init__(...) in a subclass constructor. In multiple inheritance it follows the MRO, which enables cooperative mixins as long as every class calls super()."
  - q: "When should you prefer composition over inheritance?"
    a: "Use inheritance for a true 'is-a' relationship where the subclass can be used anywhere the parent is (Liskov substitution), e.g. a custom layer is an nn.Module. Prefer composition ('has-a') when you just want to reuse functionality: a Trainer has a model and an optimizer rather than inheriting from them. Composition keeps classes decoupled, avoids fragile deep hierarchies, and lets you swap components."
quiz:
  - kind: mcq
    prompt: "class Dog(Animal) means:"
    options: ["Animal inherits from Dog", "Dog inherits from Animal", "Dog contains an Animal", "Dog and Animal are unrelated"]
    answer: 1
    explanation: "The parent class goes in the parentheses."
  - kind: mcq
    prompt: "If a subclass defines a method with the same name as its parent's, the subclass version:"
    options: ["Is ignored", "Overrides the parent's for instances of the subclass", "Raises an error", "Runs after the parent's automatically"]
    answer: 1
    explanation: "Call super().method() to run the parent's too."
  - kind: mcq
    prompt: "isinstance(WhitespaceTokenizer(), Tokenizer) where WhitespaceTokenizer subclasses Tokenizer is:"
    options: ["True", "False", "An error", "None"]
    answer: 0
    explanation: "Instances of a subclass are instances of the parent."
  - kind: mcq
    prompt: "The order in which Python searches classes for a method is called the:"
    options: ["Call stack", "Method resolution order (MRO)", "Scope chain", "Inheritance graph traversal"]
    answer: 1
    explanation: "See Class.__mro__ or Class.mro()."
---

## [overview] What is inheritance?

**Inheritance** lets a new class use everything from a class you already have, and add something of its own.

```pysnippet
class Animal:
    def eat(self):
        print("eating")

class Dog(Animal):
    def bark(self):
        print("woof")
```

`Dog(Animal)` means "a dog is an animal". So a `Dog` object can `bark()`, and it can also `eat()` without you writing it again.

`Animal` is the **parent** class and `Dog` is the **child** class.

## [why] Why this matters for AI engineers

- **Every PyTorch model** subclasses `nn.Module`; every custom dataset subclasses `Dataset`; Lightning modules subclass `LightningModule`.
- **scikit-learn** custom transformers inherit from `BaseEstimator` and `TransformerMixin` to get `get_params`, `set_params` and `fit_transform` for free.
- **Hugging Face** models inherit from `PreTrainedModel`, gaining `save_pretrained` / `from_pretrained`.
- **Custom exceptions** inherit from `Exception` (or more specific errors) so callers can catch them.
- Agent frameworks define base `Tool` or `Agent` classes you extend.

## [intuition] The intuition

A family recipe book: your grandmother's cake recipe is the base class. Your version inherits everything ("same as grandma's") but overrides one step ("use brown sugar") and adds a frosting step. You don't rewrite the whole recipe, and if grandma's base improves, you get the improvement too.

## [technical] How it works

### Overriding and extending with `super()`

```pysnippet
class Base:
    def __init__(self, name):
        self.name = name
    def describe(self):
        return f"model {self.name}"

class Classifier(Base):
    def __init__(self, name, n_classes):
        super().__init__(name)            # run the parent's setup
        self.n_classes = n_classes
    def describe(self):
        return super().describe() + f" with {self.n_classes} classes"
```

Forgetting `super().__init__()` leaves the parent's state uninitialised (a classic PyTorch error).

### The PyTorch pattern

```pysnippet
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, d_out):
        super().__init__()                     # required!
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))
    def forward(self, x):                      # override the hook nn.Module calls
        return self.net(x)
```

`nn.Module.__call__` handles hooks and then calls your `forward`. You inherit parameter tracking, `.to(device)`, `.train()/.eval()`, `state_dict()` and more.

### Checking relationships

`isinstance(obj, Base)` and `issubclass(Child, Base)` respect inheritance. Prefer `isinstance` over `type(obj) == Base`.

### Abstract "hooks"

Base classes often define methods that subclasses must implement, raising `NotImplementedError` (or using `abc.abstractmethod`; see the abstraction lesson). This is the **template method** pattern: the base class defines the overall algorithm and calls hooks the subclass fills in.

### Multiple inheritance and the MRO

```pysnippet
class LoggingMixin:
    def log(self, msg):
        print(f"[{type(self).__name__}] {msg}")

class MyTransformer(LoggingMixin, BaseEstimator, TransformerMixin):
    ...
```

Python linearises the class hierarchy into a **method resolution order** (C3 linearisation); `Class.__mro__` shows it. `super()` means "next class in the MRO", not simply "my parent". **Mixins** are small classes that add one capability and are combined via multiple inheritance.

### Exception hierarchies

```pysnippet
class PipelineError(Exception): ...
class DataValidationError(PipelineError): ...
class ModelLoadError(PipelineError): ...
```

Callers can catch all pipeline errors with `except PipelineError`, or specific ones.

### Composition vs inheritance

Inherit when the child truly **is a** kind of parent and can replace it anywhere. Otherwise, **compose**: hold the other object as an attribute. Deep inheritance trees (more than 2–3 levels) become fragile — a change in a base class ripples unpredictably.

## [example] Worked example: employees and managers

A manager is an employee with something extra.

```python
class Employee:
    def __init__(self, name, salary):
        self.name = name
        self.salary = salary

    def yearly_pay(self):
        return self.salary * 12

class Manager(Employee):
    def __init__(self, name, salary, bonus):
        super().__init__(name, salary)       # let Employee do its part
        self.bonus = bonus

    def yearly_pay(self):
        return super().yearly_pay() + self.bonus

staff = [Employee("Ben", 30000), Manager("Asha", 50000, 100000)]
for person in staff:
    print(person.name, person.yearly_pay())
```

```output
Ben 360000
Asha 700000
```

`Manager` reuses the code of `Employee` through `super()` and adds only what is different.

## [python] Programs for inheritance

### A child class gets the parent's methods

```python
class Animal:
    def __init__(self, name):
        self.name = name

    def eat(self):
        print(self.name, "is eating")

class Dog(Animal):
    def bark(self):
        print(self.name, "says woof")

d = Dog("Bruno")
d.eat()         # comes from Animal
d.bark()        # comes from Dog
```

```output
Bruno is eating
Bruno says woof
```

`Dog(Animal)` means that a dog is an animal. We did not write `eat` in `Dog`, but Bruno can still eat.

### Override: replace a parent's method

```python
class Animal:
    def sound(self):
        return "some sound"

class Cat(Animal):
    def sound(self):
        return "meow"

class Fish(Animal):
    pass            # keeps the parent's version

print(Cat().sound())
print(Fish().sound())
```

```output
meow
some sound
```

`Cat` has its own `sound`, so that one is used. `Fish` has none, so Python uses the one from `Animal`.

### Check the family of an object

```python
class Vehicle:
    pass

class Car(Vehicle):
    pass

my_car = Car()
print(isinstance(my_car, Car))
print(isinstance(my_car, Vehicle))
print(issubclass(Car, Vehicle))
print(isinstance(my_car, str))
```

```output
True
True
True
False
```

`isinstance` asks "is this object one of these?". A car is a `Car` and also a `Vehicle`, but not a `str` (text).

### Several levels

```python
class Vehicle:
    def start(self):
        print("starting")

class Car(Vehicle):
    def open_boot(self):
        print("boot open")

class ElectricCar(Car):
    def charge(self):
        print("charging")

e = ElectricCar()
e.charge()
e.open_boot()
e.start()
```

```output
charging
boot open
starting
```

The electric car can charge (its own), open the boot (from `Car`) and start (from `Vehicle`).

### Two parents

```python
class Camera:
    def take_photo(self):
        print("photo taken")

class Phone:
    def call(self, number):
        print("calling", number)

class SmartPhone(Phone, Camera):
    pass

s = SmartPhone()
s.call("555-0100")
s.take_photo()
print([c.__name__ for c in SmartPhone.__mro__])
```

```output
calling 555-0100
photo taken
['SmartPhone', 'Phone', 'Camera', 'object']
```

The last line shows the order in which Python looks for a method: the class itself, then its parents from left to right.

### Use inheritance only for "is a"

A car **is a** vehicle, so inheritance fits. A car **has an** engine, so store the engine inside the car instead:

```python
class Engine:
    def start(self):
        print("engine running")

class Car:
    def __init__(self):
        self.engine = Engine()      # has an engine

    def start(self):
        self.engine.start()

Car().start()
```

```output
engine running
```

The car asks its engine to start. The engine is a part of the car, not its parent.

## [mistakes] Common mistakes

- **Forgetting `super().__init__()`** in subclasses (especially `nn.Module`).
- **Overriding a method and accidentally dropping parent behaviour** you still needed.
- **Inheriting just to reuse code** when composition fits better.
- **Deep hierarchies** that are hard to follow and change.
- **Using `type(x) == Base`** instead of `isinstance`, which breaks for subclasses.
- **Changing a method's signature** in a subclass so it can't substitute for the parent.

## [summary] Key takeaways

- A subclass inherits attributes and methods, and can add or override them.
- `super()` calls the next class in the MRO — use it to extend, not replace, parent behaviour.
- Frameworks (PyTorch, sklearn, Hugging Face) are built around subclassing base classes.
- Use inheritance for true "is-a" relationships; prefer composition otherwise.
