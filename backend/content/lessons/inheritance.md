---
slug: inheritance
summary: Inheritance lets a class reuse and extend another class's behaviour. It is how you build PyTorch models (subclassing nn.Module), custom scikit-learn transformers and exception hierarchies — and knowing super(), method overriding and the MRO keeps it from turning messy.
difficulty: intermediate
minutes: 35
prerequisites: [python-oop]
visualizations: []
next: polymorphism
tags: [python, oop, inheritance, super, override, mro, mixins, nn.Module]
practice:
  - q: "Create a base class Tokenizer with tokenize(text) raising NotImplementedError, and a subclass WhitespaceTokenizer that implements it. What happens if you call tokenize on the base class?"
    solution: "class Tokenizer:\n    def tokenize(self, text):\n        raise NotImplementedError\nclass WhitespaceTokenizer(Tokenizer):\n    def tokenize(self, text):\n        return text.split()\nCalling Tokenizer().tokenize('x') raises NotImplementedError, signalling subclasses must override it."
  - q: "A subclass defines __init__ but forgets to call super().__init__(). In PyTorch, what error do you get when assigning a layer, and why?"
    solution: "AttributeError: cannot assign module before Module.__init__() call. nn.Module.__init__ sets up internal registries (_parameters, _modules, _buffers); without it, nn.Module.__setattr__ has nowhere to register submodules."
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

**Inheritance** creates a new class (the **subclass** or child) from an existing one (the **base class** or parent). The child gets all the parent's attributes and methods, and can **add** new ones or **override** existing ones.

```pysnippet
class Animal:
    def __init__(self, name):
        self.name = name
    def speak(self):
        return "..."

class Dog(Animal):                 # Dog inherits from Animal
    def speak(self):               # override
        return f"{self.name} says woof"

Dog("Rex").speak()                 # 'Rex says woof'
```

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
    def log(self, msg): print(f"[{type(self).__name__}] {msg}")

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

## [example] Worked example: a family of text preprocessors

```pysnippet
class Preprocessor:
    def __call__(self, text):
        return self.process(text.strip())      # template method
    def process(self, text):
        raise NotImplementedError

class Lowercase(Preprocessor):
    def process(self, text):
        return text.lower()

class RemoveDigits(Preprocessor):
    def process(self, text):
        return "".join(c for c in text if not c.isdigit())
```

Every preprocessor gets the shared `strip()` behaviour from the base `__call__`, and implements only its own `process`. A pipeline can hold any list of `Preprocessor` objects and call each — which leads directly to polymorphism, the next lesson.

## [python] In code

```python
class Preprocessor:
    """Base class: strips text, then delegates to process()."""
    def __call__(self, text):
        return self.process(text.strip())
    def process(self, text):
        raise NotImplementedError(f"{type(self).__name__} must implement process()")

class Lowercase(Preprocessor):
    def process(self, text):
        return text.lower()

class RemoveDigits(Preprocessor):
    def process(self, text):
        return "".join(c for c in text if not c.isdigit())

class LowercaseNoDigits(Lowercase):
    def process(self, text):
        return RemoveDigits().process(super().process(text))   # extend the parent

text = "  Model V2 Released In 2024  "
for step in (Lowercase(), RemoveDigits(), LowercaseNoDigits()):
    print(f"{type(step).__name__:18s} -> {step(text)!r}")
try:
    Preprocessor()(text)
except NotImplementedError as e:
    print("error:", e)

# super().__init__ and extending behaviour
class Base:
    def __init__(self, name):
        self.name = name
    def describe(self):
        return f"model {self.name}"

class Classifier(Base):
    def __init__(self, name, n_classes):
        super().__init__(name)
        self.n_classes = n_classes
    def describe(self):
        return super().describe() + f" with {self.n_classes} classes"

clf = Classifier("resnet", 10)
print(clf.describe(), isinstance(clf, Base), issubclass(Classifier, Base))

# MRO with cooperative super() calls
class A:
    def hi(self): return "A"
class B(A):
    def hi(self): return "B" + super().hi()
class C(A):
    def hi(self): return "C" + super().hi()
class D(B, C):
    pass
print(D().hi(), [k.__name__ for k in D.__mro__])

# Exception hierarchy
class PipelineError(Exception): pass
class DataValidationError(PipelineError): pass
class ModelLoadError(PipelineError): pass
for err in (DataValidationError("bad column"), ModelLoadError("missing weights")):
    try:
        raise err
    except PipelineError as e:
        print(f"caught {type(e).__name__}: {e}")
```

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
