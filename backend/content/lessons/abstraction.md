---
slug: abstraction
summary: "Abstraction shows what something does and hides how it does it. Learn abstract classes and how to swap one implementation for another."
difficulty: intermediate
minutes: 30
prerequisites: [polymorphism, encapsulation]
visualizations: []
next: decorators
tags: [python, oop, abstraction, abc, abstract base classes, interfaces, design]
practice:
  - q: "Define an abstract class Animal with an abstract method sound(). What happens if a child class forgets to write it?"
    solution: "from abc import ABC, abstractmethod\n\nclass Animal(ABC):\n    @abstractmethod\n    def sound(self):\n        pass\n\nCreating an object of that child class raises TypeError, so you notice the mistake straight away."
  - q: "Your program sends messages by email in 30 different places. How would abstraction make it easier to switch to SMS?"
    solution: "Write one class Messenger with a method send(text), and let the 30 places use only that. EmailMessenger and SmsMessenger each write their own send. To switch, you change the one line that creates the messenger."
  - q: "What's the difference between an ABC and a Protocol for defining an interface?"
    solution: "An ABC is nominal: implementations must inherit from it, and missing abstract methods are caught at instantiation time; it can also provide shared concrete methods. A Protocol is structural: any class with matching methods satisfies it without inheriting, checked by static type checkers. Use ABCs for frameworks you own with shared base logic; Protocols for describing interfaces of third-party or loosely coupled code."
interview:
  - q: "What's the difference between abstraction and encapsulation?"
    a: "Abstraction is about design: exposing a simplified model of what something does (an interface such as retrieve(query) -> docs) and hiding the complexity of how. Encapsulation is about protection: bundling state with methods and restricting direct access so the object's invariants hold. Abstraction decides what the interface is; encapsulation keeps the implementation behind it safe."
  - q: "How can abstraction go wrong?"
    a: "Over-abstraction: generic interfaces and layers created before there are two real implementations, making code harder to read and debug (the 'wrong abstraction' problem). Leaky abstractions: callers still need to know implementation details (e.g. a 'generic' LLM interface that ignores provider differences in tool calling or token limits). Good practice: abstract when you have concrete needs (multiple providers, testing), keep interfaces small, and allow escape hatches."
quiz:
  - kind: mcq
    prompt: "Instantiating a class that still has unimplemented @abstractmethod methods:"
    options: ["Works but warns", "Raises TypeError", "Returns None", "Calls the parent implementation"]
    answer: 1
    explanation: "ABCs enforce implementation of abstract methods."
  - kind: mcq
    prompt: "Abstraction primarily means:"
    options: ["Hiding how something works behind a simple interface of what it does", "Making all attributes private", "Inheriting from many classes", "Writing shorter code"]
    answer: 0
    explanation: "Focus on the essential interface."
  - kind: mcq
    prompt: "A 'fake' LLM client used in unit tests is possible because:"
    options: ["Tests don't need models", "Application code depends on an interface, not a concrete provider", "Python ignores types", "LLMs are deterministic"]
    answer: 1
    explanation: "Dependency on abstractions enables substitution."
  - kind: mcq
    prompt: "scikit-learn's estimator interface (fit/predict/transform) is an example of:"
    options: ["Name mangling", "Abstraction", "Multiple dispatch", "Memory management"]
    answer: 1
    explanation: "Uniform interface, hidden algorithms."
---

## [overview] What is abstraction?

**Abstraction** means presenting the **essential behaviour** of something and hiding the **implementation details**. Callers know *what* a component does; they don't need to know *how*.

You use abstractions constantly: `model.fit(X, y)` hides an optimisation algorithm; `open(path)` hides the file system; an HTTP client hides sockets and TLS.

In Python, interfaces are expressed with:

- **Abstract base classes** (`abc.ABC` + `@abstractmethod`): a base class that can't be instantiated until subclasses implement the required methods.
- **Protocols** (`typing.Protocol`): structural interfaces (see polymorphism).
- **Plain functions and modules** with clear signatures — often the simplest abstraction.

## [why] Why this matters for AI engineers

AI systems are full of swappable components:

| Abstraction | Implementations |
|---|---|
| LLM client | OpenAI, Anthropic, local Llama, a fake for tests |
| Embedding model | sentence-transformers, API embeddings |
| Vector store | FAISS, pgvector, Pinecone, in-memory |
| Retriever | BM25, dense, hybrid |
| Model registry / storage | local disk, S3, MLflow |

Coding against abstractions lets you change providers, add fallbacks, A/B test components and **unit-test without calling paid APIs**. Frameworks like LangChain and LlamaIndex are, at their core, collections of such abstractions.

## [intuition] The intuition

A power socket is an abstraction. Every appliance knows the interface (plug shape, voltage); none knows whether the electricity comes from solar, wind or coal. The power company can change sources without anyone rewiring their kettle. Your code should plug into interfaces the same way.

## [technical] How it works

### Abstract base classes

```pysnippet
from abc import ABC, abstractmethod

class LLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str, max_tokens: int = 256) -> str:
        """Return the model's completion for prompt."""

    def complete_many(self, prompts):            # concrete method shared by all
        return [self.complete(p) for p in prompts]

class EchoClient(LLMClient):
    def complete(self, prompt, max_tokens=256):
        return prompt[:max_tokens]
```

- `LLMClient()` raises `TypeError` — it's abstract.
- Subclasses must implement every `@abstractmethod` before they can be instantiated.
- ABCs can include shared concrete methods (template method pattern).

### Dependency inversion

High-level code (your RAG pipeline) should depend on abstractions (`Retriever`, `LLMClient`), and concrete implementations should be **injected**:

```pysnippet
class RAGPipeline:
    def __init__(self, retriever: Retriever, llm: LLMClient):
        self.retriever, self.llm = retriever, llm
```

Configuration decides which implementations to plug in; tests plug in fakes.

### Adapters

To fit a third-party SDK to your interface, write an **adapter** class that translates calls. This contains vendor-specific code in one place.

### Designing good abstractions

- **Small interfaces**: a few methods that capture the essential behaviour.
- **Abstract over real variation**: wait until you have (or clearly will have) two implementations.
- **Avoid leaky abstractions**: if callers need provider-specific details, expose them deliberately (e.g. an `extra` options dict) rather than pretending they don't exist.
- **Name by role** (`Retriever`), not by implementation (`FaissThing`).

### Levels of abstraction in code

Functions should read at one level: `train()` calls `load_data()`, `build_model()`, `fit()`, `evaluate()` — not a mix of high-level steps and low-level tensor reshaping.

## [example] Worked example: every shape must have an area

```python
from abc import ABC, abstractmethod

class Shape(ABC):
    @abstractmethod
    def area(self):
        """Every shape must answer this."""

    def describe(self):
        return f"{type(self).__name__} with area {self.area()}"

class Square(Shape):
    def __init__(self, side):
        self.side = side

    def area(self):
        return self.side ** 2

class Triangle(Shape):
    def __init__(self, base, height):
        self.base = base
        self.height = height

    def area(self):
        return self.base * self.height / 2

for shape in [Square(4), Triangle(6, 3)]:
    print(shape.describe())
```

```output
Square with area 16
Triangle with area 9.0
```

`Shape` says **what** every shape must do. Each child class decides **how**. `describe` works for all of them.

## [python] Programs for abstraction

### You cannot create an object from an abstract class

```python
from abc import ABC, abstractmethod

class Vehicle(ABC):
    @abstractmethod
    def start(self):
        pass

try:
    Vehicle()
except TypeError:
    print("Vehicle is only a plan, so it cannot be created")
```

```output
Vehicle is only a plan, so it cannot be created
```

### Forgetting a required method is caught early

```python
from abc import ABC, abstractmethod

class Vehicle(ABC):
    @abstractmethod
    def start(self):
        pass

class Car(Vehicle):
    def start(self):
        print("turning the key")

class Bicycle(Vehicle):
    pass                    # start() is missing

Car().start()
try:
    Bicycle()
except TypeError:
    print("Bicycle must have a start() method first")
```

```output
turning the key
Bicycle must have a start() method first
```

### Hide the steps behind one simple method

```python
class CoffeeMachine:
    def make_coffee(self):          # the only method a user needs
        self._heat_water()
        self._grind_beans()
        print("coffee is ready")

    def _heat_water(self):
        print("heating water")

    def _grind_beans(self):
        print("grinding beans")

CoffeeMachine().make_coffee()
```

```output
heating water
grinding beans
coffee is ready
```

You press one button. How the machine works inside can change later without affecting you.

### Swap one implementation for another

```python
from abc import ABC, abstractmethod

class Storage(ABC):
    @abstractmethod
    def save(self, name, text):
        pass

    @abstractmethod
    def load(self, name):
        pass

class MemoryStorage(Storage):
    def __init__(self):
        self.data = {}

    def save(self, name, text):
        self.data[name] = text

    def load(self, name):
        return self.data[name]

class FileStorage(Storage):
    def save(self, name, text):
        with open(name + ".txt", "w", encoding="utf-8") as file:
            file.write(text)

    def load(self, name):
        with open(name + ".txt", encoding="utf-8") as file:
            return file.read()

def write_note(storage):
    storage.save("note", "buy milk")
    return storage.load("note")

print("memory:", write_note(MemoryStorage()))
print("file:  ", write_note(FileStorage()))
```

```output
memory: buy milk
file:   buy milk
```

`write_note` depends only on `Storage`, so it works with both and with any storage you add later.

## [mistakes] Common mistakes

- **Premature abstraction**: interfaces with a single implementation and no foreseeable second one.
- **Huge interfaces** that every implementation must stub out.
- **Leaky abstractions** that force callers to check which implementation they have.
- **Hard-coding concrete classes deep inside code** instead of injecting them, making testing hard.
- **Abstracting away important differences** (cost, latency, context length) that callers must consider.

## [summary] Key takeaways

- Abstraction exposes *what* a component does and hides *how*.
- ABCs enforce required methods and can share concrete logic; Protocols describe interfaces structurally.
- Depend on abstractions and inject implementations: swap providers, add fallbacks, test with fakes.
- Keep interfaces small, abstract over real variation, and avoid leaky abstractions.
