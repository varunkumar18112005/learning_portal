---
slug: abstraction
summary: Abstraction exposes what a component does while hiding how it does it. Abstract base classes and well-designed interfaces let you write code against "an LLM client" or "a vector store" and swap implementations freely — the backbone of maintainable AI systems.
difficulty: intermediate
minutes: 30
prerequisites: [polymorphism, encapsulation]
visualizations: []
next: decorators
tags: [python, oop, abstraction, abc, abstract base classes, interfaces, design]
practice:
  - q: "Define an abstract base class VectorStore with abstract methods add(ids, vectors) and search(vector, k). What happens if you instantiate a subclass that implements only add?"
    solution: "from abc import ABC, abstractmethod\nclass VectorStore(ABC):\n    @abstractmethod\n    def add(self, ids, vectors): ...\n    @abstractmethod\n    def search(self, vector, k): ...\nInstantiating a subclass missing search raises TypeError: Can't instantiate abstract class ... with abstract method search."
  - q: "An application calls the OpenAI and Anthropic SDKs directly in 30 places. Describe how abstraction would make switching providers easier."
    solution: "Define one interface, e.g. class LLMClient(ABC) with complete(messages, **opts) -> str (and maybe stream). Implement it once per provider (adapter classes) that translate to each SDK. Application code depends only on LLMClient; switching providers or adding a fallback becomes a config change, and tests can use a FakeLLMClient."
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

## [example] Worked example: testable sentiment service

```pysnippet
class SentimentModel(ABC):
    @abstractmethod
    def score(self, text: str) -> float: ...      # 0 = negative, 1 = positive

class KeywordModel(SentimentModel):               # cheap baseline
    def score(self, text):
        t = text.lower()
        return 0.9 if "great" in t else 0.1 if "awful" in t else 0.5

def route_review(text, model: SentimentModel):
    s = model.score(text)
    return "escalate" if s < 0.2 else "thank" if s > 0.8 else "ignore"
```

Production plugs in a fine-tuned transformer; tests plug in `KeywordModel` or a stub returning fixed scores to check each routing branch deterministically. `route_review` never changes.

## [python] In code

```python
from abc import ABC, abstractmethod
import math

class VectorStore(ABC):
    @abstractmethod
    def add(self, ids, vectors): ...
    @abstractmethod
    def search(self, vector, k=3): ...
    def __len__(self):                       # concrete method relying on the abstract interface
        return self.count()
    @abstractmethod
    def count(self): ...

class InMemoryStore(VectorStore):
    def __init__(self):
        self._data = {}
    def add(self, ids, vectors):
        self._data.update(zip(ids, vectors))
    def search(self, vector, k=3):
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))
        return sorted(self._data, key=lambda i: cos(vector, self._data[i]), reverse=True)[:k]
    def count(self):
        return len(self._data)

class Incomplete(VectorStore):
    def add(self, ids, vectors): pass

try:
    VectorStore()
except TypeError as e:
    print("abstract:", e)
try:
    Incomplete()
except TypeError as e:
    print("incomplete:", e)

store = InMemoryStore()
store.add(["cat", "dog", "car"], [[0.9, 0.1, 0.0], [0.8, 0.2, 0.1], [0.0, 0.1, 0.9]])
print("size:", len(store), " nearest to a pet-like vector:", store.search([1.0, 0.15, 0.0], k=2))

# Dependency injection: the pipeline depends only on abstractions
class LLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str) -> str: ...

class FakeLLM(LLMClient):
    """Deterministic stand-in for tests: no network, no cost."""
    def complete(self, prompt):
        return f"[answer based on {prompt.count('DOC')} docs]"

class RAGPipeline:
    def __init__(self, store: VectorStore, llm: LLMClient, embed):
        self.store, self.llm, self.embed = store, llm, embed
    def answer(self, question):
        ids = self.store.search(self.embed(question), k=2)
        prompt = "\n".join(f"DOC: {i}" for i in ids) + f"\nQ: {question}"
        return self.llm.complete(prompt)

toy_embed = lambda text: [text.count("a") + 0.1, text.count("o") + 0.1, text.count("r") + 0.1]
rag = RAGPipeline(store, FakeLLM(), toy_embed)
print(rag.answer("what animal says woof?"))
```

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
