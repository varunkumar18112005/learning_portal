---
slug: langchain
summary: LangChain is a popular framework for composing LLM applications from standard building blocks. These include chat models, prompt templates, output parsers, document loaders, text splitters, embeddings, vector stores, retrievers and tools, all composed with the Runnable interface and LCEL pipes. Learn what each abstraction does, building chains and RAG pipelines, streaming and batching, tracing with LangSmith, and when a framework helps or adds needless indirection. The Runnable and pipe mechanics are rebuilt in plain Python so the magic is visible.
difficulty: intermediate
minutes: 40
prerequisites: [prompt-engineering, rag, function-calling]
visualizations: [rag-pipeline]
next: langgraph
tags: [langchain, lcel, runnables, prompt templates, output parsers, retrievers, chains, langsmith, frameworks, rag pipeline]
practice:
  - q: "What does the pipe operator do in `prompt | model | parser`?"
    solution: "It composes Runnables into a RunnableSequence: the output of each step becomes the input of the next. The prompt template turns a dict into messages, the chat model turns messages into an AI message, and the parser turns that into a string or structured object. The composed chain is itself a Runnable, so it supports .invoke, .batch, .stream and async variants, and can be nested in larger chains."
  - q: "When might you skip LangChain and call the model SDK directly?"
    solution: "For simple apps (a few prompts, one provider), when you need fine control over provider-specific features (new API parameters, caching, tool-use details) that the abstraction lags behind, when debugging indirection costs more than the abstraction saves, or for performance-critical paths. Frameworks help most when you need many integrations (loaders, vector stores), swap providers often, or want built-in tracing and evaluation tooling."
interview:
  - q: "Explain how you would implement a RAG chain in LangChain and what you would watch out for."
    a: "Load documents with loaders, split them with RecursiveCharacterTextSplitter (keeping metadata), embed them and store them in a vector store (FAISS, PGVector or Qdrant), then expose `vectorstore.as_retriever(search_kwargs={'k': 8})`, optionally wrapped in a hybrid or ensemble retriever and a reranking compressor. Build the chain with LCEL: `{'context': retriever | format_docs, 'question': RunnablePassthrough()} | prompt | llm | StrOutputParser()`, and return the sources alongside the answer for citations. Watch out for: matching the chat template and system prompt, chunk metadata for citations, token limits when formatting the context, async and streaming support end to end, pinning library versions (APIs change quickly), provider-specific features hidden by the abstraction, and tracing (LangSmith or OpenTelemetry) to debug intermediate steps. Evaluate retrieval and answers with an eval set."
quiz:
  - kind: mcq
    prompt: "In LangChain, a Runnable supports:"
    options: ["Only invoke", "invoke, batch, stream (and async variants)", "Only training", "Only embeddings"]
    answer: 1
    explanation: "Uniform interface."
  - kind: mcq
    prompt: "An output parser:"
    options: ["Calls the model", "Converts model output into a string or structured object", "Splits documents", "Stores vectors"]
    answer: 1
    explanation: "e.g. StrOutputParser, JSON/Pydantic parsers."
  - kind: mcq
    prompt: "RunnablePassthrough is used to:"
    options: ["Skip the model", "Pass the input through unchanged (e.g. the question alongside retrieved context)", "Cache results", "Stream tokens"]
    answer: 1
    explanation: "Common in RAG input maps."
---

## [overview] What is LangChain?

A Python/JS framework with standard interfaces and many integrations for LLM apps.

| Abstraction | Purpose |
|---|---|
| Chat models | uniform interface to providers (`ChatAnthropic`, `ChatOpenAI`, local models) |
| Prompt templates | parameterised messages |
| Output parsers / structured output | strings, JSON, Pydantic objects |
| Document loaders | PDFs, web pages, databases, SaaS apps |
| Text splitters | chunking |
| Embeddings + vector stores | indexing |
| Retrievers | `get_relevant_documents`-style search (vector, BM25, ensemble, multi-query) |
| Tools | functions the model can call |
| **Runnables / LCEL** | composition with `|`, `invoke/batch/stream`, parallel maps |
| LangGraph | stateful agent/workflow graphs (next lesson) |
| LangSmith | tracing, datasets, evaluation |

## [why] Why this matters for AI engineers

- LangChain is widely used in tutorials, startups and enterprises — you'll read and maintain LangChain code.
- Its abstractions (retrievers, loaders, tool schemas) map directly onto **concepts you need anyway**.
- Knowing what happens under the hood lets you **debug** chains and decide when to drop to raw SDKs.

## [intuition] The intuition

LangChain is like LEGO for LLM apps: standard bricks (prompt, model, parser, retriever) that snap together with a common connector (the Runnable interface and `|`). It's quick to build with — but if you need a custom shape, sometimes it's simpler to carve it yourself.

## [technical] How it works

### LCEL

- `a | b` → `RunnableSequence`; dict literals → `RunnableParallel` (run branches on the same input).
- `RunnableLambda(fn)` wraps any function; `RunnablePassthrough()` forwards input; `.assign()` adds keys.
- All Runnables get `.invoke`, `.batch` (concurrency), `.stream` (token streaming through the chain), async `ainvoke/astream`, `.with_retry()`, `.with_fallbacks()`, config/callbacks for tracing.

```pysnippet
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
llm = ChatAnthropic(model="claude-sonnet-5-5", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer only from the context. Cite sources as [n]. Say 'not found' if missing."),
    ("human", "Context:\n{context}\n\nQuestion: {question}")])
format_docs = lambda docs: "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
rag_chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
print(rag_chain.invoke("How many days of leave do I get?"))
for chunk in rag_chain.stream("Can I carry leave over?"):
    print(chunk, end="")
```

## [simple] A simple program to start with

LangChain joins steps together: the result of one step goes into the next.

```python
def make_prompt(topic):
    return "Explain " + topic + " in one sentence."

def model(prompt):
    return "  (answer to: " + prompt + ")  "        # a pretend model

def clean(text):
    return text.strip()

result = "rain"
for step in [make_prompt, model, clean]:
    result = step(result)

print(result)
```

```output
(answer to: Explain rain in one sentence.)
```

**What it does:** "rain" goes through three steps. In LangChain you write the same chain as `prompt | model | parser`.

## [example] Worked example: data flow through a chain

Input `"How many leave days?"` → parallel map: `context` branch runs retriever → 4 Documents → `format_docs` → one string; `question` branch passes the string through → dict `{context, question}` → prompt → list of messages → model → `AIMessage` → parser → plain string.

## [python] In code

### Build a chain with LangChain

Install it first with `pip install langchain-core langchain-anthropic`, and set the `ANTHROPIC_API_KEY` environment variable.

```python
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("Explain {topic} to a beginner in two sentences.")
model = ChatAnthropic(model="claude-sonnet-5-6")

chain = prompt | model | StrOutputParser()
print(chain.invoke({"topic": "recursion"}))
```

The `|` joins the steps: fill in the prompt, ask the model, keep only the text of the answer.

## [python_full] How it works inside

Below is the core of LangChain in plain Python, so you can run it in the browser without an API key.

```python
# Rebuilding the core of LCEL in plain Python: Runnables, |, parallel maps, passthrough, batch, stream, fallbacks
import re

class Runnable:
    def invoke(self, x):
        raise NotImplementedError
    def __or__(self, other):
        return Sequence(self, to_runnable(other))
    def __ror__(self, other):
        return Sequence(to_runnable(other), self)
    def batch(self, xs):
        return [self.invoke(x) for x in xs]
    def stream(self, x):
        yield self.invoke(x)
    def with_fallbacks(self, fallbacks):
        return Fallbacks(self, fallbacks)
class Lambda(Runnable):
    def __init__(self, fn, name=None):
        self.fn, self.name = fn, name or fn.__name__
    def invoke(self, x):
        return self.fn(x)
class Sequence(Runnable):
    def __init__(self, *steps):
        self.steps = [s for st in steps for s in (st.steps if isinstance(st, Sequence) else [st])]
    def invoke(self, x):
        for s in self.steps:
            x = s.invoke(x)
        return x
    def stream(self, x):
        for s in self.steps[:-1]:
            x = s.invoke(x)
        yield from self.steps[-1].stream(x)
class Parallel(Runnable):
    def __init__(self, branches):
        self.branches = {k: to_runnable(v) for k, v in branches.items()}
    def invoke(self, x):
        return {k: r.invoke(x) for k, r in self.branches.items()}
class Passthrough(Runnable):
    def invoke(self, x):
        return x
class Fallbacks(Runnable):
    def __init__(self, primary, fallbacks):
        self.options = [primary] + list(fallbacks)
    def invoke(self, x):
        for r in self.options:
            try:
                return r.invoke(x)
            except Exception as e:
                last = e
        raise last
def to_runnable(x):
    if isinstance(x, Runnable):
        return x
    if isinstance(x, dict):
        return Parallel(x)
    if callable(x):
        return Lambda(x)
    raise TypeError(x)

# Components
DOCS = ["Annual leave is 25 days per year.", "Up to 5 unused days can be carried over.", "The office closes on public holidays."]
def retriever(q):
    qw = set(re.findall(r"\w+", q.lower()))
    return sorted(DOCS, key=lambda d: -len(qw & set(re.findall(r"\w+", d.lower()))))[:2]
format_docs = lambda docs: "\n".join(f"[{i}] {d}" for i, d in enumerate(docs, 1))
prompt = Lambda(lambda v: [("system", "Answer from the context and cite [n]."), ("human", f"Context:\n{v['context']}\n\nQuestion: {v['question']}")], "prompt")
class FakeChatModel(Runnable):
    """Offline stand-in for a chat model: answers with the best-matching context line (a real model would generate)."""
    def __init__(self, fail=False):
        self.fail = fail
    def invoke(self, messages):
        if self.fail:
            raise RuntimeError("provider overloaded")
        human = messages[-1][1]
        ctx, q = human.split("\n\nQuestion: ")
        lines = ctx.split("\n")[1:]
        best = max(lines, key=lambda l: len(set(q.lower().split()) & set(l.lower().split())))
        return {"role": "ai", "content": f"{best[4:]} {best[:3]}"}
    def stream(self, messages):
        for word in self.invoke(messages)["content"].split():
            yield word + " "
parser = Lambda(lambda msg: msg["content"] if isinstance(msg, dict) else msg, "parser")

model = FakeChatModel(fail=True).with_fallbacks([FakeChatModel()])          # primary fails -> fallback
chain = {"context": Lambda(retriever) | format_docs, "question": Passthrough()} | prompt | model | parser
print("steps:", [getattr(s, "name", type(s).__name__) for s in chain.steps])
print("invoke:", chain.invoke("How many days of annual leave?"))
print("batch:", chain.batch(["Can unused days be carried over?", "When does the office close?"]))
stream_chain = {"context": Lambda(retriever) | format_docs, "question": Passthrough()} | prompt | FakeChatModel()
print("stream:", "|".join(stream_chain.stream("How many days of annual leave?")))
```

## [mistakes] Common mistakes

- **Copying outdated tutorials** — APIs changed a lot; pin versions and read current docs.
- **Deep chains you can't debug** — enable tracing (LangSmith/OpenTelemetry) and test components individually.
- **Hiding provider features** (caching, tool details, structured outputs) behind lowest-common-denominator wrappers.
- **Ignoring async/streaming** end to end, causing blocking servers.
- **Using LangChain for trivial apps** where 30 lines of SDK code are clearer.

## [summary] Key takeaways

- LangChain provides standard interfaces and integrations: models, prompts, parsers, loaders, splitters, vector stores, retrievers, tools.
- LCEL composes Runnables with `|` and dict maps, giving invoke/batch/stream/fallbacks for free.
- A RAG chain is `{context: retriever | format, question: passthrough} | prompt | llm | parser`.
- Use it when integrations and tooling help; drop to SDKs when control and clarity matter more.
