---
slug: llamaindex
summary: LlamaIndex is a data framework for connecting LLMs to your data. Learn its pipeline (readers and LlamaHub, Documents to Nodes via node parsers, ingestion pipelines with transformations and caching, indexes such as VectorStoreIndex, retrievers, postprocessors, response synthesisers, query engines and chat engines), routers and sub-question engines, agents and Workflows, and how it compares with LangChain. The Document → Node → Index → Retriever → Synthesiser pipeline is rebuilt in plain Python, including refine and tree-summarise modes.
difficulty: intermediate
minutes: 40
prerequisites: [rag, chunking, langchain]
visualizations: [rag-pipeline]
next: mcp
tags: [llamaindex, rag framework, nodes, node parser, vectorstoreindex, query engine, response synthesizer, refine, tree summarize, ingestion pipeline, workflows]
practice:
  - q: "What is the difference between a Document and a Node in LlamaIndex?"
    solution: "A Document is a source unit, such as a file, page or database row, with text and metadata. Node parsers split Documents into Nodes (chunks) that inherit metadata and keep relationships (source document, previous and next nodes, parent and child). Nodes are what get embedded, indexed and retrieved, and their relationships enable features like windowed context and auto-merging retrieval."
  - q: "Compare the 'compact', 'refine' and 'tree_summarize' response modes."
    solution: "compact: stuff as many retrieved chunks as fit into each prompt, then refine across prompts if needed — the default, with few LLM calls. refine: go chunk by chunk, producing an answer and then refining it with each further chunk — thorough, but many sequential calls. tree_summarize: answer or summarise groups of chunks, then recursively combine the partial answers in a tree — good for summarisation over many chunks, and parallelisable."
interview:
  - q: "When would you choose LlamaIndex over LangChain, or neither?"
    a: "LlamaIndex shines for data-centric RAG: many loaders (LlamaHub, LlamaParse for complex PDFs), rich node parsing and relationships, advanced retrieval (auto-merging, sentence windows, recursive or hierarchical retrieval, sub-question decomposition, routers over multiple indexes), and response synthesis modes. LangChain or LangGraph are broader for general LLM app composition, tool-heavy agents and graph orchestration. Many teams mix them, e.g. LlamaIndex for ingestion and retrieval behind a LangGraph agent. Choose neither for simple apps, or when you need full control and minimal dependencies: a vector database client and model SDK with a few hundred lines of your own code is often easier to debug and maintain. Decide based on the features you need, the team's familiarity and evaluation results, and pin versions either way."
quiz:
  - kind: mcq
    prompt: "In LlamaIndex, a QueryEngine combines:"
    options: ["Tokenizer and GPU", "A retriever, optional postprocessors and a response synthesiser", "Only an LLM", "A database and a cache"]
    answer: 1
    explanation: "Retrieve → postprocess → synthesise."
  - kind: mcq
    prompt: "The sub-question query engine:"
    options: ["Splits a complex question into sub-questions over different data sources, then combines answers", "Shortens documents", "Trains embeddings", "Caches queries"]
    answer: 0
    explanation: "Decomposition for multi-source questions."
  - kind: mcq
    prompt: "Sentence-window retrieval:"
    options: ["Retrieves whole documents", "Retrieves single sentences but returns surrounding sentences as context", "Uses only BM25", "Skips embeddings"]
    answer: 1
    explanation: "Precise match + context."
---

## [overview] What is LlamaIndex?

A framework focused on **ingesting, indexing and querying data with LLMs**.

| Stage | Components |
|---|---|
| Load | Readers (`SimpleDirectoryReader`), LlamaHub connectors, LlamaParse |
| Transform | Node parsers (sentence, token, semantic, hierarchical, Markdown), metadata extractors, embeddings — in an `IngestionPipeline` with caching and docstore dedup |
| Index | `VectorStoreIndex`, `SummaryIndex`, `KeywordTableIndex`, property-graph indexes; external vector stores |
| Retrieve | retrievers (vector, BM25, fusion, auto-merging, recursive), node postprocessors (rerankers, similarity cutoff, time weighting) |
| Synthesise | response synthesisers (`compact`, `refine`, `tree_summarize`, `accumulate`) |
| Query | `QueryEngine`, `ChatEngine` (memory), routers, sub-question engine |
| Agents | function-calling agents, Workflows (event-driven orchestration) |
| Evaluate | faithfulness/relevancy evaluators, retrieval evaluators |

## [why] Why this matters for AI engineers

- Many production RAG systems use LlamaIndex for **ingestion and advanced retrieval** patterns.
- Its concepts (nodes with relationships, response modes, sub-question decomposition) are useful **design vocabulary** even without the library.
- Knowing what each component does makes it easier to debug quality issues in framework-based RAG.

## [intuition] The intuition

LlamaIndex is a librarian's toolkit: it catalogues your documents (loaders, parsers), shelves them in smart ways (indexes), finds the right pages when asked (retrievers), and writes an answer from those pages using one of several reading strategies (synthesisers) — skim everything at once, read page by page refining the answer, or summarise in layers.

## [technical] How it works

```pysnippet
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.llms.anthropic import Anthropic
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
Settings.llm = Anthropic(model="claude-sonnet-5-5")
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
docs = SimpleDirectoryReader("handbook/").load_data()
index = VectorStoreIndex.from_documents(docs, transformations=[SentenceSplitter(chunk_size=512, chunk_overlap=64)])
qe = index.as_query_engine(similarity_top_k=6, response_mode="compact",
                           node_postprocessors=[SimilarityPostprocessor(similarity_cutoff=0.5)])
resp = qe.query("How many days of annual leave do employees get?")
print(resp.response)
print([n.node.metadata.get("file_name") for n in resp.source_nodes])
chat = index.as_chat_engine(chat_mode="condense_plus_context")   # rewrites follow-ups into standalone queries
```

Advanced retrieval: **sentence window** (embed sentences, return neighbours), **auto-merging** (retrieve leaf chunks, merge into parent when many siblings match), **recursive retrieval** (summaries → underlying chunks/tables), **router** (choose index by question type), **sub-question** (decompose across sources).

## [simple] A simple program to start with

LlamaIndex reads your documents, makes an index and finds the part that answers a question.

```python
documents = ["Our shop opens at 9.", "We deliver on Mondays."]

index = {}
for number, text in enumerate(documents):
    for word in text.lower().strip(".").split():
        index.setdefault(word, set()).add(number)

print("Word 'opens' is in document", index["opens"])
print("Word 'deliver' is in document", index["deliver"])
print("Answer from:", documents[list(index["deliver"])[0]])
```

```output
Word 'opens' is in document {0}
Word 'deliver' is in document {1}
Answer from: We deliver on Mondays.
```

**What it does:** The index is like the one at the back of a book: for each word, it says where to look. LlamaIndex uses the meaning of the text, not only single words.

## [example] Worked example: LLM calls per response mode

10 retrieved chunks of 400 tokens, context budget 2,000 tokens per call: compact → packs 4 chunks per call → 3 calls (first answer + 2 refinements). refine → 10 sequential calls. tree_summarize with fan-in 4 → 3 leaf calls + 1 root call = 4 calls (leaves in parallel).

## [python] In code

### Ask questions about your own files

Install it first with `pip install llama-index llama-index-llms-anthropic llama-index-embeddings-huggingface`, and set the `ANTHROPIC_API_KEY` environment variable. Put some text or PDF files in a folder called `docs`.

```python
from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic

Settings.llm = Anthropic(model="claude-sonnet-5-6")
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

documents = SimpleDirectoryReader("docs").load_data()       # 1. read the files
index = VectorStoreIndex.from_documents(documents)          # 2. make them searchable
engine = index.as_query_engine(similarity_top_k=3)          # 3. use the 3 best pieces

answer = engine.query("How many days of leave do I get?")
print(answer)
for source in answer.source_nodes:
    print("from:", source.node.metadata.get("file_name"))
```

## [python_full] How it works inside

Below is the steps LlamaIndex performs, in plain Python that runs in the browser.

```python
import re, math, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Documents -> Nodes (with relationships) -> Index -> Retriever -> Postprocessor -> Synthesiser
class Document:
    def __init__(self, text, metadata):
        self.text, self.metadata = text, metadata
class Node:
    def __init__(self, text, metadata, doc_id, idx):
        self.text, self.metadata, self.doc_id, self.idx = text, metadata, doc_id, idx
        self.prev = self.next = None
def sentence_splitter(docs, max_words=20):
    nodes = []
    for d_i, d in enumerate(docs):
        sents, cur, doc_nodes = re.split(r"(?<=\.)\s+", d.text), [], []
        for s in sents:
            if cur and len(" ".join(cur + [s]).split()) > max_words:
                doc_nodes.append(" ".join(cur))
                cur = []
            cur.append(s)
        doc_nodes.append(" ".join(cur))
        made = [Node(t, dict(d.metadata), d_i, i) for i, t in enumerate(doc_nodes)]
        for a, b in zip(made, made[1:]):
            a.next, b.prev = b, a                # relationships
        nodes += made
    return nodes
class VectorStoreIndex:
    def __init__(self, nodes):
        self.nodes = nodes
        self.vec = TfidfVectorizer().fit([n.text for n in nodes])
        self.M = self.vec.transform([n.text for n in nodes])
    def as_retriever(self, top_k=3):
        def retrieve(q):
            s = (self.M @ self.vec.transform([q]).T).toarray().ravel()
            return [(self.nodes[i], float(s[i])) for i in np.argsort(-s)[:top_k]]
        return retrieve
def similarity_cutoff(results, cutoff=0.1):
    return [(n, s) for n, s in results if s >= cutoff]

calls = []
def llm(prompt):                                     # stand-in LLM: records the call and returns the most query-relevant sentence
    calls.append(len(prompt.split()))
    q = prompt.split("Question:")[-1]
    ctx = prompt.split("Context:")[-1].split("Question:")[0]
    existing = prompt.split("Existing answer:")[1].split("Context:")[0] if "Existing answer:" in prompt else ""
    sents = [s.strip() for s in re.split(r"(?<=\.)\s+", ctx + " " + existing) if s.strip()]   # refine keeps the old answer in play
    return max(sents, key=lambda s: len(set(q.lower().split()) & set(s.lower().split()))) if sents else ""
def synthesise(query, nodes, mode="compact", budget_words=40, fan_in=2):
    texts = [n.text for n in nodes]
    if mode == "refine":
        answer = ""
        for t in texts:
            answer = llm(f"Existing answer: {answer} Context: {t} Question: {query}")
        return answer
    if mode == "compact":
        packs, cur = [], ""
        for t in texts:
            if cur and len((cur + " " + t).split()) > budget_words:
                packs.append(cur)
                cur = ""
            cur = (cur + " " + t).strip()
        packs.append(cur)
        answer = ""
        for p in packs:
            answer = llm(f"Existing answer: {answer} Context: {p} Question: {query}")
        return answer
    if mode == "tree_summarize":
        level = texts
        while len(level) > 1:
            level = [llm(f"Context: {' '.join(level[i:i + fan_in])} Question: {query}") for i in range(0, len(level), fan_in)]
        return level[0]

docs = [Document("Annual leave is 25 days per year. Leave requests go through the HR portal. Managers approve within 3 days. "
                 "Up to 5 unused days carry over. Carry-over expires on 31 March.", {"file": "leave.md"}),
        Document("Remote work is allowed 3 days per week. Core hours are 10 to 4. Equipment is provided by IT. "
                 "Home office allowance is 300 USD per year.", {"file": "remote.md"})]
nodes = sentence_splitter(docs)
print(f"{len(docs)} documents -> {len(nodes)} nodes; node 1 metadata {nodes[1].metadata}, prev='{nodes[1].prev.text[:25]}...'")
retriever = VectorStoreIndex(nodes).as_retriever(top_k=4)
query = "How many unused leave days carry over?"
results = similarity_cutoff(retriever(query))
print("retrieved:", [(n.metadata["file"], round(s, 2)) for n, s in results])
for mode in ["compact", "refine", "tree_summarize"]:
    calls.clear()
    ans = synthesise(query, [n for n, _ in results], mode)
    print(f"{mode:15s} -> {ans!r}  ({len(calls)} LLM calls, {sum(calls)} prompt words)")

# Worked example: calls per mode for 10 chunks x 400 tokens with a 2,000-token budget
per_call = 2000 // 400 - 1                                   # leave room for the question and existing answer -> 4 chunks
print(f"\n10 chunks: compact {math.ceil(10 / per_call)} calls, refine 10 calls, tree_summarize (fan-in 4) {math.ceil(10 / 4)} + 1 = {math.ceil(10 / 4) + 1} calls")
```

## [mistakes] Common mistakes

- **Default chunking and top_k everywhere** without evaluation.
- **Losing metadata** during parsing → no citations or filters.
- **Using refine mode for latency-sensitive apps** (many sequential calls).
- **Re-ingesting unchanged documents** — use the ingestion pipeline's cache/docstore.
- **Mixing global `Settings` across components** unintentionally (e.g. different embed models for indexing vs querying).
- **Version drift** — pin versions; APIs evolve quickly.

## [summary] Key takeaways

- LlamaIndex structures RAG as Documents → Nodes → Indexes → Retrievers → Postprocessors → Synthesisers → Query/Chat engines.
- Nodes carry metadata and relationships that power advanced retrieval (sentence windows, auto-merging, recursive).
- Response modes trade LLM calls for thoroughness: compact, refine, tree_summarize.
- Use it for data-heavy RAG; combine with other frameworks or plain SDKs as needed, and always evaluate.
