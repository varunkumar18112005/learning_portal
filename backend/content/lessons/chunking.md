---
slug: chunking
summary: Chunking splits documents into retrievable pieces for RAG, and it quietly decides whether the right evidence can be found at all. Learn the strategies (fixed-size tokens with overlap, sentence and paragraph, recursive and structure-aware splitting, semantic chunking, parent–child and small-to-big retrieval, late chunking, contextual chunk headers), how to choose a chunk size, preserving metadata, special content (tables, code, PDFs), and evaluating chunking. Five strategies are implemented and compared on the same retrieval task.
difficulty: intermediate
minutes: 40
prerequisites: [rag, embedding-models]
visualizations: [rag-pipeline]
next: hybrid-search
tags: [chunking, text splitting, recursive splitter, semantic chunking, chunk overlap, parent document retrieval, contextual retrieval, document parsing, rag]
practice:
  - q: "Why do chunks that are too small and chunks that are too large both hurt RAG?"
    solution: "Too small: a chunk lacks the context needed to be understood or matched (pronouns, missing headings, facts split across chunks), and the LLM receives fragments. Too large: the embedding averages many topics, so the vector matches no query strongly and precision drops. Each retrieved chunk also costs more context tokens, so fewer distinct relevant pieces fit and irrelevant text distracts the model. Typical sweet spots are 200–800 tokens, depending on content and model."
  - q: "What is parent–child (small-to-big) retrieval?"
    solution: "Index small chunks (sentences or ~100–200 tokens) for precise matching, but return their larger parent section (~1,000+ tokens) to the LLM. You get the retrieval precision of small units and the context of large ones. Deduplicate parents when several children match."
interview:
  - q: "How would you chunk a corpus of technical PDFs with tables and code for RAG?"
    a: "Parse with a layout-aware tool (e.g. a PDF parser that keeps headings, lists, tables and code blocks; OCR for scans). Split by document structure first: sections and subsections by headings, then recursive splitting by paragraph, sentence and tokens within a target size (e.g. 400–600 tokens, 10–15% overlap). Keep tables intact (or serialise rows to Markdown with headers repeated) and code blocks whole, splitting only at function boundaries if needed. Prepend contextual headers to each chunk (document title, section path, version) or LLM-generated context summaries (contextual retrieval). Store metadata (source, page, section, date, permissions) for filtering and citations. Consider parent–child retrieval for long sections. Evaluate with labelled queries — retrieval recall@k and answer faithfulness — and compare chunk sizes and strategies empirically."
quiz:
  - kind: mcq
    prompt: "Chunk overlap is used to:"
    options: ["Reduce storage", "Avoid losing information that spans a chunk boundary", "Speed up embedding", "Remove duplicates"]
    answer: 1
    explanation: "Boundary facts appear whole in at least one chunk."
  - kind: mcq
    prompt: "Semantic chunking splits text where:"
    options: ["Every 100 characters", "Similarity between consecutive sentences drops (topic shift)", "At random", "Only at page breaks"]
    answer: 1
    explanation: "Topic boundaries."
  - kind: mcq
    prompt: "Contextual chunk headers (e.g. title + section path) help because:"
    options: ["They shrink chunks", "Chunks become self-describing, improving retrieval and citations", "They replace embeddings", "They remove metadata"]
    answer: 1
    explanation: "A chunk saying 'it costs $5' needs to know what 'it' is."
---

## [overview] What is chunking?

**Chunking** divides documents into units that are embedded, indexed and retrieved.

| Strategy | How | Good for |
|---|---|---|
| Fixed-size (tokens/chars) + overlap | every N tokens, overlap M | simple baseline |
| Sentence / paragraph | natural boundaries | prose |
| **Recursive** | split by headings → paragraphs → sentences → words until size fits | general default |
| Structure-aware | Markdown/HTML headings, code functions, table rows | docs, code, tables |
| Semantic | break where embedding similarity between sentences drops | topic-shifting text |
| Parent–child / small-to-big | retrieve small, return big | precision + context |
| Contextual chunks | prepend title/section or LLM-written context | ambiguous chunks |
| Late chunking | embed the whole doc with a long-context model, then pool per chunk | context-aware vectors |

## [why] Why this matters for AI engineers

- If the answer is split across chunks, buried in a huge chunk, or stripped of its heading, **no embedding model or LLM can recover it**.
- Chunk size sets **index size, cost and context usage** for every query.
- Chunking is cheap to change and often the **highest-ROI RAG improvement**.

## [intuition] The intuition

Imagine cutting a textbook into index cards for a quiz. Cut mid-sentence and the key fact is on two cards. Put a whole chapter on one card and you can't find anything specific. Cut by section and write the chapter title at the top of each card, and each card makes sense on its own.

## [technical] How it works

### Choosing size

Start with ~300–600 tokens and 10–20% overlap; smaller for FAQ-like facts, larger for narrative reasoning; check the embedding model's max input. Tune with an eval set.

### Metadata

Source, title, section path, page, URL, timestamps, language, access permissions, chunk position — for filtering, citations and context reconstruction.

### Special content

Tables (keep rows with headers), code (function/class boundaries), slides (one per slide + notes), transcripts (speaker turns, timestamps), scanned PDFs (OCR + layout).

```pysnippet
from langchain_text_splitters import RecursiveCharacterTextSplitter, MarkdownHeaderTextSplitter
md = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "h1"), ("##", "h2")]).split_text(markdown_text)
splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=500, chunk_overlap=75)
chunks = splitter.split_documents(md)        # each chunk keeps {'h1': ..., 'h2': ...} metadata
```

## [simple] A simple program to start with

Long documents are cut into small pieces (chunks) that overlap a little.

```python
words = "one two three four five six seven eight nine ten".split()

size = 4
overlap = 1

start = 0
while start < len(words) - overlap:
    print(words[start:start + size])
    start = start + size - overlap
```

```output
['one', 'two', 'three', 'four']
['four', 'five', 'six', 'seven']
['seven', 'eight', 'nine', 'ten']
```

**What it does:** Each piece has 4 words, and the last word of one piece is the first word of the next. The overlap helps when a sentence is cut in the middle.

## [example] Worked example: overlap arithmetic

A 10,000-token document, chunk size 500, overlap 100 → stride 400 → ⌈(10,000 − 100)/400⌉ = 25 chunks, storing 12,500 tokens (25% more). Any fact shorter than 100 tokens appears whole in at least one chunk.

## [python_full] Full program (longer)

```python
import numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer

rng = np.random.default_rng(0)

# A long 'handbook' of 24 sections. Each has a heading, filler sentences, and one fact sentence.
products = ["Aurora", "Boreal", "Cobalt", "Dune", "Ember", "Fjord", "Glacier", "Harbor", "Iris", "Juniper", "Kestrel", "Lumen",
            "Meadow", "Nimbus", "Onyx", "Prairie", "Quartz", "Ridge", "Summit", "Tundra", "Umber", "Vale", "Willow", "Zephyr"]
attributes = ["warranty", "battery life", "weight", "price", "charging time", "water resistance"]
filler = ["The team reviews feedback every quarter.", "Customers can contact support through the app.",
          "Firmware updates install automatically overnight.", "The design follows the company style guide.",
          "Accessories are sold separately in most regions.", "The packaging is made from recycled materials.",
          "Manuals are available in twelve languages.", "Dealers receive training before each launch.",
          "Spare parts are stocked for seven years.", "The user interface supports dark mode."]
sections, facts = [], []
for i, p in enumerate(products):
    attr = str(rng.choice(attributes))
    value = f"{11 + 3 * i} units"            # unique value per product
    fact = f"Its {attr} is {value}."                       # the fact itself never names the product
    body = [str(s) for s in rng.choice(filler, 8, replace=False)]
    body.insert(int(rng.integers(2, 8)), fact)
    sections.append(f"## {p} model\n" + " ".join(body))
    facts.append((p, attr, fact))
doc = "\n\n".join(sections)
queries = [(f"What is the {attr} of {p}?", fact) for p, attr, fact in facts]

def fixed_chars(text, size=300, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]
def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
def sentence_window(text, n=3):
    s = sentences(text)
    return [" ".join(s[i:i + n]) for i in range(0, len(s), n)]
def recursive(text, size=400, seps=("\n\n", "\n", ". ", " ")):
    if len(text) <= size:
        return [text]
    sep = next((s for s in seps if s in text), None)
    if sep is None:
        return fixed_chars(text, size)
    chunks, cur = [], ""
    for part in text.split(sep):
        piece = part + (sep if sep != "\n\n" else "")
        if len(cur) + len(piece) <= size:
            cur += piece
        else:
            if cur:
                chunks.append(cur)
            cur = piece if len(piece) <= size else ""
            if len(piece) > size:
                chunks += recursive(piece, size, seps[seps.index(sep) + 1:])
    return chunks + ([cur] if cur else [])
def with_headers(text, size=400):                     # structure-aware: split per section, keep the heading in every chunk
    out = []
    for sec in text.split("\n\n"):
        head, body = sec.split("\n", 1)
        out += [f"{head.strip('# ')}: {c}" for c in recursive(body, size - len(head))]
    return out

strategies = {"fixed 300 chars, no overlap": fixed_chars(doc, 300), "fixed 300 chars, 100 overlap": fixed_chars(doc, 300, 100),
              "3-sentence windows": sentence_window(doc), "recursive (400)": recursive(doc, 400),
              "recursive + section headers": with_headers(doc, 400), "whole sections": doc.split("\n\n")}
print(f"{'strategy':30s} {'chunks':>6s} {'avg chars':>9s} {'fact intact':>11s} {'hit@1':>6s} {'hit@3':>6s}")
for name, chunks in strategies.items():
    vec = TfidfVectorizer().fit(chunks + [q for q, _ in queries])
    C = vec.transform(chunks)
    intact = np.mean([any(f in c for c in chunks) for _, f in queries])
    hits1 = hits3 = 0
    for q, fact in queries:
        top = np.argsort(-(vec.transform([q]) @ C.T).toarray()[0])[:3]
        hits1 += fact in chunks[top[0]]
        hits3 += any(fact in chunks[i] for i in top)
    print(f"{name:30s} {len(chunks):6d} {np.mean([len(c) for c in chunks]):9.0f} {intact:11.0%} {hits1 / len(queries):6.0%} {hits3 / len(queries):6.0%}")
print("\nfacts cut at boundaries can't be retrieved whole; a fact separated from its heading ('Its warranty is...')")
print("no longer matches a question naming the product. Section-aligned chunks keep heading and fact together.")
print(f"overlap arithmetic: 10,000 tokens, size 500, overlap 100 -> {int(np.ceil((10000 - 100) / 400))} chunks")
```

## [mistakes] Common mistakes

- **Fixed-size character splits with no overlap** — facts and sentences cut in half.
- **Dropping headings, titles and metadata** — chunks become ambiguous ("it", "this plan").
- **One-size-fits-all** chunking for prose, tables and code.
- **Chunks exceeding the embedding model's input limit** (silent truncation).
- **Never evaluating** chunking choices with retrieval metrics.
- **Ignoring parsing quality** — garbage PDF extraction ruins everything downstream.

## [summary] Key takeaways

- Chunking determines whether evidence is retrievable; parse documents well first.
- Prefer structure-aware recursive splitting with modest overlap; keep tables and code intact.
- Add contextual headers and metadata; consider parent–child retrieval for precision + context.
- Tune size and strategy with retrieval evals (fact intact, recall@k, answer faithfulness).
