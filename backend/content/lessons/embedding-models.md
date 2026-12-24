---
slug: embedding-models
summary: Choosing and operating embedding models for retrieval. The lesson covers the model landscape (open BGE, E5, GTE, Nomic and Jina models versus API models), reading MTEB results without over-trusting them, query and passage prefixes, input limits and chunk size, multilingual and code models, dimensions and cost, domain fine-tuning with hard negatives, re-embedding migrations, and building your own retrieval benchmark with recall@k, MRR and nDCG. It shows in code that the best model depends on your data.
difficulty: intermediate
minutes: 40
prerequisites: [embeddings, semantic-search, vector-databases]
visualizations: [dot-product]
next: chunking
tags: [embedding models, mteb, bge, e5, sentence transformers, retrieval evaluation, ndcg, recall at k, domain adaptation, hard negatives, multilingual embeddings]
practice:
  - q: "Model A ranks higher than model B on the MTEB retrieval average. Why might B still be better for your legal-document search?"
    solution: "MTEB averages many public datasets (web, Wikipedia, science, QA) that may not resemble legal text, query styles or document lengths. Some models are also tuned toward benchmark data, and contamination is possible. B might handle long passages, domain vocabulary, your languages or short keyword queries better, so evaluate both on a few hundred real labelled queries over your corpus."
  - q: "An E5-style model expects 'query: ' and 'passage: ' prefixes. What happens if you omit them?"
    solution: "Retrieval quality usually drops, sometimes significantly. The model was trained with these prefixes to produce asymmetric embeddings (short questions versus longer passages), so without them the query and document vectors are less aligned. Always follow the model card's input format, including instructions for instruction-tuned embedders."
interview:
  - q: "How would you improve retrieval quality when an off-the-shelf embedding model underperforms on your domain?"
    a: "First diagnose with an eval set: are failures vocabulary mismatch, exact identifiers, long documents, multilingual queries, or chunking problems? Quick wins: better chunking with titles and metadata, query rewriting or expansion, hybrid BM25 + dense retrieval, and a cross-encoder reranker. Then try other models (domain-specific, larger, multilingual) on the same eval. If needed, fine-tune the embedding model: build (query, positive) pairs from logs, FAQs or synthetic LLM-generated questions per chunk, mine hard negatives with the current model (filtering false negatives with a cross-encoder or LLM), and train with a contrastive loss (MultipleNegativesRankingLoss / InfoNCE) for a few epochs. Validate on held-out queries, check for regressions on general queries, then re-embed the corpus with a versioned migration."
quiz:
  - kind: mcq
    prompt: "MTEB is:"
    options: ["A vector database", "A benchmark suite for text embedding models across many tasks", "A tokenizer", "A fine-tuning method"]
    answer: 1
    explanation: "Massive Text Embedding Benchmark."
  - kind: mcq
    prompt: "When you switch to a new embedding model you must:"
    options: ["Only embed new documents", "Re-embed the entire corpus", "Change the chunk size", "Nothing"]
    answer: 1
    explanation: "Spaces aren't compatible."
  - kind: numeric
    prompt: "nDCG@2 for graded relevances [0, 3] (ideal [3, 0])? (3 decimals)"
    answer: 0.631
    tolerance: 0.001
    explanation: "DCG = 3/log2(3) = 1.893; IDCG = 3; ratio 0.631."
---

## [overview] What should you know about embedding models?

| Consideration | Questions to ask |
|---|---|
| Quality on your data | recall@k / nDCG on your labelled queries |
| Input format | prefixes ("query:", "passage:"), instructions |
| Max input length | 512 vs 8k tokens → chunk size |
| Languages / domain | multilingual? code? legal/medical? |
| Dimension | 384–4096; Matryoshka truncation available? |
| Cost / latency | API $ per million tokens vs self-hosted GPU/CPU throughput |
| Licence / deployment | open weights for on-prem? |
| Similarity | cosine vs dot product (normalised?) |

Families: Sentence-Transformers (all-MiniLM, mpnet), BGE, E5 (incl. multilingual), GTE, Nomic, Jina, Snowflake Arctic, LLM-based embedders, and API models (OpenAI, Cohere, Voyage, Google). Rerankers (cross-encoders) are a separate, complementary model type.

## [why] Why this matters for AI engineers

- The embedding model is the **biggest single lever on retrieval recall** — and retrieval caps RAG quality.
- Model choice drives **index size, latency and cost** for the lifetime of the system; switching later means re-embedding everything.
- Leaderboards mislead; engineers need their **own retrieval benchmark**.

## [intuition] The intuition

Different embedding models are like different librarians. One is great with scientific papers, another with casual questions, another tolerates typos. The leaderboard tells you who won a general quiz; you need to test them on *your* library with *your* patrons' questions before hiring.

## [technical] How it works

### Building a retrieval eval set

1. Sample 100–500 real queries (or generate questions per chunk with an LLM, then filter).
2. Label relevant chunks (graded relevance if possible) — using current search results + LLM/human judgement.
3. Metrics: recall@k (k = what you pass to the reranker/LLM), MRR, nDCG@10; slice by query type.

### Domain fine-tuning

(query, positive) pairs → hard-negative mining → contrastive loss (in-batch + hard negatives) → evaluate held-out → re-embed. Even a few thousand pairs can help notably.

### Operations

Version embeddings (model name + revision + preprocessing) in metadata; dual-write during migrations; batch embedding jobs with retries; cache query embeddings; monitor drift.

```pysnippet
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader
model = SentenceTransformer("intfloat/e5-base-v2")
q = model.encode(["query: how to reset password"], normalize_embeddings=True)
d = model.encode(["passage: To reset your password open Settings > Security"], normalize_embeddings=True)
# Fine-tune with in-batch negatives (+ optional hard negatives as a third text)
train = [InputExample(texts=["query: " + q, "passage: " + pos]) for q, pos in pairs]
model.fit(train_objectives=[(DataLoader(train, batch_size=64, shuffle=True), losses.MultipleNegativesRankingLoss(model))], epochs=1)
```

## [simple] A simple program to start with

An embedding model turns a text into numbers. Here is a tiny one that you can read.

```python
topics = {
    "food": {"pizza", "bread", "eat"},
    "sport": {"ball", "goal", "run"},
}

def embed(text):
    words = set(text.split())
    return [len(words & topic_words) for topic_words in topics.values()]

print("eat pizza and bread:", embed("eat pizza and bread"))
print("run with the ball:", embed("run with the ball"))
```

```output
eat pizza and bread: [3, 0]
run with the ball: [0, 2]
```

**What it does:** The first number is "how much food" and the second is "how much sport". A real model has hundreds of numbers and learns what each one should mean.

## [example] Worked example: nDCG

Top-3 results with graded relevance (3 = perfect, 1 = partial): [1, 3, 0]. DCG = 1/log₂2 + 3/log₂3 + 0 = 1 + 1.893 = 2.893. Ideal order [3, 1, 0]: IDCG = 3 + 1/log₂3 = 3.631. nDCG@3 = 0.797.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(0)

# Three 'embedding models' with different inductive biases (stand-ins for real models)
def word_tfidf():
    return TfidfVectorizer()
def char_ngrams():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
def lsa():
    return make_pipeline(TfidfVectorizer(), TruncatedSVD(6, random_state=0))
MODELS = {"word TF-IDF": word_tfidf, "char n-grams": char_ngrams, "LSA (semantic)": lsa}

topics = {"billing": (["invoice", "billing", "remittance", "charge"], ["bill", "pay", "money", "cost"]),
          "login": (["authentication", "credentials", "signin", "account"], ["password", "login", "locked", "access"]),
          "shipping": (["shipment", "consignment", "courier", "dispatch"], ["package", "parcel", "delivery", "arrive"]),
          "health": (["physician", "clinic", "symptoms", "treatment"], ["doctor", "sick", "medicine", "pain"]),
          "travel": (["airline", "boarding", "itinerary", "departure"], ["flight", "plane", "trip", "airport"]),
          "car": (["automobile", "vehicle", "engine", "motor"], ["car", "ride", "wheels", "drive"])}
filler = ["how", "do", "i", "the", "my", "a", "to", "is", "what", "for"]
docs, doc_topic = [], []
for t, (formal, informal) in topics.items():
    for i in range(40):
        w = [str(x) for x in rng.choice(formal, 3, replace=False)] + ([str(x) for x in rng.choice(informal, 2, replace=False)] if i < 10 else [])
        w += [str(x) for x in rng.choice(filler, 3)]
        rng.shuffle(w)
        docs.append(" ".join(w))
        doc_topic.append(t)
doc_topic = np.array(doc_topic)
def typo(w):
    i = int(rng.integers(1, len(w) - 1))
    return w[:i] + w[i + 1:] if rng.random() < 0.5 else w[:i] + w[i + 1] + w[i] + w[i + 2:]
query_sets = {
    "synonym queries (everyday words)": [(" ".join(str(x) for x in rng.choice(inf, 2, replace=False)), t) for t, (_, inf) in topics.items() for _ in range(15)],
    "typo queries (formal words, misspelt)": [(" ".join(typo(str(x)) for x in rng.choice(frm, 2, replace=False)), t) for t, (frm, _) in topics.items() for _ in range(15)],
}

def metrics(S, rel_topics, k=10):
    rec, mrr, ndcg = [], [], []
    for i, t in enumerate(rel_topics):
        order = np.argsort(-S[i])
        rel = (doc_topic[order] == t).astype(float)
        rec.append(rel[:k].sum() / min(k, rel.sum()))
        mrr.append(1 / (np.argmax(rel) + 1))
        dcg = (rel[:k] / np.log2(np.arange(2, k + 2))).sum()
        ndcg.append(dcg / (1 / np.log2(np.arange(2, k + 2))).sum())
    return np.mean(rec), np.mean(mrr), np.mean(ndcg)

for qname, qs in query_sets.items():
    print(f"\n{qname}:   {'precision@10':>12s} {'MRR':>6s} {'nDCG@10':>8s}")
    for mname, make in MODELS.items():
        m = make().fit(docs)
        D, Q = m.transform(docs), m.transform([q for q, _ in qs])
        D, Q = [x.toarray() if hasattr(x, "toarray") else x for x in (D, Q)]
        D, Q = [x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12) for x in (D, Q)]
        p, mrr, nd = metrics(Q @ D.T, [t for _, t in qs])
        print(f"  {mname:36s} {p:12.3f} {mrr:6.3f} {nd:8.3f}")
print("\nno single model wins everywhere: benchmark candidates on queries that look like YOUR users' queries")

# Worked example
dcg = lambda r: sum(x / np.log2(i + 2) for i, x in enumerate(r))
print(f"nDCG@3 of [1, 3, 0] = {dcg([1, 3, 0]) / dcg([3, 1, 0]):.3f}; nDCG@2 of [0, 3] = {dcg([0, 3]) / dcg([3, 0]):.3f}")

# Cost of embedding a corpus
chunks, tokens_per_chunk = 2_000_000, 400
for name, price in [("API model A", 0.02), ("API model B", 0.13)]:
    print(f"{name}: embedding {chunks:,} chunks x {tokens_per_chunk} tokens = ${chunks * tokens_per_chunk / 1e6 * price:,.0f} (illustrative $/M tokens: {price})")
```

## [mistakes] Common mistakes

- **Picking the top leaderboard model** without testing on your data, latency and cost.
- **Ignoring prefixes/instructions** required by the model.
- **Chunks longer than the model's max input** (silently truncated).
- **Mixing models or preprocessing versions** in one index.
- **Evaluating with queries copied from documents** (too easy) instead of real user phrasing.
- **Skipping hybrid search or reranking** and blaming the embedding model.

## [summary] Key takeaways

- Choose embedding models by recall/nDCG on your own labelled queries, plus latency, cost, languages and licence.
- Follow input formats (prefixes, instructions) and respect max input length.
- Fine-tune with contrastive loss and hard negatives when off-the-shelf models fall short.
- Version embeddings and plan full re-embedding migrations when switching models.
