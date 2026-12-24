---
slug: semantic-search
summary: Semantic search retrieves documents by meaning rather than exact words, by embedding queries and documents into a vector space and finding nearest neighbours. Learn bi-encoders vs cross-encoders, cosine similarity, approximate nearest-neighbour indexes (IVF, HNSW, product quantisation), hybrid search combining BM25 and vectors with reciprocal rank fusion, reranking, evaluation with recall@k, MRR and nDCG, and how semantic search powers RAG.
difficulty: intermediate
minutes: 45
prerequisites: [word-embeddings, tf-idf, bert, norms-distances]
visualizations: [rag-pipeline]
next: genai-fundamentals
tags: [semantic search, dense retrieval, embeddings, vector search, ann, hnsw, faiss, hybrid search, bm25, reranking, rrf, ndcg]
practice:
  - q: "A user searches 'my parcel never arrived' and your keyword search returns nothing, although a help article titled 'Missing shipment consignments' exists. Why, and how does semantic search help?"
    solution: "Vocabulary mismatch: no words overlap ('parcel' vs 'shipment', 'arrived' vs 'missing'), so BM25 scores zero. A semantic model embeds both texts close together because they express the same meaning, so nearest-neighbour search finds the article. Hybrid search keeps keyword matching for exact terms while adding this semantic recall."
  - q: "Why use a bi-encoder for retrieval and a cross-encoder for reranking?"
    solution: "A bi-encoder embeds documents independently, so document vectors are precomputed and indexed; a query needs one encoding plus a fast ANN lookup over millions of documents. A cross-encoder reads the query and document together (full attention between them) and is much more accurate, but must run once per pair — too slow for the whole corpus. So: retrieve top-100 with a bi-encoder (and/or BM25), rerank to top-10 with a cross-encoder."
  - q: "Compute reciprocal rank fusion (k = 60) for a document ranked 1st by BM25 and 4th by vector search."
    solution: "RRF = 1/(60 + 1) + 1/(60 + 4) = 0.01639 + 0.01563 = 0.03202. A document ranked 2nd by both gets 2/62 = 0.03226, slightly higher — RRF rewards consistent agreement and needs no score normalisation."
interview:
  - q: "Design semantic search over 10 million support documents."
    a: "Chunk documents (e.g. 300–500 tokens with overlap, keeping titles and metadata). Embed chunks with a strong embedding model (choose by MTEB retrieval scores, domain tests, language, cost and dimension); store vectors in an ANN index (HNSW or IVF-PQ in a vector database or FAISS) with metadata filters (product, language, date, permissions). Run hybrid retrieval: BM25 + dense, fused with RRF, then rerank the top 50–100 with a cross-encoder. Evaluate offline with labelled query–document pairs (recall@k, MRR, nDCG) and online with click/resolution metrics. Handle updates (incremental indexing, re-embedding when the model changes), access control, latency budgets (p95), caching, and monitoring for query drift."
quiz:
  - kind: mcq
    prompt: "A bi-encoder:"
    options: ["Encodes query and document together", "Encodes query and document separately into vectors compared by similarity", "Uses only keywords", "Generates answers"]
    answer: 1
    explanation: "Enables precomputed document vectors."
  - kind: mcq
    prompt: "HNSW is:"
    options: ["An embedding model", "A graph-based approximate nearest-neighbour index", "A tokenizer", "A reranking loss"]
    answer: 1
    explanation: "Hierarchical Navigable Small World graphs."
  - kind: mcq
    prompt: "Hybrid search combines:"
    options: ["Two embedding models only", "Lexical (BM25) and dense vector retrieval", "Images and text", "Training and test sets"]
    answer: 1
    explanation: "Exact terms + meaning."
  - kind: numeric
    prompt: "MRR for three queries whose first relevant results are at ranks 1, 2 and 4? (3 decimals)"
    answer: 0.583
    tolerance: 0.001
    explanation: "(1 + 0.5 + 0.25) / 3."
---

## [overview] What is semantic search?

**Semantic search** retrieves documents whose **meaning** matches the query:

1. **Embed** documents (or chunks) into vectors with an embedding model.
2. **Index** the vectors for fast nearest-neighbour lookup.
3. At query time, embed the query and return the **top-k most similar** vectors (cosine or dot product).

| Component | Options |
|---|---|
| Embedding models | Sentence-BERT, E5, BGE, GTE, Nomic, OpenAI / Cohere / Voyage embedding APIs |
| Similarity | cosine (normalised dot product), dot product, L2 |
| Index | flat (exact), IVF, HNSW, product quantisation; FAISS, ScaNN, vector DBs (pgvector, Qdrant, Weaviate, Milvus, Pinecone) |
| Hybrid | BM25 + dense, fused with RRF or weighted scores |
| Reranking | cross-encoders, LLM rerankers |

## [why] Why this matters for AI engineers

- Semantic search is the **retrieval engine of RAG** — answer quality is capped by retrieval quality.
- It powers **support search, e-commerce, recommendations, deduplication, clustering, and agent memory**.
- Engineering choices — chunking, model, index parameters, hybrid fusion, reranking, filters — determine **recall, latency and cost**.

## [intuition] The intuition

Imagine every document placed on a map where nearby means "about the same thing". A query is dropped onto the same map, and you return its closest neighbours — even if they use completely different words. Keyword search is still useful for exact things like error codes and names, which is why the best systems combine both maps.

## [technical] How it works

### Bi-encoders vs cross-encoders

- **Bi-encoder**: $\text{sim}(q, d) = \cos(f(q), f(d))$; documents pre-embedded; trained contrastively (in-batch negatives, hard negatives, InfoNCE loss).
- **Cross-encoder**: $s(q, d) = g([q; d])$; joint attention; accurate but per-pair cost → rerank a shortlist.

### Approximate nearest neighbours

| Index | Idea | Trade-off |
|---|---|---|
| Flat | compare with every vector | exact, O(N) |
| IVF | cluster vectors (k-means); search only the `nprobe` nearest clusters | recall vs speed via nprobe |
| HNSW | multi-layer proximity graph, greedy navigation | high recall, more memory |
| PQ | compress vectors into short codes | memory vs accuracy |

### Hybrid search and fusion

**Reciprocal rank fusion**: $\text{RRF}(d) = \sum_{r \in \text{rankers}} \frac{1}{k + \text{rank}_r(d)}$, k ≈ 60. No score calibration needed, but a document one ranker places very low is penalised; weighted score fusion (min-max normalised) is the common alternative — tune either on labelled queries.

### Evaluation

- **Recall@k**: fraction of relevant documents in the top k (key for RAG).
- **MRR**: mean of 1/rank of the first relevant result.
- **nDCG@k**: graded relevance with log-discounted positions.
- Build a labelled set of real queries; also measure latency (p50/p95) and index memory.

```pysnippet
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss, numpy as np
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
doc_vecs = model.encode(docs, normalize_embeddings=True)
index = faiss.IndexHNSWFlat(doc_vecs.shape[1], 32)
index.add(doc_vecs.astype(np.float32))
q = model.encode(["my parcel never arrived"], normalize_embeddings=True)
scores, ids = index.search(q.astype(np.float32), 50)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
reranked = sorted(zip(ids[0], reranker.predict([("my parcel never arrived", docs[i]) for i in ids[0]])), key=lambda x: -x[1])[:10]
```

## [simple] A simple program to start with

Semantic search finds texts by meaning, not by matching letters.

```python
import math

# each text has 2 numbers: [about travel, about food]
documents = {
    "Cheap flights to Paris": [9, 1],
    "Best pizza recipe": [1, 9],
}
question = "How do I book a holiday?"
question_numbers = [8, 1]

best = min(documents, key=lambda d: math.dist(documents[d], question_numbers))
print(question, "->", best)
```

```output
How do I book a holiday? -> Cheap flights to Paris
```

**What it does:** The question and the answer have no word in common, but their numbers are close. In a real system, a model makes the numbers.

## [example] Worked example: metrics

Three queries; relevant result first appears at ranks 1, 2 and 4 → MRR = (1 + 0.5 + 0.25)/3 = 0.583.

nDCG@3 for a ranking with relevances (3, 0, 2) vs ideal (3, 2, 0):
DCG = 3/log₂2 + 0 + 2/log₂4 = 3 + 1 = 4; IDCG = 3 + 2/log₂3 = 3 + 1.262 = 4.262; nDCG = 0.939.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
# Documents use formal vocabulary; queries use everyday words. Only 20% of documents use both (the bridge).
topics = {"car": (["automobile", "vehicle", "engine", "motor"], ["car", "ride", "wheels", "drive"]),
          "payment": (["invoice", "billing", "remittance", "charge"], ["bill", "pay", "money", "cost"]),
          "login": (["authentication", "credentials", "signin", "account"], ["password", "login", "locked", "access"]),
          "shipping": (["shipment", "consignment", "courier", "dispatch"], ["package", "parcel", "delivery", "arrive"]),
          "health": (["physician", "clinic", "symptoms", "treatment"], ["doctor", "sick", "medicine", "pain"]),
          "travel": (["airline", "boarding", "itinerary", "departure"], ["flight", "plane", "trip", "airport"])}
filler = ["how", "do", "i", "the", "my", "a", "to", "is", "what", "for", "with", "when", "can", "why"]
docs, doc_topic = [], []
for t, (formal, informal) in topics.items():
    for i in range(60):
        words = [str(w) for w in rng.choice(formal, 3, replace=False)]
        if i < 12:
            words += [str(w) for w in rng.choice(informal, 2, replace=False)]
        words += [str(w) for w in rng.choice(filler, 4)]
        rng.shuffle(words)
        docs.append(" ".join(words))
        doc_topic.append(t)
codes = [f"e{1000 + i}" for i in range(6)]                       # exact identifiers (error codes)
for t, code in zip(topics, codes):
    docs.append(f"error {code} appears {t} {topics[t][0][0]}")
    doc_topic.append(code)
doc_topic = np.array(doc_topic)
queries, query_rel = [], []
for t, (_, informal) in topics.items():
    for _ in range(20):
        queries.append(" ".join([str(w) for w in rng.choice(informal, 2, replace=False)] + [str(w) for w in rng.choice(filler, 2)]))
        query_rel.append(t)
for code in codes:
    queries.append(f"what does {code} mean")
    query_rel.append(code)
query_rel = np.array(query_rel)

# Lexical retrieval (TF-IDF) and a simple 'semantic' embedding (LSA: TF-IDF + truncated SVD)
tfidf = TfidfVectorizer().fit(docs)
D, Q = tfidf.transform(docs), tfidf.transform(queries)
svd = TruncatedSVD(6, random_state=0).fit(D)
normalise = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
D_emb, Q_emb = normalise(svd.transform(D)), normalise(svd.transform(Q))
lexical, dense = (Q @ D.T).toarray(), Q_emb @ D_emb.T

def rrf(*score_matrices, k=60):
    fused = np.zeros_like(score_matrices[0])
    for S in score_matrices:
        ranks = np.argsort(np.argsort(-S, axis=1), axis=1)      # 0-based rank of every document
        fused += 1.0 / (k + ranks + 1)
    return fused
def evaluate(S, mask):
    r_prec, mrr = [], []
    for i in np.where(mask)[0]:
        order = np.argsort(-S[i])
        rel = doc_topic[order] == query_rel[i]
        n_rel = rel.sum()
        r_prec.append(rel[:n_rel].mean())
        mrr.append(1 / (np.argmax(rel) + 1))
    return np.mean(r_prec), np.mean(mrr)
is_code = np.isin(query_rel, codes)
print(f"{'method':18s} {'topic R-prec / MRR':>24s} {'error-code queries MRR':>24s}")
def minmax(S):
    lo, hi = S.min(1, keepdims=True), S.max(1, keepdims=True)
    return (S - lo) / np.maximum(hi - lo, 1e-12)
methods = [("TF-IDF (lexical)", lexical), ("LSA (semantic)", dense), ("hybrid RRF", rrf(lexical, dense))]
methods += [(f"hybrid score a={a}", a * minmax(lexical) + (1 - a) * minmax(dense)) for a in (0.5, 0.7)]
for name, S in methods:
    rp, mrr = evaluate(S, ~is_code)
    _, mrr_code = evaluate(S, is_code)
    print(f"{name:18s} {rp:>15.3f} / {mrr:.3f} {mrr_code:>24.3f}")
print("lexical misses documents written in different words; the semantic model misses exact codes.")
print("Fusion trades the two off: equal-weight RRF is dragged down when one ranker is very wrong, and the")
print("score weight 'a' must be tuned on labelled queries - there is no free lunch, so evaluate your own mix")

# Approximate nearest neighbours: IVF (cluster the vectors, search only the closest clusters)
big = normalise(rng.normal(size=(20_000, 32)) + np.repeat(rng.normal(size=(50, 32)) * 3, 400, axis=0))
queries_vec = normalise(big[rng.choice(len(big), 200)] + 0.3 * rng.normal(size=(200, 32)))
exact = np.argsort(-(queries_vec @ big.T), axis=1)[:, :10]
km = KMeans(64, n_init=1, random_state=0).fit(big)
lists = [np.where(km.labels_ == c)[0] for c in range(64)]
for nprobe in [1, 4, 16]:
    hits, compared = 0, 0
    for qi, q in enumerate(queries_vec):
        probe = np.argsort(-(km.cluster_centers_ @ q))[:nprobe]
        cand = np.concatenate([lists[c] for c in probe])
        compared += len(cand)
        top = cand[np.argsort(-(big[cand] @ q))[:10]]
        hits += len(set(top) & set(exact[qi]))
    print(f"IVF nprobe={nprobe:2d}: recall@10 {hits / (10 * len(queries_vec)):.3f}, vectors compared {compared / len(queries_vec):,.0f} of {len(big):,}")

# Worked example metrics
print(f"\nMRR(1, 2, 4) = {np.mean([1, 1 / 2, 1 / 4]):.3f}")
dcg = lambda rels: sum(r / np.log2(i + 2) for i, r in enumerate(rels))
print(f"nDCG@3 for relevances (3, 0, 2) = {dcg([3, 0, 2]) / dcg([3, 2, 0]):.3f}")
print(f"RRF of ranks (1, 4) = {1 / 61 + 1 / 64:.5f} vs ranks (2, 2) = {2 / 62:.5f}")
```

## [mistakes] Common mistakes

- **Pure vector search for exact identifiers** (SKUs, error codes, names) — add BM25/hybrid.
- **Mixing embedding models** between indexing and querying, or forgetting to normalise for cosine.
- **Bad chunking** (too large, cut mid-sentence, missing titles).
- **No evaluation set** — tuning by eyeballing a few queries.
- **Ignoring metadata filters and permissions** (users retrieving documents they can't access).
- **Not re-embedding** after changing the embedding model.

## [summary] Key takeaways

- Semantic search embeds queries and documents and retrieves nearest neighbours by cosine similarity.
- Bi-encoders retrieve at scale; cross-encoders rerank a shortlist accurately.
- ANN indexes (IVF, HNSW, PQ) trade a little recall for big speedups.
- Hybrid BM25 + dense retrieval plus reranking is the usual default, but fusion weights must be validated; evaluate with recall@k, MRR and nDCG.
