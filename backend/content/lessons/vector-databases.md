---
slug: vector-databases
summary: Vector databases store embeddings with metadata and answer nearest-neighbour queries fast and at scale. Learn the index families (flat, IVF, HNSW graphs, product quantisation), recall and latency trade-offs and their parameters (nprobe, M, ef), metadata filtering (pre- versus post-filtering), upserts and deletes, hybrid search, multi-tenancy, sharding and replication, and choosing between pgvector, Qdrant, Weaviate, Milvus, Pinecone, Chroma, FAISS and search engines. A vector store, a graph index and product quantisation are built in code.
difficulty: intermediate
minutes: 50
prerequisites: [semantic-search, embeddings, rag]
visualizations: [rag-pipeline]
next: embedding-models
tags: [vector database, ann, hnsw, ivf, product quantization, faiss, pgvector, qdrant, pinecone, milvus, weaviate, metadata filtering, multi-tenancy]
practice:
  - q: "A user asks for the 10 most similar documents with filter language='de'. Only 2% of documents are German. Why can post-filtering return fewer than 10 results, and what fixes it?"
    solution: "Post-filtering retrieves the top-k candidates from the ANN index and then removes non-matching ones. With 2% German documents, the top 10 (or even 100) candidates may contain few or none. Fixes: pre-filtering or filtered search, where the engine applies the filter during traversal (Qdrant, Weaviate and Milvus support this with payload indexes); a separate index or partition per language or tenant; or over-fetching (k × large factor) with a fallback to exact search for very selective filters."
  - q: "How much memory do 50M 768-d float32 vectors need, and what does PQ with 96 sub-quantisers of 8 bits reduce it to?"
    solution: "Float32: 50M × 768 × 4 bytes = 153.6 GB. PQ: 96 bytes per vector → 4.8 GB (32× smaller), plus codebooks. Recall drops, so re-rank the top candidates with full vectors, which can be stored on disk."
  - q: "What do HNSW's M and ef_search control?"
    solution: "M is the number of graph neighbours per node (connectivity). Higher M gives better recall but more memory and slower builds. ef_search is the size of the candidate list during a query. Higher ef gives higher recall at the cost of latency. ef_construction controls build-time quality."
interview:
  - q: "How would you choose a vector database for a product?"
    a: "Start from requirements: number of vectors now and in two years, dimension, QPS and latency SLOs, update rate (streaming upserts or batch), filtering needs (selectivity, multi-tenancy, access control), hybrid lexical search, consistency, durability and backups, deployment constraints (managed or self-hosted, cloud or on-prem), team skills and cost. Small to medium scale on an existing Postgres → pgvector (HNSW) keeps one database with transactions and joins. Heavy filtering and payloads → Qdrant or Weaviate. Very large scale, GPU or disk indexes → Milvus, or FAISS/ScaNN embedded in custom services. Zero-ops managed → Pinecone or cloud offerings. Existing search stack → Elasticsearch or OpenSearch with kNN plus BM25. Benchmark with your data and filters (recall@k against exact search, p95 latency, memory), not vendor charts."
quiz:
  - kind: mcq
    prompt: "HNSW is:"
    options: ["A hash table", "A multi-layer proximity graph for approximate nearest-neighbour search", "A compression codec", "A SQL index"]
    answer: 1
    explanation: "Greedy navigation through layers."
  - kind: mcq
    prompt: "Product quantisation mainly reduces:"
    options: ["Query latency only", "Memory per vector by encoding sub-vectors with codebooks", "Embedding dimension semantics", "Filter complexity"]
    answer: 1
    explanation: "e.g. 3 KB → 96 bytes."
  - kind: mcq
    prompt: "Recall@10 of an ANN index is measured against:"
    options: ["Human labels", "Exact (brute-force) nearest neighbours", "BM25 results", "Random results"]
    answer: 1
    explanation: "ANN quality = overlap with exact search."
---

## [overview] What is a vector database?

A system that **stores vectors + metadata ("payload")** and supports **fast similarity search** with filters, updates and scaling.

| Index | Idea | Strengths | Weaknesses |
|---|---|---|---|
| Flat | brute force | exact, simple | O(N) per query |
| IVF | k-means partitions; search `nprobe` lists | fast, memory-light | recall depends on nprobe; retraining for drift |
| **HNSW** | layered proximity graph | high recall, low latency; incremental inserts | memory heavy; deletes are tricky |
| PQ / OPQ | compress sub-vectors into codes | 10–60× less memory | lossy → rescoring |
| DiskANN / SPANN | graph/partitions on SSD | billion-scale | complexity |

| Product | Type |
|---|---|
| pgvector | Postgres extension (HNSW, IVF) |
| Qdrant, Weaviate, Milvus, Chroma, LanceDB | dedicated open-source vector DBs |
| Pinecone, cloud vector services | managed |
| FAISS, ScaNN, hnswlib | libraries |
| Elasticsearch / OpenSearch / Vespa | search engines with vectors + BM25 |

## [why] Why this matters for AI engineers

- Every RAG, semantic search and recommendation system needs vector retrieval; its **recall caps answer quality** and its latency sits on the critical path.
- Index parameters, filtering strategy and compression decide **cost and correctness** at scale.
- Choosing the wrong store (or misusing filters) causes hard-to-debug relevance bugs.

## [intuition] The intuition

Finding the nearest vectors among millions is like finding the nearest coffee shops in a huge city. Checking every shop (flat search) is exact but slow. IVF divides the city into neighbourhoods and only checks the few closest ones. HNSW is like a network of roads with highways on top: take the highway to roughly the right area, then local streets to the exact spot. PQ stores each shop's address in shorthand to save space.

## [technical] How it works

### HNSW parameters

`M` (links per node, 16–64), `ef_construction` (build quality, 100–500), `ef_search` (query beam, ≥ k; tune for recall/latency).

### IVF-PQ parameters

`nlist` (≈ √N to 4√N clusters), `nprobe` (lists searched), `m` sub-quantisers, `nbits` per code; rescoring with original vectors.

### Filtering

- **Pre-filter / filtered traversal**: apply filters during search using payload indexes — correct top-k.
- **Post-filter**: search then drop non-matching — may return too few.
- Partition by tenant or high-cardinality fields; for very selective filters, exact search over the filtered subset is often fastest.

### Operations

Upserts and deletes (tombstones, compaction), consistency, snapshots/backups, sharding (by ID hash or tenant) and replicas for QPS, monitoring recall drift after model or data changes, re-indexing when the embedding model changes.

```pysnippet
# pgvector
# CREATE EXTENSION vector;
# CREATE TABLE chunks (id bigserial PRIMARY KEY, tenant_id int, lang text, content text, embedding vector(768));
# CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 200);
# SET hnsw.ef_search = 100;
# SELECT id, content FROM chunks WHERE tenant_id = 42 ORDER BY embedding <=> $1 LIMIT 10;

from qdrant_client import QdrantClient, models
client = QdrantClient(":memory:")
client.create_collection("docs", vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE))
client.upsert("docs", points=[models.PointStruct(id=1, vector=vec, payload={"lang": "de", "tenant": 42})])
hits = client.query_points("docs", query=qvec, limit=10,
                           query_filter=models.Filter(must=[models.FieldCondition(key="lang", match=models.MatchValue(value="de"))]))
```

## [simple] A simple program to start with

A vector database stores lists of numbers and finds the closest one.

```python
import math

database = {
    "red apple": [9, 1],
    "green apple": [8, 2],
    "fast car": [1, 9],
}

def search(vector, how_many):
    ordered = sorted(database, key=lambda name: math.dist(database[name], vector))
    return ordered[:how_many]

print(search([9, 2], how_many=2))
```

```output
['red apple', 'green apple']
```

**What it does:** We sort everything by distance and take the closest two. A real vector database uses a clever index, so it does not have to compare with every item.

## [example] Worked example: memory budget

10M chunks × 1024-d float32 = 41 GB for vectors alone; HNSW with M = 32 adds ≈ 10M × 32 × 2 × 4 bytes ≈ 2.6 GB of links (layer 0 has 2M links). With int8 scalar quantisation, vectors drop to 10 GB; with PQ (128 bytes/vector), 1.3 GB — keeping full vectors on disk for rescoring.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.cluster import KMeans

rng = np.random.default_rng(0)
normalise = lambda M: M / np.linalg.norm(M, axis=-1, keepdims=True)

# 1) A minimal vector store: upsert, delete, filtered exact search
class VectorStore:
    def __init__(self, dim):
        self.ids, self.vecs, self.meta, self.dim = [], np.empty((0, dim), np.float32), [], dim
    def upsert(self, id_, vec, meta):
        if id_ in self.ids:
            self.delete(id_)
        self.ids.append(id_)
        self.vecs = np.vstack([self.vecs, normalise(vec)[None]])
        self.meta.append(meta)
    def delete(self, id_):
        i = self.ids.index(id_)
        self.ids.pop(i)
        self.meta.pop(i)
        self.vecs = np.delete(self.vecs, i, axis=0)
    def query(self, vec, k=3, where=None):
        mask = np.array([all(m.get(f) == v for f, v in (where or {}).items()) for m in self.meta])
        scores = np.where(mask, self.vecs @ normalise(vec), -np.inf)
        top = np.argsort(-scores)[:k]
        return [(self.ids[i], round(float(scores[i]), 3), self.meta[i]) for i in top if np.isfinite(scores[i])]
store = VectorStore(8)
for i in range(6):
    store.upsert(f"doc{i}", rng.normal(size=8), {"lang": "de" if i % 3 == 0 else "en", "tenant": i % 2})
q = rng.normal(size=8)
print("top-3:", store.query(q))
print("lang=de:", store.query(q, where={"lang": "de"}))
store.delete("doc0")
print("after deleting doc0, lang=de:", store.query(q, where={"lang": "de"}))

# 2) Data for index experiments: clustered vectors with a rare 'de' language tag (2%)
N, d = 6000, 48
X = normalise(rng.normal(size=(N, d)) + np.repeat(rng.normal(size=(60, d)) * 2, N // 60, axis=0)).astype(np.float32)
lang = np.where(rng.random(N) < 0.02, "de", "en")
Q = normalise(X[rng.choice(N, 100)] + 0.2 * rng.normal(size=(100, d))).astype(np.float32)
exact = np.argsort(-(Q @ X.T), axis=1)[:, :10]
recall = lambda found: np.mean([len(set(f) & set(e)) / 10 for f, e in zip(found, exact)])

# Post-filtering vs filtered search with an over-fetching ANN (here: IVF top-100 candidates)
km = KMeans(60, n_init=1, random_state=0).fit(X)
lists = [np.where(km.labels_ == c)[0] for c in range(60)]
def ivf(qv, k, nprobe=4):
    cand = np.concatenate([lists[c] for c in np.argsort(-(km.cluster_centers_ @ qv))[:nprobe]])
    return cand[np.argsort(-(X[cand] @ qv))[:k]]
post = [len([i for i in ivf(qv, 100) if lang[i] == "de"][:10]) for qv in Q]
de_idx = np.where(lang == "de")[0]
pre = [len(de_idx[np.argsort(-(X[de_idx] @ qv))[:10]]) for qv in Q]
print(f"\nfilter lang='de' (2% of data): post-filtered ANN returns on average {np.mean(post):.1f} of 10 results; filtered exact search returns {np.mean(pre):.0f}")

# 3) A navigable small-world graph (the core idea of HNSW, single layer) with greedy beam search
def knn_graph(X, M=12, chunk=1000):
    nbrs = np.empty((len(X), M), int)
    for s in range(0, len(X), chunk):
        sims = X[s:s + chunk] @ X.T
        for r in range(len(sims)):
            sims[r, s + r] = -np.inf
        nbrs[s:s + chunk] = np.argsort(-sims, axis=1)[:, :M]
    rand = rng.integers(0, len(X), (len(X), 4))                         # a few long-range links help navigation
    return np.hstack([nbrs, rand])
G = knn_graph(X)
def graph_search(qv, k=10, ef=20, entry=0):
    visited = {entry}
    cand = [(float(X[entry] @ qv), entry)]
    best = list(cand)
    evals = 1
    while cand:
        cand.sort(reverse=True)
        score, node = cand.pop(0)
        if len(best) >= ef and score < min(best)[0]:
            break
        for nb in G[node]:
            if nb in visited:
                continue
            visited.add(nb)
            s = float(X[nb] @ qv)
            evals += 1
            if len(best) < ef or s > min(best)[0]:
                cand.append((s, nb))
                best.append((s, nb))
                best.sort(reverse=True)
                best = best[:ef]
    return [i for _, i in sorted(best, reverse=True)[:k]], evals
for ef in [10, 20, 50, 100]:
    res = [graph_search(qv, ef=ef) for qv in Q]
    print(f"graph search ef={ef:3d}: recall@10 {recall([r for r, _ in res]):.3f}, distance computations {np.mean([e for _, e in res]):,.0f} of {N:,}")

# 4) Product quantisation: 48 dims -> 8 sub-vectors x 1 byte (256 centroids each) = 8 bytes per vector
m, ks = 8, 256
sub = d // m
books = [KMeans(ks, n_init=1, random_state=0).fit(X[:, j * sub:(j + 1) * sub]) for j in range(m)]
codes = np.stack([b.labels_ for b in books], axis=1).astype(np.uint8)
def pq_search(qv, k=10, rescore=0):
    tables = np.stack([b.cluster_centers_ @ qv[j * sub:(j + 1) * sub] for j, b in enumerate(books)])   # m x 256
    approx = tables[np.arange(m), codes].sum(1)                                                          # asymmetric distance
    if rescore:
        cand = np.argsort(-approx)[:rescore]
        return cand[np.argsort(-(X[cand] @ qv))[:k]]
    return np.argsort(-approx)[:k]
print(f"\nPQ: {X.nbytes / N:.0f} bytes -> {codes.nbytes / N:.0f} bytes per vector ({X.nbytes / codes.nbytes:.0f}x smaller)")
print(f"PQ recall@10 {recall([pq_search(qv) for qv in Q]):.3f}; with rescoring of top-100 on full vectors {recall([pq_search(qv, rescore=100) for qv in Q]):.3f}")
```

## [mistakes] Common mistakes

- **Not measuring recall** of the ANN index against exact search on your data.
- **Post-filtering with selective filters** → missing results.
- **Mixing embedding models/versions** in one collection; no re-index plan.
- **Ignoring deletes and tenant isolation** (data leakage across customers).
- **Choosing a dedicated vector DB** when pgvector in your existing Postgres would do — or vice versa at large scale.
- **Wrong distance metric** for the embedding model (cosine vs dot vs L2).

## [summary] Key takeaways

- Vector DBs combine ANN indexes, metadata filtering, updates and scaling.
- HNSW (graph) and IVF (partitions) trade recall vs latency via ef/nprobe; PQ trades memory vs accuracy (rescore to recover).
- Use filtered search for selective filters; isolate tenants; plan re-indexing.
- Benchmark recall@k, p95 latency and memory on your own data before choosing.
