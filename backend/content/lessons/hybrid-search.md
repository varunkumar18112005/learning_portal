---
slug: hybrid-search
summary: Hybrid search combines lexical retrieval (BM25), which is exact on keywords, IDs and rare terms, with dense vector retrieval, which matches meaning and paraphrases. Learn BM25 from scratch, why each method fails, fusion methods (reciprocal rank fusion, min-max and z-score weighted sums, convex combinations), tuning the weights on validation queries without overfitting, query-dependent routing, sparse learned retrievers (SPLADE), and production implementations. It is all measured on queries where each method alone breaks.
difficulty: intermediate
minutes: 45
prerequisites: [semantic-search, tf-idf, vector-databases]
visualizations: [rag-pipeline]
next: reranking
tags: [hybrid search, bm25, dense retrieval, reciprocal rank fusion, score fusion, splade, sparse retrieval, elasticsearch, opensearch, weaviate, qdrant]
practice:
  - q: "Compute the BM25 term score for a term with IDF 2.0, appearing 3 times in a document whose length equals the average, with k1 = 1.2 and b = 0.75."
    solution: "With |d| = avgdl, the length normalisation is 1, so the score = IDF × tf(k1+1)/(tf + k1) = 2.0 × 3 × 2.2/(3 + 1.2) = 2.0 × 6.6/4.2 = 3.14. Raising tf to 30 only gives 2.0 × 66/31.2 = 4.23, because BM25 saturates term frequency."
  - q: "Why can't you simply add a BM25 score and a cosine similarity?"
    solution: "They're on different, query-dependent scales. BM25 is unbounded (often 0–30 and dependent on query length), while cosine similarity sits in [−1, 1] and is often compressed (e.g. 0.6–0.9). A raw sum is dominated by BM25 and behaves inconsistently across queries. Normalise per query (min-max or z-score) before weighting, or use rank-based fusion such as RRF."
interview:
  - q: "How do you implement and tune hybrid search for a RAG system?"
    a: "Run BM25 (with sensible tokenisation, analysers and field boosts) and dense retrieval in parallel, each returning the top 50–200, plus metadata filters. Fuse with RRF as a robust default (k ≈ 60), or with a weighted sum of per-query normalised scores when you have labelled data to tune the weight. Tune on a validation set of real queries (recall@k for the reranker's input size), check the result on a held-out test set, and slice by query type: identifiers and codes favour lexical, natural-language questions favour dense. Optionally route by query features, e.g. raising the lexical weight when the query contains IDs or quoted phrases. Rerank the fused candidates with a cross-encoder. Monitor zero-result rates and per-method contributions in production. Engines such as Elasticsearch, OpenSearch, Weaviate, Qdrant, Vespa and pgvector with full-text search support this natively."
quiz:
  - kind: mcq
    prompt: "BM25 is especially strong for:"
    options: ["Paraphrases", "Exact identifiers, names and rare keywords", "Images", "Cross-lingual queries"]
    answer: 1
    explanation: "Lexical match on rare terms."
  - kind: mcq
    prompt: "The b parameter in BM25 controls:"
    options: ["Term saturation", "Document length normalisation", "IDF smoothing", "Number of results"]
    answer: 1
    explanation: "b = 0 disables length normalisation."
  - kind: mcq
    prompt: "RRF combines rankers using:"
    options: ["Raw scores", "Ranks only: Σ 1/(k + rank)", "Embedding averages", "Random weights"]
    answer: 1
    explanation: "Scale-free fusion."
---

## [overview] What is hybrid search?

**Hybrid search** runs lexical and semantic retrieval and **fuses** their results.

| | Lexical (BM25) | Dense (embeddings) |
|---|---|---|
| matches | exact tokens | meaning |
| wins on | IDs, codes, names, rare terms, quoted phrases | paraphrases, synonyms, natural questions, cross-lingual |
| fails on | vocabulary mismatch | exact identifiers, numbers, new jargon |
| index | inverted index | ANN index |

**BM25**: $\text{score}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{tf_{t,d}(k_1 + 1)}{tf_{t,d} + k_1(1 - b + b\frac{|d|}{\text{avgdl}})}$, with $\text{IDF}(t) = \ln\big(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\big)$, $k_1 \approx 1.2$, $b \approx 0.75$.

Fusion methods:

| Method | Formula | Notes |
|---|---|---|
| RRF | $\sum_r 1/(k + \text{rank}_r)$ | no tuning, robust |
| Weighted min-max | $\alpha \hat s_{lex} + (1-\alpha) \hat s_{dense}$ | needs tuning |
| Z-score | standardise per query, then weight | robust to outliers |
| Routing | choose weights by query type | IDs → lexical |

## [why] Why this matters for AI engineers

- Real users mix "how do I…" questions with error codes, SKUs and names — **neither method alone covers both**.
- Hybrid retrieval is the **standard production default** for RAG and enterprise search.
- Fusion weights tuned blindly can make results worse than either method alone; tuning needs an eval set.

## [intuition] The intuition

Lexical search is a librarian who matches the exact words on the spine; semantic search is a librarian who understands what you mean. Ask for "ERR-4012" and the first one wins; ask "my parcel never came" and the second one wins. Hybrid search asks both and merges their lists.

## [technical] How it works

### Implementation

- Retrieve top-N from each (N = 50–200), fuse, then rerank top-K.
- Engines: Elasticsearch/OpenSearch (BM25 + kNN, RRF), Weaviate (`hybrid` with alpha), Qdrant (sparse + dense, fusion queries), Vespa, pgvector + Postgres full-text, Azure AI Search.
- **Learned sparse** (SPLADE, BGE-M3 sparse): neural term weights with query/doc expansion, stored in inverted indexes — combines some semantics with exact matching.

### Tuning

Validation set → grid over α (or RRF k, per-method N) → pick by recall@K / nDCG → confirm on held-out test → slice by query type.

```pysnippet
# Elasticsearch / OpenSearch style hybrid with RRF
query = {"retriever": {"rrf": {"retrievers": [
    {"standard": {"query": {"match": {"content": user_query}}}},
    {"knn": {"field": "embedding", "query_vector": embed(user_query), "k": 50, "num_candidates": 200}}],
    "rank_window_size": 100, "rank_constant": 60}}}
# Weaviate: collection.query.hybrid(query=user_query, alpha=0.5, limit=20)
```

## [simple] A simple program to start with

Hybrid search joins two scores: matching words and matching meaning.

```python
results = {                         # word score, meaning score
    "Error E42 in printer": [1.0, 0.3],
    "My printer does not work": [0.6, 0.9],
    "Pizza menu": [0.0, 0.1],
}

for name, (words, meaning) in results.items():
    total = 0.5 * words + 0.5 * meaning
    print(name, "->", round(total, 2))
```

```output
Error E42 in printer -> 0.65
My printer does not work -> 0.75
Pizza menu -> 0.05
```

**What it does:** Word search is good for exact codes such as "E42". Meaning search is good for sentences written in another way. Using both gives better results.

## [example] Worked example: score normalisation

Query results — BM25: A 12.1, B 7.4, C 0.0; dense: A 0.71, B 0.83, C 0.80. Min-max: BM25 → A 1.0, B 0.61, C 0; dense → A 0, B 1.0, C 0.75. With α = 0.5: A 0.50, B 0.81, C 0.375 → B first. RRF (k = 60): A = 1/61 + 1/63 = 0.0323, B = 1/62 + 1/61 = 0.0325, C = 1/63 + 1/62 = 0.0320 → B ≈ A > C.

## [python_full] Full program (longer)

```python
import numpy as np, re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

rng = np.random.default_rng(1)

class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.toks = [re.findall(r"\w+", d.lower()) for d in docs]
        self.k1, self.b = k1, b
        self.avgdl = np.mean([len(t) for t in self.toks])
        self.tf = [Counter(t) for t in self.toks]
        df = Counter(w for t in self.toks for w in set(t))
        N = len(docs)
        self.idf = {w: np.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    def scores(self, query):
        q = re.findall(r"\w+", query.lower())
        out = np.zeros(len(self.toks))
        for i, (tf, toks) in enumerate(zip(self.tf, self.toks)):
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avgdl)
            out[i] = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return out

# Corpus: help articles in formal vocabulary (+ a few bridging ones) and error-code articles
topics = {"billing": (["invoice", "billing", "remittance", "charge"], ["bill", "pay", "money", "cost"]),
          "login": (["authentication", "credentials", "signin", "account"], ["password", "login", "locked", "access"]),
          "shipping": (["shipment", "consignment", "courier", "dispatch"], ["package", "parcel", "delivery", "arrive"]),
          "travel": (["airline", "boarding", "itinerary", "departure"], ["flight", "plane", "trip", "airport"])}
filler = ["how", "to", "the", "my", "a", "is", "for", "with", "when", "can"]
docs, label = [], []
for t, (formal, informal) in topics.items():
    for i in range(40):
        w = [str(x) for x in rng.choice(formal, 3, replace=False)] + ([str(x) for x in rng.choice(informal, 2, replace=False)] if i < 8 else [])
        w += [str(x) for x in rng.choice(filler, 4)]
        rng.shuffle(w)
        docs.append(" ".join(w))
        label.append(t)
codes = [f"err{4000 + i}" for i in range(40)]
for i, c in enumerate(codes):
    t = list(topics)[i % 4]
    docs.append(f"{c} {' '.join(topics[t][0][:2])} error troubleshooting")
    label.append(c)
label = np.array(label)
def make_queries(n_topic, n_code):
    qs = [(" ".join(str(x) for x in rng.choice(topics[t][1], 2, replace=False)) + " help", t) for t in rng.choice(list(topics), n_topic)]
    qs += [(f"what does {c} mean", c) for c in rng.choice(codes, n_code, replace=False)]
    return qs
val, test = make_queries(40, 15), make_queries(80, 25)

bm25 = BM25(docs)
# 'dense' model = LSA over terms seen in >= 2 documents: like real embedders, it blurs one-off identifiers
tfidf = TfidfVectorizer(min_df=2).fit(docs)
svd = TruncatedSVD(6, random_state=0).fit(tfidf.transform(docs))
unit = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
D = unit(svd.transform(tfidf.transform(docs)))
def dense_scores(q):
    return D @ unit(svd.transform(tfidf.transform([q])))[0]
minmax = lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-12)
def rrf(*ss, k=60):
    return sum(1 / (k + np.argsort(np.argsort(-s)) + 1) for s in ss)

def evaluate(queries, fuse, K=10):
    recalls = {"topic": [], "code": []}
    for q, rel in queries:
        s = fuse(bm25.scores(q), dense_scores(q))
        top = np.argsort(-s)[:K]
        n_rel = (label == rel).sum()
        recalls["code" if rel.startswith("err") else "topic"].append((label[top] == rel).sum() / min(K, n_rel))
    return np.mean(recalls["topic"]), np.mean(recalls["code"]), np.mean(recalls["topic"] + recalls["code"])

methods = {"BM25 only": lambda l, d: l, "dense only": lambda l, d: d, "RRF": lambda l, d: rrf(l, d)}
alphas = np.linspace(0, 1, 11)
val_scores = [evaluate(val, lambda l, d, a=a: a * minmax(l) + (1 - a) * minmax(d))[2] for a in alphas]
best = alphas[int(np.argmax(val_scores))]
print("validation recall@10 by alpha (weight on BM25):", {float(a): round(float(v), 3) for a, v in zip(alphas.round(1), val_scores)})
methods[f"weighted (alpha={best:.1f}, tuned on val)"] = lambda l, d: best * minmax(l) + (1 - best) * minmax(d)
print(f"\n{'TEST set':36s} {'topic queries':>13s} {'error codes':>12s} {'overall':>8s}")
for name, f in methods.items():
    t, c, o = evaluate(test, f)
    print(f"{name:36s} {t:13.3f} {c:12.3f} {o:8.3f}")

print("\nRRF fails on error codes here: the dense ranking of an unknown ID is arbitrary, and documents ranked")
print("near the top of both lists by chance (zero-score ties) outscore the article BM25 ranked #1. Score fusion tuned on")
print("validation data (or routing ID-like queries to BM25) fixes it - always check fusion per query type.")

# Worked example + BM25 saturation
print(f"\nBM25 term score tf=3: {2.0 * 3 * 2.2 / (3 + 1.2):.2f}, tf=30: {2.0 * 30 * 2.2 / (30 + 1.2):.2f} (saturation)")
```

## [mistakes] Common mistakes

- **Adding raw BM25 and cosine scores** without normalisation.
- **Tuning fusion weights on the test set** or on a handful of queries.
- **Poor lexical analysis** (no stemming, wrong tokeniser for codes like `ERR-4012`, missing synonyms).
- **Too few candidates per retriever** before fusion/reranking.
- **Ignoring query mix** — the best weight for questions isn't the best for IDs.
- **Not checking zero-result and low-score cases** for each retriever.

## [summary] Key takeaways

- BM25 excels at exact terms and identifiers; dense retrieval excels at meaning — hybrid covers both.
- Fuse with RRF (no tuning) or normalised weighted scores tuned on validation data.
- Evaluate by query type on held-out data; consider routing and learned sparse retrieval.
- Rerank the fused candidates for the best final precision.
