---
slug: reranking
summary: Reranking is the second stage of retrieval. A slower, more accurate model rescores the top candidates from fast first-stage search (BM25, vectors or hybrid). Learn cross-encoders versus bi-encoders, learning-to-rank (pointwise, pairwise, listwise), LLM rerankers, choosing the candidate count against the latency budget, diversity reranking with MMR, metadata and recency boosts, and measuring the gain. A pairwise-interaction reranker and MMR are trained and evaluated in code.
difficulty: intermediate
minutes: 40
prerequisites: [hybrid-search, embedding-models]
visualizations: [rag-pipeline]
next: rag-evaluation
tags: [reranking, cross-encoder, learning to rank, lambdamart, mmr, diversity, llm reranker, cohere rerank, bge reranker, two-stage retrieval]
practice:
  - q: "Why are cross-encoders more accurate than bi-encoders but unusable for first-stage retrieval over millions of documents?"
    solution: "A cross-encoder feeds the query and document together through the transformer, so every query token can attend to every document token. That captures exact matches, negation and fine-grained relevance. But the score must be computed per (query, document) pair at query time, and nothing can be precomputed. Scoring millions of documents per query would take far too long, so cross-encoders rerank a shortlist (e.g. 50–200) from a bi-encoder or BM25."
  - q: "Compute MMR for candidate D with relevance 0.9 whose maximum similarity to already selected documents is 0.95, using λ = 0.7. Compare with candidate E: relevance 0.8, maximum similarity 0.3."
    solution: "MMR = λ·rel − (1 − λ)·max_sim. D: 0.7×0.9 − 0.3×0.95 = 0.63 − 0.285 = 0.345. E: 0.7×0.8 − 0.3×0.3 = 0.56 − 0.09 = 0.47. E is chosen next — it's slightly less relevant but adds new information instead of near-duplicate content."
interview:
  - q: "How do you add reranking to a RAG system and decide whether it's worth it?"
    a: "Retrieve the top-N candidates with hybrid search (N ≈ 50–200), rerank with a cross-encoder (open models such as bge-reranker or mxbai-rerank, or API rerankers) or an LLM reranker, and pass the top-k (3–10) to the generator, optionally after MMR for diversity and with recency or metadata boosts. Measure on a labelled set: nDCG@k and recall@k before and after reranking, plus downstream answer correctness and faithfulness. Track added latency (it scales with N × document length; batch on GPU and truncate documents) and cost. Tune N: too small caps recall, too large adds latency for little gain. Rerankers usually give large precision gains for modest cost, especially when first-stage recall is good but ordering is noisy."
quiz:
  - kind: mcq
    prompt: "A cross-encoder scores relevance by:"
    options: ["Comparing precomputed vectors", "Processing the query and document jointly", "Counting keywords only", "Clustering"]
    answer: 1
    explanation: "Joint attention."
  - kind: mcq
    prompt: "MMR balances:"
    options: ["Speed and memory", "Relevance and novelty (diversity)", "Precision and recall", "Cost and accuracy"]
    answer: 1
    explanation: "λ·rel − (1−λ)·redundancy."
  - kind: mcq
    prompt: "Reranking cannot fix:"
    options: ["Bad ordering of good candidates", "Relevant documents that the first stage never retrieved", "Near-duplicates", "Noise in top results"]
    answer: 1
    explanation: "Reranking reorders; recall is set by stage one."
---

## [overview] What is reranking?

Two-stage retrieval:

1. **Retrieve** (fast, high recall): BM25 / vectors / hybrid → top 50–200.
2. **Rerank** (slow, high precision): rescore each (query, candidate) pair → top 3–10 to the LLM or user.

| Reranker | How | Trade-off |
|---|---|---|
| Cross-encoder (BERT-style) | [CLS] query [SEP] doc → relevance score | accurate, ~10–100 ms per batch on GPU |
| LLM reranker | pointwise score, pairwise or listwise ranking prompts | most flexible, slow/expensive |
| Learning-to-rank (GBDT, LambdaMART) | features: BM25, vector score, freshness, clicks, … | classic search, cheap |
| API rerankers | hosted cross-encoders | easy, per-call cost |
| MMR / diversity | relevance − redundancy | avoids near-duplicates |

## [why] Why this matters for AI engineers

- The LLM sees only the top few chunks — **ordering at the top matters most**, and rerankers improve it substantially.
- Rerankers let first-stage retrieval optimise for recall (cheap, broad) while precision comes later.
- Choosing N, the reranker and its latency budget is a common system-design decision.

## [intuition] The intuition

First-stage retrieval is a quick skim of thousands of book covers to pick 100 promising ones. Reranking is actually opening those 100 books next to your question and reading the relevant pages carefully before choosing the best 5. Careful reading is slow, so you only do it for the shortlist.

## [technical] How it works

### Training rerankers

- **Pointwise**: predict relevance of each pair (BCE).
- **Pairwise**: prefer relevant over non-relevant (RankNet, margin loss).
- **Listwise**: optimise the ranking metric directly (LambdaRank/LambdaMART, softmax listwise).
Data: click logs, labelled query–doc pairs, LLM-generated relevance labels, hard negatives from the first stage.

### MMR

$\text{MMR} = \arg\max_{d \in C \setminus S} \big[\lambda \, \text{rel}(q, d) - (1 - \lambda)\max_{s \in S} \text{sim}(d, s)\big]$.

### Latency budget

Cost ≈ N × (query + doc tokens). Truncate docs (e.g. 512 tokens), batch, use smaller rerankers, cache popular queries, and pick N with a recall/latency curve.

```pysnippet
from sentence_transformers import CrossEncoder
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
pairs = [(query, doc) for doc in candidates]                 # e.g. 100 hybrid-search results
scores = reranker.predict(pairs, batch_size=32)
top = [candidates[i] for i in scores.argsort()[::-1][:5]]
```

## [simple] A simple program to start with

First find many results quickly, then sort the best ones carefully.

```python
question = {"cheap", "red", "shoes"}
found = ["red car", "red shoes", "cheap red shoes", "blue shoes"]      # quick search

def careful_score(text):
    return len(question & set(text.split()))

best = sorted(found, key=careful_score, reverse=True)
print("Before:", found)
print("After:", best)
```

```output
Before: ['red car', 'red shoes', 'cheap red shoes', 'blue shoes']
After: ['cheap red shoes', 'red shoes', 'red car', 'blue shoes']
```

**What it does:** The quick search found the right things in the wrong order. The careful check puts "cheap red shoes" at the top. We do it only for a few results, because it is slower.

## [example] Worked example: why the top matters

Candidates in first-stage order have relevance [0, 0, 1, 0, 1, 0, …]; the LLM gets top-3 → it sees 1 relevant chunk. After reranking to [1, 1, 0, …], top-3 contains both. Recall@100 is unchanged (same candidates), but recall@3 goes from 0.5 to 1.0 — the metric the LLM actually experiences.

## [python_full] Full program (longer)

```python
import numpy as np, re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)

# Corpus: for each product, short notes on several attributes; many notes mention other products too (distractors)
products = [f"model{c}" for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN"]
attrs = ["warranty", "battery", "weight", "price", "charging", "waterproofing"]
docs, doc_prod, doc_attr = [], [], []
for p in products:
    for a in rng.choice(attrs, 4, replace=False):
        other, other_a = rng.choice(products), rng.choice(attrs)
        text = f"{p} {a} details are listed in the {a} table . unlike {other} whose {other_a} differs . support notes for {p}"
        docs.append(text)
        doc_prod.append(p)
        doc_attr.append(str(a))
doc_prod, doc_attr = np.array(doc_prod), np.array(doc_attr)
queries = [(f"{a} of {doc_prod[i]}", i) for i, a in enumerate(doc_attr)]
rng.shuffle(queries)
train_q, test_q = queries[:80], queries[80:]

# Stage 1: a blurry 'dense' retriever (LSA) - good recall at 20, mediocre ordering
tfidf = TfidfVectorizer(token_pattern=r"\w+").fit(docs)
X = tfidf.transform(docs)
svd = TruncatedSVD(10, random_state=0).fit(X)
unit = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
D = unit(svd.transform(X))
def stage1(q, n=20):
    s = D @ unit(svd.transform(tfidf.transform([q])))[0]
    top = np.argsort(-s)[:n]
    return top, s[top]

# Stage 2: a pair-interaction reranker (stands in for a cross-encoder: it looks at query AND document together)
def pair_features(q, doc_idx, s1):
    qt, dt = q.split(), docs[doc_idx].split()
    first5 = dt[:5]
    return [s1, sum(t in dt for t in qt) / len(qt), float(all(t in first5 for t in qt if t != "of")),
            float(qt[0] in first5), float(qt[-1] == dt[0]), dt.count(qt[-1]) / 3]
Xtr, ytr = [], []
for q, rel in train_q:
    cand, s = stage1(q)
    for c, sc in zip(cand, s):
        Xtr.append(pair_features(q, c, sc))
        ytr.append(int(c == rel))
reranker = LogisticRegression(max_iter=1000).fit(Xtr, ytr)

def evaluate(rerank):
    mrr, r1, r3, r20 = [], [], [], []
    for q, rel in test_q:
        cand, s = stage1(q)
        if rerank:
            cand = cand[np.argsort(-reranker.predict_proba([pair_features(q, c, sc) for c, sc in zip(cand, s)])[:, 1])]
        pos = np.where(cand == rel)[0]
        mrr.append(1 / (pos[0] + 1) if len(pos) else 0)
        r1.append(rel in cand[:1])
        r3.append(rel in cand[:3])
        r20.append(rel in cand)
    return np.mean(r20), np.mean(r1), np.mean(r3), np.mean(mrr)
print(f"{'':22s} {'recall@20':>9s} {'hit@1':>6s} {'hit@3':>6s} {'MRR':>6s}")
for name, rr in [("stage 1 only", False), ("stage 1 + reranker", True)]:
    print(f"{name:22s} " + " ".join(f"{v:{w}.3f}" for v, w in zip(evaluate(rr), (9, 6, 6, 6))))
print("reranking can't add documents stage 1 missed (recall@20 is unchanged) - it fixes the ORDER.")
print("(this toy task is easy once query and document are read together; real-world gains are smaller but usually large)")

# MMR: pick diverse results from candidates that include near-duplicates
cands = ["reset your password in settings security", "reset your password in settings > security page",
         "reset password from the settings security tab", "two-factor codes can be regenerated in security",
         "contact support if your account is locked"]
rel = np.array([0.92, 0.91, 0.90, 0.75, 0.70])
V = unit(TfidfVectorizer().fit_transform(cands).toarray())
sim = V @ V.T
def mmr(rel, sim, k=3, lam=0.5):
    chosen = [int(np.argmax(rel))]
    while len(chosen) < k:
        rest = [i for i in range(len(rel)) if i not in chosen]
        chosen.append(max(rest, key=lambda i: lam * rel[i] - (1 - lam) * max(sim[i, j] for j in chosen)))
    return chosen
print("\ntop-3 by relevance:", [cands[i][:40] for i in np.argsort(-rel)[:3]])
print("top-3 by MMR:      ", [cands[i][:40] for i in mmr(rel, sim)])
print(f"worked example: D {0.7 * 0.9 - 0.3 * 0.95:.3f} vs E {0.7 * 0.8 - 0.3 * 0.3:.3f}")
```

## [mistakes] Common mistakes

- **Expecting reranking to fix poor recall** — if the right chunk isn't in the candidates, it can't be promoted.
- **Too few candidates** (N = 5–10) → little room to improve; **too many** → latency blow-ups.
- **Untruncated long documents** to the cross-encoder → slow and may exceed its max length.
- **Reranker trained on a different domain/language** without evaluation.
- **Returning near-duplicates** in the top-k — use MMR or dedup.
- **Not measuring end-to-end impact** (answer quality, latency).

## [summary] Key takeaways

- Two-stage retrieval: fast high-recall first stage, accurate reranker on the shortlist.
- Cross-encoders (and LLM rerankers) read query and document jointly — more precise, more expensive.
- Reranking improves top-k ordering, not recall; tune N against latency.
- Add MMR for diversity and measure nDCG/hit@k plus downstream answer quality.
