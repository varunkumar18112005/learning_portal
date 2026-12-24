---
slug: embeddings
summary: Embeddings turn text, images, code or users into vectors whose geometry reflects meaning, and they underpin semantic search, RAG, clustering, recommendations and classification. Learn how modern embedding models are trained contrastively (InfoNCE with in-batch and hard negatives), pooling and normalisation, similarity metrics, Matryoshka dimensions, int8 and binary quantisation, multimodal embeddings, and how to choose and evaluate them. A contrastive encoder is trained from scratch along the way.
difficulty: intermediate
minutes: 45
prerequisites: [word-embeddings, semantic-search, cross-entropy]
visualizations: [dot-product, pca]
next: pretraining
tags: [embeddings, sentence embeddings, contrastive learning, infonce, hard negatives, matryoshka, binary quantization, mteb, clip, vector representations]
practice:
  - q: "In InfoNCE training with a batch of 64 (query, positive) pairs, how many negatives does each query get for free, and why does batch size matter?"
    solution: "Each query treats the other 63 positives in the batch as negatives (in-batch negatives). Larger batches provide more and harder negatives, giving a tighter contrastive signal and better embeddings — which is why embedding models are trained with very large batches (thousands) or memory banks, plus mined hard negatives."
  - q: "You store 100 million 1024-d float32 embeddings. How much memory, and what do int8 and binary quantisation reduce it to?"
    solution: "float32: 100M × 1024 × 4 bytes = 409.6 GB. int8: 102.4 GB (4× smaller). Binary (1 bit per dimension): 12.8 GB (32× smaller). Binary search is often followed by rescoring the top candidates with full-precision vectors to recover accuracy."
  - q: "Why should you not compare embeddings produced by two different models?"
    solution: "Each model defines its own vector space; dimensions have no shared meaning, and even same-size spaces are arbitrarily rotated and scaled relative to each other. Similarities across models are meaningless. If you change the model, re-embed the whole corpus."
interview:
  - q: "How are modern text embedding models trained?"
    a: "Start from a pretrained transformer encoder (or a decoder LLM). Pool token outputs (mean pooling or the [CLS]/last token) into one vector, usually L2-normalised. Train contrastively on (query, positive) pairs from weakly supervised web data — titles and bodies, questions and answers — and then curated datasets (MS MARCO, NLI, retrieval tasks), with the InfoNCE loss: softmax cross-entropy over similarity scores scaled by a temperature, using in-batch negatives and mined hard negatives (often filtered with a cross-encoder to avoid false negatives). Add instructions or prefixes for asymmetric tasks ('query:'/'passage:'), Matryoshka losses for truncatable dimensions, and multilingual data. Evaluate on MTEB/BEIR and, most importantly, on your own domain queries."
quiz:
  - kind: mcq
    prompt: "In contrastive training, a 'hard negative' is:"
    options: ["A random document", "A document that looks relevant to the query but is not", "A duplicate of the positive", "An empty string"]
    answer: 1
    explanation: "Teaches fine distinctions."
  - kind: mcq
    prompt: "For L2-normalised embeddings, cosine similarity equals:"
    options: ["Euclidean distance", "The dot product", "Manhattan distance", "Zero"]
    answer: 1
    explanation: "Norms are 1."
  - kind: mcq
    prompt: "Matryoshka embeddings allow you to:"
    options: ["Encode images", "Truncate vectors to fewer dimensions with modest quality loss", "Skip normalisation", "Train without data"]
    answer: 1
    explanation: "Important information is packed into early dimensions."
  - kind: mcq
    prompt: "CLIP embeds:"
    options: ["Only text", "Images and text into a shared space", "Audio only", "Graphs"]
    answer: 1
    explanation: "Contrastive image–text pretraining."
---

## [overview] What are embeddings?

An **embedding** is a dense vector representation $f(x) \in \mathbb{R}^d$ where **similar items are close** (high cosine similarity).

| Type | Examples | Uses |
|---|---|---|
| Text (sentence/passage) | E5, BGE, GTE, Nomic, SBERT, OpenAI/Cohere/Voyage APIs | semantic search, RAG, clustering, classification |
| Code | code embedding models | code search |
| Image / multimodal | CLIP, SigLIP | image search, zero-shot image classification |
| Users / items | two-tower recommenders | recommendations |
| Token embeddings | the input table of an LLM | model internals |

Key properties: **dimension** (256–4096), **max input length**, **normalisation**, **similarity metric**, **languages/domains**, **cost**.

## [why] Why this matters for AI engineers

- Embeddings are the **retrieval backbone of RAG** and semantic search; their quality caps the whole system.
- They turn unstructured data into **features** for classifiers, clustering, deduplication, anomaly detection and recommendations.
- Engineering choices — **model, chunking, dimensions, quantisation, index** — drive cost and latency at scale.

## [intuition] The intuition

Training an embedding model is like arranging a giant library so that books on the same subject sit together. You show the model a question and its correct answer and say "put these close", while pushing away the other answers in the batch. After millions of such nudges, the map organises itself by meaning.

## [technical] How it works

### Architecture

Transformer encoder (or LLM) → pooling (mean of token vectors, or [CLS]/last token) → optional projection → L2 normalisation.

### Contrastive loss (InfoNCE)

For a batch of $B$ pairs $(q_i, p_i)$ with normalised embeddings and temperature $\tau$ (≈ 0.01–0.05):

$$\mathcal{L} = -\frac{1}{B}\sum_i \log \frac{\exp(q_i \cdot p_i / \tau)}{\sum_{j} \exp(q_i \cdot p_j / \tau)}$$

— cross-entropy where the "class" is the matching positive. Add **hard negatives** per query. CLIP uses the same loss symmetrically over images and captions.

### Practical features

- **Asymmetric prefixes**: "query: …" vs "passage: …" for E5-style models.
- **Matryoshka Representation Learning**: losses at several prefix lengths, so you can truncate 1024 → 256 dims.
- **Quantisation**: int8 (4×), binary (32×) + rescoring.
- **Long inputs**: chunk; pooling over very long texts blurs meaning.

### Evaluation and selection

MTEB/BEIR leaderboards as a starting point; then your own labelled queries (recall@k, nDCG); check latency, dimension, licence, languages, max tokens and cost per million tokens.

```pysnippet
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-base-en-v1.5")
q = model.encode(["how do I reset my password"], normalize_embeddings=True)
d = model.encode(["Password reset steps for your account", "Shipping times for international orders"], normalize_embeddings=True)
print(q @ d.T)                          # cosine similarities
model_small = SentenceTransformer("nomic-ai/nomic-embed-text-v1.5", trust_remote_code=True, truncate_dim=256)   # Matryoshka
```

## [simple] A simple program to start with

An embedding is a list of numbers that describes something. Similar things have similar numbers.

```python
import math

films = {                      # action, comedy
    "Fast Cars": [9, 2],
    "Space War": [8, 1],
    "Funny Family": [1, 9],
}

def similarity(a, b):
    dot = a[0] * b[0] + a[1] * b[1]
    return round(dot / (math.hypot(*a) * math.hypot(*b)), 2)

print("Fast Cars / Space War:", similarity(films["Fast Cars"], films["Space War"]))
print("Fast Cars / Funny Family:", similarity(films["Fast Cars"], films["Funny Family"]))
```

```output
Fast Cars / Space War: 1.0
Fast Cars / Funny Family: 0.32
```

**What it does:** This is **cosine similarity**. Close to 1 means very similar. So a person who liked "Fast Cars" may like "Space War" too.

## [example] Worked example: InfoNCE for one query

Normalised similarities of query $q_1$ to the batch positives: $p_1$ 0.80 (its match), $p_2$ 0.30, $p_3$ 0.50; $\tau = 0.1$.

Logits: 8, 3, 5 → softmax probability of $p_1$ = $e^8 / (e^8 + e^3 + e^5) = 2981 / (2981 + 20 + 148) = 0.947$ → loss $= -\ln 0.947 = 0.055$. If $p_3$ were a hard negative at 0.75, the probability drops to $e^8/(e^8 + e^3 + e^{7.5}) = 0.62$ and the loss rises to 0.48 — the gradient pushes $p_3$ away.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Synthetic paired data: queries and documents are noisy views of shared latent 'meanings',
# observed through DIFFERENT projections (like questions vs passages written differently)
n_topics, d_latent, d_in, d_emb = 300, 16, 64, 32
meaning = rng.normal(size=(n_topics, d_latent))
A_q, A_d = rng.normal(size=(d_latent, d_in)), rng.normal(size=(d_latent, d_in))
def sample(idx, A, noise=3.0):
    return meaning[idx] @ A + noise * rng.normal(size=(len(idx), d_in))
train_ids, test_ids = np.arange(0, 250), np.arange(250, 300)
normalise = lambda M: M / np.linalg.norm(M, axis=1, keepdims=True)

def recall_at_1(Wq, Wd, ids):
    Q, D = normalise(sample(ids, A_q) @ Wq), normalise(sample(ids, A_d) @ Wd)
    return np.mean(np.argmax(Q @ D.T, axis=1) == np.arange(len(ids)))

# Two-tower linear encoders trained with InfoNCE (in-batch negatives), plain gradient descent
Wq, Wd = rng.normal(0, 0.1, (d_in, d_emb)), rng.normal(0, 0.1, (d_in, d_emb))
print(f"before training: recall@1 on unseen topics = {recall_at_1(Wq, Wd, test_ids):.2f} (chance {1 / len(test_ids):.2f})")
tau, lr = 0.1, 0.05
for step in range(1, 1501):
    batch = rng.choice(train_ids, 64, replace=False)
    Xq, Xd = sample(batch, A_q), sample(batch, A_d)
    Zq_raw, Zd_raw = Xq @ Wq, Xd @ Wd
    nq, nd = np.linalg.norm(Zq_raw, axis=1, keepdims=True), np.linalg.norm(Zd_raw, axis=1, keepdims=True)
    Zq, Zd = Zq_raw / nq, Zd_raw / nd
    logits = Zq @ Zd.T / tau
    P = np.exp(logits - logits.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    loss = -np.mean(np.log(P[np.arange(64), np.arange(64)]))
    G = (P - np.eye(64)) / 64 / tau                                   # dLoss/dlogits * 1/tau
    dZq, dZd = G @ Zd, G.T @ Zq
    dZq_raw = (dZq - Zq * (dZq * Zq).sum(1, keepdims=True)) / nq      # back through L2 normalisation
    dZd_raw = (dZd - Zd * (dZd * Zd).sum(1, keepdims=True)) / nd
    Wq -= lr * Xq.T @ dZq_raw
    Wd -= lr * Xd.T @ dZd_raw
    if step in (1, 500, 1500):
        print(f"step {step:4d}: InfoNCE loss {loss:.3f} (random = ln 64 = {np.log(64):.2f}), test recall@1 {recall_at_1(Wq, Wd, test_ids):.2f}")

# Worked example
for sims in ([0.80, 0.30, 0.50], [0.80, 0.30, 0.75]):
    z = np.array(sims) / 0.1
    p = np.exp(z - z.max())
    p /= p.sum()
    print(f"similarities {sims}: p(positive) = {p[0]:.3f}, loss = {-np.log(p[0]):.3f}")

# Dimension truncation and quantisation trade-offs: can each query still find its source document in the top 10?
docs = normalise(rng.normal(size=(5000, 256)) @ np.diag(np.linspace(3, 0.2, 256)) @ np.linalg.qr(rng.normal(size=(256, 256)))[0])
queries = normalise(docs[:500] + 0.2 * rng.normal(size=(500, 256)))
def hit10(Q, D):
    top = np.argsort(-(Q @ D.T), axis=1)[:, :10]
    return np.mean([i in t for i, t in enumerate(top)])
_, _, Vt = np.linalg.svd(docs - docs.mean(0), full_matrices=False)    # 'Matryoshka-like': most important directions first
docs_m, queries_m = docs @ Vt.T, queries @ Vt.T
for dims in [256, 128, 64]:
    print(f"first {dims:3d} dims: raw order hit@10 {hit10(normalise(queries[:, :dims]), normalise(docs[:, :dims])):.3f} | "
          f"importance-ordered hit@10 {hit10(normalise(queries_m[:, :dims]), normalise(docs_m[:, :dims])):.3f}")
print("Matryoshka training puts the most useful information first, so truncated vectors stay accurate")
scale = 127 / np.abs(docs).max()
print(f"int8 vectors:  hit@10 {hit10(queries, np.round(docs * scale) / scale):.3f}, memory x0.25")
bq, bd = np.sign(queries), np.sign(docs)
cand = np.argsort(-(bq @ bd.T), axis=1)[:, :100]
rescored = [c[np.argsort(-(docs[c] @ q))[:10]] for q, c in zip(queries, cand)]
print(f"binary only:   hit@10 {hit10(bq, bd):.3f}, memory x0.03")
print(f"binary search + float rescoring of the top 100: hit@10 {np.mean([i in t for i, t in enumerate(rescored)]):.3f}")
print(f"\n100M x 1024-d: float32 {100e6 * 1024 * 4 / 1e9:.1f} GB, int8 {100e6 * 1024 / 1e9:.1f} GB, binary {100e6 * 1024 / 8 / 1e9:.1f} GB")
```

## [mistakes] Common mistakes

- **Mixing embeddings from different models** or versions in one index.
- **Ignoring required prefixes/instructions** ("query:" / "passage:") for asymmetric models.
- **Embedding whole long documents** instead of meaningful chunks.
- **Choosing by leaderboard alone** without testing on your queries and languages.
- **Forgetting normalisation** when the index uses dot product.
- **Treating similarity scores as calibrated probabilities** — thresholds must be tuned per model.

## [summary] Key takeaways

- Embeddings map items to vectors where distance reflects meaning; they power search, RAG and clustering.
- Modern models are transformers trained contrastively with InfoNCE, in-batch and hard negatives.
- Normalised vectors make cosine = dot product; Matryoshka and int8/binary quantisation cut cost.
- Choose models by evaluation on your own data, and re-embed everything when you switch models.
