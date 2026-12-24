---
slug: word-embeddings
summary: Word embeddings represent words as dense vectors where similar words are close together, learned from the contexts words appear in. Learn the distributional hypothesis, Word2Vec (skip-gram and CBOW with negative sampling), count-based PPMI + SVD, vector arithmetic and analogies, evaluating and using embeddings, their biases, and how contextual embeddings from transformers improved on them — with both methods implemented from scratch.
difficulty: intermediate
minutes: 50
prerequisites: [tf-idf, dot-product, svd, logistic-regression]
visualizations: [dot-product, pca]
next: glove
tags: [word embeddings, word2vec, skip-gram, cbow, negative sampling, distributional semantics, ppmi, analogies, contextual embeddings]
practice:
  - q: "Why do one-hot or TF-IDF vectors fail to capture that 'car' and 'automobile' are similar, and how do embeddings fix this?"
    solution: "In one-hot/TF-IDF space every word is its own orthogonal dimension, so the cosine similarity between 'car' and 'automobile' is 0 regardless of meaning. Embeddings learn dense vectors from co-occurrence: words used in similar contexts ('drive', 'engine', 'road') get similar vectors, so cos(car, automobile) is high. This also reduces dimensionality from |V| (e.g. 100,000) to ~100–300."
  - q: "In skip-gram with negative sampling, what is the training objective for a (word, context) pair?"
    solution: "Maximise log σ(u_c · v_w) for the observed context c plus Σ_{k} log σ(−u_{n_k} · v_w) for k negative words n_k sampled from the unigram distribution raised to 0.75. It's logistic regression distinguishing real context words from random ones; v (input) vectors are used as the word embeddings."
  - q: "What is a limitation of static word embeddings like Word2Vec for the word 'bank'?"
    solution: "Each word type has one vector, so 'bank' (river) and 'bank' (finance) share a single averaged representation. Contextual embeddings from ELMo/BERT/transformers compute a different vector for each occurrence based on the sentence, resolving the ambiguity."
interview:
  - q: "Explain how Word2Vec learns embeddings."
    a: "Word2Vec relies on the distributional hypothesis — words in similar contexts have similar meanings. Skip-gram slides a window over text and, for each centre word, predicts surrounding words; CBOW predicts the centre word from the averaged context. A full softmax over the vocabulary is expensive, so negative sampling turns it into binary classification: push σ(u_c·v_w) toward 1 for true context pairs and toward 0 for k random 'negative' words sampled from unigram^0.75. Subsampling frequent words speeds training and improves rare-word vectors. The learned input vectors capture semantic and syntactic regularities (king − man + woman ≈ queen). Levy & Goldberg showed SGNS implicitly factorises a shifted PMI matrix, linking it to count-based methods."
  - q: "How are word embeddings used in modern systems if transformers exist?"
    a: "Static embeddings are cheap, small and fast: good for lightweight classifiers, features in tabular models, keyword expansion, on-device models, and as a baseline. Transformers' input embedding layer is itself a learned embedding table, and sentence-embedding models (SBERT, E5, OpenAI/Cohere embeddings) produce contextual vectors used for semantic search and RAG. The ideas — dense vectors, cosine similarity, contrastive training with negatives — carry directly into modern embedding models."
quiz:
  - kind: mcq
    prompt: "The distributional hypothesis states that:"
    options: ["Words are distributed uniformly", "Words occurring in similar contexts tend to have similar meanings", "Embeddings must be normalised", "Frequent words are important"]
    answer: 1
    explanation: "'You shall know a word by the company it keeps' (Firth)."
  - kind: mcq
    prompt: "Skip-gram predicts:"
    options: ["The centre word from its context", "Context words from the centre word", "The next sentence", "Document labels"]
    answer: 1
    explanation: "CBOW does the reverse."
  - kind: mcq
    prompt: "Negative sampling replaces the full softmax with:"
    options: ["A regression on counts", "Binary classification of true vs randomly sampled context words", "A decision tree", "PCA"]
    answer: 1
    explanation: "Much cheaper per update."
  - kind: mcq
    prompt: "Similarity between embeddings is most commonly measured with:"
    options: ["Euclidean distance on unnormalised vectors only", "Cosine similarity", "Hamming distance", "Jaccard index"]
    answer: 1
    explanation: "Direction encodes meaning; length often tracks frequency."
---

## [overview] What are word embeddings?

A **word embedding** maps each vocabulary word to a dense vector (typically 50–300 dimensions) such that **words with similar meanings are close** (high cosine similarity).

Learning signal — the **distributional hypothesis**: words appearing in similar contexts have similar meanings.

| Method | Idea |
|---|---|
| Count-based: PPMI + SVD, LSA | build word–context co-occurrence statistics, factorise |
| **Word2Vec** (Mikolov et al., 2013) | predict context words (skip-gram) or the centre word (CBOW) |
| GloVe | weighted least squares on log co-occurrence counts |
| fastText | Word2Vec over character n-grams — handles unseen words |
| Contextual (ELMo, BERT, GPT) | a different vector for each occurrence, from the whole sentence |

Famous property — linear regularities: $\vec{king} - \vec{man} + \vec{woman} \approx \vec{queen}$.

## [why] Why this matters for AI engineers

- Embeddings are the **foundation of modern NLP**: every transformer starts with an embedding table; semantic search and RAG run on embedding similarity.
- Static embeddings are still useful: **lightweight classifiers, features for tabular models, query expansion, clustering**.
- Concepts here — **contrastive learning with negatives, cosine similarity, vector arithmetic, bias in embeddings** — reappear in sentence-embedding and multimodal models (CLIP).

## [intuition] The intuition

If you saw "I drank a cup of ___ every morning" and "the ___ was too hot to drink", you'd guess coffee or tea — and you'd conclude coffee and tea are similar, because they fill the same blanks. Word2Vec plays this fill-in-the-blank game billions of times and nudges the vectors of words that share blanks closer together.

## [technical] How it works

### Skip-gram with negative sampling (SGNS)

For each centre word $w$ and context word $c$ within a window (e.g. ±5), with $k$ negatives $n_i \sim P(w)^{3/4}$:

$$\mathcal{L} = -\log \sigma(u_c^\top v_w) - \sum_{i=1}^{k} \log \sigma(-u_{n_i}^\top v_w)$$

- Two matrices: input vectors $v$ (the embeddings) and output vectors $u$.
- Subsample frequent words (drop "the" with high probability).
- SGNS implicitly factorises the PMI matrix shifted by $\log k$ (Levy & Goldberg, 2014).

### Count-based PPMI + SVD

$$\text{PMI}(w, c) = \log \frac{P(w, c)}{P(w)P(c)}, \qquad \text{PPMI} = \max(\text{PMI}, 0)$$

then truncated SVD $\text{PPMI} \approx U_k \Sigma_k V_k^\top$, embeddings $U_k \Sigma_k^{1/2}$.

### Using embeddings

- **Similarity / nearest neighbours** with cosine.
- **Document vectors**: average (or TF-IDF-weighted average) of word vectors → classifier features.
- **Initialisation** of neural models' embedding layers.
- **Evaluation**: word-similarity benchmarks (WordSim-353, SimLex), analogies, and — most important — downstream task performance.

### Bias

Embeddings absorb societal biases in text (e.g. occupation–gender associations). Measure (WEAT), mitigate, and avoid using raw similarities for decisions about people.

### Static vs contextual

Static: one vector per word type ("bank" is ambiguous). Contextual (transformers): vector depends on the sentence — far better for most tasks, at higher compute cost.

```pysnippet
from gensim.models import Word2Vec
model = Word2Vec(sentences=tokenized_corpus, vector_size=100, window=5, min_count=5, sg=1, negative=10, epochs=5)
model.wv.most_similar("king", topn=5)
model.wv.most_similar(positive=["king", "woman"], negative=["man"], topn=1)   # analogy
```

## [simple] A simple program to start with

An embedding turns a word into numbers. Similar words get similar numbers.

```python
import math

words = {              # royal, animal
    "king":  [9, 0],
    "queen": [8, 1],
    "cat":   [0, 9],
}

def distance(a, b):
    return round(math.dist(words[a], words[b]), 1)

print("king and queen:", distance("king", "queen"))
print("king and cat:", distance("king", "cat"))
```

```output
king and queen: 1.4
king and cat: 12.7
```

**What it does:** "king" and "queen" are close to each other; "cat" is far away. Here we chose the numbers ourselves. A real model learns hundreds of numbers for each word.

## [example] Worked example: cosine similarity and an analogy

Toy 3-d vectors: king (0.9, 0.8, 0.1), queen (0.9, 0.1, 0.8), man (0.2, 0.9, 0.1), woman (0.2, 0.1, 0.9).

- king − man + woman = (0.9 − 0.2 + 0.2, 0.8 − 0.9 + 0.1, 0.1 − 0.1 + 0.9) = (0.9, 0.0, 0.9).
- cos with queen: dot = 0.81 + 0 + 0.72 = 1.53; norms √1.62 = 1.273 and √1.46 = 1.208 → cos = 1.53 / 1.538 = 0.995.
- The "royalty" dimension stayed, the "male" dimension was swapped for "female".

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# A synthetic corpus with hidden structure: gender x status for people, plus animals and fruits
people = [("king", "m", "royal"), ("queen", "f", "royal"), ("prince", "m", "royal"), ("princess", "f", "royal"),
          ("man", "m", "common"), ("woman", "f", "common"), ("boy", "m", "common"), ("girl", "f", "common")]
gender_ctx = {"m": ["he", "his", "him"], "f": ["she", "her", "hers"]}
status_ctx = {"royal": ["palace", "crown", "throne", "royal"], "common": ["street", "village", "market", "job"]}
groups = {"animal": (["cat", "dog", "horse", "cow"], ["barked", "ate", "ran", "farm", "fur", "pet"]),
          "fruit": (["apple", "banana", "mango", "grape"], ["sweet", "ripe", "juice", "ate", "tree", "fresh"])}
sentences = []
for _ in range(6000):
    r = rng.random()
    if r < 0.6:
        word, g, s = people[rng.integers(len(people))]
        ctx = [str(rng.choice(gender_ctx[g])), str(rng.choice(status_ctx[s])), str(rng.choice(gender_ctx[g])),
               str(rng.choice(status_ctx[s])), str(rng.choice(["the", "a", "said", "went"]))]
    else:
        words, context = groups["animal" if r < 0.8 else "fruit"]
        word = str(rng.choice(words))
        ctx = [str(c) for c in rng.choice(context, 4)] + [str(rng.choice(["the", "a"]))]
    ctx.insert(int(rng.integers(0, len(ctx) + 1)), word)
    sentences.append(ctx)
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"{len(sentences)} sentences, vocabulary {V}; example: {' '.join(sentences[0])}")

def neighbours(E, w, k=3):
    sims = E @ E[idx[w]]
    return [vocab[i] for i in np.argsort(-sims) if vocab[i] != w][:k]
def analogy(E, a, b, c):
    """a is to b as c is to ?  ->  b - a + c"""
    sims = E @ (E[idx[b]] - E[idx[a]] + E[idx[c]])
    return [vocab[i] for i in np.argsort(-sims) if vocab[i] not in (a, b, c)][0]
normalise = lambda E: E / np.linalg.norm(E, axis=1, keepdims=True)

# Method 1: count-based PPMI + truncated SVD
C = np.zeros((V, V))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 2), min(len(s), i + 3)):
            if j != i:
                C[idx[w], idx[s[j]]] += 1
P = C / C.sum()
pw, pc = P.sum(1, keepdims=True), P.sum(0, keepdims=True)
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(P / (pw * pc)), 0)
U, S, _ = np.linalg.svd(ppmi)
E_svd = normalise(U[:, :10] * np.sqrt(S[:10]))

# Method 2: skip-gram with negative sampling, trained with SGD
pairs = np.array([(idx[s[i]], idx[s[j]]) for s in sentences for i in range(len(s))
                  for j in range(max(0, i - 2), min(len(s), i + 3)) if j != i])
noise = np.bincount(pairs[:, 1], minlength=V) ** 0.75
noise /= noise.sum()
d, k, lr = 16, 5, 0.05
W_in, W_out = rng.normal(0, 0.1, (V, d)), np.zeros((V, d))
sig = lambda z: 1 / (1 + np.exp(-z))
for epoch in range(3):
    order = rng.permutation(len(pairs))
    total = 0.0
    for b in range(0, len(order), 256):
        batch = pairs[order[b:b + 256]]
        w, c = batch[:, 0], batch[:, 1]
        neg = rng.choice(V, (len(batch), k), p=noise)
        vw, uc, un = W_in[w], W_out[c], W_out[neg]
        pos_score, neg_score = sig((vw * uc).sum(1)), sig(np.einsum("bd,bkd->bk", vw, un))
        total += -np.log(pos_score + 1e-9).sum() - np.log(1 - neg_score + 1e-9).sum()
        g_pos, g_neg = pos_score - 1, neg_score                          # gradients of the loss w.r.t. the scores
        grad_vw = g_pos[:, None] * uc + np.einsum("bk,bkd->bd", g_neg, un)
        np.add.at(W_out, c, -lr * g_pos[:, None] * vw)
        np.add.at(W_out, neg, -lr * g_neg[:, :, None] * vw[:, None, :])
        np.add.at(W_in, w, -lr * grad_vw)
    print(f"SGNS epoch {epoch + 1}: average loss per pair {total / len(pairs):.3f}")
E_sgns = normalise(W_in)

for name, E in [("PPMI+SVD", E_svd), ("skip-gram", E_sgns)]:
    print(f"\n{name}:")
    for w in ["king", "cat", "apple", "she"]:
        print(f"  nearest to {w!r}: {neighbours(E, w)}")
    print(f"  man : king :: woman : {analogy(E, 'man', 'king', 'woman')}")
    print(f"  boy : girl :: prince : {analogy(E, 'boy', 'girl', 'prince')}")
    print(f"  cos(king, queen) = {E[idx['king']] @ E[idx['queen']]:.2f}, cos(king, apple) = {E[idx['king']] @ E[idx['apple']]:.2f}")

print("\nnote: in this corpus king/prince (and queen/princess) appear in identical contexts, so 'queen' and 'princess'")
print("are equally correct answers - the analogies recover the gender x royalty structure, not the age difference")

# Worked example with toy vectors
king, queen, man, woman = map(np.array, [(0.9, 0.8, 0.1), (0.9, 0.1, 0.8), (0.2, 0.9, 0.1), (0.2, 0.1, 0.9)])
v = king - man + woman
print(f"\ntoy analogy vector {v.round(2)}, cosine with queen {v @ queen / np.linalg.norm(v) / np.linalg.norm(queen):.3f}")
```

## [mistakes] Common mistakes

- **Comparing unnormalised vectors** (length correlates with frequency) — use cosine.
- **Trusting analogies as evaluation** — measure on your downstream task.
- **Out-of-vocabulary words** silently dropped (use fastText or subword models).
- **Ignoring bias** in pretrained embeddings used for decisions about people.
- **Averaging embeddings of long documents** and expecting nuanced meaning — use sentence-embedding models.
- **Mixing embeddings from different models** (spaces aren't aligned).

## [summary] Key takeaways

- Embeddings map words to dense vectors where similar contexts → similar vectors.
- Word2Vec skip-gram with negative sampling learns them by classifying real vs random context words; count-based PPMI+SVD gives similar results.
- Vector offsets capture relations (king − man + woman ≈ queen); cosine similarity measures relatedness.
- Static embeddings have one vector per word; contextual transformer embeddings resolve ambiguity and dominate modern NLP.
