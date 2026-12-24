---
slug: glove
summary: GloVe (Global Vectors) learns word embeddings by fitting dot products of word vectors to the logarithm of global co-occurrence counts with a weighted least-squares objective. Learn the co-occurrence matrix, why ratios of probabilities encode meaning, the weighting function, AdaGrad training, how GloVe compares with Word2Vec, and how to use pretrained GloVe vectors — with GloVe implemented from scratch.
difficulty: intermediate
minutes: 35
prerequisites: [word-embeddings, linear-regression]
visualizations: [dot-product]
next: fasttext
tags: [glove, global vectors, co-occurrence matrix, word embeddings, weighted least squares, pretrained embeddings]
practice:
  - q: "What does GloVe's weighting function f(X_ij) do, and why is it needed?"
    solution: "f(x) = (x / x_max)^α for x < x_max (α = 0.75, x_max ≈ 100), else 1; and f(0) = 0. It ignores zero co-occurrences (log 0 is undefined and most pairs are zero), down-weights rare, noisy co-occurrences, and caps the influence of extremely frequent pairs (like 'the', 'of') so they don't dominate the loss."
  - q: "Why does GloVe add the word and context vectors (w + w̃) at the end?"
    solution: "Because the co-occurrence matrix is symmetric, word and context vectors play equivalent roles and differ only due to random initialisation. Summing (or averaging) them reduces noise and typically gives a small improvement on similarity and analogy tasks."
interview:
  - q: "How does GloVe differ from Word2Vec?"
    a: "Word2Vec is predictive and local: it streams over windows, predicting context words with SGD and negative sampling. GloVe is count-based and global: it first builds the full word–context co-occurrence matrix X, then fits w_i·w̃_j + b_i + b̃_j ≈ log X_ij with weighted least squares over the non-zero entries. GloVe's motivation is that ratios of co-occurrence probabilities (P(k|ice)/P(k|steam)) carry meaning and become vector differences. In practice both give similar quality; GloVe trains efficiently once X is built and pretrained GloVe vectors (Wikipedia + Gigaword, Common Crawl, Twitter) are widely available. Levy et al. showed hyperparameters matter more than the algorithm choice."
quiz:
  - kind: mcq
    prompt: "GloVe fits word-vector dot products to:"
    options: ["Raw counts", "The logarithm of co-occurrence counts", "TF-IDF weights", "Labels"]
    answer: 1
    explanation: "w_i·w̃_j + b_i + b̃_j ≈ log X_ij."
  - kind: mcq
    prompt: "GloVe's loss is summed over:"
    options: ["All word pairs including zeros", "Only non-zero co-occurrence entries", "Only the diagonal", "Sentences"]
    answer: 1
    explanation: "f(0) = 0."
  - kind: numeric
    prompt: "Weight f(x) for x = 25, x_max = 100, α = 0.75? (3 decimals)"
    answer: 0.354
    tolerance: 0.001
    explanation: "(0.25)^0.75."
---

## [overview] What is GloVe?

**GloVe** (Pennington, Socher & Manning, 2014) learns word vectors from the **global co-occurrence matrix** $X$, where $X_{ij}$ counts how often word $j$ appears in the context of word $i$.

Objective (weighted least squares over non-zero entries):

$$J = \sum_{i,j:\, X_{ij} > 0} f(X_{ij}) \left( w_i^\top \tilde{w}_j + b_i + \tilde{b}_j - \log X_{ij} \right)^2$$

$$f(x) = \begin{cases} (x / x_{max})^{\alpha} & x < x_{max} \\ 1 & \text{otherwise} \end{cases}, \quad \alpha = 0.75,\ x_{max} = 100$$

Final embedding: $w_i + \tilde{w}_i$.

Pretrained releases: 6B tokens (Wikipedia + Gigaword, 50–300d), 42B/840B (Common Crawl, 300d), Twitter (25–200d).

## [why] Why this matters for AI engineers

- Pretrained GloVe vectors are a **fast, free, widely used** feature source for small models, prototypes and baselines.
- GloVe makes the link between **count-based** (matrix factorisation) and **predictive** (Word2Vec) embeddings explicit — the same idea underlies many recommender-system embeddings (factorising user–item co-occurrence).
- Understanding the weighting trick helps when building embeddings from any co-occurrence data (products bought together, codes in medical records).

## [intuition] The intuition

Consider "ice" and "steam". The word "solid" appears often near "ice" but rarely near "steam"; "gas" is the reverse; "water" appears near both; "fashion" near neither. The **ratio** P(solid | ice) / P(solid | steam) is large, P(gas | ice) / P(gas | steam) is small, and for water and fashion it's ≈ 1. Those ratios capture exactly what distinguishes ice from steam. GloVe designs vectors so that differences of word vectors reproduce the log of these ratios.

## [technical] How it works

### From ratios to the objective

Want $F(w_i - w_j, \tilde{w}_k) = \frac{P_{ik}}{P_{jk}}$. Choosing $F = \exp$ of a dot product gives $w_i^\top \tilde{w}_k = \log P_{ik} = \log X_{ik} - \log X_i$; absorbing $\log X_i$ into biases yields $w_i^\top \tilde{w}_k + b_i + \tilde{b}_k = \log X_{ik}$.

### Building X

- Symmetric window (e.g. ±10 words), often with **distance weighting** $1/d$ (closer words count more).
- Vocabulary truncated to frequent words; sparse storage.

### Training

AdaGrad (per-parameter adaptive learning rates) over shuffled non-zero entries, ~50–100 epochs, dimension 50–300.

### GloVe vs Word2Vec vs fastText

| | GloVe | Word2Vec | fastText |
|---|---|---|---|
| signal | global counts | local windows | local windows + subwords |
| objective | weighted least squares on log counts | negative sampling | negative sampling |
| OOV words | no | no | yes (character n-grams) |
| pretrained | widely available | widely available | 157 languages |

```pysnippet
import numpy as np
def load_glove(path):                                   # e.g. glove.6B.100d.txt
    vectors = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, *nums = line.rstrip().split(" ")
            vectors[word] = np.asarray(nums, dtype=np.float32)
    return vectors
glove = load_glove("glove.6B.100d.txt")
doc_vector = np.mean([glove[w] for w in "the movie was wonderful".split() if w in glove], axis=0)
```

## [simple] A simple program to start with

GloVe starts by counting which words appear together.

```python
sentences = ["ice is cold", "ice is solid", "steam is hot", "steam is gas"]

def together(a, b):
    count = 0
    for sentence in sentences:
        words = sentence.split()
        if a in words and b in words:
            count = count + 1
    return count

print("ice + cold:", together("ice", "cold"))
print("ice + hot:", together("ice", "hot"))
print("steam + hot:", together("steam", "hot"))
```

```output
ice + cold: 1
ice + hot: 0
steam + hot: 1
```

**What it does:** "ice" goes with "cold" but never with "hot". From millions of such counts, GloVe makes a list of numbers for every word.

## [example] Worked example: weights and residuals

Suppose $X_{ij} = 25$ for ("coffee", "cup") and $x_{max} = 100$: $f = 0.25^{0.75} = 0.354$, target $\log 25 = 3.219$. If currently $w^\top \tilde{w} + b + \tilde{b} = 2.5$, the residual is $-0.719$ and the weighted squared error is $0.354 \times 0.517 = 0.183$.

A pair with $X = 1000$ ("of", "the") gets weight 1 (capped) and target $\log 1000 = 6.9$ — it counts, but no more than a moderately frequent pair at $x_{max}$.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Same style of synthetic corpus as the word-embeddings lesson (gender x status, animals, fruits)
people = [("king", "m", "royal"), ("queen", "f", "royal"), ("prince", "m", "royal"), ("princess", "f", "royal"),
          ("man", "m", "common"), ("woman", "f", "common"), ("boy", "m", "common"), ("girl", "f", "common")]
gender_ctx = {"m": ["he", "his", "him"], "f": ["she", "her", "hers"]}
status_ctx = {"royal": ["palace", "crown", "throne", "royal"], "common": ["street", "village", "market", "job"]}
groups = [(["cat", "dog", "horse", "cow"], ["barked", "ate", "ran", "farm", "fur", "pet"]),
          (["apple", "banana", "mango", "grape"], ["sweet", "ripe", "juice", "ate", "tree", "fresh"])]
sentences = []
for _ in range(6000):
    r = rng.random()
    if r < 0.6:
        word, g, s = people[rng.integers(len(people))]
        ctx = [str(rng.choice(gender_ctx[g])), str(rng.choice(status_ctx[s])), str(rng.choice(gender_ctx[g])), str(rng.choice(status_ctx[s]))]
    else:
        words, context = groups[0 if r < 0.8 else 1]
        word = str(rng.choice(words))
        ctx = [str(c) for c in rng.choice(context, 4)]
    ctx.insert(int(rng.integers(0, len(ctx) + 1)), word)
    sentences.append(ctx)
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)

# 1) Co-occurrence matrix with 1/distance weighting
X = np.zeros((V, V))
for s in sentences:
    for i, w in enumerate(s):
        for j in range(max(0, i - 3), min(len(s), i + 4)):
            if j != i:
                X[idx[w], idx[s[j]]] += 1.0 / abs(i - j)
nonzero = np.argwhere(X > 0)
print(f"vocabulary {V}, non-zero co-occurrence entries {len(nonzero)} of {V * V}")

# Probability ratios carry meaning (the ice/steam idea)
P = (X + 0.1) / (X + 0.1).sum(1, keepdims=True)                     # light smoothing avoids division by zero
for probe in ["crown", "she", "he", "fur"]:
    print(f"P({probe}|queen) / P({probe}|woman) = {P[idx['queen'], idx[probe]] / P[idx['woman'], idx[probe]]:7.2f}")
print("large -> specific to queen ('crown'); ~1 -> no difference: shared ('she') or absent for both ('he', 'fur')")

# 2) GloVe training with AdaGrad
def weight(x, x_max=20, alpha=0.75):                # small corpus -> smaller x_max than the usual 100
    return np.where(x < x_max, (x / x_max) ** alpha, 1.0)
d, lr = 8, 0.1
W, Wc = rng.normal(0, 0.1, (V, d)), rng.normal(0, 0.1, (V, d))
b, bc = np.zeros(V), np.zeros(V)
G_W, G_Wc, G_b, G_bc = [np.ones_like(a) for a in (W, Wc, b, bc)]          # AdaGrad accumulators
i_idx, j_idx = nonzero[:, 0], nonzero[:, 1]
logX = np.log(X[i_idx, j_idx])
f = weight(X[i_idx, j_idx])
for epoch in range(1, 201):
    order = rng.permutation(len(i_idx))
    loss = 0.0
    for start in range(0, len(order), 128):
        k = order[start:start + 128]
        i, j = i_idx[k], j_idx[k]
        diff = (W[i] * Wc[j]).sum(1) + b[i] + bc[j] - logX[k]
        loss += 0.5 * np.sum(f[k] * diff ** 2)
        g = (f[k] * diff)[:, None]
        gW, gWc, gb = g * Wc[j], g * W[i], g.ravel()
        for P_, G_, grad, rows in [(W, G_W, gW, i), (Wc, G_Wc, gWc, j)]:
            np.add.at(G_, rows, grad ** 2)
            np.add.at(P_, rows, -lr * grad / np.sqrt(G_[rows]))
        for P_, G_, rows in [(b, G_b, i), (bc, G_bc, j)]:
            np.add.at(G_, rows, gb ** 2)
            np.add.at(P_, rows, -lr * gb / np.sqrt(G_[rows]))
    if epoch in (1, 50, 200):
        print(f"epoch {epoch:3d}: weighted loss {loss / len(i_idx):.4f}")

E = W + Wc
E /= np.linalg.norm(E, axis=1, keepdims=True)
def neighbours(w, k=3):
    sims = E @ E[idx[w]]
    return [vocab[i] for i in np.argsort(-sims) if vocab[i] != w][:k]
for w in ["king", "girl", "dog", "mango"]:
    print(f"nearest to {w!r}: {neighbours(w)}")
v = E[idx["king"]] - E[idx["man"]] + E[idx["woman"]]
print("king - man + woman ->", [vocab[i] for i in np.argsort(-(E @ v)) if vocab[i] not in ("king", "man", "woman")][:2])
print("(neighbours include context words like 'royal' because the final vectors add word and context vectors)")
print(f"weighting function with the paper's x_max=100: f(25) = {float(weight(25, x_max=100)):.3f}, f(1000) = {float(weight(1000, x_max=100)):.1f}")
```

## [mistakes] Common mistakes

- **Including zero entries** in the loss (log 0) or not weighting at all.
- **Forgetting distance weighting / window choices** when comparing to published vectors.
- **Mismatched preprocessing** (pretrained GloVe 6B is lowercased) → many OOV words.
- **Assuming GloVe beats Word2Vec** (or vice versa) — tune and evaluate on your task.
- **Huge vocabularies in memory** — use float16 or restrict to needed words.

## [summary] Key takeaways

- GloVe factorises log co-occurrence counts: $w_i^\top \tilde{w}_j + b_i + \tilde{b}_j \approx \log X_{ij}$.
- A weighting function ignores zeros, down-weights rare pairs and caps frequent ones.
- Ratios of co-occurrence probabilities become vector differences, giving analogy structure.
- Quality is similar to Word2Vec; pretrained GloVe vectors are a convenient static-embedding baseline.
