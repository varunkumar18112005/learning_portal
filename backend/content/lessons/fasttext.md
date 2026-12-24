---
slug: fasttext
summary: fastText extends Word2Vec by representing each word as a bag of character n-grams, so it can build vectors for misspelled, rare and never-seen words and handle rich morphology. Learn the subword model, hashing of n-grams, training, the fastText supervised text classifier, pretrained vectors for 157 languages, and trade-offs versus Word2Vec, GloVe and transformers — with a subword embedding model built from scratch.
difficulty: intermediate
minutes: 35
prerequisites: [word-embeddings, tokenization]
visualizations: [dot-product]
next: ner
tags: [fasttext, subword embeddings, character n-grams, out of vocabulary, hashing trick, text classification, morphology]
practice:
  - q: "List the character 3-grams fastText extracts for the word 'where' (with boundary markers)."
    solution: "The word is wrapped as '<where>'. 3-grams: '<wh', 'whe', 'her', 'ere', 're>'. fastText also adds the whole word '<where>' as its own token and usually uses n = 3 to 6. Note that the 3-gram 'her' is different from the word '<her>'."
  - q: "Why can fastText produce a vector for 'unfriendliness' even if it never appeared in training?"
    solution: "Its vector is the sum (or average) of its character n-gram vectors ('<un', 'unf', 'friend', 'ness>', ...). Those n-grams were learned from other words ('friendly', 'unhappy', 'kindness'), so the composed vector lands near related words. Word2Vec and GloVe have no vector for unseen words."
interview:
  - q: "When would you choose fastText?"
    a: "When you need fast, cheap text models or static embeddings that are robust to rare words, typos and morphology: morphologically rich languages (Finnish, Turkish, German), user-generated text with misspellings, domain jargon, many languages (pretrained vectors for 157 languages), on-device or high-throughput classification (fastText supervised trains in seconds on millions of examples), and language identification (lid.176). For best accuracy on understanding tasks with enough compute, fine-tuned transformers win; fastText is a strong baseline and production workhorse."
quiz:
  - kind: mcq
    prompt: "fastText represents a word as:"
    options: ["One atomic vector", "The sum of its character n-gram vectors (plus the word itself)", "A one-hot vector", "A sequence of bytes processed by an RNN"]
    answer: 1
    explanation: "Subword information."
  - kind: mcq
    prompt: "fastText's biggest advantage over Word2Vec is:"
    options: ["Contextual vectors", "Vectors for out-of-vocabulary and misspelled words", "No training needed", "Smaller vocabulary"]
    answer: 1
    explanation: "Composed from n-grams."
  - kind: mcq
    prompt: "To keep memory bounded, fastText stores n-gram vectors using:"
    options: ["A trie", "Hashing into a fixed number of buckets", "Compression with PCA", "No storage"]
    answer: 1
    explanation: "Collisions are tolerated (e.g. 2M buckets)."
---

## [overview] What is fastText?

**fastText** (Bojanowski, Grave, Joulin & Mikolov, Facebook AI, 2016–17) has two parts:

1. **Subword word embeddings**: a word $w$ is represented by its set of character n-grams $G_w$ (n = 3–6, with `<` and `>` boundary markers) plus the word itself:

$$v_w = \sum_{g \in G_w} z_g$$

trained with the skip-gram negative-sampling objective. Example for "where" (n = 3): `<wh, whe, her, ere, re>` + `<where>`.

2. **fastText classifier**: average word and n-gram embeddings of a document → linear softmax layer. Extremely fast, strong baseline.

Memory: n-gram vectors are stored in a hash table of fixed size (e.g. 2 million buckets) — the **hashing trick**.

## [why] Why this matters for AI engineers

- Handles **out-of-vocabulary words, typos and morphology** — common in user-generated text, product catalogues and non-English languages.
- **Pretrained vectors for 157 languages** and a **language identification model** (176 languages) used widely in data pipelines (including LLM pretraining data filtering).
- The supervised classifier trains on millions of documents **in seconds on a CPU** — ideal for high-throughput or edge classification.
- The subword idea foreshadows the BPE/WordPiece tokenizers of transformers.

## [intuition] The intuition

You've never seen "unfriendliness", but you know "un-", "friend" and "-ness", so you understand it immediately. fastText learns vectors for word pieces, then builds any word from its pieces. A misspelling like "freindly" still shares most pieces with "friendly", so it lands nearby.

## [technical] How it works

### Training

Same as skip-gram with negative sampling, except the centre word's vector is the sum of its n-gram vectors; gradients flow to every n-gram. Rare words benefit from n-grams shared with frequent words.

### Hyperparameters

`minn`/`maxn` (n-gram range, 3–6; set 0 to disable subwords), `dim` (100–300), `ws` (window), `neg`, `bucket` (hash size), `epoch`, `lr`.

### Supervised mode

Document vector = average of word (+ word n-gram) embeddings → linear classifier with softmax (hierarchical softmax for many labels). Add bigrams (`wordNgrams=2`) for local order.

### Comparison

| | Word2Vec | GloVe | fastText | Transformers |
|---|---|---|---|---|
| OOV words | ✗ | ✗ | ✓ | ✓ (subword tokenizer) |
| morphology | ✗ | ✗ | ✓ | ✓ |
| contextual | ✗ | ✗ | ✗ | ✓ |
| speed / size | fast / medium | fast / medium | fast / larger | slow / large |

```pysnippet
import fasttext
# unsupervised subword embeddings
model = fasttext.train_unsupervised("corpus.txt", model="skipgram", dim=100, minn=3, maxn=6)
model.get_word_vector("unfriendliness")          # works even if unseen
model.get_nearest_neighbors("freindly")
# supervised classifier: lines like "__label__billing my card was charged twice"
clf = fasttext.train_supervised("train.txt", epoch=10, lr=0.5, wordNgrams=2)
clf.predict("app crashes on startup")
lid = fasttext.load_model("lid.176.bin")
lid.predict("ceci est une phrase")   # (('__label__fr',), ...)
```

## [simple] A simple program to start with

FastText cuts words into small parts, so it can handle new words.

```python
def parts(word):
    return {word[i:i + 3] for i in range(len(word) - 2)}

known = "playing"
new = "played"

print(sorted(parts(known)))
print(sorted(parts(new)))
print("Shared:", sorted(parts(known) & parts(new)))
```

```output
['ayi', 'ing', 'lay', 'pla', 'yin']
['aye', 'lay', 'pla', 'yed']
Shared: ['lay', 'pla']
```

**What it does:** The program has never seen "played", but it shares the parts "lay" and "pla" with "playing". So it can guess that the two words are related.

## [example] Worked example: shared n-grams

"kicked" (unseen) vs "kicking" (seen), n = 3:

- kicked: `<ki, kic, ick, cke, ked, ed>`
- kicking: `<ki, kic, ick, cki, kin, ing, ng>`

They share 3 of the 6 n-grams of "kicked" (`<ki, kic, ick`), and "kicked" also shares `ed>`-style endings with every other past-tense verb. So its composed vector is near both "kicking" (same verb) and other "-ed" words (same tense).

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Verbs with regular inflections, used in three topical contexts
forms = {"kick": ["kick", "kicks", "kicked", "kicking"], "pass": ["pass", "passes", "passed", "passing"],
         "tackle": ["tackle", "tackles", "tackled", "tackling"], "score": ["score", "scores", "scored", "scoring"],
         "bake": ["bake", "bakes", "baked", "baking"], "boil": ["boil", "boils", "boiled", "boiling"],
         "fry": ["fry", "fries", "fried", "frying"], "roast": ["roast", "roasts", "roasted", "roasting"],
         "hum": ["hum", "hums", "hummed", "humming"], "play": ["play", "plays", "played", "playing"],
         "whistle": ["whistle", "whistles", "whistled", "whistling"], "strum": ["strum", "strums", "strummed", "strumming"]}
topics = {"sport": (["kick", "pass", "tackle", "score"], ["ball", "goal", "team", "field", "match"]),
          "cooking": (["bake", "boil", "fry", "roast"], ["oven", "pan", "dinner", "kitchen", "recipe"]),
          "music": (["hum", "play", "whistle", "strum"], ["song", "melody", "band", "stage", "guitar"])}
held_out = {"frying", "kicked", "humming", "roasts"}               # never appear in training
sentences = []
while len(sentences) < 4000:
    verbs, ctx = topics[list(topics)[rng.integers(3)]]
    word = forms[str(rng.choice(verbs))][rng.integers(4)]
    if word in held_out:
        continue
    s = [str(c) for c in rng.choice(ctx, 4)] + [str(rng.choice(["they", "we", "the", "then"]))]
    s.insert(int(rng.integers(0, len(s) + 1)), word)
    sentences.append(s)
vocab = sorted({w for s in sentences for w in s})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
print(f"vocabulary {V}; held-out words in vocabulary: {held_out & set(vocab) or 'none'}")

BUCKETS = 2000
def char_ngrams(word, n_min=3, n_max=5):
    token = f"<{word}>"
    return [token] + [token[i:i + n] for n in range(n_min, n_max + 1) for i in range(len(token) - n + 1)]
def bucket(gram):                                               # deterministic hash into a fixed table
    h = 0
    for ch in gram:
        h = (h * 131 + ord(ch)) % BUCKETS
    return h
print("n-grams of 'where' (n=3):", [g for g in char_ngrams("where", 3, 3)])

subwords = {w: np.array(sorted({bucket(g) for g in char_ngrams(w)})) for w in vocab}
pairs = np.array([(idx[s[i]], idx[s[j]]) for s in sentences for i in range(len(s))
                  for j in range(max(0, i - 2), min(len(s), i + 3)) if j != i])
noise = np.bincount(pairs[:, 1], minlength=V) ** 0.75
noise /= noise.sum()
d, k, lr = 16, 5, 0.05
Z, W_out = rng.normal(0, 0.1, (BUCKETS, d)), np.zeros((V, d))   # n-gram vectors and output (context) vectors
sig = lambda x: 1 / (1 + np.exp(-x))
for epoch in range(2):
    for p in rng.permutation(len(pairs)):
        w, c = pairs[p]
        ids = subwords[vocab[w]]
        v = Z[ids].mean(0)                                       # word vector = mean of its n-gram vectors
        neg = rng.choice(V, k, p=noise)
        s_pos, s_neg = sig(v @ W_out[c]), sig(W_out[neg] @ v)
        grad_v = (s_pos - 1) * W_out[c] + s_neg @ W_out[neg]
        W_out[c] -= lr * (s_pos - 1) * v
        W_out[neg] -= lr * s_neg[:, None] * v
        Z[ids] -= lr * grad_v / len(ids)

def vector(word):                                               # works for ANY string
    v = Z[[bucket(g) for g in char_ngrams(word)]].mean(0)
    return v / np.linalg.norm(v)
E = np.array([vector(w) for w in vocab])
print("\nnearest training words to unseen / misspelled inputs:")
for w in sorted(held_out) + ["kickd", "guitarr"]:
    sims = E @ vector(w)
    print(f"  {w:9s} -> {[vocab[i] for i in np.argsort(-sims)[:4]]}")
print("a Word2Vec/GloVe model would have no vector at all for these words")
```

## [mistakes] Common mistakes

- **Assuming subword vectors are contextual** — "bank" still has one vector.
- **Too small a bucket count** → many hash collisions; too large → memory blow-up.
- **Disabling subwords accidentally** (`minn = maxn = 0`) and losing OOV handling.
- **Over-trusting neighbours driven by surface form** ("kicked" ↔ "licked") — subwords can conflate spelling with meaning.
- **Skipping fastText as a baseline** for large-scale classification.

## [summary] Key takeaways

- fastText = skip-gram over character n-grams: word vector = sum of n-gram vectors.
- It produces vectors for unseen, rare and misspelled words and captures morphology.
- n-grams are hashed into fixed buckets to bound memory.
- Its supervised classifier and language-ID model are fast, strong production baselines; transformers add context.
