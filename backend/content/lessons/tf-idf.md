---
slug: tf-idf
summary: Bag-of-words and TF-IDF turn documents into sparse vectors of word counts weighted by how distinctive each word is. Learn term frequency, inverse document frequency and its smoothing, normalisation, n-grams, the document-term matrix, cosine similarity, BM25 for search, and why TF-IDF + linear models remain a strong, fast baseline next to embeddings.
difficulty: beginner
minutes: 40
prerequisites: [tokenization, stop-words, norms-distances]
visualizations: []
next: word-embeddings
tags: [tf-idf, bag of words, term frequency, inverse document frequency, bm25, n-grams, document term matrix, cosine similarity, text classification]
practice:
  - q: "A corpus has 1,000 documents. 'model' appears in 100 of them, 'the' in 990. Compute the (unsmoothed) IDF of each with natural log."
    solution: "idf(model) = ln(1000/100) = ln 10 = 2.303. idf(the) = ln(1000/990) = 0.010. 'the' is almost worthless for distinguishing documents, so TF-IDF nearly removes it automatically."
  - q: "Why are bag-of-words models unable to distinguish 'dog bites man' from 'man bites dog', and how can you partially fix it?"
    solution: "Bag-of-words discards order: both sentences have identical counts of 'dog', 'bites', 'man'. Adding n-grams (bigrams 'dog bites', 'bites man' vs 'man bites', 'bites dog') captures local order. Full order and context require sequence models or transformers."
  - q: "Why does BM25 often beat raw TF-IDF for search ranking?"
    solution: "BM25 saturates term frequency (the 10th occurrence of a word adds much less than the 1st, controlled by k1) and normalises for document length (b), so long documents don't win just by repeating terms. It uses a probabilistic IDF. These make relevance scores more robust; BM25 remains the default lexical retriever in Elasticsearch/OpenSearch and in hybrid RAG search."
interview:
  - q: "Explain TF-IDF and when you'd still use it today."
    a: "TF-IDF represents each document as a vector over the vocabulary where each weight is term frequency × inverse document frequency, idf = log(N / df) (scikit-learn uses ln((1 + N)/(1 + df)) + 1), usually L2-normalised. Frequent-in-document but rare-in-corpus terms get high weight. It's sparse, fast, interpretable and needs no training data beyond the corpus. Use it as a strong baseline for text classification (with logistic regression or linear SVM), for keyword-style retrieval (BM25 is its refined cousin), for hybrid search alongside dense embeddings in RAG, for exact-term matching (IDs, error codes, names) where embeddings struggle, and when latency, cost or explainability matter."
quiz:
  - kind: numeric
    prompt: "A term appears 3 times in a 100-word document. Its raw term frequency (count/length) is:"
    answer: 0.03
    tolerance: 0.0001
    explanation: "3 / 100."
  - kind: mcq
    prompt: "A word that appears in every document gets an IDF that is:"
    options: ["Very high", "Close to its minimum (≈ 0, or 1 with sklearn's +1 smoothing)", "Negative and large", "Undefined"]
    answer: 1
    explanation: "It doesn't help distinguish documents."
  - kind: mcq
    prompt: "TF-IDF vectors are typically:"
    options: ["Dense and low-dimensional", "Sparse and high-dimensional", "Binary images", "Recurrent"]
    answer: 1
    explanation: "One dimension per vocabulary term; most entries zero."
  - kind: mcq
    prompt: "Adding bigrams to a bag-of-words model mainly captures:"
    options: ["Word meaning similarity", "Local word order and phrases", "Document length", "Spelling errors"]
    answer: 1
    explanation: "e.g. 'not good', 'new york'."
---

## [overview] What are bag-of-words and TF-IDF?

**Bag-of-words (BoW)** represents a document by counts of each vocabulary word, ignoring order. Stacking documents gives a sparse **document-term matrix** (documents × vocabulary).

**TF-IDF** reweights counts:

$$\text{tfidf}(t, d) = \text{tf}(t, d) \times \text{idf}(t), \qquad \text{idf}(t) = \log \frac{N}{\text{df}(t)}$$

- **tf**: raw count, frequency, or sublinear $1 + \log(\text{count})$.
- **df(t)**: number of documents containing t; N: number of documents.
- scikit-learn default: $\text{idf} = \ln\frac{1 + N}{1 + \text{df}} + 1$ (smoothed), then **L2-normalise** each row.

Options: n-grams (`ngram_range=(1, 2)`), character n-grams (robust to typos), `min_df`/`max_df`, `max_features`, `sublinear_tf`.

## [why] Why this matters for AI engineers

- TF-IDF + logistic regression is a **fast, strong, explainable baseline** for text classification — often within a few points of fine-tuned transformers on topic-style tasks, at a tiny fraction of the cost.
- **BM25** (TF-IDF's search cousin) powers keyword search and is half of **hybrid search** in RAG systems.
- Sparse lexical matching handles **exact terms** — product codes, error messages, names — that dense embeddings can miss.

## [intuition] The intuition

To summarise what a document is about, count its words — but discount words that appear everywhere. "The" appears in every article, so it says nothing; "quarterback" appears in few, so if an article uses it five times, it's probably about American football. TF-IDF is "how much this document uses the word" × "how unusual the word is in the collection".

## [technical] How it works

### Similarity

With L2-normalised TF-IDF vectors, the dot product equals **cosine similarity** — used for duplicate detection, nearest-neighbour search and clustering.

### BM25

$$\text{score}(q, d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{f(t, d)(k_1 + 1)}{f(t, d) + k_1 \left(1 - b + b \frac{|d|}{\text{avgdl}}\right)}$$

with $k_1 \approx 1.2$–2 (tf saturation) and $b \approx 0.75$ (length normalisation).

### Classification

High-dimensional sparse features suit **linear models**: logistic regression, linear SVM, Naive Bayes. Coefficients give interpretable top words per class.

### Limitations

- No word order beyond n-grams; no meaning similarity ("car" vs "automobile" are unrelated dimensions).
- Vocabulary fixed at fit time; out-of-vocabulary words ignored.
- Large sparse matrices — fine for linear models, awkward for some others.

```pysnippet
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=1000, C=4))
clf.fit(train_texts, train_labels)

from rank_bm25 import BM25Okapi
bm25 = BM25Okapi([doc.lower().split() for doc in corpus])
scores = bm25.get_scores("reset password".split())
```

## [simple] A simple program to start with

A word is important when it is common in one text but rare in the others.

```python
import math

texts = ["the cat sat", "the dog ran", "the dog sat"]

def score(word):
    how_many = sum(word in text.split() for text in texts)
    return round(math.log(len(texts) / how_many), 2)

for word in ["the", "dog", "cat"]:
    print(word, "->", score(word))
```

```output
the -> 0.0
dog -> 0.41
cat -> 1.1
```

**What it does:** "the" is in every text, so its score is 0. "cat" is in only one text, so it has the highest score: it tells us the most about that text.

## [example] Worked example: TF-IDF by hand

Three documents: d1 "the cat sat", d2 "the cat ran", d3 "the dog ran fast". N = 3.

| term | df | idf = ln(3/df) |
|---|---|---|
| the | 3 | 0 |
| cat | 2 | 0.405 |
| ran | 2 | 0.405 |
| sat | 1 | 1.099 |
| dog | 1 | 1.099 |
| fast | 1 | 1.099 |

d1 (counts) → TF-IDF: the 0, cat 0.405, sat 1.099. "sat" is d1's most distinctive word; "the" contributes nothing. With sklearn's smoothing, idf(the) = ln(4/4) + 1 = 1 and idf(sat) = ln(4/2) + 1 = 1.693, then rows are L2-normalised.

## [python_full] Full program (longer)

```python
import numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

docs = ["the cat sat", "the cat ran", "the dog ran fast"]

# TF-IDF from scratch (unsmoothed idf, raw counts)
vocab = sorted({w for d in docs for w in d.split()})
N = len(docs)
df = {t: sum(t in d.split() for d in docs) for t in vocab}
idf = {t: np.log(N / df[t]) for t in vocab}
print("idf:", {t: round(float(v), 3) for t, v in idf.items()})
for d in docs:
    c = Counter(d.split())
    print(f"{d!r:20s}", {t: round(float(c[t] * idf[t]), 3) for t in vocab if c[t]})

# scikit-learn's smoothed, L2-normalised version
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
print("\nsklearn idf:", {t: round(float(v), 3) for t, v in zip(vec.get_feature_names_out(), vec.idf_)})
print("row norms (L2-normalised):", np.linalg.norm(X.toarray(), axis=1).round(3))
print("cosine similarities:\n", (X @ X.T).toarray().round(3))

# Word order: unigrams can't tell these apart, bigrams can
pair = ["dog bites man", "man bites dog"]
for ngram in [(1, 1), (1, 2)]:
    M = CountVectorizer(ngram_range=ngram).fit_transform(pair).toarray()
    print(f"ngram_range={ngram}: identical vectors? {np.array_equal(M[0], M[1])}")

# BM25 from scratch vs TF-IDF cosine for search: repetition and document length
corpus = ["reset your password from the account settings page",
          "password password password password password tips and tricks for very long passwords and more passwords",
          "how to reset a forgotten password",
          "billing questions and invoices"]
tokenized = [d.split() for d in corpus]
avgdl = np.mean([len(t) for t in tokenized])
Nd = len(corpus)
def bm25(query, k1=1.5, b=0.75):
    scores = []
    for toks in tokenized:
        tf = Counter(toks)
        s = 0.0
        for t in query.split():
            n_t = sum(t in d for d in tokenized)
            idf_t = np.log((Nd - n_t + 0.5) / (n_t + 0.5) + 1)
            s += idf_t * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(toks) / avgdl))
        scores.append(s)
    return np.array(scores)
q = "reset password"
tf_vec = TfidfVectorizer().fit(corpus)
cos = (tf_vec.transform([q]) @ tf_vec.transform(corpus).T).toarray().ravel()
print(f"\nquery {q!r}")
for d, c, s in zip(corpus, cos, bm25(q)):
    print(f"  tfidf-cos {c:.3f} | bm25 {s:.3f} | {d[:55]}")
print("TF-IDF ranks the keyword-stuffed document above the real answer; BM25's saturation and length normalisation fix that")

# A quick classification baseline with interpretable weights
texts = ["refund my order please", "my payment failed twice", "charged twice for one order", "invoice is wrong",
         "app crashes on login", "cannot log in to my account", "the app freezes when uploading", "error 500 on the website",
         "where is my refund", "billing address update", "password reset link broken", "page not loading on mobile"]
labels = ["billing"] * 4 + ["technical"] * 4 + ["billing", "billing", "technical", "technical"]
vec = TfidfVectorizer()
Xc = vec.fit_transform(texts)
clf = LogisticRegression(C=10, max_iter=1000).fit(Xc, labels)
coef = clf.coef_[0]
names = vec.get_feature_names_out()
print("\ncross-validated accuracy:", round(cross_val_score(LogisticRegression(C=10, max_iter=1000), Xc, labels, cv=3).mean(), 3))
print("most 'technical' words:", list(names[np.argsort(coef)[-5:]][::-1]))
print("most 'billing' words:  ", list(names[np.argsort(coef)[:5]]))
print("prediction for 'I was charged but the app crashed':", clf.predict(vec.transform(["I was charged but the app crashed"]))[0])
```

## [mistakes] Common mistakes

- **Fitting the vectorizer on all data** (including test) — the vocabulary and IDF leak test information.
- **Huge vocabularies without min_df/max_features**, causing memory blow-ups and overfitting.
- **Ignoring n-grams** when negation/phrases matter.
- **Using raw TF-IDF cosine for search** where BM25 is more robust.
- **Expecting semantic matching** ("car" ↔ "automobile") — use embeddings or hybrid search.
- **Different preprocessing** at serving time.

## [summary] Key takeaways

- Bag-of-words counts words; TF-IDF weights them by tf × idf so distinctive words dominate.
- Rows are usually L2-normalised, so dot products are cosine similarities.
- N-grams add local order; BM25 adds tf saturation and length normalisation for search.
- TF-IDF + linear models are fast, interpretable baselines; combine with embeddings for semantic matching.
