---
slug: stop-words
summary: Stop words are very frequent function words — the, is, of, and — that are often removed in classical NLP to reduce noise and size. Learn Zipf's law, standard and custom stop-word lists, when removal helps (topic classification, keyword search) and when it hurts (sentiment, negation, phrase queries, authorship, transformers), and data-driven alternatives such as TF-IDF weighting and max_df.
difficulty: beginner
minutes: 25
prerequisites: [text-preprocessing, tokenization]
visualizations: []
next: tf-idf
tags: [stop words, zipf law, function words, text preprocessing, tf-idf, max_df, stylometry, nlp]
practice:
  - q: "Name three situations where removing stop words is harmful."
    solution: "(1) Sentiment/negation: 'not good' becomes 'good'. (2) Phrase or question search: 'to be or not to be', 'The Who', 'flights to London' vs 'flights from London'. (3) Authorship/stylometry and some classification tasks, where function-word frequencies are the strongest signal. Also: any transformer or LLM input, and generation tasks where grammar matters."
  - q: "Instead of a fixed stop-word list, how can you let the data decide which frequent words to drop?"
    solution: "Use document-frequency thresholds — e.g. scikit-learn's max_df=0.8 removes terms appearing in more than 80% of documents (corpus-specific stop words such as 'patient' in clinical notes), and min_df removes very rare terms. TF-IDF also automatically down-weights terms that appear in many documents. Validate the choice on held-out data."
interview:
  - q: "Should you remove stop words? How do you decide?"
    a: "It depends on the model and task. For bag-of-words models on topic-like tasks, removing generic function words shrinks the vocabulary and reduces noise, though TF-IDF already down-weights them and gains are often small. For tasks where function words carry meaning — sentiment with negation, question answering, phrase search, stylometry, translation — removal hurts. Transformers and LLMs should get unmodified text. Decide empirically: compare validation metrics with and without removal, use custom lists (keep negations), or prefer data-driven max_df thresholds."
quiz:
  - kind: mcq
    prompt: "Zipf's law says that a word's frequency is roughly:"
    options: ["Constant", "Inversely proportional to its frequency rank", "Proportional to its length", "Random"]
    answer: 1
    explanation: "The 2nd most common word appears about half as often as the 1st."
  - kind: mcq
    prompt: "scikit-learn's max_df=0.7 removes terms that:"
    options: ["Appear in fewer than 70% of documents", "Appear in more than 70% of documents", "Have more than 7 characters", "Are rare"]
    answer: 1
    explanation: "Corpus-specific stop words."
  - kind: mcq
    prompt: "For which task do stop words often carry the main signal?"
    options: ["Topic classification", "Authorship attribution (stylometry)", "Spam filtering by keywords", "Image classification"]
    answer: 1
    explanation: "Writers differ in function-word habits."
---

## [overview] What are stop words?

**Stop words** are extremely common words — mostly function words (articles, prepositions, pronouns, auxiliaries, conjunctions) — such as *the, a, of, is, and, to, in, it*. Classical NLP pipelines often remove them.

- Lists: scikit-learn `ENGLISH_STOP_WORDS` (318 words), NLTK (~180), spaCy (~330); lists differ and include words like **not**, **no**, **very**.
- **Corpus-specific** stop words: words frequent in your domain ("patient" in clinical notes, "please" in support tickets).
- Data-driven alternatives: `max_df`, TF-IDF weighting.

**Zipf's law**: frequency ∝ 1 / rank. A few words make up a large share of all tokens — in English text the top ~100 words cover roughly half of all word occurrences.

## [why] Why this matters for AI engineers

- Removing stop words can **shrink vocabularies and indexes** and focus models on content words.
- Done blindly it **destroys meaning** (negation, phrases) and signal (style).
- It's a classic interview topic precisely because the answer is "it depends" — you must reason about the task.

## [intuition] The intuition

If you're sorting newspaper articles into sport vs politics, words like "the" and "of" tell you nothing — they're in every article, like the paper and ink. But if you're judging whether a review is positive, "not" is everything; and if you're guessing who wrote an anonymous letter, people's habits with "upon", "whilst" and "the" are a fingerprint.

## [technical] How it works

### Removal

Tokenize → drop tokens in the stop list (case-insensitive) → continue the pipeline. In scikit-learn: `TfidfVectorizer(stop_words="english")` or a custom list.

### Custom lists

Start from a standard list; **keep negations** (`not`, `no`, `never`, `nor`) and task-relevant words; **add** domain boilerplate. Store the list with the model version.

### Data-driven options

- `max_df=0.8`: drop terms in > 80% of documents.
- TF-IDF already gives low IDF to frequent terms.
- Feature selection (chi², mutual information) keeps informative terms only.

### Modern models

Transformers and LLMs need function words for syntax and meaning — never remove them. For **BM25** search, many engines keep stop words in the index but treat them carefully in scoring.

## [simple] A simple program to start with

Stop words are very common words that say little about the topic.

```python
stop_words = {"the", "is", "a", "in", "and"}
sentence = "the cat is in the garden and the dog is in a box"

important = [word for word in sentence.split() if word not in stop_words]
print(important)
```

```output
['cat', 'garden', 'dog', 'box']
```

**What it does:** From 13 words, only 4 are left, and you still know what the text is about. Be careful with words like "not": removing them can change the meaning.

## [example] Worked example: Zipf in a small corpus

In a 10,000-word sample of English news, typical counts: *the* 620, *of* 300, *and* 270, *to* 260, *a* 230. Rank 1 : rank 2 ≈ 2 : 1 as Zipf predicts. Removing a 300-word stop list might delete ~45% of tokens but only ~3% of distinct vocabulary — big savings in index size, small effect on vocabulary.

## [python_full] Full program (longer)

```python
import numpy as np, re
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

rng = np.random.default_rng(0)
print(len(ENGLISH_STOP_WORDS), "words in sklearn's list; includes 'not':", "not" in ENGLISH_STOP_WORDS,
      "| 'never':", "never" in ENGLISH_STOP_WORDS, "| 'very':", "very" in ENGLISH_STOP_WORDS)

# Synthetic corpus: content words carry the topic, function words carry the author's style
topics = {"sport": ["match", "goal", "team", "season", "coach", "league", "player", "score"],
          "tech": ["software", "chip", "data", "startup", "cloud", "model", "device", "network"]}
style = {"A": ["the", "of", "upon", "which", "thus", "hence"], "B": ["a", "and", "so", "that", "very", "also"]}   # all in the stop list
common = ["is", "was", "it", "in", "to", "on", "for", "with", "as", "at"]
docs, topic_y, author_y = [], [], []
for _ in range(400):
    topic, author = rng.choice(list(topics)), rng.choice(list(style))
    words = list(rng.choice(topics[topic], 6)) + list(rng.choice(style[author], 6)) + list(rng.choice(common, 8))
    words += list(rng.choice(topics["sport"] + topics["tech"], 3))          # some topical noise
    rng.shuffle(words)
    docs.append(" ".join(words))
    topic_y.append(topic)
    author_y.append(author)

# Zipf: rank-frequency of the corpus
counts = Counter(w for d in docs for w in d.split()).most_common()
total = sum(c for _, c in counts)
stop_share = sum(c for w, c in counts if w in ENGLISH_STOP_WORDS) / total
print(f"\nin this synthetic corpus stop words are {stop_share:.0%} of all {total} tokens; top 5 words: {counts[:5]}")

for task, y in [("topic", topic_y), ("author", author_y)]:
    for stop in [None, "english"]:
        vec = TfidfVectorizer(stop_words=stop)
        acc = cross_val_score(LogisticRegression(max_iter=2000), vec.fit_transform(docs), y, cv=5).mean()
        print(f"{task:6s} classification, stop_words={str(stop):8s}: accuracy {acc:.3f}, vocabulary {len(vec.vocabulary_)}")

# Data-driven: max_df drops terms that appear in most documents
full_vocab = set(CountVectorizer().fit(docs).vocabulary_)
for max_df in [1.0, 0.6, 0.5]:
    vocab = set(CountVectorizer(max_df=max_df).fit(docs).vocabulary_)
    print(f"max_df={max_df}: vocabulary {len(vocab)}; dropped {sorted(full_vocab - vocab)[:8] or '-'}")

# Negation: what a generic list does to sentiment
for review in ["this phone is not good", "never buying this again", "very very happy with it"]:
    kept = [w for w in review.split() if w not in ENGLISH_STOP_WORDS]
    print(f"{review!r:32s} -> {' '.join(kept)!r}")
```

## [mistakes] Common mistakes

- **Removing negations** with a generic list in sentiment or intent tasks.
- **Removing stop words for transformers/LLMs.**
- **Applying different lists** in training and inference.
- **Assuming removal always helps** — measure it.
- **Forgetting domain stop words** (boilerplate, signatures, template text) that dominate counts.

## [summary] Key takeaways

- Stop words are very frequent function words; Zipf's law means they dominate token counts.
- Removal can shrink vocabularies and help topic-style bag-of-words models, but often changes little.
- It hurts negation-sensitive tasks, phrase search, stylometry and all transformer inputs.
- Prefer custom lists (keep negations), data-driven max_df or TF-IDF weighting, and validate the choice.
