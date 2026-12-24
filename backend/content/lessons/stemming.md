---
slug: stemming
summary: Stemming chops word endings with rules so that related forms (connect, connected, connecting) map to one stem. Learn how suffix-stripping stemmers such as Porter and Snowball work, over- and under-stemming errors, when stemming helps search and bag-of-words models, how it differs from lemmatization, and why it is rarely used with transformers.
difficulty: beginner
minutes: 25
prerequisites: [text-preprocessing, tokenization]
visualizations: []
next: lemmatization
tags: [stemming, porter stemmer, snowball, suffix stripping, text normalization, information retrieval, nlp]
practice:
  - q: "Give one example each of over-stemming and under-stemming."
    solution: "Over-stemming: unrelated words collapse to the same stem — 'universal', 'university', 'universe' → 'univers' (Porter), merging different meanings. Under-stemming: related forms get different stems — 'absorption' vs 'absorbing' ('absorpt' vs 'absorb'), or irregular forms like 'ran'/'run' and 'mice'/'mouse', which suffix rules cannot handle."
  - q: "Would you stem text before computing BERT embeddings for semantic search?"
    solution: "No. BERT's WordPiece tokenizer and contextual model already handle morphology, and stems like 'happi' are unnatural inputs that the model never saw in pretraining, degrading embeddings. Stemming is useful for lexical search (BM25) and bag-of-words models, not for transformer inputs."
interview:
  - q: "Stemming vs lemmatization?"
    a: "Stemming applies fast, language-specific heuristic rules that strip suffixes, producing stems that may not be real words ('studies' → 'studi') and making errors with irregular forms. Lemmatization uses vocabulary and morphological analysis — often with part-of-speech tags — to return the dictionary form ('studies' → 'study', 'better' → 'good' as an adjective, 'ran' → 'run'). Stemming is faster and needs no dictionary, good for search recall; lemmatization is more accurate and interpretable but slower and language-resource dependent. For transformers, neither is usually needed."
quiz:
  - kind: mcq
    prompt: "Stemming 'studies' with the Porter stemmer gives:"
    options: ["study", "studi", "studies", "stud"]
    answer: 1
    explanation: "Stems need not be dictionary words."
  - kind: mcq
    prompt: "Stemming mainly improves which property of keyword search?"
    options: ["Precision", "Recall — matching more word variants", "Latency only", "Ranking diversity"]
    answer: 1
    explanation: "'connect' matches 'connected', 'connecting'."
  - kind: mcq
    prompt: "Stemming cannot handle:"
    options: ["Plural -s", "Irregular forms like 'went' → 'go'", "-ing endings", "-ed endings"]
    answer: 1
    explanation: "Needs a dictionary (lemmatization)."
---

## [overview] What is stemming?

**Stemming** reduces words to a **stem** by removing affixes with rules:

| Word | Porter stem |
|---|---|
| connect, connected, connecting, connection | connect |
| studies, studying | studi, studi |
| happiness | happi |
| generously | gener |
| university, universe | univers (over-stemming) |

Popular stemmers:

- **Porter** (1980): five phases of English suffix rules with a "measure" condition.
- **Snowball / Porter2**: improved Porter, with versions for many languages.
- **Lancaster**: aggressive (shorter stems, more over-stemming).

## [why] Why this matters for AI engineers

- **Search engines** (BM25/Elasticsearch analyzers) use stemming to match "running shoes" with "run shoe" — higher recall.
- For **bag-of-words models with little data**, merging word forms reduces sparsity.
- Knowing its limits avoids applying it where it harms (transformer inputs, generation, entity names).

## [intuition] The intuition

Stemming is like trimming branches to find the trunk: cut off "-ing", "-ed", "-ness", "-ly" and what's left is (roughly) the root. It's fast and needs no dictionary, but it trims blindly — sometimes too much ("university" and "universe" end up on the same stump) and sometimes not enough ("ran" keeps no visible connection to "run").

## [technical] How it works

### Porter's measure

Words are viewed as `[C](VC)^m[V]` (consonant/vowel groups); **m** counts VC sequences. Rules apply only when the remaining stem has enough measure, e.g. `(m > 0) EED → EE` ("agreed" → "agree", but "feed" stays).

Phases (simplified):

1. Plurals and -ed/-ing: `SSES → SS`, `IES → I`, `S → ∅`; `(*v*) ING → ∅`, `(*v*) ED → ∅`.
2. Derivational suffixes: `ATIONAL → ATE`, `IZATION → IZE`, `FULNESS → FUL`.
3. More: `ICATE → IC`, `NESS → ∅`.
4. Remove `-ANCE, -ENCE, -ER, -IC, -ABLE, -MENT, ...` when m > 1.
5. Tidy: remove final `-E`, reduce double `L`.

### Errors

- **Over-stemming**: different words → same stem (lower precision).
- **Under-stemming**: same lemma → different stems (lower recall).

### When to use

| Setting | Stem? |
|---|---|
| BM25 keyword search, small-data TF-IDF | often helpful |
| Transformer embeddings, LLM prompts | no |
| Named entities, product codes | no |
| Morphologically rich languages | prefer lemmatization or subwords |

```pysnippet
from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer
words = ["connection", "studies", "generously", "university", "running"]
for stemmer in [PorterStemmer(), SnowballStemmer("english"), LancasterStemmer()]:
    print(type(stemmer).__name__, [stemmer.stem(w) for w in words])
```

## [simple] A simple program to start with

Stemming cuts off the end of a word.

```python
def stem(word):
    for ending in ["ing", "ed", "s"]:
        if word.endswith(ending):
            return word[:-len(ending)]
    return word

for word in ["playing", "played", "plays", "play"]:
    print(word, "->", stem(word))
```

```output
playing -> play
played -> play
plays -> play
play -> play
```

**What it does:** All four words become "play", so a search for one of them finds them all. It is quick, but sometimes wrong: "running" would become "runn".

## [example] Worked example: stemming improves recall

Query: "connecting devices". Documents: (1) "how to connect a device", (2) "device connections explained", (3) "printer setup".

- No stemming: "devices" ≠ "device" and "connecting" ≠ "connect", so **no document shares a term** with the query.
- With stemming: query → `connect devic`; doc 1 → `connect devic`, doc 2 → `devic connect explain` → **docs 1 and 2 match**.

## [python_full] Full program (longer)

```python
import re
from collections import Counter

VOWELS = set("aeiou")
def is_consonant(word, i):
    ch = word[i]
    if ch in VOWELS:
        return False
    if ch == "y":
        return i == 0 or not is_consonant(word, i - 1)
    return True
def measure(stem):
    """Porter's m: number of vowel-consonant sequences."""
    pattern = "".join("c" if is_consonant(stem, i) else "v" for i in range(len(stem)))
    return len(re.findall(r"v+c+", pattern))
def has_vowel(stem):
    return any(not is_consonant(stem, i) for i in range(len(stem)))

STEP2 = {"ational": "ate", "tional": "tion", "enci": "ence", "anci": "ance", "izer": "ize", "ization": "ize",
         "ation": "ate", "ator": "ate", "alism": "al", "iveness": "ive", "fulness": "ful", "ousness": "ous",
         "aliti": "al", "iviti": "ive", "biliti": "ble", "alli": "al", "entli": "ent", "eli": "e", "ousli": "ous"}
STEP3 = {"icate": "ic", "ative": "", "alize": "al", "iciti": "ic", "ical": "ic", "ful": "", "ness": ""}
STEP4 = ["ement", "ance", "ence", "able", "ible", "ment", "ant", "ent", "ism", "ate", "iti", "ous", "ive", "ize", "ion", "al", "er", "ic", "ou"]

def porter_lite(word):
    """A compact version of the Porter stemmer's main rules (illustrative, not complete)."""
    w = word.lower()
    if len(w) <= 2:
        return w
    # Step 1a: plurals
    for suf, rep in [("sses", "ss"), ("ies", "i"), ("ss", "ss"), ("s", "")]:
        if w.endswith(suf):
            w = w[: len(w) - len(suf)] + rep
            break
    # Step 1b: -ed / -ing
    for suf in ["eed", "ed", "ing"]:
        if w.endswith(suf):
            stem = w[: -len(suf)]
            if suf == "eed":
                if measure(stem) > 0:
                    w = stem + "ee"
            elif has_vowel(stem):
                w = stem
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif len(w) > 1 and w[-1] == w[-2] and w[-1] not in "lsz":
                    w = w[:-1]
            break
    # Step 1c: y -> i
    if w.endswith("y") and has_vowel(w[:-1]):
        w = w[:-1] + "i"
    # Steps 2-4: derivational suffixes, conditioned on the measure of what remains
    for table, min_m in [(STEP2, 0), (STEP3, 0)]:
        for suf in sorted(table, key=len, reverse=True):
            if w.endswith(suf) and measure(w[: -len(suf)]) > min_m:
                w = w[: -len(suf)] + table[suf]
                break
    for suf in STEP4:
        if w.endswith(suf) and measure(w[: -len(suf)]) > 1:
            w = w[: -len(suf)]
            break
    # Step 5: final -e and double l
    if w.endswith("e") and measure(w[:-1]) > 1:
        w = w[:-1]
    if w.endswith("ll") and measure(w) > 1:
        w = w[:-1]
    return w

for group in [["connect", "connected", "connecting", "connection", "connections"],
              ["study", "studies", "studying"], ["happy", "happiness"], ["agreed", "feed"],
              ["university", "universe", "universal"], ["run", "running", "ran"], ["generous", "generously"]]:
    print(" | ".join(f"{w} -> {porter_lite(w)}" for w in group))

# Recall in keyword search
docs = ["how to connect a device", "device connections explained", "printer setup guide"]
query = "connecting devices"
def match(query, doc, stem):
    norm = (lambda t: porter_lite(t)) if stem else (lambda t: t)
    return set(map(norm, query.split())) & set(map(norm, doc.split()))
for stem in [False, True]:
    print(f"\nstemming={stem}:")
    for d in docs:
        print(f"  {d!r}: shared terms {sorted(match(query, d, stem)) or '-'}")

# Vocabulary reduction on a small corpus
text = """Researchers are researching new learning methods. The learners learned quickly while the researcher
published research papers on learning, teaching and taught courses. Teachers teach; students study and studied."""
tokens = re.findall(r"[a-z]+", text.lower())
print(f"\nvocabulary: {len(set(tokens))} word forms -> {len(set(map(porter_lite, tokens)))} stems")
print("note 'taught' and 'teach' stay separate - irregular forms need lemmatization")
```

## [mistakes] Common mistakes

- **Stemming text for transformers or LLMs.**
- **Displaying stems to users** ("happi", "gener") — keep the original for display.
- **Stemming queries but not documents** (or vice versa) — analyzers must match.
- **Over-stemming domain terms** (product names, medical terms) — use protected-word lists.
- **Using English stemmers on other languages.**

## [summary] Key takeaways

- Stemming strips suffixes with heuristic rules (Porter, Snowball, Lancaster); stems need not be real words.
- It improves recall in keyword search and reduces sparsity for bag-of-words models.
- It makes over- and under-stemming errors and can't handle irregular forms.
- Don't stem inputs to transformer models; use lemmatization when you need real dictionary forms.
