---
slug: lemmatization
summary: Lemmatization maps each word to its dictionary form (lemma) using vocabulary and grammar — 'ran' → 'run', 'better' → 'good', 'mice' → 'mouse'. Learn how part-of-speech tags drive lemmatization, rule-plus-exception lemmatizers, spaCy and WordNet tools, morphologically rich languages, and when lemmatization beats stemming or is unnecessary.
difficulty: beginner
minutes: 25
prerequisites: [stemming, tokenization]
visualizations: []
next: stop-words
tags: [lemmatization, lemma, morphology, part of speech, pos tagging, spacy, wordnet, text normalization]
practice:
  - q: "Why does a lemmatizer need part-of-speech information? Give an example."
    solution: "The same surface form can have different lemmas depending on its role: 'saw' is the past tense of the verb 'see' but also the noun 'saw' (a tool); 'meeting' can be a noun ('a meeting') or the verb 'meet'; 'better' is the comparative adjective of 'good' or the verb 'better'. Without the POS tag the lemmatizer must guess — WordNet's lemmatizer defaults to noun, leaving 'running' unchanged unless told it's a verb."
  - q: "For a German or Finnish search engine, would you rather use a stemmer or a lemmatizer? Why?"
    solution: "Usually a lemmatizer (plus compound splitting for German). Morphologically rich languages have many inflected forms per word and many irregularities; crude suffix stripping makes more errors, while dictionary/morphology-based lemmatization groups forms correctly. Subword tokenizers in multilingual transformers are another option for neural pipelines."
interview:
  - q: "When would you use lemmatization in a modern NLP system?"
    a: "When you need interpretable, normalised word forms: keyword extraction and topic modelling (so 'model', 'models', 'modelled' count together), lexical search in morphologically rich languages, rule-based information extraction, analytics dashboards with term counts, and preparing features for classical models on small data. For transformer embeddings or LLM inputs, lemmatization is unnecessary and can remove information (tense, number) the model uses."
quiz:
  - kind: mcq
    prompt: "The lemma of 'mice' is:"
    options: ["mic", "mice", "mouse", "mous"]
    answer: 2
    explanation: "Irregular plural — needs a dictionary."
  - kind: mcq
    prompt: "Compared with stemming, lemmatization is:"
    options: ["Faster and cruder", "Slower but returns real dictionary words", "Identical", "Only for numbers"]
    answer: 1
    explanation: "Uses vocabulary and morphology."
  - kind: mcq
    prompt: "Lemmatizing 'better' as an adjective gives:"
    options: ["bett", "better", "good", "best"]
    answer: 2
    explanation: "Comparative of 'good'."
---

## [overview] What is lemmatization?

**Lemmatization** converts a word to its **lemma** — the canonical dictionary form — taking its grammatical role into account.

| Word (POS) | Lemma | Porter stem |
|---|---|---|
| running (verb) | run | run |
| ran (verb) | run | ran |
| studies (noun/verb) | study | studi |
| better (adjective) | good | better |
| mice (noun) | mouse | mice |
| was (verb) | be | wa |
| meeting (noun) / meeting (verb) | meeting / meet | meet |

Approaches:

- **Dictionary + rules**: exception lists for irregular forms + suffix rules per POS (WordNet lemmatizer, spaCy's rule-based lemmatizer).
- **Morphological analysers**: finite-state tools for rich morphology (Finnish, Turkish, Arabic).
- **Statistical / neural lemmatizers**: learned from annotated corpora (Stanza, spaCy trainable lemmatizer).

## [why] Why this matters for AI engineers

- Produces **interpretable normalised terms** for analytics, keyword extraction, topic modelling and search facets.
- Improves classical models and search in **morphologically rich languages**.
- Understanding POS-dependent normalisation helps you build **rule-based extraction** (e.g. find all mentions of "buy" in any tense).

## [intuition] The intuition

A stemmer trims words with scissors; a lemmatizer looks them up in a dictionary. To look up "saw" correctly, it first checks the sentence: in "I saw a bird" it's the verb "see"; in "the saw is sharp" it's the noun "saw". That context check is part-of-speech tagging.

## [technical] How it works

### Pipeline

1. Tokenize.
2. **POS-tag** each token (noun, verb, adjective, adverb...).
3. Look up irregular forms in an exception table for that POS (`went → go`, `children → child`).
4. Otherwise apply POS-specific suffix rules, checking the result exists in the vocabulary (`studies → study`: rule `-ies → -y`).
5. Fall back to the word itself.

### Tools

```pysnippet
import spacy
nlp = spacy.load("en_core_web_sm")
print([(t.text, t.pos_, t.lemma_) for t in nlp("The children ran to the meeting and saw better results")])

from nltk.stem import WordNetLemmatizer
lem = WordNetLemmatizer()
print(lem.lemmatize("running"), lem.lemmatize("running", pos="v"), lem.lemmatize("better", pos="a"))
# running run good   (default POS is noun)
```

### Lemmatization vs stemming

| | Stemming | Lemmatization |
|---|---|---|
| output | stem (maybe not a word) | dictionary word |
| irregular forms | no | yes |
| needs POS/dictionary | no | yes |
| speed | very fast | slower |
| best for | search recall, quick BoW | analytics, rich morphology, interpretability |

## [simple] A simple program to start with

Lemmatization changes a word to its dictionary form.

```python
dictionary = {"ran": "run", "running": "run", "better": "good", "mice": "mouse"}

for word in ["ran", "running", "better", "mice", "table"]:
    print(word, "->", dictionary.get(word, word))
```

```output
ran -> run
running -> run
better -> good
mice -> mouse
table -> table
```

**What it does:** It looks the word up, so it knows that "mice" is "mouse". Cutting off the ending could never do that. If a word is not in the dictionary, it stays the same.

## [example] Worked example

Sentence: "The children were running and saw better results."

| Token | POS | Lemma | Rule used |
|---|---|---|---|
| children | NOUN | child | exception table |
| were | AUX | be | exception table |
| running | VERB | run | -ing, undouble consonant |
| saw | VERB | see | exception table |
| better | ADJ | good | exception table |
| results | NOUN | result | -s |

Counting lemmas instead of surface forms merges "run/running/ran" into one term for analytics.

## [python_full] Full program (longer)

```python
import re
from collections import Counter

VOCAB = {"run", "study", "see", "saw", "be", "child", "mouse", "good", "well", "result", "meet", "meeting", "go",
         "make", "model", "learn", "teach", "student", "write", "happy", "box", "city", "stop", "use", "train", "data"}
EXCEPTIONS = {
    "NOUN": {"children": "child", "mice": "mouse", "people": "person", "data": "data"},
    "VERB": {"ran": "run", "saw": "see", "were": "be", "was": "be", "is": "be", "are": "be", "went": "go",
             "made": "make", "taught": "teach", "wrote": "write", "written": "write"},
    "ADJ": {"better": "good", "best": "good", "happier": "happy"},
}
RULES = {
    "NOUN": [("ies", "y"), ("xes", "x"), ("ses", "s"), ("s", "")],
    "VERB": [("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""), ("ed", "e"), ("es", ""), ("s", "")],
    "ADJ": [("ier", "y"), ("er", ""), ("est", "")],
}

def lemmatize(word, pos):
    w = word.lower()
    if w in EXCEPTIONS.get(pos, {}):
        return EXCEPTIONS[pos][w]
    for suf, rep in RULES.get(pos, []):
        if w.endswith(suf):
            cand = w[: -len(suf)] + rep
            if cand in VOCAB:
                return cand
            if len(cand) > 2 and cand[-1] == cand[-2] and cand[:-1] in VOCAB:
                return cand[:-1]   # running -> runn -> run
    return w

def simple_pos(tokens):
    """A toy POS tagger: function-word cues + suffixes (real systems use trained taggers)."""
    tags = []
    for i, t in enumerate(tokens):
        prev = tokens[i - 1] if i else ""
        if t in {"the", "a", "an", "and", "or", "to", "of", "it", "we", "she", "i"}:
            tags.append("FUNC")
        elif t in {"better", "best", "happier"} and i + 1 < len(tokens):
            tags.append("ADJ")
        elif t in {"were", "was", "is", "are", "ran", "saw", "went", "made", "taught", "wrote"} and prev not in {"the", "a"}:
            tags.append("VERB")
        elif prev in {"the", "a", "and", "better"} or t.endswith(("ren", "ice")):
            tags.append("NOUN")
        elif t.endswith(("ing", "ed")):
            tags.append("VERB")
        else:
            tags.append("NOUN")
    return tags

sentence = "the children were running and saw better results"
tokens = sentence.split()
for t, p in zip(tokens, simple_pos(tokens)):
    print(f"{t:9s} {p:5s} -> {lemmatize(t, p)}")

# POS matters: the same word, different lemmas
for word, pos in [("saw", "VERB"), ("saw", "NOUN"), ("meeting", "VERB"), ("meeting", "NOUN"), ("better", "ADJ"), ("studies", "NOUN")]:
    print(f"lemmatize({word!r}, {pos}) = {lemmatize(word, pos)!r}")

# Analytics: term counts by surface form vs by lemma
reviews = ["I ran the model and it was good", "the models were better than before", "we are running new models",
           "running the model again was the best choice", "she runs models daily"]
surface = Counter(w for r in reviews for w in r.split() if w.startswith(("run", "ran", "model")))
lemmas = Counter()
for r in reviews:
    toks = r.split()
    for t, p in zip(toks, simple_pos(toks)):
        if t.startswith(("run", "ran", "model")):
            lemmas[lemmatize(t, "VERB" if t.startswith(("run", "ran")) else "NOUN")] += 1
print("\nsurface-form counts:", dict(surface))
print("lemma counts:       ", dict(lemmas))
```

## [mistakes] Common mistakes

- **Lemmatizing without POS tags** (WordNet defaults to nouns, so verbs stay unchanged).
- **Expecting lemmatization to help transformers** — it usually removes useful information.
- **Using English resources for other languages.**
- **Ignoring domain vocabulary** (medical, legal terms missing from dictionaries).
- **Losing the original text** — keep it for display and auditing.

## [summary] Key takeaways

- Lemmatization returns dictionary forms using vocabulary, morphology and POS tags.
- It handles irregular forms that stemmers can't (ran → run, mice → mouse, better → good).
- It is slower and resource-dependent but more accurate and interpretable than stemming.
- Use it for analytics, rule-based extraction, classical models and rich-morphology search — not as transformer input.
