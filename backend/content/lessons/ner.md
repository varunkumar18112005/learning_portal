---
slug: ner
summary: Named Entity Recognition finds and labels spans of text such as people, organisations, locations, dates and product codes. Learn BIO/BILOU tagging, token classification with features, CRFs and Viterbi decoding, transformer token classification with subword alignment, entity-level evaluation, and practical extraction with spaCy, LLMs and rules — with a feature-based tagger and Viterbi decoder built from scratch.
difficulty: intermediate
minutes: 45
prerequisites: [tokenization, logistic-regression, classification-metrics]
visualizations: []
next: sentiment-analysis
tags: [ner, named entity recognition, bio tagging, sequence labeling, crf, viterbi, token classification, information extraction, spacy]
practice:
  - q: "Tag 'Ada Lovelace joined Acme Corp in London' with BIO labels for PER, ORG, LOC."
    solution: "Ada/B-PER Lovelace/I-PER joined/O Acme/B-ORG Corp/I-ORG in/O London/B-LOC. B marks the first token of an entity, I continues it, O is outside any entity."
  - q: "Gold: [Acme Corp]ORG. Predicted: [Acme]ORG. Is this a true positive under entity-level (exact match) evaluation?"
    solution: "No. Entity-level evaluation (CoNLL/seqeval) requires the exact span and type to match, so this counts as one false positive (predicted 'Acme') and one false negative (missed 'Acme Corp'). Token-level accuracy would look deceptively good; partial-match metrics exist for some applications."
  - q: "When fine-tuning BERT for NER, a word is split into 'Love', '##lace'. How do you assign labels?"
    solution: "Common approach: give the first subword the word's label (B-PER/I-PER) and mark the remaining subwords with -100 so they're ignored in the loss (or label them I-PER). At inference, take each word's first-subword prediction. Use the tokenizer's word_ids() to align."
interview:
  - q: "How would you build an NER system for a new domain (e.g. extracting drug names and dosages from clinical notes)?"
    a: "Define the entity schema and annotation guidelines with domain experts; gather representative text and annotate a few hundred to thousands of sentences (use active learning and LLM pre-annotation to speed up). Start with baselines: dictionaries/regex for structured entities (dosages, codes), a pretrained domain transformer (e.g. BioClinicalBERT) fine-tuned for token classification, and possibly an LLM with few-shot prompting and structured output. Evaluate with entity-level precision/recall/F1 per type on held-out notes from different sources/time periods. Post-process (normalise to a vocabulary like RxNorm, validate units), handle PHI privacy, and monitor drift."
quiz:
  - kind: mcq
    prompt: "In BIO tagging, 'I-ORG' after 'O' is:"
    options: ["Valid", "An invalid transition (an entity must start with B)", "The start of a person", "Ignored"]
    answer: 1
    explanation: "Constrained decoding (CRF/Viterbi) prevents it."
  - kind: mcq
    prompt: "NER is usually evaluated with:"
    options: ["Token accuracy", "Entity-level precision, recall and F1", "BLEU", "Perplexity"]
    answer: 1
    explanation: "Exact span + type match."
  - kind: mcq
    prompt: "A CRF improves over independent per-token classifiers by:"
    options: ["Using bigger embeddings", "Modelling dependencies between neighbouring labels", "Removing stop words", "Ignoring context"]
    answer: 1
    explanation: "Transition scores + Viterbi decoding."
---

## [overview] What is Named Entity Recognition?

**NER** locates **spans** of text and assigns them **types**:

> [Ada Lovelace]<sub>PER</sub> joined [Acme Corp]<sub>ORG</sub> in [London]<sub>LOC</sub> on [3 May 2024]<sub>DATE</sub>.

It's a **sequence labelling** task — each token gets a tag:

| Scheme | Tags | Example "Acme Corp" |
|---|---|---|
| **BIO / IOB2** | B-X, I-X, O | B-ORG I-ORG |
| BILOU / BIOES | Begin, Inside, Last, Outside, Unit | B-ORG L-ORG |

Approaches over time:

| Approach | Notes |
|---|---|
| Rules, gazetteers, regex | precise for codes, emails, dates |
| Feature-based classifiers, HMM, **CRF** | word shape, prefixes, context features |
| BiLSTM-CRF | neural features + label transitions |
| **Transformer token classification** | BERT/RoBERTa fine-tuned; state of the art |
| LLM extraction | prompting with JSON schemas, zero/few-shot |

## [why] Why this matters for AI engineers

- NER powers **information extraction**: contracts, invoices, resumes, clinical notes, support tickets, news monitoring, KYC.
- It's a key step for **PII detection and redaction**, **knowledge graphs**, **search facets** and **entity linking**.
- In RAG systems, extracted entities improve filtering, metadata and hybrid search.

## [intuition] The intuition

Reading a sentence with a highlighter: you mark "Ada Lovelace" as a person because it's capitalised, looks like a first-and-last name, and comes before "joined". You also know a highlighted span must start somewhere — you can't continue a highlight that was never started. Feature-based models capture the first kind of clue; CRFs capture the second (label transitions).

## [technical] How it works

### Features (classical)

Word identity, lowercase form, prefix/suffix, **word shape** (`Xxxx`, `dd/dd`), capitalisation, is-title, digits, gazetteer membership, and the same for neighbouring words.

### CRF and Viterbi

Score of a tag sequence $y$ for sentence $x$:

$$s(x, y) = \sum_t \left[ \text{emission}(y_t \mid x, t) + \text{transition}(y_{t-1}, y_t) \right]$$

Viterbi dynamic programming finds the best sequence in $O(T \cdot K^2)$; invalid transitions (O → I-X) get $-\infty$.

### Transformers

Tokenize into subwords, run the encoder, a linear layer predicts a tag per subword; align labels to the first subword of each word (others masked with −100). Optionally add a CRF layer.

### Evaluation

Entity-level **precision, recall, F1** per type (exact span match, `seqeval`), micro and macro averages; error analysis by boundary errors vs type errors.

```pysnippet
import spacy
nlp = spacy.load("en_core_web_sm")
doc = nlp("Ada Lovelace joined Acme Corp in London on 3 May 2024.")
print([(ent.text, ent.label_) for ent in doc.ents])

from transformers import pipeline
ner = pipeline("token-classification", model="dslim/bert-base-NER", aggregation_strategy="simple")
ner("Ada Lovelace joined Acme Corp in London")
```

## [simple] A simple program to start with

Named entity recognition finds names of people, places and companies in a text.

```python
people = {"Asha", "Ben"}
places = {"Chennai", "Paris"}

sentence = "Asha met Ben in Paris"

for word in sentence.split():
    if word in people:
        print(word, "-> person")
    elif word in places:
        print(word, "-> place")
```

```output
Asha -> person
Ben -> person
Paris -> place
```

**What it does:** This program uses lists of names. A real model learns from examples and also uses the words around a name, so it can find names that are not in any list.

## [example] Worked example: entity-level scoring

Gold entities: [Ada Lovelace]PER, [Acme Corp]ORG, [London]LOC. Predicted: [Ada Lovelace]PER, [Acme]ORG, [London]LOC, [May]PER.

- True positives: Ada Lovelace, London → 2.
- False positives: Acme (wrong boundary), May (spurious) → 2. False negatives: Acme Corp → 1.
- Precision = 2/4 = 0.50, recall = 2/3 = 0.67, F1 = 0.571.

Token accuracy might be 90%+ on the same output — that's why entity-level metrics are used.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
# Separate entity lists and templates for training and testing, so the test measures generalisation
NAMES = {"train": (["Ada", "Alan", "Grace", "Linus", "Marie", "Tim"], ["Lovelace", "Turing", "Hopper", "Torvalds", "Curie", "Johnson"]),
         "test": (["Katherine", "Edsger", "Barbara", "Dennis"], ["Dijkstra", "Liskov", "Ritchie", "Hamilton"])}
ORGS = {"train": [["Acme", "Corp"], ["Globex"], ["Initech", "Labs"], ["Umbrella", "Group"]],
        "test": [["Hooli"], ["Stark", "Industries"], ["Wayne", "Enterprises"], ["Cyberdyne", "Systems"]]}
LOCS = {"train": [["London"], ["Paris"], ["New", "York"], ["Berlin"]], "test": [["Tokyo"], ["San", "Francisco"], ["Lagos"], ["Mumbai"]]}
TEMPLATES = {"train": [["{PER}", "joined", "{ORG}", "in", "{LOC}", "."], ["{PER}", "visited", "{LOC}", "last", "week", "."],
                       ["{ORG}", "hired", "{PER}", "."], ["The", "office", "of", "{ORG}", "is", "in", "{LOC}", "."],
                       ["Yesterday", "{PER}", "met", "{PER}", "at", "{ORG}", "."], ["{PER}", "moved", "from", "{LOC}", "to", "{LOC}", "."]],
             "test": [["Reports", "say", "{PER}", "left", "{ORG}", "."], ["{ORG}", "opened", "a", "lab", "in", "{LOC}", "."],
                      ["On", "Monday", "{PER}", "flew", "to", "{LOC}", "."], ["{PER}", "and", "{PER}", "founded", "{ORG}", "in", "{LOC}", "."]]}
def sample(type_, split):
    if type_ == "PER":
        fn, ln = NAMES[split]
        return [str(rng.choice(fn)), str(rng.choice(ln))] if rng.random() < 0.7 else [str(rng.choice(ln))]
    pool = ORGS[split] if type_ == "ORG" else LOCS[split]
    return list(pool[rng.integers(len(pool))])
def make_sentence(split):
    toks, tags = [], []
    for slot in TEMPLATES[split][rng.integers(len(TEMPLATES[split]))]:
        if slot.startswith("{"):
            t = slot[1:-1]
            span = sample(t, split)
            toks += span
            tags += [f"B-{t}"] + [f"I-{t}"] * (len(span) - 1)
        else:
            toks.append(slot)
            tags.append("O")
    return toks, tags
train = [make_sentence("train") for _ in range(400)]
test = [make_sentence("test") for _ in range(200)]
print("test sentence example:", " ".join(test[0][0]))

def shape(w):
    return "".join("X" if c.isupper() else "x" if c.islower() else "d" if c.isdigit() else c for c in w)
def token_features(toks, i):
    w = toks[i]
    f = {"lower": w.lower(), "shape": shape(w), "suffix3": w[-3:].lower(), "is_title": w.istitle(), "first": i == 0}
    for off in (-1, 1):
        j = i + off
        f[f"{off}:lower"] = toks[j].lower() if 0 <= j < len(toks) else "<pad>"
        f[f"{off}:is_title"] = toks[j].istitle() if 0 <= j < len(toks) else False
    return f
vec = DictVectorizer()
X_tr = vec.fit_transform([token_features(t, i) for t, _ in train for i in range(len(t))])
y_tr = [tag for _, tags in train for tag in tags]
clf = LogisticRegression(max_iter=2000, C=5).fit(X_tr, y_tr)
labels = [str(c) for c in clf.classes_]

def viterbi(log_probs, labels):
    """Best tag sequence under BIO constraints: I-X must follow B-X or I-X."""
    allowed = lambda prev, cur: not cur.startswith("I-") or (prev is not None and prev[2:] == cur[2:] and prev != "O")
    T, K = log_probs.shape
    score = np.full((T, K), -np.inf)
    back = np.zeros((T, K), int)
    for k, lab in enumerate(labels):
        if allowed(None, lab):
            score[0, k] = log_probs[0, k]
    for t in range(1, T):
        for k, lab in enumerate(labels):
            cands = [score[t - 1, j] if allowed(labels[j], lab) else -np.inf for j in range(K)]
            back[t, k] = int(np.argmax(cands))
            score[t, k] = max(cands) + log_probs[t, k]
    path = [int(np.argmax(score[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(back[t, path[-1]])
    return [labels[k] for k in path[::-1]]

def spans(tags):
    out, start = set(), None
    for i, tag in enumerate(tags + ["O"]):
        if start is not None and not tag.startswith("I-"):
            out.add((start, i, tags[start][2:]))
            start = None
        if tag.startswith("B-") or (tag.startswith("I-") and start is None):
            start = i   # lenient start for invalid I-
    return out
def entity_prf(gold_seqs, pred_seqs):
    tp = fp = fn = 0
    for g, p in zip(gold_seqs, pred_seqs):
        G, P = spans(g), spans(p)
        tp += len(G & P)
        fp += len(P - G)
        fn += len(G - P)
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)

gold = [tags for _, tags in test]
greedy, constrained = [], []
for toks, _ in test:
    lp = clf.predict_log_proba(vec.transform([token_features(toks, i) for i in range(len(toks))]))
    greedy.append([labels[k] for k in lp.argmax(1)])
    constrained.append(viterbi(lp, labels))
tok_acc = np.mean([p == g for gs, ps in zip(gold, greedy) for g, p in zip(gs, ps)])
print(f"token accuracy (greedy): {tok_acc:.3f}")
for name, preds in [("greedy", greedy), ("Viterbi (BIO constraints)", constrained)]:
    p, r, f = entity_prf(gold, preds)
    print(f"{name:26s} entity P={p:.3f} R={r:.3f} F1={f:.3f}")
print("new names, places and sentence patterns make this much harder than the training data: capitalised")
print("sentence starters ('Reports', 'On') look like names. Viterbi removes invalid tag sequences and helps;")
print("pretrained transformers, which know far more words and contexts, close most of this gap in practice")

# Unseen names: the model generalises from shape and context, not memorised words
toks = "Yesterday Zork Quibble met Ada Lovelace at Hooli Systems .".split()
lp = clf.predict_log_proba(vec.transform([token_features(toks, i) for i in range(len(toks))]))
print("\n" + " ".join(f"{t}/{tag}" for t, tag in zip(toks, viterbi(lp, labels))))
print("'Hooli Systems' is tagged as a person: with no ORG cue like 'Corp' or 'joined', the model guesses from shape")

# Worked example scoring
g = [("Ada Lovelace", "PER"), ("Acme Corp", "ORG"), ("London", "LOC")]
pr = [("Ada Lovelace", "PER"), ("Acme", "ORG"), ("London", "LOC"), ("May", "PER")]
tp = len(set(g) & set(pr))
P, R = tp / len(pr), tp / len(g)
print(f"worked example: precision {P:.2f}, recall {R:.2f}, F1 {2 * P * R / (P + R):.3f}")
```

## [mistakes] Common mistakes

- **Reporting token accuracy** instead of entity-level F1 (O tags dominate).
- **Misaligned subword labels** when fine-tuning transformers.
- **Inconsistent annotation guidelines** (is "Dr." part of the name? nested entities?).
- **Training and testing on the same templates/sources** — measure on new documents.
- **Ignoring normalisation/linking** — "IBM", "I.B.M." and "International Business Machines" should map to one entity.
- **Over-trusting LLM extraction** without validation (hallucinated spans).

## [summary] Key takeaways

- NER labels spans with entity types, usually via BIO tags per token.
- Feature-based classifiers and CRFs use word shape and context; Viterbi enforces valid tag transitions.
- Transformers fine-tuned for token classification are the standard; LLMs offer zero/few-shot extraction.
- Evaluate with entity-level precision, recall and F1; plan annotation guidelines and normalisation.
