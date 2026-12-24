---
slug: text-preprocessing
summary: Text preprocessing turns raw, messy text into clean, consistent input for NLP models. Learn Unicode normalisation, case folding, cleaning HTML/URLs/emoji, handling numbers and negations, sentence splitting, language detection, PII masking, and — crucially — how much preprocessing classical models need versus modern transformers, with a reusable pipeline you can test.
difficulty: beginner
minutes: 35
prerequisites: [python-strings, data-cleaning]
visualizations: []
next: tokenization
tags: [text preprocessing, text cleaning, normalization, unicode, regex, lowercasing, nlp pipeline, pii]
practice:
  - q: "Should you lowercase and remove punctuation before feeding text to a BERT or GPT model?"
    solution: "Generally no. Transformer models come with their own tokenizer trained on raw text (cased models distinguish 'Apple' from 'apple', and punctuation carries meaning such as questions, negation or code). Apply only the model's tokenizer plus light cleaning (removing boilerplate/HTML, fixing encoding errors, normalising whitespace, masking PII if required). Heavy normalisation is mainly for classical bag-of-words/TF-IDF models."
  - q: "For sentiment analysis with TF-IDF, why can removing stop words hurt?"
    solution: "Standard stop-word lists include negations and intensifiers such as 'not', 'no', 'never', 'very'. Removing them turns 'not good' into 'good', flipping the sentiment. Keep negations (or create features like 'not_good' or bigrams) and validate preprocessing choices on held-out data."
  - q: "Two strings 'café' look identical but compare as unequal in Python. Why, and how do you fix it?"
    solution: "One uses a precomposed character (é, U+00E9) and the other 'e' followed by a combining accent (U+0065 U+0301). Normalise both with unicodedata.normalize('NFC', s) (or NFKC to also fold compatibility characters such as full-width letters and ligatures) before comparing, deduplicating or tokenising."
interview:
  - q: "How does text preprocessing differ for classical NLP vs transformers?"
    a: "Classical pipelines (bag-of-words, TF-IDF, Naive Bayes, linear models) benefit from normalisation that reduces vocabulary sparsity: lowercasing, removing punctuation/HTML, stemming/lemmatisation, stop-word removal, number normalisation. Transformer models use subword tokenizers trained on raw text, handle casing and morphology themselves, and rely on punctuation and function words for meaning, so preprocessing should be minimal and must match how the model was pretrained: fix encoding, strip markup/boilerplate, normalise whitespace and Unicode, deduplicate, mask PII, and truncate/chunk to the context length. In both cases, apply the identical pipeline in training and serving."
quiz:
  - kind: mcq
    prompt: "Unicode NFKC normalisation:"
    options: ["Translates text to English", "Converts equivalent character representations (e.g. full-width letters, ligatures) to a standard form", "Removes all accents", "Lowercases text"]
    answer: 1
    explanation: "Use before matching or deduplicating."
  - kind: mcq
    prompt: "For a modern transformer classifier, a reasonable preprocessing step is:"
    options: ["Stemming every word", "Removing all punctuation", "Stripping HTML boilerplate and normalising whitespace", "Removing stop words"]
    answer: 2
    explanation: "Keep text close to what the model saw in pretraining."
  - kind: mcq
    prompt: "The most important rule for preprocessing in production is:"
    options: ["Use as many steps as possible", "Apply exactly the same pipeline in training and inference", "Always lowercase", "Never use regex"]
    answer: 1
    explanation: "Training/serving skew silently hurts accuracy."
---

## [overview] What is text preprocessing?

**Text preprocessing** converts raw text into a clean, consistent form before tokenisation and modelling. Typical steps:

| Step | Example | Classical NLP | Transformers |
|---|---|---|---|
| Fix encoding / Unicode normalise (NFC/NFKC) | `ﬁ` → `fi`, mojibake `Ã©` → `é` | ✓ | ✓ |
| Strip HTML, boilerplate | `<p>Hi</p>` → `Hi` | ✓ | ✓ |
| Normalise whitespace | `"a   b\n"` → `"a b"` | ✓ | ✓ |
| Mask PII / secrets | emails, phones → `<EMAIL>` | as required | as required |
| Replace URLs, user mentions, numbers | `https://…` → `<URL>` | often | sometimes |
| Lowercase (case folding) | `Apple` → `apple` | often | no (cased models) |
| Remove punctuation | `great!!!` → `great` | sometimes | no |
| Expand contractions, handle negation | `don't` → `do not` | sometimes | no |
| Stop-word removal | drop `the`, `is` | sometimes | no |
| Stemming / lemmatisation | `running` → `run` | sometimes | no |
| Sentence splitting, language detection | | as needed | as needed |

Rule of thumb: **classical models → more normalisation; transformers → minimal cleaning that matches pretraining.**

## [why] Why this matters for AI engineers

- Real text is messy: HTML, emoji, typos, mixed languages, encoding errors, duplicated boilerplate, PII. Garbage in → garbage out.
- Preprocessing choices can **flip results** (removing "not" in sentiment) or **leak data** (PII in training sets or prompts).
- In RAG and LLM apps, cleaning and deduplicating documents improves retrieval and reduces cost.
- **Training/serving skew** — a different pipeline at inference — is a common silent failure.

## [intuition] The intuition

Before cooking you wash and trim vegetables, but you don't blend everything into the same paste — some texture is the point. Classical models need ingredients chopped uniformly (lowercase, stemmed tokens) because they only count words. Transformers are skilled chefs who prefer ingredients close to natural: they use capitalisation, punctuation and word forms as signals.

## [technical] How it works

### Unicode

- **NFC** composes characters; **NFKC** also maps compatibility forms (full-width `Ａ` → `A`, ligatures, superscripts).
- `str.casefold()` is a stronger, language-aware lowercase (German `ß` → `ss`).
- Fix mojibake (e.g. with the `ftfy` library) when text was decoded with the wrong encoding.

### Regular expressions for cleaning

URLs `https?://\S+`, emails `[\w.+-]+@[\w-]+\.[\w.]+`, mentions `@\w+`, repeated characters `(.)\1{2,}` (`soooo` → `soo`), whitespace `\s+`.

### Negation handling (classical)

Mark tokens after a negation until punctuation: `not good movie .` → `not NEG_good NEG_movie .` — or simply use bigrams.

### Pipeline design

- Make it a **function/class** with tests; version it with the model.
- Fit-free steps (regex) vs fitted steps (vocabulary) — fit on training data only.
- Log examples before/after; measure the effect of each step on validation metrics.

```pysnippet
import spacy, ftfy
nlp = spacy.load("en_core_web_sm")
text = ftfy.fix_text("The cafÃ© was great")   # -> 'The café was great'
doc = nlp(text)
sentences = [s.text for s in doc.sents]
lemmas = [t.lemma_ for t in doc if not t.is_punct]
```

## [simple] A simple program to start with

Clean the text before you use it.

```python
text = "  Hello, WORLD!  This is   GREAT.  "

text = text.lower()
for mark in ",.!":
    text = text.replace(mark, "")
words = text.split()

print(words)
```

```output
['hello', 'world', 'this', 'is', 'great']
```

**What it does:** We make all letters small, remove the punctuation and split the text into words. Now "WORLD!" and "world" count as the same word.

## [example] Worked example: one review, two pipelines

Raw: `<p>I did NOT like the café... 😡 Visit https://x.co or mail me@ex.com!!!</p>`

- Light (transformers): `I did NOT like the café... 😡 Visit <URL> or mail <EMAIL>!!!`
- Heavy (TF-IDF) with a standard stop-word list: `did like cafe visit <url> mail <email>` — "NOT" was removed as a stop word, so the review now looks positive.
- Heavy with negation marking: `did not NEG_like NEG_cafe visit <url> mail <email>` — the negation survives as features the model can use.

The code below reproduces these outputs and shows a classifier failing completely when "not" is dropped.

## [python_full] Full program (longer)

```python
import re, unicodedata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

URL, EMAIL, PHONE = re.compile(r"https?://\S+|www\.\S+"), re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), re.compile(r"\+?\d[\d\s().-]{7,}\d")
TAG, SPACE, REPEAT = re.compile(r"<[^>]+>"), re.compile(r"\s+"), re.compile(r"(.)\1{2,}")

def light_clean(text):
    """For transformer models: keep case, punctuation and emoji; remove markup, PII and noise."""
    text = unicodedata.normalize("NFKC", text)
    text = TAG.sub(" ", text)
    text = URL.sub("<URL>", text)
    text = EMAIL.sub("<EMAIL>", text)
    text = PHONE.sub("<PHONE>", text)
    return SPACE.sub(" ", text).strip()

def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")

NEGATIONS = {"not", "no", "never", "nor", "cannot"}
def heavy_clean(text, remove_stop_words=True, mark_negation=True):
    """For bag-of-words models: lowercase, strip accents/punctuation, optional negation marking."""
    text = strip_accents(light_clean(text)).casefold()
    text = text.replace("n't", " not")
    text = REPEAT.sub(r"\1\1", text)
    tokens, negate, out = re.findall(r"<\w+>|[a-z]+|[.!?]", text), False, []
    for tok in tokens:
        if tok in ".!?":
            negate = False
            continue
        if mark_negation and tok in NEGATIONS:
            negate = True
            out.append(tok)
            continue
        if remove_stop_words and tok in ENGLISH_STOP_WORDS:
            continue
        out.append("NEG_" + tok if negate else tok)
    return " ".join(out)

raw = "<p>I did NOT like the café... 😡 Visit https://x.co or mail me@ex.com!!! Soooo slow.</p>"
print("light :", light_clean(raw))
print("heavy :", heavy_clean(raw, mark_negation=False))
print("heavy + negation marking:", heavy_clean(raw))
print("'not' is in sklearn's stop-word list:", "not" in ENGLISH_STOP_WORDS)

# Unicode pitfalls
a, b = "café", "café"
print("\nlook the same, equal?", a == b, "| after NFC:", unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b))
print("NFKC folds full-width and ligatures:", unicodedata.normalize("NFKC", "Ｆｕｌｌ ﬁle"), "| casefold('Straße') =", "Straße".casefold())

# Does the stop-word choice matter? A tiny sentiment task where negation decides the label
pos = ["good", "great", "excellent", "enjoyable", "wonderful", "fun"]
nouns = ["movie", "plot", "acting", "food", "service", "book"]
train, labels = [], []
for i, adj in enumerate(pos):
    for j, noun in enumerate(nouns):
        train.append(f"the {noun} was {adj}")
        labels.append(1)
        train.append(f"the {noun} was not {adj}")
        labels.append(0)
test = ["the trip was not fun", "the music was wonderful", "honestly the show was not great", "the hotel was excellent"]
test_labels = [0, 1, 0, 1]
for name, prep in [("remove stop words (drops 'not')", lambda t: heavy_clean(t, remove_stop_words=True, mark_negation=False)),
                   ("keep negation", lambda t: heavy_clean(t, remove_stop_words=True, mark_negation=True))]:
    vec = TfidfVectorizer(token_pattern=r"\S+").fit([prep(t) for t in train])
    clf = LogisticRegression().fit(vec.transform([prep(t) for t in train]), labels)
    pred = clf.predict(vec.transform([prep(t) for t in test]))
    print(f"{name:32s}: train acc {clf.score(vec.transform([prep(t) for t in train]), labels):.2f}, test predictions {[int(p) for p in pred]} (true {test_labels})")
```

## [mistakes] Common mistakes

- **Over-cleaning for transformers** (lowercasing a cased model, removing punctuation/emoji that carry meaning).
- **Removing negations** with generic stop-word lists.
- **Different preprocessing at inference** than in training.
- **Ignoring Unicode normalisation** → duplicate tokens, failed matches.
- **Leaking PII** into training data, logs or prompts.
- **Regex that destroys valid content** (code, math, product IDs, non-English scripts).

## [summary] Key takeaways

- Preprocessing should match the model: heavy normalisation for bag-of-words, minimal cleaning for transformers.
- Always normalise Unicode, strip markup, normalise whitespace and handle PII.
- Be careful with stop words and punctuation — negations and emphasis carry meaning.
- Package the pipeline, test it, and use the same version in training and serving.
