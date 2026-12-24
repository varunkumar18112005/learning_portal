---
slug: sentiment-analysis
summary: Sentiment analysis predicts the opinion expressed in text — positive, negative, neutral, a star rating, or sentiment toward specific aspects. Learn lexicon-based scoring with negation and intensifiers, supervised models with TF-IDF and n-grams, transformer and LLM approaches, aspect-based sentiment, hard cases (sarcasm, negation, domain shift), and how to evaluate and deploy sentiment models responsibly.
difficulty: beginner
minutes: 35
prerequisites: [tf-idf, logistic-regression, text-preprocessing]
visualizations: [logistic-regression]
next: text-classification
tags: [sentiment analysis, opinion mining, lexicon, vader, aspect based sentiment, negation, text classification, nlp]
practice:
  - q: "A lexicon scores 'good' = +2. How should a rule-based system score 'not very good'?"
    solution: "Apply the intensifier then the negation: 'very' boosts 'good' (e.g. ×1.3 → +2.6), and 'not' flips and dampens it (e.g. ×−0.74 as in VADER) → about −1.9. Simply summing word scores would give +2 (or more), the wrong polarity."
  - q: "A sentiment model trained on movie reviews performs poorly on airline tweets. Why, and what can you do?"
    solution: "Domain shift: vocabulary and sentiment cues differ ('unpredictable' is positive for a plot, negative for flights), tweets are short, informal, with emoji and sarcasm. Remedies: label a sample of in-domain data and fine-tune; use a model pretrained on tweets (e.g. a Twitter RoBERTa); try zero/few-shot LLM labelling and then distil; evaluate on in-domain test data."
  - q: "Why is accuracy a poor metric for a dataset that is 85% positive reviews?"
    solution: "Predicting 'positive' always gives 85% accuracy. Use macro-F1, per-class precision/recall, a confusion matrix, and especially recall on the negative class if the goal is finding complaints."
interview:
  - q: "How would you build a sentiment system for customer support tickets?"
    a: "Clarify the use: overall polarity, urgency/anger detection, or aspect-level (billing, delivery, app). Gather and label a representative sample (with clear guidelines, measuring inter-annotator agreement). Baselines: TF-IDF + logistic regression with bigrams; then a fine-tuned transformer (e.g. RoBERTa) and an LLM zero/few-shot classifier; compare macro-F1 on a time-split test set. Handle negation, sarcasm and mixed sentiment (consider aspect-based or multi-label). Calibrate scores, set thresholds per business cost, monitor drift and fairness across languages/customer groups, and keep humans in the loop for escalations."
quiz:
  - kind: mcq
    prompt: "Aspect-based sentiment analysis outputs:"
    options: ["One label per document", "Sentiment toward specific aspects, e.g. food: positive, service: negative", "The topic of the text", "Named entities only"]
    answer: 1
    explanation: "Fine-grained opinions."
  - kind: mcq
    prompt: "Which is hardest for bag-of-words sentiment models?"
    options: ["'great movie'", "'terrible service'", "'Oh great, another delay. Just what I needed.'", "'I loved it'"]
    answer: 2
    explanation: "Sarcasm — positive words, negative meaning."
  - kind: mcq
    prompt: "Adding bigrams to a TF-IDF sentiment model mainly helps with:"
    options: ["Spelling", "Negations and short phrases like 'not good'", "Document length", "Emoji"]
    answer: 1
    explanation: "Local word order."
---

## [overview] What is sentiment analysis?

**Sentiment analysis** (opinion mining) predicts the attitude expressed in text.

| Task | Output |
|---|---|
| Polarity | positive / negative (/ neutral) |
| Fine-grained | 1–5 stars, regression score |
| Aspect-based (ABSA) | (aspect, sentiment): battery → negative, screen → positive |
| Emotion | joy, anger, fear, sadness… |
| Stance / intent | for/against, churn risk, urgency |

Approaches:

| Approach | Pros | Cons |
|---|---|---|
| **Lexicon/rules** (VADER, TextBlob) | no training data, explainable | brittle, domain-blind |
| **TF-IDF + linear model** | fast, strong baseline | weak on negation scope, sarcasm |
| **Fine-tuned transformer** (RoBERTa, DeBERTa) | best accuracy with labels | compute, labelled data |
| **LLM zero/few-shot** | no training, handles nuance, aspects | cost, latency, consistency |

## [why] Why this matters for AI engineers

- Used everywhere: **product reviews, support tickets, social listening, NPS comments, financial news, employee feedback**.
- A common first NLP project and interview topic — illustrating preprocessing pitfalls, class imbalance, domain shift and evaluation.
- Decisions built on sentiment (escalations, brand dashboards) require **calibrated, monitored** models.

## [intuition] The intuition

A simple approach counts happy and unhappy words. But language is compositional: "not bad" is mildly positive, "not good" is negative, "very good" is stronger than "good", and "the plot was good but the acting was awful" is mixed. Better models learn these patterns from labelled examples; transformers read the whole sentence in context.

## [technical] How it works

### Lexicon-based scoring (VADER-style)

Sum word valences with rules: intensifiers (very ×1.3), negation within a window flips and dampens (×−0.74), "but" shifts weight to the second clause, exclamation marks and ALL CAPS amplify; normalise to [−1, 1].

### Supervised classical

TF-IDF with **word 1–2-grams** (and char n-grams for typos) → logistic regression/linear SVM; tune C; handle imbalance with class weights; inspect top-weighted n-grams.

### Transformers and LLMs

Fine-tune a pretrained encoder with a classification head (2–4 epochs, LR ~2e-5); or prompt an LLM with label definitions and examples, requesting JSON output; distil LLM labels into a small model for scale.

### Evaluation

Macro-F1, per-class recall, confusion matrix; time-based and cross-domain test sets; check calibration; error analysis on negation, sarcasm, mixed and neutral cases.

```pysnippet
from transformers import pipeline
clf = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
clf(["The battery life is amazing", "Oh great, another delay."])

from nltk.sentiment import SentimentIntensityAnalyzer   # VADER
SentimentIntensityAnalyzer().polarity_scores("The food was not very good!!!")
```

## [simple] A simple program to start with

Sentiment analysis decides if a text is happy or unhappy.

```python
good = {"great", "love", "nice"}
bad = {"bad", "slow", "broken"}

def feeling(text):
    score = 0
    for word in text.lower().split():
        if word in good:
            score = score + 1
        if word in bad:
            score = score - 1
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"

print(feeling("I love this great phone"))
print(feeling("The app is slow and broken"))
print(feeling("The box is blue"))
```

```output
positive
negative
neutral
```

**What it does:** Good words add 1 and bad words take away 1. The final score decides the feeling.

## [example] Worked example: lexicon scoring with rules

Lexicon: good +2, great +3, bad −2, slow −1.5. Sentence: "The app is not very good but support was great."

- Clause 1: "very good" = 2 × 1.3 = 2.6; negated by "not" → 2.6 × −0.74 = −1.92.
- Clause 2: "great" = +3.
- "but" rule: weight clause 1 × 0.5, clause 2 × 1.5 → −0.96 + 4.5 = 3.54.
- Normalised: $3.54 / \sqrt{3.54^2 + 15} = 0.67$ → positive overall (mixed review, the second clause dominates).

## [python_full] Full program (longer)

```python
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, classification_report

LEXICON = {"good": 2, "great": 3, "excellent": 3, "love": 3, "amazing": 3, "fast": 1.5, "helpful": 2, "fine": 1,
           "bad": -2, "terrible": -3, "awful": -3, "slow": -1.5, "broken": -2.5, "hate": -3, "rude": -2.5, "late": -1.5}
INTENSIFIERS = {"very": 1.3, "really": 1.3, "extremely": 1.5, "slightly": 0.6}
NEGATIONS = {"not", "never", "no", "isn't", "wasn't", "don't", "didn't"}

def lexicon_score(text):
    clauses = re.split(r"\bbut\b", text.lower())
    total = 0.0
    for ci, clause in enumerate(clauses):
        toks = re.findall(r"[a-z']+", clause)
        s = 0.0
        for i, t in enumerate(toks):
            if t not in LEXICON:
                continue
            v = LEXICON[t]
            if i > 0 and toks[i - 1] in INTENSIFIERS:
                v *= INTENSIFIERS[toks[i - 1]]
            if any(w in NEGATIONS for w in toks[max(0, i - 3):i]):
                v *= -0.74
            s += v
        if len(clauses) > 1:
            s *= 0.5 if ci < len(clauses) - 1 else 1.5      # 'but' shifts emphasis
        total += s
    return total / np.sqrt(total ** 2 + 15)

for t in ["The app is not very good but support was great.", "not bad at all", "really terrible and slow", "Oh great, another delay."]:
    print(f"{lexicon_score(t):+.2f}  {t}")

# Synthetic review dataset with negation, intensifiers and mixed sentiment
rng = np.random.default_rng(0)
aspects = ["battery", "screen", "delivery", "support", "price", "camera"]
pos_w, neg_w = ["good", "great", "excellent", "amazing", "fast", "helpful"], ["bad", "terrible", "awful", "slow", "broken", "rude"]
# domain phrases the generic lexicon doesn't know (note 'drains fast': 'fast' is negative here)
pos_phrases, neg_phrases = ["lasts all day", "is crisp", "arrived early", "is worth it"], ["drains fast", "overheats", "arrived damaged", "keeps freezing"]
def review():
    parts, label_score = [], 0
    for _ in range(rng.integers(1, 3)):
        positive = rng.random() < 0.5
        if rng.random() < 0.4:                                      # domain phrase, no negation
            negated = False
            parts.append(f"the {rng.choice(aspects)} {rng.choice(pos_phrases if positive else neg_phrases)}")
        else:
            negated = rng.random() < 0.3
            word = str(rng.choice(pos_w if positive else neg_w))
            inten = "very " if rng.random() < 0.3 else ""
            parts.append(f"the {rng.choice(aspects)} was {'not ' if negated else ''}{inten}{word}")
        label_score += (1 if positive != negated else -1) * (2 if len(parts) == 2 else 1)   # later clause counts more
    return " but ".join(parts), int(label_score > 0)
data = [review() for _ in range(3000)]
texts, y = [t for t, _ in data], np.array([l for _, l in data])
tr, te = slice(0, 2000), slice(2000, None)

lex_pred = np.array([lexicon_score(t) > 0 for t in texts[te]]).astype(int)
print(f"\nlexicon rules:                   macro-F1 {f1_score(y[te], lex_pred, average='macro'):.3f}")
print("  (the lexicon can't score unknown domain phrases and reads 'drains fast' as positive)")
for ngram in [(1, 1), (1, 2), (1, 3)]:
    vec = TfidfVectorizer(ngram_range=ngram)
    clf = LogisticRegression(C=10, max_iter=3000).fit(vec.fit_transform(texts[tr]), y[tr])
    pred = clf.predict(vec.transform(texts[te]))
    print(f"TF-IDF {str(ngram):7s} + logistic reg.: macro-F1 {f1_score(y[te], pred, average='macro'):.3f}")
print("\n" + classification_report(y[te], pred, target_names=["negative", "positive"], digits=3))

hard = ["the battery was not bad", "the screen was not very good but the price was great", "Oh great, the delivery was late again"]
print("TF-IDF (1,3) model on hard cases:", dict(zip(hard, clf.predict(vec.transform(hard)).tolist())))
print("sarcasm ('Oh great ...') still fools word-based models - it needs context, LLMs or labelled sarcastic data")
```

## [mistakes] Common mistakes

- **Removing negations** as stop words.
- **Using accuracy on imbalanced data.**
- **Applying a model across domains** without in-domain evaluation.
- **Forcing mixed or neutral text into binary labels.**
- **Ignoring annotation agreement** — sentiment is subjective; noisy labels cap accuracy.
- **Reporting sentiment dashboards without confidence/uncertainty** or drift monitoring.

## [summary] Key takeaways

- Sentiment analysis predicts polarity, ratings, emotions or aspect-level opinions.
- Lexicon rules need negation/intensifier handling; supervised TF-IDF with bigrams is a strong baseline.
- Fine-tuned transformers and LLMs handle context, aspects and some sarcasm best.
- Evaluate with macro-F1 on in-domain, time-split data and watch for domain shift.
