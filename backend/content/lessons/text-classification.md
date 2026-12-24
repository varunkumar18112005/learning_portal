---
slug: text-classification
summary: Text classification assigns documents to categories — topics, intents, spam, priority, or several labels at once. Learn the end-to-end workflow, from label design and data splits to TF-IDF baselines with Naive Bayes, logistic regression and linear SVMs, then embeddings, fine-tuned transformers and LLM zero-shot classification. It also covers multi-label setups, class imbalance, thresholds, error analysis and deployment.
difficulty: intermediate
minutes: 45
prerequisites: [tf-idf, naive-bayes, logistic-regression, classification-metrics]
visualizations: [logistic-regression]
next: seq2seq
tags: [text classification, intent detection, spam detection, multi-label, tf-idf, linear svm, naive bayes, zero-shot, fine-tuning, class imbalance]
practice:
  - q: "What's the difference between multi-class and multi-label classification, and how do the output layers differ?"
    solution: "Multi-class: exactly one label per document (softmax over classes, argmax). Multi-label: any subset of labels (e.g. a ticket about both 'billing' and 'login'); use independent sigmoid outputs (one binary classifier per label, binary cross-entropy) with a threshold per label, evaluated with micro/macro F1 or Hamming loss."
  - q: "You have 20 intent classes, 50 labelled examples each, and need a model this week. What do you try first?"
    solution: "A TF-IDF (word + char n-grams) + logistic regression/linear SVM baseline with cross-validation (minutes). Then sentence embeddings (e.g. a small SBERT/E5 model) + logistic regression — strong in few-shot settings. Compare with an LLM zero/few-shot prompt with label descriptions. Fine-tune a small transformer (or SetFit) if more accuracy is needed. Pick by macro-F1, latency and cost, and analyse confusions between similar intents."
  - q: "A rare class (2% of tickets: 'legal threat') has 30% recall. List three remedies."
    solution: "Use class weights or resampling; lower the decision threshold for that class (optimising for recall at acceptable precision); collect more examples (active learning, keyword search for candidates); add features/rules for strong cues; use a model with better representations (embeddings/transformers); evaluate with per-class recall and PR curves rather than accuracy."
interview:
  - q: "Walk through building a production text classifier."
    a: "Define labels with clear guidelines and an 'other' class; collect representative data and label it (measure inter-annotator agreement). Split by time or source to avoid leakage (deduplicate near-duplicates). Build baselines: TF-IDF + linear model, then embeddings + linear model, then a fine-tuned transformer or LLM classifier. Evaluate macro-F1, per-class precision/recall, confusion matrix, and calibration; tune thresholds to business costs. Do error analysis to refine labels and data. Deploy with the same preprocessing, log predictions and confidences, route low-confidence cases to humans, monitor drift and label distribution, and retrain on corrected labels."
quiz:
  - kind: mcq
    prompt: "For multi-label text classification, the output layer typically uses:"
    options: ["Softmax over all labels", "Independent sigmoids per label", "A single linear output", "k-means"]
    answer: 1
    explanation: "Labels aren't mutually exclusive."
  - kind: mcq
    prompt: "A strong, fast baseline for text classification is:"
    options: ["A 70B LLM fine-tune", "TF-IDF + logistic regression or linear SVM", "k-NN on raw characters", "A GAN"]
    answer: 1
    explanation: "Always start here."
  - kind: mcq
    prompt: "Zero-shot classification with an LLM requires:"
    options: ["Thousands of labelled examples", "Label names/descriptions in the prompt and no training", "A custom tokenizer", "Image data"]
    answer: 1
    explanation: "Few-shot adds examples."
  - kind: mcq
    prompt: "Near-duplicate tickets split across train and test cause:"
    options: ["Underestimated performance", "Overestimated performance (leakage)", "No effect", "Class imbalance"]
    answer: 1
    explanation: "Deduplicate or group-split."
---

## [overview] What is text classification?

**Text classification** maps a text to one or more labels.

| Setting | Example | Output |
|---|---|---|
| Binary | spam vs ham | sigmoid |
| Multi-class | ticket → billing / technical / account | softmax |
| Multi-label | article → {politics, economy} | sigmoid per label |
| Hierarchical | product → electronics > phones > cases | tree of classifiers |

Model ladder (try in order, stop when good enough):

1. **TF-IDF + Naive Bayes / logistic regression / linear SVM** — seconds to train, interpretable.
2. **Sentence embeddings + linear model** — great with few labels.
3. **Fine-tuned transformer** (DistilBERT, RoBERTa, DeBERTa) — best with hundreds+ labels per class.
4. **LLM zero/few-shot** (structured output) — no training data, flexible labels; distil into a small model for scale.

## [why] Why this matters for AI engineers

- It's the **most common NLP task in industry**: routing tickets, detecting intents in chatbots, moderation, spam/phishing, document triage, compliance, tagging.
- LLM applications use classifiers everywhere: **routing queries, guardrails, intent detection, evaluating outputs**.
- It's the clearest place to practise the full ML workflow on text: labels, leakage, imbalance, thresholds, monitoring.

## [intuition] The intuition

A mailroom clerk sorts letters by scanning for telltale words ("invoice", "refund" → billing; "error", "crash" → technical). A linear model over word features does exactly this, learning a weight for each word per class. Transformers read like a careful employee who understands phrasing ("I can't get in" = login problem, even without the word "login").

## [technical] How it works

### Classical pipeline

`TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True)` + char n-grams for typos → `LogisticRegression` / `LinearSVC` / `ComplementNB`. Tune `C` with cross-validation. Linear SVMs and LR are very strong on sparse text features.

### Imbalance and thresholds

`class_weight="balanced"`, resampling, per-class thresholds chosen on validation PR curves; evaluate with macro-F1 and per-class recall.

### Multi-label

One-vs-rest binary classifiers (or a transformer with sigmoid outputs and BCE loss); tune thresholds per label; metrics: micro/macro F1, subset accuracy, Hamming loss.

### Transformers

Fine-tune `AutoModelForSequenceClassification` (LR 2e-5, 2–4 epochs, max length 128–512); for long documents, chunk and aggregate. **SetFit** fine-tunes sentence embeddings contrastively with few examples.

### LLM classification

Prompt with label definitions + examples; request JSON with a `label` field restricted to an enum; set temperature 0; evaluate like any classifier; consider cost and latency.

```pysnippet
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=3)
args = TrainingArguments("out", learning_rate=2e-5, num_train_epochs=3, per_device_train_batch_size=16, eval_strategy="epoch")
Trainer(model=model, args=args, train_dataset=train_ds.map(lambda b: tok(b["text"], truncation=True), batched=True),
        eval_dataset=val_ds.map(lambda b: tok(b["text"], truncation=True), batched=True)).train()
```

## [simple] A simple program to start with

Text classification puts each text into a group.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

texts = ["the team won the match", "a great goal", "new phone released", "fast computer chip"]
topics = ["sport", "sport", "tech", "tech"]

counter = CountVectorizer()
model = MultinomialNB().fit(counter.fit_transform(texts), topics)

for new in ["the match had one goal", "a new computer"]:
    print(new, "->", model.predict(counter.transform([new]))[0])
```

```output
the match had one goal -> sport
a new computer -> tech
```

**What it does:** We count the words in each text and learn which words belong to which topic. Then the model can choose a topic for new texts.

## [example] Worked example: choosing a threshold for a rare class

Validation results for "legal threat" (2% of tickets) at different thresholds:

| Threshold | Precision | Recall | Flagged per 10k tickets |
|---|---|---|---|
| 0.5 | 0.90 | 0.30 | 67 |
| 0.3 | 0.75 | 0.60 | 160 |
| 0.1 | 0.40 | 0.85 | 425 |

If missing a legal threat costs far more than a human review, 0.1–0.3 is better than the default 0.5, as long as the team can review 160–425 tickets per 10k.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import make_pipeline, make_union
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

rng = np.random.default_rng(0)
vocab = {"billing": ["refund", "charged", "invoice", "payment", "card", "price", "subscription", "bill"],
         "technical": ["crash", "error", "bug", "freezes", "slow", "loading", "update", "broken"],
         "account": ["login", "password", "email", "username", "locked", "verify", "profile", "2fa"],
         "legal": ["lawyer", "lawsuit", "sue", "court", "legal", "gdpr", "complaint", "attorney"]}
filler = ["i", "my", "the", "please", "help", "app", "today", "again", "can", "you", "not", "still", "why", "is", "it"]
shared = {"billing": ["account", "charge"], "technical": ["app", "access"], "account": ["access", "account"], "legal": ["charge", "complaint"]}
def ticket(labels):
    words = [str(rng.choice(vocab[lab])) for lab in labels]                          # one clear cue per label
    words += [str(rng.choice(shared[lab])) for lab in labels]                        # an ambiguous cue shared across labels
    words += [str(w) for w in rng.choice(filler, 5)]
    if rng.random() < 0.3:                                                           # a misleading cue from another class
        words.append(str(rng.choice(vocab[str(rng.choice(list(vocab)))])))
    if rng.random() < 0.4:                                                           # a typo in the clear cue
        words[0] = words[0][:-2] + "x"
    rng.shuffle(words)
    return " ".join(words)
classes, probs = list(vocab), [0.45, 0.35, 0.18, 0.02]                              # 'legal' is rare
y = rng.choice(classes, 4000, p=probs)
texts = [ticket([lab]) for lab in y]
X_tr, X_te, y_tr, y_te = train_test_split(texts, y, test_size=0.3, random_state=0, stratify=y)

models = {
    "ComplementNB (words)": make_pipeline(TfidfVectorizer(), ComplementNB()),
    "LogReg (words)": make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=5, max_iter=2000)),
    "LinearSVC (words+chars)": make_pipeline(make_union(TfidfVectorizer(), TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))), LinearSVC(C=0.5)),
    "LinearSVC balanced": make_pipeline(make_union(TfidfVectorizer(), TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))), LinearSVC(C=0.5, class_weight="balanced")),
}
print(f"{'model':26s} {'CV macro-F1':>11s} {'test macro-F1':>13s} {'legal recall':>12s}")
for name, model in models.items():
    cv = cross_val_score(model, X_tr, y_tr, cv=3, scoring="f1_macro").mean()
    pred = model.fit(X_tr, y_tr).predict(X_te)
    print(f"{name:26s} {cv:11.3f} {f1_score(y_te, pred, average='macro'):13.3f} {recall_score(y_te, pred, labels=['legal'], average='macro'):12.3f}")
print("character n-grams recover typo'd cues ('lawyx' still shares 'law'); class balancing lifts the rare 'legal' class")
print("\n" + classification_report(y_te, pred, digits=3))

# Interpretability: top features per class from the logistic-regression pipeline
lr = models["LogReg (words)"]
vec, clf = lr.named_steps["tfidfvectorizer"], lr.named_steps["logisticregression"]
names = vec.get_feature_names_out()
for k, c in enumerate(clf.classes_):
    print(f"{c:9s}: {', '.join(names[np.argsort(clf.coef_[k])[-5:][::-1]])}")

# Multi-label: tickets about two topics at once
ml_labels = [list(rng.choice(classes[:3], rng.integers(1, 3), replace=False)) for _ in range(3000)]
ml_texts = [ticket(l) for l in ml_labels]
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(ml_labels)
tr_t, te_t, tr_Y, te_Y = train_test_split(ml_texts, Y, test_size=0.3, random_state=0)
ml_vec = TfidfVectorizer(ngram_range=(1, 2)).fit(tr_t)
ovr = OneVsRestClassifier(LogisticRegression(C=5, max_iter=2000)).fit(ml_vec.transform(tr_t), tr_Y)
P = ovr.predict_proba(ml_vec.transform(te_t))
for th in [0.3, 0.5, 0.7]:
    pred = (P >= th).astype(int)
    print(f"multi-label threshold {th}: micro-F1 {f1_score(te_Y, pred, average='micro'):.3f}, exact-set accuracy {np.mean((pred == te_Y).all(1)):.3f}")
example = "my card was charged twice and now the app freezes on login"
print("labels for:", example, "->", [str(mlb.classes_[i]) for i in np.where(ovr.predict_proba(ml_vec.transform([example]))[0] >= 0.5)[0]])
```

## [mistakes] Common mistakes

- **Skipping the linear baseline** and jumping to large models.
- **Leakage from near-duplicates** or templated texts across splits; random splits when data drifts over time.
- **Accuracy on imbalanced classes**; ignoring per-class recall.
- **Softmax for multi-label problems**, or one global threshold for all labels.
- **Ambiguous label definitions** — models can't beat inconsistent annotators.
- **No "other/unknown" handling** for out-of-scope inputs in intent systems.

## [summary] Key takeaways

- Text classification covers binary, multi-class, multi-label and hierarchical labelling.
- Start with TF-IDF + linear models; move to embeddings, fine-tuned transformers or LLMs as needed.
- Handle imbalance with class weights and thresholds; evaluate macro-F1 and per-class recall.
- Multi-label uses independent sigmoids and per-label thresholds; monitor and retrain in production.
