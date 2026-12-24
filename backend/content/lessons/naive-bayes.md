---
slug: naive-bayes
summary: Naive Bayes classifies by applying Bayes' theorem with the "naive" assumption that features are independent given the class. Learn the Gaussian, multinomial and Bernoulli variants, Laplace smoothing, working in log space, why it works despite the wrong assumption, and where it shines — text classification and fast baselines.
difficulty: beginner
minutes: 35
prerequisites: [bayes-theorem, probability-distributions]
visualizations: [bayes]
next: gradient-boosting
tags: [naive bayes, bayes theorem, multinomial naive bayes, gaussian naive bayes, laplace smoothing, text classification, spam filter]
practice:
  - q: "Spam prior 0.4. P('free'|spam) = 0.3, P('free'|ham) = 0.02; P('meeting'|spam) = 0.01, P('meeting'|ham) = 0.1. An email contains both words (only these features). Compute P(spam | email) with naive Bayes."
    solution: "Spam score: 0.4 × 0.3 × 0.01 = 0.0012. Ham score: 0.6 × 0.02 × 0.1 = 0.0012. Equal, so P(spam | email) = 0.0012 / 0.0024 = 0.5."
  - q: "The word 'blockchain' never appeared in ham training emails. What happens without smoothing, and how does Laplace smoothing fix it?"
    solution: "P('blockchain'|ham) = 0, so any email containing it gets ham probability 0 regardless of all other evidence. Laplace (add-α) smoothing: P(w|c) = (count(w,c) + α) / (total_words(c) + α·|V|), giving unseen words a small non-zero probability."
  - q: "Why do implementations sum log-probabilities instead of multiplying probabilities?"
    solution: "Multiplying hundreds of small probabilities underflows to 0 in floating point. Logs turn products into sums (log P(c) + Σ log P(xᵢ|c)), which are numerically stable; the argmax is unchanged since log is monotonic. Convert back with log-sum-exp to get normalised probabilities."
interview:
  - q: "Why does naive Bayes work well even though the independence assumption is usually false?"
    a: "Classification only needs the correct class to have the highest score, not accurate probabilities. Dependence between features distorts the magnitudes (often making probabilities overconfident — near 0 or 1) but frequently preserves the ranking of classes. It also has very low variance (few parameters, estimated from simple counts), so with limited data it can beat more flexible models. Its probabilities are poorly calibrated, though, so calibrate them if you need probabilities."
  - q: "Compare naive Bayes and logistic regression."
    a: "Both give linear decision boundaries for multinomial/Bernoulli features. Naive Bayes is generative: it models P(x|y) and P(y) and applies Bayes' rule; it trains in one pass by counting, needs little data, and handles many features easily, but its independence assumption makes it overconfident. Logistic regression is discriminative: it models P(y|x) directly, handles correlated features better, and usually achieves higher accuracy and better calibration with enough data. Classic result (Ng & Jordan): NB reaches its asymptotic error faster; LR has lower asymptotic error."
quiz:
  - kind: mcq
    prompt: "The 'naive' assumption is that:"
    options: ["Classes are equally likely", "Features are conditionally independent given the class", "Features are normally distributed", "There are only two classes"]
    answer: 1
    explanation: "P(x₁,…,xₙ|y) = Πᵢ P(xᵢ|y)."
  - kind: mcq
    prompt: "For word-count features in text classification, use:"
    options: ["Gaussian NB", "Multinomial NB", "No NB variant works", "Linear regression"]
    answer: 1
    explanation: "Bernoulli NB for binary presence/absence features."
  - kind: numeric
    prompt: "With Laplace smoothing α = 1, a word seen 0 times in a class with 98 total words and vocabulary size 2: P(word|class)? (2 decimals)"
    answer: 0.01
    tolerance: 0.001
    explanation: "(0 + 1)/(98 + 2) = 0.01."
  - kind: mcq
    prompt: "Naive Bayes probability outputs tend to be:"
    options: ["Perfectly calibrated", "Overconfident (pushed towards 0 or 1)", "Always 0.5", "Underconfident always"]
    answer: 1
    explanation: "Correlated evidence gets counted multiple times."
---

## [overview] What is naive Bayes?

Naive Bayes classifiers apply **Bayes' theorem**:

$$P(y \mid x_1, \dots, x_n) \propto P(y) \prod_{i=1}^n P(x_i \mid y)$$

with the **naive** assumption that features are conditionally independent given the class. Predict the class with the highest posterior.

Variants by feature type:

| Variant | Feature model | Typical use |
|---|---|---|
| **Multinomial NB** | counts (word frequencies) | text classification, spam |
| **Bernoulli NB** | binary presence/absence | short texts, binary features |
| **Gaussian NB** | continuous, normal per class | quick baselines on numeric data |
| **Complement NB** | multinomial, robust to imbalance | imbalanced text |
| **Categorical NB** | categorical features | discrete attributes |

## [why] Why this matters for AI engineers

- **Extremely fast**: training is counting; prediction is a few additions — ideal for huge text datasets, streaming and edge devices.
- **Strong baseline** for text classification (spam, topic, sentiment, intent) with little data.
- **Teaches generative modelling and Bayesian reasoning**: priors, likelihoods, smoothing, log-space computation.
- Its failure mode (overconfidence from correlated features) is a useful lesson in calibration.

## [intuition] The intuition

A detective evaluating suspects considers each clue separately: "How likely is muddy boots if the gardener did it? How likely is the late-night alibi?" and multiplies the evidence with how likely each suspect was to begin with. Treating clues as independent is simplistic — muddy boots and wet coat probably go together — but it often still points to the right suspect.

## [technical] How it works

### Training: estimate from counts

- **Prior**: $P(y = c) = \frac{\text{count of class } c}{n}$.
- **Multinomial likelihood with Laplace/Lidstone smoothing**:

$$P(w \mid c) = \frac{\text{count}(w, c) + \alpha}{\sum_{w'} \text{count}(w', c) + \alpha |V|}$$

- **Gaussian NB**: per class and feature, estimate mean $\mu_{c,i}$ and variance $\sigma^2_{c,i}$; $P(x_i \mid c) = \mathcal{N}(x_i; \mu_{c,i}, \sigma^2_{c,i})$.

### Prediction in log space

$$\hat{y} = \arg\max_c \Big[\log P(c) + \sum_i \log P(x_i \mid c)\Big]$$

For multinomial NB with word counts $x_w$: $\log P(c) + \sum_w x_w \log P(w \mid c)$ — a **linear function of the counts**, so NB is a linear classifier in this setting.

Normalised probabilities use the **log-sum-exp** trick.

### Smoothing

Without smoothing, one unseen word zeroes out a class. α = 1 (Laplace) is the default; tune α by cross-validation (often 0.01–1 for text).

### Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| trains in one pass, tiny model | independence assumption → overconfident probabilities |
| works with small data, many features | usually less accurate than LR/SVM/boosting with lots of data |
| handles many classes naturally | Gaussian NB assumes normal features |
| incremental updates (`partial_fit`) | correlated features are double-counted |

## [simple] A simple program to start with

Naive Bayes counts words to decide if a message is spam.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

messages = ["win free money", "free prize now", "see you at lunch", "meeting at noon"]
labels = ["spam", "spam", "normal", "normal"]

counter = CountVectorizer()
model = MultinomialNB()
model.fit(counter.fit_transform(messages), labels)

for text in ["free money", "lunch at noon"]:
    print(text, "->", model.predict(counter.transform([text]))[0])
```

```output
free money -> spam
lunch at noon -> normal
```

**What it does:** `CountVectorizer` turns each message into word counts. The model remembers which words are common in spam, such as "free".

## [example] Worked example: a tiny spam filter

Training (word counts), vocabulary {free, money, meeting, report} (|V| = 4), α = 1:

- Spam emails (2): "free money", "free free money" → counts: free 3, money 2, meeting 0, report 0 (total 5).
- Ham emails (2): "meeting report", "money report meeting" → counts: free 0, money 1, meeting 2, report 2 (total 5).

Smoothed likelihoods (denominator 5 + 4 = 9):

| word | P(w \| spam) | P(w \| ham) |
|---|---|---|
| free | 4/9 = 0.444 | 1/9 = 0.111 |
| money | 3/9 = 0.333 | 2/9 = 0.222 |
| meeting | 1/9 = 0.111 | 3/9 = 0.333 |
| report | 1/9 = 0.111 | 3/9 = 0.333 |

New email "free report", priors 0.5 each:

- Spam: 0.5 × 0.444 × 0.111 = 0.0247
- Ham: 0.5 × 0.111 × 0.333 = 0.0185
- P(spam | email) = 0.0247 / (0.0247 + 0.0185) ≈ **0.57** → spam (narrowly).

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.datasets import load_iris
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB

# Worked example by hand, then with scikit-learn
spam = ["free money", "free free money"]
ham = ["meeting report", "money report meeting"]
vocab = ["free", "money", "meeting", "report"]
def likelihoods(docs, alpha=1):
    counts = np.array([sum(d.split().count(w) for d in docs) for w in vocab], dtype=float)
    return (counts + alpha) / (counts.sum() + alpha * len(vocab))
p_spam, p_ham = likelihoods(spam), likelihoods(ham)
print("P(w|spam):", p_spam.round(3), " P(w|ham):", p_ham.round(3))
email = "free report"
idx = [vocab.index(w) for w in email.split()]
s, h = 0.5 * np.prod(p_spam[idx]), 0.5 * np.prod(p_ham[idx])
print(f"by hand: spam score {s:.4f}, ham score {h:.4f}, P(spam|'{email}') = {s / (s + h):.3f}")

vec = CountVectorizer(vocabulary=vocab)
nb = MultinomialNB(alpha=1.0).fit(vec.transform(spam + ham), [1, 1, 0, 0])
print(f"sklearn: P(spam|'{email}') = {nb.predict_proba(vec.transform([email]))[0, 1]:.3f}")

# Log space avoids underflow with many words
probs = np.full(500, 0.01)
print(f"\nproduct of 500 probabilities of 0.01: {np.prod(probs)} | sum of logs: {np.sum(np.log(probs)):.1f}")

# A realistic text task: synthetic support tickets in 3 categories
rng = np.random.default_rng(0)
topics = {"billing": "invoice charge refund payment card bill price",
          "technical": "error crash bug login install update slow",
          "shipping": "delivery package tracking late address courier arrived"}
common = "please help thanks hello issue account order today need".split()
docs, labels = [], []
for label, words in topics.items():
    w = words.split()
    for _ in range(400):
        tokens = list(rng.choice(w, rng.integers(1, 3))) + list(rng.choice(common, rng.integers(3, 8)))
        if rng.random() < 0.6:                                   # frequent cross-topic words make it hard
            other = topics[rng.choice([t for t in topics if t != label])].split()
            tokens += list(rng.choice(other, rng.integers(1, 3)))
        rng.shuffle(tokens)
        docs.append(" ".join(tokens))
        labels.append(label)
X = CountVectorizer().fit_transform(docs)
for name, model in [("multinomial NB", MultinomialNB()), ("logistic regression", LogisticRegression(max_iter=2000))]:
    print(f"{name:20s} CV accuracy {cross_val_score(model, X, labels, cv=5).mean():.3f}")

# Learning with very little data: NB often wins with few examples
X_tr, X_te, y_tr, y_te = train_test_split(X, labels, test_size=0.5, random_state=0, stratify=labels)
for n in [9, 30, 600]:
    nb_acc = MultinomialNB().fit(X_tr[:n], y_tr[:n]).score(X_te, y_te)
    lr_acc = LogisticRegression(max_iter=2000).fit(X_tr[:n], y_tr[:n]).score(X_te, y_te)
    print(f"{n:3d} training docs: NB {nb_acc:.3f} | LR {lr_acc:.3f}")

# Gaussian NB on numeric features, and overconfidence
Xi, yi = load_iris(return_X_y=True)
print(f"\nGaussian NB on iris: CV accuracy {cross_val_score(GaussianNB(), Xi, yi, cv=5).mean():.3f}")
Xd = np.hstack([X.toarray()] * 3)                                  # duplicate features -> evidence counted 3x
p1 = MultinomialNB().fit(X_tr, y_tr).predict_proba(X_te).max(axis=1)
Xd_tr, Xd_te = train_test_split(Xd, test_size=0.5, random_state=0, stratify=labels)[:2]
p3 = MultinomialNB().fit(Xd_tr, y_tr).predict_proba(Xd_te).max(axis=1)
print(f"mean confidence: original features {p1.mean():.3f} | features duplicated 3x {p3.mean():.3f} (same information!)")
```

## [mistakes] Common mistakes

- **No smoothing** (α = 0) — unseen features zero out a class.
- **Multiplying raw probabilities** instead of summing logs.
- **Trusting NB probabilities** as calibrated — they're usually overconfident.
- **Using Gaussian NB on heavily skewed or multimodal features** without transformation.
- **Using TF-IDF with MultinomialNB without checking** — counts usually work; test both.
- **Correlated or duplicated features**, which NB double-counts.

## [summary] Key takeaways

- Naive Bayes: posterior ∝ prior × product of per-feature likelihoods, assuming conditional independence.
- Multinomial (counts), Bernoulli (binary) and Gaussian (continuous) variants match feature types.
- Use Laplace smoothing and log-space arithmetic.
- Fast, data-efficient and strong for text; overconfident probabilities and usually surpassed by discriminative models with more data.
