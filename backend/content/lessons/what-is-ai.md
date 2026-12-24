---
slug: what-is-ai
summary: Artificial intelligence is the field of building systems that perform tasks requiring intelligence — perceiving, reasoning, learning, deciding, generating. Learn how AI evolved from rules and search to machine learning, deep learning and foundation models, the main subfields, what today's systems can and can't do, and where an AI engineer fits.
difficulty: beginner
minutes: 30
prerequisites: []
visualizations: []
next: what-is-ml
tags: [artificial intelligence, history of ai, symbolic ai, machine learning, deep learning, generative ai, narrow ai, agi]
practice:
  - q: "Classify each system as rule-based AI, classical ML, deep learning or generative AI: (a) a tax calculator with if/else rules, (b) a spam filter trained on labelled emails with logistic regression, (c) a face-unlock CNN, (d) a chatbot that drafts replies with an LLM."
    solution: "(a) rule-based (symbolic; explicit human-written rules — arguably just software), (b) classical ML, (c) deep learning, (d) generative AI built on a deep-learning foundation model."
  - q: "Give two reasons rule-based systems failed for tasks like speech recognition, and how machine learning addressed them."
    solution: "1) Real-world inputs vary enormously (accents, noise, speed); hand-written rules can't cover the combinations. 2) Experts can't articulate the rules they use to recognise sounds or images. ML learns the mapping from many examples instead, and improves with more data and compute rather than more hand-coded rules."
  - q: "Name three limitations of today's large language models that an AI engineer must design around."
    solution: "Hallucinations (fluent but false statements), limited and stale knowledge (training cut-off; need retrieval for private/current data), sensitivity to prompts and lack of guaranteed reasoning reliability, context-window limits, cost/latency, prompt-injection security risks, and biases inherited from training data. Engineers mitigate with retrieval, tools, validation, evaluation, guardrails and human oversight."
interview:
  - q: "What is the difference between AI, machine learning and deep learning?"
    a: "AI is the broad goal of building systems that perform tasks requiring intelligence, by any method — including search, logic and hand-written rules. Machine learning is the subset of AI where systems learn patterns from data instead of being explicitly programmed. Deep learning is the subset of ML that uses multi-layer neural networks to learn representations directly from raw data such as pixels, audio and text. Generative AI and LLMs are deep-learning models trained to generate content."
  - q: "What does an AI engineer do compared with an ML researcher or data scientist?"
    a: "An AI engineer builds and operates AI-powered products: selecting and adapting models (including LLMs via APIs or fine-tuning), building data and retrieval pipelines, designing prompts, tools and agents, evaluating quality, integrating models into applications through APIs, and handling deployment, monitoring, cost, latency, safety and reliability. Researchers invent new methods; data scientists focus on analysis, experimentation and modelling for insights and decisions. The roles overlap, but AI engineering emphasises shipping reliable systems."
quiz:
  - kind: mcq
    prompt: "Which statement is correct?"
    options: ["All AI is machine learning", "Deep learning is a subset of machine learning, which is a subset of AI", "Machine learning is a subset of deep learning", "AI and deep learning are synonyms"]
    answer: 1
    explanation: "Nested fields: AI ⊃ ML ⊃ DL."
  - kind: mcq
    prompt: "Today's deployed AI systems are best described as:"
    options: ["Artificial general intelligence", "Narrow or increasingly general models that still need engineering for reliability", "Conscious", "Rule-based expert systems"]
    answer: 1
    explanation: "Foundation models are broad but not reliably general or autonomous."
  - kind: mcq
    prompt: "The deep-learning breakthrough around 2012 was driven mainly by:"
    options: ["New programming languages", "Large datasets, GPU compute and better training techniques", "Expert systems", "Quantum computers"]
    answer: 1
    explanation: "e.g. AlexNet on ImageNet with GPUs."
  - kind: mcq
    prompt: "The transformer architecture (2017) is the basis of:"
    options: ["Decision trees", "Modern large language models", "k-means", "Expert systems"]
    answer: 1
    explanation: "Self-attention scaled to huge datasets."
---

## [overview] What is AI?

**Artificial intelligence (AI)** is the field of building computer systems that perform tasks we associate with intelligence: perceiving (vision, speech), understanding and generating language, reasoning and planning, learning from experience, and acting in an environment.

Nested fields:

```text
Artificial Intelligence — any technique for intelligent behaviour (search, logic, rules, learning)
 └─ Machine Learning — systems that learn patterns from data
     └─ Deep Learning — multi-layer neural networks learning representations
         └─ Foundation models / Generative AI — huge pretrained models (LLMs, diffusion) adapted to many tasks
```

Main subfields: machine learning, computer vision, natural language processing, speech, robotics, planning and search, knowledge representation and reasoning, recommender systems, reinforcement learning.

## [why] Why this matters for AI engineers

- Knowing **which kind of AI fits a problem** — a rule, a classical model, a deep network, an LLM, or a combination — is the most important design decision you'll make.
- Understanding history explains **why current methods work** (data + compute + scalable architectures) and **where they fail**.
- Product and leadership conversations require explaining AI's **capabilities and limitations** realistically.
- AI engineering is about turning powerful but imperfect models into **reliable systems**.

## [intuition] The intuition

Early AI tried to write down intelligence as rules: "if the email contains 'free money', it's spam". That works until spammers write "fr3e m0ney". Machine learning flips the approach: show the computer thousands of examples and let it find the patterns. Deep learning goes further: instead of humans choosing which features to look at, the network learns its own features from raw pixels or text. Foundation models take this to the extreme: learn general patterns from a huge slice of the internet once, then adapt to countless tasks.

## [technical] How it works

### A short history

| Era | Approach | Examples | Limitation |
|---|---|---|---|
| 1950s–60s | symbolic AI, search, logic | Logic Theorist, checkers, Turing's "imitation game" | toy domains |
| 1970s–80s | expert systems (hand-written rules) | MYCIN (medical diagnosis), XCON | brittle, costly to maintain; "AI winters" |
| 1990s–2000s | statistical ML | SVMs, random forests, Bayesian spam filters, Deep Blue (search) | manual feature engineering |
| 2012– | deep learning | AlexNet (ImageNet), speech recognition, AlphaGo (2016) | data- and compute-hungry |
| 2017– | transformers, pretraining | BERT, GPT series, diffusion models | hallucination, cost, alignment |
| 2022– | generative AI and assistants, agents | ChatGPT, Claude, multimodal models, coding agents | reliability, safety, evaluation |

### Three ingredients of modern AI

1. **Data**: web-scale text, images, code; labelled datasets; human feedback.
2. **Compute**: GPUs/TPUs enabling training of billions of parameters.
3. **Algorithms**: backpropagation, convolutional nets, transformers, self-supervised pretraining, RLHF.

Scaling all three predictably improved performance ("scaling laws"), which drove the foundation-model era.

### Narrow, general, and in between

- **Narrow AI**: excellent at one task (fraud detection, chess).
- **Foundation models**: broad competence across many tasks via prompting, but still error-prone and needing grounding, tools and oversight.
- **AGI** (artificial general intelligence): a hypothetical system matching humans across virtually all cognitive tasks — definitions and timelines are debated.

### What AI systems look like in practice

An AI product is mostly *system*, not *model*: data pipelines, retrieval, prompts, tools, business rules, evaluation, monitoring, UI and human review around one or more models.

### Choosing an approach

| Situation | Approach |
|---|---|
| clear, stable logic | rules / ordinary software |
| structured data with labels | classical ML (gradient boosting, logistic regression) |
| images, audio, raw signals | deep learning (often fine-tuned pretrained models) |
| language understanding/generation, few labels | LLMs with prompting, retrieval, fine-tuning |
| sequential decisions with feedback | reinforcement learning, bandits |

### Limitations and risks

Hallucinations, bias and unfairness, privacy, security (prompt injection, adversarial examples), lack of transparency, distribution shift, high costs, and misuse. Responsible AI practices address these throughout the lifecycle.

## [simple] A simple program to start with

Two ways to make a program that looks clever: write the rules yourself, or let it learn from examples.

```python
# 1. A person writes the rule
def rule(temperature):
    return "hot" if temperature > 30 else "cold"

print("Rule:", rule(35))

# 2. The program finds the rule from examples
examples = [(10, "cold"), (15, "cold"), (33, "hot"), (38, "hot")]
hottest_cold = max(t for t, label in examples if label == "cold")
coldest_hot = min(t for t, label in examples if label == "hot")
limit = (hottest_cold + coldest_hot) / 2
print("Learned limit:", limit)
```

```output
Rule: hot
Learned limit: 24.0
```

**What it does:** In the first part, we chose 30. In the second part, the program looked at examples and chose 24 by itself. This second way is machine learning, the most common kind of AI today.

## [example] Worked example: three generations of a spam filter

1. **Rules (1990s)**: block emails containing a list of phrases. Precision high at first, then spammers adapt; maintaining hundreds of rules becomes a full-time job.
2. **Classical ML (2000s)**: naive Bayes on word counts learns from labelled spam/ham, updates automatically with new data; catches most variations.
3. **Deep learning / LLM era**: transformer models understand meaning and context ("your invoice is attached" from an unknown domain with a suspicious link), detect phishing in many languages, and combine text with sender reputation and URL analysis.

Each generation replaced hand-written knowledge with learned knowledge — and each still needs engineering: data collection, evaluation, monitoring and handling of adversarial users.

## [python_full] Full program (longer)

```python
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

train = [
    ("win free money now", 1), ("claim your free prize", 1), ("cheap meds limited offer", 1),
    ("urgent: verify your account to claim reward", 1), ("you won a lottery, send bank details", 1),
    ("meeting moved to 3pm", 0), ("can you review my pull request", 0), ("lunch tomorrow?", 0),
    ("here are the slides from today", 0), ("the model training finished, metrics attached", 0),
]
test = [("fr3e m0ney waiting for you, claim now", 1), ("claim your reward, verify account", 1),
        ("slides for the review meeting", 0), ("free lunch at the meetup tomorrow", 0)]

# Generation 1: hand-written rules
RULES = [r"\bfree money\b", r"\bprize\b", r"\blottery\b"]
def rule_based(text):
    return int(any(re.search(r, text) for r in RULES))

# Generation 2: machine learning from examples
vec = CountVectorizer(ngram_range=(1, 2))
X = vec.fit_transform([t for t, _ in train])
y = [l for _, l in train]
model = MultinomialNB().fit(X, y)

print(f"{'message':45s} truth  rules  ML(p_spam)")
for text, label in test:
    p = model.predict_proba(vec.transform([text]))[0, 1]
    print(f"{text:45s} {label:5d}  {rule_based(text):5d}  {int(p > 0.5)} ({p:.2f})")

# What did the model learn? The most spam-indicative words
log_ratio = model.feature_log_prob_[1] - model.feature_log_prob_[0]
vocab = np.array(vec.get_feature_names_out())
print("\nlearned spam indicators:", list(vocab[np.argsort(log_ratio)[::-1][:8]]))
print("rules know only:", RULES)
print("\nThe misspelled 'fr3e m0ney' slips past the rules; the learned model still flags it from other words ('claim', 'you').")
print("Real systems add character n-grams, sender reputation, URL analysis and modern language models.")
```

## [mistakes] Common mistakes

- **Using AI where a simple rule or SQL query would do** — or hand-coding rules where learning from data is far more robust.
- **Equating AI with LLMs**: many problems are better solved with classical ML.
- **Believing marketing claims** of human-level reliability; evaluate on your own data.
- **Ignoring the system around the model** — data, evaluation, monitoring, UX and human oversight.
- **Anthropomorphising models** ("it understands", "it knows") in ways that hide failure modes.

## [summary] Key takeaways

- AI ⊃ machine learning ⊃ deep learning ⊃ foundation models / generative AI.
- AI moved from hand-written rules to learning from data, driven by data, compute and scalable architectures.
- Today's models are powerful but imperfect; AI engineering builds reliable systems around them.
- Choose the simplest approach that solves the problem: rules, classical ML, deep learning or LLMs.
