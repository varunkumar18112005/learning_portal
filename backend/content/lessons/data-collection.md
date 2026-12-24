---
slug: data-collection
summary: Every model is limited by its data. Learn where training data comes from — logs, databases, APIs, scraping, public datasets, human labelling and synthetic generation — and how sampling, labelling quality, consent and licensing decide whether a dataset is usable.
difficulty: beginner
minutes: 35
prerequisites: [sampling]
visualizations: []
next: data-types
tags: [data collection, labelling, annotation, sampling bias, synthetic data, web scraping, data licensing, inter-annotator agreement]
practice:
  - q: "You build a support-ticket classifier from tickets labelled by one annotator in one week. List three risks and how to address them."
    solution: "(1) Label noise/subjectivity — have a sample double-labelled and measure agreement (Cohen's kappa); write clear guidelines with examples. (2) Time/coverage bias — one week misses seasonal topics and new products; sample across months and channels. (3) Annotator bias — one person's interpretations become the 'truth'; use multiple annotators and adjudicate disagreements."
  - q: "Two annotators label 100 items as spam/not-spam. They agree on 85; each labelled 50% of items as spam independently. Compute Cohen's kappa."
    solution: "Observed agreement p_o = 0.85. Expected agreement by chance p_e = 0.5·0.5 + 0.5·0.5 = 0.5. kappa = (0.85 − 0.5) / (1 − 0.5) = 0.70 — substantial agreement."
  - q: "When is synthetic data from an LLM useful, and what are the risks?"
    solution: "Useful for bootstrapping classifiers when real labelled data is scarce, covering rare cases, creating evaluation edge cases, data augmentation and privacy-sensitive domains. Risks: distribution mismatch with real inputs, low diversity/repetitive phrasing, inherited model biases and errors, label leakage, licence/terms restrictions, and model collapse if models train repeatedly on their own outputs. Always validate on real data."
interview:
  - q: "How do you decide how much data you need?"
    a: "Empirically: train on increasing subsets (10%, 25%, 50%, 100%) and plot a learning curve of validation performance against dataset size. If performance is still rising steeply, more data will help; if it has plateaued, improve features, labels or the model instead. Rules of thumb depend on task complexity, number of classes, noise and model capacity; for fine-tuning LLMs, a few hundred high-quality examples can already help, while classical models need enough examples per class and per important segment."
  - q: "What is selection bias in data collection? Give an example."
    a: "When the collected data isn't representative of the population the model will serve. Example: training a loan-default model only on approved applicants — you never observe outcomes for rejected ones, so the model learns from a filtered population (reject inference problem). Others: survey non-response, app data only from users who opted in, scraped data over-representing certain languages. Mitigate by understanding the collection process, stratified sampling, exploration data and reweighting."
quiz:
  - kind: mcq
    prompt: "Inter-annotator agreement (e.g. Cohen's kappa) measures:"
    options: ["Model accuracy", "How consistently different humans label the same items, beyond chance", "Dataset size", "Annotation speed"]
    answer: 1
    explanation: "Low agreement means the task or guidelines are ambiguous."
  - kind: mcq
    prompt: "Training a recommendation model only on items the current system showed users causes:"
    options: ["No issue", "Feedback-loop / exposure bias", "Overfitting to random noise only", "Data leakage from the future"]
    answer: 1
    explanation: "You only observe clicks on what was shown."
  - kind: mcq
    prompt: "Active learning selects examples for labelling that are:"
    options: ["Random", "The ones the model is most uncertain about (or most informative)", "The easiest", "The oldest"]
    answer: 1
    explanation: "It reduces labelling cost for a given accuracy."
  - kind: numeric
    prompt: "Annotators agree on 90% of items; chance agreement is 0.6. What is Cohen's kappa? (2 decimals)"
    answer: 0.75
    tolerance: 0.01
    explanation: "(0.9 − 0.6) / (1 − 0.6) = 0.75."
---

## [overview] What is data collection?

**Data collection** is gathering the examples (and labels) a model learns from and is evaluated on. Common sources:

| Source | Examples | Watch out for |
|---|---|---|
| Application logs and events | clicks, purchases, LLM conversations | consent, privacy, feedback loops |
| Operational databases / warehouses | customers, orders, tickets | point-in-time correctness |
| Third-party APIs | weather, finance, maps | rate limits, licences, cost |
| Web scraping / crawls | product pages, articles | terms of service, robots.txt, copyright, PII |
| Public datasets | Hugging Face Hub, Kaggle, UCI, Common Crawl | licence, quality, test-set contamination |
| Human labelling | annotation teams, crowdsourcing, domain experts | label quality, guidelines, cost |
| Sensors and devices | images, audio, IoT signals | calibration, drift |
| Synthetic data | simulations, LLM-generated examples, augmentation | realism, diversity, bias |

## [why] Why this matters for AI engineers

- **Data quality limits model quality**: "garbage in, garbage out". Better data usually beats a better model.
- **Bias starts at collection**: who and what is (and isn't) in the data decides who the model serves well.
- **Labels are the definition of the task**: ambiguous guidelines produce ambiguous models.
- **Legal and ethical constraints** (GDPR, consent, licences, copyright) decide whether you can use data at all.
- **LLM-era work** revolves around collecting eval sets, preference data, instruction data and production traces.

## [intuition] The intuition

A model is a student who learns only from the textbook you hand it. If the textbook covers only easy questions, skips whole topics, or has wrong answers in the back, the student will fail on the real exam — however clever they are. Data collection is writing that textbook.

## [technical] How it works

### 1. Define the target population and task

What inputs will the model see in production? What exactly is the label, at what time, from which source? Write it down; this definition drives every later choice.

### 2. Sampling

- **Random sampling** for representativeness; **stratified sampling** to guarantee coverage of segments (languages, regions, classes).
- **Oversample rare but important cases** (fraud, safety issues) and record sampling weights.
- **Time coverage**: include seasons, product changes and recent data.
- Beware **selection bias** (only approved loans, only opted-in users) and **feedback loops** (recommender data reflects the old recommender).

### 3. Labelling

- Clear **guidelines** with definitions, positive/negative examples and edge-case rules.
- **Gold questions** and audits to monitor annotator quality.
- **Multiple annotators** on a subset; measure **agreement** with Cohen's kappa:

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

where $p_o$ is observed agreement and $p_e$ is agreement expected by chance. Roughly: < 0.4 poor, 0.4–0.6 moderate, 0.6–0.8 substantial, > 0.8 excellent.

- **Weak supervision** (heuristic labelling functions), **active learning** (label what the model is unsure about), and **LLM-assisted labelling** with human review reduce cost.

### 4. Synthetic data

Augmentation (image flips, text paraphrases), simulation, and LLM-generated examples help with scarce or sensitive data. Validate on real data, check diversity, and avoid training repeatedly on model outputs alone.

### 5. Governance

Document provenance (datasheets for datasets), consent and licences; minimise and protect personal data; respect robots.txt and terms of service; keep evaluation data separate and uncontaminated.

### 6. Storage and versioning

Store raw data immutably, record how each dataset version was produced, and version it (DVC, lakeFS, dataset hashes) so experiments are reproducible.

## [simple] A simple program to start with

Collect answers in one table, and check each one before you save it.

```python
answers = []

def collect(name, age):
    if age < 0 or age > 120:
        print("Rejected:", name, age)
    else:
        answers.append({"name": name, "age": age})

collect("Asha", 20)
collect("Ben", -5)
collect("Chen", 31)

print("Saved:", len(answers), "answers")
```

```output
Rejected: Ben -5
Saved: 2 answers
```

**What it does:** An age of -5 is impossible, so it is not saved. It is much easier to stop bad data at the start than to repair it later.

## [example] Worked example: building a toxicity classifier dataset

1. **Population**: comments posted on the platform in 10 languages.
2. **Sampling**: 20,000 random comments stratified by language, plus 5,000 comments flagged by users (oversampled positives, with weights recorded).
3. **Guidelines**: 4 classes with definitions and 40 examples; disputed cases (quoting slurs to criticise them) get explicit rules.
4. **Pilot**: 3 annotators label 500 comments → κ = 0.52. Disagreements reveal ambiguity about sarcasm; guidelines are revised → κ = 0.71 on a new batch.
5. **Production labelling**: 2 annotators per item, adjudication by an expert on disagreement, 5% gold questions.
6. **Split**: train/validation/test by time and by user, so test users never appear in training.
7. **Document**: datasheet with sources, sampling weights, label distribution per language, known gaps.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

# Population with an imbalanced, segmented structure
pop = pd.DataFrame({
    "language": rng.choice(["en", "es", "hi", "sw"], 100_000, p=[0.7, 0.2, 0.08, 0.02]),
})
pop["toxic"] = rng.random(len(pop)) < pop["language"].map({"en": 0.05, "es": 0.06, "hi": 0.08, "sw": 0.10})

# Simple random sample vs stratified sample of 2,000
srs = pop.sample(2000, random_state=1)
strat = pop.groupby("language").sample(500, random_state=1)
print("random sample per language:\n", srs.language.value_counts().to_dict())
print("stratified sample per language:\n", strat.language.value_counts().to_dict())

# Stratified sampling over-represents small groups -> use weights to estimate population rates
weights = pop.language.value_counts(normalize=True) / strat.language.value_counts(normalize=True)
strat = strat.assign(w=strat.language.map(weights))
print(f"\ntrue toxic rate {pop.toxic.mean():.4f} | unweighted stratified {strat.toxic.mean():.4f} | weighted {np.average(strat.toxic, weights=strat.w):.4f}")

# Inter-annotator agreement: Cohen's kappa
def cohens_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    p_o = np.mean(a == b)
    p_e = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return (p_o - p_e) / (1 - p_e)

truth = rng.random(500) < 0.3
ann1 = np.where(rng.random(500) < 0.9, truth, ~truth)       # 90% accurate annotator
ann2 = np.where(rng.random(500) < 0.8, truth, ~truth)       # 80% accurate annotator
print(f"\nraw agreement {np.mean(ann1 == ann2):.3f}, Cohen's kappa {cohens_kappa(ann1, ann2):.3f}")
print("worked practice example:", round(cohens_kappa([1] * 50 + [0] * 50, [1] * 43 + [0] * 7 + [1] * 8 + [0] * 42), 3))

# Majority vote of 3 noisy annotators beats any single one
ann3 = np.where(rng.random(500) < 0.85, truth, ~truth)
vote = (ann1.astype(int) + ann2 + ann3) >= 2
for name, labels in [("ann1", ann1), ("ann2", ann2), ("ann3", ann3), ("majority vote", vote)]:
    print(f"{name:14s} label accuracy {np.mean(labels == truth):.3f}")

# Learning curve: does more data still help?
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
X, y = make_classification(n_samples=6000, n_features=30, n_informative=10, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
for n in [50, 200, 800, 3200, len(Xtr)]:
    acc = LogisticRegression(max_iter=1000).fit(Xtr[:n], ytr[:n]).score(Xte, yte)
    print(f"train size {n:5d}: test accuracy {acc:.3f}")
```

## [mistakes] Common mistakes

- **Collecting whatever is easy** instead of what represents production inputs.
- **Vague labelling guidelines** and no agreement measurement.
- **Forgetting sampling weights** when estimating population metrics from stratified or oversampled data.
- **Test-set contamination**: evaluation examples also present in training (or in an LLM's pre-training data).
- **Ignoring consent, licences and PII.**
- **Overwriting raw data** so the dataset can't be reconstructed.

## [summary] Key takeaways

- Data sources range from logs and databases to labelling teams and synthetic generation; each has typical biases.
- Define the population and label precisely; sample to cover segments, time and rare cases.
- Measure label quality with agreement metrics, use clear guidelines, and aggregate multiple annotators.
- Document provenance and licences, protect personal data, and version raw datasets.
