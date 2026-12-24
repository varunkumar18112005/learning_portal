---
slug: bayes-theorem
summary: Bayes' theorem tells you how to update a belief when you see evidence — posterior ∝ likelihood × prior — and explains base-rate effects, Naive Bayes classifiers and Bayesian machine learning.
difficulty: beginner
minutes: 50
prerequisites: [probability-distributions]
visualizations: [bayes]
next: normal-distribution
tags: [probability, conditional probability, prior, posterior, likelihood, naive bayes, base rate]
practice:
  - q: "1% of emails are phishing. A filter flags 98% of phishing emails and 3% of legitimate ones. If an email is flagged, what's the probability it's phishing?"
    solution: "P(F) = 0.98·0.01 + 0.03·0.99 = 0.0098 + 0.0297 = 0.0395. P(phish|F) = 0.0098/0.0395 ≈ 0.248 — about 1 in 4."
  - q: "Same filter, but the email was flagged by two independent filters with identical rates. What's the posterior now?"
    solution: "Use the first posterior 0.248 as the new prior. P(F2) = 0.98·0.248 + 0.03·0.752 = 0.243 + 0.0226 = 0.2656. Posterior = 0.243/0.2656 ≈ 0.915. Evidence accumulates."
  - q: "A coin is either fair or biased (P(heads) = 0.8) with prior 50/50. You see H, H, T. Posterior probability it's biased?"
    solution: "Likelihoods: fair 0.5³ = 0.125; biased 0.8·0.8·0.2 = 0.128. Posterior biased = 0.128/(0.128 + 0.125) = 0.506 — three flips barely tell them apart."
  - q: "In a Naive Bayes spam filter, P(spam) = 0.4, P('free'|spam) = 0.3, P('free'|ham) = 0.02, P('meeting'|spam) = 0.01, P('meeting'|ham) = 0.1. Classify an email containing both words."
    solution: "Spam score ∝ 0.4·0.3·0.01 = 0.0012. Ham score ∝ 0.6·0.02·0.1 = 0.0012. Exactly tied: posterior 0.5 each. 'free' pushes toward spam by 15×, 'meeting' toward ham by 10×, and the prior favours ham 1.5× — the effects cancel."
interview:
  - q: "Explain the base-rate fallacy with an example from ML."
    a: "People judge P(A|B) by P(B|A) and ignore how rare A is. A fraud model with 99% recall and a 1% false positive rate sounds excellent, but if only 0.1% of transactions are fraud, among 100,000 transactions it catches 99 frauds and raises ~999 false alarms, so only ~9% of alerts are real. Precision depends on the prior (base rate), which is why the same model can look great in a balanced test set and terrible in production."
  - q: "What is the difference between likelihood and probability?"
    a: "P(data | θ) viewed as a function of the data with θ fixed is a probability distribution, summing or integrating to 1 over data. Viewed as a function of θ with the data fixed, it is the likelihood L(θ), which doesn't need to integrate to 1 over θ. MLE maximises the likelihood; Bayesian inference multiplies it by a prior and normalises to get a posterior over θ."
  - q: "Why does Naive Bayes work well despite its unrealistic independence assumption?"
    a: "Classification only needs the argmax of the posterior to be correct, not calibrated probabilities. Even when dependencies distort the probability estimates (often making them over-confident), the ranking of classes is frequently right. It also has very low variance, few parameters and trains in one pass, so it does well with small data and high-dimensional sparse text."
  - q: "How does Bayesian thinking show up in modern ML?"
    a: "Regularisation as priors (L2 = Gaussian prior, L1 = Laplace), MAP estimation, Bayesian optimisation for hyper-parameter tuning, uncertainty estimation (Bayesian neural nets, MC dropout, deep ensembles as approximations), Thompson sampling in bandits and A/B testing, and probabilistic programming. Calibration and posterior updating also matter for LLM evaluation and decision-making."
quiz:
  - kind: mcq
    prompt: "Bayes' theorem states P(A|B) =" 
    options: ["P(B|A)", "P(B|A)·P(A)/P(B)", "P(A)·P(B)", "P(A|B)·P(B)/P(A)"]
    answer: 1
    explanation: "Posterior = likelihood × prior / evidence."
  - kind: numeric
    prompt: "P(disease) = 0.02, P(+|disease) = 0.9, P(+|healthy) = 0.05. Compute P(disease|+) to 3 decimals."
    answer: 0.269
    tolerance: 0.002
    explanation: "0.018 / (0.018 + 0.049) = 0.018/0.067 ≈ 0.269."
  - kind: mcq
    prompt: "In the posterior ∝ likelihood × prior, the denominator P(evidence):"
    options: ["Depends on the hypothesis", "Is a normalising constant that makes the posterior sum to 1", "Is always 1", "Equals the prior"]
    answer: 1
    explanation: "It's the same for all hypotheses, so it can be ignored when comparing them."
  - kind: mcq
    prompt: "A test's sensitivity is P(+|D). What is P(D|+) called in classification terms?"
    options: ["Recall", "Specificity", "Precision (positive predictive value)", "Accuracy"]
    answer: 2
    explanation: "Precision = P(actually positive | predicted positive)."
  - kind: numeric
    prompt: "Prior odds 1:9 and a likelihood ratio of 18. What is the posterior probability?"
    answer: 0.6667
    tolerance: 0.002
    explanation: "Posterior odds = 18/9 = 2 → probability 2/3."
  - kind: mcq
    prompt: "Naive Bayes assumes features are:"
    options: ["Independent of the class", "Conditionally independent given the class", "Normally distributed", "Uncorrelated with each other in general"]
    answer: 1
    explanation: "P(x₁…x_d | y) = Π P(xᵢ | y)."
---

## [overview] Concept overview

**Bayes' theorem** is the rule for reversing conditional probabilities and updating beliefs with evidence:

$$P(H\mid E) = \frac{P(E\mid H)\,P(H)}{P(E)}$$

- $P(H)$ — **prior**: how plausible the hypothesis was before the evidence.
- $P(E\mid H)$ — **likelihood**: how expected the evidence is if the hypothesis is true.
- $P(E)$ — **evidence**: how expected the evidence is overall.
- $P(H\mid E)$ — **posterior**: the updated belief.

It explains why positive test results for rare conditions are often false alarms, powers Naive Bayes classifiers, and is the foundation of Bayesian machine learning.

## [problem] What problem does it solve?

We usually know how evidence behaves **given** a cause (a test's sensitivity, how often spam contains "free"), but we need the **reverse**: given the evidence, how likely is the cause? Bayes' theorem converts one into the other, correctly accounting for how common the cause is to begin with. Ignoring that base rate leads to systematically wrong decisions — in medicine, courts and ML evaluation alike.

## [why] Why should an AI Engineer learn it?

- It explains **precision vs prevalence**: why a model's alerts are mostly false alarms when positives are rare.
- **Naive Bayes** is a fast, strong text-classification baseline.
- **Regularisation = priors** — a unifying view of Ridge, Lasso and MAP estimation.
- **Bayesian optimisation**, **Thompson sampling** for experiments, uncertainty estimation and calibration all use Bayesian reasoning.
- It appears constantly in interviews as a probability puzzle.

## [easy] Easy explanation

You hear a loud bark outside. Is it a wolf? Barks are very likely if it's a wolf (high likelihood). But wolves in your city are extremely rare (tiny prior), while dogs are everywhere and also bark. So even though "wolf → bark" is strong, "bark → wolf" is weak.

Bayes' theorem combines the two things you must always weigh: **how well the evidence fits the explanation** and **how common the explanation is**.

## [simple] A simple program to start with

A test says "ill". How likely is the person to be really ill? Let us count people.

```python
people = 1000
ill = 10                      # 1% are ill
healthy = people - ill

ill_and_positive = ill * 90 / 100           # the test finds 90%
healthy_and_positive = healthy * 5 / 100    # 5% false alarms

all_positive = ill_and_positive + healthy_and_positive
print("Positive tests:", all_positive)
print("Really ill:", round(ill_and_positive / all_positive * 100), "%")
```

```output
Positive tests: 58.5
Really ill: 15 %
```

**What it does:** Only about 15% of the people with a positive test are ill. There are so many healthy people that even a few false alarms outnumber the real cases.

## [analogy] Real-world analogy

A detective has three suspects. Before any clues, the butler seemed most likely (prior). Then muddy footprints are found — size 46, which fits the gardener far better than the butler (likelihood). The detective doesn't throw away the earlier suspicion or obsess only over the new clue; she **reweights** each suspect by how well they explain the footprints. Each new clue repeats the update, with today's posterior becoming tomorrow's prior.

## [technical] Detailed technical explanation

**Derivation from the product rule.** $P(A\cap B) = P(A\mid B)P(B) = P(B\mid A)P(A)$, so $P(A\mid B) = P(B\mid A)P(A)/P(B)$.

**Evidence by the law of total probability.** For mutually exclusive, exhaustive hypotheses $H_1,\dots,H_k$:
$$P(E) = \sum_i P(E\mid H_i)P(H_i).$$

**Proportional form.** Since $P(E)$ doesn't depend on the hypothesis:
$$\text{posterior}\propto\text{likelihood}\times\text{prior}.$$
Compute the unnormalised products for each hypothesis, then divide by their sum.

**Odds form** (great for mental maths):
$$\underbrace{\frac{P(H\mid E)}{P(\neg H\mid E)}}_{\text{posterior odds}} = \underbrace{\frac{P(E\mid H)}{P(E\mid\neg H)}}_{\text{likelihood ratio}}\times\underbrace{\frac{P(H)}{P(\neg H)}}_{\text{prior odds}}$$

**Sequential updating.** With conditionally independent evidence $E_1, E_2$: today's posterior becomes the prior for the next observation. Order doesn't matter.

**Bayesian parameter inference.** For model parameters $\theta$ and data $D$:
$$p(\theta\mid D) = \frac{p(D\mid\theta)\,p(\theta)}{\int p(D\mid\theta')p(\theta')\,d\theta'}$$
- **MLE** maximises $p(D\mid\theta)$.
- **MAP** maximises $p(D\mid\theta)p(\theta)$ — e.g. Gaussian prior → L2 penalty.
- **Full Bayesian** keeps the whole posterior, giving uncertainty, and predicts by averaging: $p(y\mid x, D) = \int p(y\mid x,\theta)p(\theta\mid D)d\theta$.
- **Conjugate priors** give closed-form posteriors: Beta–Bernoulli, Gaussian–Gaussian, Dirichlet–Multinomial.

**Naive Bayes classifier.**
$$P(y\mid\mathbf{x})\propto P(y)\prod_{j=1}^{d}P(x_j\mid y)$$
assuming features are conditionally independent given the class. Variants: multinomial (word counts), Bernoulli (word presence), Gaussian (continuous). Compute in **log space** to avoid underflow, and use **Laplace smoothing** so unseen words don't zero out a class.

## [math] Mathematical explanation

$$P(H\mid E) = \frac{P(E\mid H)P(H)}{P(E\mid H)P(H) + P(E\mid\neg H)P(\neg H)}$$

| Term | Name | Diagnostic-test reading |
|---|---|---|
| $P(H)$ | prior | prevalence of the disease |
| $P(E\mid H)$ | likelihood | sensitivity (true positive rate) |
| $P(E\mid\neg H)$ | — | false positive rate = 1 − specificity |
| $P(H\mid E)$ | posterior | positive predictive value (precision) |

**Beta–Bernoulli conjugacy:** prior $\theta\sim\text{Beta}(\alpha,\beta)$; after $h$ successes and $t$ failures the posterior is $\text{Beta}(\alpha + h, \beta + t)$, with mean $\frac{\alpha + h}{\alpha+\beta+h+t}$. Laplace smoothing in Naive Bayes is exactly the posterior mean under a uniform Beta(1, 1) prior.

## [derivation] Step-by-step derivation

**The medical test, derived carefully.** Prevalence 1%, sensitivity 95%, specificity 90%.

1. Hypotheses: $D$ (disease), $\neg D$. Prior: $P(D) = 0.01$, $P(\neg D) = 0.99$.
2. Likelihoods of a positive test: $P(+\mid D) = 0.95$, $P(+\mid\neg D) = 1 - 0.90 = 0.10$.
3. Joint probabilities: $P(+, D) = 0.95\times0.01 = 0.0095$; $P(+,\neg D) = 0.10\times 0.99 = 0.099$.
4. Evidence: $P(+) = 0.0095 + 0.099 = 0.1085$.
5. Posterior: $P(D\mid +) = 0.0095/0.1085 = 0.0876$ — under 9%.

**Odds form check:** prior odds $1:99$; likelihood ratio $0.95/0.10 = 9.5$; posterior odds $9.5:99 \approx 1:10.4$ → probability $9.5/108.5 = 0.0876$. ✓

**Natural frequencies** (the most intuitive check): of 10,000 people, 100 are sick and 95 of them test positive; 9,900 are healthy and 990 of them test positive. Positives = 1,085, of whom 95 are sick: 8.8%.

## [example] Solved numerical example

**A spam filter with Naive Bayes.** Training data: 40% spam. Word probabilities (already Laplace-smoothed):

| word | P(word \| spam) | P(word \| ham) |
|---|---|---|
| "winner" | 0.20 | 0.005 |
| "invoice" | 0.02 | 0.04 |
| "click" | 0.15 | 0.03 |

Email: "click to see your invoice".

- Spam: $\log 0.4 + \log 0.15 + \log 0.02 = -0.916 - 1.897 - 3.912 = -6.725$
- Ham: $\log 0.6 + \log 0.03 + \log 0.04 = -0.511 - 3.507 - 3.219 = -7.237$
- Difference = 0.512 → posterior spam = $\frac{1}{1 + e^{-0.512}} = 0.625$.

"click" strongly suggests spam (5× more likely), "invoice" mildly suggests ham (2× more likely), and the prior slightly favours ham (1.5×): net likelihood ratio 5 × 0.5 / 1.5 = 1.67 → odds 1.67 → P = 0.625. ✓

## [visual] Graphical representation

A square of area 1 split vertically by the prior (a thin strip for "disease", a wide area for "healthy"), each part shaded by the fraction that tests positive. The posterior is the shaded area inside the thin strip divided by **all** shaded area — and the wide healthy region's small shaded fraction usually dwarfs it.

## [simulation] Interactive simulation

Adjust prevalence, sensitivity and specificity and watch a population of 1,000 people get sorted into true and false positives. The posterior updates live; notice how strongly it depends on the base rate.

::viz[bayes]

## [python_full] Full program (longer)

Bayes by enumeration, sequential updating, and a Naive Bayes text classifier from scratch compared with scikit-learn:

```python
import numpy as np
from collections import Counter

def posterior(prior, sens, fpr):
    evidence = sens * prior + fpr * (1 - prior)
    return sens * prior / evidence

print(f"single test : {posterior(0.01, 0.95, 0.10):.4f}")
p = 0.01
for test in range(3):                       # repeated independent positive tests
    p = posterior(p, 0.95, 0.10)
    print(f"after positive test {test + 1}: {p:.4f}")

# --- Multinomial Naive Bayes from scratch -------------------------------------
train = [
    ("win a free prize now", "spam"), ("free money click here", "spam"), ("claim your free winner prize", "spam"),
    ("meeting moved to friday", "ham"), ("please review the invoice", "ham"), ("lunch with the team on friday", "ham"),
]
classes = ["spam", "ham"]
docs = {c: [t.split() for t, y in train if y == c] for c in classes}
vocab = sorted({w for t, _ in train for w in t.split()})
log_prior = {c: np.log(len(docs[c]) / len(train)) for c in classes}
log_like = {}
for c in classes:
    counts = Counter(w for d in docs[c] for w in d)
    total = sum(counts.values())
    log_like[c] = {w: np.log((counts[w] + 1) / (total + len(vocab))) for w in vocab}   # Laplace smoothing

def predict_proba(text):
    scores = {c: log_prior[c] + sum(log_like[c][w] for w in text.split() if w in vocab) for c in classes}
    m = max(scores.values())
    exp = {c: np.exp(s - m) for c, s in scores.items()}          # log-sum-exp normalisation
    z = sum(exp.values())
    return {c: round(float(exp[c] / z), 3) for c in classes}

for msg in ["free prize friday", "review the meeting invoice", "click to claim money"]:
    print(f"{msg!r:32} -> {predict_proba(msg)}")

# --- Same with scikit-learn -----------------------------------------------------
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
vec = CountVectorizer(token_pattern=r"\S+", lowercase=False)      # split on whitespace, exactly like our .split()
X = vec.fit_transform([t for t, _ in train])
nb = MultinomialNB(alpha=1.0).fit(X, [y for _, y in train])
print("sklearn:", {str(c): round(float(p), 3) for c, p in zip(nb.classes_, nb.predict_proba(vec.transform(["free prize friday"]))[0])})
```

## [walkthrough] Code walkthrough

- `posterior` implements the two-hypothesis formula; looping shows **sequential updating** — each posterior becomes the next prior (8.8% → 47.8% → 89.7%).
- The Naive Bayes model stores **log** priors and **log** likelihoods; multiplying many small probabilities would underflow to 0.
- `(counts[w] + 1) / (total + |V|)` is Laplace smoothing — the posterior mean under a uniform Dirichlet prior — so unseen words don't zero out a class.
- `predict_proba` sums log-probabilities, then normalises with the log-sum-exp trick.
- scikit-learn's `MultinomialNB(alpha=1.0)` uses the same smoothing and gives the same probabilities — once its tokenizer is told to keep one-letter words (by default `CountVectorizer` drops tokens like "a", which changes the counts).

## [usecase] Practical AI application

- **Interpreting alerts**: converting a classifier's TPR/FPR into the probability an alert is real at production prevalence.
- **Spam and document classification** with Naive Bayes as a quick baseline.
- **A/B testing**: Bayesian analysis gives "probability variant B is better" and supports Thompson-sampling bandits.
- **Bayesian optimisation** for hyper-parameter search (Gaussian-process posterior over the objective).
- **Calibration and combination** of evidence from several models or signals (log-odds add).
- **Uncertainty-aware ML**: posterior predictive distributions for risk-sensitive decisions.

## [mistakes] Common mistakes

- **Confusing P(A|B) with P(B|A)** ("the prosecutor's fallacy").
- **Ignoring the base rate**, or using the test-set prevalence instead of the deployment prevalence.
- **Multiplying probabilities** instead of summing logs → numeric underflow.
- **No smoothing** → a single unseen word makes a class impossible.
- **Treating dependent evidence as independent** → over-confident posteriors (e.g. two correlated models both flagging).
- Using an **overly confident prior** that data can't overcome.

## [summary] Summary and revision notes

- $P(H\mid E) = P(E\mid H)P(H)/P(E)$; posterior ∝ likelihood × prior.
- $P(E) = \sum_i P(E\mid H_i)P(H_i)$.
- Odds form: posterior odds = likelihood ratio × prior odds.
- Rare hypotheses need very strong evidence; precision depends on prevalence.
- Naive Bayes: $P(y)\prod_j P(x_j\mid y)$, in log space, with Laplace smoothing.
- MLE vs MAP vs full posterior; priors ↔ regularisation.

## [research] Research-level notes

- **Bayesian inference at scale:** exact posteriors are intractable for neural networks; approximations include variational inference (Blundell et al., 2015), Laplace approximations (Daxberger et al., 2021), MC dropout (Gal & Ghahramani, 2016) and SG-MCMC. Deep ensembles (Lakshminarayanan et al., 2017) are a strong practical alternative.
- **Bayesian model comparison:** the marginal likelihood $p(D)$ automatically penalises complexity (Bayesian Occam's razor); BIC approximates it.
- **In-context learning as implicit Bayesian inference:** Xie et al. (2022) model LLM in-context learning as inferring a latent concept from the prompt.
- **Naive Bayes vs logistic regression:** generative vs discriminative pair; NB reaches its (higher) asymptotic error faster with little data (Ng & Jordan, 2002).
- **Probabilistic programming:** PyMC, Stan and NumPyro make Bayesian modelling practical.
