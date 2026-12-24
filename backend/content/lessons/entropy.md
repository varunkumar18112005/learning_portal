---
slug: entropy
summary: Entropy measures uncertainty — how surprised you expect to be by the outcome of a random variable. It underpins cross-entropy loss, decision-tree splits, LLM perplexity, data compression and exploration in reinforcement learning.
difficulty: intermediate
minutes: 35
prerequisites: [probability-distributions, expectation-variance]
visualizations: [entropy]
next: cross-entropy
tags: [information theory, entropy, surprise, bits, perplexity, uncertainty]
practice:
  - q: "Compute the entropy (in bits) of a coin with P(heads) = 0.9."
    solution: "H = −0.9 log₂ 0.9 − 0.1 log₂ 0.1 = 0.9·0.152 + 0.1·3.322 ≈ 0.137 + 0.332 = 0.469 bits."
  - q: "What is the entropy of a uniform distribution over 8 outcomes? Over 1,024?"
    solution: "log₂ 8 = 3 bits; log₂ 1024 = 10 bits. A uniform distribution over K outcomes has the maximum possible entropy, log₂ K."
  - q: "A classifier outputs [0.98, 0.01, 0.01] for one input and [0.4, 0.3, 0.3] for another. Which prediction is more uncertain, and how could you use entropy in an active-learning loop?"
    solution: "The second has higher entropy (≈ 1.57 bits vs ≈ 0.16 bits). In active learning, send the highest-entropy (most uncertain) examples to human labellers first, since they are the most informative to label."
interview:
  - q: "What is entropy and how is it used in machine learning?"
    a: "Entropy H(X) = −Σ p(x) log p(x) is the expected surprise (information content) of a random variable: zero for a certain outcome, maximal for a uniform distribution. In ML it measures impurity for decision-tree splits (information gain), prediction uncertainty (active learning, abstention, OOD detection), appears inside cross-entropy and KL divergence, is regularised in RL (entropy bonus for exploration) and defines LLM perplexity (2 to the power of the cross-entropy in bits)."
  - q: "What is perplexity?"
    a: "Perplexity is the exponentiated average cross-entropy of a language model on text: PPL = exp(−(1/N) Σ log p(token_i | context)). It can be read as the effective number of equally likely choices the model is hesitating between per token. Lower is better; a perplexity of 10 means the model is as uncertain as if it were choosing uniformly among 10 tokens. It depends on the tokenizer, so compare only models with the same vocabulary."
quiz:
  - kind: numeric
    prompt: "Entropy in bits of a fair coin?"
    answer: 1
    tolerance: 0
    explanation: "−2·0.5·log₂0.5 = 1."
  - kind: mcq
    prompt: "Entropy is maximal when the distribution is:"
    options: ["Concentrated on one outcome", "Uniform", "Normal", "Skewed"]
    answer: 1
    explanation: "Every outcome equally likely = maximum uncertainty."
  - kind: numeric
    prompt: "Surprise (information) in bits of an event with probability 1/16?"
    answer: 4
    tolerance: 0
    explanation: "−log₂(1/16) = 4."
  - kind: mcq
    prompt: "Using natural log instead of log₂ measures entropy in:"
    options: ["Bits", "Nats", "Bytes", "Decibels"]
    answer: 1
    explanation: "1 nat ≈ 1.443 bits."
---

## [overview] What is entropy?

**Information** (or **surprise**) of an outcome with probability $p$ is

$$I(x) = -\log_2 p(x) \quad\text{bits}$$

Certain events ($p = 1$) carry 0 bits; rare events carry many bits. **Entropy** is the **expected surprise** of a random variable:

$$H(X) = -\sum_x p(x)\log_2 p(x)$$

- $H = 0$ when the outcome is certain.
- $H = \log_2 K$ (the maximum) for a uniform distribution over $K$ outcomes.
- Base-2 logs give **bits**; natural logs give **nats** (used in ML code).

## [why] Why this matters for AI engineers

- **Cross-entropy loss**, the loss behind every classifier and LLM, is built on it.
- **Decision trees** choose splits that reduce entropy the most (information gain).
- **Perplexity**, the standard LLM metric, is the exponential of cross-entropy.
- **Uncertainty**: the entropy of a model's predicted distribution flags uncertain inputs for active learning, human review, or abstention.
- **RL**: policy-gradient methods add an entropy bonus to keep exploring.
- **Sampling**: temperature directly controls the entropy of an LLM's next-token distribution.

## [intuition] The intuition

Entropy answers: **how many yes/no questions do I need, on average, to find out the outcome?**

- A fair coin: one question ("heads?") → 1 bit.
- A fair 8-sided die: three questions (halving each time) → 3 bits.
- A coin that lands heads 99% of the time: you almost always know the answer already → about 0.08 bits.

Equivalently, it's the best possible average code length for compressing messages from that source. Common symbols get short codes, rare ones long codes (Morse code gives "E" a single dot).

::viz[entropy]

Drag the probabilities in the simulation: entropy peaks when everything is equally likely and drops to zero when one outcome takes all the probability.

## [technical] How it works

### Binary entropy

For a Bernoulli($p$): $H(p) = -p\log_2p - (1 - p)\log_2(1 - p)$, maximal (1 bit) at $p = 0.5$.

### Properties

- $H(X)\ge0$, with equality only for deterministic $X$.
- $H(X)\le\log_2K$ for $K$ outcomes.
- For independent variables, $H(X, Y) = H(X) + H(Y)$.
- **Conditional entropy** $H(Y\mid X) = \sum_x p(x)H(Y\mid X = x)$: remaining uncertainty about $Y$ after seeing $X$. Always $H(Y\mid X)\le H(Y)$: on average, information never hurts.

### Continuous variables: differential entropy

$h(X) = -\int p(x)\log p(x)\,dx$. It can be negative. For a Gaussian, $h = \frac12\log(2\pi e\sigma^2)$, and the Gaussian has the **largest** differential entropy of all distributions with a given variance.

### Temperature and entropy

LLMs sample from $\text{softmax}(\mathbf{z}/T)$. $T\to0$ makes the distribution one-hot (entropy 0, greedy decoding); larger $T$ flattens it (higher entropy, more diverse output).

### Perplexity

$$\text{PPL} = 2^{H_{\text{cross}}} \quad(\text{or } e^{H} \text{ in nats})$$

The effective number of choices per token.

## [simple] A simple program to start with

Entropy measures how uncertain you are.

```python
import math

def entropy(chances):
    total = 0
    for p in chances:
        total = total - p * math.log2(p)
    return round(total, 2)

print("Fair coin:", entropy([0.5, 0.5]))
print("Coin that is nearly always heads:", entropy([0.99, 0.01]))
print("Fair dice:", entropy([1/6] * 6))
```

```output
Fair coin: 1.0
Coin that is nearly always heads: 0.08
Fair dice: 2.58
```

**What it does:** A fair coin is hard to guess, so its entropy is 1. The second coin is easy to guess, so it is close to 0. A dice has more possible results, so it is higher.

## [example] Worked example: which feature is more informative?

A spam filter's emails: 50% spam. Entropy of the label: 1 bit.

Split by "contains the word *free*":
- 40% of emails contain it, and 90% of those are spam: $H = H(0.9) \approx 0.469$ bits.
- 60% don't, and 23.3% of those are spam (so overall spam stays 50%): $H(0.233)\approx0.783$ bits.
- Conditional entropy: $0.4\times0.469 + 0.6\times0.783 \approx 0.657$ bits.

Knowing about "free" removes about $1 - 0.657 = 0.343$ bits of uncertainty. That reduction is the **information gain** a decision tree would compute.

## [python_full] Full program (longer)

```python
import numpy as np

def entropy(p, base=2):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(base))

print("fair coin       :", entropy([0.5, 0.5]))
print("biased coin 0.9 :", round(entropy([0.9, 0.1]), 3))
print("fair 8-sided die:", entropy(np.full(8, 1 / 8)))
print("certain outcome :", entropy([1.0, 0.0]))

# Prediction uncertainty for active learning
preds = {"confident": [0.98, 0.01, 0.01], "unsure": [0.4, 0.3, 0.3]}
for name, p in preds.items():
    print(f"{name:9s} entropy = {entropy(p):.3f} bits")

# Temperature controls the entropy of next-token sampling
logits = np.array([3.0, 1.5, 1.0, 0.2, -1.0])
for T in (0.2, 0.7, 1.0, 2.0):
    p = np.exp(logits / T)
    p /= p.sum()
    print(f"T={T}: entropy {entropy(p):.3f} bits, top prob {p.max():.3f}")

# Information gain of the 'free' feature
H_parent = entropy([0.5, 0.5])
H_cond = 0.4 * entropy([0.9, 0.1]) + 0.6 * entropy([0.2333, 0.7667])
print("information gain:", round(H_parent - H_cond, 3), "bits")

# Entropy = average code length lower bound (empirical check with a sample)
rng = np.random.default_rng(0)
sample = rng.choice(4, size=100_000, p=[0.5, 0.25, 0.125, 0.125])
code_len = {0: 1, 1: 2, 2: 3, 3: 3}                       # an optimal prefix code
print("average code length:", np.mean([code_len[s] for s in sample[:20000]]).round(3), " entropy:", entropy([0.5, 0.25, 0.125, 0.125]))
```

## [mistakes] Common mistakes

- **Mixing bits and nats.** Libraries usually use natural log; divide by ln 2 to get bits.
- **Computing $0\log0$ as NaN.** By convention it's 0; filter zeros or add a tiny epsilon.
- **Comparing entropies across different numbers of classes** without normalising by $\log K$.
- **Treating low predictive entropy as correctness.** Overconfident models can be certain and wrong; check calibration.

## [summary] Key takeaways

- Surprise $= -\log p$; entropy is the expected surprise, $H = -\sum p\log p$.
- 0 for certainty, $\log K$ for uniform; measured in bits or nats.
- Conditional entropy and information gain measure how much a feature reduces uncertainty.
- Entropy underlies cross-entropy loss, perplexity, tree splits, uncertainty estimates and sampling temperature.
