---
slug: probability-fundamentals
summary: Probability is the mathematics of uncertainty. Sample spaces, events, the axioms, the addition and multiplication rules and independence are the language every classifier, language model and evaluation metric is written in.
difficulty: beginner
minutes: 35
prerequisites: []
visualizations: [distributions]
next: conditional-probability
tags: [probability, events, axioms, independence, complement, counting]
practice:
  - q: "A fair die is rolled. What is the probability of getting an even number or a number greater than 4?"
    solution: "A = {2, 4, 6}, B = {5, 6}, A∩B = {6}. P(A∪B) = 3/6 + 2/6 − 1/6 = 4/6 = 2/3."
  - q: "Two fair coins are flipped. What is the probability of at least one head?"
    solution: "Complement: P(no heads) = P(TT) = 1/4. So P(at least one head) = 1 − 1/4 = 3/4."
  - q: "A model independently makes an error on 2% of requests. In 100 requests, what is the probability of at least one error?"
    solution: "P(no errors) = 0.98¹⁰⁰ ≈ 0.1326. P(at least one) ≈ 0.867. Small per-item rates add up quickly at scale."
interview:
  - q: "What does it mean for two events to be independent? Give an ML assumption that relies on it."
    a: "A and B are independent if P(A ∩ B) = P(A)P(B), equivalently P(A|B) = P(A): knowing one tells you nothing about the other. Naive Bayes assumes features are conditionally independent given the class; the i.i.d. assumption says training examples are drawn independently from the same distribution, which is what lets us estimate test error from a held-out set. Violations (time-series leakage, duplicated users across splits) make estimates over-optimistic."
  - q: "Why do language models work with log-probabilities?"
    a: "A sentence's probability is a product of per-token probabilities, which quickly underflows to 0 in floating point. Taking logs turns the product into a sum, keeps numbers in a safe range, and makes the training objective (negative log-likelihood / cross-entropy) additive across tokens and examples."
quiz:
  - kind: mcq
    prompt: "Which value can a probability NOT take?"
    options: ["0", "0.5", "1", "1.2"]
    answer: 3
    explanation: "Probabilities lie in [0, 1]."
  - kind: numeric
    prompt: "P(A) = 0.3. What is P(not A)?"
    answer: 0.7
    tolerance: 0.001
    explanation: "Complement rule: 1 − 0.3."
  - kind: numeric
    prompt: "A and B are independent with P(A) = 0.5 and P(B) = 0.4. What is P(A and B)?"
    answer: 0.2
    tolerance: 0.001
    explanation: "0.5 × 0.4."
  - kind: numeric
    prompt: "P(A) = 0.5, P(B) = 0.4, P(A and B) = 0.2. What is P(A or B)?"
    answer: 0.7
    tolerance: 0.001
    explanation: "0.5 + 0.4 − 0.2."
  - kind: mcq
    prompt: "Mutually exclusive events with non-zero probability are:"
    options: ["Always independent", "Never independent", "Sometimes independent", "The same event"]
    answer: 1
    explanation: "If one happens, the other can't: knowing A changes P(B) to 0."
---

## [overview] What is probability?

**Probability** assigns a number between 0 and 1 to how likely something is: 0 means impossible, 1 means certain.

Core vocabulary:

- **Experiment**: a process with an uncertain result (rolling a die, a user clicking an ad, a model predicting a label).
- **Sample space** $\Omega$: all possible outcomes. For a die, $\{1, 2, 3, 4, 5, 6\}$.
- **Event**: a set of outcomes, e.g. "even number" = $\{2, 4, 6\}$.
- **Probability** $P(A)$: for equally likely outcomes, $\frac{\text{favourable outcomes}}{\text{total outcomes}}$; in general, the long-run frequency or a degree of belief.

## [why] Why this matters for AI engineers

- **Classifiers output probabilities**: $P(\text{spam}\mid\text{email})$.
- **Language models** are probability distributions over the next token.
- **Losses** like cross-entropy are negative log-probabilities.
- **Evaluation** (accuracy, precision, recall, A/B tests, confidence intervals) is probability applied to data.
- **Reliability at scale**: a 1% failure rate per request means thousands of failures per day; probability tells you how to reason about that.

## [intuition] The intuition

Two complementary views:

1. **Frequentist**: probability is the long-run proportion. Flip a fair coin 10,000 times and about half will be heads.
2. **Bayesian**: probability is a degree of belief that you update with evidence. "I'm 70% sure this email is spam."

Both obey the same rules, and ML uses both.

Picture the sample space as a rectangle and events as shapes inside it. The probability of an event is the fraction of the rectangle it covers. Overlaps, unions and complements are then just areas, which makes all the rules below obvious.

::viz[distributions]

## [technical] How it works

### The axioms (Kolmogorov)

1. $P(A) \ge 0$ for any event.
2. $P(\Omega) = 1$.
3. For mutually exclusive events, $P(A\cup B) = P(A) + P(B)$.

Everything else follows from these.

### Key rules

| Rule | Formula |
|---|---|
| Complement | $P(A^c) = 1 - P(A)$ |
| Addition (general) | $P(A\cup B) = P(A) + P(B) - P(A\cap B)$ |
| Multiplication (general) | $P(A\cap B) = P(A)\,P(B\mid A)$ |
| Independence | $P(A\cap B) = P(A)\,P(B)$ |

### Independent vs mutually exclusive

- **Mutually exclusive**: can't happen together ($P(A\cap B) = 0$).
- **Independent**: one happening doesn't change the other's probability.

They're different (and almost opposite) ideas: exclusive events with positive probability are never independent.

### "At least one" problems

Use the complement: $P(\text{at least one}) = 1 - P(\text{none})$. With independent trials each failing with probability $p$, $P(\text{at least one failure in } n) = 1 - (1 - p)^n$.

### Counting

For equally likely outcomes you need counts: $n!$ orderings; $\binom{n}{k} = \frac{n!}{k!(n-k)!}$ ways to choose $k$ items from $n$.

## [simple] A simple program to start with

Probability = the number of ways you want ÷ the number of ways possible.

```python
import random

print("By counting:", round(1 / 6, 3))

random.seed(1)
sixes = 0
for i in range(10000):
    dice = random.randint(1, 6)
    if dice == 6:
        sixes = sixes + 1

print("By rolling 10000 times:", sixes / 10000)
```

```output
By counting: 0.167
By rolling 10000 times: 0.1627
```

**What it does:** A dice has 6 sides and one of them is a six, so the probability is 1/6. When we roll many times, the result comes close to that number.

## [example] Worked example: a monitoring alert

An ML service has two independent components. The retriever fails 1% of the time; the generator fails 2% of the time. A request fails if **either** fails.

1. $P(\text{retriever OK}) = 0.99$, $P(\text{generator OK}) = 0.98$.
2. Independence: $P(\text{both OK}) = 0.99 \times 0.98 = 0.9702$.
3. $P(\text{request fails}) = 1 - 0.9702 = 0.0298$, about 3%.
4. Alternatively, by addition: $0.01 + 0.02 - 0.01\times0.02 = 0.0298$ ✓.
5. Over 10,000 requests/day, expect about 298 failures.

## [python_full] Full program (longer)

```python
import numpy as np
from math import comb

# Exact probabilities for a die
omega = range(1, 7)
A = {x for x in omega if x % 2 == 0}
B = {x for x in omega if x > 4}
P = lambda E: len(E) / 6
print("P(A or B) =", P(A | B), " via formula:", P(A) + P(B) - P(A & B))

# Simulation agrees with the math (frequentist view)
rng = np.random.default_rng(0)
rolls = rng.integers(1, 7, size=100_000)
print("simulated P(A or B):", np.mean((rolls % 2 == 0) | (rolls > 4)).round(4))

# 'At least one' via the complement
p_err, n = 0.02, 100
print("P(at least one error in 100):", round(1 - (1 - p_err) ** n, 4))

# Independent components in series
p_ok = 0.99 * 0.98
print("P(request fails) =", round(1 - p_ok, 4))

# Counting: probability of exactly 3 heads in 5 fair flips
print("P(3 heads in 5) =", comb(5, 3) / 2**5)

# Log-probabilities avoid underflow
token_probs = np.full(500, 0.05)
print("product:", np.prod(token_probs), "  sum of logs:", np.log(token_probs).sum().round(2))
```

## [mistakes] Common mistakes

- **Adding probabilities of overlapping events** without subtracting the intersection.
- **Multiplying probabilities of dependent events** as if they were independent (e.g. failures that share a cause).
- **Confusing mutually exclusive with independent.**
- **Ignoring base rates** when reasoning about rare events (see Bayes' theorem).

## [summary] Key takeaways

- Probabilities live in [0, 1] and follow three axioms.
- Complement, addition and multiplication rules cover most calculations.
- Independence means $P(A\cap B) = P(A)P(B)$; it is not the same as mutual exclusivity.
- Use the complement for "at least one" questions, and log-probabilities to avoid underflow.
