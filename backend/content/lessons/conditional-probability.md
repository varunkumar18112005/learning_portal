---
slug: conditional-probability
summary: Conditional probability measures how likely an event is once you know something else happened. It is the foundation of Bayes' theorem, classifiers that output P(class | input), language models' next-token predictions and precision/recall.
difficulty: beginner
minutes: 35
prerequisites: [probability-fundamentals]
visualizations: [bayes]
next: bayes-theorem
tags: [probability, conditional probability, chain rule, independence, total probability]
practice:
  - q: "In a class, 60% study maths, 30% study both maths and physics. Given a student studies maths, what is the probability they also study physics?"
    solution: "P(Physics | Maths) = P(both)/P(Maths) = 0.30/0.60 = 0.5."
  - q: "A spam filter sees that 20% of email is spam. 'Free' appears in 50% of spam and 5% of non-spam. What fraction of all email contains 'free'?"
    solution: "Total probability: 0.2·0.5 + 0.8·0.05 = 0.10 + 0.04 = 0.14."
  - q: "Using the chain rule, write P(w1, w2, w3) for a 3-word sentence, and compute it if P(w1) = 0.1, P(w2|w1) = 0.3, P(w3|w1,w2) = 0.5."
    solution: "P(w1, w2, w3) = P(w1)·P(w2|w1)·P(w3|w1,w2) = 0.1·0.3·0.5 = 0.015. This factorisation is exactly how autoregressive language models score text."
interview:
  - q: "How does conditional probability relate to how a GPT-style model generates text?"
    a: "An autoregressive LM factorises the probability of a sequence with the chain rule: P(x₁…x_T) = Π_t P(x_t | x_<t). The network outputs the conditional distribution over the next token given all previous tokens; generation samples (or picks) from that conditional, appends the token and repeats. Training minimises the negative log of these conditionals (cross-entropy)."
  - q: "Express precision and recall as conditional probabilities."
    a: "Precision = P(actually positive | predicted positive). Recall = P(predicted positive | actually positive). They condition on different events, which is why one can be high while the other is low, and why the base rate of positives strongly affects precision."
quiz:
  - kind: mcq
    prompt: "P(A | B) is defined as:"
    options: ["P(A)P(B)", "P(A ∩ B)/P(B)", "P(B ∩ A)/P(A)", "P(A) + P(B)"]
    answer: 1
    explanation: "Restrict the world to B, then ask how much of it is also A."
  - kind: numeric
    prompt: "P(A ∩ B) = 0.12, P(B) = 0.4. What is P(A | B)?"
    answer: 0.3
    tolerance: 0.001
    explanation: "0.12/0.4."
  - kind: mcq
    prompt: "If A and B are independent, P(A | B) equals:"
    options: ["P(B)", "P(A)", "0", "1"]
    answer: 1
    explanation: "Knowing B doesn't change A's probability."
  - kind: mcq
    prompt: "Recall is:"
    options: ["P(predicted + | actual +)", "P(actual + | predicted +)", "P(actual +)", "P(predicted +)"]
    answer: 0
    explanation: "Of the true positives, how many did we catch?"
  - kind: mcq
    prompt: "In general, P(A | B) and P(B | A) are:"
    options: ["Always equal", "Usually different", "Always sum to 1", "Always 0"]
    answer: 1
    explanation: "Confusing them is the 'prosecutor's fallacy'; Bayes' theorem relates them."
---

## [overview] What is conditional probability?

The **conditional probability** of A given B is the probability that A happens **when you already know B happened**:

$$P(A\mid B) = \frac{P(A\cap B)}{P(B)}, \qquad P(B) > 0$$

Knowing B shrinks the world you're considering down to just the outcomes in B. Within that smaller world, you ask what fraction also belongs to A.

## [why] Why this matters for AI engineers

- **Classifiers** estimate $P(y\mid\mathbf{x})$: the probability of a label given the input features.
- **Language models** predict $P(\text{next token}\mid\text{previous tokens})$.
- **Bayes' theorem**, the basis of Naive Bayes, Bayesian inference and diagnostic reasoning, is built from conditional probabilities.
- **Metrics**: precision is $P(\text{actual}+\mid\text{pred}+)$; recall is $P(\text{pred}+\mid\text{actual}+)$.
- **Fairness and segmentation**: model accuracy *given* a user group can differ from overall accuracy.

## [intuition] The intuition

Out of 100 people, 30 wear glasses and 12 people both wear glasses and like coffee. Pick someone **wearing glasses**: what's the chance they like coffee? You only look at the 30 glasses-wearers, and 12 of them like coffee, so $12/30 = 0.4$.

You didn't use the people without glasses at all. Conditioning is zooming in on the part of the population that matches what you know.

A key warning: $P(\text{coffee}\mid\text{glasses})$ is not $P(\text{glasses}\mid\text{coffee})$. If 60 people like coffee, the second one is $12/60 = 0.2$.

::viz[bayes]

The natural-frequency view in this simulation shows conditioning visually: you restrict attention to one group and count within it.

## [technical] How it works

### Multiplication rule and chain rule

Rearranging the definition: $P(A\cap B) = P(B)\,P(A\mid B) = P(A)\,P(B\mid A)$.

For many events, the **chain rule of probability**:

$$P(A_1, A_2, \dots, A_n) = P(A_1)\,P(A_2\mid A_1)\,P(A_3\mid A_1, A_2)\cdots P(A_n\mid A_1, \dots, A_{n-1})$$

This is exactly how autoregressive language models score a sentence.

### Law of total probability

If $B_1, \dots, B_k$ split the sample space into non-overlapping pieces:

$$P(A) = \sum_i P(A\mid B_i)\,P(B_i)$$

"Average the conditional probabilities, weighted by how common each case is."

### Independence, restated

A and B are independent ⇔ $P(A\mid B) = P(A)$. **Conditional independence**: $P(A\cap B\mid C) = P(A\mid C)\,P(B\mid C)$. Naive Bayes assumes the features are conditionally independent given the class.

### Simpson's paradox

A trend can reverse when you condition on a third variable. A model can be better than another in every user segment yet worse overall if the segments have different sizes. Always check conditional metrics, not just aggregates.

## [simple] A simple program to start with

A conditional probability looks at only part of the data: "given that this is true, how likely is that?"

```python
days = [
    ("cloudy", "rain"), ("cloudy", "rain"), ("cloudy", "dry"),
    ("sunny", "dry"), ("sunny", "dry"), ("sunny", "dry"),
]

cloudy_days = [day for day in days if day[0] == "cloudy"]
rainy = [day for day in cloudy_days if day[1] == "rain"]

print("Cloudy days:", len(cloudy_days))
print("Rain on those days:", len(rainy))
print("Chance of rain if cloudy:", round(len(rainy) / len(cloudy_days), 2))
```

```output
Cloudy days: 3
Rain on those days: 2
Chance of rain if cloudy: 0.67
```

**What it does:** First keep only the cloudy days. Then count the rain in those days only: 2 out of 3.

## [example] Worked example: a contingency table

A classifier evaluated on 1,000 emails:

| | Predicted spam | Predicted ham | Total |
|---|---|---|---|
| Actually spam | 160 | 40 | 200 |
| Actually ham | 30 | 770 | 800 |
| Total | 190 | 810 | 1000 |

- $P(\text{spam}) = 200/1000 = 0.2$.
- **Recall** $= P(\text{pred spam}\mid\text{spam}) = 160/200 = 0.80$.
- **Precision** $= P(\text{spam}\mid\text{pred spam}) = 160/190 \approx 0.842$.
- **False-positive rate** $= P(\text{pred spam}\mid\text{ham}) = 30/800 = 0.0375$.
- Total probability check: $P(\text{pred spam}) = 0.8\times0.2 + 0.0375\times0.8 = 0.16 + 0.03 = 0.19$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np

# Conditional probabilities from a confusion table
tp, fn, fp, tn = 160, 40, 30, 770
n = tp + fn + fp + tn
print("P(spam)              =", (tp + fn) / n)
print("recall    P(pred+|+) =", tp / (tp + fn))
print("precision P(+|pred+) =", round(tp / (tp + fp), 4))
print("FPR       P(pred+|-) =", fp / (fp + tn))

# Law of total probability: how often does 'free' appear?
p_spam = 0.2
p_free_given_spam, p_free_given_ham = 0.5, 0.05
p_free = p_free_given_spam * p_spam + p_free_given_ham * (1 - p_spam)
print("P(free) =", p_free)

# Estimating P(A|B) by simulation: two dice, P(sum = 8 | first die is even)
rng = np.random.default_rng(0)
d1, d2 = rng.integers(1, 7, 200_000), rng.integers(1, 7, 200_000)
given = d1 % 2 == 0
print("P(sum=8 | first even) ~", np.mean((d1 + d2 == 8)[given]).round(4), " exact:", round(3 / 18, 4))

# Chain rule: probability of a token sequence
cond = [0.1, 0.3, 0.5]
print("P(sentence) =", np.prod(cond), " log-prob =", np.log(cond).sum().round(4))

# Simpson's paradox: model A wins in each segment but loses overall
segments = {"easy": {"A": (90, 100), "B": (850, 1000)}, "hard": {"A": (300, 1000), "B": (25, 100)}}
for s, r in segments.items():
    print(s, {m: round(c / t, 3) for m, (c, t) in r.items()})
for m in "AB":
    c = sum(segments[s][m][0] for s in segments)
    t = sum(segments[s][m][1] for s in segments)
    print("overall", m, round(c / t, 3))
```

## [mistakes] Common mistakes

- **Swapping the condition**: $P(A\mid B) \ne P(B\mid A)$. Precision and recall are not interchangeable.
- **Forgetting to renormalise** after conditioning (dividing by $P(B)$).
- **Trusting aggregate metrics** when segments behave differently (Simpson's paradox).
- **Assuming conditional independence** (as Naive Bayes does) and then trusting its probabilities as well calibrated.

## [summary] Key takeaways

- $P(A\mid B) = P(A\cap B)/P(B)$: restrict to B, then measure A.
- Chain rule: joint probability = product of conditionals; this is how language models score text.
- Law of total probability: average conditionals weighted by case frequencies.
- Precision and recall are conditional probabilities with different conditions.
