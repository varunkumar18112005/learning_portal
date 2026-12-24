---
slug: cross-entropy
summary: Cross-entropy measures how well a predicted distribution matches the true one. It is the standard classification loss and the training objective of every language model; understanding it explains log-loss, perplexity, label smoothing and numerically stable implementations.
difficulty: intermediate
minutes: 35
prerequisites: [entropy, mle]
visualizations: [entropy, logistic-regression]
next: kl-divergence
tags: [information theory, cross-entropy, log loss, softmax, perplexity, label smoothing]
practice:
  - q: "True class is 2 (of 3). The model predicts [0.2, 0.7, 0.1]. Compute the cross-entropy loss in nats."
    solution: "With a one-hot target only the true class's term survives: −ln(0.7) ≈ 0.357 nats."
  - q: "A language model's average cross-entropy on a test set is 2.3 nats per token. What is its perplexity?"
    solution: "PPL = e^2.3 ≈ 9.97, so about 10: the model is as uncertain as choosing uniformly among ~10 tokens."
  - q: "Why is computing log(softmax(z)) directly numerically risky, and what do libraries do instead?"
    solution: "exp(z) can overflow for large logits and softmax outputs can underflow to 0, giving log(0) = −∞. Libraries use the log-sum-exp trick: log softmax(z)_k = z_k − m − log Σ exp(z_j − m) with m = max(z), and fuse it into a single 'cross-entropy from logits' function."
interview:
  - q: "What is the relationship between cross-entropy, entropy and KL divergence?"
    a: "H(p, q) = H(p) + KL(p‖q). Cross-entropy is the average number of bits needed to encode samples from p using a code optimised for q. Since H(p) of the data is fixed, minimising cross-entropy over the model q is the same as minimising KL(p‖q), and the same as maximum likelihood."
  - q: "What is label smoothing and why does it help?"
    a: "Instead of one-hot targets, use (1 − ε) for the true class and ε/K spread over all classes. Pure one-hot cross-entropy keeps pushing the true-class logit toward infinity, encouraging overconfidence. Smoothing caps the optimal logit gap, improving calibration and often generalisation; it's standard in image classification and machine translation (ε ≈ 0.1)."
quiz:
  - kind: numeric
    prompt: "One-hot target, predicted probability for the true class = 0.25. Cross-entropy in bits?"
    answer: 2
    tolerance: 0
    explanation: "−log₂ 0.25 = 2."
  - kind: mcq
    prompt: "Cross-entropy H(p, q) is minimised over q when:"
    options: ["q is uniform", "q = p", "q is one-hot", "q = 1 − p"]
    answer: 1
    explanation: "Then KL(p‖q) = 0 and H(p, q) = H(p)."
  - kind: mcq
    prompt: "Binary cross-entropy is the negative log-likelihood of which distribution?"
    options: ["Gaussian", "Bernoulli", "Poisson", "Uniform"]
    answer: 1
    explanation: "For a sigmoid output."
  - kind: numeric
    prompt: "Average cross-entropy is ln(50) nats per token. What's the perplexity?"
    answer: 50
    tolerance: 0.01
    explanation: "e^ln(50)."
---

## [overview] What is cross-entropy?

**Cross-entropy** compares a **true** distribution $p$ with a **predicted** distribution $q$:

$$H(p, q) = -\sum_x p(x)\log q(x)$$

It's the average surprise you experience when the world follows $p$ but you believe $q$.

For classification with a one-hot label (true class $c$), all terms but one vanish:

$$\ell = -\log q(c)$$

the negative log of the probability the model gave to the correct answer. This is also called **log loss** or **negative log-likelihood**.

**Binary** version (label $y\in\{0, 1\}$, predicted $\hat p$):

$$\ell = -\big[y\log\hat p + (1 - y)\log(1 - \hat p)\big]$$

## [why] Why this matters for AI engineers

- It's **the** loss for classifiers (logistic regression, CNNs, BERT heads) and the **pre-training and fine-tuning objective of every LLM** (next-token cross-entropy).
- **Perplexity** = $\exp(\text{average cross-entropy})$ is how language models are compared.
- Knowing its behaviour explains **overconfidence**, **label smoothing**, **class weighting**, and **why you pass logits, not probabilities**, to loss functions.
- **Knowledge distillation** trains a student with cross-entropy against a teacher's soft probabilities.

## [intuition] The intuition

Imagine a weather forecaster. Each day you score them by how much probability they gave to what actually happened. Saying "90% rain" on a rainy day costs little ($-\log0.9\approx0.1$). Saying "1% rain" on a rainy day costs a lot ($-\log0.01\approx4.6$). Saying "0% rain" on a rainy day costs **infinity**.

So cross-entropy rewards being both **right** and **honestly confident**: hedging costs a little; confident mistakes are catastrophic.

::viz[entropy]

## [technical] How it works

### Decomposition

$$H(p, q) = H(p) + \text{KL}(p\,\|\,q)$$

$H(p)$ is fixed by the data, so minimising cross-entropy = minimising KL divergence = maximum likelihood.

### Softmax + cross-entropy

Logits $\mathbf{z}$, probabilities $q = \text{softmax}(\mathbf{z})$. Then

$$\ell = -z_c + \log\sum_j e^{z_j}, \qquad \frac{\partial\ell}{\partial z_k} = q_k - p_k$$

A clean gradient: predicted minus target. This is why frameworks provide a fused "cross-entropy from logits" function.

### Numerical stability: log-sum-exp

$$\log\sum_j e^{z_j} = m + \log\sum_j e^{z_j - m}, \quad m = \max_j z_j$$

prevents overflow. Never compute `log(softmax(z))` in two separate steps with raw floats.

### Variants

- **Weighted cross-entropy**: multiply each class's loss by a weight (class imbalance).
- **Label smoothing**: target $p = (1 - \epsilon)\,\text{onehot} + \epsilon/K$.
- **Soft targets / distillation**: $p$ is a teacher's (temperature-softened) distribution.
- **Focal loss**: $-(1 - q_c)^\gamma\log q_c$, down-weights easy examples.
- **Sequence cross-entropy** (LLMs): average $-\log q(\text{token}_t\mid\text{tokens}_{<t})$ over all positions, usually masking padding and (for instruction tuning) prompt tokens.

### Perplexity

$$\text{PPL} = \exp\!\left(-\frac1N\sum_{t=1}^N\log q(w_t\mid w_{<t})\right)$$

## [simple] A simple program to start with

Cross-entropy checks how much chance the model gave to the **correct** answer.

```python
import math

def cross_entropy(chance_of_correct_answer):
    return round(-math.log(chance_of_correct_answer), 2)

print("Sure and right (0.95):", cross_entropy(0.95))
print("Not sure (0.50):", cross_entropy(0.50))
print("Sure and wrong (0.05):", cross_entropy(0.05))
```

```output
Sure and right (0.95): 0.05
Not sure (0.50): 0.69
Sure and wrong (0.05): 3.0
```

**What it does:** The loss is small when the model is sure and right. It is very big when the model is sure and wrong.

## [example] Worked example

Three-class problem, true class B.

| Prediction $(q_A, q_B, q_C)$ | Loss $-\ln q_B$ |
|---|---|
| (0.1, 0.8, 0.1) | 0.223 |
| (0.3, 0.4, 0.3) | 0.916 |
| (0.6, 0.3, 0.1) | 1.204 |
| (0.98, 0.01, 0.01) | 4.605 |

Gradient w.r.t. logits for the first row: $q - p = (0.1, -0.2, 0.1)$: raise B's logit, lower the others.

With label smoothing $\epsilon = 0.1$, the target becomes $(0.033, 0.933, 0.033)$, so even a perfect-looking prediction of $(0, 1, 0)$ has a non-zero loss, discouraging infinite logits.

## [python_full] Full program (longer)

```python
import numpy as np

def log_softmax(z):
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))

def cross_entropy_from_logits(z, labels):
    return -log_softmax(z)[np.arange(len(labels)), labels].mean()

# Loss for different predictions of the true class B (index 1)
for q in ([0.1, 0.8, 0.1], [0.3, 0.4, 0.3], [0.6, 0.3, 0.1], [0.98, 0.01, 0.01]):
    print(q, "->", round(-np.log(q[1]), 3))

# Stable vs naive computation with huge logits
z = np.array([[1000.0, 0.0, -1000.0]])
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    naive = -np.log((np.exp(z) / np.exp(z).sum())[0, 1])
print("naive:", naive, " stable:", round(cross_entropy_from_logits(z, np.array([1])), 3))

# Gradient = softmax - onehot (check numerically)
z = np.array([[0.5, 2.0, -1.0]])
y = np.array([1])
q = np.exp(log_softmax(z))
num = np.array([(cross_entropy_from_logits(z + 1e-5 * np.eye(3)[k], y) - cross_entropy_from_logits(z - 1e-5 * np.eye(3)[k], y)) / 2e-5 for k in range(3)])
print("analytic grad:", (q - np.eye(3)[y]).round(4), " numeric:", num.round(4))

# H(p, q) = H(p) + KL(p || q)
p = np.array([0.5, 0.3, 0.2])
qd = np.array([0.4, 0.4, 0.2])
H = -(p * np.log(p)).sum()
CE = -(p * np.log(qd)).sum()
KL = (p * np.log(p / qd)).sum()
print(f"H={H:.4f}  CE={CE:.4f}  H+KL={H + KL:.4f}")

# Perplexity of a toy language model
token_probs = np.array([0.2, 0.05, 0.5, 0.1, 0.3])
print("perplexity:", round(np.exp(-np.log(token_probs).mean()), 2))
```

## [mistakes] Common mistakes

- **Passing probabilities to a loss that expects logits** (PyTorch `CrossEntropyLoss`, `BCEWithLogitsLoss`), or applying softmax twice.
- **Computing log of a probability that can be exactly 0.** Use stable fused functions or clip.
- **Comparing perplexities across tokenizers.** Different vocabularies make numbers incomparable.
- **Including padding tokens in the average loss** for sequences.
- **Treating low loss as calibrated probabilities** when class weights or label smoothing were used.

## [summary] Key takeaways

- $H(p, q) = -\sum p\log q$; with one-hot labels it's $-\log$(probability of the true class).
- Minimising cross-entropy = minimising KL = maximum likelihood.
- Softmax + cross-entropy has gradient $q - p$; compute it from logits with log-sum-exp.
- It's the LLM training objective; perplexity is its exponential.
