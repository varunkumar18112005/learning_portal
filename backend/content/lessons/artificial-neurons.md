---
slug: artificial-neurons
summary: An artificial neuron computes a weighted sum of its inputs plus a bias and passes it through an activation. Learn the biological inspiration, the perceptron and its learning rule, the geometry of the decision boundary, the convergence theorem, why a single perceptron can't learn XOR, and how combining neurons solves it.
difficulty: beginner
minutes: 35
prerequisites: [neural-networks-intro, dot-product]
visualizations: [neural-network, logistic-regression]
next: activation-functions
tags: [artificial neuron, perceptron, perceptron learning rule, linear separability, xor, decision boundary, bias]
practice:
  - q: "A perceptron has w = (2, −1), b = −1 and a step activation (output 1 if z ≥ 0). What does it output for x = (1, 0), (0, 1), (1, 1)?"
    solution: "z = 2x₁ − x₂ − 1. (1,0): 2 − 0 − 1 = 1 ≥ 0 → 1. (0,1): 0 − 1 − 1 = −2 → 0. (1,1): 2 − 1 − 1 = 0 ≥ 0 → 1."
  - q: "A perceptron starts at w = (0, 0), b = 0, learning rate 1, step output 1 when z ≥ 0. Process x = (1, 2) with label 1, then x = (2, 1) with label 0. What are w and b afterwards?"
    solution: "For x = (1,2): z = 0 → ŷ = 1 = y, no update. For x = (2,1): z = 0 → ŷ = 1 but y = 0, error y − ŷ = −1: w ← w + (−1)·x = (−2, −1), b ← b − 1 = −1."
  - q: "Design weights for a perceptron computing logical AND of two binary inputs."
    solution: "w = (1, 1), b = −1.5: z = x₁ + x₂ − 1.5 ≥ 0 only when both inputs are 1 (z = 0.5); otherwise z ≤ −0.5. (OR: b = −0.5.)"
interview:
  - q: "Why can't a single perceptron learn XOR, and how did this affect AI history?"
    a: "A perceptron's decision boundary is a single hyperplane (a line in 2-D), so it can only separate linearly separable classes. XOR's positive points (0,1) and (1,0) and negative points (0,0) and (1,1) lie on opposite diagonals; no line separates them. Minsky and Papert's 1969 book highlighted such limits, contributing to reduced neural-network funding (the first 'AI winter'). Multi-layer networks solve XOR — a hidden layer computes, e.g., OR and NAND, and the output ANDs them — but training them needed backpropagation, popularised in 1986."
  - q: "How does a perceptron relate to logistic regression and modern neurons?"
    a: "All compute z = w·x + b. The perceptron applies a hard step and learns with the perceptron rule, which only updates on mistakes and converges only for separable data. Logistic regression replaces the step with a sigmoid and minimises cross-entropy, giving probabilities and a unique solution even for non-separable data. Modern neurons use differentiable activations (ReLU, GELU) so networks of them can be trained end to end with gradient descent and backpropagation."
quiz:
  - kind: mcq
    prompt: "A perceptron's decision boundary is:"
    options: ["A circle", "A hyperplane w·x + b = 0", "Any curve", "A tree"]
    answer: 1
    explanation: "Linear classifier."
  - kind: mcq
    prompt: "The perceptron learning rule updates weights:"
    options: ["On every example", "Only when an example is misclassified", "Randomly", "Never"]
    answer: 1
    explanation: "w ← w + η(y − ŷ)x."
  - kind: mcq
    prompt: "The perceptron convergence theorem guarantees convergence if:"
    options: ["The learning rate is small", "The data are linearly separable", "There are two features", "The data are normalised"]
    answer: 1
    explanation: "Otherwise it cycles forever."
  - kind: numeric
    prompt: "Neuron with w = (0.5, 0.5), b = −0.2, ReLU activation, x = (1, −1). Output?"
    answer: 0
    tolerance: 0
    explanation: "z = 0.5 − 0.5 − 0.2 = −0.2 → ReLU 0."
---

## [overview] What is an artificial neuron?

An **artificial neuron** computes

$$z = \sum_{i} w_i x_i + b = w^\top x + b, \qquad a = \phi(z)$$

- **Inputs** $x_i$, **weights** $w_i$ (importance and sign of each input), **bias** $b$ (shifts the threshold).
- **Activation** $\phi$: step (perceptron), sigmoid, tanh, ReLU, GELU.

The **perceptron** (Rosenblatt, 1958) uses a step activation: output 1 if $z \ge 0$, else 0. It's a **linear binary classifier**, trained by the perceptron learning rule.

Biological inspiration: dendrites (inputs), synaptic strengths (weights), cell body summation, firing threshold (activation), axon (output). Real neurons are far more complex — artificial neurons are a loose mathematical abstraction.

## [why] Why this matters for AI engineers

- Every layer of every network — including the billions of parameters in an LLM — is built from this operation: weighted sum + bias + nonlinearity.
- The perceptron's limitation (linear separability) is the clearest demonstration of **why depth and nonlinearity matter**.
- Understanding weights as "feature importance and direction" and the bias as "threshold" makes networks less mysterious.

## [intuition] The intuition

A neuron is a voter weighing evidence: "Is this email spam?" Each input (contains "free", unknown sender, many links) gets a weight saying how strongly it argues for spam; the bias is the voter's default scepticism. If the weighted evidence exceeds the threshold, the neuron "fires". One voter can only draw one straight dividing line; a committee of voters arranged in layers can carve out complex regions.

## [technical] How it works

### Geometry

The boundary $w^\top x + b = 0$ is a hyperplane; $w$ is perpendicular to it, $|b| / \lVert w \rVert$ is its distance from the origin, and $z / \lVert w \rVert$ is a point's signed distance.

### Perceptron learning rule

For each example $(x, y)$ with prediction $\hat{y}$:

$$w \leftarrow w + \eta\,(y - \hat{y})\,x, \qquad b \leftarrow b + \eta\,(y - \hat{y})$$

Correct predictions cause no update; mistakes push the boundary toward classifying that example correctly.

**Convergence theorem**: if the data are linearly separable with margin $\gamma$ and $\lVert x \rVert \le R$, the perceptron makes at most $(R/\gamma)^2$ mistakes. If not separable, it never converges (use averaging or switch to logistic regression).

### Logic gates

| Gate | w | b |
|---|---|---|
| AND | (1, 1) | −1.5 |
| OR | (1, 1) | −0.5 |
| NOT (one input) | (−1) | 0.5 |
| NAND | (−1, −1) | 1.5 |

### XOR and multi-layer networks

XOR isn't linearly separable. But $\text{XOR}(x_1, x_2) = \text{AND}(\text{OR}(x_1, x_2), \text{NAND}(x_1, x_2))$: a hidden layer of two neurons + one output neuron solves it. Hidden layers transform the input space so that classes become linearly separable.

### From perceptron to modern neurons

Replacing the step with differentiable activations (sigmoid, ReLU) allows gradient-based learning of multi-layer networks with backpropagation.

## [simple] A simple program to start with

One neuron can make a simple decision.

```python
def go_outside(is_sunny, has_homework):
    score = 2 * is_sunny - 3 * has_homework
    if score > 0:
        return "go outside"
    return "stay at home"

print(go_outside(is_sunny=1, has_homework=0))
print(go_outside(is_sunny=1, has_homework=1))
```

```output
go outside
stay at home
```

**What it does:** 2 and -3 are the **weights**: they show how much each input matters. Sun pushes the score up and homework pushes it down.

## [example] Worked example: training a perceptron for OR

Data: (0,0)→0, (0,1)→1, (1,0)→1, (1,1)→1. Start $w = (0, 0)$, $b = 0$, η = 1, step output 1 if $z \ge 0$.

Epoch 1:
- (0,0): z = 0 → ŷ = 1, y = 0 → error −1: w = (0, 0), b = −1.
- (0,1): z = −1 → ŷ = 0, y = 1 → +1: w = (0, 1), b = 0.
- (1,0): z = 0 → ŷ = 1 ✓.
- (1,1): z = 1 → ✓.

Epoch 2:
- (0,0): z = 0 → ŷ = 1 ✗ → w = (0, 1), b = −1.
- (0,1): z = 0 → ✓. (1,0): z = −1 → ŷ = 0 ✗ → w = (1, 1), b = 0.
- (1,1): ✓.

Epoch 3: (0,0): z = 0 → ✗ → b = −1. Then (0,1): z = 0 ✓, (1,0): z = 0 ✓, (1,1): z = 1 ✓.
Epoch 4: all correct → converged with w = (1, 1), b = −1.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_blobs
from sklearn.linear_model import Perceptron

def step(z):
    return (z >= 0).astype(int)

# A single neuron with different activations
x = np.array([1.0, -1.0])
w = np.array([0.5, 0.5])
b = -0.2
z = w @ x + b
print(f"z = {z:.2f}: step {int(z >= 0)}, sigmoid {1 / (1 + np.exp(-z)):.3f}, tanh {np.tanh(z):.3f}, ReLU {max(0.0, z):.1f}")

# Perceptron learning rule from scratch (the worked example: OR)
def train_perceptron(X, y, epochs=10, lr=1.0, verbose=False):
    w, b = np.zeros(X.shape[1]), 0.0
    for epoch in range(1, epochs + 1):
        mistakes = 0
        for xi, yi in zip(X, y):
            err = yi - int(w @ xi + b >= 0)
            if err:
                w, b, mistakes = w + lr * err * xi, b + lr * err, mistakes + 1
        if verbose:
            print(f"  epoch {epoch}: w={w}, b={b}, mistakes={mistakes}")
        if mistakes == 0:
            return w, b, epoch
    return w, b, None

X_gate = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
print("\ntraining OR:")
w_or, b_or, ep = train_perceptron(X_gate, np.array([0, 1, 1, 1]), verbose=True)
print("OR outputs:", step(X_gate @ w_or + b_or), "converged after epoch", ep)
w_and, b_and, ep = train_perceptron(X_gate, np.array([0, 0, 0, 1]))
print("AND outputs:", step(X_gate @ w_and + b_and), "converged after epoch", ep)
w_x, b_x, ep = train_perceptron(X_gate, np.array([0, 1, 1, 0]), epochs=100)
print("XOR outputs:", step(X_gate @ w_x + b_x), "(target [0 1 1 0]); converged:", ep, "-> a single perceptron cannot learn XOR")

# XOR with two layers of hand-set neurons: XOR = AND(OR, NAND)
h_or = step(X_gate @ np.array([1, 1]) - 0.5)
h_nand = step(X_gate @ np.array([-1, -1]) + 1.5)
xor = step(np.column_stack([h_or, h_nand]) @ np.array([1, 1]) - 1.5)
print("two-layer XOR:", xor, "hidden layer turns", X_gate.tolist(), "into", np.column_stack([h_or, h_nand]).tolist())

# Convergence on separable data and the mistake bound (R / gamma)^2
Xs, ys = make_blobs(n_samples=200, centers=[[-2, -2], [2, 2]], cluster_std=0.8, random_state=0)
w_s, b_s, ep = train_perceptron(Xs, ys, epochs=100)
print(f"\nseparable blobs: converged after {ep} epochs, training accuracy {np.mean(step(Xs @ w_s + b_s) == ys):.2f}")
print("geometry: boundary normal", (w_s / np.linalg.norm(w_s)).round(2), "distance from origin", round(abs(b_s) / np.linalg.norm(w_s), 3))
sk = Perceptron(random_state=0).fit(Xs, ys)
print("sklearn Perceptron accuracy:", sk.score(Xs, ys))
```

## [mistakes] Common mistakes

- **Forgetting the bias**, forcing the boundary through the origin.
- **Expecting a perceptron to converge on non-separable data** (it oscillates forever).
- **Over-reading the biological analogy** — artificial neurons are simple math.
- **Unscaled inputs**, which make some weights dominate and slow learning.
- **Using step activations in multi-layer networks** — they have zero gradient almost everywhere.

## [summary] Key takeaways

- A neuron computes $\phi(w^\top x + b)$: weighted evidence, a threshold, and an activation.
- The perceptron is a linear classifier trained by updating on mistakes; it converges only on linearly separable data.
- A single neuron can't solve XOR; a hidden layer can, by transforming the input space.
- Differentiable activations allow multi-layer networks to be trained with backpropagation.
