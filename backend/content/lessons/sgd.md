---
slug: sgd
summary: Stochastic and mini-batch gradient descent estimate the gradient from a small random subset of the data at each step. This makes training on millions of examples feasible, adds helpful noise, and is how every neural network is trained.
difficulty: intermediate
minutes: 40
prerequisites: [gradient-descent, expectation-variance]
visualizations: [gradient-descent, optimizers]
next: optimizers
tags: [optimization, sgd, mini-batch, batch size, epochs, stochastic]
practice:
  - q: "A dataset has 50,000 examples and you train with batch size 128 for 10 epochs. How many parameter updates happen?"
    solution: "Steps per epoch = ceil(50,000/128) = 391. Over 10 epochs: 3,910 updates."
  - q: "Explain why the mini-batch gradient is an unbiased estimate of the full gradient, and how its noise depends on batch size."
    solution: "If the batch is sampled uniformly, the expected value of the average per-example gradient equals the full-data average gradient, so it's unbiased. Its variance is about σ²/B, so the noise (standard deviation) falls as 1/√B: 4× the batch halves the noise."
  - q: "Your training loss curve with SGD is very jagged. Name two ways to smooth it, and one reason you might not want to."
    solution: "Increase the batch size or lower the learning rate (or add momentum / plot a moving average). Some noise helps escape sharp minima and saddle points and can improve generalisation, and larger batches cost more memory per step."
interview:
  - q: "Compare batch, stochastic and mini-batch gradient descent."
    a: "Batch GD computes the exact gradient over all data each step: stable but slow per step and impractical for large data. Pure SGD uses one example: very cheap, very noisy updates and poor hardware utilisation. Mini-batch GD (typically 32–4096 examples) balances them: GPU-friendly matrix operations, noise reduced by averaging, and many updates per epoch. 'SGD' in deep learning usually means mini-batch SGD."
  - q: "How should the learning rate change when you increase the batch size?"
    a: "The linear scaling rule: when multiplying the batch size by k, multiply the learning rate by roughly k (for SGD, up to a limit), usually with a warmup phase, because each step averages k times more examples and the gradient noise is lower. For Adam, square-root scaling is often closer. Beyond a 'critical batch size' larger batches stop reducing the number of steps needed, so returns diminish."
quiz:
  - kind: mcq
    prompt: "One epoch means:"
    options: ["One parameter update", "One pass over the entire training set", "One mini-batch", "One validation run"]
    answer: 1
    explanation: "An epoch contains N/B updates."
  - kind: numeric
    prompt: "Dataset of 10,000 examples, batch size 50. How many updates per epoch?"
    answer: 200
    tolerance: 0
    explanation: "10,000 / 50."
  - kind: mcq
    prompt: "Quadrupling the batch size changes the gradient noise (standard deviation) by about:"
    options: ["×4", "×2", "×½", "×¼"]
    answer: 2
    explanation: "Noise ∝ 1/√B."
  - kind: mcq
    prompt: "Why shuffle the data each epoch?"
    options: ["To make batches representative and avoid order effects", "To increase the dataset size", "To remove outliers", "It is required for the loss to be convex"]
    answer: 0
    explanation: "Sorted or grouped data would give biased, correlated batches."
---

## [overview] What is stochastic gradient descent?

Plain (batch) gradient descent computes the gradient of the loss over **the whole dataset** before taking one step. With millions of examples, that's far too slow.

**Stochastic gradient descent (SGD)** estimates the gradient from a small random sample instead:

$$\theta \leftarrow \theta - \eta\,\frac{1}{B}\sum_{i\in\mathcal{B}}\nabla_\theta\,\ell(f(\mathbf{x}_i;\theta), y_i)$$

- $B = 1$: "pure" SGD, one example per step.
- $B = N$: full-batch gradient descent.
- $1 < B < N$ (e.g. 32–1024): **mini-batch** gradient descent, what everyone actually uses.

An **epoch** is one full pass through the data: $\lceil N/B\rceil$ updates.

## [why] Why this matters for AI engineers

- **Every neural network**, from CNNs to LLMs, is trained with mini-batch SGD or an adaptive variant (Adam).
- **Batch size** is one of the most important hyperparameters: it affects speed, memory, stability and generalisation.
- Debugging training — noisy loss curves, out-of-memory errors, divergence — requires knowing how batches, learning rates and epochs interact.
- **Gradient accumulation**, **distributed data parallelism** and the **linear scaling rule** are all mini-batch SGD ideas.

## [intuition] The intuition

To find the average opinion of a country you don't need to ask everyone; a random sample of 1,000 people gives a good estimate quickly. SGD does the same for gradients: a random batch gives an estimate of the downhill direction that is **right on average** but a bit noisy.

Many cheap, slightly wrong steps beat a few expensive, perfect steps. The path zig-zags, but it gets downhill much faster in wall-clock time. The noise even helps: it can shake the parameters out of saddle points and narrow, sharp minima that tend to generalise poorly.

::viz[gradient-descent]

## [technical] How it works

### The algorithm

```
for epoch in range(num_epochs):
    shuffle the training data
    for each mini-batch (X_b, y_b):
        loss = mean loss on the batch
        g = gradient of loss w.r.t. parameters
        params = params - lr * g
```

### Unbiased but noisy

If batches are drawn uniformly, $\mathbb{E}[\mathbf{g}_{\text{batch}}] = \nabla J(\theta)$. The variance is about $\sigma^2/B$, where $\sigma^2$ is the variance of per-example gradients, so the noise standard deviation shrinks like $1/\sqrt{B}$.

### Choosing the batch size

| Small batches (8–64) | Large batches (1k–64k) |
|---|---|
| noisy updates, implicit regularisation | smooth, accurate gradients |
| less memory | high GPU utilisation, fewer steps |
| more updates per epoch | often need LR warmup and scaling |

Use the largest batch that fits in memory and still trains well; use **gradient accumulation** (sum gradients over several micro-batches before stepping) to simulate a larger batch.

### Convergence and learning rate

With a constant learning rate, SGD doesn't settle exactly at the minimum: it bounces around in a noise ball whose size scales with $\eta$. Decaying the learning rate (schedules) shrinks the ball. Theory requires $\sum\eta_t = \infty$ and $\sum\eta_t^2 < \infty$ (e.g. $\eta_t\propto1/t$); practice uses cosine or step decay.

### Practical details

- **Shuffle every epoch**; never feed data sorted by label or time.
- **Drop or handle the last partial batch** consistently.
- **Normalise inputs**: badly scaled features make SGD zig-zag.
- **Data parallelism**: each GPU computes gradients on its own slice of the batch; gradients are averaged (all-reduce), equivalent to one large batch.

## [simple] A simple program to start with

Stochastic gradient descent learns from one example at a time.

```python
import random
random.seed(1)

data = [(1, 2), (2, 4), (3, 6), (4, 8)]     # y is always 2 * x
weight = 0

for step in range(50):
    x, y = random.choice(data)
    error = weight * x - y
    weight = weight - 0.02 * error * x

print("Learned weight:", round(weight, 2))
```

```output
Learned weight: 2.0
```

**What it does:** At each step we pick one random example, see the error and correct the weight a little. It finds the rule "multiply by 2" without looking at all the data each time.

## [example] Worked example

Fit $y = wx$ to three points $(1, 2), (2, 4), (3, 6)$ with squared loss $\frac12(wx - y)^2$, starting at $w = 0$, $\eta = 0.1$, batch size 1.

Per-example gradient: $(wx - y)x$.

1. Example (1, 2): $g = (0 - 2)(1) = -2$ → $w = 0.2$.
2. Example (2, 4): $g = (0.4 - 4)(2) = -7.2$ → $w = 0.92$.
3. Example (3, 6): $g = (2.76 - 6)(3) = -9.72$ → $w = 1.892$.

After one epoch (three updates) $w$ is already near the true value 2. Full-batch GD, with the same learning rate, would have taken just **one** step using the average gradient $-(2 + 8 + 18)/3 = -9.33$, reaching $w = 0.93$.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)
N, d = 20_000, 10
X = rng.normal(size=(N, d))
w_true = rng.normal(size=d)
y = X @ w_true + rng.normal(0, 0.5, N)

def mse(w):
    return np.mean((X @ w - y) ** 2)

def train(batch_size, lr, epochs=3):
    w = np.zeros(d)
    history = []
    for _ in range(epochs):
        order = rng.permutation(N)                   # shuffle each epoch
        for start in range(0, N, batch_size):
            idx = order[start:start + batch_size]
            Xb, yb = X[idx], y[idx]
            grad = 2 * Xb.T @ (Xb @ w - yb) / len(idx)
            w -= lr * grad
            history.append(mse(w)) if len(history) < 5000 else None
    return w, history

for B, lr in [(1, 0.005), (32, 0.05), (1024, 0.2), (N, 0.2)]:
    w, hist = train(B, lr)
    steps = 3 * int(np.ceil(N / B))
    print(f"batch {B:6d}: {steps:6d} updates, final MSE {mse(w):.4f}")

# Gradient noise shrinks like 1/sqrt(B)
w0 = np.zeros(d)
full = 2 * X.T @ (X @ w0 - y) / N
for B in (8, 32, 128, 512):
    errs = []
    for _ in range(300):
        idx = rng.integers(0, N, B)
        g = 2 * X[idx].T @ (X[idx] @ w0 - y[idx]) / B
        errs.append(np.linalg.norm(g - full))
    print(f"B={B:4d}  avg gradient error {np.mean(errs):.3f}")
```

## [mistakes] Common mistakes

- **Not shuffling**, so batches are sorted by class or time and gradients are biased within an epoch.
- **Changing batch size without retuning the learning rate.**
- **Reading single-batch loss values as progress.** Smooth with a moving average or evaluate on a fixed validation set.
- **Forgetting to divide by the number of accumulated micro-batches** when using gradient accumulation.

## [summary] Key takeaways

- SGD uses a random mini-batch to estimate the gradient: unbiased, noisy, and far cheaper per step.
- Batch size trades noise against compute; noise ∝ $1/\sqrt{B}$.
- An epoch is one pass over the data; shuffle each epoch.
- Scale the learning rate with batch size and decay it over training.
