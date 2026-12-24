---
slug: batch-normalization
summary: Batch normalisation standardises each feature using mini-batch statistics, then rescales it with learnable parameters, making deep networks train faster and more stably. Learn the forward computation, training vs inference behaviour (running statistics), where to place it, its regularising effect and pitfalls, and alternatives — layer norm, group norm and RMSNorm — used in transformers.
difficulty: intermediate
minutes: 40
prerequisites: [feedforward-networks, weight-initialization, feature-scaling]
visualizations: [neural-network]
next: dropout
tags: [batch normalization, layer normalization, rmsnorm, group norm, internal covariate shift, running mean, training stability]
practice:
  - q: "A mini-batch has values 2, 4, 6, 8 for one feature. Compute the batch-norm output with γ = 2, β = 1, ε ≈ 0."
    solution: "Mean = 5, variance = ((−3)² + (−1)² + 1² + 3²)/4 = 20/4 = 5, std = 2.236. Normalised: −1.342, −0.447, 0.447, 1.342. Output γ·x̂ + β: −1.683, 0.106, 1.894, 3.683."
  - q: "Your model's validation accuracy is terrible but training accuracy is good, and you notice you forgot model.eval(). Why does it matter for batch norm?"
    solution: "In training mode batch norm normalises with the current batch's statistics and updates running averages; in eval mode it uses the stored running mean/variance. Evaluating in train mode makes predictions depend on the batch composition (and corrupts running stats). With small or unrepresentative eval batches this hurts accuracy badly. Call model.eval() for evaluation and inference."
  - q: "Why do transformers use layer normalisation instead of batch normalisation?"
    solution: "Batch norm depends on batch statistics, which are noisy with small batches, awkward for variable-length padded sequences, and couple examples together; it also behaves differently in training and inference. Layer norm normalises across features within each token independently — no batch dependence, identical at training and inference, works for any batch size and sequence length, including autoregressive generation one token at a time."
interview:
  - q: "Explain batch normalisation and why it helps."
    a: "For each feature (channel), BN computes the mini-batch mean and variance, normalises activations to zero mean and unit variance, then applies a learnable scale γ and shift β so the network can recover any needed distribution. At inference it uses running averages of the statistics. Benefits: allows higher learning rates and faster convergence, reduces sensitivity to initialisation, smooths the loss landscape (better-conditioned optimisation), and adds mild regularisation through batch noise. The original 'internal covariate shift' explanation is debated; the smoother optimisation landscape is the more accepted reason."
  - q: "What is RMSNorm and why is it used in LLMs?"
    a: "RMSNorm normalises by the root-mean-square of the features, x / sqrt(mean(x²) + ε) · g, without subtracting the mean or adding a bias. It's cheaper than LayerNorm and works as well in practice, so it's used in LLaMA, T5 and many recent LLMs, usually in the 'pre-norm' position (before attention and MLP sublayers), which stabilises training of deep transformers compared with post-norm."
quiz:
  - kind: mcq
    prompt: "At inference time, batch norm uses:"
    options: ["The current batch statistics", "Running averages of mean and variance collected during training", "No normalisation", "Random statistics"]
    answer: 1
    explanation: "So predictions don't depend on other examples in the batch."
  - kind: mcq
    prompt: "The learnable parameters of batch norm are:"
    options: ["Mean and variance", "Scale γ and shift β", "Weights of the next layer", "None"]
    answer: 1
    explanation: "Running stats are buffers, not learned by gradients."
  - kind: mcq
    prompt: "Layer normalisation normalises over:"
    options: ["The batch dimension", "The features of each individual example/token", "Time steps only", "Channels across the batch"]
    answer: 1
    explanation: "Independent of batch size."
  - kind: numeric
    prompt: "Batch values 1, 3 for a feature. Normalised value of 3 (ε ≈ 0)?"
    answer: 1
    tolerance: 0.001
    explanation: "Mean 2, std 1."
---

## [overview] What is batch normalisation?

**Batch normalisation (BN)** normalises each feature over the mini-batch, then applies a learnable affine transform:

$$\mu_B = \frac{1}{m}\sum_i x_i, \quad \sigma_B^2 = \frac{1}{m}\sum_i (x_i - \mu_B)^2, \quad \hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \varepsilon}}, \quad y_i = \gamma \hat{x}_i + \beta$$

- For dense layers: statistics per feature over the batch. For CNNs (`BatchNorm2d`): per channel over batch × height × width.
- **Training**: use batch statistics; update **running mean/variance** (exponential moving average, momentum ≈ 0.1).
- **Inference**: use the running statistics — deterministic, batch-independent.

The normalisation family:

| Method | Normalises over | Typical use |
|---|---|---|
| **BatchNorm** | batch (+ spatial) per feature/channel | CNNs, MLPs with decent batch sizes |
| **LayerNorm** | features of each example/token | transformers, RNNs |
| **RMSNorm** | features (RMS only, no mean) | LLaMA and many LLMs |
| **GroupNorm** | groups of channels per example | detection/segmentation with small batches |
| **InstanceNorm** | each channel per example | style transfer |

## [why] Why this matters for AI engineers

- Normalisation layers are in **almost every modern architecture** — ResNets (BN), transformers (LayerNorm/RMSNorm).
- They enable **higher learning rates, faster training and deeper networks**.
- BN's **train/eval difference** is one of the most common bugs in deployed models (forgetting `model.eval()`, tiny batches, distribution shift in running stats).
- Fine-tuning and transfer learning often require decisions about **freezing BN statistics**.

## [intuition] The intuition

Each layer is trying to learn while the layer below it keeps changing the scale and offset of its outputs — like trying to hit a target while someone keeps moving it. Normalisation re-centres and rescales the inputs to each layer every step, so layers see consistently scaled inputs and gradient steps behave predictably. γ and β then let the network choose whatever scale it actually wants.

## [technical] How it works

### Why it helps

- **Better-conditioned optimisation**: smoother loss landscape, allowing larger learning rates.
- **Reduced sensitivity** to initialisation and weight scale (scale-invariance of the normalised output).
- **Regularisation**: batch statistics add noise per example (weaker with large batches).
- The original "internal covariate shift" explanation is contested; empirically the landscape-smoothing effect matters most.

### Placement

Common: `Linear/Conv → BN → ReLU`. Bias in the preceding layer is redundant (β replaces it), so `bias=False`. Transformers: **pre-norm** `x + Attention(LN(x))`, `x + MLP(LN(x))`.

### Batch size and pitfalls

- Small batches (< 8–16) give noisy statistics → use GroupNorm/LayerNorm or SyncBatchNorm across GPUs.
- **Train vs eval mode**: `model.train()` / `model.eval()`.
- **Fine-tuning** with small batches: freeze BN (keep running stats, eval-mode BN) or switch to GroupNorm.
- **Distribution shift**: running statistics from training may not match production data; re-estimating them on target-domain data can help.

### Layer norm and RMSNorm

$$\text{LN}(x) = \gamma \odot \frac{x - \mu(x)}{\sqrt{\sigma^2(x) + \varepsilon}} + \beta, \qquad \text{RMSNorm}(x) = g \odot \frac{x}{\sqrt{\tfrac{1}{d}\sum_j x_j^2 + \varepsilon}}$$

computed per token across its $d$ features — the same at training and inference.

```pysnippet
import torch
from torch import nn
block = nn.Sequential(nn.Linear(256, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU())
ln = nn.LayerNorm(512)              # transformer hidden size 512
rms = nn.RMSNorm(512)               # PyTorch >= 2.4
model.train()   # batch statistics, running stats updated
model.eval()    # running statistics used
```

## [simple] A simple program to start with

Batch normalization moves the numbers so that their average is 0 and their spread is 1.

```python
import statistics

batch = [200, 400, 600, 800]

average = statistics.mean(batch)
spread = statistics.pstdev(batch)
normal = [round((x - average) / spread, 2) for x in batch]

print("Average:", average)
print("After:", normal)
```

```output
Average: 500
After: [-1.34, -0.45, 0.45, 1.34]
```

**What it does:** Subtract the average, then divide by the spread. The big numbers become small and balanced, which makes training faster and steadier.

## [example] Worked example: batch norm by hand

Feature values in a batch: 2, 4, 6, 8; γ = 2, β = 1.

- μ = 5, σ² = (9 + 1 + 1 + 9)/4 = 5, σ = 2.236.
- x̂ = (−1.342, −0.447, 0.447, 1.342).
- y = 2x̂ + 1 = (−1.683, 0.106, 1.894, 3.683).

Running mean update with momentum 0.1, starting at 0: 0.9 · 0 + 0.1 · 5 = 0.5. At inference, an input of 6 would be normalised with the running statistics, not with other inputs in its batch.

Layer norm of a single token vector (2, 4, 6, 8) gives the same x̂ here — but it normalises across the 4 features of one example instead of across 4 examples.

## [python_full] Full program (longer)

```python
import numpy as np

class BatchNorm1d:
    def __init__(self, d, momentum=0.1, eps=1e-5):
        self.gamma, self.beta = np.ones(d), np.zeros(d)
        self.running_mean, self.running_var = np.zeros(d), np.ones(d)
        self.momentum, self.eps, self.training = momentum, eps, True
    def __call__(self, x):
        if self.training:
            mu, var = x.mean(axis=0), x.var(axis=0)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mu
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var * len(x) / max(len(x) - 1, 1)
        else:
            mu, var = self.running_mean, self.running_var
        return self.gamma * (x - mu) / np.sqrt(var + self.eps) + self.beta

def layer_norm(x, eps=1e-5):
    return (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(x.var(axis=-1, keepdims=True) + eps)
def rms_norm(x, eps=1e-6):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)

# Worked example
bn = BatchNorm1d(1)
bn.gamma[:] = 2
bn.beta[:] = 1
print("batch norm of 2,4,6,8:", bn(np.array([[2.0], [4], [6], [8]])).ravel().round(3), "| running mean", bn.running_mean)
print("layer norm of one token (2,4,6,8):", layer_norm(np.array([2.0, 4, 6, 8])).round(3))
print("RMS norm of the same token:", rms_norm(np.array([2.0, 4, 6, 8])).round(3))

# Train vs eval: in training mode, a prediction depends on the other examples in the batch
rng = np.random.default_rng(0)
bn = BatchNorm1d(3)
for _ in range(200):                                            # 'training' updates running statistics
    bn(rng.normal(5, 2, (64, 3)))
x = np.array([[5.0, 5.0, 5.0]])
bn.training = True
a = bn(np.vstack([x, rng.normal(5, 2, (7, 3))]))[0]
b = bn(np.vstack([x, rng.normal(9, 2, (7, 3))]))[0]
bn.training = False
print(f"\nsame input in train mode, two different batches: {a.round(2)} vs {b.round(2)}")
print(f"eval mode (running stats mean {bn.running_mean.round(2)}): {bn(x)[0].round(2)} - deterministic")

# Deep network: activations with and without normalisation (badly scaled init)
def deep_forward(normalise, depth=20, width=128):
    h = rng.normal(size=(256, width))
    stds = []
    for _ in range(depth):
        h = h @ rng.normal(0, 0.15, (width, width))           # too-large init: factor 128*0.0225/2 = 1.44 per layer
        if normalise:
            h = BatchNorm1d(width)(h)
        h = np.maximum(0, h)
        stds.append(h.std())
    return stds
for norm in [False, True]:
    s = deep_forward(norm)
    print(f"{'with BN' if norm else 'no norm':8s}: activation std at layers 1/10/20 = {s[0]:.2f} / {s[9]:.2f} / {s[19]:.2f}")

# Training an MLP on a regression task with and without BN at a high learning rate
Xr = rng.normal(size=(2000, 20))
yr = np.sin(Xr[:, 0]) + 0.5 * Xr[:, 1] * Xr[:, 2] + 0.1 * rng.normal(size=2000)
def train(use_bn, lr, epochs=40):
    r = np.random.default_rng(1)
    W1 = r.normal(0, np.sqrt(2 / 20), (20, 64))
    W2 = r.normal(0, np.sqrt(1 / 64), (64, 1))
    g, bt = np.ones(64), np.zeros(64)
    for _ in range(epochs):
        for s in range(0, 2000, 100):
            xb, yb = Xr[s:s + 100], yr[s:s + 100, None]
            z = xb @ W1
            if use_bn:
                mu, var = z.mean(0), z.var(0)
                zh = (z - mu) / np.sqrt(var + 1e-5)
                u = g * zh + bt
            else:
                u = z
            hdn = np.maximum(0, u)
            pred = hdn @ W2
            d = 2 * (pred - yb) / len(yb)
            dW2 = hdn.T @ d
            du = d @ W2.T * (u > 0)
            if use_bn:
                dg, dbt = (du * zh).sum(0), du.sum(0)
                dzh = du * g
                dz = (dzh - dzh.mean(0) - zh * (dzh * zh).mean(0)) / np.sqrt(var + 1e-5)
                g -= lr * dg
                bt -= lr * dbt
            else:
                dz = du
            W1 -= lr * xb.T @ dz
            W2 -= lr * dW2
    z = Xr @ W1
    if use_bn:
        z = g * (z - z.mean(0)) / np.sqrt(z.var(0) + 1e-5) + bt
    mse = np.mean((np.maximum(0, z) @ W2 - yr[:, None]) ** 2)
    return mse if np.isfinite(mse) else float("inf")
print()
np.seterr(over="ignore", invalid="ignore")                       # the un-normalised run may overflow at high lr
for lr in [0.01, 0.05, 0.2]:
    print(f"lr={lr:<4}: training MSE without BN {train(False, lr):.3f} | with BN {train(True, lr):.3f}")
print("at lr=0.2 the plain network diverges (inf) while the BN network keeps training")
```

## [mistakes] Common mistakes

- **Forgetting `model.eval()`** at inference (or `model.train()` when resuming training).
- **Tiny batches** with BatchNorm → noisy statistics; use GroupNorm/LayerNorm.
- **Bias before BN** (redundant parameters).
- **Fine-tuning BN statistics on small, unrepresentative batches.**
- **Using BatchNorm in transformers/RNNs** where LayerNorm/RMSNorm fit better.
- **Different preprocessing at serving**, making running statistics mismatched.

## [summary] Key takeaways

- BatchNorm normalises each feature with mini-batch mean/variance, then rescales with learnable γ, β.
- Training uses batch statistics and updates running averages; inference uses running averages.
- It enables higher learning rates and deeper networks; it's sensitive to batch size and train/eval mode.
- Transformers use LayerNorm or RMSNorm (per-token, batch-independent), typically in pre-norm position.
