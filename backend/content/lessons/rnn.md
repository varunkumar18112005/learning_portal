---
slug: rnn
summary: Recurrent neural networks process sequences one step at a time, carrying a hidden state that summarises everything seen so far. Learn the recurrence equations, unrolling and backpropagation through time, sequence task shapes (many-to-one, many-to-many, seq2seq), vanishing and exploding gradients, gradient clipping, and why LSTMs, GRUs and transformers replaced vanilla RNNs.
difficulty: intermediate
minutes: 45
prerequisites: [feedforward-networks, backpropagation, activation-functions]
visualizations: [neural-network]
next: lstm
tags: [rnn, recurrent neural network, hidden state, backpropagation through time, vanishing gradient, gradient clipping, sequence modeling]
practice:
  - q: "An RNN has input size 10 and hidden size 32. How many parameters does one vanilla RNN layer have (W_xh, W_hh, bias)?"
    solution: "W_xh: 10·32 = 320, W_hh: 32·32 = 1,024, bias: 32 → 1,376. The same parameters are reused at every time step, so the count doesn't depend on sequence length."
  - q: "A scalar RNN h_t = tanh(w·h_{t−1} + x_t) has w = 0.5. Roughly how much does the gradient of h_50 with respect to h_0 shrink?"
    solution: "∂h_t/∂h_{t−1} = w·tanh'(·) ≤ 0.5, so over 50 steps the product is at most 0.5⁵⁰ ≈ 8.9 × 10⁻¹⁶ — the gradient vanishes, so the network can't learn dependence on early inputs. With |w| > 1 (and unsaturated tanh) gradients can instead explode."
  - q: "Classify the input/output pattern: (a) sentiment of a review, (b) part-of-speech tag for every word, (c) translation English → French, (d) generating music note by note."
    solution: "(a) many-to-one, (b) many-to-many aligned (same length), (c) sequence-to-sequence (encoder-decoder, different lengths), (d) one-to-many / autoregressive generation."
interview:
  - q: "Explain backpropagation through time and its problems."
    a: "BPTT unrolls the RNN over the sequence into a deep feedforward graph with shared weights, runs backprop through it, and sums the gradients for the shared weights over all time steps. The gradient from step t to step k involves a product of (t − k) Jacobians W_hhᵀ·diag(φ'(·)); if their norms are < 1 the gradient vanishes exponentially (no long-range learning), if > 1 it explodes. Remedies: gradient clipping for explosions, gated architectures (LSTM/GRU) for vanishing gradients, truncated BPTT to limit cost, careful initialisation (orthogonal W_hh)."
  - q: "Why have transformers largely replaced RNNs?"
    a: "RNNs process tokens sequentially, so training can't be parallelised across time steps, and information must pass through many steps, making long-range dependencies hard. Transformers use self-attention, connecting every position directly to every other position (path length 1) and computing all positions in parallel on GPUs, which scales to huge datasets. RNNs still have advantages — constant memory per step at inference and natural streaming — which modern state-space models (Mamba) and linear-attention RNNs revisit."
quiz:
  - kind: mcq
    prompt: "An RNN's hidden state at time t depends on:"
    options: ["Only x_t", "x_t and the previous hidden state h_{t−1}", "Only the final input", "Random noise"]
    answer: 1
    explanation: "h_t = φ(W_xh x_t + W_hh h_{t−1} + b)."
  - kind: mcq
    prompt: "Gradient clipping addresses:"
    options: ["Vanishing gradients", "Exploding gradients", "Overfitting", "Slow data loading"]
    answer: 1
    explanation: "Rescale gradients whose norm exceeds a threshold."
  - kind: mcq
    prompt: "Parameters in an RNN are:"
    options: ["Different at every time step", "Shared across all time steps", "Only in the output layer", "Learned per sequence"]
    answer: 1
    explanation: "Weight sharing over time."
  - kind: numeric
    prompt: "Parameters of a vanilla RNN with input 4, hidden 8 (W_xh, W_hh, b)?"
    answer: 104
    tolerance: 0
    explanation: "32 + 64 + 8."
---

## [overview] What is a recurrent neural network?

An **RNN** processes a sequence $x_1, x_2, \dots, x_T$ step by step, updating a **hidden state**:

$$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b_h), \qquad \hat{y}_t = W_{hy} h_t + b_y$$

- $h_t$ is a learned summary ("memory") of the sequence so far.
- The **same weights** are used at every step, so RNNs handle variable-length sequences.

Sequence task shapes:

| Pattern | Example |
|---|---|
| many-to-one | sentiment of a review, anomaly score of a sensor window |
| many-to-many (aligned) | tagging each word, per-frame labels |
| sequence-to-sequence | translation, summarisation (encoder → decoder) |
| one-to-many / autoregressive | text or music generation |

## [why] Why this matters for AI engineers

- RNNs introduced the core ideas of **sequence modelling**: hidden state, autoregressive generation, teacher forcing, encoder-decoder, and attention (first added to RNN seq2seq models).
- LSTMs/GRUs still appear in **time-series forecasting, streaming speech, on-device models and legacy systems**.
- Understanding **vanishing/exploding gradients** and **gradient clipping** applies to all deep networks.
- New efficient architectures (state-space models, RWKV, Mamba) revive recurrent ideas for long contexts.

## [intuition] The intuition

Reading a sentence word by word, you keep a running impression in your head; each new word updates that impression. An RNN's hidden state is that running impression. The problem: after hundreds of words, the details of the first ones have faded — repeated squashing through tanh and multiplication by the same matrix makes early information (and its gradient) vanish.

## [technical] How it works

### Unrolling and BPTT

Unroll for $T$ steps → a deep network with shared weights. Loss $L = \sum_t L_t$. Gradients for $W_{hh}$ sum contributions from every step:

$$\frac{\partial L}{\partial W_{hh}} = \sum_t \sum_{k \le t} \frac{\partial L_t}{\partial h_t} \left(\prod_{j=k+1}^{t} \frac{\partial h_j}{\partial h_{j-1}}\right) \frac{\partial h_k}{\partial W_{hh}}, \qquad \frac{\partial h_j}{\partial h_{j-1}} = \operatorname{diag}(1 - h_j^2)\, W_{hh}$$

The product of Jacobians makes gradients vanish (norm < 1) or explode (> 1) exponentially in $t - k$.

### Remedies

- **Gradient clipping**: if $\lVert g \rVert > \tau$, set $g \leftarrow \tau g / \lVert g \rVert$.
- **Gated cells**: LSTM, GRU — additive memory paths.
- **Truncated BPTT**: backprop only through the last k steps (e.g. 100).
- **Orthogonal / identity initialisation** of $W_{hh}$; ReLU RNNs with identity init (IRNN).
- **Skip connections, layer norm.**

### Training details

- **Teacher forcing**: during training of generators, feed the true previous token rather than the model's prediction.
- **Bidirectional RNNs**: process the sequence both ways (for tagging/classification, not generation).
- **Stacked RNNs**: multiple layers; dropout between layers.
- **Padding and masking** for variable lengths (`pack_padded_sequence` in PyTorch).

```pysnippet
import torch
from torch import nn
rnn = nn.RNN(input_size=10, hidden_size=32, num_layers=1, batch_first=True)
x = torch.randn(4, 25, 10)                 # (batch, time, features)
outputs, h_n = rnn(x)                       # outputs: (4, 25, 32); h_n: (1, 4, 32)
torch.nn.utils.clip_grad_norm_(rnn.parameters(), max_norm=1.0)   # after loss.backward()
```

### RNNs vs alternatives

| | RNN/LSTM | Transformer | 1-D CNN / TCN |
|---|---|---|---|
| parallel training over time | no | yes | yes |
| long-range dependencies | weak (vanilla) / moderate (LSTM) | strong (direct attention) | limited by receptive field |
| inference memory | constant per step | grows with context (KV cache) | fixed window |
| streaming | natural | needs caching | natural |

## [simple] A simple program to start with

An RNN reads one item at a time and keeps a memory.

```python
memory = 0

for number in [1, 2, 3]:
    memory = 0.5 * memory + number
    print("read", number, "-> memory", memory)
```

```output
read 1 -> memory 1.0
read 2 -> memory 2.5
read 3 -> memory 4.25
```

**What it does:** The new memory is made from half of the old memory plus the new item. So the last value still contains a little of the first one. Older items slowly fade away.

## [example] Worked example: unrolling two steps

Scalar RNN: $h_t = \tanh(w_x x_t + w_h h_{t-1})$, $w_x = 1$, $w_h = 0.5$, $h_0 = 0$, inputs $x_1 = 1$, $x_2 = 0.5$.

- $h_1 = \tanh(1) = 0.762$
- $h_2 = \tanh(0.5 + 0.5 \cdot 0.762) = \tanh(0.881) = 0.707$

Gradient of $h_2$ w.r.t. $h_1$: $(1 - h_2^2) w_h = (1 - 0.5) \cdot 0.5 = 0.25$. Each step back multiplies by a similar factor; after 20 steps ≈ $0.25^{20} \approx 10^{-12}$.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# Worked example
h1 = np.tanh(1.0)
h2 = np.tanh(0.5 + 0.5 * h1)
print(f"h1 = {h1:.3f}, h2 = {h2:.3f}, dh2/dh1 = {(1 - h2 ** 2) * 0.5:.3f}")

# Vanishing and exploding: norm of the product of Jacobians over time
def jacobian_product_norms(scale, T=60, H=32):
    W = rng.normal(0, scale / np.sqrt(H), (H, H))
    h = np.zeros(H)
    J = np.eye(H)
    norms = []
    for t in range(T):
        h = np.tanh(W @ h + rng.normal(0, 1, H))
        J = np.diag(1 - h ** 2) @ W @ J
        norms.append(np.linalg.norm(J, 2))
    return norms
for scale in [0.5, 1.0, 3.0]:
    n = jacobian_product_norms(scale)
    print(f"W_hh scale {scale}: ||dh_t/dh_0|| at t=10: {n[9]:.2e}, t=60: {n[59]:.2e}")

# A vanilla RNN trained with BPTT on a memory task: output the input seen `lag` steps ago
class VanillaRNN:
    def __init__(self, H=24, seed=0):
        r = np.random.default_rng(seed)
        self.Wx = r.normal(0, 0.5, (1, H))
        self.Wh = r.normal(0, 0.6 / np.sqrt(H), (H, H))      # standard small random init
        self.b = np.zeros(H)
        self.Wy = r.normal(0, 0.1, (H, 1))
        self.by = np.zeros(1)
    def forward(self, x):                       # x: (batch, T)
        B, T = x.shape
        hs = [np.zeros((B, self.b.size))]
        for t in range(T):
            hs.append(np.tanh(x[:, t:t + 1] @ self.Wx + hs[-1] @ self.Wh + self.b))
        return hs, hs[-1] @ self.Wy + self.by
    def train_step(self, x, y, lr=0.05, clip=1.0):
        hs, out = self.forward(x)
        d_out = 2 * (out - y) / len(y)
        grads = {"Wy": hs[-1].T @ d_out, "by": d_out.sum(0), "Wx": 0, "Wh": 0, "b": 0}
        dh = d_out @ self.Wy.T
        for t in reversed(range(x.shape[1])):  # backpropagation through time
            dz = dh * (1 - hs[t + 1] ** 2)
            grads["Wx"] = grads["Wx"] + x[:, t:t + 1].T @ dz
            grads["Wh"] = grads["Wh"] + hs[t].T @ dz
            grads["b"] = grads["b"] + dz.sum(0)
            dh = dz @ self.Wh.T
        norm = np.sqrt(sum(np.sum(g ** 2) for g in grads.values()))
        scale = min(1.0, clip / (norm + 1e-12))  # gradient clipping
        for k, g in grads.items():
            setattr(self, k, getattr(self, k) - lr * scale * g)
        return float(np.mean((out - y) ** 2)), norm

for lag in [2, 10, 25]:
    net = VanillaRNN(seed=1)
    for step in range(1500):
        x = rng.choice([-1.0, 1.0], (64, 30))
        y = x[:, -lag - 1:-lag] if lag else x[:, -1:]
        loss, gnorm = net.train_step(x, y)
    x = rng.choice([-1.0, 1.0], (500, 30))
    y = x[:, -lag - 1:-lag]
    acc = np.mean(np.sign(net.forward(x)[1]) == y)
    print(f"recall the input from {lag:2d} steps ago: accuracy {acc:.2f} (chance 0.50)")
print("the vanilla RNN learns short lags but fails at long ones - the motivation for LSTMs/GRUs")
print("(careful orthogonal initialisation of W_hh can stretch its memory, but gated cells are the robust fix)")
```

## [mistakes] Common mistakes

- **No gradient clipping** → occasional loss spikes and NaNs.
- **Ignoring padding/masking**, so models learn from pad tokens.
- **Shape confusion**: `batch_first` and (layers, batch, hidden) for hidden states.
- **Bidirectional RNNs for generation/forecasting** (they look into the future).
- **Not detaching hidden state** between truncated BPTT chunks → memory blowup.
- **Using vanilla RNNs for long dependencies.**

## [summary] Key takeaways

- RNNs update a hidden state $h_t = \tanh(W_{xh}x_t + W_{hh}h_{t-1} + b)$ with weights shared across time.
- Training uses backpropagation through time; repeated Jacobian products cause vanishing or exploding gradients.
- Clip gradients, use gated cells (LSTM/GRU), truncated BPTT and good initialisation.
- Transformers replaced RNNs for most NLP thanks to parallelism and direct long-range connections; recurrent ideas live on in streaming and state-space models.
