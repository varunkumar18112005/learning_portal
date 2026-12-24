---
slug: lstm
summary: Long short-term memory networks add a cell state and three gates — forget, input and output — that control what to keep, write and reveal, letting gradients flow across long sequences. Learn the equations, why the additive cell update fixes vanishing gradients, parameter counts, peepholes and variants, practical use for time series and text, and an LSTM trained from scratch.
difficulty: intermediate
minutes: 45
prerequisites: [rnn, activation-functions]
visualizations: [neural-network]
next: gru
tags: [lstm, long short term memory, cell state, forget gate, input gate, output gate, vanishing gradient, sequence modeling, time series]
practice:
  - q: "An LSTM layer has input size 50 and hidden size 128. How many parameters does it have (one bias vector per gate)?"
    solution: "Each of the 4 gates has weights for [input; hidden] = 50 + 128 = 178 inputs → 128 outputs, plus 128 biases: 4 × (178·128 + 128) = 4 × 22,912 = 91,648. (PyTorch uses two bias vectors per gate, giving 4 × 128 more = 92,160.)"
  - q: "The forget gate outputs 0.9 and the input gate 0 for many steps. What happens to the cell state over 20 steps, and what if the forget gate is 1?"
    solution: "c_t = 0.9·c_{t−1}, so after 20 steps c is scaled by 0.9²⁰ ≈ 0.12 — the memory slowly fades. With f = 1 and i = 0, c_t = c_{t−1}: information is preserved perfectly (the constant error carousel), and gradients through the cell path are multiplied by 1 per step."
  - q: "Why is the forget-gate bias often initialised to 1 (or higher)?"
    solution: "With bias 0, σ(0) = 0.5 forgets half the cell state each step at the start of training, so gradients and information decay quickly before the network learns to remember. A positive bias makes f ≈ 0.73+ initially, preserving memory and gradient flow by default, which speeds up learning of long-range dependencies (Jozefowicz et al., 2015)."
interview:
  - q: "How do LSTMs mitigate the vanishing-gradient problem?"
    a: "The cell state is updated additively: c_t = f_t ⊙ c_{t−1} + i_t ⊙ g_t. The gradient through the cell path is ∂c_t/∂c_{t−1} = f_t (element-wise), not a product with a weight matrix and squashing derivative. When the forget gate is near 1, gradients pass through many steps nearly unchanged, so the network can learn dependencies across hundreds of steps. Gates are learned, so the network decides when to keep, overwrite or expose information."
  - q: "When would you still use an LSTM today?"
    a: "For streaming or on-device sequence tasks with tight memory/latency (constant state per step), small and medium time-series forecasting or sensor/anomaly problems, speech and handwriting systems built around them, and as strong baselines when data is limited. For large-scale NLP, transformers dominate; for long time series, gradient boosting with lag features, temporal CNNs, transformers or state-space models are often competitive — benchmark on your data."
quiz:
  - kind: mcq
    prompt: "Which gate decides how much of the previous cell state to keep?"
    options: ["Input gate", "Forget gate", "Output gate", "Candidate"]
    answer: 1
    explanation: "c_t = f_t ⊙ c_{t−1} + …"
  - kind: mcq
    prompt: "The LSTM hidden state h_t is computed as:"
    options: ["c_t", "o_t ⊙ tanh(c_t)", "f_t ⊙ h_{t−1}", "i_t ⊙ g_t"]
    answer: 1
    explanation: "The output gate filters the cell state."
  - kind: numeric
    prompt: "Parameters of an LSTM with input 10, hidden 20, single bias per gate?"
    answer: 2480
    tolerance: 0
    explanation: "4 × ((10 + 20)·20 + 20)."
  - kind: mcq
    prompt: "Gates use the sigmoid activation because:"
    options: ["It's fastest", "Its output in (0, 1) acts as a soft on/off switch", "It is unbounded", "It's linear"]
    answer: 1
    explanation: "Multiplying by values in (0, 1) scales information flow."
---

## [overview] What is an LSTM?

A **long short-term memory** cell (Hochreiter & Schmidhuber, 1997) keeps two states: the **cell state** $c_t$ (long-term memory) and the **hidden state** $h_t$ (output). Gates — sigmoid layers with outputs in (0, 1) — control information flow:

$$
\begin{aligned}
f_t &= \sigma(W_f [x_t, h_{t-1}] + b_f) && \text{forget gate: what to keep from } c_{t-1} \\
i_t &= \sigma(W_i [x_t, h_{t-1}] + b_i) && \text{input gate: how much new information to write} \\
g_t &= \tanh(W_g [x_t, h_{t-1}] + b_g) && \text{candidate values} \\
o_t &= \sigma(W_o [x_t, h_{t-1}] + b_o) && \text{output gate: what to reveal} \\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t && \text{additive memory update} \\
h_t &= o_t \odot \tanh(c_t)
\end{aligned}
$$

Parameters: $4 \times [(d_{in} + d_h) d_h + d_h]$.

## [why] Why this matters for AI engineers

- LSTMs made sequence learning practical: speech recognition, machine translation (pre-2017), handwriting, and **time-series forecasting** and anomaly detection still today.
- The **gating** idea (multiplicative control of information flow) reappears in GRUs, highway networks, gated linear units (SwiGLU in LLMs) and state-space models.
- Knowing their strengths (streaming, constant memory) and limits (sequential training) guides architecture choices.

## [intuition] The intuition

The cell state is a conveyor belt running through time. At each step, the forget gate decides which items to take off the belt, the input gate decides which new items to put on, and the output gate decides which items to show to the outside world right now. Because items can ride the belt unchanged for a long time, information from early in the sequence can survive to the end — and so can the learning signal.

## [technical] How it works

### Why gradients survive

Along the cell path, $\frac{\partial c_t}{\partial c_{t-1}} = \operatorname{diag}(f_t)$ — no weight-matrix product and no tanh derivative. With $f_t \approx 1$ the gradient stays close to its magnitude across many steps ("constant error carousel"). Vanilla RNNs multiply by $W_{hh}^\top \operatorname{diag}(\tanh')$ every step.

### Practical settings

- **Forget-gate bias** initialised to 1–2.
- **Gradient clipping** (norm 1–5).
- **Dropout** between stacked layers (and variational dropout on recurrent connections).
- **Bidirectional** LSTMs for classification/tagging (not for forecasting/generation).
- Typical sizes: 1–3 layers, 64–1024 hidden units.

### Variants

Peephole connections (gates see $c_{t-1}$), coupled input-forget gates, ConvLSTM (convolutions for spatiotemporal data), and the **GRU** (next lesson), a simpler two-gate variant.

### In PyTorch

```pysnippet
import torch
from torch import nn
class Forecaster(nn.Module):
    def __init__(self, n_features, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Linear(hidden, 1)
    def forward(self, x):                 # x: (batch, time, features)
        out, (h_n, c_n) = self.lstm(x)
        return self.head(out[:, -1])      # predict from the last time step
```

### Time-series use

Frame forecasting as supervised learning with windows of past values (and known future covariates); scale per series; validate with time-based splits; compare against seasonal-naive and gradient-boosting baselines.

## [simple] A simple program to start with

An LSTM has gates that decide what to forget and what to remember.

```python
memory = 0

steps = [
    # word, keep the old memory?, store the new word?
    ("Asha", 0, 1),
    ("went", 1, 0),
    ("home", 1, 0),
]
for word, keep, store in steps:
    memory = memory if keep else 0
    if store:
        memory = word
    print("read", word, "-> memory:", memory)
```

```output
read Asha -> memory: Asha
read went -> memory: Asha
read home -> memory: Asha
```

**What it does:** The name "Asha" is stored, and the gates protect it while other words go by. In a real LSTM the gates are numbers between 0 and 1, and the network learns them.

## [example] Worked example: one LSTM step (scalar)

Previous $c_{t-1} = 2$, $h_{t-1} = 0.5$. Suppose the gate pre-activations give $f = \sigma(2) = 0.881$, $i = \sigma(0) = 0.5$, $g = \tanh(1) = 0.762$, $o = \sigma(1) = 0.731$.

- $c_t = 0.881 \cdot 2 + 0.5 \cdot 0.762 = 1.762 + 0.381 = 2.142$
- $h_t = 0.731 \cdot \tanh(2.142) = 0.731 \cdot 0.973 = 0.711$

The cell kept 88% of its old memory and added half of the new candidate. Gradient along the cell path to $c_{t-1}$: × 0.881.

## [python_full] Full program (longer)

```python
import numpy as np

sig = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(0)

# Worked example
f, i, g, o = sig(2), sig(0), np.tanh(1), sig(1)
c = f * 2 + i * g
h = o * np.tanh(c)
print(f"f={f:.3f} i={i:.3f} g={g:.3f} o={o:.3f} -> c_t={c:.3f}, h_t={h:.3f}")
print("parameters for input 50, hidden 128:", 4 * ((50 + 128) * 128 + 128))
print("memory kept after 20 steps with forget gate 0.9:", round(0.9 ** 20, 3), "| with 1.0:", 1.0)

class LSTM:
    """Single-layer LSTM with a linear read-out, trained with BPTT (gates: input, forget, output, candidate)."""
    def __init__(self, H=24, D=1, seed=0, forget_bias=1.0):
        r = np.random.default_rng(seed)
        self.W = r.normal(0, 1 / np.sqrt(D + H), (D + H, 4 * H))
        self.b = np.zeros(4 * H)
        self.b[H:2 * H] = forget_bias
        self.Wy = r.normal(0, 0.1, (H, 1))
        self.by = np.zeros(1)
        self.H = H
    def forward(self, x):
        B, T = x.shape
        H = self.H
        h, c = np.zeros((B, H)), np.zeros((B, H))
        cache = []
        for t in range(T):
            z = np.hstack([x[:, t:t + 1], h])
            a = z @ self.W + self.b
            i, f, o, g = sig(a[:, :H]), sig(a[:, H:2 * H]), sig(a[:, 2 * H:3 * H]), np.tanh(a[:, 3 * H:])
            c_prev = c
            c = f * c + i * g
            h = o * np.tanh(c)
            cache.append((z, i, f, o, g, c_prev, c))
        return cache, h, h @ self.Wy + self.by
    def gradients(self, x, y):
        cache, h, out = self.forward(x)
        d_out = 2 * (out - y) / len(y)
        gW, gb = np.zeros_like(self.W), np.zeros_like(self.b)
        dh, dc = d_out @ self.Wy.T, np.zeros((len(y), self.H))
        for z, i, f, o, g, c_prev, c in reversed(cache):
            tc = np.tanh(c)
            do = dh * tc
            dc = dc + dh * o * (1 - tc ** 2)
            da = np.hstack([dc * g * i * (1 - i), dc * c_prev * f * (1 - f), do * o * (1 - o), dc * i * (1 - g ** 2)])
            gW += z.T @ da
            gb += da.sum(0)
            dh = (da @ self.W.T)[:, 1:]
            dc = dc * f              # the cell path: gradient scaled only by f
        return [gW, gb, h.T @ d_out, d_out.sum(0)], float(np.mean((out - y) ** 2))
    def train_step(self, x, y, lr=0.1, clip=1.0):
        grads, loss = self.gradients(x, y)
        norm = np.sqrt(sum(np.sum(q ** 2) for q in grads))
        s = min(1.0, clip / (norm + 1e-12))
        for name, g in zip(["W", "b", "Wy", "by"], grads):
            setattr(self, name, getattr(self, name) - lr * s * g)
        return loss

# Gradient check of the BPTT implementation
net = LSTM(H=4, seed=3)
xc = rng.normal(size=(3, 5))
yc = rng.normal(size=(3, 1))
analytic = net.gradients(xc, yc)[0][0][2, 5]
def loss_with_weight(delta):
    original = net.W[2, 5]
    net.W[2, 5] = original + delta
    value = float(np.mean((net.forward(xc)[2] - yc) ** 2))
    net.W[2, 5] = original
    return value
print(f"gradient check: analytic {analytic:.8f} vs numerical {(loss_with_weight(1e-6) - loss_with_weight(-1e-6)) / 2e-6:.8f}")

# The memory task where the vanilla RNN failed: output the input seen 25 steps before the end
lag = 25
net = LSTM(seed=1)
for step in range(1, 1501):
    x = rng.choice([-1.0, 1.0], (32, 27))
    y = x[:, -lag - 1:-lag]     # 27-step sequences, same 25-step gap
    loss = net.train_step(x, y, lr=0.2)
    if step % 300 == 0:
        xv = rng.choice([-1.0, 1.0], (500, 27))
        print(f"step {step}: loss {loss:.3f}, accuracy {np.mean(np.sign(net.forward(xv)[2]) == xv[:, -lag - 1:-lag]):.2f}")
print("the vanilla RNN in the previous lesson stayed at chance (~0.50) on this 25-step task")
```

## [mistakes] Common mistakes

- **Forget-gate bias at 0**, slowing long-range learning.
- **No gradient clipping.**
- **Bidirectional LSTMs for forecasting** (future leakage).
- **Unscaled time-series inputs**, or random splits for temporal data.
- **Using the final padded step's output** instead of the last real step for variable-length sequences.
- **Skipping simple baselines** (seasonal naive, gradient boosting) for forecasting.

## [summary] Key takeaways

- LSTMs add a cell state with forget, input and output gates: $c_t = f \odot c_{t-1} + i \odot g$, $h_t = o \odot \tanh(c_t)$.
- The additive cell path lets gradients and information survive long sequences.
- Parameters: $4[(d_{in} + d_h)d_h + d_h]$; initialise forget bias ≈ 1 and clip gradients.
- Still useful for streaming and time series; transformers dominate large-scale language modelling.
