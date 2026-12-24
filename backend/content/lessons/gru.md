---
slug: gru
summary: The gated recurrent unit is a streamlined LSTM with two gates — update and reset — and no separate cell state. Learn its equations, how the update gate interpolates between old and new state to preserve gradients, how it compares with LSTMs in parameters and accuracy, and when to choose a GRU, an LSTM or a different architecture.
difficulty: intermediate
minutes: 30
prerequisites: [lstm, rnn]
visualizations: [neural-network]
next: autoencoders
tags: [gru, gated recurrent unit, update gate, reset gate, rnn, lstm comparison, sequence modeling]
practice:
  - q: "How many parameters does a GRU layer with input 50 and hidden 128 have (one bias per gate), and how does that compare with an LSTM of the same size?"
    solution: "GRU has 3 weight blocks: 3 × ((50 + 128)·128 + 128) = 3 × 22,912 = 68,736. The LSTM has 4 blocks: 91,648. The GRU is 25% smaller and correspondingly faster per step."
  - q: "If the update gate z_t is 0 for a unit at every step, what does that unit do? What if it is 1?"
    solution: "With h_t = (1 − z_t) ⊙ h_{t−1} + z_t ⊙ h̃_t: z = 0 copies the previous state unchanged (perfect memory, gradient passes with factor 1); z = 1 replaces it entirely with the candidate h̃_t (no memory of the past beyond what h̃ uses). The network learns per-unit, per-step interpolation between these."
  - q: "What is the role of the reset gate?"
    solution: "It controls how much of the previous hidden state is used when computing the candidate: h̃_t = tanh(W x_t + U (r_t ⊙ h_{t−1}) + b). With r ≈ 0 the candidate ignores the past, letting the unit 'start fresh' (e.g. at a new phrase), while the update gate decides whether that fresh candidate actually replaces the memory."
interview:
  - q: "GRU vs LSTM — which would you choose?"
    a: "They perform similarly on most benchmarks; neither dominates (Chung et al., 2014; Jozefowicz et al., 2015). GRUs have fewer parameters (3 vs 4 gate blocks) and no separate cell state, so they train faster and need less data and memory — good for smaller datasets and on-device use. LSTMs have an extra output gate and separate memory, sometimes better on tasks needing precise counting or very long memory and with more data. In practice, try both quickly as a hyperparameter; also consider whether a transformer, temporal CNN or gradient-boosting with lag features is a better fit."
quiz:
  - kind: mcq
    prompt: "A GRU has how many gates?"
    options: ["1", "2 (update, reset)", "3", "4"]
    answer: 1
    explanation: "Plus a candidate state."
  - kind: mcq
    prompt: "The GRU merges which LSTM components?"
    options: ["Input and output gate; no merging of states", "Forget and input gates into the update gate; cell and hidden state into one", "Output gate and candidate", "Nothing"]
    answer: 1
    explanation: "h_t = (1 − z) h_{t−1} + z h̃."
  - kind: numeric
    prompt: "GRU parameters with input 10, hidden 20 (one bias per gate)?"
    answer: 1860
    tolerance: 0
    explanation: "3 × (30·20 + 20)."
---

## [overview] What is a GRU?

The **gated recurrent unit** (Cho et al., 2014) simplifies the LSTM:

$$
\begin{aligned}
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) && \text{update gate} \\
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) && \text{reset gate} \\
\tilde{h}_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h) && \text{candidate} \\
h_t &= (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t && \text{interpolation}
\end{aligned}
$$

- One state vector (no separate cell state), two gates instead of three.
- Parameters: $3[(d_{in} + d_h) d_h + d_h]$ — 25% fewer than an LSTM.
- (Conventions differ: some papers/libraries swap the roles of $z$ and $1 - z$; PyTorch uses $h_t = (1 - z) \odot \tilde{h} + z \odot h_{t-1}$.)

## [why] Why this matters for AI engineers

- GRUs are a common, efficient default for **recurrent models on modest data**: sensor streams, user event sequences, speech keyword spotting, on-device models.
- They show how **gating** provides gradient highways with minimal machinery.
- Choosing between GRU, LSTM, temporal CNN, transformer and tree models is a real design decision for sequence problems.

## [intuition] The intuition

Each GRU unit has a dial (update gate): turned to 0, it keeps its old memory exactly; turned to 1, it overwrites it with something new. The reset gate decides whether to consult the old memory while drafting that "something new". An LSTM has an extra private notebook (cell state) and an extra filter on what it shows; the GRU just shows its memory directly.

## [technical] How it works

### Gradient flow

$\frac{\partial h_t}{\partial h_{t-1}}$ contains the direct term $\operatorname{diag}(1 - z_t)$: when $z_t \approx 0$ the state (and gradient) is copied forward, like the LSTM forget gate ≈ 1.

### GRU vs LSTM

| | GRU | LSTM |
|---|---|---|
| gates | update, reset | forget, input, output |
| states | $h$ | $h$ and $c$ |
| parameters | 3 blocks | 4 blocks |
| speed | faster | slower |
| accuracy | similar on most tasks | similar; sometimes better with much data/long memory |

### In PyTorch

```pysnippet
import torch
from torch import nn
gru = nn.GRU(input_size=50, hidden_size=128, num_layers=2, batch_first=True, dropout=0.2, bidirectional=False)
out, h_n = gru(torch.randn(8, 100, 50))        # out: (8, 100, 128), h_n: (2, 8, 128)
print(sum(p.numel() for p in gru.parameters()))  # PyTorch uses two bias vectors per gate
```

## [simple] A simple program to start with

A GRU uses one gate to mix the old memory with the new information.

```python
def update(old, new, gate):
    return (1 - gate) * old + gate * new

print("Gate 0.0:", update(old=10, new=50, gate=0.0))
print("Gate 0.5:", update(old=10, new=50, gate=0.5))
print("Gate 1.0:", update(old=10, new=50, gate=1.0))
```

```output
Gate 0.0: 10.0
Gate 0.5: 30.0
Gate 1.0: 50.0
```

**What it does:** Gate 0 keeps the old memory. Gate 1 replaces it. Any value in between mixes the two. It is simpler than an LSTM.

## [example] Worked example: one GRU step (scalar)

$h_{t-1} = 1.0$. Suppose $z = \sigma(-1) = 0.269$, $r = \sigma(2) = 0.881$ and the candidate pre-activation (using $r \cdot h_{t-1}$) is 0.5 → $\tilde{h} = \tanh(0.5) = 0.462$.

$h_t = (1 - 0.269) \cdot 1.0 + 0.269 \cdot 0.462 = 0.731 + 0.124 = 0.855$.

The unit kept 73% of its memory and blended in 27% of the candidate. Gradient along the direct path: × 0.731.

## [python_full] Full program (longer)

```python
import numpy as np

sig = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(0)

z, r, h_cand = sig(-1), sig(2), np.tanh(0.5)
print(f"z={z:.3f} r={r:.3f} candidate={h_cand:.3f} -> h_t = {(1 - z) * 1.0 + z * h_cand:.3f}")
for d_in, d_h in [(10, 20), (50, 128)]:
    print(f"input {d_in}, hidden {d_h}: GRU {3 * ((d_in + d_h) * d_h + d_h):,} params vs LSTM {4 * ((d_in + d_h) * d_h + d_h):,}")

class GRU:
    def __init__(self, H=24, D=1, seed=0):
        r_ = np.random.default_rng(seed)
        s = 1 / np.sqrt(D + H)
        self.Wzr = r_.normal(0, s, (D + H, 2 * H))
        self.bzr = np.zeros(2 * H)
        self.bzr[:H] = -1.0   # bias update gate toward keeping memory
        self.Wx = r_.normal(0, s, (D, H))
        self.Uh = r_.normal(0, s, (H, H))
        self.bh = np.zeros(H)
        self.Wy = r_.normal(0, 0.1, (H, 1))
        self.by = np.zeros(1)
        self.H = H
    def forward(self, x):
        B, T = x.shape
        H = self.H
        h = np.zeros((B, H))
        cache = []
        for t in range(T):
            xt = x[:, t:t + 1]
            zr = sig(np.hstack([xt, h]) @ self.Wzr + self.bzr)
            z, r = zr[:, :H], zr[:, H:]
            hc = np.tanh(xt @ self.Wx + (r * h) @ self.Uh + self.bh)
            cache.append((xt, h, z, r, hc))
            h = (1 - z) * h + z * hc
        return cache, h, h @ self.Wy + self.by
    def train_step(self, x, y, lr=0.2, clip=1.0):
        cache, h, out = self.forward(x)
        H = self.H
        d_out = 2 * (out - y) / len(y)
        g = {"Wy": h.T @ d_out, "by": d_out.sum(0), "Wzr": 0, "bzr": 0, "Wx": 0, "Uh": 0, "bh": 0}
        dh = d_out @ self.Wy.T
        for xt, h_prev, z, r, hc in reversed(cache):
            dz = dh * (hc - h_prev)
            dhc = dh * z
            dh_prev = dh * (1 - z)
            da = dhc * (1 - hc ** 2)
            g["Wx"] = g["Wx"] + xt.T @ da
            g["Uh"] = g["Uh"] + (r * h_prev).T @ da
            g["bh"] = g["bh"] + da.sum(0)
            drh = da @ self.Uh.T
            dr = drh * h_prev
            dh_prev += drh * r
            dzr = np.hstack([dz * z * (1 - z), dr * r * (1 - r)])
            g["Wzr"] = g["Wzr"] + np.hstack([xt, h_prev]).T @ dzr
            g["bzr"] = g["bzr"] + dzr.sum(0)
            dh = dh_prev + (dzr @ self.Wzr.T)[:, 1:]
        norm = np.sqrt(sum(np.sum(v ** 2) for v in g.values()))
        s = min(1.0, clip / (norm + 1e-12))
        for k, v in g.items():
            setattr(self, k, getattr(self, k) - lr * s * v)
        return float(np.mean((out - y) ** 2))

# Gradient check on one weight of the candidate path
net = GRU(H=4, seed=2)
xc = rng.normal(size=(3, 6))
yc = rng.normal(size=(3, 1))
def loss_with(delta):
    net.Uh[1, 2] += delta
    v = float(np.mean((net.forward(xc)[2] - yc) ** 2))
    net.Uh[1, 2] -= delta
    return v
numerical = (loss_with(1e-6) - loss_with(-1e-6)) / 2e-6
before = net.Uh[1, 2]
net.train_step(xc, yc, lr=1.0, clip=1e9)
analytic = before - net.Uh[1, 2]
print(f"gradient check: analytic {analytic:.8f} vs numerical {numerical:.8f}")

# Same 25-step memory task as the RNN and LSTM lessons
lag = 25
net = GRU(seed=1)
for step in range(1, 1501):
    x = rng.choice([-1.0, 1.0], (32, 27))
    y = x[:, -lag - 1:-lag]
    loss = net.train_step(x, y)
    if step % 300 == 0:
        xv = rng.choice([-1.0, 1.0], (500, 27))
        print(f"step {step}: loss {loss:.3f}, accuracy {np.mean(np.sign(net.forward(xv)[2]) == xv[:, -lag - 1:-lag]):.2f}")
print("the GRU climbs well above chance where the vanilla RNN stayed at 0.50; with this seed and budget it")
print("learns more slowly than the LSTM did - run-to-run differences like this are why you benchmark both")
```

## [mistakes] Common mistakes

- **Assuming GRU is always worse/better than LSTM** — benchmark both.
- **Mixing gate conventions** when porting weights between frameworks (the $z$ vs $1 - z$ convention).
- **Same pitfalls as other RNNs**: no gradient clipping, padding without masking, bidirectional models for forecasting.
- **Choosing recurrent models by default** for tabular time series where lag-feature gradient boosting is strong.

## [summary] Key takeaways

- GRU: update gate $z$ interpolates between old state and candidate; reset gate $r$ controls how much past enters the candidate.
- No separate cell state; 3 weight blocks vs the LSTM's 4 → faster, fewer parameters.
- The $(1 - z)$ path lets information and gradients persist across long sequences.
- Accuracy is usually similar to LSTMs; treat the choice as a hyperparameter.
