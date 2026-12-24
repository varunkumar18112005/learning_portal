---
slug: positional-encoding
summary: Self-attention is blind to word order, so transformers inject position information. Learn absolute sinusoidal and learned embeddings, relative position methods, rotary position embeddings (RoPE) used by most modern LLMs, ALiBi linear biases, and how context windows are extended with position interpolation and NTK/YaRN scaling — with RoPE implemented and its relative-position property verified.
difficulty: advanced
minutes: 40
prerequisites: [self-attention, transformers, vectors-matrices]
visualizations: [attention]
next: embeddings
tags: [positional encoding, sinusoidal, rope, rotary embeddings, alibi, relative position, context extension, position interpolation, yarn]
practice:
  - q: "Show that without positional information, self-attention gives the same output for 'dog bites man' and 'man bites dog' (up to reordering)."
    solution: "Attention computes softmax(QKᵀ/√d)V from the token vectors only. Permuting the input rows permutes Q, K and V identically, so the output rows are permuted the same way — each token's output depends on the set of other tokens, not their order. The representation of 'dog' is identical in both sentences, so the model can't tell who bit whom."
  - q: "Why can RoPE-based models be extended to longer contexts more easily than models with learned absolute position embeddings?"
    solution: "Learned absolute embeddings exist only for positions seen in training (e.g. 0–2047); there's no vector for position 5000. RoPE computes rotations from a formula for any position, and attention depends on relative offsets, so longer sequences are representable. Quality still degrades beyond the trained length because unseen rotation angles appear, which is why methods like position interpolation (scaling positions down), NTK-aware scaling and YaRN, plus brief fine-tuning on long sequences, are used."
interview:
  - q: "Explain rotary position embeddings."
    a: "RoPE splits each query and key vector into 2-D pairs and rotates pair i by angle position × θᵢ, with θᵢ = base^(−2i/d) (base typically 10,000 or larger). Because rotating q by mθ and k by nθ makes their dot product depend only on (m − n)θ, attention scores encode relative position while positions are applied multiplicatively without extra parameters. Low-frequency pairs capture long-range position and high-frequency pairs short-range. RoPE is used in LLaMA, Mistral, Qwen and others; context extension adjusts the base or interpolates positions (PI, NTK, YaRN)."
quiz:
  - kind: mcq
    prompt: "Without positional encoding, self-attention is:"
    options: ["Order-sensitive", "Permutation-equivariant (order-blind)", "Recurrent", "Convolutional"]
    answer: 1
    explanation: "Positions must be injected."
  - kind: mcq
    prompt: "RoPE makes the query–key dot product depend on:"
    options: ["Absolute positions only", "The relative offset between positions", "Token frequency", "Layer index"]
    answer: 1
    explanation: "Rotation angles subtract."
  - kind: mcq
    prompt: "ALiBi encodes position by:"
    options: ["Adding sinusoids to embeddings", "Adding a distance-proportional penalty to attention scores", "Rotating vectors", "Learned tables"]
    answer: 1
    explanation: "Linear biases, head-specific slopes."
  - kind: mcq
    prompt: "Position interpolation extends context by:"
    options: ["Adding layers", "Scaling positions down so long sequences map into the trained range", "Removing attention", "Increasing vocabulary"]
    answer: 1
    explanation: "e.g. positions × (old_len / new_len)."
---

## [overview] What is positional encoding?

Self-attention treats its input as a **set**: shuffling tokens shuffles outputs identically. **Positional encodings** inject order.

| Method | How | Used by |
|---|---|---|
| **Sinusoidal (absolute)** | add $PE_{pos,2i} = \sin(pos/10000^{2i/d})$, $PE_{pos,2i+1} = \cos(\cdot)$ | original Transformer |
| **Learned absolute** | learned vector per position | BERT, GPT-2 |
| **Relative (bias)** | learned bias per relative distance in attention | T5, Transformer-XL |
| **RoPE** | rotate q/k pairs by position-dependent angles | LLaMA, Mistral, Qwen, Gemma… |
| **ALiBi** | subtract slope × distance from attention scores | BLOOM, MPT |
| **NoPE** | none (causal mask leaks some order) | research |

## [why] Why this matters for AI engineers

- Position handling determines a model's **context length** and how well it **extrapolates** to longer inputs.
- Long-context features (128k+ tokens) rely on **RoPE scaling** (`rope_theta`, `rope_scaling` in configs).
- Understanding it explains "**lost in the middle**" and other long-context behaviours, and how to fine-tune for longer contexts.

## [intuition] The intuition

Picture each query and key as a clock hand. RoPE turns the hand by an amount proportional to the token's position. When comparing a query at position 10 with a key at position 7, what matters is the angle between their hands — determined by the gap of 3, not by where they are in the document. Using many clocks running at different speeds (fast for nearby detail, slow for long distances) gives a rich sense of relative position.

## [technical] How it works

### Sinusoidal

Frequencies form a geometric series from $1$ to $1/10000$. For any offset $k$, $PE_{pos+k}$ is a linear (rotation) function of $PE_{pos}$, which helps attend by relative position.

### RoPE

For pair $i$ of a vector at position $m$, with $\theta_i = b^{-2i/d}$:

$$\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}$$

Applied to q and k (not v). Then $\langle R_m q, R_n k \rangle = \langle q, R_{n-m} k \rangle$ — relative.

### ALiBi

$\text{score}_{ij} = q_i \cdot k_j - s_h \cdot (i - j)$ with head-specific slopes $s_h$ (geometric, e.g. $2^{-8h/H}$). Extrapolates well; no embeddings.

### Context extension

- **Position interpolation (PI)**: use $m \cdot L_{train}/L_{new}$ — stays within trained angles; fine-tune briefly.
- **NTK-aware / dynamic scaling**: increase the RoPE base $b$, stretching low frequencies more than high ones.
- **YaRN**: frequency-dependent interpolation + attention temperature; efficient long-context fine-tuning.

```pysnippet
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("meta-llama/Llama-3.1-8B")
print(cfg.rope_theta, cfg.rope_scaling, cfg.max_position_embeddings)   # e.g. 500000.0, {'rope_type': 'llama3', 'factor': 8.0, ...}, 131072
```

## [simple] A simple program to start with

The order of words matters, so each word gets a number for its position.

```python
first = "dog bites man".split()
second = "man bites dog".split()

print("Same words?", sorted(first) == sorted(second))

with_position1 = list(enumerate(first))
with_position2 = list(enumerate(second))
print(with_position1)
print(with_position2)
print("Same now?", with_position1 == with_position2)
```

```output
Same words? True
[(0, 'dog'), (1, 'bites'), (2, 'man')]
[(0, 'man'), (1, 'bites'), (2, 'dog')]
Same now? False
```

**What it does:** Without positions, the two sentences look the same to the model. `enumerate` adds the position to each word, and now they are different.

## [example] Worked example: one RoPE rotation

A 2-d query $q = (1, 0)$ at position $m = 2$ and key $k = (1, 0)$ at position $n = 5$, $\theta = 0.5$ rad.

- Rotated q: angle 1.0 rad → (0.540, 0.841). Rotated k: angle 2.5 rad → (−0.801, 0.598).
- Dot product: 0.540 × (−0.801) + 0.841 × 0.598 = −0.433 + 0.503 = 0.071 = cos(1.5) = cos((5 − 2) × 0.5) ✓.
- Shift both positions by 100: the dot product is unchanged — it depends only on the offset 3.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

def sinusoidal(n, d):
    pos, i = np.arange(n)[:, None], np.arange(d // 2)[None]
    ang = pos / 10000 ** (2 * i / d)
    pe = np.zeros((n, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe

def rope(x, positions, base=10000.0, scale=1.0):
    """Rotate consecutive pairs of x (shape T x d) by position-dependent angles; scale < 1 = position interpolation."""
    T, d = x.shape
    theta = base ** (-np.arange(0, d, 2) / d)
    ang = (np.asarray(positions) * scale)[:, None] * theta[None]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = x1 * cos - x2 * sin
    out[:, 1::2] = x1 * sin + x2 * cos
    return out

# Worked example in 2-d
def rotate2d(v, angle):
    return np.array([v[0] * np.cos(angle) - v[1] * np.sin(angle), v[0] * np.sin(angle) + v[1] * np.cos(angle)])
qr, kr = rotate2d([1, 0], 2 * 0.5), rotate2d([1, 0], 5 * 0.5)
print(f"rotated q {qr.round(3)}, rotated k {kr.round(3)}, dot {qr @ kr:.3f} = cos(1.5) = {np.cos(1.5):.3f}")

# RoPE: attention scores depend only on relative offset
d = 64
q, k = rng.normal(size=(1, d)), rng.normal(size=(1, d))
for m, n in [(2, 5), (102, 105), (5000, 5003), (10, 3)]:
    score = (rope(q, [m]) @ rope(k, [n]).T).item()
    print(f"q at {m:5d}, k at {n:5d} (offset {n - m:+d}): score {score:+.4f}")

# Order-blindness without positions, and the fix
X = rng.normal(size=(3, d))
perm = [2, 1, 0]
def attend(X):
    S = X @ X.T / np.sqrt(d)
    W = np.exp(S - S.max(1, keepdims=True))
    W /= W.sum(1, keepdims=True)
    return W @ X
print("\nno positions: reversed input gives permuted output?", np.allclose(attend(X[perm]), attend(X)[perm]))
pe = sinusoidal(3, d)
print("with sinusoidal positions:", np.allclose(attend(X[perm] + pe), attend(X + pe)[perm]))

# Sinusoidal: nearby positions have similar encodings
P = sinusoidal(200, d)
sims = P @ P[50] / (np.linalg.norm(P, axis=1) * np.linalg.norm(P[50]))
print("cosine similarity of position 50 with positions 50, 51, 55, 100, 150:", sims[[50, 51, 55, 100, 150]].round(3))

# ALiBi bias for 4 heads over 6 positions (causal)
H, T = 4, 6
slopes = 2 ** (-8 * np.arange(1, H + 1) / H)
dist = np.arange(T)[:, None] - np.arange(T)[None]
bias = -slopes[:, None, None] * np.where(dist >= 0, dist, np.inf)
print("\nALiBi slopes:", slopes.round(4))
print("head 0 bias (row = query position, -99 = masked future):\n", np.where(np.isinf(bias[0]), -99, bias[0]).round(2) + 0.0)

# Context extension: angles seen at the new length vs the trained range
train_len, new_len = 2048, 8192
theta_slowest = 10000 ** (-(d - 2) / d)
print(f"\nslowest RoPE angle at trained max position: {train_len * theta_slowest:.3f} rad")
print(f"at position {new_len} without scaling: {new_len * theta_slowest:.3f} rad (never seen in training)")
print(f"with position interpolation (scale {train_len / new_len}): {new_len * train_len / new_len * theta_slowest:.3f} rad (inside the trained range)")
```

## [mistakes] Common mistakes

- **Exceeding the trained context length** without scaling/fine-tuning, then blaming the prompt.
- **Applying RoPE to values** (it's for queries and keys).
- **Mismatched `rope_theta`/scaling** when converting or fine-tuning checkpoints.
- **Assuming long context means equal attention** to all positions ("lost in the middle").
- **Forgetting position IDs with padding** (left vs right padding in batched generation).

## [summary] Key takeaways

- Attention is order-blind; positional encodings inject order.
- Sinusoidal and learned embeddings are absolute; RoPE and ALiBi encode relative position inside attention.
- RoPE rotates q/k pairs so scores depend on offsets; it's the standard in modern LLMs.
- Context extension uses position interpolation, NTK/base scaling or YaRN, usually with brief long-context fine-tuning.
