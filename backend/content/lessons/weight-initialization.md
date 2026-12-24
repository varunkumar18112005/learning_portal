---
slug: weight-initialization
summary: How weights are initialised decides whether signals and gradients survive through a deep network. Learn why zero or constant initialisation fails (symmetry), how variance grows or shrinks across layers, Xavier/Glorot and He/Kaiming initialisation and their derivations, bias and output-layer initialisation, residual scaling, and how to diagnose bad initialisation.
difficulty: intermediate
minutes: 35
prerequisites: [feedforward-networks, expectation-variance, activation-functions]
visualizations: [neural-network]
next: batch-normalization
tags: [weight initialization, xavier initialization, glorot, he initialization, kaiming, symmetry breaking, vanishing gradients, exploding gradients]
practice:
  - q: "A ReLU layer has 512 inputs. What standard deviation does He initialisation use for its weights?"
    solution: "He (Kaiming normal, fan-in): std = √(2 / fan_in) = √(2/512) = √0.00390625 = 0.0625."
  - q: "Why does initialising all weights to zero fail, even though gradients are non-zero for the output layer?"
    solution: "All hidden units in a layer compute the same output and receive the same gradient, so they stay identical after every update (symmetry). The layer behaves like a single unit regardless of width. With ReLU and zero weights, hidden activations and their gradients are even exactly zero. Random initialisation breaks the symmetry."
  - q: "Each layer multiplies activation variance by n·Var(w)·c, where c = 1/2 for ReLU. With n = 256 and std(w) = 0.1, what happens after 20 layers?"
    solution: "Factor per layer = 256 · 0.01 · 0.5 = 1.28. After 20 layers: 1.28²⁰ ≈ 140, so activation variance explodes (std grows ~12×). He init chooses Var(w) = 2/n so the factor is exactly 1."
interview:
  - q: "Derive the idea behind Xavier/He initialisation."
    a: "For z = Σᵢ wᵢ xᵢ with independent zero-mean weights and inputs, Var(z) = n_in · Var(w) · E[x²]. To keep the forward signal's variance constant across layers, set n_in · Var(w) · (activation gain) = 1. For tanh/linear (gain ≈ 1 near zero) this gives Var(w) = 1/n_in; Glorot averaged forward and backward constraints: Var(w) = 2/(n_in + n_out). For ReLU, half the inputs are zeroed so E[x²] is halved, giving He: Var(w) = 2/n_in. Keeping variance stable avoids vanishing or exploding activations and gradients in deep nets."
  - q: "Do initialisation choices still matter with batch norm and residual connections?"
    a: "Less critically, but yes. Normalisation layers rescale activations, making networks robust to initial scale, and residual connections give gradients a direct path. However, initialisation still affects early training stability and speed: e.g. zero-initialising the last layer (or last norm's gamma) of each residual block so blocks start as identity (Fixup, 'zero-init residual'), scaling residual branches by 1/√(2·depth) in GPT-2-style transformers, small init for output/embedding layers, and setting the final classification bias to log-priors for imbalanced data."
quiz:
  - kind: mcq
    prompt: "Initialising all weights to the same constant causes:"
    options: ["Faster training", "Symmetry: units in a layer learn identical features", "Exploding gradients always", "Better generalisation"]
    answer: 1
    explanation: "Random init breaks symmetry."
  - kind: mcq
    prompt: "He initialisation is designed for:"
    options: ["Sigmoid", "ReLU-family activations", "Softmax outputs", "Decision trees"]
    answer: 1
    explanation: "Var(w) = 2 / fan_in compensates for ReLU zeroing half the inputs."
  - kind: numeric
    prompt: "Xavier/Glorot variance for a layer with fan_in = 300 and fan_out = 100? (4 decimals)"
    answer: 0.005
    tolerance: 0.0001
    explanation: "2 / (300 + 100)."
  - kind: mcq
    prompt: "For a binary classifier with 1% positives, a good initial output bias is:"
    options: ["0", "log(0.01/0.99) ≈ −4.6", "1", "Random"]
    answer: 1
    explanation: "Starts predictions at the base rate, avoiding a large initial loss."
---

## [overview] What is weight initialisation?

Before training, every weight needs a starting value. Initialisation determines whether:

- Units in a layer **differ** from each other (symmetry breaking).
- Activations and gradients keep a **stable scale** through many layers (neither vanishing nor exploding).

Standard schemes (fan_in = inputs to a layer, fan_out = outputs):

| Scheme | Variance | Use with |
|---|---|---|
| **Xavier / Glorot** | $\frac{2}{\text{fan\_in} + \text{fan\_out}}$ (uniform limit $\sqrt{6/(\text{in}+\text{out})}$) | tanh, sigmoid, linear |
| **LeCun** | $\frac{1}{\text{fan\_in}}$ | SELU, linear |
| **He / Kaiming** | $\frac{2}{\text{fan\_in}}$ | ReLU, Leaky ReLU, GELU |
| **Orthogonal** | orthogonal matrix × gain | RNNs, very deep nets |
| Biases | 0 (or small constants; log-prior for outputs) | — |

PyTorch's `nn.Linear` defaults to a Kaiming-uniform variant; `nn.init.kaiming_normal_`, `xavier_uniform_`, `orthogonal_` set them explicitly.

## [why] Why this matters for AI engineers

- Bad initialisation makes deep networks **train slowly, diverge to NaN, or not learn at all** — and it's a common cause when custom architectures misbehave.
- Large-model recipes (GPT, ViT) include **specific initialisation scalings**; reproducing or modifying them requires understanding why.
- Output-bias tricks speed up training on **imbalanced data** and reduce initial loss spikes.

## [intuition] The intuition

A whisper passed through 50 people: if everyone speaks slightly quieter than they heard, the message fades to nothing (vanishing); if everyone speaks slightly louder, it becomes a roar (exploding). Good initialisation makes each layer pass on the signal at the same volume. And if everyone starts with identical instructions (identical weights), they'll all do the same job forever — the team needs different starting points.

## [technical] How it works

### Variance propagation

For a pre-activation $z = \sum_{i=1}^{n} w_i x_i$ with independent zero-mean weights:

$$\operatorname{Var}(z) = n \operatorname{Var}(w)\, \mathbb{E}[x^2]$$

- tanh/linear near 0: $\mathbb{E}[x^2] \approx \operatorname{Var}(z_{\text{prev}})$ → keep $n \operatorname{Var}(w) = 1$.
- ReLU: $\mathbb{E}[x^2] = \tfrac{1}{2}\operatorname{Var}(z_{\text{prev}})$ → keep $n \operatorname{Var}(w) = 2$ (He).

The backward pass has the same structure with fan_out; Glorot's compromise averages both.

After $L$ layers the scale changes by $(n \operatorname{Var}(w) \cdot c)^{L}$ — exponential in depth, so small errors compound.

### Symmetry breaking

Identical weights → identical activations and gradients for every unit in a layer → they stay identical. Random values (from the variance above) break this.

### Special cases

- **Output layer bias**: for classification with class priors $\pi$, set $b = \log \pi$ (softmax) or $\log(\pi / (1 - \pi))$ (sigmoid).
- **Residual networks**: zero-init the last layer/norm gain of each residual block so blocks start as identity; GPT-2 scales residual projection weights by $1/\sqrt{2N}$ for $N$ layers.
- **Embeddings**: small normal (std ≈ 0.02 in many transformers).
- **RNNs**: orthogonal recurrent matrices; LSTM forget-gate bias ≈ 1.

### Diagnosing initialisation

Log per-layer activation mean/std and gradient norms at step 0: they should be roughly constant across layers. Initial loss should match the "uninformed" value (≈ $\ln C$ for C balanced classes).

## [simple] A simple program to start with

The starting weights must not be too small or too big.

```python
def signal_after_layers(weight, layers=10):
    signal = 1
    for layer in range(layers):
        signal = signal * weight
    return signal

print("Weight 0.5:", signal_after_layers(0.5))
print("Weight 1.0:", signal_after_layers(1.0))
print("Weight 2.0:", signal_after_layers(2.0))
```

```output
Weight 0.5: 0.0009765625
Weight 1.0: 1.0
Weight 2.0: 1024.0
```

**What it does:** After 10 layers, a small weight has nearly removed the signal, and a big weight has made it huge. Good starting values keep the signal about the same size.

## [example] Worked example: variance after 10 layers

ReLU network, width 256, 10 layers, inputs with unit variance.

| Weight std | Factor per layer $n \operatorname{Var}(w)/2$ | Scale after 10 layers |
|---|---|---|
| 0.01 | 256 · 0.0001 / 2 = 0.0128 | 0.0128¹⁰ ≈ 1e−19 (vanished) |
| 0.1 | 256 · 0.01 / 2 = 1.28 | 1.28¹⁰ ≈ 11.8 |
| He: $\sqrt{2/256} = 0.0884$ | 1.0 | 1.0 (stable) |

Initial loss check: 10 balanced classes → expected initial cross-entropy $\ln 10 = 2.30$. If you see 15.0, logits are far too large — initialisation (or input scaling) is wrong.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(0)
relu = lambda z: np.maximum(0, z)

# Forward signal through 30 layers for different initialisations
def activation_stds(init_std_fn, act=relu, depth=30, width=256, n=1000):
    x = rng.normal(size=(n, width))
    stds = []
    for _ in range(depth):
        W = rng.normal(0, init_std_fn(width, width), (width, width))
        x = act(x @ W)
        stds.append(x.std())
    return stds
schemes = {
    "std 0.01": lambda i, o: 0.01,
    "std 0.1": lambda i, o: 0.1,
    "Xavier (for tanh)": lambda i, o: np.sqrt(2 / (i + o)),
    "He (for ReLU)": lambda i, o: np.sqrt(2 / i),
}
print(f"{'ReLU network init':20s} std at layers 1 / 10 / 30")
for name, fn in schemes.items():
    s = activation_stds(fn)
    print(f"{name:20s} {s[0]:.3g} / {s[9]:.3g} / {s[29]:.3g}")
s = activation_stds(lambda i, o: np.sqrt(2 / (i + o)), act=np.tanh)
print(f"{'Xavier with tanh':20s} {s[0]:.3g} / {s[9]:.3g} / {s[29]:.3g}")

print("He std for fan_in 512:", np.sqrt(2 / 512), "| Xavier variance (300, 100):", 2 / 400)

# Symmetry: zero / constant init makes all hidden units identical
X, y = load_digits(return_X_y=True)
X = StandardScaler().fit_transform(X)
Y = np.eye(10)[y]
def train(W1, W2, epochs=100, lr=0.5):
    for _ in range(epochs):
        H = np.tanh(X @ W1)
        logits = H @ W2
        P = np.exp(logits - logits.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / len(y)
        dW2 = H.T @ G
        dH = G @ W2.T * (1 - H ** 2)
        dW1 = X.T @ dH
        W1 -= lr * dW1
        W2 -= lr * dW2
    H = np.tanh(X @ W1)
    return np.mean((H @ W2).argmax(1) == y), np.mean(np.std(H, axis=1))   # accuracy, spread across units
for name, W1, W2 in [("constant 0.05", np.full((64, 32), 0.05), np.full((32, 10), 0.05)),
                     ("random Xavier", rng.normal(0, np.sqrt(2 / 96), (64, 32)), rng.normal(0, np.sqrt(2 / 42), (32, 10)))]:
    acc, spread = train(W1.copy(), W2.copy())
    print(f"\n{name:14s}: training accuracy {acc:.3f}, mean spread between hidden units {spread:.4f}")
print("constant init: every hidden unit computes the same value (spread 0), so 32 units act like 1")

# Initial loss sanity check and output-bias initialisation for imbalance
logits_good = rng.normal(0, 0.01, (1000, 10))
logits_bad = rng.normal(0, 10, (1000, 10))
def ce(logits, labels):
    l = logits - logits.max(1, keepdims=True)
    logp = l - np.log(np.exp(l).sum(1, keepdims=True))
    return -logp[np.arange(len(labels)), labels].mean()
labels = rng.integers(0, 10, 1000)
print(f"\ninitial loss with small logits {ce(logits_good, labels):.2f} (ln 10 = {np.log(10):.2f}); with huge logits {ce(logits_bad, labels):.2f}")
p = 0.01
yb = (rng.random(10_000) < p).astype(float)
for b in [0.0, np.log(p / (1 - p))]:
    prob = 1 / (1 + np.exp(-b))
    bce = -np.mean(yb * np.log(prob) + (1 - yb) * np.log(1 - prob))
    print(f"output bias {b:6.2f}: initial predicted prob {prob:.3f}, initial BCE {bce:.3f}")
```

## [mistakes] Common mistakes

- **Zero or constant weight initialisation** for hidden layers.
- **Xavier with ReLU deep stacks** (signal shrinks) or **He with tanh** (saturation).
- **Ignoring the initial loss** — a value far above $\ln C$ signals broken scales.
- **Custom layers left with arbitrary init** (e.g. `torch.randn` without scaling).
- **Not initialising output bias** for heavily imbalanced targets.

## [summary] Key takeaways

- Initialisation must break symmetry and keep activation/gradient variance stable across layers.
- Var(z) = fan_in · Var(w) · E[x²]: Xavier (≈ 1/fan) for tanh/linear, He (2/fan_in) for ReLU.
- Normalisation and residuals reduce sensitivity, but special inits (zero-init residuals, scaled projections, log-prior biases) still help.
- Check per-layer statistics and the initial loss before long training runs.
