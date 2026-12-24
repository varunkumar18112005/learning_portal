---
slug: activation-functions
summary: Activation functions add the nonlinearity that lets neural networks learn complex functions. Learn sigmoid, tanh, ReLU and its variants (Leaky ReLU, ELU), GELU and SiLU/Swish used in transformers, softmax for outputs — their formulas, derivatives, ranges, and how they affect vanishing gradients, dead neurons and training speed.
difficulty: beginner
minutes: 35
prerequisites: [artificial-neurons, derivatives]
visualizations: [activation-functions]
next: feedforward-networks
tags: [activation functions, relu, sigmoid, tanh, gelu, swish, softmax, vanishing gradient, dying relu]
practice:
  - q: "Compute sigmoid(0), its derivative at 0, and explain why stacking 10 sigmoid layers can make early-layer gradients tiny."
    solution: "σ(0) = 0.5, σ'(0) = σ(0)(1 − σ(0)) = 0.25, which is the maximum of σ'. Backpropagation multiplies one activation derivative per layer, so through 10 sigmoid layers the gradient is scaled by at most 0.25¹⁰ ≈ 9.5 × 10⁻⁷ (times the weights) — the vanishing-gradient problem."
  - q: "Compute softmax([2, 1, 0]) to 3 decimals."
    solution: "exp: 7.389, 2.718, 1.0; sum = 11.107. Softmax = (0.665, 0.245, 0.090)."
  - q: "During training, 40% of a layer's ReLU units output zero for every input. What happened and how can you fix it?"
    solution: "Dying ReLUs: large negative biases or weights (often after a too-large learning-rate update) push pre-activations below zero for all inputs, so the gradient is 0 and the units never recover. Fixes: lower learning rate, proper He initialisation, Leaky ReLU/ELU/GELU, normalisation layers, and checking for bad input scaling."
interview:
  - q: "Why did ReLU replace sigmoid and tanh in hidden layers?"
    a: "Sigmoid and tanh saturate: for large |z| their derivatives approach 0, and sigmoid's derivative is at most 0.25, so gradients vanish through many layers and training is slow. Sigmoid is also not zero-centred. ReLU = max(0, z) has derivative 1 for positive inputs (no saturation), is cheap to compute, and produces sparse activations, enabling much faster training of deep networks. Its downside — dead units for negative inputs — is addressed by variants like Leaky ReLU, ELU and smooth versions like GELU/SiLU."
  - q: "Which activations do transformers use, and which output activations go with which tasks?"
    a: "Transformer feed-forward blocks typically use GELU (BERT, GPT-2) or SiLU/Swish-based gated variants like SwiGLU (LLaMA, PaLM), which are smooth and slightly non-monotonic, and empirically train better at scale. Output layers: none (linear) for regression, sigmoid for binary or multi-label classification, softmax for multi-class (mutually exclusive) classification, often fused into the loss (BCEWithLogits, CrossEntropy) for numerical stability."
quiz:
  - kind: mcq
    prompt: "ReLU(z) equals:"
    options: ["1/(1+e^−z)", "max(0, z)", "tanh(z)", "z²"]
    answer: 1
    explanation: "Gradient 1 for z > 0, 0 for z < 0."
  - kind: numeric
    prompt: "Maximum value of the sigmoid's derivative?"
    answer: 0.25
    tolerance: 0.001
    explanation: "At z = 0."
  - kind: mcq
    prompt: "Softmax outputs:"
    options: ["Independent probabilities per class", "A probability distribution summing to 1", "Values in [−1, 1]", "Binary labels"]
    answer: 1
    explanation: "For mutually exclusive classes."
  - kind: mcq
    prompt: "tanh differs from sigmoid in that it is:"
    options: ["Not differentiable", "Zero-centred with range (−1, 1)", "Unbounded", "Piecewise linear"]
    answer: 1
    explanation: "tanh(z) = 2σ(2z) − 1."
  - kind: mcq
    prompt: "For multi-label classification (several tags can be true), the output activation is:"
    options: ["Softmax", "Sigmoid per output", "ReLU", "Linear"]
    answer: 1
    explanation: "Independent probabilities."
---

## [overview] What are activation functions?

An activation function $\phi$ transforms a neuron's pre-activation $z = w^\top x + b$ into its output $a = \phi(z)$. Without nonlinear activations, a network of any depth is a single linear function.

| Activation | Formula | Range | Derivative | Typical use |
|---|---|---|---|---|
| Sigmoid | $\sigma(z) = \frac{1}{1 + e^{-z}}$ | (0, 1) | $\sigma(1 - \sigma)$, max 0.25 | binary/multi-label outputs, gates |
| Tanh | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | (−1, 1) | $1 - \tanh^2$ | RNN states, zero-centred hidden units |
| ReLU | $\max(0, z)$ | [0, ∞) | 1 if $z > 0$ else 0 | default for MLPs and CNNs |
| Leaky ReLU | $\max(\alpha z, z)$, α ≈ 0.01 | ℝ | 1 or α | avoid dead units |
| ELU | $z$ if $z > 0$ else $\alpha(e^z - 1)$ | (−α, ∞) | smooth | smoother ReLU |
| GELU | $z \cdot \Phi(z)$ | ≈ (−0.17, ∞) | smooth | BERT, GPT, ViT |
| SiLU / Swish | $z \cdot \sigma(z)$ | ≈ (−0.28, ∞) | smooth | EfficientNet; SwiGLU in LLaMA |
| Softmax | $\frac{e^{z_k}}{\sum_j e^{z_j}}$ | simplex | Jacobian | multi-class outputs, attention |

## [why] Why this matters for AI engineers

- The choice of activation affects **trainability** (vanishing/exploding gradients, dead units), **speed** and **accuracy**.
- **Output activations must match the loss and task** — a frequent source of bugs (double softmax, sigmoid with CrossEntropyLoss).
- **Softmax** is everywhere: classification heads, attention weights, LLM next-token probabilities (with temperature).
- Knowing GELU/SwiGLU helps when reading or modifying transformer architectures.

## [intuition] The intuition

Activations are the "bends" in the function. ReLU is a hinge: flat on one side, straight on the other — combine many hinges at different positions and you can trace any curve. Sigmoid is a soft switch that saturates: push it far enough and it barely responds, which is why gradients die in deep stacks of sigmoids. Softmax turns a list of scores into a vote share that sums to 100%.

## [technical] How it works

### Vanishing and exploding gradients

Backprop multiplies, per layer, a weight matrix and the activation derivative: $\delta^{(l)} = (W^{(l+1)\top} \delta^{(l+1)}) \odot \phi'(z^{(l)})$. With sigmoid ($\phi' \le 0.25$) or saturated tanh, the product shrinks exponentially with depth. ReLU's derivative of 1 (for active units) preserves gradient magnitude, combined with good initialisation (He) and normalisation.

### Dead ReLUs

If $z < 0$ for all inputs, the unit's gradient is 0 forever. Caused by large learning rates or bad initialisation. Leaky ReLU, ELU and GELU have non-zero gradients for negative inputs.

### Smooth modern activations

**GELU** weights inputs by their probability under a Gaussian: $z\,\Phi(z)$; approximated by $0.5 z (1 + \tanh[\sqrt{2/\pi}(z + 0.044715 z^3)])$. **SiLU** $= z\sigma(z)$. **Gated** variants (GLU, SwiGLU: $\text{SiLU}(xW) \odot xV$) power LLaMA-style feed-forward layers.

### Softmax details

- Invariant to adding a constant: compute as $\text{softmax}(z - \max z)$ for numerical stability.
- **Temperature**: $\text{softmax}(z / T)$; $T < 1$ sharpens, $T > 1$ flattens — the LLM sampling temperature.
- Pair with cross-entropy; frameworks fuse them (`nn.CrossEntropyLoss` takes raw logits).

### Choosing activations

| Layer | Choice |
|---|---|
| hidden (MLP/CNN) | ReLU (default), Leaky ReLU/GELU if issues |
| transformers | GELU or SwiGLU |
| RNN cells | tanh (states), sigmoid (gates) |
| output: regression | linear (or softplus for positive targets) |
| output: binary / multi-label | sigmoid (logits + BCEWithLogitsLoss) |
| output: multi-class | softmax (logits + CrossEntropyLoss) |

## [simple] A simple program to start with

An activation function decides what a neuron passes on.

```python
import math

def relu(x):
    return max(0, x)

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

for x in [-3, 0, 3]:
    print("x =", x, "| relu:", relu(x), "| sigmoid:", round(sigmoid(x), 2))
```

```output
x = -3 | relu: 0 | sigmoid: 0.05
x = 0 | relu: 0 | sigmoid: 0.5
x = 3 | relu: 3 | sigmoid: 0.95
```

**What it does:** **ReLU** changes negative numbers to 0 and keeps the others. **Sigmoid** squeezes any number into the range 0 to 1, so you can read it as a chance.

## [example] Worked example: activation values and gradients

For $z = (-2, 0, 2)$:

| | z = −2 | z = 0 | z = 2 |
|---|---|---|---|
| sigmoid | 0.119 | 0.5 | 0.881 |
| sigmoid' | 0.105 | 0.25 | 0.105 |
| tanh | −0.964 | 0 | 0.964 |
| tanh' | 0.071 | 1 | 0.071 |
| ReLU | 0 | 0 | 2 |
| ReLU' | 0 | 0 (by convention) | 1 |
| GELU | −0.046 | 0 | 1.954 |

Softmax of (2, 1, 0) = (0.665, 0.245, 0.090); with temperature T = 0.5 → softmax(4, 2, 0) = (0.867, 0.117, 0.016).

## [python_full] Full program (longer)

```python
import math
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))
relu = lambda z: np.maximum(0, z)
leaky = lambda z, a=0.01: np.where(z > 0, z, a * z)
elu = lambda z, a=1.0: np.where(z > 0, z, a * (np.exp(z) - 1))
gelu = lambda z: z * 0.5 * (1 + np.vectorize(math.erf)(z / np.sqrt(2)))
silu = lambda z: z * sigmoid(z)
def softmax(z, T=1.0):
    z = np.asarray(z, dtype=float) / T
    e = np.exp(z - z.max())
    return e / e.sum()

# Worked example table
z = np.array([-2.0, 0.0, 2.0])
for name, f in [("sigmoid", sigmoid), ("tanh", np.tanh), ("ReLU", relu), ("LeakyReLU", leaky), ("ELU", elu), ("GELU", gelu), ("SiLU", silu)]:
    h = 1e-5
    grad = (f(z + h) - f(z - h)) / (2 * h)                       # numerical derivative
    print(f"{name:9s} values {np.round(f(z), 3)}  derivatives {np.round(grad, 3)}")
print("(at the kink z = 0, a numerical derivative of ReLU averages both sides and gives 0.5; frameworks use 0)")
print("softmax(2,1,0):", softmax([2, 1, 0]).round(3), "| T=0.5:", softmax([2, 1, 0], 0.5).round(3), "| T=2:", softmax([2, 1, 0], 2).round(3))
print("stable softmax of huge logits:", softmax([1000, 999, 998]).round(3))

# Vanishing gradients: gradient magnitude reaching the first layer of a deep network
rng = np.random.default_rng(0)
def first_layer_grad(act, d_act, depth=20, width=64, init_scale=1.0):
    x = rng.normal(size=width)
    acts, zs = [x], []
    Ws = [rng.normal(0, init_scale / np.sqrt(width), (width, width)) for _ in range(depth)]
    for W in Ws:
        zs.append(W @ acts[-1])
        acts.append(act(zs[-1]))
    delta = np.ones(width)                                        # gradient arriving from the loss
    for W, zl in zip(reversed(Ws), reversed(zs)):
        delta = W.T @ (delta * d_act(zl))
    return np.linalg.norm(delta)
print("\ngradient norm at layer 1 of a 20-layer network:")
print(f"  sigmoid (Xavier-like init): {first_layer_grad(sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))):.2e}")
print(f"  tanh    (Xavier-like init): {first_layer_grad(np.tanh, lambda z: 1 - np.tanh(z) ** 2):.2e}")
print(f"  ReLU    (He init):          {first_layer_grad(relu, lambda z: (z > 0).astype(float), init_scale=np.sqrt(2)):.2e}")

# Dying ReLU: a large negative bias shift kills units
X = rng.normal(size=(1000, 32))
W = rng.normal(0, np.sqrt(2 / 32), (32, 128))
for shift in [0.0, -2.0, -5.0]:
    dead = np.mean(np.all(relu(X @ W + shift) == 0, axis=0))
    print(f"bias {shift:+.0f}: {dead:.0%} of ReLU units dead | Leaky ReLU units dead: {np.mean(np.all(leaky(X @ W + shift) == 0, axis=0)):.0%}")

# Sigmoid vs softmax outputs: multi-label vs multi-class
logits = np.array([2.0, 1.5, -1.0])
print("\nmulti-label (sigmoid each):", sigmoid(logits).round(3), "sum", sigmoid(logits).sum().round(3))
print("multi-class (softmax):    ", softmax(logits).round(3), "sum", softmax(logits).sum().round(3))
```

## [mistakes] Common mistakes

- **Sigmoid/tanh in deep hidden stacks** without normalisation → vanishing gradients.
- **Applying softmax before CrossEntropyLoss** (which expects logits) → double softmax, poor training.
- **Softmax for multi-label tasks** (classes aren't exclusive) — use sigmoids.
- **ReLU output for a target that can be negative.**
- **Naive softmax implementation** overflowing with large logits — subtract the max.
- **Ignoring dead units** after aggressive learning rates.

## [summary] Key takeaways

- Activations provide nonlinearity; their derivatives control gradient flow.
- ReLU is the default hidden activation; GELU/SwiGLU dominate transformers; sigmoid/tanh live on in gates and outputs.
- Sigmoid/tanh saturate (vanishing gradients); ReLU can die (use Leaky/ELU/GELU).
- Match the output activation to the task and loss: linear, sigmoid, or softmax (with temperature for sampling).
