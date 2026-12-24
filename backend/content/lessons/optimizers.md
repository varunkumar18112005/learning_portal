---
slug: optimizers
summary: Momentum, RMSProp, Adam and AdamW improve on plain SGD by remembering past gradients and adapting step sizes per parameter. Adam(W) is the default optimiser for transformers and most deep learning.
difficulty: intermediate
minutes: 45
prerequisites: [sgd]
visualizations: [optimizers, gradient-descent]
next: learning-rates
tags: [optimization, momentum, rmsprop, adam, adamw, nesterov, adaptive]
practice:
  - q: "With momentum β = 0.9 and a constant gradient g, what does the velocity v = βv + g converge to? What does that imply for the effective step size?"
    solution: "Steady state v = 0.9v + g → v = 10g. The effective step is 10× larger than plain SGD with the same learning rate along consistent directions."
  - q: "Compute Adam's first step for a parameter with gradient g = 0.5, β1 = 0.9, β2 = 0.999, lr = 0.001, ε ≈ 0."
    solution: "m = 0.05, v = 0.00025. Bias-corrected: m̂ = 0.05/0.1 = 0.5, v̂ = 0.00025/0.001 = 0.25. Step = 0.001·0.5/√0.25 = 0.001. Adam's first step has size ≈ lr regardless of the gradient's scale."
  - q: "Why is AdamW preferred over Adam with L2 regularisation added to the loss?"
    solution: "With Adam, an L2 term's gradient is divided by √v like every other gradient, so parameters with large gradients get less regularisation. AdamW applies weight decay directly to the weights (w ← w − lr·λ·w), decoupled from the adaptive scaling, giving consistent regularisation and better generalisation."
interview:
  - q: "Explain how Adam works."
    a: "Adam keeps two exponential moving averages per parameter: m, the mean of gradients (momentum, β1 ≈ 0.9), and v, the mean of squared gradients (β2 ≈ 0.999). Both start at zero, so they are bias-corrected by dividing by (1 − βᵗ). The update is θ ← θ − lr·m̂/(√v̂ + ε): momentum smooths the direction, and dividing by the RMS gradient gives each parameter its own step size, larger for rarely-updated or small-gradient parameters, smaller for noisy ones."
  - q: "When might SGD with momentum beat Adam?"
    a: "On some computer-vision tasks (e.g. ResNets on ImageNet), well-tuned SGD + momentum with a good schedule has historically generalised slightly better than Adam. Adam converges faster and needs less tuning, and it is the clear standard for transformers, where gradient scales differ wildly across parameters. Memory is another factor: Adam stores two extra values per parameter."
quiz:
  - kind: mcq
    prompt: "Momentum mainly helps by:"
    options: ["Reducing memory use", "Accelerating along consistent directions and damping oscillations", "Removing the need for a learning rate", "Making the loss convex"]
    answer: 1
    explanation: "It averages recent gradients."
  - kind: mcq
    prompt: "RMSProp divides each gradient by:"
    options: ["The number of steps", "A running RMS of that parameter's recent gradients", "The batch size", "The loss value"]
    answer: 1
    explanation: "Per-parameter adaptive step sizes."
  - kind: mcq
    prompt: "Adam's bias correction is needed because:"
    options: ["The moving averages start at zero and are biased toward zero early on", "Gradients are biased", "The loss is non-convex", "ε is too small"]
    answer: 0
    explanation: "Dividing by 1 − βᵗ fixes the early underestimate."
  - kind: numeric
    prompt: "Momentum with β = 0.99: by what factor is the steady-state step larger than plain SGD for a constant gradient?"
    answer: 100
    tolerance: 0
    explanation: "1/(1 − β)."
  - kind: mcq
    prompt: "AdamW differs from Adam by:"
    options: ["Using no momentum", "Decoupling weight decay from the adaptive gradient update", "Using a larger ε", "Only working with CNNs"]
    answer: 1
    explanation: "Decay applied directly to weights."
---

## [overview] What are optimisers?

An **optimiser** is the rule that turns gradients into parameter updates. Plain SGD uses $\theta\leftarrow\theta - \eta\,\mathbf{g}$. Modern optimisers add two ideas:

1. **Momentum**: remember the direction you've been moving and keep going.
2. **Adaptive learning rates**: give each parameter its own step size based on the history of its gradients.

| Optimiser | Momentum | Adaptive | Typical use |
|---|---|---|---|
| SGD | – | – | baselines, convex problems |
| SGD + momentum / Nesterov | ✓ | – | CNNs for vision |
| AdaGrad | – | ✓ | sparse features (older NLP) |
| RMSProp | – | ✓ | RNNs, RL |
| **Adam / AdamW** | ✓ | ✓ | transformers, LLMs, the default |

## [why] Why this matters for AI engineers

- **AdamW is the default** for fine-tuning and pre-training transformers; you'll set its learning rate, betas, epsilon and weight decay constantly.
- Optimiser choice changes **how fast** models train and sometimes **how well** they generalise.
- **Memory**: Adam stores two extra tensors per parameter (3× the parameter memory, plus gradients). For a 7B-parameter model that's tens of gigabytes, which motivates 8-bit optimisers, ZeRO sharding and Adafactor.
- Debugging divergence or plateaus often means adjusting optimiser hyperparameters.

## [intuition] The intuition

**Momentum** is a heavy ball rolling downhill. In a long narrow valley, plain SGD bounces between the steep walls and creeps along the floor. The ball's inertia cancels the side-to-side bouncing and builds up speed along the valley floor.

**Adaptive methods** are like walking on terrain where some directions are steep and others nearly flat. Instead of one stride length, you take small steps in steep, noisy directions and large steps in gentle ones. Adam does both: it rolls like a ball and adjusts its stride per direction.

::viz[optimizers]

Race SGD, momentum, RMSProp and Adam on the same surface in the simulation and watch how differently they travel.

## [technical] How it works

### SGD with momentum

$$\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \theta_t = \theta_{t-1} - \eta\,\mathbf{v}_t$$

With $\beta = 0.9$, the velocity is an exponentially weighted sum of the last ~10 gradients; along a consistent direction the effective step is $\eta/(1-\beta)$. **Nesterov momentum** evaluates the gradient at the look-ahead point $\theta - \eta\beta\mathbf{v}$, which corrects overshooting slightly earlier.

### RMSProp

$$\mathbf{s}_t = \rho\,\mathbf{s}_{t-1} + (1 - \rho)\,\mathbf{g}_t^2, \qquad \theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{\mathbf{s}_t} + \epsilon}\,\mathbf{g}_t$$

(squares and division are element-wise). Each parameter's step is normalised by its recent gradient magnitude. AdaGrad is similar but sums all past squared gradients, so its steps shrink forever.

### Adam

$$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \qquad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$

$$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$, $\eta = 10^{-3}$ (often $10^{-4}$–$3\times10^{-4}$ for transformers; LLM training often uses $\beta_2 = 0.95$ for stability).

Because the update is a ratio, its size is roughly $\eta$ regardless of the gradient's scale, which makes Adam robust to badly scaled parameters.

### AdamW

Weight decay applied directly to the weights, separately from the adaptive step:

$$\theta_t = \theta_{t-1} - \eta\left(\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda\,\theta_{t-1}\right)$$

Typical $\lambda$: 0.01–0.1. Biases and normalisation weights are usually excluded from decay.

### Newer options

**Lion** (sign-based, less memory), **Adafactor** (factorised second moments, much less memory), **Shampoo/SOAP** (approximate second-order), **8-bit Adam** (quantised states).

## [simple] A simple program to start with

An optimizer decides how to take each step. Momentum remembers its speed, like a rolling ball.

```python
def slope(x):
    return 2 * (x - 5)

x = 0
for step in range(20):
    x = x - 0.02 * slope(x)
print("Plain steps:", round(x, 2))

x = 0
speed = 0
for step in range(20):
    speed = 0.7 * speed - 0.02 * slope(x)
    x = x + speed
print("With momentum:", round(x, 2))
```

```output
Plain steps: 2.79
With momentum: 5.01
```

**What it does:** The best answer is 5. After the same number of steps, momentum is closer because it builds up speed when it keeps going the same way.

## [example] Worked example: Adam's first two steps

Parameter with gradients $g_1 = 0.5$, $g_2 = 0.3$; $\eta = 0.001$.

Step 1:
- $m = 0.1\times0.5 = 0.05$, $v = 0.001\times0.25 = 0.00025$.
- $\hat m = 0.05/0.1 = 0.5$, $\hat v = 0.00025/0.001 = 0.25$.
- Update $= 0.001\times0.5/0.5 = 0.001$.

Step 2:
- $m = 0.9\times0.05 + 0.1\times0.3 = 0.075$; $\hat m = 0.075/0.19 \approx 0.395$.
- $v = 0.999\times0.00025 + 0.001\times0.09 = 0.00033975$; $\hat v = 0.00033975/0.001999\approx0.170$.
- Update $= 0.001\times0.395/0.412\approx0.00096$.

If every gradient were 100× larger, the updates would be identical: Adam is invariant to gradient scale.

## [python_full] Full program (longer)

```python
import numpy as np

# An ill-conditioned valley: f(x, y) = 0.5 * (x^2 + 50 y^2)
def grad(p):
    return np.array([p[0], 50 * p[1]])
def f(p):
    return 0.5 * (p[0] ** 2 + 50 * p[1] ** 2)

def run(name, steps=150):
    p = np.array([-8.0, 1.0])
    v = np.zeros(2)
    m = np.zeros(2)
    s = np.zeros(2)
    for t in range(1, steps + 1):
        g = grad(p)
        if name == "sgd":
            p -= 0.03 * g
        elif name == "momentum":
            v = 0.9 * v + g
            p -= 0.01 * v
        elif name == "rmsprop":
            s = 0.9 * s + 0.1 * g**2
            p -= 0.1 * g / (np.sqrt(s) + 1e-8)
        elif name == "adam":
            m = 0.9 * m + 0.1 * g
            s = 0.999 * s + 0.001 * g**2
            mh, sh = m / (1 - 0.9**t), s / (1 - 0.999**t)
            p -= 0.3 * mh / (np.sqrt(sh) + 1e-8)
    return f(p)

for name in ("sgd", "momentum", "rmsprop", "adam"):
    print(f"{name:9s} loss after 150 steps: {run(name):.2e}")

# Adam's update size is invariant to gradient scale
def adam_first_steps(gs, lr=0.001):
    m = v = 0.0
    out = []
    for t, g in enumerate(gs, 1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        out.append(lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8))
    return np.round(out, 6)

print("grads 0.5, 0.3     ->", adam_first_steps([0.5, 0.3]))
print("grads 50, 30 (100x) ->", adam_first_steps([50, 30]))
```

## [mistakes] Common mistakes

- **Using Adam's default 1e-3 learning rate for fine-tuning transformers**; typical values are 1e-5 to 5e-5 for full fine-tuning.
- **Adding L2 to the loss with Adam** instead of using AdamW's decoupled weight decay.
- **Applying weight decay to biases and LayerNorm parameters.**
- **Forgetting optimiser state when resuming training**: restore the moments, not just the weights.
- **Ignoring optimiser memory** when sizing GPUs.

## [summary] Key takeaways

- Momentum averages gradients to speed up consistent directions and damp oscillations.
- RMSProp and AdaGrad give each parameter an adaptive step size.
- Adam = momentum + RMSProp + bias correction; AdamW adds decoupled weight decay and is the transformer default.
- Optimiser state costs memory; tune the learning rate first, then betas and decay.
