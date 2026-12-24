---
slug: backpropagation
summary: Backpropagation computes the gradient of the loss with respect to every weight in a neural network by applying the chain rule backwards through the computation graph, at roughly the cost of one forward pass.
difficulty: intermediate
minutes: 75
prerequisites: [chain-rule, partial-derivatives, matrix-multiplication, gradient-descent, artificial-neurons]
visualizations: [neural-network]
next: computational-graphs
tags: [neural networks, chain rule, autograd, computation graph, vanishing gradients]
practice:
  - q: "For f(x, y, z) = (x + y)·z at x = −2, y = 5, z = −4, run the forward pass and backpropagate to get ∂f/∂x, ∂f/∂y, ∂f/∂z."
    solution: "Forward: q = x + y = 3, f = q·z = −12. Backward: ∂f/∂f = 1; ∂f/∂z = q = 3; ∂f/∂q = z = −4; ∂q/∂x = ∂q/∂y = 1 so ∂f/∂x = ∂f/∂y = −4."
  - q: "A neuron computes a = σ(w·x + b) with w = 0.5, b = 0, x = 2 and loss L = (a − 1)²/2. Compute ∂L/∂w."
    solution: "z = 1, a = σ(1) ≈ 0.731. ∂L/∂a = a − 1 = −0.269. ∂a/∂z = a(1 − a) ≈ 0.197. ∂z/∂w = x = 2. ∂L/∂w = −0.269 · 0.197 · 2 ≈ −0.106."
  - q: "A linear layer Y = XW (X: B×d_in, W: d_in×d_out) receives upstream gradient G = ∂L/∂Y. Give ∂L/∂W and ∂L/∂X with their shapes."
    solution: "∂L/∂W = XᵀG (d_in × d_out, same shape as W). ∂L/∂X = GWᵀ (B × d_in, same shape as X). A quick check: gradients always have the shape of the thing they are with respect to."
  - q: "Why does backprop through 20 sigmoid layers tend to make early-layer gradients tiny?"
    solution: "Each layer multiplies the gradient by σ'(z) ≤ 0.25 (times the weights). Twenty such factors give at most 0.25²⁰ ≈ 10⁻¹², so early layers barely learn — the vanishing-gradient problem. ReLU, residual connections and normalisation fix this."
interview:
  - q: "Explain backpropagation to a junior engineer."
    a: "A network is a chain of simple operations. The forward pass computes the output and loss and caches intermediate values. The backward pass starts from dL/dL = 1 and moves backwards: each operation takes the gradient of the loss with respect to its output, multiplies it by its local derivative (using the cached values) to get the gradient with respect to its inputs, and passes that back. Where a value feeds several operations, the gradients add. Weights receive their gradient along the way, and an optimiser then updates them."
  - q: "Why reverse mode instead of forward mode automatic differentiation?"
    a: "Forward mode computes derivatives with respect to one input per pass — you would need millions of passes for millions of weights. Reverse mode computes the gradient of one scalar output (the loss) with respect to all inputs in one backward pass, costing a small constant multiple of the forward pass. Neural networks have one scalar loss and many parameters, so reverse mode wins."
  - q: "What is the memory cost of backprop and how do people reduce it?"
    a: "The backward pass needs the activations stored during the forward pass, so memory grows with depth × batch × sequence length. Reductions: gradient (activation) checkpointing (recompute some activations in the backward pass), mixed precision, smaller micro-batches with gradient accumulation, and sharding (ZeRO/FSDP)."
  - q: "How would you verify a hand-written backward pass?"
    a: "Gradient checking: compare the analytic gradient with central finite differences (f(θ+ε) − f(θ−ε))/2ε for a few parameters, in float64, checking a relative error below ~1e-6. Also test on tiny inputs and compare against autograd."
quiz:
  - kind: mcq
    prompt: "In the backward pass, when a variable is used by two downstream operations, its gradient is:"
    options: ["The maximum of the two", "The product of the two", "The sum of the two contributions", "Taken from the last one only"]
    answer: 2
    explanation: "Multivariate chain rule: contributions from all paths add."
  - kind: numeric
    prompt: "f = (x + y)·z with x = 1, y = 2, z = 3. What is ∂f/∂x?"
    answer: 3
    tolerance: 0.001
    explanation: "∂f/∂x = z · ∂(x+y)/∂x = 3 · 1 = 3."
  - kind: numeric
    prompt: "What is the maximum value of the sigmoid derivative σ'(z)?"
    answer: 0.25
    tolerance: 0.001
    explanation: "σ' = σ(1−σ) is maximised at σ = 0.5, giving 0.25."
  - kind: mcq
    prompt: "For Y = XW, the gradient ∂L/∂W given G = ∂L/∂Y is:"
    options: ["GXᵀ", "XᵀG", "WᵀG", "GWᵀ"]
    answer: 1
    explanation: "Shapes: Xᵀ is d_in×B and G is B×d_out, giving d_in×d_out — the shape of W."
  - kind: mcq
    prompt: "The gradient of ReLU(z) with respect to z for z < 0 is:"
    options: ["1", "z", "0", "undefined everywhere"]
    answer: 2
    explanation: "ReLU is flat (0) for negative inputs, so no gradient flows — the 'dying ReLU' issue if a unit is always negative."
  - kind: mcq
    prompt: "Why is reverse-mode differentiation used for training neural networks?"
    options: ["It needs no memory", "It computes all parameter gradients of a scalar loss in one backward pass", "It is exact while forward mode is approximate", "It avoids the chain rule"]
    answer: 1
    explanation: "One scalar output, many inputs — reverse mode's cost is independent of the number of parameters."
---

## [overview] Concept overview

Training a neural network with gradient descent requires $\partial L/\partial w$ for **every** weight — often billions of them. **Backpropagation** computes all of these gradients efficiently by applying the **chain rule** backwards through the network, reusing intermediate results so that the whole gradient costs only about as much as one or two forward passes.

Modern frameworks (PyTorch autograd, JAX) implement backpropagation automatically as **reverse-mode automatic differentiation** over a computation graph. `loss.backward()` *is* backpropagation.

## [problem] What problem does it solve?

A naive approach — nudge each weight slightly and measure how the loss changes (finite differences) — needs one forward pass **per weight**. For a 100-million-parameter model, that's 100 million forward passes for a single gradient step. Impossible.

Backpropagation exploits the network's structure: the loss depends on early weights only *through* later layers, so derivatives of later layers can be computed once and shared. Result: all gradients for the price of ~one extra pass.

## [why] Why should an AI Engineer learn it?

- It explains **why training fails**: vanishing/exploding gradients, dead ReLUs, NaNs, and why residual connections and normalisation work.
- It explains **memory usage**: activations are stored for the backward pass — why batch size and sequence length dominate GPU memory, and why gradient checkpointing helps.
- Writing custom layers, losses and CUDA kernels, or debugging `requires_grad`/`detach()` issues, requires understanding the backward pass.
- It's a classic interview question at every level.

## [easy] Easy explanation

Think of the network as an assembly line: input → layer 1 → layer 2 → … → output → loss. Each station does a simple operation.

When the final product is bad (high loss), we want to know **how much each station's settings contributed**. Backpropagation sends a "blame signal" backwards along the line:

1. The last station learns how the loss changes with its output.
2. It passes back to the previous station: "here's how the loss changes with *your* output" — computed by multiplying its own sensitivity by the blame it received.
3. Each station uses the blame to compute how its own knobs (weights) should change, and passes blame further back.

One backward sweep gives every knob its gradient.

## [simple] A simple program to start with

Backpropagation finds out how much each weight caused the mistake, and corrects it.

```python
x = 2
target = 10
weight = 1

for step in range(1, 6):
    prediction = weight * x
    error = prediction - target
    slope = 2 * error * x                # how the weight changes the loss
    weight = weight - 0.1 * slope
    print("step", step, "prediction", round(prediction, 2), "new weight", round(weight, 2))
```

```output
step 1 prediction 2 new weight 4.2
step 2 prediction 8.4 new weight 4.84
step 3 prediction 9.68 new weight 4.97
step 4 prediction 9.94 new weight 4.99
step 5 prediction 9.99 new weight 5.0
```

**What it does:** 1. Go forward: make a prediction. 2. Look at the error. 3. Go back: change the weight in the direction that makes the error smaller. The prediction moves from 2 towards 10.

## [analogy] Real-world analogy

A company misses its revenue target. The CEO asks sales how much the shortfall depends on them; sales asks each regional manager; each regional manager asks their reps. Everyone's responsibility is "my effect on my manager's number × my manager's effect on the company number". Instead of investigating each rep from scratch, the blame percentages computed at higher levels are **reused** all the way down — that reuse is what makes backprop efficient.

## [technical] Detailed technical explanation

**Computation graph.** Any network is a directed acyclic graph of primitive operations (matmul, add, ReLU, softmax…). Each node knows its **local derivative** — how its outputs change with its inputs.

**Forward pass.** Evaluate nodes in topological order, computing the loss and **caching** the values each node's local derivative needs (e.g. inputs to a matmul, the mask of a ReLU).

**Backward pass.** Initialise $\bar{L} = \partial L/\partial L = 1$. Visit nodes in reverse topological order. For a node $y = f(x_1, \dots, x_k)$ with upstream gradient $\bar{y} = \partial L/\partial y$, compute
$$\bar{x}_i \mathrel{+}= \bar{y}\,\frac{\partial y}{\partial x_i} \quad (\text{vector–Jacobian product})$$
The `+=` handles variables used in several places (multivariate chain rule).

**Vector–Jacobian products.** We never form full Jacobian matrices (a layer with 4096 inputs and outputs has a 16M-entry Jacobian per example). Each operation implements the product $\bar{y}^\top J$ directly:

| Operation | Forward | Backward (given $\bar{Y}$) |
|---|---|---|
| Linear | $Y = XW + b$ | $\bar{W} = X^\top\bar{Y}$, $\bar{X} = \bar{Y}W^\top$, $\bar{b} = \sum_{\text{rows}}\bar{Y}$ |
| ReLU | $Y = \max(0, X)$ | $\bar{X} = \bar{Y}\odot\mathbb{1}[X > 0]$ |
| Sigmoid | $Y = \sigma(X)$ | $\bar{X} = \bar{Y}\odot Y(1-Y)$ |
| Add | $Y = A + B$ | $\bar{A} = \bar{Y}$, $\bar{B} = \bar{Y}$ (gradient is copied) |
| Mul | $Y = A\odot B$ | $\bar{A} = \bar{Y}\odot B$, $\bar{B} = \bar{Y}\odot A$ (gradients are swapped) |
| Softmax + cross-entropy | $L = -\log \text{softmax}(z)_y$ | $\bar{z} = \text{softmax}(z) - \text{onehot}(y)$ |

**Cost.** Each backward rule costs about the same as its forward operation (a matmul's backward is two matmuls), so a full backward pass costs ≈ 2× the forward pass. Memory: all cached activations, ∝ depth × batch × width (× sequence length for Transformers).

**Gradient flow problems.** Gradients reaching early layers are products of many local Jacobians. If their scales are below 1, gradients **vanish**; above 1, they **explode**. Remedies: ReLU-family activations, He/Xavier initialisation, normalisation layers, residual connections ($Y = X + F(X)$ gives $\bar{X} = \bar{Y} + \ldots$, an identity path for gradients), gradient clipping.

## [math] Mathematical explanation

For a two-layer network with input $\mathbf{x}$, hidden layer and softmax output:

$$\mathbf{z}_1 = W_1\mathbf{x} + \mathbf{b}_1,\quad \mathbf{h} = \text{ReLU}(\mathbf{z}_1),\quad \mathbf{z}_2 = W_2\mathbf{h} + \mathbf{b}_2,\quad \hat{\mathbf{y}} = \text{softmax}(\mathbf{z}_2),\quad L = -\log\hat{y}_c$$

Backward:

$$\boldsymbol{\delta}_2 = \frac{\partial L}{\partial\mathbf{z}_2} = \hat{\mathbf{y}} - \mathbf{e}_c$$
$$\frac{\partial L}{\partial W_2} = \boldsymbol{\delta}_2\mathbf{h}^\top,\qquad \frac{\partial L}{\partial\mathbf{b}_2} = \boldsymbol{\delta}_2$$
$$\boldsymbol{\delta}_1 = \frac{\partial L}{\partial\mathbf{z}_1} = (W_2^\top\boldsymbol{\delta}_2)\odot\mathbb{1}[\mathbf{z}_1 > 0]$$
$$\frac{\partial L}{\partial W_1} = \boldsymbol{\delta}_1\mathbf{x}^\top,\qquad \frac{\partial L}{\partial\mathbf{b}_1} = \boldsymbol{\delta}_1$$

The general pattern: **error signal at a layer's pre-activation** $\boldsymbol\delta_\ell$ = (weights of the next layer)ᵀ × (next layer's error) ⊙ (activation derivative); **weight gradient** = error × (layer input)ᵀ.

## [derivation] Step-by-step derivation

Derive $\boldsymbol\delta_2 = \hat{\mathbf{y}} - \mathbf{e}_c$ for softmax + cross-entropy.

1. $L = -\log\hat{y}_c = -z_c + \log\sum_j e^{z_j}$.
2. $\frac{\partial L}{\partial z_k} = -\mathbb{1}[k = c] + \frac{e^{z_k}}{\sum_j e^{z_j}} = \hat{y}_k - \mathbb{1}[k=c]$.

Derive $\boldsymbol\delta_1$:

3. $\mathbf{z}_2 = W_2\mathbf{h} + \mathbf{b}_2$, so $\frac{\partial z_{2,k}}{\partial h_j} = W_{2,kj}$. Summing over all $k$ that $h_j$ affects: $\frac{\partial L}{\partial h_j} = \sum_k \delta_{2,k}W_{2,kj} = (W_2^\top\boldsymbol\delta_2)_j$.
4. $h_j = \max(0, z_{1,j})$, so $\frac{\partial h_j}{\partial z_{1,j}} = \mathbb{1}[z_{1,j} > 0]$; hence $\boldsymbol\delta_1 = (W_2^\top\boldsymbol\delta_2)\odot\mathbb{1}[\mathbf{z}_1 > 0]$.

Derive the weight gradient:

5. $z_{1,i} = \sum_j W_{1,ij}x_j + b_{1,i}$, so $\frac{\partial L}{\partial W_{1,ij}} = \delta_{1,i}\,x_j$, i.e. $\frac{\partial L}{\partial W_1} = \boldsymbol\delta_1\mathbf{x}^\top$ (an outer product). For a batch, these outer products are summed: $X^\top\Delta$ in row-major notation.

## [example] Solved numerical example

A tiny network: $x = 1.0$, hidden $h = \text{ReLU}(w_1 x + b_1)$, output $\hat y = w_2 h + b_2$, loss $L = \frac12(\hat y - y)^2$. Parameters $w_1 = 0.5$, $b_1 = 0.1$, $w_2 = -0.3$, $b_2 = 0.2$; target $y = 1$.

**Forward**
- $z_1 = 0.5\cdot 1 + 0.1 = 0.6$, $h = 0.6$
- $\hat y = -0.3\cdot 0.6 + 0.2 = 0.02$
- $L = \frac12(0.02 - 1)^2 = 0.4802$

**Backward**
- $\partial L/\partial\hat y = \hat y - y = -0.98$
- $\partial L/\partial w_2 = -0.98\cdot h = -0.588$; $\partial L/\partial b_2 = -0.98$
- $\partial L/\partial h = -0.98\cdot w_2 = 0.294$
- ReLU is active ($z_1 > 0$): $\partial L/\partial z_1 = 0.294$
- $\partial L/\partial w_1 = 0.294\cdot x = 0.294$; $\partial L/\partial b_1 = 0.294$

**Update** with $\eta = 0.1$: $w_2 = -0.241$, $b_2 = 0.298$, $w_1 = 0.471$, $b_1 = 0.071$. New forward: $h = 0.542$, $\hat y = -0.241\cdot 0.542 + 0.298 = 0.167$ — the loss dropped from 0.480 to 0.347.

## [visual] Graphical representation

Draw the network left to right. The forward pass flows activations rightwards; the backward pass flows gradient signals leftwards along the same edges. Each edge's gradient is (upstream signal) × (local derivative), and wherever edges merge going backwards, their signals add.

## [simulation] Interactive simulation

Train a small network live: watch weights (edge thickness and colour), activations and the decision boundary evolve as backpropagation updates every weight. Try a sigmoid activation with many layers to see learning slow down (vanishing gradients), then switch to ReLU.

::viz[neural-network]

## [python_full] Full program (longer)

A two-layer network with a hand-written backward pass, verified by gradient checking:

```python
import numpy as np

rng = np.random.default_rng(0)
N, D, H, C = 64, 4, 16, 3
X = rng.normal(size=(N, D))
y = rng.integers(0, C, N)

params = {
    "W1": rng.normal(0, np.sqrt(2 / D), (D, H)), "b1": np.zeros(H),
    "W2": rng.normal(0, np.sqrt(2 / H), (H, C)), "b2": np.zeros(C),
}

def forward_backward(p, X, y):
    # forward
    z1 = X @ p["W1"] + p["b1"]
    h = np.maximum(0, z1)
    z2 = h @ p["W2"] + p["b2"]
    z2 = z2 - z2.max(1, keepdims=True)              # stable softmax
    probs = np.exp(z2) / np.exp(z2).sum(1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y]).mean()
    # backward
    d2 = probs.copy()
    d2[np.arange(len(y)), y] -= 1
    d2 /= len(y)
    grads = {"W2": h.T @ d2, "b2": d2.sum(0)}
    dh = d2 @ p["W2"].T
    d1 = dh * (z1 > 0)
    grads["W1"] = X.T @ d1
    grads["b1"] = d1.sum(0)
    return loss, grads

# Gradient check on a few entries
loss, g = forward_backward(params, X, y)
eps = 1e-5
for name in ["W1", "W2"]:
    i = (1, 2)
    old = params[name][i]
    params[name][i] = old + eps
    lp, _ = forward_backward(params, X, y)
    params[name][i] = old - eps
    lm, _ = forward_backward(params, X, y)
    params[name][i] = old
    num = (lp - lm) / (2 * eps)
    print(f"{name}{i}: analytic={g[name][i]:.6f} numeric={num:.6f} rel.err={abs(num - g[name][i]) / (abs(num) + abs(g[name][i]) + 1e-12):.2e}")

# Train
for step in range(300):
    loss, g = forward_backward(params, X, y)
    for k in params:
        params[k] -= 0.5 * g[k]
    if step % 100 == 0:
        print(f"step {step}: loss {loss:.4f}")
print(f"final loss {loss:.4f} (memorising 64 random labels)")
```

The same with PyTorch autograd (run locally — PyTorch isn't available in the browser sandbox):

```python
import torch
x = torch.tensor(1.0)
w1 = torch.tensor(0.5, requires_grad=True)
b1 = torch.tensor(0.1, requires_grad=True)
w2 = torch.tensor(-0.3, requires_grad=True)
b2 = torch.tensor(0.2, requires_grad=True)
h = torch.relu(w1 * x + b1)
loss = 0.5 * (w2 * h + b2 - 1.0) ** 2
loss.backward()
print(w1.grad, b1.grad, w2.grad, b2.grad)   # 0.294, 0.294, -0.588, -0.98
```

## [walkthrough] Code walkthrough

- The forward pass caches `z1`, `h` and `probs` — exactly what the backward rules need.
- `d2 = probs − onehot(y)` divided by N is the softmax-cross-entropy gradient for the **mean** loss.
- `h.T @ d2` is the "input-transpose × error" weight-gradient rule; `d2.sum(0)` sums the bias gradient over the batch.
- `dh = d2 @ W2.T` sends the error back through the linear layer; `* (z1 > 0)` applies the ReLU mask.
- The gradient check compares against central differences; relative errors around 1e-7 or smaller confirm a correct implementation.
- The PyTorch snippet reproduces the hand-computed numbers from the solved example.

## [usecase] Practical AI application

- **Every training run** of every neural network — CNNs, Transformers, diffusion models, LLM fine-tuning — uses backprop via autograd.
- **Debugging**: inspecting gradient norms per layer (e.g. logging them in W&B) reveals vanishing or exploding gradients and dead layers.
- **Memory engineering**: activation checkpointing, mixed precision and FSDP are all about the memory that backprop needs.
- **Saliency maps / Grad-CAM**: backpropagate to the *input* to see which pixels or tokens influenced a prediction.
- **Adversarial examples**: gradients w.r.t. the input show how to perturb it to change the output.

## [mistakes] Common mistakes

- Forgetting `optimizer.zero_grad()` — PyTorch **accumulates** gradients across `backward()` calls.
- Calling `.item()` / `.numpy()` / `.detach()` inside the model, which silently cuts the graph.
- In-place operations that overwrite values needed for the backward pass (autograd raises an error, or worse, gives wrong gradients in custom code).
- Shape bugs in hand-written backward passes — check that every gradient has the shape of its variable.
- Saturating activations + poor initialisation in deep nets → no learning.
- Gradient check in float32 with a tiny ε → noisy results; use float64.

## [summary] Summary and revision notes

- Backprop = chain rule applied in reverse topological order, with cached forward values.
- Each node implements a vector–Jacobian product; gradients from multiple uses **add**.
- Cost ≈ 2× forward pass; memory ∝ stored activations.
- Key rules: linear $\bar W = X^\top\bar Y$, $\bar X = \bar Y W^\top$; ReLU masks; softmax-CE gives $p - y$.
- Vanishing/exploding gradients come from repeated multiplication; fixed with ReLU, init, normalisation, residuals, clipping.
- Verify custom gradients with finite differences.

## [research] Research-level notes

- **History:** reverse-mode differentiation dates to Linnainmaa (1970); popularised for neural nets by Rumelhart, Hinton & Williams (1986).
- **Autodiff theory:** reverse mode computes a gradient at ≤ ~4–5× the cost of the function (Baur–Strassen, Griewank & Walther, *Evaluating Derivatives*).
- **Memory–compute trade-offs:** optimal checkpointing (Griewank's *revolve*; Chen et al., 2016, $O(\sqrt{n})$ memory); reversible networks (RevNets) reconstruct activations instead of storing them.
- **Biological plausibility:** backprop needs symmetric weights for the backward pass; alternatives include feedback alignment (Lillicrap et al., 2016) and forward-forward learning (Hinton, 2022).
- **Signal propagation theory:** dynamical isometry and mean-field analysis explain trainability of very deep networks at initialisation (Saxe et al., 2014; Schoenholz et al., 2017).
