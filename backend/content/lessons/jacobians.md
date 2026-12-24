---
slug: jacobians
summary: The Jacobian is the matrix of all partial derivatives of a vector-valued function. It describes how a layer transforms small changes, and backpropagation is a chain of vector–Jacobian products.
difficulty: intermediate
minutes: 40
prerequisites: [gradients, matrix-multiplication, chain-rule]
visualizations: [neural-network]
next: hessians
tags: [calculus, jacobian, backpropagation, vjp, jvp, autodiff]
practice:
  - q: "Compute the Jacobian of f(x, y) = (x²y, 5x + sin y)."
    solution: "J = [[∂f1/∂x, ∂f1/∂y], [∂f2/∂x, ∂f2/∂y]] = [[2xy, x²], [5, cos y]]."
  - q: "What is the Jacobian of the linear layer y = Wx + b with respect to x? With respect to b?"
    solution: "∂y/∂x = W (shape out × in). ∂y/∂b = I (identity, out × out)."
  - q: "Show that the Jacobian of the softmax s = softmax(z) is diag(s) − s sᵀ, and write it for s = (0.5, 0.3, 0.2)."
    solution: "∂sᵢ/∂zⱼ = sᵢ(δᵢⱼ − sⱼ). For s = (0.5, 0.3, 0.2): [[0.25, −0.15, −0.10], [−0.15, 0.21, −0.06], [−0.10, −0.06, 0.16]]. Each row sums to 0 because the outputs always sum to 1."
interview:
  - q: "Why does reverse-mode autodiff (backprop) compute vector–Jacobian products instead of full Jacobians?"
    a: "For a network with millions of inputs and outputs per layer, full Jacobians would be enormous (e.g. 4096×4096 per layer per example). The loss is a scalar, so we only need the row vector ∂L/∂(output) multiplied by each layer's Jacobian. That vector–Jacobian product can be computed directly from the layer's structure (e.g. gᵀW for a linear layer, g ⊙ f'(z) for an element-wise activation) without materialising the Jacobian. One backward pass gives the full gradient for about the cost of a forward pass."
  - q: "When is forward-mode autodiff better than reverse mode?"
    a: "Forward mode computes Jacobian–vector products (J·v), one input direction per pass, so it's efficient when there are few inputs and many outputs. Reverse mode computes vᵀJ, one output per pass, ideal for scalar losses with many parameters. Training uses reverse mode; forward mode is used for things like sensitivity to a few hyperparameters or Hessian–vector products (forward-over-reverse)."
quiz:
  - kind: mcq
    prompt: "For f: ℝ³ → ℝ², the Jacobian has shape:"
    options: ["3 × 2", "2 × 3", "3 × 3", "2 × 2"]
    answer: 1
    explanation: "Rows = outputs, columns = inputs."
  - kind: mcq
    prompt: "The Jacobian of an element-wise activation a = f(z) is:"
    options: ["A full dense matrix", "A diagonal matrix with entries f'(zᵢ)", "The identity", "Zero"]
    answer: 1
    explanation: "Each output depends only on its own input."
  - kind: mcq
    prompt: "By the chain rule, the Jacobian of f(g(x)) is:"
    options: ["J_f + J_g", "J_f(g(x)) · J_g(x)", "J_g · J_f", "J_f only"]
    answer: 1
    explanation: "Jacobians multiply in the order of composition."
  - kind: numeric
    prompt: "For f(x, y) = (xy, x + y), what is the top-left entry ∂f1/∂x at (2, 3)?"
    answer: 3
    tolerance: 0
    explanation: "∂(xy)/∂x = y = 3."
---

## [overview] What is a Jacobian?

When a function takes a vector in and gives a vector out, $\mathbf{f}: \mathbb{R}^n\to\mathbb{R}^m$, its derivative is a **matrix**: the **Jacobian**.

$$\mathbf{J} = \frac{\partial\mathbf{f}}{\partial\mathbf{x}} = \begin{bmatrix}
\frac{\partial f_1}{\partial x_1} & \cdots & \frac{\partial f_1}{\partial x_n}\\
\vdots & \ddots & \vdots\\
\frac{\partial f_m}{\partial x_1} & \cdots & \frac{\partial f_m}{\partial x_n}
\end{bmatrix} \in \mathbb{R}^{m\times n}$$

Row $i$ is the gradient of output $i$. Column $j$ shows how all outputs react to input $j$.

## [why] Why this matters for AI engineers

- Every **network layer** maps a vector to a vector; its Jacobian says how small changes in its input propagate to its output.
- **Backpropagation** multiplies Jacobians along the network (chain rule), in a memory-efficient form called vector–Jacobian products.
- The **eigen/singular values of layer Jacobians** explain exploding and vanishing gradients, and motivate careful initialisation and normalisation.
- **Normalising flows** need $\log|\det\mathbf{J}|$; **robustness** analysis uses the Jacobian's norm (how much an input perturbation can change the output).

## [intuition] The intuition

Zoom in far enough on any smooth function and it looks linear. The Jacobian **is** that local linear map:

$$\mathbf{f}(\mathbf{x} + \boldsymbol\delta) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}\boldsymbol\delta$$

A small nudge $\boldsymbol\delta$ in the input becomes the nudge $\mathbf{J}\boldsymbol\delta$ in the output. Chaining layers chains these local linear maps, which means multiplying their Jacobians.

::viz[neural-network]

## [technical] How it works

### Jacobians of standard layers

| Layer | Jacobian w.r.t. input |
|---|---|
| Linear $\mathbf{y} = \mathbf{W}\mathbf{x} + \mathbf{b}$ | $\mathbf{W}$ |
| Element-wise $\mathbf{a} = f(\mathbf{z})$ | $\text{diag}(f'(\mathbf{z}))$ |
| Softmax $\mathbf{s} = \text{softmax}(\mathbf{z})$ | $\text{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ |
| Residual $\mathbf{y} = \mathbf{x} + g(\mathbf{x})$ | $\mathbf{I} + \mathbf{J}_g$ |

The residual row shows why skip connections help: the identity $\mathbf{I}$ guarantees a path where gradients pass through undamped.

### Chain rule with Jacobians

For $\mathbf{h} = \mathbf{f}(\mathbf{g}(\mathbf{x}))$: $\mathbf{J}_{\mathbf{h}} = \mathbf{J}_{\mathbf{f}}\,\mathbf{J}_{\mathbf{g}}$. For a whole network with a scalar loss $L$:

$$\frac{\partial L}{\partial\mathbf{x}} = \frac{\partial L}{\partial\mathbf{y}_K}\,\mathbf{J}_K\,\mathbf{J}_{K-1}\cdots\mathbf{J}_1$$

### Vector–Jacobian products (reverse mode)

Multiplying from the left starts with a row vector $\frac{\partial L}{\partial\mathbf{y}_K}$, and each step stays a vector:

- Linear layer: $\mathbf{g}^\top\mathbf{W}$ (so the gradient flows back through $\mathbf{W}^\top$).
- Element-wise activation: $\mathbf{g}\odot f'(\mathbf{z})$.

No full Jacobian is ever built. That's backprop.

### Jacobian–vector products (forward mode)

Multiplying from the right, $\mathbf{J}\mathbf{v}$, propagates one input direction forward. It's efficient when inputs are few.

### Gradients of the weights

For $\mathbf{y} = \mathbf{W}\mathbf{x}$ with upstream gradient $\mathbf{g} = \partial L/\partial\mathbf{y}$: $\frac{\partial L}{\partial\mathbf{W}} = \mathbf{g}\mathbf{x}^\top$ (an outer product). For a batch, $\mathbf{G}^\top\mathbf{X}$ sums these over examples.

## [simple] A simple program to start with

When there are several inputs and several outputs, a Jacobian is the table of all the slopes.

```python
def shop(pens, books):
    cost = 10 * pens + 50 * books
    weight = 5 * pens + 200 * books
    return cost, weight

cost, weight = shop(1, 1)
cost_pen, weight_pen = shop(2, 1)
cost_book, weight_book = shop(1, 2)

print("            pen  book")
print("cost row:  ", cost_pen - cost, " ", cost_book - cost)
print("weight row:", weight_pen - weight, "  ", weight_book - weight)
```

```output
            pen  book
cost row:   10   50
weight row: 5    200
```

**What it does:** We add one pen, then one book, and see what changes. One more pen adds 10 to the cost and 5 to the weight. The four numbers together are the Jacobian.

## [example] Worked example: softmax with cross-entropy

Logits $\mathbf{z}$, probabilities $\mathbf{s} = \text{softmax}(\mathbf{z}) = (0.5, 0.3, 0.2)$, true class 0, loss $L = -\ln s_0$.

1. $\frac{\partial L}{\partial\mathbf{s}} = (-1/s_0, 0, 0) = (-2, 0, 0)$.
2. Softmax Jacobian: $\text{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$; its first row is $(0.25, -0.15, -0.10)$.
3. Vector–Jacobian product: $(-2, 0, 0)\cdot\mathbf{J} = -2\times(0.25, -0.15, -0.10) = (-0.5, 0.3, 0.2)$.
4. That equals $\mathbf{s} - \mathbf{y}_{\text{one-hot}} = (0.5 - 1, 0.3, 0.2)$ ✓, the famous simple gradient of softmax + cross-entropy.

## [python_full] Full program (longer)

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def numerical_jacobian(f, x, h=1e-6):
    fx = f(x)
    J = np.zeros((len(fx), len(x)))
    for j in range(len(x)):
        e = np.zeros_like(x)
        e[j] = h
        J[:, j] = (f(x + e) - f(x - e)) / (2 * h)
    return J

f = lambda v: np.array([v[0]**2 * v[1], 5 * v[0] + np.sin(v[1])])
x = np.array([1.0, 2.0])
J_analytic = np.array([[2 * x[0] * x[1], x[0]**2], [5, np.cos(x[1])]])
print("analytic J:\n", J_analytic.round(4))
print("numerical J:\n", numerical_jacobian(f, x).round(4))

# Softmax Jacobian and the cross-entropy gradient
z = np.log(np.array([0.5, 0.3, 0.2]))
s = softmax(z)
J_soft = np.diag(s) - np.outer(s, s)
print("softmax Jacobian:\n", J_soft.round(3), "\nrow sums:", J_soft.sum(axis=1).round(10))
dL_ds = np.array([-1 / s[0], 0, 0])
print("VJP:", (dL_ds @ J_soft).round(3), "  s - y:", (s - np.array([1, 0, 0])).round(3))

# Backprop through a 2-layer net with VJPs, checked against numerics
rng = np.random.default_rng(0)
W1, W2 = rng.normal(size=(4, 3)), rng.normal(size=(2, 4))
def net(x):
    return W2 @ np.tanh(W1 @ x)
x = rng.normal(size=3)
g_out = np.array([1.0, -1.0])                 # upstream gradient dL/dy
h = np.tanh(W1 @ x)
g_h = g_out @ W2                              # VJP through linear layer
g_z = g_h * (1 - h**2)                        # VJP through tanh (diagonal Jacobian)
g_x = g_z @ W1
print("backprop dL/dx:", g_x.round(4))
print("numeric  dL/dx:", (g_out @ numerical_jacobian(net, x)).round(4))
```

## [mistakes] Common mistakes

- **Transposed shapes.** Convention: rows = outputs, columns = inputs. Some texts use the transpose (the "gradient layout"); be consistent.
- **Building full Jacobians** for large layers. Use vector–Jacobian products.
- **Forgetting the off-diagonal terms of softmax.** Each output depends on all inputs.
- **Ignoring Jacobian norms.** Layers whose Jacobians consistently shrink or stretch vectors cause vanishing or exploding gradients.

## [summary] Key takeaways

- The Jacobian is the $m\times n$ matrix of partial derivatives of a vector function: its best local linear approximation.
- Linear layers have Jacobian $\mathbf{W}$; element-wise activations have diagonal Jacobians; residual blocks add $\mathbf{I}$.
- The chain rule multiplies Jacobians; backprop computes vector–Jacobian products right-to-left without forming the matrices.
- Softmax + cross-entropy has the simple gradient $\mathbf{s} - \mathbf{y}$.
