---
slug: computational-graphs
summary: A computational graph represents a calculation as nodes (operations) and edges (values), letting frameworks compute gradients automatically. Learn forward and reverse-mode automatic differentiation, local gradients and the chain rule on graphs, dynamic vs static graphs, how PyTorch autograd works, gradient checking, and a tiny autograd engine built from scratch.
difficulty: intermediate
minutes: 45
prerequisites: [backpropagation, chain-rule, partial-derivatives]
visualizations: [neural-network]
next: weight-initialization
tags: [computational graph, automatic differentiation, autograd, reverse mode, forward mode, chain rule, pytorch, gradient checking]
practice:
  - q: "For f(x, y) = (x + y) · y with x = 2, y = 3, draw the graph and compute ∂f/∂x and ∂f/∂y by backpropagation."
    solution: "Nodes: a = x + y = 5, f = a · y = 15. Backward: ∂f/∂f = 1; ∂f/∂a = y = 3; ∂f/∂y (direct, from the multiply) = a = 5. Through a: ∂a/∂x = 1 → ∂f/∂x = 3; ∂a/∂y = 1 → adds 3 to y's gradient. Total ∂f/∂y = 5 + 3 = 8. Check: f = xy + y², ∂f/∂y = x + 2y = 8 ✓."
  - q: "Why do deep-learning frameworks use reverse-mode rather than forward-mode autodiff for training?"
    solution: "Training needs the gradient of one scalar (the loss) with respect to millions of parameters. Reverse mode computes all those partial derivatives in one backward pass (cost ≈ a small multiple of the forward pass). Forward mode computes derivatives with respect to one input at a time, requiring one pass per parameter — far too slow. Forward mode is efficient when there are few inputs and many outputs (e.g. Jacobian-vector products)."
  - q: "In PyTorch you call loss.backward() twice in a loop without zeroing gradients. What happens?"
    solution: "Gradients accumulate: .grad is summed across backward calls, so each step uses the sum of gradients from all previous iterations (also, the graph is freed after the first backward unless retain_graph=True, so the second call on the same graph errors). Call optimizer.zero_grad() (or set grads to None) every iteration; accumulation is useful only intentionally, e.g. for gradient accumulation over micro-batches."
interview:
  - q: "How does automatic differentiation differ from symbolic and numerical differentiation?"
    a: "Numerical differentiation approximates derivatives with finite differences — simple but slow (one evaluation per input) and inaccurate (truncation and rounding errors). Symbolic differentiation manipulates expressions to produce derivative formulas, which can explode in size and doesn't handle control flow well. Automatic differentiation applies the chain rule to the actual sequence of elementary operations executed, using exact local derivatives; reverse mode computes the full gradient of a scalar output in roughly the cost of a few forward passes. It's exact up to floating point and handles loops and branches because it records what actually ran."
  - q: "Explain how PyTorch's autograd builds and uses the graph."
    a: "When tensors with requires_grad=True participate in operations, PyTorch records each operation as a node (grad_fn) linking to its inputs, building a dynamic graph during the forward pass (define-by-run). loss.backward() traverses this graph in reverse topological order, calling each node's backward function to compute vector-Jacobian products and accumulating gradients into leaf tensors' .grad. The graph is freed after backward by default. torch.no_grad() disables recording for inference; detach() cuts a tensor from the graph."
quiz:
  - kind: mcq
    prompt: "In reverse-mode autodiff, gradients flow from:"
    options: ["Inputs to output", "The output (loss) back to the inputs/parameters", "Randomly", "Only between leaves"]
    answer: 1
    explanation: "Backpropagation is reverse-mode autodiff."
  - kind: mcq
    prompt: "When a variable is used in two places in a graph, its gradient is:"
    options: ["The maximum of both paths", "The sum of the gradients from both paths", "Only the first path", "Zero"]
    answer: 1
    explanation: "Multivariable chain rule."
  - kind: numeric
    prompt: "f = x · y with x = 4, y = 5. What is ∂f/∂x?"
    answer: 5
    tolerance: 0
    explanation: "The local gradient of multiply w.r.t. one input is the other input."
  - kind: mcq
    prompt: "PyTorch's graph is 'dynamic' because:"
    options: ["It is compiled ahead of time", "It is built anew during each forward pass from the operations actually executed", "It cannot handle loops", "It runs on GPUs only"]
    answer: 1
    explanation: "Define-by-run."
---

## [overview] What is a computational graph?

A **computational graph** is a directed acyclic graph where:

- **Leaf nodes** are inputs and parameters.
- **Internal nodes** are elementary operations (add, multiply, matmul, exp, ReLU).
- **Edges** carry values forward and gradients backward.

**Automatic differentiation (autodiff)** uses the graph to compute exact derivatives:

- **Forward pass**: compute every node's value; record the operations.
- **Backward pass (reverse mode)**: start with $\partial L / \partial L = 1$ and, in reverse order, multiply each node's upstream gradient by its **local gradient**, accumulating into its inputs.

This is how PyTorch (`autograd`), TensorFlow (`GradientTape`) and JAX (`grad`) train every neural network.

## [why] Why this matters for AI engineers

- You'll never hand-derive gradients for a transformer — **autograd** does it — but you need to understand it to debug **NaNs, exploding gradients, memory blowups, detached tensors and accumulated gradients**.
- **Memory**: the graph stores intermediate activations for the backward pass, which is why training needs far more memory than inference — and why techniques like **gradient checkpointing**, `torch.no_grad()` and mixed precision matter.
- Custom layers and losses require knowing what's differentiable.

## [intuition] The intuition

A recipe as a flowchart: combine flour and water, knead, bake. If the bread is too salty, how much did each ingredient contribute? Walk the flowchart backward, at each step asking "how sensitive is this step's output to its inputs?" and multiply those sensitivities along the path. When an ingredient goes into several steps, add up its contributions. That backward walk is reverse-mode autodiff.

## [technical] How it works

### Local gradients of common operations

| Operation | Forward | Local gradients |
|---|---|---|
| add | $z = x + y$ | $\partial z/\partial x = 1$, $\partial z/\partial y = 1$ (distributes) |
| multiply | $z = xy$ | $\partial z/\partial x = y$, $\partial z/\partial y = x$ (swaps) |
| max / ReLU | $z = \max(0, x)$ | 1 if $x > 0$ else 0 (routes) |
| exp | $z = e^x$ | $e^x$ |
| log | $z = \ln x$ | $1/x$ |
| matmul | $Z = XW$ | $\partial L/\partial X = G W^\top$, $\partial L/\partial W = X^\top G$ |
| sigmoid | $\sigma(x)$ | $\sigma(1 - \sigma)$ |

Backward rule at each node: $\text{grad}_{\text{input}} \mathrel{+}= \text{grad}_{\text{output}} \times \text{local gradient}$. Fan-out (a value used multiple times) → **sum** of gradients.

### Forward vs reverse mode

- **Forward mode**: propagate derivatives alongside values from inputs to outputs; one pass per input direction (Jacobian-vector products). Efficient when inputs ≪ outputs.
- **Reverse mode**: one backward pass gives the gradient of a scalar w.r.t. all inputs (vector-Jacobian products). Efficient when outputs ≪ inputs — exactly the training case.

### Static vs dynamic graphs

- **Dynamic (define-by-run)**: PyTorch, JAX tracing per call — Python control flow just works, easy debugging.
- **Static (define-then-run)**: TensorFlow 1.x graphs, compiled graphs (`torch.compile`, XLA) — optimised (fused kernels) but less flexible.

### PyTorch autograd essentials

```pysnippet
import torch
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)
f = (x + y) * y
f.backward()
print(x.grad, y.grad)          # tensor(3.) tensor(8.)
with torch.no_grad():          # inference: no graph, less memory
    pred = model(batch)
z = some_tensor.detach()       # stop gradients flowing through z
```

### Gradient checking

Compare autodiff gradients with central differences $\frac{f(x + h) - f(x - h)}{2h}$; relative error < 1e-6 (float64) indicates a correct implementation.

### Memory and checkpointing

Reverse mode stores forward activations. **Gradient checkpointing** stores only some and recomputes others during backward, trading compute for memory — essential for training large transformers.

## [simple] A simple program to start with

A computational graph writes a calculation as small steps.

```python
price = 10
quantity = 3
shipping = 5

# forward: step by step
goods = price * quantity
total = goods + shipping
print("Total:", total)

# backward: how much does each input change the total?
print("Price up by 1     -> total up by", quantity)
print("Quantity up by 1  -> total up by", price)
print("Shipping up by 1  -> total up by", 1)
```

```output
Total: 35
Price up by 1     -> total up by 3
Quantity up by 1  -> total up by 10
Shipping up by 1  -> total up by 1
```

**What it does:** Going forward gives the answer. Going backward gives the effect of each input. PyTorch does this for millions of weights.

## [example] Worked example: backprop through a small graph

$L = \sigma(w x + b)$ with $x = 2$, $w = -1$, $b = 1$:

- Forward: $u = wx = -2$; $z = u + b = -1$; $L = \sigma(-1) = 0.269$.
- Backward: $\partial L/\partial z = \sigma(z)(1 - \sigma(z)) = 0.269 \cdot 0.731 = 0.197$.
- Add node distributes: $\partial L/\partial u = 0.197$, $\partial L/\partial b = 0.197$.
- Multiply node swaps: $\partial L/\partial w = 0.197 \cdot x = 0.393$, $\partial L/\partial x = 0.197 \cdot w = -0.197$.

## [python_full] Full program (longer)

```python
import math
import numpy as np

class Value:
    """A tiny reverse-mode autodiff engine (scalar values)."""
    def __init__(self, data, parents=(), op=""):
        self.data, self.grad, self._parents, self._op = float(data), 0.0, parents, op
        self._backward = lambda: None
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad
            other.grad += out.grad            # add distributes
        out._backward = _backward
        return out
    __radd__ = __add__
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad   # multiply swaps
        out._backward = _backward
        return out
    __rmul__ = __mul__
    def __neg__(self):
        return self * -1
    def __sub__(self, other):
        return self + (-other)
    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f"**{k}")
        def _backward():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = _backward
        return out
    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data))
        out = Value(s, (self,), "sigmoid")
        def _backward():
            self.grad += s * (1 - s) * out.grad
        out._backward = _backward
        return out
    def relu(self):
        out = Value(max(0.0, self.data), (self,), "relu")
        def _backward():
            self.grad += (self.data > 0) * out.grad
        out._backward = _backward
        return out
    def backward(self):
        order, seen = [], set()
        def build(v):                                               # topological sort
            if v not in seen:
                seen.add(v)
                [build(p) for p in v._parents]
                order.append(v)
        build(self)
        self.grad = 1.0
        for v in reversed(order):
            v._backward()

# Practice: f = (x + y) * y
x, y = Value(2), Value(3)
f = (x + y) * y
f.backward()
print(f"f = {f.data}, df/dx = {x.grad}, df/dy = {y.grad}   (analytic: y = 3, x + 2y = 8)")

# Worked example: sigmoid(w*x + b)
x, w, b = Value(2), Value(-1), Value(1)
L = (w * x + b).sigmoid()
L.backward()
print(f"L = {L.data:.3f}, dL/dw = {w.grad:.3f}, dL/db = {b.grad:.3f}, dL/dx = {x.grad:.3f}")

# Gradient check against central differences
def loss_fn(wv, bv, xv=2.0):
    return 1 / (1 + math.exp(-(wv * xv + bv)))
h = 1e-6
num_w = (loss_fn(-1 + h, 1) - loss_fn(-1 - h, 1)) / (2 * h)
print(f"gradient check dL/dw: autodiff {w.grad:.8f} vs numerical {num_w:.8f}")

# Train a tiny neuron with our engine: fit y = 2x - 1
data = [(xv, 2 * xv - 1) for xv in np.linspace(-2, 2, 9)]
w, b = Value(0.3), Value(0.0)
for step in range(60):
    loss = sum(((w * xv + b) - yv) ** 2 for xv, yv in data) * (1 / len(data))
    w.grad = b.grad = 0.0                                       # zero gradients!
    loss.backward()
    w.data -= 0.1 * w.grad
    b.data -= 0.1 * b.grad
print(f"learned w = {w.data:.3f}, b = {b.data:.3f} (true 2, -1); final loss {loss.data:.5f}")

# What goes wrong without zeroing: gradients accumulate across steps
w2 = Value(0.3)
grads = []
for step in range(3):
    loss = (w2 * 2 - 3) ** 2
    loss.backward()
    grads.append(round(w2.grad, 2))
print("gradient without zeroing over 3 identical steps:", grads, "(should be the same every step)")

# Matmul backward rule check: dL/dW = X^T G, dL/dX = G W^T for L = sum(XW)
rng = np.random.default_rng(0)
X, W = rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
G = np.ones((4, 2))
num = np.zeros_like(W)
for i in range(3):
    for j in range(2):
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += 1e-6
        Wm[i, j] -= 1e-6
        num[i, j] = ((X @ Wp).sum() - (X @ Wm).sum()) / 2e-6
print("matmul rule X^T G matches numerical gradient:", np.allclose(X.T @ G, num, atol=1e-5))
```

## [mistakes] Common mistakes

- **Not zeroing gradients** between steps (unintended accumulation).
- **In-place operations** on tensors needed for backward → autograd errors.
- **Accidentally detaching** (`.item()`, `.numpy()`, `.detach()`) inside the loss computation → no gradients flow.
- **Building graphs during evaluation** (forgetting `torch.no_grad()`) → memory growth.
- **Non-differentiable operations** (argmax, rounding) in the loss path.
- **Keeping references to losses across iterations** (e.g. `total_loss += loss` instead of `loss.item()`) → memory leaks.

## [summary] Key takeaways

- Computational graphs record operations; autodiff applies the chain rule over them using exact local gradients.
- Reverse mode (backpropagation) gives gradients for all parameters in one backward pass — ideal for scalar losses.
- Add distributes, multiply swaps, ReLU routes; gradients from multiple uses are summed.
- Frameworks build dynamic graphs; understanding them helps manage memory, zero gradients, detach correctly and verify gradients.
