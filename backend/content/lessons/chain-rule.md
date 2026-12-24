---
slug: chain-rule
summary: The chain rule says how to differentiate a function of a function — multiply the local derivatives along the chain. It is the mathematical heart of backpropagation, and it explains vanishing and exploding gradients.
difficulty: beginner
minutes: 40
prerequisites: [derivatives, partial-derivatives]
visualizations: [neural-network]
next: multivariable-calculus
tags: [calculus, chain rule, backpropagation, composition, computational graph]
practice:
  - q: "Differentiate f(x) = (3x² + 1)⁵."
    solution: "Outer u⁵ with u = 3x² + 1: f'(x) = 5u⁴·u' = 5(3x² + 1)⁴·6x = 30x(3x² + 1)⁴."
  - q: "Differentiate g(x) = e^(sin x) and h(x) = ln(1 + e^x)."
    solution: "g' = e^(sin x)·cos x. h' = e^x/(1 + e^x) = σ(x), the sigmoid. (h is the softplus function, a smooth version of ReLU, and its derivative is the sigmoid.)"
  - q: "A tiny network: z = wx + b, a = σ(z), L = (a − y)². Write ∂L/∂w using the chain rule and evaluate it for x = 1, y = 1, w = 0, b = 0."
    solution: "∂L/∂w = ∂L/∂a · ∂a/∂z · ∂z/∂w = 2(a − y)·σ(z)(1 − σ(z))·x. With z = 0: a = 0.5, so 2(−0.5)·0.25·1 = −0.25."
interview:
  - q: "How does the chain rule relate to backpropagation?"
    a: "A network is a composition of functions, so the derivative of the loss with respect to an early weight is a product of local derivatives along the path from that weight to the loss. Backpropagation applies the chain rule in reverse order, starting from ∂L/∂L = 1 and multiplying by each layer's local Jacobian, reusing intermediate results so all gradients cost only about one extra backward pass. When a variable feeds into several paths, the contributions are summed (the multivariable chain rule)."
  - q: "Use the chain rule to explain vanishing gradients."
    a: "The gradient reaching layer 1 is a product of one factor per layer. With sigmoid activations each factor includes σ'(z) ≤ 0.25, so through 10 layers the gradient can shrink by 0.25¹⁰ ≈ 10⁻⁶. If the weight factors are large the product explodes instead. Remedies: ReLU-type activations (derivative 1 when active), careful initialisation, normalisation layers, residual connections (which add an identity path whose derivative is 1), and gradient clipping for explosions."
quiz:
  - kind: mcq
    prompt: "d/dx f(g(x)) equals:"
    options: ["f'(x)·g'(x)", "f'(g(x))·g'(x)", "f(g'(x))", "f'(g'(x))"]
    answer: 1
    explanation: "Outer derivative evaluated at the inner function, times the inner derivative."
  - kind: numeric
    prompt: "d/dx (2x + 1)³ at x = 0?"
    answer: 6
    tolerance: 0
    explanation: "3(2x + 1)²·2 = 6 at x = 0."
  - kind: mcq
    prompt: "If a variable feeds into the loss through two different paths, its total derivative is:"
    options: ["The larger of the two path derivatives", "The product of the path derivatives", "The sum of the path derivatives", "Zero"]
    answer: 2
    explanation: "Multivariable chain rule: contributions add up."
  - kind: numeric
    prompt: "Each sigmoid layer multiplies the gradient by at most 0.25. What is the maximum combined factor through 3 sigmoid layers?"
    answer: 0.015625
    tolerance: 0.0001
    explanation: "0.25³ = 0.015625. Through 10 layers it would be about 10⁻⁶: vanishing gradients."
---

## [overview] What is the chain rule?

When one function feeds into another, $y = f(g(x))$, the chain rule says the overall rate of change is the **product of the rates along the chain**:

$$\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}, \qquad u = g(x)$$

or, in prime notation, $\big(f(g(x))\big)' = f'(g(x))\,g'(x)$.

For longer chains $x \to u \to v \to y$: $\frac{dy}{dx} = \frac{dy}{dv}\cdot\frac{dv}{du}\cdot\frac{du}{dx}$.

## [why] Why this matters for AI engineers

A neural network is a long composition: input → layer 1 → activation → layer 2 → … → loss. To train it, we need the derivative of the loss with respect to every weight, including weights deep inside. The chain rule gives exactly that, and **backpropagation** is just the chain rule applied efficiently from the loss backwards.

It also explains two famous training problems:

- **Vanishing gradients**: many small factors multiplied together → almost zero.
- **Exploding gradients**: many large factors → enormous.

## [intuition] The intuition

Gears: if gear A turns gear B three times as fast, and gear B turns gear C twice as fast, then A turns C $3\times2 = 6$ times as fast. Rates multiply along a chain.

Or currency conversion: 1 USD = 0.9 EUR, 1 EUR = 160 JPY, so 1 USD = 0.9 × 160 = 144 JPY. Each "exchange rate" is a local derivative; the overall rate is their product.

In a network, each layer only needs to know its own local rate (how its output reacts to its input). Multiply those local rates along the path and you know how the loss reacts to any weight.

::viz[neural-network]

Watch the backward pass in the simulation: each gradient is the product of the gradient coming from the layer above and the layer's own local derivative.

## [technical] How it works

### Single-variable chain rule

$$\frac{d}{dx}\big[f(g(x))\big] = f'(g(x))\cdot g'(x)$$

Examples:

- $\frac{d}{dx}(3x^2 + 1)^5 = 5(3x^2 + 1)^4\cdot6x$
- $\frac{d}{dx}e^{-x^2} = e^{-x^2}\cdot(-2x)$
- $\frac{d}{dx}\ln(\sigma(x)) = \frac{1}{\sigma(x)}\cdot\sigma(x)(1 - \sigma(x)) = 1 - \sigma(x)$

### Multivariable chain rule

If $z$ depends on $x$ through several intermediate variables $u_1, \dots, u_k$:

$$\frac{\partial z}{\partial x} = \sum_{j=1}^{k}\frac{\partial z}{\partial u_j}\frac{\partial u_j}{\partial x}$$

**Paths add, links multiply.** This is why, in backprop, gradients arriving at a node from several branches are summed.

### Computational graphs and backpropagation

Write the computation as a graph of simple operations. Then:

1. **Forward pass**: compute every intermediate value.
2. **Backward pass**: start with $\frac{\partial L}{\partial L} = 1$ and walk backwards. At each node, multiply the incoming gradient by the node's local derivative and pass it on.

For a neuron $z = wx + b$, $a = \sigma(z)$, $L = (a - y)^2$:

$$\frac{\partial L}{\partial w} = \underbrace{2(a - y)}_{\partial L/\partial a}\cdot\underbrace{\sigma(z)(1 - \sigma(z))}_{\partial a/\partial z}\cdot\underbrace{x}_{\partial z/\partial w}$$

Because intermediate products like $\frac{\partial L}{\partial z}$ are reused for every weight upstream, backprop computes all gradients for roughly the cost of one extra forward pass. That efficiency is what makes deep learning possible.

## [simple] A simple program to start with

When one change causes another change, multiply the two rates.

```python
km_per_litre = 15
price_per_litre = 90

def fuel_needed(km):
    return km / km_per_litre

def cost(litres):
    return litres * price_per_litre

print("Cost for 1 km:", cost(fuel_needed(1)))
print("Chain rule:", (1 / km_per_litre) * price_per_litre)
```

```output
Cost for 1 km: 6.0
Chain rule: 6.0
```

**What it does:** Distance changes the fuel, and the fuel changes the cost. Rate of fuel per km × rate of cost per litre = cost per km. Both ways give 6.

## [example] Worked example: a two-layer chain

$x = 2$, $h = 3x$ (so $h = 6$), $y = h^2$ (so $y = 36$), $L = \ln y$.

Local derivatives: $\frac{dL}{dy} = \frac{1}{y} = \frac{1}{36}$, $\frac{dy}{dh} = 2h = 12$, $\frac{dh}{dx} = 3$.

Chain: $\frac{dL}{dx} = \frac{1}{36}\cdot12\cdot3 = 1$.

Check directly: $L = \ln(9x^2) = \ln9 + 2\ln x$, so $\frac{dL}{dx} = \frac{2}{x} = 1$ at $x = 2$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np

sigmoid = lambda z: 1 / (1 + np.exp(-z))

# Manual backprop through z = w x + b, a = sigmoid(z), L = (a - y)^2
def forward_backward(w, b, x, y):
    z = w * x + b
    a = sigmoid(z)
    L = (a - y) ** 2
    dL_da = 2 * (a - y)
    da_dz = a * (1 - a)
    dL_dz = dL_da * da_dz          # reused for both w and b
    return L, dL_dz * x, dL_dz * 1.0

L, dw, db = forward_backward(w=0.0, b=0.0, x=1.0, y=1.0)
print("loss", L, " dL/dw", dw, " dL/db", db)

# Check with finite differences
h = 1e-6
num_dw = (forward_backward(h, 0, 1, 1)[0] - forward_backward(-h, 0, 1, 1)[0]) / (2 * h)
print("numerical dL/dw:", round(num_dw, 6))

# Vanishing gradients: product of sigmoid derivatives through many layers
rng = np.random.default_rng(0)
grad = 1.0
for layer in range(1, 21):
    z = rng.normal()
    grad *= sigmoid(z) * (1 - sigmoid(z))
    if layer in (1, 5, 10, 20):
        print(f"after {layer:2d} sigmoid layers gradient factor = {grad:.2e}")

# With ReLU, active units pass the gradient through unchanged (factor 1)
print("ReLU active-path factor after 20 layers:", 1.0 ** 20)
```

## [mistakes] Common mistakes

- **Forgetting the inner derivative**: $\frac{d}{dx}\sin(3x) = 3\cos(3x)$, not $\cos(3x)$.
- **Evaluating the outer derivative at the wrong place**: $f'(g(x))$, not $f'(x)$.
- **Multiplying instead of adding across branches.** When a variable is used twice, sum the path contributions.
- **In code: overwriting instead of accumulating gradients** for shared parameters (and the reverse in PyTorch: forgetting `zero_grad()` so gradients accumulate across steps).

## [summary] Key takeaways

- $\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)$: local rates multiply along a chain.
- With several paths: links multiply, paths add.
- Backpropagation is the chain rule applied backwards over a computational graph, reusing intermediate results.
- Long products of small or large factors cause vanishing or exploding gradients.
