---
slug: gradients
summary: The gradient collects all partial derivatives of a function into one vector that points in the direction of steepest increase. Its negative is the direction every gradient-based optimiser follows to reduce the loss.
difficulty: beginner
minutes: 35
prerequisites: [partial-derivatives]
visualizations: [gradient-descent, optimizers]
next: directional-derivatives
tags: [calculus, gradient, steepest descent, optimization, vector calculus]
practice:
  - q: "Compute ∇f for f(x, y, z) = x²y + yz³ and evaluate it at (1, 2, −1)."
    solution: "∇f = (2xy, x² + z³, 3yz²). At (1, 2, −1): (4, 1 − 1, 3·2·1) = (4, 0, 6)."
  - q: "For the MSE loss L(w) = (1/n)‖Xw − y‖², derive ∇L."
    solution: "L = (1/n)(Xw − y)ᵀ(Xw − y). ∇L = (2/n)Xᵀ(Xw − y). Each component is (2/n) times the dot product of a feature column with the residual vector."
  - q: "At a point, ∇f = (3, 4). What is the maximum rate of increase of f, and in which unit direction?"
    solution: "Maximum rate = ‖∇f‖ = 5, in the direction ∇f/‖∇f‖ = (0.6, 0.8). The fastest decrease is −5 in direction (−0.6, −0.8)."
interview:
  - q: "Why does gradient descent move in the direction of the negative gradient?"
    a: "For a small step δ, the first-order Taylor expansion gives L(w + δ) ≈ L(w) + ∇Lᵀδ. Among all steps of a fixed length, ∇Lᵀδ is most negative when δ points opposite to ∇L (by Cauchy–Schwarz). So −∇L is the locally steepest descent direction. It's only locally optimal, which is why we take small steps and why curvature-aware methods can do better."
  - q: "What is gradient clipping and when is it needed?"
    a: "Gradient clipping rescales the gradient when its norm exceeds a threshold: g ← g·min(1, c/‖g‖). It prevents a single huge gradient (common in RNNs, transformers early in training, or with outliers) from throwing the weights far away and causing a loss spike or NaNs. Clipping by global norm keeps the direction and only limits the step size."
quiz:
  - kind: mcq
    prompt: "The gradient of f: ℝⁿ → ℝ is:"
    options: ["A number", "A vector of n partial derivatives", "An n×n matrix", "Always zero at a minimum and nowhere else"]
    answer: 1
    explanation: "One entry per input variable."
  - kind: mcq
    prompt: "The gradient points in the direction of:"
    options: ["Steepest decrease", "Steepest increase", "Zero change", "The origin"]
    answer: 1
    explanation: "We step against it to descend."
  - kind: numeric
    prompt: "∇f = (6, 8). What is the maximum rate of increase of f at this point?"
    answer: 10
    tolerance: 0
    explanation: "‖(6, 8)‖ = 10."
  - kind: mcq
    prompt: "Relative to the level curve (contour) through a point, the gradient is:"
    options: ["Tangent to it", "Perpendicular to it", "Parallel to the x-axis", "Unrelated"]
    answer: 1
    explanation: "Moving along a contour doesn't change f, so the gradient has no component along it."
---

## [overview] What is a gradient?

For a function of many variables $f(x_1, \dots, x_n)$, the **gradient** is the vector of all its partial derivatives:

$$\nabla f = \left(\frac{\partial f}{\partial x_1}, \frac{\partial f}{\partial x_2}, \dots, \frac{\partial f}{\partial x_n}\right)$$

Two facts make it the most important object in machine learning:

1. $\nabla f$ points in the direction in which $f$ **increases fastest**.
2. $\|\nabla f\|$ is **how fast** it increases in that direction.

So $-\nabla f$ points steepest **downhill**.

## [why] Why this matters for AI engineers

- **Gradient descent** updates all weights at once: $\mathbf{w} \leftarrow \mathbf{w} - \eta\nabla L(\mathbf{w})$.
- SGD, momentum, Adam and every other mainstream optimiser start from the gradient.
- `loss.backward()` in PyTorch computes the gradient of the loss with respect to every parameter.
- **Gradient norms** are a key training diagnostic: exploding norms mean instability, tiny norms mean vanishing gradients or convergence.
- **Input gradients** power saliency maps and adversarial examples.

## [intuition] The intuition

You're standing on a foggy hillside and can only feel the ground under your feet. The gradient is the arrow pointing straight uphill along the steepest slope; its length is how steep that slope is. To get down quickly, take a small step in the opposite direction, feel the slope again, and repeat. That's gradient descent.

On a contour map (lines of equal height), the gradient is always **perpendicular to the contour lines** and points toward higher values. Closely spaced contours mean a long gradient (steep); widely spaced contours mean a short one (flat).

::viz[gradient-descent]

Watch each step of gradient descent on the surface: the step is the negative gradient times the learning rate.

## [technical] How it works

### Computing a gradient

$f(x, y) = x^2 + xy + 2y^2$:

$$\nabla f = (2x + y,\ x + 4y)$$

At $(1, 1)$: $\nabla f = (3, 5)$, so increasing $x$ and $y$ both raise $f$, and $y$ matters more.

### Gradients of common ML expressions

| Function of $\mathbf{w}$ | Gradient |
|---|---|
| $\mathbf{a}^\top\mathbf{w}$ | $\mathbf{a}$ |
| $\mathbf{w}^\top\mathbf{w} = \|\mathbf{w}\|^2$ | $2\mathbf{w}$ |
| $\mathbf{w}^\top\mathbf{A}\mathbf{w}$ | $(\mathbf{A} + \mathbf{A}^\top)\mathbf{w}$ |
| $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ | $2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ |
| $\lambda\|\mathbf{w}\|^2$ (L2 penalty) | $2\lambda\mathbf{w}$ (weight decay) |

### Why steepest?

The rate of change in a unit direction $\mathbf{u}$ is $\nabla f\cdot\mathbf{u} = \|\nabla f\|\cos\theta$ (the directional derivative, next lesson). It's maximal when $\mathbf{u}$ is aligned with $\nabla f$ ($\theta = 0$), minimal when opposite, and zero when perpendicular, i.e. along a contour.

### Gradient descent and its variants

$$\mathbf{w}_{t+1} = \mathbf{w}_t - \eta\,\nabla L(\mathbf{w}_t)$$

- **Batch GD** uses the whole dataset per step.
- **SGD / mini-batch** estimates the gradient from a few examples: noisy but much cheaper.
- **Momentum / Adam** smooth and rescale the gradient.

::viz[optimizers]

### Gradient clipping

If $\|\mathbf{g}\| > c$, rescale: $\mathbf{g} \leftarrow \mathbf{g}\cdot\frac{c}{\|\mathbf{g}\|}$. The direction stays; the step is capped.

## [simple] A simple program to start with

A gradient is a list with one slope for each input.

```python
def height(x, y):
    return x**2 + 3 * y

small = 0.001
slope_x = (height(2 + small, 1) - height(2, 1)) / small
slope_y = (height(2, 1 + small) - height(2, 1)) / small

print("Gradient:", [round(slope_x, 2), round(slope_y, 2)])
```

```output
Gradient: [4.0, 3.0]
```

**What it does:** Imagine standing on a hill at (2, 1). The gradient `[4, 3]` points in the direction where the hill goes up fastest. To go down, walk the opposite way.

## [example] Worked example: two steps of gradient descent

Minimise $f(x, y) = x^2 + 2y^2$ from $(4, 2)$ with $\eta = 0.1$. $\nabla f = (2x, 4y)$.

| Step | Point | $\nabla f$ | $f$ |
|---|---|---|---|
| 0 | (4, 2) | (8, 8) | 24 |
| 1 | (4 − 0.8, 2 − 0.8) = (3.2, 1.2) | (6.4, 4.8) | 13.12 |
| 2 | (3.2 − 0.64, 1.2 − 0.48) = (2.56, 0.72) | (5.12, 2.88) | 7.59 |

The loss drops each step. Notice $y$ shrinks faster (factor 0.6 per step) than $x$ (factor 0.8) because the surface is steeper in $y$.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda p: p[0]**2 + 2 * p[1]**2
grad = lambda p: np.array([2 * p[0], 4 * p[1]])

p, lr = np.array([4.0, 2.0]), 0.1
for step in range(6):
    print(f"step {step}: point {p.round(3)}  f={f(p):.3f}  |grad|={np.linalg.norm(grad(p)):.3f}")
    p = p - lr * grad(p)

# Numerical gradient (useful for checking hand-derived gradients)
def numerical_grad(f, p, h=1e-6):
    g = np.zeros_like(p)
    for i in range(len(p)):
        e = np.zeros_like(p)
        e[i] = h
        g[i] = (f(p + e) - f(p - e)) / (2 * h)
    return g

q = np.array([1.0, -0.5])
print("analytic:", grad(q), " numerical:", numerical_grad(f, q).round(6))

# Gradient of MSE for linear regression: (2/n) X^T (Xw - y)
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
w_true = np.array([1.0, -2.0, 0.5])
y = X @ w_true + 0.1 * rng.normal(size=200)
w = np.zeros(3)
for _ in range(300):
    g = 2 / len(X) * X.T @ (X @ w - y)
    w -= 0.1 * g
print("learned w:", w.round(3), " true:", w_true)

# Gradient clipping by norm
g = np.array([30.0, -40.0])
c = 5.0
clipped = g * min(1.0, c / np.linalg.norm(g))
print("clipped gradient:", clipped, " norm:", np.linalg.norm(clipped))
```

## [mistakes] Common mistakes

- **Stepping in the direction of the gradient** instead of against it (that's gradient *ascent*, useful only when maximising).
- **Forgetting that the gradient is local.** A big learning rate can overshoot because the slope changes.
- **Not checking gradient norms** during training; they reveal explosions and dead networks early.
- **Shape mismatches**: the gradient always has the same shape as the parameter it belongs to.

## [summary] Key takeaways

- $\nabla f$ is the vector of partial derivatives.
- It points uphill (steepest increase); its length is the steepness; it is perpendicular to contour lines.
- Gradient descent steps along $-\nabla L$; every modern optimiser builds on this.
- Know the standard gradients (linear, quadratic, MSE, L2) and use numerical gradients to check your work.
