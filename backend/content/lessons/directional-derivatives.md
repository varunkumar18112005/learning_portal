---
slug: directional-derivatives
summary: A directional derivative is the rate of change of a function when you move in any chosen direction, not just along an axis. It equals the dot product of the gradient with that direction, which proves why the gradient is the steepest direction.
difficulty: intermediate
minutes: 25
prerequisites: [gradients, dot-product]
visualizations: [gradient-descent]
next: jacobians
tags: [calculus, directional derivative, gradient, steepest descent, level sets]
practice:
  - q: "f(x, y) = x²y. Find the directional derivative at (1, 2) in the direction of v = (3, 4)."
    solution: "∇f = (2xy, x²) = (4, 1). Unit vector u = (0.6, 0.8). D_u f = 4·0.6 + 1·0.8 = 3.2."
  - q: "At a point, ∇f = (2, −1). Find a unit direction in which f does not change at all."
    solution: "Any u perpendicular to (2, −1), e.g. (1, 2)/√5 ≈ (0.447, 0.894). Check: 2·0.447 − 0.894 = 0. That direction is tangent to the contour line."
  - q: "A loss has gradient g = (0.5, −2, 1) at the current weights. You propose the update direction d = (−1, 1, 0). Will a small step along d reduce the loss?"
    solution: "g·d = −0.5 − 2 + 0 = −2.5 < 0, so yes: d is a descent direction. Any direction with a negative dot product with the gradient decreases the loss locally."
interview:
  - q: "What is a descent direction, and why do optimisers other than plain gradient descent still converge?"
    a: "A direction d is a descent direction if ∇L·d < 0, meaning a small step along d lowers the loss. Plain GD uses d = −∇L, but momentum, Adam (−∇L rescaled per coordinate by positive factors), Newton (−H⁻¹∇L with positive-definite H) and even noisy SGD estimates are all descent directions on average, which is why they also reduce the loss for small enough steps."
quiz:
  - kind: mcq
    prompt: "The directional derivative of f in unit direction u equals:"
    options: ["‖∇f‖", "∇f · u", "∇f × u", "u · u"]
    answer: 1
    explanation: "D_u f = ∇f·u = ‖∇f‖cos θ."
  - kind: numeric
    prompt: "∇f = (3, 4). What is the directional derivative in the unit direction (1, 0)?"
    answer: 3
    tolerance: 0
    explanation: "It's just ∂f/∂x."
  - kind: mcq
    prompt: "The directional derivative is zero when the direction is:"
    options: ["Parallel to the gradient", "Opposite to the gradient", "Perpendicular to the gradient", "Any direction"]
    answer: 2
    explanation: "cos 90° = 0: moving along a contour."
  - kind: numeric
    prompt: "‖∇f‖ = 5. What is the most negative possible directional derivative?"
    answer: -5
    tolerance: 0
    explanation: "Opposite the gradient: −‖∇f‖."
---

## [overview] What is a directional derivative?

A partial derivative tells you the slope along an axis (due east, due north). The **directional derivative** tells you the slope in **any** direction $\mathbf{u}$ (a unit vector):

$$D_{\mathbf{u}}f(\mathbf{x}) = \lim_{h\to0}\frac{f(\mathbf{x} + h\mathbf{u}) - f(\mathbf{x})}{h} = \nabla f(\mathbf{x})\cdot\mathbf{u}$$

That last equality is the key fact: **the slope in any direction is the gradient dotted with that direction.**

## [why] Why this matters for AI engineers

- It **proves** that the negative gradient is the steepest descent direction, the foundation of gradient descent.
- It defines a **descent direction**: any direction with $\nabla L\cdot\mathbf{d} < 0$ lowers the loss. Momentum, Adam and Newton steps all qualify.
- **Line search** methods choose a step size along a fixed direction using its directional derivative.
- **Jacobian–vector products** in autodiff (forward mode) are directional derivatives, used for efficient sensitivity analysis.

## [intuition] The intuition

Standing on a hillside, you could walk in any compass direction. Facing straight uphill, the slope is steepest. Turn 90° and you walk along the hillside on level ground. Turn around and you go steeply downhill. In between, the slope changes smoothly as the cosine of the angle you turned.

The gradient packs all this information into one arrow: to know the slope in any direction, just project the gradient onto that direction.

::viz[gradient-descent]

## [technical] How it works

### The formula

With $\mathbf{u}$ a **unit** vector and $\theta$ the angle between $\mathbf{u}$ and $\nabla f$:

$$D_{\mathbf{u}}f = \nabla f\cdot\mathbf{u} = \|\nabla f\|\cos\theta$$

| Direction | $\theta$ | Rate of change |
|---|---|---|
| along $\nabla f$ | 0° | $+\|\nabla f\|$ (maximum) |
| perpendicular | 90° | 0 (along a contour) |
| against $\nabla f$ | 180° | $-\|\nabla f\|$ (minimum) |

### Why use a unit vector?

If $\mathbf{v}$ isn't unit length, $\nabla f\cdot\mathbf{v}$ also scales with $\|\mathbf{v}\|$. Normalise first: $\mathbf{u} = \mathbf{v}/\|\mathbf{v}\|$. (In optimisation, the un-normalised version $\nabla f\cdot\mathbf{d}$ is still the right test for whether $\mathbf{d}$ goes downhill.)

### Descent directions

Any $\mathbf{d}$ with $\nabla L\cdot\mathbf{d} < 0$ is a **descent direction**: for small enough $\eta > 0$, $L(\mathbf{w} + \eta\mathbf{d}) < L(\mathbf{w})$. Examples:

- Gradient descent: $\mathbf{d} = -\nabla L$, giving $\nabla L\cdot\mathbf{d} = -\|\nabla L\|^2 < 0$.
- Preconditioned methods: $\mathbf{d} = -\mathbf{P}\nabla L$ with $\mathbf{P}$ positive definite (Adam's per-coordinate scaling, Newton with a positive-definite Hessian).

### Level sets

Moving perpendicular to the gradient keeps $f$ constant to first order, so the gradient is perpendicular to the **level set** (contour line, or surface in higher dimensions).

## [simple] A simple program to start with

This tells you how steep a hill is in the direction you choose to walk.

```python
gradient = [4, 3]

def steepness(direction):
    return gradient[0] * direction[0] + gradient[1] * direction[1]

print("Walk east:", steepness([1, 0]))
print("Walk north:", steepness([0, 1]))
print("Walk west:", steepness([-1, 0]))
```

```output
Walk east: 4
Walk north: 3
Walk west: -4
```

**What it does:** Multiply the gradient by the direction and add. East goes up by 4, north goes up by 3, and west goes down by 4.

## [example] Worked example

$f(x, y) = x^2y$ at $(1, 2)$, direction $\mathbf{v} = (3, 4)$.

1. $\nabla f = (2xy, x^2) = (4, 1)$.
2. Normalise: $\|\mathbf{v}\| = 5$, $\mathbf{u} = (0.6, 0.8)$.
3. $D_{\mathbf{u}}f = 4(0.6) + 1(0.8) = 3.2$.
4. Compare the maximum possible: $\|\nabla f\| = \sqrt{17} \approx 4.12$. Direction $\mathbf{u}$ is $\arccos(3.2/4.12) \approx 39°$ away from steepest ascent.

Numerical check: $f(1 + 0.6h, 2 + 0.8h)$ with $h = 0.001$ gives $(1.0006)^2(2.0008) \approx 2.0032$, and $(2.0032 - 2)/0.001 \approx 3.2$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda p: p[0]**2 * p[1]
grad = lambda p: np.array([2 * p[0] * p[1], p[0]**2])

p = np.array([1.0, 2.0])
v = np.array([3.0, 4.0])
u = v / np.linalg.norm(v)
analytic = grad(p) @ u
h = 1e-6
numeric = (f(p + h * u) - f(p - h * u)) / (2 * h)
print("D_u f analytic:", analytic, " numeric:", round(numeric, 6))

# Slope as a function of direction angle: maximum along the gradient
g = grad(p)
angles = np.linspace(0, 2 * np.pi, 361)
slopes = np.array([g @ np.array([np.cos(a), np.sin(a)]) for a in angles])
best = angles[slopes.argmax()]
print("max slope", slopes.max().round(4), "= |grad|", np.linalg.norm(g).round(4))
print("best direction", np.array([np.cos(best), np.sin(best)]).round(3), " grad/|grad|", (g / np.linalg.norm(g)).round(3))

# Is a proposed update a descent direction?
g = np.array([0.5, -2.0, 1.0])
for d in (np.array([-1.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), -g):
    print(d, "g.d =", g @ d, "-> descent" if g @ d < 0 else "-> not descent")
```

## [mistakes] Common mistakes

- **Forgetting to normalise the direction** when you want a slope per unit distance.
- **Thinking only the exact negative gradient decreases the loss.** Any direction within 90° of it does, for small steps.
- **Extrapolating too far.** The directional derivative is a local, first-order quantity.

## [summary] Key takeaways

- $D_{\mathbf{u}}f = \nabla f\cdot\mathbf{u} = \|\nabla f\|\cos\theta$.
- Maximal along the gradient, zero along contours, most negative opposite the gradient.
- A direction with $\nabla L\cdot\mathbf{d} < 0$ is a descent direction; most optimisers produce such directions.
