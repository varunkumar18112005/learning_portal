---
slug: multivariable-calculus
summary: Multivariable calculus extends derivatives to functions of many inputs and many outputs. Loss surfaces, gradients, Jacobians, Hessians and Taylor approximations are the tools that explain how and why optimisers move through weight space.
difficulty: intermediate
minutes: 40
prerequisites: [partial-derivatives, chain-rule]
visualizations: [gradient-descent]
next: gradients
tags: [calculus, multivariable, loss surface, taylor series, critical points, saddle points]
practice:
  - q: "Find and classify the critical point of f(x, y) = x² + 3y² − 2x + 12y."
    solution: "f_x = 2x − 2 = 0 → x = 1. f_y = 6y + 12 = 0 → y = −2. Hessian [[2, 0], [0, 6]] has positive eigenvalues, so (1, −2) is a minimum, with f = 1 + 12 − 2 − 24 = −13."
  - q: "Classify the critical point of g(x, y) = x² − y² at the origin."
    solution: "Gradient (2x, −2y) = 0 at (0, 0). Hessian [[2, 0], [0, −2]] has eigenvalues of both signs: a saddle point (a minimum along x, a maximum along y)."
  - q: "Write the first-order Taylor approximation of f(x, y) = e^(x+2y) around (0, 0) and use it to estimate f(0.1, −0.05)."
    solution: "f(0,0) = 1, ∇f = (e^(x+2y), 2e^(x+2y)) = (1, 2). f ≈ 1 + x + 2y. At (0.1, −0.05): 1 + 0.1 − 0.1 = 1.0. True value e⁰ = 1, so exact here by coincidence; at (0.1, 0.05) the estimate 1.2 vs true e^0.2 ≈ 1.221."
interview:
  - q: "Are local minima the main problem when training deep networks?"
    a: "Usually not. In very high-dimensional loss surfaces, most critical points with high loss are saddle points (some directions curve up, others down), and the local minima found tend to have similar, good loss values. Saddle points and flat plateaus slow down plain gradient descent; momentum, adaptive optimisers and the noise in SGD help escape them."
  - q: "How does the second-order Taylor expansion justify the learning-rate limit of gradient descent?"
    a: "Near a point, L(w + Δ) ≈ L(w) + ∇Lᵀ Δ + ½ΔᵀHΔ. A step Δ = −η∇L along an eigenvector of H with eigenvalue λ multiplies that component of the error by (1 − ηλ). Convergence needs |1 − ηλ| < 1 for every λ, i.e. η < 2/λ_max. Larger learning rates make the steepest-curvature direction oscillate and diverge."
quiz:
  - kind: mcq
    prompt: "A critical point where the Hessian has both positive and negative eigenvalues is a:"
    options: ["Minimum", "Maximum", "Saddle point", "Global minimum"]
    answer: 2
    explanation: "It curves up in some directions and down in others."
  - kind: mcq
    prompt: "For f: ℝⁿ → ℝ (like a loss), the first derivative is a:"
    options: ["Scalar", "Vector (the gradient)", "Matrix (the Hessian)", "Tensor of order 3"]
    answer: 1
    explanation: "One partial derivative per input."
  - kind: numeric
    prompt: "Gradient descent on a quadratic with largest Hessian eigenvalue 4 diverges for learning rates above what value?"
    answer: 0.5
    tolerance: 0.001
    explanation: "η < 2/λ_max = 0.5."
  - kind: mcq
    prompt: "The first-order Taylor approximation of a function near a point is:"
    options: ["A constant", "A tangent plane", "A parabola", "Exact everywhere"]
    answer: 1
    explanation: "f(x₀) + ∇f(x₀)·(x − x₀) is the tangent plane."
---

## [overview] What is multivariable calculus?

Single-variable calculus studies $f: \mathbb{R}\to\mathbb{R}$. **Multivariable calculus** studies functions with many inputs and possibly many outputs, which is what every machine learning model is.

| Function type | Example | First derivative |
|---|---|---|
| $\mathbb{R}\to\mathbb{R}$ | $f(x) = x^2$ | number $f'(x)$ |
| $\mathbb{R}^n\to\mathbb{R}$ | loss $L(\mathbf{w})$ | **gradient** vector $\nabla L$ |
| $\mathbb{R}^n\to\mathbb{R}^m$ | a network layer | **Jacobian** matrix $\mathbf{J}$ |

Second derivatives of $\mathbb{R}^n\to\mathbb{R}$ functions form the **Hessian** matrix $\mathbf{H}$.

## [why] Why this matters for AI engineers

- A model's loss is a function of all its weights: a **surface** in a space with millions of dimensions. Training is a walk across this surface.
- The **gradient** gives the downhill direction; the **Hessian** describes curvature and limits the safe learning rate.
- **Jacobians** describe how a layer transforms small changes, and backprop multiplies them.
- **Taylor approximations** are how we reason about what a small step will do, the basis of gradient descent, Newton's method and Adam's design.
- **Saddle points and plateaus**, not bad minima, are the main obstacles in deep learning.

## [intuition] The intuition

With two weights, the loss is a landscape: east–west is $w_1$, north–south is $w_2$, height is the loss. You can see valleys (minima), peaks (maxima), mountain passes (saddle points) and flat plains (plateaus).

Real models have millions of weights, so you can't picture the landscape, but the same ideas hold. Zoomed in close enough, any smooth landscape looks like a tilted plane (first-order Taylor), and slightly further out like a bowl, a dome or a saddle (second-order Taylor).

::viz[gradient-descent]

Rotate the surface and run gradient descent from different starting points. Try a large learning rate to see oscillation across a steep valley.

## [technical] How it works

### Critical points

A **critical point** has $\nabla f = \mathbf{0}$. Classify it with the Hessian's eigenvalues:

- all positive → **local minimum** (bowl)
- all negative → **local maximum** (dome)
- mixed signs → **saddle point**
- some zero → inconclusive (flat directions)

### Taylor expansion in many variables

Around a point $\mathbf{x}_0$, with step $\boldsymbol\delta$:

$$f(\mathbf{x}_0 + \boldsymbol\delta) \approx f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)^\top\boldsymbol\delta + \tfrac{1}{2}\boldsymbol\delta^\top\mathbf{H}(\mathbf{x}_0)\boldsymbol\delta$$

- First order (tangent plane): to decrease $f$ fastest for a small step, choose $\boldsymbol\delta \propto -\nabla f$. That's **gradient descent**.
- Second order (quadratic): minimising the quadratic gives $\boldsymbol\delta = -\mathbf{H}^{-1}\nabla f$. That's **Newton's method**: faster near a minimum, but too expensive for big networks.

### Learning-rate limit

On a quadratic bowl, gradient descent with step size $\eta$ converges only if $\eta < 2/\lambda_{\max}(\mathbf{H})$. When the curvature differs a lot between directions (a large **condition number** $\lambda_{\max}/\lambda_{\min}$), the safe step is small in the steep direction and painfully slow in the flat one. That's the "long narrow valley" problem that momentum and Adam address.

### Saddle points in high dimensions

For a random critical point in $n$ dimensions, having **all** $n$ curvatures positive is unlikely unless the loss is already low. Most high-loss critical points are saddles. Gradient descent slows near them, but noise and momentum push it away along the downhill directions.

## [simple] A simple program to start with

Many results depend on more than one input.

```python
def profit(price, customers):
    return price * customers - 100

print("Start:", profit(20, 10))
print("Raise the price:", profit(21, 10))
print("One more customer:", profit(20, 11))
```

```output
Start: 100
Raise the price: 110
One more customer: 120
```

**What it does:** At this point, raising the price by 1 adds 10, and one more customer adds 20. Looking at one input at a time is the main idea of this topic.

## [example] Worked example

$f(x, y) = x^2 + 3y^2 - 2x + 12y$.

1. Gradient: $\nabla f = (2x - 2,\ 6y + 12)$. Zero at $(1, -2)$.
2. Hessian: $\begin{bmatrix} 2 & 0 \\ 0 & 6\end{bmatrix}$, eigenvalues 2 and 6, both positive ⇒ minimum, $f(1, -2) = -13$.
3. Condition number $6/2 = 3$; maximum stable learning rate $2/6 \approx 0.33$.
4. With $\eta = 0.3$ the y-direction error is multiplied by $1 - 0.3\cdot6 = -0.8$ each step (oscillates but shrinks); with $\eta = 0.4$ it's multiplied by $-1.4$ and blows up. The code below checks this.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda p: p[0]**2 + 3 * p[1]**2 - 2 * p[0] + 12 * p[1]
grad = lambda p: np.array([2 * p[0] - 2, 6 * p[1] + 12])
H = np.array([[2.0, 0.0], [0.0, 6.0]])
print("Hessian eigenvalues:", np.linalg.eigvalsh(H), "-> max stable lr", 2 / 6)

for lr in (0.1, 0.3, 0.4):
    p = np.array([5.0, 5.0])
    for _ in range(40):
        p = p - lr * grad(p)
    print(f"lr={lr}: ended at {p.round(3)}  f={f(p):.3f}")

# Newton's method jumps straight to the minimum of a quadratic
p = np.array([5.0, 5.0])
p = p - np.linalg.solve(H, grad(p))
print("one Newton step:", p)

# A saddle point: g(x, y) = x^2 - y^2
Hs = np.array([[2.0, 0.0], [0.0, -2.0]])
print("saddle Hessian eigenvalues:", np.linalg.eigvalsh(Hs))

# Taylor approximation of e^(x + 2y) around the origin
true = lambda x, y: np.exp(x + 2 * y)
first = lambda x, y: 1 + x + 2 * y
second = lambda x, y: 1 + x + 2 * y + 0.5 * (x + 2 * y) ** 2
for pt in [(0.1, 0.05), (0.3, 0.2)]:
    print(pt, "true", round(true(*pt), 4), " 1st", round(first(*pt), 4), " 2nd", round(second(*pt), 4))
```

## [mistakes] Common mistakes

- **Assuming a zero gradient means you've found a minimum.** It might be a saddle point.
- **Ignoring curvature when picking a learning rate.** Too high for the steepest direction ⇒ divergence.
- **Trusting a first-order approximation for large steps.** Taylor expansions are local.
- **Trying to compute the full Hessian of a large network.** It has $n^2$ entries; use Hessian–vector products or approximations instead.

## [summary] Key takeaways

- Functions of many variables have a gradient (vector), a Jacobian (matrix for vector outputs) and a Hessian (matrix of second derivatives).
- Critical points are classified by the Hessian's eigenvalues; saddle points dominate in high dimensions.
- Taylor expansions explain gradient descent (first order) and Newton's method (second order).
- Curvature sets the maximum stable learning rate, $2/\lambda_{\max}$.
