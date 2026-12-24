---
slug: hessians
summary: The Hessian is the matrix of second derivatives of a function. It describes curvature — whether you are in a bowl, on a ridge or at a saddle — and it sets the limits of learning rates, powers Newton's method and explains sharp versus flat minima.
difficulty: advanced
minutes: 40
prerequisites: [jacobians, eigenvalues-eigenvectors]
visualizations: [gradient-descent, optimizers]
next: optimization-basics
tags: [calculus, hessian, curvature, newton method, convexity, conditioning]
practice:
  - q: "Compute the Hessian of f(x, y) = x³ + 2xy + y² and classify the critical points."
    solution: "∇f = (3x² + 2y, 2x + 2y). Setting to zero: y = −x and 3x² − 2x = 0 → x = 0 or 2/3. H = [[6x, 2], [2, 2]]. At (0, 0): eigenvalues of [[0, 2], [2, 2]] are 1 ± √5 → mixed signs → saddle. At (2/3, −2/3): H = [[4, 2], [2, 2]], det 4 > 0, trace 6 > 0 → minimum."
  - q: "What is the Hessian of the MSE loss L(w) = (1/n)‖Xw − y‖²? Is the loss convex?"
    solution: "H = (2/n)XᵀX. It's positive semi-definite (vᵀXᵀXv = ‖Xv‖² ≥ 0), so the loss is convex; strictly convex if X has full column rank."
  - q: "A quadratic loss has Hessian eigenvalues 100 and 0.1. What is the condition number, the max stable learning rate for gradient descent, and roughly how slowly does the flat direction converge at that rate?"
    solution: "Condition number 1000. η < 2/100 = 0.02. Along the flat direction each step shrinks the error by (1 − ηλ) = 1 − 0.02·0.1 = 0.998, so it takes about 1/0.002 = 500 steps per e-fold reduction. That's why ill-conditioning makes GD slow."
interview:
  - q: "Why don't we use Newton's method to train neural networks?"
    a: "Newton's step −H⁻¹∇L needs the Hessian, which has n² entries (10¹⁸ for a billion parameters) and an O(n³) solve, impossible to store or invert. Neural-network Hessians are also often indefinite (saddle points), where Newton can move uphill. Practical alternatives approximate curvature cheaply: Adam's diagonal second-moment estimate, quasi-Newton methods (L-BFGS) for small models, K-FAC/Shampoo using block-structured approximations, and Hessian–vector products for analysis."
  - q: "What are sharp and flat minima, and why might flat minima generalise better?"
    a: "Sharpness is measured by the Hessian's largest eigenvalues at a minimum. In a sharp minimum the loss rises steeply when weights are perturbed; in a flat one it stays low over a wide region. Since the test loss surface is a slightly shifted version of the training one, flat minima tend to keep low loss under that shift. Small-batch SGD noise and methods like SAM (sharpness-aware minimisation) bias training toward flatter regions."
quiz:
  - kind: mcq
    prompt: "At a critical point, a positive-definite Hessian means:"
    options: ["Local maximum", "Local minimum", "Saddle point", "Nothing"]
    answer: 1
    explanation: "Curves up in every direction."
  - kind: mcq
    prompt: "For a smooth function, the Hessian is always:"
    options: ["Diagonal", "Symmetric", "Invertible", "Positive definite"]
    answer: 1
    explanation: "Mixed partials are equal (Schwarz's theorem)."
  - kind: numeric
    prompt: "Hessian eigenvalues are 8 and 2. What is the condition number?"
    answer: 4
    tolerance: 0
    explanation: "λ_max/λ_min = 8/2."
  - kind: mcq
    prompt: "A twice-differentiable function is convex if its Hessian is everywhere:"
    options: ["Negative definite", "Positive semi-definite", "Zero", "Diagonal"]
    answer: 1
    explanation: "Non-negative curvature in every direction."
---

## [overview] What is the Hessian?

For a scalar function of many variables $f(\mathbf{x})$, the **Hessian** is the square matrix of all second partial derivatives:

$$\mathbf{H} = \begin{bmatrix}
\frac{\partial^2 f}{\partial x_1^2} & \cdots & \frac{\partial^2 f}{\partial x_1\partial x_n}\\
\vdots & \ddots & \vdots\\
\frac{\partial^2 f}{\partial x_n\partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_n^2}
\end{bmatrix}$$

The gradient says which way is uphill. The Hessian says **how the slope itself changes**: the **curvature** in every direction. It is the Jacobian of the gradient, and it's symmetric for smooth functions.

## [why] Why this matters for AI engineers

- **Classifying critical points**: minimum, maximum or saddle.
- **Learning rates**: gradient descent is stable only if $\eta < 2/\lambda_{\max}(\mathbf{H})$.
- **Conditioning**: when curvatures differ hugely between directions, plain GD crawls. Momentum, Adam, normalisation layers and feature scaling all fight this.
- **Second-order optimisers** (Newton, L-BFGS, K-FAC, Shampoo) use or approximate the Hessian.
- **Convexity**: a PSD Hessian everywhere means no bad local minima (linear and logistic regression).
- **Generalisation research**: sharp vs flat minima, measured by Hessian eigenvalues.

## [intuition] The intuition

The Hessian describes the **shape** of the ground around you:

- **Bowl** (all curvatures positive): you're at or near a minimum.
- **Dome** (all negative): near a maximum.
- **Saddle / mountain pass**: up in some directions, down in others.
- **Long narrow valley**: steep walls (big eigenvalue), almost flat floor (tiny eigenvalue). Gradient descent bounces between the walls while barely moving along the floor.

The eigenvectors of $\mathbf{H}$ are the principal directions of curvature; the eigenvalues are how sharply the surface bends along each.

::viz[gradient-descent]

Set a high learning rate in the simulation and see gradient descent oscillate across the steepest direction: that's the curvature limit in action.

## [technical] How it works

### Second-order Taylor expansion

$$f(\mathbf{x} + \boldsymbol\delta) \approx f(\mathbf{x}) + \nabla f^\top\boldsymbol\delta + \tfrac12\boldsymbol\delta^\top\mathbf{H}\boldsymbol\delta$$

The quadratic term $\boldsymbol\delta^\top\mathbf{H}\boldsymbol\delta$ is the curvature along $\boldsymbol\delta$.

### Classification at a critical point ($\nabla f = 0$)

| Hessian eigenvalues | Point |
|---|---|
| all > 0 (positive definite) | local minimum |
| all < 0 (negative definite) | local maximum |
| mixed signs (indefinite) | saddle point |
| some = 0 | test is inconclusive |

For 2×2: $\det\mathbf{H} > 0$ and $H_{11} > 0$ ⇒ minimum; $\det\mathbf{H} < 0$ ⇒ saddle.

### Learning rate and conditioning

On a quadratic, each GD step multiplies the error along eigenvector $i$ by $(1 - \eta\lambda_i)$. Stability requires $|1 - \eta\lambda_i| < 1$ for all $i$, i.e. $\eta < 2/\lambda_{\max}$. The flattest direction then converges at rate $(1 - 2\lambda_{\min}/\lambda_{\max})$ per step. The **condition number** $\kappa = \lambda_{\max}/\lambda_{\min}$ decides how slow that is.

### Newton's method

Minimising the quadratic approximation gives the step $\boldsymbol\delta = -\mathbf{H}^{-1}\nabla f$. On an exact quadratic it reaches the minimum in **one** step regardless of conditioning. But it costs $O(n^2)$ memory and $O(n^3)$ time, and it heads toward saddles when $\mathbf{H}$ is indefinite.

### Practical curvature tools

- **Hessian–vector products** $\mathbf{H}\mathbf{v}$ cost about two gradient evaluations (no full matrix). With power iteration they estimate $\lambda_{\max}$.
- **Diagonal approximations**: Adam's running average of squared gradients is a crude per-parameter curvature/scale estimate.
- **Gauss–Newton / Fisher** matrices: PSD approximations used by K-FAC and natural gradient.

## [simple] A simple program to start with

The second derivative tells you how the slope itself is changing: does the curve bend up or down?

```python
def slope(f, x):
    return (f(x + 0.01) - f(x - 0.01)) / 0.02

def valley(x):
    return x ** 2

print("Slope at 1:", round(slope(valley, 1), 2))
print("Slope at 2:", round(slope(valley, 2), 2))
print("Slope at 3:", round(slope(valley, 3), 2))
```

```output
Slope at 1: 2.0
Slope at 2: 4.0
Slope at 3: 6.0
```

**What it does:** The slope grows by 2 at every step, so the second derivative is 2. It is positive, so the curve bends upward like a bowl. With many inputs, all the second derivatives together form a Hessian matrix.

## [example] Worked example

$f(x, y) = x^3 + 2xy + y^2$.

1. Gradient: $(3x^2 + 2y,\ 2x + 2y)$. Critical points: $y = -x$ and $3x^2 - 2x = 0$, so $(0, 0)$ and $(\tfrac23, -\tfrac23)$.
2. Hessian: $\mathbf{H} = \begin{bmatrix} 6x & 2\\ 2 & 2\end{bmatrix}$.
3. At $(0, 0)$: $\det = 0\cdot2 - 4 = -4 < 0$ ⇒ **saddle**.
4. At $(\tfrac23, -\tfrac23)$: $\mathbf{H} = \begin{bmatrix} 4 & 2\\ 2 & 2\end{bmatrix}$, $\det = 4 > 0$, $H_{11} > 0$ ⇒ **local minimum**, $f = \tfrac{8}{27} - \tfrac{8}{9} + \tfrac49 = -\tfrac{4}{27}$.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda p: p[0]**3 + 2 * p[0] * p[1] + p[1]**2
grad = lambda p: np.array([3 * p[0]**2 + 2 * p[1], 2 * p[0] + 2 * p[1]])
hess = lambda p: np.array([[6 * p[0], 2.0], [2.0, 2.0]])

for pt in (np.array([0.0, 0.0]), np.array([2 / 3, -2 / 3])):
    ev = np.linalg.eigvalsh(hess(pt))
    kind = "minimum" if (ev > 0).all() else "maximum" if (ev < 0).all() else "saddle"
    print(pt.round(3), "eigenvalues", ev.round(3), "->", kind, " f =", round(f(pt), 4))

# Ill-conditioning: GD vs Newton on a quadratic with eigenvalues 100 and 0.1
H = np.diag([100.0, 0.1])
g = lambda w: H @ w
w_gd = np.array([1.0, 1.0])
for _ in range(500):
    w_gd = w_gd - 0.019 * g(w_gd)          # just under 2/100
print("GD after 500 steps:", w_gd.round(4))
w_newton = np.array([1.0, 1.0]) - np.linalg.solve(H, g(np.array([1.0, 1.0])))
print("Newton after 1 step:", w_newton)

# Estimate the largest curvature with Hessian-vector products + power iteration
def hvp(grad_fn, w, v, eps=1e-5):
    return (grad_fn(w + eps * v) - grad_fn(w - eps * v)) / (2 * eps)

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 5)) * np.array([5, 2, 1, 0.5, 0.1])   # features on different scales
y = rng.normal(size=200)
mse_grad = lambda w: 2 / len(X) * X.T @ (X @ w - y)
v = rng.normal(size=5)
for _ in range(100):
    v = hvp(mse_grad, np.zeros(5), v)
    v /= np.linalg.norm(v)
lam_max = v @ hvp(mse_grad, np.zeros(5), v)
exact = np.linalg.eigvalsh(2 / len(X) * X.T @ X)
print("lambda_max via HVP:", round(lam_max, 3), " exact:", exact.max().round(3), " condition number:", round(exact.max() / exact.min(), 1))
```

## [mistakes] Common mistakes

- **Concluding "minimum" from a zero gradient alone.** Check the Hessian.
- **Running pure Newton steps on non-convex problems.** With an indefinite Hessian they can move toward maxima or saddles; add damping or use trust regions.
- **Forming the full Hessian of a big model.** Use Hessian–vector products.
- **Not scaling features.** Unequal feature scales produce badly conditioned Hessians and slow training.

## [summary] Key takeaways

- The Hessian is the symmetric matrix of second derivatives: the curvature of the loss.
- Its eigenvalues classify critical points and set the stable learning rate ($\eta < 2/\lambda_{\max}$).
- A large condition number means slow gradient descent; Newton's method fixes this but is too costly for big models.
- Hessian–vector products and diagonal approximations give curvature information cheaply.
