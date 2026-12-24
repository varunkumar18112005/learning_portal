---
slug: convex-optimization
summary: Convex problems have a single bowl-shaped valley, so any local minimum is the global one. Knowing which ML problems are convex (linear and logistic regression, SVMs) and which are not (neural networks) shapes how you train, debug and trust a model.
difficulty: intermediate
minutes: 35
prerequisites: [hessians, optimization-basics]
visualizations: [gradient-descent]
next: gradient-descent
tags: [optimization, convexity, non-convex, local minima, saddle points, global minimum]
practice:
  - q: "Is f(x) = x⁴ − 3x² convex? Use the second derivative."
    solution: "f''(x) = 12x² − 6, which is negative for |x| < 1/√2. So f is not convex: it has two local minima at x = ±√(3/2) and a local maximum at 0."
  - q: "Show that the MSE loss of linear regression is convex in w."
    solution: "Its Hessian is (2/n)XᵀX, and vᵀXᵀXv = ‖Xv‖² ≥ 0 for all v, so the Hessian is positive semi-definite everywhere: convex."
  - q: "Why does a neural network have many equivalent global minima even before considering non-convexity?"
    solution: "Permutation symmetry: swapping two hidden units (with their incoming and outgoing weights) gives exactly the same function. With h hidden units there are h! identical solutions per layer. A function with several separate minima can't be strictly convex."
interview:
  - q: "Why is convexity so valuable, and are neural networks convex?"
    a: "For a convex objective every local minimum is a global minimum and the set of minimisers is convex, so gradient-based methods with a suitable step size converge to an optimal solution regardless of initialisation, and there are convergence-rate guarantees. Linear regression, logistic regression, ridge/lasso and SVMs are convex. Neural networks are non-convex (because of compositions of non-linearities and weight symmetries), yet in practice SGD finds good solutions; their difficulties are mostly saddle points, plateaus and ill-conditioning rather than bad local minima."
  - q: "How do you check whether a function is convex?"
    a: "Use the definition (the line segment between any two points of the graph lies above it), the second-order condition (Hessian PSD everywhere), or composition rules: non-negative weighted sums of convex functions are convex, a convex function of an affine map is convex, the max of convex functions is convex, and norms are convex. So ‖Xw − y‖² + λ‖w‖₁ is convex because it's a sum of a convex function of an affine map and a norm."
quiz:
  - kind: mcq
    prompt: "For a convex function, every local minimum is:"
    options: ["A saddle point", "A global minimum", "Unstable", "A maximum"]
    answer: 1
    explanation: "That's the key property."
  - kind: mcq
    prompt: "Which loss is NOT convex in its parameters?"
    options: ["Linear regression MSE", "Logistic regression cross-entropy", "A 2-layer neural network's loss", "Lasso"]
    answer: 2
    explanation: "Composition of non-linear layers breaks convexity."
  - kind: mcq
    prompt: "A twice-differentiable function is convex if:"
    options: ["Its gradient is zero", "Its Hessian is PSD everywhere", "It is increasing", "It is bounded"]
    answer: 1
    explanation: "Non-negative curvature in all directions."
  - kind: mcq
    prompt: "The sum of two convex functions is:"
    options: ["Always convex", "Never convex", "Convex only if both are linear", "Concave"]
    answer: 0
    explanation: "That's why 'convex loss + convex regulariser' stays convex."
---

## [overview] What is convex optimisation?

A function $f$ is **convex** if the straight line between any two points on its graph lies on or above the graph:

$$f(t\mathbf{x} + (1 - t)\mathbf{y}) \le t f(\mathbf{x}) + (1 - t) f(\mathbf{y}) \quad\text{for } t\in[0, 1]$$

Picture a bowl. **Convex optimisation** minimises a convex function (over a convex set of allowed points). The decisive property: **every local minimum is a global minimum**.

A **non-convex** function can have several valleys, ridges and saddle points.

## [why] Why this matters for AI engineers

- **Guarantees**: for convex problems (linear regression, logistic regression, ridge, lasso, SVMs), a converged optimiser has found *the* best solution. If results look wrong, the bug is in the data or features, not in "bad luck".
- **Reproducibility**: results don't depend on initialisation.
- **Neural networks are non-convex**: initialisation, learning-rate schedules, normalisation and random seeds matter, and two runs can differ.
- Knowing the composition rules lets you tell at a glance whether "loss + regulariser" stays convex.

## [intuition] The intuition

Roll a marble into a bowl: wherever you drop it, it ends up at the same bottom. That's convex. Now drop it on an egg carton: it settles in whichever cup is nearest, and that cup may not be the lowest. That's non-convex.

High-dimensional neural network landscapes are more like vast, rippled terrain with many valleys of similar depth, many saddle points and long flat plateaus. SGD's noise and momentum help it keep moving downhill.

::viz[gradient-descent]

Try different starting points on the surfaces in the simulation. On the convex bowl every run ends at the same place; on non-convex surfaces they don't.

## [technical] How it works

### Tests for convexity

1. **Definition**: the chord lies above the graph.
2. **First order**: $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$: the tangent plane is a global under-estimator.
3. **Second order**: the Hessian is positive semi-definite everywhere ($f'' \ge 0$ in 1-D).

**Strictly convex** (PD Hessian) ⇒ a unique minimiser. **Strongly convex** (Hessian ⪰ $m\mathbf{I}$, $m > 0$) ⇒ fast (linear) convergence of gradient descent.

### Building convex functions

- Norms, $\|\cdot\|$; affine functions; $e^x$; $-\log x$; $x^2$; $\max(0, x)$.
- Non-negative weighted sums of convex functions are convex.
- A convex function of an affine map, $f(\mathbf{A}\mathbf{x} + \mathbf{b})$, is convex.
- A pointwise maximum of convex functions is convex.

So: MSE ($\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$), logistic loss ($\log(1 + e^{-y\mathbf{w}^\top\mathbf{x}})$), hinge loss, L1 and L2 penalties, and their sums are all convex in $\mathbf{w}$.

### Why neural networks aren't convex

$f(\mathbf{x}) = \mathbf{W}_2\,\sigma(\mathbf{W}_1\mathbf{x})$ multiplies parameters together and passes them through non-linearities. Symmetries (permuting hidden units, rescaling ReLU layers) create many equivalent minima, and a convex function's minimisers must form a single convex set, which is impossible with separate isolated minima.

### Convergence rates (gradient descent, smooth problems)

| Setting | Error after $t$ steps |
|---|---|
| Convex | $O(1/t)$ |
| Strongly convex | $O(\rho^t)$ with $\rho < 1$ (linear convergence) |
| Non-convex | only guarantees reaching a stationary point ($\|\nabla f\|$ small) |

## [simple] A simple program to start with

A convex curve is shaped like a bowl. It has only one lowest point.

```python
def bowl(x):
    return (x - 3) ** 2

def walk_down(x):
    while bowl(x + 1) < bowl(x) or bowl(x - 1) < bowl(x):
        if bowl(x + 1) < bowl(x):
            x = x + 1
        else:
            x = x - 1
    return x

print("Start at -10, end at", walk_down(-10))
print("Start at 20, end at", walk_down(20))
```

```output
Start at -10, end at 3
Start at 20, end at 3
```

**What it does:** We take one step at a time, always downhill. Wherever we start, we end at 3. That is why convex problems are easy to solve.

## [example] Worked example

$f(x) = x^4 - 3x^2 + x$.

1. $f''(x) = 12x^2 - 6 < 0$ for $|x| < 0.707$, so it's not convex.
2. $f'(x) = 4x^3 - 6x + 1 = 0$ has three roots (≈ −1.30, 0.17, 1.13): two local minima and one local maximum.
3. $f(-1.30)\approx-3.51$ (global minimum) and $f(1.13)\approx-1.07$ (worse local minimum).
4. Gradient descent started at $x = 2$ gets stuck at 1.13; started at $x = -2$ it finds −1.30.

Add a strong enough convex term, e.g. $+3x^2$, and $f$ becomes $x^4 + x$, which is convex with a single minimum.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda x: x**4 - 3 * x**2 + x
df = lambda x: 4 * x**3 - 6 * x + 1

def descend(x, lr=0.01, steps=2000):
    for _ in range(steps):
        x -= lr * df(x)
    return x

for start in (-2.0, 0.5, 2.0):
    m = descend(start)
    print(f"start {start:5}: converged to x = {m:6.3f}, f = {f(m):6.3f}")

# Numerical convexity check: chord above graph for random pairs
def looks_convex(g, lo=-3, hi=3, trials=20_000, rng=np.random.default_rng(0)):
    a, b, t = rng.uniform(lo, hi, trials), rng.uniform(lo, hi, trials), rng.uniform(0, 1, trials)
    return np.all(g(t * a + (1 - t) * b) <= t * g(a) + (1 - t) * g(b) + 1e-9)

print("x^4 - 3x^2 + x convex?", looks_convex(f))
print("x^4 + x convex?        ", looks_convex(lambda x: x**4 + x))
print("log(1 + e^x) convex?   ", looks_convex(lambda x: np.log1p(np.exp(x))))

# Logistic regression (convex): different initialisations reach the same solution
rng = np.random.default_rng(1)
X = np.c_[np.ones(300), rng.normal(size=(300, 2))]
y = (X @ np.array([0.3, 1.5, -2.0]) + rng.normal(0, 1, 300) > 0).astype(float)
for seed in range(3):
    w = np.random.default_rng(seed).normal(0, 5, 3)
    for _ in range(5000):
        p = 1 / (1 + np.exp(-X @ w))
        w -= 0.5 * X.T @ (p - y) / len(y)
    print("init seed", seed, "-> w =", w.round(3))
```

## [mistakes] Common mistakes

- **Assuming a non-convex model is "broken" because runs differ.** Variation across seeds is normal for neural networks; report the mean and spread over several seeds.
- **Assuming a convex model is perfect because it converged.** It found the best solution *for that objective and those features*, which may still be the wrong objective.
- **Breaking convexity by accident**, e.g. using MSE with a sigmoid output for logistic regression.
- **Equating "convex" with "easy to solve fast".** Ill-conditioned convex problems can still converge slowly.

## [summary] Key takeaways

- Convex = bowl-shaped: chords lie above the graph, the Hessian is PSD, and local minima are global.
- Linear/logistic regression, ridge, lasso and SVMs are convex; neural networks are not.
- Composition rules (sums, affine maps, max) let you verify convexity quickly.
- In non-convex deep learning, saddle points and conditioning matter more than bad local minima.
