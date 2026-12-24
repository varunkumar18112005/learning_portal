---
slug: gradient-descent
summary: Gradient descent finds the parameters that minimise a loss by repeatedly stepping in the direction where the loss falls fastest — the negative gradient.
difficulty: beginner
minutes: 60
prerequisites: [derivatives, partial-derivatives, gradients, loss-functions]
visualizations: [gradient-descent]
next: sgd
tags: [optimization, training, learning rate, convergence, loss surface]
practice:
  - q: "f(w) = w² − 4w + 5. Starting from w₀ = 0 with learning rate η = 0.25, compute w₁, w₂ and w₃."
    solution: "f'(w) = 2w − 4. w₁ = 0 − 0.25·(−4) = 1. w₂ = 1 − 0.25·(2·1 − 4) = 1.5. w₃ = 1.5 − 0.25·(3 − 4) = 1.75. Each step halves the distance to the minimum at w = 2, because w − 2 is multiplied by (1 − 2η) = 0.5."
  - q: "For the same f, for which learning rates does gradient descent converge? Which rate reaches the minimum in one step?"
    solution: "w_{t+1} − 2 = (1 − 2η)(w_t − 2). Convergence needs |1 − 2η| < 1, i.e. 0 < η < 1. η = 0.5 makes the factor 0, landing exactly on w = 2 in one step. η = 1 oscillates forever between two points; η > 1 diverges."
  - q: "L(w₁, w₂) = w₁² + 10·w₂². From (1, 1) with η = 0.1, compute one step. Why is this surface hard for plain gradient descent?"
    solution: "∇L = (2w₁, 20w₂) = (2, 20). New point = (1 − 0.2, 1 − 2) = (0.8, −1). The w₂ coordinate overshot past 0 (factor 1 − 20·0.1 = −1 means it oscillates without shrinking), while w₁ shrinks slowly. The surface is ill-conditioned: curvature differs 10× between directions, so any single η is too big for one axis or too small for the other. This motivates momentum, Adam and feature scaling."
  - q: "Write a Python function that runs gradient descent on f(w) = (w − 3)² and stops when |f'(w)| < 1e-6. Return the final w and the number of steps for η = 0.1."
    solution: "def gd(eta=0.1, w=0.0):\n    steps = 0\n    while abs(2*(w-3)) >= 1e-6:\n        w -= eta * 2*(w-3)\n        steps += 1\n    return w, steps\n\nThe error shrinks by 0.8 per step, so it needs about log(1e-6/6)/log(0.8) ≈ 70 steps."
interview:
  - q: "Why do we move in the negative gradient direction?"
    a: "The gradient points in the direction of steepest increase of the function (it maximises the directional derivative). The first-order Taylor expansion L(θ + Δ) ≈ L(θ) + ∇L·Δ is minimised over a small fixed-length step by choosing Δ ∝ −∇L, so the negative gradient gives the steepest local decrease."
  - q: "What happens if the learning rate is too high or too low?"
    a: "Too low: convergence is very slow and training may stall on plateaus. Too high: steps overshoot the minimum, the loss oscillates or diverges (for a quadratic, divergence happens once η exceeds 2/λ_max, where λ_max is the largest Hessian eigenvalue). In practice you tune η on a log scale and often use warm-up and decay schedules."
  - q: "Does gradient descent always find the global minimum?"
    a: "Only for convex problems (with a suitable learning rate). For non-convex losses such as neural networks, it finds a stationary point — a local minimum or saddle point. In high dimensions saddle points are more common than bad local minima; noise from SGD and momentum help escape them, and many local minima of large networks generalise similarly well."
  - q: "Batch vs stochastic vs mini-batch gradient descent?"
    a: "Batch GD computes the exact gradient on the whole dataset per step — accurate but expensive. SGD uses a single example — cheap, noisy, can escape shallow minima. Mini-batch (e.g. 32–1024 examples) balances gradient quality with GPU parallelism and is the default in deep learning."
quiz:
  - kind: mcq
    prompt: "The update rule of gradient descent is:"
    options: ["θ ← θ + η∇L(θ)", "θ ← θ − η∇L(θ)", "θ ← θ − ∇L(θ)/η", "θ ← η·θ − ∇L(θ)"]
    answer: 1
    explanation: "We subtract the gradient scaled by the learning rate η, moving downhill."
  - kind: numeric
    prompt: "f(w) = w². Start at w = 4 with η = 0.25. What is w after ONE gradient descent step?"
    answer: 2
    tolerance: 0.001
    explanation: "f'(4) = 8, so w = 4 − 0.25·8 = 2."
  - kind: mcq
    prompt: "For f(w) = w², which learning rate makes gradient descent diverge?"
    options: ["η = 0.1", "η = 0.5", "η = 0.9", "η = 1.2"]
    answer: 3
    explanation: "w_{t+1} = (1 − 2η)w_t. Divergence when |1 − 2η| > 1, i.e. η > 1. η = 1.2 gives factor −1.4."
  - kind: mcq
    prompt: "A loss surface is a long narrow valley. Plain gradient descent typically:"
    options: ["Converges in one step", "Zig-zags across the valley and progresses slowly along it", "Always diverges", "Ignores the learning rate"]
    answer: 1
    explanation: "High curvature across the valley forces a small η; low curvature along it makes progress slow. Momentum and adaptive methods address this."
  - kind: numeric
    prompt: "L(w₁, w₂) = w₁² + 3w₂². What is the second component of ∇L at (2, 1)?"
    answer: 6
    tolerance: 0.001
    explanation: "∂L/∂w₂ = 6w₂ = 6."
  - kind: mcq
    prompt: "Which statement about non-convex losses is TRUE?"
    options: ["Gradient descent is guaranteed to find the global minimum", "The gradient is zero only at the global minimum", "Gradient descent may stop at a local minimum or saddle point", "Learning rate does not matter"]
    answer: 2
    explanation: "Any stationary point (∇L = 0) can stop plain gradient descent."
---

## [overview] Concept overview

Every machine-learning model has **parameters** (weights) and a **loss function** that measures how wrong the model is. Training means finding parameter values that make the loss small. **Gradient descent** is the algorithm that does this for almost every modern model — from linear regression to GPT.

The idea fits in one sentence: *look at which way the loss slopes downhill, take a small step that way, repeat.*

$$\theta_{t+1} = \theta_t - \eta \, \nabla L(\theta_t)$$

## [problem] What problem does it solve?

For a few models (like ordinary least squares) we can solve for the best parameters with a formula. For almost everything else — logistic regression, neural networks with billions of weights — **no closed-form solution exists**. Even when one exists, it can be too expensive (inverting a 100,000 × 100,000 matrix).

Gradient descent turns "find the minimum of a complicated function" into a sequence of cheap local steps that only need the **derivative** of the loss, which we can compute automatically.

## [why] Why should an AI Engineer learn it?

- It is literally what `optimizer.step()` does in PyTorch. Understanding it explains why training diverges, plateaus, or produces `NaN`.
- Choosing and tuning the **learning rate** is the single most impactful hyperparameter decision you make.
- Every advanced optimiser (Momentum, RMSProp, Adam, AdamW) is a modification of this update rule.
- Interviewers ask about it constantly: learning rates, convexity, saddle points, batch sizes.

## [easy] Easy explanation

Imagine the loss as a landscape of hills and valleys. Each point in the landscape is one choice of model parameters; its height is how bad the model is with those parameters.

You are standing somewhere on this landscape and want to reach the lowest valley. You can't see the whole map — you can only feel the slope under your feet. So you:

1. Feel which direction is steepest **downhill**.
2. Take a step in that direction. The size of the step is the **learning rate**.
3. Repeat until the ground is flat.

That's gradient descent. The "slope under your feet" is the **gradient**.

## [simple] A simple program to start with

Gradient descent walks downhill in small steps until it reaches the lowest point.

```python
# We want the x that makes (x - 5)**2 as small as possible.
x = 0
learning_rate = 0.1

for step in range(1, 31):
    slope = 2 * (x - 5)
    x = x - learning_rate * slope
    if step % 10 == 0:
        print("step", step, "x =", round(x, 3))
```

```output
step 10 x = 4.463
step 20 x = 4.942
step 30 x = 4.994
```

**What it does:** The slope tells us which way is up, so we subtract it to go down. `learning_rate` is the size of each step. After 30 steps, x is very close to 5.

## [analogy] Real-world analogy

A hiker is caught in thick fog on a mountain and needs to reach the village in the valley. She cannot see more than a metre, but she can tell which way the ground tilts. She takes a step downhill, checks again, takes another step.

- **Huge strides** (large learning rate): she might leap over the valley and land on the opposite slope — possibly higher than where she started.
- **Tiny shuffles** (small learning rate): she'll get there safely but it may take all night.
- **A small dip on the way down** (local minimum): the ground is flat, so she stops, even though the village is lower still.

## [technical] Detailed technical explanation

Let $\theta \in \mathbb{R}^d$ be the parameter vector and $L(\theta)$ a differentiable loss — usually an average over the training set, $L(\theta) = \frac{1}{n}\sum_{i=1}^{n} \ell(f_\theta(x_i), y_i)$.

**Algorithm (batch gradient descent):**

1. Initialise $\theta_0$ (randomly, or with zeros for convex models).
2. For $t = 0, 1, 2, \dots$
   - compute the gradient $g_t = \nabla L(\theta_t)$,
   - update $\theta_{t+1} = \theta_t - \eta\, g_t$,
   - stop when $\|g_t\|$ is below a tolerance, the loss stops improving, or a step budget is reached.

**Key properties**

- *Stationary points.* If $\nabla L(\theta) = 0$ the update does nothing. Such points are minima, maxima or saddle points.
- *Convex losses.* For convex, $\beta$-smooth $L$ and $\eta \le 1/\beta$, gradient descent converges to the global minimum with error $O(1/t)$; with strong convexity, the convergence is linear (error shrinks by a constant factor each step).
- *Step-size limit.* Near a minimum, the loss looks like a quadratic with Hessian $H$. Gradient descent is stable only if $\eta < 2/\lambda_{\max}(H)$.
- *Conditioning.* The ratio $\kappa = \lambda_{\max}/\lambda_{\min}$ (condition number) controls speed: progress along flat directions is limited by $\eta\lambda_{\min} < 2\lambda_{\min}/\lambda_{\max} = 2/\kappa$. Feature scaling and adaptive optimisers improve effective conditioning.
- *Cost.* Each step costs one full pass over the data. That's why practice uses **mini-batches** (see the next lesson on SGD).

## [math] Mathematical explanation

$$\theta_{t+1} = \theta_t - \eta \, \nabla L(\theta_t)$$

| Symbol | Meaning |
|---|---|
| $\theta_t$ | the parameter vector (all weights) at step $t$ |
| $\eta$ | learning rate — a positive scalar controlling step size (e.g. 0.001–0.1) |
| $L(\theta)$ | loss — a single number measuring error |
| $\nabla L(\theta_t)$ | gradient — the vector of partial derivatives $\left(\frac{\partial L}{\partial \theta_1}, \dots, \frac{\partial L}{\partial \theta_d}\right)$, evaluated at $\theta_t$ |

For a single parameter the gradient is just the derivative: $w_{t+1} = w_t - \eta\, L'(w_t)$.

If the slope $L'(w)$ is **positive** (loss rises to the right), the update moves $w$ **left**. If the slope is negative, it moves right. The steeper the slope, the bigger the step — which automatically slows down as we approach the flat bottom.

## [derivation] Step-by-step derivation

**Why the negative gradient?** Take a small step $\Delta$ from $\theta$. The first-order Taylor approximation says

$$L(\theta + \Delta) \approx L(\theta) + \nabla L(\theta)^\top \Delta.$$

We want the change $\nabla L^\top \Delta$ to be as negative as possible for a step of fixed length $\|\Delta\| = \epsilon$. By the Cauchy–Schwarz inequality,

$$\nabla L^\top \Delta \ge -\|\nabla L\|\,\|\Delta\|,$$

with equality exactly when $\Delta$ points opposite to the gradient: $\Delta = -\epsilon \frac{\nabla L}{\|\nabla L\|}$. Absorbing the constants into one number $\eta$ gives $\Delta = -\eta \nabla L$. ∎

**Why too-large steps diverge.** Take $L(w) = \frac{\lambda}{2} w^2$, so $L'(w) = \lambda w$. The update is

$$w_{t+1} = w_t - \eta\lambda w_t = (1 - \eta\lambda)\, w_t \quad\Rightarrow\quad w_t = (1-\eta\lambda)^t w_0.$$

- If $0 < \eta\lambda < 1$: smooth convergence.
- If $1 < \eta\lambda < 2$: converges while oscillating (sign flips each step).
- If $\eta\lambda > 2$: $|1 - \eta\lambda| > 1$, so $|w_t|$ grows exponentially — **divergence**.

In many dimensions, $\lambda$ becomes each eigenvalue of the Hessian, so the largest one sets the limit $\eta < 2/\lambda_{\max}$.

## [example] Solved numerical example

Minimise $L(w) = (w - 3)^2$ starting at $w_0 = 0$ with $\eta = 0.1$. The derivative is $L'(w) = 2(w - 3)$.

| Step $t$ | $w_t$ | $L'(w_t)$ | update $-\eta L'$ | $w_{t+1}$ | $L(w_{t+1})$ |
|---|---|---|---|---|---|
| 0 | 0.000 | −6.000 | +0.600 | 0.600 | 5.760 |
| 1 | 0.600 | −4.800 | +0.480 | 1.080 | 3.686 |
| 2 | 1.080 | −3.840 | +0.384 | 1.464 | 2.359 |
| 3 | 1.464 | −3.072 | +0.307 | 1.771 | 1.510 |

The distance to the minimum shrinks by a factor of $1 - 2\eta = 0.8$ every step: $3 \to 2.4 \to 1.92 \to 1.536 \to 1.229$. After about 60 steps, $w$ is within 0.0005 of 3.

Now try $\eta = 1.1$: the factor is $1 - 2.2 = -1.2$. The error goes $3 \to -3.6 \to 4.32 \to -5.18 \dots$ — divergence, exactly as the derivation predicts.

## [visual] Graphical representation

Picture a bowl-shaped surface. Contour lines (curves of equal loss) form ellipses around the minimum. The gradient at any point is **perpendicular** to the contour line through that point and points outward (uphill); gradient descent moves inward, crossing contours at right angles.

On an elongated bowl the arrows don't point at the centre — they point mostly across the narrow axis. That's why the path zig-zags. Use the simulation below: switch to the *Elongated valley* surface and watch the path.

## [simulation] Interactive simulation

::viz[gradient-descent]

**Experiments to try**

1. On the *Bowl*, set η = 0.05, then 0.5, then 0.95. Count iterations to converge.
2. Raise η until the path explodes. Compare the threshold to $2/\lambda_{\max}$ shown in the panel.
3. Switch to *Elongated valley* and watch the zig-zag. Enable momentum (β = 0.9) and compare.
4. On *Two minima*, start from different points: the minimum you reach depends on where you start.

## [python_full] Full program (longer)

```python
import numpy as np

def gradient_descent(grad, theta0, lr=0.1, steps=100, tol=1e-8):
    """Minimise a function given its gradient. Returns the path of parameters."""
    theta = np.asarray(theta0, dtype=float)
    path = [theta.copy()]
    for _ in range(steps):
        g = grad(theta)
        if np.linalg.norm(g) < tol:
            break
        theta = theta - lr * g
        path.append(theta.copy())
    return np.array(path)

# Example 1: 1-D quadratic L(w) = (w - 3)^2
path = gradient_descent(lambda w: 2 * (w - 3), [0.0], lr=0.1, steps=60)
print("1-D final w:", path[-1].round(4), "after", len(path) - 1, "steps")

# Example 2: linear regression y = 2x + 1 learned by gradient descent on MSE
rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, 200)
y = 2 * X + 1 + rng.normal(0, 0.1, 200)

def mse_grad(params):
    w, b = params
    err = (w * X + b) - y
    return np.array([2 * np.mean(err * X), 2 * np.mean(err)])

path = gradient_descent(mse_grad, [0.0, 0.0], lr=0.5, steps=500)
print("Learned w, b:", path[-1].round(3))   # ≈ [2.0, 1.0]
```

The same thing in PyTorch, where autograd computes the gradient for you:

```python
import torch

X = torch.linspace(-1, 1, 200)
y = 2 * X + 1 + 0.1 * torch.randn(200)
w = torch.zeros(1, requires_grad=True)
b = torch.zeros(1, requires_grad=True)
opt = torch.optim.SGD([w, b], lr=0.5)   # plain gradient descent on the full batch

for step in range(200):
    opt.zero_grad()
    loss = ((w * X + b - y) ** 2).mean()
    loss.backward()        # fills w.grad and b.grad
    opt.step()             # w -= lr * w.grad ; b -= lr * b.grad
print(w.item(), b.item())
```

## [walkthrough] Code walkthrough

- `grad` is a function returning $\nabla L(\theta)$. Keeping it separate from the optimiser mirrors real frameworks: the model computes gradients, the optimiser only applies updates.
- `theta - lr * g` is the entire algorithm. Everything else is bookkeeping.
- The `tol` check stops when the gradient is tiny — we're at (or near) a stationary point.
- In `mse_grad`, $\frac{\partial}{\partial w}\frac{1}{n}\sum(wx_i + b - y_i)^2 = \frac{2}{n}\sum (wx_i+b-y_i)x_i$. That's `2 * np.mean(err * X)`.
- In PyTorch, `loss.backward()` runs backpropagation to fill `.grad`, and `opt.step()` performs `θ ← θ − η·grad`. `zero_grad()` is needed because PyTorch **accumulates** gradients by default.

> The PyTorch cell needs a local Python with `torch` installed; the NumPy cell runs in the browser.

## [usecase] Practical AI application

- **Training neural networks:** every training loop is gradient descent (usually mini-batch + Adam) on cross-entropy or MSE.
- **Fine-tuning LLMs:** LoRA fine-tuning runs gradient descent on a few million adapter weights while the base model stays frozen.
- **Recommendation systems:** matrix factorisation learns user/item embeddings by gradient descent on rating errors.
- **Debugging in practice:** a loss curve that spikes to `NaN` usually means the learning rate exceeded the stability limit; a flat loss curve often means it is too small or gradients vanish.

## [mistakes] Common mistakes

- **Forgetting the minus sign** — gradient *ascent* maximises the loss.
- **Not scaling features.** Features with very different ranges create an elongated loss surface, forcing a tiny learning rate.
- **Using one learning rate forever.** Large rates help early; smaller rates help converge. Use schedules (step decay, cosine, warm-up).
- **Forgetting `optimizer.zero_grad()`** in PyTorch, which silently accumulates gradients across steps.
- **Judging convergence by training loss only.** A tiny training loss can mean overfitting — monitor validation loss.
- **Assuming the minimum found is global** for non-convex models.

## [summary] Summary and revision notes

- Update rule: $\theta \leftarrow \theta - \eta \nabla L(\theta)$.
- The negative gradient is the direction of steepest local decrease (Taylor + Cauchy–Schwarz).
- Learning rate: too small → slow; too large → oscillation/divergence. Quadratic stability limit $\eta < 2/\lambda_{\max}$.
- Convex losses → global minimum; non-convex → local minima / saddle points.
- Ill-conditioning causes zig-zagging; fix with feature scaling, momentum, adaptive optimisers.
- Practice uses mini-batches → SGD (next lesson).

## [research] Research-level notes

- **Convergence rates.** For $L$ convex and $\beta$-smooth with $\eta = 1/\beta$: $L(\theta_t) - L^* \le \frac{\beta\|\theta_0 - \theta^*\|^2}{2t}$. With $\mu$-strong convexity, $\|\theta_t - \theta^*\|^2 \le (1 - \mu/\beta)^t\|\theta_0-\theta^*\|^2$. Nesterov's accelerated gradient improves the rate to $O(1/t^2)$, which is optimal for first-order methods (Nesterov, *Introductory Lectures on Convex Optimization*).
- **Edge of stability.** Cohen et al. (2021) observed that full-batch training of neural networks drives the top Hessian eigenvalue up to about $2/\eta$ and then hovers there — training is stable on average even though the classical condition is violated locally.
- **Implicit bias.** On separable logistic regression, gradient descent converges in direction to the max-margin (hard-SVM) solution (Soudry et al., 2018), one explanation of why over-parameterised models generalise.
- **Saddle points.** Gradient descent with random initialisation almost surely avoids strict saddles (Lee et al., 2016); perturbed GD escapes them in polynomial time.
