---
slug: optimization-basics
summary: Optimisation means finding the inputs that make a function as small (or large) as possible. Training any ML model is an optimisation problem — choose an objective, maybe constraints, and an algorithm that searches for the best parameters.
difficulty: beginner
minutes: 35
prerequisites: [derivatives, gradients]
visualizations: [gradient-descent, optimizers]
next: integration
tags: [optimization, objective, constraints, local minimum, global minimum, lagrange]
practice:
  - q: "A company's profit is P(x) = −2x² + 40x − 50 (x = units in thousands). Find the production level that maximises profit."
    solution: "P'(x) = −4x + 40 = 0 → x = 10. P''(x) = −4 < 0, so it's a maximum: P(10) = −200 + 400 − 50 = 150."
  - q: "Minimise f(x, y) = x² + y² subject to x + y = 2 using a Lagrange multiplier."
    solution: "L = x² + y² − λ(x + y − 2). ∂L/∂x = 2x − λ = 0, ∂L/∂y = 2y − λ = 0 → x = y. With x + y = 2: x = y = 1, f = 2, λ = 2."
  - q: "Why is minimising the mean squared error equivalent to minimising the sum of squared errors?"
    solution: "MSE = SSE / n, and dividing by the positive constant n doesn't change where the minimum is (only the loss value and the gradient's scale)."
interview:
  - q: "What are the ingredients of an optimisation problem in ML?"
    a: "Decision variables (the model parameters), an objective (training loss, often plus a regularisation term), optional constraints (e.g. non-negative weights, a norm bound, fairness constraints), and an algorithm (closed form, gradient descent, SGD/Adam, coordinate descent, or derivative-free search for hyperparameters). The real goal is generalisation, so the training objective is a proxy, and we monitor validation loss to decide when to stop."
  - q: "Global vs local minimum: when should you worry?"
    a: "For convex problems (linear/logistic regression, SVMs) every local minimum is global, so any converging method finds the best solution. Neural networks are non-convex, but in practice their many local minima have similar quality, and saddle points and poor conditioning are the bigger issues. Restarts, good initialisation, momentum and learning-rate schedules help."
quiz:
  - kind: mcq
    prompt: "In ML, the function we minimise during training is usually called the:"
    options: ["Activation", "Objective / loss", "Constraint", "Hyperparameter"]
    answer: 1
    explanation: "Loss (or cost / objective) function."
  - kind: mcq
    prompt: "Maximising f(x) is equivalent to minimising:"
    options: ["f(x)²", "−f(x)", "1/f(x)", "|f(x)|"]
    answer: 1
    explanation: "Flip the sign; the optimum location is the same."
  - kind: numeric
    prompt: "Where does f(x) = (x − 4)² + 3 reach its minimum?"
    answer: 4
    tolerance: 0
    explanation: "The squared term is zero at x = 4."
  - kind: mcq
    prompt: "For a convex function, any local minimum is:"
    options: ["A saddle point", "Also a global minimum", "Unstable", "A maximum"]
    answer: 1
    explanation: "That's what makes convex problems easy."
---

## [overview] What is optimisation?

**Optimisation** is the search for the input that makes a function as small (or as large) as possible:

$$\mathbf{x}^* = \arg\min_{\mathbf{x}} f(\mathbf{x}) \quad \text{(possibly subject to constraints)}$$

Vocabulary:

- **Objective / loss / cost**: the function $f$ being minimised.
- **Decision variables**: what we're allowed to change (model weights).
- **Constraints**: rules the solution must satisfy (e.g. $\mathbf{w}\ge0$, $\|\mathbf{w}\|\le c$).
- **Global minimum**: the lowest value anywhere. **Local minimum**: lowest in its neighbourhood.

Maximising is the same as minimising $-f$.

## [why] Why this matters for AI engineers

Training **is** optimisation: choose the weights $\boldsymbol\theta$ that minimise the average loss on training data, often plus a regulariser:

$$\min_{\boldsymbol\theta}\ \frac1n\sum_{i=1}^{n}\ell\big(f(\mathbf{x}_i;\boldsymbol\theta),\,y_i\big) + \lambda R(\boldsymbol\theta)$$

Hyperparameter tuning, prompt selection, model compression and even scheduling GPU jobs are optimisation problems too. Knowing the landscape (convex or not, smooth or not, constrained or not) tells you which tool to use.

## [intuition] The intuition

Think of tuning a radio: you turn the dial (decision variable) to maximise signal clarity (objective). If there's only one station, any direction that improves the signal leads to the best spot (convex). With many stations, you might settle on a weaker one (local optimum).

Or a hiker in fog looking for the lowest point of a valley: they can't see the whole map, only the slope underfoot. That's exactly the situation of a gradient-based optimiser.

::viz[gradient-descent]

## [technical] How it works

### Unconstrained optimisation with calculus

1. **First-order condition**: at an interior optimum of a smooth function, $\nabla f(\mathbf{x}^*) = \mathbf{0}$.
2. **Second-order condition**: the Hessian is positive semi-definite at a minimum (negative semi-definite at a maximum).

Sometimes you can solve $\nabla f = \mathbf{0}$ directly (linear regression's normal equation). Usually you can't, so you **iterate**.

### Families of algorithms

| Method | Uses | Typical use |
|---|---|---|
| Closed form | solve equations | linear regression, PCA |
| Gradient descent / SGD / Adam | first derivatives | neural networks, most ML |
| Newton / L-BFGS | second-order info | small/medium smooth problems, logistic regression |
| Coordinate descent | one variable at a time | Lasso, SVM solvers |
| Derivative-free (grid, random, Bayesian optimisation, evolutionary) | only function values | hyperparameters, black boxes |

### Constraints and Lagrange multipliers

To minimise $f(\mathbf{x})$ subject to $g(\mathbf{x}) = 0$, form the **Lagrangian** $\mathcal{L} = f - \lambda g$ and set all its partial derivatives to zero. At the optimum the gradient of $f$ is parallel to the gradient of the constraint. Inequality constraints lead to the KKT conditions (used to derive SVMs). In deep learning, constraints are usually handled with penalties (regularisation) or projections (e.g. clipping weights).

### Convex vs non-convex

A **convex** objective (bowl-shaped, PSD Hessian) has no bad local minima. Linear regression, logistic regression and SVMs are convex. Neural networks are not, but they train well anyway thanks to overparameterisation, good initialisation and SGD noise.

### What we really optimise

The training loss is a **proxy**. The true goal is low error on unseen data. That's why we add regularisation, use early stopping on a validation set, and sometimes stop well before the training loss is minimal.

## [simple] A simple program to start with

Optimization means finding the best value. The simplest way is to try many values.

```python
def profit(price):
    customers = 100 - price
    return price * customers

best_price = 0
for price in range(1, 100):
    if profit(price) > profit(best_price):
        best_price = price

print("Best price:", best_price)
print("Profit:", profit(best_price))
```

```output
Best price: 50
Profit: 2500
```

**What it does:** A higher price brings more money per customer but fewer customers. The program remembers the best price it has seen, and finds 50.

## [example] Worked example: constrained optimisation

Minimise $f(x, y) = x^2 + y^2$ (distance² from the origin) subject to $x + y = 2$.

1. $\mathcal{L} = x^2 + y^2 - \lambda(x + y - 2)$.
2. $\partial_x\mathcal{L} = 2x - \lambda = 0$, $\partial_y\mathcal{L} = 2y - \lambda = 0$ ⇒ $x = y = \lambda/2$.
3. The constraint gives $x + y = \lambda = 2$, so $x = y = 1$, $f = 2$.

Geometrically, the smallest circle around the origin that touches the line $x + y = 2$ touches it at (1, 1). There, the circle's gradient (2, 2) is parallel to the line's normal (1, 1).

## [python_full] Full program (longer)

```python
import numpy as np

# 1) Closed form vs gradient descent on a 1-D profit problem (maximise = minimise -P)
P = lambda x: -2 * x**2 + 40 * x - 50
dP = lambda x: -4 * x + 40
x = 0.0
for _ in range(100):
    x += 0.1 * dP(x)          # gradient ascent
print("best production:", round(x, 4), " profit:", round(P(x), 2))

# 2) Constrained: minimise x^2 + y^2 subject to x + y = 2 via a penalty method
def penalised_grad(p, mu):
    x, y = p
    c = x + y - 2
    return np.array([2 * x + 2 * mu * c, 2 * y + 2 * mu * c])

p = np.array([3.0, -1.0])
for mu in (1, 10, 100, 1000):
    lr = 0.4 / (1 + 2 * mu)
    for _ in range(2000):
        p -= lr * penalised_grad(p, mu)
    print(f"penalty mu={mu:5d}: x,y = {p.round(4)}  constraint violation = {p.sum() - 2:.5f}")

# 3) Derivative-free search: random search for a hyperparameter
rng = np.random.default_rng(0)
val_error = lambda log_lr: (log_lr + 2.5) ** 2 + 0.05 * rng.normal()   # pretend validation curve
candidates = rng.uniform(-5, 0, 20)
best = min(candidates, key=val_error)
print("random search best learning rate ~", round(10 ** best, 5))
```

## [mistakes] Common mistakes

- **Optimising the wrong objective.** A metric you care about (F1, revenue) may differ from the loss you can differentiate; check they move together.
- **Declaring success on training loss alone.** Watch validation performance to detect overfitting.
- **Ignoring scale.** Poorly scaled variables make problems ill-conditioned and slow.
- **Expecting gradient methods to handle non-differentiable objectives** (accuracy, counts) directly. Use smooth surrogates or derivative-free methods.

## [summary] Key takeaways

- Optimisation = choose variables to minimise an objective, possibly under constraints.
- Smooth optima satisfy $\nabla f = 0$; the Hessian tells minimum from maximum.
- Convex problems have no bad local minima; neural networks are non-convex but train well in practice.
- Pick the algorithm to match the problem: closed form, gradient-based, second-order, coordinate or derivative-free.
