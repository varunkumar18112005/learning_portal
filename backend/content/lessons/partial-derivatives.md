---
slug: partial-derivatives
summary: When a function has many inputs, a partial derivative measures how the output changes when you nudge just one input and hold the rest fixed. Models have millions of weights, so training is all partial derivatives.
difficulty: beginner
minutes: 30
prerequisites: [derivatives]
visualizations: [gradient-descent]
next: chain-rule
tags: [calculus, partial derivatives, multivariable, gradients, loss]
practice:
  - q: "f(x, y) = x²y + 3xy² − 2y. Compute ∂f/∂x and ∂f/∂y, then evaluate both at (1, 2)."
    solution: "∂f/∂x = 2xy + 3y² → 2·1·2 + 3·4 = 16. ∂f/∂y = x² + 6xy − 2 → 1 + 12 − 2 = 11."
  - q: "For the loss L(w, b) = (wx + b − y)² with one data point x = 2, y = 5, find ∂L/∂w and ∂L/∂b at w = 1, b = 0."
    solution: "Let e = wx + b − y = 2 − 5 = −3. ∂L/∂w = 2e·x = 2·(−3)·2 = −12. ∂L/∂b = 2e = −6. Both negative, so increasing w and b reduces the loss."
  - q: "Compute the second partial derivatives of f(x, y) = x³ + x²y² and verify that the mixed partials are equal."
    solution: "f_x = 3x² + 2xy², f_y = 2x²y. f_xx = 6x + 2y², f_yy = 2x², f_xy = ∂(3x² + 2xy²)/∂y = 4xy, f_yx = ∂(2x²y)/∂x = 4xy. Equal, as Schwarz's theorem guarantees for smooth functions."
interview:
  - q: "In gradient descent for linear regression, what are ∂L/∂w and ∂L/∂b for the MSE loss?"
    a: "With L = (1/n)Σ(wxᵢ + b − yᵢ)² and errors eᵢ = ŷᵢ − yᵢ: ∂L/∂w = (2/n)Σ eᵢxᵢ and ∂L/∂b = (2/n)Σ eᵢ. In vector form for many features, ∇_w L = (2/n)Xᵀ(Xw + b − y). Each weight's partial derivative is its feature correlated with the error."
  - q: "What does it mean for the partial derivative of the loss with respect to a weight to be zero?"
    a: "Locally, a tiny change in that weight (with the others fixed) doesn't change the loss. If all partials are zero you're at a stationary point: a minimum, maximum or saddle point. A single zero partial can also signal a dead unit (e.g. a ReLU that never activates) or a weight that the loss doesn't depend on."
quiz:
  - kind: numeric
    prompt: "f(x, y) = 4x + 7y. What is ∂f/∂y?"
    answer: 7
    tolerance: 0
    explanation: "x is treated as a constant."
  - kind: numeric
    prompt: "f(x, y) = x²y. What is ∂f/∂x at (3, 2)?"
    answer: 12
    tolerance: 0
    explanation: "∂f/∂x = 2xy = 2·3·2 = 12."
  - kind: mcq
    prompt: "When computing ∂f/∂x, the other variables are:"
    options: ["Set to zero", "Held constant", "Also differentiated", "Ignored completely"]
    answer: 1
    explanation: "Treat them as fixed numbers."
  - kind: mcq
    prompt: "A model has 1 million weights. How many partial derivatives of the loss does one gradient step need?"
    options: ["1", "1,000", "1 million", "1 million squared"]
    answer: 2
    explanation: "One per weight; backpropagation computes them all in about two forward passes' worth of work."
---

## [overview] What is a partial derivative?

Most interesting functions have many inputs. The loss of a neural network depends on millions of weights. A **partial derivative** answers: if I change only **this one** input by a tiny amount, keeping all the others fixed, how fast does the output change?

$$\frac{\partial f}{\partial x}(x, y) = \lim_{h\to0}\frac{f(x + h, y) - f(x, y)}{h}$$

The curly $\partial$ signals "partial". To compute it, treat every other variable as a constant and differentiate as usual.

## [why] Why this matters for AI engineers

- The loss $L(w_1, \dots, w_n)$ has one partial derivative per weight: $\frac{\partial L}{\partial w_i}$ tells how to adjust $w_i$.
- Collected together, the partials form the **gradient**, the direction of steepest increase (next lessons).
- **Sensitivity analysis and feature attribution** (e.g. saliency maps) use partial derivatives of the output with respect to the inputs.
- Understanding partials makes framework errors like "gradient is None" or "dead neurons" much easier to debug.

## [intuition] The intuition

Picture a hilly landscape where your height depends on how far east ($x$) and north ($y$) you are. Standing at a point:

- $\frac{\partial f}{\partial x}$ is the slope you feel if you walk **due east**.
- $\frac{\partial f}{\partial y}$ is the slope if you walk **due north**.

Each partial derivative is an ordinary derivative along one axis, taken while freezing the others. A recipe analogy: how does the taste change if I add a bit more salt and nothing else?

::viz[gradient-descent]

On this 3-D loss surface, the two partial derivatives are the slopes along the two weight axes. Gradient descent combines them to pick its next step.

## [technical] How it works

### Computing partials

For $f(x, y) = x^2y + 3xy^2 - 2y$:

- $\frac{\partial f}{\partial x}$: treat $y$ as a constant → $2xy + 3y^2$.
- $\frac{\partial f}{\partial y}$: treat $x$ as a constant → $x^2 + 6xy - 2$.

### Higher-order partials

You can differentiate again: $\frac{\partial^2 f}{\partial x^2}$, $\frac{\partial^2 f}{\partial y^2}$ and the **mixed** partials $\frac{\partial^2 f}{\partial x\,\partial y}$. For smooth functions the mixed partials are equal (Schwarz's theorem). All second partials together form the **Hessian** matrix, which describes curvature.

### Partials of a loss

Linear regression with one feature, loss $L(w, b) = \frac{1}{n}\sum_i (wx_i + b - y_i)^2$. With the error $e_i = wx_i + b - y_i$:

$$\frac{\partial L}{\partial w} = \frac{2}{n}\sum_i e_i x_i, \qquad \frac{\partial L}{\partial b} = \frac{2}{n}\sum_i e_i$$

Read them aloud: the bias moves according to the average error; each weight moves according to how its feature correlates with the error.

### Notation

$\frac{\partial f}{\partial x}$, $f_x$ and $\partial_x f$ all mean the same thing.

## [simple] A simple program to start with

When there are two inputs, change only one and keep the other the same.

```python
def area(length, width):
    return length * width

small = 0.001
change_length = (area(5 + small, 3) - area(5, 3)) / small
change_width = (area(5, 3 + small) - area(5, 3)) / small

print("If the length grows:", round(change_length, 2))
print("If the width grows:", round(change_width, 2))
```

```output
If the length grows: 3.0
If the width grows: 5.0
```

**What it does:** A room is 5 long and 3 wide. Making it 1 longer adds 3 to the area. Making it 1 wider adds 5. Each answer is one partial derivative.

## [example] Worked example: one gradient-descent step

Data: one point $x = 2$, $y = 5$. Model $\hat{y} = wx + b$, start at $w = 1$, $b = 0$, learning rate 0.05.

1. Prediction $\hat{y} = 2$; error $e = 2 - 5 = -3$; loss $e^2 = 9$.
2. $\frac{\partial L}{\partial w} = 2ex = -12$, $\frac{\partial L}{\partial b} = 2e = -6$.
3. Update: $w = 1 - 0.05(-12) = 1.6$, $b = 0 - 0.05(-6) = 0.3$.
4. New prediction $1.6 \cdot 2 + 0.3 = 3.5$; new loss $(3.5 - 5)^2 = 2.25$. The loss dropped from 9 to 2.25.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda x, y: x**2 * y + 3 * x * y**2 - 2 * y
fx = lambda x, y: 2 * x * y + 3 * y**2
fy = lambda x, y: x**2 + 6 * x * y - 2

def partial(f, args, i, h=1e-6):
    up, down = list(args), list(args)
    up[i] += h
    down[i] -= h
    return (f(*up) - f(*down)) / (2 * h)

p = (1.0, 2.0)
print("df/dx analytic", fx(*p), " numeric", round(partial(f, p, 0), 5))
print("df/dy analytic", fy(*p), " numeric", round(partial(f, p, 1), 5))

# Gradient descent for y = w x + b using the partial derivatives
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 100)
y = 3.0 * x + 2.0 + rng.normal(scale=1.0, size=100)
w, b, lr = 0.0, 0.0, 0.01
for step in range(2001):
    e = w * x + b - y
    dw, db = 2 * (e * x).mean(), 2 * e.mean()
    w, b = w - lr * dw, b - lr * db
    if step % 500 == 0:
        print(f"step {step:4d}  loss {np.mean(e**2):8.3f}  w {w:.3f}  b {b:.3f}")
```

## [mistakes] Common mistakes

- **Forgetting to hold other variables constant**, e.g. differentiating $x^2y$ with respect to $x$ and also touching the $y$.
- **Dropping the inner derivative** when the variable appears inside a function: $\frac{\partial}{\partial w}(wx - y)^2 = 2(wx - y)\cdot x$, not $2(wx - y)$.
- **Mixing up averages and sums** in loss gradients; the factor $\frac{1}{n}$ changes the effective learning rate.
- **Assuming a zero partial means a minimum.** It only says the slope along that axis is flat at that point.

## [summary] Key takeaways

- A partial derivative changes one input while holding the others fixed.
- Compute it by treating other variables as constants.
- Each weight of a model has its own partial derivative of the loss; together they form the gradient.
- Second and mixed partials describe curvature (the Hessian).
