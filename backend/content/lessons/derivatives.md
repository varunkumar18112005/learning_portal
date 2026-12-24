---
slug: derivatives
summary: A derivative measures how fast a function's output changes when its input changes — the slope of the tangent line. Derivatives tell an optimiser which way to move every weight, so they are the engine of all model training.
difficulty: beginner
minutes: 40
prerequisites: [limits-continuity]
visualizations: [derivative, gradient-descent]
next: partial-derivatives
tags: [calculus, derivative, slope, differentiation rules, optimization]
practice:
  - q: "Differentiate f(x) = 3x⁴ − 2x² + 7x − 5."
    solution: "f'(x) = 12x³ − 4x + 7 (power rule term by term; the constant disappears)."
  - q: "Differentiate g(x) = x²·eˣ and h(x) = ln(x)/x."
    solution: "Product rule: g' = 2x·eˣ + x²·eˣ = eˣ(x² + 2x). Quotient rule: h' = ((1/x)·x − ln x·1)/x² = (1 − ln x)/x²."
  - q: "Show that the derivative of the sigmoid is σ(x)(1 − σ(x)), and find its maximum value."
    solution: "σ = (1 + e^(−x))^(−1). σ' = e^(−x)/(1 + e^(−x))² = [1/(1 + e^(−x))]·[e^(−x)/(1 + e^(−x))] = σ(1 − σ). It peaks at x = 0 with value 0.5·0.5 = 0.25, which is why deep sigmoid networks suffer vanishing gradients (each layer multiplies the gradient by at most 0.25)."
  - q: "Find the minimum of L(w) = (w − 3)² + 1 by setting the derivative to zero."
    solution: "L'(w) = 2(w − 3) = 0 → w = 3. L''(w) = 2 > 0, so it is a minimum with L(3) = 1."
interview:
  - q: "What does a derivative tell you, in the context of training a model?"
    a: "The derivative of the loss with respect to a parameter is the rate at which the loss changes if you nudge that parameter. Its sign says which direction increases the loss, so gradient descent moves the opposite way; its magnitude says how sensitive the loss is. At a minimum the derivative is zero."
  - q: "What's the difference between numerical, symbolic and automatic differentiation?"
    a: "Numerical differentiation approximates the derivative with finite differences (f(x+h) − f(x−h))/2h: simple but approximate, sensitive to h, and costs one evaluation pair per parameter. Symbolic differentiation manipulates formulas exactly but expressions can blow up. Automatic differentiation (what PyTorch/JAX do) applies the chain rule to the actual sequence of operations, giving exact derivatives at machine precision for about the cost of a few forward passes. Numerical derivatives are still useful for gradient checking."
quiz:
  - kind: mcq
    prompt: "The derivative of x⁵ is:"
    options: ["x⁴", "5x⁴", "5x⁵", "x⁶/6"]
    answer: 1
    explanation: "Power rule: n·xⁿ⁻¹."
  - kind: numeric
    prompt: "f(x) = x² + 3x. What is f'(2)?"
    answer: 7
    tolerance: 0
    explanation: "f'(x) = 2x + 3 → 7."
  - kind: mcq
    prompt: "The derivative of eˣ is:"
    options: ["x·eˣ⁻¹", "eˣ", "ln x", "1/x"]
    answer: 1
    explanation: "eˣ is its own derivative."
  - kind: numeric
    prompt: "What is the maximum value of the sigmoid's derivative?"
    answer: 0.25
    tolerance: 0.001
    explanation: "σ'(0) = 0.5 × 0.5."
  - kind: mcq
    prompt: "At a local minimum of a smooth function, the derivative is:"
    options: ["Positive", "Negative", "Zero", "Infinite"]
    answer: 2
    explanation: "The tangent is horizontal."
---

## [overview] What is a derivative?

The **derivative** of $f$ at $x$ is the instantaneous rate of change of $f$: the slope of the tangent line to the graph at that point.

$$f'(x) = \frac{df}{dx} = \lim_{h\to0}\frac{f(x + h) - f(x)}{h}$$

- $f'(x) > 0$: the function is increasing there.
- $f'(x) < 0$: decreasing.
- $f'(x) = 0$: flat; a candidate minimum, maximum or saddle point.
- $|f'(x)|$ large: steep, very sensitive to changes in $x$.

## [why] Why this matters for AI engineers

Training a model means minimising a loss $L(\mathbf{w})$. The derivative $\frac{dL}{dw}$ tells you, for each weight:

- **which direction** reduces the loss (opposite to the sign), and
- **how much** the loss reacts (the magnitude).

Gradient descent, $w \leftarrow w - \eta\frac{dL}{dw}$, is nothing more than "follow the derivative downhill". Every deep learning framework is, at its core, a machine for computing derivatives automatically.

## [intuition] The intuition

Think of driving a car. Your position changes over time; the **speedometer** shows the derivative: how fast position is changing right now, not on average over the trip.

On a graph: pick two points on the curve, draw the line between them (a **secant**), and measure its slope. Now slide the second point closer and closer. The secant turns into the **tangent**, and its slope becomes the derivative.

::viz[derivative]

Shrink $h$ in the simulation and watch the secant's slope converge to the true derivative.

## [technical] How it works

### Rules you'll use constantly

| Function | Derivative |
|---|---|
| $c$ (constant) | $0$ |
| $x^n$ | $n x^{n-1}$ |
| $e^x$ | $e^x$ |
| $a^x$ | $a^x\ln a$ |
| $\ln x$ | $1/x$ |
| $\sin x$, $\cos x$ | $\cos x$, $-\sin x$ |
| $\sigma(x)$ (sigmoid) | $\sigma(x)(1 - \sigma(x))$ |
| $\tanh x$ | $1 - \tanh^2 x$ |
| $\text{ReLU}(x)$ | $1$ if $x > 0$, else $0$ |

### Combination rules

- **Sum**: $(f + g)' = f' + g'$
- **Constant multiple**: $(cf)' = cf'$
- **Product**: $(fg)' = f'g + fg'$
- **Quotient**: $\left(\frac{f}{g}\right)' = \frac{f'g - fg'}{g^2}$
- **Chain rule**: $\frac{d}{dx}f(g(x)) = f'(g(x))\,g'(x)$ (its own lesson next, as it powers backpropagation)

### Second derivative

$f''(x)$ is the derivative of the derivative: it measures **curvature**. $f'' > 0$ means bowl-shaped (convex, a minimum when $f' = 0$); $f'' < 0$ means cap-shaped (a maximum). In optimisation, curvature decides how big a step is safe.

### Numerical derivatives

The **central difference** $\frac{f(x + h) - f(x - h)}{2h}$ approximates $f'(x)$ with error proportional to $h^2$. With $h \approx 10^{-5}$ it's an excellent way to check hand-written gradients ("gradient checking").

## [simple] A simple program to start with

A derivative tells you how fast something is changing right now.

```python
def distance(time):
    return time ** 2

small = 0.001
speed = (distance(3 + small) - distance(3)) / small
print("Speed at time 3:", round(speed, 2))
```

```output
Speed at time 3: 6.0
```

**What it does:** We move time forward a tiny bit and see how much the distance changes. The answer is about 6, which matches the rule: the derivative of `x²` is `2x`, and 2 × 3 = 6.

## [example] Worked example: minimising a loss by hand

Fit a single weight $w$ so that $y = wx$ matches the data points (1, 2), (2, 4.1), (3, 5.9) under squared error:

$$L(w) = (w - 2)^2 + (2w - 4.1)^2 + (3w - 5.9)^2$$

1. Differentiate each term with the chain rule: $\frac{d}{dw}(aw - b)^2 = 2a(aw - b)$.
2. $L'(w) = 2(w - 2) + 4(2w - 4.1) + 6(3w - 5.9) = 28w - 55.8$.
3. Set to zero: $w = 55.8/28 \approx 1.993$.
4. $L''(w) = 28 > 0$, so this is a minimum.

Gradient descent would reach the same $w$ step by step; with only one parameter we could solve it directly.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda x: 3 * x**4 - 2 * x**2 + 7 * x - 5
df = lambda x: 12 * x**3 - 4 * x + 7            # derived by hand

def central_diff(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

for x in (-1.0, 0.0, 2.0):
    print(f"x={x:4}: analytic {df(x):9.4f}   numerical {central_diff(f, x):9.4f}")

# Sigmoid derivative and its maximum
sigmoid = lambda z: 1 / (1 + np.exp(-z))
z = np.linspace(-6, 6, 1201)
ds = sigmoid(z) * (1 - sigmoid(z))
print("max sigmoid derivative:", ds.max().round(4), "at z =", z[ds.argmax()])

# Minimise L(w) with the derivative, by gradient descent
x = np.array([1.0, 2.0, 3.0])
y = np.array([2.0, 4.1, 5.9])
L = lambda w: ((w * x - y) ** 2).sum()
dL = lambda w: (2 * x * (w * x - y)).sum()
w, lr = 0.0, 0.02
for step in range(30):
    w -= lr * dL(w)
print("gradient descent w:", round(w, 4), "  closed form:", round(55.8 / 28, 4), "  loss:", round(L(w), 4))
```

## [mistakes] Common mistakes

- **Forgetting the chain rule** on inner functions, e.g. $\frac{d}{dx}e^{3x} = 3e^{3x}$, not $e^{3x}$.
- **Treating $f'(x) = 0$ as proof of a minimum.** It could be a maximum or a saddle point; check the second derivative or the surrounding values.
- **Choosing a bad $h$ in numerical derivatives.** Too large is inaccurate; too small suffers floating-point cancellation. $10^{-5}$ to $10^{-6}$ with central differences is a good default in float64.
- **Ignoring non-differentiable points** (ReLU at 0, |x| at 0). Frameworks use a subgradient; it rarely matters, but know it's happening.

## [summary] Key takeaways

- The derivative is the slope of the tangent: the instantaneous rate of change.
- Know the basic rules (power, exp, log, sigmoid, ReLU) and the sum, product, quotient and chain rules.
- Setting the derivative to zero finds candidate optima; the second derivative tells minimum from maximum.
- Gradient descent follows the negative derivative; numerical derivatives are great for checking your gradients.
