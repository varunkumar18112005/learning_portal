---
slug: functions-graphs
summary: A function maps inputs to outputs. Understanding common function shapes — linear, polynomial, exponential, logarithmic, sigmoid — and reading their graphs is the starting point for models, activations and loss functions.
difficulty: beginner
minutes: 30
prerequisites: []
visualizations: [activation-functions]
next: limits-continuity
tags: [calculus, functions, graphs, exponential, logarithm, sigmoid, composition]
practice:
  - q: "For f(x) = 2x + 1 and g(x) = x², compute f(g(3)) and g(f(3)). Are they equal?"
    solution: "g(3) = 9, f(9) = 19. f(3) = 7, g(7) = 49. Not equal: function composition depends on order."
  - q: "Evaluate the sigmoid σ(x) = 1/(1 + e^(−x)) at x = 0, 2 and −2."
    solution: "σ(0) = 0.5. σ(2) = 1/(1 + 0.1353) ≈ 0.881. σ(−2) ≈ 0.119 (= 1 − σ(2))."
  - q: "Why do we often work with log(probability) rather than probability?"
    solution: "log turns products into sums (log ab = log a + log b), which is easier to differentiate and avoids numerical underflow when multiplying many small probabilities. It is monotonic, so maximising log-likelihood gives the same answer as maximising likelihood."
interview:
  - q: "Why is a neural network described as a composition of functions?"
    a: "Each layer is a function (a linear map followed by a non-linearity), and the network applies them in sequence: f(x) = f_L(...f_2(f_1(x))). Composition is what lets simple pieces build very complex functions, and the chain rule for composed functions is exactly what backpropagation computes."
  - q: "Why do neural networks need non-linear activation functions?"
    a: "A composition of linear functions is still linear: W2(W1x) = (W2W1)x. Without non-linearities, a deep network is equivalent to a single linear layer and can only learn linear decision boundaries. Non-linear activations (ReLU, GELU, sigmoid, tanh) let the network approximate complex functions."
quiz:
  - kind: numeric
    prompt: "f(x) = 3x − 2. What is f(4)?"
    answer: 10
    tolerance: 0
    explanation: "12 − 2 = 10."
  - kind: mcq
    prompt: "The range (possible outputs) of the sigmoid function is:"
    options: ["(−∞, ∞)", "(0, 1)", "[−1, 1]", "[0, ∞)"]
    answer: 1
    explanation: "It squashes any input into (0, 1), which is why it's used for probabilities."
  - kind: numeric
    prompt: "ln(e³) = ?"
    answer: 3
    tolerance: 0
    explanation: "ln and exp are inverses."
  - kind: mcq
    prompt: "Composing two linear functions gives:"
    options: ["A quadratic function", "A linear function", "An exponential function", "A sigmoid"]
    answer: 1
    explanation: "That's why networks need non-linear activations."
---

## [overview] What is a function?

A **function** $f$ takes an input and produces exactly one output: $y = f(x)$.

- The **domain** is the set of allowed inputs; the **range** is the set of possible outputs.
- The **graph** of $f$ is all the points $(x, f(x))$ drawn on a plane.
- Functions can take many inputs: $f(x_1, x_2) = 3x_1 - 2x_2$. A machine learning model is a function from features to a prediction.

**Composition** chains functions: $(f\circ g)(x) = f(g(x))$, apply g first, then f.

## [why] Why this matters for AI engineers

- A **model** is a function $\hat{y} = f(\mathbf{x}; \boldsymbol\theta)$ with adjustable parameters $\boldsymbol\theta$. Training means choosing $\boldsymbol\theta$.
- A **loss function** maps predictions and targets to a number measuring error.
- **Activation functions** (ReLU, sigmoid, tanh, GELU) give networks their power.
- **Deep networks are compositions** of layer functions; backpropagation is the chain rule for compositions.
- Reading graphs quickly lets you reason about saturation, growth rates and numerical stability.

## [intuition] The intuition

A function is a machine: put something in, get something out, always the same output for the same input. The graph is a picture of the machine's behaviour, showing where it rises, falls, flattens or explodes.

Learning to recognise a few shapes takes you a long way:

| Function | Shape | Where you'll meet it |
|---|---|---|
| Linear $ax + b$ | straight line | linear regression, layers |
| Quadratic $x^2$ | bowl | squared-error loss |
| Exponential $e^x$ | explodes upward | softmax, growth |
| Logarithm $\ln x$ | rises ever more slowly | log-likelihood, cross-entropy |
| Sigmoid $\frac{1}{1 + e^{-x}}$ | S-curve between 0 and 1 | probabilities, gates |
| ReLU $\max(0, x)$ | flat then straight | default deep-learning activation |

::viz[activation-functions]

Explore the activation functions above and notice where each one is flat (gradient near zero) and where it changes quickly.

## [technical] How it works

### Exponentials and logarithms

$e \approx 2.718$. Key rules:

$$e^{a+b} = e^a e^b, \quad \ln(ab) = \ln a + \ln b, \quad \ln(a^k) = k\ln a, \quad \ln(e^x) = x$$

The log turns products into sums. Since a dataset's likelihood is a product of many probabilities, we maximise the **log-likelihood** instead: same optimum, much better numerics.

### The sigmoid and softmax

$$\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma(-x) = 1 - \sigma(x)$$

Softmax generalises it to many classes: $\text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$.

### Properties to look for in a graph

- **Monotonic**: always increasing (or decreasing). Log, exp, sigmoid are monotonic, so they preserve the ordering of inputs.
- **Convex**: bowl-shaped; any line between two points on the graph lies above it. Convex losses have no bad local minima.
- **Saturating**: flattens out at the ends (sigmoid, tanh). Flat regions mean tiny gradients.
- **Continuous / smooth**: no jumps or corners (ReLU has a corner at 0).

### Composition and transformations

$f(x - c)$ shifts the graph right by c; $f(x) + c$ shifts it up; $a f(x)$ stretches it vertically; $f(bx)$ squeezes it horizontally. A neuron $\sigma(wx + b)$ is a sigmoid shifted and stretched by its weight and bias.

## [simple] A simple program to start with

A function takes a number and gives back a number.

```python
def taxi_fare(km):
    return 50 + 10 * km

for km in [0, 1, 2, 3]:
    print(km, "km ->", taxi_fare(km))
```

```output
0 km -> 50
1 km -> 60
2 km -> 70
3 km -> 80
```

**What it does:** The fare starts at 50 and grows by 10 for every km. If you draw these points, you get a straight line that starts at 50.

## [example] Worked example: a single neuron as a function

$f(x) = \sigma(2x - 4)$.

1. Inside: $z = 2x - 4$ is linear; it's 0 when $x = 2$.
2. So $f(2) = \sigma(0) = 0.5$: the neuron's "decision boundary" is at $x = 2$.
3. $f(3) = \sigma(2) \approx 0.881$, $f(1) = \sigma(-2) \approx 0.119$.
4. The weight 2 controls steepness: a bigger weight makes the switch from 0 to 1 sharper. The bias −4 controls where the switch happens.

## [python_full] Full program (longer)

```python
import numpy as np
import matplotlib.pyplot as plt

f = lambda x: 2 * x + 1
g = lambda x: x ** 2
print("f(g(3)) =", f(g(3)), "  g(f(3)) =", g(f(3)))

sigmoid = lambda x: 1 / (1 + np.exp(-x))
relu = lambda x: np.maximum(0, x)
print("sigmoid at -2, 0, 2:", sigmoid(np.array([-2.0, 0.0, 2.0])).round(3))

# Logs turn products into sums and avoid underflow
probs = np.full(2000, 0.01)
print("product of probabilities:", np.prod(probs))          # underflows to 0.0
print("sum of log probabilities:", np.log(probs).sum().round(1))

# A neuron sigma(w x + b): weight sets steepness, bias sets location
x = np.linspace(-6, 6, 400)
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for name, fn in [("x^2", g), ("e^x / 50", lambda t: np.exp(t) / 50), ("relu", relu), ("sigmoid*5", lambda t: 5 * sigmoid(t))]:
    axes[0].plot(x, fn(x), label=name)
axes[0].set_ylim(-1, 8)
axes[0].legend()
axes[0].set_title("common shapes")
for w, b in [(1, 0), (3, 0), (2, -4)]:
    axes[1].plot(x, sigmoid(w * x + b), label=f"w={w}, b={b}")
axes[1].legend()
axes[1].set_title("sigmoid(w x + b)")
plt.tight_layout()
plt.show()
```

## [mistakes] Common mistakes

- **Getting composition order backwards.** $f(g(x))$ applies g first.
- **Taking the log of zero or negative numbers.** Add a small epsilon or use numerically stable functions such as `np.log1p` or `logsumexp`.
- **Overflow in exponentials.** `np.exp(1000)` is infinity; stable softmax subtracts the max first.
- **Ignoring saturation.** Inputs far from 0 put sigmoid/tanh in flat regions where learning stalls.

## [summary] Key takeaways

- A function maps each input to one output; models, losses and activations are functions.
- Know the shapes: linear, quadratic, exponential, logarithm, sigmoid, ReLU.
- Logs turn products into sums, which is why we use log-likelihoods.
- Deep networks are compositions of functions, which is why the chain rule drives training.
