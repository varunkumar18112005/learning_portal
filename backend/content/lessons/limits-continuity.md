---
slug: limits-continuity
summary: A limit describes what a function approaches as its input gets close to a point; continuity means no jumps. Limits define the derivative, and continuity explains why ReLU works, why step functions can't be trained with gradients, and how numerical stability fails.
difficulty: beginner
minutes: 30
prerequisites: [functions-graphs]
visualizations: [derivative]
next: derivatives
tags: [calculus, limits, continuity, differentiability, numerical stability]
practice:
  - q: "Evaluate lim(x→2) (x² − 4)/(x − 2)."
    solution: "Factor: (x − 2)(x + 2)/(x − 2) = x + 2 for x ≠ 2. The limit is 4, even though the function is undefined at x = 2."
  - q: "What are lim(x→∞) σ(x) and lim(x→−∞) σ(x) for the sigmoid?"
    solution: "As x → ∞, e^(−x) → 0 so σ(x) → 1. As x → −∞, e^(−x) → ∞ so σ(x) → 0."
  - q: "Is ReLU continuous at 0? Is it differentiable there?"
    solution: "Continuous: both sides approach 0 and ReLU(0) = 0. Not differentiable: the slope is 0 from the left and 1 from the right. Frameworks just pick a subgradient (usually 0) at exactly 0."
interview:
  - q: "Why can't we train a network with a step activation function using gradient descent?"
    a: "The step function is discontinuous at 0 and flat everywhere else, so its derivative is 0 almost everywhere and undefined at the jump. Gradients carry no information about which way to change the weights. Smooth or piecewise-linear activations (sigmoid, ReLU) give useful non-zero gradients. The same problem appears when you try to optimise accuracy directly, which is why we optimise a smooth surrogate like cross-entropy."
  - q: "Give an example of a numerical-stability issue that a limit helps explain."
    a: "log(softmax) for a large logit: softmax → 1 for the max class and → 0 for the others, so log(0) = −∞ in floating point. Mathematically, log softmax(z)_i = z_i − logsumexp(z), which stays finite; computing it in that form avoids the limit blowing up. Similarly, x·log(x) → 0 as x → 0, so entropy code defines 0·log 0 = 0."
quiz:
  - kind: numeric
    prompt: "lim(x→3) (2x + 1) = ?"
    answer: 7
    tolerance: 0
    explanation: "The function is continuous, so substitute: 7."
  - kind: numeric
    prompt: "lim(x→0) sin(x)/x = ?"
    answer: 1
    tolerance: 0
    explanation: "A classic limit, provable by squeezing."
  - kind: mcq
    prompt: "A function is continuous at a if:"
    options: ["It is defined at a", "lim(x→a) f(x) exists and equals f(a)", "Its derivative exists", "It is increasing"]
    answer: 1
    explanation: "All three: the limit exists, f(a) exists, and they are equal."
  - kind: mcq
    prompt: "Which is true?"
    options: ["Continuous ⇒ differentiable", "Differentiable ⇒ continuous", "Both", "Neither"]
    answer: 1
    explanation: "|x| and ReLU are continuous but not differentiable at 0."
---

## [overview] What are limits and continuity?

The **limit** $\lim_{x\to a} f(x) = L$ says: as $x$ gets closer and closer to $a$ (without necessarily reaching it), $f(x)$ gets closer and closer to $L$.

A function is **continuous** at $a$ if there's no jump, hole or blow-up there:

$$\lim_{x\to a} f(x) = f(a)$$

Informally: you can draw the graph without lifting your pen.

Limits also describe behaviour at infinity, e.g. $\lim_{x\to\infty} \frac{1}{x} = 0$.

## [why] Why this matters for AI engineers

- **The derivative is defined as a limit**, so every gradient you compute rests on this idea.
- **Continuity and smoothness** decide whether gradient-based training works. Step functions and accuracy are not trainable by gradients; sigmoid and cross-entropy are.
- **Asymptotic behaviour** explains saturation (sigmoid → 0 or 1), vanishing gradients and why softmax probabilities never reach exactly 0.
- **Numerical stability**: many NaN/inf bugs are limits behaving badly in floating point (log 0, exp of a huge number, division by ~0).

## [intuition] The intuition

Imagine walking toward a door. Even if the doorway itself is roped off (the function is undefined there), you can tell exactly where you're heading. The limit is "where you're heading", not "where you are".

Continuity means there are no surprises: being close in input means being close in output. That's exactly what gradient descent needs. If a tiny change in weights could cause a huge jump in loss, small steps would be useless.

::viz[derivative]

In this simulation, the secant line between two points becomes the tangent line as the gap $h$ shrinks to 0. That shrinking process is a limit.

## [technical] How it works

### Formal definition (ε–δ)

$\lim_{x\to a} f(x) = L$ means: for every tolerance $\varepsilon > 0$ there's a distance $\delta > 0$ such that $0 < |x - a| < \delta$ implies $|f(x) - L| < \varepsilon$. "However close you want the output to be, I can get it there by making the input close enough."

### Rules

Limits respect arithmetic: the limit of a sum is the sum of the limits, and the same holds for products and quotients (if the denominator's limit is not 0). Polynomials, exp, log (for x > 0), sin and cos are continuous wherever they're defined, so you can just substitute.

### Indeterminate forms

$\frac{0}{0}$ and $\frac{\infty}{\infty}$ need work: factor, simplify, or use L'Hôpital's rule ($\lim \frac{f}{g} = \lim\frac{f'}{g'}$). Classic examples:

$$\lim_{x\to0}\frac{\sin x}{x} = 1, \qquad \lim_{x\to0} x\ln x = 0, \qquad \lim_{n\to\infty}\left(1 + \frac{1}{n}\right)^n = e$$

### One-sided limits and jumps

The **step function** $H(x)$ (0 for $x < 0$, 1 for $x \ge 0$) has left limit 0 and right limit 1 at 0: they differ, so there's no limit and no continuity.

### Continuity vs differentiability

Differentiable ⇒ continuous, but not the other way round. $|x|$ and ReLU are continuous with a **corner** at 0, where the slope from the left (0) and the right (1) disagree.

## [simple] A simple program to start with

A limit is the value that a function gets closer and closer to.

```python
def f(x):
    return (x**2 - 1) / (x - 1)

for x in [1.1, 1.01, 1.001]:
    print(x, "->", round(f(x), 4))
```

```output
1.1 -> 2.1
1.01 -> 2.01
1.001 -> 2.001
```

**What it does:** We cannot use x = 1, because that would divide by zero. But as x gets close to 1, the answer gets close to 2. So the limit is 2.

## [example] Worked example

Evaluate $\lim_{x\to2}\frac{x^2 - 4}{x - 2}$.

1. Substituting gives $\frac{0}{0}$: indeterminate.
2. Factor: $\frac{(x - 2)(x + 2)}{x - 2} = x + 2$ for $x \ne 2$.
3. The limit is $2 + 2 = 4$.

Numerical check: $x = 2.1 \Rightarrow 4.1$; $x = 2.01 \Rightarrow 4.01$; $x = 1.999 \Rightarrow 3.999$. The values close in on 4, even though $f(2)$ itself is undefined: a "hole" in the graph.

## [python_full] Full program (longer)

```python
import numpy as np

f = lambda x: (x**2 - 4) / (x - 2)
for h in (0.1, 0.01, 0.001, -0.001):
    print(f"x = {2 + h:.3f}  f(x) = {f(2 + h):.4f}")

# sin(x)/x -> 1
for x in (0.5, 0.1, 0.001):
    print(f"sin({x})/{x} = {np.sin(x) / x:.6f}")

# x log x -> 0 as x -> 0 (this is why 0 * log 0 is defined as 0 in entropy)
for x in (0.1, 0.001, 1e-8):
    print(f"x log x at {x}: {x * np.log(x):.2e}")

# Sigmoid saturates: limits at +/- infinity
sigmoid = lambda z: 1 / (1 + np.exp(-z))
print("sigmoid(20), sigmoid(-20):", sigmoid(20.0), sigmoid(-20.0))

# A limit going wrong in floating point, and the stable fix
z = np.array([1000.0, 0.0, -1000.0])
with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
    naive = np.log(np.exp(z) / np.exp(z).sum())
stable = z - (z.max() + np.log(np.exp(z - z.max()).sum()))
print("naive log-softmax:", naive)
print("stable log-softmax:", stable)
```

## [mistakes] Common mistakes

- **Confusing the limit with the value.** The limit can exist even where the function is undefined (a hole).
- **Assuming continuous means smooth.** ReLU is continuous but has a corner.
- **Trying to optimise discontinuous metrics directly** (accuracy, step functions) with gradients. Use smooth surrogate losses.
- **Ignoring floating-point limits.** Exponentials overflow around $e^{710}$ in float64 and $e^{89}$ in float32; use stable formulations.

## [summary] Key takeaways

- A limit is the value a function approaches, not necessarily the value it takes.
- Continuous = limit equals value = no jumps.
- Differentiable implies continuous, but corners (ReLU) break differentiability at a point.
- Limits define derivatives and explain saturation and numerical instabilities.
