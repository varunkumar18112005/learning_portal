---
slug: mle
summary: Maximum Likelihood Estimation picks the parameters that make the observed data most probable. It is the principle behind most loss functions — MSE, cross-entropy and the next-token loss of every LLM are negative log-likelihoods.
difficulty: intermediate
minutes: 40
prerequisites: [probability-distributions, derivatives]
visualizations: [distributions, logistic-regression]
next: map-estimation
tags: [statistics, maximum likelihood, log-likelihood, cross-entropy, estimation]
practice:
  - q: "You flip a coin 10 times and see 7 heads. Derive the MLE of p."
    solution: "L(p) = p⁷(1−p)³. log L = 7 log p + 3 log(1−p). Derivative 7/p − 3/(1−p) = 0 → p̂ = 7/10 = 0.7."
  - q: "Data 2.1, 1.9, 2.4, 2.0 come from N(μ, σ²). What are the MLEs of μ and σ²?"
    solution: "μ̂ = sample mean = 2.1. σ̂² = (1/n)Σ(x − 2.1)² = (0 + 0.04 + 0.09 + 0.01)/4 = 0.035. (The MLE divides by n, not n − 1, so it's slightly biased.)"
  - q: "Show that maximising the likelihood of y = f(x) + ε with Gaussian noise is equivalent to minimising squared error."
    solution: "log L = Σ[−(yᵢ − f(xᵢ))²/(2σ²) − log(σ√(2π))]. With σ fixed, maximising it means minimising Σ(yᵢ − f(xᵢ))²."
interview:
  - q: "How does maximum likelihood relate to the loss functions used in deep learning?"
    a: "Training minimises the negative log-likelihood of the data under the model. Gaussian outputs give MSE, Bernoulli outputs (sigmoid) give binary cross-entropy, categorical outputs (softmax) give categorical cross-entropy, and an LLM's next-token loss is the NLL of the observed tokens under the predicted categorical distributions. Equivalently, minimising NLL minimises the KL divergence from the empirical data distribution to the model."
  - q: "What are the weaknesses of MLE?"
    a: "It can overfit with little data or many parameters (e.g. assigning probability 0 to unseen events; 3/3 heads gives p̂ = 1). It ignores prior knowledge, can be biased in small samples (the variance MLE divides by n), may not exist or be unique, and is sensitive to model misspecification. Regularisation / MAP estimation and Bayesian methods address the overfitting and prior issues."
quiz:
  - kind: numeric
    prompt: "In 50 trials you observe 12 successes. What is the MLE of the success probability?"
    answer: 0.24
    tolerance: 0.001
    explanation: "Successes / trials."
  - kind: mcq
    prompt: "We maximise the log-likelihood instead of the likelihood because:"
    options: ["It gives a different answer", "Products become sums, which are easier and numerically stable", "Logs make the function convex always", "It's required by law"]
    answer: 1
    explanation: "Log is monotonic, so the argmax is unchanged."
  - kind: mcq
    prompt: "Minimising categorical cross-entropy for a softmax classifier is:"
    options: ["Unrelated to MLE", "Maximum likelihood estimation", "MAP with a Gaussian prior", "Least squares"]
    answer: 1
    explanation: "Cross-entropy with one-hot labels = negative log-likelihood."
  - kind: mcq
    prompt: "The MLE of a normal distribution's mean is:"
    options: ["The median", "The sample mean", "The mode of the histogram", "Zero"]
    answer: 1
    explanation: "Set the derivative of the log-likelihood to zero."
---

## [overview] What is maximum likelihood estimation?

You have data and a model family with unknown parameters $\theta$ (a coin's bias, a Gaussian's mean, a neural network's weights). **Maximum likelihood estimation (MLE)** chooses the parameters under which the observed data would have been **most probable**:

$$\hat\theta_{\text{MLE}} = \arg\max_\theta\ p(\text{data}\mid\theta) = \arg\max_\theta \prod_{i=1}^{n} p(x_i\mid\theta)$$

The function $L(\theta) = p(\text{data}\mid\theta)$, viewed as a function of $\theta$, is the **likelihood**. In practice we maximise the **log-likelihood** (or minimise the negative log-likelihood, NLL):

$$\hat\theta = \arg\min_\theta\ -\sum_{i=1}^{n}\log p(x_i\mid\theta)$$

## [why] Why this matters for AI engineers

MLE is the reason the standard losses exist:

| Model output | Assumed distribution | NLL = loss |
|---|---|---|
| Real number | Gaussian | mean squared error |
| Probability (sigmoid) | Bernoulli | binary cross-entropy |
| Class probabilities (softmax) | Categorical | categorical cross-entropy |
| Count | Poisson | Poisson loss |
| Next token in an LLM | Categorical over the vocabulary | next-token cross-entropy |

Understanding this lets you **design** losses for new problems (choose the right noise model) and understand failure modes like overconfidence and overfitting.

## [intuition] The intuition

You find a coin and flip it 10 times: 7 heads. Which bias is most believable? If $p = 0.5$, seeing 7 heads is somewhat unlikely. If $p = 0.9$, you'd expect more heads. $p = 0.7$ makes the data most likely, so that's the MLE.

MLE asks: "Which version of the world would have made what I saw least surprising?"

::viz[distributions]

In the simulation, slide a distribution's parameters to make it fit a set of points: the best-fitting setting is the one that puts the most probability where the data are.

## [technical] How it works

### Recipe

1. Write the likelihood of all data (assuming i.i.d.): $L(\theta) = \prod_i p(x_i\mid\theta)$.
2. Take logs: $\ell(\theta) = \sum_i\log p(x_i\mid\theta)$.
3. Maximise: set $\nabla_\theta\ell = 0$ and solve, or use gradient descent on $-\ell$ when there's no closed form (neural networks).

### Classic results

- **Bernoulli** with $k$ successes in $n$ trials: $\hat p = k/n$.
- **Normal**: $\hat\mu = \bar x$, $\hat\sigma^2 = \frac1n\sum(x_i - \bar x)^2$ (biased; divides by $n$).
- **Poisson**: $\hat\lambda = \bar x$.
- **Categorical**: $\hat p_k = \text{count}_k/n$.

### Conditional likelihood for supervised learning

For models of $p(y\mid\mathbf{x};\theta)$:

$$\hat\theta = \arg\min_\theta -\sum_i\log p(y_i\mid\mathbf{x}_i;\theta)$$

Logistic regression: $p(y = 1\mid\mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x})$ ⇒ the NLL is binary cross-entropy, which is convex but has no closed-form solution, so it's solved iteratively.

### Properties

- **Consistent**: converges to the true parameter as $n\to\infty$ (if the model is correct).
- **Asymptotically efficient and normal**: for large $n$, it has the smallest possible variance among unbiased estimators.
- **Invariant**: the MLE of $g(\theta)$ is $g(\hat\theta)$.
- **Overfits with little data**: 3 heads in 3 flips gives $\hat p = 1$, assigning zero probability to tails. Priors (MAP) or smoothing fix this.

### MLE = minimising KL divergence

Minimising the average NLL is equivalent to minimising $\text{KL}(p_{\text{data}}\,\|\,p_\theta)$: making the model distribution as close as possible to the empirical data distribution.

## [simple] A simple program to start with

Maximum likelihood asks: which value explains the data best?

```python
# We tossed a coin 10 times and saw 7 heads.
def likelihood(chance):
    return chance ** 7 * (1 - chance) ** 3

for chance in [0.3, 0.5, 0.7, 0.9]:
    print(chance, "->", round(likelihood(chance), 5))
```

```output
0.3 -> 8e-05
0.5 -> 0.00098
0.7 -> 0.00222
0.9 -> 0.00048
```

**What it does:** The largest number belongs to 0.7. So the best guess for the chance of heads is 0.7, which is also 7 out of 10.

## [example] Worked example: a click-through rate

An ad was shown 200 times and clicked 9 times. Model: each impression is Bernoulli($p$).

1. $\ell(p) = 9\log p + 191\log(1 - p)$.
2. $\ell'(p) = \frac{9}{p} - \frac{191}{1 - p} = 0 \Rightarrow p = 9/200 = 0.045$.
3. Check the second derivative: $-\frac{9}{p^2} - \frac{191}{(1-p)^2} < 0$ ⇒ maximum.
4. The NLL at the MLE (the "loss") is $-(9\log0.045 + 191\log0.955)\approx36.7$ nats, or 0.184 nats per impression, which is exactly the binary cross-entropy of predicting 0.045 for every impression.

## [python_full] Full program (longer)

```python
import numpy as np

# Bernoulli MLE by grid search vs the closed form
clicks, n = 9, 200
p_grid = np.linspace(0.001, 0.2, 2000)
loglik = clicks * np.log(p_grid) + (n - clicks) * np.log(1 - p_grid)
print("grid MLE:", p_grid[loglik.argmax()].round(4), " closed form:", clicks / n)
print("NLL per impression:", round(-loglik.max() / n, 4))

# Normal MLE: mean and (biased) variance
x = np.array([2.1, 1.9, 2.4, 2.0])
print("mu_hat:", x.mean(), " sigma2_hat (MLE, /n):", x.var().round(4), " unbiased (/n-1):", x.var(ddof=1).round(4))

# MLE by gradient descent: logistic regression = minimising binary cross-entropy
rng = np.random.default_rng(0)
X = np.c_[np.ones(500), rng.normal(size=(500, 2))]
w_true = np.array([-0.5, 2.0, -1.0])
y = (rng.random(500) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
w = np.zeros(3)
for _ in range(3000):
    p = 1 / (1 + np.exp(-X @ w))
    w -= 0.1 * X.T @ (p - y) / len(y)          # gradient of the mean NLL
p = 1 / (1 + np.exp(-X @ w))
nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
print("estimated w:", w.round(2), " true:", w_true, " mean NLL:", round(nll, 4))

# MLE overfits tiny samples: 3 heads in 3 flips
print("MLE after HHH:", 3 / 3, "-> P(tails) = 0. Add-one (Laplace) smoothing:", (3 + 1) / (3 + 2))
```

## [mistakes] Common mistakes

- **Confusing likelihood with probability of the parameters.** $L(\theta)$ is $p(\text{data}\mid\theta)$, not $p(\theta\mid\text{data})$.
- **Multiplying raw probabilities** (underflow); always sum log-probabilities.
- **Trusting MLE with tiny data**, which yields extreme, overconfident estimates.
- **Picking a loss without thinking about the noise model**: MSE for heavy-tailed targets or classification is a poor likelihood choice.

## [summary] Key takeaways

- MLE chooses parameters that make the observed data most probable.
- Maximise the log-likelihood (minimise NLL); for many models there's a closed form, otherwise use gradient descent.
- MSE, cross-entropy and the LLM training loss are all NLLs under different distributions.
- MLE can overfit small samples; priors (MAP) and smoothing help.
