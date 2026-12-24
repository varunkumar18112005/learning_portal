---
slug: loss-functions
summary: A loss function turns "how wrong is the model?" into a single number that training minimises. Choosing MSE, MAE, Huber, cross-entropy, hinge or a ranking loss decides what your model actually learns to care about.
difficulty: beginner
minutes: 40
prerequisites: [mle, derivatives]
visualizations: [linear-regression, logistic-regression]
next: convex-optimization
tags: [optimization, loss function, mse, mae, huber, cross-entropy, hinge]
practice:
  - q: "Targets (3, 5, 8), predictions (2, 5, 12). Compute MSE and MAE. Which is affected more by the last error?"
    solution: "Errors (−1, 0, 4). MSE = (1 + 0 + 16)/3 ≈ 5.67. MAE = (1 + 0 + 4)/3 ≈ 1.67. MSE is dominated by the 4-unit error (16 of the 17 squared units)."
  - q: "A binary classifier predicts p = 0.9 for a positive example and p = 0.2 for another positive example. Compute the binary cross-entropy for each."
    solution: "−ln(0.9) ≈ 0.105 and −ln(0.2) ≈ 1.609. Confident wrong-ish predictions are penalised much more heavily."
  - q: "Your regression target has rare but huge outliers (data-entry errors). Which loss would you choose and why?"
    solution: "Huber (or MAE): quadratic for small errors (smooth, efficient) but linear for large ones, so outliers don't dominate the gradient the way they do with MSE."
interview:
  - q: "Why do we use cross-entropy instead of MSE for classification?"
    a: "Cross-entropy is the negative log-likelihood of a Bernoulli/categorical model, so it's the statistically principled choice. With a sigmoid/softmax output its gradient is simply (p − y), which stays large when the model is confidently wrong; MSE through a sigmoid has gradient (p − y)·p(1 − p), which vanishes when p saturates near 0 or 1, so learning stalls exactly when the model is badly wrong. For logistic regression, cross-entropy is also convex while MSE is not."
  - q: "How do you handle class imbalance through the loss function?"
    a: "Weight the loss per class (e.g. inverse frequency) so minority-class errors cost more; use focal loss, which down-weights easy, well-classified examples; or optimise a ranking/AUC-oriented loss. Then tune the decision threshold on validation data for the business metric, since weighting changes the calibration of predicted probabilities."
quiz:
  - kind: mcq
    prompt: "Which regression loss is most sensitive to outliers?"
    options: ["MAE", "MSE", "Huber", "Quantile"]
    answer: 1
    explanation: "Squaring makes large errors dominate."
  - kind: numeric
    prompt: "Binary cross-entropy for true label 1 and predicted probability 0.5? (natural log, 3 decimals)"
    answer: 0.693
    tolerance: 0.001
    explanation: "−ln(0.5)."
  - kind: mcq
    prompt: "Minimising MAE makes the prediction approach the target's:"
    options: ["Mean", "Median", "Mode", "Maximum"]
    answer: 1
    explanation: "MSE → conditional mean; MAE → conditional median."
  - kind: mcq
    prompt: "The hinge loss max(0, 1 − y·f(x)) is used by:"
    options: ["Linear regression", "Support vector machines", "K-means", "PCA"]
    answer: 1
    explanation: "It only penalises points inside or on the wrong side of the margin."
  - kind: mcq
    prompt: "With softmax + cross-entropy, the gradient with respect to the logits is:"
    options: ["p(1 − p)", "p − y", "log p", "y / p"]
    answer: 1
    explanation: "Predicted probabilities minus the one-hot target."
---

## [overview] What is a loss function?

A **loss function** $\ell(\hat y, y)$ measures how bad a single prediction $\hat y$ is compared with the truth $y$. The **cost** or **objective** averages it over the data (often plus a regulariser):

$$J(\theta) = \frac1n\sum_{i=1}^{n}\ell\big(f(\mathbf{x}_i;\theta),\,y_i\big)\ (+\ \lambda R(\theta))$$

Training is the search for $\theta$ that minimises $J$. Whatever the loss rewards, the model learns, so the loss is where you tell the model what matters.

## [why] Why this matters for AI engineers

- The loss determines **what the model predicts**: MSE predicts the mean, MAE the median, a quantile loss a percentile.
- It determines **robustness to outliers** and **behaviour under class imbalance**.
- It must be **differentiable** (or nearly) for gradient-based training, which is why we optimise cross-entropy rather than accuracy directly.
- LLM pre-training, fine-tuning (cross-entropy), RLHF reward models (pairwise ranking loss) and contrastive embedding models (InfoNCE) are all defined by their losses.

## [intuition] The intuition

A loss is a penalty schedule. MSE is a strict teacher whose penalty grows with the **square** of the mistake: being off by 10 costs 100× more than being off by 1, so it bends over backwards to avoid big misses (and gets distracted by outliers). MAE charges **proportionally**: off by 10 costs 10× more. Cross-entropy charges very little for confident correct answers and **enormously** for confident wrong ones.

::viz[linear-regression]

Drag points far away in the regression simulation and watch how strongly the squared-error fit is pulled toward them.

## [technical] How it works

### Regression losses

| Loss | Formula | Predicts | Notes |
|---|---|---|---|
| MSE | $(y - \hat y)^2$ | mean | smooth; outlier-sensitive; Gaussian NLL |
| MAE | $\lvert y - \hat y\rvert$ | median | robust; gradient constant; Laplace NLL |
| Huber | quadratic if $\lvert e\rvert\le\delta$, linear beyond | between | robust and smooth |
| Quantile (pinball) | $\max(q e, (q - 1)e)$ | q-th quantile | prediction intervals, p90 latency |
| Log-cosh | $\log\cosh(e)$ | ≈ mean | smooth Huber-like |

### Classification losses

- **Binary cross-entropy**: $-[y\log p + (1 - y)\log(1 - p)]$, with $p = \sigma(z)$.
- **Categorical cross-entropy**: $-\log p_{\text{true class}}$, with $\mathbf{p} = \text{softmax}(\mathbf{z})$. Its gradient w.r.t. the logits is $\mathbf{p} - \mathbf{y}$.
- **Hinge** (SVM): $\max(0, 1 - y\,f(\mathbf{x}))$ with $y\in\{-1, +1\}$; zero once a point is beyond the margin.
- **Focal loss**: $-(1 - p_t)^\gamma\log p_t$, which down-weights easy examples (object detection, imbalance).
- **Label smoothing**: replace one-hot targets with $(1 - \epsilon)$ and $\epsilon/K$ to reduce overconfidence.

### Ranking and representation losses

- **Pairwise / margin ranking**: $\max(0, m - (s_{\text{pos}} - s_{\text{neg}}))$; RLHF reward models use $-\log\sigma(r_{\text{chosen}} - r_{\text{rejected}})$.
- **Contrastive / InfoNCE**: a softmax cross-entropy over one positive and many negatives; used to train embedding models (CLIP, sentence encoders).
- **Triplet loss**: keep an anchor closer to its positive than to its negative by a margin.

### Surrogate losses

Metrics like accuracy, F1 and AUC are piecewise-constant in the weights (zero gradient almost everywhere). We minimise a smooth **surrogate** (cross-entropy, hinge) that correlates with the metric, then tune thresholds on validation data.

## [simple] A simple program to start with

A loss is one number that says how wrong the predictions are.

```python
real_prices = [100, 200, 300]
guesses = [110, 190, 330]

total = 0
for real, guess in zip(real_prices, guesses):
    error = real - guess
    total = total + error ** 2

print("Mean squared error:", round(total / 3, 1))
```

```output
Mean squared error: 366.7
```

**What it does:** The errors are -10, 10 and -30. We square them so that they are all positive and big mistakes count more. A smaller loss is better.

## [example] Worked example

Three predictions of house prices (in \$k): truth (300, 250, 400), predicted (310, 240, 520).

- Errors: (+10, −10, +120).
- MSE $= (100 + 100 + 14400)/3 = 4866.7$. RMSE ≈ 69.8.
- MAE $= (10 + 10 + 120)/3 = 46.7$.
- Huber with δ = 20: small errors give $\frac12e^2 = 50$ each; the big one gives $\delta(|e| - \frac\delta2) = 20(120 - 10) = 2200$. Mean ≈ 766.7.

Under MSE the third house supplies 99% of the loss, so the model will contort itself to fix that one prediction. Huber and MAE spread attention more evenly.

## [python_full] Full program (longer)

```python
import numpy as np

def mse(y, p):
    return np.mean((y - p) ** 2)
def mae(y, p):
    return np.mean(np.abs(y - p))
def huber(y, p, d=20.0):
    e = np.abs(y - p)
    return np.mean(np.where(e <= d, 0.5 * e**2, d * (e - d / 2)))
def bce(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))

y = np.array([300.0, 250.0, 400.0])
p = np.array([310.0, 240.0, 520.0])
print(f"MSE {mse(y, p):.1f}  MAE {mae(y, p):.1f}  Huber {huber(y, p):.1f}")

# MSE -> mean, MAE -> median: best constant prediction for skewed data
data = np.array([1, 2, 2, 3, 3, 3, 4, 50.0])
c = np.linspace(0, 50, 5001)
print("argmin MSE:", c[np.argmin([mse(data, v) for v in c])], " mean:", data.mean())
print("argmin MAE:", c[np.argmin([mae(data, v) for v in c])], " median:", np.median(data))

# Cross-entropy punishes confident mistakes
for prob in (0.9, 0.6, 0.2, 0.01):
    print(f"true=1, p={prob:4}: BCE = {bce(np.array([1.0]), np.array([prob])):.3f}")

# Gradient w.r.t. the logit: cross-entropy vs MSE through a sigmoid
z = np.array([-6.0, -2.0, 0.0])
s = 1 / (1 + np.exp(-z))
target = 1.0
print("logit:", z)
print("CE  grad (p - y):        ", (s - target).round(4))
print("MSE grad (p - y)p(1 - p):", ((s - target) * s * (1 - s)).round(4), "<- vanishes when confidently wrong")

# Softmax cross-entropy and its gradient
logits = np.array([2.0, 0.5, -1.0])
onehot = np.array([0, 1, 0])
probs = np.exp(logits - logits.max())
probs /= probs.sum()
print("CE:", round(-np.log(probs[1]), 4), " grad:", (probs - onehot).round(4))
```

## [mistakes] Common mistakes

- **Using MSE for classification**: slow learning from saturated sigmoids and poorly calibrated outputs.
- **Applying softmax twice**: PyTorch's `CrossEntropyLoss` expects raw logits, not probabilities.
- **Computing log(0)**: clip probabilities or use the numerically stable "with logits" versions.
- **Optimising a loss that doesn't match the business metric** without checking that improvements transfer.
- **Comparing loss values across different losses or datasets.** Their scales differ.

## [summary] Key takeaways

- The loss defines what the model learns; the objective averages it and may add a regulariser.
- Regression: MSE (mean, outlier-sensitive), MAE (median, robust), Huber (both), quantile (percentiles).
- Classification: cross-entropy (NLL; gradient $\mathbf{p} - \mathbf{y}$), hinge (margins), focal (imbalance).
- Ranking and contrastive losses train reward models and embeddings; non-differentiable metrics need surrogates.
