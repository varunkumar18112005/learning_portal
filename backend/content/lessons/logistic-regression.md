---
slug: logistic-regression
summary: Logistic regression turns a linear score into a probability with the sigmoid function and is trained by minimising cross-entropy — the standard baseline for classification and the output layer of most neural classifiers.
difficulty: beginner
minutes: 60
prerequisites: [linear-regression, gradient-descent, probability-distributions, cross-entropy]
visualizations: [logistic-regression]
next: knn
tags: [classification, sigmoid, log-odds, cross-entropy, decision boundary, calibration]
practice:
  - q: "A model has w = (2, −1), b = 0.5. Compute P(y=1) for x = (1, 2) and x = (2, 1)."
    solution: "z₁ = 2·1 − 1·2 + 0.5 = 0.5 → σ(0.5) = 1/(1+e^−0.5) ≈ 0.622. z₂ = 4 − 1 + 0.5 = 3.5 → σ(3.5) ≈ 0.971."
  - q: "Show that σ'(z) = σ(z)(1 − σ(z))."
    solution: "σ(z) = (1+e^−z)^−1. σ'(z) = e^−z/(1+e^−z)² = [1/(1+e^−z)]·[e^−z/(1+e^−z)] = σ(z)·(1 − σ(z)), because 1 − σ(z) = e^−z/(1+e^−z)."
  - q: "For a single example with y = 1 and predicted p = 0.2, compute the BCE loss and the gradient with respect to the logit z."
    solution: "Loss = −log(0.2) ≈ 1.609. ∂L/∂z = p − y = 0.2 − 1 = −0.8: the update raises z, pushing p up."
  - q: "A coefficient of 0.7 on 'number of support tickets'. Interpret it in odds terms."
    solution: "Each extra ticket multiplies the odds of churn by e^0.7 ≈ 2.01, holding other features fixed — the odds roughly double."
interview:
  - q: "Why is logistic regression called regression if it is used for classification?"
    a: "It regresses the log-odds of the positive class linearly on the features: log(p/(1−p)) = wᵀx + b. The output is a continuous probability; classification happens only when you apply a threshold. It is a generalised linear model with a logit link."
  - q: "Why is cross-entropy used instead of MSE?"
    a: "Cross-entropy is the negative log-likelihood of a Bernoulli model, so minimising it gives maximum-likelihood estimates. It is convex in the weights for logistic regression, and its gradient (p − y)x does not vanish for confident wrong predictions. MSE through a sigmoid is non-convex, and its gradient contains σ'(z), which goes to zero when the model is confidently wrong."
  - q: "What happens when the data is perfectly linearly separable?"
    a: "The likelihood can be increased forever by scaling w up, so weights diverge to infinity and the probabilities become 0/1. Regularisation (L2, the default in scikit-learn) keeps weights finite. Gradient descent without regularisation converges in direction to the max-margin solution."
  - q: "How do you extend logistic regression to multiple classes?"
    a: "Multinomial (softmax) regression: one weight vector per class, p(k|x) = exp(w_kᵀx)/Σⱼexp(wⱼᵀx), trained with categorical cross-entropy. Alternatively one-vs-rest binary classifiers. Softmax regression is exactly the final layer of a neural classifier."
quiz:
  - kind: numeric
    prompt: "What is σ(0)?"
    answer: 0.5
    tolerance: 0.0001
    explanation: "σ(0) = 1/(1 + e⁰) = 1/2."
  - kind: mcq
    prompt: "The decision boundary of logistic regression (threshold 0.5) is:"
    options: ["A circle", "The set where wᵀx + b = 0 — a hyperplane", "Always vertical", "Wherever the sigmoid's derivative is 0"]
    answer: 1
    explanation: "p = 0.5 exactly when the logit is 0, which is a linear hyperplane."
  - kind: numeric
    prompt: "Binary cross-entropy for one example with y = 1 and p = 0.5 (natural log)? Round to 3 decimals."
    answer: 0.693
    tolerance: 0.002
    explanation: "−ln(0.5) = 0.693."
  - kind: mcq
    prompt: "The gradient of mean BCE with respect to w for logistic regression is:"
    options: ["Xᵀ(p − y)/n", "Xᵀ(y − p)²/n", "σ'(Xw)/n", "Xᵀy/n"]
    answer: 0
    explanation: "The σ' terms cancel, leaving the clean expression Xᵀ(p − y)/n."
  - kind: mcq
    prompt: "A coefficient of −0.5 means a one-unit increase in that feature:"
    options: ["Decreases the probability by 0.5", "Multiplies the odds by e^−0.5 ≈ 0.61", "Has no effect", "Multiplies the probability by 0.5"]
    answer: 1
    explanation: "Coefficients act additively on log-odds, so multiplicatively on odds."
  - kind: mcq
    prompt: "On perfectly separable data without regularisation, logistic regression weights:"
    options: ["Converge to zero", "Grow without bound", "Oscillate", "Equal the linear regression weights"]
    answer: 1
    explanation: "Scaling w up always increases the likelihood when every point is classified correctly."
---

## [overview] Concept overview

Logistic regression predicts the **probability** that an example belongs to the positive class. It computes a linear score (the *logit*) and squashes it into $(0, 1)$ with the sigmoid function:

$$p(y=1\mid\mathbf{x}) = \sigma(\mathbf{w}^\top\mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^\top\mathbf{x}+b)}}$$

It is trained by minimising **binary cross-entropy**, has a linear decision boundary, gives well-behaved probabilities, and its coefficients are interpretable as changes in log-odds. Every neural network classifier ends with exactly this operation (or its multi-class version, softmax).

## [problem] What problem does it solve?

Many decisions are yes/no: will this customer churn, is this transaction fraud, is this email spam, will this patient be readmitted? We need more than a label — we need a **probability**, so we can rank cases, choose thresholds by cost, and combine with other information. Linear regression can't do this: its outputs are unbounded and its squared loss behaves badly for 0/1 targets.

## [why] Why should an AI Engineer learn it?

- It is the default **baseline** for any classification task and is often deployed as-is in regulated settings (credit, healthcare) because it is interpretable.
- Sigmoid + cross-entropy is the **output layer and loss** of binary neural classifiers; softmax + cross-entropy for multi-class. Understanding the gradient $p - y$ explains how all of them learn.
- It introduces thresholds, calibration, log-odds and regularisation — all core interview topics.

## [easy] Easy explanation

First, compute a **score** by adding up weighted evidence, exactly like linear regression: "+2 points for each support ticket, −1 point for each year as a customer…". The score can be any number.

Then turn the score into a probability with an **S-shaped curve** (the sigmoid): very negative scores → close to 0%, very positive → close to 100%, score 0 → exactly 50%.

Training adjusts the weights so that real positives get high probabilities and real negatives get low ones. Being confidently wrong is punished very heavily.

## [simple] A simple program to start with

Logistic regression answers yes-or-no questions and gives a chance.

```python
from sklearn.linear_model import LogisticRegression

hours = [[1], [2], [3], [6], [7], [8]]
passed = [0, 0, 0, 1, 1, 1]              # 1 = pass

model = LogisticRegression()
model.fit(hours, passed)

for h in [2, 5, 8]:
    chance = model.predict_proba([[h]])[0][1]
    print(h, "hours -> chance to pass:", round(chance * 100), "%")
```

```output
2 hours -> chance to pass: 7 %
5 hours -> chance to pass: 63 %
8 hours -> chance to pass: 97 %
```

**What it does:** `predict_proba` gives the chance of each answer, and `[0][1]` takes the chance of "pass". More hours give a higher chance.

## [analogy] Real-world analogy

A doctor estimating the chance of a disease adds up risk factors: smoker (+), age (+), exercise (−). The total is a "risk score". But the chance of disease can't be −40% or 130%, so the doctor maps the score through a curve that saturates: beyond a certain score, more risk factors barely change an already-near-certain diagnosis. The sigmoid is that curve, and logistic regression learns the risk weights from patient records.

## [technical] Detailed technical explanation

**Model.** Logit $z = \mathbf{w}^\top\mathbf{x} + b$; probability $p = \sigma(z)$. Equivalently, the **log-odds** are linear:
$$\log\frac{p}{1-p} = \mathbf{w}^\top\mathbf{x} + b.$$

**Loss.** For labels $y_i\in\{0,1\}$, the negative log-likelihood (binary cross-entropy):
$$L(\mathbf{w}, b) = -\frac{1}{n}\sum_{i=1}^n \big[y_i\log p_i + (1-y_i)\log(1-p_i)\big].$$
It is **convex** in $(\mathbf{w}, b)$, so gradient-based optimisers find the global optimum.

**Gradient.** $\nabla_\mathbf{w} L = \frac{1}{n}X^\top(\mathbf{p} - \mathbf{y})$, $\partial L/\partial b = \overline{(p - y)}$. Same form as linear regression, with predictions passed through σ. There is no closed form; use gradient descent, Newton's method / IRLS, or quasi-Newton (L-BFGS, the scikit-learn default).

**Decision rule.** Predict 1 if $p \ge t$. The boundary $\mathbf{w}^\top\mathbf{x} + b = \text{logit}(t)$ is a hyperplane. Choose $t$ using validation data and the costs of false positives vs false negatives — not automatically 0.5.

**Regularisation.** L2 (default) or L1 penalties; the hyper-parameter `C` in scikit-learn is the **inverse** strength $1/\lambda$. Scale features first.

**Interpretation.** $e^{w_j}$ is the **odds ratio**: a one-unit increase in $x_j$ multiplies the odds by $e^{w_j}$, holding the rest fixed.

**Multi-class.** Softmax regression: $p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}$ with $z_k = \mathbf{w}_k^\top\mathbf{x} + b_k$, trained with categorical cross-entropy.

**Calibration.** Unregularised logistic regression on a well-specified model is naturally well calibrated: among examples given $p = 0.3$, about 30% are positive. Class weighting or resampling breaks this — recalibrate if you need true probabilities.

## [math] Mathematical explanation

$$\sigma(z) = \frac{1}{1+e^{-z}}, \qquad \sigma'(z) = \sigma(z)\big(1-\sigma(z)\big), \qquad \sigma(-z) = 1 - \sigma(z)$$

| Symbol | Meaning |
|---|---|
| $z = \mathbf{w}^\top\mathbf{x}+b$ | logit (log-odds), any real number |
| $p = \sigma(z)$ | predicted probability of class 1 |
| $\frac{p}{1-p}$ | odds; $\log$ of it is the logit |
| $y \in \{0,1\}$ | true label |
| $\ell = -[y\log p + (1-y)\log(1-p)]$ | per-example cross-entropy |

Loss as a function of the logit, for $y=1$: $\ell = \log(1+e^{-z})$ (softplus). For confident correct predictions ($z\to\infty$) the loss → 0; for confident mistakes ($z \to -\infty$) it grows **linearly** in $|z|$, so the gradient stays large.

## [derivation] Step-by-step derivation

Derive the gradient of the per-example loss with respect to $\mathbf{w}$.

1. $\ell = -y\log p - (1-y)\log(1-p)$, with $p = \sigma(z)$, $z = \mathbf{w}^\top\mathbf{x}+b$.
2. $\frac{\partial\ell}{\partial p} = -\frac{y}{p} + \frac{1-y}{1-p} = \frac{p - y}{p(1-p)}$.
3. $\frac{\partial p}{\partial z} = p(1-p)$.
4. Chain rule: $\frac{\partial\ell}{\partial z} = \frac{p-y}{p(1-p)}\cdot p(1-p) = p - y$. The sigmoid's derivative **cancels**.
5. $\frac{\partial z}{\partial\mathbf{w}} = \mathbf{x}$, so $\nabla_\mathbf{w}\ell = (p - y)\,\mathbf{x}$ and $\partial\ell/\partial b = p - y$.
6. Averaging over the dataset: $\nabla_\mathbf{w}L = \frac{1}{n}X^\top(\mathbf{p}-\mathbf{y})$.

**Convexity.** The Hessian is $\frac{1}{n}X^\top S X$ with $S = \text{diag}(p_i(1-p_i)) \succeq 0$, which is positive semi-definite — so the loss is convex. Newton's method uses this Hessian directly (iteratively reweighted least squares).

**Why the likelihood is Bernoulli.** Each label is modelled as $y_i \sim \text{Bernoulli}(p_i)$, so $P(y_i) = p_i^{y_i}(1-p_i)^{1-y_i}$. Taking $-\log$ and averaging gives the cross-entropy above.

## [example] Solved numerical example

One feature (hours of product usage per week), weights $w = 0.8$, $b = -4$.

| Customer | $x$ | $z = 0.8x - 4$ | $p = \sigma(z)$ | label $y$ | loss $-\log p$ or $-\log(1-p)$ |
|---|---|---|---|---|---|
| A | 2 | −2.4 | 0.083 | 0 | 0.087 |
| B | 5 | 0.0 | 0.500 | 1 | 0.693 |
| C | 8 | 2.4 | 0.917 | 1 | 0.087 |
| D | 7 | 1.6 | 0.832 | 0 | 1.784 |

Mean loss = (0.087 + 0.693 + 0.087 + 1.784)/4 ≈ 0.663.

One gradient step with η = 0.1: errors $p - y$ = (0.083, −0.5, −0.083, 0.832).
- $\partial L/\partial w = \frac14(2·0.083 + 5·(−0.5) + 8·(−0.083) + 7·0.832) = \frac14(0.166 − 2.5 − 0.664 + 5.824) ≈ 0.707$
- $\partial L/\partial b = \frac14(0.083 − 0.5 − 0.083 + 0.832) ≈ 0.083$
- New $w = 0.8 − 0.0707 = 0.729$, $b = −4 − 0.0083 = −4.008$.

Customer D (heavy user, did not convert) dominates the gradient — the model lowers $w$ to be less confident about heavy users.

## [visual] Graphical representation

The sigmoid is an S-curve centred at $z = 0$ with slope 1/4 there. In feature space, colour each point by $p$: you see a smooth band of transition around a straight decision line. Larger $\|\mathbf{w}\|$ makes the band sharper; regularisation keeps it soft.

## [simulation] Interactive simulation

Train logistic regression with gradient descent on two-dimensional data. Watch the decision boundary rotate into place, the probability shading sharpen, and the loss curve fall. Try a large learning rate, change the regularisation, and make the classes overlap or separate perfectly.

::viz[logistic-regression]

## [python_full] Full program (longer)

From scratch with NumPy:

```python
import numpy as np

rng = np.random.default_rng(0)
n = 400
X = np.vstack([rng.normal([-1, -1], 1.0, (n // 2, 2)), rng.normal([1.5, 1.0], 1.0, (n // 2, 2))])
y = np.r_[np.zeros(n // 2), np.ones(n // 2)]

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

w, b, lr, lam = np.zeros(2), 0.0, 0.5, 0.01
for epoch in range(1000):
    p = sigmoid(X @ w + b)
    grad_w = X.T @ (p - y) / n + lam * w      # L2 regularisation
    grad_b = (p - y).mean()
    w -= lr * grad_w
    b -= lr * grad_b

p = sigmoid(X @ w + b)
loss = -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
acc = ((p >= 0.5) == y).mean()
print(f"w={np.round(w, 3)}  b={b:.3f}  loss={loss:.3f}  accuracy={acc:.3f}")
print("odds ratios:", np.round(np.exp(w), 2))
```

With scikit-learn, including probabilities and a threshold chosen on validation data:

```python
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
clf.fit(X_tr, y_tr)
proba = clf.predict_proba(X_te)[:, 1]
print(f"ROC-AUC: {roc_auc_score(y_te, proba):.3f}")
print(classification_report(y_te, proba >= 0.5, digits=3))
```

## [walkthrough] Code walkthrough

- `np.clip` inside the sigmoid prevents overflow in `exp` for very negative logits.
- `X.T @ (p - y) / n` is the gradient we derived; `lam * w` is the L2 penalty's gradient (the bias is not regularised).
- `1e-12` inside the logs avoids `log(0)`; scikit-learn uses numerically stable `log1p`/`logsumexp` internally.
- `np.exp(w)` converts weights into odds ratios for interpretation.
- In the scikit-learn version, `StandardScaler` sits inside the pipeline so it is fitted on training data only. `C` is the inverse regularisation strength. ROC-AUC is threshold-free; the classification report uses the 0.5 threshold — in a real project choose the threshold by costs.

## [usecase] Practical AI application

- **Credit scoring and risk models** where regulators require interpretable coefficients and reason codes.
- **Click-through-rate prediction**: large-scale logistic regression on hashed sparse features powered ad systems for years, and is still used as a fast stage in ranking funnels.
- **Linear probes** on frozen embeddings to test what a model has learned.
- **Calibration** (Platt scaling) of other models' scores: fit a one-feature logistic regression on held-out scores.
- **Output layers** of neural networks: sigmoid for multi-label, softmax for multi-class.

## [mistakes] Common mistakes

- **Using 0.5 as the threshold** without considering class imbalance and costs.
- **Judging by accuracy** on imbalanced data — use precision/recall, PR-AUC, ROC-AUC.
- **Forgetting feature scaling** — regularisation and solver convergence depend on it.
- **Reading coefficients as probability changes** — they change log-odds; the effect on $p$ depends on where you are on the curve.
- **Leaving class weights on and trusting the probabilities** — they are no longer calibrated.
- **Assuming a linear boundary is enough** — add interactions or splines, or use a non-linear model if residual analysis shows curvature.

## [summary] Summary and revision notes

- $p = \sigma(\mathbf{w}^\top\mathbf{x}+b)$; log-odds are linear in $\mathbf{x}$.
- Loss: binary cross-entropy = Bernoulli negative log-likelihood; convex.
- Gradient: $X^\top(\mathbf{p}-\mathbf{y})/n$ — the sigmoid derivative cancels.
- Decision boundary is linear; the threshold is a business decision.
- $e^{w_j}$ = odds ratio. Regularise and scale features.
- Softmax regression generalises to $K$ classes; it is the last layer of neural classifiers.

## [research] Research-level notes

- **Implicit bias:** on separable data, gradient descent on unregularised logistic loss converges in direction to the L2 max-margin separator at rate $O(1/\log t)$ (Soudry et al., 2018) — linking logistic regression to SVMs and to generalisation in over-parameterised networks.
- **Calibration theory:** proper scoring rules (log loss, Brier score) are minimised by the true probabilities, which is why log-loss training yields calibrated models when well-specified. Modern deep networks are often over-confident; temperature scaling (Guo et al., 2017) is softmax-regression calibration with one parameter.
- **High-dimensional asymptotics:** when $d/n$ is not small, MLE coefficients are biased upward in magnitude and classical p-values are wrong (Sur & Candès, 2019).
- **Large-scale training:** FTRL-Proximal with L1 for sparse CTR models (McMahan et al., 2013).
