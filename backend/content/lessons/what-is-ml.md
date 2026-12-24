---
slug: what-is-ml
summary: Machine learning builds programs that improve at a task from experience (data) instead of being explicitly programmed. Learn the core ingredients — data, features, model, loss, optimisation, evaluation — the end-to-end ML workflow, and how to judge whether a problem is a good fit for ML.
difficulty: beginner
minutes: 35
prerequisites: [what-is-ai]
visualizations: [linear-regression, gradient-descent]
next: ml-types
tags: [machine learning, model, training, inference, loss function, generalization, ml workflow, features, labels]
practice:
  - q: "For a house-price predictor, identify the task, experience, performance measure, features, label and model in Mitchell's definition."
    solution: "Task T: predict a house's sale price. Experience E: historical sales with their attributes. Performance P: e.g. mean absolute error on houses not used for training. Features: size, rooms, location, age, etc. Label: sale price. Model: e.g. linear regression or gradient-boosted trees mapping features to price."
  - q: "Is ML a good fit for: (a) computing VAT on invoices, (b) predicting which customers will churn, (c) sorting a list, (d) detecting defects in product photos?"
    solution: "(a) No — exact, known rules; write code. (b) Yes — patterns in behaviour, historical labels, tolerance for errors. (c) No — a deterministic algorithm exists. (d) Yes — visual patterns hard to specify by hand, learnable from labelled images."
  - q: "Training accuracy is 99% and test accuracy is 70%. What does this indicate and what might you try?"
    solution: "Overfitting: the model memorised training data and doesn't generalise. Try more training data, regularisation, a simpler model, fewer/better features, early stopping, data augmentation, or cross-validated hyperparameter tuning — and check for train/test distribution differences or leakage."
interview:
  - q: "Explain the machine-learning workflow end to end."
    a: "Frame the problem (business goal, prediction target, how predictions are used, success metric, baseline); collect and label data; explore and clean it; split into train/validation/test appropriately (by time or group if needed); engineer features or choose representations; train baseline then stronger models; tune hyperparameters with validation/cross-validation; evaluate once on the test set, including error analysis and segment metrics; deploy (batch or online) with the same preprocessing; monitor data drift and performance; and retrain/iterate. Many iterations loop back to data."
  - q: "What is generalisation and why is it the goal of ML?"
    a: "Generalisation is a model's ability to perform well on new, unseen data from the same distribution, not just on its training data. The model is useful only for future inputs, so memorising training examples is worthless. We estimate generalisation with held-out validation/test data and improve it by balancing model capacity against data size (bias-variance trade-off), regularisation and good data."
quiz:
  - kind: mcq
    prompt: "In supervised learning, the label is:"
    options: ["An input feature", "The target value the model learns to predict", "A hyperparameter", "The loss function"]
    answer: 1
    explanation: "Features → model → predicted label."
  - kind: mcq
    prompt: "A hyperparameter is:"
    options: ["Learned from data during training", "Set before training and controls learning (e.g. tree depth, learning rate)", "The output of the model", "The test set"]
    answer: 1
    explanation: "Parameters (weights) are learned; hyperparameters are chosen."
  - kind: mcq
    prompt: "Training minimises:"
    options: ["Test accuracy", "A loss function measuring prediction error on training data (plus regularisation)", "The number of features", "Inference latency"]
    answer: 1
    explanation: "Evaluation then checks generalisation on unseen data."
  - kind: mcq
    prompt: "Inference means:"
    options: ["Training the model", "Using a trained model to make predictions on new inputs", "Cleaning data", "Choosing features"]
    answer: 1
    explanation: "Training happens once (or periodically); inference happens on every request."
---

## [overview] What is machine learning?

**Machine learning (ML)** is building programs that learn to perform a task from **data** rather than from explicitly programmed rules.

Tom Mitchell's classic definition: *a program learns from experience E with respect to task T and performance measure P if its performance on T, measured by P, improves with E.*

Traditional programming vs ML:

```text
Traditional:   rules + data  → program → answers
ML (training): data + answers (labels) → learning algorithm → model (learned rules)
ML (inference): new data → model → predicted answers
```

Core vocabulary:

| Term | Meaning |
|---|---|
| example / sample | one data point (row, image, document) |
| features ($x$) | input variables describing an example |
| label / target ($y$) | what we want to predict |
| model ($f_\theta$) | function mapping features to predictions, with parameters $\theta$ |
| loss | how wrong a prediction is |
| training | finding parameters that minimise loss on training data |
| hyperparameters | settings chosen before training (depth, learning rate, regularisation) |
| inference | using the trained model on new data |
| generalisation | performing well on unseen data |

## [why] Why this matters for AI engineers

- ML is the foundation of almost every AI system: ranking, recommendations, fraud detection, forecasting, vision, speech and LLMs.
- Understanding the **workflow** prevents the most common failures: leakage, wrong metrics, overfitting, training/serving skew.
- Even when using pretrained LLMs, you evaluate, fine-tune, and combine them with classical models — all ML skills.

## [intuition] The intuition

Learning to recognise ripe mangoes: nobody gives you a formula. You squeeze and smell many mangoes, someone tells you which were ripe, and you gradually learn the patterns (colour, softness, smell). ML does the same: features are what you observe, labels are the feedback, the model is your learned judgement, and generalisation is whether you can pick ripe mangoes at a new market.

## [technical] How it works

### The learning problem

Given training data $\{(x_i, y_i)\}_{i=1}^n$, find parameters $\theta$ minimising the empirical loss (plus regularisation):

$$\hat{\theta} = \arg\min_\theta \frac{1}{n}\sum_{i=1}^n L\big(y_i, f_\theta(x_i)\big) + \lambda\, R(\theta)$$

- **Model family**: linear models, trees, ensembles, neural networks, etc. — determines what patterns can be represented.
- **Loss**: squared error (regression), cross-entropy (classification), and many more.
- **Optimisation**: closed-form solutions, gradient descent, tree-growing algorithms.
- **Regularisation**: penalties or constraints that favour simpler models and improve generalisation.

### The real goal: low error on unseen data

Training error is optimistic. We estimate generalisation with data the model never saw: a **validation set** (for choosing models and hyperparameters) and a **test set** (final, untouched estimate). **Underfitting** = too simple to capture the pattern; **overfitting** = memorising noise.

### The ML workflow

1. **Frame the problem**: decision supported, target definition, prediction time, metric, baseline, constraints (latency, cost, fairness).
2. **Data**: collect, label, explore, clean; check leakage.
3. **Split**: train/validation/test (random, stratified, time-based or grouped).
4. **Features/representation**: engineering or pretrained embeddings.
5. **Baseline**: simplest reasonable model (majority class, linear model, heuristic).
6. **Train and tune**: stronger models, hyperparameter search, cross-validation.
7. **Evaluate**: metrics, error analysis, segment performance, calibration.
8. **Deploy**: batch or real-time, with identical preprocessing.
9. **Monitor and iterate**: drift, performance, feedback, retraining.

### When is ML a good fit?

| Good fit | Poor fit |
|---|---|
| patterns exist but are hard to write as rules | exact rules are known and stable |
| enough representative data (and labels) | little or no data |
| some errors are acceptable | errors are unacceptable and must be explainable rule by rule |
| the environment is stable or can be retrained | requirements change faster than data accumulates |

## [simple] A simple program to start with

In machine learning, you give examples and the computer finds the rule.

```python
from sklearn.linear_model import LinearRegression

hours = [[1], [2], [3], [4]]
marks = [20, 40, 60, 80]

model = LinearRegression()
model.fit(hours, marks)           # learn from the examples

print("5 hours ->", round(model.predict([[5]])[0]))
```

```output
5 hours -> 100
```

**What it does:** `fit` means learn, and `predict` means answer. We never told it "multiply by 20"; it found that from the examples.

## [example] Worked example: learning a line from data

House prices (in $1000s) vs size (in m²): (50, 150), (70, 200), (90, 240), (110, 290).

A linear model $\hat{y} = w x + b$ with squared-error loss. The least-squares solution: $\bar{x} = 80$, $\bar{y} = 220$; $w = \frac{\sum (x-\bar{x})(y-\bar{y})}{\sum (x-\bar{x})^2} = \frac{(-30)(-70) + (-10)(-20) + (10)(20) + (30)(70)}{900 + 100 + 100 + 900} = \frac{4600}{2000} = 2.3$; $b = 220 - 2.3 \cdot 80 = 36$.

So $\hat{y} = 2.3x + 36$: each extra m² adds about $2,300. Prediction for 100 m²: 266 → $266k. The model "learned" a rule nobody wrote: that's ML in miniature.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.tree import DecisionTreeRegressor

# Worked example: least squares by hand vs scikit-learn
x = np.array([50, 70, 90, 110], dtype=float)
y = np.array([150, 200, 240, 290], dtype=float)
w = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
b = y.mean() - w * x.mean()
print(f"by hand: y = {w:.2f}x + {b:.1f}; prediction for 100 m2 = {w * 100 + b:.0f}")
lr = LinearRegression().fit(x.reshape(-1, 1), y)
print(f"sklearn: y = {lr.coef_[0]:.2f}x + {lr.intercept_:.1f}")

# Training by gradient descent: the same answer found iteratively by minimising the loss
xs = (x - x.mean()) / x.std()                       # scaled for stable steps
w_, b_ = 0.0, 0.0
for step in range(500):
    pred = w_ * xs + b_
    grad_w, grad_b = 2 * np.mean((pred - y) * xs), 2 * np.mean(pred - y)
    w_, b_ = w_ - 0.1 * grad_w, b_ - 0.1 * grad_b
print(f"gradient descent (unscaled back): slope {w_ / x.std():.2f}, intercept {b_ - w_ * x.mean() / x.std():.1f}")

# Generalisation: training error vs test error for models of different flexibility
rng = np.random.default_rng(0)
size = rng.uniform(40, 200, 300)
price = 2.3 * size + 36 + 25 * np.sin(size / 15) + rng.normal(0, 20, 300)
X_tr, X_te, y_tr, y_te = train_test_split(size.reshape(-1, 1), price, test_size=0.3, random_state=0)
print(f"\n{'model':28s} train MAE   test MAE")
for name, model in [("baseline: predict the mean", None),
                    ("linear regression", LinearRegression()),
                    ("tree, depth 4", DecisionTreeRegressor(max_depth=4, random_state=0)),
                    ("tree, unlimited depth", DecisionTreeRegressor(random_state=0))]:
    if model is None:
        tr_pred, te_pred = np.full(len(y_tr), y_tr.mean()), np.full(len(y_te), y_tr.mean())
    else:
        model.fit(X_tr, y_tr)
        tr_pred, te_pred = model.predict(X_tr), model.predict(X_te)
    print(f"{name:28s} {mean_absolute_error(y_tr, tr_pred):9.1f} {mean_absolute_error(y_te, te_pred):10.1f}")
print("the unlimited tree memorises training data (train MAE 0) but generalises worse than depth 4")
```

## [mistakes] Common mistakes

- **Judging a model by training performance.**
- **Skipping the baseline**, so you can't tell whether ML adds value.
- **Vague problem framing**: unclear target, prediction time or metric.
- **Using ML for problems with exact rules.**
- **Forgetting deployment and monitoring** — a model that works in a notebook isn't a product.
- **Ignoring data quality** while tuning models.

## [summary] Key takeaways

- ML learns a mapping from features to targets by minimising a loss on training data.
- The goal is generalisation to unseen data, estimated with held-out validation and test sets.
- The workflow: frame → data → split → features → baseline → train/tune → evaluate → deploy → monitor.
- Use ML when patterns exist, data is available and some error is acceptable; otherwise write code.
