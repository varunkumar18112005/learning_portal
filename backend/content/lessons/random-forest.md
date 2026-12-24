---
slug: random-forest
summary: A random forest averages many decision trees, each trained on a bootstrap sample with random feature subsets at each split, turning high-variance trees into an accurate, robust model. Learn bagging, why decorrelation matters, out-of-bag evaluation, key hyperparameters, feature importance pitfalls, and when to prefer gradient boosting.
difficulty: intermediate
minutes: 40
prerequisites: [decision-trees, bias-variance]
visualizations: [random-forest, decision-tree]
next: svm
tags: [random forest, bagging, bootstrap, ensemble, out of bag, feature importance, permutation importance, decorrelation]
practice:
  - q: "Why does a random forest sample a random subset of features at each split instead of just bagging trees?"
    solution: "With plain bagging, all trees tend to split on the same strong features, so they're highly correlated and averaging reduces variance less (variance of an average ≈ ρσ² + (1−ρ)σ²/B). Random feature subsets (max_features) force diversity, lowering correlation ρ, so the ensemble's variance falls further."
  - q: "What fraction of training rows does a bootstrap sample leave out on average, and what is it used for?"
    solution: "Each row is excluded with probability (1 − 1/n)^n ≈ e^(−1) ≈ 36.8%. These out-of-bag (OOB) rows provide a built-in validation estimate: each row is predicted only by trees that didn't see it (oob_score=True)."
  - q: "Your forest's impurity-based importance ranks a random customer ID column highly. Why, and what should you use instead?"
    solution: "Impurity (MDI) importance is biased toward high-cardinality and continuous features, which offer many split points and can fit noise; it's also computed on training data. Use permutation importance on held-out data (or drop-column importance / SHAP), and remove ID-like columns."
interview:
  - q: "Explain how a random forest works and why it outperforms a single tree."
    a: "Train B decision trees, each on a bootstrap sample of the rows, and at each split consider only a random subset of features (e.g. √p for classification). Trees are grown deep (low bias, high variance). Predictions are averaged (regression) or voted/probability-averaged (classification). Averaging many decorrelated, low-bias trees reduces variance substantially without increasing bias, so the forest generalises much better than one deep tree and is robust to noise and outliers."
  - q: "Random forest vs gradient boosting: when would you choose each?"
    a: "Random forests: strong out-of-the-box performance with little tuning, hard to overfit by adding trees, parallel training, OOB estimates, robust to noisy data. Gradient boosting (XGBoost, LightGBM, CatBoost): usually higher accuracy on tabular data after tuning, since sequential trees reduce bias, but more sensitive to hyperparameters (learning rate, depth, rounds) and can overfit without early stopping. Use forests for quick strong baselines, noisy problems or limited tuning time; use boosting when you need maximum accuracy and can tune."
quiz:
  - kind: mcq
    prompt: "Bagging reduces mainly:"
    options: ["Bias", "Variance", "Irreducible error", "Training time"]
    answer: 1
    explanation: "Averaging high-variance models."
  - kind: numeric
    prompt: "Approximately what percentage of rows are out-of-bag for a given tree? (whole number)"
    answer: 37
    tolerance: 1
    explanation: "e^(-1) ≈ 0.368."
  - kind: mcq
    prompt: "Adding more trees to a random forest:"
    options: ["Causes severe overfitting", "Generally doesn't overfit; performance plateaus", "Always lowers training accuracy", "Increases bias"]
    answer: 1
    explanation: "More trees reduce variance until diminishing returns."
  - kind: mcq
    prompt: "The default max_features for classification in many implementations is about:"
    options: ["All features", "√p", "1", "p/2 always"]
    answer: 1
    explanation: "sklearn's default for classifiers is 'sqrt'."
---

## [overview] What is a random forest?

A **random forest** is an ensemble of decision trees:

1. For each of $B$ trees, draw a **bootstrap sample** (n rows sampled with replacement).
2. Grow a deep tree; at **each split**, consider only a random subset of `max_features` features.
3. Predict by **averaging** (regression) or **averaging class probabilities / voting** (classification).

Two sources of randomness — rows (bagging) and features (random subspace) — make trees diverse; averaging them cancels their individual errors.

## [why] Why this matters for AI engineers

- One of the most reliable **out-of-the-box models for tabular data**: little tuning, robust to outliers and irrelevant features, handles nonlinearity and interactions.
- A strong **baseline** to compare against gradient boosting and neural networks.
- **Out-of-bag** estimates and **feature importance** give fast insight.
- Widely used in production for fraud, credit, churn, medical risk and as a feature-selection tool.

## [intuition] The intuition

Ask one expert and you get their particular biases. Ask 500 experts who each studied a different random subset of cases and were forced to consider different clues, then average their opinions — individual mistakes cancel out, and the crowd is much more reliable. That's the "wisdom of crowds", and it works best when the crowd members are **independent** — hence the randomisation.

## [technical] How it works

### Why averaging helps

If each tree's prediction has variance $\sigma^2$ and pairwise correlation $\rho$, the average of $B$ trees has variance

$$\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$$

More trees shrink the second term; **random feature subsets lower ρ**, shrinking the first. Bias stays about that of one deep tree (low).

### Key hyperparameters

| Hyperparameter | Effect | Typical |
|---|---|---|
| `n_estimators` | more trees → lower variance, more compute; no overfitting | 200–1000 |
| `max_features` | lower → more decorrelated trees, more bias per tree | `sqrt` (clf), 1.0 or 1/3 (reg) |
| `max_depth`, `min_samples_leaf` | limit tree complexity; smooths probabilities | None / 1–5 |
| `max_samples` | bootstrap sample size | default n |
| `class_weight` | imbalanced data | `balanced` |

### Out-of-bag (OOB) evaluation

Each row is absent from about 36.8% of bootstrap samples. Predicting it only with those trees gives an almost-free validation estimate (`oob_score=True`).

### Feature importance

- **Impurity-based (MDI)**: total impurity decrease from splits on each feature. Fast but biased toward high-cardinality features and computed on training data.
- **Permutation importance**: drop in held-out score when a feature is shuffled. More reliable; correlated features share/split importance.
- **SHAP values** for per-prediction explanations.

### Strengths and limitations

| Strengths | Limitations |
|---|---|
| accurate with little tuning | larger, slower models than one tree |
| robust to noise, outliers, scaling | less interpretable than a single tree |
| parallel training | can't extrapolate beyond training targets (regression) |
| OOB validation | probability estimates can need calibration |
| handles nonlinearity and interactions | usually a bit less accurate than tuned boosting |

## [simple] A simple program to start with

A random forest is many trees that vote.

```python
from sklearn.ensemble import RandomForestClassifier

# age, income in thousands
people = [[20, 20], [25, 30], [30, 35], [45, 80], [50, 90], [55, 100]]
bought = ["no", "no", "no", "yes", "yes", "yes"]

forest = RandomForestClassifier(n_estimators=50, random_state=0)
forest.fit(people, bought)

print("Number of trees:", len(forest.estimators_))
print("Age 48, income 85:", forest.predict([[48, 85]])[0])
print("Age 22, income 25:", forest.predict([[22, 25]])[0])
```

```output
Number of trees: 50
Age 48, income 85: yes
Age 22, income 25: no
```

**What it does:** Each tree sees slightly different data and gives its own answer. The forest returns the answer with the most votes, which is safer than trusting one tree.

## [example] Worked example: averaging reduces error

Three trees predict a house price whose true value is $300k: $340k, $270k, $305k. Errors: +40, −30, +5. Average prediction: (340 + 270 + 305)/3 = $305k — error +5, better than two of the three trees. With hundreds of decorrelated trees, positive and negative errors cancel systematically.

Variance formula: single-tree variance σ² = 100, correlation ρ = 0.3, B = 300 trees: 0.3·100 + 0.7·100/300 = 30 + 0.23 ≈ 30.2 — a 70% reduction. With ρ = 0.8 (plain bagging of similar trees): 80.1 — only 20%. Decorrelation is the key.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = make_classification(n_samples=3000, n_features=20, n_informative=6, n_redundant=4,
                           flip_y=0.05, random_state=0, shuffle=False)   # first 6 columns are informative
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

tree = DecisionTreeClassifier(random_state=0).fit(X_tr, y_tr)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=300, random_state=0, n_jobs=1).fit(X_tr, y_tr)
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0, n_jobs=1).fit(X_tr, y_tr)
print(f"single deep tree   train {tree.score(X_tr, y_tr):.3f}  test {tree.score(X_te, y_te):.3f}")
print(f"bagged trees       train {bag.score(X_tr, y_tr):.3f}  test {bag.score(X_te, y_te):.3f}")
print(f"random forest      train {rf.score(X_tr, y_tr):.3f}  test {rf.score(X_te, y_te):.3f}  OOB {rf.oob_score_:.3f}")

# Correlation between trees: feature subsampling decorrelates them
def mean_tree_correlation(estimators, X_eval, cols=None):
    preds = np.array([e.predict_proba(X_eval if cols is None else X_eval[:, c])[:, 1]
                      for e, c in zip(estimators, cols or [None] * len(estimators))])[:50]
    c = np.corrcoef(preds)
    return c[np.triu_indices_from(c, 1)].mean()
print(f"\nmean correlation between trees: bagging {mean_tree_correlation(bag.estimators_, X_te, bag.estimators_features_):.3f}"
      f" | random forest {mean_tree_correlation(rf.estimators_, X_te):.3f}")

# Number of trees: performance plateaus, no overfitting
for n in [1, 10, 50, 200, 500]:
    m = RandomForestClassifier(n_estimators=n, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    print(f"{n:3d} trees: test accuracy {m.score(X_te, y_te):.3f}")

# max_features: the decorrelation knob
for mf in [1, "sqrt", 0.5, 1.0]:
    m = RandomForestClassifier(n_estimators=200, max_features=mf, oob_score=True, random_state=0, n_jobs=1).fit(X_tr, y_tr)
    print(f"max_features={str(mf):5s}: OOB {m.oob_score_:.3f}")

# Out-of-bag fraction
n = 3000
boot = np.random.default_rng(0).integers(0, n, n)
print(f"\nfraction of rows out-of-bag in one bootstrap sample: {1 - len(np.unique(boot)) / n:.3f} (theory {np.exp(-1):.3f})")

# Importance pitfall: three real features plus a random ID-like column with thousands of unique values
rng = np.random.default_rng(1)
X_tr2 = np.column_stack([X_tr[:, :3], rng.permutation(len(X_tr))])
X_te2 = np.column_stack([X_te[:, :3], rng.permutation(len(X_te))])
rf2 = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(X_tr2, y_tr)
perm = permutation_importance(rf2, X_te2, y_te, n_repeats=5, random_state=0, n_jobs=1)
print(f"\n{'feature':10s} impurity  permutation(test)")
for i, name in enumerate(["real_0", "real_1", "real_2", "random_id"]):
    print(f"{name:10s} {rf2.feature_importances_[i]:8.3f} {perm.importances_mean[i]:+12.3f}")
print("impurity importance credits the meaningless ID; permutation importance on test data shows it is useless")
```

## [mistakes] Common mistakes

- **Trusting impurity importance** for decisions; use permutation importance on held-out data.
- **Treating training accuracy (often ~100%) as meaningful** — check OOB or validation.
- **Over-tuning** forests: defaults with enough trees are usually near-optimal; tune `max_features` and `min_samples_leaf` first.
- **Expecting extrapolation** in regression — forests predict within the training target range.
- **Huge forests in latency-critical serving** without considering size and depth limits.
- **Ignoring class imbalance** (use `class_weight`, calibrated probabilities, appropriate metrics).

## [summary] Key takeaways

- Random forest = bagging deep trees + random feature subsets at each split, averaged.
- Averaging decorrelated low-bias trees slashes variance; more trees don't overfit.
- OOB samples (~37%) give built-in validation; permutation importance beats impurity importance.
- A robust, low-tuning tabular baseline; tuned gradient boosting is often slightly more accurate.
