---
slug: decision-trees
summary: A decision tree predicts by asking a sequence of yes/no questions about features, choosing each split greedily to make the resulting groups as pure as possible — interpretable, non-linear, and the building block of random forests and gradient boosting.
difficulty: beginner
minutes: 60
prerequisites: [entropy, classification-metrics, bias-variance]
visualizations: [decision-tree]
next: random-forest
tags: [trees, CART, gini, entropy, information gain, pruning, interpretability]
practice:
  - q: "A node has 6 positives and 4 negatives. Compute its Gini impurity and entropy (bits)."
    solution: "p = 0.6. Gini = 1 − (0.6² + 0.4²) = 1 − 0.52 = 0.48. Entropy = −0.6·log₂0.6 − 0.4·log₂0.4 = 0.442 + 0.529 = 0.971 bits."
  - q: "That node is split into a left child (5+, 1−) and a right child (1+, 3−). Compute the weighted Gini after the split and the Gini gain."
    solution: "Left: p = 5/6 → Gini = 1 − (0.694 + 0.028) = 0.278. Right: p = 1/4 → 1 − (0.0625 + 0.5625) = 0.375. Weighted = 0.6·0.278 + 0.4·0.375 = 0.167 + 0.15 = 0.317. Gain = 0.48 − 0.317 = 0.163."
  - q: "How many candidate thresholds does CART evaluate for a numeric feature with 1,000 distinct values at a node? What's the cost of finding the best split over d features?"
    solution: "Up to 999 thresholds (midpoints between consecutive sorted values). Sorting costs O(n log n) per feature, then one linear sweep updating class counts evaluates all thresholds in O(n), so O(d·n log n) per node (histogram-based methods reduce this to O(d·n) with binning)."
  - q: "A regression tree leaf contains targets 3, 5, 10. What does it predict and what is its squared-error impurity?"
    solution: "Prediction = mean = 6. Impurity (MSE) = ((3−6)² + (5−6)² + (10−6)²)/3 = (9 + 1 + 16)/3 = 8.67."
interview:
  - q: "How does a decision tree decide where to split?"
    a: "At each node it tries every feature and every candidate threshold (midpoints between sorted values; subsets for categorical features) and picks the split that maximises impurity reduction: the parent's impurity minus the weighted average impurity of the children. Classification uses Gini or entropy; regression uses variance (MSE) reduction. It is greedy: the locally best split, not globally optimal."
  - q: "Why do decision trees overfit and how do you control it?"
    a: "An unrestricted tree keeps splitting until leaves are pure, memorising noise — low bias, very high variance; small data changes produce completely different trees. Controls: max_depth, min_samples_leaf, min_samples_split, max_leaf_nodes, min_impurity_decrease, and cost-complexity pruning (ccp_alpha) tuned with cross-validation. Or average many trees (random forests) or build shallow trees sequentially (boosting)."
  - q: "What are the advantages of trees over linear models?"
    a: "They capture non-linear relationships and feature interactions automatically, need no feature scaling, handle mixed numeric/categorical data, are robust to monotonic transformations and outliers in features, and small trees are easy to explain as rules. Downsides: high variance, axis-aligned staircase boundaries, poor extrapolation, and greedy, unstable structure."
  - q: "Is impurity-based feature importance reliable?"
    a: "It's biased toward features with many possible split points (continuous or high-cardinality), and is computed on training data, so it can rate noise features as important. Prefer permutation importance on validation data or SHAP values."
quiz:
  - kind: numeric
    prompt: "Gini impurity of a node with class proportions (0.5, 0.5)?"
    answer: 0.5
    tolerance: 0.001
    explanation: "1 − (0.25 + 0.25) = 0.5, the maximum for two classes."
  - kind: numeric
    prompt: "Entropy (bits) of a node with proportions (0.5, 0.5)?"
    answer: 1
    tolerance: 0.001
    explanation: "−2·0.5·log₂0.5 = 1 bit."
  - kind: mcq
    prompt: "A pure node (all one class) has Gini impurity:"
    options: ["1", "0.5", "0", "undefined"]
    answer: 2
    explanation: "1 − 1² = 0."
  - kind: mcq
    prompt: "Why don't decision trees need feature scaling?"
    options: ["They normalise internally", "Splits compare a single feature to a threshold, which is unaffected by monotonic rescaling", "They only use categorical features", "They use distances between points"]
    answer: 1
    explanation: "Rescaling moves the threshold but produces the same partition."
  - kind: mcq
    prompt: "Increasing min_samples_leaf generally:"
    options: ["Increases variance", "Reduces overfitting (smoother, simpler tree)", "Makes the tree deeper", "Has no effect"]
    answer: 1
    explanation: "Leaves must contain more samples, limiting how finely the tree can fit noise."
  - kind: mcq
    prompt: "A regression tree's prediction in a leaf is:"
    options: ["The median of all training targets", "The mean of the training targets in that leaf", "A linear model", "The most common feature value"]
    answer: 1
    explanation: "The mean minimises squared error within the leaf."
---

## [overview] Concept overview

A **decision tree** predicts by asking a series of simple questions: *Is income > 50k? Is age ≤ 30? Has the customer called support more than twice?* Each question splits the data into two groups; each final group (a **leaf**) predicts the majority class (classification) or the average value (regression).

The tree is learned by repeatedly choosing the question that best **separates** the training data into purer groups. Trees are interpretable, handle non-linear patterns and interactions, need no feature scaling, and are the building blocks of the two most successful tabular methods: **random forests** and **gradient boosting**.

## [problem] What problem does it solve?

Linear models assume each feature pushes the prediction up or down by a fixed amount. Real relationships often involve thresholds and interactions: *loan risk is high if debt-to-income > 0.4, but only for applicants with short credit histories.* A tree discovers these rules automatically and expresses them in a form humans can read and audit.

## [why] Why should an AI Engineer learn it?

- Gradient-boosted trees (XGBoost, LightGBM, CatBoost) are the **state of the art for tabular data** — the most common data in industry. You can't tune them well without understanding single trees.
- Trees explain concepts you need everywhere: greedy optimisation, impurity and information gain, overfitting via depth, pruning and the bias–variance trade-off.
- Shallow trees are used as **interpretable surrogate models** for explaining black boxes.

## [easy] Easy explanation

Think of the game "20 Questions". To guess an animal, good players ask questions that split the possibilities roughly in half and separate very different answers: "Is it a mammal?" is better than "Is it a zebra?".

A decision tree learns which questions to ask, in which order, from data. At each step it chooses the question that makes the resulting groups **most uniform**. It stops when groups are pure enough or too small to split further, and predicts the most common answer in each group.

## [simple] A simple program to start with

A decision tree asks simple questions, one after another.

```python
from sklearn.tree import DecisionTreeClassifier, export_text

# temperature, is it raining?
days = [[30, 0], [25, 0], [28, 1], [10, 0], [8, 0], [31, 1]]
play = ["yes", "yes", "no", "no", "no", "no"]

tree = DecisionTreeClassifier(random_state=0)
tree.fit(days, play)

print(export_text(tree, feature_names=["temperature", "rain"]))
print("26 degrees, dry:", tree.predict([[26, 0]])[0])
```

```output
|--- rain <= 0.50
|   |--- temperature <= 17.50
|   |   |--- class: no
|   |--- temperature >  17.50
|   |   |--- class: yes
|--- rain >  0.50
|   |--- class: no

26 degrees, dry: yes
```

**What it does:** The printed tree shows the questions that the model learned. Read it from the top, like a flow chart, until you reach an answer.

## [analogy] Real-world analogy

A hospital triage protocol: *Is the patient breathing? → Is the heart rate above 120? → Is there chest pain?* Each answer routes the patient down a branch to a decision (immediate care, urgent, standard). The protocol is a decision tree written by experts; a learned decision tree is the same thing, discovered from records of past patients and outcomes.

## [technical] Detailed technical explanation

**Structure.** Internal nodes test one feature against a threshold ($x_j \le t$) or a category set; branches are outcomes; leaves hold predictions. A tree partitions the feature space into axis-aligned rectangles.

**Learning (CART, greedy top-down):**
1. Start with all training data at the root.
2. For each feature $j$ and candidate threshold $t$, split the node's data into $L = \{x_j\le t\}$ and $R = \{x_j > t\}$.
3. Score the split by impurity decrease:
$$\Delta = I(\text{parent}) - \frac{n_L}{n}I(L) - \frac{n_R}{n}I(R).$$
4. Apply the best split; recurse on each child.
5. Stop when a stopping rule is hit (max depth, min samples, no positive gain, pure node).

**Impurity measures**
- **Gini** (CART default): $G = 1 - \sum_k p_k^2$ — the probability of mislabelling a random sample if labelled randomly by the node's class distribution.
- **Entropy**: $H = -\sum_k p_k\log_2 p_k$; impurity decrease = **information gain** (ID3/C4.5).
- **Regression**: variance/MSE $\frac{1}{n}\sum_i(y_i - \bar y)^2$, leaf predicts the mean (or MAE with the median).

Gini and entropy usually choose the same splits; Gini is slightly cheaper (no logarithm).

**Efficient split search.** Sort each feature once; sweep thresholds left to right, moving one sample at a time from right to left and updating class counts — each threshold is evaluated in O(1). Histogram-based implementations (LightGBM, scikit-learn's HistGradientBoosting) bin features into ~256 buckets for speed.

**Regularisation / pruning**
- *Pre-pruning*: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`, `min_impurity_decrease`.
- *Post-pruning* (cost-complexity): minimise $R(T) + \alpha|T|$ (error plus α × number of leaves); choose α by cross-validation (`ccp_alpha`).

**Properties**
- No scaling needed; invariant to monotonic feature transforms.
- Captures interactions automatically (a split within a split).
- Missing values: surrogate splits (CART), learned default directions (XGBoost/LightGBM).
- **High variance**: small data changes → different trees. Ensembles fix this.
- Can't extrapolate: predictions are constant outside the training range.

## [math] Mathematical explanation

For a node with class proportions $p_1,\dots,p_K$:

$$\text{Gini} = 1 - \sum_{k=1}^K p_k^2 \qquad \text{Entropy} = -\sum_{k=1}^K p_k\log_2 p_k$$

**Information gain** of splitting set $S$ into $\{S_v\}$:
$$IG(S) = H(S) - \sum_v\frac{|S_v|}{|S|}H(S_v)$$

**Regression split criterion** (variance reduction):
$$\Delta = \text{Var}(S) - \frac{|S_L|}{|S|}\text{Var}(S_L) - \frac{|S_R|}{|S|}\text{Var}(S_R)$$

**Cost-complexity pruning:** for subtree $T$ with $|T|$ leaves,
$$R_\alpha(T) = \sum_{\text{leaves } \ell}\ \sum_{i\in\ell}\text{loss}_i + \alpha|T|.$$
Larger α prefers smaller trees; the sequence of optimal subtrees is nested, so all α can be explored efficiently.

## [derivation] Step-by-step derivation

**Why the leaf prediction is the mean (regression) or majority (classification).**

1. A regression leaf predicts a constant $c$ for its samples; squared error $\sum_i(y_i - c)^2$.
2. Derivative: $-2\sum_i(y_i - c) = 0 \Rightarrow c = \frac{1}{n}\sum_i y_i$ — the mean. (With absolute error, the minimiser is the median.)
3. For classification with 0-1 loss, predicting class $k$ makes $n(1 - p_k)$ errors, minimised by the majority class. For probability estimates under log loss, the optimum is the class proportions $p_k$.

**Gini as expected error.** Draw a sample from the node and label it randomly according to the node's class distribution. P(wrong) $= \sum_k p_k(1 - p_k) = 1 - \sum_k p_k^2$ — the Gini impurity.

**Why the weighted average of child impurities never exceeds the parent's** (for Gini and entropy): both are concave functions of the class distribution, and the parent's distribution is the weighted average of the children's. By Jensen's inequality, $I(\text{parent}) \ge \sum_v w_vI(\text{child}_v)$, so gain ≥ 0. Gains only reach 0 when children have the same distribution as the parent.

## [example] Solved numerical example

Predict whether a customer buys (Y/N) from 8 customers:

| age | income | bought |
|---|---|---|
| 22 | low | N |
| 25 | high | Y |
| 31 | low | N |
| 35 | high | Y |
| 42 | low | Y |
| 47 | high | Y |
| 52 | low | N |
| 60 | high | Y |

Root: 5 Y, 3 N → Gini = 1 − (0.625² + 0.375²) = 1 − (0.391 + 0.141) = **0.469**.

**Split A: income = high?**
- high: 4 Y, 0 N → Gini 0
- low: 1 Y, 3 N → Gini = 1 − (0.0625 + 0.5625) = 0.375
- weighted = 0.5·0 + 0.5·0.375 = 0.1875 → **gain = 0.281**

**Split B: age ≤ 33?**
- ≤ 33: 1 Y, 2 N → Gini = 1 − (0.111 + 0.444) = 0.444
- > 33: 4 Y, 1 N → Gini = 1 − (0.64 + 0.04) = 0.32
- weighted = 0.375·0.444 + 0.625·0.32 = 0.167 + 0.2 = 0.367 → gain = 0.102

The tree splits on **income** first. The low-income branch (1 Y, 3 N) can be split further on age: low income and age between 33 and 50 → the buyer (42). With depth 2 the tree fits the data perfectly — but with 8 samples, that second split is probably fitting noise.

## [visual] Graphical representation

Two views. The **tree diagram**: a root box ("income = high?"), branches to child boxes, leaves showing class counts. The **feature-space view**: the plane carved into rectangles by horizontal and vertical lines, each rectangle coloured by its predicted class — a staircase-shaped boundary, never diagonal.

## [simulation] Interactive simulation

Grow a tree depth by depth on 2-D data. Watch each split appear as a line in feature space, inspect Gini values per node, and follow a point's decision path. Increase the depth until the tree carves out single noisy points — then reduce it again to see overfitting disappear.

::viz[decision-tree]

## [python_full] Full program (longer)

A CART classifier from scratch (Gini, exhaustive threshold search), compared with scikit-learn:

```python
import numpy as np

def gini(y):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y) / len(y)
    return 1.0 - np.sum(p ** 2)

def best_split(X, y, min_leaf=1):
    best = (None, None, 0.0)                     # feature, threshold, gain
    parent = gini(y)
    n = len(y)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for t in (values[:-1] + values[1:]) / 2:  # midpoints
            left = X[:, j] <= t
            nl = left.sum()
            if nl < min_leaf or n - nl < min_leaf:
                continue
            gain = parent - (nl * gini(y[left]) + (n - nl) * gini(y[~left])) / n
            if gain > best[2] + 1e-12:
                best = (j, t, gain)
    return best

def build(X, y, depth=0, max_depth=3, min_leaf=1):
    j, t, gain = best_split(X, y, min_leaf)
    if depth == max_depth or j is None or gain <= 0:
        return {"leaf": True, "pred": int(np.bincount(y).argmax()), "n": len(y)}
    left = X[:, j] <= t
    return {"leaf": False, "feature": j, "threshold": float(t), "gain": round(gain, 4),
            "left": build(X[left], y[left], depth + 1, max_depth, min_leaf),
            "right": build(X[~left], y[~left], depth + 1, max_depth, min_leaf)}

def predict_one(node, x):
    while not node["leaf"]:
        node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
    return node["pred"]

def show(node, indent=""):
    if node["leaf"]:
        print(f"{indent}predict {node['pred']} (n={node['n']})")
        return
    print(f"{indent}x{node['feature']} <= {node['threshold']:.2f}  (gain {node['gain']})")
    show(node["left"], indent + "  ")
    show(node["right"], indent + "  ")

# The worked example: features = [age, income_high]
X = np.array([[22, 0], [25, 1], [31, 0], [35, 1], [42, 0], [47, 1], [52, 0], [60, 1]], float)
y = np.array([0, 1, 0, 1, 1, 1, 0, 1])
tree = build(X, y, max_depth=2)
show(tree)

# Larger comparison with scikit-learn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
Xm, ym = make_moons(600, noise=0.3, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(Xm, ym, test_size=0.3, random_state=0)
for depth in [1, 3, 5, 10, None]:
    mine = build(Xtr, ytr, max_depth=depth if depth else 50)
    acc_mine = np.mean([predict_one(mine, x) == t for x, t in zip(Xte, yte)])
    sk = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(Xtr, ytr)
    print(f"depth={str(depth):>4}  scratch test acc={acc_mine:.3f}  sklearn test acc={sk.score(Xte, yte):.3f}  sklearn train acc={sk.score(Xtr, ytr):.3f}")
```

## [walkthrough] Code walkthrough

- `gini` computes $1 - \sum p_k^2$ from class counts.
- `best_split` tries every feature and every midpoint between sorted unique values, computing the weighted child impurity. This is the O(n²)-per-feature naive version; production code sorts once and sweeps with running counts.
- `build` recurses until `max_depth`, no valid split, or zero gain, storing the majority class at leaves.
- On the worked example the root split is income ($x_1 \le 0.5$) with gain 0.281, matching the hand calculation.
- The moons experiment shows the bias–variance trade-off: train accuracy climbs to 100% with unlimited depth, while test accuracy peaks at a moderate depth and then drops.

## [usecase] Practical AI application

- **Credit and insurance rules** that must be explainable to regulators.
- **Medical triage and clinical decision support** with short, auditable trees.
- **Feature-interaction discovery** during EDA: a shallow tree on a target reveals key thresholds.
- **Surrogate explanations**: fit a small tree to a black-box model's predictions to describe its behaviour.
- **As ensemble components**: random forests (fraud, churn), gradient boosting (ranking, CTR prediction, forecasting, Kaggle tabular competitions).

## [mistakes] Common mistakes

- Growing **unrestricted trees** and trusting their training accuracy.
- Interpreting a single tree's structure as stable truth — refit on a bootstrap sample and it may change completely.
- Relying on **impurity-based feature importance** for high-cardinality features.
- One-hot encoding very high-cardinality categoricals for trees → deep, sparse, weak splits (use target/ordinal encoding inside CV, or native categorical support).
- Expecting **extrapolation** (e.g. forecasting a trend beyond the training range).
- Forgetting class imbalance: use `class_weight` or adjust thresholds.

## [summary] Summary and revision notes

- Trees split greedily on the feature/threshold that maximises impurity decrease.
- Gini $= 1 - \sum p_k^2$; entropy $= -\sum p_k\log_2 p_k$; regression uses variance.
- Leaves predict the majority class / mean.
- Low bias, high variance; control with depth, min-samples, pruning (ccp_alpha).
- No scaling needed; captures interactions; axis-aligned boundaries; no extrapolation.
- Foundation of random forests (variance reduction) and boosting (bias reduction).

## [research] Research-level notes

- **Algorithms:** ID3 (Quinlan, 1986), C4.5 (gain ratio, pruning), CART (Breiman et al., 1984).
- **Optimal trees:** finding the globally optimal tree is NP-hard; mixed-integer and branch-and-bound methods (Bertsimas & Dunn, 2017; GOSDT, Lin et al., 2020) find provably optimal sparse trees for moderate sizes.
- **Oblique trees** split on linear combinations of features; **model trees** fit linear models in leaves (M5).
- **Why trees beat deep learning on tabular data:** Grinsztajn et al. (2022) attribute it to irregular target functions, uninformative features and rotation non-invariance of tabular data.
- **Soft/differentiable trees** (neural decision forests, NODE) enable gradient training.
