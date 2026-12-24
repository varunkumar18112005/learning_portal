---
slug: information-gain
summary: Information gain is the drop in entropy you get by splitting data on a feature. It is how decision trees, random forests and gradient-boosted trees choose their questions — and the same idea as Gini impurity reduction.
difficulty: intermediate
minutes: 30
prerequisites: [entropy, mutual-information]
visualizations: [decision-tree, entropy]
next: decision-trees
tags: [information theory, information gain, decision trees, gini, impurity, splits]
practice:
  - q: "A node has 10 examples: 5 positive, 5 negative. Split A gives children (4+, 1−) and (1+, 4−). Split B gives (5+, 3−) and (0+, 2−). Which split has higher information gain?"
    solution: "Parent entropy = 1 bit. A: each child has H(0.8) = 0.722, weighted average 0.722 → IG = 0.278. B: child 1 has H(5/8) = 0.954 (weight 0.8), child 2 has 0 (weight 0.2) → 0.763 → IG = 0.237. Split A is better."
  - q: "Compute the Gini impurity of a node with class proportions (0.5, 0.3, 0.2)."
    solution: "Gini = 1 − (0.25 + 0.09 + 0.04) = 0.62."
  - q: "Why does information gain favour features with many distinct values (like a user ID), and what's the fix?"
    solution: "Splitting on a unique ID makes every child pure, giving maximal gain while learning nothing generalisable. Fixes: gain ratio (divide by the split's own entropy, as in C4.5), using binary splits only (CART), and dropping ID-like features."
interview:
  - q: "How does a decision tree choose where to split?"
    a: "For each candidate feature and threshold, it computes the impurity of the resulting child nodes (entropy or Gini for classification, variance/MSE for regression), weights them by the fraction of samples, and picks the split with the largest reduction from the parent impurity (information gain). It repeats greedily on each child until a stopping rule (max depth, min samples per leaf, no gain) is met."
  - q: "Entropy or Gini — does it matter?"
    a: "Rarely. Both are zero for pure nodes and maximal for evenly mixed nodes, and they choose the same split in the vast majority of cases. Gini is slightly cheaper (no logarithm) and is scikit-learn's default; entropy is a bit more sensitive to changes in small class probabilities. Tuning depth and leaf size matters much more."
quiz:
  - kind: mcq
    prompt: "Information gain of a split equals:"
    options: ["Child entropy − parent entropy", "Parent entropy − weighted average child entropy", "The number of children", "The Gini impurity of the parent"]
    answer: 1
    explanation: "How much uncertainty the split removes."
  - kind: numeric
    prompt: "Gini impurity of a pure node?"
    answer: 0
    tolerance: 0
    explanation: "1 − 1² = 0."
  - kind: numeric
    prompt: "Gini impurity of a 50/50 binary node?"
    answer: 0.5
    tolerance: 0
    explanation: "1 − (0.25 + 0.25)."
  - kind: mcq
    prompt: "Gain ratio was introduced to correct information gain's bias toward:"
    options: ["Binary features", "Features with many distinct values", "Continuous features", "Balanced classes"]
    answer: 1
    explanation: "It divides by the split information."
---

## [overview] What is information gain?

**Information gain** (IG) measures how much a split reduces uncertainty about the label:

$$\text{IG}(S, A) = H(S) - \sum_{v}\frac{|S_v|}{|S|}\,H(S_v)$$

- $H(S)$: entropy of the labels in the parent node.
- $S_v$: the subset of examples going to child $v$ after splitting on feature $A$.
- The sum is the **weighted average entropy** of the children.

It's exactly the mutual information between the split outcome and the label, estimated on the node's data.

A closely related criterion is **Gini impurity**:

$$G(S) = 1 - \sum_k p_k^2$$

the probability that two randomly drawn examples from the node have different labels.

## [why] Why this matters for AI engineers

- **Decision trees, random forests, XGBoost, LightGBM and CatBoost** grow by repeatedly choosing the split with the best impurity reduction (or, for boosting, the best gain in the loss).
- **Feature importance** in tree models ("gain" or "mean decrease in impurity") is the total information gain attributed to each feature.
- Understanding the criterion explains tree biases: toward high-cardinality features, toward features that separate the majority class, and the need for leaf-size limits.

## [intuition] The intuition

A game of **20 questions**. A good question splits the remaining possibilities so you learn as much as possible: "Is it an animal?" beats "Is it a left-handed violinist?" Information gain scores each candidate question by how much it shrinks your uncertainty.

A split is great when each child node is **pure** (all one class): you'd be certain about the label there. It's useless when each child has the same class mix as the parent.

::viz[decision-tree]

Watch the tree in the simulation pick split after split: each one is the threshold with the largest impurity drop.

## [technical] How it works

### The greedy split search

For each node:
1. For every feature, for every candidate threshold (midpoints between sorted unique values; histogram bins in LightGBM/XGBoost):
   - Split the examples, compute child impurities.
   - Compute gain = parent impurity − weighted child impurity.
2. Choose the best feature/threshold; recurse on each child.
3. Stop at max depth, min samples per leaf/split, min impurity decrease, or when the node is pure.

### Impurity measures

| Task | Criterion | Formula |
|---|---|---|
| classification | entropy | $-\sum p_k\log_2p_k$ |
| classification | Gini | $1 - \sum p_k^2$ |
| regression | variance (MSE) | $\frac1n\sum(y_i - \bar y)^2$ |
| regression | MAE | $\frac1n\sum\lvert y_i - \text{median}\rvert$ |

Variance reduction for regression is the same idea: choose the split that makes the children's targets most homogeneous.

### Gain ratio

ID3 used plain information gain, which loves many-valued features. C4.5 uses

$$\text{GainRatio} = \frac{\text{IG}}{\text{SplitInfo}}, \quad \text{SplitInfo} = -\sum_v\frac{|S_v|}{|S|}\log_2\frac{|S_v|}{|S|}$$

CART (scikit-learn) avoids the issue by only making binary splits.

### Boosted trees

Gradient boosting replaces impurity with the reduction in the loss, computed from gradients $g_i$ and Hessians $h_i$: XGBoost's gain is $\frac12\left[\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right] - \gamma$.

## [simple] A simple program to start with

Information gain tells you which question is the best one to ask.

```python
import math

def entropy(yes, no):
    total = yes + no
    result = 0
    for count in (yes, no):
        if count > 0:
            result = result - count / total * math.log2(count / total)
    return result

before = entropy(5, 5)                       # 5 bought, 5 did not
good_question = (entropy(5, 0) + entropy(0, 5)) / 2
bad_question = (entropy(3, 2) + entropy(2, 3)) / 2

print("Gain of the good question:", round(before - good_question, 2))
print("Gain of the bad question:", round(before - bad_question, 2))
```

```output
Gain of the good question: 1.0
Gain of the bad question: 0.03
```

**What it does:** The good question separates buyers from non-buyers perfectly, so it removes all the uncertainty. The bad question leaves both groups mixed. Decision trees pick the question with the largest gain.

## [example] Worked example

14 days of "play tennis?" data: 9 yes, 5 no. $H = H(9/14)\approx0.940$ bits.

Split on **Outlook**:

| Outlook | yes | no | entropy |
|---|---|---|---|
| sunny (5) | 2 | 3 | 0.971 |
| overcast (4) | 4 | 0 | 0 |
| rain (5) | 3 | 2 | 0.971 |

Weighted child entropy $= \frac5{14}(0.971) + \frac4{14}(0) + \frac5{14}(0.971) = 0.694$.

$\text{IG} = 0.940 - 0.694 = 0.246$ bits. Splitting on Wind (weak 6 yes/2 no, strong 3 yes/3 no) gives only about 0.048, so Outlook is chosen as the root.

## [python_full] Full program (longer)

```python
import numpy as np

def entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())

def gini(labels):
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(1 - (p**2).sum())

def gain(labels, groups, impurity=entropy):
    parent = impurity(labels)
    children = sum(len(g) / len(labels) * impurity(g) for g in groups)
    return parent - children

# Play-tennis example
outlook = np.array(["sunny"] * 5 + ["overcast"] * 4 + ["rain"] * 5)
play = np.array(["no", "no", "no", "yes", "yes"] + ["yes"] * 4 + ["yes", "yes", "yes", "no", "no"])
groups = [play[outlook == v] for v in np.unique(outlook)]
print("parent entropy:", round(entropy(play), 3), " IG(outlook):", round(gain(play, groups), 3))

# Best threshold search on a numeric feature
rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 300)
y = (x + rng.normal(0, 1.5, 300) > 6).astype(int)
xs = np.sort(np.unique(x))
thresholds = (xs[:-1] + xs[1:]) / 2
scores = [gain(y, [y[x <= t], y[x > t]]) for t in thresholds]
best = thresholds[int(np.argmax(scores))]
print(f"best threshold {best:.2f}, information gain {max(scores):.3f} bits")
print("Gini gain at that threshold:", round(gain(y, [y[x <= best], y[x > best]], gini), 3))

# High-cardinality trap: a unique ID gives perfect (useless) gain
ids = np.arange(len(y))
print("IG of a unique ID feature:", round(gain(y, [y[ids == i] for i in ids]), 3), "(= parent entropy, but it can't generalise)")
```

## [mistakes] Common mistakes

- **Letting ID-like or high-cardinality features into a tree**: huge apparent gain, zero generalisation.
- **Growing trees without depth or leaf-size limits**, so they keep finding gain in noise.
- **Reading impurity-based feature importance as ground truth.** It's biased toward high-cardinality and continuous features; use permutation importance or SHAP to confirm.
- **Expecting entropy vs Gini to change results much.** It rarely does.

## [summary] Key takeaways

- Information gain = parent entropy − weighted child entropy = MI between split and label.
- Gini impurity is a cheaper, nearly equivalent criterion; regression trees use variance reduction.
- Trees pick splits greedily by maximum gain; boosted trees use a gradient-based gain.
- Beware high-cardinality features; use gain ratio, binary splits and regularisation limits.
