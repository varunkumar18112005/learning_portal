---
slug: explainable-ai
summary: Explainable AI (XAI) helps people understand why models make their predictions. Learn the landscape (intrinsically interpretable models versus post-hoc explanations; global versus local; model-specific versus model-agnostic), the main techniques (coefficients and trees, permutation importance, partial dependence and ICE, SHAP, LIME, counterfactuals, saliency and attention for deep models), how to evaluate explanations (faithfulness, stability), pitfalls (correlated features, misleading impurity importances, explanations that are not causal), and how to use explanations for debugging, compliance and user trust. Permutation importance, partial dependence, counterfactual search and a faithfulness test are implemented, including a case where impurity importance is fooled.
difficulty: intermediate
minutes: 45
prerequisites: [random-forest, logistic-regression]
visualizations: [decision-tree]
next: shap
tags: [explainable ai, xai, interpretability, permutation importance, partial dependence, ice, counterfactual explanations, saliency, faithfulness, global vs local explanations, model debugging]
practice:
  - q: "Why can a random forest's built-in (impurity-based) feature importance be misleading?"
    solution: "It is computed on training data and is biased towards high-cardinality or continuous features, which offer many split points: a random ID-like column can get high importance. It also splits credit arbitrarily among correlated features. Permutation importance on a held-out set (the drop in score when a feature is shuffled) measures what the model actually relies on for generalisation, though it too struggles with correlated features. In that case, group correlated features or use conditional methods."
  - q: "What is a counterfactual explanation, and what makes a good one?"
    solution: "The smallest realistic change to an input that would change the model's decision, e.g. 'if your income were $4,000 higher, the loan would be approved'. Good counterfactuals are sparse (few features changed), proximal (small changes), plausible (within the data distribution and respecting constraints), and actionable (they change features a person can change, not age or ethnicity). They must also be valid, actually flipping the prediction."
interview:
  - q: "A bank needs explanations for credit decisions to satisfy regulators and customers. How do you approach it?"
    a: "Start by considering an intrinsically interpretable model (a monotonic GBM with constraints, a scorecard or a GAM such as an EBM) if it performs close to a black box; often the gap is small for tabular credit data. Provide global documentation: features used, monotonic relationships, partial dependence and SHAP summaries, and performance and fairness by segment. For each decision, give local reason codes: the top SHAP contributions mapped to human-readable adverse-action reasons, plus actionable counterfactuals that respect constraints (no immutable or protected attributes). Validate the explanations: stability for similar applicants, faithfulness checks, review by credit experts, and consistency with policy. Log the explanations with model and data versions for audit. Avoid implying causality, and monitor explanation drift over time. Document it all in model cards and model-risk documentation."
quiz:
  - kind: mcq
    prompt: "A local explanation describes:"
    options: ["The whole model's behaviour", "Why the model made one specific prediction", "Training speed", "Dataset size"]
    answer: 1
    explanation: "Global = overall behaviour."
  - kind: mcq
    prompt: "Permutation importance measures:"
    options: ["Number of splits on a feature", "Drop in model performance when a feature's values are shuffled", "Correlation with the target", "Feature variance"]
    answer: 1
    explanation: "Model-agnostic, on held-out data."
  - kind: mcq
    prompt: "Feature importance explanations tell you:"
    options: ["The causal effect of the feature in the real world", "How the model uses the feature, not real-world causation", "Nothing useful", "The data quality"]
    answer: 1
    explanation: "Models learn correlations."
---

## [overview] The XAI landscape

| Axis | Options |
|---|---|
| Interpretable by design vs post-hoc | linear/logistic, small trees, rule lists, GAMs/EBMs, monotonic GBMs **vs** explanations of black boxes |
| Scope | **global** (overall behaviour) vs **local** (one prediction) |
| Dependency | model-specific (tree SHAP, gradients) vs model-agnostic (permutation, LIME, KernelSHAP) |

| Technique | Scope | Answers |
|---|---|---|
| Coefficients / tree structure | global | how inputs map to output (if interpretable) |
| Permutation importance | global | which features the model relies on |
| Partial dependence (PDP) / ICE | global/local | how predictions change as a feature varies |
| **SHAP** | local → global | additive contribution of each feature |
| **LIME** | local | a simple surrogate near one input |
| Counterfactuals | local | what minimal change flips the decision |
| Saliency / Integrated Gradients / Grad-CAM | local (deep nets) | which pixels/tokens mattered |
| Concept-based (TCAV), mechanistic interpretability | global | which concepts/circuits the network uses |

## [why] Why this matters for AI engineers

- **Debugging**: explanations expose leakage, spurious correlations (hospital tags in X-rays) and bugs.
- **Regulation**: credit, insurance, hiring and the EU AI Act require explanations and documentation.
- **Trust & adoption**: users and domain experts accept models they can question.

## [intuition] The intuition

An explanation is like asking an expert "why?". A good answer points to the evidence that actually drove the decision (faithful), stays similar for similar cases (stable), and is short enough to understand. A bad answer sounds plausible but isn't what really happened — which is worse than no answer.

## [technical] How it works

- **Permutation importance**: $I_j = \text{score}(X) - \mathbb{E}[\text{score}(X_{\pi(j)})]$ on validation data.
- **PDP**: $\hat f_j(x_j) = \frac{1}{n}\sum_i f(x_j, x_{i,-j})$; ICE plots individual curves (reveal heterogeneity hidden by averages). With correlated features, use ALE plots.
- **Counterfactual search**: minimise distance(x, x′) subject to f(x′) = desired, plausibility and actionability constraints.
- **Evaluating explanations**: deletion/insertion tests (remove top features → prediction should change most), sanity checks (explanations should change when model weights are randomised), stability under small input noise.

```pysnippet
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
r = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=0, scoring="roc_auc")
PartialDependenceDisplay.from_estimator(model, X_val, ["income", "debt_ratio"], kind="both")   # PDP + ICE
# interpretable by design: interpret.glassbox.ExplainableBoostingClassifier ; HistGradientBoosting(monotonic_cst=[1, -1, 0])
```

## [simple] A simple program to start with

Show how much each fact added to the decision.

```python
weights = {"income": 2, "debt": -3, "age": 0.1}
person = {"income": 5, "debt": 2, "age": 30}

score = 0
for name in weights:
    part = weights[name] * person[name]
    score = score + part
    print(name, "adds", part)

print("Score:", score)
```

```output
income adds 10
debt adds -6
age adds 3.0
Score: 7.0
```

**What it does:** Now we can explain the decision: a good income helped the most, and the debt made it worse. People have a right to a clear reason.

## [example] Worked example: reading a linear explanation

Logistic model: log-odds = −1 + 0.8·(income in $10k) − 2.0·debt_ratio. Applicant: income $50k, debt ratio 0.6 → −1 + 4.0 − 1.2 = 1.8 → p = 0.86. Contributions relative to a baseline applicant (income $40k, ratio 0.4): income +0.8, debt −0.4 → net +0.4 log-odds.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
n = 3000
income = rng.normal(60, 15, n)
debt = rng.uniform(0, 1, n)
age = rng.integers(21, 70, n).astype(float)
customer_id = rng.permutation(n).astype(float)                                   # meaningless, high-cardinality
logit = 0.08 * (income - 60) - 4 * (debt - 0.5) + 0.01 * (age - 45)
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
X = np.c_[income, debt, age, customer_id]
names = ["income", "debt_ratio", "age", "customer_id"]
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.3, random_state=0)
model = RandomForestClassifier(n_estimators=100, min_samples_leaf=3, random_state=0).fit(Xtr, ytr)
print(f"validation AUC {roc_auc_score(yva, model.predict_proba(Xva)[:, 1]):.3f}")

# 1) Impurity importance vs permutation importance (held-out)
def permutation_importance(model, X, y, repeats=5):
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        out.append((np.mean(drops), np.std(drops)))
    return out
perm = permutation_importance(model, Xva, yva)
print(f"\n{'feature':12s} {'impurity imp.':>13s} {'permutation imp. (AUC drop)':>28s}")
for nm, imp, (m, s) in zip(names, model.feature_importances_, perm):
    print(f"{nm:12s} {imp:13.3f} {m:20.3f} ± {s:.3f}")
print("-> impurity importance credits the meaningless customer_id; permutation importance correctly gives it ~0")

# 2) Partial dependence + ICE for debt_ratio
grid = np.linspace(0.05, 0.95, 7)
sample = Xva[:200]
rows = np.repeat(sample, len(grid), axis=0)
rows[:, 1] = np.tile(grid, len(sample))         # every row at every grid value
ice = model.predict_proba(rows)[:, 1].reshape(len(sample), len(grid))
print("\nPDP debt_ratio:", " ".join(f"{g:.2f}->{p:.2f}" for g, p in zip(grid, ice.mean(0))))
print(f"ICE spread at debt 0.5: individual predictions range {ice[:, 3].min():.2f}-{ice[:, 3].max():.2f} (the average hides this)")

# 3) Counterfactual: smallest change to actionable features (income up, debt down) that flips a rejection
def counterfactual(x, model, steps=40):
    di, dd = np.meshgrid(np.linspace(0, 40, steps), np.linspace(0, 0.8, steps))
    di, dd = di.ravel(), dd.ravel()
    cand = np.repeat(x[None], len(di), axis=0)
    cand[:, 0] += di
    cand[:, 1] = np.maximum(0, cand[:, 1] - dd)   # only actionable features
    ok = model.predict_proba(cand)[:, 1] >= 0.5
    cost = np.where(ok, di / 15 + dd / 0.29, np.inf)        # distance in units of each feature's std
    k = int(np.argmin(cost))
    return cost[k], di[k], x[1] - cand[k, 1]
rejected = Xva[model.predict_proba(Xva)[:, 1] < 0.3][0]
cf = counterfactual(rejected, model)
print(f"\napplicant income {rejected[0]:.0f}k, debt ratio {rejected[1]:.2f}, p(approve) {model.predict_proba(rejected[None])[0, 1]:.2f}")
print(f"counterfactual: raise income by {cf[1]:.1f}k and lower debt ratio by {cf[2]:.2f} -> approved (age and ID left unchanged)")

# 4) Faithfulness (deletion test): replacing the top-ranked feature with its mean should move the prediction most
x = Xva[:300]
base_p = model.predict_proba(x)[:, 1]
for j, nm in enumerate(names):
    xm = x.copy()
    xm[:, j] = Xtr[:, j].mean()
    print(f"  replace {nm:11s} with its mean -> mean |change in p| {np.abs(model.predict_proba(xm)[:, 1] - base_p).mean():.3f}")
print("the forest's predictions also move when customer_id changes: it memorised noise (overfitting) without it helping AUC")
```

## [mistakes] Common mistakes

- **Trusting impurity importances** or explanations computed on training data.
- **Reading importance as causation** ("raising X will raise Y").
- **Ignoring correlated features** (credit split arbitrarily; PDPs extrapolate into impossible regions).
- **Explanations that aren't faithful** to the model (attention ≠ explanation by default).
- **Non-actionable counterfactuals** (change your age) or ones that suggest protected attributes.
- **One explanation method treated as ground truth** — triangulate.

## [summary] Key takeaways

- Prefer interpretable models when they perform comparably; otherwise use post-hoc methods carefully.
- Global tools (permutation importance, PDP/ICE/ALE) explain overall behaviour; local tools (SHAP, LIME, counterfactuals) explain single predictions.
- Validate explanations for faithfulness and stability; avoid causal over-interpretation.
- Use XAI for debugging, compliance and trust — documented with versions.
