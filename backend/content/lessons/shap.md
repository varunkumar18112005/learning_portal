---
slug: shap
summary: SHAP (SHapley Additive exPlanations) attributes a prediction to its input features using Shapley values from cooperative game theory, splitting the gap between the prediction and a baseline fairly among features. Learn the Shapley axioms (efficiency, symmetry, dummy, additivity), the value function and baseline choice (interventional versus conditional), the algorithms (exact enumeration, KernelSHAP, TreeSHAP, DeepSHAP and gradient methods), interaction values, and the plots (waterfall, beeswarm, dependence). Also covered are SHAP for text and images, global importance from mean absolute SHAP, and pitfalls with correlated features and causal over-interpretation. Exact Shapley values are computed from scratch, checked against the closed form for linear models, and used to explain a real model.
difficulty: advanced
minutes: 45
prerequisites: [explainable-ai]
visualizations: []
next: lime
tags: [shap, shapley values, treeshap, kernelshap, feature attribution, waterfall plot, beeswarm, interaction values, baseline, game theory, model explanation]
practice:
  - q: "For a linear model f(x) = b + Σ wᵢxᵢ with independent features and an interventional baseline, what is feature i's SHAP value?"
    solution: "φᵢ = wᵢ (xᵢ − E[xᵢ]). Each feature's contribution is its weight times its deviation from the baseline mean. The φ values sum to f(x) − E[f(X)] (the efficiency property)."
  - q: "Three features have SHAP values +0.30, −0.10 and +0.05 for a prediction; the base value (average prediction) is 0.40. What is the model output?"
    solution: "0.40 + 0.30 − 0.10 + 0.05 = 0.65. By efficiency, SHAP values always sum to the prediction minus the base value (in the model's output space, e.g. log-odds or probability, whichever was explained)."
interview:
  - q: "What are SHAP's limitations, and how do you use it responsibly?"
    a: "The value function requires choosing how to 'remove' features. Interventional (marginal) SHAP breaks correlations and evaluates the model on unrealistic inputs; conditional SHAP keeps realism but spreads credit to correlated features the model doesn't use. Results depend on the background dataset, so document and fix it. Explanations are of the model, not the world, and are not causal. Exact computation is exponential, so approximations (KernelSHAP sampling) have variance, while TreeSHAP is exact and fast for trees. Explain in the right output space: log-odds vs probability changes additivity. Use it responsibly: choose a representative background sample, check stability across seeds and backgrounds, group correlated features, combine with domain review and other methods (permutation importance, PDP/ALE), and validate on cases with known ground truth before relying on it for decisions or compliance reports."
quiz:
  - kind: mcq
    prompt: "The SHAP 'efficiency' property guarantees:"
    options: ["Fast computation", "Attributions sum to prediction minus base value", "Features are independent", "Global importance equals local"]
    answer: 1
    explanation: "Local accuracy."
  - kind: mcq
    prompt: "TreeSHAP is:"
    options: ["A sampling approximation for any model", "An exact, polynomial-time algorithm for tree ensembles", "A neural network", "A plotting library"]
    answer: 1
    explanation: "Exploits tree structure."
  - kind: numeric
    prompt: "How many feature subsets (coalitions) exist for 10 features?"
    answer: 1024
    tolerance: 0
    explanation: "2^10 — exact Shapley is exponential."
---

## [overview] What is SHAP?

For prediction f(x), SHAP finds attributions φ₁…φ_M with

$$f(x) = \phi_0 + \sum_{i=1}^{M} \phi_i, \qquad \phi_0 = \mathbb{E}[f(X)]$$

using the **Shapley value**: feature i's average marginal contribution over all orders in which features could be "added":

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(M - |S| - 1)!}{M!}\big[v(S \cup \{i\}) - v(S)\big]$$

where v(S) = expected model output when only features in S are known (others drawn from a background dataset).

| Algorithm | Models | Cost |
|---|---|---|
| Exact enumeration | any | O(2^M) evaluations |
| **KernelSHAP** | any (model-agnostic) | sampling + weighted regression |
| **TreeSHAP** | trees, GBMs, forests | exact, polynomial |
| Linear SHAP | linear models | closed form |
| DeepSHAP / GradientSHAP | neural nets | backprop-based approximations |
| Partition/Permutation explainers | text, images (grouped features) | sampling |

## [why] Why this matters for AI engineers

- SHAP is the de-facto standard for explaining tabular models in industry (credit, insurance, healthcare, churn).
- Additive, consistent attributions turn into reason codes and global importance.
- Misusing it (bad baselines, correlated features) produces confident nonsense.

## [intuition] The intuition

Three friends share a taxi; the fare depends on who rides. Shapley values split the fare fairly by averaging each person's added cost over every possible order of joining. SHAP does the same for features: how much does knowing "income" change the prediction, averaged over all possible sets of other known features?

## [technical] How it works

- **Axioms**: efficiency (sum to f(x) − φ₀), symmetry (equal contributors get equal credit), dummy (unused features get 0), additivity (for ensembles, φ adds up).
- **Baselines**: background sample (e.g. 100–1000 rows, k-means summary); explanations are relative to it.
- **Output space**: explaining log-odds keeps additivity of the model's raw output; probability space is more intuitive but nonlinear.
- **Interaction values**: split φ into main effects and pairwise interactions (TreeSHAP).
- **Plots**: waterfall (one prediction), beeswarm (global distribution), bar (mean |φ|), dependence/scatter (φ vs feature value, coloured by interacting feature).

```pysnippet
import shap
explainer = shap.TreeExplainer(xgb_model, data=X_background, model_output="probability")
sv = explainer(X_val)                      # Explanation object: .values, .base_values, .data
shap.plots.waterfall(sv[0])
shap.plots.beeswarm(sv)
shap.plots.scatter(sv[:, "income"], color=sv)
kernel = shap.KernelExplainer(model.predict_proba, shap.kmeans(X_train, 50))
kernel.shap_values(X_val[:20], nsamples=500)
```

## [simple] A simple program to start with

SHAP shares out a prediction fairly between the facts that led to it.

```python
average_price = 100                   # price of a normal house

effects = {"big garden": 30, "near station": 20, "old roof": -10}

price = average_price
print("Start from the average:", price)
for reason, effect in effects.items():
    price = price + effect
    print(reason, effect, "->", price)
```

```output
Start from the average: 100
big garden 30 -> 130
near station 20 -> 150
old roof -10 -> 140
```

**What it does:** We start at the average and add each reason, until we reach the prediction of 140. Now you can say why the house costs more than normal.

## [example] Worked example: two-feature game

f(∅) = 0.40 (base), f({A}) = 0.60, f({B}) = 0.45, f({A,B}) = 0.70. φ_A = ½[(0.60 − 0.40) + (0.70 − 0.45)] = ½(0.20 + 0.25) = 0.225; φ_B = ½[(0.45 − 0.40) + (0.70 − 0.60)] = 0.075. Check: 0.40 + 0.225 + 0.075 = 0.70 ✔.

## [python] In code

### Use the shap library

Install it first with `pip install shap scikit-learn`.

```python
import shap
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor

data = load_diabetes(as_frame=True)
model = RandomForestRegressor(random_state=0).fit(data.data, data.target)

explainer = shap.TreeExplainer(model)
explanation = explainer(data.data.iloc[:100])

shap.plots.waterfall(explanation[0])        # why did patient 0 get this prediction?
shap.plots.beeswarm(explanation)            # which features matter overall?
```

In the waterfall chart, red bars push the prediction up and blue bars push it down.

## [python_full] How it works inside

Below is exact SHAP values worked out from the definition, which you can run in the browser.

```python
import itertools, math
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor

def exact_shap(f, x, background):
    """Exact interventional Shapley values: v(S) = mean over background of f(x_S, b_notS)."""
    M = len(x)
    phi = np.zeros(M)
    def v(S):
        Z = background.copy()
        idx = list(S)
        if idx:
            Z[:, idx] = x[idx]
        return f(Z).mean()
    cache = {}
    def val(S):
        key = tuple(sorted(S))
        if key not in cache:
            cache[key] = v(key)
        return cache[key]
    for i in range(M):
        others = [j for j in range(M) if j != i]
        for k in range(M):
            for S in itertools.combinations(others, k):
                w = math.factorial(k) * math.factorial(M - k - 1) / math.factorial(M)
                phi[i] += w * (val(S + (i,)) - val(S))
    return val(()), phi

# Worked example as a 2-player game
table = {(): 0.40, (0,): 0.60, (1,): 0.45, (0, 1): 0.70}
phiA = 0.5 * ((table[(0,)] - table[()]) + (table[(0, 1)] - table[(1,)]))
phiB = 0.5 * ((table[(1,)] - table[()]) + (table[(0, 1)] - table[(0,)]))
print(f"worked example: phi_A {phiA:.3f}, phi_B {phiB:.3f}, base + sum = {0.40 + phiA + phiB:.2f}")

X, y = load_diabetes(return_X_y=True)
names = load_diabetes().feature_names
feat = [2, 3, 8, 0, 6]
Xs = X[:, feat]
fnames = [names[i] for i in feat]          # bmi, bp, s5, age, s3
background = Xs[np.random.default_rng(0).choice(len(Xs), 100, replace=False)]

# 1) Linear model: exact SHAP equals w_i (x_i - mean_i)
lin = LinearRegression().fit(Xs, y)
x = Xs[10]
base, phi = exact_shap(lin.predict, x, background)
closed = lin.coef_ * (x - background.mean(0))
print("\nlinear model  exact SHAP :", np.round(phi, 2).tolist())
print("              w*(x - mean):", np.round(closed, 2).tolist(), "-> match:", bool(np.allclose(phi, closed)))

# 2) Gradient boosting model: explain one prediction (waterfall-style) and check efficiency
gbm = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=0).fit(Xs, y)
base, phi = exact_shap(gbm.predict, x, background)
print(f"\nGBM prediction {gbm.predict(x[None])[0]:.1f} = base {base:.1f} + sum(phi) {phi.sum():.1f}")
for i in np.argsort(-np.abs(phi)):
    print(f"  {fnames[i]:4s} = {x[i]:+.3f}  ->  {phi[i]:+6.1f} {'#' * int(abs(phi[i]) / 3)}")

# 3) Global importance = mean |SHAP| over many rows
rows = Xs[:60]
all_phi = np.array([exact_shap(gbm.predict, r, background[:40])[1] for r in rows])
imp = np.abs(all_phi).mean(0)
print("\nglobal mean|SHAP|:", {fnames[i]: round(float(imp[i]), 1) for i in np.argsort(-imp)})

# 4) Dummy property: a feature the model ignores gets exactly 0
f_ignores_age = lambda Z: gbm.predict(np.c_[Z[:, :3], np.zeros(len(Z)), Z[:, 4:]])
print("feature the model never reads (age) gets phi =", round(float(exact_shap(f_ignores_age, x, background)[1][3]), 6))
print(f"exact enumeration used {2 ** len(x)} coalitions per row; with 30 features it would be {2 ** 30:,} -> use TreeSHAP/KernelSHAP")
```

## [mistakes] Common mistakes

- **Unrepresentative or undocumented background data** — attributions change with the baseline.
- **Treating SHAP as causal** ("lowering BMI by X reduces risk by Y").
- **Ignoring correlated features** — interventional SHAP evaluates impossible combinations.
- **Mixing output spaces** (log-odds vs probability) when reporting.
- **Over-trusting KernelSHAP with few samples** — check variance.
- **Explaining the wrong pipeline** (raw features vs transformed one-hot columns) — group them back.

## [summary] Key takeaways

- SHAP values are Shapley values: fair, additive attributions that sum to prediction − base value.
- Exact computation is exponential; TreeSHAP (trees), linear SHAP, and KernelSHAP (sampling) make it practical.
- Use waterfall plots locally, beeswarm/mean|φ| globally, dependence plots for interactions.
- Choose and document baselines, handle correlations, and never read attributions as causal effects.
