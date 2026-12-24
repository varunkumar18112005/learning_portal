---
slug: lime
summary: LIME (Local Interpretable Model-agnostic Explanations) explains one prediction by fitting a simple, interpretable surrogate model (usually a sparse weighted linear model) to the black-box model's behaviour on perturbed samples near the input. Learn the algorithm (perturbation, proximity kernel, weighted fitting, feature selection), its tabular, text and image variants (interpretable representations such as word presence and superpixels), how to read local fidelity, and its weaknesses (kernel-width sensitivity, instability between runs, unrealistic perturbations, adversarial manipulation). The lesson also compares it with SHAP. LIME is implemented from scratch for tabular and text models, with fidelity measured and instability shown.
difficulty: advanced
minutes: 40
prerequisites: [explainable-ai]
visualizations: []
next: responsible-ai
tags: [lime, local explanations, surrogate model, perturbation, kernel width, text explanations, superpixels, fidelity, explanation stability, model agnostic]
practice:
  - q: "What are the steps of LIME for a tabular prediction?"
    solution: "(1) Generate many perturbed samples around the instance (sampling features from the training distribution, or adding noise and discretising into bins). (2) Get the black-box predictions for them. (3) Weight each sample by its proximity to the original input with an exponential kernel of width σ. (4) Fit an interpretable model (a weighted ridge regression on interpretable features), often limited to K features via selection. (5) Report the surrogate's coefficients as the explanation, together with its local fidelity (weighted R²)."
  - q: "Why might two LIME runs on the same input give different explanations, and what can you do?"
    solution: "Perturbations are random, so different samples lead to different fitted surrogates, especially with few samples, correlated features or a highly nonlinear model near the input. Kernel width also changes which neighbourhood counts as 'local'. Mitigate this by using more samples, fixing seeds for reproducibility, checking stability across runs (e.g. top-K overlap), tuning and reporting the kernel width, reporting fidelity, and preferring methods with stronger guarantees (TreeSHAP) where available."
interview:
  - q: "When would you choose LIME over SHAP, and how would you validate either?"
    a: "LIME is simple, fast to implement, and naturally handles non-tabular interpretable representations (word presence for text, superpixels for images), giving intuitive local explanations for any black box, including API-only models. SHAP has stronger theoretical properties (efficiency, consistency), exact fast algorithms for trees, and coherent global aggregation, so it is preferable for tabular models, especially in regulated contexts. Validate either way: check local fidelity (does the surrogate or attribution reproduce model changes?), stability across seeds and similar inputs, deletion or insertion tests (removing the top-attributed features should change the prediction most), sanity checks (explanations should change for a randomised model), and domain-expert review. Report the method settings (kernel width, sample count, background data)."
quiz:
  - kind: mcq
    prompt: "LIME explains a prediction by:"
    options: ["Computing exact Shapley values", "Fitting a weighted simple model on perturbed samples near the input", "Reading attention weights", "Retraining the black box"]
    answer: 1
    explanation: "Local surrogate."
  - kind: mcq
    prompt: "For text, LIME's interpretable features are typically:"
    options: ["Embedding dimensions", "Presence/absence of words", "Characters' ASCII codes", "Attention heads"]
    answer: 1
    explanation: "Remove words and observe changes."
  - kind: mcq
    prompt: "A key LIME hyperparameter controlling what 'local' means is:"
    options: ["Learning rate", "Kernel width", "Number of trees", "Batch size"]
    answer: 1
    explanation: "Explanations can change with it."
---

## [overview] What is LIME?

$$\xi(x) = \arg\min_{g \in G} \; \mathcal{L}(f, g, \pi_x) + \Omega(g)$$

Find a simple model g (e.g. sparse linear) that matches black box f in the neighbourhood π_x of x, with complexity penalty Ω.

| Data | Interpretable representation | Perturbation |
|---|---|---|
| Tabular | (discretised) feature values | sample from training stats / noise |
| Text | word present/absent | delete random words |
| Images | superpixel on/off | grey out superpixels |

## [why] Why this matters for AI engineers

- Works with any model, including black-box APIs — you only need predictions.
- Text and image explanations are intuitive to stakeholders ("these words drove the 'complaint' label").
- Understanding its instability prevents over-trusting a single pretty chart.

## [intuition] The intuition

A complex model is a curvy landscape. Zoom far enough into one spot and it looks almost flat — a straight line describes it well. LIME pokes the model around your input, watches how predictions change, and draws the best straight line through that neighbourhood. The line's slopes are the explanation.

## [technical] How it works

1. Sample z₁…z_N around x (in interpretable space), map back to the original space.
2. Query f(z_i).
3. Weights π(z_i) = exp(−d(x, z_i)² / σ²).
4. Fit weighted ridge/Lasso on top-K features; report coefficients and weighted R² (local fidelity).

Weaknesses: σ sensitivity, sampling noise, unrealistic perturbations (independent feature sampling), and models that detect perturbed inputs can hide biases (adversarial "scaffolding" attacks).

```pysnippet
from lime.lime_tabular import LimeTabularExplainer
explainer = LimeTabularExplainer(X_train, feature_names=names, class_names=["deny", "approve"], discretize_continuous=True)
exp = explainer.explain_instance(x, model.predict_proba, num_features=5, num_samples=5000)
exp.as_list()
exp.score     # (feature condition, weight) pairs; local R^2
from lime.lime_text import LimeTextExplainer
LimeTextExplainer(class_names=["ok", "complaint"]).explain_instance(text, pipeline.predict_proba, num_features=6)
```

## [example] Worked example: reading a text explanation

Prediction "complaint" p = 0.91. LIME weights: "refund" +0.32, "broken" +0.25, "thanks" −0.08. Removing "refund" and "broken" should drop p substantially — test it to confirm fidelity.

## [python] In code

### Use the lime library

Install it first with `pip install lime scikit-learn`.

```python
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

flowers = load_iris()
model = RandomForestClassifier(random_state=0).fit(flowers.data, flowers.target)

explainer = LimeTabularExplainer(flowers.data, feature_names=flowers.feature_names,
                                 class_names=flowers.target_names, random_state=0)
flower = flowers.data[60]
best_class = int(model.predict([flower])[0])

explanation = explainer.explain_instance(flower, model.predict_proba, labels=[best_class])
print("predicted:", flowers.target_names[best_class])
for reason, weight in explanation.as_list(label=best_class):
    print(f"{weight:+.3f}  {reason}")
```

A positive weight supports the predicted flower. A negative weight speaks against it.

### How it works inside

Below is LIME written step by step, which you can run in the browser.
