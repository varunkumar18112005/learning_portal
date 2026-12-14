---
slug: scikit-learn
summary: scikit-learn is the standard library for classical machine learning in Python. Its consistent fit/predict/transform API, preprocessing tools, Pipelines, cross-validation and hyperparameter search let you build correct, leak-free ML workflows in a few lines.
difficulty: intermediate
minutes: 50
prerequisites: [numpy, pandas]
visualizations: [decision-tree, logistic-regression]
next: sql
tags: [scikit-learn, sklearn, pipeline, estimator, cross-validation, gridsearch, preprocessing, columntransformer]
practice:
  - q: "Build a Pipeline that standardises numeric features and fits a logistic regression, then evaluate it with 5-fold cross-validation."
    solution: "from sklearn.pipeline import make_pipeline\nfrom sklearn.preprocessing import StandardScaler\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.model_selection import cross_val_score\npipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))\nscores = cross_val_score(pipe, X, y, cv=5, scoring='roc_auc')\nprint(scores.mean(), scores.std())"
  - q: "Why is calling scaler.fit_transform(X) on the whole dataset before train_test_split a problem?"
    solution: "The scaler's mean and standard deviation are computed using test rows, so information from the test set leaks into training preprocessing and evaluation becomes optimistic. Fit preprocessing on training data only — a Pipeline inside cross-validation does this automatically for every fold."
  - q: "Your dataset has numeric columns ['age', 'income'] and categorical columns ['country', 'plan'] with some missing values. Write the preprocessing."
    solution: "from sklearn.compose import ColumnTransformer\nfrom sklearn.impute import SimpleImputer\nfrom sklearn.preprocessing import OneHotEncoder, StandardScaler\nnum = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())\ncat = make_pipeline(SimpleImputer(strategy='most_frequent'), OneHotEncoder(handle_unknown='ignore'))\npre = ColumnTransformer([('num', num, ['age', 'income']), ('cat', cat, ['country', 'plan'])])\nmodel = make_pipeline(pre, LogisticRegression(max_iter=1000))"
interview:
  - q: "Explain scikit-learn's estimator API."
    a: "Every estimator is configured via constructor hyperparameters and learns from data with fit(X, y), storing learned state in attributes ending in underscore (coef_, classes_). Predictors add predict (and often predict_proba/decision_function); transformers add transform and fit_transform. get_params/set_params expose hyperparameters, which lets Pipeline, GridSearchCV, cross_val_score and clone work generically with any estimator, including custom ones that follow the conventions."
  - q: "Why use a Pipeline?"
    a: "It chains preprocessing and the model into one estimator, so (1) preprocessing is fitted only on training folds during cross-validation, preventing leakage; (2) hyperparameters of every step can be tuned together (e.g. 'columntransformer__num__simpleimputer__strategy'); (3) the exact same transformations are applied at prediction time; and (4) the whole thing can be serialised and deployed as one object."
quiz:
  - kind: mcq
    prompt: "In scikit-learn, learned attributes like coef_ end with an underscore to indicate:"
    options: ["They are private", "They are set by fit()", "They are deprecated", "They are hyperparameters"]
    answer: 1
    explanation: "Hyperparameters are constructor arguments; learned values get a trailing underscore."
  - kind: mcq
    prompt: "On the test set you should call:"
    options: ["fit_transform", "transform (with a scaler fitted on the training set)", "fit", "partial_fit"]
    answer: 1
    explanation: "Never fit on test data."
  - kind: mcq
    prompt: "GridSearchCV:"
    options: ["Tries every combination of the given hyperparameters with cross-validation", "Randomly samples hyperparameters", "Uses Bayesian optimisation", "Only works with trees"]
    answer: 0
    explanation: "RandomizedSearchCV samples instead."
  - kind: mcq
    prompt: "OneHotEncoder(handle_unknown='ignore') matters because:"
    options: ["It speeds up training", "Categories unseen during training won't crash prediction", "It removes rare categories", "It scales features"]
    answer: 1
    explanation: "Unseen categories become all-zero vectors."
  - kind: mcq
    prompt: "For imbalanced classification, which split helper preserves class proportions?"
    options: ["KFold", "StratifiedKFold", "TimeSeriesSplit", "GroupKFold"]
    answer: 1
    explanation: "Use stratify=y in train_test_split as well."
---

## [overview] What is scikit-learn?

**scikit-learn** (`sklearn`) is Python's standard library for **classical machine learning**: linear models, trees and ensembles, SVMs, nearest neighbours, clustering, dimensionality reduction, plus everything around them — preprocessing, pipelines, model selection and metrics.

Its power comes from one consistent API:

```pysnippet
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=0)  # hyperparameters
model.fit(X_train, y_train)                 # learn
y_pred = model.predict(X_test)              # predict labels
proba = model.predict_proba(X_test)[:, 1]   # predict probabilities
```

Swap `RandomForestClassifier` for `LogisticRegression` or `GradientBoostingClassifier` and nothing else changes.

## [why] Why this matters for AI engineers

- **Tabular problems** (churn, fraud, pricing, risk) are often best solved with classical models — and they're the baselines every deep model must beat.
- **Correct evaluation**: cross-validation, stratified/grouped/time-series splits and metrics are built in.
- **Preprocessing for any model**: scaling, encoding, imputation, text vectorisation (TF-IDF).
- **LLM-era uses**: logistic regression on embeddings is a fast, strong classifier; clustering embeddings, PCA for visualisation, and metrics for evaluating LLM classifiers all use sklearn.

## [intuition] The intuition

scikit-learn is a set of interchangeable machine parts with identical connectors. Every part has the same "fit" input and "predict/transform" output, so you can snap a scaler, an encoder and a model into one assembly line (a Pipeline), test the whole line with cross-validation, and swap any part without rewiring.

## [technical] How it works

### Estimator types

| Type | Methods | Examples |
|---|---|---|
| Transformer | `fit`, `transform`, `fit_transform` | `StandardScaler`, `OneHotEncoder`, `SimpleImputer`, `PCA`, `TfidfVectorizer` |
| Predictor | `fit`, `predict`, `predict_proba`, `score` | `LogisticRegression`, `RandomForestClassifier`, `Ridge` |
| Clusterer | `fit`, `predict` / `labels_` | `KMeans`, `DBSCAN` |

Hyperparameters are constructor arguments; learned parameters end with `_`.

### The golden rule: fit on training data only

```pysnippet
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
```

### Pipelines and ColumnTransformer

```pysnippet
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
model = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])
model.fit(train_df, y_train)              # works directly on a DataFrame
```

### Model selection

- `cross_val_score(model, X, y, cv=5, scoring="roc_auc")`, `cross_validate` (multiple metrics).
- Splitters: `StratifiedKFold`, `GroupKFold` (keep users/patients together), `TimeSeriesSplit`.
- Tuning: `GridSearchCV`, `RandomizedSearchCV`, `HalvingRandomSearchCV`; parameters addressed as `step__param` (e.g. `clf__C`).

### Metrics

`accuracy_score`, `precision_recall_fscore_support`, `classification_report`, `confusion_matrix`, `roc_auc_score`, `average_precision_score`, `log_loss`, `mean_absolute_error`, `r2_score`.

### Saving models

`joblib.dump(model, "model.joblib")` / `joblib.load(...)`. Load only trusted files (it uses pickle) and use the same library versions. Alternatives: `skops` for safer serialisation, ONNX for cross-language serving.

### Custom components

Subclass `BaseEstimator` and `TransformerMixin`, implement `fit` (returning `self`) and `transform`, and your class works inside pipelines and grid search. `FunctionTransformer` wraps a plain function.

## [example] Worked example: churn model in five steps

1. Split: `train_test_split(df, y, stratify=y, test_size=0.2, random_state=42)`.
2. Preprocess with a `ColumnTransformer` (impute + scale numerics, impute + one-hot categoricals).
3. Baseline: `Pipeline([("pre", pre), ("clf", LogisticRegression(class_weight="balanced"))])`, 5-fold CV ROC-AUC = 0.81 ± 0.01.
4. Try `HistGradientBoostingClassifier` in the same pipeline: 0.86 ± 0.01. Tune `learning_rate` and `max_depth` with `RandomizedSearchCV`.
5. Fit on the full training set, evaluate once on the test set, check the classification report and confusion matrix, choose a threshold for the business's precision/recall needs, and `joblib.dump` the whole pipeline.

## [python] In code

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

rng = np.random.default_rng(0)
n = 3000
df = pd.DataFrame({
    "tenure": rng.gamma(2, 12, n), "monthly_spend": rng.normal(40, 15, n).clip(5),
    "tickets": rng.poisson(1.0, n), "plan": rng.choice(["basic", "standard", "premium"], n),
    "country": rng.choice(["DE", "FR", "US", "IN"], n),
})
df.loc[rng.random(n) < 0.05, "monthly_spend"] = np.nan             # missing values
logit = -1 - 0.05 * df.tenure + 0.6 * df.tickets + 0.4 * (df.plan == "basic") + 0.3 * (df.country == "US")
y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

num_cols, cat_cols = ["tenure", "monthly_spend", "tickets"], ["plan", "country"]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

for name, clf in [("logreg", LogisticRegression(max_iter=1000, class_weight="balanced")),
                  ("hist-gbm", HistGradientBoostingClassifier(random_state=0))]:
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"{name:9s} CV ROC-AUC {scores.mean():.3f} ± {scores.std():.3f}")

# Tune the logistic regression's regularisation (parameters addressed as step__param)
search = RandomizedSearchCV(Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
                            {"clf__C": np.logspace(-3, 2, 20)}, n_iter=10, cv=cv, scoring="roc_auc", random_state=0)
search.fit(X_train, y_train)
print("best C:", round(search.best_params_["clf__C"], 4), " CV AUC:", round(search.best_score_, 3))

# Final evaluation once on the held-out test set
best = search.best_estimator_
proba = best.predict_proba(X_test)[:, 1]
print("test ROC-AUC:", round(roc_auc_score(y_test, proba), 3))
print(classification_report(y_test, (proba >= 0.5).astype(int), digits=3))

# Inspect learned coefficients with feature names from the ColumnTransformer
names = best.named_steps["pre"].get_feature_names_out()
coefs = pd.Series(best.named_steps["clf"].coef_[0], index=names).sort_values()
print(coefs.round(2))
```

## [mistakes] Common mistakes

- **Fitting preprocessing on all data** before splitting or cross-validation (leakage).
- **Tuning on the test set**; keep it for one final evaluation.
- **Random splits for grouped or time-ordered data** — use `GroupKFold`/`TimeSeriesSplit`.
- **Accuracy on imbalanced data**; use ROC-AUC, PR-AUC, F1 and per-class metrics.
- **Forgetting `handle_unknown="ignore"`** so new categories crash production.
- **Unscaled features** for distance-based or regularised models.
- **Loading joblib/pickle files from untrusted sources.**

## [summary] Key takeaways

- One API for everything: hyperparameters in the constructor, `fit`, `predict`/`transform`, learned `attr_`.
- Fit preprocessing only on training data — Pipelines + ColumnTransformer make this automatic.
- Use stratified/grouped/time-series cross-validation and search tools for honest model selection.
- Evaluate once on a held-out test set and save the whole pipeline.
