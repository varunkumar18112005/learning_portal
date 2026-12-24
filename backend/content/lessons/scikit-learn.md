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

## [simple] A simple program to start with

Scikit-learn always works in the same way: make a model, `fit` it, then `predict`.

```python
from sklearn.tree import DecisionTreeClassifier

weights = [[120], [150], [900], [1000]]             # grams
fruits = ["apple", "apple", "melon", "melon"]

model = DecisionTreeClassifier()          # 1. make a model
model.fit(weights, fruits)                # 2. learn from the examples
print(model.predict([[130], [950]]))      # 3. ask about new ones
```

```output
['apple' 'melon']
```

**What it does:** The double brackets are needed because each fruit is a row, and a row can have several columns. You can change to another model, and steps 2 and 3 stay the same.

## [example] Worked example: churn model in five steps

1. Split: `train_test_split(df, y, stratify=y, test_size=0.2, random_state=42)`.
2. Preprocess with a `ColumnTransformer` (impute + scale numerics, impute + one-hot categoricals).
3. Baseline: `Pipeline([("pre", pre), ("clf", LogisticRegression(class_weight="balanced"))])`, 5-fold CV ROC-AUC = 0.81 ± 0.01.
4. Try `HistGradientBoostingClassifier` in the same pipeline: 0.86 ± 0.01. Tune `learning_rate` and `max_depth` with `RandomizedSearchCV`.
5. Fit on the full training set, evaluate once on the test set, check the classification report and confusion matrix, choose a threshold for the business's precision/recall needs, and `joblib.dump` the whole pipeline.

## [python] Programs for scikit-learn

### Your first model: fit, predict, score

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

flowers = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    flowers.data, flowers.target, test_size=0.2, stratify=flowers.target, random_state=0)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)                 # learn from the training flowers

predicted = model.predict(X_test[:3])
print("predicted:", [str(flowers.target_names[i]) for i in predicted])
print("actual:   ", [str(flowers.target_names[i]) for i in y_test[:3]])
print("accuracy: ", round(model.score(X_test, y_test), 3))
```

```output
predicted: ['setosa', 'versicolor', 'setosa']
actual:    ['setosa', 'versicolor', 'setosa']
accuracy:  1.0
```

Every scikit-learn model works this way: `fit` learns, `predict` answers and `score` checks.

### Swap in a different model

```python
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

X, y = load_iris(return_X_y=True)

models = {
    "logistic regression": LogisticRegression(max_iter=1000),
    "nearest neighbours": KNeighborsClassifier(),
    "decision tree": DecisionTreeClassifier(random_state=0),
}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=5)     # five different splits
    print(f"{name}: {scores.mean():.3f}")
```

```output
logistic regression: 0.973
nearest neighbours: 0.973
decision tree: 0.960
```

The loop tests three models in the same way. `cv=5` means 5 tests on different parts of the data.

### Put preparation and model in one pipeline

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = load_wine(return_X_y=True)

plain = KNeighborsClassifier()
scaled = make_pipeline(StandardScaler(), KNeighborsClassifier())

print("without scaling:", round(cross_val_score(plain, X, y, cv=5).mean(), 3))
print("with scaling:   ", round(cross_val_score(scaled, X, y, cv=5).mean(), 3))
```

```output
without scaling: 0.691
with scaling:    0.949
```

The pipeline learns the scaling from the training part only, so nothing leaks from the test part.

### Text columns, number columns and missing values

```python
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

customers = pd.DataFrame({
    "plan": ["basic", "premium", "basic", "basic", "premium", "basic"],
    "months": [2, 30, 5, None, 24, 3],
    "left": [1, 0, 1, 0, 0, 1],
})

prepare = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), ["plan"]),
    (SimpleImputer(strategy="median"), ["months"]),
)
model = make_pipeline(prepare, RandomForestClassifier(random_state=0))
model.fit(customers[["plan", "months"]], customers["left"])

new = pd.DataFrame({"plan": ["premium", "basic"], "months": [28, 2]})
print("will leave?", model.predict(new).tolist())
```

```output
will leave? [0, 1]
```

The plan is text, so it becomes 0/1 columns. The missing month is filled with the middle value. Then the model learns from the prepared table.

### Find the best setting

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=0)

search = GridSearchCV(DecisionTreeClassifier(random_state=0),
                      {"max_depth": [1, 2, 3, 4, 5]}, cv=5)
search.fit(X_train, y_train)

print("best setting:", search.best_params_)
print("test accuracy:", round(search.score(X_test, y_test), 3))
```

```output
best setting: {'max_depth': 4}
test accuracy: 0.889
```

Choose the setting on the training data, and use the test data once at the end.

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
