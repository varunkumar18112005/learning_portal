---
slug: data-types
summary: Whether a column is nominal, ordinal, interval, ratio, a timestamp, text or an identifier decides which statistics, encodings and models make sense. Learn the statistical data types, how they map to storage dtypes, and how to detect and fix mistyped columns.
difficulty: beginner
minutes: 30
prerequisites: [pandas]
visualizations: []
next: structured-unstructured
tags: [data types, categorical, ordinal, numerical, continuous, discrete, dtypes, measurement scales]
practice:
  - q: "Classify each column: zip_code, customer_satisfaction (1–5 stars), temperature_celsius, annual_income, product_category, signup_timestamp."
    solution: "zip_code: nominal categorical (a code, not a number — never average it); satisfaction: ordinal; temperature_celsius: interval (0 °C isn't 'no temperature', ratios meaningless); annual_income: ratio (true zero, continuous); product_category: nominal; signup_timestamp: datetime — derive features like age, weekday, month."
  - q: "A pandas column 'price' has dtype object. What probably happened and how do you fix it?"
    solution: "Some values aren't parseable as numbers — currency symbols, thousands separators, 'N/A' strings or blanks. Inspect with df.price[pd.to_numeric(df.price, errors='coerce').isna()].unique(), clean (strip '$' and ','), then pd.to_numeric(..., errors='coerce') and handle the resulting NaNs deliberately."
  - q: "Why is it wrong to feed product IDs (integers 1–50,000) directly into a linear model as a numeric feature?"
    solution: "IDs are nominal: their numeric order and distance mean nothing, but a linear model would treat product 40,000 as '40,000 times' product 1. Use them as categories (one-hot for few values, target/frequency encoding, hashing or learned embeddings for many), or drop them if they only identify rows."
interview:
  - q: "What are the four levels of measurement?"
    a: "Nominal (categories with no order: colour, country), ordinal (ordered categories with unknown spacing: education level, star ratings), interval (numeric with meaningful differences but no true zero: Celsius temperature, calendar years), and ratio (numeric with a true zero so ratios make sense: income, weight, counts, Kelvin). They determine valid operations: mode for nominal, median/percentiles for ordinal, mean/differences for interval, and ratios/geometric means for ratio."
  - q: "How do data types affect model choice and preprocessing?"
    a: "Numeric features may need scaling and transformation (log for skewed ratios); categorical features need encoding (one-hot, target, embeddings) unless the model handles them natively (CatBoost, LightGBM, HistGradientBoosting); ordinal features can be integer-encoded preserving order; datetimes are decomposed into cyclical and elapsed-time features; text and images need tokenisation/embeddings; identifiers are usually dropped or used for grouping splits. Choosing wrongly leads to meaningless distances, leakage or poor performance."
quiz:
  - kind: mcq
    prompt: "T-shirt size (S, M, L, XL) is:"
    options: ["Nominal", "Ordinal", "Interval", "Ratio"]
    answer: 1
    explanation: "Ordered categories with unequal or unknown spacing."
  - kind: mcq
    prompt: "Number of purchases per customer is:"
    options: ["Continuous ratio", "Discrete ratio (counts)", "Nominal", "Ordinal"]
    answer: 1
    explanation: "Counts have a true zero and integer values."
  - kind: mcq
    prompt: "Which summary is appropriate for a nominal variable?"
    options: ["Mean", "Standard deviation", "Mode / frequency counts", "Geometric mean"]
    answer: 2
    explanation: "Only equality comparisons are meaningful."
  - kind: mcq
    prompt: "Converting a low-cardinality string column to pandas 'category' dtype mainly:"
    options: ["Changes the values", "Saves memory and speeds up grouping", "Sorts the data", "Encodes it for neural networks automatically"]
    answer: 1
    explanation: "Values are stored once; rows store small integer codes."
---

## [overview] What are data types?

"Data type" means two related things:

1. **Statistical type** — what the values *mean* and which operations make sense.
2. **Storage type (dtype)** — how they're stored in memory (`int64`, `float32`, `object`, `category`, `datetime64`, `bool`).

Statistical types:

| Type | Subtype | Examples | Valid operations |
|---|---|---|---|
| Categorical | **nominal** | country, colour, product ID | =, ≠, counts, mode |
| Categorical | **ordinal** | rating 1–5, education level, size S/M/L | + order: <, >, median, percentiles |
| Numerical | **interval** | °C temperature, calendar year | + differences, mean |
| Numerical | **ratio** | income, age, counts, durations | + ratios ("twice as much") |
| Numerical | discrete vs continuous | counts vs measurements | |
| Other | datetime, text, image, audio, geospatial, identifiers | | special handling |

## [why] Why this matters for AI engineers

- **Wrong types produce silent nonsense**: averaging zip codes, scaling IDs, one-hot encoding a continuous feature.
- **Encodings depend on type**: one-hot for nominal, ordered integers for ordinal, scaling for numeric, embeddings for text.
- **Statistics depend on type**: means for ratio data, medians for skewed or ordinal data, mode for categories.
- **Storage dtypes** affect memory (10× savings with `category`, `float32`) and correctness (integers with NaN become floats; strings in numeric columns become `object`).
- **Model choice**: some models natively handle categorical features; neural networks need embeddings.

## [intuition] The intuition

Ask "what does arithmetic on this column mean?" Adding two prices makes sense; adding two zip codes doesn't. "Is 4 stars twice as good as 2 stars?" Not necessarily — so star ratings are ordinal, not ratio. "Is 20 °C twice as hot as 10 °C?" No — Celsius has an arbitrary zero (interval). "Is 20 kg twice 10 kg?" Yes (ratio).

## [technical] How it works

### Detecting types in practice

```pysnippet
df.dtypes                              # storage types
df.nunique()                           # low cardinality → maybe categorical
df.select_dtypes("number").describe()
df.select_dtypes(exclude="number").describe()
```

Heuristics: numeric columns with few unique values may be categorical codes; columns named `*_id`, `*_code`, `zip` are identifiers; `object` columns may hide numbers or dates.

### Fixing storage types

```pysnippet
df["price"] = pd.to_numeric(df["price"].str.replace(r"[$,]", "", regex=True), errors="coerce")
df["signup"] = pd.to_datetime(df["signup"], errors="coerce", utc=True)
df["plan"] = df["plan"].astype("category")
df["size"] = pd.Categorical(df["size"], categories=["S", "M", "L", "XL"], ordered=True)
df["count"] = df["count"].astype("Int64")          # nullable integer (keeps NaN without float)
df = df.astype({"score": "float32"})               # halve memory
```

### Type-specific treatment

| Type | Typical features / encodings |
|---|---|
| Nominal, low cardinality | one-hot |
| Nominal, high cardinality | frequency, target encoding (with CV), hashing, embeddings |
| Ordinal | ordered integer codes; or one-hot if spacing matters |
| Ratio, skewed | log/Box-Cox transform, scaling, binning |
| Interval | scaling; differences |
| Counts | log1p; Poisson-type models for targets |
| Datetime | year, month, weekday, hour, cyclical sin/cos, time since event, holidays |
| Text | cleaning, tokenisation, TF-IDF, embeddings |
| Identifiers | drop as features; use for joins and grouped splits |
| Boolean | 0/1 |

### Targets have types too

- Nominal target → classification; ordinal target → ordinal regression or classification with ordered loss; continuous ratio target → regression (often on log scale); counts → Poisson regression; time-to-event → survival analysis.

## [simple] A simple program to start with

A number that is stored as text does not behave like a number.

```python
import pandas as pd

table = pd.DataFrame({"item": ["pen", "book"], "price": ["10", "50"]})
print("As text:", table["price"].sum())

table["price"] = table["price"].astype(int)
print("As numbers:", table["price"].sum())
```

```output
As text: 1050
As numbers: 60
```

**What it does:** Adding text joins it: `"10"` and `"50"` become `1050`. After changing the type to `int`, the sum is 60.

## [example] Worked example: auditing a customer table

| Column | dtype found | Real type | Fix |
|---|---|---|---|
| customer_id | int64 | identifier | drop from features; use for GroupKFold |
| zip | int64 | nominal (high cardinality) | string; frequency/target encode or map to region |
| age | object | ratio | values like "35 yrs" → extract number, `to_numeric` |
| plan | object | nominal (3 values) | category → one-hot |
| satisfaction | int64 (1–5) | ordinal | keep as ordered integer |
| income | float64 | ratio, right-skewed | log1p |
| signup_date | object | datetime | `to_datetime`, derive tenure, month |
| churned | object ("yes"/"no") | binary target | map to 0/1 |

Fixing types before modelling prevents meaningless features (zip as a number) and broken ones (age as text).

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "customer_id": [101, 102, 103, 104, 105, 106],
    "zip": [10115, 80331, 10115, 20095, 50667, 80331],
    "age": ["35 yrs", "42", "n/a", "29", "51 yrs", "38"],
    "plan": ["basic", "premium", "basic", "standard", "premium", "basic"],
    "size": ["M", "L", "S", "XL", "M", "L"],
    "price": ["$1,200.50", "$899", "N/A", "$75.00", "$2,300", "$15"],
    "signup": ["2023-01-15", "2023-03-02", "2023-03-30", "not available", "2024-02-11", "2024-06-01"],
    "churned": ["yes", "no", "no", "yes", "no", "no"],
})
print(raw.dtypes, "\n")

df = raw.copy()
df["zip"] = df["zip"].astype(str)                                      # nominal code, not a number
df["age"] = pd.to_numeric(df["age"].str.extract(r"(\d+)")[0], errors="coerce")
df["price"] = pd.to_numeric(df["price"].str.replace(r"[$,]", "", regex=True), errors="coerce")
df["signup"] = pd.to_datetime(df["signup"], errors="coerce")
df["plan"] = df["plan"].astype("category")
df["size"] = pd.Categorical(df["size"], categories=["S", "M", "L", "XL"], ordered=True)
df["churned"] = df["churned"].map({"yes": 1, "no": 0}).astype("int8")
print(df.dtypes, "\n")
print(df, "\n")

# Ordinal comparisons work only with ordered categoricals
print("sizes larger than M:", df.loc[df["size"] > "M", "size"].tolist())
print("ordinal codes:", df["size"].cat.codes.tolist())

# Wrong operation on a nominal code vs a meaningful one
print("mean zip (meaningless):", raw["zip"].mean(), "| most common zip:", df["zip"].mode()[0])

# Date features from a datetime column
ref = pd.Timestamp("2024-12-31")
df["tenure_days"] = (ref - df["signup"]).dt.days
df["signup_month_sin"] = np.sin(2 * np.pi * df["signup"].dt.month / 12).round(3)
print(df[["signup", "tenure_days", "signup_month_sin"]])

# Memory savings from category dtype
s = pd.Series(np.random.default_rng(0).choice(["basic", "standard", "premium"], 1_000_000))
print(f"\nobject: {s.memory_usage(deep=True) / 1e6:.1f} MB, category: {s.astype('category').memory_usage(deep=True) / 1e6:.1f} MB")

# Quick type-audit helper
def audit(frame):
    return pd.DataFrame({"dtype": frame.dtypes.astype(str), "n_unique": frame.nunique(),
                         "missing": frame.isna().sum(), "example": frame.iloc[0]})
print(audit(df))
```

## [mistakes] Common mistakes

- **Treating codes (zip, IDs, product codes) as numbers.**
- **Ignoring order** in ordinal variables (one-hot loses it) — or imposing fake equal spacing when it matters.
- **Numbers stored as strings** (`object`) because of symbols, separators or placeholders like "N/A".
- **Dates left as strings**, missing valuable time features.
- **Integer columns with missing values** silently becoming floats.
- **Means of skewed or ordinal data** where medians are appropriate.

## [summary] Key takeaways

- Statistical types: nominal, ordinal, interval, ratio (plus datetime, text, identifiers).
- The type determines valid statistics, encodings and models.
- Audit and fix storage dtypes early: `to_numeric`, `to_datetime`, `category`, nullable integers.
- Identifiers aren't features; dates become engineered features; skewed ratios often need log transforms.
