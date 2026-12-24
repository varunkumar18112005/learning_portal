---
slug: feature-engineering
summary: Feature engineering turns raw columns into signals a model can use — ratios, aggregations, date parts, lags, text statistics, interactions and domain knowledge. On tabular problems it is often the biggest lever on performance. Learn the main feature families and how to build them without leakage.
difficulty: intermediate
minutes: 45
prerequisites: [data-preprocessing, pandas]
visualizations: [polynomial-fit]
next: feature-selection
tags: [feature engineering, aggregations, interactions, date features, lag features, target encoding, domain knowledge]
practice:
  - q: "For a churn model with a transactions table (customer_id, timestamp, amount), propose six features computed as of a prediction date."
    solution: "Recency: days since last transaction. Frequency: number of transactions in the last 30/90 days. Monetary: total and average spend in 90 days. Trend: spend last 30 days ÷ spend in the previous 30 days. Regularity: standard deviation of days between transactions. Breadth: number of distinct product categories. All computed only from transactions before the prediction date."
  - q: "Why do 'hour of day' features often get encoded with sine and cosine?"
    solution: "Hour is cyclical: 23:00 and 00:00 are 1 hour apart, but as integers they're 23 apart. Mapping hour h to (sin(2πh/24), cos(2πh/24)) places hours on a circle so neighbouring times are close, which helps linear models, distance-based models and neural networks (trees can cope with raw integers)."
  - q: "A teammate creates the feature 'average purchase amount per customer' using the whole dataset, including the period after each prediction date. What's wrong?"
    solution: "It leaks future information: the feature includes purchases that happen after the moment the prediction would be made, so offline performance is inflated and the model fails in production. Compute aggregates only from data strictly before each example's prediction time (point-in-time joins, expanding/rolling windows shifted by one)."
interview:
  - q: "How do you engineer features for time-series forecasting?"
    a: "Lags of the target (t−1, t−7, t−365), rolling statistics over past windows (mean, std, min, max — shifted so the current value isn't included), expanding means, differences and growth rates, calendar features (day of week, month, holidays, paydays), cyclical encodings, event flags (promotions), and exogenous variables known in advance (weather forecasts, prices). Everything must use only information available at forecast time, and validation must use time-based splits."
  - q: "Is feature engineering still relevant with deep learning and LLMs?"
    a: "For unstructured data (images, text, audio), deep models learn representations, so manual feature engineering matters less — but preprocessing, augmentation and prompt/context engineering take its place. For tabular data, gradient boosting with good features still usually beats deep nets, and domain features (ratios, aggregates, time since events) remain crucial. LLMs also become feature generators: embeddings and LLM-extracted attributes from text are fed into classical models."
quiz:
  - kind: mcq
    prompt: "For a credit model, which engineered feature most directly captures affordability?"
    options: ["Customer ID", "Loan amount ÷ income", "Application timestamp as an integer", "Name length"]
    answer: 1
    explanation: "Ratios often encode domain knowledge better than raw values."
  - kind: mcq
    prompt: "A rolling 7-day mean used as a feature for predicting today's sales must:"
    options: ["Include today's sales", "Use only days before today (shifted window)", "Use future days", "Use the global mean"]
    answer: 1
    explanation: "Otherwise the target leaks into the feature."
  - kind: mcq
    prompt: "Target encoding replaces a category with:"
    options: ["A random number", "The mean target value for that category (computed out-of-fold)", "Its frequency", "Its alphabetical rank"]
    answer: 1
    explanation: "Out-of-fold/smoothed to avoid leakage and overfitting."
  - kind: mcq
    prompt: "Which models benefit most from explicit interaction features (e.g. x1·x2)?"
    options: ["Gradient-boosted trees", "Linear models", "Random forests", "k-NN"]
    answer: 1
    explanation: "Trees learn interactions through successive splits; linear models can't."
---

## [overview] What is feature engineering?

**Feature engineering** creates new input variables from raw data to make patterns easier for a model to learn. It encodes **domain knowledge** and **structure** the raw columns hide.

Main feature families:

| Family | Examples |
|---|---|
| Ratios and differences | debt / income, price − competitor price, BMI |
| Aggregations | per-customer count, sum, mean, max over time windows |
| Recency / frequency / monetary (RFM) | days since last purchase, purchases in 90 days, total spend |
| Date and time | hour, weekday, month, holiday, time since signup, cyclical sin/cos |
| Lags and rolling windows | sales yesterday, 7-day rolling mean, growth rate |
| Interactions and polynomials | x₁·x₂, x², splines |
| Binning | age groups, quantile bins |
| Text features | length, keyword flags, TF-IDF, embeddings, LLM-extracted attributes |
| Geospatial | distance to nearest store, region, clustering of coordinates |
| Encodings of categories | one-hot, frequency, target encoding |
| Graph features | number of connections, shared devices between accounts |

## [why] Why this matters for AI engineers

- On tabular data, **good features usually beat a better algorithm**; winning Kaggle and production solutions are feature-driven.
- **Simple models with good features** are interpretable, fast and robust.
- **Domain knowledge** captured as features generalises better than patterns a model must discover from limited data.
- **Leakage** most often enters through engineered features — knowing how to build them correctly is essential.
- In LLM systems, the analogous skill is **context engineering**: deciding what information to put in front of the model.

## [intuition] The intuition

A doctor doesn't diagnose from raw height and weight; they compute BMI. A lender looks at debt relative to income, not debt alone. A shop knows a customer who hasn't visited in 60 days is at risk. Feature engineering hands the model these expert summaries directly, instead of hoping it rediscovers them from scratch.

## [technical] How it works

### Point-in-time correctness

Every feature for an example with prediction time $t$ may use only data available **before** $t$. For aggregates, filter events with `timestamp < t`; for time series, `shift(1)` before rolling windows. Feature stores enforce this with point-in-time joins.

### Aggregation features

```pysnippet
feats = (events[events.ts < cutoff]
         .groupby("customer_id")
         .agg(n_90d=("amount", "size"), spend_90d=("amount", "sum"),
              avg_amount=("amount", "mean"), last_ts=("ts", "max"),
              n_categories=("category", "nunique")))
feats["recency_days"] = (cutoff - feats.last_ts).dt.days
```

Use multiple windows (7, 30, 90 days) and ratios between them to capture trends.

### Time features

```pysnippet
df["hour_sin"] = np.sin(2 * np.pi * df.ts.dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * df.ts.dt.hour / 24)
df["is_weekend"] = df.ts.dt.dayofweek >= 5
df["lag_1"] = df.groupby("store")["sales"].shift(1)
df["roll_7"] = df.groupby("store")["sales"].transform(lambda s: s.shift(1).rolling(7).mean())
```

### Interactions and non-linearity

Linear models need explicit interactions ($x_1 x_2$), polynomials or splines to fit curved or combined effects; tree models learn them automatically but still benefit from ratios that would require many splits.

### Target encoding

Replace category $c$ with a smoothed mean of the target:

$$\text{enc}(c) = \frac{n_c\,\bar{y}_c + m\,\bar{y}}{n_c + m}$$

computed **out-of-fold** (each row's encoding excludes its own fold) to avoid leakage. sklearn's `TargetEncoder` does this.

### Text and LLM-derived features

Length, punctuation and keyword counts; sentiment; TF-IDF + SVD; sentence embeddings (+ PCA); LLM-extracted structured attributes (intent, urgency) validated on a labelled sample.

### Process

1. Brainstorm with domain experts; list hypotheses ("customers who contact support twice churn").
2. Build features in reusable, tested functions shared by training and serving.
3. Evaluate with cross-validation (time-aware where needed); keep features that help.
4. Check importance and stability; monitor feature distributions in production.

## [simple] A simple program to start with

Make new columns that say more than the original ones.

```python
import pandas as pd

houses = pd.DataFrame({"price": [300000, 200000], "size": [100, 50], "built": [2000, 2015]})

houses["price_per_metre"] = houses["price"] / houses["size"]
houses["age"] = 2025 - houses["built"]
print(houses[["price_per_metre", "age"]])
```

```output
   price_per_metre  age
0           3000.0   25
1           4000.0   10
```

**What it does:** The second house is cheaper, but it costs more per square metre. That is easier to see in the new column.

## [example] Worked example: predicting store sales

Raw: daily sales per store, promotions, store metadata.

| Feature | Rationale |
|---|---|
| lag_7, lag_14 | same weekday last week(s) |
| roll_mean_28 (shifted) | recent level |
| roll_std_28 | volatility |
| dayofweek, month, is_holiday, days_to_christmas | calendar effects |
| promo, promo × weekend | promotion effect differs on weekends |
| store_size, store_type | static attributes |
| sales_growth = roll_7 / roll_28 | momentum |

A model on raw columns only (store ID, date, promo) scored a mean absolute percentage error of 24%; with these features, 11%. Validation used a rolling time-based split, and every lag/rolling feature was shifted so the target never leaked.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error

rng = np.random.default_rng(0)
dates = pd.date_range("2022-01-01", "2024-06-30", freq="D")
rows = []
for store, base in [("A", 200), ("B", 120), ("C", 80)]:
    t = np.arange(len(dates))
    weekly = 1 + 0.3 * (dates.dayofweek >= 5)
    yearly = 1 + 0.2 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    promo = rng.random(len(dates)) < 0.1
    sales = base * weekly * yearly * (1 + 0.0004 * t) * (1 + 0.5 * promo) * rng.lognormal(0, 0.08, len(dates))
    rows.append(pd.DataFrame({"date": dates, "store": store, "promo": promo.astype(int), "sales": sales}))
df = pd.concat(rows, ignore_index=True).sort_values(["store", "date"])

# Engineered features (all strictly from the past)
g = df.groupby("store")["sales"]
df["lag_7"] = g.shift(7)
df["lag_14"] = g.shift(14)
df["roll_mean_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
df["roll_std_28"] = g.transform(lambda s: s.shift(1).rolling(28).std())
df["growth_7_28"] = g.transform(lambda s: s.shift(1).rolling(7).mean()) / df["roll_mean_28"]
df["dow"] = df.date.dt.dayofweek
df["is_weekend"] = (df.dow >= 5).astype(int)
df["doy_sin"] = np.sin(2 * np.pi * df.date.dt.dayofyear / 365.25)
df["doy_cos"] = np.cos(2 * np.pi * df.date.dt.dayofyear / 365.25)
df["promo_weekend"] = df.promo * df.is_weekend
df["store_code"] = df.store.astype("category").cat.codes
df = df.dropna()

cutoff = pd.Timestamp("2024-01-01")                      # time-based split
train, test = df[df.date < cutoff], df[df.date >= cutoff]
raw_cols = ["store_code", "promo", "dow"]
eng_cols = raw_cols + ["lag_7", "lag_14", "roll_mean_28", "roll_std_28", "growth_7_28", "is_weekend", "doy_sin", "doy_cos", "promo_weekend"]
for name, cols in [("raw columns", raw_cols), ("engineered", eng_cols)]:
    m = HistGradientBoostingRegressor(random_state=0).fit(train[cols], train.sales)
    print(f"{name:12s} MAPE on 2024 test: {mean_absolute_percentage_error(test.sales, m.predict(test[cols])):.3f}")

# Leakage demo: a rolling mean that includes today's sales looks great offline
df["roll_leaky"] = g.transform(lambda s: s.rolling(7).mean()).loc[df.index]
train, test = df[df.date < cutoff], df[df.date >= cutoff]
m = HistGradientBoostingRegressor(random_state=0).fit(train[eng_cols + ["roll_leaky"]], train.sales)
print("with leaky feature MAPE:", round(mean_absolute_percentage_error(test.sales, m.predict(test[eng_cols + ['roll_leaky']])), 3), "<- too good to be true")

# RFM features from a transactions table, as of a prediction date
tx = pd.DataFrame({"customer": rng.choice(["c1", "c2", "c3"], 60),
                   "ts": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 180, 60), unit="D"),
                   "amount": rng.gamma(2, 25, 60).round(2)})
asof = pd.Timestamp("2024-05-01")
past = tx[tx.ts < asof]
rfm = past.groupby("customer").agg(frequency=("amount", "size"), monetary=("amount", "sum"), last=("ts", "max"))
rfm["recency_days"] = (asof - rfm["last"]).dt.days
rfm["spend_30d"] = past[past.ts >= asof - pd.Timedelta(days=30)].groupby("customer").amount.sum()
print("\n", rfm.drop(columns="last").fillna({"spend_30d": 0}).round(1))
```

## [mistakes] Common mistakes

- **Leaky features**: aggregates or rolling windows that include the target period or future data.
- **Features computed differently in training and serving.**
- **Target encoding without out-of-fold computation**, which memorises the training labels.
- **Encoding cyclical values as plain integers** for linear/distance models.
- **Feature explosion** — hundreds of untested features adding noise and maintenance cost.
- **Ignoring domain experts**, who often know the most predictive signals.

## [summary] Key takeaways

- Feature engineering encodes domain knowledge: ratios, aggregations, RFM, time, lags, interactions, text and geo features.
- Every feature must be point-in-time correct — only data available at prediction time.
- Linear models need explicit non-linearities and interactions; trees need fewer but still benefit from ratios and aggregates.
- Build features as shared, tested code, validate with (time-aware) cross-validation, and monitor them in production.
