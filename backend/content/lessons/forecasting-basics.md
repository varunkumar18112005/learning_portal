---
slug: forecasting-basics
summary: Forecasting for business planning — baselines (naive, seasonal naive, moving average), trend and seasonality, exponential smoothing (Holt-Winters), regression with drivers, backtesting with time-based splits, error metrics (MAE, MAPE, WAPE, bias), prediction intervals, scenario planning and communicating forecasts.
difficulty: intermediate
minutes: 55
prerequisites: [rfm-segmentation, time-series-analysis]
visualizations: []
next: da-etl-elt
tags: [forecasting, holt-winters, exponential smoothing, seasonal naive, backtesting, mape, wape, prediction intervals, scenario planning, budgeting]
practice:
  - q: "Why should every forecasting project start with a seasonal naive baseline?"
    solution: "It's simple, often surprisingly accurate for seasonal business data, and gives a benchmark: a complex model that can't beat 'same as last year (or last week)' isn't adding value. It also helps detect leakage or overfitting in more complex models."
  - q: "Actuals: 100, 120, 80. Forecasts: 110, 100, 90. Compute MAE, MAPE and WAPE."
    solution: "Errors: −10, 20, −10 → absolute 10, 20, 10. MAE = 40/3 ≈ 13.3. MAPE = mean(10/100, 20/120, 10/80) = mean(0.10, 0.167, 0.125) ≈ 13.1%. WAPE = 40 / 300 ≈ 13.3%."
  - q: "How do you backtest a monthly forecast properly?"
    solution: "Use rolling-origin (time-series) cross-validation: train on data up to month t, forecast the next h months, record errors; move t forward and repeat. Never shuffle data or use future information (e.g. future promotions you wouldn't know) in features."
interview:
  - q: "How would you build a sales forecast for next quarter?"
    a: "Clarify the purpose (inventory, budget, staffing), granularity and horizon. Explore the history: trend, seasonality, holidays, promotions, outliers, structural breaks. Start with baselines (seasonal naive), then try exponential smoothing (Holt-Winters) or regression with drivers (price, marketing, holidays), and backtest everything with rolling-origin evaluation using metrics like WAPE and bias. Produce prediction intervals and scenarios (base, upside, downside), document assumptions, and monitor accuracy after the fact to improve the model."
  - q: "What's wrong with MAPE?"
    a: "It's undefined or explodes when actuals are zero or tiny, it's asymmetric (penalises over-forecasts more heavily in some setups), and it weights small items' percentage errors equally with big ones. WAPE (sum of absolute errors / sum of actuals) or MAE/RMSE are often better for business totals; also track bias (mean error) separately."
quiz:
  - kind: mcq
    prompt: "A seasonal naive forecast for next December is:"
    options: ["The average of all months", "Last December's value", "Zero", "Last month's value"]
    answer: 1
    explanation: "Same season, previous cycle."
  - kind: mcq
    prompt: "Holt-Winters exponential smoothing models:"
    options: ["Only the level", "Level, trend and seasonality", "Only external drivers", "Causal effects"]
    answer: 1
    explanation: "Triple exponential smoothing."
  - kind: mcq
    prompt: "Which validation approach is appropriate for forecasts?"
    options: ["Random k-fold", "Rolling-origin time-based splits", "Leave-one-out with shuffling", "No validation"]
    answer: 1
    explanation: "Respect time order."
  - kind: numeric
    prompt: "Total actual sales 2,000; sum of absolute errors 150. WAPE (%)?"
    answer: 7.5
    tolerance: 0.01
    explanation: "150 / 2000."
---

## [overview] Planning needs numbers about the future

Businesses forecast sales, demand, website traffic, support volume, cash flow and headcount needs. Analysts are often asked to produce forecasts for budgets and operations. The core toolkit:

- **Baselines**: naive (last value), **seasonal naive** (same period last cycle), moving average.
- **Exponential smoothing**: simple, Holt (trend), **Holt-Winters** (trend + seasonality).
- **Regression with drivers**: trend, seasonality dummies, holidays, price, marketing.
- (Advanced: ARIMA/SARIMA, Prophet, gradient boosting with lag features.)

Plus **backtesting**, **error metrics**, **prediction intervals** and **scenarios**.

## [why] Why it matters

Forecasts drive inventory (too much = cash tied up, too little = lost sales), staffing, budgets and targets. A forecast without an error estimate leads to false confidence; one without documented assumptions can't be challenged or updated. Good analysts produce forecasts that are accurate enough, honest about uncertainty and easy to explain.

## [intuition] Weather forecasting for business

A weather forecaster combines "tomorrow is usually like today" (naive), "July is warm" (seasonality), and "temperatures have been rising" (trend), and says "70% chance of rain" — a probability, not a promise. Business forecasting works the same way: patterns from history plus known drivers, delivered with uncertainty.

## [technical] The process

### 1. Frame the problem
Purpose, target variable, granularity (daily/weekly/monthly; SKU/store/total), horizon, update frequency, and how errors will cost the business (under- vs over-forecasting).

### 2. Explore
Plot the series; decompose into trend, seasonality and remainder; mark holidays, promotions, outages and structural breaks (e.g. a pandemic); check for missing periods.

### 3. Baselines
Naive, seasonal naive, moving average. Always report them.

### 4. Models
- **Holt-Winters**: smoothing parameters for level α, trend β, season γ; additive or multiplicative seasonality; damped trend for long horizons.
- **Regression**: `sales ~ trend + month dummies + holiday + price + marketing`. Requires known future driver values (or scenarios).

### 5. Backtest
Rolling-origin evaluation: repeatedly train on the past and forecast the next h periods. Compare models on the same folds.

### 6. Metrics
| Metric | Formula | Notes |
|---|---|---|
| MAE | mean(\|e\|) | same units as data |
| RMSE | √mean(e²) | penalises large errors |
| MAPE | mean(\|e\|/actual) | breaks near zero |
| **WAPE** | Σ\|e\| / Σactual | robust business metric |
| **Bias** | mean(e) or Σe/Σactual | systematic over/under |

### 7. Uncertainty and scenarios
Prediction intervals (from the model or from backtest error distribution); scenarios for driver assumptions (base/upside/downside).

### 8. Communicate and monitor
Chart history + forecast + intervals; list assumptions; track forecast vs actual; re-forecast regularly.

## [simple] A simple program to start with

A simple forecast uses the last values to guess the next one.

```python
sales = [100, 110, 120, 130]

changes = [b - a for a, b in zip(sales, sales[1:])]
average_change = sum(changes) / len(changes)

print("Changes:", changes)
print("Same as last month:", sales[-1])
print("Last month + average change:", sales[-1] + average_change)
```

```output
Changes: [10, 10, 10]
Same as last month: 130
Last month + average change: 140.0
```

**What it does:** Start with something simple like this. A complicated model is only worth using if it beats the simple one.

## [example] Worked example

Monthly revenue with growth and a December peak. Backtest over the last 12 months (1-month-ahead): seasonal naive WAPE 9.8%, Holt-Winters 4.1%. Next quarter forecast with an 80% interval; plus scenarios: a planned price increase (+3% revenue in base, −2% volume in downside).

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

rng = np.random.default_rng(6)
idx = pd.date_range("2019-01-01", periods=72, freq="MS")
t = np.arange(72)
season = 1 + 0.18 * np.sin(2 * np.pi * (t % 12) / 12 - 1.2) + np.where(idx.month == 12, 0.25, 0)
sales = pd.Series(1000 * (1 + 0.012 * t) * season * rng.normal(1, 0.04, 72), index=idx).round(0)

def seasonal_naive(train, h):
    return np.array([train.iloc[-12 + (i % 12)] for i in range(h)])

def holt_winters(train, h):
    m = ExponentialSmoothing(train, trend="add", seasonal="mul", seasonal_periods=12).fit()
    return m.forecast(h).to_numpy()

def backtest(model, start=48, h=3):
    errs, acts = [], []
    for origin in range(start, len(sales) - h + 1):
        train, test = sales.iloc[:origin], sales.iloc[origin:origin + h]
        fc = model(train, h)
        errs.extend(fc - test.to_numpy())
        acts.extend(test.to_numpy())
    errs, acts = np.array(errs), np.array(acts)
    return {"MAE": np.abs(errs).mean(), "WAPE_%": 100 * np.abs(errs).sum() / acts.sum(),
            "MAPE_%": 100 * np.mean(np.abs(errs) / acts), "bias_%": 100 * errs.sum() / acts.sum()}, errs

results, errors = {}, {}
for name, model in {"seasonal naive": seasonal_naive, "Holt-Winters": holt_winters}.items():
    results[name], errors[name] = backtest(model)
print(pd.DataFrame(results).T.round(2))

# Final forecast with an empirical 80% interval from backtest errors (relative to forecast level)
fit = ExponentialSmoothing(sales, trend="add", seasonal="mul", seasonal_periods=12).fit()
future = fit.forecast(6)
rel = errors["Holt-Winters"] / np.repeat(np.array([sales.iloc[o:o + 3].mean() for o in range(48, 70)]), 3)[:len(errors["Holt-Winters"])]
lo_q, hi_q = np.quantile(rel, [0.1, 0.9])
band = pd.DataFrame({"forecast": future.round(0), "low_80": (future * (1 - hi_q)).round(0), "high_80": (future * (1 - lo_q)).round(0)})
print("\nNext 6 months:\n", band.set_index(band.index.strftime("%Y-%m")))

fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(sales.index, sales, color="#57606a", label="actual")
ax.plot(future.index, future, color="#0969da", lw=2, label="Holt-Winters forecast")
ax.fill_between(future.index, band["low_80"], band["high_80"], color="#0969da", alpha=0.2, label="80% interval")
ax.legend()
ax.set_title("Monthly sales forecast with an 80% interval", loc="left")
plt.tight_layout()
plt.show()
```

The backtest uses rolling origins — each forecast only sees data before it — and evaluates both models on identical folds. Holt-Winters beats the seasonal naive baseline because it captures the upward trend that "same as last year" misses (visible as the naive model's negative bias: it systematically under-forecasts a growing business). The interval comes from the model's own historical errors, so it reflects real forecast accuracy rather than a textbook assumption.

## [mistakes] Common mistakes

- **No baseline** — can't tell whether the model adds value.
- **Random train/test splits** or using future information (leakage).
- **Ignoring holidays, promotions and structural breaks.**
- **MAPE on series with zeros or tiny values.**
- **Point forecasts without intervals** or assumptions.
- **Overfitting complex models** to short histories.
- **Never checking forecast vs actual** after the fact.

## [summary] Summary

- Frame purpose, granularity and horizon; explore trend, seasonality and events.
- Start with naive and seasonal naive baselines; try Holt-Winters and driver regressions.
- Backtest with rolling origins; report WAPE/MAE and bias.
- Provide prediction intervals and scenarios; document assumptions; monitor accuracy.
