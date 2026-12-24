---
slug: regression-metrics
summary: Regression metrics measure how far numeric predictions are from the truth. Learn MAE, MSE, RMSE, R², MAPE, sMAPE, MASE, median absolute error, quantile (pinball) loss and interval coverage — what each rewards, how outliers and scale affect them, how to pick one that matches business costs, and how to compare against baselines.
difficulty: beginner
minutes: 35
prerequisites: [linear-regression, train-val-test]
visualizations: [linear-regression]
next: model-calibration
tags: [regression metrics, mae, mse, rmse, r squared, mape, quantile loss, forecasting metrics, mase]
practice:
  - q: "True values 10, 20, 30, 40; predictions 12, 18, 33, 37. Compute MAE, MSE, RMSE and R²."
    solution: "Errors: 2, −2, 3, −3. MAE = (2+2+3+3)/4 = 2.5. MSE = (4+4+9+9)/4 = 6.5. RMSE = √6.5 ≈ 2.55. Mean y = 25; total sum of squares = 225+25+25+225 = 500; residual SS = 26. R² = 1 − 26/500 = 0.948."
  - q: "Why is MAPE problematic for a product-demand model where many days have 0 or 1 sales?"
    solution: "MAPE divides by the actual value: zero actuals make it undefined (infinite) and small actuals produce enormous percentage errors (predicting 2 when actual is 1 = 100% error), so the metric is dominated by low-volume items. It's also asymmetric. Use MAE/WAPE (sum of absolute errors / sum of actuals), MASE, or RMSE depending on costs."
  - q: "Model A: MAE 10, RMSE 30. Model B: MAE 12, RMSE 15. What does this tell you about their errors?"
    solution: "A has smaller typical errors but occasional very large errors (RMSE ≫ MAE indicates heavy-tailed errors); B's errors are more uniform with no big misses. If large errors are especially costly (stockouts, safety), B may be preferable; if all units of error cost the same, A."
interview:
  - q: "MAE vs RMSE — how do you choose?"
    a: "MAE is the average absolute error: robust to outliers, in the target's units, minimised by the median prediction; each unit of error costs the same. RMSE squares errors before averaging: penalises large errors disproportionately, minimised by the mean, and it's the natural metric when errors are roughly Gaussian or big misses are especially costly. Choose based on the cost of errors; report both, as their ratio reveals error distribution shape. Train with a loss aligned with the metric you'll be judged on."
  - q: "What does R² measure, and when can it mislead?"
    a: "R² = 1 − SS_res/SS_tot: the fraction of target variance explained relative to predicting the mean. 1 is perfect, 0 equals the mean baseline, negative is worse than the mean (possible on test data). It misleads when comparing across datasets with different variance, on time series with trends (high R² from the trend alone), when it rises with more features in-sample (use adjusted R² or test R²), and because it says nothing about the size of errors in business units — always pair it with MAE/RMSE."
quiz:
  - kind: numeric
    prompt: "Errors 1, −1, 4. What is the MAE?"
    answer: 2
    tolerance: 0
    explanation: "(1 + 1 + 4)/3."
  - kind: numeric
    prompt: "Errors 1, −1, 4. What is the RMSE? (2 decimals)"
    answer: 2.45
    tolerance: 0.01
    explanation: "√((1 + 1 + 16)/3) = √6."
  - kind: mcq
    prompt: "A negative R² on a test set means:"
    options: ["A calculation bug", "The model is worse than predicting the training mean", "Perfect fit", "Overfitting is impossible"]
    answer: 1
    explanation: "Possible for held-out data."
  - kind: mcq
    prompt: "The constant prediction that minimises MAE is the:"
    options: ["Mean", "Median", "Mode", "Maximum"]
    answer: 1
    explanation: "MSE is minimised by the mean."
  - kind: mcq
    prompt: "Pinball (quantile) loss is used for:"
    options: ["Classification", "Training/evaluating quantile predictions such as P90 forecasts", "Clustering", "Calibration of classifiers"]
    answer: 1
    explanation: "Asymmetric penalty around the chosen quantile."
---

## [overview] What are regression metrics?

For true values $y_i$ and predictions $\hat{y}_i$, errors $e_i = y_i - \hat{y}_i$:

| Metric | Formula | Units | Notes |
|---|---|---|---|
| **MAE** | $\frac{1}{n}\sum \lvert e_i \rvert$ | target | robust; median-optimal |
| **MSE** | $\frac{1}{n}\sum e_i^2$ | target² | penalises large errors; mean-optimal |
| **RMSE** | $\sqrt{\text{MSE}}$ | target | like MSE, interpretable units |
| **R²** | $1 - \frac{\sum e_i^2}{\sum (y_i - \bar{y})^2}$ | none | variance explained vs mean baseline |
| **MAPE** | $\frac{100}{n}\sum \lvert e_i / y_i \rvert$ | % | breaks at zero/small $y$ |
| **WAPE** | $\frac{\sum \lvert e_i \rvert}{\sum \lvert y_i \rvert}$ | % | volume-weighted, robust to zeros |
| **sMAPE** | $\frac{100}{n}\sum \frac{2 \lvert e_i \rvert}{\lvert y_i \rvert + \lvert \hat{y}_i \rvert}$ | % | bounded, still quirky |
| **MASE** | MAE / MAE of naive (seasonal) forecast | none | < 1 beats naive; forecasting |
| **Median AE** | median of $\lvert e_i \rvert$ | target | very robust |
| **Pinball loss** | $\max(\tau e, (\tau - 1) e)$ | target | quantile forecasts |
| **Interval coverage** | share of $y$ inside predicted intervals | % | uncertainty quality |

## [why] Why this matters for AI engineers

- The metric defines what "good" means — **optimising the wrong one ships the wrong model** (e.g. RMSE-optimal forecasts for a business where every unit costs the same).
- Stakeholders need metrics in **business units** (dollars, minutes, units).
- **Forecasting, pricing, ETA prediction, demand planning, LLM-predicted scores** all rely on choosing and explaining these metrics correctly.
- Baseline-relative metrics (R², MASE) tell you whether the model adds value at all.

## [intuition] The intuition

MAE asks "how far off are we on a typical prediction?" RMSE asks the same but is far angrier about big misses — being off by 10 once is worse than being off by 1 ten times. R² asks "how much better are we than just guessing the average?" Percentage metrics ask "how far off relative to the size of the thing?" — which goes haywire when the thing is near zero.

## [technical] How it works

### Which constant minimises which metric

- MSE/RMSE → **mean**; MAE → **median**; pinball loss at τ → **τ-quantile**.

So the **training loss** should match the evaluation metric: squared loss for RMSE, absolute loss for MAE, quantile loss for P90 forecasts.

### Outliers and error distribution

RMSE ≥ MAE always; a large RMSE/MAE ratio means heavy-tailed errors (a few big misses). Inspect the error distribution, not just a summary.

### Scale and comparability

MAE/RMSE are scale-dependent — you can't compare across products of different volume. Use **WAPE, MASE** or per-segment normalisation. R² depends on target variance in the evaluation set.

### Baselines

Always compare with naive baselines: mean/median, last value (persistence), seasonal naive (same day last week), simple linear model. MASE formalises this for forecasting.

### Asymmetric costs

Under-forecasting stock may cost far more than over-forecasting. Use **quantile (pinball) loss** at the cost-optimal quantile $\tau = \frac{c_{under}}{c_{under} + c_{over}}$ or a custom cost metric.

### Uncertainty

Evaluate prediction intervals with **coverage** (e.g. 90% intervals should contain ~90% of outcomes) and **width**; quantile regression and conformal prediction produce such intervals.

### Segment metrics

Report metrics by segment (region, product tier, value bucket); aggregate metrics hide poor performance on important groups.

## [simple] A simple program to start with

These numbers tell you how far your guesses are from the real values.

```python
real = [100, 200, 300]
guess = [110, 190, 340]

errors = [abs(r - g) for r, g in zip(real, guess)]
mae = sum(errors) / len(errors)
rmse = (sum(e ** 2 for e in errors) / len(errors)) ** 0.5

print("Errors:", errors)
print("MAE:", mae)
print("RMSE:", round(rmse, 1))
```

```output
Errors: [10, 10, 40]
MAE: 20.0
RMSE: 24.5
```

**What it does:** **MAE** is the average mistake. **RMSE** squares the mistakes first, so the big mistake of 40 counts more and the number is higher.

## [example] Worked example: same data, different stories

True: 10, 20, 30, 40. Predictions A: 12, 18, 33, 37 (errors 2, −2, 3, −3). Predictions B: 10, 20, 30, 50 (errors 0, 0, 0, −10).

| | MAE | RMSE | R² |
|---|---|---|---|
| A | 2.5 | 2.55 | 0.948 |
| B | 2.5 | 5.0 | 0.800 |

Same MAE, but B has one big miss — RMSE doubles. If a single big miss is catastrophic (e.g. under-staffing a hospital), RMSE reveals the risk MAE hides.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error, mean_pinball_loss,
                             mean_squared_error, median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split

# Worked example
y = np.array([10, 20, 30, 40.0])
for name, pred in [("A", np.array([12, 18, 33, 37.0])), ("B", np.array([10, 20, 30, 50.0]))]:
    print(f"{name}: MAE {mean_absolute_error(y, pred):.2f}, RMSE {np.sqrt(mean_squared_error(y, pred)):.2f}, "
          f"R2 {r2_score(y, pred):.3f}, median AE {median_absolute_error(y, pred):.1f}")

# Which constant minimises which metric (skewed target)
rng = np.random.default_rng(0)
t = rng.lognormal(3, 0.8, 5000)
cands = np.linspace(t.min(), np.percentile(t, 99), 2000)
best_mae = cands[np.argmin([np.mean(np.abs(t - c)) for c in cands])]
best_mse = cands[np.argmin([np.mean((t - c) ** 2) for c in cands])]
print(f"\nbest constant for MAE {best_mae:.1f} (median {np.median(t):.1f}); for MSE {best_mse:.1f} (mean {t.mean():.1f})")

# MAPE breaks with small actuals: daily demand for low-volume items
actual = rng.poisson(1.5, 1000).astype(float)
pred = np.full(1000, 1.5)
nz = actual > 0
print(f"\nlow-volume demand: MAE {mean_absolute_error(actual, pred):.2f}, WAPE {np.abs(actual - pred).sum() / actual.sum():.1%}, "
      f"MAPE (non-zero days only) {mean_absolute_percentage_error(actual[nz], pred[nz]):.1%}, zero days {(~nz).sum()}")

# Forecasting: MASE vs a seasonal-naive baseline
days = np.arange(400)
series = 100 + 20 * np.sin(2 * np.pi * days / 7) + 0.05 * days + rng.normal(0, 5, 400)
train, test = series[:300], series[300:]
naive = series[293:393]                                      # same weekday last week
season_mae = np.mean(np.abs(train[7:] - train[:-7]))         # in-sample seasonal naive MAE (MASE scale)
Xd = np.column_stack([np.sin(2 * np.pi * days / 7), np.cos(2 * np.pi * days / 7), days])
model_pred = LinearRegression().fit(Xd[:300], train).predict(Xd[300:])
for name, f in [("seasonal naive", naive), ("regression model", model_pred)]:
    print(f"{name:16s}: MAE {mean_absolute_error(test, f):.2f}, MASE {mean_absolute_error(test, f) / season_mae:.2f}, R2 {r2_score(test, f):.3f}")

# Asymmetric costs: stock-outs cost 4x more than over-stock -> forecast the 80th percentile
X = rng.uniform(0, 10, (4000, 1))
yq = 20 + 5 * X[:, 0] + rng.gamma(2, 4, 4000)
X_tr, X_te, y_tr, y_te = train_test_split(X, yq, test_size=0.3, random_state=0)
tau = 4 / (4 + 1)
mean_model = GradientBoostingRegressor(random_state=0).fit(X_tr, y_tr)
q_model = GradientBoostingRegressor(loss="quantile", alpha=tau, random_state=0).fit(X_tr, y_tr)
def cost(y_true, y_hat):                                      # 4 per unit short, 1 per unit over
    return np.mean(4 * np.maximum(y_true - y_hat, 0) + 1 * np.maximum(y_hat - y_true, 0))
for name, m in [("mean (squared loss)", mean_model), (f"quantile tau={tau}", q_model)]:
    p = m.predict(X_te)
    print(f"{name:20s}: RMSE {np.sqrt(mean_squared_error(y_te, p)):.2f}, pinball {mean_pinball_loss(y_te, p, alpha=tau):.2f}, business cost {cost(y_te, p):.2f}")

# Interval coverage
lo = GradientBoostingRegressor(loss="quantile", alpha=0.05, random_state=0).fit(X_tr, y_tr).predict(X_te)
hi = GradientBoostingRegressor(loss="quantile", alpha=0.95, random_state=0).fit(X_tr, y_tr).predict(X_te)
print(f"90% interval coverage {np.mean((y_te >= lo) & (y_te <= hi)):.1%}, mean width {np.mean(hi - lo):.1f}")
```

## [mistakes] Common mistakes

- **Reporting R² alone** without errors in business units.
- **MAPE with zero or tiny actuals.**
- **Optimising squared loss when the business cost is linear or asymmetric.**
- **No baseline**: an R² of 0.9 on trending data may be worse than a naive forecast.
- **Comparing MAE across differently scaled targets/segments.**
- **Ignoring the error distribution and segments** (big misses on key customers).

## [summary] Key takeaways

- MAE (robust, median-optimal), RMSE (punishes big misses, mean-optimal), R² (vs mean baseline) are the core trio.
- Percentage metrics need care; WAPE and MASE are safer for forecasting.
- Match training loss and metric to business costs — quantile loss for asymmetric costs.
- Always compare to naive baselines, inspect error distributions and segments, and check interval coverage.
