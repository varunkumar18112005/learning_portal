---
slug: types-of-analytics
summary: "What happened, why, what comes next, and what should we do?"
difficulty: beginner
minutes: 30
prerequisites: [analytics-lifecycle]
visualizations: []
next: business-questions
tags: [descriptive analytics, diagnostic analytics, predictive analytics, prescriptive analytics, analytics maturity]
practice:
  - q: "Classify: (a) 'Revenue was 2.3M in March, up 4%'; (b) 'Revenue rose because a new product line launched'; (c) 'We expect 2.5M in April'; (d) 'Increase the ad budget in Spain by 10% to maximise profit'."
    solution: "(a) descriptive, (b) diagnostic, (c) predictive, (d) prescriptive."
  - q: "A store wants to reduce stock-outs. Give one question for each type of analytics."
    solution: "Descriptive: how many stock-outs happened per week and for which products? Diagnostic: why — late deliveries, demand spikes, wrong reorder points? Predictive: what will demand be per product next month? Prescriptive: what reorder point and order quantity minimise stock-outs plus holding cost?"
interview:
  - q: "Explain the four types of analytics with an example."
    a: "Descriptive analytics summarises what happened (monthly sales dashboard). Diagnostic explains why (sales fell because conversion dropped on mobile after a release). Predictive estimates what will happen (forecast next quarter's demand). Prescriptive recommends what to do (optimal price or inventory levels). Each builds on the previous, increasing in value and difficulty; most analyst work is descriptive and diagnostic, with simple predictive work like trend forecasts."
quiz:
  - kind: mcq
    prompt: "A monthly KPI dashboard is mainly:"
    options: ["Descriptive", "Diagnostic", "Predictive", "Prescriptive"]
    answer: 0
    explanation: "It reports what happened."
  - kind: mcq
    prompt: "Drilling down by segment to find why conversion fell is:"
    options: ["Descriptive", "Diagnostic", "Predictive", "Prescriptive"]
    answer: 1
    explanation: "Diagnostic analytics explains causes."
  - kind: mcq
    prompt: "An optimisation model recommending staff schedules is:"
    options: ["Descriptive", "Diagnostic", "Predictive", "Prescriptive"]
    answer: 3
    explanation: "It recommends an action."
  - kind: mcq
    prompt: "Which statement is true?"
    options: ["Predictive analytics needs no historical data", "Prescriptive analytics usually relies on descriptive and predictive results", "Diagnostic analytics is the same as forecasting", "Descriptive analytics is useless"]
    answer: 1
    explanation: "Each type builds on the ones before."
---

## [overview] Four questions analytics can answer
There are four types of analytics. Each one answers a different question:

| Type | Question | Example |
|---|---|---|
| **Descriptive** | What happened? | "We sold 60 ice creams." |
| **Diagnostic** | Why did it happen? | "It was a hot day." |
| **Predictive** | What will happen next? | "We may sell 80 tomorrow." |
| **Prescriptive** | What should we do? | "Order 85 ice creams." |

Start at the top. You cannot explain something before you know what happened.

## [why] Why the distinction matters

- It helps you **understand the request**. "Can you look at churn?" might mean a churn dashboard (descriptive), a root-cause analysis (diagnostic) or a churn-risk score (predictive).
- It sets **expectations**. A forecast has uncertainty; a description of the past does not (beyond data quality).
- It shows **analytics maturity**. Organisations usually start with descriptive reporting and grow toward predictive and prescriptive work as data quality and skills improve.

## [intuition] A doctor's visit

- **Descriptive**: "Your temperature is 39 °C." (measurement)
- **Diagnostic**: "It's caused by a viral infection." (explanation)
- **Predictive**: "You'll likely recover in 3–5 days." (forecast)
- **Prescriptive**: "Rest, drink fluids, take paracetamol." (action)

The value to the patient increases at each step — but so does the knowledge and confidence required.

## [technical] Methods behind each type
### More detail about this topic

Analytics is often grouped into four types, each answering a different question:

| Type | Question | Example |
|---|---|---|
| **Descriptive** | What happened? | "Sales were 2.3M in March, up 4% on February." |
| **Diagnostic** | Why did it happen? | "The rise came from the new product line; existing lines were flat." |
| **Predictive** | What is likely to happen? | "We forecast 2.5M (±0.2M) in April." |
| **Prescriptive** | What should we do? | "Shift 10% of ad budget to Spain to maximise profit." |

The types build on each other: you can't explain what you haven't measured, and you can't recommend an action without some prediction of its effect.


### Descriptive
- Aggregations (sum, count, average), percentages, growth rates.
- Distributions (histograms, percentiles), trends over time.
- Tools: SQL, pivot tables, dashboards.

### Diagnostic
- **Drill-down and segmentation**: break a metric by region, channel, product, device.
- **Metric decomposition**: revenue = traffic × conversion × average order value — which factor moved?
- **Correlation and comparison**, cohort analysis, funnel analysis.
- **Experiments** (A/B tests) to confirm causes.

### Predictive
- Trend extrapolation and seasonal forecasting (moving averages, exponential smoothing).
- Regression and classification models (churn probability, demand).
- Always report **uncertainty** (intervals) and validate on past data.

### Prescriptive
- Scenario and what-if analysis ("if we raise prices 5%...").
- Optimisation (linear programming for schedules, budgets, inventory).
- Decision rules built on predictions (contact customers with churn risk > 30%).

## [simple] A simple program to start with

Four questions: what happened, why, what comes next, and what should we do?

```python
ice_cream = [50, 60, 70]           # sales in the last 3 days
temperature = [25, 28, 31]

print("What happened? Average:", sum(ice_cream) / 3)
print("Why? It got warmer:", temperature)
print("What is next? About", ice_cream[-1] + 10)
print("What to do? Order", ice_cream[-1] + 10 + 5, "to be safe")
```

```output
What happened? Average: 60.0
Why? It got warmer: [25, 28, 31]
What is next? About 80
What to do? Order 85 to be safe
```

**What it does:** These are called descriptive, diagnostic, predictive and prescriptive analytics. Sales rose by 10 each day, so we expect 80 and order a few extra.

## [example] Worked example: one dataset, four types

A coffee chain has 12 months of daily sales for one store.

1. **Descriptive**: average daily sales by weekday — Saturdays are the busiest.
2. **Diagnostic**: rainy days have lower sales; the dip in July was caused by road works.
3. **Predictive**: a weekday-plus-trend model forecasts next week's sales.
4. **Prescriptive**: staff each day according to the forecast — one barista per 120 expected customers.

The code below does all four on simulated data.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
days = pd.date_range("2024-01-01", "2024-12-29", freq="D")
weekday_effect = np.array([0.9, 0.95, 1.0, 1.0, 1.1, 1.35, 1.2])   # Mon..Sun
rain = rng.random(len(days)) < 0.25
base = 300 + 0.15 * np.arange(len(days))                          # slow growth
customers = base * weekday_effect[days.dayofweek] * np.where(rain, 0.85, 1.0)
customers = rng.poisson(customers)
df = pd.DataFrame({"date": days, "customers": customers, "rain": rain})
df["weekday"] = df["date"].dt.day_name().str[:3]

# 1. DESCRIPTIVE: what happened?
order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print("Average customers by weekday:")
print(df.groupby("weekday")["customers"].mean().reindex(order).round(0).to_string())

# 2. DIAGNOSTIC: why are some days low? Compare rainy vs dry days
print("\nRainy vs dry:", df.groupby("rain")["customers"].mean().round(0).to_dict())

# 3. PREDICTIVE: weekday profile x recent level -> next week forecast
recent = df.tail(28)
profile = recent.groupby("weekday")["customers"].mean().reindex(order)
next_week = pd.date_range(df["date"].max() + pd.Timedelta(days=1), periods=7)
forecast = profile.reindex(next_week.day_name().str[:3]).to_numpy()

# Check the method: forecast the last week of data from the 4 weeks before it
hist = df.iloc[-35:-7]
prof_bt = hist.groupby("weekday")["customers"].mean()
pred_bt = prof_bt.reindex(df.iloc[-7:]["weekday"]).to_numpy()
mape = np.mean(np.abs(pred_bt - df.iloc[-7:]["customers"].to_numpy()) / df.iloc[-7:]["customers"].to_numpy())
print(f"\nBacktest error (MAPE) on the last week: {100 * mape:.1f}%")

# 4. PRESCRIPTIVE: staff one barista per 120 expected customers (min 2)
plan = pd.DataFrame({"date": next_week.strftime("%a %d %b"), "forecast": forecast.round(0)})
plan["baristas"] = np.maximum(2, np.ceil(plan["forecast"] / 120)).astype(int)
print("\nStaffing plan for next week:")
print(plan.to_string(index=False))
```

Notice how each step reuses the previous one: the weekday pattern found descriptively becomes the basis of the forecast, and the forecast becomes the basis of the staffing rule. The **backtest** checks the predictive step honestly on data the forecast didn't see — always do this before trusting a forecast. Rain explains part of the variation (diagnostic), so a better forecast would use the weather forecast too.

## [mistakes] Common mistakes

- **Calling a dashboard "insight"**: descriptive reporting shows *what*, not *why* — someone still has to diagnose.
- **Diagnosing with correlation alone**: "sales and ad spend both rose" doesn't prove ads caused the rise.
- **Forecasts without uncertainty or validation**: a single number hides how wrong it could be.
- **Jumping to prescriptive** before the data and descriptive basics are trustworthy.

## [summary] Summary
- Descriptive says what happened, and diagnostic says why.
- Predictive guesses what comes next, and prescriptive says what to do.
- Most of an analyst's daily work is the first two.
