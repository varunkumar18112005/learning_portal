---
slug: time-series-analysis
summary: Analysing business data over time in pandas — datetime indexes, resampling to days/weeks/months, filling gaps, rolling and expanding windows, period-over-period growth (MoM, YoY, WoW), seasonality and trend decomposition, calendar effects, indexing to a base period, and anomaly flags.
difficulty: intermediate
minutes: 55
prerequisites: [da-eda]
visualizations: []
next: da-data-visualization
tags: [time series, pandas, resample, rolling, yoy, mom, seasonality, decomposition, moving average, anomalies]
practice:
  - q: "Daily revenue in a DataFrame with a 'date' column. Produce monthly revenue and month-over-month growth."
    solution: "monthly = df.set_index('date')['revenue'].resample('MS').sum()\nmom = monthly.pct_change() * 100   # resample('MS') labels by month start; use 'ME' for month end"
  - q: "Why is comparing December with November misleading for a retailer, and what should you compare instead?"
    solution: "December is seasonally high, so MoM growth mostly reflects seasonality. Compare with December last year (YoY) or use a seasonally adjusted series; also align for calendar effects (number of weekends, holiday dates)."
  - q: "Compute a 7-day rolling average and flag days more than 3 rolling standard deviations from it."
    solution: "s = daily['revenue']\nma = s.rolling(7, min_periods=7).mean()\nsd = s.rolling(28, min_periods=14).std()\nflag = (s - ma).abs() > 3 * sd   # use a trailing window so the flag only uses past data"
interview:
  - q: "How would you tell whether a drop in weekly sales is a real problem?"
    a: "Compare against the right baseline: the same week last year and the recent trend, adjusting for seasonality, holidays and calendar shifts; check data completeness for the latest period; look at the size of the drop relative to normal week-to-week variation (e.g. a rolling standard deviation or prediction interval); and decompose by segment to see whether it's broad or concentrated. Only then decide whether it's an anomaly worth investigating."
  - q: "What is seasonality and how do you handle it in analysis?"
    a: "Seasonality is a repeating pattern tied to the calendar — day of week, month, holidays. Handle it by comparing like with like (YoY, same weekday), using seasonal indices or decomposition (trend + seasonal + remainder) to produce seasonally adjusted series, and including seasonal terms in forecasts. Ignoring it leads to false alarms (every Monday looks like a drop) and false wins."
quiz:
  - kind: mcq
    prompt: "df.resample('W').sum() requires:"
    options: ["A DatetimeIndex (or on='date')", "A string index", "No index", "A MultiIndex"]
    answer: 0
    explanation: "Resampling groups by time periods."
  - kind: mcq
    prompt: "A 7-day rolling mean at day t (default settings) uses:"
    options: ["Days t−3 to t+3", "Days t−6 to t", "Only day t", "All past days"]
    answer: 1
    explanation: "Trailing window by default; center=True for centred."
  - kind: mcq
    prompt: "YoY growth for monthly data is computed with:"
    options: ["pct_change(1)", "pct_change(12)", "diff(7)", "rolling(12).mean()"]
    answer: 1
    explanation: "Compare with the same month 12 periods earlier."
  - kind: mcq
    prompt: "Missing days in a daily series should usually be:"
    options: ["Ignored", "Made explicit (asfreq/reindex) and filled deliberately — 0 for no sales, NaN for missing data", "Dropped", "Interpolated always"]
    answer: 1
    explanation: "Zero sales and missing data are different things."
---

## [overview] Data with a time axis

Business data is overwhelmingly **time-based**: daily sales, weekly sign-ups, monthly churn, hourly traffic. Time-series analysis asks:

- What's the **trend**? (growing, flat, declining)
- What **seasonal** patterns repeat? (weekday, month, holidays)
- How does this period compare with the previous one and with last year?
- Are there **anomalies** that need investigating?

pandas has first-class tools for this: `DatetimeIndex`, `resample`, `rolling`, `shift`, `pct_change`, periods and offsets.

## [why] Why it matters

Most stakeholder questions are about change: *"Why is revenue down this week?"* Answering correctly means comparing against the right baseline. Week-over-week comparisons fire false alarms when a holiday falls in one week; month-over-month growth celebrates every December. Handling seasonality, calendar effects, gaps and noise separates real signals from normal fluctuations.

## [intuition] Trend + seasonality + noise

Picture daily coffee-shop sales:
- **Trend**: the shop is slowly getting more popular.
- **Seasonality**: Saturdays are always busy, Mondays quiet; summer is busier.
- **Noise / irregular**: rain, a local event, random variation.

Observed = trend + seasonal + remainder (or multiplied, when seasonal swings grow with the level). Most analysis tasks are about separating these components so you can see what actually changed.

## [technical] The pandas toolkit

### Datetime basics
- Parse: `pd.to_datetime(df["date"])`; set index: `df.set_index("date").sort_index()`.
- Components: `.dt.year`, `.dt.month`, `.dt.day_name()`, `.dt.isocalendar().week`.
- Slicing: `s["2024-03"]`, `s["2024-01-01":"2024-03-31"]`.
- Time zones: `tz_localize("UTC").tz_convert("Europe/London")` before daily aggregation.

### Resampling and gaps
- `s.resample("D" | "W-MON" | "MS" | "QS").sum()` — change frequency (aggregate).
- `asfreq("D")` / `reindex(pd.date_range(...))` — make missing periods explicit.
- Fill: `fillna(0)` for "no sales", `interpolate()` or leave NaN for missing measurements.

### Rolling and expanding windows
- `s.rolling(7).mean()` — trailing 7-day mean; `center=True` for smoothing charts.
- `s.rolling("28D").std()` — time-based window.
- `s.expanding().sum()` — cumulative / year-to-date (`groupby(year).cumsum()`).

### Period-over-period
- `s.diff(1)`, `s.pct_change(1)` — MoM/DoD.
- `s.pct_change(12)` (monthly) or `pct_change(52)` (weekly) — YoY.
- Compare like with like: same weekday last year (`shift(364)` days keeps the weekday).

### Seasonality and decomposition
- Seasonal profile: `s.groupby(s.index.dayofweek).mean()` (weekday index), `groupby(month)`.
- Seasonal indices: average value per season / overall average — divide to deseasonalise.
- Decomposition: `statsmodels.tsa.seasonal.seasonal_decompose(s, period=7)` or STL.

### Calendar effects
Number of weekends and trading days per month, moving holidays (Easter), promotions. Normalise (revenue per trading day) or flag them.

### Indexing
Index to 100 at a base period to compare series of different scale: `s / s.iloc[0] * 100`.

### Anomaly flags
Residual from a rolling or seasonal baseline beyond k standard deviations (trailing windows only, so flags don't use future data).

## [simple] A simple program to start with

Daily numbers jump up and down. A moving average shows the direction.

```python
import pandas as pd

visitors = pd.Series([10, 14, 9, 15, 13, 20, 16])
smooth = visitors.rolling(3).mean()

print("Each day:", visitors.tolist())
print("Average of 3 days:", smooth.dropna().round(1).tolist())
```

```output
Each day: [10, 14, 9, 15, 13, 20, 16]
Average of 3 days: [11.0, 12.7, 12.3, 16.0, 16.3]
```

**What it does:** Each new number is the average of 3 days. The days go up and down, but the smooth line clearly goes up.

## [example] Worked example: is this week's drop real?

Daily orders for two years. Last week's orders are 8% below the week before. Analysis:
1. Last week contained a public holiday (stores closed one day).
2. Versus the same week last year (which also had the holiday) orders are **up** 6%.
3. The deseasonalised trend is steady; no day breaches the anomaly threshold.
Conclusion: no problem — the WoW drop is calendar-driven.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

rng = np.random.default_rng(6)
days = pd.date_range("2022-01-01", "2023-12-31", freq="D")
t = np.arange(len(days))
weekday = np.array([0.85, 0.9, 0.95, 1.0, 1.1, 1.35, 1.0])[days.dayofweek]
yearly = 1 + 0.15 * np.sin(2 * np.pi * (days.dayofyear - 100) / 365.25)
orders = (200 + 0.08 * t) * weekday * yearly * rng.normal(1, 0.05, len(days))
s = pd.Series(orders.round(), index=days, name="orders")
s.loc["2023-11-14"] *= 0.45                     # an outage
s = s.drop(pd.to_datetime(["2023-03-07", "2023-03-08"]))   # two days missing from the export

# 1. Make gaps explicit
full = s.asfreq("D")
print("Missing days:", full[full.isna()].index.strftime("%Y-%m-%d").tolist())
full = full.interpolate()            # measurements were lost (not zero sales), so interpolate

# 2. Monthly resample, MoM vs YoY
monthly = full.resample("MS").sum()
report = pd.DataFrame({"orders": monthly, "MoM_%": monthly.pct_change() * 100,
                       "YoY_%": monthly.pct_change(12) * 100}).round(1)
print("\n", report.loc["2023-09":"2023-12"])

# 3. Weekday seasonal index
idx = full.groupby(full.index.day_name()).mean() / full.mean()
print("\nWeekday index:", idx.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).round(2).to_dict())

# 4. Decomposition with weekly seasonality
dec = seasonal_decompose(full, model="multiplicative", period=7)
trend = dec.trend.dropna()
print(f"\nTrend start -> end: {trend.iloc[0]:.0f} -> {trend.iloc[-1]:.0f}")

# 5. Anomalies: ratio to same-weekday baseline (trailing 4 weeks), trailing robust threshold
baseline = full.groupby(full.index.dayofweek).transform(lambda x: x.shift(1).rolling(4, min_periods=4).median())
ratio = full / baseline
flags = ratio[(ratio < 0.7) | (ratio > 1.3)]
print("Anomalies (ratio to same-weekday baseline):", {d.strftime("%Y-%m-%d"): round(v, 2) for d, v in flags.items()})

# 6. Same week vs last week vs same week last year (364 days keeps weekdays aligned)
week = full["2023-12-11":"2023-12-17"].sum()
prev = full["2023-12-04":"2023-12-10"].sum()
ly = full["2022-12-12":"2022-12-18"].sum()
print(f"\nWeek of 11 Dec 2023: {week:.0f} | WoW {100 * (week / prev - 1):+.1f}% | YoY {100 * (week / ly - 1):+.1f}%")
```

The output demonstrates each idea: the two missing export days are made explicit and filled by interpolation (they were lost data, not zero sales); MoM growth swings with the yearly season while YoY reflects the underlying growth; the weekday index quantifies the Saturday peak; decomposition shows the steady trend; and the same-weekday baseline flags the outage day on 14 November without flagging normal Saturday peaks.

## [mistakes] Common mistakes

- **Comparing consecutive periods** for seasonal businesses — use YoY or seasonally adjusted figures.
- **Treating missing days as zero** (or zero-sales days as missing).
- **Incomplete latest period** — the current week/month isn't over yet.
- **Rolling windows on gappy data** using `rolling(7)` (7 rows ≠ 7 days) — make the frequency regular first, or use `"7D"`.
- **Centered windows or full-sample statistics in anomaly detection**, which use future data.
- **Ignoring time zones and calendar effects** (trading days, holidays, leap years).

## [summary] Summary

- Use a sorted `DatetimeIndex`; make gaps explicit with `asfreq`/`reindex` and fill deliberately.
- `resample` changes frequency; `rolling`/`expanding` smooth and accumulate; `pct_change(k)` gives MoM/YoY.
- Separate trend, seasonality and noise (seasonal indices, decomposition).
- Compare like with like (same period last year, same weekday) and adjust for calendar effects.
- Flag anomalies relative to a seasonal, trailing baseline.
