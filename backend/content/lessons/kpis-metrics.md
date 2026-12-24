---
slug: kpis-metrics
summary: "Choose the few numbers that really matter, and give each one a target."
difficulty: intermediate
minutes: 45
prerequisites: [descriptive-statistics, da-bi-modeling]
visualizations: []
next: unit-economics
tags: [kpi, metrics, north star metric, metric tree, guardrail metrics, leading indicators, goodhart's law, vanity metrics, metric definitions]
practice:
  - q: "Write a precise definition for 'conversion rate' for an online shop."
    solution: "For example: Conversion rate (daily, web+app) = number of sessions with at least one completed (paid, not cancelled within 24h) order ÷ number of sessions, excluding internal traffic and bots, by session start date in UTC. State the unit (session vs user), numerator, denominator, filters, time window, data source and owner."
  - q: "Build a simple metric tree for monthly revenue of a subscription app."
    solution: "Revenue = Active subscribers × ARPU. Active subscribers = previous subscribers + new subscribers − churned subscribers. New subscribers = trial starts × trial-to-paid conversion; trial starts = visitors × signup rate. ARPU = price mix × discounts. Each leaf can be owned by a team (marketing → visitors, product → conversion, retention team → churn, pricing → ARPU)."
  - q: "A support team's KPI is 'tickets closed per agent'. What could go wrong, and what guardrails would you add?"
    solution: "Goodhart's law: agents may close tickets prematurely, split tickets or avoid hard ones. Add guardrails: reopen rate, CSAT, resolution quality audits, time to resolution for complex tickets — and pair the KPI with an outcome metric like customer satisfaction."
interview:
  - q: "What makes a good KPI?"
    a: "It is tied to a goal and a decision, clearly defined (numerator, denominator, window, filters), measurable reliably and timely, understandable, owned by someone who can influence it, comparable over time (stable definition), and hard to game — ideally balanced by guardrail metrics. It should be actionable: if it moves, people know what to do."
  - q: "What is a north-star metric? Give examples."
    a: "A single metric that best captures the value the product delivers to customers and predicts long-term success, used to align teams — e.g. nights booked (Airbnb), weekly active users who send messages (a messaging app), time spent listening (Spotify). It's supported by input metrics that teams can directly influence (a metric tree) and guarded by health metrics like churn or support tickets."
quiz:
  - kind: mcq
    prompt: "Which is most likely a vanity metric?"
    options: ["Weekly active customers", "Total registered users since launch", "Retention at day 30", "Gross margin"]
    answer: 1
    explanation: "Cumulative totals only go up and don't show health."
  - kind: mcq
    prompt: "'When a measure becomes a target, it ceases to be a good measure' is:"
    options: ["Simpson's paradox", "Goodhart's law", "Pareto principle", "Bayes' rule"]
    answer: 1
    explanation: "Pair targets with guardrails."
  - kind: mcq
    prompt: "A leading indicator for subscription revenue could be:"
    options: ["Last quarter's revenue", "Trial sign-ups and activation rate this week", "Annual report figures", "Last year's churn"]
    answer: 1
    explanation: "Leading indicators move before the outcome."
  - kind: mcq
    prompt: "Conversion went up from 2.0% to 2.4% but orders fell. Most likely:"
    options: ["A data error is certain", "Traffic (the denominator) fell", "Conversion rates can't rise when orders fall", "Prices rose"]
    answer: 1
    explanation: "Always look at numerator and denominator."
---

## [overview] Metrics, KPIs and the north star
A **metric** is any number you measure, such as visitors to a website.

A **KPI** (key performance indicator) is a metric that really matters for a goal. It has a **target**.

- Metric: "We had 500 visitors."
- KPI: "4% of visitors bought something. Our target is 5%."

A company may have hundreds of metrics, but only a few should be KPIs. If everything is important, nothing is.

## [why] Why metric design matters

Teams optimise what they measure. A poorly chosen metric leads to wrong priorities (vanity metrics), gaming (Goodhart's law), confusion (three definitions of "active user") and bad experiments (optimising clicks while hurting retention). A well-designed metric system aligns teams, makes changes explainable and keeps everyone honest.

## [intuition] A car dashboard

Your car shows speed (outcome right now), fuel (resource), engine temperature (guardrail — if it's red, stop optimising speed!) and maybe fuel efficiency (a ratio). It doesn't show the total kilometres you've ever driven in large digits — that number only grows and doesn't help you drive. Good business dashboards follow the same logic.

## [technical] Designing metrics
### More detail about this topic

- A **metric** is any quantified measure (page views, refund rate).
- A **KPI** (key performance indicator) is a metric chosen because it tracks progress towards an important goal, with a target and an owner.
- A **north-star metric** is the single metric that best captures customer value and long-term success; **input metrics** drive it, and **guardrail metrics** protect against harmful side effects.

Defining and maintaining metrics is a core analyst responsibility — arguably the most leveraged one, because every dashboard, experiment and goal depends on them.


### 1. Start from goals
Goal → question → metric. "Grow profitably" → "Are we acquiring customers who stay?" → 90-day retention by acquisition channel, CAC payback.

### 2. Define precisely
| Element | Example |
|---|---|
| Name | Weekly active customers (WAC) |
| Unit of analysis | customer (not session or device) |
| Numerator / logic | customers with ≥ 1 qualifying action |
| Denominator (rates) | — / or eligible customers |
| Qualifying action | completed order, not refunded |
| Time window | ISO week, Mon–Sun, UTC |
| Filters | exclude employees, test accounts |
| Source & owner | `fct_orders`, growth analytics |

### 3. Types of metrics
- **Counts** vs **rates/ratios** vs **averages** vs **percentiles** (for skewed data like latency).
- **Leading** (activation, pipeline) vs **lagging** (revenue, churn).
- **Input** (things teams control) vs **output** (results).
- **Stock** (active subscribers now) vs **flow** (new subscribers this month).

### 4. Metric trees
Decompose the north star into multiplicative/additive drivers:
`Revenue = Traffic × Conversion rate × Average order value`. When revenue moves, the tree tells you which driver moved (see root-cause analysis).

### 5. Guardrails and counter-metrics
Pair each target with metrics that catch harmful optimisation: speed + quality, growth + retention, conversion + refund rate, revenue + margin.

### 6. Targets and context
Targets based on history, benchmarks and strategy; show metrics vs target, vs previous period and vs same period last year; account for seasonality.

### 7. Pitfalls
- **Vanity metrics**: cumulative totals, raw page views, app downloads without activation.
- **Goodhart's law**: metrics stop being informative once gamed.
- **Ratio traps**: rate up but count down (denominator changed); mix shifts (Simpson's paradox).
- **Averages of skewed data**; changing definitions without versioning.

## [simple] A simple program to start with

A KPI is an important number with a target.

```python
visitors = 500
buyers = 20
target = 5            # percent

conversion = buyers / visitors * 100
print("Conversion rate:", conversion, "%")
print("Target:", target, "%")
print("Reached" if conversion >= target else "Not reached yet")
```

```output
Conversion rate: 4.0 %
Target: 5 %
Not reached yet
```

**What it does:** "20 buyers" sounds fine until you see that 500 people came. A rate with a target tells you if the business is doing well.

## [example] Worked example: a marketplace metric system

North star: **completed bookings per week**.
- Inputs: searches, search-to-view rate, view-to-booking rate, supply (listings available), host acceptance rate.
- Guardrails: cancellation rate, refund rate, guest complaint rate, host churn.
- Business health: gross booking value, take rate, contribution margin.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

# Two months of a simple e-commerce funnel, by channel
data = pd.DataFrame({
    "month":    ["May"] * 3 + ["Jun"] * 3,
    "channel":  ["Search", "Social", "Email"] * 2,
    "sessions": [120_000, 80_000, 30_000, 118_000, 110_000, 31_000],
    "orders":   [3_000,   1_200,  1_050,  2_950,   1_650,   1_085],
    "revenue":  [195_000, 66_000, 73_500, 194_700, 90_750,  76_950],
})
m = data.groupby("month")[["sessions", "orders", "revenue"]].sum().loc[["May", "Jun"]]
m["conversion"] = m["orders"] / m["sessions"]
m["aov"] = m["revenue"] / m["orders"]
print(m.round(4))

# Revenue = sessions x conversion x AOV  -> log decomposition attributes the change to each driver
may, jun = m.loc["May"], m.loc["Jun"]
total = np.log(jun["revenue"] / may["revenue"])
parts = {d: np.log(jun[d] / may[d]) for d in ["sessions", "conversion", "aov"]}
change = jun["revenue"] - may["revenue"]
print(f"\nRevenue change: {change:+,.0f} ({jun['revenue'] / may['revenue'] - 1:+.1%})")
for d, v in parts.items():
    print(f"  {d:<11} {jun[d] / may[d] - 1:+.1%}  -> contributes {change * v / total:+,.0f}")

# The ratio trap: overall conversion fell, but did any channel's conversion fall?
by_ch = data.assign(conv=data["orders"] / data["sessions"]).pivot(index="channel", columns="month", values="conv")[["May", "Jun"]]
print("\nConversion by channel:\n", (100 * by_ch).round(2))
print("Social's share of sessions:", f"{80_000 / 230_000:.0%} -> {110_000 / 259_000:.0%}")
```

Revenue grew about 8% while sessions grew about 13%, and the tree shows the gap: overall conversion fell almost 4%. The channel table explains it — every channel's own conversion held steady, but traffic shifted towards Social, which converts at a lower rate. A KPI review that only looked at "conversion rate fell" would have blamed the product instead of the traffic mix.

## [mistakes] Common mistakes

- **Vague definitions** ("active users") with no unit, window or filters.
- **Vanity metrics** that only go up.
- **Targets without guardrails** → gaming.
- **Looking at rates without the counts** (or vice versa).
- **Ignoring mix shifts** when comparing aggregate rates.
- **Too many KPIs** — if everything is key, nothing is.
- **Changing definitions silently**; no metric owner.

## [summary] Summary
- A KPI is an important metric with a target.
- Write down exactly how each number is calculated.
- Watch a second number too. More sales are not good if many people send things back.
