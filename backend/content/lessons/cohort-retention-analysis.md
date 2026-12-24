---
slug: cohort-retention-analysis
summary: "Do customers come back, and for how long?"
difficulty: intermediate
minutes: 50
prerequisites: [root-cause-analysis]
visualizations: []
next: funnel-analysis
tags: [cohort analysis, retention, churn, retention curve, cohort table, survival analysis, customer lifetime, net revenue retention]
practice:
  - q: "Write SQL to compute monthly cohort retention: cohort = month of first order; for each cohort and months-since-first-order, the share of customers who ordered."
    solution: "WITH firsts AS (SELECT customer_id, DATE_TRUNC('month', MIN(order_date)) AS cohort FROM orders GROUP BY customer_id),\nactivity AS (SELECT DISTINCT o.customer_id, f.cohort, (EXTRACT(YEAR FROM AGE(DATE_TRUNC('month', o.order_date), f.cohort)) * 12 + EXTRACT(MONTH FROM AGE(DATE_TRUNC('month', o.order_date), f.cohort))) AS month_n FROM orders o JOIN firsts f USING (customer_id)),\nsizes AS (SELECT cohort, COUNT(*) AS n FROM firsts GROUP BY cohort)\nSELECT a.cohort, a.month_n, COUNT(*)::float / s.n AS retention FROM activity a JOIN sizes s USING (cohort) GROUP BY a.cohort, a.month_n, s.n ORDER BY 1, 2;"
  - q: "Your latest cohort shows lower month-3 retention than older cohorts — but it's only 3 months old. What could bias the comparison?"
    solution: "Incomplete data: the month-3 window may not be fully observed yet (right-censoring), so retention is understated. Compare only fully observed periods, or use survival methods. Also check whether the cohort's mix (channel, promo customers) differs."
interview:
  - q: "Why use cohort analysis instead of overall active-user counts?"
    a: "Overall active counts mix customers of different ages, so strong acquisition can hide deteriorating retention (and vice versa). Cohorts group customers by when they started (or by a shared trait) and track them over time since start, showing whether newer cohorts retain better or worse, the shape of the retention curve (does it flatten?), and the impact of product or marketing changes on specific cohorts."
  - q: "What's the difference between classic (N-day) and unbounded retention?"
    a: "Classic N-day retention counts users active exactly on day N (or in period N) after start. Unbounded (rolling) retention counts users active on day N or any later day — it's always higher and is useful when usage is infrequent. Pick the definition that matches the product's natural usage frequency and keep it consistent."
quiz:
  - kind: mcq
    prompt: "A cohort table's rows are typically:"
    options: ["Products", "Groups of customers by start period", "Days of week", "Marketing channels only"]
    answer: 1
    explanation: "Columns are periods since start."
  - kind: mcq
    prompt: "A retention curve that flattens after month 4 suggests:"
    options: ["Every customer eventually churns", "A core of customers found lasting value", "Data errors", "Revenue is falling"]
    answer: 1
    explanation: "Flattening curves indicate product-market fit for a segment."
  - kind: numeric
    prompt: "A cohort has 1,000 customers; 350 are active in month 3. Month-3 retention (%)?"
    answer: 35
    tolerance: 0.01
    explanation: "350 / 1000."
  - kind: mcq
    prompt: "Customers who joined recently and haven't had time to churn yet are an example of:"
    options: ["Right-censored data", "Selection bias", "Outliers", "Duplicates"]
    answer: 0
    explanation: "Their outcome isn't observed yet."
---

## [overview] Do customers come back?
Do customers come back? To find out, put people who started in the same month into one group. This group is called a **cohort**.

Then see how many are still active later:

| Joined in | Month 0 | Month 1 | Month 2 |
|---|---|---|---|
| January | 100% | 40% | 30% |
| February | 100% | 60% | 50% |

The part that stays is called **retention**. Here February is better than January: more people stayed.

## [why] Why it matters

Retention is the foundation of sustainable growth: acquiring customers who leave is expensive. Overall active-user charts can rise because of heavy marketing while every new cohort retains worse. Cohorts reveal product-market fit (curves that flatten), the effect of onboarding changes, channel quality and LTV inputs.

## [intuition] School classes

Track each year's intake of students separately. "Class of 2024" — how many are still enrolled after one, two, three years? If the class of 2025 drops out faster than 2024 at the same stage, something changed for that intake — even if total enrolment grew because the school admitted more students.

## [technical] Building blocks
### More detail about this topic

**Cohort analysis** groups customers who share a starting characteristic — usually the month they signed up or first purchased — and follows each group over time. **Retention** is the share of a cohort still active N periods after starting; **churn** is the share lost.

```text
Cohort    Size   M0     M1    M2    M3
2024-01   1,200  100%   42%   33%   30%
2024-02   1,050  100%   45%   36%   33%
2024-03   1,400  100%   38%   29%   -
```

Read **across** a row to see one cohort's curve; read **down** a column to compare cohorts at the same age.


### Cohort definitions
- **Acquisition cohorts**: by first purchase/sign-up date (week/month).
- **Behavioural cohorts**: by an action or attribute (completed onboarding, acquisition channel, plan type, first product bought).

### Activity and retention definitions
- **Activity**: what counts as active (any login? a purchase? a core action?).
- **Classic / N-period** retention: active in period N.
- **Unbounded / rolling**: active in period N or later.
- **Bracket**: active within a window (days 7–13).
- Choose the period to match usage frequency (daily for social apps, monthly for shopping, annually for insurance).

### Metrics
- Retention curve, churn rate per period, average lifetime (area under the curve).
- **Revenue retention**: revenue from cohort in period N / revenue in period 0 (can exceed 100% with expansion).

### Pitfalls
- **Right-censoring**: young cohorts haven't reached later periods — show blanks, not zeros.
- **Small cohorts** are noisy (add counts and confidence).
- **Calendar effects**: holidays hit different cohort ages in the same calendar month.
- **Mix**: compare cohorts by channel/plan to avoid mix-driven differences.
- Survival analysis (Kaplan–Meier) handles censoring properly for "time to churn".

### SQL pattern
1. First activity date per customer → cohort.
2. Activity per customer per period → period index = months between activity and cohort.
3. Count distinct customers per cohort × index ÷ cohort size.

## [simple] A simple program to start with

A cohort is a group that started at the same time. How many are still here later?

```python
cohorts = {
    "January": [100, 40, 30],        # month 0, month 1, month 2
    "February": [100, 60, 50],
}

for name, users in cohorts.items():
    percent = [round(u / users[0] * 100) for u in users]
    print(name, percent)
```

```output
January [100, 40, 30]
February [100, 60, 50]
```

**What it does:** After one month, 40% of the January group are left, but 60% of the February group. Something that changed in February made people stay.

## [example] Worked example

An app changed onboarding in April. Month-1 retention: Jan 40%, Feb 41%, Mar 39%, **Apr 47%, May 48%**. Month-3 retention for April cohorts also improved (31% → 36%). The jump begins exactly with the April cohorts, while calendar-month effects would hit all cohorts at once — strong evidence that onboarding helped (ideally confirmed by an A/B test).

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(8)
rows = []
for c, start in enumerate(pd.period_range("2024-01", "2024-08", freq="M")):
    n = rng.integers(800, 1400)
    improved = start >= pd.Period("2024-05", "M")                      # onboarding change in May
    base = 0.47 if improved else 0.40
    for cust in range(n):
        cid = f"{start}-{cust}"
        rows.append((cid, start.to_timestamp() + pd.Timedelta(days=int(rng.integers(0, 28)))))
        p_active = base
        for m in range(1, 12):
            if start + m > pd.Period("2024-10", "M"):                  # data ends Oct 2024 (censoring)
                break
            p_active = base * (0.85 ** (m - 1)) + 0.15                  # decays then flattens
            if rng.random() < p_active:
                rows.append((cid, (start + m).to_timestamp() + pd.Timedelta(days=int(rng.integers(0, 28)))))
orders = pd.DataFrame(rows, columns=["customer", "order_date"])

orders["order_month"] = orders["order_date"].dt.to_period("M")
first = orders.groupby("customer")["order_month"].min().rename("cohort")
orders = orders.join(first, on="customer")
orders["m"] = (orders["order_month"] - orders["cohort"]).apply(lambda x: x.n)

counts = orders.groupby(["cohort", "m"])["customer"].nunique().unstack()
retention = counts.div(counts[0], axis=0)
print("Cohort sizes:", {str(k): int(v) for k, v in counts[0].items()})
print("\nRetention % (blank = not yet observable):")
print((100 * retention.iloc[:, :6]).round(0).to_string(na_rep=""))

before = retention.loc[retention.index < pd.Period("2024-05", "M"), 1].mean()
after = retention.loc[retention.index >= pd.Period("2024-05", "M"), 1].mean()
print(f"\nMonth-1 retention: cohorts before May {before:.1%} vs from May {after:.1%}")

fig, ax = plt.subplots(figsize=(7, 4))
for cohort, row in retention.iterrows():
    ax.plot(row.dropna().index, 100 * row.dropna(), color="#0969da" if cohort >= pd.Period("2024-05", "M") else "#b0b7c3",
            lw=2 if cohort >= pd.Period("2024-05", "M") else 1)
ax.set_xlabel("Months since first order")
ax.set_ylabel("% of cohort active")
ax.set_title("Cohorts after the May onboarding change (blue) retain better", loc="left")
plt.tight_layout()
plt.show()
```

The table shows blanks (not zeros) where a cohort is too young to be observed — the censoring trap. Reading down column 1, the May-onward cohorts retain better at the same age, which is what a successful onboarding change looks like. The curves also flatten after a few months, showing a stable core of returning customers.

## [mistakes] Common mistakes

- **Treating unobserved periods as zero** (censoring).
- **Comparing cohorts with different mixes** (channels, promos) without segmenting.
- **Mismatched activity definitions** across analyses.
- **Wrong period granularity** for the product's usage frequency.
- **Reading only the overall active-user trend.**
- **Ignoring small-cohort noise.**

## [summary] Summary
- A cohort is a group of people who started at the same time.
- Retention is the part that is still active later, and churn is the part that left.
- Compare cohorts at the same age, for example month 1 with month 1.
