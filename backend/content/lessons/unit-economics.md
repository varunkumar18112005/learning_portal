---
slug: unit-economics
summary: "Do we earn money with one customer?"
difficulty: intermediate
minutes: 45
prerequisites: [kpis-metrics]
visualizations: []
next: root-cause-analysis
tags: [unit economics, cac, ltv, clv, payback period, contribution margin, gross margin, mrr, arr, net revenue retention, arpu]
practice:
  - q: "A subscription costs 30/month, gross margin is 80%, monthly churn is 4%, and CAC is 240. Compute LTV, LTV/CAC and payback period."
    solution: "Monthly gross profit per customer = 30 × 0.8 = 24. Expected lifetime ≈ 1/0.04 = 25 months. LTV ≈ 24 × 25 = 600. LTV/CAC = 600 / 240 = 2.5. Payback = 240 / 24 = 10 months."
  - q: "Why is LTV based on revenue (not margin) misleading?"
    solution: "Revenue ignores the cost to serve each customer (COGS, payment fees, support, shipping). A customer generating 1,000 revenue at 10% margin is worth far less than one generating 600 at 80%. Comparing revenue-LTV to CAC overstates how much you can spend to acquire customers."
  - q: "An online shop's average order is 60; product cost 33, shipping 7, payment fees 2%, packaging 1.5. What's the contribution margin per order?"
    solution: "Variable costs = 33 + 7 + 1.2 + 1.5 = 42.7. Contribution = 60 − 42.7 = 17.3 per order (28.8%)."
interview:
  - q: "Explain CAC, LTV and why their ratio matters."
    a: "CAC (customer acquisition cost) = sales and marketing spend ÷ new customers acquired in the period (specify blended vs paid-only and which costs are included). LTV (lifetime value) = expected gross profit (or contribution) from a customer over their lifetime, e.g. monthly margin ÷ monthly churn, ideally from cohort data. LTV/CAC shows whether acquisition is profitable — a common rule of thumb is ≥ 3 — and payback period (CAC ÷ monthly margin) shows how long cash is tied up. Both should be analysed by channel and cohort, not just in aggregate."
  - q: "What is net revenue retention (NRR)?"
    a: "Revenue this period from a cohort of customers who existed a year (or period) ago, divided by that cohort's revenue at the start — including expansion (upsells), contraction (downgrades) and churn, but excluding new customers. NRR above 100% means the existing base grows on its own."
quiz:
  - kind: numeric
    prompt: "Monthly margin per customer is 20 and monthly churn is 5%. Simple LTV = ?"
    answer: 400
    tolerance: 0.5
    explanation: "20 / 0.05 = 400."
  - kind: mcq
    prompt: "Contribution margin subtracts from revenue:"
    options: ["Only fixed costs", "Variable costs that scale with each unit/order", "Nothing", "Taxes only"]
    answer: 1
    explanation: "e.g. COGS, shipping, payment fees."
  - kind: mcq
    prompt: "Blended CAC is lower than paid CAC because it:"
    options: ["Excludes all marketing", "Divides spend by all new customers, including organic", "Uses revenue instead of cost", "Is always wrong"]
    answer: 1
    explanation: "Organic customers dilute the cost; paid CAC shows true channel efficiency."
  - kind: numeric
    prompt: "CAC is 300 and monthly gross profit per customer is 25. Payback period in months?"
    answer: 12
    tolerance: 0.01
    explanation: "300 / 25 = 12."
---

## [overview] Is each unit profitable?
**Unit economics** asks a simple question: do we earn money with **one** customer?

You need two numbers:

- **CAC** (customer acquisition cost): what you pay to get one customer, for example with adverts.
- **LTV** (lifetime value): the profit that one customer brings while they stay with you.

If a customer costs 40 and brings 120, that is good. If a customer costs 40 and brings 30, you lose money each time, and growing makes it worse.

## [why] Why analysts need it

Growth can hide losses: a company can double customers while losing money on each one. Unit economics answers "how much can we spend to acquire a customer?", "which channels are profitable?", "should we offer free shipping?", "is this pricing change worth it?" — common analyst questions in e-commerce, SaaS, fintech and marketplaces.

## [intuition] A lemonade stand

Each cup sells for 2. Lemons, sugar and cups cost 0.70 → contribution 1.30 per cup. Flyers cost 40 and bring 20 new regular customers (CAC = 2). Each customer buys about 10 cups over the summer → LTV = 13. LTV/CAC = 6.5 — flyers are a great investment. If customers bought just one cup, LTV would be 1.30 and flyers would lose money.

## [technical] Calculating correctly
### More detail about this topic

**Unit economics** analyses revenue and costs per unit — usually per **customer**, **order** or **subscription** — to determine whether growth creates or destroys value. Key metrics:

| Metric | Formula (simplified) |
|---|---|
| Gross margin | (revenue − COGS) / revenue |
| Contribution margin | revenue − all variable costs (COGS, shipping, payment fees, variable support) |
| ARPU | revenue / active users (per period) |
| CAC | acquisition spend / new customers acquired |
| LTV (CLV) | expected margin per customer over their lifetime |
| LTV/CAC | value created per unit of acquisition spend |
| Payback period | CAC / monthly margin per customer |
| MRR / ARR | monthly / annual recurring revenue |
| NRR | cohort's revenue now / its revenue a year ago (incl. expansion, churn) |


### Margins
- **Gross margin** uses COGS only. **Contribution margin** subtracts all variable costs (shipping, payment fees, packaging, returns, variable support).
- Use contribution margin for LTV and pricing decisions.

### CAC
- Define the spend (ads, agency fees, sales salaries? promotions?) and the customers (new paying customers).
- **Blended CAC** = all acquisition spend / all new customers; **paid CAC** = paid spend / paid-attributed customers; channel CAC by attribution model.
- Lag: spend this month may acquire customers next month.

### LTV
- Simple (constant churn): `LTV = monthly margin per customer / monthly churn rate`.
- With discounting: `margin × (1 + d) / (1 + d − retention)` per period (where `d` is the discount rate).
- Better: **cohort-based** — sum actual margin per acquired customer over months, extrapolate the tail. Churn usually declines over a customer's life, so constant-churn formulas can mislead.
- Cap the horizon (e.g. 3 years) to avoid infinite optimism.

### Ratios and payback
- **LTV/CAC** ≥ 3 is a common rule of thumb (context-dependent).
- **Payback period** = CAC / monthly margin — matters for cash flow (12 months is often considered healthy for SaaS).

### Subscription metrics
- MRR movements: new, expansion, contraction, churned, reactivation.
- **Gross revenue retention** (excludes expansion; ≤ 100%) and **net revenue retention** (includes expansion).
- Logo churn vs revenue churn.

### Break-even
Break-even units = fixed costs / contribution per unit.

## [simple] A simple program to start with

Does one customer bring in more money than they cost?

```python
cost_to_get_customer = 40
profit_per_month = 10
months_they_stay = 12

value = profit_per_month * months_they_stay
print("Value of a customer (LTV):", value)
print("Cost of a customer (CAC):", cost_to_get_customer)
print("Value is", value / cost_to_get_customer, "times the cost")
```

```output
Value of a customer (LTV): 120
Cost of a customer (CAC): 40
Value is 3.0 times the cost
```

**What it does:** 120 against 40 means 3 times, which is often called healthy. If customers stayed only 3 months, the shop would lose money on each one.

## [example] Worked example: channel profitability

| Channel | Spend | New customers | CAC | 12-month margin/customer | LTV/CAC (12m) |
|---|---|---|---|---|---|
| Search | 60,000 | 1,000 | 60 | 150 | 2.5 |
| Social | 50,000 | 1,250 | 40 | 70 | 1.75 |
| Affiliates | 20,000 | 250 | 80 | 260 | 3.25 |

Social has the cheapest CAC but the worst value — its customers churn faster. Cheapest acquisition ≠ best acquisition.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
channels = {  # monthly churn, monthly margin per active customer, spend, new customers
    "Search":     (0.06, 14.0, 60_000, 1000),
    "Social":     (0.14, 12.0, 50_000, 1250),
    "Affiliates": (0.04, 19.0, 20_000, 250),
}
rows = []
for ch, (churn, margin, spend, n) in channels.items():
    alive = np.ones(n, dtype=bool)
    cum = 0.0
    payback_month = None
    for month in range(1, 37):                         # observe 36 months of the cohort
        cum += alive.sum() * margin * rng.normal(1, 0.03)
        if payback_month is None and cum >= spend:
            payback_month = month
        if month == 12:
            ltv12 = cum / n
        alive &= rng.random(n) > churn                 # customers churn at the end of each month
    cac = spend / n
    rows.append({"channel": ch, "CAC": cac, "LTV 12m": ltv12, "LTV 36m": cum / n,
                 "formula LTV": margin / churn, "LTV36/CAC": (cum / n) / cac,
                 "payback (months)": payback_month})
res = pd.DataFrame(rows).set_index("channel").round(1)
print(res)

blended = sum(v[2] for v in channels.values()) / (sum(v[3] for v in channels.values()) + 900)   # + 900 organic customers
paid = sum(v[2] for v in channels.values()) / sum(v[3] for v in channels.values())
print(f"\nBlended CAC (incl. 900 organic customers): {blended:.1f} | paid CAC: {paid:.1f}")

# Order-level contribution margin
aov, cogs, ship, fee_rate, pack = 60, 33, 7, 0.02, 1.5
contribution = aov - (cogs + ship + fee_rate * aov + pack)
print(f"Contribution per order: {contribution:.2f} ({contribution / aov:.1%}); "
      f"break-even orders for 50,000 fixed costs/month: {np.ceil(50_000 / contribution):.0f}")
```

The simulated cohorts show the pattern from the worked example: Social has the lowest CAC but the shortest customer lifetimes and therefore the weakest LTV/CAC, while Affiliates is the most expensive to acquire but delivers by far the most value per customer. All three cohorts happen to pay back their spend in about five months — the difference is what happens afterwards, as long-lived Affiliate and Search customers keep generating margin while Social cohorts fade. The 36-month cohort LTV sits below the simple `margin / churn` formula because the formula assumes an infinite lifetime — a reason to cap horizons. The blended CAC line shows how organic customers make acquisition look cheaper than paid channels really are.

## [mistakes] Common mistakes

- **Revenue-based LTV** instead of margin/contribution.
- **Blended CAC to judge paid channels.**
- **Constant-churn LTV with infinite horizon**; ignoring discounting.
- **Averages across channels/cohorts** hiding unprofitable segments.
- **Ignoring returns, refunds, discounts and payment fees.**
- **Mismatched periods** (spend in one month, customers in another).

## [summary] Summary
- CAC is the cost to get a customer, and LTV is the profit they bring.
- LTV must be clearly bigger than CAC. Many companies aim for 3 times.
- Use profit for LTV, not all the money the customer pays.
