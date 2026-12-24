---
slug: rfm-segmentation
summary: Segmenting customers by behaviour — RFM (recency, frequency, monetary) scoring with quantiles, naming actionable segments (champions, loyal, at risk, hibernating), choosing the reference date and window, rule-based vs clustering approaches (k-means on scaled RFM), validating segments, and turning them into campaigns.
difficulty: intermediate
minutes: 45
prerequisites: [funnel-analysis]
visualizations: [kmeans]
next: forecasting-basics
tags: [rfm, customer segmentation, recency, frequency, monetary, clustering, k-means, crm, marketing analytics]
practice:
  - q: "Write SQL to compute recency (days since last order), frequency and monetary value per customer as of 2024-12-31."
    solution: "SELECT customer_id,\n       DATE '2024-12-31' - MAX(order_date) AS recency_days,\n       COUNT(DISTINCT order_id) AS frequency,\n       SUM(amount) AS monetary\nFROM orders\nWHERE order_date <= DATE '2024-12-31' AND status = 'paid'\nGROUP BY customer_id;\n— then NTILE(5) OVER (ORDER BY recency_days DESC) etc. for scores (careful: lower recency is better)."
  - q: "Propose actions for three RFM segments."
    solution: "Champions (high R, F, M): loyalty perks, early access, referral asks — don't over-discount. At risk (low R, high F/M — used to be good): personalised win-back offers, survey why they left, service outreach. New customers (high R, low F): onboarding series, second-purchase incentive to build habit."
interview:
  - q: "How would you segment customers for a marketing team?"
    a: "Start from the decision (who gets which campaign) and the available data. A simple, explainable start is RFM: compute recency, frequency and monetary value per customer, score each into quintiles, and map score combinations to named segments like champions, loyal, at risk and hibernating. Validate that segments differ in future behaviour and size, then pair each with an action and measure campaign impact with holdout groups. For richer segmentation, add product categories, channels or tenure and use clustering on scaled features — but keep segments interpretable and stable."
quiz:
  - kind: mcq
    prompt: "In RFM, a LOW recency value (days since last purchase) is:"
    options: ["Bad", "Good — the customer bought recently", "Irrelevant", "The same as low frequency"]
    answer: 1
    explanation: "Score recency inversely."
  - kind: mcq
    prompt: "Before running k-means on R, F and M you should:"
    options: ["Leave values raw", "Transform skewed features (e.g. log) and scale them", "Sort by customer ID", "Remove all high spenders"]
    answer: 1
    explanation: "Otherwise monetary value dominates the distances."
  - kind: mcq
    prompt: "Customers with high past frequency and spend who haven't bought for a long time are typically called:"
    options: ["Champions", "New customers", "At risk / can't lose them", "Promising"]
    answer: 2
    explanation: "Prime win-back targets."
  - kind: mcq
    prompt: "The best way to measure whether a segment-targeted campaign worked is:"
    options: ["Compare targeted customers to all other customers", "Use a randomly held-out control group within the segment", "Look at total revenue", "Ask the marketing team"]
    answer: 1
    explanation: "Holdouts give a causal estimate."
---

## [overview] Segment by what customers do

**Customer segmentation** groups customers with similar characteristics so the business can treat them differently. **RFM** is the classic behavioural method for transactional businesses:

- **Recency** — how recently did they buy? (days since last purchase)
- **Frequency** — how often do they buy? (number of orders in a window)
- **Monetary** — how much do they spend? (total or average revenue)

Each customer gets a score (e.g. 1–5) on each dimension, and score combinations map to named, actionable segments.

## [why] Why it matters

Treating every customer the same wastes money (discounts to customers who'd buy anyway) and misses opportunities (letting valuable customers lapse). RFM is simple, explainable, needs only order data, and predicts future purchasing surprisingly well — which is why it's a favourite in e-commerce, retail and CRM teams and a common analyst portfolio project.

## [intuition] A café owner's memory

A café owner knows: "Anna comes every day and spends a lot — a champion. Ben used to come weekly but hasn't been in for two months — at risk, I should check on him. Chris came for the first time yesterday — new, let's make him feel welcome." RFM formalises that intuition for millions of customers.

## [technical] Building RFM

### 1. Choose the reference date and window
Snapshot date (e.g. end of last month) and lookback window (e.g. 12–24 months). Use only completed, non-refunded orders.

### 2. Compute the features
`recency = snapshot − last order date`, `frequency = distinct orders`, `monetary = sum (or mean) of revenue`.

### 3. Score
Quintiles (`NTILE(5)` in SQL, `pd.qcut` in pandas). Recency is scored **inversely** (recent = 5). Frequency often has many ties at 1 — use rank-based qcut or custom bins.

### 4. Name segments
| Segment | Rule (example) | Action |
|---|---|---|
| Champions | R ≥ 4, F ≥ 4 | reward, referrals, early access |
| Loyal | F ≥ 4, R ≥ 3 | upsell, loyalty programme |
| Potential loyalists | R ≥ 4, F 2–3 | membership, recommendations |
| New | R ≥ 4, F = 1 | onboarding, 2nd-purchase nudge |
| At risk | R ≤ 2, F ≥ 3 | win-back, personal outreach |
| Hibernating / lost | R ≤ 2, F ≤ 2 | low-cost reactivation or let go |

### 5. Clustering alternative
k-means on log-transformed, standardised R, F, M (and other features). Choose k with the elbow/silhouette plus interpretability; profile clusters by their mean R, F, M; name them. Clustering finds data-driven groups but can be less stable and harder to explain.

### 6. Validate and act
- Segment sizes and value shares (e.g. champions = 12% of customers, 45% of revenue).
- Predictive check: do segments differ in **next-period** purchase rates?
- Campaigns with **holdout groups** to measure incremental impact.
- Track migration between segments over time.

## [simple] A simple program to start with

RFM looks at three things: how recently, how often and how much a customer buys.

```python
customers = {                # days since last order, orders, money
    "Asha": (5, 20, 900),
    "Ben": (200, 15, 700),
    "Chen": (10, 1, 20),
}

for name, (days, orders, money) in customers.items():
    if days < 30 and orders >= 10:
        group = "best customer"
    elif orders >= 10:
        group = "good customer we may lose"
    else:
        group = "new customer"
    print(name, "->", group)
```

```output
Asha -> best customer
Ben -> good customer we may lose
Chen -> new customer
```

**What it does:** Ben used to buy a lot, but not for 200 days. He needs a different message from Asha, who is still active.

## [example] Worked example

Snapshot 2024-12-31. Champions: 9% of customers, 41% of revenue. At risk: 14% of customers who historically spent 2× the average but haven't bought in 6+ months. Campaign: personalised win-back email with a 10% holdout. Result: 7.5% reactivation vs 4.0% in holdout → incremental 3.5 points.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

rng = np.random.default_rng(21)
n_cust = 3000
activity = rng.gamma(1.2, 1.0, n_cust)                         # customers differ in purchase propensity
rows = []
for c in range(n_cust):
    k = 1 + rng.poisson(3 * activity[c])
    last_active = rng.uniform(0, 1) ** (1 / max(activity[c], 0.2))  # active customers bought more recently
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta((rng.uniform(0, last_active, k) * 730).astype(int), unit="D")
    for d in dates:
        rows.append((c, d, rng.gamma(2, 25 + 10 * activity[c])))
orders = pd.DataFrame(rows, columns=["customer", "date", "amount"])

snapshot = pd.Timestamp("2024-06-30")
hist, future = orders[orders["date"] <= snapshot], orders[orders["date"] > snapshot]
rfm = hist.groupby("customer").agg(last=("date", "max"), F=("date", "count"), M=("amount", "sum"))
rfm["R_days"] = (snapshot - rfm["last"]).dt.days

rfm["R"] = pd.qcut(rfm["R_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["Fs"] = pd.qcut(rfm["F"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["Ms"] = pd.qcut(rfm["M"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)

def segment(r):
    if r.R >= 4 and r.Fs >= 4:
        return "Champions"
    if r.Fs >= 4 and r.R >= 3:
        return "Loyal"
    if r.R >= 4 and r.Fs <= 1:
        return "New"
    if r.R >= 4:
        return "Potential loyalists"
    if r.R <= 2 and r.Fs >= 3:
        return "At risk"
    if r.R <= 2:
        return "Hibernating"
    return "Need attention"
rfm["segment"] = rfm.apply(segment, axis=1)

# Validation: did segments predict purchasing in the NEXT 6 months?
rfm["bought_next"] = rfm.index.isin(future["customer"])
summary = rfm.groupby("segment").agg(customers=("R", "size"), avg_R_days=("R_days", "mean"), avg_F=("F", "mean"),
                                    revenue_share=("M", "sum"), bought_next_6m=("bought_next", "mean"))
summary["revenue_share"] = summary["revenue_share"] / rfm["M"].sum()
pd.set_option("display.width", 140)
print(summary.sort_values("bought_next_6m", ascending=False).round(2))

# Clustering alternative on log-scaled features
X = StandardScaler().fit_transform(np.log1p(rfm[["R_days", "F", "M"]]))
rfm["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=0).fit_predict(X)
print("\nk-means cluster profiles:")
print(rfm.groupby("cluster").agg(size=("F", "size"), R_days=("R_days", "median"), F=("F", "median"),
                                 M=("M", "median"), bought_next_6m=("bought_next", "mean")).round(2))
```

The validation table is the key step most RFM tutorials skip: segments are scored on the first period and then checked against what customers did in the following six months. Champions buy again at roughly 35% versus about 2% for hibernating customers, confirming the segments carry real predictive signal. Notice too that "Loyal" customers (frequent, but less recent) repurchase far less than their history suggests — recency is usually the strongest single predictor, which is why at-risk customers need a win-back push rather than being treated as loyal. k-means on log-scaled features finds similar groups without hand-written rules, but you still have to profile and name them.

## [mistakes] Common mistakes

- **Scoring recency in the wrong direction.**
- **Including refunds, test orders or the future** (leakage past the snapshot).
- **Quantile ties** on frequency (many customers with 1 order) breaking `qcut` — rank first or use custom bins.
- **Clustering unscaled, skewed features** (monetary dominates).
- **Segments without actions** or without measuring incremental impact.
- **Too many segments** for marketing to act on.

## [summary] Summary

- RFM = recency, frequency, monetary — simple, explainable behavioural segmentation.
- Pick a snapshot date and window; score with quantiles (recency inverted); map scores to named segments.
- Clustering on log-scaled, standardised features is a data-driven alternative; profile and name clusters.
- Validate segments against future behaviour, attach actions and measure campaigns with holdouts.
