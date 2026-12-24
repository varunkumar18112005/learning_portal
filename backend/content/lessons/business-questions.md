---
slug: business-questions
summary: "How to turn an unclear request into a question you can answer with data."
difficulty: beginner
minutes: 35
prerequisites: [types-of-analytics]
visualizations: []
next: da-data-types
tags: [requirements, stakeholders, smart questions, hypotheses, metric definitions, analysis brief, scoping]
practice:
  - q: "Rewrite as a SMART question: 'How is the app doing?'"
    solution: "For example: 'Did weekly active users (users with ≥1 session in the week) of the iOS and Android apps grow between Q1 and Q2 2024, and which acquisition channels account for the change?' — specific metric and definition, measurable, achievable with event data, relevant to growth decisions, time-bound."
  - q: "A manager says 'customers are unhappy with delivery'. Write two hypotheses you could test with data."
    solution: "H1: Orders delivered after the promised date receive lower review scores than on-time orders. H2: The share of late deliveries increased after the switch to the new carrier in May. Each names a measurable comparison and the data needed (delivery dates, promised dates, reviews, carrier)."
interview:
  - q: "A stakeholder asks for an analysis with a vague request. What do you do?"
    a: "I ask questions before touching data: what decision will this inform and by when, who's the audience, how they'll measure success, what they already believe and why, which metric definitions and time frame apply, and what would change their mind. I write a short brief — question, decision, metrics, scope, hypotheses, data sources, deliverable and deadline — and get agreement. That prevents building the wrong thing and makes the final answer easy to act on."
  - q: "What makes a good metric definition?"
    a: "A precise name, the formula (numerator and denominator), the grain and time window, inclusion/exclusion rules (test accounts, refunds, cancelled orders), the data source, and an owner. For example: 'Conversion rate = sessions with ≥1 purchase ÷ all sessions, per day, excluding internal traffic, from the events table.'"
quiz:
  - kind: mcq
    prompt: "In SMART questions, the T stands for:"
    options: ["Technical", "Time-bound", "Testable", "Targeted"]
    answer: 1
    explanation: "Specific, Measurable, Action-oriented/Achievable, Relevant, Time-bound."
  - kind: mcq
    prompt: "The most important thing to learn from a stakeholder first is:"
    options: ["Their preferred chart colours", "The decision the analysis will support", "Which SQL dialect to use", "The number of rows in the table"]
    answer: 1
    explanation: "The decision determines what analysis is worth doing."
  - kind: mcq
    prompt: "Why define 'active user' before analysing?"
    options: ["It isn't necessary", "Different definitions can produce very different numbers and conclusions", "Definitions make queries faster", "Dashboards require it"]
    answer: 1
    explanation: "Ambiguous definitions are a top cause of conflicting numbers."
  - kind: mcq
    prompt: "A hypothesis in analytics should be:"
    options: ["Vague so it can't be wrong", "A specific, testable statement about a relationship or difference", "A conclusion you've already decided", "A chart"]
    answer: 1
    explanation: "Testable hypotheses focus the analysis."
---

## [overview] Good analysis starts with a good question
People often ask unclear questions, like "Can you check our customers?" You cannot answer that yet.

First, turn it into a clear question. Ask:

- What do you want to **decide**?
- Which **customers**, and which **dates**?
- What exactly do we **count**?

Now it becomes: "How many customers who joined in January bought again in February?" You can answer that with data.

## [why] Why this matters so much

The most expensive analytics mistake isn't a SQL bug — it's answering the wrong question. Unclear requests lead to:

- weeks of work that doesn't inform any decision,
- different teams reporting different numbers for "the same" metric,
- endless follow-up requests ("can you also cut it by...?"),
- conclusions that can't be acted on.

Ten minutes of good questions up front can save days of rework.

## [intuition] Be a doctor, not a vending machine

A vending machine gives you exactly what you press. A doctor asks about symptoms before prescribing. When a manager says "I need a report of all customers by region", a good analyst asks *why*:

> "We're deciding where to open the next store." → What they really need is **demand by area**, perhaps including online customers' locations, population and competitor stores — not a raw customer list.

The stated request is often a guessed solution; your job is to find the underlying problem.

## [technical] Tools for framing questions
### More detail about this topic

Most analysis requests arrive vague: *"Can you look into churn?"*, *"How's the new feature doing?"*, *"Why are sales down?"*. The analyst's first job is to turn these into **precise, answerable questions** tied to a **decision**.

This lesson covers:
- interviewing stakeholders,
- writing **SMART** questions,
- defining **metrics** unambiguously,
- forming **hypotheses**,
- scoping, and
- writing a one-page **analysis brief**.


### 1. Stakeholder questions
- **Decision**: What will you do differently depending on the answer?
- **Context**: What prompted this now? What do you already believe?
- **Success**: How will we know it worked? Is there a target?
- **Scope**: Which products, regions, customers, time period?
- **Audience and format**: Who reads it? Slide, memo, dashboard?
- **Timing**: When is the decision made? A rough answer on Tuesday may beat a perfect one next month.

### 2. SMART questions
- **Specific** — one clear subject.
- **Measurable** — answerable with data.
- **Action-oriented** — linked to a decision.
- **Relevant** — matters to the business goal.
- **Time-bound** — a defined period.

*Vague*: "Are customers happy?" → *SMART*: "Did the share of 4–5 star reviews change after the delivery-carrier switch on 1 May 2024, compared with the previous three months?"

### 3. Metric definitions
For every metric write: **name, formula (numerator / denominator), grain, time window, filters, source, owner**. Example:

> **Repeat purchase rate (90-day)** = customers with ≥2 orders within 90 days of their first order ÷ customers whose first order was ≥90 days ago. Excludes cancelled orders and staff accounts. Source: `orders`. Owner: CRM team.

### 4. Hypotheses
A hypothesis is a testable statement: *"Late deliveries cause lower review scores."* Listing hypotheses (an **issue tree**) keeps diagnostic work focused: for "revenue is down", branches are traffic, conversion, order value — each with sub-hypotheses.

### 5. The analysis brief
One page agreed with the stakeholder:

| Field | Example |
|---|---|
| Question | Did the loyalty programme increase repeat purchases? |
| Decision | Expand the programme to all regions or stop it |
| Metrics | 90-day repeat purchase rate; revenue per customer |
| Scope | Customers who joined Jan–Jun 2024; UK only |
| Hypotheses | Members repeat more; effect larger for low-frequency customers |
| Data | orders, customers, loyalty_members |
| Deliverable / date | 2-page memo + chart, 14 June |

## [simple] A simple program to start with

The answer depends on what a word means. "Active user" can be counted in two ways.

```python
users = [
    {"name": "Asha", "logins": 5, "orders": 1},
    {"name": "Ben", "logins": 1, "orders": 0},
    {"name": "Chen", "logins": 3, "orders": 0},
]

print("Active = has logged in:", sum(u["logins"] > 0 for u in users))
print("Active = has ordered:", sum(u["orders"] > 0 for u in users))
```

```output
Active = has logged in: 3
Active = has ordered: 1
```

**What it does:** The same data gives 3 or 1. Ask "what do you mean by active?" before you count.

## [example] Worked example: why definitions change conclusions

A manager asks: "How many active users do we have, and is it growing?" Three reasonable definitions — any login, any purchase, and three or more logins — can give very different numbers and even **opposite trends**. The code below shows this on a small simulated activity log.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
rows = []
for month in ["2024-04", "2024-05", "2024-06"]:
    m = int(month[-1])
    # A marketing push brings many casual visitors in later months,
    # while engaged, purchasing users slowly decline.
    n_casual, n_engaged = 400 + 250 * (m - 4), 300 - 25 * (m - 4)
    for u in range(n_casual):
        rows.append((month, f"c{m}_{u}", rng.integers(1, 3), 0))
    for u in range(n_engaged):
        rows.append((month, f"e{u}", rng.integers(3, 12), rng.integers(0, 3)))
activity = pd.DataFrame(rows, columns=["month", "user", "logins", "purchases"])

definitions = {
    "any login": activity["logins"] >= 1,
    "3+ logins": activity["logins"] >= 3,
    "1+ purchase": activity["purchases"] >= 1,
}
result = pd.DataFrame({name: activity[mask].groupby("month")["user"].nunique()
                       for name, mask in definitions.items()})
print(result)
print("\nChange April -> June:")
print((result.iloc[-1] / result.iloc[0] - 1).mul(100).round(1).astype(str) + "%")
```

Under "any login" the user base **grows strongly**; under "3+ logins" and "1+ purchase" it **shrinks**. All three are "active users" — which one is right depends on the decision. If the question is about revenue health, purchasing users matter; if it's about the reach of a marketing campaign, any login may be fine. This is why the **Ask** stage includes agreeing on definitions in writing.

## [mistakes] Common mistakes

- **Taking the request literally** instead of asking what decision it supports.
- **Undefined metrics** — "revenue" (gross? net of refunds? including tax?) and "user" (account? device? person?).
- **Boiling the ocean** — trying to answer every possible cut instead of the agreed question.
- **Confirmation bias** — only looking for evidence that supports the stakeholder's belief. State hypotheses and look for evidence against them too.
- **No deadline** — analysis expands to fill the time available.

## [summary] Summary
- Ask what the person wants to decide before you open the data.
- A clear question says who, what and when.
- Agree on the meaning of words like "active" before you count.
