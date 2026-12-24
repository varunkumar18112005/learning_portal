---
slug: analytics-case-studies
summary: Solving analytics case interviews and real business problems — a repeatable framework (clarify, structure, hypothesise, analyse, recommend), metric-definition cases, metric-change diagnosis, product/feature evaluation, experiment design, market sizing and estimation, take-home assignments, and worked examples with numbers.
difficulty: intermediate
minutes: 55
prerequisites: [stakeholder-communication]
visualizations: []
next: analyst-portfolio
tags: [case study, case interview, product sense, metric design, estimation, market sizing, take-home assignment, analytics interview, business problem solving]
practice:
  - q: "Case: 'Our food-delivery app's orders dropped 10% week over week. Walk me through your approach.'"
    solution: "Clarify: which metric exactly (orders placed vs delivered), which markets/platforms, compared to what (last week vs same week last year), sudden or gradual? Validate data (tracking changes, pipeline). Context (holidays, weather, sports events). Decompose: orders = active users × order frequency; or sessions × conversion. Segment: city, platform, app version, new vs returning, restaurant category, delivery-time buckets. Internal events (release, pricing/fees, promotions ending, courier supply issues) vs external (competitor promotion, weather). Quantify contributions, recommend action (e.g. rollback, courier incentives), and how to monitor."
  - q: "Estimate the annual revenue of coffee shops in a city of 1 million people."
    solution: "Adults ≈ 800k; share who buy café coffee ≈ 50% → 400k; average purchases ≈ 3 per week → 1.2M cups/week ≈ 62M cups/year; average ticket ≈ 4 (including food add-ons) → ≈ 250M per year. State assumptions, sanity-check (e.g. number of cafés × revenue per café: 500 cafés × 500k ≈ 250M), and give a range."
interview:
  - q: "How do you structure your answer to an open-ended analytics case?"
    a: "1) Clarify the goal, definitions and constraints, and restate the problem. 2) Lay out a structure — a metric tree, funnel, or segment list — before diving in. 3) Generate prioritised hypotheses. 4) Describe the data and analysis to test each (and what result would confirm/refute it), doing quick calculations where useful. 5) Synthesise into a recommendation with impact, risks and next steps. Throughout, think aloud, state assumptions, and check in with the interviewer."
  - q: "How would you measure the success of a new feature, e.g. 'save for later' in a shopping app?"
    a: "Define the goal (help users who aren't ready to buy come back and purchase). Primary metric: purchase conversion of saved items / revenue per user within N days; adoption metric: share of users using the feature; secondary: return visits, cart abandonment; guardrails: overall conversion (cannibalisation of immediate purchases), app performance. Measure with an A/B test with a pre-registered primary metric and sufficient power; segment results by new vs returning users; also look at long-term effects."
quiz:
  - kind: mcq
    prompt: "The first step in a case interview should be:"
    options: ["Start writing SQL immediately", "Clarify the goal, definitions and scope", "Give your final answer", "Ask for the dataset's column names only"]
    answer: 1
    explanation: "Clarifying avoids solving the wrong problem."
  - kind: mcq
    prompt: "For a feature launch, a guardrail metric is:"
    options: ["The main success metric", "A metric that must not get worse (e.g. overall conversion, latency)", "The number of engineers", "Always revenue"]
    answer: 1
    explanation: "Protects against harmful side effects."
  - kind: mcq
    prompt: "In estimation questions, interviewers mostly assess:"
    options: ["Knowing the exact real number", "Structured reasoning, reasonable assumptions and sanity checks", "Speed of mental arithmetic only", "Memorised statistics"]
    answer: 1
    explanation: "Show the logic."
  - kind: mcq
    prompt: "A strong take-home assignment submission starts with:"
    options: ["All the code", "An executive summary with key findings and recommendations", "A list of libraries used", "Raw data"]
    answer: 1
    explanation: "Answer first; details after."
---

## [overview] Thinking like a business analyst under pressure

Analytics **case studies** appear in interviews (live or take-home) and every day on the job. Common types:

| Type | Example |
|---|---|
| **Metric diagnosis** | "Sign-ups dropped 20% — why?" |
| **Metric design** | "How would you measure success for Stories?" |
| **Feature/product evaluation** | "Should we launch free shipping over 50?" |
| **Experiment design** | "How would you test a new checkout?" |
| **Estimation / sizing** | "How many electric scooters could a city support?" |
| **Data exercise / take-home** | "Here's a dataset; find insights and recommend actions." |

A repeatable framework handles all of them.

## [why] Why it matters

Case questions test what employers really need: structured thinking, business sense, metric fluency, statistical judgment and communication. Candidates with strong SQL often fail them by diving into details without structure. On the job, the same skills turn ambiguous questions into useful answers.

## [intuition] The analyst's 5 steps

1. **Clarify** — "What exactly are we solving and why?"
2. **Structure** — a map of the problem (metric tree, funnel, segments, cost/benefit).
3. **Hypothesise** — the most likely explanations or options.
4. **Analyse** — what data and calculations test each, with quick numbers.
5. **Recommend** — answer, impact, risks, next steps.

Say each step out loud; interviewers grade the process as much as the answer.

## [technical] Playbooks by case type

### Metric diagnosis
Validate data → context (seasonality, events) → decompose (e.g. sign-ups = visitors × sign-up rate) → segment (platform, country, channel, version) → internal/external events → quantify → action. (See Root-cause analysis.)

### Metric design / success measurement
Goal of the product/feature → user actions that indicate value → **primary metric** (sensitive, attributable, aligned with long-term value) → **secondary** metrics → **guardrails** → how to measure (A/B test, time window) → pitfalls (novelty effects, cannibalisation, gaming).

### Feature / business decision
Cost-benefit: incremental revenue (more orders, larger baskets) vs costs (shipping subsidy, margin, ops) → break-even → data needed (historic basket distribution, price elasticity, test) → recommendation with risk mitigation (pilot, A/B test).

### Experiment design
Hypothesis, randomisation unit, primary/guardrail metrics, minimum detectable effect, sample size and duration, risks (network effects, novelty, SRM), decision rule. (See A/B testing.)

### Estimation
Break into factors (top-down population funnel or bottom-up supply), state assumptions with round numbers, calculate, sanity-check with a second method, give a range.

### Take-home assignments
Read the brief twice; clarify assumptions in writing; structure the deliverable: **executive summary** (3–5 findings + recommendations), analysis with clear charts, methodology and data-quality notes, limitations and next steps, clean reproducible code. Time-box; quality over quantity.

## [simple] A simple program to start with

Should a shop offer free delivery? Compare the profit before and after.

```python
def profit(orders, average_order, delivery_cost):
    return orders * (average_order * 0.3 - delivery_cost)

now = profit(orders=100, average_order=40, delivery_cost=0)
free_delivery = profit(orders=150, average_order=45, delivery_cost=5)

print("Now:", now)
print("With free delivery:", free_delivery)
```

```output
Now: 1200.0
With free delivery: 1275.0
```

**What it does:** 30% of each order is profit. We expect more and bigger orders, but the shop pays 5 for each delivery. There are 50% more orders, but the profit is only a little higher. Change `delivery_cost` to 6 and the shop earns less than before.

## [example] Worked example: free shipping threshold

Question: "Should we offer free shipping on orders over 50 (currently 5 flat fee)?"
- Clarify: goal = profit growth; shipping cost 6 per order; contribution margin 30% of basket.
- Structure: effects = (a) lost fee revenue on orders already ≥ 50; (b) customers adding items to reach 50; (c) more orders (conversion); costs: absorbed shipping.
- Analyse with data (code below) using the basket distribution and assumptions; then recommend based on the scenarios.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(10)
baskets = rng.lognormal(mean=3.55, sigma=0.45, size=50_000)     # monthly orders, basket values
FEE, SHIP_COST, MARGIN, THRESHOLD = 5.0, 6.0, 0.30, 50.0

def profit(baskets, free_shipping, top_up_share=0.0, extra_orders=0.0):
    b = baskets.copy()
    if free_shipping:
        near = (b >= THRESHOLD - 12) & (b < THRESHOLD)            # customers within 12 of the threshold
        topped = near & (rng.random(len(b)) < top_up_share)
        b[topped] = THRESHOLD + rng.uniform(0, 3, topped.sum())   # they add items to qualify
    fee_paid = np.where(free_shipping & (b >= THRESHOLD), 0.0, FEE)
    per_order = MARGIN * b + fee_paid - SHIP_COST
    total = per_order.sum() * (1 + extra_orders)
    return total, (b >= THRESHOLD).mean(), b.mean()

base, share_base, aov_base = profit(baskets, free_shipping=False)
print(f"Current: monthly contribution {base:,.0f}; {share_base:.0%} of orders >= {THRESHOLD:.0f}; AOV {aov_base:.2f}")

rows = []
for name, top_up, extra in [("pessimistic", 0.10, 0.00), ("base", 0.30, 0.02), ("optimistic", 0.50, 0.05)]:
    p, share, aov = profit(baskets, True, top_up, extra)
    rows.append({"scenario": name, "top-up share": top_up, "extra orders": extra, "AOV": aov,
                 "orders >= 50": share, "contribution": p, "vs current": p - base})
print(pd.DataFrame(rows).round(2).to_string(index=False))

# Break-even: how many extra orders are needed if nobody tops up?
p0, _, _ = profit(baskets, True, 0.0, 0.0)
print(f"\nWith no behaviour change, free shipping costs {base - p0:,.0f}/month; "
      f"break-even needs about {(base / p0 - 1):.1%} more orders.")
```

Answering a case with a small model like this shows the interviewer your structure: the direct cost (fees no longer collected from customers who already spend over 50), the behavioural upside (topping up baskets, more orders) and a break-even point. The result is a clear answer: **every scenario loses money**, and the no-behaviour-change case needs about 11% more orders just to break even. Counter-intuitively, more top-ups make things slightly *worse* here: a customer who adds up to ~12 of goods earns at most ~3.6 of margin but stops paying the 5 fee. So the recommendation is not to launch free shipping at 50 — instead test alternatives (a higher threshold, a reduced fee, or free shipping for members) with a controlled experiment.

## [mistakes] Common mistakes

- **Diving into data without clarifying** the goal and definitions.
- **No structure** — listing random ideas.
- **Ignoring costs, cannibalisation or guardrails** in feature cases.
- **Precise-looking estimates** without stated assumptions or sanity checks.
- **No recommendation** at the end.
- **Take-homes that are code dumps** with no summary.
- **Not thinking aloud** in live interviews.

## [summary] Summary

- Framework: clarify → structure → hypothesise → analyse → recommend.
- Playbooks: diagnosis (validate, decompose, segment), metric design (goal, primary, secondary, guardrails), decisions (cost-benefit, break-even), experiments, estimation.
- Quantify with quick models and scenarios; state assumptions; recommend tests when uncertain.
- Take-homes: executive summary first, clean charts, limitations, reproducible code.
