---
slug: funnel-analysis
summary: "See at which step people leave before they buy."
difficulty: intermediate
minutes: 45
prerequisites: [cohort-retention-analysis]
visualizations: []
next: rfm-segmentation
tags: [funnel analysis, conversion rate, drop-off, event data, product analytics, checkout funnel, conversion window, ga4]
practice:
  - q: "Write SQL for a user-level funnel (visit → add_to_cart → checkout → purchase) within 7 days of the first visit, requiring steps in order."
    solution: "WITH v AS (SELECT user_id, MIN(ts) AS t1 FROM events WHERE event='visit' GROUP BY user_id),\na AS (SELECT v.user_id, MIN(e.ts) AS t2 FROM v JOIN events e ON e.user_id=v.user_id AND e.event='add_to_cart' AND e.ts >= v.t1 AND e.ts < v.t1 + INTERVAL '7 days' GROUP BY v.user_id),\nc AS (SELECT a.user_id, MIN(e.ts) AS t3 FROM a JOIN v USING (user_id) JOIN events e ON e.user_id=a.user_id AND e.event='checkout' AND e.ts >= a.t2 AND e.ts < v.t1 + INTERVAL '7 days' GROUP BY a.user_id),\np AS (SELECT c.user_id FROM c JOIN v USING (user_id) JOIN events e ON e.user_id=c.user_id AND e.event='purchase' AND e.ts >= c.t3 AND e.ts < v.t1 + INTERVAL '7 days' GROUP BY c.user_id)\nSELECT (SELECT COUNT(*) FROM v) AS visit, (SELECT COUNT(*) FROM a) AS cart, (SELECT COUNT(*) FROM c) AS checkout, (SELECT COUNT(*) FROM p) AS purchase;"
  - q: "Step conversions are: visit→product 60%, product→cart 20%, cart→checkout 50%, checkout→purchase 70%. Which single improvement adds most purchases: +5 pts at product→cart or +5 pts at checkout→purchase?"
    solution: "Overall = product of rates. Baseline = 0.6×0.2×0.5×0.7 = 4.2%. Product→cart to 25%: 0.6×0.25×0.5×0.7 = 5.25% (+25% relative). Checkout→purchase to 75%: 0.6×0.2×0.5×0.75 = 4.5% (+7%). The same absolute gain at a low-converting step is worth more in relative terms — but also weigh effort and feasibility."
interview:
  - q: "How do you build and analyse a conversion funnel?"
    a: "Define the business goal and the steps, the unit (user or session), whether steps must happen in order, and the conversion window. Compute counts per step from event data, then step-to-step and overall conversion, drop-off and time between steps. Segment by device, channel, country, new vs returning, and compare periods. Prioritise by the potential gain (traffic × conversion uplift × value) and investigate the biggest drop-offs qualitatively (session recordings, surveys) before testing fixes with A/B tests."
quiz:
  - kind: mcq
    prompt: "Overall funnel conversion equals:"
    options: ["The sum of step conversions", "The product of step conversions (for sequential steps)", "The largest step conversion", "The average step conversion"]
    answer: 1
    explanation: "Multiply step rates."
  - kind: numeric
    prompt: "10,000 visitors, 2,500 add to cart, 1,000 check out, 600 purchase. Cart → purchase conversion (%)?"
    answer: 24
    tolerance: 0.01
    explanation: "600 / 2500 = 24%."
  - kind: mcq
    prompt: "A conversion window defines:"
    options: ["The colour of the funnel", "How long after entering the funnel a user can complete the steps and still count", "The number of steps", "The date range of the dashboard only"]
    answer: 1
    explanation: "e.g. purchase within 7 days of first visit."
  - kind: mcq
    prompt: "A session-based funnel will usually show _____ conversion than a user-based funnel for products bought after several visits."
    options: ["higher", "lower", "identical", "random"]
    answer: 1
    explanation: "Each browsing session that doesn't convert counts as a failure."
---

## [overview] What is a funnel?
Before people buy something online, they go through steps: visit, add to cart, pay. At each step, some people leave. A picture of this gets narrower at each step, so it is called a **funnel**.

| Step | People | Continued |
|---|---|---|
| Visit | 1000 | |
| Add to cart | 300 | 30% |
| Pay | 60 | 20% |

The funnel shows you **where** people leave. Then you can look for the reason there.

## [why] Why it matters

Funnels turn a single outcome metric (orders, sign-ups) into actionable steps. They reveal *where* the product loses people, which is where product, UX and marketing teams can act. Funnel analysis is a staple of product, e-commerce and marketing analyst roles, and a frequent interview case.

## [intuition] A leaky pipe

Water enters at the top and leaks at every joint. To get more water out of the bottom, you can push more in (traffic) or fix the leakiest joints (conversion). Funnel analysis finds the leaks and measures their size.

## [technical] Design decisions
### More detail about this topic

A **funnel** is a sequence of steps users take towards a goal — e.g. *visit → view product → add to cart → checkout → purchase*, or *sign up → verify email → complete profile → first transaction*. Funnel analysis measures how many users reach each step, where they drop off and how long it takes.

| Step | Users | Step conversion | Overall |
|---|---|---|---|
| Visit | 100,000 | — | 100% |
| Product view | 60,000 | 60% | 60% |
| Add to cart | 12,000 | 20% | 12% |
| Checkout | 6,000 | 50% | 6% |
| Purchase | 4,200 | 70% | 4.2% |


### 1. Steps and events
Map each step to a tracked event with consistent definitions. Keep 3–7 steps.

### 2. Unit
- **User-level**: did a user eventually complete the step (within a window)?
- **Session-level**: within one session — lower conversion if people return later.

### 3. Ordering
- **Strict**: steps in order (cart after product view).
- **Loose**: step happened at any time within the window.
- Decide whether steps can be skipped (direct-to-checkout links).

### 4. Conversion window
e.g. purchase within 7 days of first visit. Without one, recent users look worse (censoring).

### 5. Metrics
Step conversion, overall conversion, drop-off counts, **time to convert** (median, distribution), and step-to-step time.

### 6. Segmentation and comparison
Device, browser, channel, campaign, country, new vs returning, product category; compare periods (before/after a release).

### 7. Prioritisation
Estimated gain = users reaching the step × plausible uplift × downstream conversion × value. Combine with qualitative research (recordings, usability tests, surveys) and validate with A/B tests.

### Tools
SQL on event tables; GA4 funnel explorations; product analytics tools (Amplitude, Mixpanel); pandas.

## [simple] A simple program to start with

A funnel shows at which step people leave.

```python
steps = [("Visit", 1000), ("Add to cart", 300), ("Pay", 60)]

for (step, people), (next_step, next_people) in zip(steps, steps[1:]):
    percent = round(next_people / people * 100)
    print(step, "->", next_step, ":", percent, "% continue")
```

```output
Visit -> Add to cart : 30 % continue
Add to cart -> Pay : 20 % continue
```

**What it does:** 30% put something in the cart, but only 20% of those pay. So the payment page is a good place to look for problems.

## [example] Worked example

Mobile checkout→purchase is 52% vs desktop 74%. Mobile has 55% of checkouts. Raising mobile to 65% would add ≈ 0.55 × 6,000 × 0.13 ≈ 430 purchases per period. Session recordings show the address form errors on small screens → fix and A/B test.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(12)
steps = ["visit", "product_view", "add_to_cart", "checkout", "purchase"]
p_next = {"desktop": [0.62, 0.22, 0.55, 0.74], "mobile": [0.58, 0.20, 0.50, 0.52]}
events = []
for uid in range(20_000):
    device = "mobile" if rng.random() < 0.6 else "desktop"
    t = pd.Timestamp("2024-06-01") + pd.Timedelta(minutes=int(rng.integers(0, 60 * 24 * 20)))
    events.append((uid, device, "visit", t))
    for i, p in enumerate(p_next[device]):
        if rng.random() > p:
            break
        t = t + pd.Timedelta(hours=float(rng.exponential(30 if i == 3 else 6)))
        events.append((uid, device, steps[i + 1], t))
ev = pd.DataFrame(events, columns=["user", "device", "event", "ts"])

WINDOW = pd.Timedelta(days=7)
def funnel(df):
    first = df[df["event"] == "visit"].groupby("user")["ts"].min()
    reached, prev_t = {"visit": first}, first
    for step in steps[1:]:
        s = df[df["event"] == step].merge(prev_t.rename("prev"), left_on="user", right_index=True)
        s = s[(s["ts"] >= s["prev"]) & (s["ts"] <= s["user"].map(first) + WINDOW)]   # strict order + window
        prev_t = s.groupby("user")["ts"].min()
        reached[step] = prev_t
    counts = pd.Series({k: len(v) for k, v in reached.items()})
    return counts, reached

counts, reached = funnel(ev)
table = pd.DataFrame({"users": counts, "step_conv_%": 100 * counts / counts.shift(1), "overall_%": 100 * counts / counts.iloc[0]})
print(table.round(1))

by_device = {d: funnel(g)[0] for d, g in ev.groupby("device")}
dev = pd.DataFrame({d: 100 * c / c.shift(1) for d, c in by_device.items()}).round(1)
print("\nStep conversion % by device:\n", dev.iloc[1:])

hours = (reached["purchase"] - reached["checkout"].loc[reached["purchase"].index]).dt.total_seconds() / 3600
print(f"\nMedian checkout -> purchase time: {hours.median():.1f} h")

mob_checkouts = by_device["mobile"]["checkout"]
gain = mob_checkouts * (0.65 - by_device["mobile"]["purchase"] / mob_checkouts)
print(f"Lifting mobile checkout->purchase to 65% would add about {gain:.0f} purchases "
      f"({gain / counts['purchase']:+.0%} on today's {counts['purchase']}).")
```

The funnel is computed the way product-analytics tools do it: each step must happen **after** the previous one and within 7 days of the first visit. Because some checkout-to-purchase gaps are long, the window drops a few late purchasers — a reminder that the window is a definition you must state. The device split shows the biggest gap at checkout → purchase on mobile, and the last line sizes the opportunity, which is how you prioritise funnel fixes.

## [mistakes] Common mistakes

- **Mixing users and sessions** in the same funnel.
- **No conversion window** → recent users look worse.
- **Ignoring order** (counting purchases that happened before the cart step).
- **Too many steps** or poorly tracked events.
- **Only looking at overall conversion** without segmenting.
- **Optimising a step in isolation** while hurting downstream steps (more add-to-carts, fewer purchases).
- **Treating correlation in funnels as causal** — test fixes with experiments.

## [summary] Summary
- A funnel counts how many people reach each step.
- For each step, divide by the number in the step before.
- Look first at the steps where you lose the most people.
