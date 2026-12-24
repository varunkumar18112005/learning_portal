---
slug: root-cause-analysis
summary: "A number fell. Find out why, step by step."
difficulty: intermediate
minutes: 50
prerequisites: [unit-economics]
visualizations: []
next: cohort-retention-analysis
tags: [root cause analysis, metric investigation, drill down, segmentation, mix shift, simpson's paradox, 5 whys, hypothesis tree, anomaly]
practice:
  - q: "Daily active users dropped 15% yesterday. List, in order, what you'd check."
    solution: "1) Is it real? Data pipeline delays, tracking/logging changes, app release breaking events, definition changes, bot filtering. 2) Is it normal? Day of week, holidays, seasonality, comparisons to the same day last week/year. 3) Where is it? Segment by platform, app version, country, channel, new vs returning users. 4) Why? Internal events (release, outage, pricing, marketing paused) and external (competitor, news, holiday, app-store issue). 5) Quantify each segment's contribution, confirm with the owners, and recommend action."
  - q: "Overall conversion fell from 3.0% to 2.7%, but conversion within each device type rose. How?"
    solution: "Mix shift (Simpson's paradox): the share of traffic from the lower-converting device (e.g. mobile) increased. The aggregate rate is a weighted average of segment rates; changing weights can move it opposite to every segment."
interview:
  - q: "How would you investigate a sudden drop in a key metric?"
    a: "First verify the data (pipelines, tracking changes, definitions), then put it in context (seasonality, day of week, holidays, normal variance). Decompose the metric into its components (e.g. revenue = traffic × conversion × AOV) to find which driver moved, then segment by key dimensions (platform, region, channel, product, new vs returning) to localise it, distinguishing rate changes from mix changes. Correlate with internal events (releases, campaigns, pricing, outages) and external ones (competitors, holidays). Quantify each factor's contribution, confirm with domain owners, and communicate the root cause, impact and recommended fix."
quiz:
  - kind: mcq
    prompt: "The first step when a metric suddenly changes is to:"
    options: ["Tell executives immediately that the business is failing", "Check whether the data and tracking are correct", "Run a regression", "Change the dashboard"]
    answer: 1
    explanation: "Many 'drops' are data issues."
  - kind: mcq
    prompt: "Aggregate conversion falls while every segment's conversion rises. This is:"
    options: ["Impossible", "A mix shift (Simpson's paradox)", "Always a tracking bug", "Regression to the mean"]
    answer: 1
    explanation: "Weights changed towards lower-converting segments."
  - kind: mcq
    prompt: "Comparing Monday to Sunday for a B2B product mainly risks confusing a real change with:"
    options: ["Day-of-week seasonality", "Sampling bias", "Survivorship bias", "Collider bias"]
    answer: 0
    explanation: "Compare to the same weekday last week."
  - kind: mcq
    prompt: "The 'contribution' of a segment to a total change is:"
    options: ["Its share of the total", "Its own change in absolute terms (which sums to the total change)", "Its growth rate", "Its rank"]
    answer: 1
    explanation: "Contributions add up to the total delta."
---

## [overview] "Why did the number change?"
A number suddenly falls, and everyone asks "Why?" **Root-cause analysis** is how you find the reason step by step:

1. **Is it real?** Maybe some data is missing.
2. **Is it unusual?** Maybe it falls every January.
3. **Where is it?** Split the number by device, city or product.
4. **What changed there?** Maybe a new version of the app came out that day.

Do not guess the reason first. Split the number, and the data shows you where to look.

## [why] Why a structured approach

Unstructured investigation wastes hours slicing data randomly and often ends with the first plausible story. Worse, aggregate metrics mislead: mix shifts can make a rate fall even though nothing got worse. A repeatable process gets you to the right answer fast and builds credibility.

## [intuition] A doctor's diagnosis

A doctor doesn't jump to surgery. They check the thermometer works (data validity), ask whether a temperature is unusual for this patient (context), examine systems one by one (decomposition), localise the problem (segmentation), ask what happened recently (events), then explain the diagnosis and treatment.

## [technical] The toolkit
### More detail about this topic

This is the question analysts hear most. **Root-cause analysis (RCA)** is a structured way to answer it quickly and correctly:

1. **Validate** — is the change real (data, tracking, definitions)?
2. **Contextualise** — is it unusual (seasonality, holidays, normal noise)?
3. **Decompose** — which component of the metric moved?
4. **Segment** — where is it concentrated? Rate change or mix change?
5. **Explain** — which internal/external events line up?
6. **Quantify and communicate** — contribution of each cause, confidence, action.


### 1. Validate the data
Pipeline freshness and row counts, tracking releases, definition or filter changes, bot traffic, currency/timezone issues, duplicate events. Check a source system directly.

### 2. Context
Compare with the same weekday last week, the same period last year, the forecast; look at the normal range (e.g. ±2 standard deviations or control limits). Holidays, paydays, weather, promotions.

### 3. Decompose
- Multiplicative: `Revenue = Sessions × Conversion × AOV` (log decomposition attributes changes).
- Additive: `Revenue = Σ revenue by segment`; `Active users = new + returning + resurrected`.

### 4. Segment and separate rate vs mix
For a rate like conversion, overall change = **rate effect** (segments' rates changed) + **mix effect** (segments' weights changed). Look at all key dimensions: platform, app version, browser, country, channel, campaign, product, customer type. A problem concentrated in one segment (e.g. Android app version 5.2) points to a cause.

### 5. Hypotheses
- **Hypothesis tree**: list possible causes (internal: product, pricing, marketing, operations, outages; external: competition, seasonality, macro, regulation) and test each quickly.
- **5 whys**: keep asking why to go from symptom to root cause ("Orders fell → mobile checkout errors → payment SDK update → ...").
- Event log: release notes, campaign calendar, incident reports.

### 6. Communicate
Headline (what happened, size, cause), evidence (one chart per step), confidence, impact, recommended action and owner, and what you'll monitor.

## [simple] A simple program to start with

When a number falls, split it into groups to find where it happened.

```python
last_week = {"iPhone": 100, "Android": 100, "Web": 50}
this_week = {"iPhone": 101, "Android": 60, "Web": 49}

print("All:", sum(last_week.values()), "->", sum(this_week.values()))
for device in last_week:
    print(device, this_week[device] - last_week[device])
```

```output
All: 250 -> 210
iPhone 1
Android -40
Web -1
```

**What it does:** The total fell by 40, and Android alone fell by 40. So we do not need to look everywhere; we check what changed in the Android app.

## [example] Worked example

Weekly orders −8%. Data validated. Same week last year was flat, so not seasonal. Decomposition: sessions +2%, conversion −10%, AOV flat. Segmentation: conversion fell only on Android (−35%) and only on app version 7.4, released Tuesday. Event: a payment SDK update in 7.4. Fix: hotfix and rollback; estimated lost orders 1,900.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

segments = pd.DataFrame({
    "device":   ["desktop", "mobile_web", "ios_app", "android_app"],
    "sess_w1":  [40_000, 50_000, 30_000, 30_000],
    "conv_w1":  [0.045, 0.020, 0.040, 0.038],
    "sess_w2":  [39_000, 56_000, 30_500, 30_800],
    "conv_w2":  [0.046, 0.021, 0.041, 0.024],      # android app broke after a release
})
for w in ["w1", "w2"]:
    segments[f"orders_{w}"] = segments[f"sess_{w}"] * segments[f"conv_{w}"]

tot = {w: (segments[f"orders_{w}"].sum(), segments[f"sess_{w}"].sum()) for w in ["w1", "w2"]}
c1, c2 = tot["w1"][0] / tot["w1"][1], tot["w2"][0] / tot["w2"][1]
print(f"Orders {tot['w1'][0]:,.0f} -> {tot['w2'][0]:,.0f} ({tot['w2'][0] / tot['w1'][0] - 1:+.1%}); "
      f"sessions {tot['w2'][1] / tot['w1'][1] - 1:+.1%}; conversion {c1:.3%} -> {c2:.3%}")

# Each segment's contribution to the change in orders (contributions sum to the total change)
segments["delta_orders"] = segments["orders_w2"] - segments["orders_w1"]
print("\nContribution to order change by device:")
print(segments.set_index("device")["delta_orders"].round(0).sort_values().to_string())

# Rate vs mix decomposition of the change in overall conversion
w1 = segments["sess_w1"] / segments["sess_w1"].sum()
w2 = segments["sess_w2"] / segments["sess_w2"].sum()
rate_effect = (w2 * (segments["conv_w2"] - segments["conv_w1"])).sum()
mix_effect = ((w2 - w1) * segments["conv_w1"]).sum()
print(f"\nConversion change {100 * (c2 - c1):+.3f} pts = rate effect {100 * rate_effect:+.3f} pts "
      f"+ mix effect {100 * mix_effect:+.3f} pts")
print("Rate effect by device (pts):", (100 * w2 * (segments["conv_w2"] - segments["conv_w1"])).round(3).set_axis(segments["device"]).to_dict())

# Is the android drop outside normal variation? Compare with 8 previous weeks
history = np.array([0.0381, 0.0374, 0.0389, 0.0377, 0.0385, 0.0379, 0.0372, 0.0383])
z = (0.024 - history.mean()) / history.std(ddof=1)
print(f"\nAndroid conversion z-score vs last 8 weeks: {z:.1f} (normal range about ±2)")
```

The output localises the problem: almost all of the lost orders come from the Android app, and the rate-vs-mix split shows the aggregate conversion drop is mostly a **rate** effect from one segment, slightly worsened by more traffic shifting to low-converting mobile web (mix effect). The z-score confirms the Android drop is far outside normal weekly variation — time to look at what changed in the Android release.

## [mistakes] Common mistakes

- **Skipping data validation** and explaining a tracking bug.
- **Wrong comparison period** (ignoring day-of-week or holidays).
- **Random slicing** without a decomposition or hypotheses.
- **Missing mix effects** — blaming a rate change on product when traffic mix changed.
- **Stopping at the first plausible story** without checking alternatives.
- **Not quantifying** each cause's contribution.

## [summary] Summary
- First check that the data is right.
- Split the number into groups to find where it changed.
- Then ask what happened at that place and time.
