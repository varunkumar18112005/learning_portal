---
slug: dashboard-design
summary: Designing dashboards people actually use — purpose and audience (strategic, operational, analytical), requirements and KPI selection, information hierarchy and layout, KPI cards with context, filters and drill-downs, performance, data trust (definitions, freshness, reconciliation), accessibility, and iterating based on usage.
difficulty: intermediate
minutes: 45
prerequisites: [data-storytelling]
visualizations: []
next: bi-fundamentals
tags: [dashboard design, kpi, layout, information hierarchy, drill-down, filters, bi, user requirements, data trust]
practice:
  - q: "Write requirements questions you'd ask before building a dashboard for a customer-support manager."
    solution: "What decisions will you make with it, and how often (daily staffing, weekly reviews)? Which metrics matter (ticket volume, first-response time, resolution time, backlog, CSAT) and how exactly are they defined? What targets/SLAs exist? What breakdowns (team, channel, priority, product)? Who else will use it? What data freshness is needed? What do you use today and what's missing?"
  - q: "Classify: (a) a live warehouse operations screen; (b) a monthly board KPI pack; (c) an explorer for analysts to slice campaign data."
    solution: "(a) Operational (real-time monitoring, alerts). (b) Strategic (high-level KPIs and trends vs targets). (c) Analytical (exploration with many filters and drill-downs)."
interview:
  - q: "What makes a good dashboard?"
    a: "A clear purpose and audience; a small set of well-defined KPIs tied to decisions; context for every number (targets, prior period, trend); a layout that follows importance (summary top-left, detail below, drill-through for depth); consistent, accessible visual design; fast performance; visible definitions, data freshness and owner; and reconciled numbers people trust. Then measure usage and iterate."
  - q: "A dashboard you built isn't being used. What do you do?"
    a: "Talk to the intended users and check usage data: is it answering their actual questions, is it trusted (do numbers match other sources), is it too slow or complex, is it discoverable, does it fit their workflow (maybe they need an email alert or a weekly summary instead)? Simplify or redesign based on that, remove unused pages, and agree on an owner and a review cadence."
quiz:
  - kind: mcq
    prompt: "Which dashboard type focuses on real-time monitoring of processes?"
    options: ["Strategic", "Operational", "Analytical", "Archival"]
    answer: 1
    explanation: "Operational dashboards support day-to-day actions."
  - kind: mcq
    prompt: "In a left-to-right reading culture, the most important KPI usually goes:"
    options: ["Bottom-right", "Top-left", "In a tooltip", "In the footer"]
    answer: 1
    explanation: "Readers scan in a Z/F pattern starting top-left."
  - kind: mcq
    prompt: "Which is the best way to show detail without cluttering the main page?"
    options: ["Add 30 more visuals", "Drill-down / drill-through to a detail page", "Smaller fonts", "Remove titles"]
    answer: 1
    explanation: "Overview first, details on demand."
  - kind: mcq
    prompt: "Showing 'Data refreshed: 2024-06-03 06:00' on a dashboard helps because:"
    options: ["It looks technical", "Users know how current the numbers are and can trust them", "It improves performance", "It's required by law"]
    answer: 1
    explanation: "Stale data silently misleads."
---

## [overview] Dashboards are products

A **dashboard** is a visual display of the most important information needed to achieve one or more objectives, arranged so it can be monitored at a glance (Stephen Few's definition). Unlike a one-off analysis, it's a **product** used repeatedly — so it needs a clear purpose, users, requirements, design and maintenance.

Types:
| Type | Audience | Focus | Refresh |
|---|---|---|---|
| **Strategic** | executives | few KPIs vs targets, trends | daily–monthly |
| **Operational** | front-line managers | current status, exceptions, alerts | real-time–daily |
| **Analytical** | analysts, power users | exploration, filters, drill-downs | daily |

## [why] Why design matters

Many company dashboards are rarely opened. The usual reasons: they don't answer the user's real questions, nobody trusts the numbers, they're cluttered or slow, or nobody owns them. A well-designed dashboard saves hundreds of ad-hoc requests, aligns teams on the same numbers and surfaces problems early.

## [intuition] Overview first, zoom and filter, details on demand

Ben Shneiderman's mantra describes the ideal flow:
1. **Overview**: the top of the page tells me whether things are OK.
2. **Zoom and filter**: I narrow to my region or product.
3. **Details on demand**: I click through to the transactions behind a number.

If a user must scan 25 charts to know whether things are OK, the overview has failed.

## [technical] Designing a dashboard

### 1. Requirements
- Users, decisions, frequency, questions (write them down).
- KPIs with **definitions**, targets, owners (a KPI glossary).
- Breakdowns and filters needed; data sources; freshness; access/security (row-level security).
- Sketch a **wireframe** and review it with users before building.

### 2. KPI selection
5–8 headline KPIs; each tied to a question/decision. Balance outcome metrics (revenue) with driver metrics (traffic, conversion) and guardrails (refund rate).

### 3. Layout and hierarchy
- Top row: KPI cards (value, comparison vs target/prior period, sparkline).
- Middle: trend charts explaining the KPIs.
- Bottom: breakdowns and detail tables.
- Group related visuals; align to a grid; consistent spacing.
- One page = one purpose; use tabs/pages for different audiences or questions.

### 4. Context for every number
Comparisons (vs target, previous period, same period last year), thresholds with conditional colour (sparingly), and trend sparklines.

### 5. Interactivity
- Global filters (date, region) at the top or side, clearly showing what's selected.
- Cross-filtering between visuals; drill-down hierarchies (year → quarter → month); drill-through pages; tooltips with definitions.
- Don't make essential information depend on interaction.

### 6. Visual consistency and accessibility
Same colour = same meaning across the dashboard; consistent number formats; colour-blind-safe palettes; adequate contrast and font size; descriptive titles.

### 7. Trust
- **Definitions** visible (tooltip or glossary page).
- **Data freshness** stamp and data source.
- **Reconciliation** with finance/source systems; automated data tests.
- An **owner** and a support channel.

### 8. Performance
Aggregate tables or extracts, fewer visuals per page, efficient measures, avoid high-cardinality visuals; aim for a few seconds to load.

### 9. Iterate
Usage analytics (views, users, pages), feedback sessions, retire unused pages, version changes.

## [simple] A simple program to start with

Mark the numbers that need attention, so the reader sees them first.

```python
numbers = [
    ("Open tickets", 412, 400),        # name, value, highest allowed
    ("Hours to answer", 1.5, 2),
    ("Complaints", 3, 10),
]

for name, value, limit in numbers:
    sign = "OK " if value <= limit else "!! "
    print(sign, name, value, "(limit", str(limit) + ")")
```

```output
!!  Open tickets 412 (limit 400)
OK  Hours to answer 1.5 (limit 2)
OK  Complaints 3 (limit 10)
```

**What it does:** Only one line has `!!`, so the team knows at once where to look. Each number has a limit next to it, because a number alone does not say if it is good.

## [example] Worked example: support-team dashboard wireframe

```text
[Filters: Date range | Team | Channel]                 Data refreshed 06:00 · Definitions ⓘ
┌──────────────┬──────────────┬──────────────┬──────────────┐
│ Open backlog │ 1st response │ Resolution   │ CSAT         │
│ 412  ▼ 8%    │ 2.1h ▲ 0.4h  │ 18h  ▼ 2h    │ 4.4 ▲ 0.1    │
│ target <400  │ SLA 2h  ⚠    │ target 24h ✓ │ target 4.3 ✓ │
├──────────────┴──────────────┼──────────────┴──────────────┤
│ Tickets in vs closed (daily)│ First response by hour of   │
│ line chart, last 8 weeks    │ day (heatmap: weekday×hour) │
├─────────────────────────────┼─────────────────────────────┤
│ Backlog by team & priority  │ Top contact reasons (bar),  │
│ (bar, sorted)               │ drill-through to tickets    │
└─────────────────────────────┴─────────────────────────────┘
```

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(23)
days = pd.date_range("2024-05-01", "2024-06-30", freq="D")
daily = pd.DataFrame({
    "date": days,
    "tickets_in": rng.poisson(220, len(days)),
    "tickets_closed": rng.poisson(225, len(days)),
    "first_response_h": rng.gamma(9, 0.24, len(days)),
    "csat": np.clip(rng.normal(4.4, 0.08, len(days)), 1, 5),
})
daily["backlog"] = 600 + (daily["tickets_in"] - daily["tickets_closed"]).cumsum()

kpis = {  # name: (column, aggregation, target, direction where 'lower' means lower is better)
    "Open backlog":          ("backlog", "last", 400, "lower"),
    "First response (h)":    ("first_response_h", "mean", 2.0, "lower"),
    "CSAT":                  ("csat", "mean", 4.3, "higher"),
    "Tickets closed / day":  ("tickets_closed", "mean", 220, "higher"),
}
cur = daily[daily["date"] >= "2024-06-01"]
prev = daily[(daily["date"] >= "2024-05-01") & (daily["date"] < "2024-06-01")]

def status(value, target, direction):
    good = value <= target if direction == "lower" else value >= target
    near = abs(value - target) / target <= 0.05
    return "OK" if good else ("WATCH" if near else "ALERT")

rows = []
for name, (col, agg, target, direction) in kpis.items():
    reduce = (lambda x: x.iloc[-1]) if agg == "last" else (lambda x: x.mean())
    v, p = reduce(cur[col]), reduce(prev[col])
    rows.append({"KPI": name, "June": round(v, 2), "May": round(p, 2),
                 "change": f"{'▲' if v >= p else '▼'} {abs(v / p - 1):.1%}",
                 "target": target, "status": status(v, target, direction)})
cards = pd.DataFrame(rows)
print(cards.to_string(index=False))
print(f"\nData refreshed: {daily['date'].max():%Y-%m-%d} · Definitions: backlog = open tickets at end of period")
```

The status logic encodes a design decision every KPI card needs: **which direction is good** (lower backlog is better, higher CSAT is better) and how close to target counts as "watch". Writing it as explicit rules — not ad-hoc conditional formatting — keeps every card consistent, and the same rules can drive alert emails.

## [mistakes] Common mistakes

- **Building before understanding requirements** — "dashboard of everything".
- **Too many KPIs and visuals**; no hierarchy.
- **Numbers without context** (no target or comparison).
- **Inconsistent definitions** with other reports → mistrust.
- **Essential information hidden** behind filters or hover.
- **Slow load times.**
- **No owner, no freshness stamp, no maintenance** — dashboards rot.

## [summary] Summary

- Treat dashboards as products: purpose, users, requirements, wireframes, iteration.
- Pick a few defined KPIs tied to decisions; give each a comparison and trend.
- Layout by importance: overview top-left → trends → details; drill-through for depth.
- Consistent, accessible visuals; visible definitions and data freshness; reconciled numbers.
- Measure usage and keep improving.
