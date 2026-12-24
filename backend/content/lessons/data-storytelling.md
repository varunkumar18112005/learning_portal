---
slug: data-storytelling
summary: Turning analysis into decisions — knowing the audience, the big idea, structuring with the pyramid principle (answer first), narrative arcs (context, conflict, resolution), the "so what" of every chart, writing memos and slide decks, handling uncertainty and limitations, and making a clear recommendation.
difficulty: intermediate
minutes: 45
prerequisites: [da-plotly]
visualizations: []
next: dashboard-design
tags: [data storytelling, communication, pyramid principle, big idea, executive summary, presentations, memo, recommendations]
practice:
  - q: "Write a 'big idea' sentence for this finding: churn among customers who didn't finish onboarding is 2.3× higher, and 35% of new customers don't finish it."
    solution: "For example: 'Fixing onboarding is our biggest retention lever: the 35% of new customers who don't complete it churn at 2.3× the rate of those who do, so lifting completion to 80% could cut new-customer churn by roughly 15%.' — it states the point of view, why it matters and the stakes (state the assumption behind the estimate)."
  - q: "Reorder this presentation to answer-first: (1) data sources, (2) methodology, (3) 14 charts of results, (4) conclusion: shift budget to email."
    solution: "1) Recommendation: shift 20% of paid-social budget to email (expected +X conversions). 2) Three key findings that support it, each with one chart. 3) Risks and what we'll monitor. 4) Appendix: data sources, methodology, other charts."
interview:
  - q: "How do you present findings to non-technical stakeholders?"
    a: "I start with the answer and recommendation, then give two or three supporting findings, each with one clear chart whose title states the takeaway. I tailor language to the audience (business outcomes, not methods), quantify impact, state uncertainty and limitations honestly, and end with a concrete ask or next step. Technical detail goes to an appendix for those who want it."
  - q: "How do you communicate uncertainty?"
    a: "Give ranges, not just point estimates ('a lift of 2–6%'), use plain-language confidence statements, show intervals on charts, distinguish what the data shows from assumptions, and explain what would change the conclusion. Stakeholders can handle uncertainty; they can't handle being surprised by it later."
quiz:
  - kind: mcq
    prompt: "The pyramid principle suggests:"
    options: ["Start with background and build to the answer", "Start with the answer, then supporting arguments, then details", "Only show data", "Use pyramids in charts"]
    answer: 1
    explanation: "Busy readers get the key message first."
  - kind: mcq
    prompt: "A 'so what' for a chart is:"
    options: ["Its data source", "The implication of the finding for the audience's decision", "Its colour scheme", "Its chart type"]
    answer: 1
    explanation: "Every chart should earn its place."
  - kind: mcq
    prompt: "Where should detailed methodology usually go in an executive presentation?"
    options: ["The first slide", "The appendix", "Nowhere", "In every chart title"]
    answer: 1
    explanation: "Available for questions, not blocking the message."
  - kind: mcq
    prompt: "Which is the strongest recommendation statement?"
    options: ["'The data is interesting.'", "'Sales vary by region.'", "'Move 2 reps from South to North by May; expected +36k revenue per quarter; review in 8 weeks.'", "'More analysis is needed.'"]
    answer: 2
    explanation: "Specific action, owner/timing, expected impact, follow-up."
---

## [overview] Analysis isn't done until it changes a decision

**Data storytelling** is the craft of communicating analysis so that the audience understands it, believes it and acts on it. It combines:

- **Audience** — who they are, what they care about, what they need to decide.
- **Message** — one clear "big idea".
- **Structure** — answer first, then evidence (pyramid principle).
- **Visuals** — few, clear, message-titled charts.
- **Narrative** — context, tension, resolution.
- **Call to action** — a specific recommendation.

## [why] Why it matters

Analysts often stop at "here are the numbers". But a correct analysis that isn't understood has zero impact. Decision-makers are time-poor and receive many competing messages; the analyst who explains *what it means and what to do* gets listened to, trusted and invited to the next important question.

## [intuition] A journalist, not a lab report

A scientific report goes: introduction → methods → results → conclusion. A newspaper article puts the **headline first**, then key facts, then details for those who keep reading. Executive communication works like the newspaper: if your reader stops after the first sentence, they should still have the most important message.

## [technical] Frameworks and techniques

### 1. Know the audience
- What decision are they making? What do they already know/believe?
- How technical are they? How much time do they have?
- What would make them say yes — or object?

### 2. The big idea
One sentence that states your **point of view** and **what's at stake**: *"We should fix onboarding before spending more on acquisition, because 35% of new customers never finish it and they churn at 2.3× the rate."* If you can't write it, the analysis isn't finished.

### 3. Pyramid principle (Barbara Minto)
- **Top**: the answer/recommendation.
- **Middle**: 2–4 key supporting arguments (mutually exclusive, collectively exhaustive).
- **Bottom**: data and evidence for each.

### 4. Narrative arc
- **Context**: what's normal / the goal.
- **Conflict**: what changed, the problem, the risk.
- **Resolution**: what we should do and what happens if we do.

### 5. Visuals that carry the story
- One message per chart; the title states it.
- Highlight the evidence for the message; grey context.
- Progressive reveal in presentations (build the chart step by step).
- Remove charts that don't support the story (appendix).

### 6. Formats
- **One-page memo**: headline → key findings with numbers → recommendation → risks/next steps → appendix links.
- **Slide deck**: executive-summary slide; one idea per slide with "action titles" — reading only the titles should tell the full story.
- **Dashboard**: for monitoring, not persuasion (next lesson).
- **Chat/email update**: answer in the first line, numbers in the second.

### 7. Uncertainty and limitations
Ranges and confidence statements, assumptions made explicit, what you couldn't measure, what would change the conclusion. Distinguish correlation from causation in wording ("associated with" vs "caused").

### 8. The recommendation
Specific action + owner + timing + expected impact + how you'll measure it.

## [simple] A simple program to start with

Do not only show a number. Say what happened, why, and what to do.

```python
customers = 1000
left = 80
left_after_bad_support = 60

print("Number only:", left / customers * 100, "% of the customers left")
print()
print("Story:")
print("-", left, "customers left this month.")
print("-", round(left_after_bad_support / left * 100), "% of them had a bad support call.")
print("- Improve support first.")
```

```output
Number only: 8.0 % of the customers left

Story:
- 80 customers left this month.
- 75 % of them had a bad support call.
- Improve support first.
```

**What it does:** The number makes people ask "so what?" The story gives them a reason and a next step.

## [example] Worked example: from findings to story

Findings from a churn analysis: (1) churn rose from 3.1% to 3.8% per month; (2) customers not completing onboarding churn 2.3× more; (3) 35% don't complete onboarding; (4) step 3 (connecting a bank account) is where most drop off; (5) many other small correlations.

Story:
- **Headline**: "Fixing onboarding step 3 is our biggest lever to reduce churn."
- **Context**: churn rose to 3.8% this quarter.
- **Conflict**: a third of new customers never finish onboarding; they churn at 2.3×; most stop at bank connection.
- **Resolution**: simplify step 3 and A/B test; estimated churn reduction shown with a range.
- Finding (5) goes in the appendix.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

rng = np.random.default_rng(17)
n = 40000
completed = rng.random(n) > 0.35                         # ~35% don't complete onboarding
drop_step = np.where(completed, "completed", rng.choice(["step 1", "step 2", "step 3", "step 4"], n, p=[0.15, 0.15, 0.55, 0.15]))
churn_p = np.where(completed, 0.025, 0.058)
churned = rng.random(n) < churn_p
df = pd.DataFrame({"completed": completed, "drop_step": drop_step, "churned": churned})

rates = df.groupby("completed")["churned"].mean()
ratio = rates[False] / rates[True]
not_done = 1 - df["completed"].mean()
step_share = df.loc[~df["completed"], "drop_step"].value_counts(normalize=True)

# What-if: raise completion to 80%; report a range from bootstrap resampling
def churn_if(target, sample):
    r = sample.groupby("completed")["churned"].mean()
    return target * r[True] + (1 - target) * r[False]
current = df["churned"].mean()
sims = [churn_if(0.80, df.sample(frac=1, replace=True, random_state=i)) for i in range(300)]
lo, hi = np.percentile(sims, [5, 95])

print(f"Headline: {not_done:.0%} of new customers don't finish onboarding; they churn {ratio:.1f}x as often.")
print(f"Most drop out at {step_share.index[0]} ({step_share.iloc[0]:.0%} of non-completers).")
print(f"If completion rose to 80%, monthly churn would fall from {current:.2%} to about "
      f"{np.mean(sims):.2%} (90% interval {lo:.2%}–{hi:.2%}), assuming completers' churn stays the same.")

fig, ax = plt.subplots(figsize=(7, 3.6))
labels = ["Completed onboarding", "Did not complete"]
vals = [rates[True] * 100, rates[False] * 100]
ax.barh(labels, vals, color=["#b0b7c3", "#cf222e"])
for y, v in enumerate(vals):
    ax.text(v + 0.1, y, f"{v:.1f}%", va="center")
ax.set_title(f"Customers who skip onboarding churn {ratio:.1f}x as often", loc="left", weight="bold")
ax.text(0, -0.25, "Monthly churn rate, new customers (simulated data)", transform=ax.transAxes, fontsize=9, color="#57606a")
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_xticks([])
plt.tight_layout()
plt.show()
```

Notice that each printed line is a sentence a stakeholder can repeat, with the numbers computed — not typed by hand — so they always match the data. The what-if estimate comes with a range and an explicit assumption, which is how uncertainty should be communicated. The chart's title is the message, and only the bar that matters is coloured.

## [mistakes] Common mistakes

- **Chronological storytelling** ("first I loaded the data…") instead of answer-first.
- **Data dumps** — 20 charts, no message.
- **No recommendation**, or a vague one ("consider improving onboarding").
- **Overclaiming** causation or precision; hiding limitations.
- **Jargon** (p-values, R², SHAP) for non-technical audiences without translation.
- **Different numbers in different places** — compute every quoted number from the same source.

## [summary] Summary

- Know the audience and the decision; craft a one-sentence big idea.
- Structure answer-first (pyramid principle) with a context → conflict → resolution arc.
- Every chart has a message title and one highlighted point; extra material goes in the appendix.
- Communicate uncertainty with ranges and stated assumptions.
- End with a specific, measurable recommendation.
