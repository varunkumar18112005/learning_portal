---
slug: stakeholder-communication
summary: Working effectively with stakeholders — intake and scoping requests, clarifying the decision behind the question, stakeholder mapping, setting expectations and timelines, prioritisation frameworks, status updates, presenting results to different audiences, pushing back with data, handling disagreement, and building trust over time.
difficulty: beginner
minutes: 40
prerequisites: [da-data-lakes]
visualizations: []
next: analytics-case-studies
tags: [stakeholder management, communication, requirements, prioritisation, scoping, expectations, soft skills, consulting skills]
practice:
  - q: "A VP messages: 'Can you pull the numbers on churn?' Write your reply."
    solution: "For example: 'Happy to help! To make sure I get you the right numbers: what decision or meeting is this for? Which customers (all, a segment, a plan?), which period, and do you need logo churn or revenue churn? If it's for Thursday's review, I can send monthly churn by plan for the last 12 months by Wednesday noon, and a deeper driver analysis next week if useful.'"
  - q: "You have five requests and time for two this week. How do you decide and communicate?"
    solution: "Score each by impact (decision value, revenue/risk, number of people affected), urgency (deadline), and effort. Check alignment with team goals. Do the top two; for the rest, tell requesters when you can do them or offer a quick partial answer/self-serve option; escalate to your manager if priorities conflict between senior stakeholders. Be transparent about the trade-off."
interview:
  - q: "Tell me about a time you had to push back on a stakeholder."
    a: "Use STAR: Situation (e.g. a manager wanted a dashboard showing a 30% campaign uplift), Task (provide accurate measurement), Action (I showed that the uplift came from comparing to a holiday-depressed baseline, proposed a fair comparison with a holdout region, and explained the implications respectfully with the data), Result (the corrected uplift was 8%, still positive; the team adjusted budget plans and adopted holdouts for future campaigns). Emphasise respect, evidence, alternatives and the shared goal."
  - q: "How do you handle vague requests?"
    a: "Ask about the decision behind the question, the audience, the deadline and what 'done' looks like; restate the request in my own words with definitions and scope; propose a first deliverable and timeline; and check in early with a rough version so we can adjust before I invest too much time."
quiz:
  - kind: mcq
    prompt: "The most useful first question for a vague data request is usually:"
    options: ["Which chart colour do you prefer?", "What decision will this help you make?", "Which SQL dialect should I use?", "Can I have more time?"]
    answer: 1
    explanation: "It reveals the real need and scope."
  - kind: mcq
    prompt: "A stakeholder with high influence but low interest in your project should be:"
    options: ["Ignored", "Kept satisfied with concise, relevant updates", "Sent every detail daily", "Managed closely in every meeting"]
    answer: 1
    explanation: "Power/interest grid."
  - kind: mcq
    prompt: "When an analysis will take longer than expected, you should:"
    options: ["Stay quiet and deliver late", "Tell the stakeholder early, explain why, and offer options", "Deliver incomplete results without saying so", "Cancel the request"]
    answer: 1
    explanation: "No surprises."
  - kind: mcq
    prompt: "STAR stands for:"
    options: ["Statistics, Tables, Analysis, Reports", "Situation, Task, Action, Result", "Start, Test, Adjust, Repeat", "Scope, Timeline, Assumptions, Risks"]
    answer: 1
    explanation: "A structure for behavioural answers."
---

## [overview] Analysis is a team sport

Analysts rarely work alone: requests come from product managers, marketers, finance, operations and executives, and results only matter if those people act on them. **Stakeholder communication** covers the whole lifecycle:

1. **Intake** — understand the real question and decision.
2. **Scope** — definitions, data, deliverable, timeline.
3. **Prioritise** — impact vs effort across many requests.
4. **Update** — progress, early findings, risks.
5. **Deliver** — tailored to the audience, with a recommendation.
6. **Follow up** — did it help? what's next?

## [why] Why it matters

Technical skill gets you hired; communication determines your impact and growth. Common analyst frustrations — vague requests, shifting priorities, work that gets ignored, "can you just pull this number" — are largely communication problems. Interviewers test this heavily through behavioural questions.

## [intuition] A doctor's consultation

A good doctor doesn't simply prescribe what the patient asks for ("I need antibiotics"). They ask about symptoms and goals, explain options and trade-offs in plain language, agree on a plan, and follow up. Analysts do the same with data requests: diagnose the need, then prescribe the right analysis.

## [technical] Techniques

### Intake questions
- What decision will this inform, and who makes it?
- What do you expect to find? What would change your mind?
- Deadline and the meeting/context it's for?
- Definitions (which customers, which period, which metric)?
- What format: number, table, chart, deck, dashboard?

Then **restate** the request in writing: question, definitions, scope, deliverable, date.

### Stakeholder mapping (power/interest grid)
| | Low interest | High interest |
|---|---|---|
| **High power** | keep satisfied | manage closely |
| **Low power** | monitor | keep informed |

### Prioritisation
Impact × urgency ÷ effort; alignment with team goals; quick wins; transparent backlog (a shared tracker); escalate conflicts to your manager instead of choosing silently.

### Expectation setting
Give realistic timelines with buffers; flag data limitations early; share a rough version early ("is this the direction you need?"); communicate delays as soon as you know them, with options.

### Status updates
Short and structured: done, next, blockers/risks, ETA.

### Tailoring the delivery
| Audience | Focus |
|---|---|
| Executives | answer, impact, recommendation, 1–3 charts |
| Managers | findings, drivers, actions, trade-offs |
| Technical peers | methods, assumptions, code, caveats |

### Pushing back and disagreement
Stay curious and respectful; separate the person from the problem; use evidence; offer alternatives; agree on the shared goal; escalate when needed. Never change numbers to fit a narrative.

### Building trust
Consistency, reliability (meet deadlines), honesty about uncertainty and mistakes (correct errors quickly and openly), and learning the business domain.

## [simple] A simple program to start with

Put the answer first, then the reason, then the next step.

```python
def report(answer, reason, next_step):
    print("Answer:", answer)
    print("Why:", reason)
    print("Next:", next_step)

report(
    answer="Sales fell 8% in May.",
    reason="Two shops were closed for repairs.",
    next_step="Both open again on 1 June. No action needed.",
)
```

```output
Answer: Sales fell 8% in May.
Why: Two shops were closed for repairs.
Next: Both open again on 1 June. No action needed.
```

**What it does:** A busy manager reads the first line and already knows the main thing. Leave out details about how you calculated it, unless they ask.

## [example] Worked example

Request: "Why did sales drop?" Intake reveals: the regional director needs to explain the Q2 shortfall at a board meeting on Friday. Scope: Q2 vs plan and vs Q2 last year, by region and category. Wednesday: share a draft with the main finding (two stores closed for renovation account for 60% of the gap). Friday: a one-page brief with the answer, the drivers, and what's expected for Q3.

## [python_full] Full program (longer)

```python
import pandas as pd

requests = pd.DataFrame([
    {"request": "Q2 sales shortfall drivers for board", "impact": 5, "urgency": 5, "effort_days": 2, "aligned": True},
    {"request": "New dashboard colours",                 "impact": 1, "urgency": 2, "effort_days": 1, "aligned": False},
    {"request": "Churn by plan for pricing review",      "impact": 4, "urgency": 3, "effort_days": 3, "aligned": True},
    {"request": "Ad-hoc list of top 100 customers",      "impact": 2, "urgency": 4, "effort_days": 0.5, "aligned": True},
    {"request": "Marketing attribution model",           "impact": 5, "urgency": 2, "effort_days": 15, "aligned": True},
])
requests["score"] = (requests["impact"] * requests["urgency"] / requests["effort_days"].clip(lower=0.5)
                     * requests["aligned"].map({True: 1.0, False: 0.5}))
capacity_days = 5
requests = requests.sort_values("score", ascending=False).reset_index(drop=True)
requests["cumulative_days"] = requests["effort_days"].cumsum()
requests["this_week"] = requests["cumulative_days"] <= capacity_days
print(requests[["request", "impact", "urgency", "effort_days", "score", "this_week"]].round(2).to_string(index=False))

for _, r in requests[~requests["this_week"]].iterrows():
    print(f"\nReply for '{r['request']}': not this week - estimated {r['effort_days']} days; "
          f"I'll propose a scoped first step and a date in our planning meeting.")
```

A simple, transparent score (impact × urgency ÷ effort, discounted for work that isn't aligned with team goals) turns "everything is urgent" into an explicit plan you can share. The scores are only a starting point — the real value is in being able to explain to each requester **why** their request is scheduled when it is, and offering an alternative instead of silence.

## [mistakes] Common mistakes

- **Starting work without clarifying** the decision and definitions.
- **Saying yes to everything** → missed deadlines and burnout.
- **Silent delays** and last-minute surprises.
- **One presentation style for every audience.**
- **Defensiveness** when results are challenged.
- **Bending numbers** to please stakeholders.

## [summary] Summary

- Clarify the decision behind each request; restate scope in writing.
- Map stakeholders; prioritise by impact, urgency and effort transparently.
- Set expectations, share early drafts, communicate delays with options.
- Tailor deliverables to the audience; push back respectfully with evidence.
- Reliability and honesty build long-term trust.
