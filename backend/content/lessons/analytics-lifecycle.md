---
slug: analytics-lifecycle
summary: "The six steps of every analysis, from the question to the decision."
difficulty: beginner
minutes: 35
prerequisites: [data-analyst-role]
visualizations: []
next: types-of-analytics
tags: [analytics process, crisp-dm, ask, prepare, process, analyze, share, act, workflow]
practice:
  - q: "Put these steps in order and name the lifecycle stage of each: (a) present findings to the marketing team, (b) remove duplicate customer rows, (c) agree that 'active' means 'purchased in the last 90 days', (d) compute retention by signup month, (e) export order data from the warehouse, (f) the team changes the email schedule."
    solution: "(c) Ask → (e) Prepare → (b) Process → (d) Analyse → (a) Share → (f) Act."
  - q: "You find 4% of orders have a negative amount. Which stage are you in and what do you do?"
    solution: "Process (cleaning/validation). Don't silently delete them: investigate what they are (refunds? errors?), ask the data owner, decide on a rule (e.g. treat as refunds and net them against revenue, or exclude), apply it consistently and document it in the analysis notes."
interview:
  - q: "Walk me through how you approach a new analysis request."
    a: "First I clarify the question: the decision it supports, the stakeholder, the metric definitions, scope and deadline. Then I identify and gather data sources and check their quality — row counts, missing values, duplicates, time ranges. I clean and transform the data and document every rule. I analyse with the simplest method that answers the question, segmenting and validating findings. I share results with the main answer first, supporting evidence, limitations and a recommendation, and follow up on whether it was acted on and what new questions it raised."
quiz:
  - kind: mcq
    prompt: "Which stage defines what success looks like and which decision the analysis supports?"
    options: ["Ask", "Process", "Analyse", "Share"]
    answer: 0
    explanation: "Clarity up front prevents wasted analysis."
  - kind: mcq
    prompt: "Checking row counts, duplicates and date ranges belongs mostly to:"
    options: ["Ask", "Prepare / Process", "Share", "Act"]
    answer: 1
    explanation: "Data quality checks happen before analysis."
  - kind: mcq
    prompt: "Why is the analytics process described as a cycle rather than a line?"
    options: ["Because analysts repeat the same query", "Because results usually raise new questions and decisions create new data", "Because data is stored in circles", "It isn't a cycle"]
    answer: 1
    explanation: "Each answer feeds the next question."
  - kind: mcq
    prompt: "CRISP-DM's first phase is:"
    options: ["Data preparation", "Business understanding", "Modelling", "Deployment"]
    answer: 1
    explanation: "CRISP-DM: business understanding, data understanding, data preparation, modelling, evaluation, deployment."
---

## [overview] What is the analytics lifecycle?
The **analytics lifecycle** is the list of steps you follow in every analysis:

1. **Ask:** what do we want to know?
2. **Prepare:** find the right data.
3. **Process:** fix the mistakes in the data.
4. **Analyse:** count, compare and find the answer.
5. **Share:** show the answer in a simple way.
6. **Act:** someone makes a decision.

After the last step you often have a new question, so you start again. That is why it is called a cycle.

## [why] Why follow a process?

Without a process, analysis goes wrong in predictable ways:

- You answer the **wrong question** beautifully.
- You build on **dirty data** and present numbers that don't reconcile with finance.
- You spend days exploring without converging on an answer.
- Your results are never **acted on** because they arrived late or weren't clear.

A process gives you **checkpoints**: you don't start analysing until the question is agreed, and you don't present until the data is validated. It also makes your work **reproducible** — someone else can follow your steps.

## [intuition] The process as a recipe

Think of cooking for guests:

- **Ask**: who's coming, any allergies, what's the occasion? (the requirements)
- **Prepare**: buy the ingredients and check they're fresh. (data sourcing)
- **Process**: wash, chop, measure. (cleaning)
- **Analyse**: cook — combine and transform. (analysis)
- **Share**: plate it nicely. (visualisation and storytelling)
- **Act**: guests eat, and you learn what they liked for next time. (decision and feedback)

Most failed dinners are caused by skipping the first two steps — and most failed analyses too.

## [technical] Each stage in detail
### More detail about this topic

The **analytics lifecycle** is the repeatable process analysts follow to go from a question to a decision. A popular six-step version (used in Google's data analytics curriculum) is:

1. **Ask** — define the problem, the decision and the stakeholders.
2. **Prepare** — identify and collect the right data; understand where it comes from.
3. **Process** — clean, validate and transform the data.
4. **Analyse** — explore, aggregate, compare and test to find answers.
5. **Share** — communicate results with visuals and a clear narrative.
6. **Act** — the business makes a decision; you measure the outcome.

The industry-standard **CRISP-DM** model (business understanding → data understanding → data preparation → modelling → evaluation → deployment) describes the same idea with more emphasis on modelling. Both are **cycles**: answers raise new questions.


### 1. Ask
- Who is the stakeholder and **what decision** will they make?
- What exactly is being measured? Write metric definitions ("active customer = at least one paid order in the last 90 days").
- Scope: time period, segments, geography. Deadline and required precision.
- Deliverable: a short **brief** or problem statement.

### 2. Prepare
- Find sources: warehouse tables, spreadsheets, APIs, surveys.
- Understand **provenance**: how is the data generated? What does one row represent (the **grain**)?
- Check access, privacy rules and licences.
- Deliverable: a list of sources with grain, time range and owner.

### 3. Process
- **Validate**: row counts, date ranges, duplicates, missing values, impossible values, totals vs a trusted source.
- **Clean**: fix types, standardise labels, handle missing values and outliers with documented rules.
- **Transform**: join tables, derive fields (month, margin), aggregate to the needed grain.
- Deliverable: a clean dataset and a **cleaning log**.

### 4. Analyse
- Start descriptive: totals, trends, distributions.
- Break down by segments to find where things differ.
- Use statistics where needed: confidence intervals, tests, regression.
- Validate findings: do they hold across time periods? Could a data issue explain them?

### 5. Share
- Lead with the **answer**, then evidence.
- Choose charts that make the key comparison obvious.
- State **limitations** and **confidence**.
- Deliverable: memo, slides or dashboard.

### 6. Act
- Agree the decision and how its effect will be measured.
- Follow up: did it work? What did we learn? This feeds the next **Ask**.

## [simple] A simple program to start with

Every analysis follows the same steps: ask, prepare, clean, analyse, share.

```python
question = "Which day sells the most?"               # ask
raw = ["Mon,10", "Tue,25", "Tue,25", "Wed,15"]        # prepare

clean = {}                                           # clean: no repeats
for line in raw:
    day, amount = line.split(",")
    clean[day] = int(amount)

best = max(clean, key=clean.get)                     # analyse
print(question, "->", best)                          # share
```

```output
Which day sells the most? -> Tue
```

**What it does:** "Tue" was in the data twice by mistake. The dictionary keeps it only once. Always start with the question, not with the data.

## [example] Worked example: "Why are support tickets rising?"

- **Ask**: Support lead wants to know whether to hire. Decision: hire 2 agents or fix root causes. Metric: tickets per 1,000 orders (not raw tickets — order volume grew).
- **Prepare**: ticket table (one row per ticket, with category and created date) and orders table (one row per order).
- **Process**: remove duplicate tickets created by email retries; map 40 free-text categories into 8 groups.
- **Analyse**: tickets per 1,000 orders rose from about 31 to 43; almost all the increase is in "delivery status" tickets after a carrier change.
- **Share**: "The rise is driven by delivery-status questions (about +11 per 1,000 orders) since the carrier switch. Adding tracking links to confirmation emails could remove most of these."
- **Act**: tracking links added; the analyst monitors the metric for four weeks.

The Python below walks through Process → Analyse on a small simulated ticket log.

## [python_full] Full program (longer)

```python
import pandas as pd
import numpy as np

rng = np.random.default_rng(7)
weeks = pd.date_range("2024-01-01", periods=12, freq="W-MON")
orders = pd.DataFrame({"week": weeks, "orders": np.linspace(2000, 2600, 12).round().astype(int)})

# Simulated ticket counts: delivery questions jump after the carrier change in week 7
rows = []
for i, w in enumerate(weeks):
    n_orders = orders.loc[i, "orders"]
    rates = {"delivery": 0.008 if i < 6 else 0.020, "payment": 0.010, "product": 0.013}
    for cat, rate in rates.items():
        rows += [{"week": w, "category": cat}] * int(rng.poisson(rate * n_orders))
tickets = pd.DataFrame(rows)

# PROCESS: simulate duplicated rows from email retries, then remove them
tickets["ticket_id"] = range(len(tickets))
dupes = tickets.sample(frac=0.05, random_state=1)
raw = pd.concat([tickets, dupes])
print("raw rows:", len(raw), "| after de-duplication:", raw.drop_duplicates("ticket_id").shape[0])
clean = raw.drop_duplicates("ticket_id")

# ANALYSE: normalise by volume, then break down by category
weekly = clean.groupby(["week", "category"]).size().unstack(fill_value=0)
per_1000 = weekly.div(orders.set_index("week")["orders"], axis=0) * 1000
before, after = per_1000.iloc[:6].mean(), per_1000.iloc[6:].mean()
summary = pd.DataFrame({"before": before, "after": after, "change": after - before}).round(1)
print(summary)
print("\nTotal tickets per 1,000 orders:", round(before.sum(), 1), "->", round(after.sum(), 1))
```

The output shows the total ticket rate rising sharply while the **payment** and **product** rates stay roughly flat — the increase comes almost entirely from **delivery** questions. Normalising by order volume was essential: raw ticket counts would also have risen simply because the business grew.

## [mistakes] Common mistakes

- **Skipping Ask**: jumping into SQL before agreeing what "active", "revenue" or "churn" means.
- **Not checking the grain**: joining a one-row-per-order table to a one-row-per-item table and double counting.
- **Silent cleaning**: deleting rows without recording why — nobody can reproduce or audit the result.
- **Raw counts instead of rates**: growth in volume masquerades as a problem.
- **Ending at Share**: not following up on whether the recommendation was implemented and what happened.

## [summary] Summary
- The steps are ask, prepare, process, analyse, share and act.
- Start with a clear question. Without it, the other steps do not help.
- Clean the data before you trust any number.
