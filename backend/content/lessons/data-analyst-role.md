---
slug: data-analyst-role
summary: "What a data analyst does all day, and which skills you need."
difficulty: beginner
minutes: 30
prerequisites: []
visualizations: []
next: analytics-lifecycle
tags: [data analyst, career, analytics, roles, skills, sql, excel, bi]
practice:
  - q: "A product manager asks: 'Are people using the new search feature?' List three clarifying questions you would ask before touching data."
    solution: "1) What decision will this answer drive (keep, improve, remove the feature)? 2) What counts as 'using' it — one search, repeated use, a search followed by a click or purchase? 3) Over what period and for which users (all users, new users, a platform, only since launch)? Also useful: what would 'good' look like (a target or comparison), and when is the answer needed."
  - q: "Classify each task as mostly data analyst, data engineer or data scientist work: (a) building a nightly pipeline that loads orders into the warehouse, (b) explaining why churn rose last quarter, (c) training a model that predicts which customers will churn, (d) building the weekly sales dashboard."
    solution: "(a) data engineer, (b) data analyst, (c) data scientist / ML engineer, (d) data analyst (or BI developer). In smaller companies one person often does several of these."
interview:
  - q: "What does a data analyst do, and how is it different from a data scientist?"
    a: "A data analyst turns data into answers and decisions: they clarify business questions, pull and clean data (mostly with SQL and spreadsheets/Python), analyse it, build reports and dashboards, and communicate findings and recommendations. A data scientist focuses more on statistical modelling and machine learning — building predictive models, experiments at scale and algorithms. The boundary is blurry: analysts run A/B tests and regressions, and scientists do plenty of descriptive analysis. The analyst's defining skill is connecting data to business decisions clearly and correctly."
  - q: "Which skills matter most for a junior analyst?"
    a: "Strong SQL, spreadsheet fluency, a BI tool (Power BI, Tableau or Looker), basic statistics, and Python or R for heavier analysis — plus non-technical skills that often decide hiring: asking the right questions, structured problem solving, attention to data quality, and explaining results simply to non-technical people."
quiz:
  - kind: mcq
    prompt: "Which activity is most central to the data analyst role?"
    options: ["Designing database servers", "Turning business questions into data-backed answers and recommendations", "Training deep neural networks", "Writing mobile apps"]
    answer: 1
    explanation: "Analysts connect questions, data and decisions."
  - kind: mcq
    prompt: "Who typically builds and maintains the pipelines that load data into the warehouse?"
    options: ["Data engineers", "Data analysts", "UX designers", "Product managers"]
    answer: 0
    explanation: "Analysts consume those tables; analytics engineers sit between the two."
  - kind: mcq
    prompt: "Which tool is the single most commonly required skill in data analyst job postings?"
    options: ["SQL", "C++", "Kubernetes", "TensorFlow"]
    answer: 0
    explanation: "SQL appears in the large majority of analyst postings, followed by Excel and a BI tool."
  - kind: mcq
    prompt: "An analysis is finished when:"
    options: ["The query runs without errors", "A chart exists", "The finding is communicated with a clear recommendation and its limitations", "The data is loaded"]
    answer: 2
    explanation: "Insight that isn't communicated and acted on has no value."
---

## [overview] What is a data analyst?
A **data analyst** uses data to help people decide what to do.

A shop owner asks: "Why did we sell less this month?" The analyst does five things:

1. **Understands the question.** What does the owner want to decide?
2. **Gets the data**, often from a database.
3. **Cleans it**, because real data has mistakes.
4. **Looks for the answer** by counting and comparing.
5. **Explains it** in simple words and gives advice.

You do not need to be a maths expert. You need to be curious and careful.

## [why] Why the role matters

Companies collect huge amounts of data, but data on its own doesn't change anything. Someone has to:

- **Translate** vague business worries into precise, answerable questions.
- **Make numbers trustworthy** — a dashboard with a wrong definition of "active user" can mislead an entire company.
- **Find the signal** — out of hundreds of possible breakdowns, identify the two that explain what happened.
- **Influence decisions** — a clear chart and a one-line recommendation can redirect a budget.

Good analysts save money (stopping campaigns that don't work), make money (finding the customer segments worth targeting) and prevent mistakes (catching a broken checkout from a sudden conversion drop).

## [intuition] A day in the life

Imagine you are an analyst at an online shop. A typical week might include:

1. **Monday** — the weekly sales dashboard refreshes. Revenue is down 8%. You check whether it's a data issue (is yesterday's data complete?) before raising an alarm.
2. **Tuesday** — you break revenue down: traffic is flat, conversion is flat, but **average order value** fell. Digging further, a popular product went out of stock.
3. **Wednesday** — the marketing team asks whether their new email campaign worked. You compare customers who received it with a holdout group that didn't.
4. **Thursday** — you write a short memo: "The campaign lifted repeat purchases by 3.1 percentage points (95% CI 1.2–5.0); recommend rolling out to all customers."
5. **Friday** — you clean up your SQL, document metric definitions and improve a dashboard someone found confusing.

Notice that only part of the week is technical. The rest is **understanding the business** and **communicating**.

## [technical] Roles, skills and tools
### More detail about this topic

A **data analyst** helps an organisation make better decisions with data. Concretely, analysts:

- **Clarify questions** — "Why did sales drop?", "Which marketing channel works best?", "How many support staff do we need in December?"
- **Get the data** — usually with **SQL** from a database or warehouse, sometimes from spreadsheets, APIs or exports.
- **Clean and prepare it** — fix types, duplicates, missing values and inconsistent labels.
- **Analyse it** — aggregate, compare segments, look at trends, run statistical tests.
- **Communicate** — charts, dashboards, short written memos and presentations with **recommendations**.

Analysts work in almost every industry: retail, finance, healthcare, government, gaming, logistics. Job titles vary — *business analyst*, *product analyst*, *marketing analyst*, *BI analyst*, *operations analyst* — but the core loop is the same: **question → data → analysis → insight → decision**.


### How the analyst differs from neighbouring roles

| Role | Main focus | Typical output |
|---|---|---|
| **Data analyst** | Answering business questions with data | Analyses, dashboards, recommendations |
| **BI developer** | Building and maintaining reporting systems | Semantic models, governed dashboards |
| **Analytics engineer** | Clean, tested, documented data models in the warehouse | dbt models, metric definitions |
| **Data engineer** | Moving and storing data reliably at scale | Pipelines, warehouses, data platforms |
| **Data scientist** | Statistical modelling, experiments, machine learning | Models, forecasts, experiment frameworks |

In small companies one person may do all of these; in large ones they're separate teams.

### Core skills

1. **SQL** — selecting, filtering, joining, aggregating and window functions. This is the analyst's most important tool.
2. **Spreadsheets** — Excel or Google Sheets for quick analysis, pivot tables and sharing with business users.
3. **A BI tool** — Power BI, Tableau or Looker for dashboards.
4. **Statistics** — distributions, sampling, confidence intervals, hypothesis tests, regression, A/B testing.
5. **Python (or R)** — pandas for larger or repeatable analyses, automation and statistics.
6. **Visualisation and storytelling** — choosing the right chart and structuring a clear message.
7. **Business sense** — knowing the metrics that matter (revenue, margin, retention, conversion) and how the business makes money.

### Seniority

- **Junior** — executes well-defined requests accurately; learns the data and business.
- **Mid-level** — owns analyses end to end, pushes back on unclear questions, proposes analyses.
- **Senior / lead** — sets metric definitions, guides strategy, mentors, decides what is worth analysing.

## [simple] A simple program to start with

An analyst turns data into an answer that helps someone to decide.

```python
leads = {"North": 200, "South": 80}
sales_people = {"North": 2, "South": 2}

for region in leads:
    per_person = leads[region] / sales_people[region]
    print(region, "-", per_person, "leads for each person")

print("Advice: hire the next person in the North")
```

```output
North - 100.0 leads for each person
South - 40.0 leads for each person
Advice: hire the next person in the North
```

**What it does:** The question was "where do we need help?" In the North, each person has far more leads to handle. The advice is more important than the table.

## [example] Worked example: from a question to a recommendation

**Question from the head of sales**: "Which region should get the extra sales rep?"

1. **Clarify**: the goal is to maximise revenue growth next quarter; reps mostly help by following up on leads.
2. **Data**: leads, conversions and revenue by region for the last two quarters.
3. **Analysis**: compare leads per rep, conversion rate and revenue per lead.
4. **Insight**: the North has the most leads per rep and a decent conversion rate — leads there are going unworked.
5. **Recommendation**: assign the rep to the North; estimated extra revenue ≈ unworked leads × conversion rate × revenue per conversion. Re-check in 8 weeks.

The Python below performs exactly this analysis on a small dataset.

## [python_full] Full program (longer)

```python
import pandas as pd

regions = pd.DataFrame({
    "region":   ["North", "South", "East", "West"],
    "reps":     [3, 4, 3, 2],
    "leads":    [900, 800, 450, 500],
    "won":      [108, 112, 63, 55],
    "revenue":  [216000, 201600, 138600, 99000],
})

regions["leads_per_rep"] = regions["leads"] / regions["reps"]
regions["conversion_pct"] = 100 * regions["won"] / regions["leads"]
regions["revenue_per_win"] = regions["revenue"] / regions["won"]
print(regions.round(1).to_string(index=False))

# Naive scenario: an extra rep works 150 more leads, wherever we put them
extra = 150
regions["naive_extra"] = extra * regions["won"] / regions["leads"] * regions["revenue_per_win"]

# Realistic scenario: a rep can work about 200 leads per quarter, so only
# regions with UNWORKED leads gain anything from an extra rep
capacity = 200
regions["unworked"] = (regions["leads"] - regions["reps"] * capacity).clip(lower=0)
regions["real_extra"] = (regions["unworked"].clip(upper=extra)
                         * regions["won"] / regions["leads"] * regions["revenue_per_win"])
print()
print(regions[["region", "leads_per_rep", "unworked", "naive_extra", "real_extra"]].round(0).to_string(index=False))
naive = regions.loc[regions["naive_extra"].idxmax(), "region"]
best = regions.loc[regions["real_extra"].idxmax()]
print(f"\nNaive answer: {naive}.  With capacity taken into account: {best['region']} "
      f"(estimated +{best['real_extra']:,.0f} revenue per quarter).")
```

Look at how the two scenarios disagree. The **naive** calculation picks **East**, because East earns the most per lead. But East's three reps handle only 150 leads each — there are no unworked leads for a new rep to call, so the real gain there is zero. Once we add the assumption that a rep can work about 200 leads a quarter, only North (300 unworked leads) and West (100) benefit, and **North** wins with about 36,000 extra revenue per quarter.

That judgement — *is the assumption behind the calculation true for each region?* — is what separates an analysis from a calculation. A good memo states the assumption (rep capacity ≈ 200 leads per quarter), shows the estimate, and suggests checking it after eight weeks.

## [mistakes] Common mistakes for new analysts

- **Starting with data instead of the question.** Hours of exploration without knowing what decision it serves.
- **Trusting data blindly.** Always sanity-check totals, row counts and definitions before presenting.
- **Reporting numbers without context.** "Revenue was 1.2M" means nothing without a comparison (last month, target, last year).
- **Too much detail.** Stakeholders need the answer first, then the supporting evidence.
- **Confusing correlation with causation.** "Customers who use the app spend more" doesn't mean the app makes them spend more.
- **Not documenting.** Undocumented queries and definitions make results impossible to reproduce.

## [summary] Summary
- A data analyst turns a question into an answer that someone can use.
- The main tools are spreadsheets, SQL, charts and some Python.
- Clear advice is worth more than a big table of numbers.
