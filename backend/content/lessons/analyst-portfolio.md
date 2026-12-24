---
slug: analyst-portfolio
summary: Getting hired as a data analyst — choosing 3–5 portfolio projects that show business impact, finding realistic datasets, structuring each project (question, data, method, findings, recommendation), README and repository hygiene, publishing dashboards (Tableau Public, Power BI, Looker Studio), the resume and LinkedIn, the interview loop (SQL, Excel, stats, case, behavioural) and a learning plan.
difficulty: beginner
minutes: 40
prerequisites: [analytics-case-studies]
visualizations: []
tags: [portfolio, career, resume, github, tableau public, data analyst interview, job search, readme, projects]
practice:
  - q: "Rewrite this resume bullet: 'Made dashboards in Power BI for the sales team.'"
    solution: "For example: 'Built a Power BI sales dashboard (5 KPIs, drill-through by store) used weekly by 25 managers; replaced a 4-hour manual Excel report and surfaced underperforming stores, contributing to a 6% Q3 revenue lift in the pilot region.' — action verb, what/how, scale, outcome with numbers (only real ones)."
  - q: "Choose a portfolio of four projects that cover the core analyst skills."
    solution: "1) SQL analysis of an e-commerce database (joins, window functions, cohort retention) with a written brief. 2) An interactive dashboard (Tableau Public/Power BI) with clear KPIs and a story. 3) A Python/pandas project: cleaning messy real data + EDA + statistical test or A/B analysis. 4) A business case: RFM segmentation or funnel analysis with recommendations and estimated impact. Each with a README answering: question, data, approach, findings, recommendations, limitations."
interview:
  - q: "Walk me through a project you're proud of."
    a: "Structure it like a story: the business question and why it mattered; the data (sources, size, quality issues and how I handled them); my approach and why (e.g. cohort analysis + A/B test analysis); the key findings with numbers; the recommendation and its impact or expected impact; what I'd do differently. Keep it to 2–3 minutes and be ready for deep dives on any step."
  - q: "What does a typical data analyst interview process include?"
    a: "Recruiter screen; a technical screen (SQL live coding, sometimes Excel or Python); a take-home or case study; and a final loop with a SQL/technical round, a product/business case (metrics, diagnosis, A/B tests), a statistics round, a presentation of a take-home or past project, and behavioural interviews (stakeholders, conflict, impact) — often using STAR."
quiz:
  - kind: mcq
    prompt: "The most convincing portfolio projects:"
    options: ["Use only the Titanic and Iris datasets", "Answer a realistic business question and end with recommendations", "Show as many libraries as possible", "Have no README"]
    answer: 1
    explanation: "Employers hire for business impact."
  - kind: mcq
    prompt: "A good README for a portfolio project starts with:"
    options: ["Installation instructions only", "The question, key findings and a visual", "A list of every function", "The license"]
    answer: 1
    explanation: "Recruiters skim the top."
  - kind: mcq
    prompt: "The skill most consistently tested in data analyst technical screens is:"
    options: ["Deep learning", "SQL", "Java", "Kubernetes"]
    answer: 1
    explanation: "Practise joins, aggregation, window functions and CTEs."
  - kind: mcq
    prompt: "Resume bullets are strongest when they include:"
    options: ["Responsibilities only", "Action, method/tool and quantified outcome", "Long paragraphs", "Every tool you've heard of"]
    answer: 1
    explanation: "Show results, honestly."
---

## [overview] Proving you can do the job

Most analyst hiring managers ask one question: *can this person take a messy business question and produce a correct, useful answer?* A **portfolio** answers it with evidence. Combined with a focused resume and interview preparation, it's the most reliable way into an analyst role — especially without prior analyst experience.

A strong portfolio has **3–5 projects** that together show:
- **SQL** (joins, aggregations, window functions, CTEs)
- **Spreadsheets** (pivot tables, lookups, a clean model)
- **BI/dashboarding** (Tableau, Power BI or Looker Studio)
- **Python/pandas** (cleaning, EDA, statistics)
- **Statistics/experiments** (A/B test analysis, confidence intervals)
- **Business thinking and communication** (recommendations, written summary)

## [why] Why it matters

Certificates show you studied; projects show you can deliver. Interviewers love discussing your own projects because they reveal how you think, and a published dashboard or a GitHub README lets recruiters see your work in 60 seconds. Projects also give you concrete STAR stories for behavioural interviews.

## [intuition] A chef's tasting menu

A chef applying for a job doesn't hand over a list of knife skills — they cook a short tasting menu. Each dish shows a different skill, and together they show taste and judgment. Your portfolio is a tasting menu: a few polished, varied projects beat twenty half-finished notebooks.

## [technical] Building the portfolio

### Choosing projects
- **Domain** that matches target roles (e-commerce, fintech, healthcare, marketing, operations).
- **Realistic data**: public company-like datasets (e-commerce transactions, GA4 sample data in BigQuery, NYC taxi, city open data, Kaggle business datasets), APIs, or data you collect. Avoid over-used toy datasets as your main projects.
- **A real question**: "Which customer segments should we prioritise for retention?" — not "EDA of dataset X".

### Project structure (also the README)
1. **Title + one-line summary** with the headline result.
2. **Business question** and context.
3. **Data**: source, size, time range, cleaning steps and quality issues.
4. **Approach**: methods and why.
5. **Key findings** with 2–4 visuals.
6. **Recommendations** and estimated impact.
7. **Limitations and next steps.**
8. **How to reproduce** (folder structure, requirements, SQL scripts, notebook order).

### Repository hygiene
Clear folder names (`data/`, `sql/`, `notebooks/`, `dashboard/`), small sample data or download script, no secrets or personal data, a requirements file, readable SQL (CTEs, comments), notebooks that run top to bottom.

### Publishing
Tableau Public / Power BI (publish to web only with non-sensitive data) / Looker Studio links; GitHub profile README linking projects; optional short write-ups (blog, LinkedIn post) explaining findings.

### Resume and LinkedIn
One page; headline matching the role ("Data Analyst — SQL, Power BI, Python"); bullets with action + method + quantified outcome; a projects section with links; skills grouped (SQL, BI, Python, stats); tailor keywords to each job post honestly.

### Interview preparation
| Round | Prepare |
|---|---|
| SQL | daily practice: joins, GROUP BY/HAVING, window functions, CTEs, dates, NULLs |
| Excel | lookups, pivots, IF logic, cleaning |
| Statistics | distributions, CIs, hypothesis tests, A/B tests, pitfalls |
| Case | metric design, diagnosis, estimation, recommendations |
| Project/take-home | 2–3 minute story per project; presentation practice |
| Behavioural | 6–8 STAR stories: conflict, ambiguity, mistake, impact, prioritisation |

## [simple] A simple program to start with

A good project has a question, data, a finding and advice. Check yours.

```python
project = {
    "question": "Why do customers leave?",
    "data": "1000 customers from a shop",
    "finding": "Late deliveries cause most of it",
    "advice": "",
}

for part, text in project.items():
    print(part, "->", "done" if text else "MISSING")
```

```output
question -> done
data -> done
finding -> done
advice -> MISSING
```

**What it does:** Many beginners show charts but forget the advice. Two or three complete projects are better than ten unfinished ones.

## [example] Worked example: a 4-project portfolio

1. **E-commerce SQL deep dive** (PostgreSQL): revenue trends, cohort retention, RFM segments; written brief with 3 recommendations.
2. **Executive KPI dashboard** (Power BI): star schema, DAX YoY measures, drill-through; published with a short video walkthrough.
3. **A/B test analysis** (Python): SRM check, conversion test, CIs, segment analysis, launch recommendation.
4. **Funnel and churn case** (GA4 sample data): funnel drop-offs by device, churn drivers, estimated impact of fixes.

## [python_full] Full program (longer)

```python
import re

readme = """
# Customer retention analysis for an online retailer
Repeat customers drive 61% of revenue; improving month-1 retention by 5 pts could add ~4% annual revenue.

## Business question
Which customer segments should the CRM team prioritise to improve retention?

## Data
UCI Online Retail II (1.06M rows, 2009-2011). Removed cancellations, missing customer IDs (23%), and outliers.

## Approach
Cohort retention in SQL, RFM segmentation in pandas, Power BI dashboard.

## Key findings
![retention heatmap](images/retention.png)
1. Month-1 retention is 21%; customers retained in month 1 are 3x more likely to be active at month 6.

## Recommendations
Second-purchase campaign for new customers within 30 days; win-back for 'At risk' segment with a holdout group.

## How to reproduce
Run sql/01_clean.sql, then notebooks/01_rfm.ipynb.
"""

rubric = {
    "Headline result near the top": lambda t: bool(re.search(r"\d+%", "\n".join(t.strip().splitlines()[:3]))),
    "Business question section": lambda t: "## Business question" in t,
    "Data source and cleaning": lambda t: "## Data" in t and re.search(r"remov|clean", t, re.I) is not None,
    "Method explained": lambda t: "## Approach" in t,
    "At least one visual": lambda t: "![" in t,
    "Quantified findings": lambda t: len(re.findall(r"\d+(?:\.\d+)?(?:%|x| pts)", t)) >= 3,
    "Recommendations": lambda t: "## Recommendations" in t,
    "Limitations / next steps": lambda t: re.search(r"limitation|next step", t, re.I) is not None,
    "Reproduction steps": lambda t: "## How to reproduce" in t,
}
score = 0
for item, check in rubric.items():
    ok = check(readme)
    score += ok
    print(f"[{'x' if ok else ' '}] {item}")
print(f"\nScore: {score}/{len(rubric)}")
```

The checker flags exactly one gap in an otherwise strong README: there's no section on **limitations and next steps**. That section matters more than it looks — it shows judgment (what the data can't tell you, what you'd do with more time), which is one of the qualities hiring managers probe in interviews.

## [mistakes] Common mistakes

- **Too many shallow projects** on toy datasets.
- **No business question or recommendation** — just charts.
- **Code without a README**, or notebooks that don't run.
- **Sensitive or proprietary data** in public repos/dashboards.
- **Resume bullets listing duties** instead of results; inflated claims.
- **Neglecting SQL practice** and behavioural stories.

## [summary] Summary

- 3–5 polished, varied projects that answer realistic business questions beat many shallow ones.
- Structure each as question → data → approach → findings → recommendations → limitations → reproduce.
- Publish dashboards and clean repositories; keep data non-sensitive.
- Resume bullets: action + method + honest, quantified outcome.
- Prepare for SQL, Excel, statistics, case and behavioural rounds with practice and STAR stories.
