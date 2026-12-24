---
slug: bi-fundamentals
summary: "How companies turn their data into reports that everyone can open."
difficulty: beginner
minutes: 40
prerequisites: [dashboard-design]
visualizations: []
next: power-bi
tags: [business intelligence, bi, semantic layer, data warehouse, power bi, tableau, looker, directquery, row-level security, self-service bi]
practice:
  - q: "Two dashboards show different 'revenue' for the same month. List likely causes and the BI fix."
    solution: "Different definitions (gross vs net of refunds, tax, shipping), different date fields (order vs payment date), different filters (test orders, currencies), different refresh times, or different source tables. Fix: a governed semantic layer with one certified Revenue measure, documented definition and owner, reused by every report; reconcile with finance."
  - q: "When would you choose DirectQuery/live connection over import mode?"
    solution: "When data must be near real-time, is too large to import, or must stay in the source for governance/security. Trade-offs: slower visuals (every interaction queries the source), load on the source system, and some modelling/DAX limitations. Import is faster and more flexible for most analytics with scheduled refresh."
interview:
  - q: "What is a semantic layer and why does it matter?"
    a: "It's a business-friendly model between the raw data and reports: tables and relationships, measure definitions (Revenue, Active Customers), hierarchies, formatting and security. It makes metrics consistent across all reports and tools, lets business users self-serve without writing SQL, and centralises logic so a definition change happens once. Examples: Power BI semantic models, Looker's LookML, Tableau published data sources, dbt's semantic layer."
  - q: "What is row-level security?"
    a: "Rules that filter the data a user can see based on who they are — e.g. a regional manager sees only their region's rows — applied in the model so every report respects it. Usually implemented with a security table mapping users to allowed values and a filter role (Power BI RLS, Tableau user filters)."
quiz:
  - kind: mcq
    prompt: "The layer that defines measures like 'Revenue' consistently for all reports is the:"
    options: ["Source system", "Semantic layer / model", "Visual layer", "Browser"]
    answer: 1
    explanation: "One definition, reused everywhere."
  - kind: mcq
    prompt: "Import mode in Power BI means:"
    options: ["Data is queried live on every click", "Data is loaded into the model's in-memory engine and refreshed on a schedule", "Data is printed", "Only Excel files can be used"]
    answer: 1
    explanation: "Fast interactions; freshness depends on refresh."
  - kind: mcq
    prompt: "Self-service BI means:"
    options: ["Users build their own analyses on governed data", "IT builds every report", "No data governance", "Only executives use BI"]
    answer: 0
    explanation: "Ideally on certified datasets, with governance."
  - kind: mcq
    prompt: "Which tool's modelling language is LookML?"
    options: ["Power BI", "Tableau", "Looker", "Excel"]
    answer: 2
    explanation: "Looker defines its semantic layer in LookML."
---

## [overview] What is business intelligence?
**BI** means **business intelligence**. BI tools turn a company's data into reports that everyone can open. Power BI and Tableau are two well-known ones.

The data goes through four steps:

1. It starts in many places, such as the shop system and the website.
2. It is cleaned and put in one place, called a **data warehouse**.
3. The company agrees on the rules, such as what "revenue" means.
4. Reports show the numbers.

Step 3 is important. Without it, two teams show two different numbers for the same thing.

## [why] Why analysts need to understand the whole stack

Most analyst roles include BI work — building or maintaining dashboards, defining metrics, answering "why doesn't this number match?". Understanding the pipeline lets you:
- find where a number went wrong (source, transformation, model, or visual),
- design models that make reports fast and correct,
- choose connection modes and refresh schedules sensibly,
- build consistent, governed metrics rather than one-off calculations.

## [intuition] A restaurant

- **Sources** are farms and suppliers.
- **ETL/ELT** is delivery and prep — washing, cutting, portioning.
- **Warehouse** is the organised pantry and fridge.
- **Semantic layer** is the set of standard recipes: everyone makes "Revenue" the same way.
- **Reports/dashboards** are the dishes served to customers.

If every chef improvised their own recipe for the same dish, customers would get inconsistent food — just like conflicting dashboards.

## [technical] Key concepts
### More detail about this topic

**Business intelligence (BI)** is the set of processes and tools that turn raw data into reports and dashboards people use to run the business. The typical architecture:

```text
Sources (ERP, CRM, web, files)
   → Ingestion (ETL / ELT)
   → Data warehouse / lakehouse (cleaned, modelled tables: facts & dimensions)
   → Semantic layer (relationships, measures, hierarchies, security)
   → Reports, dashboards, alerts, self-service exploration
```

Popular BI platforms: **Power BI** (Microsoft), **Tableau** (Salesforce), **Looker** (Google), plus Qlik, Looker Studio, Metabase, Superset.


### ETL vs ELT
- **ETL**: transform before loading into the warehouse (traditional).
- **ELT**: load raw data first, transform inside the warehouse with SQL (modern cloud warehouses, dbt).

### Data models for BI
Star schemas (facts + dimensions), a proper date table, one-to-many relationships, measures defined centrally. (See the Dimensional modelling lesson.)

### Semantic layer
- Tables, relationships and hierarchies (Year → Quarter → Month; Category → Product).
- **Measures** with definitions and formats.
- Friendly names, descriptions, hidden technical columns.
- **Certified/promoted datasets** that many reports reuse.

### Connection modes
| Mode | How it works | Pros | Cons |
|---|---|---|---|
| **Import / extract** | data copied into the BI engine (in-memory, columnar) | fast, full modelling features | scheduled refresh, size limits |
| **DirectQuery / live** | queries the source on each interaction | fresh data, no copy | slower, load on source, feature limits |
| **Composite / hybrid** | mix: aggregates imported, detail live | balance | complexity |

### Refresh
Scheduled refresh (e.g. hourly/daily), incremental refresh for large facts, gateways for on-premises data, failure alerts. Always show the refresh time.

### Security and governance
- **Row-level security** (users see only their rows) and object-level security.
- Workspaces, roles, sharing permissions; sensitivity labels.
- Lineage and impact analysis; endorsement (certified datasets).

### Self-service vs governed BI
Self-service gives speed and flexibility; governance gives consistency and trust. Healthy setups combine **governed core datasets** with self-service reports on top.

### Tool landscape
| Tool | Strengths | Modelling/calc language |
|---|---|---|
| Power BI | Microsoft ecosystem, strong modelling, low cost | Power Query (M), DAX |
| Tableau | visual exploration, design flexibility | calculated fields, LOD expressions |
| Looker | governed semantic layer in code, Git | LookML |
| Looker Studio | free, Google ecosystem | simple calculated fields |

## [simple] A simple program to start with

Two teams have two different numbers, because they use two different rules.

```python
orders = [
    {"amount": 100, "refunded": False},
    {"amount": 50, "refunded": True},
]

sales_team = sum(o["amount"] for o in orders)
finance_team = sum(o["amount"] for o in orders if not o["refunded"])

print("Sales team says:", sales_team)
print("Finance team says:", finance_team)
```

```output
Sales team says: 150
Finance team says: 100
```

**What it does:** Both calculated correctly, but only finance leaves out refunds. A BI tool keeps **one** agreed rule for "revenue", and every report uses it.

## [example] Worked example: tracing a mismatch

Finance reports March revenue of 1.20M; the sales dashboard says 1.26M. Tracing:
1. **Visual**: the dashboard filter includes all order statuses.
2. **Measure**: sales' Revenue sums `gross_amount`; finance uses net of refunds.
3. **Date**: sales uses order date; finance uses invoice date.
Fix: a certified `Net Revenue` measure (by invoice date) in the shared model, used by both; the old measure renamed `Gross Order Value`.

The code reproduces the mismatch with three "definitions" of revenue.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(31)
n = 4000
orders = pd.DataFrame({
    "order_date": pd.Timestamp("2024-02-20") + pd.to_timedelta(rng.integers(0, 45, n), unit="D"),
    "gross_amount": rng.gamma(2, 150, n).round(2),
    "status": rng.choice(["paid", "refunded", "cancelled"], n, p=[0.9, 0.06, 0.04]),
    "test_order": rng.random(n) < 0.01,
})
orders["invoice_date"] = orders["order_date"] + pd.to_timedelta(rng.integers(0, 6, n), unit="D")
orders["refund_amount"] = np.where(orders["status"] == "refunded", orders["gross_amount"], 0.0)

def revenue(df, date_col, net, exclude):
    m = df[date_col].dt.strftime("%Y-%m") == "2024-03"
    d = df[m]
    if exclude:
        d = d[(d["status"] != "cancelled") & (~d["test_order"])]
    return (d["gross_amount"] - (d["refund_amount"] if net else 0)).sum()

defs = {
    "Sales dashboard (order date, gross, all statuses)": revenue(orders, "order_date", net=False, exclude=False),
    "Ops report (order date, gross, excl. cancelled/test)": revenue(orders, "order_date", net=False, exclude=True),
    "Finance (invoice date, net of refunds, excl. cancelled/test)": revenue(orders, "invoice_date", net=True, exclude=True),
}
for name, value in defs.items():
    print(f"{name:<62} {value:>12,.0f}")
spread = max(defs.values()) / min(defs.values()) - 1
print(f"\nSame data, three 'March revenue' figures - the highest is {spread:.1%} above the lowest.")
```

Nothing is "wrong" in any single number — they follow different definitions. The gap is why BI teams centralise metric definitions in a semantic layer and label them precisely ("Net revenue by invoice date") instead of just "Revenue".

## [mistakes] Common mistakes

- **Every report defining its own measures** → conflicting numbers.
- **Building on raw source tables** instead of modelled ones.
- **Ignoring refresh** (stale data without a timestamp).
- **DirectQuery by default** → slow dashboards; or import when real-time was required.
- **No security model** — everyone sees everything, or security re-implemented per report.
- **Uncontrolled self-service sprawl** — hundreds of near-duplicate reports.

## [summary] Summary
- BI brings a company's data together and shows it in reports.
- Agree on one rule for each important number.
- The tools have different names for things, but the ideas are the same.
