---
slug: power-bi
summary: Building reports in Power BI end to end — the Desktop workflow (Get data → Power Query → model → measures → visuals), the model view and relationships, the date table, core visuals, slicers and interactions, drill-down and drill-through, bookmarks, publishing to the Power BI service, workspaces, apps, refresh and row-level security.
difficulty: intermediate
minutes: 50
prerequisites: [bi-fundamentals]
visualizations: []
next: power-query
tags: [power bi, power bi desktop, power bi service, data model, relationships, visuals, slicers, drill-through, bookmarks, rls, refresh]
practice:
  - q: "Describe the steps to build a sales report in Power BI Desktop from three CSVs (sales, products, stores)."
    solution: "1) Get Data → Text/CSV for each file; Transform Data to clean types and names in Power Query. 2) Create a Date table (CALENDAR or Power Query) and mark it as date table. 3) Model view: relationships Products[ProductID] 1→* Sales[ProductID], Stores 1→* Sales, Date 1→* Sales[OrderDate], single direction. 4) Measures: Revenue = SUM(Sales[Amount]), Margin %, YoY. 5) Report: KPI cards, line chart by Date, bar by Store, slicers; set interactions; add a drill-through page. 6) Publish to a workspace, set scheduled refresh (gateway if needed), share via an app."
  - q: "A slicer on Product[Category] doesn't filter a visual based on Stores. Why?"
    solution: "Filters flow along relationships from the one side to the many side. Category filters Sales (via Products → Sales), but Stores is on the 'one' side of Stores → Sales, so it isn't filtered by Sales unless the relationship is bidirectional. Usually that's correct: visuals should use measures from Sales (e.g. Revenue by Store), which are filtered properly. Avoid bidirectional filters unless needed."
interview:
  - q: "What are the main components of Power BI?"
    a: "Power BI Desktop (authoring: Power Query for data prep, the model view for relationships, DAX for measures, the report canvas for visuals), the Power BI service (cloud: workspaces, publishing, sharing via apps, scheduled refresh, dashboards, row-level security, usage metrics), the on-premises data gateway for refreshing local sources, and mobile apps. Semantic models (datasets) can be shared and reused by many reports."
  - q: "What's the difference between drill-down and drill-through in Power BI?"
    a: "Drill-down navigates a hierarchy inside the same visual (Year → Quarter → Month, or Category → Product). Drill-through jumps to a separate detail page filtered by the selected item — e.g. right-click a store and drill through to a 'Store details' page showing only that store."
quiz:
  - kind: mcq
    prompt: "In Power BI, data cleaning and shaping before loading is done in:"
    options: ["DAX", "Power Query Editor", "The report canvas", "The service only"]
    answer: 1
    explanation: "Power Query (M language) handles ETL steps."
  - kind: mcq
    prompt: "The recommended relationship type between a dimension and a fact table is:"
    options: ["Many-to-many, bidirectional", "One-to-many, single direction (dimension filters fact)", "No relationship", "One-to-one"]
    answer: 1
    explanation: "Star schema with single-direction filters is simplest and fastest."
  - kind: mcq
    prompt: "To share a set of reports with many business users in a controlled way, you publish a:"
    options: ["PBIX by email", "Power BI app from a workspace", "Screenshot", "CSV export"]
    answer: 1
    explanation: "Apps package reports/dashboards for consumers."
  - kind: mcq
    prompt: "Bookmarks in Power BI are used to:"
    options: ["Store passwords", "Save a report state (filters, visibility) for storytelling or toggles", "Refresh data", "Create measures"]
    answer: 1
    explanation: "Combine with buttons for guided navigation."
---

## [overview] Power BI in one picture

**Power BI** is Microsoft's BI platform and one of the most requested tools in analyst job postings. The workflow:

```text
Power BI Desktop (free, Windows)
  1. Get data        → files, databases, cloud services, APIs
  2. Power Query     → clean & shape (M language)
  3. Model view      → relationships, date table, hierarchies
  4. DAX             → measures and calculated columns
  5. Report view     → visuals, slicers, pages, interactions
        │ Publish
Power BI service (cloud)
  6. Workspaces, apps, sharing, scheduled refresh, RLS, usage metrics
```

## [why] Why learn Power BI

- Widely used in organisations that run on Microsoft 365, Excel and Azure.
- One tool covers data prep, modelling, calculations, visuals and distribution.
- Skills transfer: Power Query is also in Excel; DAX concepts (filter context) mirror SQL and other BI tools.

## [intuition] Three views, three jobs

Power BI Desktop has three main views:
- **Report** — the canvas where you place visuals (what users see).
- **Data/Table** — inspect loaded tables.
- **Model** — the diagram of tables and relationships (the "engine").

Most beginners spend all their time in Report view. Experienced developers spend much of it in Power Query and the Model view — because a good model makes every visual simple, while a messy model makes every measure a fight.

## [technical] Building blocks

### Getting data
Hundreds of connectors: Excel, CSV, SQL Server, PostgreSQL, Snowflake, BigQuery, SharePoint, web APIs. Choose **Import** (default) or **DirectQuery**.

### Power Query
Each transformation is a recorded step (next lesson): remove columns, change types, split, merge, append, unpivot, group.

### Model
- Star schema: fact tables (Sales) and dimension tables (Product, Store, Customer, **Date**).
- **Relationships**: one-to-many, single cross-filter direction (dimension → fact). Avoid many-to-many and bidirectional unless necessary.
- **Date table**: continuous dates covering the data range, marked as date table — required for time intelligence.
- Hide technical columns (keys), set data categories (country, city for maps), formats and sort-by columns (month name sorted by month number).

### DAX measures
`Revenue = SUM(Sales[Amount])`, `Margin % = DIVIDE([Profit], [Revenue])`, `Revenue LY = CALCULATE([Revenue], SAMEPERIODLASTYEAR('Date'[Date]))`. Store measures in a dedicated measures table. (Covered in the DAX lesson.)

### Visuals
Card / multi-row card / KPI, line and column charts, bar charts, matrix (pivot table), table, scatter, map/filled map, decomposition tree, key influencers, gauge (sparingly).
- **Slicers** filter the page; **sync slicers** across pages.
- **Edit interactions**: choose whether selecting a bar filters, highlights or ignores other visuals.
- **Drill-down** on hierarchies; **drill-through** pages with a drill-through field; **tooltips** pages.
- **Conditional formatting** (background, data bars, icons) driven by rules or measures.
- **Bookmarks + buttons** for guided stories and toggles.
- **Field parameters** to let users switch the measure or dimension shown.

### Power BI service
- Publish to a **workspace** (collaboration area); distribute via an **app**.
- **Scheduled refresh** (gateway for on-premises sources), incremental refresh.
- **Row-level security**: define roles with DAX filters (e.g. `[Region] = LOOKUPVALUE(Security[Region], Security[Email], USERPRINCIPALNAME())`) in Desktop; assign users in the service; test with "View as".
- Dashboards (pinned tiles), subscriptions, alerts, usage metrics, lineage view, endorsement.

### Performance
Performance Analyzer, fewer visuals per page, measures over calculated columns, reduce cardinality (split datetime into date and time), remove unused columns.

## [simple] A simple program to start with

A measure is a formula that is calculated again whenever you click a filter.

```python
sales = [("North", 100), ("South", 50), ("North", 200)]

def revenue(region=None):
    return sum(amount for r, amount in sales if region is None or r == region)

print("No filter:", revenue())
print("Click on North:", revenue("North"))
print("Click on South:", revenue("South"))
```

```output
No filter: 350
Click on North: 300
Click on South: 50
```

**What it does:** There is only one formula, but the answer changes with the filter. In Power BI you write `Revenue = SUM(Sales[Amount])`, and clicking a chart sets the filter.

## [example] Worked example: a regional sales report

1. Tables: Sales (fact), Product, Store, Date.
2. Relationships: Product → Sales, Store → Sales, Date → Sales.
3. Measures: Revenue, Orders, AOV, Revenue LY, YoY %.
4. Page 1: KPI cards (Revenue, YoY %, AOV), monthly line chart (Revenue vs LY), bar by region, slicer for Category.
5. Page 2 (drill-through on Store): store KPIs, top products table.
6. RLS: regional managers see their region only.

## [python] Measures and the data model

### In Power BI: your first measures

After loading a `Sales` table, choose **Home → New measure** and enter these one at a time:

```text
Revenue       = SUM ( Sales[Amount] )
Orders        = DISTINCTCOUNT ( Sales[OrderID] )
Average order = DIVIDE ( [Revenue], [Orders] )
Share         = DIVIDE ( [Revenue], CALCULATE ( [Revenue], ALL ( 'Product' ) ) )
```

Then build a small report:

1. Drag `Product[Category]` and `[Revenue]` into a **bar chart**.
2. Add `[Average order]` as a **card**.
3. Add `Store[Region]` as a **slicer** and click a region. Every number on the page follows.

## [python_full] The same idea in Python

Below is what the data model does with filters, shown in pandas so you can run it in the browser.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
product = pd.DataFrame({"product_id": [1, 2, 3, 4], "category": ["Coffee", "Coffee", "Bakery", "Bakery"]})
store = pd.DataFrame({"store_id": [10, 11, 12], "region": ["North", "North", "South"]})
n = 3000
sales = pd.DataFrame({
    "date": pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D"),
    "product_id": rng.integers(1, 5, n), "store_id": rng.integers(10, 13, n),
    "amount": rng.gamma(2, 4, n).round(2),
})
date = pd.DataFrame({"date": pd.date_range("2023-01-01", "2024-12-31")})      # continuous date table
date["year"], date["month"] = date["date"].dt.year, date["date"].dt.month

# Relationships: dimensions filter the fact table (one -> many)
def revenue(filters=None):
    f = sales.merge(product, on="product_id").merge(store, on="store_id").merge(date, on="date")
    for col, val in (filters or {}).items():
        f = f[f[col] == val]
    return f["amount"].sum()

# A matrix visual = the measure evaluated once per cell, each with its own filters
cells = []
for region in ["North", "South"]:
    for year in [2023, 2024]:
        cells.append({"region": region, "year": year, "Revenue": revenue({"region": region, "year": year})})
matrix = pd.DataFrame(cells).pivot(index="region", columns="year", values="Revenue")
matrix["YoY %"] = (100 * (matrix[2024] / matrix[2023] - 1)).round(1)
print(matrix.round(0))

# A slicer adds a filter to every cell
print("\nWith slicer Category = Bakery:")
print({(r, y): round(revenue({"region": r, "year": y, "category": "Bakery"})) for r in ["North", "South"] for y in [2023, 2024]})

# Row-level security: a North manager's view is the same model with a permanent filter
rls = {"north.manager": "North", "south.manager": "South"}
user = "south.manager"
print(f"\nRLS for {user}: total revenue visible = {revenue({'region': rls[user]}):,.0f} "
      f"(company total {revenue():,.0f})")
```

This mimics what Power BI does for every visual: each cell of a matrix evaluates the same measure under a different **filter context** (region and year), slicers add filters to every cell, and row-level security is just another filter applied before everything else. Understanding this makes DAX far easier.

## [mistakes] Common mistakes

- **No proper date table** → broken time intelligence.
- **Flat single-table models** or many bidirectional relationships → ambiguous filters, slow reports.
- **Calculated columns where measures belong** → wrong totals, bigger models.
- **Too many visuals per page** → slow and cluttered.
- **Implicit measures** (dragging a column and summing) instead of explicit, named measures.
- **Sharing PBIX files by email** instead of workspaces/apps; no refresh schedule.
- **Testing RLS** only as the author (who sees everything).

## [summary] Summary

- Power BI workflow: Get data → Power Query → model (star schema, date table) → DAX measures → visuals → publish.
- Relationships propagate filters from dimensions to facts; keep them one-to-many and single-direction.
- Visuals evaluate measures per filter context; slicers, interactions, drill-down/through and bookmarks add interactivity.
- The service handles sharing (apps), refresh, RLS and governance.
