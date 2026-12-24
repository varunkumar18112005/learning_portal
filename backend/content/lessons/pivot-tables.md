---
slug: pivot-tables
summary: Pivot tables from first principles — rows, columns, values and filters; sum vs count vs average; "show values as" (% of total, % of row, running total, difference from); grouping dates and numbers; calculated fields; slicers; and how pivots map to GROUP BY in SQL and pandas.
difficulty: beginner
minutes: 45
prerequisites: [lookup-functions]
visualizations: []
next: spreadsheet-data-cleaning
tags: [pivot table, excel, google sheets, group by, slicers, calculated field, percent of total, aggregation]
practice:
  - q: "Using an Orders table (Date, Region, Category, Revenue, OrderID), describe the pivot that shows revenue by region (rows) and category (columns) for 2024 only, as a percentage of each region's total."
    solution: "Rows: Region. Columns: Category. Values: Sum of Revenue, Show Values As → % of Row Total. Filter: Date grouped by Years = 2024 (or a Year slicer/timeline). Each row sums to 100%."
  - q: "You add Revenue to Values and Excel shows 'Count of Revenue'. Why, and how do you fix it?"
    solution: "Excel chooses Count when the column contains any text or blank cells (often numbers stored as text or 'n/a'). Clean the column so it's numeric, refresh, and change Value Field Settings to Sum."
  - q: "Why is 'Average of Margin %' usually the wrong way to get a pivot's overall margin?"
    solution: "Averaging row-level percentages weights every order equally regardless of size. The correct margin is Sum of Profit / Sum of Revenue — build it as a calculated field or compute it outside the pivot from the summed columns."
interview:
  - q: "What is a pivot table and how does it relate to SQL?"
    a: "A pivot table summarises a tidy table by grouping rows by one or more fields and aggregating values (sum, count, average…), optionally spreading a field across columns and filtering. It's equivalent to SQL GROUP BY with aggregate functions (plus a CASE-based pivot for columns), or pandas pivot_table. The pivot doesn't change the source data and updates on refresh."
  - q: "What are common pivot-table pitfalls?"
    a: "Not refreshing after data changes; source ranges that don't include new rows (use Tables); counting instead of summing because of text in numeric columns; averaging ratios instead of computing a ratio of sums; distinct counts that need the Data Model ('Distinct Count'); and blank or inconsistent category labels that split groups."
quiz:
  - kind: mcq
    prompt: "A pivot table is most similar to which SQL construct?"
    options: ["JOIN", "GROUP BY with aggregates", "WHERE only", "INSERT"]
    answer: 1
    explanation: "Rows/columns are grouping keys; values are aggregates."
  - kind: mcq
    prompt: "To show each category's share of the grand total you use:"
    options: ["Count", "Show Values As → % of Grand Total", "A slicer", "Group by months"]
    answer: 1
    explanation: "'Show values as' changes how aggregated numbers are displayed."
  - kind: mcq
    prompt: "New rows were added to the source data but the pivot didn't change. The most likely cause:"
    options: ["Pivots can't use new data", "The pivot wasn't refreshed (or its range doesn't include the rows)", "The file is too large", "Slicers block updates"]
    answer: 1
    explanation: "Refresh, and base pivots on Tables."
  - kind: mcq
    prompt: "Counting unique customers per region needs:"
    options: ["Count", "Distinct Count (Data Model) or a helper column", "Sum", "Max"]
    answer: 1
    explanation: "Plain Count counts rows, not unique customers."
---

## [overview] What is a pivot table?

A **pivot table** summarises a table of records by **grouping** and **aggregating**, interactively. You drag fields into four areas:

| Area | Role | SQL equivalent |
|---|---|---|
| **Rows** | group by these values (down the side) | `GROUP BY` |
| **Columns** | group by these values (across the top) | pivot / `CASE` columns |
| **Values** | aggregate these fields (sum, count, average…) | `SUM()`, `COUNT()` |
| **Filters / slicers** | restrict which records are included | `WHERE` |

Pivot tables exist in Excel, Google Sheets, LibreOffice and — under other names — in every BI tool (Power BI matrix, Tableau crosstab) and in pandas (`pivot_table`).

## [why] Why pivots are an analyst superpower

- **Speed**: summarise 100,000 rows by region and month in seconds, no formulas.
- **Exploration**: drag fields around to look at the data from many angles quickly.
- **Accuracy**: aggregation is done by the tool, not by hand-written ranges.
- **Interactivity**: slicers let stakeholders filter results themselves.

For ad-hoc questions on spreadsheet-sized data, a pivot table is often the fastest route from question to answer.

## [intuition] Sorting receipts into piles

Imagine a box of receipts. To find "revenue by region and category", you sort receipts into piles by region, then each pile into sub-piles by category, and add up each sub-pile. That is exactly a pivot: **split → aggregate → arrange in a grid**. The pivot never alters the receipts — it just summarises them, and re-summarises when you ask a different question.

## [technical] Building and configuring pivots

### Prerequisites
- **Tidy source data**: one header row, one row per record, no blanks or totals.
- Convert to an **Excel Table** (`Ctrl+T`) so the pivot includes new rows after **Refresh** (`Alt+F5` / Data → Refresh All).

### Value field settings
- **Summarise by**: Sum, Count, Average, Max, Min, StdDev, **Distinct Count** (requires "Add this data to the Data Model").
- **Show values as**: % of Grand Total, % of Column/Row Total, % of Parent, **Difference From** (e.g. previous month), **% Difference From**, **Running Total In**, **Rank**.

### Grouping
- **Dates**: group by Years, Quarters, Months, Days (right-click → Group).
- **Numbers**: bins (e.g. order amount 0–100, 100–200…).
- **Manual groups**: select items → Group (e.g. combine small countries into "Other").

### Calculated fields
Formulas on **summed** fields: `Margin % = Profit / Revenue` computed after aggregation — the correct way to get ratios. (Excel: PivotTable Analyze → Fields, Items & Sets → Calculated Field.)

### Slicers and timelines
Visual filter buttons; one slicer can control multiple pivots (Report Connections) — the basis of spreadsheet dashboards.

### GETPIVOTDATA
`=GETPIVOTDATA("Revenue", $A$3, "Region", "North")` pulls a value from a pivot by labels instead of cell position — robust when the pivot layout changes.

## [example] Worked example: monthly sales review

Source: `Orders` with Date, Region, Category, Customer, Revenue, Profit.

1. Rows: Region; Columns: Date grouped by Month; Values: Sum of Revenue → revenue grid.
2. Add **% Difference From (previous month)** → month-over-month growth per region.
3. Values: Sum of Profit and calculated field Margin % → profitability by region.
4. Values: Distinct Count of Customer → active customers per region.
5. Add slicers for Category and Year.

## [python] Pivot tables in practice

### In Excel: build a pivot table

1. Click any cell in your data and choose **Insert → PivotTable**.
2. Drag **Region** to Rows, **Month** to Columns and **Revenue** to Values.
3. To see percentages, right-click a value and choose **Show Values As → % of Row Total**.
4. To add a margin, choose **PivotTable Analyze → Fields, Items & Sets → Calculated Field** and enter:

```text
Margin = Profit / Revenue
```

5. After the data changes, right-click the table and choose **Refresh**.

### The same idea in Python

Below is the same pivot tables in pandas, which you can run in the browser.
