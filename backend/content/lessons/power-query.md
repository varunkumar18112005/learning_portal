---
slug: power-query
summary: Repeatable data preparation with Power Query in Excel and Power BI — connecting to sources, applied steps, data types, cleaning text and numbers, splitting, filling, unpivoting, merging (joins) and appending, grouping, combining files from a folder, parameters, query folding and reading/writing M code.
difficulty: intermediate
minutes: 50
prerequisites: [power-bi]
visualizations: []
next: dax
tags: [power query, m language, etl, unpivot, merge queries, append queries, query folding, combine files, excel, power bi]
practice:
  - q: "Monthly sales files arrive in a folder with identical columns. How do you build a query that always includes all files?"
    solution: "Get Data → From Folder → select the folder → Combine & Transform. Power Query creates a sample-file transformation applied to every file and appends them, adding a Source.Name column. Clean types once in the sample/combined query; new files are included on refresh."
  - q: "A budget sheet has Region in column A and months Jan–Dec as columns. Which Power Query operation makes it analysis-ready?"
    solution: "Select Region → Transform → Unpivot Other Columns. Result: Region, Attribute (month), Value; rename to Month and Budget, convert Month to a date (e.g. combine with the year) and set types."
  - q: "What is query folding and why should you care?"
    solution: "Folding means Power Query translates steps into the source's native query (e.g. SQL) so the database does the work and only results are transferred. It makes refreshes much faster for large sources. Steps like filtering, removing columns and grouping usually fold; some (adding an index, certain custom functions) break folding — put them as late as possible. Right-click a step → View Native Query to check."
interview:
  - q: "What are the advantages of Power Query over formulas for data preparation?"
    a: "Steps are recorded and replayed on refresh, so preparation is repeatable and documented (applied steps), with no manual edits; it handles large data and many files; transformations like unpivot, merge, append and group are point-and-click; it can fold to the source for performance; and the same queries work in Excel and Power BI."
  - q: "What's the difference between Merge and Append in Power Query?"
    a: "Merge joins two queries side by side on matching key columns (like SQL JOIN: left outer, inner, full outer, anti joins), adding columns. Append stacks queries with the same columns on top of each other (like SQL UNION ALL), adding rows."
quiz:
  - kind: mcq
    prompt: "Every transformation you make in the Power Query editor is stored as:"
    options: ["A macro", "An applied step in M code", "A DAX measure", "A pivot table"]
    answer: 1
    explanation: "Steps replay on each refresh."
  - kind: mcq
    prompt: "Stacking January and February tables with the same columns uses:"
    options: ["Merge", "Append", "Pivot", "Group By"]
    answer: 1
    explanation: "Merge joins; Append unions."
  - kind: mcq
    prompt: "Which join kind finds rows in the first table with no match in the second?"
    options: ["Inner", "Left outer", "Left anti", "Full outer"]
    answer: 2
    explanation: "Anti joins return non-matching rows."
  - kind: mcq
    prompt: "Fill Down is useful when:"
    options: ["Values are repeated only on the first row of each group (e.g. from merged cells)", "You need random data", "Removing duplicates", "Sorting"]
    answer: 0
    explanation: "It copies the last non-null value downward."
---

## [overview] What is Power Query?

**Power Query** is the data preparation engine built into **Excel** (Data → Get Data) and **Power BI** (Transform data). It lets you connect to sources and clean, reshape and combine data through a point-and-click editor, recording every action as an **applied step** in the **M** language. On refresh, all steps run again on the latest data.

Typical steps: promote headers, set data types, remove columns, filter rows, trim text, replace values, split columns, fill down, unpivot, merge, append, group by, add custom columns.

## [why] Why it matters

Manual cleaning in spreadsheets is slow and unrepeatable: next month you do it all again, and errors creep in. Power Query turns cleaning into a **pipeline** that runs in seconds every refresh, is documented step by step, handles far more rows than a worksheet, and combines dozens of files automatically. It's one of the highest-leverage skills for Excel and Power BI users.

## [intuition] A recipe that replays itself

Think of applied steps as a written recipe: "1. take the CSV, 2. use first row as headers, 3. remove the Notes column, 4. keep rows where Status ≠ Test…". When new ingredients arrive (a new file), you don't cook from memory — the recipe replays exactly. If something breaks (a column renamed upstream), the step that fails shows you exactly where.

## [technical] Core operations

### Connect
Files (Excel, CSV, JSON, PDF tables), **folders**, databases (SQL Server, PostgreSQL, Snowflake…), SharePoint, web pages, APIs, other queries.

### Shape and clean
| Task | Operation |
|---|---|
| Headers | Use First Row as Headers |
| Types | Change Type (do it deliberately; locale for dates) |
| Columns | Choose/Remove Columns, Rename, Reorder |
| Rows | Filter, Remove Duplicates, Remove Blank Rows, Keep Top Rows |
| Text | Trim, Clean, Lowercase/Uppercase/Capitalize, Replace Values, Extract (before/after delimiter) |
| Split | Split Column by delimiter / number of characters |
| Missing | Replace nulls, **Fill Down/Up** |
| Reshape | **Unpivot** (wide → long), Pivot (long → wide), Transpose |
| Derive | Add Column → Conditional Column, Custom Column (M), Column From Examples, Date parts |
| Aggregate | **Group By** (sum, count, distinct count…) |

### Combine
- **Merge Queries** = join (Left Outer, Right Outer, Full Outer, Inner, Left Anti, Right Anti); then expand the needed columns.
- **Append Queries** = stack rows (union).
- **From Folder** = combine all files with the same structure, plus file name metadata.

### Parameters and functions
Parameters (e.g. file path, start date) make queries configurable. Custom functions apply the same transformation to many tables/files.

### Query folding
For database sources, Power Query can translate steps into a native query so the source does the work. Keep foldable steps (filter, select columns, group, join) early; check with *View Native Query*.

### M language basics
```text
let
    Source   = Csv.Document(File.Contents("C:\data\sales.csv"), [Delimiter=",", Encoding=65001]),
    Headers  = Table.PromoteHeaders(Source),
    Typed    = Table.TransformColumnTypes(Headers, {{"Date", type date}, {"Amount", type number}}),
    NoTests  = Table.SelectRows(Typed, each [Status] <> "Test"),
    Trimmed  = Table.TransformColumns(NoTests, {{"Region", Text.Trim, type text}}),
    Grouped  = Table.Group(Trimmed, {"Region"}, {{"Revenue", each List.Sum([Amount]), type number}})
in
    Grouped
```
Each line is a step that references the previous one — exactly the applied steps list.

## [simple] A simple program to start with

Power Query remembers your cleaning steps and repeats them when new data comes.

```python
def clean(rows):
    rows = [row.strip().title() for row in rows]          # step 1: fix the text
    rows = [row for row in rows if row != ""]             # step 2: remove empty rows
    return sorted(set(rows))                              # step 3: remove repeats

print("January:", clean([" delhi", "PUNE", "", "Delhi"]))
print("February:", clean(["chennai ", "Pune", "pune"]))
```

```output
January: ['Delhi', 'Pune']
February: ['Chennai', 'Pune']
```

**What it does:** You describe the steps once. Next month you only press **Refresh**, and the same three steps run on the new file.

## [example] Worked example: monthly budget vs actuals

Inputs: (1) a folder of monthly sales CSVs; (2) a budget sheet with Region and 12 month columns, region names typed inconsistently; (3) a region mapping table.

Steps: combine the folder → clean types → group sales by region & month. Unpivot the budget → trim/standardise regions via a merge with the mapping table → convert month names to dates. Merge actuals with budget on region + month → add a variance column. Refresh next month: everything updates.

## [python] Clean-up steps in practice

### In Power Query: clean a CSV file

Choose **Get data → Text/CSV → Transform data**. Every click you make adds a step. To see the steps as code, open **Advanced Editor**:

```text
let
    Source  = Csv.Document(File.Contents("C:\data\sales.csv"), [Delimiter = ","]),
    Headers = Table.PromoteHeaders(Source),
    Types   = Table.TransformColumnTypes(Headers, {{"date", type date}, {"amount", type number}}),
    Trimmed = Table.TransformColumns(Types, {{"region", Text.Trim, type text}}),
    Paid    = Table.SelectRows(Trimmed, each [status] = "paid"),
    Totals  = Table.Group(Paid, {"region"}, {{"revenue", each List.Sum([amount]), type number}})
in
    Totals
```

Next month, replace the file and choose **Refresh**. All the steps run again.

## [python_full] The same idea in Python

Below is the same clean-up in pandas, which you can run in the browser.

```python
import io
import pandas as pd

# Two "files" from a folder (Source.Name is kept, like Power Query's combine)
files = {
    "sales_2024_01.csv": "date,region,amount,status\n2024-01-05, north ,120,paid\n2024-01-09,South,80,paid\n2024-01-20,NORTH,60,test\n",
    "sales_2024_02.csv": "date,region,amount,status\n2024-02-03,south,150,paid\n2024-02-14,North,90,paid\n2024-02-27,West,70,paid\n",
}
steps = []
def log(name, df):
    steps.append((name, len(df)))
    return df

combined = log("Combine files", pd.concat([pd.read_csv(io.StringIO(text)).assign(source=name)
                                           for name, text in files.items()], ignore_index=True))
typed = log("Change type", combined.assign(date=pd.to_datetime(combined["date"]), amount=combined["amount"].astype(float)))
filtered = log("Filter rows (status <> test)", typed[typed["status"] != "test"])
trimmed = log("Trim + capitalize", filtered.assign(region=filtered["region"].str.strip().str.title()))
grouped = log("Group by region, month", trimmed.assign(month=trimmed["date"].dt.to_period("M").dt.to_timestamp())
              .groupby(["region", "month"], as_index=False)["amount"].sum().rename(columns={"amount": "actual"}))

# Budget sheet: wide months -> Unpivot Other Columns
budget_wide = pd.DataFrame({"Region": ["North ", "south", "West"], "Jan": [150, 90, 50], "Feb": [140, 120, 60]})
budget = budget_wide.melt(id_vars="Region", var_name="Month", value_name="budget")
budget["region"] = budget["Region"].str.strip().str.title()
budget["month"] = pd.to_datetime("2024-" + budget["Month"], format="%Y-%b")
budget = log("Unpivot + clean budget", budget[["region", "month", "budget"]])

# Merge Queries (full outer so missing actuals/budgets are visible), then a custom column
result = log("Merge actual + budget", grouped.merge(budget, on=["region", "month"], how="outer").fillna(0))
result["variance"] = result["actual"] - result["budget"]
result["variance_%"] = (100 * result["variance"] / result["budget"]).round(1)

print("Applied steps (rows after each):")
for name, rows in steps:
    print(f"  {name:<32} {rows}")
print("\n", result.sort_values(["region", "month"]).to_string(index=False))
```

The step log mirrors Power Query's *Applied Steps* pane: each named step transforms the previous result, so when next month's file lands in the folder the whole pipeline simply reruns. Note how the stray spaces and inconsistent case in "north" / "NORTH" / "South" would have created separate groups without the trim-and-capitalise step, and the test order is excluded before any totals are computed.

## [mistakes] Common mistakes

- **Automatic "Changed Type" steps** with hard-coded column lists that break when columns change — set types deliberately.
- **Wrong locale** when parsing dates (dd/mm vs mm/dd).
- **Breaking query folding early** (index columns, custom functions before filters).
- **Merging on untrimmed or differently typed keys** → no matches.
- **Expanding all columns** after a merge, including duplicates of keys.
- **Hard-coded file paths** — use parameters.
- **Doing heavy logic in DAX** that belongs in Power Query (or upstream in SQL).

## [summary] Summary

- Power Query records data-prep steps (M code) that replay on refresh — in Excel and Power BI.
- Core operations: types, filters, text cleaning, split, fill, **unpivot**, **merge** (joins), **append** (unions), group by, custom columns.
- Combine whole folders of files; use parameters for paths and dates.
- Keep steps foldable for database sources.
- Prepare data upstream (Power Query/SQL); calculate measures in DAX.
