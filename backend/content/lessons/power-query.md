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

### The same idea in Python

Below is the same clean-up in pandas, which you can run in the browser.
