---
slug: spreadsheet-fundamentals
summary: "Cells, rows, columns and your first formulas in Excel or Google Sheets."
difficulty: beginner
minutes: 40
prerequisites: [tidy-data]
visualizations: []
next: spreadsheet-formulas
tags: [excel, google sheets, cell references, absolute reference, relative reference, excel tables, named ranges, workbook design]
practice:
  - q: "Cell C2 contains =A2*B2. You copy it down to C3. What formula does C3 contain? What if C2 contained =A2*$B$1?"
    solution: "=A3*B3 (relative references shift with the copy). With =A2*$B$1, C3 contains =A3*$B$1 — the absolute reference $B$1 stays fixed."
  - q: "You need a multiplication table where B2 = $A2*B$1 is copied across and down. Explain why the mixed references work."
    solution: "$A2 locks the column (always column A, the row headers) but lets the row change; B$1 locks the row (always row 1, the column headers) but lets the column change. Each cell therefore multiplies its own row header by its own column header."
  - q: "Why convert a data range to an Excel Table (Ctrl+T)?"
    solution: "Tables expand automatically when rows are added, so formulas, charts and pivot tables pick up new data; formulas use readable structured references like =SUM(Sales[Revenue]); calculated columns fill down automatically; and filtering, banding and totals rows are built in."
interview:
  - q: "Explain relative, absolute and mixed cell references."
    a: "A relative reference (A1) adjusts when the formula is copied — one row down becomes A2. An absolute reference ($A$1) never changes, useful for constants like a tax rate. Mixed references ($A1 or A$1) lock only the column or only the row, which is useful for tables where one axis must stay fixed. F4 in Excel cycles through the options."
  - q: "How do you structure a workbook so others can trust and maintain it?"
    a: "Separate raw data, calculations and outputs into different sheets; keep raw data untouched and tidy (one header row, no merged cells); use Excel Tables and named ranges instead of hard-coded ranges; put assumptions/inputs in one clearly labelled place; avoid hard-coded numbers inside formulas; add a README sheet explaining sources and refresh steps; and add check cells that reconcile totals."
quiz:
  - kind: mcq
    prompt: "Which reference stays fixed when copied anywhere?"
    options: ["A1", "$A1", "A$1", "$A$1"]
    answer: 3
    explanation: "Both column and row are locked."
  - kind: mcq
    prompt: "In Excel, which key toggles between reference types while editing a formula?"
    options: ["F2", "F4", "F9", "Ctrl+Z"]
    answer: 1
    explanation: "F4 cycles A1 → $A$1 → A$1 → $A1."
  - kind: mcq
    prompt: "=SUM(Sales[Revenue]) is an example of:"
    options: ["A named range error", "A structured reference to an Excel Table column", "A Google Sheets-only function", "An array constant"]
    answer: 1
    explanation: "Structured references use Table and column names."
  - kind: mcq
    prompt: "A date in Excel is stored as:"
    options: ["Text", "A serial number counting days", "An image", "A formula"]
    answer: 1
    explanation: "Day 1 is 1 Jan 1900 in the default Windows system, so dates can be subtracted."
  - kind: numeric
    prompt: "Cell D5 contains =B5*$C$2. It is copied to D9. In D9, which row number does the B reference point to?"
    answer: 9
    tolerance: 0
    explanation: "The relative part moves 4 rows down: B9."
---

## [overview] What is a spreadsheet?
A **spreadsheet** is a big table. Excel and Google Sheets are spreadsheets.

- Columns have letters: A, B, C.
- Rows have numbers: 1, 2, 3.
- One box is a **cell**. `B2` is the cell in column B, row 2.

A cell can hold a number, some text or a **formula**. A formula starts with `=`. For example, `=B2*C2` multiplies two cells. If you change `B2`, the answer changes by itself.

## [why] Why analysts must master spreadsheets

- **Universal**: every stakeholder can open a spreadsheet.
- **Fast**: for a few thousand rows, a pivot table answers questions in seconds.
- **Transparent**: people can see and audit every formula.
- **Job requirement**: Excel appears in a large share of analyst job postings, often alongside SQL.

Spreadsheets also have risks: famous errors (wrong ranges, hard-coded numbers, copy-paste mistakes) have led to costly decisions. Good structure and habits prevent them.

## [intuition] Formulas copy by *relative position*

When you write `=A2*B2` in `C2`, Excel actually stores "take the cell two columns left and multiply it by the cell one column left, on the same row". Copying the formula down to `C3` keeps that *relative* meaning — so it becomes `=A3*B3`.

Sometimes you want a reference to **stay put** — for example a tax rate in `F1`. The `$` sign "pins" the part after it:

| Reference | Column when copied | Row when copied |
|---|---|---|
| `A1` | moves | moves |
| `$A1` | fixed | moves |
| `A$1` | moves | fixed |
| `$A$1` | fixed | fixed |

## [technical] Essentials in detail
### More detail about this topic

A **spreadsheet** (Microsoft Excel, Google Sheets, LibreOffice Calc) is a grid of **cells** organised in **columns** (A, B, C…) and **rows** (1, 2, 3…). Each cell holds a **value** (number, text, date, boolean) or a **formula** that calculates a value from other cells.

Spreadsheets are the most widely used analytics tool in the world. Even in companies with modern data warehouses, analysts use them daily for quick analysis, sharing results with business users, financial models and ad-hoc data cleaning.

Key building blocks:
- **Cell references** (`A1`, `$A$1`), **ranges** (`A1:C10`), **sheets** (`Sales!B2`).
- **Formulas** starting with `=`.
- **Excel Tables** and **named ranges** for robust references.


### Data types
- **Numbers** — right-aligned by default. Formatting (currency, %, decimals) changes display, not the stored value.
- **Text** — left-aligned. Numbers stored as text (often from imports) won't sum — a classic bug.
- **Dates and times** — stored as **serial numbers** (days since 1900 in Excel; times are fractions of a day). That's why `=B2-A2` gives the days between two dates.
- **Booleans** — TRUE/FALSE, results of comparisons like `=A2>100`.
- **Errors** — `#DIV/0!`, `#N/A`, `#VALUE!`, `#REF!` tell you what went wrong.

### Ranges and functions
- `=SUM(B2:B100)`, `=AVERAGE(B:B)` (whole column), `=SUM(Jan:Dec!B2)` (same cell across sheets).
- Functions take **arguments** separated by commas (semicolons in some locales).

### Excel Tables (Ctrl+T) and structured references
Converting a range to a **Table** gives it a name (`Sales`) and makes columns addressable:
- `=SUM(Sales[Revenue])` — the whole column, growing automatically as rows are added.
- `=[@Quantity]*[@Price]` — "this row's" values in a calculated column.
Pivot tables and charts based on Tables pick up new rows automatically. Google Sheets offers similar "Tables" and named ranges.

### Named ranges
Name a cell `TaxRate` and write `=B2*TaxRate` — clearer than `=B2*$F$1` and safe when copied.

### Good workbook structure
1. **README** — purpose, sources, refresh steps, owner.
2. **Inputs/Assumptions** — every adjustable number in one place, clearly labelled.
3. **Raw data** — pasted or imported, never edited by hand.
4. **Calculations** — formulas referencing inputs and data.
5. **Outputs** — summary tables, charts, dashboards.
6. **Checks** — cells that confirm totals reconcile (`=SUM(Raw[Amount])=SUM(Summary[Amount])`).

### Useful shortcuts (Excel, Windows)
`Ctrl+Arrow` jump to edge of data · `Ctrl+Shift+Arrow` select to edge · `Ctrl+T` create Table · `F4` toggle `$` · `F2` edit cell · `Ctrl+`` ` show formulas · `Alt+=` AutoSum.

## [simple] A simple program to start with

A spreadsheet formula uses the cells in its own row. Here it is with the same idea in Python.

```python
rows = [
    {"item": "Pen", "quantity": 4, "price": 10},
    {"item": "Book", "quantity": 2, "price": 50},
]

for number, row in enumerate(rows, start=2):
    total = row["quantity"] * row["price"]
    print(f"=B{number}*C{number}", "->", row["item"], total)
```

```output
=B2*C2 -> Pen 40
=B3*C3 -> Book 100
```

**What it does:** When you copy `=B2*C2` down, it becomes `=B3*C3`. If a cell must not move, such as a tax rate, write it with dollar signs: `$F$1`.

## [example] Worked example: an order calculator

Inputs: tax rate in `F1` (20%) and a discount threshold in `F2` (100). Order lines in `A:C` (product, quantity, unit price).

```text
D2  =B2*C2                         line total (relative: copies down correctly)
E2  =IF(D2>=$F$2, D2*0.95, D2)     5% discount above the threshold (absolute $F$2)
G2  =E2*(1+$F$1)                   total incl. tax
```

If you forgot the `$` in `$F$1`, copying `G2` down would refer to `F2`, `F3`, … — the threshold or empty cells — silently producing wrong totals. The Python below reproduces the calculation and shows that bug.

## [python_full] Full program (longer)

```python
import pandas as pd

# A tiny model of a sheet: column F holds inputs (F1 = tax rate, F2 = discount threshold)
sheet_F = {1: 0.20, 2: 100, 3: None, 4: None, 5: None}
orders = pd.DataFrame({"product": ["Pen", "Desk", "Lamp", "Chair"],
                       "qty": [10, 1, 2, 3], "price": [1.5, 240.0, 35.0, 80.0]},
                      index=[2, 3, 4, 5])           # spreadsheet rows 2..5

orders["line_total"] = orders["qty"] * orders["price"]                     # D = B*C
orders["after_discount"] = orders["line_total"].where(orders["line_total"] < sheet_F[2],
                                                      orders["line_total"] * 0.95)

# Correct: G2 = E2*(1+$F$1) copied down -> always uses F1
orders["total_correct"] = orders["after_discount"] * (1 + sheet_F[1])

# Bug: G2 = E2*(1+F1) copied down -> row 3 uses F2, row 4 uses F3 (empty = 0) ...
def relative_F(row):
    value = sheet_F.get(row - 1)            # G2 -> F1, G3 -> F2, G4 -> F3 ...
    return 0 if value is None else value
orders["total_buggy"] = [e * (1 + relative_F(r)) for r, e in orders["after_discount"].items()]

print(orders.round(2).to_string())
print("\nCorrect grand total:", round(orders["total_correct"].sum(), 2))
print("Buggy grand total:  ", round(orders["total_buggy"].sum(), 2))
```

The buggy version multiplies row 3 by `1 + 100` (the discount threshold!) and rows 4–5 by `1 + 0`. One missing `$` turns a sensible total into nonsense — and in a big sheet nobody may notice. Use `$`, named ranges or Table references for every fixed input.

## [mistakes] Common mistakes

- **Missing `$`** on fixed inputs when copying formulas.
- **Hard-coded numbers in formulas** (`=B2*1.2`) — when the tax rate changes, someone must find every formula.
- **Numbers stored as text** after imports (look for left-aligned numbers or green triangles); fix with `VALUE()` or *Text to Columns*.
- **Ranges that don't grow** (`=SUM(B2:B100)` when row 101 is added) — use Tables.
- **Editing raw data by hand** — changes are invisible and unrepeatable.
- **Merged cells** in data ranges — they break sorting, filtering and pivots.

## [summary] Summary
- A cell has a name, such as `B2`, and a formula starts with `=`.
- When you copy a formula down, the row numbers move too.
- A `$` stops a cell from moving, as in `$F$1`.
