---
slug: spreadsheet-data-cleaning
summary: "Fix spaces, repeated rows and wrong values before you count anything."
difficulty: beginner
minutes: 45
prerequisites: [pivot-tables]
visualizations: []
next: excel-dashboards
tags: [data cleaning, excel, remove duplicates, trim, text to columns, data validation, flash fill, power query]
practice:
  - q: "A Revenue column sums to 0 even though it shows numbers. What is likely wrong and how do you fix it?"
    solution: "The numbers are stored as text (often from CSV/system exports, sometimes with non-breaking spaces or currency symbols). Fix with Data → Text to Columns → Finish, =VALUE(TRIM(SUBSTITUTE(A2, CHAR(160), \"\"))), or multiply by 1, then check with =ISNUMBER(A2)."
  - q: "Customer names appear as 'ACME Ltd', 'Acme Ltd.', ' acme ltd'. How do you standardise them so a pivot shows one group?"
    solution: "Create a clean column: =PROPER(TRIM(SUBSTITUTE(A2, \".\", \"\"))) to remove punctuation/spaces and fix case; for genuinely different spellings, build a mapping table (raw → standard) and XLOOKUP it. Then pivot on the clean column."
  - q: "How do you stop people entering invalid regions in a shared sheet?"
    solution: "Data → Data Validation → List, with the source pointing to a lookup table of allowed regions; add an input message and an error alert. Optionally protect the sheet so only input cells can be edited."
interview:
  - q: "How do you clean a messy Excel dataset before analysis?"
    a: "I keep the raw data untouched and clean in a separate sheet or Power Query. I profile first: row count, blanks per column, duplicates, data types, unique values of categorical columns, min/max of numbers and dates. Then I remove exact duplicates (after deciding the key), trim and standardise text, convert text to numbers and dates, split combined fields, handle blanks with an explicit rule, and flag outliers rather than deleting them. I log each step and reconcile totals with the source."
  - q: "When would you use Power Query instead of formulas for cleaning?"
    a: "When the cleaning must be repeated (monthly exports), the data is large, or involves combining many files. Power Query records each step and replays it on refresh, so cleaning is reproducible, documented and doesn't depend on fragile formulas or manual edits."
quiz:
  - kind: mcq
    prompt: "Which tool converts a column of text-formatted numbers into real numbers in bulk?"
    options: ["Conditional formatting", "Text to Columns", "Freeze panes", "Sort"]
    answer: 1
    explanation: "Text to Columns → Finish re-parses the values."
  - kind: mcq
    prompt: "Before using Remove Duplicates, you should:"
    options: ["Sort descending", "Decide which columns define a duplicate and keep a copy of the raw data", "Delete blank rows", "Apply a filter"]
    answer: 1
    explanation: "Duplicates are defined by a key, and the operation is destructive."
  - kind: mcq
    prompt: "CHAR(160) is often found in web/system exports. It is:"
    options: ["A tab", "A non-breaking space that TRIM does not remove", "A line break", "An emoji"]
    answer: 1
    explanation: "SUBSTITUTE it with a normal space or nothing before TRIM."
  - kind: mcq
    prompt: "The best way to treat a suspicious outlier during cleaning is usually to:"
    options: ["Delete it silently", "Flag and investigate it, then apply a documented rule", "Replace it with the mean", "Ignore all large values"]
    answer: 1
    explanation: "Outliers can be errors or the most important data points."
---

## [overview] Why cleaning comes first
Real data is messy. The same city may be written as "delhi", " Delhi" and "DELHI". The computer thinks these are three different cities, so your totals are wrong.

**Data cleaning** means fixing this before you count:

1. Make a copy, and never change the original.
2. Look for empty cells, repeated rows and strange values.
3. Fix spaces, capital letters, numbers and dates.
4. Write down what you changed.

## [why] Why it matters

Analysts famously spend a large share of their time preparing data. That time is well spent: one duplicated batch of orders can inflate revenue; "North" vs "north " splits a region in two in a pivot; text-numbers silently drop out of sums. Cleaning is where you learn the data's quirks — and where most analytical errors are prevented.

## [intuition] Inspect before you fix

A mechanic doesn't replace parts at random — they run diagnostics first. **Profiling** is your diagnostic: for each column, how many blanks? How many distinct values? What are the min and max? Are numbers really numbers? The profile tells you exactly which fixes are needed, and gives you "before" numbers to check your work against.

## [technical] The cleaning toolkit
### More detail about this topic

Real exports are messy: duplicate rows, stray spaces, inconsistent spellings, numbers and dates stored as text, blank cells, merged columns, impossible values. Analysis on dirty data produces wrong answers that *look* right.

This lesson gives you a repeatable **cleaning workflow** in spreadsheets:

1. Keep raw data untouched.
2. **Profile** the data.
3. Fix **structure** (headers, splits, tidy shape).
4. Fix **values** (duplicates, text, numbers, dates, blanks, outliers).
5. **Prevent** future problems (data validation).
6. **Document** and **reconcile**.


### Profiling formulas
```text
=ROWS(Raw)                       row count
=COUNTBLANK(Raw[Email])          blanks per column
=SUMPRODUCT(--ISNUMBER(Raw[Amount]))   real numbers in a column
=ROWS(UNIQUE(Raw[Region]))       distinct values
=MIN(Raw[OrderDate]) / =MAX(...)  date range
=COUNTIF(Raw[OrderID], A2)>1     duplicate flag
```
A pivot of a categorical column (Rows: Region, Values: Count) instantly reveals spelling variants.

### Structure
- One header row; remove merged cells, blank rows/columns, totals and notes.
- **Text to Columns** / `TEXTSPLIT` / **Flash Fill** (`Ctrl+E`) to split "City, Country" or extract IDs.
- Unpivot months-as-columns (Power Query) — see the Tidy data lesson.

### Values
| Problem | Fix |
|---|---|
| Exact duplicate rows | Data → **Remove Duplicates** (choose key columns), or `UNIQUE` |
| Extra spaces | `TRIM`; non-breaking spaces: `SUBSTITUTE(A2, CHAR(160), " ")` |
| Inconsistent case/spelling | `PROPER`/`UPPER`, mapping table + `XLOOKUP` |
| Numbers as text | Text to Columns, `VALUE`, `--A2` |
| Dates as text / wrong order (dd/mm vs mm/dd) | `DATEVALUE`, `DATE(RIGHT(..),MID(..),LEFT(..))`, Text to Columns with date format |
| Currency symbols, thousands separators | `SUBSTITUTE` then `VALUE` |
| Blanks | decide: leave blank, fill from above, fill with "Unknown", or exclude — and document |
| Outliers / impossible values | flag with `IF`, investigate, apply a rule |

### Prevention: data validation
Data → **Data Validation**: dropdown lists from a lookup table, whole numbers within a range, dates within a period, custom formulas (`=COUNTIF(A:A, A2)=1` forbids duplicate IDs). Add input messages and error alerts.

### When to switch to Power Query
If you'll clean the same export again next month, use **Power Query** (Data → Get Data): each step is recorded and re-applied on refresh. Formulas and manual edits don't scale.

### Document and reconcile
Keep a **cleaning log** (step, rule, rows affected) and check totals: rows in = rows out + rows removed (with reasons); revenue before vs after.

## [simple] A simple program to start with

Delhi is written in three ways, so the list seems to have 4 cities instead of 2.

```python
cities = ["delhi", " Delhi", "DELHI ", "Pune"]
print("Before:", len(set(cities)), "different cities")

clean = [city.strip().title() for city in cities]
print("After:", len(set(clean)), "different cities")
print(clean)
```

```output
Before: 4 different cities
After: 2 different cities
['Delhi', 'Delhi', 'Delhi', 'Pune']
```

**What it does:** `strip` removes spaces and `title` fixes the capital letters. In a spreadsheet you use `=PROPER(TRIM(A2))` and then "Remove duplicates".

## [example] Worked example: a CRM export

Raw issues found by profiling:
- 1,250 rows, 1,238 unique OrderIDs → 12 duplicates (an export retried).
- Region has 7 variants for 4 regions.
- Amount: 40 values stored as text with "$" and ",".
- OrderDate: some text in `dd/mm/yyyy`.
- 3 negative amounts (refunds? errors?).

The pandas code below applies the same workflow and prints a cleaning log.

## [python_full] Full program (longer)

```python
import pandas as pd

raw = pd.DataFrame({
    "order_id": [101, 102, 103, 103, 104, 105, 106, 107, 108],
    "region":   ["North", "north ", "N", "N", "South", "SOUTH", "West ", "East", None],
    "amount":   ["120.50", "$1,200.00", "75", "75", "-40", "310.2", "88", "1,050", "60"],
    "order_date": ["2024-03-01", "02/03/2024", "2024-03-03", "2024-03-03", "2024-03-04",
                   "05/03/2024", "2024-03-06", "2024-03-07", "2024-03-08"],
})
log = []
def step(name, before, after, note=""):
    log.append({"step": name, "rows_before": before, "rows_after": after, "note": note})

df = raw.copy()
# 1. Profile
print("Region variants:", df["region"].tolist())
print("Amount is numeric?", pd.to_numeric(df["amount"], errors="coerce").notna().sum(), "of", len(df))

# 2. Remove exact duplicates on the key
n = len(df)
df = df.drop_duplicates("order_id")
step("drop duplicate order_id", n, len(df))

# 3. Standardise text: non-breaking spaces, TRIM, case, mapping table
region_map = {"N": "North", "NORTH": "North", "SOUTH": "South", "WEST": "West", "EAST": "East"}
clean = df["region"].str.replace(" ", " ").str.strip().str.upper()
df["region"] = clean.map(region_map).fillna(clean.str.title()).fillna("Unknown")
step("standardise region", len(df), len(df), "mapping table + 'Unknown' for blanks")

# 4. Numbers stored as text: strip $ and , then convert
df["amount"] = pd.to_numeric(df["amount"].str.replace(r"[$,]", "", regex=True))
step("amount text -> number", len(df), len(df))

# 5. Mixed date formats: ISO and dd/mm/yyyy
iso = pd.to_datetime(df["order_date"], format="%Y-%m-%d", errors="coerce")
dmy = pd.to_datetime(df["order_date"], format="%d/%m/%Y", errors="coerce")
df["order_date"] = iso.fillna(dmy)
step("parse dates", len(df), len(df), f"{int(iso.isna().sum())} were dd/mm/yyyy")

# 6. Flag (don't delete) suspicious values
df["flag_negative"] = df["amount"] < 0
step("flag negative amounts", len(df), len(df), f"{int(df['flag_negative'].sum())} flagged for review")

print("\nClean data:\n", df.to_string(index=False))
print("\nCleaning log:\n", pd.DataFrame(log).to_string(index=False))
print("\nRevenue by region:\n", df.groupby("region")["amount"].sum())
```

Note the decisions encoded in the log: the duplicate was removed by **key**, blanks became an explicit "Unknown" group (so they still show up in totals), and the negative amount is **flagged** for review rather than deleted. Without the text-to-number step, `$1,200.00` and `1,050` would have dropped out of every sum.

## [mistakes] Common mistakes

- **Cleaning the raw sheet in place** — no way back, no audit trail.
- **Removing duplicates on all columns** when the true key is `order_id` (or vice versa: removing legitimate repeat purchases).
- **TRIM not removing `CHAR(160)`** non-breaking spaces from web exports.
- **Ambiguous dates** — 02/03/2024 is 2 March in the UK and 3 February in the US. Check the source's locale.
- **Silently dropping blanks or outliers** — results change and nobody knows why.
- **Not reconciling totals** after cleaning.

## [summary] Summary
- Always work on a copy of the data.
- `TRIM` removes spaces, `PROPER` fixes capital letters, and **Remove Duplicates** deletes repeated rows.
- Compare the number of rows before and after, so nothing gets lost.
