---
slug: spreadsheet-formulas
summary: "The formulas you will use most: adding, averages, text and dates."
difficulty: beginner
minutes: 45
prerequisites: [spreadsheet-fundamentals]
visualizations: []
next: conditional-formulas
tags: [excel formulas, text functions, date functions, dynamic arrays, unique, filter, sort, let, iferror]
practice:
  - q: "A2 contains 'ana.silva@example.com'. Write formulas to extract the username before '@' and the domain after '@'."
    solution: "Username: =LEFT(A2, FIND(\"@\", A2) - 1) or =TEXTBEFORE(A2, \"@\"). Domain: =MID(A2, FIND(\"@\", A2) + 1, 100) or =TEXTAFTER(A2, \"@\")."
  - q: "B2 holds an order date. Write formulas for: the month label '2024-03', the last day of that month, and the number of working days from B2 to the end of the month."
    solution: "=TEXT(B2, \"yyyy-mm\"); =EOMONTH(B2, 0); =NETWORKDAYS(B2, EOMONTH(B2, 0))."
  - q: "Return a sorted list of the distinct regions in Sales[Region] whose revenue is above 1000, using dynamic arrays."
    solution: "=SORT(UNIQUE(FILTER(Sales[Region], Sales[Revenue] > 1000))). FILTER keeps matching rows, UNIQUE removes duplicates, SORT orders them; the result spills into the cells below."
interview:
  - q: "How do you calculate the number of months between two dates and the age of a customer in Excel?"
    a: "DATEDIF(start, end, \"m\") gives complete months and DATEDIF(birth_date, TODAY(), \"y\") gives age in completed years. Alternatives: YEARFRAC for fractional years, or (YEAR(end)-YEAR(start))*12 + MONTH(end)-MONTH(start) for calendar-month differences. Dates are serial numbers, so end-start gives days."
  - q: "What are dynamic array functions and why are they useful?"
    a: "Functions like FILTER, UNIQUE, SORT, SORTBY and SEQUENCE (Excel 365 and Google Sheets) return a range of results that 'spill' into neighbouring cells automatically. They replace complex legacy formulas and manual steps — e.g. a live list of distinct customers meeting a condition — and update when data changes. LET names intermediate results to make long formulas readable and faster."
quiz:
  - kind: mcq
    prompt: "=ROUND(2.345, 2) returns:"
    options: ["2.34", "2.35", "2.3", "2"]
    answer: 1
    explanation: "Excel rounds half away from zero."
  - kind: mcq
    prompt: "Which function removes extra spaces from text?"
    options: ["CLEAN", "TRIM", "LEN", "SUBSTITUTE"]
    answer: 1
    explanation: "TRIM removes leading/trailing spaces and repeated inner spaces; CLEAN removes non-printing characters."
  - kind: mcq
    prompt: "=EOMONTH(\"2024-02-10\", 0) returns:"
    options: ["2024-02-01", "2024-02-29", "2024-03-31", "2024-01-31"]
    answer: 1
    explanation: "End of the same month; 2024 is a leap year."
  - kind: mcq
    prompt: "What does #SPILL! mean?"
    options: ["Division by zero", "A dynamic array result is blocked by non-empty cells", "Text in a numeric formula", "A missing lookup value"]
    answer: 1
    explanation: "Clear the cells in the spill range."
  - kind: numeric
    prompt: "How many characters does =LEN(TRIM(\"  data   analyst \")) return?"
    answer: 12
    tolerance: 0
    explanation: "TRIM gives 'data analyst' (one inner space) = 12 characters."
---

## [overview] The formula toolkit
A **formula** calculates something for you. Most formulas use a **function**, which is a ready-made calculation with a name.

These are the first ones to learn:

| Function | What it does |
|---|---|
| `=SUM(A1:A3)` | adds the numbers |
| `=AVERAGE(A1:A3)` | finds the average |
| `=MAX(A1:A3)` | finds the biggest number |
| `=TRIM(B1)` | removes extra spaces |
| `=TODAY()` | gives today's date |

`A1:A3` means "all cells from A1 to A3".

## [why] Why learn them well

Raw exports are rarely analysis-ready: names have stray spaces, IDs are buried inside text, dates arrive as text, and you need month labels for grouping. Formula fluency lets you clean, derive and summarise data in minutes without waiting for anyone. The same functions also exist, almost one-to-one, in SQL and pandas — learning the concepts once pays off everywhere.

## [intuition] Formulas are small pipelines

Read a nested formula from the inside out, like a pipeline:

```text
=PROPER(TRIM(SUBSTITUTE(A2, "_", " ")))
   "  ana_SILVA " → SUBSTITUTE → "  ana SILVA " → TRIM → "ana SILVA" → PROPER → "Ana Silva"
```

Each function transforms the result of the one inside it. When a formula gets long, `LET` lets you name each step:

```text
=LET(raw, A2, spaced, SUBSTITUTE(raw, "_", " "), PROPER(TRIM(spaced)))
```

## [technical] Functions by category
### More detail about this topic

A few dozen functions cover the vast majority of everyday spreadsheet analysis. This lesson groups them into:

1. **Math and statistics** — `SUM`, `AVERAGE`, `MEDIAN`, `MIN`, `MAX`, `COUNT`, `COUNTA`, `ROUND`, `STDEV.S`, `PERCENTILE.INC`.
2. **Text** — `LEFT`, `RIGHT`, `MID`, `LEN`, `FIND`, `TRIM`, `UPPER/LOWER/PROPER`, `SUBSTITUTE`, `TEXTJOIN`, `TEXTBEFORE/TEXTAFTER`, `TEXTSPLIT`.
3. **Dates** — `TODAY`, `DATE`, `YEAR/MONTH/DAY`, `EOMONTH`, `EDATE`, `DATEDIF`, `NETWORKDAYS`, `WEEKDAY`, `TEXT`.
4. **Errors** — `IFERROR`, `IFNA`, `ISNUMBER`, `ISBLANK`.
5. **Dynamic arrays** (Excel 365 / Google Sheets) — `UNIQUE`, `FILTER`, `SORT`, `SORTBY`, `SEQUENCE`, `LET`.

Conditional (`IF`, `SUMIFS`) and lookup functions (`XLOOKUP`) get their own lessons.


### Math and statistics
| Function | Purpose |
|---|---|
| `SUM`, `AVERAGE`, `MEDIAN`, `MIN`, `MAX` | basic aggregates (ignore text and blanks) |
| `COUNT` / `COUNTA` / `COUNTBLANK` | count numbers / non-empty cells / blanks |
| `ROUND(x, n)`, `ROUNDUP`, `ROUNDDOWN` | rounding (display formatting doesn't change the value) |
| `STDEV.S`, `VAR.S` | sample standard deviation / variance |
| `PERCENTILE.INC(range, 0.9)`, `QUARTILE.INC` | percentiles |
| `SUMPRODUCT(a, b)` | sum of element-wise products, e.g. weighted totals |

### Text
| Function | Example | Result |
|---|---|---|
| `LEFT(A2, 3)` | "INV-2024-001" | "INV" |
| `MID(A2, 5, 4)` | "INV-2024-001" | "2024" |
| `FIND("-", A2)` | "INV-2024-001" | 4 |
| `TEXTBEFORE(A2, "@")` | "ana@x.com" | "ana" |
| `TEXTSPLIT(A2, ",")` | "a,b,c" | spills a, b, c |
| `TEXTJOIN(", ", TRUE, B2:B5)` | values | "x, y, z" (skips blanks) |
| `TRIM`, `CLEAN` | | remove extra spaces / non-printing chars |
| `UPPER`, `LOWER`, `PROPER` | | change case |
| `SUBSTITUTE(A2, "old", "new")` | | replace text |
| `VALUE(A2)` | "42" | 42 (text → number) |

### Dates
| Function | Purpose |
|---|---|
| `TODAY()`, `NOW()` | current date / date-time (recalculate every time) |
| `DATE(y, m, d)`, `YEAR`, `MONTH`, `DAY` | build / split dates |
| `EOMONTH(d, 0)` / `EOMONTH(d, -1)+1` | last day of month / first day of month |
| `EDATE(d, 3)` | same day 3 months later |
| `DATEDIF(start, end, "m")` | complete months between dates ("d", "y" also) |
| `NETWORKDAYS(start, end, holidays)` | working days |
| `WEEKDAY(d, 2)` | 1 = Monday … 7 = Sunday |
| `TEXT(d, "yyyy-mm")` | label for grouping (returns text!) |

### Error handling
`=IFERROR(B2/C2, 0)` returns 0 instead of `#DIV/0!`. Use it deliberately — hiding *all* errors also hides genuine problems. `IFNA` only catches `#N/A` (useful for lookups).

### Dynamic arrays
- `=UNIQUE(Sales[Region])` — distinct values.
- `=FILTER(Sales, Sales[Revenue] > 1000, "none")` — matching rows.
- `=SORT(range, 2, -1)` — sort by the 2nd column descending.
- `=SEQUENCE(12)` — 1..12.
Results **spill** into adjacent cells; refer to the whole spilled range with `#`, e.g. `=COUNTA(E2#)`.

## [simple] A simple program to start with

The most used formulas, and what they do.

```python
marks = [60, 75, 90]
name = "  asha RAO "

print("=SUM(A1:A3)     ", sum(marks))
print("=AVERAGE(A1:A3) ", sum(marks) / len(marks))
print("=MAX(A1:A3)     ", max(marks))
print("=PROPER(TRIM(B1))", name.strip().title())
```

```output
=SUM(A1:A3)      225
=AVERAGE(A1:A3)  75.0
=MAX(A1:A3)      90
=PROPER(TRIM(B1)) Asha Rao
```

**What it does:** On the left you see the spreadsheet formula, and on the right its result. `TRIM` removes extra spaces and `PROPER` makes the first letters big.

## [example] Worked example: cleaning a customer export

Raw columns: `name` ("  ana_SILVA "), `email`, `signup` (text "2024-03-15"), `last_order` (date).

```text
Clean name       =PROPER(TRIM(SUBSTITUTE(A2, "_", " ")))
Email domain     =LOWER(TEXTAFTER(B2, "@"))
Signup date      =DATEVALUE(C2)
Signup month     =TEXT(DATEVALUE(C2), "yyyy-mm")
Days since order =TODAY() - D2
Tenure (months)  =DATEDIF(DATEVALUE(C2), TODAY(), "m")
```

The pandas code below applies the same transformations with a fixed "today", so the results are reproducible.

## [python_full] Full program (longer)

```python
import pandas as pd

raw = pd.DataFrame({
    "name":   ["  ana_SILVA ", "BEN  okafor", "chloe_dupont  "],
    "email":  ["Ana.Silva@Example.com", "ben@shop.co.uk", "chloe@example.com"],
    "signup": ["2024-03-15", "2023-11-02", "2024-01-31"],
    "last_order": pd.to_datetime(["2024-06-20", "2024-05-02", "2024-06-29"]),
    "spend": [120.456, 89.999, 240.0],
})
today = pd.Timestamp("2024-07-01")            # fixed "TODAY()" for reproducibility

clean = pd.DataFrame()
# =PROPER(TRIM(SUBSTITUTE(A2,"_"," ")))  (split/join collapses repeated spaces like TRIM)
clean["name"] = raw["name"].str.replace("_", " ").str.split().str.join(" ").str.title()
# =LOWER(TEXTAFTER(B2,"@"))
clean["domain"] = raw["email"].str.split("@").str[1].str.lower()
# =DATEVALUE(C2) and =TEXT(...,"yyyy-mm")
signup = pd.to_datetime(raw["signup"])
clean["signup_month"] = signup.dt.strftime("%Y-%m")
# =EOMONTH(signup,0)
clean["signup_month_end"] = (signup + pd.offsets.MonthEnd(0)).dt.date
# =TODAY()-D2
clean["days_since_order"] = (today - raw["last_order"]).dt.days
# =DATEDIF(signup, TODAY(), "m")  -> complete months
months = (today.year - signup.dt.year) * 12 + (today.month - signup.dt.month)
clean["tenure_months"] = months - (today.day < signup.dt.day).astype(int)
# =ROUND(E2, 2)
clean["spend"] = raw["spend"].round(2)
print(clean.to_string(index=False))

# Dynamic arrays: =SORT(UNIQUE(FILTER(domain, spend > 100)))
print("\nDomains with a customer spending > 100:",
      sorted(clean.loc[clean["spend"] > 100, "domain"].unique()))
```

Note `EOMONTH` for 31 January stays 31 January, and `DATEDIF` counts *complete* months — Chloe signed up on 31 January, so on 1 July she has 5 complete months, not 6. Edge cases like these are where hand-written formulas go wrong; always test a few rows by hand.

## [mistakes] Common mistakes

- **`TEXT()` returns text** — great for labels, but you can't do date maths on the result.
- **Dates imported as text** — they look like dates but won't sort or subtract; convert with `DATEVALUE` or *Text to Columns*.
- **Rounding for display only** — formatting to 2 decimals doesn't change stored values; totals may not match the displayed parts. Use `ROUND` when it matters.
- **Overusing `IFERROR`** — hides broken lookups and bad data.
- **Volatile functions everywhere** (`TODAY`, `NOW`, `OFFSET`, `INDIRECT`) — they recalculate constantly and slow big workbooks.
- **Locale separators** — some regions use `;` between arguments and `,` as the decimal mark.

## [summary] Summary
- `SUM`, `AVERAGE`, `MIN`, `MAX` and `COUNT` do most of the daily work.
- Text functions such as `TRIM` and `PROPER` clean up names.
- When one function is inside another, read from the inside to the outside.
