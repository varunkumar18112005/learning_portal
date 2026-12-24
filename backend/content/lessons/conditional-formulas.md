---
slug: conditional-formulas
summary: Conditional logic in spreadsheets — IF, nested IF vs IFS, AND/OR/NOT, SWITCH, and conditional aggregation with COUNTIF(S), SUMIF(S), AVERAGEIF(S), MAXIFS — plus wildcards, date criteria and conditional formatting.
difficulty: beginner
minutes: 40
prerequisites: [spreadsheet-formulas]
visualizations: []
next: lookup-functions
tags: [if, ifs, sumifs, countifs, averageifs, and, or, switch, conditional formatting, excel]
practice:
  - q: "Write a formula that labels an order 'Large' if Amount ≥ 500, 'Medium' if ≥ 100, else 'Small'."
    solution: "=IFS(B2>=500, \"Large\", B2>=100, \"Medium\", TRUE, \"Small\") or nested: =IF(B2>=500, \"Large\", IF(B2>=100, \"Medium\", \"Small\")). Test the largest threshold first."
  - q: "Using a table Orders with columns Region, Status, Amount, OrderDate: total amount for region 'North', status 'Paid', ordered in March 2024."
    solution: "=SUMIFS(Orders[Amount], Orders[Region], \"North\", Orders[Status], \"Paid\", Orders[OrderDate], \">=\"&DATE(2024,3,1), Orders[OrderDate], \"<\"&DATE(2024,4,1))"
  - q: "Count orders whose product name contains 'pro' (any case)."
    solution: "=COUNTIF(Orders[Product], \"*pro*\") — * matches any characters and COUNTIF is not case-sensitive."
interview:
  - q: "What is the difference between SUMIF and SUMIFS?"
    a: "SUMIF takes one condition: SUMIF(criteria_range, criteria, sum_range). SUMIFS takes multiple conditions combined with AND, and the sum range comes first: SUMIFS(sum_range, range1, crit1, range2, crit2, ...). SUMIFS is more general, so many analysts use it even for one condition. For OR logic, add multiple SUMIFS or use SUMPRODUCT/FILTER."
  - q: "How would you implement OR conditions in COUNTIFS?"
    a: "COUNTIFS combines criteria with AND. For OR across values of one column, sum several COUNTIFS: =SUM(COUNTIFS(Orders[Region], {\"North\",\"South\"})) using an array constant, or add separate COUNTIFS calls. For OR across different columns, use SUMPRODUCT with (cond1)+(cond2)>0, or COUNTA(FILTER(...)) in dynamic-array Excel, being careful not to double count rows matching both."
quiz:
  - kind: mcq
    prompt: "In SUMIFS, the first argument is:"
    options: ["The first criteria range", "The range to sum", "The first criterion", "The output cell"]
    answer: 1
    explanation: "SUMIFS(sum_range, criteria_range1, criteria1, ...)."
  - kind: mcq
    prompt: "Multiple conditions in COUNTIFS are combined with:"
    options: ["OR", "AND", "XOR", "It depends on the order"]
    answer: 1
    explanation: "All conditions must be true."
  - kind: mcq
    prompt: "Which criterion counts dates on or after 1 March 2024 stored in a cell F1?"
    options: ["\">=F1\"", "\">=\"&F1", ">=F1", "\"F1>=\""]
    answer: 1
    explanation: "Concatenate the operator with the cell value."
  - kind: mcq
    prompt: "=IF(AND(A2>10, B2=\"Yes\"), 1, 0) returns 1 when:"
    options: ["Either condition is true", "Both conditions are true", "Neither is true", "A2 equals 10"]
    answer: 1
    explanation: "AND requires all arguments to be TRUE."
  - kind: numeric
    prompt: "Amounts are 50, 120, 300, 80, 500. What does =COUNTIFS(A1:A5, \">=100\", A1:A5, \"<500\") return?"
    answer: 2
    tolerance: 0
    explanation: "120 and 300."
---

## [overview] Making formulas decide

Conditional formulas let a spreadsheet **decide** what to calculate:

- **IF family** — return different values depending on a condition: `IF`, `IFS`, `SWITCH`, combined with `AND`, `OR`, `NOT`.
- **Conditional aggregation** — summarise only rows meeting criteria: `COUNTIF(S)`, `SUMIF(S)`, `AVERAGEIF(S)`, `MINIFS`, `MAXIFS`.
- **Conditional formatting** — change a cell's appearance based on its value.

Together they turn a raw table into segmented summaries — the spreadsheet equivalent of SQL's `CASE WHEN` and `WHERE ... GROUP BY`.

## [why] Why they matter

Business questions are almost always conditional: *revenue from paid orders in March*, *number of late deliveries in the North*, *average order value for returning customers*. `SUMIFS`/`COUNTIFS` answer these with one formula that updates automatically when data changes, and `IF` lets you create the segments (order size bands, late/on-time flags) those summaries need.

## [intuition] IF is a fork in the road

`=IF(condition, value_if_true, value_if_false)` — one question, two paths. Nested IFs are a sequence of forks; **order matters**: check the most restrictive condition first.

```text
=IF(B2>=500, "Large", IF(B2>=100, "Medium", "Small"))
```

If you checked `>=100` first, a 600 order would be labelled "Medium" and never reach the "Large" test.

`SUMIFS` is like a filter followed by a sum: *"keep rows where Region = North AND Status = Paid, then add their Amount."*

## [technical] Functions in detail

### IF, IFS, SWITCH
```text
=IF(C2="", "Missing", C2)                       handle blanks
=IFS(B2>=500,"Large", B2>=100,"Medium", TRUE,"Small")   (TRUE = else)
=SWITCH(D2, "N","North", "S","South", "Unknown")  exact-match mapping
=IF(AND(E2>F2, G2="Express"), "Late express", "OK")
=IF(OR(H2="Refund", H2="Chargeback"), -I2, I2)
```

### Conditional aggregation
| Function | Syntax |
|---|---|
| `COUNTIF` | `COUNTIF(range, criteria)` |
| `COUNTIFS` | `COUNTIFS(range1, crit1, range2, crit2, …)` |
| `SUMIF` | `SUMIF(range, criteria, [sum_range])` |
| `SUMIFS` | `SUMIFS(sum_range, range1, crit1, …)` |
| `AVERAGEIFS`, `MINIFS`, `MAXIFS` | same pattern as SUMIFS |

### Criteria syntax
- Exact: `"North"` (not case-sensitive), a cell `A2`.
- Comparison: `">100"`, `"<>Cancelled"` (not equal), `">="&F1` (concatenate operator and cell).
- Wildcards: `*` any characters, `?` one character — `"*pro*"`, `"INV-????"`.
- Dates: `">="&DATE(2024,3,1)` and `"<"&DATE(2024,4,1)` for "in March" (the half-open interval handles times on 31 March correctly).
- Blanks: `""` (blank), `"<>"` (non-blank).

### OR logic
Criteria in COUNTIFS/SUMIFS are **AND**ed. For OR:
- Same column: `=SUM(SUMIFS(Orders[Amount], Orders[Region], {"North","South"}))`.
- Different columns: `=SUMPRODUCT(Orders[Amount] * (((Orders[Region]="North") + (Orders[Channel]="Web")) > 0))` — the `> 0` avoids double counting rows that match both.

### Conditional formatting
Highlight rules (greater than, top 10, duplicates), **data bars**, **colour scales** and **icon sets**, or custom formulas like `=$E2>$F2` (whole row turns red when delivery is late). Formatting is for reading, not storing information — keep a status column too.

## [simple] A simple program to start with

These formulas count or add only the rows that match.

```python
orders = [("North", 100), ("South", 50), ("North", 200)]

count = 0
total = 0
for region, amount in orders:
    if region == "North":
        count = count + 1
        total = total + amount

print('=COUNTIF(A:A, "North")      ', count)
print('=SUMIF(A:A, "North", B:B)   ', total)
```

```output
=COUNTIF(A:A, "North")       2
=SUMIF(A:A, "North", B:B)    300
```

**What it does:** `COUNTIF` counts the rows with "North". `SUMIF` adds up their amounts. The loop shows exactly what the formula does for you.

## [example] Worked example: a regional summary sheet

Table `Orders`: `Region`, `Status`, `Amount`, `OrderDate`, `Promised`, `Delivered`.

```text
Size band (column)   =IFS([@Amount]>=500,"Large",[@Amount]>=100,"Medium",TRUE,"Small")
Late flag (column)   =IF([@Delivered]>[@Promised], 1, 0)

Summary, one row per region (region name in A2):
Paid revenue         =SUMIFS(Orders[Amount], Orders[Region], A2, Orders[Status], "Paid")
Orders               =COUNTIFS(Orders[Region], A2)
Late rate            =SUMIFS(Orders[Late flag], Orders[Region], A2) / COUNTIFS(Orders[Region], A2)
Avg large order      =AVERAGEIFS(Orders[Amount], Orders[Region], A2, Orders[Size band], "Large")
```

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(5)
n = 400
orders = pd.DataFrame({
    "region": rng.choice(["North", "South", "East"], n),
    "status": rng.choice(["Paid", "Paid", "Paid", "Cancelled"], n),
    "amount": rng.gamma(2.0, 90, n).round(2),
    "order_date": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D"),
})
orders["promised"] = orders["order_date"] + pd.Timedelta(days=3)
orders["delivered"] = orders["order_date"] + pd.to_timedelta(rng.integers(1, 6, n), unit="D")

# =IFS(amount>=500,"Large", amount>=100,"Medium", TRUE,"Small")
orders["size_band"] = np.select([orders["amount"] >= 500, orders["amount"] >= 100],
                                ["Large", "Medium"], default="Small")
# =IF(delivered>promised, 1, 0)
orders["late"] = (orders["delivered"] > orders["promised"]).astype(int)

def sumifs(sum_col, **criteria):
    mask = pd.Series(True, index=orders.index)
    for col, cond in criteria.items():
        mask &= cond(orders[col]) if callable(cond) else (orders[col] == cond)
    return orders.loc[mask, sum_col].sum()

# =SUMIFS(Amount, Region,"North", Status,"Paid", OrderDate,">="&DATE(2024,3,1), OrderDate,"<"&DATE(2024,4,1))
march_north = sumifs("amount", region="North", status="Paid",
                     order_date=lambda d: (d >= "2024-03-01") & (d < "2024-04-01"))
print(f"Paid North revenue in March: {march_north:,.2f}")

# The whole summary table = SUMIFS/COUNTIFS per region
paid = orders[orders["status"] == "Paid"]
summary = pd.DataFrame({
    "paid_revenue": paid.groupby("region")["amount"].sum().round(0),
    "orders": orders.groupby("region").size(),
    "late_rate_pct": (100 * orders.groupby("region")["late"].mean()).round(1),
    "large_orders": orders[orders["size_band"] == "Large"].groupby("region").size(),
})
print(summary)

# OR without double counting: amount from North OR Large orders
mask = (orders["region"] == "North") | (orders["size_band"] == "Large")
naive = sumifs("amount", region="North") + sumifs("amount", size_band="Large")
print(f"\nNorth OR Large, correct: {orders.loc[mask, 'amount'].sum():,.2f}"
      f" | naive sum of two SUMIFS: {naive:,.2f} (double counts North large orders)")
```

The last lines show the classic OR trap: adding two SUMIFS double counts rows that satisfy both conditions (large orders in the North). `np.select` mirrors `IFS` — conditions are checked in order and the first true one wins.

## [mistakes] Common mistakes

- **Wrong order in nested IFs** — test the strictest threshold first.
- **Quoting the cell reference**: `">=F1"` compares with the text "F1"; use `">="&F1`.
- **Date ranges with `<=` end dates** — misses times later on the last day; use `< first day of next month`.
- **Adding SUMIFS for OR logic across columns** — double counts overlapping rows.
- **Mismatched range sizes** in SUMIFS — returns `#VALUE!`; Tables prevent this.
- **Text that looks like numbers** — criteria `">100"` ignores numbers stored as text.

## [summary] Summary

- `IF`, `IFS`, `SWITCH`, `AND/OR/NOT` create flags and segments; order nested conditions carefully.
- `COUNTIFS`, `SUMIFS`, `AVERAGEIFS`, `MAXIFS` aggregate rows meeting **all** criteria.
- Criteria support comparisons, wildcards and concatenated cell values; use half-open date ranges.
- OR logic needs array constants or SUMPRODUCT — beware double counting.
- These are the spreadsheet equivalents of SQL `CASE WHEN` and filtered `GROUP BY`.
