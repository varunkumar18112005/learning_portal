---
slug: lookup-functions
summary: "Find a value in another table with XLOOKUP and VLOOKUP."
difficulty: beginner
minutes: 40
prerequisites: [conditional-formulas]
visualizations: []
next: pivot-tables
tags: [xlookup, vlookup, index match, lookup, approximate match, joins, excel]
practice:
  - q: "Orders has ProductID in column B; Products table has ProductID and Price. Write an XLOOKUP for the price that shows 'Not found' for unknown IDs."
    solution: "=XLOOKUP(B2, Products[ProductID], Products[Price], \"Not found\")"
  - q: "Why does =VLOOKUP(B2, Products!A:D, 3) often return wrong results?"
    solution: "The 4th argument is omitted, so it defaults to TRUE (approximate match), which assumes the first column is sorted and returns the nearest smaller value instead of an exact match. Always use FALSE (or 0) for exact matches — or use XLOOKUP, which defaults to exact."
  - q: "Commission tiers: 0 → 2%, 10,000 → 4%, 50,000 → 6%. Write a formula giving the rate for sales in B2, with thresholds in Tiers[From] and rates in Tiers[Rate]."
    solution: "=XLOOKUP(B2, Tiers[From], Tiers[Rate], , -1) — match_mode -1 returns the exact match or the next smaller threshold. Legacy: =VLOOKUP(B2, Tiers, 2, TRUE) with thresholds sorted ascending."
interview:
  - q: "Compare VLOOKUP, INDEX/MATCH and XLOOKUP."
    a: "VLOOKUP searches the first column of a range and returns a column by number; it can't look left, breaks when columns are inserted, and defaults to approximate match. INDEX/MATCH separates the lookup column from the return column, so it can look left and is robust to column changes. XLOOKUP (Excel 365, Google Sheets) combines these benefits with a simpler syntax, exact match by default, a built-in 'if not found' value, search direction and approximate-match modes, and can return multiple columns."
  - q: "How does a lookup relate to a SQL join?"
    a: "A lookup brings a value from a reference table into each row of a main table by key — like a LEFT JOIN where the main table is on the left. The differences: a lookup returns only the first match (silently ignoring duplicates in the lookup table), whereas a join returns all matches (and can duplicate rows). Missing keys give #N/A (or the not-found value) instead of NULL."
quiz:
  - kind: mcq
    prompt: "XLOOKUP's default match type is:"
    options: ["Approximate", "Exact", "Wildcard", "Binary search"]
    answer: 1
    explanation: "Unlike VLOOKUP, which defaults to approximate."
  - kind: mcq
    prompt: "Which can look up a value to the LEFT of the search column?"
    options: ["VLOOKUP only", "INDEX/MATCH and XLOOKUP", "HLOOKUP", "None"]
    answer: 1
    explanation: "VLOOKUP only returns columns to the right."
  - kind: mcq
    prompt: "If the lookup table contains the key twice, a lookup returns:"
    options: ["Both values", "An error", "The first match", "The sum"]
    answer: 2
    explanation: "Duplicates are silently ignored — check keys are unique."
  - kind: mcq
    prompt: "#N/A from a lookup most often means:"
    options: ["Division by zero", "The key wasn't found (often due to spaces or number/text mismatch)", "The formula is too long", "The sheet is protected"]
    answer: 1
    explanation: "Check TRIM and data types."
---

## [overview] What are lookups?
A **lookup** finds something in another table.

You have a list of orders with only item names. The prices are in a second table. You could search for each price by hand, but a lookup does it for you:

`=XLOOKUP(A2, items, prices, "not found")`

Read it like this: "Take the name in A2, find it in the list of items, and give me the price from the same row. If it is not there, write *not found*."

Older files use `VLOOKUP`, which does the same job with more limits.

## [why] Why they matter

Lookups are the spreadsheet version of **joins**. Without them, analysts copy and paste values between sheets by hand — slow and error-prone. With them, a sales table can be enriched with product categories, costs and targets automatically, and enriched tables feed pivot tables and dashboards.

## [intuition] Looking up a phone number

You know a person's name (the **lookup value**). You scan the names column in the phone book (the **lookup array**) until you find it, then read across to the number column (the **return array**).

```text
=XLOOKUP(name, PhoneBook[Name], PhoneBook[Number], "not listed")
```

Problems arise when:
- the name is spelled slightly differently ("Ana Silva " with a trailing space) → not found,
- two people share a name → you get the first one only,
- you assume the book is sorted when it isn't (approximate matches).

## [technical] The functions
### More detail about this topic

Data usually lives in several tables: orders, products, customers, regions. A **lookup** brings a value from one table into another using a shared **key**:

- the **price** of each order line from the products table,
- the **region manager** for each customer's region,
- the **commission rate** for a sales amount from a tier table.

Main functions:
- **XLOOKUP** — modern, flexible (Excel 365/2021, Google Sheets).
- **VLOOKUP** / **HLOOKUP** — legacy, still everywhere.
- **INDEX + MATCH** — classic flexible combination.


### XLOOKUP
```text
=XLOOKUP(lookup_value, lookup_array, return_array, [if_not_found], [match_mode], [search_mode])
```
- `match_mode`: `0` exact (default), `-1` exact or next smaller, `1` exact or next larger, `2` wildcard.
- `search_mode`: `1` first-to-last (default), `-1` last-to-first (e.g. latest price).
- `return_array` can span several columns → returns several values at once.

### VLOOKUP
```text
=VLOOKUP(lookup_value, table, col_index, [range_lookup])
```
- Searches the **first column** of `table`, returns column number `col_index`.
- **Always pass `FALSE`** for exact matches — the default `TRUE` is approximate.
- Can't look left; inserting a column into `table` shifts `col_index` and silently breaks results.

### INDEX + MATCH
```text
=INDEX(Products[Price], MATCH(B2, Products[ProductID], 0))
```
- `MATCH` finds the position; `INDEX` returns the value at that position.
- Two-way lookup: `=INDEX(grid, MATCH(row_key, row_headers, 0), MATCH(col_key, col_headers, 0))`.

### Approximate (range) lookups
For bands and tiers, store the **lower bound** of each band, sorted ascending:

| From | Rate |
|---|---|
| 0 | 2% |
| 10,000 | 4% |
| 50,000 | 6% |

`=XLOOKUP(sales, Tiers[From], Tiers[Rate], , -1)` returns the rate of the largest threshold ≤ sales.

### Lookups vs joins
| | Spreadsheet lookup | SQL LEFT JOIN |
|---|---|---|
| Missing key | `#N/A` / not-found value | NULL |
| Duplicate keys in lookup table | **first match only** (silent) | all matches (rows multiply) |
| Many columns | one formula per column (or XLOOKUP array) | all columns at once |

Before relying on a lookup, check that keys in the lookup table are **unique** (`=COUNTIF(Products[ProductID], A2)>1` flags duplicates) and that all main-table keys were found (`=COUNTIF(Orders[Price], "Not found")`).

## [simple] A simple program to start with

A lookup finds a value in another table.

```python
prices = {"pen": 10, "book": 50}

for item in ["book", "pen", "lamp"]:
    print(item, "->", prices.get(item, "not found"))
```

```output
book -> 50
pen -> 10
lamp -> not found
```

**What it does:** In a spreadsheet you write `=XLOOKUP(A2, items, prices, "not found")`. It searches for the item in the first column and returns the price next to it.

## [example] Worked example: enriching an orders table

1. `Orders`: OrderID, ProductID, Qty, SalesRep.
2. `Products`: ProductID, Category, Price, Cost.
3. `Tiers`: commission thresholds.

```text
Category   =XLOOKUP([@ProductID], Products[ProductID], Products[Category], "Unknown")
Revenue    =[@Qty] * XLOOKUP([@ProductID], Products[ProductID], Products[Price])
Margin     =[@Revenue] - [@Qty] * XLOOKUP([@ProductID], Products[ProductID], Products[Cost])
Rep total  =SUMIFS(Orders[Revenue], Orders[SalesRep], [@SalesRep])
Commission =[@[Rep total]] * XLOOKUP([@[Rep total]], Tiers[From], Tiers[Rate], , -1)
```

Then check: how many "Unknown" categories? Are ProductIDs unique in Products?

## [python_full] Full program (longer)

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5, 6],
    "product_id": ["P1", "P2", "P3", "P1", "P9", " P2"],   # P9 unknown, " P2" has a stray space
    "qty": [2, 1, 5, 3, 1, 2],
    "rep": ["Ana", "Ben", "Ana", "Chloe", "Ben", "Chloe"],
})
products = pd.DataFrame({
    "product_id": ["P1", "P2", "P3", "P3"],               # P3 duplicated with different prices!
    "category": ["Chairs", "Desks", "Lamps", "Lamps"],
    "price": [80.0, 240.0, 35.0, 39.0],
})

# Check 1: unique keys in the lookup table (a lookup would silently take the first)
dupes = products[products["product_id"].duplicated(keep=False)]
print("Duplicate keys in products:\n", dupes, "\n")

# XLOOKUP behaviour = left merge on the FIRST match per key
first_match = products.drop_duplicates("product_id", keep="first")
enriched = orders.merge(first_match, on="product_id", how="left", indicator=True)
print("Not found (would be #N/A):", enriched.loc[enriched["_merge"] == "left_only", "product_id"].tolist())

# Fix the stray space (TRIM) and re-run
orders["product_id"] = orders["product_id"].str.strip()
enriched = orders.merge(first_match, on="product_id", how="left")
enriched["revenue"] = enriched["qty"] * enriched["price"]
print(enriched[["order_id", "product_id", "category", "price", "revenue"]], "\n")

# A SQL-style join WITHOUT de-duplication multiplies rows
joined = orders.merge(products, on="product_id", how="left")
print("Rows after lookup:", len(enriched), "| rows after raw join:", len(joined))

# Approximate match: commission tiers (XLOOKUP match_mode -1)
tiers = pd.DataFrame({"from": [0.0, 300.0, 600.0], "rate": [0.02, 0.04, 0.06]})
rep_totals = enriched.groupby("rep")["revenue"].sum().reset_index().sort_values("revenue")
rep_totals = pd.merge_asof(rep_totals, tiers, left_on="revenue", right_on="from")
rep_totals["commission"] = (rep_totals["revenue"] * rep_totals["rate"]).round(2)
print(rep_totals)
```

The output shows three classic lookup problems in miniature: an **unknown key** (P9), a key that only *looks* missing because of a **stray space**, and a **duplicate key** in the lookup table — where a lookup silently picks the first price while a join duplicates the order row. `merge_asof` performs the "largest threshold ≤ value" lookup used for tiers.

## [mistakes] Common mistakes

- **VLOOKUP without `FALSE`** — approximate match on unsorted data returns wrong values with no error.
- **Hard-coded column numbers** in VLOOKUP that break when columns move.
- **Number vs text keys** — `1001` (number) never matches `"1001"` (text).
- **Hidden spaces** — use `TRIM` on keys.
- **Duplicate keys** in the lookup table — the first match wins silently.
- **Hiding `#N/A` with IFERROR** without counting how many rows failed.

## [summary] Summary
- A lookup brings a value from one table into another.
- Use `XLOOKUP` if you have it. For `VLOOKUP`, write `FALSE` at the end to get an exact match.
- If nothing is found, check for extra spaces and different spelling.
