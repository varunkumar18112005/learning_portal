---
slug: pandas-merge-reshape
summary: "Put tables together in Python, and change their shape."
difficulty: intermediate
minutes: 50
prerequisites: [pandas-groupby]
visualizations: []
next: da-data-cleaning
tags: [pandas, merge, join, concat, merge_asof, pivot, pivot_table, melt, stack, unstack, reshape, validate]
practice:
  - q: "Merge orders (many per customer) with customers (one per customer), keep all orders, and raise an error if customers has duplicate IDs."
    solution: "orders.merge(customers, on='customer_id', how='left', validate='many_to_one', indicator=True) — validate raises MergeError if keys on the right aren't unique; _merge shows unmatched orders ('left_only')."
  - q: "You have monthly CSVs jan.csv, feb.csv, mar.csv with the same columns. Combine them into one DataFrame with a column saying which file each row came from."
    solution: "frames = [pd.read_csv(f).assign(source=f) for f in ['jan.csv', 'feb.csv', 'mar.csv']]\nall_months = pd.concat(frames, ignore_index=True)"
  - q: "Turn a wide table (store, Jan, Feb, Mar) into long format, then back to wide."
    solution: "long = wide.melt(id_vars='store', var_name='month', value_name='sales')\nwide_again = long.pivot(index='store', columns='month', values='sales') — use pivot_table(aggfunc='sum') if there could be duplicate store-month pairs."
interview:
  - q: "How do you make sure a merge didn't duplicate or drop rows?"
    a: "Know the expected relationship and pass validate='one_to_one' / 'many_to_one' so pandas raises on unexpected duplicate keys; use indicator=True and inspect value_counts of _merge for unmatched rows; compare row counts and key totals before and after; check key dtypes and normalise strings (strip, case) first. After merging, verify that sums of the left table's measures are unchanged."
  - q: "What's the difference between pivot and pivot_table?"
    a: "pivot only reshapes — it requires unique index/column combinations and raises if there are duplicates. pivot_table also aggregates duplicates with aggfunc (sum, mean, count…), supports fill_value and margins (totals), so it's the spreadsheet-style pivot. melt is the inverse operation (wide → long)."
quiz:
  - kind: mcq
    prompt: "A left merge of 1,000 orders onto a customer table returns 1,050 rows. Most likely:"
    options: ["Some orders had no customer", "Some customer IDs appear more than once in the customer table", "The merge was inner", "Pandas bug"]
    answer: 1
    explanation: "Duplicate right-side keys multiply matching left rows."
  - kind: mcq
    prompt: "pd.concat([df1, df2]) by default:"
    options: ["Joins on keys", "Stacks rows (axis=0)", "Stacks columns", "Removes duplicates"]
    answer: 1
    explanation: "axis=1 places frames side by side, aligned on index."
  - kind: mcq
    prompt: "melt converts:"
    options: ["Long to wide", "Wide to long", "Strings to numbers", "Dates to periods"]
    answer: 1
    explanation: "pivot/pivot_table go the other way."
  - kind: mcq
    prompt: "merge_asof is useful for:"
    options: ["Exact key matches only", "Matching each row to the most recent row in another table by time (e.g. the price valid at order time)", "Concatenating files", "Removing duplicates"]
    answer: 1
    explanation: "Both frames must be sorted by the 'on' key."
---

## [overview] Combining and reshaping data
Your data is often in several tables, or in the wrong shape. pandas can fix both:

- `merge` puts two tables **side by side**, using a shared column. It is a join.
- `concat` puts tables **on top of each other**, such as January and then February.
- `melt` turns columns into rows, and `pivot` turns rows into columns.

First ask yourself: do I need more columns, more rows or another shape?

## [why] Why it matters

Most analysis errors in Python come from merges: duplicated rows inflate revenue; unmatched keys silently become NaN; mismatched dtypes match nothing. Reshaping errors are subtler — a pivot that silently averages duplicates, or a wide table that can't be plotted or grouped. Knowing the tools and their **validation options** prevents both.

## [intuition] Zips and folds

- **merge** is a zip: two tables are fastened together where their keys match.
- **concat** is a stack: same-shaped tables are piled on top of each other (or placed side by side).
- **melt** unfolds a wide table into a long list of (id, variable, value) rows; **pivot** folds it back.

Before zipping, ask: *for each key, how many rows are on each side?* That determines the output.

## [technical] The functions
### More detail about this topic

Analysis data rarely arrives in one perfectly shaped table. You need to:

- **Combine** tables: add customer attributes to orders (`merge`), stack monthly files (`concat`), attach the price valid at each order time (`merge_asof`).
- **Reshape** tables: wide ↔ long (`melt`, `pivot`, `pivot_table`, `stack`, `unstack`), two-way counts (`crosstab`).

These are pandas' versions of SQL joins and UNION, and spreadsheet lookups, unpivots and pivot tables.


### merge
```pysnippet
orders.merge(customers, on="customer_id", how="left",
             validate="many_to_one", indicator=True, suffixes=("", "_cust"))
```
- `how`: `inner`, `left`, `right`, `outer`, `cross`.
- `on` / `left_on` + `right_on` / `left_index=True`.
- **`validate`**: `one_to_one`, `one_to_many`, `many_to_one`, `many_to_many` — raises on violations.
- **`indicator=True`**: `_merge` column with `both`, `left_only`, `right_only`.
- Keys must share dtype (`int` vs `str` won't match); normalise text keys first.

### join
`df.join(other, how="left")` — merge on the index; convenient after groupby results.

### concat
- `pd.concat([jan, feb, mar], ignore_index=True)` — stack rows; columns aligned by name (missing → NaN).
- `pd.concat([a, b], axis=1)` — side by side, aligned on index.
- `keys=` to label sources.

### merge_asof
Nearest-key join for time: each order gets the latest price **at or before** its timestamp. Both inputs sorted by the key; `by="product_id"` to match within groups; `direction="backward"|"forward"|"nearest"`, `tolerance=pd.Timedelta("7D")`.

### Reshaping
| Function | Direction | Notes |
|---|---|---|
| `melt(id_vars, value_vars)` | wide → long | unpivot |
| `pivot(index, columns, values)` | long → wide | fails on duplicates |
| `pivot_table(..., aggfunc, fill_value, margins)` | long → wide | aggregates duplicates |
| `stack()` / `unstack()` | columns ↔ index level | for MultiIndex |
| `crosstab(a, b, normalize=...)` | counts/shares | two categorical variables |
| `wide_to_long` | wide with stub names → long | e.g. sales_2023, sales_2024 |

### Validation checklist
1. Row counts before/after; expected relationship (`validate`).
2. Unmatched keys (`indicator`).
3. Totals of left-table measures unchanged after a left merge.
4. No unexpected NaN in merged columns.

## [simple] A simple program to start with

`merge` puts two tables together with a shared column.

```python
import pandas as pd

orders = pd.DataFrame({"customer": [1, 2, 1], "amount": [100, 50, 30]})
names = pd.DataFrame({"customer": [1, 2], "name": ["Asha", "Ben"]})

both = orders.merge(names, on="customer")
print(both)
print(both.groupby("name")["amount"].sum())
```

```output
   customer  amount  name
0         1     100  Asha
1         2      50   Ben
2         1      30  Asha
name
Asha    130
Ben      50
Name: amount, dtype: int64
```

**What it does:** The orders have only customer numbers. After the merge, each order also has a name, so the report is easy to read.

## [example] Worked example: building an analysis table

Inputs: `orders` (order_id, customer_id, product_id, ts, qty), `customers` (customer_id, segment) — with an accidental duplicate, `prices` (product_id, valid_from, price) with price changes over time, and monthly `targets` in wide format.

Steps:
1. `validate` catches the duplicate customer; deduplicate and re-merge.
2. `merge_asof` attaches the price valid at each order time.
3. Revenue per segment per month via `pivot_table`.
4. Melt the wide targets and merge them to compare actual vs target.

## [python_full] Full program (longer)

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id": [1, 2, 3, 4, 5, 6],
    "customer_id": [10, 11, 10, 12, 13, 11],
    "product_id": ["P1", "P1", "P2", "P1", "P2", "P2"],
    "ts": pd.to_datetime(["2024-01-05", "2024-01-20", "2024-02-03", "2024-02-15", "2024-03-01", "2024-03-10"]),
    "qty": [2, 1, 3, 1, 2, 4],
})
customers = pd.DataFrame({"customer_id": [10, 11, 11, 12], "segment": ["Retail", "Business", "Business", "Retail"]})
prices = pd.DataFrame({
    "product_id": ["P1", "P1", "P2", "P2"],
    "valid_from": pd.to_datetime(["2023-12-01", "2024-02-01", "2023-12-01", "2024-03-05"]),
    "price": [10.0, 12.0, 25.0, 22.0],
})
targets_wide = pd.DataFrame({"segment": ["Retail", "Business"], "2024-01": [40, 20], "2024-02": [60, 30], "2024-03": [50, 80]})

# 1. validate catches the duplicate customer row
try:
    orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
except pd.errors.MergeError as e:
    print("MergeError:", str(e).splitlines()[0])
customers = customers.drop_duplicates("customer_id")
df = orders.merge(customers, on="customer_id", how="left", validate="many_to_one", indicator=True)
print("Match status:", df["_merge"].value_counts().to_dict(), "| rows:", len(orders), "->", len(df))
df["segment"] = df["segment"].fillna("Unknown")

# 2. merge_asof: price valid at the time of each order
df = pd.merge_asof(df.sort_values("ts"), prices.sort_values("valid_from"),
                   left_on="ts", right_on="valid_from", by="product_id", direction="backward")
df["revenue"] = df["qty"] * df["price"]
print("\n", df[["order_id", "product_id", "ts", "price", "revenue", "segment"]].to_string(index=False))

# 3. long -> wide with pivot_table
df["month"] = df["ts"].dt.strftime("%Y-%m")
actual = df.pivot_table(index="segment", columns="month", values="revenue", aggfunc="sum", fill_value=0)
print("\nActual revenue:\n", actual)

# 4. wide targets -> long, then compare actual vs target
targets = targets_wide.melt(id_vars="segment", var_name="month", value_name="target")
actual_long = actual.reset_index().melt(id_vars="segment", var_name="month", value_name="actual")
cmp = targets.merge(actual_long, on=["segment", "month"], how="left", validate="one_to_one")
unassigned = actual_long.loc[actual_long["segment"] == "Unknown", "actual"].sum()
cmp["vs_target_%"] = (100 * (cmp["actual"] / cmp["target"] - 1)).round(1)
print("\n", cmp.sort_values(["segment", "month"]).to_string(index=False))
print(f"Revenue with no segment (not in any target): {unassigned}")

# concat: stacking monthly extracts with a source label
jan, feb = df[df["month"] == "2024-01"], df[df["month"] == "2024-02"]
stacked = pd.concat([jan, feb], keys=["jan_file", "feb_file"]).reset_index(level=0).rename(columns={"level_0": "source"})
print("\nStacked rows by source:", stacked["source"].value_counts().to_dict())
```

The run shows the safety net working: `validate` refuses the merge while customer 11 is duplicated (without it, order rows for that customer would double). `indicator` reveals customer 13 has no record, so their order is kept under "Unknown" rather than vanishing. `merge_asof` charges order 4 the new P1 price of 12 (valid from 1 February) and order 6 the reduced P2 price, while earlier orders keep the old prices. Melting the wide targets makes them joinable to the actuals; the revenue from the unknown customer is reported separately rather than compared with a target that doesn't exist.

## [mistakes] Common mistakes

- **Merging without `validate`** — duplicate keys silently multiply rows.
- **Inner merges that drop unmatched rows** when you needed a left merge.
- **Key dtype mismatches** (`"10"` vs `10`) and untrimmed strings.
- **`pivot` on duplicated keys** (error) or `pivot_table` silently averaging duplicates (default aggfunc is mean).
- **Overlapping column names** creating `_x`/`_y` suffixes — set `suffixes` deliberately.
- **merge_asof on unsorted data** (error) or without `by=`, matching other products' prices.

## [summary] Summary
- `merge` adds columns from another table, and `concat` adds rows.
- `melt` makes a table longer, and `pivot` makes it wider.
- Count the rows after a merge. If there are more than you expect, a value is repeated.
