---
slug: pandas
summary: pandas is the standard tool for loading, cleaning, transforming and analysing tabular data in Python. Master DataFrames, selection with loc/iloc, boolean filtering, groupby, merges, missing values and vectorised operations — the daily work of data preparation.
difficulty: beginner
minutes: 50
prerequisites: [numpy, python-collections]
visualizations: []
next: matplotlib
tags: [pandas, dataframe, series, groupby, merge, loc, iloc, data wrangling, missing values]
practice:
  - q: "From a DataFrame df with columns ['user', 'country', 'amount'], compute total and average amount per country, sorted by total descending."
    solution: "df.groupby('country')['amount'].agg(total='sum', average='mean').sort_values('total', ascending=False)"
  - q: "Select rows where amount > 100 and country is either 'DE' or 'FR', keeping only the user and amount columns."
    solution: "df.loc[(df['amount'] > 100) & df['country'].isin(['DE', 'FR']), ['user', 'amount']]"
  - q: "You merge orders (100,000 rows) with customers on customer_id and get 130,000 rows. What happened and how do you detect it?"
    solution: "customers has duplicate customer_id values, so the merge multiplied matching orders (many-to-many). Check with customers['customer_id'].duplicated().sum(), and use df.merge(..., validate='many_to_one') so pandas raises an error if the right side isn't unique."
interview:
  - q: "What's the difference between loc and iloc?"
    a: "loc selects by labels (index labels and column names) and boolean masks; slices with loc include the end label. iloc selects by integer position, like Python/NumPy, with exclusive slice ends. Using df[...] chains can be ambiguous; prefer explicit .loc/.iloc, especially for assignment, to avoid SettingWithCopyWarning."
  - q: "Why are vectorised pandas operations faster than apply or iterrows?"
    a: "Vectorised operations (df['a'] * df['b'], .str methods, np.where, groupby aggregations) run in compiled code over whole columns stored as contiguous NumPy/Arrow arrays. apply(axis=1) and iterrows call a Python function per row, creating Series objects each time — often 100–1000× slower. Use vectorised expressions, np.select for conditional logic, merges instead of row-wise lookups, and groupby/transform instead of loops."
quiz:
  - kind: mcq
    prompt: "df.groupby('label')['score'].mean() returns:"
    options: ["One mean for the whole column", "The mean score for each label", "A filtered DataFrame", "The labels sorted"]
    answer: 1
    explanation: "Split by label, apply mean, combine."
  - kind: mcq
    prompt: "Which selects the first 5 rows by position?"
    options: ["df.loc[0:5]", "df.iloc[:5]", "df[5]", "df.head(-5)"]
    answer: 1
    explanation: "iloc is positional; head(5) also works."
  - kind: mcq
    prompt: "df['x'].isna().mean() gives:"
    options: ["The mean of x", "The fraction of missing values in x", "The count of rows", "An error"]
    answer: 1
    explanation: "Booleans average to a fraction."
  - kind: mcq
    prompt: "To combine conditions in a boolean filter you use:"
    options: ["and / or", "& / | with parentheses", "&& / ||", "+ / -"]
    answer: 1
    explanation: "Element-wise operators."
  - kind: mcq
    prompt: "groupby(...).transform('mean') differs from .agg('mean') because it:"
    options: ["Returns one row per group", "Returns a result aligned to the original rows", "Sorts the groups", "Drops missing values"]
    answer: 1
    explanation: "Useful for features like 'user's average spend' on each row."
---

## [overview] What is pandas?

**pandas** is Python's library for **tabular data**. Its two core structures:

- **Series**: a one-dimensional labelled array (one column).
- **DataFrame**: a two-dimensional table of columns, each a Series sharing a row **index**.

```pysnippet
import pandas as pd
df = pd.read_csv("transactions.csv")
df.head()           # first rows
df.info()           # columns, dtypes, non-null counts
df.describe()       # summary statistics
```

pandas handles reading/writing (CSV, Parquet, JSON, SQL, Excel), selecting and filtering, cleaning, reshaping, grouping and aggregating, joining tables, and time series.

## [why] Why this matters for AI engineers

- Most real-world ML starts with **tabular data**: logs, transactions, user tables, labelled datasets, evaluation results.
- **Feature engineering** (aggregations per user, ratios, date features) is mostly pandas.
- **EDA** — distributions, missing values, correlations, class balance — starts with pandas.
- **LLM evaluation results** (prompt, response, score, latency, cost) are naturally analysed as DataFrames.
- It integrates with NumPy, scikit-learn, matplotlib/seaborn and Parquet/Arrow.

## [intuition] The intuition

A DataFrame is a spreadsheet you control with code: columns have names and types, rows have an index, and instead of dragging formulas you write one expression that applies to an entire column at once. `groupby` is a pivot table; `merge` is a VLOOKUP that works properly.

## [technical] How it works

### Creating and inspecting

```pysnippet
df = pd.DataFrame({"user": ["a", "b", "c"], "age": [25, 32, 41], "spend": [120.0, 80.5, None]})
df.shape, df.columns, df.dtypes, df.index
df["age"].value_counts(), df["spend"].isna().sum()
```

### Selecting

```pysnippet
df["age"]                          # one column → Series
df[["user", "age"]]                # several columns → DataFrame
df.loc[0, "age"]                   # by label
df.loc[df["age"] > 30, ["user"]]   # boolean mask + columns
df.iloc[:2, 1:]                    # by position
df.query("age > 30 and spend > 50")
```

Use `.loc[...] = value` for assignment to avoid the chained-assignment pitfall (`df[df.a > 0]["b"] = 1` may modify a copy).

### Transforming columns (vectorised)

```pysnippet
df["spend_per_year"] = df["spend"] / df["age"]
df["tier"] = np.where(df["spend"] > 100, "high", "low")
df["name_len"] = df["user"].str.len()                 # .str for strings
df["signup"] = pd.to_datetime(df["signup"])
df["month"] = df["signup"].dt.month   # .dt for dates
df = df.assign(log_spend=np.log1p(df["spend"]))
```

### Missing values

`isna()`, `notna()`, `dropna(subset=[...])`, `fillna(value)` or `fillna(df[col].median())`. pandas uses `NaN` (and `pd.NA` for nullable dtypes).

### Grouping: split–apply–combine

```pysnippet
df.groupby("country")["spend"].agg(["count", "mean", "sum"])
df.groupby(["country", "device"]).agg(users=("user", "nunique"), revenue=("spend", "sum"))
df["user_avg"] = df.groupby("user")["spend"].transform("mean")   # aligned back to rows
```

### Combining tables

```pysnippet
orders.merge(customers, on="customer_id", how="left", validate="many_to_one")
pd.concat([df_2023, df_2024], ignore_index=True)
```

`how`: `inner`, `left`, `right`, `outer`. Always check row counts after merges.

### Reshaping

`pivot_table(index=..., columns=..., values=..., aggfunc=...)`, `melt` (wide → long), `stack`/`unstack`, `explode` (list column → rows).

### Sorting, ranking, dedup

`sort_values(["a", "b"], ascending=[True, False])`, `rank()`, `drop_duplicates(subset=[...])`, `nlargest(k, col)`.

### Performance and memory

- Vectorise; avoid `iterrows` and row-wise `apply`.
- Use `category` dtype for repeated strings, smaller numeric dtypes, Parquet instead of CSV, and `usecols` when reading.
- For data larger than memory: chunked reading, Polars, DuckDB or Spark.

## [simple] A simple program to start with

Pandas works with tables, like a spreadsheet inside Python.

```python
import pandas as pd

students = pd.DataFrame({
    "name": ["Asha", "Ben", "Chen"],
    "marks": [80, 35, 90],
})
print(students)
print("Average:", round(students["marks"].mean(), 1))
print(students[students["marks"] >= 40])
```

```output
   name  marks
0  Asha     80
1   Ben     35
2  Chen     90
Average: 68.3
   name  marks
0  Asha     80
2  Chen     90
```

**What it does:**

- `pd.DataFrame` makes the table. Each name in the dictionary is a column.
- `students["marks"]` takes one column.
- The last line keeps only the rows with 40 marks or more.

## [example] Worked example: customer features

Transactions table: `customer_id, date, amount`.

1. `df["date"] = pd.to_datetime(df["date"])`.
2. Per-customer features:
   ```pysnippet
   feats = df.groupby("customer_id").agg(
       n_orders=("amount", "size"),
       total=("amount", "sum"),
       avg=("amount", "mean"),
       last=("date", "max"),
   )
   feats["days_since_last"] = (pd.Timestamp("2024-12-31") - feats["last"]).dt.days
   ```
3. Merge onto the labelled customer table with `validate="one_to_one"`.
4. Check `feats.isna().sum()` and distributions before training.

Each step is a whole-column operation: millions of transactions are processed in seconds.

## [python] Programs for pandas

All of these use a small table of orders.

### Create a table and look at it

```python
import pandas as pd

orders = pd.DataFrame({
    "customer": ["Asha", "Ben", "Asha", "Chen", "Ben"],
    "city": ["Chennai", "Delhi", "Chennai", "Mumbai", "Delhi"],
    "amount": [250, 100, 400, 150, 300],
})

print(orders.head(3))
print(orders.shape)
print(orders["amount"].describe())
```

```output
  customer     city  amount
0     Asha  Chennai     250
1      Ben    Delhi     100
2     Asha  Chennai     400
(5, 3)
count      5.000000
mean     240.000000
std      119.373364
min      100.000000
25%      150.000000
50%      250.000000
75%      300.000000
max      400.000000
Name: amount, dtype: float64
```

With real data you would start with `orders = pd.read_csv("orders.csv")`.

### Select columns and filter rows

```python
import pandas as pd

orders = pd.DataFrame({
    "customer": ["Asha", "Ben", "Asha", "Chen", "Ben"],
    "city": ["Chennai", "Delhi", "Chennai", "Mumbai", "Delhi"],
    "amount": [250, 100, 400, 150, 300],
})

print(orders[["customer", "amount"]])
print(orders[orders["amount"] > 200])
print(orders[(orders["amount"] > 200) & (orders["city"] == "Delhi")])
```

```output
  customer  amount
0     Asha     250
1      Ben     100
2     Asha     400
3     Chen     150
4      Ben     300
  customer     city  amount
0     Asha  Chennai     250
2     Asha  Chennai     400
4      Ben    Delhi     300
  customer   city  amount
4      Ben  Delhi     300
```

Double brackets choose several columns. A condition in the brackets keeps only the matching rows. Use `&` for "and".

### Add a column and sort

```python
import pandas as pd

orders = pd.DataFrame({
    "item": ["pen", "bag", "lamp"],
    "price": [10, 750, 320],
    "quantity": [12, 1, 2],
})

orders["total"] = orders["price"] * orders["quantity"]
print(orders.sort_values("total", ascending=False))
```

```output
   item  price  quantity  total
1   bag    750         1    750
2  lamp    320         2    640
0   pen     10        12    120
```

`price * quantity` is worked out for every row. `ascending=False` puts the largest total first.

### Group and summarise

```python
import pandas as pd

orders = pd.DataFrame({
    "customer": ["Asha", "Ben", "Asha", "Chen", "Ben"],
    "amount": [250, 100, 400, 150, 300],
})

summary = orders.groupby("customer")["amount"].agg(["count", "sum", "mean"])
print(summary)
```

```output
          count  sum   mean
customer                   
Asha          2  650  325.0
Ben           2  400  200.0
Chen          1  150  150.0
```

Rows with the same customer go together. For each customer you see how many orders, the sum and the average.

### Find and fill missing values

```python
import pandas as pd

marks = pd.DataFrame({
    "name": ["Asha", "Ben", "Chen"],
    "marks": [80, None, 90],
})

print(marks["marks"].isna().sum(), "missing")

marks["marks"] = marks["marks"].fillna(marks["marks"].mean())
print(marks)
```

```output
1 missing
   name  marks
0  Asha   80.0
1   Ben   85.0
2  Chen   90.0
```

One mark is missing. We fill it with the average of the other two: (80 + 90) / 2 = 85.

### Join two tables

```python
import pandas as pd

orders = pd.DataFrame({"customer_id": [1, 2, 1], "amount": [250, 100, 400]})
customers = pd.DataFrame({"customer_id": [1, 2], "name": ["Asha", "Ben"]})

print(orders.merge(customers, on="customer_id", how="left"))
```

```output
   customer_id  amount  name
0            1     250  Asha
1            2     100   Ben
2            1     400  Asha
```

Pandas looks for the same `customer_id` in both tables and adds the name to each order.

### Work with dates

```python
import pandas as pd

sales = pd.DataFrame({
    "date": ["2025-01-05", "2025-01-20", "2025-02-03"],
    "amount": [200, 150, 500],
})

sales["date"] = pd.to_datetime(sales["date"])
sales["month"] = sales["date"].dt.strftime("%b")
print(sales.groupby("month")["amount"].sum())
```

```output
month
Feb    500
Jan    350
Name: amount, dtype: int64
```

`to_datetime` turns text into real dates. After that, `.dt.strftime("%b")` can take out the month.

## [mistakes] Common mistakes

- **Chained assignment** (`df[mask]["col"] = x`) that silently doesn't update `df`; use `.loc`.
- **Row-wise `apply`/`iterrows`** where vectorised operations exist.
- **Merges that duplicate rows** because keys aren't unique; use `validate=` and check shapes.
- **Ignoring dtypes**: numbers read as strings, dates as objects.
- **Filling missing values using statistics from the whole dataset** before the train/test split (leakage).
- **Using `and`/`or` in filters** instead of `&`/`|` with parentheses.

## [summary] Key takeaways

- DataFrames are labelled tables of typed columns; Series are single columns.
- Select with `.loc` (labels/masks) and `.iloc` (positions); filter with boolean masks.
- `groupby` + `agg`/`transform`, `merge`, and `pivot_table` cover most feature engineering.
- Stay vectorised, watch dtypes and memory, and validate merges.
