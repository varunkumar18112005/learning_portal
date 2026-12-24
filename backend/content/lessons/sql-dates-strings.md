---
slug: sql-dates-strings
summary: Handling dates, times and text in SQL — date types and time zones, truncating to day/week/month, date arithmetic and differences, extracting parts, calendar tables, half-open ranges; and string functions for cleaning, parsing, pattern matching and concatenation, with dialect differences (SQLite, PostgreSQL, BigQuery, SQL Server).
difficulty: intermediate
minutes: 45
prerequisites: [sql-conditional-logic]
visualizations: []
next: sql-query-performance
tags: [sql, dates, timestamps, date_trunc, strftime, time zones, string functions, substr, replace, trim, regex, calendar table]
practice:
  - q: "Count orders per ISO week starting Monday for 2024 in PostgreSQL."
    solution: "SELECT DATE_TRUNC('week', order_ts)::date AS week_start, COUNT(*)\nFROM orders\nWHERE order_ts >= '2024-01-01' AND order_ts < '2025-01-01'\nGROUP BY 1 ORDER BY 1;   -- DATE_TRUNC('week') starts weeks on Monday"
  - q: "Compute days between signup and first order for each customer (SQLite)."
    solution: "SELECT c.customer_id,\n       JULIANDAY(MIN(o.order_date)) - JULIANDAY(c.signup_date) AS days_to_first_order\nFROM customers c JOIN orders o USING (customer_id)\nGROUP BY c.customer_id, c.signup_date;\n-- PostgreSQL: MIN(o.order_date) - c.signup_date; BigQuery: DATE_DIFF(MIN(o.order_date), c.signup_date, DAY)"
  - q: "Extract the domain from emails and count customers per domain, ignoring case and spaces."
    solution: "SELECT LOWER(TRIM(SUBSTR(email, INSTR(email, '@') + 1))) AS domain, COUNT(*)\nFROM customers GROUP BY domain ORDER BY 2 DESC;\n-- PostgreSQL: SPLIT_PART(LOWER(TRIM(email)), '@', 2)"
interview:
  - q: "How do you handle time zones in analytics queries?"
    a: "Store timestamps in UTC, and convert to the business's local time zone before truncating to days or computing hour-of-day — otherwise orders late in the evening land on the wrong date and daily totals don't match the business's view. Use the database's conversion functions (AT TIME ZONE in PostgreSQL, DATETIME(ts, 'Europe/London') in BigQuery) with named zones so daylight saving time is handled, and be explicit about which zone each report uses."
  - q: "Why use a calendar (date dimension) table?"
    a: "It provides one row per date with attributes like weekday, ISO week, month, fiscal period, holiday flags and working-day flags. Joining facts to it makes period reporting consistent, fills gaps (days without sales still appear), and moves complex date logic (fiscal calendars, holidays) out of every query into one governed table."
quiz:
  - kind: mcq
    prompt: "In PostgreSQL, DATE_TRUNC('month', TIMESTAMP '2024-03-17 14:05') returns:"
    options: ["2024-03-17", "2024-03-01 00:00:00", "2024-03-31", "March"]
    answer: 1
    explanation: "It truncates to the start of the period."
  - kind: mcq
    prompt: "Why might daily revenue in UTC differ from the shop's local daily revenue?"
    options: ["UTC is less accurate", "Orders near midnight fall on different calendar dates in different time zones", "Revenue is stored in UTC", "It can't differ"]
    answer: 1
    explanation: "Convert before truncating to dates."
  - kind: mcq
    prompt: "In SQLite, strftime('%Y-%m', '2024-03-17') returns:"
    options: ["2024-03", "03-2024", "2024", "17"]
    answer: 0
    explanation: "strftime formats dates as text."
  - kind: mcq
    prompt: "Which predicate is best for 'all of March 2024' on a timestamp column?"
    options: ["ts BETWEEN '2024-03-01' AND '2024-03-31'", "ts >= '2024-03-01' AND ts < '2024-04-01'", "MONTH(ts) = 3", "ts LIKE '2024-03%'"]
    answer: 1
    explanation: "Half-open ranges include the whole last day and let the engine use indexes/partitions."
  - kind: numeric
    prompt: "SELECT LENGTH(TRIM('  SQL  ')) returns?"
    answer: 3
    tolerance: 0
    explanation: "TRIM removes leading and trailing spaces."
---

## [overview] Dates and strings: the messy reality

Almost every analysis groups by time — day, week, month — and almost every dataset contains text that needs cleaning: inconsistent case, stray spaces, codes embedded in descriptions, emails, URLs. SQL has rich functions for both, but **dialects differ** more here than anywhere else.

| Task | SQLite | PostgreSQL | BigQuery | SQL Server |
|---|---|---|---|---|
| Month start | `DATE(d, 'start of month')` | `DATE_TRUNC('month', d)` | `DATE_TRUNC(d, MONTH)` | `DATETRUNC(month, d)` (2022+) |
| Format | `strftime('%Y-%m', d)` | `TO_CHAR(d, 'YYYY-MM')` | `FORMAT_DATE('%Y-%m', d)` | `FORMAT(d, 'yyyy-MM')` |
| Add days | `DATE(d, '+7 day')` | `d + INTERVAL '7 days'` | `DATE_ADD(d, INTERVAL 7 DAY)` | `DATEADD(day, 7, d)` |
| Difference | `JULIANDAY(a) - JULIANDAY(b)` | `a - b` | `DATE_DIFF(a, b, DAY)` | `DATEDIFF(day, b, a)` |
| Part | `strftime('%w', d)` | `EXTRACT(DOW FROM d)` | `EXTRACT(DAYOFWEEK FROM d)` | `DATEPART(weekday, d)` |

## [why] Why it matters

- **Time is the most common dimension** in reports; wrong truncation or time zones produce wrong daily/weekly numbers.
- **Text is the most common source of dirty data**; "North", "north " and "NORTH" split one group into three.
- Date and string logic is where dialect differences bite — you need to recognise the patterns and look up the exact syntax for your database.

## [intuition] Dates are numbers, timestamps are points, strings are lists of characters

- A **date** is a day on the calendar; a **timestamp** is an exact instant, which corresponds to *different* dates in different time zones.
- **Truncating** maps every instant to the start of its bucket (day, week, month) — like dropping the minutes off a clock reading.
- A **string** is a sequence of characters you can slice (`SUBSTR`), search (`INSTR`/`POSITION`), clean (`TRIM`, `LOWER`) and match (`LIKE`, regex).

## [technical] Functions and patterns

### Dates and times
- **Types**: DATE, TIMESTAMP (without zone), TIMESTAMPTZ (with zone). SQLite stores dates as ISO text (`'2024-03-17 14:05:00'`) — ISO format sorts correctly as text.
- **Truncate** for grouping: day, ISO week (Monday start), month, quarter, year.
- **Extract** parts: year, month, day of week, hour — for seasonality ("orders by hour of day").
- **Arithmetic**: add intervals, differences in days/months; months have different lengths — use month-aware functions.
- **Half-open ranges**: `ts >= start AND ts < next_start`.
- **Time zones**: store UTC, convert to local before truncating; use named zones (`'Europe/London'`) so DST is handled.
- **Calendar table**: one row per date with weekday, week, month, fiscal period, holiday and working-day flags.

### Strings
| Function (SQLite / PostgreSQL) | Purpose |
|---|---|
| `LOWER`, `UPPER` | normalise case |
| `TRIM`, `LTRIM`, `RTRIM` | remove spaces |
| `LENGTH` | number of characters |
| `SUBSTR(s, start, len)` | slice (1-based) |
| `INSTR(s, sub)` / `POSITION(sub IN s)` | find |
| `REPLACE(s, a, b)` | replace |
| `s1 || s2` / `CONCAT` | concatenate (NULL || 'x' is NULL — wrap in COALESCE) |
| `SPLIT_PART(s, '@', 2)` (PG) | split by delimiter |
| `REGEXP_REPLACE`, `REGEXP_SUBSTR`/`REGEXP_EXTRACT` | regex (PG, BigQuery, Snowflake) |
| `LIKE`, `ILIKE` (PG) | patterns |

## [simple] A simple program to start with

Take the month out of a date, and change how text looks.

```python
import sqlite3

db = sqlite3.connect(":memory:")
db.execute("CREATE TABLE orders (name TEXT, day TEXT)")
db.execute("INSERT INTO orders VALUES ('asha', '2025-01-15'), ('ben', '2025-02-03')")

query = """
SELECT UPPER(name), strftime('%m', day) AS month
FROM orders
"""
for row in db.execute(query):
    print(row)
```

```output
('ASHA', '01')
('BEN', '02')
```

**What it does:** `strftime('%m', day)` gives the month and `UPPER` makes big letters. Date functions have other names in other databases, for example `EXTRACT` in PostgreSQL.

## [example] Worked example: orders by local day and hour

A UK shop stores timestamps in UTC. Management wants orders per local day and the busiest local hour. In summer (BST = UTC+1), an order at 23:30 UTC on 30 June is 00:30 on 1 July locally — it belongs to July's revenue. Converting before truncating moves it into the right day and month.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE orders (order_id INT, ts_utc TEXT, amount REAL, customer_email TEXT, sku TEXT);
INSERT INTO orders VALUES
 (1, '2024-06-30 09:15:00', 40, ' Ana@Example.com',  'CH-RED-L'),
 (2, '2024-06-30 23:30:00', 60, 'ben@shop.co.uk ',   'CH-BLU-M'),
 (3, '2024-07-01 12:00:00', 25, 'CHLOE@example.COM', 'LMP-WHT-S'),
 (4, '2024-07-02 07:45:00', 90, 'dev@shop.co.uk',    'CH-RED-M'),
 (5, '2024-07-07 18:20:00', 30, NULL,                'LMP-BLK-L');
""")
q = lambda sql: con.execute(sql).fetchall()

# UK summer time is UTC+1 (BST). SQLite has no named zones, so we apply the fixed offset;
# in PostgreSQL use: ts_utc AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/London'
print("Revenue by day, UTC vs local (BST):")
print("  UTC  :", q("SELECT DATE(ts_utc) AS d, SUM(amount) FROM orders GROUP BY d"))
print("  local:", q("SELECT DATE(ts_utc, '+1 hour') AS d, SUM(amount) FROM orders GROUP BY d"))
print("June revenue UTC vs local:",
      q("""SELECT SUM(CASE WHEN strftime('%Y-%m', ts_utc) = '2024-06' THEN amount END),
                  SUM(CASE WHEN strftime('%Y-%m', ts_utc, '+1 hour') = '2024-06' THEN amount END) FROM orders"""))

print("\nWeek start (Monday) and weekday name:")
print(q("""SELECT order_id, DATE(ts_utc, 'weekday 0', '-6 days') AS week_start,
                  CASE strftime('%w', ts_utc) WHEN '0' THEN 'Sun' WHEN '1' THEN 'Mon' WHEN '2' THEN 'Tue'
                       WHEN '6' THEN 'Sat' ELSE 'Other' END AS weekday
           FROM orders"""))

print("\nDays since first order, month start, month end:")
print(q("""SELECT order_id,
                  CAST(JULIANDAY(ts_utc) - JULIANDAY((SELECT MIN(ts_utc) FROM orders)) AS INT) AS days_since_first,
                  DATE(ts_utc, 'start of month') AS month_start,
                  DATE(ts_utc, 'start of month', '+1 month', '-1 day') AS month_end
           FROM orders"""))

print("\nClean emails -> domain:")
print(q("""SELECT LOWER(TRIM(SUBSTR(customer_email, INSTR(customer_email, '@') + 1))) AS domain, COUNT(*)
           FROM orders WHERE customer_email IS NOT NULL GROUP BY domain ORDER BY domain"""))

print("\nParse SKU 'CH-RED-L' into product / colour / size:")
print(q("""SELECT sku, SUBSTR(sku, 1, INSTR(sku, '-') - 1) AS product,
                  SUBSTR(sku, INSTR(sku, '-') + 1, 3) AS colour,      -- colour codes are 3 letters
                  SUBSTR(sku, -1) AS size FROM orders"""))

print("\nNULL in concatenation:", q("SELECT 'Email: ' || customer_email, 'Email: ' || COALESCE(customer_email, 'n/a') FROM orders WHERE order_id = 5"))
```

The UTC and local results disagree: order 2 (23:30 UTC on 30 June) is a **July** order in UK local time, so June revenue drops from 100 to 40 once converted. SKU parsing shows how far plain `SUBSTR`/`INSTR` can go; in PostgreSQL or BigQuery, `SPLIT_PART(sku, '-', 2)` or `SPLIT(sku, '-')[OFFSET(1)]` is simpler. The last line shows `NULL || 'text'` returning NULL — wrap nullable columns in `COALESCE` before concatenating.

## [mistakes] Common mistakes

- **Truncating UTC timestamps** to dates for a local business.
- **BETWEEN with timestamps** missing the last day.
- **Functions on the filtered column** (`WHERE DATE(ts) = '2024-03-01'`, `WHERE YEAR(ts) = 2024`) preventing index/partition use — filter with ranges instead.
- **Week definitions** — Sunday vs Monday start, ISO weeks vs calendar weeks; state the definition.
- **Dates stored as text in non-ISO formats** (`03/04/2024`) that sort wrongly and are ambiguous.
- **Case and whitespace** differences splitting groups; **NULL in concatenation**.

## [summary] Summary

- Store UTC; convert to local time before truncating; use half-open ranges.
- Truncate (day/week/month), extract parts, add intervals and compute differences with your dialect's functions; a calendar table centralises date logic.
- Clean strings with `TRIM`, `LOWER`, `REPLACE`; parse with `SUBSTR`/`INSTR`, `SPLIT_PART` or regex.
- Watch NULLs in concatenation and avoid wrapping filter columns in functions.
- Dialects differ — learn the patterns, look up the syntax.
