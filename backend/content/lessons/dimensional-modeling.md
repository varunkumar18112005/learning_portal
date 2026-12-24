---
slug: dimensional-modeling
summary: Kimball-style dimensional modelling for analytics — facts and dimensions, choosing the grain, star vs snowflake schemas, surrogate keys, conformed dimensions, date dimensions, additive vs non-additive measures, slowly changing dimensions (type 1 and 2), and why BI tools work best on star schemas.
difficulty: intermediate
minutes: 50
prerequisites: [sql-query-performance]
visualizations: []
next: da-data-warehouses
tags: [dimensional modeling, star schema, fact table, dimension table, grain, kimball, scd, slowly changing dimension, snowflake schema, data warehouse]
practice:
  - q: "Design a star schema for a coffee chain's sales. State the grain, the fact table's measures and the dimensions."
    solution: "Grain: one row per product line on a receipt. fact_sales(date_key, store_key, product_key, customer_key, receipt_id, quantity, net_amount, discount_amount, cost_amount). Dimensions: dim_date (date, weekday, month, fiscal period, holiday flag), dim_store (name, city, region, format, open date), dim_product (name, category, size, price band), dim_customer (loyalty tier, signup date) — with an 'unknown' member for anonymous sales. receipt_id is a degenerate dimension."
  - q: "A customer moves from Lisbon to Porto. Sales reports should show past sales under Lisbon and new sales under Porto. Which SCD type do you use and how does the dimension change?"
    solution: "SCD type 2: expire the current row (set valid_to = move date, is_current = false) and insert a new row with a new surrogate key, city = Porto, valid_from = move date, is_current = true. New facts reference the new key, old facts keep the old key, so history is preserved."
  - q: "Is 'account balance' additive across time? What about 'unit price'?"
    solution: "Balance is semi-additive: it can be summed across accounts at one point in time, but not across days (use the end-of-period or average balance). Unit price is non-additive — never sum it; compute revenue / quantity or store additive components."
interview:
  - q: "What is the grain of a fact table and why is it the first design decision?"
    a: "The grain is exactly what one fact row represents — e.g. one product line on one receipt, or one account per day. It determines which dimensions apply, which measures make sense and what questions the table can answer. Choosing the most atomic grain available keeps the model flexible (you can always aggregate up, never down). Mixing grains in one fact table causes double counting."
  - q: "Explain slowly changing dimensions type 1 and type 2."
    a: "Type 1 overwrites the attribute — history is lost, so old facts are reported under the new value (fine for corrections like typos). Type 2 adds a new dimension row with a new surrogate key and validity dates when the attribute changes, so facts stay linked to the attribute values that were true at the time (e.g. a customer's region or a product's category). Type 2 needs surrogate keys and effective-date columns."
quiz:
  - kind: mcq
    prompt: "A fact table contains:"
    options: ["Descriptive attributes like names and categories", "Measurements of business events plus foreign keys to dimensions", "Only dates", "User passwords"]
    answer: 1
    explanation: "Dimensions describe; facts measure."
  - kind: mcq
    prompt: "In a star schema, dimension tables are typically:"
    options: ["Highly normalised", "Denormalised (wide, with hierarchies flattened)", "Empty", "Stored in the fact table"]
    answer: 1
    explanation: "Snowflake schemas normalise dimensions; star schemas flatten them."
  - kind: mcq
    prompt: "Which measure is fully additive?"
    options: ["Inventory level", "Sales amount", "Unit price", "Conversion rate"]
    answer: 1
    explanation: "Sums across every dimension make sense."
  - kind: mcq
    prompt: "SCD type 2 preserves history by:"
    options: ["Overwriting the row", "Adding a new row with validity dates and a new surrogate key", "Deleting the dimension", "Adding a column per year"]
    answer: 1
    explanation: "Facts keep pointing to the version valid when they happened."
  - kind: mcq
    prompt: "A conformed dimension is:"
    options: ["A dimension shared with consistent keys and attributes across multiple fact tables", "A dimension with no rows", "A fact table", "A temporary table"]
    answer: 0
    explanation: "It lets you compare sales and inventory by the same product attributes."
---

## [overview] Modelling data for analysis

Operational databases are designed for **transactions**: many small inserts and updates, heavily normalised tables. Analytics needs something different: **fast, simple, consistent aggregation** across many dimensions. **Dimensional modelling** (Ralph Kimball) organises analytical data into:

- **Fact tables** — measurements of business events (sales, sessions, shipments) at a declared **grain**, with numeric **measures** and foreign keys.
- **Dimension tables** — the descriptive context (date, product, customer, store) used to filter and group.

Arranged as a **star schema**: one fact table in the centre, dimensions around it.

```text
              dim_date
                 │
dim_store ── fact_sales ── dim_product
                 │
            dim_customer
```

## [why] Why analysts must understand it

- Most warehouses and every major BI tool (Power BI, Tableau, Looker) are built around facts and dimensions.
- Knowing the **grain** prevents double counting.
- Knowing **additivity** prevents summing things that can't be summed (balances, prices, rates).
- Knowing **SCDs** explains why last year's report can change (or not) when a customer moves region.
- Analysts increasingly build models themselves (analytics engineering, dbt).

## [intuition] Receipts and the address book

Think of a **fact** as a receipt line: *on this date, in this store, this customer bought 2 lattes for 7.00*. It's mostly numbers and references. **Dimensions** are the address books that explain the references: which store is "S12" (city, region), which product is "P7" (category, size), what was special about that date (weekday, holiday).

Questions like *"latte sales by region on weekends"* are answered by filtering and grouping on dimension attributes and summing fact measures.

## [technical] Design concepts

### The four-step design process (Kimball)
1. **Choose the business process** (retail sales, inventory, web sessions).
2. **Declare the grain** — the most atomic level available ("one row per product per receipt").
3. **Identify the dimensions** — who, what, where, when, how.
4. **Identify the facts** — numeric measures true at that grain.

### Fact table types
- **Transaction** facts — one row per event (sales lines).
- **Periodic snapshot** — one row per entity per period (account balance per day, inventory per week).
- **Accumulating snapshot** — one row per process instance updated as milestones occur (order: placed → shipped → delivered dates).
- **Factless** facts — events with no measures (attendance, promotions in effect).

### Measures and additivity
| Type | Example | Sum across… |
|---|---|---|
| Additive | sales amount, quantity | all dimensions |
| Semi-additive | balance, inventory level | not across time |
| Non-additive | unit price, margin %, conversion rate | nothing — store components and compute ratios |

### Dimensions
- **Surrogate keys** (integers generated in the warehouse) instead of source IDs — needed for SCD type 2 and multiple sources.
- **Denormalised hierarchies**: product → subcategory → category in one table (star). A **snowflake** schema normalises them into separate tables — saves little space, costs joins and complexity.
- **Date dimension**: one row per day with weekday, week, month, quarter, fiscal period, holiday flags.
- **Conformed dimensions**: the same `dim_product` used by sales and inventory facts → drill across processes consistently.
- **Degenerate dimension**: an ID with no attributes stored on the fact (receipt number).
- **Unknown members**: a `-1 / 'Unknown'` row so facts with missing references don't disappear in inner joins.

### Slowly changing dimensions (SCD)
- **Type 0**: never changes (original signup date).
- **Type 1**: overwrite — no history.
- **Type 2**: new row with new surrogate key, `valid_from`, `valid_to`, `is_current` — full history.
- (Type 3: previous-value column; rarer.)

### Star schema vs one big table
Wide flat tables are convenient for some tools and ML, but they duplicate attributes, make SCD handling and governance harder, and invite double counting when grains are mixed. Many teams keep a star schema as the core and generate flat tables from it.

## [simple] A simple program to start with

Keep the numbers in one table (facts) and the descriptions in others (dimensions).

```python
products = {1: "Pen", 2: "Book"}               # dimension: what is it?
sales = [(1, 10), (2, 50), (1, 20)]            # fact: product id, amount

totals = {}
for product_id, amount in sales:
    name = products[product_id]
    totals[name] = totals.get(name, 0) + amount

print(totals)
```

```output
{'Pen': 30, 'Book': 50}
```

**What it does:** The sales table keeps only the id, so it stays small. If a product gets a new name, we change it in one place. This design is called a **star schema**.

## [example] Worked example: why region totals change with SCD type

Customer 7 lived in **Lisbon** (South region) until March, then moved to **Porto** (North region). Their January–February sales should arguably stay in the South.
- With **type 1** (overwrite), all their history moves to the North: last quarter's regional report changes retroactively.
- With **type 2**, January–February facts point to the Lisbon version of the customer and March onwards to the Porto version.

## [python_full] Full program (longer)

```python
import sqlite3

con = sqlite3.connect(":memory:")
con.executescript("""
CREATE TABLE dim_date (date_key INT PRIMARY KEY, date TEXT, month TEXT, is_weekend INT);
CREATE TABLE dim_product (product_key INT PRIMARY KEY, name TEXT, category TEXT);
CREATE TABLE dim_customer (customer_key INT PRIMARY KEY, customer_id INT, city TEXT, region TEXT,
                           valid_from TEXT, valid_to TEXT, is_current INT);
CREATE TABLE fact_sales (date_key INT, product_key INT, customer_key INT, quantity INT, amount REAL);

INSERT INTO dim_date VALUES (20240115,'2024-01-15','2024-01',0), (20240217,'2024-02-17','2024-02',1),
                            (20240310,'2024-03-10','2024-03',1), (20240322,'2024-03-22','2024-03',0);
INSERT INTO dim_product VALUES (1,'Latte','Coffee'), (2,'Croissant','Bakery'), (3,'Espresso','Coffee');
-- customer 7 moved from Lisbon (South) to Porto (North) on 2024-03-01: SCD type 2 -> two rows
INSERT INTO dim_customer VALUES
 (101, 7, 'Lisbon', 'South', '2023-01-01', '2024-03-01', 0),
 (102, 7, 'Porto',  'North', '2024-03-01', '9999-12-31', 1),
 (103, 8, 'Porto',  'North', '2023-06-01', '9999-12-31', 1);
INSERT INTO fact_sales VALUES
 (20240115, 1, 101, 2, 7.0), (20240217, 2, 101, 3, 6.0), (20240310, 1, 102, 1, 3.5),
 (20240310, 3, 103, 2, 4.0), (20240322, 2, 103, 1, 2.0);
""")

star_query = """
SELECT d.month, c.region, p.category, SUM(f.quantity) AS qty, SUM(f.amount) AS revenue
FROM fact_sales f
JOIN dim_date d     ON d.date_key = f.date_key
JOIN dim_product p  ON p.product_key = f.product_key
JOIN dim_customer c ON c.customer_key = f.customer_key
GROUP BY d.month, c.region, p.category ORDER BY d.month, c.region"""
print("Star-schema query (month x region x category):")
for r in con.execute(star_query):
    print("  ", r)

print("\nRevenue by region - SCD type 2 (history preserved):")
print(con.execute("""SELECT c.region, SUM(f.amount) FROM fact_sales f JOIN dim_customer c
                     ON c.customer_key = f.customer_key GROUP BY c.region""").fetchall())

print("Revenue by region - as if type 1 (everyone reported under their CURRENT region):")
print(con.execute("""SELECT cur.region, SUM(f.amount) FROM fact_sales f
                     JOIN dim_customer hist ON hist.customer_key = f.customer_key
                     JOIN dim_customer cur  ON cur.customer_id = hist.customer_id AND cur.is_current = 1
                     GROUP BY cur.region""").fetchall())

print("\nWeekend share of revenue (date-dimension attribute):")
print(con.execute("""SELECT ROUND(100.0 * SUM(CASE WHEN d.is_weekend = 1 THEN f.amount END) / SUM(f.amount), 1)
                     FROM fact_sales f JOIN dim_date d ON d.date_key = f.date_key""").fetchone())
```

Both region queries are "correct" — they answer different questions. Type 2 says *where the customer lived when they bought*; the type-1 view says *where today's customers live*. Choosing the SCD type is a business decision you should confirm with stakeholders, and the date dimension turns questions like weekend share into a simple filter on an attribute.

## [mistakes] Common mistakes

- **Not declaring the grain**, or mixing grains (order-level shipping fees in a line-level fact) → double counting.
- **Summing semi- or non-additive measures** (balances across days, prices, percentages).
- **Using source IDs as keys** and losing the ability to track history.
- **Over-snowflaking** dimensions, creating slow, confusing models.
- **Missing unknown members**, so facts with null references vanish in inner joins.
- **No proper date dimension**, scattering date logic across queries.

## [summary] Summary

- Dimensional models separate **facts** (measures at a declared grain) from **dimensions** (descriptive context).
- Design: business process → **grain** → dimensions → facts.
- Star schemas (denormalised dimensions) are simple, fast and what BI tools expect.
- Know additivity: additive, semi-additive, non-additive.
- Surrogate keys, conformed dimensions, date dimensions, unknown members and **SCD type 2** make models consistent and historically correct.
