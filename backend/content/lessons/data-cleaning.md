---
slug: data-cleaning
summary: Real data is messy — duplicates, inconsistent spellings, wrong units, impossible values, broken encodings and noisy labels. Learn a systematic cleaning workflow, the checks to automate, how to fix or flag problems without destroying information, and how label noise affects models.
difficulty: beginner
minutes: 40
prerequisites: [pandas, data-types]
visualizations: []
next: missing-values
tags: [data cleaning, duplicates, data quality, label noise, standardisation, validation, deduplication]
practice:
  - q: "A 'country' column contains 'USA', 'U.S.A.', 'United States', 'us ', 'america'. How do you clean it?"
    solution: "Normalise text (strip, lowercase, remove punctuation), then map variants to a canonical code with an explicit mapping table (e.g. ISO 3166 'US'), review unmapped values, and add a validation rule so new variants are flagged. Keep the raw column for auditing."
  - q: "In a dataset of patient records, 2% of heights are between 15 and 25 and the rest between 140 and 200. What's likely going on?"
    solution: "A unit problem: those heights were probably recorded in different units — e.g. in feet/inches-like values or in decimetres — rather than centimetres. Investigate the source (by clinic, form version), convert with the correct factor if the unit is identifiable, otherwise set to missing and flag. Don't simply delete them as outliers."
  - q: "Your image classifier dataset has an estimated 8% wrong labels. Name two ways to find and handle them."
    solution: "Use cross-validated predictions to find examples where the model confidently disagrees with the label (confident learning / cleanlab), then review those manually; use multiple annotators/consensus for doubtful items; down-weight or remove confirmed noisy examples; use noise-robust losses or label smoothing. Prioritise cleaning the test set, since noisy evaluation labels distort model comparison."
interview:
  - q: "How do you approach cleaning a new dataset?"
    a: "Profile first: shape, dtypes, missingness, unique values, ranges, distributions, duplicates. Then define rules with domain experts (valid ranges, allowed categories, relationships like end_date ≥ start_date). Fix systematically and reproducibly in code (never by hand in a spreadsheet): standardise formats and categories, fix types and units, deduplicate (exact then fuzzy), handle invalid values (correct, set missing, or flag), keep raw data untouched and log how many rows each rule changed. Finally encode the rules as automated validation checks for future data."
  - q: "Should you remove noisy or invalid rows?"
    a: "Not by default. Removal can bias the dataset (if errors correlate with a segment) and loses information. Prefer correcting when the right value is recoverable, setting to missing with an indicator when not, and flagging for review. Remove rows that are clearly not part of the population (test accounts, bots, duplicates). Always record what was removed and check that segment distributions didn't change unexpectedly."
quiz:
  - kind: mcq
    prompt: "Before deduplicating customer records with slight spelling differences, you should use:"
    options: ["Exact matching only", "Normalisation plus fuzzy/record-linkage matching", "Random deletion", "Sorting"]
    answer: 1
    explanation: "e.g. string similarity on names plus exact match on email."
  - kind: mcq
    prompt: "Where should cleaning logic live?"
    options: ["Manual spreadsheet edits", "Versioned, reproducible code in the pipeline", "Analysts' memories", "The model"]
    answer: 1
    explanation: "So it can be rerun on new data and audited."
  - kind: mcq
    prompt: "An order with delivery_date earlier than order_date violates:"
    options: ["A uniqueness rule", "A cross-field consistency rule", "A type rule", "Nothing"]
    answer: 1
    explanation: "Relationships between columns are part of validation."
  - kind: mcq
    prompt: "Noisy labels in the TEST set mainly cause:"
    options: ["Faster training", "Unreliable evaluation and wrong model comparisons", "No effect", "Better generalisation"]
    answer: 1
    explanation: "Clean evaluation data is a top priority."
---

## [overview] What is data cleaning?

**Data cleaning** detects and fixes errors and inconsistencies so data accurately represents reality. Typical problems:

| Problem | Example |
|---|---|
| Duplicates | same order ingested twice; same customer with two spellings |
| Inconsistent categories | "NY", "New York", "new york " |
| Wrong types/formats | "1,200.50" as text; dates as "03/04/2024" (March or April?) |
| Unit and scale errors | grams vs kilograms; cents vs dollars; UTC vs local time |
| Invalid values | age = −3; probability = 1.7; future birth dates |
| Cross-field inconsistencies | delivered before ordered; total ≠ sum of items |
| Encoding problems | "CafÃ©" instead of "Café" (mojibake), invisible characters |
| Placeholder values | 999, −1, "unknown", "N/A" used as missing |
| Test and bot data | QA accounts, crawlers, load tests |
| Label noise | mislabelled examples |

## [why] Why this matters for AI engineers

- **Models learn errors as patterns**: placeholders like 999 become "very old customers".
- **Duplicates leak between train and test**, inflating metrics.
- **Inconsistent categories fragment signal** ("NY" and "New York" learned separately).
- **Label noise** caps achievable accuracy and, in test sets, distorts every comparison.
- For LLM training and RAG corpora, cleaning (dedup, boilerplate removal, quality filtering) is one of the biggest quality levers.

## [intuition] The intuition

Cleaning is proofreading before publishing. You check spelling consistency (categories), facts that contradict each other (cross-field rules), numbers that can't be right (ranges), and the same paragraph pasted twice (duplicates). A good proofreader fixes what's clearly wrong, marks what's uncertain, and never silently rewrites the author's meaning.

## [technical] How it works

### 1. Profile

```pysnippet
df.info()
df.describe(include="all")
df.isna().mean().sort_values(ascending=False)
df.nunique()
df["country"].value_counts().head(30)
df.duplicated().sum()
```

### 2. Standardise

- Strings: `str.strip()`, `str.lower()`, Unicode normalisation (`unicodedata.normalize("NFKC", s)`), collapse whitespace.
- Categories: explicit mapping tables to canonical values; group rare variants.
- Formats: parse dates with explicit formats and timezones; numbers with locale awareness; consistent units.

### 3. Validate with rules

- **Type rules**: column is numeric/date.
- **Range rules**: 0 ≤ age ≤ 120; 0 ≤ discount ≤ 1.
- **Set rules**: status ∈ {pending, shipped, delivered, cancelled}.
- **Uniqueness**: order_id unique.
- **Cross-field**: delivered_at ≥ ordered_at; total ≈ Σ items.
- **Referential**: every order's customer_id exists in customers.

Turn rules into automated checks (pandera, Great Expectations, dbt tests) that run on every new batch.

### 4. Fix, flag or remove

| Situation | Action |
|---|---|
| correct value recoverable (unit error, known typo) | correct |
| value invalid, not recoverable | set missing (+ indicator) |
| uncertain | flag for review |
| row not in population (bot, test account, exact duplicate) | remove |

Log the count of rows affected by each rule; alert when counts jump.

### 5. Deduplication

- **Exact**: `df.drop_duplicates(subset=[keys])`.
- **Near/fuzzy**: normalise, then compare with string similarity (Levenshtein, Jaro-Winkler), blocking on a cheap key (postcode, first letters) to avoid O(n²) comparisons; record-linkage libraries; MinHash for documents; embeddings for semantic duplicates.

### 6. Label noise

- Measure annotator agreement; audit a random sample.
- **Confident learning**: use out-of-fold predicted probabilities to flag examples whose given label has low predicted probability.
- Review flagged items; fix or down-weight. Clean test labels first.

### Principles

Keep raw data immutable; clean in code; make every step reproducible and logged; involve domain experts; check that cleaning doesn't remove a segment disproportionately.

## [simple] A simple program to start with

Real data has repeats and mistakes. Remove them first.

```python
import pandas as pd

orders = pd.DataFrame({
    "id": [1, 2, 2, 3],
    "amount": [100, 250, 250, -40],
})
print("Before:", len(orders), "rows")

orders = orders.drop_duplicates()
orders = orders[orders["amount"] > 0]
print("After:", len(orders), "rows")
print(orders)
```

```output
Before: 4 rows
After: 2 rows
   id  amount
0   1     100
1   2     250
```

**What it does:** Order 2 was there twice, so one copy is removed. Order 3 has a negative amount, so it is removed too.

## [example] Worked example: cleaning an e-commerce orders table

500,000 rows. Profiling finds:

1. 3,100 exact duplicate rows from a retried ingestion job → removed (and the job fixed).
2. `country` has 214 distinct values for 38 real countries → mapping table to ISO codes; 0.2% unmapped flagged.
3. `amount` has 1,200 values ≥ 10,000 that are exactly 100× typical prices from one payment provider → identified as cents; divided by 100.
4. 450 rows with `delivered_at < ordered_at`: timezone bug for one warehouse → converted to UTC; 12 still invalid → set delivered_at missing.
5. `customer_age` = 999 used as "unknown" in 4% → set to NaN with a missing indicator.
6. 1.1% of orders from internal test accounts → removed.

Each rule became a validation check, so the cents bug was caught automatically the next time it appeared.

## [python_full] Full program (longer)

```python
import unicodedata
import numpy as np
import pandas as pd

raw = pd.DataFrame({
    "order_id": [1, 2, 2, 3, 4, 5, 6, 7],
    "customer": ["Ana López", "ana lopez ", "ana lopez ", "Bob Smith", "TEST_USER", "Chloé Martin", "Chloe Martin", "Dev Patel"],
    "country": ["USA", "U.S.A.", "U.S.A.", "united states", "US", "France", "france ", "India"],
    "amount": [120.0, 45.5, 45.5, 8999.0, 10.0, 39.9, 3990.0, -5.0],
    "ordered_at": ["2024-05-01 10:00", "2024-05-02 11:30", "2024-05-02 11:30", "2024-05-03 09:15", "2024-05-03 12:00",
                   "2024-05-04 14:20", "2024-05-05 16:45", "2024-05-06 08:05"],
    "delivered_at": ["2024-05-03", "2024-05-04", "2024-05-04", "2024-05-02", "2024-05-05", "2024-05-07", "2024-05-08", "2024-05-09"],
    "age": [34, 34, 34, 999, 25, 41, 41, -1],
})
log = []
def step(name, before, after):
    log.append((name, before - after))
    return after

df = raw.copy()
n0 = len(df)
df = df.drop_duplicates()
step("exact duplicates removed", n0, len(df))
n0 = len(df)
df = df[~df.customer.str.startswith("TEST")]
step("test accounts removed", n0, len(df))

def norm_text(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()   # strip accents
    return " ".join(s.lower().replace(".", "").split())
df["customer_norm"] = df.customer.map(norm_text)
COUNTRY = {"usa": "US", "us": "US", "united states": "US", "france": "FR", "india": "IN"}
df["country"] = df.country.map(norm_text).map(COUNTRY)
print("unmapped countries:", df.country.isna().sum())

# Placeholders and impossible values -> missing (+ indicator)
bad_age = ~df.age.between(0, 120)
df["age_missing"] = bad_age.astype(int)
df.loc[bad_age, "age"] = np.nan
log.append(("invalid ages set to NaN", int(bad_age.sum())))

# Unit error: amounts ~100x a typical order look like cents (confirm with the data source before converting!)
typical = df.amount[df.amount > 0].median()
cents = df.amount > 20 * typical
print(f"typical order {typical:.2f}; suspected cent amounts: {df.amount[cents].tolist()}")
df.loc[cents, "amount"] = df.loc[cents, "amount"] / 100
log.append(("cent amounts converted", int(cents.sum())))
neg = df.amount < 0
df.loc[neg, "amount"] = np.nan
log.append(("negative amounts set to NaN", int(neg.sum())))

# Cross-field rule: delivery can't precede the order
df["ordered_at"] = pd.to_datetime(df.ordered_at)
df["delivered_at"] = pd.to_datetime(df.delivered_at)
bad_dates = df.delivered_at < df.ordered_at.dt.normalize()
df.loc[bad_dates, "delivered_at"] = pd.NaT
log.append(("delivery before order -> NaT", int(bad_dates.sum())))

# Near-duplicate customers after normalisation
print("distinct raw names:", raw.customer.nunique(), "-> normalised:", df.customer_norm.nunique())
print(df[["order_id", "customer_norm", "country", "amount", "age", "age_missing", "delivered_at"]])
print("\ncleaning log:")
for name, count in log:
    print(f"  {name:32s} {count}")

# Automated validation checks for future batches
checks = {
    "order_id unique": df.order_id.is_unique,
    "country valid": df.country.isin(["US", "FR", "IN"]).all(),
    "amount positive or missing": (df.amount.isna() | (df.amount > 0)).all(),
    "age in range or missing": (df.age.isna() | df.age.between(0, 120)).all(),
}
print("\nvalidation:", checks)
```

## [mistakes] Common mistakes

- **Cleaning by hand** in spreadsheets — irreproducible and unauditable.
- **Deleting rows by default**, biasing the dataset.
- **Treating placeholders (999, −1, "unknown") as real values.**
- **Ambiguous date parsing** (day/month order, timezones) without explicit formats.
- **Deduplicating only exact matches** when records differ by case, accents or whitespace.
- **Ignoring label noise**, especially in the evaluation set.
- **One-off cleaning** with no validation checks for the next data delivery.

## [summary] Key takeaways

- Profile, standardise, validate with rules, then fix, flag or remove — in reproducible code.
- Common issues: duplicates, inconsistent categories, types/formats, units, invalid values, cross-field contradictions, placeholders, test data, label noise.
- Prefer correcting or setting to missing over deleting; log every rule's impact.
- Turn cleaning rules into automated validation checks that run on every new batch.
