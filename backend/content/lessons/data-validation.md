---
slug: data-validation
summary: Data validation automatically checks that data matches expectations — schema, types, ranges, uniqueness, freshness, volume and distributions — before it reaches models or dashboards. Learn data contracts, schema and statistical checks, tools (pandera, Great Expectations, dbt tests), and where to place validation gates in ML pipelines.
difficulty: intermediate
minutes: 35
prerequisites: [data-cleaning, data-pipelines]
visualizations: []
next: data-versioning
tags: [data validation, data quality, schema, great expectations, pandera, data contracts, distribution drift, freshness]
practice:
  - q: "Write five validation rules for a daily 'transactions' batch used to train a fraud model."
    solution: "1) Schema: columns tx_id, card_id, amount, currency, ts, label with expected types. 2) tx_id unique and not null. 3) amount > 0 and below a sane maximum; currency in an allowed set. 4) Volume within ±30% of the trailing 7-day average and ts within the expected date (freshness). 5) Distribution: fraud label rate between 0.1% and 2%, and the amount distribution's PSI vs the last month below 0.2."
  - q: "A validation check fails at 3 a.m. on the input to a nightly retraining job. What should the pipeline do?"
    solution: "Stop the downstream steps for that batch (don't retrain or publish) and keep the current production model/data; quarantine the batch; alert the owning team with the failing check and sample rows; allow a documented override or rerun after the source is fixed. For non-critical warnings, continue but flag."
  - q: "What's the difference between a hard-fail check and a warning, with examples?"
    solution: "Hard fail (block the pipeline): violated invariants that make data unusable — missing required columns, duplicate primary keys, wrong types, empty batches, labels outside allowed values. Warning (notify, continue): soft expectations that may legitimately change — a 15% volume increase, mild distribution shift, a slightly higher null rate. Thresholds and severities should be explicit and reviewed."
interview:
  - q: "How do you validate data in an ML system end to end?"
    a: "At ingestion: schema and contract checks on source data (types, required fields, uniqueness, referential integrity, freshness, volume). Before training: dataset-level checks (label distribution, class balance, leakage tests such as no overlap between train and test entities, feature null rates and ranges) and comparison with the previous training set. At serving: validate request payloads (pydantic schemas), handle missing/unknown values safely, and monitor live feature distributions against training (drift metrics). Results are tracked over time, with hard-fail gates blocking bad data and alerts going to owners."
  - q: "What is a data contract?"
    a: "An explicit, versioned agreement between a data producer (e.g. an application team emitting events) and its consumers specifying schema, types, semantics, allowed values, quality expectations (freshness, completeness), SLAs and ownership — plus a change process. It's enforced automatically (schema registry, CI checks on producer changes, validation at ingestion), so upstream changes don't silently break downstream pipelines and models."
quiz:
  - kind: mcq
    prompt: "A 'freshness' check verifies:"
    options: ["Data has no duplicates", "The most recent data is recent enough (e.g. max timestamp within the last 2 hours)", "Values are positive", "Columns are typed"]
    answer: 1
    explanation: "Stale data is a common silent failure."
  - kind: mcq
    prompt: "Which check catches an upstream bug that suddenly doubles the number of rows?"
    options: ["Type check", "Volume/row-count anomaly check", "Regex check", "Spell check"]
    answer: 1
    explanation: "Compare with historical volumes."
  - kind: mcq
    prompt: "Schema validation alone cannot detect:"
    options: ["A missing column", "A column changing from int to string", "A shift in the distribution of valid values", "An extra column"]
    answer: 2
    explanation: "You need statistical checks for drift."
  - kind: mcq
    prompt: "pandera and Great Expectations are tools for:"
    options: ["Model training", "Declaring and running data validation checks", "Plotting", "Serving APIs"]
    answer: 1
    explanation: "Also dbt tests, Soda, TFDV, Deequ."
---

## [overview] What is data validation?

**Data validation** automatically verifies that data meets explicit expectations before it is used. Types of checks:

| Category | Examples |
|---|---|
| Schema | required columns present, types, no unexpected columns |
| Completeness | null rate per column below thresholds |
| Validity | ranges (0 ≤ age ≤ 120), allowed values, regex formats (emails, IDs) |
| Uniqueness | primary keys unique; no duplicate events |
| Consistency | cross-field rules (end ≥ start; total = Σ items) |
| Referential integrity | every order's customer exists |
| Freshness | newest timestamp recent enough |
| Volume | row counts within expected range |
| Distribution | mean/quantiles/category shares within bounds; drift metrics (PSI, KS, KL) vs a reference |
| ML-specific | label balance, train/test entity overlap (leakage), feature–label relationships stable |

## [why] Why this matters for AI engineers

- **Silent data failures are the most common cause of ML incidents**: an upstream team renames a field, a tracker double-fires, a unit changes — and the model keeps predicting garbage without errors.
- **Retraining on bad data** can push a broken model to production automatically.
- **Training/serving skew and drift** are detected by comparing live data to training data.
- Validation converts tribal knowledge ("amount should never be negative") into automated, enforced rules.

## [intuition] The intuition

Validation is the quality inspector at each factory gate. Incoming parts are checked against a specification sheet (the data contract): right shape, right size, right quantity, delivered on time. Defective shipments are rejected before they reach the assembly line — instead of discovering the problem in a customer complaint.

## [technical] How it works

### Where to validate

```text
source → [contract/schema checks] → raw → [quality checks] → features → [dataset checks + drift] → training
                                                                                       → [eval gates] → deploy
live requests → [payload schema] → features → [drift monitoring vs training reference]
```

### Declarative checks with pandera

```pysnippet
import pandera.pandas as pa

schema = pa.DataFrameSchema({
    "tx_id": pa.Column(str, unique=True, nullable=False),
    "amount": pa.Column(float, pa.Check.between(0.01, 50_000)),
    "currency": pa.Column(str, pa.Check.isin(["EUR", "USD", "GBP"])),
    "label": pa.Column(int, pa.Check.isin([0, 1])),
}, checks=[pa.Check(lambda df: df["label"].mean() < 0.05, error="fraud rate too high")])
schema.validate(df, lazy=True)     # lazy=True collects all failures
```

Great Expectations, Soda, dbt tests (`unique`, `not_null`, `accepted_values`, `relationships`), Deequ (Spark) and TFDV offer similar capabilities with reporting.

### Statistical and drift checks

Compare the current batch with a reference (training data or last month):

- **PSI** (population stability index) over binned values: < 0.1 stable, 0.1–0.25 moderate shift, > 0.25 major shift.
- **KS test** for continuous distributions; **chi²** for categorical; **Jensen–Shannon / KL** divergence.
- Simple bounds on quantiles, means and category shares derived from history.

With large samples, statistical tests flag tiny irrelevant shifts — prefer effect-size metrics (PSI, distance) with thresholds tied to model impact.

### Severity and response

- **Error** → block downstream tasks, quarantine data, alert owners.
- **Warning** → continue, notify, track.
- Keep a validation report per batch for audits and trend analysis.

### Data contracts

Producers publish a schema and expectations (often in a schema registry for events: Avro/Protobuf/JSON Schema); CI blocks breaking changes; consumers validate at ingestion. Ownership and change processes are part of the contract.

## [simple] A simple program to start with

Validation checks the data against your rules.

```python
rows = [
    {"name": "Asha", "age": 20},
    {"name": "", "age": 25},
    {"name": "Chen", "age": 200},
]

for row in rows:
    problems = []
    if row["name"] == "":
        problems.append("name is empty")
    if not 0 <= row["age"] <= 120:
        problems.append("age is wrong")
    print(row, "->", problems or "ok")
```

```output
{'name': 'Asha', 'age': 20} -> ok
{'name': '', 'age': 25} -> ['name is empty']
{'name': 'Chen', 'age': 200} -> ['age is wrong']
```

**What it does:** Each rule adds a message when it is broken. If the list of problems is empty, the row is ok.

## [example] Worked example: catching a silent unit change

A payments team changes `amount` from euros to cents in their event stream.

- **Schema check**: passes (still a float).
- **Range check** `amount ≤ 50,000`: 18% of rows now fail → **pipeline halts** before feature computation.
- **Drift check**: PSI on amount = 4.7 (massive shift).
- The alert names the check, the producer team and sample rows. The contract is updated with an explicit `amount_minor_units` field; the pipeline converts and resumes.

Without validation, the nightly retraining would have learned that "huge amounts are normal", and fraud detection on large payments would have collapsed.

## [python_full] Full program (longer)

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

def make_batch(n, cents=False, dup_frac=0.0, fraud_rate=0.01):
    df = pd.DataFrame({
        "tx_id": [f"tx{i}" for i in range(n)],
        "amount": rng.lognormal(3.5, 1.0, n).round(2),
        "currency": rng.choice(["EUR", "USD", "GBP"], n, p=[0.6, 0.3, 0.1]),
        "ts": pd.Timestamp("2024-06-01") + pd.to_timedelta(rng.uniform(0, 86400, n), unit="s"),
        "label": (rng.random(n) < fraud_rate).astype(int),
    })
    if cents:
        df["amount"] = (df.amount * 100).round(0)
    if dup_frac:
        df = pd.concat([df, df.sample(frac=dup_frac, random_state=0)], ignore_index=True)
    return df

def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected) + 1e-6
    a = np.histogram(actual, edges)[0] / len(actual) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))

reference = make_batch(20_000)
REQUIRED = {"tx_id": pd.api.types.is_string_dtype, "amount": pd.api.types.is_float_dtype,
            "currency": pd.api.types.is_string_dtype, "ts": pd.api.types.is_datetime64_any_dtype,
            "label": pd.api.types.is_integer_dtype}

def validate(df, ref, expected_rows=10_000, run_date="2024-06-01"):
    results = []
    def check(name, ok, severity="error", detail=""):
        results.append({"check": name, "passed": bool(ok), "severity": severity, "detail": detail})
    missing = set(REQUIRED) - set(df.columns)
    check("schema: required columns", not missing, detail=str(missing or ""))
    wrong = [c for c, is_ok in REQUIRED.items() if c in df and not is_ok(df[c])]
    check("schema: types", not wrong, detail=str(wrong or ""))
    check("tx_id unique", df.tx_id.is_unique, detail=f"{df.tx_id.duplicated().sum()} duplicates")
    check("no nulls in key columns", df[["tx_id", "amount", "label"]].notna().all().all())
    bad_amount = (~df.amount.between(0.01, 50_000)).mean()
    check("amount in [0.01, 50000]", bad_amount < 0.001, detail=f"{bad_amount:.1%} out of range")
    check("currency allowed", df.currency.isin(["EUR", "USD", "GBP"]).all())
    check("labels in {0,1}", df.label.isin([0, 1]).all())
    check("volume within +/-30%", abs(len(df) / expected_rows - 1) <= 0.3, "warning", f"{len(df)} rows")
    check("freshness: data for run date", df.ts.dt.strftime("%Y-%m-%d").eq(run_date).mean() > 0.99, detail="")
    check("fraud rate in [0.1%, 3%]", 0.001 <= df.label.mean() <= 0.03, detail=f"{df.label.mean():.2%}")
    p = psi(ref.amount, df.amount)
    check("amount PSI < 0.25", p < 0.25, "warning", f"PSI={p:.2f}")
    report = pd.DataFrame(results)
    blocking = report[(~report.passed) & (report.severity == "error")]
    return report, blocking.empty

for name, batch in [("good batch", make_batch(10_000)),
                    ("cents bug", make_batch(10_000, cents=True)),
                    ("duplicated events", make_batch(10_000, dup_frac=0.4)),
                    ("label pipeline broken", make_batch(10_000, fraud_rate=0.2))]:
    report, ok = validate(batch, reference)
    failed = report[~report.passed]
    print(f"\n{name}: {'PASS -> continue' if ok else 'FAIL -> block downstream, alert owner'}")
    for _, r in failed.iterrows():
        print(f"   [{r.severity}] {r.check} {r.detail}")
```

## [mistakes] Common mistakes

- **Only checking schemas**, missing semantic changes (units, meaning) and distribution shifts.
- **Static thresholds that alert constantly** — alert fatigue makes people ignore real failures.
- **Statistical tests on huge samples** flagging trivial shifts; use effect sizes.
- **Validation that warns but never blocks**, so bad data still reaches training.
- **No ownership**: alerts with no responsible team.
- **Validating training data but not serving inputs** (or vice versa).

## [summary] Key takeaways

- Validate schema, completeness, validity, uniqueness, consistency, freshness, volume and distributions.
- Place gates at ingestion, before training, before deployment and on serving inputs.
- Use declarative tools (pandera, Great Expectations, dbt tests) and drift metrics like PSI.
- Distinguish blocking errors from warnings, and formalise expectations as data contracts with owners.
