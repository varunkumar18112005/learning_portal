---
slug: data-governance-privacy
summary: Responsible data handling for analysts — data governance roles (owners, stewards), data catalogues and lineage, access control and least privilege, classification of sensitive data (PII, special categories), privacy principles and regulations (GDPR, CCPA), pseudonymisation vs anonymisation, aggregation thresholds and k-anonymity, retention, and ethical analysis.
difficulty: intermediate
minutes: 45
prerequisites: [analytics-engineering]
visualizations: []
next: da-data-lakes
tags: [data governance, data privacy, gdpr, ccpa, pii, anonymisation, pseudonymisation, k-anonymity, access control, data ethics, data catalog]
practice:
  - q: "A marketing manager asks for a spreadsheet of all customers with names, emails, birth dates and purchase history 'to analyse'. How do you respond?"
    solution: "Clarify the purpose and the minimum data needed (data minimisation). For analysis, provide aggregated or pseudonymised data (customer key instead of name/email, age band instead of birth date). If personal data is truly needed (e.g. a campaign list), ensure there's a lawful basis/consent, the recipient is authorised, it's shared via approved secure tools (not email attachments), access is limited and retention is defined."
  - q: "Is replacing names with a hashed customer ID anonymisation?"
    solution: "No — it's pseudonymisation. The data can still be linked back to individuals (with the key, by re-hashing known emails, or by combining quasi-identifiers like postcode + birth date + gender), so it remains personal data under GDPR. True anonymisation makes re-identification not reasonably possible, e.g. by aggregation with minimum group sizes."
interview:
  - q: "What is PII and how should analysts handle it?"
    a: "Personally identifiable information is data that identifies a person directly (name, email, phone, government ID) or indirectly in combination (postcode, birth date, device ID, IP address). Analysts should use only what's necessary for the purpose, prefer aggregated or pseudonymised data, follow access controls and approved tools, avoid copying data to personal devices or unapproved services, apply minimum group sizes in reports, respect retention and deletion rules, and raise concerns with the data owner or privacy team."
  - q: "What does data governance mean in practice?"
    a: "Clear ownership and stewardship of data domains, documented definitions and a data catalogue, data quality standards and monitoring, access policies (least privilege, role-based access), classification of sensitive data, lineage so people know where data comes from, compliance with regulations and retention policies, and processes for changes and issues. The goal is data that is trusted, secure and used appropriately."
quiz:
  - kind: mcq
    prompt: "Which is a quasi-identifier?"
    options: ["Customer email", "Postcode combined with birth date and gender", "Random row number", "Order total"]
    answer: 1
    explanation: "Combined, they can single out most people."
  - kind: mcq
    prompt: "The principle of collecting and using only the data needed for a purpose is:"
    options: ["Data maximisation", "Data minimisation", "Data lineage", "Data warehousing"]
    answer: 1
    explanation: "A core GDPR principle."
  - kind: mcq
    prompt: "Least-privilege access means:"
    options: ["Everyone gets admin access", "Users get only the access required for their role", "No one can access data", "Access is granted by email request only"]
    answer: 1
    explanation: "Reduces the blast radius of mistakes and breaches."
  - kind: mcq
    prompt: "Suppressing report cells with fewer than 10 people mainly protects against:"
    options: ["Slow queries", "Re-identification of individuals in small groups", "Rounding errors", "Duplicates"]
    answer: 1
    explanation: "Small counts can reveal individuals."
---

## [overview] Using data responsibly

Analysts work with some of the most sensitive data in an organisation: customer details, transactions, behaviour, sometimes health or financial information. **Data governance** is the framework of roles, policies and processes that keeps data **trusted, secure and properly used**. **Privacy** is about protecting individuals' rights over their personal data.

Key components:
- **Ownership & stewardship**: who is accountable for each data domain and its definitions.
- **Catalogue & lineage**: what data exists, what it means, where it comes from.
- **Quality**: standards, tests, issue processes.
- **Access control**: role-based, least privilege, audited.
- **Classification**: public, internal, confidential, restricted/PII.
- **Privacy & compliance**: lawful basis, minimisation, retention, subject rights.
- **Ethics**: fairness, transparency, avoiding harm.

## [why] Why analysts must care

Mistakes with personal data can harm people (exposure, discrimination), cost organisations heavily (GDPR fines up to 4% of global annual turnover or €20M, whichever is higher) and destroy trust. Analysts are often the ones copying data into spreadsheets, sharing extracts and building reports — so everyday analyst habits are a major part of an organisation's privacy posture.

## [intuition] A library with a rare-books room

Anyone can browse the public shelves (public/aggregated data). The rare-books room (personal data) requires a reason, a badge and supervision; you can't take books home; there's a log of who entered; and some books are destroyed after a set time. Librarians (stewards) catalogue every book so people find the right one and know its condition.

## [technical] Concepts and practices

### Roles
Data owner (accountable, approves access), data steward (definitions, quality), data custodian (technical management), data protection officer (privacy oversight), users.

### Data classification
| Class | Examples | Handling |
|---|---|---|
| Public | published prices | no restrictions |
| Internal | aggregated sales | employees only |
| Confidential | customer-level orders | need-to-know |
| Restricted | IDs, health, payment, biometrics | strict controls, encryption, audit |

### Personal data types
- **Direct identifiers**: name, email, phone, government ID.
- **Quasi-identifiers**: postcode, birth date, gender, job title — re-identifying in combination (famously, ZIP + birth date + gender uniquely identifies most US residents).
- **Special categories** (GDPR): health, ethnicity, religion, sexual orientation, biometrics — extra protection.

### Privacy principles (GDPR-style)
Lawfulness/fairness/transparency, **purpose limitation**, **data minimisation**, accuracy, **storage limitation** (retention), integrity and confidentiality, accountability. Individuals' rights: access, rectification, erasure, objection. CCPA/CPRA (California) and many other laws have similar ideas.

### Techniques
- **Pseudonymisation**: replace identifiers with keys/tokens (still personal data).
- **Anonymisation**: aggregation, generalisation (age bands, region instead of postcode), suppression of small cells, noise (differential privacy).
- **k-anonymity**: every combination of quasi-identifiers appears at least k times.
- **Masking** in non-production environments; column-level security; row-level security.
- Encryption at rest/in transit; access logs.

### Analyst habits
- Ask for the minimum data; prefer aggregates.
- Don't export personal data to personal devices, unapproved cloud tools or AI services.
- Share via governed tools and links, not email attachments.
- Apply **minimum group sizes** in reports (e.g. suppress n < 10).
- Delete local extracts when done; follow retention.
- Consider fairness: could an analysis or model disadvantage a group?

## [simple] A simple program to start with

Hide personal details before you share data.

```python
def hide_email(email):
    name, domain = email.split("@")
    return name[0] + "***@" + domain

customers = [("asha@example.com", 100), ("ben@example.com", 50)]

for email, amount in customers:
    print(hide_email(email), amount)
```

```output
a***@example.com 100
b***@example.com 50
```

**What it does:** The report still shows the amounts, but not who the people are. Share only what the reader really needs.

## [example] Worked example

An HR dashboard shows average salary by department × gender × age band. One cell — "Finance, female, 55–64" — has a single person, so their salary is exposed. Fix: suppress cells with fewer than 10 employees, widen age bands, or only show department-level figures.

## [python_full] Full program (longer)

```python
import hashlib
import secrets
import numpy as np
import pandas as pd

rng = np.random.default_rng(2)
n = 2000
people = pd.DataFrame({
    "email": [f"user{i}@example.com" for i in range(n)],
    "postcode": rng.choice([f"AB{d}{l}" for d in range(1, 10) for l in "ABCDE"], n),
    "birth_date": pd.Timestamp("1950-01-01") + pd.to_timedelta(rng.integers(0, 365 * 55, n), unit="D"),
    "gender": rng.choice(["F", "M"], n),
    "spend": rng.gamma(2, 150, n).round(2),
})

# 1) Pseudonymise: keyed hash (HMAC-style salt kept secret by the data owner) - still personal data!
salt = secrets.token_hex(16)
people["customer_key"] = [hashlib.sha256((salt + e).encode()).hexdigest()[:12] for e in people["email"]]

def k_report(df, qi):
    sizes = df.groupby(qi).size()
    return sizes.min(), (sizes == 1).sum(), (df.groupby(qi)[qi[0]].transform("size") == 1).mean()

raw_qi = ["postcode", "birth_date", "gender"]
k, unique_groups, share_unique = k_report(people, raw_qi)
print(f"Raw quasi-identifiers: k = {k}; {share_unique:.0%} of people are unique on postcode + birth date + gender")

# 2) Generalise: postcode area + 10-year age band
people["area"] = people["postcode"].str[:3]
people["age_band"] = (((2024 - people["birth_date"].dt.year) // 10) * 10).astype(str) + "s"
gen_qi = ["area", "age_band", "gender"]
k, unique_groups, share_unique = k_report(people, gen_qi)
print(f"Generalised (area, age band, gender): k = {k}; {share_unique:.1%} unique")

# 3) Aggregate with small-cell suppression for a shareable report
report = people.groupby(gen_qi).agg(customers=("spend", "size"), avg_spend=("spend", "mean")).reset_index()
MIN_N = 10
report["avg_spend"] = report["avg_spend"].where(report["customers"] >= MIN_N).round(0)
report["customers"] = report["customers"].where(report["customers"] >= MIN_N)
print(f"\nCells suppressed (n < {MIN_N}): {report['customers'].isna().sum()} of {len(report)}")
print(report.head(8).to_string(index=False))

analysis_extract = people[["customer_key", "area", "age_band", "gender", "spend"]]
print("\nColumns shared with analysts:", list(analysis_extract.columns))
```

With raw quasi-identifiers, nearly everyone is unique on postcode + birth date + gender — so a "de-identified" file that keeps those columns is trivially re-identifiable even without names. Generalising to area and age band raises the minimum group size, and the shareable report suppresses cells below 10 people. Note the hashed `customer_key` is **pseudonymisation**: it supports joins for analysis but still counts as personal data.

## [mistakes] Common mistakes

- **Treating hashed IDs as anonymous.**
- **Keeping quasi-identifiers** (exact birth date, full postcode) in "de-identified" data.
- **Exporting personal data** to laptops, personal email or unapproved tools.
- **Small cells** in reports revealing individuals.
- **Collecting or keeping data "just in case"** (violates minimisation and retention).
- **Unclear ownership and definitions** → inconsistent, untrusted data.

## [summary] Summary

- Governance = ownership, definitions, quality, access, classification, lineage, compliance.
- Privacy principles: purpose limitation, minimisation, retention limits, security, individual rights.
- Pseudonymised data is still personal data; anonymisation needs generalisation, aggregation and suppression.
- Check re-identification risk with quasi-identifiers and k-anonymity; suppress small cells.
- Everyday analyst habits — minimal data, governed sharing, deleting extracts — matter most.
