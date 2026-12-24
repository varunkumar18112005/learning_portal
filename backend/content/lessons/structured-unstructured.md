---
slug: structured-unstructured
summary: Structured data fits tables; unstructured data — text, images, audio, PDFs — makes up most of the world's information and is where deep learning and LLMs shine. Learn the spectrum from structured to semi-structured to unstructured, how each is stored and processed, and how to turn unstructured data into features or structure.
difficulty: beginner
minutes: 30
prerequisites: [data-types]
visualizations: []
next: data-preprocessing
tags: [structured data, unstructured data, semi-structured, json, text, images, embeddings, document parsing]
practice:
  - q: "Classify: a CSV of orders, a folder of scanned invoices, server logs in JSON lines, customer-call recordings, a Parquet table of sensor readings, product reviews."
    solution: "Structured: CSV of orders, Parquet sensor readings. Semi-structured: JSON-lines logs (self-describing keys, nested, flexible schema). Unstructured: scanned invoices (images), call recordings (audio), product reviews (free text — often stored in a structured table, but the content itself is unstructured)."
  - q: "You must extract invoice number, date, total and vendor from 50,000 PDF invoices. Outline a pipeline."
    solution: "1) Parse: extract embedded text with a PDF library; OCR scanned pages. 2) Extract fields: layout-aware document models or an LLM with a JSON schema (structured outputs). 3) Validate: types, date formats, totals equal sum of line items, known vendor list. 4) Route low-confidence or failed validations to human review. 5) Store results in a structured table with a link to the source file and extraction confidence; measure accuracy on a labelled sample."
  - q: "How do you use unstructured text in a gradient-boosting model alongside tabular features?"
    solution: "Convert text to numeric features: simple statistics (length, counts of keywords), TF-IDF reduced with SVD, sentiment scores, or sentence embeddings (optionally reduced with PCA); or have an LLM extract structured attributes (category, urgency). Concatenate with tabular features, fitting any text transformation on training data only."
interview:
  - q: "Why do deep learning and LLMs dominate on unstructured data while gradient boosting often wins on tabular data?"
    a: "Unstructured data has raw low-level inputs (pixels, characters, samples) whose meaning emerges from local patterns and hierarchy — exactly what convolutional and transformer architectures learn from large datasets, replacing manual feature engineering. Tabular data already consists of meaningful, heterogeneous features with irregular relationships, where tree ensembles handle mixed types, missing values and non-smooth interactions with less data and tuning; deep nets lack a strong inductive bias for such tables."
  - q: "What is semi-structured data and how do you store and query it?"
    a: "Data with self-describing structure (keys, tags) but a flexible or nested schema: JSON, XML, YAML, logs, event payloads. Stored in document databases (MongoDB), JSON columns in PostgreSQL (jsonb), data lakes as JSON/Parquet with nested types, or search engines. Queried with JSON path operators, flattened with tools like pandas.json_normalize, or schema-on-read engines (Spark, DuckDB, BigQuery)."
quiz:
  - kind: mcq
    prompt: "Which is semi-structured?"
    options: ["A SQL table", "A JSON API response with nested objects", "A JPEG photo", "An MP3 file"]
    answer: 1
    explanation: "Self-describing keys with a flexible schema."
  - kind: mcq
    prompt: "Most of the world's data by volume is:"
    options: ["Structured", "Unstructured (text, images, video, audio)", "Ordinal", "Relational"]
    answer: 1
    explanation: "Commonly estimated at 80% or more."
  - kind: mcq
    prompt: "A common way to make unstructured text searchable by meaning is to:"
    options: ["Sort it", "Convert it to embeddings stored in a vector index", "Compress it", "Store it as XML"]
    answer: 1
    explanation: "The basis of semantic search and RAG."
  - kind: mcq
    prompt: "Schema-on-read means:"
    options: ["The schema is enforced when data is written", "Structure is applied when the data is queried", "There is never a schema", "Data is read-only"]
    answer: 1
    explanation: "Typical of data lakes; warehouses use schema-on-write."
---

## [overview] What are structured and unstructured data?

| | Structured | Semi-structured | Unstructured |
|---|---|---|---|
| Shape | fixed rows and typed columns | self-describing, nested, flexible | no predefined data model |
| Examples | SQL tables, CSV, Parquet, spreadsheets | JSON, XML, logs, events, emails' headers | text, PDFs, images, audio, video |
| Storage | relational DBs, warehouses | document DBs, JSON columns, data lakes | object storage (S3), file systems, vector DBs |
| Query | SQL | JSON paths, flattening, schema-on-read | search, embeddings, ML models |
| Typical ML | gradient boosting, linear models | flatten → tabular, or sequence models | CNNs, transformers, LLMs |

Most real systems mix all three: a support ticket has structured fields (customer ID, created_at, priority), semi-structured metadata (JSON tags) and unstructured content (the message text and screenshots).

## [why] Why this matters for AI engineers

- **Unstructured data is the majority** of enterprise information — documents, emails, chats, images, calls — and the core of GenAI applications (RAG, document understanding, multimodal assistants).
- **Different data needs different tools**: SQL and gradient boosting for tables; parsers, OCR, embeddings and transformers for unstructured data.
- **Converting unstructured to structured** (information extraction) is one of the most valuable LLM use cases.
- **Storage and pipelines differ**: tables in warehouses; files in object storage with metadata tables; embeddings in vector indexes.

## [intuition] The intuition

Structured data is a filled-in form: every answer is in a labelled box. Semi-structured data is a letter with headings: there's organisation, but sections vary. Unstructured data is a conversation recording: all the information is there, but you must listen and interpret to extract it. ML — and especially LLMs — are the interpreters.

## [technical] How it works

### Structured data

Schema-on-write: types and constraints are enforced when data is stored. Fast aggregations, joins and indexing. Columnar formats (Parquet) and warehouses are optimised for analytics.

### Semi-structured data

Flatten nested data into tables when needed:

```pysnippet
import pandas as pd
events = [{"user": {"id": 1, "country": "DE"}, "event": "click", "props": {"item": "A", "price": 9.5}}]
pd.json_normalize(events)      # columns: event, user.id, user.country, props.item, props.price
```

Handle schema evolution: new or missing keys, changing types, arrays (explode them into rows).

### Unstructured data pipelines

| Data | Parse / extract | Represent |
|---|---|---|
| Text | cleaning, language detection, tokenisation | TF-IDF, embeddings, LLM features |
| PDFs / documents | text extraction, OCR, layout and table detection | chunks + metadata + embeddings |
| Images | decoding, resizing, normalisation | CNN/ViT embeddings, detected objects |
| Audio | resampling, speech-to-text | spectrograms, audio embeddings, transcripts |
| Video | frame sampling, shot detection | frame embeddings, captions |

Always keep **metadata** in a structured table: source, timestamps, owner, permissions, language, hash, processing version.

### From unstructured to structured

1. **Rules / regex** for very regular formats (dates, IDs).
2. **Classical NLP/CV**: named-entity recognition, classifiers, object detectors.
3. **LLM extraction** with JSON schemas or tool calling — flexible, few-shot, but needs validation, cost control and evaluation.
4. **Embeddings** for similarity search, clustering and as features.

### Storage patterns

- Raw files in object storage (S3/GCS/Azure Blob), referenced by URI.
- Metadata and extracted fields in a warehouse/database.
- Embeddings in a vector database or vector column (pgvector), keyed to the same IDs.

## [simple] A simple program to start with

Structured data fits in a table. Unstructured data, such as a message, does not. We must pull the facts out.

```python
order = {"item": "pen", "quantity": 3}
print("Structured:", order["quantity"])

message = "Hi, please send me 3 pens. Thanks!"
for word in message.split():
    if word.isdigit():
        print("Found in the text:", int(word))
```

```output
Structured: 3
Found in the text: 3
```

**What it does:** In the table we ask for `quantity` directly. In the message we have to search word by word for a number.

## [example] Worked example: support tickets → analytics and routing

Input: 200,000 tickets, each with structured fields, JSON metadata and free text (some with screenshots).

1. Flatten JSON metadata (`app_version`, `device`) into columns.
2. Clean text, detect language, redact PII.
3. LLM extraction with a schema: `{product_area: enum, urgency: low|medium|high, sentiment: enum, refund_requested: bool}`; validate; human-review 2% for accuracy (measured 93% on product_area).
4. Embed each ticket for duplicate detection and semantic search over past resolutions.
5. Result: a structured table that powers dashboards (tickets per product area per release) and a routing model (gradient boosting on structured fields + extracted attributes + embedding PCA components).

## [python_full] Full program (longer)

```python
import json, re
import numpy as np
import pandas as pd

# Semi-structured: nested JSON events -> flat table
events = [
    {"id": 1, "user": {"id": "u1", "country": "DE"}, "event": "purchase", "items": [{"sku": "A", "price": 9.5}, {"sku": "B", "price": 3.0}]},
    {"id": 2, "user": {"id": "u2", "country": "FR"}, "event": "click", "items": []},
    {"id": 3, "user": {"id": "u1"}, "event": "purchase", "items": [{"sku": "C", "price": 20.0}], "coupon": "WELCOME"},
]
flat = pd.json_normalize(events)
print(flat[["id", "event", "user.id", "user.country", "coupon"]], "\n")
items = pd.json_normalize(events, record_path="items", meta=["id", ["user", "id"]])
print(items, "\n")
print("revenue per user:", items.groupby("user.id")["price"].sum().to_dict(), "\n")

# Unstructured text -> structured fields with simple rules (an LLM would generalise better)
tickets = [
    "Order #48213 arrived damaged on 2024-05-02. I want a refund of $45.99!!",
    "How do I change my password? It's not urgent.",
    "URGENT: charged twice for order #50110, total $120.00, please fix",
]
def extract(text):
    order = re.search(r"#(\d+)", text)
    amount = re.search(r"\$(\d+(?:\.\d{2})?)", text)
    date = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return {"order_id": order.group(1) if order else None,
            "amount": float(amount.group(1)) if amount else None,
            "date": date.group(0) if date else None,
            "refund_requested": bool(re.search(r"refund|charged twice", text, re.I)),
            "urgency": "high" if re.search(r"urgent|!!", text, re.I) else "low",
            "n_chars": len(text)}
print(pd.DataFrame([extract(t) for t in tickets]), "\n")

# Unstructured text -> numeric vectors (bag of words / TF-IDF) for similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
docs = ["refund for damaged order", "package arrived broken, want money back",
        "reset my password", "cannot log in to my account", "charged twice for one order"]
vec = TfidfVectorizer().fit(docs)
X = vec.transform(docs)
print("TF-IDF matrix shape:", X.shape)
query = vec.transform(["I forgot my password"])
sims = cosine_similarity(query, X)[0]
print("most similar to 'I forgot my password':", docs[int(np.argmax(sims))], round(float(sims.max()), 3))
print("note: 'broken package' and 'damaged order' share no words -> TF-IDF similarity",
      round(float(cosine_similarity(X[0], X[1])[0, 0]), 3), "; embeddings capture meaning instead")

# Images are arrays: a tiny synthetic grayscale 'image'
img = np.zeros((8, 8))
img[2:6, 2:6] = 1.0
print("\nimage as array", img.shape, "mean brightness", img.mean(), "-> features need models (CNN/ViT embeddings)")
```

## [mistakes] Common mistakes

- **Treating free text as a categorical column** (thousands of unique "categories").
- **Losing metadata** (source, timestamps, permissions) when processing files — critical for RAG access control and freshness.
- **Flattening JSON without handling missing or changing keys**, breaking pipelines when the schema evolves.
- **Trusting LLM-extracted fields without validation or evaluation.**
- **Poor PDF parsing** (lost tables, mixed columns, headers in body text) silently degrading downstream quality.
- **Storing large binaries inside relational tables** instead of object storage with references.

## [summary] Key takeaways

- Structured = fixed typed tables; semi-structured = flexible self-describing (JSON, logs); unstructured = text, documents, images, audio, video.
- Each needs different storage, processing and models.
- Flatten semi-structured data with care for schema evolution; keep metadata for unstructured files.
- Turn unstructured data into features or structure with parsers, embeddings, ML models and validated LLM extraction.
