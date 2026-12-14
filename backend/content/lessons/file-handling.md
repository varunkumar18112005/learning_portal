---
slug: file-handling
summary: Reading and writing files is how data gets into and out of every ML pipeline. Learn open() and context managers, text vs binary modes, encodings, pathlib, streaming large files line by line, and the common formats — CSV, JSON, JSONL and pickle.
difficulty: beginner
minutes: 35
prerequisites: [exception-handling, python-strings]
visualizations: []
next: python-oop
tags: [python, files, open, with, pathlib, csv, json, jsonl, encoding, pickle]
practice:
  - q: "Count the lines and the total number of words in a 20 GB text file without loading it all into memory."
    solution: "lines = words = 0\nwith open(path, encoding='utf-8') as f:\n    for line in f:          # streams one line at a time\n        lines += 1\n        words += len(line.split())"
  - q: "Write a list of dicts to a JSONL file, then read it back."
    solution: "with open('data.jsonl', 'w', encoding='utf-8') as f:\n    for rec in records:\n        f.write(json.dumps(rec, ensure_ascii=False) + '\\n')\nwith open('data.jsonl', encoding='utf-8') as f:\n    loaded = [json.loads(line) for line in f if line.strip()]"
  - q: "Using pathlib, list all .csv files under a data/ directory recursively and print each file's size in KB."
    solution: "from pathlib import Path\nfor p in Path('data').rglob('*.csv'):\n    print(p, round(p.stat().st_size / 1024, 1), 'KB')"
interview:
  - q: "Why use `with open(...) as f:` instead of f = open(...)?"
    a: "The with statement makes the file a context manager: it's closed automatically when the block ends, even if an exception occurs. Unclosed files leak file descriptors, may not flush buffered writes to disk, and on Windows keep the file locked. It's the same pattern used for locks, DB connections and temporary directories."
  - q: "Why is pickle risky, and what would you use instead?"
    a: "Unpickling can execute arbitrary code embedded in the file, so never load pickles from untrusted sources. Pickles are also Python-specific and can break across library versions. Prefer JSON for configs and metadata, Parquet/Arrow for tabular data, NumPy .npy for arrays, and safetensors for model weights (used by Hugging Face precisely because it can't execute code)."
quiz:
  - kind: mcq
    prompt: "Which mode opens a file for appending text?"
    options: ["'r'", "'w'", "'a'", "'rb'"]
    answer: 2
    explanation: "'w' truncates the file; 'a' appends."
  - kind: mcq
    prompt: "What does iterating `for line in f` over a text file do?"
    options: ["Loads the entire file first", "Reads one line at a time (streaming)", "Reads one character at a time", "Reads bytes"]
    answer: 1
    explanation: "Memory use stays small even for huge files."
  - kind: mcq
    prompt: "JSONL (JSON Lines) stores:"
    options: ["One JSON array per file", "One JSON object per line", "Binary JSON", "JSON with comments"]
    answer: 1
    explanation: "Common for datasets and LLM fine-tuning data; streamable and appendable."
  - kind: mcq
    prompt: "Path('data') / 'raw' / 'train.csv' produces:"
    options: ["A string 'data/raw/train.csv' always", "A Path object joining the parts with the OS separator", "A division error", "A list"]
    answer: 1
    explanation: "pathlib overloads / for joining paths."
---

## [overview] What is file handling?

Files are how data enters and leaves your programs. The core tool is `open()`, used inside a `with` block so the file is always closed:

```pysnippet
with open("notes.txt", "w", encoding="utf-8") as f:
    f.write("first line\n")

with open("notes.txt", encoding="utf-8") as f:
    for line in f:
        print(line.rstrip("\n"))
```

Modes:

| Mode | Meaning |
|---|---|
| `"r"` | read text (default) |
| `"w"` | write text — **truncates** existing file |
| `"a"` | append text |
| `"x"` | create; fail if the file exists |
| `"rb"`, `"wb"` | read / write **binary** (images, pickles, model weights) |
| `"r+"` | read and write |

## [why] Why this matters for AI engineers

- **Datasets** arrive as CSV, JSON/JSONL, Parquet, text and image files.
- **Fine-tuning data for LLMs** is typically JSONL (one example per line).
- **Experiment outputs** — logs, metrics, checkpoints, configs — are written to files.
- **Large corpora** don't fit in memory; you must stream them.
- **Encoding errors** and **path bugs** (Windows vs Linux separators) are among the most common pipeline failures.

## [intuition] The intuition

A file is a long tape of bytes on disk. Opening it gives you a read/write head positioned at the start (or the end, for append). Text mode adds a translator that converts bytes to characters using an **encoding** (UTF-8). Iterating line by line moves the head forward a line at a time, so you never need the whole tape in memory.

`with` is a promise: "whatever happens inside, put the tape back properly when done".

## [technical] How it works

### Reading

```pysnippet
with open(path, encoding="utf-8") as f:
    text = f.read()            # whole file as one string (small files only)
with open(path, encoding="utf-8") as f:
    lines = f.readlines()      # list of lines (keeps "\n")
with open(path, encoding="utf-8") as f:
    for line in f:             # streaming, memory-efficient
        process(line)
```

### Writing

`f.write(s)` writes a string (add `"\n"` yourself); `f.writelines(list_of_strings)`; or `print(..., file=f)`.

### Encodings and newlines

- Always pass `encoding="utf-8"`; platform defaults differ (Windows often uses cp1252).
- Use `errors="replace"` to survive occasional bad bytes when reading messy data.
- Text mode converts `\r\n` to `\n` on read. For CSV writing, pass `newline=""` to avoid blank lines on Windows.

### pathlib

```pysnippet
from pathlib import Path
data_dir = Path("data")
train = data_dir / "raw" / "train.csv"          # OS-correct joins
train.exists(), train.suffix, train.stem, train.parent
train.read_text(encoding="utf-8"); train.write_text("x", encoding="utf-8")
(data_dir / "processed").mkdir(parents=True, exist_ok=True)
list(data_dir.rglob("*.jsonl"))                  # recursive search
```

### Common formats

| Format | Module | Notes |
|---|---|---|
| CSV | `csv`, pandas | tabular text; watch quoting, delimiters, types |
| JSON | `json` | configs, API payloads; `json.dump(obj, f, indent=2)` |
| JSONL | `json` per line | datasets, logs, LLM fine-tuning data; streamable |
| Parquet | pandas / pyarrow | columnar, compressed, typed — best for large tables |
| NumPy | `np.save` / `np.load` | arrays |
| pickle | `pickle` | any Python object; **unsafe for untrusted input** |
| safetensors | `safetensors` | model weights, safe and fast |
| YAML | `yaml` (PyYAML) | human-friendly configs; use `safe_load` |

### Large files

Stream line by line, read in chunks (`f.read(1 << 20)`), or use pandas `chunksize` / Parquet with column selection. Memory-map big binary arrays with `np.memmap`.

### Atomic writes

Write to a temporary file, then `os.replace(tmp, final)`. A crash mid-write then never leaves a half-written checkpoint or config.

### Errors to expect

`FileNotFoundError`, `PermissionError`, `IsADirectoryError`, `UnicodeDecodeError`, `json.JSONDecodeError`.

## [example] Worked example: preparing fine-tuning data

You have Q&A pairs in a CSV and need chat-format JSONL:

1. Read rows with `csv.DictReader` (handles quoted commas).
2. Skip rows with empty question or answer; count them.
3. For each row write one line: `{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}` via `json.dumps(..., ensure_ascii=False)`.
4. Write to `train.jsonl.tmp`, then rename to `train.jsonl` atomically.
5. Validate by reading it back line by line and checking every line parses and has two messages.

## [python] In code

```python
import csv, json, os, tempfile
from pathlib import Path

work = Path(tempfile.mkdtemp())
print("working in", work.name)

# Write and read text, streaming line by line
notes = work / "notes.txt"
with open(notes, "w", encoding="utf-8") as f:
    for i in range(5):
        f.write(f"line {i}: naïve café ☕\n")
with open(notes, "a", encoding="utf-8") as f:
    print("appended line", file=f)
with open(notes, encoding="utf-8") as f:
    n_lines = sum(1 for _ in f)
print("lines:", n_lines, "| first line:", notes.read_text(encoding="utf-8").splitlines()[0])

# CSV in, JSONL out (chat fine-tuning format)
csv_path = work / "qa.csv"
with open(csv_path, "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["question", "answer"])
    w.writerows([["What is 2+2?", "4"], ["Capital of France?", "Paris, of course"], ["", "orphan answer"]])

out_path, tmp_path = work / "train.jsonl", work / "train.jsonl.tmp"
written = skipped = 0
with open(csv_path, encoding="utf-8", newline="") as src, open(tmp_path, "w", encoding="utf-8") as dst:
    for row in csv.DictReader(src):
        q, a = row["question"].strip(), row["answer"].strip()
        if not q or not a:
            skipped += 1
            continue
        record = {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}
        dst.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1
os.replace(tmp_path, out_path)                       # atomic rename
print(f"written {written}, skipped {skipped}")

# Validate the JSONL
with open(out_path, encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]
print(all(len(r["messages"]) == 2 for r in records), records[1]["messages"][1]["content"])

# JSON config round trip
cfg_path = work / "config.json"
cfg_path.write_text(json.dumps({"lr": 3e-4, "layers": [64, 32]}, indent=2), encoding="utf-8")
print(json.loads(cfg_path.read_text(encoding="utf-8")))

# pathlib: find files and sizes
for p in sorted(work.glob("*")):
    print(f"{p.name:15s} {p.suffix:7s} {p.stat().st_size:5d} bytes")

# Handling missing files and bad encodings
try:
    open(work / "missing.txt", encoding="utf-8")
except FileNotFoundError as e:
    print("FileNotFoundError:", Path(e.filename).name)
bad = work / "latin1.txt"
bad.write_bytes("café".encode("latin-1"))
try:
    bad.read_text(encoding="utf-8")
except UnicodeDecodeError:
    print("UnicodeDecodeError; with errors='replace':", bad.read_text(encoding="utf-8", errors="replace"))
```

## [mistakes] Common mistakes

- **Opening with `"w"` when you meant `"a"`**, wiping the file.
- **Forgetting `encoding="utf-8"`**, leading to platform-dependent bugs.
- **`f.read()` on huge files**, exhausting memory.
- **Building paths with string concatenation** (`"data/" + name`) instead of `pathlib`.
- **Loading pickles from untrusted sources.**
- **Writing checkpoints non-atomically**, so a crash leaves a corrupt file.

## [summary] Key takeaways

- Use `with open(path, mode, encoding="utf-8")` so files always close.
- Stream large files line by line or in chunks.
- Use `pathlib` for portable paths and file discovery.
- Know the formats: CSV, JSON/JSONL, Parquet, `.npy`, safetensors; avoid untrusted pickles.
- Write important files atomically.
