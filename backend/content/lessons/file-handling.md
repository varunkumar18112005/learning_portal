---
slug: file-handling
summary: "Learn to read and write text, CSV and JSON files, add to a file, and deal with files that are missing."
difficulty: beginner
minutes: 35
prerequisites: [exception-handling, python-strings]
visualizations: []
next: python-oop
tags: [python, files, open, with, pathlib, csv, json, jsonl, encoding, pickle]
practice:
  - q: "Count the lines and words in a very large text file without loading it all into memory."
    solution: "lines = words = 0\nwith open(path, encoding='utf-8') as file:\n    for line in file:          # one line at a time\n        lines += 1\n        words += len(line.split())"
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

**File handling** means saving information in a file and reading it back. Variables disappear when the program ends; a file stays.

```pysnippet
with open("notes.txt", "w") as file:
    file.write("Buy milk")

with open("notes.txt", "r") as file:
    print(file.read())
```

The letter tells Python what you want to do:

| Letter | Meaning |
|---|---|
| `"r"` | read the file |
| `"w"` | write a new file (old text is removed) |
| `"a"` | add to the end of the file |

`with` closes the file for you when you finish.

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
train.read_text(encoding="utf-8")
train.write_text("x", encoding="utf-8")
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

## [example] Worked example: a small diary

```python
with open("diary.txt", "w", encoding="utf-8") as file:
    file.write("Monday: started learning Python\n")
    file.write("Tuesday: wrote my first loop\n")

with open("diary.txt", encoding="utf-8") as file:
    text = file.read()

print(text)
```

```output
Monday: started learning Python
Tuesday: wrote my first loop
```

- `"w"` opens the file for writing and creates it if needed.
- `\n` ends a line.
- `with` closes the file for you, even if an error happens.

## [python] Programs for working with files

These programs create their own files, so you can run them safely.

### Add to a file and read it line by line

`"w"` replaces everything in the file. `"a"` adds at the end.

```python
with open("tasks.txt", "w", encoding="utf-8") as file:
    file.write("buy milk\n")

with open("tasks.txt", "a", encoding="utf-8") as file:
    file.write("call the bank\n")
    file.write("finish the report\n")

with open("tasks.txt", encoding="utf-8") as file:
    for number, line in enumerate(file, start=1):
        print(number, line.strip())
```

```output
1 buy milk
2 call the bank
3 finish the report
```

`strip()` removes the line ending that comes with each line.

### Count lines and words

```python
with open("note.txt", "w", encoding="utf-8") as file:
    file.write("Files keep data\nafter a program ends\n")

lines = 0
words = 0
with open("note.txt", encoding="utf-8") as file:
    for line in file:
        lines += 1
        words += len(line.split())

print("lines:", lines, "words:", words)
```

```output
lines: 2 words: 7
```

The loop reads one line at a time. `line.split()` cuts the line into words, and `len` counts them.

### Write and read a CSV file

CSV is a simple table: one row per line, with commas between the columns.

```python
import csv

with open("marks.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["name", "marks"])
    writer.writerow(["Asha", 82])
    writer.writerow(["Ben", 67])

with open("marks.csv", newline="", encoding="utf-8") as file:
    for row in csv.DictReader(file):
        print(row["name"], "scored", int(row["marks"]))
```

```output
Asha scored 82
Ben scored 67
```

Everything read from a CSV is text, so convert numbers with `int()` or `float()`.

### Save a dictionary as JSON

```python
import json

settings = {"theme": "dark", "font_size": 14, "sound": True}

with open("settings.json", "w", encoding="utf-8") as file:
    json.dump(settings, file, indent=2)

with open("settings.json", encoding="utf-8") as file:
    loaded = json.load(file)

print(loaded["theme"], loaded["font_size"])
print(loaded == settings)
```

```output
dark 14
True
```

`json.dump` writes the dictionary to the file and `json.load` reads it back. The last line shows that nothing has changed.

### Handle a missing file

```python
try:
    with open("missing.txt", encoding="utf-8") as file:
        print(file.read())
except FileNotFoundError:
    print("That file does not exist")
```

```output
That file does not exist
```

Opening a file that does not exist gives a `FileNotFoundError`. We catch it and show a friendly message.

### Work with paths and folders

```python
from pathlib import Path

folder = Path("reports")
folder.mkdir(exist_ok=True)

for month in ["jan", "feb"]:
    (folder / f"{month}.txt").write_text("sales report", encoding="utf-8")

for path in sorted(folder.glob("*.txt")):
    print(path.name, path.stat().st_size, "bytes")
```

```output
feb.txt 12 bytes
jan.txt 12 bytes
```

`mkdir` makes the folder. `folder / "jan.txt"` joins a folder and a file name. `glob("*.txt")` finds all the text files.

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
