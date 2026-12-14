---
slug: python-strings
summary: Strings hold text — the raw material of NLP and every LLM application. Learn indexing and slicing, the essential string methods, f-strings, Unicode and encodings, and regular expressions for cleaning and extracting text.
difficulty: beginner
minutes: 35
prerequisites: [python-variables]
visualizations: []
next: python-collections
tags: [python, strings, f-strings, slicing, unicode, encoding, regex, text processing]
practice:
  - q: "Given s = '  Hello, World!  ', produce 'hello world' (lowercase, no punctuation, no outer spaces)."
    solution: "import string; s.strip().lower().translate(str.maketrans('', '', string.punctuation)) → 'hello world'. Or re.sub(r'[^\\w\\s]', '', s).strip().lower()."
  - q: "Why is building a long string with += in a loop slow, and what's the alternative?"
    solution: "Strings are immutable, so each += creates a new string and copies everything so far: O(n²) total for n pieces. Collect pieces in a list and call ''.join(pieces) once, which is O(n)."
  - q: "Extract all email addresses and all 4-digit years from a block of text using regular expressions."
    solution: "emails = re.findall(r'[\\w.+-]+@[\\w-]+\\.[\\w.-]+', text); years = re.findall(r'\\b(?:19|20)\\d{2}\\b', text). Use raw strings for patterns and \\b for word boundaries."
interview:
  - q: "What's the difference between str and bytes, and why does encoding matter?"
    a: "str is a sequence of Unicode code points (abstract characters); bytes is a sequence of raw 8-bit values. Encoding (usually UTF-8) converts str → bytes for files and networks; decoding converts back. Reading a file with the wrong encoding gives UnicodeDecodeError or mojibake ('Ã©' instead of 'é'). Always pass encoding='utf-8' explicitly when opening text files, and remember len() counts code points, not bytes or LLM tokens."
  - q: "How would you clean raw text before feeding it to a model?"
    a: "Depends on the model. For classical NLP: normalise Unicode (NFKC), lowercase, strip HTML, collapse whitespace, remove or replace URLs/emails/numbers, and possibly remove punctuation and stop words. For transformer/LLM inputs, do much less: keep case and punctuation (the tokenizer handles them), but fix encoding issues, strip markup and boilerplate, normalise whitespace, and deduplicate. Over-cleaning can remove signal."
quiz:
  - kind: mcq
    prompt: "What does 'machine'[1:4] return?"
    options: ["'mac'", "'ach'", "'achi'", "'chi'"]
    answer: 1
    explanation: "Indices 1, 2, 3 (end exclusive)."
  - kind: mcq
    prompt: "What does 'a,b,,c'.split(',') return?"
    options: ["['a', 'b', 'c']", "['a', 'b', '', 'c']", "['a,b,,c']", "An error"]
    answer: 1
    explanation: "Empty fields between consecutive separators are kept."
  - kind: numeric
    prompt: "len('héllo') in Python 3?"
    answer: 5
    tolerance: 0
    explanation: "len counts code points; the UTF-8 encoding is 6 bytes."
  - kind: mcq
    prompt: "Strings in Python are:"
    options: ["Mutable", "Immutable", "Mutable only with methods", "Arrays of bytes"]
    answer: 1
    explanation: "Methods return new strings."
  - kind: mcq
    prompt: "f'{0.123456:.2%}' produces:"
    options: ["'0.12'", "'12.35%'", "'0.12%'", "'12%'"]
    answer: 1
    explanation: "The % format multiplies by 100 and adds a percent sign."
---

## [overview] What are strings?

A **string** (`str`) is an **immutable sequence of Unicode characters**:

```pysnippet
s = "Large Language Model"
s2 = 'single quotes work too'
doc = """Triple quotes
span multiple lines."""
path = r"C:\data\new"          # raw string: backslashes are literal
```

Strings support indexing, slicing, iteration, `in`, concatenation (`+`), repetition (`*`) and dozens of methods. Because they're immutable, every method **returns a new string**.

## [why] Why this matters for AI engineers

- **NLP and LLM work is text work**: cleaning documents, building prompts, parsing model outputs, chunking text for RAG.
- **Prompt templates** are f-strings or template strings.
- **Parsing LLM output** (extracting JSON, code blocks, answers) uses string methods and regex.
- **Encoding problems** (UTF-8 vs others, emojis, accents) break data pipelines in confusing ways.
- **Logging and reporting** use formatted strings everywhere.

## [intuition] The intuition

A string is a row of numbered boxes, each holding one character. Index 0 is the first box; index −1 is the last. A slice `s[a:b]` takes boxes from `a` up to **but not including** `b`, like cutting a ribbon between marks.

Immutability means you never edit the ribbon in place: you always cut a new one. That's why many small edits in a loop are slow, and why `"".join(parts)` exists.

## [technical] How it works

### Indexing and slicing

```pysnippet
s = "transformer"
s[0], s[-1]        # 't', 'r'
s[0:5], s[5:]      # 'trans', 'former'
s[::-1]            # 'remrofsnart' (reversed)
s[::2]             # every second character
```

Slices never raise IndexError; out-of-range bounds are clipped.

### Essential methods

| Purpose | Methods |
|---|---|
| Case | `lower()`, `upper()`, `title()`, `casefold()` |
| Whitespace | `strip()`, `lstrip()`, `rstrip()` |
| Search | `find()`, `index()`, `count()`, `startswith()`, `endswith()`, `in` |
| Split / join | `split(sep, maxsplit)`, `rsplit()`, `splitlines()`, `sep.join(items)` |
| Replace | `replace(old, new)`, `translate()` |
| Tests | `isdigit()`, `isalpha()`, `isalnum()`, `isspace()` |
| Prefix/suffix | `removeprefix()`, `removesuffix()` |

`split()` with no argument splits on any whitespace run and drops empty strings.

### f-strings and formatting

```pysnippet
name, acc, n = "bert", 0.91734, 12000
f"{name}: acc={acc:.2%}, n={n:,}"      # 'bert: acc=91.73%, n=12,000'
f"{acc:.3f} | {n:>8} | {name!r}"       # fixed decimals, right-align, repr
f"{acc=}"                              # 'acc=0.91734' (debug form)
```

### Unicode and encodings

- `str` holds **code points**; `bytes` holds raw bytes.
- `"é".encode("utf-8")` → `b'\xc3\xa9'` (2 bytes); `b.decode("utf-8")` reverses it.
- The same visible character can have different code-point sequences ("é" as one code point or "e" + combining accent). Normalise with `unicodedata.normalize("NFKC", s)` before comparing or deduplicating.
- Always open text files with `encoding="utf-8"`.

### Regular expressions

The `re` module matches patterns:

```pysnippet
import re
re.findall(r"\d+", "3 cats and 12 dogs")       # ['3', '12']
re.sub(r"\s+", " ", "too    many   spaces")     # collapse whitespace
m = re.search(r"Answer:\s*(\w+)", llm_output)   # capture a group
if m:
    answer = m.group(1)
```

Key syntax: `.` any char, `\d` digit, `\w` word char, `\s` whitespace, `*` `+` `?` quantifiers, `[...]` character sets, `(...)` groups, `^` `$` anchors, `\b` word boundary. Always use raw strings (`r"..."`) for patterns; compile patterns you reuse with `re.compile`.

### Performance

- Build big strings with `"".join(list_of_parts)`, not `+=` in a loop.
- `in` on strings is fast substring search.

## [example] Worked example: parsing an LLM answer

The model returns:

```text
Let me think step by step...
Final answer: Paris
Confidence: 0.92
```

1. Find the answer: `re.search(r"Final answer:\s*(.+)", out).group(1).strip()` → `"Paris"`.
2. Find the confidence: `float(re.search(r"Confidence:\s*([0-9.]+)", out).group(1))` → `0.92`.
3. Guard against missing matches: if `re.search` returns `None`, log the raw output and fall back (or re-prompt). In production, prefer structured outputs (JSON mode / tool calls) over regex parsing.

## [python] In code

```python
import re, string, unicodedata

s = "  Hello, World! Transformers are GREAT.  "
clean = s.strip().lower().translate(str.maketrans("", "", string.punctuation))
print(repr(clean))
print(clean.split(), "|", "-".join(clean.split()))

word = "transformer"
print(word[0], word[-1], word[0:5], word[5:], word[::-1], word.count("r"), word.find("form"))

# f-string formatting
name, acc, n = "bert", 0.91734, 12000
print(f"{name}: acc={acc:.2%}, n={n:,}, {acc=:.3f}")
print(f"|{name:<8}|{n:>8}|{acc:^10.3f}|")

# Unicode: code points vs bytes, normalisation
w = "héllo"
print(len(w), len(w.encode("utf-8")), w.encode("utf-8"))
a, b = "caf\u00e9", "cafe\u0301"                       # same look, different code points
print(a == b, unicodedata.normalize("NFC", a) == unicodedata.normalize("NFC", b))

# Regex extraction from model output
out = """Let me think step by step...
Final answer: Paris
Confidence: 0.92"""
answer = re.search(r"Final answer:\s*(.+)", out)
conf = re.search(r"Confidence:\s*([0-9.]+)", out)
print("answer:", answer.group(1).strip() if answer else None, " confidence:", float(conf.group(1)) if conf else None)

text = "Contact ana@example.com or bob.smith@data.ai. Founded 1998, renamed 2021; code 12345."
print(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]*\w", text))
print(re.findall(r"\b(?:19|20)\d{2}\b", text))
print(re.sub(r"\s+", " ", "too    many \n\n spaces").strip())

# join vs += performance
import time
parts = ["token"] * 200_000
t = time.perf_counter(); out_s = ""
for p in parts:
    out_s += p
t_concat = time.perf_counter() - t
t = time.perf_counter(); out_j = "".join(parts); t_join = time.perf_counter() - t
print(f"+= loop {t_concat * 1e3:.1f} ms, join {t_join * 1e3:.2f} ms, equal: {out_s == out_j}")
```

## [mistakes] Common mistakes

- **Forgetting strings are immutable**: `s.upper()` doesn't change `s`; assign the result.
- **Opening files without `encoding="utf-8"`** (platform defaults differ, especially on Windows).
- **Using `+=` in loops** for large strings.
- **Regex without raw strings**, so `\b` becomes a backspace character.
- **Assuming `len(text)` equals the number of LLM tokens.** Tokens are usually ~4 characters of English on average; count with the model's tokenizer.
- **Over-cleaning text for transformers** (lowercasing, removing punctuation) and losing signal.

## [summary] Key takeaways

- Strings are immutable Unicode sequences; slicing is `[start:stop:step]`, end-exclusive.
- Know the core methods: `strip`, `split`, `join`, `replace`, `lower`, `startswith`, `find`.
- f-strings handle formatting (`:.2f`, `:.1%`, `:,`, alignment, `=`).
- Encode/decode explicitly with UTF-8 and normalise Unicode; use `re` for patterns.
