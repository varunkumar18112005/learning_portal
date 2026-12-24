---
slug: python-strings
summary: "Strings hold text. Learn to slice, clean, split, join, search and format text."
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

A **string** is text. You write it inside quotes:

```pysnippet
name = "Asha"
city = 'Chennai'
```

Each letter has a position, and counting starts at **0**. In `"Asha"`, position 0 is `A` and position 1 is `s`.

You can join strings, cut out a part, change them to capital letters, search in them and more. A string itself never changes: `name.upper()` gives you a **new** string and leaves `name` as it was.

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

`word[0:3]` starts at position 0 and stops **before** position 3, so you get three letters. A step of `-1` reads the word backwards.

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

## [example] Worked example: clean up a typed name

People type names with extra spaces and mixed capitals. String methods tidy them up.

```python
typed = "   aSHA   kumar "

parts = typed.split()              # split on spaces, extra spaces vanish
clean = " ".join(parts).title()    # join with one space, capitalise each word

print("Typed:", repr(typed))
print("Clean:", repr(clean))
print("Initials:", parts[0][0].upper() + parts[1][0].upper())
```

```output
Typed: '   aSHA   kumar '
Clean: 'Asha Kumar'
Initials: AK
```

`repr()` prints the quotes too, so you can see the hidden spaces.

## [python] Programs for strings

### Indexing and slicing

Positions start at 0. Negative positions count from the end.

```python
word = "PYTHON"

print(word[0])       # first letter
print(word[-1])      # last letter
print(word[0:3])     # positions 0, 1, 2
print(word[3:])      # from position 3 to the end
print(word[::-1])    # reversed
print(len(word))
```

```output
P
N
PYT
HON
NOHTYP
6
```

### Common string methods

```python
text = "I like tea"

print(text.upper())
print(text.lower())
print(text.replace("tea", "coffee"))
print(text.find("like"))        # position where it starts
print(text.count("e"))
print(text.startswith("I"))
print(text)                     # the original never changes
```

```output
I LIKE TEA
i like tea
I like coffee
2
2
True
I like tea
```

A string cannot be changed. Each method returns a **new** string.

### split and join

```python
line = "apple,banana,mango"

fruits = line.split(",")
print(fruits)
print(" | ".join(fruits))
```

```output
['apple', 'banana', 'mango']
apple | banana | mango
```

`split(",")` cuts the text at every comma and gives a list. `join` does the opposite and puts ` | ` between the items.

### Format numbers in an f-string

```python
item = "Laptop"
price = 54999.5
rating = 0.876

print(f"{item} costs {price:,.2f}")
print(f"Rating: {rating:.1%}")
print(f"|{item:<10}|{item:>10}|")     # pad on the right, pad on the left
```

```output
Laptop costs 54,999.50
Rating: 87.6%
|Laptop    |    Laptop|
```

`,.2f` adds a comma for thousands and keeps 2 decimals. `.1%` shows a percentage. `<10` and `>10` fill up to 10 places with spaces.

### Check what a string contains

```python
pin = "4821"

print(pin.isdigit())
print("abc".isalpha())
print("@" in "asha@example.com")
```

```output
True
True
True
```

`isdigit` asks "only digits?" and `isalpha` asks "only letters?". `in` looks for a character anywhere in the text.

### Is it a palindrome?

```python
word = "Level"
lower = word.lower()

if lower == lower[::-1]:
    print(word, "reads the same backwards")
else:
    print(word, "is not a palindrome")
```

```output
Level reads the same backwards
```

We change the word to small letters and compare it with itself read backwards. "level" is the same in both directions.

### Count the vowels

```python
sentence = "Learning Python is fun"
vowels = 0

for letter in sentence.lower():
    if letter in "aeiou":
        vowels += 1

print("Vowels:", vowels)
```

```output
Vowels: 6
```

The loop looks at one letter at a time. If the letter is one of a, e, i, o, u, we add 1.

### Find patterns with re

`re` searches for a pattern instead of exact text. `\d+` means "one or more digits".

```python
import re

message = "Order 1523 was shipped on 12 May. Call 98765 for help."

print(re.findall(r"\d+", message))
print(re.search(r"Order (\d+)", message).group(1))
```

```output
['1523', '12', '98765']
1523
```

`findall` gives every number in the text. `search` finds the number that comes after the word "Order".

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
