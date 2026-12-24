---
slug: tokenization
summary: Tokenization splits text into the units a model actually sees. Learn word, character and subword tokenization, how Byte-Pair Encoding, WordPiece and SentencePiece/Unigram build vocabularies, byte-level BPE used by GPT models, special tokens and chat templates, and the practical consequences — context limits, cost, multilingual fairness, numbers and code — with a BPE tokenizer built from scratch.
difficulty: intermediate
minutes: 45
prerequisites: [text-preprocessing, python-strings]
visualizations: []
next: stemming
tags: [tokenization, bpe, byte pair encoding, wordpiece, sentencepiece, subword, vocabulary, tokens, tiktoken, special tokens]
practice:
  - q: "Why do modern LLMs use subword tokenization instead of whole words or characters?"
    solution: "Word vocabularies are huge and can't represent unseen words (out-of-vocabulary problem); character sequences are very long, making attention expensive and learning harder. Subwords balance both: frequent words are single tokens, rare words split into meaningful pieces ('unbelievable' → 'un', 'believ', 'able'), any string can be encoded (especially with byte-level BPE), and vocabulary size stays manageable (32k–200k)."
  - q: "A BPE corpus has word counts: 'low' 5, 'lower' 2, 'newest' 6, 'widest' 3, characters as initial symbols. Which pair is merged first?"
    solution: "Count adjacent pairs weighted by word frequency: 'e s' appears in newest (6) and widest (3) = 9, 's t' also 9, 'l o' = 5 + 2 = 7, 'o w' = 7, 'w e' = 2 + 6 = 8, 'n e' 6, 'e w' 6. The most frequent are 'e s' and 's t' at 9 (tie broken by order, e.g. 'e s' first), giving the new symbol 'es'."
  - q: "Your API bills by tokens. The same text costs 1.8× more in Hindi than in English. Why?"
    solution: "Tokenizers are trained mostly on English-heavy data, so English words often become one token while other scripts are split into many smaller pieces (or bytes). More tokens per word means higher cost, slower generation and less content per context window. Multilingual tokenizers with larger vocabularies and balanced training data reduce this gap."
interview:
  - q: "Explain how Byte-Pair Encoding builds a vocabulary and tokenizes new text."
    a: "Training: start with a base vocabulary of characters (or all 256 bytes for byte-level BPE), represent each word in the corpus as a sequence of symbols, then repeatedly count all adjacent symbol pairs (weighted by word frequency), merge the most frequent pair into a new symbol, and record the merge — until the vocabulary reaches the target size. Encoding: split new text into the base symbols, then apply the learned merges in the order they were learned (priority by rank) until no more apply. Frequent words become single tokens, rare words decompose into subwords, and byte-level BPE guarantees any input can be encoded without unknown tokens."
  - q: "What practical issues arise from tokenization in LLM applications?"
    a: "Context limits and cost are measured in tokens, not words (~0.75 English words per token); token counts differ across languages and for code/JSON. Tokenization affects arithmetic and spelling (numbers split unpredictably, models struggle to count letters), leading/trailing whitespace changes tokens, and mismatched tokenizers between models break embeddings or fine-tuning. Special tokens (BOS/EOS, chat-role markers) must follow the model's chat template, and user text containing special-token strings must be handled safely to avoid prompt-injection via control tokens."
quiz:
  - kind: mcq
    prompt: "Byte-level BPE guarantees:"
    options: ["One token per word", "Any input string can be encoded without unknown tokens", "Shorter sequences than words", "Language-specific vocabularies"]
    answer: 1
    explanation: "All 256 bytes are in the base vocabulary."
  - kind: mcq
    prompt: "WordPiece (BERT) marks word-internal subwords with:"
    options: ["A leading space", "The prefix ##", "Brackets", "Capital letters"]
    answer: 1
    explanation: "e.g. 'play', '##ing'."
  - kind: numeric
    prompt: "Roughly how many tokens for 300 English words, at ~0.75 words per token?"
    answer: 400
    tolerance: 20
    explanation: "300 / 0.75."
  - kind: mcq
    prompt: "SentencePiece differs from classic BPE implementations by:"
    options: ["Requiring pre-tokenized words", "Treating input as a raw stream including spaces (marked ▁), language-independent", "Only working for English", "Using no vocabulary"]
    answer: 1
    explanation: "Used by T5, LLaMA 2 and many multilingual models."
---

## [overview] What is tokenization?

**Tokenization** maps text to a sequence of integer **token IDs** from a fixed vocabulary; models only ever see these IDs.

| Approach | Example for "unhappiness" | Pros | Cons |
|---|---|---|---|
| Word | `unhappiness` (or `[UNK]`) | short sequences | huge vocab, unknown words |
| Character | `u n h a p p i n e s s` | tiny vocab, no unknowns | long sequences |
| **Subword** | `un happi ness` | balanced, handles rare words | tokenizer-dependent quirks |
| Byte-level BPE | bytes merged into subwords | any string, no unknowns | non-Latin text uses more tokens |

Subword algorithms:

- **BPE** (GPT-2/3/4, LLaMA 3, RoBERTa): merge most frequent pairs.
- **WordPiece** (BERT): merge pairs that most increase likelihood; `##` marks continuation.
- **Unigram LM** (SentencePiece; T5, ALBERT, many multilingual models): start large, prune tokens that least reduce likelihood.
- **SentencePiece**: library treating text as a raw stream; spaces become `▁`.

## [why] Why this matters for AI engineers

- **Context windows, latency and API pricing are counted in tokens.**
- Tokenization explains many LLM quirks: weak letter counting, odd arithmetic, whitespace sensitivity, worse efficiency in some languages.
- Fine-tuning, embeddings and serving must use **the exact tokenizer** of the model; chat templates and special tokens must be right.
- Chunking for RAG and truncation decisions need **token-accurate** lengths.

## [intuition] The intuition

Think of compressing a book by inventing abbreviations for the most common letter combinations: "th", then "the", then " the". Repeat until you have, say, 50,000 abbreviations. Common words become a single symbol; rare words are spelled with a few smaller symbols; nothing is ever unspellable. That's BPE.

## [technical] How it works

### BPE training

1. Pre-tokenize (split on spaces/punctuation, often keeping the leading space with the word: `" the"`).
2. Represent words as symbol sequences (characters or bytes) with counts.
3. Repeat: count adjacent pairs (× word frequency), merge the most frequent, record the merge.
4. Stop at target vocabulary size (e.g. 50,257 for GPT-2, ~100k for GPT-4's `cl100k`, 128k for LLaMA 3).

### Encoding

Apply merges in learned order to each pre-token; map symbols to IDs. Decoding concatenates token strings (bytes → UTF-8).

### Special tokens

`<|endoftext|>`, `[CLS]`, `[SEP]`, `[PAD]`, `[MASK]`, `<s>`, chat-role markers. Chat templates wrap messages in model-specific special tokens — use the tokenizer's `apply_chat_template`.

### Practical numbers

English ≈ 4 characters or 0.75 words per token; code and non-Latin scripts typically need more tokens.

```pysnippet
import tiktoken
enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode("Tokenization isn't free!")
print(ids, [enc.decode([i]) for i in ids], len(ids))

from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tok.tokenize("unbelievably tokenized"))        # ['unbelievably', 'token', '##ized']
```

## [simple] A simple program to start with

Tokenization cuts text into pieces, and gives each piece a number.

```python
sentence = "the cat saw the dog"
tokens = sentence.split()

numbers = {}
for token in tokens:
    if token not in numbers:
        numbers[token] = len(numbers)

print("Tokens:", tokens)
print("Numbers:", [numbers[token] for token in tokens])
```

```output
Tokens: ['the', 'cat', 'saw', 'the', 'dog']
Numbers: [0, 1, 2, 0, 3]
```

**What it does:** A model cannot read letters; it needs numbers. Both times, "the" gets the same number, 0. Modern models cut long words into smaller parts too.

## [example] Worked example: BPE merges by hand

Corpus counts: `low` ×5, `lower` ×2, `newest` ×6, `widest` ×3 (with end-of-word marker `_`).

Pair counts: `e s` 9, `s t` 9, `t _` 9, `w e` 8, `l o` 7, `o w` 7, …

1. Merge `e s` → `es` (9). Words: `n e w es t _`, `w i d es t _`.
2. Merge `es t` → `est` (9).
3. Merge `est _` → `est_` (9).
4. Merge `l o` → `lo` (7), then `lo w` → `low` (7).

Now `lowest` (unseen) encodes as `low est_` — two meaningful pieces.

## [python_full] Full program (longer)

```python
import re
from collections import Counter

def get_pair_counts(vocab):
    pairs = Counter()
    for symbols, freq in vocab.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[a, b] += freq
    return pairs

def merge_pair(vocab, pair):
    merged = {}
    for symbols, freq in vocab.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged[tuple(out)] = freq
    return merged

def train_bpe(word_counts, num_merges, verbose=False):
    vocab = {tuple(w) + ("_",): c for w, c in word_counts.items()}
    merges = []
    for step in range(num_merges):
        pairs = get_pair_counts(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)                     # ties resolved by first occurrence
        if verbose:
            print(f"merge {step + 1}: {best[0]!r} + {best[1]!r} (count {pairs[best]})")
        vocab = merge_pair(vocab, best)
        merges.append(best)
    return merges, vocab

def encode_word(word, merges):
    symbols = list(word) + ["_"]
    rank = {pair: i for i, pair in enumerate(merges)}
    while True:
        candidates = [(rank[p], i) for i, p in enumerate(zip(symbols, symbols[1:])) if p in rank]
        if not candidates:
            return symbols
        _, i = min(candidates)                               # apply the earliest-learned merge first
        symbols = symbols[:i] + [symbols[i] + symbols[i + 1]] + symbols[i + 2:]

# Worked example
merges, vocab = train_bpe({"low": 5, "lower": 2, "newest": 6, "widest": 3}, 6, verbose=True)
for w in ["lowest", "newer", "wider"]:
    print(f"{w!r} -> {encode_word(w, merges)}")

# Train on a larger text and look at compression and rare words
text = """Machine learning models learn patterns from data. Deep learning models learn representations.
Learning rate schedules help models train. Tokenizers split text into tokens; tokenization affects cost.
Transformers process tokens with attention. Attention lets every token attend to every other token.""" * 3
words = re.findall(r"[a-z]+", text.lower())
merges, _ = train_bpe(Counter(words), 80)
for w in ["learning", "tokenization", "transformers", "untrainable", "relearned"]:
    print(f"{w:13s} -> {' '.join(encode_word(w, merges))}")
chars = sum(len(w) + 1 for w in words)
tokens = sum(len(encode_word(w, merges)) for w in words)
print(f"\ncorpus: {len(words)} words, {chars} characters -> {tokens} BPE tokens ({chars / tokens:.1f} chars/token after 80 merges)")

# Byte-level view: why non-English text costs more tokens with an English-trained vocabulary
for s in ["hello", "café", "नमस्ते", "😀"]:
    print(f"{s!r}: {len(s)} characters, {len(s.encode('utf-8'))} UTF-8 bytes (byte-level BPE starts from these)")
print(f"rule of thumb: 300 English words ~ {300 / 0.75:.0f} tokens")
```

## [mistakes] Common mistakes

- **Estimating context/cost in words or characters** instead of tokens.
- **Using a different tokenizer** than the model was trained with (or a mismatched version).
- **Hand-building chat prompts** instead of the model's chat template; missing BOS/EOS tokens.
- **Truncating without care**, cutting off instructions or answers.
- **Assuming one token per word** in non-English languages or code.
- **Letting user input inject special tokens** — sanitize or encode them as normal text.

## [summary] Key takeaways

- Tokenizers map text to IDs; models only see tokens.
- Subword methods (BPE, WordPiece, Unigram/SentencePiece) balance vocabulary size and sequence length and avoid unknown words.
- BPE repeatedly merges the most frequent adjacent pair; encoding applies merges in learned order.
- Tokens drive cost, context limits and many LLM quirks — always use the model's own tokenizer and chat template.
