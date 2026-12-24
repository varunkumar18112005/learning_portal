---
slug: seq2seq
summary: Sequence-to-sequence models map an input sequence to an output sequence of different length — translation, summarisation, speech-to-text, code generation. Learn the encoder–decoder architecture, the bottleneck problem and how attention solved it, teacher forcing and exposure bias, decoding with greedy search, beam search and sampling, evaluation with BLEU/ROUGE, and how modern transformer encoder–decoders (T5, BART, Whisper) and decoder-only LLMs handle seq2seq tasks.
difficulty: intermediate
minutes: 45
prerequisites: [rnn, lstm, self-attention]
visualizations: [attention]
next: bert
tags: [seq2seq, encoder decoder, machine translation, beam search, teacher forcing, bahdanau attention, bleu, rouge, decoding]
practice:
  - q: "Why did the original RNN encoder–decoder struggle with long sentences, and how did attention fix it?"
    solution: "The encoder compressed the entire input into one fixed-size vector, a bottleneck that lost information for long inputs, so translation quality dropped with sentence length. Attention (Bahdanau et al., 2015) lets the decoder, at every step, compute a weighted average of all encoder hidden states, with weights based on relevance to the current decoder state. Information no longer has to squeeze through a single vector, and the weights act as soft alignments."
  - q: "Greedy decoding picks 'the' (p = 0.5) then 'cat' (p = 0.4); an alternative first word 'a' (p = 0.4) is followed by 'cat' (p = 0.9). Which sequence has the higher probability, and which decoding method finds it?"
    solution: "the cat: 0.5 × 0.4 = 0.20. a cat: 0.4 × 0.9 = 0.36. The second is more probable, but greedy commits to 'the' at step 1. Beam search with beam width ≥ 2 keeps both prefixes and finds 'a cat'."
  - q: "What is exposure bias?"
    solution: "With teacher forcing, the decoder is always fed the ground-truth previous token during training, but at inference it receives its own predictions. Early mistakes put it in states it never saw in training and errors compound. Mitigations: scheduled sampling, sequence-level training, and large models and data that make the issue smaller."
interview:
  - q: "Explain decoding strategies for sequence generation and when to use each."
    a: "Greedy: pick the argmax token each step; fast but can miss higher-probability sequences. Beam search: keep the top-k partial hypotheses by cumulative log-probability (with length normalisation); good for tasks with one correct-ish output like translation, summarisation and ASR, though large beams can produce bland or short outputs. Sampling with temperature, top-k or nucleus (top-p): adds diversity for open-ended generation like chat and creative writing. Constrained decoding (grammars, JSON schemas) enforces structure. Other knobs: repetition penalties, stop sequences, max length. For LLM apps: temperature 0 / greedy for deterministic extraction, moderate temperature with top-p for conversation."
quiz:
  - kind: mcq
    prompt: "Teacher forcing means that during training the decoder receives:"
    options: ["Its own previous prediction", "The ground-truth previous token", "Random tokens", "The encoder output only"]
    answer: 1
    explanation: "Fast, stable training; causes exposure bias."
  - kind: mcq
    prompt: "Beam search with beam width 1 is equivalent to:"
    options: ["Sampling", "Greedy decoding", "Exhaustive search", "Nucleus sampling"]
    answer: 1
    explanation: "Keeps a single hypothesis."
  - kind: mcq
    prompt: "BLEU measures:"
    options: ["Semantic similarity using embeddings", "n-gram precision overlap with reference translations, with a brevity penalty", "Perplexity", "Recall of named entities"]
    answer: 1
    explanation: "ROUGE is recall-oriented (summarisation)."
  - kind: mcq
    prompt: "Attention in seq2seq computes, at each decoder step:"
    options: ["A single fixed context vector", "A weighted sum of all encoder states", "The next input token", "The loss"]
    answer: 1
    explanation: "Weights from decoder–encoder relevance scores."
---

## [overview] What is sequence-to-sequence?

**Seq2seq** models transform an input sequence $x_{1..n}$ into an output sequence $y_{1..m}$, where $m$ may differ from $n$.

$$p(y \mid x) = \prod_{t=1}^{m} p(y_t \mid y_{<t}, x)$$

Architecture:

- **Encoder** reads the input into representations ($h_1..h_n$).
- **Decoder** generates outputs one token at a time, conditioned on the encoder and previous outputs.
- **Attention / cross-attention** lets each decoder step look at all encoder states.

History: RNN encoder–decoder (Sutskever et al., Cho et al., 2014) → + attention (Bahdanau 2015, Luong 2015) → Transformer (2017) → pretrained encoder–decoders **T5, BART, mBART, Whisper**; decoder-only **LLMs** treat seq2seq as "prompt → continuation".

Applications: translation, summarisation, question answering, speech recognition, text-to-SQL, code generation, grammar correction, data-to-text.

## [why] Why this matters for AI engineers

- Every generation system — from translation APIs to LLM chat — is a seq2seq model plus a **decoding strategy**.
- Decoding choices (beam, temperature, top-p, constraints) strongly affect **quality, diversity, latency and cost**.
- Evaluating generated text (BLEU, ROUGE, chrF, BERTScore, LLM-as-judge, human review) is a core skill.

## [intuition] The intuition

A human interpreter listens to the whole sentence (encoder), then speaks the translation word by word (decoder). Early systems forced the interpreter to memorise the entire sentence as one "gist" before speaking — fine for short sentences, hopeless for long ones. Attention lets the interpreter glance back at the relevant part of the original sentence while producing each word.

## [technical] How it works

### Attention (Bahdanau-style)

At decoder step $t$ with state $s_{t-1}$:

$$e_{t,i} = v^\top \tanh(W s_{t-1} + U h_i), \quad \alpha_{t,i} = \text{softmax}_i(e_{t,i}), \quad c_t = \sum_i \alpha_{t,i} h_i$$

The context $c_t$ feeds the decoder. Transformers replace this with scaled dot-product **cross-attention**.

### Training

Maximise $\sum_t \log p(y_t \mid y_{<t}, x)$ with **teacher forcing**; label smoothing; padding masks; shared subword vocabularies.

### Decoding

| Method | Behaviour |
|---|---|
| Greedy | argmax each step |
| Beam search (k = 4–10) | keep top-k prefixes by total log-prob; length normalisation $\frac{\log p}{\text{len}^\alpha}$ |
| Sampling: temperature, top-k, top-p | diverse outputs |
| Constrained | forced tokens, grammars, JSON schemas |

### Evaluation

- **BLEU**: geometric mean of modified n-gram precisions (n = 1–4) × brevity penalty — translation.
- **ROUGE-1/2/L**: n-gram / longest-common-subsequence recall — summarisation.
- **chrF, COMET, BERTScore**: character-level or learned metrics correlating better with humans.
- Human evaluation and task-specific checks (factual consistency) remain essential.

```pysnippet
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tok = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")
model = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-de")
ids = tok(["The weather is nice today."], return_tensors="pt")
out = model.generate(**ids, num_beams=5, max_new_tokens=40, length_penalty=1.0)
print(tok.batch_decode(out, skip_special_tokens=True))
```

## [simple] A simple program to start with

Seq2seq turns one sequence into another: read everything first, then write.

```python
dictionary = {"I": "je", "eat": "mange", "bread": "du pain"}

def encoder(sentence):
    return sentence.split()            # read and remember

def decoder(memory):
    output = []
    for word in memory:                # write one part at a time
        output.append(dictionary[word])
    return " ".join(output)

memory = encoder("I eat bread")
print("Memory:", memory)
print("French:", decoder(memory))
```

```output
Memory: ['I', 'eat', 'bread']
French: je mange du pain
```

**What it does:** The **encoder** reads the input and the **decoder** writes the output. A real model does not use a dictionary; it learns from many translated sentences.

## [example] Worked example: BLEU-style precision

Reference: "the cat is on the mat". Candidate: "the cat the cat on the mat".

- Unigram clipped matches: the (min(3, 2) = 2), cat (1), on (1), mat (1) → 5 / 7 = 0.714.
- Bigrams: candidate has "the cat"×2, "cat the", "cat on", "on the", "the mat"; reference bigrams: the cat, cat is, is on, on the, the mat → clipped matches: the cat (1), on the (1), the mat (1) = 3 / 6 = 0.5.
- Repetition is penalised by **clipping** counts to the reference. (The code below adds add-one smoothing for n > 1, so it prints p2 = 4/7 = 0.571.)

## [python_full] Full program (longer)

```python
import numpy as np
from collections import Counter
from math import exp, log

# 1) BLEU from scratch (single reference, n = 1..4, brevity penalty, add-one smoothing for n > 1)
def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
def bleu(candidate, reference, max_n=4):
    c, r = candidate.split(), reference.split()
    precisions = []
    for n in range(1, max_n + 1):
        cand, ref = ngrams(c, n), ngrams(r, n)
        clipped = sum(min(cnt, ref[g]) for g, cnt in cand.items())
        total = max(sum(cand.values()), 1)
        precisions.append((clipped + (n > 1)) / (total + (n > 1)))
    bp = 1.0 if len(c) > len(r) else exp(1 - len(r) / max(len(c), 1))
    return bp * exp(sum(log(p) for p in precisions) / max_n), precisions
ref = "the cat is on the mat"
for cand in ["the cat is on the mat", "the cat the cat on the mat", "a cat is on the mat", "the mat"]:
    score, p = bleu(cand, ref)
    print(f"BLEU {score:.3f}  p1={p[0]:.3f} p2={p[1]:.3f}  {cand!r}")

# 2) Greedy vs beam search on a toy conditional model p(next token | previous token)
next_probs = {"<s>": {"the": 0.5, "a": 0.4, "one": 0.1},
              "the": {"cat": 0.4, "dog": 0.35, "</s>": 0.25}, "a": {"cat": 0.9, "</s>": 0.1}, "one": {"cat": 1.0},
              "cat": {"sat": 0.6, "</s>": 0.4}, "dog": {"sat": 0.7, "</s>": 0.3}, "sat": {"</s>": 1.0}}
def greedy():
    seq, lp = ["<s>"], 0.0
    while seq[-1] != "</s>":
        tok, p = max(next_probs[seq[-1]].items(), key=lambda kv: kv[1])
        seq.append(tok)
        lp += log(p)
    return seq[1:-1], lp
def beam_search(width, alpha=0.0):
    beams = [(["<s>"], 0.0)]
    finished = []
    while beams:
        candidates = [(seq + [tok], lp + log(p)) for seq, lp in beams for tok, p in next_probs[seq[-1]].items()]
        candidates.sort(key=lambda b: b[1], reverse=True)
        beams = []
        for seq, lp in candidates[:width]:
            (finished if seq[-1] == "</s>" else beams).append((seq, lp))
    norm = lambda b: b[1] / (len(b[0]) - 1) ** alpha                     # optional length normalisation
    best = max(finished, key=norm)
    return best[0][1:-1], best[1]
seq, lp = greedy()
print(f"\ngreedy:        {' '.join(seq)!r:18s} p = {exp(lp):.3f}")
for w in [1, 2, 3]:
    seq, lp = beam_search(w)
    print(f"beam width {w}:  {' '.join(seq)!r:18s} p = {exp(lp):.3f}")
seq, lp = beam_search(3, alpha=1.0)
print(f"beam 3, length-normalised: {' '.join(seq)!r} p = {exp(lp):.3f}")
print("beam search keeps 'a' alive at step 1 and finds the more probable sentence that greedy missed")

# 3) Sampling with temperature: diversity vs determinism
rng = np.random.default_rng(0)
def sample(temperature):
    seq = ["<s>"]
    while seq[-1] != "</s>":
        toks, ps = zip(*next_probs[seq[-1]].items())
        logits = np.log(np.array(ps)) / temperature
        q = np.exp(logits - logits.max())
        q /= q.sum()
        seq.append(toks[rng.choice(len(toks), p=q)])
    return " ".join(seq[1:-1])
for T in [0.1, 1.0, 2.0]:
    outs = Counter(sample(T) for _ in range(500))
    print(f"temperature {T}: {len(outs)} distinct outputs, most common {outs.most_common(2)}")

# 4) Attention as soft alignment: decoder state compared with encoder states
encoder_states = {"le": np.array([1.0, 0.1, 0.0]), "chat": np.array([0.1, 1.0, 0.1]), "dort": np.array([0.0, 0.2, 1.0])}
for word, query in [("the", np.array([1.0, 0.0, 0.0])), ("cat", np.array([0.0, 1.0, 0.0])), ("sleeps", np.array([0.0, 0.1, 1.0]))]:
    scores = np.array([query @ h for h in encoder_states.values()]) * 3
    a = np.exp(scores) / np.exp(scores).sum()
    print(f"generating {word!r:9s} attends to:", {k: round(float(v), 2) for k, v in zip(encoder_states, a)})
```

## [mistakes] Common mistakes

- **Judging generation only by BLEU/ROUGE** — they miss meaning and factuality; add human or model-based evaluation.
- **Beam search for open-ended chat** (bland, repetitive) or **high-temperature sampling for extraction** (inconsistent).
- **No length normalisation**, so beams prefer short outputs.
- **Forgetting padding masks** in batched encoders/decoders.
- **Truncating long inputs silently** — summarisers miss key content.
- **Train/inference mismatch** in tokenisation or special tokens.

## [summary] Key takeaways

- Seq2seq = encoder + autoregressive decoder; attention removes the fixed-vector bottleneck.
- Training uses teacher forcing (beware exposure bias); inference needs a decoding strategy.
- Greedy is fast, beam search finds higher-probability outputs, sampling adds diversity.
- Evaluate with BLEU/ROUGE/chrF plus semantic and human checks; T5/BART/Whisper and LLMs are today's seq2seq workhorses.
