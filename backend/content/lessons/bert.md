---
slug: bert
summary: BERT is a bidirectional transformer encoder pretrained with masked language modelling, then fine-tuned for classification, NER, question answering and embeddings. Learn the architecture and input format ([CLS], [SEP], segment and position embeddings), WordPiece, the MLM masking recipe, next-sentence prediction and why later models dropped it, fine-tuning heads, the BERT family (RoBERTa, DistilBERT, ALBERT, DeBERTa, ModernBERT), sentence embeddings, and when encoders beat LLMs.
difficulty: intermediate
minutes: 45
prerequisites: [transformers, tokenization, transfer-learning]
visualizations: [attention]
next: gpt-architecture
tags: [bert, masked language model, encoder, wordpiece, fine-tuning, roberta, distilbert, deberta, sentence embeddings, cls token]
practice:
  - q: "In BERT's MLM pretraining, 15% of tokens are selected. What happens to them and why?"
    solution: "Of the selected tokens, 80% are replaced with [MASK], 10% with a random token, and 10% left unchanged; the model must predict the original token at all selected positions. Since [MASK] never appears at fine-tuning time, the random and unchanged cases reduce the pretrain/fine-tune mismatch and force the model to keep a good representation of every token, not just masked ones."
  - q: "How is BERT fine-tuned for extractive question answering (SQuAD)?"
    solution: "Input: [CLS] question [SEP] passage [SEP]. Two vectors (start and end) are learned; each passage token's final hidden state is dotted with them to produce start and end logits; softmax over positions; training maximises the log-likelihood of the true start and end. At inference, choose the best valid span (start ≤ end, max length) — or [CLS] for 'no answer' in SQuAD 2.0."
  - q: "Why does using BERT's raw [CLS] vector or mean-pooled outputs give poor sentence similarity without further training?"
    solution: "BERT wasn't trained to place semantically similar sentences close together; its embedding space is anisotropic and dominated by frequency and position features. Sentence-BERT fine-tunes BERT in a siamese setup on sentence pairs (NLI, paraphrases) with contrastive/triplet objectives, producing embeddings where cosine similarity reflects meaning."
interview:
  - q: "Compare BERT and GPT."
    a: "Both are transformers. BERT is an encoder with bidirectional self-attention, pretrained with masked language modelling; every token sees the whole sentence, giving strong representations for understanding tasks (classification, NER, extractive QA, retrieval embeddings), but it can't naturally generate text. GPT is a decoder with causal attention, pretrained with next-token prediction; it generates text and, at scale, does in-context learning and instruction following. Encoders are small, fast and cheap to fine-tune for fixed tasks; decoders are general-purpose but larger and costlier. Encoder–decoders (T5, BART) combine them for seq2seq."
  - q: "When would you choose a BERT-style model over an LLM today?"
    a: "For high-volume, latency-sensitive, well-defined tasks with labelled data: classification, NER, PII detection, reranking (cross-encoders), and embeddings for semantic search/RAG. A fine-tuned 100–400M-parameter encoder can match or beat prompted LLMs on such tasks at a tiny fraction of the cost, run on CPU, and give stable outputs. LLMs win when tasks are open-ended, labels change often, there's little training data, or generation/reasoning is needed — and they can generate training labels to distil into an encoder."
quiz:
  - kind: mcq
    prompt: "BERT's attention is:"
    options: ["Causal (left-to-right)", "Bidirectional — every token attends to all tokens", "Only local", "Recurrent"]
    answer: 1
    explanation: "Encoder-only."
  - kind: mcq
    prompt: "The [CLS] token's final hidden state is typically used for:"
    options: ["Token-level tagging", "Sequence-level classification", "Generating text", "Padding"]
    answer: 1
    explanation: "A pooled representation of the input."
  - kind: numeric
    prompt: "BERT-base parameters in millions (to the nearest million)?"
    answer: 110
    tolerance: 1
    explanation: "12 layers, hidden 768, 12 heads (≈109.5M)."
  - kind: mcq
    prompt: "RoBERTa improved BERT mainly by:"
    options: ["Adding decoders", "More data, longer training, dynamic masking and dropping NSP", "Using CNNs", "Smaller vocabulary"]
    answer: 1
    explanation: "Training recipe matters."
---

## [overview] What is BERT?

**BERT** (Bidirectional Encoder Representations from Transformers; Devlin et al., Google, 2018) is a **transformer encoder** pretrained on large unlabelled text, then **fine-tuned** with a small task head.

| | BERT-base | BERT-large |
|---|---|---|
| layers | 12 | 24 |
| hidden size | 768 | 1024 |
| heads | 12 | 16 |
| parameters | 110M | ≈335M (often quoted as 340M) |
| vocabulary | 30,522 WordPiece | same |
| max length | 512 tokens | 512 |

Input = token embeddings + **segment** (A/B) embeddings + learned **position** embeddings:

`[CLS] the cat sat [SEP] it was tired [SEP]`

Pretraining objectives:

- **Masked Language Modelling (MLM)**: predict 15% selected tokens (80% `[MASK]`, 10% random, 10% unchanged).
- **Next Sentence Prediction (NSP)**: is sentence B the real next sentence? (Later shown to be unnecessary — dropped by RoBERTa.)

## [why] Why this matters for AI engineers

- BERT-style encoders are the **workhorses of production NLP**: classification, NER, PII detection, search ranking, intent detection.
- **Embedding models** for semantic search and RAG (Sentence-BERT, E5, BGE, GTE) and **cross-encoder rerankers** are BERT-family encoders.
- BERT popularised the **pretrain → fine-tune** paradigm that underlies all foundation models.

## [intuition] The intuition

A fill-in-the-blank exercise: "The [MASK] barked at the mailman." To fill it you use words on **both** sides — "barked" (after) strongly suggests "dog". Training on billions of such blanks teaches BERT grammar, facts and word meaning in context. Then, like a well-read student, it needs only a little task-specific practice to classify reviews or find names.

## [technical] How it works

### Fine-tuning heads

| Task | Head |
|---|---|
| Sentence classification | linear layer on [CLS] (or mean-pooled) vector |
| Sentence-pair (NLI, paraphrase) | [CLS] A [SEP] B [SEP] → classifier |
| Token classification (NER) | linear layer on every token |
| Extractive QA | start/end logits over passage tokens |
| Reranking (cross-encoder) | [CLS] query [SEP] document → relevance score |

Typical hyperparameters: LR 2e-5 to 5e-5, batch 16–32, 2–4 epochs, warmup 10%, max length 128–512.

### WordPiece

Greedy longest-match-first from the vocabulary; continuation pieces prefixed `##`: "embeddings" → `em ##bed ##ding ##s`.

### The BERT family

| Model | Change |
|---|---|
| RoBERTa | more data and steps, dynamic masking, no NSP, byte-level BPE |
| DistilBERT | knowledge distillation: 40% smaller, ~60% faster, ~97% of quality |
| ALBERT | parameter sharing, factorised embeddings |
| ELECTRA | replaced-token detection — more sample-efficient |
| DeBERTa (v3) | disentangled attention, strong on benchmarks |
| ModernBERT (2024) | RoPE, longer context (8k), faster attention |
| Domain models | BioBERT, ClinicalBERT, FinBERT, LegalBERT, CodeBERT |
| Multilingual | mBERT, XLM-RoBERTa |

### Embeddings

Raw BERT vectors are poor for similarity; use **Sentence-BERT**-style models trained contrastively (bi-encoders) for retrieval, and cross-encoders for reranking.

```pysnippet
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
fill = pipeline("fill-mask", model="bert-base-uncased")
fill("The [MASK] barked at the mailman.")[:3]           # dog, ...

tok = AutoTokenizer.from_pretrained("bert-base-uncased")
enc = tok("the cat sat", "it was tired")
print(tok.convert_ids_to_tokens(enc["input_ids"]), enc["token_type_ids"])
model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=2)

from sentence_transformers import SentenceTransformer
emb = SentenceTransformer("all-MiniLM-L6-v2").encode(["How do I reset my password?", "Password reset steps"])
```

## [simple] A simple program to start with

BERT learns by guessing a hidden word from the words on **both** sides.

```python
sentences = ["I drink hot tea", "I drink cold water", "we drink hot coffee", "I drink hot tea"]

def guess(before, after):
    counts = {}
    for sentence in sentences:
        words = sentence.split()
        for i in range(1, len(words) - 1):
            if words[i - 1] == before and words[i + 1] == after:
                counts[words[i]] = counts.get(words[i], 0) + 1
    return counts

print("drink ___ tea:", guess("drink", "tea"))
print("drink ___ water:", guess("drink", "water"))
```

```output
drink ___ tea: {'hot': 2}
drink ___ water: {'cold': 1}
```

**What it does:** With only "drink", the hidden word could be "hot" or "cold". The word **after** the gap makes it clear. That is why BERT reads in both directions.

## [example] Worked example: counting BERT-base parameters

- Embeddings: tokens 30,522 × 768 = 23.44M; positions 512 × 768 = 0.39M; segments 2 × 768; LayerNorm 1,536 → **23.84M**.
- Each layer: attention Q, K, V, O = 4 × (768² + 768) = 2.36M; FFN 768 × 3072 × 2 + biases = 4.72M; two LayerNorms 3,072 → **7.09M**; × 12 = **85.05M**.
- Pooler (dense on [CLS]): 768² + 768 = 0.59M.
- Total ≈ **109.5M**.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) WordPiece tokenization: greedy longest-match-first with ## continuation pieces
VOCAB = {"[CLS]", "[SEP]", "[MASK]", "[UNK]", "the", "cat", "sat", "it", "was", "tired", "em", "##bed", "##ding", "##s",
         "un", "##believ", "##able", "token", "##ization", "##ize", "play", "##ing", "##ed", "dog", "bark", "##s"}
def wordpiece(word):
    pieces, start = [], 0
    while start < len(word):
        end, piece = len(word), None
        while end > start:
            cand = word[start:end] if start == 0 else "##" + word[start:end]
            if cand in VOCAB:
                piece = cand
                break
            end -= 1
        if piece is None:
            return ["[UNK]"]
        pieces.append(piece)
        start = end
    return pieces
for w in ["embeddings", "unbelievable", "tokenization", "playing", "xyz"]:
    print(f"{w:13s} -> {wordpiece(w)}")

# 2) Input format: tokens, segment ids, positions
a, b = "the cat sat".split(), "it was tired".split()
tokens = ["[CLS]"] + a + ["[SEP]"] + b + ["[SEP]"]
segments = [0] * (len(a) + 2) + [1] * (len(b) + 1)
print("\ntokens:  ", tokens)
print("segments:", segments)
print("positions:", list(range(len(tokens))))

# 3) MLM masking recipe: select 15%, then 80% [MASK] / 10% random / 10% unchanged
def mask_tokens(tokens, vocab, p=0.15):
    out, labels = list(tokens), [None] * len(tokens)
    for i, t in enumerate(tokens):
        if t in ("[CLS]", "[SEP]") or rng.random() >= p:
            continue
        labels[i] = t
        r = rng.random()
        if r < 0.8:
            out[i] = "[MASK]"
        elif r < 0.9:
            out[i] = str(rng.choice(vocab))
    return out, labels
words = [w for w in VOCAB if not w.startswith(("[", "##"))]
corpus = [["[CLS]"] + list(rng.choice(words, 30)) + ["[SEP]"] for _ in range(2000)]
stats = {"selected": 0, "masked": 0, "random": 0, "unchanged": 0, "total": 0}
for sent in corpus:
    masked, labels = mask_tokens(sent, words)
    for orig, new, lab in zip(sent, masked, labels):
        if orig in ("[CLS]", "[SEP]"):
            continue
        stats["total"] += 1
        if lab is None:
            continue
        stats["selected"] += 1
        stats["masked" if new == "[MASK]" else "unchanged" if new == orig else "random"] += 1
sel = stats["selected"]
print(f"\nselected {sel / stats['total']:.1%} of tokens: [MASK] {stats['masked'] / sel:.1%}, random {stats['random'] / sel:.1%}, "
      f"unchanged {stats['unchanged'] / sel:.1%} (a random replacement can occasionally equal the original)")
example, labels = mask_tokens("[CLS] the dog sat it was tired [SEP]".split(), words, p=0.3)
print("example input :", " ".join(example))
print("predict at    :", [(i, l) for i, l in enumerate(labels) if l])

# 4) Parameter count of BERT-base
def bert_params(V=30522, P=512, d=768, L=12, ff=3072):
    emb = V * d + P * d + 2 * d + 2 * d
    layer = 4 * (d * d + d) + (d * ff + ff) + (ff * d + d) + 2 * 2 * d
    return emb, layer, emb + L * layer + (d * d + d)
emb, layer, total = bert_params()
print(f"\nBERT-base: embeddings {emb:,}, per layer {layer:,}, total {total:,}")
print(f"BERT-large: {bert_params(d=1024, L=24, ff=4096)[2]:,}")

# 5) Bidirectional vs causal attention masks for a 5-token input
n = 5
print("\nBERT (bidirectional) mask:\n", np.ones((n, n), int))
print("GPT (causal) mask:\n", np.tril(np.ones((n, n), int)))
```

## [mistakes] Common mistakes

- **Using raw BERT [CLS] vectors as sentence embeddings** — use sentence-embedding models.
- **Exceeding 512 tokens** silently (truncation) — chunk long documents or use long-context encoders.
- **Wrong tokenizer/casing** (cased vs uncased model).
- **High learning rates** (≥ 1e-4) when fully fine-tuning → divergence or forgetting.
- **Generating text with BERT** — use a decoder or encoder–decoder.
- **Ignoring smaller variants** (DistilBERT, MiniLM) that meet latency targets.

## [summary] Key takeaways

- BERT is a bidirectional transformer encoder pretrained with masked language modelling.
- Inputs use [CLS]/[SEP], WordPiece tokens, segment and position embeddings; heads are added for each task.
- RoBERTa, DistilBERT, DeBERTa, ModernBERT and domain variants improve speed or accuracy.
- Encoders remain the best value for classification, NER, reranking and embeddings; LLMs handle open-ended generation.
