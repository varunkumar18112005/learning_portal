---
slug: pretraining
summary: Pretraining teaches an LLM language and world knowledge by next-token prediction on trillions of tokens. Learn the data pipeline (crawling, extraction, language ID, quality filtering, deduplication with MinHash, PII and toxicity filtering, data mixtures), training setup (warmup and cosine schedules, batch size, mixed precision, AdamW, memory per parameter), parallelism (data, tensor, pipeline, ZeRO/FSDP), monitoring loss spikes, and benchmark contamination.
difficulty: advanced
minutes: 50
prerequisites: [gpt-architecture, optimizers, tokenization]
visualizations: []
next: llm-fine-tuning
tags: [pretraining, llm training, data pipeline, deduplication, minhash, quality filtering, data mixture, learning rate schedule, fsdp, zero, mixed precision, contamination]
practice:
  - q: "Why is deduplication so important for pretraining data?"
    solution: "Web crawls contain massive exact and near-duplicate content (boilerplate, mirrors, templated pages). Duplicates waste compute, make the model memorise and regurgitate text (privacy and copyright risk), distort the data distribution toward repeated content, and can leak benchmark test sets into training. Deduplication (exact hashes, MinHash/LSH for near-duplicates, substring dedup) improves quality per token and reduces memorisation."
  - q: "Estimate GPU memory for fully training a 7B model with AdamW in mixed precision, ignoring activations."
    solution: "Rule of thumb ≈ 16 bytes/parameter: bf16 weights (2) + bf16 gradients (2) + fp32 master weights (4) + Adam first and second moments (4 + 4) = 16 bytes → 7×10⁹ × 16 = 112 GB, more than one 80 GB GPU. Hence sharding (ZeRO/FSDP) across GPUs, plus activation checkpointing for activations."
  - q: "Your training loss suddenly spikes and doesn't recover. Name three causes and responses."
    solution: "(1) Learning rate too high or instability in attention logits/norms — lower the LR, add QK-norm or z-loss, use gradient clipping. (2) Bad data batch (corrupt or repetitive data) — skip the batch and inspect the data shard. (3) Numerical issues in low precision (overflow) — check bf16/fp8 settings and loss scaling. Standard practice: roll back to the last good checkpoint and resume with a changed seed, a data skip, or adjusted hyperparameters."
interview:
  - q: "Walk through how an LLM pretraining dataset is built."
    a: "Start from sources: Common Crawl web snapshots, code repositories, books, papers, Wikipedia, curated and licensed data, and synthetic data. Extract text from HTML (removing boilerplate), identify languages (fastText LID), and apply quality filters: heuristic rules (length, symbol ratios, repetition, stop-word presence) and model-based classifiers (e.g. classifiers trained to recognise reference-quality or educational text). Deduplicate exactly and fuzzily (MinHash + LSH) within and across dumps, remove PII and toxic or unsafe content, and respect robots.txt, licences and opt-outs. Decontaminate against evaluation benchmarks. Tokenise, then design the mixture (web, code, math, multilingual proportions; upsample high-quality sources), possibly with curriculum or annealing on the best data at the end of training. Ablate decisions with small proxy models."
quiz:
  - kind: mcq
    prompt: "MinHash with LSH is used for:"
    options: ["Tokenisation", "Fast near-duplicate detection", "Learning-rate scheduling", "Quantisation"]
    answer: 1
    explanation: "Estimates Jaccard similarity of shingle sets."
  - kind: numeric
    prompt: "Bytes per parameter for mixed-precision AdamW training (rule of thumb)?"
    answer: 16
    tolerance: 0
    explanation: "2 + 2 + 4 + 4 + 4."
  - kind: mcq
    prompt: "A typical LLM learning-rate schedule is:"
    options: ["Constant", "Linear warmup then cosine (or linear) decay", "Increasing forever", "Random"]
    answer: 1
    explanation: "Warmup stabilises early training."
  - kind: mcq
    prompt: "Benchmark contamination means:"
    options: ["The benchmark is too hard", "Test questions appeared in training data, inflating scores", "The model is quantised", "The tokenizer changed"]
    answer: 1
    explanation: "Decontaminate and use fresh, held-out evals."
---

## [overview] What is LLM pretraining?

**Pretraining** trains a randomly initialised transformer on a huge corpus with **next-token prediction**, producing a **base model** with broad knowledge and language ability.

| Stage | What happens |
|---|---|
| Data collection | web crawls, code, books, papers, curated/licensed and synthetic data |
| Processing | text extraction, language ID, quality filtering, dedup, PII/toxicity filtering, decontamination |
| Tokeniser | BPE/SentencePiece trained on a sample |
| Mixture design | proportions of web, code, math, multilingual; upsampling high-quality data |
| Training | AdamW, warmup + cosine decay, large batches (millions of tokens), bf16/fp8, parallelism |
| Annealing / mid-training | final phase on best data, long-context extension |
| Evaluation | loss/perplexity, benchmarks, contamination checks |

Scale: frontier and open models are trained on **10–30+ trillion tokens**, on thousands of GPUs, for weeks to months.

## [why] Why this matters for AI engineers

- Most engineers won't pretrain frontier models, but **continued pretraining** on domain data (legal, medical, code, a new language), **small-model pretraining**, and **data curation** skills are increasingly common.
- Understanding pretraining explains **model capabilities and limits**: knowledge cutoffs, memorisation, biases from data, multilingual gaps, contamination of benchmark scores.
- The same infrastructure (FSDP, mixed precision, checkpointing) is used for fine-tuning.

## [intuition] The intuition

Pretraining is reading an enormous library while constantly guessing the next word. To guess well across everything — recipes, Python code, physics papers, forum arguments — the model must absorb grammar, facts, reasoning patterns and styles. What goes into the library matters enormously: duplicated junk wastes reading time; high-quality, diverse text makes a smarter reader.

## [technical] How it works

### Data quality

- **Heuristic filters**: word count, mean word length, symbol-to-word ratio, fraction of lines ending in punctuation, repeated n-grams, stop-word presence.
- **Model-based filters**: classifiers scoring "educational" or reference-like quality.
- **Deduplication**: exact (hashes) and fuzzy — MinHash signatures over word n-gram shingles approximate Jaccard similarity; LSH banding finds candidate pairs.
- **Safety and privacy**: PII removal, toxicity filtering, licence/opt-out compliance.
- **Decontamination**: remove n-gram overlaps with evaluation sets.

### Optimisation

- **AdamW** (β₁ 0.9, β₂ 0.95, weight decay 0.1), gradient clipping 1.0.
- **LR schedule**: linear warmup (a few thousand steps) → cosine decay to ~10% (or warmup-stable-decay).
- **Batch size**: ramps up to millions of tokens per step.
- **Precision**: bf16 (or fp8) compute with fp32 master weights.
- Stability tricks: QK-norm, z-loss, careful init, loss-spike rollback.

### Parallelism

| Type | Splits |
|---|---|
| Data parallel | batches across GPUs (gradients all-reduced) |
| ZeRO / FSDP | optimizer states, gradients, weights sharded across data-parallel GPUs |
| Tensor parallel | matrices within a layer |
| Pipeline parallel | layers across GPUs |
| Sequence/context parallel | long sequences |
| Expert parallel | MoE experts |

Memory per parameter for mixed-precision AdamW ≈ 16 bytes (+ activations; reduce with activation checkpointing).

```pysnippet
# Continued pretraining of a small model on domain text with Hugging Face
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, DataCollatorForLanguageModeling
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
args = TrainingArguments("cpt", per_device_train_batch_size=8, gradient_accumulation_steps=8, learning_rate=2e-5,
                         lr_scheduler_type="cosine", warmup_ratio=0.02, bf16=True, max_steps=5000, gradient_checkpointing=True)
Trainer(model=model, args=args, train_dataset=tokenized_domain_text,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
```

## [simple] A simple program to start with

In pretraining, the model reads a lot of text and learns which word comes next.

```python
text = "the cat sat on the mat the cat ran".split()

follows = {}
for word, next_word in zip(text, text[1:]):
    follows.setdefault(word, []).append(next_word)

print("After 'the':", follows["the"])
print("Best guess:", max(set(follows["the"]), key=follows["the"].count))
```

```output
After 'the': ['cat', 'mat', 'cat']
Best guess: cat
```

**What it does:** Nobody writes the answers: the next word in the text **is** the answer. A real model does this with an enormous amount of text.

## [example] Worked example: planning a small pretraining run

Goal: a 1B-parameter model, 100B tokens (over-trained vs Chinchilla's 20B for better inference efficiency).

- Compute: 6 × 1e9 × 1e11 = 6e20 FLOPs. At 400 TFLOP/s effective per GPU: 1.5e6 GPU-seconds ≈ 417 GPU-hours → ~13 hours on 32 GPUs.
- Memory: 16 GB for weights/grads/optimizer (16 bytes × 1B) — fits per GPU even without sharding; activations dominate at long sequences.
- Batch: 2M tokens/step with 2,048-token sequences → 1,024 sequences per step → 50,000 steps; warmup 2,000 steps; cosine to 10% of peak LR 3e-4.

## [python_full] Full program (longer)

```python
import numpy as np, re, hashlib

rng = np.random.default_rng(0)

# 1) Heuristic quality filters (Gopher/C4-style rules)
def quality_ok(doc):
    words = doc.split()
    if not 20 <= len(words) <= 100_000:
        return False, "length"
    if not 3 <= np.mean([len(w) for w in words]) <= 10:
        return False, "word length"
    if sum(not re.search(r"[a-zA-Z]", w) for w in words) / len(words) > 0.3:
        return False, "symbols"
    trigrams = [" ".join(words[i:i + 3]) for i in range(len(words) - 2)]
    if trigrams and 1 - len(set(trigrams)) / len(trigrams) > 0.3:
        return False, "repetition"
    if sum(w.lower() in {"the", "and", "of", "to", "a", "is", "in"} for w in words) < 2:
        return False, "no stop words"
    return True, "ok"
docs = {
    "article": "The history of the printing press is a story of technology and society. It changed how ideas spread in Europe and beyond, and it is still studied today by historians of science and culture.",
    "spam": "buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap buy cheap now",
    "menu": "Home | About | Contact | Login | $$ | ## | >> | << | ** | ++ | -- | == | Home | About | Contact | Login | $$ | ## | >>",
    "short": "Click here.",
}
for name, d in docs.items():
    print(f"{name:8s} -> {quality_ok(d)}")

# 2) Near-duplicate detection with MinHash (Jaccard similarity of word 3-gram shingles)
def shingles(text, n=3):
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
def minhash(sh, num_perm=128):
    sig = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    for s in sh:
        h = int(hashlib.md5(s.encode()).hexdigest()[:16], 16)
        a = np.arange(1, num_perm + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        sig = np.minimum(sig, (a ^ np.uint64(h)) * np.uint64(0xBF58476D1CE4E5B9))
    return sig
base = docs["article"]
variants = {"exact copy": base, "minor edit": base.replace("Europe", "the world").replace("today", "now"),
            "different doc": "Neural networks learn representations from data using gradient descent and backpropagation across many layers of units."}
sig0, sh0 = minhash(shingles(base)), shingles(base)
for name, text in variants.items():
    sh = shingles(text)
    true_j = len(sh0 & sh) / len(sh0 | sh)
    est = np.mean(sig0 == minhash(sh))
    print(f"{name:13s}: true Jaccard {true_j:.2f}, MinHash estimate {est:.2f} -> {'DUPLICATE' if est > 0.7 else 'keep'}")

# 3) Learning-rate schedule: linear warmup + cosine decay to 10%
def lr_at(step, peak=3e-4, warmup=2000, total=50_000, floor=0.1):
    if step < warmup:
        return peak * step / warmup
    progress = (step - warmup) / (total - warmup)
    return peak * (floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress)))
print("\nLR at steps 0, 1000, 2000, 25000, 50000:", [f"{lr_at(s):.2e}" for s in [0, 1000, 2000, 25_000, 50_000]])

# 4) Data mixture: sample sources by weight and see tokens per source
mixture = {"web": 0.6, "code": 0.2, "math": 0.05, "books": 0.05, "multilingual": 0.1}
draws = rng.choice(list(mixture), 100_000, p=list(mixture.values()))
tokens_per_source = {k: f"{np.mean(draws == k) * 100e9 / 1e9:.1f}B" for k in mixture}
print("100B-token mixture:", tokens_per_source)

# 5) Memory and compute planning
for n in [1e9, 7e9, 70e9]:
    print(f"{n / 1e9:>3.0f}B params: optimizer+weights+grads ~{16 * n / 1e9:,.0f} GB; 100B tokens = {6 * n * 1e11:.1e} FLOPs "
          f"= {6 * n * 1e11 / 4e14 / 3600:,.0f} GPU-hours at 400 TFLOP/s")
```

## [mistakes] Common mistakes

- **Skipping deduplication and decontamination** → memorisation and inflated benchmarks.
- **Over-aggressive filtering** that removes dialects, minority languages or technical content.
- **LR too high / no warmup** → loss spikes and divergence.
- **Not checkpointing often enough** to recover from failures and spikes.
- **Ignoring data licences, robots.txt and opt-outs.**
- **Judging data choices without small-scale ablations.**

## [summary] Key takeaways

- Pretraining = next-token prediction on trillions of curated tokens, producing a base model.
- Data quality work — extraction, filtering, MinHash dedup, PII/toxicity removal, decontamination, mixtures — is decisive.
- Training uses AdamW, warmup + cosine decay, bf16, gradient clipping and sharded parallelism (~16 bytes/param).
- Monitor loss spikes, checkpoint frequently, and evaluate against contamination-free benchmarks.
