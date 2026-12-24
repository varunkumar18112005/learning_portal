---
slug: hugging-face
summary: Hugging Face is the hub and toolkit of open machine learning. This lesson covers the Hub (models, datasets, Spaces, model cards), transformers (pipelines, AutoTokenizer and AutoModel, generation, chat templates), datasets (streaming, map, filter), tokenizers (padding, truncation, attention masks), Trainer and Accelerate, PEFT, TRL, evaluation, and publishing your own models safely. The core data-preparation mechanics (batching, padding, masks, collators) are rebuilt in NumPy so nothing is a black box.
difficulty: beginner
minutes: 40
prerequisites: [open-source-llms, tokenization]
visualizations: []
next: llm-deployment
tags: [hugging face, transformers, datasets, tokenizers, pipelines, trainer, peft, trl, hub, model cards, safetensors, accelerate]
practice:
  - q: "What do AutoTokenizer and AutoModelForCausalLM do?"
    solution: "They read a checkpoint's config from the Hub (or a local folder) and instantiate the right tokenizer and model classes automatically — e.g. a LlamaTokenizerFast and LlamaForCausalLM — with the matching weights, so the same code works across architectures."
  - q: "Why do batched inputs need an attention mask?"
    solution: "Sequences of different lengths are padded to the same length to form a tensor. The attention mask (1 = real token, 0 = padding) tells the model to ignore pad positions in attention (and the loss uses −100 labels for them). Without it, padding would change the outputs. For decoder-only generation, pad on the left so new tokens follow the real text."
  - q: "You want to fine-tune a model on a 500 GB dataset that doesn't fit on disk. Which datasets feature helps?"
    solution: "Streaming: load_dataset(..., streaming=True) returns an IterableDataset that downloads and processes examples on the fly, combined with .map, .filter, .shuffle(buffer_size=...) and .take — no full download required."
interview:
  - q: "Walk through fine-tuning a text classifier with the Hugging Face stack."
    a: "Load data with datasets (load_dataset or from CSV/pandas), create train/validation splits, and tokenise with the model's AutoTokenizer via dataset.map(batched=True, truncation=True). Use DataCollatorWithPadding for dynamic padding. Load AutoModelForSequenceClassification with num_labels and id2label/label2id. Define TrainingArguments (learning rate ~2e-5, epochs, batch size, eval and save strategy, bf16, load_best_model_at_end) and a compute_metrics function (accuracy, F1, via evaluate or sklearn). Train with Trainer (Accelerate handles multi-GPU), evaluate on a held-out test set, and save with save_pretrained (safetensors). Push to the Hub with a model card (data, metrics, limitations, licence) or deploy via a pipeline, TGI or Inference Endpoints. For LLMs, swap in PEFT (LoRA) and TRL's SFTTrainer."
quiz:
  - kind: mcq
    prompt: "The safest weight format to load from the Hub is:"
    options: ["pickle .bin from unknown authors", "safetensors", ".exe", "zip"]
    answer: 1
    explanation: "No arbitrary code execution."
  - kind: mcq
    prompt: "pipeline('sentiment-analysis') bundles:"
    options: ["Only a model", "Tokenizer, model and post-processing for a task", "A dataset", "A GPU"]
    answer: 1
    explanation: "Pre-process → model → post-process."
  - kind: mcq
    prompt: "For batched generation with decoder-only models, pad on the:"
    options: ["Right", "Left", "Middle", "No padding is possible"]
    answer: 1
    explanation: "Generated tokens must follow real tokens."
---

## [overview] What is Hugging Face?

| Component | Purpose |
|---|---|
| **Hub** | git-based hosting for 1M+ models, datasets and Spaces (demos), with model cards and versioning |
| **transformers** | model architectures, `AutoModel*`, `pipeline`, generation, chat templates |
| **tokenizers** | fast Rust tokenizers (BPE, WordPiece, Unigram) |
| **datasets** | loading, streaming, map/filter, Arrow-backed memory mapping |
| **evaluate** | metrics |
| **accelerate** | multi-GPU/TPU/mixed-precision training with minimal code changes |
| **peft** | LoRA, QLoRA and other adapters |
| **trl** | SFT, DPO, GRPO, reward modelling |
| **sentence-transformers** | embedding and reranker models |
| **TGI / Inference Endpoints** | production serving |
| **safetensors** | safe, fast weight format |

## [why] Why this matters for AI engineers

- It's the **default distribution channel** for open models and datasets.
- The libraries are the **standard toolkit** for fine-tuning, evaluation and prototyping.
- Knowing tokenisation, padding, collators and chat templates avoids subtle, costly bugs.

## [intuition] The intuition

Hugging Face is like an app store plus a universal adapter. The Hub is the store where people publish models and data. The libraries are the adapter: one consistent set of commands loads any of thousands of models, prepares the data the way that model expects, and trains or runs it.

## [technical] How it works

### Typical inference

```pysnippet
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
clf = pipeline("sentiment-analysis", model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")
print(clf(["I love this!", "This is terrible."]))

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": "Give me one tip for writing tests."}]
inputs = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(inputs, max_new_tokens=80, do_sample=False)
print(tok.decode(out[0][inputs.shape[1]:], skip_special_tokens=True))
```

### Typical fine-tuning

```pysnippet
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
ds = load_dataset("imdb")
tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=256), batched=True)
model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)
args = TrainingArguments("out", learning_rate=2e-5, per_device_train_batch_size=16, num_train_epochs=2,
                         eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True, bf16=True)
trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["test"],
                  data_collator=DataCollatorWithPadding(tok))
trainer.train()
trainer.push_to_hub()          # requires `hf auth login`
```

### Hub hygiene

Pin `revision=` (commit hash) for reproducibility, prefer safetensors, avoid `trust_remote_code=True` unless you've reviewed the code, write model cards, respect dataset licences, and keep tokens out of code.

## [simple] A simple program to start with

A Hugging Face pipeline does three steps for you: text to numbers, model, numbers to an answer.

```python
def tokenizer(text):
    return text.lower().split()

def model(tokens):
    good = {"love", "great"}
    return sum(token in good for token in tokens)

def make_answer(score):
    return "POSITIVE" if score > 0 else "NEGATIVE"

text = "I love this film"
print(make_answer(model(tokenizer(text))))
```

```output
POSITIVE
```

**What it does:** In the real library, one line does all of this: `pipeline("sentiment-analysis")("I love this film")`. The steps inside have the same order.

## [example] Worked example: dynamic padding

Batch of token-ID sequences [5, 8, 2], [7, 3], [9, 4, 6, 1]. Pad to the longest (4) with pad ID 0:
input_ids [[5, 8, 2, 0], [7, 3, 0, 0], [9, 4, 6, 1]], attention_mask [[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]].
Dynamic padding (per batch) instead of padding everything to 512 can cut compute several-fold when lengths vary.

## [python] In code

### Use a ready-made model

Install it first with `pip install transformers torch`. The first run downloads the model.

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis",
                      model="distilbert/distilbert-base-uncased-finetuned-sst-2-english")

for text in ["I love this phone!", "The battery is terrible."]:
    result = classifier(text)[0]
    print(text, "->", result["label"], round(result["score"], 3))
```

### Look at what the tokenizer does

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("distilbert/distilbert-base-uncased")

encoded = tokenizer(["Hello world", "Transformers read text as numbers"], padding=True)
for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"]):
    print(tokenizer.convert_ids_to_tokens(ids))
    print(mask)
```

The shorter sentence is filled up with `[PAD]`. The mask marks real words with 1 and padding with 0.

## [python_full] How it works inside

Below is what the tokenizer and padding do, in a small version you can run in the browser.

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

# 1) A tiny word-level tokenizer with special tokens, truncation and padding (what AutoTokenizer does conceptually)
class TinyTokenizer:
    def __init__(self, texts, specials=("[PAD]", "[UNK]", "[CLS]", "[SEP]")):
        words = sorted({w for t in texts for w in t.lower().split()})
        self.vocab = {s: i for i, s in enumerate(list(specials) + words)}
        self.pad_id = 0
    def encode(self, text, max_length=8):
        ids = [self.vocab["[CLS]"]] + [self.vocab.get(w, 1) for w in text.lower().split()] + [self.vocab["[SEP]"]]
        return ids[:max_length - 1] + [self.vocab["[SEP]"]] if len(ids) > max_length else ids
    def __call__(self, texts, max_length=8, padding_side="right"):
        enc = [self.encode(t, max_length) for t in texts]
        L = max(map(len, enc))
        pad = lambda ids: ([self.pad_id] * (L - len(ids)) + ids) if padding_side == "left" else (ids + [self.pad_id] * (L - len(ids)))
        ids = np.array([pad(e) for e in enc])
        return {"input_ids": ids, "attention_mask": (ids != self.pad_id).astype(int)}

# 2) A 'dataset' with map/filter-style processing (datasets uses Arrow; pandas shows the same ideas)
df = pd.DataFrame({"text": ["great product works well", "terrible support", "ok", "love it so much really great value",
                            "broke after one day very disappointing experience overall", "fine"],
                   "label": [1, 0, 1, 1, 0, 1]})
tok = TinyTokenizer(df.text)
df = df[df.text.str.split().str.len() >= 2].reset_index(drop=True)                     # .filter(...)
df["input_ids"] = [tok.encode(t, max_length=8) for t in df.text]                      # .map(tokenize)
print(df[["text", "input_ids"]].to_string(index=False))

# 3) Data collator: dynamic padding per batch + labels
def collate(batch_texts, labels, padding_side="right"):
    enc = tok(batch_texts, max_length=8, padding_side=padding_side)
    enc["labels"] = np.array(labels)
    return enc
batch = collate(list(df.text[:3]), list(df.label[:3]))
print("\ninput_ids:\n", batch["input_ids"], "\nattention_mask:\n", batch["attention_mask"], "\nlabels:", batch["labels"])
print("left-padded (for generation):\n", tok(list(df.text[:2]), padding_side="left")["input_ids"])

# 4) Why masks matter: mean-pooled embeddings with and without the attention mask
emb = rng.normal(size=(len(tok.vocab), 4))
emb[0] = 5.0                              # make the pad vector large
vectors = emb[batch["input_ids"]]
naive = vectors.mean(1)
masked = (vectors * batch["attention_mask"][..., None]).sum(1) / batch["attention_mask"].sum(1, keepdims=True)
alone = emb[np.array(tok.encode(df.text[1]))].mean(0)
print(f"\nsentence 2 pooled alone vs in a padded batch: masked diff {np.abs(masked[1] - alone).max():.2e}, unmasked diff {np.abs(naive[1] - alone).max():.2f}")

# 5) Dynamic vs fixed padding cost
lengths = rng.integers(10, 200, 10_000)
fixed = len(lengths) * 512
dynamic = sum(max(lengths[i:i + 32]) * len(lengths[i:i + 32]) for i in range(0, len(lengths), 32))
sorted_dyn = sum(max(b) * len(b) for b in np.array_split(np.sort(lengths), len(lengths) // 32))
print(f"tokens processed: pad-to-512 {fixed:,}, dynamic padding {dynamic:,}, length-grouped dynamic {sorted_dyn:,}")
```

## [mistakes] Common mistakes

- **Wrong padding side** for decoder-only generation (use left) or missing pad token (set `tok.pad_token = tok.eos_token` when needed).
- **Not passing `attention_mask`** to the model.
- **`trust_remote_code=True` on unreviewed repos**, or loading pickle weights from unknown sources.
- **Unpinned revisions** → silent model changes.
- **Using a different tokenizer** than the model's.
- **Committing HF tokens** to code or notebooks.

## [summary] Key takeaways

- The Hub hosts models, datasets and demos; transformers/datasets/tokenizers/peft/trl are the standard toolkit.
- `Auto*` classes and `pipeline` give a uniform API across architectures; chat templates format conversations.
- Tokenisation, padding, attention masks and collators are where many bugs hide.
- Use safetensors, pinned revisions, model cards and careful licence checks.
