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

### How it works inside

Below is what the tokenizer and padding do, in a small version you can run in the browser.
