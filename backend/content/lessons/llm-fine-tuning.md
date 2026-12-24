---
slug: llm-fine-tuning
summary: Fine-tuning continues training a pretrained LLM on your own examples, to teach a format, style, domain or task that prompting can't reliably achieve. This lesson covers when to fine-tune versus prompting or RAG, supervised fine-tuning data and chat templates, masking the loss to response tokens, hyperparameters, full versus parameter-efficient fine-tuning, catastrophic forgetting with replay data, and evaluating a fine-tuned model.
difficulty: advanced
minutes: 50
prerequisites: [fine-tuning, pretraining, gpt-architecture]
visualizations: []
next: instruction-tuning
tags: [llm fine-tuning, sft, supervised fine-tuning, chat template, loss masking, catastrophic forgetting, peft, trl, data quality]
practice:
  - q: "A team wants their support bot to know this week's product prices. Should they fine-tune?"
    solution: "No. Prices change often and must be exact. Fine-tuning bakes facts into weights unreliably and needs retraining for every change. Use RAG or a tool or API call to fetch current prices. Fine-tuning suits stable behaviour: tone, output format, classification labels, domain jargon, or following a complex procedure consistently."
  - q: "Why mask the prompt tokens out of the loss during SFT?"
    solution: "The goal is to learn to produce good responses given prompts, not to model the prompts themselves. Including prompt tokens spends capacity and gradient on predicting user text (often long, repetitive system prompts or documents), which can dilute learning and teach the model to imitate users. Masking sets their labels to -100 (ignored), so the loss covers only assistant tokens."
  - q: "After fine-tuning on 5,000 legal Q&A pairs, the model writes great legal answers but got worse at general coding and maths. What happened, and how do you mitigate it?"
    solution: "Catastrophic forgetting: the updates moved weights toward the narrow distribution. Mitigations: lower the learning rate or use fewer epochs, use LoRA or other PEFT (fewer weights change, and the adapter is removable), mix in general replay data (e.g. 10–30% general instruction data), use early stopping on a general held-out set, and evaluate on both domain and general benchmarks before shipping."
interview:
  - q: "Walk through a supervised fine-tuning project for an LLM."
    a: "1) Define the behaviour and success metrics; confirm prompting and RAG aren't enough with a baseline. 2) Collect data: a few hundred to tens of thousands of high-quality, diverse examples (real logs, expert-written, or synthetic from a stronger model and then filtered), deduplicated, PII-scrubbed, with a held-out test set. 3) Format with the model's chat template; mask the loss to assistant tokens. 4) Choose a base or instruct model and method (LoRA or QLoRA for most cases, full FT when you have compute and need maximum quality). 5) Hyperparameters: LR ~1e-5–2e-5 for full FT or ~1e-4–2e-4 for LoRA, 1–3 epochs, warmup, cosine decay, sequence packing. 6) Evaluate on task metrics, LLM-judge or human preference, general-capability regressions and safety. 7) Iterate on data, which is the biggest lever. 8) Deploy (merge adapters or serve multi-LoRA), monitor and retrain."
quiz:
  - kind: mcq
    prompt: "Fine-tuning is the best choice for:"
    options: ["Frequently changing facts", "Consistent output style and format", "Accessing private documents at query time", "Real-time data"]
    answer: 1
    explanation: "Behaviour, not volatile knowledge."
  - kind: mcq
    prompt: "In Hugging Face SFT, label value -100 means:"
    options: ["A special token", "Ignore this position in the loss", "End of sequence", "Padding token id"]
    answer: 1
    explanation: "CrossEntropyLoss ignore_index."
  - kind: mcq
    prompt: "Catastrophic forgetting can be reduced by:"
    options: ["Higher learning rates", "Mixing general replay data and using LoRA", "More epochs", "Removing the test set"]
    answer: 1
    explanation: "Keep the model close to its original distribution."
---

## [overview] What is LLM fine-tuning?

**Fine-tuning** updates a pretrained model's weights on task-specific examples. For LLMs, the most common form is **supervised fine-tuning (SFT)**: train on (prompt, ideal response) pairs with the next-token loss on the response.

**Prompting vs RAG vs fine-tuning:**

| Need | Best tool |
|---|---|
| Quick behaviour change, few examples | prompting / few-shot |
| Up-to-date or private knowledge, citations | RAG / tools |
| Consistent format, tone, style; domain jargon; a narrow task at lower cost/latency | **fine-tuning** |
| Distil a big model's behaviour into a small, cheap one | **fine-tuning** on teacher outputs |
| Align preferences (helpfulness, safety) | preference tuning (DPO/RLHF) |

They combine: a fine-tuned model can still use RAG.

| Method | What changes | Memory | Notes |
|---|---|---|---|
| Full fine-tuning | all weights | very high (~16 bytes/param) | max quality, risk of forgetting |
| LoRA | low-rank adapters | low | standard default |
| QLoRA | LoRA on a 4-bit base | lowest | fine-tune 70B on one big GPU |

## [why] Why this matters for AI engineers

- Fine-tuning can turn a small, cheap model into a **specialist** that matches a big model on your task — at a fraction of inference cost and latency.
- It's often misused (to inject facts) — knowing **when not to fine-tune** saves weeks.
- Success depends mostly on **data quality, formatting and evaluation**, which are engineering skills.

## [intuition] The intuition

Pretraining gives a well-read generalist. Fine-tuning is the apprenticeship: you show it hundreds of examples of exactly how your team writes a support reply, classifies a ticket or formats a report, until it does so by habit. Like any apprentice who only practises one thing, it can get rusty at other skills — so you keep some general practice in the mix.

## [technical] How it works

### Data and format

- Conversations in a **chat template** with roles (system/user/assistant) and special tokens — must match what the model will see at inference.
- **Loss masking**: labels = −100 for system/user tokens; loss only on assistant tokens.
- **Packing**: concatenate short examples into full-length sequences (with attention boundaries) for efficiency.
- Quality > quantity: 1,000 excellent, diverse examples often beat 50,000 noisy ones. Deduplicate, balance, remove PII, hold out a test set.

### Hyperparameters (starting points)

| | Full FT | LoRA |
|---|---|---|
| learning rate | 1e-5 – 2e-5 | 1e-4 – 2e-4 |
| epochs | 1–3 | 1–3 |
| schedule | warmup 3–5%, cosine | same |
| batch | 32–128 sequences (via grad accumulation) | same |

### Evaluation

Task metrics (accuracy, F1, exact match, JSON validity), LLM-as-judge or human pairwise preference vs the baseline, **regression tests** on general capabilities and safety, and loss on a held-out set (watch for overfitting after epoch 1–2).

```pysnippet
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
ds = load_dataset("json", data_files="support_chats.jsonl")        # {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
trainer = SFTTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct", train_dataset=ds["train"],
    args=SFTConfig(output_dir="sft-support", num_train_epochs=2, learning_rate=2e-4, per_device_train_batch_size=4,
                   gradient_accumulation_steps=8, lr_scheduler_type="cosine", warmup_ratio=0.03,
                   assistant_only_loss=True, packing=True, bf16=True),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", lora_dropout=0.05),
)
trainer.train()
```

## [simple] A simple program to start with

Fine-tuning teaches a finished model your own style with question-and-answer examples.

```python
examples = [
    {"question": "Reset my password", "answer": "Go to Settings, then Security."},
    {"question": "Track my order", "answer": "Open Orders and press Track."},
]

for example in examples:
    print("Student sees:", example["question"])
    print("Student must write:", example["answer"])
    print()
```

```output
Student sees: Reset my password
Student must write: Go to Settings, then Security.

Student sees: Track my order
Student must write: Open Orders and press Track.
```

**What it does:** The model reads the question, tries to write the answer, and is corrected. Only the answer part is marked. With a few hundred good examples, it learns to answer the way you do.

## [example] Worked example: masking a chat example

Template: `<|user|>Reset password?<|end|><|assistant|>Go to Settings > Security.<|end|>`

| token | `<|user|>` | Reset | password | ? | `<|end|>` | `<|assistant|>` | Go | to | … | `<|end|>` |
|---|---|---|---|---|---|---|---|---|---|---|
| label | −100 | −100 | −100 | −100 | −100 | −100 | Go | to | … | `<|end|>` |

Only the response tokens (and the closing end token, so the model learns to stop) contribute to the loss.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Chat template + loss masking
def format_chat(messages):
    tokens, labels = [], []
    for m in messages:
        piece = [f"<|{m['role']}|>"] + m["content"].split() + ["<|end|>"]
        tokens += piece
        labels += [-100] + piece[1:] if m["role"] == "assistant" else [-100] * len(piece)   # train only on the reply
    return tokens, labels
toks, labs = format_chat([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Reset password?"},
                          {"role": "assistant", "content": "Go to Settings > Security."}])
print("tokens:", toks)
print("labels:", labs)
print(f"{sum(l != -100 for l in labs)} of {len(labs)} positions are trained on")

# 2) A tiny next-word model: pretrain on general text, fine-tune on a support style, measure forgetting
general_subj = ["the cat", "a dog", "my friend", "the teacher", "a bird", "the farmer"]
general_verb = ["sees", "likes", "finds", "watches", "helps"]
general_obj = ["the river", "a tree", "the city", "a book", "the garden"]
support_open = ["thanks for reaching out", "sorry for the trouble", "happy to help"]
support_act = ["please reset your password", "please check your settings", "please update the app", "please clear the cache"]
gen = lambda: f"{rng.choice(general_subj)} {rng.choice(general_verb)} {rng.choice(general_obj)} ."
sup = lambda: f"{rng.choice(support_open)} , {rng.choice(support_act)} ."
vocab = sorted({w for _ in range(500) for w in (gen() + " " + sup()).split()} | {"<s>"})
idx = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
def pairs(sentences):
    p = []
    for s in sentences:
        w = ["<s>"] + s.split()
        p += [(idx[a], idx[b]) for a, b in zip(w, w[1:])]
    return np.array(p)
def perplexity(W, P):
    logits = W[P[:, 0]]
    logits = logits - logits.max(1, keepdims=True)
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    return float(np.exp(-logp[np.arange(len(P)), P[:, 1]].mean()))
def train(W, P, steps, lr, batch=256):
    W = W.copy()
    for _ in range(steps):
        b = P[rng.integers(0, len(P), batch)]
        logits = W[b[:, 0]]
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(batch), b[:, 1]] -= 1
        np.add.at(W, b[:, 0], -lr * p / batch * 50)
    return W
general_train, general_test = pairs([gen() for _ in range(3000)]), pairs([gen() for _ in range(500)])
support_train, support_test = pairs([sup() for _ in range(300)]), pairs([sup() for _ in range(500)])
base = train(np.zeros((V, V)), general_train, 1500, 0.5)
print(f"\n{'model':40s} {'general ppl':>11s} {'support ppl':>11s}")
print(f"{'base (pretrained on general)':40s} {perplexity(base, general_test):11.2f} {perplexity(base, support_test):11.2f}")
replay = np.concatenate([support_train, general_train[rng.choice(len(general_train), len(support_train) // 2)]])
for name, data, steps, lr in [("fine-tuned, gentle (lr 0.05, 100 steps)", support_train, 100, 0.05),
                              ("fine-tuned, aggressive (lr 2, 1500)", support_train, 1500, 2.0),
                              ("aggressive + 33% general replay", replay, 1500, 2.0)]:
    W = train(base, data, steps, lr)
    print(f"{name:40s} {perplexity(W, general_test):11.2f} {perplexity(W, support_test):11.2f}")
print("aggressive tuning on narrow data erodes general skill (catastrophic forgetting); replay data limits the damage")
```

## [mistakes] Common mistakes

- **Fine-tuning to add facts** that change — use RAG/tools.
- **Wrong or inconsistent chat template** between training and inference.
- **Training on prompt tokens** (no loss masking) or on low-quality, duplicated data.
- **Too high LR / too many epochs** → overfitting and forgetting.
- **No baseline or held-out evaluation**, and no regression tests on general skills and safety.
- **Leaking test data** into training via near-duplicates.

## [summary] Key takeaways

- Fine-tune for behaviour (format, style, narrow tasks, distillation); use RAG for knowledge.
- SFT trains on chat-formatted examples with loss only on assistant tokens.
- LoRA/QLoRA are the default; full FT when maximum quality and compute are available.
- Data quality and evaluation dominate results; guard against catastrophic forgetting with low LR, PEFT and replay.
