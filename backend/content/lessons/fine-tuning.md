---
slug: fine-tuning
summary: Fine-tuning continues training a pretrained model on your task. Learn full fine-tuning versus freezing, learning-rate choices, catastrophic forgetting, parameter-efficient methods (LoRA, QLoRA, adapters, prefix tuning), instruction tuning and preference tuning for LLMs, data preparation, evaluation, and when fine-tuning beats prompting or RAG.
difficulty: advanced
minutes: 50
prerequisites: [transfer-learning, optimizers, regularization]
visualizations: [neural-network]
next: text-preprocessing
tags: [fine-tuning, lora, qlora, peft, catastrophic forgetting, instruction tuning, sft, dpo, adapters, llm fine-tuning]
practice:
  - q: "A weight matrix is 4096 × 4096. How many trainable parameters does LoRA with rank 8 add, and what fraction is that?"
    solution: "LoRA learns W + BA with B: 4096 × 8 and A: 8 × 4096 → 2 × 4096 × 8 = 65,536 parameters vs 16,777,216 for the full matrix — 0.39%. Applied to the attention projections of every layer, a 7B model typically trains only ~0.1–1% of its parameters."
  - q: "Your support team wants an LLM that answers questions about internal policies that change monthly. Fine-tune or RAG?"
    solution: "RAG. Fine-tuning bakes knowledge into weights, which goes stale, is hard to update or cite, and can hallucinate details. Retrieval over the current policy documents gives up-to-date, citable answers and is cheap to update. Fine-tuning fits better for teaching format, style, tone or a specialised skill (e.g. producing a strict JSON schema, domain-specific classification), possibly combined with RAG."
  - q: "After fine-tuning on legal documents, the model became worse at general instructions. What happened and how can you reduce it?"
    solution: "Catastrophic forgetting: updates for the new data overwrite general capabilities. Mitigations: lower learning rate and fewer epochs, parameter-efficient fine-tuning (LoRA keeps base weights frozen), mixing in general instruction data (replay), regularisation toward the original weights, evaluating on a general benchmark alongside the target task, and selecting checkpoints by both."
interview:
  - q: "Explain LoRA and why it's popular."
    a: "LoRA (Low-Rank Adaptation) freezes the pretrained weights W and learns a low-rank update ΔW = BA, where B is d × r and A is r × k with small rank r (4–64), typically on attention and MLP projections; the output is Wx + (α/r)·BAx. B is initialised to zero so training starts from the base model. Benefits: 100–1000× fewer trainable parameters, far less optimizer memory, small adapter files (MBs) that can be swapped per task or customer, no inference latency once merged (W + BA), and quality close to full fine-tuning for many tasks. QLoRA adds 4-bit quantisation of the frozen base model so large models fit on a single GPU."
  - q: "When should you fine-tune an LLM rather than prompt engineer or use RAG?"
    a: "Start with prompting (cheapest, fastest iteration), add RAG when the model needs external or changing knowledge. Fine-tune when you need consistent behaviour that prompting can't reliably achieve — a strict output format, a particular style/tone, a specialised task (classification, extraction, domain language), lower latency/cost by teaching a smaller model to match a larger one (distillation), or shorter prompts at scale. Fine-tuning requires quality labelled data (hundreds to thousands of examples), an evaluation set, and maintenance; it's a poor way to add facts that change."
quiz:
  - kind: mcq
    prompt: "Catastrophic forgetting refers to:"
    options: ["Forgetting to save checkpoints", "Losing previously learned capabilities when training on new data", "The optimizer resetting", "Vanishing gradients"]
    answer: 1
    explanation: "Common with aggressive full fine-tuning."
  - kind: numeric
    prompt: "LoRA rank 16 on a 1024 × 1024 matrix: trainable parameters?"
    answer: 32768
    tolerance: 0
    explanation: "2 × 1024 × 16."
  - kind: mcq
    prompt: "In LoRA, the matrix B is initialised to zero so that:"
    options: ["Training is faster", "The model starts exactly as the pretrained model", "Rank is reduced", "Gradients vanish"]
    answer: 1
    explanation: "ΔW = BA = 0 at start."
  - kind: mcq
    prompt: "DPO is used for:"
    options: ["Pretraining tokenizers", "Preference tuning from pairs of preferred vs rejected responses", "Image augmentation", "Quantisation"]
    answer: 1
    explanation: "Direct Preference Optimization — an alternative to RLHF with a reward model."
---

## [overview] What is fine-tuning?

**Fine-tuning** updates a pretrained model's weights on task-specific data, starting from the pretrained values rather than random ones.

| Method | Trainable | Notes |
|---|---|---|
| Full fine-tuning | all weights | best quality, most memory; risk of forgetting |
| Partial (top layers) | last blocks + head | cheaper, less forgetting |
| **LoRA** | low-rank $BA$ added to frozen weights | ~0.1–1% params, swappable adapters |
| **QLoRA** | LoRA on a 4-bit quantised frozen base | large models on one GPU |
| Adapters | small bottleneck MLPs inserted in blocks | PEFT family |
| Prefix / prompt tuning | learned virtual tokens | tiny, weaker on hard tasks |

For LLMs, fine-tuning stages:

1. **Supervised fine-tuning (SFT)** / instruction tuning: (prompt, ideal response) pairs.
2. **Preference tuning**: RLHF with a reward model + PPO, or **DPO** (direct preference optimisation) on chosen/rejected pairs.
3. Task/domain fine-tuning: classification, extraction, domain style.

## [why] Why this matters for AI engineers

- Fine-tuning is how general models become **specialised products**: domain classifiers, extraction models, assistants with a consistent format or voice, smaller distilled models that cut cost and latency.
- PEFT methods make it **affordable**: adapting a 7–70B model on one GPU, or storing hundreds of per-customer adapters.
- Knowing **when not to fine-tune** (use prompting or RAG instead) saves time and money.

## [intuition] The intuition

A well-educated generalist joins your company. You don't re-teach them to read; you give them a few weeks of on-the-job training on your processes. Train them too intensely on narrow tasks and they might forget broader skills (catastrophic forgetting). LoRA is like giving them a compact procedures notebook to consult instead of rewiring their whole brain — easy to swap for a different department.

## [technical] How it works

### Hyperparameters that matter

- **Learning rate**: much smaller than pretraining — full FT 1e-5 to 5e-5 for transformers; LoRA 1e-4 to 3e-4.
- **Epochs**: 1–5; watch validation loss (overfits quickly on small data).
- **Warmup + cosine/linear decay**, weight decay, gradient clipping.
- **Batch size** with gradient accumulation; mixed precision (bf16).
- LoRA: rank $r$ (8–64), scaling $\alpha$, target modules (q, k, v, o, MLP), dropout.

### LoRA

$$h = W_0 x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r}, A \in \mathbb{R}^{r \times k}, \; B_{init} = 0$$

Merge after training: $W = W_0 + \frac{\alpha}{r} BA$ (no extra latency).

### Data for LLM fine-tuning

- Quality > quantity: hundreds to a few thousand **clean, diverse, representative** examples often suffice for format/style.
- Use the model's **chat template**; mask loss on prompt tokens (train only on responses).
- Deduplicate, remove PII, hold out an evaluation set that mirrors production.
- Synthetic data from stronger models (distillation) — check licences and quality.

### Evaluation

Target-task metrics + **regression checks on general capabilities** + safety evaluations + human review. Compare with the prompted base model and a RAG baseline.

### Fine-tuning vs prompting vs RAG

| Need | Best first tool |
|---|---|
| Up-to-date or private facts | RAG |
| Format, tone, consistent behaviour | prompting → fine-tuning |
| Specialised classification/extraction at scale | fine-tuning (often small models) |
| Lower cost/latency | distil into smaller fine-tuned model |
| New skills absent from base | fine-tuning (with substantial data) |

```pysnippet
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", torch_dtype="bfloat16")
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()            # e.g. ~0.1% of parameters trainable
trainer = SFTTrainer(model=model, train_dataset=train_ds, eval_dataset=eval_ds,
                     args=SFTConfig(learning_rate=2e-4, num_train_epochs=2, per_device_train_batch_size=4,
                                    gradient_accumulation_steps=4, lr_scheduler_type="cosine", warmup_ratio=0.03, bf16=True))
trainer.train()
```

## [simple] A simple program to start with

Fine-tuning means training a finished model a little more on your own examples.

```python
weight = 2.0                       # learned before, on general data
my_data = [(1, 2.5), (2, 5.0), (3, 7.5)]

for round_number in range(20):
    for x, y in my_data:
        error = weight * x - y
        weight = weight - 0.02 * error * x      # small, careful steps

print("Before: 2.0")
print("After:", round(weight, 2))
```

```output
Before: 2.0
After: 2.5
```

**What it does:** The model already had a good weight. Small steps move it from 2.0 to 2.5, which fits our own data, without starting from zero.

## [example] Worked example: LoRA memory savings

An 8B-parameter model, LoRA rank 16 on q, k, v, o projections (4096 × 4096) in 32 layers:

- Trainable: $32 \times 4 \times 2 \times 4096 \times 16 = 16.8$M parameters (0.21%).
- Full fine-tuning with Adam in mixed precision needs ≈ 16 bytes/param (weights, grads, two Adam moments, master copy) → ~128 GB.
- LoRA: frozen bf16 weights 16 GB + tiny optimizer state ≈ 17 GB (+ activations); QLoRA (4-bit base) ≈ 5 GB + activations.
- Adapter file: 16.8M × 2 bytes ≈ 34 MB, vs 16 GB for a full copy.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)
D, K, H = 20, 6, 64

# Source task (pretraining) and a related but shifted target task
A_src = rng.normal(size=(D, K)) * 2 / np.sqrt(D)
A_tgt = A_src + 0.25 * rng.normal(size=(D, K)) * 2 / np.sqrt(D)
features = lambda X, M: np.tanh(X @ M) ** 2 + np.sin(X @ M)
def make_task(n, M, w, noise=0.1):
    X = rng.normal(size=(n, D))
    return X, features(X, M) @ w + noise * rng.normal(size=n)
w_src, w_tgt = rng.normal(size=K), rng.normal(size=K)

def init(seed):
    r = np.random.default_rng(seed)
    return dict(W1=r.normal(0, np.sqrt(2 / D), (D, H)), b1=np.zeros(H), W2=r.normal(0, np.sqrt(2 / H), (H, H)),
                b2=np.zeros(H), w3=r.normal(0, np.sqrt(1 / H), H), b3=np.zeros(1))
def forward(P, X):
    W1 = P["W1"] + (P["lora_B"] @ P["lora_A"] if "lora_A" in P else 0)       # LoRA: frozen W1 + low-rank update
    h1 = np.maximum(0, X @ W1 + P["b1"])
    h2 = np.maximum(0, h1 @ P["W2"] + P["b2"])
    return h1, h2, h2 @ P["w3"] + P["b3"]
def gradients(P, X, y):
    h1, h2, out = forward(P, X)
    d = 2 * (out - y) / len(y)
    g = dict(w3=h2.T @ d, b3=np.array([d.sum()]))
    d2 = np.outer(d, P["w3"]) * (h2 > 0)
    g["W2"], g["b2"] = h1.T @ d2, d2.sum(0)
    d1 = d2 @ P["W2"].T * (h1 > 0)
    gW1 = X.T @ d1
    g["b1"] = d1.sum(0)
    g["W1"] = gW1
    if "lora_A" in P:
        g["lora_B"], g["lora_A"] = gW1 @ P["lora_A"].T, P["lora_B"].T @ gW1
    return g
def train(P, X, y, steps, lr, trainable, seed=0):
    r = np.random.default_rng(seed)
    m = {k: 0 for k in trainable}
    v = {k: 0 for k in trainable}
    for t in range(1, steps + 1):
        idx = r.integers(0, len(X), min(64, len(X)))
        g = gradients(P, X[idx], y[idx])
        for k in trainable:                          # Adam on the trainable subset only
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
            P[k] = P[k] - lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return P
r2 = lambda P, X, y: 1 - np.mean((forward(P, X)[2] - y) ** 2) / np.var(y)
ALL = ["W1", "b1", "W2", "b2", "w3", "b3"]

# 1) Pretrain on plenty of source data
X_src, y_src = make_task(10_000, A_src, w_src)
X_src_te, y_src_te = make_task(2000, A_src, w_src)
base = train(init(0), X_src, y_src, 6000, 1e-3, ALL)
print(f"pretrained model, source-task R^2: {r2(base, X_src_te, y_src_te):.3f}")

def with_new_head(P):
    P = {k: v.copy() for k, v in P.items()}
    r = np.random.default_rng(5)
    P["w3"], P["b3"] = r.normal(0, np.sqrt(1 / H), H), np.zeros(1)
    return P
def source_retention(P):
    """How useful the adapted hidden features still are for the source task (refit a linear head)."""
    fit = lambda X: np.c_[forward(P, X)[1], np.ones(len(X))]
    w = np.linalg.lstsq(fit(X_src[:3000]), y_src[:3000], rcond=None)[0]
    return 1 - np.mean((fit(X_src_te) @ w - y_src_te) ** 2) / np.var(y_src_te)

# 2) Adapt to a small target dataset in different ways
X_t, y_t = make_task(1000, A_tgt, w_tgt)
X_t_te, y_t_te = make_task(3000, A_tgt, w_tgt)
runs = {"from scratch": (init(1), ALL, 1e-3),
        "frozen body, new head": (with_new_head(base), ["w3", "b3"], 1e-3),
        "full fine-tune lr=1e-4": (with_new_head(base), ALL, 1e-4),
        "full fine-tune lr=1e-3": (with_new_head(base), ALL, 1e-3),
        "full fine-tune lr=1e-2": (with_new_head(base), ALL, 1e-2)}
lora = with_new_head(base)
r = np.random.default_rng(9)
lora["lora_A"], lora["lora_B"] = r.normal(0, 0.01, (4, H)), np.zeros((D, 4))        # B = 0: starts as the base model
runs["LoRA rank 4 on W1 + head"] = (lora, ["lora_A", "lora_B", "w3", "b3"], 1e-3)

print(f"\n{'method':26s} {'trainable':>9s} {'target R^2':>11s} {'source features R^2':>20s}")
trained = {}
for name, (P, trainable, lr) in runs.items():
    P = trained[name] = train(P, X_t, y_t, 1500, lr, trainable)
    n_params = sum(np.size(P[k]) for k in trainable)
    print(f"{name:26s} {n_params:9,d} {r2(P, X_t_te, y_t_te):11.3f} {source_retention(P):20.3f}")
print("\nbigger updates fit the new task better but erase more of what was learned (catastrophic forgetting);")
print("the frozen body keeps the source features but adapts poorly; LoRA gets most of the target gain with 7% of the parameters")

# LoRA leaves the base weights untouched: removing the adapter gives back the original model exactly
lora_model = trained["LoRA rank 4 on W1 + head"]
base_again = {k: v for k, v in lora_model.items() if not k.startswith("lora_")}
base_again["w3"], base_again["b3"] = base["w3"], base["b3"]
print(f"LoRA model with adapter removed, source-task R^2: {r2(base_again, X_src_te, y_src_te):.3f} (pretrained: {r2(base, X_src_te, y_src_te):.3f})")
print("full fine-tuning overwrote W1 and W2, so the original model is gone unless you kept a copy\n")

# 3) LoRA parameter arithmetic
for d, rank in [(4096, 8), (1024, 16)]:
    print(f"LoRA rank {rank} on a {d}x{d} matrix: {2 * d * rank:,} params ({2 * d * rank / d ** 2:.2%} of {d * d:,})")
print(f"8B model, rank 16 on q,k,v,o in 32 layers: {32 * 4 * 2 * 4096 * 16 / 1e6:.1f}M trainable parameters")
```

## [mistakes] Common mistakes

- **Fine-tuning to add facts** that change — use RAG.
- **Learning rate too high** or too many epochs → forgetting and overfitting.
- **No held-out evaluation** or general-capability regression checks.
- **Wrong chat template / not masking prompt tokens** for LLM SFT.
- **Low-quality or inconsistent training data** — the model learns the noise.
- **Leaking evaluation data** into training (including near-duplicates).
- **Ignoring licences** of base models and synthetic data.

## [summary] Key takeaways

- Fine-tuning continues training a pretrained model on task data with small learning rates.
- Full fine-tuning gives the most flexibility but costs memory and risks catastrophic forgetting.
- LoRA/QLoRA train tiny low-rank updates on a frozen base — cheap, swappable, close to full quality.
- For LLMs: SFT, then preference tuning (RLHF/DPO); prefer prompting/RAG for knowledge, fine-tuning for behaviour and specialisation.
