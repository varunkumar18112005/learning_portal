---
slug: lora
summary: LoRA fine-tunes a large model by freezing its weights and learning small low-rank update matrices, cutting trainable parameters by about 100–1000× with quality close to full fine-tuning. Learn the maths (W + (α/r)·BA), choosing rank, alpha and target modules, initialisation, merging and multi-adapter serving, and QLoRA's 4-bit NF4 base with double quantisation and paged optimisers. Variants such as DoRA are covered too, all implemented and measured in NumPy.
difficulty: advanced
minutes: 45
prerequisites: [llm-fine-tuning, svd, llm-architecture]
visualizations: []
next: quantization
tags: [lora, qlora, peft, low-rank adaptation, nf4, adapters, rank, alpha, target modules, dora, multi-lora serving]
practice:
  - q: "A 4096×4096 projection gets a LoRA adapter of rank 16. How many trainable parameters does it have, and what fraction of the full matrix is that?"
    solution: "B is 4096×16 and A is 16×4096, so 2 × 4096 × 16 = 131,072 parameters, versus 16,777,216 for the full matrix: 0.78%."
  - q: "Why is B initialised to zero and A randomly in LoRA?"
    solution: "So that BA = 0 at the start, and the adapted model is exactly the pretrained model at step 0. Training starts from known-good behaviour, with no random perturbation. A must be non-zero, otherwise the gradient with respect to B (which depends on A·x) would also be zero, and neither matrix would ever move."
  - q: "How does QLoRA fit a 65B-parameter model's fine-tuning on a single 48 GB GPU?"
    solution: "It stores the frozen base weights in 4-bit NormalFloat (NF4), about 0.5 bytes per parameter, roughly 33 GB for 65B, plus small per-block scales that are themselves quantised (double quantisation). It trains only LoRA adapters, kept in 16-bit, with their optimiser states. Paged optimisers move optimiser memory to CPU during spikes. Weights are de-quantised on the fly to bf16 for each matmul. Gradients flow through the frozen 4-bit weights into the adapters."
interview:
  - q: "How do you choose LoRA hyperparameters, and what are the trade-offs versus full fine-tuning?"
    a: "Target modules: all linear layers (q, k, v, o, gate, up, down) usually beat attention-only at a small extra cost. Rank r is typically 8–64. Higher ranks help for larger distribution shifts (new domains or languages); for style or format tasks r = 8–16 is often enough. Alpha is commonly 2r or equal to r; the effective scale is α/r (rsLoRA uses α/√r for stability at high ranks). The learning rate is higher than for full fine-tuning (1e-4–3e-4), with dropout 0.05 on small datasets. Trade-offs: LoRA uses far less memory and storage, so you can keep many adapters per base and swap them, merge them for zero inference overhead, and forget less. Full fine-tuning can reach slightly higher quality on large, very different tasks (e.g. continued pretraining), where LoRA 'learns less and forgets less'. QLoRA adds 4-bit base quantisation for lower memory, at some speed cost."
quiz:
  - kind: numeric
    prompt: "Trainable parameters of a rank-8 LoRA on a 1024×1024 matrix?"
    answer: 16384
    tolerance: 0
    explanation: "2 × 1024 × 8."
  - kind: mcq
    prompt: "After training, a LoRA adapter can be merged into the base weights so that inference:"
    options: ["Is slower", "Has no extra latency", "Requires the adapter at runtime", "Uses 4-bit only"]
    answer: 1
    explanation: "W' = W + (α/r)BA."
  - kind: mcq
    prompt: "NF4 in QLoRA is designed for weights that are:"
    options: ["Uniformly distributed", "Approximately normally distributed", "Binary", "Sparse"]
    answer: 1
    explanation: "Quantile levels of a normal distribution."
---

## [overview] What is LoRA?

**Low-Rank Adaptation (LoRA)** freezes a pretrained weight $W_0 \in \mathbb{R}^{d \times k}$ and learns an update of rank $r \ll \min(d, k)$:

$$h = W_0 x + \frac{\alpha}{r} B A x, \qquad B \in \mathbb{R}^{d \times r}, \; A \in \mathbb{R}^{r \times k}$$

| | Full fine-tuning | LoRA | QLoRA |
|---|---|---|---|
| trainable params | 100% | ~0.1–1% | ~0.1–1% |
| base weights | bf16, trained | bf16, frozen | **4-bit NF4**, frozen |
| GPU memory (7B) | ~112 GB+ | ~16–20 GB | ~6–10 GB |
| checkpoint | full model | MBs per adapter | MBs per adapter |

## [why] Why this matters for AI engineers

- LoRA/QLoRA make **fine-tuning affordable** on one GPU — the default PEFT method in industry.
- **Adapters are tiny**: store one base model and hundreds of customer- or task-specific adapters; serve them with multi-LoRA servers (vLLM, LoRAX, TGI).
- Knowing rank, alpha and target modules lets you **debug underfitting or overfitting** quickly.

## [intuition] The intuition

Fine-tuning changes a model in surprisingly few "directions" — the update matrix has low intrinsic rank. Instead of editing millions of numbers, LoRA learns a few skinny matrices whose product describes that change, like adjusting a handful of master knobs rather than every individual dial. Because the original weights are untouched, you can snap adapters on and off.

## [technical] How it works

### Details

- **Init**: A ~ random (Kaiming), B = 0 ⇒ no change at step 0.
- **Scaling**: α/r keeps update magnitude stable when changing r (rsLoRA: α/√r).
- **Targets**: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` ("all-linear").
- **Merge**: $W = W_0 + \frac{\alpha}{r} BA$ → zero inference overhead; or keep separate for hot-swapping.
- **Variants**: DoRA (decomposes magnitude and direction), LoRA+ (different LRs for A and B), VeRA, AdaLoRA (adaptive rank), PiSSA (init from principal singular vectors).

### QLoRA

1. **NF4**: 4-bit codes whose 16 levels are quantiles of N(0,1) — information-theoretically good for normal-ish weights; block size 64 with an absmax scale per block.
2. **Double quantisation**: quantise the per-block scales too (saves ~0.37 bits/param).
3. **Paged optimisers**: unified memory to avoid OOM spikes.
4. Compute in bf16 (dequantise on the fly), backprop into LoRA adapters only.

```pysnippet
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                         bnb_4bit_compute_dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct", quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()     # trainable params: ~42M || all params: ~8B || trainable%: ~0.5
# after training: model.save_pretrained("adapter/")  or  model.merge_and_unload()
```

## [simple] A simple program to start with

LoRA leaves the big model as it is and trains only a small addition.

```python
size = 1000
full = size * size

small = 8
lora = size * small + small * size

print("Numbers in the full layer:", full)
print("Numbers LoRA trains:", lora)
print("That is only", round(lora / full * 100, 1), "%")
```

```output
Numbers in the full layer: 1000000
Numbers LoRA trains: 16000
That is only 1.6 %
```

**What it does:** Instead of one big table, LoRA uses two thin tables that are multiplied together. There are far fewer numbers to train, so it needs much less memory.

## [example] Worked example: parameter count for an 8B model

All-linear LoRA, r = 16, 32 layers, d = 4096, KV width 1024, FFN 14336. Per layer:

- q, o: 2 × 16 × (4096 + 4096) = 262,144
- k, v: 2 × 16 × (4096 + 1024) = 163,840
- gate, up, down: 3 × 16 × (4096 + 14336) = 884,736

Total per layer 1,310,720 → × 32 = **41.9M** trainable parameters ≈ 0.52% of 8.03B. At bf16 the adapter file is ~84 MB.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Fine-tuning updates have low intrinsic rank: recover a 'true' update with different ranks
d, k = 256, 256
W0 = rng.normal(0, 1 / np.sqrt(k), (d, k))
true_delta = rng.normal(size=(d, 6)) @ rng.normal(size=(6, k)) * 0.02 + rng.normal(0, 0.0005, (d, k))   # rank ~6 + noise
X = rng.normal(size=(2000, k))
Y = X @ (W0 + true_delta).T
X_test = rng.normal(size=(500, k))
Y_test = X_test @ (W0 + true_delta).T

def train_lora(r, alpha=None, steps=1500, lr=0.02):
    alpha = alpha or 2 * r
    scale = alpha / r
    A = rng.normal(0, 1 / np.sqrt(k), (r, k))
    B = np.zeros((d, r))          # B = 0 -> starts as the base model
    for _ in range(steps):
        idx = rng.integers(0, len(X), 128)
        x, y = X[idx], Y[idx]
        err = x @ W0.T + scale * (x @ A.T) @ B.T - y                          # forward with frozen W0
        gB = scale * err.T @ (x @ A.T) / len(x)
        gA = scale * B.T @ err.T @ x / len(x)
        B -= lr * gB
        A -= lr * gA
    pred = X_test @ (W0 + scale * B @ A).T
    return np.mean((pred - Y_test) ** 2), A, B, scale
base_mse = np.mean((X_test @ W0.T - Y_test) ** 2)
print(f"base model (no fine-tune) test MSE: {base_mse:.5f}")
for r in [1, 2, 4, 6, 8, 16]:
    mse, A, B, scale = train_lora(r)
    print(f"LoRA rank {r:2d}: {2 * d * r:6,d} trainable params ({2 * d * r / (d * k):.1%} of the matrix) -> test MSE {mse:.5f}")
print("error stops improving near the update's true rank (~6): extra rank adds parameters, not accuracy")

# 2) Merging: identical outputs, zero extra inference cost
x = rng.normal(size=(3, k))
separate = x @ W0.T + scale * (x @ A.T) @ B.T
merged = x @ (W0 + scale * B @ A).T
print("\nmerged adapter gives the same outputs:", np.allclose(separate, merged), "| removing it restores the base:", np.allclose(x @ W0.T, separate - scale * (x @ A.T) @ B.T))

# 3) QLoRA's NF4: 4-bit levels at normal quantiles vs uniform int4, block size 64 with absmax scaling
nf4 = np.array([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,       # the 16 NF4 levels
                0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0])           # (bitsandbytes)
int4 = np.linspace(-1, 1, 16)
def quantise(w, levels, block=64):
    w = w.reshape(-1, block)
    scale = np.abs(w).max(1, keepdims=True)
    codes = np.abs((w / scale)[..., None] - levels).argmin(-1)
    return (levels[codes] * scale).reshape(-1)
weights = rng.normal(0, 0.02, 64 * 4096)
for name, levels in [("uniform int4", int4), ("NF4 (normal quantiles)", nf4)]:
    err = np.sqrt(np.mean((quantise(weights, levels) - weights) ** 2)) / weights.std()
    print(f"{name:24s}: {len(levels)} levels, relative RMS error {err:.3f}")

# 4) Memory and parameter arithmetic
per_layer = 2 * 16 * (4096 + 4096) + 2 * 16 * (4096 + 1024) + 3 * 16 * (4096 + 14336)
print(f"\nall-linear LoRA r=16 on an 8B model: {per_layer * 32 / 1e6:.1f}M params ({per_layer * 32 / 8.03e9:.2%}), adapter file {per_layer * 32 * 2 / 1e6:.0f} MB")
for name, bytes_per in [("full FT (AdamW, mixed precision)", 16), ("LoRA (bf16 frozen base)", 2), ("QLoRA (NF4 base + scales)", 0.53)]:
    print(f"{name:34s}: base/optimizer memory for 8B ≈ {8.03e9 * bytes_per / 1e9:5.1f} GB (+ adapters, activations)")
```

## [mistakes] Common mistakes

- **Targeting only q/v** when the task needs more capacity — try all-linear.
- **Learning rate too low** (full-FT LRs) → LoRA barely learns.
- **Changing r without adjusting α** and wondering why behaviour shifts.
- **Merging a LoRA into a different quantisation** than it was trained with, causing quality drops; test after merging.
- **Mismatched base model** — adapters only work with the exact base checkpoint they were trained on.
- **Forgetting the chat template and loss masking** — PEFT doesn't fix data problems.

## [summary] Key takeaways

- LoRA learns $\frac{\alpha}{r}BA$ on top of frozen weights — ~0.1–1% trainable parameters.
- B = 0 at init, α/r scaling, all-linear targets, r 8–64, LR ~1e-4–2e-4 are good defaults.
- Adapters merge for zero overhead or stay separate for multi-tenant serving.
- QLoRA adds a 4-bit NF4 base, double quantisation and paged optimisers to fine-tune huge models on one GPU.
