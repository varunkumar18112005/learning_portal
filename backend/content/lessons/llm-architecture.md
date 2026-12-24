---
slug: llm-architecture
summary: A systems-level tour of modern LLM architecture. It covers the decoder block's components — RMSNorm, rotary attention with grouped-query heads, SwiGLU feed-forward layers and mixture-of-experts — and how parameter count, precision, KV cache and context length translate into GPU memory, latency and cost. It also explains the prefill and decode phases, and how to read a model config and size the hardware to serve it.
difficulty: advanced
minutes: 50
prerequisites: [gpt-architecture, transformers]
visualizations: [attention]
next: positional-encoding
tags: [llm architecture, rmsnorm, swiglu, grouped query attention, mixture of experts, kv cache, gpu memory, model config, prefill, decode]
practice:
  - q: "How much GPU memory do the weights of a 70B-parameter model need in bf16, int8 and 4-bit?"
    solution: "bf16: 2 bytes × 70×10⁹ = 140 GB. int8: 70 GB. 4-bit: ~35 GB (plus small overhead for scales). Serving also needs KV cache and activations, so bf16 70B typically needs at least 2× 80 GB GPUs."
  - q: "A model has 32 layers, 32 query heads, 8 KV heads, head dim 128. How large is the KV cache per token in bf16, and how much does GQA save versus full multi-head attention?"
    solution: "Per token: 2 (K and V) × 32 layers × 8 heads × 128 dims × 2 bytes = 131,072 bytes = 128 KiB. Full MHA with 32 KV heads would be 512 KiB — GQA saves 4×. A 32k-token context then needs 4 GiB per sequence instead of 16 GiB."
  - q: "Why is LLM decoding usually memory-bandwidth bound while prefill is compute bound?"
    solution: "Prefill processes all prompt tokens in parallel — large matrix–matrix multiplications that keep GPU compute units busy. Decode generates one token at a time per sequence: each step must read all weights (and the KV cache) from memory to do relatively little arithmetic (matrix–vector products), so speed is limited by memory bandwidth. Batching many sequences increases arithmetic intensity and throughput."
interview:
  - q: "Explain mixture-of-experts and its trade-offs."
    a: "An MoE layer replaces the dense feed-forward block with E expert MLPs and a learned router that sends each token to the top-k experts (e.g. 2 of 8, or 8 of 256), combining their outputs weighted by router probabilities. Total parameters grow (more knowledge capacity) while compute per token stays near that of a dense model with k experts. Trade-offs: all experts must sit in memory (high VRAM), routing needs load-balancing losses to avoid collapsed or overloaded experts, expert parallelism adds communication, and batching efficiency can suffer. Examples: Mixtral 8x7B (~47B total, ~13B active), DeepSeek-V3, and several frontier models."
quiz:
  - kind: numeric
    prompt: "Weight memory (GB) of an 8B model in bf16?"
    answer: 16
    tolerance: 0.5
    explanation: "8×10⁹ × 2 bytes."
  - kind: mcq
    prompt: "Grouped-query attention reduces:"
    options: ["Vocabulary size", "KV-cache size by sharing key/value heads across query heads", "Number of layers", "Training data"]
    answer: 1
    explanation: "Fewer K/V heads."
  - kind: mcq
    prompt: "RMSNorm differs from LayerNorm by:"
    options: ["Normalising across the batch", "Not subtracting the mean (scaling by root-mean-square only)", "Having no parameters", "Being applied only at the output"]
    answer: 1
    explanation: "Cheaper, works as well."
  - kind: mcq
    prompt: "The decode phase of generation is mostly limited by:"
    options: ["Tokenizer speed", "Memory bandwidth", "Disk space", "Network latency only"]
    answer: 1
    explanation: "Weights are re-read for every token."
---

## [overview] What does a modern LLM look like inside?

A modern decoder-only LLM (LLaMA, Mistral, Qwen, DeepSeek, Gemma families) stacks $L$ identical blocks:

```text
h = x + Attention(RMSNorm(x))          # causal, RoPE positions, grouped-query heads
y = h + FFN(RMSNorm(h))                # SwiGLU (dense) or mixture-of-experts
```

then a final RMSNorm and an output projection to vocabulary logits.

Reading a config (e.g. an 8B-class model):

| Field | Typical value | Meaning |
|---|---|---|
| `hidden_size` | 4096 | model width d |
| `num_hidden_layers` | 32 | depth L |
| `num_attention_heads` | 32 | query heads |
| `num_key_value_heads` | 8 | KV heads (GQA) |
| `intermediate_size` | 14336 | SwiGLU hidden width |
| `vocab_size` | 128256 | tokenizer vocabulary |
| `max_position_embeddings` | 8192–131072 | context length |
| `rope_theta` | 500000 | RoPE base frequency |
| `torch_dtype` | bfloat16 | weight precision |

## [why] Why this matters for AI engineers

- **Hardware sizing**: will the model fit on your GPU? How many concurrent users and how long a context?
- **Cost and latency**: token throughput depends on parameters, precision, batch size and KV cache.
- **Model selection**: dense vs MoE, context length, GQA — all affect serving economics.
- **Debugging and fine-tuning**: knowing module names (`q_proj`, `gate_proj`) is needed for LoRA targets, quantisation and inspection.

## [intuition] The intuition

Think of the LLM as a factory line of identical stations (layers). Each station has a meeting room (attention: tokens exchange information) and a workshop (feed-forward: each token is processed individually). The KV cache is the meeting notes kept so later tokens don't have to redo earlier discussions. MoE turns the workshop into a set of specialist workshops with a receptionist sending each token to just a couple of them.

## [technical] How it works

### Components

- **RMSNorm**: $x / \sqrt{\text{mean}(x^2) + \epsilon} \cdot g$.
- **Attention with RoPE and GQA**: $n_h$ query heads share $n_{kv}$ key/value heads ($n_h / n_{kv}$ queries per group). MQA is $n_{kv} = 1$.
- **SwiGLU FFN**: $W_{down}\big(\text{SiLU}(W_{gate} x) \odot W_{up} x\big)$ — three matrices of size $d \times d_{ff}$.
- **MoE FFN**: router logits → top-k experts → weighted sum; auxiliary load-balancing loss.

### Parameter count (dense, GQA, SwiGLU)

Per layer: attention $d \cdot d$ (Q) + $2 \cdot d \cdot (n_{kv} d_h)$ (K, V) + $d \cdot d$ (O); FFN $3 \cdot d \cdot d_{ff}$; norms $2d$. Plus embeddings $V \cdot d$ (and an untied output head $V \cdot d$).

### Memory at inference

$$\text{Memory} \approx \underbrace{N \cdot b_w}_{\text{weights}} + \underbrace{2 \cdot L \cdot n_{kv} \cdot d_h \cdot b_{kv} \cdot T \cdot B}_{\text{KV cache}} + \text{activations/overhead}$$

($b$ = bytes per value, T = tokens in context, B = concurrent sequences).

### Prefill vs decode

- **Prefill**: process the prompt in parallel → compute-bound; determines time-to-first-token (TTFT).
- **Decode**: one token per step → memory-bandwidth-bound; determines inter-token latency. Rough upper bound for a single stream: tokens/s ≈ memory bandwidth / weight bytes.

```pysnippet
from transformers import AutoConfig, AutoModelForCausalLM
cfg = AutoConfig.from_pretrained("meta-llama/Llama-3.1-8B")
print(cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.intermediate_size)
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", torch_dtype="auto", device_map="auto")
print(model.model.layers[0])        # self_attn (q_proj, k_proj, v_proj, o_proj), mlp (gate_proj, up_proj, down_proj), norms
```

## [simple] A simple program to start with

A language model goes through the same few steps for every word it writes.

```python
vocabulary = ["cat", "dog", "sat"]
numbers = {"cat": [1, 0], "dog": [0, 1], "sat": [1, 1]}

def score_next(word):
    x, y = numbers[word]                       # 1. word -> numbers
    x, y = x, x + y                            # 2. a layer changes them
    return [x * a + y * b for a, b in numbers.values()]   # 3. score each word

scores = score_next("cat")
print("Scores:", dict(zip(vocabulary, scores)))
```

```output
Scores: {'cat': 1, 'dog': 1, 'sat': 2}
```

**What it does:** 1. The word becomes numbers. 2. Layers change the numbers. 3. Every word in the vocabulary gets a score. After "cat", the word "sat" has the highest score, so it comes next. The real model has the same shape, with many more layers and numbers.

## [example] Worked example: will it fit on one 80 GB GPU?

8B-class model (config above), bf16, serving 16 concurrent chats with 8k tokens of context each:

- Weights: ≈ 8.0B × 2 bytes ≈ 16 GB.
- KV cache per token: 2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes (128 KiB) → per sequence 8,192 tokens × 131,072 bytes ≈ 1.07 GB → 16 sequences ≈ 17.2 GB.
- Total ≈ 33 GB + overhead → fits on one 80 GB GPU with headroom. With full MHA (32 KV heads) the cache would be ≈ 69 GB and the total ≈ 85 GB — it would not fit.
- Decode speed bound for one stream on 3.35 TB/s HBM: 3,350 / 16 ≈ 209 tokens/s (real numbers are lower).

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

def rms_norm(x, g, eps=1e-6):
    return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps) * g
def silu(x):
    return x / (1 + np.exp(-x))
def swiglu(x, W_gate, W_up, W_down):
    return (silu(x @ W_gate) * (x @ W_up)) @ W_down

def gqa_attention(x, Wq, Wk, Wv, Wo, n_heads, n_kv):
    T, d = x.shape
    dh = d // n_heads
    group = n_heads // n_kv
    q = (x @ Wq).reshape(T, n_heads, dh).transpose(1, 0, 2)
    k = (x @ Wk).reshape(T, n_kv, dh).transpose(1, 0, 2)
    v = (x @ Wv).reshape(T, n_kv, dh).transpose(1, 0, 2)
    k, v = np.repeat(k, group, axis=0), np.repeat(v, group, axis=0)          # each KV head serves `group` query heads
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(dh)
    scores = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, scores)
    w = np.exp(scores - scores.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (w @ v).transpose(1, 0, 2).reshape(T, d) @ Wo

def moe(x, experts, W_router, top_k=2):
    logits = x @ W_router
    top = np.argsort(-logits, axis=1)[:, :top_k]
    out = np.zeros_like(x)
    load = np.zeros(len(experts), int)
    for t in range(len(x)):
        sel = logits[t, top[t]]
        w = np.exp(sel - sel.max())
        w /= w.sum()
        for weight, e in zip(w, top[t]):
            out[t] += weight * swiglu(x[t:t + 1], *experts[e])[0]
            load[e] += 1
    return out, load

# One block: RMSNorm -> GQA attention -> residual -> RMSNorm -> SwiGLU -> residual
d, n_heads, n_kv, d_ff, T = 64, 8, 2, 172, 10
x = rng.normal(size=(T, d))
s = 1 / np.sqrt(d)
Wq, Wo = rng.normal(0, s, (d, d)), rng.normal(0, s, (d, d))
Wk, Wv = rng.normal(0, s, (d, n_kv * d // n_heads)), rng.normal(0, s, (d, n_kv * d // n_heads))
ffn = (rng.normal(0, s, (d, d_ff)), rng.normal(0, s, (d, d_ff)), rng.normal(0, 1 / np.sqrt(d_ff), (d_ff, d)))
h = x + gqa_attention(rms_norm(x, np.ones(d)), Wq, Wk, Wv, Wo, n_heads, n_kv)
y = h + swiglu(rms_norm(h, np.ones(d)), *ffn)
print("block output shape:", y.shape, "| K/V projection width:", Wk.shape[1], "instead of", d, f"({n_heads // n_kv}x smaller cache)")

# Mixture of experts: 8 experts, top-2 routing
experts = [tuple(rng.normal(0, s, shape) for shape in [(d, d_ff), (d, d_ff), (d_ff, d)]) for _ in range(8)]
out, load = moe(rng.normal(size=(400, d)), experts, rng.normal(0, s, (d, 8)))
print("tokens routed to each expert (top-2 of 8):", load.tolist(), "- uneven load is why MoE needs balancing losses")

# Sizing calculator
def llm_memory(params_b, layers, kv_heads, head_dim, ctx, batch, w_bytes=2, kv_bytes=2):
    weights = params_b * 1e9 * w_bytes
    kv = 2 * layers * kv_heads * head_dim * kv_bytes * ctx * batch
    return weights / 1e9, kv / 1e9
def dense_params(V, d, L, n_heads, n_kv, d_ff, tied=False):
    dh = d // n_heads
    layer = d * d + 2 * d * n_kv * dh + d * d + 3 * d * d_ff + 2 * d
    return V * d * (1 if tied else 2) + L * layer + d
p = dense_params(128256, 4096, 32, 32, 8, 14336)
print(f"\n8B-class config -> {p / 1e9:.2f}B parameters")
for name, kv_heads in [("GQA (8 KV heads)", 8), ("full MHA (32 KV heads)", 32)]:
    w, kv = llm_memory(p / 1e9, 32, kv_heads, 128, ctx=8192, batch=16)
    print(f"{name:24s}: weights {w:.1f} GB + KV cache {kv:.1f} GB = {w + kv:.1f} GB")
for bits, name in [(16, "bf16"), (8, "int8"), (4, "4-bit")]:
    print(f"70B weights in {name:5s}: {70e9 * bits / 8 / 1e9:.0f} GB")
print(f"decode upper bound, 16 GB of weights on 3.35 TB/s: {3350 / 16:.0f} tokens/s per stream")
```

## [mistakes] Common mistakes

- **Sizing GPUs by weights only**, forgetting KV cache for long contexts and many users.
- **Confusing total and active parameters** in MoE models (memory vs compute).
- **Assuming longer context is free** — memory and attention cost grow with tokens.
- **Wrong LoRA target module names** for a given architecture.
- **Comparing throughput numbers** measured with different batch sizes, precisions or context lengths.

## [summary] Key takeaways

- Modern LLM blocks: RMSNorm → causal RoPE attention with GQA → SwiGLU or MoE, with residuals.
- Parameters set weight memory (bytes × N); the KV cache grows with layers × KV heads × head dim × context × batch.
- Prefill is compute-bound (TTFT); decode is bandwidth-bound (tokens/s).
- Read configs to size hardware and choose models; MoE trades memory for compute efficiency.
