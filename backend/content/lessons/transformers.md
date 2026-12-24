---
slug: transformers
summary: The transformer is the architecture behind modern LLMs, BERT and vision transformers. Learn the full block — token embeddings, positional information (sinusoidal, learned, RoPE), multi-head self-attention, feed-forward layers, residual connections and layer norm — plus encoder, decoder and encoder–decoder variants, causal masking, parameter and compute counting, the KV cache, and why transformers scale so well.
difficulty: advanced
minutes: 55
prerequisites: [self-attention, feedforward-networks, batch-normalization, word-embeddings]
visualizations: [attention]
next: transfer-learning
tags: [transformer, attention is all you need, multi-head attention, positional encoding, rope, encoder decoder, gpt, bert, kv cache, layer norm]
practice:
  - q: "Count the parameters of one GPT-2-style block with d_model = 768 and an MLP of 4 × d_model (with biases and two LayerNorms)."
    solution: "Attention: QKV 768·2304 + 2304 = 1,771,776; output projection 768·768 + 768 = 590,592. MLP: 768·3072 + 3072 = 2,362,368 and 3072·768 + 768 = 2,360,064. LayerNorms: 2 × 2 × 768 = 3,072. Total ≈ 7,087,872 ≈ 12·d² — twelve blocks give ~85M, plus ~39M of embeddings for GPT-2 small's 124M."
  - q: "Why does a transformer need positional information, and what does RoPE do?"
    solution: "Self-attention is permutation-equivariant: shuffling the input tokens just shuffles the outputs, so without position information 'dog bites man' and 'man bites dog' look the same. Positions are added via sinusoidal or learned embeddings, or with RoPE (rotary position embeddings), which rotates query and key vectors by angles proportional to their positions so their dot product depends on the relative offset — used in LLaMA and most modern LLMs, and extendable to longer contexts with scaling tricks."
  - q: "Generating 1,000 tokens with a decoder: why is a KV cache used and what does it cost?"
    solution: "Without a cache, each new token would recompute keys and values for the entire prefix: O(n²) projections over the generation. With a KV cache, the keys and values for previous tokens are stored, so each step computes Q, K, V for only the new token and attends over the cached K, V. Cost: memory = 2 × layers × context × d_model × bytes per value per sequence (e.g. ~0.5 MB per token for a 7B model in fp16), which limits batch size and context length — motivating multi-query/grouped-query attention and cache quantisation."
interview:
  - q: "Walk through a transformer decoder block."
    a: "Input: token embeddings plus positional information, shape (sequence, d_model). Each block (pre-norm, as in GPT/LLaMA): h = x + MultiHeadAttention(LayerNorm(x)) with a causal mask so each position only attends to itself and earlier positions; then out = h + FFN(LayerNorm(h)), where the FFN is a position-wise MLP (d → 4d → d with GELU, or SwiGLU). Residual connections keep a gradient highway; LayerNorm stabilises scale. After N blocks, a final norm and a linear layer (often tied with the embedding matrix) produce logits over the vocabulary, trained with next-token cross-entropy. Multi-head attention lets heads specialise (syntax, coreference, copying)."
  - q: "Compare encoder-only, decoder-only and encoder–decoder transformers."
    a: "Encoder-only (BERT, RoBERTa): bidirectional attention, trained with masked-language modelling; best for understanding tasks — classification, NER, embeddings/retrieval. Decoder-only (GPT, LLaMA, Claude-style LLMs): causal attention trained on next-token prediction; general-purpose generation, in-context learning, and they dominate at scale. Encoder–decoder (original Transformer, T5, BART, Whisper): encoder reads the input bidirectionally, decoder generates with causal self-attention plus cross-attention to encoder outputs; natural for translation, summarisation and speech-to-text."
quiz:
  - kind: mcq
    prompt: "A causal mask in a decoder ensures:"
    options: ["Tokens attend only to earlier and current positions", "Tokens attend only to later positions", "No attention is computed", "Padding is removed"]
    answer: 0
    explanation: "No peeking at future tokens."
  - kind: mcq
    prompt: "Self-attention's compute cost grows with sequence length n as:"
    options: ["O(n)", "O(n log n)", "O(n²)", "O(1)"]
    answer: 2
    explanation: "Every pair of positions."
  - kind: numeric
    prompt: "Approximate parameters per transformer block ≈ 12·d². For d = 1024, in millions? (1 decimal)"
    answer: 12.6
    tolerance: 0.1
    explanation: "12 × 1,048,576 ≈ 12.58M."
  - kind: mcq
    prompt: "BERT is a(n):"
    options: ["Decoder-only model", "Encoder-only model trained with masked language modelling", "Encoder–decoder translation model", "Convolutional model"]
    answer: 1
    explanation: "Bidirectional encoder."
  - kind: mcq
    prompt: "Residual connections in transformers mainly:"
    options: ["Reduce vocabulary size", "Provide a direct gradient path and let blocks learn refinements", "Replace attention", "Add positional information"]
    answer: 1
    explanation: "x + f(x)."
---

## [overview] What is a transformer?

The **transformer** (Vaswani et al., 2017, "Attention Is All You Need") processes a sequence of token vectors with stacked blocks of **self-attention** and **feed-forward** layers — no recurrence, no convolution.

A decoder block (pre-norm, as in GPT and LLaMA):

$$h = x + \text{MHA}(\text{LN}(x)), \qquad y = h + \text{FFN}(\text{LN}(h))$$

Components:

| Component | Role |
|---|---|
| Token embedding | map token IDs to vectors ($V \times d$) |
| Positional information | sinusoidal, learned, **RoPE**, ALiBi |
| Multi-head self-attention | each token gathers information from others |
| Causal mask | decoders can't see future tokens |
| Feed-forward (MLP) | per-token nonlinearity, $d \to 4d \to d$ (GELU or SwiGLU) |
| Residual connections | gradient highway, iterative refinement |
| LayerNorm / RMSNorm | stabilise training |
| Output head | logits over vocabulary (often tied to the embeddings) |

Variants: **encoder-only** (BERT), **decoder-only** (GPT, LLaMA), **encoder–decoder** (T5, Whisper), **vision transformers** (ViT: image patches as tokens).

## [why] Why this matters for AI engineers

- Every modern LLM, embedding model, speech recogniser (Whisper) and many vision models are transformers.
- Practical decisions — **context length, KV-cache memory, model size, latency, cost, fine-tuning method** — follow directly from the architecture.
- Reading model cards, configs (`n_layer`, `n_head`, `d_model`, `rope_theta`) and papers requires fluency with these parts.

## [intuition] The intuition

Each token is a person at a meeting holding a note. In every round (layer), each person asks a question (query), checks everyone's name tags (keys), and copies a weighted mix of the most relevant people's notes (values) — several times in parallel with different questions (heads). Then each person thinks privately about what they gathered (feed-forward layer) and updates their note, keeping the old note too (residual). After many rounds, each note contains rich, context-aware meaning. In a decoder, people may only listen to those who spoke before them.

## [technical] How it works

### Positional information

Attention alone is permutation-equivariant, so positions must be injected:

- **Sinusoidal**: $PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d})$, $PE_{(pos, 2i+1)} = \cos(\cdot)$, added to embeddings.
- **Learned** absolute embeddings (GPT-2, BERT).
- **RoPE**: rotate each pair of query/key dimensions by angle $pos \cdot \theta_i$; $q_m \cdot k_n$ then depends on $m - n$. Standard in LLaMA, Mistral, Qwen.

### Multi-head attention

$\text{head}_i = \text{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d_k}} + M\right) V_i$, concatenated and projected with $W_O$. $M$ is the causal mask ($-\infty$ above the diagonal). **Grouped-query attention** (GQA) shares K/V across groups of heads to shrink the KV cache.

### Parameter and compute accounting

- Per block ≈ $12 d^2$ parameters (attention $4d^2$, MLP $8d^2$).
- Embeddings: $V \cdot d$ (+ context × d for learned positions).
- Training compute ≈ $6 \times \text{params} \times \text{tokens}$ FLOPs; inference ≈ $2 \times$ params per token.
- Attention cost $O(n^2 d)$ per layer → FlashAttention (IO-aware exact attention), sparse/linear attention, sliding windows for long contexts.

### Training objectives

- **Causal LM** (next-token prediction): decoders.
- **Masked LM** (predict masked tokens): BERT.
- **Span corruption / denoising**: T5, BART.

### Inference: KV cache

During generation, store each layer's keys and values; each step processes only the new token. Memory per token ≈ $2 \times n_{layers} \times d \times$ bytes (less with GQA).

```pysnippet
import torch
from torch import nn
class Block(nn.Module):
    def __init__(self, d=768, h=12):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x):
        n = x.size(1)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
        a = self.ln1(x)
        x = x + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))
```

## [simple] A simple program to start with

A transformer lets each word look at the other words and take what it needs.

```python
importance = {"bank": 0.2, "river": 0.7, "the": 0.1}     # for the word "bank"
meaning = {"bank": 5, "river": 10, "the": 0}             # 0 = money, 10 = water

new_meaning = 0
for word in importance:
    new_meaning = new_meaning + importance[word] * meaning[word]

print("'bank' alone:", meaning["bank"])
print("'bank' next to 'river':", new_meaning)
```

```output
'bank' alone: 5
'bank' next to 'river': 8.0
```

**What it does:** Alone, "bank" could mean money or water (5 is in the middle). After looking at "river", it moves towards water (8). This step is called **attention**.

## [example] Worked example: sizing GPT-2 small

$d = 768$, 12 layers, 12 heads, vocabulary 50,257, context 1,024.

- Token embeddings: $50{,}257 \times 768 = 38.6$M; positions: $1{,}024 \times 768 = 0.79$M.
- Each block: 7.09M (≈ $12d^2 = 7.08$M) → 12 blocks = 85.1M.
- Total ≈ **124.4M** (output head tied to token embeddings).

KV cache per token: $2 \times 12 \times 768 = 18{,}432$ values → 36 KB in fp16; a full 1,024-token context ≈ 37.7 MB per sequence. Training on 10B tokens ≈ $6 \times 124\text{M} \times 10\text{B} \approx 7.5 \times 10^{18}$ FLOPs.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)
def layer_norm(x, g, b, eps=1e-5):
    return g * (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + eps) + b
def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))

def sinusoidal_positions(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(d // 2)[None]
    ang = pos / 10000 ** (2 * i / d)
    pe = np.zeros((n, d))
    pe[:, 0::2], pe[:, 1::2] = np.sin(ang), np.cos(ang)
    return pe

class TinyGPT:
    def __init__(self, vocab=50, d=32, heads=4, layers=2, ctx=64, seed=0):
        r = np.random.default_rng(seed)
        s = 0.02
        self.tok = r.normal(0, s, (vocab, d))
        self.pos = sinusoidal_positions(ctx, d)
        self.h = heads
        self.blocks = [dict(ln1=(np.ones(d), np.zeros(d)), ln2=(np.ones(d), np.zeros(d)),
                            Wqkv=r.normal(0, s, (d, 3 * d)), Wo=r.normal(0, s / np.sqrt(2 * layers), (d, d)),
                            W1=r.normal(0, s, (d, 4 * d)), W2=r.normal(0, s / np.sqrt(2 * layers), (4 * d, d)))
                       for _ in range(layers)]
        self.lnf = (np.ones(d), np.zeros(d))
    def attention(self, x, blk, cache=None, causal=True):
        n, d = x.shape
        dk = d // self.h
        q, k, v = np.split(x @ blk["Wqkv"], 3, axis=-1)
        if cache is not None:                        # KV cache: append this step's keys/values
            cache["k"].append(k)
            cache["v"].append(v)
            k, v = np.vstack(cache["k"]), np.vstack(cache["v"])
        m = k.shape[0]
        split = lambda t: t.reshape(len(t), self.h, dk).transpose(1, 0, 2)
        scores = split(q) @ split(k).transpose(0, 2, 1) / np.sqrt(dk)              # (heads, n, m)
        mask = np.triu(np.ones((n, m), bool), k=m - n + 1) if causal else np.zeros((n, m), bool)   # causal: i sees keys <= i
        out = softmax(np.where(mask, -1e9, scores)) @ split(v)
        return out.transpose(1, 0, 2).reshape(n, d) @ blk["Wo"]
    def forward(self, ids, use_pos=True, caches=None, start=0, causal=True):
        x = self.tok[ids] + (self.pos[start:start + len(ids)] if use_pos else 0)
        for li, blk in enumerate(self.blocks):
            x = x + self.attention(layer_norm(x, *blk["ln1"]), blk, None if caches is None else caches[li], causal)
            x = x + gelu(layer_norm(x, *blk["ln2"]) @ blk["W1"]) @ blk["W2"]
        return layer_norm(x, *self.lnf) @ self.tok.T          # tied output head -> logits

model = TinyGPT()
ids = rng.integers(0, 50, 10)
logits = model.forward(ids)
print("logits shape:", logits.shape, "| initial next-token loss ~ ln(50) =", round(np.log(50), 2),
      "| actual:", round(float(-np.mean(np.log(softmax(logits)[np.arange(9), ids[1:]]))), 2))

# 1) Causality: changing a later token does not change earlier outputs
ids2 = ids.copy()
ids2[7] = (ids2[7] + 1) % 50
diff = np.abs(model.forward(ids) - model.forward(ids2)).max(axis=1)
print("max change in logits per position after editing token 7:", " ".join(f"{d:.1e}" for d in diff))
print("positions 0-6 are exactly unchanged; positions 7-9 can see token 7")

# 2) Without positional information, attention is permutation-equivariant (order is invisible)
#    (shown with a bidirectional encoder; a causal mask itself leaks some order information)
perm = rng.permutation(10)
enc = lambda x, pos: model.forward(x, use_pos=pos, causal=False)
print("encoder without positions: permuting tokens just permutes outputs?", np.allclose(enc(ids[perm], False), enc(ids, False)[perm]))
print("encoder with positions:    permuting tokens just permutes outputs?", np.allclose(enc(ids[perm], True), enc(ids, True)[perm]))

# 3) KV cache gives the same result as recomputing the full sequence
caches = [dict(k=[], v=[]) for _ in model.blocks]
step_logits = [model.forward(ids[t:t + 1], caches=caches, start=t)[0] for t in range(len(ids))]
print("KV-cache step-by-step logits match full forward pass:", np.allclose(np.array(step_logits), logits))

# 4) Parameter count of GPT-2 small from its config
def gpt2_params(vocab=50257, ctx=1024, d=768, layers=12):
    block = (d * 3 * d + 3 * d) + (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 4 * d
    return vocab * d + ctx * d + layers * block + 2 * d, block
total, block = gpt2_params()
print(f"\nGPT-2 small: {total:,} parameters; one block {block:,} (12*d^2 = {12 * 768 ** 2:,})")
for name, cfg in [("GPT-2 medium", dict(d=1024, layers=24)), ("GPT-2 large", dict(d=1280, layers=36)), ("GPT-2 XL", dict(d=1600, layers=48))]:
    print(f"{name:13s}: {gpt2_params(**cfg)[0] / 1e6:,.0f}M parameters")
kv_bytes = 2 * 12 * 768 * 2
print(f"KV cache: {kv_bytes / 1024:.0f} KB per token in fp16 -> {kv_bytes * 1024 / 1e6:.1f} MB for a 1,024-token context")
print(f"training compute for 10B tokens: {6 * total * 10e9:.2e} FLOPs")
```

## [mistakes] Common mistakes

- **Forgetting the causal mask** (or applying it in encoders), causing train/inference mismatch and leakage.
- **Ignoring padding masks** in batched inputs.
- **Underestimating KV-cache memory** when planning context length and batch size.
- **Exceeding the trained context length** without RoPE scaling or other extension methods.
- **Mixing tokenizers** between pretraining and fine-tuning/inference.
- **Assuming attention weights explain predictions** — they are only part of the computation.

## [summary] Key takeaways

- A transformer block = multi-head self-attention + MLP, each wrapped with a residual connection and normalisation.
- Positional information (learned, sinusoidal, RoPE) is required because attention ignores order.
- Decoders use causal masks and next-token prediction; encoders are bidirectional; encoder–decoders add cross-attention.
- ≈ 12d² parameters per block, 6·N·D training FLOPs, O(n²) attention, and a KV cache for efficient generation.
