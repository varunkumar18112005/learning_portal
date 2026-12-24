---
slug: gpt-architecture
summary: GPT models are decoder-only transformers trained to predict the next token, which at scale yields fluent generation, in-context learning and, after instruction tuning, helpful assistants. Learn the architecture and the causal language-modelling objective, perplexity, autoregressive sampling, the evolution from GPT-1 to modern LLMs (RoPE, RMSNorm, SwiGLU, grouped-query attention, mixture-of-experts), scaling laws and compute-optimal training, and the training pipeline. Includes a character-level language model trained from scratch.
difficulty: advanced
minutes: 50
prerequisites: [transformers, bert, cross-entropy]
visualizations: [attention]
next: semantic-search
tags: [gpt, decoder only, causal language model, next token prediction, perplexity, scaling laws, chinchilla, in-context learning, swiglu, rope, mixture of experts]
practice:
  - q: "A language model's average cross-entropy on held-out text is 2.0 nats per token. What is its perplexity, and what does that mean?"
    solution: "Perplexity = e^2.0 ≈ 7.39. On average the model is as uncertain as if it were choosing uniformly among about 7.4 tokens at each step. Lower is better; perplexity is only comparable between models that use the same tokenizer."
  - q: "Using the Chinchilla rule of thumb (~20 training tokens per parameter) and C ≈ 6·N·D, estimate the compute-optimal tokens and FLOPs for a 7B-parameter model."
    solution: "D ≈ 20 × 7×10⁹ = 1.4×10¹¹ tokens (140B). C ≈ 6 × 7×10⁹ × 1.4×10¹¹ ≈ 5.9×10²¹ FLOPs. In practice, models like LLaMA are trained on far more tokens (1–15T) than compute-optimal, because inference cost favours smaller models trained longer."
  - q: "What is in-context learning and why is it surprising?"
    solution: "The model performs a new task from instructions and/or a few examples in the prompt, without any weight updates — e.g. translating after seeing three examples. It's surprising because the model was only trained to predict the next token; the ability emerges with scale, as predicting diverse internet text requires inferring the task implied by the context."
interview:
  - q: "How is a GPT-style model trained from scratch to become an assistant?"
    a: "1) Pretraining: a decoder-only transformer is trained with next-token prediction (cross-entropy) on trillions of tokens of filtered, deduplicated web text, code, books and papers, using mixed precision and large-scale parallelism (data, tensor, pipeline), with learning-rate warmup and cosine decay. 2) Supervised fine-tuning on curated instruction–response and dialogue data in a chat template. 3) Preference optimisation — RLHF with a reward model and PPO, or DPO-style methods — plus safety training, to make responses helpful, honest and harmless. 4) Often further RL for reasoning with verifiable rewards (math, code) and tool use. Evaluation throughout: perplexity, benchmarks, human and model-graded evaluations, and red-teaming."
  - q: "What architectural changes distinguish modern LLMs from GPT-2?"
    a: "Pre-norm with RMSNorm instead of post-LayerNorm; rotary position embeddings (RoPE) instead of learned absolute positions, enabling context extension; SwiGLU feed-forward layers; grouped-query or multi-query attention to shrink the KV cache; no biases in linear layers; larger vocabularies (100k–256k); longer contexts (8k–1M) with FlashAttention and sliding-window or hybrid attention; and mixture-of-experts layers (Mixtral, DeepSeek) that activate only a few experts per token, increasing capacity without proportional compute."
quiz:
  - kind: mcq
    prompt: "GPT models are trained to:"
    options: ["Predict masked tokens using both sides", "Predict the next token given previous tokens", "Classify sentences", "Reconstruct images"]
    answer: 1
    explanation: "Causal language modelling."
  - kind: numeric
    prompt: "Perplexity for an average loss of ln(4) nats per token?"
    answer: 4
    tolerance: 0.001
    explanation: "exp(ln 4)."
  - kind: mcq
    prompt: "Mixture-of-experts layers:"
    options: ["Use every expert for every token", "Route each token to a few experts, increasing parameters without proportional compute", "Replace attention", "Are only used in BERT"]
    answer: 1
    explanation: "Sparse activation."
  - kind: mcq
    prompt: "Training compute for a transformer is approximately:"
    options: ["N + D", "6 × N × D FLOPs", "N² × D", "2 × D"]
    answer: 1
    explanation: "N parameters, D tokens (forward + backward)."
---

## [overview] What is the GPT architecture?

**GPT** (Generative Pre-trained Transformer) is a **decoder-only transformer** trained with **causal language modelling**:

$$\mathcal{L} = -\sum_{t} \log p_\theta(x_t \mid x_{<t})$$

A stack of transformer blocks with **causal self-attention** (each token sees only earlier tokens), a final norm, and an output projection to vocabulary logits. Generation is **autoregressive**: sample a token, append it, repeat.

| Model | Year | Parameters | Notable |
|---|---|---|---|
| GPT-1 | 2018 | 117M | pretrain + fine-tune |
| GPT-2 | 2019 | 1.5B | zero-shot task transfer |
| GPT-3 | 2020 | 175B | few-shot in-context learning |
| InstructGPT / ChatGPT | 2022 | — | RLHF instruction following |
| LLaMA, Mistral, Qwen, DeepSeek… | 2023– | 1B–600B+ | open weights, RoPE, SwiGLU, GQA, MoE |

**Perplexity** = $\exp(\text{average cross-entropy})$ measures language-modelling quality.

## [why] Why this matters for AI engineers

- Virtually every LLM you'll build on is a GPT-style decoder; its design explains **context windows, token costs, latency, KV-cache memory, sampling behaviour and failure modes**.
- **Scaling laws** guide decisions about model size, data and compute budgets.
- Understanding next-token prediction clarifies **why hallucinations happen** (plausible continuations, not verified facts) and why prompting, RAG and fine-tuning work.

## [intuition] The intuition

An extremely well-read autocomplete. To predict the next word in billions of varied documents, the model must implicitly learn grammar, facts, styles, reasoning patterns and how tasks are described. When you write "Translate to French: cheese →", the most likely continuation is the French word — so "autocomplete" turns into "follow the instruction". Instruction tuning and RLHF then shape it into a helpful assistant.

## [technical] How it works

### Block structure (modern)

`x → RMSNorm → causal multi-head attention (RoPE, GQA) → + x → RMSNorm → SwiGLU MLP → + x`

- **RoPE**: rotary position embeddings for relative positions and context extension.
- **SwiGLU**: $\text{FFN}(x) = W_2(\text{SiLU}(W_1 x) \odot W_3 x)$.
- **GQA**: several query heads share each key/value head → smaller KV cache.
- **MoE**: router sends each token to top-k of E expert MLPs.
- Tied or untied input/output embeddings; no biases.

### Scaling laws

Loss falls as a power law in parameters N, data D and compute C (Kaplan et al., 2020). **Chinchilla** (Hoffmann et al., 2022): compute-optimal training uses ~20 tokens per parameter; $C \approx 6ND$. Modern practice "over-trains" smaller models for cheaper inference.

### Training pipeline

1. **Data**: web crawl filtering, deduplication, quality classifiers, code, math, multilingual; tokenizer training.
2. **Pretraining**: AdamW, warmup + cosine decay, bf16, data/tensor/pipeline parallelism, checkpointing.
3. **Mid-training / long-context extension.**
4. **Post-training**: SFT → preference optimisation (RLHF/DPO) → RL on verifiable tasks; safety.
5. **Evaluation**: benchmarks, human/LLM-judge evals, red-teaming.

### Inference

Prefill (process the prompt in parallel) then decode (one token at a time with the KV cache). Sampling: temperature, top-p, top-k; speculative decoding and batching for speed; quantisation for memory.

```pysnippet
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
ids = tok("The future of AI engineering is", return_tensors="pt")
out = model.generate(**ids, max_new_tokens=30, do_sample=True, temperature=0.8, top_p=0.95)
print(tok.decode(out[0]))
```

## [simple] A simple program to start with

GPT writes text by guessing the next word, again and again.

```python
next_word = {"I": "like", "like": "to", "to": "read", "read": "books"}

text = ["I"]
while text[-1] in next_word:
    text.append(next_word[text[-1]])
    print(" ".join(text))
```

```output
I like
I like to
I like to read
I like to read books
```

**What it does:** Look at the last word, choose the next one, add it, and repeat. A real GPT looks at **all** the earlier words, and gives a chance to every possible next word.

## [example] Worked example: loss, perplexity and compute

- Vocabulary 50,000: an untrained model predicting uniformly has loss $\ln 50{,}000 = 10.8$ nats, perplexity 50,000.
- A model reaching loss 2.0 has perplexity $e^2 = 7.4$.
- Training a 1B-parameter model on 20B tokens (Chinchilla-optimal): $C = 6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}$ FLOPs. At 40% utilisation of a GPU doing $10^{15}$ FLOP/s (bf16), that's $1.2 \times 10^{20} / 4 \times 10^{14} = 3 \times 10^5$ s ≈ 83 GPU-hours.

## [python_full] Full program (longer)

```python
import numpy as np
from collections import Counter

rng = np.random.default_rng(0)
# Text from a small random grammar, so validation sentences are new combinations (not copies of training text)
subjects, verbs, places = ["the cat", "a dog", "the bird", "my friend", "the old man"], ["sat", "ran", "slept", "sang", "waited"], ["on the mat", "in the park", "by the river", "under the tree", "near the house"]
text = " ".join(f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(places)}." for _ in range(400)) + " "
chars = sorted(set(text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
data = np.array([stoi[c] for c in text])
split = int(0.9 * len(data))
train, val = data[:split], data[split:]
print(f"{len(text)} characters, vocabulary {V}; uniform-guess loss ln({V}) = {np.log(V):.3f}")

# Baselines: unigram and bigram (count-based) next-character models
uni = np.bincount(train, minlength=V) + 1
uni = uni / uni.sum()
bi = np.ones((V, V))
np.add.at(bi, (train[:-1], train[1:]), 1)
bi /= bi.sum(1, keepdims=True)
loss_uni = -np.mean(np.log(uni[val]))
loss_bi = -np.mean(np.log(bi[val[:-1], val[1:]]))

# A small neural causal LM (Bengio-style): embeddings of the previous K characters -> tanh MLP -> softmax
K, d, H = 6, 12, 128
params = {"E": rng.normal(0, 0.3, (V, d)), "W1": rng.normal(0, 1 / np.sqrt(K * d), (K * d, H)), "b1": np.zeros(H),
          "W2": rng.normal(0, 0.01, (H, V)), "b2": np.zeros(V)}
def windows(arr):
    idx = np.arange(K, len(arr))
    return np.stack([arr[idx - K + j] for j in range(K)], 1), arr[idx]
Xtr, ytr = windows(train)
Xva, yva = windows(val)
def forward(X):
    emb = params["E"][X].reshape(len(X), -1)
    h = np.tanh(emb @ params["W1"] + params["b1"])
    logits = h @ params["W2"] + params["b2"]
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(1, keepdims=True)
    return emb, h, p
m = {k: np.zeros_like(v) for k, v in params.items()}
s = {k: np.zeros_like(v) for k, v in params.items()}
for step in range(1, 2001):
    b = rng.integers(0, len(Xtr), 128)
    X, y = Xtr[b], ytr[b]
    emb, h, p = forward(X)
    g = p.copy()
    g[np.arange(len(y)), y] -= 1
    g /= len(y)                 # d(cross-entropy)/d(logits)
    grads = {"W2": h.T @ g, "b2": g.sum(0)}
    dh = g @ params["W2"].T * (1 - h ** 2)
    grads["W1"], grads["b1"] = emb.T @ dh, dh.sum(0)
    demb = (dh @ params["W1"].T).reshape(len(X), K, d)
    grads["E"] = np.zeros_like(params["E"])
    np.add.at(grads["E"], X, demb)
    for k in params:                                                        # Adam
        m[k] = 0.9 * m[k] + 0.1 * grads[k]
        s[k] = 0.999 * s[k] + 0.001 * grads[k] ** 2
        params[k] -= 3e-3 * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(s[k] / (1 - 0.999 ** step)) + 1e-8)
    if step in (1, 500, 2000):
        val_loss = -np.mean(np.log(forward(Xva)[2][np.arange(len(yva)), yva] + 1e-12))
        print(f"step {step:4d}: validation loss {val_loss:.3f}, perplexity {np.exp(val_loss):.2f}")

print(f"\n{'model':22s} {'val loss':>8s} {'perplexity':>10s}")
for name, loss in [("uniform", np.log(V)), ("unigram", loss_uni), ("bigram", loss_bi), (f"neural, {K} chars context", val_loss)]:
    print(f"{name:22s} {loss:8.3f} {np.exp(loss):10.2f}")
print("perplexity is near 1 because this grammar is very predictable: real uncertainty exists only at the start of")
print("each word choice. The context window matters: the bigram model can't remember which word it is spelling.")

# Autoregressive generation with temperature
def generate(prompt, n=60, temperature=1.0):
    ids = [stoi[c] for c in prompt]
    for _ in range(n):
        p = forward(np.array([ids[-K:]]))[2][0]
        logits = np.log(p + 1e-12) / temperature
        q = np.exp(logits - logits.max())
        q /= q.sum()
        ids.append(int(rng.choice(V, p=q)))
    return "".join(chars[i] for i in ids)
for T in [0.3, 1.0, 1.8]:
    print(f"T={T}: {generate('the cat ', temperature=T)!r}")

# Scaling-law arithmetic
for n_params in [1e9, 7e9, 70e9]:
    tokens = 20 * n_params
    flops = 6 * n_params * tokens
    print(f"{n_params / 1e9:>4.0f}B params: Chinchilla-optimal tokens {tokens / 1e9:,.0f}B, compute {flops:.1e} FLOPs, "
          f"~{flops / 4e14 / 3600:,.0f} GPU-hours at 400 TFLOP/s effective")
```

## [mistakes] Common mistakes

- **Comparing perplexities across different tokenizers.**
- **Treating fluent output as factual** — next-token prediction optimises plausibility.
- **Ignoring the chat template / special tokens** of instruction-tuned models.
- **Misreading scaling laws** as guarantees for downstream tasks.
- **Underestimating inference costs** (KV cache, long prompts, output length).
- **Training on test data** (benchmark contamination) when evaluating models.

## [summary] Key takeaways

- GPT = decoder-only transformer trained on next-token prediction with causal attention.
- Perplexity = exp(cross-entropy); generation is autoregressive sampling with temperature/top-p.
- Modern LLMs add RoPE, RMSNorm, SwiGLU, GQA and sometimes mixture-of-experts.
- Scaling laws ($C \approx 6ND$, ~20 tokens/param compute-optimal) guide training; post-training (SFT, RLHF/DPO) turns base models into assistants.
