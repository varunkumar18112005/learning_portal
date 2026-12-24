---
slug: self-attention
summary: Self-attention lets every token build its new representation as a weighted average of all tokens' values, with weights computed from query–key similarity — the core operation of Transformers and every modern LLM.
difficulty: intermediate
minutes: 80
prerequisites: [dot-product, matrix-multiplication, word-embeddings, cross-entropy]
visualizations: [attention]
next: transformers
tags: [attention, transformers, queries keys values, multi-head, causal mask, LLM]
practice:
  - q: "Two tokens with q₁ = (1, 0), k₁ = (1, 0), k₂ = (0, 1), v₁ = (2, 0), v₂ = (0, 4), d_k = 2. Compute token 1's attention weights and output."
    solution: "Scores: q₁·k₁ = 1, q₁·k₂ = 0. Scaled by √2: 0.707, 0. Softmax: e^0.707/(e^0.707 + 1) = 2.028/3.028 = 0.670 and 0.330. Output = 0.670·(2, 0) + 0.330·(0, 4) = (1.34, 1.32)."
  - q: "What is the shape of the attention-weight matrix for a batch of 8 sequences of length 512 with 12 heads? How much memory in fp16?"
    solution: "(8, 12, 512, 512) = 25,165,824 entries × 2 bytes ≈ 50 MB per layer — quadratic in sequence length, which motivates FlashAttention (which never materialises it)."
  - q: "Write the causal mask for a length-4 sequence and explain its purpose."
    solution: "Upper-triangular entries above the diagonal are −∞ (or masked): row i can attend to positions 0…i only. With −∞ before softmax, those weights become exactly 0, so token i cannot see future tokens — required for next-token training to be honest."
  - q: "Count the parameters of one multi-head attention layer with d_model = 768 (including biases)."
    solution: "W_Q, W_K, W_V, W_O each 768×768 + 768 bias = 590,592. Total 4 × 590,592 = 2,362,368. The number of heads doesn't change the count — heads split the same dimensions."
interview:
  - q: "What problem did self-attention solve compared to RNNs?"
    a: "RNNs process tokens sequentially, so training can't parallelise across time and information between distant tokens must pass through many steps, causing vanishing gradients and forgetting. Self-attention connects every pair of tokens directly (path length 1) and processes all positions in parallel with matrix multiplications, which suits GPUs. The cost is O(n²) in sequence length."
  - q: "Why do we need separate queries, keys and values?"
    a: "They decouple roles: the query is what a token is looking for, the key is what a token offers for matching, and the value is the information it actually passes on. Using x directly for all three would force similarity matching and content passing to use the same representation, and the score matrix would be symmetric. Separate learned projections let attention learn asymmetric relations (verb→subject) and pass different information from what it matches on."
  - q: "Why multi-head attention?"
    a: "One head produces a single weighted average per token, which blurs different relationships together. Multiple heads attend in different learned subspaces in parallel — e.g. one tracks syntax, another coreference, another position — then their outputs are concatenated and projected. The compute is similar to one full-width head."
  - q: "Self-attention is permutation-equivariant. Why does that matter?"
    a: "Without positional information, shuffling the input tokens just shuffles the outputs — the model can't tell 'dog bites man' from 'man bites dog'. Transformers add positional information: sinusoidal or learned absolute embeddings, or relative schemes like RoPE and ALiBi that inject position into the attention scores."
quiz:
  - kind: mcq
    prompt: "Scaled dot-product attention is:"
    options: ["softmax(QKᵀ)·V/√d", "softmax(QKᵀ/√d_k)·V", "softmax(Q+K)·V", "σ(QKᵀ)·V/d_k"]
    answer: 1
    explanation: "Scores are scaled by √d_k before the softmax; the weights then average the values."
  - kind: numeric
    prompt: "For a sequence of length 1,000, how many query–key scores does one attention head compute?"
    answer: 1000000
    tolerance: 0
    explanation: "n² = 1,000,000 — the quadratic cost."
  - kind: mcq
    prompt: "Why divide by √d_k?"
    options: ["To normalise the values", "Dot products grow in variance with d_k; scaling keeps softmax out of its saturated, low-gradient regime", "To make attention causal", "To reduce memory"]
    answer: 1
    explanation: "With unit-variance components, q·k has variance d_k; dividing by √d_k restores unit variance."
  - kind: mcq
    prompt: "A causal mask ensures that:"
    options: ["Each token attends only to itself", "Each token attends only to earlier positions and itself", "Padding tokens are ignored", "Heads don't interact"]
    answer: 1
    explanation: "Future positions get −∞ scores, so their softmax weights are 0."
  - kind: mcq
    prompt: "Each row of the attention weight matrix:"
    options: ["Sums to 1 and is non-negative", "Sums to 0", "Has unit L2 norm", "Is one-hot"]
    answer: 0
    explanation: "It is a softmax distribution over the keys."
  - kind: numeric
    prompt: "d_model = 512 with 8 heads. What is the per-head dimension d_k?"
    answer: 64
    tolerance: 0
    explanation: "512 / 8 = 64."
---

## [overview] Concept overview

Self-attention is the operation that lets each token in a sequence **look at every other token and decide what to borrow from it**. For every token, it computes:

1. a **query** (what am I looking for?),
2. a **key** (what do I contain, for matching?),
3. a **value** (what information do I hand over?).

Each token's output is a weighted average of all tokens' values, where the weights come from how well its query matches each key:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Stacking self-attention with small feed-forward networks gives the **Transformer**, the architecture behind GPT, Claude, BERT, ViT and Whisper.

## [problem] What problem does it solve?

The meaning of a word depends on context: "bank" in "river bank" vs "bank account"; "it" in "The animal didn't cross the street because **it** was tired." A model needs to **mix information across positions**, with the mixing depending on the content itself.

RNNs did this sequentially, passing a hidden state step by step — slow to train (no parallelism over time) and bad at long-range dependencies. CNNs only see local windows. Self-attention connects every pair of positions directly, in parallel, with **content-dependent** weights.

## [why] Why should an AI Engineer learn it?

- It is the core of every LLM you will build with, fine-tune, or serve.
- Context-window limits, cost per token, KV caches, FlashAttention, RoPE scaling, "lost in the middle" behaviour and prompt-caching all follow from how attention works.
- Debugging and interpreting models (attention patterns, induction heads) and choosing efficient variants (GQA, sliding windows) require it.
- It's one of the most common technical interview questions for AI/GenAI roles.

## [easy] Easy explanation

Imagine each word in a sentence is a person at a meeting. Each person:

- holds up a **question card** (query): "I'm the word *it* — who am I referring to?"
- wears a **name badge** (key): "I'm *animal*, a noun, a living thing."
- carries **notes** (value) about themselves.

Each person compares their question with everyone's badge, gives a relevance score to each, turns the scores into percentages that add up to 100%, and builds a new understanding by mixing everyone's notes in those proportions. "It" gives most attention to "animal", so its new representation now contains information about the animal.

Everyone does this **at the same time**.

## [simple] A simple program to start with

Self-attention: each word gives points to the other words and mixes their information.

```python
points = {"The": 1, "cat": 6, "sat": 3}        # how important for "sat"

total = sum(points.values())
for word, point in points.items():
    print(word, "gets", round(point / total * 100), "% of the attention")
```

```output
The gets 10 % of the attention
cat gets 60 % of the attention
sat gets 30 % of the attention
```

**What it does:** To understand "sat", the model looks mostly at "cat", because it tells us **who** sat. The points are turned into parts of 100%. In a real model, the points come from the numbers of the words.

## [analogy] Real-world analogy

A library search: your **query** is what you type into the search box; every book has **keys** (title, tags) used for matching; what you actually read is each book's **value** (its content). Soft attention is like reading a little from many books in proportion to how well each matched your search, rather than picking only the single best match.

## [technical] Detailed technical explanation

**Inputs.** A sequence of $n$ token vectors stacked as $X\in\mathbb{R}^{n\times d}$ (token embeddings + positional information).

**Projections.** Learned matrices $W_Q, W_K\in\mathbb{R}^{d\times d_k}$, $W_V\in\mathbb{R}^{d\times d_v}$:
$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V.$$

**Scores.** $S = QK^\top/\sqrt{d_k}\in\mathbb{R}^{n\times n}$; $S_{ij}$ is how much token $i$ wants information from token $j$.

**Masking.** For decoder (GPT-style) models, set $S_{ij} = -\infty$ for $j > i$ (causal mask). Padding tokens are masked too.

**Weights.** $A = \text{softmax}(S)$ row-wise: each row is a probability distribution over positions.

**Output.** $Y = AV$: row $i$ is a convex combination of value vectors.

**Multi-head attention.** Run $h$ heads with $d_k = d/h$ each, in parallel, on different projections; concatenate outputs and mix with $W_O\in\mathbb{R}^{d\times d}$:
$$\text{MHA}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O.$$

**In a Transformer block** (pre-norm): $X \leftarrow X + \text{MHA}(\text{LN}(X))$, then $X \leftarrow X + \text{MLP}(\text{LN}(X))$. Residual connections and normalisation make deep stacks trainable.

**Complexity.** Time $O(n^2 d)$, memory $O(n^2)$ for the score matrix per head (FlashAttention avoids storing it by tiling and recomputation). This quadratic cost is why context length is expensive.

**Properties.**
- *Permutation equivariance*: without positional encodings, attention ignores order.
- *Dynamic weights*: unlike convolution kernels, the mixing weights depend on the input.
- *Path length 1* between any two tokens — easy gradient flow for long-range dependencies.

**Cross-attention** (encoder–decoder models, multimodal models): queries come from one sequence, keys and values from another (e.g. the decoder attends to the encoded source sentence or image patches).

**Inference.** In autoregressive generation, keys and values of past tokens don't change, so they're stored in a **KV cache**; each new token computes only its own query and attends over the cache.

## [math] Mathematical explanation

For a single query $\mathbf{q}_i$:

$$\alpha_{ij} = \frac{\exp(\mathbf{q}_i\cdot\mathbf{k}_j/\sqrt{d_k})}{\sum_{m}\exp(\mathbf{q}_i\cdot\mathbf{k}_m/\sqrt{d_k})}, \qquad \mathbf{y}_i = \sum_j \alpha_{ij}\mathbf{v}_j$$

| Symbol | Meaning | Shape |
|---|---|---|
| $X$ | input token representations | $n\times d$ |
| $Q, K$ | queries, keys | $n\times d_k$ |
| $V$ | values | $n\times d_v$ |
| $QK^\top$ | all pairwise similarities | $n\times n$ |
| $A$ | attention weights, rows sum to 1 | $n\times n$ |
| $Y = AV$ | outputs | $n\times d_v$ |

**Why $\sqrt{d_k}$:** if the components of $\mathbf{q}$ and $\mathbf{k}$ are independent with mean 0 and variance 1, then $\mathbf{q}\cdot\mathbf{k} = \sum_{l=1}^{d_k}q_lk_l$ has mean 0 and variance $d_k$. For $d_k = 128$, typical scores would be about ±11, pushing softmax to near one-hot, where its gradient (≈ $p(1-p)$) is almost zero. Dividing by $\sqrt{d_k}$ keeps the variance at 1.

## [derivation] Step-by-step derivation

**From "soft lookup" to the formula.**

1. A hard dictionary lookup returns the value whose key equals the query — not differentiable.
2. Make it soft: score every key by similarity to the query. The dot product is cheap and works well in learned spaces.
3. Turn the scores into non-negative weights that sum to 1 using softmax (differentiable, emphasises the best matches).
4. Return the weighted average of the values: $\mathbf{y} = \sum_j\alpha_j\mathbf{v}_j$. As the scores sharpen, this approaches the hard lookup.
5. Make queries, keys and values **learned linear projections** of the tokens, so the model learns what to match on and what to pass on.
6. Do it for all tokens at once with matrices: $\text{softmax}(QK^\top/\sqrt{d_k})V$.

**Variance of the dot product** (justifying the scale):
$\text{Var}(\mathbf{q}\cdot\mathbf{k}) = \sum_l \text{Var}(q_lk_l) = \sum_l E[q_l^2]E[k_l^2] = d_k$, using independence and zero means. Hence $\text{Var}(\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}) = 1$.

**Gradient intuition.** $\partial\mathbf{y}_i/\partial\mathbf{v}_j = \alpha_{ij}I$ — values that receive more attention get more gradient. The softmax Jacobian $\text{diag}(\boldsymbol\alpha) - \boldsymbol\alpha\boldsymbol\alpha^\top$ vanishes when $\boldsymbol\alpha$ is one-hot, which is why saturation stalls learning.

## [example] Solved numerical example

Three tokens with $d_k = d_v = 2$ (projections already applied):

| token | $\mathbf{q}$ | $\mathbf{k}$ | $\mathbf{v}$ |
|---|---|---|---|
| "the" | (1, 0) | (0, 1) | (1, 0) |
| "cat" | (0, 1) | (1, 1) | (0, 2) |
| "sat" | (1, 1) | (1, 0) | (3, 1) |

Output for "sat" (query (1, 1)):
1. Raw scores with each key: (1,1)·(0,1) = 1; (1,1)·(1,1) = 2; (1,1)·(1,0) = 1.
2. Scale by $1/\sqrt2$: 0.707, 1.414, 0.707.
3. Softmax: $e^{0.707} = 2.028$, $e^{1.414} = 4.113$; sum = 2.028 + 4.113 + 2.028 = 8.169 → weights (0.248, 0.503, 0.248).
4. Output = 0.248·(1, 0) + 0.503·(0, 2) + 0.248·(3, 1) ≈ (0.248 + 0.745, 1.007 + 0.248) = **(0.993, 1.255)** (using unrounded weights 0.24826, 0.50349, 0.24826).

"sat" attends most to "cat" (its key best matches the query), so its new representation is dominated by "cat"'s value. With a causal mask, "the" could only attend to itself and its output would equal its own value (1, 0).

## [visual] Graphical representation

The attention matrix is an $n\times n$ heatmap: row $i$ shows where token $i$ looks. In a causal model the upper triangle is blank. Common patterns: a bright diagonal (attend to self), an off-diagonal stripe (attend to the previous token), vertical stripes (many tokens attend to a delimiter or the first token — "attention sinks"), and specific bright cells for coreference ("it" → "animal").

## [simulation] Interactive simulation

Pick a sentence and a token, then inspect its query–key scores, the softmax weights and the resulting weighted value mixture. Change the temperature/scale to see how scaling sharpens or flattens attention, and toggle the causal mask.

::viz[attention]

## [python_full] Full program (longer)

Single-head and multi-head self-attention in NumPy, with a causal mask:

```python
import numpy as np

def softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)

def self_attention(X, Wq, Wk, Wv, causal=False):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    if causal:
        n = X.shape[0]
        scores = np.where(np.triu(np.ones((n, n), bool), k=1), -np.inf, scores)
    A = softmax(scores)
    return A @ V, A

def multi_head(X, Wq, Wk, Wv, Wo, h, causal=False):
    n, d = X.shape
    dk = d // h
    split = lambda M: M.reshape(n, h, dk).transpose(1, 0, 2)          # (h, n, dk)
    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)
    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(dk)                  # (h, n, n)
    if causal:
        scores = np.where(np.triu(np.ones((n, n), bool), 1), -np.inf, scores)
    A = softmax(scores)
    heads = A @ V                                                    # (h, n, dk)
    return heads.transpose(1, 0, 2).reshape(n, d) @ Wo, A

# The worked example from the lesson
Q = np.array([[1., 0], [0, 1], [1, 1]])
K = np.array([[0., 1], [1, 1], [1, 0]])
V = np.array([[1., 0], [0, 2], [3, 1]])
A = softmax(Q @ K.T / np.sqrt(2))
print("weights for 'sat':", np.round(A[2], 3), " output:", np.round(A[2] @ V, 3))

# Random multi-head layer with a causal mask
rng = np.random.default_rng(0)
n, d, h = 5, 16, 4
X = rng.normal(size=(n, d))
W = [rng.normal(0, d ** -0.5, (d, d)) for _ in range(4)]
Y, A = multi_head(X, *W, h=h, causal=True)
print("output shape:", Y.shape, " attention shape:", A.shape)
print("head 0 weights (causal, rows sum to 1):\n", np.round(A[0], 2))
```

## [walkthrough] Code walkthrough

- `softmax` subtracts the row maximum for numerical stability; `-np.inf` entries become exactly 0 after `exp`.
- `np.triu(..., k=1)` marks positions strictly above the diagonal — the future — for masking.
- In `multi_head`, `reshape(n, h, dk).transpose(1, 0, 2)` splits the model dimension into `h` heads so all heads are computed with one batched matmul.
- `scores` has shape `(h, n, n)`: one attention matrix per head. Concatenating heads back is `transpose(1, 0, 2).reshape(n, d)`, followed by the output projection `Wo`.
- The printout reproduces the solved example: weights (0.248, 0.503, 0.248) and output (0.993, 1.255).
- Real implementations batch over examples too, add dropout on attention weights, and use fused kernels (`torch.nn.functional.scaled_dot_product_attention`).

## [usecase] Practical AI application

- **LLMs** (decoder-only, causal self-attention): chat assistants, code generation, agents.
- **Encoders** (BERT-style, bidirectional attention): embeddings for semantic search and RAG, classification, NER.
- **Vision Transformers**: attention over image patches; **CLIP** aligns image and text encoders.
- **Speech** (Whisper) and **multimodal models**: cross-attention between modalities.
- **Engineering consequences**: cost and latency grow with context; KV-cache memory limits batch size in serving; long prompts can suffer from "lost in the middle" — place key information near the start or end, or retrieve only what's needed.

## [mistakes] Common mistakes

- Forgetting the $\sqrt{d_k}$ scale → saturated softmax, slow training.
- Applying the causal mask **after** the softmax (weights then don't sum to 1) instead of setting scores to −∞ before it.
- Masking with a large negative number in fp16 that overflows; use the dtype's minimum or −inf carefully.
- Forgetting padding masks, so real tokens attend to padding.
- Confusing heads with layers: heads run in parallel inside one layer.
- Reading attention weights as faithful explanations — they show where information is read from, not why the model decided something.

## [summary] Summary and revision notes

- $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt{d_k})V$ with $Q,K,V$ = learned projections of the inputs.
- Each output is a content-weighted average of values; weights are a softmax over query–key similarity.
- $\sqrt{d_k}$ keeps score variance ≈ 1 and gradients healthy.
- Multi-head: $h$ parallel heads of size $d/h$, concatenated and projected.
- Causal mask for autoregressive models; padding mask for batches.
- Cost $O(n^2d)$; needs positional information; enables parallel training and direct long-range interactions.

## [research] Research-level notes

- **Origins:** additive attention for translation (Bahdanau et al., 2015); the Transformer, "Attention Is All You Need" (Vaswani et al., 2017).
- **Efficient attention:** FlashAttention 1–3 (Dao et al.) — exact attention with IO-aware tiling; sparse/sliding-window attention (Longformer, Mistral); linear attention and state-space models (Mamba) as sub-quadratic alternatives.
- **KV-cache reduction:** multi-query (Shazeer, 2019) and grouped-query attention (Ainslie et al., 2023); multi-head latent attention (DeepSeek-V2).
- **Positional schemes:** RoPE (Su et al., 2021) and its context-extension tricks (position interpolation, YaRN); ALiBi (Press et al., 2022).
- **Mechanistic interpretability:** induction heads as a mechanism for in-context learning (Olsson et al., 2022); attention sinks explain why streaming LLMs keep initial tokens (Xiao et al., 2023).
- **Theory:** Transformers as soft associative memories / kernel smoothers; attention viewed as a Hopfield-network update (Ramsauer et al., 2020).
