---
slug: inference-optimization
summary: Inference optimisation makes LLM serving faster and cheaper. Learn the metrics (time to first token, inter-token latency, throughput, cost per million tokens), why decode is memory-bound, KV caching, static versus continuous batching, PagedAttention, FlashAttention, quantisation, speculative decoding, prefix caching, tensor parallelism, and choosing serving engines (vLLM, SGLang, TensorRT-LLM, TGI, llama.cpp). Each core idea is simulated and measured in code.
difficulty: advanced
minutes: 50
prerequisites: [llm-architecture, quantization, context-windows]
visualizations: []
next: open-source-llms
tags: [inference optimization, kv cache, continuous batching, paged attention, flash attention, speculative decoding, prefix caching, vllm, throughput, latency, ttft]
practice:
  - q: "Speculative decoding uses a draft model whose tokens are accepted with probability α = 0.8, proposing γ = 4 tokens per step. How many tokens are produced per target-model forward pass on average?"
    solution: "Expected tokens = (1 − α^(γ+1)) / (1 − α) = (1 − 0.8⁵)/0.2 = (1 − 0.328)/0.2 = 3.36 tokens per target pass, versus 1 without speculation. Net speedup is lower once you include the draft model's cost."
  - q: "Why does continuous batching improve throughput over static batching?"
    solution: "Static batching waits until every sequence in the batch finishes, so short requests idle while the longest one keeps generating, and new requests wait in the queue. Continuous (in-flight) batching schedules at the token level: finished sequences leave and new ones join at each decode step, keeping the GPU batch full. This raises throughput several-fold and reduces queueing latency."
  - q: "What problem does PagedAttention solve?"
    solution: "KV-cache memory fragmentation and over-reservation. Without it, servers reserve contiguous memory for each request's maximum length, wasting most of it. PagedAttention stores the KV cache in fixed-size blocks (like OS virtual-memory pages) allocated on demand, with a block table per sequence. Waste drops to under one block per sequence, more requests fit at once, and blocks can be shared (prefix caching, parallel sampling)."
interview:
  - q: "Your LLM endpoint has high p95 latency and low GPU utilisation. How do you diagnose and fix it?"
    a: "Measure TTFT and inter-token latency separately, plus queue time, batch size over time, KV-cache usage, and prompt and output length distributions. Low utilisation with high latency often means no or static batching, a small max batch, or a CPU bottleneck (tokenisation, Python overhead, network). Fixes: use a serving engine with continuous batching and PagedAttention (vLLM, SGLang, TensorRT-LLM), tune max concurrent sequences and token budgets, enable prefix caching for shared system prompts, use chunked prefill so long prompts don't stall decodes, quantise (FP8 or AWQ) to free memory for more KV cache, consider speculative decoding for latency-sensitive low-batch traffic, and right-size the parallelism (tensor parallel within a node). Set max_tokens appropriately, stream responses, and autoscale on queue depth. Validate quality after any quantisation."
quiz:
  - kind: mcq
    prompt: "Time-to-first-token is dominated by:"
    options: ["Decode", "Prefill of the prompt (plus queueing)", "Detokenisation", "Logging"]
    answer: 1
    explanation: "Long prompts → longer TTFT."
  - kind: mcq
    prompt: "FlashAttention speeds attention by:"
    options: ["Approximating it", "Tiling to avoid materialising the full attention matrix in GPU memory (IO-aware)", "Removing softmax", "Using CPUs"]
    answer: 1
    explanation: "Exact, fewer memory reads and writes."
  - kind: numeric
    prompt: "Expected tokens per target pass with α = 0.5, γ = 3? (3 decimals)"
    answer: 1.875
    tolerance: 0.001
    explanation: "(1 − 0.5⁴)/0.5."
---

## [overview] What is inference optimisation?

Serving LLMs efficiently means maximising **throughput** (tokens/s across users) while meeting **latency** targets per user, at minimum **cost**.

| Metric | Meaning |
|---|---|
| TTFT | time to first token (queue + prefill) |
| ITL / TPOT | inter-token latency (decode speed per user) |
| Throughput | total output tokens/s for the server |
| Goodput | requests/s meeting latency SLOs |
| Cost | $ per million tokens |

Key techniques:

| Technique | Helps |
|---|---|
| KV cache | avoids recomputing past tokens |
| Continuous batching | throughput, queue latency |
| PagedAttention | KV memory efficiency → bigger batches |
| FlashAttention | attention speed and memory |
| Quantisation (FP8/INT4) | memory, bandwidth → speed |
| Speculative decoding | per-user latency |
| Prefix caching | shared prompts → lower TTFT and cost |
| Chunked prefill | smooth latency with long prompts |
| Tensor/pipeline parallelism | models larger than one GPU |

## [why] Why this matters for AI engineers

- Inference is the **dominant cost** of LLM products; 2–10× efficiency gains are common with the right setup.
- Latency shapes **user experience** (streaming, TTFT) and feasibility of agent loops with many calls.
- Self-hosting decisions (open models, GPUs, engines) depend on understanding these trade-offs.

## [intuition] The intuition

Serving an LLM is like running a restaurant kitchen where each dish (token) needs the chef to walk to the giant pantry (GPU memory) and back. Walking for one dish at a time is wasteful; carrying ingredients for many dishes per trip (batching) is efficient. Continuous batching seats new diners as soon as anyone leaves rather than waiting for the whole table. Speculative decoding lets a fast apprentice prepare several dishes that the chef checks in one go.

## [technical] How it works

### Prefill vs decode

Prefill: matrix–matrix, compute-bound. Decode: per step, read all weights + KV cache for few FLOPs → memory-bound. **Arithmetic intensity** rises with batch size, so batching makes decode efficient until compute-bound.

### Speculative decoding

A draft model (or extra heads such as Medusa/EAGLE, or n-gram lookup) proposes γ tokens; the target verifies them in one forward pass and accepts a prefix via rejection sampling — **identical output distribution** to the target. Expected tokens per pass: $(1 - \alpha^{\gamma+1})/(1 - \alpha)$.

### Engines

vLLM (PagedAttention, continuous batching, broad model support), SGLang (RadixAttention prefix caching, structured generation), TensorRT-LLM (NVIDIA-optimised), TGI, llama.cpp/Ollama (CPU/Apple/edge), plus managed APIs.

```pysnippet
from vllm import LLM, SamplingParams
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", enable_prefix_caching=True, gpu_memory_utilization=0.9,
          max_num_seqs=256, quantization="fp8")
outs = llm.generate(prompts, SamplingParams(temperature=0.2, max_tokens=256))
# Server: vllm serve Qwen/Qwen2.5-7B-Instruct --enable-prefix-caching --speculative-config '{"model": "...", "num_speculative_tokens": 4}'
```

## [simple] A simple program to start with

Do not calculate the same thing twice. Save it and use it again.

```python
work = 0
saved = {}

def read_word(word):
    global work
    if word not in saved:
        work = work + 1            # the slow part
        saved[word] = word.upper()
    return saved[word]

for word in "the cat and the dog and the bird".split():
    read_word(word)

print("Words:", 8)
print("Slow calculations:", work)
```

```output
Words: 8
Slow calculations: 5
```

**What it does:** There are 8 words, but only 5 slow calculations, because the repeated words came from `saved`. Language models use the same idea (a **KV cache**) for the text they have already read.

## [example] Worked example: decode speed bound

A 7B model in bf16 = 14 GB of weights. On a GPU with 2 TB/s bandwidth, each decode step for one sequence reads 14 GB → ≤ 143 steps/s ≈ 143 tokens/s for a single user. Batch 32 sequences: still ~one weight read per step → up to ~32 × 143 ≈ 4,500 tokens/s total (until compute or KV-cache reads dominate). In INT4 (3.5 GB) the single-user bound rises to ~570 tokens/s.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) KV cache: work per generated token with and without caching (attention projections, toy sizes)
d, steps = 64, 200
flops_no_cache = sum(2 * 2 * t * d * d for t in range(1, steps + 1))      # recompute K,V for all t tokens each step
flops_cache = sum(2 * 2 * d * d for _ in range(1, steps + 1))              # compute K,V only for the new token
print(f"K/V projection FLOPs for {steps} tokens: no cache {flops_no_cache:.2e}, with cache {flops_cache:.2e} ({flops_no_cache / flops_cache:.0f}x less)")

# 2) Static vs continuous batching: a token-level simulation of one GPU serving a request stream
def simulate(continuous, n_requests=300, max_batch=16, arrival_every=2.0):
    arrivals = np.arange(n_requests) * arrival_every
    lengths = rng.choice([20, 50, 100, 400], n_requests, p=[0.4, 0.3, 0.2, 0.1])
    queue, active, t, done, next_req, latencies = [], {}, 0.0, 0, 0, []
    while done < n_requests:
        while next_req < n_requests and arrivals[next_req] <= t:
            queue.append(next_req)
            next_req += 1
        if continuous or not active:                                      # static: only refill when batch is empty
            while queue and len(active) < max_batch:
                r = queue.pop(0)
                active[r] = lengths[r]
        if not active:
            t = arrivals[next_req]
            continue
        t += 1.0                                                          # one decode step for the whole batch
        for r in list(active):
            active[r] -= 1
            if active[r] == 0:
                del active[r]
                done += 1
                latencies.append(t - arrivals[r])
    return lengths.sum() / t, np.mean(latencies), np.percentile(latencies, 95)
for name, cont in [("static batching", False), ("continuous batching", True)]:
    thr, mean_lat, p95 = simulate(cont)
    print(f"{name:20s}: throughput {thr:5.2f} tokens/step, mean latency {mean_lat:7.1f} steps, p95 {p95:7.1f}")

# 3) KV memory waste: reserve-max-length vs paged blocks of 16 tokens
max_len, block = 4096, 16
actual = rng.integers(50, 1500, 100)
reserved_waste = np.sum(max_len - actual) / (max_len * len(actual))
paged_waste = np.sum(np.ceil(actual / block) * block - actual) / np.sum(np.ceil(actual / block) * block)
print(f"\nKV memory wasted: contiguous max-length reservation {reserved_waste:.0%}, paged blocks {paged_waste:.1%}")

# 4) Speculative decoding: expected tokens per target pass, and a Monte-Carlo check
def expected_tokens(alpha, gamma):
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
def simulate_spec(alpha, gamma, passes=20000):
    total = 0
    for _ in range(passes):
        accepted = 0
        while accepted < gamma and rng.random() < alpha:
            accepted += 1
        total += accepted + 1                                             # +1: the target's own token (correction or bonus)
    return total / passes
for alpha, gamma in [(0.8, 4), (0.5, 3), (0.9, 8)]:
    print(f"alpha {alpha}, gamma {gamma}: formula {expected_tokens(alpha, gamma):.3f}, simulated {simulate_spec(alpha, gamma):.3f} tokens per target pass")

# 5) Bandwidth bound on decode speed
for name, gb in [("7B bf16", 14), ("7B int4", 3.5), ("70B bf16", 140)]:
    print(f"{name:9s}: <= {2000 / gb:6.0f} tokens/s per sequence at 2 TB/s (batching multiplies total throughput)")
```

## [mistakes] Common mistakes

- **Optimising throughput while ignoring tail latency** (or vice versa) — define SLOs.
- **Naive serving** (plain `generate` in a web handler) with no batching.
- **Over-long max_tokens** reservations that limit concurrency.
- **Dynamic content at the prompt start**, defeating prefix caching.
- **Quantising without quality checks.**
- **Benchmarking with unrealistic prompt/output lengths** or a single request.

## [summary] Key takeaways

- Track TTFT, inter-token latency, throughput and cost; decode is memory-bandwidth-bound.
- KV caching, continuous batching and PagedAttention are the foundation of efficient serving.
- Quantisation, FlashAttention, prefix caching, chunked prefill and speculative decoding add further gains.
- Use a modern engine (vLLM, SGLang, TensorRT-LLM, llama.cpp) and benchmark with realistic traffic.
