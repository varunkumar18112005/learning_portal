---
slug: gpu-optimization
summary: GPU optimisation makes training and inference faster and cheaper on the same hardware. Learn a profiling-first workflow (Nsight, the PyTorch profiler, GPU utilisation versus SM occupancy, roofline analysis), keeping the GPU fed (data loading, pinned memory, overlapping transfers, avoiding host syncs), mixed precision (FP16/BF16, loss scaling, FP8), kernel fusion and compilation (torch.compile, CUDA graphs, TensorRT), memory-efficient attention (FlashAttention), memory optimisations (activation checkpointing, gradient accumulation, paged KV cache), batch-size tuning, and LLM inference specifics (KV-cache quantisation, speculative decoding, tensor parallelism). The lesson also covers cost metrics (model FLOPs utilisation, tokens per dollar). Profiling, operation fusion, batching efficiency, mixed-precision numerics, checkpointing trade-offs and speculative decoding speed-ups are measured or modelled in NumPy.
difficulty: advanced
minutes: 50
prerequisites: [gpu-fundamentals, model-optimization]
visualizations: []
next: multimodal-ai
tags: [gpu optimization, profiling, mixed precision, bf16, fp8, kernel fusion, torch compile, cuda graphs, flashattention, activation checkpointing, gradient accumulation, speculative decoding, mfu, tensorrt]
practice:
  - q: "Training shows 35% GPU utilisation. List likely causes and how to diagnose them."
    solution: "Use the profiler timeline (PyTorch profiler / Nsight Systems) to look for gaps between kernels. Common causes: (1) data loading bottleneck, as CPU workers can't keep up (raise num_workers, use pinned memory and prefetching, move decoding or augmentation to the GPU, use faster formats); (2) host-device syncs (.item(), print(loss) every step, CPU-side control flow) that stall the pipeline; (3) tiny kernels with launch overhead, from small batch sizes or many elementwise ops (fuse with torch.compile, use CUDA graphs, bigger batches); (4) communication waits in distributed training (overlap all-reduce, bucket gradients); (5) checkpointing or logging I/O on the critical path."
  - q: "Why is BF16 often preferred over FP16 for training?"
    solution: "BF16 has the same 8-bit exponent as FP32 (a huge dynamic range) with fewer mantissa bits, so gradients rarely underflow or overflow and loss scaling isn't needed. FP16 has a 5-bit exponent (max about 65,504, with small values underflowing), so it requires dynamic loss scaling and can still diverge. Both halve memory and use tensor cores; BF16 is simpler and more robust on hardware that supports it (A100, H100, TPUs)."
interview:
  - q: "Your 7B LLM serving costs too much. What GPU-level optimisations would you try, in order?"
    a: "Measure first: tokens/s per GPU, time to first token and inter-token latency, batch sizes, KV-cache memory, and GPU utilisation from profiles. Then, from low risk to higher: (1) use an optimised engine (vLLM, TensorRT-LLM, SGLang) with continuous batching and paged attention, and raise max concurrent sequences until latency SLOs bind; (2) enable FlashAttention and fused kernels plus CUDA graphs for decode; (3) prefix caching for shared system prompts; (4) quantise weights (AWQ/GPTQ INT4 or FP8 on H100) and optionally the KV cache (FP8), validating quality on evals; (5) speculative decoding (a draft model or n-gram/Medusa heads) for latency; (6) right-size hardware (L4/A10 vs H100) by tokens per dollar; (7) tensor parallelism only if latency requires it, since it reduces per-GPU efficiency. Re-measure cost per million tokens and quality at each step."
quiz:
  - kind: mcq
    prompt: "Kernel fusion speeds up memory-bound operations mainly by:"
    options: ["Using more FLOPs", "Avoiding writing/reading intermediate tensors to/from GPU memory", "Increasing precision", "Using the CPU"]
    answer: 1
    explanation: "Fewer memory round trips."
  - kind: mcq
    prompt: "Activation checkpointing trades:"
    options: ["Accuracy for speed", "Extra compute (recomputation) for lower activation memory", "Disk for RAM", "Nothing"]
    answer: 1
    explanation: "~30% more compute, much less memory."
  - kind: mcq
    prompt: "Speculative decoding speeds up LLM inference by:"
    options: ["Skipping tokens", "Having a cheap draft propose several tokens that the large model verifies in one forward pass", "Lowering quality", "Using larger batches only"]
    answer: 1
    explanation: "Output distribution unchanged with proper verification."
---

## [overview] Optimisation workflow

1. **Measure**: end-to-end throughput, step time breakdown, GPU utilisation, memory, MFU (model FLOPs utilisation = achieved model FLOPs / peak).
2. **Profile**: PyTorch profiler / Nsight Systems timeline → find gaps (input pipeline, syncs), top kernels, memory peaks.
3. **Classify the bottleneck**: input-bound, launch/overhead-bound, memory-bandwidth-bound, compute-bound, communication-bound.
4. **Apply the matching fix**, re-measure, keep what helps.

| Bottleneck | Fixes |
|---|---|
| Input pipeline | more workers, pinned memory, prefetch, GPU decoding (DALI), better formats |
| Overhead (small kernels) | larger batches, **torch.compile**, CUDA graphs, fewer Python ops |
| Memory bandwidth | **fusion**, FlashAttention, lower precision, quantisation |
| Compute | tensor cores (BF16/FP8), good shapes (multiples of 8/64), efficient algorithms |
| Memory capacity | mixed precision, **activation checkpointing**, gradient accumulation, ZeRO/FSDP, paged KV cache |
| Communication | overlap, bucketing, gradient compression, topology-aware parallelism |

## [why] Why this matters for AI engineers

- GPU time is the dominant AI cost; 2× efficiency = half the bill.
- Many workloads run at 20–40% MFU; the gap is mostly fixable software issues.
- Memory optimisations determine what model sizes and batch sizes are feasible at all.

## [intuition] The intuition

A GPU is a factory with a huge assembly line (compute) fed by trucks (memory bandwidth) from a warehouse (HBM) and a port (CPU/data loading). Optimising means finding which is the bottleneck: idle line because trucks are late (memory-bound), because the port is slow (input-bound), or because the foreman gives tiny orders one at a time (launch overhead). Fusion is loading one truck with several orders instead of sending one truck per order.

## [technical] How it works

- **Mixed precision**: `torch.autocast(dtype=torch.bfloat16)`; FP32 master weights; FP16 needs GradScaler; FP8 (Transformer Engine) on Hopper.
- **torch.compile**: graph capture + Inductor fuses elementwise ops, generates Triton kernels; `mode="reduce-overhead"` uses CUDA graphs.
- **FlashAttention**: tiles attention in SRAM, never materialises N×N matrix → O(N) memory, 2–4× faster.
- **Activation checkpointing**: store a subset of activations; recompute others in backward (≈ +33% compute for √N memory with optimal checkpoints).
- **Gradient accumulation**: simulate large batches with small micro-batches.
- **LLM inference**: continuous batching, paged KV, KV quantisation, speculative decoding (expected tokens per verify step = (1 − α^(k+1))/(1 − α) for acceptance rate α and draft length k).

```pysnippet
import torch
model = torch.compile(model)                                    # fusion + reduced overhead
scaler = torch.amp.GradScaler(enabled=False)                    # not needed for bf16
for step, (x, y) in enumerate(loader):
    x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True) # pinned memory + async copy
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, y) / accum_steps
    loss.backward()
    if (step + 1) % accum_steps == 0:
        opt.step()
        opt.zero_grad(set_to_none=True)
# torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)  # activation checkpointing
# with torch.profiler.profile(activities=[...CPU, ...CUDA]) as prof: ...; print(prof.key_averages().table(sort_by="cuda_time_total"))
```

## [simple] A simple program to start with

A bigger batch uses the GPU better, until the memory is full.

```python
memory = 24            # GB on the GPU
model_size = 8         # GB
one_example = 0.5      # GB

free = memory - model_size
largest_batch = int(free / one_example)

print("Free memory:", free, "GB")
print("Largest batch:", largest_batch)
```

```output
Free memory: 16 GB
Largest batch: 32
```

**What it does:** The model itself needs 8 GB, so 16 GB are free for examples. If you go above 32, you get an "out of memory" error.

## [example] Worked example: MFU

A 7B model trains at 3,000 tokens/s per GPU. Training FLOPs ≈ 6 × params × tokens = 6 × 7e9 × 3,000 = 1.26e14 FLOP/s = 126 TFLOP/s. On an A100 (312 TFLOP/s BF16 peak), MFU = **40%**.

## [python_full] Full program (longer)

```python
import time
import numpy as np

rng = np.random.default_rng(0)
def bench(fn, reps=5):
    fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return min(t) * 1000

# 1) Fusion (CPU analogue): separate elementwise passes vs one fused expression with fewer temporaries
x = rng.normal(size=4_000_000).astype(np.float32)
out = np.empty_like(x)
def unfused():                                    # each op reads + writes the whole array
    a = x * 1.702
    b = 1 / (1 + np.exp(-a))
    return x * b        # GELU approx (x * sigmoid(1.702 x))
def fused_inplace():                              # reuse one buffer, fewer memory round trips
    np.multiply(x, -1.702, out=out)
    np.exp(out, out=out)
    np.add(out, 1, out=out)
    np.divide(x, out, out=out)
    return out
print(f"GELU unfused {bench(unfused):.1f} ms vs buffer-reusing {bench(fused_inplace):.1f} ms (same result: "
      f"{np.allclose(unfused(), fused_inplace(), atol=1e-5)}) - on GPUs, compilers fuse these into one kernel")

# 2) Batching: per-call overhead amortised (one large matmul vs many small ones)
W = rng.normal(size=(512, 512)).astype(np.float32)
reqs = rng.normal(size=(256, 512)).astype(np.float32)
t_loop = bench(lambda: [r @ W for r in reqs])
t_batch = bench(lambda: reqs @ W)
print(f"256 requests one-by-one {t_loop:.2f} ms vs one batched matmul {t_batch:.2f} ms -> {t_loop / t_batch:.0f}x")

# 3) Mixed precision numerics: fp16 overflow/underflow vs bf16-like range
grads = np.array([1e-8, 3e-5, 0.1, 70000.0])
with np.errstate(over="ignore"):
    print("\nfp16 cast of gradients", grads.tolist(), "->", grads.astype(np.float16).tolist())
def to_bf16(a):                                   # emulate bf16 by truncating float32 mantissa to 7 bits
    b = a.astype(np.float32).view(np.uint32) & 0xFFFF0000
    return b.view(np.float32)
print("bf16 (emulated) cast                  ->", [float(f"{v:.3g}") for v in to_bf16(grads)])
scaled = (grads[:2] * 1024).astype(np.float16).astype(np.float32) / 1024   # scale up before the cast, unscale in fp32
print("fp16 with loss scale 1024 recovers small grads:", [float(f"{v:.3g}") for v in scaled.astype(np.float64)])

# 4) Activation checkpointing trade-off for a 48-layer model (memory model)
layers, act_per_layer_gb = 48, 1.5
for every in (1, 4, 7, 12):
    stored = layers / every
    recompute_extra = 0 if every == 1 else 1 / 3          # ~1 extra forward of 3 passes
    peak = stored * act_per_layer_gb + every * act_per_layer_gb                    # checkpoints + one segment live
    label = "no checkpointing        " if every == 1 else f"checkpoint every {every:2d} layers"
    print(f"{label}: activation memory {peak:5.1f} GB, compute +{recompute_extra:.0%}")
print(f"best near every sqrt({layers}) = {layers ** 0.5:.1f} layers: memory ~ 2*sqrt(L) segments instead of L")

# 5) Speculative decoding: expected accepted tokens per large-model pass
print()
for alpha in (0.6, 0.8, 0.9):
    for k in (2, 4, 8):
        exp_tokens = (1 - alpha ** (k + 1)) / (1 - alpha)
        cost = 1 + k * 0.05                                                         # draft model costs 5% of target per token
        if k == 4 or alpha == 0.8:
            print(f"acceptance {alpha}, draft length {k}: {exp_tokens:.2f} tokens/verify, speed-up ~{exp_tokens / cost:.2f}x")

print(f"\nworked example MFU: {6 * 7e9 * 3000 / 312e12:.0%}")
```

## [mistakes] Common mistakes

- **Optimising without profiling** — guessing the bottleneck.
- **Hidden host syncs** (`.item()`, printing tensors, `.cpu()`) inside the training loop.
- **FP16 without loss scaling** (silent underflow) or assuming lower precision never affects quality.
- **Odd tensor shapes** that miss tensor-core-friendly multiples.
- **Tensor parallelism for small models** — communication overhead dominates.
- **Benchmarking without warm-up** (compilation, autotuning, caching distort first iterations).

## [summary] Key takeaways

- Profile first; classify the bottleneck (input, overhead, memory bandwidth, compute, communication).
- Mixed precision, fusion/compilation, FlashAttention and batching deliver most of the gains.
- Trade compute for memory with checkpointing; accumulate gradients for large effective batches.
- For LLM inference: continuous batching, paged and quantised KV cache, speculative decoding; track MFU and tokens per dollar.
