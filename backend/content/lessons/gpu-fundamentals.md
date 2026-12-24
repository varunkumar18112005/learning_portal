---
slug: gpu-fundamentals
summary: GPUs make modern AI possible. Learn how they work (thousands of cores executing in parallel; SMs, warps and tensor cores), the memory hierarchy and why memory bandwidth often matters more than FLOPs, numeric formats (FP32, TF32, BF16, FP16, FP8, INT8/INT4), the roofline model and arithmetic intensity, estimating memory for training and inference, the CUDA software stack, multi-GPU interconnects (NVLink, InfiniBand), and practical utilisation and profiling. The roofline model, memory estimators for training and LLM inference, and a decode-throughput bound are implemented, with CPU timings showing compute-bound vs memory-bound behaviour.
difficulty: intermediate
minutes: 45
prerequisites: [feedforward-networks, matrix-multiplication]
visualizations: []
next: distributed-training
tags: [gpu, cuda, tensor cores, memory bandwidth, hbm, roofline model, arithmetic intensity, bf16, fp8, vram estimation, nvlink, profiling, mixed precision]
practice:
  - q: "Estimate GPU memory to fully fine-tune a 7B-parameter model with Adam in mixed precision."
    solution: "A common rule is ~16 bytes per parameter for weights + gradients + Adam states: BF16 weights (2) + BF16 grads (2) + FP32 master weights (4) + Adam m and v (4 + 4) = 16 B. So 7e9 × 16 ≈ 112 GB, before activations. Activations depend on batch size and sequence length and are reduced by gradient checkpointing. That exceeds a single 80 GB GPU, so use multiple GPUs with ZeRO/FSDP sharding, 8-bit optimizers, or parameter-efficient fine-tuning (LoRA/QLoRA)."
  - q: "Why is LLM token generation (decode) usually memory-bandwidth bound?"
    solution: "Each generated token requires reading all model weights (and the KV cache) from GPU memory, but performs only about 2 FLOPs per parameter per token at batch size 1. Arithmetic intensity (FLOPs per byte) is ~1 for FP16, far below the GPU's compute-to-bandwidth ratio (hundreds of FLOPs/byte), so the GPU waits on memory. Batching many sequences reuses each weight read across requests, raising intensity and throughput, which is why continuous batching matters."
interview:
  - q: "A training job shows 35% GPU utilisation. How do you diagnose and improve it?"
    a: "Profile first (PyTorch Profiler or Nsight Systems; nvidia-smi and DCGM for utilisation, memory and power). Common causes: (1) a data pipeline bottleneck, where GPUs wait on CPU decoding and augmentation, so add DataLoader workers, pinned memory, prefetching, faster formats (WebDataset or Parquet), or GPU-side augmentation; (2) small batches or kernels with low arithmetic intensity, so increase batch size (with LR scaling or gradient accumulation), fuse operations, use torch.compile and FlashAttention; (3) precision, where FP32 leaves tensor cores idle, so use BF16/FP16 autocast or TF32; (4) host-device syncs (.item() calls, logging every step, CPU-GPU copies), so remove them; (5) communication overhead in multi-GPU runs, so overlap communication with compute, use NCCL with NVLink or InfiniBand, and tune bucket sizes; (6) excessive checkpointing or evaluation frequency. Measure throughput (samples/s, MFU) before and after each change."
quiz:
  - kind: mcq
    prompt: "Tensor cores accelerate:"
    options: ["Disk I/O", "Matrix multiply-accumulate in reduced precision (FP16/BF16/FP8/INT8)", "Networking", "Python interpretation"]
    answer: 1
    explanation: "Core of DL throughput."
  - kind: numeric
    prompt: "Inference memory for weights of a 13B model in FP16 (GB, decimal)?"
    answer: 26
    tolerance: 0.5
    explanation: "13e9 × 2 bytes."
  - kind: mcq
    prompt: "BF16 vs FP16: BF16 has:"
    options: ["More mantissa bits", "The same exponent range as FP32 (fewer mantissa bits), reducing overflow issues", "Less memory than FP8", "Integer values"]
    answer: 1
    explanation: "8 exponent bits; usually no loss scaling needed."
---

## [overview] What makes GPUs special?

CPUs have a few powerful cores optimised for latency; GPUs have **thousands of simpler cores** organised into **streaming multiprocessors (SMs)** executing groups of 32 threads (**warps**) in lockstep — ideal for the same operation on lots of data (matrix multiplications).

| Spec (illustrative, data-centre GPUs) | What it means |
|---|---|
| Dense BF16 tensor throughput (hundreds of TFLOPS to >1 PFLOPS) | peak math speed |
| HBM capacity (24–192 GB) | how big a model/batch fits |
| HBM bandwidth (1–8 TB/s) | how fast weights/activations stream |
| NVLink (hundreds of GB/s–1.8 TB/s) | GPU↔GPU within a node |
| PCIe / InfiniBand / RoCE | host and cross-node links |

Formats: FP32 (4 B), TF32 (FP32 storage, tensor-core math), **BF16**/FP16 (2 B), **FP8** (1 B, Hopper+), INT8/INT4 (quantised inference).

Software: CUDA → cuDNN/cuBLAS/NCCL → PyTorch/JAX → torch.compile/Triton kernels, FlashAttention, TensorRT.

## [why] Why this matters for AI engineers

- Choosing GPUs, batch sizes, precision and parallelism determines cost and feasibility.
- Most "it doesn't fit" and "it's slow" problems are memory and bandwidth problems.
- Back-of-envelope estimates prevent expensive trial and error.

## [intuition] The intuition

A CPU is a few brilliant chefs; a GPU is a stadium of line cooks who each do simple chopping very fast. The kitchen's bottleneck is often the conveyor belt bringing ingredients (memory bandwidth), not how fast cooks chop (FLOPs). Work that reuses each ingredient many times (big matrix multiplies) keeps cooks busy; work that touches each ingredient once (element-wise ops, LLM decoding at batch 1) leaves them waiting.

## [technical] How it works

### Roofline model

Attainable FLOP/s = min(peak FLOP/s, bandwidth × arithmetic intensity), with intensity = FLOPs / bytes moved. Ridge point = peak / bandwidth (e.g. 989 TFLOPS / 3.35 TB/s ≈ 295 FLOPs/byte).

- Matmul (n×n): 2n³ FLOPs over ~3n² × 2 bytes → intensity ≈ n/3 → large matmuls are compute-bound.
- Element-wise ops: ~1 FLOP per 4–8 bytes → memory-bound → fuse them.

### Memory estimates

- Inference weights: params × bytes/param (FP16: 2, INT8: 1, INT4: 0.5).
- KV cache: 2 × layers × kv_heads × head_dim × seq_len × batch × bytes.
- Training (mixed precision Adam): ~16 B/param + activations (∝ batch × seq × hidden × layers).

### Utilisation

MFU (model FLOPs utilisation) = achieved model FLOPs/s ÷ peak; 35–55% is good for large training.

```pysnippet
import torch
print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
torch.backends.cuda.matmul.allow_tf32 = True
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(x).loss
print(torch.cuda.max_memory_allocated() / 1e9, "GB peak")
# profiling: torch.profiler.profile(activities=[CPU, CUDA]) ; nsys profile python train.py ; nvidia-smi dmon
```

## [simple] A simple program to start with

A GPU is fast because it does very many small calculations at the same time.

```python
import math

calculations = 1000

def time_needed(workers):
    return math.ceil(calculations / workers)

print("CPU with 8 workers:", time_needed(8), "steps")
print("GPU with 1000 workers:", time_needed(1000), "step")
```

```output
CPU with 8 workers: 125 steps
GPU with 1000 workers: 1 step
```

**What it does:** A CPU has a few strong workers. A GPU has thousands of simple ones. Training a model is mostly multiplication that can be shared, so the GPU wins.

## [example] Worked example: decode speed bound

8B model in BF16 = 16 GB of weights. GPU bandwidth 3.35 TB/s → reading all weights takes 16/3350 s ≈ 4.8 ms → at batch 1, at most ~**209 tokens/s** per sequence (before KV cache reads and overheads). Batch 32 shares each read → up to ~32× the aggregate tokens/s until compute becomes the limit.

## [python_full] Full program (longer)

```python
import time
import numpy as np

# 1) Roofline: attainable performance vs arithmetic intensity (illustrative H100-class numbers)
PEAK_TFLOPS, BW_TBS = 989, 3.35
ridge = PEAK_TFLOPS / BW_TBS
def attainable(intensity):
    return min(PEAK_TFLOPS, BW_TBS * intensity)
ops = {"vector add (fp16)": 1 / 6, "layernorm": 1.0, "LLM decode, batch 1": 1.0, "LLM decode, batch 64": 64.0,
       "matmul 1024^3": 2 * 1024 ** 3 / (3 * 1024 ** 2 * 2), "matmul 8192^3": 2 * 8192 ** 3 / (3 * 8192 ** 2 * 2)}
print(f"ridge point: {ridge:.0f} FLOPs/byte")
for name, ai in ops.items():
    a = attainable(ai)
    print(f"  {name:22s} intensity {ai:8.1f} -> {a:7.1f} TFLOPS ({'compute' if ai >= ridge else 'memory'}-bound)")

# 2) Memory estimators
def inference_gb(params_b, bytes_per_param):
    return params_b * 1e9 * bytes_per_param / 1e9
def kv_cache_gb(layers, kv_heads, head_dim, seq, batch, bytes_=2):
    return 2 * layers * kv_heads * head_dim * seq * batch * bytes_ / 1e9
def training_gb(params_b, bytes_per_param=16):
    return params_b * bytes_per_param
print("\nweights only:", {f"{p}B": {fmt: round(inference_gb(p, b), 1) for fmt, b in [("fp16", 2), ("int8", 1), ("int4", 0.5)]} for p in (8, 13, 70)})
print(f"KV cache, 8B-class GQA model (32 layers, 8 kv heads x 128), 8k context x 16 seqs: {kv_cache_gb(32, 8, 128, 8192, 16):.1f} GB")
print(f"full fine-tune memory (weights+grads+Adam, no activations): 7B -> {training_gb(7):.0f} GB, 70B -> {training_gb(70):.0f} GB")

# 3) Decode throughput bound from bandwidth
weights_gb = inference_gb(8, 2)
for batch in (1, 8, 32):
    per_step_s = weights_gb / (BW_TBS * 1000)                          # memory time: read all weights once per step
    compute_s = batch * 2 * 8e9 / (PEAK_TFLOPS * 1e12)                  # compute time: 2 FLOPs/param/token
    tok_s = batch / max(per_step_s, compute_s)
    print(f"batch {batch:2d}: step >= {per_step_s * 1000:.2f} ms (weights read once per step) -> <= {tok_s:,.0f} tokens/s aggregate")

# 4) The same effect on this CPU: element-wise (memory-bound) vs matmul (compute-bound) achieved GFLOP/s
n = 1024
A = np.random.rand(n, n).astype(np.float32)
B = np.random.rand(n, n).astype(np.float32)
x = np.random.rand(8_000_000).astype(np.float32)
y = np.random.rand(8_000_000).astype(np.float32)
t = time.perf_counter()
[A @ B for _ in range(3)]
mm = 3 * 2 * n ** 3 / (time.perf_counter() - t) / 1e9
t = time.perf_counter()
[x + y for _ in range(10)]
add = 10 * len(x) / (time.perf_counter() - t) / 1e9
print(f"\nthis machine: matmul {mm:.1f} GFLOP/s vs vector add {add:.2f} GFLOP/s -> the add is limited by memory, not math")
```

## [mistakes] Common mistakes

- **Estimating only weights** and forgetting gradients, optimizer states, activations, KV cache.
- **Training in FP32** on tensor-core GPUs.
- **Data loading starving the GPU.**
- **Frequent `.item()`/CPU syncs** in the training loop.
- **Buying FLOPs when the workload is bandwidth-bound** (LLM serving).
- **CUDA/driver/framework version mismatches.**

## [summary] Key takeaways

- GPUs excel at parallel matrix math; tensor cores need reduced precision (BF16/FP16/FP8).
- The roofline model explains compute- vs memory-bound behaviour; LLM decode is bandwidth-bound unless batched.
- Estimate memory: inference = params × bytes (+ KV cache); full training ≈ 16 B/param + activations.
- Profile and fix data pipelines, precision, syncs and communication to raise utilisation.
