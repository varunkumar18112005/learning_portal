---
slug: distributed-training
summary: Distributed training spreads one training job across many GPUs or machines to train faster or fit larger models. Learn data parallelism (DDP and gradient all-reduce), sharded data parallelism (ZeRO stages and FSDP), tensor, pipeline, sequence and expert parallelism and how they combine (3D parallelism), the cost of communication (ring all-reduce and bandwidth), large-batch training (learning-rate scaling, warmup, gradient accumulation), fault tolerance with checkpointing, and tooling (torchrun, DeepSpeed, Megatron, Ray). Data-parallel SGD with simulated workers is shown to match single-worker training exactly, and ring all-reduce, per-GPU ZeRO memory and pipeline bubbles are computed.
difficulty: advanced
minutes: 50
prerequisites: [gpu-fundamentals, gradient-descent]
visualizations: [gradient-descent]
next: model-optimization
tags: [distributed training, data parallelism, ddp, fsdp, zero, deepspeed, tensor parallelism, pipeline parallelism, all reduce, nccl, gradient accumulation, megatron, torchrun]
practice:
  - q: "Why does synchronous data-parallel training produce the same result as single-GPU training with the global batch size?"
    solution: "Each worker computes gradients on its shard of the global batch. The loss is the mean over the batch, so averaging the workers' gradients (with equal shard sizes) via all-reduce gives exactly the gradient of the full batch. Every replica then applies the same update to identical weights and stays in sync. Differences only come from floating-point ordering and from batch-dependent layers like BatchNorm (use SyncBatchNorm)."
  - q: "Per-GPU memory for a 13B model with Adam mixed precision (16 B/param) across 8 GPUs, without activations: DDP vs ZeRO-1 vs ZeRO-3?"
    solution: "In total that's 13e9 × 16 = 208 GB. DDP replicates everything: 208 GB per GPU, which doesn't fit. ZeRO-1 shards only the optimizer states (12 of the 16 bytes): 13e9 × (4 + 12/8) = 71.5 GB per GPU. ZeRO-2 also shards gradients: 13e9 × (2 + 14/8) ≈ 48.8 GB. ZeRO-3/FSDP shards everything: 208/8 = 26 GB per GPU, plus temporary gathered layers and activations."
interview:
  - q: "You need to fine-tune a 70B model on a node of 8×80GB GPUs. What strategy do you use?"
    a: "Full fine-tuning needs about 70e9 × 16 B ≈ 1.1 TB for weights, gradients and Adam states, far beyond the node's 640 GB, even with sharding and before activations. Options: (1) Parameter-efficient fine-tuning: QLoRA (4-bit base ≈ 35–40 GB, plus LoRA adapters and their optimizer states) fits on one or a few GPUs; LoRA on a BF16 base (140 GB) with FSDP sharding across 8 GPUs, gradient checkpointing and FlashAttention. (2) Full fine-tuning across multiple nodes with FSDP/ZeRO-3 plus CPU or NVMe offload, or tensor parallelism within the node and data parallelism across nodes, at much higher cost. In practice, choose LoRA/QLoRA with FSDP. Tune micro-batch size and gradient accumulation to fill memory, use BF16, checkpoint regularly (sharded checkpoints), monitor MFU and loss, and validate on held-out tasks."
quiz:
  - kind: mcq
    prompt: "In data parallelism, after the backward pass workers:"
    options: ["Exchange model weights", "All-reduce (average) gradients so every replica applies the same update", "Send data to a parameter server only", "Do nothing"]
    answer: 1
    explanation: "NCCL ring/tree all-reduce."
  - kind: mcq
    prompt: "ZeRO-3 / FSDP shards:"
    options: ["Only data", "Parameters, gradients and optimizer states across data-parallel workers", "Only the learning rate", "The dataset labels"]
    answer: 1
    explanation: "Gathered just-in-time per layer."
  - kind: mcq
    prompt: "Pipeline parallelism's 'bubble' is:"
    options: ["A memory leak", "Idle time when pipeline stages wait for micro-batches at the start/end of each step", "A network error", "A type of attention"]
    answer: 1
    explanation: "More micro-batches shrink it."
---

## [overview] Ways to parallelise training

| Strategy | Splits | Communication | Use when |
|---|---|---|---|
| **Data parallel (DDP)** | the batch; full model copy per GPU | all-reduce gradients each step | model fits on one GPU |
| **Sharded DP (ZeRO-1/2/3, FSDP)** | optimizer states → grads → params | reduce-scatter + all-gather | model+states don't fit, but layers do |
| **Tensor parallel** | individual matmuls across GPUs | all-reduce inside each layer (needs NVLink) | huge layers; within a node |
| **Pipeline parallel** | layers into stages | activations between stages | very deep models; across nodes |
| **Sequence/context parallel** | the sequence dimension | attention communication | very long contexts |
| **Expert parallel** | MoE experts across GPUs | all-to-all token routing | mixture-of-experts |

Large LLM training combines them ("3D/4D parallelism"): TP within nodes, PP across nodes, DP/FSDP across replicas.

Tools: PyTorch **DDP**, **FSDP2**, `torchrun`; **DeepSpeed** (ZeRO, offload); **Megatron-LM/Core**; Hugging Face Accelerate; Ray Train; JAX `pjit`/sharding.

## [why] Why this matters for AI engineers

- Training and fine-tuning modern models rarely fits one GPU.
- Choosing the right strategy can be the difference between impossible, slow and efficient.
- Communication and memory trade-offs explain cluster design and costs.

## [intuition] The intuition

Data parallelism is a team of students each solving different practice problems, then averaging what they learned before the next round. Sharding is splitting the textbook so each student stores only some chapters and borrows the rest when needed. Pipeline parallelism is an assembly line where each worker handles a few layers; tensor parallelism is several workers lifting one heavy box together.

## [technical] How it works

### All-reduce cost

Ring all-reduce sends ≈ 2(N−1)/N × message size per GPU; time ≈ that / link bandwidth + latency terms. Overlap with backward pass via gradient buckets.

### Large batches

Global batch = micro-batch × accumulation steps × DP degree. Linear LR scaling with warmup (or LAMB/LARS for very large batches); watch generalisation.

### Pipeline bubble

With p stages and m micro-batches (GPipe/1F1B), bubble fraction ≈ (p − 1)/(m + p − 1).

### Fault tolerance

Periodic (sharded, async) checkpoints; elastic restarts (torchrun); deterministic data loaders that resume mid-epoch.

```pysnippet
# torchrun --nproc_per_node=8 train.py
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
dist.init_process_group("nccl")
rank = dist.get_rank()
torch.cuda.set_device(rank % torch.cuda.device_count())
model = DDP(MyModel().cuda())
sampler = torch.utils.data.distributed.DistributedSampler(dataset)          # each rank gets a distinct shard
loader = torch.utils.data.DataLoader(dataset, batch_size=32, sampler=sampler, num_workers=8, pin_memory=True)
for epoch in range(E):
    sampler.set_epoch(epoch)
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(model(x.cuda()), y.cuda())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
# FSDP2: from torch.distributed.fsdp import fully_shard; for block in model.layers: fully_shard(block); fully_shard(model)
```

## [simple] A simple program to start with

Share the data between several GPUs, then use the average of what they learned.

```python
data = [2, 4, 6, 8]
gpu1 = data[:2]
gpu2 = data[2:]

def average(numbers):
    return sum(numbers) / len(numbers)

result1 = average(gpu1)
result2 = average(gpu2)

print("GPU 1:", result1, " GPU 2:", result2)
print("Together:", average([result1, result2]))
print("One GPU alone:", average(data))
```

```output
GPU 1: 3.0  GPU 2: 7.0
Together: 5.0
One GPU alone: 5.0
```

**What it does:** Each GPU works on half of the data at the same time. When we combine the two results, we get the same answer as one GPU, in about half the time.

## [example] Worked example: scaling efficiency

1 GPU: 400 samples/s. 8 GPUs with DDP: 2,880 samples/s → speed-up 7.2× → scaling efficiency 90%. The missing 10% is communication not overlapped with compute plus stragglers.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(4096, 20))
w_true = rng.normal(size=20)
y = X @ w_true + rng.normal(0, 0.1, 4096)

def grad(w, Xb, yb):
    return 2 * Xb.T @ (Xb @ w - yb) / len(yb)

# 1) Single worker with global batch 256 vs 8 data-parallel workers with 32 each + all-reduce (averaging)
def train(n_workers, steps=200, global_batch=256, lr=0.05):
    w_replicas = [np.zeros(20) for _ in range(n_workers)]
    order = np.random.default_rng(1).permutation(len(y))
    for s in range(steps):
        idx = order[(s * global_batch) % len(y):(s * global_batch) % len(y) + global_batch]
        shards = np.array_split(idx, n_workers)                              # DistributedSampler: each worker gets a slice
        local = [grad(w_replicas[k], X[sh], y[sh]) for k, sh in enumerate(shards)]
        g = np.mean(local, axis=0)                                           # all-reduce (average)
        w_replicas = [w - lr * g for w in w_replicas]                        # identical update on every replica
    return w_replicas
single = train(1)[0]
dp = train(8)
print("8 replicas identical:", all(np.allclose(dp[0], r) for r in dp))
print(f"max |w_single - w_dp| = {np.abs(single - dp[0]).max():.2e}  (same math, only float rounding differs)")

# 2) Ring all-reduce: data each GPU sends and time on different links
def ring_allreduce_seconds(params, bytes_per=2, n=8, link_gbs=300, latency_us=10):
    msg = params * bytes_per
    sent = 2 * (n - 1) / n * msg
    return sent / (link_gbs * 1e9) + 2 * (n - 1) * latency_us * 1e-6
for name, gbs in [("NVLink (~300 GB/s/dir)", 300), ("PCIe 4 (~25 GB/s)", 25), ("100 Gb Ethernet (~12 GB/s)", 12)]:
    t = ring_allreduce_seconds(7e9, link_gbs=gbs)
    print(f"all-reduce 7B BF16 gradients over {name:26s}: {t:6.2f} s per step")

# 3) Per-GPU memory for model states (16 B/param split as 2 weights + 2 grads + 12 optimizer) across N GPUs
def per_gpu_gb(params, n, stage):
    w, g, o = 2 * params, 2 * params, 12 * params
    if stage == "DDP":
        return (w + g + o) / 1e9
    if stage == "ZeRO-1":
        return (w + g + o / n) / 1e9
    if stage == "ZeRO-2":
        return (w + (g + o) / n) / 1e9
    return (w + g + o) / n / 1e9                                               # ZeRO-3 / FSDP
print()
for P in (1.3e9, 13e9, 70e9):
    print(f"{P / 1e9:5.1f}B on 8 GPUs: " + ", ".join(f"{s} {per_gpu_gb(P, 8, s):6.1f} GB" for s in ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")))

# 4) Pipeline bubble fraction and gradient accumulation arithmetic
print()
for p, m in [(4, 4), (4, 16), (8, 32)]:
    print(f"pipeline {p} stages, {m:2d} micro-batches -> bubble {(p - 1) / (m + p - 1):.0%} idle")
micro, accum, dp_deg = 4, 16, 8
print(f"global batch = {micro} x {accum} accumulation x {dp_deg} GPUs = {micro * accum * dp_deg}")
print(f"worked example: 2880 / (8 x 400) = {2880 / (8 * 400):.0%} scaling efficiency")
```

## [mistakes] Common mistakes

- **Not using a DistributedSampler** (all ranks see the same data) or forgetting `set_epoch`.
- **Changing global batch size without adjusting LR/warmup.**
- **Tensor parallelism across slow inter-node links.**
- **Logging/checkpointing on every rank** (duplicate files, contention) — do it on rank 0 or use sharded checkpoints.
- **BatchNorm statistics per GPU** with tiny per-GPU batches (use SyncBN or LayerNorm).
- **No checkpoints** on long jobs — one node failure loses days.

## [summary] Key takeaways

- Data parallelism replicates the model and averages gradients — mathematically equivalent to large-batch training.
- ZeRO/FSDP shard states to fit bigger models; tensor/pipeline/sequence/expert parallelism split the model itself.
- Communication bandwidth (NVLink vs network) shapes which parallelism goes where.
- Manage global batch, LR scaling, bubbles, and fault tolerance; measure scaling efficiency.
