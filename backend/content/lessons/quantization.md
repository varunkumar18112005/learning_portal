---
slug: quantization
summary: Quantisation stores and computes model weights (and sometimes activations and the KV cache) in fewer bits, cutting memory 2–8× and speeding up inference. Learn scales and zero-points, symmetric and asymmetric schemes, per-tensor, per-channel and group-wise granularity, why activation outliers break naive int8, and the main methods (LLM.int8, SmoothQuant, GPTQ, AWQ, GGUF k-quants, FP8). It also covers post-training quantisation versus quantisation-aware training and how to evaluate quality loss, measured in code.
difficulty: advanced
minutes: 45
prerequisites: [llm-architecture, lora]
visualizations: []
next: prompt-engineering
tags: [quantization, int8, int4, fp8, gptq, awq, smoothquant, gguf, llama.cpp, per-channel, group-wise, ptq, qat, kv cache quantization]
practice:
  - q: "Quantise the values [−0.8, 0.1, 0.4, 1.6] to symmetric int8. What is the scale, and what do 0.4 and 0.1 become?"
    solution: "scale = max|w| / 127 = 1.6/127 = 0.0126. 0.4 → round(0.4/0.0126) = round(31.75) = 32 → dequantised 32 × 0.0126 = 0.403. 0.1 → round(7.94) = 8 → 0.101. The largest absolute value sets the scale, so one outlier makes every other value coarser."
  - q: "Why does group-wise quantisation (e.g. a group size of 128) beat per-tensor scaling at 4 bits?"
    solution: "With only 16 levels, a single scale for the whole tensor is dominated by its largest values, so most weights fall into a few levels near zero. Separate scales for each group of 128 weights adapt to local ranges and limit the damage an outlier does to its own group. The cost is storing one scale (and zero point) per group, about 0.125–0.25 extra bits per weight."
  - q: "When would you choose AWQ or GPTQ over bitsandbytes NF4, and GGUF over both?"
    solution: "AWQ and GPTQ are calibrated post-training 4-bit methods with fast GPU kernels, suited to production GPU serving (vLLM, TGI) with good accuracy. bitsandbytes NF4 needs no calibration and is convenient for QLoRA training and quick experiments, but inference is slower. GGUF (llama.cpp) targets CPU, Apple Silicon and edge devices, with mixed-precision k-quants (Q4_K_M, Q5_K_M and others) — choose it for local and desktop deployment."
interview:
  - q: "Explain the activation outlier problem in LLM quantisation and how SmoothQuant and AWQ address it."
    a: "Above ~6.7B parameters, a few hidden dimensions develop activations 10–100× larger than the rest. With per-tensor int8 activation quantisation, the scale is set by those outliers, so all other channels lose precision and accuracy collapses. LLM.int8 handles them with mixed precision: outlier columns stay in fp16 and the rest go to int8. SmoothQuant migrates the difficulty from activations to weights with a per-channel scale s: X·W = (X/s)·(s·W), choosing s = max|X|^α / max|W|^(1−α) so both are easy to quantise, enabling W8A8. AWQ (weight-only) observes that a small fraction of weight channels matter most — those multiplying large activations — and scales them up before quantisation to protect them, using calibration data and no back-propagation. GPTQ instead quantises weights column by column, using second-order (Hessian) information to update the remaining weights and compensate for each rounding error."
quiz:
  - kind: numeric
    prompt: "Memory (GB) of a 70B model's weights at 4 bits (ignore scale overhead)?"
    answer: 35
    tolerance: 0.5
    explanation: "70e9 × 0.5 bytes."
  - kind: mcq
    prompt: "Per-channel quantisation means:"
    options: ["One scale for the whole tensor", "One scale per output channel (row)", "No scales", "Quantising only biases"]
    answer: 1
    explanation: "Finer granularity, better accuracy."
  - kind: mcq
    prompt: "GPTQ compensates for rounding error by:"
    options: ["Retraining the whole model", "Updating not-yet-quantised weights using second-order information", "Ignoring outliers", "Using larger vocabularies"]
    answer: 1
    explanation: "Optimal Brain Quantisation lineage."
  - kind: mcq
    prompt: "Quantisation-aware training differs from PTQ by:"
    options: ["Not using data", "Simulating quantisation during training so weights adapt", "Using fp32 at inference", "Only working for CNNs"]
    answer: 1
    explanation: "Fake-quant with straight-through estimator."
---

## [overview] What is quantisation?

**Quantisation** maps high-precision numbers to a small set of levels:

$$q = \text{clip}\Big(\text{round}\big(\tfrac{x}{s}\big) + z, \; q_{min}, q_{max}\Big), \qquad \hat x = s\,(q - z)$$

| Format | Bits | Typical use |
|---|---|---|
| fp32 / bf16 / fp16 | 32 / 16 | training, reference inference |
| FP8 (E4M3/E5M2) | 8 | H100+/MI300 inference and training |
| int8 (W8A8, W8A16) | 8 | server inference |
| int4 / NF4 (W4A16) | 4 | GPTQ, AWQ, QLoRA, GGUF Q4 |
| 2–3 bit | 2–3 | research, extreme edge (quality drops) |

Design axes: **what** (weights, activations, KV cache), **granularity** (per-tensor, per-channel, group-wise), **symmetric vs asymmetric**, **PTQ vs QAT**, **calibration data**.

## [why] Why this matters for AI engineers

- Quantisation decides **which GPU (or laptop) can run a model** and how many users it serves: a 70B model needs 140 GB in bf16 but ~40 GB in 4-bit.
- Decode is memory-bandwidth-bound — fewer bytes per weight ⇒ **faster tokens/s**.
- Choosing a format (AWQ, GPTQ, GGUF, FP8) and **validating quality loss** is routine deployment work.

## [intuition] The intuition

Quantisation is like describing heights with a ruler marked only in whole centimetres instead of micrometres — good enough for most purposes, and much shorter to write down. Trouble starts when one value is enormous (a giant in the room): if the ruler must stretch to fit the giant, the marks become so far apart that everyone else looks the same height. Good methods use separate rulers for different groups, or handle the giants specially.

## [technical] How it works

### Granularity and overhead

Group-wise int4 with group 128 and an fp16 scale costs 4 + 16/128 = 4.125 bits/weight (+ zero points if asymmetric).

### Methods

| Method | Type | Idea |
|---|---|---|
| LLM.int8 | W8A8 mixed | outlier columns in fp16 |
| SmoothQuant | W8A8 | shift scale from activations to weights |
| GPTQ | W4A16 PTQ | column-wise rounding with Hessian error compensation |
| AWQ | W4A16 PTQ | protect salient channels using activation statistics |
| bitsandbytes NF4 | W4A16 | normal-quantile levels, no calibration |
| GGUF k-quants | mixed 2–8 bit | super-blocks with nested scales; CPU/Metal |
| FP8 | W8A8 float | hardware native, minimal loss |
| KV-cache int8/FP8 | cache | more concurrent context |

### Evaluation

Perplexity on held-out text, downstream task accuracy (your evals!), long-context and reasoning checks (often most sensitive), latency/throughput on the target hardware.

```pysnippet
# AWQ via vLLM serving and GGUF via llama.cpp
from vllm import LLM
llm = LLM(model="Qwen/Qwen2.5-7B-Instruct-AWQ", quantization="awq")
# llama.cpp:  ./llama-quantize model-f16.gguf model-Q4_K_M.gguf Q4_K_M  &&  ./llama-cli -m model-Q4_K_M.gguf -p "Hello"
```

## [simple] A simple program to start with

Quantization stores numbers with less detail, to save space.

```python
weights = [0.813, -0.402, 0.118]

largest = max(abs(w) for w in weights)
small = [round(w / largest * 127) for w in weights]        # whole numbers
back = [round(s / 127 * largest, 3) for s in small]

print("Original:", weights)
print("Stored as:", small)
print("Read back:", back)
```

```output
Original: [0.813, -0.402, 0.118]
Stored as: [127, -63, 18]
Read back: [0.813, -0.403, 0.115]
```

**What it does:** A whole number from -127 to 127 needs only 1 byte instead of 4. When we read the numbers back, they are almost the same. The model is 4 times smaller.

## [example] Worked example: int8 with an outlier

Weights [−0.8, 0.1, 0.4, 1.6], symmetric int8: s = 1.6/127 = 0.0126 → codes [−63, 8, 32, 127] → dequantised [−0.794, 0.101, 0.403, 1.600]; max error ≈ 0.006.
In 4-bit (levels −7..7): s = 1.6/7 = 0.229 → codes [−4, 0, 2, 7] (−3.5 rounds to the even −4) → [−0.914, 0, 0.457, 1.6]: 0.1 vanishes to 0 — this is why 4-bit needs small groups and smart methods.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)

def quantise(w, bits, axis=None, group=None):
    """Symmetric quantise-dequantise. axis=1 -> per-row scale; group -> scales per group of columns."""
    qmax = 2 ** (bits - 1) - 1
    if group:
        rows, cols = w.shape
        g = w.reshape(rows, cols // group, group)
        s = np.abs(g).max(-1, keepdims=True) / qmax
        return (np.clip(np.round(g / np.where(s == 0, 1, s)), -qmax, qmax) * s).reshape(rows, cols)
    s = np.abs(w).max(axis=axis, keepdims=axis is not None) / qmax
    return np.clip(np.round(w / s), -qmax, qmax) * s

# Worked example
w = np.array([-0.8, 0.1, 0.4, 1.6])
print("int8:", quantise(w, 8).round(3), "| int4:", quantise(w, 4).round(3))

# 1) Granularity matters: weights with a few outlier rows/values, like real LLM layers
W = rng.normal(0, 0.02, (512, 1024))
W[rng.choice(512, 4)] *= 15
W[rng.integers(0, 512, 40), rng.integers(0, 1024, 40)] = 0.5
X = rng.normal(size=(64, 1024))
Y = X @ W.T
print(f"\n{'scheme':28s} {'int8 output error':>17s} {'int4 output error':>18s}")
for name, kw in [("per-tensor", {}), ("per-channel (row)", {"axis": 1}), ("group-wise (g=128)", {"group": 128}), ("group-wise (g=32)", {"group": 32})]:
    errs = [np.linalg.norm(X @ quantise(W, b, **kw).T - Y) / np.linalg.norm(Y) for b in (8, 4)]
    print(f"{name:28s} {errs[0]:17.4f} {errs[1]:18.4f}")

# 2) Activation outliers and SmoothQuant: X W = (X / s)(s W)
Xa = rng.normal(size=(256, 512))
Xa[:, :4] *= 60                         # 4 outlier channels, like LLM activations
Wa = rng.normal(0, 0.05, (512, 256))
ref = Xa @ Wa
def w8a8(X, W):
    return quantise(X, 8) @ quantise(W, 8, axis=0)                        # per-tensor activations, per-column weights
err_naive = np.linalg.norm(w8a8(Xa, Wa) - ref) / np.linalg.norm(ref)
s = np.sqrt(np.abs(Xa).max(0) / np.abs(Wa).max(1))                       # alpha = 0.5
err_smooth = np.linalg.norm(w8a8(Xa / s, Wa * s[:, None]) - ref) / np.linalg.norm(ref)
print(f"\nW8A8 with activation outliers: naive error {err_naive:.4f}, SmoothQuant error {err_smooth:.4f}")

# 3) End-to-end: quantise a trained network's weights and measure accuracy
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, random_state=0)
mlp = MLPClassifier(hidden_layer_sizes=(128,), max_iter=400, random_state=0).fit(Xtr, ytr)
original = [c.copy() for c in mlp.coefs_]
print(f"\nfp64 accuracy: {mlp.score(Xte, yte):.3f}")
for bits in [8, 4, 3, 2]:
    for name, kw in [("per-tensor", {}), ("per-channel", {"axis": 0})]:
        mlp.coefs_ = [quantise(c, bits, **kw) for c in original]
        print(f"  {bits}-bit {name:11s}: accuracy {mlp.score(Xte, yte):.3f}")
mlp.coefs_ = original

# 4) Memory for a 70B model
for name, bits in [("bf16", 16), ("int8", 8), ("int4 g128 (+fp16 scales)", 4 + 16 / 128), ("Q2-ish", 2.6)]:
    print(f"70B in {name:26s}: {70e9 * bits / 8 / 1e9:6.1f} GB")
```

## [mistakes] Common mistakes

- **Judging quantised models by perplexity alone** — test your actual tasks, especially reasoning, code and long context.
- **Per-tensor 4-bit** — use group-wise or a calibrated method.
- **Calibration data unlike production** (e.g. English-only calibration for a multilingual app).
- **Assuming quantisation always speeds things up** — without proper kernels, dequantisation overhead can make it slower; batch-heavy workloads can be compute-bound.
- **Stacking lossy steps** (quantised base + merged LoRA + quantised KV cache) without re-evaluating.

## [summary] Key takeaways

- Quantisation maps values to few levels with a scale (and zero point); granularity is crucial.
- Weight-only int4 (GPTQ, AWQ, NF4, GGUF) is the common deployment default; FP8/int8 W8A8 for high-throughput servers.
- Activation outliers break naive int8; mixed precision, SmoothQuant and AWQ handle them.
- Always measure task quality and real latency on your hardware before shipping.
