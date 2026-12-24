---
slug: model-optimization
summary: Model optimization makes models smaller, faster and cheaper to run while keeping accuracy. Learn the toolbox (quantization in post-training and quantization-aware forms, pruning both unstructured and structured, knowledge distillation, low-rank factorization, graph compilation and operator fusion with ONNX Runtime, TensorRT, OpenVINO and torch.compile, efficient architectures, caching and batching) and the methodology (profile first, set accuracy and latency budgets, measure on target hardware, validate after every change). Magnitude pruning, INT8 weight quantization, distillation with soft targets and low-rank compression are applied to a real classifier and the accuracy, size and speed trade-offs are measured.
difficulty: advanced
minutes: 50
prerequisites: [quantization, gpu-fundamentals]
visualizations: []
next: explainable-ai
tags: [model optimization, pruning, knowledge distillation, quantization, low rank factorization, onnx runtime, tensorrt, openvino, torch compile, operator fusion, edge deployment, latency]
practice:
  - q: "Unstructured vs structured pruning: which actually speeds up inference on standard hardware, and why?"
    solution: "Structured pruning removes whole neurons, channels, attention heads or layers, producing smaller dense matrices that run faster on any hardware. Unstructured pruning zeroes individual weights, giving sparse matrices that need specialised sparse kernels or hardware support (e.g. 2:4 structured sparsity on NVIDIA Ampere+) to gain speed. Otherwise the dense matmul still computes the zeros, and only compressed storage benefits."
  - q: "In knowledge distillation, why train the student on the teacher's soft probabilities (with temperature) rather than only hard labels?"
    solution: "Soft targets carry 'dark knowledge': the relative probabilities of wrong classes (a '7' that looks a bit like a '1') encode similarity structure that hard labels discard. A temperature T > 1 softens the distribution so that these small probabilities have meaningful gradients. The student learns a smoother function, often generalising better than training on labels alone at the same size. The loss is typically α·CE(hard) + (1 − α)·T²·KL(teacher_T || student_T)."
interview:
  - q: "A transformer classifier meets accuracy targets but has 120 ms p95 latency; the budget is 30 ms on CPU. What's your plan?"
    a: "Profile to see where time goes (tokenization, model, post-processing; per-op profile in ONNX Runtime). Quick wins: export to ONNX and run ONNX Runtime with graph optimisations (fusion of attention and LayerNorm), set thread counts correctly, use dynamic INT8 quantization of the linear layers (often 2–4× faster on CPU with less than 1 point of accuracy loss), cap the sequence length to what the data needs, and batch requests where latency allows. If that's not enough, distil into a smaller student (e.g. 6 layers, or a MiniLM-style model) using teacher soft labels on in-domain unlabelled data, then quantize the student. Structured pruning of attention heads or layers is another option. Validate accuracy on the full test set and slices after each step, and measure p95 on the production CPU type with realistic concurrency. Cache frequent inputs. Choose the combination that meets 30 ms with the smallest accuracy loss, documented in a trade-off table."
quiz:
  - kind: mcq
    prompt: "Knowledge distillation trains:"
    options: ["A bigger model from a smaller one", "A smaller student to mimic a larger teacher's outputs", "Two models jointly on different data", "Only the embedding layer"]
    answer: 1
    explanation: "e.g. DistilBERT."
  - kind: mcq
    prompt: "Operator fusion improves speed mainly by:"
    options: ["Changing the model's math", "Reducing memory reads/writes and kernel launch overhead between consecutive ops", "Adding layers", "Increasing precision"]
    answer: 1
    explanation: "Memory-bound ops benefit most."
  - kind: mcq
    prompt: "The first step in optimising a slow model service is:"
    options: ["Quantize everything", "Profile to find where time is spent and set budgets", "Buy bigger GPUs", "Rewrite in C++"]
    answer: 1
    explanation: "Measure before optimising."
---

## [overview] The optimization toolbox

| Technique | Size ↓ | Speed ↑ | Accuracy risk | Notes |
|---|---|---|---|---|
| **Quantization** (PTQ: dynamic/static; QAT; weight-only INT4/INT8, FP8) | 2–8× | 1.5–4× | low–medium | needs kernel/hardware support |
| **Pruning** (unstructured, structured, 2:4) | 2–10× | structured: yes; unstructured: needs sparse support | medium | usually followed by fine-tuning |
| **Distillation** | 2–10× | 2–10× | low–medium | needs training compute and data |
| **Low-rank factorization** (SVD, LoRA merge) | moderate | moderate | medium | good for big linear layers |
| **Compilation & fusion** (ONNX Runtime, TensorRT, OpenVINO, torch.compile, XLA) | – | 1.2–3× | none (numerical tolerance) | hardware-specific |
| **Efficient architectures** (MobileNet, EfficientNet, small LMs) | big | big | depends | choose early |
| **System-level** (batching, caching, KV cache, speculative decoding) | – | large | none | often the biggest win |

## [why] Why this matters for AI engineers

- Inference cost dominates the lifetime cost of successful models.
- Edge and mobile deployments have hard size/latency/power limits.
- Optimization done carelessly silently degrades quality — measurement discipline matters.

## [intuition] The intuition

A trained model is like a first-draft essay: correct but wordy. Quantization writes it with a smaller font (fewer bits), pruning deletes unnecessary words, distillation has a skilled writer produce a short summary that keeps the meaning, and compilation is a good typesetter that lays out the pages efficiently.

## [technical] How it works

- **Quantization**: map float weights/activations to integers with scale/zero-point; per-channel scales for weights; calibration data for static activation ranges; QAT simulates quantization during training.
- **Pruning**: remove smallest-magnitude weights (global or per layer) or lowest-importance channels/heads; iterative prune → fine-tune cycles; lottery-ticket insights.
- **Distillation**: $L = \alpha\,\text{CE}(y, s) + (1 - \alpha)\,T^2\,\text{KL}(\sigma(z_t/T)\,\|\,\sigma(z_s/T))$.
- **Low-rank**: replace W (m×n) with U (m×r) V (r×n) from truncated SVD → params r(m+n).
- **Compilation**: constant folding, fusion (matmul+bias+GELU), layout optimisation, kernel auto-tuning, static shapes.

```pysnippet
# PyTorch dynamic INT8 quantization of Linear layers (CPU)
qmodel = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
# ONNX Runtime with optimisations + quantization
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("model.onnx", "model.int8.onnx", weight_type=QuantType.QInt8)
sess = ort.InferenceSession("model.int8.onnx", providers=["CPUExecutionProvider"])
# torch.compile for GPU kernel fusion
fast = torch.compile(model, mode="max-autotune")
# structured pruning: torch.nn.utils.prune.ln_structured(layer, "weight", amount=0.3, n=2, dim=0)
```

## [simple] A simple program to start with

Many weights are almost zero. Remove them, and the model gets smaller.

```python
weights = [0.9, 0.01, -0.7, 0.02, -0.03, 0.5]

pruned = [w if abs(w) > 0.1 else 0 for w in weights]
print("After pruning:", pruned)
print("Zeros:", pruned.count(0), "of", len(pruned))

inputs = [1, 1, 1, 1, 1, 1]
print("Answer before:", round(sum(w * x for w, x in zip(weights, inputs)), 2))
print("Answer after:", round(sum(w * x for w, x in zip(pruned, inputs)), 2))
```

```output
After pruning: [0.9, 0, -0.7, 0, 0, 0.5]
Zeros: 3 of 6
Answer before: 0.7
Answer after: 0.7
```

**What it does:** Half of the weights became 0 and the answer did not change. This is called **pruning**.

## [example] Worked example: size budget

A 110M-parameter FP32 model = 440 MB. Dynamic INT8 → ~110 MB. Distil to a 6-layer student (66M) and quantize → ~66 MB — a 6.7× reduction, typically retaining 95–97% of the teacher's accuracy on in-domain tasks.

## [python_full] Full program (longer)

```python
import time, warnings
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
teacher = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=400, random_state=0).fit(Xtr, ytr)
W = [w.copy() for w in teacher.coefs_]
B = [b.copy() for b in teacher.intercepts_]

def forward(Ws, Bs, A):
    for i, (w, b) in enumerate(zip(Ws, Bs)):
        A = A @ w + b
        if i < len(Ws) - 1:
            A = np.maximum(A, 0)
    return A
acc = lambda Ws, Bs: float(np.mean(forward(Ws, Bs, Xte).argmax(1) == yte))
n_params = sum(w.size + b.size for w, b in zip(W, B))
print(f"teacher: {n_params:,} params, {n_params * 4 / 1024:.0f} KB fp32, accuracy {acc(W, B):.3f}")

# 1) Global magnitude pruning (unstructured)
print("\nmagnitude pruning (no fine-tuning):")
for sparsity in (0.5, 0.8, 0.9, 0.95):
    thr = np.quantile(np.abs(np.concatenate([w.ravel() for w in W])), sparsity)
    Wp = [np.where(np.abs(w) >= thr, w, 0) for w in W]
    print(f"  {sparsity:.0%} of weights zeroed -> accuracy {acc(Wp, B):.3f}")

# 2) Structured pruning: drop hidden units with the smallest outgoing weight norms (actually shrinks the matrices)
print("\nstructured pruning of layer-1 units (matrices really get smaller):")
for keep in (128, 64, 32):
    imp = np.linalg.norm(W[0], axis=0) * np.linalg.norm(W[1], axis=1)
    idx = np.argsort(-imp)[:keep]
    Ws = [W[0][:, idx], W[1][idx], W[2]]
    Bs = [B[0][idx], B[1], B[2]]
    print(f"  keep {keep:3d}/256 units -> {sum(w.size for w in Ws):,} weights, accuracy {acc(Ws, Bs):.3f}")

print("  (pruning without fine-tuning; a short fine-tune after pruning normally recovers much of the loss)")

# 3) Post-training INT8 weight quantization (per-output-channel symmetric)
def quantize(w):
    scale = np.abs(w).max(axis=0, keepdims=True) / 127
    q = np.round(w / scale).astype(np.int8)
    return q, scale
Wq = [quantize(w) for w in W]
Wdq = [q.astype(np.float32) * s for q, s in Wq]
print(f"\nINT8 weights: {sum(q.size for q, _ in Wq) / 1024:.0f} KB (vs {sum(w.size for w in W) * 4 / 1024:.0f} KB), accuracy {acc(Wdq, B):.3f}, "
      f"max weight error {max(np.abs(w - d).max() for w, d in zip(W, Wdq)):.4f}")

# 4) Low-rank factorization of the first layer (64x256) via truncated SVD
U, S, Vt = np.linalg.svd(W[0], full_matrices=False)
for r in (32, 16, 8):
    W0 = (U[:, :r] * S[:r]) @ Vt[:r]
    print(f"rank {r:2d}: layer-1 params {r * (64 + 256):,} vs {64 * 256:,}, accuracy {acc([W0, W[1], W[2]], B):.3f}")

# 5) Distillation: small student (32 units) trained on hard labels vs on teacher soft labels (T=4) on extra unlabelled data
def softmax(z, T=1):
    z = z / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
X_unlab = np.clip(Xtr[rng.integers(0, len(Xtr), 3000)] + rng.normal(0, 0.15, (3000, 64)), 0, 1)   # 'unlabelled' in-domain data
soft = softmax(forward(W, B, X_unlab), T=4)
def train_student(X_, targets, epochs=300, lr=0.5, h=32, T=1.0):
    r = np.random.default_rng(0)
    w1 = r.normal(0, 0.1, (64, h))
    b1 = np.zeros(h)
    w2 = r.normal(0, 0.1, (h, 10))
    b2 = np.zeros(10)
    for _ in range(epochs):
        a = np.maximum(X_ @ w1 + b1, 0)
        p = softmax(a @ w2 + b2, T)
        d2 = (p - targets) / len(X_)
        d1 = (d2 @ w2.T) * (a > 0)
        w2 -= lr * a.T @ d2
        b2 -= lr * d2.sum(0)
        w1 -= lr * X_.T @ d1
        b1 -= lr * d1.sum(0)
    return [w1, w2], [b1, b2]
onehot = np.eye(10)[ytr]
s_hard = train_student(Xtr, onehot)
s_soft = train_student(np.r_[Xtr, X_unlab], np.r_[onehot, soft], T=4)
print(f"\nstudent (32 hidden units, {64 * 32 + 32 + 32 * 10 + 10:,} params): hard labels {acc(*s_hard):.3f} | "
      f"distilled from teacher on labelled+unlabelled data {acc(*s_soft):.3f} | teacher {acc(W, B):.3f}")

print("the student is 21x smaller; on an easy task like digits it does well even without distillation -")
print("the soft-label gain (+0.002 here) is small, and it grows on harder tasks with more inter-class similarity")

# 6) Speed: distilled student vs teacher (batch of 10,800 rows, this CPU)
big = np.tile(Xte, (20, 1))
for name, (Ws, Bs) in {"teacher": (W, B), "student": s_soft}.items():
    t = time.perf_counter()
    [forward(Ws, Bs, big) for _ in range(5)]
    print(f"{name:8s} {(time.perf_counter() - t) / 5 * 1000:6.1f} ms per {len(big):,} predictions")
```

## [mistakes] Common mistakes

- **Optimising before profiling**; optimising the wrong stage (tokenization, I/O).
- **Measuring speed on a different machine** than production.
- **Unstructured sparsity expecting speed-ups** on hardware without sparse kernels.
- **Validating only overall accuracy** after compression — check slices and calibration.
- **Calibrating static quantization on unrepresentative data.**
- **Forgetting numerical parity tests** after compilation/export.

## [summary] Key takeaways

- Toolbox: quantization, pruning, distillation, low-rank factorization, compilation/fusion, efficient architectures, system-level batching/caching.
- Structured pruning, quantization with kernel support, and distillation give real speed-ups.
- Profile first, set budgets, measure on target hardware, and validate accuracy after every step.
- Combine techniques (distil → quantize → compile) for the largest gains.
