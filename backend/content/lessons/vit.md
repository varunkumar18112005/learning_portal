---
slug: vit
summary: Vision Transformers (ViT) apply the transformer architecture to images by splitting them into patches and treating the patches as tokens. Learn patch embedding, the CLS token and position embeddings, self-attention over patches and its quadratic cost, why ViTs need large-scale pretraining or strong regularisation (weak inductive bias), and the family of variants (DeiT, Swin with windowed attention, hierarchical ViTs, ConvNeXt as the CNN response). Also covered are self-supervised pretraining (MAE, DINO), fine-tuning (resolution change with position-embedding interpolation), and when to choose ViTs over CNNs. Patchify, embedding, attention and the cost formulas are implemented in NumPy.
difficulty: advanced
minutes: 45
prerequisites: [self-attention, cnn]
visualizations: [attention]
next: image-embeddings
tags: [vision transformer, vit, patch embedding, cls token, position embedding, swin transformer, deit, mae, dino, self-attention, inductive bias]
practice:
  - q: "How many tokens does ViT-B/16 process for a 224×224 image, and what changes at 384×384?"
    solution: "With 16×16 patches, 224/16 = 14, so 14×14 = 196 patch tokens, plus 1 CLS token = 197. At 384: 24×24 = 576 patches + 1 = 577 tokens. Attention cost grows with the token count squared (about 8.6× more for attention). The learned position embeddings (14×14) must be interpolated to 24×24 when fine-tuning at higher resolution."
  - q: "Why do ViTs typically need more data than CNNs to train from scratch?"
    solution: "CNNs build in inductive biases (locality from small kernels, translation equivariance from weight sharing, and hierarchy from pooling), so they learn efficiently from less data. ViTs make few spatial assumptions: every patch can attend to every other from layer one, and spatial structure must be learned from data. With ImageNet-1k alone, early ViTs underperformed ResNets; with large pretraining (ImageNet-21k, JFT) or strong augmentation and distillation (DeiT), or self-supervision (MAE, DINO), they match or exceed CNNs and scale better."
interview:
  - q: "When would you choose a ViT vs a CNN for a production vision system?"
    a: "Choose a ViT (or a hybrid) when a strong pretrained checkpoint exists (CLIP, DINOv2, SigLIP or EVA), when you need transferable general-purpose features (retrieval, zero-shot, multimodal), when global context matters, or when data and compute are plentiful. ViTs scale well, and the same backbone serves many tasks. Choose CNNs (ConvNeXt, EfficientNet or MobileNet) for small datasets trained from scratch, for edge devices with strict latency or memory limits and mature INT8 toolchains, and for high-resolution dense tasks where quadratic attention is costly (unless you use windowed or hierarchical ViTs like Swin). Benchmark both on your data and target hardware. Accuracy differences at a given compute budget are often small; deployment constraints and pretrained-weight availability usually decide."
quiz:
  - kind: numeric
    prompt: "Number of 16×16 patches in a 224×224 image?"
    answer: 196
    tolerance: 0
    explanation: "14 × 14."
  - kind: mcq
    prompt: "Swin Transformer reduces attention cost by:"
    options: ["Removing attention", "Computing attention within local (shifted) windows", "Using larger patches only", "Pruning the CLS token"]
    answer: 1
    explanation: "Linear in image size."
  - kind: mcq
    prompt: "MAE (masked autoencoder) pretraining:"
    options: ["Classifies ImageNet labels", "Masks a large fraction of patches and reconstructs their pixels", "Uses text captions", "Detects objects"]
    answer: 1
    explanation: "Self-supervised; ~75% masking."
---

## [overview] What is a Vision Transformer?

ViT ("An Image is Worth 16×16 Words", 2020):

1. Split image (H×W×3) into P×P patches → $N = HW/P^2$ patches.
2. Flatten each patch and project linearly to D dims (equivalently a conv with kernel = stride = P).
3. Prepend a learnable **[CLS]** token; add **position embeddings**.
4. Stack L transformer encoder blocks (multi-head self-attention + MLP, pre-LayerNorm, residuals).
5. Classify from the final CLS token (or mean-pooled patch tokens).

| Model | Key idea |
|---|---|
| ViT-B/16, L/16, H/14 | plain transformer; big pretraining |
| DeiT | data-efficient training, distillation token |
| Swin | hierarchical, shifted-window attention → dense tasks |
| MAE, BEiT | masked image modelling pretraining |
| DINO / DINOv2 | self-distillation; excellent frozen features |
| CLIP / SigLIP ViTs | image–text contrastive pretraining |
| ConvNeXt | CNN modernised with ViT design choices |

## [why] Why this matters for AI engineers

- Most modern vision foundation models (CLIP, DINOv2, SAM encoders, multimodal LLM vision towers) are ViTs.
- Understanding tokens per image explains compute, memory and resolution trade-offs (also for VLM image token counts).
- Choosing ViT vs CNN is a frequent architecture decision.

## [intuition] The intuition

Cut a photo into a grid of small tiles, describe each tile as a vector, and let every tile "talk" to every other tile through attention. A tile showing a wheel can look across the image and notice tiles showing windows and doors — together, "car". Unlike a CNN, nothing forces tiles to focus on neighbours first; the model learns which tiles matter.

## [technical] How it works

- Patch embedding: $z_0 = [x_{cls}; x_1 E; \ldots; x_N E] + E_{pos}$, $E \in \mathbb{R}^{(P^2 C) \times D}$.
- Block: $z' = z + \text{MSA}(\text{LN}(z))$, $z'' = z' + \text{MLP}(\text{LN}(z'))$.
- Cost per layer: attention $O(N^2 D)$, MLP $O(N D^2)$. Doubling resolution → 4× tokens → 16× attention FLOPs.
- Resolution change: bicubic-interpolate the 2D position-embedding grid.
- Regularisation for smaller data: RandAugment, mixup/cutmix, stochastic depth, label smoothing, distillation.

```pysnippet
import timm, torch
model = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=10)
x = torch.randn(2, 3, 224, 224)
tokens = model.forward_features(x)             # (2, 197, 768): CLS + 196 patch tokens
logits = model.forward_head(tokens)
# self-supervised features: torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
```

## [simple] A simple program to start with

A Vision Transformer cuts a picture into squares and reads them like words.

```python
import numpy as np

picture = np.arange(16).reshape(4, 4)
print(picture)

for row in range(0, 4, 2):
    for column in range(0, 4, 2):
        patch = picture[row:row + 2, column:column + 2]
        print("patch:", patch.flatten())
```

```output
[[ 0  1  2  3]
 [ 4  5  6  7]
 [ 8  9 10 11]
 [12 13 14 15]]
patch: [0 1 4 5]
patch: [2 3 6 7]
patch: [ 8  9 12 13]
patch: [10 11 14 15]
```

**What it does:** A 4 × 4 picture becomes 4 patches of 2 × 2. Each patch is a short list of numbers, and the list of patches is like a sentence with 4 words.

## [example] Worked example: ViT-B/16 parameter count

D = 768, 12 layers, MLP 3072. Per layer: attention 4·768² ≈ 2.36M; MLP 2·768·3072 ≈ 4.72M → ≈ 7.08M; ×12 ≈ **85M**; patch embedding 16·16·3·768 ≈ 0.59M → about **86M** total (matching the reported ~86M).

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)

# 1) Patchify an image and embed patches
def patchify(img, P):
    H, W, C = img.shape
    assert H % P == 0 and W % P == 0
    return img.reshape(H // P, P, W // P, P, C).transpose(0, 2, 1, 3, 4).reshape(-1, P * P * C)
img = rng.random((224, 224, 3))
patches = patchify(img, 16)
D = 64
E = rng.normal(0, 0.02, (patches.shape[1], D))
cls = rng.normal(0, 0.02, (1, D))
pos = rng.normal(0, 0.02, (patches.shape[0] + 1, D))
tokens = np.vstack([cls, patches @ E]) + pos
print("patches", patches.shape, "-> tokens", tokens.shape)

# 2) Patch embedding == a convolution with kernel = stride = P (check on one patch)
conv_out_first = (img[:16, :16].reshape(-1) @ E)
print("linear projection of patch 0 equals the conv output at (0,0):", bool(np.allclose(conv_out_first, (patches @ E)[0])))

# 3) Multi-head self-attention over tokens
def mhsa(x, heads=4):
    N, D = x.shape
    d = D // heads
    Wq, Wk, Wv, Wo = (rng.normal(0, D ** -0.5, (D, D)) for _ in range(4))
    q, k, v = (x @ W for W in (Wq, Wk, Wv))
    outs, attn_maps = [], []
    for h in range(heads):
        s = slice(h * d, (h + 1) * d)
        a = q[:, s] @ k[:, s].T / np.sqrt(d)
        a = np.exp(a - a.max(1, keepdims=True))
        a /= a.sum(1, keepdims=True)
        attn_maps.append(a)
        outs.append(a @ v[:, s])
    return np.hstack(outs) @ Wo, np.array(attn_maps)
out, maps = mhsa(tokens)
print("attention maps per head:", maps.shape, "(heads, tokens, tokens); CLS row sums to", round(float(maps[0, 0].sum()), 3))

# 4) Tokens and cost vs resolution and patch size
print(f"\n{'image':>6s} {'patch':>5s} {'tokens':>7s} {'attn FLOPs/layer (D=768)':>26s} {'MLP FLOPs/layer':>16s}")
for res, P in [(224, 16), (384, 16), (224, 14), (224, 32), (518, 14)]:
    N = (res // P) ** 2 + 1
    print(f"{res:6d} {P:5d} {N:7d} {2 * 2 * N * N * 768 / 1e9:24.2f} G {2 * 2 * N * 768 * 3072 / 1e9:14.2f} G")
print(f"384 vs 224 attention cost ratio: {(577 / 197) ** 2:.1f}x")
print("the MLP still dominates at these sizes, but attention grows as N^2: 6% of MLP FLOPs at 224/16 vs 45% at 518/14")

# 5) Position-embedding interpolation (14x14 grid -> 24x24) for fine-tuning at 384
grid = rng.normal(0, 1, (14, 14, D))
def bilinear_resize(g, n):
    src = np.linspace(0, g.shape[0] - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, g.shape[0] - 1)
    t = (src - i0)
    rows = g[i0] * (1 - t)[:, None, None] + g[i1] * t[:, None, None]
    return rows[:, i0] * (1 - t)[None, :, None] + rows[:, i1] * t[None, :, None]
print("position grid", grid.shape, "->", bilinear_resize(grid, 24).shape)

# 6) Swin-style windowed attention: cost comparison at 56x56 tokens (stage 1 of a hierarchical model)
N = 56 * 56
M = 7 * 7
print(f"global attention scores {N * N:,} vs 7x7 windows {N * M:,} ({N * N / (N * M):.0f}x fewer)")

# Worked example: ViT-B/16 parameters
per_layer = 4 * 768 * 768 + 2 * 768 * 3072
print(f"\nViT-B/16 ~ {(12 * per_layer + 16 * 16 * 3 * 768) / 1e6:.1f}M parameters (ignoring biases/norms/head)")
```

## [mistakes] Common mistakes

- **Training ViTs from scratch on small datasets** without strong regularisation or pretraining.
- **Changing resolution without interpolating position embeddings.**
- **Ignoring quadratic cost** at high resolution — use windowed/hierarchical models or token merging.
- **Wrong normalisation constants** for a given checkpoint (CLIP vs ImageNet mean/std).
- **Assuming ViTs are always better** — benchmark against modern CNNs on your hardware.

## [summary] Key takeaways

- ViTs turn images into patch tokens + CLS + position embeddings and apply a standard transformer encoder.
- Weak inductive bias → need large pretraining (supervised, contrastive, MAE, DINO) or heavy regularisation.
- Token count drives cost: attention scales with N²; Swin-style windows make it linear.
- ViTs power modern vision foundation models and multimodal systems.
