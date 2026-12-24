---
slug: unet
summary: U-Net is the encoder–decoder architecture with skip connections that dominates biomedical segmentation and underlies diffusion models. Learn its structure (a contracting path, a bottleneck, and an expanding path with up-convolutions and concatenated skip features), why skips recover fine spatial detail, how to compute shapes and receptive fields, padding and cropping choices, variants (U-Net++, Attention U-Net, 3D U-Net, nnU-Net), training with Dice and cross-entropy on small datasets, and tiling large images. A tiny U-Net forward pass is implemented in NumPy with shape tracing, and an experiment shows what the skip connections add.
difficulty: advanced
minutes: 45
prerequisites: [image-segmentation, cnn]
visualizations: [convolution]
next: vit
tags: [unet, u-net, encoder decoder, skip connections, transposed convolution, upsampling, medical imaging, nnunet, attention unet, diffusion]
practice:
  - q: "A U-Net has 4 downsampling steps (max-pool 2×2) and an input of 572×572 with same padding. What is the bottleneck spatial size, and what input-size constraint does this imply?"
    solution: "Each pooling halves the size: 572 → 286 → 143 → 71.5, which is not an integer. With same padding the input should be divisible by 2⁴ = 16 (e.g. 512 or 576) so the decoder sizes match the skip features exactly. Otherwise you must pad the input or crop or resize the features. The original U-Net used valid convolutions (sizes shrink) and cropped the skip features."
  - q: "Why concatenate skip connections rather than only upsampling the bottleneck?"
    solution: "The bottleneck has rich semantic information ('what') but coarse spatial resolution after repeated pooling, so fine boundaries are lost. Encoder features at the same resolution carry precise localisation ('where'). Concatenating them lets the decoder combine semantics with detail, giving sharp masks. Skips also improve gradient flow, which helps training on small datasets."
interview:
  - q: "Why is U-Net so effective in medical imaging, and what would you do to get state-of-the-art results on a new dataset?"
    a: "Medical segmentation needs precise boundaries, has few labelled images, and has large, often 3D, inputs. U-Net's skip connections preserve detail, its fully convolutional design handles arbitrary sizes via tiling, and heavy augmentation lets it learn from tens of images. For state-of-the-art results, use nnU-Net-style self-configuration: it analyses the dataset (spacing, intensities, sizes) to set the preprocessing (resampling, normalisation), patch size, network depth and batch size; chooses between 2D, 3D full-resolution and cascade configurations; trains with Dice + CE, deep supervision and extensive augmentation (rotations, scaling, elastic deformation, gamma, mirroring); and uses 5-fold cross-validation ensembles with sliding-window inference and Gaussian-weighted tile blending. Add post-processing such as largest-connected-component filtering where anatomically justified. Evaluate Dice and boundary metrics (HD95) per structure, and validate across scanners and sites."
quiz:
  - kind: mcq
    prompt: "U-Net skip connections typically:"
    options: ["Add noise", "Concatenate encoder feature maps to decoder feature maps at the same resolution", "Skip training steps", "Connect input directly to the loss"]
    answer: 1
    explanation: "Concatenation along channels."
  - kind: mcq
    prompt: "Upsampling in the U-Net decoder is commonly done by:"
    options: ["Max pooling", "Transposed convolution or interpolation followed by convolution", "Dropout", "Softmax"]
    answer: 1
    explanation: "Interpolation + conv avoids checkerboard artefacts."
  - kind: mcq
    prompt: "Beyond segmentation, U-Net-style networks are the classic backbone for:"
    options: ["Tokenizers", "Diffusion model denoisers", "Decision trees", "Word2vec"]
    answer: 1
    explanation: "Denoising U-Nets (now also DiTs)."
---

## [overview] What is U-Net?

Introduced in 2015 for biomedical segmentation:

```text
input 1×H×W
 enc1: conv-conv (64)   H×W ───────────────────────────── skip ──┐
 pool → enc2 (128)   H/2 ───────────────────── skip ──┐            │
 pool → enc3 (256)   H/4 ──────────── skip ──┐          │            │
 pool → enc4 (512)   H/8 ── skip ──┐         │          │            │
 pool → bottleneck (1024) H/16      │         │          │            │
 up → concat ◀──────────────────────┘ conv-conv (512) H/8 │          │
 up → concat ◀────────────────────────────────┘ (256) H/4│          │
 up → concat ◀──────────────────────────────────────────┘ (128) H/2 │
 up → concat ◀────────────────────────────────────────────────────┘ (64) H×W
 1×1 conv → C classes per pixel
```

Variants: **3D U-Net** (volumes), **Attention U-Net** (gated skips), **U-Net++** (nested dense skips), **ResUNet**, **TransUNet/Swin-UNet** (transformer encoders), **nnU-Net** (self-configuring framework), and the denoising U-Nets of diffusion models.

## [why] Why this matters for AI engineers

- It is the default for medical, microscopy, satellite and industrial segmentation with limited data.
- The encoder–decoder-with-skips pattern appears across vision (depth estimation, image restoration, diffusion).
- Shape bookkeeping (divisibility, cropping, tiling) is a frequent source of bugs.

## [intuition] The intuition

The encoder is like zooming out on a map to understand the region ("this is a city"); the decoder zooms back in. Without skips, the zoomed-back map is blurry. Skip connections hand the decoder the original street-level details at each zoom level, so it can draw sharp borders while still knowing what the region is.

## [technical] How it works

### Building blocks

- Double conv: (3×3 conv → BN/GN → ReLU) × 2.
- Down: max-pool 2×2 (or strided conv). Channels double each level.
- Up: transposed conv 2×2 stride 2 (or bilinear upsample + conv); concatenate skip; double conv; channels halve.
- Head: 1×1 conv to classes; sigmoid/softmax.

### Shapes

With same padding, input sides must be divisible by $2^{\text{depth}}$. Receptive field grows with depth — deeper U-Nets see more context.

### Training on small data

Heavy augmentation (elastic deformations, rotations, intensity), Dice + CE loss, patch-based training, deep supervision, pretrained encoders (`segmentation_models_pytorch`).

### Large images

Sliding-window inference with overlapping tiles and weighted blending (Gaussian) to avoid seams.

```pysnippet
import torch, torch.nn as nn
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                      nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s, c_in=1, n_cls=2, f=(64, 128, 256, 512)):
        super().__init__()
        s.downs = nn.ModuleList()
        s.ups = nn.ModuleList()
        c = c_in
        for ch in f:
            s.downs.append(block(c, ch))
            c = ch
        s.bottleneck = block(f[-1], f[-1] * 2)
        for ch in reversed(f):
            s.ups += [nn.ConvTranspose2d(ch * 2, ch, 2, 2), block(ch * 2, ch)]
        s.head = nn.Conv2d(f[0], n_cls, 1)
    def forward(s, x):
        skips = []
        for d in s.downs:
            x = d(x)
            skips.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = s.bottleneck(x)
        for i in range(0, len(s.ups), 2):
            x = s.ups[i](x)
            x = s.ups[i + 1](torch.cat([skips.pop(), x], 1))
        return s.head(x)
```

## [simple] A simple program to start with

U-Net makes the picture small to understand it, then makes it big again. A shortcut brings back the details.

```python
import numpy as np

row = np.array([1, 1, 9, 1])

small = row.reshape(2, 2).mean(axis=1)       # go down
big = np.repeat(small, 2)                    # go up again
print("Original:", row)
print("Without shortcut:", big)
print("With shortcut:", (big + row) / 2)
```

```output
Original: [1 1 9 1]
Without shortcut: [1. 1. 5. 5.]
With shortcut: [1. 1. 7. 3.]
```

**What it does:** After going down and up, the 9 is blurred over two places. When we add the original row through the shortcut, the peak is visible again in its exact place.

## [example] Worked example: parameter count of a double conv

3×3 conv 64→128: 3·3·64·128 + 128 = 73,856; second 3×3 conv 128→128: 147,584; total ≈ **221k** (ignoring BN). The full classic U-Net has ~31M parameters, mostly in the deepest levels.

## [python_full] Full program (longer)

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(0)

# 1) A tiny U-Net forward pass in NumPy with shape tracing (random weights - this shows the data flow)
def conv3x3(x, out_ch):                                          # x: (C, H, W), same padding
    C = x.shape[0]
    w = rng.normal(0, np.sqrt(2 / (9 * C)), (out_ch, C, 3, 3))
    win = sliding_window_view(np.pad(x, ((0, 0), (1, 1), (1, 1))), (3, 3), axis=(1, 2))   # (C, H, W, 3, 3)
    return np.maximum(np.einsum("chwij,ocij->ohw", win, w), 0)
def double_conv(x, ch):
    return conv3x3(conv3x3(x, ch), ch)
def pool(x):
    C, H, W = x.shape
    return x.reshape(C, H // 2, 2, W // 2, 2).max((2, 4))
def up(x):
    return x.repeat(2, 1).repeat(2, 2)                      # nearest upsample (+ conv below)
def unet_forward(x, f=(8, 16, 32), trace=True):
    skips = []
    for ch in f:
        x = double_conv(x, ch)
        skips.append(x)
        if trace:
            print(f"  encoder  {str(x.shape):14s} -> skip saved")
        x = pool(x)
    x = double_conv(x, f[-1] * 2)
    if trace:
        print(f"  bottleneck {str(x.shape)}")
    for ch in reversed(f):
        x = conv3x3(up(x), ch)
        x = np.concatenate([skips.pop(), x], 0)
        if trace:
            print(f"  decoder  after concat {str(x.shape):14s}", end="")
        x = double_conv(x, ch)
        if trace:
            print(f" -> {x.shape}")
    return conv3x3(x, 2)
out = unet_forward(rng.normal(0, 1, (1, 32, 32)))
print("output logits shape:", out.shape)
try:
    unet_forward(rng.normal(0, 1, (1, 36, 36)), trace=False)
except ValueError as e:
    print("input 36x36 (not divisible by 8) fails:", str(e)[:60], "...")

# 2) What do skip connections buy? Reconstruct a mask from a 4x-downsampled 'bottleneck' with and without fine features
def scene(n=64):
    yy, xx = np.mgrid[:n, :n]
    m = np.zeros((n, n), bool)
    for _ in range(6):
        cx, cy, r = rng.integers(4, n - 4, 2).tolist() + [int(rng.integers(2, 6))]
        m |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    return np.clip(m * 0.6 + 0.2 + rng.normal(0, 0.08, (n, n)), 0, 1), m
def coarse(img, f=4):
    n = img.shape[0]
    return img.reshape(n // f, f, n // f, f).mean((1, 3)).repeat(f, 0).repeat(f, 1)
def feats(img, use_skip):
    F = [coarse(img), coarse(img, 8)]                            # 'semantic' context from deep layers
    if use_skip:
        F += [img, sliding_window_view(np.pad(img, 1, mode="reflect"), (3, 3)).mean((-1, -2))]   # fine detail
    return np.stack(F, -1).reshape(-1, len(F))
tr = [scene() for _ in range(15)]
te = [scene() for _ in range(10)]
for use_skip in (False, True):
    X = np.concatenate([feats(i, use_skip) for i, _ in tr])
    Y = np.concatenate([m.ravel() for _, m in tr])
    Xb = np.c_[X, np.ones(len(X))]
    w = np.linalg.lstsq(Xb, Y.astype(float), rcond=None)[0]
    dice = []
    for img, m in te:
        p = (np.c_[feats(img, use_skip), np.ones(img.size)] @ w > 0.5).reshape(m.shape)
        dice.append(2 * (p & m).sum() / (p.sum() + m.sum()))
    print(f"{'with' if use_skip else 'without':7s} skip (full-resolution) features: mean Dice {np.mean(dice):.3f}")

# 3) Parameter count (worked example) and tiling with overlap
print(f"\ndouble conv 64->128 params: {3 * 3 * 64 * 128 + 128 + 3 * 3 * 128 * 128 + 128:,}")
def tiles(size, tile, overlap):
    step = tile - overlap
    starts = list(range(0, size - tile + 1, step))
    if starts[-1] != size - tile:
        starts.append(size - tile)
    return starts
s = tiles(1000, 256, 64)
print(f"1000 px side, 256 tiles, 64 overlap -> starts {s} ({len(s) ** 2} tiles for a 1000x1000 image)")
```

## [mistakes] Common mistakes

- **Input sizes not divisible by 2^depth** → mismatched concat shapes.
- **Transposed-conv checkerboard artefacts** — prefer upsample + conv.
- **Tiling without overlap/blending** → visible seams.
- **Too little augmentation** on tiny medical datasets.
- **Normalisation mismatch** across scanners/sites (intensity standardisation).
- **Evaluating on random patches** from the same patients used in training (leakage).

## [summary] Key takeaways

- U-Net = contracting encoder + expanding decoder + skip connections at each resolution.
- Skips combine semantics with fine detail, giving sharp masks and easier training.
- Watch shapes, use Dice + CE and heavy augmentation; tile large images with overlap.
- The pattern powers medical segmentation (nnU-Net), restoration and diffusion models.
