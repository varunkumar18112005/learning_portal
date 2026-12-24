---
slug: cnn
summary: Convolutional neural networks process grid data such as images by sliding small learnable filters across the input, sharing weights and building features from edges to objects. Learn convolution, padding, stride, channels, pooling, receptive fields, parameter counts, classic architectures (LeNet → ResNet), and training CNNs with augmentation and transfer learning.
difficulty: intermediate
minutes: 50
prerequisites: [feedforward-networks, matrix-multiplication, batch-normalization]
visualizations: [convolution]
next: rnn
tags: [cnn, convolution, filters, kernels, pooling, stride, padding, receptive field, resnet, image classification]
practice:
  - q: "An input of 32 × 32 × 3 passes through a conv layer with 64 filters of size 3 × 3, stride 1, padding 1. What is the output shape and how many parameters does the layer have?"
    solution: "Output size = (32 + 2·1 − 3)/1 + 1 = 32 → 32 × 32 × 64. Parameters = 64 filters × (3·3·3 weights + 1 bias) = 64 × 28 = 1,792."
  - q: "Compare the parameter count of that conv layer with a dense layer mapping the flattened 32 × 32 × 3 input to 32 × 32 × 64 outputs."
    solution: "Dense: 3,072 inputs × 65,536 outputs ≈ 201 million weights (+ biases), vs 1,792 for the conv layer — weight sharing and local connectivity make convolutions ~100,000× more parameter-efficient and give translation equivariance."
  - q: "What is the receptive field of a unit after three stacked 3 × 3 convolutions (stride 1)? Why stack small kernels instead of one large kernel?"
    solution: "Each 3 × 3 layer adds 2 pixels: 3 → 5 → 7, so 7 × 7. Three 3 × 3 layers use 3·(9C²) = 27C² weights vs 49C² for one 7 × 7 layer (C channels in/out), and add two extra nonlinearities, increasing expressiveness with fewer parameters (VGG's insight)."
interview:
  - q: "Why do CNNs work so well for images?"
    a: "They encode useful inductive biases: locality (pixels interact mostly with neighbours, so small kernels suffice), weight sharing (the same feature detector is applied everywhere, drastically reducing parameters), and translation equivariance (a shifted input gives a shifted feature map), with pooling/striding adding some translation invariance. Stacking layers grows the receptive field, forming a hierarchy from edges and textures to parts and objects. These biases make CNNs data-efficient compared with fully connected networks on images."
  - q: "What problem did ResNet solve?"
    a: "Very deep plain networks became harder to optimise — training error increased with depth (degradation), not just overfitting. ResNet adds skip connections: each block computes F(x) + x, learning a residual. If extra layers aren't needed, F can go to zero and the block becomes an identity, and gradients flow directly through the shortcuts. This enabled training of networks with 50–150+ layers and became a standard design element, also used in transformers."
quiz:
  - kind: numeric
    prompt: "Output width for input 28, kernel 5, stride 1, padding 0?"
    answer: 24
    tolerance: 0
    explanation: "(28 − 5)/1 + 1."
  - kind: numeric
    prompt: "Parameters in a conv layer with 16 input channels, 32 filters of 3 × 3, with bias?"
    answer: 4640
    tolerance: 0
    explanation: "32 × (3·3·16 + 1)."
  - kind: mcq
    prompt: "Max pooling 2 × 2 with stride 2 on a 16 × 16 feature map gives:"
    options: ["16 × 16", "8 × 8", "4 × 4", "32 × 32"]
    answer: 1
    explanation: "Halves each spatial dimension."
  - kind: mcq
    prompt: "Weight sharing in convolutions means:"
    options: ["Every layer uses the same weights", "The same filter is applied at every spatial position", "Weights are copied from other models", "No biases"]
    answer: 1
    explanation: "Source of parameter efficiency and equivariance."
  - kind: mcq
    prompt: "A 1 × 1 convolution is mainly used to:"
    options: ["Detect edges", "Mix and change the number of channels cheaply", "Increase spatial size", "Replace pooling"]
    answer: 1
    explanation: "Bottleneck layers in Inception/ResNet."
---

## [overview] What is a convolutional neural network?

A **CNN** applies **convolutions**: small filters (kernels, e.g. 3 × 3) slide across the input, computing a dot product at each position to produce a **feature map**.

$$Y[i, j, k] = b_k + \sum_{c}\sum_{u}\sum_{v} X[i \cdot s + u, j \cdot s + v, c]\; W_k[u, v, c]$$

Building blocks:

| Block | Role |
|---|---|
| **Convolution** | learn local patterns; weights shared across positions |
| **Channels** | each filter produces one output channel (feature type) |
| **Stride** | step size; stride 2 halves resolution |
| **Padding** | add border pixels ("same" padding keeps size) |
| **Activation** | ReLU after each conv |
| **Pooling** (max/avg) | downsample, add small translation invariance |
| **Batch norm** | stabilise training |
| **Global average pooling** | collapse spatial dimensions before the classifier |
| **Fully connected head** | map features to class scores |

Output size: $\left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$. Parameters per conv layer: $C_{out} \cdot (k \cdot k \cdot C_{in} + 1)$.

## [why] Why this matters for AI engineers

- CNNs power **image classification, object detection (YOLO), segmentation (U-Net), medical imaging, OCR, quality inspection**, and are used for audio spectrograms and time series.
- They remain the efficient choice for **edge and mobile deployment** (MobileNet, EfficientNet).
- Concepts like **receptive fields, feature maps, residual connections and transfer learning** carry over to vision transformers and multimodal models.

## [intuition] The intuition

A magnifying glass scanning a photo for a particular pattern — say a vertical edge — lights up wherever it finds one. A CNN learns dozens of such "pattern detectors" per layer. The next layer scans the maps of edges for combinations (corners, textures), the next for parts (eyes, wheels), and so on. Because the same detector is used everywhere, a cat is recognised whether it's in the corner or the centre.

## [technical] How it works

### Why convolutions instead of dense layers

- **Local connectivity**: each output depends on a small neighbourhood.
- **Weight sharing**: one filter for all positions → huge parameter savings.
- **Translation equivariance**: shifting the input shifts the feature map.

### Receptive field

Stacking $L$ layers of $k \times k$ kernels (stride 1) gives a receptive field of $1 + L(k - 1)$; strides and pooling grow it faster. Deep layers "see" large regions.

### Classic architectures

| Network | Year | Idea |
|---|---|---|
| LeNet-5 | 1998 | conv + pooling for digits |
| AlexNet | 2012 | ReLU, dropout, GPUs; ImageNet breakthrough |
| VGG | 2014 | stacks of 3 × 3 convs |
| GoogLeNet/Inception | 2014 | parallel multi-scale filters, 1 × 1 bottlenecks |
| ResNet | 2015 | residual connections, 50–152 layers |
| MobileNet | 2017 | depthwise separable convs for mobile |
| EfficientNet | 2019 | compound scaling of depth/width/resolution |
| ConvNeXt | 2022 | modernised CNN competitive with ViTs |

### Training CNNs

- **Data augmentation**: random crops, flips, colour jitter, rotations, mixup/cutmix.
- **Transfer learning**: start from ImageNet-pretrained weights; fine-tune.
- Normalise inputs with dataset mean/std; use batch norm, weight decay, cosine LR schedules.

```pysnippet
import torch
from torch import nn
class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),   # 32x32 -> 16x16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),  # -> 8x8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))                                                            # global average pool
        self.head = nn.Linear(128, n_classes)
    def forward(self, x):
        return self.head(self.features(x).flatten(1))
```

### CNNs vs vision transformers

ViTs split images into patches and use attention; with large data/pretraining they match or exceed CNNs. CNNs remain more data-efficient and cheaper for many deployments; hybrid designs are common.

## [simple] A simple program to start with

A CNN slides a small filter over an image to find patterns such as edges.

```python
picture = [0, 0, 0, 9, 9, 9]         # dark, then bright
edge_filter = [-1, 1]

result = []
for i in range(len(picture) - 1):
    value = picture[i] * edge_filter[0] + picture[i + 1] * edge_filter[1]
    result.append(value)

print(result)
```

```output
[0, 0, 9, 0, 0]
```

**What it does:** The filter looks at two neighbours at a time and gives the difference. The answer is 0 where nothing changes and 9 at the place where dark meets bright: that is the edge.

## [example] Worked example: convolution by hand

Input (4 × 4) and a vertical-edge kernel (3 × 3), stride 1, no padding:

$$X = \begin{pmatrix} 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 1 & 0 & 0 \end{pmatrix}, \quad K = \begin{pmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{pmatrix}$$

Output size $(4 - 3)/1 + 1 = 2$. The kernel adds its window's left column and subtracts its right column.

- Top-left window (columns 1–3): left column sums to 3, right column (column 3) sums to 0 → $3 - 0 = 3$.
- Top-right window (columns 2–4): left column (column 2) sums to 3, right column (column 4) sums to 0 → 3.

The output is $\begin{pmatrix} 3 & 3 \\ 3 & 3 \end{pmatrix}$: a strong response along the boundary between the bright and dark regions. A uniform region would give 0.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def conv2d(x, k, stride=1, pad=0):
    """Single-channel 2-D convolution (cross-correlation, as in deep-learning libraries)."""
    x = np.pad(x, pad)
    kh, kw = k.shape
    oh, ow = (x.shape[0] - kh) // stride + 1, (x.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(x[i * stride:i * stride + kh, j * stride:j * stride + kw] * k)
    return out

def max_pool(x, size=2):
    h, w = x.shape[0] // size, x.shape[1] // size
    return x[:h * size, :w * size].reshape(h, size, w, size).max(axis=(1, 3))

# Worked example: vertical edge detector
X = np.array([[1, 1, 0, 0]] * 4, dtype=float)
K = np.array([[1, 0, -1]] * 3, dtype=float)
print("edge response:\n", conv2d(X, K))
print("output sizes: 28/k5 ->", conv2d(np.zeros((28, 28)), np.zeros((5, 5))).shape,
      "| 32/k3/pad1 ->", conv2d(np.zeros((32, 32)), np.zeros((3, 3)), pad=1).shape,
      "| 32/k3/stride2/pad1 ->", conv2d(np.zeros((32, 32)), np.zeros((3, 3)), stride=2, pad=1).shape)

# Parameter counts: conv vs dense
conv_params = 64 * (3 * 3 * 3 + 1)
dense_params = (32 * 32 * 3) * (32 * 32 * 64)
print(f"conv 3x3, 3->64 channels: {conv_params:,} params | dense equivalent: {dense_params:,}")

# Translation equivariance: shifting the input shifts the feature map
img = np.zeros((10, 10))
img[2:5, 2:5] = 1
shifted = np.roll(img, (3, 3), axis=(0, 1))
edge = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=float)    # Sobel x
a, b = conv2d(img, edge), conv2d(shifted, edge)
print("equivariance holds:", np.allclose(np.roll(a, (3, 3), axis=(0, 1))[3:, 3:], b[3:, 3:]))

# Hand-designed filters as features for digit classification
Xd, yd = load_digits(return_X_y=True)
imgs = Xd.reshape(-1, 8, 8) / 16
filters = {"vertical": edge, "horizontal": edge.T, "diag": np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], float),
           "blur": np.ones((3, 3)) / 9}
def features(im):
    maps = [np.maximum(0, conv2d(im, f, pad=1)) for f in filters.values()]          # conv + ReLU
    maps += [np.maximum(0, -conv2d(im, f, pad=1)) for f in list(filters.values())[:3]]
    return np.concatenate([max_pool(m).ravel() for m in maps])                      # 2x2 max pooling
F = np.array([features(im) for im in imgs])
X_tr, X_te, F_tr, F_te, y_tr, y_te = train_test_split(Xd, F, yd, test_size=0.3, random_state=0, stratify=yd)
print(f"\nlogistic regression on raw pixels: {LogisticRegression(max_iter=3000).fit(X_tr, y_tr).score(X_te, y_te):.3f}")
print(f"logistic regression on conv+ReLU+pool features ({F.shape[1]} features): {LogisticRegression(max_iter=3000).fit(F_tr, y_tr).score(F_te, y_te):.3f}")

# Robustness to a 1-pixel shift (test images shifted right)
shift = lambda X: np.roll(X.reshape(-1, 8, 8), 1, axis=2).reshape(len(X), -1)
F_te_shift = np.array([features(im) for im in shift(X_te).reshape(-1, 8, 8) / 16])
print(f"after shifting test digits 1 pixel: raw pixels {LogisticRegression(max_iter=3000).fit(X_tr, y_tr).score(shift(X_te), y_te):.3f} | "
      f"conv features {LogisticRegression(max_iter=3000).fit(F_tr, y_tr).score(F_te_shift, y_te):.3f}")

# Receptive field growth
for L in [1, 2, 3, 5, 10]:
    print(f"{L:2d} stacked 3x3 convs -> receptive field {1 + L * 2}x{1 + L * 2}")
```

## [mistakes] Common mistakes

- **Wrong tensor layout** (PyTorch NCHW vs TensorFlow NHWC) and shape arithmetic errors.
- **No data augmentation** on small image datasets → overfitting.
- **Training from scratch** when pretrained backbones exist.
- **Inconsistent preprocessing** (normalisation, resizing, colour order RGB vs BGR) between training and serving.
- **Excessive downsampling** for tasks needing fine detail (small objects, segmentation).
- **Augmentations that change labels** (flipping digits like 6/9, or text).

## [summary] Key takeaways

- CNNs slide shared filters over grids: local connectivity, weight sharing and translation equivariance.
- Output size $(n + 2p - k)/s + 1$; parameters $C_{out}(k^2 C_{in} + 1)$ — far fewer than dense layers.
- Stacked convs and pooling build hierarchical features with growing receptive fields; ResNets made depth trainable.
- Train with augmentation and transfer learning; CNNs remain strong and efficient alongside vision transformers.
