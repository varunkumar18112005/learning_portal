---
slug: image-segmentation
summary: Segmentation labels images at the pixel level. Semantic segmentation gives each pixel a class, instance segmentation separates individual objects, and panoptic segmentation combines both. Learn encoder–decoder and dilated-convolution architectures (FCN, U-Net, DeepLab), instance methods (Mask R-CNN, YOLO-seg), promptable foundation models (SAM), losses for imbalanced masks (cross-entropy, Dice, focal), metrics (pixel accuracy, IoU and mIoU, Dice, boundary quality), and post-processing. A pixel classifier is trained from scratch, and the metrics show why pixel accuracy misleads while Dice loss helps with rare foreground.
difficulty: intermediate
minutes: 45
prerequisites: [object-detection, cnn]
visualizations: [convolution]
next: unet
tags: [image segmentation, semantic segmentation, instance segmentation, panoptic, fcn, deeplab, mask r-cnn, sam, dice loss, miou, pixel accuracy]
practice:
  - q: "A model predicts every pixel as background for images where tumours cover 2% of pixels. What are its pixel accuracy, tumour IoU and Dice?"
    solution: "The pixel accuracy is 98%, which looks great. But the tumour IoU = 0/(0 + 0 + tumour pixels) = 0 and Dice = 0. Pixel accuracy is dominated by the background, so use per-class IoU or Dice, and mean IoU across classes."
  - q: "Relate Dice and IoU."
    solution: "Dice = 2|A∩B| / (|A| + |B|) and IoU = |A∩B| / |A∪B|. They are monotonically related: Dice = 2·IoU/(1 + IoU) and IoU = Dice/(2 − Dice). For example, IoU 0.5 ↔ Dice 0.667. Dice is always ≥ IoU for the same prediction."
interview:
  - q: "How would you build a segmentation system for road scenes vs for counting cells in microscopy?"
    a: "Road scenes need semantic or panoptic segmentation (road, lane, car, person, ...) at real-time speeds. Use a pretrained efficient encoder–decoder (DeepLabv3+, SegFormer or a BiSeNet-style model) trained on Cityscapes-like data, then fine-tuned on the target cameras. Evaluate mIoU per class with attention to thin and rare classes (poles, pedestrians), and test robustness to night and rain; deploy with TensorRT. Cell counting needs instance segmentation of many touching small objects. Use a U-Net or Cellpose/StarDist-style model that predicts masks plus boundaries or distance maps, then separate instances with watershed. The data is small, so rely on heavy augmentation and pretrained models; SAM-assisted labelling speeds up annotation. Evaluate instance-level metrics (matched IoU, F1 at an IoU threshold, count error) rather than only pixel metrics. In both cases, handle class imbalance (Dice or focal loss), use resolution-appropriate tiling, and post-process with morphology."
quiz:
  - kind: mcq
    prompt: "Instance segmentation differs from semantic segmentation by:"
    options: ["Using colour", "Separating individual objects of the same class", "Ignoring background", "Using boxes only"]
    answer: 1
    explanation: "Two people → two masks."
  - kind: numeric
    prompt: "IoU 0.5 corresponds to Dice = ? (3 decimals)"
    answer: 0.667
    tolerance: 0.001
    explanation: "2·0.5/1.5."
  - kind: mcq
    prompt: "SAM (Segment Anything) is best described as:"
    options: ["A fixed-class semantic segmenter", "A promptable model that outputs masks from points/boxes/text-guided prompts", "An OCR model", "A detector without masks"]
    answer: 1
    explanation: "Foundation model for masks."
---

## [overview] What is image segmentation?

| Task | Output | Models |
|---|---|---|
| Semantic | class per pixel | FCN, **U-Net**, DeepLabv3+, SegFormer |
| Instance | mask per object (+ class) | **Mask R-CNN**, YOLO-seg, SOLO, Mask2Former |
| Panoptic | stuff classes + thing instances | Panoptic FPN, Mask2Former |
| Promptable | mask for a prompt (point/box) | **SAM / SAM 2** (also video) |
| Interactive / medical | 2D/3D masks | U-Net variants, nnU-Net |

Architecture pattern: **encoder** (downsample, extract features) → **decoder** (upsample with skip connections or atrous/dilated convolutions to keep resolution) → per-pixel classifier.

## [why] Why this matters for AI engineers

- Pixel-precise outputs are needed for medical imaging, autonomous driving, agriculture, satellite mapping, background removal, robotics grasping and document layout.
- Metrics and losses differ from classification; naive choices hide total failure on small structures.
- Foundation models (SAM) change labelling workflows dramatically.

## [intuition] The intuition

Detection draws a rectangle around the cat; segmentation colours in exactly the cat's pixels. The network first squeezes the image to understand *what* is there (encoder), then expands back to full size to say *where exactly* (decoder), borrowing fine details from earlier layers.

## [technical] How it works

### Losses

- Cross-entropy per pixel (with class weights).
- **Dice loss** $1 - \frac{2\sum p g + \epsilon}{\sum p + \sum g + \epsilon}$ — robust to imbalance.
- Focal, Lovász, boundary losses; combos like CE + Dice are common.

### Metrics

Pixel accuracy (misleading with imbalance), per-class IoU, **mIoU**, Dice/F1, boundary F-score, instance AP (mask mAP), panoptic quality (PQ).

### Practicalities

High resolution → tiling/sliding windows with overlap; output upsampling; masks resized with nearest; post-processing (threshold, morphology, connected components, CRFs historically).

```pysnippet
import torch, segmentation_models_pytorch as smp
model = smp.Unet("resnet34", encoder_weights="imagenet", classes=1)
dice = smp.losses.DiceLoss(mode="binary")
bce = torch.nn.BCEWithLogitsLoss()
loss = bce(model(x), y) + dice(model(x), y)
# SAM: from segment_anything import sam_model_registry, SamPredictor; predictor.predict(point_coords=..., box=...)
```

## [simple] A simple program to start with

Segmentation gives a label to every pixel.

```python
import numpy as np

picture = np.array([
    [20, 30, 200],
    [25, 210, 220],
])
mask = picture > 100
print(np.where(mask, "road", "grass"))
print("Road covers", mask.sum(), "of", mask.size, "pixels")
```

```output
[['grass' 'grass' 'road']
 ['grass' 'road' 'road']]
Road covers 3 of 6 pixels
```

**What it does:** Bright pixels are called road and dark pixels are called grass. A real model learns the labels from many marked pictures.

## [example] Worked example: mIoU

Classes: road IoU 0.95, car 0.80, person 0.40 → mIoU = (0.95 + 0.80 + 0.40)/3 = **0.717**, even though pixel accuracy may exceed 95% because road dominates.

## [python_full] Full program (longer)

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(0)

def make_scene(n=64):
    """Textured background with a few small 'lesions' (rare foreground, ~2% of pixels)."""
    yy, xx = np.mgrid[:n, :n]
    mask = np.zeros((n, n), bool)
    for _ in range(rng.integers(2, 4)):
        cx, cy, r = rng.integers(6, n - 6), rng.integers(6, n - 6), rng.integers(2, 5)
        mask |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    img = 0.4 + 0.15 * np.sin(xx / 3) * np.cos(yy / 4) + rng.normal(0, 0.12, (n, n))
    img[mask] += 0.25
    return img, mask
train = [make_scene() for _ in range(20)]
test = [make_scene() for _ in range(10)]

def features(img):                       # per-pixel features from 5x5 neighbourhoods (a stand-in for a CNN encoder)
    w = sliding_window_view(np.pad(img, 2, mode="reflect"), (5, 5))
    return np.stack([img, w.mean((-1, -2)), w.std((-1, -2)), w.max((-1, -2)), img - w.mean((-1, -2))], -1).reshape(-1, 5)
def metrics(pred, gt):
    tp = (pred & gt).sum()
    fp = (pred & ~gt).sum()
    fn = (~pred & gt).sum()
    tn = (~pred & ~gt).sum()
    iou_fg = tp / (tp + fp + fn) if tp + fp + fn else 1.0
    iou_bg = tn / (tn + fp + fn)
    return {"pixel acc": (tp + tn) / gt.size, "fg IoU": iou_fg, "mIoU": (iou_fg + iou_bg) / 2, "Dice": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0}

X = np.concatenate([features(i) for i, _ in train])
Y = np.concatenate([m.ravel() for _, m in train]).astype(float)
mu, sd = X.mean(0), X.std(0)
Xn = (X - mu) / sd
Xn = np.c_[Xn, np.ones(len(Xn))]
print(f"foreground fraction in training pixels: {Y.mean():.3f}")

def train_pixel_classifier(loss, steps=400, lr=0.5):
    w = np.zeros(Xn.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-Xn @ w))
        if loss == "bce":
            grad = Xn.T @ (p - Y) / len(Y)
        else:                                                                    # soft Dice loss gradient
            inter, denom = (p * Y).sum(), p.sum() + Y.sum()
            dL_dp = -(2 * Y * denom - 2 * inter) / denom ** 2
            grad = Xn.T @ (dL_dp * p * (1 - p))
        w -= lr * grad if loss == "bce" else 2000 * lr * grad
    return w
def evaluate(pred_fn):
    ms = [metrics(pred_fn(img), m) for img, m in test]
    return {k: np.mean([m[k] for m in ms]) for k in ms[0]}

results = {"all background": evaluate(lambda img: np.zeros(img.shape, bool))}
for loss in ("bce", "dice"):
    w = train_pixel_classifier(loss)
    results[f"pixel classifier ({loss})"] = evaluate(lambda img, w=w: (1 / (1 + np.exp(-np.c_[(features(img) - mu) / sd, np.ones(img.size)] @ w)) > 0.5).reshape(img.shape))
print(f"\n{'method':28s} {'pixel acc':>9s} {'fg IoU':>7s} {'mIoU':>6s} {'Dice':>6s}")
for name, r in results.items():
    print(f"{name:28s} {r['pixel acc']:9.3f} {r['fg IoU']:7.3f} {r['mIoU']:6.3f} {r['Dice']:6.3f}")

# Post-processing: remove tiny false-positive specks with connected-component area filtering
w = train_pixel_classifier("dice")
def predict_clean(img, min_area=6):
    pred = (1 / (1 + np.exp(-np.c_[(features(img) - mu) / sd, np.ones(img.size)] @ w)) > 0.5).reshape(img.shape)
    lab = np.zeros(pred.shape, int)
    cur = 0
    for y0, x0 in zip(*np.nonzero(pred)):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < pred.shape[0] and 0 <= nx < pred.shape[1] and pred[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur
                    stack.append((ny, nx))
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]
r = evaluate(predict_clean)
print(f"{'dice + remove specks < 6 px':28s} {r['pixel acc']:9.3f} {r['fg IoU']:7.3f} {r['mIoU']:6.3f} {r['Dice']:6.3f}")
print("speck removal barely changes things here: the remaining errors are along lesion edges, not isolated specks")
print(f"\nDice/IoU relation: IoU 0.5 -> Dice {2 * 0.5 / 1.5:.3f};  mIoU worked example {(0.95 + 0.80 + 0.40) / 3:.3f}")
```

## [mistakes] Common mistakes

- **Reporting pixel accuracy** on imbalanced masks.
- **Resizing masks with bilinear interpolation** (creates invalid labels) — use nearest.
- **Ignoring boundaries/thin structures** — consider boundary metrics and higher resolution.
- **Tiling without overlap**, causing seams at tile edges.
- **Semantic model for instance problems** (touching objects merge) — use instance methods or watershed.
- **Inconsistent annotation** of edges across labellers.

## [summary] Key takeaways

- Segmentation classifies pixels: semantic, instance, panoptic, promptable (SAM).
- Encoder–decoder architectures with skip connections or dilated convolutions keep spatial detail.
- Use IoU/mIoU/Dice (and instance metrics); pixel accuracy misleads with rare classes.
- Dice/focal losses and post-processing help with imbalance and noise.
