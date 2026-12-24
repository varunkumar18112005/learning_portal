---
slug: image-augmentation
summary: Data augmentation creates label-preserving variations of training images, such as crops, flips, rotations, colour changes, blur, erasing, mixup and cutmix, so models generalise beyond the exact pixels they saw. Learn geometric and photometric transforms, choosing augmentations that match real-world variation (and avoiding label-changing ones), automated policies (RandAugment, TrivialAugment), transforming boxes and masks for detection and segmentation, mixing methods with soft labels, and measuring the effect. The transforms are implemented in NumPy and compared in a small-data experiment where one popular augmentation hurts.
difficulty: intermediate
minutes: 40
prerequisites: [image-classification, image-processing]
visualizations: [convolution]
next: opencv
tags: [data augmentation, image augmentation, random crop, flip, rotation, color jitter, cutout, random erasing, mixup, cutmix, randaugment, albumentations, torchvision transforms]
practice:
  - q: "Which augmentations are inappropriate for (a) handwritten digit recognition, (b) chest X-rays, (c) satellite images?"
    solution: "(a) Horizontal and vertical flips and large rotations: they change meaning (6 ↔ 9, mirrored digits aren't valid). (b) Horizontal flips can be problematic, since anatomy has left/right asymmetry (the heart is on the left) and labels may be side-specific; strong colour jitter is meaningless for grayscale X-rays. (c) Flips and 90° rotations are usually fine because there is no canonical orientation, but colour or spectral changes may alter the meaning of bands (vegetation indices)."
  - q: "In mixup with λ = 0.7, image A is a 'cat' and image B a 'dog'. What are the input and the target?"
    solution: "The input is 0.7·A + 0.3·B (a pixel-wise blend). The target is the soft label 0.7·cat + 0.3·dog, trained with cross-entropy against that soft distribution. CutMix instead pastes a patch from B into A, with label weights proportional to the patch area."
interview:
  - q: "How do you design an augmentation pipeline for a new vision problem?"
    a: "Start from the deployment conditions: which variations will the model really see (viewpoint, scale, lighting, blur, compression, occlusion, sensor noise, background), and which transformations would change the label (orientation-sensitive classes, text, medical laterality)? Implement a baseline set (random resized crop, mild colour jitter and flips only if valid), then add targeted transforms for known failure modes. For detection or segmentation, use libraries that transform boxes, masks and keypoints consistently (Albumentations, torchvision v2), and handle boxes that are clipped or fall outside the image. Tune the strength with ablations on a validation set that mirrors production, and consider automated policies (RandAugment or TrivialAugment) and mixing (mixup or cutmix) for classification. Keep validation and test data un-augmented, except for deliberate test-time augmentation. Watch training throughput, since CPU-bound augmentation can bottleneck GPUs (use more workers or GPU augmentation)."
quiz:
  - kind: mcq
    prompt: "Augmentation is applied to:"
    options: ["Training data only (normally)", "Test data only", "Labels only", "Model weights"]
    answer: 0
    explanation: "Except optional test-time augmentation."
  - kind: mcq
    prompt: "When horizontally flipping an image of width W for object detection, a box [x1, y1, x2, y2] becomes:"
    options: ["[x1, y1, x2, y2]", "[W − x2, y1, W − x1, y2]", "[y1, x1, y2, x2]", "[W − x1, y1, W − x2, y2]"]
    answer: 1
    explanation: "x coordinates mirror and swap."
  - kind: mcq
    prompt: "RandAugment's main hyperparameters are:"
    options: ["Learning rate and batch size", "Number of ops N and magnitude M", "Kernel size", "Number of classes"]
    answer: 1
    explanation: "Simple, searchable policy."
---

## [overview] What is image augmentation?

Random, **label-preserving** transformations applied on the fly during training.

| Family | Examples | Simulates |
|---|---|---|
| Geometric | random resized crop, flip, rotation, scale, translate, shear, perspective | viewpoint, framing |
| Photometric | brightness, contrast, saturation, hue, gamma, grayscale | lighting, cameras |
| Degradation | blur, noise, JPEG compression, downscale | sensor/quality issues |
| Occlusion | cutout / random erasing, grid mask | partial visibility |
| Mixing | mixup, cutmix, mosaic (detection) | regularisation, context |
| Policies | AutoAugment, RandAugment, TrivialAugment, AugMix | automated strength/selection |
| Synthetic | rendering, copy-paste, generative models | rare cases |

## [why] Why this matters for AI engineers

- Augmentation is often the **cheapest way to gain accuracy and robustness**, especially with small datasets.
- Wrong augmentations **teach wrong invariances** and lower accuracy.
- Detection/segmentation need **geometrically consistent** transforms of labels.

## [intuition] The intuition

If you only ever saw your friend in one photo, you might not recognise them in different light or from another angle. Showing a model many slightly altered versions teaches it what doesn't matter (lighting, position) — as long as the alterations don't change the answer (a mirrored "b" is a "d").

## [technical] How it works

### Geometric transforms

Use inverse mapping: for each output pixel, compute its source coordinate with the inverse affine matrix and sample (nearest/bilinear). Boxes: transform the four corners, take min/max, clip; drop boxes with tiny visible area. Masks: same transform with nearest interpolation.

### Mixing

Mixup: $\tilde x = \lambda x_a + (1 - \lambda) x_b$, $\tilde y = \lambda y_a + (1 - \lambda) y_b$, $\lambda \sim \text{Beta}(\alpha, \alpha)$. CutMix: paste a box of area fraction $1 - \lambda$.

### Tuning

Treat augmentation strength as a hyperparameter; stronger for small data and big models; verify on a validation set that reflects production.

```pysnippet
import albumentations as A
train_tf = A.Compose([
    A.RandomResizedCrop(size=(512, 512), scale=(0.6, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(0.2, 0.2, 0.2, 0.05, p=0.8),
    A.GaussianBlur(p=0.1), A.ImageCompression(quality_range=(60, 100), p=0.3),
    A.CoarseDropout(p=0.3)], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["labels"], min_visibility=0.3))
out = train_tf(image=img, bboxes=boxes, labels=labels)
# torchvision: transforms.v2.RandAugment(num_ops=2, magnitude=9), v2.MixUp / v2.CutMix on batches
```

## [simple] A simple program to start with

Make more training pictures by changing the ones that you have.

```python
import numpy as np

picture = np.array([
    [1, 0, 0],
    [1, 1, 0],
])
print("Original:")
print(picture)
print("Flipped:")
print(np.fliplr(picture))
print("Turned:")
print(np.rot90(picture))
```

```output
Original:
[[1 0 0]
 [1 1 0]]
Flipped:
[[0 0 1]
 [0 1 1]]
Turned:
[[0 0]
 [0 1]
 [1 1]]
```

**What it does:** A flipped cat is still a cat. One picture became three, so the model sees more variety without new photos.

## [example] Worked example: flipping a box

Image width 640, box [100, 50, 220, 200]. Horizontal flip → x1' = 640 − 220 = 420, x2' = 640 − 100 = 540 → [420, 50, 540, 200].

## [python_full] Full program (longer)

```python
import numpy as np, warnings
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(0)
warnings.filterwarnings("ignore")                                   # MLP convergence warnings on tiny data

def affine(img, angle_deg=0, scale=1.0, tx=0, ty=0):
    h, w = img.shape
    c = np.array([(h - 1) / 2, (w - 1) / 2])
    a = np.deg2rad(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * scale
    yy, xx = np.mgrid[:h, :w]
    out_coords = np.stack([yy.ravel() - c[0] - ty, xx.ravel() - c[1] - tx])
    src = np.linalg.inv(R) @ out_coords + c[:, None]                  # inverse mapping
    sy, sx = np.round(src).astype(int)
    valid = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    out = np.zeros(h * w)
    out[valid] = img[sy[valid], sx[valid]]
    return out.reshape(h, w)
def geometric(img):
    return affine(img, rng.uniform(-12, 12), rng.uniform(0.9, 1.1), rng.integers(-1, 2), rng.integers(-1, 2))
def photometric(img):
    return np.clip(img * rng.uniform(0.7, 1.3) + rng.normal(0, 0.05, img.shape), 0, 1)
def cutout(img, size=3):
    out = img.copy()
    y, x = rng.integers(0, img.shape[0] - size + 1, 2)
    out[y:y + size, x:x + size] = 0
    return out
def hflip(img):
    return img[:, ::-1]

# Flipping a bounding box (worked example) and a 'mask'
def flip_box(box, W):
    x1, y1, x2, y2 = box
    return [W - x2, y1, W - x1, y2]
print("flipped box:", flip_box([100, 50, 220, 200], 640))

# Small-data experiment: 150 training digits, compare augmentation recipes on a realistic test set
X, y = load_digits(return_X_y=True)
imgs = X.reshape(-1, 8, 8) / 16
idx = rng.permutation(len(y))
tr, te = idx[:150], idx[300:]
test_imgs = np.stack([geometric(photometric(i)) for i in imgs[te]])      # test images vary like real handwriting/photos
recipes = {"no augmentation": [], "horizontal flip (label-changing!)": [hflip], "geometric": [geometric],
           "geometric + photometric": [geometric, photometric], "geometric + photometric + cutout": [geometric, photometric, cutout]}
def build(recipe, copies=6):
    Xs, ys = [imgs[tr]], [y[tr]]
    for _ in range(copies if recipe else 0):
        batch = imgs[tr].copy()
        for f in recipe:
            batch = np.stack([f(b) if (f is not hflip or rng.random() < 0.5) else b for b in batch])
        Xs.append(batch)
        ys.append(y[tr])
    return np.concatenate(Xs).reshape(-1, 64), np.concatenate(ys)
print(f"\n{'recipe':36s} {'test accuracy (mean of 3 seeds)':>32s}")
for name, recipe in recipes.items():
    accs = []
    for seed in range(3):
        Xa, ya = build(recipe)
        accs.append(MLPClassifier(hidden_layer_sizes=(64,), max_iter=250, random_state=seed).fit(Xa, ya).score(test_imgs.reshape(-1, 64), y[te]))
    print(f"{name:36s} {np.mean(accs):32.3f}")

print("flips teach a wrong invariance for digits; a 3x3 cutout hides 14% of an 8x8 digit - too strong here")

# Mixup: blended inputs with soft labels
lam = 0.7
a, b = imgs[0], imgs[1]
mixed = lam * a + (1 - lam) * b
target = np.zeros(10)
target[y[0]] += lam
target[y[1]] += 1 - lam
print(f"\nmixup of a '{y[0]}' and a '{y[1]}' with lambda {lam}: soft target {dict((int(k), round(float(v), 2)) for k, v in enumerate(target) if v)}")
```

## [mistakes] Common mistakes

- **Label-changing augmentations** (flipping text/digits, rotating orientation-sensitive classes).
- **Augmenting validation/test data** (inflates or distorts metrics).
- **Inconsistent box/mask transforms** in detection/segmentation.
- **Too-strong augmentation** on small models → underfitting; too weak on large models → overfitting.
- **CPU-bound augmentation pipelines** starving the GPU.
- **Not ablating** — assuming every augmentation helps.

## [summary] Key takeaways

- Augmentation teaches invariances to real-world variation: geometry, lighting, quality, occlusion.
- Choose label-preserving transforms that match deployment conditions; transform labels consistently.
- Mixing methods (mixup, cutmix) and policies (RandAugment) add strong regularisation for classification.
- Always measure: some popular augmentations hurt specific tasks.
