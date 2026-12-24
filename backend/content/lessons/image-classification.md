---
slug: image-classification
summary: Image classification assigns a label (or several) to a whole image, and it is the foundation task of computer vision. Learn the end-to-end workflow (data collection and labelling, splits without leakage, preprocessing, architecture choice from CNNs to ViTs, training recipes, transfer learning) and evaluation (top-1 and top-k accuracy, per-class metrics, confusion analysis, calibration), plus robustness and deployment considerations. The workflow is carried out end to end on real digit images, with augmentation, robustness to shifts, top-k accuracy and calibration all measured.
difficulty: intermediate
minutes: 50
prerequisites: [cnn, image-processing, classification-metrics]
visualizations: [convolution, neural-network]
next: image-augmentation
tags: [image classification, cnn, resnet, efficientnet, vit, transfer learning, top-k accuracy, confusion matrix, calibration, data augmentation, imagenet]
practice:
  - q: "Your classifier scores 98% on the test set but performs poorly on photos from a new factory camera. List likely causes."
    solution: "Distribution shift: different lighting, resolution, angle, blur, background or colour balance, compared with the training images. Data leakage that inflated test accuracy (near-duplicate images from the same session split across train and test). Preprocessing mismatch in production (BGR vs RGB, different resize or crop, missing normalisation). Class-prior differences. Fixes: collect and label samples from the new camera, augment for the expected variations, split by session or device, check the preprocessing code path, and monitor confidence and drift."
  - q: "What's top-5 accuracy and when is it useful?"
    solution: "The fraction of images whose true label is among the model's five highest-scoring classes. It's useful with many fine-grained or ambiguous classes (ImageNet's 1,000 classes include many similar dog breeds), and for products that show several suggestions (e.g. 'Is it one of these?'). For decisions that act on a single label, top-1 and per-class precision and recall matter more."
interview:
  - q: "Walk through building an image classifier for defect detection on a production line."
    a: "Clarify the classes, the cost of false negatives versus false positives, the throughput and latency targets, and the hardware (edge GPU or CPU). Collect images under real conditions, balanced across defect types, shifts and lighting; label them with clear guidelines and measure label agreement. Split by production batch or date to avoid leakage. Start with transfer learning from a pretrained backbone (ResNet, EfficientNet or ConvNeXt; a small ViT if data is plentiful), with augmentations matching real variation (brightness, small rotations, blur — not flips if orientation matters). Train with class weighting or focal loss for rare defects, monitor validation per-class recall and precision, and tune the decision threshold to the cost trade-off. Evaluate the confusion matrix, calibration and performance per batch or camera. Export (ONNX or TensorRT), quantise if needed, and validate accuracy after export. Deploy with monitoring for confidence drift, plus a human review loop that collects hard examples for retraining."
quiz:
  - kind: mcq
    prompt: "Transfer learning for image classification usually means:"
    options: ["Training from random weights", "Starting from a backbone pretrained on a large dataset and fine-tuning", "Using only k-NN", "Removing convolution layers"]
    answer: 1
    explanation: "ImageNet or larger pretraining."
  - kind: mcq
    prompt: "Splitting near-duplicate images (same object, same session) across train and test causes:"
    options: ["Underfitting", "Leakage and over-optimistic test accuracy", "Better calibration", "Faster training"]
    answer: 1
    explanation: "Group-aware splits."
  - kind: mcq
    prompt: "Expected calibration error (ECE) measures:"
    options: ["Training speed", "Gap between predicted confidence and actual accuracy", "Number of classes", "Model size"]
    answer: 1
    explanation: "Reliability of probabilities."
---

## [overview] What is image classification?

Given an image, predict a class (multi-class) or a set of labels (multi-label).

| Era | Architectures | Notes |
|---|---|---|
| Classic | hand-crafted features (HOG, SIFT) + SVM | needs feature engineering |
| CNNs | LeNet, AlexNet, VGG, Inception, **ResNet**, MobileNet, **EfficientNet**, **ConvNeXt** | strong inductive biases, efficient |
| Transformers | **ViT**, DeiT, Swin | excel with large data/pretraining |
| Foundation | CLIP, DINOv2, SigLIP backbones | zero-shot / linear probes |

Workflow: **data → labels → splits → preprocessing → model (usually pretrained) → training recipe → evaluation → export → monitoring**.

## [why] Why this matters for AI engineers

- Classification powers quality inspection, medical triage, content moderation, retail recognition, document routing.
- Its workflow and pitfalls (leakage, shift, calibration) recur in every vision task.
- With pretrained backbones, strong classifiers need **hundreds, not millions,** of labelled images.

## [intuition] The intuition

A classifier learns a pipeline of feature detectors: early layers spot edges and colours, middle layers textures and parts, late layers whole objects. Transfer learning reuses a pipeline already trained on millions of photos, so you only teach the final "which of my classes is this?" step — plus some fine-tuning.

## [technical] How it works

### Training recipe

- Pretrained backbone + new head; fine-tune with lower LR for the backbone.
- AdamW / SGD with momentum, cosine schedule, warmup; label smoothing; mixed precision.
- Augmentation: random resized crop, flips (if valid), colour jitter, RandAugment, mixup/cutmix.
- Imbalance: class weights, oversampling, focal loss; threshold tuning.

### Evaluation

Top-1/top-k, per-class precision/recall/F1, confusion matrix, **calibration** (ECE, reliability diagrams; fix with temperature scaling), robustness slices (lighting, device), and test-time augmentation (TTA).

```pysnippet
import torch, timm
model = timm.create_model("convnext_tiny", pretrained=True, num_classes=5)
cfg = timm.data.resolve_data_config({}, model=model)
train_tf = timm.data.create_transform(**cfg, is_training=True, auto_augment="rand-m9-mstd0.5")
optimizer = torch.optim.AdamW([{"params": model.head.parameters(), "lr": 1e-3},
                               {"params": [p for n, p in model.named_parameters() if not n.startswith("head")], "lr": 1e-4}],
                              weight_decay=0.05)
criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
```

## [simple] A simple program to start with

Which picture is this one most similar to? Compare the pixels.

```python
import numpy as np

examples = {
    "vertical line":   np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0]]),
    "horizontal line": np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0]]),
}
new_picture = np.array([[0, 1, 0], [0, 1, 0], [0, 1, 1]])

for name, example in examples.items():
    different = np.abs(example - new_picture).sum()
    print(name, "- different pixels:", different)
```

```output
vertical line - different pixels: 1
horizontal line - different pixels: 5
```

**What it does:** The new picture differs from the vertical line in only 1 pixel, so that is the answer. Real models learn better features than single pixels.

## [example] Worked example: ECE

Two confidence bins: 100 predictions at ~0.95 confidence with 85% accuracy; 50 at ~0.65 with 60% accuracy. ECE = (100/150)|0.95 − 0.85| + (50/150)|0.65 − 0.60| = 0.0667 + 0.0167 = **0.083** — the model is overconfident.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
imgs = X.reshape(-1, 8, 8) / 16
Xtr, Xte, ytr, yte = train_test_split(imgs, y, test_size=0.3, stratify=y, random_state=0)

def shift(batch, dy, dx):
    out = np.zeros_like(batch)
    out[:, max(dy, 0):8 + min(dy, 0), max(dx, 0):8 + min(dx, 0)] = batch[:, max(-dy, 0):8 + min(-dy, 0), max(-dx, 0):8 + min(-dx, 0)]
    return out
def augment(batch):                                                    # random 1-pixel shifts + slight intensity jitter
    out = np.stack([shift(b[None], *rng.integers(-1, 2, 2))[0] for b in batch])
    return np.clip(out * rng.uniform(0.8, 1.2, (len(batch), 1, 1)), 0, 1)
flat = lambda b: b.reshape(len(b), -1)
Xte_shifted = np.stack([shift(b[None], *rng.choice([-1, 1], 2))[0] for b in Xte])

models = {
    "logistic regression": LogisticRegression(max_iter=3000).fit(flat(Xtr), ytr),
    "MLP": MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=0).fit(flat(Xtr), ytr),
    "MLP + augmentation": MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=0).fit(
        flat(np.concatenate([Xtr] + [augment(Xtr) for _ in range(4)])), np.concatenate([ytr] * 5)),
}
def topk(probs, y, k):
    return np.mean([t in np.argsort(-p)[:k] for p, t in zip(probs, y)])
def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - (pred[m] == y[m]).mean())
    return total
print(f"{'model':22s} {'top-1':>6s} {'top-2':>6s} {'ECE':>6s} {'top-1 on shifted test':>22s}")
for name, m in models.items():
    p = m.predict_proba(flat(Xte))
    ps = m.predict_proba(flat(Xte_shifted))
    print(f"{name:22s} {topk(p, yte, 1):6.3f} {topk(p, yte, 2):6.3f} {ece(p, yte):6.3f} {topk(ps, yte, 1):22.3f}")

best = models["MLP + augmentation"]
pred = best.predict(flat(Xte_shifted))
cm = confusion_matrix(yte, pred)
np.fill_diagonal(cm, 0)
pairs = sorted(((cm[i, j], i, j) for i in range(10) for j in range(10) if cm[i, j]), reverse=True)[:3]
print("\nmost confused (true -> predicted, count) on shifted test:", [(int(i), int(j), int(c)) for c, i, j in pairs])
print(classification_report(yte, pred, digits=3).splitlines()[-1])

# Test-time augmentation: average predictions over shifted copies
tta = np.mean([best.predict_proba(flat(shift(Xte_shifted, dy, dx))) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
print(f"shifted test top-1 without TTA {topk(best.predict_proba(flat(Xte_shifted)), yte, 1):.3f}, with 9-view TTA {topk(tta, yte, 1):.3f}")
tta_clean = np.mean([best.predict_proba(flat(shift(Xte, dy, dx))) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
print(f"clean test top-1 without TTA {topk(best.predict_proba(flat(Xte)), yte, 1):.3f}, with TTA {topk(tta_clean, yte, 1):.3f}")
print("TTA is not a free win: here it slightly hurts clean images and clearly hurts shifted ones (the extra shifts")
print("create 2-pixel offsets never seen in training). It helps when views match training variation - validate it first.")

# Worked example
print(f"ECE worked example: {100 / 150 * 0.10 + 50 / 150 * 0.05:.3f}")
```

## [mistakes] Common mistakes

- **Leaky splits** (same object/patient/session in train and test).
- **Preprocessing mismatch** between training and inference (colour order, resize, normalisation).
- **Invalid augmentations** (flipping text, digits or left/right-sensitive medical images).
- **Reporting only accuracy** on imbalanced data; ignoring per-class recall.
- **Trusting raw softmax confidence** — calibrate before using thresholds.
- **Training from scratch** on small data instead of transfer learning.

## [summary] Key takeaways

- Image classification = backbone features + classifier head, usually starting from pretrained weights.
- Use group-aware splits, realistic augmentation, and a solid training recipe.
- Evaluate with top-k, per-class metrics, confusion analysis, calibration and robustness slices.
- Watch for distribution shift in deployment; monitor and collect hard examples.
