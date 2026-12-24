---
slug: object-detection
summary: Object detection finds what is in an image and where, as class labels with bounding boxes. Learn box formats and IoU, the evolution from sliding windows to two-stage (R-CNN family) and one-stage (SSD, RetinaNet, YOLO) detectors to anchor-free and transformer-based (DETR) models, box encoding and regression losses, non-maximum suppression, class imbalance and focal loss, and evaluation with precision–recall curves and mAP at IoU thresholds. A sliding-window detector, NMS and the full mAP computation are built from scratch.
difficulty: intermediate
minutes: 50
prerequisites: [cnn, image-classification]
visualizations: [convolution]
next: yolo
tags: [object detection, bounding boxes, iou, non maximum suppression, anchors, faster r-cnn, ssd, retinanet, focal loss, detr, map, coco]
practice:
  - q: "Compute IoU between boxes A = [0, 0, 10, 10] and B = [5, 5, 15, 15] (x1, y1, x2, y2)."
    solution: "The intersection is [5, 5, 10, 10] = 5 × 5 = 25. The union is 100 + 100 − 25 = 175. IoU = 25/175 = 0.143."
  - q: "Why is non-maximum suppression needed, and what goes wrong if its IoU threshold is too low?"
    solution: "Detectors output many overlapping boxes for the same object (neighbouring anchors or positions all fire). NMS keeps the highest-scoring box and removes others that overlap it above an IoU threshold. If the threshold is too low (e.g. 0.2), boxes of different but nearby objects, such as people in a crowd, get suppressed, which lowers recall. If it is too high, duplicates remain and precision drops."
  - q: "What does mAP@[.5:.95] measure versus mAP@0.5?"
    solution: "mAP@0.5 counts a detection as correct if IoU ≥ 0.5 with a matching ground-truth box, which is lenient on localisation. COCO's mAP@[.5:.95] averages AP over IoU thresholds 0.50, 0.55, …, 0.95, rewarding precise box placement. Both average AP over classes."
interview:
  - q: "Compare two-stage and one-stage detectors and when you'd choose each."
    a: "Two-stage detectors (Faster R-CNN, Mask R-CNN) first propose regions (an RPN), then classify and refine each region with RoI pooling. They have historically been more accurate, especially for small objects, but are slower. One-stage detectors (SSD, RetinaNet, the YOLO family, FCOS) predict classes and boxes densely in a single pass, are faster and simpler to deploy, and now often match two-stage accuracy thanks to focal loss, better necks (FPN or PAN) and training recipes. Transformer detectors (DETR, RT-DETR, DINO) predict sets of boxes with bipartite matching and need no NMS, reaching state-of-the-art accuracy with real-time variants available. Choose by latency and hardware budget, object scale, dataset size and ecosystem: YOLO-style or RT-DETR for real-time edge deployment, two-stage or large DETR models for maximum accuracy or instance segmentation needs. Always evaluate mAP on your own data, plus speed on the target device."
quiz:
  - kind: numeric
    prompt: "IoU of [0,0,4,4] and [2,0,6,4]? (3 decimals)"
    answer: 0.333
    tolerance: 0.001
    explanation: "8 / (16 + 16 − 8) = 8/24."
  - kind: mcq
    prompt: "Focal loss addresses:"
    options: ["Slow inference", "Extreme foreground/background class imbalance in dense detectors", "Small batch sizes", "Box format conversion"]
    answer: 1
    explanation: "Down-weights easy negatives."
  - kind: mcq
    prompt: "DETR avoids NMS by:"
    options: ["Using anchors", "Predicting a fixed set of boxes matched one-to-one to ground truth (Hungarian matching)", "Using sliding windows", "Ignoring overlaps"]
    answer: 1
    explanation: "Set prediction."
---

## [overview] What is object detection?

Output: a list of **(class, confidence, box)** per image. Box formats: `[x1, y1, x2, y2]` (corners), `[x, y, w, h]` (COCO), `[cx, cy, w, h]` normalised (YOLO).

| Family | Examples | Idea |
|---|---|---|
| Classical | sliding windows + HOG/SVM, Viola–Jones | exhaustive windows |
| Two-stage | R-CNN → Fast → **Faster R-CNN**, Mask R-CNN | region proposals + refinement |
| One-stage | SSD, **RetinaNet** (focal loss), **YOLO**, FCOS, CenterNet | dense predictions |
| Transformer | **DETR**, Deformable DETR, RT-DETR, DINO | set prediction, no NMS |
| Open-vocabulary | OWL-ViT, Grounding DINO, YOLO-World | detect from text prompts |

Components: backbone (ResNet, CSP, ViT) → neck (FPN/PAN multi-scale features) → head (class + box per location/anchor) → post-processing (decode, threshold, NMS).

## [why] Why this matters for AI engineers

- Detection underpins retail analytics, autonomous driving, robotics, security, medical imaging, document layout analysis and more.
- Engineering choices (input size, anchors, NMS thresholds, confidence thresholds) strongly affect real-world performance.
- mAP and IoU are the lingua franca for comparing models — and are easy to misuse.

## [intuition] The intuition

Classification asks "is there a cat in this photo?" Detection asks "draw a box around every cat and dog." A detector looks at every region of the image (cleverly, not one window at a time), predicts "object here? which class? exact box?", and then cleans up duplicate guesses for the same object.

## [technical] How it works

### Box regression

Predict offsets relative to an anchor/prior $(a_x, a_y, a_w, a_h)$: $t_x = (x - a_x)/a_w$, $t_w = \log(w/a_w)$. Losses: smooth L1, or IoU-based (GIoU, DIoU, CIoU) which directly optimise overlap.

### Classification and imbalance

Most locations are background → focal loss $\text{FL}(p_t) = -\alpha (1 - p_t)^\gamma \log p_t$ down-weights easy negatives.

### NMS

Sort by score; repeatedly keep the top box and drop others with IoU > threshold (per class). Variants: soft-NMS, class-agnostic NMS.

### mAP

Per class: sort detections by confidence, mark TP if IoU ≥ t with an unmatched GT box (else FP), compute precision–recall curve, AP = area under the interpolated curve; mAP = mean over classes (and IoU thresholds for COCO).

```pysnippet
import torch, torchvision
model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT").eval()
with torch.no_grad():
    out = model([torchvision.transforms.functional.to_tensor(img)])[0]   # boxes (x1,y1,x2,y2), labels, scores
keep = out["scores"] > 0.5
keep_idx = torchvision.ops.nms(out["boxes"][keep], out["scores"][keep], iou_threshold=0.5)
# metrics: torchmetrics.detection.MeanAveragePrecision or pycocotools COCOeval
```

## [simple] A simple program to start with

IoU tells you how well a guessed box covers the real box.

```python
def area(box):
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)

def iou(a, b):
    shared = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return area(shared) / (area(a) + area(b) - area(shared))

real = (0, 0, 10, 10)
print("Same box:", iou(real, (0, 0, 10, 10)))
print("Half right:", round(iou(real, (5, 0, 15, 10)), 2))
print("Far away:", iou(real, (20, 20, 30, 30)))
```

```output
Same box: 1.0
Half right: 0.33
Far away: 0.0
```

**What it does:** IoU = the shared area ÷ the area covered by both boxes. 1 is perfect and 0 means they do not touch. Often, 0.5 or more counts as a correct detection.

## [example] Worked example: AP for one class

3 ground-truth objects; 5 detections sorted by score: TP, TP, FP, TP, FP. Precision/recall after each: (1.00, 0.33), (1.00, 0.67), (0.67, 0.67), (0.75, 1.00), (0.60, 1.00). Interpolated precision: 1.0 up to recall 0.67, then 0.75 up to recall 1.0 → AP = 0.67 × 1.0 + 0.33 × 0.75 = **0.917**.

## [python_full] Full program (longer)

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(0)

def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
def nms(boxes, scores, thr=0.5):
    order, keep = list(np.argsort(-scores)), []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if iou(boxes[i], boxes[j]) <= thr]
    return keep
def average_precision(dets, gts, thr=0.5):
    """dets: list of (image_id, score, box); gts: dict image_id -> list of boxes."""
    dets = sorted(dets, key=lambda d: -d[1])
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp = []
    for img_id, _, box in dets:
        ious = [iou(box, g) for g in gts.get(img_id, [])]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= thr and not used[img_id][j]:
            used[img_id][j] = True
            tp.append(1)
        else:
            tp.append(0)
    tp = np.array(tp)
    n_gt = sum(len(v) for v in gts.values())
    recall = np.cumsum(tp) / n_gt
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    prec_interp = np.maximum.accumulate(precision[::-1])[::-1]
    r = np.concatenate([[0], recall])
    return float(np.sum((r[1:] - r[:-1]) * prec_interp))

print(f"IoU([0,0,10,10],[5,5,15,15]) = {iou([0, 0, 10, 10], [5, 5, 15, 15]):.3f}")
# Worked example: TP, TP, FP, TP, FP with 3 ground truths -> build matching boxes
gts = {0: [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50]]}
dets = [(0, .9, [0, 0, 10, 10]), (0, .8, [20, 20, 30, 30]), (0, .7, [60, 60, 70, 70]), (0, .6, [40, 40, 50, 50]), (0, .5, [80, 80, 90, 90])]
print(f"worked example AP = {average_precision(dets, gts):.3f}")

# A complete (tiny) detector: sliding windows + a learned template score + NMS, evaluated with AP
def make_image(n_obj):
    img = rng.normal(0, 0.3, (64, 64))
    boxes = []
    for qy, qx in rng.permutation([(0, 0), (0, 32), (32, 0), (32, 32)])[:n_obj]:    # one object per quadrant, no overlaps
        s = int(rng.integers(11, 14))
        x, y = qx + rng.integers(0, 32 - s), qy + rng.integers(0, 32 - s)
        img[y:y + s, x:x + s] += 1.0
        img[y + 2:y + s - 2, x + 2:x + s - 2] -= 0.6   # hollow squares
        boxes.append([int(x), int(y), int(x + s), int(y + s)])
    return img, boxes
def detect(img, wins=(12,), stride=1, score_thr=0.4, nms_thr=None):
    all_boxes, all_scores = [], []
    for win in wins:                                                        # one pass per window size = multi-scale
        b, sc = detect_one(img, win, stride, score_thr)
        all_boxes += list(b)
        all_scores += list(sc)
    boxes, sc = np.array(all_boxes), np.array(all_scores)
    if nms_thr is not None and len(boxes):
        k = nms(boxes, sc, nms_thr)
        boxes, sc = boxes[k], sc[k]
    return boxes, sc
def detect_one(img, win, stride, score_thr):
    t = -0.6 * np.ones((win, win))
    t[0, :] = t[-1, :] = t[:, 0] = t[:, -1] = 1.0
    t[1, 1:-1] = t[-2, 1:-1] = t[1:-1, 1] = t[1:-1, -2] = 1.0
    t = (t - t.mean()) / t.std()
    wins = sliding_window_view(img, (win, win))[::stride, ::stride]
    z = (wins - wins.mean((-1, -2), keepdims=True)) / (wins.std((-1, -2), keepdims=True) + 1e-6)
    scores = (z * t).mean((-1, -2))
    ys, xs = np.nonzero(scores > score_thr)
    boxes = np.array([[x * stride, y * stride, x * stride + win, y * stride + win] for y, x in zip(ys, xs)])
    return boxes, scores[ys, xs]
images = [make_image(int(rng.integers(1, 5))) for _ in range(30)]
gts = {i: b for i, (_, b) in enumerate(images)}
print(f"{sum(len(v) for v in gts.values())} objects of size 11-13 px in {len(images)} images")
for label, wins, thr in [("12px window, no NMS", (12,), None), ("12px window + NMS 0.3", (12,), 0.3),
                         ("11/12/13px windows + NMS 0.3", (11, 12, 13), 0.3)]:
    dets = []
    for i, (img, _) in enumerate(images):
        b, s = detect(img, wins, nms_thr=thr)
        dets += [(i, float(sc), list(bb)) for bb, sc in zip(b, s)]
    print(f"{label:30s}: {len(dets):4d} detections, AP@0.5 {average_precision(dets, gts, 0.5):.3f}, AP@0.75 {average_precision(dets, gts, 0.75):.3f}")
print("NMS removes duplicates (each duplicate is a false positive); multi-scale windows find objects whose size")
print("doesn't match a single window - the same reasons real detectors use NMS and feature pyramids")
```

## [mistakes] Common mistakes

- **Mixing box formats** (xywh vs xyxy, normalised vs pixels) — a top source of bugs.
- **Evaluating with the wrong IoU threshold** or comparing mAP@0.5 to mAP@[.5:.95].
- **One global confidence threshold** for all classes and use cases — tune per need.
- **Aggressive NMS** in crowded scenes.
- **Ignoring small objects** — input resolution and multi-scale features matter.
- **Annotation inconsistency** (tight vs loose boxes, missing labels) capping achievable mAP.

## [summary] Key takeaways

- Detection predicts class + box per object; IoU measures overlap.
- Detectors evolved from sliding windows to two-stage, one-stage and transformer set prediction.
- Post-processing (decode, threshold, NMS) is part of the model's behaviour.
- Evaluate with precision–recall and mAP at stated IoU thresholds, per class and per object size.
