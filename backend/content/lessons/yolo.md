---
slug: yolo
summary: YOLO (You Only Look Once) is the most widely deployed family of real-time object detectors. Learn the core idea of dense single-pass grid predictions, how outputs are encoded and decoded (objectness, class scores and box offsets per cell or anchor), how the architecture evolved (Darknet backbones, anchors, CSP/PAN necks, decoupled anchor-free heads, NMS-free training in recent versions), training (label assignment, CIoU/DFL losses, mosaic augmentation), the dataset format, and deploying with export and quantisation. A YOLO-style head is decoded in NumPy, with letterboxing, confidence filtering and NMS, and the latency trade-offs are quantified.
difficulty: intermediate
minutes: 45
prerequisites: [object-detection]
visualizations: [convolution]
next: image-segmentation
tags: [yolo, real-time detection, ultralytics, anchors, anchor-free, letterbox, mosaic augmentation, ciou, nms, onnx, tensorrt, edge deployment]
practice:
  - q: "A YOLO label file line reads '2 0.5 0.4 0.2 0.3' for a 640×480 image. What box is this in pixels (x1, y1, x2, y2)?"
    solution: "The format is class cx cy w h, normalised. cx = 0.5×640 = 320, cy = 0.4×480 = 192, w = 0.2×640 = 128, h = 0.3×480 = 144. So x1 = 320 − 64 = 256, y1 = 192 − 72 = 120, x2 = 384, y2 = 264, class 2."
  - q: "Why does YOLO letterbox images instead of simply resizing to 640×640?"
    solution: "Plain resizing distorts the aspect ratio, which stretches objects and hurts accuracy, because the model was trained on undistorted shapes. Letterboxing scales the image uniformly so its long side fits, then pads the rest with a constant colour. Predicted boxes must then be mapped back by subtracting the padding and dividing by the scale."
interview:
  - q: "You need to detect forklifts and people at 30 FPS on an edge device. How would you approach it with YOLO?"
    a: "Collect and label representative footage (different cameras, lighting, occlusions, night shifts) in YOLO format, splitting by camera or day to avoid leakage. Start from a pretrained small model (the n or s variant) at an input size that keeps small, distant people detectable (640, or higher if needed). Fine-tune with mosaic, HSV and scale augmentation, and check per-class mAP and recall on people (the safety-critical class), plus performance by distance and lighting. Export to the device runtime (TensorRT FP16/INT8 on Jetson, OpenVINO on Intel, Core ML or TFLite on mobile), calibrate INT8 with representative images, and re-validate mAP after export. Measure end-to-end FPS including pre- and post-processing and NMS. Tune the confidence and NMS thresholds per class for the use case (lower confidence for people to favour recall). Add tracking (ByteTrack) for stable counts, monitor drift, and set up a hard-example collection loop."
quiz:
  - kind: mcq
    prompt: "'You Only Look Once' refers to:"
    options: ["Training for one epoch", "Predicting all boxes in a single forward pass", "One class per image", "One anchor"]
    answer: 1
    explanation: "Dense single-stage prediction."
  - kind: mcq
    prompt: "YOLO label format per object is:"
    options: ["x1 y1 x2 y2 in pixels", "class cx cy w h normalised to 0–1", "polygon only", "COCO JSON only"]
    answer: 1
    explanation: "One .txt per image."
  - kind: mcq
    prompt: "Mosaic augmentation:"
    options: ["Blurs the image", "Combines four training images into one, improving context and small-object learning", "Converts to grayscale", "Removes labels"]
    answer: 1
    explanation: "Popularised by YOLOv4/v5."
---

## [overview] What is YOLO?

A family of **one-stage, real-time detectors**: the image goes through a CNN once, and every grid cell (at several scales) predicts boxes, objectness and class scores.

| Version (approx.) | Notable ideas |
|---|---|
| v1 (2016) | S×S grid, each cell predicts B boxes + classes |
| v2/v3 | anchors, multi-scale predictions, Darknet-53 |
| v4/v5 | CSP backbones, PAN neck, mosaic, CIoU, strong training recipes; PyTorch ecosystem |
| YOLOX, v6–v8 | **anchor-free**, decoupled heads, better label assignment (SimOTA/TAL), DFL loss |
| v9–v11+ | efficiency improvements; some versions train for **NMS-free** one-to-one outputs |
| Task variants | segmentation, pose/keypoints, oriented boxes, classification, open-vocabulary (YOLO-World) |

Pipeline: **letterbox → model → decode (grid + offsets → boxes) → confidence filter → NMS → scale back**.

## [why] Why this matters for AI engineers

- YOLO is the default choice for **real-time detection** on GPUs, edge devices and phones.
- The ecosystem (training CLI, export to ONNX/TensorRT/OpenVINO/CoreML/TFLite) makes it production-friendly.
- Understanding decoding and post-processing lets you debug wrong boxes, slow pipelines and export mismatches.

## [intuition] The intuition

Lay a grid over the image. Each cell is responsible for objects whose centre falls in it and says: "I think there's a person here, centred slightly right of my middle, about this wide and tall." Coarse grids catch big objects, fine grids catch small ones. All cells answer at once — that's why it's fast.

## [technical] How it works

### Decoding (anchor-free style)

For a cell (i, j) at stride s, the head predicts distances or offsets; e.g. centre $= (j + \sigma(t_x) \cdot 2 - 0.5) \cdot s$, size $= $ anchor $\times (2\sigma(t_w))^2$ (v5) or left/top/right/bottom distances (v8). Score = objectness × class probability (or class score directly).

### Training

Label assignment (which predictions are positives), losses: classification (BCE), box (CIoU + DFL), objectness. Augmentation: mosaic, mixup, HSV, scale/translate, flips; close mosaic for final epochs.

### Deployment

Export → FP16/INT8, fixed input size, batch; fuse NMS into the graph or use NMS-free variants; measure end-to-end latency.

```pysnippet
from ultralytics import YOLO
model = YOLO("yolo11s.pt")                                     # pretrained on COCO
model.train(data="forklifts.yaml", imgsz=640, epochs=100, batch=16, mosaic=1.0, close_mosaic=10)
metrics = model.val()                                          # mAP50, mAP50-95 per class
results = model.predict("frame.jpg", conf=0.25, iou=0.7)       # boxes.xyxy, boxes.conf, boxes.cls
model.export(format="onnx", dynamic=False, half=True)          # or "engine" (TensorRT), "openvino", "coreml"
# forklifts.yaml: path, train/val image dirs, names: {0: person, 1: forklift}; labels: class cx cy w h (normalised)
```

## [simple] A simple program to start with

YOLO finds many boxes for the same object. We keep the best box and drop those that cover the same place.

```python
boxes = [                      # name, position, how sure
    ("dog", 10, 0.9),
    ("dog", 11, 0.7),
    ("cat", 50, 0.8),
]

kept = []
for name, position, sure in sorted(boxes, key=lambda box: box[2], reverse=True):
    same_place = any(abs(position - other[1]) < 5 for other in kept)
    if not same_place:
        kept.append((name, position, sure))

print(kept)
```

```output
[('dog', 10, 0.9), ('cat', 50, 0.8)]
```

**What it does:** The two dog boxes are almost at the same position, so only the surer one stays. This step is called **non-maximum suppression**.

## [example] Worked example: grid sizes

At 640×640 with strides 8, 16, 32: grids of 80×80, 40×40, 20×20 = 6,400 + 1,600 + 400 = **8,400 predictions** per image (anchor-free, one per cell) — which is why post-processing (filter + NMS) matters for speed.

## [python] In code

### Detect objects with YOLO

Install it first with `pip install ultralytics`. The first run downloads a small trained model.

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")                      # n = nano, the smallest model
results = model("street.jpg", conf=0.4)         # your own picture

for box in results[0].boxes:
    name = model.names[int(box.cls)]
    print(name, f"{float(box.conf):.0%}", [round(v) for v in box.xyxy[0].tolist()])

results[0].save("street_with_boxes.jpg")
```

Each line shows what was found, how sure the model is, and the corners of its box.

### Train it on your own pictures

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
model.train(data="my_data.yaml", epochs=50, imgsz=640)
print(model.val().box.map50)                    # detection quality, from 0 to 1
```

`my_data.yaml` lists the folders with your pictures and the names of the things to find.

## [python_full] How it works inside

Below is how YOLO prepares an image and reads its output, in NumPy so you can run it in the browser.

```python
import numpy as np

rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# 1) Letterbox: 1280x720 frame -> 640x640 input, and mapping boxes back
def letterbox_params(w, h, size=640):
    r = min(size / w, size / h)
    nw, nh = round(w * r), round(h * r)
    return r, (size - nw) / 2, (size - nh) / 2
r, padx, pady = letterbox_params(1280, 720)
print(f"letterbox scale {r}, padding x {padx}, y {pady}")
def to_original(box, r, padx, pady):
    x1, y1, x2, y2 = box
    return [(x1 - padx) / r, (y1 - pady) / r, (x2 - padx) / r, (y2 - pady) / r]
print("model box [300, 260, 380, 380] -> original frame", to_original([300, 260, 380, 380], r, padx, pady))

# 2) YOLO label line -> pixels
def yolo_to_xyxy(line, W, H):
    c, cx, cy, w, h = map(float, line.split())
    return int(c), [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
print("label '2 0.5 0.4 0.2 0.3' on 640x480 ->", yolo_to_xyxy("2 0.5 0.4 0.2 0.3", 640, 480))

# 3) Decode a simulated multi-scale YOLO head (v5-style offsets with anchors)
strides = [8, 16, 32]
anchors = {8: [(10, 13), (16, 30), (33, 23)], 16: [(30, 61), (62, 45), (59, 119)], 32: [(116, 90), (156, 198), (373, 326)]}
n_classes = 3
true_objects = [(1, [200, 150, 260, 300]), (0, [400, 380, 560, 520])]       # (class, box) in 640x640 input
raw = {s: rng.normal(-6, 1, (640 // s, 640 // s, 3, 5 + n_classes)) for s in strides}   # mostly "no object"
def plant(cls, box, s, a, jitter):                                                   # make the head 'predict' an object
    cx, cy, w, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1]
    i, j = int(cy // s), int(cx // s)
    aw, ah = anchors[s][a]
    for di, dj in [(0, 0), (0, 1), (1, 0)][:jitter]:                                  # neighbouring cells fire too -> duplicates
        tx = np.log(((cx / s - (j + dj) + 0.5) / 2) / (1 - (cx / s - (j + dj) + 0.5) / 2 + 1e-9) + 1e-9) if 0 < (cx / s - (j + dj) + 0.5) / 2 < 1 else 0
        ty = np.log(((cy / s - (i + di) + 0.5) / 2) / (1 - (cy / s - (i + di) + 0.5) / 2 + 1e-9) + 1e-9) if 0 < (cy / s - (i + di) + 0.5) / 2 < 1 else 0
        tw, th = [np.log(np.sqrt(v / an) / 2 / (1 - np.sqrt(v / an) / 2)) for v, an in ((w, aw), (h, ah))]
        conf = 4.0 - 1.5 * (di + dj)
        cls_logits = np.full(n_classes, -4.0)
        cls_logits[cls] = 4.0
        raw[s][i + di, j + dj, a] = [tx, ty, tw, th, conf, *cls_logits]
plant(1, true_objects[0][1], 16, 0, 3)
plant(0, true_objects[1][1], 32, 0, 3)

def decode(raw, conf_thr=0.25):
    boxes, scores, classes = [], [], []
    for s, out in raw.items():
        gy, gx = np.mgrid[:out.shape[0], :out.shape[1]]
        p = sigmoid(out)
        anc = np.array(anchors[s])
        cx = (gx[..., None] + p[..., 0] * 2 - 0.5) * s
        cy = (gy[..., None] + p[..., 1] * 2 - 0.5) * s
        w = (p[..., 2] * 2) ** 2 * anc[:, 0]
        h = (p[..., 3] * 2) ** 2 * anc[:, 1]
        score = p[..., 4:5] * p[..., 5:]
        cls = score.argmax(-1)
        best = score.max(-1)
        m = best > conf_thr
        boxes += list(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)[m])
        scores += list(best[m])
        classes += list(cls[m])
    return np.array(boxes), np.array(scores), np.array(classes)
def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
def nms(boxes, scores, classes, thr=0.5):
    order, keep = list(np.argsort(-scores)), []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if classes[j] != classes[i] or iou(boxes[i], boxes[j]) <= thr]
    return keep
total = sum(o.shape[0] * o.shape[1] * o.shape[2] for o in raw.values())
boxes, scores, classes = decode(raw)
print(f"\nraw predictions {total}; after confidence filter {len(boxes)}")
keep = nms(boxes, scores, classes)
for k in keep:
    print(f"  class {int(classes[k])} score {float(scores[k]):.2f} box {np.round(boxes[k]).astype(int).tolist()}")
print("ground truth:", true_objects)
print(f"anchor-free head at 640 (one prediction per cell): {sum((640 // s) ** 2 for s in strides)} predictions")

# 4) Speed/accuracy trade-off: input size vs relative compute
for size in (320, 480, 640, 960):
    print(f"imgsz {size}: relative FLOPs {(size / 640) ** 2:.2f}x, smallest-stride grid {size // 8}x{size // 8}")
```

## [mistakes] Common mistakes

- **Resizing without letterboxing** or forgetting to undo padding/scale when mapping boxes back.
- **Wrong label format** (pixels vs normalised, xyxy vs cxcywh) — check visualisations of labels.
- **Too-high confidence threshold** for safety-critical classes; one threshold for all classes.
- **Measuring only model latency** — pre-processing, NMS and data transfer often dominate.
- **Not re-validating after export/quantisation** (accuracy drops, NMS differences).
- **Small objects at low input size** — increase imgsz or tile the image.

## [summary] Key takeaways

- YOLO predicts boxes densely in one pass over multi-scale grids, then filters and applies NMS.
- Modern versions are anchor-free with decoupled heads and strong augmentation (mosaic) and losses (CIoU, DFL).
- Letterboxing and correct decoding are essential; labels are `class cx cy w h` normalised.
- Deploy with export + FP16/INT8, measuring end-to-end latency and mAP after conversion.
