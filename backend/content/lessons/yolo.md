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

### How it works inside

Below is how YOLO prepares an image and reads its output, in NumPy so you can run it in the browser.
