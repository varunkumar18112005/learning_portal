---
slug: opencv
summary: OpenCV is the workhorse library for practical computer vision, covering image I/O and video capture, colour conversion, filtering, thresholding, morphology, contours and connected components, geometric transforms and homographies, feature detection and matching, template matching, camera calibration, drawing, and running DNN models. Learn its conventions (BGR order, uint8, (x, y) versus (row, col)) and common pipelines such as document scanning, object counting and measurement. Connected components, template matching and homography estimation are implemented in NumPy to show what the cv2 calls do.
difficulty: intermediate
minutes: 45
prerequisites: [image-processing]
visualizations: [convolution]
next: object-detection
tags: [opencv, cv2, contours, connected components, homography, perspective transform, template matching, feature matching, orb, video capture, camera calibration]
practice:
  - q: "cv2.imread returns an image whose colours look wrong when shown with matplotlib. Why?"
    solution: "OpenCV loads colour images in BGR channel order, while matplotlib (and most deep-learning models) expect RGB. Convert with cv2.cvtColor(img, cv2.COLOR_BGR2RGB) or img[..., ::-1]. Also check the dtype (uint8 0–255 versus float 0–1) and that the image actually loaded, since imread returns None on failure."
  - q: "How many point correspondences are needed to compute a homography, and why?"
    solution: "At least four, with no three of them collinear. A homography is a 3×3 matrix defined up to scale, so it has 8 degrees of freedom, and each point pair gives 2 equations (x and y). In practice you use many matches with RANSAC (cv2.findHomography(..., cv2.RANSAC)) to reject outliers."
interview:
  - q: "Describe a classical OpenCV pipeline to count and measure objects (e.g. pills) on a tray image."
    a: "Capture under controlled lighting with a fixed camera, and calibrate the scale (pixels per mm) using a reference object or camera calibration. Preprocess: convert to grayscale or a useful colour space (HSV to separate pill colour from background), blur to reduce noise, then threshold (Otsu or adaptive) to get a binary mask. Clean it with morphological opening and closing. Separate touching objects with a distance transform and watershed if needed. Find contours or connected components with stats, filter by area or shape (circularity, aspect ratio) to drop noise, then measure area, size (minAreaRect) and colour statistics, converting to real units. Draw the results for QA. Validate the counts against labelled images and handle failure cases (glare, overlaps). If variability is high, switch to a learned detector or segmenter, and keep OpenCV for pre- and post-processing."
quiz:
  - kind: mcq
    prompt: "OpenCV's default colour channel order is:"
    options: ["RGB", "BGR", "HSV", "LAB"]
    answer: 1
    explanation: "Convert before feeding RGB models."
  - kind: mcq
    prompt: "cv2.warpPerspective with a homography is used for:"
    options: ["Blurring", "Rectifying a planar surface (e.g. a document photographed at an angle)", "Edge detection", "Video encoding"]
    answer: 1
    explanation: "Document scanners, bird's-eye views."
  - kind: mcq
    prompt: "cv2.connectedComponentsWithStats returns, per component:"
    options: ["Only labels", "Bounding box, area and centroid", "Colour histograms", "Edges"]
    answer: 1
    explanation: "stats + centroids."
---

## [overview] What is OpenCV?

An open-source C++ library with Python bindings (`cv2`) for real-time computer vision.

| Area | Key functions |
|---|---|
| I/O | `imread`, `imwrite`, `VideoCapture`, `VideoWriter` |
| Colour | `cvtColor` (BGR↔RGB/GRAY/HSV/LAB), `inRange` |
| Filtering | `GaussianBlur`, `medianBlur`, `bilateralFilter`, `filter2D`, `Sobel`, `Canny` |
| Thresholding | `threshold` (+ OTSU), `adaptiveThreshold` |
| Morphology | `erode`, `dilate`, `morphologyEx` |
| Shapes | `findContours`, `contourArea`, `boundingRect`, `minAreaRect`, `connectedComponentsWithStats`, `watershed` |
| Geometry | `resize`, `warpAffine`, `getPerspectiveTransform`, `findHomography`, `warpPerspective`, `remap` |
| Features | ORB/SIFT/AKAZE detectors, `BFMatcher`, `matchTemplate` |
| Calibration | `findChessboardCorners`, `calibrateCamera`, `undistort` |
| DNN | `cv2.dnn.readNet` (ONNX), blob preprocessing |
| Drawing | `rectangle`, `circle`, `putText`, `drawContours` |

Conventions: **BGR**, `uint8`, shape `(H, W, C)` indexed `[row, col]`, but points/sizes as **`(x, y)` / `(width, height)`**.

## [why] Why this matters for AI engineers

- Almost every deployed vision system uses OpenCV for **capture, preprocessing, post-processing and visualisation** around neural models.
- Classical pipelines solve many industrial problems quickly with no training data.
- Convention bugs (BGR, (x, y) vs (row, col), dtype) are among the most common CV production defects.

## [intuition] The intuition

If deep learning is the brain of a vision system, OpenCV is the eyes and hands: it grabs frames from cameras, cleans and reshapes them, and after the model decides, it measures, draws and crops the results.

## [technical] How it works

### Common pipelines

- **Document scanner**: grayscale → blur → Canny → largest 4-point contour → `getPerspectiveTransform` → `warpPerspective` → adaptive threshold.
- **Counting/measuring**: threshold → morphology → connected components/contours → filter by area/shape → measure in calibrated units.
- **Image alignment**: ORB keypoints → descriptor matching → `findHomography` with RANSAC → warp.
- **Video analytics**: `VideoCapture` loop → background subtraction (`createBackgroundSubtractorMOG2`) → contours → tracking.

```pysnippet
import cv2, numpy as np
img = cv2.imread("tray.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(cv2.GaussianBlur(gray, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
objects = [s for s in stats[1:] if s[cv2.CC_STAT_AREA] > 200]
for x, y, w, h, area in objects:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
# Document rectification
H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
flat = cv2.warpPerspective(img, H, (800, 1100))
```

## [example] Worked example: pixels to millimetres

A 20 mm reference coin spans 160 px → 8 px/mm. A component with area 12,800 px² → 12,800 / 64 = 200 mm²; bounding box 160 × 80 px → 20 × 10 mm.

## [python] In code

### Read, change and save an image

Install it first with `pip install opencv-python`, and put a picture called `photo.jpg` next to your program.

```python
import cv2

image = cv2.imread("photo.jpg")
if image is None:
    raise SystemExit("photo.jpg was not found")

height, width = image.shape[:2]
print("size:", width, "x", height)

small = cv2.resize(image, (width // 2, height // 2))
gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 100, 200)

cv2.imwrite("edges.jpg", edges)
```

OpenCV stores colours as blue, green, red (BGR), not RGB.

### Draw on an image

```python
import cv2
import numpy as np

canvas = np.full((300, 400, 3), 255, dtype=np.uint8)          # a white picture
cv2.rectangle(canvas, (50, 50), (200, 150), (0, 0, 255), 3)
cv2.circle(canvas, (300, 100), 40, (255, 0, 0), -1)           # -1 fills the circle
cv2.putText(canvas, "Hello OpenCV", (60, 250), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
cv2.imwrite("drawing.png", canvas)
```

### Count objects in a picture

```python
import cv2
import numpy as np

picture = np.zeros((200, 300), dtype=np.uint8)
cv2.circle(picture, (60, 100), 30, 255, -1)
cv2.circle(picture, (150, 60), 20, 255, -1)
cv2.rectangle(picture, (210, 120), (270, 170), 255, -1)

contours, _ = cv2.findContours(picture, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print("objects found:", len(contours))
for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    print("at", (x, y), "size", w, "x", h)
```

### How it works inside

Below is what some OpenCV functions do inside, written in NumPy so you can run it in the browser.
