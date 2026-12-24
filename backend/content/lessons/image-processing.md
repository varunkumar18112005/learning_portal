---
slug: image-processing
summary: Classical image processing treats images as arrays of numbers and transforms them with point operations, filters and geometry. Learn pixels, channels and colour spaces (RGB, grayscale, HSV), histograms and equalisation, brightness, contrast and gamma, convolution filters (box, Gaussian, median, sharpening), edge detection with Sobel, thresholding with Otsu's method, morphology, and resizing and interpolation. Each is implemented from scratch in NumPy and measured (PSNR, segmentation accuracy) on a synthetic image with a known ground truth.
difficulty: beginner
minutes: 45
prerequisites: [numpy, vectors-matrices]
visualizations: [convolution]
next: image-classification
tags: [image processing, pixels, color spaces, histogram equalization, convolution, gaussian blur, median filter, sobel, edge detection, otsu, thresholding, morphology, interpolation]
practice:
  - q: "Why does a median filter remove salt-and-pepper noise better than a Gaussian blur?"
    solution: "Salt-and-pepper noise is a few extreme outlier pixels (0 or 255). A Gaussian or box blur averages them into their neighbourhood, spreading the outlier and leaving a smudge. The median of a 3×3 window ignores a minority of outliers, so it returns a typical neighbourhood value and preserves edges better, because the median doesn't blend across a sharp boundary the way averaging does."
  - q: "Convert the RGB pixel (200, 100, 50) to grayscale with the luminance weights 0.299, 0.587, 0.114."
    solution: "0.299×200 + 0.587×100 + 0.114×50 = 59.8 + 58.7 + 5.7 = 124.2, so about 124. Green gets the largest weight because human vision is most sensitive to it."
  - q: "What does Otsu's method choose?"
    solution: "The global threshold that maximises the between-class variance (equivalently, minimises the within-class variance) of the two pixel groups it creates — the threshold that best separates a bimodal histogram into foreground and background, with no manual tuning."
interview:
  - q: "Why do classical image-processing skills still matter in the deep-learning era?"
    a: "Real pipelines need preprocessing and postprocessing: resizing with the right interpolation and aspect handling, colour-space conversion (BGR vs RGB bugs are common), normalisation, denoising, deskewing documents before OCR, thresholding and morphology to clean segmentation masks, contour extraction and measurement from model outputs, and data augmentation. Classical methods are also fast, interpretable and need no training data, so they're good for constrained industrial settings (fixed lighting, barcode or part inspection) and as baselines. Understanding convolution and filtering also explains what CNN layers learn."
quiz:
  - kind: mcq
    prompt: "A Sobel filter is used to detect:"
    options: ["Colours", "Edges (intensity gradients)", "Faces", "Text"]
    answer: 1
    explanation: "Approximates horizontal/vertical derivatives."
  - kind: mcq
    prompt: "Histogram equalisation:"
    options: ["Blurs the image", "Spreads intensities to use the full range, increasing contrast", "Detects edges", "Removes colour"]
    answer: 1
    explanation: "Maps via the cumulative histogram."
  - kind: numeric
    prompt: "Grayscale value of RGB (0, 255, 0) with weights 0.299/0.587/0.114? (1 decimal)"
    answer: 149.7
    tolerance: 0.1
    explanation: "0.587 × 255."
  - kind: mcq
    prompt: "Morphological opening (erode then dilate) mainly:"
    options: ["Fills holes", "Removes small bright specks while keeping larger shapes", "Sharpens edges", "Changes colour"]
    answer: 1
    explanation: "Closing fills small holes."
---

## [overview] What is image processing?

A digital image is an array: grayscale `H × W`, colour `H × W × 3` (RGB, or **BGR in OpenCV**), values 0–255 (uint8) or 0–1 (float).

| Operation | Examples | Purpose |
|---|---|---|
| Point ops | brightness, contrast, gamma, thresholding | adjust intensities |
| Histogram ops | equalisation, CLAHE | contrast |
| Colour spaces | RGB, grayscale, HSV, LAB, YCrCb | separate colour from brightness |
| Linear filters (convolution) | box/Gaussian blur, sharpen, Sobel/Laplacian | smooth, enhance, edges |
| Non-linear filters | median, bilateral | denoise preserving edges |
| Morphology | erode, dilate, open, close | clean binary masks |
| Geometry | resize, rotate, affine, perspective warp | align, normalise |
| Segmentation (classical) | Otsu, adaptive threshold, watershed, contours | find objects |

## [why] Why this matters for AI engineers

- Every vision model needs **correct preprocessing** (size, colour order, normalisation) — mismatches silently destroy accuracy.
- Post-processing model outputs (masks, boxes) uses thresholding, morphology and contours.
- Classical methods are fast, explainable baselines and often sufficient in controlled settings.

## [intuition] The intuition

An image is a spreadsheet of brightness numbers. Point operations change every cell by a rule ("add 20"). Filters look at a small neighbourhood around each cell and compute something from it — the average (blur), the difference between left and right (edges), or the middle value (median). Thresholding asks "is this cell brighter than X?" to split objects from background.

## [technical] How it works

### Convolution

$(I * K)(y, x) = \sum_{i, j} I(y + i, x + j) K(i, j)$. Gaussian kernel $G(x, y) \propto e^{-(x^2 + y^2)/2\sigma^2}$. Sobel: $K_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix}$, gradient magnitude $\sqrt{G_x^2 + G_y^2}$.

### Histogram equalisation

Map intensity $v$ to $\text{round}\big(255 \cdot \text{CDF}(v)\big)$.

### Otsu

Choose $t$ maximising $\sigma_B^2(t) = w_0(t) w_1(t) (\mu_0(t) - \mu_1(t))^2$.

### Interpolation

Nearest (fast, blocky; use for masks/labels), bilinear (smooth), bicubic/Lanczos (sharper), area (best for downsampling).

### Quality metric

PSNR $= 10 \log_{10}(\text{MAX}^2 / \text{MSE})$ dB.

```pysnippet
import cv2
img = cv2.imread("photo.jpg")                        # BGR uint8!
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
edges = cv2.Canny(blur, 50, 150)
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
small = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
```

## [simple] A simple program to start with

A picture is a table of numbers. 0 is black and 255 is white.

```python
import numpy as np

picture = np.array([
    [0, 100, 200],
    [50, 150, 250],
])
print("Brighter:")
print(np.minimum(picture + 50, 255))
print("Black and white only:")
print(np.where(picture > 120, 255, 0))
```

```output
Brighter:
[[ 50 150 250]
 [100 200 255]]
Black and white only:
[[  0   0 255]
 [  0 255 255]]
```

**What it does:** To make it brighter, we add 50 to each number, but never go above 255. For black and white, each number above 120 becomes 255 and the rest become 0.

## [example] Worked example: a 3×3 Sobel response

Patch [[10, 10, 80], [10, 10, 80], [10, 10, 80]] (dark left, bright right). $G_x$ = (−10 + 80) + 2(−10 + 80) + (−10 + 80) = 70 + 140 + 70 = 280; $G_y$ = 0 (rows identical) → strong vertical edge, magnitude 280.

## [python_full] Full program (longer)

```python
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

rng = np.random.default_rng(0)

# Synthetic 128x128 scene with known ground truth: two bright shapes on a gradient background
H = W = 128
yy, xx = np.mgrid[:H, :W]
background = 40 + 40 * xx / W                                         # uneven lighting
truth = ((xx - 40) ** 2 + (yy - 45) ** 2 < 20 ** 2) | ((abs(xx - 90) < 18) & (abs(yy - 85) < 25))
clean = np.where(truth, 190.0, background)

def conv2d(img, k):
    p = k.shape[0] // 2
    padded = np.pad(img, p, mode="reflect")
    return np.einsum("ijkl,kl->ij", sliding_window_view(padded, k.shape), k)
def gaussian_kernel(size=5, sigma=1.0):
    ax = np.arange(size) - size // 2
    g = np.exp(-(ax[:, None] ** 2 + ax[None] ** 2) / (2 * sigma ** 2))
    return g / g.sum()
def median_filter(img, size=3):
    p = size // 2
    return np.median(sliding_window_view(np.pad(img, p, mode="reflect"), (size, size)), axis=(-1, -2))
def psnr(a, b):
    return 10 * np.log10(255 ** 2 / np.mean((a - b) ** 2))

# 1) Denoising: Gaussian noise vs salt-and-pepper, three filters
gauss_noisy = np.clip(clean + rng.normal(0, 20, clean.shape), 0, 255)
sp_noisy = clean.copy()
m = rng.random(clean.shape)
sp_noisy[m < 0.05] = 0
sp_noisy[m > 0.95] = 255
box = np.ones((3, 3)) / 9
print(f"{'filter':16s} {'Gaussian noise PSNR':>20s} {'salt&pepper PSNR':>17s}")
print(f"{'none':16s} {psnr(gauss_noisy, clean):20.1f} {psnr(sp_noisy, clean):17.1f}")
for name, f in [("box 3x3", lambda im: conv2d(im, box)), ("Gaussian 5x5", lambda im: conv2d(im, gaussian_kernel())),
                ("median 3x3", median_filter)]:
    print(f"{name:16s} {psnr(f(gauss_noisy), clean):20.1f} {psnr(f(sp_noisy), clean):17.1f}")

# 2) Edges with Sobel on the worked-example patch and on the image
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
patch = np.array([[10, 10, 80], [10, 10, 80], [10, 10, 80]], float)
print(f"\nSobel on patch: Gx = {np.sum(patch * sobel_x):.0f}, Gy = {np.sum(patch * sobel_x.T):.0f}")
smooth = conv2d(gauss_noisy, gaussian_kernel())
gx, gy = conv2d(smooth, sobel_x), conv2d(smooth, sobel_x.T)
mag = np.hypot(gx, gy)
edge_truth = truth ^ np.roll(truth, 1, 0) | truth ^ np.roll(truth, 1, 1)
print(f"mean gradient magnitude on true object boundaries {mag[edge_truth].mean():.0f} vs elsewhere {mag[~edge_truth].mean():.0f}")

# 3) Otsu thresholding (from scratch) + morphology, scored against the ground-truth mask
def otsu(img):
    hist = np.bincount(np.clip(img, 0, 255).astype(int).ravel(), minlength=256).astype(float)
    p = hist / hist.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return int(np.argmax(sigma_b))
def erode(mask, s=3):
    return sliding_window_view(np.pad(mask, s // 2), (s, s)).all(axis=(-1, -2))
def dilate(mask, s=3):
    return sliding_window_view(np.pad(mask, s // 2), (s, s)).any(axis=(-1, -2))
iou = lambda a, b: (a & b).sum() / (a | b).sum()
t = otsu(sp_noisy)
raw = sp_noisy > t
opened = dilate(erode(raw))
cleaned = erode(dilate(opened))                 # open (remove specks) then close (fill holes)
print(f"\nOtsu threshold on the salt&pepper image: {t}")
print(f"IoU with ground truth: raw threshold {iou(raw, truth):.3f}, after opening+closing {iou(cleaned, truth):.3f}, "
      f"after median filter + Otsu {iou(median_filter(sp_noisy) > otsu(median_filter(sp_noisy)), truth):.3f}")

# 4) Histogram equalisation on a low-contrast image
low = 100 + 0.2 * (clean - clean.min())
hist = np.bincount(low.astype(int).ravel(), minlength=256)
cdf = hist.cumsum() / hist.sum()
eq = np.round(255 * cdf[low.astype(int)])
print(f"\nlow-contrast range {low.min():.0f}-{low.max():.0f} -> equalised range {eq.min():.0f}-{eq.max():.0f}")

# 5) Grayscale conversion and resizing (nearest vs bilinear)
print("gray(200,100,50) =", round(0.299 * 200 + 0.587 * 100 + 0.114 * 50, 1))
def resize_bilinear(img, h, w):
    y = np.linspace(0, img.shape[0] - 1, h)
    x = np.linspace(0, img.shape[1] - 1, w)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, img.shape[0] - 1), np.minimum(x0 + 1, img.shape[1] - 1)
    wy, wx = (y - y0)[:, None], (x - x0)[None]
    return (img[y0][:, x0] * (1 - wy) * (1 - wx) + img[y1][:, x0] * wy * (1 - wx) + img[y0][:, x1] * (1 - wy) * wx + img[y1][:, x1] * wy * wx)
small = resize_bilinear(clean, 32, 32)
back_bilinear = resize_bilinear(small, 128, 128)
back_nearest = np.repeat(np.repeat(small, 4, 0), 4, 1)
print(f"downsample 4x and back: PSNR bilinear {psnr(back_bilinear, clean):.1f} dB vs nearest {psnr(back_nearest, clean):.1f} dB")
```

## [mistakes] Common mistakes

- **BGR vs RGB confusion** between OpenCV and other libraries/models.
- **uint8 overflow** (200 + 100 wraps to 44) — convert to float or use saturating ops.
- **Bilinear interpolation on label masks** (creates invalid classes) — use nearest.
- **Aspect-ratio distortion** when resizing — pad/letterbox instead.
- **Global thresholds under uneven lighting** — use adaptive thresholds or normalise first.
- **Forgetting the model's normalisation** (mean/std) at inference.

## [summary] Key takeaways

- Images are arrays; operations are point ops, neighbourhood filters, morphology and geometry.
- Gaussian smooths, median removes impulse noise, Sobel finds edges, Otsu picks thresholds.
- Morphology cleans binary masks; choose interpolation by content (nearest for labels).
- Correct preprocessing (colour order, size, normalisation) is essential for every vision model.
