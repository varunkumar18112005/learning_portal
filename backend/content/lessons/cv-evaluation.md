---
slug: cv-evaluation
summary: Evaluating computer-vision models goes beyond a single accuracy number. Learn the metrics per task (top-k accuracy, per-class precision and recall for classification; IoU, mAP and recall at fixed false-positive rates for detection; mIoU, Dice and boundary metrics for segmentation; recall@k for retrieval; CER for OCR), along with leak-free splits, slice-based evaluation (lighting, device, object size), robustness to corruptions and shifts, calibration, bootstrap confidence intervals, and latency on target hardware. A complete evaluation report is built for a real classifier, covering slices, corruption robustness, calibration with temperature scaling, and confidence intervals.
difficulty: intermediate
minutes: 45
prerequisites: [image-classification, object-detection, classification-metrics]
visualizations: [roc]
next: model-serialization
tags: [cv evaluation, model evaluation, slice analysis, robustness, corruptions, calibration, temperature scaling, bootstrap, map, miou, latency benchmarking, error analysis]
practice:
  - q: "Your detector's overall mAP is 0.62 but stakeholders complain it misses people far from the camera. How do you show and fix this in evaluation?"
    solution: "Slice the evaluation by object size (COCO small, medium and large, or distance bins), by camera and by lighting, and report AP and recall per slice. It will likely show low AP on small objects. Fixes to evaluate: a higher input resolution or tiling, small-object augmentation, anchors or strides suited to small objects, and more labelled distant examples. Track the small-object slice as a release-gating metric."
  - q: "What is temperature scaling and why doesn't it change accuracy?"
    solution: "It divides the logits by a single scalar T > 0, fitted on a validation set to minimise negative log-likelihood, before the softmax. T > 1 softens overconfident probabilities. Dividing all logits by the same positive constant preserves their order, so the argmax (and therefore accuracy) is unchanged; only the confidence values become better calibrated (lower ECE)."
interview:
  - q: "What goes into a release-readiness evaluation for a vision model?"
    a: "A frozen, leak-free test set representative of production (split by site, device, patient or time), plus curated challenge sets. Task metrics with confidence intervals (bootstrap), not just point estimates. Slice metrics for known risk factors (lighting, camera, object size, demographic attributes where relevant for fairness) with minimum thresholds. Robustness tests: synthetic corruptions (blur, noise, JPEG, brightness), plus real shifted data. Calibration (ECE) and threshold analysis at operating points tied to business costs. Error analysis with qualitative review of failure clusters. Comparison against the current production model on the same data with paired significance tests. Efficiency: latency p50/p95, throughput and memory on target hardware after export and quantisation, with accuracy re-measured post-export. Documentation (model card) and monitoring plans for drift after launch."
quiz:
  - kind: mcq
    prompt: "Which split strategy prevents leakage when multiple images come from the same patient?"
    options: ["Random image-level split", "Group split by patient", "Split by file size", "No split needed"]
    answer: 1
    explanation: "GroupKFold / grouped holdout."
  - kind: mcq
    prompt: "Temperature scaling changes:"
    options: ["Accuracy", "Confidence calibration without changing predicted classes", "Model architecture", "Input resolution"]
    answer: 1
    explanation: "Monotonic transform of logits."
  - kind: mcq
    prompt: "ImageNet-C style evaluation measures:"
    options: ["Training speed", "Robustness to common corruptions like blur, noise and weather", "Label quality", "Parameter count"]
    answer: 1
    explanation: "Corruption robustness."
---

## [overview] What does CV evaluation involve?

| Task | Primary metrics | Also check |
|---|---|---|
| Classification | top-1/top-k, per-class P/R/F1, balanced accuracy, AUROC | calibration (ECE), confusion pairs |
| Detection | mAP@0.5, mAP@[.5:.95], AP by size, recall@FPPI | per-class thresholds, localisation errors |
| Segmentation | mIoU, Dice, boundary F / HD95, instance AP, PQ | small/thin structures |
| Retrieval/embeddings | recall@k, mAP, nDCG | duplicate precision |
| OCR | CER, WER, field exact match | per-document-type |
| All | slices, robustness, CIs, latency/memory | fairness, drift |

## [why] Why this matters for AI engineers

- Aggregate metrics hide failures that matter (night images, small objects, a particular camera).
- Vision models are sensitive to distribution shifts that never appear in random test splits.
- Releases need evidence: confidence intervals, comparisons, and hardware benchmarks after export.

## [intuition] The intuition

A driving test isn't only "did you complete the route?" — examiners check night driving, rain, parking, highway merges. Evaluating a vision model is the same: overall score plus targeted tests for the situations most likely to cause trouble.

## [technical] How it works

### Data

Leak-free splits (group by subject/site/time), representative test sets, challenge sets, label-quality audits (noisy labels cap measurable performance).

### Slices and robustness

Metadata slices (device, lighting, size, region); synthetic corruptions at severities (blur, noise, JPEG, contrast); natural shifts (new site); adversarial checks where relevant.

### Statistics

Bootstrap CIs (resample images); paired comparisons (McNemar for classification, paired bootstrap for mAP); enough samples per slice.

### Calibration and thresholds

ECE/reliability diagrams; temperature scaling; operating points from cost of FP/FN; per-class thresholds.

### Efficiency

Latency p50/p95 with realistic batch and pre/post-processing; throughput; memory; accuracy after ONNX/TensorRT/INT8.

```pysnippet
from torchmetrics.detection import MeanAveragePrecision
metric = MeanAveragePrecision(iou_type="bbox", class_metrics=True)
metric.update(preds, targets)
res = metric.compute()     # map, map_50, map_small, map_medium, map_large, per-class
# corruption robustness: imagecorruptions.corrupt(img, corruption_name="gaussian_blur", severity=3)
```

## [simple] A simple program to start with

One total score can hide a problem. Look at each group.

```python
results = {"day photos": (95, 100), "night photos": (10, 20)}      # correct, all

correct = sum(c for c, n in results.values())
total = sum(n for c, n in results.values())
print("All photos:", round(correct / total * 100), "%")

for name, (c, n) in results.items():
    print(name, round(c / n * 100), "%")
```

```output
All photos: 88 %
day photos 95 %
night photos 50 %
```

**What it does:** 88% looks good, but at night the model is right only half of the time. If the camera works at night, this model is not ready.

## [example] Worked example: why CIs matter

Model A: 91.0% on 500 test images; model B: 92.4%. The standard error of a proportion at ~92% with n = 500 is √(0.92·0.08/500) ≈ 1.2 points, so a 1.4-point gap is within noise — use a paired test on the same images before claiming B is better.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
imgs = X.reshape(-1, 8, 8) / 16
idx = rng.permutation(len(y))
tr, va, te = idx[:1000], idx[1000:1300], idx[1300:]
model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=800, random_state=0).fit(imgs[tr].reshape(-1, 64), y[tr])
def logits(A):
    h = np.maximum(A.reshape(len(A), -1) @ model.coefs_[0] + model.intercepts_[0], 0)
    return h @ model.coefs_[1] + model.intercepts_[1]
def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)

# Simulated metadata for slicing: capture device and lighting
device = rng.choice(["scanner", "phone"], len(y), p=[0.7, 0.3])
dark = rng.random(len(y)) < 0.25
test_imgs = imgs[te].copy()
test_imgs[device[te] == "phone"] = np.clip(test_imgs[device[te] == "phone"] + rng.normal(0, 0.25, test_imgs[device[te] == "phone"].shape), 0, 1)
test_imgs[dark[te]] *= 0.45
pred = logits(test_imgs).argmax(1)
correct = pred == y[te]

def bootstrap_ci(c, n=2000):
    stats = [rng.choice(c, len(c)).mean() for _ in range(n)]
    return np.percentile(stats, [2.5, 97.5])
lo, hi = bootstrap_ci(correct)
print(f"overall accuracy {correct.mean():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  (n={len(te)})")
print(f"\n{'slice':22s} {'n':>4s} {'accuracy':>9s} {'95% CI':>16s}")
for name, m in [("scanner, normal light", (device[te] == "scanner") & ~dark[te]), ("scanner, dark", (device[te] == "scanner") & dark[te]),
                ("phone, normal light", (device[te] == "phone") & ~dark[te]), ("phone, dark", (device[te] == "phone") & dark[te])]:
    lo, hi = bootstrap_ci(correct[m])
    print(f"{name:22s} {m.sum():4d} {correct[m].mean():9.3f}   [{lo:.3f}, {hi:.3f}]")

# Corruption robustness at increasing severity (clean test images)
def blur(a):
    return (a + np.roll(a, 1, 1) + np.roll(a, -1, 1) + np.roll(a, 1, 2) + np.roll(a, -1, 2)) / 5
corruptions = {"gaussian noise": lambda a, s: np.clip(a + rng.normal(0, 0.1 * s, a.shape), 0, 1),
               "contrast loss": lambda a, s: a * (1 - 0.18 * s) + 0.09 * s,
               "blur": lambda a, s: [a := blur(a) for _ in range(s)][-1]}
print(f"\n{'corruption':16s}" + "".join(f"  sev{s}" for s in range(1, 6)))
for name, f in corruptions.items():
    print(f"{name:16s}" + "".join(f" {np.mean(logits(f(imgs[te].copy(), s)).argmax(1) == y[te]):6.3f}" for s in range(1, 6)))

# Calibration: ECE before/after temperature scaling fitted on the validation set
def ece(p, yt, bins=10):
    conf, pr = p.max(1), p.argmax(1)
    e = 0
    for lo_, hi_ in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        m = (conf > lo_) & (conf <= hi_)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - (pr[m] == yt[m]).mean())
    return e
def fit_T(z, yt):
    return min(np.linspace(0.3, 5, 95), key=lambda T: -np.mean(np.log(softmax(z, T)[np.arange(len(yt)), yt] + 1e-12)))
shift = lambda a: corruptions["contrast loss"](a, 3)                     # a deployment shift: washed-out images
zt_clean, zt_shift = logits(imgs[te]), logits(shift(imgs[te].copy()))
T_clean, T_shift = fit_T(logits(imgs[va]), y[va]), fit_T(logits(shift(imgs[va].copy())), y[va])
print(f"\nECE on clean test {ece(softmax(zt_clean), y[te]):.3f} (already well calibrated)")
print(f"ECE on shifted test: T=1 {ece(softmax(zt_shift), y[te]):.3f} | T={T_clean:.2f} fitted on clean val "
      f"{ece(softmax(zt_shift, T_clean), y[te]):.3f} | T={T_shift:.2f} fitted on shifted val {ece(softmax(zt_shift, T_shift), y[te]):.3f}")
print("accuracy unchanged by T:", bool(np.all(softmax(zt_shift).argmax(1) == softmax(zt_shift, T_shift).argmax(1))),
      "- calibration only holds for the data distribution it was fitted on")

# Worked example: is 92.4% vs 91.0% on 500 images significant?
se = np.sqrt(0.92 * 0.08 / 500)
print(f"standard error at 92%, n=500: {se * 100:.1f} points")
```

## [mistakes] Common mistakes

- **Only one aggregate number**; no slices, CIs or error analysis.
- **Leaky or unrepresentative test sets**; tuning on the test set.
- **Comparing models on different data** or without paired tests.
- **Ignoring calibration** when outputs drive thresholds or human review.
- **Benchmarking latency without pre/post-processing**, or before export/quantisation.
- **Trusting labels** — audit samples; label noise caps measurable accuracy.

## [summary] Key takeaways

- Choose task-appropriate metrics and report them per slice with confidence intervals.
- Test robustness to corruptions and real shifts; evaluate calibration and operating thresholds.
- Use leak-free splits, paired comparisons and post-export accuracy checks.
- Include efficiency (latency, memory) on target hardware in release criteria.
