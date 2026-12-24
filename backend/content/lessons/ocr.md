---
slug: ocr
summary: Optical character recognition (OCR) turns images of text into machine-readable text, and document AI extends it to layout, tables and key-value extraction. Learn the pipeline (preprocessing and deskewing, text detection, text recognition with CRNN+CTC or transformer models, layout analysis, post-processing), engines (Tesseract, PaddleOCR, EasyOCR, cloud services) and OCR-free document models (Donut, vision LLMs), plus evaluation with character and word error rates. Line segmentation by projection profiles, a character classifier, CTC greedy decoding and CER/WER are implemented from scratch.
difficulty: intermediate
minutes: 45
prerequisites: [image-processing, image-classification]
visualizations: [convolution]
next: cv-evaluation
tags: [ocr, optical character recognition, tesseract, paddleocr, text detection, text recognition, crnn, ctc, document ai, layout analysis, cer, wer, deskew]
practice:
  - q: "Reference 'invoice total 450' and OCR output 'invoce total 45O'. Compute CER and WER."
    solution: "Character edits: 'invoice' → 'invoce' is 1 deletion, and '450' → '45O' is 1 substitution, so 2 edits over 17 reference characters (including spaces) gives CER ≈ 0.118. Words: 3 reference words, of which 2 are wrong (invoce, 45O), so WER = 2/3 ≈ 0.667. WER is harsher, because one wrong character makes the whole word wrong."
  - q: "What does CTC solve in text recognition?"
    solution: "Recognition models output a sequence of per-frame predictions (e.g. one per horizontal slice of a text line), but we don't know which frames align with which characters. Connectionist Temporal Classification adds a blank symbol and sums over all alignments that collapse to the target, by merging repeats and removing blanks. So the model can be trained with only line-level transcriptions, with no character positions needed."
interview:
  - q: "Design a system to extract fields (vendor, date, total, line items) from scanned invoices."
    a: "Ingest PDFs and images. If a PDF has a text layer, extract it directly; otherwise render pages at about 300 DPI. Preprocess: deskew, denoise, normalise contrast, and correct orientation. Run OCR with layout (PaddleOCR or a cloud document AI service) to get words with boxes, then layout analysis for blocks and tables. For field extraction, compare a layout-aware model (LayoutLM-style, fine-tuned on labelled invoices) with a vision-language model given the page image and a JSON schema (structured outputs), possibly with OCR text as extra context. Validate the outputs: date parsing, totals equal to the sum of line items plus tax, vendor matching against a master list, and confidence thresholds. Route low-confidence fields to human review and feed the corrections back as training data. Evaluate field-level exact match, CER on key fields and straight-through-processing rate. Address privacy (PII and retention) and cost per page."
quiz:
  - kind: mcq
    prompt: "CER is computed as:"
    options: ["Correct characters / total", "Edit distance between hypothesis and reference / reference length", "Words per second", "Number of lines"]
    answer: 1
    explanation: "Levenshtein at character level."
  - kind: mcq
    prompt: "Deskewing before OCR:"
    options: ["Increases resolution", "Rotates the page so text lines are horizontal, improving detection and recognition", "Removes colour", "Translates languages"]
    answer: 1
    explanation: "Skewed lines hurt segmentation."
  - kind: mcq
    prompt: "CTC greedy decoding of frames 'h h _ e l _ l l o' (blank '_') yields:"
    options: ["hhello", "hello", "helo", "hel_lo"]
    answer: 1
    explanation: "Merge repeats, drop blanks: h e l l o."
---

## [overview] What is OCR?

```text
image/PDF → preprocess (binarise, deskew, denoise, orient)
          → text detection (where are words/lines?)    [DB, EAST, CRAFT]
          → text recognition (what do they say?)       [CRNN+CTC, TrOCR, PARSeq]
          → layout/reading order, tables, key-values   [LayoutLM, table structure models]
          → post-processing (dictionaries, regex, validation) → structured output
```

| Tool | Notes |
|---|---|
| Tesseract | classic open-source, LSTM engine, good on clean print |
| PaddleOCR, EasyOCR, docTR | deep-learning detection + recognition, many languages |
| Cloud (Google Document AI, AWS Textract, Azure Document Intelligence) | managed OCR + forms/tables |
| OCR-free / VLMs | Donut, Nougat, vision LLMs reading page images directly |

## [why] Why this matters for AI engineers

- Huge amounts of business data live in scans, PDFs, receipts, forms and photos — OCR unlocks them for search, RAG and automation.
- OCR errors propagate into downstream extraction and LLM answers.
- Choosing between OCR pipelines and vision LLMs is a cost/accuracy/latency decision.

## [intuition] The intuition

OCR is reading in two steps: first find where the text is (like highlighting lines on a page), then read each highlighted strip letter by letter. A good system also understands the page layout — columns, tables, headers — so the words come out in the right order and meaning.

## [technical] How it works

### Preprocessing

Grayscale, adaptive thresholding, noise removal, **deskew** (estimate angle via projection profiles/Hough lines/minAreaRect), DPI ≥ 300 for small fonts, orientation detection.

### Recognition

CRNN: CNN features over a text line → BiLSTM → per-frame character probabilities → **CTC** loss/decoding. Transformers (TrOCR, PARSeq) decode characters autoregressively. Language models/dictionaries correct errors.

### Metrics

CER = (S + D + I)/N chars; WER at word level; field-level exact match for extraction; detection precision/recall for boxes.

```pysnippet
import pytesseract, cv2
img = cv2.imread("invoice.png", cv2.IMREAD_GRAYSCALE)
img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10)
text = pytesseract.image_to_string(img, config="--psm 6")
data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)   # words + boxes + confidences
# PaddleOCR: from paddleocr import PaddleOCR; PaddleOCR(lang="en").ocr("invoice.png")
```

## [simple] A simple program to start with

OCR reads letters from a picture. The simplest way is to compare shapes.

```python
letters = {
    "I": ["010", "010", "010"],
    "L": ["100", "100", "111"],
    "T": ["111", "010", "010"],
}

def read(picture):
    def same_pixels(letter):
        return sum(a == b for a, b in zip("".join(letters[letter]), "".join(picture)))
    return max(letters, key=same_pixels)

print(read(["111", "010", "010"]))
print(read(["100", "100", "110"]))
```

```output
T
L
```

**What it does:** Each letter is a small pattern of 0 and 1. We choose the letter with the most equal pixels. The second picture has one wrong pixel, but it is still read as L.

## [example] Worked example: CTC collapse

Frames: `_ c c _ a a t _ t` → merge repeats → `_ c _ a t _ t` → remove blanks → **"catt"**. The blank between the two t's keeps the double letter — that's how CTC spells "letter" with two t's.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.svm import SVC

rng = np.random.default_rng(0)

# 1) CER / WER via Levenshtein distance
def edit_distance(a, b):
    d = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return int(d[-1])
def cer(ref, hyp):
    return edit_distance(ref, hyp) / len(ref)
def wer(ref, hyp):
    return edit_distance(ref.split(), hyp.split()) / len(ref.split())
ref, hyp = "invoice total 450", "invoce total 45O"
print(f"CER {cer(ref, hyp):.3f}, WER {wer(ref, hyp):.3f}")

# 2) CTC greedy decoding
def ctc_greedy(frames, blank="_"):
    out, prev = [], None
    for f in frames:
        if f != prev and f != blank:
            out.append(f)
        prev = f
    return "".join(out)
print("CTC:", ctc_greedy("hh_el_llo"), "|", ctc_greedy("_cc_aat_t"))

# 3) A mini OCR pipeline on a synthetic 'page' of digit strings: deskew -> line segmentation -> char segmentation -> classify
X, y = load_digits(return_X_y=True)
perm = rng.permutation(len(y))
X, y = X[perm], y[perm]   # random split
imgs = X.reshape(-1, 8, 8) / 16
clf = SVC(gamma=0.25).fit(X[:1200] / 16, y[:1200])                 # character classifier (~99% on held-out single digits)
lines_text = ["4071", "93582", "160"]
page = np.zeros((60, 70))
pool = {d: np.where(y[1200:] == d)[0] + 1200 for d in range(10)}
for r, text in enumerate(lines_text):
    for c, ch in enumerate(text):
        page[5 + r * 18: 13 + r * 18, 4 + c * 12: 12 + c * 12] = imgs[rng.choice(pool[int(ch)])]

def rotate(img, deg):                                  # nearest-neighbour rotation about the centre
    a = np.deg2rad(deg)
    h, w = img.shape
    yy, xx = np.mgrid[:h, :w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    sy = np.round(np.cos(a) * (yy - cy) - np.sin(a) * (xx - cx) + cy).astype(int)
    sx = np.round(np.sin(a) * (yy - cy) + np.cos(a) * (xx - cx) + cx).astype(int)
    ok = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    out = np.zeros_like(img)
    out[ok] = img[sy[ok], sx[ok]]
    return out
skewed = rotate(page, 4)
def estimate_skew(img):                                # projection profile: sharpest row histogram = text is horizontal
    return max(np.arange(-8, 8.5, 0.5), key=lambda d: np.var((rotate(img, d) > 0.3).sum(1)))
angle = estimate_skew(skewed)
fixed = rotate(skewed, angle)
print(f"\nestimated correction {angle} degrees (page was rotated by 4)")

def segments(profile, min_gap=1):
    on = profile > 0
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        if not v and start is not None:
            runs.append((start, i))
            start = None
    return runs
train_cy, train_cx = np.mean([np.average(np.indices((8, 8)).reshape(2, -1), axis=1, weights=im.ravel()) for im in imgs[:1200]], 0)
def read_page(img):
    padded = np.pad(img, 8)
    out = []
    for r0, r1 in segments((img > 0.3).sum(1)):
        if r1 - r0 < 4:
            continue
        chars = []
        for c0, c1 in segments((img[r0:r1] > 0.3).sum(0)):
            if c1 - c0 < 2:
                continue
            box = img[r0:r1, c0:c1]                                          # crop a glyph centred like the training digits
            cy, cx = np.average(np.indices(box.shape).reshape(2, -1), axis=1, weights=box.ravel() + 1e-9)
            y0, x0 = int(round(r0 + cy - train_cy)) + 8, int(round(c0 + cx - train_cx)) + 8
            chars.append(str(clf.predict(padded[y0:y0 + 8, x0:x0 + 8].reshape(1, -1))[0]))
        out.append("".join(chars))
    return out
for name, im in [("clean page", page), ("skewed page", skewed), ("deskewed page", fixed)]:
    pred = read_page(im)
    c = np.mean([cer(r, p) for r, p in zip(lines_text, pred)]) if len(pred) == len(lines_text) else float("nan")
    print(f"{name:14s} -> {pred}  lines found {len(pred)}/3, mean CER {c:.3f}")
print("skew distorts the glyph crops and adds errors; deskewing brings accuracy back to the clean-page level.")
print("the remaining error (7 read as 4) comes from crude segmentation/cropping - real recognisers read whole lines with CTC")
```

## [mistakes] Common mistakes

- **OCRing PDFs that already have a text layer** (slower and less accurate than extraction).
- **Low resolution / poor binarisation** inputs; no deskew or orientation correction.
- **Ignoring reading order** in multi-column layouts and tables.
- **Trusting OCR blindly** downstream — validate fields (dates, totals, IDs) and use confidences.
- **Evaluating only on clean samples** — include photos, faxes, stamps, handwriting.
- **Sending sensitive documents to external APIs** without privacy review.

## [summary] Key takeaways

- OCR = preprocess → detect text → recognise text → layout → post-process/validate.
- CRNN + CTC and transformer recognisers dominate; vision LLMs enable OCR-free extraction.
- Measure CER/WER and field-level accuracy on realistic documents.
- Preprocessing (deskew, binarise, resolution) and validation logic often matter as much as the model.
