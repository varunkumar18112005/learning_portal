---
slug: image-embeddings
summary: Image embeddings are dense vectors that capture visual content, so similar images are close together. Learn where they come from (CNN or ViT backbones, supervised, self-supervised and contrastive models like DINOv2 and CLIP), image–text joint spaces and zero-shot classification, building image search and deduplication with ANN indexes, linear probes and k-NN classifiers on frozen features, metric learning (triplet and contrastive losses), and evaluation with recall@k. Embeddings are built and compared on real digit images, with retrieval, linear probes, near-duplicate detection and a CLIP-style zero-shot step implemented.
difficulty: intermediate
minutes: 45
prerequisites: [embeddings, vit]
visualizations: [pca]
next: ocr
tags: [image embeddings, clip, dinov2, siglip, image search, reverse image search, zero-shot classification, linear probe, metric learning, triplet loss, near duplicate detection]
practice:
  - q: "How does CLIP perform zero-shot classification?"
    solution: "Embed the image with the image encoder. Embed a text prompt for each class ('a photo of a {class}') with the text encoder. Compute the cosine similarity between the image embedding and each text embedding, apply a softmax with temperature, and pick the highest. No task-specific training is needed; prompt wording and prompt ensembles affect accuracy."
  - q: "You have 10 million product photos and want 'find visually similar products'. Outline the system."
    solution: "Choose an embedding model (a DINOv2 or CLIP-family ViT; fine-tune with metric learning on product pairs if needed). Batch-embed the catalogue on GPUs and L2-normalise. Index with an ANN index (HNSW or IVF-PQ in FAISS or a vector DB) with metadata filters (category, in stock). At query time, embed the user's photo (optionally crop the main object with a detector), search the top-k, re-rank with business rules or a cross-encoder, and deduplicate near-identical images. Evaluate recall@k on labelled pairs, A/B test click-through, and re-embed when the model changes."
interview:
  - q: "Frozen embeddings + linear probe vs full fine-tuning: how do you decide?"
    a: "Start with frozen embeddings from a strong backbone (DINOv2 or CLIP): extract once, then train a linear or logistic head or a k-NN classifier in minutes. This is cheap, reproducible, and lets one backbone serve many tasks and search. If the accuracy is sufficient, stop. If the domain is far from web images (medical scans, industrial defects, satellite), or the classes need fine-grained details the frozen features don't separate, fine-tune: partial (last blocks or LoRA) or full, with a lower backbone LR, more data, and augmentation. Fine-tuned features drift, so if the same embeddings power search, re-index and re-validate retrieval. Compare via cross-validated accuracy against cost, plus calibration and robustness."
quiz:
  - kind: mcq
    prompt: "CLIP was trained with:"
    options: ["ImageNet labels only", "A contrastive loss matching images with their captions", "Pixel reconstruction", "Bounding boxes"]
    answer: 1
    explanation: "400M image–text pairs."
  - kind: mcq
    prompt: "A linear probe evaluates embeddings by:"
    options: ["Fine-tuning all layers", "Training only a linear classifier on frozen features", "Visualising with t-SNE", "Measuring file size"]
    answer: 1
    explanation: "Tests linear separability."
  - kind: mcq
    prompt: "Triplet loss pushes:"
    options: ["All embeddings to zero", "Anchor closer to positive than to negative by a margin", "Weights to be sparse", "Images to grayscale"]
    answer: 1
    explanation: "max(0, d(a,p) − d(a,n) + m)."
---

## [overview] What are image embeddings?

A function $f: \text{image} \to \mathbb{R}^d$ (d ≈ 256–1536) where distances reflect visual/semantic similarity.

| Source | Examples | Good for |
|---|---|---|
| Supervised CNN/ViT (penultimate layer) | ResNet-50, ViT-B ImageNet | general features, biased to training classes |
| Self-supervised | **DINOv2**, MAE, SimCLR | fine visual similarity, dense features |
| Image–text contrastive | **CLIP**, SigLIP, EVA-CLIP | text↔image search, zero-shot |
| Metric learning (fine-tuned) | triplet/ArcFace on your pairs | faces, products, re-identification |
| Perceptual hashes | pHash, dHash | exact/near-duplicate detection, cheap |

Uses: **image search**, recommendation, **deduplication**, clustering, zero-shot/few-shot classification, retrieval for multimodal RAG, anomaly detection.

## [why] Why this matters for AI engineers

- One embedding model + a vector index replaces many bespoke classifiers.
- Multimodal RAG and product search rely on image (and image–text) embeddings.
- Frozen features + linear probe is the fastest strong baseline for new vision tasks.

## [intuition] The intuition

An embedding model turns every picture into a point on a giant map where similar-looking (or similar-meaning) pictures sit close together. Searching for similar images becomes "find the nearest points." CLIP puts sentences on the same map, so "a red sneaker" lands near photos of red sneakers.

## [technical] How it works

### Contrastive training (CLIP/SimCLR)

Batch of N pairs → similarity matrix → cross-entropy pulling matching pairs together and pushing others apart (InfoNCE) with temperature τ.

### Metric learning

Triplet loss $\max(0, \|a - p\| - \|a - n\| + m)$ with hard-negative mining; ArcFace-style angular margins for classification-style training.

### Using embeddings

L2-normalise; cosine similarity; ANN index (HNSW/IVF-PQ); k-NN or linear probe classifiers; PCA/UMAP for visualisation; thresholds for duplicates tuned on labelled pairs.

### Evaluation

Recall@k / mAP for retrieval; linear-probe and k-NN accuracy; zero-shot accuracy; duplicate precision/recall.

```pysnippet
import torch, open_clip
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad():
    img = model.encode_image(preprocess(pil_image).unsqueeze(0))
    img /= img.norm(dim=-1, keepdim=True)
    txt = model.encode_text(tokenizer([f"a photo of a {c}" for c in classes]))
    txt /= txt.norm(dim=-1, keepdim=True)
probs = (100 * img @ txt.T).softmax(-1)          # zero-shot class probabilities
```

## [simple] A simple program to start with

Describe each picture with a few numbers, then find pictures that look alike.

```python
import math

photos = {                 # how much red, green, blue
    "sunset": [9, 3, 1],
    "forest": [1, 9, 2],
    "beach fire": [8, 4, 1],
}

target = photos["sunset"]
for name, numbers in photos.items():
    print(name, "- distance:", round(math.dist(target, numbers), 1))
```

```output
sunset - distance: 0.0
forest - distance: 10.0
beach fire - distance: 1.4
```

**What it does:** "beach fire" is close to "sunset", because both are red. A real model makes hundreds of numbers that describe shapes and objects, not only colours.

## [example] Worked example: recall@k

5 queries; the correct match appears at ranks 1, 3, 1, 7, 2. Recall@1 = 2/5 = 0.4; recall@3 = 4/5 = 0.8; recall@5 = 0.8; recall@10 = 1.0.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16
idx = rng.permutation(len(y))
tr, te = idx[:1200], idx[1200:]

# Three embedding 'models': raw pixels, PCA (unsupervised), and the hidden layer of a trained network (supervised)
mlp = MLPClassifier(hidden_layer_sizes=(32,), max_iter=600, random_state=0).fit(X[tr], y[tr])
pca = PCA(16, random_state=0).fit(X[tr])
embedders = {"raw pixels (64-d)": lambda A: A, "PCA (16-d)": pca.transform,
             "MLP hidden layer (32-d)": lambda A: np.maximum(A @ mlp.coefs_[0] + mlp.intercepts_[0], 0)}
def normalize(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
def recall_at_k(Eq, yq, Eg, yg, k):
    sims = normalize(Eq) @ normalize(Eg).T
    top = np.argsort(-sims, 1)[:, :k]
    return np.mean([(yg[t] == c).any() for t, c in zip(top, yq)])
print(f"{'embedding':26s} {'R@1':>6s} {'R@5':>6s} {'linear probe acc':>17s}")
for name, f in embedders.items():
    Eg, Eq = f(X[tr]), f(X[te])
    probe = LogisticRegression(max_iter=3000).fit(normalize(Eg), y[tr]).score(normalize(Eq), y[te])
    print(f"{name:26s} {recall_at_k(Eq, y[te], Eg, y[tr], 1):6.3f} {recall_at_k(Eq, y[te], Eg, y[tr], 5):6.3f} {probe:17.3f}")

print("nearest-neighbour retrieval is easy on digits for every embedding; the supervised features are the most")
print("LINEARLY separable (best probe). On real photos the choice of embedding model usually matters much more")

# Near-duplicate detection: slightly brightened/noised copies vs genuinely different images of the same digit
f = embedders["MLP hidden layer (32-d)"]
base = X[te[:100]]
dup = np.clip(base * 1.1 + rng.normal(0, 0.05, base.shape), 0, 1)
same_class_other = np.array([X[tr][y[tr] == c][0] for c in y[te[:100]]])
sim_dup = np.sum(normalize(f(base)) * normalize(f(dup)), 1)
sim_other = np.sum(normalize(f(base)) * normalize(f(same_class_other)), 1)
print(f"\nduplicate pairs cos {sim_dup.mean():.3f} (min {sim_dup.min():.3f}); same-digit different images {sim_other.mean():.3f}")
for thr in (0.95, 0.99):
    print(f"threshold {thr}: flags {np.mean(sim_dup > thr):.0%} of true duplicates and {np.mean(sim_other > thr):.0%} of different images")

# CLIP-style zero-shot: 'text' prototypes live in the same space (here: class-mean embeddings stand in for text embeddings)
E = normalize(f(X[tr]))
prototypes = normalize(np.stack([E[y[tr] == c].mean(0) for c in range(10)]))
logits = 100 * normalize(f(X[te])) @ prototypes.T
print(f"\nprototype ('zero-shot'-style) classification accuracy: {np.mean(logits.argmax(1) == y[te]):.3f}")
print("(real CLIP uses text-encoder embeddings of prompts like 'a photo of a {class}' as these prototypes)")

# Triplet loss example
a, p, n = normalize(f(X[tr][:1]))[0], normalize(f(X[tr][y[tr] == y[tr][0]][1:2]))[0], normalize(f(X[tr][y[tr] != y[tr][0]][:1]))[0]
d_ap, d_an = np.linalg.norm(a - p), np.linalg.norm(a - n)
print(f"triplet: d(a,p) {d_ap:.3f}, d(a,n) {d_an:.3f}, loss with margin 0.2 = {max(0.0, d_ap - d_an + 0.2):.3f}")

ranks = np.array([1, 3, 1, 7, 2])
print("worked example recall@1/3/5/10:", [float(np.mean(ranks <= k)) for k in (1, 3, 5, 10)])
```

## [mistakes] Common mistakes

- **Mixing embeddings from different models/versions** in one index.
- **Not normalising** before cosine/inner-product search.
- **Using classification-trained features** for fine-grained similarity they never learned.
- **Untuned duplicate thresholds** — calibrate on labelled pairs.
- **Ignoring preprocessing** (crop, resize, normalisation) consistency between indexing and query time.
- **Evaluating only visually** with t-SNE plots instead of recall@k.

## [summary] Key takeaways

- Image embeddings map images to vectors where proximity = similarity.
- CLIP-style models share a space with text (zero-shot, text-to-image search); DINOv2 gives strong visual features.
- Use normalised vectors + ANN indexes for search/dedup; linear probes for fast classifiers.
- Evaluate with recall@k and probe accuracy; fine-tune with metric learning when domain-specific similarity matters.
