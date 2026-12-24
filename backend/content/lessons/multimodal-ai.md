---
slug: multimodal-ai
summary: Multimodal AI models understand and generate across text, images, audio and video. Learn the fusion strategies (early, late, cross-attention), contrastive vision–language pre-training (CLIP with the InfoNCE loss, zero-shot classification, cross-modal retrieval), vision–language models (a vision encoder plus a projector into an LLM, as in LLaVA, or natively multimodal models), image generation conditioned on text (diffusion with classifier-free guidance), document and video understanding, multimodal RAG, and evaluation and pitfalls (hallucinated visual details, OCR errors, modality imbalance, bias). A CLIP-style dual encoder is trained from scratch with a contrastive loss on paired image and text features, and used for zero-shot classification and cross-modal retrieval. Late fusion is compared with single modalities.
difficulty: advanced
minutes: 50
prerequisites: [vit, embeddings, transformers]
visualizations: [attention]
next: speech-ai
tags: [multimodal ai, clip, contrastive learning, infonce, zero-shot classification, vision language models, llava, cross-attention, fusion, multimodal rag, image generation, diffusion, document understanding]
practice:
  - q: "How does CLIP perform zero-shot image classification?"
    solution: "CLIP trains an image encoder and a text encoder so that matching image–caption pairs have high cosine similarity (a contrastive InfoNCE loss over a batch). For zero-shot classification, write a prompt per class ('a photo of a {class}'), embed the prompts with the text encoder, embed the image, and predict the class whose text embedding is most similar. No task-specific training is needed, and prompt ensembling improves accuracy."
  - q: "How do vision–language models like LLaVA connect an image encoder to an LLM?"
    solution: "A pretrained vision encoder (e.g. a CLIP ViT) turns the image into patch embeddings. A projector (a linear layer or MLP; some models use a Q-Former or a resampler to reduce the token count) maps them into the LLM's token-embedding space. These visual tokens are inserted into the prompt alongside text tokens. Training: first align the projector on image–caption pairs (encoder and LLM frozen), then instruction-tune on visual question-answer data (often with the LLM unfrozen or LoRA). The LLM then attends to visual tokens like words."
interview:
  - q: "Design a system that answers questions over a company's PDF manuals containing text, tables and diagrams."
    a: "Ingestion: parse PDFs with layout-aware tools, extracting text blocks, tables (to markdown or structured form) and figures with captions; run OCR for scanned pages. Index at several granularities: text chunks with text embeddings, tables as text plus summaries, figures with captions and VLM-generated descriptions, and optionally page-image embeddings (ColPali-style late interaction over page screenshots) for visually rich pages. Retrieval: hybrid search across these indexes plus reranking, returning the page images for top hits. Generation: a VLM receives the question, retrieved text and the relevant page or figure images, and answers with citations (page numbers and figure IDs). Evaluation: a golden set of questions needing text, tables and diagrams, measuring retrieval recall per type and answer faithfulness, and checking for hallucinated visual details. Ops: cost control (send images only when needed and downscale), caching, and re-indexing when manuals update."
quiz:
  - kind: mcq
    prompt: "The CLIP training objective:"
    options: ["Predicts the next pixel", "Pulls matching image–text pairs together and pushes non-matching pairs in the batch apart", "Classifies 1000 ImageNet classes", "Generates captions"]
    answer: 1
    explanation: "Symmetric InfoNCE."
  - kind: mcq
    prompt: "Late fusion combines modalities by:"
    options: ["Concatenating raw pixels and tokens", "Combining predictions or embeddings from separate per-modality models", "Training only on text", "Using a single CNN"]
    answer: 1
    explanation: "Simple and robust to missing modalities."
  - kind: mcq
    prompt: "A common failure of vision–language models is:"
    options: ["Being unable to output text", "Hallucinating objects or details not present in the image", "Only reading Chinese", "Requiring no data"]
    answer: 1
    explanation: "Evaluate visual grounding."
---

## [overview] Multimodal architectures

| Approach | How | Examples |
|---|---|---|
| **Late fusion** | separate models per modality, combine outputs | ensemble of image + text classifiers |
| **Early / intermediate fusion** | concatenate or cross-attend features | multimodal transformers |
| **Contrastive dual encoders** | align embeddings of paired data | CLIP, SigLIP, ALIGN, CLAP (audio–text) |
| **Encoder + LLM (VLM)** | visual tokens projected into an LLM | LLaVA, Qwen-VL, PaliGemma, InternVL |
| **Natively multimodal** | one model trained on interleaved modalities | GPT-4o, Gemini, Claude (vision) |
| **Conditional generation** | text-conditioned decoders | Stable Diffusion, DALL·E, Imagen, video diffusion |

Applications: image search, captioning, VQA, document AI, multimodal RAG, accessibility, content moderation, robotics.

## [why] Why this matters for AI engineers

- Real-world data is multimodal: screenshots, PDFs, photos, calls, videos.
- Multimodal embeddings enable search across modalities (text → image, image → product).
- VLM APIs make document and image understanding a common product feature.

## [intuition] The intuition

CLIP learns a shared "meaning space" by playing a matching game: given a batch of photos and captions, which caption goes with which photo? To win, it must place a dog photo and the words "a dog" close together. Once trained, any text can be compared with any image — so you can classify images into classes you never trained on just by describing them.

## [technical] How it works

**InfoNCE (CLIP)**: normalised embeddings $u_i$ (image), $v_j$ (text), similarity matrix $S = UV^T/\tau$. Loss = average of cross-entropy over rows (image→text) and columns (text→image) with targets on the diagonal. Learnable temperature τ.

**VLM**: image → ViT patches → projector → visual tokens; LLM processes `[visual tokens] + [text tokens]`; trained in alignment then instruction-tuning stages. High-res images tiled into multiple crops (more tokens = more cost).

**Text-to-image diffusion**: denoiser conditioned on text embeddings via cross-attention; **classifier-free guidance**: $\hat\epsilon = \epsilon_\text{uncond} + w(\epsilon_\text{cond} - \epsilon_\text{uncond})$.

```pysnippet
import torch, open_clip
model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
tok = open_clip.get_tokenizer("ViT-B-32")
img = preprocess(pil_image).unsqueeze(0)
txt = tok([f"a photo of a {c}" for c in classes])
with torch.no_grad():
    i, t = model.encode_image(img), model.encode_text(txt)
    probs = ((i / i.norm(dim=-1, keepdim=True)) @ (t / t.norm(dim=-1, keepdim=True)).T * 100).softmax(-1)
```

## [simple] A simple program to start with

A multimodal model puts pictures and words in the same number space, so it can compare them.

```python
import math

photo_of_a_dog = [9, 1]
texts = {"a dog": [8, 1], "a car": [1, 9]}

for text, numbers in texts.items():
    print(text, "- distance:", round(math.dist(photo_of_a_dog, numbers), 1))
```

```output
a dog - distance: 1.0
a car - distance: 11.3
```

**What it does:** The numbers of the photo are close to the numbers of "a dog", so that text describes the photo. In a real model, one network reads the picture and another reads the text.

## [example] Worked example: contrastive logits

Batch of 2 pairs, similarities S = [[0.9, 0.2], [0.3, 0.8]], τ = 0.1 → logits [[9, 2], [3, 8]]. Image-0 loss = −log(e⁹/(e⁹ + e²)) ≈ 0.0009; image-1 loss = −log(e⁸/(e³ + e⁸)) ≈ 0.0067. Both pairs already well matched.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16
names = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
vocab = ["a", "digit", "handwritten", "number", "photo", "of", "the"] + names
def caption(c):                                                   # noisy captions with filler words
    words = list(rng.choice(vocab[:7], 3)) + [names[c]]
    rng.shuffle(words)
    return words
def bow(words):
    v = np.zeros(len(vocab))
    [v.__setitem__(vocab.index(w), v[vocab.index(w)] + 1) for w in words]
    return v
T = np.array([bow(caption(c)) for c in y])                         # 'text modality'
seen = y < 8                                                       # classes 8 and 9 never appear in contrastive training
idx = rng.permutation(np.where(seen)[0])
tr = idx[:1200]
test = np.setdiff1d(np.arange(len(y)), tr)

# Dual encoder: linear image tower (64 -> 32) and text tower (17 -> 32), trained with symmetric InfoNCE
Wi = rng.normal(0, 0.1, (64, 32))
Wt = rng.normal(0, 0.1, (len(vocab), 32))
tau = 0.1
def norm(Z):
    return Z / np.linalg.norm(Z, axis=1, keepdims=True)
def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
for step in range(1500):
    b = rng.choice(tr, 64, replace=False)
    Zi, Zt = X[b] @ Wi, T[b] @ Wt
    U, V = norm(Zi), norm(Zt)
    S = U @ V.T / tau
    I = np.eye(len(b))
    G = (softmax(S) - I + (softmax(S.T) - I).T) / (2 * len(b)) / tau    # dL/dS for symmetric cross-entropy
    dU, dV = G @ V, G.T @ U
    def back(Z, dN):                                                     # through L2 normalisation
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        N = Z / n
        return (dN - N * (dN * N).sum(1, keepdims=True)) / n
    Wi -= 2.0 * X[b].T @ back(Zi, dU)
    Wt -= 2.0 * T[b].T @ back(Zt, dV)
    if step % 500 == 0:
        loss = -np.mean(np.log(np.diag(softmax(S)) + 1e-12))
        print(f"step {step:4d} InfoNCE (image->text) loss {loss:.3f}")

print("(the loss plateaus near log(64/8) = 2.08: a batch of 64 holds ~8 pairs per class whose captions are")
print(" interchangeable, so the model cannot tell which same-class caption is 'the' match - real data has duplicates too)")
U_test = norm(X[test] @ Wi)
prompts = norm(np.array([bow(["a", "photo", "of", "the", n]) for n in names]) @ Wt)
pred = (U_test @ prompts.T).argmax(1)
yt = y[test]
print(f"\nzero-shot accuracy (text prompts only, no classifier training): seen classes 0-7 {np.mean(pred[yt < 8] == yt[yt < 8]):.3f}, "
      f"unseen classes 8-9 {np.mean(pred[yt >= 8] == yt[yt >= 8]):.3f}")
print("(unseen digits fail: their word was never paired with images - zero-shot only covers concepts seen in pre-training)")

# Cross-modal retrieval: text query -> nearest images
q = norm(bow(["handwritten", "three"])[None] @ Wt)
top = np.argsort(-(U_test @ q.T).ravel())[:10]
print("query 'handwritten three' -> labels of top-10 images:", y[test][top].tolist())

# Late fusion: image-only vs text-only vs combined classifier (both modalities degraded: blurry images, 30% wrong captions)
Tn = T.copy()
flip = rng.random(len(y)) < 0.3
Tn[flip] = np.array([bow(caption(c)) for c in rng.integers(0, 10, flip.sum())])
a, bb = rng.permutation(len(y))[:1000], rng.permutation(len(y))[1000:]
Xn = np.clip(X + rng.normal(0, 0.6, X.shape), 0, 1)
pi = LogisticRegression(max_iter=2000).fit(Xn[a], y[a])
pt = LogisticRegression(max_iter=2000).fit(Tn[a], y[a])
fused = (np.log(pi.predict_proba(Xn[bb]) + 1e-9) + np.log(pt.predict_proba(Tn[bb]) + 1e-9)).argmax(1)
print(f"\nnoisy image only {pi.score(Xn[bb], y[bb]):.3f} | noisy text only {pt.score(Tn[bb], y[bb]):.3f} | late fusion {np.mean(fused == y[bb]):.3f}")
print(f"worked example losses: {-np.log(np.exp(9) / (np.exp(9) + np.exp(2))):.4f}, {-np.log(np.exp(8) / (np.exp(3) + np.exp(8))):.4f}")
```

## [mistakes] Common mistakes

- **Trusting VLM outputs about fine details** (counts, small text, charts) without verification.
- **Downscaling images too aggressively** — small text becomes unreadable.
- **Assuming zero-shot covers niche domains** (medical, industrial) — fine-tune or use domain models.
- **Ignoring modality imbalance** — models rely on the easier modality and ignore the other.
- **Not evaluating per modality** in multimodal RAG (retrieval of figures/tables often fails silently).
- **Cost blind spots**: images can consume thousands of tokens each.

## [summary] Key takeaways

- Multimodal systems fuse modalities late, early, through cross-attention, or in shared embedding spaces.
- CLIP-style contrastive training aligns images and text, enabling zero-shot classification and cross-modal retrieval.
- VLMs project visual tokens into LLMs; diffusion models generate images conditioned on text.
- Evaluate grounding, per-modality retrieval and hallucinations; manage image token costs.
