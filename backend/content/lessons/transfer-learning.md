---
slug: transfer-learning
summary: Transfer learning reuses what a model learned on a large source task to solve a target task with far less data. Learn feature extraction versus fine-tuning, which layers transfer, choosing pretrained models (ImageNet CNNs, ViTs, BERT, CLIP, LLMs), domain gap and negative transfer, learning-rate and freezing strategies, and a practical recipe for images, text and tabular-adjacent problems.
difficulty: intermediate
minutes: 40
prerequisites: [feedforward-networks, cnn, bias-variance]
visualizations: [neural-network]
next: fine-tuning
tags: [transfer learning, pretrained models, feature extraction, fine-tuning, linear probe, domain adaptation, negative transfer, foundation models]
practice:
  - q: "You have 500 labelled X-ray images for a 3-class problem. Outline a transfer-learning plan."
    solution: "Start from a pretrained image backbone (ImageNet ConvNeXt/ResNet/ViT, or better a medical-imaging pretrained model). Step 1: freeze the backbone and train a new 3-class head (linear probe) as a baseline. Step 2: unfreeze the top blocks (or all) and fine-tune with a small learning rate (e.g. 1e-4 to 1e-5 for the backbone, 10× higher for the head), with augmentation (flips/crops appropriate to X-rays), early stopping, and patient-grouped cross-validation. Compare against the frozen baseline; check calibration and per-class recall."
  - q: "When might transfer learning hurt (negative transfer)?"
    solution: "When the source and target tasks or domains share little structure: e.g. natural-image features for spectrograms or radar with very different statistics, or a model pretrained on a different language. Pretrained features may be irrelevant or biased, and aggressive fine-tuning can overfit. Always compare against a from-scratch or simple baseline, try domain-specific pretrained models, and consider self-supervised pretraining on unlabelled in-domain data."
  - q: "Why use a lower learning rate for pretrained layers than for the new head?"
    solution: "The pretrained weights are already good; large updates (especially from the large, noisy gradients of a randomly initialised head early in training) can destroy useful features — 'catastrophic forgetting'. Discriminative learning rates (smaller for lower layers), warmup, or training the head first, then unfreezing, preserve the pretrained knowledge while adapting it."
interview:
  - q: "Explain feature extraction vs fine-tuning."
    a: "Feature extraction freezes the pretrained network and uses its outputs (embeddings) as inputs to a new, small model — a linear probe or small MLP. It's cheap, needs little data, and avoids overfitting, but can't adapt features to the new domain. Fine-tuning updates some or all pretrained weights on the target task (usually with a smaller learning rate), adapting features and typically giving higher accuracy when you have enough data and compute, at the risk of overfitting and forgetting. Parameter-efficient fine-tuning (LoRA, adapters) is a middle ground. Choose based on data size, domain similarity and compute."
  - q: "Why does transfer learning work?"
    a: "Lower layers of deep networks learn general features (edges, textures in vision; syntax and word meaning in language) that are useful across many tasks, while higher layers are more task-specific. Pretraining on large, diverse data learns representations that capture this shared structure, so the target task only needs to learn a small mapping from good features to labels — reducing the sample complexity. Foundation models push this further: one pretrained model adapts to many tasks via fine-tuning, prompting or embeddings."
quiz:
  - kind: mcq
    prompt: "In feature extraction, the pretrained backbone is:"
    options: ["Re-initialised", "Frozen; only a new head is trained", "Trained with a high learning rate", "Discarded"]
    answer: 1
    explanation: "Its outputs are used as features."
  - kind: mcq
    prompt: "Which layers of a pretrained CNN are typically most general?"
    options: ["The earliest layers", "The final classification layer", "Only the softmax", "None"]
    answer: 0
    explanation: "Edges and textures transfer broadly."
  - kind: mcq
    prompt: "Transfer learning is most beneficial when:"
    options: ["The target dataset is small and related to the source", "Target data is unlimited and unrelated", "Labels are random", "The model is linear"]
    answer: 0
    explanation: "Shared structure + few labels."
  - kind: mcq
    prompt: "A 'linear probe' is:"
    options: ["A debugging tool for GPUs", "A linear classifier trained on frozen features", "A pruning method", "A tokenizer"]
    answer: 1
    explanation: "Standard way to evaluate representations."
---

## [overview] What is transfer learning?

**Transfer learning** takes a model trained on a **source** task (usually large and general) and reuses its knowledge for a **target** task (usually small and specific).

| Strategy | What's trained | When |
|---|---|---|
| **Feature extraction / linear probe** | new head only (backbone frozen) | very little data, similar domain, cheap |
| **Partial fine-tuning** | top layers + head | moderate data |
| **Full fine-tuning** | all weights (small LR) | more data, domain shift |
| **Parameter-efficient fine-tuning** | small added modules (LoRA, adapters) | large models, many tasks |
| **Prompting / in-context learning** | nothing | LLMs, few examples |
| **Embeddings + classic ML** | downstream model on embeddings | text/images in tabular pipelines |

Common sources: ImageNet CNNs/ViTs, CLIP (image–text), BERT/RoBERTa and sentence-embedding models, Whisper (speech), LLMs.

## [why] Why this matters for AI engineers

- It's the **default way to build deep-learning solutions** in industry: almost nobody trains vision or language models from scratch.
- It turns **hundreds of labels** into a working model, cutting data, compute and time by orders of magnitude.
- Choosing **the right pretrained model, layers to adapt, and learning rates** is a key engineering skill.
- Embeddings from pretrained models power **search, RAG, clustering, recommendations and classifiers**.

## [intuition] The intuition

Someone who already plays the piano learns the organ much faster than a beginner: finger skills and music theory transfer; only the pedals and stops are new. A pretrained model already "knows" edges, shapes and textures (or grammar and word meaning); the target task only has to learn the new part. But a pianist's skills don't help much with learning to swim — when tasks share little, transfer gives little or even hurts.

## [technical] How it works

### What transfers

- **Early layers**: generic (edges, colours, n-grams) — transfer broadly.
- **Middle layers**: parts, textures, phrases.
- **Late layers**: source-task specific — often replaced or fine-tuned.

### Practical recipe

1. **Choose a backbone** close to your domain and deployment constraints (accuracy vs latency).
2. **Match preprocessing** used in pretraining (resize, normalisation, tokenizer).
3. **Replace the head** for your classes/targets.
4. **Linear probe** first (frozen) → strong baseline.
5. **Fine-tune** progressively: unfreeze top blocks, then all; use small LRs (1e-5 to 1e-4), warmup, weight decay; **discriminative LRs** (smaller for lower layers).
6. **Regularise**: augmentation, early stopping, label smoothing; watch BatchNorm with small batches.
7. **Evaluate** against a from-scratch/simple baseline with proper (grouped/time-based) splits.

### Domain gap and negative transfer

Large differences between source and target (medical vs natural images, different languages, sensor data) reduce benefits. Remedies: domain-specific pretrained models, **self-supervised pretraining** on unlabelled in-domain data (contrastive learning, masked autoencoding), domain adaptation.

```pysnippet
import torch, torchvision
from torch import nn
model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
for p in model.parameters():
    p.requires_grad = False                                  # feature extraction
model.fc = nn.Linear(model.fc.in_features, 3)               # new head (trainable)
# later: unfreeze the last stage with a smaller learning rate
for p in model.layer4.parameters():
    p.requires_grad = True
opt = torch.optim.AdamW([{"params": model.fc.parameters(), "lr": 1e-3},
                         {"params": model.layer4.parameters(), "lr": 1e-4}], weight_decay=0.01)
```

```pysnippet
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
encoder = SentenceTransformer("all-MiniLM-L6-v2")           # pretrained text encoder
clf = LogisticRegression(max_iter=1000).fit(encoder.encode(train_texts), train_labels)
```

## [simple] A simple program to start with

Start from a model that already knows something similar.

```python
def practice(skill, days):
    for day in range(days):
        skill = skill + (100 - skill) * 0.1
    return round(skill)

print("New learner after 10 days:", practice(skill=0, days=10))
print("Guitar player learning violin:", practice(skill=60, days=10))
```

```output
New learner after 10 days: 65
Guitar player learning violin: 86
```

**What it does:** The second person starts with a skill of 60 because music is familiar. In the same time they get further. A model that was trained on millions of pictures helps you in the same way.

## [example] Worked example: how much data transfer saves

A team needs a defect classifier for 4 defect types with 800 labelled images.

| Approach | Accuracy | Training time |
|---|---|---|
| Small CNN from scratch | 71% | 1 h |
| Frozen ImageNet ResNet-50 + logistic regression | 86% | 5 min |
| Fine-tuned ResNet-50 (last stage, LR 1e-4) | 92% | 30 min |
| Fine-tuned all layers, LR 1e-2 | 64% (pretrained features destroyed) | 30 min |

(Illustrative but typical numbers.) The last row shows why learning rates for pretrained weights must be small.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)
D, K = 30, 6

# Tasks share hidden structure: targets are different combinations of nonlinear features of x
A, B = rng.normal(size=(D, K)) * 2 / np.sqrt(D), rng.normal(size=(D, K)) * 2 / np.sqrt(D)
hidden_features = lambda X, M: np.tanh(X @ M) ** 2 + np.sin(X @ M)
def make_task(n, M, w, noise=0.1):
    X = rng.normal(size=(n, D))
    return X, hidden_features(X, M) @ w + noise * rng.normal(size=n)
w_source, w_related, w_unrelated = rng.normal(size=K), rng.normal(size=K), rng.normal(size=K)

# 1) Pretrain on a large source task
X_src, y_src = make_task(12_000, A, w_source)
pretrained = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=0).fit(X_src, y_src)
print(f"source task R^2: {pretrained.score(*make_task(2000, A, w_source)):.3f}")

def frozen_features(X):                            # the pretrained network's hidden layers (frozen)
    h = np.maximum(0, X @ pretrained.coefs_[0] + pretrained.intercepts_[0])
    return np.maximum(0, h @ pretrained.coefs_[1] + pretrained.intercepts_[1])

# 2) Small target tasks: related (same hidden features) and unrelated (different features)
print(f"\n{'target task':10s} {'n':>5s}  {'ridge raw':>9s}  {'MLP scratch':>11s}  {'linear probe on pretrained':>26s}")
for name, M, w in [("related", A, w_related), ("unrelated", B, w_unrelated)]:
    X_te, y_te = make_task(3000, M, w)
    for n in [30, 100, 1000]:
        X_tr, y_tr = make_task(n, M, w)
        raw = Ridge(alpha=10.0).fit(X_tr, y_tr).score(X_te, y_te)
        scratch = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=500, alpha=1e-2, random_state=0).fit(X_tr, y_tr).score(X_te, y_te)
        probe = Ridge(alpha=1.0).fit(frozen_features(X_tr), y_tr).score(frozen_features(X_te), y_te)
        print(f"{name:10s} {n:5d}  {raw:9.3f}  {scratch:11.3f}  {probe:26.3f}")
print("\nrelated task: pretrained features help a lot with few labels")
print("unrelated task: no benefit, and with very few labels the probe is worse than the baseline (negative transfer)")
print("always compare against a simple baseline before trusting a pretrained model")
```

## [mistakes] Common mistakes

- **Training from scratch** when good pretrained models exist.
- **Mismatched preprocessing** (normalisation stats, image size, tokenizer) vs pretraining.
- **Learning rate too high** for pretrained layers → destroyed features.
- **Skipping the frozen baseline**, so you don't know whether fine-tuning helped.
- **Ignoring licences** of pretrained weights and datasets, and inherited biases.
- **Leakage** when the pretrained model may have seen your test data (benchmarks, public datasets).

## [summary] Key takeaways

- Transfer learning reuses pretrained representations so small target datasets suffice.
- Feature extraction (frozen backbone + new head) is cheap and robust; fine-tuning adapts features for higher accuracy.
- Early layers are general, late layers task-specific; use small, discriminative learning rates.
- Benefits depend on source–target similarity — beware negative transfer and always benchmark against a baseline.
