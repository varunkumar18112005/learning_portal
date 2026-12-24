---
slug: dropout
summary: Dropout randomly zeroes a fraction of activations during training, forcing networks to learn redundant, robust features and reducing overfitting. Learn inverted dropout scaling, train vs inference behaviour, typical rates and placement, the ensemble interpretation, variants (DropConnect, spatial dropout, attention dropout, stochastic depth), and Monte Carlo dropout for uncertainty.
difficulty: intermediate
minutes: 35
prerequisites: [feedforward-networks, regularization, bias-variance]
visualizations: [neural-network]
next: cnn
tags: [dropout, regularization, inverted dropout, overfitting, mc dropout, stochastic depth, ensemble, uncertainty]
practice:
  - q: "With inverted dropout and p = 0.25 (drop probability), an activation of 2.0 is kept. What value is passed on during training, and what at inference?"
    solution: "Kept activations are scaled by 1/(1 − p) = 1/0.75 = 1.333, so 2.0 becomes 2.667 during training. At inference dropout is disabled and the activation passes unchanged as 2.0. The scaling keeps the expected activation equal between training and inference."
  - q: "Training loss with dropout is higher than validation loss. Is that a bug?"
    solution: "Not necessarily. Training loss is computed with dropout active (a handicapped network with noise), while validation uses the full network without dropout, so validation loss can be lower. Compare training loss computed in eval mode if you need a like-for-like comparison."
  - q: "How would you use dropout to estimate a model's uncertainty on a prediction?"
    solution: "Monte Carlo dropout: keep dropout active at inference, run the same input T times (e.g. 30), and use the mean of the predictions as the estimate and their variance/entropy as an uncertainty measure. High variance flags inputs the model is unsure about (e.g. out-of-distribution) — useful for routing to humans or abstaining."
interview:
  - q: "Why does dropout reduce overfitting?"
    a: "Randomly removing units prevents co-adaptation — units can't rely on specific other units being present, so each must learn features useful on its own, producing more redundant, robust representations. Training with dropout is like training an exponential number of thinned subnetworks with shared weights; inference with the full (scaled) network approximates averaging their predictions — an implicit ensemble. It also injects noise, acting like a regulariser related to L2 in simple settings."
  - q: "How is dropout used in transformers and modern LLMs?"
    a: "Transformers apply dropout to attention weights (attention dropout), to the outputs of attention and MLP sublayers before the residual addition (residual dropout), and sometimes to embeddings, typically with p ≈ 0.1 (BERT, original Transformer). Many large LLM pretraining runs use little or no dropout because they train on huge datasets for roughly one epoch where overfitting is minimal; dropout is more useful when fine-tuning on small datasets. Stochastic depth (dropping whole residual blocks) is common in vision transformers."
quiz:
  - kind: mcq
    prompt: "At inference, standard (inverted) dropout:"
    options: ["Drops the same units as in training", "Is disabled; all units are used without scaling", "Doubles activations", "Drops 50% of inputs"]
    answer: 1
    explanation: "Scaling happened during training."
  - kind: numeric
    prompt: "Inverted dropout with p = 0.5: scaling factor applied to kept units?"
    answer: 2
    tolerance: 0
    explanation: "1 / (1 − 0.5)."
  - kind: mcq
    prompt: "Dropout mainly reduces:"
    options: ["Bias", "Variance (overfitting)", "Training time", "Model size at inference"]
    answer: 1
    explanation: "A regulariser."
  - kind: mcq
    prompt: "In PyTorch, dropout is active when:"
    options: ["model.eval() is called", "model.train() mode is set", "Always", "Never"]
    answer: 1
    explanation: "Switch to eval for inference."
---

## [overview] What is dropout?

**Dropout** (Srivastava, Hinton et al., 2014) randomly sets each activation to zero with probability $p$ during training:

$$m_i \sim \text{Bernoulli}(1 - p), \qquad \tilde{h}_i = \frac{m_i\, h_i}{1 - p} \quad \text{(inverted dropout)}$$

- Scaling by $1/(1 - p)$ keeps $\mathbb{E}[\tilde{h}_i] = h_i$.
- **Inference**: no dropout, no scaling — the full network is used.
- A new random mask is drawn for every example and every forward pass.

Typical rates: 0.1 in transformers, 0.2–0.5 in MLP hidden layers, 0.1–0.3 for CNN dense heads; input dropout ≤ 0.2.

## [why] Why this matters for AI engineers

- One of the simplest, most effective **regularisers** for neural networks — especially when fine-tuning on small datasets.
- Present in standard architectures (BERT, original Transformer, many MLP heads) — you'll tune `dropout` and `attention_dropout` in configs.
- **Train/eval mode bugs** (dropout active at inference) cause noisy, inconsistent predictions.
- **MC dropout** offers cheap uncertainty estimates for abstention and active learning.

## [intuition] The intuition

A team where random members are absent every day can't depend on any single star; everyone learns to cover multiple roles, so the team is robust. Dropout forces each unit to be useful in many different "teams" of other units, discouraging fragile co-dependencies that only fit the training data.

## [technical] How it works

### Ensemble view

A network with $n$ droppable units has $2^n$ possible thinned subnetworks sharing weights. Training samples one per step; inference with the full scaled network approximates the geometric mean of their predictions.

### Placement

- After activations in dense layers: `Linear → ReLU → Dropout`.
- Transformers: attention probabilities, sublayer outputs before the residual add, embeddings.
- CNNs: mostly in classifier heads; **spatial dropout** (`Dropout2d`) drops whole feature maps since neighbouring pixels are correlated.
- RNNs: **variational dropout** — same mask at every time step; avoid dropping recurrent connections naively.

### Interaction with other techniques

- With BatchNorm, dropout before BN can shift statistics between train and inference ("variance shift"); place dropout after BN blocks or use less.
- Large datasets + short training (LLM pretraining) → little need for dropout.
- Combine with weight decay, augmentation and early stopping.

### Variants

| Variant | What is dropped |
|---|---|
| DropConnect | individual weights |
| Spatial dropout | whole channels |
| Attention dropout | attention weights |
| Stochastic depth / DropPath | whole residual blocks |
| DropBlock | contiguous regions of feature maps |
| Embedding/word dropout | entire tokens |

### Monte Carlo dropout

Keep dropout on at inference, run $T$ stochastic passes, average predictions; variance approximates model (epistemic) uncertainty (Gal & Ghahramani's Bayesian interpretation).

```pysnippet
import torch
from torch import nn
model = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10))
model.eval()                                   # dropout off: deterministic predictions
def mc_predict(model, x, T=30):
    model.train()                              # dropout on (beware BatchNorm: enable only Dropout modules)
    with torch.no_grad():
        probs = torch.stack([model(x).softmax(-1) for _ in range(T)])
    model.eval()
    return probs.mean(0), probs.std(0)
```

## [simple] A simple program to start with

Dropout switches off random neurons during training, so the network does not depend on only a few.

```python
import random
random.seed(1)

neurons = [5, 8, 3, 6]

for step in range(3):
    active = [n if random.random() > 0.5 else 0 for n in neurons]
    print("Training step", step + 1, active)

print("Real use:    ", neurons)
```

```output
Training step 1 [0, 8, 3, 0]
Training step 2 [0, 0, 3, 6]
Training step 3 [0, 0, 3, 0]
Real use:     [5, 8, 3, 6]
```

**What it does:** In every training step, different neurons become 0. In real use, all of them work together. (Real dropout also makes the remaining values bigger, to keep the total balanced.)

## [example] Worked example: inverted dropout by hand

Activations $h = (1.0, 2.0, 3.0, 4.0)$, $p = 0.5$, random mask $m = (1, 0, 1, 0)$.

- Training output: $(1.0, 0, 3.0, 0) / 0.5 = (2.0, 0, 6.0, 0)$. Sum = 8, compared with the original sum 10 — on average (over masks) the sum stays 10.
- Inference output: $(1.0, 2.0, 3.0, 4.0)$ unchanged.

Expected value of one unit: $(1 - p) \cdot \frac{h}{1 - p} + p \cdot 0 = h$ ✓.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)

def dropout(h, p, training):
    if not training or p == 0:
        return h, None
    mask = (rng.random(h.shape) >= p)
    return h * mask / (1 - p), mask

# Worked example and the expectation check
h = np.array([1.0, 2.0, 3.0, 4.0])
fixed_mask = np.array([1, 0, 1, 0])
print("training output with mask (1,0,1,0):", h * fixed_mask / 0.5, "| inference:", dropout(h, 0.5, training=False)[0])
samples = np.array([dropout(h, 0.5, True)[0] for _ in range(20_000)])
print("average over 20k random masks:", samples.mean(axis=0).round(2), "(equals h)")

# Overfitting experiment: small noisy dataset, two wide hidden layers, trained long (full-batch gradient descent)
X, y = make_classification(n_samples=600, n_features=60, n_informative=10, n_redundant=10, flip_y=0.1, class_sep=0.8, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.5, random_state=0)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

def train_mlp(p, epochs=600, width=128, lr=0.3, seed=0):
    r = np.random.default_rng(seed)
    W1 = r.normal(0, np.sqrt(2 / 60), (60, width))
    W2 = r.normal(0, np.sqrt(2 / width), (width, width))
    W3 = r.normal(0, np.sqrt(1 / width), (width, 1))
    keep = lambda a: (r.random(a.shape) >= p) / (1 - p)               # inverted-dropout mask (all ones if p = 0)
    for _ in range(epochs):
        z1 = X_tr @ W1
        k1 = keep(z1)
        d1 = np.maximum(0, z1) * k1
        z2 = d1 @ W2
        k2 = keep(z2)
        d2 = np.maximum(0, z2) * k2
        g = (sig(d2 @ W3).ravel() - y_tr)[:, None] / len(y_tr)
        g2 = g @ W3.T * k2 * (z2 > 0)
        g1 = g2 @ W2.T * k1 * (z1 > 0)
        W3 -= lr * d2.T @ g
        W2 -= lr * d1.T @ g2
        W1 -= lr * X_tr.T @ g1
    predict = lambda X: sig(np.maximum(0, np.maximum(0, X @ W1) @ W2) @ W3).ravel()   # inference: no dropout
    return predict, (W1, W2, W3)

print(f"\n{'dropout':8s} train acc  test acc  test log loss")
for p in [0.0, 0.3, 0.5]:
    predict, _ = train_mlp(p)
    pt = predict(X_te)
    ll = -np.mean(y_te * np.log(pt + 1e-9) + (1 - y_te) * np.log(1 - pt + 1e-9))
    print(f"p={p:<6} {np.mean((predict(X_tr) > 0.5) == y_tr):9.3f} {np.mean((pt > 0.5) == y_te):9.3f} {ll:14.3f}")
print("all versions memorise the training set; moderate dropout (0.3) gives a small test gain here,")
print("while 0.5 is too much for this small network - treat p as a hyperparameter and tune it on validation data")

# Monte Carlo dropout: keep dropout on at inference and look at the spread of predictions
_, (W1, W2, W3) = train_mlp(0.3)
def mc_predict(x, T=200, p=0.3):
    preds = []
    for _ in range(T):
        a1 = dropout(np.maximum(0, x @ W1), p, True)[0]
        preds.append(sig(dropout(np.maximum(0, a1 @ W2), p, True)[0] @ W3).ravel())
    return np.mean(preds, axis=0), np.std(preds, axis=0)
m, s = mc_predict(X_te)
confident, unsure = np.argsort(s)[:3], np.argsort(s)[-3:]
print(f"\nMC dropout: least uncertain test points std {s[confident].round(3)}, most uncertain {s[unsure].round(3)}")
err = (m > 0.5) != y_te
print(f"error rate among the 20% most uncertain predictions: {err[s >= np.percentile(s, 80)].mean():.2f} vs the rest {err[s < np.percentile(s, 80)].mean():.2f}")
```

## [mistakes] Common mistakes

- **Leaving dropout on at inference** (forgetting `model.eval()`), or turning BatchNorm into train mode while doing MC dropout.
- **Too high rates** (≥ 0.5 everywhere) causing underfitting and slow training.
- **Dropout on inputs of small tabular data** that removes crucial features.
- **Comparing training loss (with dropout) to validation loss** as if like-for-like.
- **Using standard dropout masks per time step in RNNs** instead of variational dropout.

## [summary] Key takeaways

- Dropout zeroes activations with probability p in training and scales the rest by 1/(1 − p); inference uses the full network.
- It prevents co-adaptation and acts like an implicit ensemble — a strong regulariser for small data.
- Typical rates: 0.1 in transformers, 0.2–0.5 in MLP layers; variants drop channels, attention weights or whole blocks.
- MC dropout (dropout on at inference, many passes) provides cheap uncertainty estimates.
