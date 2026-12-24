---
slug: feedforward-networks
summary: Feedforward networks (multilayer perceptrons) pass inputs through stacked dense layers to outputs with no cycles. Learn the layer equations in matrix form for mini-batches, shapes and parameter counts, output layers and losses for each task, how width and depth trade off, and a complete training loop from scratch and in PyTorch.
difficulty: intermediate
minutes: 45
prerequisites: [activation-functions, matrix-multiplication, loss-functions]
visualizations: [neural-network]
next: backpropagation
tags: [feedforward neural network, multilayer perceptron, mlp, dense layer, forward propagation, batch, softmax, cross entropy]
practice:
  - q: "A batch X has shape (32, 20). Layer 1 has 64 units, layer 2 has 10 outputs. Give the shapes of W1, b1, H1, W2 and the logits."
    solution: "W1: (20, 64), b1: (64,), H1 = φ(XW1 + b1): (32, 64), W2: (64, 10), logits = H1W2 + b2: (32, 10). (PyTorch's nn.Linear stores weights as (out, in) and computes XWᵀ.)"
  - q: "Which output layer and loss would you use for: (a) predicting house price, (b) classifying an image into 1 of 100 classes, (c) tagging an article with any of 20 topics?"
    solution: "(a) one linear output unit + MSE (or Huber/MAE). (b) 100 logits + softmax cross-entropy (CrossEntropyLoss on logits). (c) 20 logits + sigmoid per output with binary cross-entropy (BCEWithLogitsLoss)."
  - q: "Your MLP reaches 99% training accuracy but 80% validation accuracy. Name four remedies."
    solution: "More data or augmentation, weight decay (L2), dropout, early stopping, a smaller network (fewer units/layers), and checking for leakage or distribution differences between splits."
interview:
  - q: "How do width and depth affect an MLP?"
    a: "Width (units per layer) increases the number of features each layer can represent; depth (layers) composes features hierarchically and can represent some functions exponentially more efficiently than a shallow net. Deeper nets are harder to optimise (vanishing/exploding gradients), needing good initialisation, normalisation and residual connections. In practice, for tabular data 2–4 hidden layers of 64–512 units with regularisation are typical; tune on validation data and watch for overfitting as capacity grows."
  - q: "What does 'feedforward' mean, and how do MLPs relate to transformers?"
    a: "Feedforward means information flows one way from inputs to outputs with no recurrent cycles, so the output depends only on the current input. Each transformer block contains a position-wise feedforward network — two dense layers with a GELU/SwiGLU activation, usually expanding to 4× the model width and projecting back — applied independently to each token after attention mixes information across tokens. These MLP layers hold most of a transformer's parameters."
quiz:
  - kind: numeric
    prompt: "Parameters in an MLP 10 → 32 → 32 → 1 (with biases)?"
    answer: 1441
    tolerance: 0
    explanation: "(10·32+32) + (32·32+32) + (32·1+1) = 352 + 1056 + 33."
  - kind: mcq
    prompt: "For a batch of B examples and a dense layer with weight W of shape (d_in, d_out), the output shape is:"
    options: ["(d_in, d_out)", "(B, d_out)", "(B, d_in)", "(d_out,)"]
    answer: 1
    explanation: "XW: (B, d_in) × (d_in, d_out)."
  - kind: mcq
    prompt: "An MLP's output depends on:"
    options: ["Previous inputs in a sequence", "Only the current input", "Random noise", "The test set"]
    answer: 1
    explanation: "No memory between inputs."
  - kind: mcq
    prompt: "PyTorch's nn.CrossEntropyLoss expects:"
    options: ["Softmax probabilities", "Raw logits", "One-hot predictions", "Sigmoid outputs"]
    answer: 1
    explanation: "It applies log-softmax internally."
---

## [overview] What is a feedforward network?

A **feedforward neural network** (a **multilayer perceptron**, MLP) is a stack of dense layers where information flows strictly forward:

$$H^{(1)} = \phi\big(X W^{(1)} + b^{(1)}\big), \quad H^{(l)} = \phi\big(H^{(l-1)} W^{(l)} + b^{(l)}\big), \quad \hat{Y} = g\big(H^{(L-1)} W^{(L)} + b^{(L)}\big)$$

- $X$: a **mini-batch** of shape (batch, features).
- $W^{(l)}$: shape (units in, units out); $b^{(l)}$: (units out).
- $\phi$: hidden activation (ReLU, GELU); $g$: output activation matched to the task.

Output layers and losses:

| Task | Output units | Output activation | Loss |
|---|---|---|---|
| regression | 1 (or k targets) | linear | MSE / MAE / Huber |
| binary classification | 1 | sigmoid | binary cross-entropy |
| multi-class (C classes) | C | softmax | categorical cross-entropy |
| multi-label (C tags) | C | sigmoid each | binary cross-entropy per tag |

## [why] Why this matters for AI engineers

- MLPs are the **building block** of nearly every architecture — heads on top of CNNs/transformers, the feed-forward sublayers in transformers, recommendation towers, embedding projections.
- They're a solid choice for **tabular data with many rows**, multimodal fusion, and learning on top of **pretrained embeddings**.
- Mastering shapes, parameter counts and output/loss pairing prevents the most common deep-learning bugs.

## [intuition] The intuition

An assembly line: raw materials (features) enter, each station (layer) reshapes them into something more useful, and the final station packages the product (prediction). Nothing travels backward on the line during prediction — feedback only flows backward during training, through backpropagation.

## [technical] How it works

### Batched forward pass

Processing a batch as one matrix multiplication per layer is what makes GPUs fast: $(B \times d_{in}) \cdot (d_{in} \times d_{out})$.

### Parameter count

$\sum_l (d_{l-1} \cdot d_l + d_l)$. Example: 784 → 256 → 128 → 10 has 200,960 + 32,896 + 1,290 = 235,146 parameters.

### Width, depth and capacity

- More units/layers → more capacity → lower training loss, higher overfitting risk.
- Typical tabular MLP: 2–4 layers, 128–512 units, ReLU/GELU, dropout 0.1–0.3, weight decay, batch or layer norm.
- Deeper networks benefit from **residual connections** and normalisation.

### Training loop

1. Shuffle data into mini-batches.
2. Forward pass → logits → loss.
3. Backward pass (backpropagation) → gradients.
4. Optimizer step (Adam/AdamW, SGD + momentum).
5. Evaluate on validation data each epoch; early stopping; learning-rate schedule.

### In PyTorch

```pysnippet
import torch
from torch import nn

class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes, p_drop=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(d_hidden, d_hidden), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(d_hidden, n_classes))           # logits, no softmax
    def forward(self, x):
        return self.net(x)

model = MLP(64, 128, 10)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()
for epoch in range(30):
    model.train()
    for xb, yb in train_loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        val_acc = (model(X_val).argmax(1) == y_val).float().mean()
```

### Inputs

Standardise numeric features; embed categorical features (learned embedding vectors) or one-hot encode them; handle missing values explicitly.

## [simple] A simple program to start with

Data moves forward through the layers, from input to output.

```python
import numpy as np

inputs = np.array([1, 2])
layer1 = np.array([[1, 0, 2], [1, 3, 0]])
layer2 = np.array([1, 1, 1])

hidden = np.maximum(0, inputs @ layer1)
output = hidden @ layer2

print("2 inputs:", inputs)
print("3 hidden values:", hidden)
print("1 output:", output)
```

```output
2 inputs: [1 2]
3 hidden values: [3 6 2]
1 output: 11
```

**What it does:** `@` multiplies the inputs by the weights of the layer. 2 numbers become 3, and 3 numbers become 1. Nothing goes backwards.

## [example] Worked example: shapes and a forward pass

Batch of 2 examples with 3 features → hidden 2 units (ReLU) → 2 classes (softmax).

$X = \begin{pmatrix}1 & 0 & 2 \\ 0 & 1 & 1\end{pmatrix}$, $W^{(1)} = \begin{pmatrix}1 & -1 \\ 0 & 2 \\ 0.5 & 0\end{pmatrix}$, $b^{(1)} = (0, 0)$.

- $XW^{(1)} = \begin{pmatrix}1 + 0 + 1 & -1 + 0 + 0 \\ 0 + 0 + 0.5 & 0 + 2 + 0\end{pmatrix} = \begin{pmatrix}2 & -1 \\ 0.5 & 2\end{pmatrix}$ → ReLU → $\begin{pmatrix}2 & 0 \\ 0.5 & 2\end{pmatrix}$.
- $W^{(2)} = \begin{pmatrix}1 & 0 \\ 0 & 1\end{pmatrix}$, $b^{(2)} = 0$ → logits = same matrix.
- Softmax row 1: (2, 0) → (0.881, 0.119); row 2: (0.5, 2) → (0.182, 0.818).

Shapes: (2,3)·(3,2) → (2,2) → (2,2)·(2,2) → (2,2). Parameters: 3·2 + 2 + 2·2 + 2 = 14.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

# Worked example
X = np.array([[1, 0, 2], [0, 1, 1]], dtype=float)
W1 = np.array([[1, -1], [0, 2], [0.5, 0]])
W2 = np.eye(2)
H = np.maximum(0, X @ W1)
print("hidden:", H.tolist(), "probabilities:", softmax(H @ W2).round(3).tolist())

# A reusable MLP from scratch: forward, backward, Adam, mini-batches
class MLP:
    def __init__(self, sizes, seed=0):
        rng = np.random.default_rng(seed)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]   # He init
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
    def forward(self, X):
        self.acts, self.zs = [X], []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.acts[-1] @ W + b
            self.zs.append(z)
            self.acts.append(z if i == len(self.W) - 1 else np.maximum(0, z))
        return self.acts[-1]                                   # logits
    def backward(self, logits, y, weight_decay=1e-4):
        delta = softmax(logits)
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)   # d(loss)/d(logits)
        grads_W, grads_b = [], []
        for i in reversed(range(len(self.W))):
            grads_W.insert(0, self.acts[i].T @ delta + weight_decay * self.W[i])
            grads_b.insert(0, delta.sum(axis=0))
            if i > 0:
                delta = (delta @ self.W[i].T) * (self.zs[i - 1] > 0)
        return grads_W + grads_b
    def adam_step(self, grads, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for k, (p, g) in enumerate(zip(self.W + self.b, grads)):
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g ** 2
            p -= lr * (self.m[k] / (1 - b1 ** self.t)) / (np.sqrt(self.v[k] / (1 - b2 ** self.t)) + eps)

Xd, yd = load_digits(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(Xd, yd, test_size=0.25, random_state=0, stratify=yd)
X_tr, X_val, y_tr, y_val = train_test_split(X_tr, y_tr, test_size=0.2, random_state=0, stratify=y_tr)
sc = StandardScaler().fit(X_tr)
X_tr, X_val, X_te = sc.transform(X_tr), sc.transform(X_val), sc.transform(X_te)

net = MLP([64, 128, 64, 10])
print("parameters:", sum(W.size for W in net.W) + sum(b.size for b in net.b))
rng = np.random.default_rng(1)
best, best_state, patience = 0, None, 0
for epoch in range(1, 61):
    order = rng.permutation(len(y_tr))
    for start in range(0, len(order), 32):
        idx = order[start:start + 32]
        logits = net.forward(X_tr[idx])
        net.adam_step(net.backward(logits, y_tr[idx]))
    val_acc = np.mean(net.forward(X_val).argmax(1) == y_val)
    if val_acc > best:
        best, patience = val_acc, 0
        best_state = ([W.copy() for W in net.W], [b.copy() for b in net.b])
    else:
        patience += 1
    if epoch % 10 == 0:
        print(f"epoch {epoch:2d}: val accuracy {val_acc:.3f}")
    if patience >= 10:
        print(f"early stopping at epoch {epoch}")
        break
net.W, net.b = best_state
print(f"from-scratch MLP test accuracy: {np.mean(net.forward(X_te).argmax(1) == y_te):.3f} (best val {best:.3f})")

sk = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=300, early_stopping=True, random_state=0).fit(X_tr, y_tr)
print(f"sklearn MLPClassifier test accuracy: {sk.score(X_te, y_te):.3f}")
```

## [mistakes] Common mistakes

- **Shape mismatches** (transposed weights, missing batch dimension).
- **Softmax/sigmoid in the model and again in the loss.**
- **Unscaled inputs** and no validation monitoring.
- **Too large a network on small data** without regularisation or early stopping.
- **Forgetting `model.eval()` / `torch.no_grad()`** during evaluation (dropout still active, wasted memory).

## [summary] Key takeaways

- An MLP is stacked dense layers $H = \phi(XW + b)$ with no cycles, processed in mini-batches.
- Match the output activation and loss to the task: linear/MSE, sigmoid/BCE, softmax/cross-entropy.
- Count parameters as $\sum (d_{in} d_{out} + d_{out})$; capacity grows with width and depth.
- Train with mini-batches, an optimizer like Adam, validation monitoring and early stopping.
