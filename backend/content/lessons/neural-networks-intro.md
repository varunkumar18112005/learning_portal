---
slug: neural-networks-intro
summary: Neural networks are functions built from layers of simple units that multiply inputs by learned weights, add biases and apply nonlinear activations. Learn what they are, why depth and nonlinearity give them power, how they are trained (loss, gradients, backpropagation, optimizers), when they beat classical ML, and the ecosystem (PyTorch, Keras) you'll use.
difficulty: beginner
minutes: 40
prerequisites: [what-is-ml, matrix-multiplication, gradient-descent]
visualizations: [neural-network, activation-functions]
next: artificial-neurons
tags: [neural networks, deep learning, layers, weights, activation, training loop, pytorch, universal approximation]
practice:
  - q: "A network has 784 inputs, a hidden layer of 128 units and 10 outputs (fully connected, with biases). How many parameters does it have?"
    solution: "Layer 1: 784·128 weights + 128 biases = 100,352 + 128 = 100,480. Layer 2: 128·10 + 10 = 1,290. Total = 101,770."
  - q: "Why does stacking linear layers without activation functions not increase a network's expressive power?"
    solution: "A composition of linear (affine) maps is itself an affine map: W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂). So any depth of purely linear layers is equivalent to one linear layer; nonlinear activations between layers are what allow networks to represent curved decision boundaries and complex functions."
  - q: "For which of these problems would you reach for a neural network first: (a) predicting loan default from 30 tabular features, (b) classifying X-ray images, (c) transcribing speech, (d) forecasting next week's sales of 50 products?"
    solution: "(b) and (c): raw high-dimensional perceptual data where networks learn features (usually fine-tuning pretrained models). (a) gradient-boosted trees are typically stronger and simpler on tabular data. (d) classical forecasting or boosted trees are good baselines; neural forecasters help mainly with many related series and lots of data."
interview:
  - q: "What is deep learning and why did it take off around 2012?"
    a: "Deep learning trains neural networks with many layers that learn hierarchical representations directly from raw data — edges → textures → objects in images, characters → words → meaning in text. It took off when three things came together: large labelled datasets (ImageNet), GPU compute making training millions of parameters feasible, and algorithmic improvements (ReLU activations, better initialisation, dropout, batch norm, Adam). AlexNet's 2012 ImageNet win showed a large margin over hand-engineered features, and transformers later extended this to language."
  - q: "Describe the training loop of a neural network."
    a: "For each mini-batch: forward pass — compute predictions layer by layer; compute the loss (e.g. cross-entropy); backward pass — backpropagation computes the gradient of the loss with respect to every parameter using the chain rule; optimizer step — update parameters (SGD with momentum, Adam) using the gradients and learning rate; zero the gradients. Repeat for many epochs, monitoring validation loss for early stopping and tuning, with regularisation such as weight decay, dropout and data augmentation."
quiz:
  - kind: mcq
    prompt: "The role of activation functions is to:"
    options: ["Speed up matrix multiplication", "Introduce nonlinearity so the network can model complex functions", "Normalise inputs", "Reduce the number of parameters"]
    answer: 1
    explanation: "Without them, the network collapses to a linear model."
  - kind: numeric
    prompt: "How many parameters in a dense layer from 100 inputs to 50 outputs with biases?"
    answer: 5050
    tolerance: 0
    explanation: "100·50 + 50."
  - kind: mcq
    prompt: "Backpropagation computes:"
    options: ["The predictions", "Gradients of the loss with respect to all parameters", "The learning rate", "The training data"]
    answer: 1
    explanation: "Using the chain rule backward through the network."
  - kind: mcq
    prompt: "On typical tabular business data, a strong first model is usually:"
    options: ["A large CNN", "Gradient-boosted trees", "A GAN", "An RNN"]
    answer: 1
    explanation: "Networks shine on images, audio, text and very large datasets."
---

## [overview] What are neural networks?

A **neural network** is a parameterised function made of **layers**. Each dense (fully connected) layer computes

$$h = \phi(W x + b)$$

— a matrix multiplication by **weights** $W$, plus **biases** $b$, followed by a nonlinear **activation** $\phi$ (ReLU, sigmoid, tanh, GELU). Stacking layers gives

$$\hat{y} = f_L(\dots f_2(f_1(x)))$$

Vocabulary:

| Term | Meaning |
|---|---|
| neuron / unit | one output of a layer: weighted sum + activation |
| input / hidden / output layer | first, intermediate, final layers |
| depth / width | number of layers / units per layer |
| parameters | all weights and biases (learned) |
| forward pass | computing outputs from inputs |
| loss | how wrong the outputs are |
| backpropagation | computing gradients of the loss for every parameter |
| optimizer | rule for updating parameters (SGD, Adam) |
| epoch / batch | one pass over the data / a subset used per update |

Architectures: **MLPs** (dense layers), **CNNs** (images), **RNNs/LSTMs** (sequences), **transformers** (attention; language, vision, audio), **autoencoders** and **GANs/diffusion** (generation).

## [why] Why this matters for AI engineers

- Neural networks power **LLMs, embeddings, vision, speech, recommendation** — the core of modern AI products.
- Even when you use pretrained models via APIs, you'll **fine-tune**, **embed**, **evaluate** and **debug** networks.
- Understanding layers, parameters, losses and training dynamics lets you reason about **cost, latency, memory** and failure modes.
- It tells you **when not to use them**: classical ML often wins on small tabular data.

## [intuition] The intuition

Each layer re-describes the data in a more useful way. For a face photo, early layers detect edges, later ones eyes and noses, final ones whole faces. Nobody hand-designs these detectors — training nudges millions of weights so that the final description makes the prediction easy. Nonlinear activations are like hinges that let the function bend; with enough hinges, you can approximate almost any shape.

## [technical] How it works

### Representational power

- **Universal approximation**: a network with one hidden layer of enough units and a nonlinear activation can approximate any continuous function on a bounded domain.
- **Depth** helps in practice: deep networks represent compositional, hierarchical functions with far fewer parameters than shallow ones.

### Training

1. Initialise weights randomly (carefully scaled).
2. For each mini-batch: forward pass → loss → backward pass (gradients) → optimizer update.
3. Monitor training and validation loss; stop early, tune learning rate, regularise.

Typical losses: mean squared error (regression), cross-entropy (classification), contrastive losses (embeddings), next-token cross-entropy (LLMs).

### Key ingredients that make deep nets trainable

ReLU-family activations, good initialisation (He/Xavier), normalisation layers (batch/layer norm), residual connections, adaptive optimizers (Adam/AdamW), learning-rate schedules (warm-up, cosine decay), regularisation (dropout, weight decay, augmentation), and GPUs/TPUs.

### Frameworks

PyTorch (most research and industry), TensorFlow/Keras, JAX. A PyTorch MLP:

```pysnippet
import torch
from torch import nn
model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
for x, y in loader:                  # mini-batches
    opt.zero_grad()
    loss = loss_fn(model(x), y)       # forward pass + loss
    loss.backward()                   # backpropagation
    opt.step()                        # parameter update
```

### When neural networks are the right tool

| Use neural networks | Prefer classical ML |
|---|---|
| images, audio, video, text, sequences | small/medium tabular data |
| very large datasets | few thousand rows |
| pretrained models available (transfer learning) | strict interpretability needs |
| complex outputs (sequences, boxes, generation) | quick, cheap baselines |

## [simple] A simple program to start with

A neural network is made of small calculations that are joined together.

```python
def neuron(inputs, weights):
    total = 0
    for value, weight in zip(inputs, weights):
        total = total + value * weight
    return max(0, total)              # negative becomes 0

inputs = [2, 3]
hidden1 = neuron(inputs, [1, 1])
hidden2 = neuron(inputs, [1, -1])
output = neuron([hidden1, hidden2], [2, 1])

print("Hidden layer:", hidden1, hidden2)
print("Output:", output)
```

```output
Hidden layer: 5 0
Output: 10
```

**What it does:** Each neuron multiplies its inputs by its weights and adds them. The results of the first layer become the inputs of the next one. Learning means finding good weights.

## [example] Worked example: counting parameters and one forward pass

A tiny network: 2 inputs → 3 hidden units (ReLU) → 1 output (sigmoid). Parameters: $2 \cdot 3 + 3 = 9$ in layer 1, $3 \cdot 1 + 1 = 4$ in layer 2 → **13**.

With $x = (1, 2)$, $W_1 = \begin{pmatrix}0.5 & -1 \\ 1 & 0.5 \\ -0.5 & 0.5\end{pmatrix}$, $b_1 = (0, 0, 0.5)$:

- $W_1 x + b_1 = (0.5 - 2,\; 1 + 1,\; -0.5 + 1 + 0.5) = (-1.5, 2, 1)$
- ReLU → $(0, 2, 1)$
- $W_2 = (1, -0.5, 2)$, $b_2 = -1$: $0 - 1 + 2 - 1 = 0$ → sigmoid(0) = **0.5**.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Worked example: forward pass by hand
x = np.array([1.0, 2.0])
W1 = np.array([[0.5, -1], [1, 0.5], [-0.5, 0.5]])
b1 = np.array([0, 0, 0.5])
W2 = np.array([1, -0.5, 2])
b2 = -1.0
h = np.maximum(0, W1 @ x + b1)
out = 1 / (1 + np.exp(-(W2 @ h + b2)))
print("hidden pre-activation:", W1 @ x + b1, "-> ReLU:", h, "-> output:", out)
print("parameters:", W1.size + b1.size + W2.size + 1)

# Without nonlinearity, two linear layers collapse into one
A, B = np.random.default_rng(0).normal(size=(2, 4, 4))
v = np.ones(4)
print("two linear layers == one:", np.allclose(B @ (A @ v), (B @ A) @ v))

# A 2-layer network trained from scratch with gradient descent on a nonlinear problem
X, y = make_moons(n_samples=1000, noise=0.2, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)
rng = np.random.default_rng(0)
H = 16
W1 = rng.normal(0, np.sqrt(2 / 2), (2, H))
b1 = np.zeros(H)
W2 = rng.normal(0, np.sqrt(1 / H), (H, 1))
b2 = np.zeros(1)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
lr = 0.5
for epoch in range(2001):
    # forward
    z1 = X_tr @ W1 + b1
    a1 = np.maximum(0, z1)
    p = sigmoid(a1 @ W2 + b2).ravel()
    loss = -np.mean(y_tr * np.log(p + 1e-9) + (1 - y_tr) * np.log(1 - p + 1e-9))
    # backward (chain rule)
    d_logit = (p - y_tr)[:, None] / len(y_tr)
    dW2 = a1.T @ d_logit
    db2 = d_logit.sum(axis=0)
    d_a1 = d_logit @ W2.T
    d_z1 = d_a1 * (z1 > 0)
    dW1 = X_tr.T @ d_z1
    db1 = d_z1.sum(axis=0)
    # update
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2
    if epoch % 500 == 0:
        print(f"epoch {epoch:4d}: training loss {loss:.3f}")

pred = sigmoid(np.maximum(0, X_te @ W1 + b1) @ W2 + b2).ravel() > 0.5
print(f"\nneural network (16 hidden ReLU units) test accuracy: {np.mean(pred == y_te):.3f}")
print(f"logistic regression (linear boundary) test accuracy: {LogisticRegression().fit(X_tr, y_tr).score(X_te, y_te):.3f}")
print("parameters in the network:", W1.size + b1.size + W2.size + b2.size)
```

## [mistakes] Common mistakes

- **Reaching for deep learning on small tabular datasets** where boosted trees are better and cheaper.
- **Training from scratch** when a pretrained model could be fine-tuned.
- **No validation monitoring** — networks overfit silently.
- **Wrong output/loss pairing** (e.g. softmax followed by a loss that applies softmax again).
- **Unscaled inputs**, bad learning rates, and forgetting to zero gradients in PyTorch.

## [summary] Key takeaways

- Neural networks stack layers of weighted sums and nonlinear activations; depth builds hierarchical features.
- Nonlinearity is essential — without it, any depth equals one linear layer.
- Training = forward pass, loss, backpropagation, optimizer step, repeated over mini-batches.
- They dominate perceptual and language data and scale with data and compute; classical ML often wins on small tabular problems.
