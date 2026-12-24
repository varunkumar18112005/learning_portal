---
slug: autoencoders
summary: Autoencoders learn to compress inputs into a small latent code and reconstruct them, discovering structure without labels. Learn the encoder–bottleneck–decoder design, the link to PCA, denoising and sparse autoencoders, variational autoencoders (reparameterisation, KL term, sampling), and practical uses for anomaly detection, representation learning and latent diffusion.
difficulty: intermediate
minutes: 45
prerequisites: [feedforward-networks, dimensionality-reduction, kl-divergence]
visualizations: [neural-network, pca]
next: gans
tags: [autoencoder, vae, variational autoencoder, latent space, denoising autoencoder, reconstruction error, anomaly detection, representation learning]
practice:
  - q: "A linear autoencoder with a 10-dimensional bottleneck is trained with MSE on centred data. What does it learn?"
    solution: "It learns the same subspace as PCA with 10 components: the optimal linear encoder/decoder span the top-10 principal directions (though the individual latent axes may be any rotation of them). Nonlinear activations are what let autoencoders go beyond PCA."
  - q: "How would you use an autoencoder to detect fraudulent transactions?"
    solution: "Train it on (mostly) normal transactions only, so it learns to reconstruct normal patterns. At inference, compute the reconstruction error per transaction; unusual ones reconstruct poorly. Set a threshold on validation data with known labels (e.g. at a target false-positive rate), monitor drift, and inspect which features have large errors for explanations."
  - q: "Why does a VAE need the reparameterisation trick?"
    solution: "The latent code is sampled, z ~ N(μ, σ²), and sampling is not differentiable with respect to μ and σ. Writing z = μ + σ ⊙ ε with ε ~ N(0, I) moves the randomness into ε, so gradients flow through μ and σ to the encoder, enabling training by backpropagation."
interview:
  - q: "What's the difference between an autoencoder and a variational autoencoder?"
    a: "A plain autoencoder maps each input to a single latent point and minimises reconstruction error; its latent space can be irregular, so decoding random points gives garbage — it's for compression/representation, not generation. A VAE encodes each input as a distribution q(z|x) = N(μ, σ²) and maximises the ELBO: reconstruction log-likelihood minus KL(q(z|x) || N(0, I)). The KL term organises the latent space to be continuous and close to a standard normal, so sampling z ~ N(0, I) and decoding produces new, plausible data. VAEs are generative models; their latent spaces also power latent diffusion (Stable Diffusion's VAE)."
  - q: "What prevents an autoencoder from simply learning the identity function?"
    a: "A constraint on the code: an undercomplete bottleneck (latent smaller than input), sparsity penalties on activations, noise added to inputs that must be removed (denoising AE), contractive penalties on the encoder's Jacobian, or the KL term in VAEs. Without such constraints, an overcomplete autoencoder can copy inputs and learn nothing useful."
quiz:
  - kind: mcq
    prompt: "An autoencoder is trained to minimise:"
    options: ["Classification error", "Reconstruction error between input and output", "Number of parameters", "KL to the labels"]
    answer: 1
    explanation: "No labels needed."
  - kind: mcq
    prompt: "A denoising autoencoder is trained with:"
    options: ["Clean inputs and noisy targets", "Corrupted inputs and clean targets", "Only noise", "Labels"]
    answer: 1
    explanation: "Forces it to learn robust structure."
  - kind: mcq
    prompt: "The VAE loss combines reconstruction with:"
    options: ["L1 on weights", "KL divergence between q(z|x) and the prior N(0, I)", "Adversarial loss", "Cross-entropy with labels"]
    answer: 1
    explanation: "The negative ELBO."
  - kind: numeric
    prompt: "KL(N(μ, σ²) || N(0, 1)) for μ = 1, σ = 1? (= ½(μ² + σ² − 1 − ln σ²))"
    answer: 0.5
    tolerance: 0.001
    explanation: "½(1 + 1 − 1 − 0)."
---

## [overview] What is an autoencoder?

An **autoencoder** has two parts trained together:

- **Encoder** $z = f_\phi(x)$: compresses the input to a low-dimensional **latent code**.
- **Decoder** $\hat{x} = g_\theta(z)$: reconstructs the input from the code.

Trained to minimise reconstruction loss $\lVert x - \hat{x} \rVert^2$ (or cross-entropy for binary data), with a **bottleneck** forcing it to keep only the most important information.

| Variant | Constraint / idea | Use |
|---|---|---|
| Undercomplete AE | small bottleneck | compression, features |
| Denoising AE | corrupt input, reconstruct clean | robust features, denoising |
| Sparse AE | sparsity penalty on code | interpretable features (sparse autoencoders for LLM interpretability) |
| Convolutional AE | conv encoder/decoder | images |
| **Variational AE** | probabilistic code + KL to prior | generation, smooth latent spaces |
| VQ-VAE | discrete codebook latents | tokenising images/audio for generative models |

## [why] Why this matters for AI engineers

- **Anomaly detection**: high reconstruction error flags unusual transactions, sensor readings, images.
- **Representation learning** from unlabelled data; compression; denoising.
- **Generative AI foundations**: VAEs encode images for **latent diffusion** (Stable Diffusion runs diffusion in a VAE's latent space); VQ-VAEs tokenise images/audio.
- **Interpretability**: sparse autoencoders extract features from LLM activations.

## [intuition] The intuition

Describe a face to a friend in only 10 words so they can sketch it. You'll pick the essentials — face shape, hair, glasses — and drop noise. The encoder learns which "10 words" to use, the decoder learns to sketch from them. A VAE additionally arranges the vocabulary so that any combination of words describes some plausible face, letting you invent new ones.

## [technical] How it works

### Link to PCA

A linear autoencoder with MSE learns the PCA subspace. Nonlinear encoders/decoders learn curved manifolds.

### Variational autoencoder

Encoder outputs $\mu(x), \log \sigma^2(x)$; sample $z = \mu + \sigma \odot \varepsilon$, $\varepsilon \sim \mathcal{N}(0, I)$ (**reparameterisation trick**). Minimise the negative ELBO:

$$\mathcal{L} = \underbrace{\mathbb{E}_{q(z|x)}\big[-\log p(x|z)\big]}_{\text{reconstruction}} + \beta\,\underbrace{\tfrac{1}{2}\sum_j \left(\mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2\right)}_{KL(q(z|x)\,\|\,\mathcal{N}(0, I))}$$

- Generation: sample $z \sim \mathcal{N}(0, I)$, decode.
- $\beta > 1$ (β-VAE) encourages disentangled factors; too-strong KL causes **posterior collapse** (latents ignored).
- VAE samples tend to be blurrier than GAN/diffusion samples.

### Anomaly detection recipe

1. Train on normal data (or mostly normal).
2. Score = reconstruction error (per feature for explanations).
3. Threshold on validation data; monitor drift.

```pysnippet
import torch
from torch import nn
class VAE(nn.Module):
    def __init__(self, d_in=784, d_z=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 256), nn.ReLU())
        self.mu = nn.Linear(256, d_z)
        self.logvar = nn.Linear(256, d_z)
        self.dec = nn.Sequential(nn.Linear(d_z, 256), nn.ReLU(), nn.Linear(256, d_in), nn.Sigmoid())
    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)          # reparameterisation
        x_hat = self.dec(z)
        recon = nn.functional.binary_cross_entropy(x_hat, x, reduction="sum")
        kl = -0.5 * torch.sum(1 + logvar - mu ** 2 - logvar.exp())
        return x_hat, (recon + kl) / len(x)
```

## [simple] A simple program to start with

An autoencoder makes data small and then tries to build it again.

```python
def encode(numbers):
    return [numbers[0], numbers[1] - numbers[0]]     # start and step

def decode(code):
    start, step = code
    return [start + step * i for i in range(5)]

original = [10, 12, 14, 16, 18]
code = encode(original)

print("Original:", original)
print("Small code:", code)
print("Built again:", decode(code))
```

```output
Original: [10, 12, 14, 16, 18]
Small code: [10, 2]
Built again: [10, 12, 14, 16, 18]
```

**What it does:** Five numbers become two, and we can still get all five back, because the data has a pattern. A real autoencoder learns by itself how to do this.

## [example] Worked example: KL term and reconstruction scoring

KL for one latent dimension with $\mu = 1, \sigma = 1$: $\tfrac{1}{2}(1 + 1 - 1 - 0) = 0.5$. With $\mu = 0, \sigma = 0.5$: $\tfrac{1}{2}(0 + 0.25 - 1 - \ln 0.25) = \tfrac{1}{2}(-0.75 + 1.386) = 0.318$. The KL is 0 only for $\mu = 0, \sigma = 1$ — the prior.

Anomaly scoring: a model's average reconstruction error on normal validation data is 0.020 with 99th percentile 0.045. A new transaction scores 0.31 → far beyond the threshold, flagged for review.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16.0
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

class Autoencoder:
    """64 -> 32 -> k -> 32 -> 64 with tanh hidden layers and sigmoid output, trained with Adam on MSE."""
    def __init__(self, k, seed=0):
        r = np.random.default_rng(seed)
        dims = [64, 32, k, 32, 64]
        self.W = [r.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0
    def forward(self, x):
        acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            acts.append(1 / (1 + np.exp(-z)) if i == len(self.W) - 1 else (z if i == 1 else np.tanh(z)))  # linear bottleneck
        return acts
    def step(self, x, lr=3e-3, noise=0.0):
        x_in = np.clip(x + noise * rng.normal(size=x.shape), 0, 1) if noise else x
        acts = self.forward(x_in)
        out = acts[-1]
        d = 2 * (out - x) / x.size * out * (1 - out)
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, acts[i].T @ d)
            gb.insert(0, d.sum(0))
            if i > 0:
                d = d @ self.W[i].T
                if i != 2:
                    d = d * (1 - acts[i] ** 2)                      # acts[2] is the linear bottleneck
        self.t += 1
        for j, (p, g) in enumerate(zip(self.W + self.b, gW + gb)):
            self.m[j] = 0.9 * self.m[j] + 0.1 * g
            self.v[j] = 0.999 * self.v[j] + 0.001 * g ** 2
            p -= lr * (self.m[j] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[j] / (1 - 0.999 ** self.t)) + 1e-8)
    def fit(self, X, epochs=150, noise=0.0):
        for _ in range(epochs):
            for idx in np.array_split(rng.permutation(len(X)), len(X) // 64):
                self.step(X[idx], noise=noise)
        return self
    def encode(self, x):
        return self.forward(x)[2]
    def error(self, x):
        return np.mean((self.forward(x)[-1] - x) ** 2, axis=1)

# Reconstruction error: autoencoder vs PCA at the same latent size
for k in [2, 8]:
    ae = Autoencoder(k).fit(X_tr)
    pca = PCA(k).fit(X_tr)
    pca_err = np.mean((pca.inverse_transform(pca.transform(X_te)) - X_te) ** 2)
    print(f"latent size {k}: autoencoder test MSE {ae.error(X_te).mean():.4f} | PCA test MSE {pca_err:.4f}")

# Anomaly detection: train only on digits 0-8, then score digit 9 and random noise
normal = y_tr != 9
ae = Autoencoder(8).fit(X_tr[normal])
threshold = np.percentile(ae.error(X_tr[normal]), 99)
for name, data in [("normal test digits (0-8)", X_te[y_te != 9]), ("unseen digit 9", X_te[y_te == 9]),
                   ("random noise images", rng.random((100, 64)))]:
    err = ae.error(data)
    print(f"{name:26s}: mean error {err.mean():.4f}, flagged above 99th-percentile threshold: {np.mean(err > threshold):.0%}")
print("(normal test digits are flagged more than 1% because training errors are optimistic - set thresholds on held-out data)")

# Denoising: train with corrupted inputs and clean targets
noisy = np.clip(X_te + 0.3 * rng.normal(size=X_te.shape), 0, 1)
plain, denoise = Autoencoder(16).fit(X_tr), Autoencoder(16).fit(X_tr, noise=0.3)
print(f"\nnoisy input vs clean: MSE {np.mean((noisy - X_te) ** 2):.4f}")
for name, model in [("plain AE", plain), ("denoising AE", denoise)]:
    print(f"{name:13s} output vs clean: MSE {np.mean((model.forward(noisy)[-1] - X_te) ** 2):.4f}")
print("the plain AE never saw noise and makes noisy inputs worse; the denoising AE learned to remove it")

# VAE KL term (worked example)
kl = lambda mu, s: 0.5 * (mu ** 2 + s ** 2 - 1 - np.log(s ** 2))
print(f"\nKL(N(1,1)||N(0,1)) = {kl(1, 1):.3f}, KL(N(0,0.5^2)||N(0,1)) = {kl(0, 0.5):.3f}, KL(prior||prior) = {kl(0, 1):.3f}")
```

## [mistakes] Common mistakes

- **Overcomplete AE without constraints** → learns identity.
- **Training an anomaly detector on contaminated data** with many anomalies (they get reconstructed well).
- **Thresholds chosen without labelled validation** or monitoring.
- **Expecting plain autoencoders to generate** realistic samples from random latents.
- **VAE posterior collapse** with powerful decoders; use KL annealing or β tuning.
- **Unscaled inputs** with sigmoid outputs.

## [summary] Key takeaways

- Autoencoders = encoder → bottleneck → decoder, trained to reconstruct their input without labels.
- Linear AEs ≈ PCA; nonlinear AEs learn curved manifolds; denoising/sparse variants learn robust features.
- Reconstruction error is a practical anomaly score when trained on normal data.
- VAEs learn a probabilistic, regularised latent space (ELBO = reconstruction + KL) enabling generation and latent diffusion.
