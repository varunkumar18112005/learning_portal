---
slug: gans
summary: Generative adversarial networks train a generator to produce realistic samples by competing against a discriminator that tries to tell real from fake. Learn the minimax objective, the training loop, the non-saturating generator loss, failure modes (mode collapse, instability, vanishing gradients), stabilisation tricks (Wasserstein loss, gradient penalty, spectral norm), key architectures (DCGAN, StyleGAN, conditional GANs, CycleGAN), evaluation with FID, and how GANs compare with diffusion models.
difficulty: advanced
minutes: 45
prerequisites: [feedforward-networks, cross-entropy, autoencoders]
visualizations: [neural-network]
next: transformers
tags: [gan, generative adversarial network, generator, discriminator, mode collapse, wgan, stylegan, fid, generative models]
practice:
  - q: "At the theoretical optimum of the original GAN game, what does the discriminator output and why?"
    solution: "For a fixed generator the optimal discriminator is D*(x) = p_data(x) / (p_data(x) + p_g(x)). At the global optimum the generator matches the data distribution (p_g = p_data), so D*(x) = 1/2 everywhere — it cannot tell real from fake. The value of the game is then −log 4."
  - q: "Your GAN produces sharp images, but they all look nearly identical regardless of the noise input. What is happening and what could you try?"
    solution: "Mode collapse: the generator found a few outputs that fool the discriminator and maps many z values to them. Remedies: Wasserstein loss with gradient penalty (WGAN-GP), spectral normalisation in the discriminator, minibatch discrimination/minibatch standard deviation features, unrolled GANs, lower learning rates or two-timescale updates (TTUR), more discriminator capacity, data augmentation (DiffAugment/ADA), and checking diversity metrics such as recall or FID."
  - q: "Why is the non-saturating loss −log D(G(z)) preferred over minimising log(1 − D(G(z))) for the generator?"
    solution: "Early in training the discriminator easily rejects fakes, so D(G(z)) ≈ 0 and log(1 − D(G(z))) is flat — its gradient vanishes, and the generator barely learns. −log D(G(z)) has the same fixed point but strong gradients when D(G(z)) is small, giving the generator a useful learning signal early on."
interview:
  - q: "Explain how GANs are trained."
    a: "Two networks play a minimax game. The discriminator D(x) outputs the probability that x is real; it's trained with binary cross-entropy to output 1 for real data and 0 for generated samples G(z), z ~ noise. The generator is trained to make D classify its samples as real, typically with the non-saturating loss −log D(G(z)), with gradients flowing through D into G. Updates alternate (often 1:1, or several D steps per G step for WGAN). At equilibrium p_g = p_data. In practice training is unstable, so practitioners use architectural conventions (DCGAN), spectral norm, Wasserstein/hinge losses, gradient penalties, Adam with β1 = 0.5, and monitor FID and samples."
  - q: "Why have diffusion models largely replaced GANs for image generation?"
    a: "Diffusion models train with a simple, stable regression objective (predict the noise), don't suffer from mode collapse, cover the data distribution better (higher diversity/recall), scale well with model size and data, and support flexible conditioning (text guidance, inpainting). GANs remain attractive for fast single-step generation (real-time, super-resolution, video, some image-to-image tasks), and adversarial losses are still used to sharpen or distil diffusion models into few-step generators."
quiz:
  - kind: mcq
    prompt: "The discriminator in a GAN is trained to:"
    options: ["Generate images", "Distinguish real samples from generated ones", "Encode images to latents", "Minimise reconstruction error"]
    answer: 1
    explanation: "A binary classifier real vs fake."
  - kind: mcq
    prompt: "Mode collapse means:"
    options: ["The discriminator stops learning", "The generator produces limited variety, covering few modes of the data", "Training is too slow", "Loss becomes NaN"]
    answer: 1
    explanation: "Diversity failure."
  - kind: numeric
    prompt: "At the GAN optimum, the discriminator outputs:"
    answer: 0.5
    tolerance: 0
    explanation: "It cannot distinguish p_g from p_data."
  - kind: mcq
    prompt: "FID compares:"
    options: ["Pixel MSE between images", "Statistics of Inception features of real vs generated images", "Discriminator accuracy", "Training loss curves"]
    answer: 1
    explanation: "Lower is better."
---

## [overview] What is a GAN?

A **generative adversarial network** (Goodfellow et al., 2014) consists of:

- **Generator** $G(z)$: maps random noise $z \sim \mathcal{N}(0, I)$ to a sample (e.g. an image).
- **Discriminator** $D(x)$: outputs the probability that $x$ is real.

They play a minimax game:

$$\min_G \max_D \; \mathbb{E}_{x \sim p_{data}}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))]$$

The discriminator gets better at spotting fakes; the generator gets better at fooling it. At equilibrium the generator's distribution equals the data distribution and $D = \tfrac{1}{2}$.

| Architecture | Idea |
|---|---|
| DCGAN | convolutional G/D with batch norm, strided convs |
| Conditional GAN | condition on labels/text: $G(z, y)$, $D(x, y)$ |
| Pix2Pix / CycleGAN | image-to-image translation (paired / unpaired) |
| WGAN / WGAN-GP | Wasserstein distance critic, gradient penalty — more stable |
| StyleGAN 1–3 | style-based generator, photoreal faces, controllable latents |
| SRGAN / ESRGAN | super-resolution |

## [why] Why this matters for AI engineers

- GANs pioneered realistic image synthesis and remain used for **super-resolution, image-to-image translation, real-time generation, data augmentation and synthetic data**.
- **Adversarial losses** appear inside modern systems: VAE/diffusion decoders (Stable Diffusion's autoencoder uses one), fast distilled diffusion samplers, speech vocoders (HiFi-GAN).
- GAN training teaches lessons about **unstable two-player optimisation** and evaluating generative models (FID, precision/recall).
- Deepfake detection and synthetic-media policy require understanding how they work.

## [intuition] The intuition

A counterfeiter (generator) and a detective (discriminator). The counterfeiter prints fake banknotes; the detective learns to spot them; the counterfeiter studies what gave the fakes away and improves. Neither ever sees a rulebook for "real banknote" — the competition alone drives the fakes towards indistinguishable from real. If the counterfeiter discovers one design that always fools the detective, they might print only that one: mode collapse.

## [technical] How it works

### Training loop

For each iteration:

1. Sample real batch $x$ and noise $z$; update $D$ to maximise $\log D(x) + \log(1 - D(G(z)))$.
2. Sample new noise; update $G$ with the **non-saturating loss** $-\log D(G(z))$ (strong gradients when fakes are easily detected).

Optimiser: Adam with $\beta_1 = 0.5$, learning rates ≈ 1e−4 to 2e−4.

### Failure modes

- **Mode collapse**: limited diversity.
- **Oscillation / non-convergence**: losses don't settle; quality fluctuates.
- **Vanishing generator gradients** when D becomes too strong.
- GAN losses are **not good progress indicators** — monitor samples and FID.

### Stabilisation

| Technique | Effect |
|---|---|
| Wasserstein loss + gradient penalty | smooth critic, meaningful loss |
| Spectral normalisation | Lipschitz-constrained discriminator |
| Hinge loss | stable, used in BigGAN/SAGAN |
| Two time-scale update rule | different learning rates for D and G |
| Minibatch std features | discourage mode collapse |
| Adaptive augmentation (ADA) | train with limited data |
| EMA of generator weights | smoother, better samples |

### Evaluation

- **FID** (Fréchet Inception Distance): distance between Gaussian fits of Inception features of real vs generated images — lower is better.
- **Precision / recall** for quality vs diversity; Inception Score (older); human evaluation.

### GANs vs VAEs vs diffusion

| | GAN | VAE | Diffusion |
|---|---|---|---|
| sample quality | sharp | blurrier | excellent |
| diversity | risk of mode collapse | good | excellent |
| training | unstable | stable | stable |
| sampling speed | one step | one step | many steps (distillable) |
| likelihood | no | lower bound | bound/estimate |

```pysnippet
import torch
from torch import nn
G = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 784), nn.Tanh())
D = nn.Sequential(nn.Linear(784, 256), nn.LeakyReLU(0.2), nn.Linear(256, 1))
opt_g = torch.optim.Adam(G.parameters(), 2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(D.parameters(), 2e-4, betas=(0.5, 0.999))
bce = nn.BCEWithLogitsLoss()
for real in loader:                                   # real: (batch, 784) scaled to [-1, 1]
    z = torch.randn(len(real), 64)
    fake = G(z)
    loss_d = bce(D(real), torch.ones(len(real), 1)) + bce(D(fake.detach()), torch.zeros(len(real), 1))
    opt_d.zero_grad()
    loss_d.backward()
    opt_d.step()
    loss_g = bce(D(fake), torch.ones(len(real), 1))   # non-saturating generator loss
    opt_g.zero_grad()
    loss_g.backward()
    opt_g.step()
```

## [simple] A simple program to start with

A GAN has two players: one makes fakes, and the other tries to catch them.

```python
real_average = 100
fake = 20

for round_number in range(1, 6):
    difference = real_average - fake       # the detective sees this
    fake = fake + difference * 0.5         # the forger improves
    print("Round", round_number, "fake looks like", fake)
```

```output
Round 1 fake looks like 60.0
Round 2 fake looks like 80.0
Round 3 fake looks like 90.0
Round 4 fake looks like 95.0
Round 5 fake looks like 97.5
```

**What it does:** The detective shows how the fake is different from the real thing, and the forger corrects it. After some rounds, the fake is almost the same as the real one. In a real GAN, both are neural networks.

## [example] Worked example: losses at a training step

The discriminator outputs $D(x) = 0.8$ on a real sample and $D(G(z)) = 0.3$ on a fake.

- Discriminator loss: $-\log 0.8 - \log(1 - 0.3) = 0.223 + 0.357 = 0.580$.
- Generator non-saturating loss: $-\log 0.3 = 1.204$. (Saturating version: $\log(1 - 0.3) = -0.357$ — its gradient w.r.t. the logit is only $-D = -0.3$, vs $-(1 - D) = -0.7$ for the non-saturating loss.)

At equilibrium both outputs are 0.5: discriminator loss $2 \ln 2 = 1.386$, generator loss $\ln 2 = 0.693$.

## [python_full] Full program (longer)

```python
import numpy as np

rng = np.random.default_rng(0)
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))

# Worked example
print(f"D loss = {-np.log(0.8) - np.log(0.7):.3f}, G loss = {-np.log(0.3):.3f}, at equilibrium D = {2 * np.log(2):.3f}, G = {np.log(2):.3f}")

class MLP:
    """Leaky-ReLU MLP with manual backprop and Adam (beta1 = 0.5, as is common for GANs)."""
    def __init__(self, dims, seed):
        r = np.random.default_rng(seed)
        self.W = [r.normal(0, np.sqrt(1 / a), (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.b = [np.zeros(b) for b in dims[1:]]
        self.params = self.W + self.b
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0
    def forward(self, x):
        self.acts = [x]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.acts[-1] @ W + b
            self.acts.append(z if i == len(self.W) - 1 else np.where(z > 0, z, 0.2 * z))
        return self.acts[-1]
    def backward(self, d):                       # returns gradient w.r.t. the input
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, self.acts[i].T @ d)
            gb.insert(0, d.sum(0))
            d = d @ self.W[i].T
            if i > 0:
                d = d * np.where(self.acts[i] > 0, 1, 0.2)
        self.grads = gW + gb
        return d
    def adam_step(self, lr=2e-3):
        self.t += 1
        for j, (p, g) in enumerate(zip(self.params, self.grads)):
            self.m[j] = 0.5 * self.m[j] + 0.5 * g
            self.v[j] = 0.999 * self.v[j] + 0.001 * g ** 2
            p -= lr * (self.m[j] / (1 - 0.5 ** self.t)) / (np.sqrt(self.v[j] / (1 - 0.999 ** self.t)) + 1e-8)

def real_data(n):                                # target: a two-mode mixture at -2 and +3
    mode = rng.random(n) < 0.5
    return np.where(mode, rng.normal(-2, 0.5, n), rng.normal(3, 0.5, n))[:, None]

def describe(s):
    left, right = s[s < 0.5], s[s >= 0.5]
    return f"share in right mode {len(right) / len(s):.2f}, mode means {left.mean():.2f} / {right.mean():.2f}, overall std {s.std():.2f}"

G, D = MLP([4, 32, 32, 1], seed=1), MLP([1, 32, 32, 1], seed=2)
print("real data:", describe(real_data(5000).ravel()))
print("untrained generator:", f"mean {G.forward(rng.normal(size=(5000, 4))).mean():.2f}, std {G.forward(rng.normal(size=(5000, 4))).std():.2f}")
for step in range(1, 4001):
    # 1) discriminator: real -> 1, fake -> 0 (gradient of BCE w.r.t. the logit is p - label)
    x_real = real_data(128)
    x_fake = G.forward(rng.normal(size=(128, 4)))
    D.forward(x_real)
    D.backward((sig(D.acts[-1]) - 1) / 256)
    grads_real = D.grads
    D.forward(x_fake)
    D.backward(sig(D.acts[-1]) / 256)
    D.grads = [a + b for a, b in zip(grads_real, D.grads)]
    D.adam_step()
    # 2) generator: non-saturating loss -log D(G(z)); gradient flows through D into G
    x_fake = G.forward(rng.normal(size=(128, 4)))
    d_x = D.backward((sig(D.forward(x_fake)) - 1) / 128)
    G.backward(d_x)
    G.adam_step()
    if step % 1000 == 0:
        samples = G.forward(rng.normal(size=(5000, 4))).ravel()
        print(f"step {step}: {describe(samples)} | D(real) avg {sig(D.forward(real_data(2000))).mean():.2f}")

samples = G.forward(rng.normal(size=(20000, 4))).ravel()
hist_real, edges = np.histogram(real_data(20000).ravel(), bins=12, range=(-4, 5))
hist_fake, _ = np.histogram(samples, bins=edges)
print("\n   bin  real                     generated")
for lo, a, b in zip(edges[:-1], hist_real, hist_fake):
    print(f"{lo:6.2f}  {'#' * (a // 400):24s} {'#' * (b // 400)}")
print("both modes are covered (no mode collapse) and D(real) is near 0.5, but the shapes are not exact and")
print("the mode means drift between checkpoints - typical GAN oscillation; judge samples, not the losses")
```

## [mistakes] Common mistakes

- **Reading GAN losses as quality metrics** — monitor samples and FID.
- **Discriminator too strong or too weak**; unbalanced learning rates.
- **Ignoring mode collapse** because individual samples look good.
- **Batch norm pitfalls** (mixing real and fake in BN statistics); not using EMA weights for evaluation.
- **Using GANs when diffusion would be simpler and more diverse** for high-quality generation.
- **Ethics**: generating realistic people/media without consent, watermarking or disclosure.

## [summary] Key takeaways

- A GAN trains a generator against a discriminator in a minimax game; at equilibrium $p_g = p_{data}$ and $D = 0.5$.
- Use the non-saturating generator loss; Adam with β1 = 0.5.
- Training is unstable (mode collapse, oscillation); WGAN-GP, spectral norm, hinge loss and augmentation help.
- Evaluate with FID/precision-recall; diffusion models now dominate image generation, but adversarial losses remain widely used.
