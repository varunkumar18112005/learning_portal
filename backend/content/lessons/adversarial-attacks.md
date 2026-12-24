---
slug: adversarial-attacks
summary: Adversarial attacks craft inputs or training data that make models misbehave, such as tiny pixel changes that flip a classifier, poisoned samples that plant backdoors, or queries that steal a model. Learn the threat models (white-box versus black-box; evasion, poisoning, extraction and inference attacks), gradient attacks (FGSM, PGD) under Lp budgets, black-box and transfer attacks, physical and text attacks, backdoors, membership inference, and defences (adversarial training, input preprocessing pitfalls, certified robustness via randomised smoothing, detection, rate limiting). Evaluation pitfalls such as gradient masking are also covered. FGSM and PGD attacks, adversarial training, a backdoor and membership inference are implemented on real models.
difficulty: advanced
minutes: 50
prerequisites: [ai-security, logistic-regression, gradient-descent]
visualizations: [gradient-descent]
next: privacy-preserving-ml
tags: [adversarial examples, fgsm, pgd, adversarial training, evasion attacks, data poisoning, backdoor, membership inference, model extraction, robustness, randomized smoothing, gradient masking]
practice:
  - q: "Explain FGSM in one equation, and why it works on linear-ish models."
    solution: "x_adv = x + ε·sign(∇ₓ L(f(x), y)). Each input dimension moves by ε in the direction that increases the loss. For a linear score wᵀx, this changes the score by ε·‖w‖₁, which grows with dimensionality. Many tiny per-pixel changes add up to a large change in output. Deep nets behave locally linearly enough for this to work."
  - q: "Why is 'our defence makes gradients useless, so PGD fails' not convincing evidence of robustness?"
    solution: "That is gradient masking or obfuscation: the defence breaks the attack's gradient signal without making the model robust. Adaptive attacks (BPDA, which approximates the gradients of non-differentiable steps, Expectation over Transformation for randomness, transfer attacks from surrogate models, black-box query attacks) typically still succeed. Robustness claims need adaptive attacks, standard benchmarks (AutoAttack) or certified guarantees."
interview:
  - q: "How would you assess and improve the robustness of a deployed image classifier used for content moderation?"
    a: "Define the threat model: attackers who upload images to evade moderation, with black-box query access and possibly physical edits (overlays, crops, filters). Evaluate: robustness to common corruptions and realistic transformations (JPEG, resizing, overlays, colour shifts); black-box transfer attacks from surrogate models; query-based attacks within rate limits; and white-box PGD and AutoAttack on an internal copy for worst-case insight. Improve: adversarial and augmentation training (PGD-AT, strong augmentations), ensembles and diverse models, multi-modal signals (text, metadata, user history), rate limiting and query monitoring to hamper black-box attacks, hashing for known bad content, and human review for borderline cases. Track robust accuracy at chosen budgets as a release metric, and red-team regularly, since attackers adapt."
quiz:
  - kind: mcq
    prompt: "PGD differs from FGSM by:"
    options: ["Using no gradients", "Taking multiple small gradient steps with projection back into the ε-ball", "Training the model", "Only working on text"]
    answer: 1
    explanation: "Iterative, stronger attack."
  - kind: mcq
    prompt: "A backdoor attack:"
    options: ["Slows inference", "Poisons training so a specific trigger causes a chosen output while clean accuracy stays high", "Steals the model", "Deletes data"]
    answer: 1
    explanation: "Hard to detect by accuracy."
  - kind: mcq
    prompt: "Membership inference attacks try to determine:"
    options: ["Model architecture", "Whether a specific record was in the training data", "GPU type", "Learning rate"]
    answer: 1
    explanation: "Privacy leak; mitigated by DP and regularisation."
---

## [overview] Attack taxonomy

| Attack | Phase | Goal | Example |
|---|---|---|---|
| **Evasion** (adversarial examples) | inference | wrong prediction on crafted input | stop sign stickers, perturbed images, typo-squatted words |
| **Poisoning / backdoor** | training | degrade or implant trigger behaviour | mislabeled samples, trigger patch → target class |
| **Model extraction** | inference | clone functionality via queries | train a copy on API outputs |
| **Membership / attribute inference** | inference | learn about training data | was patient X in the dataset? |
| **Model inversion** | inference | reconstruct training inputs | recover faces from a face classifier |

Threat model: attacker knowledge (white-box gradients vs black-box queries vs transfer), capability (Lp budget ε, physical changes, number of queries), goal (untargeted vs targeted).

## [why] Why this matters for AI engineers

- Security-relevant models (fraud, malware, moderation, biometrics, autonomous systems) face motivated adversaries.
- Adversarial thinking reveals brittleness that average-case metrics hide.
- Privacy attacks (membership inference) matter for compliance with personal data.

## [intuition] The intuition

A model's decision boundary can pass surprisingly close to every input in high dimensions. Adversarial attacks find the shortest path across it: thousands of imperceptible nudges, each aligned with what the model is sensitive to, add up to a different answer. Humans don't notice because they rely on different features.

## [technical] How it works

- **FGSM**: $x' = x + \epsilon\,\text{sign}(\nabla_x L)$.
- **PGD**: repeat $x' \leftarrow \Pi_{B_\epsilon(x)}(x' + \alpha\,\text{sign}(\nabla_x L))$ with random start; the standard strong first-order attack.
- **Black-box**: transfer from surrogate models; score-based (NES, SPSA) or decision-based (boundary attack) query attacks.
- **Adversarial training**: $\min_\theta \mathbb{E}\,[\max_{\|\delta\| \le \epsilon} L(f_\theta(x + \delta), y)]$ — train on PGD examples; trades clean accuracy for robustness.
- **Certified robustness**: randomised smoothing gives provable L2 radii; interval bound propagation.
- **Evaluation**: adaptive attacks, AutoAttack; beware gradient masking.

```pysnippet
import torch
def pgd(model, x, y, eps=8/255, alpha=2/255, steps=10):
    x_adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1).detach()
    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(model(x_adv), y)
        grad, = torch.autograd.grad(loss, x_adv)
        x_adv = (x_adv.detach() + alpha * grad.sign()).clamp(x - eps, x + eps).clamp(0, 1)
    return x_adv
# robustness benchmark: autoattack.AutoAttack(model, norm="Linf", eps=8/255).run_standard_evaluation(x, y)
```

## [simple] A simple program to start with

A tiny change that a person does not notice can fool a model.

```python
def model(pixels):
    score = 2 * pixels[0] - 3 * pixels[1] + 1 * pixels[2]
    return "cat" if score > 0 else "dog"

picture = [0.50, 0.30, 0.10]
changed = [0.45, 0.35, 0.05]          # each pixel moved by only 0.05

print("Original:", model(picture))
print("Changed:", model(changed))
```

```output
Original: cat
Changed: dog
```

**What it does:** Each pixel moved in the direction that hurts the model the most. The picture looks the same to us, but the answer changed.

## [example] Worked example: FGSM on a linear model

w = [2, −3, 1], x = [0.5, 0.2, 0.4], b = −0.5 → score = 1.0 − 0.6 + 0.4 − 0.5 = 0.3 (class 1). To push toward class 0, move each feature by ε = 0.1 against sign(w): Δscore = −ε‖w‖₁ = −0.6 → score −0.3 → class flips with a change of only 0.1 per feature.

## [python_full] Full program (longer)

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
def train(Xs, ys, epochs=300, lr=0.5, adv_eps=0.0, W=None):
    W = np.zeros((64, 10)) if W is None else W.copy()
    b = np.zeros(10)
    Y = np.eye(10)[ys]
    for _ in range(epochs):
        Xb = pgd(W, b, Xs, ys, adv_eps, steps=3) if adv_eps else Xs        # adversarial training: fit on attacked inputs
        P = softmax(Xb @ W + b)
        G = (P - Y) / len(Xb)
        W -= lr * Xb.T @ G
        b -= lr * G.sum(0)
    return W, b
def input_grad(W, b, Xs, ys):
    return (softmax(Xs @ W + b) - np.eye(10)[ys]) @ W.T            # dLoss/dx for softmax regression
def fgsm(W, b, Xs, ys, eps):
    return np.clip(Xs + eps * np.sign(input_grad(W, b, Xs, ys)), 0, 1)
def pgd(W, b, Xs, ys, eps, steps=10, alpha=None):
    alpha = alpha or eps / 4
    Xa = np.clip(Xs + rng.uniform(-eps, eps, Xs.shape), 0, 1)
    for _ in range(steps):
        Xa = np.clip(np.clip(Xa + alpha * np.sign(input_grad(W, b, Xa, ys)), Xs - eps, Xs + eps), 0, 1)
    return Xa
acc = lambda W, b, Xs, ys: float(np.mean((Xs @ W + b).argmax(1) == ys))

W, b = train(Xtr, ytr)
print("worked example: score", round(float(np.dot([2, -3, 1], [0.5, 0.2, 0.4]) - 0.5), 2), "->",
      round(float(np.dot([2, -3, 1], np.array([0.5, 0.2, 0.4]) - 0.1 * np.sign([2, -3, 1])) - 0.5), 2))
print(f"\n{'eps (pixel scale 0-1)':>22s} {'clean':>6s} {'FGSM':>6s} {'PGD-10':>7s}")
for eps in (0.05, 0.1, 0.2):
    print(f"{eps:22.2f} {acc(W, b, Xte, yte):6.3f} {acc(W, b, fgsm(W, b, Xte, yte, eps), yte):6.3f} {acc(W, b, pgd(W, b, Xte, yte, eps), yte):7.3f}")

Wr, br = train(Xtr, ytr, epochs=150, adv_eps=0.1, W=W)
print(f"\nadversarially trained (eps 0.1): clean {acc(Wr, br, Xte, yte):.3f}, PGD-10 @0.1 {acc(Wr, br, pgd(Wr, br, Xte, yte, 0.1), yte):.3f} "
      f"(standard model: {acc(W, b, pgd(W, b, Xte, yte, 0.1), yte):.3f})")

print("a linear model has little capacity to become robust, so the gain is modest; deep nets gain more but lose more clean accuracy")

# Random noise of the same size barely matters - adversarial direction is what counts
noise = np.clip(Xte + 0.1 * rng.choice([-1, 1], Xte.shape), 0, 1)
print(f"random +/-0.1 noise: accuracy {acc(W, b, noise, yte):.3f}  vs FGSM @0.1 {acc(W, b, fgsm(W, b, Xte, yte, 0.1), yte):.3f}")

# Backdoor poisoning: 3% of training images get a corner trigger and label 0
def add_trigger(A):
    A = A.copy().reshape(-1, 8, 8)
    A[:, 6:8, 6:8] = 1.0
    return A.reshape(-1, 64)
k = int(0.03 * len(Xtr))
idx = rng.choice(len(Xtr), k, replace=False)
Xp, yp = Xtr.copy(), ytr.copy()
Xp[idx] = add_trigger(Xtr[idx])
yp[idx] = 0
Wb, bb = train(Xp, yp)
nonzero = yte != 0
print(f"\nbackdoored model: clean accuracy {acc(Wb, bb, Xte, yte):.3f}; with trigger, non-zero digits classified as 0: "
      f"{np.mean((add_trigger(Xte[nonzero]) @ Wb + bb).argmax(1) == 0):.1%} (clean model: {np.mean((add_trigger(Xte[nonzero]) @ W + b).argmax(1) == 0):.1%})")

# Membership inference: an overfit model is more confident on training members
small = rng.choice(len(Xtr), 150, replace=False)
Wm, bm = train(Xtr[small], ytr[small], epochs=2000, lr=1.0)
conf = lambda A, ys: softmax(A @ Wm + bm)[np.arange(len(ys)), ys]
members, non = conf(Xtr[small], ytr[small]), conf(Xte[:150], yte[:150])
thr = np.median(np.r_[members, non])
attack_acc = (np.mean(members > thr) + np.mean(non <= thr)) / 2
print(f"membership inference (confidence threshold) accuracy: {attack_acc:.2f} (0.50 = no leakage)")
print("a small, simple model leaks little; large overfit models (and LLMs that memorise) leak much more")
```

## [mistakes] Common mistakes

- **Evaluating robustness with weak or non-adaptive attacks** (gradient masking).
- **Confusing random-noise robustness with adversarial robustness.**
- **Ignoring the threat model** (budgets that don't reflect real attackers).
- **Training on scraped/unvetted data** without poisoning safeguards.
- **Returning full probability vectors** from public APIs (helps extraction/inference) when labels would do.
- **Assuming robustness transfers** across perturbation types (L∞ vs L2 vs physical).

## [summary] Key takeaways

- Attacks span evasion (FGSM/PGD, transfer, query), poisoning/backdoors, extraction and privacy inference.
- Adversarial directions are far more damaging than random noise of the same size.
- Adversarial training improves robustness at some clean-accuracy cost; certified methods give guarantees.
- Evaluate with strong adaptive attacks under a realistic threat model; combine with system-level controls.
