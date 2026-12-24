---
slug: ml-types
summary: Machine learning comes in several flavours defined by the feedback available — supervised (labelled examples), unsupervised (structure without labels), semi-supervised and self-supervised (few or automatic labels), and reinforcement learning (rewards from actions). Learn what each solves, the main algorithms, and how modern LLMs combine them.
difficulty: beginner
minutes: 35
prerequisites: [what-is-ml]
visualizations: [kmeans, logistic-regression]
next: reinforcement-learning
tags: [supervised learning, unsupervised learning, semi-supervised learning, self-supervised learning, reinforcement learning, classification, regression, clustering]
practice:
  - q: "Name the learning type for each: (a) predicting house prices from past sales, (b) grouping customers into segments without predefined labels, (c) training an LLM to predict the next token on web text, (d) a robot learning to walk by trial and error, (e) a classifier trained on 500 labelled and 100,000 unlabelled images."
    solution: "(a) supervised regression, (b) unsupervised clustering, (c) self-supervised learning, (d) reinforcement learning, (e) semi-supervised learning."
  - q: "You have 1 million support tickets but only 2,000 labelled with categories. Outline a semi-supervised approach."
    solution: "Train an initial classifier on the 2,000 labels (ideally on top of pretrained text embeddings). Predict the unlabelled tickets; add high-confidence predictions as pseudo-labels and retrain (self-training), checking on a held-out labelled set that quality improves. Alternatives: label propagation over an embedding similarity graph, or active learning to choose the most informative tickets for human labelling."
  - q: "Classification or regression? (a) number of days until a customer churns, (b) whether a transaction is fraud, (c) star rating 1–5, (d) next month's revenue."
    solution: "(a) regression (or survival analysis), (b) binary classification, (c) ordinal — can be framed as multi-class classification or regression, (d) regression (time-series forecasting)."
interview:
  - q: "What is self-supervised learning and why is it so important now?"
    a: "Self-supervised learning creates supervision signals automatically from the data itself — predicting the next token, masked words, missing image patches, or matching two augmented views of the same image (contrastive learning). It needs no human labels, so models can train on enormous unlabelled datasets and learn general representations. This is how LLMs, BERT, CLIP and modern vision foundation models are pretrained; they're then adapted with small amounts of labelled data (fine-tuning) or prompting."
  - q: "How is an LLM like ChatGPT or Claude trained in terms of learning types?"
    a: "Pretraining is self-supervised next-token prediction on huge text corpora. Then supervised fine-tuning (instruction tuning) on human-written demonstrations teaches it to follow instructions. Finally, reinforcement learning from human (or AI) feedback — a reward model learned from preference comparisons, then policy optimisation (PPO, DPO-style methods) — aligns behaviour with preferences such as helpfulness and harmlessness. So a single model combines self-supervised, supervised and reinforcement learning."
quiz:
  - kind: mcq
    prompt: "Clustering is an example of:"
    options: ["Supervised learning", "Unsupervised learning", "Reinforcement learning", "Regression"]
    answer: 1
    explanation: "No labels; find structure."
  - kind: mcq
    prompt: "Predicting a continuous value is:"
    options: ["Classification", "Regression", "Clustering", "Dimensionality reduction"]
    answer: 1
    explanation: "Classification predicts discrete classes."
  - kind: mcq
    prompt: "Reinforcement learning learns from:"
    options: ["Labelled input–output pairs", "Rewards received after actions in an environment", "Clusters", "Only unlabelled data with no feedback"]
    answer: 1
    explanation: "Trial and error with delayed feedback."
  - kind: mcq
    prompt: "Next-token prediction used to pretrain LLMs is:"
    options: ["Supervised with human labels", "Self-supervised", "Unsupervised clustering", "Reinforcement learning"]
    answer: 1
    explanation: "The 'label' is the next token in the text itself."
  - kind: mcq
    prompt: "Pseudo-labelling is a technique from:"
    options: ["Reinforcement learning", "Semi-supervised learning", "Dimensionality reduction", "Feature scaling"]
    answer: 1
    explanation: "Use confident predictions on unlabelled data as extra labels."
---

## [overview] Types of machine learning

ML types differ in **what feedback the learner gets**:

| Type | Data | Goal | Typical tasks | Algorithms |
|---|---|---|---|---|
| **Supervised** | inputs with labels $(x, y)$ | learn $x \to y$ | classification, regression, ranking | linear/logistic regression, trees, gradient boosting, SVM, k-NN, neural nets |
| **Unsupervised** | inputs only $x$ | find structure | clustering, dimensionality reduction, density estimation, anomaly detection | k-means, DBSCAN, GMM, PCA, UMAP, autoencoders |
| **Semi-supervised** | few labels + many unlabelled | use unlabelled data to learn better | classification with scarce labels | self-training/pseudo-labels, label propagation, consistency regularisation |
| **Self-supervised** | unlabelled, labels derived from data | learn general representations | pretraining LLMs, vision and speech models | next-token prediction, masked modelling, contrastive learning |
| **Reinforcement** | interaction: states, actions, rewards | learn a policy maximising reward | games, robotics, recommendations, RLHF | Q-learning, policy gradients, PPO, bandits |

### Supervised sub-types

- **Classification**: discrete labels — binary (fraud / not fraud), multi-class (one of 10 digits), multi-label (several tags at once).
- **Regression**: continuous values (price, demand, time).
- **Ranking**, **structured prediction** (sequences, boxes), **forecasting** (time-ordered regression).

## [why] Why this matters for AI engineers

- The **type of feedback available** decides the approach: labels are expensive, so knowing alternatives (semi-, self-supervised, weak supervision) saves months.
- Framing (classification vs regression vs ranking) determines **losses, metrics and models**.
- **Modern foundation models combine all types**: self-supervised pretraining, supervised fine-tuning, RL from feedback, and unsupervised tools (clustering embeddings) around them.
- Many products mix them: clustering to discover segments, then supervised models per segment; anomaly detection with a small labelled set to tune thresholds.

## [intuition] The intuition

- **Supervised**: learning with an answer key — flashcards with the answer on the back.
- **Unsupervised**: sorting a pile of photos into groups without being told the categories.
- **Semi-supervised**: a few flashcards have answers; you use them to make sense of the rest.
- **Self-supervised**: covering a word in a sentence and guessing it — the text itself provides the quiz.
- **Reinforcement**: learning a video game by playing — no answer key, just the score going up or down, often long after the decisive move.

## [technical] How it works

### Supervised learning

Minimise a loss between predictions $f_\theta(x)$ and labels $y$: cross-entropy for classification, squared/absolute error for regression. Requires representative labelled data; performance is measured on held-out labelled data.

### Unsupervised learning

No ground truth, so objectives are intrinsic: within-cluster distance (k-means), density (DBSCAN), likelihood (GMM), reconstruction error (autoencoders), variance preserved (PCA). Evaluation is harder: silhouette scores, stability, and above all usefulness for a downstream purpose.

### Semi-supervised learning

Assumes unlabelled data reveals structure (clusters, smooth regions) aligned with labels:

- **Self-training / pseudo-labelling**: train on labels, predict unlabelled data, add confident predictions as labels, repeat.
- **Label propagation**: spread labels over a similarity graph.
- **Consistency regularisation**: predictions should be stable under augmentations (FixMatch).

Risk: confirmation bias — wrong confident pseudo-labels reinforce themselves; monitor with a labelled validation set.

### Self-supervised learning

Construct a prediction task from raw data:

- **Autoregressive**: predict the next token (GPT, Claude, Llama).
- **Masked**: predict masked tokens/patches (BERT, MAE).
- **Contrastive**: pull together embeddings of two views of the same item, push apart others (SimCLR, CLIP for image–text pairs).

The learned representations transfer to many tasks with little labelled data.

### Reinforcement learning

An agent observes state $s$, takes action $a$, receives reward $r$ and next state $s'$; it learns a policy $\pi(a|s)$ maximising expected cumulative reward. Challenges: exploration vs exploitation, delayed rewards, sample efficiency. Covered in depth in the next lesson.

### Related settings

Weak supervision (noisy programmatic labels), active learning (choose what to label), transfer learning (reuse pretrained models), online learning (update continuously), multi-task and few-/zero-shot learning (LLM prompting).

## [simple] A simple program to start with

Two main types: with answers (supervised) and without answers (unsupervised).

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans

weights = [[1], [2], [50], [60]]              # kg

# Supervised: we give the answers
model = KNeighborsClassifier(n_neighbors=1)
model.fit(weights, ["cat", "cat", "person", "person"])
print("3 kg is a", model.predict([[3]])[0])

# Unsupervised: no answers, it only makes groups
groups = KMeans(n_clusters=2, n_init=10, random_state=0).fit_predict(weights)
print("First two in the same group:", groups[0] == groups[1])
print("First and last in the same group:", groups[0] == groups[3])
```

```output
3 kg is a cat
First two in the same group: True
First and last in the same group: False
```

**What it does:** The first model learned the names because we gave them. The second had no names, but it still saw that there are two groups.

## [example] Worked example: one product, several learning types

A customer-support platform:

1. **Self-supervised**: a pretrained language model provides text embeddings.
2. **Unsupervised**: clustering embeddings of 1M tickets reveals 40 topics, including an unknown "login loop after update" cluster.
3. **Supervised**: 5,000 tickets labelled with 12 routing queues train a classifier on embeddings (macro F1 0.82).
4. **Semi-supervised**: pseudo-labelling 200k confident tickets raises macro F1 to 0.86 on the labelled test set.
5. **Reinforcement (bandit)**: the reply-suggestion feature learns which of several suggestion styles agents accept most, balancing exploration and exploitation.

## [python_full] Full program (longer)

```python
import warnings
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_digits, make_blobs
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, adjusted_rand_score
from sklearn.semi_supervised import LabelSpreading, SelfTrainingClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

rng = np.random.default_rng(0)

# Supervised: classification and regression
X, y = make_blobs(n_samples=600, centers=3, cluster_std=1.5, random_state=0)
clf = LogisticRegression(max_iter=1000).fit(X[:400], y[:400])
print("supervised classification accuracy:", accuracy_score(y[400:], clf.predict(X[400:])))
size = rng.uniform(40, 200, 200)
price = 2.3 * size + 36 + rng.normal(0, 15, 200)
reg = LinearRegression().fit(size.reshape(-1, 1), price)
print(f"supervised regression: price ≈ {reg.coef_[0]:.2f}·size + {reg.intercept_:.1f}")

# Unsupervised: the same points without labels -> clusters
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
print("unsupervised clustering agreement with hidden labels (ARI):", round(adjusted_rand_score(y, km.labels_), 3))

# Semi-supervised: handwritten digits, only 50 of 1,797 images labelled (label -1 = unknown)
Xd, yd = load_digits(return_X_y=True)
Xd = Xd / 16
labelled = np.random.default_rng(2).choice(len(yd), 50, replace=False)
y_partial = np.full(len(yd), -1)
y_partial[labelled] = yd[labelled]
unl = y_partial == -1
sup_only = LogisticRegression(max_iter=2000).fit(Xd[labelled], yd[labelled])
spread = LabelSpreading(kernel="knn", n_neighbors=7, alpha=0.2, max_iter=100).fit(Xd, y_partial)
naive_self = SelfTrainingClassifier(SVC(probability=True), threshold=0.8).fit(Xd, y_partial)
print(f"\naccuracy on the 1,747 unlabelled digits:")
print(f"  supervised on 50 labels only:       {accuracy_score(yd[unl], sup_only.predict(Xd[unl])):.3f}")
print(f"  label spreading (uses unlabelled):  {accuracy_score(yd[unl], spread.transduction_[unl]):.3f}")
print(f"  naive self-training:                {accuracy_score(yd[unl], naive_self.predict(Xd[unl])):.3f}  <- wrong pseudo-labels reinforced themselves")

# Self-supervised: the data provides its own labels (predict the next character)
text = "the model learns the patterns in the data. the model predicts the next token. "
pairs = [(text[i], text[i + 1]) for i in range(len(text) - 1)]      # (input, 'label') made from raw text
counts = {}
for a, b in pairs:
    counts.setdefault(a, {}).setdefault(b, 0)
    counts[a][b] += 1
predict_next = {a: max(nxt, key=nxt.get) for a, nxt in counts.items()}
print("\nself-supervised next-char predictions: after 't' ->", repr(predict_next["t"]), "| after 'h' ->", repr(predict_next["h"]))

# Reinforcement learning (bandit): learn which action pays off from rewards alone
true_ctr = [0.05, 0.11, 0.08]                 # unknown to the agent
est, n_pulls, total = np.zeros(3), np.zeros(3), 0
for t in range(5000):
    a = rng.integers(3) if rng.random() < 0.1 else int(np.argmax(est))    # epsilon-greedy
    r = rng.random() < true_ctr[a]
    n_pulls[a] += 1
    est[a] += (r - est[a]) / n_pulls[a]
    total += r
print(f"bandit estimates {est.round(3)}, pulls {n_pulls.astype(int)}, reward rate {total / 5000:.3f} (best possible 0.11)")
```

## [mistakes] Common mistakes

- **Waiting for big labelled datasets** when pretrained (self-supervised) models plus a few labels would work.
- **Framing ordinal or count targets as plain classification** (or vice versa) without thinking about losses and metrics.
- **Treating cluster labels as ground truth** — clusters are a modelling choice, not discovered facts.
- **Pseudo-labelling without a labelled validation set**, letting errors reinforce themselves.
- **Using full RL** when a bandit or supervised learning on logged data suffices.

## [summary] Key takeaways

- Supervised (labels), unsupervised (no labels), semi-supervised (few labels), self-supervised (labels from the data itself), reinforcement (rewards from actions).
- Supervised tasks: classification (discrete) and regression (continuous), plus ranking and forecasting.
- Self-supervised pretraining powers foundation models; LLMs combine self-supervised, supervised and RL training.
- Choose the type by the feedback you have, and combine types in real systems.
