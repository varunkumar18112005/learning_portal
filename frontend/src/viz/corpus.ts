/** Small knowledge base used by the RAG and agent demos. */
export const DOCS = [
  { id: "gd", title: "Gradient descent", text: "Gradient descent minimises a loss function by repeatedly moving the parameters in the direction of the negative gradient. The learning rate controls the step size. If the learning rate is too large the updates overshoot and diverge; if it is too small training is slow. Mini-batch stochastic gradient descent estimates the gradient from a small random batch of examples." },
  { id: "adam", title: "Adam optimizer", text: "Adam combines momentum with per-parameter adaptive learning rates. It keeps exponential moving averages of the gradient (first moment) and the squared gradient (second moment), applies bias correction, and divides the momentum by the square root of the second moment. Typical defaults are beta1 = 0.9, beta2 = 0.999 and a learning rate of 0.001." },
  { id: "overfit", title: "Overfitting", text: "Overfitting happens when a model memorises noise in the training data and performs poorly on unseen data. Signs include low training error but high validation error. Remedies include more data, regularization such as L2 weight decay or dropout, early stopping, data augmentation and simpler models." },
  { id: "rag", title: "Retrieval-augmented generation", text: "Retrieval-augmented generation (RAG) answers questions by first retrieving relevant chunks from a document store and then giving them to a large language model as context. Documents are split into chunks, embedded into vectors, and stored in a vector database. At query time the query is embedded and the nearest chunks are retrieved, optionally reranked, and inserted into the prompt." },
  { id: "transformer", title: "Transformers", text: "The Transformer architecture relies on self-attention. Each token produces a query, key and value vector. Attention weights are the softmax of scaled dot products between queries and keys, and the output is a weighted sum of values. Multi-head attention runs several attention heads in parallel. Positional encodings inject word order." },
  { id: "drift", title: "Model drift", text: "Data drift is a change in the distribution of model inputs over time. Concept drift is a change in the relationship between inputs and the target. Production systems monitor feature distributions with statistics such as the population stability index or Kolmogorov-Smirnov tests and trigger retraining when drift exceeds a threshold." },
  { id: "docker", title: "Docker for ML", text: "Docker packages a model server and all of its dependencies into an image so it runs identically on a laptop, a CI runner and a Kubernetes cluster. A Dockerfile starts from a base image, installs requirements, copies the model artifact and code, and defines the command that starts the API server, for example uvicorn serving a FastAPI app." },
  { id: "metrics", title: "Precision and recall", text: "Precision is the fraction of predicted positives that are truly positive: TP / (TP + FP). Recall is the fraction of actual positives that the model finds: TP / (TP + FN). The F1 score is the harmonic mean of precision and recall. In fraud detection or medical screening recall is often prioritised; in spam filtering precision matters more." },
  { id: "lora", title: "LoRA fine-tuning", text: "LoRA freezes the pretrained weights and learns a low-rank update W + BA, where B and A are small matrices of rank r. This cuts the number of trainable parameters by orders of magnitude. QLoRA additionally quantizes the frozen base model to 4-bit precision so large models can be fine-tuned on a single GPU." },
  { id: "kmeans", title: "K-Means", text: "K-Means clustering alternates between assigning each point to the nearest centroid and recomputing each centroid as the mean of its assigned points. It minimises the within-cluster sum of squared distances. The number of clusters k must be chosen in advance, for example with the elbow method or silhouette score." },
];

const STOP = new Set("a an the of to and or in on for is are be by as at with from that this it its into than then so if too which each such can when there their was were has have do does what how why".split(" "));

export function tokenize(text: string) {
  return text.toLowerCase().replace(/[^a-z0-9\s-]/g, " ").split(/\s+/).filter((w) => w && !STOP.has(w)).map((w) => w.replace(/(ing|ed|es|s)$/, (m) => (w.length > 5 ? "" : m)));
}

export interface Chunk { id: string; doc: string; text: string }

export function chunkDocs(size: number, overlap: number): Chunk[] {
  const out: Chunk[] = [];
  for (const d of DOCS) {
    const words = d.text.split(/\s+/);
    const stepW = Math.max(1, size - overlap);
    for (let i = 0, k = 0; i < words.length; i += stepW, k++) {
      out.push({ id: `${d.id}#${k}`, doc: d.title, text: words.slice(i, i + size).join(" ") });
      if (i + size >= words.length) break;
    }
  }
  return out;
}

/** TF-IDF vectors with cosine similarity – a real (sparse) embedding-and-retrieval pipeline. */
export function buildIndex(chunks: Chunk[]) {
  const df = new Map<string, number>();
  const toks = chunks.map((c) => tokenize(c.text));
  toks.forEach((ts) => new Set(ts).forEach((t) => df.set(t, (df.get(t) ?? 0) + 1)));
  const N = chunks.length;
  const idf = (t: string) => Math.log((N + 1) / ((df.get(t) ?? 0) + 1)) + 1;
  const vec = (ts: string[]) => {
    const tf = new Map<string, number>();
    ts.forEach((t) => tf.set(t, (tf.get(t) ?? 0) + 1));
    const v = new Map<string, number>();
    tf.forEach((c, t) => v.set(t, (c / ts.length) * idf(t)));
    const norm = Math.sqrt([...v.values()].reduce((s, x) => s + x * x, 0)) || 1;
    v.forEach((x, t) => v.set(t, x / norm));
    return v;
  };
  const vecs = toks.map(vec);
  return {
    search(query: string, k: number) {
      const q = vec(tokenize(query));
      return chunks
        .map((c, i) => {
          let s = 0;
          q.forEach((x, t) => (s += x * (vecs[i].get(t) ?? 0)));
          const matched = [...q.keys()].filter((t) => vecs[i].has(t));
          return { chunk: c, score: s, matched };
        })
        .sort((a, b) => b.score - a.score)
        .slice(0, k);
    },
    queryTerms: (query: string) => tokenize(query),
  };
}
