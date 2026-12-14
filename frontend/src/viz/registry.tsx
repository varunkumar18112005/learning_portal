import { lazy, type ComponentType, type LazyExoticComponent } from "react";

export interface VizMeta {
  id: string;
  title: string;
  description: string;
  topic: string; // lesson slug where it is taught
  area: string;
  component: LazyExoticComponent<ComponentType>;
}

export const VIZ: VizMeta[] = [
  { id: "vector-transform", title: "Matrix transformations & eigenvectors", description: "Edit a 2×2 matrix and watch the grid, determinant and eigenvectors respond.", topic: "eigenvalues-eigenvectors", area: "Linear algebra", component: lazy(() => import("./MatrixTransform")) },
  { id: "dot-product", title: "Dot product & projection", description: "Drag two vectors; see projection, angle and cosine similarity.", topic: "dot-product", area: "Linear algebra", component: lazy(() => import("./DotProduct")) },
  { id: "pca", title: "PCA on 2-D data", description: "Principal axes, explained variance and projection onto PC1.", topic: "pca", area: "Linear algebra", component: lazy(() => import("./PCAViz")) },
  { id: "derivative", title: "Derivatives & tangent lines", description: "Shrink h and watch the secant become the tangent.", topic: "derivatives", area: "Calculus", component: lazy(() => import("./DerivativeViz")) },
  { id: "gradient-descent", title: "Gradient descent on a 3-D loss surface", description: "Tune the learning rate and momentum; inspect every iteration.", topic: "gradient-descent", area: "Optimization", component: lazy(() => import("./GradientDescent")) },
  { id: "optimizers", title: "Optimizer race: SGD vs Momentum vs RMSProp vs Adam", description: "Four optimisers on the same surface from the same start.", topic: "optimizers", area: "Optimization", component: lazy(() => import("./OptimizerRace")) },
  { id: "distributions", title: "Probability distributions", description: "Bernoulli, binomial, Poisson, uniform and normal with live parameters.", topic: "probability-distributions", area: "Probability", component: lazy(() => import("./Distributions")) },
  { id: "bayes", title: "Bayes' theorem with natural frequencies", description: "Base rate, sensitivity and specificity → posterior.", topic: "bayes-theorem", area: "Probability", component: lazy(() => import("./BayesViz")) },
  { id: "confidence-intervals", title: "Sampling & confidence intervals", description: "Draw repeated samples and see how often the CI covers the truth.", topic: "confidence-intervals", area: "Statistics", component: lazy(() => import("./ConfidenceIntervals")) },
  { id: "entropy", title: "Entropy, cross-entropy & KL divergence", description: "Shape two distributions and read off H(p), H(p,q) and KL(p‖q).", topic: "cross-entropy", area: "Information theory", component: lazy(() => import("./EntropyViz")) },
  { id: "linear-regression", title: "Linear regression", description: "Click to add points; see the least-squares line and residuals.", topic: "linear-regression", area: "Machine learning", component: lazy(() => import("./LinearRegression")) },
  { id: "polynomial-fit", title: "Bias–variance with polynomial degree", description: "Increase model complexity and watch train vs test error diverge.", topic: "bias-variance", area: "Machine learning", component: lazy(() => import("./BiasVariance")) },
  { id: "logistic-regression", title: "Logistic regression decision boundary", description: "Train with gradient descent and watch the boundary and probabilities.", topic: "logistic-regression", area: "Machine learning", component: lazy(() => import("./LogisticViz")) },
  { id: "knn", title: "k-Nearest Neighbours", description: "Move a query point and change k; see the vote.", topic: "knn", area: "Machine learning", component: lazy(() => import("./KNNViz")) },
  { id: "decision-tree", title: "Decision tree splits", description: "Grow a tree depth by depth; see splits, Gini and the decision path.", topic: "decision-trees", area: "Machine learning", component: lazy(() => import("./DecisionTreeViz")) },
  { id: "random-forest", title: "Random forest voting", description: "Bootstrap trees, individual boundaries and the ensemble vote.", topic: "random-forest", area: "Machine learning", component: lazy(() => import("./RandomForestViz")) },
  { id: "kmeans", title: "K-Means clustering", description: "Step through assignment and update; watch centroids move.", topic: "kmeans", area: "Machine learning", component: lazy(() => import("./KMeansViz")) },
  { id: "roc", title: "Threshold, confusion matrix & ROC", description: "Slide the threshold; precision, recall and the ROC point update.", topic: "roc-auc", area: "Evaluation", component: lazy(() => import("./ROCViz")) },
  { id: "activation-functions", title: "Activation functions", description: "Compare sigmoid, tanh, ReLU, GELU and their derivatives.", topic: "activation-functions", area: "Deep learning", component: lazy(() => import("./ActivationViz")) },
  { id: "neural-network", title: "Neural network: forward pass, backprop & updates", description: "Train a small network on XOR and inspect weights, activations and gradients.", topic: "backpropagation", area: "Deep learning", component: lazy(() => import("./NeuralNetViz")) },
  { id: "convolution", title: "Convolution filters & feature maps", description: "Slide a kernel over an image; compute each output cell.", topic: "cnn", area: "Deep learning", component: lazy(() => import("./ConvolutionViz")) },
  { id: "attention", title: "Self-attention heatmap", description: "Queries, keys, scaled dot products and softmax weights for a sentence.", topic: "self-attention", area: "Transformers", component: lazy(() => import("./AttentionViz")) },
  { id: "rag-pipeline", title: "RAG pipeline: chunk → embed → retrieve → generate", description: "Run real TF-IDF retrieval over a small corpus and build the prompt.", topic: "rag", area: "Generative AI", component: lazy(() => import("./RagViz")) },
  { id: "agent-workflow", title: "AI agent: reason → act → observe loop", description: "Watch a tool-using agent plan, call tools and compose an answer.", topic: "ai-agents", area: "Generative AI", component: lazy(() => import("./AgentViz")) },
];

const BY_ID = Object.fromEntries(VIZ.map((v) => [v.id, v]));

export function VizById({ id }: { id: string }) {
  const meta = BY_ID[id];
  if (!meta) return <div className="rounded-lg border border-dashed border-border p-4 text-sm text-muted">Unknown visualization “{id}”.</div>;
  const Comp = meta.component;
  return <Comp />;
}
