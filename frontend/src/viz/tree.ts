import type { Pt } from "./datasets";

export interface TreeNode {
  leaf: boolean;
  p1: number; // fraction of class 1
  n: number;
  gini: number;
  feature?: "x" | "y";
  threshold?: number;
  gain?: number;
  left?: TreeNode;
  right?: TreeNode;
  depth: number;
}

const gini = (pts: Pt[]) => {
  if (!pts.length) return 0;
  const p = pts.filter((q) => q.label === 1).length / pts.length;
  return 1 - p * p - (1 - p) * (1 - p);
};

/** CART with Gini impurity. `featureSubset` lets random forests sample features per split. */
export function buildTree(pts: Pt[], maxDepth: number, minLeaf = 2, depth = 0, rand?: () => number): TreeNode {
  const p1 = pts.length ? pts.filter((q) => q.label === 1).length / pts.length : 0.5;
  const g = gini(pts);
  const node: TreeNode = { leaf: true, p1, n: pts.length, gini: g, depth };
  if (depth >= maxDepth || pts.length < 2 * minLeaf || g === 0) return node;
  let best: { f: "x" | "y"; t: number; gain: number } | null = null;
  const feats: ("x" | "y")[] = rand ? [rand() < 0.5 ? "x" : "y"] : ["x", "y"];
  for (const f of feats) {
    const sorted = [...pts].sort((a, b) => a[f] - b[f]);
    for (let i = minLeaf; i <= sorted.length - minLeaf; i++) {
      if (sorted[i - 1][f] === sorted[i]?.[f]) continue;
      const left = sorted.slice(0, i), right = sorted.slice(i);
      const w = (left.length * gini(left) + right.length * gini(right)) / sorted.length;
      const gain = g - w;
      if (!best || gain > best.gain) best = { f, t: (sorted[i - 1][f] + (sorted[i]?.[f] ?? sorted[i - 1][f])) / 2, gain };
    }
  }
  if (!best || best.gain <= 1e-9) return node;
  const L = pts.filter((q) => q[best!.f] <= best!.t), R = pts.filter((q) => q[best!.f] > best!.t);
  return { ...node, leaf: false, feature: best.f, threshold: best.t, gain: best.gain, left: buildTree(L, maxDepth, minLeaf, depth + 1, rand), right: buildTree(R, maxDepth, minLeaf, depth + 1, rand) };
}

export function predict(node: TreeNode, x: number, y: number): number {
  let n = node;
  while (!n.leaf) n = (n.feature === "x" ? x : y) <= n.threshold! ? n.left! : n.right!;
  return n.p1;
}

export function pathTo(node: TreeNode, x: number, y: number): TreeNode[] {
  const out = [node];
  let n = node;
  while (!n.leaf) {
    n = (n.feature === "x" ? x : y) <= n.threshold! ? n.left! : n.right!;
    out.push(n);
  }
  return out;
}

export function countLeaves(n: TreeNode): number {
  return n.leaf ? 1 : countLeaves(n.left!) + countLeaves(n.right!);
}
