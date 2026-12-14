/** Loss surfaces shared by the optimisation visualisations. */
export interface Surface {
  key: string;
  label: string;
  f: (x: number, y: number) => number;
  grad: (x: number, y: number) => [number, number];
  zMax: number;
  start: [number, number];
  minimum?: [number, number];
  formula: string;
}

export const SURFACES: Surface[] = [
  {
    key: "bowl",
    label: "Bowl",
    f: (x, y) => x * x + y * y,
    grad: (x, y) => [2 * x, 2 * y],
    zMax: 8,
    start: [-1.7, 1.5],
    minimum: [0, 0],
    formula: "L = x² + y²",
  },
  {
    key: "valley",
    label: "Elongated valley",
    f: (x, y) => 0.5 * x * x + 4.5 * y * y,
    grad: (x, y) => [x, 9 * y],
    zMax: 12,
    start: [-1.8, 0.9],
    minimum: [0, 0],
    formula: "L = ½x² + 4.5y²",
  },
  {
    key: "two-minima",
    label: "Two minima",
    f: (x, y) => (x * x - 1) ** 2 + 0.5 * y * y + 0.3 * x,
    grad: (x, y) => [4 * x * (x * x - 1) + 0.3, y],
    zMax: 6,
    start: [1.6, 1.4],
    formula: "L = (x²−1)² + ½y² + 0.3x",
  },
  {
    key: "rosenbrock",
    label: "Rosenbrock banana",
    f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)],
    zMax: 25,
    start: [-1.5, 1.8],
    minimum: [1, 1],
    formula: "L = (1−x)² + 5(y−x²)²",
  },
];

export const DOMAIN = 2;

/** Eigenvalues of the numerical Hessian at (x, y). */
export function hessianEig(s: Surface, x: number, y: number): [number, number] {
  const h = 1e-4;
  const gx1 = s.grad(x + h, y), gx0 = s.grad(x - h, y);
  const gy1 = s.grad(x, y + h), gy0 = s.grad(x, y - h);
  const a = (gx1[0] - gx0[0]) / (2 * h);
  const b = (gy1[0] - gy0[0]) / (2 * h);
  const d = (gy1[1] - gy0[1]) / (2 * h);
  const tr = a + d, det = a * d - b * b;
  const disc = Math.sqrt(Math.max(0, (tr * tr) / 4 - det));
  return [tr / 2 + disc, tr / 2 - disc];
}

/** Perceptually ordered colour ramp (dark-blue → violet → orange → yellow). */
export function heatColor(t: number): [number, number, number] {
  const stops: [number, number, number][] = [
    [30, 45, 110],
    [70, 90, 200],
    [140, 90, 210],
    [220, 100, 140],
    [245, 160, 80],
    [250, 225, 120],
  ];
  const v = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(v));
  const f = v - i;
  return [0, 1, 2].map((k) => Math.round(stops[i][k] + f * (stops[i + 1][k] - stops[i][k]))) as [number, number, number];
}
