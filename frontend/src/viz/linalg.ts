/** Solve A x = b with Gaussian elimination and partial pivoting (small dense systems). */
export function solve(A: number[][], b: number[]): number[] {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const piv = M[c][c] || 1e-12;
    for (let r = c + 1; r < n; r++) {
      const f = M[r][c] / piv;
      for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(n).fill(0);
  for (let r = n - 1; r >= 0; r--) {
    let s = M[r][n];
    for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k];
    x[r] = s / (M[r][r] || 1e-12);
  }
  return x;
}

/** Least-squares polynomial fit with optional ridge penalty. Inputs should be scaled to ~[-1, 1]. */
export function polyfit(xs: number[], ys: number[], degree: number, ridge = 1e-8): number[] {
  const d = degree + 1;
  const XtX = Array.from({ length: d }, () => new Array(d).fill(0));
  const Xty = new Array(d).fill(0);
  for (let i = 0; i < xs.length; i++) {
    const pw = Array.from({ length: d }, (_, k) => xs[i] ** k);
    for (let a = 0; a < d; a++) {
      Xty[a] += pw[a] * ys[i];
      for (let b = 0; b < d; b++) XtX[a][b] += pw[a] * pw[b];
    }
  }
  for (let a = 1; a < d; a++) XtX[a][a] += ridge;
  return solve(XtX, Xty);
}

export const polyval = (c: number[], x: number) => c.reduce((s, ck, k) => s + ck * x ** k, 0);
