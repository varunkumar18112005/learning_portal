/// <reference lib="webworker" />
/**
 * Sandboxed Python execution with Pyodide (CPython compiled to WebAssembly).
 * Runs in a dedicated Web Worker: user code cannot touch the page, the DOM, cookies,
 * or the application server. The main thread enforces a wall-clock timeout by
 * terminating this worker.
 */
const PYODIDE_VERSION = "0.27.2";
const PYODIDE_URL = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;

interface PyodideAPI {
  runPythonAsync: (code: string, opts?: { globals?: unknown }) => Promise<unknown>;
  loadPackagesFromImports: (code: string) => Promise<void>;
  loadPackage: (pkgs: string[]) => Promise<void>;
  setStdout: (o: { batched: (s: string) => void }) => void;
  setStderr: (o: { batched: (s: string) => void }) => void;
  globals: { get: (k: string) => unknown };
  toPy: (o: unknown) => unknown;
}

let pyodidePromise: Promise<PyodideAPI> | null = null;
let output: { stream: "stdout" | "stderr"; text: string }[] = [];

function getPyodide(): Promise<PyodideAPI> {
  if (!pyodidePromise) {
    pyodidePromise = (async () => {
      const mod = await import(/* @vite-ignore */ `${PYODIDE_URL}pyodide.mjs`);
      const py: PyodideAPI = await mod.loadPyodide({ indexURL: PYODIDE_URL });
      py.setStdout({ batched: (s) => output.push({ stream: "stdout", text: s }) });
      py.setStderr({ batched: (s) => output.push({ stream: "stderr", text: s }) });
      return py;
    })();
  }
  return pyodidePromise;
}

const HARNESS = `
import json, math, traceback, io, base64, sys

def __aihub_eq(a, b, tol=1e-6):
    try:
        import numpy as _np
        if isinstance(a, _np.ndarray): a = a.tolist()
        if isinstance(a, (_np.floating, _np.integer, _np.bool_)): a = a.item()
    except ImportError:
        pass
    if isinstance(a, tuple): a = list(a)
    if isinstance(b, tuple): b = list(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=tol, abs_tol=tol)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(__aihub_eq(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(__aihub_eq(a[k], b[k], tol) for k in a)
    return a == b

def __aihub_repr(v):
    try:
        import numpy as _np
        if isinstance(v, _np.ndarray): return repr(v.tolist())
    except ImportError:
        pass
    r = repr(v)
    return r if len(r) < 500 else r[:500] + "…"

def __aihub_run_tests(tests_json, ns):
    results = []
    for t in json.loads(tests_json):
        name = t.get("name") or t.get("call") or "test"
        try:
            if "call" in t:
                got = eval(t["call"], ns)
                ok = __aihub_eq(got, t.get("expected"), t.get("tol", 1e-6))
                results.append({"name": name, "passed": bool(ok), "got": __aihub_repr(got), "expected": __aihub_repr(t.get("expected"))})
            else:
                exec(t["code"], ns)
                results.append({"name": name, "passed": True})
        except AssertionError as e:
            results.append({"name": name, "passed": False, "error": "AssertionError: " + str(e)})
        except Exception as e:
            results.append({"name": name, "passed": False, "error": f"{type(e).__name__}: {e}"})
    return json.dumps(results)

def __aihub_figures():
    if "matplotlib" not in sys.modules:
        return "[]"
    import matplotlib.pyplot as plt
    out = []
    for num in plt.get_fignums():
        buf = io.BytesIO()
        plt.figure(num).savefig(buf, format="png", dpi=100, bbox_inches="tight")
        out.append(base64.b64encode(buf.getvalue()).decode())
    plt.close("all")
    return json.dumps(out)
`;

/**
 * In the browser an event loop is already running, so asyncio.run() would fail.
 * Pyodide allows top-level await, so rewrite top-level `asyncio.run(x)` calls
 * (unindented, optionally assigned) to `await (x)`. Lesson code stays plain CPython.
 */
function adaptAsyncio(code: string): string {
  return code.replace(/^((?:[A-Za-z_][\w.,\t ]*=[\t ]*)?)asyncio\.run\(/gm, "$1await (");
}

self.onmessage = async (e: MessageEvent) => {
  const { id, code, tests, setup } = e.data as { id: number; code: string; tests?: unknown[]; setup?: string };
  output = [];
  try {
    const py = await getPyodide();
    self.postMessage({ id, type: "status", status: "loading-packages" });
    await py.loadPackagesFromImports((setup ?? "") + "\n" + code);
    if (/matplotlib/.test(code)) {
      // Charts are shown under the output, so plt.show()'s "non-interactive" warning would only confuse learners.
      await py.runPythonAsync("import matplotlib, warnings\nmatplotlib.use('AGG')\nwarnings.filterwarnings('ignore', message='.*non-interactive.*')");
    }
    await py.runPythonAsync(HARNESS);
    self.postMessage({ id, type: "status", status: "running" });
    // A fresh namespace per run so runs don't leak state into each other.
    const ns = (await py.runPythonAsync("{'__name__': '__main__'}")) as unknown;
    const t0 = performance.now();
    let error: string | null = null;
    try {
      if (setup) await py.runPythonAsync(setup, { globals: ns });
      await py.runPythonAsync(adaptAsyncio(code), { globals: ns });
    } catch (err) {
      error = String((err as Error).message ?? err);
      // Trim Pyodide's internal frames from the traceback.
      const idx = error.indexOf('File "<exec>"');
      if (idx > 0) error = "Traceback (most recent call last):\n  " + error.slice(idx);
    }
    let testResults = null;
    if (tests && !error) {
      const runTests = py.globals.get("__aihub_run_tests") as (t: string, n: unknown) => string;
      testResults = JSON.parse(runTests(JSON.stringify(tests), ns));
    }
    const figures = JSON.parse((py.globals.get("__aihub_figures") as () => string)());
    self.postMessage({ id, type: "result", output, error, tests: testResults, figures, ms: Math.round(performance.now() - t0) });
  } catch (err) {
    self.postMessage({ id, type: "result", output, error: `Python environment failed to load: ${(err as Error).message}. Execution needs an internet connection the first time (Pyodide is downloaded from cdn.jsdelivr.net).`, tests: null, figures: [], ms: 0 });
  }
};
