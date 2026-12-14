/**
 * Main-thread controller for the sandboxed execution workers.
 * Enforces a wall-clock limit by terminating the worker (the only reliable way to stop
 * an infinite loop in WebAssembly). A new worker is created for the next run.
 */
export interface PyTestResult {
  name: string;
  passed: boolean;
  got?: string;
  expected?: string;
  error?: string;
}

export interface PyRunResult {
  output: { stream: "stdout" | "stderr"; text: string }[];
  error: string | null;
  tests: PyTestResult[] | null;
  figures: string[];
  ms: number;
  timedOut?: boolean;
}

export interface SqlRunResult {
  columns: string[];
  rows: unknown[][];
  error: string | null;
  ms: number;
  timedOut?: boolean;
}

const RUN_TIMEOUT_MS = 10_000; // CPU budget once packages are loaded
const LOAD_TIMEOUT_MS = 120_000; // first load downloads the Python runtime

let pyWorker: Worker | null = null;
let sqlWorker: Worker | null = null;
let seq = 0;

function newPyWorker() {
  return new Worker(new URL("../workers/python.worker.ts", import.meta.url), { type: "module" });
}
function newSqlWorker() {
  return new Worker(new URL("../workers/sql.worker.ts", import.meta.url), { type: "module" });
}

export function runPython(code: string, opts: { tests?: unknown[]; setup?: string; onStatus?: (s: string) => void } = {}): Promise<PyRunResult> {
  pyWorker ??= newPyWorker();
  const worker = pyWorker;
  const id = ++seq;
  return new Promise((resolve) => {
    let timer = setTimeout(() => kill("The Python environment took too long to load."), LOAD_TIMEOUT_MS);
    function kill(message: string) {
      worker.terminate();
      if (pyWorker === worker) pyWorker = null;
      worker.removeEventListener("message", onMessage);
      resolve({ output: [], error: message, tests: null, figures: [], ms: 0, timedOut: true });
    }
    function onMessage(e: MessageEvent) {
      if (e.data.id !== id) return;
      if (e.data.type === "status") {
        opts.onStatus?.(e.data.status);
        if (e.data.status === "running") {
          clearTimeout(timer);
          timer = setTimeout(() => kill(`Execution stopped: exceeded the ${RUN_TIMEOUT_MS / 1000}s time limit (infinite loop?). The sandbox was reset.`), RUN_TIMEOUT_MS);
        }
        return;
      }
      clearTimeout(timer);
      worker.removeEventListener("message", onMessage);
      resolve(e.data as PyRunResult);
    }
    worker.addEventListener("message", onMessage);
    opts.onStatus?.("loading-runtime");
    worker.postMessage({ id, code, tests: opts.tests, setup: opts.setup });
  });
}

export function runSql(setup: string, query: string): Promise<SqlRunResult> {
  sqlWorker ??= newSqlWorker();
  const worker = sqlWorker;
  const id = ++seq;
  return new Promise((resolve) => {
    const timer = setTimeout(() => {
      worker.terminate();
      if (sqlWorker === worker) sqlWorker = null;
      resolve({ columns: [], rows: [], error: "Query stopped: exceeded the 8s time limit.", ms: 0, timedOut: true });
    }, 8000);
    worker.onmessage = (e) => {
      if (e.data.id !== id) return;
      clearTimeout(timer);
      resolve(e.data as SqlRunResult);
    };
    worker.postMessage({ id, setup, query });
  });
}
