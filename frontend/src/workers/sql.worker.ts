/// <reference lib="webworker" />
/** Sandboxed SQLite (sql.js / WebAssembly) for SQL exercises. Each run gets a fresh in-memory DB. */
import initSqlJs, { type SqlJsStatic } from "sql.js";
import wasmUrl from "sql.js/dist/sql-wasm.wasm?url";

let SQL: Promise<SqlJsStatic> | null = null;

self.onmessage = async (e: MessageEvent) => {
  const { id, setup, query } = e.data as { id: number; setup: string; query: string };
  try {
    SQL ??= initSqlJs({ locateFile: () => wasmUrl });
    const sql = await SQL;
    const db = new sql.Database();
    const t0 = performance.now();
    try {
      if (setup) db.run(setup);
      const res = db.exec(query);
      const last = res[res.length - 1];
      self.postMessage({ id, type: "result", columns: last?.columns ?? [], rows: last?.values ?? [], error: null, ms: Math.round(performance.now() - t0) });
    } catch (err) {
      self.postMessage({ id, type: "result", columns: [], rows: [], error: String((err as Error).message ?? err), ms: 0 });
    } finally {
      db.close();
    }
  } catch (err) {
    self.postMessage({ id, type: "result", columns: [], rows: [], error: `SQL engine failed to load: ${(err as Error).message}`, ms: 0 });
  }
};
