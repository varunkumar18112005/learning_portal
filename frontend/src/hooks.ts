import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";

/** Fetch JSON from the API with loading/error state and a reload function. */
export function useApi<T>(path: string | null) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(Boolean(path));
  const counter = useRef(0);

  const load = useCallback(async () => {
    if (!path) return;
    const id = ++counter.current;
    setLoading(true);
    setError(null);
    try {
      const result = await api.get<T>(path);
      if (id === counter.current) setData(result);
    } catch (e) {
      if (id === counter.current) setError(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      if (id === counter.current) setLoading(false);
    }
  }, [path]);

  useEffect(() => {
    load();
  }, [load]);

  return { data, error, loading, reload: load, setData };
}
