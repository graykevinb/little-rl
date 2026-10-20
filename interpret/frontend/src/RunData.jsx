import { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";

const Store = createContext(null);

export function RunStore({ children }) {
  const [runs, setRuns] = useState([]);
  const [connected, setConnected] = useState(true);
  const [tick, setTick] = useState(0);
  const pending = useRef(new Map());

  useEffect(() => {
    let stop = false;
    const load = () => fetch("/api/runs")
      .then((response) => response.json())
      .then((data) => { if (!stop) setRuns(data); })
      .catch(() => { if (!stop) setConnected(false); });
    load();
    const source = new EventSource("/api/events");
    source.onopen = () => setConnected(true);
    source.onerror = () => setConnected(false);
    source.addEventListener("point", (event) => {
      const point = JSON.parse(event.data);
      const bucket = pending.current.get(point.id) || [];
      if (!bucket.some((item) => item.step === point.step)) bucket.push(point);
      if (bucket.length > 8000) bucket.splice(0, bucket.length - 8000);
      pending.current.set(point.id, bucket);
      setTick((value) => value + 1);
      setRuns((current) => current.map((run) => {
        if (run.id !== point.id) return run;
        const same = run.latest && run.latest.step === point.step;
        return {
          ...run,
          status: run.status === "finished" ? "finished" : "running",
          points: same ? run.points : run.points + 1,
          latest: point,
        };
      }));
    });
    source.addEventListener("run", () => load());
    const timer = setInterval(load, 4000);
    return () => {
      stop = true;
      clearInterval(timer);
      source.close();
    };
  }, []);

  const value = useMemo(() => ({
    runs,
    connected,
    tick,
    pendingFor: (id) => pending.current.get(id) || [],
  }), [runs, connected, tick]);

  return <Store.Provider value={value}>{children}</Store.Provider>;
}

export function useRunData() {
  return useContext(Store);
}

export function useRunSeries(id) {
  const { tick, pendingFor } = useRunData();
  const [result, setResult] = useState({ id: null, run: null, missing: false, error: null });

  useEffect(() => {
    if (!id) return;
    let stop = false;
    const controller = new AbortController();
    setResult({ id, run: null, missing: false, error: null });
    fetch(`/api/runs/${encodeURIComponent(id)}`, { signal: controller.signal })
      .then((response) => {
        if (!response.ok) throw new Error("Run not found");
        return response.json();
      })
      .then((run) => { if (!stop) setResult({ id, run, missing: false, error: null }); })
      .catch((error) => { if (!stop) setResult({ id, run: null, missing: true, error }); });
    return () => { stop = true; controller.abort(); };
  }, [id]);

  const run = id && result.id === id ? result.run : null;
  useEffect(() => {
    if (!run) return;
    const extra = pendingFor(id);
    if (!extra.length) return;
    const seen = new Set(run.series.map((point) => point.step));
    const add = extra.filter((point) => !seen.has(point.step));
    if (!add.length) return;
    setResult((current) => current.id !== id || current.run !== run ? current : {
      ...current,
      run: {
        ...run,
        status: "running",
        series: [...run.series, ...add].sort((a, b) => a.step - b.step),
      },
    });
  }, [tick, id, run, pendingFor]);

  const missing = Boolean(id && result.id === id && result.missing);
  return { run, missing, loading: Boolean(id && !run && !missing), error: id && result.id === id ? result.error : null };
}
