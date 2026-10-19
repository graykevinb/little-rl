import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Line } from "react-chartjs-2";
import {
  Chart as ChartJS,
  Decimation,
  Filler,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
} from "chart.js";
import { NavLink, Navigate, Outlet, Route, Routes, useParams } from "react-router-dom";
import ReplayView from "./ReplayView.jsx";

ChartJS.register(LinearScale, PointElement, LineElement, Tooltip, Filler, Decimation);

const Store = createContext(null);

const METRICS = [
  { field: "loss", label: "loss", color: "#e0a23a", digits: 5 },
  { field: "reward", label: "reward", color: "#7dce6a", digits: 3 },
  { field: "steps_per_second", label: "steps/s", color: "#7eb6d6", digits: 1 },
  { field: "cells_explored", label: "exploration", color: "#6ec8b8", digits: 2, yTitle: "cells explored" },
];

function format(value, digits) {
  if (value == null || !Number.isFinite(value)) return "—";
  return value.toFixed(digits);
}

function RunStore({ children }) {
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

function useStore() {
  return useContext(Store);
}

function Shell() {
  const { runs, connected } = useStore();
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <h1>interpret</h1>
          <span>{runs.length} runs</span>
        </div>
        <nav aria-label="Dashboard sections" className="section-nav">
          <NavLink to="/" end>Metrics</NavLink>
          <NavLink to="/replays">Maze replays</NavLink>
        </nav>
        <nav className="run-list" aria-label="Metric runs">
          {runs.map((run) => (
            <NavLink key={run.id} to={`/runs/${run.id}`} className={({ isActive }) => `run-link${isActive ? " active" : ""}`}>
              <i className={`dot ${run.status}`} />
              <strong>{run.name}</strong>
              <small>{run.latest ? run.latest.step : 0}</small>
              <small>{run.status}</small>
              <small>{run.points} pts</small>
            </NavLink>
          ))}
        </nav>
      </aside>
      <main className="main">
        {connected ? null : <p className="stream-off">Live stream disconnected. Saved runs still load from disk.</p>}
        <Outlet />
      </main>
    </div>
  );
}

function IndexGate() {
  const { runs } = useStore();
  if (!runs.length) {
    return (
      <section className="empty">
        <h2>No runs yet</h2>
        <p>
          Start training. Each run lands in <code>interpret/runs</code> as CSV.
          Click a run here to plot loss, reward, and steps/s against steps.
        </p>
        <p><NavLink to="/replays">Browse maze replays</NavLink> — no metric run required.</p>
      </section>
    );
  }
  return <Navigate to={`/runs/${runs[0].id}`} replace />;
}

function RunView() {
  const { id } = useParams();
  const { runs, tick, pendingFor } = useStore();
  const listed = runs.find((item) => item.id === id);
  const [run, setRun] = useState(null);
  const [missing, setMissing] = useState(false);

  useEffect(() => {
    let stop = false;
    setRun(null);
    setMissing(false);
    fetch(`/api/runs/${id}`)
      .then((response) => {
        if (!response.ok) throw new Error("missing");
        return response.json();
      })
      .then((data) => { if (!stop) setRun(data); })
      .catch(() => { if (!stop) setMissing(true); });
    return () => { stop = true; };
  }, [id]);

  useEffect(() => {
    if (!run || run.id !== id) return;
    const extra = pendingFor(id);
    if (!extra.length) return;
    const seen = new Set(run.series.map((point) => point.step));
    const add = extra.filter((point) => !seen.has(point.step));
    if (!add.length) return;
    setRun({
      ...run,
      status: "running",
      series: [...run.series, ...add].sort((a, b) => a.step - b.step),
    });
  }, [tick, id, run, pendingFor]);

  useEffect(() => {
    document.title = run ? `interpret · ${run.name}` : "interpret";
  }, [run]);

  if (missing) return <section className="empty"><h2>Run not found</h2></section>;
  if (!run) return <p className="muted">Loading…</p>;
  const latest = run.series.at(-1);
  return (
    <>
      <header className="top">
        <div>
          <h2>{run.name}</h2>
          <div className="status">{(listed?.status || run.status)} · {run.series.length} points</div>
        </div>
      </header>
      <section className="stats">
        {METRICS.map((metric) => (
          <article key={metric.field} className="stat">
            <small style={{ color: metric.color }}>{metric.label}</small>
            <b>{format(latest?.[metric.field], metric.digits)}</b>
          </article>
        ))}
        <article className="stat">
          <small style={{ color: "#e07a5f" }}>crashes</small>
          <b>{format(latest?.crashes, 0)}</b>
        </article>
      </section>
      <section className="charts">
        {METRICS.map((metric) => (
          <MetricChart key={metric.field} metric={metric} series={run.series} />
        ))}
        <CrashChart series={run.series} />
      </section>
    </>
  );
}

function MetricChart({ metric, series }) {
  const points = series.filter((point) => Number.isFinite(point[metric.field]));
  const data = useMemo(() => ({
    datasets: [{
      label: metric.label,
      data: points.map((point) => ({ x: point.step, y: point[metric.field] })),
      borderColor: metric.color,
      borderWidth: 1.6,
      pointRadius: series.length > 80 ? 0 : 2.5,
      pointHoverRadius: 4,
      tension: 0.12,
      fill: true,
      backgroundColor: (context) => {
        const { chart } = context;
        const area = chart.chartArea;
        if (!area) return "transparent";
        const gradient = chart.ctx.createLinearGradient(0, area.top, 0, area.bottom);
        gradient.addColorStop(0, `${metric.color}66`);
        gradient.addColorStop(1, `${metric.color}00`);
        return gradient;
      },
    }],
  }), [metric, points]);

  const options = useMemo(() => ({
    animation: false,
    parsing: false,
    responsive: true,
    maintainAspectRatio: false,
    normalized: true,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: { display: false },
      decimation: { enabled: true, algorithm: "lttb", samples: 400 },
      tooltip: {
        callbacks: {
          title: (items) => `step ${items[0]?.parsed.x ?? ""}`,
          label: (item) => `${metric.label}  ${format(item.parsed.y, metric.digits)}`,
        },
      },
    },
    scales: {
      x: {
        type: "linear",
        title: { display: true, text: "steps", color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 8 },
        grid: { color: "#2a312633" },
      },
      y: {
        title: metric.yTitle ? { display: true, text: metric.yTitle, color: "#8d9786" } : undefined,
        ticks: { color: "#8d9786", maxTicksLimit: 6 },
        grid: { color: "#2a312655" },
      },
    },
  }), [metric]);

  return (
    <article className="chart-card">
      <div className="chart-head">
        <strong style={{ color: metric.color }}>{metric.label}</strong>
        <small>steps</small>
      </div>
      <div className="chart-box">
        {points.length
          ? <Line data={data} options={options} />
          : <p className="muted">No {metric.label} data in this run.</p>}
      </div>
    </article>
  );
}

function CrashChart({ series }) {
  const points = useMemo(
    () => series.filter((point) => Number.isFinite(point.crashes) && Number.isFinite(point.cells_explored)),
    [series],
  );
  const data = useMemo(() => ({
    datasets: [{
      label: "total crashes",
      data: points.map((point) => ({ x: point.cells_explored, y: point.crashes })),
      borderColor: "#e07a5f",
      backgroundColor: "#e07a5f",
      pointRadius: 4,
      pointHoverRadius: 6,
      showLine: false,
    }],
  }), [points]);
  const options = useMemo(() => ({
    animation: false,
    parsing: false,
    responsive: true,
    maintainAspectRatio: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: {
      legend: { display: false },
      decimation: { enabled: false },
      tooltip: {
        callbacks: {
          title: (items) => `${format(items[0]?.parsed.x, 2)} cells explored`,
          label: (item) => `total crashes  ${format(item.parsed.y, 0)}`,
        },
      },
    },
    scales: {
      x: {
        type: "linear",
        title: { display: true, text: "cells explored", color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 8 },
        grid: { color: "#2a312633" },
      },
      y: {
        title: { display: true, text: "total crashes", color: "#8d9786" },
        ticks: { color: "#8d9786", maxTicksLimit: 6 },
        grid: { color: "#2a312655" },
        beginAtZero: true,
      },
    },
  }), []);
  return (
    <article className="chart-card">
      <div className="chart-head">
        <strong style={{ color: "#e07a5f" }}>total crashes</strong>
        <small>cells explored</small>
      </div>
      <div className="chart-box">
        {points.length
          ? <Line data={data} options={options} />
          : <p className="muted">No crash data in this run.</p>}
      </div>
    </article>
  );
}

export function App() {
  return (
    <RunStore>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<IndexGate />} />
          <Route path="runs/:id" element={<RunView />} />
          <Route path="replays/:id?" element={<ReplayView />} />
        </Route>
      </Routes>
    </RunStore>
  );
}
