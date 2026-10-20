import { useEffect } from "react";
import { NavLink, Navigate, Outlet, Route, Routes, useParams } from "react-router-dom";
import ReplayView from "./ReplayView.jsx";
import { METRICS, format, MetricCharts } from "./MetricCharts.jsx";
import { RunStore, useRunData, useRunSeries } from "./RunData.jsx";


function Shell() {
  const { runs, connected } = useRunData();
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
  const { runs } = useRunData();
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
  const { runs } = useRunData();
  const listed = runs.find((item) => item.id === id);
  const { run, missing } = useRunSeries(id);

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
      <MetricCharts series={run.series} />
    </>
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
