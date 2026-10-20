import { useEffect, useMemo, useState } from "react";
import { MetricChart, MetricCharts } from "./MetricCharts.jsx";
import { useRunData, useRunSeries } from "./RunData.jsx";
import { buildReplayTimeline, episodeSeries, replayPosition, seekReplay } from "./replayTimeline.js";

const EPISODE_METRICS = [
  { field: "reward", label: "step reward", color: "#7dce6a", digits: 3 },
  { field: "episode_return", label: "cumulative return", color: "#e0a23a", digits: 3 },
  { field: "cells_explored", label: "explored cells", color: "#6ec8b8", digits: 0 },
  { field: "crashes", label: "collisions", color: "#e07a5f", digits: 0 },
];

export default function ReplayGraphs({ recordingId, entries, episodeIndex, episode, poses, step, onSeek }) {
  const { runs } = useRunData();
  const [choice, setChoice] = useState(null);
  useEffect(() => setChoice(null), [recordingId]);
  const matches = useMemo(() => runs.filter((run) => run.meta?.replay_id === recordingId || run.id === recordingId), [runs, recordingId]);
  const linked = matches.length === 1 ? matches[0] : null;
  const source = choice ?? linked?.id ?? "";
  const { run, missing, loading, error } = useRunSeries(source);
  const timeline = useMemo(() => buildReplayTimeline(entries), [entries]);
  const series = useMemo(() => episode && poses ? episodeSeries(episode, poses) : [], [episode, poses]);
  const current = useMemo(() => entries.find((entry) => entry.index === episodeIndex), [entries, episodeIndex]);
  const cursor = replayPosition(timeline, episodeIndex, step);
  const transitionStep = Math.max(1, (replayPosition(timeline, episodeIndex, 1) ?? 0)
    - (replayPosition(timeline, episodeIndex, 0) ?? 0));
  const trainingDomain = useMemo(() => [0, Math.max(1, timeline.at(-1)?.end || 0, run?.series.at(-1)?.step || 0)], [timeline, run?.series]);
  const episodeDomain = useMemo(() => [0, Math.max(1, episode?.actions.length ?? 0)], [episode]);
  const seekTraining = (position) => {
    const target = seekReplay(timeline, position, current?.member ?? 0);
    if (target) onSeek(target.episodeIndex, target.step);
  };
  return <section className="replay-graphs" aria-label="Replay graphs">
    <div className="replay-graph-heading">
      <h3>Replay graphs</h3>
      <label htmlFor="replay-graph-source">Graph source
        <select id="replay-graph-source" value={source} onChange={(event) => setChoice(event.target.value)}>
          <option value="">This episode · exact reconstructed metrics</option>
          {runs.map((item) => <option key={item.id} value={item.id}>{item.name} · training metrics</option>)}
        </select>
      </label>
    </div>
    <p className="muted">Click or drag a graph to seek; the dot marks the replay position. The future (right side) is dimmed.</p>
    {source ? <>
      <p className="muted">Training metrics are batch aggregates, not per-action measurements. The cursor maps parallel environment steps to total training transitions; dots interpolate only between logged samples. Choose the matching run for older recordings without an automatic link.</p>
      {loading && <p role="status">Loading training metrics…</p>}
      {(missing || error) && <p role="alert">{error?.message || "Training metrics not found."}</p>}
      {run && <MetricCharts series={run.series} cursorStep={cursor} onSeek={seekTraining} domain={trainingDomain}
        xLabel="training transitions" stepSize={transitionStep} showCrash={false} />}
    </> : episode && poses ? <div className="charts">
      {EPISODE_METRICS.map((metric) => <MetricChart key={metric.field} metric={metric} series={series}
        cursorStep={step} onSeek={(position) => onSeek(episode.index, position)}
        domain={episodeDomain} xLabel="episode step" />)}
    </div> : <p role="status" className="muted">Select a completed world to inspect its episode graphs.</p>}
  </section>;
}
