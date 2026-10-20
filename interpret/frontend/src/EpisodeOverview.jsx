import { useEffect, useMemo, useState } from "react";
import { MetricChart } from "./MetricCharts.jsx";

const EPISODE_METRICS = [
  { field: "episode_return", label: "episode return", color: "#e0a23a", digits: 3 },
  { field: "cells_explored", label: "explored cells", color: "#6ec8b8", digits: 0 },
  { field: "crashes", label: "collisions", color: "#e07a5f", digits: 0 },
  { field: "steps", label: "action count", color: "#7eb6d6", digits: 0 },
];

export default function EpisodeOverview({ recordingId, entries, episodeIndex, onSelect }) {
  const [field, setField] = useState("episode_return");
  const [summary, setSummary] = useState(null);

  useEffect(() => {
    if (!recordingId) return;
    const controller = new AbortController();
    setSummary((previous) => ({
      recordingId,
      episodes: previous?.recordingId === recordingId ? previous.episodes : [],
      loading: true,
      error: "",
    }));
    const load = async () => {
      try {
        const response = await fetch(`/api/replays/${encodeURIComponent(recordingId)}/metrics`, {
          signal: controller.signal,
          cache: "no-store",
        });
        if (!response.ok) {
          throw new Error(`Episode metrics request failed (${response.status}). ${response.status === 404 ? "Recording not found." : "Check the server."}`);
        }
        const result = await response.json();
        if (!controller.signal.aborted) {
          setSummary({ recordingId, episodes: result.episodes, loading: false, error: "" });
        }
      } catch (reason) {
        if (!controller.signal.aborted) {
          setSummary((previous) => ({
            recordingId,
            episodes: previous?.recordingId === recordingId ? previous.episodes : [],
            loading: false,
            error: reason.message,
          }));
        }
      }
    };
    load();
    return () => controller.abort();
  }, [recordingId, entries]);

  const currentSummary = summary?.recordingId === recordingId ? summary : null;
  const metric = EPISODE_METRICS.find((item) => item.field === field);
  const series = useMemo(() => {
    const byIndex = new Map((currentSummary?.episodes || []).map((episode) => [episode.index, episode]));
    return entries.map((entry, ordinal) => ({
      ...byIndex.get(entry.index),
      step: ordinal,
      steps: entry.steps,
    }));
  }, [entries, currentSummary?.episodes]);
  const ordinal = useMemo(() => entries.findIndex((entry) => entry.index === episodeIndex), [entries, episodeIndex]);
  const loading = Boolean(recordingId) && (!currentSummary || currentSummary.loading);
  const hasValues = series.some((point) => Number.isFinite(point[field]));
  const selectOrdinal = (position) => {
    if (!entries.length || !Number.isFinite(position)) return;
    const index = Math.max(0, Math.min(entries.length - 1, Math.round(position)));
    onSelect(entries[index].index);
  };

  return <section className="episode-overview" aria-label="Episode overview">
    <div className="episode-overview-heading">
      <h3>Episode overview</h3>
      <label htmlFor="replay-episode-metric">Metric
        <select id="replay-episode-metric" value={field} onChange={(event) => setField(event.target.value)}>
          {EPISODE_METRICS.map((item) => <option key={item.field} value={item.field}>{item.label}</option>)}
        </select>
      </label>
      <output htmlFor="replay-episode-slider">
        {ordinal >= 0 ? `Episode ${episodeIndex} · ${ordinal + 1} of ${entries.length}`
          : entries.length ? "No episode selected" : "No completed episodes"}
      </output>
    </div>
    <div className="episode-overview-chart">
      {!entries.length ? <p className="muted">No completed episodes in this recording.</p> : <>
        {hasValues ? <MetricChart metric={metric} series={series}
          cursorStep={ordinal >= 0 ? ordinal : null} onSeek={selectOrdinal}
          domain={[0, Math.max(1, entries.length - 1)]} xLabel="episode position (0-based)" />
          : loading ? <p role="status" className="muted">Loading episode metrics…</p>
            : !currentSummary?.error && <p className="muted">No {metric.label} data available.</p>}
        {loading && hasValues && <p role="status" className="muted">Refreshing episode metrics…</p>}
      </>}
      {currentSummary?.error && <p role="alert">{currentSummary.error} Use Refresh recordings to retry.</p>}
    </div>
    <div className="episode-overview-slider">
      <label htmlFor="replay-episode-slider">Episode</label>
      <input id="replay-episode-slider" type="range" min="0" max={Math.max(0, entries.length - 1)} step="1"
        value={ordinal >= 0 ? ordinal : 0} disabled={!entries.length}
        aria-valuetext={ordinal >= 0 ? `Episode ${episodeIndex}, ${ordinal + 1} of ${entries.length}` : "No episode selected"}
        onChange={(event) => selectOrdinal(Number(event.target.value))} />
    </div>
  </section>;
}
