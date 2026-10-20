import { useEffect, useRef, useState } from "react";
import { NavLink, useNavigate, useParams } from "react-router-dom";
import ReplayCanvas from "./ReplayCanvas.jsx";
import ActionHistory from "./ActionHistory.jsx";
import ReplayGraphs from "./ReplayGraphs.jsx";
import EpisodeOverview from "./EpisodeOverview.jsx";
import { ACTION_NAMES, HEADING_NAMES, poseAt, reconstructEpisode } from "./replay.js";

async function fetchJSON(path, signal) {
  const response = await fetch(path, { signal, cache: "no-store" });
  if (!response.ok) throw new Error(`Replay request failed (${response.status}). ${response.status === 404 ? "Recording or episode not found." : "Check the server and refresh."}`);
  return response.json();
}

export default function ReplayView() {
  const { id } = useParams();
  const navigate = useNavigate();
  const [recordings, setRecordings] = useState([]);
  const [metadata, setMetadata] = useState(null);
  const [episodeIndex, setEpisodeIndex] = useState(null);
  const [selected, setSelected] = useState(null);
  const [loading, setLoading] = useState(true);
  const [episodeLoading, setEpisodeLoading] = useState(false);
  const [catalogError, setCatalogError] = useState("");
  const [episodeError, setEpisodeError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [follow, setFollow] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [step, setStep] = useState(0);
  const playhead = useRef(0);
  const pendingSeek = useRef(null);
  const loadedRecording = useRef(null);
  const [interpolate, setInterpolate] = useState(true);
  const [speed, setSpeed] = useState(10);
  const [perspective, setPerspective] = useState("inspection");
  const [projection, setProjection] = useState("perspective");
  const [pixelated, setPixelated] = useState(true);
  const [resetKey, setResetKey] = useState(0);
  const followRef = useRef(follow);
  followRef.current = follow;

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    const load = async () => {
      if (document.hidden) { timer = setTimeout(load, 4000); return; }
      setLoading(true);
      try {
        const [list, detail] = await Promise.all([
          fetchJSON("/api/replays", controller.signal),
          id ? fetchJSON(`/api/replays/${encodeURIComponent(id)}`, controller.signal) : Promise.resolve(null),
        ]);
        if (controller.signal.aborted) return;
        setRecordings(list); setMetadata(detail); setCatalogError("");
        if (!id) {
          const newest = list.find((recording) => recording.episodes > 0);
          if (newest) {
            loadedRecording.current = null;
            pendingSeek.current = null;
            navigate(`/replays/${encodeURIComponent(newest.id)}`, { replace: true });
            return;
          }
        }
        const sameRecording = loadedRecording.current === id;
        loadedRecording.current = id;
        const episodes = detail?.episodes || [];
        setEpisodeIndex((previous) => {
          if (!episodes.length) return null;
          if (followRef.current || !sameRecording) return episodes.at(-1).index;
          return episodes.some((episode) => episode.index === previous) ? previous : episodes.at(-1).index;
        });
      } catch (reason) {
        if (!controller.signal.aborted) setCatalogError(reason.message);
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
          // Only one request per endpoint in flight; no accumulation if the server is slow.
          if (followRef.current) timer = setTimeout(load, 4000);
        }
      }
    };
    load();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [id, refresh, follow, navigate]);

  useEffect(() => {
    const controller = new AbortController();
    setEpisodeError(""); setPlaying(false);
    if (!id || episodeIndex == null || metadata?.id !== id) {
      setSelected(null); setStep(0); playhead.current = 0; setEpisodeLoading(false);
      return () => controller.abort();
    }
    setEpisodeLoading(true);
    fetchJSON(`/api/replays/${encodeURIComponent(id)}/episodes/${episodeIndex}`, controller.signal)
      .then((episode) => {
        const poses = reconstructEpisode(episode);
        if (!controller.signal.aborted) {
          const target = pendingSeek.current;
          const position = target?.recordingId === id && target.index === episode.index
            ? Math.min(episode.actions.length, target.step) : 0;
          playhead.current = position; setStep(position); pendingSeek.current = null;
          setSelected({ episode, poses }); setPlaying(followRef.current && episode.actions.length > 0);
        }
      })
      .catch((reason) => { if (!controller.signal.aborted) setEpisodeError(reason.message); })
      .finally(() => { if (!controller.signal.aborted) setEpisodeLoading(false); });
    return () => controller.abort();
  }, [id, episodeIndex, metadata?.id, refresh]);

  const switchingEpisode = episodeLoading || selected?.episode.index !== episodeIndex;
  useEffect(() => {
    if (!playing || !selected || switchingEpisode) return;
    let frame, previous;
    const advance = (time) => {
      if (previous != null && !document.hidden) {
        playhead.current = Math.min(selected.episode.actions.length,
          playhead.current + Math.min(time - previous, 250) * speed / 1000);
        setStep(Math.floor(playhead.current));
      }
      previous = time; frame = requestAnimationFrame(advance);
    };
    frame = requestAnimationFrame(advance);
    return () => cancelAnimationFrame(frame);
  }, [playing, selected, speed, switchingEpisode]);

  const total = selected?.episode.actions.length || 0;
  useEffect(() => { if (step >= total) setPlaying(false); }, [step, total]);
  useEffect(() => { document.title = id ? `interpret · replay ${id}` : "interpret · replays"; }, [id]);
  const seek = (value) => {
    if (switchingEpisode) return;
    setPlaying(false);
    if (Number.isFinite(value)) {
      playhead.current = Math.max(0, Math.min(total, Math.trunc(value)));
      setStep(playhead.current);
    }
  };
  const episodes = metadata?.id === id ? (metadata?.episodes || []) : [];
  const pose = selected ? poseAt(selected.poses, step) : null;
  const selectEpisode = (index) => {
    if (!episodes.some((episode) => episode.index === index)) return;
    pendingSeek.current = null;
    setFollow(false);
    if (selected?.episode.index === index) seek(0);
    else setPlaying(false);
    setEpisodeIndex(index);
  };
  const seekGraph = (index, position) => {
    if (switchingEpisode) return;
    const entry = episodes.find((item) => item.index === index);
    if (!entry || !Number.isFinite(position)) return;
    const target = Math.max(0, Math.min(entry.steps, Math.round(position)));
    setFollow(false); setPlaying(false);
    if (selected?.episode.index === index) {
      pendingSeek.current = null;
      seek(target);
    } else {
      pendingSeek.current = { recordingId: id, index, step: target };
      setEpisodeIndex(index);
    }
  };

  return <section className="replay-page">
    <div className="top">
      <div><h2>Maze reconstruction</h2><p className="muted">Recorded walls + discrete actions, reconstructed in WebGPU. Not the original rendered pixels.</p></div>
      <button type="button" onClick={() => setRefresh((value) => value + 1)} disabled={loading}>Refresh recordings</button>
    </div>
    <details className="replay-recordings" open={!id}>
      <summary>Recording: {id || "choose a recording"}{episodeIndex != null && ` · Episode ${episodeIndex}`}</summary>
    <div className="replay-catalog">
      <nav aria-label="Recordings" className="recording-list">
        <h3>Recordings</h3>
        {recordings.map((recording) => <NavLink key={recording.id} to={`/replays/${encodeURIComponent(recording.id)}`}
          className={({ isActive }) => `recording-link${isActive ? " active" : ""}`}>
          <strong>{recording.id}</strong><small>{Array.isArray(recording.episodes) ? recording.episodes.length : recording.episodes} completed episodes</small>
        </NavLink>)}
        {loading && <p role="status" className="muted">Loading recordings…</p>}
        {!loading && !recordings.length && !catalogError && <p className="muted">No recordings yet. Enable replay recording during training; only completed episodes appear here.</p>}
      </nav>
      <div className="replay-selection">
        <label className="check-label"><input type="checkbox" checked={follow} onChange={(event) => setFollow(event.target.checked)} /> Follow newest completed episodes</label>
        <small className="muted">{follow ? "Refreshes every 4 seconds while this tab is visible; selects and plays the newest completed world." : "Refresh manually, or enable follow for newly completed worlds."}</small>
      </div>
    </div>
    </details>
    {catalogError && <p role="alert" className="stream-off">{catalogError}</p>}
    {episodeError && <p role="alert" className="stream-off">{episodeError} Use Refresh recordings to retry.</p>}
    {id && !loading && !episodes.length && !catalogError && <p className="muted">This recording has no completed worlds yet.</p>}
    {id && episodes.length > 0 && <EpisodeOverview recordingId={id} entries={episodes}
      episodeIndex={episodeIndex} onSelect={selectEpisode} />}
    {id && episodes.length > 0 && <div className="replay-workspace">
      {selected && <div className="replay-scene">
      <div className="replay-toolbar">
        <label htmlFor="replay-camera">Camera
          <select id="replay-camera" value={perspective} onChange={(event) => setPerspective(event.target.value)}>
            <option value="inspection">Free-fly inspection</option><option value="agent">Reconstructed agent</option>
          </select>
        </label>
        {perspective === "inspection" && <label htmlFor="replay-projection">Projection
          <select id="replay-projection" value={projection} onChange={(event) => setProjection(event.target.value)}>
            <option value="perspective">Perspective</option><option value="orthographic">Orthographic</option>
          </select>
        </label>}
        <button type="button" onClick={() => { setPerspective("inspection"); setResetKey((value) => value + 1); }}>Reset / overview</button>
        <label className="check-label"><input type="checkbox" checked={pixelated} onChange={(event) => setPixelated(event.target.checked)} /> Agent 64×64 pixelated</label>
        <label className="check-label"><input type="checkbox" checked={interpolate} onChange={(event) => setInterpolate(event.target.checked)} /> Interpolate steps</label>
        <span className="muted">Agent camera: FOV 60°, square image; disable 64×64 for full resolution.</span>
      </div>
      <ReplayCanvas episode={selected.episode} poses={selected.poses} step={step} playhead={playhead} interpolate={interpolate} perspective={perspective} projection={projection} pixelated={pixelated} resetKey={resetKey} loading={switchingEpisode && !episodeError} />
      <details className="replay-help"><summary>Camera controls</summary><p>Focus the canvas: <kbd>WASD</kbd> move, <kbd>Q</kbd>/<kbd>E</kbd> down/up, <kbd>Shift</kbd> faster; drag to look. Scroll to zoom in orthographic mode. Orange arrow marks the robot and heading. Camera motion does not change replay state.</p></details>
      <div className="replay-transport" aria-label="Replay playback">
        <button type="button" onClick={() => seek(0)} disabled={switchingEpisode || !step}>First</button>
        <button type="button" aria-label="Previous step" onClick={() => seek(step - 1)} disabled={switchingEpisode || !step}>−1 step</button>
        <button type="button" onClick={() => { if (!playing && step === total) { playhead.current = 0; setStep(0); } setPlaying(!playing); }} disabled={switchingEpisode || !total}>{playing ? "Pause" : "Play"}</button>
        <button type="button" aria-label="Next step" onClick={() => seek(step + 1)} disabled={switchingEpisode || step === total}>+1 step</button>
        <button type="button" onClick={() => seek(total)} disabled={switchingEpisode || step === total}>Last</button>
        <label htmlFor="replay-speed">Speed
          <select id="replay-speed" value={speed} onChange={(event) => setSpeed(Number(event.target.value))}>
            {[1, 2, 5, 10, 30, 60, 120].map((value) => <option key={value} value={value}>{value} steps/s</option>)}
          </select>
        </label>
        <label htmlFor="replay-step">Exact step
          <input id="replay-step" type="number" min={0} max={total} step={1} value={step} disabled={switchingEpisode} onChange={(event) => seek(event.target.valueAsNumber)} />
        </label>
        <span>/ {total}</span>
      </div>
      <label className="scrub-label" htmlFor="replay-scrubber">Step timeline (0 is spawn; each action produces the next step)</label>
      <input id="replay-scrubber" type="range" min={0} max={total} value={step} disabled={switchingEpisode} onChange={(event) => seek(Number(event.target.value))} />
      <p className="pose-status" role="status">Step {step}: cell ({pose.x}, {pose.z}), heading {HEADING_NAMES[pose.heading]} · {step ? `${ACTION_NAMES[selected.episode.actions[step - 1]]}${pose.blocked ? " — blocked by wall or boundary" : ""}` : "Initial spawn"}</p>
      </div>}
      <div className="replay-insights">
        <ReplayGraphs recordingId={id} entries={episodes} episodeIndex={selected?.episode.index ?? episodeIndex}
          episode={selected?.episode} poses={selected?.poses} step={step} onSeek={seekGraph} />
        {selected && <ActionHistory episode={selected.episode} poses={selected.poses} step={step} onSeek={seek} />}
      </div>
    </div>}
  </section>;
}
