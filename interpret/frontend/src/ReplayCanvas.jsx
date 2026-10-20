import { useEffect, useRef, useState } from "react";
import {
  AmbientLight, BufferGeometry, Color, DataTexture, DirectionalLight, DoubleSide,
  Float32BufferAttribute, Line2NodeMaterial, Mesh, MeshBasicMaterial, MeshLambertMaterial,
  NearestFilter, OrthographicCamera, PerspectiveCamera, PlaneGeometry, Raycaster, RepeatWrapping,
  Scene, SRGBColorSpace, Vector2, Vector3, WebGPURenderer,
} from "three/webgpu";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineSegments2 } from "three/addons/lines/webgpu/LineSegments2.js";
import { interpolatedPoseAt, poseAt, rewardStrength } from "./replay.js";
import { createTileRewardStats } from "./tileRewards.js";

function wallGeometry(episode) {
  const positions = [], edges = [], seen = new Set();
  const quad = (points) => {
    for (const index of [0, 1, 2, 0, 2, 3]) positions.push(...points[index]);
    // Only wall perimeters: no triangle diagonals or duplicate shared edges.
    for (let i = 0; i < 4; i++) {
      const a = points[i], b = points[(i + 1) % 4];
      const key = [a.join(","), b.join(",")].sort().join(":");
      if (!seen.has(key)) { seen.add(key); edges.push(...a, ...b); }
    }
  };
  const top = episode.wall_height;
  episode.horizontal_walls.forEach((row, z) => row.forEach((present, x) => {
    if (present) quad([[x, 0, z], [x + 1, 0, z], [x + 1, top, z], [x, top, z]]);
  }));
  episode.vertical_walls.forEach((row, z) => row.forEach((present, x) => {
    if (present) quad([[x, 0, z], [x, 0, z + 1], [x, top, z + 1], [x, top, z]]);
  }));
  const walls = new BufferGeometry();
  walls.setAttribute("position", new Float32BufferAttribute(positions, 3));
  walls.computeVertexNormals();
  return { walls, edges: new LineSegmentsGeometry().setPositions(edges) };
}

function overview(episode) {
  const span = Math.max(episode.width, episode.height, episode.wall_height, 2);
  const position = new Vector3(episode.width / 2, span * 1.1 + episode.wall_height, -span * 0.65);
  const delta = new Vector3(episode.width / 2, 0, episode.height / 2).sub(position);
  return { position, yaw: Math.atan2(delta.x, delta.z), pitch: Math.atan2(delta.y, Math.hypot(delta.x, delta.z)),
    span: delta.length() * 2 * Math.tan(Math.PI / 6) };
}

export default function ReplayCanvas({ episode, poses, step, playhead, interpolate, perspective, projection, pixelated, resetKey, loading = false }) {
  const host = useRef(null);
  const canvas = useRef(null);
  const tooltip = useRef(null);
  const current = useRef(null);
  current.current = { episode, poses, step, playhead, interpolate, perspective, projection, pixelated, resetKey };
  const [status, setStatus] = useState("Starting WebGPU…");
  const [error, setError] = useState("");
  const [hover, setHover] = useState(null);

  useEffect(() => {
    const node = canvas.current, container = host.current;
    const events = new AbortController(), keys = new Set(), target = new Vector3();
    let disposed = false, failed = false, initialized = false, renderer, frame, drag = null;
    let free = overview(current.current.episode), lastTime = 0, lastReset = current.current.resetKey;
    let renderedEpisode = null, sizedWidth = 0, sizedHeight = 0, sizedRatio = 0;
    let width = container.clientWidth, height = container.clientHeight;
    const pointer = new Vector2(), raycaster = new Raycaster(), hits = [];
    let mouse = null, shownHover = null, tileStats, rewardTexture, heatmapDirty = true;
    const theme = getComputedStyle(container);
    const palette = ["--reward-zero", "--green", "--danger"].map((name) => {
      const hex = new Color(theme.getPropertyValue(name).trim()).getHex();
      return [hex >> 16, (hex >> 8) & 255, hex & 255];
    });
    const observer = new ResizeObserver(([entry]) => {
      width = Math.max(1, Math.floor(entry.contentRect.width));
      height = Math.max(1, Math.floor(entry.contentRect.height));
    });
    observer.observe(container);
    const fail = (message) => {
      if (disposed) return;
      failed = true; cancelAnimationFrame(frame);
      node.dataset.renderer = "unavailable";
      setError(message); setStatus("WebGPU unavailable");
    };
    setError(""); setStatus("Starting WebGPU…");

    const handlers = {
      keydown(event) {
        if (current.current.perspective !== "inspection" || event.ctrlKey || event.altKey || event.metaKey) return;
        const key = event.key.toLowerCase();
        if (["w", "a", "s", "d", "q", "e", "shift"].includes(key)) { event.preventDefault(); keys.add(key); }
      },
      keyup(event) { keys.delete(event.key.toLowerCase()); },
      blur() { keys.clear(); drag = null; mouse = null; },
      pointerdown(event) {
        if (event.button !== 0 || current.current.perspective !== "inspection") return;
        node.focus(); node.setPointerCapture(event.pointerId); drag = [event.clientX, event.clientY];
      },
      pointermove(event) {
        mouse = { x: event.clientX, y: event.clientY };
        if (!drag || current.current.perspective !== "inspection") return;
        free.yaw -= (event.clientX - drag[0]) * 0.005;
        free.pitch = Math.max(-1.54, Math.min(1.54, free.pitch - (event.clientY - drag[1]) * 0.005));
        drag = [event.clientX, event.clientY];
      },
      pointerup() { drag = null; },
      pointercancel() { drag = null; },
      lostpointercapture() { drag = null; },
      pointerleave() { mouse = null; },
    };
    for (const [type, handler] of Object.entries(handlers)) node.addEventListener(type, handler, { signal: events.signal });
    node.addEventListener("wheel", (event) => {
      if (current.current.perspective !== "inspection" || current.current.projection !== "orthographic") return;
      event.preventDefault();
      const episode = current.current.episode;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? height : 1;
      const delta = Math.max(-500, Math.min(500, event.deltaY * unit));
      free.span = Math.max(0.25, Math.min(Math.max(episode.width, episode.height, episode.wall_height, 1) * 32,
        free.span * Math.exp(delta * 0.0015)));
    }, { passive: false, signal: events.signal });

    const scene = new Scene();
    scene.background = new Color(0x405984);
    const light = new DirectionalLight(0xffffff, 0.8);
    light.position.set(-2, 4, 1);
    scene.add(new AmbientLight(0xffffff, 0.2), light);
    const checker = new DataTexture(new Uint8Array([
      140, 140, 140, 255, 89, 89, 89, 255, 89, 89, 89, 255, 140, 140, 140, 255,
    ]), 2, 2);
    checker.wrapS = checker.wrapT = RepeatWrapping;
    checker.magFilter = checker.minFilter = NearestFilter;
    checker.colorSpace = SRGBColorSpace; checker.needsUpdate = true;
    const floor = new Mesh(new PlaneGeometry(1, 1), new MeshLambertMaterial({ map: checker, side: DoubleSide }));
    floor.name = "floor"; floor.rotation.x = -Math.PI / 2;
    const walls = new Mesh(new BufferGeometry(), new MeshLambertMaterial({ color: 0xbfccd9, side: DoubleSide }));
    walls.name = "walls";
    const outlines = new LineSegments2(new LineSegmentsGeometry(), new Line2NodeMaterial({
      color: 0x090c0f, linewidth: 2, worldUnits: false, depthWrite: false,
      polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1,
    }));
    outlines.name = "wall outlines"; outlines.renderOrder = 1;
    const arrow = new BufferGeometry().setAttribute("position", new Float32BufferAttribute([
      0, 0.08, 0.34, -0.19, 0.08, -0.18, 0.19, 0.08, -0.18,
    ], 3));
    const robot = new Mesh(arrow, new MeshBasicMaterial({ color: 0xffa31f, side: DoubleSide }));
    robot.name = "robot";
    scene.add(floor, walls, outlines, robot);
    const perspectiveCamera = new PerspectiveCamera(60, 1, 0.01, 100);
    const orthographicCamera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 100);
    const pickables = [walls, floor];
    const clearHover = () => {
      if (shownHover) { shownHover = null; setHover(null); }
    };
    const updateHeatmap = () => {
      let min = 0, max = 0;
      for (const average of tileStats.averages) { min = Math.min(min, average); max = Math.max(max, average); }
      const pixels = rewardTexture.image.data;
      for (let cell = 0; cell < tileStats.averages.length; cell++) {
        const strength = rewardStrength(tileStats.averages[cell], min, max);
        const color = palette[strength < 0 ? 2 : 1], weight = Math.abs(strength);
        for (let channel = 0; channel < 3; channel++) {
          pixels[cell * 4 + channel] = Math.round(palette[0][channel] + (color[channel] - palette[0][channel]) * weight);
        }
        pixels[cell * 4 + 3] = 255;
      }
      rewardTexture.needsUpdate = true; heatmapDirty = false;
    };
    const updateHover = (camera, agent) => {
      if (!mouse || drag || agent) { clearHover(); return; }
      const rect = node.getBoundingClientRect();
      pointer.set((mouse.x - rect.left) / rect.width * 2 - 1, 1 - (mouse.y - rect.top) / rect.height * 2);
      if (Math.abs(pointer.x) > 1 || Math.abs(pointer.y) > 1) { clearHover(); return; }
      raycaster.setFromCamera(pointer, camera);
      raycaster.near = camera.near; raycaster.far = camera.far;
      hits.length = 0; raycaster.intersectObjects(pickables, false, hits);
      const hit = hits[0], episode = renderedEpisode;
      // Do not inspect floor tiles hidden behind walls.
      if (!hit || hit.object !== floor) { clearHover(); return; }
      const x = Math.floor(hit.point.x), z = Math.floor(hit.point.z);
      if (x < 0 || x >= episode.width || z < 0 || z >= episode.height) { clearHover(); return; }
      const cell = z * episode.width + x;
      const bounds = container.getBoundingClientRect();
      const tooltipWidth = tooltip.current?.offsetWidth ?? 216, tooltipHeight = tooltip.current?.offsetHeight ?? 156;
      const left = Math.max(8, Math.min(mouse.x - bounds.left + 12, width - tooltipWidth - 8));
      const top = Math.max(8, Math.min(mouse.y - bounds.top + 12, height - tooltipHeight - 8));
      if (shownHover?.episode === episode && shownHover.cell === cell && shownHover.step === tileStats.step &&
          shownHover.left === left && shownHover.top === top) return;
      shownHover = { episode, cell, x, z, left, top, step: tileStats.step, average: tileStats.averages[cell],
        total: tileStats.totals[cell], samples: tileStats.samples[cell], crashes: tileStats.crashes[cell], visits: tileStats.visits[cell] };
      setHover(shownHover);
    };
    const updateEpisode = (episode, poses) => {
      const geometry = wallGeometry(episode);
      walls.geometry.dispose(); walls.geometry = geometry.walls;
      outlines.geometry.dispose(); outlines.geometry = geometry.edges;
      floor.scale.set(episode.width, episode.height, 1);
      floor.position.set(episode.width / 2, 0, episode.height / 2);
      checker.repeat.set(episode.width / 2, -episode.height / 2); checker.offset.y = episode.height / 2;
      clearHover();
      // One nearest-filtered texel per cell, with row zero at world z = 0.
      rewardTexture?.dispose();
      rewardTexture = new DataTexture(new Uint8Array(episode.width * episode.height * 4), episode.width, episode.height);
      rewardTexture.magFilter = rewardTexture.minFilter = NearestFilter;
      rewardTexture.colorSpace = SRGBColorSpace;
      rewardTexture.repeat.y = -1; rewardTexture.offset.y = 1;
      tileStats = createTileRewardStats(poses, episode.height); heatmapDirty = true;
      renderedEpisode = episode;
    };

    const start = async () => {
      try {
        if (!window.isSecureContext || !navigator.gpu) throw new Error("WebGPU requires a supported browser over HTTPS or localhost.");
        renderer = new WebGPURenderer({ canvas: node, alpha: false, antialias: true });
        await renderer.init(); initialized = true;
        if (disposed) { await renderer.dispose(); initialized = false; return; }
        if (!renderer.backend.isWebGPUBackend) throw new Error("This browser could not initialize WebGPU. A WebGL fallback is not used.");
        renderer.onDeviceLost = (info) => fail(`WebGPU device lost: ${info.message || info.reason}. Reload to retry.`);
        updateEpisode(current.current.episode, current.current.poses);
        await renderer.compileAsync(scene, perspectiveCamera);
        const maxSize = renderer.backend.device.limits.maxTextureDimension2D;
        const draw = (time) => {
          if (disposed || failed) return;
          try {
            const state = current.current, { episode, poses } = state;
            if (episode !== renderedEpisode) updateEpisode(episode, poses);
            const changed = tileStats.seek(state.step);
            if (heatmapDirty || changed) updateHeatmap();
            if (state.resetKey !== lastReset) { free = overview(episode); lastReset = state.resetKey; keys.clear(); }
            const agent = state.perspective === "agent", lowResolution = agent && state.pixelated;
            const orthographic = !agent && state.projection === "orthographic";
            floor.material.map = agent ? checker : rewardTexture;
            const cssWidth = Math.max(1, agent ? Math.min(width, height) : width);
            const cssHeight = Math.max(1, agent ? cssWidth : height);
            const renderWidth = lowResolution ? 64 : cssWidth, renderHeight = lowResolution ? 64 : cssHeight;
            const ratio = lowResolution ? 1 : Math.min(window.devicePixelRatio || 1, 2, maxSize / Math.max(renderWidth, renderHeight));
            // Three's resize APIs clear the canvas even for unchanged dimensions.
            if (renderWidth !== sizedWidth || renderHeight !== sizedHeight || ratio !== sizedRatio) {
              renderer.setDrawingBufferSize(renderWidth, renderHeight, ratio);
              sizedWidth = renderWidth; sizedHeight = renderHeight; sizedRatio = ratio;
            }
            const styleWidth = `${cssWidth}px`, styleHeight = `${cssHeight}px`;
            if (node.style.width !== styleWidth) node.style.width = styleWidth;
            if (node.style.height !== styleHeight) node.style.height = styleHeight;
            const imageRendering = lowResolution ? "pixelated" : "auto";
            if (node.style.imageRendering !== imageRendering) node.style.imageRendering = imageRendering;
            const view = agent ? lowResolution ? "agent64" : "agent-full" : "inspection";
            const cameraProjection = orthographic ? "orthographic" : "perspective";
            if (node.dataset.view !== view) node.dataset.view = view;
            if (node.dataset.projection !== cameraProjection) node.dataset.projection = cameraProjection;

            const delta = Math.min((time - (lastTime || time)) / 1000, 0.05); lastTime = time;
            const pose = state.interpolate ? interpolatedPoseAt(poses, state.playhead.current) : poseAt(poses, state.step);
            const camera = orthographic ? orthographicCamera : perspectiveCamera;
            if (agent) {
              const angle = pose.heading * Math.PI / 2;
              camera.position.set(pose.x + 0.5, episode.eye_height, pose.z + 0.5);
              target.set(Math.sin(angle), 0, Math.cos(angle)); keys.clear();
            } else {
              const speed = delta * (keys.has("shift") ? 8 : 3);
              const forward = Number(keys.has("w")) - Number(keys.has("s"));
              const right = Number(keys.has("d")) - Number(keys.has("a"));
              free.position.x += (Math.sin(free.yaw) * forward - Math.cos(free.yaw) * right) * speed;
              free.position.z += (Math.cos(free.yaw) * forward + Math.sin(free.yaw) * right) * speed;
              free.position.y += (Number(keys.has("e")) - Number(keys.has("q"))) * speed;
              camera.position.copy(free.position);
              target.set(Math.sin(free.yaw) * Math.cos(free.pitch), Math.sin(free.pitch), Math.cos(free.yaw) * Math.cos(free.pitch));
            }
            camera.lookAt(target.add(camera.position));
            const aspect = cssWidth / cssHeight;
            const far = Math.max(100, episode.width * 8, episode.height * 8, camera.position.length() * 4);
            if (orthographic) {
              const zoom = 2 / free.span;
              if (camera.right !== aspect || camera.zoom !== zoom || camera.far !== far) {
                camera.left = -aspect; camera.right = aspect; camera.zoom = zoom; camera.far = far;
                camera.updateProjectionMatrix();
              }
            } else if (camera.aspect !== aspect || camera.far !== far) {
              camera.aspect = aspect; camera.far = far; camera.updateProjectionMatrix();
            }
            robot.visible = !agent; outlines.visible = !lowResolution;
            robot.position.set(pose.x + 0.5, episode.eye_height, pose.z + 0.5);
            robot.rotation.y = pose.heading * Math.PI / 2;
            renderer.render(scene, camera);
            updateHover(camera, agent);
            if (node.dataset.renderer !== "webgpu") { node.dataset.renderer = "webgpu"; setStatus("WebGPU ready · Three.js"); }
            frame = requestAnimationFrame(draw);
          } catch (reason) { fail(reason.message); }
        };
        if (!disposed && !failed) frame = requestAnimationFrame(draw);
      } catch (reason) { fail(reason.message); }
    };
    start();
    return () => {
      disposed = true; cancelAnimationFrame(frame); observer.disconnect(); events.abort(); keys.clear();
      delete node.dataset.renderer; delete node.dataset.view; delete node.dataset.projection;
      scene.traverse((object) => { object.geometry?.dispose(); object.material?.dispose(); });
      checker.dispose(); rewardTexture?.dispose();
      if (initialized) { initialized = false; void renderer.dispose(); }
    };
  }, []);

  return <div className="replay-viewport" ref={host} aria-busy={loading}>
    <canvas ref={canvas} tabIndex={0} aria-label="Maze reconstruction. Inspection controls: drag to look, W A S D to move, Q down, E up, Shift faster; orthographic wheel zoom." hidden={!!error} />
    <span className="gpu-status" role="status">{loading ? "Loading episode…" : status}</span>
    {perspective === "inspection" && !error && <div className="tile-legend" aria-label="Tile reward colors">
      Average reward through step {step}: <span className="reward-negative">negative</span> · <span className="reward-neutral">zero / no actions</span> · <span className="reward-positive">positive</span>
    </div>}
    {hover && hover.episode === episode && perspective === "inspection" && !error && !loading &&
      <div ref={tooltip} className="tile-tooltip" role="tooltip" style={{ left: hover.left, top: hover.top }}>
        <strong>Cell ({hover.x}, {hover.z}) · step {hover.step}</strong>
        <dl>
          <dt>Average reward</dt><dd>{hover.samples ? hover.average.toFixed(3) : "—"}</dd>
          <dt>Cumulative reward</dt><dd>{hover.total.toFixed(3)}</dd>
          <dt>Crashes</dt><dd>{hover.crashes}</dd>
          <dt>Visits</dt><dd>{hover.visits}</dd>
          <dt>Reward samples</dt><dd>{hover.samples}</dd>
        </dl>
      </div>}
    {error && <div className="gpu-error" role="alert"><h3>Cannot display WebGPU reconstruction</h3><p>{error}</p><p>The timeline and deterministic poses remain available below.</p></div>}
  </div>;
}
