import { useEffect, useRef, useState } from "react";
import { DIRECTIONS, interpolatedPoseAt, poseAt } from "./replay.js";

const SHADER = `
struct Camera { eye: vec4f, right: vec4f, up: vec4f, forward: vec4f, projection: vec4f, robot: vec4f, flags: vec4f };
@group(0) @binding(0) var<uniform> camera: Camera;
struct Vertex { @location(0) position: vec3f, @location(1) normal: vec3f, @location(2) color: vec3f, @location(3) kind: f32 };
struct Fragment { @builtin(position) position: vec4f, @location(0) world: vec3f, @location(1) normal: vec3f, @location(2) color: vec3f, @location(3) @interpolate(flat) kind: f32 };
fn project(world: vec3f) -> vec4f {
  let delta = world - camera.eye.xyz;
  let x = dot(delta, camera.right.xyz);
  let y = dot(delta, camera.up.xyz);
  let z = dot(delta, camera.forward.xyz);
  let near = camera.projection.z;
  let far = camera.projection.w;
  if (camera.flags.y > 0.5) {
    return vec4f(x / (camera.projection.x * camera.projection.y), y / camera.projection.y, (z - near) / (far - near), 1.0);
  }
  return vec4f(x / (camera.projection.x * camera.projection.y), y / camera.projection.y, far / (far - near) * z - near * far / (far - near), z);
}
@vertex fn meshVertex(vertex: Vertex) -> Fragment {
  var world = vertex.position;
  if (vertex.kind > 1.5) {
    let angle = camera.robot.w * 1.57079632679;
    world = vec3f(world.x * cos(angle) + world.z * sin(angle), world.y, world.z * cos(angle) - world.x * sin(angle)) + camera.robot.xyz;
  }
  var output: Fragment;
  output.position = project(world);
  output.world = world; output.normal = vertex.normal; output.color = vertex.color; output.kind = vertex.kind;
  return output;
}
@fragment fn meshFragment(input: Fragment) -> @location(0) vec4f {
  if (input.kind > 1.5 && camera.flags.x < 0.5) { discard; }
  var color = input.color;
  if (input.kind < 0.5 && (u32(floor(max(input.world.x, 0.0))) + u32(floor(max(input.world.z, 0.0)))) % 2u != 0u) { color = vec3f(0.35); }
  let diffuse = max(dot(normalize(input.normal), vec3f(-0.4364357805, 0.8728715609, 0.2182178902)), 0.0);
  var light = 0.2 + 0.8 * diffuse;
  if (input.kind > 1.5) { light = 1.0; }
  return vec4f(color * light, 1.0);
}
// Expand explicit wall edges into screen-space ribbons, not triangle wireframes.
@vertex fn edgeVertex(@location(0) start: vec3f, @location(1) end: vec3f,
                      @builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  let corners = array<vec2f, 6>(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1),
                               vec2f(0, -1), vec2f(1, 1), vec2f(0, 1));
  var a = project(start);
  var b = project(end);
  // Clip against the near plane before dividing by w (including behind-camera endpoints).
  if (a.z < 0 && b.z < 0) { return vec4f(2, 2, 2, 1); }
  if (a.z < 0) { a = mix(a, b, a.z / (a.z - b.z)); }
  if (b.z < 0) { b = mix(b, a, b.z / (b.z - a.z)); }
  // flags.zw is the half-stroke width in normalized screen coordinates.
  let direction = (b.xy / b.w - a.xy / a.w) / camera.flags.zw;
  let extent = length(direction);
  if (extent < 0.00001) { return vec4f(2, 2, 2, 1); }
  let normal = vec2f(-direction.y, direction.x) / extent;
  let corner = corners[index];
  let point = mix(a, b, corner.x);
  return vec4f(point.xy + normal * camera.flags.zw * corner.y * point.w, point.z, point.w);
}
@fragment fn edgeFragment() -> @location(0) vec4f {
  return vec4f(0.035, 0.045, 0.06, 1);
}
struct Sky { @builtin(position) position: vec4f, @location(0) uv: vec2f };
@vertex fn skyVertex(@builtin(vertex_index) index: u32) -> Sky {
  let points = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var output: Sky; output.position = vec4f(points[index], 0.99999, 1.0); output.uv = points[index]; return output;
}
@fragment fn skyFragment(input: Sky) -> @location(0) vec4f {
  var direction = camera.forward.xyz;
  if (camera.flags.y < 0.5) {
    direction = normalize(camera.forward.xyz + camera.right.xyz * input.uv.x * camera.projection.x * camera.projection.y + camera.up.xyz * input.uv.y * camera.projection.y);
  }
  let sky = clamp(direction.y * 0.5 + 0.5, 0.0, 1.0);
  return vec4f(vec3f(0.18, 0.25, 0.38) + vec3f(0.22, 0.30, 0.42) * sky, 1.0);
}`;

function geometry(episode) {
  const vertices = [], edges = [], seenEdges = new Set();
  const quad = (points, normal, color, kind) => {
    for (const index of [0, 1, 2, 0, 2, 3]) vertices.push(...points[index], ...normal, ...color, kind);
    if (kind === 1) {
      for (let i = 0; i < 4; i++) {
        const a = points[i], b = points[(i + 1) % 4];
        const aKey = a.join(","), bKey = b.join(",");
        const key = aKey < bKey ? `${aKey}:${bKey}` : `${bKey}:${aKey}`;
        if (!seenEdges.has(key)) { seenEdges.add(key); edges.push(...a, ...b); }
      }
    }
  };
  const { width: w, height: h, wall_height: top } = episode;
  quad([[0, 0, 0], [0, 0, h], [w, 0, h], [w, 0, 0]], [0, 1, 0], [0.55, 0.55, 0.55], 0);
  const wall = [0.75, 0.8, 0.85];
  episode.horizontal_walls.forEach((row, z) => row.forEach((present, x) => {
    if (present) quad([[x, 0, z], [x + 1, 0, z], [x + 1, top, z], [x, top, z]], [0, 0, 1], wall, 1);
  }));
  episode.vertical_walls.forEach((row, z) => row.forEach((present, x) => {
    if (present) quad([[x, 0, z], [x, 0, z + 1], [x, top, z + 1], [x, top, z]], [-1, 0, 0], wall, 1);
  }));
  // Orange heading arrow, visible only in inspection; not part of agent pixels.
  for (const point of [[0, 0.08, 0.34], [-0.19, 0.08, -0.18], [0.19, 0.08, -0.18]]) {
    vertices.push(...point, 0, 1, 0, 1, 0.64, 0.12, 2);
  }
  return { vertices: new Float32Array(vertices), edges: new Float32Array(edges) };
}

function overview(episode) {
  const span = Math.max(episode.width, episode.height, episode.wall_height, 2);
  const position = [episode.width / 2, span * 1.1 + episode.wall_height, -span * 0.65];
  const target = [episode.width / 2, 0, episode.height / 2];
  const delta = target.map((value, index) => value - position[index]);
  return { position, yaw: Math.atan2(delta[0], delta[2]), pitch: Math.atan2(delta[1], Math.hypot(delta[0], delta[2])),
    span: Math.hypot(...delta) * 2 * Math.tan(Math.PI / 6) };
}

export default function ReplayCanvas({ episode, poses, step, playhead, interpolate, perspective, projection, pixelated, resetKey, loading = false }) {
  const host = useRef(null);
  const canvas = useRef(null);
  const current = useRef({ episode, poses, step, playhead, interpolate, perspective, projection, pixelated, resetKey });
  current.current = { episode, poses, step, playhead, interpolate, perspective, projection, pixelated, resetKey };
  const [status, setStatus] = useState("Starting WebGPU…");
  const [error, setError] = useState("");

  useEffect(() => {
    let disposed = false, device, context, depth, vertexBuffer, edgeBuffer, uniformBuffer, observer, frame;
    let free = overview(current.current.episode), lastTime = 0, lastReset = current.current.resetKey;
    let renderedEpisode = null, vertexCount = 0, edgeCount = 0;
    let drag = null;
    const keys = new Set();
    const node = canvas.current;
    const container = host.current;
    const fail = (message) => {
      if (disposed) return;
      cancelAnimationFrame(frame);
      node.dataset.renderer = "unavailable";
      setError(message); setStatus("WebGPU unavailable");
    };
    setError(""); setStatus("Starting WebGPU…");
    const keyDown = (event) => {
      if (current.current.perspective !== "inspection" || event.ctrlKey || event.altKey || event.metaKey) return;
      if (["w", "a", "s", "d", "q", "e", "shift"].includes(event.key.toLowerCase())) {
        event.preventDefault(); keys.add(event.key.toLowerCase());
      }
    };
    const keyUp = (event) => keys.delete(event.key.toLowerCase());
    const blur = () => { keys.clear(); drag = null; };
    const down = (event) => {
      if (event.button !== 0 || current.current.perspective !== "inspection") return;
      node.focus(); node.setPointerCapture(event.pointerId); drag = [event.clientX, event.clientY];
    };
    const move = (event) => {
      if (!drag || current.current.perspective !== "inspection") return;
      free.yaw -= (event.clientX - drag[0]) * 0.005;
      free.pitch = Math.max(-1.54, Math.min(1.54, free.pitch - (event.clientY - drag[1]) * 0.005));
      drag = [event.clientX, event.clientY];
    };
    const up = () => { drag = null; };
    const wheel = (event) => {
      if (current.current.perspective !== "inspection" || current.current.projection !== "orthographic") return;
      event.preventDefault();
      const episode = current.current.episode;
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? container.clientHeight : 1;
      const delta = Math.max(-500, Math.min(500, event.deltaY * unit));
      free.span = Math.max(0.25, Math.min(Math.max(episode.width, episode.height, episode.wall_height, 1) * 32,
        free.span * Math.exp(delta * 0.0015)));
    };
    node.addEventListener("keydown", keyDown); node.addEventListener("keyup", keyUp);
    node.addEventListener("blur", blur); node.addEventListener("pointerdown", down);
    node.addEventListener("pointermove", move); node.addEventListener("pointerup", up);
    node.addEventListener("pointercancel", up); node.addEventListener("lostpointercapture", up);
    node.addEventListener("wheel", wheel, { passive: false });

    const start = async () => {
      try {
        if (!window.isSecureContext || !navigator.gpu) {
          throw new Error("WebGPU needs a supported browser and secure context. Open localhost through an SSH port forward, or use HTTPS. No WebGL fallback is used.");
        }
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error("No WebGPU adapter available. Enable browser GPU support or use a WebGPU-capable device. No WebGL fallback is used.");
        if (disposed) return;
        device = await adapter.requestDevice();
        if (disposed) { device.destroy(); return; }
        device.lost.then((info) => { if (!disposed) fail(`WebGPU device lost: ${info.message || info.reason}. Reload to retry.`); });
        device.addEventListener("uncapturederror", (event) => fail(`WebGPU error: ${event.error.message}`));
        context = node.getContext("webgpu");
        if (!context) throw new Error("This browser could not create a WebGPU canvas.");
        const format = navigator.gpu.getPreferredCanvasFormat();
        context.configure({ device, format, alphaMode: "opaque" });
        uniformBuffer = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const layout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
        const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
        const module = device.createShaderModule({ code: SHADER });
        const mesh = await device.createRenderPipelineAsync({
          layout: pipelineLayout,
          vertex: { module, entryPoint: "meshVertex", buffers: [{ arrayStride: 40, attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" },
            { shaderLocation: 2, offset: 24, format: "float32x3" }, { shaderLocation: 3, offset: 36, format: "float32" },
          ] }] },
          fragment: { module, entryPoint: "meshFragment", targets: [{ format }] },
          primitive: { topology: "triangle-list", cullMode: "none" },
          depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
        });
        if (disposed) return;
        const sky = await device.createRenderPipelineAsync({ layout: pipelineLayout,
          vertex: { module, entryPoint: "skyVertex" }, fragment: { module, entryPoint: "skyFragment", targets: [{ format }] },
          primitive: { topology: "triangle-list" }, depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "always" },
        });
        if (disposed) return;
        const outlines = await device.createRenderPipelineAsync({
          layout: pipelineLayout,
          vertex: { module, entryPoint: "edgeVertex", buffers: [{ arrayStride: 24, stepMode: "instance", attributes: [
            { shaderLocation: 0, offset: 0, format: "float32x3" },
            { shaderLocation: 1, offset: 12, format: "float32x3" },
          ] }] },
          fragment: { module, entryPoint: "edgeFragment", targets: [{ format }] },
          primitive: { topology: "triangle-list", cullMode: "none" },
          // Surface edges pass without writing depth; the small bias avoids z-fighting.
          depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal", depthBias: -2 },
        });
        if (disposed) return;
        const binding = device.createBindGroup({ layout, entries: [{ binding: 0, resource: { buffer: uniformBuffer } }] });
        let dirty = true;
        observer = new ResizeObserver(() => { dirty = true; }); observer.observe(container);
        let previousMode = "", strokeX = 0, strokeY = 0;
        const values = new Float32Array(28);
        const draw = (time) => {
          if (disposed) return;
          try {
            const state = current.current;
            const { episode, poses } = state;
            if (episode !== renderedEpisode) {
              const { vertices, edges } = geometry(episode);
              // Keep the device, pipelines and camera; only upload the next maze.
              if (!vertexBuffer || vertexBuffer.size < vertices.byteLength) {
                vertexBuffer?.destroy();
                vertexBuffer = device.createBuffer({ size: vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
              }
              if (!edgeBuffer || edgeBuffer.size < Math.max(24, edges.byteLength)) {
                edgeBuffer?.destroy();
                edgeBuffer = device.createBuffer({ size: Math.max(24, edges.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
              }
              device.queue.writeBuffer(vertexBuffer, 0, vertices);
              device.queue.writeBuffer(edgeBuffer, 0, edges);
              vertexCount = vertices.length / 10; edgeCount = edges.length / 6;
              renderedEpisode = episode;
            }
            const orthographic = state.perspective === "inspection" && state.projection === "orthographic";
            const projectionName = orthographic ? "orthographic" : "perspective";
            if (node.dataset.projection !== projectionName) node.dataset.projection = projectionName;
            const mode = `${state.perspective}:${state.pixelated}`;
            if (dirty || previousMode !== mode) {
              const { width, height } = container.getBoundingClientRect();
              const square = Math.max(1, Math.floor(Math.min(width, height)));
              const cssWidth = state.perspective === "agent" ? square : Math.max(1, Math.floor(width));
              const cssHeight = state.perspective === "agent" ? square : Math.max(1, Math.floor(height));
              const low = state.perspective === "agent" && state.pixelated;
              const ratio = Math.min(window.devicePixelRatio || 1, 2);
              const limit = device.limits.maxTextureDimension2D;
              const bufferWidth = low ? 64 : Math.min(limit, Math.max(1, Math.round(cssWidth * ratio)));
              const bufferHeight = low ? 64 : Math.min(limit, Math.max(1, Math.round(cssHeight * ratio)));
              if (!depth || node.width !== bufferWidth || node.height !== bufferHeight) {
                if (node.width !== bufferWidth) node.width = bufferWidth;
                if (node.height !== bufferHeight) node.height = bufferHeight;
                depth?.destroy();
                depth = device.createTexture({ size: [bufferWidth, bufferHeight], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT });
              }
              node.style.width = `${cssWidth}px`; node.style.height = `${cssHeight}px`;
              // Two CSS pixels across, independent of zoom and backing resolution.
              strokeX = 2 / cssWidth; strokeY = 2 / cssHeight;
              node.style.imageRendering = low ? "pixelated" : "auto";
              node.dataset.view = state.perspective === "agent" ? (low ? "agent64" : "agent-full") : "inspection";
              previousMode = mode; dirty = false;
            }
            if (state.resetKey !== lastReset) { free = overview(episode); lastReset = state.resetKey; keys.clear(); }
            const delta = Math.min((time - (lastTime || time)) / 1000, 0.05); lastTime = time;
            const pose = state.interpolate ? interpolatedPoseAt(poses, state.playhead.current) : poseAt(poses, state.step);
            let eye, forward;
            if (state.perspective === "agent") {
              const angle = pose.heading * Math.PI / 2;
              const [dx, dz] = Number.isInteger(pose.heading) ? DIRECTIONS[pose.heading] : [Math.sin(angle), Math.cos(angle)];
              eye = [pose.x + 0.5, episode.eye_height, pose.z + 0.5]; forward = [dx, 0, dz];
              keys.clear();
            } else {
              const speed = delta * (keys.has("shift") ? 8 : 3);
              const f = (keys.has("w") ? 1 : 0) - (keys.has("s") ? 1 : 0);
              const r = (keys.has("d") ? 1 : 0) - (keys.has("a") ? 1 : 0);
              free.position[0] += (Math.sin(free.yaw) * f - Math.cos(free.yaw) * r) * speed;
              free.position[2] += (Math.cos(free.yaw) * f + Math.sin(free.yaw) * r) * speed;
              free.position[1] += ((keys.has("e") ? 1 : 0) - (keys.has("q") ? 1 : 0)) * speed;
              eye = free.position;
              forward = [Math.sin(free.yaw) * Math.cos(free.pitch), Math.sin(free.pitch), Math.cos(free.yaw) * Math.cos(free.pitch)];
            }
            // Original camera convention: right = cross(forward, world-up).
            const horizontal = Math.hypot(forward[0], forward[2]);
            const right = [-forward[2] / horizontal, 0, forward[0] / horizontal];
            const upVector = [right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2], right[0] * forward[1] - right[1] * forward[0]];
            values.set([...eye, 0, ...right, 0, ...upVector, 0, ...forward, 0, node.width / node.height,
              orthographic ? free.span / 2 : Math.tan(Math.PI / 6), 0.01,
              Math.max(100, episode.width * 8, episode.height * 8, Math.hypot(...eye) * 4),
              pose.x + 0.5, episode.eye_height, pose.z + 0.5, pose.heading,
              state.perspective === "inspection" ? 1 : 0, orthographic ? 1 : 0,
              strokeX, strokeY]);
            device.queue.writeBuffer(uniformBuffer, 0, values);
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" }],
              depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" } });
            pass.setBindGroup(0, binding); pass.setPipeline(sky); pass.draw(3);
            pass.setPipeline(mesh); pass.setVertexBuffer(0, vertexBuffer); pass.draw(vertexCount);
            if (!(state.perspective === "agent" && state.pixelated)) {
              pass.setPipeline(outlines); pass.setVertexBuffer(0, edgeBuffer); pass.draw(6, edgeCount);
            }
            pass.end();
            device.queue.submit([encoder.finish()]);
            if (node.dataset.renderer !== "webgpu") { node.dataset.renderer = "webgpu"; setStatus("WebGPU ready"); }
            frame = requestAnimationFrame(draw);
          } catch (reason) { fail(reason.message); }
        };
        frame = requestAnimationFrame(draw);
      } catch (reason) { fail(reason.message); }
    };
    start();
    return () => {
      disposed = true; cancelAnimationFrame(frame); observer?.disconnect(); keys.clear();
      node.removeEventListener("keydown", keyDown); node.removeEventListener("keyup", keyUp);
      node.removeEventListener("blur", blur); node.removeEventListener("pointerdown", down); node.removeEventListener("pointermove", move);
      node.removeEventListener("pointerup", up); node.removeEventListener("pointercancel", up); node.removeEventListener("lostpointercapture", up);
      node.removeEventListener("wheel", wheel);
      delete node.dataset.renderer; delete node.dataset.view;
      delete node.dataset.projection;
      depth?.destroy(); vertexBuffer?.destroy(); edgeBuffer?.destroy(); uniformBuffer?.destroy(); context?.unconfigure(); device?.destroy();
    };
  }, []);

  return <div className="replay-viewport" ref={host} aria-busy={loading}>
    <canvas ref={canvas} tabIndex={0} aria-label="Maze reconstruction. Inspection controls: drag to look, W A S D to move, Q down, E up, Shift faster; orthographic wheel zoom." hidden={!!error} />
    <span className="gpu-status" role="status">{loading ? "Loading episode…" : status}</span>
    {error && <div className="gpu-error" role="alert"><h3>Cannot display WebGPU reconstruction</h3><p>{error}</p><p>The timeline and deterministic poses remain available below.</p></div>}
  </div>;
}
