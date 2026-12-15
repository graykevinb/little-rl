# rl-robot

Triangle ray tracing with tinygrad **Tensor operations** and **TinyJit**, accelerated on Metal and CUDA by a custom **BVH closest-hit query**. Default output is **128×128 RGB8**. Ray generation and shading remain Tensor code; traversal and triangle intersection use a shared handwritten kernel compiled for the selected backend and wrapped as a custom PROGRAM UOp. No hardware ray tracing API is used. Other backends use the Tensor intersection path.

## Run

```sh
uv sync
uv run main.py                         # writes render.png using the Python demo
uv run main.py --maze 16 12 --seed 42 --batch-size 8 --output mazes.png
uv run main.py --benchmark             # 1,000 timed frames after 10 warmup frames
uv run main.py --benchmark --frames 10000
uv run main.py --maze 16 12 --seed 42 --batch-size 8 --benchmark
uv run main.py --width 256 --height 128 --device METAL
uv run main.py --device CUDA --intersection bvh --maze 8 8 --batch-size 8 --width 64 --height 64 --output cuda-mazes.png
uv run main.py --device CPU
uv run main.py --intersection bvh --benchmark
BEAM=2 JITBEAM=2 uv run main.py --intersection bvh --benchmark
JIT=2 BEAM=2 JITBEAM=2 uv run main.py --intersection tensor --benchmark
uv run python -m unittest discover -s tests -v
```

The benchmark excludes scene generation, triangulation, BVH construction, scene upload/precomputation, camera setup, ray precomputation, compilation, JIT capture, CPU readback, and PNG encoding. It synchronizes the device before and after the timed loop and reports FPS, amortized milliseconds/frame, and megapixels/second. It repeatedly renders a fixed camera: rendering throughput, not end-to-end observation latency or a varying-camera workload.

## In-memory Python scenes

Scene descriptors are Python dictionaries passed to `sim.scene.lower_scene`.
There is no text parser, scene-file loading, or `--scene` flag. Named materials,
reusable objects, groups, primitives, and instance transforms retain their existing
lowering semantics; no generated environment is written to disk.

```python
from sim.scene import lower_scene

mesh = lower_scene({
    "materials": {
        "red": {"color": [0.9, 0.2, 0.1]},
        "floor": {"color": [0.65, 0.65, 0.65],
                  "checker_color": [0.35, 0.35, 0.35], "checker_scale": 1.0},
    },
    "objects": {
        "ball": {"type": "sphere", "radius": 0.5, "material": "red"},
        "assembly": {"type": "group", "children": [
            {"type": "box", "size": [1, 0.5, 1], "material": "red",
             "translate": [0, 0.25, 0]},
            {"object": "ball", "translate": [0, 1, 0]},
        ]},
    },
    "nodes": [
        {"object": "assembly", "translate": [-1, 0, 0], "rotate": [0, 30, 0]},
        {"object": "assembly", "translate": [1, 0, 0], "scale": [0.75]*3},
        {"type": "quad", "material": "floor",
         "vertices": [[-10, 0, -10], [-10, 0, 10], [10, 0, 10], [10, 0, -10]]},
    ],
})
```

### Descriptor contract

Root fields `materials`, `objects`, and `nodes` are optional; an empty scene renders the sky. Unknown fields, invalid numbers, missing materials, unknown references, cycles (including unused object definitions), singular transforms, and degenerate geometry raise `ValueError` with a descriptor location.

| Node | Geometry fields | Lowering |
| --- | --- | --- |
| `type = "quad"` | `vertices`: four coplanar perimeter vertices, convex or concave | Two triangles; winding follows the perimeter |
| `type = "box"` | Positive `size = [x, y, z]`; optional `center`, default zero | Rectangular prism, 12 outward-facing triangles |
| `type = "sphere"` | Positive `radius`; optional `center`, default zero; `segments >= 3`, default 16; `rings >= 2`, default 8 | UV sphere, `2 * segments * (rings - 1)` triangles, smooth vertex normals |
| `type = "group"` | `children`: array of nodes | Recursively composes children |
| `object = "name"` | Named object reference, no `type` or geometry fields | Expands the referenced node with instance transforms/material |

Every node accepts `translate`, `rotate`, and `scale`, each a three-component vector. Rotation is in **degrees**, applied X, then Y, then Z. Local transforms are `T @ Rz @ Ry @ Rx @ S`; world transforms are `parent @ local`. Scale defaults to ones, translation/rotation to zero. Nonuniform and negative nonzero scales are supported: smooth normals use inverse transpose, and mirrored winding is corrected. All positions/normals are baked into world-space triangles before rendering.

Each primitive needs a `material`, either directly or through a group/reference override. An explicitly material-bearing group/reference overrides **all** descendant materials; the outermost override wins. Otherwise a primitive's own material applies. This allows recoloring reusable objects without modifying their definitions. Groups hold Python `children` lists or tuples.

Materials require linear `color = [r, g, b]`, each component in `[0, 1]`. Optional `checker_color` and positive `checker_scale` define a checker using world-space `floor(x / scale) + floor(z / scale)` parity; checkers are not object-local textures.

`sim.scene.demo_scene()` constructs a reusable unit sphere instanced three times inside a group, plus a checker quad. It lowers to **674 triangles**. The ground is a finite 2,000×2,000 quad at `y=0`; sphere silhouettes follow their tessellation.

## Simulation API

```python
from sim.renderer import RayTracer
from sim.scene import demo_scene

mesh = demo_scene()
renderer = RayTracer(scenes=(mesh,))
camera = renderer.camera(eyes=[(3.2, 2.2, 4.0)], targets=[(0.0, 0.6, 0.0)])
image = renderer.render(camera)  # realized uint8 Tensor: (1, 128, 128, 3)
# Keep image on the device for subsequent tinygrad operations.
pixels = image.data().tobytes()  # explicit synchronized CPU readback
```

`lower_scene(descriptor)` accepts an in-memory Python dictionary. `Triangle` and `TriangleMesh` in `sim.scene` allow direct mesh construction; direct callers must supply valid triangle/material data and unit vertex normals when present.

`RayTracer` always renders a batch, including a single scene. `camera()` creates a realized float32 `(B, 4, 3)` tensor containing eye/right/up/forward for each member. Camera values are dynamic JIT inputs: new cameras do not require rebuilding the renderer. Scene geometry, batch size, resolution, and FOV are fixed at construction. `render()` enqueues device work; use `synchronize()` when timing completion.

On the Metal BVH path, `sim/metal_replay.py` queues the existing captured graph without a per-frame CPU wait when input bindings are unchanged. Switching camera buffers waits for the last use before rebinding the indirect-command buffer. GPU updates to an existing camera buffer remain ordered with rendering on the same device queue. New CPU camera uploads and image readback can still synchronize through tinygrad; fixed-camera throughput is not a changing-camera latency guarantee.

Retained command buffers are capped at 1,024; hitting the cap synchronizes and releases the batch. Profiling and graphs with symbolic launch parameters retain standard tinygrad replay. This is a renderer-local integration with pinned tinygrad internals, not a global backend patch. It does not change the BVH shader or Tensor ray generation/shading.

`RayTracer(..., intersection="auto")` selects `"bvh"` on Metal/CUDA and `"tensor"` elsewhere. Select `"tensor"` explicitly to use the brute-force reference implementation. `"bvh"` requires Metal or CUDA. The CLI exposes the same choice via `--intersection`.

**Output lifetime:** TinyJit reuses output storage on replay. Consume each frame before the next render, or use `image.clone().realize()` to keep an independent frame. A renderer instance is not reentrant.

### Independent scene batches

`RayTracer` accepts a nonempty sequence of independent `TriangleMesh` values via `scenes=`. Each scene owns its geometry, materials, BVH root/range, and camera. World coordinates may overlap: rays cannot intersect another batch member. Triangle counts may differ, including empty scenes; geometry is packed without padding to the largest scene.

```python
from sim.renderer import RayTracer
from sim.scene import demo_scene, lower_scene

scenes = [
    demo_scene(),
    lower_scene({
        "materials": {"red": {"color": [1.0, 0.0, 0.0]}},
        "nodes": [{"type": "box", "center": [0.0, 1.0, 0.0],
                   "size": [2.0, 2.0, 2.0], "material": "red"}],
    }),
]
renderer = RayTracer(scenes=scenes)
cameras = renderer.camera(
    eyes=[(3.2, 2.2, 4.0), (0.0, 1.0, 3.0)],
    targets=[(0.0, 0.6, 0.0), (0.0, 1.0, 0.0)],
)
images = renderer.render(cameras)  # RGB8 Tensor: (2, 128, 128, 3)
```

`camera(eyes=None, targets=None, ups=None)` uploads float32 `(B, 4, 3)` frames; each supplied sequence must have exactly `B` vectors. Defaults use eye `(3.2, 2.2, 4.0)`, target `(0.0, 0.6, 0.0)`, and up `(0.0, 1.0, 0.0)` for every member. Updating or replacing the camera tensor does not rebuild geometry. Resolution and FOV are shared across members. Output lifetime and queued-replay synchronization rules above apply to the whole batch. Batch size one retains the leading batch axis; there is no separate unbatched renderer or camera API.

Metal and CUDA compute all rays and shading with Tensor operations and trace a packed forest in **one intersection dispatch**, not one render call per scene. Scene-specific node ranges and triangle-prefix offsets isolate intersections and material/normal lookup. CPU/`intersection="tensor"` builds scene-local, 1,024-ray tiles into a single captured graph; Python scene loops run during setup/capture, not JIT replay.

```sh
uv run main.py --batch-size 8 --benchmark
uv run main.py --maze 16 12 --seed 42 --batch-size 8 --output batch.png
uv run main.py --maze 16 12 --seed 42 --batch-size 8 --benchmark
```

Without `--maze`, `--batch-size B` constructs independent Python demos. With `--maze COLUMNS ROWS`, it generates `B` independent mazes. PNG output is a horizontal strip in scene order. `--frames` counts timed batches; the benchmark reports batches/sec, images/sec, ms/batch, and megapixels/sec across all members. It excludes generation/readback/PNG encoding and includes final device synchronization.

### Seeded closed maze batches

`generate_maze(width, height, seed, wall_height=2.0)` returns an immutable `Maze`
with wall topology and a renderable `scene`. Iterative randomized DFS carves a
connected spanning tree: every cell is reachable, there are no passage cycles,
and every perimeter edge stays closed. A 1×1 maze and single-row/column grids
are supported. Dimensions and batch sizes must be positive integers.

The grid occupies `x=[0,width]`, `z=[0,height]`, with floor `y=0`. Each cell is
exactly 1×1 m. Walls are zero-thickness, two-sided quads on integer cell edges;
they do not consume corridor width. Walls default to 2 m high (`--wall-height`).
There is no ceiling. `horizontal_walls[z][x]` marks the edge from `(x,z)` to
`(x+1,z)`; `vertical_walls[z][x]` marks `(x,z)` to `(x,z+1)`. `True` means closed.
`sim.dynamics.MazeDynamics` uploads these arrays for exact GPU cell-transition
collision checks and exploration rewards. The headless trainer below combines
this state with rendered observations and a CNN-LSTM actor-critic.

```python
from sim.environments import MazeEnvironments

environments = MazeEnvironments(seed=42, grid_width=16, grid_height=12,
                                width=128, height=128, device="METAL")
batch = environments.next_batch(32)
observations = batch.render()  # device uint8 Tensor: (32, 128, 128, 3)

# Camera frames are dynamic; update from your robot poses before each observation.
cameras = batch.renderer.camera(
    eyes=[maze.spawn_eye for maze in batch.mazes],
    targets=[maze.spawn_target for maze in batch.mazes],
)
batch.cameras.assign(cameras).realize()
observations = batch.render()
# Consume observations in training before another render reuses this storage.

batch = environments.next_batch(32)  # fresh geometry, BVHs, cameras and JIT
observations = batch.render()
batch.renderer.synchronize()
```

`MazeGenerator(seed, width, height).next_batch(B)` is the geometry-only API.
It uses a private RNG and unique per-maze seeds; equal stream seeds and grid
parameters reproduce the same ordered environments independently of request
grouping. Each `Maze.seed` can reproduce that environment with `generate_maze`.
Different seeds need not yield different topology, especially on tiny grids.

`MazeEnvironments` retains only `current`. Replacement synchronizes outstanding
work and builds a new renderer rather than replaying stale scene bindings.
Drop caller references to old batches to release their geometry/capture storage;
retained old batches remain independently renderable. Generation/upload and JIT
warmup are reset-time costs, not part of warmed rendering throughput.
All batch sizes, including one, retain the leading batch axis.

Maze verification: 47 regressions passed, including CPU/Metal batch replacement
after JIT capture. A Metal smoke run rendered and inspected four 8×6 mazes;
successive batches of sizes 4, 4, and 1 with camera updates matched independent
single-scene renders. Singleton CPU PNG output and mixed-FP16 Metal benchmarking
were also exercised.

### Headless CNN-LSTM training

```sh
uv run python -m train.main --maze 8 8 --batch-size 16 --episode-length 256 --batches 100 \
    --device METAL --simulator-precision mixed-fp16 --mixed-precision-training --log-every 10 --save-every 10
uv run python -m train.main --maze 4 4 --batch-size 2 --episode-length 6 --batches 2 \
    --device METAL --save-every 1
```

Training CLI invocations now share a machine-wide lock with the serialized
autoresearch benchmark queue, so a manual loop waits rather than competing.
See [autoresearch setup and commands](autoresearch/README.md) for the Sol
coordinator/two-researcher workflow, Luna result ingestion, JIT=2/JITBEAM=2
comparisons, regression gates, negative-result reports and completion policy.
Setup does not start the full research run.

Training does not import or create a viewer. The renderer produces **64×64 RGB8**
device tensors; GPU luminance conversion (`0.299 R + 0.587 G + 0.114 B`) produces
normalized float32 **`(B,1,64,64)` grayscale** inputs directly for the CNN.
There is no pixel readback, image encoding, resize, or CPU physics in a rollout.
The CLI reads six aggregate metrics at episode boundaries, every `--log-every N`
batches (default 1), and always after the final batch. Checkpoint writing also transfers weights.

The CLI always saves a final model, including on **Ctrl-C**. By default each invocation
creates a unique `checkpoints/<UTC timestamp>-<unique suffix>/` directory and prints
its location. `--checkpoint-dir PATH` instead uses an explicit empty directory;
existing artifacts are never overwritten. `--save-every N` saves numbered weights
after every N completed optimizer updates; it defaults to **10** and must be positive.
Saving is independent of `--log-every` and `--no-interpret`, and its I/O is included
in reported throughput. `--metrics-dir PATH` selects the CSV/metadata directory;
`--run-name NAME` labels the experiment. Metadata includes learning rate and gamma.

`final.safetensors` is saved at normal completion even when the final batch is not
a save boundary. Ctrl-C requests shutdown at the next batch boundary: the current
rollout/update finishes, its metrics are logged, final weights are saved, and the
logger closes. This can take the remaining duration of a batch, including warmup;
repeated Ctrl-C requests do not abort the final save. If interrupted during
initialization, initialization finishes and the initial model is saved without
starting a training batch. The previous `--checkpoint` CLI option is removed.
These files contain model weights, not optimizer-resume state.

Each CLI invocation also writes an atomic completion JSON outside the weights
directory: `training-results/CHECKPOINT_ID.json` by default, or
`CHECKPOINT_DIR/../training-result.json` with `--checkpoint-dir`.
`--result-file PATH` overrides that location. It records:
actual/requested batches and transitions, completion/interruption/failure, and the
numerical health of **sampled metrics**.
First/last non-finite logged batches describe the logging cadence, not the exact
first corrupting optimizer update. The dashboard skips non-finite CSV points,
so the last plotted step is not a training-completion counter.

**Overnight learning-rate comparison.** The prepared schedule runs fresh policies at
`1e-4` then `1e-5`, with the same seed 42, 8x8 mazes, batch 8, 256-step episodes,
64x64 observations, FP32, METAL, `JIT=2` and `JITBEAM=2`. Each trial performs
14,649 optimizer updates / **30,001,152 transitions**, rounding the 30M target up
to a complete batch. Checkpoints are saved every 500 updates / 1,024,000 transitions,
plus final weights; metrics are logged every 10 updates and at completion.

```sh
uv run python -m train.experiments prepare  # once; does not start training
caffeinate -i uv run python -m train.experiments run
uv run python -m train.experiments status
# Optional dashboard for both learning curves; use a separate terminal:
uv run python -m interpret.server --runs training-runs/overnight-lr-comparison/metrics
```

The default artifact root is `training-runs/overnight-lr-comparison/`: `manifest.json`
records the source revision, configuration and trial outcomes; each `lr-*` directory
contains `train.log` and `checkpoints/`; both CSV curves and metadata share `metrics/`.
Pass `--state PATH` before the subcommand to prepare another comparison. Existing
plans/results cannot be replaced or rerun. Trials use isolated processes and the
same machine-wide training lock; no autoresearch or model agents are launched.
Ctrl-C finishes the current batch, saves final weights and prevents the next trial.
Runtime failure or incomplete work in one trial is recorded without skipping the
next independent trial. A full budget with non-finite sampled metrics is marked
`completed-but-nonfinite`, not healthy and not incomplete. Operator/child interruption
still stops the schedule. These are model-only checkpoints, not exact optimizer-resume snapshots.
Compare returns, explored cells and collisions; training loss alone does not prove
convergence or generalization. The duration is step-budgeted, not capped at 10 hours.

For an unattended Mac run, start it **on the Mac** in `tmux` rather than keeping
an SSH command open. Prepare a fresh state directory first; `--metrics-dir` can
keep both curves in an existing dashboard directory without replacing old runs:

```sh
uv run python -m train.experiments --state training-runs/overnight-NEW prepare \
  --metrics-dir training-runs/overnight-lr-comparison/metrics
tmux new-session -d -s rl-overnight \
  'caffeinate -i env JIT=2 JITBEAM=2 uv run python -m train.experiments --state training-runs/overnight-NEW run'
tmux attach -t rl-overnight
```

Detach with **Ctrl-B, then D**; the SSH client computer can then shut down.
`caffeinate -i` prevents idle sleep while the schedule runs, not power loss or
reboot. Reconnect to inspect the session, the per-trial `train.log`, or
`uv run python -m train.experiments --state training-runs/overnight-NEW status`.
To stop gracefully, use Ctrl-C in the attached session, not `tmux kill-session`.
The training CLI uses `train.locking.training_lock`; the launcher has no
dependency on the removed autoresearch tooling.

To run only never-started pending trials after a failed/interrupted schedule:

```sh
caffeinate -i uv run python -m train.experiments run --pending-only
```

This preserves every previous verdict, log and checkpoint and never resumes a
partially trained model. The command's exit status describes newly attempted trials;
historical failures remain in the manifest. Newly started trials record their own
source revision. If the implementation changed between trials, do not present the
old/new pair as a strictly same-implementation learning-rate comparison.

The LSTM retains the original sigmoid/tanh forward expressions and uses their exact
analytic derivatives, `s*(1-s)` and `1-t*t`, from bounded forward outputs. This avoids
overflow intermediates in composed backward:
the old recurrent expression reproducibly produced NaN gradients with finite
gate inputs and a saturated cell of -50, despite finite forward output. Tests
check normal/saturated recurrent values and gradients against analytic LSTM math.
This is not clipping, a learning-rate change or replacement of non-finite values.
It fixes the reproduced case; the exact trigger of the original overnight incident
cannot be established from model-only checkpoints and ten-batch metric samples.

An initial sign-split formulation passed CPU checks but was discarded after the
production Metal JIT/autotuning verification timed out at 900 seconds; the retained
implementation uses compact analytic backward rules instead. Verification artifacts
remain under `training-runs/verification/`.
The compact version completed a six-batch Metal smoke at the production workload
(8x8 maze, 8 environments, 256 steps, FP32, `JIT=2 JITBEAM=2`), including capture and
repeated replay, with finite sampled metrics. The saturated-cell gradient check also
passed on Metal. These bounded checks do not establish long-run numerical stability.


The visual encoder has three ReLU convolutions (16/32/32 channels, kernels 8/4/3,
strides 4/2/1) and a 128-unit ReLU projection. Its output is concatenated with the
previous action (four-way one-hot) and previous reward, then fed into a single-layer
**256-unit LSTM**. The hidden state drives four policy logits and a scalar value head.
Hidden/cell states are independent per agent and persist throughout the episode;
fresh mazes reset both states to zero. At the first step, previous action is `-1`
(all-zero one-hot) and previous reward is zero. Memory is a learned summary of visual
history, not an explicit map or a guarantee of successful exploration.

On-policy recurrent A2C samples categorical actions on-device. After **all B agents
finish `--episode-length` timesteps** (default **256**), it re-encodes observations
and unrolls the LSTM in time order using the recorded previous actions/rewards.
Backpropagation is truncated every **64 steps**: hidden/cell states carry across
chunks, but their gradients are detached. Chunk gradients accumulate into one Adam
update with learning rate `3e-4`, value-loss coefficient `0.5`, and entropy coefficient
`0.01`, then training requests fresh mazes. `--gamma` defaults to `0.99`.
Discounted targets use the **entire terminal episode**, including rewards beyond
chunk boundaries; there is no chunk-terminal reset or bootstrap. Episode completion
has zero continuation value. Rewards, targets and policy advantages are detached
from actor/critic gradient paths as appropriate.

Loss is not an exploration score. The actor minimizes
`-mean(log π(action|history) * (return_target - value))`, and the critic minimizes
`mean((value - return_target)^2)`. Higher-reward episodes can increase both the
positive policy advantages and the critic's target error, so total loss can rise
with reward. These targets change on every rollout; loss need not decrease
monotonically. Judge policy progress by return, coverage and collisions over many
episodes, rather than by total loss alone.

Precision switches are independent; both default to FP32:
- `--simulator-precision mixed-fp16` uses FP16 shading; geometry/intersections remain FP32.
- `--mixed-precision-training` uses FP16 CNN encoder compute; the LSTM, output heads,
  master weights, Adam state, logits, values and losses remain FP32, with fixed loss scaling of 128.

Persistent TinyJit captures the complete compatible episode rollout: camera
construction, rendering, luminance, recurrent inference, categorical sampling,
motion, recurrent resets and rollout-storage copies. Fresh world inputs are rebound
to the cached execution. A separate persistent capture covers full-episode targets,
all truncated backward chunks, accumulated gradients, the Adam step and metric
snapshots. Metal uses queued replay without a per-step device wait. Logging and
checkpoint I/O remain outside capture. Host maze/BVH construction, input staging,
padding and output allocation remain outside these captures: this is not yet
complete whole-batch JIT capture.

Model construction, policy sampling and learning locally disable tinygrad's
diagnostic op metadata (`TRACEMETA=0`). In tinygrad 0.14, eager backward appends
metadata tuples to reused graph nodes, progressively increasing CPU backward cost
even when GPU memory and live tensor counts stay flat. Disabling those diagnostic
labels leaves the numerical objective, gradients, LSTM resets and dashboard
metrics unchanged. It does not disable kernel timing/profiling.

Sustained smoke verification: 30 batches of 8 agents × 256 steps on an 8×8 maze,
Metal with mixed-precision training. Batches 6–30 stayed at approximately
338–344 transitions/s instead of the earlier run's decline to 94 transitions/s.
The matching seeded losses/returns remained unchanged at printed precision;
all 65 regressions passed.

The deliberately discrete motion model stays at cell centres:

| Action | Motion |
| --- | --- |
| `0` forward | Attempt one 1 m step along the camera heading |
| `1` backward | Attempt one 1 m step opposite the heading |
| `2` turn left | Rotate 90° in place |
| `3` turn right | Rotate 90° in place |

Headings `0/1/2/3` are `+z/+x/-z/-x`; initial headings face the generated spawn
passage. Left increments and right decrements heading, matching the renderer's
`right = cross(forward, up)` frame. This is cell-centre motion, not continuous
rigid-body physics or a finite-radius robot.

**Collisions use wall-table gathers, not rays.** For each agent, tinygrad gathers
the exact shared edge in the attempted direction, checks grid bounds, and accepts
or rejects the move. This is cheaper and exact for this discrete maze model;
camera rays would miss walls behind the agent and do unnecessary triangle work.
Position, heading, visited-cell bitmap, collision flags and camera frames are GPU
tensors. Standalone dynamics use TinyJit with explicit state buffers; training
captures the same tensor operations together with rendering and inference.

Each transition receives:

- `+1` on the first accepted entry into a cell;
- `-0.001` every timestep, including turns;
- `-0.05` additionally for a blocked forward/backward movement.

Blocked movement preserves pose. Revisited cells never pay another bonus. The
spawn cell starts visited, without a free reward. Visited state resets for each
new environment batch; fully explored mazes continue until the episode ends.
Rollout buffers preserve observations/actions/rewards before JIT storage is reused.

```python
from autoresearch.benchmark import training_lock
from train.main import HeadlessTrainer, TrainingConfig

with training_lock():
    trainer = HeadlessTrainer(TrainingConfig(
        seed=42, grid_width=8, grid_height=8, batch_size=16, episode_length=256, device="METAL",
        simulator_precision="mixed-fp16", mixed_precision_training=True,
    ))
    metrics = trainer.train_batch()  # GPU [loss, policy_loss, value_loss, return, collisions, coverage]
    metrics = trainer.train_batch()  # new mazes, same network and optimizer
    trainer.save("policy.safetensors")  # inference weights, not optimizer-resume state
```

Printed return/collisions are per-agent batch means; coverage includes the spawn
cell. Throughput includes generation, upload, render warmup/capture, rollout and
learning, rather than reporting renderer-only FPS. Saved checkpoints contain the
CNN, LSTM and policy/value weights, but not live episode memory or optimizer state.
The recurrent architecture is incompatible with earlier feedforward checkpoints.

For direct inference, call `model.initial_state(B)` at episode start, then
`logits, values, state = model(observations, state, previous_actions, previous_rewards)`
each step. Pass the returned state into the next call, along with the action taken
and reward received. Initial previous actions are int32 `-1`, and initial rewards
are float32 zero; keep all tensors on the model's device. `learner.sample` accepts
the same inputs and returns `(actions, state)` with detached, realized state.

### Interpret dashboard

Each training invocation writes `interpret/runs/<id>.csv`
(`step,loss,reward,steps_per_second,crashes,cells_explored`) unless
`--no-interpret` is set. Loss, reward, steps/s, and exploration use cumulative
steps as x. Exploration is the mean visited cells per episode; each cell is 1 m²,
so that is also the explored area. `crashes` is the episode sum of blocked moves,
plotted against cells explored rather than steps. Older CSVs without those two
columns still open. `reward` is the printed mean return. `steps_per_second` is transitions/s.
The CSV is the record even if the dashboard is down.

```sh
cd interpret/frontend && npm install && npm run build
uv run python -m interpret.server          # http://127.0.0.1:8765
uv run python -m train.main --no-interpret # train without a run file
```

The frontend vendors `mini.css` through npm and the lockfile. Vite bundles
`mini-dark.min.css` locally before `src/styles.css`; no CSS CDN is required.
mini.css supplies base typography and controls, with the custom green palette
and application-specific replay/chart layout in `styles.css`. Checkboxes keep
native checkmarks so they do not require a symbol font.

The replay viewport uses npm-vendored Three.js (`three/webgpu`) directly in
`ReplayCanvas.jsx`. Native cameras, lit meshes and screen-space wide lines replace
the raw WebGPU shaders and pipeline management. React still owns replay controls,
reconstruction and charts; Three.js owns the persistent 3D scene and renderer.

The server reads every CSV in that folder. Click a previous run to plot it. A
running training process also posts points when the server is up, so the open
chart follows the live run. `--interpret-url` changes that target.



Training verification: **62 tests passed**, including CPU/Metal collision and reward
transitions, terminal discounted-return/gradient behavior, headless updates with
Tensor host-readback APIs blocked, and captured mixed-FP16 episode observations,
rewards, collisions and final state compared to action-by-action reference dynamics.
The Metal CLI exercised independent precision flags and optimizer replay. A mixed
16-agent × 32-step run on 8×8 mazes, logging every two batches, measured 851
transitions/s over its final two batches (1.203 s including reset and learning).
This is throughput evidence, not a GPU-utilization measurement or convergence claim.


### Browser WebGPU replay

The native Metal viewer and `main.py --viewer` have been removed. Interpretation
uses recorded maze topology and discrete actions, reconstructed in a browser.
The server needs neither a desktop nor a GPU; WebGPU runs on the viewing client.
Rendering PNGs with `main.py` remains available on supported tinygrad backends.

Build the frontend and create a standalone CPU debug recording:

```sh
(cd interpret/frontend && npm ci && npm run build)
uv run python -m interpret.replay interpret/replays/demo --maze 8 8 --episodes 4 --steps 256 --seed 42
uv run python -m interpret.server
# Open http://127.0.0.1:8765/replays
```

This debug command executes deterministic random actions through `MazeDynamics`;
it does not train a policy. Recording directories must be new, with names containing
only letters, digits, dots, underscores or hyphens and starting with a letter or
digit. Existing recordings are never overwritten or implicitly resumed.

The **Maze replays** tab works independently of metric runs. Opening `/replays`
automatically opens the most recently updated recording with completed episodes
and selects its last episode. `/replays/<id>` opens that recording at its last
episode instead. Recording order uses the committed index's modification time.
Manual episode selections survive Refresh; **Follow newest completed episodes**
is opt-in and polls every four seconds while visible.

The **Episode overview** above the maze plots one terminal value per completed
episode. Its **Metric** dropdown selects episode return, explored cells,
collisions, or action count. Click/drag the graph, use its arrow keys, or move the
**Episode** slider to select a world. Selection pauses playback, disables follow,
and resets to spawn. The cursor and slider stay synchronized; episode positions
on the graph are zero-based. The existing step timeline still scrubs within the
selected episode: step zero is spawn; step N is the state after action N.

Overview metrics are reconstructed on demand from the saved topology/actions,
not collected from training. The server caches one recording's summaries and
extends the cache for newly committed episodes; no recording-format changes or
additional per-step data/readbacks are required.

Switching episodes keeps the current scene visible while the replacement loads.
The canvas, GPU device and pipelines persist; new maze geometry is uploaded for
the next frame without clearing the background. Free-fly position, orientation
and orthographic zoom are preserved; **Reset / overview** reframes the maze.
Within-episode playback controls pause during loading, and rapid episode changes
cancel obsolete requests so only the latest selection is displayed.

The desktop workspace fits the viewport: renderer and playback controls on the
left, graphs on the right, and scrollable action history filling the remaining
height directly below the graphs, down to the page's bottom padding. Large
training graph collections scroll within their panel. Expand **Recording** to
choose a recording or change follow mode; expand **Camera controls** for
keyboard/mouse help. Narrow screens stack the panels and scroll normally.

The right-side **Action history**, beneath the graphs, is independently scrollable
and keeps the current step visible during playback or seeking. Click any row to seek. Each row shows its
reconstructed reward: zero is gray, positive rewards blend toward green relative
to the episode maximum, and negative rewards blend toward red relative to the
episode minimum. Spawn is neutral and has no action reward. Rewards use the same
first-visit, step-cost and collision rules as `MazeDynamics`; recordings need no
additional per-step data. Long histories render only the visible rows, and the
panel stacks below the viewer on narrow screens.

**Right-hand replay graphs** share the same React chart components as the metrics-only view.
Their cursor line and small dot follow the current replay step. Click or drag a
graph to seek (including across worlds on a training timeline); playback pauses,
and the current robot member is retained where available. Arrow keys seek one
step, Shift accelerates, and Home/End seek the timeline endpoints. Graph strokes
and fills keep the played/left portion clear and dim the future/right portion.

The graph-source selector offers exact reconstructed episode reward, cumulative
return, exploration and collision curves, or a saved training run's loss, return,
throughput and exploration curves. New training runs record `replay_id` in their
metric metadata for automatic association; select the matching run manually for
older recordings. Training metrics remain batch aggregates: parallel robot steps
map to total training transitions, not serial member-by-member time. Dots
interpolate between logged samples only; outside measured data the dot sits on
the time axis rather than inventing a metric value. The metrics-only page retains
all original graphs, including the non-time-based crash/exploration scatter.

For React reuse, `MetricCharts.jsx` exports `MetricChart` and `MetricCharts`.
Supply `series` rows keyed by `step`, metric definitions, and optionally
`cursorStep`, `onSeek`, `domain`, `xLabel`, and `stepSize`. Without a cursor or
seek callback the components remain ordinary metrics charts. `RunData.jsx`
provides the shared live run store and `useRunSeries` hook; `replayTimeline.js`
owns episode metrics and batch/transition coordinate conversion.

**Interpolate steps** is enabled by default. Playback smoothly blends cell-centre
movement and quarter-turns for the agent camera and inspection marker. Pausing
freezes the current visual pose; scrubbing or selecting an action snaps to its
exact recorded state. Disable interpolation for the original discrete playback.
This is display-only: recorded actions, collision checks, and movement semantics
are unchanged.

**Free-fly inspection:** focus the canvas, drag to look, use WASD to move,
Q/E to descend/ascend, and Shift to move faster. Reset / overview restores the
overview, including orthographic zoom. Choose **Perspective** or **Orthographic**
in the inspection-only Projection selector; scroll over the canvas to zoom in
orthographic mode. Both projections use dark, two-CSS-pixel wall-perimeter
outlines, independent of zoom or distance. Outlines are depth-tested against the
scene, omit triangle diagonals, and clip at the camera's near plane. They also
appear in the full-resolution agent view, but are disabled for 64×64 agent
emulation. Movement and drag-to-look work in both projections, and switching
projection preserves camera position. The orange arrow shows the
robot's location and heading. The reconstructed agent camera always remains
perspective.

**Tile rewards:** inspection colors each floor cell by its average reward through
the current replay step. Positive averages blend toward green, negative averages
toward red, and zero/no-action cells are gray; each side is normalized to the
current largest positive or most negative cell average. Hover a visible tile in
either projection for its average, cumulative reward, crashes, visits and reward
sample count. Rewards belong to the cell occupied **after** each action, including
turns and blocked moves. Visits count spawn and subsequent entries into a cell,
not turns or crashes while staying there. Spawn itself is not a reward sample;
cells with no samples show an undefined average (`—`) and zero cumulative reward.
Scrubbing reverses/reapplies the statistics without including future actions;
switching episodes resets them. Agent-camera views retain the checkerboard floor.

**Reconstructed agent:** follows the recorded cell-centre pose and 60° camera FOV;
choose pixelated 64×64 or full resolution. These are reconstructed views, not
captured training pixels; the separate raster renderer is not a pixel-identity
oracle for the tinygrad ray tracer.

WebGPU requires a supported browser and a secure context: localhost or HTTPS.
For a headless remote server, use an SSH tunnel such as
`ssh -L 8765:127.0.0.1:8765 HOST`, then open the localhost URL. The viewer reports
missing GPU support explicitly; it never silently substitutes WebGL.
`interpret.server --replays PATH` selects another root of recording directories.
Keep the development server bound to localhost; use an authenticated HTTPS
deployment if exposing it remotely.

#### Recording training rollouts

Recording is opt-in:

```sh
uv run python -m train.main --record-replay interpret/replays/training-run --batches 100
```

The training CLI retains its existing dependency on
`autoresearch.benchmark.training_lock`; that module must be available to launch
it. Library callers can explicitly attach a recorder without the CLI:

```python
from interpret.replay import ReplayRecorder
from train.main import HeadlessTrainer, TrainingConfig

with ReplayRecorder("interpret/replays/training-run") as recorder:
    trainer = HeadlessTrainer(TrainingConfig(), recorder=recorder)
    trainer.train_batch()
```

Library GPU callers must acquire the shared machine-wide training lock themselves.
Without a recorder, training adds no action readback. With one, each completed
batch transfers only its uint8 action history before reusable rollout storage is
overwritten; observations, recurrent state, and learning stay device-resident.

#### Storage and ownership

Each recording has an append-only `batches.bin` and `index.jsonl`. Version 1 stores
maze wall topology as bits and actions as two-bit values, with dimensions, initial
heading and wall height. Geometry is reconstructed from walls, not regenerated
from a seed, so old recordings do not depend on future RNG/generator behavior.
Movement remains one-metre forward/backward or 90° in-place turns, including
blocked moves.

An 8×8 maze with 256 actions occupies **103 bytes of binary episode data**, plus
its index entry and the file's shared eight-byte header. At 2,000 aggregate
transitions/s, action payload alone is 500 bytes/s; world/index overhead depends
on episode length. No images, per-step files, or per-step disk writes are used.

One background writer appends completed batches and fsyncs data before publishing
and fsyncing each batch's index entry. The default queue holds two pending batches;
it retains compact topology/action data, not rendered geometry. Recording is
lossless: a full queue backpressures the producer, and disk failures surface to
the caller. Closing drains and joins the writer. Incomplete index lines and
uncommitted/truncated binary tails are ignored; previously completed batches
remain browseable. Readers seek to the selected episode rather than loading all
recorded action streams.

### Precision options

`RayTracer` accepts `precision="fp32"` (default) or `precision="mixed-fp16"`. Select explicitly per GPU; no automatic precision switching or silent fallback is performed.

```sh
uv run main.py --precision fp32 --batch-size 8 --benchmark
uv run main.py --precision mixed-fp16 --batch-size 8 --benchmark
uv run main.py --precision mixed-fp16 --output mixed.png
```

```python
renderer = RayTracer(scenes=scenes, precision="mixed-fp16")
```

| Data/calculation | `fp32` | `mixed-fp16` |
| --- | --- | --- |
| Cameras, rays, geometry, BVH bounds, intersections, distances/barycentrics | FP32 | FP32 |
| World hit positions, checker scales, checker `floor()`/selection | FP32 | FP32 |
| Normal/material storage and gathered shading data | FP32 | FP16 |
| Barycentric shading weights and normal interpolation | FP32 | FP16 |
| Normal-length accumulation and normalization | FP32 | FP32 |
| Normalized normals, diffuse lighting, material-color multiplication | FP32 | FP16 |
| Sky gradient calculation / stored sky color | FP32 / FP32 | FP32 / FP16 |
| Final RGB8 scaling/rounding | FP32 | FP32 |
| Triangle/node IDs and output | int32 / RGB8 | int32 / RGB8 |

Normal interpolation returns to FP32 before squaring, summing, and normalization: the `1e-20` small-norm guard would underflow in FP16. Geometry and checker arithmetic never use half precision, preserving large-world intersection and checker-cell decisions. Normal and material storage is halved, but geometry/hit buffers and the **48 KiB RGB8 image payload** are unchanged. Mixed mode is approximate shading, not an exact-output guarantee; use FP32 on devices with poor FP16 support/performance.



## Rendering / performance

- One normalized primary ray per pixel, two-sided Möller–Trumbore triangle intersections, nearest-hit selection, and a sky gradient. Ray interval is `(1e-4, 1e6)` world units.
- `sim/bvh.py` builds a static surface-area BVH on the CPU: splits sweep distinct AABB-center boundaries to minimize child area × triangle count, with at most two triangles per leaf and balanced fallback for coincident centers. Nodes retain depth-first layout and escape indices for stackless traversal. One GPU thread traces one ray, pruning AABBs against the closest distance. Original triangle IDs are retained for Tensor material/normal lookup; exactly equal computed distances prefer the lowest original ID.
- The closest-hit operation returns float32 distance/u/v and int32 triangle ID (`-1` on miss). Backend-neutral `BVH` exposes it through `Tensor.custom_kernel()` and a custom PROGRAM UOp. Metal and CUDA share the traversal body, with backend-specific entry points and CUDA FP32 vector helpers; traversal is not a portable algorithm expressed in Tensor UOps. All resources are ordinary tinygrad buffers. Ray generation, barycentric normal interpolation, material lookup, checker evaluation, shading, and RGB8 conversion remain standard Tensor operations.
- Geometry, BVH buffers, and pixel rays are precomputed once. Ray origins are copied into a dedicated GPU buffer (12 bytes per scene) before the hit query: leaving them as camera-buffer views produced stale-origin results during JIT replay in this tinygrad version. No per-frame CPU readback or scene upload is needed.
- The Tensor reference path broadcasts intersections in tiles of at most 1,024 rays, followed by nearest-distance/index reductions. Its work remains linear in scene triangle count per pixel. The BVH path traces the full ray buffer without allocating ray × triangle candidate tensors.
- Ambient plus directional diffuse lighting. Spheres interpolate vertex normals; boxes/quads use flat face normals. RGB is linearly quantized, without gamma correction.
- No secondary rays, shadows, reflections, antialiasing, or external mesh import. Independent-scene batching is supported; camera input and device-resident output remain separate from CLI/image I/O.
- `tinygrad==0.14.0` is pinned for reproducibility. The custom PROGRAM and queued graph replay integrations use internal, version-sensitive compiler, UOp, and backend interfaces. CUDA uses tinygrad's normal CUDA launch/JIT replay; the queued Metal integration is Metal-only. The hit query is not differentiable. BVH geometry is static; changing geometry requires constructing a new renderer.

Both accelerated backends retain the same one-time CPU SAH tree construction;
the per-ray traversal runs on the GPU. Tinygrad kernel lowering, compilation and
BEAM search also use CPU workers during cold startup. Startup CPU work is not
steady-state rendering utilization. The benchmark tables below are historical
**Metal** measurements, not CUDA performance claims.

### Observed benchmark

Matched comparison against the all-Metal triangle renderer at commit `c8f28f4c4265f791bd825bd539ad3bde3448e33f`: same **674-triangle** demo, **128×128** rays, camera, and `BEAM=2 JITBEAM=2` environment. End-to-end numbers are medians of three synchronized 1,000-frame runs; compilation, readback, and encoding are excluded. All three rendered the same default image, with output checked after JIT capture and timed replay.

| Implementation | ms/frame | FPS | Complete graph GPU time |
| --- | ---: | ---: | ---: |
| Historical all-Metal renderer | 0.1849 | 5,409.6 | 160.7 µs |
| Tensor shading + median BVH, before optimization | 0.4976 | 2,009.5 | 220.0 µs |
| Tensor shading + surface-area BVH, before queued replay | 0.4346 | 2,300.9 | 139.3 µs |

The hierarchy change reduced end-to-end frame time by **12.7%** and graph GPU time by **36.7%**. Before queued replay, the historical renderer remained **2.35× faster end to end** in this comparison; a sixfold gap was not reproduced.

GPU timestamps from separate, validated hit-only batches of 64 dispatches measured **159.0 µs** for the historical intersection-only shader, **38.3 µs** for the previous query, and **18.9 µs** for the optimized query. These cache-warm, batched query timings are not complete-frame latency. Individually dispatched current queries measured **188.7 → 106.8 µs**; mixing isolated, batched, and whole-frame timings would give misleading conclusions.

Instrumented traversal work fell from **31.18 → 9.54 AABB tests/ray** and **6.62 → 2.71 triangle tests/ray**. The hierarchy grew from **511 → 721 nodes**, trading one-time construction/storage for less traversal work. Leaf-order geometry packing, scalar shader math, alternate slab tests, and alternate threadgroup sizes were measured but not adopted. Among those BVH experiments, only hierarchy construction was adopted. Ray generation and shading remain Tensor code.

The renderer still captures **eight kernels in one graph** versus the historical renderer's single fused kernel. A subsequent runtime probe identified per-frame serialization: standard Metal graph replay waits for the previous command buffer before updating its single mutable ICB. Keeping that ICB immutable between binding changes removed this wait without shader fusion. Camera-buffer changes still use the original synchronized rebinding path; the M1/M2 pipeline-residency workaround remains enabled.

Production queued-replay CLI smoke, including synchronization before/after the timed loop:

| Configuration | Frames | Elapsed | FPS | ms/frame |
| --- | ---: | ---: | ---: | ---: |
| Default CLI | 1,000 | 0.185357 s | 5,395.0 | 0.1854 |
| `BEAM=2 JITBEAM=2` | 1,000 | 0.185150 s | 5,401.0 | 0.1852 |
| `BEAM=2 JITBEAM=2` | 10,000 | 1.757151 s | 5,691.0 | 0.1757 |

These are later runs, not a new same-run comparison against the historical commit. Throughput varies with run conditions; these are fixed-camera observations on this machine, not portable performance guarantees.

Verification: **41 regression tests** passed, covering scalar hit references, exact ties, overlapping independent worlds, ragged BVH forests, empty members/all-empty batches, scene-specific origins, material/checker lookup, batch ordering, camera-row isolation, saved frames, and camera-buffer updates on Metal and CPU. Mixed precision additionally passed large-coordinate checker/intersection, zero-length interpolated-normal, and independent-batch camera-change regressions on Metal and CPU. A three-scene full-resolution FP32 batch (674/94/0 triangles) matched separate Metal renderers byte-for-byte. A 1,200-batch timed replay preserved output, used one intersection dispatch and eight kernels per batch, and invoked Python tracing only twice during setup. CLI strips and mixed-precision images were rendered and visually inspected on Metal and CPU. Earlier queued scalar smoke verified 12,000 frames with at most 1,024 retained command buffers, and exercised profiling and `JIT=2`.

**Numerical boundary caveat:** the third smoke view had 43 CPU/BVH checker-edge pixel differences. Hit IDs matched and distances/barycentrics agreed within float32 rounding; positions lay within float32 rounding of integer checker coordinates. A one-ULP distance difference can change `floor()` and therefore select the other checker color. No checker snapping or extra tolerance was added to rendering.

The previously observed black-output failure in the tuned full-image **Tensor Metal graph** path has not been fixed globally. Use `JIT=2` (no graph batching) when benchmarking that reference path on this machine. The new BVH graph path was separately validated with `BEAM=2 JITBEAM=2`, including moving cameras and image readback.

### Observed independent-scene batch throughput

Later `BEAM=2 JITBEAM=2` smoke measurements at **128×128 per image**, including synchronized completion and excluding compilation/readback/encoding:

| Batch | Triangles per scene | Timed batches | Batches/sec | Images/sec | ms/batch |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | 674 | 1,000 | 5,460.1 | 5,460.1 | 0.1831 |
| 4 | 674 each | 300 | 2,852.9 | 11,411.6 | 0.3505 |
| 8 | 674 each | 300 | 1,528.7 | 12,229.3 | 0.6542 |
| 3 | 674 / 94 / 0 | 1,200 | 4,489.5 | 13,468.6 | 0.2227 |

Repeated-demo members have separate packed trees/geometry; the mixed workload additionally verifies different worlds and empty-scene handling. These are fixed-camera throughput observations, not per-image latency or guarantees for changing geometry.


### Observed mixed-precision comparison

Matched 128×128 demo workload with `BEAM=2 JITBEAM=2`, ten warmup renders, and three alternating-order synchronized runs of 500 frames/batches per precision. Medians include GPU completion and exclude compilation/readback:

| Batch | FP32 images/sec | Mixed FP16 images/sec | Throughput gain |
| ---: | ---: | ---: | ---: |
| 1 | 5,684.6 | 5,926.3 | 4.3% |
| 8 | 12,847.1 | 15,264.3 | 18.8% |

Both modes captured eight kernels; three mixed-mode kernels used half buffers. Batch-8 normal storage fell from 194,112 to 97,056 bytes. The default demo differed in 99 of 49,152 RGB channels, with maximum error **1/255** and mean absolute error **0.0020 RGB8 levels**; two additional camera views had maximum errors of 1 and 0 levels. These sampled errors are not universal bounds for arbitrary meshes/normals.

A separate mixed CLI run of 1,000 batch-8 iterations measured **15,076.7 images/sec / 0.5306 ms/batch**; the explicit FP32 CLI measured **12,679.9 images/sec / 0.6309 ms/batch**. Results vary by GPU and run conditions; FP32 remains the default.

