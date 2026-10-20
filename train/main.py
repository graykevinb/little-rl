"""Headless 64x64 grayscale CNN-LSTM actor-critic training on closed maze batches."""

import argparse
import json
import math
import os
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp

from tinygrad import Context, Device, Tensor, TinyJit, dtypes
from tinygrad.nn.state import get_state_dict, safe_save

from interpret.client import RunLogger
from sim.dynamics import MazeDynamics
from sim.environments import MazeEnvironments
from train.learner import ActorCritic, Learner, metric_destination
from train.rollout import collect_rollout


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    grid_width: int = 8
    grid_height: int = 8
    batch_size: int = 8
    episode_length: int = 256
    simulator_precision: str = "fp32"
    mixed_precision_training: bool = False
    learning_rate: float = 3e-4
    gamma: float = 0.99
    device: str | None = None

    def __post_init__(self):
        if self.simulator_precision not in ("fp32", "mixed-fp16"):
            raise ValueError("simulator_precision must be fp32 or mixed-fp16")
        for name in ("grid_width", "grid_height", "batch_size", "episode_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not math.isfinite(self.gamma) or not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be finite and in [0, 1]")


class HeadlessTrainer:
    """Collect a complete batch, update once, then replace the environments.

    No viewer is imported. Device-to-host transfers are batch-level metrics and
    checkpoints, plus uint8 actions only when an optional recorder is supplied.
    """

    def __init__(self, config: TrainingConfig, *, recorder=None):
        self.config = config
        self.recorder = recorder
        self.device = Device.canonicalize(config.device)
        Tensor.manual_seed(config.seed)
        self.model = ActorCritic(self.device, mixed_precision=config.mixed_precision_training)
        self.learner = Learner(self.model, learning_rate=config.learning_rate, gamma=config.gamma)
        self.environments = MazeEnvironments(seed=config.seed, grid_width=config.grid_width,
                                            grid_height=config.grid_height, width=64, height=64,
                                            device=self.device, precision=config.simulator_precision)
        self.batches_trained = 0
        self._metric_updates = {}

    def train_batch(self) -> Tensor:
        """Return [loss, policy_loss, value_loss, return, collisions, coverage]."""
        batch = self.environments.next_batch(self.config.batch_size)
        dynamics = MazeDynamics(batch.mazes, self.device)
        rollout = collect_rollout(batch, dynamics, self.learner, self.config.episode_length)
        losses = self.learner.update(rollout.observations, rollout.actions, rollout.rewards)
        with Context(DEV=self.device, TRAINING=0, TRACEMETA=0):
            key = (rollout.rewards.shape, rollout.collisions.shape, dynamics.visited.shape)
            if key not in self._metric_updates:
                self._metric_updates[key] = TinyJit(self._reduce_metrics)
            metrics = metric_destination(6, self.device)
            self._metric_updates[key](losses, rollout.rewards, rollout.collisions, dynamics.visited, metrics)
        self.batches_trained += 1
        if self.recorder is not None:
            self.recorder.submit(batch.mazes, rollout.actions.cast(dtypes.uint8).numpy(),
                                 batch=self.batches_trained - 1)
        return metrics

    def _reduce_metrics(self, losses: Tensor, rewards: Tensor, collisions: Tensor,
                        visited: Tensor, destination: Tensor) -> None:
        """Replay exact batch reductions and assembly into caller-owned storage."""
        episode_return = rewards.sum(axis=0).mean()
        collision_mean = collisions.float().mean()
        coverage = visited.float().mean()
        metrics = Tensor.cat(losses, Tensor.stack(episode_return, collision_mean, coverage)).detach()
        destination.assign(metrics).realize()

    def save(self, path: str | Path) -> None:
        """Save inference weights; this is not an optimizer-resume checkpoint."""
        safe_save(get_state_dict(self.model), str(path))


@dataclass
class LoggedMetrics:
    """Numerical health of sampled metrics, not the first failing optimizer update."""

    samples: int = 0
    nonfinite_samples: int = 0
    first_finite_batch: int | None = None
    last_finite_batch: int | None = None
    first_nonfinite_batch: int | None = None
    last_nonfinite_batch: int | None = None

    def record(self, batch: int, values) -> None:
        self.samples += 1
        finite = all(math.isfinite(value) for value in values)
        kind = "finite" if finite else "nonfinite"
        if not finite:
            self.nonfinite_samples += 1
        if getattr(self, f"first_{kind}_batch") is None:
            setattr(self, f"first_{kind}_batch", batch)
        setattr(self, f"last_{kind}_batch", batch)

    @property
    def health(self) -> str:
        return "nonfinite" if self.nonfinite_samples else "finite" if self.samples else "unobserved"


def main() -> None:
    # Manual CLI runs cooperate with the same machine-wide research lock.
    # The benchmark calls HeadlessTrainer directly while owning this lock.
    from autoresearch.benchmark import training_lock

    with training_lock():
        _run_cli()


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maze", nargs=2, type=int, default=(8, 8), metavar=("COLUMNS", "ROWS"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--episode-length", type=int, default=256, help="Steps per complete terminal episode")
    parser.add_argument("--simulator-precision", choices=("fp32", "mixed-fp16"), default="fp32")
    parser.add_argument("--mixed-precision-training", action="store_true",
                        help="FP16 CNN encoder compute with FP32 LSTM, weights, losses and Adam state")
    parser.add_argument("--log-every", type=int, default=1, help="Read back metrics every N episode batches")
    parser.add_argument("--batches", type=int, default=100, help="Environment batches / optimizer updates")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--device", help="tinygrad device; defaults to automatic selection (METAL on this Mac)")
    parser.add_argument("--save-every", type=int, default=10, metavar="N",
                        help="Save numbered model weights every N batches (default: %(default)s); always save final weights")
    parser.add_argument("--checkpoint-dir", type=Path, help="Explicit empty checkpoint directory for this run")
    parser.add_argument("--record-replay", type=Path,
                        help="Record compact maze/actions into a NEW directory; batch queue backpressures without dropping")
    parser.add_argument("--metrics-dir", type=Path, help="CSV/metadata directory; defaults to interpret/runs")
    parser.add_argument("--result-file", type=Path,
                        help="Atomic completion JSON outside weights; defaults to training-results/ID.json "
                             "or CHECKPOINT_DIR/../training-result.json with --checkpoint-dir")
    parser.add_argument("--run-name", help="Experiment label in metric metadata and the dashboard")
    parser.add_argument("--no-interpret", action="store_true",
                        help="Skip the interpret CSV and live dashboard")
    parser.add_argument("--interpret-url", default="http://127.0.0.1:8765",
                        help="interpret server for live updates (default: %(default)s)")
    args = parser.parse_args()
    if args.batches <= 0 or args.log_every <= 0 or args.save_every <= 0:
        parser.error("--batches, --log-every and --save-every must be positive")
    try:
        config = TrainingConfig(seed=args.seed, grid_width=args.maze[0], grid_height=args.maze[1],
                                batch_size=args.batch_size, episode_length=args.episode_length,
                                simulator_precision=args.simulator_precision,
                                mixed_precision_training=args.mixed_precision_training,
                                learning_rate=args.learning_rate, gamma=args.gamma, device=args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.checkpoint_dir is None:
        checkpoint_root = Path("checkpoints")
        checkpoint_root.mkdir(exist_ok=True)
        checkpoint_dir = Path(mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()),
                                     dir=checkpoint_root))
    else:
        checkpoint_dir = args.checkpoint_dir
        if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
            parser.error("--checkpoint-dir must be empty; existing weights will not be overwritten")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    default_result_file = (checkpoint_dir.parent / "training-result.json" if args.checkpoint_dir is not None
                           else Path("training-results") / f"{checkpoint_dir.name}.json")
    result_file = args.result_file or default_result_file
    if result_file.exists() or result_file.with_name(result_file.name + ".tmp").exists():
        parser.error("--result-file must not exist; existing results will not be overwritten")
    result_file.parent.mkdir(parents=True, exist_ok=True)
    logged_metrics = LoggedMetrics()
    failure = None

    def record_failure(error):
        nonlocal failure
        if failure is None:
            failure = error

    trainer = None
    logger = None
    recorder = None
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            # Avoid reentrant buffered I/O from a signal handler.
            os.write(2, b"\nStop requested; finishing the current batch before saving final weights.\n")

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    try:
        if args.record_replay is not None:
            from interpret.replay import ReplayRecorder
            recorder = ReplayRecorder(args.record_replay)
        trainer = HeadlessTrainer(config) if recorder is None else HeadlessTrainer(config, recorder=recorder)
        print(f"{trainer.device} | headless recurrent A2C | CNN-LSTM | 64x64 grayscale | maze {config.grid_width}x{config.grid_height} | "
              f"batch {config.batch_size} | episode length {config.episode_length} | "
              f"simulator {config.simulator_precision} | training "
              f"{'mixed-fp16' if config.mixed_precision_training else 'fp32'}", flush=True)
        print(f"Checkpoints: {checkpoint_dir} | save every {args.save_every} batches", flush=True)
        if not args.no_interpret:
            logger = RunLogger(
                name=args.run_name or f"maze {config.grid_width}x{config.grid_height} seed {config.seed}",
                runs_dir=args.metrics_dir,
                server=args.interpret_url,
                meta={
                    "seed": config.seed,
                    "learning_rate": config.learning_rate,
                    "gamma": config.gamma,
                    "batches": args.batches,
                    "grid": f"{config.grid_width}x{config.grid_height}",
                    "batch_size": config.batch_size,
                    "episode_length": config.episode_length,
                    "simulator_precision": config.simulator_precision,
                    "mixed_precision_training": config.mixed_precision_training,
                    "device": trainer.device,
                    "checkpoint_dir": str(checkpoint_dir.resolve()),
                    "save_every": args.save_every,
                    **({"replay_id": recorder.directory.name} if recorder is not None else {}),
                },
            )
            print(f"interpret run {logger.run_id} -> {logger.path}", flush=True)
        started = time.perf_counter()
        pending_batches = 0
        for index in range(args.batches):
            if stop_requested:
                break
            metrics = trainer.train_batch()
            pending_batches += 1
            if trainer.batches_trained % args.save_every == 0:
                path = checkpoint_dir / f"batch-{trainer.batches_trained:06d}.safetensors"
                trainer.save(path)
                print(f"Saved inference weights to {path}", flush=True)
            if (index + 1) % args.log_every and index + 1 != args.batches and not stop_requested:
                continue
            loss, policy, value, reward, collisions, coverage = metrics.tolist()
            logged_metrics.record(trainer.batches_trained, (loss, policy, value, reward, collisions, coverage))
            elapsed = time.perf_counter() - started
            steps = config.batch_size * config.episode_length
            print(f"batch {index + 1}/{args.batches} | loss {loss:.5f} policy {policy:.5f} value {value:.5f} | "
                  f"return {reward:.3f} collisions {collisions:.2f} coverage {coverage:.1%} | "
                  f"{elapsed:.3f}s {pending_batches * steps / elapsed:.1f} transitions/s", flush=True)
            if logger is not None and elapsed > 0:
                logger.log(step=(index + 1) * steps, loss=loss, reward=reward,
                           steps_per_second=pending_batches * steps / elapsed,
                           crashes=collisions * config.batch_size,
                           cells_explored=coverage * config.grid_width * config.grid_height)
            pending_batches = 0
            started = time.perf_counter()
    except BaseException as error:
        record_failure(error)
        raise
    finally:
        try:
            if trainer is not None:
                path = checkpoint_dir / "final.safetensors"
                trainer.save(path)
                print(f"Saved final inference weights to {path}", flush=True)
        except BaseException as error:
            record_failure(error)
            raise
        finally:
            try:
                try:
                    if recorder is not None:
                        recorder.close()
                finally:
                    if logger is not None:
                        logger.close()
            except BaseException as error:
                record_failure(error)
                raise
            finally:
                try:
                    actual_batches = trainer.batches_trained if trainer is not None else 0
                    steps_per_batch = config.batch_size * config.episode_length
                    interrupted = stop_requested or isinstance(failure, KeyboardInterrupt)
                    outcome = "interrupted" if interrupted else "failed" if failure is not None else "completed"
                    result = {
                        "schema_version": 1,
                        "outcome": outcome,
                        "budget_completed": actual_batches == args.batches,
                        "requested_batches": args.batches,
                        "requested_transitions": args.batches * steps_per_batch,
                        "actual_batches": actual_batches,
                        "actual_transitions": actual_batches * steps_per_batch,
                        "numerical_health": logged_metrics.health,
                        "logged_metrics": asdict(logged_metrics),
                        "error": (str(failure) or type(failure).__name__) if failure is not None else None,
                    }
                    temporary = result_file.with_name(result_file.name + ".tmp")
                    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                    temporary.replace(result_file)
                finally:
                    signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    main()
