"""Headless 64x64 grayscale CNN-LSTM actor-critic training on closed maze batches."""

import argparse
import math
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from tinygrad import Device, Tensor
from tinygrad.nn.state import get_state_dict, safe_save

from interpret.client import RunLogger
from sim.dynamics import MazeDynamics
from sim.environments import MazeEnvironments
from train.learner import ActorCritic, Learner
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

    No viewer is imported. Device-to-host transfers are the CLI's batch-level
    metrics/checkpoint only; this method returns device-resident scalar metrics.
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = Device.canonicalize(config.device)
        Tensor.manual_seed(config.seed)
        self.model = ActorCritic(self.device, mixed_precision=config.mixed_precision_training)
        self.learner = Learner(self.model, learning_rate=config.learning_rate, gamma=config.gamma)
        self.environments = MazeEnvironments(seed=config.seed, grid_width=config.grid_width,
                                            grid_height=config.grid_height, width=64, height=64,
                                            device=self.device, precision=config.simulator_precision)
        self.batches_trained = 0

    def train_batch(self) -> Tensor:
        """Return [loss, policy_loss, value_loss, return, collisions, coverage]."""
        batch = self.environments.next_batch(self.config.batch_size)
        dynamics = MazeDynamics(batch.mazes, self.device)
        rollout = collect_rollout(batch, dynamics, self.learner, self.config.episode_length)
        losses = self.learner.update(rollout.observations, rollout.actions, rollout.rewards)
        episode_return = rollout.rewards.sum(axis=0).mean()
        collisions = rollout.collisions.float().mean()
        coverage = dynamics.visited.float().mean()
        metrics = Tensor.cat(losses, Tensor.stack(episode_return, collisions, coverage)).detach().realize()
        self.batches_trained += 1
        return metrics

    def save(self, path: str | Path) -> None:
        """Save inference weights; this is not an optimizer-resume checkpoint."""
        safe_save(get_state_dict(self.model), str(path))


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
    checkpoint_root = Path("checkpoints")
    checkpoint_root.mkdir(exist_ok=True)
    checkpoint_dir = Path(mkdtemp(prefix=time.strftime("%Y%m%dT%H%M%SZ-", time.gmtime()),
                                 dir=checkpoint_root))
    trainer = None
    logger = None
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        if not stop_requested:
            stop_requested = True
            # Avoid reentrant buffered I/O from a signal handler.
            os.write(2, b"\nStop requested; finishing the current batch before saving final weights.\n")

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    try:
        trainer = HeadlessTrainer(config)
        print(f"{trainer.device} | headless recurrent A2C | CNN-LSTM | 64x64 grayscale | maze {config.grid_width}x{config.grid_height} | "
              f"batch {config.batch_size} | episode length {config.episode_length} | "
              f"simulator {config.simulator_precision} | training "
              f"{'mixed-fp16' if config.mixed_precision_training else 'fp32'}", flush=True)
        print(f"Checkpoints: {checkpoint_dir} | save every {args.save_every} batches", flush=True)
        if not args.no_interpret:
            logger = RunLogger(
                name=f"maze {config.grid_width}x{config.grid_height} seed {config.seed}",
                server=args.interpret_url,
                meta={
                    "seed": config.seed,
                    "grid": f"{config.grid_width}x{config.grid_height}",
                    "batch_size": config.batch_size,
                    "episode_length": config.episode_length,
                    "simulator_precision": config.simulator_precision,
                    "mixed_precision_training": config.mixed_precision_training,
                    "device": trainer.device,
                    "checkpoint_dir": str(checkpoint_dir.resolve()),
                    "save_every": args.save_every,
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
    finally:
        try:
            if trainer is not None:
                path = checkpoint_dir / "final.safetensors"
                trainer.save(path)
                print(f"Saved final inference weights to {path}", flush=True)
        finally:
            try:
                if logger is not None:
                    logger.close()
            finally:
                signal.signal(signal.SIGINT, previous_sigint)


if __name__ == "__main__":
    main()
