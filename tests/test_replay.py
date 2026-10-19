"""Isolated replay storage, API and actual CPU motion regressions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from interpret.replay import ReplayRecorder, read_episode, read_index
from interpret.server import create_app
from sim.maze import generate_maze


def advance(episode, state, action):
    x, z, heading = state
    if action >= 2:
        return x, z, (heading + (1 if action == 2 else -1)) % 4
    direction = (heading + (2 if action == 1 else 0)) % 4
    wall = (episode['horizontal_walls'][z + 1][x], episode['vertical_walls'][z][x + 1],
            episode['horizontal_walls'][z][x], episode['vertical_walls'][z][x])[direction]
    nx = x + (direction == 1) - (direction == 3)
    nz = z + (direction == 0) - (direction == 2)
    if not wall and 0 <= nx < episode['width'] and 0 <= nz < episode['height']:
        x, z = nx, nz
    return x, z, heading


class ReplayTests(unittest.TestCase):
    def test_unsafe_recording_names_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("invalid name", ".hidden", "x" * 129):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ReplayRecorder(Path(root) / name)
                self.assertFalse((Path(root) / name).exists())

    def test_roundtrip_multiple_batches_and_api(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'demo'
            mazes = (generate_maze(3, 2, 8), generate_maze(3, 2, 9))
            actions = np.array([[0, 1], [2, 3], [1, 0], [3, 2], [0, 0]], dtype=np.uint8)
            with ReplayRecorder(directory, queue_size=1) as recorder:
                recorder.submit(mazes, actions, batch=0)
                recorder.submit(mazes[:1], actions[:, :1], batch=1)
            self.assertEqual(len(read_index(directory)), 3)
            for index in range(3):
                member = index if index < 2 else 0
                episode = read_episode(directory, index)
                self.assertEqual(episode['actions'], actions[:, member].tolist())
                self.assertEqual(episode['horizontal_walls'], [list(row) for row in mazes[member].horizontal_walls])
                self.assertEqual(episode['vertical_walls'], [list(row) for row in mazes[member].vertical_walls])
            app = create_app(Path(root) / 'runs', replays_dir=Path(root))
            client = app.test_client()
            self.assertEqual(client.get('/api/replays').json, [{'id': 'demo', 'episodes': 3}])
            self.assertEqual(len(client.get('/api/replays/demo').json['episodes']), 3)
            self.assertEqual(client.get('/api/replays/demo/episodes/2').json['actions'], actions[:, 0].tolist())
            self.assertEqual(client.get('/api/replays/demo/episodes/3').status_code, 404)
            outside = Path(root) / 'outside'
            outside.symlink_to(directory, target_is_directory=True)
            self.assertEqual(client.get('/api/replays/outside').status_code, 404)
            with self.assertRaises(FileExistsError):
                ReplayRecorder(directory)

    def test_interrupted_tails_and_truncated_batch(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / 'recording'
            with ReplayRecorder(directory) as recorder:
                for batch in range(2):
                    recorder.submit((generate_maze(1, 1, batch),), np.array([[0], [3]], dtype=np.uint8), batch=batch)
            entries = read_index(directory)
            with (directory / 'index.jsonl').open('a') as index:
                index.write('{"version":1')
            with (directory / 'batches.bin').open('ab') as data:
                data.write(b'uncommitted')
            self.assertEqual(len(read_index(directory)), 2)
            self.assertEqual(read_episode(directory, 0)['initial']['heading'], 1)
            with (directory / 'batches.bin').open('r+b') as data:
                data.truncate(entries[1]['end'] - 1)
            self.assertEqual(len(read_index(directory)), 1)
            self.assertEqual(read_episode(directory, 0)['actions'], [0, 3])

    def test_writer_failure_surfaces_and_closes(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('interpret.replay.os.fsync', side_effect=OSError('disk failed')):
                recorder = ReplayRecorder(Path(root) / 'failed')
                with self.assertRaisesRegex(RuntimeError, 'writer failed'):
                    recorder.close()
            self.assertFalse(recorder._thread.is_alive())

    def test_actual_cpu_dynamics_trajectory(self):
        from tinygrad import Tensor, dtypes
        from sim.dynamics import MazeDynamics
        for width, height in ((1, 1), (1, 3), (4, 3)):
            with self.subTest(width=width, height=height), tempfile.TemporaryDirectory() as root:
                maze = generate_maze(width, height, 19)
                actions = np.random.default_rng(13).integers(0, 4, size=(24, 1), dtype=np.uint8)
                directory = Path(root) / 'trajectory'
                with ReplayRecorder(directory) as recorder:
                    recorder.submit((maze,), actions, batch=0)
                episode = read_episode(directory, 0)
                dynamics = MazeDynamics((maze,), 'CPU')
                state = (0, 0, episode['initial']['heading'])
                for action in episode['actions']:
                    state = advance(episode, state, action)
                    dynamics.step(Tensor([action], device='CPU', dtype=dtypes.int32))
                    self.assertEqual(state, (dynamics.x.item(), dynamics.z.item(), dynamics.heading.item()))


if __name__ == '__main__':
    unittest.main()
