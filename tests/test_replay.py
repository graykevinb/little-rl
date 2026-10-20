"""Isolated replay storage, API and actual CPU motion regressions."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from interpret.replay import ReplayRecorder, read_episode, read_index
from interpret.replay import ReplayReader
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


class ReplayMetricsTests(unittest.TestCase):
    @staticmethod
    def append_recording(directory, fragment):
        """Append a real recorder's completed batch, publishing its index last."""
        existing = read_index(directory)
        entries = read_index(fragment)
        offset = (directory / 'batches.bin').stat().st_size - 8
        with (fragment / 'batches.bin').open('rb') as source:
            source.read(8)
            with (directory / 'batches.bin').open('ab') as target:
                target.write(source.read())
        for entry in entries:
            entry['index'] += len(existing)
            entry['offset'] += offset
            entry['end'] += offset
        with (directory / 'index.jsonl').open('a') as index:
            index.write(json.dumps({'version': 1, 'episodes': entries}) + '\n')

    def test_terminal_metrics_match_turn_backward_wall_and_revisit_rewards(self):
        square = replace(
            generate_maze(2, 2, 0),
            horizontal_walls=((True, True), (False, True), (True, True)),
            vertical_walls=((True, False, True), (True, False, True)),
        )
        cases = (
            (square, [1, 0, 0, 2, 1, 3, 1, 3, 0, 2, 0, 1, 2, 0, 2, 0],
             [-.051, .999, -.051, -.001, -.051, -.001, -.001, -.001,
              .999, -.001, .999, -.001, -.001, -.001, -.001, -.051], 4, 4),
            (generate_maze(1, 3, 0), [0, 0, 1, 2, 0, 3, 1],
             [.999, .999, -.001, -.001, -.051, -.001, -.001], 3, 1),
            (generate_maze(1, 1, 0), [], [], 1, 0),
            (generate_maze(1, 1, 0), [2, 3] * 63, [-.001] * 126, 1, 0),
        )
        for maze, actions, rewards, explored, crashes in cases:
            with self.subTest(actions=actions), tempfile.TemporaryDirectory() as root:
                directory = Path(root) / 'recording'
                with ReplayRecorder(directory) as recorder:
                    recorder.submit((maze,), np.array(actions, dtype=np.uint8).reshape(-1, 1), batch=0)
                expected_return = 0.0
                for reward in rewards:
                    expected_return += float(np.float32(reward))
                with ReplayReader(directory) as recording:
                    self.assertEqual(recording.summaries(), [{
                        'index': 0, 'episode_return': expected_return, 'cells_explored': explored,
                        'crashes': crashes, 'steps': len(actions),
                    }])

    def test_metrics_api_empty_append_and_uncommitted_tail(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            directory = root / 'replays' / 'demo'
            with ReplayRecorder(directory):
                pass
            client = create_app(root / 'runs', replays_dir=root / 'replays').test_client()
            self.assertEqual(client.get('/api/replays/demo/metrics').json, {'id': 'demo', 'episodes': []})
            fragment = root / 'fragment'
            with ReplayRecorder(fragment) as recorder:
                recorder.submit((generate_maze(2, 1, 0), generate_maze(1, 1, 0)),
                                np.array([[0, 0], [1, 2]], dtype=np.uint8), batch=0)
            self.append_recording(directory, fragment)
            response = client.get('/api/replays/demo/metrics')
            expected = [
                {'index': 0, 'episode_return': float(np.float32(.999)) + float(np.float32(-.001)),
                 'cells_explored': 2, 'crashes': 0, 'steps': 2},
                {'index': 1, 'episode_return': float(np.float32(-.051)) + float(np.float32(-.001)),
                 'cells_explored': 1, 'crashes': 1, 'steps': 2},
            ]
            self.assertEqual(response.json, {'id': 'demo', 'episodes': expected})
            self.assertEqual(client.get('/api/replays/demo/metrics').json, response.json)
            self.append_recording(directory, fragment)
            appended = client.get('/api/replays/demo/metrics').json
            self.assertEqual(appended['episodes'], expected + [{**item, 'index': item['index'] + 2} for item in expected])
            with (directory / 'index.jsonl').open('a') as index:
                index.write('{"version":1')
            with (directory / 'batches.bin').open('ab') as binary:
                binary.write(b'uncommitted')
            self.assertEqual(client.get('/api/replays/demo/metrics').json, appended)

    def test_metrics_cache_replaces_same_count_and_same_size_recording(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            directory = root / 'replays' / 'demo'
            replacement = root / 'replacement'
            maze = generate_maze(2, 1, 0)
            for path, action in ((directory, 0), (replacement, 1)):
                with ReplayRecorder(path) as recorder:
                    recorder.submit((maze,), np.array([[action]], dtype=np.uint8), batch=0)
            self.assertEqual(read_index(directory), read_index(replacement))
            client = create_app(root / 'runs', replays_dir=root / 'replays').test_client()
            first = client.get('/api/replays/demo/metrics').json['episodes'][0]
            self.assertEqual(first['cells_explored'], 2)
            for name in ('batches.bin', 'index.jsonl'):
                os.replace(replacement / name, directory / name)
            replaced = client.get('/api/replays/demo/metrics').json['episodes'][0]
            self.assertEqual(replaced, {
                'index': 0, 'episode_return': float(np.float32(-.051)),
                'cells_explored': 1, 'crashes': 1, 'steps': 1,
            })
            # An in-place rewrite also invalidates despite identical index entries.
            with (directory / 'batches.bin').open('r+b') as binary:
                binary.seek(-1, 2)
                binary.write(b'\x00')
            stat = (directory / 'batches.bin').stat()
            os.utime(directory / 'batches.bin', ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
            self.assertEqual(client.get('/api/replays/demo/metrics').json['episodes'][0], first)

    def test_metrics_invalid_files_and_recording_ids_are_not_found(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            directory = root / 'demo'
            with ReplayRecorder(directory) as recorder:
                recorder.submit((generate_maze(1, 1, 0),), np.array([[0]], dtype=np.uint8), batch=0)
            client = create_app(root / 'runs', replays_dir=root).test_client()
            (root / 'linked').symlink_to(directory, target_is_directory=True)
            for replay_id in ('missing', 'invalid name', 'linked'):
                self.assertEqual(client.get(f'/api/replays/{replay_id}/metrics').status_code, 404)
            with (directory / 'batches.bin').open('r+b') as binary:
                binary.seek(8)
                binary.write(b'\x00\x00\x00\x00')
            self.assertEqual(client.get('/api/replays/demo/metrics').status_code, 404)
            with (directory / 'batches.bin').open('r+b') as binary:
                binary.write(b'invalid!')
            self.assertEqual(client.get('/api/replays/demo/metrics').status_code, 404)

    def test_catalog_orders_by_committed_index_time_and_id(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for name, timestamp in (('older', 10), ('new-b', 20), ('new-a', 20)):
                with ReplayRecorder(root / name):
                    pass
                os.utime(root / name / 'index.jsonl', ns=(timestamp, timestamp))
            os.utime(root / 'older' / 'batches.bin', ns=(30, 30))
            client = create_app(root / 'runs', replays_dir=root).test_client()
            self.assertEqual(client.get('/api/replays').json, [
                {'id': 'new-a', 'episodes': 0}, {'id': 'new-b', 'episodes': 0}, {'id': 'older', 'episodes': 0},
            ])


if __name__ == '__main__':
    unittest.main()
