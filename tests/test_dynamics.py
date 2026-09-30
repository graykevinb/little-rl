import unittest
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch

from tinygrad import Device, Tensor, dtypes

from sim.dynamics import BACKWARD, FORWARD, TURN_LEFT, TURN_RIGHT, MazeDynamics
from sim.maze import Maze
from sim.scene import TriangleMesh


def backends():
    return ["CPU"] + (["METAL"] if Device.DEFAULT.split(":")[0] == "METAL" else [])


def topology(width, height, passages=(), *, wall_height=2.0, open_boundaries=False):
    horizontal = [[True] * width for _ in range(height + 1)]
    vertical = [[True] * (width + 1) for _ in range(height)]
    for x, z, nx, nz in passages:
        if nx != x:
            vertical[z][max(x, nx)] = False
        else:
            horizontal[max(z, nz)][x] = False
    if open_boundaries:
        horizontal[0] = horizontal[-1] = [False] * width
        for row in vertical:
            row[0] = row[-1] = False
    return Maze(width, height, 0, tuple(map(tuple, horizontal)), tuple(map(tuple, vertical)),
                TriangleMesh(()), wall_height)


def open_grid(width, height, **kwargs):
    passages = [(x, z, x + 1, z) for z in range(height) for x in range(width - 1)]
    passages += [(x, z, x, z + 1) for z in range(height - 1) for x in range(width)]
    return topology(width, height, passages, **kwargs)


def actions(values, device):
    return Tensor(values, device=device, dtype=dtypes.int32).realize()


def pose(dynamics, xs, zs, headings):
    dynamics.x.assign(actions(xs, dynamics.device)).realize()
    dynamics.z.assign(actions(zs, dynamics.device)).realize()
    dynamics.heading.assign(actions(headings, dynamics.device)).realize()


def camera_rows(x, z, heading, eye_height):
    dx, dz = ((0, 1), (1, 0), (0, -1), (-1, 0))[heading]
    return [[x + 0.5, eye_height, z + 0.5], [-dz, 0.0, dx], [0.0, 1.0, 0.0], [dx, 0.0, dz]]


def reference_step(maze, state, action):
    x, z, heading, visited = state
    collision, first = False, False
    if action in (TURN_LEFT, TURN_RIGHT):
        heading = (heading + (1 if action == TURN_LEFT else -1)) % 4
    else:
        direction = (heading + (2 if action == BACKWARD else 0)) % 4
        dx, dz = ((0, 1), (1, 0), (0, -1), (-1, 0))[direction]
        nx, nz = x + dx, z + dz
        wall = (maze.vertical_walls[z][max(x, nx)] if dx
                else maze.horizontal_walls[max(z, nz)][x])
        collision = wall or not (0 <= nx < maze.width and 0 <= nz < maze.height)
        if not collision:
            x, z = nx, nz
            first = (x, z) not in visited
            visited = visited | {(x, z)}
    return (x, z, heading, visited), float(first) - 0.001 - 0.05 * collision, collision


class MazeDynamicsTests(unittest.TestCase):
    def assert_rewards(self, actual, expected):
        self.assertEqual(actual.shape, (len(expected),))
        self.assertEqual(actual.dtype, dtypes.float32)
        for value, reward in zip(actual.tolist(), expected):
            self.assertAlmostEqual(value, reward, places=6)

    def assert_state(self, dynamics, xs, zs, headings):
        self.assertEqual(dynamics.x.tolist(), xs)
        self.assertEqual(dynamics.z.tolist(), zs)
        self.assertEqual(dynamics.heading.tolist(), headings)

    def test_forward_and_backward_open_edges_in_every_heading(self):
        headings = [0, 1, 2, 3] * 2
        expected_x = [1, 2, 1, 0, 1, 0, 1, 2]
        expected_z = [2, 1, 0, 1, 0, 1, 2, 1]
        maze = open_grid(3, 3)
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics((maze,) * 8, device)
                pose(dynamics, [1] * 8, [1] * 8, headings)
                rewards, collisions = dynamics.step(actions([FORWARD] * 4 + [BACKWARD] * 4, device))
                self.assert_state(dynamics, expected_x, expected_z, headings)
                self.assert_rewards(rewards, [0.999] * 8)
                self.assertEqual(rewards.device, device)
                self.assertEqual(collisions.shape, (8,))
                self.assertEqual(collisions.dtype, dtypes.bool)
                self.assertEqual(collisions.device, device)
                self.assertEqual(collisions.tolist(), [False] * 8)
                for row, x, z in zip(dynamics.visited.tolist(), expected_x, expected_z):
                    self.assertEqual(row, [index in (0, z * 3 + x) for index in range(9)])

    def test_blocked_internal_edges_preserve_pose_in_every_heading(self):
        maze = topology(3, 3)
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics((maze,) * 8, device)
                headings = [0, 1, 2, 3] * 2
                pose(dynamics, [1] * 8, [1] * 8, headings)
                rewards, collisions = dynamics.step(actions([FORWARD] * 4 + [BACKWARD] * 4, device))
                self.assert_state(dynamics, [1] * 8, [1] * 8, headings)
                self.assert_rewards(rewards, [-0.051] * 8)
                self.assertEqual(collisions.tolist(), [True] * 8)
                self.assertEqual(dynamics.visited.tolist(), [[True] + [False] * 8] * 8)

    def test_borders_never_wrap_even_if_wall_table_has_missing_border(self):
        headings = [0, 1, 2, 3] * 2
        xs, zs = [1, 2, 1, 0, 1, 0, 1, 2], [1, 0, 0, 1, 0, 0, 1, 1]
        for device in backends():
            for missing_border in (False, True):
                with self.subTest(device=device, missing_border=missing_border):
                    maze = open_grid(3, 2, open_boundaries=missing_border)
                    dynamics = MazeDynamics((maze,) * 8, device)
                    pose(dynamics, xs, zs, headings)
                    rewards, collisions = dynamics.step(actions([FORWARD] * 4 + [BACKWARD] * 4, device))
                    self.assert_state(dynamics, xs, zs, headings)
                    self.assert_rewards(rewards, [-0.051] * 8)
                    self.assertEqual(collisions.tolist(), [True] * 8)
                    self.assertEqual(dynamics.visited.tolist(), [[True] + [False] * 5] * 8)

    def test_turns_are_camera_consistent_and_not_collisions(self):
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics((topology(1, 1),) * 8, device)
                headings = [0, 1, 2, 3] * 2
                pose(dynamics, [0] * 8, [0] * 8, headings)
                rewards, collisions = dynamics.step(actions([TURN_LEFT] * 4 + [TURN_RIGHT] * 4, device))
                expected = [1, 2, 3, 0, 3, 0, 1, 2]
                self.assert_state(dynamics, [0] * 8, [0] * 8, expected)
                self.assert_rewards(rewards, [-0.001] * 8)
                self.assertEqual(collisions.tolist(), [False] * 8)
                self.assertEqual(dynamics.visited.tolist(), [[True]] * 8)
                self.assertEqual(dynamics.cameras().tolist(), [camera_rows(0, 0, h, 0.5) for h in expected])

    def test_first_visits_revisits_and_blocked_movement_rewards(self):
        maze = topology(3, 1, ((0, 0, 1, 0), (1, 0, 2, 0)))
        sequence = [FORWARD, FORWARD, FORWARD, BACKWARD, BACKWARD, BACKWARD, TURN_LEFT, FORWARD, TURN_RIGHT, FORWARD]
        expected_x = [1, 2, 2, 1, 0, 0, 0, 0, 0, 1]
        expected_h = [1, 1, 1, 1, 1, 1, 2, 2, 1, 1]
        expected_rewards = [0.999, 0.999, -0.051, -0.001, -0.001, -0.051, -0.001, -0.051, -0.001, -0.001]
        expected_collisions = [False, False, True, False, False, True, False, True, False, False]
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics((maze,), device)
                self.assertEqual(dynamics.visited.tolist(), [[True, False, False]])
                for index, action in enumerate(sequence):
                    rewards, collisions = dynamics.step(actions([action], device))
                    self.assert_state(dynamics, [expected_x[index]], [0], [expected_h[index]])
                    self.assert_rewards(rewards, [expected_rewards[index]])
                    self.assertEqual(collisions.tolist(), [expected_collisions[index]])
                    self.assertEqual(dynamics.visited.tolist(), [[True, True, index > 0]])

    def test_environments_have_independent_topology_and_exploration(self):
        mazes = (topology(2, 2, ((0, 0, 1, 0),)),
                 topology(2, 2, ((0, 0, 0, 1), (0, 1, 1, 1))), open_grid(2, 2))
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics(mazes, device)
                pose(dynamics, [0, 0, 0], [0, 0, 0], [1, 1, 0])
                rewards, collisions = dynamics.step(actions([FORWARD] * 3, device))
                self.assert_state(dynamics, [1, 0, 0], [0, 0, 1], [1, 1, 0])
                self.assert_rewards(rewards, [0.999, -0.051, 0.999])
                self.assertEqual(collisions.tolist(), [False, True, False])
                self.assertEqual(dynamics.visited.tolist(), [[True, True, False, False],
                                                           [True, False, False, False], [True, False, True, False]])
                rewards, collisions = dynamics.step(actions([BACKWARD] * 3, device))
                self.assert_state(dynamics, [0, 0, 0], [0, 0, 0], [1, 1, 0])
                self.assert_rewards(rewards, [-0.001, -0.051, -0.001])
                self.assertEqual(collisions.tolist(), [False, True, False])

    def test_repeated_updates_and_cameras_after_capture_without_readback(self):
        mazes = (open_grid(2, 2, wall_height=0.6), topology(2, 2))
        first = [FORWARD, TURN_RIGHT, FORWARD, TURN_RIGHT, FORWARD, TURN_RIGHT, FORWARD, TURN_RIGHT]
        second = [FORWARD, TURN_LEFT, BACKWARD, TURN_RIGHT, FORWARD, TURN_LEFT, BACKWARD, TURN_RIGHT]
        sequence = list(zip(first, second)) * 3
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics(mazes, device)
                states = [(0, 0, 1, {(0, 0)}), (0, 0, 1, {(0, 0)})]
                expected, snapshots = [], []
                # A future CPU fallback would violate the training hot-path contract.
                with ExitStack() as stack:
                    for name in ("item", "data", "numpy", "tolist"):
                        stack.enter_context(patch.object(Tensor, name, side_effect=AssertionError("GPU state readback")))
                    for batch_actions in sequence:
                        rewards, collisions = dynamics.step(actions(batch_actions, device))
                        cameras = dynamics.cameras()
                        snapshots.append(tuple(t.clone().realize() for t in
                                               (dynamics.x, dynamics.z, dynamics.heading, dynamics.visited,
                                                rewards, collisions, cameras)))
                        results = [reference_step(maze, state, action)
                                   for maze, state, action in zip(mazes, states, batch_actions)]
                        states = [result[0] for result in results]
                        expected.append((states, [result[1] for result in results], [result[2] for result in results]))
                for snapshot, (states, rewards, collisions) in zip(snapshots, expected):
                    x, z, heading, visited, actual_rewards, actual_collisions, cameras = snapshot
                    self.assertEqual(x.tolist(), [state[0] for state in states])
                    self.assertEqual(z.tolist(), [state[1] for state in states])
                    self.assertEqual(heading.tolist(), [state[2] for state in states])
                    self.assertEqual(visited.tolist(), [[(cx, cz) in state[3] for cz in range(2) for cx in range(2)]
                                                       for state in states])
                    self.assert_rewards(actual_rewards, rewards)
                    self.assertEqual(actual_collisions.tolist(), collisions)
                    expected_cameras = [camera_rows(*state[:3], maze.spawn_eye[1]) for maze, state in zip(mazes, states)]
                    for actual, wanted in zip(cameras.flatten().tolist(), [value for frame in expected_cameras for row in frame for value in row]):
                        self.assertAlmostEqual(actual, wanted, places=6)

    def test_initial_camera_matches_spawn_target_and_per_maze_eye_height(self):
        mazes = (topology(2, 2, ((0, 0, 1, 0),)),
                 topology(2, 2, ((0, 0, 0, 1),), wall_height=0.4), topology(2, 2, wall_height=0.8))
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics(mazes, device)
                self.assert_state(dynamics, [0] * 3, [0] * 3, [1, 0, 1])
                camera = dynamics.cameras()
                self.assertEqual(camera.shape, (3, 4, 3))
                self.assertEqual(camera.dtype, dtypes.float32)
                self.assertEqual(camera.device, device)
                expected = [camera_rows(0, 0, heading, maze.spawn_eye[1]) for maze, heading in zip(mazes, (1, 0, 1))]
                for actual, wanted in zip(camera.flatten().tolist(), [value for frame in expected for row in frame for value in row]):
                    self.assertAlmostEqual(actual, wanted, places=6)
                for field in (dynamics.x, dynamics.z, dynamics.heading):
                    self.assertEqual(field.shape, (3,))
                    self.assertEqual(field.dtype, dtypes.int32)
                    self.assertEqual(field.device, device)
                self.assertEqual(dynamics.visited.shape, (3, 4))
                self.assertEqual(dynamics.visited.dtype, dtypes.bool)
                self.assertEqual(dynamics.visited.device, device)

    def test_invalid_topology_and_action_interfaces_are_rejected(self):
        maze = topology(2, 2)
        for mazes in ((), (object(),), (maze, topology(1, 1)),
                      (replace(maze, width=0),), (replace(maze, horizontal_walls=((True, True),)),),
                      (replace(maze, vertical_walls=((True, True),) * 2),),
                      (replace(maze, horizontal_walls=((1, True),) * 3),)):
            with self.subTest(mazes=mazes), self.assertRaises(ValueError):
                MazeDynamics(mazes, "CPU")
        for device in backends():
            with self.subTest(device=device):
                dynamics = MazeDynamics((maze,), device)
                for invalid in ([FORWARD], Tensor([FORWARD, FORWARD], device=device, dtype=dtypes.int32),
                                Tensor([[FORWARD]], device=device, dtype=dtypes.int32),
                                Tensor([float(FORWARD)], device=device, dtype=dtypes.float32),
                                Tensor([FORWARD], device=device, dtype=dtypes.int64)):
                    with self.assertRaises(ValueError):
                        dynamics.step(invalid)
                if device == "METAL":
                    with self.assertRaises(ValueError):
                        dynamics.step(actions([FORWARD], "CPU"))


if __name__ == "__main__":
    unittest.main()
