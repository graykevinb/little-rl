import math
import random
import unittest
from collections import Counter
from dataclasses import FrozenInstanceError

from sim.maze import MazeGenerator, generate_maze


class MazeTests(unittest.TestCase):
    def test_closed_connected_tree_for_singleton_narrow_and_rectangular_grids(self):
        for width, height in ((1, 1), (1, 13), (17, 1), (3, 8), (9, 4)):
            for seed in (-19, 0, 73):
                with self.subTest(width=width, height=height, seed=seed):
                    maze = generate_maze(width, height, seed)
                    h, v = maze.horizontal_walls, maze.vertical_walls
                    self.assertEqual(len(h), height + 1)
                    self.assertTrue(all(len(row) == width for row in h))
                    self.assertEqual(len(v), height)
                    self.assertTrue(all(len(row) == width + 1 for row in v))
                    self.assertTrue(all(h[0]) and all(h[-1]))
                    self.assertTrue(all(row[0] and row[-1] for row in v))
                    passages = sum(not wall for row in h for wall in row)
                    passages += sum(not wall for row in v for wall in row)
                    self.assertEqual(passages, width * height - 1)
                    seen = {(0, 0)}
                    pending = [(0, 0)]
                    while pending:
                        x, z = pending.pop()
                        for nx, nz, wall in ((x - 1, z, v[z][x]), (x + 1, z, v[z][x + 1]),
                                             (x, z - 1, h[z][x]), (x, z + 1, h[z + 1][x])):
                            if not wall and (nx, nz) not in seen:
                                self.assertTrue(0 <= nx < width and 0 <= nz < height)
                                seen.add((nx, nz))
                                pending.append((nx, nz))
                    self.assertEqual(seen, {(x, z) for z in range(height) for x in range(width)})

    def test_metric_geometry_matches_each_wall_once(self):
        maze = generate_maze(4, 7, 29, wall_height=1.25)
        expected = set()
        for z, row in enumerate(maze.horizontal_walls):
            for x, wall in enumerate(row):
                if wall:
                    expected.add(frozenset(((x, 0, z), (x + 1, 0, z),
                                            (x + 1, 1.25, z), (x, 1.25, z))))
        for z, row in enumerate(maze.vertical_walls):
            for x, wall in enumerate(row):
                if wall:
                    expected.add(frozenset(((x, 0, z), (x, 0, z + 1),
                                            (x, 1.25, z + 1), (x, 1.25, z))))
        triangles = maze.scene.triangles
        self.assertEqual(len(triangles), 2 * (len(expected) + 1))
        floor = triangles[:2]
        self.assertEqual({p for t in floor for p in (t.v0, t.v1, t.v2)},
                         {(0, 0, 0), (4, 0, 0), (4, 0, 7), (0, 0, 7)})
        quads = Counter(frozenset(p for t in triangles[i:i + 2] for p in (t.v0, t.v1, t.v2))
                        for i in range(2, len(triangles), 2))
        self.assertEqual(quads, Counter({quad: 1 for quad in expected}))
        for triangle in triangles:
            a, b, c = triangle.v0, triangle.v1, triangle.v2
            ab = tuple(y - x for x, y in zip(a, b))
            ac = tuple(y - x for x, y in zip(a, c))
            cross = (ab[1]*ac[2] - ab[2]*ac[1], ab[2]*ac[0] - ab[0]*ac[2],
                     ab[0]*ac[1] - ab[1]*ac[0])
            self.assertGreater(math.hypot(*cross), 0)

    def test_spawn_is_inside_first_cell_and_faces_a_passage(self):
        for width, height in ((1, 1), (1, 5), (5, 1), (4, 6)):
            for wall_height in (0.2, 2.0):
                for seed in range(8):
                    maze = generate_maze(width, height, seed, wall_height)
                    eye, target = maze.spawn_eye, maze.spawn_target
                    self.assertTrue(0 < eye[0] < 1 and 0 < eye[2] < 1)
                    self.assertTrue(0 < eye[1] < wall_height)
                    self.assertEqual(target[1], eye[1])
                    if width * height == 1:
                        self.assertGreater(math.dist(eye, target), 0)
                    elif target[0] > eye[0]:
                        self.assertFalse(maze.vertical_walls[0][1])
                    else:
                        self.assertFalse(maze.horizontal_walls[1][0])

    def test_reproducible_stream_independent_of_grouping_and_global_rng(self):
        state = random.getstate()
        try:
            generator = MazeGenerator(71, 4, 3)
            first = generator.next_batch(2)
            random.seed(999)
            random.random()
            second = generator.next_batch(5)
            combined = first + second
            self.assertEqual(combined, MazeGenerator(71, 4, 3).next_batch(7))
            self.assertEqual(len({maze.seed for maze in combined}), 7)
            for maze in combined:
                self.assertEqual(maze, generate_maze(4, 3, maze.seed))
            self.assertNotEqual(combined, MazeGenerator(72, 4, 3).next_batch(7))
            before = random.getstate()
            generate_maze(3, 3, -1)
            MazeGenerator(8, 2, 2).next_batch(3)
            self.assertEqual(before, random.getstate())
        finally:
            random.setstate(state)

    def test_frozen_topology(self):
        maze = generate_maze(2, 2, 0)
        with self.assertRaises(FrozenInstanceError):
            maze.width = 3
        with self.assertRaises(TypeError):
            maze.horizontal_walls[0][0] = False

    def test_invalid_parameters_and_rejected_batch_do_not_advance_stream(self):
        for name in ("width", "height"):
            for invalid in (True, False, 0, -1, 1.0, "2", None):
                kwargs = {"width": 2, "height": 3, "seed": 0, name: invalid}
                with self.subTest(name=name, invalid=invalid):
                    with self.assertRaises(ValueError):
                        generate_maze(**kwargs)
                    with self.assertRaises(ValueError):
                        MazeGenerator(**kwargs)
        for invalid in (True, 1.5, "0", None):
            with self.assertRaises(ValueError):
                generate_maze(2, 3, invalid)
            with self.assertRaises(ValueError):
                MazeGenerator(invalid, 2, 3)
        for invalid in (True, 0, -1, float("inf"), float("nan"), "2", None, 10**1000):
            with self.assertRaises(ValueError):
                generate_maze(2, 3, 0, invalid)
            with self.assertRaises(ValueError):
                MazeGenerator(0, 2, 3, invalid)
        generator = MazeGenerator(9, 2, 3)
        for invalid in (True, False, 0, -1, 1.0, "2", None):
            with self.assertRaises(ValueError):
                generator.next_batch(invalid)
        self.assertEqual(generator.next_batch(2), MazeGenerator(9, 2, 3).next_batch(2))


if __name__ == "__main__":
    unittest.main()
