import math
import random
import unittest

from tinygrad import Device, Tensor, dtypes

from sim.bvh import MetalBVH
from sim.scene import Triangle, TriangleMesh


def scalar_hit(triangles, origin, direction):
    def sub(a, b):
        return tuple(x-y for x, y in zip(a, b))

    def cross(a, b):
        return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    result = (1e6, -1, 0.0, 0.0)
    for index, triangle in enumerate(triangles):
        e1, e2 = sub(triangle.v1, triangle.v0), sub(triangle.v2, triangle.v0)
        p = cross(direction, e2)
        determinant = dot(e1, p)
        if abs(determinant) <= math.hypot(*cross(e1, e2))*1e-8:
            continue
        s = sub(origin, triangle.v0)
        u = dot(s, p)/determinant
        q = cross(s, e1)
        v = dot(direction, q)/determinant
        distance = dot(e2, q)/determinant
        if u >= -1e-6 and v >= -1e-6 and u+v <= 1.000001 and 1e-4 < distance < result[0]:
            result = (distance, index, u, v)
    return result


@unittest.skipUnless(Device.DEFAULT.split(":")[0] == "METAL", "Requires Metal")
class MetalBVHTests(unittest.TestCase):
    def query(self, triangles, origin, directions):
        bvh = MetalBVH(TriangleMesh(tuple(triangles)), "METAL")
        outputs = bvh.intersect(Tensor(origin, device="METAL", dtype=dtypes.float32).realize(),
                                Tensor(directions, device="METAL", dtype=dtypes.float32).realize())
        Tensor.realize(*outputs)
        return list(zip(*(t.tolist() for t in outputs)))

    def query_batch(self, scenes, origins, directions):
        bvh = MetalBVH(tuple(TriangleMesh(tuple(triangles)) for triangles in scenes), "METAL")
        outputs = bvh.intersect_batch(Tensor(origins, device="METAL", dtype=dtypes.float32).realize(),
                                     Tensor(directions, device="METAL", dtype=dtypes.float32).realize())
        Tensor.realize(*outputs)
        return list(zip(*(t.tolist() for t in outputs)))

    def test_closest_hit_and_barycentrics_match_scalar_reference(self):
        rng = random.Random(123)
        triangles = []
        for _ in range(47):
            x, y, z = rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-3, 2)
            triangles.append(Triangle((x-0.8, y-0.7, z), (x+0.9, y-0.7, z), (x, y+0.9, z), (1, 0, 0)))
        origin = (0.0, 0.0, 5.0)
        targets = [tuple(sum(v[axis] for v in (t.v0, t.v1, t.v2))/3 for axis in range(3)) for t in triangles]
        targets += [(x*0.5, y*0.5, 0.0) for x in range(-10, 11) for y in range(-10, 11)]
        directions = []
        for target in targets:
            delta = tuple(b-a for a, b in zip(origin, target))
            length = math.hypot(*delta)
            directions.append(tuple(x/length for x in delta))
        actual = self.query(triangles, origin, directions)
        for direction, hit in zip(directions, actual):
            expected = scalar_hit(triangles, origin, direction)
            self.assertEqual(hit[1], expected[1])
            for index in (0, 2, 3):
                self.assertAlmostEqual(hit[index], expected[index], delta=2e-5)

    def test_equal_distance_uses_original_id_not_traversal_order(self):
        triangles = [Triangle((-1, -1, 0), (4, -1, 0), (-1, 4, 0), (1, 0, 0)),
                     Triangle((-4, -1, 0), (1, -1, 0), (1, 4, 0), (0, 1, 0))]
        triangles += [Triangle((x, -1, 0), (x+1, -1, 0), (x, 1, 0), (0, 0, 1)) for x in (-20, -15, -10, 10, 15, 20)]
        hit = self.query(triangles, (0, 0, 3), [(0, 0, -1)])[0]
        self.assertEqual(hit[1], 0)
        self.assertEqual(hit[0], 3.0)
        self.assertAlmostEqual(hit[2], 0.2, places=6)
        self.assertAlmostEqual(hit[3], 0.2, places=6)

    def test_coincident_box_centers_preserve_nearest_hit_and_original_id(self):
        # Power-of-two scales keep the equal distances exactly tied in float32.
        radii = [2**i for i in range(17)]
        triangles = [Triangle((-r, -r, 0), (r, -r, 0), (0, r, 0), (1, 0, 0)) for r in radii]
        hits = self.query(triangles, (0, 0, 3), [(0, 0, -1), (0, 0, 1)])
        self.assertEqual(hits[0], (3.0, 0, 0.25, 0.5))
        self.assertEqual(hits[1], (1e6, -1, 0.0, 0.0))

    def test_large_overlapping_bounds_do_not_hide_small_nearest_triangle(self):
        large = Triangle((-1000, -1000, -2), (1000, -1000, -2), (0, 1000, -2), (0, 1, 0))
        small = Triangle((-1, -1, 1), (1, -1, 1), (0, 1, 1), (1, 0, 0))
        offscreen = [Triangle((x, -1, 0), (x+1, -1, 0), (x, 1, 0), (0, 0, 1)) for x in range(10, 30, 2)]
        triangles = (large, *offscreen, small)
        hits = self.query(triangles, (0, 0, 3), [(0, 0, -1), (0.2, 0, -1)])
        for hit in hits:
            self.assertEqual(hit[1], len(triangles)-1)
            self.assertEqual(hit[0], 2.0)

    def test_parallel_slab_boundary_and_back_face(self):
        triangle = Triangle((0, -1, 0), (2, -1, 0), (0, 1, 0), (1, 0, 0))
        for origin, directions, ids in [((0, 0, 3), [(0, 0, -1), (0, 1, 0), (-1, 0, 0)], [0, -1, -1]),
                                        ((0, 0, -3), [(0, 0, 1), (0, 0, -1)], [0, -1])]:
            hits = self.query((triangle,), origin, directions)
            self.assertEqual([h[1] for h in hits], ids)
            self.assertEqual(hits[0][0], 3.0)

    def test_empty_scene_returns_explicit_miss(self):
        hits = self.query((), (0, 0, 0), [(0, 0, -1), (0, 1, 0)])
        self.assertEqual(hits, [(1e6, -1, 0.0, 0.0)]*2)

    def test_batch_overlapping_scenes_never_share_hits_and_preserve_local_ties(self):
        center = Triangle((-1, -1, 0), (1, -1, 0), (0, 1, 0), (1, 0, 0))
        right = Triangle((3, -1, 2), (5, -1, 2), (4, 1, 2), (0, 1, 0))
        nearer = Triangle((-1, -1, 2), (1, -1, 2), (0, 1, 2), (0, 0, 1))
        far_right = Triangle((9, -1, 1), (11, -1, 1), (10, 1, 1), (1, 1, 0))
        scenes = ((center, right), (nearer, nearer, far_right))
        directions = [[(0, 0, -1), (4, 0, -1), (10, 0, -2)]]*2
        hits = self.query_batch(scenes, [(0, 0, 3)]*2, directions)
        self.assertEqual(hits, [(3.0, 0, 0.25, 0.5), (1.0, 1, 0.25, 0.5), (1e6, -1, 0.0, 0.0),
                                (1.0, 2, 0.25, 0.5), (1e6, -1, 0.0, 0.0), (1.0, 4, 0.25, 0.5)])

    def test_batch_ragged_trees_with_empty_middle_scene(self):
        scenes = (tuple(Triangle((x-1, -1, 0), (x+1, -1, 0), (x, 1, 0), (1, 0, 0))
                        for x in (0, 4, 8)),
                  (),
                  tuple(Triangle((x-1, -1, 1), (x+1, -1, 1), (x, 1, 1), (0, 1, 0))
                        for x in (0, 4, 8, 12, 16)))
        directions = [[(0, 0, -1), (4, 0, -3), (0, 1, 0)],
                      [(0, 0, -1), (4, 0, -3), (0, 1, 0)],
                      [(0, 0, -1), (16, 0, -2), (0, 1, 0)]]
        hits = self.query_batch(scenes, [(0, 0, 3)]*3, directions)
        self.assertEqual(hits, [(3.0, 0, 0.25, 0.5), (1.0, 1, 0.25, 0.5), (1e6, -1, 0.0, 0.0),
                                (1e6, -1, 0.0, 0.0), (1e6, -1, 0.0, 0.0), (1e6, -1, 0.0, 0.0),
                                (2.0, 3, 0.25, 0.5), (1.0, 7, 0.25, 0.5), (1e6, -1, 0.0, 0.0)])

    def test_batch_all_empty_returns_explicit_misses(self):
        hits = self.query_batch(((), (), ()), [(0, 0, 0), (1, 2, 3), (-2, 4, 6)],
                                [[(0, 0, -1), (0, 1, 0)]]*3)
        self.assertEqual(hits, [(1e6, -1, 0.0, 0.0)]*6)

    def test_batch_uses_each_scenes_origin(self):
        triangle = Triangle((-1, -1, 0), (1, -1, 0), (0, 1, 0), (1, 0, 0))
        hits = self.query_batch(((triangle,), (triangle,), (triangle,)),
                                [(0, 0, 3), (0, 0, 7), (4, 0, 3)],
                                [[(0, 0, -1), (0, 0, 1)]]*3)
        self.assertEqual(hits, [(3.0, 0, 0.25, 0.5), (1e6, -1, 0.0, 0.0),
                                (7.0, 1, 0.25, 0.5), (1e6, -1, 0.0, 0.0),
                                (1e6, -1, 0.0, 0.0), (1e6, -1, 0.0, 0.0)])


if __name__ == "__main__":
    unittest.main()
