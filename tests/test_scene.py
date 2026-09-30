import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from sim.scene import DEMO_SCENE_PATH, TriangleMesh, load_scene, lower_scene


def subtract(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


class SceneTests(unittest.TestCase):
    def scene(self, *nodes, objects=None):
        return lower_scene({
            "materials": {
                "red": {"color": [1, 0, 0]},
                "blue": {"color": [0, 0, 1]},
                "checker": {"color": [0.65, 0.65, 0.65], "checker_color": [0.35, 0.35, 0.35], "checker_scale": 2},
            },
            "objects": objects or {},
            "nodes": list(nodes),
        })

    def assert_vector_close(self, actual, expected):
        for a, b in zip(actual, expected):
            self.assertAlmostEqual(a, b, places=10)

    def assert_closed_outward(self, mesh, center):
        edges = Counter()
        directed = Counter()
        for triangle in mesh.triangles:
            vertices = (triangle.v0, triangle.v1, triangle.v2)
            normal = cross(subtract(vertices[1], vertices[0]), subtract(vertices[2], vertices[0]))
            self.assertGreater(math.hypot(*normal), 0)
            centroid = tuple(sum(v[i] for v in vertices) / 3 for i in range(3))
            self.assertGreater(dot(normal, subtract(centroid, center)), 0)
            for a, b in zip(vertices, vertices[1:] + vertices[:1]):
                edges[tuple(sorted((a, b)))] += 1
                directed[(a, b)] += 1
        self.assertTrue(all(count == 2 for count in edges.values()))
        for (a, b), count in directed.items():
            self.assertEqual(count, directed[(b, a)])

    def test_empty_scene(self):
        self.assertEqual(lower_scene({}), TriangleMesh(()))
        self.assertEqual(self.scene({"type": "group", "children": []}), TriangleMesh(()))

    def test_quad_tessellation_preserves_material_and_area(self):
        mesh = self.scene({"type": "quad", "material": "checker", "vertices": [
            [0, 0, 0], [0, 0, 3], [2, 0, 3], [2, 0, 0],
        ]})
        self.assertEqual(len(mesh.triangles), 2)
        area = 0
        for triangle in mesh.triangles:
            normal = cross(subtract(triangle.v1, triangle.v0), subtract(triangle.v2, triangle.v0))
            self.assertGreater(normal[1], 0)
            area += math.hypot(*normal) / 2
            self.assertEqual(triangle.color, (0.65, 0.65, 0.65))
            self.assertEqual(triangle.checker_color, (0.35, 0.35, 0.35))
            self.assertEqual(triangle.checker_scale, 2)
            self.assertIsNone(triangle.normals)
        self.assertAlmostEqual(area, 6)

    def test_concave_quad_chooses_interior_diagonal(self):
        mesh = self.scene({"type": "quad", "material": "red", "vertices": [
            [0, 0, 0], [3, 0, 0], [1, 0, 1], [0, 0, 3],
        ]})
        self.assertAlmostEqual(sum(math.hypot(*cross(subtract(t.v1, t.v0), subtract(t.v2, t.v0))) / 2
                                   for t in mesh.triangles), 3)

    def test_box_closed_outward_with_center_and_reflected_hierarchy(self):
        mesh = self.scene({"type": "group", "translate": [4, 2, 1], "scale": [-2, 1, 3], "children": [
            {"type": "box", "center": [1, 2, 3], "size": [2, 4, 6], "material": "red"},
        ]})
        self.assertEqual(len(mesh.triangles), 12)
        self.assert_closed_outward(mesh, (2, 4, 10))
        points = [v for triangle in mesh.triangles for v in (triangle.v0, triangle.v1, triangle.v2)]
        self.assertEqual(tuple(min(v[i] for v in points) for i in range(3)), (0, 2, 1))
        self.assertEqual(tuple(max(v[i] for v in points) for i in range(3)), (4, 6, 19))

    def test_sphere_poles_closed_outward_and_unit_normals(self):
        for segments, rings in ((3, 2), (8, 4), (16, 8)):
            with self.subTest(segments=segments, rings=rings):
                center, radius = (2, -1, 3), 2
                mesh = self.scene({"type": "sphere", "center": center, "radius": radius,
                                   "segments": segments, "rings": rings, "material": "blue"})
                self.assertEqual(len(mesh.triangles), 2 * segments * (rings - 1))
                self.assert_closed_outward(mesh, center)
                for triangle in mesh.triangles:
                    for point, normal in zip((triangle.v0, triangle.v1, triangle.v2), triangle.normals):
                        self.assertAlmostEqual(math.dist(point, center), radius)
                        self.assertAlmostEqual(math.hypot(*normal), 1)
                        self.assert_vector_close(normal, tuple(x / radius for x in subtract(point, center)))

    def test_inverse_transpose_normals_under_nonuniform_reflection(self):
        mesh = self.scene({"type": "sphere", "radius": 1, "segments": 8, "rings": 4,
                           "scale": [-2, 1, 0.5], "material": "red"})
        self.assert_closed_outward(mesh, (0, 0, 0))
        matches = []
        for triangle in mesh.triangles:
            for point, normal in zip((triangle.v0, triangle.v1, triangle.v2), triangle.normals):
                if math.dist(point, (-math.sqrt(2), math.sqrt(0.5), 0)) < 1e-10:
                    matches.append(normal)
                expected = (point[0] / 4, point[1], point[2] / 0.25)
                length = math.hypot(*expected)
                self.assert_vector_close(normal, tuple(x / length for x in expected))
        self.assertTrue(matches)
        for normal in matches:
            self.assert_vector_close(normal, (-1 / math.sqrt(5), 2 / math.sqrt(5), 0))

    def test_euler_order_and_parent_child_composition(self):
        mesh = self.scene({"type": "group", "translate": [10, 20, 30], "rotate": [0, 0, 90],
                           "children": [{"object": "panel", "translate": [5, 6, 7],
                                         "rotate": [90, 90, 90], "scale": [2, 3, 4]}]},
                          objects={"panel": {"type": "quad", "material": "red", "vertices": [
                              [1, 2, 3], [2, 2, 3], [2, 3, 3], [1, 3, 3],
                          ]}})
        # (1,2,3) -> S (2,6,12) -> Rx (2,-12,6) -> Ry (6,-12,-2)
        # -> Rz (12,6,-2) -> child T (17,12,5) -> parent Rz (-12,17,5) -> T.
        self.assert_vector_close(mesh.triangles[0].v0, (-2, 37, 35))

    def test_reusable_object_outer_override_and_independent_instances(self):
        objects = {
            "leaf": {"type": "box", "size": [1, 1, 1], "material": "red"},
            "assembly": {"type": "group", "material": "red", "children": [
                {"object": "leaf"},
                {"type": "group", "material": "blue", "translate": [2, 0, 0],
                 "children": [{"object": "leaf"}]},
            ]},
        }
        mesh = self.scene({"object": "assembly", "material": "checker"},
                          {"object": "assembly", "translate": [10, 0, 0]}, objects=objects)
        self.assertEqual(len(mesh.triangles), 48)
        for triangle in mesh.triangles[:24]:
            self.assertEqual(triangle.color, (0.65, 0.65, 0.65))
            self.assertEqual(triangle.checker_color, (0.35, 0.35, 0.35))
            self.assertEqual(triangle.checker_scale, 2)
        for triangle in mesh.triangles[24:]:
            self.assertEqual(triangle.color, (1, 0, 0))
            self.assertIsNone(triangle.checker_color)
        self.assert_vector_close(mesh.triangles[24].v0, tuple(x + offset for x, offset in zip(mesh.triangles[0].v0, (10, 0, 0))))
        self.assertEqual(objects["leaf"]["material"], "red")

    def test_demo_scene_geometry_and_materials(self):
        mesh = load_scene(DEMO_SCENE_PATH)
        sphere_count = 2 * 16 * 7
        self.assertEqual(len(mesh.triangles), 3 * sphere_count + 2)
        expected = (((-1.1, 0.65, 0), 0.65, (0.9, 0.22, 0.12)),
                    ((0.6, 0.85, -0.5), 0.85, (0.12, 0.45, 0.9)),
                    ((1.5, 0.4, 1), 0.4, (0.25, 0.85, 0.3)))
        for index, (center, radius, color) in enumerate(expected):
            sphere = TriangleMesh(mesh.triangles[index*sphere_count:(index+1)*sphere_count])
            self.assert_closed_outward(sphere, center)
            for triangle in sphere.triangles:
                self.assertEqual(triangle.color, color)
                for point, normal in zip((triangle.v0, triangle.v1, triangle.v2), triangle.normals):
                    self.assertAlmostEqual(math.dist(point, center), radius)
                    self.assertAlmostEqual(math.hypot(*normal), 1)
        for triangle in mesh.triangles[-2:]:
            self.assertEqual(triangle.checker_color, (0.35, 0.35, 0.35))
            self.assertEqual(triangle.checker_scale, 1)
            self.assertTrue(all(v[1] == 0 for v in (triangle.v0, triangle.v1, triangle.v2)))

    def test_nested_toml_group_tables(self):
        text = '''
[materials.white]
color = [1, 1, 1]
[objects.block]
type = "box"
size = [1, 2, 3]
[[nodes]]
type = "group"
material = "white"
translate = [1, 2, 3]
[[nodes.children]]
object = "block"
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scene.toml"
            path.write_text(text)
            mesh = load_scene(path)
        self.assert_closed_outward(mesh, (1, 2, 3))

    def test_malformed_nodes_materials_and_geometry(self):
        quad = {"type": "quad", "material": "red", "vertices": [
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        ]}
        invalid_nodes = [
            {"type": "triangle", "material": "red"},
            {"type": "box", "size": [1, 1, 1]},
            {"type": "box", "size": [1, 0, 1], "material": "red"},
            {"type": "box", "size": [1, 1], "material": "red"},
            {"type": "box", "size": [1, True, 1], "material": "red"},
            {"type": "sphere", "radius": -1, "material": "red"},
            {"type": "sphere", "radius": math.inf, "material": "red"},
            {"type": "sphere", "radius": 1, "segments": 2, "material": "red"},
            {"type": "sphere", "radius": 1, "rings": 1, "material": "red"},
            {"type": "sphere", "radius": 1, "rings": 2.0, "material": "red"},
            {**quad, "material": "absent"},
            {**quad, "scale": [1, 0, 1]},
            {**quad, "translate": [0, math.nan, 0]},
            {**quad, "rotate": [0, 0]},
            {**quad, "unknown": 1},
            {**quad, "vertices": [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]]},
            {**quad, "vertices": [[0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0]]},
            {**quad, "vertices": [[0, 0, 0], [1, 1, 0], [1, 0, 0], [0, 1, 0]]},
            {"type": "group", "children": {}},
            {"type": "group", "children": [], "scale": [0, 1, 1]},
            {"object": "missing"},
            {"object": []},
            {"object": "box", "type": "box"},
        ]
        for node in invalid_nodes:
            with self.subTest(node=node):
                with self.assertRaisesRegex(ValueError, r"nodes\[0\]"):
                    self.scene(node)
        for material in ({"color": [1, -0.1, 0]}, {"color": [1, 1, 1], "checker_scale": 0},
                         {"color": [1, 1, 1], "checker_color": [0, 0, math.nan]},
                         {"color": [1, 1, 1], "extra": 2}, {}):
            with self.subTest(material=material):
                with self.assertRaisesRegex(ValueError, "materials.bad"):
                    lower_scene({"materials": {"bad": material}})

    def test_rejects_cycles_and_unknown_references_even_in_unused_objects(self):
        for objects in ({"a": {"object": "a"}},
                        {"a": {"type": "group", "children": [{"object": "b"}]}, "b": {"object": "a"}},
                        {"a": {"object": "absent"}},
                        {"a": {"type": "group", "children": [], "extra": 1}}):
            with self.subTest(objects=objects):
                with self.assertRaisesRegex(ValueError, "objects"):
                    self.scene(objects=objects)

    def test_rejects_transformed_degeneracy(self):
        with self.assertRaisesRegex(ValueError, "degenerate"):
            self.scene({"type": "box", "size": [1, 1, 1], "material": "red", "translate": [1e20, 0, 0]})
        with self.assertRaisesRegex(ValueError, "singular"):
            self.scene({"type": "group", "scale": [1e-200, 1e-200, 1e-200], "children": []})

    def test_rejects_invalid_root_and_toml(self):
        for descriptor in ({"extra": 1}, {"nodes": {}}, {"materials": []}, {"objects": []}, []):
            with self.subTest(descriptor=descriptor):
                with self.assertRaises(ValueError):
                    lower_scene(descriptor)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.toml"
            path.write_text("nodes = [")
            with self.assertRaisesRegex(ValueError, "invalid TOML"):
                load_scene(path)


if __name__ == "__main__":
    unittest.main()
