"""Static median-split BVH, flattened in depth-first order for stackless traversal."""

import math
from dataclasses import dataclass

from sim.scene import Triangle, TriangleMesh

# Triangle: v0, e1, e2, n0, n1-n0, n2-n0, color, checker_color,
# checker_scale, checker_enabled, determinant_epsilon (27 float32 values).
TRIANGLE_STRIDE = 27


@dataclass(frozen=True)
class PackedBVH:
    triangles: tuple[tuple[float, ...], ...]
    bounds: tuple[tuple[float, ...], ...]
    nodes: tuple[tuple[int, int, int], ...]  # escape index, first triangle, count (0 = branch)


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _record(triangle: Triangle) -> tuple[float, ...]:
    a, b = _sub(triangle.v1, triangle.v0), _sub(triangle.v2, triangle.v0)
    cross = (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    area = math.sqrt(sum(x*x for x in cross))
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Triangle must have finite, nondegenerate geometry")
    normals = triangle.normals or (tuple(x/area for x in cross),) * 3
    checker = triangle.checker_color or triangle.color
    return (*triangle.v0, *a, *b, *normals[0], *_sub(normals[1], normals[0]),
            *_sub(normals[2], normals[0]), *triangle.color, *checker,
            triangle.checker_scale, float(triangle.checker_color is not None), area*1e-8)


def build_bvh(mesh: TriangleMesh) -> PackedBVH:
    """Leaf size four. Escape indices skip a complete subtree on an AABB miss."""
    records = []
    bounds = []
    nodes = []
    triangle_bounds = []
    centers = []
    for triangle in mesh.triangles:
        vertices = (triangle.v0, triangle.v1, triangle.v2)
        lo = tuple(min(v[axis] for v in vertices) for axis in range(3))
        hi = tuple(max(v[axis] for v in vertices) for axis in range(3))
        triangle_bounds.append((lo, hi))
        centers.append(tuple((lo[i]+hi[i])*0.5 for i in range(3)))

    def visit(indices):
        index = len(nodes)
        lo = tuple(min(triangle_bounds[i][0][axis] for i in indices) for axis in range(3))
        hi = tuple(max(triangle_bounds[i][1][axis] for i in indices) for axis in range(3))
        # Padding preserves hits on planar boxes and shared triangle boundaries.
        pad = tuple(1e-5 * max(1.0, abs(lo[i]), abs(hi[i])) for i in range(3))
        bounds.append(tuple(lo[i]-pad[i] for i in range(3)) + tuple(hi[i]+pad[i] for i in range(3)))
        nodes.append((0, 0, 0))
        if len(indices) <= 4:
            first = len(records)
            records.extend(_record(mesh.triangles[i]) for i in indices)
            nodes[index] = (len(nodes), first, len(indices))
        else:
            extent = [max(centers[i][axis] for i in indices)-min(centers[i][axis] for i in indices) for axis in range(3)]
            axis = max(range(3), key=extent.__getitem__)
            indices.sort(key=lambda i: centers[i][axis])
            middle = len(indices)//2
            visit(indices[:middle])
            visit(indices[middle:])
            nodes[index] = (len(nodes), 0, 0)

    if mesh.triangles:
        visit(list(range(len(mesh.triangles))))
    return PackedBVH(tuple(records), tuple(bounds), tuple(nodes))
