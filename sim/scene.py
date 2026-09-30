"""Validated Python scene descriptions lowered to world-space triangles.

Transforms apply scale, X/Y/Z Euler rotations in degrees, then translation.
An outer group/reference material overrides all materials in its subtree.
"""

import math
from dataclasses import dataclass
import itertools

Vec3 = tuple[float, float, float]
_Matrix = tuple[tuple[float, float, float, float], ...]
_Identity: _Matrix = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0),
                      (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


@dataclass(frozen=True)
class Triangle:
    v0: Vec3
    v1: Vec3
    v2: Vec3
    color: Vec3
    checker_color: Vec3 | None = None
    checker_scale: float = 1.0
    normals: tuple[Vec3, Vec3, Vec3] | None = None


@dataclass(frozen=True)
class TriangleMesh:
    triangles: tuple[Triangle, ...]


@dataclass(frozen=True)
class _Material:
    color: Vec3
    checker_color: Vec3 | None
    checker_scale: float


@dataclass(frozen=True)
class _Face:
    vertices: tuple[Vec3, Vec3, Vec3]
    normals: tuple[Vec3, Vec3, Vec3] | None = None


@dataclass(frozen=True)
class _Node:
    location: str
    transform: _Matrix
    material: str | None
    faces: tuple[_Face, ...] = ()
    children: tuple[_Node, ...] = ()


def _fail(location: str, message: str):
    raise ValueError(f"{location}: {message}")


def _table(value, location: str) -> dict:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        _fail(location, "expected a table with string keys")
    return value


def _fields(table: dict, allowed: set[str], location: str):
    unknown = table.keys() - allowed
    if unknown:
        _fail(location, f"unknown fields: {', '.join(sorted(unknown))}")


def _number(value, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(location, "expected a finite number")
    try:
        result = float(value)
    except OverflowError:
        _fail(location, "expected a finite number")
    if not math.isfinite(result):
        _fail(location, "expected a finite number")
    return result


def _vec(value, location: str) -> Vec3:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        _fail(location, "expected a three-component vector")
    return tuple(_number(x, f"{location}[{i}]") for i, x in enumerate(value))


def _positive(value, location: str) -> float:
    result = _number(value, location)
    if result <= 0:
        _fail(location, "must be positive")
    return result


def _color(value, location: str) -> Vec3:
    result = _vec(value, location)
    if not all(0 <= x <= 1 for x in result):
        _fail(location, "RGB components must be in [0, 1]")
    return result


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return tuple(x - y for x, y in zip(a, b))


def _dot(a: Vec3, b: Vec3) -> float:
    return sum(x * y for x, y in zip(a, b))


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0])


def _unit(v: Vec3, location: str) -> Vec3:
    length = math.hypot(*v)
    if not math.isfinite(length) or length == 0:
        _fail(location, "degenerate or unrepresentable geometry/normal")
    return tuple(x / length for x in v)


def _face_normal(vertices: tuple[Vec3, Vec3, Vec3], location: str) -> Vec3:
    # Normalize edges first to avoid squaring geometry's scale in the cross product.
    a = _unit(_sub(vertices[1], vertices[0]), location)
    b = _unit(_sub(vertices[2], vertices[0]), location)
    return _unit(_cross(a, b), location)


def _multiply(a: _Matrix, b: _Matrix, location: str) -> _Matrix:
    result = tuple(tuple(sum(a[i][k] * b[k][j] for k in range(4))
                         for j in range(4)) for i in range(4))
    if not all(math.isfinite(x) for row in result for x in row):
        _fail(location, "transform is not finite")
    return result


def _cofactors(matrix: _Matrix) -> tuple[Vec3, Vec3, Vec3]:
    a, b, c = (row[:3] for row in matrix[:3])
    return _cross(b, c), _cross(c, a), _cross(a, b)


def _determinant(matrix: _Matrix, location: str) -> float:
    determinant = _dot(matrix[0][:3], _cofactors(matrix)[0])
    if not math.isfinite(determinant) or determinant == 0:
        _fail(location, "singular or unrepresentable transform")
    return determinant


def _transform(table: dict, location: str) -> _Matrix:
    translate = _vec(table.get("translate", (0, 0, 0)), location + ".translate")
    scale = _vec(table.get("scale", (1, 1, 1)), location + ".scale")
    if any(x == 0 for x in scale):
        _fail(location + ".scale", "singular transform: scale components must be nonzero")
    rotation = _vec(table.get("rotate", (0, 0, 0)), location + ".rotate")
    x, y, z = (math.radians(degrees) for degrees in rotation)
    cx, cy, cz, sx, sy, sz = math.cos(x), math.cos(y), math.cos(z), math.sin(x), math.sin(y), math.sin(z)
    # Rz @ Ry @ Rx, with scale multiplying its columns.
    rows = ((cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx),
            (sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx),
            (-sy, cy*sx, cy*cx))
    result = tuple(tuple(rows[i][j] * scale[j] for j in range(3)) + (translate[i],)
                   for i in range(3)) + (_Identity[3],)
    _determinant(result, location)
    return result


def _point(matrix: _Matrix, point: Vec3, location: str) -> Vec3:
    result = tuple(_dot(row[:3], point) + row[3] for row in matrix[:3])
    if not all(math.isfinite(x) for x in result):
        _fail(location, "transformed position is not finite")
    return result


def _quad(vertices, location: str) -> tuple[_Face, ...]:
    if not isinstance(vertices, (list, tuple)) or len(vertices) != 4:
        _fail(location, "quad requires four perimeter vertices")
    points = tuple(_vec(v, f"{location}[{i}]") for i, v in enumerate(vertices))
    normal = _face_normal(points[:3], location)
    distance = abs(_dot(_sub(points[3], points[0]), normal))
    extent = max(math.dist(a, b) for a in points for b in points)
    if not math.isfinite(extent) or distance > 1e-9 * extent:
        _fail(location, "quad vertices must be coplanar")
    turns = tuple(_dot(_face_normal((points[i], points[(i+1) % 4], points[(i+2) % 4]), location), normal)
                  for i in range(4))
    if sum(t > 0 for t in turns) == 2:
        _fail(location, "quad vertices must form a non-self-intersecting perimeter")
    # Either diagonal may be needed for a concave perimeter.
    for indices in (((0, 1, 2), (0, 2, 3)), ((0, 1, 3), (1, 2, 3))):
        faces = tuple(_Face(tuple(points[i] for i in face)) for face in indices)
        normals = tuple(_face_normal(face.vertices, location) for face in faces)
        if _dot(normals[0], normals[1]) > 0:
            return faces
    _fail(location, "degenerate quad perimeter")


def _box(table: dict, location: str) -> tuple[_Face, ...]:
    center = _vec(table.get("center", (0, 0, 0)), location + ".center")
    size = _vec(table.get("size"), location + ".size")
    if any(x <= 0 for x in size):
        _fail(location + ".size", "box dimensions must be positive")
    vertices = tuple(tuple(center[i] + sign[i] * size[i] / 2 for i in range(3))
                     for sign in ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                                  (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)))
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 4, 7, 3),
             (1, 2, 6, 5), (0, 1, 5, 4), (3, 7, 6, 2))
    return tuple(face for indices in faces
                 for face in _quad([vertices[i] for i in indices], location))


def _sphere(table: dict, location: str) -> tuple[_Face, ...]:
    center = _vec(table.get("center", (0, 0, 0)), location + ".center")
    radius = _positive(table.get("radius"), location + ".radius")
    segments, rings = table.get("segments", 16), table.get("rings", 8)
    for name, value, minimum in (("segments", segments, 3), ("rings", rings, 2)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            _fail(location + "." + name, f"must be an integer >= {minimum}")
    north, south = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
    latitudes = tuple(tuple((math.sin(math.pi * ring / rings) * math.cos(2 * math.pi * segment / segments),
                            math.cos(math.pi * ring / rings),
                            math.sin(math.pi * ring / rings) * math.sin(2 * math.pi * segment / segments))
                           for segment in range(segments)) for ring in range(1, rings))
    faces = []

    def emit(normals):
        points = tuple(tuple(center[i] + radius * n[i] for i in range(3)) for n in normals)
        _face_normal(points, location)
        faces.append(_Face(points, tuple(_unit(n, location) for n in normals)))

    for j in range(segments):
        following = (j + 1) % segments
        emit((north, latitudes[0][following], latitudes[0][j]))
        for upper, lower in itertools.pairwise(latitudes):
            emit((upper[j], upper[following], lower[j]))
            emit((upper[following], lower[following], lower[j]))
        emit((latitudes[-1][j], latitudes[-1][following], south))
    return tuple(faces)


def lower_scene(descriptor: dict) -> TriangleMesh:
    """Lower primitives and reusable hierarchical objects; reject malformed input.

    Root tables: materials, objects, nodes (all optional). Nodes are quad/box/
    sphere/group, or an object reference, with optional material and transforms.
    Unused object definitions are still validated, including reference cycles.
    """
    descriptor = _table(descriptor, "scene")
    _fields(descriptor, {"materials", "objects", "nodes"}, "scene")
    materials = {}
    for name, raw in _table(descriptor.get("materials", {}), "materials").items():
        location = "materials." + name
        raw = _table(raw, location)
        _fields(raw, {"color", "checker_color", "checker_scale"}, location)
        materials[name] = _Material(_color(raw.get("color"), location + ".color"),
                                    _color(raw["checker_color"], location + ".checker_color")
                                    if "checker_color" in raw else None,
                                    _positive(raw.get("checker_scale", 1), location + ".checker_scale"))
    objects = _table(descriptor.get("objects", {}), "objects")
    compiled = {}
    active = []

    def resolve(name, location):
        if not isinstance(name, str) or name not in objects:
            _fail(location, f"unknown object {name!r}")
        if name in active:
            _fail(location, f"cyclic object reference: {' -> '.join(active + [name])}")
        if name not in compiled:
            active.append(name)
            compiled[name] = parse(objects[name], "objects." + name)
            active.pop()
        return compiled[name]

    def parse(raw, location):
        raw = _table(raw, location)
        common = {"material", "translate", "rotate", "scale"}
        if "object" in raw:
            _fields(raw, common | {"object"}, location)
            children = (resolve(raw["object"], location + ".object"),)
            faces = ()
        else:
            kind = raw.get("type")
            if not isinstance(kind, str) or kind not in ("quad", "box", "sphere", "group"):
                _fail(location + ".type", f"unknown or missing node type {kind!r}")
            fields = {"quad": {"vertices"}, "box": {"center", "size"},
                      "sphere": {"center", "radius", "segments", "rings"}, "group": {"children"}}
            _fields(raw, common | {"type"} | fields[kind], location)
            children = ()
            if kind == "group":
                values = raw.get("children")
                if not isinstance(values, (list, tuple)):
                    _fail(location + ".children", "expected an array of nodes")
                children = tuple(parse(child, f"{location}.children[{i}]") for i, child in enumerate(values))
                faces = ()
            elif kind == "quad":
                faces = _quad(raw.get("vertices"), location + ".vertices")
            elif kind == "box":
                faces = _box(raw, location)
            else:
                faces = _sphere(raw, location)
        material = raw.get("material")
        if "material" in raw and (not isinstance(material, str) or material not in materials):
            _fail(location + ".material", f"unknown material {material!r}")
        return _Node(location, _transform(raw, location), material, faces, children)

    for name in objects:
        resolve(name, "objects." + name)
    roots = descriptor.get("nodes", [])
    if not isinstance(roots, (list, tuple)):
        _fail("nodes", "expected an array of nodes")
    roots = tuple(parse(raw, f"nodes[{i}]") for i, raw in enumerate(roots))
    triangles = []

    def visit(node, parent, inherited):
        world = _multiply(parent, node.transform, node.location)
        determinant = _determinant(world, node.location)
        material_name = inherited if inherited is not None else node.material
        if node.faces:
            if material_name is None:
                _fail(node.location + ".material", "primitive needs a material, directly or inherited")
            material = materials[material_name]
            cofactors = _cofactors(world)
            for face in node.faces:
                points = tuple(_point(world, point, node.location) for point in face.vertices)
                normals = None
                if face.normals is not None:
                    normals = tuple(_unit(tuple(_dot(row, n) / determinant for row in cofactors), node.location)
                                    for n in face.normals)
                if determinant < 0:
                    points = (points[0], points[2], points[1])
                    if normals is not None:
                        normals = (normals[0], normals[2], normals[1])
                _face_normal(points, node.location)
                triangles.append(Triangle(*points, material.color, material.checker_color,
                                          material.checker_scale, normals))
        for child in node.children:
            visit(child, world, material_name)

    for root in roots:
        visit(root, _Identity, None)
    return TriangleMesh(tuple(triangles))


def demo_scene() -> TriangleMesh:
    """Construct the three-sphere demo and checker ground in memory."""
    return lower_scene({
        "materials": {
            "red": {"color": [0.9, 0.22, 0.12]},
            "blue": {"color": [0.12, 0.45, 0.9]},
            "green": {"color": [0.25, 0.85, 0.3]},
            "ground": {"color": [0.65, 0.65, 0.65],
                       "checker_color": [0.35, 0.35, 0.35], "checker_scale": 1.0},
        },
        "objects": {
            "unit_sphere": {"type": "sphere", "radius": 1.0, "segments": 16, "rings": 8},
            "three_spheres": {
                "type": "group",
                "children": [
                    {"object": "unit_sphere", "material": "red",
                     "translate": [-1.1, 0.65, 0.0], "scale": [0.65, 0.65, 0.65]},
                    {"object": "unit_sphere", "material": "blue",
                     "translate": [0.6, 0.85, -0.5], "scale": [0.85, 0.85, 0.85]},
                    {"object": "unit_sphere", "material": "green",
                     "translate": [1.5, 0.4, 1.0], "scale": [0.4, 0.4, 0.4]},
                ],
            },
        },
        "nodes": [
            {"object": "three_spheres"},
            {"type": "quad", "material": "ground", "vertices": [
                [-1000.0, 0.0, -1000.0], [-1000.0, 0.0, 1000.0],
                [1000.0, 0.0, 1000.0], [1000.0, 0.0, -1000.0],
            ]},
        ],
    })
