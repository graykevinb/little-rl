"""Static CPU-built surface-area BVH with native Metal and CUDA closest-hit queries.

The shared handwritten traversal is wrapped in a custom PROGRAM UOp, not an
implementation in portable UOps. Rays, shading and image conversion remain
Tensor operations. No backend ray tracing APIs or acceleration structures are used.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

from sim.scene import TriangleMesh


@dataclass(frozen=True)
class PackedBVH:
    geometry: tuple[tuple[float, ...], ...]  # Original order: v0, e1, e2, determinant epsilon.
    bounds: tuple[tuple[float, ...], ...]  # Node min.xyz, max.xyz.
    nodes: tuple[tuple[int, int, int], ...]  # Escape index, first leaf ID, count (zero = branch).
    triangle_ids: tuple[int, ...]  # Leaf order -> original scene triangle ID.


def _merge_bounds(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(min(a[k], b[k]) for k in range(3)) + tuple(max(a[k], b[k]) for k in range(3, 6))


def _half_area(box: tuple[float, ...]) -> float:
    x, y, z = (box[a+3] - box[a] for a in range(3))
    return x*y + y*z + z*x


def _sah_split(indices: list[int], boxes: list[tuple[float, ...]],
               centers: list[tuple[float, ...]]) -> tuple[list[int], int]:
    """Sweep all distinct AABB-center boundaries; minimize area × primitive count.

    The parent traversal cost is constant across candidates, so only
    child costs are needed. Coincident centers fall back to a balanced split.
    """
    best, best_cost = None, math.inf
    for axis in range(3):
        ordered = sorted(indices, key=lambda i: centers[i][axis])
        if centers[ordered[0]][axis] == centers[ordered[-1]][axis]:
            continue
        prefix = []
        box = boxes[ordered[0]]
        for i in ordered:
            box = _merge_bounds(box, boxes[i])
            prefix.append(box)
        suffix = boxes[ordered[-1]]
        for split in range(len(ordered)-1, 0, -1):
            suffix = _merge_bounds(suffix, boxes[ordered[split]])
            if centers[ordered[split-1]][axis] == centers[ordered[split]][axis]:
                continue
            cost = split*_half_area(prefix[split-1]) + (len(ordered)-split)*_half_area(suffix)
            if cost < best_cost:
                best_cost, best = cost, (ordered, split)
    return best if best is not None else (indices, len(indices)//2)


def build_bvh(mesh: TriangleMesh) -> PackedBVH:
    """Surface-area splits, at most two triangles per leaf, preorder escapes."""
    geometry, triangle_bounds, centers = [], [], []
    for triangle in mesh.triangles:
        vertices = (triangle.v0, triangle.v1, triangle.v2)
        if not all(math.isfinite(x) for v in vertices for x in v):
            raise ValueError("BVH triangles must have finite coordinates")
        e1 = tuple(b-a for a, b in zip(triangle.v0, triangle.v1))
        e2 = tuple(b-a for a, b in zip(triangle.v0, triangle.v2))
        cross = (e1[1]*e2[2]-e1[2]*e2[1], e1[2]*e2[0]-e1[0]*e2[2], e1[0]*e2[1]-e1[1]*e2[0])
        area = math.hypot(*cross)
        if not math.isfinite(area) or area == 0:
            raise ValueError("BVH triangles must be nondegenerate")
        geometry.append((*triangle.v0, *e1, *e2, area*1e-8))
        lo = tuple(min(v[axis] for v in vertices) for axis in range(3))
        hi = tuple(max(v[axis] for v in vertices) for axis in range(3))
        triangle_bounds.append((*lo, *hi))
        centers.append(tuple((lo[axis]+hi[axis])*0.5 for axis in range(3)))

    bounds, nodes, triangle_ids = [], [], []

    def visit(indices):
        index = len(nodes)
        box = triangle_bounds[indices[0]]
        for i in indices[1:]:
            box = _merge_bounds(box, triangle_bounds[i])
        lo, hi = box[:3], box[3:]
        # Includes planar bounds and the intersection's barycentric edge tolerance.
        pad = tuple(1e-5*max(1.0, abs(lo[i]), abs(hi[i]), hi[i]-lo[i]) for i in range(3))
        bounds.append(tuple(lo[i]-pad[i] for i in range(3)) + tuple(hi[i]+pad[i] for i in range(3)))
        nodes.append((0, 0, 0))
        if len(indices) <= 2:
            first = len(triangle_ids)
            triangle_ids.extend(indices)
            nodes[index] = (len(nodes), first, len(indices))
        else:
            indices, middle = _sah_split(indices, triangle_bounds, centers)
            visit(indices[:middle])
            visit(indices[middle:])
            nodes[index] = (len(nodes), 0, 0)

    if mesh.triangles:
        visit(list(range(len(mesh.triangles))))
    return PackedBVH(tuple(geometry), tuple(bounds), tuple(nodes), tuple(triangle_ids))


_HEADERS = {
    "METAL": r"""
#include <metal_stdlib>
using namespace metal;
using BVHVec3 = float3;
#define BVH_DEVICE device
#define BVH_INLINE static inline
#define BVH_KERNEL kernel
#define BVH_BUFFER(index) [[buffer(index)]]
#define BVH_RAY_ARGUMENT , uint ray_index [[thread_position_in_grid]]
#define BVH_RAY_INDEX
""",
    "CUDA": r"""
#define BVH_DEVICE
#define BVH_INLINE static __device__ __forceinline__
#define BVH_KERNEL extern "C" __global__
#define BVH_BUFFER(index)
#define BVH_RAY_ARGUMENT
#define BVH_RAY_INDEX unsigned int ray_index=blockIdx.x*blockDim.x+threadIdx.x;
#define fmin fminf
#define fmax fmaxf
#define fabs fabsf

// CUDA has no Metal-style float3 arithmetic. Keep these helpers private and
// header-free so the standard NVRTC --minimal compiler path can compile them.
struct BVHVec3 {
    float x, y, z;
    __device__ BVHVec3(float a, float b, float c) : x(a), y(b), z(c) {}
    __device__ float operator[](int axis) const { return axis==0 ? x : (axis==1 ? y : z); }
};
BVH_INLINE BVHVec3 operator-(BVHVec3 a, BVHVec3 b) { return BVHVec3(a.x-b.x,a.y-b.y,a.z-b.z); }
BVH_INLINE float dot(BVHVec3 a, BVHVec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
BVH_INLINE BVHVec3 cross(BVHVec3 a, BVHVec3 b) {
    return BVHVec3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
""",
}


_SOURCE = r"""
BVH_INLINE BVHVec3 load3(BVH_DEVICE const float *p) { return BVHVec3(p[0], p[1], p[2]); }
BVH_INLINE bool box_hit(BVH_DEVICE const float *box, BVHVec3 origin, BVHVec3 direction, BVHVec3 inverse, float nearest) {
    float low=0.0001f, high=nearest;
    for (int axis=0; axis<3; ++axis) {
        if (direction[axis]==0.0f) {
            if (origin[axis]<box[axis] || origin[axis]>box[axis+3]) return false;
        } else {
            float a=(box[axis]-origin[axis])*inverse[axis], b=(box[axis+3]-origin[axis])*inverse[axis];
            low=fmax(low,fmin(a,b)); high=fmin(high,fmax(a,b));
            if (high<low) return false;
        }
    }
    return true;
}

BVH_KERNEL void bvh_closest_hit(BVH_DEVICE float *hits BVH_BUFFER(0), BVH_DEVICE int *hit_ids BVH_BUFFER(1),
 BVH_DEVICE const float *origin_data BVH_BUFFER(2), BVH_DEVICE const float *directions BVH_BUFFER(3),
 BVH_DEVICE const float *geometry BVH_BUFFER(4), BVH_DEVICE const float *bounds BVH_BUFFER(5),
 BVH_DEVICE const int *nodes BVH_BUFFER(6), BVH_DEVICE const int *triangle_ids BVH_BUFFER(7),
 BVH_DEVICE const int *scene_nodes BVH_BUFFER(8) BVH_RAY_ARGUMENT) {
    BVH_RAY_INDEX
    if (ray_index>=RAY_COUNT) return;
    unsigned int scene=ray_index/RAYS_PER_SCENE;
    BVHVec3 origin=load3(origin_data+scene*3), direction=load3(directions+ray_index*3);
    BVHVec3 inverse=BVHVec3(direction.x==0.0f ? 0.0f : 1.0f/direction.x,
                            direction.y==0.0f ? 0.0f : 1.0f/direction.y,
                            direction.z==0.0f ? 0.0f : 1.0f/direction.z);
    float nearest=1000000.0f, hit_u=0.0f, hit_v=0.0f;
    int hit_id=-1, node=scene_nodes[scene*2], node_end=scene_nodes[scene*2+1];
    while (node<node_end) {
        int escape=nodes[node*3], first=nodes[node*3+1], count=nodes[node*3+2];
        if (!box_hit(bounds+node*6,origin,direction,inverse,nearest)) { node=escape; continue; }
        if (count==0) { ++node; continue; }
        for (int offset=first; offset<first+count; ++offset) {
            int id=triangle_ids[offset];
            BVH_DEVICE const float *triangle=geometry+id*10;
            BVHVec3 e1=load3(triangle+3), e2=load3(triangle+6);
            BVHVec3 p=cross(direction,e2);
            float determinant=dot(e1,p);
            if (fabs(determinant)<=triangle[9]) continue;
            float inverse_det=1.0f/determinant;
            BVHVec3 s=origin-load3(triangle);
            float u=dot(s,p)*inverse_det;
            if (u < -0.000001f) continue;
            BVHVec3 q=cross(s,e1);
            float v=dot(direction,q)*inverse_det;
            if (v < -0.000001f || u+v > 1.000001f) continue;
            float t=dot(e2,q)*inverse_det;
            // Match Tensor argmin ties: original scene order, not BVH leaf order.
            if (t>0.0001f && (t<nearest || (t==nearest && id<hit_id))) {
                nearest=t; hit_id=id; hit_u=u; hit_v=v;
            }
        }
        node=escape;
    }
    hits[ray_index*3]=nearest;
    hits[ray_index*3+1]=hit_u;
    hits[ray_index*3+2]=hit_v;
    hit_ids[ray_index]=hit_id;
}
"""


class BVH:
    """Closest-hit queries: distance, triangle ID (-1 on miss), u, v.

    Each mesh has an independent tree. Batch IDs index triangles concatenated in
    scene order; scalar queries retain original scene IDs. Outputs stay on-device
    and are not differentiable. Geometry is static.
    """

    def __init__(self, mesh: TriangleMesh | Sequence[TriangleMesh], device: str):
        self.device = Device.canonicalize(device)
        self.backend = self.device.split(":")[0]
        if self.backend not in _HEADERS:
            raise ValueError("BVH requires the METAL or CUDA backend")
        self.scenes = (mesh,) if isinstance(mesh, TriangleMesh) else tuple(mesh)
        if not self.scenes:
            raise ValueError("BVH requires at least one scene")
        self.batch_size = len(self.scenes)
        geometry, bounds, nodes, triangle_ids, scene_nodes = [], [], [], [], []
        for scene in self.scenes:
            packed = build_bvh(scene)
            node_start, leaf_start, triangle_start = len(nodes), len(triangle_ids), len(geometry)
            geometry.extend(packed.geometry)
            bounds.extend(packed.bounds)
            nodes.extend((escape+node_start, first+leaf_start, count) for escape, first, count in packed.nodes)
            triangle_ids.extend(index+triangle_start for index in packed.triangle_ids)
            scene_nodes.append((node_start, len(nodes)))
        self.node_count = len(nodes)
        # All-empty batches still get valid buffers; equal start/end skips traversal.
        self.geometry = Tensor(tuple(geometry) or ((0.0,)*10,), device=self.device, dtype=dtypes.float32).realize()
        self.bounds = Tensor(tuple(bounds) or ((0.0,)*6,), device=self.device, dtype=dtypes.float32).realize()
        self.nodes = Tensor(tuple(nodes) or ((0,0,0),), device=self.device, dtype=dtypes.int32).realize()
        self.triangle_ids = Tensor(tuple(triangle_ids) or (-1,), device=self.device, dtype=dtypes.int32).realize()
        self.scene_nodes = Tensor(tuple(scene_nodes), device=self.device, dtype=dtypes.int32).realize()
        self._programs = {}

    def _program(self, ray_count: int):
        if ray_count in self._programs:
            return self._programs[ray_count]
        renderer = Device[self.device].renderer
        if self.backend == "CUDA":
            from tinygrad.renderer.cstyle import CUDARenderer

            # A selected PTX renderer cannot compile handwritten CUDA C++.
            # CUDA/NVCC renderers already expose the standard source compiler.
            if not isinstance(renderer, CUDARenderer):
                renderer = CUDARenderer(renderer.target)
        source = (f"#define RAY_COUNT {ray_count}\n#define RAYS_PER_SCENE {ray_count//self.batch_size}\n"
                  + _HEADERS[self.backend] + _SOURCE)
        binary = renderer.compiler.compile_cached(source)
        info = ProgramInfo(name="bvh_closest_hit", global_size=((ray_count+63)//64,1,1), local_size=(64,1,1),
                           globals=tuple(range(9)), outs=(0,1), ins=tuple(range(2,9)), target=renderer.target)

        def program(*parameters: UOp) -> UOp:
            return UOp(Ops.PROGRAM, arg=info, src=(
                UOp(Ops.SINK, arg=KernelInfo(name="bvh_closest_hit")), UOp(Ops.LINEAR, src=parameters),
                UOp(Ops.SOURCE, arg=source), UOp(Ops.BINARY, arg=binary)))

        self._programs[ray_count] = program
        return program

    def intersect(self, origin: Tensor, directions: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.batch_size != 1:
            raise ValueError("Use intersect_batch for multiple scenes")
        if origin.shape != (3,) or directions.ndim != 2 or directions.shape[1] != 3 or directions.shape[0] == 0:
            raise ValueError("Expected origin (3,) and nonempty directions (rays, 3)")
        return self.intersect_batch(origin.reshape(1, 3), directions.reshape(1, directions.shape[0], 3))

    def intersect_batch(self, origins: Tensor, directions: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Trace (batch, rays, 3) directions from (batch, 3) origins in one dispatch.

        The four outputs are flat, scene-major tensors of length batch*rays.
        """
        if (origins.shape != (self.batch_size, 3) or directions.ndim != 3 or
                directions.shape[0] != self.batch_size or directions.shape[2] != 3 or directions.shape[1] == 0):
            raise ValueError(f"Expected origins ({self.batch_size}, 3) and nonempty directions ({self.batch_size}, rays, 3)")
        if any(t.dtype != dtypes.float32 or t.device != self.device for t in (origins, directions)):
            raise ValueError(f"Rays must be float32 on {self.device}")
        # Give origins their own buffer: camera slices alias the input buffer,
        # and this tinygrad version otherwise replays them with stale camera data.
        origins, directions = origins.clone().contiguous(), directions.contiguous()
        ray_count = self.batch_size*directions.shape[1]
        hits = Tensor.empty(ray_count, 3, device=self.device, dtype=dtypes.float32)
        ids = Tensor.empty(ray_count, device=self.device, dtype=dtypes.int32)
        hits, ids = hits.custom_kernel(ids, origins, directions, self.geometry, self.bounds, self.nodes,
                                      self.triangle_ids, self.scene_nodes, fxn=self._program(ray_count))[:2]
        return hits[:,0], ids, hits[:,1], hits[:,2]
