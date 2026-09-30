"""One thread per pixel, stackless BVH traversal, integrated with tinygrad's JIT.

The same scalar kernel is compiled as Metal or CPU C. tinygrad owns allocation,
launches, synchronization and output lifetime. Its internal custom PROGRAM API is
version-sensitive; pyproject.toml pins the exercised version.
"""

from tinygrad import Device, UOp
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.uop.ops import KernelInfo, Ops, ProgramInfo

from sim.bvh import TRIANGLE_STRIDE

# Buffer slots: RGB8 output, camera, local rays, triangle records, AABBs, BVH nodes.
_BODY = r"""
typedef struct { float x, y, z; } V;
static inline V make_v(float x, float y, float z) { V v = {x,y,z}; return v; }
static inline V load3(GLOBAL const float *p) { return make_v(p[0],p[1],p[2]); }
static inline V add(V a, V b) { return make_v(a.x+b.x,a.y+b.y,a.z+b.z); }
static inline V sub(V a, V b) { return make_v(a.x-b.x,a.y-b.y,a.z-b.z); }
static inline V mul(V a, float b) { return make_v(a.x*b,a.y*b,a.z*b); }
static inline float dot3(V a, V b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline V cross3(V a, V b) { return make_v(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); }
static inline V unit(V v) { return mul(v,1.0f/SQRT(dot3(v,v))); }
static inline float clamp01(float v) { return FMIN(1.0f,FMAX(0.0f,v)); }

static inline int box_hit(GLOBAL const float *box, V origin, V direction, V inverse, float nearest) {
    float low = 0.0001f, high = nearest;
    for (int axis=0; axis<3; ++axis) {
        float o = axis==0 ? origin.x : (axis==1 ? origin.y : origin.z);
        float d = axis==0 ? direction.x : (axis==1 ? direction.y : direction.z);
        float inv = axis==0 ? inverse.x : (axis==1 ? inverse.y : inverse.z);
        if (d==0.0f) { if (o<box[axis] || o>box[axis+3]) return 0; }
        else {
            float a=(box[axis]-o)*inv, b=(box[axis+3]-o)*inv;
            low=FMAX(low,FMIN(a,b)); high=FMIN(high,FMAX(a,b));
            if (high<low) return 0;
        }
    }
    return 1;
}

static inline void trace_pixel(GLOBAL unsigned char *output, GLOBAL const float *camera,
                              GLOBAL const float *rays, GLOBAL const float *triangles,
                              GLOBAL const float *bounds, GLOBAL const int *nodes, int pixel) {
    V origin=load3(camera), right=load3(camera+3), up=load3(camera+6), forward=load3(camera+9);
    V ray=load3(rays+3*pixel);
    V direction=add(add(mul(right,ray.x),mul(up,ray.y)),mul(forward,ray.z));
    V inverse=make_v(direction.x==0.0f ? 0.0f : 1.0f/direction.x,
                  direction.y==0.0f ? 0.0f : 1.0f/direction.y,
                  direction.z==0.0f ? 0.0f : 1.0f/direction.z);
    float nearest=1000000.0f, hit_u=0.0f, hit_v=0.0f;
    int hit=-1, node=0;
    while (node<NODE_COUNT) {
        int escape=nodes[node*3], first=nodes[node*3+1], count=nodes[node*3+2];
        if (!box_hit(bounds+node*6,origin,direction,inverse,nearest)) { node=escape; continue; }
        if (count==0) { ++node; continue; }
        for (int index=first; index<first+count; ++index) {
            GLOBAL const float *triangle=triangles+index*TRIANGLE_STRIDE;
            V v0=load3(triangle), e1=load3(triangle+3), e2=load3(triangle+6);
            V p=cross3(direction,e2);
            float determinant=dot3(e1,p);
            if (ABS(determinant)<=triangle[26]) continue;
            float inv_det=1.0f/determinant;
            V s=sub(origin,v0);
            float u=dot3(s,p)*inv_det;
            if (u < -0.000001f || u > 1.000001f) continue;
            V q=cross3(s,e1);
            float v=dot3(direction,q)*inv_det;
            if (v < -0.000001f || u+v > 1.000001f) continue;
            float t=dot3(e2,q)*inv_det;
            if (t>0.0001f && t<nearest) { nearest=t; hit=index; hit_u=u; hit_v=v; }
        }
        node=escape;
    }
    float sky=clamp01(direction.y*0.5f+0.5f);
    V rgb=make_v(0.18f+0.22f*sky,0.25f+0.30f*sky,0.38f+0.42f*sky);
    if (hit>=0) {
        GLOBAL const float *triangle=triangles+hit*TRIANGLE_STRIDE;
        V normal=unit(add(add(load3(triangle+9),mul(load3(triangle+12),hit_u)),mul(load3(triangle+15),hit_v)));
        float diffuse=clamp01(dot3(normal,make_v(-0.4364357805f,0.8728715609f,0.2182178902f)));
        rgb=load3(triangle+18);
        if (triangle[25]!=0.0f) {
            V position=add(origin,mul(direction,nearest));
            float checker=MOD(FLOOR(position.x/triangle[24])+FLOOR(position.z/triangle[24]),2.0f);
            if (checker!=0.0f) rgb=load3(triangle+21);
        }
        rgb=mul(rgb,0.2f+0.8f*diffuse);
    }
    output[pixel*3]=(unsigned char)(clamp01(rgb.x)*255.0f+0.5f);
    output[pixel*3+1]=(unsigned char)(clamp01(rgb.y)*255.0f+0.5f);
    output[pixel*3+2]=(unsigned char)(clamp01(rgb.z)*255.0f+0.5f);
}
"""


def trace_program(device: str, pixels: int, node_count: int):
    """Compile once and return the custom_kernel callback, capturing only metadata."""
    backend = device.split(":")[0]
    renderer = Device[device].renderer
    definitions = f"#define PIXELS {pixels}\n#define NODE_COUNT {node_count}\n#define TRIANGLE_STRIDE {TRIANGLE_STRIDE}\n"
    if backend == "METAL":
        header = """#include <metal_stdlib>
using namespace metal;
#define GLOBAL device
#define FMIN fmin
#define FMAX fmax
#define ABS fabs
#define SQRT sqrt
#define FLOOR floor
#define MOD fmod
"""
        entry = """
kernel void trace_triangles(device unsigned char *p0 [[buffer(0)]], device const float *p1 [[buffer(1)]],
 device const float *p2 [[buffer(2)]], device const float *p3 [[buffer(3)]],
 device const float *p4 [[buffer(4)]], device const int *p5 [[buffer(5)]], uint pixel [[thread_position_in_grid]]) {
    if (pixel<PIXELS) trace_pixel(p0,p1,p2,p3,p4,p5,(int)pixel);
}
"""
        compiler = renderer.compiler
        global_size, local_size = ((pixels+63)//64, 1, 1), (64, 1, 1)
    elif backend == "CPU":
        header = """extern float fminf(float, float);
extern float fmaxf(float, float);
extern float fabsf(float);
extern float sqrtf(float);
extern float floorf(float);
extern float fmodf(float, float);
#define GLOBAL
#define FMIN fminf
#define FMAX fmaxf
#define ABS fabsf
#define SQRT sqrtf
#define FLOOR floorf
#define MOD fmodf
"""
        entry = """
void trace_triangles(unsigned char *p0, const float *p1, const float *p2, const float *p3,
                     const float *p4, const int *p5) {
    for (int pixel=0; pixel<PIXELS; ++pixel) trace_pixel(p0,p1,p2,p3,p4,p5,pixel);
}
"""
        compiler = ClangRenderer(renderer.target).compiler
        global_size, local_size = (1, 1, 1), (1, 1, 1)
    else:
        raise ValueError(f"Triangle kernel supports METAL and CPU, not {device}")
    source = definitions + header + _BODY + entry
    binary = compiler.compile_cached(source)
    info = ProgramInfo(name="trace_triangles", global_size=global_size, local_size=local_size,
                       globals=(0, 1, 2, 3, 4, 5), outs=(0,), ins=(1, 2, 3, 4, 5), target=renderer.target)

    def program(*parameters: UOp) -> UOp:
        return UOp(Ops.PROGRAM, arg=info, src=(
            UOp(Ops.SINK, arg=KernelInfo(name="trace_triangles")),
            UOp(Ops.LINEAR, src=parameters), UOp(Ops.SOURCE, arg=source), UOp(Ops.BINARY, arg=binary)))

    return program
