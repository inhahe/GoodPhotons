// The OptiX tracer's device programs (optix_trace.h): compiled by nvcc to OptiX-IR at build time,
// not into ftrace's CUDA code, and embedded in the executable (CMakeLists.txt, cmake/embed_binary.cmake),
// from which optix_trace.cpp builds its pipeline when first asked.
//
// One ray a launch index. optixTraverse leaves the hit in the hit object without calling a program,
// so the hit group has none and the triangles are met by the RT cores' own test.
#include <optix.h>

#include "optix_trace_shared.h"

// A definition (OptiX fills it at each launch), so in a linkage block rather than declared extern.
extern "C" {
__constant__ optixtrace::Params params;
}

extern "C" __global__ void __raygen__trace() {
    const unsigned i = optixGetLaunchIndex().x;
    if (i >= params.n) return;
    const float4 a = params.rays[2 * i], b = params.rays[2 * i + 1];
    const unsigned flags = params.anyHit
        ? (OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT)
        : OPTIX_RAY_FLAG_DISABLE_ANYHIT;
    optixTraverse(params.handle, make_float3(a.x, a.y, a.z), make_float3(b.x, b.y, b.z), a.w, b.w,
                  0.0f, OptixVisibilityMask(255), flags, 0, 1, 0);
    optixtrace::Hit h;
    if (optixHitObjectIsHit()) {
        h.t = optixHitObjectGetRayTmax();
        h.prim = optixHitObjectGetPrimitiveIndex();
        h.inst = optixHitObjectGetInstanceId();
        const float2 bc = optixHitObjectGetTriangleBarycentrics();
        h.b1 = bc.x;
        h.b2 = bc.y;
    } else {
        h.t = -1.0f;
        h.prim = h.inst = 0xFFFFFFFFu;
        h.b1 = h.b2 = 0.0f;
    }
    params.out[i] = h;
}

// Never invoked (optixTraverse does not), but a pipeline's shader binding table names one.
extern "C" __global__ void __miss__none() {}
