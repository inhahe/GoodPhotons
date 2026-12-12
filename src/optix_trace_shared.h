// What the OptiX tracer's host code (optix_trace.cpp) and its device programs (optix_trace_dev.cu)
// both read: the launch's parameters and a hit's record. Plain C++ types and CUDA's vector types
// alone, so either compiler takes it.
#pragma once

#include <optix_types.h>
#include <vector_types.h>

namespace optixtrace {

// The render build's visibility masks, an instance's (Accel::build) against a query's (its device code). A
// query without a time sees the scene at the frame's instant -- what moves too, where it stands then
// (kMaskInstant) -- and one with a time sees what holds still and what moves where the path's time has it (the
// motion transforms and motion geometry, and the movers' geometry: kMaskTimed), but nothing that moves where it
// stands at the instant.
constexpr unsigned kMaskStill = 1u, kMaskInstant = 2u, kMaskTimed = 4u;
constexpr unsigned kRayMaskInstant = kMaskStill | kMaskInstant, kRayMaskTimed = kMaskStill | kMaskTimed;

// One ray's hit, as OptiX found it on the RT cores. `t` is -1 for a miss. `inst` is 0 for a
// triangle of the scene's own (Scene::tris, numbered `prim`) and k + 1 for one of instance k
// (Scene::instances[k], numbered `prim` in its asset's Blas::tris). (b1, b2) are the barycentrics
// of the triangle's second and third vertices.
struct Hit {
    float t;
    unsigned prim, inst;
    float b1, b2;
};

// The launch: `n` rays, ray i at rays[2i] (origin, tmin) and rays[2i + 1] (direction, tmax),
// its hit written to out[i]. `anyHit`: a shadow ray, which stops at the first triangle it meets
// (its `t` is that triangle's, not the nearest).
struct Params {
    OptixTraversableHandle handle;
    const float4* rays;
    Hit* out;
    unsigned n;
    unsigned anyHit;
};

}  // namespace optixtrace
