// The OptiX render build (GPU-RT-CORES): the renderer's device code (render_cuda_dev.cuh) compiled a second
// time, as OptiX programs, so its walks trace on the RT cores. Compiled by nvcc to OptiX-IR at build time,
// relocatable (a device global the code reads but this unit does not define stays an unresolved extern,
// which optixModuleCreate refuses, rather than a silent zero), embedded in the executable, and compiled by
// the driver's OptiX when first used (optix_render.cpp); render_cuda.cu launches it.
//
// What differs from the CUDA build is in the header under FT_OPTIX: the walks are OptiX's alone (the scene
// a launch renders is one OptiX traces whole: optixtrace::supports), the path's time is the instant, the
// first-event slots are an array a launch index, and the walks (and the trapping stubs of what the build
// compiles out) are direct callables, with what they call at each vertex inlined into them (optix_render_dc.h
// says why). This unit defines what the header leaves to it: the launch, the
// slot and the traversal, the direct callables' programs and the raygen.
#define FT_FAMILY_TU 1
#define FT_OPTIX 1
#include <optix.h>

#include "render_cuda_dev.cuh"

extern "C" {
__constant__ gpu::DOtLaunch params;
}

namespace gpu {

__device__ static inline const DScene& otScene() { return *params.sc; }

__device__ DOtThread& dOtThread() { return params.threads[optixGetLaunchIndex().x]; }

__device__ bool dOtSplitSized() { return params.splitSized != 0; }

__device__ double dOtLenScale() { return otScene().lenScale; }

__device__ DOtHit dOtTraceClosest(unsigned long long handle, float3 o, float3 d, float tmin, float tmax) {
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                  OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    DOtHit r;
    if (!optixHitObjectIsHit()) {
        r.t = -1.0f;
        r.prim = r.inst = 0;
        r.b1 = r.b2 = 0.0f;
        return r;
    }
    r.t = optixHitObjectGetRayTmax();
    r.prim = optixHitObjectGetPrimitiveIndex();
    r.inst = optixHitObjectGetInstanceId();
    const float2 bc = optixHitObjectGetTriangleBarycentrics();
    r.b1 = bc.x;
    r.b2 = bc.y;
    return r;
}

__device__ bool dOtTraceAny(unsigned long long handle, float3 o, float3 d, float tmin, float tmax) {
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                  OPTIX_RAY_FLAG_DISABLE_ANYHIT | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0);
    return optixHitObjectIsHit();
}

}  // namespace gpu

// The direct callables, in FT_OT_DC_LIST's order (the shader binding table's).
#define FT_OT_DC_ENTRY(label, fn)                                                       \
    extern "C" __device__ void __direct_callable__##label(void* args) {                 \
        gpu::dOtInvoke(&gpu::FT_OT_STRIP fn, args);                                      \
    }
#define FT_OT_STRIP(...) __VA_ARGS__
FT_OT_DC_LIST(FT_OT_DC_ENTRY)
#undef FT_OT_DC_ENTRY
#undef FT_OT_STRIP

// Mode R (kBackward): the same samples as the CUDA kernel's thread g of G, the launch's index of its width.
extern "C" __global__ void __raygen__backward() {
    const gpu::DOtLaunch& p = params;
    gpu::bkSamples(gpu::otScene(), *p.cam, p.film, p.hits, p.totalSamples,
                   p.chunkSpp, p.sppTotal, p.sampleBase, p.resX, p.diffraction, p.seedBase, p.heroC, p.filmSpec,
                   (long long)optixGetLaunchIndex().x, (long long)optixGetLaunchDimensions().x);
}

// Never invoked (optixTraverse does not), but a pipeline's shader binding table names one.
extern "C" __global__ void __miss__none() {}

// With FTRACE_RTCORES_DEBUG=2 the pipeline raises OptiX's exceptions (a stack overflow, a trace too deep),
// and this reports them; otherwise none is raised and this never runs.
extern "C" __global__ void __exception__report() {
    printf("[rtcores] OptiX exception %d at launch index %u\n", optixGetExceptionCode(), optixGetLaunchIndex().x);
}
