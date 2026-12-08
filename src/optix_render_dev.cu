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

__device__ bool dOtReaches(unsigned bit) { return (params.reach & bit) != 0; }

__device__ double dOtLenScale() { return otScene().lenScale; }

__device__ DHit& dOtIsoSlot() { return params.isoHits[optixGetLaunchIndex().x]; }

// A query's ray flags: any-hit off but for a camera ray's in a scene with something camera-hidden (kOtCamHide),
// whose any-hit program passes a camera-hidden triangle (__anyhit__camHidden). The geometry with an any-hit
// program to run says so in its own flags (Accel::build); the rest keeps it off there.
__device__ static inline unsigned dOtRayFlags(unsigned flags) {
    return (flags & kOtCamHide) ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT;
}

__device__ DOtHit dOtTraceClosest(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                  unsigned flags, float curveTmin, int skipSph) {
    unsigned p0 = flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)skipSph;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                  dOtRayFlags(flags), 0, 1, 0, p0, p1, p2);
    DOtHit r;
    if (!optixHitObjectIsHit()) {
        r.t = -1.0f;
        r.prim = r.inst = 0;
        r.kind = kOtTriangle;
        r.b1 = r.b2 = 0.0f;
        return r;
    }
    r.t = optixHitObjectGetRayTmax();
    r.prim = optixHitObjectGetPrimitiveIndex();
    r.inst = optixHitObjectGetInstanceId();
    // A custom primitive's hit kind is the kind its intersection program reported (0..127); a triangle's is
    // OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE or _BACK_FACE.
    const unsigned hk = optixHitObjectGetHitKind();
    if (hk < 0x80u) {
        r.kind = hk;
        r.b1 = r.b2 = 0.0f;
        return r;
    }
    r.kind = kOtTriangle;
    const float2 bc = optixHitObjectGetTriangleBarycentrics();
    r.b1 = bc.x;
    r.b2 = bc.y;
    return r;
}

__device__ bool dOtTraceAny(unsigned long long handle, float3 o, float3 d, float tmin, float tmax, unsigned flags,
                            float curveTmin, int skipSph) {
    unsigned p0 = flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)skipSph;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                  dOtRayFlags(flags) | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0, p0, p1, p2);
    return optixHitObjectIsHit();
}

__device__ bool dOtTraceTransmit(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                 float curveTmin, double& T) {
    unsigned p0 = kOtAnyHit | kOtSoftFibers, p1 = __float_as_uint(curveTmin), p2 = (unsigned)-1;
    unsigned p3 = (unsigned)__double2loint(T), p4 = (unsigned)__double2hiint(T);
    // The one query with any-hit on (__anyhit__softFibre): only the curves' build input runs it, the rest
    // disabling it in their geometry flags (optix_trace.cpp, Accel::build).
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, OptixVisibilityMask(255),
                  OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0, p0, p1, p2, p3, p4);
    T = __hiloint2double((int)p4, (int)p3);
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

// The custom primitives' test (spheres, isosurfaces, curves): the CUDA walk's own (dOtIntersectCustom), against the
// closest hit yet, the query's state from the payload (dOtTraceClosest). The hit's kind is the primitive's (with
// kOtSoftHit for a soft fibre a transmittance query crossed); a closest query's isosurface record is kept for the
// walk (dOtIsoSlot), which a closer hit replaces.
extern "C" __global__ void __intersection__custom() {
    const gpu::DScene& sc = gpu::otScene();
    const unsigned kind = gpu::dOtKindOfInput(sc, optixGetSbtGASIndex());
    const unsigned flags = optixGetPayload_0();
    const float curveTmin = __uint_as_float(optixGetPayload_1());
    const int skipSph = (int)optixGetPayload_2();
    const float3 o = optixGetObjectRayOrigin(), d = optixGetObjectRayDirection();
    const gpu::DVec3 ro{(gpu::Real)o.x, (gpu::Real)o.y, (gpu::Real)o.z};
    const gpu::DVec3 rd{(gpu::Real)d.x, (gpu::Real)d.y, (gpu::Real)d.z};
    gpu::DHit h;
    h.t = optixGetRayTmax();
    h.valid = false;
    h.matId = 0;
    h.sensorId = -1;
    h.emitter = -1;
    if (kind == gpu::kOtCurve && (flags & gpu::kOtSoftFibers)) {
        // A shadow ray's transmittance (dOtTraceTransmit): a soft fibre is reported with what it lets through,
        // for the any-hit program to multiply in.
        bool crossed;
        double pass;
        if (gpu::dOtSoftFibre(sc, optixGetPrimitiveIndex(), ro, rd, optixGetRayTmin(), curveTmin, h, crossed, pass)) {
            if (crossed)
                optixReportIntersection(h.t, kind | gpu::kOtSoftHit, (unsigned)__double2loint(pass),
                                        (unsigned)__double2hiint(pass));
            return;
        }
    }
    if (!gpu::dOtIntersectCustom(sc, kind, optixGetPrimitiveIndex(), ro, rd, optixGetRayTmin(), flags, curveTmin,
                                 skipSph, h))
        return;
    if (optixReportIntersection(h.t, kind) && kind == gpu::kOtImplicit && !(flags & gpu::kOtAnyHit))
        gpu::dOtIsoSlot() = h;
}

// A transmittance query's hit on a curve (dOtTraceTransmit). A soft fibre (kOtSoftHit) multiplies what it lets
// through into the query's transmittance, and the query goes on past it unless that has fallen to nothing (the
// CUDA walk's threshold); an opaque one ends it. The product is taken here, not in the intersection program,
// because only the any-hit program is called once a primitive a ray crosses
// (OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL on the curves' build input): a builder may split a primitive's
// box, and the intersection program then runs once a piece.
extern "C" __global__ void __anyhit__softFibre() {
    if (!(optixGetHitKind() & gpu::kOtSoftHit)) return;
    double T = __hiloint2double((int)optixGetPayload_4(), (int)optixGetPayload_3());
    T *= __hiloint2double((int)optixGetAttribute_1(), (int)optixGetAttribute_0());
    optixSetPayload_3((unsigned)__double2loint(T));
    optixSetPayload_4((unsigned)__double2hiint(T));
    if (T > 1e-4) optixIgnoreIntersection();
}

// A camera-hidden triangle's hit (the scene's own triangles whose material hides from the camera; Accel::build
// gives them this record): not there for a camera ray (kOtCamHide), there for any other ray, which it shadows and
// shows itself to. Instanced triangles are not hidden, as in the CUDA walk.
extern "C" __global__ void __anyhit__camHidden() {
    if (optixGetPayload_0() & gpu::kOtCamHide) optixIgnoreIntersection();
}

// With FTRACE_RTCORES_DEBUG=2 the pipeline raises OptiX's exceptions (a stack overflow, a trace too deep),
// and this reports them; otherwise none is raised and this never runs.
extern "C" __global__ void __exception__report() {
    printf("[rtcores] OptiX exception %d at launch index %u\n", optixGetExceptionCode(), optixGetLaunchIndex().x);
}
