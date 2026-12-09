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
//
// It is compiled once a family of programs (FT_OT_FAMILY, optix_render_dc.h): the backward walk's (mode R's
// raygen), the forward trace's (the photon passes') and the photon map's gather (mode M's camera side), each its
// own module, with its own launch parameters, raygen and direct callables -- and each in two variants, the time
// held at the instant or not (FT_OT_MOTION).
#define FT_FAMILY_TU 1
#define FT_OPTIX 1
#include <optix.h>

#include "optix_trace_shared.h"
#include "render_cuda_dev.cuh"
#if FT_OT_FAMILY == FT_OT_FAMILY_GATHER
#include "render_cuda_dev2.cuh"   // the gather (kGather's body, dPhotonGather)
#endif

extern "C" {
#if FT_OT_FAMILY == FT_OT_FAMILY_FORWARD
__constant__ gpu::DOtForwardLaunch params;
#elif FT_OT_FAMILY == FT_OT_FAMILY_GATHER
__constant__ gpu::DOtGatherLaunch params;
#else
__constant__ gpu::DOtLaunch params;
#endif
}

namespace gpu {

__device__ static inline const DScene& otScene() { return *params.c.sc; }

// A launch index's slots by threadIdx, which OptiX makes the launch index (Programming Guide 6.2: %tid). Not by
// optixGetLaunchIndex(): OptiX inlines every caller of an API function into its callers, and the path's time
// (dMotionU) is read by the pattern evaluators and the motion helpers, which the walks keep out of line.
__device__ DOtThread& dOtThread() { return params.c.threads[threadIdx.x]; }

__device__ bool dOtReaches(unsigned bit) { return (params.c.reach & bit) != 0; }

__device__ int* dOtStopFlag() { return params.c.stopFlag; }
__device__ int* dOtStopSeen() { return params.c.stopSeen; }
__device__ unsigned long long* dOtGatherDone() { return params.c.gatherDone; }

__device__ double dOtLenScale() { return otScene().lenScale; }

__device__ DOtSlot& dOtSlot() { return params.c.slots[threadIdx.x]; }

// A query's ray flags: any-hit off but for a camera ray's in a scene with something camera-hidden (kOtCamHide)
// and a query at the path's time (kOtTimed), whose any-hit program passes a camera-hidden or a moving triangle
// (__anyhit__triFilter). The geometry with an any-hit program to run says so in its own flags
// (Accel::build); the rest keeps it off there.
__device__ static inline unsigned dOtRayFlags(unsigned flags) {
    return (flags & (kOtCamHide | kOtTimed)) ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT;
}
// A query's visibility mask: at the path's time, the movers' geometry for the moving instances where they stand
// at the instant (optix_trace_shared.h).
__device__ static inline OptixVisibilityMask dOtRayMask(unsigned flags) {
    return OptixVisibilityMask((flags & kOtTimed) ? optixtrace::kRayMaskTimed : optixtrace::kRayMaskInstant);
}

__device__ DOtHit dOtTraceClosest(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                  unsigned flags, float curveTmin, int skipSph) {
    unsigned p0 = flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)skipSph;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, dOtRayMask(flags), dOtRayFlags(flags), 0,
                  1, 0, p0, p1, p2);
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
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, dOtRayMask(flags),
                  dOtRayFlags(flags) | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0, p0, p1, p2);
    return optixHitObjectIsHit();
}

__device__ bool dOtTraceTransmit(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                 unsigned flags, float curveTmin, double& T) {
    unsigned p0 = kOtAnyHit | kOtSoftFibers | flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)-1;
    unsigned p3 = (unsigned)__double2loint(T), p4 = (unsigned)__double2hiint(T);
    // Any-hit on (__anyhit__softFibre): only the curves' and the movers' build inputs run it, and the filtered
    // triangles' (__anyhit__triFilter), the rest disabling it in their geometry flags (Accel::build).
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, 0.0f, dOtRayMask(flags),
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

#if FT_OT_FAMILY == FT_OT_FAMILY_GATHER
// The photon map's gather (kGather): the same samples as the CUDA kernel's thread g of G, the launch's index of its
// width.
extern "C" __global__ void __raygen__gather() {
    const gpu::DOtGatherLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    gpu::gaSamples(sc, *p.pm, *p.pmC, p.bm, *p.cam, p.film, p.hits, p.idxBase, p.idxEnd, p.chunkSpp, p.sppTotal,
                   p.sampleBase, p.resX, p.diffraction, p.fgRays, p.seedBase, (long long)optixGetLaunchIndex().x,
                   (long long)optixGetLaunchDimensions().x);
}
#elif FT_OT_FAMILY == FT_OT_FAMILY_FORWARD
// The photon trace (kTrace): the same photons as the CUDA kernel's thread g of G, the launch's index of its width.
// No camera of its set moves (forwardOnRtCores), so there are no posed copies to seed.
extern "C" __global__ void __raygen__forward() {
    const gpu::DOtForwardLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a photon sets one
    gpu::fwSamples(sc, *p.cs, p.energy, p.N, p.diffraction, p.seedBase, p.maxBounce, p.camMode, p.heroC,
                   p.perPhotonSeed, p.photonBase, (long long)optixGetLaunchIndex().x,
                   (long long)optixGetLaunchDimensions().x);
}
#else
// Mode R (kBackward): the same samples as the CUDA kernel's thread g of G, the launch's index of its width.
extern "C" __global__ void __raygen__backward() {
    const gpu::DOtLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    gpu::bkSamples(sc, *p.cam, p.film, p.hits, p.totalSamples,
                   p.chunkSpp, p.sppTotal, p.sampleBase, p.resX, p.diffraction, p.seedBase, p.heroC, p.filmSpec,
                   (long long)optixGetLaunchIndex().x, (long long)optixGetLaunchDimensions().x);
}
#endif

// Never invoked (optixTraverse does not), but a pipeline's shader binding table names one.
extern "C" __global__ void __miss__none() {}

namespace {
// What an intersection program reads of its query (dOtTraceClosest's payload, its ray) and starts from: the
// query's flags, the curves' own tmin, the sphere it does not see, the object-space ray, a hit record no
// nearer than the closest yet.
struct OtQuery {
    unsigned flags;
    float curveTmin;
    int skipSph;
    gpu::DVec3 ro, rd;
    gpu::DHit h;
    __device__ OtQuery() {
        flags = optixGetPayload_0();
        curveTmin = __uint_as_float(optixGetPayload_1());
        skipSph = (int)optixGetPayload_2();
        const float3 o = optixGetObjectRayOrigin(), d = optixGetObjectRayDirection();
        ro = gpu::DVec3{(gpu::Real)o.x, (gpu::Real)o.y, (gpu::Real)o.z};
        rd = gpu::DVec3{(gpu::Real)d.x, (gpu::Real)d.y, (gpu::Real)d.z};
        h.t = optixGetRayTmax();
        h.valid = false;
        h.matId = 0;
        h.sensorId = -1;
        h.emitter = -1;
    }
};
// A soft fibre a transmittance query crossed at `t`, of kind `kind`, letting `pass` through: the report the
// any-hit program multiplies in (__anyhit__softFibre reads the double from the two attributes).
__device__ __forceinline__ void otReportSoftFibre(float t, unsigned kind, double pass) {
    optixReportIntersection(t, kind | gpu::kOtSoftHit, (unsigned)__double2loint(pass), (unsigned)__double2hiint(pass));
}
}  // namespace

// The custom primitives' test (spheres, isosurfaces, curves): the CUDA walk's own (dOtIntersectCustom), against the
// closest hit yet, the query's state from the payload (dOtTraceClosest). The hit's kind is the primitive's (with
// kOtSoftHit for a soft fibre a transmittance query crossed); a closest query's isosurface record is kept for the
// walk (dOtSlot), which a closer hit replaces. A mover is not here for a query at the path's time
// (__intersection__mover meets it).
extern "C" __global__ void __intersection__custom() {
    const gpu::DScene& sc = gpu::otScene();
    const unsigned kind = gpu::dOtKindOfInput(sc, optixGetSbtGASIndex());
    if (!gpu::dOtStillHere(sc, kind, optixGetPrimitiveIndex(), optixGetPayload_0())) return;
    OtQuery q;
    if (kind == gpu::kOtCurve && (q.flags & gpu::kOtSoftFibers)) {
        // A shadow ray's transmittance (dOtTraceTransmit): a soft fibre is reported with what it lets through,
        // for the any-hit program to multiply in.
        bool crossed;
        double pass;
        if (gpu::dOtSoftFibre(sc, optixGetPrimitiveIndex(), q.ro, q.rd, optixGetRayTmin(), q.curveTmin, q.h, crossed,
                              pass)) {
            if (crossed) otReportSoftFibre(q.h.t, kind, pass);
            return;
        }
    }
    if (!gpu::dOtIntersectCustom(sc, kind, optixGetPrimitiveIndex(), q.ro, q.rd, optixGetRayTmin(), q.flags,
                                 q.curveTmin, q.skipSph, q.h))
        return;
    if (optixReportIntersection(q.h.t, kind) && kind == gpu::kOtImplicit && !(q.flags & gpu::kOtAnyHit))
        gpu::dOtSlot().hit = q.h;
}

// The movers' test, for a query at the path's time (kOtTimed; the movers' geometry is that query's alone, by its
// mask): the CUDA walk's timed tests (dOtIntersectMover), the query's state from the payload. The hit's kind is
// kOtMover (with kOtSoftHit for a moving soft fibre a transmittance query crossed); a closest query's record is
// kept for the walk (dOtSlot), with the solid its triangle bounds.
extern "C" __global__ void __intersection__mover() {
    if (!(optixGetPayload_0() & gpu::kOtTimed)) return;
    const gpu::DScene& sc = gpu::otScene();
    const int g = params.c.movers[optixGetPrimitiveIndex()];
    OtQuery q;
    if (q.flags & gpu::kOtSoftFibers) {
        bool crossed;
        double pass;
        if (gpu::dOtSoftMover(sc, g, q.ro, q.rd, optixGetRayTmin(), q.curveTmin, q.h, crossed, pass)) {
            if (crossed) otReportSoftFibre(q.h.t, gpu::kOtMover, pass);
            return;
        }
    }
    int bounds = -1;
    if (!gpu::dOtIntersectMover(sc, g, q.ro, q.rd, optixGetRayTmin(), q.flags, q.curveTmin, q.skipSph, q.h, bounds))
        return;
    if (optixReportIntersection(q.h.t, gpu::kOtMover) && !(q.flags & gpu::kOtAnyHit)) {
        gpu::DOtSlot& slot = gpu::dOtSlot();
        slot.hit = q.h;
        slot.bounds = bounds;
    }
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

// A filtered triangle's hit (the scene's own triangles a query may pass by; Accel::build gives them this record):
// not there for a camera ray (kOtCamHide) if its material hides from the camera -- there for any other ray, which
// it shadows and shows itself to -- nor, if it moves, for a query at the path's time (kOtTimed), which meets it
// in the movers' geometry. Instanced triangles are not hidden, as in the CUDA walk.
extern "C" __global__ void __anyhit__triFilter() {
    const gpu::DScene& sc = gpu::otScene();
    const unsigned flags = optixGetPayload_0();
    const unsigned prim = optixGetPrimitiveIndex();   // the scene's own triangle (instance 0)
    if ((flags & gpu::kOtTimed) && sc.mo.primMoves && sc.mo.primMoves[prim]) optixIgnoreIntersection();
    if ((flags & gpu::kOtCamHide) && sc.mats[sc.tris[prim].matId].hideCamera != 0) optixIgnoreIntersection();
}

// With FTRACE_RTCORES_DEBUG=2 the pipeline raises OptiX's exceptions (a stack overflow, a trace too deep),
// and this reports them; otherwise none is raised and this never runs.
extern "C" __global__ void __exception__report() {
    printf("[rtcores] OptiX exception %d at launch index %u\n", optixGetExceptionCode(), optixGetLaunchIndex().x);
}
