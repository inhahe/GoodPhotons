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
// raygen), the forward trace's (the photon passes'), the gathers' (mode M's camera side, and mode S's visible
// points and gathers), BDPT's (modes D's and J's) and VCM's (mode U's), each its own module -- BDPT's split by
// reach into several (FT_OT_PART), which one pipeline links, so what each defines out of line is static -- with
// its own launch parameters, raygens and direct callables, and each in two variants, the time held at the instant
// or not (FT_OT_MOTION).
#define FT_FAMILY_TU 1
#define FT_OPTIX 1
#include <optix.h>

#include "optix_trace_shared.h"
#include "render_cuda_dev.cuh"
#if FT_OT_FAMILY == FT_OT_FAMILY_GATHER
#include "render_cuda_dev2.cuh"   // the gathers (gaSamples, dPhotonGather; mode S's sppmVisibleSamples, ...)
#elif FT_OT_FAMILY == FT_OT_FAMILY_BDPT
#include "render_cuda_bdpt.cuh"   // BDPT's sample (bdSamples, bdSample)
#elif FT_OT_FAMILY == FT_OT_FAMILY_VCM
#include "render_cuda_dev2.cuh"   // mode U's passes (vcmLightSamples, vcmCameraSamples)
#endif
// Whether this family's programs answer the footprint walk's crossing queries (kOtCrossing: dWalkSegment's nearest
// face, dFaceKindsAt's count): those whose code walks a footprint, the gather's, BDPT's (mode J's point merges) and
// VCM's (mode U's inline merges).
#define FT_OT_CROSSINGS FT_OT_FAMILY_CROSSINGS(FT_OT_FAMILY)
// Whether they answer a camera leg's occlusion query through the faces light passes straight on (kOtPassStraight):
// the forward trace's, whose camera splats walk those legs.
#define FT_OT_PASS_STRAIGHT FT_OT_FAMILY_PASS_STRAIGHT(FT_OT_FAMILY)

extern "C" {
#if FT_OT_FAMILY == FT_OT_FAMILY_FORWARD
__constant__ gpu::DOtForwardLaunch params;
#elif FT_OT_FAMILY == FT_OT_FAMILY_GATHER
__constant__ gpu::DOtGatherLaunch params;
#elif FT_OT_FAMILY == FT_OT_FAMILY_BDPT
__constant__ gpu::DOtBdptLaunch params;
#elif FT_OT_FAMILY == FT_OT_FAMILY_VCM
__constant__ gpu::DOtVcmLaunch params;
#else
__constant__ gpu::DOtLaunch params;
#endif
}

namespace gpu {

__device__ static inline const DScene& otScene() { return *params.c.sc; }

// A launch index's slots by threadIdx, which OptiX makes the launch index (Programming Guide 6.2: %tid). Not by
// optixGetLaunchIndex(): OptiX inlines every caller of an API function into its callers, and the path's time
// (dMotionU) is read by the pattern evaluators and the motion helpers, which the walks keep out of line.
__device__ static DOtThread& dOtThread() { return params.c.threads[threadIdx.x]; }

__device__ static bool dOtReaches(unsigned bit) { return (params.c.reach & bit) != 0; }

__device__ static int* dOtStopFlag() { return params.c.stopFlag; }
__device__ static int* dOtCavityFault() { return params.c.cavityFault; }
__device__ static int* dOtStopSeen() { return params.c.stopSeen; }
__device__ static unsigned long long* dOtGatherDone() { return params.c.gatherDone; }

__device__ static double dOtLenScale() { return otScene().lenScale; }

#if FT_OT_FAMILY == FT_OT_FAMILY_BDPT || FT_OT_FAMILY == FT_OT_FAMILY_VCM
// What the CUDA kernels read from constants (DBdptKnobs), the launch's: a copy, as no reference into the launch
// parameters is an address to hand on.
__device__ static DBdptKnobs dOtBdptKnobs() { return params.knobs; }
#endif

__device__ static DOtSlot& dOtSlot() { return params.c.slots[threadIdx.x]; }

// A query's ray flags: any-hit off but for a camera ray's in a scene with something camera-hidden (kOtCamHide),
// whose any-hit program passes a camera-hidden triangle (__anyhit__triFilter). The geometry with an any-hit
// program to run says so in its own flags (Accel::build); the rest keeps it off there. A crossing query
// (kOtCrossing) enforces it on every primitive, whose any-hit program passes a face light passes or counts it, and
// so does a camera leg's through the faces light passes straight on (kOtPassStraight).
__device__ static inline unsigned dOtRayFlags(unsigned flags) {
    if (flags & (kOtCrossing | kOtPassStraight)) return OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
    return (flags & kOtCamHide) ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT;
}
// A query's visibility mask: at the path's time, what moves where that time has it in place of where it stands at
// the instant (optix_trace_shared.h).
__device__ static inline OptixVisibilityMask dOtRayMask(unsigned flags) {
    return OptixVisibilityMask((flags & kOtTimed) ? optixtrace::kRayMaskTimed : optixtrace::kRayMaskInstant);
}
// A query's time on OptiX's motion (the motion transforms and motion geometry under kMaskTimed: Accel::build):
// the path's (dMotionU, a fraction of the interval, as their keys are spread) at the path's time, 0 otherwise --
// such a query sees no motion (its mask), and the programs that hold the time still pass nothing else.
__device__ static inline float dOtRayTime(unsigned flags) {
    return (kMotionLive && (flags & kOtTimed)) ? dMotionU() : 0.0f;
}

__device__ static DOtHit dOtTraceClosest(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                         unsigned flags, float curveTmin, int skipSph) {
    unsigned p0 = flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)skipSph;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, dOtRayTime(flags), dOtRayMask(flags),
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

__device__ static bool dOtTraceAny(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                   unsigned flags, float curveTmin, int skipSph, unsigned* flagsOut) {
    unsigned p0 = flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)skipSph;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, dOtRayTime(flags), dOtRayMask(flags),
                  dOtRayFlags(flags) | OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0, p0, p1, p2);
    if (flagsOut) *flagsOut = p0;
    return optixHitObjectIsHit();
}

#if FT_OT_CROSSINGS
// Every face the ray crosses with t in [tmin, tmax], by kind (dFaceKindsAt's): an any-hit program counts each in the
// last two payload values (8 bits a kind) and lets the ray on, the faces light passes and the curves unseen.
__device__ static FaceCounts dOtTraceFaceKinds(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                               unsigned flags) {
    static_assert(kFaceKinds == 5, "four kinds in one payload value, the fifth in the next");
    flags |= kOtCrossing | kOtCountFaces;
    unsigned p0 = flags, p1 = __float_as_uint(0.0f), p2 = (unsigned)-1, p3 = 0, p4 = 0;
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, dOtRayTime(flags), dOtRayMask(flags),
                  dOtRayFlags(flags), 0, 1, 0, p0, p1, p2, p3, p4);
    FaceCounts k;
    for (int f = 0; f < 4; ++f) k.n[f] = (int)((p3 >> (8 * f)) & 0xFFu);
    k.n[4] = (int)p4;
    return k;
}
#endif

__device__ static bool dOtTraceTransmit(unsigned long long handle, float3 o, float3 d, float tmin, float tmax,
                                        unsigned flags, float curveTmin, double& T) {
    unsigned p0 = kOtAnyHit | kOtSoftFibers | flags, p1 = __float_as_uint(curveTmin), p2 = (unsigned)-1;
    unsigned p3 = (unsigned)__double2loint(T), p4 = (unsigned)__double2hiint(T);
    // Any-hit on (__anyhit__softFibre): only the curves' and the movers' build inputs run it, and the filtered
    // triangles' (__anyhit__triFilter), the rest disabling it in their geometry flags (Accel::build).
    optixTraverse((OptixTraversableHandle)handle, o, d, tmin, tmax, dOtRayTime(flags), dOtRayMask(flags),
                  OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT, 0, 1, 0, p0, p1, p2, p3, p4);
    T = __hiloint2double((int)p4, (int)p3);
    return optixHitObjectIsHit();
}

}  // namespace gpu

// The module this compile is, in a family split by reach (FT_OT_FAMILY_SPLITS, optix_render_dc.h): FT_OT_PART, the
// reach of the callables it holds, the base's (FT_OT_REACH_NONE) also holding the raygens and the hit, miss and
// exception programs. Unset (an unsplit family's one module, the call graph's PTX): every program.
#if defined(FT_OT_PART) && FT_OT_FAMILY_SPLITS(FT_OT_FAMILY)
#if FT_OT_PART != FT_OT_REACH_NONE && FT_OT_PART != FT_OT_REACH_DEEP && FT_OT_PART != FT_OT_REACH_MERGE && \
    FT_OT_PART != FT_OT_REACH_MERGE_DEEP
#error "FT_OT_PART is not one of BDPT's parts' reaches (optix_render.cpp kBdptPartReaches)"
#endif
#define FT_OT_IN_PART(reach) (FT_OT_PART == (reach))
#else
#define FT_OT_IN_PART(reach) 1
#endif
// The text of a program of reach token R (NONE, DEEP, ...: a list entry's third) where this module holds it.
#if FT_OT_IN_PART(FT_OT_REACH_NONE)
#define FT_OT_EMIT_NONE(...) __VA_ARGS__
#else
#define FT_OT_EMIT_NONE(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_SPLIT)
#define FT_OT_EMIT_SPLIT(...) __VA_ARGS__
#else
#define FT_OT_EMIT_SPLIT(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_HAIR)
#define FT_OT_EMIT_HAIR(...) __VA_ARGS__
#else
#define FT_OT_EMIT_HAIR(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_CAMERAS)
#define FT_OT_EMIT_CAMERAS(...) __VA_ARGS__
#else
#define FT_OT_EMIT_CAMERAS(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_DEEP)
#define FT_OT_EMIT_DEEP(...) __VA_ARGS__
#else
#define FT_OT_EMIT_DEEP(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_MERGE)
#define FT_OT_EMIT_MERGE(...) __VA_ARGS__
#else
#define FT_OT_EMIT_MERGE(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_MERGE_DEEP)
#define FT_OT_EMIT_MERGE_DEEP(...) __VA_ARGS__
#else
#define FT_OT_EMIT_MERGE_DEEP(...)
#endif
// A reach a split family keeps in its base module (FT_OT_REACH_IN_BASE).
static_assert((FT_OT_REACH_IN_BASE & FT_OT_REACH_CAVITY) != 0, "the cavity probe is the base module's");
#if FT_OT_IN_PART(FT_OT_REACH_NONE)
#define FT_OT_EMIT_CAVITY(...) __VA_ARGS__
#else
#define FT_OT_EMIT_CAVITY(...)
#endif
// The gradient-index march's and mode W's gathers': the families that have them are not split (BDPT's walks bend
// no ray and gather nothing).
#if FT_OT_IN_PART(FT_OT_REACH_GRIN)
#define FT_OT_EMIT_GRIN(...) __VA_ARGS__
#else
#define FT_OT_EMIT_GRIN(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_GI)
#define FT_OT_EMIT_GI(...) __VA_ARGS__
#else
#define FT_OT_EMIT_GI(...)
#endif
#if FT_OT_IN_PART(FT_OT_REACH_GI_SPLIT)
#define FT_OT_EMIT_GI_SPLIT(...) __VA_ARGS__
#else
#define FT_OT_EMIT_GI_SPLIT(...)
#endif

// The direct callables, in FT_OT_DC_LIST's order (the shader binding table's), each in its reach's module.
#define FT_OT_DC_ENTRY(label, fn, reach)                                                \
    FT_OT_EMIT_##reach(extern "C" __device__ void __direct_callable__##label(void* args) { \
        gpu::dOtInvoke(&gpu::FT_OT_STRIP fn, args);                                      \
    })
#define FT_OT_STRIP(...) __VA_ARGS__
FT_OT_DC_LIST(FT_OT_DC_ENTRY)
#undef FT_OT_DC_ENTRY
#undef FT_OT_STRIP

#if FT_OT_IN_PART(FT_OT_REACH_NONE)   // the base module's: the rest of the programs
// What a pipeline's shader binding table puts where a callable stands whose module it does not link (a render that
// cannot reach it): never called, the callable's dispatcher trapping first on the launch's reach (DOtCommon::reach).
extern "C" __device__ void __direct_callable__unreached(void*) { __trap(); }

#if FT_OT_FAMILY == FT_OT_FAMILY_GATHER
// The photon map's gather (kGather): the same samples as the CUDA kernel's thread g of G, the launch's index of its
// width.
extern "C" __global__ void __raygen__gather() {
    const gpu::DOtMapGatherArgs& p = params.m;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    gpu::gaSamples(sc, *p.pm, *p.pmC, p.bm, *p.cam, p.film, p.hits, p.idxBase, p.idxEnd, p.chunkSpp, p.sppTotal,
                   p.sampleBase, p.resX, p.diffraction, p.fgRays, p.seedBase, (long long)optixGetLaunchIndex().x,
                   (long long)optixGetLaunchDimensions().x);
}
// Mode S's pass (kSppmVisiblePoint, kSppmGather): the same pixels as the CUDA kernels' thread g of G, the launch's
// index of its width. The state's pointers are copied out of the launch parameters, whose address is none to hand
// on.
extern "C" __global__ void __raygen__sppmVisible() {
    const gpu::DOtSppmArgs& p = params.s;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    const gpu::DSppmState st = p.st;
    gpu::sppmVisibleSamples(sc, *p.cam, st, p.resX, p.resY, p.maxBounce, p.seedBase, p.passIdx, p.perPixel,
                            (long long)optixGetLaunchIndex().x, (long long)optixGetLaunchDimensions().x);
}
extern "C" __global__ void __raygen__sppmGather() {
    const gpu::DOtSppmArgs& p = params.s;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();
    const gpu::DSppmState st = p.st;
    gpu::sppmGatherSamples(sc, *p.pm, st, p.resX, p.resY, p.alpha, p.seedBase, p.passIdx,
                           (long long)optixGetLaunchIndex().x, (long long)optixGetLaunchDimensions().x);
}
#elif FT_OT_FAMILY == FT_OT_FAMILY_FORWARD
// The photon trace (kTrace): the same photons as the CUDA kernel's thread g of G, the launch's index of its width.
// Its camera set is its own copy, a moving camera's posed copies offset to the launch index's (dCamSetSlot): what
// reads them is handed the slot, not the index.
extern "C" __global__ void __raygen__forward() {
    const gpu::DOtForwardLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a photon sets one
    const long long g = (long long)optixGetLaunchIndex().x;
    const gpu::DCamSet* cs = p.cs;   // in device memory; a moving camera's set copied here, offset to its slot
    gpu::DCamSet own;
    if (cs->camStride > 0) {
        own = *cs;
        const size_t slot = (size_t)own.camStride * (size_t)g;
        own.cams += slot;
        own.poseOut += slot;
        gpu::dSeedPhotonCameras(own);   // this index's own copies, posed per photon (as kTrace's)
        cs = &own;
    }
    gpu::fwSamples(sc, *cs, p.energy, p.N, p.diffraction, p.seedBase, p.maxBounce, p.camMode, p.heroC,
                   p.perPhotonSeed, p.photonBase, g, (long long)optixGetLaunchDimensions().x);
}
#elif FT_OT_FAMILY == FT_OT_FAMILY_BDPT
// Modes D and J (kBdptT, its instantiation the launch's: `hero`, `deep`, `merge`, `strat`): the same samples as the
// CUDA kernel's thread g of G, the launch's index of its width. Mode J's maps and queues are in device memory.
extern "C" __global__ void __raygen__bdpt() {
    const gpu::DOtBdptLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    const long long g = (long long)optixGetLaunchIndex().x, G = (long long)optixGetLaunchDimensions().x;
    const gpu::DBeamMap& bm = *p.bm;
    const gpu::DSurfMap& sm = *p.sm;
    const gpu::DWfQueue& wq = *p.wq;
    const gpu::DSurfQueue& sq = *p.sq;
#define FT_OT_BDPT_RUN(NS, MAXD, MERGE, STRAT)                                                                    \
    gpu::bdSamples<NS, MAXD, MERGE, STRAT>(sc, *p.cam, p.camFilm, p.splatFilm, p.chunkSpp, p.sppTotal,           \
                                           p.sampleBase, p.resX, p.maxDepth, p.diffraction, p.seedBase, p.heroC, \
                                           bm, sm, wq, p.idxBegin, p.idxEnd, sq, g, G)
    if (p.merge) {
        if (p.deep) {
            if (p.strat) FT_OT_BDPT_RUN(0, BDPT_DEEPDEPTH, true, true);
            else FT_OT_BDPT_RUN(0, BDPT_DEEPDEPTH, true, false);
        } else {
            if (p.strat) FT_OT_BDPT_RUN(0, BDPT_MAXDEPTH, true, true);
            else FT_OT_BDPT_RUN(0, BDPT_MAXDEPTH, true, false);
        }
    } else if (p.hero) {
        if (p.deep) FT_OT_BDPT_RUN(BDPT_NSEC, BDPT_DEEPDEPTH, false, false);
        else FT_OT_BDPT_RUN(BDPT_NSEC, BDPT_MAXDEPTH, false, false);
    } else {
        if (p.deep) FT_OT_BDPT_RUN(0, BDPT_DEEPDEPTH, false, false);
        else FT_OT_BDPT_RUN(0, BDPT_MAXDEPTH, false, false);
    }
#undef FT_OT_BDPT_RUN
}
// Mode J's surface light pass (kJSurfLightT, its depth the launch's `deep`): the same subpaths as the CUDA kernel's
// thread g of G, the launch's index of its width. Its output's pointers are copied out of the launch parameters,
// whose address is none to hand on.
extern "C" __global__ void __raygen__jsLight() {
    const gpu::DOtBdptLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    const long long g = (long long)optixGetLaunchIndex().x, G = (long long)optixGetLaunchDimensions().x;
    const gpu::DJSurfOut out = p.jsOut;
    if (p.deep)
        gpu::jsLightSamples<BDPT_DEEPDEPTH>(sc, *p.cam, p.diffraction, p.maxDepth, p.nPaths, p.seedBase, out, g, G);
    else
        gpu::jsLightSamples<BDPT_MAXDEPTH>(sc, *p.cam, p.diffraction, p.maxDepth, p.nPaths, p.seedBase, out, g, G);
}
#elif FT_OT_FAMILY == FT_OT_FAMILY_VCM
// Mode U's light pass (kVcmLightT, its instantiation the launch's: `secStride` > 0 the hero bundle's) and camera
// pass (kVcmCameraT): the same subpaths and pixels as the CUDA kernels' thread g of G, the launch's index of its
// width. What they read through the launch is copied out of it, whose address is none to hand on.
extern "C" __global__ void __raygen__vcmLight() {
    const gpu::DOtVcmLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();   // this launch index's time: the launch's (passU) until a path sets one
    const long long g = (long long)optixGetLaunchIndex().x, G = (long long)optixGetLaunchDimensions().x;
    const gpu::DVcmCtx ctx = p.ctx;
    if (p.secStride > 0)
        gpu::vcmLightSamples<BDPT_NSEC>(sc, *p.cam, p.diffraction, ctx, p.lvSlab, p.lvSec, p.secStride, p.heroC,
                                        p.lvCount, p.splat, p.lamBuf, p.invLamBuf, p.resX, p.resY, p.vcmCap,
                                        p.nPaths, p.seedBase, p.passIdx, p.lvHs, g, G);
    else
        gpu::vcmLightSamples<0>(sc, *p.cam, p.diffraction, ctx, p.lvSlab, nullptr, 0, 1, p.lvCount, p.splat,
                                p.lamBuf, p.invLamBuf, p.resX, p.resY, p.vcmCap, p.nPaths, p.seedBase, p.passIdx,
                                p.lvHs, g, G);
}
extern "C" __global__ void __raygen__vcmCamera() {
    const gpu::DOtVcmLaunch& p = params;
    const gpu::DScene& sc = gpu::otScene();
    D_MOTION_CLEAR();
    const long long g = (long long)optixGetLaunchIndex().x, G = (long long)optixGetLaunchDimensions().x;
    const gpu::DVcmCtx ctx = p.ctx;
    const gpu::DVcmGrid grid = p.grid;
    const gpu::DVcmMergeQueue mq = p.mq;
    if (p.secStride > 0)
        gpu::vcmCameraSamples<BDPT_NSEC>(sc, *p.cam, p.diffraction, ctx, grid, p.lvSec, p.secStride, p.heroC,
                                         p.pathBegin, p.pathEnd, p.splat, p.accum, p.lamBuf, p.invLamBuf,
                                         p.resX, p.resY, p.nPaths, p.seedBase, p.passIdx, mq, p.pixBegin,
                                         p.pixEnd, p.lvHs, g, G);
    else
        gpu::vcmCameraSamples<0>(sc, *p.cam, p.diffraction, ctx, grid, nullptr, 0, 1, p.pathBegin, p.pathEnd,
                                 p.splat, p.accum, p.lamBuf, p.invLamBuf, p.resX, p.resY, p.nPaths, p.seedBase,
                                 p.passIdx, mq, p.pixBegin, p.pixEnd, p.lvHs, g, G);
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

#if FT_OT_CROSSINGS
namespace {
// Face kind `fk` a counting query crossed, counted in its payload (dOtTraceFaceKinds), up to 255 a kind.
__device__ __forceinline__ void otCountFace(int fk) {
    if (fk < 4) {
        const unsigned c = optixGetPayload_3();
        if (((c >> (8 * fk)) & 0xFFu) != 0xFFu) optixSetPayload_3(c + (1u << (8 * fk)));
    } else {
        optixSetPayload_4(optixGetPayload_4() + 1u);
    }
}
// A crossing query's triangle (any-hit, kOtCrossing): its record made as a closest query's would be
// (dOtTriRecord: where the path's time has it, for a query at that time), a face light passes ignored, and under a
// count every face counted and none accepted.
__device__ __forceinline__ void otTriangleCrossing(const gpu::DScene& sc, unsigned flags) {
    gpu::DHit h;
    h.valid = false;
    h.matId = 0;
    h.sensorId = -1;
    h.emitter = -1;
    const float3 d = optixGetWorldRayDirection();
    const float2 bc = optixGetTriangleBarycentrics();
    gpu::dOtTriRecord(sc, optixGetPrimitiveIndex(), optixGetInstanceId(), bc.x, bc.y, optixGetRayTmax(),
                      gpu::DVec3{(gpu::Real)d.x, (gpu::Real)d.y, (gpu::Real)d.z}, flags, h);
    const int fk = gpu::dFaceKind(sc, h);
    if (flags & gpu::kOtCountFaces) {
        if (fk >= 0) otCountFace(fk);
        optixIgnoreIntersection();
    }
    if (fk < 0) optixIgnoreIntersection();   // light passes it
}
}  // namespace
#endif

#if FT_OT_PASS_STRAIGHT
namespace {
// A camera leg's query (kOtPassStraight) met a face whose material `m` light passes straight on: it notes it and
// passes it (the caller's: optixIgnoreIntersection, or no report). False for any other material.
__device__ __forceinline__ bool otPassedStraight(const gpu::DScene& sc, int matId) {
    if (!gpu::dPassesStraight(sc.mats[matId])) return false;
    optixSetPayload_0(optixGetPayload_0() | gpu::kOtMetStraight);
    return true;
}
// That query's triangle (any-hit): the scene's own (instance 0) or an instance's, by the material it shows.
__device__ __forceinline__ void otTrianglePassStraight(const gpu::DScene& sc) {
    const unsigned prim = optixGetPrimitiveIndex(), inst = optixGetInstanceId();
    int matId;
    if (inst == 0) {
        matId = sc.tris[prim].matId;
    } else {
        const gpu::DInstance& in = sc.instances[inst - 1];
        matId = in.matOverride >= 0 ? in.matOverride : sc.blasTris[sc.blas[in.blasId].triOff + (int)prim].matId;
    }
    if (otPassedStraight(sc, matId)) optixIgnoreIntersection();
}
// The material of custom primitive `prim` of kind `kind` (its build input's numbering): an any-hit query's record
// does not hold it (an isosurface's and a curve's tests leave it unset for one).
__device__ __forceinline__ int otCustomMat(const gpu::DScene& sc, unsigned kind, unsigned prim) {
    return kind == gpu::kOtSphere     ? sc.sph[prim].matId
           : kind == gpu::kOtImplicit ? sc.implicits[prim].matId
                                      : sc.curveSegs[prim].matId;
}
}  // namespace
#endif

// The custom primitives' test (spheres, isosurfaces, curves): the CUDA walk's own (dOtIntersectCustom), against the
// closest hit yet, the query's state from the payload (dOtTraceClosest). The hit's kind is the primitive's (with
// kOtSoftHit for a soft fibre a transmittance query crossed); a closest query's isosurface record is kept for the
// walk (dOtSlot), which a closer hit replaces. A mover is not here for a query at the path's time
// (__intersection__mover meets it).
extern "C" __global__ void __intersection__custom() {
    const gpu::DScene& sc = gpu::otScene();
    const unsigned kind = gpu::dOtKindOfInput(sc, optixGetSbtGASIndex());
    if (!gpu::dOtStillHere(sc, kind, optixGetPrimitiveIndex(), optixGetPayload_0())) return;
#if FT_OT_CROSSINGS
    if ((optixGetPayload_0() & gpu::kOtCrossing) && kind == gpu::kOtCurve) return;   // the footprint sees no curve
#endif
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
#if FT_OT_CROSSINGS
    if (q.flags & gpu::kOtCrossing) {   // the footprint walk's: a face light passes unseen, a count's counted
        const int fk = gpu::dFaceKind(sc, q.h);
        if (fk < 0) return;
        if (q.flags & gpu::kOtCountFaces) {
            optixReportIntersection(q.h.t, kind | gpu::kOtFaceHit | ((unsigned)fk << gpu::kOtFaceShift));
            return;
        }
    }
#endif
#if FT_OT_PASS_STRAIGHT
    if ((q.flags & gpu::kOtPassStraight) && otPassedStraight(sc, otCustomMat(sc, kind, optixGetPrimitiveIndex())))
        return;   // a camera leg passes it
#endif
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
#if FT_OT_CROSSINGS
    if (q.flags & gpu::kOtCrossing) {
        // The footprint walk's (dForEachCrossing's movers): each crossing the mover's own -- a moving instance's
        // every triangle on its own -- light-passing faces and curves unseen; a count's reported for the any-hit
        // program to count, the nearest of the rest kept for a closest query.
        const bool count = (q.flags & gpu::kOtCountFaces) != 0;
        const gpu::Real tmin = optixGetRayTmin();
        gpu::DMotionNow mc((double)gpu::dMotionU());
        const int iBase = sc.nTris + sc.nSph + sc.nImplicits + sc.nCurveSegs;
        bool found = false;
        gpu::DHit best = q.h;   // h.t the closest yet (OtQuery)
        auto take = [&](const gpu::DHit& h, gpu::Real& tm) {
            const int fk = gpu::dFaceKind(sc, h);
            if (fk < 0) return;
            if (count) {
                optixReportIntersection(h.t, gpu::kOtMover | gpu::kOtFaceHit | ((unsigned)fk << gpu::kOtFaceShift));
            } else if (h.t < best.t) {
                best = h;
                tm = h.t;
                found = true;
            }
        };
        gpu::Real tm = q.h.t;
        if (g < sc.nTris) {
            gpu::DHit h = gpu::dHitUpTo(tm);
            if (gpu::dIntersectTriNow(sc, gpu::makeTriShear(q.rd), q.ro, q.rd, g, tmin, h, mc, false)) take(h, tm);
        } else if (g >= iBase) {
            const int set = sc.mo.instMotion[g - iBase];
            const gpu::DInstance& inst = sc.instances[g - iBase];
            gpu::DVec3 lro, lrd;
            gpu::dInstanceLocalRay(sc, inst, set, mc, q.ro, q.rd, lro, lrd);
            gpu::dInstanceCrossings(sc, inst, lro, lrd, tmin, tm, set, mc, take);
        } else if (g < sc.nTris + sc.nSph + sc.nImplicits) {
            gpu::DHit h = gpu::dHitUpTo(tm);
            if (gpu::dIntersectOtherNow(sc, q.ro, q.rd, g, tmin, (gpu::Real)0, h, mc, false)) take(h, tm);
        }   // a curve: unseen
        if (found && optixReportIntersection(best.t, gpu::kOtMover)) {
            gpu::DOtSlot& slot = gpu::dOtSlot();
            slot.hit = best;
            slot.bounds = -1;
        }
        return;
    }
#endif
    if (q.flags & gpu::kOtSoftFibers) {
        bool crossed;
        double pass;
        if (gpu::dOtSoftMover(sc, g, q.ro, q.rd, optixGetRayTmin(), q.curveTmin, q.h, crossed, pass)) {
            if (crossed) otReportSoftFibre(q.h.t, gpu::kOtMover, pass);
            return;
        }
    }
#if FT_OT_PASS_STRAIGHT
    if (q.flags & gpu::kOtPassStraight) {
        // A camera leg through the faces light passes straight on, at the path's time. A mover of one material is
        // its own test's: passed and noted where light passes it straight on, a block otherwise. A moving
        // instance holds many: each crossing of its own (dInstanceCrossings), a block at the nearest that does not
        // pass light so, the rest noted.
        const int iBase = sc.nTris + sc.nSph + sc.nImplicits + sc.nCurveSegs;
        if (g >= iBase) {
            gpu::DMotionNow mc((double)gpu::dMotionU());
            const int set = sc.mo.instMotion[g - iBase];
            const gpu::DInstance& inst = sc.instances[g - iBase];
            gpu::DVec3 lro, lrd;
            gpu::dInstanceLocalRay(sc, inst, set, mc, q.ro, q.rd, lro, lrd);
            gpu::Real tm = q.h.t;
            bool block = false;
            auto take = [&](const gpu::DHit& h, gpu::Real& t) {
                if (otPassedStraight(sc, h.matId)) return;
                block = true;
                t = h.t;   // the nearest that blocks
            };
            gpu::dInstanceCrossings(sc, inst, lro, lrd, optixGetRayTmin(), tm, set, mc, take);
            if (block) optixReportIntersection(tm, gpu::kOtMover);
            return;
        }
        int bounds = -1;
        if (!gpu::dOtIntersectMover(sc, g, q.ro, q.rd, optixGetRayTmin(), q.flags, q.curveTmin, q.skipSph, q.h,
                                    bounds))
            return;
        if (otPassedStraight(sc, gpu::dPrimMat(sc, g))) return;
        optixReportIntersection(q.h.t, gpu::kOtMover);
        return;
    }
#endif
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
#if FT_OT_CROSSINGS
    if (optixGetHitKind() & gpu::kOtFaceHit) {   // a counting query's face (the intersection programs')
        otCountFace((int)((optixGetHitKind() >> gpu::kOtFaceShift) & 7u));
        optixIgnoreIntersection();
    }
#endif
    if (!(optixGetHitKind() & gpu::kOtSoftHit)) return;
    double T = __hiloint2double((int)optixGetPayload_4(), (int)optixGetPayload_3());
    T *= __hiloint2double((int)optixGetAttribute_1(), (int)optixGetAttribute_0());
    optixSetPayload_3((unsigned)__double2loint(T));
    optixSetPayload_4((unsigned)__double2hiint(T));
    if (T > 1e-4) optixIgnoreIntersection();
}

// A filtered triangle's hit (the scene's own triangles a camera ray passes by; Accel::build gives them this
// record, wherever it places them): not there for a camera ray (kOtCamHide) if its material hides from the camera
// -- there for any other ray, which it shadows and shows itself to. Instanced triangles are not hidden, as in the
// CUDA walk.
extern "C" __global__ void __anyhit__triFilter() {
    const gpu::DScene& sc = gpu::otScene();
    const unsigned flags = optixGetPayload_0();
    const unsigned prim = optixGetPrimitiveIndex();   // the scene's own triangle (instance 0), numbered as it is
    if ((flags & gpu::kOtCamHide) && sc.mats[sc.tris[prim].matId].hideCamera != 0) optixIgnoreIntersection();
#if FT_OT_CROSSINGS
    if (flags & gpu::kOtCrossing) otTriangleCrossing(sc, flags);
#endif
#if FT_OT_PASS_STRAIGHT
    if (flags & gpu::kOtPassStraight) otTrianglePassStraight(sc);
#endif
}

#if FT_OT_CROSSINGS || FT_OT_PASS_STRAIGHT
// The scene's other triangles' and the instances' any-hit program: a crossing query's and a camera leg's through
// the faces light passes straight on, the queries that enforce it there (their geometry keeps it off).
extern "C" __global__ void __anyhit__filter() {
    const unsigned flags = optixGetPayload_0();
#if FT_OT_CROSSINGS
    if (flags & gpu::kOtCrossing) otTriangleCrossing(gpu::otScene(), flags);
#endif
#if FT_OT_PASS_STRAIGHT
    if (flags & gpu::kOtPassStraight) otTrianglePassStraight(gpu::otScene());
#endif
}
#endif

// With FTRACE_RTCORES_DEBUG=2 or more the pipeline raises OptiX's exceptions (a stack overflow, a trace too deep),
// and this reports them -- at 3, OptiX's validation mode, its own codes besides; otherwise none is raised and this
// never runs.
extern "C" __global__ void __exception__report() {
    printf("[rtcores] OptiX exception %d at launch index %u\n", optixGetExceptionCode(), optixGetLaunchIndex().x);
}
#endif   // the base module's programs
