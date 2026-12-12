// Ray traversal by OptiX, on an RTX card's RT cores (GPU-RT-CORES in known-issues.md).
//
// The GPU renderer's CUDA kernels walk their own BVH (render_cuda_dev.cuh's closestHit and the walks
// beside it), which leaves the RT cores idle. Accel builds a scene's acceleration structures for OptiX
// -- one geometry AS over Scene::tris, one per Blas, and an instance AS over those with each
// MeshInstance's transform -- which the OptiX render build traces mode R through (optix_render.h).
// Tracer traces rays through them with a program of its own, for `-rtbench` (optix_bench.cpp), which
// times OptiX against the CUDA walk on the same rays.
//
// What the tracer traces is what OptiX meets without a program of ours: triangles, holding still. The
// render build's programs add custom primitives, camera-hidden triangles and movers. supports() says
// whether a scene is what one or the other traces.
//
// Built only with OptiX's headers (HAVE_OPTIX), as the denoiser is. OptiX itself is the display
// driver's, R590 or later for OptiX 9.1's ABI.
#pragma once

#include <cstddef>
#include <string>

#include "optix_trace_shared.h"

struct Scene;

namespace optixtrace {

// Whether OptiX traces `scene` as it stands: its primitives triangles holding still (its own and its
// instances') -- and, for the render build (`renderBuild`: a pipeline with its programs, optix_render.cpp),
// spheres, isosurfaces and curves, moving or not. False, with every reason it does not in `why`, otherwise.
bool supports(const Scene& scene, std::string& why, bool renderBuild = false);

// The render build's hit records, as Accel::build places its geometry on them (`renderBuild`) and
// optix_render.cpp lays them out: the triangles'; the scene's own triangles' that a camera ray passes by (whose
// material hides from the camera: their any-hit program passes it); the custom primitives', one a kind there may
// be (spheres, isosurfaces, curve segments: the custom geometry's build inputs, those the scene has, in order);
// the movers' (a moving primitive OptiX's own motion does not carry, tested where a query's time has it). Any
// other pipeline has the triangles' record alone.
constexpr unsigned kHitTri = 0, kHitTriFiltered = 1, kHitCustom = 2, kHitCustomKinds = 3,
                   kHitMover = kHitCustom + kHitCustomKinds, kHitCount = kHitMover + 1;

// `why` given another reason: appended, after a semicolon where it holds one already.
void addReason(std::string& why, const char* reason);

// How a render build's timed part carries what moves (Accel::buildTimed). Of the motion sets that hold what a
// transform carries (triangles, a deforming mesh, an instance): those on OptiX's matrix motion transforms (`native`,
// the most keys one has, and `regridded` of them whose keys are not evenly spaced, their transform's keys a finer
// grid through them), those whose keys no even grid holds or that FTRACE_RTCORES_MOTION_SOFTWARE leaves to the
// movers (`software`), those whose poses flatten them, which OptiX cannot invert (`flattening`), and those past
// the scene's budget of keys (`budget`). The deforming triangles on motion
// geometry (`deformTris`). The movers by kind: triangles, instances, and the rest (spheres, isosurfaces, curve
// segments, which are movers always). `fellBack`: why OptiX's motion could not be built, everything that moves
// then a mover (empty where it was).
struct MotionCounts {
    int native = 0, mostKeys = 0, regridded = 0, software = 0, flattening = 0, budget = 0;
    int deformTris = 0;
    int moverTris = 0, moverInstances = 0, moverOthers = 0;
    std::string fellBack;
};
// The most even steps a motion set's transform is given (its keys one more): a set whose keys no even grid of so
// many holds is tested in software.
constexpr int kMaxMotionSteps = 4096;
// The deepest traversable graph the timed instance AS makes (Accel::buildTimed): itself, a set's motion transform,
// the set's own instance AS, a geometry AS. The programs that enter it size their stack for it (optix_render.cpp).
constexpr unsigned kMaxMotionGraphDepth = 4;

// A scene's acceleration structures, built on the current CUDA device with context `ctx` (the one whose
// pipelines will trace them). A hit names its triangle by its index in its set: instance id 0 for
// Scene::tris, k + 1 for instance k's asset's (Blas::tris) -- wherever it is placed, at the instant or on a
// motion transform. The triangles are narrowed to float as the device scene's are (render_cuda.cu,
// buildUploadScene), so OptiX and the CUDA walks test the same vertices.
class Accel {
public:
    Accel();
    ~Accel();
    Accel(const Accel&) = delete;
    Accel& operator=(const Accel&) = delete;

    // Build `scene`'s, in place of any built before -- for the render build's pipeline (`renderBuild`), its
    // custom primitives too, and its geometry on that pipeline's hit records (kHitTri...): what a query without a
    // time meets, the scene at its frame's instant. False, with the reason in `err`, if it does not support() the
    // scene or a build fails; the handle is then 0.
    bool build(OptixDeviceContext ctx, const Scene& scene, std::string& err, bool renderBuild = false);
    // Build what a query with a time meets besides, where the scene moves (the render build's): OptiX's motion,
    // and the movers. Built once a build, on first asking -- a render at the instant asks for none of it -- and
    // handle() stands meanwhile. Where OptiX's motion cannot be built, everything that moves is a mover
    // (MotionCounts::fellBack). False, with the reason in `err`, if even that fails; asked again, the same.
    bool buildTimed(std::string& err);
    // What the rays enter, or 0 before a build has succeeded: for programs that may trace at a path's time
    // (`timed`: those for motion, optixrender's kMoving), what a query with a time meets too -- a graph of
    // motion transforms, up to kMaxMotionGraphDepth deep, which only programs compiled for motion blur may enter
    // (0 until buildTimed); for any other, an instance AS over geometry ASs alone.
    OptixTraversableHandle handle(bool timed = false) const;
    // What carries the scene's motion, as buildTimed last built it.
    const MotionCounts& motion() const;
    // The movers' global primitive numbers in device memory, a mover's index in the movers' geometry its
    // place here (buildTimed's; null, with `n` 0, for a scene that holds still or before buildTimed).
    const int* movers(unsigned& n) const;
    // Its device memory, compacted.
    size_t bytes() const;
    // The device memory freed, the handle 0.
    void release();

private:
    struct Impl;
    Impl* impl_;
};

class Tracer {
public:
    Tracer();
    ~Tracer();
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;

    // Build the pipeline (on first use) and `scene`'s acceleration structures on the current CUDA
    // device, in place of any built before.
    bool build(const Scene& scene, std::string& err);

    // Trace `n` rays laid out as Params says (device memory) into `out` (device memory), on
    // `stream` (a cudaStream_t; null for the default stream). Returns once the launch is queued.
    // The launch's parameters live in one device buffer, copied there only when they change; a
    // call on another stream than the last waits for that stream first.
    bool trace(const float4* rays, unsigned n, bool anyHit, Hit* out, void* stream, std::string& err);

    // The acceleration structures' device memory, compacted.
    size_t accelBytes() const;

private:
    struct Impl;
    Impl* impl_;
};

}  // namespace optixtrace
