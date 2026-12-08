// Ray traversal by OptiX, on an RTX card's RT cores (GPU-RT-CORES in known-issues.md).
//
// The GPU renderer's CUDA kernels walk their own BVH (render_cuda_dev.cuh's closestHit and the walks
// beside it), which leaves the RT cores idle. Accel builds a scene's acceleration structures for OptiX
// -- one geometry AS over Scene::tris, one per Blas, and an instance AS over those with each
// MeshInstance's transform -- which the OptiX render build traces mode R through (optix_render.h).
// Tracer traces rays through them with a program of its own, for `-rtbench` (optix_bench.cpp), which
// times OptiX against the CUDA walk on the same rays.
//
// What they trace is what OptiX meets without a program of ours: triangles, holding still.
// supports() says whether a scene is all that.
//
// Built only with OptiX's headers (HAVE_OPTIX), as the denoiser is. OptiX itself is the display
// driver's, R590 or later for OptiX 9.1's ABI.
#pragma once

#include <cstddef>
#include <string>

#include "optix_trace_shared.h"

struct Scene;

namespace optixtrace {

// Whether OptiX traces `scene` as it stands: its primitives triangles (its own and its instances') -- and,
// with `customPrims` (a pipeline with the render build's intersection program), spheres, isosurfaces and
// curves -- none of them moving. False, with every reason it does not in `why`, otherwise.
bool supports(const Scene& scene, std::string& why, bool customPrims = false);

// `why` given another reason: appended, after a semicolon where it holds one already.
void addReason(std::string& why, const char* reason);

// A scene's acceleration structures, built on the current CUDA device with context `ctx` (the one whose
// pipelines will trace them). A hit names its triangle by its index in its set: instance id 0 for
// Scene::tris, k + 1 for instance k's asset's (Blas::tris). The triangles are narrowed to float as the
// device scene's are (render_cuda.cu, buildUploadScene), so OptiX and the CUDA walks test the same vertices.
class Accel {
public:
    Accel();
    ~Accel();
    Accel(const Accel&) = delete;
    Accel& operator=(const Accel&) = delete;

    // Build `scene`'s, in place of any built before. False, with the reason in `err`, if it does not
    // support() the scene or a build fails; the handle is then 0.
    bool build(OptixDeviceContext ctx, const Scene& scene, std::string& err, bool customPrims = false);
    // What the rays enter, or 0 before a build has succeeded.
    OptixTraversableHandle handle() const;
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
