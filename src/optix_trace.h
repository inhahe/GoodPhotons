// Ray traversal by OptiX, on an RTX card's RT cores (GPU-RT-CORES in known-issues.md).
//
// The GPU renderer walks its own BVH in CUDA (render_cuda_dev.cuh's closestHit and the walks beside
// it), which leaves the RT cores idle. This builds the scene's acceleration structures for OptiX --
// one geometry AS over Scene::tris, one per Blas, and an instance AS over those with each
// MeshInstance's transform -- and traces rays through them. Today `-rtbench` uses it to time OptiX
// against the CUDA walk on the same rays (optix_bench.cpp); nothing renders through it yet.
//
// What it traces is what OptiX meets without a program of ours: triangles, holding still.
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

// Whether OptiX traces `scene` as it stands: its primitives all triangles (its own and its
// instances'), none of them moving. False, with the reason in `why`, otherwise.
bool supports(const Scene& scene, std::string& why);

class Tracer {
public:
    Tracer();
    ~Tracer();
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;

    // Build the pipeline (on first use) and `scene`'s acceleration structures on the current CUDA
    // device, in place of any built before. The triangles are narrowed to float as the device scene's
    // are (render_cuda.cu, buildUploadScene), so both trace the same vertices.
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
