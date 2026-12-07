// The OptiX render build's host side (GPU-RT-CORES in known-issues.md): mode R on the RT cores.
//
// optix_render_dev.cu is the renderer's device code compiled a second time, as OptiX programs whose walks
// trace through a scene's acceleration structures (optixtrace::Accel) on the RT cores. This loads it (once
// a process: the driver compiles the embedded OptiX-IR, which its disk cache keeps across runs), keeps the
// acceleration structures of the scene last rendered, and launches its raygens with the launch parameters
// render_cuda.cu fills (a gpu::DOtLaunch, opaque here). No OptiX header reaches the including file.
//
// Built only with OptiX's headers (HAVE_OPTIX).
#pragma once

#include <cstddef>
#include <string>

struct Scene;

namespace optixrender {

// Whether the OptiX render build renders `scene`: OptiX traces it whole (optixtrace::supports), and it has
// nothing camera-hidden or light-passing, which only the CUDA walks tell apart. False, with why in `why`.
bool supports(const Scene& scene, std::string& why);

// The traversable of `scene` as it is now (its address, Scene::generation and Scene::buildCount), built on
// the current device on first asking and kept until another scene's is asked for, or 0 with the reason in
// `err`. Loads the render build first.
unsigned long long traversable(const Scene& scene, std::string& err);

// Load the render build and make its pipeline for launch parameters of `paramsBytes` bytes (a
// gpu::DOtLaunch), once a process: the driver compiles the programs the first time a build is used (seconds;
// it caches them). Then size its stack for a render that splits at dispersion (`heroSplit`, the scene's
// DScene::bkHeroSplit) or does not: one that does not never reaches the split loops, and its stack leaves
// their chains out. False, with why in `err`, if it cannot -- a failed load kept, and returned again.
bool prepare(size_t paramsBytes, bool heroSplit, std::string& err);

// The stack the pipeline reserves a thread (its deepest chain of direct calls' frames, as prepare() last
// sized it), which OptiX reserves for every thread the card holds: what the VRAM preflight weighs. 0 before
// prepare() succeeded.
size_t stackBytesPerThread();

// Whether prepare() last sized the stack for a render that splits at dispersion (DOtLaunch::splitSized).
bool sizedForSplit();

// Queue raygen `raygen` (its name, e.g. "__raygen__backward") over `width` launch indices on the default
// stream, with launch parameters `params` (`bytes` of them, a gpu::DOtLaunch). Needs prepare() first.
// False, with why in `err`.
bool launch(const char* raygen, const void* params, size_t bytes, unsigned width, std::string& err);

// Everything released: the acceleration structures, the pipeline and the OptiX context. Run before the
// CUDA context is torn down (cudaGracefulShutdown); a no-op when nothing was loaded.
void shutdown();

}  // namespace optixrender
