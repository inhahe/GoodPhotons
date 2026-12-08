// The OptiX render build's host side (GPU-RT-CORES in known-issues.md): mode R and the photon passes on the RT
// cores.
//
// optix_render_dev.cu is the renderer's device code compiled a second time, as OptiX programs whose walks
// trace through a scene's acceleration structures (optixtrace::Accel) on the RT cores -- a module a family of
// programs (Family). This loads them (each once a process, when a render first wants it: the driver compiles
// the embedded OptiX-IR, which its disk cache keeps across runs), keeps the acceleration structures of the
// scene last rendered, and launches their raygens with the launch parameters render_cuda.cu fills (a
// gpu::DOtLaunch or gpu::DOtForwardLaunch, opaque here). No OptiX header reaches the including file.
//
// Built only with OptiX's headers (HAVE_OPTIX).
#pragma once

#include <cstddef>
#include <string>

struct Scene;

namespace optixrender {

// Whether the OptiX render build renders `scene`: OptiX traces it whole (optixtrace::supports), and it needs
// nothing the build compiles out (`cavity`, GRIN). False, with every reason in `why`.
bool supports(const Scene& scene, std::string& why);

// The traversable of `scene` as it is now (its address, Scene::generation and Scene::buildCount), built on
// the current device on first asking and kept until another scene's is asked for, or 0 with the reason in
// `err`. Loads the render build first.
unsigned long long traversable(const Scene& scene, std::string& err);

// The movers' global primitive numbers in device memory, as the traversable last built places them
// (optixtrace::Accel::movers; DOtCommon::movers): null, with `n` 0, for a scene that holds still.
const int* movers(unsigned& n);

// The families of programs (optix_render_dc.h's FT_OT_FAMILY_*, which optix_render.cpp asserts they are): the
// backward walk's (mode R: __raygen__backward, launched with a gpu::DOtLaunch) and the forward trace's (a photon
// pass: __raygen__forward, with a gpu::DOtForwardLaunch).
enum Family : int { kBackward = 0, kForward = 1 };

// What a render may reach that the pipeline's stack holds only for a render that can (a mask; prepare's
// `reach`). The device's twins are gpu::kOtReachSplit, kOtReachHair and kOtReachCameras (render_cuda.cu asserts
// they agree); kReachMotion is the host's alone: it picks the programs for motion (prepare), whose time is live.
enum : unsigned {
    kReachSplit = 1u,    // the split loops: it splits at dispersion and carries a hero bundle (-herosplit)
    kReachHair = 2u,     // the hair code: a material is hair (on a curve or not)
    kReachMotion = 4u,   // the programs for motion: something moves, at its paths' times (reachOf)
    kReachCameras = 8u,  // the camera splats: a forward pass with a camera (none takes the RT cores yet)
};

// The reach of a render of `scene`: kReachHair where it holds a hair material, kReachSplit where `split`, and
// kReachMotion where something in it moves and its paths carry a time (`timed`: a camera that sees motion, a pass
// at a time) -- a moving scene rendered at its instant needs nothing of the programs for motion.
unsigned reachOf(const Scene& scene, bool split, bool timed);

// Load family `family`'s programs and make their pipeline for launch parameters of `paramsBytes` bytes (its
// launch struct's), once a process: the driver compiles them the first time a build uses them (minutes; it
// caches them) -- those for motion where `reach` holds kReachMotion, the others otherwise, each set loaded on
// first use. Then size its stack for what a render reaches (`reach`, reachOf's): the direct calls a render
// cannot make are left out of its deepest chain. These are the family's programs launch() runs, until the
// family is prepared again. False, with why in `err`, if it cannot -- a failed load kept, and returned again --
// and then the family has none prepared (stackBytesPerThread 0, launch refused).
bool prepare(Family family, size_t paramsBytes, unsigned reach, std::string& err);

// The stack family `family`'s pipeline reserves a thread (its deepest chain of direct calls' frames, as
// prepare() last sized it), which OptiX reserves for every thread the card holds: what the VRAM preflight
// weighs. 0 where the family has no programs prepared.
size_t stackBytesPerThread(Family family);

// The reach prepare() last sized family `family`'s stack for (DOtCommon::reach).
unsigned sizedFor(Family family);

// Queue raygen `raygen` (its name, e.g. "__raygen__backward") of the family that holds it over `width` launch
// indices on the default stream, with launch parameters `params` (`bytes` of them, the family's launch struct).
// Needs that family prepared. False, with why in `err`.
bool launch(const char* raygen, const void* params, size_t bytes, unsigned width, std::string& err);

// Everything released: the acceleration structures, the pipeline and the OptiX context. Run before the
// CUDA context is torn down (cudaGracefulShutdown); a no-op when nothing was loaded.
void shutdown();

}  // namespace optixrender
