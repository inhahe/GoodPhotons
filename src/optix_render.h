// The OptiX render build's host side (GPU-RT-CORES in known-issues.md): modes R and D, the photon passes and the
// gathers on the RT cores.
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

#include "optix_reach.h"   // the reach bits' values (FT_OT_REACH_*)

#include <cstddef>
#include <string>

struct Scene;

namespace optixrender {

// Whether the OptiX render build renders `scene`: OptiX traces it whole (optixtrace::supports), and it reads
// `cavity` nowhere no walk makes the hit (a glowing primitive's emission, a soft fibre's opacity). False, with every
// reason in `why`.
bool supports(const Scene& scene, std::string& why);

// The traversable of `scene` as it is now (its address, Scene::generation and Scene::buildCount), built on
// the current device on first asking and kept until another scene's is asked for, or 0 with the reason in
// `err`. Loads the render build first. `forMotion`: for the programs for motion (a Prepared's variant 1,
// motionPrograms), which may enter the motion transforms a query with a time meets -- any other program's holds
// none (optixtrace::Accel::handle); both are the one build's. `serial`, where given: which build it is, counted
// over the process -- a handle a route kept is that build's only while the serial is the same (a rebuild may reuse
// its address).
unsigned long long traversable(const Scene& scene, bool forMotion, std::string& err,
                               unsigned long long* serial = nullptr);

// The movers' global primitive numbers in device memory, as the traversable last built places them
// (optixtrace::Accel::movers; DOtCommon::movers): null, with `n` 0, where none is -- a scene that holds still, one
// whose every moving primitive OptiX's motion carries, or a moving scene before a route asked for the programs for
// motion (traversable's `forMotion`), which alone meet the movers.
const int* movers(unsigned& n);

// FTRACE_RTCORES_DEBUG's level (optix_render.cpp says what each adds): 0 where it is unset, empty or 0, 1 for a word
// that is not a number; and whether it is above 0 -- the one reading every [rtcores] diagnostic asks.
int debugLevel();
bool debugging();

// The families of programs (optix_render_dc.h's FT_OT_FAMILY_*, which optix_render.cpp asserts they are): the
// backward walk's (mode R: __raygen__backward, launched with a gpu::DOtLaunch), the forward trace's (a photon
// pass: __raygen__forward, with a gpu::DOtForwardLaunch), the gathers' (mode M's camera side,
// __raygen__gather, and mode S's, __raygen__sppmVisible and __raygen__sppmGather, with a gpu::DOtGatherLaunch),
// BDPT's (modes D and J: __raygen__bdpt, and mode J's surface light pass, __raygen__jsLight, each with a
// gpu::DOtBdptLaunch) and VCM's (mode U's light and camera passes, __raygen__vcmLight and __raygen__vcmCamera,
// each with a gpu::DOtVcmLaunch).
enum Family : int { kBackward = 0, kForward = 1, kMapGather = 2, kBdpt = 3, kVcm = 4, kNumFamilies = 5 };

// What a render may reach that the pipeline's stack holds only for a render that can (a mask; prepare's
// `reach`): optix_render_dc.h's FT_OT_REACH_*, as the device's gpu::kOtReach* are; kReachMotion is the host's alone:
// it picks the programs for motion (prepare), whose time is live.
enum : unsigned {
    kReachSplit = FT_OT_REACH_SPLIT,       // the split loops: it splits at dispersion and carries a hero bundle
    kReachHair = FT_OT_REACH_HAIR,         // the hair code: a material is hair (on a curve or not)
    kReachMotion = 4u,                     // the programs for motion: something moves, at its paths' times (reachOf)
    kReachCameras = FT_OT_REACH_CAMERAS,   // the camera splats: a forward pass with a camera (modes A, B and C)
    kReachDeep = FT_OT_REACH_DEEP,         // BDPT's deep vertex stacks: a depth past the default stack's
    kReachMerge = FT_OT_REACH_MERGE,       // BDPT's merges: mode J's samples
    kReachCavity = FT_OT_REACH_CAVITY,     // the `cavity` probe: a material reads it
    kReachGrin = FT_OT_REACH_GRIN,         // the gradient-index march: a medium bends rays
    kReachGi = FT_OT_REACH_GI,             // mode W's gathers and their rays' walks (the backward route's to add)
};
static_assert((kReachMotion & (FT_OT_REACH_SPLIT | FT_OT_REACH_HAIR | FT_OT_REACH_CAMERAS | FT_OT_REACH_DEEP |
                               FT_OT_REACH_MERGE | FT_OT_REACH_CAVITY | FT_OT_REACH_GRIN | FT_OT_REACH_GI)) == 0,
              "the programs for motion's bit is the host's alone");

// The reach of a render of `scene`: kReachHair where it holds a hair material, kReachSplit where `split`,
// kReachCavity where a material reads `cavity`, kReachGrin where a medium bends rays (GRIN), and kReachMotion where
// something in it moves and its paths carry a time (`timed`: a camera that sees motion, a pass at a time) -- a
// moving scene rendered at its instant needs nothing of the programs for motion.
unsigned reachOf(const Scene& scene, bool split, bool timed);

// Whether prepare() picks the programs for motion for a render that reaches `reach`: it holds kReachMotion, or
// FTRACE_RTCORES_MOTION asks for them whatever it reaches.
bool motionPrograms(unsigned reach);

// A family's programs as prepare() readied them for a render: which programs (the family, and the variant:
// those for motion or not) and what their stack holds. launch() takes it, so a render's launches run what it
// prepared, whatever another prepare() (another render's, a VRAM preflight's route) did since.
struct Prepared {
    int family = -1;        // optixrender::Family; -1: none prepared
    int variant = -1;       // 1: the programs for motion; 0: those that hold the time still
    unsigned reach = 0;     // what the stack holds (DOtCommon::reach)
    unsigned parts = 0;     // the family's modules its pipeline links (a mask: the base, and those `reach` holds)
    size_t stackBytes = 0;  // the stack a thread OptiX is set to: the heaviest chain of frames `reach` allows
    // What a launch reserves a thread, for every thread the card holds: the stack, and beside it the module's largest
    // frame and a little more (kStackBaseMargin), which the driver reserves whatever the stack.
    size_t reserveBytes = 0;
};

// Load family `family`'s programs and make their pipeline for launch parameters of `paramsBytes` bytes (its
// launch struct's), once a process: the driver compiles them the first time a build uses them (minutes; it
// caches them) -- those for motion where `reach` holds kReachMotion, the others otherwise, each set loaded on
// first use; in a family split by reach (optix_render_dc.h, FT_OT_FAMILY_SPLITS) only the modules `reach` holds,
// each when a render first reaches it, and a pipeline for each set of them. Then size its stack for what a render
// reaches (`reach`, reachOf's): the direct calls a render cannot make are left out of its deepest chain. The
// programs in `out`. False, with why in `err` and `out` none, if it cannot -- a failed load kept, and returned
// again.
bool prepare(Family family, size_t paramsBytes, unsigned reach, Prepared& out, std::string& err);

// What family `family`'s programs reserve a thread as prepare() last readied them (Prepared::reserveBytes; 0 where
// that failed or none was): what the VRAM preflight weighs for a route that asked just before.
size_t reserveBytesPerThread(Family family);

// What the context's local memory holds a thread at least, by this process's account (render_cuda.cu
// cudaLocalReservedBytes): the larger of the CUDA runtime's stack limit and the most any launch reserved since the
// limit last changed (Prepared::reserveBytes) less kStackBaseMargin, the most that figure overstates it by. OptiX
// keeps its programs' reservation out of the limit (holdStack); a change of the limit -- a CUDA kernel's launch
// raising it to its own need, a hold -- remakes the memory at the limit's size.
size_t heldBytesPerThread();

// Whether a launch since the CUDA runtime's stack limit last changed reserved exactly `reserveBytes` a thread
// (Prepared::reserveBytes): a route at that reservation finds it held whole, where heldBytesPerThread is a bound.
bool reservationHeld(size_t reserveBytes);

// Queue raygen `raygen` (its name, e.g. "__raygen__backward") of programs `p` over `width` launch indices on
// the default stream, with launch parameters `params` (`bytes` of them, the family's launch struct), their
// stack set to `p`'s first where another prepare() moved it. False, with why in `err`.
bool launch(const Prepared& p, const char* raygen, const void* params, size_t bytes, unsigned width,
            std::string& err);

// Before the first launch of programs `p` between whose launches CUDA kernels run (mode B's photon passes, whose
// connections kSphConnect makes after each): the CUDA runtime's stack limit (cudaLimitStackSize) raised to the
// programs' stack, where it is below. OptiX takes its reservation from the context's local memory without the limit,
// which a CUDA kernel's launch then raises to its own need, remaking that memory -- the whole card's reservation, and
// the programs' next launch makes theirs again. Held first, neither is remade. The stack, not the whole reservation
// (Prepared::reserveBytes): a CUDA kernel reserves its own frame beyond the limit, so holding the whole would make
// each kernel between the launches reserve more. Programs that launch alone are not held: it costs their first
// launch a second reservation. False, with why, where the runtime refuses.
bool holdStack(const Prepared& p, std::string& err);

// Everything released: the acceleration structures, the pipeline and the OptiX context. Run before the
// CUDA context is torn down (cudaGracefulShutdown); a no-op when nothing was loaded.
void shutdown();

}  // namespace optixrender
