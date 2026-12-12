// kBdptT, the BDPT megakernel of modes D and J, in a translation unit of its own: compiled under
// -maxrregcount at its launch bounds (CMakeLists.txt), so no helper it calls out of line can take
// more registers than they allow (render_cuda_dev.cuh says why). render_cuda.cu launches it. Its
// work is render_cuda_bdpt.cuh's (bdSamples, bdSample), which the OptiX build traces on the RT
// cores too.
#define FT_FAMILY_TU 1
#include "render_cuda_dev.cuh"
#include "render_cuda_bdpt.cuh"

namespace gpu {

// BDPT megakernel: one thread renders one (pixel,sample), grid-stride over all
// res*res*spp samples (bdSamples). t>=2 connections land on the sample's own pixel (camFilm);
// t==1 splats land on the projected raster pixel (splatFilm). Both are normalised by
// 1/spp on the host (bdpt.h renderBdpt convention).
// Chunked exactly like kBackward: renders `chunkSpp` samples-per-pixel starting at
// `sampleBase`, seeding on the sample's key (sampleKey: its absolute index times `nPix`, plus the
// pixel), so any chunking, and any resume, is bit-identical to a single pass.
// __launch_bounds__(128, 3): unconstrained the kernel compiles to 254 regs -> only 2
// blocks (256 threads) resident per SM. Capping at 3 blocks/SM (<=170 regs) trades a few
// extra spills for +50% latency hiding; the kernel is latency-bound on spilled/local
// state (8KB stack/thread), so occupancy wins.
//
// Templated on NS = the number of SECONDARY hero wavelength slots, so the scalar
// instantiation (kBdptT<0, MAXD>) allocates the per-vertex secondary-throughput arrays at one
// element and is bit-for-bit the original single-λ kernel: every hero loop it contains has
// an empty trip count, and every added reject is a max over one value. The hero
// instantiation (kBdptT<BDPT_NSEC, MAXD>) pays 2*MAXV*BDPT_NSEC doubles (~1.2 KB) of extra
// per-thread local state for the bundle.
//
// Also templated on MAXD = the per-thread vertex-stack depth bound. `eye`/`light` are
// thread-local arrays of ~100 B DVertex, so this is the one knob that sets the kernel's
// local-memory footprint: the MAXD = BDPT_MAXDEPTH instantiation is bit-for-bit the
// original kernel, and the MAXD = BDPT_DEEPDEPTH one is only instantiated — and only
// launched — when `-max-bounce N` asks for N > BDPT_MAXDEPTH. The connection double-loop
// (bdSample) is O(MAXD^2), so the deep variant is genuinely slower per sample; that, plus the
// local-memory cost, is why it is opt-in rather than the default.
//
// Templated on MERGE = mode J (UPBP). False is mode D and the kernel is bit-for-bit what it
// was: no DPathSeg array, no segSum arrays, mergeKappa == 0 (so every merge term inside
// dMisWeight vanishes) and no merge block. True adds the beam×ray half of the estimator.
// A template flag rather than a runtime one because the per-thread segment array is the
// kernel's largest single local allocation after the vertex stacks — mode D must not pay
// occupancy for storage it never writes. Mode J only ever instantiates NS == 0: the hero
// bundle is gated off for any scene with a participating medium, and mode J without one has
// nothing to merge.
template <int NS, int MAXD, bool MERGE, bool STRAT>
__global__ void __launch_bounds__(128, 3)
kBdptT(const __grid_constant__ DScene sc, const __grid_constant__ DCamera cam, double* camFilm, double* splatFilm,
                      long long totalSamples, long long chunkSpp, long long nPix,
                      long long sampleBase, int resX, int maxDepth,
                      int diffraction, unsigned long long seedBase, int heroC,
                      DBeamMap bm, DSurfMap sm, DWfQueue wq, long long idxBegin, long long idxEnd,
                      DSurfQueue sq) {
    (void)totalSamples;   // [idxBegin, idxEnd) is the wave the host is running: idxEnd <= totalSamples
    D_MOTION_CLEAR();     // this thread's time: the launch's (passU) until a path sets one
    bdSamples<NS, MAXD, MERGE, STRAT>(sc, cam, camFilm, splatFilm, chunkSpp, nPix, sampleBase, resX, maxDepth,
                                      diffraction, seedBase, heroC, bm, sm, wq, idxBegin, idxEnd, sq,
                                      (long long)blockIdx.x * blockDim.x + threadIdx.x,
                                      (long long)gridDim.x * blockDim.x);
}

// Every variant render_cuda.cu launches or asks the attributes of (its declaration there).
template __global__ void kBdptT<0, BDPT_MAXDEPTH, false, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<0, BDPT_DEEPDEPTH, false, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<0, BDPT_MAXDEPTH, true, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<0, BDPT_DEEPDEPTH, true, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<0, BDPT_MAXDEPTH, true, true>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<0, BDPT_DEEPDEPTH, true, true>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<BDPT_NSEC, BDPT_MAXDEPTH, false, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);
template __global__ void kBdptT<BDPT_NSEC, BDPT_DEEPDEPTH, false, false>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, double*, double*, long long, long long, long long, long long, int, int, int,
    unsigned long long, int, DBeamMap, DSurfMap, DWfQueue, long long, long long, DSurfQueue);

}  // namespace gpu
