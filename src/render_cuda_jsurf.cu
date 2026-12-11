// kJSurfLightT, mode J's surface light pass, in a translation unit of its own: compiled under
// -maxrregcount at its launch bounds (CMakeLists.txt), as render_cuda_bdpt.cu is kBdptT's
// (render_cuda_dev.cuh says why). render_cuda.cu launches it. Its work is render_cuda_bdpt.cuh's
// (jsLightSamples, jsLightPath), which the OptiX build traces on the RT cores too.
#define FT_FAMILY_TU 1
#include "render_cuda_dev.cuh"
#include "render_cuda_bdpt.cuh"

namespace gpu {

template <int MAXD>
__global__ void __launch_bounds__(128, 4)
kJSurfLightT(const __grid_constant__ DScene sc, const __grid_constant__ DCamera cam, int diffraction, int maxDepth,
             long long nPaths, unsigned long long seedBase, DJSurfOut out) {
    D_MOTION_CLEAR();   // this thread's time: the launch's (passU) until a path sets one
    jsLightSamples<MAXD>(sc, cam, diffraction, maxDepth, nPaths, seedBase, out,
                         (long long)blockIdx.x * blockDim.x + threadIdx.x, (long long)gridDim.x * blockDim.x);
}

// Both depth variants render_cuda.cu launches (its declaration there): it holds no definition, so
// its launches link against these.
template __global__ void kJSurfLightT<BDPT_MAXDEPTH>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, int, int, long long, unsigned long long, DJSurfOut);
template __global__ void kJSurfLightT<BDPT_DEEPDEPTH>(
    const __grid_constant__ DScene, const __grid_constant__ DCamera, int, int, long long, unsigned long long, DJSurfOut);

}  // namespace gpu
