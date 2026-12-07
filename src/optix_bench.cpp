// -rtbench: see optix_bench.h.
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_bench.h"

#include "camera.h"
#include "optix_trace.h"
#include "parallel.h"
#include "render_cuda.h"
#include "scene.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// A uniform draw in [0, 1) keyed by `k` (splitmix64's finaliser): each ray depends on its pixel alone.
double u01(uint64_t k) {
    k += 0x9E3779B97F4A7C15ull;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
    k ^= k >> 31;
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

void put(std::vector<float4>& v, const Vec3& o, double tmin, const Vec3& d, double tmax) {
    v.push_back(make_float4((float)o.x, (float)o.y, (float)o.z, (float)tmin));
    v.push_back(make_float4((float)d.x, (float)d.y, (float)d.z, (float)tmax));
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t h = v.size() / 2;
    return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
}

struct RaySet {
    const char* name;
    bool anyHit;
    std::vector<float4> rays;   // two a ray (optixtrace::Params' layout)
};

// The material OptiX's hit lands on, as the device scene names it (instanceHitToWorld's override).
int optixMat(const Scene& scene, const optixtrace::Hit& h) {
    if (h.inst == 0) return scene.tris[h.prim].matId;
    const MeshInstance& mi = scene.instances[h.inst - 1];
    return mi.matOverride >= 0 ? mi.matOverride : scene.blasList[(size_t)mi.blasId].tris[h.prim].matId;
}

// Device memory for one set, freed with it.
struct SetBufs {
    float4* rays = nullptr;
    float* cudaT = nullptr;
    int* cudaMat = nullptr;
    optixtrace::Hit* optix = nullptr;
    ~SetBufs() { cudaFree(rays); cudaFree(cudaT); cudaFree(cudaMat); cudaFree(optix); }
};

}  // namespace

int rtBenchReport(const Scene& scene, const Camera& cam, int W, int H, int reps) {
    std::string why;
    if (!optixtrace::supports(scene, why)) {
        std::fprintf(stderr, "[rtbench] OptiX does not trace this scene: %s\n", why.c_str());
        return 2;
    }
    if (scene.bvh.nodes.empty() || W <= 0 || H <= 0) {
        std::fprintf(stderr, "[rtbench] nothing to trace\n");
        return 2;
    }
    reps = std::max(reps, 1);

    // --- the rays, from the CPU's own trace of the camera's --------------------------------
    const size_t np = (size_t)W * (size_t)H;
    std::vector<Ray> eye(np);
    std::vector<Hit> first(np);
    for (int py = 0; py < H; ++py)
        for (int px = 0; px < W; ++px) eye[(size_t)py * W + px] = cam.genRay(px, py, 0.5, 0.5);
    ft::parallelForAll(np, 256, [&](size_t i) { first[i] = scene.closestHit(eye[i], 0.0); });
    const Aabb box = scene.bvh.nodes[0].box;
    const double eps = 1e-5 * length(box.hi - box.lo);   // a secondary ray's tmin
    RaySet sets[3] = {{"camera", false, {}}, {"bounce", false, {}}, {"shadow", true, {}}};
    for (size_t i = 0; i < np; ++i) put(sets[0].rays, eye[i].o, 0.0, eye[i].d, 1e30);
    for (size_t i = 0; i < np; ++i) {
        const Hit& h = first[i];
        if (!h.valid) continue;
        // A cosine bounce about the side the camera sees.
        const Vec3 n = normalize(dot(h.ng, eye[i].d) < 0.0 ? h.ng : h.ng * -1.0);
        const Vec3 a = std::fabs(n.x) > 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 t = normalize(cross(a, n)), b = cross(n, t);
        const double phi = 2.0 * 3.141592653589793 * u01(4 * i + 1), r2 = u01(4 * i + 2), s = std::sqrt(r2);
        const Vec3 d = normalize(t * (std::cos(phi) * s) + b * (std::sin(phi) * s) + n * std::sqrt(1.0 - r2));
        put(sets[1].rays, h.p, eps, d, 1e30);
        // A shadow ray to a point drawn in the scene's box.
        const Vec3 q{box.lo.x + (box.hi.x - box.lo.x) * u01(4 * i + 3),
                     box.lo.y + (box.hi.y - box.lo.y) * u01(4 * i + 4),
                     box.lo.z + (box.hi.z - box.lo.z) * u01(4 * i + 5)};
        const Vec3 dq = q - h.p;
        const double L = length(dq);
        if (L > 10.0 * eps) put(sets[2].rays, h.p, eps, dq / L, L * (1.0 - 1e-4));
    }

    // --- both tracers on the device --------------------------------------------------------
    CudaSceneHold* held = cudaHoldScene(scene);
    if (!held) {
        std::fprintf(stderr, "[rtbench] no CUDA device\n");
        return 2;
    }
    struct Release { CudaSceneHold* h; ~Release() { cudaReleaseScene(h); } } release{held};
    optixtrace::Tracer tracer;
    std::string err;
    const auto b0 = std::chrono::steady_clock::now();
    if (!tracer.build(scene, err)) {
        std::fprintf(stderr, "[rtbench] OptiX: %s\n", err.c_str());
        return 2;
    }
    const double buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count();
    std::printf("[rtbench] scene: %zu triangles, %zu instances of %zu assets; camera %dx%d\n", scene.tris.size(),
                scene.instances.size(), scene.blasList.size(), W, H);
    std::printf("[rtbench] CUDA scene %.1f MB; OptiX acceleration structures %.1f MB, built in %.0f ms "
                "(the pipeline's compile with the first)\n",
                cudaSceneHoldBytes(held) / 1048576.0, tracer.accelBytes() / 1048576.0, buildMs);
    std::printf("[rtbench] %d paired repetitions after a warm-up; times are medians\n", reps);
    std::printf("[rtbench] %-7s %9s %10s %10s %9s %9s %8s  %s\n", "set", "rays", "CUDA ms", "OptiX ms", "CUDA Mr/s",
                "OptiX Mr/s", "speedup", "agreement");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[rtbench] cudaStreamCreate failed\n");
        return 2;
    }
    struct StreamGone { cudaStream_t s; ~StreamGone() { cudaStreamDestroy(s); } } streamGone{stream};
    cudaEvent_t ev[3];
    for (cudaEvent_t& e : ev) cudaEventCreate(&e);
    struct EventsGone { cudaEvent_t* e; ~EventsGone() { for (int k = 0; k < 3; ++k) cudaEventDestroy(e[k]); } } eventsGone{ev};

    for (RaySet& set : sets) {
        const unsigned n = (unsigned)(set.rays.size() / 2);
        if (n == 0) continue;
        SetBufs buf;
        if (cudaMalloc(&buf.rays, set.rays.size() * sizeof(float4)) != cudaSuccess ||
            cudaMalloc(&buf.cudaT, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&buf.cudaMat, n * sizeof(int)) != cudaSuccess ||
            cudaMalloc(&buf.optix, n * sizeof(optixtrace::Hit)) != cudaSuccess ||
            cudaMemcpy(buf.rays, set.rays.data(), set.rays.size() * sizeof(float4), cudaMemcpyHostToDevice) !=
                cudaSuccess) {
            std::fprintf(stderr, "[rtbench] %s: device memory\n", set.name);
            return 2;
        }
        auto runCuda = [&]() {
            return cudaTraceBench(held, reinterpret_cast<const float*>(buf.rays), (int)n, set.anyHit, buf.cudaT,
                                  buf.cudaMat, stream);
        };
        auto runOptix = [&]() { return tracer.trace(buf.rays, n, set.anyHit, buf.optix, stream, err); };
        if (!runCuda() || !runOptix() || cudaStreamSynchronize(stream) != cudaSuccess) {
            std::fprintf(stderr, "[rtbench] %s: a launch failed (%s)\n", set.name,
                         err.empty() ? cudaGetErrorString(cudaGetLastError()) : err.c_str());
            return 2;
        }
        std::vector<double> tc, to, ratio;
        for (int r = 0; r < reps; ++r) {
            const bool cudaFirst = (r % 2) == 0;
            cudaEventRecord(ev[0], stream);
            const bool ok1 = cudaFirst ? runCuda() : runOptix();
            cudaEventRecord(ev[1], stream);
            const bool ok2 = cudaFirst ? runOptix() : runCuda();
            cudaEventRecord(ev[2], stream);
            if (!ok1 || !ok2 || cudaEventSynchronize(ev[2]) != cudaSuccess) {
                std::fprintf(stderr, "[rtbench] %s: a launch failed\n", set.name);
                return 2;
            }
            float m1 = 0.0f, m2 = 0.0f;
            cudaEventElapsedTime(&m1, ev[0], ev[1]);
            cudaEventElapsedTime(&m2, ev[1], ev[2]);
            const double c = cudaFirst ? m1 : m2, o = cudaFirst ? m2 : m1;
            tc.push_back(c);
            to.push_back(o);
            ratio.push_back(c / std::max(o, 1e-6));
        }

        // What each found, from the last repetition.
        std::vector<float> ct(n);
        std::vector<int> cm(n);
        std::vector<optixtrace::Hit> oh(n);
        cudaMemcpy(ct.data(), buf.cudaT, n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(cm.data(), buf.cudaMat, n * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(oh.data(), buf.optix, n * sizeof(optixtrace::Hit), cudaMemcpyDeviceToHost);
        size_t same = 0, onlyCuda = 0, onlyOptix = 0, tDiff = 0, matDiff = 0, hitsC = 0, hitsO = 0;
        for (unsigned i = 0; i < n; ++i) {
            const bool hc = ct[i] >= 0.0f, ho = oh[i].t >= 0.0f;
            hitsC += hc;
            hitsO += ho;
            if (hc != ho) { (hc ? onlyCuda : onlyOptix)++; continue; }
            if (!hc || set.anyHit) { ++same; continue; }
            if (std::fabs(ct[i] - oh[i].t) > 1e-4f * std::max(1.0f, ct[i])) { ++tDiff; continue; }
            if (cm[i] != optixMat(scene, oh[i])) { ++matDiff; continue; }
            ++same;
        }
        const double mc = median(tc), mo = median(to);
        std::printf("[rtbench] %-7s %9u %10.3f %10.3f %9.0f %10.0f %7.2fx  %.4f%% same", set.name, n, mc, mo,
                    n / (mc * 1e3), n / (mo * 1e3), median(ratio), 100.0 * same / n);
        std::printf(" (hit %.1f%% / %.1f%%; only CUDA %zu, only OptiX %zu", 100.0 * hitsC / n, 100.0 * hitsO / n,
                    onlyCuda, onlyOptix);
        if (!set.anyHit) std::printf(", t differs %zu, material %zu", tDiff, matDiff);
        std::printf(")\n");
    }
    std::fflush(stdout);
    return 0;
}
