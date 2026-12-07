// -rtbench: see optix_bench.h.
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_bench.h"

#include "camera.h"
#include "optix_trace.h"
#include "optix_util.h"
#include "parallel.h"
#include "render_cuda.h"
#include "scene.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using optixcore::DevBuf;

// cudaTraceBenchFill reads OptiX's hits as DevTraceHit.
static_assert(sizeof(DevTraceHit) == sizeof(optixtrace::Hit) &&
                  offsetof(DevTraceHit, t) == offsetof(optixtrace::Hit, t) &&
                  offsetof(DevTraceHit, prim) == offsetof(optixtrace::Hit, prim) &&
                  offsetof(DevTraceHit, inst) == offsetof(optixtrace::Hit, inst) &&
                  offsetof(DevTraceHit, b1) == offsetof(optixtrace::Hit, b1) &&
                  offsetof(DevTraceHit, b2) == offsetof(optixtrace::Hit, b2),
              "DevTraceHit and optixtrace::Hit must share a layout");

namespace {

// A uniform draw in [0, 1) keyed by `k` (splitmix64's finaliser). A pixel's draws take keys 8i + 1 ..
// 8i + 5, so no two pixels share one.
double u01(uint64_t k) {
    k += 0x9E3779B97F4A7C15ull;
    k = (k ^ (k >> 30)) * 0xBF58476D1CE4E5B9ull;
    k = (k ^ (k >> 27)) * 0x94D049BB133111EBull;
    k ^= k >> 31;
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

// Ray slot i of `v` (two float4 a ray: origin and tmin, direction and tmax).
void put(std::vector<float4>& v, size_t i, const Vec3& o, double tmin, const Vec3& d, double tmax) {
    v[2 * i] = make_float4((float)o.x, (float)o.y, (float)o.z, (float)tmin);
    v[2 * i + 1] = make_float4((float)d.x, (float)d.y, (float)d.z, (float)tmax);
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
    std::vector<float4> rays;   // two a ray, as put() lays them
};

// Launches timed together, so one launch's share of the host's submission is small.
constexpr int kLaunches = 10;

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
    // Each pixel's slot in every set; the bounce and shadow sets keep those of pixels whose camera ray
    // met a surface (a shadow ray too short to test is left out).
    const size_t np = (size_t)W * (size_t)H;
    const Aabb box = scene.bvh.nodes[0].box;
    const double eps = 1e-5 * length(box.hi - box.lo);   // a secondary ray's tmin
    std::vector<float4> eyeRays(2 * np), bounceRays(2 * np), shadowRays(2 * np);
    std::vector<unsigned char> hasBounce(np, 0), hasShadow(np, 0);
    ft::parallelForAll(np, 256, [&](size_t i) {
        const Ray r = cam.genRay((int)(i % (size_t)W), (int)(i / (size_t)W), 0.5, 0.5);
        put(eyeRays, i, r.o, 0.0, r.d, 1e30);
        const Hit h = scene.closestHit(r, 0.0);
        if (!h.valid) return;
        // A cosine bounce about the side the camera sees.
        const Vec3 n = normalize(dot(h.ng, r.d) < 0.0 ? h.ng : h.ng * -1.0);
        const Vec3 a = std::fabs(n.x) > 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 t = normalize(cross(a, n)), b = cross(n, t);
        const uint64_t k = 8 * (uint64_t)i;
        const double phi = 2.0 * 3.141592653589793 * u01(k + 1), r2 = u01(k + 2), s = std::sqrt(r2);
        const Vec3 d = normalize(t * (std::cos(phi) * s) + b * (std::sin(phi) * s) + n * std::sqrt(1.0 - r2));
        put(bounceRays, i, h.p, eps, d, 1e30);
        hasBounce[i] = 1;
        // A shadow ray to a point drawn in the scene's box.
        const Vec3 q{box.lo.x + (box.hi.x - box.lo.x) * u01(k + 3), box.lo.y + (box.hi.y - box.lo.y) * u01(k + 4),
                     box.lo.z + (box.hi.z - box.lo.z) * u01(k + 5)};
        const Vec3 dq = q - h.p;
        const double L = length(dq);
        if (L <= 10.0 * eps) return;
        put(shadowRays, i, h.p, eps, dq / L, L * (1.0 - 1e-4));
        hasShadow[i] = 1;
    });
    RaySet sets[3] = {{"camera", false, std::move(eyeRays)}, {"bounce", false, {}}, {"shadow", true, {}}};
    for (size_t i = 0; i < np; ++i) {
        if (hasBounce[i]) sets[1].rays.insert(sets[1].rays.end(), &bounceRays[2 * i], &bounceRays[2 * i] + 2);
        if (hasShadow[i]) sets[2].rays.insert(sets[2].rays.end(), &shadowRays[2 * i], &shadowRays[2 * i] + 2);
    }
    bounceRays = std::vector<float4>();
    shadowRays = std::vector<float4>();

    // --- both tracers on the device --------------------------------------------------------
    CudaSceneHold* held = cudaHoldScene(scene);
    if (!held) {
        std::fprintf(stderr, "[rtbench] the scene could not be held on the device: no CUDA device, or "
                             "FTRACE_NOHOLD is set\n");
        return 2;
    }
    struct Release { CudaSceneHold* h; ~Release() { cudaReleaseScene(h); } } release{held};
    optixtrace::Tracer tracer;
    std::string err;
    const auto c0 = std::chrono::steady_clock::now();
    if (!tracer.build(scene, err)) {
        std::fprintf(stderr, "[rtbench] OptiX: %s\n", err.c_str());
        return 2;
    }
    const double buildMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    std::printf("[rtbench] scene: %zu triangles, %zu instances of %zu assets; camera %dx%d\n", scene.tris.size(),
                scene.instances.size(), scene.blasList.size(), W, H);
    std::printf("[rtbench] CUDA scene %.1f MB; OptiX acceleration structures %.1f MB, built in %.0f ms "
                "(with the pipeline's compile, the first time)\n",
                cudaSceneHoldBytes(held) / 1048576.0, tracer.accelBytes() / 1048576.0, buildMs);
    std::printf("[rtbench] %d repetitions of %d launches an arm, the arms' order rotating, after a warm-up; "
                "times are a launch's, medians\n",
                reps, kLaunches);
    std::printf("[rtbench]   CUDA: the renderer's walk (closestHit with its hit record; occludedGeometry). "
                "OptiX: traversal alone. +fill: OptiX, then the hit record from its hit.\n");
    std::printf("[rtbench] %-7s %8s %9s %9s %9s %10s %10s  %s\n", "set", "rays", "CUDA ms", "OptiX ms", "+fill ms",
                "traversal", "with fill", "agreement");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "[rtbench] cudaStreamCreate failed\n");
        return 2;
    }
    struct StreamGone { cudaStream_t s; ~StreamGone() { cudaStreamDestroy(s); } } streamGone{stream};
    cudaEvent_t ev[2];
    for (cudaEvent_t& e : ev) cudaEventCreate(&e);
    struct EventsGone { cudaEvent_t* e; ~EventsGone() { cudaEventDestroy(e[0]); cudaEventDestroy(e[1]); } } eventsGone{ev};

    for (RaySet& set : sets) {
        const unsigned n = (unsigned)(set.rays.size() / 2);
        if (n == 0) continue;
        DevBuf rays, cudaT, cudaMat, optix, fillT, fillMat;
        if (!rays.upload(set.rays.data(), set.rays.size() * sizeof(float4), err) ||
            !cudaT.alloc(n * sizeof(float), err) || !cudaMat.alloc(n * sizeof(int), err) ||
            !optix.alloc(n * sizeof(optixtrace::Hit), err) || !fillT.alloc(n * sizeof(float), err) ||
            !fillMat.alloc(n * sizeof(int), err)) {
            std::fprintf(stderr, "[rtbench] %s: %s\n", set.name, err.c_str());
            return 2;
        }
        // Each arm queues one launch (two for +fill) and returns null, or why it could not.
        const char* fail = nullptr;
        auto runCuda = [&]() -> const char* {
            return cudaTraceBench(held, rays.as<float>(), (int)n, set.anyHit, cudaT.as<float>(), cudaMat.as<int>(),
                                  stream);
        };
        auto runOptix = [&]() -> const char* {
            return tracer.trace(rays.as<float4>(), n, set.anyHit, optix.as<optixtrace::Hit>(), stream, err)
                       ? nullptr
                       : err.c_str();
        };
        auto runFill = [&]() -> const char* {
            if (const char* e = runOptix()) return e;
            return cudaTraceBenchFill(held, rays.as<float>(), optix.as<DevTraceHit>(), (int)n, fillT.as<float>(),
                                      fillMat.as<int>(), stream);
        };
        std::vector<std::function<const char*()>> arms = {runCuda, runOptix};
        if (!set.anyHit) arms.push_back(runFill);
        const size_t na = arms.size();
        for (auto& arm : arms)
            if (!fail) fail = arm();
        if (!fail && cudaStreamSynchronize(stream) != cudaSuccess) fail = cudaGetErrorString(cudaGetLastError());
        // ms[a][r]: arm a's time a launch in repetition r.
        std::vector<std::vector<double>> ms(na);
        for (int r = 0; r < reps && !fail; ++r) {
            for (size_t j = 0; j < na && !fail; ++j) {
                const size_t a = (j + (size_t)r) % na;
                // An untimed launch first keeps the device busy while the timed ones are queued.
                fail = arms[a]();
                if (!fail) cudaEventRecord(ev[0], stream);
                for (int k = 0; k < kLaunches && !fail; ++k) fail = arms[a]();
                if (fail) break;
                cudaEventRecord(ev[1], stream);
                if (cudaEventSynchronize(ev[1]) != cudaSuccess) {
                    fail = cudaGetErrorString(cudaGetLastError());
                    break;
                }
                float t = 0.0f;
                cudaEventElapsedTime(&t, ev[0], ev[1]);
                ms[a].push_back((double)t / kLaunches);
            }
        }
        if (fail) {
            std::fprintf(stderr, "[rtbench] %s: a launch failed: %s\n", set.name, fail);
            return 2;
        }

        // What each found, from the last launches. A nearest hit is compared as its hit record, which
        // the fill makes from OptiX's; a shadow ray as blocked or clear.
        std::vector<float> ct(n), ot(n);
        std::vector<int> cm(n), om(n);
        cudaMemcpy(ct.data(), cudaT.as<void>(), n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(cm.data(), cudaMat.as<void>(), n * sizeof(int), cudaMemcpyDeviceToHost);
        if (set.anyHit) {
            std::vector<optixtrace::Hit> oh(n);
            cudaMemcpy(oh.data(), optix.as<void>(), n * sizeof(optixtrace::Hit), cudaMemcpyDeviceToHost);
            for (unsigned i = 0; i < n; ++i) ot[i] = oh[i].t;
        } else {
            cudaMemcpy(ot.data(), fillT.as<void>(), n * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(om.data(), fillMat.as<void>(), n * sizeof(int), cudaMemcpyDeviceToHost);
        }
        size_t same = 0, onlyCuda = 0, onlyOptix = 0, tDiff = 0, matDiff = 0, hitsC = 0, hitsO = 0;
        for (unsigned i = 0; i < n; ++i) {
            const bool hc = ct[i] >= 0.0f, ho = ot[i] >= 0.0f;
            hitsC += hc;
            hitsO += ho;
            if (hc != ho) { (hc ? onlyCuda : onlyOptix)++; continue; }
            if (!hc || set.anyHit) { ++same; continue; }
            if (std::fabs(ct[i] - ot[i]) > 1e-4f * std::max(1.0f, ct[i])) { ++tDiff; continue; }
            if (cm[i] != om[i]) { ++matDiff; continue; }
            ++same;
        }
        // Speedups as medians of each repetition's ratio, so a repetition's drift cancels.
        std::vector<double> rT, rF;
        for (int r = 0; r < reps; ++r) {
            rT.push_back(ms[0][(size_t)r] / std::max(ms[1][(size_t)r], 1e-9));
            if (na > 2) rF.push_back(ms[0][(size_t)r] / std::max(ms[2][(size_t)r], 1e-9));
        }
        char fillMs[32] = "-", withFill[32] = "-";
        if (na > 2) {
            std::snprintf(fillMs, sizeof fillMs, "%.3f", median(ms[2]));
            std::snprintf(withFill, sizeof withFill, "%.1fx", median(rF));
        }
        std::printf("[rtbench] %-7s %8u %9.3f %9.3f %9s %9.1fx %10s  %.4f%% same", set.name, n, median(ms[0]),
                    median(ms[1]), fillMs, median(rT), withFill, 100.0 * same / n);
        std::printf(" (hit %.1f%% / %.1f%%; only CUDA %zu, only OptiX %zu", 100.0 * hitsC / n, 100.0 * hitsO / n,
                    onlyCuda, onlyOptix);
        if (!set.anyHit) std::printf(", t differs %zu, material %zu", tDiff, matDiff);
        std::printf(")\n");
    }
    std::fflush(stdout);
    return 0;
}
