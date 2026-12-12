// Ray traversal by OptiX: see optix_trace.h.
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_trace.h"

#include "optix_core.h"
#include "optix_util.h"
#include "scene.h"

#include <optix_stack_size.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <utility>
#include <vector>

// The device programs (optix_trace_dev.cu) as OptiX-IR, embedded by the build (cmake/embed_binary.cmake).
extern const unsigned char ftraceOptixTraceIr[];
extern const size_t ftraceOptixTraceIrSize;

namespace optixtrace {

using optixcore::check;
using optixcore::checkLog;
using optixcore::DevBuf;
using optixcore::SbtRecord;

namespace {

// A triangle's three vertices, narrowed to float as the device scene narrows them (buildUploadScene's
// bakeTri), so OptiX and the CUDA walk test the same triangle.
void pushTri(std::vector<float3>& v, const Tri& t) {
    v.push_back(make_float3((float)t.v0.x, (float)t.v0.y, (float)t.v0.z));
    v.push_back(make_float3((float)t.v1.x, (float)t.v1.y, (float)t.v1.z));
    v.push_back(make_float3((float)t.v2.x, (float)t.v2.y, (float)t.v2.z));
}

// Build a compacted acceleration structure from `input` into `out`; its handle in `handle`, which is
// meaningful only when it returns true. `motion`, where given, the keys of a motion geometry AS.
bool buildAccel(OptixDeviceContext ctx, const OptixBuildInput* inputs, unsigned nInputs, DevBuf& out,
                OptixTraversableHandle& handle, std::string& err, const OptixMotionOptions* motion = nullptr) {
    OptixAccelBuildOptions ao{};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
    if (motion) ao.motionOptions = *motion;
    OptixAccelBufferSizes sizes{};
    if (!check(optixAccelComputeMemoryUsage(ctx, &ao, inputs, nInputs, &sizes), "optixAccelComputeMemoryUsage", err))
        return false;
    DevBuf temp, full, compactedSize;
    if (!temp.alloc(sizes.tempSizeInBytes, err) || !full.alloc(sizes.outputSizeInBytes, err) ||
        !compactedSize.alloc(sizeof(uint64_t), err))
        return false;
    OptixAccelEmitDesc emit{};
    emit.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
    emit.result = compactedSize.p;
    OptixTraversableHandle h = 0;
    if (!check(optixAccelBuild(ctx, nullptr, &ao, inputs, nInputs, temp.p, temp.bytes, full.p, full.bytes, &h, &emit, 1),
               "optixAccelBuild", err))
        return false;
    uint64_t compact = 0;
    if (!check(cudaMemcpy(&compact, compactedSize.as<void>(), sizeof compact, cudaMemcpyDeviceToHost), "cudaMemcpy",
               err))
        return false;
    if (compact == 0 || compact >= full.bytes) {
        out = std::move(full);
        handle = h;
        return true;
    }
    DevBuf small;
    if (!small.alloc((size_t)compact, err) ||
        !check(optixAccelCompact(ctx, nullptr, h, small.p, small.bytes, &h), "optixAccelCompact", err) ||
        !check(cudaDeviceSynchronize(), "optixAccelCompact", err))
        return false;
    out = std::move(small);
    handle = h;
    return true;
}

// The most even steps all of a scene's motion sets' transforms are given, 48 bytes a key (a set past it, or past
// kMaxMotionSteps of its own, is tested in software, as a mover).
constexpr long long kMaxAllSteps = 1ll << 22;

// The fewest even steps N, up to `most`, of the motion interval [0, 1] at whose ends every key time of a motion
// set lies (`T`, its `n` keys' times, the first 0 and the last 1), or 0 where none does. Its motion is then the
// blend of its poses at the N + 1 even times j / N -- its keys among them, and between two of them it moves
// linearly, as between two of its keys (Scene::motionAt) -- which is what a matrix motion transform blends.
// The loader's keys (ftsl.h moveChildren) are its breaks, each stretch between cut evenly and then halved
// where the blend strays, so a grid holds them unless two breaks sit at times no small grid holds both of.
int evenSteps(const double* T, int n, int most) {
    if (n < 2 || std::fabs(T[0]) > 1e-12 || std::fabs(T[n - 1] - 1.0) > 1e-12) return 0;
    double gap = 1.0;
    for (int j = 0; j + 1 < n; ++j) gap = std::min(gap, T[j + 1] - T[j]);
    if (!(gap > 0.0)) return 0;
    // A step divides every gap, the least too: gap / m for a whole m, so N = m / gap.
    for (int m = 1; m / gap <= most + 0.5; ++m) {
        const double N = std::round(m / gap);
        if (N < (double)(n - 1)) continue;
        bool on = true;
        for (int j = 0; j < n && on; ++j) on = std::fabs(T[j] * N - std::round(T[j] * N)) <= 1e-6;
        if (on) return (int)N;
    }
    return 0;
}

}  // namespace

void addReason(std::string& why, const char* reason) {
    if (!why.empty()) why += "; ";
    why += reason;
}

bool supports(const Scene& scene, std::string& why, bool renderBuild) {
    why.clear();
    if (!renderBuild && !scene.spheres.empty()) addReason(why, "it holds spheres");
    if (!renderBuild && !scene.implicits.empty()) addReason(why, "it holds isosurfaces");
    if (!renderBuild && !scene.curveSegs.empty()) addReason(why, "it holds curves");
    if (!renderBuild && scene.hasMotion()) addReason(why, "something in it moves");
    const bool custom = renderBuild && !(scene.spheres.empty() && scene.implicits.empty() && scene.curveSegs.empty());
    if (scene.tris.empty() && scene.instances.empty() && !custom) addReason(why, "it holds nothing to trace");
    return why.empty();
}

// ---- Accel -------------------------------------------------------------------------------------------

struct Accel::Impl {
    // What traversal reads: the geometry ASs (the scene's own triangles, each Blas's, the custom primitives', the
    // movers', and the moving sets' and deforming triangles'), the sets' own instance ASs, the instances and the
    // motion transforms. The instance ASs the rays enter: `top` over what a query without a time may meet,
    // `topTimed` over that and what only a query with a time meets (0 until a build has succeeded; `top` where
    // nothing does).
    std::vector<DevBuf> held;
    DevBuf ias, iasTimed;
    OptixTraversableHandle top = 0, topTimed = 0;
    DevBuf movers;          // the movers' global primitive numbers (Accel::movers)
    unsigned nMovers = 0;
    MotionCounts motion;
};

Accel::Accel() : impl_(new Impl) {}
Accel::~Accel() { delete impl_; }
OptixTraversableHandle Accel::handle(bool timed) const { return timed ? impl_->topTimed : impl_->top; }
const MotionCounts& Accel::motion() const { return impl_->motion; }

const int* Accel::movers(unsigned& n) const {
    n = impl_->nMovers;
    return n ? (const int*)impl_->movers.p : nullptr;
}

size_t Accel::bytes() const {
    size_t b = impl_->ias.bytes + impl_->iasTimed.bytes;
    for (const DevBuf& g : impl_->held) b += g.bytes;
    return b;
}

void Accel::release() {
    impl_->top = impl_->topTimed = 0;
    impl_->held.clear();
    impl_->ias.release();
    impl_->iasTimed.release();
    impl_->movers.release();
    impl_->nMovers = 0;
    impl_->motion = MotionCounts{};
}

bool Accel::build(OptixDeviceContext ctx, const Scene& scene, std::string& err, bool renderBuild) {
    release();
    Impl& m = *impl_;
    std::string why;
    if (!supports(scene, why, renderBuild)) {
        err = "OptiX does not trace this scene: " + why;
        return false;
    }

    // A geometry AS of triangles: their corners at each of `verts.size()` keys spread evenly over the interval
    // (one: holding still; more: a motion GAS, OptiX blending the corners between keys as Scene::deformedCorners
    // does), the first numbered `primOffset` (optixGetPrimitiveIndex). A triangle whose corners are NaN is
    // inactive: OptiX never meets it, and it keeps its number. `filtered`, where given, a byte a triangle, says
    // which take the record of those a query may pass by (kHitTriFiltered, after kHitTri) -- whose any-hit
    // program runs, where the rest keep it off. Its handle, 0 where it holds no triangle.
    auto buildGas = [&](const std::vector<std::vector<float3>>& verts, const std::vector<unsigned char>* filtered,
                        unsigned primOffset, OptixTraversableHandle& handle) -> bool {
        handle = 0;
        const size_t nv = verts.empty() ? 0 : verts[0].size();
        if (nv == 0) return true;
        std::vector<DevBuf> vb(verts.size());
        std::vector<CUdeviceptr> vp(verts.size());
        for (size_t k = 0; k < verts.size(); ++k) {
            if (!vb[k].upload(verts[k].data(), nv * sizeof(float3), err)) return false;
            vp[k] = vb[k].p;
        }
        DevBuf sbtIndex;
        static_assert(kHitTriFiltered == kHitTri + 1, "a triangle set's records are kHitTri's and the next");
        // The render build's any-hit runs once a triangle a ray crosses: a crossing query (optix_render_dev.cu,
        // kOtCrossing) enforces it to count each face.
        const unsigned single = renderBuild ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL : 0u;
        const unsigned flags[2] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | single, OPTIX_GEOMETRY_FLAG_NONE | single};
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        in.triangleArray.vertexStrideInBytes = sizeof(float3);
        in.triangleArray.numVertices = (unsigned)nv;
        in.triangleArray.vertexBuffers = vp.data();
        in.triangleArray.flags = flags;
        in.triangleArray.numSbtRecords = 1;
        in.triangleArray.primitiveIndexOffset = primOffset;
        if (filtered) {
            if (!sbtIndex.upload(filtered->data(), filtered->size(), err)) return false;
            in.triangleArray.numSbtRecords = 2;
            in.triangleArray.sbtIndexOffsetBuffer = sbtIndex.p;
            in.triangleArray.sbtIndexOffsetSizeInBytes = 1;
            in.triangleArray.sbtIndexOffsetStrideInBytes = 1;
        }
        OptixMotionOptions mo{};
        mo.numKeys = (unsigned short)verts.size();
        mo.flags = OPTIX_MOTION_FLAG_NONE;
        mo.timeBegin = 0.0f;
        mo.timeEnd = 1.0f;
        DevBuf out;
        if (!buildAccel(ctx, &in, 1, out, handle, err, verts.size() > 1 ? &mo : nullptr)) return false;
        m.held.push_back(std::move(out));
        return true;
    };
    // An asset's triangles (Blas::tris), every one, holding still.
    auto buildBlas = [&](const std::vector<Tri>& tris, OptixTraversableHandle& handle) -> bool {
        std::vector<std::vector<float3>> v(1);
        v[0].reserve(tris.size() * 3);
        for (const Tri& t : tris) pushTri(v[0], t);
        return buildGas(v, nullptr, 0, handle);
    };
    // The scene's own triangles [lo, hi) that `keep` keeps, numbered as the scene numbers them, the rest
    // inactive (buildGas): where they stand at the instant (their own corners), or with `keys` > 1 at their
    // vertex keys (Tri::vkeys: deforming, each kept one with that many). The render build gives those whose
    // material hides from the camera the filtered record; `filters` says whether any does.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float3 none = make_float3(nan, nan, nan);
    auto hidden = [&](const Tri& t) {
        return renderBuild && t.matId >= 0 && (size_t)t.matId < scene.mats.size() &&
               scene.mats[(size_t)t.matId].hideCamera;
    };
    auto buildSceneTris = [&](size_t lo, size_t hi, const auto& keep, int keys, OptixTraversableHandle& handle,
                              bool& filters) -> bool {
        handle = 0;
        filters = false;
        std::vector<std::vector<float3>> v((size_t)std::max(keys, 1));
        for (std::vector<float3>& k : v) k.reserve((hi - lo) * 3);
        std::vector<unsigned char> filtered(scene.camHiddenAny && renderBuild ? hi - lo : 0, 0);
        bool any = false;
        for (size_t i = lo; i < hi; ++i) {
            const Tri& t = scene.tris[i];
            const bool in = keep(i);
            any = any || in;
            for (size_t k = 0; k < v.size(); ++k) {
                if (!in) {
                    for (int c = 0; c < 3; ++c) v[k].push_back(none);
                } else if (keys > 1) {
                    for (int c = 0; c < 3; ++c) {
                        const Vec3& p = scene.vertexKeys[(size_t)t.vkeys + k * 6 + (size_t)c];
                        v[k].push_back(make_float3((float)p.x, (float)p.y, (float)p.z));
                    }
                } else {
                    pushTri(v[k], t);
                }
            }
            if (in && !filtered.empty() && hidden(t)) {
                filtered[i - lo] = 1;
                filters = true;
            }
        }
        if (!any) return true;
        return buildGas(v, filters ? &filtered : nullptr, (unsigned)lo, handle);
    };

    // An instance of `h` placed by `toWorld`: `id` its OptixInstance::instanceId (optix_trace_shared.h's Hit::inst;
    // the scene's own triangles' 0 wherever they are placed), `mask` the queries that see it (kMaskStill unless it
    // moves; the render build's), any-hit off unless `anyHit` (its geometry's flags deciding).
    auto instance = [&](OptixTraversableHandle h, const Affine& toWorld, unsigned id, unsigned sbtOffset,
                        unsigned mask, bool anyHit) {
        OptixInstance oi{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) oi.transform[4 * r + c] = (float)toWorld.m[3 * r + c];
        }
        oi.transform[3] = (float)toWorld.t.x;
        oi.transform[7] = (float)toWorld.t.y;
        oi.transform[11] = (float)toWorld.t.z;
        oi.instanceId = id;
        oi.sbtOffset = sbtOffset;
        oi.visibilityMask = renderBuild ? mask : 255u;
        oi.flags = anyHit ? OPTIX_INSTANCE_FLAG_NONE : OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;
        oi.traversableHandle = h;
        return oi;
    };
    // What a query without a time may meet (both instance ASs), and what only one with a time meets (`timed`:
    // the movers' geometry, and the moving sets' and deforming triangles' on OptiX's motion).
    std::vector<OptixInstance> inst, timed;

    // The scene's own triangles that hold still (`renderBuild`: a moving or deforming one is the moving sets'
    // geometry's, below, and inactive here).
    const size_t nT = scene.tris.size();
    const bool moves = renderBuild && scene.hasMotion();
    auto triMoves = [&](size_t i) { return moves && (scene.tris[i].motion >= 0 || scene.tris[i].vkeys >= 0); };
    {
        OptixTraversableHandle world = 0;
        bool filters = false;
        if (!buildSceneTris(0, nT, [&](size_t i) { return !triMoves(i); }, 0, world, filters)) return false;
        if (world) inst.push_back(instance(world, Affine::identity(), 0, kHitTri, kMaskStill, filters));
    }
    std::vector<OptixTraversableHandle> blas(scene.blasList.size(), 0);
    for (size_t b = 0; b < scene.blasList.size(); ++b)
        if (!buildBlas(scene.blasList[b].tris, blas[b])) return false;
    auto blasOf = [&](const MeshInstance& mi) -> OptixTraversableHandle {
        return mi.blasId >= 0 && mi.blasId < (int)blas.size() ? blas[(size_t)mi.blasId] : 0;
    };
    for (size_t k = 0; k < scene.instances.size(); ++k) {
        const MeshInstance& mi = scene.instances[k];
        if (!blasOf(mi)) continue;
        inst.push_back(instance(blasOf(mi), mi.toWorld, (unsigned)k + 1, kHitTri,
                                mi.motion >= 0 ? kMaskInstant : kMaskStill, false));
    }
    // The custom primitives (`renderBuild`: the render build tests them in its intersection program): spheres,
    // isosurfaces, curve segments, a build input each in one geometry AS, in that order (the device's
    // dOtKindOfInput), each box the scene's tree boxes the primitive in (Scene::primBox), padded for the float
    // it is stored in. Placed on the custom records (kHitCustom, a build input each).
    // A box as OptiX takes it: in float, padded by a rounding of its coordinates' size so it still holds its
    // primitive.
    auto toOptix = [](const Aabb& b) {
        const double pad = 1e-6 * (std::fabs(b.lo.x) + std::fabs(b.lo.y) + std::fabs(b.lo.z) + std::fabs(b.hi.x) +
                                   std::fabs(b.hi.y) + std::fabs(b.hi.z)) + 1e-7;
        return OptixAabb{(float)(b.lo.x - pad), (float)(b.lo.y - pad), (float)(b.lo.z - pad),
                         (float)(b.hi.x + pad), (float)(b.hi.y + pad), (float)(b.hi.z + pad)};
    };
    if (renderBuild) {
        const size_t nS = scene.spheres.size(), nI = scene.implicits.size(), nC = scene.curveSegs.size();
        auto aabb = [&](size_t g) { return toOptix(scene.primBox(g)); };
        // Any-hit off, but for the curves: a shadow ray's transmittance multiplies a soft fibre's in there
        // (optix_render_dev.cu, __anyhit__softFibre), which must run once a segment the ray crosses. Once a
        // primitive everywhere, for a crossing query, which enforces it to count each face.
        std::vector<std::vector<OptixAabb>> boxes;
        std::vector<unsigned> flags;
        if (nS) {
            boxes.emplace_back();
            for (size_t i = 0; i < nS; ++i) boxes.back().push_back(aabb(nT + i));
            flags.push_back(OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);
        }
        if (nI) {
            boxes.emplace_back();
            for (size_t i = 0; i < nI; ++i) boxes.back().push_back(aabb(nT + nS + i));
            flags.push_back(OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);
        }
        if (nC) {
            boxes.emplace_back();
            boxes.back().reserve(nC);
            for (size_t i = 0; i < nC; ++i) boxes.back().push_back(aabb(nT + nS + nI + i));
            flags.push_back(OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL);
        }
        if (!boxes.empty()) {
            std::vector<DevBuf> bufs(boxes.size());
            std::vector<CUdeviceptr> ptrs(boxes.size());
            std::vector<OptixBuildInput> ins(boxes.size());
            for (size_t k = 0; k < boxes.size(); ++k) {
                if (!bufs[k].upload(boxes[k].data(), boxes[k].size() * sizeof(OptixAabb), err)) return false;
                ptrs[k] = bufs[k].p;
                OptixBuildInput& in = ins[k];
                in = OptixBuildInput{};
                in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
                in.customPrimitiveArray.aabbBuffers = &ptrs[k];
                in.customPrimitiveArray.numPrimitives = (unsigned)boxes[k].size();
                in.customPrimitiveArray.flags = &flags[k];
                in.customPrimitiveArray.numSbtRecords = 1;
            }
            OptixTraversableHandle h = 0;
            DevBuf out;
            if (!buildAccel(ctx, ins.data(), (unsigned)ins.size(), out, h, err)) return false;
            m.held.push_back(std::move(out));
            static_assert(kHitCustomKinds == 3, "a record for each kind of custom primitive there may be");
            // Any-hit as the geometry flags above decide.
            inst.push_back(instance(h, Affine::identity(), (unsigned)scene.instances.size() + 1, kHitCustom,
                                    kMaskStill, true));
        }
    }

    // What moves (`renderBuild`). A query without a time meets it where it stands at the instant: a moving set's
    // triangles in a geometry AS of the set's own, the deforming triangles in one of theirs, a moving instance
    // where it stands (above), each under kMaskInstant. A query with a time meets it where the path's time has
    // it, under kMaskTimed: a moving set (Scene::motionSets) by a matrix motion transform of evenSteps + 1 keys
    // -- its poses at even times, which the keys' blend passes through exactly -- over the set's triangles'
    // geometry AS (that same one), or where the set holds more, over an instance AS of its own of them all: its
    // deforming triangles' motion geometry ASs (a key count each), its moving instances placed where they stand
    // at the instant. Deforming triangles in no set: their motion geometry ASs alone. A hit on any is the
    // scene's triangle (instance 0, primitive numbers the scene's) or the instance's, and the record is made
    // where the path's time has it (render_cuda_dev.cuh, dOtTriRecord). What is left -- a moving sphere,
    // isosurface or curve, and a set whose keys no even grid of kMaxMotionSteps holds -- is a mover, below.
    // FTRACE_RTCORES_MOTION_SOFTWARE=1: everything that moves is a mover, as before OptiX's motion carried it --
    // to measure what that gains, and for check_rtcores to take the movers' path.
    const char* swEnv = std::getenv("FTRACE_RTCORES_MOTION_SOFTWARE");
    const bool software = swEnv && *swEnv && *swEnv != '0';
    std::vector<int> stepsOf(scene.motionSets.size(), 0);
    // Whether OptiX's motion carries motion set `set`'s primitives (-1: a deforming triangle's in no set).
    auto onMotion = [&](int set) { return set < 0 ? !software : stepsOf[(size_t)set] > 0; };
    if (moves) {
        const size_t nSets = scene.motionSets.size();
        // The span of the scene's triangles each part holds: a set's rigid ones, a (set, key count)'s deforming
        // ones (set -1: in none), and every deforming one's (their instant geometry).
        struct Span {
            size_t lo = SIZE_MAX, hi = 0;
            void add(size_t i) { lo = std::min(lo, i); hi = std::max(hi, i + 1); }
        };
        std::vector<Span> rigid(nSets);
        std::map<std::pair<int, int>, Span> deform;
        Span deformAll;
        // Whether a set holds what a transform would carry: triangles, rigid or deforming, or an instance.
        std::vector<bool> carries(nSets, false);
        for (size_t i = 0; i < nT; ++i) {
            const Tri& t = scene.tris[i];
            if (t.vkeys >= 0) {
                deform[{t.motion, t.vkeyCount}].add(i);
                deformAll.add(i);
                if (t.motion >= 0 && t.vkeyCount >= 2) carries[(size_t)t.motion] = true;
            } else if (t.motion >= 0) {
                rigid[(size_t)t.motion].add(i);
                carries[(size_t)t.motion] = true;
            }
        }
        for (const MeshInstance& mi : scene.instances)
            if (mi.motion >= 0 && blasOf(mi)) carries[(size_t)mi.motion] = true;
        long long allSteps = 0;
        for (size_t s = 0; s < nSets; ++s) {
            if (!carries[s]) continue;   // its spheres, isosurfaces and curves are movers whatever its keys
            const MotionKeys& mk = scene.motionSets[s];
            const int steps =
                software ? 0 : evenSteps(&scene.motionT[(size_t)mk.first], mk.keys, kMaxMotionSteps);
            if (steps > 0 && allSteps + steps <= kMaxAllSteps) {
                stepsOf[s] = steps;
                allSteps += steps;
                ++m.motion.native;
                m.motion.mostKeys = std::max(m.motion.mostKeys, steps + 1);
                if (steps + 1 != mk.keys) ++m.motion.regridded;
            } else {
                ++m.motion.software;
            }
        }
        // At the instant.
        std::vector<OptixTraversableHandle> rigidGas(nSets, 0);
        std::vector<bool> rigidFilters(nSets, false);
        for (size_t s = 0; s < nSets; ++s) {
            if (rigid[s].lo >= rigid[s].hi) continue;
            bool f = false;
            if (!buildSceneTris(rigid[s].lo, rigid[s].hi,
                                [&](size_t i) { return scene.tris[i].motion == (int)s && scene.tris[i].vkeys < 0; },
                                0, rigidGas[s], f))
                return false;
            rigidFilters[s] = f;
            if (rigidGas[s]) inst.push_back(instance(rigidGas[s], Affine::identity(), 0, kHitTri, kMaskInstant, f));
        }
        if (deformAll.lo < deformAll.hi) {
            OptixTraversableHandle h = 0;
            bool f = false;
            if (!buildSceneTris(deformAll.lo, deformAll.hi, [&](size_t i) { return scene.tris[i].vkeys >= 0; }, 0,
                                h, f))
                return false;
            if (h) inst.push_back(instance(h, Affine::identity(), 0, kHitTri, kMaskInstant, f));
        }
        // At the path's time: each (set, key count)'s deforming triangles on their keys, those of a set past
        // kMaxMotionSteps left to the movers.
        std::vector<std::vector<OptixInstance>> setParts(nSets);
        for (const auto& [key, span] : deform) {
            const int set = key.first, keys = key.second;
            if (keys < 2 || !onMotion(set)) continue;
            OptixTraversableHandle h = 0;
            bool f = false;
            if (!buildSceneTris(span.lo, span.hi,
                                [&](size_t i) {
                                    const Tri& t = scene.tris[i];
                                    return t.vkeys >= 0 && t.motion == set && t.vkeyCount == keys;
                                },
                                keys, h, f))
                return false;
            if (!h) continue;
            if (set < 0) timed.push_back(instance(h, Affine::identity(), 0, kHitTri, kMaskTimed, f));
            else setParts[(size_t)set].push_back(instance(h, Affine::identity(), 0, kHitTri, 255u, f));
        }
        for (size_t k = 0; k < scene.instances.size(); ++k) {
            const MeshInstance& mi = scene.instances[k];
            if (mi.motion >= 0 && blasOf(mi) && onMotion(mi.motion))
                setParts[(size_t)mi.motion].push_back(
                    instance(blasOf(mi), mi.toWorld, (unsigned)k + 1, kHitTri, 255u, false));
        }
        // Each set's transform, over its triangles' geometry AS where that is all it holds, else over an instance
        // AS of its parts; the transforms in one buffer, each at OptiX's alignment.
        struct Placed { size_t at; bool anyHit; };
        std::vector<Placed> placed;
        std::vector<unsigned char> xf;
        for (size_t s = 0; s < nSets; ++s) {
            const int steps = stepsOf[s];
            if (steps == 0) continue;
            OptixTraversableHandle child = 0;
            bool anyHit = true;   // an instance AS's own instances decide
            if (setParts[s].empty()) {
                child = rigidGas[s];
                anyHit = rigidFilters[s];
            } else {
                if (rigidGas[s])
                    setParts[s].push_back(instance(rigidGas[s], Affine::identity(), 0, kHitTri, 255u, rigidFilters[s]));
                DevBuf ib;
                if (!ib.upload(setParts[s].data(), setParts[s].size() * sizeof(OptixInstance), err)) return false;
                OptixBuildInput in{};
                in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
                in.instanceArray.instances = ib.p;
                in.instanceArray.numInstances = (unsigned)setParts[s].size();
                DevBuf out;
                if (!buildAccel(ctx, &in, 1, out, child, err)) return false;
                m.held.push_back(std::move(ib));
                m.held.push_back(std::move(out));
            }
            if (!child) continue;
            const size_t bytes = sizeof(OptixMatrixMotionTransform) + (size_t)(steps - 1) * 12 * sizeof(float);
            const size_t at = (xf.size() + OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1) & ~(OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1);
            xf.resize(at + bytes, 0);
            OptixMatrixMotionTransform* t = reinterpret_cast<OptixMatrixMotionTransform*>(xf.data() + at);
            t->child = child;
            t->motionOptions.numKeys = (unsigned short)(steps + 1);
            t->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;   // held at its first and last pose outside [0, 1]
            t->motionOptions.timeBegin = 0.0f;
            t->motionOptions.timeEnd = 1.0f;
            // The keys run on past the struct's two (optix_types.h).
            float* key = reinterpret_cast<float*>(xf.data() + at + offsetof(OptixMatrixMotionTransform, transform));
            for (int j = 0; j <= steps; ++j) {
                const Affine D = scene.motionAt((int)s, (double)j / (double)steps);
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) key[12 * j + 4 * r + c] = (float)D.m[3 * r + c];
                }
                key[12 * j + 3] = (float)D.t.x;
                key[12 * j + 7] = (float)D.t.y;
                key[12 * j + 11] = (float)D.t.z;
            }
            placed.push_back(Placed{at, anyHit});
        }
        if (!placed.empty()) {
            DevBuf xb;
            if (!xb.upload(xf.data(), xf.size(), err)) return false;
            for (const Placed& p : placed) {
                OptixTraversableHandle h = 0;
                if (!check(optixConvertPointerToTraversableHandle(ctx, xb.p + p.at,
                                                                  OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM, &h),
                           "optixConvertPointerToTraversableHandle", err))
                    return false;
                timed.push_back(instance(h, Affine::identity(), 0, kHitTri, kMaskTimed, p.anyHit));
            }
            m.held.push_back(std::move(xb));
        }
    }
    auto native = [&](int g) {
        if (g < (int)nT) {
            const Tri& t = scene.tris[(size_t)g];
            if (t.vkeys >= 0 && t.vkeyCount < 2) return false;
            return (t.motion >= 0 || t.vkeys >= 0) && onMotion(t.motion);
        }
        const int k = g - (int)(nT + scene.spheres.size() + scene.implicits.size() + scene.curveSegs.size());
        if (k < 0) return false;
        const MeshInstance& mi = scene.instances[(size_t)k];
        return mi.motion >= 0 && onMotion(mi.motion) && blasOf(mi) != 0;
    };

    // The movers -- every primitive that moves or deforms, of any kind, but those above -- each boxed over the
    // whole interval (Scene::moverBoxes), in a geometry AS of their own that only a query with a time sees
    // (kMaskTimed), tested where its time has them by the movers' intersection program (the CUDA walk's
    // dIntersectTriNow and dIntersectOtherNow). Any-hit on, as for the curves: a moving soft fibre too.
    if (moves) {
        std::vector<int> others, prims, keep;
        std::vector<Aabb> otherBox, sweep;
        scene.movingOthers(others, otherBox);
        scene.moverBoxes(0.0, 1.0, others, otherBox, sweep, prims);
        std::vector<OptixAabb> moverBoxes;
        for (size_t j = 0; j < prims.size(); ++j) {
            if (native(prims[j])) continue;
            keep.push_back(prims[j]);
            moverBoxes.push_back(toOptix(sweep[j]));
        }
        m.motion.movers = (int)keep.size();
        if (!keep.empty()) {
            DevBuf buf;
            if (!buf.upload(moverBoxes.data(), moverBoxes.size() * sizeof(OptixAabb), err)) return false;
            if (!m.movers.upload(keep.data(), keep.size() * sizeof(int), err)) return false;
            m.nMovers = (unsigned)keep.size();
            const unsigned moverFlags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
            OptixBuildInput in{};
            in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
            in.customPrimitiveArray.aabbBuffers = &buf.p;
            in.customPrimitiveArray.numPrimitives = (unsigned)moverBoxes.size();
            in.customPrimitiveArray.flags = &moverFlags;
            in.customPrimitiveArray.numSbtRecords = 1;
            OptixTraversableHandle h = 0;
            DevBuf out;
            if (!buildAccel(ctx, &in, 1, out, h, err)) return false;
            m.held.push_back(std::move(out));
            timed.push_back(instance(h, Affine::identity(), (unsigned)scene.instances.size() + 2, kHitMover,
                                     kMaskTimed, true));
        }
    }
    if (inst.empty()) {   // a query without a time meets everything there is somewhere
        err = "the scene has nothing to trace";
        return false;
    }
    // One buffer of instances: those both instance ASs hold, then the timed one's own.
    std::vector<OptixInstance> all(inst);
    all.insert(all.end(), timed.begin(), timed.end());
    DevBuf instances;
    if (!instances.upload(all.data(), all.size() * sizeof(OptixInstance), err)) return false;
    auto buildIas = [&](size_t n, DevBuf& out, OptixTraversableHandle& h) {
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        in.instanceArray.instances = instances.p;
        in.instanceArray.numInstances = (unsigned)n;
        return buildAccel(ctx, &in, 1, out, h, err);
    };
    OptixTraversableHandle top = 0, topTimed = 0;
    if (!buildIas(inst.size(), m.ias, top)) return false;
    if (timed.empty()) topTimed = top;
    else if (!buildIas(all.size(), m.iasTimed, topTimed)) return false;
    m.held.push_back(std::move(instances));
    m.top = top;
    m.topTimed = topTimed;
    return true;
}

// ---- Tracer ------------------------------------------------------------------------------------------

struct Tracer::Impl {
    OptixDeviceContext ctx = nullptr;
    OptixModule module = nullptr;
    OptixProgramGroup groups[3] = {nullptr, nullptr, nullptr};   // raygen, miss, hit group
    OptixPipeline pipe = nullptr;
    OptixShaderBindingTable sbt{};
    DevBuf records, params;
    // The launch parameters last copied to `params`, and the stream that copy and its launch went on.
    Params last{};
    bool haveLast = false;
    cudaStream_t lastStream = nullptr;
    Accel accel;   // destroyed before the context (members go in reverse order; ~Impl destroys ctx after)

    ~Impl() {
        accel.release();
        releasePipeline();
        if (ctx) optixDeviceContextDestroy(ctx);
    }

    // The pipeline and what it is made of, whatever of them a failed pipeline() left.
    void releasePipeline() {
        if (pipe) optixPipelineDestroy(pipe);
        pipe = nullptr;
        for (OptixProgramGroup& g : groups) {
            if (g) optixProgramGroupDestroy(g);
            g = nullptr;
        }
        if (module) optixModuleDestroy(module);
        module = nullptr;
        records.release();
        params.release();
        haveLast = false;
    }
    bool pipeline(std::string& err) {
        if (pipe) return true;
        if (makePipeline(err)) return true;
        releasePipeline();
        return false;
    }
    bool makePipeline(std::string& err);
};

bool Tracer::Impl::makePipeline(std::string& err) {
    if (!optixcore::init(err)) return false;
    if (!ctx) {
        OptixDeviceContextOptions o{};
        if (!check(optixDeviceContextCreate(nullptr, &o, &ctx), "optixDeviceContextCreate", err)) return false;
    }
    OptixModuleCompileOptions mco{};
    mco.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
    mco.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    mco.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
    OptixPipelineCompileOptions pco{};
    pco.usesMotionBlur = 0;
    pco.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    pco.numPayloadValues = 0;
    pco.numAttributeValues = 2;   // a triangle's barycentrics
    pco.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    pco.pipelineLaunchParamsVariableName = "params";
    pco.pipelineLaunchParamsSizeInBytes = sizeof(Params);
    pco.usesPrimitiveTypeFlags = (unsigned)OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;   // 1 << 31, a negative enum
    char log[4096];
    size_t logSize = sizeof log;
    if (!checkLog(optixModuleCreate(ctx, &mco, &pco, reinterpret_cast<const char*>(ftraceOptixTraceIr),
                                    ftraceOptixTraceIrSize, log, &logSize, &module),
                  "optixModuleCreate", log, logSize, err))
        return false;
    OptixProgramGroupDesc desc[3] = {};
    desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    desc[0].raygen.module = module;
    desc[0].raygen.entryFunctionName = "__raygen__trace";
    desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    desc[1].miss.module = module;
    desc[1].miss.entryFunctionName = "__miss__none";
    desc[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;   // no programs: the RT cores' triangle test alone
    OptixProgramGroupOptions pgo{};
    logSize = sizeof log;
    if (!checkLog(optixProgramGroupCreate(ctx, desc, 3, &pgo, log, &logSize, groups), "optixProgramGroupCreate",
                  log, logSize, err))
        return false;
    OptixPipelineLinkOptions plo{};
    plo.maxTraceDepth = 1;
    logSize = sizeof log;
    if (!checkLog(optixPipelineCreate(ctx, &pco, &plo, groups, 3, log, &logSize, &pipe), "optixPipelineCreate", log,
                  logSize, err))
        return false;
    OptixStackSizes ss{};
    for (OptixProgramGroup g : groups)
        if (!check(optixUtilAccumulateStackSizes(g, &ss, pipe), "optixUtilAccumulateStackSizes", err)) return false;
    unsigned dcTrav = 0, dcState = 0, cont = 0;
    if (!check(optixUtilComputeStackSizes(&ss, 1, 0, 0, &dcTrav, &dcState, &cont), "optixUtilComputeStackSizes", err))
        return false;
    // Depth 2: the instance AS, then a geometry AS.
    if (!check(optixPipelineSetStackSize(pipe, dcTrav, dcState, cont, 2), "optixPipelineSetStackSize", err))
        return false;

    SbtRecord rec[3];
    for (int k = 0; k < 3; ++k)
        if (!check(optixSbtRecordPackHeader(groups[k], &rec[k]), "optixSbtRecordPackHeader", err)) return false;
    if (!records.upload(rec, sizeof rec, err)) return false;
    sbt = OptixShaderBindingTable{};
    sbt.raygenRecord = records.p;
    sbt.missRecordBase = records.p + sizeof(SbtRecord);
    sbt.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt.missRecordCount = 1;
    sbt.hitgroupRecordBase = records.p + 2 * sizeof(SbtRecord);
    sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    sbt.hitgroupRecordCount = 1;
    return params.alloc(sizeof(Params), err);
}

Tracer::Tracer() : impl_(new Impl) {}
Tracer::~Tracer() { delete impl_; }

bool Tracer::build(const Scene& scene, std::string& err) {
    Impl& m = *impl_;
    m.accel.release();
    std::string why;
    if (!supports(scene, why)) {
        err = "OptiX does not trace this scene: " + why;
        return false;
    }
    if (!m.pipeline(err)) return false;
    return m.accel.build(m.ctx, scene, err);
}

bool Tracer::trace(const float4* rays, unsigned n, bool anyHit, Hit* out, void* stream, std::string& err) {
    Impl& m = *impl_;
    if (!m.accel.handle()) {
        err = "no scene built";
        return false;
    }
    if (n == 0) return true;
    Params p{};
    p.handle = m.accel.handle();
    p.rays = rays;
    p.out = out;
    p.n = n;
    p.anyHit = anyHit ? 1u : 0u;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    // One parameter buffer serves every launch: a launch on another stream than the last must not
    // overwrite it before that one has read it, nor read it before that one's copy has landed.
    if (m.haveLast && s != m.lastStream &&
        !check(cudaStreamSynchronize(m.lastStream), "cudaStreamSynchronize", err))
        return false;
    if (!m.haveLast || std::memcmp(&p, &m.last, sizeof p) != 0) {
        m.last = p;
        if (!check(cudaMemcpyAsync(m.params.as<void>(), &m.last, sizeof p, cudaMemcpyHostToDevice, s),
                   "cudaMemcpyAsync", err)) {
            m.haveLast = false;
            return false;
        }
        m.haveLast = true;
    }
    m.lastStream = s;
    return check(optixLaunch(m.pipe, reinterpret_cast<CUstream>(s), m.params.p, sizeof(Params), &m.sbt, n, 1, 1),
                 "optixLaunch", err);
}

size_t Tracer::accelBytes() const { return impl_->accel.bytes(); }

}  // namespace optixtrace
