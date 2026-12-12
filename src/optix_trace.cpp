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

// Whether motion set `set` keeps every pose OptiX can invert over the interval -- OptiX meets a moving triangle by
// taking the ray into the triangle's own space at the ray's time, by the inverse of the transform's blend there,
// in float, where the CUDA walk carries the triangle's corners forward. A pose that flattens the set (a key that
// scales an axis to nothing: a flat panel's along its normal, which leaves the panel as it was) has no inverse, and
// one near it an inverse float loses. So its determinant, sampled `per` times a step of the `steps` (the blend of
// two keys is a cubic in the time, which these samples follow), must keep one sign and stay above kMinDet of the
// largest column's length cubed: a pose no more lopsided than some thousand to one.
bool keepsInverse(const Scene& scene, int set, int steps, int per) {
    constexpr double kMinDet = 1e-3;
    double sign = 0.0;
    const int n = steps * per;
    for (int j = 0; j <= n; ++j) {
        const Affine D = scene.motionAt(set, (double)j / (double)n);
        const double* m = D.m;
        const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                           m[2] * (m[3] * m[7] - m[4] * m[6]);
        double col = 0.0;
        for (int c = 0; c < 3; ++c)
            col = std::max(col, std::sqrt(m[c] * m[c] + m[3 + c] * m[3 + c] + m[6 + c] * m[6 + c]));
        if (!(std::fabs(det) >= kMinDet * col * col * col)) return false;
        if (sign == 0.0) sign = det;
        else if ((det > 0.0) != (sign > 0.0)) return false;
    }
    return true;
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

namespace {

// A box as OptiX takes it: in float, padded by a rounding of its coordinates' size so it still holds its primitive.
OptixAabb toOptix(const Aabb& b) {
    const double pad = 1e-6 * (std::fabs(b.lo.x) + std::fabs(b.lo.y) + std::fabs(b.lo.z) + std::fabs(b.hi.x) +
                               std::fabs(b.hi.y) + std::fabs(b.hi.z)) + 1e-7;
    return OptixAabb{(float)(b.lo.x - pad), (float)(b.lo.y - pad), (float)(b.lo.z - pad),
                     (float)(b.hi.x + pad), (float)(b.hi.y + pad), (float)(b.hi.z + pad)};
}

// Some of the scene's own triangles in a geometry AS: its handle (0 for none), whether a triangle in it takes the
// filtered record (whose any-hit program runs), and the triangles it holds, by the scene's number.
struct TriPart {
    OptixTraversableHandle h = 0;
    bool filters = false;
    std::vector<int> tris;
};

// An instance of an acceleration structure and the transform that places it, in double: a set's transform
// takes it into its keys where the instance is all the set holds.
struct Placed {
    OptixInstance oi;
    Affine toWorld;
};

// What an acceleration structure's builds share: the context, the scene, whether it is the render build's (its
// pipeline's hit records and visibility masks), where the device memory traversal reads goes, and the error.
struct Builder {
    OptixDeviceContext ctx;
    const Scene& scene;
    bool renderBuild;
    std::vector<DevBuf>& held;
    std::string& err;

    // A geometry AS of triangles: their corners at each of `verts.size()` keys spread evenly over the interval
    // (one: holding still; more: a motion GAS, OptiX blending the corners between keys as
    // Scene::deformedCorners does), the first numbered `primOffset` (optixGetPrimitiveIndex). A triangle whose
    // corners are NaN is inactive: OptiX never meets it, and it keeps its number. `filtered`, where given, a byte a
    // triangle, says which take the record of those a query may pass by (kHitTriFiltered, after kHitTri) -- whose
    // any-hit program runs, where the rest keep it off.
    bool gas(const std::vector<std::vector<float3>>& verts, const std::vector<unsigned char>* filtered,
             unsigned primOffset, OptixTraversableHandle& handle) {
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
        held.push_back(std::move(out));
        return true;
    }
    // An asset's triangles (Blas::tris), every one, holding still.
    bool blasGas(const std::vector<Tri>& tris, OptixTraversableHandle& handle) {
        std::vector<std::vector<float3>> v(1);
        v[0].reserve(tris.size() * 3);
        for (const Tri& t : tris) pushTri(v[0], t);
        return gas(v, nullptr, 0, handle);
    }
    bool hidden(const Tri& t) const {
        return renderBuild && t.matId >= 0 && (size_t)t.matId < scene.mats.size() &&
               scene.mats[(size_t)t.matId].hideCamera;
    }
    // The scene's triangles `kept[0 .. n)` (ascending) in one geometry AS, numbered as the scene numbers them --
    // the span between the first and the last, the rest of it inactive (gas) -- where they stand at the instant
    // (their own corners), or with `keys` > 1 at their vertex keys (Tri::vkeys: deforming, each with that many).
    // Those whose material hides from the camera take the filtered record. `record`: their numbers kept in
    // out.tris (what Accel::buildTimed marks as carried).
    bool chunk(const int* kept, size_t n, int keys, bool record, TriPart& out) {
        out = TriPart{};
        if (n == 0) return true;
        const size_t lo = (size_t)kept[0], hi = (size_t)kept[n - 1] + 1;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float3 none = make_float3(nan, nan, nan);
        std::vector<std::vector<float3>> v((size_t)std::max(keys, 1));
        for (std::vector<float3>& k : v) k.reserve((hi - lo) * 3);
        std::vector<unsigned char> filtered(scene.camHiddenAny && renderBuild ? hi - lo : 0, 0);
        size_t next = 0;
        for (size_t i = lo; i < hi; ++i) {
            const Tri& t = scene.tris[i];
            const bool in = next < n && (size_t)kept[next] == i;
            if (in) ++next;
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
                out.filters = true;
            }
        }
        if (record) out.tris.assign(kept, kept + n);
        return gas(v, out.filters ? &filtered : nullptr, (unsigned)lo, out.h);
    }
    // The scene's triangles `kept` (ascending) in as few geometry ASs as bound what the inactive triangles between
    // them cost (chunk). A run takes in a gap while its inactive triangles stay within its kept ones and a little
    // more, for a motion GAS (`keys` > 1), whose room and build they take once a key; at one key, where they cost
    // the build's staging alone and a split costs every ray a second walk over the same space, within sixteen
    // times its kept ones and a million more. Past kMaxParts runs the allowance doubles, so a group whose pieces lie
    // far apart in the scene's order -- around another group, a large mesh between two of them -- costs few builds.
    // `record` as chunk's.
    bool parts(const std::vector<int>& kept, int keys, bool record, std::vector<TriPart>& out) {
        out.clear();
        constexpr size_t kMaxParts = 64;
        double scale = keys > 1 ? 1.0 : 16.0, slack = keys > 1 ? 256.0 : (double)(1u << 20);
        std::vector<std::pair<size_t, size_t>> runs;
        for (;;) {
            runs.clear();
            size_t a = 0;
            while (a < kept.size()) {
                size_t b = a + 1, pad = 0;
                while (b < kept.size()) {
                    const size_t gap = (size_t)(kept[b] - kept[b - 1] - 1);
                    if ((double)(pad + gap) > scale * (double)(b - a) + slack) break;
                    pad += gap;
                    ++b;
                }
                runs.emplace_back(a, b);
                a = b;
            }
            if (runs.size() <= kMaxParts) break;
            scale *= 2.0;
            slack *= 2.0;
        }
        for (const auto& [a, b] : runs) {
            out.emplace_back();
            if (!chunk(kept.data() + a, b - a, keys, record, out.back())) return false;
        }
        return true;
    }
    // An instance of `h` placed by `toWorld`: `id` its OptixInstance::instanceId (optix_trace_shared.h's Hit::inst;
    // the scene's own triangles' 0 wherever they are placed), `mask` the queries that see it (kMaskStill unless it
    // moves; the render build's), any-hit off unless `anyHit` (its geometry's flags deciding).
    Placed instance(OptixTraversableHandle h, const Affine& toWorld, unsigned id, unsigned sbtOffset, unsigned mask,
                    bool anyHit) const {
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
        return Placed{oi, toWorld};
    }
    // An instance AS over `oi` (OptiX copies the instances in: their buffer goes with the build).
    bool ias(const std::vector<OptixInstance>& oi, DevBuf& out, OptixTraversableHandle& h) {
        DevBuf buf;
        if (!buf.upload(oi.data(), oi.size() * sizeof(OptixInstance), err)) return false;
        OptixBuildInput bi{};
        bi.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
        bi.instanceArray.instances = buf.p;
        bi.instanceArray.numInstances = (unsigned)oi.size();
        return buildAccel(ctx, &bi, 1, out, h, err);
    }
};

}  // namespace

struct Accel::Impl {
    // What traversal reads, held for the build's life: the geometry ASs, the sets' own instance ASs and the motion
    // transforms -- the still part's (build) apart from the timed part's (buildTimed), which a failure lets go
    // alone. The instance ASs the rays enter: `top` over what a query without a time may meet, `topTimed` over
    // that and what only a query with a time meets (each 0 until built; `top` where nothing moves).
    std::vector<DevBuf> held, heldTimed;
    DevBuf ias, iasTimed;
    OptixTraversableHandle top = 0, topTimed = 0;
    DevBuf movers;          // the movers' global primitive numbers (Accel::movers)
    unsigned nMovers = 0;
    MotionCounts motion;
    // What the timed part is built from, kept for a moving scene until it is built: the build's context and scene,
    // whether it is the render build's, what `top` holds, the assets' geometry ASs, and each motion set's
    // triangles that move rigidly where they stand at the instant (their geometry ASs, which `top` holds too and
    // the set's transform carries).
    OptixDeviceContext ctx = nullptr;
    const Scene* built = nullptr;
    bool renderBuild = false;
    std::vector<OptixInstance> inst;
    std::vector<OptixTraversableHandle> blas;
    std::vector<std::vector<TriPart>> rigid;

    void dropSources() {
        inst = {};
        blas = {};
        rigid = {};
    }

    void releaseTimed() {
        topTimed = 0;
        heldTimed.clear();
        iasTimed.release();
        movers.release();
        nMovers = 0;
        motion = MotionCounts{};
    }
    bool buildTimed(bool software, std::string& err);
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
    size_t b = impl_->ias.bytes + impl_->iasTimed.bytes + impl_->movers.bytes;
    for (const DevBuf& g : impl_->held) b += g.bytes;
    for (const DevBuf& g : impl_->heldTimed) b += g.bytes;
    return b;
}

void Accel::release() {
    Impl& m = *impl_;
    m.releaseTimed();
    m.top = 0;
    m.held.clear();
    m.ias.release();
    m.ctx = nullptr;
    m.built = nullptr;
    m.dropSources();
}

bool Accel::build(OptixDeviceContext ctx, const Scene& scene, std::string& err, bool renderBuild) {
    release();
    Impl& m = *impl_;
    std::string why;
    if (!supports(scene, why, renderBuild)) {
        err = "OptiX does not trace this scene: " + why;
        return false;
    }
    Builder b{ctx, scene, renderBuild, m.held, err};
    std::vector<OptixInstance>& inst = m.inst;

    // The scene's own triangles that hold still, in one geometry AS (a moving or deforming one, in the render
    // build, is there inactive: the moving sets' geometry's, below).
    const size_t nT = scene.tris.size();
    const bool moves = renderBuild && scene.hasMotion();
    {
        std::vector<int> still;
        still.reserve(nT);
        for (size_t i = 0; i < nT; ++i)
            if (!moves || (scene.tris[i].motion < 0 && scene.tris[i].vkeys < 0)) still.push_back((int)i);
        TriPart world;
        if (!b.chunk(still.data(), still.size(), 0, false, world)) return false;
        if (world.h) inst.push_back(b.instance(world.h, Affine::identity(), 0, kHitTri, kMaskStill, world.filters).oi);
    }
    m.blas.assign(scene.blasList.size(), 0);
    for (size_t k = 0; k < scene.blasList.size(); ++k)
        if (!b.blasGas(scene.blasList[k].tris, m.blas[k])) return false;
    for (size_t k = 0; k < scene.instances.size(); ++k) {
        const MeshInstance& mi = scene.instances[k];
        if (mi.blasId < 0 || mi.blasId >= (int)m.blas.size() || !m.blas[(size_t)mi.blasId]) continue;
        inst.push_back(b.instance(m.blas[(size_t)mi.blasId], mi.toWorld, (unsigned)k + 1, kHitTri,
                                  mi.motion >= 0 ? kMaskInstant : kMaskStill, false).oi);
    }
    // The custom primitives (`renderBuild`: the render build tests them in its intersection program): spheres,
    // isosurfaces, curve segments, a build input each in one geometry AS, in that order (the device's
    // dOtKindOfInput), each box the scene's tree boxes the primitive in (Scene::primBox), padded for the float
    // it is stored in. Placed on the custom records (kHitCustom, a build input each).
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
            inst.push_back(b.instance(h, Affine::identity(), (unsigned)scene.instances.size() + 1, kHitCustom,
                                      kMaskStill, true).oi);
        }
    }
    // What moves, where it stands at the instant (kMaskInstant): each motion set's triangles in geometry ASs of
    // their own, which its transform carries at the path's time (buildTimed) -- a build a set, so the geometry is
    // held once -- and the deforming triangles in theirs. (A moving instance stands where it is, above; a moving
    // custom primitive in the custom geometry.)
    if (moves) {
        m.rigid.assign(scene.motionSets.size(), {});
        std::vector<std::vector<int>> rigid(scene.motionSets.size());
        std::vector<int> deforming;
        for (size_t i = 0; i < nT; ++i) {
            const Tri& t = scene.tris[i];
            if (t.vkeys >= 0) deforming.push_back((int)i);
            else if (t.motion >= 0) rigid[(size_t)t.motion].push_back((int)i);
        }
        for (size_t k = 0; k < rigid.size(); ++k) {
            if (!b.parts(rigid[k], 0, true, m.rigid[k])) return false;
            for (const TriPart& p : m.rigid[k])
                inst.push_back(b.instance(p.h, Affine::identity(), 0, kHitTri, kMaskInstant, p.filters).oi);
        }
        std::vector<TriPart> instant;
        if (!b.parts(deforming, 0, false, instant)) return false;
        for (const TriPart& p : instant)
            inst.push_back(b.instance(p.h, Affine::identity(), 0, kHitTri, kMaskInstant, p.filters).oi);
    }
    if (inst.empty()) {
        err = "the scene has nothing to trace";
        return false;
    }
    OptixTraversableHandle top = 0;
    if (!b.ias(inst, m.ias, top)) return false;
    m.top = top;
    m.topTimed = moves ? 0 : top;   // a scene that moves: buildTimed's
    m.ctx = ctx;
    m.built = &scene;
    m.renderBuild = renderBuild;
    if (!moves) m.dropSources();
    return true;
}

bool Accel::buildTimed(std::string& err) {
    Impl& m = *impl_;
    if (m.topTimed) return true;
    if (!m.top || !m.built) {
        err = "no acceleration structure built";
        return false;
    }
    const std::string before = err;   // the caller's, kept where this succeeds
    const bool software = optixcore::envSet("FTRACE_RTCORES_MOTION_SOFTWARE");
    if (m.buildTimed(software, err)) {
        err = before;
        m.dropSources();
        return true;
    }
    // What failed (device memory, say) is OptiX's motion's: everything that moves left to the movers' program,
    // which needs little beside the movers' boxes. That kept, for the build's life: a timed handle given out stays.
    // A failure of both is not kept -- the next asking tries again, the memory perhaps free by then.
    const std::string first = err;
    m.releaseTimed();
    if (!software) {
        if (m.buildTimed(true, err)) {
            m.motion.fellBack = first;
            err = before;
            m.dropSources();
            return true;
        }
        err = first + "; with everything that moves left to the movers: " + err;
        m.releaseTimed();
    }
    return false;
}

// The timed part (Accel::buildTimed): `software`, everything that moves a mover.
bool Accel::Impl::buildTimed(bool software, std::string& err) {
    const Scene& scene = *built;
    Builder b{ctx, scene, renderBuild, heldTimed, err};
    MotionCounts& mc = motion;
    mc = MotionCounts{};
    const size_t nT = scene.tris.size(), nSets = scene.motionSets.size();
    const size_t iBase = nT + scene.spheres.size() + scene.implicits.size() + scene.curveSegs.size();
    auto blasOf = [&](const MeshInstance& mi) -> OptixTraversableHandle {
        return mi.blasId >= 0 && mi.blasId < (int)blas.size() ? blas[(size_t)mi.blasId] : 0;
    };
    // By global primitive number, whether OptiX's motion carries it -- set as each is placed, so a moving
    // primitive is a mover exactly where it is not.
    std::vector<char> carried(iBase + scene.instances.size(), 0);
    auto mark = [&](const std::vector<int>& g) {
        for (int k : g) carried[(size_t)k] = 1;
    };
    // The deforming triangles by (set, key count), set -1 their own in no set.
    std::map<std::pair<int, int>, std::vector<int>> deform;
    for (size_t i = 0; i < nT; ++i) {
        const Tri& t = scene.tris[i];
        if (t.vkeys >= 0 && t.vkeyCount >= 2) deform[{t.motion, t.vkeyCount}].push_back((int)i);
    }
    // Each set that holds what a transform carries -- triangles, a deforming mesh, an instance -- its even steps
    // (evenSteps), 0 where it is left to the movers.
    std::vector<bool> holds(nSets, false);
    for (size_t s = 0; s < nSets; ++s) holds[s] = !rigid[s].empty();
    for (const auto& kv : deform)
        if (kv.first.first >= 0) holds[(size_t)kv.first.first] = true;
    for (const MeshInstance& mi : scene.instances)
        if (mi.motion >= 0 && blasOf(mi)) holds[(size_t)mi.motion] = true;
    std::vector<int> steps(nSets, 0);
    long long allSteps = 0;
    for (size_t s = 0; s < nSets; ++s) {
        if (!holds[s]) continue;   // its spheres, isosurfaces and curves are movers whatever its keys
        const MotionKeys& mk = scene.motionSets[s];
        const int n = software ? 0 : evenSteps(&scene.motionT[(size_t)mk.first], mk.keys, kMaxMotionSteps);
        if (n == 0) {
            ++mc.software;
        } else if (!keepsInverse(scene, (int)s, n, n > 1024 ? 2 : 8)) {
            ++mc.flattening;
        } else if (allSteps + n > kMaxAllSteps) {
            ++mc.budget;
        } else {
            steps[s] = n;
            allSteps += n;
            ++mc.native;
            mc.mostKeys = std::max(mc.mostKeys, n + 1);
            if (n + 1 != mk.keys) ++mc.regridded;
        }
    }

    // What only a query with a time meets (kMaskTimed), and each set's parts under its transform, with the
    // primitives they carry.
    std::vector<OptixInstance> timed;
    std::vector<std::vector<Placed>> parts(nSets);
    std::vector<std::vector<int>> holding(nSets);
    for (const auto& [key, kept] : deform) {
        const int set = key.first, keys = key.second;
        if (set >= 0 ? steps[(size_t)set] == 0 : software) continue;
        std::vector<TriPart> ps;
        if (!b.parts(kept, keys, true, ps)) return false;
        for (const TriPart& p : ps) {
            if (set < 0) {
                timed.push_back(b.instance(p.h, Affine::identity(), 0, kHitTri, kMaskTimed, p.filters).oi);
                mark(p.tris);
                mc.deformTris += (int)p.tris.size();
            } else {
                parts[(size_t)set].push_back(b.instance(p.h, Affine::identity(), 0, kHitTri, 255u, p.filters));
                holding[(size_t)set].insert(holding[(size_t)set].end(), p.tris.begin(), p.tris.end());
            }
        }
    }
    for (size_t s = 0; s < nSets; ++s) {
        if (steps[s] == 0) continue;
        for (const TriPart& p : rigid[s]) {
            parts[s].push_back(b.instance(p.h, Affine::identity(), 0, kHitTri, 255u, p.filters));
            holding[s].insert(holding[s].end(), p.tris.begin(), p.tris.end());
        }
    }
    for (size_t k = 0; k < scene.instances.size(); ++k) {
        const MeshInstance& mi = scene.instances[k];
        if (mi.motion < 0 || !blasOf(mi) || steps[(size_t)mi.motion] == 0) continue;
        parts[(size_t)mi.motion].push_back(b.instance(blasOf(mi), mi.toWorld, (unsigned)k + 1, kHitTri, 255u, false));
        holding[(size_t)mi.motion].push_back((int)(iBase + k));
    }
    // FTRACE_RTCORES_FAIL_MOTION=1: OptiX's motion fails here, its geometry half built, as device memory running out
    // would fail it -- for check_rtcores to take Accel::buildTimed's way back to the movers.
    if (!software && optixcore::envSet("FTRACE_RTCORES_FAIL_MOTION")) {
        err = "a failure asked for (FTRACE_RTCORES_FAIL_MOTION)";
        return false;
    }
    // Each set's matrix motion transform: its poses at steps + 1 even times, which blend as its own keys do. Over
    // its one part where it holds one -- the part's own placement taken into the keys, its id and any-hit the
    // transform's instance's -- else over an instance AS of its parts (the graph's fourth level:
    // kMaxMotionGraphDepth). The transforms in one buffer, each at OptiX's alignment.
    struct Transform {
        size_t at;
        unsigned id;
        bool anyHit;
    };
    std::vector<Transform> xfs;
    std::vector<unsigned char> xf;
    for (size_t s = 0; s < nSets; ++s) {
        const int n = steps[s];
        if (n == 0 || parts[s].empty()) continue;
        OptixTraversableHandle child = 0;
        Affine below = Affine::identity();
        unsigned id = 0;
        bool anyHit = true;   // an instance AS's own instances decide
        if (parts[s].size() == 1) {
            const Placed& p = parts[s][0];
            child = p.oi.traversableHandle;
            below = p.toWorld;
            id = p.oi.instanceId;
            anyHit = (p.oi.flags & OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT) == 0;
        } else {
            std::vector<OptixInstance> oi;
            for (const Placed& p : parts[s]) oi.push_back(p.oi);
            DevBuf out;
            if (!b.ias(oi, out, child)) return false;
            heldTimed.push_back(std::move(out));
        }
        const size_t bytes = sizeof(OptixMatrixMotionTransform) + (size_t)(n - 1) * 12 * sizeof(float);
        const size_t at = (xf.size() + OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1) & ~(OPTIX_TRANSFORM_BYTE_ALIGNMENT - 1);
        xf.resize(at + bytes, 0);
        OptixMatrixMotionTransform* t = reinterpret_cast<OptixMatrixMotionTransform*>(xf.data() + at);
        t->child = child;
        t->motionOptions.numKeys = (unsigned short)(n + 1);
        t->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;   // held at its first and last pose outside [0, 1]
        t->motionOptions.timeBegin = 0.0f;
        t->motionOptions.timeEnd = 1.0f;
        // The keys run on past the struct's two (optix_types.h).
        float* key = reinterpret_cast<float*>(xf.data() + at + offsetof(OptixMatrixMotionTransform, transform));
        for (int j = 0; j <= n; ++j) {
            const Affine D = scene.motionAt((int)s, (double)j / (double)n).compose(below);
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) key[12 * j + 4 * r + c] = (float)D.m[3 * r + c];
            }
            key[12 * j + 3] = (float)D.t.x;
            key[12 * j + 7] = (float)D.t.y;
            key[12 * j + 11] = (float)D.t.z;
        }
        xfs.push_back(Transform{at, id, anyHit});
        mark(holding[s]);
        for (int g : holding[s])
            if (g < (int)nT) mc.deformTris += scene.tris[(size_t)g].vkeys >= 0 ? 1 : 0;
    }
    if (!xfs.empty()) {
        DevBuf xb;
        if (!xb.upload(xf.data(), xf.size(), err)) return false;
        for (const Transform& x : xfs) {
            OptixTraversableHandle h = 0;
            if (!check(optixConvertPointerToTraversableHandle(ctx, xb.p + x.at,
                                                              OPTIX_TRAVERSABLE_TYPE_MATRIX_MOTION_TRANSFORM, &h),
                       "optixConvertPointerToTraversableHandle", err))
                return false;
            timed.push_back(b.instance(h, Affine::identity(), x.id, kHitTri, kMaskTimed, x.anyHit).oi);
        }
        heldTimed.push_back(std::move(xb));
    }

    // The movers -- every primitive that moves or deforms that OptiX's motion does not carry -- each boxed over the
    // whole interval (Scene::moverBoxes), in a geometry AS of their own (kMaskTimed), tested where its time has
    // them by the movers' intersection program (the CUDA walk's dIntersectTriNow and dIntersectOtherNow). Any-hit
    // on, as for the curves: a moving soft fibre too.
    std::vector<int> others, prims, keep;
    std::vector<Aabb> otherBox, sweep;
    scene.movingOthers(others, otherBox);
    scene.moverBoxes(0.0, 1.0, others, otherBox, sweep, prims);
    std::vector<OptixAabb> boxes;
    for (size_t j = 0; j < prims.size(); ++j) {
        const int g = prims[j];
        if (carried[(size_t)g]) continue;
        keep.push_back(g);
        boxes.push_back(toOptix(sweep[j]));
        (g < (int)nT ? mc.moverTris : g >= (int)iBase ? mc.moverInstances : mc.moverOthers) += 1;
    }
    if (!keep.empty()) {
        DevBuf buf;
        if (!buf.upload(boxes.data(), boxes.size() * sizeof(OptixAabb), err)) return false;
        if (!movers.upload(keep.data(), keep.size() * sizeof(int), err)) return false;
        nMovers = (unsigned)keep.size();
        const unsigned moverFlags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        in.customPrimitiveArray.aabbBuffers = &buf.p;
        in.customPrimitiveArray.numPrimitives = (unsigned)boxes.size();
        in.customPrimitiveArray.flags = &moverFlags;
        in.customPrimitiveArray.numSbtRecords = 1;
        OptixTraversableHandle h = 0;
        DevBuf out;
        if (!buildAccel(ctx, &in, 1, out, h, err)) return false;
        heldTimed.push_back(std::move(out));
        timed.push_back(b.instance(h, Affine::identity(), (unsigned)scene.instances.size() + 2, kHitMover, kMaskTimed,
                                   true).oi);
    }
    // The timed instance AS: what `top` holds, and the timed geometry -- or where there is none, `top` itself.
    if (timed.empty()) {
        topTimed = top;
        return true;
    }
    std::vector<OptixInstance> all(inst);
    all.insert(all.end(), timed.begin(), timed.end());
    OptixTraversableHandle h = 0;
    if (!b.ias(all, iasTimed, h)) return false;
    topTimed = h;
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
