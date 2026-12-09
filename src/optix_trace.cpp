// Ray traversal by OptiX: see optix_trace.h.
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_trace.h"

#include "optix_core.h"
#include "optix_util.h"
#include "scene.h"

#include <optix_stack_size.h>

#include <cmath>
#include <cstdint>
#include <cstring>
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
// meaningful only when it returns true.
bool buildAccel(OptixDeviceContext ctx, const OptixBuildInput* inputs, unsigned nInputs, DevBuf& out,
                OptixTraversableHandle& handle, std::string& err) {
    OptixAccelBuildOptions ao{};
    ao.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
    ao.operation = OPTIX_BUILD_OPERATION_BUILD;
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
    // A geometry AS per triangle set (the scene's own first, then each Blas's that has triangles), and the
    // instance AS over them, which the rays enter (`top`; 0 until a build has succeeded).
    std::vector<DevBuf> gas;
    DevBuf ias, instances;
    OptixTraversableHandle top = 0;
    DevBuf movers;          // the movers' global primitive numbers (Accel::movers)
    unsigned nMovers = 0;
};

Accel::Accel() : impl_(new Impl) {}
Accel::~Accel() { delete impl_; }
OptixTraversableHandle Accel::handle() const { return impl_->top; }

const int* Accel::movers(unsigned& n) const {
    n = impl_->nMovers;
    return n ? (const int*)impl_->movers.p : nullptr;
}

size_t Accel::bytes() const {
    size_t b = impl_->ias.bytes;
    for (const DevBuf& g : impl_->gas) b += g.bytes;
    return b;
}

void Accel::release() {
    impl_->top = 0;
    impl_->gas.clear();
    impl_->ias.release();
    impl_->instances.release();
    impl_->movers.release();
    impl_->nMovers = 0;
}

bool Accel::build(OptixDeviceContext ctx, const Scene& scene, std::string& err, bool renderBuild) {
    release();
    Impl& m = *impl_;
    std::string why;
    if (!supports(scene, why, renderBuild)) {
        err = "OptiX does not trace this scene: " + why;
        return false;
    }

    // One geometry AS per triangle set; its handle, or 0 for a set with no triangles. `filtered`, where given,
    // a byte a triangle, says which take the record of those a query may pass by (kHitTriFiltered, after
    // kHitTri) -- whose any-hit program runs, where the rest keep it off.
    auto buildTris = [&](const std::vector<Tri>& tris, const std::vector<unsigned char>* filtered,
                         OptixTraversableHandle& handle) -> bool {
        handle = 0;
        if (tris.empty()) return true;
        std::vector<float3> v;
        v.reserve(tris.size() * 3);
        for (const Tri& t : tris) pushTri(v, t);
        DevBuf verts, sbtIndex;
        if (!verts.upload(v.data(), v.size() * sizeof(float3), err)) return false;
        static_assert(kHitTriFiltered == kHitTri + 1, "a triangle set's records are kHitTri's and the next");
        // The render build's any-hit runs once a triangle a ray crosses: a crossing query (optix_render_dev.cu,
        // kOtCrossing) enforces it to count each face.
        const unsigned single = renderBuild ? OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL : 0u;
        const unsigned flags[2] = {OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT | single, OPTIX_GEOMETRY_FLAG_NONE | single};
        OptixBuildInput in{};
        in.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        in.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        in.triangleArray.vertexStrideInBytes = sizeof(float3);
        in.triangleArray.numVertices = (unsigned)v.size();
        in.triangleArray.vertexBuffers = &verts.p;
        in.triangleArray.flags = flags;
        in.triangleArray.numSbtRecords = 1;
        if (filtered) {
            if (!sbtIndex.upload(filtered->data(), filtered->size(), err)) return false;
            in.triangleArray.numSbtRecords = 2;
            in.triangleArray.sbtIndexOffsetBuffer = sbtIndex.p;
            in.triangleArray.sbtIndexOffsetSizeInBytes = 1;
            in.triangleArray.sbtIndexOffsetStrideInBytes = 1;
        }
        DevBuf out;
        if (!buildAccel(ctx, &in, 1, out, handle, err)) return false;
        m.gas.push_back(std::move(out));
        return true;
    };

    std::vector<OptixInstance> inst;
    // `mask` the queries that see it (optix_trace_shared.h: kMaskStill unless it moves).
    auto place = [&](OptixTraversableHandle h, const Affine& toWorld, unsigned id, unsigned sbtOffset,
                     unsigned mask = kMaskStill) {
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
        oi.flags = OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;
        oi.traversableHandle = h;
        inst.push_back(oi);
    };

    // The scene's own triangles a query may pass by take the render build's filtered record: those whose
    // material hides from the camera, and those that move (where they stand at the instant, which a query with
    // a time leaves to the movers' geometry). An instance's are never hidden (the CUDA walk's closestHit leaves
    // them out of that test too); a moving instance is left out by its mask.
    std::vector<unsigned char> filtered;
    if (renderBuild && (scene.camHiddenAny || scene.hasMotion())) {
        filtered.resize(scene.tris.size(), 0);
        for (size_t i = 0; i < scene.tris.size(); ++i) {
            const int mat = scene.tris[i].matId;
            const bool hidden = mat >= 0 && (size_t)mat < scene.mats.size() && scene.mats[(size_t)mat].hideCamera;
            filtered[i] = (hidden || scene.primMoves((int)i)) ? 1 : 0;
        }
    }
    OptixTraversableHandle world = 0;
    if (!buildTris(scene.tris, filtered.empty() ? nullptr : &filtered, world)) return false;
    if (world) {
        place(world, Affine::identity(), 0, kHitTri);
        if (!filtered.empty()) inst.back().flags = OPTIX_INSTANCE_FLAG_NONE;   // the geometry flags decide
    }
    std::vector<OptixTraversableHandle> blas(scene.blasList.size(), 0);
    for (size_t b = 0; b < scene.blasList.size(); ++b)
        if (!buildTris(scene.blasList[b].tris, nullptr, blas[b])) return false;
    for (size_t k = 0; k < scene.instances.size(); ++k) {
        const MeshInstance& mi = scene.instances[k];
        if (mi.blasId < 0 || mi.blasId >= (int)blas.size() || !blas[(size_t)mi.blasId]) continue;
        place(blas[(size_t)mi.blasId], mi.toWorld, (unsigned)k + 1, kHitTri, mi.motion >= 0 ? kMaskInstant : kMaskStill);
    }
    // The custom primitives (`renderBuild`: the render build tests them in its intersection program): spheres,
    // isosurfaces, curve segments, a build input each in one geometry AS, in that order (the device's
    // dOtKindOfInput), each box the scene's tree boxes the primitive in (Scene::primBox), padded for the float
    // it is stored in. Placed on the custom records (kHitCustom, a build input each).
    if (renderBuild) {
        const size_t nT = scene.tris.size(), nS = scene.spheres.size(), nI = scene.implicits.size(),
                     nC = scene.curveSegs.size();
        // A box as OptiX takes it: in float, padded by a rounding of its coordinates' size so it still holds
        // its primitive.
        auto toOptix = [](const Aabb& b) {
            const double pad = 1e-6 * (std::fabs(b.lo.x) + std::fabs(b.lo.y) + std::fabs(b.lo.z) + std::fabs(b.hi.x) +
                                       std::fabs(b.hi.y) + std::fabs(b.hi.z)) + 1e-7;
            return OptixAabb{(float)(b.lo.x - pad), (float)(b.lo.y - pad), (float)(b.lo.z - pad),
                             (float)(b.hi.x + pad), (float)(b.hi.y + pad), (float)(b.hi.z + pad)};
        };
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
            m.gas.push_back(std::move(out));
            static_assert(kHitCustomKinds == 3, "a record for each kind of custom primitive there may be");
            place(h, Affine::identity(), (unsigned)scene.instances.size() + 1, kHitCustom);
            inst.back().flags = OPTIX_INSTANCE_FLAG_NONE;   // the geometry flags above decide
        }
        // The movers -- every primitive that moves or deforms, of any kind -- each boxed over the whole
        // interval (Scene::moverBoxes), in a geometry AS of their own that only a query with a time sees
        // (kMaskTimed), tested where its time has them by the movers' intersection program (the CUDA walk's
        // dIntersectTriNow and dIntersectOtherNow). Any-hit on, as for the curves: a moving soft fibre too.
        if (scene.hasMotion()) {
            std::vector<int> others, prims;
            std::vector<Aabb> otherBox, sweep;
            scene.movingOthers(others, otherBox);
            scene.moverBoxes(0.0, 1.0, others, otherBox, sweep, prims);
            if (!prims.empty()) {
                std::vector<OptixAabb> moverBoxes;
                moverBoxes.reserve(sweep.size());
                for (const Aabb& b : sweep) moverBoxes.push_back(toOptix(b));
                DevBuf buf;
                if (!buf.upload(moverBoxes.data(), moverBoxes.size() * sizeof(OptixAabb), err)) return false;
                if (!m.movers.upload(prims.data(), prims.size() * sizeof(int), err)) return false;
                m.nMovers = (unsigned)prims.size();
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
                m.gas.push_back(std::move(out));
                place(h, Affine::identity(), (unsigned)scene.instances.size() + 2, kHitMover, kMaskTimed);
                inst.back().flags = OPTIX_INSTANCE_FLAG_NONE;
            }
        }
    }
    if (inst.empty()) {
        err = "the scene has nothing to trace";
        return false;
    }
    if (!m.instances.upload(inst.data(), inst.size() * sizeof(OptixInstance), err)) return false;
    OptixBuildInput in{};
    in.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    in.instanceArray.instances = m.instances.p;
    in.instanceArray.numInstances = (unsigned)inst.size();
    OptixTraversableHandle top = 0;
    if (!buildAccel(ctx, &in, 1, m.ias, top, err)) return false;
    m.top = top;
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
