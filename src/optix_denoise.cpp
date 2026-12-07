// OptiX's temporal denoiser: see optix_denoise.h.
// The normal guide is world space: optix_types.h says so for every model but the legacy LDR/HDR
// ones, and NVIDIA recommends it for them all on R535+ drivers (optix_host.h's older note asking
// camera space of the temporal models predates that).
#ifndef NOMINMAX
#define NOMINMAX   // optix_stubs.h brings <windows.h>, whose min/max macros would eat std::max
#endif
#include "optix_denoise.h"
#include "optix_core.h"
#include "optix_util.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace optixdn {

using optixcore::check;
using optixcore::DevBuf;

namespace {
OptixImage2D image(const DevBuf& b, int W, int H, OptixPixelFormat f, unsigned pixelBytes) {
    OptixImage2D im{};
    im.data = b.p;
    im.width = (unsigned)W;
    im.height = (unsigned)H;
    im.pixelStrideInBytes = pixelBytes;
    im.rowStrideInBytes = pixelBytes * (unsigned)W;
    im.format = f;
    return im;
}
}  // namespace

struct Temporal::Impl {
    OptixDeviceContext ctx = nullptr;
    OptixDenoiser den = nullptr;
    int W = 0, H = 0;
    OptixDenoiserSizes sizes{};
    DevBuf state, scratch, intensity;
    DevBuf color, albedo, normal, flow, out, prevOut, guideA, guideB;
    bool havePrev = false;

    ~Impl() { release(); if (ctx) optixDeviceContextDestroy(ctx); }

    void release() {
        if (den) { optixDenoiserDestroy(den); den = nullptr; }
        for (DevBuf* b : {&state, &scratch, &intensity, &color, &albedo, &normal, &flow, &out, &prevOut,
                          &guideA, &guideB})
            b->release();
        W = H = 0;
        havePrev = false;
    }

    bool setup(int w, int h, std::string& err) {
        release();
        if (!ctx) {
            OptixDeviceContextOptions o{};
            if (!check(optixDeviceContextCreate(nullptr, &o, &ctx), "optixDeviceContextCreate", err))   // the current context
                return false;
        }
        OptixDenoiserOptions o{};
        o.guideAlbedo = 1;
        o.guideNormal = 1;
        o.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;
        if (!check(optixDenoiserCreate(ctx, OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV, &o, &den), "optixDenoiserCreate", err) ||
            !check(optixDenoiserComputeMemoryResources(den, (unsigned)w, (unsigned)h, &sizes),
                   "optixDenoiserComputeMemoryResources", err))
            return false;
        const size_t scratchBytes = std::max(sizes.withoutOverlapScratchSizeInBytes, sizes.computeIntensitySizeInBytes);
        const size_t px = (size_t)w * (size_t)h;
        if (!state.alloc(sizes.stateSizeInBytes, err) || !scratch.alloc(scratchBytes, err) ||
            !intensity.alloc(sizeof(float), err) || !color.alloc(px * 12, err) || !albedo.alloc(px * 12, err) ||
            !normal.alloc(px * 12, err) || !flow.alloc(px * 8, err) || !out.alloc(px * 12, err) ||
            !prevOut.alloc(px * 12, err) || !guideA.alloc(px * sizes.internalGuideLayerPixelSizeInBytes, err) ||
            !guideB.alloc(px * sizes.internalGuideLayerPixelSizeInBytes, err))
            return false;
        if (!check(optixDenoiserSetup(den, nullptr, (unsigned)w, (unsigned)h, state.p, state.bytes, scratch.p,
                                      scratch.bytes),
                   "optixDenoiserSetup", err))
            return false;
        W = w; H = h;
        return true;
    }
};

Temporal::Temporal() : impl_(new Impl) {}
Temporal::~Temporal() { delete impl_; }

bool Temporal::denoise(float* color, const float* albedo, const float* normal, const float* motionBack,
                       int W, int H, std::string& err) {
    if (!optixcore::init(err)) return false;
    Impl& m = *impl_;
    if (W != m.W || H != m.H || !m.den)
        if (!m.setup(W, H, err)) return false;
    const size_t px = (size_t)W * (size_t)H;
    const auto up = [&](const DevBuf& d, const float* s, size_t bytes) {
        return cudaMemcpy(d.as<void>(), s, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    if (!up(m.color, color, px * 12) || !up(m.albedo, albedo, px * 12) || !up(m.normal, normal, px * 12) ||
        !up(m.flow, motionBack, px * 8)) {
        err = "cudaMemcpy to the device failed";
        return false;
    }
    const OptixImage2D in = image(m.color, W, H, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    if (!check(optixDenoiserComputeIntensity(m.den, nullptr, &in, m.intensity.p, m.scratch.p, m.scratch.bytes),
               "optixDenoiserComputeIntensity", err))
        return false;
    OptixDenoiserParams p{};
    p.hdrIntensity = m.intensity.p;
    p.blendFactor = 0.0f;
    p.temporalModeUsePreviousLayers = m.havePrev ? 1u : 0u;
    // OptiX's flow runs from the previous frame to this one; ours points back, so it is negated.
    // FTRACE_OPTIX_FLOWMUL="x,y" (diagnostic) overrides the two factors, to measure a convention.
    p.flowMulX = -1.0f;
    p.flowMulY = -1.0f;
    if (const char* fm = std::getenv("FTRACE_OPTIX_FLOWMUL")) {
        float x = 0.0f, y = 0.0f;
        if (std::sscanf(fm, "%f,%f", &x, &y) == 2) { p.flowMulX = x; p.flowMulY = y; }
    }
    OptixDenoiserGuideLayer g{};
    g.albedo = image(m.albedo, W, H, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    g.normal = image(m.normal, W, H, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    g.flow = image(m.flow, W, H, OPTIX_PIXEL_FORMAT_FLOAT2, 8);
    const unsigned gp = (unsigned)m.sizes.internalGuideLayerPixelSizeInBytes;
    g.previousOutputInternalGuideLayer = image(m.guideA, W, H, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, gp);
    g.outputInternalGuideLayer = image(m.guideB, W, H, OPTIX_PIXEL_FORMAT_INTERNAL_GUIDE_LAYER, gp);
    OptixDenoiserLayer L{};
    L.input = in;
    L.previousOutput = m.havePrev ? image(m.prevOut, W, H, OPTIX_PIXEL_FORMAT_FLOAT3, 12) : in;
    L.output = image(m.out, W, H, OPTIX_PIXEL_FORMAT_FLOAT3, 12);
    L.type = OPTIX_DENOISER_AOV_TYPE_BEAUTY;
    if (!check(optixDenoiserInvoke(m.den, nullptr, &p, m.state.p, m.state.bytes, &g, &L, 1, 0, 0, m.scratch.p,
                                   m.scratch.bytes),
               "optixDenoiserInvoke", err))
        return false;
    if (cudaMemcpy(color, m.out.as<void>(), px * 12, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "cudaMemcpy from the device failed";
        return false;
    }
    std::swap(m.out, m.prevOut);      // this result is the next frame's previous output
    std::swap(m.guideA, m.guideB);    // and its internal guide, the next frame's previous one
    m.havePrev = true;
    return true;
}

}  // namespace optixdn
