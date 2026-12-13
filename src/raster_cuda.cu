// raster_cuda.cu — GPU (CUDA) backend for the solid-shaded PREVIEW rasterizer. See
// raster_cuda.h for the scope and rationale.
//
// Pipeline (device twin of raster.h's deferred-visibility CPU rasterizer):
//
//   HOST  upload():  bake the world-space raster::PTri list + preview lights into POD
//                    device arrays (float3), once. Reused for every camera of a flyby.
//
//   Pass A  kProject  (1 thread / input triangle): transform to camera space, then either
//                     (rectilinear) near-plane clip (Sutherland-Hodgman against z=zn) and
//                     project the resulting fan into up to TWO screen sub-triangles, or
//                     (fisheye/panoramic) apply the same angular projRadius() lens map the
//                     real camera uses, reject-culling any triangle touching the rear pole
//                     and emitting ONE sub-triangle. Written to fixed slots [2*i], [2*i+1].
//                     The clip runs entirely in registers (the 8 in/out cases enumerate to
//                     at most 4 named vertices — no dynamically indexed local arrays, so
//                     nothing spills to local memory), sub-triangles that would be culled
//                     by rasterization anyway (empty clamped bbox / degenerate area — the
//                     exact setupSlot predicates) are dropped before storing anything,
//                     and validity/clear/clipped bits live in a DENSE per-slot `flags`
//                     array so invalidation is a coalesced 4-byte store per slot. Output
//                     is SPLIT per consumer: a 36B DGeo (screen geometry) always, plus a
//                     120B DAttr (shading attributes) ONLY for near-clipped slots — for
//                     unclipped slots the attributes are bit-verbatim DPTri fields, so
//                     the shade/clear passes read the source triangle instead and the
//                     projector skips those stores entirely.
//
//   Pass B  kClassify + kRasterSmall/Med/Large: bin every valid slot by clamped bbox
//                     pixel count, then rasterize each bin at a matching parallel width
//                     (small: 1 thread walks the bbox; medium: a warp strides the rows;
//                     large: a whole block strides the rows), packing (1/depth, slotIdx)
//                     into a 64-bit visibility buffer with a single atomicMax. Nearest
//                     surface (largest 1/depth) wins per pixel, in any scheduling order,
//                     so the binning is bit-identical to the old 1-thread-per-slot kernel
//                     while a screen-filling quad no longer serializes on one thread.
//                     Dead slots are skipped via the dense 4-byte `flags` probe (8 slots
//                     per 32-byte sector); live ones read only the dense 36B DGeo.
//                     The raster kernels read their bin count from device memory
//                     (small: upper-bound 1:1 grid; med/large: warp-/block-level
//                     ticket queues), so the host never reads the counts back and
//                     the whole frame enqueues without a mid-frame wait.
//
//   Pass C  kShade    (1 thread / pixel): decode the winning slot, recompute barycentrics
//                     at the pixel centre, interpolate world pos/normal, and shade once
//                     (the same ambient + Σ weighted N·L + headlight model as the CPU).
//                     Writes an HDR accum buffer + a 1/depth hit key + an emitter mask.
//
//   Pass D  kLumHist1/2 + kToneMap: the exposure/tonemap tail, ON the device (twin of
//                     raster::exposeAndEncodeT). The p99 auto-exposure anchor is found
//                     EXACTLY without sorting: qualifying luminances are non-negative
//                     floats, and non-negative IEEE floats order identically to their
//                     bit patterns, so two 65536-bin histogram rounds (top 16 bits, then
//                     low 16 bits within the winning bin) locate the same k-th order
//                     statistic the host's nth_element selects. kToneMap then applies
//                     the anchor and the highlight shoulder in DOUBLE precision using
//                     explicit round-to-nearest intrinsics (__dmul_rn/__dadd_rn/__dsub_rn/
//                     __ddiv_rn — no FMA contraction)
//                     and encodes through the shared raster::srgbLut8() table, so the
//                     IEEE operation sequence — and therefore every output byte — is
//                     the host tail's. Only the finished W*H*3 RGB8 image is downloaded
//                     (~4MB) instead of the ~26MB of HDR buffers the host tail needed.
//
// Everything geometric on the device runs in single precision (float): this is a
// solid-shaded preview, float is amply accurate for the geometry/shading, and it halves
// the per-slot and buffer memory. The exposure/tonemap that must match the host tail
// byte-for-byte runs in double precision on-device (Pass D above).
//
// Portable CUDA/HIP host runtime surface (mirrors render_cuda.cu): only the host runtime
// API is vendor-specific; the device language used here (grid-stride loops, atomicMax on
// unsigned long long, __float_as_uint) is identical under nvcc and hipcc.
#if defined(FTRACE_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
  #include <hip/hip_runtime.h>
  #define cudaError_t             hipError_t
  #define cudaSuccess             hipSuccess
  #define cudaGetDeviceCount      hipGetDeviceCount
  #define cudaMalloc              hipMalloc
  #define cudaMemcpy              hipMemcpy
  #define cudaMemcpyHostToDevice  hipMemcpyHostToDevice
  #define cudaMemcpyDeviceToHost  hipMemcpyDeviceToHost
  #define cudaMemset              hipMemset
  #define cudaFree                hipFree
  #define cudaMallocHost          hipHostMalloc
  #define cudaFreeHost            hipHostFree
  #define cudaGetLastError        hipGetLastError
  #define cudaDeviceSynchronize   hipDeviceSynchronize
  #define cudaGetErrorString      hipGetErrorString
  #define cudaEvent_t             hipEvent_t
  #define cudaEventCreate         hipEventCreate
  #define cudaEventRecord         hipEventRecord
  #define cudaEventSynchronize    hipEventSynchronize
  #define cudaEventElapsedTime    hipEventElapsedTime
  #define cudaEventDestroy        hipEventDestroy
  // NOTE: kRasterMed's ticket broadcast uses __shfl_sync (32-wide). No alias on
  // purpose: a HIP build fails loudly there instead of silently mis-broadcasting on
  // wave64 GPUs — port it to a wave-size-aware __shfl if HIP is ever actually built.
#else
  #include <cuda_runtime.h>
#endif

// --- Optional CUDA <-> Direct3D 11 interop (zero-copy present) ----------------------
// When the live window is presenting with D3D11 (see livewindow.cpp), the tonemap can
// write its RGBA8 bytes STRAIGHT into the texture D3D samples, so the finished frame
// never crosses the PCIe bus or touches host memory at all. Windows + real CUDA only:
// a HIP build or a non-Windows host simply omits the extra entry points and keeps the
// download path (renderFrameToTarget then reports failure and the caller falls back).
#if defined(_WIN32) && !defined(FTRACE_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
  #define FTRACE_D3D11_INTEROP 1
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
  #include <d3d11.h>
  #include <cuda_d3d11_interop.h>
#endif

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>

#include "raster_cuda.h"
#include "camera.h"    // Camera, CAM_RECTILINEAR
#include "pattern_device.cuh"   // DPattern / DPatEnvT / dPatternEval — shared with render_cuda.cu
#include "curvature.h"          // triMeanCurvatureS: `curv` per pixel (dRasterCurv)
#include "stochtile.h"          // O7: the host/device-shared histogram-preserving tiling operator

namespace raster_cuda {

// ---------------------------------------------------------------------------
// POD device structs (float). One preview triangle, one distilled light, the camera
// frame, and a projected/clipped screen sub-triangle.
struct DPTri {
    float3 p0, p1, p2;
    float3 n0, n1, n2;
    float3 color;
    float2 uv0, uv1, uv2;   // per-vertex texture coords (only meaningful when tex >= 0)
    int    tex;             // bound skin texture index, or -1 (use flat `color`)
    float  triplanarScale;  // >0: sample the skin by world triplanar instead of UV
    // Flags, a byte each in one word: emissive; a see-through transmissive surface (handled by
    // the clear pass); per-vertex colours meaningful (vc0..vc2); PTri::patOwnSide, its patterns
    // see the surface's own side.
    unsigned char emissive, clear, hasVcol, patOwnSide;
    float3 clearTint;       // its per-crossing RGB transmittance (raster.h clearTintOf)
    // Per-vertex colour (linear RGB). kShade already recomputes this pixel's barycentrics to
    // recover position/normal/UV, so the colour rides along for free -- no extra device
    // buffer, unlike the host G-buffer which had to grow a channel because its shade pass is
    // deferred and has only the buffer.
    float3 vc0, vc1, vc2;
    int    normalTex;       // tangent-space normal map, or -1
    float  normalStrength;  // XY scale applied to the sampled tangent-space normal
    int    reflectPat;      // scalar `pattern` scaling the albedo, or -1
    int    emitPat;         // scalar `pattern` masking the emission, or -1
    int    mix;             // index into the DMix table for a per-hit mix, else -1
    float  tanSign;         // the normal map's frame handedness (host: PTri::tanSign)
    // RASTER-PBR (host twin: raster.h PShade). `rough < 0` = no specular lobe, which shades
    // byte-for-byte as before, so every diffuse scene is untouched. `f0` is normal-incidence
    // reflectance -- for a metal preset that IS its measured reflectance, which is why a gold
    // highlight must come out gold.
    float  rough;
    float3 f0;
    int    roughPat;        // `roughness pattern:`, or -1
    int    roughTex;        // `roughness texture:`, or -1
};

// Device twin of raster.h's PMix: the LOSING half of a two-child `mix` whose blend is
// driven per hit by `weight_map pattern:` / `weight_map texture:`. kShade evaluates the
// mask at the shaded point and, below the 0.5 threshold, swaps these fields in over the
// ones it unpacked from the triangle — the same hard threshold the CPU preview and
// -mode W's mixResolveDominant() use, so all three agree on where the boundary falls.
//
// `emissive` and `clear` are deliberately absent: both are decided per TRIANGLE in
// kProject (they steer visibility, the see-through pass and the auto-exposure anchor,
// none of which is a per-pixel decision here), so a mix takes them from its child 0.
struct DMix {
    int    weightPat;       // device pattern index driving child 0's share, or -1
    int    weightTex;       // ...or a scalar texture index, or -1
    float3 color;
    int    tex;
    float  triplanarScale;
    int    normalTex;
    float  normalStrength;
    int    reflectPat;
    int    emitPat;
    float  rough;           // RASTER-PBR: a mix child carries its own lobe, or -1 for none
    float3 f0;
    int    roughPat;
    int    roughTex;
};

// A device image texture (linear RGB), mirroring raster.h's use of Texture::sampleRgb /
// sampleRgbTriplanar for the solid preview. All textures' texels are flattened into one
// shared device array; `offset` is this texture's first texel. `valid`=0 => sample gray.
struct DTex {
    int w, h;
    int filter;   // 0 = nearest, 1 = bilinear
    int wrap;     // 0 = repeat, 1 = clamp, 2 = mirror
    int offset;   // start index into the shared texel array
    int valid;    // w > 0 && h > 0 && texels present
    // Base of the shared texel array. Redundant with the `texels` argument every sampler
    // already takes, but the pattern VM (pattern_device.cuh) reaches a texture through the
    // member hook below and has no second parameter to hand it — so the pointer is carried
    // per record. It is patched in after the texel array is allocated (upload()).
    const float3* texels;
    // O7 stochastic tiling. The Gaussianized planes this backend needs — RGB (for the skin
    // colour and normal maps) and gray (for `tex:`) — live end to end in ONE shared float
    // pool, exactly like the texels, so a stochastic texture costs one extra offset here:
    //
    //   [ gaussRgb 3n | lutRgb 3L | gaussGray n | lutGray L ]     n = w*h, L = STOCH_LUT_N
    //
    // The layout is derivable from w/h alone, so no second offset is needed. `stochPool` is
    // the device base, patched in with `texels` for the same reason (patScalarAt takes no
    // pool argument). The COEFFICIENT planes are not uploaded: this backend shades from
    // linear RGB and never evaluates a reflectance spectrum.
    StochTile    stoch;
    int          stochOff;    // first float of this texture's slice, or -1
    const float* stochPool;
    __device__ const float* stochBase() const {
        return (stoch.on && stochOff >= 0 && stochPool) ? stochPool + stochOff : nullptr;
    }
    // The pattern VM's `tex:` hook. Mirrors the host's Texture::scalarAt (the mean of the
    // three linear channels at (u,v)); defined out of line below, next to dSampleRgb.
    __device__ double patScalarAt(double u, double v) const;
};

// Host twin: raster::PLight (0.368.0: calibrated -- colour, strength, 1/d^2, source size).
struct DLight {
    float3 pos, dir;
    int    kind;              // raster::PLight::Kind: 0 point, 1 spot, 2 one-sided area, 3 sun
    float  cosInner, cosOuter;
    float3 rgb;               // intensity (area: along its normal) / sun: irradiance
    float  size;              // source radius / sun: angular radius (rad)
    float3 face;              // an aimed area light's face (raster::PLight::face), else zero
};
// Host twin: raster::PreviewLight's environment (kEnvW / kEnvH / kEnvLevels, sh, fill, envSpec).
constexpr int kPrevEnvW = 64, kPrevEnvH = 32, kPrevEnvLevels = 6;
constexpr int kPrevBgW = 256, kPrevBgH = 128;       // host twin: raster::kBgW / kBgH
struct DPrevEnv {
    float3 sh[9];             // E(N)/pi as order-2 SH
    float  fill;              // faint headlight
    float  lvRough[kPrevEnvLevels];
    const float3* spec;       // kPrevEnvLevels pre-blurred maps, or null
    const float3* bg;         // host twin: PreviewLight::envBg (kPrevBgW x kPrevBgH), or null
    int    boxProj;           // box-projected lookups (host twin: PreviewLight::lookupDir)
    float3 boxLo, boxHi, probePos;
};

struct DCam {
    float3 eye, u, v, w;   // right, up, forward (orthonormal)
    float  tanHalfX, tanHalfY;
    int    projection;     // CAM_RECTILINEAR (0) or a fisheye/panoramic lens map
    float  rEdge;          // image radius at the vertical film edge (angular projections)
    // O8 stage 2: Camera::footprintPerDist(1) — the world-space diameter of the surface
    // patch ONE PIXEL stands for at unit distance, head-on. kShade turns it into the
    // per-pixel `fw` a pattern sees, so fnoise() band-limits itself in the preview too.
    // The preview is 1 sample per pixel with no jitter at all, so it is the single most
    // alias-prone view in the renderer and wants this most.
    float  fwPerDist;
};

// A projected screen sub-triangle, SPLIT into what each pass actually reads:
//
//   DGeo  (36B, one per slot, always written): the screen-space geometry — the ONLY
//         thing the classify/raster passes touch, kept dense so their per-slot reads
//         cover 2 cache sectors instead of scattering across a fat combined record.
//   DAttr (120B, one per slot, written ONLY for near-plane-CLIPPED slots): the shading
//         attributes. For every unclipped slot these are bit-verbatim copies of the
//         source DPTri's fields (the projection chain never does arithmetic on them),
//         so kShade/kClear read them straight from tris[slot >> 1] instead — which
//         lets kProject skip ~120B of stores per slot for the overwhelming majority
//         of triangles. Only slots holding lerped (clipped) vertices store a DAttr,
//         marked by kSlotClipped in the flags array.
//
// Validity/clear/clipped bits live in a dense per-slot `flags` int array: the
// classify/clear passes probe every slot each frame, and a dense 4-byte probe touches
// 8 slots per 32B sector — and kProject's per-frame slot invalidation is coalesced.
struct DGeo {
    float sx0, sy0, invd0;
    float sx1, sy1, invd1;
    float sx2, sy2, invd2;
};
struct DAttr {
    float3 wp0, wn0; float2 uv0;
    float3 wp1, wn1; float2 uv1;
    float3 wp2, wn2; float2 uv2;
    float3 color;
    int    tex;             // skin texture index, or -1
    float  triplanarScale;  // >0: sample by world triplanar instead of UV
    int    emissive;
    int    normalTex;       // tangent-space normal map, or -1
    float  normalStrength;
    int    reflectPat;      // scalar `pattern` scaling the albedo, or -1
    int    emitPat;         // scalar `pattern` masking the emission, or -1
    float  rough;           // RASTER-PBR: carried through the near clip like every other slot
    float3 f0;
    int    roughPat;
    int    roughTex;
};
// Per-slot flags array values (kProject writes, classify/raster/shade/clear probe).
constexpr int kSlotValid   = 1;   // bit0: slot holds a projected sub-triangle
constexpr int kSlotClear   = 2;   // bit1: see-through transmissive surface
constexpr int kSlotClipped = 4;   // bit2: verts were lerped by the near clip -> attrs in DAttr
// bit3: the whole source triangle faces away from the eye, so its shading normals must be
// negated ("two-sided"). Decided ONCE per triangle in kProject and carried here rather than
// re-tested per pixel: the per-pixel test on the interpolated normal inverts a 1-px band at
// every silhouette, where dot(N,V) grazes through zero on a genuinely front-facing surface.
// Kept as a flag (not baked into the stored normals) because an unclipped slot has no DAttr
// record at all — kShade reads its attributes bit-verbatim from the source DPTri.
constexpr int kSlotBack    = 8;

// A camera-space vertex carrying the interpolated attributes (mirrors raster::VtxCS).
struct DVtxCS { float x, y, z; float3 wpos, wn; float2 uv; };

// The pattern environment for this backend: preview textures are flat linear-RGB DTex
// records (not render_cuda's spectral DTextures), so the shared VM is instantiated on DTex.
using DPatEnv = DPatEnvT<DTex>;

// ---------------------------------------------------------------------------
// Device vector helpers (self-contained; no host header is __device__-annotated).
__host__ __device__ inline float3 mk(float x, float y, float z) { return make_float3(x, y, z); }
__device__ inline float3 operator+(float3 a, float3 b) { return mk(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ inline float3 operator-(float3 a, float3 b) { return mk(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ inline float3 operator*(float3 a, float s)  { return mk(a.x*s, a.y*s, a.z*s); }
__device__ inline float  dot3(float3 a, float3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ inline float3 cross3(float3 a, float3 b) {
    return mk(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
__device__ inline float3 normalize3(float3 a) {
    float L = sqrtf(dot3(a, a));
    return (L > 1e-12f) ? a * (1.0f / L) : a;
}

// spotFalloff (smoothstep between the inner/outer cone cosines) — mirrors scene.h.
__device__ inline float spotFalloffD(float ct, float cosInner, float cosOuter) {
    if (ct >= cosInner) return 1.0f;
    if (ct <= cosOuter) return 0.0f;
    float t = (ct - cosOuter) / (cosInner - cosOuter);
    return t * t * (3.0f - 2.0f * t);
}

// World -> camera space for one vertex (mirrors raster::projectRange's toCS).
__device__ inline DVtxCS toCS(const DCam& cam, float3 P, float3 Nn, float2 UV) {
    float3 d = P - cam.eye;
    DVtxCS c; c.x = dot3(d, cam.u); c.y = dot3(d, cam.v); c.z = dot3(d, cam.w);
    c.wpos = P; c.wn = Nn; c.uv = UV; return c;
}

// Linear interpolation of two camera-space vertices (near-plane clip).
__device__ inline DVtxCS lerpVtx(const DVtxCS& a, const DVtxCS& b, float s) {
    DVtxCS r;
    r.x = a.x + (b.x - a.x)*s; r.y = a.y + (b.y - a.y)*s; r.z = a.z + (b.z - a.z)*s;
    r.wpos = a.wpos + (b.wpos - a.wpos)*s; r.wn = a.wn + (b.wn - a.wn)*s;
    r.uv = make_float2(a.uv.x + (b.uv.x - a.uv.x)*s, a.uv.y + (b.uv.y - a.uv.y)*s);
    return r;
}

// Atomic multiplicative update on a float (order-independent product accumulation for the
// see-through clear pass, where several clear fragments may cover the same pixel). CAS loop.
__device__ inline void atomicMulF(float* addr, float val) {
    unsigned int* ua = (unsigned int*)addr;
    unsigned int old = *ua, assumed;
    do {
        assumed = old;
        float f = __uint_as_float(assumed) * val;
        old = atomicCAS(ua, assumed, __float_as_uint(f));
    } while (old != assumed);
}

// Wrap a texel index into [0,n) per the texture's wrap mode (mirrors Texture::wrapIndex).
__device__ inline int wrapIdxD(int i, int n, int wrap) {
    if (wrap == 1) return (i < 0) ? 0 : (i >= n ? n - 1 : i);        // clamp
    if (wrap == 2) {                                                 // mirror
        int period = 2 * n;
        int m = ((i % period) + period) % period;
        return (m < n) ? m : (period - 1 - m);
    }
    int m = i % n; return (m < 0) ? m + n : m;                       // repeat
}

// Sample a device texture's LINEAR RGB at (u,v). Exact device twin of Texture::sampleRgb:
// nearest or bilinear, v flipped (v=0 => bottom row), with the texture's wrap mode.
__device__ inline float3 dSampleRgb(const DTex* meta, const float3* texels, int ti,
                                    float u, float v) {
    const DTex& t = meta[ti];
    if (!t.valid) return mk(0.5f, 0.5f, 0.5f);
    if (const float* sb = t.stochBase()) {   // O7 — twin of Texture::sampleRgb's branch
        const size_t n = (size_t)t.w * t.h;
        double o[3];
        stochSample(t.stoch, sb, sb + 3 * n, 3, t.w, t.h, t.filter, (double)u, (double)v, o);
        return mk((float)o[0], (float)o[1], (float)o[2]);
    }
    const float3* px = texels + t.offset;
    if (t.filter == 0) {   // nearest
        int x = wrapIdxD((int)floorf(u * t.w), t.w, t.wrap);
        int y = wrapIdxD((int)floorf((1.0f - v) * t.h), t.h, t.wrap);
        return px[(size_t)y * t.w + x];
    }
    float tu = u * t.w - 0.5f;
    float tv = (1.0f - v) * t.h - 0.5f;
    float flx = floorf(tu), fly = floorf(tv);
    float fx = tu - flx, fy = tv - fly;
    int x0 = wrapIdxD((int)flx, t.w, t.wrap), x1 = wrapIdxD((int)flx + 1, t.w, t.wrap);
    int y0 = wrapIdxD((int)fly, t.h, t.wrap), y1 = wrapIdxD((int)fly + 1, t.h, t.wrap);
    float3 c00 = px[(size_t)y0 * t.w + x0], c10 = px[(size_t)y0 * t.w + x1];
    float3 c01 = px[(size_t)y1 * t.w + x0], c11 = px[(size_t)y1 * t.w + x1];
    float3 a = c00 * (1.0f - fx) + c10 * fx;
    float3 b = c01 * (1.0f - fx) + c11 * fx;
    return a * (1.0f - fy) + b * fy;
}

// The pattern VM's `tex:` hook (declared with DTex). Mirrors Texture::scalarAt — the mean
// of the three linear channels at (u,v) — using the same sampler the skin path uses, so a
// `tex:` node inside a pattern reads exactly the texels a bound skin would.
__device__ inline double DTex::patScalarAt(double u, double v) const {
    if (!valid || !texels) return 0.5;
    // O7: the GRAY plane, not the mean of the three stochastic colour channels — the host's
    // scalarAt gives the scalar its own rank transform, and this has to be the same map.
    if (const float* sb = stochBase()) {
        const size_t n = (size_t)w * h;
        const float* gg = sb + 3 * n + 3 * STOCH_LUT_N;
        double o[1];
        stochSample(stoch, gg, gg + n, 1, w, h, filter, u, v, o);
        return o[0];
    }
    // dSampleRgb indexes meta[ti] and offsets texels itself; this record IS meta[ti] and
    // `texels` is the shared base, so passing (this, texels, 0) samples exactly this map.
    float3 c = dSampleRgb(this, texels, 0, (float)u, (float)v);
    return ((double)c.x + (double)c.y + (double)c.z) * (1.0 / 3.0);
}

// Tangent-space normal at (u,v) — device twin of Texture::sampleNormalTS (C6). The map
// stores an encoded normal: linear RGB in [0,1] remapped to [-1,1]^3 and normalized. The
// caller rotates the result into world space with the triangle's TBN frame.
__device__ inline float3 dSampleNormalTS(const DTex* meta, const float3* texels, int ti,
                                         float u, float v) {
    float3 c = dSampleRgb(meta, texels, ti, u, v);
    float3 n = mk(2.0f * c.x - 1.0f, 2.0f * c.y - 1.0f, 2.0f * c.z - 1.0f);
    float l = sqrtf(dot3(n, n));
    return (l > 1e-12f) ? n * (1.0f / l) : mk(0.0f, 0.0f, 1.0f);
}

// Triplanar (box) projection of the LINEAR RGB albedo at a world hit — device twin of
// Texture::sampleRgbTriplanar. |n|^4 componentwise axis blend of the three world planes.
__device__ inline float3 dSampleRgbTri(const DTex* meta, const float3* texels, int ti,
                                       float3 p, float3 n, float scale) {
    float ax = fabsf(n.x), ay = fabsf(n.y), az = fabsf(n.z);
    float wx = ax*ax*ax*ax, wy = ay*ay*ay*ay, wz = az*az*az*az;
    float s = wx + wy + wz;
    if (s <= 0.0f) return dSampleRgb(meta, texels, ti, p.x * scale, p.y * scale);
    wx /= s; wy /= s; wz /= s;
    float3 c = mk(0, 0, 0);
    if (wx > 0.0f) c = c + dSampleRgb(meta, texels, ti, p.z * scale, p.y * scale) * wx;
    if (wy > 0.0f) c = c + dSampleRgb(meta, texels, ti, p.x * scale, p.z * scale) * wy;
    if (wz > 0.0f) c = c + dSampleRgb(meta, texels, ti, p.x * scale, p.y * scale) * wz;
    return c;
}

// Image radius for a ray at angle `th` from the optical axis (mirrors camera.h projRadius).
// The enum values (CAM_EQUIDISTANT..CAM_ORTHOGRAPHIC) come from camera.h, included above.
__device__ inline float projRadiusD(int proj, float th) {
    switch (proj) {
        case CAM_EQUIDISTANT:   return th;
        case CAM_EQUISOLID:     return 2.0f * sinf(0.5f * th);
        case CAM_STEREOGRAPHIC: return 2.0f * tanf(0.5f * th);
        case CAM_ORTHOGRAPHIC:  return sinf(th);
        default:                return tanf(th);            // CAM_RECTILINEAR
    }
}

// Project a camera-space vertex to the raster. Mirrors raster::projectVtx exactly: the
// rectilinear pinhole is the inverse of Camera::genRay; a fisheye/panoramic lens applies the
// same angular projRadius() map (so off-axis stretch matches). sx in [0,W], sy=0 at image
// top, invd=1/depth (camera-forward distance for rectilinear, ray length for angular).
__device__ inline void projectVtxG(const DCam& cam, const DVtxCS& v, int W, int H,
                                    float& sx, float& sy, float& invd,
                                    float3& wp, float3& wn, float2& uv) {
    float ndcx, ndcy, depth;
    if (cam.projection == CAM_RECTILINEAR) {
        ndcx = (v.x / v.z) / cam.tanHalfX;
        ndcy = (v.y / v.z) / cam.tanHalfY;
        depth = v.z;                                        // camera-forward distance
    } else {
        float len = sqrtf(v.x*v.x + v.y*v.y + v.z*v.z);
        float costh = (len > 1e-12f) ? v.z / len : 1.0f;
        costh = fminf(1.0f, fmaxf(-1.0f, costh));
        float th = acosf(costh);
        float rho = projRadiusD(cam.projection, th) / fmaxf(cam.rEdge, 1e-12f);
        float rhoDir = sqrtf(v.x*v.x + v.y*v.y);
        if (rhoDir < 1e-12f) { ndcx = 0.0f; ndcy = 0.0f; }
        else { ndcx = rho * v.x / rhoDir; ndcy = rho * v.y / rhoDir; }
        depth = len;                                        // ray length (angular lens)
    }
    sx = (ndcx * 0.5f + 0.5f) * W;
    sy = (0.5f - 0.5f * ndcy) * H;                          // +y (up) -> top of image
    invd = 1.0f / fmaxf(depth, 1e-9f);
    wp = v.wpos; wn = v.wn; uv = v.uv;
}

// ---------------------------------------------------------------------------
// Pass A: transform + project each input triangle into up to two slots. Rectilinear does a
// Sutherland-Hodgman near-plane clip + fan (up to 2 sub-triangles); a fisheye/panoramic lens
// instead rejects any triangle that reaches (nearly) behind the camera and projects the
// three vertices straight through the angular map into a single sub-triangle. This mirrors
// raster::projectRange's two branches exactly, so the GPU and CPU rasters agree per camera.
//
// The whole clip lives in REGISTERS: clipping a triangle against ONE plane yields at most
// four vertices, so the edge walk's eight in/out cases are enumerated explicitly into
// named locals (q0..q3) instead of dynamically-indexed staging arrays, which nvcc would
// spill to per-thread local memory — that spill traffic, times millions of triangles, was
// the bulk of this pass's cost. Each case emits the EXACT vertex sequence the array walk
// produced, so every stored float is unchanged.

// One projected vertex (screen x/y, 1/depth, world pos/normal, uv) — projectVtxG's
// outputs bundled so the fan pieces can be assembled from named registers.
struct PV { float sx, sy, invd; float3 wp, wn; float2 uv; };

__device__ inline PV projectPV(const DCam& cam, const DVtxCS& v, int W, int H) {
    PV p;
    projectVtxG(cam, v, W, H, p.sx, p.sy, p.invd, p.wp, p.wn, p.uv);
    return p;
}

// Near-plane crossing point of edge A->B (the old inline lerp, verbatim).
__device__ inline DVtxCS clipNear(const DVtxCS& A, const DVtxCS& B, float zn) {
    float s = (zn - A.z) / (B.z - A.z);
    return lerpVtx(A, B, s);
}

// Store one fan piece into slot `idx` — unless it could never touch a pixel. The bbox
// and degenerate-area predicates are setupSlot's EXACT arithmetic (kClear applies the
// same two rejections), so skipping the stores for off-screen / degenerate pieces is
// invisible to every downstream pass; the slot's flags simply stay 0. The shading
// attributes (DAttr) are stored ONLY when `clipped` — otherwise every attribute is a
// bit-verbatim copy of tris[idx >> 1]'s fields and the shade/clear passes read the
// source triangle directly.
__device__ inline void emitSlot(DGeo* geos, DAttr* attrs, int* flags, int idx,
                                const DPTri& t, int W, int H, bool clipped, bool back,
                                const PV& A, const PV& B, const PV& C) {
    float minx = floorf(fminf(A.sx, fminf(B.sx, C.sx)));
    float maxx = ceilf (fmaxf(A.sx, fmaxf(B.sx, C.sx)));
    float miny = floorf(fminf(A.sy, fminf(B.sy, C.sy)));
    float maxy = ceilf (fmaxf(A.sy, fmaxf(B.sy, C.sy)));
    int xlo = max(0, (int)minx), xhi = min(W - 1, (int)maxx);
    int ylo = max(0, (int)miny), yhi = min(H - 1, (int)maxy);
    if (xlo > xhi || ylo > yhi) return;
    float area = (B.sx - A.sx) * (C.sy - A.sy) - (B.sy - A.sy) * (C.sx - A.sx);
    if (fabsf(area) < 1e-9f) return;
    DGeo g;
    g.sx0 = A.sx; g.sy0 = A.sy; g.invd0 = A.invd;
    g.sx1 = B.sx; g.sy1 = B.sy; g.invd1 = B.invd;
    g.sx2 = C.sx; g.sy2 = C.sy; g.invd2 = C.invd;
    geos[idx] = g;
    if (clipped) {
        DAttr a;
        a.wp0 = A.wp; a.wn0 = A.wn; a.uv0 = A.uv;
        a.wp1 = B.wp; a.wn1 = B.wn; a.uv1 = B.uv;
        a.wp2 = C.wp; a.wn2 = C.wn; a.uv2 = C.uv;
        a.color = t.color; a.tex = t.tex; a.triplanarScale = t.triplanarScale;
        a.emissive = t.emissive;
        a.normalTex = t.normalTex; a.normalStrength = t.normalStrength;
        a.reflectPat = t.reflectPat; a.emitPat = t.emitPat;
        a.rough = t.rough; a.f0 = t.f0;          // RASTER-PBR: survive the near clip
        a.roughPat = t.roughPat; a.roughTex = t.roughTex;
        attrs[idx] = a;
    }
    flags[idx] = kSlotValid | (t.clear ? kSlotClear : 0) | (clipped ? kSlotClipped : 0)
               | (back ? kSlotBack : 0);
}

__global__ void kProject(const DPTri* tris, int nTris, DCam cam, int W, int H,
                         DGeo* geos, DAttr* attrs, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nTris) return;
    const DPTri& t = tris[i];
    // Invalidate both output slots up front (dense, coalesced — adjacent threads write
    // adjacent flag pairs).
    flags[2*i] = 0; flags[2*i+1] = 0;

    // Two-sided decision for the whole triangle (mirrors raster.h projectRange). A triangle
    // counts as back-facing only when ALL THREE vertices face away: a silhouette triangle
    // straddles the horizon and must keep its smooth normals, while geometry genuinely seen
    // from behind (outward-wound walls viewed from inside the box) has every vertex agreeing.
    const bool back = dot3(t.n0, cam.eye - t.p0) < 0.0f &&
                      dot3(t.n1, cam.eye - t.p1) < 0.0f &&
                      dot3(t.n2, cam.eye - t.p2) < 0.0f;

    // World -> camera space.
    DVtxCS c0 = toCS(cam, t.p0, t.n0, t.uv0);
    DVtxCS c1 = toCS(cam, t.p1, t.n1, t.uv1);
    DVtxCS c2 = toCS(cam, t.p2, t.n2, t.uv2);

    if (cam.projection != CAM_RECTILINEAR) {
        // Fisheye/panoramic: no near-plane clip. Reject the triangle if any vertex points
        // (nearly) backward (z <= -0.999*len), else project all three straight through the
        // angular lens map into ONE sub-triangle (slot [2*i]; [2*i+1] stays invalid).
        float l0 = sqrtf(c0.x*c0.x + c0.y*c0.y + c0.z*c0.z);
        if (c0.z <= -0.999f * l0) return;
        float l1 = sqrtf(c1.x*c1.x + c1.y*c1.y + c1.z*c1.z);
        if (c1.z <= -0.999f * l1) return;
        float l2 = sqrtf(c2.x*c2.x + c2.y*c2.y + c2.z*c2.z);
        if (c2.z <= -0.999f * l2) return;
        PV A = projectPV(cam, c0, W, H);
        PV B = projectPV(cam, c1, W, H);
        PV C = projectPV(cam, c2, W, H);
        emitSlot(geos, attrs, flags, 2*i, t, W, H, /*clipped=*/false, back, A, B, C);
        return;
    }

    // Rectilinear: Sutherland-Hodgman clip against the near plane z=zn, in registers.
    // The edge walk (e=0,1,2: emit A if inside, emit the crossing if the edge straddles)
    // emits, per in/out mask, exactly the sequences enumerated below.
    const float zn = 1e-3f;
    int mask = (c0.z > zn ? 1 : 0) | (c1.z > zn ? 2 : 0) | (c2.z > zn ? 4 : 0);
    if (mask == 0) return;                       // fully behind the near plane
    DVtxCS q0 = c0, q1 = c1, q2 = c2, q3 = c2;   // defaults; q3 only read when np == 4
    int np = 3;
    switch (mask) {
        case 7:                                                                  break; // [A0 A1 A2]
        case 1: q1 = clipNear(c0, c1, zn); q2 = clipNear(c2, c0, zn);            break; // [A0 X01 X20]
        case 2: q0 = clipNear(c0, c1, zn); q2 = clipNear(c1, c2, zn);            break; // [X01 A1 X12]
        case 4: q0 = clipNear(c1, c2, zn); q1 = c2; q2 = clipNear(c2, c0, zn);   break; // [X12 A2 X20]
        case 3: q2 = clipNear(c1, c2, zn); q3 = clipNear(c2, c0, zn); np = 4;    break; // [A0 A1 X12 X20]
        case 5: q1 = clipNear(c0, c1, zn); q2 = clipNear(c1, c2, zn); np = 4;    break; // [A0 X01 X12 A2]
        case 6: q0 = clipNear(c0, c1, zn); q3 = clipNear(c2, c0, zn); np = 4;    break; // [X01 A1 A2 X20]
    }

    // Fan: (q0,q1,q2) then, for a quad, (q0,q2,q3) — the array walk's k=1,2 pieces.
    // mask==7 means no vertex was lerped, so the slot's attributes are verbatim DPTri
    // fields and no DAttr store is needed; any other mask mixes in clip crossings.
    bool clipped = (mask != 7);
    PV A = projectPV(cam, q0, W, H);
    PV B = projectPV(cam, q1, W, H);
    PV C = projectPV(cam, q2, W, H);
    emitSlot(geos, attrs, flags, 2*i + 0, t, W, H, clipped, back, A, B, C);
    if (np == 4) {
        PV D = projectPV(cam, q3, W, H);
        emitSlot(geos, attrs, flags, 2*i + 1, t, W, H, clipped, back, A, C, D);
    }
}

// ---------------------------------------------------------------------------
// Pass B: rasterize each valid slot into the 64-bit visibility buffer. Each covered pixel
// packs (1/depth as float bits) << 32 | slotIdx; atomicMax keeps the nearest (largest
// 1/depth) surface. Mirrors fillTriangleG's barycentric coverage + perspective 1/depth.
// --- Watertight coverage: canonical edge functions (device twin of raster.h's EdgeFn) ---
//
// The old incremental normalized barycentrics were not watertight: two triangles sharing
// an edge seeded from different `xlo`, scaled by different 1/area and derived the third
// weight as 1-w0-w1, so they computed different values for the same shared edge — and a
// pixel centre landing exactly on it could be rejected by BOTH, leaving a crack. Instead
// the edge's endpoints are put in a canonical (lexicographic) order before the
// coefficients are formed, so both sharers build bitwise-identical P and Q-P, and the
// value is the plain cross product about P — dx*(py-Py) - dy*(px-Px) — evaluated directly
// so it never depends on where the span started. The winding sign sf = sign(area) * flip
// is folded into dx/dy; the two sharers always get opposite sf (consistent winding flips
// `flip`, inconsistent winding flips sign(area) instead), so their values are exact
// negatives and exactly one accepts. Exact zeros are broken by `tie`, likewise true for
// exactly one of the pair.
//
// Anchoring at P (instead of expanding to c + px*ex + py*ey) matters far more in float
// than in double: the expanded constant Px*Qy - Py*Qx is ~W*H in magnitude even for a
// short edge, and at 1080p its float ulp alone displaces the edge line by ~1e-3 px. That
// never cracks a shared EDGE — both sharers are displaced identically — but the three
// edges meeting at a shared VERTEX are perturbed independently, so a wide displacement
// leaves a sliver there that no triangle claims (measured: one stray pixel per frame on
// the cornell box's corners). Anchored at P every operand is a local offset and the
// displacement drops to the point where no such pixel appears.
// See the long comment on raster.h's EdgeFn for the full argument.
struct DEdge { float Px, Py, dx, dy; bool tie; };

__device__ inline DEdge makeEdgeD(float Px, float Py, float Qx, float Qy, float s) {
    float flip = 1.0f;
    if (Qx < Px || (Qx == Px && Qy < Py)) {                 // canonicalize the endpoint order
        float tx = Px; Px = Qx; Qx = tx;
        float ty = Py; Py = Qy; Qy = ty;
        flip = -1.0f;
    }
    const float sf = s * flip;
    DEdge e;
    e.Px  = Px;  e.Py = Py;
    e.dx  = sf * (Qx - Px);
    e.dy  = sf * (Qy - Py);
    e.tie = sf > 0.0f;
    return e;
}

// Evaluate the edge function, split into a per-row part and a per-pixel part.
//
// These MUST use the explicit round-to-nearest intrinsics rather than the natural
// `r - e.dy * (p - e.Px)`. nvcc defaults to -fmad=true and would contract that into an
// FMA, which evaluates dy*ax exactly and subtracts it from the ALREADY-ROUNDED r, leaving
// r's rounding residual behind: a pixel sitting exactly on the edge then comes out as
// ±0.5 ulp instead of 0. On its own that would still be harmless — the residual is
// antisymmetric, so one sharer would get + and the other −. What breaks is that the two
// sharers test the same edge under DIFFERENT indices (e0 for one triangle, e1 for the
// other, since the edge sits opposite a different vertex in each), and those are separate
// expressions the compiler may contract independently. Measured on the cornell box's
// bottom-back-right corner at 640×480: the floor triangle's e0 came out -9.24e-07 (a
// contracted FMA's residual) while the right wall's e1 came out exactly 0 with tie=false,
// so BOTH rejected and the corner pixel was a hole.
//
// With separately rounded products the two products of a true tie are roundings of the
// same real number, hence bit-identical, hence the difference is exactly 0 — and every
// operation is exactly antisymmetric under negating dx/dy, whatever the compiler does
// with the surrounding code. (The CPU twin in raster.h needs no intrinsics because MSVC's
// default /fp:precise does not contract; the build sets no /fp: flag.)
__device__ inline float edgeRow(const DEdge& e, float py) {
    return __fmul_rn(e.dx, py - e.Py);
}
__device__ inline float edgeAt(const DEdge& e, float r, float px) {
    return __fsub_rn(r, __fmul_rn(e.dy, px - e.Px));
}

// The three edge functions of a projected sub-triangle, plus 1/|area| to normalize the
// edge values into barycentric weights (edge i sits opposite vertex i, so its value IS
// that vertex's unnormalized weight).
struct DEdges { DEdge e0, e1, e2; float invA; };

__device__ inline DEdges makeEdgesD(const DGeo& t, float area) {
    const float s = (area > 0.0f) ? 1.0f : -1.0f;
    DEdges E;
    E.e0 = makeEdgeD(t.sx1, t.sy1, t.sx2, t.sy2, s);
    E.e1 = makeEdgeD(t.sx2, t.sy2, t.sx0, t.sy0, s);
    E.e2 = makeEdgeD(t.sx0, t.sy0, t.sx1, t.sy1, s);
    E.invA = (fabsf(area) > 1e-12f) ? 1.0f / fabsf(area) : 0.0f;
    return E;
}

// Per-slot rasterization setup: cull checks, clamped pixel bbox, edge functions.
// This is the exact preamble of the old monolithic kRaster, factored out so the
// classifier and all three binned kernels compute identical values.
struct SlotSetup { int xlo, xhi, ylo, yhi; DEdges E; };

__device__ inline bool setupSlot(const DGeo& t, int flg, int W, int H, int seeThrough, SlotSetup& s) {
    if (!(flg & kSlotValid)) return false;
    if (seeThrough && (flg & kSlotClear)) return false;   // clear surfaces handled by the clear-accumulation pass
    float minx = floorf(fminf(t.sx0, fminf(t.sx1, t.sx2)));
    float maxx = ceilf (fmaxf(t.sx0, fmaxf(t.sx1, t.sx2)));
    float miny = floorf(fminf(t.sy0, fminf(t.sy1, t.sy2)));
    float maxy = ceilf (fmaxf(t.sy0, fmaxf(t.sy1, t.sy2)));
    s.xlo = max(0, (int)minx); s.xhi = min(W - 1, (int)maxx);
    s.ylo = max(0, (int)miny); s.yhi = min(H - 1, (int)maxy);
    if (s.xlo > s.xhi || s.ylo > s.yhi) return false;
    float area = (t.sx1 - t.sx0) * (t.sy2 - t.sy0) - (t.sy1 - t.sy0) * (t.sx2 - t.sx0);
    if (fabsf(area) < 1e-9f) return false;
    s.E = makeEdgesD(t, area);
    return true;
}

// Rasterize ONE bbox row of one sub-triangle: evaluate the three canonical edge functions
// at each pixel centre from the row constant, with no incremental stepping (which is what
// makes shared edges watertight — see DEdge above). The float arithmetic per (slot,row) is
// identical no matter which thread executes it, and the atomicMax visibility merge is
// order-independent, so any distribution of rows across threads yields bit-identical output.
__device__ inline void rasterRow(const DGeo& t, int slot, int y, const SlotSetup& s,
                                 int W, unsigned long long* vis) {
    const float py = y + 0.5f;
    const float r0 = edgeRow(s.E.e0, py);            // row constants: shared bitwise by both sharers
    const float r1 = edgeRow(s.E.e1, py);
    const float r2 = edgeRow(s.E.e2, py);
    unsigned long long row = (unsigned long long)y * W + s.xlo;
    for (int x = s.xlo; x <= s.xhi; ++x, ++row) {
        const float px = x + 0.5f;
        const float v0 = edgeAt(s.E.e0, r0, px);
        if (v0 < 0.0f || (v0 == 0.0f && !s.E.e0.tie)) continue;
        const float v1 = edgeAt(s.E.e1, r1, px);
        if (v1 < 0.0f || (v1 == 0.0f && !s.E.e1.tie)) continue;
        const float v2 = edgeAt(s.E.e2, r2, px);
        if (v2 < 0.0f || (v2 == 0.0f && !s.E.e2.tie)) continue;
        const float w0 = v0 * s.E.invA, w1 = v1 * s.E.invA, w2 = v2 * s.E.invA;
        float invd = w0 * t.invd0 + w1 * t.invd1 + w2 * t.invd2;   // 1/depth
        if (invd <= 0.0f) continue;
        unsigned long long packed =
            ((unsigned long long)__float_as_uint(invd) << 32) | (unsigned int)slot;
        atomicMax(&vis[row], packed);
    }
}

// Bin thresholds (clamped bbox pixel count). ≤ kSmallMaxPx: one thread walks the whole
// bbox (the common case for finely tessellated scenes). ≤ kMedMaxPx: a 32-lane warp
// strides the bbox rows. Larger: a whole block strides the rows — a full-screen wall
// quad's bbox is walked by 256 threads instead of serializing on one.
constexpr long long kSmallMaxPx = 128;
constexpr long long kMedMaxPx   = 16384;

__global__ void kClassify(const DGeo* geos, const int* flags, int nSlots, int W, int H,
                          int seeThrough, int* binSmall, int* binMed, int* binLarge, int* cnt) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSlots) return;
    int flg = flags[idx];                       // dense 4B probe: skip dead slots without
    if (!(flg & kSlotValid)) return;            // touching the DGeo record at all
    SlotSetup s;
    if (!setupSlot(geos[idx], flg, W, H, seeThrough, s)) return;   // culled: nothing to raster
    long long px = (long long)(s.xhi - s.xlo + 1) * (s.yhi - s.ylo + 1);
    if      (px <= kSmallMaxPx) binSmall[atomicAdd(&cnt[0], 1)] = idx;
    else if (px <= kMedMaxPx)   binMed  [atomicAdd(&cnt[1], 1)] = idx;
    else                        binLarge[atomicAdd(&cnt[2], 1)] = idx;
}

// The three binned kernels read their bin's count from device memory (cnt[0..2],
// written by kClassify), so the host never has to read the counts back to size the
// grids — on WDDM that readback was the frame's only mid-frame flush+wait. The small
// bin (millions of items in tessellated scenes) keeps its 1:1 thread↔item mapping
// under an upper-bound grid (excess threads exit after one cached load) because the
// hardware block scheduler load-balances the variable per-item cost far better than
// a grid-stride loop; med warps and large blocks take tickets from work queues
// (cnt[3]/cnt[4]) so their variable-cost items stay dynamically balanced. In every
// case each (slot,row) executes the exact old arithmetic and atomicMax merges
// order-independently, so the output stays bit-identical no matter which thread
// runs it.
__global__ void kRasterSmall(const DGeo* geos, const int* flags, const int* list, const int* cnt,
                             int W, int H, int seeThrough, unsigned long long* vis) {
    int li = blockIdx.x * blockDim.x + threadIdx.x;
    if (li >= cnt[0]) return;
    int slot = list[li];
    const DGeo& t = geos[slot];
    SlotSetup s;
    if (!setupSlot(t, flags[slot], W, H, seeThrough, s)) return;
    for (int y = s.ylo; y <= s.yhi; ++y)
        rasterRow(t, slot, y, s, W, vis);
}

// Med items are heavy (128..16K px) and can number far beyond the fixed grid's warps,
// so a static stride would leave straggler warps serially walking several of them.
// Instead the warps take tickets from a work queue (cnt[3], zeroed with the counts):
// one cheap atomicAdd per ITEM keeps every warp busy until the list is drained —
// the same dynamic balancing the hardware gave the old exact-sized 1:1 launch.
__global__ void kRasterMed(const DGeo* geos, const int* flags, const int* list, int* cnt,
                           int W, int H, int seeThrough, unsigned long long* vis) {
    const int n = cnt[1];
    int lane = threadIdx.x & 31;
    for (;;) {
        int li;
        if (lane == 0) li = atomicAdd(&cnt[3], 1);
        li = __shfl_sync(0xffffffffu, li, 0);
        if (li >= n) return;
        int slot = list[li];
        const DGeo& t = geos[slot];
        SlotSetup s;
        if (!setupSlot(t, flags[slot], W, H, seeThrough, s)) continue;
        for (int y = s.ylo + lane; y <= s.yhi; y += 32)
            rasterRow(t, slot, y, s, W, vis);
    }
}

// Large items are the heaviest of all (16K..screen-sized bboxes), so like med they
// self-balance through a ticket queue (cnt[4]) instead of a static stride: thread 0
// takes the block's next ticket and broadcasts it through shared memory. Every branch
// below is uniform across the block (all threads see the same li/slot), so the
// barriers can't diverge.
__global__ void kRasterLarge(const DGeo* geos, const int* flags, const int* list, int* cnt,
                             int W, int H, int seeThrough, unsigned long long* vis) {
    const int n = cnt[2];
    __shared__ int sLi;
    for (;;) {
        if (threadIdx.x == 0) sLi = atomicAdd(&cnt[4], 1);
        __syncthreads();                 // ticket visible to the whole block
        int li = sLi;
        __syncthreads();                 // everyone has copied it before the next write
        if (li >= n) return;
        int slot = list[li];
        const DGeo& t = geos[slot];
        SlotSetup s;
        if (!setupSlot(t, flags[slot], W, H, seeThrough, s)) continue;
        for (int y = s.ylo + threadIdx.x; y <= s.yhi; y += blockDim.x)
            rasterRow(t, slot, y, s, W, vis);
    }
}

// Per-triangle tangent from the UV parameterisation (device twin of the CPU pipeline's
// raster::triTangentRaw + the shade pass's per-pixel Gram-Schmidt, fused — a GPU thread
// recomputes the raw part too, since at 0.2 ms for the whole kShade pass a per-triangle
// bake would buy nothing): the world direction in which u increases, orthogonalized
// against the shading normal.
// Degenerate UVs (a zero-area triangle in texture space) fall back to any perpendicular,
// which is what a normal map with no usable frame deserves — a stable, if arbitrary, basis
// rather than a NaN. (The frame's handedness is the triangle's tanSign.)
__device__ inline float3 dTriTangent(float3 p0, float3 p1, float3 p2,
                                     float2 t0, float2 t1, float2 t2, float3 N) {
    float3 e1 = p1 - p0, e2 = p2 - p0;
    float d1x = t1.x - t0.x, d1y = t1.y - t0.y;
    float d2x = t2.x - t0.x, d2y = t2.y - t0.y;
    float det = d1x * d2y - d2x * d1y;
    float3 T;
    if (fabsf(det) > 1e-18f) {
        T = (e1 * d2y - e2 * d1y) * (1.0f / det);
    } else {
        float3 ax = (fabsf(N.x) < 0.9f) ? mk(1, 0, 0) : mk(0, 1, 0);
        T = cross3(ax, N);
    }
    T = T - N * dot3(N, T);
    float l = sqrtf(dot3(T, T));
    return (l > 1e-12f) ? T * (1.0f / l) : mk(0.0f, 0.0f, 0.0f);
}

// O8 stage 2: the `fw` a pattern sees at this preview pixel — the world-space diameter of
// the patch one pixel covers on this surface. cam.fwPerDist carries the per-unit-distance
// part (Camera::footprintPerDist at the window's resolution); patShadingFootprint adds the
// distance and the obliquity, so this shares its geometric-mean/cos-floor convention with
// the CPU tracer and the mode-W kernel bit for bit. Called only when a pattern is actually
// bound, so a pattern-free preview pays nothing.
__device__ inline double dRasterFw(const DCam& cam, float3 wpos, float3 wn) {
    float3 dv = wpos - cam.eye;
    double d2 = (double)dot3(dv, dv);
    if (!(d2 > 0.0)) return 0.0;
    double dist = sqrt(d2);
    float3 nn = normalize3(wn);
    return patShadingFootprint((double)cam.fwPerDist, dist, (double)dot3(dv, nn) / dist);
}

// The point a pattern reads at this preview pixel, and its distance r from the origin: wpos
// moved a hair off the source triangle t as the tracers read a hit on it (pattern.h
// patNudgedPoint): along its face normal turned to its vertex normals' side, the hair sized by
// its farthest corner's distance from the origin (host twin: raster.h ctx()). The source
// triangle's, not this slot's: a near-clipped slot's lerped corners are float sums, off the
// plane, and its normals may be flipped to face the eye. Computed per pixel from the corners
// as they are now, which the N-D reprojection (kNdWrite) rewrites in place.
__device__ inline void dRasterPatPoint(const DPTri& t, float3 wpos, double& qx, double& qy, double& qz,
                                       double& r) {
    const double ax = (double)t.p1.x - t.p0.x, ay = (double)t.p1.y - t.p0.y, az = (double)t.p1.z - t.p0.z;
    const double bx = (double)t.p2.x - t.p0.x, by = (double)t.p2.y - t.p0.y, bz = (double)t.p2.z - t.p0.z;
    double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const double l = sqrt(nx * nx + ny * ny + nz * nz);
    if (l > 0.0) {
        const double sx = (double)t.n0.x + t.n1.x + t.n2.x, sy = (double)t.n0.y + t.n1.y + t.n2.y,
                     sz = (double)t.n0.z + t.n1.z + t.n2.z;
        const double k = (nx * sx + ny * sy + nz * sz < 0.0 ? -1.0 : 1.0) / l;
        nx *= k; ny *= k; nz *= k;
    } else {
        nx = ny = nz = 0.0;
    }
    auto d2 = [](float3 v) { return (double)v.x * v.x + (double)v.y * v.y + (double)v.z * v.z; };
    const double reach = sqrt(fmax(d2(t.p0), fmax(d2(t.p1), d2(t.p2))));
    patNudgedPoint((double)wpos.x, (double)wpos.y, (double)wpos.z, nx, ny, nz, reach, qx, qy, qz);
    r = sqrt(qx * qx + qy * qy + qz * qz);
}

// `curv` at this preview pixel before its side's sign: the mean curvature source triangle t's
// vertex normals imply, in double (curvature.h triMeanCurvatureS; host twin raster.h ctx()).
__device__ inline double dRasterCurv(const DPTri& t) {
    return triMeanCurvatureS((double)t.p1.x - t.p0.x, (double)t.p1.y - t.p0.y, (double)t.p1.z - t.p0.z,
                             (double)t.p2.x - t.p0.x, (double)t.p2.y - t.p0.y, (double)t.p2.z - t.p0.z,
                             (double)t.n1.x - t.n0.x, (double)t.n1.y - t.n0.y, (double)t.n1.z - t.n0.z,
                             (double)t.n2.x - t.n0.x, (double)t.n2.y - t.n0.y, (double)t.n2.z - t.n0.z);
}

// ---------------------------------------------------------------------------
// Pass C: resolve + shade each pixel once. Decode the winning slot, recompute barycentrics
// at the pixel centre (same float math as kRaster, so the winner's 1/depth reproduces),
// interpolate world pos/normal, and shade with the same model as raster.h Pass 3.
// RASTER-PBR, device twins of raster.h's envBrdfApprox / ggxSpec. Kept numerically identical to
// the host so the two previews agree: same Karis fit, same Smith height-correlated visibility.
__device__ static inline void envBrdfApproxD(float NoV, float rough, float& A, float& B) {
    // Host twin: raster::envBrdfApprox -- Karis' mobile fit (0.368.0; the old body was not it).
    const float r0 = rough * -1.0f    + 1.0f;
    const float r1 = rough * -0.0275f + 0.0425f;
    const float r2 = rough * -0.572f  + 1.04f;
    const float r3 = rough *  0.022f  - 0.04f;
    const float a004 = fminf(r0 * r0, exp2f(-9.28f * NoV)) * r0 + r1;
    A = -1.04f * a004 + r2;
    B =  1.04f * a004 + r3;
}
__device__ static inline float ggxSpecD(const float3& N, const float3& V, const float3& L,
                                        float rough) {
    const float3 H = normalize3(V + L);
    const float NoV = fmaxf(1e-4f, dot3(N, V));
    const float NoL = fmaxf(0.0f,  dot3(N, L));
    if (NoL <= 0.0f) return 0.0f;
    const float NoH = fmaxf(0.0f, dot3(N, H));
    const float a  = fmaxf(1e-3f, rough * rough);
    const float a2 = a * a;
    const float d  = NoH * NoH * (a2 - 1.0f) + 1.0f;
    const float D  = a2 / (3.14159265358979f * d * d);
    const float lv = NoL * sqrtf(NoV * NoV * (1.0f - a2) + a2);
    const float ll = NoV * sqrtf(NoL * NoL * (1.0f - a2) + a2);
    const float Vis = (lv + ll > 0.0f) ? 0.5f / (lv + ll) : 0.0f;
    return D * Vis * NoL;
}

// ---- 0.368.0: the calibrated preview lights and environment (host twins: raster.h) ----------
__device__ static inline float previewRoughD(float r) { return sqrtf(0.646f * fmaxf(0.0f, r)); }
__device__ static inline float widenRoughD(float rough, float ang) {
    return sqrtf(fminf(1.0f, rough * rough + 0.5f * ang));
}
// Host twin: raster::previewLightAt. kind 0 point, 1 spot, 2 one-sided area, 3 sun.
__device__ static inline bool previewLightAtD(const DLight& lp, float3 P, float3& Ld, float3& E,
                                              float& ang) {
    if (lp.kind == 3) { Ld = lp.dir; E = lp.rgb; ang = lp.size; return true; }
    const float3 d = lp.pos - P;
    const float dist2 = dot3(d, d);
    if (!(dist2 > 1e-30f)) return false;
    Ld = d * (1.0f / sqrtf(dist2));
    const float r2 = fmaxf(dist2, lp.size * lp.size);
    float g = 1.0f / r2;
    if (lp.kind == 1)      g *= spotFalloffD(dot3(lp.dir, Ld * -1.0f), lp.cosInner, lp.cosOuter);
    else if (lp.kind == 2) {
        g *= fmaxf(0.0f, -dot3(lp.dir, Ld));
        if (dot3(lp.face, Ld) > 0.0f) g = 0.0f;             // behind an aimed panel's face
    }
    if (!(g > 0.0f)) return false;
    E = lp.rgb * g;
    ang = lp.size / sqrtf(r2);
    return true;
}
// Host twin: raster::PreviewLight::ambientAt (order-2 SH of E(N)/pi).
__device__ static inline float3 ambientAtD(const DPrevEnv& e, float3 N) {
    const float Y[9] = {0.282095f, 0.488603f * N.y, 0.488603f * N.z, 0.488603f * N.x,
                        1.092548f * N.x * N.y, 1.092548f * N.y * N.z,
                        0.315392f * (3.0f * N.z * N.z - 1.0f),
                        1.092548f * N.x * N.z, 0.546274f * (N.x * N.x - N.y * N.y)};
    float3 c = make_float3(0.0f, 0.0f, 0.0f);
    for (int k = 0; k < 9; ++k) c = c + e.sh[k] * Y[k];
    return make_float3(fmaxf(0.0f, c.x), fmaxf(0.0f, c.y), fmaxf(0.0f, c.z));
}
// Host twin: raster::PreviewLight::lookupDir.
__device__ static inline float3 lookupDirD(const DPrevEnv& e, float3 P, float3 R) {
    if (!e.boxProj) return R;
    float tExit = 3.0e38f;
    const float p[3] = {P.x, P.y, P.z}, r[3] = {R.x, R.y, R.z};
    const float lo[3] = {e.boxLo.x, e.boxLo.y, e.boxLo.z}, hi[3] = {e.boxHi.x, e.boxHi.y, e.boxHi.z};
    for (int a = 0; a < 3; ++a) {
        if (p[a] < lo[a] || p[a] > hi[a]) return R;
        if (r[a] > 1e-12f)       tExit = fminf(tExit, (hi[a] - p[a]) / r[a]);
        else if (r[a] < -1e-12f) tExit = fminf(tExit, (lo[a] - p[a]) / r[a]);
    }
    if (!(tExit < 1.0e38f)) return R;
    const float3 d = (P + R * tExit) - e.probePos;
    const float l = sqrtf(dot3(d, d));
    return (l > 1e-12f) ? d * (1.0f / l) : R;
}
// Host twins: raster::previewAcos / previewAtan2 (same polynomials, so the backends agree).
__device__ static inline float previewAcosD(float x) {
    const float ax = fabsf(x);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - ax)) *
                    (1.5707288f + ax * (-0.2121144f + ax * (0.0742610f + ax * -0.0187293f)));
    return (x >= 0.0f) ? r : 3.14159265358979f - r;
}
__device__ static inline float previewAtan2D(float y, float x) {
    const float ax = fabsf(x), ay = fabsf(y);
    const float mx = fmaxf(ax, ay);
    if (!(mx > 0.0f)) return 0.0f;
    const float z = fminf(ax, ay) / mx, z2 = z * z;
    float a = z * (0.99997726f + z2 * (-0.33262347f + z2 * (0.19354346f + z2 * (-0.11643287f +
                   z2 * (0.05265332f + z2 * -0.01172120f)))));
    if (ay > ax) a = 1.5707963267949f - a;
    if (x < 0.0f) a = 3.14159265358979f - a;
    return (y < 0.0f) ? -a : a;
}
// Host twin: raster::PreviewLight::envBgAt.
__device__ static inline float3 envBgAtD(const DPrevEnv& e, float3 d) {
    const float v = previewAcosD(fminf(1.0f, fmaxf(-1.0f, d.y))) * (1.0f / 3.14159265358979f);
    float u = previewAtan2D(d.z, d.x) * (0.5f / 3.14159265358979f) + 0.5f;
    if (u >= 1.0f) u -= 1.0f;
    if (u < 0.0f) u += 1.0f;
    const float x = u * kPrevBgW - 0.5f, y = v * kPrevBgH - 0.5f;
    int x0 = (int)x; if ((float)x0 > x) --x0;
    int y0 = (int)y; if ((float)y0 > y) --y0;
    const float fx = x - x0, fy = y - y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    if (x0 < 0) x0 += kPrevBgW;
    if (x1 >= kPrevBgW) x1 -= kPrevBgW;
    y0 = max(0, y0); y1 = min(kPrevBgH - 1, y1);
    const float3* m = e.bg;
    return m[y0 * kPrevBgW + x0] * ((1.0f - fx) * (1.0f - fy)) + m[y0 * kPrevBgW + x1] * (fx * (1.0f - fy)) +
           m[y1 * kPrevBgW + x0] * ((1.0f - fx) * fy) + m[y1 * kPrevBgW + x1] * (fx * fy);
}
// Host twin: raster::PreviewLight::envSpecularAt.
__device__ static inline float3 envSpecularAtD(const DPrevEnv& e, float3 R, float rough) {
    if (!e.spec) return make_float3(0.0f, 0.0f, 0.0f);
    const float v = previewAcosD(fminf(1.0f, fmaxf(-1.0f, R.y))) * (1.0f / 3.14159265358979f);
    float u = previewAtan2D(R.z, R.x) * (0.5f / 3.14159265358979f) + 0.5f;
    if (u >= 1.0f) u -= 1.0f;
    if (u < 0.0f) u += 1.0f;
    int k = 0;
    while (k + 1 < kPrevEnvLevels - 1 && rough > e.lvRough[k + 1]) ++k;
    const float t = fminf(1.0f, fmaxf(0.0f, (rough - e.lvRough[k]) / (e.lvRough[k + 1] - e.lvRough[k])));
    const float x = u * kPrevEnvW - 0.5f, y = v * kPrevEnvH - 0.5f;
    int x0 = (int)x; if ((float)x0 > x) --x0;
    int y0 = (int)y; if ((float)y0 > y) --y0;
    const float fx = x - x0, fy = y - y0;
    int x1 = x0 + 1, y1 = y0 + 1;
    if (x0 < 0) x0 += kPrevEnvW;
    if (x1 >= kPrevEnvW) x1 -= kPrevEnvW;
    y0 = max(0, y0); y1 = min(kPrevEnvH - 1, y1);
    const float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy,          w11 = fx * fy;
    const int i00 = y0 * kPrevEnvW + x0, i10 = y0 * kPrevEnvW + x1;
    const int i01 = y1 * kPrevEnvW + x0, i11 = y1 * kPrevEnvW + x1;
    const float3* a = e.spec + k * kPrevEnvW * kPrevEnvH;
    const float3* b = a + kPrevEnvW * kPrevEnvH;
    const float3 ca = a[i00] * w00 + a[i10] * w10 + a[i01] * w01 + a[i11] * w11;
    const float3 cb = b[i00] * w00 + b[i10] * w10 + b[i01] * w01 + b[i11] * w11;
    return ca * (1.0f - t) + cb * t;
}

__global__ void kShade(const DPTri* tris, const DGeo* geos, const DAttr* attrs,
                       const int* flags, const unsigned long long* vis,
                       const DLight* lights, int nLights,
                       DPrevEnv penv,
                       DCam cam, int W, int H, float3 bg, float emisBoost,
                       const DTex* texMeta, const float3* texels, int nTex,
                       const PatNode* patNodes, const DPattern* patterns, int nPatterns,
                       DPatEnv patEnv, const DMix* mixes, int nMixes,
                       float3* accum, float* zbuf, unsigned char* emis) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned long long)W * H) return;
    unsigned long long v = vis[i];
    if (v == 0ULL) {
        // Host twin: raster.h's shade pass -- the env behind the scene, a surface at infinity.
        if (penv.bg && cam.projection == 0) {
            const int px = i % W, py = i / W;
            const float ndcx = 2.0f * (px + 0.5f) / W - 1.0f, ndcy = 1.0f - 2.0f * (py + 0.5f) / H;
            accum[i] = envBgAtD(penv, normalize3(cam.w + cam.u * (ndcx * cam.tanHalfX) +
                                                  cam.v * (ndcy * cam.tanHalfY)));
            zbuf[i] = 1e-30f;             // host twin: raster::kEnvBgInvDepth
        } else {
            accum[i] = bg; zbuf[i] = 0.0f;
        }
        emis[i] = 0;
        return;
    }
    int slot = (int)(unsigned int)(v & 0xffffffffULL);
    const DGeo& t = geos[slot];

    // Recompute barycentrics at this pixel's centre. Evaluating the SAME canonical edge
    // functions rasterRow used, in the same order, reproduces its weights bit for bit —
    // so the 1/depth stored here is exactly the one that won the atomicMax.
    int px = (int)(i % (unsigned long long)W);
    int py = (int)(i / (unsigned long long)W);
    float fx = px + 0.5f, fy = py + 0.5f;
    float area = (t.sx1 - t.sx0) * (t.sy2 - t.sy0) - (t.sy1 - t.sy0) * (t.sx2 - t.sx0);
    DEdges E = makeEdgesD(t, area);
    float w0 = edgeAt(E.e0, edgeRow(E.e0, fy), fx) * E.invA;
    float w1 = edgeAt(E.e1, edgeRow(E.e1, fy), fx) * E.invA;
    float w2 = edgeAt(E.e2, edgeRow(E.e2, fy), fx) * E.invA;
    float invd = w0 * t.invd0 + w1 * t.invd1 + w2 * t.invd2;
    zbuf[i] = invd;

    // Shading attributes: bit-verbatim from the source triangle unless this slot's
    // vertices were lerped by the near clip (then the DAttr store holds them).
    float3 wp0, wp1, wp2, wn0, wn1, wn2, color;
    float2 uv0, uv1, uv2;
    int tex, emissive, nrmTex, rPat, ePat; float tps, nrmS;
    float shRough; float3 shF0;    // RASTER-PBR: the lobe, carried down every unpack path
    int shRPat, shRTex;            // ...and its roughness map (0.368.0: now honoured here too)
    // Vertex colour comes from the SOURCE triangle either way: a near-clipped slot lerps
    // position/normal/UV into DAttr, but a clipped triangle's colours are still the
    // original three, and the barycentrics below are expressed against them.
    const DPTri& vsrc = tris[slot >> 1];
    if (flags[slot] & kSlotClipped) {
        const DAttr& a = attrs[slot];
        wp0 = a.wp0; wn0 = a.wn0; uv0 = a.uv0;
        wp1 = a.wp1; wn1 = a.wn1; uv1 = a.uv1;
        wp2 = a.wp2; wn2 = a.wn2; uv2 = a.uv2;
        color = a.color; tex = a.tex; tps = a.triplanarScale; emissive = a.emissive;
        nrmTex = a.normalTex; nrmS = a.normalStrength;
        rPat = a.reflectPat; ePat = a.emitPat;
        shRough = a.rough; shF0 = a.f0; shRPat = a.roughPat; shRTex = a.roughTex;
    } else {
        const DPTri& s = tris[slot >> 1];
        wp0 = s.p0; wn0 = s.n0; uv0 = s.uv0;
        wp1 = s.p1; wn1 = s.n1; uv1 = s.uv1;
        wp2 = s.p2; wn2 = s.n2; uv2 = s.uv2;
        color = s.color; tex = s.tex; tps = s.triplanarScale; emissive = s.emissive;
        nrmTex = s.normalTex; nrmS = s.normalStrength;
        rPat = s.reflectPat; ePat = s.emitPat;
        shRough = s.rough; shF0 = s.f0; shRPat = s.roughPat; shRTex = s.roughTex;
    }
    if (flags[slot] & kSlotBack) {           // two-sided: the whole triangle faces away
        wn0 = wn0 * -1.0f; wn1 = wn1 * -1.0f; wn2 = wn2 * -1.0f;
    }
    emis[i] = emissive ? 1 : 0;

    // Perspective-correct world pos / normal.
    float d = 1.0f / fmaxf(invd, 1e-12f);
    float3 wpos = (wp0 * (w0 * t.invd0) + wp1 * (w1 * t.invd1) + wp2 * (w2 * t.invd2)) * d;
    float3 wn   = (wn0 * (w0 * t.invd0) + wn1 * (w1 * t.invd1) + wn2 * (w2 * t.invd2)) * d;
    // Perspective-correct UV, needed by the skin, the normal map and the pattern VM alike.
    float uu = (uv0.x * (w0 * t.invd0) + uv1.x * (w1 * t.invd1) + uv2.x * (w2 * t.invd2)) * d;
    float vv = (uv0.y * (w0 * t.invd0) + uv1.y * (w1 * t.invd1) + uv2.y * (w2 * t.invd2)) * d;
    // The point the pattern sites below read (dRasterPatPoint), made once per pixel, by the
    // first that needs it, from the source triangle.
    double qx = 0.0, qy = 0.0, qz = 0.0, qr = 0.0;
    bool qReady = false;
    // The normal a pattern sees: the shaded side's (wn, turned to the eye on a back-facing slot),
    // or on a surface light can cross the surface's own side's (host twin raster.h ctx()).
    const float patSide = (vsrc.patOwnSide && (flags[slot] & kSlotBack)) ? -1.0f : 1.0f;
    auto patPoint = [&]() {
        if (!qReady) { dRasterPatPoint(vsrc, wpos, qx, qy, qz, qr); qReady = true; }
    };
    // `curv`, negated on the side the normals face away from and back on a crossable surface's
    // (host twin raster.h ctx()); made once per pixel by the first pattern that reads it.
    double curvPx = 0.0;
    bool curvReady = false;
    auto curvAt = [&]() {
        if (!curvReady) {
            curvPx = dRasterCurv(vsrc);
            if ((flags[slot] & kSlotBack) && !vsrc.patOwnSide) curvPx = -curvPx;
            curvReady = true;
        }
        return curvPx;
    };

    // Per-hit `mix`: a `weight_map` selects between two whole material payloads at every
    // point, so it must be resolved before anything below reads one. The mix index is
    // material-derived, hence identical for a clipped slot and its source triangle —
    // so it is read from the source either way (slot >> 1), needing no room in DAttr.
    // Evaluated here, after the perspective-correct wpos/normal/UV the mask samples at.
    const int mixId = tris[slot >> 1].mix;
    if (mixId >= 0 && mixId < nMixes && mixes) {
        const DMix& mx = mixes[mixId];
        double wt = 0.0;
        if (mx.weightPat >= 0 && mx.weightPat < nPatterns && patNodes) {
            const DPattern& wp = patterns[mx.weightPat];
            float3 pn = normalize3(wn) * patSide;
            patPoint();
            // cavity = 0: the probe needs whole-scene ray traversal, and the raster preview
            // has no BVH at all -- it exists precisely to avoid one (known-issues.md).
            // `curv` comes from the triangle's vertex normals, and `fw` (O8 stage 2) is
            // exact: a rasterizer knows its own pixel footprint.
            wt = dPatternEval(patNodes + wp.off, wp.n, qx, qy, qz, 0.0,
                              pn.x, pn.y, pn.z, qr, (double)uu, (double)vv, curvAt(), 0.0,
                              dRasterFw(cam, wpos, wn), patEnv);
        } else if (mx.weightTex >= 0 && mx.weightTex < nTex) {
            wt = texMeta[mx.weightTex].patScalarAt((double)uu, (double)vv);
        }
        wt = fmin(1.0, fmax(0.0, wt));
        if (wt < 0.5) {                       // child 1 wins here — swap its payload in
            color = mx.color; tex = mx.tex; tps = mx.triplanarScale;
            nrmTex = mx.normalTex; nrmS = mx.normalStrength;
            rPat = mx.reflectPat; ePat = mx.emitPat;
            shRough = mx.rough; shF0 = mx.f0;   // a mix child brings its own lobe
            shRPat = mx.roughPat; shRTex = mx.roughTex;
        }
    }

    // Image skin: replace the flat albedo with the texture's linear RGB, sampled either at
    // the interpolated per-vertex UV or by world triplanar projection (mirrors raster.h P3).
    float3 col = color;
    // Per-vertex colour multiplies the albedo -- the same rule the host rasterizer and
    // the spectral tracer's diffuseReflectance use, and glTF's rule for COLOR_0.
    if (vsrc.hasVcol) {
        const float3 vc = (vsrc.vc0 * (w0 * t.invd0) + vsrc.vc1 * (w1 * t.invd1)
                           + vsrc.vc2 * (w2 * t.invd2)) * d;
        col = make_float3(col.x * vc.x, col.y * vc.y, col.z * vc.z);
    }
    if (tex >= 0 && tex < nTex)
        col = (tps > 0.0f) ? dSampleRgbTri(texMeta, texels, tex, wpos, wn, tps)
                           : dSampleRgb(texMeta, texels, tex, uu, vv);

    // Procedural drive: a bound `pattern` is a scalar clamped to [0,1] that SCALES its slot
    // — the albedo for `reflect pattern:`/`reflect_map pattern:`, the emission for
    // `emit pattern:`/`emit_map pattern:`. Evaluated before the emissive early-out, which is
    // the whole point: an emit mask (e.g. a glowing grid on a dark plane) only exists here.
    int pat = emissive ? ePat : rPat;
    if (pat >= 0 && pat < nPatterns && patNodes) {
        const DPattern& pp = patterns[pat];
        float3 pn = normalize3(wn) * patSide;
        patPoint();
        // f = 0: the implicit field value is exactly 0 on the level set the marched mesh
        // approximates, matching both the CPU preview and the tracer's own hit context.
        // curv and cavity as at the mix-weight site above.
        double s = dPatternEval(patNodes + pp.off, pp.n, qx, qy, qz, 0.0,
                                pn.x, pn.y, pn.z, qr, (double)uu, (double)vv, curvAt(), 0.0,
                                dRasterFw(cam, wpos, wn), patEnv);
        col = col * (float)fmin(1.0, fmax(0.0, s));
    }
    if (emissive) { accum[i] = col * emisBoost; return; }   // raw emitter radiance

    // No two-sided flip here: decided once per triangle in kProject, exactly as the CPU
    // rasterizer does (see raster.h projectRange). Flipping the interpolated normal per
    // pixel inverted a 1-px band at every silhouette, where dot(N,V) grazes through zero.
    float3 N3 = normalize3(wn);
    // Normal map (C6): rotate the tangent-space normal into world with the triangle's TBN.
    // The tangent comes from the SOURCE triangle's UV parameterisation, so a clipped slot
    // (whose stored verts are lerped) still gets the same frame as its unclipped siblings.
    // The slope in the surface's own frame, the height toward the eye but from behind a
    // surface light can cross, as the tracers have it (Scene::applyNormalMap says why).
    if (nrmTex >= 0 && nrmTex < nTex) {
        const bool behind = (flags[slot] & kSlotBack) != 0;
        const float3 No = behind ? N3 * -1.0f : N3;
        float3 T = dTriTangent(wp0, wp1, wp2, uv0, uv1, uv2, No);
        if (dot3(T, T) > 1e-18f) {
            // Mirrored UVs: -1 (the source triangle's); and -1 again where No lies on the far
            // side of a face whose vertex normals straddle it (host twin raster::straddleSign).
            const float3 fw = cross3(vsrc.p1 - vsrc.p0, vsrc.p2 - vsrc.p0);
            const bool sumAgainst = dot3(fw, vsrc.n0 + vsrc.n1 + vsrc.n2) < 0.0f;
            const float straddle = (sumAgainst != (dot3(fw, No) < 0.0f)) ? -1.0f : 1.0f;
            float3 B3 = cross3(No, T) * (vsrc.tanSign * straddle);
            float3 tn = dSampleNormalTS(texMeta, texels, nrmTex, uu, vv);
            const float s3 = (behind && vsrc.patOwnSide) ? -nrmS : nrmS;
            float3 pert = T * (tn.x * s3) + B3 * (tn.y * s3) + N3 * tn.z;
            float pl = sqrtf(dot3(pert, pert));
            if (pl > 1e-12f) N3 = pert * (1.0f / pl);
        }
    }
    float3 V  = normalize3(cam.eye - wpos);
    // RASTER-PBR: the surface's own lobe. `rough < 0` skips the whole specular block. A roughness
    // MAP (pattern or texture) is honoured per pixel, through the same previewRough mapping the
    // host applies to the constant -- the device used to read only the constant, so a glTF
    // roughness map (a glittered dress's 0.1 flakes on 0.4 fabric) showed on the CPU preview only.
    float rough = shRough;
    if (rough >= 0.0f) {
        if (shRPat >= 0 && shRPat < nPatterns && patNodes) {
            const DPattern& rp = patterns[shRPat];
            float3 pn = normalize3(wn) * patSide;
            patPoint();
            rough = previewRoughD((float)dPatternEval(patNodes + rp.off, rp.n, qx, qy, qz, 0.0,
                                                      pn.x, pn.y, pn.z, qr, (double)uu, (double)vv,
                                                      curvAt(), 0.0, dRasterFw(cam, wpos, wn), patEnv));
        } else if (shRTex >= 0 && shRTex < nTex) {
            rough = previewRoughD((float)texMeta[shRTex].patScalarAt((double)uu, (double)vv));
        }
        rough = fminf(1.0f, fmaxf(0.02f, rough));
    }
    const bool spec = (rough >= 0.0f);
    // The highlight colour: the constant f0 of a lobe over a diffuse body, or -- for a glossy
    // surface, marked by a negative f0 (host twin: raster.h bakeOwn) -- this pixel's albedo. Such
    // a surface IS its lobe, so it also gets no diffuse term below (0.368.0).
    const bool allLobe = spec && (shF0.x < 0.0f);
    const float3 f0 = (shF0.x < 0.0f) ? col : shF0;
    // The calibrated lights (host twin: raster.h's shade pass, previewLightAt).
    float3 diffE = make_float3(0.0f, 0.0f, 0.0f), specAcc = make_float3(0.0f, 0.0f, 0.0f);
    for (int li = 0; li < nLights; ++li) {
        float3 Ld, E; float ang;
        if (!previewLightAtD(lights[li], wpos, Ld, E, ang)) continue;
        const float ndl = dot3(N3, Ld);
        if (ndl <= 0.0f) continue;
        diffE = diffE + E * ndl;
        if (spec) {
            const float gg = ggxSpecD(N3, V, Ld, widenRoughD(rough, ang));
            if (gg > 0.0f) {
                const float m1 = 1.0f - fmaxf(0.0f, dot3(V, normalize3(V + Ld)));
                const float m2 = m1 * m1, f = m2 * m2 * m1;   // host twin: Schlick's (1-cos)^5
                specAcc = specAcc + make_float3((f0.x + (1.0f - f0.x) * f) * E.x,
                                                (f0.y + (1.0f - f0.y) * f) * E.y,
                                                (f0.z + (1.0f - f0.z) * f) * E.z) * gg;
            }
        }
    }
    if (allLobe) {
        accum[i] = make_float3(0.0f, 0.0f, 0.0f);
    } else {
        const float head = fmaxf(0.0f, dot3(N3, V));
        const float3 amb = ambientAtD(penv, N3);
        const float kPi = 1.0f / 3.14159265358979f;
        accum[i] = make_float3(col.x * (diffE.x * kPi + amb.x + penv.fill * head),
                               col.y * (diffE.y * kPi + amb.y + penv.fill * head),
                               col.z * (diffE.z * kPi + amb.z + penv.fill * head));
    }
    if (spec) {
        // The environment half of the split sum: the pre-blurred surroundings along the reflection.
        float A = 0.0f, B = 0.0f;
        envBrdfApproxD(fmaxf(1e-4f, dot3(N3, V)), rough, A, B);
        const float3 Rv = N3 * (2.0f * dot3(N3, V)) - V;
        const float3 env = envSpecularAtD(penv, lookupDirD(penv, wpos, Rv), rough);
        accum[i] = accum[i] + make_float3((f0.x * A + B) * env.x, (f0.y * A + B) * env.y,
                                          (f0.z * A + B) * env.z) + specAcc;
    }
}

// ---------------------------------------------------------------------------
// See-through clear pass: for each clear (transmissive) slot, every covered pixel whose
// clear fragment lies IN FRONT of the opaque depth (invd > zbuf) multiplies that pixel's
// running transmittance `clearT` by the per-surface transmittance and its milk product
// `milkT` by (1 - per-surface milk). Order-independent (commutative product), so no sort;
// atomicMulF makes concurrent fragments on one pixel safe. Device twin of fillTriangleClear.
__global__ void kClear(const DPTri* tris, const DGeo* geos, const DAttr* attrs,
                       const int* flags, int nSlots, const float* zbuf,
                       DCam cam, int W, int H, float clarity, float milkPerSurface,
                       float rimStrength, float invL0, float* clearT, float* milkT) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nSlots) return;
    int flg = flags[idx];                       // dense probe before touching the record
    if ((flg & (kSlotValid | kSlotClear)) != (kSlotValid | kSlotClear)) return;
    const DGeo& t = geos[idx];
    // World pos/normal sources (verbatim DPTri fields unless the slot was clipped).
    float3 wp0, wp1, wp2, wn0, wn1, wn2;
    if (flg & kSlotClipped) {
        const DAttr& a = attrs[idx];
        wp0 = a.wp0; wn0 = a.wn0; wp1 = a.wp1; wn1 = a.wn1; wp2 = a.wp2; wn2 = a.wn2;
    } else {
        const DPTri& s = tris[idx >> 1];
        wp0 = s.p0; wn0 = s.n0; wp1 = s.p1; wn1 = s.n1; wp2 = s.p2; wn2 = s.n2;
    }

    float minx = floorf(fminf(t.sx0, fminf(t.sx1, t.sx2)));
    float maxx = ceilf (fmaxf(t.sx0, fmaxf(t.sx1, t.sx2)));
    float miny = floorf(fminf(t.sy0, fminf(t.sy1, t.sy2)));
    float maxy = ceilf (fmaxf(t.sy0, fmaxf(t.sy1, t.sy2)));
    int xlo = max(0, (int)minx), xhi = min(W - 1, (int)maxx);
    int ylo = max(0, (int)miny), yhi = min(H - 1, (int)maxy);
    if (xlo > xhi || ylo > yhi) return;

    float area = (t.sx1 - t.sx0) * (t.sy2 - t.sy0) - (t.sy1 - t.sy0) * (t.sx2 - t.sx0);
    if (fabsf(area) < 1e-9f) return;
    // Same watertight coverage as rasterRow. It matters even more here: the clear pass
    // MULTIPLIES into clearT/milkT, so an edge covered by both sharers would darken a seam
    // line twice, and one covered by neither would leave a hairline of un-tinted glass.
    const DEdges E = makeEdgesD(t, area);
    // Per-CHANNEL transmittance: the master clarity dial times this surface's own tint.
    // The tint rides on the source DPTri, exactly as the host reads it from tris[s.src].
    const float3 tint = tris[idx >> 1].clearTint;
    const float tauR = clarity * tint.x;
    const float tauG = clarity * tint.y;
    const float tauB = clarity * tint.z;

    for (int y = ylo; y <= yhi; ++y) {
        const float py = y + 0.5f;
        const float r0 = edgeRow(E.e0, py);
        const float r1 = edgeRow(E.e1, py);
        const float r2 = edgeRow(E.e2, py);
        int row = y * W + xlo;
        for (int x = xlo; x <= xhi; ++x, ++row) {
            const float px = x + 0.5f;
            const float v0 = edgeAt(E.e0, r0, px);
            if (v0 < 0.0f || (v0 == 0.0f && !E.e0.tie)) continue;
            const float v1 = edgeAt(E.e1, r1, px);
            if (v1 < 0.0f || (v1 == 0.0f && !E.e1.tie)) continue;
            const float v2 = edgeAt(E.e2, r2, px);
            if (v2 < 0.0f || (v2 == 0.0f && !E.e2.tie)) continue;
            const float w0 = v0 * E.invA, w1 = v1 * E.invA, w2 = v2 * E.invA;
            float invd = w0 * t.invd0 + w1 * t.invd1 + w2 * t.invd2;   // 1/depth
            if (invd <= zbuf[row]) continue;   // behind (or at) the opaque surface: occluded
            // Grazing term from the interpolated normal for a silhouette milk rim.
            float d = 1.0f / fmaxf(invd, 1e-12f);
            float3 wpos = (wp0 * (w0 * t.invd0) + wp1 * (w1 * t.invd1) + wp2 * (w2 * t.invd2)) * d;
            float3 wn   = (wn0 * (w0 * t.invd0) + wn1 * (w1 * t.invd1) + wn2 * (w2 * t.invd2)) * d;
            float3 Nn = normalize3(wn);
            float3 Vv = normalize3(cam.eye - wpos);
            float ndv = fabsf(dot3(Nn, Vv));
            float graze = 1.0f - ndv;
            // Sign from the GEOMETRIC normal, not the shading one. Shading normals are
            // authored data -- they can be flipped, smoothed across a crease, or bent by a
            // normal map -- and the front/back decision here has to be a fact about the
            // surface, identical on both backends. The winding is that fact.
            const float3 fnG = cross3(wp1 - wp0, wp2 - wp0);
            const float ndvSigned = dot3(fnG, cam.eye - wpos);
            const float dpt = 1.0f / fmaxf(invd, 1e-12f);
            // See raster.h: Beer-Lambert over PATH LENGTH, not once per crossed surface,
            // and the rim is a silhouette cue that must saturate rather than compound.
            float rim = rimStrength * graze * graze * graze;
            if (rim > 0.95f) rim = 0.95f;
            const float gR = -logf(fmaxf(tauR, 1e-6f));
            const float gG = -logf(fmaxf(tauG, 1e-6f));
            const float gB = -logf(fmaxf(tauB, 1e-6f));
            const float sgn = (ndvSigned > 0.0f) ? -1.0f : 1.0f;
            const float sd  = sgn * dpt;
            const float kk  = sd * invL0;
            // Native float atomicAdd, where the transmittance product needed atomicMulF --
            // a compare-and-swap RETRY loop, since CUDA has no float multiply atomic. More
            // accumulators, but none of them spin.
            atomicAdd(&clearT[row * 6 + 0], kk * gR);
            atomicAdd(&clearT[row * 6 + 1], kk * gG);
            atomicAdd(&clearT[row * 6 + 2], kk * gB);
            if (sgn < 0.0f) {                       // front faces: the open-surface fallback
                atomicAdd(&clearT[row * 6 + 3], gR);
                atomicAdd(&clearT[row * 6 + 4], gG);
                atomicAdd(&clearT[row * 6 + 5], gB);
            }
            atomicAdd(&milkT[row], sd);             // signed thickness
            atomicMin((unsigned*)&milkT[(size_t)W * H + row],
                      __float_as_uint(1.0f - rim));
            (void)milkPerSurface;
        }
    }
}

// Fold the rim half of milkT into the physical half and apply the haze floor, so every
// downstream reader still sees one float per pixel. Mirrors raster.h's fold pass.
__global__ static void kFold(const float* clearT, float* clearRGB, float* milkT, int n,
                             float floorT, float L0, float invL0, float kHaze) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // BLEND, do not branch, on "is there an enclosed path?". The thickness is an
    // atomically summed float, so its exact value near zero depends on the order the
    // fragments landed -- which differs between the backends and between runs. A hard
    // threshold there turns that into a visible pixel flipping between the path-length
    // and per-crossing models. Ramping over a thin sliver of L0 keeps small numerical
    // differences producing small image differences, and reads correctly anyway: very
    // thin glass IS the single-crossing case.
    const float L  = milkT[i];
    const float w  = fminf(fmaxf(L / (0.02f * L0), 0.0f), 1.0f);   // 0 = open, 1 = enclosed
    const float Lh = fmaxf(L, 0.02f * L0);
    for (int c = 0; c < 3; ++c) {
        float tauP = clearT[i * 6 + c] * invL0 * L0;
        if (!(tauP > 0.0f)) tauP = 0.0f;
        const float tauO = clearT[i * 6 + 3 + c];
        clearRGB[i * 3 + c] = expf(-(w * tauP + (1.0f - w) * tauO));
    }
    float m = expf(-kHaze * Lh) * milkT[n + i];
    if (m < floorT) m = floorT;
    milkT[i] = m;
}

// Fill a device float array with a constant (used to reset clearT/milkT to 1.0 each frame;
// cudaMemset can only set byte patterns, not an arbitrary float).
__global__ void kFillF(float* p, float val, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = val;
}

// ---------------------------------------------------------------------------
// Pass D: device exposure + tonemap (twin of raster::exposeAndEncodeT).
//
// Auto-exposure luminance of pixel i, exactly as the host computes it: hit, non-emitter
// pixels only; v = max(r, g, b, 0). The host takes the max over the DOUBLE widenings,
// but double(float) is exact and order-preserving, so the float max widens to the same
// value. All qualifying v are >= 0 by the max-with-0, whose bit patterns (as unsigned)
// order identically to the float values — the basis of the exact histogram selection.
// The one wrinkle is -0.0f (possible only via fmaxf zero-sign ambiguity): it is the
// SAME VALUE as +0.0f but has bit pattern 0x80000000, so it is remapped to +0's bits;
// the selected order statistic is unchanged (equal values), matching the host, where
// nth_element treats +-0 as equal and eAuto degenerates to 1 either way.
__device__ inline bool lumBits(const float3* accum, const float* zbuf,
                               const unsigned char* emis, size_t i, unsigned int& ub) {
    if (zbuf[i] <= 0.0f || emis[i]) return false;   // skip background + emitters
    float3 a = accum[i];
    float v = fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, 0.0f));
    ub = __float_as_uint(v);
    if (ub == 0x80000000u) ub = 0u;                 // -0 == +0; bin as +0
    return true;
}

// Round 1: histogram of the TOP 16 bits of each qualifying luminance's bit pattern.
__global__ void kLumHist1(const float3* accum, const float* zbuf, const unsigned char* emis,
                          size_t n, unsigned int* hist) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int ub;
    if (lumBits(accum, zbuf, emis, i, ub)) atomicAdd(&hist[ub >> 16], 1u);
}

// Round 2: among pixels whose top 16 bits equal `hi` (the bin the k-th value fell in),
// histogram the LOW 16 bits — pinning down the exact k-th smallest bit pattern.
__global__ void kLumHist2(const float3* accum, const float* zbuf, const unsigned char* emis,
                          size_t n, unsigned int hi, unsigned int* hist) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int ub;
    if (lumBits(accum, zbuf, emis, i, ub) && (ub >> 16) == hi)
        atomicAdd(&hist[ub & 0xFFFFu], 1u);
}

// sRGB encode through the shared raster::srgbLut8() bytes — the host's encode lambda
// verbatim (same clamps, same index rounding via explicit RN double ops).
__device__ inline unsigned char encodeSrgb(double c, const unsigned char* lut) {
    if (c <= 0.0) return lut[0];
    if (c >= 1.0) return 255u;
    return lut[(int)__dadd_rn(__dmul_rn(c, 4096.0), 0.5)];
}

// One pixel of tonemap + encode — the host tonemap loop operation-for-operation.
// Every arithmetic op is an explicit round-to-nearest DOUBLE intrinsic so nvcc cannot
// contract mul+add into FMA: the host build (MSVC /fp:precise, no AVX2 codegen) performs
// plain IEEE mul/add there, and matching that sequence exactly is what keeps the output
// bytes identical. Background pixels (zbuf<=0) keep the unexposed bg tint; the
// see-through composite applies to ALL pixels (background included), as on the host.
//
// Factored out of the kernel so the RGB8-buffer and D3D-surface writers below are the
// SAME maths by construction — the zero-copy present path cannot drift from the download
// path (or from the host tail) no matter what is done to either kernel's plumbing.
// `shoulder` is the highlight knee: the device twin of color.h's toneShoulder, applied last.
// toneLinear is everything before the encode -- raster.h's toneLinearPixel, which
// -checkrastertone compares it with bit for bit (toneProbe) -- and encodePixel encodes it.
__device__ inline double3 toneLinear(const float3* accum, const float* zbuf, size_t i,
                                     double finalExp, int seeThrough,
                                     const float* clearT, const float* milkT,
                                     double milkX, double milkY, double milkZ,
                                     double shoulder) {
    float3 a = accum[i];
    double cx = (double)a.x, cy = (double)a.y, cz = (double)a.z;
    if (zbuf[i] > 0.0f) {                          // hit pixels get the exposure
        cx = __dmul_rn(cx, finalExp);
        cy = __dmul_rn(cy, finalExp);
        cz = __dmul_rn(cz, finalExp);
    }
    if (seeThrough) {                              // composite clear glass (display-linear)
        const float Tr = clearT[i * 3 + 0], Tg = clearT[i * 3 + 1], Tb = clearT[i * 3 + 2];
        const float mt = milkT[i];
        if (Tr < 1.0f || Tg < 1.0f || Tb < 1.0f || mt < 1.0f) {
            double m = __dsub_rn(1.0, (double)mt); // (1 - mt) evaluated once, as on host
            // Haze tinted by the HUE of the accumulated transmittance — the host twin;
            // see the long comment there for why the hue and not the magnitude.
            double tmax = fmax(fmax((double)Tr, (double)Tg), (double)Tb);
            // See raster.h's exposeAndEncodeCore: with no hue to take, take none. Falling
            // back to inv = 1 leaves hz = milkColor * T ~ 0, so a dense stack composites to
            // EXACTLY black instead of to the frost that should be all that is left. The two
            // backends must agree bit for bit, so this branch is duplicated verbatim.
            // See raster.h: the hue is well defined for any strictly positive tmax
            // because inv only normalises T by its own max, in double. 1e-6 discarded it
            // ~130 crossings in, which an extrude reaches easily.
            bool   hasHue = tmax > 1e-300;
            double inv  = hasHue ? 1.0 / tmax : 1.0;
            // Same expression order as the host (plain double, left to right) so the two
            // stay bit-identical; only the no-hue fallback differs from what it was.
            double hzX = hasHue ? milkX * (double)Tr * inv : milkX;
            double hzY = hasHue ? milkY * (double)Tg * inv : milkY;
            double hzZ = hasHue ? milkZ * (double)Tb * inv : milkZ;
            cx = __dadd_rn(__dmul_rn(cx, (double)Tr), __dmul_rn(hzX, m));
            cy = __dadd_rn(__dmul_rn(cy, (double)Tg), __dmul_rn(hzY, m));
            cz = __dadd_rn(__dmul_rn(cz, (double)Tb), __dmul_rn(hzZ, m));
        }
    }
    // The highlight shoulder: color.h toneShoulder, the same comparisons and the same
    // operations in the same order, each an explicit round-to-nearest intrinsic.
    if (shoulder < 1.0) {
        double mx = cx;
        if (cy > mx) mx = cy;
        if (cz > mx) mx = cz;
        if (mx > shoulder && !(mx > DBL_MAX)) {
            const double d = __dsub_rn(mx, shoulder);
            const double w = __dsub_rn(1.0, shoulder);
            const double s = __ddiv_rn(__dadd_rn(shoulder, __ddiv_rn(__dmul_rn(w, d), __dadd_rn(d, w))), mx);
            cx = __dmul_rn(cx, s);
            cy = __dmul_rn(cy, s);
            cz = __dmul_rn(cz, s);
        }
    }
    return make_double3(cx, cy, cz);
}

// A pixel's three toned values (toneLinear's) as its bytes: the one encode every writer of bytes
// uses -- tonemapPixel, so kToneMap and kToneMapSurf, and -checkrastertone's kToneProbe.
__device__ inline uchar3 encodePixel(const double3& c, const unsigned char* lut) {
    return make_uchar3(encodeSrgb(c.x, lut), encodeSrgb(c.y, lut), encodeSrgb(c.z, lut));
}

__device__ inline uchar3 tonemapPixel(const float3* accum, const float* zbuf, size_t i,
                                      double finalExp, int seeThrough,
                                      const float* clearT, const float* milkT,
                                      double milkX, double milkY, double milkZ,
                                      double shoulder, const unsigned char* lut) {
    return encodePixel(toneLinear(accum, zbuf, i, finalExp, seeThrough, clearT, milkT,
                                  milkX, milkY, milkZ, shoulder), lut);
}

// -checkrastertone's probe: toneLinear's doubles, and the bytes the production kernels make of them
// through the same encodePixel (tonemapPixel is the two composed), one thread a pixel; toneLinear
// runs once.
__global__ void kToneProbe(const float3* accum, const float* zbuf, size_t n,
                           double finalExp, int seeThrough,
                           const float* clearT, const float* milkT,
                           double milkX, double milkY, double milkZ, double shoulder,
                           const unsigned char* lut, unsigned char* img, double* lin) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double3 c = toneLinear(accum, zbuf, i, finalExp, seeThrough, clearT, milkT,
                                 milkX, milkY, milkZ, shoulder);
    lin[i * 3 + 0] = c.x; lin[i * 3 + 1] = c.y; lin[i * 3 + 2] = c.z;
    const uchar3 e = encodePixel(c, lut);
    img[i * 3 + 0] = e.x;
    img[i * 3 + 1] = e.y;
    img[i * 3 + 2] = e.z;
}

// Tonemap + encode into the downloadable RGB8 frame, one thread per pixel.
__global__ void kToneMap(const float3* accum, const float* zbuf, size_t n,
                         double finalExp, int seeThrough,
                         const float* clearT, const float* milkT,
                         double milkX, double milkY, double milkZ, double shoulder,
                         const unsigned char* lut, unsigned char* img) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uchar3 c = tonemapPixel(accum, zbuf, i, finalExp, seeThrough, clearT, milkT,
                            milkX, milkY, milkZ, shoulder, lut);
    img[i * 3 + 0] = c.x;
    img[i * 3 + 1] = c.y;
    img[i * 3 + 2] = c.z;
}

#ifdef FTRACE_D3D11_INTEROP
// Tonemap + encode STRAIGHT INTO the live window's D3D11 texture (RGBA8, opaque alpha).
// Identical maths to kToneMap — only the store differs, so the pixels D3D shows are the
// same bytes the download path would have produced. `W` maps the linear pixel index onto
// the surface's (x,y); the byte x-offset surf2Dwrite wants is x * sizeof(uchar4).
__global__ void kToneMapSurf(const float3* accum, const float* zbuf, size_t n, int W,
                             double finalExp, int seeThrough,
                             const float* clearT, const float* milkT,
                             double milkX, double milkY, double milkZ, double shoulder,
                             const unsigned char* lut, cudaSurfaceObject_t surf) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uchar3 c = tonemapPixel(accum, zbuf, i, finalExp, seeThrough, clearT, milkT,
                            milkX, milkY, milkZ, shoulder, lut);
    int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
    surf2Dwrite(make_uchar4(c.x, c.y, c.z, 255u), surf, x * (int)sizeof(uchar4), y);
}
#endif

// ---------------------------------------------------------------------------
// Host side.

// True if a usable CUDA device is present (cached).
bool available() {
    static int cached = -1;
    if (cached < 0) {
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        cached = (e == cudaSuccess && n > 0) ? 1 : 0;
    }
    return cached == 1;
}

// Opaque uploaded scene: persistent device triangle + light arrays, plus cached per-pixel
// scratch (grown as needed) so a camera_path re-renders without re-uploading geometry.
struct Scene {
    PatSlice* dslice = nullptr;   // -nd: the slice of N-space implicit fields are read on, or null: inactive
    DPTri*   dtris   = nullptr;
    int      nTris   = 0;
    DGeo*    dgeos   = nullptr;   // 2*nTris slots: screen geometry (classify/raster read this)
    DAttr*   dattrs  = nullptr;   // 2*nTris slots: shading attrs, written only for clipped slots
    int*     dflags  = nullptr;   // per-slot kSlotValid|kSlotClear|kSlotClipped bits (dense probe)
    DLight*  dlights = nullptr;
    int      nLights = 0;
    DPrevEnv penv{};                // the calibrated environment (host twin: PreviewLight)
    float3*  denvSpec = nullptr;    // penv.spec's storage
    float3*  denvBg   = nullptr;    // penv.bg's storage
    size_t   nEnvSpec = 0, nEnvBg = 0;   // their lengths, for refresh()
    // Image-skin textures (flattened): per-texture metadata + one shared texel array.
    DTex*    dtexMeta = nullptr;
    float3*  dtexels  = nullptr;
    int      nTex     = 0;
    float*   dstoch   = nullptr;   // O7: shared Gaussianized-plane pool (see DTex::stochOff)
    // Procedural patterns (§4) bound to a triangle's albedo/emission: one flat PatNode pool
    // sliced per pattern by DPattern, plus the grid/scatter sample tables and the flat float
    // pool they read (all uploaded verbatim from the host Scene — same POD, same maths).
    PatNode*     dpatNodes = nullptr;
    DPattern*    dpatterns = nullptr;
    int          nPatterns = 0;
    PatGrid*     dgrids    = nullptr;
    int          nGrids    = 0;
    PatScatter*  dscatters = nullptr;
    int          nScatters = 0;
    float*       ddataPool = nullptr;
    int          nDataPool = 0;
    // The frame's time programs' values (FTSL-TIME 36a, PatOp::TimeVal), as the host computed them
    // at upload: the preview's VM is the fp64 one, and it previews the scene at one time.
    double*      dtimeVals = nullptr;
    int          nTimeVals = 0;
    double       time      = 0.0;
    // Per-hit `mix` side table (one entry per weight-mapped mix MATERIAL, not per triangle).
    DMix*        dmixes    = nullptr;
    int          nMixes    = 0;
    // Per-pixel scratch (sized to the largest W*H seen).
    unsigned long long* vis    = nullptr;
    float3*             accum  = nullptr;
    float*              zbuf   = nullptr;
    unsigned char*      emis   = nullptr;
    float*              clearT = nullptr;   // see-through cumulative transmittance (RGB: 3 per pixel)
    float*              milkT  = nullptr;   // see-through milk (haze) product
    float*              clearRGB = nullptr; // folded 3-float transmittance (see raster.h)
    float               radius = 1.0f;      // geometry half-diagonal: the path-length scale
    size_t              pixCap = 0;
    // Raster bin lists (slot indices by bbox size, rebuilt per frame) + 3 counters.
    int* dbinSmall = nullptr;
    int* dbinMed   = nullptr;
    int* dbinLarge = nullptr;
    int* dbinCnt   = nullptr;
    // Device exposure/tonemap (Pass D): 65536-bin luminance histogram + its pinned host
    // copy (the two exact-p99 rounds), the shared sRGB LUT bytes (uploaded once from
    // raster::srgbLut8()), and the finished RGB8 frame + its pinned download staging
    // (pinned = full PCIe rate; only these ~4MB cross the bus per frame).
    unsigned int*  dhist  = nullptr;   // 65536 bins (device)
    unsigned int*  h_hist = nullptr;   // pinned host copy of dhist
    unsigned char* dlut   = nullptr;   // raster::srgbLut8() bytes (4097)
    unsigned char* dimg   = nullptr;   // final W*H*3 RGB8 (device, pixCap-sized)
    unsigned char* h_img  = nullptr;   // pinned download staging for dimg
    // Per-pass profiling events (stream marks; see renderFrame). [0]=frame start,
    // then after: clearvis, project, raster, shade, clear, tonemap, download.
    cudaEvent_t ev[8] = {};
#ifdef FTRACE_D3D11_INTEROP
    // Zero-copy present target: the live window's D3D11 texture registered with CUDA.
    // Registration is expensive and the texture is stable between resizes, so it is kept
    // here and only redone when bindPresentTarget() is handed a different texture/size.
    cudaGraphicsResource* gfxRes = nullptr;
    void*                 gfxTex = nullptr;   // the ID3D11Texture2D* gfxRes was made from
    int                   gfxW = 0, gfxH = 0;
    bool                  gfxOff = false;     // registration failed once -> stop retrying
#endif
};

// The sample tables a `pattern` expression can reach into (`tex:`, `grid:`, `scatter:`),
// bundled for the shared VM. Built per launch — it is just eight uploaded pointers/counts.
static DPatEnv patEnvOf(const Scene& sc) {
    DPatEnv e;
    e.tex      = sc.dtexMeta;  e.nTex      = sc.nTex;
    e.grids    = sc.dgrids;    e.nGrids    = sc.nGrids;
    e.scatters = sc.dscatters; e.nScatters = sc.nScatters;
    e.dataPool = sc.ddataPool; e.dataPoolN = sc.nDataPool;
    e.slice    = sc.dslice;
    e.time     = sc.time;
    e.tv       = sc.dtimeVals; e.tvF = nullptr; e.nTv = sc.nTimeVals;
    return e;
}

static float3 toF3(const Vec3& v) { return make_float3((float)v.x, (float)v.y, (float)v.z); }

// The preview lights as the device keeps them: `light`'s lights as DLight records, its environment's
// scalars in `penv` (whose spec and bg pointers are the caller's to set), and its two tables.
static void bakeLight(const raster::PreviewLight& light, std::vector<DLight>& hl, DPrevEnv& penv,
                      std::vector<float3>& henv, std::vector<float3>& hbg) {
    hl.assign(light.lights.size(), DLight{});
    for (size_t i = 0; i < light.lights.size(); ++i) {
        const raster::PLight& p = light.lights[i];
        DLight& d = hl[i];
        d.pos = toF3(p.pos); d.dir = toF3(p.dir); d.kind = p.kind;
        d.cosInner = (float)p.cosInner; d.cosOuter = (float)p.cosOuter;
        d.rgb = toF3(p.rgb); d.size = (float)p.size; d.face = toF3(p.face);
    }
    static_assert(kPrevEnvW == raster::kEnvW && kPrevEnvH == raster::kEnvH &&
                  kPrevEnvLevels == raster::kEnvLevels, "device/host preview env layout");
    for (int k = 0; k < 9; ++k) penv.sh[k] = toF3(light.sh[k]);
    penv.fill = (float)light.fill;
    penv.boxProj = light.boxProj ? 1 : 0;
    penv.boxLo = toF3(light.boxLo); penv.boxHi = toF3(light.boxHi);
    penv.probePos = toF3(light.probePos);
    for (int k = 0; k < kPrevEnvLevels; ++k) penv.lvRough[k] = (float)raster::kEnvRough[k];
    henv.resize(light.envSpec.size());
    for (size_t k = 0; k < henv.size(); ++k) henv[k] = toF3(light.envSpec[k]);
    static_assert(kPrevBgW == raster::kBgW && kPrevBgH == raster::kBgH, "device/host preview bg layout");
    hbg.resize(light.envBg.size());
    for (size_t k = 0; k < hbg.size(); ++k) hbg[k] = toF3(light.envBg[k]);
}

// Non-aborting device alloc: returns false on failure (the rasterizer falls back to CPU
// rather than killing the process, unlike the transport CUDA path's CUDA_CHECK).
static bool tryMalloc(void** p, size_t bytes) {
    cudaError_t e = cudaMalloc(p, bytes);
    if (e != cudaSuccess) { *p = nullptr; return false; }
    return true;
}

// Same, for page-locked (pinned) host staging memory.
static bool tryMallocHost(void** p, size_t bytes) {
    cudaError_t e = cudaMallocHost(p, bytes);
    if (e != cudaSuccess) { *p = nullptr; return false; }
    return true;
}

void destroy(Scene* sc) {
    if (!sc) return;
#ifdef FTRACE_D3D11_INTEROP
    // Unregister before anything else: the D3D texture may outlive the scene, and CUDA
    // holds a reference on it until this returns.
    if (sc->gfxRes) cudaGraphicsUnregisterResource(sc->gfxRes);
#endif
    if (sc->dtris)    cudaFree(sc->dtris);
    if (sc->dgeos)    cudaFree(sc->dgeos);
    if (sc->dattrs)   cudaFree(sc->dattrs);
    if (sc->dflags)   cudaFree(sc->dflags);
    if (sc->dlights)  cudaFree(sc->dlights);
    if (sc->denvSpec) cudaFree(sc->denvSpec);
    if (sc->denvBg)   cudaFree(sc->denvBg);
    if (sc->dtexMeta) cudaFree(sc->dtexMeta);
    if (sc->dtexels)  cudaFree(sc->dtexels);
    if (sc->dstoch)   cudaFree(sc->dstoch);
    if (sc->dpatNodes) cudaFree(sc->dpatNodes);
    if (sc->dpatterns) cudaFree(sc->dpatterns);
    if (sc->dgrids)    cudaFree(sc->dgrids);
    if (sc->dscatters) cudaFree(sc->dscatters);
    if (sc->ddataPool) cudaFree(sc->ddataPool);
    if (sc->dslice)    cudaFree(sc->dslice);
    if (sc->dtimeVals) cudaFree(sc->dtimeVals);
    if (sc->dmixes)    cudaFree(sc->dmixes);
    if (sc->vis)      cudaFree(sc->vis);
    if (sc->accum)    cudaFree(sc->accum);
    if (sc->zbuf)     cudaFree(sc->zbuf);
    if (sc->emis)     cudaFree(sc->emis);
    if (sc->clearT)   cudaFree(sc->clearT);
    if (sc->milkT)    cudaFree(sc->milkT);
    if (sc->clearRGB) cudaFree(sc->clearRGB);
    if (sc->dbinSmall) cudaFree(sc->dbinSmall);
    if (sc->dbinMed)   cudaFree(sc->dbinMed);
    if (sc->dbinLarge) cudaFree(sc->dbinLarge);
    if (sc->dbinCnt)   cudaFree(sc->dbinCnt);
    if (sc->dhist)  cudaFree(sc->dhist);
    if (sc->dlut)   cudaFree(sc->dlut);
    if (sc->dimg)   cudaFree(sc->dimg);
    if (sc->h_hist) cudaFreeHost(sc->h_hist);
    if (sc->h_img)  cudaFreeHost(sc->h_img);
    for (int i = 0; i < 8; ++i)
        if (sc->ev[i]) cudaEventDestroy(sc->ev[i]);
    delete sc;
}

Scene* upload(const raster::PreviewGeom& geom, const raster::PreviewLight& light,
              const ::Scene* scene) {
    const std::vector<raster::PTri>& tris = geom.tris;
    if (!available() || tris.empty()) return nullptr;
    // Object-space patterns (`pattern_space object`) are read by the CPU preview only so far.
    if (scene && scene->hasObjectSpacePatterns()) {
        std::fprintf(stderr, "[raster] object-space patterns (pattern_space object) are previewed "
                             "on the CPU so far\n");
        return nullptr;
    }
    Scene* sc = new Scene();
    sc->nTris = (int)tris.size();
    sc->radius = (float)(geom.radius > 0.0 ? geom.radius : 1.0);   // path-length scale
    const std::vector<Texture>* textures = scene ? &scene->textures : nullptr;

    // Bake triangles.
    // Baking DPTri is per-triangle and independent, and an -nd warp re-uploads millions
    // of them on every slider event -- this was ~0.6 s of a 2.5 s rebuild, on one core.
    // The memcpy that follows is a single transfer either way; only the bake threads.
    std::vector<DPTri> h(tris.size());
    (void)ft::parallelFor(tris.size(), 8192, [&](size_t i) {
        const raster::PTri& t = tris[i];
        DPTri& d = h[i];
        d.p0 = toF3(t.p0); d.p1 = toF3(t.p1); d.p2 = toF3(t.p2);
        d.n0 = toF3(t.n0); d.n1 = toF3(t.n1); d.n2 = toF3(t.n2);
        d.color = toF3(t.color);
        d.uv0 = make_float2((float)t.uv0.x, (float)t.uv0.y);
        d.uv1 = make_float2((float)t.uv1.x, (float)t.uv1.y);
        d.uv2 = make_float2((float)t.uv2.x, (float)t.uv2.y);
        d.tex = t.tex;
        d.triplanarScale = (float)t.triplanarScale;
        d.emissive = t.emissive ? 1 : 0;
        d.clear = t.clear ? 1 : 0;
        d.clearTint = make_float3((float)t.clearTint.x, (float)t.clearTint.y,
                                  (float)t.clearTint.z);
        d.hasVcol = t.hasVcol ? 1 : 0;
        d.vc0 = make_float3((float)t.vc0.x, (float)t.vc0.y, (float)t.vc0.z);
        d.vc1 = make_float3((float)t.vc1.x, (float)t.vc1.y, (float)t.vc1.z);
        d.vc2 = make_float3((float)t.vc2.x, (float)t.vc2.y, (float)t.vc2.z);
        d.normalTex = t.normalTex;
        d.tanSign = t.tanSign;
        d.patOwnSide = t.patOwnSide ? 1 : 0;
        d.normalStrength = (float)t.normalStrength;
        d.reflectPat = t.reflectPat;
        d.rough = (float)t.rough;                // RASTER-PBR (host twin: raster.h PShade)
        d.f0 = make_float3((float)t.f0.x, (float)t.f0.y, (float)t.f0.z);
        d.roughPat = t.roughPat; d.roughTex = t.roughTex;
        d.emitPat    = t.emitPat;
        d.mix        = t.mix;
    });
    // Bake the per-hit `mix` side table (raster.h's PMix -> DMix). One entry per
    // weight-mapped mix MATERIAL, so this stays tiny however many triangles index it.
    std::vector<DMix> hmix(geom.mixes.size());
    for (size_t i = 0; i < geom.mixes.size(); ++i) {
        const raster::PMix& m = geom.mixes[i];
        DMix& d = hmix[i];
        d.weightPat = m.weightPat;
        d.weightTex = m.weightTex;
        d.color = toF3(m.b.color);
        d.tex   = m.b.tex;
        d.triplanarScale = (float)m.b.triplanarScale;
        d.normalTex      = m.b.normalTex;
        d.normalStrength = (float)m.b.normalStrength;
        d.reflectPat     = m.b.reflectPat;
        d.rough          = (float)m.b.rough;     // a mix child carries its own lobe
        d.f0             = make_float3((float)m.b.f0.x, (float)m.b.f0.y, (float)m.b.f0.z);
        d.roughPat       = m.b.roughPat; d.roughTex = m.b.roughTex;
        d.emitPat        = m.b.emitPat;
    }
    sc->nMixes = (int)hmix.size();
    // Bake image-skin textures: flatten every texture's LINEAR rgb into one shared texel
    // array, plus per-texture metadata (dims/filter/wrap/offset). Sampling on the device
    // mirrors Texture::sampleRgb / sampleRgbTriplanar exactly.
    //
    // Palette (indexed, §9.3) maps are RESOLVED here rather than uploaded raw: their `rgb`
    // holds an INDEX in the red channel, not a colour, so uploading it verbatim would shade
    // entry 3 of 12 as near-black. Texture::paletteRgb (built by buildReflCoeff) already
    // holds each palette spectrum's linear-sRGB colour, so the flatten substitutes it per
    // texel — the exact colours the host's sampleRgb returns. Indices are categorical, so
    // such a map is forced to NEAREST: bilerping two resolved colours across a palette
    // boundary would invent a colour that is in no spectrum.
    std::vector<DTex>   htexMeta;
    std::vector<float3> htexels;
    std::vector<float>  hstoch;
    if (textures && !textures->empty()) {
        htexMeta.resize(textures->size());
        for (size_t i = 0; i < textures->size(); ++i) {
            const Texture& tx = (*textures)[i];
            DTex& m = htexMeta[i];
            m.w = tx.w; m.h = tx.h;
            m.filter = (tx.filter == TexFilter::Nearest || tx.hasPalette()) ? 0 : 1;
            m.wrap   = (tx.wrap == TexWrap::Clamp) ? 1 : (tx.wrap == TexWrap::Mirror ? 2 : 0);
            m.offset = (int)htexels.size();
            m.valid  = tx.valid() ? 1 : 0;
            m.texels = nullptr;   // patched to the device base once dtexels is allocated
            // O7: append this texture's Gaussianized slice in the order DTex::stochBase
            // documents. Copied verbatim off the host — never re-derived here, or the
            // preview would drift off the render's crop of the image.
            m.stoch = tx.stoch; m.stochOff = -1; m.stochPool = nullptr;
            if (m.valid && tx.stochastic() && !tx.gaussGray.empty()) {
                m.stochOff = (int)hstoch.size();
                hstoch.insert(hstoch.end(), tx.gaussRgb.begin(),  tx.gaussRgb.end());
                hstoch.insert(hstoch.end(), tx.lutRgb.begin(),    tx.lutRgb.end());
                hstoch.insert(hstoch.end(), tx.gaussGray.begin(), tx.gaussGray.end());
                hstoch.insert(hstoch.end(), tx.lutGray.begin(),   tx.lutGray.end());
            } else {
                m.stoch.on = 0;
            }
            if (m.valid && tx.hasPalette() && !tx.paletteRgb.empty()) {
                const int np = (int)tx.paletteRgb.size();
                for (const Vec3& c : tx.rgb) {
                    int idx = (int)(c.x * 255.0 + 0.5);          // red channel IS the index
                    idx = (idx < 0) ? 0 : (idx >= np ? np - 1 : idx);
                    const Vec3& pc = tx.paletteRgb[idx];
                    htexels.push_back(make_float3((float)pc.x, (float)pc.y, (float)pc.z));
                }
            } else if (m.valid) {
                for (const Vec3& c : tx.rgb)
                    htexels.push_back(make_float3((float)c.x, (float)c.y, (float)c.z));
            }
        }
    }
    sc->nTex = (int)htexMeta.size();

    // Bake procedural patterns (§4): one flat PatNode pool sliced per pattern, exactly as
    // render_cuda.cu does, so both backends run the same programs through the same VM.
    std::vector<PatNode>  hpatNodes;
    std::vector<DPattern> hpat;
    if (scene) {
        hpat.resize(scene->patterns.size());
        for (size_t i = 0; i < scene->patterns.size(); ++i) {
            const Pattern& p = scene->patterns[i];
            hpat[i].off = (int)hpatNodes.size();
            hpat[i].n   = (int)p.nodes.size();
            hpatNodes.insert(hpatNodes.end(), p.nodes.begin(), p.nodes.end());
        }
    }
    sc->nPatterns = (int)hpat.size();
    // Bake lights.
    std::vector<DLight> hl;
    std::vector<float3> henv, hbg;
    bakeLight(light, hl, sc->penv, henv, hbg);
    sc->nLights  = (int)hl.size();
    sc->nEnvSpec = henv.size();
    sc->nEnvBg   = hbg.size();

    bool ok = tryMalloc((void**)&sc->dtris,  sizeof(DPTri) * tris.size())
           && tryMalloc((void**)&sc->dgeos,  sizeof(DGeo)  * 2 * tris.size())
           && tryMalloc((void**)&sc->dattrs, sizeof(DAttr) * 2 * tris.size())
           && tryMalloc((void**)&sc->dflags, sizeof(int) * 2 * tris.size())
           && tryMalloc((void**)&sc->dbinSmall, sizeof(int) * 2 * tris.size())
           && tryMalloc((void**)&sc->dbinMed,   sizeof(int) * 2 * tris.size())
           && tryMalloc((void**)&sc->dbinLarge, sizeof(int) * 2 * tris.size())
           && tryMalloc((void**)&sc->dbinCnt,   sizeof(int) * 5)   // 3 counts + med/large tickets
           && tryMalloc((void**)&sc->dhist, 65536 * sizeof(unsigned int))
           && tryMalloc((void**)&sc->dlut,  raster::srgbLut8().size())
           && tryMallocHost((void**)&sc->h_hist, 65536 * sizeof(unsigned int));
    for (int i = 0; ok && i < 8; ++i)
        ok = (cudaEventCreate(&sc->ev[i]) == cudaSuccess);
    if (ok && !hl.empty())
        ok = tryMalloc((void**)&sc->dlights, sizeof(DLight) * hl.size());
    if (ok && !henv.empty())
        ok = tryMalloc((void**)&sc->denvSpec, sizeof(float3) * henv.size());
    if (ok && !hbg.empty())
        ok = tryMalloc((void**)&sc->denvBg, sizeof(float3) * hbg.size());
    if (ok && !htexMeta.empty())
        ok = tryMalloc((void**)&sc->dtexMeta, sizeof(DTex) * htexMeta.size());
    if (ok && !htexels.empty())
        ok = tryMalloc((void**)&sc->dtexels, sizeof(float3) * htexels.size());
    if (ok && !hstoch.empty())
        ok = tryMalloc((void**)&sc->dstoch, sizeof(float) * hstoch.size());
    if (ok && !hpatNodes.empty())
        ok = tryMalloc((void**)&sc->dpatNodes, sizeof(PatNode) * hpatNodes.size());
    if (ok && !hpat.empty())
        ok = tryMalloc((void**)&sc->dpatterns, sizeof(DPattern) * hpat.size());
    if (ok && scene && !scene->grids.empty())
        ok = tryMalloc((void**)&sc->dgrids, sizeof(PatGrid) * scene->grids.size());
    if (ok && scene && !scene->scatters.empty())
        ok = tryMalloc((void**)&sc->dscatters, sizeof(PatScatter) * scene->scatters.size());
    if (ok && scene && !scene->dataPool.empty())
        ok = tryMalloc((void**)&sc->ddataPool, sizeof(float) * scene->dataPool.size());
    if (ok && scene && scene->ndSlice.dims > 3)
        ok = tryMalloc((void**)&sc->dslice, sizeof(PatSlice));
    if (ok && scene && !scene->timeVals.empty())
        ok = tryMalloc((void**)&sc->dtimeVals, sizeof(double) * scene->timeVals.size());
    if (ok && !hmix.empty())
        ok = tryMalloc((void**)&sc->dmixes, sizeof(DMix) * hmix.size());
    if (!ok) { destroy(sc); return nullptr; }

    // The pattern VM reaches a texture through DTex::patScalarAt, which has no texel-array
    // parameter — so each record carries the DEVICE base pointer. It only exists now that
    // dtexels is allocated, hence the patch here (before the meta upload below).
    for (DTex& m : htexMeta) { m.texels = sc->dtexels; m.stochPool = sc->dstoch; }

    if (cudaMemcpy(sc->dtris, h.data(), sizeof(DPTri) * tris.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!hl.empty() &&
        cudaMemcpy(sc->dlights, hl.data(), sizeof(DLight) * hl.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!henv.empty() &&
        cudaMemcpy(sc->denvSpec, henv.data(), sizeof(float3) * henv.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    sc->penv.spec = sc->denvSpec;
    if (!hbg.empty() &&
        cudaMemcpy(sc->denvBg, hbg.data(), sizeof(float3) * hbg.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    sc->penv.bg = sc->denvBg;
    if (!htexMeta.empty() &&
        cudaMemcpy(sc->dtexMeta, htexMeta.data(), sizeof(DTex) * htexMeta.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!htexels.empty() &&
        cudaMemcpy(sc->dtexels, htexels.data(), sizeof(float3) * htexels.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!hstoch.empty() &&
        cudaMemcpy(sc->dstoch, hstoch.data(), sizeof(float) * hstoch.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!hpatNodes.empty() &&
        cudaMemcpy(sc->dpatNodes, hpatNodes.data(), sizeof(PatNode) * hpatNodes.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (!hpat.empty() &&
        cudaMemcpy(sc->dpatterns, hpat.data(), sizeof(DPattern) * hpat.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    if (sc->dslice &&
        cudaMemcpy(sc->dslice, &scene->ndSlice, sizeof(PatSlice), cudaMemcpyHostToDevice) != cudaSuccess) {
        destroy(sc);
        return nullptr;
    }
    if (scene && !scene->grids.empty()) {
        sc->nGrids = (int)scene->grids.size();
        if (cudaMemcpy(sc->dgrids, scene->grids.data(), sizeof(PatGrid) * scene->grids.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    }
    if (scene && !scene->scatters.empty()) {
        sc->nScatters = (int)scene->scatters.size();
        if (cudaMemcpy(sc->dscatters, scene->scatters.data(),
                       sizeof(PatScatter) * scene->scatters.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    }
    if (scene && !scene->dataPool.empty()) {
        sc->nDataPool = (int)scene->dataPool.size();
        if (cudaMemcpy(sc->ddataPool, scene->dataPool.data(),
                       sizeof(float) * scene->dataPool.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    }
    if (scene) sc->time = scene->time;
    if (scene && !scene->timeVals.empty()) {
        sc->nTimeVals = (int)scene->timeVals.size();
        if (cudaMemcpy(sc->dtimeVals, scene->timeVals.data(), sizeof(double) * scene->timeVals.size(),
                       cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    }
    if (!hmix.empty() &&
        cudaMemcpy(sc->dmixes, hmix.data(), sizeof(DMix) * hmix.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    // The EXACT sRGB table bytes the host tonemap indexes — sharing it is part of the
    // byte-identity guarantee of the device tonemap (see kToneMap / encodeSrgb).
    if (cudaMemcpy(sc->dlut, raster::srgbLut8().data(), raster::srgbLut8().size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) { destroy(sc); return nullptr; }
    return sc;
}

bool refresh(Scene* sc, const raster::PreviewLight& light, const ::Scene* scene) {
    if (!sc) return false;
    std::vector<DLight> hl;
    std::vector<float3> henv, hbg;
    DPrevEnv penv = sc->penv;
    bakeLight(light, hl, penv, henv, hbg);
    const size_t nTv = scene ? scene->timeVals.size() : 0;
    if ((int)hl.size() != sc->nLights || henv.size() != sc->nEnvSpec || hbg.size() != sc->nEnvBg ||
        (int)nTv != sc->nTimeVals)
        return false;
    if (!hl.empty() &&
        cudaMemcpy(sc->dlights, hl.data(), sizeof(DLight) * hl.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (!henv.empty() &&
        cudaMemcpy(sc->denvSpec, henv.data(), sizeof(float3) * henv.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (!hbg.empty() &&
        cudaMemcpy(sc->denvBg, hbg.data(), sizeof(float3) * hbg.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    if (nTv > 0 &&
        cudaMemcpy(sc->dtimeVals, scene->timeVals.data(), sizeof(double) * nTv, cudaMemcpyHostToDevice) != cudaSuccess)
        return false;
    sc->penv = penv;
    if (scene) sc->time = scene->time;
    return true;
}

// Grow the cached per-pixel scratch to hold N pixels (freeing + reallocating on growth).
static bool ensurePix(Scene* sc, size_t N) {
    if (N <= sc->pixCap && sc->vis) return true;
    if (sc->vis)    { cudaFree(sc->vis);    sc->vis = nullptr; }
    if (sc->accum)  { cudaFree(sc->accum);  sc->accum = nullptr; }
    if (sc->zbuf)   { cudaFree(sc->zbuf);   sc->zbuf = nullptr; }
    if (sc->emis)   { cudaFree(sc->emis);   sc->emis = nullptr; }
    if (sc->clearT) { cudaFree(sc->clearT); sc->clearT = nullptr; }
    if (sc->milkT)  { cudaFree(sc->milkT);  sc->milkT = nullptr; }
    if (sc->clearRGB) { cudaFree(sc->clearRGB); sc->clearRGB = nullptr; }
    if (sc->dimg)   { cudaFree(sc->dimg);   sc->dimg = nullptr; }
    if (sc->h_img)  { cudaFreeHost(sc->h_img); sc->h_img = nullptr; }
    sc->pixCap = 0;
    bool ok = tryMalloc((void**)&sc->vis,    sizeof(unsigned long long) * N)
           && tryMalloc((void**)&sc->accum,  sizeof(float3) * N)
           && tryMalloc((void**)&sc->zbuf,   sizeof(float) * N)
           && tryMalloc((void**)&sc->emis,   sizeof(unsigned char) * N)
           && tryMalloc((void**)&sc->clearT, sizeof(float) * N * 6)   // 6 while accumulating
           && tryMalloc((void**)&sc->milkT,  sizeof(float) * N * 2)   // thickness + rim
           && tryMalloc((void**)&sc->clearRGB, sizeof(float) * N * 3)
           && tryMalloc((void**)&sc->dimg,   N * 3)
           && tryMallocHost((void**)&sc->h_img, N * 3);
    if (!ok) return false;
    sc->pixCap = N;
    return true;
}

// --- optional per-pass profiling (see raster_cuda.h). Passes are timed with CUDA
// events recorded into the stream between passes: the GPU timestamps each mark as it
// reaches it, so the windows have exactly the same composition as the old synced wall
// clocks (any host-readback bubbles inside a pass are included) WITHOUT renderFrame
// having to synchronize after every pass. The frame runs sync-free except for its real
// data dependencies (first-frame histogram readbacks, final image download); event
// pairs are resolved once per frame after that download has fenced everything.
static bool g_prof = false;
static Prof g_profAcc;
void profEnable(bool on) { g_prof = on; }
Prof profTake() { Prof p = g_profAcc; g_profAcc = Prof(); return p; }
static inline void paddEv(double& acc, cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, a, b) == cudaSuccess) acc += ms;
}

// Resolve the per-pass event pairs into the profiling tally. Call only after something
// has fenced the frame (the image download, or the interop unmap's stream sync).
static void profResolve(Scene* sc) {
    if (!g_prof) return;
    if (cudaEventSynchronize(sc->ev[7]) == cudaSuccess) {
        paddEv(g_profAcc.clearvis_ms, sc->ev[0], sc->ev[1]);
        paddEv(g_profAcc.project_ms,  sc->ev[1], sc->ev[2]);
        paddEv(g_profAcc.raster_ms,   sc->ev[2], sc->ev[3]);
        paddEv(g_profAcc.shade_ms,    sc->ev[3], sc->ev[4]);
        paddEv(g_profAcc.clear_ms,    sc->ev[4], sc->ev[5]);
        paddEv(g_profAcc.expose_ms,   sc->ev[5], sc->ev[6]);
        paddEv(g_profAcc.download_ms, sc->ev[6], sc->ev[7]);
    }
    ++g_profAcc.frames;
}

// Everything a frame needs EXCEPT the final tonemap store: geometry projection, raster,
// shading, the optional see-through pass, and the auto-exposure anchor. Split out so the
// two ways of delivering the pixels — download an RGB8 buffer (renderFrame) or write the
// live window's D3D texture in place (renderFrameToTarget) — share one implementation and
// differ only in their last kernel. `finalExp` receives the exposure the tonemap applies.
// Returns false on any device failure (the caller then falls back to the CPU rasterizer).
static bool renderCore(Scene* sc, const Camera& cam, int W, int H,
                       double exposure, bool autoExpose, double* lockAnchor,
                       bool seeThrough, double glassClarity, double hazeCap,
                       double& finalExp, int& gPix, int& TPBout) {
    if (!sc || sc->nTris == 0 || W <= 0 || H <= 0) return false;
    const size_t N = (size_t)W * H;
    if (!ensurePix(sc, N)) return false;

    DCam dc;
    dc.eye = toF3(cam.eye); dc.u = toF3(cam.u); dc.v = toF3(cam.v); dc.w = toF3(cam.w);
    dc.tanHalfX = (float)cam.tanHalfX; dc.tanHalfY = (float)cam.tanHalfY;
    dc.projection = cam.projection;
    dc.rEdge = (float)cam.rEdge;
    // O8 stage 2. The preview draws this camera at W*H, which need not be the camera's own
    // film resolution, so pass W/H as the pixel-count override. spp = 1: the rasterizer
    // takes exactly one un-jittered sample per pixel.
    dc.fwPerDist = (float)cam.footprintPerDist(1, W, H);

    const float3 bg = make_float3(0.06f, 0.07f, 0.09f);
    const float  EMIS_BOOST = 4.0f;

    // See-through (clear-glass) preview parameters — identical to raster::renderFrame's.
    const double kMilkPerSurface = std::max(0.0, (1.0 - glassClarity)) * 0.55;
    const double kRimStrength    = 0.55;

    // Per-pass stream marks (no-ops unless profiling; resolved after the download).
    auto rec = [&](int i) { if (g_prof) cudaEventRecord(sc->ev[i], 0); };

    rec(0);
    if (cudaMemset(sc->vis, 0, sizeof(unsigned long long) * N) != cudaSuccess) return false;
    rec(1);

    const int TPB = 256;
    int gTris  = (sc->nTris + TPB - 1) / TPB;
    int gSlots = (2 * sc->nTris + TPB - 1) / TPB;
    gPix   = (int)((N + TPB - 1) / TPB);
    TPBout = TPB;

    kProject<<<gTris, TPB>>>(sc->dtris, sc->nTris, dc, W, H, sc->dgeos, sc->dattrs, sc->dflags);
    rec(2);
    // Bin the slots by bbox size, then rasterize each bin at a matching parallel width
    // (thread / warp / block per sub-triangle). Every (slot,row) runs the exact row maths
    // of the old single kernel and atomicMax merges order-independently, so the result is
    // bit-identical while a screen-filling quad no longer serializes on one thread.
    if (cudaMemset(sc->dbinCnt, 0, 5 * sizeof(int)) != cudaSuccess) return false;   // counts + tickets
    kClassify<<<gSlots, TPB>>>(sc->dgeos, sc->dflags, 2 * sc->nTris, W, H, seeThrough ? 1 : 0,
                               sc->dbinSmall, sc->dbinMed, sc->dbinLarge, sc->dbinCnt);
    // The raster kernels read their bin count from dbinCnt, so nothing here waits on
    // the classify results. Small gets a 1-thread-per-item upper-bound grid (all slots
    // could be small); med/large get fixed device-filling grids and self-balance via
    // their ticket queues. Excess threads/blocks exit after one cached 4-byte load.
    kRasterSmall<<<gSlots, TPB>>>(sc->dgeos, sc->dflags, sc->dbinSmall, sc->dbinCnt,
                                  W, H, seeThrough ? 1 : 0, sc->vis);
    kRasterMed<<<2048, TPB>>>(sc->dgeos, sc->dflags, sc->dbinMed, sc->dbinCnt,
                              W, H, seeThrough ? 1 : 0, sc->vis);
    kRasterLarge<<<768, TPB>>>(sc->dgeos, sc->dflags, sc->dbinLarge, sc->dbinCnt,
                               W, H, seeThrough ? 1 : 0, sc->vis);
    rec(3);
    kShade<<<gPix, TPB>>>(sc->dtris, sc->dgeos, sc->dattrs, sc->dflags, sc->vis,
                          sc->dlights, sc->nLights,
                          sc->penv,
                          dc, W, H, bg, EMIS_BOOST,
                          sc->dtexMeta, sc->dtexels, sc->nTex,
                          sc->dpatNodes, sc->dpatterns, sc->nPatterns, patEnvOf(*sc),
                          sc->dmixes, sc->nMixes,
                          sc->accum, sc->zbuf, sc->emis);
    rec(4);

    // See-through clear pass: reset clearT/milkT to 1 and accumulate each clear surface's
    // transmittance/haze against the now-complete opaque depth (sc->zbuf, written by kShade).
    if (seeThrough) {
        // clearT is 6 floats per pixel, so it needs its own grid: gPix only covers N
        // threads, and kFillF's `i >= n` guard would silently leave five sixths of the
        // buffer at whatever the last frame left there.
        const int gClr6 = (int)((N * 6 + TPB - 1) / TPB);
        kFillF<<<gClr6, TPB>>>(sc->clearT, 0.0f, N * 6);   // sums, so they start at 0
        kFillF<<<gPix, TPB>>>(sc->milkT,  0.0f, N);        // thickness: a sum
        kFillF<<<gPix, TPB>>>(sc->milkT + N, 1.0f, N);     // rim: a min of (1-r)
        // Stream order already runs kClear after both fills complete.
        kClear<<<gSlots, TPB>>>(sc->dtris, sc->dgeos, sc->dattrs, sc->dflags, 2 * sc->nTris,
                                sc->zbuf, dc, W, H,
                                (float)glassClarity, (float)kMilkPerSurface, (float)kRimStrength,
                                (float)(1.0 / ((sc->radius > 0.0f ? (double)sc->radius : 1.0) * 0.05)),
                                sc->clearT, sc->milkT);
        {
            const double L0d = (sc->radius > 0.0f ? (double)sc->radius : 1.0) * 0.05;
            const double mp  = fmax(0.0, 1.0 - glassClarity) * 0.55;
            const double kH  = (mp > 0.0 && mp < 1.0) ? -log(1.0 - mp) / L0d : 0.0;
            kFold<<<gPix, TPB>>>(sc->clearT, sc->clearRGB, sc->milkT, (int)N,
                                 hazeCap < 1.0 ? (float)fmax(0.0, 1.0 - hazeCap) : 0.0f,
                                 (float)L0d, (float)(1.0 / L0d), (float)kH);
        }
    }
    rec(5);   // recorded either way; the clear window is simply ~0 when see-through is off

    // Pass D: exposure + tonemap on the DEVICE (twin of raster::exposeAndEncodeT — see
    // the kernels above). The p99 auto-exposure anchor needs the exact k-th smallest
    // qualifying luminance; non-negative floats order like their bit patterns, so two
    // 65536-bin histogram rounds (top 16 bits, then low 16 within the winning bin) find
    // that exact value with no sort and only a 256KB readback per round. eAuto / the
    // lockAnchor handshake stay on the host, mirroring the host tail line for line.
    const double expComp = (exposure > 0.0) ? exposure : 1.0;
    double eAuto = 1.0;
    if (autoExpose) {
        if (lockAnchor && *lockAnchor > 0.0) {
            eAuto = *lockAnchor;                    // reuse the path's locked anchor
        } else {
            unsigned int cut[2] = {0, 0};           // winning top-16 / low-16 bin
            size_t total = 0, rank = 0;
            for (int round = 0; round < 2; ++round) {
                if (cudaMemset(sc->dhist, 0, 65536 * sizeof(unsigned int)) != cudaSuccess) return false;
                if (round == 0)
                    kLumHist1<<<gPix, TPB>>>(sc->accum, sc->zbuf, sc->emis, N, sc->dhist);
                else
                    kLumHist2<<<gPix, TPB>>>(sc->accum, sc->zbuf, sc->emis, N, cut[0], sc->dhist);
                if (cudaMemcpy(sc->h_hist, sc->dhist, 65536 * sizeof(unsigned int),
                               cudaMemcpyDeviceToHost) != cudaSuccess) return false;   // syncs
                if (round == 0) {
                    for (int b = 0; b < 65536; ++b) total += sc->h_hist[b];
                    if (total == 0) break;          // no lit surfaces: eAuto stays 1
                    rank = (size_t)(0.99 * (total - 1));   // the host tail's exact k
                }
                size_t cum = 0;                     // descend to the bin holding rank #k
                for (int b = 0; b < 65536; ++b) {
                    size_t c = sc->h_hist[b];
                    if (rank < cum + c) { cut[round] = (unsigned int)b; rank -= cum; break; }
                    cum += c;
                }
            }
            if (total > 0) {
                unsigned int bits = (cut[0] << 16) | cut[1];
                float p99f;                          // exact k-th smallest luminance
                std::memcpy(&p99f, &bits, sizeof(float));
                const double p99 = (double)p99f;     // widening is exact, as on the host
                eAuto = (p99 > 0.0) ? kAutoExposureTarget / p99 : 1.0;
            }
            if (lockAnchor) *lockAnchor = eAuto;     // first frame sets the anchor
        }
    }
    finalExp = eAuto * expComp;
    return true;
}

std::vector<uint8_t> renderFrame(Scene* sc, const Camera& cam, int W, int H, int nThreads,
                                 double exposure, bool autoExpose, double* lockAnchor,
                                 bool seeThrough, double glassClarity, double hazeCap,
                                 double shoulder) {
    std::vector<uint8_t> empty;
    (void)nThreads;   // whole frame (incl. expose/tonemap) runs on the device now
    double finalExp = 1.0;
    int gPix = 0, TPB = 0;
    if (!renderCore(sc, cam, W, H, exposure, autoExpose, lockAnchor, seeThrough,
                    glassClarity, hazeCap, finalExp, gPix, TPB)) return empty;
    const size_t N = (size_t)W * H;

    kToneMap<<<gPix, TPB>>>(sc->accum, sc->zbuf, N, finalExp, seeThrough ? 1 : 0,
                            sc->clearRGB, sc->milkT,
                            raster::kMilkColor.x, raster::kMilkColor.y, raster::kMilkColor.z,
                            shoulder, sc->dlut, sc->dimg);
    if (g_prof) cudaEventRecord(sc->ev[6], 0);

    // Download ONLY the finished RGB8 frame through the pinned staging buffer. This
    // blocking copy fences every pass enqueued above; a poisoned context surfaces in
    // its return code (or the earlier readbacks'), and the sticky-error sweep below
    // catches kernel-launch failures that never poisoned a blocking call.
    if (cudaMemcpy(sc->h_img, sc->dimg, N * 3, cudaMemcpyDeviceToHost) != cudaSuccess) return empty;
    if (g_prof) cudaEventRecord(sc->ev[7], 0);
    if (cudaGetLastError() != cudaSuccess) return empty;
    profResolve(sc);
    return std::vector<uint8_t>(sc->h_img, sc->h_img + N * 3);
}

bool toneProbe(const float* accum, const float* zbuf, const float* clearRGB, const float* milkT,
               size_t n, double finalExp, bool seeThrough, double shoulder,
               std::vector<uint8_t>& out, std::vector<double>& lin) {
    if (!available() || n == 0) return false;
    float3* dAccum = nullptr;
    float *dZ = nullptr, *dClear = nullptr, *dMilk = nullptr;
    unsigned char *dLut = nullptr, *dImg = nullptr;
    double* dLin = nullptr;
    const auto& lut = raster::srgbLut8();
    bool ok = cudaMalloc((void**)&dAccum, n * sizeof(float3)) == cudaSuccess &&
              cudaMalloc((void**)&dZ, n * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&dClear, n * 3 * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&dMilk, n * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**)&dLut, lut.size()) == cudaSuccess &&
              cudaMalloc((void**)&dImg, n * 3) == cudaSuccess &&
              cudaMalloc((void**)&dLin, n * 3 * sizeof(double)) == cudaSuccess;
    ok = ok && cudaMemcpy(dAccum, accum, n * sizeof(float3), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dZ, zbuf, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dClear, clearRGB, n * 3 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dMilk, milkT, n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dLut, lut.data(), lut.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    if (ok) {
        const int TPB = 256;
        kToneProbe<<<(int)((n + TPB - 1) / TPB), TPB>>>(dAccum, dZ, n, finalExp, seeThrough ? 1 : 0,
                                                        dClear, dMilk, raster::kMilkColor.x, raster::kMilkColor.y,
                                                        raster::kMilkColor.z, shoulder, dLut, dImg, dLin);
        out.assign(n * 3, 0);
        lin.assign(n * 3, 0.0);
        ok = cudaMemcpy(out.data(), dImg, n * 3, cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(lin.data(), dLin, n * 3 * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaGetLastError() == cudaSuccess;
    }
    cudaFree(dAccum); cudaFree(dZ); cudaFree(dClear); cudaFree(dMilk); cudaFree(dLut); cudaFree(dImg);
    cudaFree(dLin);
    return ok;
}

// ---------------------------------------------------------------------------
// Zero-copy present: render straight into the live window's D3D11 texture.

#ifdef FTRACE_D3D11_INTEROP

bool bindPresentTarget(Scene* sc, void* d3d11Device, void* d3d11Texture, int W, int H) {
    if (!sc || !d3d11Texture || W <= 0 || H <= 0) return false;
    (void)d3d11Device;   // the texture carries its device; kept in the API for clarity
    // Already registered to this exact texture at this size? Nothing to do — registration
    // is far too expensive to redo per frame. (The comparison is safe even though the old
    // texture may have been released: CUDA holds a reference on a registered resource, so a
    // NEW texture can never land on a still-registered one's address.)
    if (sc->gfxRes && sc->gfxTex == d3d11Texture && sc->gfxW == W && sc->gfxH == H) return true;
    if (sc->gfxOff) return false;   // known-unavailable: don't pay for a doomed register per frame
    if (sc->gfxRes) {
        cudaGraphicsUnregisterResource(sc->gfxRes);
        sc->gfxRes = nullptr; sc->gfxTex = nullptr; sc->gfxW = sc->gfxH = 0;
    }
    // A failure here is the normal, expected outcome when D3D picked a DIFFERENT adapter
    // than the CUDA device (hybrid iGPU/dGPU laptops): the texture lives on a GPU this
    // context cannot touch. The caller then keeps using the download path.
    cudaError_t e = cudaGraphicsD3D11RegisterResource(
        &sc->gfxRes, (ID3D11Resource*)d3d11Texture, cudaGraphicsRegisterFlagsSurfaceLoadStore);
    if (e != cudaSuccess) {
        sc->gfxRes = nullptr;
        sc->gfxOff = true;           // the cause (wrong adapter) doesn't heal; stop trying
        cudaGetLastError();          // clear the sticky error so later frames aren't poisoned
        return false;
    }
    sc->gfxTex = d3d11Texture; sc->gfxW = W; sc->gfxH = H;
    return true;
}

bool renderFrameToTarget(Scene* sc, const Camera& cam, int W, int H, int nThreads,
                         double exposure, bool autoExpose, double* lockAnchor,
                         bool seeThrough, double glassClarity, double hazeCap,
                         double shoulder) {
    (void)nThreads;
    if (!sc || !sc->gfxRes || sc->gfxW != W || sc->gfxH != H) return false;
    double finalExp = 1.0;
    int gPix = 0, TPB = 0;
    if (!renderCore(sc, cam, W, H, exposure, autoExpose, lockAnchor, seeThrough,
                    glassClarity, hazeCap, finalExp, gPix, TPB)) return false;
    const size_t N = (size_t)W * H;

    // Map the D3D texture into CUDA's address space, grab its array, and write the
    // tonemapped bytes into it directly. D3D is blocked from the texture between map and
    // unmap — which is why the caller must hold the presenter's device lock across this.
    if (cudaGraphicsMapResources(1, &sc->gfxRes, 0) != cudaSuccess) { cudaGetLastError(); return false; }
    cudaArray_t arr = nullptr;
    bool okFrame = false;
    if (cudaGraphicsSubResourceGetMappedArray(&arr, sc->gfxRes, 0, 0) == cudaSuccess && arr) {
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = arr;
        cudaSurfaceObject_t surf = 0;
        if (cudaCreateSurfaceObject(&surf, &rd) == cudaSuccess) {
            kToneMapSurf<<<gPix, TPB>>>(sc->accum, sc->zbuf, N, W, finalExp, seeThrough ? 1 : 0,
                                        sc->clearRGB, sc->milkT,
                                        raster::kMilkColor.x, raster::kMilkColor.y, raster::kMilkColor.z,
                                        shoulder, sc->dlut, surf);
            if (g_prof) cudaEventRecord(sc->ev[6], 0);
            cudaDestroySurfaceObject(surf);
            okFrame = true;
        }
    }
    if (cudaGraphicsUnmapResources(1, &sc->gfxRes, 0) != cudaSuccess) okFrame = false;
    if (g_prof) cudaEventRecord(sc->ev[7], 0);   // "download" window: ~0, nothing crosses the bus
    // The blocking download used to be the frame's fence AND its error check; with the
    // image never leaving the device, this sync takes over both jobs. It also guarantees
    // the tonemap has actually landed in the texture before D3D presents it.
    if (cudaStreamSynchronize(0) != cudaSuccess) okFrame = false;
    if (cudaGetLastError() != cudaSuccess) okFrame = false;
    profResolve(sc);
    return okFrame;
}

#else   // no interop on this platform/toolchain: always fail so callers use the download path

bool bindPresentTarget(Scene*, void*, void*, int, int) { return false; }
bool renderFrameToTarget(Scene*, const Camera&, int, int, int, double, bool, double*,
                         bool, double, double, double) { return false; }

#endif


// ---- Resident N-D complex ---------------------------------------------------------
// One thread per vertex: rotate into N-space and keep the first three coordinates. Only
// the first three ROWS of R are read, which is the whole argument for why an orthographic
// projection of an N-D rotation is a 3xN matrix.
__global__ static void kNdProject(const float* pos, int nv, int n, const float* R,
                                  float cx, float cy, float cz, float* proj) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= nv) return;
    const float* P = pos + (size_t)v * n;
    float q[3];
    for (int i = 0; i < 3; ++i) {
        float acc = 0.0f;
        const float* Ri = R + (size_t)i * n;
        for (int j = 0; j < n; ++j) acc += Ri[j] * P[j];
        q[i] = acc;
    }
    proj[(size_t)v * 3 + 0] = q[0] + cx;
    proj[(size_t)v * 3 + 1] = q[1] + cy;
    proj[(size_t)v * 3 + 2] = q[2] + cz;
}

// Face normal and the three Thurmer-Wuthrich corner angles, per complex triangle. A
// degenerate triangle gets a zero normal, which can never clear the crease threshold, so
// it drops out of the gather below without needing a separate test.
__global__ static void kNdFace(const float* proj, const int* tvi, int ntri,
                               float* fn, float* ang) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntri) return;
    const int a = tvi[i * 3 + 0], b = tvi[i * 3 + 1], c = tvi[i * 3 + 2];
    const float3 P0 = make_float3(proj[(size_t)a*3+0], proj[(size_t)a*3+1], proj[(size_t)a*3+2]);
    const float3 P1 = make_float3(proj[(size_t)b*3+0], proj[(size_t)b*3+1], proj[(size_t)b*3+2]);
    const float3 P2 = make_float3(proj[(size_t)c*3+0], proj[(size_t)c*3+1], proj[(size_t)c*3+2]);
    float3 cr = cross3(P1 - P0, P2 - P0);
    const float l = sqrtf(dot3(cr, cr));
    const float3 fnv = (l > 1e-18f) ? cr * (1.0f / l) : make_float3(0.0f, 0.0f, 0.0f);
    fn[i * 3 + 0] = fnv.x; fn[i * 3 + 1] = fnv.y; fn[i * 3 + 2] = fnv.z;
    const float3 V[3] = {P0, P1, P2};
    for (int k = 0; k < 3; ++k) {
        const float3 A = V[k];
        float3 e1 = V[(k + 1) % 3] - A, e2 = V[(k + 2) % 3] - A;
        const float l1 = sqrtf(dot3(e1, e1)), l2 = sqrtf(dot3(e2, e2));
        float t = 0.0f;
        if (l1 >= 1e-18f && l2 >= 1e-18f) {
            float ca = dot3(e1, e2) / (l1 * l2);
            ca = ca < -1.0f ? -1.0f : (ca > 1.0f ? 1.0f : ca);
            t = acosf(ca);
        }
        ang[i * 3 + k] = t;
    }
}

// The crease gather, then write positions and normals into the uploaded DPTri. Mirrors
// meshFinishTris' fan average: each corner sums the incident faces whose normal is within
// the crease angle, weighted by the corner angle.
__global__ static void kNdWrite(const float* proj, const int* tvi, int ntri,
                                const float* fn, const float* ang,
                                const unsigned* voff, const unsigned* vcorner,
                                float cosThresh, DPTri* tris, float* outNrm) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntri) return;
    const int idx[3] = {tvi[i * 3 + 0], tvi[i * 3 + 1], tvi[i * 3 + 2]};
    const float3 fni = make_float3(fn[i*3+0], fn[i*3+1], fn[i*3+2]);
    float3 P[3], N[3];
    for (int c = 0; c < 3; ++c) {
        const int v = idx[c];
        P[c] = make_float3(proj[(size_t)v*3+0], proj[(size_t)v*3+1], proj[(size_t)v*3+2]);
        float3 sum = make_float3(0.0f, 0.0f, 0.0f);
        for (unsigned k = voff[v], e = voff[v + 1]; k < e; ++k) {
            const unsigned cid = vcorner[k];
            const float3 fnj = make_float3(fn[(cid/3)*3+0], fn[(cid/3)*3+1], fn[(cid/3)*3+2]);
            if (dot3(fni, fnj) >= cosThresh) sum = sum + fnj * ang[cid];
        }
        const float l = sqrtf(dot3(sum, sum));
        N[c] = (l > 1e-12f) ? sum * (1.0f / l) : fni;
    }
    if (tris) {
        DPTri& t = tris[i];
        t.p0 = P[0]; t.p1 = P[1]; t.p2 = P[2];
        t.n0 = N[0]; t.n1 = N[1]; t.n2 = N[2];
    }
    if (outNrm)
        for (int c = 0; c < 3; ++c) {
            outNrm[(size_t)i*9 + c*3 + 0] = N[c].x;
            outNrm[(size_t)i*9 + c*3 + 1] = N[c].y;
            outNrm[(size_t)i*9 + c*3 + 2] = N[c].z;
        }
}


// ---- Resident N-D complex: host side ----------------------------------------------
struct NdResident {
    float*    pos = nullptr;     // nv * n
    int*      tvi = nullptr;     // ntri * 3
    unsigned* voff = nullptr;    // nv + 1
    unsigned* vcorner = nullptr; // ntri * 3
    float*    proj = nullptr;    // nv * 3
    float*    fn = nullptr;      // ntri * 3
    float*    ang = nullptr;     // ntri * 3
    float*    R = nullptr;       // 3 * n
    int nv = 0, n = 0, ntri = 0;
    float cosThresh = 0.0f;
};

NdResident* ndUpload(const double* pos, int nv, int n, const int* tvi, int ntri,
                     const unsigned* voff, const unsigned* vcorner, double creaseDeg) {
    if (!available() || nv <= 0 || ntri <= 0 || n < 3) return nullptr;
    NdResident* nd = new NdResident();
    nd->nv = nv; nd->n = n; nd->ntri = ntri;
    nd->cosThresh = (float)std::cos(creaseDeg * 3.14159265358979323846 / 180.0);
    std::vector<float> hp((size_t)nv * n);
    for (size_t k = 0; k < hp.size(); ++k) hp[k] = (float)pos[k];
    bool ok = cudaMalloc(&nd->pos, sizeof(float) * hp.size()) == cudaSuccess
           && cudaMalloc(&nd->tvi, sizeof(int) * (size_t)ntri * 3) == cudaSuccess
           && cudaMalloc(&nd->voff, sizeof(unsigned) * ((size_t)nv + 1)) == cudaSuccess
           && cudaMalloc(&nd->vcorner, sizeof(unsigned) * (size_t)ntri * 3) == cudaSuccess
           && cudaMalloc(&nd->proj, sizeof(float) * (size_t)nv * 3) == cudaSuccess
           && cudaMalloc(&nd->fn, sizeof(float) * (size_t)ntri * 3) == cudaSuccess
           && cudaMalloc(&nd->ang, sizeof(float) * (size_t)ntri * 3) == cudaSuccess
           && cudaMalloc(&nd->R, sizeof(float) * 3 * (size_t)n) == cudaSuccess;
    if (ok) ok = cudaMemcpy(nd->pos, hp.data(), sizeof(float) * hp.size(), cudaMemcpyHostToDevice) == cudaSuccess
             && cudaMemcpy(nd->tvi, tvi, sizeof(int) * (size_t)ntri * 3, cudaMemcpyHostToDevice) == cudaSuccess
             && cudaMemcpy(nd->voff, voff, sizeof(unsigned) * ((size_t)nv + 1), cudaMemcpyHostToDevice) == cudaSuccess
             && cudaMemcpy(nd->vcorner, vcorner, sizeof(unsigned) * (size_t)ntri * 3, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) { ndDestroy(nd); return nullptr; }
    return nd;
}

void ndDestroy(NdResident* nd) {
    if (!nd) return;
    if (nd->pos) cudaFree(nd->pos);
    if (nd->tvi) cudaFree(nd->tvi);
    if (nd->voff) cudaFree(nd->voff);
    if (nd->vcorner) cudaFree(nd->vcorner);
    if (nd->proj) cudaFree(nd->proj);
    if (nd->fn) cudaFree(nd->fn);
    if (nd->ang) cudaFree(nd->ang);
    if (nd->R) cudaFree(nd->R);
    delete nd;
}

// Shared by ndReproject and ndProbe: upload the matrix and run the three kernels.
static bool ndRun(NdResident* nd, const double* R3n, double cx, double cy, double cz,
                  DPTri* tris, float* outNrm) {
    if (!nd) return false;
    std::vector<float> hr((size_t)3 * nd->n);
    for (size_t k = 0; k < hr.size(); ++k) hr[k] = (float)R3n[k];
    if (cudaMemcpy(nd->R, hr.data(), sizeof(float) * hr.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) return false;
    const int TPB = 256;
    kNdProject<<<(nd->nv + TPB - 1) / TPB, TPB>>>(nd->pos, nd->nv, nd->n, nd->R,
                                                       (float)cx, (float)cy, (float)cz, nd->proj);
    kNdFace<<<(nd->ntri + TPB - 1) / TPB, TPB>>>(nd->proj, nd->tvi, nd->ntri, nd->fn, nd->ang);
    kNdWrite<<<(nd->ntri + TPB - 1) / TPB, TPB>>>(nd->proj, nd->tvi, nd->ntri, nd->fn,
                                                       nd->ang, nd->voff, nd->vcorner,
                                                       nd->cosThresh, tris, outNrm);
    return cudaDeviceSynchronize() == cudaSuccess && cudaGetLastError() == cudaSuccess;
}

bool ndReproject(Scene* sc, NdResident* nd, const double* R3n,
                 double cx, double cy, double cz, int triOffset) {
    if (!sc || !nd || triOffset < 0 || triOffset + nd->ntri > sc->nTris) return false;
    return ndRun(nd, R3n, cx, cy, cz, sc->dtris + triOffset, nullptr);
}

bool ndProbe(NdResident* nd, const double* R3n, double cx, double cy, double cz,
             float* outProj, float* outNrm) {
    if (!available() || !nd) return false;
    float* dN = nullptr;
    if (cudaMalloc(&dN, sizeof(float) * (size_t)nd->ntri * 9) != cudaSuccess) return false;
    bool ok = ndRun(nd, R3n, cx, cy, cz, nullptr, dN);
    if (ok) ok = cudaMemcpy(outProj, nd->proj, sizeof(float) * (size_t)nd->nv * 3,
                            cudaMemcpyDeviceToHost) == cudaSuccess
             && cudaMemcpy(outNrm, dN, sizeof(float) * (size_t)nd->ntri * 9,
                           cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(dN);
    return ok;
}

}  // namespace raster_cuda
