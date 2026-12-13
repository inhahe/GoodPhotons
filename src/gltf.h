// glTF 2.0 / GLB mesh loader. Parses the JSON document (via src/third_party/json.h),
// resolves buffers (GLB BIN chunk, external .bin, or base64 data URIs), walks the
// node hierarchy composing transforms, and bakes each mesh primitive's triangles
// (POSITION / NORMAL / TEXCOORD_0 + indices) into Scene::tris — reusing the same
// per-vertex normal/UV slots the OBJ path fills, so smooth shading and texturing come
// for free. glTF `pbrMetallicRoughness` materials are mapped onto the renderer's
// spectral BSDFs (baseColor -> upsampled reflectance; metallic -> glossy tint;
// roughness -> lobe width), each created once and referenced by primitive.
//
// TEXTURES are imported too: baseColorTexture -> Material::reflectTex (de-gamma'd),
// metallicRoughnessTexture -> Material::roughnessTex (its green plane) plus the mean
// metalness that decides diffuse-vs-metal, normalTexture -> Material::normalTex. Images
// are decoded straight out of the GLB's BIN chunk / a data URI / a sibling file, and
// area-averaged down to kGltfMaxTexDim so an 8K atlas does not cost gigabytes.
//
// Scope / limitations (see known-issues.md): triangles only (primitive.mode 4);
// POSITION/NORMAL/TEXCOORD_0 attributes; no skinning/morph targets, no sparse
// accessors, the KHR material extensions that describe GLASS (ior / transmission /
// volume / dispersion — see the material loop; clearcoat, sheen etc. are still ignored),
// only TEXCOORD_0 (a map on texCoord 1 is sampled with set 0's UVs) and no
// KHR_texture_transform, no occlusion/emissive maps, no animation. Enough to drop static
// Fab/Sketchfab/Blender/Meshy glTF+GLB models into a scene, smooth-shaded and painted.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <functional>
#include <map>
#include "geometry.h"
#include "scene.h"
#include "linalg.h"
#include "ggx.h"   // alpha per roughness (gltfRoughness)
#include "upsample.h"
#include "assetbytes.h"
#include "contentkey.h"   // a glTF load's images, by their bytes
#include "third_party/json.h"

#include <chrono>

// How an imported glTF DIELECTRIC carries the specular lobe glTF gives it:
//   2 = `layered`  (default since 0.371.0) glTF's own dielectric: a Fresnel interface over the
//                  diffuse body, so the lobe ramps toward grazing incidence as fresnel_mix does,
//                  with NO internal bounce under it (`scatter none`: the body keeps its authored
//                  albedo). Rendered by the device tracers since 0.317.0 and by BDPT/VCM (modes D,
//                  J, U) since 0.318.0.
//   1 = `mix`      the 0.316.0 stack: an uncoloured glossy lobe at constant weight F0 over the
//                  body. The same energy at normal incidence, no angular ramp.
//   0 = `off`      a flat `diffuse`, the pre-0.316.0 import.
// Metals (`metallic >= 0.5`) are unaffected by all three.
//
// History. 0.317.0 documented `layered` as the default, but the importer held the mode in a
// `bool`, which folded 2 into 1, so every render until 0.367.3 used `mix`; 0.367.3 made the flag
// real and spelled the default `mix`. `layered` then rendered the Alice2 GLB a third darker, from
// the varnish exit term a(1-F_dr)/(1-a F_dr) that glTF's model does not have. 0.371.0 gives
// imports `scatter none` (known-issues GLTF-LAYERED-DEFAULT): layered / mix = 1.005 over that frame,
// the same render time, and the default is layered again.
namespace gltfimp { inline int dielectricSpecular = 2; }
// `-import-metal mix`: honour a metallicRoughness map's metalness PER TEXEL, as a two-lobe
// body chosen by the map, instead of typing the whole material by the map's mean -- for every
// mesh that does not choose for itself with `import_metal mix|mean` (see loadGltf). OFF by
// default because the assets this would change are AI-generator exports whose metalness is a
// mid-grey nobody intended physically (Alice's map: max 0.612, i.e. no metal anywhere, yet a
// 0.281 mean makes the dress visibly metallic when honoured). Turning it on is a look
// decision about someone's asset, so it is the author's to make.
namespace gltfimp { inline bool metalMixImport = false; }

namespace gltfimpl {

// GLTF-ROUGHNESS-MAP: a glTF roughness `r` as the ftrace roughness of the same lobe. glTF's is
// perceptual, its GGX alpha r^2; ftrace's lobe is GGX of alpha 0.646 r_t (ggx.h alpha). So
// r_t = r^2 / 0.646: glTF's whole range, r_t up to 1.548, inside the lobe's (ggx::kMaxRoughness).
inline double gltfRoughness(double r) {
    r = std::min(1.0, std::max(0.0, r));
    return std::min(ggx::kMaxRoughness, r * r / ggx::kAlphaPerRoughness);
}
// The least roughness a glTF glossy, coat or metal lobe is given: the lobe's own clamp
// (ggx::kMinRoughness), so the floor widens no lobe the tracers can represent and only keeps a
// constant of 0 off the planar-mirror path (isPlanarMirrorMat), which a glTF metal is not. The same
// for the constant and for a map's texels, which ggx::alpha clamps there.
constexpr double kGltfMinRoughness = ggx::kMinRoughness;

// GLTF-MAP-MEAN-GUTTERS: how much surface each texel of a `w` x `h` map carries, from the
// triangles that sample it -- `uv` six per triangle (glTF's u, v: texel row v*h, Texture's
// layout once the loader's 1 - v is undone by its lookup), `area` each triangle's world area.
// A triangle's area is spread over the texel centres it covers, or put on the texel under its
// centroid when it covers none, each `add(texelIndex, share)`; a UV outside [0, 1) maps as the
// texture's sampler does (`wrap`). A triangle whose UV box spans more than four maps' worth of
// texels (a floor with its UVs repeated, a long sliver across a map) is sampled on a coarser
// lattice of its texel centres, every s-th each way, so its cost stays a few maps' worth. Two
// passes over each triangle's texels, counting and then adding, so nothing per texel is stored.
template <class Add>
inline void coverTexels(int w, int h, TexWrap wrap, const std::vector<float>& uv,
                        const std::vector<float>& area, Add&& add) {
    if (w <= 0 || h <= 0) return;
    const auto index = [wrap](long long i, int n) -> size_t {
        if (wrap == TexWrap::Clamp) return (size_t)(i < 0 ? 0 : i >= n ? n - 1 : i);
        if (wrap == TexWrap::Mirror) {
            long long m = i % (2LL * n);
            if (m < 0) m += 2LL * n;
            return (size_t)(m < n ? m : 2LL * n - 1 - m);
        }
        long long m = i % n;
        return (size_t)(m < 0 ? m + n : m);
    };
    for (size_t t = 0; t < area.size(); ++t) {
        const double x0 = uv[t*6+0] * w, y0 = uv[t*6+1] * h, x1 = uv[t*6+2] * w, y1 = uv[t*6+3] * h,
                     x2 = uv[t*6+4] * w, y2 = uv[t*6+5] * h;
        const double d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);   // twice the signed UV area
        long long n = 0;
        long long xa = 0, xb = 0, ya = 0, yb = 0, st = 1;
        const auto inside = [&](long long x, long long y) {
            const double px = x + 0.5, py = y + 0.5;
            const double b1 = ((px - x0) * (y2 - y0) - (x2 - x0) * (py - y0)) / d;
            const double b2 = ((x1 - x0) * (py - y0) - (px - x0) * (y1 - y0)) / d;
            return b1 >= 0.0 && b2 >= 0.0 && b1 + b2 <= 1.0;
        };
        if (std::fabs(d) > 1e-12) {
            xa = (long long)std::floor(std::min({x0, x1, x2})); xb = (long long)std::ceil(std::max({x0, x1, x2}));
            ya = (long long)std::floor(std::min({y0, y1, y2})); yb = (long long)std::ceil(std::max({y0, y1, y2}));
            const double box = (double)(xb - xa) * (double)(yb - ya), cap = 4.0 * (double)w * (double)h;
            if (box > cap) st = (long long)std::ceil(std::sqrt(box / cap));
            for (long long y = ya; y < yb; y += st)
                for (long long x = xa; x < xb; x += st) n += inside(x, y) ? 1 : 0;
        }
        if (n == 0) {
            add(index((long long)std::floor((y0 + y1 + y2) / 3.0), h) * (size_t)w +
                index((long long)std::floor((x0 + x1 + x2) / 3.0), w), (double)area[t]);
            continue;
        }
        const double share = (double)area[t] / (double)n;
        for (long long y = ya; y < yb; y += st)
            for (long long x = xa; x < xb; x += st)
                if (inside(x, y)) add(index(y, h) * (size_t)w + index(x, w), share);
    }
}

// Read an entire file into a byte vector. Returns false on open failure.
inline bool readFileBytes(const std::string& authored, std::vector<uint8_t>& out) {
    // External buffer/image URIs are already resolved against the .gltf's own
    // directory by the caller; `resolve` adds the scene search path on top, which
    // matters when the .gltf itself was found somewhere other than the cwd.
    const std::string path = assetbytes::resolve(authored);
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize n = f.tellg();
    if (n < 0) return false;
    f.seekg(0);
    out.resize((size_t)n);
    if (n > 0) f.read(reinterpret_cast<char*>(out.data()), n);
    return true;
}

// Directory prefix of a path (including trailing slash), for resolving relative
// buffer URIs. Returns "" when the path has no directory component.
inline std::string dirOf(const std::string& path) {
    size_t p = path.find_last_of("/\\");
    return (p == std::string::npos) ? std::string() : path.substr(0, p + 1);
}

// Decode a base64 string (data-URI payloads). Ignores whitespace; stops at '='.
inline bool base64Decode(const std::string& in, std::vector<uint8_t>& out) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    int buf = 0, bits = 0;
    for (char c : in) {
        if (c == '=' ) break;
        int v = val(c);
        if (v < 0) continue;   // skip whitespace/newlines
        buf = (buf << 6) | v; bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t)((buf >> bits) & 0xFF)); }
    }
    return true;
}

// Resolve a glTF buffer URI to bytes: base64 data URI, or an external file relative
// to `baseDir`. An empty URI (GLB) is filled by the caller from the BIN chunk.
inline bool resolveBufferUri(const std::string& uri, const std::string& baseDir,
                             std::vector<uint8_t>& out) {
    const std::string dataPrefix = "data:";
    if (uri.rfind(dataPrefix, 0) == 0) {
        size_t comma = uri.find(',');
        if (comma == std::string::npos) return false;
        return base64Decode(uri.substr(comma + 1), out);
    }
    return readFileBytes(baseDir + uri, out);
}

// Component byte size for a glTF accessor.componentType.
inline int compByteSize(int ct) {
    switch (ct) {
        case 5120: case 5121: return 1;  // (u)byte
        case 5122: case 5123: return 2;  // (u)short
        case 5125: case 5126: return 4;  // uint / float
        default: return 0;
    }
}
// Number of components for a glTF accessor.type string.
inline int typeNumComp(const std::string& t) {
    if (t == "SCALAR") return 1;
    if (t == "VEC2")   return 2;
    if (t == "VEC3")   return 3;
    if (t == "VEC4")   return 4;
    if (t == "MAT2")   return 4;
    if (t == "MAT3")   return 9;
    if (t == "MAT4")   return 16;
    return 0;
}

// ---------------------------------------------------------------------------------
// TEXTURES.  A glTF material's colour usually does NOT live in `baseColorFactor` --
// every DCC and every AI generator exports factor (1,1,1) and puts the whole look in
// `baseColorTexture`. Reading only the factor therefore does not lose "a nuance", it
// turns a painted character into a white blank, which is exactly what a Meshy export
// used to import as (metallicFactor is 1.0 in those files too, so the blank was also
// a MIRROR). The three maps below are the ones that change what a surface IS:
//
//   baseColorTexture         -> Material::reflectTex   (sRGB; the albedo)
//   metallicRoughnessTexture -> Material::roughnessTex (linear; G channel only) and,
//                               via its MEAN metallic, the diffuse/glossy decision
//   normalTexture            -> Material::normalTex    (linear tangent-space)
//
// Everything else glTF can attach (occlusion, emissive, clearcoat/sheen maps) is still
// ignored -- see the file header.
struct TexRef { int index = -1; int texCoord = 0; };

// Read a glTF textureInfo object (`{"index":n,"texCoord":k}`) out of `parent[key]`.
inline TexRef texRefOf(const minijson::Value* parent, const char* key) {
    TexRef t;
    if (!parent) return t;
    if (const minijson::Value* v = parent->find(key); v && v->isObject()) {
        t.index = v->intAt("index", -1);
        t.texCoord = v->intAt("texCoord", 0);
    }
    return t;
}

// What a decoded image is going to be USED for. The same glTF image can legitimately
// be wanted twice with different decodes (a colour map is sRGB, a data map is linear),
// and metallicRoughness has to be split into a single channel before it can drive a
// scalar parameter -- so the cache below is keyed on (glTF texture index, role), not
// on the image alone.
// Metalness is the B plane of the same metallicRoughness image the Roughness role reads --
// a separate binding because that role BROADCASTS G over all three channels (scalarAt
// averages them), destroying B in the process. Only bound when a material actually needs a
// per-texel metal/dielectric split (see metalFrac below), so the second decode is paid for
// exactly by the materials it rescues.
enum class TexRole { Color, Roughness, Normal, Metalness };

// Largest texture dimension kept on import. A Texture stores LINEAR doubles (24 B per
// texel) and a reflectance map builds a Jakob-Hanika coefficient table beside it (another
// 24 B), so an 8192x8192 base-colour atlas -- which is what AI mesh generators emit as a
// matter of course -- would cost 3.2 GB of host RAM before a single ray is traced, then
// the same again on the way to the device. Area-averaging it down to 2048 leaves 200 MB
// and still gives 4.2 M texels to an asset that covers a few tens of thousands of pixels
// in any frame it appears in; the filtering happens in linear light after decode, so it
// is a correct box downsample rather than a resample of gamma-encoded bytes. Raising this
// is safe but buys nothing until an asset genuinely fills the frame.
inline constexpr int kGltfMaxTexDim = 2048;

// Area-average an already-decoded LINEAR image so neither dimension exceeds `maxDim`.
// Source rectangles are computed with integer arithmetic so they tile the source exactly
// (no texel counted twice, none dropped) even when the ratio is not an integer.
inline void downscaleTexture(Texture& t, int maxDim) {
    if (!t.valid() || (t.w <= maxDim && t.h <= maxDim)) return;
    const double sc = (double)maxDim / (double)std::max(t.w, t.h);
    const int nw = std::max(1, (int)std::lround(t.w * sc));
    const int nh = std::max(1, (int)std::lround(t.h * sc));
    std::vector<Vec3> out((size_t)nw * nh);
    for (int y = 0; y < nh; ++y) {
        const int y0 = (int)((int64_t)y * t.h / nh);
        const int y1 = std::max(y0 + 1, (int)((int64_t)(y + 1) * t.h / nh));
        for (int x = 0; x < nw; ++x) {
            const int x0 = (int)((int64_t)x * t.w / nw);
            const int x1 = std::max(x0 + 1, (int)((int64_t)(x + 1) * t.w / nw));
            Vec3 acc{0, 0, 0};
            for (int sy = y0; sy < y1; ++sy)
                for (int sx = x0; sx < x1; ++sx)
                    acc = acc + t.rgb[(size_t)sy * t.w + sx];
            out[(size_t)y * nw + x] = acc * (1.0 / (double)((y1 - y0) * (x1 - x0)));
        }
    }
    t.w = nw; t.h = nh;
    t.rgb.swap(out);
}

struct BufferView { int buffer = -1; size_t offset = 0; size_t length = 0; size_t stride = 0; };
struct Accessor {
    int bufferView = -1; size_t offset = 0; int componentType = 0;
    size_t count = 0; int numComp = 0; bool normalized = false;
};

// Parsed context shared by the accessor readers.
struct Doc {
    minijson::Value root;
    std::vector<std::vector<uint8_t>> buffers;
    std::vector<BufferView> views;
    std::vector<Accessor>   accessors;
};

// Read one component of an accessor element as a double, converting from the stored
// componentType and applying integer normalization when requested.
inline double readComp(const uint8_t* p, int ct, bool norm) {
    switch (ct) {
        case 5126: { float f; std::memcpy(&f, p, 4); return (double)f; }
        case 5125: { uint32_t v; std::memcpy(&v, p, 4); return norm ? (double)v / 4294967295.0 : (double)v; }
        case 5123: { uint16_t v; std::memcpy(&v, p, 2); return norm ? (double)v / 65535.0 : (double)v; }
        case 5122: { int16_t v;  std::memcpy(&v, p, 2); return norm ? std::max((double)v / 32767.0, -1.0) : (double)v; }
        case 5121: { uint8_t v = *p;                    return norm ? (double)v / 255.0 : (double)v; }
        case 5120: { int8_t v = (int8_t)*p;             return norm ? std::max((double)v / 127.0, -1.0) : (double)v; }
        default: return 0.0;
    }
}

// Read a float-valued accessor (positions/normals/texcoords) into a flat array of
// count*numComp doubles. Returns false on malformed indices.
inline bool readAccessorFloat(const Doc& d, int accIdx, std::vector<double>& out, int& numComp) {
    if (accIdx < 0 || accIdx >= (int)d.accessors.size()) return false;
    const Accessor& a = d.accessors[accIdx];
    numComp = a.numComp;
    if (a.bufferView < 0 || a.bufferView >= (int)d.views.size()) return false;
    const BufferView& bv = d.views[a.bufferView];
    if (bv.buffer < 0 || bv.buffer >= (int)d.buffers.size()) return false;
    const std::vector<uint8_t>& buf = d.buffers[bv.buffer];
    int csz = compByteSize(a.componentType);
    if (csz == 0 || numComp == 0) return false;
    size_t stride = bv.stride ? bv.stride : (size_t)csz * numComp;
    size_t base = bv.offset + a.offset;
    out.resize(a.count * numComp);
    for (size_t i = 0; i < a.count; ++i) {
        size_t eltOff = base + i * stride;
        for (int c = 0; c < numComp; ++c) {
            size_t off = eltOff + (size_t)c * csz;
            if (off + csz > buf.size()) return false;
            out[i * numComp + c] = readComp(buf.data() + off, a.componentType, a.normalized);
        }
    }
    return true;
}

// Read a scalar index accessor into uint32.
inline bool readAccessorIndices(const Doc& d, int accIdx, std::vector<uint32_t>& out) {
    if (accIdx < 0 || accIdx >= (int)d.accessors.size()) return false;
    const Accessor& a = d.accessors[accIdx];
    if (a.bufferView < 0 || a.bufferView >= (int)d.views.size()) return false;
    const BufferView& bv = d.views[a.bufferView];
    if (bv.buffer < 0 || bv.buffer >= (int)d.buffers.size()) return false;
    const std::vector<uint8_t>& buf = d.buffers[bv.buffer];
    int csz = compByteSize(a.componentType);
    if (csz == 0) return false;
    size_t stride = bv.stride ? bv.stride : (size_t)csz;
    size_t base = bv.offset + a.offset;
    out.resize(a.count);
    for (size_t i = 0; i < a.count; ++i) {
        size_t off = base + i * stride;
        if (off + csz > buf.size()) return false;
        out[i] = (uint32_t)readComp(buf.data() + off, a.componentType, false);
    }
    return true;
}

// Build an Affine from a glTF node: either its column-major `matrix` (16) or a
// translation/rotation(quat)/scale triple.
inline Affine nodeLocalAffine(const minijson::Value& node) {
    Affine a;
    if (const minijson::Value* m = node.find("matrix"); m && m->isArray() && m->arr.size() == 16) {
        double col[16];
        for (int i = 0; i < 16; ++i) col[i] = m->arr[i].asNumber();
        // glTF matrices are column-major: element(row r, col c) = col[c*4 + r].
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                a.m[r * 3 + c] = col[c * 4 + r];
        a.t = Vec3{col[12], col[13], col[14]};
        return a;
    }
    Vec3 T{0, 0, 0}, S{1, 1, 1};
    double qx = 0, qy = 0, qz = 0, qw = 1;
    if (const minijson::Value* t = node.find("translation"); t && t->arr.size() == 3)
        T = Vec3{t->arr[0].asNumber(), t->arr[1].asNumber(), t->arr[2].asNumber()};
    if (const minijson::Value* r = node.find("rotation"); r && r->arr.size() == 4) {
        qx = r->arr[0].asNumber(); qy = r->arr[1].asNumber();
        qz = r->arr[2].asNumber(); qw = r->arr[3].asNumber();
    }
    if (const minijson::Value* sc = node.find("scale"); sc && sc->arr.size() == 3)
        S = Vec3{sc->arr[0].asNumber(), sc->arr[1].asNumber(), sc->arr[2].asNumber()};
    // Rotation matrix from the unit quaternion (x,y,z,w).
    double xx = qx*qx, yy = qy*qy, zz = qz*qz;
    double xy = qx*qy, xz = qx*qz, yz = qy*qz;
    double wx = qw*qx, wy = qw*qy, wz = qw*qz;
    double R[9] = {
        1 - 2*(yy+zz),   2*(xy - wz),   2*(xz + wy),
        2*(xy + wz),     1 - 2*(xx+zz), 2*(yz - wx),
        2*(xz - wy),     2*(yz + wx),   1 - 2*(xx+yy)
    };
    // M = R * diag(S): column c scaled by S[c]. t = T.
    double sArr[3] = {S.x, S.y, S.z};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            a.m[r * 3 + c] = R[r * 3 + c] * sArr[c];
    a.t = T;
    return a;
}

// TEXTURE-DECODE ACCOUNTING (FTRACE_LOADSTATS=1). `assets` in the load profile covers both
// reading/parsing a mesh file and decoding the images its materials reference, and those have
// very different fixes. thread_local for the same reason ftsl.h's asset/accel timers are:
// a parallel loader must not cross-contaminate. Reset by ftsl.h at the top of each load.
inline thread_local double g_texDecodeMs = 0.0;
// ...how many images were decoded rather than taken from a store (an image's bytes decode once a load, or
// once while a -serve server's frame cache holds them)...
inline thread_local int g_texDecodes = 0;
// ...and the per-texel spectral upsampling that follows it (Texture::buildReflCoeff ->
// upsample::fitMany). A separate counter because the two have entirely different fixes: one is
// an image codec, the other a Jakob-Hanika fit whose dedup pass is serial.
inline thread_local double g_texFitMs = 0.0;

// Adds the time from its making to its end to g_texDecodeMs.
struct DecodeTimer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~DecodeTimer() {
        g_texDecodeMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

// An image's encoded bytes: in the document's buffer (a GLB's buffer view, `view`) or held here (`owned`: a data
// URI's payload, a file beside the document).
struct ImageBytes {
    const unsigned char* view = nullptr;
    size_t n = 0;
    std::vector<uint8_t> owned;
    const unsigned char* data() const { return owned.empty() ? view : owned.data(); }
};

// The bytes of entry `imageIdx` of the document's `images`, or false with `err`. glTF gives an image either as a
// bufferView (the GLB case: the bytes sit in the BIN chunk, already in doc.buffers) or as a URI, a base64 data
// payload or a file beside the document.
inline bool gltfImageBytes(const Doc& doc, const minijson::Value* imagesArr, int imageIdx,
                           const std::string& baseDir, ImageBytes& out, std::string& err) {
    const std::string what = "glTF image " + std::to_string(imageIdx);
    if (!imagesArr || !imagesArr->isArray() || imageIdx < 0 || imageIdx >= (int)imagesArr->arr.size()) {
        err = what + " is out of range";
        return false;
    }
    const minijson::Value& img = imagesArr->arr[(size_t)imageIdx];
    if (const minijson::Value* bvv = img.find("bufferView"); bvv && bvv->isNumber()) {
        const int bvi = bvv->asInt();
        if (bvi < 0 || bvi >= (int)doc.views.size()) { err = "bad bufferView in " + what; return false; }
        const BufferView& bv = doc.views[(size_t)bvi];
        if (bv.buffer < 0 || bv.buffer >= (int)doc.buffers.size()) { err = "bad buffer in " + what; return false; }
        const std::vector<uint8_t>& buf = doc.buffers[(size_t)bv.buffer];
        if (bv.offset + bv.length > buf.size()) { err = "truncated " + what; return false; }
        out.view = buf.data() + bv.offset;
        out.n = bv.length;
        return true;
    }
    if (const minijson::Value* uri = img.find("uri"); uri && uri->isString()) {
        if (!resolveBufferUri(uri->str, baseDir, out.owned) || out.owned.empty()) {
            err = "cannot resolve image uri: " + uri->str;
            return false;
        }
        out.n = out.owned.size();
        return true;
    }
    err = what + " has neither bufferView nor uri";
    return false;
}

// The images one glTF load decodes, by their bytes, where no -serve server's store holds them across loads: each
// is decoded once however many of the file's texture objects, image entries and roles read it. `clear` lets them
// go once the materials are bound.
class LoadImageStore final : public TextureStore {
public:
    const Image8* findImage(const ContentKey& key) override {
        const auto it = held_.find(key);
        return it == held_.end() ? nullptr : &it->second;
    }
    void keepImage(const ContentKey& key, Image8&& img) override { held_[key] = std::move(img); }
    void clear() { held_.clear(); }

private:
    std::map<ContentKey, Image8> held_;
};

// Image `bytes`, keyed `key` (imageContentKey), into `out` under encoding `enc`: the decode `store` holds is taken,
// and one it does not is made (counted in g_texDecodes) and offered. `what` names the image in an error.
inline bool decodeGltfImage(const ImageBytes& bytes, const ContentKey& key, const std::string& what,
                            TexEncoding enc, Texture& out, std::string& err, TextureStore& store) {
    const DecodeTimer timer;
    // Set BEFORE expanding: Texture::expand8 reads each texel under `encoding`, so a colour map must already be
    // marked sRGB when its bytes are de-gamma'd, and a data map (roughness, normals) Linear so its bytes are NOT.
    out.encoding = enc;
    if (const Image8* held = store.findImage(key)) {
        out.expand8(held->w, held->h, held->px.data());
        return true;
    }
    Image8 img;
    if (!Texture::decode8(bytes.data(), bytes.n, what, img.w, img.h, img.px, err)) return false;
    ++g_texDecodes;
    out.expand8(img.w, img.h, img.px.data());
    store.keepImage(key, std::move(img));
    return true;
}

}  // namespace gltfimpl

// Load a glTF (.gltf) or GLB (.glb) into `s` as world-space triangles placed by `xf`.
// `fallbackMat` is used for primitives lacking a material (or all primitives when
// `importMaterials` is false). `skipMaterials` drops every primitive whose glTF
// material NAME contains one of the given substrings (case-insensitive) -- see the
// filter block below for why. Returns the number of triangles added (0 on failure,
// with a message in `err`). Call before Scene::build().
// FTRACE_LOADSTATS=1: one `[loadstats] asset` line per glTF load. The aggregate `assets` phase
// cannot say WHICH file it is spending its time in, and this scene's four assets span 1.6 MB to
// 111.6 MB, so the aggregate is not actionable on its own.
inline bool gltfLoadStatsOn() {
    static const bool on = [] {
        const char* e = std::getenv("FTRACE_LOADSTATS");
        return e && std::atoi(e) != 0;
    }();
    return on;
}

// One glTF primitive as a TOOL sees it (the groom tool's Sections panel): the name its file gives
// its material ("root.4"), where its triangles went -- or, for a primitive `skip_material` drops,
// the triangles themselves, kept OUT of the scene. Filled only when a caller passes `sections`;
// a render never does, so nothing about a load changes for it.
struct GltfSection {
    std::string      material;        // the glTF material's name, "" if it has none
    int              matId = -1;      // the scene material its triangles carry
    size_t           triStart = 0, triCount = 0;   // its range in Scene::tris (count 0 if skipped)
    bool             skipped = false; // dropped by `skip_material`: `ref` holds it, the scene does not
    std::vector<Tri> ref;             // a skipped primitive's triangles, world space
};

// `metalMix`: how this file's part-metal metallicRoughness maps are read -- 1 texel by texel
// (a mesh block's `import_metal mix`), 0 by the map's mean (`import_metal mean`), -1 as the
// `-import-metal` flag says (gltfimp::metalMixImport), which is the default for every mesh that
// does not choose.
// `texStore`: where the images' decodes are taken from and offered to by their bytes (a -serve server's frame
// cache), or null for a store of this load's own (gltfimpl::LoadImageStore).
inline int loadGltf(Scene& s, const char* path, int fallbackMat, const Affine& xf,
                    bool importMaterials, std::string& err,
                    const std::vector<std::string>& skipMaterials = {},
                    std::vector<GltfSection>* sections = nullptr,
                    int metalMix = -1, TextureStore* texStore = nullptr) {
    const bool honourMetal = metalMix < 0 ? gltfimp::metalMixImport : metalMix == 1;
    using namespace gltfimpl;
    const auto _gltfT0 = std::chrono::steady_clock::now();
    const double _gltfTex0 = gltfimpl::g_texDecodeMs;   // running total; differenced at the end
    const int _gltfDecodes0 = gltfimpl::g_texDecodes;
    const double _gltfFit0 = gltfimpl::g_texFitMs;
    // Resolve the document ONCE, up front: `dirOf(spath)` below becomes the base for
    // every external buffer/image URI, so it has to be the directory the document was
    // actually found in, not the one the scene happened to name it relative to.
    const std::string authored(path);
    std::string spath = assetbytes::resolve(authored);
    std::vector<uint8_t> file;
    if (!readFileBytes(spath, file)) {
        err = "cannot open " + authored + ": " + assetbytes::describeOpenFailure(authored);
        return 0;
    }

    Doc doc;
    std::vector<uint8_t> glbBin;   // GLB BIN chunk (buffer 0 with no URI)
    bool haveGlbBin = false;

    // --- GLB container: 12-byte header + JSON chunk + optional BIN chunk ----------
    if (file.size() >= 12 && std::memcmp(file.data(), "glTF", 4) == 0) {
        auto rd32 = [&](size_t o) { uint32_t v; std::memcpy(&v, file.data() + o, 4); return v; };
        uint32_t total = rd32(8);
        if (total > file.size()) total = (uint32_t)file.size();
        size_t off = 12;
        std::string jsonText;
        while (off + 8 <= total) {
            uint32_t clen = rd32(off);
            uint32_t ctype = rd32(off + 4);
            size_t cdata = off + 8;
            if (cdata + clen > file.size()) break;
            if (ctype == 0x4E4F534A) {  // 'JSON'
                jsonText.assign((const char*)file.data() + cdata, clen);
            } else if (ctype == 0x004E4942) {  // 'BIN\0'
                glbBin.assign(file.begin() + cdata, file.begin() + cdata + clen);
                haveGlbBin = true;
            }
            off = cdata + clen;
            if (clen % 4) off += 4 - (clen % 4);   // chunks are 4-byte aligned
        }
        if (jsonText.empty()) { err = "GLB has no JSON chunk"; return 0; }
        std::string jerr;
        if (!minijson::parse(jsonText, doc.root, jerr)) { err = "GLB JSON: " + jerr; return 0; }
    } else {
        // Plain .gltf JSON text.
        std::string jsonText((const char*)file.data(), file.size());
        std::string jerr;
        if (!minijson::parse(jsonText, doc.root, jerr)) { err = "glTF JSON: " + jerr; return 0; }
    }
    if (!doc.root.isObject()) { err = "glTF root is not an object"; return 0; }

    // --- buffers ------------------------------------------------------------------
    std::string baseDir = dirOf(spath);
    if (const minijson::Value* bufs = doc.root.find("buffers"); bufs && bufs->isArray()) {
        doc.buffers.resize(bufs->arr.size());
        for (size_t i = 0; i < bufs->arr.size(); ++i) {
            const minijson::Value& bn = bufs->arr[i];
            const minijson::Value* uri = bn.find("uri");
            if (uri && uri->isString()) {
                if (!resolveBufferUri(uri->str, baseDir, doc.buffers[i])) {
                    err = "cannot resolve buffer uri: " + uri->str; return 0;
                }
            } else if (haveGlbBin && i == 0) {
                doc.buffers[i] = glbBin;   // GLB embedded buffer
            } else {
                err = "buffer has no uri and no GLB BIN"; return 0;
            }
        }
    }
    // --- bufferViews --------------------------------------------------------------
    if (const minijson::Value* bvs = doc.root.find("bufferViews"); bvs && bvs->isArray()) {
        doc.views.resize(bvs->arr.size());
        for (size_t i = 0; i < bvs->arr.size(); ++i) {
            const minijson::Value& v = bvs->arr[i];
            BufferView bv;
            bv.buffer = v.intAt("buffer", -1);
            bv.offset = (size_t)v.numAt("byteOffset", 0);
            bv.length = (size_t)v.numAt("byteLength", 0);
            bv.stride = (size_t)v.numAt("byteStride", 0);
            doc.views[i] = bv;
        }
    }
    // --- accessors ----------------------------------------------------------------
    if (const minijson::Value* accs = doc.root.find("accessors"); accs && accs->isArray()) {
        doc.accessors.resize(accs->arr.size());
        for (size_t i = 0; i < accs->arr.size(); ++i) {
            const minijson::Value& v = accs->arr[i];
            Accessor a;
            a.bufferView    = v.intAt("bufferView", -1);
            a.offset        = (size_t)v.numAt("byteOffset", 0);
            a.componentType = v.intAt("componentType", 0);
            a.count         = (size_t)v.numAt("count", 0);
            const minijson::Value* tp = v.find("type");
            a.numComp       = tp && tp->isString() ? typeNumComp(tp->str) : 0;
            const minijson::Value* nm = v.find("normalized");
            a.normalized    = nm && nm->asBool(false);
            doc.accessors[i] = a;
        }
    }

    // --- material-name skip filter --------------------------------------------------
    // Asset-store GLBs routinely bundle a backdrop with the subject -- a ground plane,
    // a studio sweep, a display pedestal -- as just another primitive of the same file.
    // There is no way to subtract geometry after the fact, so a scene that wants only
    // the subject has to drop those primitives at LOAD time. Matched case-insensitively
    // as a SUBSTRING of the glTF material's `name`, and done independently of
    // `importMaterials` because the names are in the document either way.
    std::vector<char> matSkip;
    int skippedByMat = 0;
    if (!skipMaterials.empty()) {
        if (const minijson::Value* mats = doc.root.find("materials"); mats && mats->isArray()) {
            matSkip.assign(mats->arr.size(), 0);
            for (size_t i = 0; i < mats->arr.size(); ++i) {
                const minijson::Value* nm = mats->arr[i].find("name");
                if (!nm || !nm->isString()) continue;
                std::string lower = nm->str;
                for (char& c : lower) c = (char)std::tolower((unsigned char)c);
                for (const std::string& pat : skipMaterials) {
                    std::string p = pat;
                    for (char& c : p) c = (char)std::tolower((unsigned char)c);
                    if (!p.empty() && lower.find(p) != std::string::npos) { matSkip[i] = 1; break; }
                }
            }
        }
    }

    // --- image textures --------------------------------------------------------------
    // Decoded lazily and memoised, because one atlas is routinely referenced by several
    // materials and an 8192^2 JPEG costs seconds to decode. An image is known by its bytes
    // (ImageOfBytes): exporters give each material texture objects of its own over shared
    // images (the Meshy doll: 24 objects over 6 images), and some write an image entry an object.
    // Its decode is kept by those bytes in `imageStore` (the -serve server's frame cache, or this
    // load's own), so each is decoded once whatever reads it. A bound texture is a function of
    // its image and sampling (TexSource), its role and its factors, and is keyed by those. The
    // image alone is not the key: the SAME image legitimately wants two different expansions
    // (a colour map is sRGB, a data map is linear), and the factor that glTF multiplies the map by is
    // baked into the texels here (ftrace's texture bindings replace the constant, they
    // do not scale it), so two materials sharing a map with different factors must get
    // two textures. Hence (image bytes, sampling, role, factor) -> Scene::textures id.
    const minijson::Value* texturesArr = doc.root.find("textures");
    const minijson::Value* imagesArr   = doc.root.find("images");
    const minijson::Value* samplersArr = doc.root.find("samplers");
    gltfimpl::LoadImageStore loadImages;
    TextureStore& imageStore = texStore ? *texStore : loadImages;
    // An image, by its bytes: `src` the image entry first resolved with them, which names it; the bytes, that
    // entry's; `failed` once they did not decode, which was said once.
    struct ImageOfBytes { ContentKey key; int src = -1; const gltfimpl::ImageBytes* bytes = nullptr; bool failed = false; };
    std::map<ContentKey, ImageOfBytes> images;   // node-stable: entries and sources point into it
    // Each image entry's bytes, resolved once (`tried`), and the image they are (null where they cannot be had,
    // which was said once).
    struct ImageEntry { bool tried = false; gltfimpl::ImageBytes bytes; ImageOfBytes* image = nullptr; };
    std::vector<ImageEntry> imageEntries(imagesArr && imagesArr->isArray() ? imagesArr->arr.size() : 0);
    std::vector<int> saidNoImage;   // texture objects whose image index is none or out of range, already reported
    const auto sayNoImage = [&](int ti, const std::string& why) {
        if (std::find(saidNoImage.begin(), saidNoImage.end(), ti) != saidNoImage.end()) return;
        saidNoImage.push_back(ti);
        std::fprintf(stderr, "[gltf] %s: texture %d %s (texture ignored)\n", authored.c_str(), ti, why.c_str());
    };
    // Image entry `src`'s image, or null: no such entry (said for texture object `ti`), bytes that cannot be had,
    // or bytes that did not decode.
    const auto imageOf = [&](int ti, int src) -> ImageOfBytes* {
        if (src < 0 || src >= (int)imageEntries.size()) {
            sayNoImage(ti, src < 0 ? "names no image ftrace reads (no `source`: an extension's image alone, such as "
                                     "EXT_texture_webp or KHR_texture_basisu, is not read)"
                                   : "names image " + std::to_string(src) + ", which the file does not have");
            return nullptr;
        }
        ImageEntry& e = imageEntries[(size_t)src];
        if (!e.tried) {
            e.tried = true;
            const gltfimpl::DecodeTimer timer;   // reading an image's file is its decode's
            std::string err;
            if (gltfimpl::gltfImageBytes(doc, imagesArr, src, baseDir, e.bytes, err)) {
                const ContentKey key = imageContentKey(e.bytes.data(), e.bytes.n);
                e.image = &images.try_emplace(key, ImageOfBytes{key, src, &e.bytes}).first->second;
            } else {
                std::fprintf(stderr, "[gltf] %s: %s (texture ignored)\n", authored.c_str(), err.c_str());
            }
        }
        return e.image && !e.image->failed ? e.image : nullptr;
    };
    // glTF texture `ti`'s image (null where it has none that decodes) and its sampler's GL enums as ftrace reads
    // them, the texture's defaults where it names no sampler.
    struct TexSource {
        ImageOfBytes* image = nullptr;
        TexWrap wrap = Texture::kDefaultWrap;
        TexFilter filter = Texture::kDefaultFilter;
        // One map: one image, sampled alike, whichever texture object and image entry name it.
        bool sameMap(const TexSource& o) const {
            return image && image == o.image && wrap == o.wrap && filter == o.filter;
        }
    };
    const auto sourceOf = [&](int ti) {
        TexSource ts;
        if (!texturesArr || !texturesArr->isArray() || ti < 0 || ti >= (int)texturesArr->arr.size()) return ts;
        const minijson::Value& tj = texturesArr->arr[(size_t)ti];
        ts.image = imageOf(ti, tj.intAt("source", -1));
        if (!ts.image) return ts;
        if (const int si = tj.intAt("sampler", -1);
            si >= 0 && samplersArr && samplersArr->isArray() && si < (int)samplersArr->arr.size()) {
            const minijson::Value& sm = samplersArr->arr[(size_t)si];
            const auto wrapOf = [](int e) {
                return e == 33071 ? TexWrap::Clamp : (e == 33648 ? TexWrap::Mirror : TexWrap::Repeat);
            };
            // ftrace has a single wrap mode per texture, so an S/T pair that disagrees
            // has to collapse; S wins, which is what every real asset agrees on anyway.
            ts.wrap = wrapOf(sm.intAt("wrapS", 10497));
            ts.filter = (sm.intAt("magFilter", 9729) == 9728) ? TexFilter::Nearest : TexFilter::Bilinear;
        }
        return ts;
    };
    // A metallicRoughness map's means, for one glTF material (`mat`) or for the map's every texel
    // alike (`mat` -1: a material no placed surface uses, or a map no material weighs).
    struct MapMeans { int mat = -1; double meanMetal = 0.0, meanRough = 0.0, metalFrac = 0.0, murkyFrac = 0.0; };
    struct TexCacheEnt {
        TexSource source; int role; double p0, p1, p2; int sceneTex;
        MapMeans all;                  // every texel alike
        std::vector<MapMeans> perMat;  // each material that maps it, weighed by its own surface
    };
    std::vector<TexCacheEnt> texCache;
    bool texStopped = false;   // buildReflCoeff refused: `ftrace -stop` during scene load

    // Every mesh the file places, with its world transform: the active scene's nodes walked,
    // composing transforms (xf on top), else every node, else -- no nodes at all -- every mesh at
    // the identity (some exporters omit the scene graph for a single mesh). Cycle-guarded by a
    // visited set (malformed files could otherwise recurse forever); a node under two parents is
    // placed twice (instancing).
    const minijson::Value* meshes = doc.root.find("meshes");
    const minijson::Value* nodes  = doc.root.find("nodes");
    const auto forEachMeshInstance = [&](const std::function<void(int, const Affine&)>& place) {
        std::vector<char> visited(nodes && nodes->isArray() ? nodes->arr.size() : 0, 0);
        std::function<void(int, const Affine&)> walk = [&](int nodeIdx, const Affine& parent) {
            if (!nodes || nodeIdx < 0 || nodeIdx >= (int)nodes->arr.size()) return;
            if (visited[nodeIdx]) return;
            visited[nodeIdx] = 1;
            const minijson::Value& node = nodes->arr[nodeIdx];
            Affine world = parent.compose(nodeLocalAffine(node));
            if (const minijson::Value* mi = node.find("mesh"); mi && mi->isNumber())
                place(mi->asInt(), world);
            if (const minijson::Value* ch = node.find("children"); ch && ch->isArray())
                for (const minijson::Value& c : ch->arr)
                    if (c.isNumber()) walk(c.asInt(), world);
            visited[nodeIdx] = 0;   // allow the same node under different parents (instancing)
        };
        bool walkedAny = false;
        if (nodes && nodes->isArray() && !nodes->arr.empty()) {
            const minijson::Value* scenesV = doc.root.find("scenes");
            int sceneIdx = doc.root.intAt("scene", 0);
            const minijson::Value* rootList = nullptr;
            if (scenesV && scenesV->isArray() && sceneIdx >= 0 && sceneIdx < (int)scenesV->arr.size())
                rootList = scenesV->arr[sceneIdx].find("nodes");
            if (rootList && rootList->isArray()) {
                for (const minijson::Value& n : rootList->arr)
                    if (n.isNumber()) { walk(n.asInt(), xf); walkedAny = true; }
            } else {
                for (size_t i = 0; i < nodes->arr.size(); ++i) { walk((int)i, xf); walkedAny = true; }
            }
        }
        if (!walkedAny && meshes && meshes->isArray())
            for (size_t i = 0; i < meshes->arr.size(); ++i) place((int)i, xf);
    };

    // GLTF-MAP-MEAN-GUTTERS: the surface behind each metallicRoughness map, for its means. An
    // atlas is not all surface -- gutters and background that no hit samples weighed a third of
    // a Meshy gnome's -- so the means that type a material and set its constant roughness weigh
    // each texel by the surface area mapped onto it (coverTexels). Gathered per glTF material,
    // from every primitive the file places with it, `skip_material` aside, so two materials that
    // share one atlas are each typed by their own part of it: `mrUV[m]` six glTF UVs per
    // triangle, `mrArea[m]` its world area, `mrSrcOfMat[m]` the material's metallicRoughness map.
    std::vector<std::vector<float>> mrUV, mrArea;
    std::vector<TexSource> mrSrcOfMat;   // glTF material -> its metallicRoughnessTexture's source (src -1: none)
    std::vector<double> mrRoughF, mrMetalF;   // its roughnessFactor, metallicFactor
    if (importMaterials && texturesArr && texturesArr->isArray() && meshes && meshes->isArray()) {
        if (const minijson::Value* mats = doc.root.find("materials"); mats && mats->isArray())
            for (const minijson::Value& mj : mats->arr) {
                int ti = -1;
                double rf = 1.0, mf = 1.0;
                if (const minijson::Value* pmr = mj.find("pbrMetallicRoughness")) {
                    if (const minijson::Value* t = pmr->find("metallicRoughnessTexture"))
                        ti = t->intAt("index", -1);
                    rf = pmr->numAt("roughnessFactor", 1.0);
                    mf = pmr->numAt("metallicFactor", 1.0);
                }
                mrSrcOfMat.push_back(sourceOf(ti));
                mrRoughF.push_back(rf);
                mrMetalF.push_back(mf);
            }
        mrUV.resize(mrSrcOfMat.size());
        mrArea.resize(mrSrcOfMat.size());
        forEachMeshInstance([&](int meshIdx, const Affine& world) {
            if (meshIdx < 0 || meshIdx >= (int)meshes->arr.size()) return;
            const minijson::Value* prims = meshes->arr[(size_t)meshIdx].find("primitives");
            if (!prims || !prims->isArray()) return;
            for (const minijson::Value& prim : prims->arr) {
                const int m = prim.intAt("material", -1);
                if (prim.intAt("mode", 4) != 4 || m < 0 || m >= (int)mrSrcOfMat.size() || !mrSrcOfMat[(size_t)m].image)
                    continue;
                if (m < (int)matSkip.size() && matSkip[(size_t)m]) continue;
                const minijson::Value* attrs = prim.find("attributes");
                if (!attrs || !attrs->isObject()) continue;
                std::vector<double> pos, uv;
                int pc = 0, uc = 0;
                if (!readAccessorFloat(doc, attrs->intAt("POSITION", -1), pos, pc) || pc < 3) continue;
                if (!readAccessorFloat(doc, attrs->intAt("TEXCOORD_0", -1), uv, uc) || uc < 2) continue;
                const size_t nv = std::min(pos.size() / (size_t)pc, uv.size() / (size_t)uc);
                std::vector<uint32_t> idx;
                if (const int ia = prim.intAt("indices", -1); ia >= 0) {
                    if (!readAccessorIndices(doc, ia, idx)) continue;
                } else {
                    for (uint32_t i = 0; i < (uint32_t)nv; ++i) idx.push_back(i);
                }
                std::vector<float>& U = mrUV[(size_t)m];
                std::vector<float>& A = mrArea[(size_t)m];
                for (size_t i = 0; i + 2 < idx.size(); i += 3) {
                    if (idx[i] >= nv || idx[i+1] >= nv || idx[i+2] >= nv) continue;
                    Vec3 p[3];
                    for (int k = 0; k < 3; ++k) {
                        const uint32_t vi = idx[i + (size_t)k];
                        p[k] = world.apply(Vec3{pos[vi*pc+0], pos[vi*pc+1], pos[vi*pc+2]});
                        U.push_back((float)uv[vi*uc+0]);
                        U.push_back((float)uv[vi*uc+1]);
                    }
                    const Vec3 c = cross(p[1] - p[0], p[2] - p[0]);
                    A.push_back((float)(0.5 * std::sqrt(dot(c, c))));
                }
            }
        });
    }

    // Bind glTF texture `ti` in `role` (with glTF's per-material factor `p0..p2` folded
    // in) to a Scene::textures slot, returning its id or -1. `outMeanMetal`, when given,
    // receives the mean of the map's BLUE channel -- for a metallicRoughness map that is
    // the mean metallic, which is the only thing the single-BSDF material choice below
    // can act on (ftrace has no per-texel metal/dielectric blend).
    // `mat`: the glTF material binding it, whose own surface weighs the means (MapMeans).
    auto bindTex = [&](int ti, TexRole role, double p0, double p1, double p2,
                       double* outMeanMetal, double* outMeanRough = nullptr,
                       double* outMetalFrac = nullptr, double* outMurkyFrac = nullptr,
                       int mat = -1) -> int {
        if (texStopped) return -1;
        const auto give = [&](const TexCacheEnt& e) {
            const MapMeans* mm = &e.all;
            for (const MapMeans& x : e.perMat)
                if (x.mat == mat) { mm = &x; break; }
            if (outMeanMetal) *outMeanMetal = mm->meanMetal;
            if (outMeanRough) *outMeanRough = mm->meanRough;
            if (outMetalFrac) *outMetalFrac = mm->metalFrac;
            if (outMurkyFrac) *outMurkyFrac = mm->murkyFrac;
        };
        const TexSource ts = sourceOf(ti);
        if (!ts.image) return -1;
        for (const TexCacheEnt& e : texCache)
            if (e.source.sameMap(ts) && e.role == (int)role &&
                e.p0 == p0 && e.p1 == p1 && e.p2 == p2) {
                give(e);
                return e.sceneTex;
            }

        Texture tex;
        const TexEncoding enc = (role == TexRole::Color) ? TexEncoding::sRGB : TexEncoding::Linear;
        std::string terr;
        if (!gltfimpl::decodeGltfImage(*ts.image->bytes, ts.image->key, "glTF image " + std::to_string(ts.image->src),
                                       enc, tex, terr, imageStore)) {
            std::fprintf(stderr, "[gltf] %s: %s (texture ignored)\n", authored.c_str(), terr.c_str());
            ts.image->failed = true;   // these bytes do not decode, whichever entry names them
            return -1;
        }
        downscaleTexture(tex, kGltfMaxTexDim);
        tex.wrap = ts.wrap;
        tex.filter = ts.filter;

        // `murkyFrac`: the share of texels whose metalness is neither clearly metal nor clearly not
        // (strictly between 0.15 and 0.85) -- the -import-metal hint's heuristic, below. Each mean
        // and share weighs a texel by the surface its material maps onto it (mrUV, coverTexels), so
        // an atlas's gutters weigh nothing and two materials sharing one are each typed by their own
        // part of it; a material no placed surface samples weighs all texels alike (`all`).
        // `p1` carries metallicFactor for the Roughness role, `p0` for the Metalness one.
        MapMeans all;
        std::vector<MapMeans> perMat;
        const bool wantMeans = outMeanMetal || outMeanRough || outMetalFrac || outMurkyFrac;
        if (role == TexRole::Metalness || role == TexRole::Roughness) {
            const size_t n = tex.rgb.size();
            const double mf = (role == TexRole::Roughness) ? p1 : p0;
            std::vector<double> mvA(n), gA;
            for (size_t i = 0; i < n; ++i) mvA[i] = std::min(1.0, std::max(0.0, tex.rgb[i].z * mf));
            if (role == TexRole::Roughness) {
                gA.resize(n);
                for (size_t i = 0; i < n; ++i) gA[i] = gltfRoughness(tex.rgb[i].y * p0);
            }
            struct Acc { double w = 0.0, metal = 0.0, above = 0.0, murky = 0.0, rough = 0.0; };
            const auto accAt = [&](Acc& a, size_t i, double wi) {
                const double mv = mvA[i];
                a.w += wi; a.metal += wi * mv;
                if (mv >= 0.5) a.above += wi;
                if (mv > 0.15 && mv < 0.85) a.murky += wi;
                if (!gA.empty()) a.rough += wi * gA[i];
            };
            const auto meansOf = [&](const Acc& a, int m) {
                MapMeans r;
                r.mat = m;
                if (a.w > 0.0) {
                    r.meanMetal = a.metal / a.w; r.metalFrac = a.above / a.w; r.murkyFrac = a.murky / a.w;
                }
                r.meanRough = (!gA.empty() && a.w > 0.0) ? a.rough / a.w : p0;
                return r;
            };
            Acc acc0;
            for (size_t i = 0; i < n; ++i) accAt(acc0, i, 1.0);
            all = meansOf(acc0, -1);
            // The requester's own means, and those of each other material whose map is this one (its
            // image and sampling, whichever texture object names them) and whose factors (as the file
            // gives them) are this binding's: the ones that will find it in the cache. A material with
            // other factors binds, and weighs, on its own.
            const bool rough = role == TexRole::Roughness;
            for (size_t m = 0; wantMeans && m < mrSrcOfMat.size() && m < mrArea.size() && n > 0; ++m) {
                if (mrArea[m].empty() || !mrSrcOfMat[m].sameMap(ts)) continue;
                const bool same = rough ? (mrRoughF[m] == p0 && mrMetalF[m] == p1) : (mrMetalF[m] == p0);
                if ((int)m != mat && !same) continue;
                Acc a;
                coverTexels(tex.w, tex.h, tex.wrap, mrUV[m], mrArea[m],
                            [&](size_t i, double share) { accAt(a, i, share); });
                if (a.w > 0.0) perMat.push_back(meansOf(a, (int)m));
            }
            // The texels as ftrace reads them, broadcast so scalarAt (which averages RGB) reads
            // the one plane: the metalness for the Metalness role; for the Roughness role each
            // texel as an ftrace roughness (gltfRoughness), so the map, its mean and the constant
            // that stands in for it all mean what the asset's author saw. (glTF packs occlusion /
            // roughness / metalness into R/G/B of one image.) The mean roughness is the material's
            // constant: a Meshy-class export writes `roughnessFactor 1.0` and puts the real value
            // in the map, so the factor alone made every consumer that cannot sample the texture
            // -- the preview rasterizers among them -- draw a lobe so broad it was invisible.
            for (size_t i = 0; i < n; ++i) {
                const double v = gA.empty() ? mvA[i] : gA[i];
                tex.rgb[i] = Vec3{v, v, v};
            }
        } else if (role == TexRole::Color) {
            if (p0 != 1.0 || p1 != 1.0 || p2 != 1.0)
                for (Vec3& c : tex.rgb) c = Vec3{c.x * p0, c.y * p1, c.z * p2};
            {
                const auto _fitT0 = std::chrono::steady_clock::now();
                const bool okFit = tex.buildReflCoeff();
                g_texFitMs += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - _fitT0).count();
                if (!okFit) { texStopped = true; return -1; }
            }
        }

        // By its image and role, and where the image is already bound in this role (other factors or sampling), by
        // how many times before, so no two are named alike.
        int boundBefore = 0;
        for (const TexCacheEnt& e : texCache)
            if (e.source.image == ts.image && e.role == (int)role) ++boundBefore;
        tex.name = authored + "#img" + std::to_string(ts.image->src) +
                   (role == TexRole::Color ? ":color"
                    : role == TexRole::Roughness ? ":rough"
                    : role == TexRole::Metalness ? ":metal" : ":normal") +
                   (boundBefore ? "." + std::to_string(boundBefore) : std::string());
        const int id = (int)s.textures.size();
        s.textures.push_back(std::move(tex));
        if (role != TexRole::Metalness && role != TexRole::Roughness) all.meanRough = p0;
        texCache.push_back(TexCacheEnt{ts, (int)role, p0, p1, p2, id, all, std::move(perMat)});
        give(texCache.back());
        return id;
    };

    // --- the import_metal hint (0.368.1) ----------------------------------------------
    // A material whose metalness map is part metal is typed by the map's MEAN unless
    // `import_metal mix` (or `-import-metal mix`) is given, and that default is defensive:
    // AI-generated assets often carry a murky mid-grey metalness nobody meant physically (the
    // Meshy Alice: 86 % of texels between 0.15 and 0.85), which per-texel import turns into
    // metallic-looking paint and fabric.
    // A CLEAN map -- nearly every texel clearly metal or clearly not -- is the opposite case, an
    // intentional mask (sequins, trim, inlay), and there the mean is exactly wrong. So the
    // loader measures the murky share and says which case it is looking at, once per distinct
    // map; it does not act on it. Thresholds from the assets on hand: the sequinned Alice 0 %,
    // then nothing below 39 % (the Meshy vacuum chamber).
    // `mixOn`: the per-texel reading is already chosen, so the verdict confirms it or warns,
    // naming what chose it -- the mesh's keyword or the flag.
    const char* const mixBy = metalMix > 0 ? "import_metal mix" : "-import-metal mix";
    auto metalVerdict = [mixBy](double murky, bool mixOn) -> std::string {
        char b[512];
        if (mixOn) {
            if (murky < 0.10)
                std::snprintf(b, sizeof b, "the map is CLEAN (only %.1f%% of its texels are between 0.15 and "
                              "0.85), an intentional metal mask -- per-texel is the right reading", 100.0 * murky);
            else if (murky >= 0.30)
                std::snprintf(b, sizeof b, "the map is MURKY (%.1f%% of its texels are between 0.15 and 0.85), "
                              "which reads as generator noise -- if paint or fabric now looks metallic, "
                              "drop %s", 100.0 * murky, mixBy);
            else
                std::snprintf(b, sizeof b, "the map is PARTLY MURKY (%.1f%% of its texels are between 0.15 "
                              "and 0.85) -- compare with a render without %s", 100.0 * murky, mixBy);
            return b;
        }
        if (murky < 0.10)
            std::snprintf(b, sizeof b, "the map is CLEAN (only %.1f%% of its texels are between 0.15 and "
                          "0.85; the rest are clearly metal or clearly not), which reads as an "
                          "intentional metal mask -- you probably WANT import_metal mix (or -import-metal mix)", 100.0 * murky);
        else if (murky >= 0.30)
            std::snprintf(b, sizeof b, "the map is MURKY (%.1f%% of its texels are between 0.15 and 0.85, "
                          "neither metal nor not), which reads as generator noise -- the default "
                          "(the mean) is probably RIGHT", 100.0 * murky);
        else
            std::snprintf(b, sizeof b, "the map is PARTLY MURKY (%.1f%% of its texels are between 0.15 "
                          "and 0.85) -- it could go either way; compare a render with and without "
                          "import_metal mix (or -import-metal mix)", 100.0 * murky);
        return b;
    };
    std::vector<std::pair<const ImageOfBytes*, double>> metalHinted;   // (image, metallicFactor) already reported
    auto firstHint = [&](int ti, double factor) {
        const TexSource ts = sourceOf(ti);
        if (!ts.image) return false;   // no image, so no map to report on
        for (const auto& h : metalHinted) if (h.first == ts.image && h.second == factor) return false;
        metalHinted.push_back({ts.image, factor});
        return true;
    };

    // --- materials: map each glTF material index -> a scene material id ------------
    std::vector<int> matMap;   // gltf material index -> scene mat id
    if (importMaterials) {
        if (const minijson::Value* mats = doc.root.find("materials"); mats && mats->isArray()) {
            matMap.resize(mats->arr.size(), fallbackMat);
            for (size_t i = 0; i < mats->arr.size(); ++i) {
                const minijson::Value& mj = mats->arr[i];
                double r = 0.8, g = 0.8, b = 0.8;
                double metallic = 1.0, roughness = 1.0;
                TexRef baseTex, mrTex;
                if (const minijson::Value* pmr = mj.find("pbrMetallicRoughness")) {
                    if (const minijson::Value* bc = pmr->find("baseColorFactor");
                        bc && bc->isArray() && bc->arr.size() >= 3) {
                        r = bc->arr[0].asNumber(0.8);
                        g = bc->arr[1].asNumber(0.8);
                        b = bc->arr[2].asNumber(0.8);
                    }
                    metallic  = pmr->numAt("metallicFactor", 1.0);
                    roughness = pmr->numAt("roughnessFactor", 1.0);
                    baseTex = texRefOf(pmr, "baseColorTexture");
                    mrTex   = texRefOf(pmr, "metallicRoughnessTexture");
                }
                const TexRef nrmTex = texRefOf(&mj, "normalTexture");
                double normalScale = 1.0;
                if (const minijson::Value* nt = mj.find("normalTexture"); nt && nt->isObject())
                    normalScale = nt->numAt("scale", 1.0);

                // Bind the maps BEFORE the BSDF is chosen: `metallic` below is the number
                // that decides diffuse-vs-metal, and in a textured material the factor is
                // only half of it -- Meshy and friends emit metallicFactor 1.0 with the
                // real (near-zero) metalness in the map's blue channel, so reading the
                // factor alone turns a painted character into a mirror.
                int reflectTexId = -1, roughTexId = -1, normalTexId = -1;
                if (baseTex.index >= 0) {
                    reflectTexId = bindTex(baseTex.index, TexRole::Color, r, g, b, nullptr);
                    if (reflectTexId >= 0) { r = g = b = 1.0; }   // factor folded into the texels
                }
                const double metalFactor0 = metallic;   // the raw metallicFactor; the map's mean replaces it below
                double metalFrac = 0.0;          // fraction of texels that are genuinely metal
                double murkyFrac = 0.0;          // fraction neither clearly metal nor clearly not
                if (mrTex.index >= 0) {
                    double meanMetal = metallic, meanRough = roughness;
                    roughTexId = bindTex(mrTex.index, TexRole::Roughness, roughness, metallic, 0.0,
                                         &meanMetal, &meanRough, &metalFrac, &murkyFrac, (int)i);
                    if (roughTexId >= 0) {
                        // `meanMetal` already carries metallicFactor (passed as p1), so this is
                        // an assignment, not a second multiply -- squaring it would read a
                        // half-metal export as quarter-metal.
                        metallic = meanMetal;
                        // The map's mean becomes the material's CONSTANT roughness. The
                        // factor is the wrong representative when the real value is in the
                        // map (`roughnessFactor 1.0` + a 0.25 map is the Meshy house style),
                        // and every consumer that cannot sample the texture reads the
                        // constant: the preview rasterizers drew a fully-rough lobe, so
                        // broad it was invisible, on a surface the render showed as satin.
                        roughness = meanRough;
                    }
                }
                // With no map the factor is the whole roughness, in glTF's units (with one, the
                // map's mean above is already in ftrace's).
                if (roughTexId < 0) roughness = gltfRoughness(roughness);
                if (nrmTex.index >= 0)
                    normalTexId = bindTex(nrmTex.index, TexRole::Normal, 0.0, 0.0, 0.0, nullptr);
                if (texStopped) { err = "scene load stopped"; return 0; }
                // --- KHR material extensions: where GLASS actually lives ---------------
                // A transmissive glTF material says almost nothing in its core block — a
                // coloured gem is routinely `baseColorFactor [1,1,1,1]`, with the tint in
                // KHR_materials_volume and the transparency in KHR_materials_transmission.
                // Ignoring these does not lose a nuance, it turns every gem into an opaque
                // white ball.
                double khrIor = 1.5, khrTransmission = 0.0, khrDispersion = 0.0;
                double attC[3] = {1.0, 1.0, 1.0};
                double attDist = 0.0;                 // 0 == absent == glTF's +infinity
                if (const minijson::Value* ext = mj.find("extensions")) {
                    if (const minijson::Value* e = ext->find("KHR_materials_ior"))
                        khrIor = e->numAt("ior", 1.5);
                    if (const minijson::Value* e = ext->find("KHR_materials_transmission"))
                        khrTransmission = e->numAt("transmissionFactor", 0.0);
                    if (const minijson::Value* e = ext->find("KHR_materials_dispersion"))
                        khrDispersion = e->numAt("dispersion", 0.0);
                    if (const minijson::Value* e = ext->find("KHR_materials_volume")) {
                        attDist = e->numAt("attenuationDistance", 0.0);
                        if (const minijson::Value* ac = e->find("attenuationColor");
                            ac && ac->isArray() && ac->arr.size() >= 3) {
                            attC[0] = ac->arr[0].asNumber(1.0);
                            attC[1] = ac->arr[1].asNumber(1.0);
                            attC[2] = ac->arr[2].asNumber(1.0);
                        }
                    }
                }
                Material m;
                // Dielectric: add glTF's specular lobe over the body -- 0 none / 1 mix / 2 layered.
                // An INT: from 0.317.0 to 0.367.2 this was a `bool`, which folded 2 into 1, so the
                // `wantCoat >= 2` branch below was unreachable and `-import-specular layered`
                // silently built the `mix` stack.
                int wantCoat = 0;
                // MIXED METALNESS (0.339.0, TODO item 2). glTF's metalness is per TEXEL and a
                // material here is one BSDF, so typing the surface by the map's mean renders a
                // genuinely metallic region as a 4 % dielectric (Alice: mean 0.28, p90 0.53).
                // When the map is neither mostly-metal nor mostly-dielectric, the body becomes
                // TWO lobes chosen per texel by the map. The window is deliberately wide: a map
                // that is 99 % one thing is typed as that one thing and imports bit-identically.
                const bool partMetal = (mrTex.index >= 0 && khrTransmission < 0.5 &&
                                        metalFrac > 0.02 && metalFrac < 0.98);
                const bool mixBody = honourMetal && partMetal;
                int metalTexId = -1;
                const minijson::Value* matNameV = mj.find("name");
                const std::string matName = (matNameV && matNameV->isString()) ? matNameV->str
                                                                            : "#" + std::to_string(i);
                // A mesh that chose `import_metal mean` has decided: no hint for it.
                if (!honourMetal && metalMix < 0 && partMetal && firstHint(mrTex.index, metalFactor0))
                    std::fprintf(stderr,
                        "[gltf] %s: material \"%s\" is part metal (%.1f%% of its texels have metalness >= 0.5; "
                        "mean %.3f), so it is imported as %s -- the whole material typed by the map's mean.\n"
                        "       `import_metal mix` on the mesh block (or -import-metal mix, for every mesh) "
                        "would honour the map texel by texel instead: metal where it says metal, the "
                        "dielectric elsewhere. The mean is the default because AI-generated maps are often a "
                        "murky mid-grey nobody meant physically, which per-texel import turns into "
                        "metallic-looking paint and fabric.\n"
                        "       For this model: %s.\n",
                        authored.c_str(), matName.c_str(), 100.0 * metalFrac, metallic,
                        metallic >= 0.5 ? "METAL" : "NON-METAL", metalVerdict(murkyFrac, false).c_str());
                if (mixBody) {
                    metalTexId = bindTex(mrTex.index, TexRole::Metalness, metalFactor0, 0.0, 0.0, nullptr);
                    if (metalTexId < 0) {
                        std::fprintf(stderr, "[gltf] %s: metalness map could not be bound -- "
                                             "falling back to a single BSDF typed by the mean\n", authored.c_str());
                    }
                }
                m.reflect = rgbToReflectanceJH(r, g, b);
                // Heuristic map onto the spectral BSDFs: transmissive -> dielectric,
                // metals -> glossy tinted by the base color, everything else -> diffuse.
                // The 0.5 cut on transmission mirrors the one already used on metallic:
                // these are single-BSDF materials, so a partially transmissive surface has
                // to be called one thing or the other.
                if (khrTransmission >= 0.5) {
                    m.type = MatType::Dielectric;
                    m.roughness = std::max(0.0, roughness);
                    // KHR_materials_dispersion states its strength as 20/Abbe, so an Abbe
                    // number falls straight out of it. Turn that into the two-term Cauchy
                    // n(l) = A + B/l^2 that reproduces the same n_d and the same F-to-C
                    // spread: B from V = (n_d-1)/(n_F-n_C), then A so n(587.6nm) == n_d.
                    if (khrDispersion > 1e-6) {
                        const double V  = 20.0 / khrDispersion;         // Abbe number
                        const double lF = 0.4861, lC = 0.6563, lD = 0.5876;   // micrometres
                        const double B  = (khrIor - 1.0) /
                                          (V * (1.0 / (lF * lF) - 1.0 / (lC * lC)));
                        const double A  = khrIor - B / (lD * lD);
                        m.ior = cauchy(A, B);
                    } else {
                        m.ior = iorConstant(khrIor);
                    }
                    // KHR_materials_volume: transmittance over a distance d is
                    // attenuationColor^(d/attenuationDistance) — Beer-Lambert with
                    // sigma = -ln(attenuationColor)/attenuationDistance, which is exactly
                    // what ftrace's `absorb` is (a coefficient per metre). An absent or
                    // infinite attenuationDistance means no absorption at all.
                    if (attDist > 0.0) {
                        auto sigma = [attDist](double c) {
                            c = std::min(1.0, std::max(1e-6, c));       // ln(0) guard
                            return -std::log(c) / attDist;
                        };
                        const double sr = sigma(attC[0]), sg = sigma(attC[1]), sb = sigma(attC[2]);
                        if (sr > 1e-9 || sg > 1e-9 || sb > 1e-9) {
                            m.absorb = rgbToReflectanceJH(sr, sg, sb);
                            m.absorbRefDist = attDist;   // preview hint; see Material
                        }
                    }
                } else if (mixBody) {
                    // MIXED metalness (0.339.0): neither answer is right for the whole
                    // surface, so the body becomes two lobes picked per texel by the map.
                    // Built as the dielectric below -- the metal lobe is spliced in after the
                    // coat, where the body id is known.
                    m.type = MatType::Diffuse;
                    wantCoat = gltfimp::dielectricSpecular;
                } else if (metallic >= 0.5) {
                    m.type = MatType::Glossy;
                    m.roughness = std::max(kGltfMinRoughness, roughness);
                } else {
                    // A DIELECTRIC. glTF gives it a specular lobe as well as an albedo -- F0 =
                    // ((n-1)/(n+1))^2, 4 % at the default ior 1.5, carrying the SAME roughness
                    // map -- and dropping it is what imports a satin dress as chalk. The body is
                    // built here exactly as before; the lobe is added over it below, once the
                    // maps are bound, so the two share them.
                    m.type = MatType::Diffuse;
                    wantCoat = gltfimp::dielectricSpecular;   // 0 none / 1 mix / 2 layered
                }
                // Bind the maps. reflectTex REPLACES the constant `reflect` spectrum at
                // each hit (the factor is already folded into its texels above), so it is
                // safe on every BSDF; roughnessTex is inert on a Diffuse material but is
                // bound anyway, so that a material re-typed later still has its data.
                m.reflectTex  = reflectTexId;
                m.roughnessTex = roughTexId;
                if (normalTexId >= 0) {
                    m.normalTex = normalTexId;
                    m.normalStrength = normalScale;
                }
                // THE DIELECTRIC'S SPECULAR LOBE (0.316.0). By default (0.371.0) the physical
                // coat, `layered` with glTF's no-bounce body (see gltfimp::dielectricSpecular).
                // `-import-specular mix` builds the older two-lobe form instead -- an uncoloured
                // glossy lobe selected with probability F0, the diffuse body with 1-F0. The price
                // of the mix is the Fresnel ANGULAR RAMP: a mix weight is a constant, so the lobe
                // stays at F0 instead of rising toward grazing incidence, and the silhouette rim
                // sheen is missing.
                // Mix weights are selection probabilities that are NOT reweighted, so the two
                // lobes partition each photon exactly and energy is conserved by construction.
                if (wantCoat) {
                    // The body is the material built above, unchanged; what differs is how the
                    // lobe is put over it. See gltfimp::dielectricSpecular for the two forms and
                    // why `mix` is the default.
                    Material body = m;
                    const int bodyId = (int)s.mats.size();
                    s.mats.push_back(body);
                    if (wantCoat >= 2) {
                        // A REAL COAT: a Fresnel interface of index `ior`, which gives both the
                        // 4 % normal-incidence reflectance AND the ramp toward grazing that a
                        // constant mix weight cannot express.
                        Material lay;
                        lay.type = MatType::Layered;
                        lay.coatModel = 0;                       // Fresnel dielectric interface
                        // glTF's dielectric is fresnel_mix: the base colour IS the diffuse lobe's
                        // albedo, weighted by 1-F, with no light bouncing back down off the coat's
                        // underside. The varnish model (`scatter analytic`) adds exactly that
                        // bounce, a(1-F_dr)/(1-a F_dr), F_dr = 0.597 at n 1.5 -- a third darker on
                        // the Alice2 GLB, and more so in saturated colours (known-issues
                        // GLTF-LAYERED-DEFAULT). An import means what the asset was authored for.
                        lay.coatScatter = 2;
                        lay.ior = iorConstant(khrIor);           // KHR_materials_ior, else 1.5
                        lay.roughness = std::max(kGltfMinRoughness, roughness);
                        lay.roughnessTex = roughTexId;           // glTF's roughness drives the coat
                        if (normalTexId >= 0) {
                            lay.normalTex = normalTexId;         // the coat follows the same bumps
                            lay.normalStrength = normalScale;
                        }
                        lay.mixChildren = {bodyId};
                        lay.mixWeights  = {1.0};
                        m = lay;
                    } else {
                        // The flat-weight stack, for the modes that refuse `layered`. The 4 % lives
                        // in the mix weight, so the lobe itself is white -- folding F0 in twice
                        // would square it.
                        const double f0 = ((khrIor - 1.0) / (khrIor + 1.0)) *
                                          ((khrIor - 1.0) / (khrIor + 1.0));
                        Material coat;
                        coat.type = MatType::Glossy;
                        coat.reflect = rgbToReflectanceJH(1.0, 1.0, 1.0);
                        coat.roughness = std::max(kGltfMinRoughness, roughness);
                        coat.roughnessTex = roughTexId;
                        if (normalTexId >= 0) {
                            coat.normalTex = normalTexId;
                            coat.normalStrength = normalScale;
                        }
                        const int coatId = (int)s.mats.size();
                        s.mats.push_back(coat);
                        Material mix;
                        mix.type = MatType::Mix;
                        mix.mixChildren = {coatId, bodyId};
                        mix.mixWeights  = {f0, 1.0 - f0};
                        // The normal map goes on the WRAPPER too. The tracers perturb the shading
                        // normal once, at closestHit, from the HIT's material -- this mix -- and never
                        // consult a child's normalTex, so a map carried only by the lobes below is
                        // silently dropped. It was, from 0.316.0 to 0.367.2: every imported
                        // dielectric path-traced flat. (The preview rasterizers resolve a mix to its
                        // children and read THEIR maps, so the children keep theirs.)
                        if (normalTexId >= 0) {
                            mix.normalTex = normalTexId;
                            mix.normalStrength = normalScale;
                        }
                        m = mix;
                    }
                }
                // THE METAL LOBE (0.339.0). `m` is now the dielectric as built above -- a
                // `layered` coat over a one-lobe body, or a flat 2-lobe mix, or the bare body.
                // The metal goes in BESIDE the diffuse body, chosen per texel by the map.
                // ONE level of compound is what both resolvers support (host mixResolveChild /
                // device dResolveCompound resolve a single step), so the mix must live in the
                // body-lobe list of the layered stack rather than wrapping it -- wrapping would
                // nest Mix over Layered, which neither backend unwraps, and the dielectric would
                // silently shade through the `default:` branch.
                if (mixBody && metalTexId >= 0) {
                    Material metal;
                    metal.type = MatType::Glossy;
                    metal.reflect = rgbToReflectanceJH(r, g, b);   // glTF: base colour IS the metal's tint
                    metal.reflectTex = reflectTexId;
                    metal.roughness = std::max(kGltfMinRoughness, roughness);
                    metal.roughnessTex = roughTexId;
                    if (normalTexId >= 0) { metal.normalTex = normalTexId; metal.normalStrength = normalScale; }
                    const int metalId = (int)s.mats.size();
                    s.mats.push_back(metal);
                    // Constant weights beside the map, for any consumer that cannot sample a
                    // texture (the preview rasterizers): the map's own mean is the honest one.
                    const double wm = std::min(1.0, std::max(0.0, metallic));
                    int bodyId = -1;
                    if (m.type == MatType::Layered && m.mixChildren.size() == 1) {
                        bodyId = m.mixChildren[0];                  // the coat stays over both lobes
                        m.mixChildren = {metalId, bodyId};
                        m.mixWeights  = {wm, 1.0 - wm};
                        m.mixWeightTex = metalTexId;
                    } else if (m.type == MatType::Mix && m.mixChildren.size() == 2) {
                        // The flat-weight coat form (`-import-specular mix`): its 4 % white lobe is
                        // the thing that has to go, because a 2-child mix has exactly one weight
                        // slot and metal-vs-dielectric is the bigger of the two errors by far.
                        bodyId = m.mixChildren[1];
                        m.mixChildren = {metalId, bodyId};
                        m.mixWeights  = {wm, 1.0 - wm};
                        m.mixWeightTex = metalTexId;
                    } else {
                        Material body = m;                          // no coat at all: plain A/B
                        bodyId = (int)s.mats.size();
                        s.mats.push_back(body);
                        Material mx;
                        mx.type = MatType::Mix;
                        mx.mixChildren = {metalId, bodyId};
                        mx.mixWeights  = {wm, 1.0 - wm};
                        mx.mixWeightTex = metalTexId;
                        // On the wrapper, where the tracers read it (see the flat coat above).
                        if (normalTexId >= 0) { mx.normalTex = normalTexId; mx.normalStrength = normalScale; }
                        m = mx;
                    }
                    if (firstHint(mrTex.index, metalFactor0))
                        std::fprintf(stderr, "[gltf] %s: material \"%s\": metalness map is mixed (%.1f%% of texels "
                                             "metal, mean %.3f) -- %s splits the body into a metal "
                                             "lobe and a dielectric one, chosen per texel.\n"
                                             "       For this model: %s.\n",
                                     authored.c_str(), matName.c_str(), 100.0 * metalFrac, metallic,
                                     mixBy, metalVerdict(murkyFrac, true).c_str());
                }
                int id = (int)s.mats.size();
                s.mats.push_back(m);
                matMap[i] = id;
            }
        }
    }
    // The maps' means are taken: their surfaces' UVs are not needed past the materials, nor are the images bound,
    // their decodes (this load's own store; a -serve server's keeps its) and the files read for them.
    std::vector<std::vector<float>>().swap(mrUV);
    std::vector<std::vector<float>>().swap(mrArea);
    loadImages.clear();
    for (ImageEntry& e : imageEntries) std::vector<uint8_t>().swap(e.bytes.owned);
    auto resolveMat = [&](int gltfMatIdx) -> int {
        if (importMaterials && gltfMatIdx >= 0 && gltfMatIdx < (int)matMap.size())
            return matMap[gltfMatIdx];
        return fallbackMat;
    };

    if (!meshes || !meshes->isArray()) { err = "glTF has no meshes"; return 0; }

    int added = 0;
    int skippedNonTri = 0;

    // Emit one mesh's primitives, transformed by `world` (already includes xf).
    std::function<void(int, const Affine&)> emitMesh =
        [&](int meshIdx, const Affine& world) {
        if (meshIdx < 0 || meshIdx >= (int)meshes->arr.size()) return;
        const minijson::Value& mesh = meshes->arr[meshIdx];
        const minijson::Value* prims = mesh.find("primitives");
        if (!prims || !prims->isArray()) return;
        for (const minijson::Value& prim : prims->arr) {
            int mode = prim.intAt("mode", 4);
            if (mode != 4) { ++skippedNonTri; continue; }   // only TRIANGLES
            const minijson::Value* attrs = prim.find("attributes");
            if (!attrs || !attrs->isObject()) continue;
            int posAcc = attrs->intAt("POSITION", -1);
            int nrmAcc = attrs->intAt("NORMAL", -1);
            int uvAcc  = attrs->intAt("TEXCOORD_0", -1);
            int colAcc = attrs->intAt("COLOR_0", -1);
            if (posAcc < 0) continue;
            std::vector<double> pos, nrm, uv;
            int pc = 0, nc = 0, uc = 0;
            if (!readAccessorFloat(doc, posAcc, pos, pc) || pc < 3) continue;
            bool hasN = (nrmAcc >= 0) && readAccessorFloat(doc, nrmAcc, nrm, nc) && nc >= 3;
            bool hasUV = (uvAcc >= 0) && readAccessorFloat(doc, uvAcc, uv, uc) && uc >= 2;
            // COLOR_0 is glTF's per-vertex colour. It is already LINEAR (unlike a PLY's
            // display-space bytes) and may be VEC3 or VEC4 — the alpha is ignored, since
            // ftrace has no per-vertex opacity to put it in.
            std::vector<double> vcol; int cc = 0;
            bool hasVC = (colAcc >= 0) && readAccessorFloat(doc, colAcc, vcol, cc) && cc >= 3;
            size_t vcount = pos.size() / pc;
            int gltfMat = prim.intAt("material", -1);
            const bool skipThis = gltfMat >= 0 && gltfMat < (int)matSkip.size() && matSkip[gltfMat];
            if (skipThis) {
                ++skippedByMat;             // `skip_material` -- bundled backdrop, not the subject
                if (!sections) continue;    // ...unless a tool wants it as reference (cut out below)
            }
            int matId = resolveMat(gltfMat);
            // For a tool: this primitive's triangles are the ones appended from here on. A
            // skipped one is emitted exactly like the rest (same transform, same normals) and
            // then cut off the end of Scene::tris into its record, so no earlier triangle moves.
            const size_t primTri0 = s.tris.size(), primVcol0 = s.vertColors.size();
            auto recordSection = [&]() {
                if (!sections) return;
                GltfSection sec;
                if (const minijson::Value* mats = doc.root.find("materials");
                    mats && mats->isArray() && gltfMat >= 0 && gltfMat < (int)mats->arr.size())
                    if (const minijson::Value* nm = mats->arr[(size_t)gltfMat].find("name"); nm && nm->isString())
                        sec.material = nm->str;
                sec.matId = matId;
                if (skipThis) {
                    sec.skipped = true;
                    sec.ref.assign(s.tris.begin() + (std::ptrdiff_t)primTri0, s.tris.end());
                    for (Tri& t : sec.ref) t.vcol = -1;          // its vertex colours go with the cut
                    added -= (int)(s.tris.size() - primTri0);
                    s.tris.resize(primTri0);
                    s.vertColors.resize(primVcol0);
                } else {
                    sec.triStart = primTri0;
                    sec.triCount = s.tris.size() - primTri0;
                }
                if (sec.skipped ? !sec.ref.empty() : sec.triCount > 0) sections->push_back(std::move(sec));
            };

            auto vertPos = [&](uint32_t vi) {
                return world.apply(Vec3{pos[vi*pc+0], pos[vi*pc+1], pos[vi*pc+2]});
            };
            auto vertNrm = [&](uint32_t vi) -> Vec3 {
                if (!hasN) return Vec3{0, 0, 0};
                Vec3 n = world.applyNormal(Vec3{nrm[vi*nc+0], nrm[vi*nc+1], nrm[vi*nc+2]});
                double l = std::sqrt(dot(n, n));
                return l > 1e-18 ? n * (1.0 / l) : Vec3{0, 0, 0};
            };
            auto vertUV = [&](uint32_t vi) -> Vec3 {
                if (!hasUV) return Vec3{0, 0, 0};
                // glTF's UV origin is the image's TOP-left (v grows downward); ftrace's
                // is the BOTTOM-left (Texture::sampleRgb indexes row (1-v)*h of top-left
                // storage), which is the OBJ/OpenGL convention the rest of the loader
                // family already uses. Without this flip every glTF texture renders
                // vertically mirrored -- and mirrored on a UV atlas is not "upside down",
                // it is each shell landing on a DIFFERENT shell's pixels, i.e. noise.
                // Flipping here rather than flipping the image also keeps the derived
                // tangent frames (geometry.h) consistent, so normal maps stay correct.
                return Vec3{uv[vi*uc+0], 1.0 - uv[vi*uc+1], 0};
            };
            auto emitTri = [&](uint32_t a, uint32_t bIdx, uint32_t c) {
                if (a >= vcount || bIdx >= vcount || c >= vcount) return;
                Tri t{vertPos(a), vertPos(bIdx), vertPos(c), matId, -1, {}};
                if (hasUV) { t.uv0 = vertUV(a); t.uv1 = vertUV(bIdx); t.uv2 = vertUV(c); }
                if (hasN)  { t.n0 = vertNrm(a); t.n1 = vertNrm(bIdx); t.n2 = vertNrm(c); }
                if (hasVC) {
                    t.vcol = (int)(s.vertColors.size() / 3);
                    for (uint32_t vi : {a, bIdx, c})
                        for (int k = 0; k < 3; ++k)
                            s.vertColors.push_back((float)std::max(0.0, vcol[vi * cc + k]));
                }
                s.tris.push_back(t);
                ++added;
            };

            int idxAcc = prim.intAt("indices", -1);
            if (idxAcc >= 0) {
                std::vector<uint32_t> idx;
                if (!readAccessorIndices(doc, idxAcc, idx)) continue;
                for (size_t i = 0; i + 2 < idx.size(); i += 3)
                    emitTri(idx[i], idx[i+1], idx[i+2]);
            } else {
                for (uint32_t i = 0; i + 2 < (uint32_t)vcount; i += 3)
                    emitTri(i, i+1, i+2);
            }
            recordSection();
        }
    };

    forEachMeshInstance(emitMesh);

    char skipNote[64] = {0};
    if (skippedByMat)
        std::snprintf(skipNote, sizeof skipNote, " (skip_material dropped %d prims)", skippedByMat);
    // Report the texture count: a glTF that silently imported ZERO maps is the failure
    // mode that looks like a lighting bug (a painted character arrives as a white blank),
    // so the load line has to say whether any arrived.
    char matNote[64] = {0};
    if (importMaterials && !matMap.empty()) {
        if (texCache.empty()) std::snprintf(matNote, sizeof matNote, " [glTF materials]");
        else std::snprintf(matNote, sizeof matNote, " [glTF materials, %d textures]",
                           (int)texCache.size());
    }
    if (gltfLoadStatsOn())
        std::fprintf(stderr, "[loadstats] asset %s: %.0f ms (decode %.0f, %d image(s) decoded, spectral fit %.0f), "
                     "%d tris\n",
                     path,
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - _gltfT0).count(),
                     gltfimpl::g_texDecodeMs - _gltfTex0, gltfimpl::g_texDecodes - _gltfDecodes0,
                     gltfimpl::g_texFitMs - _gltfFit0, added);
    std::printf("loadGltf: %s -> %d tris%s%s%s\n", path, added, matNote,
                skippedNonTri ? " (skipped non-triangle primitives)" : "", skipNote);
    if (added == 0 && err.empty()) err = "no triangles loaded (unsupported primitive layout?)";
    return added;
}
