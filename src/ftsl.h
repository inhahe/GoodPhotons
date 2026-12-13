// FTSL — the Forward-Tracer Scene Language loader.
//
// A small block-structured text format that populates the in-memory Scene + Camera
// from a file instead of a hand-written C++ builder. See docs/scene-language.md for
// the full design; this header implements Phase 1 (a loader for scenes the engine
// already renders) plus Phase 1e (full mesh transforms).
//
// Grammar (informal):
//   # line comment                             // …also works; both run to end of line
//                                              // (no /* … */ — see ftsl_frontend.hpp)
//   spectrum "name" = <spectrum-expr>          # named reusable spectrum
//   material "name" { key value ...  key value }
//   material "name" { type mix  layer "child" w  layer "child2" w  ... }  # stochastic blend
//   sphere   { center x y z  radius r  material name }
//   quad     { origin x y z  u x y z  v x y z  material name }
//   triangle { v0 x y z  v1 x y z  v2 x y z  material name }
//   mesh "name" { file "p.obj"  material name  translate x y z  rotate x y z  scale x y z }
//   light area       { origin ...  u ...  v ...  normal ...  spd <spectrum-expr> }
//   light collimated { dir x y z  spd <spectrum-expr> }   # repeatable: N emitters
//   light sphere     { center x y z  radius r  spd <spectrum-expr> }  # glowing ball
//   light cylinder   { center x y z  axis x y z  length l  radius r  [caps on] spd … }  # tube/fluorescent (caps=closed capsule)
//   light spot       { origin x y z  dir x y z  inner_angle d  outer_angle d  spd … }
//   light env        { spd <spectrum-expr> }   # constant infinite environment
//   light env        { file "sky.hdr"  rotate d  intensity s }  # image-based (lat-long)
//   medium   { sigma_t v  albedo v  g v  rayleigh true }
//   camera "name" { eye ...  look_at ...  up ...  fov_y d  aperture r  focus d  mode B
//                   preset <archetype>  # cinema|pocket|portable|vintage|vintage-slr (fills optics)
//                   lens <mm>  fstop <N>  zoom <x>  # photographic authoring (overrides fov_y/aperture)
//                   projection <name> | fisheye [type]  # lens projection (rectilinear default; §8.5)
//                   film { res W H  format <name>  size <Wmm> <Hmm>  iso .. shutter .. exposure .. } }
//     preset picks a physically-plausible camera archetype (sensor+focal+f-stop); any
//     knob after it overrides. Works in mode A/C (real DOF) and pinhole modes (fov only).
//     zoom <x> multiplies the focal length (x>1 tele/narrower, x<1 wider). projection
//     picks the lens map: rectilinear (default), equidistant/fisheye, equisolid,
//     stereographic, orthographic — the fisheye modes allow fov_y >= 180.
//   camera_path "name" { ... key <t> <ex ey ez> [<lx ly lz>] [<fov>]  dolly_zoom }
//     per-keyframe fov animates a zoom; dolly_zoom holds the subject size (Vertigo).
//     lens <mm> sets field of view from focal length and film height; fstop <N> sets a
//     physically-correct aperture (radius = focal/2N) and, for modes A/C, seats the film
//     at the image distance so depth of field matches a real lens. film format presets:
//     full-frame(35mm) aps-c micro-four-thirds super35 medium-format(645) 6x6 6x7
//     large-format(4x5) 8x10 (see filmFormatMM). size gives an explicit W H in mm.
//   render   { photons N  device auto  mode B }
//
// Statements are newline-terminated; brace values (table {…}, film {…}) nest. A
// spectrum expression is any of: a number (constant), `blackbody K`, `gaussian
// center=.. sigma=.. amp=..`, `shortpass edge=.. slope=.. amp=..`, `ior n`,
// `rgb r g b`, `hsv h s v` / `hsl h s l` (hue in [0,1], wraps), `whitewall [r]`,
// `redwall`, `greenwall`, `glass:BK7|SF10`,
// `preset:<illuminant>`, `spectrum:<name>`, `file:<path>` (a measured CSV curve),
// or `table { λ:v λ:v … }`.
#pragma once
#include <string>
#include <vector>
#include <memory>
#include <optional>
#include <unordered_map>
#include <map>
#include <set>
#include <deque>
#include <array>
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <functional>
#include <chrono>
#include "scene.h"
#include "camera.h"
#include "spectrum.h"
#include "lights.h"
#include "materials.h"
#include "mesh.h"
#include "gltf.h"
#include "meshvoxel.h"   // solid voxelization for `medium { bounds { object "<mesh>" } }`
#include "fbx.h"
#include "upsample.h"
#include "fur.h"         // `fur { }` groom generator — scatters `curve` strands (TODO §P1)
#include "deform.h"      // a mesh's `deform` blocks: falloff, rbf, elastic (ROADMAP 11 stage E)
#include "elastic_cache.h"   // ... the dynamic elastic, baked through a shot
#include "settle.h"      // hair settling — the load-time relaxation over the flattened strands
#include "hair.h"        // hair::Species — the measured fur presets `material { type hair }` names
#include "parallel.h"    // ft::stopRequested — cooperative `-stop` during a long load
#include "reaction.h"    // `texture { reaction { } }` — Gray-Scott bake (TODO §O6)
#include "color.h"
#include "sky.h"
#include "studio.h"
#include "record_ladder.h"   // generalized record-stop delimiter ladder (J3b item 2)

namespace ftsl {

// MODE J'S BEAM MAP (-jbeams, `render { jbeams }`; main.cpp's g_jBeamsCli / g_jBeamsScene and
// jBeamsResolve). Here, beside the scene's own key, so the command line and the scene read one
// grammar: `off`, `auto` or a beam count from 1 to 1e12 (never an out-of-range long long).
enum class JBeams { Off, Auto, Fixed };
inline constexpr long long kJBeamsDefault = 1000;   // the default fixed map's raw beams
struct JBeamsChoice {
    JBeams    rule = JBeams::Fixed;
    long long n    = kJBeamsDefault;   // a fixed map's raw beams a realization
};
inline bool parseJBeams(const char* v, JBeamsChoice& out) {
    if (!std::strcmp(v, "off"))  { out = {JBeams::Off, 0};  return true; }
    if (!std::strcmp(v, "auto")) { out = {JBeams::Auto, 0}; return true; }
    char* end = nullptr;
    const double n = std::strtod(v, &end);
    if (end == v || *end != '\0' || !(n >= 1.0 && n <= 1e12)) return false;
    out = {JBeams::Fixed, (long long)n};
    return true;
}

// A token is a number iff strtod consumes all of it (handles -1, 0.999, 1e30).
inline bool isNumber(const std::string& s) {
    if (s.empty()) return false;
    char* end = nullptr;
    std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}
inline double num(const std::string& s) { return std::strtod(s.c_str(), nullptr); }
// A word of an array's `[ … ]` group that holds numbers and commas alone (`0,`, `0,0.5`, `,`): the lexer
// leaves a comma glued to its neighbours, and the array reader (applyArrayCommas) splits it there.
inline bool isNumberOrCommas(const std::string& s) {
    size_t a = 0;
    for (;;) {
        const size_t b = s.find(',', a);
        const std::string piece = s.substr(a, b == std::string::npos ? std::string::npos : b - a);
        if (!piece.empty() && !isNumber(piece)) return false;
        if (b == std::string::npos) return true;
        a = b + 1;
    }
}
// Whether `s` is a number (isNumber), its value in `out` if it is: one parse, for a loop over data.
inline bool parseNumber(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    out = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size();
}

// `<space>:<upsampler>` with a non-empty name. Split out so isColourHead and evalSpectrum
// cannot drift on what counts as one.
inline bool isCustomColourHead(const std::string& h) {
    return h.size() > 4 && h[3] == ':' &&
           (h.compare(0, 3, "rgb") == 0 || h.compare(0, 3, "hsv") == 0 ||
            h.compare(0, 3, "hsl") == 0);
}

// The arity-3 COLOUR HEADS: every spectrum expression of the form `<head> a b c`,
// across all three colour spaces and all the upsamplers/emission forms. Kept as one
// list because two very different sites need the same answer: `evalSpectrum` (which
// consumes them as a value head) and a record channel's inline-colour TAG (where the
// head is written once for the whole channel and each stop supplies only the triple).
// Splitting the list would let the two drift, and the failure mode is silent — a head
// the tag accepts but `evalSpectrum` doesn't would turn a colour stop into a mystery
// scalar-expression error pointing at the wrong token.
inline bool isColourHead(const std::string& h) {
    static const char* kHeads[] = {
        "rgb",      "hsv",      "hsl",
        "rgbline",  "hsvline",  "hslline",     // dominant-wavelength emission (K3)
        "rgbillum", "hsvillum", "hslillum",    // Jakob-Hanika illuminant (K1)
        "rgbsmits", "hsvsmits", "hslsmits",    // Smits 1999 reflectance (K1)
        "rgbbox",   "hsvbox",   "hslbox",      // calibrated 3-box reflectance (K1)
        "rgbmeng",  "hsvmeng",  "hslmeng",     // Meng 2015 smoothest reflectance (K1)
    };
    for (const char* k : kHeads) if (h == k) return true;
    // `rgb:<name>` / `hsv:<name>` / `hsl:<name>` — a USER-DECLARED upsampler (K1), named
    // by an `upsample "<name>"` block. A colon rather than yet another glued suffix
    // because the built-in suffixes are a closed set the reader can memorise while a user
    // name is open-ended, and `:` is already this grammar's namespace marker everywhere
    // else (`spectrum:`, `metal:`, `glass:`, `preset:`, `tex:`, `grid:`).
    //
    // Only the SHAPE is checked here; whether the name resolves is evalSpectrum's job.
    // That split matters: this predicate also gates a record channel's inline-colour tag,
    // and a head accepted here but rejected there would report an unknown upsampler as a
    // mystery scalar-expression error pointing at the wrong token.
    return isCustomColourHead(h);
}

// NOTE: the measured-SPD CSV loader (`loadSpdCsv`) that used to live here now lives
// in spectral_library.h as `speclib::loadSpdCsv` — a single implementation shared by
// the FTSL `file:` expression (via loadSpdFile below) and the named-preset library
// resolvers (metal/reflectance/illuminant). See data/README.md for the file format.

// ---------------------------------------------------------------------------
// Parse tree
// ---------------------------------------------------------------------------
struct Block;

// One entry inside a `[ … ]` bracket group at a value site: either a bare token or a
// nested group. Kept as a RAW tree by the grammar reducer, which therefore never has to
// decide what the brackets MEAN — that is the loader's job (applyBracketGroup below),
// and keeping the decision in exactly one place is what let the shared grammar replace
// the hand-written parser without either side re-deriving the interpretation.
struct BrItem {
    bool                isGroup = false;
    std::string         word;      // when !isGroup
    std::vector<BrItem> items;     // when isGroup
};

// An inline N-D array literal at a value site — `[0 1](u)`, `[[0 1 2][3 4 5]](u,v)`.
// The NESTING is the shape (axis 0 outermost, C order — the same layout a `grid`
// element's `data { … }` uses), so a shape need never be spelled. `call` is the raw
// text of the trailing sample call INCLUDING its parens, and is empty when the array
// was written UNSATURATED — legal to author, an error to render, with the fix in the
// message. The loader desugars each of these into an anonymous grid + pattern.
struct ArrayLit {
    std::vector<BrItem> items;
    std::string         call;
    int                 line = 0;
};

struct Value {
    std::vector<std::string> words;    // scalar / vector / expression tokens
    std::shared_ptr<Block> block;      // nested brace block (table/film/coat/body/...)
    std::shared_ptr<ArrayLit> array;   // inline `[ … ](coords)` array literal, if any
};
// What does a `[ … ]` group at a value site MEAN?  There are two answers — a record
// channel's STOP SELECTOR (`REC.chan[2]`) and an inline N-D ARRAY LITERAL (`[0 1](u)`) —
// and this ONE function is where the question is answered.  Keeping the decision at the
// LOADER level, out of the front end entirely, is deliberate: the grammar only has to
// *collect* the group's raw shape, never interpret it, which is what made swapping the
// front end out for the shared grammar a pure parse-tree exercise.
//
//   1. a trailing sample call    -> array literal (the call names the coordinates)
//   2. otherwise nesting present -> array literal, UNSATURATED (an error at load time,
//                                   but a parse-level array all the same)
//   3. otherwise something foldable before the group -> the record stop selector; append
//      the words to that token (`REC.chan` + `[2]`), exactly as before.  "Foldable" is a
//      dotted word, or — inside the `= rhs [i]` record-override form, where a selector is
//      the only thing brackets can possibly mean — any preceding token at all.
//   4. otherwise nothing before the group and every item a number -> array literal,
//      unsaturated (`roughness [0 1]` — the author forgot the `(u)`)
//   5. otherwise -> drop it (a stray bracket group; unchanged legacy behaviour)
inline void applyBracketGroup(Value& v, std::vector<BrItem> items,
                              const std::string& call, int line,
                              bool overrideForm = false) {
    bool nested = false, allNum = !items.empty();
    for (const auto& it : items) {
        if (it.isGroup) { nested = true; allNum = false; }
        else if (!isNumberOrCommas(it.word)) allNum = false;
    }
    bool dotted = !v.words.empty() &&
                  (overrideForm || v.words.back().find('.') != std::string::npos);
    if (!call.empty() || nested || (v.words.empty() && allNum)) {
        v.array = std::make_shared<ArrayLit>();
        v.array->items = std::move(items);
        v.array->call  = call;
        v.array->line  = line;
    } else if (dotted) {
        std::string idx;
        for (const auto& it : items) idx += it.word;
        v.words.back() += "[" + idx + "]";
    }
}

// `used` records that some builder actually READ this statement. Nothing in the
// loader behaves differently because of it — it exists so that after a scene is
// built we can report the keys nobody looked at. An unknown key is otherwise
// silently ignored, which is the worst possible failure mode: a misspelt or
// drifted property (loom emitting `size` where ftrace wants `scale`, say) renders
// a *wrong image* rather than raising an error. It is `mutable` because reads go
// through `find(const Block&, ...)`, and "I was read" is not part of a block's
// logical value.
struct Stmt { std::string key; Value val; int line = 0; mutable bool used = false; };
struct Block {
    std::string type;                  // material / quad / film / table / ...
    std::string subtype;               // light "area" / "collimated"
    std::string name;                  // quoted name, if any
    std::vector<Stmt> stmts;           // newline-structured statements
    std::vector<std::string> words;    // flat token dump (for table/palette lists)
    // For type == "prefer": ordered alternative branches (`prefer { .. } else { .. }`).
    // Each branch is a list of ordinary top-level blocks; the loader picks the first
    // branch whose spliced scene is fully renderable in its chosen mode. Empty otherwise.
    std::vector<std::vector<Block>> branches;
    // The file this block was read from (0.330.0): the scene for its own blocks, the included
    // file for spliced ones. The groom tool writes a curve back to the file it came from.
    std::string file;
    // `file`'s directory, set with it (detail::tagSource): where the assets the block names are
    // looked for, after the scene's own directories (BlockDirScope).
    std::string dir;
};

}  // namespace ftsl  (temporarily closed so the GPDA front end can see
   //                  ftsl::Block/Stmt/Value at global scope)

// The ONE .ftsl front end: the shared grammar (tools/loom/loom/grammar/ftsl_scene.epeg,
// compiled to a GPDA graph) plus the reducer that turns its parse tree into the Block
// tree above.  Included here — after Block/Stmt/Value are defined — so the inline
// reducer can reference them; loadSource() below calls ftsl_gpda::parse().
// (Through 0.78 a hand-written recursive-descent Parser lived here too, kept behind
// `-legacy-parser` while the grammar proved itself; it was deleted in 0.79.0 after the
// corpus differ held at MATCH 2595/2595 across ten releases.)
#include "gpda/ftsl_frontend.hpp"
#include "framecache.h"   // a -serve shot's products kept from frame to frame (after Block)

namespace ftsl {

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
// Split "key=value" (named params for gaussian/shortpass). Returns false if no '='.
inline bool splitEq(const std::string& s, std::string& k, std::string& v) {
    auto p = s.find('=');
    if (p == std::string::npos) return false;
    k = s.substr(0, p); v = s.substr(p + 1);
    return true;
}

// Find the statement with a given key in a block; nullptr if absent.
inline const Stmt* find(const Block& b, const char* key) {
    for (const auto& s : b.stmts) if (s.key == key) { s.used = true; return &s; }
    return nullptr;
}
// The first statement with `key` that holds a block, or the first that holds a value: for a
// key that names both, like a camera's `lens <mm>` and `lens { ... }`, each read from its own
// kind whichever comes first (find would hand back whichever is written first, and the other
// would go unread).
inline const Stmt* findBlock(const Block& b, const char* key) {
    for (const auto& s : b.stmts) if (s.key == key && s.val.block) { s.used = true; return &s; }
    return nullptr;
}
inline const Stmt* findValue(const Block& b, const char* key) {
    for (const auto& s : b.stmts) if (s.key == key && !s.val.block) { s.used = true; return &s; }
    return nullptr;
}
// Mark every statement with `key` as read. `find` only reaches the first one, so
// the loops that gather a REPEATED key (`point`, `look_point`, `fwd_at`, a light's
// `spd` stops, …) call this to account for the rest.
inline void markUsed(const Block& b, const char* key) {
    for (const auto& s : b.stmts) if (s.key == key) s.used = true;
}
// Gather every substring listed under a REPEATED, comma-splittable key (currently
// `skip_material`). FTSL's statement splitter starts a NEW statement at the second
// bareword, so `skip_material a b` would silently keep only `a` (and warn about a
// stray key `b`). Both spellings that survive the splitter are therefore accepted and
// unioned: repeat the statement (`skip_material a` / `skip_material b`) or comma-join
// one token (`skip_material a,b`). Marks every match read, like markUsed.
inline std::vector<std::string> wordListOf(const Block& b, const char* key) {
    std::vector<std::string> out;
    for (const auto& s : b.stmts) {
        if (s.key != key) continue;
        s.used = true;
        for (const std::string& w : s.val.words) {
            size_t start = 0;
            for (;;) {
                size_t c = w.find(',', start);
                std::string piece = w.substr(start, (c == std::string::npos) ? c : c - start);
                if (!piece.empty()) out.push_back(piece);
                if (c == std::string::npos) break;
                start = c + 1;
            }
        }
    }
    return out;
}
// Mark a whole block read, for bodies whose content is consumed as the flat
// `words` dump rather than key/value statements (`data { … }`, `palette { … }`,
// a table's rows). Their "keys" are just the first token of each line, so
// per-key accounting is meaningless there.
inline void markAllUsed(const Block& b) {
    for (const auto& s : b.stmts) s.used = true;
}
// Gather every statement no builder read, recursing into nested `{ }` bodies.
// `where` names the enclosing block for the message ("material \"gold\"", then
// "material \"gold\" > coat"). When a statement itself is unread we report only
// it and do NOT descend — its whole body is unread by construction, and listing
// each child would bury the one line the author actually has to fix.
inline void collectUnusedKeys(const Block& b, const std::string& where,
                              std::vector<std::string>& out) {
    for (const auto& s : b.stmts) {
        if (!s.used) {
            out.push_back(where + ": unknown key '" + s.key + "'" +
                          (s.line > 0 ? " on line " + std::to_string(s.line) : ""));
            continue;
        }
        if (s.val.block) collectUnusedKeys(*s.val.block, where + " > " + s.key, out);
    }
}
// Human-readable label for a top-level block, used by the message above.
inline std::string blockLabel(const Block& b) {
    std::string s = b.type;
    if (!b.subtype.empty()) s += " " + b.subtype;
    if (!b.name.empty()) s += " \"" + b.name + "\"";
    return s;
}
// While a block is built, the assets it names are also looked for beside the file it came from
// (Block::dir, assetbytes::blockDirRef): an `include`d part in a directory of its own finds its own.
// Scoped to the top-level block; its children inherit it.
struct BlockDirScope {
    assetbytes::ScopedBlockDir s;
    explicit BlockDirScope(const Block& b) : s(b.dir) {}
};
inline std::string strOf(const Block& b, const char* key, const std::string& dflt = "") {
    const Stmt* s = find(b, key);
    return (s && !s->val.words.empty()) ? s->val.words[0] : dflt;
}
// A mesh or mesh_asset block's `import_metal mix|mean`: how its glTF's part-metal
// metallicRoughness maps are read -- 1 texel by texel, 0 by the map's mean, -1 (absent) as the
// `-import-metal` flag says (loadGltf's `metalMix`). `ext` is the mesh file's lower-case
// extension. The key without a value, any other value, the key on a non-glTF mesh, and the key
// beside `import_materials no` (which imports no material for it to act on) are errors: `err`
// says which, and -2 is returned.
inline int importMetalOf(const Block& b, const std::string& ext, const std::string& file,
                         std::string& err) {
    const Stmt* s = find(b, "import_metal");
    if (!s) return -1;
    const std::string v = s->val.words.empty() ? std::string() : s->val.words[0];
    if (v != "mix" && v != "mean") {
        err = "import_metal must be `mix` (honour the metalness map texel by texel) or `mean` "
              "(type the material by the map's mean), not `" + v + "`";
        return -2;
    }
    if (ext != ".gltf" && ext != ".glb") {
        err = "import_metal reads a glTF metallicRoughness map, and \"" + file + "\" is not a .gltf/.glb";
        return -2;
    }
    if (strOf(b, "import_materials") == "no") {
        err = "import_metal has nothing to act on beside `import_materials no`, which imports none of "
              "\"" + file + "\"'s materials";
        return -2;
    }
    return v == "mix" ? 1 : 0;
}

// Named film / sensor formats -> physical (width, height) in millimetres, landscape
// orientation. Lets a camera say `film { format full-frame }` instead of `size 36 24`,
// matching how photographers pick a body/back. The key is normalised (lower-cased with
// spaces / underscores / hyphens stripped) so "medium format", "medium-format" and
// "MediumFormat" all match. Returns false for an unknown name.
inline bool filmFormatMM(const std::string& raw, double& w, double& h) {
    std::string k;
    for (char c : raw) { if (c==' '||c=='_'||c=='-') continue; k += (char)std::tolower((unsigned char)c); }
    struct F { const char* k; double w, h; };
    static const F tbl[] = {
        // 35 mm still / cine
        {"35mm",36,24}, {"fullframe",36,24}, {"135",36,24}, {"ff",36,24},
        {"halfframe",24,18},
        {"super35",24.89,18.66}, {"s35",24.89,18.66}, {"academy",21.95,16.0},
        // digital crop sensors
        {"apsc",23.6,15.6}, {"apsh",28.7,19.0},
        {"microfourthirds",17.3,13.0}, {"mft",17.3,13.0}, {"m43",17.3,13.0}, {"fourthirds",17.3,13.0},
        {"1inch",13.2,8.8}, {"1in",13.2,8.8},
        // medium format
        {"mediumformat",56,41.5}, {"645",56,41.5}, {"6x45",56,41.5},
        {"6x6",56,56}, {"6x7",70,56}, {"6x9",84,56},
        {"digitalmediumformat",43.8,32.9}, {"gfx",43.8,32.9},
        // large / sheet film
        {"largeformat",127,101.6}, {"4x5",127,101.6}, {"5x4",127,101.6},
        {"8x10",254,203.2},
    };
    for (const auto& f : tbl) if (k == f.k) { w = f.w; h = f.h; return true; }
    return false;
}

// Map a projection/fisheye name to a CameraProjection enum (-1 if unknown). Name
// matching is case/space/hyphen/underscore-insensitive.
inline int projectionFromName(const std::string& raw) {
    std::string k;
    for (char c : raw) { if (c==' '||c=='_'||c=='-') continue; k += (char)std::tolower((unsigned char)c); }
    if (k=="rectilinear" || k=="perspective" || k=="normal" || k=="pinhole") return CAM_RECTILINEAR;
    if (k=="equidistant" || k=="fisheye")                                     return CAM_EQUIDISTANT;
    if (k=="equisolid"   || k=="equalarea"  || k=="equisolidangle")           return CAM_EQUISOLID;
    if (k=="stereographic")                                                   return CAM_STEREOGRAPHIC;
    if (k=="orthographic"|| k=="ortho")                                       return CAM_ORTHOGRAPHIC;
    return -1;
}

// Catmull-Rom spline through control points (an INTERPOLATING spline: the curve
// passes through every control point). `g` is the global parameter in [0, nSeg],
// where nSeg = closed ? n : n-1; segment = floor(g) and the local t is its
// fraction. Segment `seg` blends points [seg-1, seg, seg+1, seg+2]; an open curve
// clamps the out-of-range neighbours (so the end tangents point straight down the
// last edge), a closed curve wraps them modulo n. Used by `camera_curve`.
//
// `alpha` selects the knot parameterization: 0 = UNIFORM (the classic form, tangent
// (P2-P0)/2 -- fast but OVERSHOOTS and can cusp/loop when control points are unevenly
// spaced), 0.5 = CENTRIPETAL (knots spaced by chord^0.5; provably no cusps or
// self-intersections, stays tight to the points -- the fix for a jerky flight through
// unevenly-spaced waypoints), 1 = CHORDAL (chord^1). alpha=0 is bit-identical to the
// original so existing scenes are unchanged.
inline Vec3 catmullRomAt(const std::vector<Vec3>& p, bool closed, double g, double alpha = 0.0) {
    int n = (int)p.size();
    if (n == 1) return p[0];
    int nSeg = closed ? n : n - 1;
    if (g < 0) g = 0;
    if (g > nSeg) g = nSeg;
    int seg = (int)std::floor(g);
    if (seg >= nSeg) seg = nSeg - 1;
    double t = g - seg;
    auto idx = [&](int i) -> const Vec3& {
        if (closed) { i = ((i % n) + n) % n; return p[(size_t)i]; }
        if (i < 0) i = 0;
        if (i > n - 1) i = n - 1;
        return p[(size_t)i];
    };
    const Vec3& P0 = idx(seg - 1);
    const Vec3& P1 = idx(seg);
    const Vec3& P2 = idx(seg + 1);
    const Vec3& P3 = idx(seg + 2);
    if (alpha <= 0.0) {
        double t2 = t * t, t3 = t2 * t;
        return (P1 * 2.0
              + (P2 - P0) * t
              + (P0 * 2.0 - P1 * 5.0 + P2 * 4.0 - P3) * t2
              + (P1 * 3.0 - P0 - P2 * 3.0 + P3) * t3) * 0.5;
    }
    // Non-uniform Catmull-Rom via the Barry-Goldman recursion. Knots advance by
    // chord^alpha; a small floor keeps duplicated endpoints (open-curve clamping) and
    // coincident control points from dividing by zero.
    auto knot = [&](double ti, const Vec3& a, const Vec3& b) {
        return ti + std::pow(std::max(length(b - a), 1e-9), alpha);
    };
    double k0 = 0.0;
    double k1 = knot(k0, P0, P1);
    double k2 = knot(k1, P1, P2);
    double k3 = knot(k2, P2, P3);
    double tt = k1 + t * (k2 - k1);                 // evaluation param within [k1,k2]
    auto lerp = [](const Vec3& a, const Vec3& b, double u) { return a * (1.0 - u) + b * u; };
    Vec3 A1 = lerp(P0, P1, (tt - k0) / (k1 - k0));
    Vec3 A2 = lerp(P1, P2, (tt - k1) / (k2 - k1));
    Vec3 A3 = lerp(P2, P3, (tt - k2) / (k3 - k2));
    Vec3 B1 = lerp(A1, A2, (tt - k0) / (k2 - k0));
    Vec3 B2 = lerp(A2, A3, (tt - k1) / (k3 - k1));
    return lerp(B1, B2, (tt - k1) / (k2 - k1));
}

// ---------------------------------------------------------------------------
// Curves of curves (0.326.0) -- the pieces shared by `curve` nodes at every level
// ---------------------------------------------------------------------------
// One flattened strand: world-space control points (metres) and a radius per point.
struct CurveStrand { std::vector<Vec3> pts; std::vector<double> radii; };

// `spline uniform|centripetal|chordal|<alpha>` -- the same key `camera_curve` takes.
// Returns false (with `why`) on a malformed value; absent => alpha 0 (uniform, the
// bit-identical default).
inline bool parseSplineAlpha(const Block& b, double& alpha, std::string& why) {
    alpha = 0.0;
    const Stmt* sp = find(b, "spline");
    if (!sp) return true;
    if (sp->val.words.empty()) { why = "spline needs: uniform|centripetal|chordal|<alpha>"; return false; }
    const std::string& v = sp->val.words[0];
    if      (v == "uniform")     alpha = 0.0;
    else if (v == "centripetal") alpha = 0.5;
    else if (v == "chordal")     alpha = 1.0;
    else if (isNumber(v))        alpha = std::atof(v.c_str());
    else { why = "spline: unknown value '" + v + "' (uniform|centripetal|chordal|<alpha>)"; return false; }
    if (alpha < 0.0) alpha = 0.0;
    return true;
}

// Where along a Catmull-Rom through `pts` do N instances sit? `camera_curve`'s rule,
// factored out: walk the spline densely for pure ARC LENGTH, integrate `rho` against
// normalised arc length s/Smax, and invert the cumulative count so instances are
// evenly spaced in "count" -- which is uniform arc length for a flat rho and a
// density-driven spacing otherwise. `n <= 0` lets rho decide the count (its integral,
// rounded). Returns the GLOBAL spline parameters g in [0, nSeg]; an open path spans
// both ends (i/(N-1)), a closed one i/N so the last instance is not the first again.
inline std::vector<double> splineArcParams(const std::vector<Vec3>& pts, bool closed, double alpha,
                                           int n, const std::function<double(double)>& rho) {
    std::vector<double> out;
    const int np = (int)pts.size();
    if (np == 0) return out;
    if (np == 1) { out.assign((size_t)std::max(n, 1), 0.0); return out; }
    const int nSeg = closed ? np : np - 1;
    const int M = std::max(64, 64 * nSeg);
    std::vector<double> sampG((size_t)M + 1), sampS((size_t)M + 1), sampC((size_t)M + 1);
    Vec3 prev = catmullRomAt(pts, closed, 0.0, alpha);
    sampG[0] = 0.0; sampS[0] = 0.0; sampC[0] = 0.0;
    for (int k = 1; k <= M; ++k) {
        const double g = nSeg * (double)k / M;
        const Vec3 cur = catmullRomAt(pts, closed, g, alpha);
        sampG[(size_t)k] = g;
        sampS[(size_t)k] = sampS[(size_t)k - 1] + length(cur - prev);
        prev = cur;
    }
    const double invS = (sampS[(size_t)M] > 1e-12) ? 1.0 / sampS[(size_t)M] : 0.0;
    for (int k = 1; k <= M; ++k) {
        const double r = rho ? rho(sampS[(size_t)k] * invS) : 1.0;
        sampC[(size_t)k] = sampC[(size_t)k - 1] + std::max(r, 0.0) * (sampS[(size_t)k] - sampS[(size_t)k - 1]);
    }
    const double Cmax = sampC[(size_t)M];
    if (n <= 0) n = std::max(1, (int)std::llround(Cmax));
    auto invert = [&](double target) -> double {
        if (target <= 0.0) return 0.0;
        if (target >= Cmax) return (double)nSeg;
        int lo = 0, hi = M;
        while (lo + 1 < hi) { const int mid = (lo + hi) / 2; (sampC[(size_t)mid] <= target ? lo : hi) = mid; }
        const double c0 = sampC[(size_t)lo], c1 = sampC[(size_t)lo + 1];
        const double f = (c1 > c0) ? (target - c0) / (c1 - c0) : 0.0;
        return sampG[(size_t)lo] + (sampG[(size_t)lo + 1] - sampG[(size_t)lo]) * f;
    };
    out.reserve((size_t)n);
    for (int i = 0; i < n; ++i) {
        const double f = closed ? (double)i / (double)n
                                : (n > 1 ? (double)i / (double)(n - 1) : 0.0);
        out.push_back(invert(f * Cmax));
    }
    return out;
}

// Resample a strand to K points at uniform arc length along its (open) Catmull-Rom, radii
// interpolated linearly in the spline parameter. The two ends are copied exactly, so a
// resampled guide still starts where it was rooted and ends where its tip was.
inline CurveStrand resampleStrandCR(const CurveStrand& s, int K, double alpha) {
    CurveStrand o;
    const int n = (int)s.pts.size();
    if (n == 0 || K <= 0) return o;
    if (n == 1 || K == 1) { o.pts.assign((size_t)K, s.pts[0]); o.radii.assign((size_t)K, s.radii[0]); return o; }
    if (n == K) return s;
    const std::vector<double> g = splineArcParams(s.pts, false, alpha, K, nullptr);
    o.pts.reserve((size_t)K); o.radii.reserve((size_t)K);
    for (int i = 0; i < K; ++i) {
        if (i == 0)          { o.pts.push_back(s.pts.front()); o.radii.push_back(s.radii.front()); continue; }
        if (i == K - 1)      { o.pts.push_back(s.pts.back());  o.radii.push_back(s.radii.back());  continue; }
        const double gg = g[(size_t)i];
        int seg = (int)std::floor(gg); if (seg > n - 2) seg = n - 2; if (seg < 0) seg = 0;
        const double u = std::min(std::max(gg - seg, 0.0), 1.0);
        o.pts.push_back(catmullRomAt(s.pts, false, gg, alpha));
        o.radii.push_back(s.radii[(size_t)seg] * (1.0 - u) + s.radii[(size_t)seg + 1] * u);
    }
    return o;
}

// Keep `mesh { shape_only yes }` triangles in the scene instead of stripping them before the
// BVH. Off for every render (a shape-only mesh is invisible by definition); the groom tool
// turns it on, because the scalp it roots hair on is exactly such a mesh and the tool has to
// draw it and pick on it. Process-wide like the other loader switches.
inline bool& keepShapeOnlyRef() { static bool k = false; return k; }

// Record the scene's mesh SECTIONS for a tool (Loaded::toolSections): the name a glTF file gives
// each part's material, where its triangles are, and the parts `skip_material` drops -- kept as
// reference geometry OUTSIDE the scene. Off for every render; the groom tool turns it on so its
// Sections panel can make any part see-through, and show the part a scene skips (Alice2's
// sculpted hair) as the shape to groom inside.
inline bool& keepSectionsRef() { static bool k = false; return k; }

// Rotate vector `v` about `axis` by `ang` radians (Rodrigues' rotation formula).
// `axis` is normalized internally; a zero-length axis returns `v` unchanged. Used
// by `camera_curve` to apply a per-frame `roll` (bank about the view direction).
inline Vec3 rotateAboutAxis(const Vec3& v, const Vec3& axis, double ang) {
    double al = length(axis);
    if (al < 1e-12) return v;
    Vec3 k = axis * (1.0 / al);
    double c = std::cos(ang), s = std::sin(ang);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

// A piecewise-linear animation track over a normalized timeline t in [0,1]: a sorted
// list of `{t, value}` keyframes with flat clamping outside the first/last key. Used
// by `camera_curve` to animate scalar camera properties (roll, fov, zoom, f-stop,
// focus) frame-by-frame, mirroring how `density_at` keyframes camera speed.
struct ScalarTrack {
    struct Key { double t, v; };
    std::vector<Key> keys;
    bool active() const { return !keys.empty(); }
    void sort() { std::sort(keys.begin(), keys.end(),
                            [](const Key& a, const Key& b){ return a.t < b.t; }); }
    double sample(double t, double fallback) const {
        if (keys.empty()) return fallback;
        if (t <= keys.front().t) return keys.front().v;
        if (t >= keys.back().t)  return keys.back().v;
        for (size_t j = 0; j + 1 < keys.size(); ++j)
            if (t >= keys[j].t && t <= keys[j + 1].t) {
                double sp = keys[j + 1].t - keys[j].t;
                double f = (sp > 1e-12) ? (t - keys[j].t) / sp : 0.0;
                return keys[j].v + (keys[j + 1].v - keys[j].v) * f;
            }
        return keys.back().v;
    }
    // Same keys, SMOOTHSTEP between them instead of linear. For a track that drives an
    // orientation blend this is the difference between a pan that eases in and out and one
    // whose angular velocity jumps at every key: the blend's rate is the track's slope, and
    // a piecewise-linear track has a step in its slope at each key, i.e. a visible jerk.
    double sampleSmooth(double t, double fallback) const {
        if (keys.empty()) return fallback;
        if (t <= keys.front().t) return keys.front().v;
        if (t >= keys.back().t)  return keys.back().v;
        for (size_t j = 0; j + 1 < keys.size(); ++j)
            if (t >= keys[j].t && t <= keys[j + 1].t) {
                double sp = keys[j + 1].t - keys[j].t;
                double f = (sp > 1e-12) ? (t - keys[j].t) / sp : 0.0;
                f = f * f * (3.0 - 2.0 * f);
                return keys[j].v + (keys[j + 1].v - keys[j].v) * f;
            }
        return keys.back().v;
    }
};

// A piecewise-linear 3-vector animation track over t in [0,1] (the Vec3 analogue of
// ScalarTrack), flat-clamped at the ends. Used by `camera_curve`'s orientation axes
// (`fwd_at`/`up_at`): a per-keyframe forward direction or up vector, interpolated
// component-wise (the caller normalizes / re-orthogonalizes the result).
struct Vec3Track {
    struct Key { double t; Vec3 v; };
    std::vector<Key> keys;
    bool active() const { return !keys.empty(); }
    void sort() { std::sort(keys.begin(), keys.end(),
                            [](const Key& a, const Key& b){ return a.t < b.t; }); }
    Vec3 sample(double t) const {
        if (keys.empty()) return Vec3{0, 0, 0};
        if (t <= keys.front().t) return keys.front().v;
        if (t >= keys.back().t)  return keys.back().v;
        for (size_t j = 0; j + 1 < keys.size(); ++j)
            if (t >= keys[j].t && t <= keys[j + 1].t) {
                double sp = keys[j + 1].t - keys[j].t;
                double f = (sp > 1e-12) ? (t - keys[j].t) / sp : 0.0;
                return keys[j].v * (1.0 - f) + keys[j + 1].v * f;
            }
        return keys.back().v;
    }
};

// AIM-POINT SPLINE. A `camera_curve` moves its eye along a Catmull-Rom spline, so the
// motion is smooth by construction; until 0.308.0 its VIEW direction had no equivalent --
// the tangent (constant along a straight leg, swinging at each corner), a fixed point, a
// second `look_point` spline sampled uniformly over the whole flight, or `fwd_at`
// direction keys that interpolate linearly and HOLD outside their range. None of those can
// say "look at the cloud through the turn, then ease back to the path", and on a circuit
// built from straight legs the tangent look reads as rotate-stop-rotate.
//
// This is the missing piece: `aim_at <t> <x y z>` keys are control points of a Catmull-Rom
// spline in WORLD SPACE over the frame timeline, and the camera looks at that moving point
// blended (below) against whatever the default look is. The spline is knotted on the keys'
// own t values (Barry-Goldman with those knots) rather than on their index, so it is C1 in
// TIME however unevenly the keys are spaced -- the index-parameterised form would put a
// velocity jump at every key whose neighbours differ in spacing. Held at the end points
// outside the keyed range.
inline Vec3 aimSplineAt(const Vec3Track& tk, double t) {
    const auto& k = tk.keys;
    const int n = (int)k.size();
    if (n == 0) return Vec3{0, 0, 0};
    if (n == 1 || t <= k.front().t) return k.front().v;
    if (t >= k.back().t) return k.back().v;
    int j = 0;
    while (j + 1 < n - 1 && t > k[j + 1].t) ++j;          // segment [j, j+1]
    auto P = [&](int i) { return k[std::max(0, std::min(n - 1, i))].v; };
    // Knots are the keys' own times; the phantom knots past either end are extrapolated
    // linearly so the end segments have the same shape they would with a mirrored key.
    const double t0 = (j == 0) ? 2.0 * k[0].t - k[1].t : k[j - 1].t;
    const double t1 = k[j].t, t2 = k[j + 1].t;
    const double t3 = (j + 2 <= n - 1) ? k[j + 2].t : 2.0 * k[n - 1].t - k[n - 2].t;
    const Vec3 P0 = P(j - 1), P1 = P(j), P2 = P(j + 1), P3 = P(j + 2);
    auto lerp = [](const Vec3& a, const Vec3& b, double u) { return a * (1.0 - u) + b * u; };
    auto safe = [](double d) { return std::abs(d) > 1e-12 ? d : 1e-12; };
    const Vec3 A1 = lerp(P0, P1, (t - t0) / safe(t1 - t0));
    const Vec3 A2 = lerp(P1, P2, (t - t1) / safe(t2 - t1));
    const Vec3 A3 = lerp(P2, P3, (t - t2) / safe(t3 - t2));
    const Vec3 B1 = lerp(A1, A2, (t - t0) / safe(t2 - t0));
    const Vec3 B2 = lerp(A2, A3, (t - t1) / safe(t3 - t1));
    return lerp(B1, B2, (t - t1) / safe(t2 - t1));
}

// Blend two unit directions along the great circle between them, so a weight that moves
// at a constant rate turns the view at a constant angular rate.
inline Vec3 slerpDir(const Vec3& a, const Vec3& b, double w) {
    const double d = std::max(-1.0, std::min(1.0, dot(a, b)));
    const double th = std::acos(d);
    if (th < 1e-6 || th > 3.141592653589793 - 1e-6) return normalize(a * (1.0 - w) + b * w);
    const double s = std::sin(th);
    return a * (std::sin((1.0 - w) * th) / s) + b * (std::sin(w * th) / s);
}

// ---------------------------------------------------------------------------
// Loader
// ---------------------------------------------------------------------------
// One authored camera. The Camera itself is built in main at the final resolution,
// so a CLI -r override stays consistent with the output film size. `res` is the
// camera's own film resolution (-1 = inherit the global/CLI res); `mode` is the
// per-camera measurement model (0 = inherit the global/CLI mode).
struct CamSpec {
    std::string name;
    Vec3   eye{0, 1, 3}, look{0, 1, 0}, up{0, 1, 0};
    double fov = 40.0, aperture = 0.02, focus = 0.0;
    char   mode = 0;             // 0 = not specified -> inherit global
    int    res  = -1;            // film WIDTH  in px (-1 = inherit global/CLI res)
    int    resY = -1;            // film HEIGHT in px (-1 = square: follow res)
    // Playback frame rate for a flyby (camera_path/orbit/curve). Purely an animation
    // *hint* consumed by the video-assembly tooling (showcase_flyby.py -> ffmpeg): it
    // does not affect how any still frame is rendered. 0 = not specified -> inherit the
    // scene-level `fps` default, else the tool's own default. Meaningless for a still.
    double fps = 0.0;

    // Lens projection (0 = rectilinear; see CameraProjection) and an optional zoom
    // multiplier on the focal length (1 = none; 2 = 2x tele, i.e. half the fov).
    int    projection = CAM_RECTILINEAR;
    double zoom = 1.0;

    // Physical film + photographic exposure (Phase 3a). filmW/H are the physical
    // sensor dimensions in millimetres (0 = unspecified -> 36x24 "full frame"
    // default is assumed only where a physical size is actually needed, e.g. to
    // turn an f-number into an aperture radius). `focal` is the derived focal
    // length in metres (internal units), from filmH + fov_y.
    double filmW_mm = 0.0, filmH_mm = 0.0, focal = 0.0;
    // Physical-optics camera (filled when `lens <mm>` or `fstop` is authored): the
    // film sits at the image distance and the thin lens has the real focal length,
    // so the f-number produces true depth of field in the catch modes (A/C). Both 0
    // => legacy camera (unit film distance, lens synthesised from `focus` by setFocus).
    double filmDist_m = 0.0, lensF_m = 0.0;
    // The f-number the optics were derived from (0: none, `aperture` is the authored radius).
    double fstop = 0.0;
    // The controls of the thin lens above, for a pose that re-derives it at another fov
    // (CameraPose::lens).
    ThinLens thinLens() const {
        ThinLens t;
        t.physical = filmDist_m > 0.0;
        t.fstop = fstop;
        t.aperture = aperture;
        t.focus = focus;
        t.filmHmm = filmH_mm > 0.0 ? filmH_mm : 24.0;
        return t;
    }
    // Photographic exposure controls. The film's radiometric scale is not absolute,
    // so images are always auto-exposed (99th-percentile anchor); these act as an
    // exposure *compensation* on top of that anchor:
    //   comp = exposure * (iso/100) * shutter    (each factor defaults to 1)
    // e.g. ISO 200 -> comp 2.0 -> one stop brighter than ISO 100. True absolute EV
    // needs absolute light power (a separate deferred feature). `exposure <= 0` here
    // means "not authored". Aperture is deliberately NOT folded into comp: in the
    // physical catch modes (A/C) a smaller aperture already darkens the image by
    // passing fewer photons, and in the splat mode (B) the aperture is virtual, so
    // an extra f-number term would double-count / be an artifact. See docs §8.1.
    double iso = 0.0, shutter = 0.0, exposure = 0.0;
    // Resolved exposure compensation (<= 0 => neutral auto-expose). Filled at load.
    double exposureMul = 0.0;
    // The tone map's highlight knee, `film { shoulder <k|off> }` (color.h toneShoulder): 0 = not
    // authored (the render's default, or `-shoulder`), 1 = `off`, else the knee in (0, 1).
    double shoulder = 0.0;
    // Motion blur (ROADMAP 11): the span of the frame, in frames relative to its own instant,
    // that the shutter is open over; each path draws its time from it. open == close (the
    // default, both 0) is no blur: the frame's instant. Unrelated to `film { shutter }`, which
    // stays an exposure factor.
    double shutterOpen = 0.0, shutterClose = 0.0;
    // The camera's own motion (ROADMAP 11): a still camera's `motion { key { ... } }`, or, for a
    // frame of a camera path with a shutter, the path's poses about the frame (keyPathFrames).
    // Null when the camera stands still; eye/look/up/fov above are its pose at the instant.
    std::shared_ptr<const CameraMotion> motion;
    // Its pose a frame before and a frame after, for motion vectors (Camera::frameNeighbours).
    std::shared_ptr<const std::array<CameraPose, 2>> frameNeighbours;

    // Exposure-lock across a `camera_path` (Phase 3a intermediate win): frames of a
    // path that authored `exposure_lock` share ONE auto-exposure anchor, so a dolly/
    // zoom doesn't flicker as scene brightness shifts. `pathGroup` (>=0) identifies the
    // owning path (all its frames share the value); -1 for a standalone `camera`.
    // `exposureLock` is set on every frame of a locked path. A CLI `-exposure-lock` can
    // additionally force a single shared anchor across *all* rendered cameras.
    //
    // Which frame's exposure the whole group locks to is chosen by the lock *selector*
    // (authored as an argument to `exposure_lock`; every frame of the path carries the
    // same resolved selector):
    //   EXPLOCK_AVERAGE `exposure_lock`            -> mean anchor over all frames (DEFAULT)
    //   EXPLOCK_FIRST   `exposure_lock first`      -> the path's first frame (expose for it)
    //   EXPLOCK_INDEX   `exposure_lock index N`    -> frame N (0-based; N<0 counts from end)
    //   EXPLOCK_NEAR    `exposure_lock near X Y Z` -> the frame whose eye is nearest (X,Y,Z)
    //   EXPLOCK_CAMERA  `exposure_lock <name>`     -> a separately-defined camera "<name>"
    enum { EXPLOCK_FIRST = 0, EXPLOCK_INDEX, EXPLOCK_NEAR, EXPLOCK_CAMERA, EXPLOCK_AVERAGE };
    int  pathGroup   = -1;
    // The path's base name WITHOUT the frame number ("fly" for frames "fly000".."fly599");
    // empty for a standalone `camera`. Rendering several frames of one path writes them into
    // a subdirectory built from this, so a 600-frame flyby cannot spray siblings of a still.
    std::string pathBase;
    bool exposureLock = false;
    int  expLockSel   = EXPLOCK_FIRST;   // which frame the group meters from (enum above)
    int  expLockIndex = 0;               // EXPLOCK_INDEX: frame index (may be negative)
    Vec3 expLockPoint{0, 0, 0};          // EXPLOCK_NEAR: metering viewpoint
    std::string expLockCam;              // EXPLOCK_CAMERA: name of the metering camera

    // Physical multi-element lens (the "mesh-lens" camera), built from a `lens { ... }`
    // block. When set, main renders this camera through the backward realistic-camera
    // path (mode R), tracing rays through the real glass interfaces. Null => the
    // analytic pinhole/thin-lens camera above.
    std::shared_ptr<LensSystem> lens;
};

// Round-trip record of an authored `camera_curve`'s CONTROL POINTS (not the expanded
// per-frame cameras), captured at load so the interactive editor (-explore / -fly) can
// seed itself from an existing curve and edit it in place. Positions are in internal
// units (metres), matching everything the viewer works with.
struct AuthoredCurve {
    std::string         name;
    std::vector<Vec3>   eyes;      // `point` control points, in file order
    std::vector<Vec3>   fwds;      // per-point unit look direction (from look curve / look_at / tangent)
    std::vector<double> density;   // per-point rho (internal units); empty => uniform speed
    Vec3   up{0, 1, 0};
    double fov = 40.0;             // fov_y in degrees
    char   mode = 0;               // 0 = inherit
    bool   closed = false;
};

// Optional per-phase cost of a scene load, for callers that re-load repeatedly (the
// loom viewer re-derives and re-loads a whole .ftsl EVERY played frame, where this is
// one of the two dominant terms). Off by default: pass nullptr and nothing is timed.
//
// The phases scale with different things, which is the point of separating them --
// `parse` with source TEXT size, `assets` with the mesh files on disk and their
// triangle counts, `build` with scene complexity. Ranking them by intuition has been
// wrong repeatedly in this project; measure instead.
struct LoadTiming {
    double msParse  = 0.0;  // source text -> Block tree (ftsl_gpda::parse)
    double msBuild  = 0.0;  // Block tree -> Scene, INCLUDING msAssets and msAccel below
    double msAssets = 0.0;  // of msBuild: mesh files read+parsed from disk (obj/gltf/fbx)
    double msAccel  = 0.0;  // of msBuild: Scene::build, the load's every build of it
    double msTexture = 0.0; // of msAssets: decoding images referenced by imported materials
    // msAccel's parts: Scene::buildTimes summed over the load's builds (the instanced assets' BLASes, the world
    // BVH, the primitives' near data, the whole).
    Scene::BuildTimes sceneBuild;
    // Parts of the build outside msAssets and msAccel: fur grown (the deferred fur sweep), `texture`
    // blocks (file decode, spectral fit, stochastic planes), the deferred bakes (sdf fields, media),
    // and the settle.
    double msFur = 0.0, msTexBlocks = 0.0, msBakes = 0.0, msSettle = 0.0;
};

namespace detail {
// Accumulate per-phase cost for the build currently in progress. thread_local so a
// parallel loader cannot cross-contaminate; both reset at the top of each loadSource.
inline thread_local double g_assetMs = 0.0;
inline thread_local double g_accelMs = 0.0;
inline thread_local double g_furMs = 0.0, g_texBlockMs = 0.0, g_bakeMs = 0.0, g_settleMs = 0.0;
inline thread_local Scene::BuildTimes g_buildMs;   // Scene::buildTimes summed over the load's builds

// Adds its lifetime to a chosen accumulator. Wraps the mesh-file loader calls and the
// BVH builds, so each phase is measured where the work actually happens rather than
// estimated by subtraction -- a two-point subtraction fit is exactly how this project
// previously "measured" a 274 ms scene re-upload that turned out to be 4 ms.
struct PhaseTimer {
    double* sink;
    std::chrono::steady_clock::time_point t0;
    explicit PhaseTimer(double* d) : sink(d), t0(std::chrono::steady_clock::now()) {}
    ~PhaseTimer() {
        *sink += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0).count();
    }
};
struct AssetTimer : PhaseTimer { AssetTimer() : PhaseTimer(&g_assetMs) {} };
struct AccelTimer : PhaseTimer { AccelTimer() : PhaseTimer(&g_accelMs) {} };
}

struct Loaded {
    Scene scene;
    // All authored cameras, in file order. Phase 3a: any number of `camera` blocks
    // accumulate; main renders the CLI-selected one, or all of them.
    std::vector<CamSpec> cameras;
    // Control points of every authored `camera_curve` (for the in-viewer editor's
    // round-trip load; see AuthoredCurve). Empty for scenes with no curve.
    std::vector<AuthoredCurve> authoredCurves;
    // The authored `curve` blocks as the GROOM TOOL sees them (0.329.0): every NAMED node at
    // every level -- 0 a strand, 1 a curve of strands, 2 a curve of those, ... -- with its
    // children's names, its placement parameters, and its strands in WORLD space. Recorded
    // whether or not the curve renders: a material-less definition is level information too.
    struct HairCurveInfo {
        std::string              name;
        int                      level = 0;
        std::vector<std::string> children;      // named children, in order (inline unnamed ones are not listed)
        int                      count = 0;     // `count` if given
        bool                     density = false, closed = false;
        double                   alpha = 0.0;   // `spline`
        bool                     rendered = false;
        std::vector<CurveStrand> strands;       // world space, transform applied once
        // The node's PATH runs through these: one root per child (its first strand's first
        // point), the points `count` / density place instances along. World space. Empty
        // for a strand (a node with only `point`s).
        std::vector<Vec3>        childRoots;
        // Authored -> world: the enclosing group's transform, applied once. The groom tool
        // maps a pick on the surface back through its inverse to author in the file's frame.
        Affine                   xf;
    };
    std::vector<HairCurveInfo> hairCurves;
    // What each `fur` block made, so a tool can show / hide a groom's strands as a unit.
    struct FurInfo {
        std::string              name, on;
        std::vector<std::string> guides;
        long long                strands = 0;
        int                      firstCurve = 0;   // index into Scene::curves
        double                   radius = 0.0;
    };
    std::vector<FurInfo> furInfos;
    // The scene's mesh SECTIONS, for a tool; filled only under keepSectionsRef(). One per glTF
    // primitive of a mesh block (several may share a material name), including the ones
    // `skip_material` dropped, whose triangles are here in `ref` and NOT in the scene. Meshes of
    // other formats add none: to a tool each is one section, its whole Scene::meshGroups range.
    struct ToolSection {
        std::string      mesh;            // the mesh block's name ("" if unnamed)
        int              group = -1;      // its Scene::meshGroups index; -1 if it added no triangles
        std::string      material;        // the glTF material's name ("root.4")
        int              matId = -1;
        size_t           triStart = 0, triCount = 0;   // in Scene::tris (0 count when skipped)
        bool             skipped = false; // dropped by `skip_material`: reference only, never rendered
        std::vector<Tri> ref;             // a skipped part's triangles, world space
    };
    std::vector<ToolSection> toolSections;
    // Mirror of the FIRST camera (kept so the pre-Phase-3a single-camera code paths
    // and defaults keep working unchanged).
    bool hasCamera = false;
    Vec3 camEye{0, 1, 3}, camLook{0, 1, 0}, camUp{0, 1, 0};
    double camFov = 40.0, camAperture = 0.02, camFocus = 0.0;
    char mode = 'B';
    char renderMode = 0;         // a `render { mode }` block's mode (0 = none). `mode` above
                                 //   holds it too, but the first camera's `mode` overwrites
                                 //   that slot, so this is the only reliable record of it.
    char defaultMode = 0;        // scene { default_mode X }: fallback mode for cameras that
                                 //   don't author their own `mode` (0 = not specified). Unlike
                                 //   `mode` above (which trails the last camera/render block),
                                 //   this is a stable, camera-immune default.
    // `mode W` is not a transport mode of its own: it is mode R plus the deterministic
    // Whitted estimators (backward.h `whitted`). Normalise it to 'R' AT PARSE TIME and
    // raise this flag, so nothing downstream ever has to know about a 'W' — the letter
    // reaching the render dispatch used to fall through to the forward default and
    // silently produce a black image. main.cpp ORs this into g_whitted. It is a
    // whole-run switch (like -heroc), so one camera authoring `mode W` turns it on for
    // the run; mixing W and R cameras in one file is not meaningful.
    bool whitted = false;
    double defaultFps = 0.0;     // scene { fps N }: default flyby playback fps (0 = not specified)
    long long photons = -1;      // -1 = not specified (CLI default wins)
    int res = -1;                // -1 = not specified
    // render { max_bounce N }: path depth the SCENE needs, -1 = not specified. This is a
    // property of the geometry, not of the operator's taste, so a scene that needs it must
    // be able to say so: mode D defaults to 8 path edges, and a thin-walled glass shell
    // with another tube inside it (the gallery's Klein bottle) presents ~8 dielectric
    // interfaces on one line of sight, so at the default the innermost tube renders as a
    // solid BLACK plug — truncated paths, not a material bug. A CLI `-max-bounce` still wins.
    int maxBounce = -1;
    // render { mode_spp D=<x> J=<y> } (0.386.0): per-mode sample multipliers for per-object render
    // modes; <= 0 = not specified. A CLI `-mode-spp` still wins.
    double modeSppD = -1.0, modeSppJ = -1.0;
    // render { jsurf_radius <len> } (0.386.0): mode J's starting surface-merge radius, when the scene
    // knows the default (-pmradiusfrac of the scene radius) is wrong for it; <= 0 = not specified.
    double jsurfRadius = -1.0;
    // render { jbeams off|auto|<N> } (0.435.1): mode J's beam map, when the scene knows it wants
    // other than the fixed default (gallery_rain's dense rain wants `auto`, the knee-sized map its
    // flyby is tuned with); empty = not specified. The command line's -jbeams or -nobeams still
    // win; -beamk, -beamcount and -n, which pick `auto` only where nothing else does, do not.
    std::optional<JBeamsChoice> jbeams;
    std::string device;          // empty = not specified
    std::string out;             // empty = not specified
    // Keys no builder read (see collectUnusedKeys). Carried on Loaded rather than
    // printed inside build() because `prefer { } else { }` builds several candidate
    // scenes and discards all but one — only the accepted candidate's warnings are
    // the author's problem.
    std::vector<std::string> unknownKeys;

    // Last chance to alter the geometry before the acceleration structure is built over it.
    // Called (if set) immediately before `scene.build()`, with the fully parsed Loaded — so
    // the callback can see every camera and mode the file authored, which is the information
    // needed to decide whether a cheaper representation is admissible.
    //
    // Exists for exactly one client: `-fur-volume`, which summarises a coat into a density
    // grid + ODF table and then has no further use for the millions of CurveSegs it was
    // derived from. Deleting them AFTER the load would return the memory but not save the
    // peak, because the peak IS the BVH build over those fibers (see Scene::dropHairCurves).
    // A hook here is the only point at which the summary exists and the tree does not.
    //
    // Not serialised, not part of the scene: set it on the Loaded you pass to load().
    std::function<void(Loaded&)> beforeBvh;

    // Light a scene that has NO light with the mesh quick-view's photo studio (`light env {
    // kind studio }`) instead of failing the load (0.369.0). main.cpp sets it for PREVIEW runs
    // only -- the bare `ftrace scene.ftsl` viewer and the -raster / -explore family -- so a
    // fragment written to be `include`d (a groom, a prop: no light, usually no camera) opens
    // in the viewer the way `ftrace model.glb` does. A light-transport render still refuses a
    // lightless scene, which could only render black, and so does -parseonly, whose job is to
    // make every diagnostic fire. Set it on the Loaded you pass to load(), like beforeBvh;
    // `studioAdded` comes back true when the stand-in was used.
    bool studioIfUnlit = false;
    bool studioAdded   = false;
};

// Normalise an authored mode letter: `W` is mode R plus the deterministic Whitted
// estimators, not a transport mode of its own, so it never survives the parse.
// See Loaded::whitted.
inline char normMode(const std::string& md, Loaded& L) {
    char m = md[0];
    if (m == 'W' || m == 'w') { L.whitted = true; return 'R'; }
    return m;
}

class Builder {
public:
    std::string err;

    // Asset contents supplied out-of-band, consulted before any mesh file is opened.
    // Null for every ordinary load (a scene on disk names files, and files is what it
    // gets); non-null only for the loom live channel, which sends the geometry it just
    // derived down the pipe it already has open rather than through `%TEMP%` — see
    // assetbytes.h for the ~8 ms/file this is dodging. Borrowed, not owned: the caller
    // keeps it alive across `build`.
    const assetbytes::Overlay* assets = nullptr;
    // A -serve server's frame cache (framecache.h), where the scene's build takes its world BVH and near data, and
    // the glTF loader its images' decodes, from and offers them to; null for every load but a served frame's own.
    // Borrowed, as `assets` is.
    FrameCache* frameCache = nullptr;

    // Bytes for `file` if the overlay has them, else null ("open it yourself").
    const std::string* assetBytes(const std::string& file) const {
        return assets ? assets->get(file) : nullptr;
    }

    // The groom tool's live preview (0.331.0): flatten one top-level `curve` block through the
    // same recursion a load runs -- named nodes register for later references exactly as they
    // do in a load, so blocks handed over in scene order resolve their `curve "name"` children
    // -- and hand back the records the tool draws from (every named node's strands and child
    // roots, in the block's own coordinates) plus the block's flattened strands. No material,
    // transform or Loaded is involved; lengths are metres (a `scene { units }` other than
    // metres is not applied here).
    bool flattenCurveForTool(const Block& b, std::vector<Loaded::HairCurveInfo>& recs,
                             std::vector<CurveStrand>& strands, std::string& why) {
        err.clear();
        hairRecs_.clear();
        strands.clear();
        const bool ok = flattenCurveNode(b, CurveNodeParams{}, strands, 0);
        recs = std::move(hairRecs_);
        hairRecs_.clear();
        why = err;
        return ok;
    }

    bool build(std::vector<Block>& blocks, Loaded& L) {
        L.scene.accelStore = frameCache;   // a -serve shot's world BVH and near data, by their inputs
        // FTRACE_LOADSTATS=2: each pass's time, printed as the build ends (however it ends).
        struct PassLaps {
            bool on = false;
            std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
            std::string said;
            PassLaps() { const char* e = std::getenv("FTRACE_LOADSTATS"); on = e && std::atoi(e) >= 2; }
            void mark(const char* what) {
                if (!on) return;
                const auto now = std::chrono::steady_clock::now();
                char buf[160];
                std::snprintf(buf, sizeof buf, "%s%s %.0f", said.empty() ? "" : ", ", what,
                              std::chrono::duration<double, std::milli>(now - t0).count());
                said += buf;
                t0 = now;
            }
            ~PassLaps() { if (on) std::fprintf(stderr, "[loadstats] passes (ms): %s\n", said.c_str()); }
        } laps;
        records_ = &L.scene.records;   // stable handle for record refs at value sites (records added in Pass 1d)
        loadedRef_ = &L;               // ditto for §3.2 material-property refs (which may apply a material)
        gridsRef_    = &L.scene.grids;      // ditto for N-D table arity lookups
        scattersRef_ = &L.scene.scatters;   // (both kinds are added in Pass 1a)
        // Pass 0: global scene settings — the length unit and spectral range. All
        // authored lengths are scaled to the internal unit (metres) at load time,
        // so a scene authored in cm and one in m render identically.
        for (const auto& b : blocks) {
            if (b.type != "scene") continue;
            std::string u = strOf(b, "units", "meters");
            if      (u == "meters" || u == "metres" || u == "m")        L_ = 1.0;
            else if (u == "centimeters" || u == "cm")                   L_ = 0.01;
            else if (u == "millimeters" || u == "mm")                   L_ = 0.001;
            else if (u == "inches" || u == "in")                        L_ = 0.0254;
            else if (u == "feet" || u == "ft")                          L_ = 0.3048;
            else { fail("unknown units '" + u + "' (meters|centimeters|millimeters|inches|feet)"); return false; }
            const Stmt* sp = find(b, "spectral");
            if (sp && sp->val.words.size() >= 3) {
                double lo = num(*sp, 0), hi = num(*sp, 1);
                binWidth_ = num(*sp, 2);
                if (binWidth_ <= 0) binWidth_ = 1.0;
                if (lo != LAMBDA_MIN || hi != LAMBDA_MAX)
                    std::fprintf(stderr, "[ftsl] warning: spectral range %g..%g nm requested but the "
                                 "engine range is fixed at %g..%g nm (widening is not yet supported); "
                                 "only the bin width (%g nm) is applied.\n", lo, hi, LAMBDA_MIN, LAMBDA_MAX, binWidth_);
            }
            // Scene-level defaults. `default_mode X` gives a stable fallback render mode for
            // any camera that doesn't author its own `mode` (see effMode in main). `fps N`
            // is the default flyby playback rate the video tooling uses when a camera_curve/
            // path/orbit doesn't set its own `fps`. Both are pure defaults — a per-camera
            // `mode`/`fps` and the CLI still override them.
            std::string dm = strOf(b, "default_mode");
            if (!dm.empty()) L.defaultMode = normMode(dm, L);
            double dfps = dblOf(b, "fps", 0.0);
            if (dfps > 0.0) L.defaultFps = dfps;
            // `motion_interval a b`: the span, in frames relative to the frame's own instant,
            // over which every `motion { key ... }` block spreads its keys evenly (ROADMAP 11).
            if (const Stmt* mi = find(b, "motion_interval")) {
                if (mi->val.words.size() != 2) { fail("`motion_interval` takes two times, a b (frames)"); return false; }
                const double a = num(*mi, 0), bb = num(*mi, 1);
                if (!(bb > a)) { fail("`motion_interval a b` needs b > a"); return false; }
                if (!(a <= 0.0 && bb >= 0.0)) {
                    fail("`motion_interval` must contain the frame's instant, 0: the keyed geometry is "
                         "also what every render without motion blur shows");
                    return false;
                }
                L.scene.motionA = a; L.scene.motionB = bb;
            }
            // `cavity` probe settings (O3 stage 2). The radius is an authored LENGTH, so
            // it goes through the unit scale like every other length. Left unset it stays
            // 0 here and is derived from the scene bounds after build (see
            // deriveCavityRadius) — a fixed default cannot serve scenes that range from
            // fibres to rooms.
            double cr = dblOf(b, "cavity_radius", 0.0);
            if (cr > 0.0) L.scene.cavityRadius = cr * L_;
            double cs = dblOf(b, "cavity_samples", 0.0);
            if (cs >= 1.0) L.scene.cavitySamples = (int)(cs + 0.5);
        }

        laps.mark("settings");
        // Pass 1-arr: desugar inline `[ … ](coords)` array literals into anonymous
        // `grid` + `pattern` block pairs, APPENDED to `blocks`. Running it before Pass 1a
        // is what makes an inline literal work at every slot that already accepts a
        // `pattern:` — the rest of the loader never learns the syntax exists. And before
        // Pass 1, whose maps keep pointers into `blocks`: nothing appends to it after this.
        if (!desugarArrays(blocks)) return false;
        laps.mark("array literals");

        // Pass 1: collect the named spectra (their refs resolved lazily) and upsamplers.
        for (const auto& b : blocks)
            if (b.type == "spectrum") {
                spectraBlocks_[b.name] = &b;
                // A `spectrum "x" = <expr>` parses to one synthetic `=` statement, read
                // lazily only if something references the spectrum. Count it as read at
                // DECLARATION time: an unreferenced spectrum is pointless but legal, and
                // is not an unknown-key problem.
                markUsed(b, "=");
            }

        // Named RGB->spectral upsamplers (K1): `upsample "name" { expr "<f(r,g,b,w)>" }`.
        // Collected here, beside spectra and for the same reason: an upsampler is only
        // ever reached BY NAME from an `rgb:<name>` colour head, so it is compiled lazily
        // on first use. Declaration order therefore does not matter, and an unreferenced
        // upsampler is legal (pointless, but not an unknown-key problem).
        for (const auto& b : blocks)
            if (b.type == "upsample") {
                upsampleBlocks_[b.name] = &b;
                markUsed(b, "expr");
            }


        laps.mark("spectra and upsamplers collected");
        // Pass 1a: N-D data tables (regular `grid`s and ragged `scatter`s). FIRST of the
        // table passes, because a procedural `texture { rgb "…" }` bakes during Pass 1b
        // and may sample `grid:<name>(…)` / `scatter:<name>(…)`.
        for (const auto& b : blocks) {
            if (b.type != "grid") continue;
            const BlockDirScope dir(b);
            if (!addGrid(b, L)) return false;
        }
        for (const auto& b : blocks) {
            if (b.type != "scatter") continue;
            const BlockDirScope dir(b);
            if (!addScatter(b, L)) return false;
        }
        laps.mark("grids");
        // Pass 1a': `sdf` blocks RESERVE their grid slot here and are BAKED after the
        // geometry pass (fillSdfs). An sdf is a grid whose samples are measured off the
        // scene rather than typed out, so its name and arity have to exist before patterns
        // compile (Pass 1c) while its data cannot exist until the mesh it measures has
        // loaded (Pass 3). Everything read at RENDER time — materials, media, isosurface
        // fields — is filled by then; the two things baked DURING the load are guarded
        // explicitly (see rejectUnbakedSdf).
        for (const auto& b : blocks) {
            if (b.type != "sdf") continue;
            const BlockDirScope dir(b);
            if (!reserveSdf(b, L)) return false;
        }

        laps.mark("sdf slots");
        // Pass 1b: image textures (must exist before materials that bind them).
        for (const auto& b : blocks) {
            if (b.type != "texture") continue;
            if (stopped()) return false;
            const BlockDirScope dir(b);
            detail::PhaseTimer _tt(&detail::g_texBlockMs);
            if (!addTexture(b, L)) return false;
        }

        laps.mark("textures");
        // Pass 1c: procedural patterns (must exist before materials that bind them).
        for (const auto& b : blocks) {
            if (b.type != "pattern") continue;
            if (stopped()) return false;
            const BlockDirScope dir(b);
            if (!addPattern(b, L)) return false;
        }

        laps.mark("patterns");
        // Pass 1d: parametric records (must exist before materials that reference them).
        for (const auto& b : blocks) {
            if (b.type != "record") continue;
            const BlockDirScope dir(b);
            if (!addRecord(b, L)) return false;
        }
        refsBuilt_ = true;   // a field read from here on can name a record (and, as they come, a material)

        laps.mark("records");
        // Pass 2: materials (must exist before geometry references them).
        for (const auto& b : blocks) {
            if (b.type != "material") continue;
            if (b.name.empty()) { fail("material needs a \"name\""); return false; }
            const BlockDirScope dir(b);
            int id = (int)L.scene.mats.size();
            Material m = buildMaterial(b, L);
            if (!err.empty()) return false;
            L.scene.mats.push_back(m);
            matIndex_[b.name] = id;
            // §3.3: the fallback for a free `a` at any use site that doesn't bind it.
            if (find(b, "albedo_default")) albedoDefault_[id] = dblOf(b, "albedo_default", 1.0);
        }

        laps.mark("materials");
        // Pass 2b: resolve Mix / Layered body child references (now that every name
        // is known). A Layered material's `layer "name" weight` list is its body,
        // resolved by the same second pass as a mix.
        for (const auto& b : blocks) {
            if (b.type != "material") continue;
            const BlockDirScope dir(b);
            int id = matIndex_[b.name];
            MatType t = L.scene.mats[id].type;
            if (t != MatType::Mix && t != MatType::Layered) continue;
            if (!resolveMixChildren(b, id, L)) return false;
        }

        laps.mark("material children");
        // Pass 2.5: mesh assets (shared instanced geometry). Loaded before the
        // geometry pass so a `mesh_instance { of "name" }` (top-level or inside a
        // group) can reference any asset regardless of authoring order.
        for (const auto& b : blocks) {
            if (b.type != "mesh_asset") continue;
            if (stopped()) return false;
            const BlockDirScope dir(b);
            if (!addMeshAsset(b, L)) return false;
        }

        laps.mark("mesh assets");
        // Pass 3: geometry, lights, medium, camera, render.
        // `medium` blocks are DEFERRED to a second sweep so `bounds { object "name" }`
        // can reference any named sphere / isosurface / mesh regardless of authoring
        // order (the object registries are populated by the geometry builders below).
        // `fur` is deferred for the same reason: `on "body"` must resolve against the
        // named-object registries no matter where the block sits relative to its target.
        bool haveLight = false;
        std::vector<const Block*> mediaBlocks;
        std::vector<const Block*> settleBlocks;   // deferred: needs every strand flattened first
        std::vector<const Block*> furBlocks;
        for (const auto& b : blocks) {
            if (stopped()) return false;
            const BlockDirScope dir(b);
            if      (b.type == "sphere")   { if (!routed(b, L, [&] { return addSphere(b, L); })) return false; }
            else if (b.type == "quad")     { if (!routed(b, L, [&] { return addQuad(b, L); })) return false; }
            else if (b.type == "triangle") { if (!routed(b, L, [&] { return addTriangle(b, L); })) return false; }
            else if (b.type == "mesh")     { if (!routed(b, L, [&] { return addMesh(b, L); })) return false; }
            else if (b.type == "mesh_instance") { if (!routed(b, L, [&] { return addMeshInstance(b, L); })) return false; }
            else if (b.type == "isosurface") { if (!routed(b, L, [&] { return addIsosurface(b, L); })) return false; }
            else if (b.type == "curve")    { if (!routed(b, L, [&] { return addCurve(b, L); })) return false; }
            else if (b.type == "fur")      { furBlocks.push_back(&b); }
            else if (b.type == "light")    { if (!routedLight(b, L, [&] { return addLight(b, L, b.subtype); })) return false; haveLight = true; }
            else if (b.type == "group")    { if (!routed(b, L, [&] { return addGroup(b, L, Affine::identity(), haveLight); })) return false; }
            else if (b.type == "medium")   { mediaBlocks.push_back(&b); }
            else if (b.type == "settle")   { settleBlocks.push_back(&b); }
            else if (b.type == "camera")   { if (!addCamera(b, L)) return false; }
            else if (b.type == "camera_path") { if (!addCameraPath(b, L)) return false; }
            else if (b.type == "camera_orbit") { if (!addCameraOrbit(b, L)) return false; }
            else if (b.type == "camera_curve") { if (!addCameraCurve(b, L)) return false; }
            else if (b.type == "render")   { if (!applyRender(b, L)) return false; }
            else if (b.type == "scene" || b.type == "spectrum" || b.type == "material" ||
                     b.type == "texture" || b.type == "pattern" || b.type == "record" ||
                     b.type == "grid" || b.type == "scatter" || b.type == "sdf" ||
                     b.type == "upsample" ||
                     b.type == "mesh_asset") { /* handled */ }
            else { fail("unknown top-level block '" + b.type + "'"); return false; }
        }
        laps.mark("geometry");
        // Bake every reserved `sdf` now that world geometry exists. FIRST of the deferred
        // sweeps, so a groom's driver, a fog density and a medium bound can all read the
        // field — and before `stripShapeOnlyMeshes`, so a proxy mesh can define a field and
        // then be removed from the render.
        {
            detail::PhaseTimer _bt(&detail::g_bakeMs);
            if (!fillSdfs(L)) return false;
        }

        laps.mark("sdf bakes");
        // Deferred fur sweep. Before the medium sweep and before stripShapeOnlyMeshes, so
        // a groom can be grown on a `shape_only` scalp that is then removed from the scene.
        for (const Block* fb : furBlocks) {
            if (stopped()) return false;
            const BlockDirScope dir(*fb);
            detail::PhaseTimer _ft(&detail::g_furMs);
            if (!routed(*fb, L, [&] { return addFur(*fb, L); })) return false;
        }
        laps.mark("fur");
        // Deferred medium sweep (object-name bounds resolve against the registries).
        for (const Block* mb : mediaBlocks) {
            if (stopped()) return false;
            const BlockDirScope dir(*mb);
            detail::PhaseTimer _mt(&detail::g_bakeMs);
            if (!addMedium(*mb, L)) return false;
        }
        laps.mark("media");
        // Every consumer of a shape-only mesh's triangles has now run, so drop them
        // before the BVH is built (see stripShapeOnlyMeshes).
        stripShapeOnlyMeshes(L);
        // A scene is lit if it has an explicit `light` block OR any emitter was
        // registered implicitly — e.g. an emissive mesh (a material with `emit` bound
        // to a mesh registers a Mesh area light in addMesh) — OR it contains a
        // self-illuminating volume (a medium with a `temperature` grid + `emission`),
        // i.e. "fire": the hot voxels are the only light source.
        bool haveVolumeEmission = false;
        for (const Medium& m : L.scene.media)
            if (m.emissive()) { haveVolumeEmission = true; break; }
        // An unlit scene: an error, or -- a preview run (Loaded::studioIfUnlit, 0.369.0) -- lit
        // the way the mesh quick-view lights a bare model. main.cpp says so, and frames the scene
        // if it has no camera either: a fragment made to be included usually has neither.
        auto unlit = [&]() {
            if (!L.studioIfUnlit) {
                fail("scene has no light: add a 'light' block, an emissive ('emit') surface that is "
                     "not `glow_only`, or an emissive volume ('temperature' + 'emission blackbody') "
                     "that emits. "
                     "To just look at it -- a groom or prop written to be `include`d, say -- "
                     "open it in the preview (`ftrace <scene.ftsl>` with no render flags, or "
                     "-raster), which lights an unlit scene with the model viewer's photo studio");
                return false;
            }
            if (!addStudioEnv(L, 1024, 0.0, 1.0)) return false;
            L.studioAdded = true;
            return true;
        };
        // Every emissive surface a light block did not make gets its emitter (registerGlows) -- so
        // a scene lit by glowing geometry alone has its lights.
        if (!registerGlows(L)) return false;
        warnCoincidentLamps(L.scene);
        if (!haveLight && L.scene.emitters.empty() && !haveVolumeEmission && !unlit())
            return false;
        // Catch errors recorded via fail() inside add* helpers that returned true
        // without re-checking `err` (e.g. an unknown `spd preset:`/`spectrum:` name
        // in a light or material silently falls back otherwise). Any recorded error
        // is fatal — surface it instead of rendering a wrong scene.
        if (!err.empty()) return false;

        // Every property has now been read by whichever pass wanted it, so anything
        // still unmarked is a key nothing in the loader understands — a typo, a
        // property put on the wrong block, or an emitter that has drifted from the
        // grammar. Collect them for the caller to report; silently ignoring them is
        // how a misspelt key turns into a wrong image instead of a message.
        // ---- HAIR SETTLE (0.346.0) -------------------------------------------------------
        // LAST before the BVH, and deliberately so: every curve, curve-of-curves and deferred
        // `fur` block has been flattened and tessellated into Scene::curveSegs by now, which is
        // the single pool every authoring route funnels through -- so one pass here settles a
        // groom "no matter how we define our curves". It cannot live in the groom GUI or in the
        // file: `count N` spaces instances by ARC LENGTH, and no arc-length rule can say "except
        // where another strand already is", so settled positions simply do not exist until the
        // definitions are flattened. See src/settle.h and known-issues HAIR-PENETRATION.
        settle::Params sp;
        if (!settleBlocks.empty()) {
            const Block& sb = *settleBlocks.back();
            if (settleBlocks.size() > 1)
                std::fprintf(stderr, "[settle] %zu settle blocks; the last one wins\n", settleBlocks.size());
            sp.on        = true;
            sp.iters     = (int)dblOf(sb, "iterations", (double)sp.iters);
            sp.droop     = dblOf(sb, "droop", sp.droop);
            sp.stiffRoot = dblOf(sb, "stiffness", sp.stiffRoot);
            sp.stiffTip  = find(sb, "stiffness_tip") ? dblOf(sb, "stiffness_tip", sp.stiffTip)
                                                     : sp.stiffRoot * 0.25;
            sp.sepScale  = dblOf(sb, "separation", sp.sepScale);
            sp.margin    = Len(dblOf(sb, "margin", sp.margin));
            sp.maxNbr    = (int)dblOf(sb, "max_neighbours", (double)sp.maxNbr);
            sp.volume    = dblOf(sb, "volume", sp.volume);
            sp.packing   = dblOf(sb, "packing", sp.packing);
            sp.cellSize  = Len(dblOf(sb, "cell", sp.cellSize));
            sp.maxStep   = dblOf(sb, "max_step", sp.maxStep);
            sp.refresh   = (int)dblOf(sb, "refresh", (double)sp.refresh);
            if (const Stmt* sh = find(sb, "shape")) {
                const std::string v = sh->val.words.empty() ? "" : sh->val.words[0];
                if      (v == "global") sp.shapeMode = 0;
                else if (v == "local")  sp.shapeMode = 1;
                else if (v == "rigid")  sp.shapeMode = 2;
                else { fail("settle: shape takes global|local|rigid"); return false; }
            }
            // The sidecar defaults to <scene>.settlecache beside the file the settle block was
            // written in, so a groom that lives in its own include caches next to itself.
            // `cache off` disables it; `cache "<path>"` overrides.
            {
                std::string cp;
                const Stmt* cst = find(sb, "cache");
                const bool off = cst && !cst->val.words.empty() &&
                                 (cst->val.words[0] == "off" || cst->val.words[0] == "no" ||
                                  cst->val.words[0] == "false" || cst->val.words[0] == "0");
                if (cst && !cst->val.words.empty() && !off) cp = cst->val.words[0];
                else if (!off && !sb.file.empty()) {
                    namespace fs = std::filesystem;
                    const fs::path f(sb.file);
                    cp = (f.parent_path() / (f.stem().string() + ".settlecache")).string();
                }
                sp.cachePath = cp;
            }
            if (sp.iters < 0 || sp.iters > 100000) { fail("settle: iterations out of range"); return false; }
            if (sp.maxNbr < 1 || sp.maxNbr > 256)  { fail("settle: max_neighbours must be 1..256"); return false; }
            for (const auto& st : sb.stmts)
                if (st.key == "collide") {
                    st.used = true;
                    if (st.val.words.empty()) { fail("settle: `collide` needs a mesh-group name"); return false; }
                    if (movingRefused(st.val.words[0], "settle `collide`")) return false;
                    sp.collide.push_back(st.val.words[0]);
                }
        }

        for (const auto& b : blocks)
            collectUnusedKeys(b, blockLabel(b), L.unknownKeys);

        // build() finalizes tris/BVH and the emitter set (per-emitter samplers were
        // built in addLight; finalizeEmitters computes powers, the selection CDF,
        // and the combined backward wavelength sampler).
        // Geometry is final and every camera/mode the file authored is known, but nothing
        // has been built over the geometry yet — the one moment at which a client can swap
        // a summary in for the thing it summarises and not pay to accelerate both. See
        // Loaded::beforeBvh.
        laps.mark("shape-only strip and checks");
        // The settle itself, LAST before the BVH: every curve, curve-of-curves and deferred
        // `fur` block has been flattened into Scene::curveSegs by now (its parameters were
        // read above, before the unknown-key sweep, so `find()` could mark them).
        if (sp.on) {
            std::string rep;
            detail::PhaseTimer _st(&detail::g_settleMs);
            if (!settle::run(L.scene, sp, rep)) {
                fail("settle: stopped before it finished (nothing was settled)");
                return false;
            }
            std::fprintf(stderr, "[settle] %s\n", rep.c_str());
        }
        propagateMaterialRoutes(L);   // per-object render modes: a tagged mix's children (0.386.0)
        // Whether any cavity probe rays will ever be fired: before the build, whose emitters read
        // emission patterns (build() derives the probe's reach).
        markCavityReaders(L);
        const bool cavityDerived = L.scene.cavityRadius <= 0.0;   // build() derives it if needed
        // Every authored camera's eye, a flyby's every frame and a camera's motion keys, for an unbounded
        // density field's far sphere: the same field for every frame of every run, whichever renders.
        L.scene.farCover.clear();
        for (const CamSpec& c : L.cameras) {
            L.scene.farCover.push_back(c.eye);
            if (c.motion)
                for (const CameraPose& k : c.motion->keys) L.scene.farCover.push_back(k.eye);
        }
        laps.mark("settle and its preliminaries");
        if (L.beforeBvh) L.beforeBvh(L);
        const auto addBuildTimes = [&] { detail::g_buildMs += L.scene.buildTimes; };
        { detail::AccelTimer _ct; L.scene.build(); }
        addBuildTimes();
        laps.mark("scene build");
        // build() demotes a fire that emits nothing to the smoke it is made of
        // (finalizeEmissiveVolumes), so the test above -- which runs before build(), where the
        // studio can still be added cheaply -- counted a light that is not one if that was the
        // scene's only one. Ask again with the fires build() kept; a preview built again lit.
        if (!haveLight && L.scene.emitters.empty() && L.scene.emissiveVolumes.empty()) {
            if (!unlit()) return false;
            { detail::AccelTimer _ct; L.scene.build(); }
            addBuildTimes();
        }
        // build() -> finalizeEmitters() has now adopted each emitter's emitPat from the
        // material on its geometry, so this is the first moment the SHAPE of every
        // emission pattern's emitter is known. Reject the shapes that cannot honour one.
        if (!checkEmitPatsSupported(L)) return false;
        // Never fails a load: it marks the isosurfaces whose hits read `curv`, and a curv-driven
        // material whose geometry can only report 0 would otherwise render flat unexplained.
        // Publish the authored material names before anything that might want to report one.
        // The parser is the only place they exist -- a Material carries no name -- and until
        // 0.278.3 the only consumer was a local reversal inside markCurvReaders below.
        L.scene.matNames.assign(L.scene.mats.size(), std::string());
        for (const auto& kv : matIndex_)
            if (kv.second >= 0 && kv.second < (int)L.scene.matNames.size())
                L.scene.matNames[kv.second] = kv.first;
        // A per-object `mode` copy is named for its original: "glass [mode J]" (see routedMat).
        for (const auto& kv : routeClone_)
            if (kv.second >= 0 && kv.second < (int)L.scene.matNames.size() &&
                kv.first.first >= 0 && kv.first.first < (int)L.scene.matNames.size())
                L.scene.matNames[kv.second] = (L.scene.matNames[kv.first.first].empty()
                                                   ? std::string("material ") + std::to_string(kv.first.first)
                                                   : L.scene.matNames[kv.first.first]) +
                                              (kv.first.second == ROUTE_J ? " [mode J]" : " [mode D]");
        markCurvReaders(L);
        if (cavityDerived && L.scene.needsCavity)
            std::fprintf(stderr,
                "[ftsl] cavity: probe radius %.4g m derived from the scene bounds "
                "(2%% of the AABB diagonal); set `scene { cavity_radius <len> }` to "
                "choose it explicitly.\n", L.scene.cavityRadius);
        laps.mark("after the scene build");
        // LAST: collapse repeated subexpressions in every shading-hot program.
        optimizePatterns(L);
        laps.mark("pattern optimization");
        // A refusal recorded since the check above -- the settle block's fields are read after it -- fails
        // the load as well.
        return err.empty();
    }

    // Run the CSE pass over every pattern program that a render will evaluate per
    // shading point — material `pattern` blocks and medium density/ior programs.
    //
    // WHY THIS EXISTS AT ALL. The expression language has no local variables: there is
    // no `let`, and a pattern cannot reference another pattern. So a scene-aware field
    // that drives several terms at once — the non-stationary idiom, where the same
    // `1 - smoothstep(lo, hi, grid:d(x, y, z))` gates one term and steers another — has
    // to be written out in full at every site it appears. Eight uses would be eight
    // trilinear lattice fetches per shading point if the repeats survived compilation.
    // With this pass they collapse to one evaluation and one register load each, which
    // is what lets REFERENCE.md tell an author to repeat the field freely instead of
    // hand-unrolling their scene around a performance trap.
    //
    // WHY LAST. It runs after every pass that INSPECTS a compiled program — markCavityReaders
    // (does any pattern read `cavity`),
    // markCurvReaders, checkEmitPatsSupported, rejectUnbakedSdf. CSE keeps the
    // first occurrence of every op and only rewrites LATER ones, so those analyses would
    // still be correct afterwards, but ordering them before it means none of them has to
    // know that — a future analysis can be added anywhere above without a hidden
    // requirement to also handle LdReg.
    //
    // WHY THE TABLES. `grid:`/`scatter:` pop as many operands as the named table has
    // dimensions, which is not in the program, so patternOptimizeCSE has to be handed
    // the same table set the program will be evaluated against or it cannot model the
    // op and gives up on the whole expression. patTables() is safe to take here: it is
    // used and discarded within this call, and the Scene is not moved in between.
    //
    // NOT DONE HERE: `implicit`/`function` field formulas (already CSE'd individually at
    // compile time, before being appended to a SHARED node pool — the pool holds several
    // programs end to end and is not the single-rooted program this pass requires), and
    // record / camera_curve drivers (evaluated per frame, not per shading point).
    void optimizePatterns(Loaded& L) {
        const PatTables tabs = L.scene.patTables();
        // Opt-in report (FTRACE_CSE_DEBUG, same shape as FTRACE_CHUNK_DEBUG): the pass is
        // bit-identical by construction, so a render can never SHOW whether it fired — a
        // program it silently declined costs N lattice fetches and looks exactly right.
        // This is the only way to see it, and the only cost when the variable is unset is
        // one getenv per load.
        static const bool dbg = std::getenv("FTRACE_CSE_DEBUG") != nullptr;
        long long before = 0, after = 0;
        // Table samples are reported separately from the node total because they are the
        // expensive op, not just another node: a `grid:` fetch is 8 pool reads and a
        // trilinear blend, so "6 -> 1 table samples" is the number that matters and a
        // node count alone would understate it.
        auto nTab = [](const std::vector<PatNode>& p) {
            int k = 0;
            for (const PatNode& nd : p)
                if (nd.op == PatOp::Grid || nd.op == PatOp::Scatter) ++k;
            return k;
        };
        auto run = [&](std::vector<PatNode>& prog, const char* what, const std::string& who) {
            const size_t n0 = prog.size();
            const int t0 = nTab(prog);
            patternOptimizeCSE(prog, &tabs);
            before += (long long)n0; after += (long long)prog.size();
            if (dbg && prog.size() != n0)
                std::fprintf(stderr, "[cse] %s %s: %zu -> %zu nodes, %d -> %d table sample(s)\n",
                             what, who.c_str(), n0, prog.size(), t0, nTab(prog));
        };
        for (size_t i = 0; i < L.scene.patterns.size(); ++i)
            run(L.scene.patterns[i].nodes, "pattern", std::to_string(i));
        for (size_t i = 0; i < L.scene.media.size(); ++i) {
            run(L.scene.media[i].density, "medium density", std::to_string(i));
            run(L.scene.media[i].ior,     "medium ior",     std::to_string(i));
        }
        if (dbg)
            std::fprintf(stderr, "[cse] total %lld -> %lld nodes over %zu pattern(s), "
                                 "%zu medium/media\n",
                         before, after, L.scene.patterns.size(), L.scene.media.size());
    }

    // Remove every `mesh { shape_only yes }` group's triangles from Scene::tris.
    //
    // Runs after the deferred medium sweep (the only current consumer of a shape-only
    // mesh's geometry) and before Scene::build(), so the stripped triangles never reach
    // the BVH: they are neither intersected nor drawn, and cost nothing at render time.
    //
    // Safety of renumbering: Scene::tris is referenced by INDEX through MeshGroup::triStart/
    // triCount and a mesh light's EmitTri::tri (the triangle whose vertex keys a deforming one
    // reads), which this function fixes up; `shape_only` is refused on an emissive material, so
    // no light's triangle is among those stripped. Materials are referenced per-triangle by id,
    // not by position. Everything else that indexes tris (the BVH, hit records) is built later.
    void stripShapeOnlyMeshes(Loaded& L) {
        if (shapeOnlyGroups_.empty() || keepShapeOnlyRef()) return;
        // Mark the doomed triangles by group so one linear compaction handles any number
        // of ranges, in any authoring order, without repeated erases.
        std::vector<char> drop(L.scene.tris.size(), 0);
        size_t dropped = 0;
        for (size_t gi : shapeOnlyGroups_) {
            MeshGroup& g = L.scene.meshGroups[gi];
            size_t end = std::min(g.triStart + g.triCount, L.scene.tris.size());
            for (size_t t = g.triStart; t < end; ++t) { if (!drop[t]) { drop[t] = 1; ++dropped; } }
        }
        if (dropped == 0) return;
        for (const Emitter& e : L.scene.emitters)   // before anything is renumbered
            for (const EmitTri& et : e.meshTris)
                if (et.tri >= 0 && (size_t)et.tri < drop.size() && drop[(size_t)et.tri]) {
                    fail("internal: a mesh light's triangle was stripped as shape_only");
                    return;
                }
        // Prefix count of removed triangles, so each surviving group's new triStart is
        // just its old one minus however many were removed before it.
        std::vector<size_t> removedBefore(L.scene.tris.size() + 1, 0);
        for (size_t t = 0; t < L.scene.tris.size(); ++t)
            removedBefore[t + 1] = removedBefore[t] + (drop[t] ? 1 : 0);
        for (MeshGroup& g : L.scene.meshGroups) {
            if (g.blasId >= 0) continue;                      // instanced: not in Scene::tris
            if (g.shapeOnly) { g.triStart = 0; g.triCount = 0; continue; }
            g.triStart -= removedBefore[std::min(g.triStart, L.scene.tris.size())];
        }
        for (Emitter& e : L.scene.emitters)
            for (EmitTri& et : e.meshTris)
                if (et.tri >= 0 && (size_t)et.tri < L.scene.tris.size())
                    et.tri -= (int)removedBefore[(size_t)et.tri];
        std::vector<Tri> kept;
        kept.reserve(L.scene.tris.size() - dropped);
        for (size_t t = 0; t < L.scene.tris.size(); ++t)
            if (!drop[t]) kept.push_back(L.scene.tris[t]);
        L.scene.tris.swap(kept);
        for (size_t gi : shapeOnlyGroups_)
            std::fprintf(stderr, "[mesh] shape_only \"%s\": geometry consumed as a shape and "
                         "removed from the scene (not rendered)\n",
                         L.scene.meshGroups[gi].name.c_str());
        std::fprintf(stderr, "[mesh] shape_only: %zu triangle(s) stripped, %zu remain\n",
                     dropped, L.scene.tris.size());
    }

    // An emission pattern is read from BOTH sides of transport — emission-on-hit (a
    // PatCtx built from a Hit) and the Le at an emitter-sampled point (a PatCtx built
    // from Emitter::samplePoint) — and MIS combines the two. If they disagree even
    // slightly the render is BIASED, not merely noisy, so a pattern is only legal on the
    // shapes where samplePoint can report exactly the (u,v) a hit would interpolate:
    // Quad (bilinear parameters, matched by addAreaLight's two UV'd tris) and Mesh (the
    // EmitTri's barycentric UVs, the same interpolation geometry.h does). A sphere/tube/
    // spot/env emitter has no such correspondence, so refuse loudly rather than render
    // a wrong image — the same rule checkSlotPatSupported applies to reflect/transmit.
    //
    // `curv` (O3) fails the SAME test for a different reason: it is not a shape at all
    // but a VARIABLE that only one of the two sides can answer. Emitter::samplePoint
    // reports a position, a normal and (u,v) — it has no curvature to report — so
    // emitterPatMulAt() necessarily reads curv = 0, while emission-on-hit reads the real
    // value off the Hit. On a smooth-shaded mesh emitter those differ, and MIS would
    // combine two different profiles into a biased image. Refuse it on every shape,
    // including the quad where curv is trivially 0 on both sides: a curvature-driven
    // emission profile that is identically zero is not something to render silently.
    bool checkEmitPatsSupported(Loaded& L) {
        for (const auto& e : L.scene.emitters) {
            if (e.emitPat < 0) continue;
            if (e.emitPat < (int)L.scene.patterns.size()) {
                for (const PatNode& n : L.scene.patterns[e.emitPat].nodes) {
                    // `fw` (O8 s2) is refused here for a strictly stronger version of the
                    // same reason: not only does a sampled emitter point carry no shading
                    // footprint, the footprint is a property of the VIEW rather than of the
                    // surface, so an emitted profile driven by it would depend on where the
                    // camera happens to be — which no emission profile may.
                    if (n.op != PatOp::VarCurv && n.op != PatOp::VarCavity &&
                        n.op != PatOp::VarFootprint) continue;
                    // A Glow reads its pattern off a real hit (Scene::glowSamplePoint), so the
                    // curvature and cavity its draws see are a hit's; only the view's footprint
                    // is not.
                    if (e.shape == EmitterShape::Glow && n.op != PatOp::VarFootprint) continue;
                    const char* which = (n.op == PatOp::VarCurv)   ? "curv"
                                      : (n.op == PatOp::VarCavity) ? "cavity" : "fw";
                    fail(std::string("an emit pattern cannot read `") + which +
                         "` — an emitter's sampled point carries no such value, so the "
                         "emitted profile would disagree with the one emission-on-hit "
                         "reads, and MIS would bias the image (on a surface that is to glow "
                         "and light nothing, give its material `glow_only on`)");
                    return false;
                }
            }
            if (e.shape == EmitterShape::Quad || e.shape == EmitterShape::Mesh ||
                e.shape == EmitterShape::Glow) continue;
            const char* what = (e.shape == EmitterShape::Sphere)   ? "sphere"
                             : (e.shape == EmitterShape::Cylinder) ? "cylinder"
                             : (e.shape == EmitterShape::Spot)     ? "spot"
                             : (e.shape == EmitterShape::Env)      ? "env"
                             : (e.shape == EmitterShape::Sun)      ? "sun" : "this";
            fail(std::string("an emit pattern is not supported on a ") + what +
                 " light — only quad and mesh emitters sample a (u,v) that matches the "
                 "one emission-on-hit interpolates, and a mismatch would bias the image");
            return false;
        }
        return true;
    }

    // Decide whether `cavity` costs anything in this scene (its probe radius is Scene::build's).
    //
    // The GATE is the whole reason cavity is affordable. It is the only pattern input
    // that spends RAYS (cavitySamples occlusion queries per shading point), so anything
    // that does not write `cavity` must pay literally nothing — hence a single scan for
    // PatOp::VarCavity over every bound pattern, exactly mirroring the VarCurv scan in
    // markCurvReaders.
    //
    // The gate is PER MATERIAL (Material::readsCavity), not merely per scene, and that
    // distinction matters: the probe is fired lazily from patCtxFromHit, which runs for
    // EVERY patterned material. A scene-wide flag would therefore tax every noise-
    // textured surface in the room with cavitySamples occlusion rays just because one
    // material somewhere reads `cavity`. Keying off the hit's own material id costs a
    // single load — Hit::matId is already in hand — and charges the probe only where it
    // is read. Scene::needsCavity survives as the cheap "any at all?" early-out and as
    // the flag the GPU upload and Scene::build's radius derivation key off. Before the build, whose
    // emitters' selection weights read emission patterns.
    void markCavityReaders(Loaded& L) {
        Scene& sc = L.scene;
        const size_t nm = sc.mats.size();
        std::vector<PatOp> vars;
        for (size_t i = 0; i < nm; ++i) {
            materialReadVars(sc.mats[i], L, vars);
            for (PatOp o : vars)
                if (o == PatOp::VarCavity) { sc.mats[i].readsCavity = true; break; }
        }
        // A `mix` is referenced by geometry by NAME, not by its layers, so a cavity-
        // reading LAYER has to lift to its parent: the probe is triggered off the hit's
        // own material id, which is the parent's. Fixed point, for nested mixes. (Same
        // propagation as markCurvReaders — see the note there.)
        for (size_t pass = 0; pass < nm; ++pass) {
            bool changed = false;
            for (size_t i = 0; i < nm; ++i) {
                if (sc.mats[i].readsCavity) continue;
                for (int c : sc.mats[i].mixChildren)
                    if (c >= 0 && c < (int)nm && sc.mats[c].readsCavity) {
                        sc.mats[i].readsCavity = true; changed = true; break;
                    }
            }
            if (!changed) break;
        }
        for (size_t i = 0; i < nm; ++i)
            if (sc.mats[i].readsCavity) { sc.needsCavity = true; break; }
    }

    // Marks each isosurface whose material reads `curv` (Implicit::readsCurv: its hits then pay
    // for the field's Hessian), and warns of a `curv`-driven material placed on geometry that
    // can only ever report curvature 0, which renders as a FLAT COLOUR with no error of any kind
    // -- the single easiest way to waste an hour on this feature, and the reason
    // `scenes/pattern_curvature.ftsl` has a paragraph of its header devoted to it. Two ways to
    // land there: a flat-shaded mesh (no `vn`, so there is no normal field to differentiate)
    // and a plain quad/flat facet.
    //
    // This is a WARNING, not a `fail`: every one of those is a legal scene, and a
    // material may deliberately be shared between a smooth mesh and a flat backdrop. So
    // the test is deliberately conservative — warn only when EVERY primitive using the
    // material is a zero-curvature one, i.e. when the pattern provably cannot do
    // anything anywhere. A material with even one smooth-shaded user stays silent.
    //
    // Costs nothing on a scene that does not use `curv`: the geometry scan is skipped
    // entirely unless some material actually reads it.
    void markCurvReaders(Loaded& L) {
        Scene& sc = L.scene;
        const size_t nm = sc.mats.size();
        if (nm == 0) return;

        std::vector<char> readsCurv(nm, 0);
        std::vector<PatOp> vars;
        bool any = false;
        for (size_t i = 0; i < nm; ++i) {
            materialReadVars(sc.mats[i], L, vars);
            for (PatOp o : vars)
                if (o == PatOp::VarCurv) { readsCurv[i] = 1; any = true; break; }
        }
        if (!any) return;
        // Geometry references a `mix` by name, not its layers, so a curv-reading LAYER
        // has to lift to its parent or the scan below would find it no users at all and
        // stay quiet about a real mistake. Iterate to a fixed point for nested mixes.
        for (size_t pass = 0; pass < nm; ++pass) {
            bool changed = false;
            for (size_t i = 0; i < nm; ++i) {
                if (readsCurv[i]) continue;
                for (int c : sc.mats[i].mixChildren)
                    if (c >= 0 && c < (int)nm && readsCurv[c]) { readsCurv[i] = 1; changed = true; break; }
            }
            if (!changed) break;
        }

        std::vector<char> users(nm, 0), canCurve(nm, 0);
        auto note = [&](int m, bool nonzero) {
            if (m < 0 || m >= (int)nm || !readsCurv[m]) return;
            users[m] = 1;
            if (nonzero) canCurve[m] = 1;
        };
        // A triangle's curvature is baked by Tri::finalize(); exactly 0 is the
        // flat-shaded / flat-facet signature this is looking for.
        for (const Tri& t : sc.tris)           note(t.matId, t.curvature != 0.0);
        for (const Sphere& s : sc.spheres)     note(s.matId, s.r > 0.0);
        for (const CurveSeg& c : sc.curveSegs) note(c.matId, true);
        // An isosurface's curvature comes from its field's Hessian, which a hit pays for only
        // where the material reads it.
        for (Implicit& im : sc.implicits) {
            im.readsCurv = im.matId >= 0 && im.matId < (int)nm && readsCurv[(size_t)im.matId];
            note(im.matId, true);
        }
        for (const MeshInstance& mi : sc.instances) {
            if (mi.blasId < 0 || mi.blasId >= (int)sc.blasList.size()) continue;
            for (const Tri& t : sc.blasList[mi.blasId].tris)
                note(mi.matOverride >= 0 ? mi.matOverride : t.matId, t.curvature != 0.0);
        }

        // A Material carries no name of its own, so recover the authored one from the
        // loader's name->index map (reversed once, and only when something will warn).
        std::vector<const std::string*> matName(nm, nullptr);
        for (const auto& kv : matIndex_)
            if (kv.second >= 0 && kv.second < (int)nm) matName[kv.second] = &kv.first;

        for (size_t i = 0; i < nm; ++i) {
            if (!readsCurv[i] || !users[i] || canCurve[i]) continue;
            std::fprintf(stderr,
                "[ftsl] warning: material '%s' reads `curv`, but every piece of geometry "
                "using it reports curvature 0 (a flat-shaded mesh or a flat facet), so the "
                "pattern will render as a flat colour. A mesh needs "
                "vertex normals — regenerate it with `tools/make_mesh.py --smooth`, or "
                "export with smoothing on.\n",
                matName[i] ? matName[i]->c_str() : "<unnamed>");
        }
    }

private:
    std::unordered_map<std::string, const Block*> spectraBlocks_;
    std::unordered_map<std::string, int> matIndex_;

    // ---- K1: user-supplied named RGB->spectral upsamplers -----------------------------
    // `upsample "name" { expr "<f of r,g,b,w>" }`, referenced as `rgb:<name> r g b`.
    // The declaration blocks, and the COMPILED program per name (compiled once on first
    // use, then reused for every colour that names it — an upsampler is typically named
    // by many colours, and the compile is pure overhead after the first).
    // Both the program and the spectrum table are held by shared_ptr because the
    // Spectrum this produces must OUTLIVE the Builder (it ends up on a Material, which
    // the Scene owns), while N colours naming the same upsampler should share one copy
    // of each rather than carrying their own.
    std::unordered_map<std::string, const Block*>                             upsampleBlocks_;
    std::unordered_map<std::string, std::shared_ptr<const std::vector<PatNode>>> upsampleProg_;
    // Spectra reachable from an upsample body as `spec:<name>(w)`. A resolved index is
    // into this vector, which is APPEND-ONLY — that is what makes an index handed out at
    // compile time still valid after a later name resolves, even though the vector
    // reallocates. Shared with every closure produced, so a `spec:` sample stays live.
    std::shared_ptr<std::vector<Spectrum>> upsampleSpecs_ =
        std::make_shared<std::vector<Spectrum>>();
    std::unordered_map<std::string, int>  upsampleSpecIndex_;

    // Resolve `spec:<name>` to an index, evaluating the named spectrum block on first
    // reference. Returns -1 for an unknown name, which the tokenizer turns into a compile
    // error naming the spectrum.
    //
    // NOTE the const_cast: a PatSpecScope lookup is a C function pointer taking `const
    // void*`, but resolution genuinely MUTATES — it memoises the evaluated spectrum.
    // (texScopeThunk_ has the same shape but only reads.) Resolving lazily like this is
    // the point: pre-evaluating every spectrum in the scene just in case an upsampler
    // wanted one would do real work for scenes that declare no upsampler at all.
    static int specScopeThunk_(const void* self, const char* name) {
        Builder* B = const_cast<Builder*>(static_cast<const Builder*>(self));
        auto hit = B->upsampleSpecIndex_.find(name);
        if (hit != B->upsampleSpecIndex_.end()) return hit->second;
        auto bit = B->spectraBlocks_.find(name);
        if (bit == B->spectraBlocks_.end()) return -1;
        const Stmt* e = ftsl::find(*bit->second, "=");
        if (!e) return -1;
        const BlockDirScope dir(*bit->second);   // its `csv:` file beside its own source
        Spectrum s = B->evalSpectrum(e->val, 1);
        int idx = (int)B->upsampleSpecs_->size();
        B->upsampleSpecs_->push_back(std::move(s));
        B->upsampleSpecIndex_[name] = idx;
        return idx;
    }
    // Sampler hook. `self` is the SPECTRUM VECTOR, not the Builder — that is what lets a
    // produced Spectrum outlive the loader.
    static double specSampleThunk_(const void* self, int idx, double w) {
        const auto& v = *static_cast<const std::vector<Spectrum>*>(self);
        return (idx >= 0 && idx < (int)v.size() && v[idx]) ? v[idx](w) : 0.0;
    }
    PatSpecScope specScope_{ this, &Builder::specScopeThunk_ };

    // Turn a colour into a Spectrum through a named upsampler.
    Spectrum applyUpsample(const std::string& name, const Vec3& c) {
        auto bit = upsampleBlocks_.find(name);
        if (bit == upsampleBlocks_.end()) {
            fail("unknown upsampler '" + name + "' — declare it as `upsample \"" + name +
                 "\" { expr \"…\" }`");
            return constantSpectrum(0.0);
        }
        auto pit = upsampleProg_.find(name);
        if (pit == upsampleProg_.end()) {
            const Stmt* e = find(*bit->second, "expr");
            if (!e || e->val.words.empty()) {
                fail("upsample '" + name + "': no `expr`"); return constantSpectrum(0.0);
            }
            std::string expr;
            for (size_t k = 0; k < e->val.words.size(); ++k) { if (k) expr += " "; expr += e->val.words[k]; }
            std::vector<PatNode> prog; std::string perr;
            // PatVarMode::Upsample swaps in the r/g/b/w vocabulary and locks the surface
            // one out; `&specScope_` is what makes `spec:<name>(w)` legal. No texScope_ or
            // tableScope_: there is no hit here, so `tex:` stays a compile error — and a
            // `grid:`/`scatter:` sample, while conceivable, would be a second spelling for
            // what `spec:` already does better (a spectrum knows its own wavelength
            // domain; a grid would make the author restate it).
            if (!compilePatternExpr(expr, prog, perr, /*allowProgress=*/false, nullptr, nullptr,
                                    /*allowA=*/false, PatVarMode::Upsample, &specScope_)) {
                fail("upsample '" + name + "': " + perr); return constantSpectrum(0.0);
            }
            pit = upsampleProg_.emplace(
                name, std::make_shared<const std::vector<PatNode>>(std::move(prog))).first;
        }
        // The closure evaluates the program at each queried wavelength, exactly like the
        // built-in upsamplers evaluate their own fits — deliberately NOT pre-tabulated.
        // A user upsampler is free to be a narrow emission line or any other sharp
        // feature, and baking it to a fixed grid here would quietly band-limit it; the
        // renderer already tabulates spectra where it needs to (the device tables), at a
        // resolution it chooses.
        //
        // Captures are all by value and own their targets, so the result is independent
        // of this Builder: `prog` and `specs` are shared_ptrs, and `specSelf` points at
        // the shared vector rather than at the loader.
        auto prog  = pit->second;
        auto specs = upsampleSpecs_;
        Vec3 col = c;
        return [prog, specs, col](double w) -> double {
            PatCtx q;
            q.x = col.x; q.y = col.y; q.z = col.z;   // r, g, b  (see PatVarMode)
            q.u = w;                                 // w = wavelength, nm
            q.specFn  = &Builder::specSampleThunk_;
            q.specSelf = specs.get();
            double v = patternEval(prog->data(), (int)prog->size(), q);
            return std::isfinite(v) ? v : 0.0;
        };
    }

    // §3.3 material application. `albedoDefault_` is the per-material fallback for the
    // named input `a` — the one input with NO per-hit intrinsic, so an unbound `a` has
    // to be resolved at LOAD time (mirrors loom's Material.albedo_default, same 1.0
    // default). Kept loader-side rather than on Material because Material is uploaded
    // to the device and `a` never survives past load. `applyCache_` memoises
    // "<matIdx>(<args>)" -> materialised index so one application shared by N objects
    // builds ONE material.
    std::unordered_map<int, double>      albedoDefault_;
    std::unordered_map<std::string, int> applyCache_;

    std::unordered_map<std::string, int> textureIndex_;   // texture name -> Scene::textures index
    std::unordered_map<std::string, int> patternIndex_;   // pattern name -> Scene::patterns index

    // Generated-block name (`__arrN`) -> the AUTHOR-facing site that produced it.
    // `desugarArrays` mints anonymous `grid`/`pattern` blocks the author never named, so
    // any error raised while BUILDING one must be re-attributed: a message about
    // `pattern '__arr3'` names a symbol that appears nowhere in the scene file. Populated
    // by `desugarOne`, consulted by `genWho` below.
    std::unordered_map<std::string, std::string> genSite_;
    // "pattern 'foo'" for an authored block; "line 12: `reflect`: the inline array literal"
    // for a generated one. Every fail() that can fire on a generated block goes through it.
    std::string genWho(const char* kind, const std::string& name) const {
        auto it = genSite_.find(name);
        if (it != genSite_.end()) return it->second;
        return std::string(kind) + " '" + name + "'";
    }

    // Texture scope for `tex:<name>(u, v)` samples inside a pattern expression. Passed
    // to compilePatternExpr ONLY at value sites that are evaluated with a shading
    // context (material / pattern / record-driver expressions); leaving it off at the
    // others (implicit field formulas, medium density/ior, load-time constant sites)
    // is what turns an unperformable sample into a clear compile error. Resolution
    // reads textureIndex_, which Pass 1b fills before patterns / records / materials
    // are built — so file order does not matter for those. The one ordering rule is
    // texture-samples-texture: a procedural `texture { rgb "…" }` bakes DURING Pass
    // 1b, so it can only sample textures declared ABOVE it (and never itself, which
    // therefore fails cleanly as "unknown texture" rather than recursing).
    static int texScopeThunk_(const void* self, const char* name) {
        const auto& idx = static_cast<const Builder*>(self)->textureIndex_;
        auto it = idx.find(name);
        return (it == idx.end()) ? -1 : it->second;
    }
    PatTexScope texScope_{ this, &Builder::texScopeThunk_ };

    // N-D table scope for `grid:<name>(c0, …)` and `scatter:<name>(c0, …)` samples
    // inside a pattern expression. Same deal as texScope_, with one extra job: it also
    // reports the table's DIMENSIONALITY, because the call arity is a property of the
    // table itself (a 2-D grid takes two coordinates), not of the function name — so
    // the compiler can only check the argument count once the name resolves. Filled by
    // the data pass, which runs before textures/patterns/records, so authoring order
    // doesn't matter for those.
    std::unordered_map<std::string, int> gridIndex_;         // name -> Scene::grids index
    std::unordered_map<std::string, int> scatterIndex_;      // name -> Scene::scatters index
    const std::vector<PatGrid>*    gridsRef_    = nullptr;   // -> L.scene.grids    (ndim report)
    const std::vector<PatScatter>* scattersRef_ = nullptr;   // -> L.scene.scatters (ndim report)
    static int tableScopeThunk_(const void* self, PatTableKind kind, const char* name, int* ndim) {
        const Builder* bl = static_cast<const Builder*>(self);
        if (kind == PatTableKind::Grid) {
            auto it = bl->gridIndex_.find(name);
            if (it == bl->gridIndex_.end()) return -1;
            if (ndim && bl->gridsRef_ && it->second < (int)bl->gridsRef_->size())
                *ndim = (*bl->gridsRef_)[it->second].ndim;
            return it->second;
        }
        auto it = bl->scatterIndex_.find(name);
        if (it == bl->scatterIndex_.end()) return -1;
        if (ndim && bl->scattersRef_ && it->second < (int)bl->scattersRef_->size())
            *ndim = (*bl->scattersRef_)[it->second].ndim;
        return it->second;
    }
    PatTableScope tableScope_{ this, &Builder::tableScopeThunk_ };
    // The frame's time `t` (FTSL-TIME 36a): in scope in every expression the render evaluates --
    // an isosurface's `function`, a `pattern` and the material slots and record bindings that
    // take an expression, a medium's density and ior. Each sub-expression of `t` alone is
    // registered with the scene as a time program (Scene::addTimeProgram), valued at once at the
    // scene's time, so what the load makes from the field (a Lipschitz estimate, a majorant)
    // is made at that time. Out of scope: a value the load evaluates once (a camera scalar, a
    // light's power, a procedural texture's bake, an upsampler), which is FTSL-TIME 36b's.
    static int timeScopeThunk_(void* self, const PatNode* prog, int n) {
        Builder* bl = static_cast<Builder*>(self);
        if (!bl->loadedRef_) return -1;
        // A time program is valued the moment it is registered, mid-load: an `sdf` it sampled
        // would not be baked yet (and its value would not be the device's, which folds later).
        if (!bl->rejectUnbakedSdf(std::vector<PatNode>(prog, prog + n), "a sub-expression of `t`",
                                  "a sub-expression of `t` alone"))
            return -1;
        return bl->loadedRef_->scene.addTimeProgram(prog, n);
    }
    PatTimeScope timeScope_{ this, &Builder::timeScopeThunk_ };
    std::unordered_map<std::string, int> recordIndex_;    // record name  -> Scene::records index
    const std::vector<Record>* records_ = nullptr;        // -> L.scene.records (set in build; for record refs at value sites)
    // -> the Loaded being built. Needed by materialPropRef, which reaches value sites
    // (evalSpectrum / dblOf / bindScalarPattern) that were never handed a `Loaded&`,
    // yet may APPEND to Scene::mats and Scene::patterns via applyMaterial. Deliberately a
    // pointer to the owner, never to an element: the vectors reallocate.
    Loaded* loadedRef_ = nullptr;
    std::unordered_map<std::string, Spectrum> spdFileCache_; // path -> loaded measured SPD

    // Named-object registries for `medium { bounds { object "name" } }` resolution.
    // Populated by the geometry builders during Pass 3; read by addMedium afterwards.
    struct NamedSphere { Vec3 center; double radius; };
    std::unordered_map<std::string, NamedSphere> sphereByName_;   // named sphere -> world center/radius
    std::unordered_map<std::string, int>         implicitByName_; // named isosurface -> Scene::implicits index
    std::unordered_map<std::string, Aabb>        meshAabbByName_; // named mesh -> world AABB
    // Named world-triangle ranges, for `fur { on "name" }` to scatter roots over. Filled
    // by quad/triangle/mesh (anything that appends to Scene::tris under a name) — a
    // superset of meshGroups, which only mesh blocks create. Read by the deferred fur
    // sweep, which runs BEFORE stripShapeOnlyMeshes, so a `mesh { shape_only yes }` scalp
    // can grow a coat and then vanish from the render.
    std::unordered_map<std::string, std::pair<size_t, size_t>> triRangeByName_;
    // Named curves, FLATTENED to their strands (world metres), so a later `curve "name"`
    // child can reuse one by reference and `fur { guides "name" }` can interpolate it.
    // A named curve registers whether or not it is rendered: without a `material` it is
    // a definition only (0.326.0).
    // `curveByName_` holds a named curve's strands in the frame they were AUTHORED in (unit-
    // converted, no group transform): what a later `curve "name"` reference takes, adding its
    // own node's transform exactly once. `curveWorldByName_` holds the same strands with the
    // defining node's transform applied: what `fur { guides "name" }` reads, since a groom
    // lives in world space. (Applying a group's transform at the leaves AND again at each
    // reference compounded it once per reference level -- 0.328.2.)
    std::unordered_map<std::string, std::vector<CurveStrand>> curveByName_;
    std::unordered_map<std::string, std::vector<CurveStrand>> curveWorldByName_;
    // For Loaded::hairCurves: the records a flatten pass produced (their strands are LOCAL until
    // addCurve applies the node's transform), each named node's level, and the level of the
    // last node flattened (so a parent can take the max over inline, unnamed children too).
    std::vector<Loaded::HairCurveInfo>   hairRecs_;
    std::unordered_map<std::string, int> curveLevel_;
    int                                  lastLevel_ = 0;
    std::unordered_map<std::string, int>         blasIndex_;      // mesh_asset name -> Scene::blasList index
    // `mesh { shape_only yes }` groups (indices into Scene::meshGroups), removed from
    // Scene::tris by stripShapeOnlyMeshes() once the deferred medium sweep has read them.
    std::vector<size_t>                          shapeOnlyGroups_;

    double L_ = 1.0;              // authored length -> internal metres
    double binWidth_ = 1.0;      // spectral sampling bin width (nm)

    // Scale an authored position/length into internal (metre) units.
    Vec3 P(const Vec3& v) const { return v * L_; }
    double Len(double d) const { return d * L_; }

    void fail(const std::string& m) { if (err.empty()) err = m; }

    // Cooperative `ftrace -stop` / Ctrl-C during scene load. The long per-asset passes
    // (per-texel spectral upsampling, environment integration) abandon at ft::parallelFor's
    // chunk cursor; this covers the loader's own SERIAL stretches by polling between
    // top-level blocks, so a stop lands between assets instead of waiting for whichever
    // mesh/voxelization is in flight to finish the entire scene. Reported as a load
    // failure, which is what it is: the caller must not render a partly-built scene.
    bool stopped() {
        if (!ft::stopRequested()) return false;
        fail("scene load stopped by request");
        return true;
    }

    int matId(const std::string& name) {
        auto it = matIndex_.find(name);
        if (it == matIndex_.end()) { fail("unknown material '" + name + "'"); return 0; }
        return it->second;
    }

    // Map a slot keyword to its RecSlot id, or -1 if it isn't a record-fillable slot.
    static int recSlotId(const std::string& name) {
        if (name == "reflect")   return REC_SLOT_REFLECT;
        if (name == "roughness") return REC_SLOT_ROUGHNESS;
        return -1;
    }

    // Install one slot binding, applying last-write-wins: drop any existing binding for
    // the same slot first (so a later `from`/assignment overrides an earlier one).
    static void setBinding(Material& m, const RecBinding& rb) {
        auto& v = m.recBindings;
        v.erase(std::remove_if(v.begin(), v.end(),
                               [&](const RecBinding& e) { return e.slot == rb.slot; }),
                v.end());
        v.push_back(rb);
    }

    // Apply `from R(drv)`: bind every slot whose name matches a channel of record
    // `recIdx` (the kind must match the slot — reflect wants a Spectrum channel,
    // roughness a Scalar channel), each sampled at the shared driver `drv`. Lenient:
    // an unmatched channel is ignored, an unfilled slot keeps its constant.
    static void applyFrom(Material& m, int recIdx, const std::vector<PatNode>& drv,
                          const Record& rec) {
        int ci = rec.channelIndex("reflect");
        if (ci >= 0 && rec.channels[ci].kind == ChanKind::Spectrum) {
            RecBinding rb; rb.slot = REC_SLOT_REFLECT; rb.recordIndex = recIdx;
            rb.channel = ci; rb.driver = drv; setBinding(m, rb);
        }
        int ri = rec.channelIndex("roughness");
        if (ri >= 0 && rec.channels[ri].kind == ChanKind::Scalar) {
            RecBinding rb; rb.slot = REC_SLOT_ROUGHNESS; rb.recordIndex = recIdx;
            rb.channel = ri; rb.driver = drv; setBinding(m, rb);
        }
    }

    // Synthesize a record-driven material (§records §2.2): a default (diffuse) material
    // whose slots are filled per-hit by record `recIdx` sampled at driver `driverExpr`
    // (the inline `material R(driver)` form — equivalent to a lone `from R(driver)`).
    // Returns the new material's index in Scene::mats, or -1 on error.
    int buildRecordMaterial(int recIdx, const std::string& driverExpr, Loaded& L) {
        Material m;   // default type: diffuse
        m.reflect = constantSpectrum(0.75);
        std::vector<PatNode> drv;
        std::string cerr;
        if (!compilePatternExpr(driverExpr, drv, cerr, /*allowProgress=*/false, &texScope_,
                                &tableScope_, /*allowA=*/true, PatVarMode::Surface, nullptr, &timeScope_)) {
            fail("record material driver '" + driverExpr + "': " + cerr);
            return -1;
        }
        applyFrom(m, recIdx, drv, L.scene.records[recIdx]);
        int id = (int)L.scene.mats.size();
        L.scene.mats.push_back(std::move(m));
        return id;
    }

    // ===================== §3.3 materials as parameterized bundles ==============
    // A material is a bundle of slot->expression bindings, and is itself a FUNCTION:
    // its free-input set is the union of its slots' free inputs. Applying it at a use
    // site — `material gold(u=v, a=1)` — binds those inputs across the whole bundle at
    // once (TODO-completed.md 10.3 §3.3), which is §3.2's per-property rebinding lifted to
    // bundle granularity.
    //
    // Implemented as BINDING BY SUBSTITUTION. Every slot program is POSTFIX, so a
    // variable node pushes exactly one value and so does a well-formed argument
    // program: binding is a pure splice (patternSubstitute). No environment, no
    // closure, no runtime indirection — an applied material is just another Material,
    // so the device upload, the CPU evaluator and every sampler stay untouched. That
    // is what keeps the feature additive: a material nobody applies is bit-identical
    // to before, and `applyMaterial` returns the ORIGINAL index for a no-op call.

    // The material's free-input set: the union of the inputs read by its pattern slots
    // and by its record bindings' drivers, in order of first use (so diagnostics list
    // inputs the way the author wrote them). Its slots are Material::patSlots (scene.h).
    static void materialFreeInputs(const Material& m, const Loaded& L,
                                   std::vector<PatOp>& out) {
        out.clear();
        for (int pi : m.patSlotValues())
            if (pi >= 0 && pi < (int)L.scene.patterns.size())
                patternCollectVars(L.scene.patterns[pi].nodes, out);
        for (const RecBinding& rb : m.recBindings) patternCollectVars(rb.driver, out);
    }
    // Every variable the material's shading reads at a hit: its free inputs (materialFreeInputs) and the
    // expressions of the record stops its bindings sample, which a hit evaluates too (a `cavity` or `curv` in a
    // stop needs the probe or the Hessian as one in a slot does). Not an application's inputs: a record is shared,
    // and an application binds what the material holds alone.
    static void materialReadVars(const Material& m, const Loaded& L, std::vector<PatOp>& out) {
        materialFreeInputs(m, L, out);
        for (const RecBinding& rb : m.recBindings) {
            if (rb.recordIndex < 0 || rb.recordIndex >= (int)L.scene.records.size()) continue;
            const Record& rec = L.scene.records[(size_t)rb.recordIndex];
            if (rb.channel < 0 || rb.channel >= (int)rec.channels.size()) continue;
            const RecChannel& ch = rec.channels[(size_t)rb.channel];
            for (size_t k = 0; k < ch.stops.size(); ++k)
                if (rb.selStop < 0 || (size_t)rb.selStop == k) patternCollectVars(ch.stops[k].expr, out);
        }
    }

    // An argument list MAY contain spaces (`f(0.5*u + 0.5*v)`, `gold(a=1, u=v)`): the
    // shared grammar lexes a balanced paren group as part of one WORD, so the value is
    // no longer truncated at the first space. Reaching a "missing ')'" now means the
    // parens really are unbalanced — say so plainly.
    static std::string parenHint(const std::string& raw) {
        if (raw.find(')') != std::string::npos) return "";
        return " — the parentheses are unbalanced (a group must close on the same line)";
    }

    // The fallback value of the named input `a` for material `matIdx` — its authored
    // `albedo_default <x>`, or 1.0.
    double albedoDefaultFor(int matIdx) const {
        auto it = albedoDefault_.find(matIdx);
        return (it == albedoDefault_.end()) ? 1.0 : it->second;
    }

    static std::string trimWs(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && isspace((unsigned char)s[a])) ++a;
        while (b > a && isspace((unsigned char)s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    // Split a material application's argument text into (name, expr) pieces; an empty
    // name means a POSITIONAL argument. Uses the same delimiter ladder as record stops
    // (§3.1) — a top-level comma and a run of whitespace are equally valid separators,
    // so `gold(u=v, a=1)` and `gold(u=v a=1)` are identical. `(` `)` and `[` `]` nest,
    // so an argument may itself be a call.
    //
    // Boundaries are found from the `=` signs rather than from the whitespace, because
    // an argument is an ARBITRARY EXPRESSION that may contain spaces (`gold(u = v * 2)`).
    // Every top-level `=` starts a named argument whose name is the identifier just to
    // its left, so the argument begins at that identifier. This is unambiguous: the
    // pattern language has NO comparison operators, so a top-level `=` can only ever
    // mean a binding and never continues an expression.
    bool parseBindArgs(const std::string& text,
                       std::vector<std::pair<std::string, std::string>>& out,
                       std::string& e) {
        out.clear();
        const size_t n = text.size();
        auto isIdent  = [](char c) { return isalnum((unsigned char)c) || c == '_'; };
        auto isIdent0 = [](char c) { return isalpha((unsigned char)c) || c == '_'; };

        std::vector<size_t> starts;      // where each argument begins
        starts.push_back(0);
        int depth = 0;
        for (size_t i = 0; i < n; ++i) {
            char c = text[i];
            if (c == '(' || c == '[') { ++depth; continue; }
            if (c == ')' || c == ']') {
                if (--depth < 0) { e = "unbalanced ')' in argument list"; return false; }
                continue;
            }
            if (depth) continue;
            if (c == ',') { starts.push_back(i + 1); continue; }
            if (c != '=') continue;
            size_t j = i;                                   // back over spaces before `=`
            while (j > 0 && isspace((unsigned char)text[j - 1])) --j;
            size_t k = j;                                   // back over the input name
            while (k > 0 && isIdent(text[k - 1])) --k;
            if (k == j)          { e = "'=' with no input name on its left"; return false; }
            if (!isIdent0(text[k])) {
                e = "invalid input name '" + text.substr(k, j - k) + "'"; return false;
            }
            starts.push_back(k);
        }
        if (depth) { e = "unbalanced '(' in argument list"; return false; }

        std::sort(starts.begin(), starts.end());
        starts.erase(std::unique(starts.begin(), starts.end()), starts.end());
        for (size_t s = 0; s < starts.size(); ++s) {
            size_t b = starts[s], en = (s + 1 < starts.size()) ? starts[s + 1] : n;
            std::string seg = trimWs(text.substr(b, en - b));
            if (!seg.empty() && seg.back() == ',') seg = trimWs(seg.substr(0, seg.size() - 1));
            if (seg.empty()) continue;
            // A named piece always carries its `=` at top level (that `=` is what cut here).
            size_t eq = std::string::npos;
            int d = 0;
            for (size_t i = 0; i < seg.size(); ++i) {
                char c = seg[i];
                if (c == '(' || c == '[') ++d;
                else if (c == ')' || c == ']') --d;
                else if (c == '=' && d == 0) { eq = i; break; }
            }
            if (eq == std::string::npos) { out.emplace_back(std::string(), seg); continue; }
            std::string nm = trimWs(seg.substr(0, eq)), ex = trimWs(seg.substr(eq + 1));
            if (nm.empty()) { e = "'=' with no input name on its left"; return false; }
            if (ex.empty()) { e = "input '" + nm + "' bound to an empty expression"; return false; }
            out.emplace_back(nm, ex);
        }
        return true;
    }

    // Apply material `matIdx` at a use site, binding its named inputs. Clones the
    // material, splices each argument program into every slot that reads the bound
    // input, resolves any still-free `a` (albedo — the one input with no per-hit
    // intrinsic) to the material's `albedo_default`, and returns the new index.
    // Returns `matIdx` UNCHANGED when the application binds nothing, so an ordinary
    // use costs nothing. Results are memoised on (material, argument text) so
    // `gold(u=v)` shared by 500 spheres builds ONE material, not 500.
    int applyMaterial(int matIdx, const std::string& argText, Loaded& L) {
        std::string key = std::to_string(matIdx) + "(" + trimWs(argText) + ")";
        auto cit = applyCache_.find(key);
        if (cit != applyCache_.end()) return cit->second;

        std::vector<std::pair<std::string, std::string>> args;
        std::string e;
        if (!parseBindArgs(argText, args, e)) {
            fail("material application '" + argText + "': " + e); return -1;
        }
        std::vector<PatOp> freeIn;
        materialFreeInputs(L.scene.mats[matIdx], L, freeIn);

        std::vector<PatBind> binds;
        auto alreadyBound = [&](PatOp v) {
            for (const PatBind& b : binds) if (b.var == v) return true;
            return false;
        };
        // NAMED arguments are resolved first, whatever order they were written in, so a
        // positional argument sees only the inputs still unbound — loom's
        // `free_inputs() - set(binds)` rule (Material.apply, tools/loom/loom/scene.py).
        // That makes `gold(0.5, a=1)` legal for a two-input bundle: `a` is taken by name,
        // leaving exactly one free input for the positional.
        std::vector<std::pair<std::string, std::string>> ordered;
        for (auto& a : args) if (!a.first.empty()) ordered.push_back(a);
        size_t nPositional = 0;
        for (auto& a : args) if (a.first.empty()) { ordered.push_back(a); ++nPositional; }
        if (nPositional > 1) {
            fail("material application '" + argText +
                 "': at most one positional argument (bind the rest by name)");
            return -1;
        }
        for (auto& a : ordered) {
            PatOp var;
            if (a.first.empty()) {
                // Positional. Fragile with several inputs, so §3.3 allows it only when
                // exactly one input is still free (matching `RECORD(driver)`).
                std::vector<PatOp> rest;
                for (PatOp v : freeIn) if (!alreadyBound(v)) rest.push_back(v);
                if (rest.size() != 1) {
                    std::string names;
                    for (size_t i = 0; i < rest.size(); ++i)
                        names += (i ? ", " : "") + std::string(varName(rest[i]));
                    fail("material application '" + argText + "': a positional argument "
                         "needs exactly one still-free input, but there are " +
                         std::to_string(rest.size()) +
                         (rest.empty() ? "" : " (" + names + ")") +
                         " — bind by name");
                    return -1;
                }
                var = rest[0];
            } else if (!varOp(a.first, var)) {
                fail("material application '" + argText + "': '" + a.first +
                     "' is not a bindable input"); return -1;
            }
            if (alreadyBound(var)) {
                fail("material application '" + argText + "': input '" +
                     std::string(varName(var)) + "' bound twice"); return -1;
            }
            // The RHS is evaluated in the CONSUMER's scope, so `a` is not in scope here
            // (the consumer is geometry, which has no albedo to offer).
            PatBind pb; pb.var = var;
            std::string cerr;
            if (!compilePatternExpr(a.second, pb.repl, cerr, /*allowProgress=*/false,
                                    &texScope_, &tableScope_, /*allowA=*/false, PatVarMode::Surface, nullptr, &timeScope_)) {
                fail("material application '" + argText + "': binding '" +
                     std::string(varName(var)) + "=" + a.second + "': " + cerr);
                return -1;
            }
            binds.push_back(std::move(pb));
        }

        // `a` is the one named input with NO per-hit intrinsic, so an unbound `a` must
        // be resolved at LOAD time or it would silently read 0. Fall back to the
        // material's `albedo_default` (mirrors loom's Material.albedo_default).
        bool aFree = false;
        for (PatOp v : freeIn) if (v == PatOp::VarA) { aFree = true; break; }
        if (aFree && !alreadyBound(PatOp::VarA)) {
            PatBind pb; pb.var = PatOp::VarA;
            PatNode nd; nd.op = PatOp::Const; nd.a = albedoDefaultFor(matIdx);
            pb.repl.push_back(nd);
            binds.push_back(std::move(pb));
        }
        if (binds.empty()) { applyCache_[key] = matIdx; return matIdx; }

        Material m = L.scene.mats[matIdx];
        for (int* pi : m.patSlots()) {
            if (*pi < 0 || *pi >= (int)L.scene.patterns.size()) continue;
            const std::vector<PatNode>& src = L.scene.patterns[*pi].nodes;
            bool touched = false;
            for (const PatBind& b : binds) if (patternUsesVar(src, b.var)) { touched = true; break; }
            if (!touched) continue;                      // share the original program
            Pattern np; np.nodes = patternSubstitute(src, binds);
            *pi = (int)L.scene.patterns.size();
            L.scene.patterns.push_back(std::move(np));
        }
        for (RecBinding& rb : m.recBindings) rb.driver = patternSubstitute(rb.driver, binds);

        int id = (int)L.scene.mats.size();
        L.scene.mats.push_back(std::move(m));
        applyCache_[key] = id;
        return id;
    }

    // Resolve a geometry block's `material` field to a Scene::mats index. Accepts both
    // a plain material name and the inline record form `RECORD(driver)` (§2.2). Sets
    // `err` (via fail) and returns -1 on any problem; if the field is absent, fails
    // with "<geom> needs a material". `optional` suppresses the absent-field error and
    // returns -1 silently (for an optional per-instance override).
    int matFieldId(const Block& b, Loaded& L, const char* geom, bool optional = false) {
        const Stmt* s = find(b, "material");
        if (!s || s->val.words.empty()) {
            if (!optional) fail(std::string(geom) + " needs a material");
            return -1;
        }
        // Reconstruct the raw field text (a spaced driver expression spans >1 token).
        std::string raw = s->val.words[0];
        for (size_t k = 1; k < s->val.words.size(); ++k) raw += " " + s->val.words[k];
        size_t lp = raw.find('(');
        if (lp != std::string::npos) {
            std::string name = raw.substr(0, lp);
            auto rit = recordIndex_.find(name);
            if (rit != recordIndex_.end()) {
                size_t rp = raw.rfind(')');
                if (rp == std::string::npos || rp <= lp) {
                    fail("record material '" + raw + "': missing ')'" + parenHint(raw));
                    return -1;
                }
                std::string driver = raw.substr(lp + 1, rp - lp - 1);
                return buildRecordMaterial(rit->second, driver, L);
            }
            // Not a record: a §3.3 material application, `gold(u=v, a=1)`.
            auto mit = matIndex_.find(trimWs(name));
            if (mit != matIndex_.end()) {
                size_t rp = raw.rfind(')');
                if (rp == std::string::npos || rp <= lp) {
                    fail("material application '" + raw + "': missing ')'" + parenHint(raw));
                    return -1;
                }
                return applyMaterial(mit->second, raw.substr(lp + 1, rp - lp - 1), L);
            }
        }
        int id = lookupMaterial(raw, L);
        if (id < 0) { fail("unknown material '" + raw + "'"); return -1; }
        return id;
    }

    // Resolve a plain material NAME to a usable Scene::mats index. Every by-name
    // reference goes through here so that a material with a free `a` resolves it to
    // its `albedo_default` exactly once (applyMaterial memoises the empty application),
    // instead of silently reading 0. Returns -1 if the name is unknown.
    int lookupMaterial(const std::string& name, Loaded& L) {
        auto it = matIndex_.find(name);
        if (it == matIndex_.end()) return -1;
        return applyMaterial(it->second, "", L);
    }

    // ---- §3.2 per-property access: `MATERIAL.slot` / `MATERIAL.slot(args)` -------
    // The value of ONE property of an already-declared material, readable at any value
    // site that takes that property's type. `gold.reflect` reads the slot with every
    // named input at its default; `gold.reflect(u=v)` / `gold.reflect(a=0.3)` rebinds
    // first. Rebinding goes through `applyMaterial`, so it is the *same* machinery §3.3
    // uses at a geometry `material` field — including the `a` -> `albedo_default`
    // fallback and the (material, argtext) memo, so `gold.reflect(u=v)` written in five
    // places builds one applied material, not five.
    //
    // WHY THE SLOT KEYWORD IS THE HANDLE. §3.2 writes a property as `<type/slot keyword>
    // ["name"] = <value>` and makes the quoted name OPTIONAL, because the slot keyword
    // alone already binds the property to its slot; the name exists only to mint an
    // external dot-handle. ftrace properties are spelled with the slot keyword and have
    // never carried a quoted name — every ftrace property is already anonymous, so the
    // "naming is optional" arm is the ftrace status quo, vacuously. With no names to use
    // as handles, the handle here IS the slot keyword: `gold.reflect`, `gold.roughness`.
    struct MatProp {
        bool        ok       = false;                    // resolved (false => fail() was set)
        bool        spectral = false;                    // spectral slot (else scalar)
        Spectrum    spec     = constantSpectrum(0.0);
        double      scalar   = 0.0;
        int         pat      = -1;                       // companion per-hit pattern, or -1
        std::string slot;
    };

    // ---- a table sampled DIRECTLY at a value site --------------------------------
    // `roughness grid:bumps(u,v)`, `reflect scatter:swatch(u,v)` — the NAMED counterpart
    // of an inline array literal, and the same thing semantically: an inline `[0 1](u)`
    // desugars to exactly this expression wrapped in an anonymous `pattern`, so the two
    // spellings must produce the same binding. That symmetry is the whole feature; the
    // workaround it retires is writing the one-line `pattern` wrapper by hand.
    //
    // A value site is NOT an expression site, which is why this needs code at all: ftrace's
    // expression compiler has always read `grid:name(args)` as a call, but only *inside* a
    // pattern body. At a value site the token previously reached the spectrum reader and
    // died as "unrecognized spectrum expression".
    //
    // The **scoped** spelling is the one accepted, deliberately. A bare `ramp(u)` at a value
    // site already means "apply the material `ramp`" (§7.6 bundles), so accepting it for
    // tables too would make the meaning depend on which namespace happens to hold the name —
    // and a scene could change meaning by gaining a material. `grid:` / `scatter:` cannot
    // collide with that.
    //
    // Returns the new pattern's index, or -1 with fail() already set. Callers test the
    // prefix themselves (it is two string compares) so that each can phrase its own
    // refusal when its slot has nowhere to put a per-hit value.
    static bool isTableCallHead(const std::string& t) {
        return t.rfind("grid:", 0) == 0 || t.rfind("scatter:", 0) == 0;
    }
    int tableCallPattern(const std::string& tok, const std::string& who) {
        if (!loadedRef_) {                    // no scene to append the pattern to
            fail(who + ": `" + tok + "` cannot be used here");
            return -1;
        }
        const bool isGrid = (tok[0] == 'g');
        const std::string kind = isGrid ? "grid" : "scatter";
        // The call is required for the same reason an array literal's is: a table is a
        // function of its coordinates, and a slot holds a value, so naming one without
        // saying where it is read is incomplete rather than defaulted. Refusing beats
        // inventing `(u)`, which would silently pick an axis for a 2-D table.
        if (tok.find('(') == std::string::npos || tok.back() != ')') {
            fail(who + ": `" + tok + "` names a " + kind + " but does not sample it — a "
                 "table is read AT coordinates, so write `" + tok + "(u)`, one coordinate "
                 "per axis (`" + tok + "(u,v)` for a 2-D table)");
            return -1;
        }
        Pattern p;
        std::string perr;
        // `a` is allowed for the same reason a named `pattern` block allows it: the axis can
        // be left free here and rebound where the material is USED (`mat(a=u)`), which is
        // exactly the deferral route an inline literal spells `[0 1](a)`.
        if (!compilePatternExpr(tok, p.nodes, perr, false, &texScope_,
                                &tableScope_, /*allowA=*/true, PatVarMode::Surface, nullptr, &timeScope_)) {
            fail(who + " `" + tok + "`: " + perr);
            return -1;
        }
        Loaded& L = *loadedRef_;
        L.scene.patterns.push_back(std::move(p));
        return (int)L.scene.patterns.size() - 1;
    }

    // Recognise + resolve. Returns FALSE when `tok` is not this form at all (the caller
    // falls through to its other spellings); TRUE when it was recognised, in which case
    // `out` is filled or `fail()` has been set. Deliberately keyed on "the head names a
    // known MATERIAL", exactly like the record refs below key on "names a known record",
    // so the two dotted forms never contend: a name cannot be both.
    bool materialPropRef(const std::string& tok, MatProp& out) {
        if (!loadedRef_) return false;
        Loaded& L = *loadedRef_;
        size_t dot = tok.find('.');
        if (dot == std::string::npos || dot == 0) return false;
        std::string head = tok.substr(0, dot);
        // Records win a name clash, so `R.chan` keeps meaning the shipped record ref at
        // EVERY value site — including the ones (bindScalarPattern) that reach materials
        // before records. Without this, declaring a material named after a record would
        // silently change what an existing scene's `R.chan` resolves to.
        if (recordIndex_.count(head)) return false;
        auto mit = matIndex_.find(head);
        if (mit == matIndex_.end()) return false;        // not a material -> not our form
        // `slot` or `slot(args)`; the arg list may contain spaces (balanced-paren lexing).
        std::string rest = tok.substr(dot + 1), slot = trimWs(rest), args;
        size_t lp = rest.find('(');
        if (lp != std::string::npos) {
            size_t rp = rest.rfind(')');
            if (rp == std::string::npos || rp <= lp) {
                fail("material property '" + tok + "': missing ')'" + parenHint(tok)); return true;
            }
            std::string tail = trimWs(rest.substr(rp + 1));
            if (!tail.empty()) {
                fail("material property '" + tok + "': unexpected '" + tail + "' after ')'"); return true;
            }
            slot = trimWs(rest.substr(0, lp));
            args = rest.substr(lp + 1, rp - lp - 1);
        }
        if (slot.empty()) { fail("material property '" + tok + "': no property after '.'"); return true; }

        int src = applyMaterial(mit->second, args, L);   // -1 => applyMaterial already failed
        if (src < 0 || src >= (int)L.scene.mats.size()) return true;
        const Material& sm = L.scene.mats[src];
        out.slot = slot;
        // A record-DRIVEN slot has no load-time value at all: the constant sitting in the
        // field is a placeholder the per-hit record sampler overwrites. Reading it would
        // hand the consumer a number the source material never actually uses.
        auto recDriven = [&](int recSlot) {
            for (const RecBinding& rb : sm.recBindings) if (rb.slot == recSlot) return true;
            return false;
        };
        auto refuseRec = [&](int recSlot) {
            if (!recDriven(recSlot)) return false;
            fail("material property '" + tok + "': '" + head + "." + slot + "' is driven by a "
                 "record, so it has no load-time value — reference the record channel "
                 "directly instead");
            return true;
        };
        // Likewise a texture-bound slot: the value is an image sampled at the hit UV, and
        // a property reference carries a spectrum + a pattern, not a texture binding.
        auto refuseTex = [&](int tex) {
            if (tex < 0) return false;
            fail("material property '" + tok + "': '" + head + "." + slot + "' is bound to a "
                 "texture, which a property reference cannot carry — bind the texture at "
                 "the use site instead");
            return true;
        };
        if (slot == "reflect") {
            if (refuseRec(REC_SLOT_REFLECT) || refuseTex(sm.reflectTex)) return true;
            out.spectral = true; out.spec = sm.reflect;  out.pat = sm.reflectPat;
        } else if (slot == "transmit") {
            out.spectral = true; out.spec = sm.transmit; out.pat = sm.transmitPat;
        } else if (slot == "emit") {
            out.spectral = true; out.spec = sm.emit;     out.pat = sm.emitPat;
        } else if (slot == "ior") {
            out.spectral = true; out.spec = sm.ior;
        } else if (slot == "absorb") {
            out.spectral = true; out.spec = sm.absorb;
        } else if (slot == "roughness") {
            if (refuseRec(REC_SLOT_ROUGHNESS) || refuseTex(sm.roughnessTex)) return true;
            out.scalar = sm.roughness;      out.pat = sm.roughnessPat;
        } else if (slot == "film_thickness") {
            if (refuseTex(sm.filmThicknessTex)) return true;
            out.scalar = sm.filmThickness;  out.pat = sm.filmThicknessPat;
        } else if (slot == "film_ior") {
            out.spectral = true; out.spec = sm.filmIor;
        } else if (slot == "groove_spacing") {
            out.scalar = sm.grooveSpacing;
        } else if (slot == "yield") {
            out.scalar = sm.fluoYield;
        } else {
            fail("material property '" + tok + "': material '" + head + "' has no property '" +
                 slot + "' (spectral: reflect, transmit, emit, ior, absorb, film_ior; scalar: "
                 "roughness, film_thickness, groove_spacing, yield)");
            return true;
        }
        out.ok = true;
        return true;
    }

    // Combine two per-hit scalar patterns into one. Both spellings a pattern index can
    // arrive from — the source slot of a property reference, a slot's own pattern, and the
    // consumer's `<slot>_map` — mean "a multiplier on whatever the slot otherwise evaluates
    // to", and a slot's multiplier is clamped to [0,1] (slotPatMul), so the composition is
    // the product of the two clamped: two negative factors stay dark, and 4 times 0.25 is
    // 0.25, not 1. Appending `[a…, Saturate, b…, Saturate, Mul]` is valid postfix because
    // each program pushes exactly one value (the same invariant that makes §3.3's
    // substitution a pure splice). Returns the surviving index when only one is real, so
    // the common case allocates nothing.
    int composePatterns(int a, int b, Loaded& L) {
        if (a < 0) return b;
        if (b < 0) return a;
        if (a >= (int)L.scene.patterns.size() || b >= (int)L.scene.patterns.size()) return a;
        Pattern np;
        const std::vector<PatNode>& pa = L.scene.patterns[a].nodes;
        const std::vector<PatNode>& pb = L.scene.patterns[b].nodes;
        np.nodes.reserve(pa.size() + pb.size() + 3);
        PatNode sat; sat.op = PatOp::Saturate;
        np.nodes.insert(np.nodes.end(), pa.begin(), pa.end());
        np.nodes.push_back(sat);
        np.nodes.insert(np.nodes.end(), pb.begin(), pb.end());
        np.nodes.push_back(sat);
        PatNode mul; mul.op = PatOp::Mul;
        np.nodes.push_back(mul);
        int id = (int)L.scene.patterns.size();
        L.scene.patterns.push_back(std::move(np));
        return id;
    }

    // Records stage 5a: resolve a record channel reference used as a CONSTANT spectrum
    // value — `RECORD.channel[i]` (the channel's i-th stop colour) or `RECORD.channel(c)`
    // (sample the colour channel at a constant driver `c`). Accepted anywhere a spectrum
    // is read (light `spd`, top-level `spectrum`, material `reflect`/`transmit`/…).
    // Returns true if `tok` names a known record — the form was recognised, so `out` is
    // filled or `fail` is set — and false if `tok` isn't a record ref (the caller then
    // falls through to the other spectrum forms). The `(c)` driver must be a load-time
    // constant: a per-hit driver like `R.chan(u)` is a scope error at a value site (a
    // constant site publishes no per-hit variables), matching the 5a free-variable rule.
    bool recordConstSpectrumRef(const std::string& tok, Spectrum& out) {
        size_t dot = tok.find('.');
        if (dot == std::string::npos) return false;
        std::string head = tok.substr(0, dot);
        auto rit = recordIndex_.find(head);
        if (rit == recordIndex_.end()) return false;                 // not a record -> not our form
        if (!records_ || rit->second >= (int)records_->size()) return false;
        const Record& rec = (*records_)[rit->second];
        std::string rest = tok.substr(dot + 1);                      // channel[i] | channel(c) | channel
        out = constantSpectrum(0);
        auto colourChannel = [&](const std::string& chan, int& ci) -> bool {
            ci = rec.channelIndex(chan);
            if (ci < 0) { fail("record ref '" + tok + "': record '" + head + "' has no channel '" + chan + "'"); return false; }
            if (rec.channels[ci].kind != ChanKind::Spectrum) {
                fail("record ref '" + tok + "': channel '" + chan + "' is scalar, not a colour channel"); return false;
            }
            return true;
        };
        // Stop selector: `channel[i]`.
        const std::string chanName = recordRefChannel(rest);
        const char form = chanName.size() < rest.size() ? rest[chanName.size()] : '\0';  // '[', '(', none
        const size_t lb = chanName.size();
        if (form == '[') {
            size_t rb = rest.rfind(']');
            std::string idxs = (rb != std::string::npos && rb > lb) ? rest.substr(lb + 1, rb - lb - 1) : "";
            if (idxs.empty() || !isNumber(idxs)) { fail("record ref '" + tok + "': bad stop selector"); return true; }
            int ci; if (!colourChannel(rest.substr(0, lb), ci)) return true;
            const RecChannel& ch = rec.channels[ci];
            int i = (int)num(idxs);
            if (i < 0 || i >= (int)ch.stops.size()) {
                fail("record ref '" + tok + "': stop index " + idxs + " out of range (0.." +
                     std::to_string((int)ch.stops.size() - 1) + ")"); return true;
            }
            out = ch.stops[i].color;
            return true;
        }
        // Sample form: `channel(c)` with a constant driver c.
        const size_t lp = chanName.size();
        if (form == '(') {
            size_t rp = rest.rfind(')');
            if (rp == std::string::npos || rp <= lp) { fail("record ref '" + tok + "': malformed `channel(constant)`"); return true; }
            std::string cexpr = rest.substr(lp + 1, rp - lp - 1);
            int ci; if (!colourChannel(rest.substr(0, lp), ci)) return true;
            std::vector<PatNode> drv; std::string cerr;
            if (!compilePatternExpr(cexpr, drv, cerr)) { fail("record ref '" + tok + "' driver '" + cexpr + "': " + cerr); return true; }
            if (patternHasFreeVars(drv)) {
                fail("record ref '" + tok + "': driver must be a constant here — no per-hit variables "
                     "(x/y/z/u/v/…) are in scope at this value site"); return true;
            }
            PatCtx zero{};
            double c = drv.empty() ? 0.0 : patternEval(drv.data(), (int)drv.size(), zero);
            out = recSampleSpectrum(rec, rec.channels[ci], c);
            return true;
        }
        // Bare `RECORD.channel` with no selector/sample: ambiguous at a constant site.
        fail("record ref '" + tok + "': use `RECORD.channel[i]` (a stop) or `RECORD.channel(constant)` at a value site");
        return true;
    }

    // Records stage 5a (scalar sibling of recordConstSpectrumRef): resolve a record
    // channel reference used as a CONSTANT scalar value — `RECORD.channel[i]` (the
    // channel's i-th stop value) or `RECORD.channel(c)` (sample the scalar channel at a
    // constant driver `c`). Returns true if `tok` names a known record (recognised — `out`
    // filled or `fail` set) and false if it isn't a record ref (caller falls through to
    // numeric parse). Same free-variable scope rule as the spectrum path: the `(c)` driver
    // must be constant, and a stop whose expression carries per-hit variables is not a
    // constant here, so it is rejected rather than silently evaluated at a zero context.
    bool recordConstScalarRef(const std::string& tok, double& out) {
        size_t dot = tok.find('.');
        if (dot == std::string::npos) return false;
        std::string head = tok.substr(0, dot);
        auto rit = recordIndex_.find(head);
        if (rit == recordIndex_.end()) return false;                 // not a record -> not our form
        if (!records_ || rit->second >= (int)records_->size()) return false;
        const Record& rec = (*records_)[rit->second];
        std::string rest = tok.substr(dot + 1);                      // channel[i] | channel(c) | channel
        out = 0.0;
        auto scalarChannel = [&](const std::string& chan, int& ci) -> bool {
            ci = rec.channelIndex(chan);
            if (ci < 0) { fail("record ref '" + tok + "': record '" + head + "' has no channel '" + chan + "'"); return false; }
            if (rec.channels[ci].kind != ChanKind::Scalar) {
                fail("record ref '" + tok + "': channel '" + chan + "' is a colour channel, not scalar"); return false;
            }
            return true;
        };
        auto stopIsConst = [&](const RecStop& st) { return !patternHasFreeVars(st.expr); };
        // Stop selector: `channel[i]`.
        const std::string chanName = recordRefChannel(rest);
        const char form = chanName.size() < rest.size() ? rest[chanName.size()] : '\0';  // '[', '(', none
        const size_t lb = chanName.size();
        if (form == '[') {
            size_t rb = rest.rfind(']');
            std::string idxs = (rb != std::string::npos && rb > lb) ? rest.substr(lb + 1, rb - lb - 1) : "";
            if (idxs.empty() || !isNumber(idxs)) { fail("record ref '" + tok + "': bad stop selector"); return true; }
            int ci; if (!scalarChannel(rest.substr(0, lb), ci)) return true;
            const RecChannel& ch = rec.channels[ci];
            int i = (int)num(idxs);
            if (i < 0 || i >= (int)ch.stops.size()) {
                fail("record ref '" + tok + "': stop index " + idxs + " out of range (0.." +
                     std::to_string((int)ch.stops.size() - 1) + ")"); return true;
            }
            if (!stopIsConst(ch.stops[i])) {
                fail("record ref '" + tok + "': stop " + idxs + " is an expression with per-hit "
                     "variables or the frame time `t` — not a constant at this value site"); return true;
            }
            PatCtx zero{};
            const std::vector<PatNode>& e = ch.stops[i].expr;
            out = e.empty() ? 0.0 : patternEval(e.data(), (int)e.size(), zero);
            return true;
        }
        // Sample form: `channel(c)` with a constant driver c.
        const size_t lp = chanName.size();
        if (form == '(') {
            size_t rp = rest.rfind(')');
            if (rp == std::string::npos || rp <= lp) { fail("record ref '" + tok + "': malformed `channel(constant)`"); return true; }
            std::string cexpr = rest.substr(lp + 1, rp - lp - 1);
            int ci; if (!scalarChannel(rest.substr(0, lp), ci)) return true;
            const RecChannel& ch = rec.channels[ci];
            std::vector<PatNode> drv; std::string cerr;
            if (!compilePatternExpr(cexpr, drv, cerr)) { fail("record ref '" + tok + "' driver '" + cexpr + "': " + cerr); return true; }
            if (patternHasFreeVars(drv)) {
                fail("record ref '" + tok + "': driver must be a constant here — no per-hit variables "
                     "(x/y/z/u/v/…) are in scope at this value site"); return true;
            }
            for (const RecStop& st : ch.stops) {
                if (!stopIsConst(st)) {
                    fail("record ref '" + tok + "': channel '" + ch.name + "' has expression stops with "
                         "per-hit variables or the frame time `t` — not a constant curve at this value site"); return true;
                }
            }
            PatCtx zero{};
            double c = drv.empty() ? 0.0 : patternEval(drv.data(), (int)drv.size(), zero);
            out = recSampleScalar(rec, ch, c, zero);
            return true;
        }
        // Bare `RECORD.channel` with no selector/sample: ambiguous at a constant site.
        fail("record ref '" + tok + "': use `RECORD.channel[i]` (a stop) or `RECORD.channel(constant)` at a value site");
        return true;
    }

    // ---- spectrum evaluation ----
    //
    // Memo over the expression TEXT, wrapping each result in sharedSpectrum() (see
    // spectrum.h). Within one scene load a word-form spectrum expression is a pure
    // function of its text and, for a `file:` path, of the directory of the block it
    // appears in (an included part's own: Block::dir), which its key then carries -- every
    // other branch below resolves a literal, a builtin table or a `spectrum:` block (built in
    // its own block's directory) -- so returning the same object is not merely an optimisation
    // of the parse: it is what gives the RENDERER the right to know that 256 lights
    // saying `spd preset:bb4000` are one curve, and to evaluate Planck once per
    // wavelength instead of 256 times per sample. Block-form values (`table { … }`)
    // are not memoised: their identity is the block, not a string, and there is never
    // an army of them.
    std::unordered_map<std::string, Spectrum> spdMemo_;

    Spectrum evalSpectrum(const Value& v, int depth = 0) {
        if (v.block || v.words.empty()) return evalSpectrumRaw(v, depth);
        std::string key;
        for (const auto& w : v.words) {
            if (w.rfind("file:", 0) == 0) { key += assetbytes::blockDirRef(); key += '\x1e'; }
            key += w; key += '\x1f';
        }
        auto it = spdMemo_.find(key);
        if (it != spdMemo_.end()) return it->second;
        const bool hadErr = !err.empty();
        Spectrum s = sharedSpectrum(evalSpectrumRaw(v, depth));
        if (hadErr || err.empty()) spdMemo_.emplace(std::move(key), s);  // don't cache a failed parse
        return s;
    }

    Spectrum evalSpectrumRaw(const Value& v, int depth = 0) {
        if (depth > 16) { fail("spectrum reference cycle"); return constantSpectrum(0); }
        // table { λ:v … } — an inline piecewise curve. An optional `interp=cubic`
        // (monotone PCHIP, no overshoot) / `interp=linear` (default) flag among the
        // entries picks the interpolant; the rest are `λ:value` control points.
        if (v.block && v.block->type == "table") {
            std::vector<std::pair<double, double>> pairs;
            bool cubic = false;
            markAllUsed(*v.block);   // a flat `λ:value` list, not key/value statements
            for (const auto& w : v.block->words) {
                if (w.rfind("interp=", 0) == 0) { cubic = interpIsCubic(w); continue; }
                auto p = w.find(':');
                double lamv = 0.0, val = 0.0;
                if (p == std::string::npos || !parseNumber(w.substr(0, p), lamv) || !parseNumber(w.substr(p + 1), val)) {
                    fail("table entry '" + w + "' not λ:value"); continue;
                }
                pairs.push_back({lamv, val});
            }
            return cubic ? tabulatedSpectrumMono(std::move(pairs))
                         : tabulatedSpectrum(std::move(pairs));
        }
        const auto& w = v.words;
        if (w.empty()) { fail("empty spectrum expression"); return constantSpectrum(0); }
        const std::string& h = w[0];
        // Optional interpolation modifier for file/table curves, e.g.
        // `absorb file:data/red.csv interp=cubic`. Default (absent) = linear.
        bool curveCubic = false;
        for (const auto& t : w) if (t.rfind("interp=", 0) == 0) curveCubic = interpIsCubic(t);

        if (isNumber(h) && w.size() == 1) return constantSpectrum(num(h));

        // Records stage 5a: a record colour channel used as a constant value —
        // `RECORD.channel[i]` / `RECORD.channel(const)`. Fires only when h's head names
        // a known record; otherwise falls through to the ordinary spectrum forms below.
        if (w.size() == 1) {
            // A table sample at a PATTERN-LESS spectral site (`ior`, `absorb`, a light's
            // `spd`, a top-level `spectrum`). The pattern-aware slots intercept it in
            // patternedSpectrumParam and never arrive here, so reaching this point means the
            // slot holds one spectrum evaluated at load time and has nowhere to put a per-hit
            // sample — the same refusal a pattern-carrying material property gets below.
            if (isTableCallHead(h)) {
                fail("`" + h + "`: a table is sampled per hit, but this slot holds one "
                     "spectrum fixed at load time — the per-hit spectral slots are "
                     "`reflect`, `transmit` and `emit` (and their `_map` companions)");
                return constantSpectrum(0);
            }
            Spectrum rs;
            if (recordConstSpectrumRef(h, rs)) return rs;
            // §3.2 per-property access — `MATERIAL.slot` / `MATERIAL.slot(args)`. This is
            // the PATTERN-LESS spectral site (`ior`, `absorb`, a light's `spd`, a
            // top-level `spectrum`): it can hold a spectrum but has nowhere to put a
            // per-hit multiplier, so a pattern-carrying source is refused rather than
            // silently flattened. The pattern-aware slots (reflect/transmit/emit) are
            // intercepted earlier, in patternedSpectrumParam, and never reach here.
            MatProp mp;
            if (materialPropRef(h, mp)) {
                if (!mp.ok) return constantSpectrum(0);            // fail() already set
                if (!mp.spectral) {
                    fail("material property '" + h + "': '" + mp.slot + "' is a scalar "
                         "property, but a spectrum is needed here");
                    return constantSpectrum(0);
                }
                if (mp.pat >= 0)
                    fail("material property '" + h + "': '" + mp.slot + "' carries a per-hit "
                         "pattern, which this slot cannot apply — reference a material whose "
                         + mp.slot + " is a plain spectrum");
                return mp.spec;
            }
        }

        if (h == "blackbody")  return blackbody(w.size() > 1 ? num(w[1], "blackbody") : 6500.0);
        if (h == "ior")        return iorConstant(w.size() > 1 ? num(w[1], "ior") : 1.5);
        if (h == "whitewall")  return whiteWall(w.size() > 1 ? num(w[1], "whitewall") : 0.75);
        if (h == "redwall")    return redWall();
        if (h == "greenwall")  return greenWall();
        // `gaussian center=560 sigma=25 amp=1` / `shortpass edge=480 slope=0.2 amp=1`,
        // or POSITIONALLY: `gaussian 560 25 1` / `shortpass 480 0.2 1`. Both forms are
        // documented, and the positional one used to be silently DROPPED (the loop
        // `continue`d on anything without an `=`), so `shortpass 470 0.2 1.0` became
        // shortPass(0, 0, 1.0) — a flat 0.5 absorption — and `gaussian 600 30 1.0`
        // became gaussianBand(0, 0, 1.0), which is identically ZERO (sigma = 0 makes
        // exp(-inf)), silently killing the dye in scenes/layered.ftsl. Positional and
        // keyed args may be mixed (a key overrides the slot it names); an unrecognised
        // key is now a hard error rather than a no-op, so this cannot recur.
        if (h == "gaussian" || h == "shortpass") {
            const bool isG = (h == "gaussian");
            double a = 0, b = 0, c = 1.0;   // gaussian: center,sigma,amp ; shortpass: edge,slope,amp
            int pos = 0;
            for (size_t k = 1; k < w.size(); ++k) {
                std::string key, val;
                if (splitEq(w[k], key, val)) {
                    double x = num(val, (h + " " + key).c_str());
                    if      (key == "center" || key == "edge")  a = x;
                    else if (key == "sigma"  || key == "slope") b = x;
                    else if (key == "amp")                      c = x;
                    else {
                        fail(h + ": unknown parameter '" + key + "' (expected " +
                             (isG ? "center/sigma/amp" : "edge/slope/amp") + ")");
                        return constantSpectrum(0);
                    }
                } else {                                  // positional
                    double x = num(w[k], h.c_str());
                    if      (pos == 0) a = x;
                    else if (pos == 1) b = x;
                    else if (pos == 2) c = x;
                    else {
                        fail(h + ": too many arguments ('" + w[k] + "'); expected at most " +
                             (isG ? "center sigma amp" : "edge slope amp"));
                        return constantSpectrum(0);
                    }
                    ++pos;
                }
            }
            // sigma/slope 0 is not a usable band (gaussian collapses to identically
            // zero, shortpass to a flat amp/2), and is far likelier to be a typo than
            // an intent. Catch it here rather than letting it render as black.
            if (!(b > 0.0)) {
                fail(h + ": " + (isG ? "sigma" : "slope") + " must be > 0 (got " +
                     std::to_string(b) + ")");
                return constantSpectrum(0);
            }
            return isG ? gaussianBand(a, b, c) : shortPass(a, b, c);
        }
        // `rgb r g b` / `hsv h s v` / `hsl h s l` — a colour, upsampled to a smooth
        // reflectance via the Jakob-Hanika fit. hue in [0,1] (turns, wraps); s/v/l in
        // [0,1] (l = lightness). The `…line` heads (`rgbline`/`hsvline`/`hslline`)
        // instead take the K3 dominant-wavelength *emission* form: `rgbline r g b [sigma]`
        // emits a narrow band at the colour's dominant wavelength (near-monochromatic, so
        // glass disperses it), width from saturation or the explicit `sigma` (nm). The
        // `…illum` heads (`rgbillum`/`hsvillum`/`hslillum`) take the K1 Jakob-Hanika
        // *illuminant* upsample: a smooth, full-spectrum *emission* SPD (A·sigmoid) whose
        // integral under the bare CIE observer reproduces the colour — the emitter analogue
        // of `rgb`, right for coloured lights (`spd rgbillum 1 0.6 0.2`). Meant for lights;
        // accepted anywhere a spectrum is. (Head keywords, not trailing modifiers, because
        // the parser stops a value at the next bareword.)
        // The `…smits` heads (`rgbsmits`/…) take the classic Smits 1999 basis, the
        // `…box` heads (`rgbbox`/…) a plain calibrated 3-box, and the `…meng` heads
        // (`rgbmeng`/…) the Meng 2015 smoothest-spectrum grid, instead of the default
        // Jakob-Hanika fit — selectable alternative upsamplers (K1). `…meng` is the
        // one to reach for when a reflectance will be re-illuminated by a strongly
        // non-D65 light or dispersed, since it is the *smoothest* spectrum of that
        // colour rather than a shape-constrained fit.
        {
            bool isLine  = (h == "rgbline"  || h == "hsvline"  || h == "hslline");
            bool isIllum = (h == "rgbillum" || h == "hsvillum" || h == "hslillum");
            bool isSmits = (h == "rgbsmits" || h == "hsvsmits" || h == "hslsmits");
            bool isBox   = (h == "rgbbox"   || h == "hsvbox"   || h == "hslbox");
            bool isMeng  = (h == "rgbmeng"  || h == "hsvmeng"  || h == "hslmeng");
            bool isUser  = isCustomColourHead(h);   // `rgb:<name>` — user `upsample` block
            if (isColourHead(h)) {
                if (w.size() < 4) { fail(h + " needs 3 components"); return constantSpectrum(0); }
                std::string space = (isLine || isIllum || isSmits || isBox || isMeng || isUser)
                                        ? h.substr(0, 3) : h;
                Vec3 c;
                const char* hd = h.c_str();
                if      (space == "rgb") c = {num(w[1], hd), num(w[2], hd), num(w[3], hd)};
                else if (space == "hsv") c = hsvToRgb(num(w[1], hd), num(w[2], hd), num(w[3], hd));
                else                     c = hslToRgb(num(w[1], hd), num(w[2], hd), num(w[3], hd));
                if (isLine) {
                    // The optional fourth number is the line's width; absent, an automatic one.
                    double sigma = (w.size() > 4) ? num(w[4], hd) : -1.0;
                    return rgbToLineEmission(c.x, c.y, c.z, sigma);
                }
                // A user upsampler runs AFTER the space conversion, so it always sees
                // linear sRGB in (r, g, b) regardless of which of the three heads was
                // written — same contract as every built-in, so `hsv:mine 0.3 1 1` and
                // the equivalent `rgb:mine …` cannot disagree.
                if (isUser) return applyUpsample(h.substr(4), c);
                if (isIllum) return rgbToIlluminantJH(c.x, c.y, c.z);
                if (isSmits) return rgbToReflectanceSmits(c.x, c.y, c.z);
                if (isBox)   return rgbToReflectanceBox(c.x, c.y, c.z);
                if (isMeng)  return rgbToReflectanceMeng(c.x, c.y, c.z);
                return rgbToReflectanceJH(c.x, c.y, c.z);
            }
        }
        if (h.rfind("glass:", 0) == 0) {
            std::string g = h.substr(6);
            Spectrum ior;
            if (resolveGlassIor(g, ior)) return ior;
            fail("unknown glass '" + g + "'" + speclib::missingLibraryNote({"glass"})); return defaultGlass("BK7");
        }
        if (h.rfind("metal:", 0) == 0) {
            std::string mname = h.substr(6);
            Spectrum r;
            if (resolveMetalReflectance(mname, r)) return r;
            fail("unknown metal '" + mname + "'" + speclib::missingLibraryNote({"metal"}));
            return constantSpectrum(0.9);
        }
        if (h.rfind("reflectance:", 0) == 0) {
            std::string rname = h.substr(12);
            Spectrum r;
            if (resolveNaturalReflectance(rname, r)) return r;
            fail("unknown reflectance '" + rname + "'" + speclib::missingLibraryNote({"reflectance"}));
            return constantSpectrum(0.5);
        }
        if (h.rfind("filter:", 0) == 0) {
            std::string fname = h.substr(7);
            Spectrum t;
            if (resolveFilterTransmittance(fname, t)) return t;
            fail("unknown filter '" + fname + "'" + speclib::missingLibraryNote({"filter"}));
            return constantSpectrum(0.5);
        }
        if (h.rfind("preset:", 0) == 0)  return resolvePreset(h.substr(7));
        if (h.rfind("file:", 0) == 0)    return loadSpdFile(h.substr(5), curveCubic);
        if (h.rfind("spectrum:", 0) == 0) {
            std::string nm = h.substr(9);
            auto it = spectraBlocks_.find(nm);
            if (it == spectraBlocks_.end()) { fail("unknown spectrum '" + nm + "'"); return constantSpectrum(0); }
            const Stmt* e = find(*it->second, "=");
            if (!e) { fail("spectrum '" + nm + "' has no value"); return constantSpectrum(0); }
            const BlockDirScope dir(*it->second);   // its `csv:` file beside its own source
            return evalSpectrum(e->val, depth + 1);
        }
        // Common authoring trap: a bare numeric run like `absorb 3 0.5 0.3` looks like
        // a per-channel colour but isn't a spectrum expression (only a lone scalar, a
        // tagged colour, or a named/ref spectrum parse). Point straight at the fix.
        if (isNumber(h) && w.size() >= 3) {
            bool allNum = true;
            for (const auto& t : w) if (!isNumber(t)) { allNum = false; break; }
            if (allNum) {
                fail("unrecognized spectrum expression '" + h + "' — a bare numeric triple "
                     "isn't a spectrum; tag it, e.g. `rgb " + w[0] + " " + w[1] + " " + w[2] + "`");
                return constantSpectrum(0);
            }
        }
        // Reaching here with a `texture:` prefix means the slot has no texture path.
        // Only the two Lambertian families bind a reflect texture (bindReflectTexture);
        // the specular ones read the reflect slot directly and have nowhere to sample a
        // UV from (see reflectSlot in scene.h). Say THAT, rather than making the author
        // wonder why a texture name isn't a valid spectrum.
        if (h.rfind("texture:", 0) == 0) {
            fail("'" + h + "': this slot takes a spectrum, not a texture — only the "
                 "`reflect` slot of a `diffuse`/`translucent` material binds an image "
                 "albedo. Use `pattern:<name>` for a procedural drive, or a uniform "
                 "spectrum here");
            return constantSpectrum(0);
        }
        fail("unrecognized spectrum expression '" + h + "'");
        return constantSpectrum(0);
    }

    // `interp=<mode>` -> is it the monotone-cubic (PCHIP) mode? Accepts cubic / pchip /
    // monotone as synonyms; anything else (incl. `linear`) is the piecewise-linear default.
    static bool interpIsCubic(const std::string& tok) {
        std::string v = (tok.rfind("interp=", 0) == 0) ? tok.substr(7) : tok;
        return v == "cubic" || v == "pchip" || v == "monotone";
    }

    // Load a measured SPD/reflectance from an external data file: `spd file:<path>`
    // (or `reflect file:<path>`). Reads the CSV/whitespace table mirrored under data/
    // into a tabulated `Spectrum` — piecewise-linear by default, or monotone-cubic
    // (no overshoot) when `cubic` is set (`… interp=cubic`). Paths resolve through the
    // shared asset search path — cwd, then the scene's own directory and its parents,
    // then the ftrace directory (assetbytes.h), the same convention as `texture`/`mesh`
    // file refs — and repeated references to the same (file, interp) share one cache
    // entry, keyed on the RESOLVED path: two included parts may each name their own
    // `refl.csv` (Block::dir).
    Spectrum loadSpdFile(const std::string& path, bool cubic = false) {
        const std::string real = assetbytes::resolve(path);
        std::string key = cubic ? real + "\x01cubic" : real;
        auto it = spdFileCache_.find(key);
        if (it != spdFileCache_.end()) return it->second;
        std::vector<std::pair<double, double>> pairs;
        std::string ferr;
        if (!speclib::loadSpdCsv(real, pairs, ferr)) {
            fail(ferr); return constantSpectrum(0);
        }
        // Coverage check: warn (once per key) if the file fails to cover the
        // perceptually significant band (~400..700 nm, where >99.9% of the CIE
        // observer's response lives), since sampling outside the file just holds the
        // nearest endpoint flat (deliberate — no extrapolation). Guarding the visible
        // core rather than the full 360..830 render range keeps this high-signal:
        // standard 380..780 / 400..700 datasets stay quiet, but a genuinely narrow
        // file (whose clamped tails would visibly distort colour) is flagged.
        double lo = pairs.front().first, hi = pairs.front().first;
        for (const auto& p : pairs) { lo = std::min(lo, p.first); hi = std::max(hi, p.first); }
        const double visLo = 400.0, visHi = 700.0, eps = 0.5;
        if (lo > visLo + eps || hi < visHi - eps)
            std::fprintf(stderr, "[ftsl] warning: spectrum file '%s' covers only %.0f..%.0f nm — "
                         "it misses part of the visible band (~%.0f..%.0f nm); values outside the "
                         "file are held flat at the nearest endpoint (no extrapolation).\n",
                         path.c_str(), lo, hi, visLo, visHi);
        Spectrum s = cubic ? tabulatedSpectrumMono(std::move(pairs))
                           : tabulatedSpectrum(std::move(pairs));
        spdFileCache_[key] = s;
        return s;
    }

    // Illuminant presets. Delegates to the shared resolver in lights.h (the same one
    // the `-light` CLI flag uses) so the two never drift apart.
    Spectrum resolvePreset(const std::string& nm) {
        Spectrum s;
        if (resolveLightPreset(nm, s)) return s;
        // The named presets are engine data, data/light's bundles and data/illuminant's tables.
        fail("unknown preset '" + nm + "'" + speclib::missingLibraryNote({"light", "illuminant"}));
        return blackbody(6500.0);
    }

    // Fetch a spectral-typed material parameter (inline expr or spectrum:ref).
    Spectrum spectrumParam(const Block& b, const char* key, Spectrum dflt) {
        const Stmt* s = find(b, key);
        if (!s) return dflt;
        return evalSpectrum(s->val);
    }

    // `film_ior`: a coating's index, a spectrum -- a number, a dispersive film such as
    // `glass:titania`, any spectrum form (`table { ... }` included). A SCALAR reference (a record's
    // scalar channel, another material's scalar property) is taken too, as a constant index -- a
    // film's index is often authored as one number -- which spectrumParam alone would refuse. The
    // index must be positive at every wavelength (the Airy film needs n1 > 0), else a load error.
    // `b`: the block holding `film_ior` (a material's, or its `coat { }`); `name`: the material.
    Spectrum filmIorParam(const Block& b, const std::string& name, Spectrum dflt) {
        const Stmt* s = find(b, "film_ior");
        if (!s) return dflt;
        Spectrum out;
        bool done = false;
        if (s->val.words.size() == 1) {
            const std::string& w = s->val.words[0];
            const size_t dot = w.find('.');
            if (dot != std::string::npos && !isNumber(w)) {
                if (auto rit = recordIndex_.find(w.substr(0, dot));
                    rit != recordIndex_.end() && records_ && rit->second < (int)records_->size()) {
                    const Record& rec = (*records_)[rit->second];
                    const int ci = rec.channelIndex(recordRefChannel(w.substr(dot + 1)));
                    if (ci >= 0 && rec.channels[ci].kind == ChanKind::Scalar) {
                        double v = 0.0;
                        recordConstScalarRef(w, v);              // fills v, or sets fail()
                        out = constantSpectrum(v);
                        done = true;
                    }
                } else {
                    MatProp mp;
                    if (materialPropRef(w, mp)) {
                        if (!mp.ok) return dflt;                 // fail() already set
                        if (!mp.spectral) {
                            if (mp.pat >= 0) {
                                fail("material '" + name + "': `film_ior " + w + "`: '" + mp.slot +
                                     "' carries a per-hit pattern, which a film index cannot apply");
                                return dflt;
                            }
                            out = constantSpectrum(mp.scalar);
                            done = true;
                        }
                    }
                }
            }
        }
        if (!done) out = spectrumParam(b, "film_ior", dflt);
        double lowest = 1e30, lowestAt = 0.0;
        for (double L = LAMBDA_MIN; L <= LAMBDA_MAX; L += 5.0) {
            const double n = out(L);
            if (!(n > 0.0)) {
                fail("material '" + name + "': `film_ior` must be positive at every wavelength, and is " +
                     std::to_string(n) + " at " + std::to_string((int)L) + " nm");
                return dflt;
            }
            if (n < lowest) { lowest = n; lowestAt = L; }
        }
        // A film of lower index than the air outside it totally reflects light meeting it beyond
        // the critical angle, asin(n), which thinFilmReflectance returns as R = 1: legal, and
        // seldom what an index under 1 was meant to be.
        if (lowest < 1.0)
            std::fprintf(stderr, "[ftsl] warning: material '%s': `film_ior` falls to %.3f at %d nm, "
                         "below air's 1: light meeting the film more than %.0f degrees from its "
                         "normal is reflected entirely\n", name.c_str(), lowest, (int)lowestAt,
                         std::asin(lowest) * 180.0 / 3.14159265358979323846);
        return out;
    }

    // The channel a record reference's tail names -- `channel[i]`, `channel(c)` or `channel` --
    // a stop selector taking precedence. recordConstScalarRef, recordConstSpectrumRef and
    // filmIorParam all read the channel through this.
    static std::string recordRefChannel(const std::string& rest) {
        const size_t lb = rest.find('[');
        if (lb != std::string::npos) return rest.substr(0, lb);
        const size_t lp = rest.find('(');
        return lp != std::string::npos ? rest.substr(0, lp) : rest;
    }

    // The number a field gives at load time: the word itself, a constant record channel ref
    // (`RECORD.channel[i]` / `RECORD.channel(const)`), or a material property (`gold.roughness`, §3.2).
    // Anything else fails -- naming `what`, the field, and `line` where the caller knows them -- and reads
    // as 0: strtod's answer to a word, which the load used to take silently, is a plausible value in most
    // fields (a light's `power` of 0 W, an `opacity` that makes the fur vanish). Shadows the free num()
    // for the whole builder, data tables included: a number parses once, as strtod.
    double num(const std::string& w, const char* what = nullptr, int line = 0) {
        if (!w.empty()) {
            char* end = nullptr;
            const double v = std::strtod(w.c_str(), &end);
            if (end == w.c_str() + w.size()) return v;
        }
        const std::string at = (what ? "`" + std::string(what) + " " + w + "`" : "`" + w + "`") +
                               (line > 0 ? " on line " + std::to_string(line) : std::string());
        // A table sample in hand means this field has nowhere to put a per-hit value: the slots
        // that can hold one try bindScalarPattern first and take it there.
        if (isTableCallHead(w)) {
            fail(at + ": a table is sampled per hit, but this takes one number fixed at load time -- the "
                 "per-hit slots are `roughness`, `film_thickness_map`, `weight_map`, and the `_map` "
                 "companion of a spectral slot");
            return 0.0;
        }
        if (w.find('.') != std::string::npos) {
            double rv;
            if (recordConstScalarRef(w, rv)) return rv;             // record ref (or a fail was set)
            // A pattern-carrying property is refused rather than dropped: the slots that CAN hold a
            // per-hit pattern try bindScalarPattern first, so one in hand here has nowhere to go.
            MatProp mp;
            if (materialPropRef(w, mp)) {
                if (!mp.ok) return 0.0;                              // fail() already set
                // A film's index is spectral, but a constant one reads as its number here; a
                // dispersive one has no single number to give.
                if (mp.spectral && mp.slot == "film_ior") {
                    const double v = mp.spec(550.0);
                    bool flat = true;
                    for (double L = LAMBDA_MIN; L <= LAMBDA_MAX && flat; L += 5.0)
                        flat = mp.spec(L) == v;
                    if (flat) return v;
                    fail(at + ": '" + mp.slot + "' varies with wavelength, but this takes one number");
                    return 0.0;
                }
                if (mp.spectral) {
                    fail(at + ": '" + mp.slot + "' is a spectral property, but this takes a scalar");
                    return 0.0;
                }
                if (mp.pat >= 0)
                    fail(at + ": '" + mp.slot + "' carries a per-hit pattern, which this cannot apply -- "
                         "write it on the matching '_map' slot instead");
                return mp.scalar;
            }
        }
        fail(at + ": a number is read here, and '" + w + "' is neither a number nor a record or "
             "material property" + (w.find('.') != std::string::npos && !refsBuilt_
                                        ? " -- and this is read before the scene's records and materials are, "
                                          "so it can name neither"
                                        : ""));
        return 0.0;
    }
    bool refsBuilt_ = false;   // the records are built (build's Pass 1d): a ref to one can resolve
    // Word `i` of statement `st` as num reads it, a refusal naming the statement's key and line.
    double num(const Stmt& st, size_t i) { return num(st.val.words[i], st.key.c_str(), st.line); }
    // A field's first word as num reads it, or `dflt` where the field is absent or empty.
    double dblOf(const Block& b, const char* key, double dflt) {
        const Stmt* st = find(b, key);
        return (st && !st->val.words.empty()) ? num(st->val.words[0], key, st->line) : dflt;
    }
    // A field's first three words as num reads them; false where it is absent. One written with fewer
    // fails rather than reading as absent (`origin 0 0 zero` is `origin 0 0` and a stray key `zero`).
    bool vec3Of(const Block& b, const char* key, Vec3& out) {
        const Stmt* st = find(b, key);
        if (!st) return false;
        if (st->val.words.size() < 3) {
            std::string ws;
            for (const std::string& w : st->val.words) ws += " " + w;
            fail("`" + std::string(key) + ws + "` on line " + std::to_string(st->line) + ": takes three numbers");
            return false;
        }
        out = {num(st->val.words[0], key, st->line), num(st->val.words[1], key, st->line),
               num(st->val.words[2], key, st->line)};
        return true;
    }
    // A `scale`: one number (uniform) or three, into `out`; anything else fails, naming the statement.
    bool scaleOf(const Stmt& st, Vec3& out) {
        const size_t n = st.val.words.size();
        if (n == 1) { const double k = num(st, 0); out = {k, k, k}; return err.empty(); }
        if (n == 3) { out = {num(st, 0), num(st, 1), num(st, 2)}; return err.empty(); }
        fail("`scale` on line " + std::to_string(st.line) + ": takes one number (uniform) or three, not " +
             std::to_string(n));
        return false;
    }
    // A mesh's `smooth`: its crease angle in degrees -- the number written, or 40 bare or with an on word
    // (yes/on/true/1); -1 (no smoothing) with an off word. Anything else fails, naming the statement.
    double smoothAngleOf(const Stmt& st) {
        if (st.val.words.empty() || isOnWord(st.val.words[0])) return 40.0;
        if (isOffWord(st.val.words[0])) return -1.0;
        return num(st, 0);
    }
    // A sphere's or tube's `radius`: its magnitude, with a warning if written negative. The
    // intersectors only ever see r^2, so a negative radius used to trace as its magnitude while the
    // emitter samplers, bounds and curvature took its sign -- one value for all of them.
    double radiusOf(const Block& b, const char* what, double dflt) {
        const double r = dblOf(b, "radius", dflt);
        if (r < 0.0)
            std::fprintf(stderr, "[ftsl] warning: %s %s: radius %g is negative -- using %g\n", what,
                         b.name.empty() ? "(unnamed)" : ("'" + b.name + "'").c_str(), r, -r);
        return std::fabs(r);
    }

    // ---- textures ----
    // A `texture "name" { file "path" [encoding srgb|linear] [filter nearest|
    // bilinear] [wrap repeat|clamp|mirror] }` block loads an image into
    // Scene::textures and records its name -> index. Reflectance coefficients are
    // precomputed here so per-hit sampling is a cheap bilerp+sigmoid.
    bool addTexture(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("texture needs a \"name\""); return false; }
        if (textureIndex_.count(b.name)) { fail("duplicate texture name '" + b.name + "'"); return false; }
        Texture tex;
        tex.name = b.name;
        // Filter + wrap are common to both a file image and a procedural skin.
        std::string flt = strOf(b, "filter", "bilinear");
        if      (flt == "bilinear") tex.filter = TexFilter::Bilinear;
        else if (flt == "nearest")  tex.filter = TexFilter::Nearest;
        else { fail("texture '" + b.name + "': unknown filter '" + flt + "' (nearest|bilinear)"); return false; }
        std::string wr = strOf(b, "wrap", "repeat");
        if      (wr == "repeat") tex.wrap = TexWrap::Repeat;
        else if (wr == "clamp")  tex.wrap = TexWrap::Clamp;
        else if (wr == "mirror") tex.wrap = TexWrap::Mirror;
        else { fail("texture '" + b.name + "': unknown wrap '" + wr + "' (repeat|clamp|mirror)"); return false; }
        // O7: histogram-preserving stochastic tiling (Heitz-Neyret). `tiling none` is the
        // ordinary lattice repeat; `tiling stochastic` blends three randomly offset crops
        // through a rank transform so the repeat stops being visible. See stochtile.h.
        std::string tl = strOf(b, "tiling", "none");
        if (tl == "stochastic") {
            tex.stoch.on    = 1;
            tex.stoch.patch = dblOf(b, "patch", 1.0);
            tex.stoch.seed  = (unsigned)(long long)dblOf(b, "seed", 0.0);
            if (!(tex.stoch.patch > 0.0)) {
                fail("texture '" + b.name + "': patch must be > 0"); return false;
            }
            if (tex.wrap != TexWrap::Repeat) {
                // Not a hard error, but silence would be worse: the setting is inert.
                std::printf("[warn] texture '%s': `wrap %s` is ignored under `tiling "
                            "stochastic` — the lattice offsets fetch arbitrarily far "
                            "outside [0,1], so the fetch always repeats.\n",
                            b.name.c_str(), wr.c_str());
            }
        } else if (tl != "none") {
            fail("texture '" + b.name + "': unknown tiling '" + tl + "' (none|stochastic)");
            return false;
        }

        const Stmt* rxnS = find(b, "reaction");
        const Stmt* rgbS = rxnS ? nullptr : find(b, "rgb");
        if (rxnS) {
            // Gray-Scott reaction-diffusion (O6). Solved once at load on a periodic
            // `sim` grid and resampled to `res`, then treated as an ordinary texture —
            // so `reflect texture:<name>`, `tex:<name>(u,v)` inside a pattern formula,
            // the GPU upload and the raster preview all work with no changes anywhere.
            // The output is grey (V in all three channels), which makes Texture::scalarAt
            // — the sampler `tex:` and the roughness / weight maps use — return exactly
            // the concentration.
            if (!rxnS->val.block) { fail("texture '" + b.name + "': reaction needs a { } body"); return false; }
            const Block& rb = *rxnS->val.block;
            RDParams p;
            std::string preset = strOf(rb, "preset");
            if (!preset.empty() && !rdPresetLookup(preset, p.feed, p.kill)) {
                fail("texture '" + b.name + "': unknown reaction preset '" + preset +
                     "' (" + rdPresetNames() + ")");
                return false;
            }
            p.feed  = dblOf(rb, "feed",  p.feed);
            p.kill  = dblOf(rb, "kill",  p.kill);
            p.du    = dblOf(rb, "du",    p.du);
            p.dv    = dblOf(rb, "dv",    p.dv);
            p.dt    = dblOf(rb, "dt",    p.dt);
            p.steps = (int)dblOf(rb, "steps", (double)p.steps);
            p.sim   = (int)dblOf(rb, "sim",   (double)p.sim);
            p.seed  = (unsigned)(long long)dblOf(rb, "seed", (double)p.seed);
            if (p.sim < 8)    p.sim = 8;    else if (p.sim > 4096)   p.sim = 4096;
            if (p.steps < 0)  p.steps = 0;  else if (p.steps > 2000000) p.steps = 2000000;
            // Explicit Euler past its stability bound does not degrade, it explodes to
            // NaN in a few dozen steps. Say so at load instead of baking a dead texture.
            if (!rdStable(p)) {
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "unstable: dt*max(du,dv)*%.1f = %.3f must be <= 2 "
                              "(dt %.4g, du %.4g, dv %.4g)",
                              RD_LAMBDA_MAX, p.dt * (p.du > p.dv ? p.du : p.dv) * RD_LAMBDA_MAX,
                              p.dt, p.du, p.dv);
                fail("texture '" + b.name + "' reaction " + msg);
                return false;
            }
            std::vector<float> field;
            bool washed = false;
            // Unlike every other texture source this one is a simulation, so a big
            // `sim`/`steps` can stall the load for seconds with nothing on screen. Say
            // what is being solved and how long it took, so that stall is legible.
            const auto rdT0 = std::chrono::steady_clock::now();
            if (!rdSimulate(p, field, &washed)) { fail("scene load stopped by request"); return false; }
            const double rdSec = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - rdT0).count();
            std::printf("[reaction] texture '%s': %dx%d grid, %d steps, F=%.4g k=%.4g "
                        "Du=%.4g Dv=%.4g  (%.2f s)\n",
                        b.name.c_str(), p.sim, p.sim, p.steps, p.feed, p.kill, p.du, p.dv, rdSec);
            if (washed) {
                std::printf("[warn] texture '%s': the reaction settled to a uniform state — "
                            "(feed %.4g, kill %.4g) is outside the pattern-forming region; "
                            "try `preset %s`.\n",
                            b.name.c_str(), p.feed, p.kill, rdPresetNames().c_str());
            }
            int res = (int)dblOf(b, "res", (double)p.sim);
            if (res < 1) res = 1; else if (res > 8192) res = 8192;
            tex.encoding = TexEncoding::Linear;      // a concentration, not an sRGB colour
            tex.w = res; tex.h = res;
            tex.rgb.assign((size_t)res * res, Vec3{0, 0, 0});
            for (int y = 0; y < res; ++y) {
                const double fy = (y + 0.5) / res;
                for (int x = 0; x < res; ++x) {
                    const double t = rdSampleWrapped(field, p.sim, (x + 0.5) / res, fy);
                    tex.rgb[(size_t)y * res + x] = Vec3{t, t, t};
                }
            }
        } else if (rgbS) {
            // Procedural (function-defined) UV-space skin (E1): three ftsl expressions
            // r(u,v) g(u,v) b(u,v) over the surface UV, baked once to a `res`x`res`
            // LINEAR RGB grid at load, then treated as an ordinary texture — so the
            // whole existing UV-wrap / Jakob-Hanika / triplanar / GPU / raster pipeline
            // (and the `reflect texture:<name>` binding) applies unchanged with no
            // per-hit fit cost. The expressions are functions of u,v (and constants);
            // the world-space pattern variables x y z f nx ny nz r are 0 here since a
            // UV image carries no world position.
            if (rgbS->val.words.size() < 3) {
                fail("texture '" + b.name + "': rgb needs three quoted exprs: rgb \"r(u,v)\" \"g(u,v)\" \"b(u,v)\""); return false;
            }
            std::vector<PatNode> pr, pg, pb; std::string perr;
            if (!compilePatternExpr(rgbS->val.words[0], pr, perr, false, &texScope_, &tableScope_)) { fail("texture '" + b.name + "' rgb r: " + perr); return false; }
            if (!compilePatternExpr(rgbS->val.words[1], pg, perr, false, &texScope_, &tableScope_)) { fail("texture '" + b.name + "' rgb g: " + perr); return false; }
            if (!compilePatternExpr(rgbS->val.words[2], pb, perr, false, &texScope_, &tableScope_)) { fail("texture '" + b.name + "' rgb b: " + perr); return false; }
            // This bake runs in Pass 1b, long before geometry, so an `sdf` it reads is
            // still empty; say so instead of baking a texture against a field of zeros.
            const std::string twho = "texture '" + b.name + "'";
            if (!rejectUnbakedSdf(pr, twho, "a procedural `texture { rgb … }`") ||
                !rejectUnbakedSdf(pg, twho, "a procedural `texture { rgb … }`") ||
                !rejectUnbakedSdf(pb, twho, "a procedural `texture { rgb … }`")) return false;
            int res = (int)dblOf(b, "res", 512.0);
            if (res < 1) res = 1; else if (res > 8192) res = 8192;
            tex.encoding = TexEncoding::Linear;   // expr outputs are linear albedo already
            tex.w = res; tex.h = res;
            tex.rgb.assign((size_t)res * res, Vec3{0, 0, 0});
            auto cl = [](double t) { return t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t); };
            // Bind the scene's pattern tables once; only (u,v) vary per texel.
            PatCtx c; bindPatScene(c, L.scene);
            for (int y = 0; y < res; ++y) {
                // Invert v to match sampleRgb's (1-v) flip so f(u,v) reads back at the
                // surface UV (top-left storage, v=0 at image bottom / OBJ convention).
                double v = 1.0 - (y + 0.5) / res;
                for (int x = 0; x < res; ++x) {
                    double u = (x + 0.5) / res;
                    c.u = u; c.v = v;
                    double rr = patternEval(pr.data(), (int)pr.size(), c);
                    double gg = patternEval(pg.data(), (int)pg.size(), c);
                    double bb = patternEval(pb.data(), (int)pb.size(), c);
                    tex.rgb[(size_t)y * res + x] = Vec3{cl(rr), cl(gg), cl(bb)};
                }
            }
        } else {
            std::string file = strOf(b, "file");
            if (file.empty()) { fail("texture '" + b.name + "' needs a file (or an `rgb \"r\" \"g\" \"b\"` expr triple)"); return false; }
            std::string enc = strOf(b, "encoding", "srgb");
            if      (enc == "srgb")   tex.encoding = TexEncoding::sRGB;
            else if (enc == "linear") tex.encoding = TexEncoding::Linear;
            else { fail("texture '" + b.name + "': unknown encoding '" + enc + "' (srgb|linear)"); return false; }
            std::string terr;
            if (!tex.load(file, terr)) { fail("texture '" + b.name + "': " + terr); return false; }
            // Optional indexed-spectral palette (§9.3): `palette { 0 spectrum:navy 1 ... }`.
            // The nested block's flat word dump is (index, spectrum-ref) pairs in order; we
            // resolve each ref to a Spectrum now and size the palette to max-index+1. The
            // texture's red channel then selects an entry per texel (nearest, no upsample).
            if (const Stmt* ps = find(b, "palette")) {
                if (!ps->val.block) { fail("texture '" + b.name + "': palette needs a { } body"); return false; }
                markAllUsed(*ps->val.block);   // a flat (index, spectrum-ref) list
                const auto& w = ps->val.block->words;
                if (w.empty() || (w.size() % 2) != 0) {
                    fail("texture '" + b.name + "': palette needs (index spectrum) pairs"); return false;
                }
                std::vector<std::pair<int, Spectrum>> entries;
                int maxIdx = -1;
                for (size_t k = 0; k + 1 < w.size(); k += 2) {
                    const double idxv = num(w[k], "palette index");
                    const int idx = (int)idxv;
                    if ((double)idx != idxv || idx < 0 || idx > 255) { fail("texture '" + b.name + "': palette index out of 0..255"); return false; }
                    Value ref; ref.words.push_back(w[k + 1]);
                    entries.emplace_back(idx, evalSpectrum(ref));
                    if (idx > maxIdx) maxIdx = idx;
                }
                tex.palette.assign((size_t)maxIdx + 1, constantSpectrum(0.0));
                for (auto& e : entries) tex.palette[(size_t)e.first] = e.second;
            }
        }
        // Precompute Jakob-Hanika reflectance coefficients (skipped for palette maps).
        // This is the single most expensive step of a texture-heavy load, so it is also
        // the one most likely to be running when a `-stop` arrives; false means it was
        // abandoned mid-fit and the half-built texture must not enter the scene.
        if (!tex.buildReflCoeff()) { fail("scene load stopped by request"); return false; }
        // O7: rank-transform every plane the texture might be asked for — the linear-RGB
        // colour plane and the grayscale scalar plane. Deliberately NOT the Jakob-Hanika
        // coefficients: coefficient space is not a colour space, so blending there fringes
        // blue-cyan (see stochtile.h). The blend runs in RGB and the blended colour is
        // converted through the shared coefficient LUT at shading time.
        if (tex.stoch.on) {
            if (tex.hasPalette()) {
                // An index map's texels are categorical labels; blending three of them
                // through a histogram would silently invent palette entries.
                fail("texture '" + b.name + "': `tiling stochastic` cannot be combined with "
                     "`palette` — palette indices are categorical and must not be blended");
                return false;
            }
            const auto stT0 = std::chrono::steady_clock::now();
            tex.buildStochastic();
            const double stSec = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - stT0).count();
            std::printf("[tiling] texture '%s': stochastic, %dx%d, patch %.3g, seed %u  (%.2f s)\n",
                        b.name.c_str(), tex.w, tex.h, tex.stoch.patch, tex.stoch.seed, stSec);
        }
        int id = (int)L.scene.textures.size();
        L.scene.textures.push_back(std::move(tex));
        textureIndex_[b.name] = id;
        return true;
    }

    // If the material's `reflect` statement is `texture:<name>`, bind the texture to
    // the material (spatially-varying diffuse albedo) and return true. Otherwise the
    // caller falls back to spectrumParam for a uniform reflectance.
    bool bindReflectTexture(const Block& b, Material& m) {
        const Stmt* s = find(b, "reflect");
        if (!s || s->val.words.empty()) return false;
        const std::string& w0 = s->val.words[0];
        if (w0.rfind("texture:", 0) != 0) return false;
        std::string nm = w0.substr(8);
        auto it = textureIndex_.find(nm);
        if (it == textureIndex_.end()) { fail("reflect references unknown texture '" + nm + "'"); return false; }
        m.reflectTex = it->second;
        return true;
    }

    // The `reflect` slot, pattern-aware — the spectrum-slot half of §4's procedural
    // drives. Two spellings, one runtime field (`Material::reflectPat`, a per-hit scalar
    // multiplier on whatever the slot otherwise evaluates to):
    //
    //   reflect pattern:p                       greyscale albedo p(hit)  — the pattern is
    //   reflect [0 1](u)                        ALONE in the slot, so the base spectrum
    //                                           becomes a flat 1.0 and the multiply IS
    //                                           the answer. (An inline array literal
    //                                           desugars to the `pattern:` form, which is
    //                                           what makes `reflect [0 1](u)` work.)
    //   reflect rgb .8 .2 .2                    that tint, modulated per hit — colour from
    //   reflect_map pattern:p                   the spectrum, variation from the pattern.
    //   reflect texture:t / reflect_map p       likewise for an image albedo.
    //
    // Returning the base spectrum (rather than assigning) keeps every material type's own
    // default intact; call it wherever `spectrumParam(b, "reflect", …)` used to be called.
    // `m.type` must already be set — the honoured-family check below reads it.
    // The shared mechanism, keyed on the slot name: `<key> pattern:p` puts the pattern
    // ALONE in the slot (base becomes a flat 1.0), `<mapKey> pattern:p` modulates whatever
    // `<key>` otherwise says. Identical for `reflect`/`reflect_map` and `transmit`/
    // `transmit_map`, hence one implementation.
    Spectrum patternedSpectrumParam(const Block& b, const char* key, const char* mapKey,
                                    int& patOut, const Spectrum& dflt) {
        bindScalarMap(b, mapKey, patOut, nullptr);
        const Stmt* s = find(b, key);
        // `reflect grid:ramp(u)` — same slot semantics as `reflect pattern:p`: the sampled
        // table goes ALONE into the slot and the base spectrum becomes flat 1.0, so the
        // table's own values are the greyscale albedo. Handled here rather than in
        // evalSpectrum because this is the only spectral site with somewhere to put a
        // per-hit multiplier.
        // Either way `<key>`'s pattern composes with `<mapKey>`'s, both being multipliers on the slot.
        if (s && !s->val.words.empty() &&
            (isTableCallHead(s->val.words[0]) || s->val.words[0].rfind("pattern:", 0) == 0)) {
            int p = -1;
            if (!bindScalarPattern(b, key, p)) return dflt;       // fail() already set
            patOut = loadedRef_ ? composePatterns(patOut, p, *loadedRef_) : p;
            return constantSpectrum(1.0);
        }
        // §3.2 per-property access at a PATTERN-AWARE spectral slot: `reflect gold.reflect`
        // / `reflect gold.reflect(u=v)`. This is the only site that can carry BOTH halves
        // of the source slot — the base spectrum and its per-hit multiplier — which is why
        // the hook lives here rather than in evalSpectrum. If the consumer also wrote its
        // own `<key>_map`, the two are COMPOSED (both spellings mean "a multiplier on
        // whatever the slot otherwise evaluates to", so their composition is the product)
        // instead of one silently clobbering the other.
        if (s && s->val.words.size() == 1 && loadedRef_) {
            MatProp mp;
            if (materialPropRef(s->val.words[0], mp)) {
                if (!mp.ok) return dflt;                           // fail() already set
                if (!mp.spectral) {
                    fail(std::string(key) + " " + s->val.words[0] + ": '" + mp.slot +
                         "' is a scalar property, but this slot takes a spectrum");
                    return dflt;
                }
                patOut = composePatterns(patOut, mp.pat, *loadedRef_);
                return mp.spec;
            }
        }
        return spectrumParam(b, key, dflt);
    }

    Spectrum reflectParam(const Block& b, Material& m, const Spectrum& dflt) {
        return patternedSpectrumParam(b, "reflect", "reflect_map", m.reflectPat, dflt);
    }

    // Same for the transmit slot (read through transmitSlot() by Filter's gel
    // transmittance and DiffuseTransmit's back-lobe albedo).
    Spectrum transmitParam(const Block& b, Material& m, const Spectrum& dflt) {
        return patternedSpectrumParam(b, "transmit", "transmit_map", m.transmitPat, dflt);
    }

    // Which material families route their reflect slot through diffuseReflectance() /
    // reflectSlot(), the only two accessors that apply reflectPat. Anything else reads
    // `m.reflect` directly, so a pattern there would be silently dropped — and the flat-1.0
    // base that a lone `reflect pattern:` leaves behind would then render as albedo 1.0, a
    // WRONG image rather than a missing effect. Hence the loader refuses it. (Fluorescent's
    // elastic albedo goes through diffuseReflectance at a hit, render.h fluoroWeights, but a
    // patterned one is not validated against its absorption band: refused too.)
    static bool reflectPatHonoured(MatType t) {
        return t == MatType::Diffuse   || t == MatType::DiffuseTransmit ||
               t == MatType::Mirror    || t == MatType::HalfMirror      ||
               t == MatType::Glossy    || t == MatType::Grating         ||
               // Hair reads its colour through reflectSlot() at shading time and inverts
               // it to sigma_a there, so a pattern/texture on it IS honoured — which is
               // what lets a groom vary root-to-tip or per-strand.
               t == MatType::Hair;
    }

    // The transmit slot is only ever READ by these two: a colored gel's T(lambda) and a
    // translucent's back-hemisphere albedo. Every other type leaves `transmit` at its 0
    // default and never looks at it, so a pattern there is meaningless.
    static bool transmitPatHonoured(MatType t) {
        return t == MatType::Filter || t == MatType::DiffuseTransmit;
    }

    // Refuse a slot pattern on a family that would not apply it.
    void checkSlotPatSupported(const Block& b, const char* key, const char* mapKey,
                               bool honoured, int& patOut, const char* families) {
        if (honoured) return;
        const Stmt* s = find(b, key);
        const bool patInSlot = s && !s->val.words.empty() &&
                               s->val.words[0].rfind("pattern:", 0) == 0;
        if (!patInSlot && !find(b, mapKey)) return;
        fail(std::string("a ") + key + " pattern is not supported on this material type — "
             "only the families whose " + key + " slot goes through the shared per-hit "
             "accessor (" + families + ") apply one; elsewhere it would be silently ignored");
        patOut = -1;
    }

    // Run from the COMMON tail of buildMaterial (not from reflectParam/transmitParam) so
    // it also catches the types that never read the slot at all — otherwise `reflect_map`
    // on, say, a thinfilm would be dropped in silence, which reads as "it worked".
    void checkSlotPatsSupported(const Block& b, Material& m) {
        checkSlotPatSupported(b, "reflect", "reflect_map", reflectPatHonoured(m.type),
                              m.reflectPat,
                              "diffuse, translucent, mirror, halfmirror, glossy, grating");
        checkSlotPatSupported(b, "transmit", "transmit_map", transmitPatHonoured(m.type),
                              m.transmitPat, "translucent, filter");
    }

    // If `<key>`'s value is `texture:<name>`, bind that texture's grayscale value to a
    // NON-albedo scalar material parameter (spec §9.4) and return true; otherwise
    // false (the caller reads a numeric value instead). Used for roughness /
    // film-thickness maps. Sampled via Texture::scalarAt at the hit UV.
    bool bindScalarTexture(const Block& b, const char* key, int& texOut) {
        const Stmt* s = find(b, key);
        if (!s || s->val.words.empty()) return false;
        const std::string& w0 = s->val.words[0];
        if (w0.rfind("texture:", 0) != 0) return false;
        std::string nm = w0.substr(8);
        auto it = textureIndex_.find(nm);
        if (it == textureIndex_.end()) {
            fail(std::string(key) + " references unknown texture '" + nm + "'"); return false;
        }
        texOut = it->second;
        return true;
    }
    // A map, `<key> pattern:<n>` (or what bindScalarPattern takes besides) or, where `texOut` is
    // given, `texture:<n>`, into patOut or *texOut. A value that is neither is an error -- a map
    // silently left out renders a surface uniform, with nothing to say why -- except another
    // material's scalar property that holds no map (`film_thickness_map gold.film_thickness`,
    // gold's a constant): a map that follows a source with none is none. A spectral property is
    // no scalar map, whatever it holds.
    void bindScalarMap(const Block& b, const char* key, int& patOut, int* texOut) {
        if (!find(b, key)) return;
        bool noMap = false;
        if (bindScalarPattern(b, key, patOut, &noMap) || noMap ||
            (texOut && bindScalarTexture(b, key, *texOut)))
            return;
        if (!err.empty()) return;   // a binder has said what is wrong
        fail(std::string("`") + key + (texOut ? "` takes pattern:<name> or texture:<name>" : "` takes pattern:<name>"));
    }

    // If `<key>`'s value is `pattern:<name>`, bind a procedural pattern to a scalar
    // material parameter (§4) and return true; otherwise false (the caller reads a
    // numeric value or tries bindScalarTexture instead). Patterns are evaluated at
    // the hit's (x,y,z,f,normal,r) — the mechanism that gives UV-less implicit
    // surfaces spatially-varying roughness / thickness / material selection. `*noMap` (where given)
    // is set when the value is another material's scalar property that carries no pattern, a
    // constant the caller may read instead.
    bool bindScalarPattern(const Block& b, const char* key, int& patOut, bool* noMap = nullptr) {
        const Stmt* s = find(b, key);
        if (!s || s->val.words.empty()) return false;
        const std::string& w0 = s->val.words[0];
        // A table sampled at a value site IS a pattern, so it binds here exactly like
        // `pattern:<name>` does — which is what makes `roughness grid:bumps(u,v)` and the
        // inline `roughness [ … ](u,v)` the same statement written two ways.
        if (isTableCallHead(w0)) {
            int p = tableCallPattern(w0, std::string("`") + key + "`");
            if (p < 0) return false;                          // fail() already set
            patOut = p;
            return true;
        }
        // §3.2 per-property access carrying a pattern: `roughness gold.roughness` where
        // gold's roughness is itself pattern-driven. Reported as "handled" ONLY when the
        // source actually has a pattern, so a plain-constant source falls through to
        // dblOf and still reads its value — which is what makes the call sites'
        // existing `bindScalarPattern(...) else dblOf(...)` ladder do the right thing
        // for both shapes without any of them knowing this form exists.
        if (w0.rfind("pattern:", 0) != 0 && w0.find('.') != std::string::npos &&
            !isNumber(w0) && loadedRef_) {
            MatProp mp;
            if (materialPropRef(w0, mp)) {
                if (!mp.ok || mp.spectral || mp.pat < 0) {
                    if (noMap) *noMap = mp.ok && !mp.spectral;
                    return false;
                }
                patOut = composePatterns(patOut, mp.pat, *loadedRef_);
                return true;
            }
            return false;
        }
        if (w0.rfind("pattern:", 0) != 0) return false;
        std::string nm = w0.substr(8);
        auto it = patternIndex_.find(nm);
        if (it == patternIndex_.end()) {
            fail(std::string(key) + " references unknown pattern '" + nm + "'"); return false;
        }
        patOut = it->second;
        return true;
    }

    // ---- patterns ----
    // A `pattern "name" { ... }` block compiles a procedural scalar field into
    // Scene::patterns. Two authoring forms:
    //   * an infix formula:  `expr "0.5 + 0.5*sin(20*x)"`  (MUST be quoted; compiled
    //     by the shunting-yard evaluator over the variables x y z f nx ny nz r), or
    //   * a named generator via `type <gen>` + params (mirrors material syntax):
    //       type axis    axis <x|y|z>  [scale <s>] [offset <o>]
    //       type radial  [center <x y z>] [scale <s>]
    //       type bands   axis <x|y|z>  [freq <f>] [phase <p>]
    //       type checker [size <s>]
    //       type noise   [freq <f>]
    //       type field   [scale <s>]
    bool addPattern(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("pattern needs a \"name\""); return false; }
        if (patternIndex_.count(b.name)) { fail("duplicate pattern name '" + b.name + "'"); return false; }
        Pattern pat;
        auto axisOp = [&](const std::string& a, PatOp& out) -> bool {
            if (a == "x") { out = PatOp::VarX; return true; }
            if (a == "y") { out = PatOp::VarY; return true; }
            if (a == "z") { out = PatOp::VarZ; return true; }
            fail("pattern '" + b.name + "': axis must be x|y|z"); return false;
        };
        if (const Stmt* es = find(b, "expr")) {
            // The quoted expression arrives as a single token (spaces preserved).
            std::string expr;
            for (size_t k = 0; k < es->val.words.size(); ++k) { if (k) expr += " "; expr += es->val.words[k]; }
            std::string perr;
            // `a` is legal here: a named pattern stays unresolved until a material uses
            // it, and applyMaterial then resolves `a` against THAT material.
            if (!compilePatternExpr(expr, pat.nodes, perr, false, &texScope_,
                                    &tableScope_, /*allowA=*/true, PatVarMode::Surface, nullptr, &timeScope_)) {
                fail(genWho("pattern", b.name) + ": " + perr); return false;
            }
        } else {
            std::string g = strOf(b, "type", "");
            if (g == "axis") {
                PatOp coord; if (!axisOp(strOf(b, "axis", "x"), coord)) return false;
                pat.nodes = pattern_gen::axis(coord, dblOf(b, "scale", 1.0), dblOf(b, "offset", 0.0));
            } else if (g == "radial") {
                Vec3 c{0, 0, 0}; vec3Of(b, "center", c);
                pat.nodes = pattern_gen::radial(c, dblOf(b, "scale", 1.0));
            } else if (g == "bands") {
                PatOp coord; if (!axisOp(strOf(b, "axis", "x"), coord)) return false;
                pat.nodes = pattern_gen::bands(coord, dblOf(b, "freq", 1.0), dblOf(b, "phase", 0.0));
            } else if (g == "checker") {
                pat.nodes = pattern_gen::checker(dblOf(b, "size", 1.0));
            } else if (g == "noise") {
                pat.nodes = pattern_gen::noise(dblOf(b, "freq", 1.0));
            } else if (g == "field") {
                pat.nodes = pattern_gen::field(dblOf(b, "scale", 1.0));
            } else {
                fail("pattern '" + b.name + "' needs `expr \"...\"` or `type <axis|radial|bands|checker|noise|field>`");
                return false;
            }
        }
        int id = (int)L.scene.patterns.size();
        L.scene.patterns.push_back(std::move(pat));
        patternIndex_[b.name] = id;
        return true;
    }

    // ---- inline array literals: `[0 1](u)` / `[[0 1 2][3 4 5]](u,v)` ----
    // The shorthand for "a tiny lookup table, written where it is used". It is pure
    // SUGAR: each literal becomes an anonymous `grid` + a one-line `pattern` that samples
    // it, and the value site is rewritten to `pattern:<gen>`. That is why the literal
    // works in every slot that already takes a pattern without any of those slots
    // knowing the syntax exists — and why the two front ends only ever have to carry the
    // literal's raw shape (ftsl::BrItem), never its meaning.
    //
    // The NESTING is the shape (axis 0 outermost, C order — the same layout `grid`'s
    // `data { … }` uses), so a shape need never be spelled; the array must be rectangular.
    // The domain is the UNIT box per axis (lo 0, hi 1), NOT the `grid` element's default
    // index lattice: an inline literal has no domain of its own and is overwhelmingly
    // read at normalized coordinates (`u`, `v`), whereas a standalone `grid` is a data
    // container whose sample spacing is the meaningful thing.

    // The comma in an array, by the value syntax every reader of it shares (TODO.md's
    // locked color-vector / array syntax; loom/grammar/values.py and loom.textvalue's
    // Grid text read it so). The lexer does not split at a comma, so one reaches here
    // glued to an entry (`0,`), joining two (`0,1`), or as a word of its own. At one
    // bracket level, between lone items a comma only separates them (`[0, 0.5, 1]` is
    // `[0 0.5 1]`, `[[0 1], [2 3]]` is `[[0 1][2 3]]`); between runs of items side by
    // side it ends a row, since side by side binds tighter (`[0 0.5, 1 0.2]` is
    // `[[0 0.5][1 0.2]]`, `[[0 1][2 3], [4 5][6 7]]` is 2 x 2 x 2) -- the reading a
    // record's stop ladder (record_ladder.h) gives the same text.
    // A comma inside parentheses belongs to its entry. `raw` is one level's items as the
    // front end collected them, a level that holds a comma (flattenArray walks the others as
    // they are); `out` gets them with the commas spent (ArrayItem: a pointer to a raw item no
    // comma split, else a word or a row a comma made, so nothing is copied but the words a
    // comma did split). False, with `err` saying why, for a comma with no entry before or
    // after it.
    struct ArrayItem {
        const BrItem*          raw = nullptr;   // an item of the level as the front end gave it
        std::string            word;            // else a word a comma split off one
        std::vector<ArrayItem> row;             // else a row the level's commas made (isRow)
        bool                   isRow = false;
        bool isGroup() const { return isRow || (raw && raw->isGroup); }
        const std::string& text() const { return raw ? raw->word : word; }
    };
    static bool applyArrayCommas(const std::vector<BrItem>& raw, std::vector<ArrayItem>& out,
                                 std::string& err) {
        std::vector<std::vector<ArrayItem>> runs(1);
        runs.back().reserve(raw.size());
        bool comma = false;
        auto entry = [&](std::string word) {
            ArrayItem w; w.word = std::move(word);
            runs.back().push_back(std::move(w));
        };
        for (const BrItem& it : raw) {
            if (it.isGroup || it.word.find(',') == std::string::npos) {
                ArrayItem a; a.raw = &it;
                runs.back().push_back(std::move(a));
                continue;
            }
            std::string buf;
            int paren = 0;
            for (const char c : it.word) {
                if (c == ',' && paren == 0) {
                    if (!buf.empty()) entry(std::exchange(buf, std::string()));
                    if (runs.back().empty()) { err = "a comma with no entry before it"; return false; }
                    runs.emplace_back();
                    comma = true;
                    continue;
                }
                if (c == '(') ++paren;
                else if (c == ')' && paren > 0) --paren;
                buf.push_back(c);
            }
            if (!buf.empty()) entry(std::move(buf));
        }
        if (comma && runs.back().empty()) { err = "a comma with no entry after it"; return false; }
        bool lone = true;
        for (const auto& r : runs) lone = lone && r.size() == 1;
        out.clear();
        if (runs.size() == 1) {
            out = std::move(runs[0]);
        } else if (lone) {
            for (auto& r : runs) out.push_back(std::move(r[0]));
        } else {
            for (auto& r : runs) {
                ArrayItem row; row.isRow = true; row.row = std::move(r);
                out.push_back(std::move(row));
            }
        }
        return true;
    }

    // Walk the raw bracket tree in C order, proving it RECTANGULAR (every group at a
    // given depth the same length) while collecting the per-axis extents. A level with no
    // comma -- nearly every one -- is walked as the front end gave it, so a big bracketed
    // grid is walked without a copy or an object per entry; one with a comma goes through
    // applyArrayCommas first. Both through the one flattenLevel.
    bool flattenArray(const std::vector<BrItem>& raw, int depth,
                      std::vector<int>& shape, std::vector<std::string>& out,
                      const std::string& who, const char* raggedHint = "") {
        const bool comma = std::any_of(raw.begin(), raw.end(), [](const BrItem& it) {
            return !it.isGroup && it.word.find(',') != std::string::npos;
        });
        if (!comma) return flattenLevel(raw, depth, shape, out, who, raggedHint);
        std::vector<ArrayItem> items;
        std::string commaErr;
        if (!applyArrayCommas(raw, items, commaErr)) {
            fail(who + ": " + commaErr + " at axis " + std::to_string(depth) + " of the array");
            return false;
        }
        return flattenLevel(items, depth, shape, out, who, raggedHint);
    }
    // An entry of a level, a raw one or one with its level's commas spent: whether it is a group, its text,
    // and the next level down.
    static bool isGroupItem(const BrItem& it) { return it.isGroup; }
    static bool isGroupItem(const ArrayItem& it) { return it.isGroup(); }
    static const std::string& itemText(const BrItem& it) { return it.word; }
    static const std::string& itemText(const ArrayItem& it) { return it.text(); }
    bool flattenGroup(const BrItem& it, int depth, std::vector<int>& shape, std::vector<std::string>& out,
                      const std::string& who) {
        return flattenArray(it.items, depth, shape, out, who);
    }
    bool flattenGroup(const ArrayItem& it, int depth, std::vector<int>& shape, std::vector<std::string>& out,
                      const std::string& who) {
        return it.isRow ? flattenLevel(it.row, depth, shape, out, who, "")
                        : flattenArray(it.raw->items, depth, shape, out, who);
    }
    // One level, its commas spent (Item: ArrayItem) or none there (Item: BrItem).
    template <class Item>
    bool flattenLevel(const std::vector<Item>& items, int depth,
                      std::vector<int>& shape, std::vector<std::string>& out,
                      const std::string& who, const char* raggedHint) {
        if (items.empty()) { fail(who + ": empty `[ ]` group"); return false; }
        const bool grouped = isGroupItem(items[0]);
        for (const Item& it : items) {
            if (isGroupItem(it) != grouped) {
                fail(who + ": axis " + std::to_string(depth) +
                     " mixes numbers with nested `[ … ]` groups");
                return false;
            }
        }
        if ((int)shape.size() == depth) shape.push_back((int)items.size());
        else if (shape[depth] != (int)items.size()) {
            fail(who + ": ragged — axis " + std::to_string(depth) + " has both " +
                 std::to_string(shape[depth]) + " and " + std::to_string(items.size()) +
                 " entries; every group at the same nesting level must be the same length" +
                 raggedHint);
            return false;
        }
        if (!grouped) {
            for (const Item& it : items) {
                const std::string& w = itemText(it);
                if (!isNumber(w)) {
                    fail(who + ": non-numeric entry '" + w + "' in an inline array");
                    return false;
                }
                out.push_back(w);
            }
            return true;
        }
        for (const Item& it : items)
            if (!flattenGroup(it, depth + 1, shape, out, who)) return false;
        return true;
    }

    // Split a sample call's `( … )` text into its top-level, comma-separated arguments,
    // and report whether any of them carries a top-level `=` (the keyword `formal=driver`
    // form). Top-level means "not inside a nested paren/bracket group", so a composed
    // coordinate keeps its own commas to itself. As in `parseBindArgs`, a top-level `=`
    // is unambiguously a binding because the pattern language has no comparison operators.
    // `kwAt` is the index of the FIRST keyword argument, or -1.
    static void splitCallArgs(const std::string& call, std::vector<std::string>& out,
                              int& kwAt, std::string& kwFormal) {
        out.clear(); kwAt = -1; kwFormal.clear();
        if (call.size() <= 2) return;                       // `()` — no arguments at all
        const std::string in = call.substr(1, call.size() - 2);
        int depth = 0; size_t start = 0;
        std::vector<std::string> raw;
        for (size_t i = 0; i <= in.size(); ++i) {
            if (i == in.size() || (in[i] == ',' && depth == 0)) {
                raw.push_back(trimWs(in.substr(start, i - start)));
                start = i + 1;
                continue;
            }
            char c = in[i];
            if (c == '(' || c == '[') ++depth;
            else if (c == ')' || c == ']') --depth;
        }
        for (size_t k = 0; k < raw.size(); ++k) {
            const std::string& seg = raw[k];
            out.push_back(seg);
            if (kwAt >= 0) continue;
            int d = 0;
            for (size_t i = 0; i < seg.size(); ++i) {
                char c = seg[i];
                if (c == '(' || c == '[') ++d;
                else if (c == ')' || c == ']') --d;
                else if (c == '=' && d == 0) {
                    kwAt = (int)k;
                    kwFormal = trimWs(seg.substr(0, i));
                    break;
                }
            }
        }
    }

    // Parse an array literal's `[ … ]` TEXT back into the same BrItem tree the grammar
    // builds at a value site. Needed because a literal COMPOSED inside another one's
    // sample call — `[0 1]([0.2 0.8](u))` — reaches the loader as raw characters inside a
    // single PARENWORD token, not as a reduced bracket group: the lexer deliberately does
    // not treat `(` as a delimiter (that is exactly what keeps an expression like
    // `sin(2*pi*u)` one token), so everything between a call's parens is text by
    // construction. The splitting rule here is the tokenizer's own — whitespace separates
    // entries, `[`/`]` nest, and a paren group is held together so `[f(a b) 2]` keeps its
    // call whole — which is what makes a composed literal read identically to a written-out
    // one. On success `i` sits one past the closing `]`; on failure `err` says why.
    static bool parseArrayText(const std::string& t, size_t& i,
                               std::vector<BrItem>& out, std::string& err) {
        ++i;                                         // past the '['
        for (;;) {
            while (i < t.size() && (t[i] == ' ' || t[i] == '\t')) ++i;
            if (i >= t.size()) { err = "unbalanced `[`"; return false; }
            if (t[i] == ']') { ++i; return true; }
            if (t[i] == '[') {
                BrItem g; g.isGroup = true;
                if (!parseArrayText(t, i, g.items, err)) return false;
                out.push_back(std::move(g));
                continue;
            }
            const size_t s = i;
            int d = 0;
            while (i < t.size()) {
                const char c = t[i];
                if (c == '(') ++d;
                else if (c == ')') {
                    if (d == 0) { err = "unbalanced `)`"; return false; }
                    --d;
                } else if (d == 0 && (c == ' ' || c == '\t' || c == '[' || c == ']')) break;
                ++i;
            }
            BrItem w; w.word = t.substr(s, i - s);
            out.push_back(std::move(w));
        }
    }

    static void addGenStmt(Block& blk, const char* key, std::vector<std::string> words, int line) {
        Stmt t; t.key = key; t.line = line; t.val.words = std::move(words);
        blk.words.push_back(t.key);
        for (const auto& w : t.val.words) blk.words.push_back(w);
        blk.stmts.push_back(std::move(t));
    }

    // Flatten ONE literal into an anonymous `grid __arrN` block (appended to `gen`) and
    // check its sample call against the nesting. Shared by the two places a literal can
    // appear: at a VALUE SITE (desugarOne, which additionally wraps the grid in a
    // `pattern` so a statement has a name to reference) and COMPOSED inside another
    // literal's sample call (desugarNestedLiterals), which needs the grid ALONE — because
    // `grid:NAME(coords)` is already a legal pattern-expression term, so a composed
    // literal costs one block instead of two and needs no name at the ftsl level at all.
    // `call` is always the AUTHOR's text: arity and shape are checked, and errors phrased,
    // against what they wrote — never against the rewritten text the composer produces.
    bool buildArrayGrid(const std::vector<BrItem>& items, const std::string& call,
                        const std::string& who, int line,
                        std::vector<Block>& gen, int& n, std::string& outName) {
        const std::string nm = "__arr" + std::to_string(n++);
        std::vector<int> shape;
        std::vector<std::string> flat;
        if (!flattenArray(items, 0, shape, flat, who,
                          " (use a named `scatter` element for irregular data)")) return false;
        if ((int)shape.size() > PAT_ND_MAX_DIM) {
            fail(who + ": " + std::to_string(shape.size()) + " nested axes exceeds the " +
                 std::to_string((int)PAT_ND_MAX_DIM) + "-D limit");
            return false;
        }
        // Arity and argument SHAPE are checked HERE, not left to the generated grid sample,
        // so the message can talk about what the author wrote (`[…](u)`) instead of a name
        // they never chose.
        {
            std::vector<std::string> args;
            int kwAt = -1; std::string kwFormal;
            splitCallArgs(call, args, kwAt, kwFormal);
            // Emptiness before arity: `(u,)` is a stray comma, not a 2-D call, and saying so
            // beats "the array is 1-D but the call gives 2 coordinates".
            for (size_t k = 0; k < args.size(); ++k) {
                if (!args[k].empty()) continue;
                fail(who + ": axis " + std::to_string(k) + " of the sample call `" + call +
                     "` is empty — every axis needs a coordinate expression");
                return false;
            }
            if ((int)args.size() != (int)shape.size()) {
                fail(who + ": the array is " + std::to_string(shape.size()) +
                     "-D but its sample call `" + call + "` gives " +
                     std::to_string(args.size()) + " coordinate(s) — one per nesting level");
                return false;
            }
            // --- PINNED SEMANTICS: an inline literal's axes carry no names ------------
            // `formal=driver` binds a name belonging to the CALLEE. A material, a material
            // property and a named pattern all have callee-side input names, so `mat(a=u)`
            // / `src.reflect(u=v)` are meaningful there. An inline array literal has no
            // such namespace: its axes are positional and anonymous, and the names in its
            // own tuple are DRIVERS (coordinate expressions), not formals. Accepting
            // `[0 1](a=u)` would therefore have to invent a per-material default for `a`,
            // which two literals in one material could contradict — so it is refused, and
            // the message names the two spellings that actually do the two things an
            // author can mean.
            if (kwAt >= 0) {
                fail(who + ": `" + args[kwAt] + "` — an inline array literal's axes are "
                     "positional and unnamed, so a `formal=driver` argument has no formal "
                     "to bind. Its sample call takes DRIVERS: write `[…](" +
                     trimWs(args[kwAt].substr(args[kwAt].find('=') + 1)) +
                     ")` to spend the axis here, or `[…](" + kwFormal +
                     ")` to leave it free and rebind it where the material is USED — "
                     "`material mat(" + args[kwAt] + ")`");
                return false;
            }
        }

        Block g;
        g.type = "grid";
        g.name = nm;
        {
            std::vector<std::string> sh;
            for (int d : shape) sh.push_back(std::to_string(d));
            addGenStmt(g, "shape", sh, line);
            addGenStmt(g, "lo", std::vector<std::string>(shape.size(), "0"), line);
            addGenStmt(g, "hi", std::vector<std::string>(shape.size(), "1"), line);
            addGenStmt(g, "data", flat, line);
        }
        gen.push_back(std::move(g));
        // Re-attribute anything that goes wrong inside the generated block (an unknown
        // identifier in a coordinate, a `tex:` out of scope, …) back to the literal the
        // author actually wrote — `__arrN` is a name they never chose and cannot search
        // for. The grid and its wrapping pattern share the one name, so one entry covers
        // both.
        genSite_[nm] = who + ": the inline array literal's sample call `" + call + "`";
        outName = nm;
        return true;
    }

    // Rewrite a sample call's text, replacing every array literal COMPOSED inside it with
    // a reference to its own freshly-generated grid, so that `[0 1]([0.2 0.8](u))` ends up
    // as `grid:__arr1(grid:__arr0(u))` — TODO.md's `coord = NAME | NUMBER | value`, where
    // a coordinate may itself be a sampled value. Recursion is on the call text, so the
    // composition nests to any depth.
    //
    // The inner grids are emitted BEFORE the outer block that references them; ordering is
    // not actually load-bearing (the data pass registers every grid before any pattern
    // compiles), but emitting a definition before its use keeps the generated scene
    // readable when dumped.
    //
    // This is also the only place that can diagnose a malformed composed literal: the lexer
    // captures the whole call as one PARENWORD without balance-checking the brackets inside
    // it (see ftsl_scene.epeg), precisely so that the complaint can be phrased against the
    // author's own source instead of surfacing as a token that mysteriously fails to match.
    bool desugarNestedLiterals(const std::string& text, const std::string& who, int line,
                               std::vector<Block>& gen, int& n, std::string& out) {
        out.clear();
        for (size_t i = 0; i < text.size(); ) {
            if (text[i] != '[') { out += text[i++]; continue; }
            const size_t at = i;
            // The pattern language has NO bracket syntax of its own, so a `[` here always
            // opens a composed literal — but one written flush against an identifier
            // (`f[0 1](u)`) is a typo, not a composition. Caught before the substitution
            // rather than after, because the rewrite would otherwise glue the author's
            // token to the generated name and report an "unknown identifier `fgrid`" that
            // appears nowhere in their file.
            if (at > 0) {
                const char p = text[at - 1];
                if (std::isalnum((unsigned char)p) || p == '_' || p == '.' || p == ':') {
                    fail(who + ": an array literal composed into a sample call has to stand "
                         "on its own as a coordinate, but this one directly follows `" +
                         std::string(1, p) + "` — separate them, or drop the stray text");
                    return false;
                }
            }
            std::vector<BrItem> items;
            std::string arrErr;
            if (!parseArrayText(text, i, items, arrErr)) {
                fail(who + ": " + arrErr + " in the array literal composed into the sample call "
                     "at `" + text.substr(at) + "`");
                return false;
            }
            const std::string lit = text.substr(at, i - at);
            if (i >= text.size() || text[i] != '(') {
                fail(who + ": the array literal `" + lit + "` composed into a sample call "
                     "needs its own trailing call naming the coordinates it is read at — "
                     "e.g. `" + lit + "(u)`");
                return false;
            }
            const size_t cs = i;
            int d = 0;
            for (; i < text.size(); ++i) {
                if (text[i] == '(') ++d;
                else if (text[i] == ')' && --d == 0) { ++i; break; }
            }
            if (d != 0) {
                fail(who + ": unbalanced `(` in the sample call of the composed array "
                     "literal `" + lit + "` at `" + text.substr(cs) + "`");
                return false;
            }
            const std::string innerCall = text.substr(cs, i - cs);
            std::string innerOut;
            if (!desugarNestedLiterals(innerCall, who, line, gen, n, innerOut)) return false;
            std::string nm;
            if (!buildArrayGrid(items, innerCall, who, line, gen, n, nm)) return false;
            out += "grid:" + nm + innerOut;
        }
        return true;
    }

    // Turn ONE literal into its `grid` + `pattern` pair (appended to `gen`) and rewrite
    // the statement's value to reference the generated pattern.
    bool desugarOne(Stmt& s, std::vector<Block>& gen, int& n) {
        const ArrayLit& a = *s.val.array;
        const std::string who = "line " + std::to_string(a.line) + ": `" + s.key + "`";
        if (a.call.empty()) {
            // Two ways to finish an array, and the message names both: SPEND the axis here
            // (`(u)`), or leave it as a FORMAL for whoever uses the material (`(a)`, bound
            // at the use site by `mat(a=u)`). The second is the "unsaturated, completed by
            // the user" case from the design — in ftrace it is spelled by naming `a`, the
            // one input with no per-hit intrinsic, rather than by omitting the call.
            fail(who + ": an inline array literal needs a trailing sample call naming the "
                 "coordinates it is read at — e.g. `[0 1](u)`, or `[[0 1][2 3]](u,v)` for "
                 "2-D. To leave the choice to whoever USES this material, name the free "
                 "input instead — `[0 1](a)` — and bind it at the use site with "
                 "`material mat(a=u)`. Write the call with nothing between it and the `]`.");
            return false;
        }
        if (!s.val.words.empty()) {
            fail(who + ": an inline array literal must be the whole value, but it follows '" +
                 s.val.words.back() + "'");
            return false;
        }
        // A literal composed INSIDE this one's sample call becomes its own grid first, and
        // the call text is rewritten to reference it. The rewritten text is used ONLY for
        // the generated expression: every message stays phrased against `a.call`, which is
        // what the author actually wrote.
        std::string emitCall;
        if (!desugarNestedLiterals(a.call, who, a.line, gen, n, emitCall)) return false;

        std::string nm;
        if (!buildArrayGrid(a.items, a.call, who, a.line, gen, n, nm)) return false;

        Block p;
        p.type = "pattern";
        p.name = nm;
        addGenStmt(p, "expr", {"grid:" + nm + emitCall}, a.line);
        gen.push_back(std::move(p));

        s.val.array.reset();
        s.val.words.push_back("pattern:" + nm);
        return true;
    }

    // The mirror of the case above: an array literal composed into a NAMED table's sample
    // call, `reflect grid:ramp([0.2 0.8](u))`. Here there is no `ArrayLit` at all — the
    // whole thing lexed as one WORD — so the rewrite happens on the token text, and what
    // comes out (`grid:ramp(grid:__arrN(u))`) is compiled by `tableCallPattern` later.
    // Both directions of composition therefore run through the one `desugarNestedLiterals`.
    bool desugarTableCall(Stmt& s, std::vector<Block>& gen, int& n) {
        std::string& w0 = s.val.words[0];
        const std::string who = "line " + std::to_string(s.line) + ": `" + s.key + "`";
        std::string out;
        if (!desugarNestedLiterals(w0, who, s.line, gen, n, out)) return false;
        w0 = out;
        return true;
    }

    bool desugarArrays(std::vector<Block>& blocks) {
        std::vector<Block> gen;
        int n = 0;
        // A block's flat `words` dump is a mirror of its statements (key, then value
        // words), so any block whose statements changed has to be re-mirrored — some
        // bodies (`palette`, `data`) are read through `words` rather than `stmts`.
        std::function<bool(Block&)> visit = [&](Block& b) -> bool {
            // A `grid`/`scatter` element's own `data [ … ]` is that element's samples, not
            // a value-site literal: nesting there is the element's shape and there is no
            // sample call to make. Its bracket group is read by addGrid / addScatter.
            if (b.type == "grid" || b.type == "scatter") return true;
            bool touched = false;
            for (auto& s : b.stmts) {
                if (s.val.array) { if (!desugarOne(s, gen, n)) return false; touched = true; }
                else if (!s.val.words.empty() && isTableCallHead(s.val.words[0]) &&
                         s.val.words[0].find('[') != std::string::npos) {
                    if (!desugarTableCall(s, gen, n)) return false;
                    touched = true;
                }
                if (s.val.block) { if (!visit(*s.val.block)) return false; }
            }
            if (touched && !b.words.empty()) {
                b.words.clear();
                for (const auto& s : b.stmts) {
                    b.words.push_back(s.key);
                    for (const auto& w : s.val.words) b.words.push_back(w);
                }
            }
            return true;
        };
        for (auto& b : blocks) if (!visit(b)) return false;
        for (auto& g : gen) blocks.push_back(std::move(g));
        return true;
    }

    // ---- N-D sampled arrays (`grid`) ----
    //   grid "name" {
    //       shape 3 4                 # sample counts per axis, axis 0 outermost (C order)
    //       lo 0 0                    # box corner: absent -> zeros, one number -> broadcast
    //       hi 1 1                    # absent -> unit-spacing index lattice, one -> isotropic
    //       outside clamp             # clamp (default) | wrap | extrapolate
    //       data { 0 1 2  3 4 5  … }  # product(shape) numbers, C order
    //   }
    // Sampled from any pattern expression as `grid:<name>(c0, …)` with one coordinate
    // per axis. Coordinates are the grid's OWN units and are NOT scaled by the scene's
    // `units` setting — like `pattern`'s `scale`/`size`, a grid is unit-agnostic; author
    // `lo`/`hi` in whatever the expression feeding it produces (metres, u/v, …).
    static bool parseGridOutside(const std::string& s, PatGridOutside& out) {
        if (s == "clamp" || s == "edge")   { out = PatGridOutside::Clamp;       return true; }
        if (s == "wrap"  || s == "repeat") { out = PatGridOutside::Wrap;        return true; }
        if (s == "extrapolate" || s == "extend") { out = PatGridOutside::Extrapolate; return true; }
        return false;
    }

    bool addGrid(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("grid needs a \"name\""); return false; }
        if (gridIndex_.count(b.name)) { fail("duplicate grid name '" + b.name + "'"); return false; }
        const std::string who = genWho("grid", b.name);

        // Samples: a `data { … }` brace body (the flat-word list form `palette {}` uses),
        // an inline `data 1 2 3` line, or a BRACKETED `data [[0 1 2][3 4 5]]` whose nesting
        // IS the shape (loom's data.Grid constructor rule — a shape you cannot get wrong,
        // because it is not written down twice). In the two flat forms, nesting/newlines
        // inside the body are pure formatting and C order is the shape.
        const Stmt* ds = find(b, "data");
        if (!ds) { fail(who + " needs a `data { … }` list of numbers"); return false; }
        std::vector<int> shape;            // filled from the nesting when `data` is bracketed
        std::vector<float> samples;
        if (ds->val.array) {
            if (!ds->val.array->call.empty()) {
                fail(who + ": `data` is this grid's own samples, so it takes no `" +
                     ds->val.array->call + "` sample call — the call belongs at a value site "
                     "that reads the grid, e.g. `grid:" + b.name + "(u)`");
                return false;
            }
            std::vector<std::string> words;
            if (!flattenArray(ds->val.array->items, 0, shape, words, who + " `data`")) return false;
            // Only NESTING carries a shape. A single flat `data [0 1 2 3]` is just the
            // bracketed spelling of the flat list, so an explicit `shape` still folds it.
            if (shape.size() < 2) shape.clear();
            samples.reserve(words.size());
            for (const auto& w : words) {
                double v;
                if (!parseNumber(w, v)) { fail(who + ": non-numeric sample '" + w + "' in `data`"); return false; }
                samples.push_back((float)v);
            }
        } else {
            if (ds->val.block) markAllUsed(*ds->val.block);   // a flat numeric sample list
            const std::vector<std::string>& dw = ds->val.block ? ds->val.block->words : ds->val.words;
            samples.reserve(dw.size());
            for (const auto& w : dw) {
                double v;
                if (!parseNumber(w, v)) { fail(who + ": non-numeric sample '" + w + "' in `data`"); return false; }
                samples.push_back((float)v);
            }
        }
        if (samples.empty()) { fail(who + ": `data` is empty"); return false; }

        // Shape. Absent means "1-D, as long as the data" — the common ramp/LUT case. An
        // explicit `shape` is how a FLAT list is folded; alongside bracketed data it is
        // redundant, so it is accepted only when it agrees (and named when it doesn't).
        if (const Stmt* ss = find(b, "shape")) {
            std::vector<int> given;
            for (const auto& w : ss->val.words) {
                if (!isNumber(w)) { fail(who + ": non-numeric `shape` entry '" + w + "'"); return false; }
                int n = (int)num(w);
                if (n < 1) { fail(who + ": `shape` entries must be >= 1"); return false; }
                given.push_back(n);
            }
            if (!shape.empty() && given != shape) {
                auto join = [](const std::vector<int>& v) {
                    std::string s;
                    for (size_t k = 0; k < v.size(); ++k) { if (k) s += " "; s += std::to_string(v[k]); }
                    return s;
                };
                fail(who + ": `shape " + join(given) + "` disagrees with the nesting of `data`, "
                     "which is " + join(shape) + " — with bracketed data the shape is the nesting, "
                     "so just drop the `shape` line");
                return false;
            }
            if (shape.empty()) shape = given;
        }
        if (shape.empty()) shape.push_back((int)samples.size());
        if ((int)shape.size() > PAT_ND_MAX_DIM) {
            fail(who + ": " + std::to_string(shape.size()) + " axes exceeds the " +
                 std::to_string((int)PAT_ND_MAX_DIM) + "-D limit");
            return false;
        }
        long long need = 1;
        for (int n : shape) need *= (long long)n;
        if (need != (long long)samples.size()) {
            fail(who + ": `shape` wants " + std::to_string(need) + " samples but `data` has " +
                 std::to_string(samples.size()));
            return false;
        }

        PatGrid g;
        g.ndim = (int)shape.size();
        for (int a = 0; a < g.ndim; ++a) g.shape[a] = shape[a];

        // Read an axis-vector setting: absent -> `have=false`, one number -> broadcast,
        // exactly ndim numbers -> per-axis. Anything else is an authoring error.
        auto axisVec = [&](const char* key, double* out, bool& have, bool& scalar) -> bool {
            have = false; scalar = false;
            const Stmt* s = find(b, key);
            if (!s) return true;
            std::vector<double> v;
            for (const auto& w : s->val.words) {
                if (!isNumber(w)) { fail(who + std::string(": non-numeric `") + key + "` entry '" + w + "'"); return false; }
                v.push_back(num(w));
            }
            if (v.empty()) return true;
            if ((int)v.size() == 1) { scalar = true; for (int a = 0; a < g.ndim; ++a) out[a] = v[0]; }
            else if ((int)v.size() == g.ndim) { for (int a = 0; a < g.ndim; ++a) out[a] = v[a]; }
            else {
                fail(who + std::string(": `") + key + "` needs 1 or " + std::to_string(g.ndim) + " numbers");
                return false;
            }
            have = true;
            return true;
        };

        bool haveLo = false, loScalar = false, haveHi = false, hiScalar = false;
        double lo[PAT_ND_MAX_DIM] = {0, 0, 0, 0};
        double hi[PAT_ND_MAX_DIM] = {0, 0, 0, 0};
        if (!axisVec("lo", lo, haveLo, loScalar)) return false;
        if (!axisVec("hi", hi, haveHi, hiScalar)) return false;
        (void)loScalar;
        // `hi` defaults mirror loom's Grid._resolve_hi:
        //   absent  -> the unit-spacing INDEX lattice, hi[a] = lo[a] + shape[a] - 1
        //   scalar  -> an ISOTROPIC lattice: spacing is set by axis 0, other axes follow
        //   vector  -> the exact box
        if (!haveHi) {
            for (int a = 0; a < g.ndim; ++a) hi[a] = lo[a] + double(g.shape[a] - 1);
        } else if (hiScalar) {
            const double h = (g.shape[0] > 1) ? (hi[0] - lo[0]) / double(g.shape[0] - 1) : 0.0;
            for (int a = 0; a < g.ndim; ++a) hi[a] = lo[a] + h * double(g.shape[a] - 1);
        }
        for (int a = 0; a < g.ndim; ++a) {
            if (g.shape[a] > 1 && hi[a] == lo[a]) {
                fail(who + ": axis " + std::to_string(a) + " has " + std::to_string(g.shape[a]) +
                     " samples but a zero-width extent (lo == hi)");
                return false;
            }
            g.lo[a] = lo[a];
            g.hi[a] = hi[a];
        }

        std::string os = strOf(b, "outside", "clamp");
        if (!parseGridOutside(os, g.outside)) {
            fail(who + ": unknown `outside` '" + os + "' (clamp|wrap|extrapolate)");
            return false;
        }

        // Samples go into ONE shared pool; the header points at its run by OFFSET, never
        // by pointer — the pool grows as later grids load, and that is also the exact
        // flat layout the GPU uploads.
        g.off   = (int)L.scene.dataPool.size();
        g.count = (int)samples.size();
        L.scene.dataPool.insert(L.scene.dataPool.end(), samples.begin(), samples.end());
        int id = (int)L.scene.grids.size();
        L.scene.grids.push_back(g);
        gridIndex_[b.name] = id;
        return true;
    }

    // ---- `sdf "name" { object "mesh" res N pad D }` — a measured distance grid ----
    //
    // O3 stage 3. A distance-to-mesh field: `grid:<name>(x, y, z)` reads the signed
    // distance in world units to the named mesh, negative inside. It is deliberately a
    // GRID and not a new pattern variable, because a grid already reaches every place a
    // field could be wanted — a material's slot or `weight_map`, an `isosurface` leaf, a
    // medium's `density`/`ior` program, a `camera_curve` driver — on both backends,
    // through code that is already written and already uploaded to the device. The whole
    // feature is therefore a bake plus a header; the VM learns nothing new.
    //
    // Why this is the third leg of O3: `curv` reads the shape of the surface a point is
    // ON and `cavity` reads how enclosed it is, but neither can answer "how far is this
    // point from that object over there" — the question behind moss creeping up from the
    // ground, frost thickening away from a heat source, wear radiating from a contact, or
    // fog that hugs a silhouette. That question is non-local in a way no per-hit property
    // can be, and unlike `cavity` it is about a NAMED object rather than everything.
    //
    // Two-phase, and the split is forced: the name must resolve before patterns compile,
    // the data cannot exist before geometry loads. `reserveSdf` runs in Pass 1a' and
    // registers an empty 3-D header; `fillSdfs` runs after Pass 3 and fills it.
    struct PendingSdf {
        const Block* blk = nullptr;
        int gridId = -1;
    };
    std::vector<PendingSdf> pendingSdfs_;

    bool reserveSdf(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("sdf needs a \"name\""); return false; }
        if (gridIndex_.count(b.name)) {
            fail("duplicate grid/sdf name '" + b.name + "' — an `sdf` registers under the "
                 "same `grid:` namespace it is read through");
            return false;
        }
        const std::string who = genWho("sdf", b.name);
        if (!find(b, "object")) {
            fail(who + " needs `object \"<mesh name>\"` — the geometry to measure distance to");
            return false;
        }
        // The header is real (ndim 3, so `grid:name(x,y,z)` type-checks and any other
        // arity is rejected at compile time) but holds no samples yet; `patGridSample`
        // reads count <= 0 as 0, which is why an unbaked read has to be refused rather
        // than left to return a plausible-looking zero.
        PatGrid g;
        g.ndim = 3;
        for (int a = 0; a < 3; ++a) { g.shape[a] = 1; g.lo[a] = 0; g.hi[a] = 1; }
        g.outside = PatGridOutside::Clamp;
        g.off = 0; g.count = 0;
        PendingSdf ps;
        ps.gridId = (int)L.scene.grids.size();
        ps.blk = &b;
        L.scene.grids.push_back(g);
        gridIndex_[b.name] = ps.gridId;
        pendingSdfs_.push_back(ps);
        return true;
    }

    // Is `nodes` reading a grid slot that is still an unbaked `sdf`? Called from the two
    // places a pattern is EVALUATED during the load rather than during the render — a
    // procedural `texture`'s bake and a `camera_curve` driver — where the samples genuinely
    // do not exist yet. Without this the read would quietly return 0, which for a distance
    // field means "exactly on the surface" and would look like a plausible result.
    bool rejectUnbakedSdf(const std::vector<PatNode>& nodes, const std::string& who,
                          const char* what) {
        if (pendingSdfs_.empty()) return true;
        for (const PatNode& nd : nodes) {
            if (nd.op != PatOp::Grid) continue;
            for (const PendingSdf& ps : pendingSdfs_) {
                if (ps.gridId != (int)nd.a) continue;
                fail(who + ": `grid:" + ps.blk->name + "` is a baked `sdf`, and " +
                     std::string(what) + " is evaluated while the scene is still loading — "
                     "before the geometry it measures exists. Read it from a material, a "
                     "medium or an `isosurface` field instead, which are evaluated during "
                     "the render.");
                return false;
            }
        }
        return true;
    }

    bool fillSdfs(Loaded& L) {
        for (const PendingSdf& ps : pendingSdfs_) {
            if (stopped()) return false;
            const Block& b = *ps.blk;
            const std::string who = genWho("sdf", b.name);
            const std::string onm = strOf(b, "object", "");

            // Resolve the named object to a run of WORLD triangles. Same registry the
            // medium's `bounds { object … }` uses, and the same two failure modes.
            const MeshGroup* grp = nullptr;
            for (const MeshGroup& mg : L.scene.meshGroups)
                if (mg.name == onm) { grp = &mg; break; }
            if (!grp || grp->triCount == 0) {
                fail(who + ": `object \"" + onm + "\"` names no mesh with world triangles" +
                     std::string((grp && grp->blasId >= 0)
                         ? " (it is an INSTANCED mesh_asset, whose triangles live in object "
                           "space behind a BLAS; measure a non-instanced `mesh` block instead)"
                         : " — give the name of a `mesh` block"));
                return false;
            }

            const int res = (int)dblOf(b, "res", 96.0);
            if (res < 8 || res > 512) { fail(who + ": `res` must be 8..512"); return false; }

            // `pad` is how far OUTSIDE the mesh the field is measured, and it is the
            // feature's real control: outside the lattice the sampler clamps, so a mask
            // keyed on distance simply stops changing there. Default is a quarter of the
            // object's longest axis — enough for the "band hugging the object" idiom this
            // exists for, and a value the author is expected to raise when the effect is
            // supposed to reach across the room.
            Vec3 blo(1e300, 1e300, 1e300), bhi(-1e300, -1e300, -1e300);
            for (size_t t = 0; t < grp->triCount; ++t) {
                const Tri& tr = L.scene.tris[grp->triStart + t];
                for (const Vec3& v : {tr.v0, tr.v1, tr.v2}) {
                    blo.x = std::min(blo.x, v.x); blo.y = std::min(blo.y, v.y); blo.z = std::min(blo.z, v.z);
                    bhi.x = std::max(bhi.x, v.x); bhi.y = std::max(bhi.y, v.y); bhi.z = std::max(bhi.z, v.z);
                }
            }
            const Vec3 bext = bhi - blo;
            const double longest = std::max(bext.x, std::max(bext.y, bext.z));
            // The default is already in internal units (it is derived from the world AABB),
            // so only an AUTHORED `pad` goes through Len().
            const double pad = find(b, "pad") ? Len(dblOf(b, "pad", 0.0)) : 0.25 * longest;
            if (pad < 0.0) { fail(who + ": `pad` is a distance and cannot be negative"); return false; }

            meshvox::SdfBake bake = meshvox::bakeSignedDistance(
                L.scene.tris.data(), grp->triStart, grp->triCount, res, pad);
            if (stopped()) return false;
            if (bake.empty()) {
                fail(who + ": the bake produced an empty lattice (degenerate mesh, or a "
                     "`res`/`pad` combination asking for more than 120 M samples)");
                return false;
            }

            PatGrid& g = L.scene.grids[ps.gridId];
            g.ndim = 3;
            g.shape[0] = bake.nx; g.shape[1] = bake.ny; g.shape[2] = bake.nz;
            const Vec3 hic = bake.hiCorner();
            g.lo[0] = bake.lo.x; g.lo[1] = bake.lo.y; g.lo[2] = bake.lo.z;
            g.hi[0] = hic.x;     g.hi[1] = hic.y;     g.hi[2] = hic.z;
            std::string os = strOf(b, "outside", "clamp");
            if (!parseGridOutside(os, g.outside)) {
                fail(who + ": unknown `outside` '" + os + "' (clamp|wrap|extrapolate)");
                return false;
            }
            g.off   = (int)L.scene.dataPool.size();
            g.count = (int)bake.d.size();
            L.scene.dataPool.insert(L.scene.dataPool.end(), bake.d.begin(), bake.d.end());

            double inMost = 0.0;
            for (float v : bake.d) inMost = std::min(inMost, (double)v);
            std::fprintf(stderr,
                "[sdf] \"%s\": %d x %d x %d samples over %.4g m voxels (%zu tris, %.4g m pad, "
                "deepest interior %.4g m)\n", b.name.c_str(), bake.nx, bake.ny, bake.nz,
                bake.h, grp->triCount, pad, inMost);
            if (!(inMost < 0.0))
                std::fprintf(stderr,
                    "[sdf] warning: \"%s\" has no interior — the mesh is open, inside-out, or "
                    "thinner than one voxel, so the field is unsigned. Raise `res`.\n",
                    b.name.c_str());
        }
        pendingSdfs_.clear();
        return true;
    }

    // ---- N-D scattered samples (the ragged sibling of `grid`) ----
    //   scatter "name" {
    //       dim   2                   # coordinates per sample; absent -> 1
    //       power 2                   # Shepard exponent (absent -> 2); higher = tighter
    //       eps   1e-9                # squared-distance "this IS that sample" threshold
    //       data {                    # (dim + 1) numbers per sample: position…, value
    //           0 0   0.1
    //           1 0   0.9
    //           0.5 1 0.4
    //       }
    //   }
    // Sampled as `scatter:<name>(c0, …)` with one coordinate per dimension, exactly like
    // a grid — and like a grid, its coordinates are its OWN units, unscaled by `units`.
    // Use this where the data does NOT sit on a lattice; a `grid` is both smaller and
    // cheaper (O(2^ndim) vs O(count) per sample) whenever the data actually is regular.
    bool addScatter(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("scatter needs a \"name\""); return false; }
        if (scatterIndex_.count(b.name)) { fail("duplicate scatter name '" + b.name + "'"); return false; }
        const std::string who = "scatter '" + b.name + "'";

        PatScatter s;
        if (const Stmt* ds = find(b, "dim")) {
            if (ds->val.words.empty() || !isNumber(ds->val.words[0])) {
                fail(who + ": `dim` needs a number"); return false;
            }
            s.ndim = (int)num(*ds, 0);
            if (s.ndim < 1 || s.ndim > PAT_ND_MAX_DIM) {
                fail(who + ": `dim` must be 1.." + std::to_string((int)PAT_ND_MAX_DIM));
                return false;
            }
        }

        if (const Stmt* ps = find(b, "power")) {
            if (ps->val.words.empty() || !isNumber(ps->val.words[0])) {
                fail(who + ": `power` needs a number"); return false;
            }
            s.power = num(*ps, 0);
            if (!(s.power > 0.0)) { fail(who + ": `power` must be > 0"); return false; }
        }
        if (const Stmt* es = find(b, "eps")) {
            if (es->val.words.empty() || !isNumber(es->val.words[0])) {
                fail(who + ": `eps` needs a number"); return false;
            }
            s.eps = num(*es, 0);
            if (s.eps < 0.0) { fail(who + ": `eps` must be >= 0"); return false; }
        }

        // Samples: same flat-word `data { … }` body a grid uses, but read in strides of
        // (dim + 1) — the position's coordinates followed by that sample's value. One
        // interleaved list keeps a sample's position and value visually together, which
        // is the whole point of a scatter (they are not separable the way a lattice is).
        // Brackets are also accepted, and there the nesting carries the same meaning it
        // does for a grid: `data [[0 0 0.1][1 0 0.9]]` is one group PER SAMPLE, so the
        // stride is checked per group and a miscount names the offending sample.
        const Stmt* ds = find(b, "data");
        if (!ds) { fail(who + " needs a `data { … }` list of numbers"); return false; }
        const int stride = s.ndim + 1;
        std::vector<float> flat;
        if (ds->val.array) {
            if (!ds->val.array->call.empty()) {
                fail(who + ": `data` is this scatter's own samples, so it takes no `" +
                     ds->val.array->call + "` sample call — the call belongs at a value site "
                     "that reads it, e.g. `scatter:" + b.name + "(u)`");
                return false;
            }
            std::vector<int> shape;
            std::vector<std::string> words;
            if (!flattenArray(ds->val.array->items, 0, shape, words, who + " `data`")) return false;
            if (shape.size() > 2) {
                fail(who + ": `data` nests " + std::to_string(shape.size()) + " deep, but a "
                     "scatter's samples are a flat list or ONE group per sample");
                return false;
            }
            if (shape.size() == 2 && shape[1] != stride) {
                fail(who + ": each `data` group has " + std::to_string(shape[1]) + " numbers but "
                     "dim+1 = " + std::to_string(stride) + " (each sample is " +
                     std::to_string(s.ndim) + " coordinate(s) then its value)");
                return false;
            }
            flat.reserve(words.size());
            for (const auto& w : words) {
                double v;
                if (!parseNumber(w, v)) { fail(who + ": non-numeric entry '" + w + "' in `data`"); return false; }
                flat.push_back((float)v);
            }
        } else {
            if (ds->val.block) markAllUsed(*ds->val.block);   // a flat numeric sample list
            const std::vector<std::string>& dw = ds->val.block ? ds->val.block->words : ds->val.words;
            flat.reserve(dw.size());
            for (const auto& w : dw) {
                double v;
                if (!parseNumber(w, v)) { fail(who + ": non-numeric entry '" + w + "' in `data`"); return false; }
                flat.push_back((float)v);
            }
        }
        if (flat.empty()) { fail(who + ": `data` is empty"); return false; }
        if ((int)(flat.size() % (size_t)stride) != 0) {
            fail(who + ": `data` has " + std::to_string(flat.size()) + " numbers, which is not a " +
                 "multiple of dim+1 = " + std::to_string(stride) + " (each sample is " +
                 std::to_string(s.ndim) + " coordinate(s) then its value)");
            return false;
        }

        s.count = (int)(flat.size() / (size_t)stride);
        s.off   = (int)L.scene.dataPool.size();
        L.scene.dataPool.insert(L.scene.dataPool.end(), flat.begin(), flat.end());
        int id = (int)L.scene.scatters.size();
        L.scene.scatters.push_back(s);
        scatterIndex_[b.name] = id;
        return true;
    }

    // ---- parametric records (§records) ----
    // Parse a record domain: either one hyphen-joined token "LO-HI" (the common form,
    // e.g. `range 0-1`) or two number tokens (`range 0 1`). Requires HI > LO.
    static bool parseRecordDomain(const std::vector<std::string>& w, double& lo, double& hi) {
        if (w.size() == 2 && isNumber(w[0]) && isNumber(w[1])) {
            lo = ftsl::num(w[0]); hi = ftsl::num(w[1]); return hi > lo;   // static: checked numbers
        }
        if (w.size() == 1) {
            const std::string& s = w[0];
            // Split at a '-' that yields two numbers, skipping a leading sign and any
            // exponent marker (so "1e-3-2", "-1-1", "0.5-2.5" all parse).
            for (size_t k = 1; k < s.size(); ++k) {
                if (s[k] != '-') continue;
                char p = s[k - 1];
                if (p == 'e' || p == 'E' || p == '+' || p == '-') continue;
                std::string a = s.substr(0, k), b = s.substr(k + 1);
                if (isNumber(a) && isNumber(b)) { lo = ftsl::num(a); hi = ftsl::num(b); return hi > lo; }
            }
        }
        return false;
    }

    // Assign domain positions to a channel's stops: an author `p:<pos>` pins a stop;
    // the first/last unpinned stops anchor to lo/hi; each interior run of unpinned
    // stops spreads evenly between its fixed neighbours.
    static void redistributeStops(RecChannel& ch, double lo, double hi) {
        const int n = (int)ch.stops.size();
        std::vector<char> fixed(n, 0);
        for (int i = 0; i < n; ++i) fixed[i] = ch.stops[i].pinned ? 1 : 0;
        if (n == 1) { if (!fixed[0]) ch.stops[0].pos = lo; return; }
        if (!fixed[0])     { ch.stops[0].pos = lo;     fixed[0] = 1; }
        if (!fixed[n - 1]) { ch.stops[n - 1].pos = hi; fixed[n - 1] = 1; }
        int a = 0;
        while (a < n) {
            if (!fixed[a]) { ++a; continue; }
            int b = a + 1;
            while (b < n && !fixed[b]) ++b;
            if (b < n && b > a + 1) {
                double pa = ch.stops[a].pos, pb = ch.stops[b].pos;
                int gaps = b - a;
                for (int j = a + 1; j < b; ++j)
                    ch.stops[j].pos = pa + (pb - pa) * double(j - a) / double(gaps);
            }
            a = b;
        }
    }

    // Read one record channel line's stops — the **generalized stop grammar** (J3b
    // item 2, `src/record_ladder.h`). Three delimiters form a fixed precedence ladder:
    // whitespace binds tightest (juxtaposition -> a vector), comma looser (a new stop),
    // brackets are its parentheses. So structure comes from the delimiters alone and
    // the channel's arity only *validates*:
    //
    //     reflect  spectrum:steel spectrum:gold      # 2 colour-ref stops (as always)
    //     rough    0 0.4 1                           # 3 scalar stops    (as always)
    //     reflect  rgb 0 0 0, 1 1 1                  # 2 inline-colour stops (J3b item 1)
    //     reflect  rgb [0 0 0] [1 1 1]               # ...the same thing, bracket form
    //     tint     0 0 0,                            # ONE arity-3 stop (trailing comma)
    //
    // The whole thing is a strict ADDITIVE SUPERSET: a line using none of the ladder
    // delimiters and carrying no colour tag takes a path that is behaviourally the old
    // one — every word its own stop — so no record in the tree can reparse differently.
    // That is deliberate rather than incidental: records are data, and a silent change
    // in how an existing gradient is chopped into stops would show up only as a subtly
    // wrong render, which is exactly the class of regression worth designing out.
    //
    // A leading colour head (`rgb`/`hsv`/`hsl` and every upsampler variant — see
    // `isColourHead`) is the channel-level INLINE-COLOUR TAG: it fixes arity 3, so each
    // comma group (or the lone group) is one colour written in place, instead of a chain
    // of `spectrum:<name>` refs that each need their own top-level declaration.
    bool parseChannelStops(const std::string& recName, RecChannel& ch,
                           const std::vector<std::string>& words) {
        auto bad = [&](const std::string& m) {
            fail("record '" + recName + "' channel '" + ch.name + "': " + m);
            return false;
        };
        if (words.empty()) return bad("has no stops");

        // A leading colour head tags the whole channel and is not itself a stop.
        size_t first = 0;
        if (isColourHead(words[0])) {
            ch.space = words[0];
            first = 1;
            if (words.size() == 1) return bad("'" + ch.space + "' tag with no stops");
        }
        const std::vector<std::string> body(words.begin() + first, words.end());

        std::vector<std::string> toks;
        recladder::tokenize(body, toks);

        // Fast path: no ladder delimiter and no tag -> the plain whitespace list, read
        // exactly as it always was (a `p:<pos>` word pins the stop that follows it).
        if (ch.space.empty() && !recladder::usesLadder(toks)) {
            bool havePin = false; double pinPos = 0.0;
            for (const auto& w : toks) {
                if (w.rfind("p:", 0) == 0) {
                    if (!isNumber(w.substr(2))) return bad("bad p:<pos> '" + w + "'");
                    havePin = true; pinPos = num(w.substr(2));
                    continue;
                }
                RecStop st; st.token = w;
                if (havePin) { st.pinned = true; st.pos = pinPos; havePin = false; }
                ch.stops.push_back(std::move(st));
            }
            if (havePin) return bad("trailing p:<pos> with no value");
            if (ch.stops.empty()) return bad("has no stops");
            return true;
        }

        recladder::Value v;
        bool trailingComma = false;
        std::string lerr;
        if (!recladder::parse(toks, v, trailingComma, lerr)) return bad(lerr);

        // Turn the parsed ladder into a stop list. A leading `p:<pos>` component pins
        // the stop it introduces (the ladder is purely structural, so the pin prefix
        // stays an orthogonal concern peeled off here).
        auto stopFrom = [&](const recladder::Value& g, RecStop& st) -> bool {
            std::vector<std::string> comps;
            if (g.isLeaf) comps.push_back(g.leaf);
            else for (const auto& c : g.items) {
                if (!c.isLeaf) return bad("stop is nested more than two levels deep");
                comps.push_back(c.leaf);
            }
            if (!comps.empty() && comps[0].rfind("p:", 0) == 0) {
                if (!isNumber(comps[0].substr(2))) return bad("bad p:<pos> '" + comps[0] + "'");
                st.pinned = true; st.pos = num(comps[0].substr(2));
                comps.erase(comps.begin());
                if (comps.empty()) return bad("p:<pos> with no value");
            }
            st.token = comps[0];
            if (comps.size() > 1) st.comps = comps;
            return true;
        };

        const int depth = v.depth();
        if (depth >= 2) {                       // a group per stop — the general shape
            for (const auto& g : v.items) {
                RecStop st;
                if (!stopFrom(g, st)) return false;
                ch.stops.push_back(std::move(st));
            }
        } else if (!ch.space.empty() || trailingComma) {
            // One juxtaposed run that is ONE stop, not N: either the arity-3 tag says so
            // (`reflect rgb .5 .5 .5`) or the author's trailing comma does (`tint 0 0 0,`).
            RecStop st;
            if (!stopFrom(v, st)) return false;
            ch.stops.push_back(std::move(st));
        } else {
            // Untagged, comma-free, but bracketed — `rough [0] [1]`. Brackets around a
            // single value are idempotent, so this is still the whitespace reading.
            if (v.isLeaf) { RecStop st; if (!stopFrom(v, st)) return false; ch.stops.push_back(std::move(st)); }
            else for (const auto& g : v.items) {
                RecStop st;
                if (!stopFrom(g, st)) return false;
                ch.stops.push_back(std::move(st));
            }
        }
        if (ch.stops.empty()) return bad("has no stops");

        // Validate arity against the channel's kind. ftrace materializes exactly two
        // kinds of channel — scalar and colour — so an arity-D vector channel has no
        // destination here even though the grammar happily describes one. Say that
        // outright rather than failing later with a confusing per-stop message.
        for (const auto& st : ch.stops) {
            const size_t arity = st.comps.empty() ? 1 : st.comps.size();
            if (!ch.space.empty()) {
                if (arity != 3)
                    return bad("'" + ch.space + "' stops need 3 components, got " +
                               std::to_string(arity));
            } else if (arity != 1) {
                return bad("arity-" + std::to_string(arity) + " vector stops have no "
                           "destination in ftrace — tag the channel with a colour head "
                           "(e.g. `" + ch.name + " rgb " + st.comps[0] + " " + st.comps[1] +
                           " " + st.comps[2 % st.comps.size()] + ", ...`) to make it a "
                           "colour channel, or write one value per stop for a scalar one");
            }
        }
        return true;
    }

    // Build one Record from a `NAME = range LO-HI [ ... ]` block: parse the domain,
    // interp, channels and stops; redistribute positions (stage 1); then compile each
    // stop into a scalar pattern program or a resolved colour + linear-RGB (stage 2).
    bool addRecord(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("record needs a name"); return false; }
        if (recordIndex_.count(b.name)) { fail("duplicate record name '" + b.name + "'"); return false; }
        Record rec;
        rec.name = b.name;
        bool haveRange = false;
        // Every line of a record body is meaningful — `range`, `interp`, or a CHANNEL
        // whose name the author invents — so there is no such thing as an unknown key
        // here and the whole body counts as read.
        markAllUsed(b);
        for (const auto& s : b.stmts) {
            if (s.key == "range") {
                if (!parseRecordDomain(s.val.words, rec.lo, rec.hi)) {
                    fail("record '" + rec.name + "': bad `range` (need LO-HI or LO HI with HI>LO)");
                    return false;
                }
                haveRange = true;
                continue;
            }
            if (s.key == "interp") {
                const std::string& m = s.val.words.empty() ? std::string() : s.val.words[0];
                if      (m == "nearest") rec.interp = RecInterp::Nearest;
                else if (m == "linear")  rec.interp = RecInterp::Linear;
                else if (m == "smooth")  rec.interp = RecInterp::Smooth;
                else { fail("record '" + rec.name + "': interp must be nearest|linear|smooth"); return false; }
                continue;
            }
            // Otherwise: a channel line, read by the generalized stop grammar.
            RecChannel ch;
            ch.name = s.key;
            if (!parseChannelStops(rec.name, ch, s.val.words)) return false;
            redistributeStops(ch, rec.lo, rec.hi);
            rec.channels.push_back(std::move(ch));
        }
        if (!haveRange) { fail("record '" + rec.name + "' has no `range LO-HI`"); return false; }
        if (rec.channels.empty()) { fail("record '" + rec.name + "' has no channels"); return false; }
        // Validate: pinned positions in [lo,hi] and non-decreasing per channel.
        for (const auto& ch : rec.channels) {
            for (const auto& st : ch.stops) {
                if (st.pos < rec.lo - 1e-9 || st.pos > rec.hi + 1e-9) {
                    fail("record '" + rec.name + "' channel '" + ch.name + "': stop position " +
                         std::to_string(st.pos) + " is outside the domain");
                    return false;
                }
            }
            for (size_t i = 1; i < ch.stops.size(); ++i) {
                if (ch.stops[i].pos < ch.stops[i - 1].pos - 1e-12) {
                    fail("record '" + rec.name + "' channel '" + ch.name + "': stop positions must be non-decreasing");
                    return false;
                }
            }
        }
        // Stage 2: compile stop tokens. A channel is a COLOUR channel two ways — either
        // it carries an inline-colour TAG (`reflect rgb 0 0 0, 1 1 1`), or its stops are
        // prefixed spectrum refs (`spectrum:steel` / `metal:copper` — anything with a
        // ':'). Otherwise every stop is a SCALAR pattern expression (a literal, or math
        // over intrinsics x y z nx ny nz r u v f + functions). A channel must be
        // homogeneous. Note the two colour forms CONVERGE here: a tagged stop is handed
        // to the very same `evalSpectrum` as `rgb 0 0 0` written at any other value
        // site, so it inherits every upsampler and colour space for free and nothing
        // downstream (the JH coeff bake, the CPU sampler, the GPU upload) can tell the
        // two apart.
        for (auto& ch : rec.channels) {
            if (!ch.space.empty()) {
                ch.kind = ChanKind::Spectrum;
            } else {
                bool anyColour = false, anyScalar = false;
                for (const auto& st : ch.stops)
                    (st.token.find(':') != std::string::npos ? anyColour : anyScalar) = true;
                if (anyColour && anyScalar) {
                    fail("record '" + rec.name + "' channel '" + ch.name +
                         "': mixes colour (spectrum:...) and scalar stops");
                    return false;
                }
                ch.kind = anyColour ? ChanKind::Spectrum : ChanKind::Scalar;
            }
            for (auto& st : ch.stops) {
                if (ch.kind == ChanKind::Scalar) {
                    std::string cerr;
                    if (!compilePatternExpr(st.token, st.expr, cerr, false, &texScope_, &tableScope_,
                                            /*allowA=*/false, PatVarMode::Surface, nullptr, &timeScope_)) {
                        fail("record '" + rec.name + "' channel '" + ch.name +
                             "': bad stop expression '" + st.token + "': " + cerr);
                        return false;
                    }
                } else {
                    Value v;
                    if (ch.space.empty()) v.words = { st.token };
                    else {
                        v.words.push_back(ch.space);
                        for (const auto& c : st.comps) v.words.push_back(c);
                    }
                    st.color = evalSpectrum(v);
                    if (!err.empty()) return false;   // evalSpectrum already set the message
                    st.rgb = reflectanceToLinearSrgbD65(st.color);
                }
            }
        }
        recBakeSpectrumChannels(rec);   // colour channels -> per-domain JH coeff LUT
        int id = (int)L.scene.records.size();
        recordIndex_[rec.name] = id;
        L.scene.records.push_back(std::move(rec));
        return true;
    }

    // ---- materials ----
    // True if a material block is a §records override block: it either bulk-imports a
    // record (`from R(d)`) or assigns a slot from a record/expression (`slot = …`, whose
    // parsed value begins with a lone `=` token). Such blocks are built by
    // buildRecordOverrideMaterial instead of the ordinary key→value path.
    static bool isRecordOverrideBlock(const Block& b) {
        for (const auto& s : b.stmts) {
            if (s.key == "from") return true;
            if (!s.val.words.empty() && s.val.words[0] == "=") return true;
        }
        return false;
    }

    // Build a material from a §records override block (stage 4): an ordered list of
    // `type <kind>`, `from R(driver)`, and `slot = <rhs>` statements. Statements are
    // processed top→bottom and each write to a slot overrides earlier ones (last-write-
    // wins). RHS forms: a scalar expression (scalar slots), a bare imported-channel
    // name, `REC.chan` (driven by the most recent `from REC(...)`), or a constant
    // selector `REC.chan[i]` / `self.chan[i]` (the channel's i-th stop).
    Material buildRecordOverrideMaterial(const Block& b, Loaded& L) {
        Material m;                          // default type: diffuse
        m.reflect = constantSpectrum(0.75);
        // Base type (optional) — lets a record drive e.g. a glossy base.
        if (find(b, "type")) {
            std::string type = strOf(b, "type", "diffuse");
            if      (type == "diffuse")   m.type = MatType::Diffuse;
            else if (type == "glossy")  { m.type = MatType::Glossy; m.reflect = constantSpectrum(0.75); }
            else { fail("record-override material: unsupported base `type " + type +
                        "` (only diffuse/glossy)"); return m; }
        }
        // Channels imported by a `from` (name -> its source), for `slot = channel` and
        // `slot = self.chan[i]` lookups; plus each record's most-recent `from` driver
        // (for a bare `slot = REC.chan` that needs a driver).
        struct ImportedChan { int recIdx, chanIdx; std::vector<PatNode> driver; };
        std::unordered_map<std::string, ImportedChan> imported;
        std::unordered_map<std::string, std::pair<int, std::vector<PatNode>>> fromDriver;  // recName -> (idx,drv)

        // This loop is exhaustive — every statement is `type`, `from`, or a `slot = rhs`
        // assignment, and an unrecognised slot hard-fails below — so nothing here can be
        // an unread key.
        markAllUsed(b);
        for (const auto& s : b.stmts) {
            if (s.key == "type") continue;                       // already handled
            if (s.key == "from") {
                if (s.val.words.empty()) { fail("`from` needs RECORD(driver)"); return m; }
                std::string raw = s.val.words[0];
                for (size_t k = 1; k < s.val.words.size(); ++k) raw += " " + s.val.words[k];
                size_t lp = raw.find('('), rp = raw.rfind(')');
                if (lp == std::string::npos || rp == std::string::npos || rp <= lp) {
                    fail("`from " + raw + "`: expected RECORD(driver)"); return m;
                }
                std::string rname = raw.substr(0, lp);
                std::string dexpr = raw.substr(lp + 1, rp - lp - 1);
                auto rit = recordIndex_.find(rname);
                if (rit == recordIndex_.end()) { fail("`from`: unknown record '" + rname + "'"); return m; }
                std::vector<PatNode> drv; std::string cerr;
                if (!compilePatternExpr(dexpr, drv, cerr, false, &texScope_,
                                        &tableScope_, /*allowA=*/true, PatVarMode::Surface, nullptr, &timeScope_)) {
                    fail("`from " + rname + "` driver '" + dexpr + "': " + cerr); return m;
                }
                const Record& rec = L.scene.records[rit->second];
                applyFrom(m, rit->second, drv, rec);
                for (int c = 0; c < (int)rec.channels.size(); ++c)
                    imported[rec.channels[c].name] = { rit->second, c, drv };
                fromDriver[rname] = { rit->second, drv };
                continue;
            }
            // Otherwise: a `slot = <rhs>` assignment. val.words == ["=", rhs?].
            const std::string& slot = s.key;
            int slotId = recSlotId(slot);
            if (slotId < 0) { fail("record-override material: '" + slot +
                                   "' is not a record-fillable slot (reflect|roughness)"); return m; }
            if (s.val.words.size() < 2 || s.val.words[0] != "=") {
                fail("record-override material: `" + slot + " = <value>` needs a right-hand side"); return m;
            }
            const std::string& rhs = s.val.words[1];
            bool ok = true;

            // Split a trailing `[i]` stop selector, if any: `REC.chan[i]` / `self.chan[i]`.
            std::string base = rhs; int selStop = -1;
            size_t lb = rhs.find('[');
            if (lb != std::string::npos) {
                size_t rb = rhs.rfind(']');
                if (rb == std::string::npos || rb <= lb || !isNumber(rhs.substr(lb + 1, rb - lb - 1))) {
                    fail("record-override `" + slot + " = " + rhs + "`: bad stop selector"); return m;
                }
                selStop = (int)num(rhs.substr(lb + 1, rb - lb - 1));
                base = rhs.substr(0, lb);
            }

            // A channel reference (`REC.chan`, `self.chan`, or a bare imported-channel
            // name) is a *simple* token — identifier chars plus a single dotted qualifier
            // — never a numeric literal or an expression (which carries parens/operators
            // or a decimal point). This keeps `roughness = sin(v*3.14159)` an expression
            // rather than mis-reading `3.14159`'s dot as `REC.chan`. A `[i]` selector was
            // already stripped, so its presence forces the reference interpretation.
            auto isSimpleRef = [](const std::string& s) {
                if (s.empty()) return false;
                for (char c : s)
                    if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.')) return false;
                return true;
            };
            bool refForm = selStop >= 0 || (isSimpleRef(base) && !isNumber(base));

            // Resolve the base reference to (recordIndex, channelIndex, driver). A dotted
            // `REC.chan` names a record channel directly; `self.chan` / a bare name looks
            // up an imported channel. A bare name that is not an imported channel falls
            // through to a scalar expression (scalar slots only).
            int recIdx = -1, chanIdx = -1; std::vector<PatNode> drv; bool haveSrc = false;
            size_t dot = base.find('.');
            if (refForm && dot != std::string::npos) {
                std::string head = base.substr(0, dot), chan = base.substr(dot + 1);
                if (head == "self") {
                    auto ic = imported.find(chan);
                    if (ic == imported.end()) { fail("record-override `self." + chan +
                        "`: no channel '" + chan + "' imported by a preceding `from`"); return m; }
                    recIdx = ic->second.recIdx; chanIdx = ic->second.chanIdx; drv = ic->second.driver;
                } else {
                    auto rit = recordIndex_.find(head);
                    if (rit == recordIndex_.end()) { fail("record-override: unknown record '" + head + "'"); return m; }
                    recIdx = rit->second;
                    chanIdx = L.scene.records[recIdx].channelIndex(chan);
                    if (chanIdx < 0) { fail("record-override: record '" + head +
                        "' has no channel '" + chan + "'"); return m; }
                    // Driver: reuse the most recent `from head(...)` in this block. Not
                    // needed for a constant stop selector.
                    auto fd = fromDriver.find(head);
                    if (fd != fromDriver.end()) drv = fd->second.second;
                    else if (selStop < 0) { fail("record-override `" + base +
                        "`: needs a driver — add `from " + head + "(<driver>)` first"); return m; }
                }
                haveSrc = true;
            } else if (refForm) {
                // A bare simple reference: an imported-channel name.
                auto ic = imported.find(base);
                if (ic != imported.end()) {
                    recIdx = ic->second.recIdx; chanIdx = ic->second.chanIdx; drv = ic->second.driver;
                    haveSrc = true;
                } else if (selStop >= 0) {
                    fail("record-override `" + rhs + "`: no channel '" + base +
                         "' imported by a preceding `from`"); return m;
                }
                // else: an unqualified identifier that is not an imported channel — let it
                // fall through to the expression compiler (e.g. a bare intrinsic like `u`).
            }

            RecBinding rb; rb.slot = slotId; rb.selStop = selStop;
            if (haveSrc) {
                const RecChannel& ch = L.scene.records[recIdx].channels[chanIdx];
                if (slotId == REC_SLOT_REFLECT && ch.kind != ChanKind::Spectrum) {
                    fail("record-override `reflect = " + rhs + "`: channel '" + ch.name +
                         "' is scalar, not a colour channel"); return m;
                }
                if (slotId == REC_SLOT_ROUGHNESS && ch.kind != ChanKind::Scalar) {
                    fail("record-override `roughness = " + rhs + "`: channel '" + ch.name +
                         "' is a colour channel, not scalar"); return m;
                }
                rb.recordIndex = recIdx; rb.channel = chanIdx; rb.driver = std::move(drv);
            } else {
                // Not a channel reference: a direct scalar expression (scalar slots only).
                if (slotId == REC_SLOT_REFLECT) {
                    fail("record-override `reflect = " + rhs + "`: expected a colour channel "
                         "(a spectrum channel of a record), not an expression"); return m;
                }
                if (selStop >= 0) { fail("record-override `" + slot + " = " + rhs +
                    "`: a stop selector needs a record channel"); return m; }
                std::string cerr;
                if (!compilePatternExpr(rhs, rb.driver, cerr, false, &texScope_,
                                        &tableScope_, /*allowA=*/true, PatVarMode::Surface, nullptr, &timeScope_)) {
                    fail("record-override `" + slot + " = " + rhs + "`: " + cerr); return m;
                }
                rb.recordIndex = -1;
            }
            setBinding(m, rb);
            (void)ok;
        }
        return m;
    }

    // Every material block, whatever builds it (a preset returns early, a record override has a
    // builder of its own), can carry `mode D` / `mode J` (0.386.0): every object using it.
    Material buildMaterial(const Block& b, Loaded& L) {
        Material m = buildMaterialBody(b, L);
        routeOf(b, m.route);          // a bad value fail()s; the caller checks err
        return m;
    }
    Material buildMaterialBody(const Block& b, Loaded& L) {
        if (isRecordOverrideBlock(b)) return buildRecordOverrideMaterial(b, L);
        Material m;
        // `preset <name>` is one keyword with two populations behind it. Most names are a
        // whole-material recipe (metal / glass / iridescent film) handled right here; the
        // ten names in Yan et al. (2017) Table 4 are measured FUR FIBERS, which are a
        // parameter set for `type hair` rather than a material of their own. Those are
        // recognised first and routed to the hair branch below, where every hair key can
        // still override them — and naming a species implies `type hair`, so
        // `material "fox" { preset redfox }` is enough on its own.
        hair::Species furSp{};
        bool furPreset = false;
        if (const Stmt* prs = find(b, "preset"); prs && !prs->val.words.empty())
            furPreset = hair::findSpecies(prs->val.words[0].c_str(), furSp);
        if (find(b, "preset") && !furPreset) {
            std::string pname = strOf(b, "preset", "");
            if (strOf(b, "type", "") == "hair") {
                // `type hair` narrows the namespace to the species table, so say so rather
                // than reporting the generic miss — the recipe presets are all surfaces and
                // none of them would have meant anything here.
                std::string known;
                int nsp = 0;
                const hair::Species* tab = hair::speciesTable(nsp);
                for (int i = 0; i < nsp; ++i) { if (i) known += ", "; known += tab[i].name; }
                fail("material '" + b.name + "': unknown hair preset '" + pname +
                     "' — the measured species are " + known);
                return m;
            }
            PresetNotes notes;
            if (!resolveMaterialPreset(pname, m, &notes)) { fail("unknown material preset '" + pname + "'" + speclib::missingLibraryNote({"material", "metal", "glass"})); return m; }
            if (find(b, "roughness")) {
                if (!bindScalarPattern(b, "roughness", m.roughnessPat) &&
                    !bindScalarTexture(b, "roughness", m.roughnessTex))
                    m.roughness = dblOf(b, "roughness", m.roughness);
            }
            if (find(b, "film_ior"))       m.filmIor       = filmIorParam(b, b.name, m.filmIor);
            if (find(b, "film_thickness")) m.filmThickness = dblOf(b, "film_thickness", m.filmThickness);
            bindScalarMap(b, "film_thickness_map", m.filmThicknessPat, &m.filmThicknessTex);
            if (find(b, "reflect") || find(b, "reflect_map"))
                m.reflect = reflectParam(b, m, m.reflect);
            if (find(b, "ior"))            m.ior           = spectrumParam(b, "ior", m.ior);
            if (!coatingIndicesOk(b.name, m)) return m;
            if (!roughenInterference(b, m, /*parse=*/false, &notes)) return m;
            checkSlotPatsSupported(b, m);
            return m;
        }
        std::string type = strOf(b, "type", furPreset ? "hair" : "diffuse");
        if (type == "diffuse") {
            m.type = MatType::Diffuse;
            // `reflect texture:<name>` binds a spatially-varying albedo; otherwise a
            // uniform reflectance spectrum (or a pattern — see reflectParam). A bound
            // texture leaves m.reflect as the fallback used where UVs are unavailable
            // (e.g. the CUDA bake path); `reflect_map` still modulates it.
            if (bindReflectTexture(b, m)) { bindScalarMap(b, "reflect_map", m.reflectPat, nullptr); m.reflect = constantSpectrum(0.75); }
            else                          m.reflect = reflectParam(b, m, constantSpectrum(0.75));
        } else if (type == "translucent" || type == "diffuse_transmit") {
            // Two-lobe Lambertian: `reflect` (front-hemisphere diffuse albedo) +
            // `transmit` (back-hemisphere diffuse albedo). Both non-specular, so a
            // directly-viewed solid is visible in mode B. reflect+transmit is clamped
            // to <= 1 per wavelength at render time (the remainder is absorbed).
            m.type = MatType::DiffuseTransmit;
            if (bindReflectTexture(b, m)) { bindScalarMap(b, "reflect_map", m.reflectPat, nullptr); m.reflect = constantSpectrum(0.5); }
            else                          m.reflect = reflectParam(b, m, constantSpectrum(0.4));
            m.transmit = transmitParam(b, m, constantSpectrum(0.4));
        } else if (type == "dielectric") {
            m.type = MatType::Dielectric;
            m.ior = spectrumParam(b, "ior", defaultGlass("BK7"));
            // Frosted/rough transmission: 0 (default) = perfectly clear glass, bit-
            // identical to before; >0 roughens both the reflected and refracted lobes.
            // `roughness pattern:<name>` (§4) or `texture:<name>` binds a per-hit map.
            if (bindScalarPattern(b, "roughness", m.roughnessPat)) m.roughness = 0.2;
            else if (bindScalarTexture(b, "roughness", m.roughnessTex)) m.roughness = 0.2;
            else m.roughness = dblOf(b, "roughness", 0.0);
            // Interior absorption sigma_a(lambda) per metre travelled inside the glass
            // (Beer-Lambert tint). 0 (default) = colorless. e.g. `absorb rgb 3 0.5 0.3`
            // (a tagged RGB triple, upsampled to a spectrum) gives green-tinted glass.
            // NOTE: the `rgb` tag is required — a bare triple (`absorb 3 0.5 0.3`) is NOT
            // a valid spectrum expression; only a scalar, a tagged colour (`rgb`/`xyz`/…),
            // or a named/ref spectrum parse. See evalSpectrum below.
            // THIS SLOT IS UNBOUNDED — a strongly absorbing gem is tens or hundreds of
            // inverse metres, and the example above already exceeds 1. That is why the
            // reflectance upsamplers factor an over-unity triple into a magnitude and an
            // in-gamut colour instead of clamping it (upsample::gamutSplit); through
            // 0.199.4 they clamped, and every `absorb` above 1 came out flat and colourless.
            m.absorb = spectrumParam(b, "absorb", constantSpectrum(0.0));
        } else if (type == "mirror") {
            m.type = MatType::Mirror;
            m.reflect = reflectParam(b, m, constantSpectrum(0.95));
        } else if (type == "halfmirror") {
            m.type = MatType::HalfMirror;
            m.reflect = reflectParam(b, m, constantSpectrum(0.5));
        } else if (type == "filter") {
            // Colored gel / Wratten filter: a thin non-scattering absorber. A photon
            // passes straight through, surviving with probability `transmit`(lambda) —
            // the per-wavelength transmittance T(lambda) in [0,1] — and is absorbed
            // otherwise. No reflection, no refraction. Feed T from a measured curve
            // (`transmit file:data/filter/rosco-red.csv` / `transmit filter:red-25`)
            // or a primitive (`transmit gaussian center=630 sigma=25`).
            m.type = MatType::Filter;
            m.transmit = transmitParam(b, m, constantSpectrum(0.5));
        } else if (type == "glossy") {
            m.type = MatType::Glossy;
            m.reflect = reflectParam(b, m, constantSpectrum(0.9));
            // `roughness pattern:<name>` (§4) / `texture:<name>` binds a per-hit
            // roughness map (grayscale = roughness directly, both 0..1); else a constant.
            if (bindScalarPattern(b, "roughness", m.roughnessPat)) m.roughness = 0.2;
            else if (bindScalarTexture(b, "roughness", m.roughnessTex)) m.roughness = 0.2;
            else m.roughness = dblOf(b, "roughness", 0.2);
        } else if (type == "thinfilm") {
            m.type = MatType::ThinFilm;
            m.ior = spectrumParam(b, "ior", iorConstant(1.5));
            m.filmIor = filmIorParam(b, b.name, constantSpectrum(1.30));
            // `film_thickness <nm>` is the peak/scale; `film_thickness_map texture:<n>`
            // binds a 0..1 profile scaled by it (spatially-varying iridescence, §9.4).
            m.filmThickness = dblOf(b, "film_thickness", 300.0);
            bindScalarMap(b, "film_thickness_map", m.filmThicknessPat, &m.filmThicknessTex);
            // Substrate extinction kappa (spectral): 0 = transparent dielectric
            // (lossless, default). Non-zero -> absorbing/metallic substrate giving
            // opaque structural colour; a spectral kappa (e.g. a gaussian) tints it
            // like a real metal (gold, copper).
            m.substrateK = spectrumParam(b, "substrate_k", constantSpectrum(0.0));
        } else if (type == "grating") {
            m.type = MatType::Grating;
            m.reflect = reflectParam(b, m, constantSpectrum(0.9));
            m.grooveSpacing = dblOf(b, "groove_spacing", 1000.0);
            Vec3 gd{0, 1, 0}; vec3Of(b, "groove_dir", gd); m.grooveDir = gd;
            m.gratingMaxOrder = (int)dblOf(b, "max_order", 3);
        } else if (type == "hair") {
            // Fiber BCSDF (Marschner R/TT/TRT, Chiang form) — see src/hair.h. Meant to
            // sit on `curve` / `fur` geometry, whose intersector already reports the fiber
            // axis as `hit.tangent`.
            m.type = MatType::Hair;
            auto clamp01d = [](double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); };

            // `preset <species>` loads one row of Yan et al. (2017) Table 4 — a real fitted
            // fur fiber, medulla and all. It only supplies DEFAULTS: every slot below still
            // reads its own key first, so `preset redfox  beta_n 0.1` is a red fox with the
            // glint sharpened, and nothing has to be re-typed to change one thing. The
            // table's angles are in degrees (that is how goniophotometry reports them), so
            // they go through hair::betaMFromDegrees / betaNFromDegrees on the way into
            // Chiang's perceptual [0,1] knobs.
            // (The name was resolved at the top of buildMaterial, which is also where a
            // miss is reported — a species name implies `type hair`, so the lookup has to
            // happen before the type dispatch, not inside it.)
            const bool havePreset = furPreset;
            const hair::Species& sp = furSp;

            // `reflect` is the colour you WANT the fiber to end up, not a Lambertian
            // albedo: it is inverted through Chiang eq. 9 into an interior sigma_a. That
            // inversion needs the final hairBetaN, so it happens at shading time, not here.
            m.reflect   = reflectParam(b, m, constantSpectrum(0.3));
            m.hairEta   = dblOf(b, "eta",    havePreset ? sp.eta      : 1.55);
            // `specular` tints the cuticle reflection (the R lobe). Default 1 keeps the plain
            // dielectric Fresnel every existing scene already has. Accepts a spectrum/rgb like
            // any colour slot, or `pattern:<name>` to vary it over the fiber.
            // `opacity` is COVERAGE, not absorption: below 1 a ray passes straight through, which
            // is what lets a background be seen through hair. Default 1 is the solid fiber. The
            // fraction of rays a fiber intercepts is geometry, the same at every wavelength, so
            // the slot takes a number (or a pattern), never a colour -- refused rather than read
            // as `num("rgb") == 0`, which would make the fur silently invisible.
            if (bindScalarPattern(b, "opacity", m.hairOpacityPat)) m.hairOpacity = 1.0;
            else if (const Stmt* so = find(b, "opacity")) {
                const auto& w = so->val.words;
                if (w.size() != 1 || (!isNumber(w[0]) && w[0].find('.') == std::string::npos))
                    fail("material '" + b.name + "': `opacity` is coverage -- the fraction of "
                         "rays the fiber intercepts, the same at every wavelength -- so it takes "
                         "a number or a pattern, not a colour; tint a fiber with `reflect`");
                else
                    m.hairOpacity = clamp01d(dblOf(b, "opacity", 1.0));
            }
            if (bindScalarPattern(b, "specular", m.hairSpecPat)) m.hairSpecular = constantSpectrum(1.0);
            else if (find(b, "specular")) m.hairSpecular = spectrumParam(b, "specular", m.hairSpecular);
            m.hairAlpha = dblOf(b, "alpha",  havePreset ? sp.alphaDeg : 2.0);
            m.hairBetaM = clamp01d(dblOf(b, "beta_m",
                                   havePreset ? hair::betaMFromDegrees(sp.betaMDeg) : 0.3));
            m.hairBetaN = clamp01d(dblOf(b, "beta_n",
                                   havePreset ? hair::betaNFromDegrees(sp.betaNDeg) : 0.3));

            // The medulla (Yan et al. 2017). `medulla` is kappa, the scattering core's
            // radius as a fraction of the fiber's; 0 leaves a solid Marschner cylinder and
            // makes the other three inert, so an existing `hair` material is untouched.
            m.hairKappa      = clamp01d(dblOf(b, "medulla",
                                                 havePreset ? sp.kappa : 0.0));
            m.hairMedullaG   = std::max(-0.999, std::min(0.999,
                                        dblOf(b, "medulla_g", havePreset ? sp.mG : 0.0)));
            m.hairMedullaSigmaS = spectrumParam(b, "medulla_sigma_s",
                                    constantSpectrum(havePreset ? sp.mSigmaS : 0.0));
            m.hairMedullaSigmaA = spectrumParam(b, "medulla_sigma_a",
                                    constantSpectrum(havePreset ? sp.mSigmaA : 0.0));

            // Physical spelling: sigma_a directly, in units of 1/(fiber radius) — which is
            // what the Beer-Lambert term inside the unit cylinder is expressed in. When
            // present it wins, and `reflect` is not consulted at all. A preset carries a
            // measured cortex absorption, so it selects this branch too — but an explicit
            // `reflect` on the same block still wins over the preset, because a colour is
            // the thing an author is most likely to actually want to change.
            if (find(b, "sigma_a")) {
                m.hairSigmaA = spectrumParam(b, "sigma_a", constantSpectrum(0.0));
                m.hairSigmaAFromReflect = false;
            } else if (havePreset && !find(b, "reflect")) {
                m.hairSigmaA = constantSpectrum(sp.sigmaCA);
                m.hairSigmaAFromReflect = false;
            } else {
                m.hairSigmaAFromReflect = true;
            }
        } else if (type == "fluorescent") {
            m.type = MatType::Fluorescent;
            m.reflect = reflectParam(b, m, constantSpectrum(0.1));
            m.fluoAbsorb = spectrumParam(b, "absorb", shortPass(490.0, 0.15, 1.0));
            m.fluoEmit = spectrumParam(b, "emit", gaussianBand(560.0, 25.0, 1.0));
            m.fluoYield = dblOf(b, "yield", 1.0);
            m.fluoEmitSampler.build(m.fluoEmit, 1.0);
        } else if (type == "multilayer") {
            // Multilayer thin-film stack (Bragg / dichroic). Substrate index/kappa
            // via ior / substrate_k; the stack is an ordered list of `layer <n> <k>
            // <thickness_nm>` statements, layer 0 outermost (nearest the incident
            // air). Evaluated with the Abeles characteristic-matrix method.
            m.type = MatType::Multilayer;
            m.ior = spectrumParam(b, "ior", iorConstant(1.5));
            m.substrateK = spectrumParam(b, "substrate_k", constantSpectrum(0.0));
            for (const auto& s : b.stmts) {
                if (s.key != "layer") continue;
                s.used = true;
                if (s.val.words.size() < 3) { fail("multilayer 'layer' needs: <n> <k> <thickness_nm>"); return m; }
                m.layerN.push_back(num(s, 0));
                m.layerK.push_back(num(s, 1));
                m.layerThick.push_back(num(s, 2));
            }
            if (m.layerN.empty()) { fail("multilayer material has no 'layer' entries"); return m; }
            if (!coatingIndicesOk(b.name, m)) return m;
        } else if (type == "mix") {
            // Stochastic mix of named child materials. Children are resolved to
            // indices in a second pass (they may be declared later in the file);
            // here we only mark the type — resolveMixChildren() fills the lists.
            m.type = MatType::Mix;
        } else if (type == "layered") {
            // Physical two-layer stack (§3.2): a specular coat interface over a
            // weighted body. On a hit a photon reflects off the coat with prob R
            // (Fresnel / thin-film Airy / manual constant), else it enters and one
            // body lobe is chosen (the `layer "name" weight` list, resolved in the
            // second pass exactly like a mix). Coat R + body weights partition the
            // photon so the surface stays energy-consistent.
            m.type = MatType::Layered;
            m.ior = spectrumParam(b, "ior", iorConstant(1.5));   // body/effective index
            const Stmt* cs = find(b, "coat");
            if (!cs || !cs->val.block) { fail("layered material needs a coat { } block"); return m; }
            const Block& cb = *cs->val.block;
            // Coat reflectance model: fresnel (default) | thinfilm | manual.
            std::string cmodel = strOf(cb, "reflectance", "fresnel");
            if      (cmodel == "fresnel")  m.coatModel = 0;
            else if (cmodel == "thinfilm") m.coatModel = 1;
            else if (cmodel == "manual")   m.coatModel = 2;
            else { fail("layered coat reflectance must be fresnel|thinfilm|manual"); return m; }
            // A3: `scatter stochastic` replaces the analytic Lambertian recycling series with the
            // measured bounce distribution (src/layered.h). Default stays `analytic` so no existing
            // scene changes appearance without being asked to.
            if (const Stmt* sct = find(cb, "scatter")) {
                const std::string v = sct->val.words.empty() ? "" : sct->val.words[0];
                if      (v == "analytic")   m.coatScatter = 0;
                else if (v == "stochastic") m.coatScatter = 1;
                // `none` (0.371.0): no internal bounce -- the body's light all leaves through the
                // coat, as in glTF's fresnel_mix, which is what a glTF import's `layered` uses
                else if (v == "none" || v == "gltf") m.coatScatter = 2;
                else { fail("layered coat: scatter takes analytic|stochastic|none"); return m; }
            }
            // Coat interface roughness (glossy lobe on the reflected ray); grayscale
            // roughness_map allowed just like a glossy material.
            if (bindScalarPattern(cb, "roughness", m.roughnessPat)) m.roughness = 0.05;
            else if (bindScalarTexture(cb, "roughness", m.roughnessTex)) m.roughness = 0.05;
            else m.roughness = dblOf(cb, "roughness", 0.05);
            // Fresnel/thinfilm read the coat index from `ior` (coat over body index
            // m.ior); manual uses a flat specular fraction.
            if (find(cb, "ior")) m.ior = spectrumParam(cb, "ior", m.ior);
            m.filmIor = filmIorParam(cb, b.name, constantSpectrum(1.30));
            m.filmThickness = dblOf(cb, "film_thickness", 300.0);
            bindScalarMap(cb, "film_thickness_map", m.filmThicknessPat, &m.filmThicknessTex);
            if (m.coatModel == 2) m.coatSpecular = dblOf(cb, "specular", 0.05);
            // A2 -- a TINTED lacquer: Beer-Lambert absorption inside the layer itself.
            // `absorb` is sigma_a in 1/m, `depth` the layer thickness in METRES. Deliberately
            // NOT `film_thickness`, which is the NANOMETRE wave-optics film of an iridescent
            // coat -- a different physical quantity on a different scale, and silently sharing
            // a keyword between them would be a unit trap. Absorption needs both to do
            // anything: sigma_a alone with no depth is not a thickness, and a depth with no
            // sigma_a is a clear coat.
            if (find(cb, "absorb")) m.coatAbsorb = spectrumParam(cb, "absorb", constantSpectrum(0.0));
            m.coatDepth = dblOf(cb, "depth", 0.0);
        } else {
            fail("unknown material type '" + type + "'");
        }
        if (!roughenInterference(b, m, /*parse=*/true)) return m;
        checkSlotPatsSupported(b, m);
        // Nested-dielectric priority (§ nested dielectrics): `priority <N>` — integer,
        // higher wins where dielectric solids overlap. Common to every material type
        // (only consulted for dielectric-like ones); unset => the ahead-of-time audit
        // warns if this material overlaps another dielectric without a priority.
        if (find(b, "priority")) m.priority = (int)std::lround(dblOf(b, "priority", 0.0));
        // Emissive surfaces (§ mesh area lights): any material may carry an `emit`
        // spectrum, turning every triangle it is bound to into a light that radiates
        // `emit(lambda)` from its front face. This drives emission-on-hit generically
        // (m.isLight + m.emit, already consumed by every renderer); a mesh bound to
        // such a material is additionally registered as a Mesh area emitter in addMesh
        // so NEE / forward emission sample it. The SPD is radiance per unit solid angle
        // per unit area (absolute if the scene is absolute); a mesh block's optional
        // `power`/`lumens` rescales it there to hit a target flux over the mesh area.
        // `emit` takes the same two pattern spellings as `reflect`/`transmit` (0.80.0):
        // `emit pattern:p` makes the pattern the whole emission profile (greyscale, base
        // spectrum flat 1.0), `emit_map pattern:p` modulates whatever `emit` otherwise
        // says. Unlike those two the pattern is read from BOTH sides of transport —
        // emission-on-hit and the Le at an emitter-sampled point — so it is only legal
        // where the two provably agree on (u,v); checkEmitPatSupported (run after the
        // scene is built, when the emitter shapes are known) enforces that.
        // EXCEPT on a `fluorescent` material, where `emit` was already consumed above as the
        // RERADIATION profile (`fluoEmit` — the Stokes-shifted emission SHAPE, normalised by
        // its own integral at every use site), not as self-emission. Letting the generic block
        // also run made every fluorescent surface a self-luminous absolute-radiance light of
        // its own emission band, which on the CPU tracers put a `gaussian center=560` dye pane
        // ~8200× above a 0.5-albedo floor's radiance under the same lamp — impossible at
        // `yield <= 1` — while the GPU (which never uploaded that `emit` slot) rendered only
        // the elastic base. That is the whole of the CPU/GPU fluorescence divergence.
        // `emit_map` has no meaning on a fluorescent either, so say so rather than drop it.
        if (m.type == MatType::Fluorescent) {
            if (find(b, "emit_map"))
                fail("a fluorescent material's 'emit' is its reradiation spectrum, not surface "
                     "emission, so 'emit_map' is not supported here");
        } else if (find(b, "emit") || find(b, "emit_map")) {
            // A mix or layered surface shades as the layer it resolves to, at every hit, so its own
            // `emit` would be seen by no camera path while its emitter lit the scene.
            if (m.type == MatType::Mix || m.type == MatType::Layered) {
                fail("'emit' on a mix or layered material: every hit on it takes one of its layers, "
                     "so give the emission to a layer");
                return m;
            }
            m.emit = patternedSpectrumParam(b, "emit", "emit_map", m.emitPat,
                                            constantSpectrum(0.0));
            m.isLight = true;
        }
        // `glow_only on`: the surface glows -- seen directly and through mirrors, glass and glossy
        // reflections -- and lights nothing, in every mode (Material::glowOnly). Without it an
        // emissive surface gets an emitter at load and lights the scene (registerGlows).
        if (find(b, "glow_only")) {
            bool on = false;
            if (!onOffOf(b, "glow_only", on)) return m;
            if (on && !m.isLight) {
                fail("glow_only on a material that does not emit: give it an `emit` (a fluorescent "
                     "material's `emit` is its reradiation, not a glow)");
                return m;
            }
            m.glowOnly = on;
        }
        // `emit_two_sided on`: both faces of the surface emit, at one radiance (Material::emitsBack) --
        // for a sheet (a quad, a polygon, an open mesh), of a material no light crosses, whose faces
        // then say nothing of which way a ray goes; registerGlows refuses it on a solid primitive.
        if (find(b, "emit_two_sided")) {
            bool on = false;
            if (!onOffOf(b, "emit_two_sided", on)) return m;
            if (on && !m.isLight) {
                fail("emit_two_sided on a material that does not emit: give it an `emit`");
                return m;
            }
            if (on && m.type != MatType::Diffuse && m.type != MatType::Glossy && m.type != MatType::Mirror) {
                fail(std::string("emit_two_sided on a ") + matTypeName(m.type) + " material: only an opaque "
                     "diffuse, glossy or mirror surface may emit from both faces -- one that light crosses "
                     "tells which way a ray goes by the face it meets");
                return m;
            }
            m.emitsBack = on;
        }
        // Tangent-space NORMAL MAP (C6): `normal_map texture:<name> [strength <s>]`.
        // Common to every material type. Binds a declared (linear-encoded) texture as
        // the material's normal map and reads an optional perturbation strength (default
        // 1). The shading normal is perturbed at closestHit via the surface TBN frame.
        bindNormalTexture(b, m, L);
        return m;
    }

    // `roughness` on an OPAQUE thin film or multilayer -- an absorbing substrate or layer, at
    // every wavelength -- makes a rough interference reflector: a Glossy whose lobe the coating's
    // interference reflectance weights at the microfacet angle (Material::iridescence, render.h
    // iridescenceR). Unlike the specular coating it has a finite BSDF, so it renders in every
    // mode, the forward ones included. `reflect` (default 1) tints it. A transparent coating has
    // no rough form here (its transmitted lobe would need one too), so that is refused; roughness
    // 0 leaves the specular coating as it was, clear or not. `parse`: read `roughness` and
    // `reflect` here, for an explicit `type`; a preset's overrides have read both already. False
    // after a reported failure. `notes` (a preset's): whether its bundle set a roughness, which
    // counts as the scene's, and a reflect.
    bool roughenInterference(const Block& b, Material& m, bool parse,
                             const PresetNotes* notes = nullptr) {
        const bool rough = find(b, "roughness") || (notes && notes->roughness);
        if ((m.type != MatType::ThinFilm && m.type != MatType::Multilayer) || !rough)
            return true;
        if (parse) {
            if (bindScalarPattern(b, "roughness", m.roughnessPat)) m.roughness = 0.2;
            else if (bindScalarTexture(b, "roughness", m.roughnessTex)) m.roughness = 0.2;
            else m.roughness = dblOf(b, "roughness", 0.0);
        }
        if (m.roughnessPat < 0 && m.roughnessTex < 0 && !(m.roughness > 0.0)) return true;
        if (const double L = m.firstClearNm(); L >= 0.0) {
            fail("material '" + b.name + "': `roughness` needs an opaque " +
                 (m.type == MatType::ThinFilm ? "thin film" : "multilayer") +
                 " -- an absorbing substrate (`substrate_k` > 0) or an absorbing layer -- "
                 "and this one lets light through near " + std::to_string((int)L) +
                 " nm; a transparent coating has no rough form");
            return false;
        }
        m.iridescence = (m.type == MatType::ThinFilm) ? 1 : 2;
        m.type = MatType::Glossy;
        // `reflect` tints the lobe, white unless authored. A preset's overrides have parsed the
        // scene's already, and parsing it twice would compose a referenced pattern into reflectPat
        // twice; with no `reflect` from the scene or the bundle, the base is white (a
        // `reflect_map`'s pattern stays).
        if (parse) m.reflect = reflectParam(b, m, constantSpectrum(1.0));
        else if (!find(b, "reflect") && !(notes && notes->reflect)) m.reflect = constantSpectrum(1.0);
        return true;
    }

    // A coating's indices must be physical: a thin film's index above 0 at every wavelength (the
    // Airy film divides by it), each stack layer's n above 0 and k not below 0 (a negative k is
    // gain in the Abeles matrix's convention). Checked whatever set them: a scene, a bundle, a
    // misread number. `name`: the material, for the message. False after a reported failure.
    bool coatingIndicesOk(const std::string& name, const Material& m) {
        if (m.type == MatType::ThinFilm)
            for (double L = LAMBDA_MIN; L <= LAMBDA_MAX; L += 5.0)
                if (!(m.filmIor(L) > 0.0)) {
                    fail("material '" + name + "': the film index must be positive at every "
                         "wavelength, and is " + std::to_string(m.filmIor(L)) + " at " +
                         std::to_string((int)L) + " nm");
                    return false;
                }
        if (m.type == MatType::Multilayer)
            for (size_t j = 0; j < m.layerN.size(); ++j)
                if (!(m.layerN[j] > 0.0) || !(m.layerK[j] >= 0.0)) {
                    fail("material '" + name + "': layer " + std::to_string(j) + " has n " +
                         std::to_string(m.layerN[j]) + " and k " + std::to_string(m.layerK[j]) +
                         "; a layer needs n > 0 and k >= 0");
                    return false;
                }
        return true;
    }

    // Bind a `normal_map texture:<name> [strength <s>]` on a material (C6). The value
    // must reference a declared texture (loaded `encoding linear` — a normal map is raw
    // vector data, not colour). Sets m.normalTex + m.normalStrength; warns if the map is
    // not linear-encoded (a common authoring mistake that de-gammas the vectors). The
    // optional `strength <s>` is a trailing token of the same statement.
    void bindNormalTexture(const Block& b, Material& m, Loaded& L) {
        const Stmt* s = find(b, "normal_map");
        if (!s || s->val.words.empty()) return;
        const std::string& w0 = s->val.words[0];
        std::string nm = (w0.rfind("texture:", 0) == 0) ? w0.substr(8) : w0;  // bare name tolerated
        auto it = textureIndex_.find(nm);
        if (it == textureIndex_.end()) { fail("normal_map references unknown texture '" + nm + "'"); return; }
        m.normalTex = it->second;
        if (it->second >= 0 && it->second < (int)L.scene.textures.size() &&
            L.scene.textures[it->second].encoding != TexEncoding::Linear)
            std::fprintf(stderr, "[ftsl] warning: normal_map texture '%s' is not "
                         "'encoding linear' — normal vectors will be de-gammaed\n", nm.c_str());
        // Optional trailing `strength <s>` token on the normal_map statement.
        for (size_t i = 1; i + 1 < s->val.words.size(); ++i)
            if (s->val.words[i] == "strength") m.normalStrength = num(*s, i + 1);
    }

    // Second material pass: resolve a Mix material's `layer "name" weight` entries
    // to child indices + weights. Called after every material name is registered,
    // so a mix may reference children declared before OR after it. Nested mixes are
    // rejected to keep resolution single-step (and the CUDA CDF bounded).
    // Takes the child material by INDEX, not by reference: resolving a layer name goes
    // through lookupMaterial(), which may append to L.scene.mats (a material with a
    // free `a` materialises its albedo_default clone on first use), and a `Material&`
    // held across that would dangle on reallocation.
    bool resolveMixChildren(const Block& b, int matIdx, Loaded& L) {
        double sum = 0.0;
        std::vector<int>    kids;
        std::vector<double> wts;
        for (const auto& s : b.stmts) {
            if (s.key != "layer") continue;
            s.used = true;
            if (s.val.words.size() < 2) { fail("mix 'layer' needs a material name and a weight"); return false; }
            const std::string& cname = s.val.words[0];
            double w = num(s, 1);
            int child = lookupMaterial(cname, L);
            if (child < 0) { fail("mix layer references unknown material '" + cname + "'"); return false; }
            if (L.scene.mats[child].type == MatType::Mix ||
                L.scene.mats[child].type == MatType::Layered) {
                fail("layer '" + cname + "' is itself a mix/layered (nesting is not allowed)"); return false;
            }
            // A coat lies on a surface's face; a dielectric body's light goes on into its solid,
            // where the coat's coin and transmission have no meaning (render.h coatF). `thinfilm`
            // and `multilayer` are the coated dielectrics.
            const MatType ct = L.scene.mats[child].type;
            if (L.scene.mats[matIdx].type == MatType::Layered &&
                (ct == MatType::Dielectric || ct == MatType::ThinFilm || ct == MatType::Multilayer)) {
                fail("layer '" + cname + "' is a " + matTypeName(ct) + ": a `layered` coat lies over a "
                     "surface, not over a solid's interior -- for a coated dielectric use `type thinfilm` "
                     "or `type multilayer`");
                return false;
            }
            if (w < 0.0) { fail("mix layer weight must be >= 0"); return false; }
            kids.push_back(child);
            wts.push_back(w);
            sum += w;
        }
        Material& m = L.scene.mats[matIdx];   // safe: no more mats appends below
        m.mixChildren = std::move(kids);
        m.mixWeights  = std::move(wts);
        if (m.mixChildren.empty()) { fail("mix material has no 'layer' entries"); return false; }
        if (sum > 1.0 + 1e-9) { fail("mix layer weights sum to " + std::to_string(sum) + " (> 1)"); return false; }
        // Optional per-hit blend mask: `weight_map pattern:<name>` (§4, math-driven
        // spatial selection — the key mechanism for per-xyz material choice on an
        // implicit surface) or `weight_map texture:<name>` (§9.4, UV map) drives the
        // selection weight of child 0 (child 1 = 1 - map). Only meaningful for a
        // 2-child mix — reject otherwise so the semantics stay unambiguous.
        if (find(b, "weight_map")) {
            if (m.mixChildren.size() != 2) {
                fail("mix weight_map requires exactly 2 layers (a binary A/B blend)"); return false;
            }
            bindScalarMap(b, "weight_map", m.mixWeightPat, &m.mixWeightTex);
        }
        return true;
    }

    // ---- geometry ----
    // Every geometry/light builder takes an authored-space affine `xf` (identity
    // for top-level primitives; the composed transform of the enclosing `group`
    // chain otherwise). Authored coordinates are transformed by `xf` FIRST, then
    // P()/Len() fold in the unit scale (→ metres). With xf = identity the result
    // is bit-identical to the pre-group path.
    // Tessellate a sphere (authored center `c`, radius `r`) baked through a
    // non-uniform / sheared affine `xf` into a smooth-normal triangle mesh, so a
    // squashed / skewed sphere renders as the ellipsoid (or sheared quadric) the
    // analytic primitive can't represent. Positions go through the affine; shading
    // normals go through its inverse-transpose (`applyNormal`) so the surface stays
    // smooth under non-uniform scale. Only the fallback — a uniform-scaled sphere
    // keeps the fast analytic path in addSphere().
    void addTessellatedSphere(Loaded& L, const Affine& xf, const Vec3& c,
                              double r, int id) {
        const int nlat = 48;   // latitude bands  (theta 0..PI)
        const int nlon = 96;   // longitude steps (phi   0..2PI)
        auto dirOf = [&](int i, int j) -> Vec3 {
            double theta = PI * (double)i / nlat;
            double phi   = 2.0 * PI * (double)j / nlon;
            double st = std::sin(theta), ct = std::cos(theta);
            return Vec3{st * std::cos(phi), ct, st * std::sin(phi)};  // y-up unit dir
        };
        auto pos = [&](const Vec3& d) { return P(xf.apply(c + d * r)); };
        auto nrm = [&](const Vec3& d) { return normalize(xf.applyNormal(d)); };
        // u as the analytic sphere reads it (0.5 + atan2(z, x) / 2pi: the seam at -x, half way
        // round), so a sphere that falls back to a mesh wears its texture where the analytic one
        // would; `jq` is the quad's column, so a quad never straddles the seam.
        auto uv  = [&](int i, int j, int jq) {
            return Vec3{(double)j / nlon + (2 * jq < nlon ? 0.5 : -0.5), (double)i / nlat, 0.0};
        };
        for (int i = 0; i < nlat; ++i) {
            for (int j = 0; j < nlon; ++j) {
                Vec3 d00 = dirOf(i, j),     d01 = dirOf(i, j + 1);
                Vec3 d10 = dirOf(i + 1, j), d11 = dirOf(i + 1, j + 1);
                if (i != 0) {                       // skip degenerate north-pole tri
                    Tri t{pos(d00), pos(d10), pos(d11), id, -1, {}};
                    t.n0 = nrm(d00); t.n1 = nrm(d10); t.n2 = nrm(d11);
                    t.uv0 = uv(i, j, j); t.uv1 = uv(i + 1, j, j); t.uv2 = uv(i + 1, j + 1, j);
                    L.scene.tris.push_back(t);
                }
                if (i != nlat - 1) {                // skip degenerate south-pole tri
                    Tri t{pos(d00), pos(d11), pos(d01), id, -1, {}};
                    t.n0 = nrm(d00); t.n1 = nrm(d11); t.n2 = nrm(d01);
                    t.uv0 = uv(i, j, j); t.uv1 = uv(i + 1, j + 1, j); t.uv2 = uv(i, j + 1, j);
                    L.scene.tris.push_back(t);
                }
            }
        }
    }
    bool addSphere(const Block& b, Loaded& L, const Affine& xf = Affine::identity()) {
        Vec3 c{0, 0, 0}; vec3Of(b, "center", c);
        double r = radiusOf(b, "sphere", 1.0);
        int id = matFieldId(b, L, "sphere"); if (id < 0) return false;
        // A sphere stays an analytic sphere only under translate + rotation + UNIFORM
        // scale. A non-uniform scale (or a shear) would make it an ellipsoid / sheared
        // quadric the analytic primitive can't represent, so tessellate it into a
        // smooth-normal mesh baked through the affine instead of failing.
        bool nonUniform = false; double s = xf.uniformScale(nonUniform);
        if (nonUniform || sphereAsMesh_) {   // sphereAsMesh_: its motion keys scale it unevenly
            addTessellatedSphere(L, xf, c, r, id);
            // (A tessellated sphere has no analytic center/radius, so it is not
            // registered in sphereByName_ — it can't serve as an analytic fog bound.)
            return true;
        }
        Vec3 wc = P(xf.apply(c));
        double wr = Len(r) * s;
        Sphere sp{wc, wr, id};
        // Its axes: the group's rotation (the transform without its uniform scale), so a
        // texture turns with the sphere. Left the world's when the group does not turn it.
        const double inv = s > 0.0 ? 1.0 / s : 1.0;
        const Vec3 ax = xf.applyDir(Vec3{1, 0, 0}) * inv, ay = xf.applyDir(Vec3{0, 1, 0}) * inv,
                   az = xf.applyDir(Vec3{0, 0, 1}) * inv;
        if (!(ax.x == 1.0 && ax.y == 0.0 && ax.z == 0.0 && ay.x == 0.0 && ay.y == 1.0 && ay.z == 0.0 &&
              az.x == 0.0 && az.y == 0.0 && az.z == 1.0)) {
            sp.frame = (int)L.scene.sphereAxes.size();
            L.scene.sphereAxes.push_back(Scene::SphereAxes{normalize(ax), normalize(ay), normalize(az)});
        }
        L.scene.spheres.push_back(sp);
        if (!b.name.empty()) sphereByName_[b.name] = NamedSphere{wc, wr};
        return true;
    }
    bool addQuad(const Block& b, Loaded& L, const Affine& xf = Affine::identity()) {
        Vec3 o{0, 0, 0}, u{1, 0, 0}, v{0, 0, 1};
        vec3Of(b, "origin", o); vec3Of(b, "u", u); vec3Of(b, "v", v);
        int id = matFieldId(b, L, "quad"); if (id < 0) return false;
        Vec3 a = P(xf.apply(o)), bb = P(xf.apply(o + u)),
             cc = P(xf.apply(o + u + v)), dd = P(xf.apply(o + v));
        // UVs span the parallelogram: origin=(0,0), +u=(1,0), +v=(0,1). The two
        // triangles share the o and o+u+v corners; assign matching corner UVs so a
        // bound texture maps continuously across the quad.
        Tri t1{a, bb, cc, id, -1, {}};
        t1.uv0 = {0, 0, 0}; t1.uv1 = {1, 0, 0}; t1.uv2 = {1, 1, 0};
        Tri t2{a, cc, dd, id, -1, {}};
        t2.uv0 = {0, 0, 0}; t2.uv1 = {1, 1, 0}; t2.uv2 = {0, 1, 0};
        L.scene.tris.push_back(t1);
        L.scene.tris.push_back(t2);
        if (!b.name.empty()) triRangeByName_[b.name] = {L.scene.tris.size() - 2, 2};
        return true;
    }
    bool addTriangle(const Block& b, Loaded& L, const Affine& xf = Affine::identity()) {
        Vec3 v0{0, 0, 0}, v1{1, 0, 0}, v2{0, 1, 0};
        vec3Of(b, "v0", v0); vec3Of(b, "v1", v1); vec3Of(b, "v2", v2);
        int id = matFieldId(b, L, "triangle"); if (id < 0) return false;
        L.scene.tris.push_back(Tri{P(xf.apply(v0)), P(xf.apply(v1)), P(xf.apply(v2)), id, -1, {}});
        if (!b.name.empty()) triRangeByName_[b.name] = {L.scene.tris.size() - 1, 1};
        return true;
    }
    // ---- curve / fiber (hair, fur, grass, wire) -------------------------------
    // A `curve { material <m>  point ... point ... }` builds one strand: control points
    // under a chosen basis, flattened at load time into the round-cone chain the tracer
    // actually intersects (see curve.h).
    //
    //   basis      linear | catmull_rom | bezier | bspline      (default catmull_rom)
    //   radius     <r>            root radius (authored units), default 1 mm
    //   radius_tip <r>            tip radius; default = radius (an untapered tube)
    //   segments   <n>            round cones per span, default 4 (linear forces 1)
    //   point x y z [r=<r>]       repeated, >= 2 — a per-point `r=` overrides the taper
    //
    // Radii come from three places, in increasing priority: the `radius`/`radius_tip`
    // taper (linear in control-point index, which is what a groom wants), then an
    // explicit per-point `r=`. The taper is expressed in point index rather than arc
    // length on purpose — it must be computable before the curve exists.
    // ---- curves of curves ---------------------------------------------------------------
    // The parameters a node carries, inherited by its children unless they override them.
    // `basis`, `segments` and `spline` are taken from the OUTERMOST node for tessellation
    // (a strand is flattened once, at the top); a child may set its own radius / radius_tip,
    // which is what a fringe that thins toward the temples needs.
    struct CurveNodeParams {
        CurveBasis  basis = CurveBasis::CatmullRom;
        std::string basisName = "catmull_rom";
        double      rRoot = 0.001;
        double      rTip  = 0.001;
        bool        rTipSet = false;
        int         subdiv = 4;
        double      alpha = 0.0;
    };

    bool parseCurveNodeParams(const Block& b, const CurveNodeParams& inherit, CurveNodeParams& p) {
        p = inherit;
        if (const Stmt* bs = find(b, "basis")) {
            const std::string v = bs->val.words.empty() ? "" : bs->val.words[0];
            if      (v == "linear")                          p.basis = CurveBasis::Linear;
            else if (v == "catmull_rom" || v == "catmull-rom" || v == "catmullrom") p.basis = CurveBasis::CatmullRom;
            else if (v == "bezier")                          p.basis = CurveBasis::Bezier;
            else if (v == "bspline" || v == "b-spline")      p.basis = CurveBasis::BSpline;
            else { fail("curve: unknown basis '" + v + "' (linear, catmull_rom, bezier, bspline)"); return false; }
            p.basisName = v;
        }
        if (find(b, "radius"))     { p.rRoot = dblOf(b, "radius", p.rRoot); if (!p.rTipSet) p.rTip = p.rRoot; }
        if (find(b, "radius_tip")) { p.rTip  = dblOf(b, "radius_tip", p.rTip); p.rTipSet = true; }
        if (find(b, "segments")) {
            p.subdiv = (int)dblOf(b, "segments", (double)p.subdiv);
            if (p.subdiv < 1) p.subdiv = 1;
            if (p.subdiv > 256) p.subdiv = 256;   // a per-span cap; nothing sane needs more
        }
        if (find(b, "spline")) {
            std::string why;
            if (!parseSplineAlpha(b, p.alpha, why)) { fail("curve: " + why); return false; }
        }
        return true;
    }

    // One LEAF node (children are `point`s) -> one strand, exactly as a hand-written
    // `curve` has always been read: per-point `r=` overrides the root->tip taper, and
    // everything goes to world space through `xf` (an affine map commutes with every
    // basis, so transforming the control points and flattening afterwards is identical
    // to the other order -- which is what lets a `group { rotate ... }` carry a strand).
    bool curveLeaf(const Block& b, const CurveNodeParams& p, CurveStrand& out) {
        std::vector<Vec3>   pts;
        std::vector<double> radii;
        std::vector<int>    explicitR;
        for (const auto& s : b.stmts) {
            if (s.key != "point") continue;
            s.used = true;
            if (s.val.words.size() < 3) { fail("curve: `point` needs x y z"); return false; }
            pts.push_back(Vec3{num(s, 0), num(s, 1), num(s, 2)});
            double pr = 0.0; bool haveR = false;
            for (size_t k = 3; k < s.val.words.size(); ++k) {
                std::string key, val;
                if (!splitEq(s.val.words[k], key, val)) continue;
                if (key == "r" || key == "radius") { pr = num(val, "point r=", s.line); haveR = true; }
            }
            radii.push_back(pr);
            explicitR.push_back(haveR ? 1 : 0);
        }
        const int n = (int)pts.size();
        if (n < 2) { fail("curve needs at least 2 `point` statements"); return false; }
        for (int i = 0; i < n; ++i) {
            const double rr = explicitR[(size_t)i] ? radii[(size_t)i]
                             : p.rRoot + (p.rTip - p.rRoot) * (n > 1 ? (double)i / (n - 1) : 0.0);
            radii[(size_t)i] = Len(rr);
            pts[(size_t)i] = P(pts[(size_t)i]);
        }
        out.pts = std::move(pts);
        out.radii = std::move(radii);
        return true;
    }

    // Apply a node's transform to flattened strands, ONCE. An affine map commutes with every
    // basis, so transforming control points and flattening afterwards is identical to the
    // other order -- which is what lets a `group { rotate ... }` carry a strand for free. A
    // non-uniform scale cannot be represented by a round cross-section (it would make an
    // elliptical fiber), so the radius takes the geometric mean of the three axis scales.
    void curveApplyXf(const Affine& xf, const std::string& name, std::vector<CurveStrand>& strands) {
        bool nonUniform = false;
        const double us = xf.uniformScale(nonUniform);
        double rs = us;
        if (nonUniform) {
            const double sx = std::sqrt(xf.m[0]*xf.m[0] + xf.m[3]*xf.m[3] + xf.m[6]*xf.m[6]);
            const double sy = std::sqrt(xf.m[1]*xf.m[1] + xf.m[4]*xf.m[4] + xf.m[7]*xf.m[7]);
            const double sz = std::sqrt(xf.m[2]*xf.m[2] + xf.m[5]*xf.m[5] + xf.m[8]*xf.m[8]);
            rs = std::cbrt(std::max(1e-300, sx * sy * sz));
            std::fprintf(stderr, "[ftsl] warning: curve%s%s%s under a non-uniform group scale -- "
                                 "the fiber radius uses the volume-preserving geometric mean "
                                 "(a round fiber cannot become elliptical)\n",
                         name.empty() ? "" : " '", name.c_str(), name.empty() ? "" : "'");
        }
        for (CurveStrand& st : strands) {
            for (Vec3& q : st.pts) q = xf.apply(q);
            for (double& r : st.radii) r *= rs;
        }
    }

    // Flatten one node of any depth to its strands. Children are `point`s (a leaf) or
    // `curve`s -- inline `curve { }` / `curve "name" { }`, or a bare `curve "name"` that
    // reuses a curve defined EARLIER (top level, in file order; an include makes that
    // natural). A node that mixes the two is refused: the rule is one thing per level.
    bool flattenCurveNode(const Block& b, const CurveNodeParams& inherit,
                          std::vector<CurveStrand>& out, int depth) {
        if (depth > 16) { fail("curve: nested deeper than 16 levels"); return false; }
        CurveNodeParams p;
        if (!parseCurveNodeParams(b, inherit, p)) return false;

        bool havePoints = false;
        std::vector<std::vector<CurveStrand>> kids;      // one strand list per child, in order
        std::vector<std::string> childNames;             // for the groom tool's tree
        std::vector<Vec3>        recChildRoots;          // for the groom tool's path drawing
        int childLevelMax = -1;
        for (const auto& s : b.stmts) {
            if (s.key == "point") { havePoints = true; continue; }
            if (s.key != "curve") continue;
            s.used = true;
            std::vector<CurveStrand> ks;
            if (s.val.block) {
                if (!flattenCurveNode(*s.val.block, p, ks, depth + 1)) return false;
                if (!s.val.block->name.empty()) childNames.push_back(s.val.block->name);
                childLevelMax = std::max(childLevelMax, lastLevel_);
            } else {
                if (s.val.words.size() != 1) { fail("curve: a child is `curve \"name\"` (a reference) or `curve { ... }`"); return false; }
                auto it = curveByName_.find(s.val.words[0]);
                if (it == curveByName_.end()) {
                    fail("curve: child references curve \"" + s.val.words[0] + "\", which is not defined above it");
                    return false;
                }
                // The referenced curve's strands in the frame they were AUTHORED in. Whatever
                // node finally renders or registers this one applies its own transform once, so
                // a definition at top level instanced inside a group moves with the group, and a
                // definition made inside that same group is not moved twice.
                ks = it->second;
                childNames.push_back(s.val.words[0]);
                auto lv = curveLevel_.find(s.val.words[0]);
                childLevelMax = std::max(childLevelMax, lv == curveLevel_.end() ? 0 : lv->second);
            }
            if (ks.empty()) {
                fail(std::string("curve: child \"") + (s.val.words.empty() ? std::string() : s.val.words[0]) + "\" produced no strands");
                return false;
            }
            kids.push_back(std::move(ks));
        }
        if (havePoints && !kids.empty()) {
            fail("curve" + (b.name.empty() ? std::string() : " \"" + b.name + "\"") +
                 ": a node is EITHER points (a strand) OR curves (a curve of curves), not both");
            return false;
        }

        if (kids.empty()) {                                       // ---- leaf
            CurveStrand st;
            if (!curveLeaf(b, p, st)) return false;
            out.push_back(std::move(st));
        } else {                                                  // ---- curve of curves
            bool closed = false;
            if (const Stmt* c = find(b, "closed")) {
                // A bareword flag. `closed count 4` on one line would make `count` this flag's
                // VALUE and silently lose the count (FTSL section 1.1) -- refuse anything but an
                // on/off word, so the trap is a message rather than two missing strands.
                if (c->val.words.empty()) closed = true;
                else {
                    const std::string& v = c->val.words[0];
                    if      (isOnWord(v))  closed = true;
                    else if (isOffWord(v)) closed = false;
                    else {
                        fail("curve" + (b.name.empty() ? std::string() : " \"" + b.name + "\"") +
                             ": `closed` takes no value, but found `closed " + v + "` -- put the next key on its own line");
                        return false;
                    }
                }
            }
            struct DKey { double t, rho; };
            std::vector<DKey> dkeys;
            for (const auto& s : b.stmts) {
                if (s.key != "density_at") continue;
                s.used = true;
                if (s.val.words.size() < 2) { fail("curve: density_at needs: <t> <rho>"); return false; }
                dkeys.push_back({num(s, 0), num(s, 1) / L_});
            }
            std::sort(dkeys.begin(), dkeys.end(), [](const DKey& a, const DKey& c2){ return a.t < c2.t; });
            const double constDensity = find(b, "density") ? dblOf(b, "density", 0.0) / L_ : -1.0;
            const bool haveDensity = !dkeys.empty() || constDensity > 0.0;
            const int countReq = (int)dblOf(b, "count", 0.0);
            for (const auto& ks : kids) if (!ks.empty() && !ks[0].pts.empty()) recChildRoots.push_back(ks[0].pts[0]);

            if (countReq < 1 && !haveDensity) {
                // No placement asked for: the instances ARE the children, bit-for-bit.
                for (auto& ks : kids) for (auto& st : ks) out.push_back(std::move(st));
            } else {
                // Placement BLENDS siblings, so only here must every child produce the same
                // number of strands (a count-less node above is just a group and takes any).
                const size_t C = kids.size();
                const size_t M = kids[0].size();
                for (size_t i = 1; i < C; ++i)
                    if (kids[i].size() != M) {
                        fail("curve" + (b.name.empty() ? std::string() : " \"" + b.name + "\"") +
                             ": every child must produce the same number of strands to be blended (child 1 makes " +
                             std::to_string(M) + ", child " + std::to_string(i + 1) + " makes " + std::to_string(kids[i].size()) +
                             "); a node with no `count` / `density` is a plain group and accepts any");
                        return false;
                    }
                // Siblings blend point-for-point, so bring every strand to one point count.
                size_t K = 0;
                for (const auto& ks : kids) for (const auto& st : ks) K = std::max(K, st.pts.size());
                for (auto& ks : kids) for (auto& st : ks)
                    if (st.pts.size() != K) st = resampleStrandCR(st, (int)K, p.alpha);

                std::vector<Vec3> roots; roots.reserve(C);
                for (const auto& ks : kids) roots.push_back(ks[0].pts[0]);
                std::function<double(double)> rho;
                if (haveDensity) rho = [&](double u) -> double {
                    if (!dkeys.empty()) {
                        if (u <= dkeys.front().t) return dkeys.front().rho;
                        if (u >= dkeys.back().t)  return dkeys.back().rho;
                        for (size_t j = 0; j + 1 < dkeys.size(); ++j)
                            if (u >= dkeys[j].t && u <= dkeys[j + 1].t) {
                                const double sp = dkeys[j + 1].t - dkeys[j].t;
                                const double f = (sp > 1e-12) ? (u - dkeys[j].t) / sp : 0.0;
                                return dkeys[j].rho + (dkeys[j + 1].rho - dkeys[j].rho) * f;
                            }
                        return dkeys.back().rho;
                    }
                    return constDensity > 0.0 ? constDensity : 1.0;
                };
                const std::vector<double> gs = splineArcParams(roots, closed, p.alpha, countReq, rho);
                const int nSeg = closed ? (int)C : (int)C - 1;
                std::vector<Vec3> offs((size_t)C);
                for (double g : gs) {
                    const Vec3 root = catmullRomAt(roots, closed, g, p.alpha);
                    int seg = (int)std::floor(g); if (seg > std::max(nSeg - 1, 0)) seg = std::max(nSeg - 1, 0); if (seg < 0) seg = 0;
                    const double u = std::min(std::max(g - seg, 0.0), 1.0);
                    const size_t ia = (size_t)seg % C, ib = (size_t)(seg + 1) % C;
                    for (size_t j = 0; j < M; ++j) {
                        CurveStrand st; st.pts.resize(K); st.radii.resize(K);
                        for (size_t k = 0; k < K; ++k) {
                            for (size_t i = 0; i < C; ++i) offs[i] = kids[i][j].pts[k] - roots[i];
                            st.pts[k] = root + catmullRomAt(offs, closed, g, p.alpha);
                            st.radii[k] = kids[ia][j].radii[k] * (1.0 - u) + kids[ib][j].radii[k] * u;
                        }
                        out.push_back(std::move(st));
                    }
                }
            }
        }
        lastLevel_ = kids.empty() ? 0 : childLevelMax + 1;
        if (!b.name.empty()) {
            curveByName_[b.name] = out;                       // reusable by name from here on (LOCAL)
            curveLevel_[b.name] = lastLevel_;
            Loaded::HairCurveInfo rec;
            rec.name = b.name; rec.level = lastLevel_; rec.children = childNames;
            rec.count = (int)dblOf(b, "count", 0.0);
            rec.density = find(b, "density") || find(b, "density_at");
            if (const Stmt* c = find(b, "closed"))
                rec.closed = c->val.words.empty() || !(c->val.words[0] == "off" || c->val.words[0] == "false" || c->val.words[0] == "0" || c->val.words[0] == "no");
            rec.alpha = p.alpha;
            rec.strands = out;                                // LOCAL for now; addCurve applies the transform
            rec.childRoots = recChildRoots;                   // likewise
            hairRecs_.push_back(std::move(rec));
        }
        return true;
    }

    // ---- `curve` --------------------------------------------------------------------------
    // A strand, or a curve of curves (of curves ...) -- see flattenCurveNode. With a
    // `material` every flattened strand is tessellated and rendered; a NAMED curve without
    // one is a definition only, there to be referenced by later curves and by `fur guides`.
    bool addCurve(const Block& b, Loaded& L, const Affine& xf = Affine::identity()) {
        const int id = matFieldId(b, L, "curve", /*optional=*/true);
        if (id < 0 && b.name.empty()) {
            fail("curve needs a material (or a name, to be a definition other curves and fur can reference)");
            return false;
        }
        CurveNodeParams top;
        if (!parseCurveNodeParams(b, CurveNodeParams{}, top)) return false;
        std::vector<CurveStrand> strands;
        const size_t recBefore = hairRecs_.size();
        if (!flattenCurveNode(b, CurveNodeParams{}, strands, 0)) return false;
        if (strands.empty()) { fail("curve" + (b.name.empty() ? std::string() : " \"" + b.name + "\"") + ": no strands"); return false; }
        curveApplyXf(xf, b.name, strands);                          // the group's transform, ONCE
        if (!b.name.empty()) curveWorldByName_[b.name] = strands;   // what `fur guides` reads
        // The groom tool's records: every named node this call flattened, in world space.
        for (size_t i = recBefore; i < hairRecs_.size(); ++i) {
            Loaded::HairCurveInfo rec = std::move(hairRecs_[i]);
            curveApplyXf(xf, rec.name, rec.strands);
            if (!rec.childRoots.empty()) {
                CurveStrand r; r.pts = rec.childRoots; r.radii.assign(r.pts.size(), 0.0);
                std::vector<CurveStrand> one; one.push_back(std::move(r));
                curveApplyXf(xf, rec.name, one);
                rec.childRoots = std::move(one[0].pts);
            }
            rec.rendered = (id >= 0) && (rec.name == b.name);
            rec.xf = xf;
            L.hairCurves.push_back(std::move(rec));
        }
        hairRecs_.resize(recBefore);

        if (id < 0) {
            std::fprintf(stderr, "[ftsl] curve \"%s\": no material -- registered as a definition (%zu strand%s), not rendered\n",
                         b.name.c_str(), strands.size(), strands.size() == 1 ? "" : "s");
            return true;
        }
        for (size_t i = 0; i < strands.size(); ++i) {
            const CurveStrand& st = strands[i];
            const int spans = curveSpanCount(top.basis, (int)st.pts.size());
            if (spans <= 0) {
                fail("curve: " + std::to_string(st.pts.size()) + " control points is not a valid " + top.basisName +
                     (top.basis == CurveBasis::Bezier ? " chain (needs 3k+1: 4, 7, 10, ...)" : " curve (needs at least 4)"));
                return false;
            }
            Curve c;
            c.matId = id;
            c.basis = top.basis;
            c.name  = b.name;
            c.firstSeg = (int)L.scene.curveSegs.size();
            c.segCount = tessellateCurve(st.pts, st.radii, top.basis, top.subdiv, id,
                                         (int)L.scene.curves.size(), L.scene.curveSegs, top.alpha);
            if (c.segCount <= 0) { fail("curve: control points are all coincident"); return false; }
            L.scene.curves.push_back(std::move(c));
        }
        if (strands.size() > 1)
            std::fprintf(stderr, "[ftsl] curve \"%s\": %zu strands\n", b.name.c_str(), strands.size());
        return true;
    }

    // ---- fur / groom generator ------------------------------------------------
    // `fur { on "<object>"  material <m>  count|density ... }` scatters strands over a
    // named surface. It is pure sugar over `curve`: the generator (src/fur.h) emits the
    // same Curve/CurveSeg records a hand-authored strand does, so nothing downstream —
    // BVH, CPU tracer, CUDA megakernel, raster preview — needs to know fur exists.
    //
    // DEFERRED to a second sweep (like `medium`) so `on "body"` resolves regardless of
    // authoring order: a `fur` block above the mesh it grows on is the natural way to
    // write it, and an order-dependent scene language is a trap.
    //
    //   on         "<name>"       required — a named sphere, mesh, quad or triangle
    //   material   <m>            required
    //   count      <n>            exact strand count           } one of the two
    //   density    <n>            strands per authored unit^2  }
    //   seed       <n>            groom realisation (default 0)
    //   points     <n>            control points per strand (default 5)
    //   segments   <n>            round cones per span (default 2)
    //   basis      linear|catmull_rom|bezier|bspline  (default catmull_rom)
    //   length <l>  length_jitter <0..1>
    //   radius <r>  radius_tip <r>        (radius_tip defaults to 0.25*radius — fur tapers)
    //   lift <0..1>  jitter <0..1>  root_offset <l>
    //   direction <x y z>  comb <0..1>
    //   gravity <x y z>    droop <0..1>
    //   curl <0..1>        curl_freq <n>
    //   clump <0..1>       clump_size <l>
    bool addFur(const Block& b, Loaded& L) {
        const std::string on = strOf(b, "on");
        if (on.empty()) { fail("fur needs `on \"<object>\"` — the named surface to grow on"); return false; }
        int id = matFieldId(b, L, "fur"); if (id < 0) return false;

        // Resolve the target as an INDEX RANGE, never as a pointer held across the
        // parameter reads below: Scene::tris is a vector, and a stored `Tri*` would be a
        // dangling reference the moment anything appended to it. The pointer is taken at
        // the call site, one statement before it is used.
        FurSurface surf;
        size_t triFirst = 0, triCount = 0;
        if (movingRefused(on, "fur `on`")) return false;
        auto sph = sphereByName_.find(on);
        auto tri = triRangeByName_.find(on);
        if (sph != sphereByName_.end()) {
            surf.isSphere = true;
            surf.center = sph->second.center;
            surf.radius = sph->second.radius;
        } else if (tri != triRangeByName_.end() && tri->second.second > 0) {
            triFirst = tri->second.first;
            triCount = tri->second.second;
        } else {
            fail("fur `on \"" + on + "\"` names no sphere, mesh, quad or triangle in the scene "
                 "(an instanced `mesh_instance` cannot be a fur target — its triangles live in "
                 "a BLAS, not in world space)");
            return false;
        }

        FurSpec sp;
        sp.matId = id;
        sp.name  = b.name.empty() ? ("fur:" + on) : b.name;

        const std::string bs = strOf(b, "basis", "catmull_rom");
        if      (bs == "linear")                        sp.basis = CurveBasis::Linear;
        else if (bs == "catmull_rom" || bs == "catmull-rom" ||
                 bs == "catmullrom")                    sp.basis = CurveBasis::CatmullRom;
        else if (bs == "bezier")                        sp.basis = CurveBasis::Bezier;
        else if (bs == "bspline" || bs == "b-spline")   sp.basis = CurveBasis::BSpline;
        else { fail("fur: unknown basis '" + bs + "' (linear, catmull_rom, bezier, bspline)"); return false; }

        {   std::string why;                                      // `spline`, as on curve / camera_curve
            if (!parseSplineAlpha(b, sp.alpha, why)) { fail("fur: " + why); return false; }
        }
        // `guides "a" "b" ...` (repeatable): the named curves whose flattened strands shape
        // this coat. Resolved NOW against curveByName_, which is complete by the deferred fur
        // sweep because every `curve` block has been built by then. Each guide is resampled
        // to `points` control points and stored root-relative, so blending is point-wise.
        {
            std::vector<std::string> gnames;
            for (const auto& s : b.stmts) {
                if (s.key != "guides" && s.key != "guide") continue;
                s.used = true;
                for (const std::string& w : s.val.words) gnames.push_back(w);
            }
            if (!gnames.empty()) {
                sp.guideNames   = gnames;
                sp.guideBlend   = (int)dblOf(b, "guide_blend", 3.0);
                sp.guideFalloff = Len(dblOf(b, "guide_falloff", 0.0));
                const int np = std::max(2, (int)dblOf(b, "points", 5.0));
                for (const std::string& gn : gnames) {
                    auto it = curveWorldByName_.find(gn);
                    if (it == curveWorldByName_.end()) {
                        fail("fur \"" + sp.name + "\": guides \"" + gn + "\" names no curve defined in the scene");
                        return false;
                    }
                    for (const CurveStrand& st : it->second) {
                        const CurveStrand r = resampleStrandCR(st, np, sp.alpha);
                        FurSpec::Guide g;
                        g.root = r.pts.empty() ? Vec3{0, 0, 0} : r.pts[0];
                        g.off.reserve(r.pts.size()); g.radii = r.radii;
                        for (const Vec3& q : r.pts) g.off.push_back(q - g.root);
                        sp.guides.push_back(std::move(g));
                    }
                }
                if (find(b, "length") || find(b, "direction") || find(b, "droop") || find(b, "lift"))
                    std::fprintf(stderr, "[fur] \"%s\": guides given -- `length`, `lift`, `direction`/`comb` and `droop` are ignored (the guides are the shape)\n",
                                 sp.name.c_str());
                std::fprintf(stderr, "[fur] \"%s\": %zu guide strand(s) from %zu curve(s), blend %d\n",
                             sp.name.c_str(), sp.guides.size(), gnames.size(), sp.guideBlend);
            }
        }
        sp.count  = (long long)dblOf(b, "count", 0.0);
        sp.seed   = (uint64_t)std::max(0.0, dblOf(b, "seed", 0.0));
        sp.points = (int)dblOf(b, "points", 5.0);
        sp.subdiv = (int)dblOf(b, "segments", 2.0);

        // Authored -> internal units. A length scales by L_; an AREA density scales by
        // 1/L_^2, which is the one conversion in this block that is easy to get backwards:
        // `density 20000` must mean 20000 hairs per authored square unit whatever `scene {
        // units }` says, so the count it implies has to be computed against the authored
        // area, i.e. internalArea / L_^2.
        sp.density   = dblOf(b, "density", 0.0) / (L_ * L_);
        sp.length    = Len(dblOf(b, "length", 0.05));
        sp.lengthJitter = dblOf(b, "length_jitter", 0.2);
        sp.radius    = Len(dblOf(b, "radius", 0.0008));
        // A negative tip radius is the sentinel for "unauthored", which fur.h turns into
        // 0.25*radius. An untapered fiber reads as wire, not hair, so fur's default
        // deliberately differs from `curve`'s (which defaults to no taper at all).
        sp.radiusTip = find(b, "radius_tip") ? Len(dblOf(b, "radius_tip", 0.0)) : -1.0;
        sp.lift      = dblOf(b, "lift", 1.0);
        sp.jitter    = dblOf(b, "jitter", 0.15);
        sp.rootOffset = Len(dblOf(b, "root_offset", 0.0));
        vec3Of(b, "direction", sp.comb);
        sp.combAmount = dblOf(b, "comb", 0.35);
        vec3Of(b, "gravity", sp.gravity);
        sp.droop     = dblOf(b, "droop", 0.25);
        sp.curl      = dblOf(b, "curl", 0.0);
        sp.curlFreq  = dblOf(b, "curl_freq", 3.0);
        sp.clump     = dblOf(b, "clump", 0.0);
        sp.clumpSize = Len(dblOf(b, "clump_size", 0.02));
        if (sp.count <= 0 && sp.density <= 0.0) {
            fail("fur '" + sp.name + "' needs a positive `count` or `density`");
            return false;
        }

        // `bald` — one or more spheres this groom must keep out of. Repeatable, and it
        // takes either form:
        //     bald "eye_l"          [margin]    a NAMED sphere already in the scene
        //     bald <x> <y> <z> <r>              an explicit centre and radius
        // The named form is the one that matters in practice: the eye is already authored
        // as a sphere, so naming it keeps the bare patch welded to the feature instead of
        // being a second copy of its coordinates that silently rots when the face moves.
        // The optional margin (authored units, default 0) grows the zone, which is how you
        // stop hairs GRAZING a rim they never quite enter.
        for (const auto& s : b.stmts) {
            if (s.key != "bald") continue;
            s.used = true;
            const auto& w = s.val.words;
            FurSpec::BaldZone z;
            if (!w.empty() && !isNumber(w[0])) {
                if (movingRefused(w[0], "fur `bald`")) return false;
                auto ball = sphereByName_.find(w[0]);
                if (ball == sphereByName_.end()) {
                    fail("fur '" + sp.name + "' bald \"" + w[0] + "\" names no sphere in the scene "
                         "(use `bald <x> <y> <z> <r>` for a zone that is not one)");
                    return false;
                }
                z.center = ball->second.center;             // already in internal units
                z.radius = ball->second.radius + (w.size() > 1 ? Len(num(s, 1)) : 0.0);
            } else if (w.size() >= 4) {
                z.center = P(Vec3{num(s, 0), num(s, 1), num(s, 2)});
                z.radius = Len(num(s, 3));
            } else {
                fail("fur '" + sp.name + "' bald needs `\"<sphere name>\" [margin]` or `<x> <y> <z> <r>`");
                return false;
            }
            if (z.radius > 0.0) sp.bald.push_back(z);
        }

        std::string ferr;
        long long culled = 0;
        if (!surf.isSphere) { surf.tris = L.scene.tris.data() + triFirst; surf.nTris = triCount; }
        const size_t segsBefore = L.scene.curveSegs.size();
        const size_t curvesBefore = L.scene.curves.size();
        const long long made = generateFur(sp, surf, L.scene.curves, L.scene.curveSegs, &ferr, &culled);
        if (made < 0) {
            // A stop during generation is not a scene error — it is a cancelled load, and
            // stopped() is what main.cpp reports. Only a real failure gets a message.
            if (!ferr.empty()) fail(ferr);
            return false;
        }
        char baldNote[96] = {0};
        if (!sp.bald.empty())
            std::snprintf(baldNote, sizeof baldNote, ", %lld culled by %zu bald zone%s",
                          culled, sp.bald.size(), sp.bald.size() == 1 ? "" : "s");
        std::fprintf(stderr, "[fur] \"%s\" on \"%s\": %lld strands, %zu segments (%s %.4g m^2)%s\n",
                     sp.name.c_str(), on.c_str(), made,
                     L.scene.curveSegs.size() - segsBefore,
                     surf.isSphere ? "sphere" : "mesh", furTargetArea(surf), baldNote);
        {   Loaded::FurInfo fi;
            fi.name = sp.name; fi.on = on; fi.guides = sp.guideNames; fi.strands = made;
            fi.firstCurve = (int)curvesBefore; fi.radius = sp.radius;
            L.furInfos.push_back(std::move(fi));
        }
        return true;
    }

    // A dynamic elastic's mesh at each of the frame's K keys, into `out`: read from its cache record
    // for frame `frame` (`cache` with the frame number in it) -- or, under -bake-elastic
    // (elastic::g_baking), simulated on from the frame before's record, or from rest when there is
    // none, and written as this frame's. `nh` handles, `handle(i)` each, holding the vertices of
    // `rest` within their radius. `moving[k]` (null: none) is its rest at each key where deformers
    // before it move one (applyDeformers): a held vertex's target is its place there plus the
    // handle's move.
    template <class HandleAt>
    bool dynamicElastic(size_t nh, HandleAt handle, const elastic::Params& P, const std::string& cache,
                        long long frame, const std::vector<Vec3>& rest,
                        const std::vector<std::array<int, 3>>& tris, int K, const Scene& S,
                        std::vector<std::vector<Vec3>>& out,
                        const std::vector<std::vector<Vec3>>* moving = nullptr) {
        std::vector<char> held(rest.size(), 0);
        std::vector<std::vector<Vec3>> targets = moving ? *moving : std::vector<std::vector<Vec3>>((size_t)K, rest);
        for (size_t hi = 0; hi < nh; ++hi) {
            const auto& h = handle(hi);
            int n = 0;
            for (size_t i = 0; i < rest.size(); ++i)
                if (length(rest[i] - h.at) <= h.radius) {
                    held[i] = 1;
                    ++n;
                    for (int k = 0; k < K; ++k) {
                        const Vec3& base = moving ? (*moving)[(size_t)k][i] : rest[i];
                        targets[(size_t)k][i] = base + (h.to[h.to.size() > 1 ? (size_t)k : 0] - h.at);
                    }
                }
            if (n == 0) {
                fail("deform elastic: a handle holds no vertex within its radius (raise `radius`)");
                return false;
            }
        }
        std::vector<double> times((size_t)K, 0.0);
        for (int k = 0; k < K && K > 1; ++k) times[(size_t)k] = S.motionA + (S.motionB - S.motionA) * k / (K - 1);
        const uint64_t key = elastic::keyOf(rest, tris, held, P);
        const uint64_t pathKey = elastic::pathKeyOf(held, targets, moving);
        std::string path, cacheErr;
        elastic::framePath(cache, frame, path);
        elastic::Record rec;
        if (elastic::g_baking) {
            std::string prevPath;
            elastic::framePath(cache, frame - 1, prevPath);
            elastic::Record prev;
            const elastic::Record* pp = nullptr;
            if (elastic::read(prevPath, prev, cacheErr)) {
                if (prev.key != key) {
                    fail("deform elastic: " + prevPath + " was baked for another mesh, handles or settings -- "
                         "delete it, or bake the shot from its first frame");
                    return false;
                }
                pp = &prev;
            } else if (!cacheErr.empty()) {
                fail("deform elastic: " + cacheErr);
                return false;
            } else {
                std::printf("[elastic] frame %lld: no record for frame %lld -- starting at rest\n", frame, frame - 1);
            }
            const uint64_t chain = elastic::chainKeyOf(pp ? pp->chainKey : 0, key, pathKey, frame, times);
            std::string ignored;
            if (elastic::read(path, rec, ignored) && rec.frame == frame && rec.chainKey == chain &&
                rec.pos.size() == (size_t)K && rec.vel.size() == rest.size()) {
                std::printf("[elastic] frame %lld is up to date (%s)\n", frame, path.c_str());
            } else {
                if (!elastic::bakeFrame(rest, tris, held, targets, times, frame, P, pp, rec, cacheErr, moving)) {
                    if (!stopped()) fail("deform elastic: " + cacheErr);
                    return false;
                }
                rec.key = key;
                rec.pathKey = pathKey;
                rec.chainKey = chain;
                if (!elastic::write(path, rec, cacheErr)) { fail("deform elastic: " + cacheErr); return false; }
                std::printf("[elastic] baked frame %lld (%zu vertices, %d keys) -> %s\n", frame, rest.size(), K,
                            path.c_str());
            }
        } else {
            if (!elastic::read(path, rec, cacheErr)) {
                fail(cacheErr.empty() ? "deform elastic: no cache record " + path + " -- bake the shot first "
                                   "(ftrace -bake-elastic <scene%04d.ftsl> <first> <last>)"
                                 : "deform elastic: " + cacheErr);
                return false;
            }
            bool same = rec.key == key && rec.frame == frame && rec.times.size() == (size_t)K;
            for (int k = 0; same && k < K; ++k) same = std::fabs(rec.times[(size_t)k] - times[(size_t)k]) < 1e-9;
            if (!same) {
                fail("deform elastic: " + path + " was baked for another mesh, handles, settings or keys -- "
                     "bake the shot again");
                return false;
            }
            if (rec.pathKey != pathKey) {
                fail("deform elastic: " + path + " was baked for other handle targets (a `to` or its keys "
                     "changed, or the deformers before it) -- bake the shot again from this frame");
                return false;
            }
        }
        out = std::move(rec.pos);
        return true;
    }

    // ---- deformers (ROADMAP 11 stage E) ----
    // A mesh's `deform falloff|rbf|elastic { ... handle { at  to  radius } ... }` blocks, applied in
    // order to the triangles it just added (from `triStart`), in the mesh's own coordinates: as its
    // file gives them, before `xf` (its translate / rotate / scale, its groups' and the unit scale,
    // which took them to the scene). So a deformation travels with its mesh wherever it is put. A
    // handle's `to` may be keyed -- `motion { key { to x y z } ... }`, spread evenly over the motion
    // interval -- and then every deformer is evaluated at every key on the same rest mesh: the
    // triangles keep the instant's shape (which must be a key) and get the others as vertex keys
    // (Tri::vkeys), in the scene at the instant. In a moving group the group's motion set then
    // carries those (Scene::deformedCorners).
    // Whether a mesh block carries a dynamic elastic (`deform elastic { dynamic { ... } }`).
    static bool hasDynamicElastic(const Block& b) {
        for (const auto& st : b.stmts)
            if (st.key == "deform" && st.val.block && st.val.block->type == "elastic")
                for (const auto& d : st.val.block->stmts)
                    if (d.key == "dynamic") return true;
        return false;
    }
    // `exactOwn`, when given, is the same triangles loaded unplaced: the mesh's own coordinates
    // exactly, which a dynamic elastic's cache key needs.
    bool applyDeformers(const Block& b, Loaded& L, size_t triStart, const Affine& xf,
                        const std::vector<Tri>* exactOwn = nullptr) {
        struct Hd { Vec3 at; double radius = 0.0; std::vector<Vec3> to; };
        // A dynamic elastic's `dynamic { ... }` (elastic_cache.h).
        struct Dyn { bool on = false; elastic::Params P; std::string cache; long long frame = 0; };
        struct Dk { std::string kind; const Block* blk; std::vector<Hd> hs; Dyn dyn; };
        std::vector<Dk> stack;
        for (const auto& s : b.stmts) {
            if (s.key != "deform") continue;
            s.used = true;
            if (!s.val.block) { fail("mesh: `deform` takes a block: deform falloff|rbf|elastic { ... }"); return false; }
            const Block& db = *s.val.block;
            Dk d;
            d.kind = db.type;
            d.blk = &db;
            if (d.kind != "falloff" && d.kind != "rbf" && d.kind != "elastic") {
                fail("mesh: unknown deformer '" + d.kind + "' (falloff, rbf, elastic)");
                return false;
            }
            for (const auto& hs : db.stmts) {
                if (hs.key != "handle") continue;
                hs.used = true;
                if (!hs.val.block) { fail("deform: `handle` takes a block { at x y z  to x y z  radius r }"); return false; }
                const Block& hb = *hs.val.block;
                Hd h;
                Vec3 v;
                if (!vec3Of(hb, "at", v)) { fail("deform: a handle needs `at x y z`"); return false; }
                h.at = v;                                   // the mesh's own coordinates, as `xf` maps
                h.radius = dblOf(hb, "radius", 0.0);
                if (d.kind == "falloff" && !(h.radius > 0.0)) {
                    fail("deform falloff: a handle needs a `radius` above 0 -- how far its pull reaches");
                    return false;
                }
                if (const Stmt* mo = find(hb, "motion"); mo && mo->val.block) {
                    for (const auto& ks : mo->val.block->stmts) {
                        if (ks.key != "key" || !ks.val.block) { fail("deform: only `key { to x y z }` belongs in a handle's motion"); return false; }
                        ks.used = true;
                        if (!vec3Of(*ks.val.block, "to", v)) { fail("deform: a handle's key needs `to x y z`"); return false; }
                        h.to.push_back(v);
                    }
                    if (h.to.size() < 2) { fail("deform: give a handle's motion at least two keys"); return false; }
                    // Keys that all agree move nothing: a still handle, so a still mesh stays still.
                    bool still = true;
                    for (const Vec3& t : h.to)
                        still = still && t.x == h.to[0].x && t.y == h.to[0].y && t.z == h.to[0].z;
                    if (still) h.to.resize(1);
                } else {
                    if (find(hb, "to") && !vec3Of(hb, "to", v)) {
                        fail("deform: a handle's `to` needs three numbers, x y z");
                        return false;
                    }
                    h.to.push_back(find(hb, "to") ? v : h.at);
                }
                d.hs.push_back(h);
            }
            if (d.hs.empty()) { fail("deform " + d.kind + ": give it at least one `handle`"); return false; }
            if (const Stmt* dy = find(db, "dynamic"); dy) {
                dy->used = true;
                if (d.kind != "elastic") { fail("deform " + d.kind + ": only an elastic is dynamic"); return false; }
                if (!dy->val.block) {
                    fail("deform elastic: `dynamic` takes a block { cache \"jelly_%04d.ftec\"  frame N ... }");
                    return false;
                }
                if (find(db, "iterations")) {
                    fail("deform elastic: a dynamic elastic takes its rounds per step from "
                         "`dynamic { iterations N }`");
                    return false;
                }
                const Block& yb = *dy->val.block;
                Dyn& y = d.dyn;
                y.on = true;
                y.cache = strOf(yb, "cache");
                if (y.cache.empty() || !find(yb, "frame")) {
                    fail("deform elastic: a dynamic elastic needs `cache \"<path with %04d>\"` and `frame N`, "
                         "the shot's frame this scene is");
                    return false;
                }
                y.frame = (long long)std::llround(dblOf(yb, "frame", 0.0));
                y.P.mass = dblOf(yb, "mass", y.P.mass);
                y.P.stiffness = dblOf(yb, "stiffness", y.P.stiffness);
                y.P.damping = dblOf(yb, "damping", y.P.damping);
                y.P.fps = dblOf(yb, "fps", y.P.fps);
                y.P.substeps = (int)dblOf(yb, "substeps", y.P.substeps);
                y.P.iterations = (int)dblOf(yb, "iterations", y.P.iterations);
                if (!(y.P.mass > 0.0) || !(y.P.stiffness > 0.0) || !(y.P.damping >= 0.0 && y.P.damping <= 1.0) ||
                    !(y.P.fps > 0.0) || y.P.substeps < 1 || y.P.iterations < 1) {
                    fail("deform elastic: dynamic needs mass, stiffness and fps above 0, damping from 0 to 1, "
                         "and substeps and iterations of 1 or more");
                    return false;
                }
                std::string probe;
                if (!elastic::framePath(y.cache, y.frame, probe)) {
                    fail("deform elastic: `cache` needs exactly one frame number in it (%d, %04d, ...)");
                    return false;
                }
            }
            stack.push_back(std::move(d));
        }
        if (stack.empty()) return true;
        // A mesh takes one dynamic elastic (its cache is the mesh's); `dI` is where it sits.
        int dI = -1;
        for (size_t di = 0; di < stack.size(); ++di)
            if (stack[di].dyn.on) {
                if (dI >= 0) { fail("deform elastic: a mesh takes one dynamic elastic"); return false; }
                dI = (int)di;
            }
        Scene& S = L.scene;
        const size_t triEnd = S.tris.size();
        // The keys: every keyed handle has the same count, spread evenly over the interval.
        int K = 1;
        for (const Dk& d : stack)
            for (const Hd& h : d.hs)
                if (h.to.size() > 1) {
                    if (K > 1 && (int)h.to.size() != K) {
                        fail("deform: every keyed handle of a mesh needs the same number of keys");
                        return false;
                    }
                    K = (int)h.to.size();
                }
        // A dynamic elastic moves through the frame whether its handles do or not -- it rings on
        // after they stop -- so over a motion interval it gets keys anyway, about one a substep,
        // to blur by and give the guide pass its motion. The instant must be one of them.
        if (K == 1 && dI >= 0 && S.motionB > S.motionA) {
            const int want = std::max(3, (int)std::ceil((S.motionB - S.motionA) * stack[(size_t)dI].dyn.P.substeps) + 1);
            for (int k = want; k <= std::max(want, 129) && K == 1; ++k) {
                const double j = S.motionU(0.0) * (k - 1);
                if (std::fabs(j - std::lround(j)) < 1e-9) K = k;
            }
            if (K == 1) {
                fail("deform elastic: no even spread of keys over the motion interval puts one at the frame's "
                     "instant (centre the interval on it, -0.5 0.5 say)");
                return false;
            }
        }
        int kNow = 0;   // the key at the frame's instant
        if (K > 1) {
            if (!(S.motionB > S.motionA)) {
                fail("deform: a keyed handle needs the scene's `motion_interval a b` (scene { ... })");
                return false;
            }
            const double j = S.motionU(0.0) * (K - 1);
            kNow = (int)std::lround(j);
            if (std::fabs(j - kNow) > 1e-9) {
                fail("deform: a handle's keys must put one at the frame's instant (an odd count over "
                     "an interval centred on it, say)");
                return false;
            }
        }
        // Weld the triangles' corners into shared vertices (by exact position).
        std::vector<Vec3> rest;
        std::vector<std::array<int, 3>> corner(triEnd - triStart);
        std::vector<std::pair<size_t, int>> firstCorner;   // each vertex's first corner (tri, corner)
        {
            std::map<std::array<double, 3>, int> at;
            for (size_t t = triStart; t < triEnd; ++t)
                for (int c = 0; c < 3; ++c) {
                    const Vec3& p = c == 0 ? S.tris[t].v0 : (c == 1 ? S.tris[t].v1 : S.tris[t].v2);
                    auto [it, fresh] = at.insert({{p.x, p.y, p.z}, (int)rest.size()});
                    if (fresh) { rest.push_back(p); firstCorner.push_back({t - triStart, c}); }
                    corner[t - triStart][(size_t)c] = it->second;
                }
        }
        std::vector<std::array<int, 3>> tris(corner);
        // The deformers work in the mesh's own coordinates (`own`); each vertex's move there is
        // taken back to the scene by xf's linear part, so a vertex that does not move keeps its
        // scene position exactly.
        if (!(std::fabs(xf.det()) >= 1e-30)) {   // Affine::inverse's own threshold
            fail("mesh: a deforming mesh's transform is singular (a scale of zero, or nearly)");
            return false;
        }
        const Affine toOwn = xf.inverse();
        std::vector<Vec3> own(rest.size());
        if (exactOwn && exactOwn->size() != triEnd - triStart) {
            std::fprintf(stderr, "[ftsl] warning: mesh \"%s\": its unplaced load gave another triangle count; "
                                 "a dynamic elastic's cache key then follows its placement\n", b.name.c_str());
            exactOwn = nullptr;
        }
        for (size_t i = 0; i < rest.size(); ++i) {
            if (exactOwn) {
                const Tri& t = (*exactOwn)[firstCorner[i].first];
                own[i] = firstCorner[i].second == 0 ? t.v0 : (firstCorner[i].second == 1 ? t.v1 : t.v2);
            } else {
                own[i] = toOwn.apply(rest[i]);
            }
        }
        // One deformer, not the dynamic elastic, at key k on `p`: each works on the last one's output.
        auto applyOne = [&](const Dk& d, std::vector<Vec3>& p, int k) -> bool {
                std::vector<deform::Handle> hs;
                for (const Hd& h : d.hs) hs.push_back({h.at, h.to[h.to.size() > 1 ? (size_t)k : 0], h.radius});
                if (d.kind == "falloff") {
                    const std::string pr = strOf(*d.blk, "profile", "smooth");
                    const deform::Profile prof = pr == "linear" ? deform::Profile::Linear
                                               : pr == "gaussian" ? deform::Profile::Gaussian : deform::Profile::Smooth;
                    if (pr != "smooth" && pr != "linear" && pr != "gaussian") {
                        fail("deform falloff: profile smooth, linear or gaussian"); return false;
                    }
                    deform::falloff(p, hs, prof);
                } else if (d.kind == "rbf") {
                    const std::string kn = strOf(*d.blk, "kernel", "biharmonic");
                    const deform::Kernel ker = kn == "triharmonic" ? deform::Kernel::Triharmonic
                                             : kn == "gaussian" ? deform::Kernel::Gaussian
                                             : kn == "multiquadric" ? deform::Kernel::Multiquadric
                                             : deform::Kernel::Biharmonic;
                    if (kn != "biharmonic" && kn != "triharmonic" && kn != "gaussian" && kn != "multiquadric") {
                        fail("deform rbf: kernel biharmonic, triharmonic, gaussian or multiquadric"); return false;
                    }
                    std::string err;
                    if (!deform::rbf(p, hs, ker, dblOf(*d.blk, "eps", 1.0), err)) { fail("deform rbf: " + err); return false; }
                } else {
                    // Elastic: each handle holds the vertices within its radius, carried by its move;
                    // the rest follows as rigidly as it can.
                    deform::Arap arap;
                    arap.build(p, tris);
                    std::vector<char> held(p.size(), 0);
                    std::vector<Vec3> target = p;
                    for (const deform::Handle& h : hs) {
                        int n = 0;
                        for (size_t i = 0; i < p.size(); ++i)
                            if (length(p[i] - h.at) <= h.radius) {
                                held[i] = 1; target[i] = p[i] + (h.to - h.at); ++n;
                            }
                        if (n == 0) {
                            fail("deform elastic: a handle holds no vertex within its radius (raise `radius`)");
                            return false;
                        }
                    }
                    std::vector<Vec3> x = p;
                    if (!arap.solve(held, target, x, std::max(1, (int)dblOf(*d.blk, "iterations", 30.0)), 0.0,
                                    nullptr, /*fromRest*/true)) {
                        if (!stopped()) fail("deform elastic: its solve was interrupted");
                        return false;
                    }
                    p = std::move(x);
                }
                return true;
        };
        // A dynamic elastic is simulated through the shot rather than solved at each key. Its keys
        // come from its cache record -- or, baking, from the simulation that record continues. The
        // deformers before it give its rest at each key (`moving`: the mesh as loaded where there
        // are none), on which it is simulated -- its handles pick their vertices on the mesh as
        // loaded and hold them at their place on that rest plus the handle's move; those after it
        // work on its output.
        std::vector<std::vector<Vec3>> dynPos, moving;
        if (dI > 0) {
            // Deformers whose handles all hold still give one rest at every key: solved once.
            bool keyedBefore = false;
            for (int di = 0; di < dI; ++di)
                for (const Hd& h : stack[(size_t)di].hs) keyedBefore = keyedBefore || h.to.size() > 1;
            moving.resize((size_t)K);
            for (int k = 0; k < K; ++k) {
                if (k > 0 && !keyedBefore) { moving[(size_t)k] = moving[0]; continue; }
                std::vector<Vec3> p = own;
                for (int di = 0; di < dI; ++di)
                    if (!applyOne(stack[(size_t)di], p, k)) return false;
                moving[(size_t)k] = std::move(p);
            }
        }
        if (dI >= 0) {
            const Dk& d = stack[(size_t)dI];
            if (!dynamicElastic(d.hs.size(), [&](size_t i) -> const Hd& { return d.hs[i]; }, d.dyn.P, d.dyn.cache,
                                d.dyn.frame, own, tris, K, S, dynPos, dI > 0 ? &moving : nullptr))
                return false;
        }
        // The stack at key k: from the dynamic elastic's output where there is one, every deformer
        // after it in order.
        std::vector<std::vector<Vec3>> keyPos((size_t)K);
        for (int k = 0; k < K; ++k) {
            std::vector<Vec3> p = dI >= 0 ? dynPos[(size_t)k] : own;
            for (size_t di = (size_t)(dI + 1); di < stack.size(); ++di)
                if (!applyOne(stack[di], p, k)) return false;
            for (size_t i = 0; i < p.size(); ++i) p[i] = rest[i] + xf.applyDir(p[i] - own[i]);
            keyPos[(size_t)k] = std::move(p);
        }
        // Vertex normals (area-weighted) of the rest mesh and of each key's, to turn the corners'
        // own normals by: a corner keeps its offset from its vertex's normal as the surface bends.
        const auto vnormals = [&](const std::vector<Vec3>& p) {
            std::vector<Vec3> n(p.size(), Vec3{0, 0, 0});
            for (const auto& t : tris) {
                const Vec3 f = cross(p[(size_t)t[1]] - p[(size_t)t[0]], p[(size_t)t[2]] - p[(size_t)t[0]]);
                for (int c = 0; c < 3; ++c) n[(size_t)t[(size_t)c]] = n[(size_t)t[(size_t)c]] + f;
            }
            for (Vec3& v : n) { const double l = length(v); v = l > 0.0 ? v * (1.0 / l) : Vec3{0, 0, 1}; }
            return n;
        };
        const std::vector<Vec3> nRest = vnormals(rest);
        // Turn v by the rotation that takes unit a to unit b (Rodrigues).
        const auto turn = [](const Vec3& a, const Vec3& b, const Vec3& v) {
            const Vec3 k = cross(a, b);
            const double c = dot(a, b);
            if (c < -0.999999) return v * -1.0;
            return v + cross(k, v) + cross(k, cross(k, v)) * (1.0 / (1.0 + c));
        };
        std::vector<std::vector<Vec3>> keyN((size_t)K);
        for (int k = 0; k < K; ++k) keyN[(size_t)k] = vnormals(keyPos[(size_t)k]);
        const auto cornerNormal = [&](const Tri& t0, int c, int vi, int k) {
            const Vec3& n0 = c == 0 ? t0.n0 : (c == 1 ? t0.n1 : t0.n2);
            if (dot(n0, n0) < 1e-24) return Vec3{0, 0, 0};          // none authored: finalize's face normal
            return normalize(turn(nRest[(size_t)vi], keyN[(size_t)k][(size_t)vi], n0));
        };
        // A glowing mesh's samples are taken on its triangles as they deform (Scene::
        // deformedEmitPoint), and `emit_orient` turns the keys' corners around with the triangle's.
        const bool keyed = K > 1;
        for (size_t t = triStart; t < triEnd; ++t) {
            Tri& tr = S.tris[t];
            const Tri orig = tr;
            const auto& vc = corner[t - triStart];
            if (keyed) {
                tr.vkeys = (int)S.vertexKeys.size();
                tr.vkeyCount = K;
                for (int k = 0; k < K; ++k) {
                    for (int c = 0; c < 3; ++c) S.vertexKeys.push_back(keyPos[(size_t)k][(size_t)vc[(size_t)c]]);
                    // A corner with no normal authored keeps zero, so Tri::finalize gives the
                    // blended face its own normal at the path's time.
                    for (int c = 0; c < 3; ++c) S.vertexKeys.push_back(cornerNormal(orig, c, vc[(size_t)c], k));
                }
            }
            tr.v0 = keyPos[(size_t)kNow][(size_t)vc[0]];
            tr.v1 = keyPos[(size_t)kNow][(size_t)vc[1]];
            tr.v2 = keyPos[(size_t)kNow][(size_t)vc[2]];
            tr.n0 = cornerNormal(orig, 0, vc[0], kNow);
            tr.n1 = cornerNormal(orig, 1, vc[1], kNow);
            tr.n2 = cornerNormal(orig, 2, vc[2], kNow);
        }
        if (keyed && !b.name.empty()) movingNames_.insert({b.name, "it deforms through the shutter"});
        return true;
    }

    bool addMesh(const Block& b, Loaded& L, const Affine& parentXf = Affine::identity()) {
        std::string file = strOf(b, "file");
        if (file.empty()) { fail("mesh needs a file"); return false; }
        int id = matFieldId(b, L, "mesh"); if (id < 0) return false;
        MeshXform mx;
        vec3Of(b, "translate", mx.translate);
        vec3Of(b, "rotate", mx.rotDeg);
        // scale accepts a single uniform value or a vec3.
        const Stmt* sc = find(b, "scale");
        if (sc) {
            if (!scaleOf(*sc, mx.scale)) return false;
        }
        // Compose the enclosing group's authored-space transform with the mesh's
        // own local transform, then fold the unit scale into the OUTPUT so the
        // baked verts land in metres (scaling an affine's linear part and
        // translation by L_ scales its result by L_). With parentXf = identity
        // this reproduces the old `scale*=L_; translate*=L_` path exactly.
        Affine xf = parentXf.compose(mx.toAffine());
        for (double& e : xf.m) e *= L_;
        xf.t = xf.t * L_;
        // `uv use_mesh` reads texture coordinates from the OBJ's `vt` records (needed
        // for textured materials); the default keeps the Tri fallback UVs.
        // `uv planar|spherical|cylindrical [x|y|z]` instead synthesizes UVs at load
        // time from the world-space vertex positions (spec §9.2 procedural
        // projections), for meshes without their own `vt` coordinates. The optional
        // second token picks the projection/up axis (default y).
        const std::string uvMode = strOf(b, "uv");
        bool loadUV = (uvMode == "use_mesh");
        UvProjection uvProj = parseUvProjection(uvMode);
        // The projection/up axis is an optional value continuation on the `uv`
        // statement. It must be a `key=val` param (`uv planar axis=x`) — a bareword
        // (`uv planar x`) would start a NEW statement the parser never folds back in,
        // so the axis would be silently ignored. Default y.
        int uvAxis = 1;   // y up by default
        if (const Stmt* uvs = find(b, "uv"); uvs && uvMode != "triplanar") {
            for (size_t i = 1; i < uvs->val.words.size(); ++i) {
                std::string k, a;
                if (!splitEq(uvs->val.words[i], k, a) || k != "axis") continue;
                if (a == "x") uvAxis = 0; else if (a == "z") uvAxis = 2; else uvAxis = 1;
            }
        }
        // `uv triplanar [<s>|scale=<s>]` (spec §9.2) can't be baked into per-vertex
        // UVs — it blends three world-axis projections per hit, weighted by the
        // surface normal — so it's carried on the bound material as a world-to-texture
        // scale (repeats per world unit) and applied in diffuseReflectance / dDiffuseRho.
        // The scale must be a *value continuation* the parser keeps on the `uv`
        // statement: a bare number (`uv triplanar 4`) or a `key=val` param
        // (`uv triplanar scale=4`). A bareword `scale` would instead start a NEW
        // statement and collide with the mesh's own `scale` transform, so it is not
        // accepted. Default scale 1.0.
        if (uvMode == "triplanar") {
            double tpScale = 1.0;
            if (const Stmt* uvs = find(b, "uv")) {
                const auto& w = uvs->val.words;
                for (size_t i = 1; i < w.size(); ++i) {
                    std::string k, val;
                    if (splitEq(w[i], k, val)) { if (k == "scale") tpScale = num(val, "uv triplanar scale=", uvs->line); }
                    else                       tpScale = num(*uvs, i);   // a bare number; a word is refused
                }
            }
            if (id >= 0 && id < (int)L.scene.mats.size()) L.scene.mats[id].triplanarScale = tpScale;
            loadUV = false; uvProj = UvProjection::None;
        }
        // `usemtl use_names` switches material per OBJ `usemtl` group by matching the
        // group name to an FTSL material of the same name (unknown -> the mesh's
        // default `material`). Two-token maps can't survive the statement splitter,
        // so name-matching is the grammar-friendly convention (mirrors `uv use_mesh`).
        bool useNames = (strOf(b, "usemtl") == "use_names");
        MtlResolver resolver = [this, &L](const std::string& nm) -> int {
            return lookupMaterial(nm, L);   // resolves a free `a` to albedo_default
        };
        // `shape_only yes` — load this mesh's triangles as a SHAPE REFERENCE only and
        // keep them out of the rendered scene. The motivating case is fog cut to an
        // imported silhouette: `medium { bounds { object "cloud" } }` bakes the mesh
        // into an occupancy lattice, after which the 1.8M-triangle shell is not only
        // useless but actively wrong — it would render as a solid surface wrapped
        // around the fog it was supposed to define, and would cost a BVH it never
        // needs. There is no material that means "not there" (a `filter` with
        // transmit 1 still consumes a bounce at every crossing), so this is a load-time
        // property of the mesh, applied once the shape has been consumed.
        std::string soStr = strOf(b, "shape_only");
        bool shapeOnly = !soStr.empty() &&
                         !(soStr == "no" || soStr == "off" || soStr == "false" || soStr == "0");
        if (shapeOnly && b.name.empty()) {
            fail("mesh `shape_only` needs a \"name\" — the whole point is for something "
                 "else (e.g. `medium { bounds { object \"…\" } }`) to reference the shape");
            return false;
        }
        if (shapeOnly && id >= 0 && id < (int)L.scene.mats.size() && L.scene.mats[id].isLight) {
            fail("mesh \"" + b.name + "\": `shape_only` cannot be combined with an emissive "
                 "(`emit`) material — a light with no surface would be silently dropped");
            return false;
        }
        size_t triStart = L.scene.tris.size();
        std::vector<GltfSection> gltfSecs;   // this block's glTF parts, for a tool (keepSectionsRef)
        // Dispatch by file extension: .gltf/.glb use the glTF loader (which imports
        // its own pbrMetallicRoughness materials by default; `import_materials no`
        // forces the FTSL-assigned `material` on every primitive). Everything else
        // is an OBJ. Extension match is case-insensitive.
        std::string ext;
        if (size_t dot = file.find_last_of('.'); dot != std::string::npos) {
            ext = file.substr(dot);
            for (char& c : ext) c = (char)std::tolower((unsigned char)c);
        }
        std::string imErr;
        const int importMetal = importMetalOf(b, ext, file, imErr);
        if (importMetal == -2) { fail("mesh: " + imErr); return false; }
        // The file's triangles into `into`, placed by `x`. `main`: the mesh itself (its materials
        // imported, its glTF sections kept); otherwise a positions-only second load (below).
        const auto loadFile = [&](Scene& into, const Affine& x, bool main) -> bool {
        if (ext == ".gltf" || ext == ".glb") {
            bool importMats = main && (strOf(b, "import_materials") != "no");
            // `skip_material <substr>[,<substr>…]` (glTF/GLB only), repeatable: drop
            // every primitive whose glTF material name contains one of these, matched
            // case-insensitively. Asset-store models routinely bundle a ground plane
            // or studio backdrop into the same file as the subject, and there is no
            // way to subtract geometry after loading. NOTE: list several by repeating
            // the statement or comma-joining them — a space-separated `a b` would be
            // split into a separate statement by the parser (see wordListOf).
            std::vector<std::string> skipMats = wordListOf(b, "skip_material");
            std::string gerr;
            {
                detail::AssetTimer _at;
                if (loadGltf(into, file.c_str(), id, x, importMats, gerr, skipMats,
                             (main && keepSectionsRef()) ? &gltfSecs : nullptr, importMetal,
                             frameCache) == 0
                    && !gerr.empty()) {
                    fail("mesh: " + gerr); return false;
                }
            }
        } else if (ext == ".fbx") {
            // Autodesk FBX via the vendored ufbx bridge. `uv use_mesh` pulls the file's
            // first UV set; procedural UV projections and crease smoothing are OBJ-only.
            std::string ferr;
            {
                detail::AssetTimer _at;
                // FBX imports its materials by default, like the OBJ (.mtl) and glTF
                // paths; `import_materials no` opts out of all three.
                if (loadFbx(into, file.c_str(), id, x, loadUV, ferr,
                            main && strOf(b, "import_materials") != "no") == 0 && !ferr.empty()) {
                    fail("mesh: " + ferr); return false;
                }
            }
        } else if (ext == ".ply" || ext == ".stl") {
            // Stanford PLY / stereolithography STL (see the format notes in mesh.h).
            // Both run the same finishing passes as the OBJ path, so `smooth` and the
            // procedural `uv` projections behave identically; PLY additionally honours
            // authored `nx/ny/nz` and texture coordinates when the file carries them.
            double creaseAngleDeg = -1.0;
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            std::string merr;
            {
                detail::AssetTimer _at;
                const std::string* mb = assetBytes(file);
                int n = 0;
                if (ext == ".ply")
                    n = mb ? loadPlyBytes(into, *mb, file.c_str(), id, x, loadUV, merr,
                                          uvProj, uvAxis, creaseAngleDeg)
                           : loadPly(into, file.c_str(), id, x, loadUV, merr,
                                     uvProj, uvAxis, creaseAngleDeg);
                else
                    n = mb ? loadStlBytes(into, *mb, file.c_str(), id, x, merr,
                                          uvProj, uvAxis, creaseAngleDeg)
                           : loadStl(into, file.c_str(), id, x, merr,
                                     uvProj, uvAxis, creaseAngleDeg);
                if (n == 0) { fail("mesh: " + (merr.empty() ? "no triangles loaded" : merr)); return false; }
            }
        } else if (ext == ".ftmesh") {
            // Binary indexed mesh (see the format note in mesh.h). Accepts the same
            // `smooth` / `uv` statements as the OBJ path and runs the identical
            // finishing passes, so a generator can switch a mesh from .obj to .ftmesh
            // without changing how the scene shades — only how fast it loads. A
            // .ftmesh that carries its own normals skips smoothing, exactly as an OBJ
            // with `vn` does.
            double creaseAngleDeg = -1.0;
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            std::string merr;
            {
                detail::AssetTimer _at;
                const std::string* mb = assetBytes(file);
                int n = mb ? loadFtmeshBytes(into, *mb, file.c_str(), id, x, loadUV,
                                             merr, uvProj, uvAxis, creaseAngleDeg)
                           : loadFtmesh(into, file.c_str(), id, x, loadUV, merr,
                                        uvProj, uvAxis, creaseAngleDeg);
                if (n == 0 && !merr.empty()) { fail("mesh: " + merr); return false; }
            }
        } else {
            // `smooth [<deg>]` (OBJ only): when the mesh has no `vn`, auto-generate
            // smooth shading normals, merging faces across edges softer than <deg>
            // (default 40°) and leaving sharper creases faceted. Authored `vn` wins.
            double creaseAngleDeg = -1.0;
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            {
                detail::AssetTimer _at;
                const MtlResolver* res = (useNames && main) ? &resolver : nullptr;
                // OBJ now imports its companion .mtl by default, the same way the
                // glTF path imports its materials; `import_materials no` opts out of both.
                const bool objImportMats = main && (strOf(b, "import_materials") != "no");
                int n = 0;
                if (const std::string* mb = assetBytes(file))
                    n = loadObjBytes(into, *mb, file.c_str(), id, x, loadUV, res,
                                     uvProj, uvAxis, creaseAngleDeg, objImportMats);
                else
                    n = loadObj(into, file.c_str(), id, x, loadUV, res,
                                uvProj, uvAxis, creaseAngleDeg, objImportMats);
                // A mesh that loaded nothing is an error, not an empty object. This
                // return value used to be discarded, which is precisely how an
                // unsupported format (.ply/.stl fell through to this OBJ branch)
                // became a silent, fully-successful render of an empty scene.
                if (n == 0) {
                    // Say WHICH of the two it was. "loaded no triangles" on its own
                    // sends the user hunting through a file that may not even exist.
                    std::string why = assetBytes(file)
                                          ? std::string("parsed as OBJ but held no faces — is it "
                                                        "really the format its extension claims?")
                                          : assetbytes::describeOpenFailure(file);
                    fail("mesh: " + file + ": " + why);
                    return false;
                }
            }
        }
            return true;
        };
        if (!loadFile(L.scene, xf, true)) return false;
        // A dynamic elastic's cache key is its mesh in its own coordinates, which must not depend
        // on where the mesh is placed: they come from the file loaded again, unplaced, rather
        // than from the placed triangles carried back (whose rounding follows the placement).
        std::optional<Scene> ownScene;                 // built only for a dynamic elastic
        const std::vector<Tri>* exactOwn = nullptr;
        if (hasDynamicElastic(b)) {
            ownScene.emplace();
            ownScene->mats = L.scene.mats;             // the loaders read the mesh's material by id
            if (!loadFile(*ownScene, Affine::identity(), false)) return false;
            exactOwn = &ownScene->tris;
        }
        if (!applyDeformers(b, L, triStart, xf, exactOwn)) return false;
        // Record the object as a named mesh group (for -check-watertight): the range of
        // world triangles this block just appended. Unnamed blocks get a synthesized
        // "mesh#N" label so the report can still point at them.
        if (L.scene.tris.size() > triStart) {
            MeshGroup g;
            g.name = b.name.empty() ? ("mesh#" + std::to_string(L.scene.meshGroups.size())) : b.name;
            g.triStart = triStart;
            g.triCount = L.scene.tris.size() - triStart;
            g.blasId   = -1;
            g.matId    = id;
            g.shapeOnly = shapeOnly;
            if (!b.name.empty()) triRangeByName_[b.name] = {triStart, L.scene.tris.size() - triStart};
            L.scene.meshGroups.push_back(std::move(g));
            // A shape-only mesh exists purely to hand its silhouette to something else
            // (today: a `medium { bounds { object "<name>" } }` containment bake). Its
            // triangles have to survive until the deferred medium sweep has read them,
            // so the actual removal happens later, in stripShapeOnlyMeshes().
            if (shapeOnly) shapeOnlyGroups_.push_back(L.scene.meshGroups.size() - 1);
        }
        // A tool's sections (keepSectionsRef): the glTF parts this block added -- and the ones it
        // skipped, whose triangles travel in the record, never in the scene.
        if (!gltfSecs.empty()) {
            const int grp = (L.scene.tris.size() > triStart) ? (int)L.scene.meshGroups.size() - 1 : -1;
            for (GltfSection& gs : gltfSecs) {
                Loaded::ToolSection ts;
                ts.mesh = b.name; ts.group = grp; ts.material = gs.material; ts.matId = gs.matId;
                ts.triStart = gs.triStart; ts.triCount = gs.triCount; ts.skipped = gs.skipped;
                ts.ref = std::move(gs.ref);
                L.toolSections.push_back(std::move(ts));
            }
        }
        // Emissive mesh → register a Mesh area light (§ mesh area lights). When the
        // bound material carries an `emit` spectrum, the triangles just appended form
        // one area light: emission-on-hit already works via m.isLight/m.emit, and this
        // adds the emitter so NEE / forward emission sample the mesh. An optional
        // `power`/`lumens` on the mesh block rescales the SPD to a target flux over the
        // mesh's total area; to keep emission-on-hit consistent (and not disturb the
        // material if it is shared with a non-emissive or differently-scaled mesh), the
        // scaled case clones the material, rebinds this range's triangles to the clone,
        // and registers the emitter against the clone. Only the single-material OBJ/FBX
        // path is handled (glTF meshes that import their own materials are not auto-lit).
        if (id >= 0 && id < (int)L.scene.mats.size() && L.scene.mats[id].isLight &&
            L.scene.tris.size() > triStart) {
            size_t triEnd = L.scene.tris.size();
            // Orient a CLOSED emissive mesh outward. Emission is one-sided (radiates
            // along each triangle's geometric normal / front face only), so an
            // inward-wound imported shell — e.g. torus.obj, all faces wound toward the
            // interior — would emit into its own hollow and look black from outside.
            // Detect closure via the signed volume about the centroid: for a closed
            // shell |V| = enclosed volume and sign follows the winding (negative =
            // inward); for a planar/open sheet V≈0. If V is negative AND large enough to
            // be a real enclosed volume (thresholded against area^1.5 so open meshes are
            // never touched), reverse every triangle's winding so its front face — and
            // thus its emission — points OUTWARD. This runs before emitter registration
            // so both the per-Tri geometric normals used by emission-on-hit and the
            // addMeshLight sampler normals come out consistent.
            // `emit_orient auto|keep|flip` (0.338.0). The volume test below cannot tell a
            // lampshade INTERIOR from a torus wound the wrong way -- both are closed shells
            // whose faces point inward -- and it used to decide silently, which rendered any
            // emissive enclosure black with no diagnostic (known-issues). No cleverer
            // heuristic exists: the difference is authorial intent, so this is an opt-out.
            //   auto (default)  the volume test, exactly as before -- but it now SAYS so
            //   keep            never reorient: the authored winding IS the emission side
            //   flip            always reverse (an inward-wound OPEN sheet, which the
            //                   volume test cannot detect at all)
            std::string eoStr = strOf(b, "emit_orient", "auto");
            for (char& c : eoStr) c = (char)std::tolower((unsigned char)c);
            if (eoStr != "auto" && eoStr != "keep" && eoStr != "flip") {
                fail("mesh " + (b.name.empty() ? std::string("(unnamed)") : "'" + b.name + "'") +
                     ": emit_orient must be `auto`, `keep` or `flip` (got '" + eoStr + "')");
                return false;
            }
            if (eoStr != "keep") {
                size_t n = triEnd - triStart;
                Vec3 cen{0, 0, 0};
                for (size_t t = triStart; t < triEnd; ++t) {
                    const Tri& tr = L.scene.tris[t];
                    cen = cen + tr.v0 + tr.v1 + tr.v2;
                }
                cen = cen / (3.0 * (double)n);
                // The volume the faces enclose as they EMIT: each face turned to its vertex
                // normals' side, as a mesh light's emission is (Scene::addMeshLight) -- by the
                // winding alone, a shell wound inward with outward normals reads as inward.
                double vol = 0.0, area2 = 0.0;
                for (size_t t = triStart; t < triEnd; ++t) {
                    const Tri& tr = L.scene.tris[t];
                    Vec3 a = tr.v0 - cen, bb = tr.v1 - cen, cc = tr.v2 - cen;
                    const Vec3 fc = cross(tr.v1 - tr.v0, tr.v2 - tr.v0);
                    const Vec3 fn = faceNormalToward(tr.v0, tr.v1, tr.v2, tr.n0 + tr.n1 + tr.n2);
                    vol += dot(a, cross(bb, cc)) * (dot(fc, fn) < 0.0 ? -1.0 : 1.0);
                    area2 += length(fc);
                }
                vol /= 6.0;
                double area = 0.5 * area2;
                const bool autoFlip = (vol < -1e-6 * std::pow(area, 1.5));
                if (eoStr == "flip" || autoFlip) {
                    for (size_t t = triStart; t < triEnd; ++t) {
                        Tri& tr = L.scene.tris[t];
                        // A deforming triangle's keys (corners, then normals, at each key) turn
                        // with it, so its winding and its normals agree at every time.
                        if (tr.vkeys >= 0)
                            for (int k = 0; k < tr.vkeyCount; ++k) {
                                Vec3* key = &L.scene.vertexKeys[(size_t)tr.vkeys + (size_t)k * 6];
                                std::swap(key[1], key[2]);
                                std::swap(key[4], key[5]);
                                for (int c = 3; c < 6; ++c) key[c] = key[c] * -1.0;
                            }
                        std::swap(tr.v1, tr.v2);
                        std::swap(tr.uv1, tr.uv2);
                        std::swap(tr.n1, tr.n2);
                        // Supplied per-vertex SHADING normals followed the old winding, so
                        // they have to be reversed too — finalize() only substitutes gn for
                        // normals that are absent (zero-length), it never re-derives supplied
                        // ones, and leaving them inward would fight the new geometric normal.
                        tr.n0 = tr.n0 * -1.0;
                        tr.n1 = tr.n1 * -1.0;
                        tr.n2 = tr.n2 * -1.0;
                        tr.finalize();
                    }
                    // Never silent again: an enclosure the author meant to glow INWARD is
                    // told how to say so, at the moment the decision is taken.
                    if (autoFlip && eoStr == "auto")
                        std::fprintf(stderr, "[ftsl] mesh %s: emissive shell wound inward "
                                             "(signed volume %.4g over %.4g m^2) -- reversing it so the emission "
                                             "points OUTWARD. If this is an enclosure meant to glow inward "
                                             "(a furnace, a cove, a lampshade), add `emit_orient keep`.\n",
                                     b.name.empty() ? "(unnamed)" : ("'" + b.name + "'").c_str(), vol, area);
                    else if (eoStr == "flip")
                        std::fprintf(stderr, "[ftsl] mesh %s: emit_orient flip -- winding reversed.\n",
                                     b.name.empty() ? "(unnamed)" : ("'" + b.name + "'").c_str());
                }
            }
            addMeshEmitter(b, L, triStart, triEnd, id, /*own*/false,
                           /*light=*/!L.scene.mats[id].glowOnly);
        }
        // Record the loaded mesh's world AABB for object-name fog bounds. This is no
        // longer the *shape* of such a bound — `bounds { object "..." }` solid-voxelizes
        // the mesh and carves the silhouette (see the Mesh branch of addMedium) — it is
        // the TRACKING bound: delta/ratio tracking still clips to a box, and this is it.
        if (!b.name.empty() && L.scene.tris.size() > triStart) {
            Aabb box; bool first = true;
            for (size_t t = triStart; t < L.scene.tris.size(); ++t) {
                const Tri& tr = L.scene.tris[t];
                for (const Vec3& v : {tr.v0, tr.v1, tr.v2}) {
                    if (first) { box.lo = v; box.hi = v; first = false; } else box.expand(v);
                }
            }
            meshAabbByName_[b.name] = box;
        }
        return true;
    }

    // ---- mesh_asset (shared instanced geometry) ----
    // `mesh_asset "name" { file "asset.obj|gltf|glb"  material <m>  [import_materials no]
    //  [skip_material <substr>[,…]]  [uv use_mesh]  [usemtl use_names] }` loads a mesh ONCE into its own local
    //  (authored) space as a BLAS (Scene::blasList). It bakes NO world transform and
    //  emits NO triangles into Scene::tris — placement is done by `mesh_instance`,
    //  which references the asset by name. Multiple instances share this one BLAS,
    //  so N copies cost N affines rather than N triangle sets.
    bool addMeshAsset(const Block& b, Loaded& L) {
        if (b.name.empty()) { fail("mesh_asset needs a name: mesh_asset \"name\" { ... }"); return false; }
        if (blasIndex_.count(b.name)) { fail("duplicate mesh_asset name '" + b.name + "'"); return false; }
        std::string file = strOf(b, "file");
        if (file.empty()) { fail("mesh_asset '" + b.name + "' needs a file"); return false; }
        int id = matFieldId(b, L, "mesh_asset"); if (id < 0) return false;

        bool loadUV = (strOf(b, "uv") == "use_mesh");
        bool useNames = (strOf(b, "usemtl") == "use_names");
        MtlResolver resolver = [this, &L](const std::string& nm) -> int {
            return lookupMaterial(nm, L);   // resolves a free `a` to albedo_default
        };
        // Load into local space (identity transform) at the END of Scene::tris, then
        // move those triangles out into a private BLAS. The unit scale is NOT folded in
        // here — it is applied per-instance so one asset can serve differently-scaled
        // placements.
        Affine xf = Affine::identity();
        size_t start = L.scene.tris.size();
        std::string ext;
        if (size_t dot = file.find_last_of('.'); dot != std::string::npos) {
            ext = file.substr(dot);
            for (char& c : ext) c = (char)std::tolower((unsigned char)c);
        }
        std::string imErr;                                // see the mesh block
        const int importMetal = importMetalOf(b, ext, file, imErr);
        if (importMetal == -2) { fail("mesh_asset: " + imErr); return false; }
        if (ext == ".gltf" || ext == ".glb") {
            bool importMats = (strOf(b, "import_materials") != "no");
            std::string gerr;
            std::vector<std::string> skipMats = wordListOf(b, "skip_material");  // see the mesh block
            {
                detail::AssetTimer _at;
                if (loadGltf(L.scene, file.c_str(), id, xf, importMats, gerr, skipMats, nullptr,
                             importMetal, frameCache) == 0
                    && !gerr.empty()) {
                    fail("mesh_asset: " + gerr); return false;
                }
            }
        } else if (ext == ".fbx") {
            std::string ferr;
            {
                detail::AssetTimer _at;
                // FBX imports its materials by default, like the OBJ (.mtl) and glTF
                // paths; `import_materials no` opts out of all three.
                if (loadFbx(L.scene, file.c_str(), id, xf, loadUV, ferr,
                            strOf(b, "import_materials") != "no") == 0 && !ferr.empty()) {
                    fail("mesh_asset: " + ferr); return false;
                }
            }
        } else if (ext == ".ply" || ext == ".stl") {
            double creaseAngleDeg = -1.0;                 // see the mesh block
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            std::string merr;
            {
                detail::AssetTimer _at;
                const std::string* mb = assetBytes(file);
                int n = 0;
                if (ext == ".ply")
                    n = mb ? loadPlyBytes(L.scene, *mb, file.c_str(), id, xf, loadUV, merr,
                                          UvProjection::None, 1, creaseAngleDeg)
                           : loadPly(L.scene, file.c_str(), id, xf, loadUV, merr,
                                     UvProjection::None, 1, creaseAngleDeg);
                else
                    n = mb ? loadStlBytes(L.scene, *mb, file.c_str(), id, xf, merr,
                                          UvProjection::None, 1, creaseAngleDeg)
                           : loadStl(L.scene, file.c_str(), id, xf, merr,
                                     UvProjection::None, 1, creaseAngleDeg);
                if (n == 0) { fail("mesh_asset: " + (merr.empty() ? "no triangles loaded" : merr)); return false; }
            }
        } else if (ext == ".ftmesh") {
            double creaseAngleDeg = -1.0;                 // see the mesh block
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            std::string merr;
            {
                detail::AssetTimer _at;
                const std::string* mb = assetBytes(file);
                int n = mb ? loadFtmeshBytes(L.scene, *mb, file.c_str(), id, xf, loadUV,
                                             merr, UvProjection::None, 1, creaseAngleDeg)
                           : loadFtmesh(L.scene, file.c_str(), id, xf, loadUV, merr,
                                        UvProjection::None, 1, creaseAngleDeg);
                if (n == 0 && !merr.empty()) { fail("mesh_asset: " + merr); return false; }
            }
        } else {
            double creaseAngleDeg = -1.0;
            if (const Stmt* sm = find(b, "smooth")) creaseAngleDeg = smoothAngleOf(*sm);
            {
                detail::AssetTimer _at;
                const MtlResolver* res = useNames ? &resolver : nullptr;
                // OBJ now imports its companion .mtl by default, the same way the
                // glTF path imports its materials; `import_materials no` opts out of both.
                const bool objImportMats = (strOf(b, "import_materials") != "no");
                int n = 0;
                if (const std::string* mb = assetBytes(file))
                    n = loadObjBytes(L.scene, *mb, file.c_str(), id, xf, loadUV, res,
                                     UvProjection::None, 1, creaseAngleDeg, objImportMats);
                else
                    n = loadObj(L.scene, file.c_str(), id, xf, loadUV, res,
                                UvProjection::None, 1, creaseAngleDeg, objImportMats);
                // Same guard as the `mesh` block above — the empty-blas check below
                // would catch this, but only after losing which FILE was at fault
                // (a mesh_asset may name several).
                if (n == 0) {
                    std::string why = assetBytes(file)
                                          ? std::string("parsed as OBJ but held no faces — is it "
                                                        "really the format its extension claims?")
                                          : assetbytes::describeOpenFailure(file);
                    fail("mesh_asset '" + b.name + "': " + file + ": " + why);
                    return false;
                }
            }
        }
        Blas blas;
        blas.tris.assign(L.scene.tris.begin() + start, L.scene.tris.end());
        L.scene.tris.resize(start);
        if (blas.tris.empty()) { fail("mesh_asset '" + b.name + "' loaded no triangles"); return false; }
        // Built by Scene::build with the rest: nothing reads its tree or bounds before.
        int blasId = (int)L.scene.blasList.size();
        L.scene.blasList.push_back(std::move(blas));
        blasIndex_[b.name] = blasId;
        // Named mesh group backed by the shared BLAS (for -check-watertight).
        MeshGroup g; g.name = b.name; g.blasId = blasId; g.matId = id;
        L.scene.meshGroups.push_back(std::move(g));
        return true;
    }

    // ---- mesh_instance (place a shared mesh_asset) ----
    // `mesh_instance { of "asset-name"  [translate ..] [rotate ..] [scale ..]
    //  [material <m>] }` places a `mesh_asset` into the world via an affine (composed
    //  with the enclosing group's transform, then the scene's unit scale). `material`
    //  overrides the asset's own per-triangle materials for this placement; without it
    //  the asset's materials (glTF-imported or the asset's fallback) are used.
    bool addMeshInstance(const Block& b, Loaded& L, const Affine& parentXf = Affine::identity()) {
        std::string of = strOf(b, "of");
        if (of.empty()) { fail("mesh_instance needs `of \"asset-name\"`"); return false; }
        auto it = blasIndex_.find(of);
        if (it == blasIndex_.end()) { fail("mesh_instance: unknown mesh_asset '" + of + "'"); return false; }
        MeshXform mx;
        vec3Of(b, "translate", mx.translate);
        vec3Of(b, "rotate", mx.rotDeg);
        const Stmt* sc = find(b, "scale");
        if (sc) {
            if (!scaleOf(*sc, mx.scale)) return false;
        }
        // world = (parent group) ∘ (instance local); then fold in the unit scale so the
        // placement lands in metres (mirrors addMesh's transform construction).
        Affine xf = parentXf.compose(mx.toAffine());
        for (double& e : xf.m) e *= L_;
        xf.t = xf.t * L_;

        int matOverride = -1;
        if (find(b, "material")) {
            matOverride = matFieldId(b, L, "instance", /*optional=*/true);
            if (matOverride < 0 && !err.empty()) return false;
        }

        MeshInstance inst;
        inst.blasId = it->second;
        inst.setToWorld(xf);            // also derives toLocal + the O3 curvature scale
        inst.matOverride = matOverride;
        L.scene.instances.push_back(inst);
        return true;
    }

    // ---- per-object render mode (`mode D` / `mode J`, 0.386.0) ----
    // `mode` on an object, group, fur, material or medium block. Only the two modes of the
    // bidirectional family can be given per object: they share one renderer (mode J is mode D
    // plus its merges), so a frame can switch between them path by path and stay one unbiased
    // estimator. -1 = no `mode` here.
    bool routeOf(const Block& b, int& route) {
        route = -1;
        if (!find(b, "mode")) return true;
        std::string v = strOf(b, "mode");
        std::string u = v;
        for (char& c : u) c = (char)std::toupper((unsigned char)c);
        if (u == "D")      route = ROUTE_D;
        else if (u == "J") route = ROUTE_J;
        else {
            fail("`mode " + v + "` on a " + b.type + " block: only D and J can be given per object "
                 "(they are one renderer -- J is D plus its merges -- so a frame can mix them path "
                 "by path; see FTSL.md, Per-object render modes)");
            return false;
        }
        return true;
    }
    // Where the primitive pools stood before an object was added, so its own primitives can be
    // found afterwards whatever kind it turned out to be (a mesh file can hold many materials).
    struct PrimMark { size_t tris, spheres, implicits, curves, curveSegs, instances, emitters; };
    static PrimMark primMark(const Loaded& L) {
        return {L.scene.tris.size(), L.scene.spheres.size(), L.scene.implicits.size(),
                L.scene.curves.size(), L.scene.curveSegs.size(), L.scene.instances.size(),
                L.scene.emitters.size()};
    }
    // (material, route) -> the routed copy. A copy is a whole Material, so every renderer reads
    // it exactly as it reads the original; only `route` differs.
    std::map<std::pair<int, int>, int> routeClone_;
    std::vector<char> routeIsClone_;   // by material id: made by routedMat for an object or group
    // The moving group being built, as its children see it (not moving outside one): its exact
    // world transform at any fraction of the motion interval -- every ancestor's authored keys
    // interpolated as written and composed -- the times where that may kink (every authored
    // key's, and the instant), how fast it can turn (degrees per unit of the interval, summed
    // over the chain: refinement splits finer than that, so no whole turn hides between keys),
    // and whether it can scale or shear a child unevenly.
    struct MotionChain {
        std::function<Affine(double)> at;
        std::vector<double> breaks;
        double turnRate = 0.0;
        bool uneven = false;
        bool moving() const { return (bool)at; }
    };
    MotionChain motionChain_;
    int patFrame_ = -1;   // the pattern frame the group being built gives its children, or -1
    bool sphereAsMesh_ = false;   // the moving group being built scales its children unevenly
    // Named objects that move: built in a moving group, or deforming through the shutter, each
    // with why. What finds an object by name -- fur `on` and `bald`, a medium's
    // `bounds { object }` -- reads where it sits at the instant, so it refuses one of these
    // rather than stay behind while it moves (movingRefused).
    std::map<std::string, const char*> movingNames_;
    bool movingRefused(const std::string& name, const char* who) {
        const auto it = movingNames_.find(name);
        if (it == movingNames_.end()) return false;
        fail(std::string(who) + " \"" + name + "\": " + it->second + ", and " + who +
             " cannot follow a moving object yet (TODO.md MESH-VERTEX-KEYS)");
        return true;
    }
    // The material an object (or group, or a tagged material's mix) tagged `route` should shade
    // with: a copy of `id` routed `route`, or `id` itself where a more specific tag got there
    // first. A copy an object's own tag made is kept when its group's tag comes through (`id` is
    // then a clone), while a tag in the material's own block -- the default for every object
    // using it -- gives way to an object's or group's (`ownYields`). An object tagged the same
    // as its material's default still gets a copy, which renders identically: it is what tells
    // an enclosing group's tag that the object chose. propagateMaterialRoutes passes false:
    // there the tagged mix is the less specific of the two.
    int routedMat(int id, int route, Loaded& L, bool ownYields = true) {
        if (id < 0 || id >= (int)L.scene.mats.size()) return id;
        if (L.scene.mats[(size_t)id].route >= 0) {
            const bool clone = (size_t)id < routeIsClone_.size() && routeIsClone_[(size_t)id];
            if (clone || !ownYields) return id;
        }
        // A light's material is copied as any other: its emitter, registered on the original,
        // is found from the copy through Material::routeBase by the hit's primitive (Scene::emitterForHit).
        const auto key = std::make_pair(id, route);
        auto it = routeClone_.find(key);
        if (it != routeClone_.end()) return it->second;
        Material c = L.scene.mats[(size_t)id];
        c.route = route;
        c.routeBase = L.scene.mats[(size_t)id].solidId(id);   // one solid with its original
        c.routeTo[0] = c.routeTo[1] = -1;                      // a copy is no tagged instance's original
        // A MIX resolves to one of its children before anything shades it, and the walks store
        // the CHILD on the vertex (bdpt.h Vertex::mat, the device's resolved matId), so the
        // route has to live on the children too: they get routed copies of their own. (A
        // layered coat is synthesised later, in build(), as a copy of this material, so it
        // inherits the route there.)
        for (int& ch : c.mixChildren) ch = routedMat(ch, route, L, ownYields);
        const int nid = (int)L.scene.mats.size();
        L.scene.mats.push_back(std::move(c));
        L.scene.mats[(size_t)id].routeTo[route] = nid;   // for a tagged instance (MeshInstance::route)
        routeClone_[key] = nid;
        routeIsClone_.resize(L.scene.mats.size(), 0);
        routeIsClone_[(size_t)nid] = 1;
        return nid;
    }
    // A material tagged in its OWN block passes its route to the children it resolves to, for
    // the reason routedMat gives. Run once, after every object, before build().
    void propagateMaterialRoutes(Loaded& L) {
        const size_t n = L.scene.mats.size();
        for (size_t i = 0; i < n; ++i) {
            const int r = L.scene.mats[i].route;
            if (r < 0 || L.scene.mats[i].mixChildren.empty()) continue;
            std::vector<int> ch = L.scene.mats[i].mixChildren;   // routedMat may grow `mats`
            for (int& c : ch) c = routedMat(c, r, L, /*ownYields=*/false);
            L.scene.mats[i].mixChildren = ch;
        }
    }
    // The distinct materials of an instanced asset's triangles, found once an asset.
    std::map<int, std::vector<int>> blasMats_;
    const std::vector<int>& blasMaterials(int blasId, Loaded& L) {
        auto it = blasMats_.find(blasId);
        if (it != blasMats_.end()) return it->second;
        std::set<int> ms;
        for (const Tri& t : L.scene.blasList[(size_t)blasId].tris) ms.insert(t.matId);
        return blasMats_[blasId] = std::vector<int>(ms.begin(), ms.end());
    }
    void applyRoute(const PrimMark& mk, int route, Loaded& L) {
        Scene& S = L.scene;
        for (size_t i = mk.tris; i < S.tris.size(); ++i)           S.tris[i].matId = routedMat(S.tris[i].matId, route, L);
        for (size_t i = mk.spheres; i < S.spheres.size(); ++i)     S.spheres[i].matId = routedMat(S.spheres[i].matId, route, L);
        for (size_t i = mk.implicits; i < S.implicits.size(); ++i) S.implicits[i].matId = routedMat(S.implicits[i].matId, route, L);
        for (size_t i = mk.curves; i < S.curves.size(); ++i)       S.curves[i].matId = routedMat(S.curves[i].matId, route, L);
        for (size_t i = mk.curveSegs; i < S.curveSegs.size(); ++i) S.curveSegs[i].matId = routedMat(S.curveSegs[i].matId, route, L);
        for (size_t i = mk.instances; i < S.instances.size(); ++i) {
            MeshInstance& in = S.instances[i];
            if (in.matOverride >= 0) { in.matOverride = routedMat(in.matOverride, route, L); continue; }
            // An instance without a material override shares its asset's triangles, and their
            // materials, with every other instance of the asset: this placement's hits take the
            // routed copies instead (MeshInstance::route, Material::routeTo, recorded by routedMat).
            // A tag the instance's own block set wins over its group's.
            if (in.route >= 0 || in.blasId < 0 || in.blasId >= (int)S.blasList.size()) continue;
            in.route = route;
            for (int m : blasMaterials(in.blasId, L)) routedMat(m, route, L);
        }
    }
    // Add one light and retag its surface for its own `mode`, as routed does an object's: a surface
    // light (area, sphere, cylinder) takes one; a spot, collimated, sun or sky has no surface a camera
    // path can meet, and a `mode` on it is an error.
    template <class F>
    bool routedLight(const Block& b, Loaded& L, F&& add) {
        int route = -1;
        if (!routeOf(b, route)) return false;
        const PrimMark mk = primMark(L);
        if (!routed(b, L, std::forward<F>(add))) return false;
        if (route >= 0 && L.scene.tris.size() == mk.tris && L.scene.spheres.size() == mk.spheres &&
            L.scene.instances.size() == mk.instances) {
            const std::string kind = !b.subtype.empty() ? b.subtype : strOf(b, "kind", b.type);
            fail("`mode` on a `" + kind + "` light, which has no surface: no camera path meets it, so "
                 "it routes nothing; tag the objects it lights");
            return false;
        }
        return true;
    }
    // Add one object (or group, or fur) and retag what it added. Mode keys on a group reach its
    // children through this too: they are added inside `add`, then retagged here unless a
    // child's own `mode` already did it.
    template <class F>
    bool routed(const Block& b, Loaded& L, F&& add) {
        int route = -1;
        if (!routeOf(b, route)) return false;
        const PrimMark mk = primMark(L);
        if (!add()) return false;
        if (route >= 0) applyRoute(mk, route, L);
        return true;
    }

    // ---- group (transform hierarchy) ----
    // A `group { translate .. rotate .. scale .. <child prims / nested groups> }`
    // node. The group's own transform composes with its parent's (parent applied
    // last: world = parentXf ∘ localXf), and every child primitive is baked into
    // world space with that composed transform — so at render time the scene is
    // still a flat list of world-space prims (no scene graph, no per-instance
    // cost). Nested groups recurse; a light anywhere in the tree sets haveLight.
    // See known-issues.md for the deferred true-instancing (shared-geometry) path.
    bool addGroup(const Block& b, Loaded& L, const Affine& parentXf, bool& haveLight) {
        // A `motion { key { <transform> } key { ... } }` block gives the group's transform at keys
        // spread evenly over the scene's motion_interval (ROADMAP 11). Each child is built at the
        // frame's instant, as a static group's would be, and then the group's moving children
        // get one shared set of keys (moveChildren).
        std::vector<XfParams> ownKeys;
        if (const Stmt* mo = find(b, "motion"); mo && mo->val.block) {
            for (const char* k : {"translate", "rotate", "scale", "shear"})
                if (find(b, k)) {
                    fail(std::string("group: `") + k + "` beside a `motion` block -- the transform "
                         "goes in each `key`");
                    return false;
                }
            for (const auto& ks : mo->val.block->stmts) {
                if (ks.key != "key" || !ks.val.block) {
                    fail("group `motion`: only `key { ... }` blocks belong in it");
                    return false;
                }
                ks.used = true;
                ownKeys.push_back(xfParamsOf(*ks.val.block));
            }
            if (ownKeys.size() < 2) { fail("group `motion`: give at least two `key` blocks"); return false; }
        } else if (mo) {
            fail("group: `motion` takes a block of `key { ... }` blocks");
            return false;
        }
        const bool moving = !ownKeys.empty() || motionChain_.moving();
        if (moving && !(L.scene.motionB > L.scene.motionA)) {
            fail("a `motion` block needs the scene's `motion_interval a b` (scene { ... })");
            return false;
        }
        const double u0 = L.scene.motionU(0.0);   // the frame's instant
        const Affine ownStatic = ownKeys.empty() ? xfOf(xfParamsOf(b)) : Affine{};
        const Affine world = parentXf.compose(ownKeys.empty() ? ownStatic : xfOf(xfParamsAt(ownKeys, u0)));
        // What this group's children see: its exact motion, composed onto the parent's.
        MotionChain chain;
        if (moving) {
            const MotionChain parent = motionChain_;
            chain.at = [parent, parentXf, ownKeys, ownStatic](double u) {
                const Affine P = parent.moving() ? parent.at(u) : parentXf;
                return P.compose(ownKeys.empty() ? ownStatic : xfOf(xfParamsAt(ownKeys, u)));
            };
            chain.breaks = {0.0, 1.0, u0};
            chain.breaks.insert(chain.breaks.end(), parent.breaks.begin(), parent.breaks.end());
            for (size_t k = 1; k + 1 < ownKeys.size(); ++k)
                chain.breaks.push_back((double)k / (double)(ownKeys.size() - 1));
            std::sort(chain.breaks.begin(), chain.breaks.end());
            chain.breaks.erase(std::unique(chain.breaks.begin(), chain.breaks.end()), chain.breaks.end());
            chain.turnRate = parent.turnRate;
            // Uneven if any key scales or shears unevenly, or a static ancestor does: turning
            // inside an uneven scale is no similarity either.
            bool parentUneven = false;
            parentXf.uniformScale(parentUneven);
            chain.uneven = parent.uneven || parentUneven;
            for (size_t k = 0; k + 1 < ownKeys.size(); ++k) {
                const Vec3 d = ownKeys[k + 1].rot - ownKeys[k].rot;
                chain.turnRate = std::max(chain.turnRate, parent.turnRate +
                    (std::fabs(d.x) + std::fabs(d.y) + std::fabs(d.z)) * (double)(ownKeys.size() - 1));
            }
            for (const XfParams& p : ownKeys)
                if (p.scl.x != p.scl.y || p.scl.y != p.scl.z || p.shr.x != 0.0 || p.shr.y != 0.0 ||
                    p.shr.z != 0.0)
                    chain.uneven = true;
        }
        struct Restore { MotionChain& slot; MotionChain saved;
                         ~Restore() { slot = std::move(saved); } } restore{motionChain_, motionChain_};
        motionChain_ = chain;
        // `pattern_space object` reads its children's patterns in this group's own space (authored
        // units, at the frame's instant); `world`, the default, in world space. Inherited.
        struct FrameRestore { int& slot; int saved; ~FrameRestore() { slot = saved; } }
            restoreFrame{patFrame_, patFrame_};
        if (const Stmt* ps = find(b, "pattern_space")) {
            const std::string v = ps->val.words.empty() ? std::string() : ps->val.words[0];
            if (v == "object") {
                Affine toWorld = world;   // the group's space -> world metres (P)
                for (double& m : toWorld.m) m *= L_;
                toWorld.t = toWorld.t * L_;
                if (std::fabs(toWorld.det()) < 1e-30) {
                    fail("group: `pattern_space object` on a group whose transform is singular");
                    return false;
                }
                patFrame_ = (int)L.scene.patFrames.size();
                L.scene.patFrames.push_back(Scene::PatFrame{toWorld.inverse(), toWorld});
            } else if (v == "world") {
                patFrame_ = -1;
            } else {
                fail("group: `pattern_space` takes object or world");
                return false;
            }
        }
        // A sphere this group's motion could scale unevenly is built as a mesh, as an uneven
        // static scale builds it (addSphere): an analytic sphere cannot become an ellipsoid.
        struct FlagRestore { bool& slot; bool saved; ~FlagRestore() { slot = saved; } }
            restoreMesh{sphereAsMesh_, sphereAsMesh_};
        sphereAsMesh_ = moving && chain.uneven;
        // The primitives this group's own children add, to move together once all are built.
        std::vector<std::pair<PrimMark, PrimMark>> movers;
        const auto child = [&](const Block& cb, auto&& add) {
            const PrimMark mk = primMark(L);
            if (!routed(cb, L, add)) return false;
            if (patFrame_ >= 0) {
                for (size_t i = mk.tris; i < L.scene.tris.size(); ++i) L.scene.tris[i].patFrame = patFrame_;
                for (size_t i = mk.spheres; i < L.scene.spheres.size(); ++i) L.scene.spheres[i].patFrame = patFrame_;
                for (size_t i = mk.emitters; i < L.scene.emitters.size(); ++i) L.scene.emitters[i].patFrame = patFrame_;
                for (size_t i = mk.implicits; i < L.scene.implicits.size(); ++i) L.scene.implicits[i].patFrame = patFrame_;
                for (size_t i = mk.curveSegs; i < L.scene.curveSegs.size(); ++i) L.scene.curveSegs[i].patFrame = patFrame_;
                for (size_t i = mk.instances; i < L.scene.instances.size(); ++i) L.scene.instances[i].patFrame = patFrame_;
            }
            if (!moving) return true;
            if (!cb.name.empty()) movingNames_.insert({cb.name, "it is in a moving group"});
            movers.push_back({mk, primMark(L)});
            return true;
        };
        for (const auto& s : b.stmts) {
            const Block* cb = s.val.block.get();
            if (!cb || s.key == "motion") continue;
            s.used = true;   // a child block: dispatched below, or rejected by name
            if      (s.key == "sphere")   { if (!child(*cb, [&] { return addSphere(*cb, L, world); })) return false; }
            else if (s.key == "quad")     { if (!child(*cb, [&] { return addQuad(*cb, L, world); })) return false; }
            else if (s.key == "triangle") { if (!child(*cb, [&] { return addTriangle(*cb, L, world); })) return false; }
            else if (s.key == "mesh")     { if (!child(*cb, [&] { return addMesh(*cb, L, world); })) return false; }
            else if (s.key == "mesh_instance") { if (!child(*cb, [&] { return addMeshInstance(*cb, L, world); })) return false; }
            else if (s.key == "isosurface") { if (!child(*cb, [&] { return addIsosurface(*cb, L, world); })) return false; }
            else if (s.key == "curve")    { if (!child(*cb, [&] { return addCurve(*cb, L, world); })) return false; }
            else if (s.key == "light") {
                const PrimMark lm = primMark(L);
                if (!routedLight(*cb, L, [&] {
                        return addLight(*cb, L, (cb->type == "light" ? std::string() : cb->type), world); }))
                    return false;
                if (patFrame_ >= 0) {   // its panel and its emission pattern read the group's space
                    for (size_t i = lm.tris; i < L.scene.tris.size(); ++i) L.scene.tris[i].patFrame = patFrame_;
                    for (size_t i = lm.emitters; i < L.scene.emitters.size(); ++i) L.scene.emitters[i].patFrame = patFrame_;
                }
                if (moving) movers.push_back({lm, primMark(L)});   // its panel and its light move
                haveLight = true;
            }
            else if (s.key == "group")    { if (!routed(*cb, L, [&] { return addGroup(*cb, L, world, haveLight); })) return false; }
            else { fail("unknown block '" + s.key + "' inside group (allowed: sphere, quad, triangle, mesh, mesh_instance, isosurface, curve, light, group)"); return false; }
        }
        return !moving || moveChildren(movers, chain, world, L);
    }

    // Say once per kind that something in a moving group stays where it is at the instant.
    std::set<std::string> stillWarned_;
    void stillWarning(const std::string& what) {
        if (!stillWarned_.insert(what).second) return;
        std::fprintf(stderr, "[ftsl] warning: %s in a moving group stays where it is at the frame's "
                             "instant -- it cannot move yet (TODO.md MOTION-LIGHT-RIGID)\n", what.c_str());
    }

    // How far blending two neighbouring keys may stray from the exact motion between them, as a
    // fraction of the diagonal of the moving children's bounding box: blending two keys 5 degrees
    // of turn apart strays 1e-3 of the radius about the pivot.
    static constexpr double kMotionTol = 1e-3;
    // The most a stretch between two keys may turn before refinement starts, so that no whole
    // turn hides between two keys whose blend matches the midpoint (0 and 720 degrees do).
    static constexpr double kMotionSplitDeg = 90.0;
    // The most keys a group's motion gets: every moving primitive's bounds visit each key, so
    // this bounds the BVH build's cost. Past it the worst stretches are split first, and the
    // loader says so.
    static constexpr size_t kMotionMaxKeys = 1025;

    // Give the primitives the group's own children added (`movers`) the group's keys: each the
    // transform, in metres, from the instant (`instant`, which built them) to the group at that
    // time. Keys go at every time the motion may kink (`chain.breaks`, the instant among them),
    // then between them wherever blending two neighbours strays from the exact motion by more
    // than kMotionTol of the movers' size, measured on the corners of their bounding box. Kinds
    // that cannot move yet stay at the instant, with a warning.
    bool moveChildren(const std::vector<std::pair<PrimMark, PrimMark>>& movers,
                      const MotionChain& chain, const Affine& instant, Loaded& L) {
        Scene& S = L.scene;
        // [first, end) ranges to move, of triangles, spheres, isosurfaces, curve segments and
        // instances.
        std::vector<std::pair<size_t, size_t>> tris, sphs, imps, segs, insts;
        std::vector<Aabb> blasBox;   // instanced assets' local boxes, as needed
        Aabb box;
        // A child that adds lights moves only if they all can: no sky or sun (they are not
        // anywhere), and -- known once the keys are made, below -- keys each of them can follow.
        // (An aimed panel moves: its face and lean turn with it, Scene::aimCosNow and kin.)
        std::vector<std::pair<PrimMark, PrimMark>> lit;   // children with lights, not yet moved
        for (const auto& [a, z] : movers) {
            if (z.emitters > a.emitters) {
                bool can = true;
                for (size_t i = a.emitters; i < z.emitters; ++i) {
                    const Emitter& e = S.emitters[i];
                    if (e.shape == EmitterShape::Env || e.shape == EmitterShape::Sun) {
                        stillWarning("a sun or sky light"); can = false;
                    }
                }
                if (can) lit.push_back({a, z});
                continue;
            }
            if (z.tris > a.tris) tris.push_back({a.tris, z.tris});
            if (z.spheres > a.spheres) sphs.push_back({a.spheres, z.spheres});
            if (z.implicits > a.implicits) imps.push_back({a.implicits, z.implicits});
            if (z.curveSegs > a.curveSegs) segs.push_back({a.curveSegs, z.curveSegs});
            if (z.instances > a.instances) insts.push_back({a.instances, z.instances});
            for (size_t i = a.tris; i < z.tris; ++i) {
                box.expand(S.tris[i].v0); box.expand(S.tris[i].v1); box.expand(S.tris[i].v2);
            }
            for (size_t i = a.spheres; i < z.spheres; ++i) {
                const Sphere& s = S.spheres[i];
                box.expand(s.c - Vec3{s.r, s.r, s.r}); box.expand(s.c + Vec3{s.r, s.r, s.r});
            }
            for (size_t i = a.implicits; i < z.implicits; ++i) box.expand(S.implicits[i].bounds);
            for (size_t i = a.curveSegs; i < z.curveSegs; ++i) box.expand(curveSegBounds(S.curveSegs[i]));
            for (size_t i = a.instances; i < z.instances; ++i) {
                const MeshInstance& inst = S.instances[i];
                if (blasBox.size() < S.blasList.size()) blasBox.resize(S.blasList.size());
                Aabb& lb = blasBox[(size_t)inst.blasId];   // the asset's local box, made once
                if (!(lb.lo.x <= lb.hi.x))
                    for (const Tri& t : S.blasList[(size_t)inst.blasId].tris) {
                        lb.expand(t.v0); lb.expand(t.v1); lb.expand(t.v2);
                    }
                for (int c = 0; c < 8; ++c)
                    box.expand(inst.toWorld.apply(Vec3{(c & 1) ? lb.hi.x : lb.lo.x, (c & 2) ? lb.hi.y : lb.lo.y,
                                                       (c & 4) ? lb.hi.z : lb.lo.z}));
            }
        }
        for (const auto& [a, z] : lit) {   // their extent shapes the keys like any other mover's
            for (size_t i = a.tris; i < z.tris; ++i) {
                box.expand(S.tris[i].v0); box.expand(S.tris[i].v1); box.expand(S.tris[i].v2);
            }
            for (size_t i = a.spheres; i < z.spheres; ++i) {
                const Sphere& s = S.spheres[i];
                box.expand(s.c - Vec3{s.r, s.r, s.r}); box.expand(s.c + Vec3{s.r, s.r, s.r});
            }
        }
        // A light's probes: its origin and a cross of three arms about it, its own size long, so
        // the keys follow its turn as well as its place -- a spot on the pivot turns its beam,
        // which a probe at its origin alone never sees. A light of no size (a spot, a point) gets
        // arms half the group's other extent, or one authored unit when the group has none.
        const bool sized = box.hi.x >= box.lo.x && length(box.hi - box.lo) > 0.0;
        const double armOf0 = sized ? 0.5 * length(box.hi - box.lo) : L_;
        for (const auto& [a, z] : lit)
            for (size_t i = a.emitters; i < z.emitters; ++i) {
                const Emitter& em = S.emitters[i];
                double arm = std::max({em.radius, length(em.u), length(em.v)});
                if (!(arm > 0.0)) arm = armOf0;
                box.expand(em.origin);
                for (int ax = 0; ax < 3; ++ax) {
                    Vec3 d{0, 0, 0};
                    (&d.x)[ax] = arm;
                    box.expand(em.origin + d); box.expand(em.origin - d);
                }
            }
        if (tris.empty() && sphs.empty() && imps.empty() && segs.empty() && insts.empty() && lit.empty())
            return true;
        if (std::fabs(instant.det()) < 1e-30) {
            fail("a moving group's transform is singular (zero scale) at the frame's instant, so "
                 "its children cannot be built there: keep the scale off zero at time 0");
            return false;
        }
        const Affine inv = instant.inverse();
        const double lenUnit = L_;
        // The keys are authored lengths; the vertices they move are metres (P), so the move's
        // translation is too. Its linear part, a ratio, is the same in either.
        const auto D = [&](double u) { Affine d = chain.at(u).compose(inv); d.t = d.t * lenUnit; return d; };
        Vec3 probe[8];
        for (int c = 0; c < 8; ++c)
            probe[c] = Vec3{(c & 1) ? box.hi.x : box.lo.x, (c & 2) ? box.hi.y : box.lo.y,
                            (c & 4) ? box.hi.z : box.lo.z};
        const double tol = kMotionTol * std::max(length(box.hi - box.lo), 1e-9);
        const auto drift = [&](const Affine& exact, const Affine& blend) {
            double e = 0.0;
            for (const Vec3& p : probe) e = std::max(e, length(exact.apply(p) - blend.apply(p)));
            return e;
        };
        // Every break, each stretch first cut so it turns no more than kMotionSplitDeg -- within
        // the key budget: a spin too fast for it gets its cuts in proportion to each stretch.
        bool capped = false;
        std::vector<double> want(chain.breaks.size() - 1);
        double total = 0.0;
        for (size_t i = 0; i + 1 < chain.breaks.size(); ++i) {
            const double turn = chain.turnRate * (chain.breaks[i + 1] - chain.breaks[i]);
            want[i] = std::max(1.0, std::ceil(std::min(turn / kMotionSplitDeg, 1e9)));
            total += want[i];
        }
        const double budget = (double)(kMotionMaxKeys - 1);
        if (total > budget) capped = true;
        std::vector<double> kt;
        for (size_t i = 0; i + 1 < chain.breaks.size(); ++i) {
            const double a = chain.breaks[i], z = chain.breaks[i + 1];
            const int n = (int)std::max(1.0, total > budget ? std::floor(want[i] * budget / total)
                                                            : want[i]);
            for (int k = 0; k < n; ++k) kt.push_back(a + (z - a) * k / n);
        }
        kt.push_back(chain.breaks.back());
        std::vector<Affine> kw;
        for (double u : kt) kw.push_back(D(u));
        // Then bisect, a round at a time, every stretch whose blend strays -- the worst first when
        // the keys run out, so the budget goes where the motion needs it. A stretch that passed
        // keeps its two keys, so it passes again: only the halves of a split are tested anew.
        std::vector<char> open(kt.size() - 1, 1);
        for (int round = 0; round < 24; ++round) {
            struct Cut { size_t at; double e, u; Affine w; };
            std::vector<Cut> cuts;
            for (size_t i = 0; i + 1 < kt.size(); ++i) {
                if (!open[i]) continue;
                const double m = 0.5 * (kt[i] + kt[i + 1]);
                const Affine wm = D(m);
                const double e = drift(wm, kw[i].lerp(kw[i + 1], 0.5));
                if (e > tol) cuts.push_back({i, e, m, wm});
                else open[i] = 0;
            }
            if (cuts.empty()) break;
            const size_t room = kMotionMaxKeys > kt.size() ? kMotionMaxKeys - kt.size() : 0;
            if (cuts.size() > room) {
                capped = true;
                std::sort(cuts.begin(), cuts.end(), [](const Cut& x, const Cut& y) { return x.e > y.e; });
                cuts.resize(room);
                std::sort(cuts.begin(), cuts.end(), [](const Cut& x, const Cut& y) { return x.at < y.at; });
            }
            if (cuts.empty()) break;
            std::vector<double> nt;
            std::vector<Affine> nw;
            std::vector<char> no;
            size_t c = 0;
            for (size_t i = 0; i < kt.size(); ++i) {
                nt.push_back(kt[i]); nw.push_back(kw[i]);
                if (i + 1 == kt.size()) break;
                if (c < cuts.size() && cuts[c].at == i) {
                    nt.push_back(cuts[c].u); nw.push_back(cuts[c].w); ++c;
                    no.push_back(1); no.push_back(1);          // both halves are tested next round
                } else {
                    no.push_back(open[i]);                     // a stretch the cap left uncut stays open
                }
            }
            kt.swap(nt); kw.swap(nw); open.swap(no);
        }
        if (capped)
            std::fprintf(stderr, "[ftsl] warning: a group's motion needs more than %zu keys to follow "
                                 "closely; it is blended more coarsely than %.1g of its size\n",
                         kMotionMaxKeys, kMotionTol);
        // What the keys do to a light's lengths and angles (MotionKeys::shape): rigid keys keep
        // them all; similarities (one uniform scale each, MᵀM = s²I) keep every angle and scale
        // every length alike, so a light's samplers run at the instant and its areas and lengths
        // are carried (Scene::lightAreaScale, lightSpherePointNow); any other affine keeps a flat
        // light flat, its area carried point by point, but no sphere, tube, cone or aim.
        int shape = kMotionRigid;
        for (const Affine& w : kw) {
            double mtm[9];   // MᵀM
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    double d = 0.0;
                    for (int k = 0; k < 3; ++k) d += w.m[k * 3 + r] * w.m[k * 3 + c];
                    mtm[r * 3 + c] = d;
                }
            const double s2 = (mtm[0] + mtm[4] + mtm[8]) / 3.0;
            bool unit = true, similar = true;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    const double id = (r == c) ? 1.0 : 0.0;
                    if (std::fabs(mtm[r * 3 + c] - id) > 1e-9) unit = false;
                    if (std::fabs(mtm[r * 3 + c] - id * s2) > 1e-9 * std::max(1.0, s2)) similar = false;
                }
            if (!unit) shape = std::max(shape, similar ? (int)kMotionSimilar : (int)kMotionAffine);
        }
        // A child's lights move if every one of them can under these keys: any light under rigid
        // keys or similarities (a sun or sky never, above), and under any other affine a flat
        // light only -- a panel that does not aim or fire a beam, or an emissive mesh, which a
        // sphere or tube light such keys stretch is built as (addLight, sphereAsMesh_). A child
        // that cannot stays at the instant, its surfaces with it.
        auto lightCan = [&](const Emitter& e) {
            if (shape != kMotionAffine) return true;
            return (e.shape == EmitterShape::Quad && !e.normalTilted && !e.collimated) ||
                   e.shape == EmitterShape::Mesh;
        };
        std::vector<char> litMoves(lit.size(), 1);
        bool anyLitMoves = false;
        for (size_t k = 0; k < lit.size(); ++k) {
            for (size_t i = lit[k].first.emitters; i < lit[k].second.emitters; ++i)
                if (!lightCan(S.emitters[i])) litMoves[k] = 0;
            anyLitMoves = anyLitMoves || litMoves[k];
            if (!litMoves[k] && stillWarned_.insert("a light stretched").second)
                std::fprintf(stderr, "[ftsl] warning: a spot, beam or aimed light in a moving group whose keys "
                                     "stretch it unevenly stays where it is at the frame's instant, with its "
                                     "surface -- under such keys a panel, a ball, a tube and an emissive mesh "
                                     "move (TODO.md MOTION-LIGHT-RIGID)\n");
        }
        // Nothing takes the keys (every mover a light they would stretch): no set, so a scene where
        // nothing moves is not one with motion.
        if (tris.empty() && sphs.empty() && imps.empty() && segs.empty() && insts.empty() && !anyLitMoves)
            return true;
        const int set = (int)S.motionSets.size();
        S.motionSets.push_back(MotionKeys{(int)kt.size(), (int)S.motionXf.size(), shape});
        for (size_t k = 0; k < kt.size(); ++k) {
            if (!sphs.empty()) {
                bool nonUniform = false;
                kw[k].uniformScale(nonUniform);
                if (nonUniform) {   // addGroup builds such a sphere as a mesh (sphereAsMesh_)
                    fail("internal: an analytic sphere in a group whose motion scales it unevenly");
                    return false;
                }
            }
            S.motionXf.push_back(kw[k]);
            S.motionT.push_back(kt[k]);
        }
        for (const auto& [a, z] : tris) for (size_t i = a; i < z; ++i) S.tris[i].motion = set;
        for (const auto& [a, z] : sphs) for (size_t i = a; i < z; ++i) S.spheres[i].motion = set;
        for (const auto& [a, z] : imps) for (size_t i = a; i < z; ++i) S.implicits[i].motion = set;
        for (const auto& [a, z] : segs) for (size_t i = a; i < z; ++i) S.curveSegs[i].motion = set;
        for (const auto& [a, z] : insts) for (size_t i = a; i < z; ++i) S.instances[i].motion = set;
        for (size_t k = 0; k < lit.size(); ++k) {
            if (!litMoves[k]) continue;
            const auto& [a, z] = lit[k];
            for (size_t i = a.tris; i < z.tris; ++i) S.tris[i].motion = set;
            for (size_t i = a.spheres; i < z.spheres; ++i) S.spheres[i].motion = set;
            for (size_t i = a.implicits; i < z.implicits; ++i) S.implicits[i].motion = set;
            for (size_t i = a.curveSegs; i < z.curveSegs; ++i) S.curveSegs[i].motion = set;
            for (size_t i = a.instances; i < z.instances; ++i) S.instances[i].motion = set;
            for (size_t i = a.emitters; i < z.emitters; ++i) S.emitters[i].motion = set;
        }
        return true;
    }

    // A group's (or a motion key's) own transform as written: translate, rotate (degrees about
    // x, y, z), scale and shear.
    struct XfParams { Vec3 tr{0, 0, 0}, rot{0, 0, 0}, scl{1, 1, 1}, shr{0, 0, 0}; };
    XfParams xfParamsOf(const Block& b) {
        XfParams p;
        vec3Of(b, "translate", p.tr);
        vec3Of(b, "rotate", p.rot);
        const Stmt* sc = find(b, "scale");
        if (sc) {
            if (!scaleOf(*sc, p.scl)) return p;   // refused: build() fails on it
        }
        vec3Of(b, "shear", p.shr);
        return p;
    }
    // Evenly spread keys' parameters at the fraction u of the motion interval, each interpolated
    // linearly between the two keys bracketing it.
    static XfParams xfParamsAt(const std::vector<XfParams>& keys, double u) {
        int i; double f;
        motionBracket((int)keys.size(), u, i, f);
        const XfParams& a = keys[(size_t)i];
        const XfParams& c = keys[(size_t)i + 1];
        XfParams p;
        p.tr  = a.tr  + (c.tr  - a.tr)  * f;
        p.rot = a.rot + (c.rot - a.rot) * f;
        p.scl = a.scl + (c.scl - a.scl) * f;
        p.shr = a.shr + (c.shr - a.shr) * f;
        return p;
    }
    // The transform the parameters make: world = TRS ∘ Shear.
    //
    // `shear a b c` (all optional, default 0) is a unit-diagonal upper-triangular
    // shear applied in the group's LOCAL frame (innermost, before scale/rotate):
    //   x' = x + a*y + b*z    y' = y + c*z    z' = z
    // so a shears X along Y, b shears X along Z, c shears Y along Z. It composes
    // as world = parent ∘ TRS ∘ Shear. Analytic spheres reject any shear (they
    // would become ellipsoids, see addSphere); meshes/quads/triangles take it.
    static Affine xfOf(const XfParams& p) {
        Affine localXf = affineFromTRS(p.tr, p.rot, p.scl);
        if (p.shr.x != 0.0 || p.shr.y != 0.0 || p.shr.z != 0.0) {
            Affine sh;                 // identity, then fill the strict-upper triangle
            sh.m[1] = p.shr.x;         // x += a*y
            sh.m[2] = p.shr.y;         // x += b*z
            sh.m[5] = p.shr.z;         // y += c*z
            localXf = localXf.compose(sh);   // apply shear first, then scale/rotate
        }
        return localXf;
    }

    // ---- isosurface / metaballs / (smooth) CSG ----
    // An `isosurface { material <m>  <one field element> }` builds an Implicit whose
    // field is a flat postfix expression (see implicit.h). A field element is either
    // a LEAF analytic SDF (sphere/box/torus/cylinder/plane) or a COMBINATOR
    // (union/intersect/difference and their smooth_* variants, plus `blob` = smooth
    // union) whose nested children are themselves field elements. Each element may
    // carry translate/rotate/scale that composes down the tree (a mini scene graph),
    // and smooth combinators take a blend radius `k` (authored length) that fillets
    // the seam — this is what makes metaballs merge and gives rounded booleans.

    // Compose the authored-space transform for a field block: parentXf ∘ TRS(this).
    Affine fieldXf(const Block& b, const Affine& parentXf) {
        Vec3 tr{0, 0, 0}, rot{0, 0, 0}; double sc = 1.0;
        vec3Of(b, "translate", tr); vec3Of(b, "rotate", rot);
        const Stmt* scs = find(b, "scale");
        if (scs && !scs->val.words.empty()) sc = num(*scs, 0);
        return parentXf.compose(affineFromTRS(tr, rot, Vec3{sc, sc, sc}));
    }

    // Build one analytic-SDF leaf. `authoredXf` is the leaf's local->world transform
    // in authored units; the global unit scale L_ folds in here (world = L_·authored),
    // and the leaf's uniform scale becomes the field's distance multiplier. Params
    // (radius, half-extents, ...) stay in authored units and are rescaled at eval.
    bool addFieldLeaf(FieldOp op, const Block& b, const Affine& authoredXf,
                      std::vector<FieldNode>& out, bool ellipsoid = false) {
        // Fold the authored center into the transform, then rebase to metres. An
        // ellipsoid is a unit sphere with a non-uniform LEAF pre-scale (its radii)
        // baked into the local->world map.
        Vec3 center{0, 0, 0}; vec3Of(b, "center", center);
        Vec3 preScale{1, 1, 1};
        if (ellipsoid) vec3Of(b, "radius", preScale);   // rx, ry, rz
        Affine A = authoredXf.compose(affineFromTRS(center, Vec3{0, 0, 0}, preScale));
        Affine L2W;
        for (int k = 0; k < 9; ++k) L2W.m[k] = L_ * A.m[k];
        L2W.t = A.t * L_;
        // Conservative world-distance factor: the SMALLEST per-axis scale of the
        // local->world map (its columns are R*S, so column norms == the axis scales,
        // exactly, since we only build translate/rotate/scale — no shear). Multiplying
        // the local SDF by this underestimates true world distance, which keeps the
        // field a valid Lipschitz-1 SDF under NON-UNIFORM scale too (sphere->ellipsoid,
        // squashed box/torus/cone, ...): sphere-tracing just takes shorter steps along
        // the stretched axis, and gradient normals stay correct via the chain rule.
        double sx = std::sqrt(L2W.m[0]*L2W.m[0] + L2W.m[3]*L2W.m[3] + L2W.m[6]*L2W.m[6]);
        double sy = std::sqrt(L2W.m[1]*L2W.m[1] + L2W.m[4]*L2W.m[4] + L2W.m[7]*L2W.m[7]);
        double sz = std::sqrt(L2W.m[2]*L2W.m[2] + L2W.m[5]*L2W.m[5] + L2W.m[8]*L2W.m[8]);
        double s  = std::fmin(sx, std::fmin(sy, sz));
        FieldNode nd; nd.op = op; nd.scale = s; nd.inv = L2W.inverse();
        switch (op) {
            case FieldOp::Sphere:
                nd.p[0] = ellipsoid ? 1.0 : dblOf(b, "radius", 1.0);   // radii live in the transform
                break;
            case FieldOp::Box: {
                Vec3 size{1, 1, 1}; vec3Of(b, "size", size);
                nd.p[0] = size.x * 0.5; nd.p[1] = size.y * 0.5; nd.p[2] = size.z * 0.5;
                nd.p[3] = dblOf(b, "round", 0.0);           // corner rounding radius (0 = sharp)
                break;
            }
            case FieldOp::Torus:
                nd.p[0] = dblOf(b, "major", 1.0);
                nd.p[1] = dblOf(b, "minor", 0.25);
                break;
            case FieldOp::Cylinder:
                nd.p[0] = dblOf(b, "radius", 0.5);
                nd.p[1] = dblOf(b, "height", 1.0) * 0.5;    // half-height (axis = local y)
                break;
            case FieldOp::Cone: {
                // `radius`/`radius2` = bottom/top radii; a pure cone omits radius2 (top=0).
                nd.p[0] = dblOf(b, "radius",  0.5);         // bottom radius (y = -h)
                nd.p[1] = dblOf(b, "radius2", 0.0);         // top radius    (y = +h)
                nd.p[2] = dblOf(b, "height", 1.0) * 0.5;    // half-height (axis = local y)
                break;
            }
            case FieldOp::Plane: {
                Vec3 n{0, 1, 0}; vec3Of(b, "normal", n);
                double ln = length(n); if (ln > 0) n = n / ln;
                nd.p[0] = n.x; nd.p[1] = n.y; nd.p[2] = n.z;
                nd.p[3] = dblOf(b, "offset", 0.0);
                break;
            }
            default: break;
        }
        out.push_back(nd);
        return true;
    }

    // Build an arbitrary-expression leaf: `function { expr "f(x,y,z)" }`. The infix
    // formula (variables x y z, plus r = |p|) is compiled by the SAME shunting-yard
    // used for procedural patterns, and its postfix program is appended to the
    // isosurface's shared exprNodes pool; the FieldNode records the (offset, count)
    // slice. Unlike an analytic leaf the value is NOT a distance, so `scale` stays 1
    // (no world-distance rescale) and the isosurface must supply a container box +
    // Lipschitz bound (see addIsosurface). `authoredXf` maps the leaf-local frame the
    // expression is written in to world (metre rebase folded in).
    bool addFunctionLeaf(const Block& b, const Affine& authoredXf,
                         std::vector<FieldNode>& out, std::vector<PatNode>& exprPool) {
        const Stmt* es = find(b, "expr");
        if (!es || es->val.words.empty()) { fail("function leaf needs `expr \"f(x,y,z)\"`"); return false; }
        std::string expr;
        for (size_t k = 0; k < es->val.words.size(); ++k) { if (k) expr += " "; expr += es->val.words[k]; }
        std::vector<PatNode> prog; std::string perr;
        // `&tableScope_` (but NOT texScope_): the field evaluators are handed the scene's
        // grid:/scatter: tables, so a `function` leaf can BE a measured volume or height
        // field — `expr "grid:terrain(x, z) - y"`. There is no shading context here, so
        // `tex:` (which needs u,v from a hit) stays unavailable and fails to compile.
        if (!compilePatternExpr(expr, prog, perr, /*allowProgress=*/false, nullptr, &tableScope_,
                                /*allowA=*/false, PatVarMode::Surface, nullptr, &timeScope_)) {
            fail("function expr: " + perr); return false;
        }
        // CSE the compiled program: field formulas are the sphere-trace's inner loop
        // (every march step + shadow ray runs this program), and machine-generated
        // exprs repeat whole subtrees. Bit-identical by construction (see pattern.h).
        //
        // Here rather than in optimizePatterns because the program is about to be
        // APPENDED to a shared node pool that holds one leaf after another; the pass
        // needs a single-rooted program, which this is and the pool is not.
        //
        // Handing over the tables is what lets a `grid:`-sampling field be optimized at
        // all — `grid:terrain(x, z)` repeated across a min/max CSG tree is exactly the
        // case worth collapsing. The headers carry their `ndim` from the data pass (an
        // `sdf`'s is reserved at registration), which is all the arity model needs; the
        // sdf SAMPLES are still zero this early, but that only makes the pass's probe
        // comparison weaker, never wrong — both sides read the same zeros.
        {
            const PatTables tabs = loadedRef_ ? loadedRef_->scene.patTables() : PatTables{};
            patternOptimizeCSE(prog, &tabs);
        }
        Affine L2W;
        for (int k = 0; k < 9; ++k) L2W.m[k] = L_ * authoredXf.m[k];
        L2W.t = authoredXf.t * L_;
        FieldNode nd; nd.op = FieldOp::Expr;
        nd.inv   = L2W.inverse();
        nd.scale = 1.0;
        nd.exprOff = (int)exprPool.size();
        nd.exprN   = (int)prog.size();
        for (const auto& pn : prog) exprPool.push_back(pn);
        out.push_back(nd);
        return true;
    }

    // Recursively emit a field element's postfix nodes. `parentXf` is the composed
    // authored transform of the enclosing element(s).
    bool buildFieldStmt(const Stmt& st, const Affine& parentXf, std::vector<FieldNode>& out,
                        std::vector<PatNode>& exprPool) {
        const Block* b = st.val.block.get();
        if (!b) { fail("field element '" + st.key + "' needs a { } block"); return false; }
        const std::string& k = st.key;
        // Leaves — the element's own translate/rotate/scale wrap the primitive.
        Affine xf = fieldXf(*b, parentXf);
        if (k == "function")  return addFunctionLeaf(*b, xf, out, exprPool);
        if (k == "sphere")    return addFieldLeaf(FieldOp::Sphere,   *b, xf, out);
        if (k == "ellipsoid") return addFieldLeaf(FieldOp::Sphere,   *b, xf, out, /*ellipsoid=*/true);
        if (k == "box")       return addFieldLeaf(FieldOp::Box,      *b, xf, out);
        if (k == "torus")     return addFieldLeaf(FieldOp::Torus,    *b, xf, out);
        if (k == "cylinder")  return addFieldLeaf(FieldOp::Cylinder, *b, xf, out);
        if (k == "cone")      return addFieldLeaf(FieldOp::Cone,     *b, xf, out);
        if (k == "plane")     return addFieldLeaf(FieldOp::Plane,    *b, xf, out);
        // Combinators — fold N children pairwise in postfix order.
        FieldOp op; bool smooth = false;
        if      (k == "union")             op = FieldOp::Union;
        else if (k == "intersect" || k == "intersection") op = FieldOp::Intersect;
        else if (k == "difference" || k == "subtract")    op = FieldOp::Difference;
        else if (k == "smooth_union")      { op = FieldOp::SmoothUnion;      smooth = true; }
        else if (k == "smooth_intersect" || k == "smooth_intersection") { op = FieldOp::SmoothIntersect; smooth = true; }
        else if (k == "smooth_difference" || k == "smooth_subtract")    { op = FieldOp::SmoothDifference; smooth = true; }
        else if (k == "blob")              { op = FieldOp::SmoothUnion;      smooth = true; }
        else { fail("unknown field element '" + k + "' in isosurface (leaves: sphere/"
                    "ellipsoid/box/torus/cylinder/cone/plane; combinators: union/intersect/"
                    "difference, smooth_union/smooth_intersect/smooth_difference, blob)"); return false; }
        double kBlend = 0.0;
        const Stmt* kk = find(*b, "k");
        if (kk && !kk->val.words.empty()) kBlend = num(*kk, 0) * L_;   // authored -> metres
        (void)smooth;
        int nChild = 0;
        for (const auto& cs : b->stmts) {
            if (!cs.val.block) continue;              // transform-only / k stmts carry no block
            cs.used = true;   // a nested field element, validated by name on recursion
            if (!buildFieldStmt(cs, xf, out, exprPool)) return false;
            if (++nChild >= 2) { FieldNode c; c.op = op; c.p[0] = kBlend; out.push_back(c); }
        }
        if (nChild < 1) { fail("'" + k + "' needs at least one child primitive"); return false; }
        return true;
    }

    bool addIsosurface(const Block& b, Loaded& L, const Affine& parentXf = Affine::identity()) {
        int id = matFieldId(b, L, "isosurface"); if (id < 0) return false;
        // The enclosing group's transform (identity at top level) composes OUTSIDE the
        // isosurface's own translate/rotate/scale, so a settled `group { translate ..
        // rotate .. <isosurface> }` rest pose bakes into the field's local->world map.
        Affine rootXf = fieldXf(b, parentXf);
        std::vector<FieldNode> nodes;
        std::vector<PatNode> exprPool;
        int nRoot = 0;
        for (const auto& cs : b.stmts) {
            if (!cs.val.block) continue;              // skip material/translate/rotate/scale
            // The container box is read below (only the `function { }` branch requires
            // one, but it is always meaningful), not treated as a field element here.
            if (cs.key == "contained_by") { cs.used = true; continue; }
            cs.used = true;   // a field element, validated by name in buildFieldStmt
            if (!buildFieldStmt(cs, rootXf, nodes, exprPool)) return false;
            ++nRoot;
        }
        if (nRoot != 1) {
            fail("isosurface must contain exactly one root field element (a leaf or a "
                 "CSG combinator); wrap multiple shapes in a union { ... }");
            return false;
        }
        Implicit im;
        im.nodes = std::move(nodes);
        im.exprNodes = std::move(exprPool);
        im.matId = id;
        if (fieldHasExpr(im.nodes)) {
            // An arbitrary expression field has no analytic bound and its value is not
            // a signed distance, so the user must supply a container box (marched only
            // inside it) and we need a Lipschitz bound to size safe march steps.
            const Stmt* cb = find(b, "contained_by");
            if (!cb || !cb->val.block) {
                fail("an isosurface using function { } needs a `contained_by { min <x y z>  max <x y z> }` box");
                return false;
            }
            const Block& cbb = *cb->val.block;
            // Container shape. `contained_by { sphere { center x y z  radius r } }`
            // clips the ray along a smooth curved boundary (an unbounded surface's
            // unavoidable cut then reads as a rounded edge, not hard box facets);
            // otherwise a `min`/`max` axis-aligned box.
            Aabb box;
            const Stmt* sph = find(cbb, "sphere");
            if (sph && sph->val.block) {
                const Block& sb = *sph->val.block;
                Vec3 ctr{0, 0, 0}; vec3Of(sb, "center", ctr);
                double rad = dblOf(sb, "radius", 1.0);
                // World center; radius scaled by the leaf transform (exact for uniform
                // scale, a conservative bounding sphere under rotation/shear).
                Vec3 cw = rootXf.apply(ctr) * L_;
                double rx = length(rootXf.apply(ctr + Vec3{rad, 0, 0}) * L_ - cw);
                double ry = length(rootXf.apply(ctr + Vec3{0, rad, 0}) * L_ - cw);
                double rz = length(rootXf.apply(ctr + Vec3{0, 0, rad}) * L_ - cw);
                double rw = std::fmax(rx, std::fmax(ry, rz));
                im.container    = Container::Sphere;
                im.sphereCenter = cw;
                im.sphereRadius = rw;
                box.lo = cw - Vec3{rw, rw, rw};
                box.hi = cw + Vec3{rw, rw, rw};
            } else {
                Vec3 mn{-1,-1,-1}, mx{1,1,1};
                vec3Of(cbb, "min", mn);
                vec3Of(cbb, "max", mx);
                // Transform all 8 authored corners into world (metre-rebased), take the AABB.
                bool first = true;
                for (int c = 0; c < 8; ++c) {
                    Vec3 corner{(c&1)?mx.x:mn.x, (c&2)?mx.y:mn.y, (c&4)?mx.z:mn.z};
                    Vec3 w = rootXf.apply(corner) * L_;
                    if (first) { box.lo = w; box.hi = w; first = false; } else box.expand(w);
                }
                im.container = Container::Box;
                // That AABB is right for the BVH but WRONG to clip the ray to whenever
                // rootXf rotates the box: the AABB of a tilted box pokes outside the
                // authored container, and `max_gradient` only bounds the field INSIDE
                // it. Marching the excess makes the first |f|/max_gradient step
                // arbitrarily long and the sphere-trace steps straight over the object
                // (see the Container comment in implicit.h). So when the map is not a
                // positive-diagonal (axis-preserving) one, keep the box oriented and
                // clip in its own frame; the marched region is then a rigid motion of
                // the authored one, where the authored bound provably still holds.
                Affine boxL2W;
                for (int k = 0; k < 9; ++k) boxL2W.m[k] = L_ * rootXf.m[k];
                boxL2W.t = rootXf.t * L_;
                bool axisAligned = true;
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) {
                        double v = boxL2W.m[i * 3 + j];
                        if (i == j) { if (v <= 0.0) axisAligned = false; }
                        else if (v != 0.0) axisAligned = false;
                    }
                im.boxOriented = !axisAligned;
                im.boxInv      = boxL2W.inverse();
                im.boxLo = mn; im.boxHi = mx;
            }
            im.bounds = box;
            // Cap policy: a container-clipped solid is sealed with a face of the
            // isosurface material by default; `open` (or `open on`) omits those caps,
            // leaving the surface's cut edge / a see-through opening. `open off`
            // forces the default. Only affects surfaces that reach the container.
            const Stmt* openS = find(b, "open");
            std::string openV = strOf(b, "open", "");
            bool isOpen = (openS != nullptr) &&
                          !(openV == "off" || openV == "false" || openV == "no" || openV == "0");
            im.capped = !isOpen;
            double mg = dblOf(b, "max_gradient", 0.0);
            // The Lipschitz probe must see the SAME field the marcher will: a
            // `grid:`-sampling formula evaluated without the tables reads 0 everywhere,
            // whose estimated slope is 0 — an unusably tiny bound. The data pass runs
            // before geometry, so the tables are already loaded here.
            const PatTables tabs = L.scene.patTables();
            // Probe the region the marcher will actually walk. For an oriented box that
            // is the box itself, not its (larger, steeper) world AABB — see the note on
            // estimateFieldLipschitz. Sphere containers already bound their own region.
            Affine boxL2W;
            for (int k = 0; k < 9; ++k) boxL2W.m[k] = L_ * rootXf.m[k];
            boxL2W.t = rootXf.t * L_;
            im.lipProbe = box;
            im.lipProbeOriented = im.boxOriented;
            if (im.boxOriented) { im.lipProbe.lo = im.boxLo; im.lipProbe.hi = im.boxHi; im.lipProbeXf = boxL2W; }
            // Kept with the primitive, so a frame whose `t` the field reads estimates it again
            // (Scene::refreshTimeProducts) exactly as here.
            im.lipEstimated = !(mg > 0.0);
            im.lipschitz = (mg > 0.0) ? mg : im.estimateLipschitz(&tabs);
            double acc = dblOf(b, "accuracy", 0.0);
            // Step floor also sizes off the true container — the OBB's own world
            // diagonal, not its AABB's — so a rotated piece keeps exactly the march
            // resolution it had before a rest pose was baked onto it.
            double stepDiag = im.boxOriented ? length(boxL2W.applyDir(im.boxHi - im.boxLo))
                                             : length(box.hi - box.lo);
            im.minStep = (acc > 0.0) ? acc * L_ : implicitMinStepForDiag(stepDiag);
        } else {
            im.lipschitz = 1.0;                       // SDF leaves + smin/CSG stay unit-Lipschitz
            im.bounds = implicitBounds(im.nodes);
            im.minStep = implicitMinStep(im.bounds);
        }
        // Ray-march strategy (default `adaptive`). `sample` = fixed-step POV-Ray-style
        // marching, for fields whose Lipschitz bound can't be trusted; the fixed world
        // step comes from `samples <n>` (n intervals across the box diagonal), else from
        // `accuracy`, else a 256-sample default.
        std::string meth = strOf(b, "method", "adaptive");
        if (meth == "sample" || meth == "fixed") {
            im.method = MarchMethod::Sample;
            double diag = length(im.bounds.hi - im.bounds.lo);
            double ns   = dblOf(b, "samples", 0.0);
            double acc  = dblOf(b, "accuracy", 0.0);
            im.sampleStep = (ns > 0.0)  ? diag / ns
                          : (acc > 0.0) ? acc * L_
                                        : diag / 256.0;
        } else if (meth != "adaptive") {
            fail("isosurface `method` must be `adaptive` or `sample` (got '" + meth + "')");
            return false;
        }
        // Root refinement once a sign change is bracketed (default `bisect`).
        std::string ref = strOf(b, "refine", "bisect");
        if (ref == "regula_falsi" || ref == "falsi" || ref == "secant") im.refine = RootRefine::RegulaFalsi;
        else if (ref == "bisect") im.refine = RootRefine::Bisect;
        else { fail("isosurface `refine` must be `bisect` or `regula_falsi` (got '" + ref + "')"); return false; }
        // Procedural UV wrap for pattern/expression materials on this native surface:
        // `uv planar|spherical|cylindrical [axis=x|y|z]`. Exposes `u`,`v` to material
        // expressions using the SAME projection meshes use (geometry.h projectUV),
        // referenced to the primitive's world bounds. Default up/projection axis is y.
        const std::string uvMode = strOf(b, "uv");
        im.uvProj = parseUvProjection(uvMode);
        im.uvAxis = 1;
        if (const Stmt* uvs = find(b, "uv")) {
            for (size_t i = 1; i < uvs->val.words.size(); ++i) {
                std::string k, a;
                if (!splitEq(uvs->val.words[i], k, a) || k != "axis") continue;
                if (a == "x") im.uvAxis = 0; else if (a == "z") im.uvAxis = 2; else im.uvAxis = 1;
            }
        }
        im.uvBounds = im.bounds;
        im.uvBoundsSet = true;
        im.name = b.name;                         // authored name -> -export-mesh group name
        L.scene.implicits.push_back(std::move(im));
        if (!b.name.empty()) implicitByName_[b.name] = (int)L.scene.implicits.size() - 1;
        return true;
    }

    // ---- lights ----
    // Absolute light power. If a `light` block authored an absolute flux — `power
    // <watts>` (radiometric radiant flux) or `lumens <lm>` (photometric luminous
    // flux) — scale its SPD so the emitter's total emitted power
    // (emitIntegral*geomW) equals that flux, and flag the scene absolute so
    // writeFilm uses a fixed photographic exposure rather than per-image auto-
    // exposure. `geomW` is the emitter's geometric weight (area*PI for surface
    // emitters, spotOmega for a spot) so `power = emitIntegral*geomW` — the same law
    // finalizeEmitters() applies. Radiant flux uses the SPD integral directly;
    // luminous flux uses Phi_v = 683 * geomW * INT SPD(lambda)*V(lambda) dlambda with
    // cieY() as the CIE photopic V(lambda) (peak ~1). Both integrals use the same
    // midpoint/binWidth_ quadrature as EmissionSampler so the scaling is exact.
    // `power` wins if both are given. Returns the (possibly scaled) SPD.
    Spectrum absPower(const Block& b, Spectrum spd, double geomW, Loaded& L) {
        const Stmt* pw = find(b, "power");
        const Stmt* lm = find(b, "lumens");
        if (!pw && !lm) return spd;
        double rawInt = 0.0, vInt = 0.0;
        int n = (int)((LAMBDA_MAX - LAMBDA_MIN) / binWidth_);
        for (int i = 0; i < n; ++i) {
            double w = LAMBDA_MIN + (i + 0.5) * binWidth_;
            double s = std::max(0.0, spd(w)) * binWidth_;
            rawInt += s; vInt += s * cieY(w);
        }
        double k = 0.0;
        if (pw) {
            double watts = dblOf(b, "power", 0.0);
            double rawFlux = rawInt * geomW;               // watts of the unscaled SPD
            k = (rawFlux > 0.0) ? watts / rawFlux : 0.0;
        } else {
            double lumens = dblOf(b, "lumens", 0.0);
            double denom = 683.0 * geomW * vInt;           // lm per unit SPD scale
            k = (denom > 0.0) ? lumens / denom : 0.0;
        }
        L.scene.absolute = true;
        // scaledSpectrum, not a fresh `[spd,k]` closure: the shared base survives the
        // normalisation, so a hundred `lumens`-rated copies of one fixture stay provably
        // one curve and the renderer evaluates it once per wavelength (spectrum.h).
        // Same arithmetic — ScaledSpectrum::operator() IS spd(w)*k.
        return scaledSpectrum(spd, k);
    }

    // The procedural photo studio (studio.h) as the scene's env light. Shared by `light env
    // { kind studio }` and by a preview's stand-in for a scene that has no light at all
    // (Loaded::studioIfUnlit), so the two can never light a model differently.
    bool addStudioEnv(Loaded& L, int res, double rotateDeg, double intensity) {
        // 1024 x 512 by default: EnvMap looks texels up nearest, so a sharp metal reflecting a
        // softbox shows the map's grain at its edge; 0.35-degree texels keep that below a pixel.
        if (res < 16) res = 16; if (res > 8192) res = 8192;
        const int sw = res, sh = res / 2;
        std::vector<Vec3> img = studio::generate(sw, sh);
        auto map = std::make_shared<EnvMap>();
        std::string eerr;
        if (!map->buildFromRgb(img, sw, sh, rotateDeg, intensity, eerr)) {
            fail("env studio: " + eerr); return false;
        }
        L.scene.addEnvLight(std::move(map), binWidth_);
        return true;
    }

    // EVERY EMISSIVE SURFACE IS A LIGHT. A material that emits lights the scene only where an emitter
    // samples it -- light sampling, a light subpath and a photon all start on one -- so before the
    // build every emissive surface a light block did not make gets one here:
    //   an emissive mesh block: the mesh light it registered (addMeshEmitter), kept;
    //   the other triangles (quads, polygons, a mesh's further material, instanced assets): one mesh
    //     light per material, motion set and pattern frame (the frame only where the material has an
    //     emission pattern, which is all the frame changes);
    //   a sphere: a sphere light, or, under an emission pattern, a Glow (its pattern read off a hit);
    //   an isosurface or CSG solid: a Glow, sampled by the lines through its box.
    // Each primitive knows the light it is part of (Tri, Implicit::emitter, Scene::sphereEmitter; an
    // instance's MeshInstance::emitOf), and a hit carries it (Hit::emitter, Scene::emitterForHit), so a material
    // may light the scene through any number of emitters and stays one material: the light tree picks
    // among them by where they are. `glow_only on` keeps a material out (Material::glowOnly); a light
    // block's surface has its emitter already. Refused unless `glow_only`: an emissive curve or fur
    // (nothing samples a strand), the emissive child of a mix or a layered material (how much of the
    // surface it is varies), and an isosurface whose motion stretches it unevenly. False after a
    // reported failure.
    bool registerGlows(Loaded& L) {
        Scene& S = L.scene;
        const auto glows = [&](int m) {
            if (m < 0 || m >= (int)S.mats.size()) return false;
            const Material& mt = S.mats[(size_t)m];
            return mt.isLight && !mt.glowOnly && !mt.reflectsNothing;
        };
        std::map<int, std::string> names;   // by material, its authored name
        for (const auto& kv : matIndex_) names.emplace(kv.second, kv.first);
        const auto nameOf = [&](int m) {
            const auto it = names.find(S.matBase(m));
            return it != names.end() ? "material '" + it->second + "'"
                                     : std::string("material ") + std::to_string(S.matBase(m));
        };
        // Refusals first: an emissive child of a compound, an emissive strand.
        const auto compoundOk = [&](int m, const char* what) {
            if (m < 0 || m >= (int)S.mats.size()) return true;
            for (int c : S.mats[(size_t)m].mixChildren) {
                if (glows(c)) {
                    fail(nameOf(c) + " emits inside the mix or layered " + nameOf(m) + " on " + what +
                         ": no emitter can sample a share of a surface, so it would light nothing in some "
                         "modes; give it `glow_only on` to keep it a glow that lights nothing");
                    return false;
                }
                // The face a hit meets is decided by the surface's own material, before the compound
                // picks a layer (Scene::markBackFace), so a layer cannot emit from both faces.
                if (c >= 0 && c < (int)S.mats.size() && S.mats[(size_t)c].emitsBack) {
                    fail(nameOf(c) + " has emit_two_sided on, inside the mix or layered " + nameOf(m) + " on " +
                         what + ": which face a ray meets is settled before the mix picks its layer, so a layer "
                         "cannot glow on both; give the two-sided glow a surface of its own");
                    return false;
                }
            }
            return true;
        };
        for (const Tri& t : S.tris) if (!compoundOk(t.matId, "a mesh")) return false;
        for (const Sphere& sp : S.spheres) if (!compoundOk(sp.matId, "a sphere")) return false;
        for (const Implicit& im : S.implicits) if (!compoundOk(im.matId, "an isosurface")) return false;
        for (const CurveSeg& cs : S.curveSegs)
            if (glows(cs.matId) || !compoundOk(cs.matId, "a curve")) {
                fail(nameOf(cs.matId) + " emits on a curve or fur strand: no emitter samples a strand, so it "
                     "would light nothing in some modes; give it `glow_only on` to keep it a glow");
                return false;
            }
        // A surface emitting from both faces that closes a solid would throw half its light into its own
        // inside, from back faces nothing outside can see: emit_two_sided is a sheet's (watertight's
        // closed pieces over the material's triangles: the scene's, and each asset's an instance places
        // with it, once, in the asset's own frame -- its triangles of the material, or all of them
        // where an instance gives it the material).
        for (size_t m = 0; m < S.mats.size(); ++m) {
            if (!S.mats[m].emitsBack || S.mats[m].reflectsNothing) continue;   // a light block's panel is open
            std::vector<Tri> mine;
            const auto closes = [&]() {
                for (Tri& t : mine) { t.solidFace = 0; t.finalize(); }
                return !mine.empty() && watertight::markSolidFaces(mine.data(), mine.size()) > 0;
            };
            for (const Tri& t : S.tris)
                if (S.matBase(t.matId) == (int)m) mine.push_back(t);
            bool closed = closes();
            std::vector<char> ownMat(S.blasList.size(), 0), allMat(S.blasList.size(), 0);
            for (const MeshInstance& in : S.instances) {
                if (in.blasId < 0 || in.blasId >= (int)S.blasList.size()) continue;
                if (in.matOverride < 0) ownMat[(size_t)in.blasId] = 1;
                else if (S.matBase(in.matOverride) == (int)m) allMat[(size_t)in.blasId] = 1;
            }
            for (size_t bl = 0; bl < S.blasList.size() && !closed; ++bl)
                for (const bool all : {false, true}) {
                    if (closed || !(all ? allMat[bl] : ownMat[bl])) continue;
                    mine.clear();
                    for (const Tri& t : S.blasList[bl].tris)
                        if (all || S.matBase(t.matId) == (int)m) mine.push_back(t);
                    closed = closes();
                }
            if (closed) {
                fail(nameOf((int)m) + " has emit_two_sided on a surface that closes a solid: its back faces "
                     "would light only its inside; two-sided emission is for a sheet (a quad, a polygon, an "
                     "open mesh)");
                return false;
            }
        }
        // One spectrum object for a glowing material, so the camera's per-sample table of emitter
        // spectra evaluates it once however many of its emitters there are (Scene::buildSpdBases) --
        // unless it has one already (a `lumens` light's scaled base, which a wrap would hide).
        for (size_t m = 0; m < S.mats.size(); ++m) {
            double k = 1.0;
            if (glows((int)m) && !spectrumBase(S.mats[m].emit, k)) S.mats[m].emit = sharedSpectrum(S.mats[m].emit);
        }
        // What the light blocks own (any surface they made has its emitter), and the mesh blocks'
        // lights, each kept as it is, its triangles told which it is.
        std::set<int> owned;
        std::vector<char> covered(S.tris.size(), 0);   // a mesh block's light holds it
        for (size_t e = 0; e < S.emitters.size(); ++e) {
            Emitter& em = S.emitters[e];
            if (em.matId < 0) continue;
            const int base = S.matBase(em.matId);
            if (em.backFace) {                           // its surfaces name its front; its spectrum is
                if (em.shape == EmitterShape::Mesh && glows(base)) em.spdFn = S.mats[(size_t)em.matId].emit;
                continue;                                // the shared object, as the front's (below)
            }
            if (em.shape != EmitterShape::Mesh || !glows(base)) { owned.insert(base); continue; }
            for (const EmitTri& et : em.meshTris)
                if (et.tri >= 0 && S.matBase(S.tris[(size_t)et.tri].matId) == base) {
                    covered[(size_t)et.tri] = 1; S.tris[(size_t)et.tri].emitter = (int)e;
                }
            em.spdFn = S.mats[(size_t)em.matId].emit;   // the shared object (same values)
        }
        const auto wants = [&](int m) { return glows(m) && !owned.count(S.matBase(m)); };
        // The frame a material's surface reads its emission pattern in, where it has one (-1 else).
        const auto frameOf = [&](int m, int patFrame) { return S.mats[(size_t)S.matBase(m)].emitPat >= 0 ? patFrame : -1; };
        // The other triangles, by (material, motion set, pattern frame): a scene triangle by index, an
        // instance's by a world-space copy (std::deque: the copies keep their addresses as it grows).
        struct TriGroup {
            std::vector<int> tris;                                 // Scene::tris indices
            std::vector<std::pair<int, size_t>> inst;              // (instance, copy index)
            std::vector<std::pair<int, int>> placed;               // (instance, the material it shades with)
        };
        std::map<std::array<int, 3>, TriGroup> groups;
        std::deque<Tri> copies;
        std::vector<double> copyReach;
        for (size_t i = 0; i < S.tris.size(); ++i) {
            const Tri& t = S.tris[i];
            if (!covered[i] && wants(t.matId))
                groups[{S.matBase(t.matId), t.motion, frameOf(t.matId, t.patFrame)}].tris.push_back((int)i);
        }
        for (size_t ii = 0; ii < S.instances.size(); ++ii) {
            const MeshInstance& in = S.instances[ii];
            if (in.blasId < 0) continue;
            const Blas& bl = S.blasList[(size_t)in.blasId];
            // The material a placement shades an asset material `m` with.
            const auto placed = [&](int m) {
                if (in.matOverride >= 0) return in.matOverride;
                if (in.route >= 0 && m >= 0 && S.mats[(size_t)m].routeTo[in.route] >= 0)
                    return S.mats[(size_t)m].routeTo[in.route];
                return m;
            };
            // Its distinct materials first, so a placement nothing on which emits costs nothing more.
            bool any = false;
            for (int m : blasMaterials(in.blasId, L)) {
                if (!compoundOk(placed(m), "an instanced mesh")) return false;
                any = any || wants(placed(m));
            }
            if (!any) continue;
            for (const Tri& lt : bl.tris) {
                const int m = placed(lt.matId);
                if (!wants(m)) continue;
                Tri w = lt;                                        // placed in the world
                w.v0 = in.toWorld.apply(lt.v0); w.v1 = in.toWorld.apply(lt.v1); w.v2 = in.toWorld.apply(lt.v2);
                const auto nw = [&](const Vec3& n) {
                    return dot(n, n) > 0.0 ? normalize(in.toLocal.applyDirTranspose(n)) : n;
                };
                w.n0 = nw(lt.n0); w.n1 = nw(lt.n1); w.n2 = nw(lt.n2);
                w.vkeys = -1; w.matId = m;
                copies.push_back(w);
                copyReach.push_back(in.reachMul * triReach(lt.v0, lt.v1, lt.v2) + in.reachAdd);
                TriGroup& g = groups[{S.matBase(m), in.motion, frameOf(m, in.patFrame)}];
                g.inst.push_back({(int)ii, copies.size() - 1});
                if (g.placed.empty() || g.placed.back() != std::make_pair((int)ii, m)) g.placed.push_back({(int)ii, m});
            }
        }
        // The new lights go after every existing one: `made[k]` becomes emitter n0 + k.
        std::vector<Emitter> made;
        const int n0 = (int)S.emitters.size();
        for (auto& [key, g] : groups) {
            const int base = key[0], motion = key[1], patFrame = key[2];
            std::vector<Scene::MeshLightTri> list;
            for (int i : g.tris) list.push_back({&S.tris[(size_t)i], i});
            for (const auto& [ii, ci] : g.inst) list.push_back({&copies[ci], -1, copyReach[ci]});
            const size_t before = S.emitters.size();
            S.addMeshLightOf(list, S.mats[(size_t)base].emit, binWidth_, base);
            if (S.emitters.size() == before) continue;           // no triangle with any area: none to hit
            const int idx = n0 + (int)made.size();
            for (int i : g.tris) S.tris[(size_t)i].emitter = idx;
            for (const auto& [ii, m] : g.placed) {
                auto& eo = S.instances[(size_t)ii].emitOf;
                if (std::find(eo.begin(), eo.end(), std::make_pair(m, idx)) == eo.end()) eo.push_back({m, idx});
            }
            S.emitters.back().motion = motion;
            S.emitters.back().patFrame = patFrame;   // its pattern read where its hits read theirs
            made.push_back(std::move(S.emitters.back()));
            S.emitters.pop_back();
            // Both faces emitting (emit_two_sided): the back face's light after the front's.
            if (S.mats[(size_t)base].emitsBack) made.push_back(Scene::backFaceOf(made.back()));
        }
        // Spheres, then isosurfaces: each its own emitter.
        const auto boxEmitter = [&](int mid, int prim, bool sphere, const Vec3& lo, const Vec3& hi, int motion) {
            Emitter e;
            e.shape = EmitterShape::Glow; e.matId = mid;
            e.glowPrim = prim; e.glowSphere = sphere; e.glowLo = lo; e.glowHi = hi;
            const Vec3 d = hi - lo;
            e.area = d.x * d.y + d.y * d.z + d.z * d.x;      // half the box's surface (Emitter::area)
            const Spectrum& spd = S.mats[(size_t)mid].emit;
            e.spd.build(spd, binWidth_); e.spdFn = spd; e.emitIntegral = e.spd.integral;
            e.motion = motion;
            made.push_back(std::move(e));
        };
        // A solid has an inside, which a second face would light: emit_two_sided is a sheet's.
        const auto twoSidedSolid = [&](int m, const char* what) {
            if (!S.mats[(size_t)S.matBase(m)].emitsBack) return false;
            fail(nameOf(m) + " has emit_two_sided on " + what + ", which has an inside: both faces "
                 "emitting is for a sheet (a quad, a polygon, an open mesh)");
            return true;
        };
        for (const Sphere& sp : S.spheres)
            if (glows(sp.matId) && twoSidedSolid(sp.matId, "a sphere")) return false;
        for (const Implicit& im : S.implicits)
            if (glows(im.matId) && twoSidedSolid(im.matId, "an isosurface")) return false;
        for (size_t i = 0; i < S.spheres.size(); ++i) {
            Sphere& sp = S.spheres[i];
            if (!wants(sp.matId)) continue;
            const int base = S.matBase(sp.matId);
            if (S.sphereEmitter.empty()) S.sphereEmitter.assign(S.spheres.size(), -1);
            S.sphereEmitter[i] = n0 + (int)made.size();
            if (S.mats[(size_t)base].emitPat < 0) {
                const size_t before = S.emitters.size();
                S.addSphereLight(sp.c, sp.r, S.mats[(size_t)base].emit, binWidth_, base);
                S.emitters.back().motion = sp.motion;
                made.push_back(std::move(S.emitters.back()));
                S.emitters.resize(before);
            } else {
                const Vec3 rr{sp.r, sp.r, sp.r};
                boxEmitter(base, (int)i, true, sp.c - rr, sp.c + rr, sp.motion);
            }
        }
        for (size_t i = 0; i < S.implicits.size(); ++i) {
            Implicit& im = S.implicits[i];
            if (!wants(im.matId)) continue;
            if (im.motion >= 0 && S.motionSets[(size_t)im.motion].shape == kMotionAffine) {
                fail(nameOf(im.matId) + " emits on an isosurface whose motion stretches it unevenly: its "
                     "light cannot follow it; give the material `glow_only on`, or move it rigidly");
                return false;
            }
            im.emitter = n0 + (int)made.size();
            boxEmitter(S.matBase(im.matId), (int)i, false, im.bounds.lo, im.bounds.hi, im.motion);
        }
        // Say what now lights the scene that no light block made: by material, how many of each.
        if (!made.empty()) {
            std::map<std::string, std::map<std::string, int>> said;
            for (const Emitter& e : made) {
                if (e.backFace) continue;   // its front's light, the other way
                const char* kind = e.shape == EmitterShape::Mesh   ? "triangle set"
                                 : e.shape == EmitterShape::Sphere ? "sphere"
                                 : e.glowSphere                    ? "patterned sphere" : "isosurface";
                ++said[nameOf(e.matId)][kind];
            }
            std::string line;
            for (const auto& [m, kinds] : said)
                for (const auto& [k, n] : kinds)
                    line += (line.empty() ? "" : ", ") + m + ": " + std::to_string(n) + " " + k +
                            (n > 1 && k != "triangle set" ? "s" : "");
            std::fprintf(stderr, "[light] glowing surfaces lighting the scene (`glow_only on` keeps one "
                                 "from it): %s\n", line.c_str());
        }
        for (Emitter& e : made) S.emitters.push_back(std::move(e));
        return true;
    }

    // A sphere or tube light's own surface: black, emitting `spd`, reflecting nothing. Its id.
    int lightMaterial(Loaded& L, const Spectrum& spd) {
        Material lm; lm.reflect = constantSpectrum(0.0); lm.emit = spd; lm.isLight = true;
        lm.reflectsNothing = true;
        L.scene.mats.push_back(lm);
        return (int)L.scene.mats.size() - 1;
    }

    // Triangles [t0, t1) of the emissive material `id` as a mesh light (Scene::addMeshLight): the
    // block's `power` or `lumens`, if it gives one, taken over their area (absPower) into the
    // material's radiance. A material others may share (`own` false: a mesh block's) is cloned for
    // these triangles first, so its other users keep theirs; a sphere or tube light's is its own.
    // `light` false (a `glow_only` material): the radiance only, and no emitter.
    void addMeshEmitter(const Block& b, Loaded& L, size_t t0, size_t t1, int id, bool own,
                        bool light = true) {
        // Its own material's faces: a usemtl group of another material is no part of this light
        // (registerGlows gives one that emits its own).
        const int id0 = id;
        if (find(b, "power") || find(b, "lumens")) {
            double area = 0.0;   // the light's whole area: power law geomW = area * PI
            for (size_t i = t0; i < t1; ++i) {
                const Tri& tr = L.scene.tris[i];
                if (tr.matId == id0) area += 0.5 * length(cross(tr.v1 - tr.v0, tr.v2 - tr.v0));
            }
            // Both faces emitting (emit_two_sided): the power is the two faces' total.
            const double faces = L.scene.mats[(size_t)id].emitsBack ? 2.0 : 1.0;
            const Spectrum scaled = absPower(b, L.scene.mats[(size_t)id].emit, area * PI * faces, L);
            if (!own) {
                Material clone = L.scene.mats[(size_t)id];
                id = (int)L.scene.mats.size();
                L.scene.mats.push_back(std::move(clone));
                for (size_t i = t0; i < t1; ++i)
                    if (L.scene.tris[i].matId == id0) L.scene.tris[i].matId = id;
            }
            L.scene.mats[(size_t)id].emit = scaled;
        }
        if (light) {
            std::vector<Scene::MeshLightTri> list;
            for (size_t i = t0; i < t1; ++i)
                if (L.scene.tris[i].matId == id) list.push_back({&L.scene.tris[i], (int)i});
            const size_t before = L.scene.emitters.size();
            L.scene.addMeshLightOf(list, L.scene.mats[(size_t)id].emit, binWidth_, id);
            if (L.scene.mats[(size_t)id].emitsBack && L.scene.emitters.size() > before) L.scene.addBackFace();
        }
    }

    // A tube's wall, and with `caps` its end discs, as `segs`-sided triangles of material `id`
    // wound outward: `base` the base cap's centre, `axis` from it to the top's, (t, bt) the radial
    // frame and `rad` the radius, all in the frame the corners are built in, `at` placing a corner
    // in the scene. With `nrm` (`smooth`), each corner gets the frame's radial or axial normal
    // carried by it.
    template <class At, class Nrm>
    void addTubeTris(Loaded& L, int id, int segs, bool caps, const Vec3& base, const Vec3& axis,
                     const Vec3& t, const Vec3& bt, double rad, At at, Nrm nrm, bool smooth) {
        const Vec3 au = normalize(axis), top = base + axis;
        auto push = [&](const Vec3& p0, const Vec3& p1, const Vec3& p2, const Vec3& n0, const Vec3& n1,
                        const Vec3& n2) {
            Tri tr{at(p0), at(p1), at(p2), id, -1, {}};
            if (smooth) { tr.n0 = nrm(n0); tr.n1 = nrm(n1); tr.n2 = nrm(n2); }
            L.scene.tris.push_back(tr);
        };
        for (int i = 0; i < segs; ++i) {
            const double a0 = 2.0 * PI * i / segs, a1 = 2.0 * PI * (i + 1) / segs;
            const Vec3 r0 = t * std::cos(a0) + bt * std::sin(a0), r1 = t * std::cos(a1) + bt * std::sin(a1);
            const Vec3 b0 = base + r0 * rad, b1 = base + r1 * rad;
            const Vec3 p0 = b0 + axis, p1 = b1 + axis;
            push(b0, b1, p1, r0, r1, r1);
            push(b0, p1, p0, r0, r1, r0);
            if (caps) {   // the base's fan facing -axis (b1, b0, centre), the top's +axis (p0, p1, centre)
                push(b1, b0, base, au * -1.0, au * -1.0, au * -1.0);
                push(p0, p1, top, au, au, au);
            }
        }
    }

    // The words a boolean property takes.
    static bool isOnWord(const std::string& s) { return s == "on" || s == "true" || s == "yes" || s == "1"; }
    static bool isOffWord(const std::string& s) { return s == "off" || s == "false" || s == "no" || s == "0"; }
    // A boolean property `key`: on / true / yes / 1, or off / false / no / 0, or the key alone for on (as
    // `closed` and a rainbow's `secondary` take it); `out` keeps its value where the block does not set
    // it. False, after a reported failure, for any other word or value.
    bool onOffOf(const Block& b, const char* key, bool& out) {
        const Stmt* st = find(b, key);
        if (!st) return true;
        if (st->val.words.empty() && !st->val.block && !st->val.array) { out = true; return true; }
        const std::string g = strOf(b, key, "");
        if (isOnWord(g)) { out = true; return true; }
        if (isOffWord(g)) { out = false; return true; }
        fail(std::string(key) + " takes on or off (got '" + g + "')");
        return false;
    }

    // Each `light` block registers one Emitter. Multiple light blocks accumulate;
    // the forward tracer selects among them power-weighted and the backward
    // reference sums over them (see scene.h / render.h / backward.h).
    bool addLight(const Block& b, Loaded& L, std::string subtype,
                  const Affine& xf = Affine::identity()) {
        // New unified header form `NAME = light { kind <subtype>  ... }` carries the
        // light subtype in a `kind` property rather than a bareword after the KIND.
        // When no bareword subtype was parsed (empty), fall back to the property.
        // Old default point/area lights have no `kind`, so they stay empty as before.
        if (subtype.empty()) subtype = strOf(b, "kind", "");
        // A kind this loader does not know would otherwise fall through to the default panel below
        // and render as one, silently (`light point` was a 1x1 panel).
        static const char* const kKinds[] = {"", "area", "sphere", "cylinder", "spot", "collimated",
                                             "sun", "env"};
        // Both faces emitting is a flat panel's: no other kind has a back face to light.
        if (subtype != "" && subtype != "area" && find(b, "two_sided")) {
            fail("light " + subtype + ": `two_sided` is for an area light (a panel's two faces); a " + subtype +
                 " light has no back face to light");
            return false;
        }
        if (std::none_of(std::begin(kKinds), std::end(kKinds),
                         [&](const char* k) { return subtype == k; })) {
            fail("light: unknown kind '" + subtype + "' (area, sphere, cylinder, spot, collimated, sun, "
                 "env; a point light is `light spot { ... inner_angle 180  outer_angle 180 }`)");
            return false;
        }
        // A light block's emission slot is spelled `spd`, so its pattern spellings are
        // `spd pattern:p` (the pattern IS the profile) and `spd_map pattern:p` (modulate
        // the authored SPD) — the same pair a material spells `emit` / `emit_map`. Only
        // the default rectangular quad below can carry one: it is the one light subtype
        // whose emitter samples a (u,v) that provably matches the geometry it drops into
        // the scene. Note `power`/`lumens` still normalise the UNPATTERNED SPD, so a
        // pattern that averages 0.5 emits half the requested flux (see Material::emitPat).
        int spdPat = -1;
        Spectrum spd = patternedSpectrumParam(b, "spd", "spd_map", spdPat, blackbody(6500.0));
        // Everything NOT in this list falls through to the rectangular quad at the
        // bottom (`` and `area` both spell the default), which is the only subtype that
        // can honour a pattern.
        if (spdPat >= 0 && (subtype == "collimated" || subtype == "sphere" ||
                            subtype == "cylinder" || subtype == "spot" ||
                            subtype == "env" || subtype == "sun")) {
            fail("an spd pattern is only supported on the default rectangular area light — "
                 "a '" + subtype + "' light samples positions that no surface (u,v) "
                 "corresponds to, so the pattern would be silently ignored");
            return false;
        }
        // Uniform scale of the enclosing group chain (spheres/pencils scale by it;
        // a non-uniform scale is only meaningful for the flat quad/mesh emitters).
        bool nonUniform = false; double s = xf.uniformScale(nonUniform);
        if (subtype == "collimated") {
            Vec3 dir{0, 0, -1}; vec3Of(b, "dir", dir);
            Vec3 beam = normalize(xf.applyDir(dir));
            // A thin pencil cross-section at the given origin (3 cm pencil).
            Vec3 o{0.5, 0.5, 0.95}; vec3Of(b, "origin", o);
            Vec3 t, bt; onb(beam, t, bt);
            double w = Len(0.03) * s;
            Vec3 U = t * w, V = bt * w;
            // The emitter quad is sampled corner-anchored (origin + u*[0,1] + v*[0,1]),
            // so pass a corner offset by -half(U+V): that makes `origin` (the aim point)
            // the CENTRE of the beam footprint, not a corner. For a bare 3 cm pencil the
            // offset is negligible, but a group-scaled beam (w = 0.03*scale) would
            // otherwise sit entirely on the +u/+v side of the aim point, lighting only
            // half the intended footprint (hard seam through the aim point).
            Vec3 corner = P(xf.apply(o)) - U * 0.5 - V * 0.5;
            spd = absPower(b, spd, (w * w) * PI, L);
            L.scene.addAreaLight(corner, U, V, beam, w * w, spd, binWidth_,
                                 /*collimated*/true, beam);
            return true;
        }
        if (subtype == "sphere") {
            // Spherical area light: a glowing ball. Also add an emissive sphere to
            // geometry so photons that strike it are absorbed and it is visible in
            // the photon-catch camera modes (mirrors the area-light quad below).
            Vec3 c{0.5, 0.7, 0.5}; vec3Of(b, "center", c);
            // An uneven scale makes it an ellipsoid, and a moving group whose keys scale it
            // unevenly (sphereAsMesh_) one at some time: an emissive mesh, which a light sampler
            // and any affine motion both take (Scene::addMeshLight), as addSphere tessellates
            // such a sphere.
            if (nonUniform || sphereAsMesh_) {
                const int id = lightMaterial(L, spd);
                const size_t t0 = L.scene.tris.size();
                addTessellatedSphere(L, xf, c, radiusOf(b, "sphere light", 0.1), id);
                addMeshEmitter(b, L, t0, L.scene.tris.size(), id, /*own*/true);
                return true;
            }
            double rad = Len(radiusOf(b, "sphere light", 0.1)) * s;
            Vec3 cw = P(xf.apply(c));
            spd = absPower(b, spd, (4.0 * PI * rad * rad) * PI, L);
            const int id = lightMaterial(L, spd);
            L.scene.spheres.push_back(Sphere{cw, rad, id});
            L.scene.addSphereLight(cw, rad, spd, binWidth_, /*matId*/id);
            return true;
        }
        if (subtype == "cylinder") {
            // Cylindrical area light: a glowing tube (fluorescent lamp). The LATERAL
            // surface emits; by default the end caps are omitted (matching the analytic
            // 2*PI*r*L sampling area and a real tube's non-emissive metal ends). With
            // `caps on` the two end discs also emit (a closed glowing capsule) -- both
            // added to the sampling area (see addCylinderLight) and tessellated as
            // emissive fans below. We tessellate the wall into emissive triangles so
            // the tube is visible and absorbs returning photons (mirrors how the sphere
            // light drops an emissive sphere into geometry). `center` is the tube
            // midpoint, `axis` its direction (default +Y), `length`/`radius` its size,
            // and `segments` (default 48) the wall tessellation fineness.
            Vec3 c{0.5, 0.5, 0.5}; vec3Of(b, "center", c);
            Vec3 dir{0, 1, 0}; vec3Of(b, "axis", dir);
            int segs = (int)dblOf(b, "segments", 48.0);
            if (segs < 3) segs = 3;
            bool caps = false;
            if (!onOffOf(b, "caps", caps)) return false;
            // An uneven scale makes it an elliptic tube, and a moving group whose keys scale it
            // unevenly (sphereAsMesh_) one at some time: the same wall (and caps) as an emissive
            // mesh, built where the group puts it, its normals by the inverse transpose.
            if (nonUniform || sphereAsMesh_) {
                const int id = lightMaterial(L, spd);
                const size_t t0 = L.scene.tris.size();
                const double lenL = dblOf(b, "length", 0.5), radL = radiusOf(b, "cylinder light", 0.05);
                const Vec3 au = normalize(dir);
                Vec3 t, bt; onb(au, t, bt);
                addTubeTris(L, id, segs, caps, c - au * (lenL * 0.5), au * lenL, t, bt, radL,
                            [&](const Vec3& p) { return P(xf.apply(p)); },
                            [&](const Vec3& n) { return normalize(xf.applyNormal(n)); }, /*smooth*/true);
                addMeshEmitter(b, L, t0, L.scene.tris.size(), id, /*own*/true);
                return true;
            }
            double len = Len(dblOf(b, "length", 0.5)) * s;
            double rad = Len(radiusOf(b, "cylinder light", 0.05)) * s;
            double cylArea = 2.0 * PI * rad * len + (caps ? 2.0 * PI * rad * rad : 0.0);
            spd = absPower(b, spd, cylArea * PI, L);
            Vec3 axisW = normalize(xf.applyDir(dir)) * len;   // world axis vector (|.| = len)
            Vec3 baseW = P(xf.apply(c)) - axisW * 0.5;        // base-cap center
            const int id = lightMaterial(L, spd);
            // Tessellate the lateral wall. onb(normalize(axisW),...) here matches the
            // basis addCylinderLight computes, so facets align with the sampled radius.
            Vec3 au = normalize(axisW); Vec3 t, bt; onb(au, t, bt);
            addTubeTris(L, id, segs, caps, baseW, axisW, t, bt, rad, [](const Vec3& p) { return p; },
                        [](const Vec3& n) { return n; }, /*smooth*/false);
            L.scene.addCylinderLight(baseW, axisW, rad, spd, binWidth_, /*matId*/id, caps);
            return true;
        }
        if (subtype == "spot") {
            // Point spotlight: a cone about `dir`, smoothstep penumbra between the
            // inner and outer half-angles (degrees). No emissive geometry (a point).
            Vec3 o{0.5, 0.99, 0.5}; vec3Of(b, "origin", o);
            Vec3 dir{0, -1, 0}; vec3Of(b, "dir", dir);
            double inner = dblOf(b, "inner_angle", 20.0);
            double outer = dblOf(b, "outer_angle", 30.0);
            if (outer < inner) outer = inner;            // outer cone must enclose inner
            const double d2r = PI / 180.0;
            double cosInner = std::cos(inner * d2r), cosOuter = std::cos(outer * d2r);
            spd = absPower(b, spd, PI * (2.0 - cosInner - cosOuter), L);
            L.scene.addSpotLight(P(xf.apply(o)), normalize(xf.applyDir(dir)), cosInner, cosOuter, spd, binWidth_);
            return true;
        }
        if (subtype == "sun") {
            // Distant directional sun: an infinitely-far disc of angular radius
            // `angle`/2 about `dir`, so every point of the scene sees it in the same
            // direction at the same radiance. Aim it either with `dir` (pointing TO the
            // sun, like the sky block's `sun_dir`) or with `elevation`/`azimuth` in
            // degrees. `angle` is the full angular DIAMETER in degrees (default 0.53,
            // the real sun); widening it only softens shadows, because `spd` is the
            // perpendicular IRRADIANCE, which is what fixes the exposure.
            Vec3 dir{0.3, 0.6, 0.2};
            if (!vec3Of(b, "dir", dir)) {
                double el = dblOf(b, "elevation", 45.0) * PI / 180.0;
                double az = dblOf(b, "azimuth", 0.0) * PI / 180.0;
                dir = Vec3{std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az)};
            }
            if (find(b, "power") || find(b, "lumens")) {
                fail("sun light: absolute `power`/`lumens` is not supported (a distant "
                     "light's flux depends on the scene's cross-section); use `spd` "
                     "(perpendicular irradiance) or `intensity` instead");
                return false;
            }
            double halfAng = 0.5 * dblOf(b, "angle", 0.53) * PI / 180.0;
            if (halfAng <= 0.0) {
                fail("sun light: `angle` (angular diameter, degrees) must be > 0"); return false;
            }
            if (halfAng >= PI * 0.5) {
                fail("sun light: `angle` must be under 180 degrees (it is a cone, not a "
                     "whole sphere — use an `env` light for that)"); return false;
            }
            double inten = dblOf(b, "intensity", 1.0);
            Spectrum irr = (inten == 1.0) ? spd
                                          : Spectrum([spd, inten](double w) { return spd(w) * inten; });
            // GUARD. A sun's `spd` is ABSOLUTE perpendicular irradiance, and the Planckian
            // presets (`preset:d65` is `blackbody 6504`) are absolute spectral radiance of
            // order 1e13 -- so `spd preset:d65 intensity 90` is a sun 1e14 times the real one.
            // Auto-exposure hides a uniform scale completely, which is how such a sun sat in
            // the quick-view scene through 0.327.0; it only showed when thin fibers turned the
            // scale into visible spectral speckle. Warn at a hundred suns: loud, not fatal.
            {
                double E = 0.0;
                for (double w = 360.0; w <= 830.0; w += 1.0) E += irr(w);
                if (E > 1.0e5)
                    std::fprintf(stderr, "[ftsl] warning: sun light's irradiance integrates to %.3g W/m^2 -- "
                                         "%.0f times the real sun (~1000). A Planckian `spd` (`blackbody`, "
                                         "`preset:d65`, `preset:bb<K>`) is ABSOLUTE radiance of order 1e13, so it "
                                         "wants an `intensity` near 1e-13, not %g. Auto-exposure will hide this; "
                                         "an absolute exposure will not.\n", E, E / 1000.0, inten);
            }
            L.scene.addSunLight(normalize(xf.applyDir(dir)), halfAng, irr, binWidth_);
            return true;
        }
        if (subtype == "env") {
            // Environment light. With a `file` it is an image-based (lat-long) env:
            // each texel is upsampled to a physical emission spectrum and directions
            // are importance-sampled from the map's luminance. `rotate` spins the map
            // about the vertical axis (degrees); `intensity` scales its brightness.
            // Without a `file` it is a constant env: uniform radiance `spd` from every
            // direction. Either way it is sized by the scene bounds in Scene::build().
            if (find(b, "power") || find(b, "lumens")) {
                fail("env light: absolute `power`/`lumens` is not supported (the env's "
                     "phase-space weight depends on scene bounds); use `intensity` or "
                     "scale the `spd` instead"); return false;
            }
            // Analytic physical sky (Preetham): `sky preetham` / `kind preetham`, or
            // simply the presence of `turbidity` / `sun_dir` / `sun_elevation`. Bakes
            // an equirectangular Preetham daylight sky (with a spectrally attenuated
            // solar disk) into an EnvMap, so it lights the scene exactly like an HDRI.
            std::string kind = strOf(b, "kind"); if (kind.empty()) kind = strOf(b, "sky");
            // A procedural photo studio (studio.h, 0.368.0): a cyclorama plus key / fill / rim /
            // top softboxes, baked like the Preetham sky. It is what the mesh quick-view lights
            // an object with, because a metal is what it reflects and a uniform env shows none.
            if (kind == "studio")
                return addStudioEnv(L, (int)dblOf(b, "res", 1024.0), dblOf(b, "rotate", 0.0),
                                    dblOf(b, "intensity", 1.0));
            bool isSky = (kind == "preetham" || kind == "sky") ||
                         find(b, "turbidity") || find(b, "sun_dir") || find(b, "sun_elevation");
            if (isSky) {
                Vec3 sunDir{0.3, 0.6, 0.2};
                if (!vec3Of(b, "sun_dir", sunDir)) {
                    // Elevation (deg above horizon) + azimuth (deg from +x toward +z).
                    double el = dblOf(b, "sun_elevation", 45.0) * PI / 180.0;
                    double az = dblOf(b, "sun_azimuth", 0.0) * PI / 180.0;
                    sunDir = Vec3{std::cos(el) * std::cos(az), std::sin(el), std::cos(el) * std::sin(az)};
                }
                double turb = dblOf(b, "turbidity", 2.5);
                double gAlb = dblOf(b, "ground_albedo", 0.3);
                double inten = dblOf(b, "intensity", 1.0);
                int res = (int)dblOf(b, "res", 1024.0);
                if (res < 16) res = 16; if (res > 8192) res = 8192;
                int sw = res, sh = res / 2;
                // `sun_disk on` (default) bakes the solar disk into the map, as before.
                // `sun_disk off` leaves the map as pure skylight; `sun_disk separate`
                // ALSO registers an equivalent first-class `sun` emitter, which is the
                // fast-converging form: the ~10^5x brighter sun is then sampled
                // directly instead of having to be found inside 6.8e-5 sr of texels.
                std::string diskStr = strOf(b, "sun_disk", "on");
                bool diskOn = (diskStr == "on" || diskStr == "true" || diskStr == "yes" ||
                               diskStr == "baked");
                bool diskSep = (diskStr == "separate" || diskStr == "light" ||
                                diskStr == "emitter");
                bool diskOff = (diskStr == "off" || diskStr == "false" || diskStr == "no" ||
                                diskStr == "none");
                if (!diskOn && !diskSep && !diskOff) {
                    fail("env sky: `sun_disk` must be one of on / off / separate (got '" +
                         diskStr + "')"); return false;
                }
                sky::SunDisk disk;
                std::vector<Vec3> img = sky::generatePreethamSky(sw, sh, sunDir, turb, gAlb,
                                                                 inten, diskOn, &disk);
                auto map = std::make_shared<EnvMap>();
                std::string eerr;
                if (!map->buildFromRgb(img, sw, sh, dblOf(b, "rotate", 0.0), 1.0, eerr)) {
                    fail("env sky: " + eerr); return false;
                }
                L.scene.addEnvLight(std::move(map), binWidth_);
                if (diskSep && disk.present) {
                    // The map was rotated about +y by `rotate`; rotate the sun with it so
                    // the separate emitter still lands where the sky says it does.
                    double rot = dblOf(b, "rotate", 0.0) * PI / 180.0;
                    double cs = std::cos(rot), sn = std::sin(rot);
                    Vec3 d = disk.dir;
                    Vec3 dRot{d.x * cs - d.z * sn, d.y, d.x * sn + d.z * cs};
                    L.scene.addSunLight(dRot, disk.halfAngle, disk.irradiance, binWidth_);
                }
                return true;
            }
            std::string file = strOf(b, "file");
            if (!file.empty()) {
                auto map = std::make_shared<EnvMap>();
                std::string eerr;
                if (!map->load(file, dblOf(b, "rotate", 0.0), dblOf(b, "intensity", 1.0), eerr)) {
                    fail("env light: " + eerr); return false;
                }
                L.scene.addEnvLight(std::move(map), binWidth_);
                return true;
            }
            // `intensity` scales the analytic-SPD env exactly as it scales the `file` one.
            // It used to be parsed here and dropped, so an authored `intensity 40` changed
            // nothing, with no warning -- and the `power`/`lumens` rejection above *directs
            // the user to this knob*, so the one documented way to brighten a constant env
            // was the one that did not work. Same idiom as the sun branch above; the exact
            // `== 1.0` keeps every scene that omits it bit-identical.
            const double envInten = dblOf(b, "intensity", 1.0);
            L.scene.addEnvLight(
                envInten == 1.0 ? spd
                                : Spectrum([spd, envInten](double w) { return spd(w) * envInten; }),
                binWidth_);
            return true;
        }
        // Default: rectangular area light. Also add the emissive quad to geometry so
        // photons landing back on it are absorbed (matches buildCornell).
        Vec3 o{0, 1, 0}, u{1, 0, 0}, v{0, 0, 1}, nrm{0, -1, 0};
        vec3Of(b, "origin", o); vec3Of(b, "u", u); vec3Of(b, "v", v);
        // `normal` picks the side that emits and, when it leans off the panel's own u x v, AIMS
        // it: the panel stays where it is and throws the light the same panel turned to face
        // `normal` would, in front of its own plane (Emitter::nGeom has the model; 0.384.0).
        const bool nrmGiven = vec3Of(b, "normal", nrm);
        bool leanAuthored = false;
        if (!nrmGiven) nrm = normalize(cross(u, v));
        else           leanAuthored = Emitter::leans(Emitter::leanCos(nrm, u, v));
        // Transform origin as a point and the u/v edge vectors as directions, then fold in the
        // unit scale. The emitter area is recomputed from the actual transformed edges (exact
        // for any affine). An aim is a direction and is carried as one; a normal standing
        // straight out of the panel stays exactly perpendicular to it, even where a
        // non-uniform scale or shear would lean the direction map's image of it.
        Vec3 os = P(xf.apply(o)), us = xf.applyDir(u) * L_, vs = xf.applyDir(v) * L_;
        Vec3 nw = normalize(xf.applyDir(nrm));
        double cosAim = Emitter::leanCos(nw, us, vs);    // the aim's lean off the panel's face
        if (!leanAuthored && Emitter::leans(cosAim)) {
            const Vec3 cw = cross(us, vs);
            nw = (dot(nw, cw) >= 0.0 ? cw : cw * -1.0) / length(cw);
            cosAim = 1.0;
        }
        if (Emitter::leans(cosAim))
            std::printf("[light] area light at (%g %g %g) is AIMED %.1f deg off its face: it throws "
                        "its light toward `normal %g %g %g`, as if turned to face it, and nothing "
                        "behind its own plane\n", o.x, o.y, o.z,
                        std::acos(std::fmin(1.0, cosAim)) * 180.0 / PI, nrm.x, nrm.y, nrm.z);
        // `two_sided on`: both faces emit, at one radiance -- two lights, a face each, on one
        // surface whose back face a hit from behind meets (Material::emitsBack).
        bool twoSided = false;
        if (!onOffOf(b, "two_sided", twoSided)) return false;
        if (twoSided && Emitter::leans(cosAim)) {
            fail("light area: `two_sided on` takes a normal standing straight out of the panel -- an "
                 "aimed face has no one counterpart on the other side; for a panel aimed both ways, "
                 "write two aimed panels a few millimetres apart");
            return false;
        }
        // A `power` is the light's total flux: area * aimNorm (PI for a panel that does not lean),
        // the flux addAreaLight's emitter emits -- each face's, so twice that for two faces.
        spd = absPower(b, spd, length(cross(us, vs)) * Emitter::aimNormFor(cosAim) * (twoSided ? 2.0 : 1.0), L);
        Material lm; lm.reflect = constantSpectrum(0.0); lm.emit = spd; lm.isLight = true;
        lm.reflectsNothing = true;
        lm.emitPat = spdPat;
        lm.emitsBack = twoSided;
        // `hide_camera on` — primary visibility off. The emitter is untouched (it lights,
        // it is sampled by NEE, its power keeps the same share of the selection CDF) and so
        // is the geometry (it still occludes, still shadows, still shows up in a specular
        // reflection); only the bounce-0 camera ray passes through it. That is what a studio
        // fill flat wants: it is placed to be SEEN IN a rim, never to be seen directly, and
        // it is otherwise a large solid rectangle that any later camera move can swing into
        // frame. See Material::hideCamera and Scene::closestHit's `skipCamHidden`.
        {
            if (!onOffOf(b, "hide_camera", lm.hideCamera)) return false;
            // Set the scene-wide gate here as well as in finalizeEmitters(), so no load
            // path can leave the fast-path bool disagreeing with the materials.
            if (lm.hideCamera) L.scene.camHiddenAny = true;
        }
        int id = (int)L.scene.mats.size(); L.scene.mats.push_back(lm);
        Vec3 a = os, bb = os + us, cc = os + us + vs, dd = os + vs;
        // UVs must equal the emitter's own (u,v) parameterisation — Emitter::samplePoint
        // returns the bilinear (u1,u2) of `origin + us*u1 + vs*u2`, so corner a is (0,0),
        // bb is (1,0), cc is (1,1) and dd is (0,1). The first tri's defaults already say
        // that; the second's did NOT (it inherited (0,0),(1,0),(1,1) for corners a,cc,dd),
        // which put a seam down the diagonal of any UV-driven emission pattern — and,
        // before this change, of any texture applied to an area light's quad.
        // `normal` picks the side that emits, and every hit-side test reads the triangles' own
        // winding (their geometric normal), so they are wound to face that side: against u×v
        // when the authored normal points the other way. Each corner keeps its UV.
        if (dot(nw, cross(us, vs)) >= 0.0) {
            L.scene.tris.push_back(Tri{a, bb, cc, id, -1, {}});
            L.scene.tris.push_back(Tri{a, cc, dd, id, -1, {},
                                       Vec3{0, 0, 0}, Vec3{1, 1, 0}, Vec3{0, 1, 0}});
        } else {
            L.scene.tris.push_back(Tri{a, cc, bb, id, -1, {},
                                       Vec3{0, 0, 0}, Vec3{1, 1, 0}, Vec3{1, 0, 0}});
            L.scene.tris.push_back(Tri{a, dd, cc, id, -1, {},
                                       Vec3{0, 0, 0}, Vec3{0, 1, 0}, Vec3{1, 1, 0}});
        }
        // Two faces: the front `normal`'s, then the back's (Scene::backFaceOf), which a hit from
        // behind names by the one after the front its triangles name (several emitters share the
        // material, so tagLightSurfaces would tag them with neither).
        const int front = (int)L.scene.emitters.size();
        if (twoSided)
            for (size_t k = L.scene.tris.size() - 2; k < L.scene.tris.size(); ++k) L.scene.tris[k].emitter = front;
        L.scene.addAreaLight(os, us, vs, nw, length(cross(us, vs)), spd, binWidth_,
                             /*collimated*/false, /*beamDir*/{1, 0, 0}, /*matId*/id);
        if (twoSided) L.scene.addBackFace();
        return true;
    }

    // Area lights on one plane that overlap (COINCIDENT-LAMP-FACES): a ray meeting them keeps
    // whichever face the closest-hit test finds, so whatever sees the panels -- mode R, the camera
    // walks of D, J and U -- reads one light where light sampling reads both: a panel of two
    // faces back to back at about half its radiance from each side. Said at load, with the
    // remedy. Pairs are found by sweeping the panels' boxes along x.
    void warnCoincidentLamps(const Scene& S) {
        // `reach`: the panel's farthest coordinate, which sets what a closest-hit test cannot tell apart
        // there, a millionth of it. A two-sided light's back face is its front's panel (Emitter::backFace).
        struct Q { size_t e; Vec3 lo, hi, c[4]; double reach; };
        std::vector<Q> qs;
        double maxReach = 1.0;
        for (size_t i = 0; i < S.emitters.size(); ++i) {
            const Emitter& e = S.emitters[i];
            if (e.shape != EmitterShape::Quad || e.collimated || e.matId < 0 || e.backFace) continue;
            Q q{i, e.origin, e.origin, {e.origin, e.origin + e.u, e.origin + e.u + e.v, e.origin + e.v}, 1.0};
            for (const Vec3& p : q.c) {
                q.lo = Vec3{std::min(q.lo.x, p.x), std::min(q.lo.y, p.y), std::min(q.lo.z, p.z)};
                q.hi = Vec3{std::max(q.hi.x, p.x), std::max(q.hi.y, p.y), std::max(q.hi.z, p.z)};
                q.reach = std::max({q.reach, std::fabs(p.x), std::fabs(p.y), std::fabs(p.z)});
            }
            maxReach = std::max(maxReach, q.reach);
            qs.push_back(q);
        }
        if (qs.size() < 2) return;
        std::sort(qs.begin(), qs.end(), [](const Q& a, const Q& b) { return a.lo.x < b.lo.x; });
        const double sweepTol = 1e-6 * maxReach;   // no pair's tolerance is wider
        int found = 0;
        for (size_t i = 0; i < qs.size(); ++i)
            for (size_t j = i + 1; j < qs.size(); ++j) {
                const Q& A = qs[i];
                const Q& B = qs[j];
                if (B.lo.x > A.hi.x + sweepTol) break;
                const double tol = 1e-6 * std::max(A.reach, B.reach);
                if (B.lo.y > A.hi.y + tol || A.lo.y > B.hi.y + tol ||
                    B.lo.z > A.hi.z + tol || A.lo.z > B.hi.z + tol) continue;
                const Emitter& ea = S.emitters[A.e];
                const Emitter& eb = S.emitters[B.e];
                if (ea.matId == eb.matId) continue;               // one light's faces (`two_sided`)
                const Vec3 na = normalize(cross(ea.u, ea.v)), nb = normalize(cross(eb.u, eb.v));
                if (std::fabs(dot(na, nb)) < 1.0 - 1e-9) continue;
                bool onPlane = true;
                for (const Vec3& p : B.c) onPlane = onPlane && std::fabs(dot(na, p - ea.origin)) <= tol;
                if (!onPlane) continue;
                // Overlap in the plane, by separating axes: the edges' normals of both rectangles.
                // An edge two panels share (a tiled wall) is no overlap.
                const Vec3 axes[4] = {cross(na, ea.u), cross(na, ea.v), cross(na, eb.u), cross(na, eb.v)};
                bool overlap = true;
                for (const Vec3& ax0 : axes) {
                    const double al = length(ax0);
                    if (!(al > 0.0)) continue;
                    const Vec3 ax = ax0 / al;
                    double a0 = 1e300, a1 = -1e300, b0 = 1e300, b1 = -1e300;
                    for (const Vec3& p : A.c) { a0 = std::min(a0, dot(ax, p)); a1 = std::max(a1, dot(ax, p)); }
                    for (const Vec3& p : B.c) { b0 = std::min(b0, dot(ax, p)); b1 = std::max(b1, dot(ax, p)); }
                    if (std::min(a1, b1) - std::max(a0, b0) <= tol) { overlap = false; break; }
                }
                if (!overlap) continue;
                if (++found > 8) continue;
                const Vec3 ca = ea.origin + (ea.u + ea.v) * 0.5, cb = eb.origin + (eb.u + eb.v) * 0.5;
                const bool twoSided = S.mats[(size_t)ea.matId].emitsBack || S.mats[(size_t)eb.matId].emitsBack;
                const bool backToBack = dot(ea.nGeom, eb.nGeom) < 0.0;
                std::fprintf(stderr,
                             "[light] warning: the area lights centred at (%g %g %g) and (%g %g %g) overlap on "
                             "one plane, %s: a ray that meets them takes either one, so mode R and the camera "
                             "walks of D, J and U see about half their light -- %s\n",
                             ca.x, ca.y, ca.z, cb.x, cb.y, cb.z,
                             twoSided ? "one of them two-sided" : backToBack ? "back to back" : "facing the same way",
                             twoSided || !backToBack ? "move one off the other, or write one light with their power"
                                                     : "for a panel lit on both faces, write one light with `two_sided on`");
            }
        if (found > 8)
            std::fprintf(stderr, "[light] warning: %d pairs of area lights overlap on one plane in all\n", found);
    }

    // ---- medium ----
    // Each `medium { }` block appends one independent region to Scene::media. Several
    // may be authored (overlapping or disjoint boxes/spheres/heterogeneous blobs) and
    // every transport layer superposes them (extinction adds): the forward tracer, BDPT
    // (D/J), the CPU backward tracer (R/W/V/P/M's final gather) and both device kernels.
    bool addMedium(const Block& b, Loaded& L) {
        Medium med;
        med.enabled = true;
        if (!routeOf(b, med.route)) return false;   // per-object render mode (0.386.0)
        med.g = dblOf(b, "g", 0.0);
        med.beamBlur = dblOf(b, "beam_blur", -1.0);   // per-medium mode-M kernel (see scene.h)
        bool rayleigh = false;
        if (!onOffOf(b, "rayleigh", rayleigh)) return false;
        // Extinction coefficients are per-length (1/authored-unit); divide by L_ to
        // convert to the internal 1/metre so fog reads the same regardless of unit.
        const double invL = 1.0 / L_;
        const Stmt* sa = find(b, "sigma_a");
        const Stmt* ss = find(b, "sigma_s");
        if (sa || ss) {
            Spectrum a = sa ? evalSpectrum(sa->val) : constantSpectrum(0.0);
            Spectrum s = ss ? evalSpectrum(ss->val) : constantSpectrum(0.0);
            // A scaled spectrum rather than a closure, so a table keeps its knots for whoever reads
            // them (the device's exact tables, the spectral carrier's cuts); the same product.
            med.sigma_a = scaledSpectrum(a, invL);
            med.sigma_s = scaledSpectrum(s, invL);
        } else {
            double sigmaT = dblOf(b, "sigma_t", 0.0) * invL;
            double albedo = dblOf(b, "albedo", 0.9);
            double s_s = albedo * sigmaT, s_a = (1.0 - albedo) * sigmaT;
            if (rayleigh) {
                med.sigma_s = [s_s](double w) { double r = 550.0 / w; double r2 = r * r; return s_s * r2 * r2; };
                med.sigma_a = constantSpectrum(s_a);
            } else {
                med.sigma_s = constantSpectrum(s_s);
                med.sigma_a = constantSpectrum(s_a);
            }
        }

        // ---- Optional spatial bound (localized / per-object fog) -----------------
        // `bounds { min <x y z>  max <x y z> }` confines the fog to an AABB, while
        // `bounds { center <x y z>  radius <r> }` confines it to a SPHERE — e.g. the
        // whole inside of a glass sphere: author the same center/radius as the sphere
        // geometry and the fog fills exactly that region. (`contained_by` is an alias.)
        // Authored positions/radii are unit-scaled to metres. A photon's fog interaction
        // is clipped to the ray's overlap with the region.
        const Stmt* bd = find(b, "bounds");
        if (!bd) bd = find(b, "contained_by");
        if (bd && bd->val.block) {
            const Block& bb = *bd->val.block;
            // `bounds { object "name" }` shapes the fog to a NAMED scene object:
            //   • sphere     -> exact analytic sphere bound (center/radius)
            //   • isosurface -> field membership (fog fills the field's interior,
            //                   carved per-point by fieldEval inside the field AABB)
            //   • mesh       -> TRUE containment: the mesh's triangles are solid-voxelized
            //                   into an occupancy lattice (meshvoxel.h) and membership is a
            //                   trilinear sample of it, so the fog takes the imported
            //                   silhouette. `voxels <n>` sets the longest-axis resolution.
            if (const std::string onm = strOf(bb, "object"); !onm.empty()) {
                if (movingRefused(onm, "medium `bounds { object }`")) return false;
                // `feather` softens a baked occupancy LATTICE, which only the mesh branch
                // produces — a sphere and an isosurface are carved analytically per point and
                // have no lattice to erode. Say that, rather than letting the generic
                // unknown-key warning imply the keyword does not exist.
                const bool isMeshBound = (sphereByName_.find(onm) == sphereByName_.end())
                                      && (implicitByName_.find(onm) == implicitByName_.end());
                if (!isMeshBound && find(bb, "feather")) {
                    fail("medium `bounds { object \"" + onm + "\" feather … }`: `feather` "
                         "applies only to a MESH bound (it softens the voxelized occupancy "
                         "lattice). A sphere or isosurface bound is carved analytically — "
                         "shape its edge with the `density` field instead.");
                    return false;
                }
                if (auto sit = sphereByName_.find(onm); sit != sphereByName_.end()) {
                    const NamedSphere& ns = sit->second;
                    med.bounded = true;
                    med.boundShape = MediumBound::Sphere;
                    med.bcenter = ns.center;
                    med.bradius = ns.radius;
                    med.bmin = ns.center - Vec3{ns.radius, ns.radius, ns.radius};
                    med.bmax = ns.center + Vec3{ns.radius, ns.radius, ns.radius};
                } else if (auto iit = implicitByName_.find(onm); iit != implicitByName_.end()) {
                    const Implicit& im = L.scene.implicits[iit->second];
                    med.bounded = true;
                    med.boundShape = MediumBound::Implicit;
                    med.boundField = im.nodes;         // world-space field program
                    med.boundFieldExpr = im.exprNodes; // shared expression pool
                    med.bmin = im.bounds.lo;
                    med.bmax = im.bounds.hi;
                    // Inside-sign auto-detect: SDF/CSG fields are negative inside, so a
                    // point deep in the AABB (its center) reads f<0 => inside == (f<0).
                    // Kept as read off the field, so a frame whose `t` it reads reads it again.
                    const PatTables btabs = L.scene.patTables();   // field may sample grid:/scatter:
                    med.boundInsideNeg = med.fieldInsideNegAtCentre(&btabs);
                    med.boundSignFromField = true;
                } else if (auto mit = meshAabbByName_.find(onm); mit != meshAabbByName_.end()) {
                    // TRUE mesh containment. Find the triangle range this named block
                    // appended and bake it to an occupancy lattice; the AABB is kept only
                    // as the tracking bound (delta/ratio tracking still clips to a box,
                    // the lattice then carves the silhouette out of it).
                    const MeshGroup* grp = nullptr;
                    for (const MeshGroup& mg : L.scene.meshGroups)
                        if (mg.name == onm) { grp = &mg; break; }
                    if (!grp || grp->triCount == 0) {
                        // An INSTANCED mesh (mesh_asset -> blasList) keeps its triangles in
                        // object space behind a BLAS rather than in Scene::tris, so there is
                        // no world-space range here to voxelize. Say which case this is.
                        fail("medium `bounds { object \"" + onm + "\" }`: that mesh has no "
                             "world triangles to voxelize" +
                             std::string((grp && grp->blasId >= 0)
                                 ? " (it is an INSTANCED mesh_asset; give the fog a "
                                   "non-instanced `mesh` block to shape it to)"
                                 : ""));
                        return false;
                    }
                    int vres = (int)dblOf(bb, "voxels", 160.0);
                    if (vres < 8 || vres > 1024) {
                        fail("medium `bounds { object \"" + onm + "\" voxels N }`: N must be "
                             "8..1024");
                        return false;
                    }
                    VdbGrid occ = meshvox::voxelizeSolid(L.scene.tris.data(), grp->triStart,
                                                         grp->triCount, vres);
                    if (occ.empty()) {
                        fail("medium `bounds { object \"" + onm + "\" }`: voxelization "
                             "produced an empty lattice (degenerate mesh?)");
                        return false;
                    }
                    const double frac = meshvox::solidFraction(occ);
                    std::fprintf(stderr,
                        "[medium] mesh bound \"%s\": %d x %d x %d lattice, %.1f%% solid "
                        "(%zu tris)\n", onm.c_str(), occ.nx, occ.ny, occ.nz, frac * 100.0,
                        grp->triCount);
                    // `feather <metres>` softens the silhouette: density ramps from 0 at the
                    // mesh surface to full only that far INSIDE it, instead of the one-voxel
                    // trilinear step the raw occupancy gives. Authored in world units so it
                    // is independent of `voxels`; converted to voxels here because that is
                    // what the distance transform measures in.
                    const double feath = dblOf(bb, "feather", 0.0);
                    if (feath < 0.0) {
                        fail("medium `bounds { object \"" + onm + "\" feather D }`: D is a "
                             "distance in metres and cannot be negative");
                        return false;
                    }
                    bool feathered = false;
                    if (feath > 0.0) {
                        // Voxel edge = extent along the longest axis / that axis' voxel count.
                        const Vec3 ex = occ.wmax - occ.wmin;
                        const int nmx = std::max(occ.nx, std::max(occ.ny, occ.nz));
                        const double vh = std::max({ex.x, ex.y, ex.z}) / std::max(1, nmx - 1);
                        const double fv = (vh > 0.0) ? feath / vh : 0.0;
                        double kept = 1.0;
                        feathered = meshvox::featherGrid(occ, fv, &kept);
                        // A false at a feather of a voxel or more is a stop during the load,
                        // which is about to end it.
                        if (!feathered && fv < 1.0)
                            std::fprintf(stderr,
                                "[medium] NOTE: mesh bound \"%s\" feather %.3g m is %.2f voxel(s) "
                                "at `voxels %d` — below one voxel it cannot resolve a ramp, so the "
                                "edge stays hard; raise `voxels` or `feather`.\n",
                                onm.c_str(), feath, fv, vres);
                        if (feathered) {
                            std::fprintf(stderr,
                                "[medium] mesh bound \"%s\": feathered %.3g m (%.1f voxels) inward\n",
                                onm.c_str(), feath, fv);
                            // The ramp starts on the silhouette's own voxels, so a body a voxel
                            // or two thick keeps nothing, and one thinner than about twice the
                            // feather never reaches full density.
                            if (kept < 0.5)
                                std::fprintf(stderr,
                                    "[medium] WARNING: mesh bound \"%s\" keeps %.0f%% of its "
                                    "density after the feather — the mesh is %s for a feather of "
                                    "%.1f voxels; lower `feather` or raise `voxels`.\n",
                                    onm.c_str(), 100.0 * kept,
                                    kept > 0.0 ? "mostly thinner than twice that" : "too thin",
                                    fv);
                        }
                    }
                    // A mesh that voxelizes to nothing would silently render as no fog at
                    // all, which reads as "the medium block did nothing" rather than as a
                    // geometry problem. Say so instead of leaving the author guessing.
                    if (frac < 1e-4)
                        std::fprintf(stderr,
                            "[medium] WARNING: mesh bound \"%s\" is essentially empty — the "
                            "mesh may be open (not a closed solid) or too thin for `voxels "
                            "%d`; the fog will be invisible.\n", onm.c_str(), vres);
                    med.bounded = true;
                    med.boundShape = MediumBound::Mesh;
                    med.boundGrid = std::make_shared<VdbGrid>(std::move(occ));
                    med.boundRamp = feathered;
                    med.bmin = med.boundGrid->wmin;
                    med.bmax = med.boundGrid->wmax;
                } else {
                    fail("medium `bounds { object \"" + onm + "\" }` names no sphere, "
                         "isosurface, or mesh (objects must have a \"name\")");
                    return false;
                }
            } else if (find(bb, "center") || find(bb, "radius")) {  // sphere-shaped region
                Vec3 ctr{0, 0, 0};
                vec3Of(bb, "center", ctr);
                double rad = Len(dblOf(bb, "radius", 0.0));
                ctr = P(ctr);
                if (rad <= 0.0) { fail("medium `bounds { center .. radius .. }` needs a positive radius"); return false; }
                med.bounded = true;
                med.boundShape = MediumBound::Sphere;
                med.bcenter = ctr;
                med.bradius = rad;
                med.bmin = ctr - Vec3{rad, rad, rad};  // AABB for the majorant grid
                med.bmax = ctr + Vec3{rad, rad, rad};
            } else {                                              // axis-aligned box region
                Vec3 mn{0, 0, 0}, mx{0, 0, 0};
                vec3Of(bb, "min", mn);
                vec3Of(bb, "max", mx);
                mn = P(mn); mx = P(mx);
                for (int a = 0; a < 3; ++a) if ((&mn.x)[a] > (&mx.x)[a]) std::swap((&mn.x)[a], (&mx.x)[a]);
                med.bounded = true;
                med.boundShape = MediumBound::Box;
                med.bmin = mn;
                med.bmax = mx;
            }
        }

        // ---- Optional heterogeneous density field --------------------------------
        // `density pattern:<name>` (a named pattern) or `density "<expr>"` (inline
        // infix formula over world x y z r, §6.1). Multiplies sigma_a/sigma_s per
        // point (>= 0) so the fog forms blobs with soft, formula-defined boundaries.
        if (const Stmt* ds = find(b, "density")) {
            if (!ds->val.words.empty()) {
                const std::string& w0 = ds->val.words[0];
                // `density vdb:"cloud.nvdb"` (or `vdb:cloud.nvdb`) — import a real
                // NanoVDB FloatGrid as the density field. Baked to a dense grid on
                // load; the grid's world AABB seeds the medium bound and its peak
                // value the delta-tracking majorant.
                if (w0 == "vdb:" || w0.rfind("vdb:", 0) == 0) {
                    std::string path = (w0 == "vdb:")
                        ? (ds->val.words.size() > 1 ? ds->val.words[1] : std::string())
                        : w0.substr(4);
                    if (path.empty()) { fail("medium `density vdb:` needs a file path"); return false; }
                    auto grid = std::make_shared<VdbGrid>();
                    std::string verr;
                    if (!loadVdbGrid(path, *grid, verr)) {
                        fail("medium density: " + verr); return false;
                    }
                    med.vdb = grid;
                    std::fprintf(stderr,
                        "[vdb] density '%s': %dx%dx%d, world AABB [%.3g %.3g %.3g]..[%.3g %.3g %.3g], peak %.4g\n",
                        path.c_str(), grid->nx, grid->ny, grid->nz,
                        grid->wmin.x, grid->wmin.y, grid->wmin.z,
                        grid->wmax.x, grid->wmax.y, grid->wmax.z, (double)grid->maxVal);
                    // Seed the bound from the grid's world AABB unless one is authored.
                    if (!med.bounded) {
                        med.bounded = true;
                        med.boundShape = MediumBound::Box;
                        med.bmin = grid->wmin;
                        med.bmax = grid->wmax;
                    }
                    double dmax = dblOf(b, "density_max", 0.0);
                    med.densityMax = (dmax > 0.0) ? dmax
                                                  : std::max(1e-6, (double)grid->maxVal * 1.05);
                    // NOTE: fall through (no early return) so a `temperature vdb:` /
                    // `emission` block below can add volumetric blackbody emission to
                    // this same imported volume (fire).
                } else {
                std::vector<PatNode> prog;
                if (w0.rfind("pattern:", 0) == 0) {
                    std::string nm = w0.substr(8);
                    auto it = patternIndex_.find(nm);
                    if (it == patternIndex_.end()) {
                        fail("medium density references unknown pattern '" + nm + "'"); return false;
                    }
                    prog = L.scene.patterns[it->second].nodes;
                } else {
                    std::string expr;
                    for (size_t k = 0; k < ds->val.words.size(); ++k) { if (k) expr += " "; expr += ds->val.words[k]; }
                    std::string perr;
                    // `&tableScope_`, no texScope_: densityAt is handed the scene's tables
                    // (see Medium::densityAt), so `density "grid:rho(x, y, z)"` samples a
                    // measured volume without going through `vdb:`; there is no hit here,
                    // so `tex:` remains a compile error.
                    if (!compilePatternExpr(expr, prog, perr, /*allowProgress=*/false, nullptr, &tableScope_,
                                            /*allowA=*/false, PatVarMode::Surface, nullptr, &timeScope_)) {
                        fail("medium density: " + perr); return false;
                    }
                }
                med.density = std::move(prog);

                // Majorant for delta/ratio tracking: explicit `density_max`, else a
                // grid estimate over the bound (×1.3 safety), mirroring isosurface's
                // `max_gradient`. A heterogeneous medium needs a finite region to
                // estimate over, so require either `bounds` or an explicit `density_max`.
                double dmax = dblOf(b, "density_max", 0.0);
                if (dmax <= 0.0) {
                    if (!med.bounded) {
                        fail("a `medium` with a `density` field needs `bounds { min .. max .. }` "
                             "or an explicit `density_max <v>` (the delta-tracking majorant)");
                        return false;
                    }
                    // Real tables: the majorant must be estimated from the SAME field the
                    // renderer samples, or a `grid:`-driven density would majorise to 0 and the
                    // medium would vanish. The data pass runs before this one, so
                    // L.scene.grids/scatters/dataPool are already populated. Kept as estimated,
                    // so a frame whose `t` the field reads estimates it again.
                    const PatTables tabs = L.scene.patTables();
                    med.densityMax = med.estimateDensityMax(&tabs);
                    med.densityMaxEstimated = true;
                } else {
                    med.densityMax = dmax;
                }
                }   // end else (formula density)
            }
        }

        // ---- Optional volumetric blackbody EMISSION (fire) -----------------------
        // `temperature vdb:"fire.vdb"` (or `vdb:fire.vdb`) imports a second grid
        // giving per-voxel temperature in Kelvin; combined with `emission blackbody`
        // it makes the medium a self-illuminating volumetric emitter (hot voxels
        // glow, Planck-shaped by their temperature). `emission_scale <v>` scales the
        // glow (default 1). A fire `.vdb` typically carries both a "density" and a
        // "temperature" float grid, so the usual authoring is:
        //     medium { density vdb:fire.vdb  temperature vdb:fire.vdb
        //              emission blackbody  emission_scale 2.0 }
        // where each `vdb:` selects the like-named grid out of the multi-grid file.
        if (const Stmt* ts = find(b, "temperature")) {
            if (ts->val.words.empty()) { fail("medium `temperature` needs a `vdb:<file>`"); return false; }
            const std::string& w0 = ts->val.words[0];
            if (!(w0 == "vdb:" || w0.rfind("vdb:", 0) == 0)) {
                fail("medium `temperature` only supports an imported grid: `temperature vdb:<file>`");
                return false;
            }
            std::string path = (w0 == "vdb:")
                ? (ts->val.words.size() > 1 ? ts->val.words[1] : std::string())
                : w0.substr(4);
            if (path.empty()) { fail("medium `temperature vdb:` needs a file path"); return false; }
            auto tgrid = std::make_shared<VdbGrid>();
            std::string verr;
            // Select the "temperature" grid by name out of the (possibly multi-grid) file.
            if (!loadVdbGrid(path, *tgrid, verr, "temperature")) {
                fail("medium temperature: " + verr); return false;
            }
            // A grid that is cold everywhere would make the medium emissive() while no fire
            // registers (Scene::vdbPositiveBox finds no voxel above 0): every mode that refuses
            // a fire would then refuse a scene that emits nothing. The OpenVDB reader already
            // refuses one; a NanoVDB grid's active voxels may all be 0.
            if (!(tgrid->maxVal > 0.0f)) {
                fail("medium temperature: no voxel above 0 K in '" + path + "'"); return false;
            }
            med.temperature = tgrid;
            med.tempPeak = std::max(1e-6, (double)tgrid->maxVal);
            std::fprintf(stderr,
                "[vdb] temperature '%s': %dx%dx%d, world AABB [%.3g %.3g %.3g]..[%.3g %.3g %.3g], peak %.4gK\n",
                path.c_str(), tgrid->nx, tgrid->ny, tgrid->nz,
                tgrid->wmin.x, tgrid->wmin.y, tgrid->wmin.z,
                tgrid->wmax.x, tgrid->wmax.y, tgrid->wmax.z, (double)tgrid->maxVal);
            // If nothing else seeded the medium's bound, use the temperature grid's AABB.
            if (!med.bounded) {
                med.bounded = true;
                med.boundShape = MediumBound::Box;
                med.bmin = tgrid->wmin;
                med.bmax = tgrid->wmax;
            }
        }
        // `emission blackbody` (the only model today) turns emission on; it is also
        // implied whenever a `temperature` grid is present. `emission_scale` tunes it.
        if (const Stmt* es = find(b, "emission")) {
            std::string kind = es->val.words.empty() ? std::string("blackbody") : es->val.words[0];
            if (kind != "blackbody") {
                fail("medium `emission " + kind + "` is not a known emission model (use `blackbody`)");
                return false;
            }
            if (!med.temperature) {
                fail("medium `emission blackbody` needs a `temperature vdb:<file>` grid to emit from");
                return false;
            }
        }
        med.emissionScale = dblOf(b, "emission_scale", med.emissionScale);
        med.emitKelvin    = dblOf(b, "emission_kelvin", med.emitKelvin);

        // ---- Optional gradient-index (GRIN) refractive field n(x,y,z) ------------
        // `ior pattern:<name>` (a named pattern) or `ior "<expr>"` (inline infix
        // formula over world x y z r, §6.1) — the local refractive index. When set,
        // rays bend through the region (Eikonal march) instead of going straight.
        // A GRIN region must be bounded (the march needs a finite region to enter),
        // and the march step is `ior_step <v>` world units (default: 1/64 of the
        // smallest bound extent). EXPERIMENTAL: CPU backward tracer only for now.
        if (const Stmt* is = find(b, "ior")) {
            if (!med.bounded) {
                fail("a `medium` with an `ior` (gradient-index) field needs `bounds { .. }` "
                     "so the ray-bending march has a finite region to enter");
                return false;
            }
            std::vector<PatNode> prog;
            if (!is->val.words.empty() && is->val.words[0].rfind("pattern:", 0) == 0) {
                std::string nm = is->val.words[0].substr(8);
                auto it = patternIndex_.find(nm);
                if (it == patternIndex_.end()) {
                    fail("medium ior references unknown pattern '" + nm + "'"); return false;
                }
                prog = L.scene.patterns[it->second].nodes;
            } else {
                std::string expr;
                for (size_t k = 0; k < is->val.words.size(); ++k) { if (k) expr += " "; expr += is->val.words[k]; }
                std::string perr;
                // `&tableScope_`, no texScope_: the Eikonal marcher hands nAt/gradNAt the
                // scene's tables, so a MEASURED index volume can bend rays —
                // `ior "1 + grid:n(x, y, z)"` (an atmospheric profile, a GRIN lens blank).
                if (!compilePatternExpr(expr, prog, perr, /*allowProgress=*/false, nullptr, &tableScope_,
                                        /*allowA=*/false, PatVarMode::Surface, nullptr, &timeScope_)) {
                    fail("medium ior: " + perr); return false;
                }
            }
            med.ior = std::move(prog);
            // March step: explicit `ior_step`, else 1/64 of the smallest bound extent.
            double step = dblOf(b, "ior_step", 0.0);
            if (step <= 0.0) {
                double ext;
                if (med.boundShape == MediumBound::Sphere) ext = 2.0 * med.bradius;
                else ext = std::min(med.bmax.x - med.bmin.x,
                             std::min(med.bmax.y - med.bmin.y, med.bmax.z - med.bmin.z));
                step = (ext > 0.0) ? ext / 64.0 : 0.01;
            }
            med.iorStep = step;
        }

        // ---- Optional angular phase model (HG lobe vs. spectral rainbow) ---------
        // Default (no `phase` statement, or `phase hg`) keeps the smooth single-`g`
        // Henyey-Greenstein lobe (`med.g` above). `phase rainbow { .. }` swaps in the
        // physically-tabulated Airy water-droplet phase (rainbow.h) so a fog/haze
        // actually shows a primary + secondary bow, dispersion, Alexander's dark band
        // and supernumeraries. Its physical features are ON BY DEFAULT; the block
        // knobs are overrides (turn a feature off, or retune it):
        //   droplet_um <r>       droplet radius in microns (default 500 = 0.5mm rain;
        //                        ~10 -> a broad desaturated fogbow). With dispersion > 0 this
        //                        is the SCATTERING-weighted MEAN radius.
        //   dispersion <d>       relative width of the droplet size distribution (alias
        //                        `spread`). 0 = monodisperse (full supernumerary train),
        //                        0.577 = Marshall-Palmer rain (the DEFAULT), max 0.70.
        //   rain_mm_h <R>        convenience: set droplet_um and dispersion from the
        //                        Marshall-Palmer DSD at rain rate R mm/h. Either may still be
        //                        overridden by naming it explicitly in the same block.
        //   secondary on|off     the p=3 secondary bow (default on).
        //   supernumerary on|off DEPRECATED (0.199.0). Was a flat clamp on the Airy profile
        //                        standing in for polydispersity; measured far worse than the
        //                        real size average that replaced it. Now mapped onto
        //                        `dispersion`: `on` -> 0 (monodisperse), `off` -> the default
        //                        0.577. Ignored if `dispersion` is also given.
        //   strength <s>         relative weight of the bows over the forward haze (default 1).
        //   forward_g <g>        HG anisotropy of the smooth forward-scatter background (default 0.55).
        //   secondary_ratio <v>  secondary brightness vs. primary (default 0.43).
        // The droplet index n(lambda) defaults to water's Cauchy fit; if this medium
        // also carries a scalar `ior` it does NOT feed the droplet optics (the GRIN
        // `ior` field is a spatial bend, unrelated to per-droplet dispersion).
        if (const Stmt* ph = find(b, "phase")) {
            // `phase rainbow { .. }` — the subtype bareword before `{` is consumed as the
            // nested block's TYPE (parseValue, ~line 203), NOT left in val.words. So read
            // the kind from val.words[0] (the block-less forms `phase hg` / `phase rainbow`)
            // and fall back to the block's type when a `{ .. }` body is present.
            std::string kind = ph->val.words.empty() ? std::string() : ph->val.words[0];
            if (kind.empty() && ph->val.block && ph->val.block->type != "phase")
                kind = ph->val.block->type;
            if (kind == "rainbow") {
                rainbow::Params prm;
                const Block* pb = ph->val.block.get();
                if (pb) {
                    // `rain_mm_h` first, so it acts as a DEFAULT that explicit keys override.
                    // Marshall-Palmer: N(D) ~ exp(-Lambda D), Lambda = 4.1 R^-0.21 per mm of
                    // DIAMETER, so per mm of radius the rate is 2*Lambda and the scattering
                    // (a^2) weighted mean radius is 3/(2*Lambda) mm. Shape k = 1 -> dispersion
                    // 1/sqrt(3) = 0.577, independent of R (MP moves the size, not the width).
                    if (const Stmt* s = find(*pb, "rain_mm_h")) {
                        double R = s->val.words.empty() ? 0.0 : num(*s, 0);
                        if (!(R > 0.0)) { fail("medium `phase rainbow` needs a positive `rain_mm_h`"); return false; }
                        prm.dropletRadius_m = 1.5e-3 / (4.1 * std::pow(R, -0.21));
                        prm.dispersion = 1.0 / std::sqrt(3.0);
                    }
                    double dropUm = dblOf(*pb, "droplet_um", prm.dropletRadius_m * 1e6);
                    if (dropUm <= 0.0) { fail("medium `phase rainbow` needs a positive `droplet_um`"); return false; }
                    prm.dropletRadius_m = dropUm * 1e-6;
                    const bool hasDisp = find(*pb, "dispersion") || find(*pb, "spread");
                    if (hasDisp) {
                        double dsp = dblOf(*pb, "dispersion", dblOf(*pb, "spread", prm.dispersion));
                        if (dsp < 0.0 || dsp > rainbow::kDispMax) {
                            fail("medium `phase rainbow` `dispersion` must be in [0, 0.70] "
                                 "(0 = monodisperse, 0.577 = Marshall-Palmer)");
                            return false;
                        }
                        prm.dispersion = dsp;
                    }
                    prm.rainbowStrength = dblOf(*pb, "strength", prm.rainbowStrength);
                    prm.gForward        = dblOf(*pb, "forward_g", prm.gForward);
                    prm.secondaryRatio  = dblOf(*pb, "secondary_ratio", prm.secondaryRatio);
                    if (const Stmt* s = find(*pb, "secondary")) {
                        std::string v = s->val.words.empty() ? "on" : s->val.words[0];
                        if (isOffWord(v)) prm.secondary = false;
                        else if (isOnWord(v)) prm.secondary = true;
                        else { fail("phase rainbow: secondary takes on or off (got '" + v + "')"); return false; }
                    }
                    // DEPRECATED `supernumerary` — see the note above. Kept so old scenes load,
                    // mapped onto the size distribution that actually models what it faked.
                    if (const Stmt* s = find(*pb, "supernumerary")) {
                        std::string v = s->val.words.empty() ? "on" : s->val.words[0];
                        static bool warned = false;
                        if (!warned) {
                            warned = true;
                            std::fprintf(stderr, "[ftsl] note: `phase rainbow { supernumerary %s }` is "
                                "deprecated since 0.199.0 — use `dispersion` (0 = monodisperse, "
                                "0.577 = Marshall-Palmer rain, the default).%s\n", v.c_str(),
                                hasDisp ? " Ignored here: `dispersion` is set explicitly." : "");
                        }
                        if (!hasDisp) {
                            if (isOnWord(v))       prm.dispersion = 0.0;             // full Airy train
                            else if (isOffWord(v)) prm.dispersion = 1.0 / std::sqrt(3.0);
                        }
                    }
                }
                auto rp = std::make_shared<rainbow::RainbowPhase>();
                rp->build(prm);
                med.rainbowPhase = rp;
            } else if (kind == "hg" || kind.empty()) {
                // Explicit HG (or `phase` with no argument). The lobe's ONE parameter is `g`,
                // which is also a medium-level key (read at the top of addMedium), so both
                // spellings must work:
                //
                //     medium { sigma_t 2  g 0.46 }                  # the original form
                //     medium { sigma_t 2  phase hg { g 0.46 } }     # the form `phase rainbow` teaches
                //
                // Only the first used to be honoured. The second parsed, warned `unknown key
                // 'g'`, and then rendered ISOTROPIC — a silently wrong image, which is exactly
                // the failure mode the used-key audit exists to prevent. It is an easy mistake
                // to make because `phase rainbow { .. }` DOES take its parameters in the block,
                // so the block form looks like the general shape of a phase statement.
                // (Found via scraps/rb_val_hg.ftsl, which authors `phase hg { g 0.0 }` — that
                // scene happened to ask for the default, so the bug cost it nothing; a scene
                // asking for a forward lobe would have lost it.)
                //
                // Reading it here also clears the warning, since `find` marks the statement
                // used. A block-level `g` OVERRIDES the medium-level one: it is the more
                // specific spelling, and naming both is a contradiction the author should see
                // resolved in favour of the phase block they wrote it in.
                if (const Block* pb = ph->val.block.get())
                    med.g = dblOf(*pb, "g", med.g);
            } else {
                fail("medium `phase " + kind + "` is not a known phase model (use `hg` or `rainbow`)");
                return false;
            }
        }

        // ---- Local majorant grid (control + residual) ----------------------------
        // The single global `densityMax` is a legal majorant but a terrible one: plain
        // ratio tracking against it has a relative standard deviation that grows like
        // e^(tau/2), which is what made gallery_rain's cloud render as saturated RGB
        // speckle (majorant.h documents the measurement). Refine it into a per-cell
        // control/residual split so transmittance can integrate the bulk analytically and
        // only track the small residual stochastically. Bounded media only — an unbounded
        // density field has no finite region to grid, and keeps the global majorant.
        if (med.heterogeneous() && med.bounded && med.densityMax > 0.0) {
            const PatTables tabs = L.scene.patTables();
            if (!med.buildMajorant(&tabs, /*log=*/true)) {
                fail("stopped while building the medium majorant grid");
                return false;
            }
        }

        L.scene.media.push_back(std::move(med));
        return true;
    }

    // Derive the optical quantities (focal length, resolved fov, aperture radius and
    // physical-optics film distance) from the photographic controls, and write them into
    // `cs`. `fovDeg` is the BASE vertical fov before zoom; `lensMM` a prime focal length
    // in mm (>0 overrides fov); `zoom` a focal-length multiplier; `fstopN` the f-number;
    // `hmm` the film height in mm; `focus_m` the focus distance in metres. Factored out of
    // readFilmExposure so `camera_curve` can re-derive it per frame when fov/zoom/fstop/
    // focus are animated by keyframe tracks (see ScalarTrack). Pure function of its args.
    static void deriveCameraOptics(CamSpec& cs, double fovDeg, double lensMM,
                                   double zoom, double fstopN, double hmm, double focus_m) {
        const double DEG = 3.141592653589793 / 180.0;
        if (zoom <= 0.0) zoom = 1.0;
        cs.zoom = zoom;
        cs.fstop = fstopN > 0.0 ? fstopN : 0.0;
        double focalMM;
        if (lensMM > 0.0) focalMM = lensMM;
        else { double th = std::tan(0.5 * fovDeg * DEG); focalMM = (th > 1e-9) ? hmm / (2.0 * th) : 0.0; }
        focalMM *= zoom;
        cs.focal = focalMM / 1000.0;
        // fov follows the (zoomed) focal length when a lens/zoom is in play; otherwise it
        // stays the authored base fov.
        if (lensMM > 0.0 || zoom != 1.0)
            cs.fov = (focalMM > 1e-9) ? 2.0 * std::atan(hmm / (2.0 * focalMM)) / DEG : fovDeg;
        else
            cs.fov = fovDeg;
        // f-stop: N = f / (2*apertureR) -> apertureR = f / (2N). Overrides any `aperture`
        // radius. Aperture radius is an internal (metre) length.
        if (fstopN > 0.0 && cs.focal > 0.0) cs.aperture = cs.focal / (2.0 * fstopN);
        // Physical-optics camera: when a lens/f-stop is authored, put the film at the real
        // image distance and give the thin lens the true focal length, so the f-number
        // yields correct depth of field in the catch modes (A/C). Thin-lens law
        // 1/so + 1/si = 1/f; focus 0 (or beyond hyperfocal) means infinity -> si = f.
        if ((lensMM > 0.0 || fstopN > 0.0) && cs.focal > 0.0) {
            double f = cs.focal, so = focus_m;
            cs.filmDist_m = (so > f) ? 1.0 / (1.0 / f - 1.0 / so) : f;
            cs.lensF_m    = f;
        }
    }

    // A camera archetype preset: physically-plausible optics for a real camera *type*,
    // filled BEFORE the block's own knobs so any dial (`lens`, `fstop`, `film{size}`)
    // still overrides it — exactly like `material { preset gold }`. One preset serves
    // both worlds: in the finite-lens catch modes (A/C) the sensor size + focal + f-stop
    // give real depth of field; in the pinhole/backward modes (R/B/U) the same sensor +
    // focal still set the correct field of view and the aperture collapses to a point.
    struct CamPreset { double filmW_mm = 0, filmH_mm = 0, lensMM = 0, fstop = 0; };

    // Resolve a camera archetype name -> CamPreset. Names are normalised (lowercased,
    // spaces/underscores/hyphens stripped) so `vintage-slr`, `vintage slr`, `vintageslr`
    // all match. Specs are drawn from the reference archetypes in `cameras/`. Returns
    // false for an unknown name.
    static bool resolveCameraPreset(const std::string& raw, CamPreset& p) {
        std::string k;
        for (char c : raw) { if (c==' '||c=='_'||c=='-') continue; k += (char)std::tolower((unsigned char)c); }
        // cinema: Blackmagic-style cine ("35 T2.1", "4K") — Super35, 35mm, ~T2.1.
        if (k=="cinema"||k=="cine"||k=="cinemacamera")      { p={24.6,13.8,35.0,2.1}; return true; }
        // pocket: Sony RX0-style rugged compact — 1" sensor, ~24mm-equiv wide, deep DOF.
        if (k=="pocket"||k=="compact"||k=="pocketcamera")   { p={13.2, 8.8, 8.8,4.0}; return true; }
        // portable: full-frame mirrorless with a bright ~35mm prime.
        if (k=="portable"||k=="mirrorless"||k=="portablecamera") { p={36.0,24.0,35.0,1.8}; return true; }
        // vintage: purple folding rangefinder (FED/Zorki) — 35mm film, ~50mm, collapsible.
        if (k=="vintage"||k=="rangefinder"||k=="vintagecamera")  { p={36.0,24.0,50.0,3.5}; return true; }
        // vintage-slr: classic 35mm SLR with a fast 50mm normal.
        if (k=="vintageslr"||k=="slr"||k=="vintageslrcamera")    { p={36.0,24.0,50.0,1.4}; return true; }
        return false;
    }

    // Read the film sub-block + photographic exposure/f-stop/lens controls shared by
    // `camera` and `camera_path`, and resolve the film size (named format or explicit
    // mm), the focal length (from `lens <mm>` or `fov_y`), the f-stop -> aperture
    // radius, the physical-optics film distance, and the manual exposure multiplier.
    // `cs.fov` must already be set. Returns false only on an unknown film format.
    bool readFilmExposure(const Block& b, CamSpec& cs) {
        // Camera archetype preset (`preset <name>`) fills default optics first, so the
        // block's own knobs below override it. Applies to camera/path/orbit/curve alike.
        CamPreset preset;
        bool hasPreset = false;
        {
            std::string pn = strOf(b, "preset");
            if (!pn.empty()) {
                if (!resolveCameraPreset(pn, preset)) {
                    fail("unknown camera preset '" + pn + "' (cinema, pocket, portable, "
                         "vintage, vintage-slr)");
                    return false;
                }
                hasPreset = true;
                cs.filmW_mm = preset.filmW_mm; cs.filmH_mm = preset.filmH_mm;
            }
        }
        // Motion blur's shutter interval, in frames about the frame's instant (ROADMAP 11).
        cs.shutterOpen  = dblOf(b, "shutter_open", 0.0);
        cs.shutterClose = dblOf(b, "shutter_close", 0.0);
        if (cs.shutterClose < cs.shutterOpen) {
            fail("camera '" + cs.name + "': `shutter_close` comes before `shutter_open`");
            return false;
        }
        const Stmt* film = find(b, "film");
        if (film && film->val.block) {
            const Block& fb = *film->val.block;
            const Stmt* r = find(fb, "res");
            if (r && !r->val.words.empty()) {
                cs.res  = (int)num(*r, 0);
                // `res W H` gives a non-square film; `res W` stays square (resY=W).
                cs.resY = (r->val.words.size() >= 2) ? (int)num(*r, 1) : cs.res;
            }
            // Named sensor/film format -> physical size in mm (e.g. `format full-frame`,
            // `format medium-format`, `format 4x5`). Words are joined so a spaced
            // "medium format" also works. An explicit `size w h` below overrides it.
            const Stmt* fmt = find(fb, "format");
            if (fmt && !fmt->val.words.empty()) {
                std::string joined;
                for (const auto& w : fmt->val.words) joined += w;
                double fw = 0.0, fh = 0.0;
                if (!filmFormatMM(joined, fw, fh)) {
                    fail("unknown film format '" + joined + "' (try: full-frame, aps-c, "
                         "micro-four-thirds, super35, medium-format, 6x6, 6x7, large-format, 4x5, 8x10)");
                    return false;
                }
                cs.filmW_mm = fw; cs.filmH_mm = fh;
            }
            const Stmt* sz = find(fb, "size");     // explicit physical sensor, millimetres
            if (sz && sz->val.words.size() >= 2) {
                cs.filmW_mm = num(*sz, 0);
                cs.filmH_mm = num(*sz, 1);
            }
            cs.iso      = dblOf(fb, "iso", 0.0);
            cs.shutter  = dblOf(fb, "shutter", 0.0);
            cs.exposure = dblOf(fb, "exposure", 0.0);
            // The tone map's highlight shoulder: a knee in (0, 1), or `off` (1 is off too).
            if (const Stmt* sh = find(fb, "shoulder")) {
                const std::string w = sh->val.words.empty() ? std::string() : sh->val.words[0];
                const double k = (w == "off") ? 1.0 : w.empty() ? 0.0 : num(*sh, 0);
                if (!err.empty()) return false;
                if (sh->val.words.size() != 1 || !toneShoulderKneeOk(k)) {
                    std::string ws;
                    for (const std::string& x : sh->val.words) ws += " " + x;
                    fail("camera '" + cs.name + "': `film { shoulder" + ws + " }` on line " +
                         std::to_string(sh->line) + ": the shoulder is a knee above 0 and below 1 "
                         "(0.9 is the default), or `off`");
                    return false;
                }
                cs.shoulder = k;
            }
        }
        // Focal length. Photographers pick a lens (mm) far more often than a fov, so
        // `lens <mm>` is honoured first: fov_y = 2*atan(filmH/(2*focal)) (overrides any
        // fov_y). Otherwise derive the focal length from fov_y and the film height:
        // fov_y = 2*atan(filmH/(2f)) -> f = filmH / (2 tan(fov/2)). Fall back to a 35mm
        // full-frame 24mm height when no physical size is authored.
        double hmm = (cs.filmH_mm > 0.0) ? cs.filmH_mm : 24.0;
        // `lens`/`fstop` default to the archetype preset's values when one is named, so
        // the preset supplies focal length + aperture unless the block overrides them.
        const Stmt* lensV = findValue(b, "lens");          // `lens <mm>`, not a `lens { }` block
        double lensMM = (lensV && !lensV->val.words.empty()) ? num(*lensV, 0)
                                                             : (hasPreset ? preset.lensMM : 0.0);   // focal length in mm
        // `zoom <x>` multiplies the focal length (x>1 = tele/narrower fov; x<1 = wider).
        // It is the animatable "zoom ring" and composes on top of `lens`/`fov_y`.
        double zoom  = dblOf(b, "zoom", 1.0);
        double fstop = dblOf(b, "fstop", hasPreset ? preset.fstop : 0.0);
        // Resolve focal/fov/aperture/film-distance. cs.focus is already in metres (Len-scaled).
        deriveCameraOptics(cs, cs.fov, lensMM, zoom, fstop, hmm, cs.focus);
        // Manual exposure multiplier (see CamSpec). Active iff any control authored.
        if (cs.exposure > 0.0 || cs.iso > 0.0 || cs.shutter > 0.0) {
            double base = (cs.exposure > 0.0) ? cs.exposure : 1.0;
            double isoF = (cs.iso     > 0.0) ? cs.iso / 100.0 : 1.0;
            double shF  = (cs.shutter > 0.0) ? cs.shutter     : 1.0;
            cs.exposureMul = base * isoF * shF;
        }
        return true;
    }

    // Parse a camera's lens projection: `projection <name>` or the `fisheye [type]`
    // shorthand (bare `fisheye` -> equisolid, the common consumer default).
    bool readProjection(const Block& b, CamSpec& cs) {
        const Stmt* pj = find(b, "projection");
        const Stmt* fe = find(b, "fisheye");
        if (pj && !pj->val.words.empty()) {
            int p = projectionFromName(pj->val.words[0]);
            if (p < 0) { fail("unknown projection '" + pj->val.words[0] + "' (rectilinear, "
                              "equidistant/fisheye, equisolid, stereographic, orthographic)"); return false; }
            cs.projection = p;
        } else if (fe) {
            int p = fe->val.words.empty() ? CAM_EQUISOLID : projectionFromName(fe->val.words[0]);
            if (p < 0) { fail("unknown fisheye type '" + fe->val.words[0] + "' (equidistant, "
                              "equisolid, stereographic, orthographic)"); return false; }
            cs.projection = p;
        }
        return true;
    }

    // A lens surface's `ior` word: a glass name (`glass:BK7`, `BK7`, `SF10`, `flint`, ... -> its
    // Sellmeier dispersion; quoted, since an unquoted word ends the value), or a number: 0 means
    // air, as in pbrt's lens files, whose stop rows carry it, and anything else must be at least
    // 1. False otherwise: a mistyped glass name would read as index 0 and black the render out,
    // and an index below 1 (0.67 for 1.67) would clip most rays by total internal reflection.
    static bool lensIorOf(const std::string& raw, Spectrum& out) {
        std::string name = raw;
        if (name.rfind("glass:", 0) == 0) name = name.substr(6);
        if (resolveGlassIor(name, out)) return true;
        char* end = nullptr;
        const double v = std::strtod(raw.c_str(), &end);
        if (end == raw.c_str() || *end != '\0' || !std::isfinite(v) || (v != 0.0 && v < 1.0)) return false;
        out = iorConstant(v == 0.0 ? 1.0 : v);
        return true;
    }

    // Parse an optional physical lens: `lens { preset <name> | surface <r> <t> <ior>
    // <semi_ap> [stop] ... | focal <mm> fstop <N> glass <name> }`. Radii/thicknesses/
    // apertures are millimetres (the lens's own units). Builds the LensSystem, sets
    // the sensor size from the camera film, and autofocuses at `cs.focus`.
    bool readLens(const Block& b, CamSpec& cs) {
        const Stmt* ls = findBlock(b, "lens");
        if (!ls) return true;                      // no lens block (a scalar `lens <mm>` is readFilmExposure's)
        const Block& lb = *ls->val.block;

        double focalMM = (cs.focal > 0.0) ? cs.focal * 1000.0 : 50.0;
        focalMM = dblOf(lb, "focal", focalMM);
        if (!(focalMM > 0.0)) {
            fail("camera '" + cs.name + "' lens: `focal` must be a positive length in mm");
            return false;
        }
        double fstop = dblOf(lb, "fstop", 0.0);
        if (fstop <= 0.0) fstop = dblOf(b, "fstop", 0.0);
        const bool fstopGiven = fstop > 0.0;     // a published preset otherwise keeps its own opening
        if (fstop <= 0.0) fstop = 2.8;
        std::string glassName = strOf(lb, "glass", "BK7");

        auto sys = std::make_shared<LensSystem>();
        // 1) explicit surfaces take priority (paste any real prescription).
        //
        // The radius is read in the convention every prescription is published in (pbrt lens
        // files, Zemax tables, patents): positive when the centre of curvature lies on the
        // SENSOR side of the surface, so a front element convex toward the scene has R > 0.
        // LensSystem's frame runs +z toward the scene and puts the centre at vertex + radius,
        // the opposite sign, so it is negated here (as makeSinglet/makeAchromat negate theirs).
        //
        // A trailing `stop` ends the value (the grammar ends a value at a plain word), so it
        // arrives as a statement of its own right after its surface.
        int nSurf = 0;
        const Stmt* prev = nullptr;
        for (const auto& s : lb.stmts) {
            const Stmt* before = prev;
            prev = &s;
            if (s.key == "stop") {
                s.used = true;
                if (!before || before->key != "surface" || sys->surf.empty()) {
                    fail("camera '" + cs.name + "' lens: `stop` must follow the `surface` it marks");
                    return false;
                }
                sys->surf.back().isStop = true;
                continue;
            }
            if (s.key != "surface") continue;
            s.used = true;
            const auto& wds = s.val.words;
            if (wds.size() < 4) { fail("camera '" + cs.name + "' lens: `surface` needs "
                                       "<radius_mm> <thickness_mm> <ior> <semi_aperture_mm> [stop] "
                                       "(a glass name in the ior column must be quoted: \"BK7\")"); return false; }
            LensSurface e;
            const double r = num(s, 0);
            e.radius    = (r == 0.0) ? 0.0 : -r;            // 0 = planar (a stop or a flat)
            e.thickness = num(s, 1);
            if (!lensIorOf(wds[2], e.ior)) {
                fail("camera '" + cs.name + "' lens: surface ior '" + wds[2] + "' is neither a "
                     "glass name (quote it: \"BK7\") nor a number that is 0 (air) or at least 1");
                return false;
            }
            e.aperture  = num(s, 3);
            if (wds.size() >= 5 && wds[4] == "stop") { e.isStop = true; }   // a quoted "stop"
            sys->surf.push_back(e);
            ++nSurf;
        }
        if (nSurf > 0) {
            sys->finalize();
            sys->name = "custom";
            // The convention changed in 0.394.3 (known-issues.md LENS-SURFACE-SIGN), so a scene
            // written against the old reader now renders a different lens: say which is in use.
            std::printf("[ftsl] camera '%s' lens: %d surfaces, radii read as published (pbrt, Zemax, "
                        "patents): positive = centre of curvature on the sensor side. Before 0.394.3 the "
                        "sign was the opposite.\n", cs.name.c_str(), nSurf);
            if (find(lb, "preset") || find(lb, "glass") || find(lb, "focal") || find(lb, "fstop"))
                std::printf("[ftsl] camera '%s' lens: the `surface` lines are the lens; its preset, "
                            "glass, focal and fstop keys have no effect\n", cs.name.c_str());
        } else {
            // 2) a named preset (lens.h resolveLensPreset), else default to an achromatic
            //    doublet at the derived focal length + f-number.
            std::string preset = strOf(lb, "preset", "");
            const std::string canon = lensPresetName(preset);
            const bool singlet = (canon == "singlet");
            const bool published = lensPresetIsPublished(canon);
            if (singlet) {
                Spectrum g;
                if (!resolveGlassIor((glassName.rfind("glass:",0)==0?glassName.substr(6):glassName), g)) {
                    if (find(lb, "glass"))
                        std::printf("[ftsl] camera '%s' lens: unknown glass '%s', the singlet uses BK7\n",
                                    cs.name.c_str(), glassName.c_str());
                    g = defaultGlass("BK7");
                }
                *sys = makeSinglet(focalMM, fstop, g);
            } else if (!preset.empty()) {
                // A published prescription (dgauss, telephoto, wide, fisheye) keeps its own focal
                // length without a `focal` of its own -- not the one the camera's field of view
                // implies, which the formula-built achromat follows -- and its own full opening
                // without an `fstop`.
                const double f = (published && !find(lb, "focal")) ? 0.0 : focalMM;
                const double n = (published && !fstopGiven) ? 0.0 : fstop;
                if (!resolveLensPreset(preset, f, n, *sys)) {
                    fail("camera '" + cs.name + "' lens: unknown preset '" + preset +
                         "' (singlet/biconvex, achromat/doublet, dgauss/doublegauss, telephoto, wide, "
                         "fisheye)");
                    return false;
                }
                // The camera keys that choose a focal length for every other camera -- fov_y,
                // zoom, a scalar `lens <mm>`, an archetype preset -- do not size a real
                // prescription. Say so when the scene wrote one that asks for another.
                if (published && !find(lb, "focal")) {
                    std::string keys;
                    int nKeys = 0;
                    const double fov = dblOf(b, "fov_y", 0.0);
                    const bool fovFocal = cs.projection == CAM_RECTILINEAR && fov > 0.0 && fov < 179.0;
                    for (const char* k : {"fov_y", "zoom", "preset"})
                        if (find(b, k) && (std::strcmp(k, "fov_y") != 0 || fovFocal))
                            keys += std::string(nKeys++ ? ", `" : "`") + k + "`";
                    if (findValue(b, "lens")) keys += nKeys++ ? ", `lens`" : "`lens`";
                    const double fOwn = sys->focalLengthMM();
                    if (nKeys > 0 && cs.focal > 0.0 && std::isfinite(focalMM) && focalMM >= 0.1 && fOwn > 0.0 &&
                        std::fabs(fOwn / focalMM - 1.0) > 0.01)
                        std::printf("[ftsl] camera '%s' lens: preset '%s' keeps its own %.1f mm focal length; the "
                                    "camera's %s %s for %.1f mm, which a real prescription takes only as `focal "
                                    "%.1f` in its lens block\n", cs.name.c_str(), preset.c_str(), fOwn, keys.c_str(),
                                    nKeys == 1 ? "asks" : "ask", focalMM, focalMM);
                }
            } else {
                *sys = makeAchromat(focalMM, fstop, defaultGlass("BK7"), defaultGlass("SF10"));
            }
            if (sys->surf.empty()) {
                fail("camera '" + cs.name + "' lens: an achromat needs two glasses of different "
                     "dispersion"); return false;
            }
            // Only the singlet is built from the `glass` given; the achromat's BK7/SF10 and the
            // published lenses' indices are part of their designs.
            if (!singlet && find(lb, "glass"))
                std::printf("[ftsl] camera '%s' lens: `glass` has no effect on preset '%s' (only the "
                            "singlet takes one)\n", cs.name.c_str(), preset.empty() ? "achromat" : preset.c_str());
            // Every preset's stop is sized so the lens lets in the f-number asked (tracedFNumber).
            // It can still fall short: a published lens opens no wider than its design (the
            // double Gauss's f/2.02), and a fast simple lens's aberrations can narrow the beam
            // below it at any stop size. Say so when the traced opening is more than 2% off what
            // was asked (a published lens asked for nothing is at its own opening).
            const double nTr = sys->tracedFNumber();
            const bool asked = fstopGiven || !published;
            if (asked && nTr > 0.0 && std::fabs(nTr / fstop - 1.0) > 0.02)
                std::printf("[ftsl] camera '%s' lens: preset '%s' lets in an f/%.2f beam, not the f/%.2f asked for "
                            "(its widest opening, or a fast lens's aberration)\n", cs.name.c_str(),
                            preset.empty() ? "achromat" : preset.c_str(), nTr, fstop);
        }
        // Sensor size from the camera film (default full-frame 36x24 mm).
        sys->filmW_mm = (cs.filmW_mm > 0.0) ? cs.filmW_mm : 36.0;
        sys->filmH_mm = (cs.filmH_mm > 0.0) ? cs.filmH_mm : 24.0;
        sys->focusAt(cs.focus);                    // cs.focus is metres (0 => infinity)
        cs.lens = sys;
        return true;
    }

    // ---- camera ----
    // A camera's `motion { key { eye ... look_at ... up ... fov_y ... focus ... fstop ... aperture
    // ... } ... }`: its pose and its thin lens at keys spread evenly over the scene's
    // motion_interval (ROADMAP 11), each blended linearly to the next. What a key leaves out is the
    // camera's own statement. The camera's own pose becomes the keys' at the frame's instant (its
    // lens too, in main.cpp); `keyFov` says which keys gave a fov_y of their own, `keyLens` what
    // each set of the lens (keyCameraLens).
    // A keyed camera's pose `frames` from the instant: an estimate of the neighbouring frame's, for
    // motion vectors. From the interval's end on that side (or the other, when the interval stops
    // at the instant): when `frames` is a whole number n of that end's time, the camera's rigid
    // move from the instant to it repeated n times -- exact for a steady move, an orbit's turn
    // included -- and otherwise carried linearly past it; its fov linearly either way.
    static CameraPose posePastKeys(const CameraMotion& m, double frames) {
        const CameraPose now = m.at(0.0);
        double end = frames < 0.0 ? m.a : m.b;
        if (end == 0.0) end = frames < 0.0 ? m.b : m.a;
        if (end == 0.0) return now;
        const CameraPose e = m.at(end);
        const double f = frames / end, n = std::round(f);
        if (std::fabs(n) >= 1.0 && std::fabs(n) <= 16.0 && std::fabs(f - n) < 1e-9) {
            // The camera's frame (right, up, forward) at a pose, and the rigid move between two.
            const auto axes = [](const CameraPose& p, Vec3 (&ax)[3]) {
                ax[2] = normalize(p.look - p.eye);
                ax[0] = normalize(cross(ax[2], p.up));
                ax[1] = cross(ax[0], ax[2]);
            };
            Vec3 a0[3], a1[3];
            axes(now, a0);
            axes(e, a1);
            // R takes a0 to a1: R v = sum_k a1[k] (a0[k] . v)
            const auto rot = [&](const Vec3& v) {
                return a1[0] * dot(a0[0], v) + a1[1] * dot(a0[1], v) + a1[2] * dot(a0[2], v);
            };
            // R^-1 v = sum_k a0[k] (a1[k] . v): the move back, for a negative n
            const auto unrot = [&](const Vec3& v) {
                return a0[0] * dot(a1[0], v) + a0[1] * dot(a1[1], v) + a0[2] * dot(a1[2], v);
            };
            CameraPose p = now;
            for (int i = 0; i < (int)std::fabs(n); ++i) {
                if (n > 0.0) {
                    p.eye = rot(p.eye - now.eye) + e.eye;   // the move that took now to e, from p
                    p.look = rot(p.look - now.eye) + e.eye;
                    p.up = rot(p.up);
                } else {
                    p.eye = unrot(p.eye - e.eye) + now.eye;   // ... and back
                    p.look = unrot(p.look - e.eye) + now.eye;
                    p.up = unrot(p.up);
                }
            }
            p.fovY = now.fovY + (e.fovY - now.fovY) * f;
            return p;
        }
        return CameraPose{now.eye + (e.eye - now.eye) * f, now.look + (e.look - now.look) * f,
                          now.up + (e.up - now.up) * f, now.fovY + (e.fovY - now.fovY) * f};
    }
    // Whether any of `keys` differs from the first: keys that all agree are a camera standing still
    // (no motion, so nothing it renders asks for a time).
    static bool posesMove(const std::vector<CameraPose>& keys) {
        for (const CameraPose& p : keys) {
            const CameraPose& q = keys[0];
            if (p.eye.x != q.eye.x || p.eye.y != q.eye.y || p.eye.z != q.eye.z ||
                p.look.x != q.look.x || p.look.y != q.look.y || p.look.z != q.look.z ||
                p.up.x != q.up.x || p.up.y != q.up.y || p.up.z != q.up.z || p.fovY != q.fovY ||
                (p.lensKeyed && lensDiffers(p.lens, q.lens)))
                return true;
        }
        return false;
    }
    // What a camera motion key sets of the thin lens: each of its focus, f-number and aperture
    // radius, or the camera's own where it is silent (has* false).
    struct KeyLens {
        bool hasFocus = false, hasFstop = false, hasAperture = false;
        double focus = 0.0, fstop = 0.0, aperture = 0.0;
        bool any() const { return hasFocus || hasFstop || hasAperture; }
    };
    // A camera's `motion` keys (readCameraMotion's) once its lens is resolved: each key's thin lens
    // (CameraPose::lens), from `keyLens` over the camera's own, when the lens changes over the keys
    // -- a key racking its focus, f-number or aperture, or a key's fov zooming a physical-optics
    // camera, whose aperture and film distance follow the focal length. Keys that all agree on a
    // lens the camera does not have give the camera theirs (applyThinLensTo), as their pose is. False
    // (the camera refused) where a key sets what the camera's lens does not let it.
    bool keyCameraLens(CamSpec& cs, CameraMotion& m, const std::vector<KeyLens>& keyLens) {
        const std::string who = "camera '" + cs.name + "': a motion key's ";
        const ThinLens own = cs.thinLens();
        bool any = false;
        for (const KeyLens& k : keyLens) any = any || k.any();
        if (any && cs.lens) {
            fail(who + "`focus`, `fstop` or `aperture` cannot change a camera with a `lens { }` block");
            return false;
        }
        std::vector<ThinLens> lenses;
        for (size_t i = 0; i < m.keys.size(); ++i) {
            const KeyLens& k = keyLens[i];
            ThinLens t = own;
            if (k.hasFstop) {
                // A key that leaves its f-number out keeps the camera's, so the camera needs one:
                // an f-number of 0 is no f-number at all (the aperture is its radius), which no
                // blend can pass through.
                if (!(own.fstop > 0.0) || !(k.fstop > 0.0)) {
                    fail(who + "`fstop` needs a positive f-number, on a camera with an `fstop` of its own");
                    return false;
                }
                t.fstop = k.fstop;
            }
            if (k.hasAperture) {
                if (own.fstop > 0.0 || k.aperture < 0.0) {
                    fail(who + "`aperture` needs a radius of 0 or more, on a camera no `fstop` sets "
                               "the aperture of");
                    return false;
                }
                t.aperture = k.aperture;
            }
            if (k.hasFocus) {
                if (k.focus < 0.0) { fail(who + "`focus` cannot be negative"); return false; }
                t.focus = k.focus;
            }
            lenses.push_back(t);
        }
        // A camera without a physical lens takes focus 0 for no lens at all, a camera obscura,
        // which no blend toward a focus reaches; a physical one takes it for infinity, which the
        // diopter blend does (lerpLens).
        if (!own.physical) {
            bool none = false, some = false;
            for (const ThinLens& t : lenses) { none = none || !(t.focus > 0.0); some = some || t.focus > 0.0; }
            if (none && some) {
                fail(who + "`focus` cannot blend with a key whose focus is 0, which on a camera with no "
                           "`fstop` or `lens <mm>` is no lens at all: give every key, or the camera, a focus");
                return false;
            }
        }
        bool varies = false;   // the lens changes from key to key
        for (size_t i = 0; i < lenses.size(); ++i)
            varies = varies || lensDiffers(lenses[i], lenses[0]) ||
                     (own.physical && m.keys[i].fovY != m.keys[0].fovY);
        if (varies) {
            for (size_t i = 0; i < m.keys.size(); ++i) {
                m.keys[i].lensKeyed = true;
                m.keys[i].lens = lenses[i];
            }
        } else if (lensDiffers(lenses[0], own)) {
            applyThinLensTo(cs, lenses[0]);   // keys that agree: the camera's own lens is theirs
        }
        if (!m.lensKeysAgree()) {
            fail("internal: camera '" + cs.name + "': its motion keys do not share a lens");
            return false;
        }
        return true;
    }
    // A camera spec's thin lens set from the controls `t` at its own fov (Camera::applyThinLens's
    // twin on the spec: deriveCameraOptics' result for those controls).
    static void applyThinLensTo(CamSpec& cs, const ThinLens& t) {
        cs.fstop = t.fstop;
        cs.focus = t.focus;
        if (!t.physical) { cs.aperture = t.aperture; return; }
        const double th = std::tan(0.5 * cs.fov * (3.141592653589793 / 180.0));   // as deriveCameraOptics
        const double f = (th > 1e-9) ? t.filmHmm / (2.0 * th) / 1000.0 : 0.0;
        if (!(f > 0.0)) return;
        cs.focal = f;
        cs.aperture = (t.fstop > 0.0) ? f / (2.0 * t.fstop) : t.aperture;
        cs.filmDist_m = (t.focus > f) ? 1.0 / (1.0 / f - 1.0 / t.focus) : f;
        cs.lensF_m = f;
    }
    bool readCameraMotion(const Block& b, Loaded& L, CamSpec& cs,
                          std::shared_ptr<CameraMotion>& out, std::vector<char>& keyFov,
                          std::vector<KeyLens>& keyLens) {
        const Stmt* mo = find(b, "motion");
        if (!mo) return true;
        const std::string who = "camera '" + cs.name + "': ";
        if (!mo->val.block) { fail(who + "`motion` takes a block of `key { ... }` blocks"); return false; }
        if (!(L.scene.motionB > L.scene.motionA)) {
            fail(who + "a `motion` block needs the scene's `motion_interval a b` (scene { ... })");
            return false;
        }
        auto m = std::make_shared<CameraMotion>();
        m->a = L.scene.motionA; m->b = L.scene.motionB;
        for (const auto& ks : mo->val.block->stmts) {
            if (ks.key != "key" || !ks.val.block) {
                fail(who + "only `key { ... }` blocks belong in `motion`");
                return false;
            }
            ks.used = true;
            const Block& kb = *ks.val.block;
            CameraPose p{cs.eye, cs.look, cs.up, cs.fov};
            Vec3 v;
            if (vec3Of(kb, "eye", v))     p.eye = P(v);
            if (vec3Of(kb, "look_at", v)) p.look = P(v);
            if (vec3Of(kb, "up", v))      p.up = v;          // a direction: unscaled
            keyFov.push_back(find(kb, "fov_y") ? 1 : 0);
            p.fovY = dblOf(kb, "fov_y", cs.fov);
            KeyLens kl;   // lengths: authored units
            if (find(kb, "focus"))    { kl.hasFocus = true;    kl.focus = Len(dblOf(kb, "focus", 0.0)); }
            if (find(kb, "fstop"))    { kl.hasFstop = true;    kl.fstop = dblOf(kb, "fstop", 0.0); }
            if (find(kb, "aperture")) { kl.hasAperture = true; kl.aperture = Len(dblOf(kb, "aperture", 0.0)); }
            keyLens.push_back(kl);
            m->keys.push_back(p);
        }
        if (m->keys.size() < 2) { fail(who + "give `motion` at least two `key` blocks"); return false; }
        const CameraPose now = m->at(0.0);
        cs.eye = now.eye; cs.look = now.look; cs.up = now.up; cs.fov = now.fovY;
        out = std::move(m);   // addCamera drops keys that all agree, once their lenses are known
        return true;
    }

    bool addCamera(const Block& b, Loaded& L) {
        CamSpec cs;
        cs.name = b.name.empty() ? ("cam" + std::to_string(L.cameras.size())) : b.name;
        vec3Of(b, "eye", cs.eye); vec3Of(b, "look_at", cs.look); vec3Of(b, "up", cs.up);
        cs.eye = P(cs.eye); cs.look = P(cs.look);   // up is a direction: unscaled
        cs.fov = dblOf(b, "fov_y", 40.0);
        cs.aperture = Len(dblOf(b, "aperture", 0.02));
        cs.focus = Len(dblOf(b, "focus", 0.0));
        std::shared_ptr<CameraMotion> motion;
        std::vector<char> keyFov;
        std::vector<KeyLens> keyLens;
        if (!readCameraMotion(b, L, cs, motion, keyFov, keyLens)) return false;
        const double fovKeyed = cs.fov;               // the keys' fov_y at the instant
        if (!readFilmExposure(b, cs)) return false;   // film{res,size/format,iso,...}, lens, fstop, zoom
        if (!readProjection(b, cs)) return false;     // projection/fisheye
        if (!readLens(b, cs)) return false;           // optional physical `lens { ... }` block
        if (motion) {
            // A key's fov_y zooms the view; a `lens <mm>`, `zoom` or preset that sets the view
            // itself, or a physical lens, which has a view of its own, would contradict it.
            const bool anyFov = std::find(keyFov.begin(), keyFov.end(), (char)1) != keyFov.end();
            if (anyFov && (cs.fov != fovKeyed || cs.lens)) {
                fail("camera '" + cs.name + "': a motion key's `fov_y` cannot zoom a camera whose "
                     "view its lens sets (`lens <mm>`, `zoom`, a preset or a `lens { }` block)");
                return false;
            }
            // With no key setting it, every key takes the view the camera's statements (a lens
            // among them) resolved to; a key that sets none beside one that does kept the camera's
            // own fov_y when it was read.
            if (!anyFov)
                for (CameraPose& p : motion->keys) p.fovY = cs.fov;
            if (!keyCameraLens(cs, *motion, keyLens)) return false;
            if (posesMove(motion->keys)) {   // keys that all agree: a still camera there
                cs.frameNeighbours = std::make_shared<const std::array<CameraPose, 2>>(
                    std::array<CameraPose, 2>{posePastKeys(*motion, -1.0), posePastKeys(*motion, 1.0)});
                cs.motion = std::move(motion);
            }
        }
        std::string md = strOf(b, "mode");
        if (!md.empty()) cs.mode = normMode(md, L);
        L.cameras.push_back(cs);

        // Mirror the first camera into the flat fields + global mode/res (defaults
        // that the rest of the loader and CLI-override logic still read).
        if (!L.hasCamera) {
            L.camEye = cs.eye; L.camLook = cs.look; L.camUp = cs.up;
            L.camFov = cs.fov; L.camAperture = cs.aperture; L.camFocus = cs.focus;
            if (cs.mode) L.mode = cs.mode;
            if (cs.res > 0) L.res = cs.res;
            L.hasCamera = true;
        }
        return true;
    }

    // A `camera_path` expands into a sequence of CamSpec frames sharing look_at/up/
    // fov_y/mode/aperture/focus/film, with the eye (and optionally look_at) linearly
    // interpolated across keyframes. Grammar (numbers only, so the parser keeps each
    // key on one statement):
    //   camera_path "dolly" {
    //       look_at 0 1 0   up 0 1 0   fov_y 40   mode B   frames 60
    //       film { res 256 256 }
    //       key <t> <ex> <ey> <ez> [<lx> <ly> <lz>]   # >= 2 keys, t in [0,1]
    //       ...
    //   }
    // Frame i (0..frames-1) samples t = i/(frames-1); its output name is
    // "<path><i>" (zero-padded), so the multi-camera loop writes one file per frame.
    // Parse an `exposure_lock [selector]` statement (shared by camera_path/orbit/curve)
    // into the selector fields of `cs`. Returns whether the lock is enabled. The selector
    // words are: (none)/on/true/1/first -> FIRST; off/false/0 -> disabled; average/avg/mean
    // -> AVERAGE; `index N`/`frame N` -> INDEX; `near X Y Z` -> NEAR; anything else (a
    // quoted or bare word) -> CAMERA metering from a separately-defined camera of that name.
    bool parseExposureLock(const Block& b, CamSpec& cs) {
        const Stmt* el = find(b, "exposure_lock");
        if (!el) return false;
        const auto& w = el->val.words;
        // A bare `exposure_lock` (or `on`/`true`/`1`) defaults to metering the AVERAGE of
        // the whole path — a robust choice that won't expose the entire flythrough for one
        // possibly-atypical opening frame. `first` is the explicit "expose for frame 0".
        if (w.empty()) { cs.expLockSel = CamSpec::EXPLOCK_AVERAGE; return true; }
        const std::string v0 = w[0];
        if (isOffWord(v0)) return false;
        if (isOnWord(v0)) {
            cs.expLockSel = CamSpec::EXPLOCK_AVERAGE; return true;
        }
        if (v0 == "first") { cs.expLockSel = CamSpec::EXPLOCK_FIRST; return true; }
        if (v0 == "average" || v0 == "avg" || v0 == "mean") {
            cs.expLockSel = CamSpec::EXPLOCK_AVERAGE; return true;
        }
        if (v0 == "index" || v0 == "frame") {
            cs.expLockSel = CamSpec::EXPLOCK_INDEX;
            cs.expLockIndex = (w.size() >= 2) ? (int)num(*el, 1) : 0;
            return true;
        }
        if (v0 == "near") {
            cs.expLockSel = CamSpec::EXPLOCK_NEAR;
            if (w.size() >= 4) cs.expLockPoint = P(Vec3{num(*el, 1), num(*el, 2), num(*el, 3)});
            else fail("exposure_lock near needs: near X Y Z");
            return true;
        }
        if (v0 == "camera" || v0 == "cam") {
            // Explicit `exposure_lock camera "name"` — the name follows the keyword.
            if (w.size() >= 2) { cs.expLockSel = CamSpec::EXPLOCK_CAMERA; cs.expLockCam = w[1]; return true; }
            fail("exposure_lock camera needs a name: exposure_lock camera \"name\" "
                 "(or just exposure_lock \"name\")");
            return true;
        }
        cs.expLockSel = CamSpec::EXPLOCK_CAMERA;   // a camera name given directly (quoted or bare)
        cs.expLockCam = v0;
        return true;
    }

    // A path frame's shutter blurs along its path (ROADMAP 11): each frame from `first` on whose
    // shutter is open gets keys at times spread over its shutter, from a uniform Catmull-Rom
    // through the frames' own poses (a frame apart in time: frame i + t is t frames past frame
    // i), held at the ends of an open path and wrapped round a `closed` one. Each stretch between
    // keys is at most an eighth of a frame long; an instantaneous shutter has one key.
    void keyPathFrames(Loaded& L, size_t first, bool closed) {
        const long long n = (long long)(L.cameras.size() - first);
        if (n < 2) return;
        // Whether the frames' thin lens changes along the path (a camera_curve's fstop_at, focus_at
        // or zoom_at; a physical-optics camera's fov, whose focal length the aperture follows):
        // then each pose carries its frame's (CameraPose::lens), else none does.
        bool lensVaries = false;
        {
            const CamSpec& c0 = L.cameras[first];
            const ThinLens t0 = c0.thinLens();
            for (long long j = 1; j < n && !lensVaries; ++j) {
                const CamSpec& c = L.cameras[first + (size_t)j];
                lensVaries = lensDiffers(c.thinLens(), t0) || (t0.physical && c.fov != c0.fov);
            }
        }
        // Frame j's own pose: wrapped round a closed path, held at an open one's ends.
        auto poseOf = [&](long long j) {
            j = closed ? ((j % n) + n) % n : std::min(std::max(j, 0LL), n - 1);
            const CamSpec& c = L.cameras[first + (size_t)j];
            CameraPose p{c.eye, c.look, c.up, c.fov};
            if (lensVaries) { p.lensKeyed = true; p.lens = c.thinLens(); }
            return p;
        };
        // Every frame's neighbours, for motion vectors (Camera::frameNeighbours), shutter or not:
        // an open path's ends neighbour themselves.
        for (long long i = 0; i < n; ++i)
            L.cameras[first + (size_t)i].frameNeighbours = std::make_shared<const std::array<CameraPose, 2>>(
                std::array<CameraPose, 2>{poseOf(i - 1), poseOf(i + 1)});
        auto cr = [](double p0, double p1, double p2, double p3, double f) {
            return 0.5 * (2.0 * p1 + (p2 - p0) * f + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f * f +
                          (3.0 * p1 - p0 - 3.0 * p2 + p3) * f * f * f);
        };
        auto crV = [&](const Vec3& a, const Vec3& b2, const Vec3& c, const Vec3& d, double f) {
            return Vec3{cr(a.x, b2.x, c.x, d.x, f), cr(a.y, b2.y, c.y, d.y, f), cr(a.z, b2.z, c.z, d.z, f)};
        };
        auto poseAtFrame = [&](double x) {
            if (!closed) x = std::min(std::max(x, 0.0), (double)(n - 1));
            const double fl = std::floor(x);
            const long long j = (long long)fl;
            const double f = x - fl;
            const CameraPose a = poseOf(j - 1), b2 = poseOf(j), c = poseOf(j + 1), d = poseOf(j + 2);
            CameraPose p{crV(a.eye, b2.eye, c.eye, d.eye, f), crV(a.look, b2.look, c.look, d.look, f),
                         crV(a.up, b2.up, c.up, d.up, f), cr(a.fovY, b2.fovY, c.fovY, d.fovY, f)};
            if (lensVaries) {
                // between the two frames alone (lerpLens): a spline could carry an f-number past zero
                p.lensKeyed = true;
                p.lens = lerpLens(b2.lens, c.lens, f);
            }
            return p;
        };
        for (long long i = 0; i < n; ++i) {
            CamSpec& cs = L.cameras[first + (size_t)i];
            if (cs.shutterOpen == 0.0 && cs.shutterClose == 0.0) continue;   // the instant only
            auto m = std::make_shared<CameraMotion>();
            m->a = cs.shutterOpen; m->b = cs.shutterClose;
            const double span = cs.shutterClose - cs.shutterOpen;
            const int K = span > 0.0 ? std::min(65, std::max(3, (int)std::ceil(span * 8.0) + 1)) : 1;
            for (int k = 0; k < K; ++k)
                m->keys.push_back(poseAtFrame((double)i + (K == 1 ? cs.shutterOpen
                                                                : cs.shutterOpen + span * k / (K - 1))));
            // A path that holds still over this frame's shutter is no motion, unless its one key
            // is an instantaneous shutter away from the instant (a sharp frame at another time).
            if (K > 1 ? posesMove(m->keys) : cs.shutterOpen != 0.0) cs.motion = std::move(m);
        }
    }

    bool addCameraPath(const Block& b, Loaded& L) {
        std::string base = b.name.empty() ? ("path" + std::to_string(L.cameras.size())) : b.name;
        CamSpec shared;
        vec3Of(b, "look_at", shared.look); vec3Of(b, "up", shared.up);
        shared.look = P(shared.look);
        shared.fov = dblOf(b, "fov_y", 40.0);
        shared.aperture = Len(dblOf(b, "aperture", 0.02));
        shared.focus = Len(dblOf(b, "focus", 0.0));
        std::string md = strOf(b, "mode"); if (!md.empty()) shared.mode = normMode(md, L);
        shared.fps = dblOf(b, "fps", 0.0);   // playback hint for the flyby (0 = inherit scene default)
        if (!readFilmExposure(b, shared)) return false;   // film{res,size/format,...}, lens, fstop, zoom
        if (!readProjection(b, shared)) return false;     // projection/fisheye
        int frames = (int)dblOf(b, "frames", 0.0);
        if (frames < 1) { fail("camera_path '" + base + "' needs frames >= 1"); return false; }

        // Dolly-zoom (Vertigo) mode: hold the subject's on-screen size constant by
        // trading fov against distance. The subject is each frame's look_at point;
        // the reference size is anchored on the first frame. Enabled by a bare
        // `dolly_zoom` (or `dolly_zoom on`); `off`/`false`/`0` disables.
        bool dolly = false;
        if (const Stmt* dz = find(b, "dolly_zoom")) {
            if (dz->val.words.empty()) dolly = true;
            else { const std::string& v = dz->val.words[0]; dolly = !(v=="off"||v=="false"||v=="0"); }
        }
        const double DEG = 3.141592653589793 / 180.0;

        // Exposure-lock: a bare `exposure_lock` (or a selector — see parseExposureLock)
        // makes every frame of this path share ONE auto-exposure anchor (no flicker);
        // `off`/`false`/`0` disables (the default). The selector fields land on `shared`
        // so they copy into every frame's CamSpec. The group id is this path's starting
        // index in L.cameras — unique because paths occupy disjoint contiguous ranges.
        bool pathLock = parseExposureLock(b, shared);
        const int pathGroup = (int)L.cameras.size();

        // Collect keyframes (t, eye, optional look_at, optional fov), sorted by t.
        // Field count disambiguates: 4=t,eye  5=t,eye,fov  7=t,eye,look  8=t,eye,look,fov.
        struct Key { double t; Vec3 eye, look; bool hasLook; double fov; };
        std::vector<Key> keys;
        for (const auto& s : b.stmts) {
            if (s.key != "key") continue;
            s.used = true;
            const auto& w = s.val.words;
            size_t n = w.size();
            if (n != 4 && n != 5 && n != 7 && n != 8) {
                fail("camera_path key needs: t ex ey ez [lx ly lz] [fov_deg]"); return false;
            }
            Key k;
            k.t = num(s, 0);
            k.eye = P(Vec3{num(s, 1), num(s, 2), num(s, 3)});
            k.hasLook = (n >= 7);
            k.look = k.hasLook ? P(Vec3{num(s, 4), num(s, 5), num(s, 6)}) : shared.look;
            k.fov = shared.fov;                        // default: the shared/path fov
            if (n == 5) k.fov = num(s, 4);             // t,eye,fov
            else if (n == 8) k.fov = num(s, 7);        // t,eye,look,fov
            keys.push_back(k);
        }
        if (keys.size() < 2) { fail("camera_path '" + base + "' needs >= 2 keys"); return false; }
        std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b2){ return a.t < b2.t; });

        double refHalf = -1.0;   // dolly-zoom reference: dist * tan(fov/2), set on frame 0
        int pad = 1; for (int f = frames - 1; f >= 10; f /= 10) ++pad;   // zero-pad width
        for (int i = 0; i < frames; ++i) {
            double t = (frames == 1) ? keys.front().t : keys.front().t +
                       (keys.back().t - keys.front().t) * ((double)i / (frames - 1));
            // Piecewise-linear lookup of the bracketing keyframes for this t.
            const Key* a = &keys.front(); const Key* c = &keys.back();
            for (size_t j = 0 ; j + 1 < keys.size(); ++j)
                if (t >= keys[j].t && t <= keys[j + 1].t) { a = &keys[j]; c = &keys[j + 1]; break; }
            double span = c->t - a->t;
            double f = (span > 1e-12) ? (t - a->t) / span : 0.0;
            CamSpec cs = shared;
            cs.eye  = a->eye  + (c->eye  - a->eye)  * f;
            cs.look = a->look + (c->look - a->look) * f;
            cs.fov  = a->fov  + (c->fov  - a->fov)  * f;   // per-keyframe zoom
            if (dolly) {                                   // override fov to hold subject size
                double di = length(cs.eye - cs.look);
                if (refHalf < 0.0) refHalf = di * std::tan(0.5 * cs.fov * DEG);   // anchor on frame 0
                if (di > 1e-9) cs.fov = 2.0 * std::atan(refHalf / di) / DEG;
            }
            // A physical-optics camera's lens follows the frame's focal length, as a camera_curve's
            // does: its f-number holds, its aperture and film distance change with the zoom.
            if (cs.filmDist_m > 0.0 && cs.fov != shared.fov) applyThinLensTo(cs, cs.thinLens());
            char num5[8]; std::snprintf(num5, sizeof(num5), "%0*d", pad, i);
            cs.name = base + num5;
            cs.pathGroup = pathGroup;
            cs.pathBase  = base;
            cs.exposureLock = pathLock;
            L.cameras.push_back(cs);
            if (!L.hasCamera) {
                L.camEye = cs.eye; L.camLook = cs.look; L.camUp = cs.up;
                L.camFov = cs.fov; L.camAperture = cs.aperture; L.camFocus = cs.focus;
                if (cs.mode) L.mode = cs.mode;
                if (cs.res > 0) L.res = cs.res;
                L.hasCamera = true;
            }
        }
        keyPathFrames(L, (size_t)pathGroup, /*closed*/false);
        return true;
    }

    // A `camera_orbit` expands into N CamSpec frames whose eye rides a circle around a
    // fixed `center` (also the default look_at), producing a turntable / fly-around that
    // stitches straight into an MP4. The circle lies in the plane perpendicular to `axis`
    // (default y -> circle in the xz-plane); `radius` is its radius and `height` offsets
    // the eye along the axis from the centre. The sweep runs `sweep_deg` degrees (default
    // 360) starting at `start_deg`; a full 360 sweep is sampled at i/frames (frame N ==
    // frame 0, so it is NOT duplicated) to make a seamless loop, while a partial sweep
    // spans its endpoints via i/(frames-1). All frames share look_at/up/fov/mode/film/lens.
    // Grammar:
    //   camera_orbit "spin" {
    //       center 0.40 0.37 0.45   radius 0.45   height -0.05   axis y
    //       up 0 1 0   fov_y 58   mode R   frames 120
    //       look_at 0.40 0.37 0.45           # optional, defaults to center
    //       start_deg 0   sweep_deg 360       # optional
    //       exposure_lock                     # optional (flicker-free)
    //       film { res 900 900 }
    //   }
    bool addCameraOrbit(const Block& b, Loaded& L) {
        std::string base = b.name.empty() ? ("orbit" + std::to_string(L.cameras.size())) : b.name;
        CamSpec shared;
        shared.name = base;                       // for readLens's messages; each frame renames its copy
        vec3Of(b, "up", shared.up);
        shared.fov = dblOf(b, "fov_y", 40.0);
        shared.aperture = Len(dblOf(b, "aperture", 0.02));
        shared.focus = Len(dblOf(b, "focus", 0.0));
        std::string md = strOf(b, "mode"); if (!md.empty()) shared.mode = normMode(md, L);
        shared.fps = dblOf(b, "fps", 0.0);   // playback hint for the flyby (0 = inherit scene default)
        if (!readFilmExposure(b, shared)) return false;   // film{res,size/format,...}, lens, fstop, zoom
        if (!readProjection(b, shared)) return false;     // projection/fisheye
        if (!readLens(b, shared)) return false;           // optional physical `lens { ... }` block

        Vec3 center{0, 0, 0};
        if (!vec3Of(b, "center", center)) { fail("camera_orbit '" + base + "' needs a `center`"); return false; }
        center = P(center);
        Vec3 look = center;                               // look_at defaults to the orbit centre
        if (find(b, "look_at")) { Vec3 lv{0,0,0}; vec3Of(b, "look_at", lv); look = P(lv); }
        shared.look = look;

        double radius = Len(dblOf(b, "radius", 0.0));
        if (radius <= 0.0) { fail("camera_orbit '" + base + "' needs radius > 0"); return false; }
        double height = Len(dblOf(b, "height", 0.0));     // offset along the axis from centre
        int frames = (int)dblOf(b, "frames", 0.0);
        if (frames < 1) { fail("camera_orbit '" + base + "' needs frames >= 1"); return false; }
        double startDeg = dblOf(b, "start_deg", 0.0);
        double sweepDeg = dblOf(b, "sweep_deg", 360.0);

        // Orbit axis + an orthonormal basis (U, W) spanning the plane perpendicular to it.
        std::string axisW = strOf(b, "axis", "y");
        Vec3 A = (axisW == "x") ? Vec3{1, 0, 0} : (axisW == "z") ? Vec3{0, 0, 1} : Vec3{0, 1, 0};
        Vec3 ref = (std::fabs(A.y) < 0.9) ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        Vec3 U = normalize(cross(ref, A));
        Vec3 W = normalize(cross(A, U));

        bool pathLock = parseExposureLock(b, shared);
        const int pathGroup = (int)L.cameras.size();
        const double DEG = 3.141592653589793 / 180.0;

        bool fullLoop = std::fabs(std::fabs(sweepDeg) - 360.0) < 1e-6;
        int pad = 1; for (int f = frames - 1; f >= 10; f /= 10) ++pad;   // zero-pad width
        for (int i = 0; i < frames; ++i) {
            double frac = (frames <= 1) ? 0.0
                        : fullLoop    ? ((double)i / frames)
                                      : ((double)i / (frames - 1));
            double ang = (startDeg + sweepDeg * frac) * DEG;
            CamSpec cs = shared;
            cs.eye = center + A * height + (U * std::cos(ang) + W * std::sin(ang)) * radius;
            char num5[8]; std::snprintf(num5, sizeof(num5), "%0*d", pad, i);
            cs.name = base + num5;
            cs.pathGroup = pathGroup;
            cs.pathBase  = base;
            cs.exposureLock = pathLock;
            L.cameras.push_back(cs);
            if (!L.hasCamera) {
                L.camEye = cs.eye; L.camLook = cs.look; L.camUp = cs.up;
                L.camFov = cs.fov; L.camAperture = cs.aperture; L.camFocus = cs.focus;
                if (cs.mode) L.mode = cs.mode;
                if (cs.res > 0) L.res = cs.res;
                L.hasCamera = true;
            }
        }
        keyPathFrames(L, (size_t)pathGroup, fullLoop);
        return true;
    }

    // A `camera_curve` expands into N CamSpec frames whose eye rides a smooth 3D
    // Catmull-Rom spline through the authored `point` control points (the curve passes
    // THROUGH each). Where cameras sit along the curve is set either by a fixed count
    // (`frames N`, uniform arc-length spacing) or by a DENSITY — cameras per unit
    // length — that may itself vary along the curve, giving the camera a "speed": high
    // density = many closely-spaced frames = slow motion through that stretch; low
    // density = fast. `density <rho>` is constant; `density_at <t> <rho>` keyframes it
    // (piecewise-linear over the normalized ARC-LENGTH position t in [0,1]: t=0 the
    // first point, t=1 the last, t=0.5 the half-way mark BY DISTANCE — not by control
    // point index; see the two-pass sampling below for why that distinction bites).
    // The number of cameras placed with local spacing 1/rho follows from
    // integrating rho over arc length; `frames N` (if also given) instead fixes the
    // count and only uses the density to DISTRIBUTE those N cameras. Orientation:
    //   look tangent    (default) — aim along the direction of travel
    //       min_reach <frac>       (default 0.5) fold defence: floor the horizontal reach used
    //                              for pitch so a hairpin/U-turn can't rake the view into the
    //                              ceiling or floor. `0` disables (legacy behaviour).
    //       look_smooth <n>        (default 0/off) Gaussian sigma in frames; temporally smooths
    //                              the look direction so a fold's fast pan is spread out.
    //   look_at x y z             — a fixed target for every frame
    //   look curve + look_point.. — aim at a SECOND Catmull-Rom spline, sampled in step
    // Roll and the lens scalars can be ANIMATED per frame over the normalized timeline
    // t in [0,1] (t=0 first frame, t=1 last), each keyframed by `<name>_at <t> <value>`
    // (piecewise-linear, flat-clamped outside the ends, exactly like `density_at`) or set
    // constant with the bare keyword:
    //   roll <deg> | roll_at t deg      — bank about the view axis (the third orientation DOF)
    //   fov_at t deg                    — animate vertical field of view (a fov "zoom")
    //   zoom_at t x                     — animate the focal-length multiplier
    //   fstop_at t N                    — animate the f-number (aperture / depth of field)
    //   focus_at t dist                 — animate the focus distance (authored units)
    // (Lens PROJECTION / fisheye is a discrete mode, not a continuous track — set it once
    // for the whole flight with `projection`/`fisheye`.) `closed` loops the curve
    // (seamless). Frames share up/mode/film/lens and any un-animated lens scalars.
    // Grammar:
    //   camera_curve "fly" {
    //       point 0 1 3   point 1 1 1   point 2 1 3   point 1 1 5   # >= 2 control points
    //       up 0 1 0   fov_y 50   mode R   frames 90
    //       density 20                       # OR density_at 0 5  density_at 0.5 40  density_at 1 5
    //       look tangent                     # OR look_at 1 1 3   OR look curve + look_point ...
    //       roll_at 0 0   roll_at 0.5 20   roll_at 1 0        # bank into the turn and back
    //       fstop_at 0 8   fstop_at 1 1.4                     # rack the aperture open
    //       focus_at 0 5   focus_at 1 1.5                     # pull focus toward the camera
    //       closed                           # seamless loop (its OWN line — see note below)
    //       exposure_lock                    # freeze frame 0's exposure across all frames
    //       film { res 900 600 }
    //   }
    // NOTE: each value-less flag keyword (`closed`, `exposure_lock`) must be on its OWN
    // line. A statement's value is always the next token, so `closed exposure_lock` parses
    // as `closed` with the *value* "exposure_lock" (the grammar can't tell that apart from
    // `material white`), silently dropping the second flag.
    bool addCameraCurve(const Block& b, Loaded& L) {
        std::string base = b.name.empty() ? ("curve" + std::to_string(L.cameras.size())) : b.name;
        CamSpec shared;
        shared.name = base;                       // for readLens's messages; each frame renames its copy
        vec3Of(b, "up", shared.up);
        shared.fov = dblOf(b, "fov_y", 40.0);
        shared.aperture = Len(dblOf(b, "aperture", 0.02));
        shared.focus = Len(dblOf(b, "focus", 0.0));
        std::string md = strOf(b, "mode"); if (!md.empty()) shared.mode = normMode(md, L);
        shared.fps = dblOf(b, "fps", 0.0);   // playback hint for the flyby (0 = inherit scene default)
        if (!readFilmExposure(b, shared)) return false;   // film{res,size/format,...}, lens, fstop, zoom
        if (!readProjection(b, shared)) return false;     // projection/fisheye
        if (!readLens(b, shared)) return false;           // optional physical `lens { ... }` block

        // Control points (>= 2), in file order; the spline passes through each.
        std::vector<Vec3> pts;
        for (const auto& s : b.stmts) {
            if (s.key != "point") continue;
            s.used = true;
            if (s.val.words.size() < 3) { fail("camera_curve '" + base + "' point needs x y z"); return false; }
            pts.push_back(P(Vec3{num(s, 0), num(s, 1), num(s, 2)}));
        }
        if (pts.size() < 2) { fail("camera_curve '" + base + "' needs >= 2 `point` control points"); return false; }

        bool closed = false;
        if (const Stmt* c = find(b, "closed")) {
            if (c->val.words.empty()) closed = true;
            else { const std::string& v = c->val.words[0]; closed = !(v == "off" || v == "false" || v == "0"); }
        }

        // Spline knot parameterization: `spline uniform|centripetal|chordal` (or a raw
        // alpha number). Default UNIFORM preserves every existing scene bit-for-bit;
        // CENTRIPETAL (alpha 0.5) removes the overshoot/looping that uniform Catmull-Rom
        // produces when waypoints are unevenly spaced -- the fix for a jerky room flight.
        double splineAlpha = 0.0;
        if (const Stmt* sp = find(b, "spline")) {
            if (sp->val.words.empty()) { fail("camera_curve '" + base + "' spline needs: uniform|centripetal|chordal|<alpha>"); return false; }
            const std::string& v = sp->val.words[0];
            if      (v == "uniform")     splineAlpha = 0.0;
            else if (v == "centripetal") splineAlpha = 0.5;
            else if (v == "chordal")     splineAlpha = 1.0;
            else                         splineAlpha = num(*sp, 0);   // raw alpha
            if (splineAlpha < 0.0) splineAlpha = 0.0;
        }

        // Density = cameras per unit LENGTH (1/authored-unit -> 1/metre). `density_at`
        // keyframes it (piecewise-linear over normalized position t in [0,1]); a bare
        // `density` is constant. Either drives BOTH the camera count (integral of rho
        // over the curve) and the local spacing (1/rho).
        struct DKey { double t, rho; };
        std::vector<DKey> dkeys;
        for (const auto& s : b.stmts) {
            if (s.key != "density_at") continue;
            s.used = true;
            if (s.val.words.size() < 2) { fail("camera_curve '" + base + "' density_at needs: <t> <rho>"); return false; }
            dkeys.push_back({num(s, 0), num(s, 1) / L_});
        }
        std::sort(dkeys.begin(), dkeys.end(), [](const DKey& a, const DKey& b2){ return a.t < b2.t; });
        double constDensity = find(b, "density") ? dblOf(b, "density", 0.0) / L_ : -1.0;
        bool haveDensity = !dkeys.empty() || constDensity > 0.0;

        int framesReq = (int)dblOf(b, "frames", 0.0);
        if (framesReq < 1 && !haveDensity) {
            fail("camera_curve '" + base + "' needs `frames N` or a `density`/`density_at <t> <rho>`");
            return false;
        }

        auto densityAt = [&](double u) -> double {
            if (!dkeys.empty()) {
                if (u <= dkeys.front().t) return dkeys.front().rho;
                if (u >= dkeys.back().t)  return dkeys.back().rho;
                for (size_t j = 0; j + 1 < dkeys.size(); ++j)
                    if (u >= dkeys[j].t && u <= dkeys[j + 1].t) {
                        double sp = dkeys[j + 1].t - dkeys[j].t;
                        double f = (sp > 1e-12) ? (u - dkeys[j].t) / sp : 0.0;
                        return dkeys[j].rho + (dkeys[j + 1].rho - dkeys[j].rho) * f;
                    }
                return dkeys.back().rho;
            }
            return (constDensity > 0.0) ? constDensity : 1.0;
        };

        // Densely sample the spline; build a cumulative "count" table C(g) = INT rho ds.
        // For a constant/absent density this is just arc length, so the same inversion
        // yields uniform arc-length spacing.
        //
        // TWO passes, and the reason is the whole meaning of `density_at`'s t. Arc length
        // is not known until the curve has been walked, so the obvious single-pass version
        // has nothing to feed `densityAt` but the spline's own global parameter g/nSeg —
        // i.e. the normalized CONTROL-POINT INDEX. Those two agree only when the control
        // points happen to be evenly spaced, and on a real flight path they are nowhere
        // near it: gallery_rain's loop has 0.27 m between the gyroid channel's points and
        // 1.3 m across the back cruise, a 5x spread, which slides every authored dwell off
        // its beat by up to a tenth of the loop. (That was a live bug: the scene's comment
        // said "ARC-LENGTH fractions, not point indices" while the loader was doing exactly
        // the latter, so the dwell meant for the glass orb was landing short of it.) So:
        // pass 1 walks the spline for pure arc length, pass 2 integrates rho against
        // s/Smax. Cost is one extra spline evaluation per sample at load time.
        int nSeg = closed ? (int)pts.size() : (int)pts.size() - 1;
        int M = std::max(64, 64 * nSeg);
        std::vector<double> sampG((size_t)M + 1), sampC((size_t)M + 1), sampS((size_t)M + 1);
        Vec3 prev = catmullRomAt(pts, closed, 0.0, splineAlpha);
        sampG[0] = 0.0; sampC[0] = 0.0; sampS[0] = 0.0;
        for (int k = 1; k <= M; ++k) {
            double g = nSeg * (double)k / M;
            Vec3 pcur = catmullRomAt(pts, closed, g, splineAlpha);
            sampS[k] = sampS[k - 1] + length(pcur - prev);   // pure arc length (density-free)
            sampG[k] = g;
            prev = pcur;
        }
        const double invS = (sampS[M] > 1e-12) ? 1.0 / sampS[M] : 0.0;
        for (int k = 1; k <= M; ++k)
            sampC[k] = sampC[k - 1] + densityAt(sampS[k] * invS) * (sampS[k] - sampS[k - 1]);
        double Cmax = sampC[M];
        if (Cmax <= 0.0) { fail("camera_curve '" + base + "' has zero length or density"); return false; }

        int N = (framesReq >= 1) ? framesReq : std::max(1, (int)std::llround(Cmax));

        auto invertC = [&](double target) -> double {   // count-value -> global param g
            if (target <= 0.0) return 0.0;
            if (target >= Cmax) return (double)nSeg;
            int lo = 0, hi = M;
            while (lo + 1 < hi) { int mid = (lo + hi) / 2; (sampC[(size_t)mid] <= target ? lo : hi) = mid; }
            double c0 = sampC[(size_t)lo], c1 = sampC[(size_t)lo + 1];
            double f = (c1 > c0) ? (target - c0) / (c1 - c0) : 0.0;
            return sampG[(size_t)lo] + (sampG[(size_t)lo + 1] - sampG[(size_t)lo]) * f;
        };

        // Pure arc-length reparameterization (density-free) for the tangent look-ahead.
        double Smax = sampS[M];
        auto arcAtG = [&](double g) -> double {          // g -> arc length s
            if (g <= 0.0) return 0.0;
            if (g >= (double)nSeg) return Smax;
            double kf = g / (double)nSeg * (double)M;     // sampG is linear in k
            int lo = (int)kf; if (lo < 0) lo = 0; if (lo > M - 1) lo = M - 1;
            double f = kf - lo;
            return sampS[(size_t)lo] + (sampS[(size_t)lo + 1] - sampS[(size_t)lo]) * f;
        };
        auto gAtArc = [&](double s) -> double {          // arc length s -> g
            if (s <= 0.0) return 0.0;
            if (s >= Smax) return (double)nSeg;
            int lo = 0, hi = M;
            while (lo + 1 < hi) { int mid = (lo + hi) / 2; (sampS[(size_t)mid] <= s ? lo : hi) = mid; }
            double s0 = sampS[(size_t)lo], s1 = sampS[(size_t)lo + 1];
            double f = (s1 > s0) ? (s - s0) / (s1 - s0) : 0.0;
            return sampG[(size_t)lo] + (sampG[(size_t)lo + 1] - sampG[(size_t)lo]) * f;
        };

        // Orientation. Gather optional look-curve control points first.
        std::vector<Vec3> lookPts;
        for (const auto& s : b.stmts) {
            if (s.key != "look_point") continue;
            s.used = true;
            if (s.val.words.size() < 3) { fail("camera_curve '" + base + "' look_point needs x y z"); return false; }
            lookPts.push_back(P(Vec3{num(s, 0), num(s, 1), num(s, 2)}));
        }
        std::string lookKw = strOf(b, "look", "tangent");
        bool lookCurve = (!lookPts.empty() || lookKw == "curve" || lookKw == "look_curve" || find(b, "look_curve"));
        bool lookFixed = !lookCurve && (find(b, "look_at") || lookKw == "look_at");
        if (lookCurve && lookPts.size() < 2) {
            fail("camera_curve '" + base + "' look curve needs >= 2 `look_point` control points"); return false;
        }
        Vec3 fixedLook{0, 0, 0};
        if (lookFixed) { vec3Of(b, "look_at", fixedLook); fixedLook = P(fixedLook); }
        int lookSeg = lookCurve ? (closed ? (int)lookPts.size() : (int)lookPts.size() - 1) : 0;

        // Tangent-mode robustness knobs (fold defence). The tangent look aims at a point a
        // fixed arc-length ahead; where the path FOLDS (a U-turn / hairpin) the horizontal
        // reach of that chord collapses toward zero, so even a small height difference gets
        // amplified by asin(dy/L) into a steep pitch and the camera rakes up into the
        // ceiling (or down into the floor). Two defences, both only touching frames that are
        // actually near a fold — well-conditioned frames (incl. legitimately steep dives that
        // keep their horizontal reach) are left byte-identical:
        //   min_reach <frac>   floor the horizontal reach used for the PITCH at
        //                      frac * (look-ahead chord length); default 0.5, `0` disables.
        //   look_smooth <n>    Gaussian sigma (in frames) for temporal smoothing of the look
        //                      direction (yaw+pitch, wrap-aware for closed loops), spreading a
        //                      fold's unavoidable fast pan over more frames; default 0 (off).
        double minReachFrac = dblOf(b, "min_reach",   0.5);
        double lookSmooth   = dblOf(b, "look_smooth", 0.0);

        // ---- Animatable orientation + lens tracks ----------------------------------
        // Roll (bank about the view axis) and the lens scalars (fov_y, zoom, f-stop,
        // focus) can each be keyframed by `<name>_at <t> <value>` over the normalized
        // timeline t in [0,1] (mirroring `density_at`), or set constant with the bare
        // keyword. A bare keyword doubles as the flat fallback for its track.
        bool trkOk = true;
        auto readTrack = [&](const char* atKey) -> ScalarTrack {
            ScalarTrack tk;
            for (const auto& s : b.stmts) {
                if (s.key != atKey) continue;
                s.used = true;
                if (s.val.words.size() < 2) {
                    fail("camera_curve '" + base + "' " + atKey + " needs: <t> <value>");
                    trkOk = false; continue;
                }
                tk.keys.push_back({num(s, 0), num(s, 1)});
            }
            tk.sort();
            return tk;
        };
        ScalarTrack rollTrk  = readTrack("roll_at");
        ScalarTrack fovTrk   = readTrack("fov_at");
        ScalarTrack zoomTrk  = readTrack("zoom_at");
        ScalarTrack fstopTrk = readTrack("fstop_at");
        ScalarTrack focusTrk = readTrack("focus_at");
        if (!trkOk) return false;

        // ---- Record-driven tracks (stage 5b) ---------------------------------------
        // `<scalar>_from RECORD.channel[(<driver in progress>)]` drives an animatable camera
        // scalar from a parametric-record channel sampled over the path's position `progress`
        // in [0,1] — the "records-as-keyframe-tracks" form: a named, reusable curve bank in
        // place of hand-placed `<scalar>_at` keyframes. The driver defaults to the bare
        // `progress` (so `fov_from zoom.fov` walks the channel start->end across the flight)
        // but may be any expression in it (`fov_from zoom.fov(1-progress)` reverses it,
        // `(progress*progress)` eases in, …). `progress` is the ONLY variable in scope here: a
        // surface intrinsic (x/y/z/u/v/…) in the driver — or in the channel's stops — is an
        // out-of-scope error, and so is `t`, which until 0.479.0 was this position's name and
        // is now the frame's time in seconds (the compiler says so; FTSL-TIME 36a). Record and
        // `_at` track are mutually exclusive per scalar; a record wins.
        struct RecTrack {
            int recIdx = -1, chanIdx = -1;
            std::vector<PatNode> driver;
            bool active() const { return recIdx >= 0; }
        };
        bool recOk = true;
        auto readRecTrack = [&](const char* key, RecTrack& rt) {
            const Stmt* s = find(b, key);
            if (!s || s->val.words.empty()) return;
            // Rejoin the value tokens (a driver written with spaces, `zoom.fov(1 - progress)`,
            // splits across words); strip whitespace — the RECORD.channel head has none and
            // the pattern compiler ignores it inside the driver.
            std::string joined = s->val.words[0];
            for (size_t k = 1; k < s->val.words.size(); ++k) joined += s->val.words[k];
            std::string tok; for (char c : joined) if (!std::isspace((unsigned char)c)) tok += c;
            std::string headChan = tok, dexpr = "progress";   // default driver = the bare position
            size_t lp = tok.find('(');
            if (lp != std::string::npos) {
                size_t rp = tok.rfind(')');
                if (rp == std::string::npos || rp <= lp) {
                    fail("camera_curve '" + base + "' " + key + " '" + tok + "': malformed `RECORD.channel(driver)`");
                    recOk = false; return;
                }
                headChan = tok.substr(0, lp);
                dexpr    = tok.substr(lp + 1, rp - lp - 1);
            }
            size_t dot = headChan.find('.');
            if (dot == std::string::npos) {
                fail("camera_curve '" + base + "' " + key + " needs `RECORD.channel[(driver)]`");
                recOk = false; return;
            }
            std::string rname = headChan.substr(0, dot), chan = headChan.substr(dot + 1);
            auto rit = recordIndex_.find(rname);
            if (rit == recordIndex_.end()) {
                fail("camera_curve '" + base + "' " + key + ": unknown record '" + rname + "'");
                recOk = false; return;
            }
            const Record& rec = L.scene.records[(size_t)rit->second];
            int ci = rec.channelIndex(chan);
            if (ci < 0) {
                fail("camera_curve '" + base + "' " + key + ": record '" + rname + "' has no channel '" + chan + "'");
                recOk = false; return;
            }
            if (rec.channels[(size_t)ci].kind != ChanKind::Scalar) {
                fail("camera_curve '" + base + "' " + key + ": channel '" + chan + "' is a colour channel, not scalar");
                recOk = false; return;
            }
            for (const RecStop& st : rec.channels[(size_t)ci].stops)
                if (patternHasFreeVars(st.expr)) {
                    fail("camera_curve '" + base + "' " + key + ": channel '" + chan + "' has stop expressions with "
                         "per-hit surface variables or the frame time `t` — only the path's position "
                         "`progress` is in scope here");
                    recOk = false; return;
                }
            std::vector<PatNode> drv; std::string cerr;
            // `&tableScope_`: recSample below binds the scene's tables, so a flyby track
            // can be driven by MEASURED data over the path — `fov_from lens.fov(grid:zoom(progress))`.
            if (!compilePatternExpr(dexpr, drv, cerr, /*allowProgress=*/true, nullptr, &tableScope_)) {
                fail("camera_curve '" + base + "' " + key + " driver '" + dexpr + "': " + cerr);
                recOk = false; return;
            }
            if (patternHasFreeVars(drv)) {
                fail("camera_curve '" + base + "' " + key + " driver '" + dexpr +
                     "': references a surface variable — only the path's position `progress` is in scope here");
                recOk = false; return;
            }
            // Flyby tracks are resolved to per-frame numbers during the LOAD, so an `sdf`
            // read here would sample a field that has not been baked yet.
            if (!rejectUnbakedSdf(drv, "camera_curve '" + base + "' " + key + " driver",
                                  "a `camera_curve` driver")) { recOk = false; return; }
            rt.recIdx = rit->second; rt.chanIdx = ci; rt.driver = std::move(drv);
        };
        RecTrack fovRec, rollRec, zoomRec, fstopRec, focusRec;
        readRecTrack("fov_from",   fovRec);
        readRecTrack("roll_from",  rollRec);
        readRecTrack("zoom_from",  zoomRec);
        readRecTrack("fstop_from", fstopRec);
        readRecTrack("focus_from", focusRec);
        if (!recOk) return false;
        // Sample a record track at path position `fr`: evaluate its driver (in `progress`),
        // then the record channel at that driven value. Stops are constant (checked above), so
        // the PatCtx only needs `progress`.
        auto recSample = [&](const RecTrack& rt, double fr) -> double {
            PatCtx c{}; c.progress = fr;
            bindPatData(c, L.scene);   // grid:/scatter: in the driver (see the compile site)
            double d = rt.driver.empty() ? fr : patternEval(rt.driver.data(), (int)rt.driver.size(), c);
            const Record& rec = L.scene.records[(size_t)rt.recIdx];
            return recSampleScalar(rec, rec.channels[(size_t)rt.chanIdx], d, c);
        };

        // ---- Orientation axes (camera_curve bridge, milestone M13) ------------------
        // Full 3-DOF camera rotation is authored as two independent axes; the third is
        // derived by the camera basis (`Camera::lookAt`: right = forward x up, then up is
        // re-orthogonalized). So here we only produce, per frame, a FORWARD direction (into
        // `cs.look = eye + forward`) and a reference UP (into `cs.up`).
        //   * forward (2 DOF): `fwd_at <t> x y z` direction track  >  aim-point
        //     (`look_at`/`look_curve`)  >  path tangent (today's default).
        //   * up (1 DOF): `up_at <t> x y z` vector track  >  reference up + `roll`.
        // Each axis has an optional reference `frame world|travel`: `world` uses fixed world
        // axes (today's behavior); `travel` uses the curve's rotation-minimizing frame (RMF,
        // parallel-transported — banks into turns, no torsion flips; closed loops distribute
        // the holonomy twist for a seamless seam). A `fwd_at`/`up_at` vector is interpreted
        // in that frame's basis (x=right, y=up, z=forward) when `travel`, else as a world
        // direction. Curve-level `frame` sets the default for both; `fwd_frame`/`up_frame`
        // override per axis. With none of these authored the block is byte-identical to the
        // legacy tangent-look + world-up + `roll_at` path.
        bool vecTrkOk = true;
        auto readVecTrack = [&](const char* atKey) -> Vec3Track {
            Vec3Track tk;
            for (const auto& s : b.stmts) {
                if (s.key != atKey) continue;
                s.used = true;
                if (s.val.words.size() < 4) {
                    fail("camera_curve '" + base + "' " + atKey + " needs: <t> <x> <y> <z>");
                    vecTrkOk = false; continue;
                }
                tk.keys.push_back({num(s, 0),
                                   Vec3{num(s, 1), num(s, 2), num(s, 3)}});
            }
            tk.sort();
            return tk;
        };
        Vec3Track fwdTrk = readVecTrack("fwd_at");
        Vec3Track upTrk  = readVecTrack("up_at");
        // `aim_at <t> <x y z>`: control points of a world-space aim-point spline over the
        // frame timeline (see aimSplineAt); `aim_weight_at <t> <w>`: how much of it to use,
        // 0 = the default look, 1 = the aim, smoothstepped between keys. Omit the weight
        // track and the aim applies in full wherever aim_at is keyed.
        Vec3Track   aimTrk  = readVecTrack("aim_at");
        ScalarTrack aimWTrk = readTrack("aim_weight_at");
        if (aimTrk.active() && aimTrk.keys.size() < 2) {
            fail("camera_curve '" + base + "' aim_at needs at least two keys (it is a spline)");
            return false;
        }
        if (!vecTrkOk || !trkOk) return false;

        auto parseFrameKw = [&](const char* key, bool def, bool& out) -> bool {
            const Stmt* s = find(b, key);
            if (!s) { out = def; return true; }
            const std::string& v = s->val.words.empty() ? std::string() : s->val.words[0];
            if      (v == "world")  out = false;
            else if (v == "travel") out = true;
            else { fail("camera_curve '" + base + "' " + key + " must be world|travel"); return false; }
            return true;
        };
        bool defTravel = false, fwdFrameTravel = false, upFrameTravel = false;
        if (!parseFrameKw("frame",     false,     defTravel))     return false;
        if (!parseFrameKw("fwd_frame", defTravel, fwdFrameTravel)) return false;
        if (!parseFrameKw("up_frame",  defTravel, upFrameTravel))  return false;
        // The RMF is only needed when some axis actually references the travel frame: a
        // `fwd_at`/`up_at` vector *in* travel mode, or an up axis whose reference (the
        // default up when no `up_at`) is the travel frame. `fwd_at world` / `up_at world`
        // never touch it, so a legacy curve skips the whole precompute.
        bool needRMF = (fwdTrk.active() && fwdFrameTravel) || upFrameTravel;

        // Base (constant) values a track falls back to and that the whole-flight optics
        // were derived from. Captured from the same keywords readFilmExposure consumed so
        // per-frame re-derivation starts from the authored baseline (never double-applies).
        double rollConst  = dblOf(b, "roll",  0.0);
        double baseFovDeg = dblOf(b, "fov_y", 40.0);
        const Stmt* lensV = findValue(b, "lens");          // `lens <mm>`, not a `lens { }` block
        double baseLensMM = (lensV && !lensV->val.words.empty()) ? num(*lensV, 0) : 0.0;
        double baseZoom   = dblOf(b, "zoom",  1.0);
        double baseFstop  = dblOf(b, "fstop", 0.0);
        double hmm        = (shared.filmH_mm > 0.0) ? shared.filmH_mm : 24.0;
        double baseFocus  = shared.focus;   // metres (Len-scaled)
        bool haveRoll   = rollTrk.active() || find(b, "roll") || rollRec.active();
        bool haveOptics = fovTrk.active() || zoomTrk.active() ||
                          fstopTrk.active() || focusTrk.active() ||
                          fovRec.active() || zoomRec.active() ||
                          fstopRec.active() || focusRec.active();
        const double DEG = 3.141592653589793 / 180.0;

        bool pathLock = parseExposureLock(b, shared);
        const int pathGroup = (int)L.cameras.size();

        // ---- Tangent look-direction pre-pass (fold-robust) -------------------------
        // Computed ahead of the main frame loop because temporal smoothing needs the whole
        // sequence. For look_curve / look_at modes this stays empty and the loop uses those
        // targets directly. The min_reach floor prevents a folded chord's collapsing
        // horizontal reach from raking the pitch into the ceiling/floor; look_smooth then
        // spreads a fold's unavoidable fast pan over neighbouring frames.
        std::vector<Vec3> tangentDirs;
        if (!lookCurve && !lookFixed) {
            const double lookAheadFrac = 0.045;                 // shared with the note above
            const double hMin = std::max(0.0, minReachFrac) * lookAheadFrac * Smax;
            std::vector<double> yawA((size_t)N), pitA((size_t)N);
            for (int i = 0; i < N; ++i) {
                double fr = closed ? ((double)i / N) : (N == 1 ? 0.5 : (double)i / (N - 1));
                double g = invertC(fr * Cmax);
                Vec3 eye = catmullRomAt(pts, closed, g, splineAlpha);
                double sHere = arcAtG(g);
                double sTgt  = sHere + lookAheadFrac * Smax;
                double gTgt  = closed ? gAtArc(std::fmod(sTgt, Smax)) : gAtArc(std::min(sTgt, Smax));
                Vec3 tan = catmullRomAt(pts, closed, gTgt, splineAlpha) - eye;
                if (length(tan) <= 1e-9) {   // degenerate (end of an open curve): look forward from behind
                    Vec3 a = catmullRomAt(pts, closed, std::max(0.0, g - (double)nSeg / (M * 4.0)), splineAlpha);
                    tan = eye - a;
                }
                double h = std::sqrt(tan.x * tan.x + tan.z * tan.z);
                yawA[(size_t)i] = std::atan2(tan.x, tan.z);          // bearing in xz
                pitA[(size_t)i] = std::atan2(tan.y, std::max(h, hMin));   // floored-reach pitch
            }
            auto rebuild = [&](const std::vector<double>& yawS, const std::vector<double>& pitS) {
                tangentDirs.resize((size_t)N);
                for (int i = 0; i < N; ++i) {
                    double cp = std::cos(pitS[(size_t)i]);
                    Vec3 d{ cp * std::sin(yawS[(size_t)i]), std::sin(pitS[(size_t)i]), cp * std::cos(yawS[(size_t)i]) };
                    tangentDirs[(size_t)i] = (length(d) > 1e-12) ? normalize(d) : Vec3{0, 0, -1};
                }
            };
            if (lookSmooth > 1e-6 && N >= 3) {
                const double TWO_PI = 2.0 * PI;   // geometry.h's PI, doubled exactly
                int r = std::max(1, (int)std::lround(3.0 * lookSmooth));
                std::vector<double> w((size_t)(2 * r + 1));
                for (int k = -r; k <= r; ++k)
                    w[(size_t)(k + r)] = std::exp(-(double)(k * k) / (2.0 * lookSmooth * lookSmooth));
                std::vector<double> yawS((size_t)N), pitS((size_t)N);
                for (int i = 0; i < N; ++i) {
                    double ay = 0, ap = 0, ws = 0;
                    for (int k = -r; k <= r; ++k) {
                        int j = i + k, jj;
                        if (closed) jj = ((j % N) + N) % N; else jj = std::min(std::max(j, 0), N - 1);
                        double vy = yawA[(size_t)jj];
                        while (vy - yawA[(size_t)i] >  PI) vy -= TWO_PI;   // wrap-aware: nearest branch
                        while (vy - yawA[(size_t)i] < -PI) vy += TWO_PI;
                        double wk = w[(size_t)(k + r)];
                        ay += vy * wk; ap += pitA[(size_t)jj] * wk; ws += wk;
                    }
                    yawS[(size_t)i] = ay / ws; pitS[(size_t)i] = ap / ws;
                }
                rebuild(yawS, pitS);
            } else {
                rebuild(yawA, pitA);
            }
        }

        // ---- Rotation-minimizing frame (RMF) pre-pass ------------------------------
        // Parallel-transport an "up" reference along the curve so the travel frame twists
        // as little as possible (Bishop/RMF, not Frenet — no torsion flips). Built with the
        // double-reflection method (Wang, Jüttler, Zheng & Liu 2008), which is exact to
        // second order and robust at inflections. For a CLOSED loop the transported frame
        // generally does not return to itself (holonomy); the residual twist is measured and
        // distributed linearly along the loop so the seam is seamless (same idea as the
        // sweep engine's closed-spine frame, DESIGN.md §7a). Frames align with the same `fr`
        // sampling as the render loop. rmfRight[i] = tangent x rmfUp is filled for basis use.
        std::vector<Vec3> rmfTan, rmfUp, rmfRight;
        if (needRMF) {
            rmfTan.resize((size_t)N); rmfUp.resize((size_t)N); rmfRight.resize((size_t)N);
            auto frAt   = [&](int i){ return closed ? ((double)i / N) : (N == 1 ? 0.5 : (double)i / (N - 1)); };
            auto tanAtG = [&](double g) -> Vec3 {
                double eps = (nSeg > 0) ? (double)nSeg / (M * 2.0) : 1e-3;
                Vec3 a = catmullRomAt(pts, closed, closed ? g - eps : std::max(0.0, g - eps), splineAlpha);
                Vec3 c = catmullRomAt(pts, closed, closed ? g + eps : std::min((double)nSeg, g + eps), splineAlpha);
                Vec3 d = c - a;
                return (length(d) > 1e-12) ? normalize(d) : Vec3{0, 0, -1};
            };
            std::vector<Vec3> eyeAt((size_t)N);
            for (int i = 0; i < N; ++i) {
                double g = invertC(frAt(i) * Cmax);
                eyeAt[(size_t)i] = catmullRomAt(pts, closed, g, splineAlpha);
                rmfTan[(size_t)i] = tanAtG(g);
            }
            // Seed: project the world reference up perpendicular to the first tangent; if the
            // path starts dead-vertical (up ~parallel to tangent), fall back to a world axis.
            auto perp = [&](const Vec3& ref, const Vec3& t) -> Vec3 {
                Vec3 r = ref - t * dot(ref, t);
                if (length(r) < 1e-9) { Vec3 alt = (std::fabs(t.x) < 0.9) ? Vec3{1,0,0} : Vec3{0,1,0};
                                        r = alt - t * dot(alt, t); }
                return normalize(r);
            };
            rmfUp[0] = perp(shared.up, rmfTan[0]);
            // Double-reflection transport of the reference vector r along the samples.
            auto transport = [&](const Vec3& r_i, const Vec3& x_i, const Vec3& t_i,
                                 const Vec3& x_j, const Vec3& t_j) -> Vec3 {
                Vec3 v1 = x_j - x_i; double c1 = dot(v1, v1);
                if (c1 < 1e-24) return r_i;                       // coincident samples: no rotation
                Vec3 rL = r_i - v1 * (2.0 / c1 * dot(v1, r_i));
                Vec3 tL = t_i - v1 * (2.0 / c1 * dot(v1, t_i));
                Vec3 v2 = t_j - tL; double c2 = dot(v2, v2);
                if (c2 < 1e-24) return rL;
                return rL - v2 * (2.0 / c2 * dot(v2, rL));
            };
            for (int i = 1; i < N; ++i)
                rmfUp[(size_t)i] = normalize(transport(rmfUp[(size_t)i-1],
                                    eyeAt[(size_t)i-1], rmfTan[(size_t)i-1],
                                    eyeAt[(size_t)i],   rmfTan[(size_t)i]));
            if (closed && N >= 2) {
                // Transport once more from the last frame back onto frame 0's tangent to read
                // the holonomy angle between the wrapped-around up and the seed up.
                Vec3 wrap = normalize(transport(rmfUp[(size_t)N-1], eyeAt[(size_t)N-1], rmfTan[(size_t)N-1],
                                                 eyeAt[0], rmfTan[0]));
                Vec3 t0 = rmfTan[0], u0 = rmfUp[0], r0 = cross(t0, u0);
                double ang = std::atan2(dot(wrap, r0), dot(wrap, u0));   // signed twist about t0
                // Distribute -ang * (i/N) so frame N would land exactly on the seed.
                for (int i = 0; i < N; ++i)
                    rmfUp[(size_t)i] = normalize(rotateAboutAxis(rmfUp[(size_t)i], rmfTan[(size_t)i],
                                                                 -ang * ((double)i / N)));
            }
            for (int i = 0; i < N; ++i)
                rmfRight[(size_t)i] = normalize(cross(rmfTan[(size_t)i], rmfUp[(size_t)i]));
        }

        // ---- Round-trip capture: record this curve's CONTROL POINTS for the editor ----
        // The in-viewer camera_curve editor seeds its `editPts` from this so an existing
        // curve can be loaded and edited in place (rather than starting from an empty
        // editor). Per control point we store the eye, a unit look direction (sampled from
        // whichever orientation mode the curve uses), and — if a density was authored — the
        // local rho so the editor's speed track round-trips too.
        {
            AuthoredCurve ac;
            ac.name   = base;
            ac.up     = shared.up;
            ac.fov    = shared.fov;
            ac.mode   = shared.mode;
            ac.closed = closed;
            ac.eyes   = pts;
            const int nPts = (int)pts.size();
            ac.fwds.reserve((size_t)nPts);
            for (int i = 0; i < nPts; ++i) {
                double gi = (double)i;                                  // control point i sits at g = i
                double ui = (nSeg > 0) ? gi / (double)nSeg : 0.0;       // its normalized timeline position
                Vec3 dir{0, 0, -1};
                if (lookCurve && lookPts.size() >= 2) {
                    dir = catmullRomAt(lookPts, closed, ui * (double)lookSeg, splineAlpha) - pts[(size_t)i];
                } else if (lookFixed) {
                    dir = fixedLook - pts[(size_t)i];
                } else {                                                // tangent: central difference along the eye spline
                    double eps = (nSeg > 0) ? (double)nSeg / 256.0 : 1e-3;
                    Vec3 a = catmullRomAt(pts, closed, std::max(0.0, gi - eps), splineAlpha);
                    Vec3 c = catmullRomAt(pts, closed, std::min((double)nSeg, gi + eps), splineAlpha);
                    dir = c - a;
                }
                ac.fwds.push_back((length(dir) > 1e-9) ? normalize(dir) : Vec3{0, 0, -1});
            }
            if (haveDensity) {
                ac.density.reserve((size_t)nPts);
                for (int i = 0; i < nPts; ++i)
                    ac.density.push_back(densityAt((nSeg > 0) ? (double)i / (double)nSeg : 0.0));
            }
            L.authoredCurves.push_back(std::move(ac));
        }

        int pad = 1; for (int f = N - 1; f >= 10; f /= 10) ++pad;   // zero-pad width
        for (int i = 0; i < N; ++i) {
            // A closed loop samples i/N (frame N == frame 0, not duplicated); an open
            // curve spans both endpoints via i/(N-1).
            double fr = closed ? ((double)i / N)
                               : (N == 1 ? 0.5 : (double)i / (N - 1));
            double g = invertC(fr * Cmax);
            CamSpec cs = shared;
            cs.eye = catmullRomAt(pts, closed, g, splineAlpha);
            // Forward axis: default aim (look_curve / look_at / tangent), then an optional
            // `fwd_at` direction override (world vector, or travel-frame components).
            if (lookCurve) {
                cs.look = catmullRomAt(lookPts, closed, fr * lookSeg, splineAlpha);
            } else if (lookFixed) {
                cs.look = fixedLook;
            } else {   // tangent: aim a fixed arc-length ahead. A differential finite-difference
                // tangent is hypersensitive to local spline wiggle where control points cluster
                // (e.g. the channel-threading zigzag), so aiming at an absolute point a fair
                // arc-distance ahead averages that wiggle out into a smooth "flying down the
                // path" motion. Direction (plus the fold-robust min_reach / look_smooth
                // treatment) is precomputed in tangentDirs above.
                cs.look = cs.eye + tangentDirs[(size_t)i];
            }
            // Aim-point spline, blended over the default look by its weight track. Applied
            // BEFORE the `fwd_at` direction override, which stays the last word if present.
            if (aimTrk.active()) {
                const double w = std::min(1.0, std::max(0.0, aimWTrk.sampleSmooth(fr, 1.0)));
                if (w > 0.0) {
                    const Vec3 d0 = cs.look - cs.eye;
                    const Vec3 d1 = aimSplineAt(aimTrk, fr) - cs.eye;
                    if (length(d0) > 1e-12 && length(d1) > 1e-12)
                        cs.look = cs.eye + slerpDir(normalize(d0), normalize(d1), w);
                }
            }
            if (fwdTrk.active()) {
                Vec3 fv = fwdTrk.sample(fr);
                Vec3 fwd = fwdFrameTravel
                    ? (rmfRight[(size_t)i] * fv.x + rmfUp[(size_t)i] * fv.y + rmfTan[(size_t)i] * fv.z)
                    : fv;
                if (length(fwd) > 1e-12) cs.look = cs.eye + normalize(fwd);
            }
            // Per-frame lens: re-derive optics from the animated fov/zoom/f-stop/focus.
            // cs starts as `shared`, so restore its aperture before re-deriving in case a
            // static f-stop had already set it (a live fstop track will overwrite it).
            if (haveOptics) {
                // Per scalar: a record track (5b) wins over an `_at` keyframe track, which
                // wins over the authored base constant.
                double fov = fovRec.active()   ? recSample(fovRec,   fr) : fovTrk.sample(fr, baseFovDeg);
                double zm  = zoomRec.active()  ? recSample(zoomRec,  fr) : zoomTrk.sample(fr, baseZoom);
                double fs  = fstopRec.active() ? recSample(fstopRec, fr) : fstopTrk.sample(fr, baseFstop);
                double fo  = focusRec.active() ? Len(recSample(focusRec, fr))
                                               : (focusTrk.active() ? Len(focusTrk.sample(fr, 0.0)) : baseFocus);
                cs.aperture = shared.aperture;
                cs.focus    = fo;
                deriveCameraOptics(cs, fov, baseLensMM, zm, fs, hmm, fo);
            }
            // Up axis: an explicit `up_at` vector wins; otherwise the reference up (world
            // `up`, or the travel-frame RMF up) with `roll` banked on top about the view
            // ray. camera.h re-orthogonalizes this reference against forward, so it need not
            // be exactly perpendicular. Byte-identical to the legacy roll path when no
            // `up_at`/travel frame is authored (reference up == shared.up).
            {
                Vec3 w = cs.look - cs.eye;
                bool wok = length(w) > 1e-12;
                if (upTrk.active()) {
                    Vec3 uv = upTrk.sample(fr);
                    Vec3 up = upFrameTravel
                        ? (rmfRight[(size_t)i] * uv.x + rmfUp[(size_t)i] * uv.y + rmfTan[(size_t)i] * uv.z)
                        : uv;
                    if (length(up) > 1e-12) cs.up = up;
                } else {
                    Vec3 refUp = upFrameTravel ? rmfUp[(size_t)i] : shared.up;
                    if (haveRoll && wok) {
                        double rollDeg = rollRec.active() ? recSample(rollRec, fr) : rollTrk.sample(fr, rollConst);
                        cs.up = rotateAboutAxis(refUp, normalize(w), rollDeg * DEG);
                    } else {
                        cs.up = refUp;
                    }
                }
            }
            char num5[8]; std::snprintf(num5, sizeof(num5), "%0*d", pad, i);
            cs.name = base + num5;
            cs.pathGroup = pathGroup;
            cs.pathBase  = base;
            cs.exposureLock = pathLock;
            L.cameras.push_back(cs);
            if (!L.hasCamera) {
                L.camEye = cs.eye; L.camLook = cs.look; L.camUp = cs.up;
                L.camFov = cs.fov; L.camAperture = cs.aperture; L.camFocus = cs.focus;
                if (cs.mode) L.mode = cs.mode;
                if (cs.res > 0) L.res = cs.res;
                L.hasCamera = true;
            }
        }
        keyPathFrames(L, (size_t)pathGroup, closed);
        return true;
    }

    // ---- render controls (overridable by CLI later) ----
    bool applyRender(const Block& b, Loaded& L) {
        const Stmt* p = find(b, "photons");
        if (p && !p->val.words.empty()) L.photons = (long long)num(*p, 0);
        std::string dev = strOf(b, "device");
        if (!dev.empty()) L.device = dev;
        std::string md = strOf(b, "mode");
        if (!md.empty()) { L.mode = normMode(md, L); L.renderMode = L.mode; }
        std::string o = strOf(b, "out");
        if (!o.empty()) L.out = o;
        const Stmt* r = find(b, "res");
        if (r && !r->val.words.empty()) L.res = (int)num(*r, 0);
        const Stmt* mb = find(b, "max_bounce");
        if (mb && !mb->val.words.empty()) {
            int n = (int)num(*mb, 0);
            if (n < 1) { fail("render: max_bounce must be >= 1"); return false; }
            L.maxBounce = n;
        }
        if (const Stmt* jr = find(b, "jsurf_radius")) {
            const double v = jr->val.words.empty() ? 0.0 : num(*jr, 0);
            if (!(v > 0.0)) { fail("render: jsurf_radius must be > 0"); return false; }
            L.jsurfRadius = v * L_;
        }
        if (find(b, "jbeams")) {
            const std::string v = strOf(b, "jbeams");
            JBeamsChoice c;
            if (!parseJBeams(v.c_str(), c)) {
                fail("render: jbeams takes off, auto or a beam count from 1 to 1e12 (got '" + v + "')");
                return false;
            }
            L.jbeams = c;
        }
        // `mode_spp D=1 J=0.5`: per-mode sample multipliers (FTSL.md 16.1). key=val words, so they
        // continue one statement (1.1).
        if (const Stmt* ms = find(b, "mode_spp")) {
            for (const std::string& w : ms->val.words) {
                const size_t eq = w.find('=');
                const std::string k = (eq == std::string::npos) ? w : w.substr(0, eq);
                double v = 0.0;
                if (eq == std::string::npos || !parseNumber(w.substr(eq + 1), v) || !(v > 0.0) ||
                    (k != "D" && k != "J" && k != "d" && k != "j")) {
                    fail("render: mode_spp takes D=<x> and/or J=<y>, each > 0 (got '" + w + "')");
                    return false;
                }
                if (k == "D" || k == "d") L.modeSppD = v; else L.modeSppJ = v;
            }
        }
        return true;
    }
};

// A caller-supplied capability predicate for `prefer{}/else{}` resolution: given a
// freshly-built scene it returns a reason string if the scene is NOT renderable (some
// feature unsupported by the mode it would render in), or nullptr if it is fine. main.cpp
// supplies this using its per-mode support gates (BDPT/VCM/fisheye). Empty => no filtering
// (the first / most-preferred branch always wins).
using SupportFn = std::function<const char*(const Loaded&)>;

// Splice a flat block list: each top-level `prefer` node (at preferIdx[k]) is replaced by
// the blocks of its choice[k]-th branch; all other blocks pass through unchanged.
inline std::vector<Block> flattenPrefer(const std::vector<Block>& blocks,
                                        const std::vector<size_t>& preferIdx,
                                        const std::vector<int>& choice) {
    std::vector<Block> flat;
    size_t k = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (k < preferIdx.size() && preferIdx[k] == i) {
            const auto& branch = blocks[i].branches[(size_t)choice[k]];
            for (const auto& bb : branch) flat.push_back(bb);
            ++k;
        } else {
            flat.push_back(blocks[i]);
        }
    }
    return flat;
}

// Load an FTSL file, populating `L`. Returns false and sets `err` on any error. When the
// scene contains `prefer{}/else{}` blocks, `supported` chooses which branch renders (see
// SupportFn): the first branch whose spliced scene is fully renderable wins, falling back
// to the last branch when none are (a loud mode error then fires at render time).
// Load an FTSL scene from an in-memory source string (rather than a file). `nameForMsgs`
// is used only for diagnostics (grammar-shim path label, error messages). This is the
// shared core of `load()`; it also backs the synthesized quick-viewer scene (a bare
// `ftrace foo.glb` builds an auto-lit scene string and loads it through here).
// ---------------------------------------------------------------------------
// `include "file.ftsl"` -- splice another file's top-level blocks in place (0.325.0)
// ---------------------------------------------------------------------------
// Resolved AFTER parsing and BEFORE building, on the Block list, so the Builder never
// sees an `include` block and every name crosses file boundaries exactly as if the
// author had pasted the file in: a `fur` in the main scene can grow on a scalp defined
// in the included one, and a `prefer` branch can include a file too.
//
// Path resolution, in order: (1) relative to the directory of the INCLUDING file --
// the rule every other language with includes uses, and the one that lets a scene
// and its parts move together; (2) the scene's asset search path (`assetbytes::resolve`:
// cwd, the root scene's directory and its ancestors, the exe directory), so a scene
// can include from wherever its meshes and textures already live.
//
// Cycles are an error naming the whole chain (`a.ftsl -> b.ftsl -> a.ftsl`), detected
// on the resolved, normalised path so `./x.ftsl` and `x.ftsl` are the same file. Depth
// is also capped, as a belt for the cycle check's braces.
//
// Asset paths INSIDE an included file (`mesh { file ... }`) resolve through the root
// scene's search path and then the included file's own directory: each spliced block keeps
// its source (tagSource, Block::dir), which the Builder scopes its build to (BlockDirScope).
namespace detail {
inline std::string includeDirOf(const std::string& file) {
    std::error_code ec;
    const std::filesystem::path p = assetbytes::toPath(file);
    if (!p.has_parent_path()) return std::string();
    const std::filesystem::path d = p.parent_path();
    if (d.empty() || !std::filesystem::is_directory(d, ec)) return std::string();
    return d.string();
}
// Tag blocks read from `file`, and the blocks inside their `prefer` branches, with it and its
// directory (Block::file, Block::dir). An `include` among them is retagged by its own expansion.
inline void tagSource(std::vector<Block>& blocks, const std::string& file) {
    const std::string dir = includeDirOf(file);
    for (Block& b : blocks) {
        b.file = file;
        b.dir = dir;
        for (auto& branch : b.branches) tagSource(branch, file);
    }
}
inline std::string includeKey(const std::string& file) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(assetbytes::toPath(file), ec);
    if (ec) p = std::filesystem::absolute(assetbytes::toPath(file), ec);
    std::string s = p.string();
    for (char& c : s) { if (c == '\\') c = '/'; c = (char)std::tolower((unsigned char)c); }
    return s;
}
}  // namespace detail

// `cache`: a -serve server's frame cache, which keeps each included file's parse for the next frame (or null).
inline bool expandIncludes(std::vector<Block>& blocks, const std::string& fromFile,
                           std::vector<std::string>& chain, std::string& err, int depth = 0,
                           FrameCache* cache = nullptr) {
    for (size_t i = 0; i < blocks.size(); ++i) {
        Block& b = blocks[i];
        if (b.type == "prefer") {                                   // includes inside branches
            for (auto& branch : b.branches)
                if (!expandIncludes(branch, fromFile, chain, err, depth, cache)) return false;
            continue;
        }
        if (b.type != "include") continue;

        const int line = b.stmts.empty() ? 0 : b.stmts[0].line;
        const std::string where = fromFile + ":" + std::to_string(line);
        if (b.name.empty()) { err = where + ": include needs a quoted path: include \"file.ftsl\""; return false; }
        if (depth >= 32) { err = where + ": include nesting deeper than 32 -- almost certainly a cycle the check missed"; return false; }

        // (1) beside the including file, (2) the scene's asset search path.
        std::string path;
        {
            std::error_code ec;
            const std::string dir = detail::includeDirOf(fromFile);
            const std::string beside = dir.empty() ? b.name : assetbytes::joinDir(dir, b.name);
            if (!dir.empty() && std::filesystem::exists(assetbytes::toPath(beside), ec)) path = beside;
            else path = assetbytes::resolve(b.name);
        }
        std::ifstream f(path);
        if (!f) {
            err = where + ": include \"" + b.name + "\": cannot open the file (looked beside " +
                  (detail::includeDirOf(fromFile).empty() ? std::string("the scene") : detail::includeDirOf(fromFile)) +
                  " and on the asset search path)";
            return false;
        }
        const std::string key = detail::includeKey(path);
        for (const std::string& c : chain)
            if (c == key) {
                std::string cyc;
                for (const std::string& c2 : chain) cyc += c2 + " -> ";
                err = where + ": include cycle: " + cyc + key;
                return false;
            }
        std::stringstream ss; ss << f.rdbuf();
        const std::string text = ss.str();
        std::vector<Block> sub;
        // A -serve shot's frames include the same files: the parse of one (seconds, for a generated file of hair
        // guides) is the last frame's where the file's path and bytes are its (FrameCache).
        const ContentKey parseKey = cache ? FrameCache::includeKey(path, text) : ContentKey{};
        if (!cache || !cache->takeInclude(parseKey, sub)) {
            std::string perr;
            if (!ftsl_gpda::parse(text, sub, perr)) { err = "in included file " + path + ": " + perr; return false; }
            detail::tagSource(sub, path);                            // nested includes retag their own below
            if (cache) cache->keepInclude(parseKey, sub);
        }
        chain.push_back(key);
        if (!expandIncludes(sub, path, chain, err, depth + 1, cache)) return false;
        chain.pop_back();
        // Splice in place: the included blocks take the include's slot, in order.
        const size_t n = sub.size();
        blocks.erase(blocks.begin() + (std::ptrdiff_t)i);
        blocks.insert(blocks.begin() + (std::ptrdiff_t)i,
                      std::make_move_iterator(sub.begin()), std::make_move_iterator(sub.end()));
        i += n; --i;                                                // continue AFTER the spliced run
        std::fprintf(stderr, "[ftsl] include %s -> %zu block(s)\n",
                     std::filesystem::path(assetbytes::toPath(path)).lexically_normal().string().c_str(), n);
    }
    return true;
}

inline bool loadSource(const std::string& src, const std::string& nameForMsgs,
                       Loaded& L, std::string& err,
                       const SupportFn& supported = {},
                       LoadTiming* timing = nullptr,
                       const assetbytes::Overlay* assets = nullptr,
                       FrameCache* cache = nullptr) {
    // Assets this scene names are looked for beside the scene as well as in the cwd
    // (assetbytes.h documents the whole order and why). `nameForMsgs` is the scene's
    // path for a real file and a placeholder like "<live>" for the loom channel — a
    // placeholder has no parent directory, which simply leaves the search path alone.
    // Scoped rather than global: a later load of a different scene must not inherit
    // this one's directory, and every `prefer` branch must see the same one.
    assetbytes::ScopedSceneDir _sceneDir(detail::includeDirOf(nameForMsgs));

    // Report the keys nothing in the loader read. A warning rather than an error:
    // the check is new, and an old scene carrying a stale property should still
    // render — but it must SAY so, because the alternative (today's behaviour) is
    // that the property silently does nothing and the author blames the renderer.
    auto reportUnknownKeys = [&](const Loaded& out) {
        for (const std::string& w : out.unknownKeys)
            std::fprintf(stderr, "[ftsl] warning: %s: %s\n", nameForMsgs.c_str(), w.c_str());
    };

    // Phase timing (opt-in). The accumulators are reset here rather than in the
    // AssetTimer/AccelTimer so a `prefer` scene, which try-builds several candidate
    // branches, reports the TOTAL work the load actually did -- which is the number
    // that matters to a caller re-loading every frame.
    using PhaseClock = std::chrono::steady_clock;
    detail::g_assetMs = 0.0;
    detail::g_accelMs = 0.0;
    detail::g_furMs = detail::g_texBlockMs = detail::g_bakeMs = detail::g_settleMs = 0.0;
    detail::g_buildMs = Scene::BuildTimes{};
    gltfimpl::g_texDecodeMs = 0.0;
    gltfimpl::g_texFitMs = 0.0;
    auto phaseT0 = PhaseClock::now();
    auto phaseLap = [&phaseT0]() {
        auto now = PhaseClock::now();
        double ms = std::chrono::duration<double, std::milli>(now - phaseT0).count();
        phaseT0 = now;
        return ms;
    };
    // Publish whatever phases completed, on every return path including failures.
    // msBuild is measured in the destructor as "everything after the parse lap", so it
    // covers all of the build paths below (fast path, single-node `prefer`, multi-node
    // rebuild) without threading a lap call through each of their returns.
    struct TimingPublish {
        LoadTiming*                    t;
        PhaseClock::time_point*        from;
        ~TimingPublish() {
            if (!t) return;
            t->msAssets = detail::g_assetMs;
            t->msAccel  = detail::g_accelMs;
            t->sceneBuild = detail::g_buildMs;
            t->msFur = detail::g_furMs;
            t->msTexBlocks = detail::g_texBlockMs;
            t->msBakes = detail::g_bakeMs;
            t->msSettle = detail::g_settleMs;
            t->msTexture = gltfimpl::g_texDecodeMs;
            t->msBuild  = std::chrono::duration<double, std::milli>(
                              PhaseClock::now() - *from).count();
        }
    } _publish{timing, &phaseT0};
    if (timing) *timing = LoadTiming{};

    // Start reading the scene's assets NOW, on another thread, so an on-access
    // virus scanner does its ~8 ms-per-file work during the parse below instead of
    // serially after it (assetbytes.h has the measurement). This is prefetch, not a
    // load: the bytes are read and dropped, and every loader still opens the file it
    // was going to open — it just finds the scan already done. Skipped entirely when
    // an overlay already carries the bytes, since then nothing will be opened at all.
    assetbytes::Warmer warmer;
    if (!assets || assets->empty()) {
        std::vector<std::string> paths = assetbytes::scanAssetPaths(src);
        // Resolve here, on THIS thread: the search path is scoped to this call, and
        // reading it from the warmer thread would race the scope's exit. A path that
        // resolves to nothing comes back unchanged and simply fails to open, which is
        // what prefetch already does with anything it can't read.
        for (std::string& p : paths) p = assetbytes::resolve(p);
        if (!paths.empty()) warmer.start(std::move(paths));
    }

    // The shared grammar (src/gpda/ftsl_frontend.hpp) is the only front end.
    std::vector<Block> blocks;
    bool parsedOk = ftsl_gpda::parse(src, blocks, err);
    if (timing) timing->msParse = phaseLap();
    if (!parsedOk) return false;
    {   // `include "file.ftsl"` blocks become the included files' blocks, in place.
        std::vector<std::string> chain;
        chain.push_back(detail::includeKey(nameForMsgs));
        detail::tagSource(blocks, nameForMsgs);
        if (!expandIncludes(blocks, nameForMsgs, chain, err, 0, cache)) return false;
    }

    // Collect top-level `prefer` nodes. The common case (none) is the original fast path.
    std::vector<size_t> preferIdx;
    for (size_t i = 0; i < blocks.size(); ++i)
        if (blocks[i].type == "prefer") preferIdx.push_back(i);

    if (preferIdx.empty()) {
        Builder bld;
        bld.assets = assets;
        bld.frameCache = cache;
        if (!bld.build(blocks, L)) { err = bld.err; return false; }
        reportUnknownKeys(L);
        return true;
    }

    // Validate: every prefer must have >=1 branch and must not nest another prefer inside
    // a branch (use flat `else` chaining instead — keeps resolution non-circular).
    for (size_t idx : preferIdx) {
        if (blocks[idx].branches.empty()) { err = "'prefer' has no branches"; return false; }
        for (const auto& branch : blocks[idx].branches)
            for (const auto& bb : branch)
                if (bb.type == "prefer") {
                    err = "nested 'prefer' inside a branch is not supported; use "
                          "'prefer { } else { } else { }' chaining instead";
                    return false;
                }
    }

    // Try-build a candidate (fresh Builder each time). Returns:
    //   built=false           -> the branch's scene has a real authoring error (buildErr set)
    //   built=true, reason==0  -> renderable
    //   built=true, reason!=0  -> builds but the mode can't render some feature
    struct Trial { bool built; std::string buildErr; const char* reason; };
    auto tryBuild = [&](const std::vector<int>& ch, Loaded& out) -> Trial {
        std::vector<Block> flat = flattenPrefer(blocks, preferIdx, ch);
        Builder bld;
        bld.assets = assets;
        bld.frameCache = cache;
        if (!bld.build(flat, out)) return {false, bld.err, nullptr};
        return {true, {}, supported ? supported(out) : nullptr};
    };

    // Per-node resolution: for each node take the FIRST branch that yields a renderable
    // scene, else fall back. Two things this has to get right, both of which it once got
    // wrong:
    //
    // (1) FALLING BACK IS NOT THE SAME AS SUCCEEDING. The fallback exists for the third
    //     Trial outcome — a branch that BUILDS but that this renderer cannot render — so
    //     "keep the last branch" is only meaningful when that branch produced a scene. A
    //     branch with `built == false` produced NOTHING, and accepting it (which is what
    //     `c == nb - 1` used to do unconditionally, on the single-node fast path that
    //     skips the final rebuild) hands the caller an empty `Loaded` and returns true:
    //     0 cameras, 0 geometry, 0 emitters, reported as a successful load. That is how
    //     `cd scenes && ftrace gallery.ftsl` — where every asset path, being cwd-relative,
    //     misses — became an illegal memory access in the CUDA forward kernel instead of
    //     "unknown glass 'fused-silica'". See known-issues.md. The invariant restored
    //     here is simply: a `Loaded` that no build ever produced is never handed back.
    //     The fallback is the last branch that actually BUILT, and when no branch built
    //     the final rebuild below runs and reports the builder's own error.
    //
    // (2) RESOLUTION IS ORDER-DEPENDENT, so one sweep is not enough. While node j is being
    //     resolved every OTHER node sits at its current choice — and a LATER node whose
    //     branch 1 does not build makes EVERY trial of an EARLIER node fail for a reason
    //     that has nothing to do with the earlier node. One greedy pass therefore both
    //     mis-attributes the error and can pick a worse branch for the earlier node. So
    //     sweep to a fixed point: repeat the pass until a whole sweep changes no choice
    //     (a sweep's trials are then known to have used the final context), capped at
    //     nodes+1 sweeps against pathological oscillation. A single node has no other
    //     node to be perturbed by, so it still resolves in exactly one sweep — and the
    //     realistic scene has exactly one.
    //
    // Single-node fast path: with exactly one `prefer`, the trial that resolves the node
    // IS the final scene (its flattened block list == the resolved one), so keep that
    // trial's `Loaded` and skip a redundant final rebuild — which for a heavy scene would
    // otherwise re-parse and RE-LOAD every mesh a second time.
    const bool singleNode = (preferIdx.size() == 1);
    std::vector<int> choice(preferIdx.size(), 0);
    Loaded accepted;
    bool haveAccepted = false;
    bool anyUnresolved = false;      // some node had no branch that built, in the last sweep
    std::string lastBuildErr;        // the builder error behind that
    std::vector<std::string> notes;  // per-branch messages of the CONVERGED sweep only
    const int maxSweeps = singleNode ? 1 : (int)preferIdx.size() + 1;
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        const std::vector<int> before = choice;
        haveAccepted = false; anyUnresolved = false; lastBuildErr.clear(); notes.clear();
        for (size_t j = 0; j < preferIdx.size(); ++j) {
            int nb = (int)blocks[preferIdx[j]].branches.size();
            int chosen = -1;             // last branch that built; -1 = none did
            for (int c = 0; c < nb; ++c) {
                choice[j] = c;
                Loaded trial;
                trial.studioIfUnlit = L.studioIfUnlit;   // a candidate is judged as the caller's run would load it
                trial.scene.time = L.scene.time;         // ... and at the caller's scene time (FTSL-TIME)
                Trial t = tryBuild(choice, trial);
                // A clean stop is NOT a branch failure. Without this, an interrupted branch
                // looks "rejected", `prefer` moves on to the next one, and the stop gets
                // ignored while the loader builds an entire alternative scene.
                if (ft::stopRequested()) { err = "scene load stopped by request"; return false; }
                const bool renderable = (t.built && t.reason == nullptr);
                if (t.built) {
                    // Standing fallback: the newest branch that produced a scene. For a
                    // single node this trial IS that scene, so keep it and skip the rebuild.
                    chosen = c;
                    if (singleNode) { accepted = std::move(trial); haveAccepted = true; }
                } else {
                    lastBuildErr = t.buildErr;
                }
                if (renderable) break;   // renderable -> take it
                // A build failure on the LAST branch used to be the one failure never
                // printed (`if (c < nb - 1)`) — i.e. exactly the failure most likely to
                // sink the whole load. Buffered, not printed, because an unconverged
                // sweep's failures are artifacts of (2) that the next sweep may erase.
                const char* why = t.built ? t.reason : t.buildErr.c_str();
                char buf[1024];
                std::snprintf(buf, sizeof buf, "[prefer] branch %d %s (%s)%s\n", c + 1,
                              t.built ? "cannot be rendered" : "FAILED TO BUILD",
                              why ? why : "unrenderable",
                              (c + 1 < nb) ? "; trying the next" : "");
                notes.push_back(buf);
            }
            if (chosen < 0) { anyUnresolved = true; chosen = nb - 1; }
            choice[j] = chosen;
        }
        if (choice == before) break;     // fixed point: this sweep used the final context
    }
    for (const std::string& s : notes) std::fputs(s.c_str(), stderr);

    if (singleNode && haveAccepted) {
        L = std::move(accepted);
    } else {
        // Rebuild once with the fully-resolved choices across all nodes. This is also the
        // authority on failure: if no branch of some node ever built, the build fails here
        // and its error — the real one, from the builder — is what the caller sees.
        std::vector<Block> flat = flattenPrefer(blocks, preferIdx, choice);
        Builder bld;
        bld.assets = assets;
        bld.frameCache = cache;
        if (!bld.build(flat, L)) {
            err = anyUnresolved
                ? "every branch of a 'prefer' block failed to build — the scene cannot be "
                  "loaded. Last error: " + (lastBuildErr.empty() ? bld.err : lastBuildErr)
                : bld.err;
            return false;
        }
    }
    for (size_t j = 0; j < preferIdx.size(); ++j)
        std::printf("[prefer] using branch %d of %d\n",
                    choice[j] + 1, (int)blocks[preferIdx[j]].branches.size());
    reportUnknownKeys(L);
    return true;
}

// `cache`: a -serve server's frame cache (framecache.h), which the load takes products from and offers them to;
// null for a load of its own.
inline bool load(const std::string& path, Loaded& L, std::string& err,
                 const SupportFn& supported = {}, LoadTiming* timing = nullptr,
                 const assetbytes::Overlay* assets = nullptr, FrameCache* cache = nullptr) {
    std::ifstream f(path);
    if (!f) { err = "cannot open scene file: " + path; return false; }
    std::stringstream ss; ss << f.rdbuf();
    std::string src = ss.str();
    return loadSource(src, path, L, err, supported, timing, assets, cache);
}

} // namespace ftsl
