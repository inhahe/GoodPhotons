// Scene container: triangles, materials, one area light, one contact sensor.
#pragma once
#include <vector>
#include <algorithm>
#include <array>
#include <memory>
#include <climits>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <atomic>
#include <map>
#include <chrono>
#include <unordered_map>
#include <functional>
#include <optional>
#include "geometry.h"
#include "rng.h"
#include "bvh.h"
#include "contentid.h"   // AccelStore's keys
#include "implicit.h"
#include "curve.h"       // curve / fiber primitive (hair, fur, grass, wire)
#include "medium_stack.h" // MediumStack: a birth's enclosing solids (BIRTH-EMPTY-STACK)
#include "watertight.h"   // markSolidFaces: which faces bound a closed solid
#include "ggx.h"         // ggx::kMaxRoughness (clampRoughness)
#include "layered.h"     // A3: the stochastic layered model's escape moments
#include "pattern.h"
#include "spectrum.h"
#include "thinfilm.h"   // thinFilmReflectance: a layered coat's transmission table (coatRAtCos)
#include "scene_film.h"
#include "texture.h"
#include "envmap.h"
#include "vdbgrid.h"
#include "phase.h"       // hgPhase/sampleHG + rainbow::RainbowPhase (Medium phase dispatch)
#include "record.h"      // parametric records (§records): named per-channel LUTs
#include "majorant.h"    // per-cell control/residual majorant grid (Medium::majorant)
#include "lighttree_build.h"  // Conty-Kulla light BVH: node layout + host builder
#include "parallel.h"

// ---- ray-query telemetry (-raystats) --------------------------------------------------
// Counts every ray actually cast against the acceleration structure: closest-hit queries
// plus shadow/occlusion queries. This is the renderer's unit of WORK, and unlike wall time
// it is deterministic -- two runs of the same render cast exactly the same number of rays,
// so it can measure whether an optimisation (e.g. -radcache terminating paths early) really
// removed work on a machine too noisy to time a 5-second render on. The per-thread counter
// is a plain thread_local increment next to a BVH traversal that costs hundreds of ns, so
// it is unmeasurable in the render itself; each worker folds its tally into the atomic on
// the way out, which is where the cross-thread cost lives.
namespace raystats {
inline thread_local unsigned long long tls = 0;
inline std::atomic<unsigned long long> total{0};
inline void flushThread() { total += tls; tls = 0; }
inline void reset() { total = 0; }
}

// NOTE: append new types at the END. render_cuda.cu's D_* tags are `(int)m.type` and must
// stay 1:1 with this order, so inserting in the middle silently reinterprets every
// uploaded material.
enum class MatType { Diffuse, Dielectric, Mirror, HalfMirror, Glossy, Fluorescent, ThinFilm, Grating, Mix, Multilayer, Layered, DiffuseTransmit, Filter, Hair };

// Materials mode P's camera-side layer draws when they are a pixel's first hit, because the
// forward splat sees them badly or not at all: a delta BSDF has no connection to the pinhole
// (the SDS limitation), so the forward light tracer renders it BLACK from the camera. Glossy is
// here too although modes A and B splat a rough one through its lobe (render.h glossySplats): a
// sharp lobe converges slowly that way, and the camera side does it far better.
// Diffuse and Fluorescent connect in model B, so they are NOT specular-side.
// The same set is what a glow no emitter samples is seen through (a surface whose material emits
// and that no Emitter covers): mode R counts its emission only on a camera or specular arrival, a
// vertex of these types (backward.h specularArrival), and every other mode follows that rule
// (bdpt.h glowSeenBy, vcm.h camGlow), as nothing can sample the glow from its own side.
inline bool isSpecularType(MatType t) {
    return t == MatType::Dielectric || t == MatType::Mirror ||
           t == MatType::HalfMirror || t == MatType::ThinFilm ||
           t == MatType::Glossy     || t == MatType::Grating ||
           t == MatType::Multilayer || t == MatType::Filter;
}

// A surface that passes light straight on, unbent: a `filter` gel and a `halfmirror` (camLegThrough,
// StraightCross), or a mix or layered material with such a child. Declared ahead of Material, defined
// after it.
struct Material;
inline bool passesStraight(const Material& m);
// A gel or a half mirror: a surface that passes light straight on by its own type.
inline bool passesStraightLeaf(MatType t) { return t == MatType::Filter || t == MatType::HalfMirror; }

// The authored `type` keyword for a material, for diagnostics. Mix/Layered resolve to
// one of the others before they ever reach a BSDF switch, but can still be the type
// recorded on a hit, so they are named too.
inline const char* matTypeName(MatType t) {
    switch (t) {
        case MatType::Dielectric:      return "dielectric";
        case MatType::Mirror:          return "mirror";
        case MatType::HalfMirror:      return "halfmirror";
        case MatType::Glossy:          return "glossy";
        case MatType::Fluorescent:     return "fluorescent";
        case MatType::ThinFilm:        return "thinfilm";
        case MatType::Grating:         return "grating";
        case MatType::Mix:             return "mix";
        case MatType::Multilayer:      return "multilayer";
        case MatType::Layered:         return "layered";
        case MatType::DiffuseTransmit: return "translucent";
        case MatType::Filter:          return "filter";
        case MatType::Hair:            return "hair";
        case MatType::Diffuse:         default: return "diffuse";
    }
}

// Whether f(lambda) differs anywhere over the band, read at the centres of `bins` bins (relative
// tolerance 1e-12). One predicate for every such question. A question about what a carrier will
// see asks at the carriers' own grid, kBandProbeBins (bdpt::anyMediumSigmaTChromatic); a physical
// one asks finely enough not to step over a feature (Material::absorbChroma, 1 nm).
template <class F> inline bool variesOverBand(const F& f, int bins = kBandProbeBins) {
    const double step = (LAMBDA_MAX - LAMBDA_MIN) / (double)bins;
    const double a = f(LAMBDA_MIN + 0.5 * step);
    for (int k = 1; k < bins; ++k)
        if (std::fabs(f(LAMBDA_MIN + (k + 0.5) * step) - a) > 1e-12 * (1.0 + std::fabs(a))) return true;
    return false;
}

struct Material {
    MatType type = MatType::Diffuse;
    // reflect means: diffuse albedo / mirror tint / glossy tint / half-mirror
    // reflect-probability, depending on type. For Fluorescent it is the elastic
    // (wavelength-preserving) diffuse albedo.
    Spectrum reflect = constantSpectrum(0.5);
    Spectrum emit    = constantSpectrum(0.0); // emitted radiance vs lambda
    Spectrum ior     = iorConstant(1.5);      // dielectric index vs lambda
    // Nested-dielectric PRIORITY (Schmidt & Budge 2002). Where two dielectric solids
    // overlap in space, the one with the HIGHER priority "wins" that region: its medium
    // fills the overlap and the loser's surface there is a no-op (a coincident/interior
    // face is skipped). This resolves glass-in-water, coatings, and coincident surfaces
    // without a full per-path medium stack. INT_MIN = "unset" — used by the ahead-of-time
    // audit to warn when two overlapping dielectrics both lack an explicit priority (the
    // exterior IOR is then ambiguous). Only consulted for dielectric-like materials.
    int priority = INT_MIN;
    bool hasPriority() const { return priority != INT_MIN; }
    // Interior absorption coefficient sigma_a(lambda) in units of 1/metre, applied
    // Beer-Lambert along the path a photon travels INSIDE a dielectric (colored /
    // attenuating glass; also the `absorb` target a field_material can drive). 0 =
    // colorless (default, bit-identical to before). Consulted inside a dielectric body: a
    // Dielectric's, and a thin-film or multilayer body's substrate (all three join the medium
    // stack -- Renderer::interfaceStep).
    Spectrum absorb  = constantSpectrum(0.0);
    // `absorb` varies over the band (variesOverBand), baked by Scene::build(). A light walk's
    // spectral claim cannot cross such glass even where it is clear at the walk's own wavelength:
    // the photon would go on standing for wavelengths the glass took away.
    bool absorbChroma = false;
    // The characteristic THICKNESS `absorb` was authored against, in scene units, or 0
    // when nobody said. Beer-Lambert absorption is a coefficient per unit length, so on
    // its own it cannot say how dark a piece of this glass looks — that needs a distance,
    // and the ray tracer gets one by measuring the actual path through the solid. The
    // preview rasterizer cannot: its clear pass is order-independent (that is why it needs
    // no depth sort) and so never pairs a front face with its own back face. glTF's
    // KHR_materials_volume states exactly this distance (`attenuationDistance`), so when
    // an importer knows it, recording it here lets the preview show a deep ruby as deep
    // ruby instead of merely reddish. Read only by raster.h's clearTintOf; the tracer
    // ignores it and integrates the real path length.
    double absorbRefDist = 0.0;
    // Diffuse TRANSMISSION albedo vs lambda (MatType::DiffuseTransmit only). The
    // translucent material is a two-lobe Lambertian: `reflect` scatters cosine-
    // distributed into the FRONT hemisphere (+n), `transmit` into the BACK hemisphere
    // (-n). reflect+transmit must be <= 1 per wavelength (the rest is absorbed). Because
    // both lobes are non-specular, a directly-viewed translucent solid CONNECTS to the
    // pinhole and is visible in mode B (unlike clear dielectric, which stays black).
    // Also the per-wavelength TRANSMITTANCE T(lambda) in [0,1] of a MatType::Filter
    // (colored gel / Wratten): the photon passes straight through, surviving with
    // probability T(lambda) and absorbed otherwise — no scattering, no refraction.
    Spectrum transmit = constantSpectrum(0.0);
    double roughness = 0.1;                    // glossy lobe width [0,1]; on a Dielectric it
                                               // roughens the reflected+refracted lobes (frosted)
    bool isLight = false;
    // `glow_only on`: the surface emits and is seen -- by a camera ray, and through the specular
    // surfaces after one (isSpecularType) -- but lights nothing: no emitter samples it, so no mode
    // lights anything with it (Scene::isGlow). Every other emissive surface gets an emitter at load
    // (ftsl.h registerGlows) and lights the scene as a light does.
    bool glowOnly = false;
    // Both faces emit, at one radiance: `two_sided on` on a light block, `emit_two_sided on` on an
    // emissive material. Its light is two emitters, a face each, the front face's and then the back
    // face's (Emitter::backFace), and a hit from behind meets the back face (Scene::markBackFace).
    bool emitsBack = false;
    // The surface a `light` block (or a built-in scene's lamp) makes: it emits and reflects
    // nothing, so a path that meets it can end there. Any other emissive material -- `emit` on
    // a material of its own -- may also reflect, and a path is walked on through it.
    bool reflectsNothing = false;
    // Invisible to CAMERA (primary) rays only — the standard "primary visibility off"
    // of a production renderer, and the reason it exists here: an `light area` is not an
    // abstract emitter, it is two real triangles in the BVH (ftsl.h), so a studio fill
    // flat placed to be seen in a specular rim is also a large solid rectangle that will
    // eventually swing into frame. `gallery_rain`'s left fill panel did exactly that the
    // moment the flyby camera (fov_y 70, yawing) replaced the still one (fov_y 52, fixed)
    // its out-of-frame clearance had been hand-derived for.
    //
    // Semantics, deliberately narrow: ONLY the bounce-0 ray leaving the camera passes
    // through. Every other ray — reflection, refraction, shadow/NEE, photon, light
    // subpath — sees the surface exactly as before, so the flat still lights the scene,
    // still occludes, and still appears in the gold rim it was placed for. Seen THROUGH
    // glass it is visible too, which matches PBRT/Cycles/Arnold: a refracted ray is not a
    // camera ray. The one thing you lose is the direct view, which is the whole point.
    //
    // Enforced in Scene::closestHit(..., skipCamHidden) by rejecting the primitive BEFORE
    // it is intersected — every prim type carries `matId`, so the test is a load and a
    // compare, and a hidden surface costs strictly less than a visible one.
    bool hideCamera = false;
    // Whether a surface of this material passes light straight on, unbent (passesStraight): a gel, a half
    // mirror, or a mix or layered material with such a child. Set by Scene::build, from the children.
    bool straight = false;
    // PER-OBJECT RENDER MODE (0.386.0): `mode D` / `mode J` on a material, or on an object or
    // group (the loader then gives the object its own copy of each material it uses, with this
    // set). -1 = untagged, i.e. the camera's mode. Read only by the bidirectional family: each
    // camera path is ROUTED by the most capable mode among the surfaces and media its camera end
    // meets up to and including its first non-specular vertex, and mode J's merges run only on a
    // J-routed path (bdpt::routeOfEye, design.md "Per-object modes"). ROUTE_D / ROUTE_J below.
    int route = -1;
    // A routed copy's original (the material the loader copied for `mode`), or -1 for an
    // original. The copies differ only in `route`, so a dielectric solid built from parts tagged
    // differently is still ONE solid: MediumStack pushes and pops it by this identity
    // (Material::solidId), or a ray entering through a tagged part and leaving through an untagged
    // one would never leave it.
    int routeBase = -1;
    int solidId(int self) const { return routeBase >= 0 ? routeBase : self; }
    // This material's routed copies (index ROUTE_D, ROUTE_J), or -1: what a hit on it through a
    // tagged mesh_instance shades with (MeshInstance::route), the asset's triangles being shared by
    // every placement. Filled by the loader for every copy it made.
    int routeTo[2] = {-1, -1};
    // Spatially-varying diffuse albedo: index into Scene::textures (-1 = use the
    // constant `reflect` spectrum). When set, the reflectance at a hit is the
    // texture's per-texel Jakob-Hanika reflectance sampled at the surface (u,v).
    int reflectTex = -1;
    // Triplanar (box) projection: when > 0, a bound reflectTex is sampled by
    // world-space triplanar projection (three axis planes blended by the surface
    // normal) instead of the per-vertex (u,v) — the value is the world-to-texture
    // scale (repeats per world unit). Set by `uv triplanar [scale <s>]` on the
    // geometry block (spec §9.2). 0 => use the interpolated per-vertex UVs.
    double triplanarScale = 0.0;
    // Spatially-varying NON-albedo scalar parameters (spec §9.4): a bound texture's
    // grayscale value (Texture::scalarAt at the hit u,v) overrides the constant field
    // when >= 0. roughnessTex drives the glossy lobe width; filmThicknessTex drives
    // the thin-film coating thickness (nm) for spatially-varying iridescence
    // (peacock/beetle). -1 => use the constant `roughness` / `filmThickness`. Both use
    // the interpolated per-vertex UVs (no triplanar for scalar params yet).
    int roughnessTex = -1;
    int filmThicknessTex = -1;
    // Tangent-space NORMAL MAP (C6): index into Scene::textures, or -1. When set, the
    // shading normal at a hit is perturbed by the texel's tangent-space normal rotated
    // through the surface TBN frame (see Scene::closestHit). `normalStrength` scales the
    // tangential (x,y) perturbation — 0 disables, 1 is the authored map, >1 exaggerates.
    // The bound texture must be `encoding linear` (a normal map is raw vector data).
    int normalTex = -1;
    double normalStrength = 1.0;
    // Procedural (math-driven) scalar drives (§4): index into Scene::patterns, or -1.
    // A bound pattern is evaluated at the hit point (x,y,z,f,normal,r) and OVERRIDES
    // the constant/texture value — this is how implicit surfaces (which carry no UVs)
    // get spatially-varying roughness, film thickness, and A/B material selection.
    int roughnessPat = -1;
    int filmThicknessPat = -1;
    int mixWeightPat = -1;   // drives child-0 selection prob of a 2-child Mix (see mixResolveChild)
    // Procedural drive on the REFLECT slot: a per-hit MULTIPLIER on whatever the slot
    // otherwise evaluates to (a driven record, a bound reflectTex, or the constant
    // `reflect` spectrum), clamped to [0,1]. -1 = unmodulated. Two spellings collapse
    // here: `reflect pattern:<name>` (also what an inline literal `reflect [0 1](u)`
    // desugars to) puts the pattern in the slot ALONE, so the base is a flat 1.0 and the
    // albedo is greyscale straight from the pattern; `reflect_map pattern:<name>` written
    // beside a spectrum or texture modulates THAT, which is how a pattern gets a tint.
    // Because it is a scalar multiplier it is wavelength-flat by construction — colour
    // still comes from the spectrum/texture, never from the pattern.
    int reflectPat = -1;
    // Same idea on the TRANSMIT slot, read through transmitSlot(): a per-hit multiplier
    // on the constant `transmit` spectrum, clamped to [0,1]. `transmit pattern:<name>`
    // (or `transmit [0 1](u)`) puts the pattern in the slot alone over a flat-1.0 base;
    // `transmit_map pattern:<name>` beside a spectrum modulates that. On a Filter this
    // makes the gel's transmittance vary across its face; on a translucent (two-lobe
    // Lambertian) it varies the back-hemisphere albedo, still under the rhoR+rhoT <= 1
    // energy guard, which is applied AFTER the multiplier at every call site.
    int transmitPat = -1;
    // Same idea on the EMIT slot, read through emitSlot(): a per-point multiplier on the
    // emitted radiance, clamped to [0,1] — a gobo / stained-glass / video-wall profile on
    // an area light. `emit pattern:<name>` (or `emit [0 1](u)`) puts the pattern in the
    // slot alone over a flat-1.0 base; `emit_map pattern:<name>` beside an SPD modulates
    // that, so colour still comes from the spectrum.
    //
    // Emission is the one slot read from BOTH sides of the light transport — as
    // emission-on-hit (a path lands on the emissive surface, PatCtx from the Hit) and as
    // Le at a point drawn by the emitter sampler (NEE / BDPT / forward photon birth,
    // PatCtx from Emitter::samplePointUV). MIS combines those two estimators, so they
    // MUST agree pointwise or the image is biased, not just noisy. That is why the
    // pattern is only accepted where the emitter sampler's (u,v) provably equals the
    // geometry's hit (u,v): a rectangular area light (whose two tris now carry the same
    // corner UVs addQuad uses), a mesh area light (whose EmitTri carries the source
    // triangle's UVs), and a Glow, sampled through a real hit on it. Sphere / tube / spot / env
    // light blocks are rejected at load.
    //
    // The multiplier changes no positional pdf: it is a post-multiplier on radiance and on a born
    // photon's beta, so every estimator stays unbiased whatever it is. It does set how often the
    // emitter is chosen (Emitter::selW, its mean over the surface), so a mostly dark pattern is not
    // sampled as if it were all lit; its points are still drawn uniformly over the surface.
    int emitPat = -1;

    // --- Parametric-record drive (§records) ---------------------------------
    // A material's slots can be driven by parametric records (Scene::records). Each
    // RecBinding fills ONE slot from a per-hit source (a record channel sampled at a
    // driver, a constant stop selector, or a direct scalar expression). The inline
    // `material R(driver)` form and a `material "m" { from R(d) … slot = … }` block's
    // ordered statements both collapse (last-write-wins) into at most one binding per
    // slot here. Empty => no record drive (the material uses its constant slots).
    std::vector<RecBinding> recBindings;
    bool hasRecordBinding() const { return !recBindings.empty(); }
    const RecBinding* recBindingFor(int slot) const {
        for (const auto& rb : recBindings) if (rb.slot == slot) return &rb;
        return nullptr;
    }

    // --- Thin-film / iridescence (MatType::ThinFilm) ------------------------
    // A thin dielectric coating of index filmIor (a spectrum: a constant, or a dispersive film
    // such as glass:titania) and thickness filmThickness (in nanometres) over a substrate whose
    // index is `ior`. Interference between the
    // two coating interfaces yields an angle/wavelength-dependent reflectance
    // (structural colour). With a transparent (real-index) substrate, transport is
    // lossless specular reflect-or-refract, exactly like Dielectric. `substrateK` is
    // the substrate's extinction coefficient kappa (spectral); when non-zero the
    // substrate is absorbing/metallic (complex index n+i*kappa), giving OPAQUE
    // structural colour (oil-on-asphalt, anodised metal, heat-tempered steel): the
    // film reflects the interference fraction R and the transmitted rest is absorbed
    // (no refracted ray). Default 0 -> the exact lossless behaviour is preserved
    // bit-for-bit.
    Spectrum filmIor = constantSpectrum(1.30);  // coating refractive index n1(lambda)
    double filmThickness = 300.0;              // coating thickness in nanometres
    Spectrum substrateK = constantSpectrum(0.0); // substrate extinction kappa (0 = transparent)

    // --- Multilayer thin-film stack (MatType::Multilayer) -------------------
    // An ordered stack of thin dielectric/absorbing layers between the incident
    // medium (air) and the substrate (`ior` + `substrateK`), evaluated with the
    // Abeles characteristic-matrix method (render.h multilayerReflectance). This is
    // the true model for Bragg-stack structural colour: beetle elytra, Morpho
    // wings, nacre, and dichroic/dielectric mirrors. layerN[j]/layerK[j] are the
    // (constant) real/imaginary index of layer j; layerThick[j] its thickness in
    // nanometres. Layer 0 is the outermost (nearest the incident medium).
    std::vector<double> layerN, layerK, layerThick;

    // --- A ROUGH interference reflector (Glossy with iridescence) -----------
    // An opaque thin film (1) or multilayer stack (2) authored with a `roughness`, which the
    // loader turns into a Glossy whose lobe is weighted by the coating's interference
    // reflectance at the microfacet angle (render.h iridescenceR), read from the film / stack
    // fields above. 0 on every other material, a glossy lobe then weighted by `reflect` alone.
    // Unlike the specular coating it stands in for, it has a finite BSDF, so it connects in
    // every mode, the forward camera splat included.
    int iridescence = 0;

    // A coating that takes the transmitted light instead of passing it into a body: a thin film
    // or multilayer stack on an absorbing substrate, or a stack with an absorbing layer, at
    // `lambda`. Such a surface reflects or absorbs, is never entered, and so is no medium
    // (Renderer::interfaceStep, the priority audit).
    bool coatOpaque(double lambda) const {
        if (type != MatType::ThinFilm && type != MatType::Multilayer) return false;
        if (substrateK(lambda) > 0.0) return true;
        for (double k : layerK) if (k != 0.0) return true;
        return false;
    }
    // The first wavelength of the band, on a 1 nm grid, at which a thin film or multilayer stack
    // lets light into its body (not coatOpaque), or -1 where it never does (and for every other
    // type). The one scan every "is this coating ever crossed" question reads (bodyClear).
    double firstClearNm() const {
        if (type != MatType::ThinFilm && type != MatType::Multilayer) return -1.0;
        for (double L = LAMBDA_MIN; L <= LAMBDA_MAX; L += 1.0)
            if (!coatOpaque(L)) return L;
        return -1.0;
    }
    // firstClearNm() >= 0, cached by Scene::finalizePatternSides for the per-hit readers.
    bool bodyClear = false;

    // --- Diffraction grating (MatType::Grating) -----------------------------
    // A reflective diffraction grating with groove period `grooveSpacing` (nm) and
    // grooves running along `grooveDir` (world, projected into the surface plane).
    // A photon of wavelength lambda is diffracted into one of the orders m in
    // [-gratingMaxOrder, gratingMaxOrder], chosen stochastically by an idealised
    // per-order efficiency; the outgoing direction obeys the EXACT vector grating
    // equation  v_t = u_t + m*(lambda/grooveSpacing)*t_hat  (t_hat perpendicular to
    // the grooves, in the surface). So the diffraction ANGLES are physically exact
    // and wavelength-dependent (the rainbow), while the split of energy across
    // orders is a model. m=0 is specular reflection, so with diffraction disabled
    // the grating is a plain mirror. `reflect` is the overall grating reflectivity.
    double grooveSpacing = 1000.0;             // groove period d in nanometres
    Vec3   grooveDir = {1.0, 0.0, 0.0};        // groove direction (world), projected to surface
    int    gratingMaxOrder = 3;                // highest |m| diffraction order considered

    // --- Fiber BCSDF (MatType::Hair) ----------------------------------------
    // Marschner's R / TT / TRT lobes in Chiang's energy-conserving form (src/hair.h).
    // Meant for `curve` / `fur` geometry: the shading code recovers the impact parameter
    // from the hit normal and the fiber tangent, so the intersector stays BCSDF-free.
    // On a non-fiber surface (a sphere, a triangle) `hit.tangent` is the texture-u
    // direction rather than a fiber axis, which is still a well-defined frame — the
    // result just is not a hair.
    double hairEta   = 1.55;   // cuticle IOR (keratin)
    double hairBetaM = 0.3;    // longitudinal roughness [0,1] — how far the R highlight smears along the fiber
    double hairBetaN = 0.3;    // azimuthal roughness [0,1] — how far the lobes smear around it
    double hairAlpha = 2.0;    // cuticle scale tilt, DEGREES; splits R from TRT (the "two highlights")
    // Interior absorption. Authored either directly as sigma_a(lambda) in 1/(fiber
    // radius) units via `hair_sigma_a`, or — far easier to art-direct — as the colour the
    // fiber should end up, `reflect`, inverted through Chiang eq. 9 (`sigmaAFromReflectance`)
    // at load time. `hairSigmaAFromReflect` records which spelling was used; the inversion
    // depends on hairBetaN, so it must run after the whole block is parsed.
    // The cuticle reflectance tint (`specular` on a `type hair` material). 1 = plain
    // dielectric Fresnel, which is what every scene written before this got. Spectral, so a
    // fiber can have a COLOURED sheen -- silver, gold, or a dichroic tint -- which absorption
    // alone cannot express, and pattern-bindable like any other scalar slot.
    // Coverage / `opacity` on a hair material: below 1, a ray passes straight through with
    // probability (1 - opacity). This is what makes hair see-through; absorption alone cannot,
    // because the BCSDF scatters every ray it intercepts. A fraction of the rays intercepted, so
    // the same at every wavelength: one shadow ray's transmittance serves a whole hero bundle.
    double   hairOpacity = 1.0;
    int      hairOpacityPat = -1;
    Spectrum hairSpecular = constantSpectrum(1.0);
    int      hairSpecPat  = -1;
    Spectrum hairSigmaA = constantSpectrum(0.0);
    bool     hairSigmaAFromReflect = true;
    // --- The MEDULLA (Yan et al. 2015/2017) ---------------------------------
    // The scattering core that makes fur fur. `hairKappa` (the medullary index: medulla
    // radius / fiber radius) is the master switch — at its 0 default the fiber is a solid
    // cylinder and the model is exactly stage 1, so no existing scene moves. Real fitted
    // values run 0.36 (human) to 0.91 (deer); fur is mostly medulla.
    //
    // Both coefficients are spectra, in 1/(fiber radius) like `hairSigmaA`, because a
    // medulla is genuinely wavelength-selective when it is pigmented (Carrlee & Horelick
    // found pigment filling brown bear medullas) — and because keeping them spectral costs
    // nothing here and would be a breaking change to add later.
    double   hairKappa       = 0.0;   // medullary index [0, 1)
    Spectrum hairMedullaSigmaS = constantSpectrum(0.0);   // scattering in the medulla
    Spectrum hairMedullaSigmaA = constantSpectrum(0.0);   // absorption in the medulla
    double   hairMedullaG    = 0.0;   // Henyey-Greenstein anisotropy of that scattering

    // --- Fluorescence (MatType::Fluorescent) --------------------------------
    // A photon at lambda excites the dye with probability fluoAbsorb(lambda); the
    // dye then re-radiates (quantum yield fluoYield) at a Stokes-shifted lambda'
    // drawn from the normalized emission SPD fluoEmit. Single-wavelength forward
    // tracing handles this naturally: sample lambda' ~ fluoEmit and the M/pdf
    // ratio cancels, so the throughput weight is just the branch probability.
    Spectrum fluoAbsorb = constantSpectrum(0.0);  // excitation prob epsilon(lambda)
    Spectrum fluoEmit   = constantSpectrum(0.0);  // emission SPD M(lambda') (shape)
    EmissionSampler fluoEmitSampler;              // built from fluoEmit
    double fluoYield = 1.0;                        // quantum yield Q in [0,1]
    // Excitation-wavelength sampler for the BACKWARD tracer, built by
    // finalizeEmitters() from the product absorb(lambda) * g(lambda) where g is the
    // combined illuminant (see Scene::emitSampler). Backward transport has to pick
    // lambda_in *before* it knows anything about it, and drawing it from the
    // illuminant alone (what pre-0.115.0 did) wastes most samples on a narrow-band
    // dye: with `absorb shortpass 480` under a 6500 K illuminant across 360..830 nm
    // most draws land above the absorption edge, return aEff = 0 and contribute
    // literally nothing, while the few that do land in the band carry a large weight.
    // Sampling the product puts every draw inside the band -- an unbiased variance
    // reduction (`-checkfluoro` measures both estimators and their variances), and in
    // mode W it makes the ONE deterministic lambda_in the median of the *excitation*
    // band, the physically meaningful single excitation wavelength, so a narrow-band
    // dye is correct at -spp 1 instead of needing -spp 2 (v0.114.0) or -spp 64
    // (v0.113.x, before the radical inverses were digit-scrambled).
    // Empty (integral == 0) whenever the product vanishes or the material is not
    // fluorescent; callers then fall back to Scene::emitSampler.
    EmissionSampler fluoInSampler;

    // --- Stochastic mix (MatType::Mix) --------------------------------------
    // A probabilistic blend of other materials: a photon (or camera path) picks
    // child k with probability mixWeights[k], then behaves exactly as that child.
    // Weights are constants that must sum to <= 1; any leftover (1 - sum) is the
    // probability the photon is absorbed at the surface. This is the "same
    // machinery" the spec's `layered`/`mix` design calls for — per-photon lobe
    // selection — implemented by resolving the child BEFORE the material switch,
    // so every transport path (forward, backward, CUDA) shares one code path.
    // mixChildren holds indices into Scene::mats; a child may itself be any
    // non-Mix material (nested Mix is disallowed by the parser to keep resolve
    // single-step and the CDF bounded).
    std::vector<int>    mixChildren;               // indices into Scene::mats
    std::vector<double> mixWeights;                // selection probs, sum <= 1

    // Does any program bound to this material (or, for a `mix`, to one of its layers)
    // read the `cavity` variable? Set once at load by ftsl::markCavityReaders. This is the
    // per-hit gate on the cavity probe — the ONLY pattern input that spends rays — so
    // a patterned material that never says `cavity` fires none. See the long note on
    // markCavityReaders for why a scene-wide flag would not do.
    bool readsCavity = false;
    // Light can cross this surface: a dielectric (plain or coated), half mirror, filter,
    // translucent, a thin film or multilayer stack entered somewhere in the band (one on an
    // absorbing substrate or with an absorbing layer throughout is not: coatOpaque), or a
    // mix / layered stack with such a part. Its patterns see the normal,
    // curvature and cavity of the surface's own side (the side ng faces) whichever side a ray
    // arrives from, so a crossing reads the same value both ways (reciprocity); every other
    // surface's see the side being shaded. Set by Scene::finalizePatternSides.
    bool patOwnSide = false;

    // --- Layered (MatType::Layered): a specular coat over a weighted body -------
    // Physical two-layer stack (spec §3.2). The COAT is a reflect-or-enter interface
    // that reuses roughness/roughnessTex for its glossiness (0 = mirror), ior for its
    // index, and filmIor/filmThickness[Tex] for a thin-film (Airy) coat. coatModel
    // picks the interface reflectance: 0 = Fresnel (from ior), 1 = thin-film Airy
    // (iridescent), 2 = manual constant coatSpecular. On entry the BODY selects one
    // lobe from mixChildren/mixWeights (the same unbiased selector as `mix`; leftover
    // 1-Sum absorbs), which then behaves exactly as that child material. The coat R and
    // the body weights partition each incident photon — energy-consistent by design.
    int    coatModel    = 0;      // 0 fresnel, 1 thinfilm, 2 manual(coatSpecular)
    // The coat as a MATERIAL (finalizeLayeredCoats, 0.318.0), or -1 on anything not layered.
    // Every consumer that shades a stack wants a material rather than a set of fields: the
    // BDPT and VCM walks store one resolved material per vertex and evaluate bsdfF/bsdfPdf
    // against it, and the device cannot shade fields at all. The coat's SELECTION probability
    // is not stored here -- it is layeredCoatReflectance at the hit, because it depends on the
    // viewing angle, which is the whole point of a Fresnel coat.
    int    coatChild    = -1;
    // LAYERED-MODES (b). On a body copy: the layered material it lies under, else -1. A walk takes
    // the coat at its arrival (the coin: 1 - R(in) of the light goes in), and the body's lobe takes
    // the coat on its other direction (render.h coatF): a Lambertian body (1 - R(out)) / T-bar, the
    // physical clear coat T(in) T(out) with the escape its albedo already holds on average
    // (coatedAlbedo's 1 - F_dr) given its angle; a directional one sqrt(T(out) / T(in)). -1 under a
    // manual coat too, whose factor is 1.
    int    coatStack    = -1;
    // On the coat copy of a layered material (its coatChild): that layered material, else -1 (a
    // manual coat's too). A walk that takes the coat by the coin weighs its reflection by render.h
    // coatEvalSheen.
    int    coatParent   = -1;
    // The coat copy of a layered material (its coatChild), manual or not. A Fresnel coat's lobe takes
    // its reflectance from the coat's Fresnel term at the pair's half vector, so it adds no multiple
    // scattering; a manual coat's (coatModel 2), whose factor is 1, is a plain lobe and does (render.h
    // glossyMs).
    bool   coatLobe     = false;
    // On a layered material: T-bar, the coat's transmission 1 - R averaged over the outside
    // hemisphere with the cosine, by nm from LAMBDA_MIN (finalizeLayeredCoats). A thin film whose
    // thickness is mapped (a film_thickness texture or pattern: a 0..1 profile of filmThickness)
    // holds `coatTbarNT` rows of it, row r at the thickness r / (NT - 1) of filmThickness, which
    // render.h coatTbarAt interpolates at the hit's; any other coat one row, at its thickness. Empty
    // for a constant coat (coatModel manual: its factor is 1) and anything else.
    std::vector<double> coatTbar;
    int    coatTbarNT   = 1;
    // A3 (0.354.0). `coatScatter` 1 selects the stochastic layered model; `coatMom` is the
    // measured distribution of body-bounce counts before escape, stamped onto the BODY COPY
    // beside coatFdr. It depends on the coat index and the body's lobe but NOT on albedo, so
    // one set serves every wavelength and every albedo. 2 (0.371.0, FTSL `scatter none`) is NO
    // internal bounce at all: light the body sends back up leaves through the coat, none of it is
    // reflected back down. That is glTF's dielectric (`fresnel_mix`: the base colour is the
    // diffuse lobe's albedo, weighted by 1-F), so every glTF `layered` import uses it; the body
    // copy gets coatFdr = 0 and keeps the albedo it was authored with.
    int    coatScatter  = 0;
    int    coatMomN     = 0;
    double coatMom[8]   = { 0, 0, 0, 0, 0, 0, 0, 0 };
    // INTERNAL diffuse Fresnel reflectance of the coat above this body, or 0 when this material
    // is not under one. Set by finalizeLayeredCoats on the per-stack BODY COPIES it makes, and
    // applied in diffuseReflectance / reflectSlot -- the single funnels every albedo passes
    // through, so a textured or record-driven body gets it as surely as a constant one, with no
    // BSDF signature touched anywhere.
    double coatFdr      = 0.0;
    // ABSORPTION INSIDE THE COAT LAYER (A2). `coatAbsorb` / `coatDepth` are authored on the
    // LAYERED parent (`coat { absorb <spectrum> depth <metres> }`); finalizeLayeredCoats copies
    // the spectrum onto each body copy together with the two PATH LENGTHS below, which fold the
    // layer's depth and the cone geometry into constants so shading only pays two exps.
    //   coatPathIo = d * (s_escape_in + s_escape_out)  -- getting in and back out once
    //   coatPathRt = 2 * d * s_tir                     -- one internal round trip after a TIR
    // Both zero unless the coat actually absorbs, which is the common case and costs nothing.
    Spectrum coatAbsorb;          // sigma_a of the coat layer, 1/m (null = clear)
    double coatDepth    = 0.0;    // layer thickness in METRES (not the nm film_thickness)
    double coatPathIo   = 0.0;
    double coatPathRt   = 0.0;
    double coatSpecular = -1.0;   // manual constant reflectance (used iff coatModel==2)
    // Optional per-hit blend mask (spec §9.4): a grayscale texture that drives the
    // selection weight of a 2-child mix. When set (and exactly 2 children), the map
    // value t at the hit is the probability of child 0 (child 1 gets 1-t, no leftover
    // absorption). -1 => use the constant mixWeights above. Resolved via scalarAt.
    int mixWeightTex = -1;

    // Every pattern slot above (Scene::patterns indices, -1 unbound), one list for whatever walks a material's
    // inputs -- the variables it reads (ftsl.h materialFreeInputs: `cavity`, `curv`, an application's free inputs)
    // and an application's substitution into them -- so a slot added to the material is one added here.
    // Each slot's name, in that list's order, for the log (Scene::timeReport). Both lists are counted
    // against kPatSlots, so neither can fall short of the other.
    static constexpr size_t kPatSlots = 8;
    static constexpr const char* kPatSlotNames[] = {"roughness", "film thickness", "mix weight", "reflect",
                                                    "transmit",  "emission",       "hair opacity", "hair specular"};
    static_assert(sizeof(kPatSlotNames) / sizeof(kPatSlotNames[0]) == kPatSlots,
                  "a pattern slot without its name, or a name without its slot");
    std::array<int*, kPatSlots> patSlots() {
        int* const s[] = {&roughnessPat, &filmThicknessPat, &mixWeightPat, &reflectPat,
                          &transmitPat,  &emitPat,          &hairOpacityPat, &hairSpecPat};
        static_assert(sizeof(s) / sizeof(s[0]) == kPatSlots, "patSlots() lists every slot, kPatSlots counts them");
        std::array<int*, kPatSlots> a{};
        for (size_t k = 0; k < kPatSlots; ++k) a[k] = s[k];
        return a;
    }
    std::array<int, kPatSlots> patSlotValues() const {   // patSlots' values, from that one list
        std::array<int, kPatSlots> v{};
        const std::array<int*, kPatSlots> s = const_cast<Material*>(this)->patSlots();
        for (size_t k = 0; k < kPatSlots; ++k) v[k] = *s[k];
        return v;
    }
};

// CURVE-GATHER: a `type diffuse` strand (fur, grass, wire: any curve; `fiberRadius` is its Hit's)
// holds no photon, and modes M and S never gather on one. Their camera walks light it by NEE and go
// on along its diffuse lobe (photonmap_render.h, strandStep), the photon pass deposits nothing on it,
// and the coverage probes pass through it. A gather there would divide the photons on its
// neighbours by a disc's area. A `diffuse_transmit` or fluorescent strand still gathers: the first
// would need a two-sided NEE, the second its wavelength shift. Device twin dGatherlessStrand.
inline bool gatherlessStrand(const Material& m, double fiberRadius) {
    return m.type == MatType::Diffuse && fiberRadius > 0.0;
}

// A PLANAR-SPECULAR (perfect-mirror) material: one whose reflection off a flat face is
// an exact mirror image — a delta lobe with a plain reflectance and no bending — so the
// forward light tracer can connect a photon vertex to the pinhole THROUGH it by
// unfolding the eye across the plane (render.h connectSpecularPlane). This is what
// fills the forward-mode SDS gap for mirrors; see Scene::mirrorPlanes.
//
//  - Mirror     — the case this exists for.
//  - HalfMirror — a lossless reflect/transmit split whose reflect PROBABILITY is, in
//                 expectation, exactly its specular reflectance, so the same estimator
//                 applies with `reflect` read as a coefficient.
//  - Glossy     — only when its lobe is a genuine delta: roughness pinned at 0 with
//                 nothing spatially varying it (a texture or pattern could open the
//                 lobe anywhere on the face, and the connection would then be wrong on
//                 part of it). `mirror` and `glossy roughness 0` are the same surface.
// Everything else either spreads the lobe, bends the path (dielectric, grating), or
// switches wavelength — none of which unfold to a straight line.
inline bool isPlanarMirrorMat(const Material& m) {
    if (m.type == MatType::Mirror || m.type == MatType::HalfMirror) return true;
    return m.type == MatType::Glossy && m.roughness <= 0.0 &&
           m.roughnessTex < 0 && m.roughnessPat < 0 && m.recBindingFor(REC_SLOT_ROUGHNESS) == nullptr;
}
// A `layered` material whose coat is a perfect mirror (FWD-SMOOTH-COAT): roughness 0 with nothing to
// open its lobe (no roughness map). The coat reflects a delta whose reflectance is the coat's own at
// the angle, R(theta) (render.h layeredCoatReflectance), so the forward connections take it as a mirror
// of that reflectance, the body beneath rendering as before. A normal map does not keep it out: the
// connection then images it flat, as it does a normal-mapped mirror (known-issues NMAP-MIRROR-FLAT),
// which beats not imaging it at all.
inline bool isSmoothCoatMat(const Material& m) {
    return m.type == MatType::Layered && m.roughness <= 0.0 && m.roughnessTex < 0 && m.roughnessPat < 0 &&
           m.recBindingFor(REC_SLOT_ROUGHNESS) == nullptr;
}
// A dielectric the glass-sphere connection images (render.h connectSpecularSphere): smooth, with nothing
// to frost it anywhere -- the walks jitter a dielectric's lobes above a roughness of 1e-3 (interfaceStep),
// and a connection solved for a delta would draw frosted glass clear.
inline bool isSmoothDielectricMat(const Material& m) {
    return m.type == MatType::Dielectric && m.roughness <= 1e-3 && m.roughnessTex < 0 && m.roughnessPat < 0 &&
           m.recBindingFor(REC_SLOT_ROUGHNESS) == nullptr;
}
// A material whose body a walk goes inside, onto its MediumStack (render.h interfaceStep): a
// dielectric, or a thin film or multilayer whose substrate lets light through at some wavelength (one
// opaque at every wavelength reflects or absorbs, and is never entered; Material::bodyClear, which
// Scene::finalizePatternSides sets).
inline bool enterableSolidMat(const Material& m) {
    return m.type == MatType::Dielectric || m.bodyClear;   // bodyClear is a coating's alone
}

// What the forward modes' closed-form connections reflect the eye in (Scene::mirrorPlanes,
// mirrorSphereIdx; render.h connectSpecularPlane / connectSpecularSphereMirror): a planar mirror, or a
// smooth coat. Only those connections: everywhere else a coat is a coat. Device twin dMirrorConnectsMat.
inline bool mirrorConnectsMat(const Material& m) { return isPlanarMirrorMat(m) || isSmoothCoatMat(m); }

// Resolve a Mix material to one of its child material indices using a single
// uniform u in [0,1). Returns the chosen child index, or -1 if the photon falls
// in the leftover (1 - sum weights) absorption slice. Non-Mix materials never
// call this. Kept in the header so forward/backward transport share it verbatim.
inline int mixPickChild(const Material& m, double u) {
    double acc = 0.0;
    for (size_t k = 0; k < m.mixChildren.size(); ++k) {
        acc += m.mixWeights[k];
        if (u < acc) return m.mixChildren[k];
    }
    return -1;   // leftover slice -> absorbed
}

// Deterministic counterpart of mixPickChild for the Whitted preview (-mode W), which
// cannot flip a coin without reintroducing the per-pixel noise the mode exists to
// avoid: return the HEAVIEST child (the lobe that carries most of the material's
// response), or -1 if the leftover absorption slice outweighs every child. Ties go to
// the first child, so the choice is stable frame to frame.
inline int mixDominantChild(const Material& m) {
    int best = -1;
    double bestW = 0.0;
    for (size_t k = 0; k < m.mixChildren.size(); ++k) {
        if (m.mixWeights[k] > bestW) { bestW = m.mixWeights[k]; best = m.mixChildren[k]; }
    }
    double sum = 0.0;
    for (size_t k = 0; k < m.mixWeights.size(); ++k) sum += m.mixWeights[k];
    if (1.0 - sum > bestW) return -1;   // leftover absorbs more than any single lobe
    return best;
}

// A classic "green highlighter" fluorophore: absorbs blue/violet strongly, glows
// green (~560 nm). Shared by the fluoro demo scene and the -checkfluoro self-test
// so both exercise the exact same material definition (single source of truth).
inline Material makeFluoroMaterial() {
    Material f;
    f.type = MatType::Fluorescent;
    f.reflect     = constantSpectrum(0.05);         // small elastic base reflectance
    f.fluoAbsorb  = shortPass(480.0, 0.06, 0.85);   // excite below ~480 nm
    f.fluoEmit    = gaussianBand(560.0, 25.0, 1.0); // emit green-yellow
    f.fluoEmitSampler.build(f.fluoEmit, 1.0);
    f.fluoYield   = 0.9;
    return f;
}

// A homogeneous participating medium filling the whole scene (fog / haze). A
// photon travelling a distance travels freely until a collision sampled from
// exp(-sigma_t * t); at the collision it scatters (prob albedo = sigma_s/sigma_t,
// new direction from the Henyey-Greenstein phase function) or is absorbed. Beer-
// Lambert transmittance is captured implicitly by the free-flight sampling (analog
// Monte Carlo), so photon throughput stays unchanged — matching the rest of the
// renderer. Coefficients are spectral, so wavelength-dependent (e.g. Rayleigh
// ~1/lambda^4) fog that scatters blue and transmits red works for free.
// Shape of a medium's optional spatial bound: an axis-aligned box or a sphere. A
// sphere bound fills exactly an object-shaped region (e.g. "the whole inside of a
// glass sphere") — author the same center/radius as the sphere geometry.
// How a bounded medium decides which points it occupies. `Mesh` is true containment of
// an imported triangle mesh, carried as a baked occupancy lattice (see meshvoxel.h) —
// NOT the mesh's AABB, which is what a named mesh used to degrade to.
enum class MediumBound { Box, Sphere, Implicit, Mesh };

// Values of Material::route / Medium::route (0.386.0). Ordered by capability: a path whose camera
// end meets both takes the larger, since mode J's estimator contains mode D's.
enum { ROUTE_D = 0, ROUTE_J = 1 };

// Ratio tracking against a single global majorant -- an unbounded density field's (Medium::majorant has
// no grid to walk) -- goes on to the segment's end or out of the field's far sphere (Medium::farSplit),
// many optical depths away where the field has a floor: once its transmittance is below this, Russian roulette
// (survive with probability Tr / kTrRoulette, then carry kTrRoulette) ends it at no bias, and an exact 0
// ends it outright (Renderer::mediumTransmittance and mediumTransmittanceSpec, the device's
// dMedTransmittance and dMedTransmittanceSpec).
constexpr double kTrRoulette = 1e-6;

// AN UNBOUNDED DENSITY FIELD'S FAR END (UNBOUNDED-FIELD-FAR). No tracking of an arbitrary field toward
// infinity ends: one that thins to nothing keeps its transmittance up, so neither a collision nor the
// roulette ends the walk. So a field with no bounds is tracked only inside its far sphere (Medium::farC,
// farR; Medium::farSplit), which holds all the scene holds, and is COARSE outside it: the shells
// R 2^i <= r < R 2^(i+1) about its centre (i < kFarTailSteps; empty past the last) cut a segment's part
// outside into pieces -- one for each shell it crosses on each side of the line's closest approach to
// the centre -- and over each piece the field is constant, at its value at a point drawn uniformly on it. That is a random medium of its
// own, and every tracker realises it the same way -- free flight, scalar, spectral and multi-point
// transmittance, host (Renderer::farDepth, farCollision) and device (dFarDepth, dFarCollision) -- so
// the modes agree on it; and a segment from a scatter far out costs a few dozen pieces, not a track
// across all that distance. Where the field is smooth over a piece its transmittance is the field's; a
// floor leaves nothing (each shell adds to the optical depth); a field that thins to nothing, even
// exponentially, leaves the sky clear. A transmittance stops counting once the optical depth passes
// kFarTailTau, and is 0: nothing is left to see, and the tracked part inside need not be walked.
constexpr int kFarTailSteps = 24;
constexpr double kFarTailTau = 50.0;
// The far sphere's radius, in scene radii at least (Scene::build widens it to hold all the scene holds).
constexpr double kFarFieldScale = 8.0;

// The chord of the line q + t d (d unit; q the line's point less the sphere's centre) through a sphere of
// radius squared r2: [t0, t1], and true; false where the line misses it, t0 = t1 its closest approach.
inline bool sphereChord(const Vec3& q, const Vec3& d, double r2, double& t0, double& t1) {
    const double b = dot(q, d), disc = b * b - (dot(q, q) - r2);
    const double s = disc > 0.0 ? std::sqrt(disc) : 0.0;
    t0 = -b - s;
    t1 = s - b;
    return disc > 0.0;
}

struct Medium {
    bool enabled = false;
    // `mode D` / `mode J` on the medium block (0.386.0), -1 = the camera's mode. A medium vertex on
    // a camera path's leading chain routes it like a surface does (see Material::route).
    int route = -1;
    Spectrum sigma_a = constantSpectrum(0.0); // absorption coefficient vs lambda
    Spectrum sigma_s = constantSpectrum(0.0); // scattering coefficient vs lambda
    double g = 0.0;                            // HG anisotropy [-1,1] (0 = isotropic)
    // `beam_blur <frac>`: this medium's mode-M beam kernel half-width as a fraction of ITS
    // OWN mean free path, overriding the global -beamblur for this medium only. < 0 = use
    // the global. A soft haze that cannot show detail can take a kernel many times wider
    // than a cloud whose silhouette must stay crisp, and the gather cost (~ radius^2) is
    // then paid only where the smoothing is wanted.
    double beamBlur = -1.0;

    // --- Scattering phase model ---------------------------------------------
    // By default a medium scatters via the smooth single-parameter Henyey-Greenstein
    // lobe above. A medium can instead opt into a physically-based WATER-DROPLET
    // phase (Airy theory, rainbow.h) via `phase rainbow { .. }` in FTSL, which adds
    // the wavelength-dependent rainbow fine structure (primary/secondary bows,
    // supernumeraries, fogbow limit). When `rainbowPhase` is set it OVERRIDES `g`.
    // The shared_ptr keeps Medium copies cheap (the table is a few MB) and is null
    // for the common HG case, so HG media stay bit-identical.
    std::shared_ptr<rainbow::RainbowPhase> rainbowPhase;
    bool rainbow() const { return (bool)rainbowPhase; }

    // ---- ACHROMATIC? (photonbeams.h, ACHROMATIC-PATH BEAMS) ------------------------------
    // 1 when NOTHING about this medium depends on wavelength: flat sigma_s, flat sigma_t, and
    // an HG rather than a rainbow phase. Two consumers, asking two different questions of the
    // same fact:
    //   * the beam GATHER — its per-wavelength tail is exactly sigma_s * phase * CIE, so a
    //     flat medium contributes colour through CIE alone and a beam in it can be folded at
    //     the emitter's mean CIE with zero chromatic variance;
    //   * the forward TRACER — a scatter here is a wavelength-independent event (the free
    //     flight that reached it, the albedo roulette and the HG direction are all flat), so
    //     the achromatic-path claim survives it.
    // Cached rather than computed on demand because the tracer asks it at EVERY medium
    // scatter, and answering honestly means scanning two Spectrum objects across the band —
    // which inside a cloud at albedo 0.9964 would be ~278 whole-band scans per photon.
    // Scene::build() fills it via computeAchromatic(); the default of 0 is the safe answer
    // (classic monochromatic beams) for any medium that somehow never reaches it.
    int achro = 0;
    bool computeAchromatic() const { return !rainbow() && computeAchromaticSigma(); }

    // ---- ACHROMATIC in its COEFFICIENTS only (the phase may still be a rainbow) -----------
    // `achro` above is the conjunction of two independent facts, and 0.256.0 needs them apart.
    // A medium whose sigma_s / sigma_t are flat but whose PHASE is a rainbow table is not
    // achromatic — a beam in it cannot be folded at the emitter's mean CIE, because the phase
    // would then be evaluated at one wavelength and the bow would collapse. But it is also not
    // hopeless: the ONLY wavelength-dependent factor left in the gather is p(cos, lambda), and
    // that is a function of a single scalar the gather already has. So the fold can move from
    // DEPOSIT time to GATHER time — see Scene::bowLut — and a beam whose path was
    // wavelength-independent can paint the whole spectral bow at its own angle instead of one
    // saturated sample of it. Measured on gallery_rain: 83.9% of the rain's beams qualify.
    int achroSigma = 0;
    bool computeAchromaticSigma() const {
        double sLo = 1e300, sHi = -1e300, tLo = 1e300, tHi = -1e300;
        for (int i = 0; i <= 32; ++i) {
            const double lam = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * (double)i / 32.0;
            const double ss = sigma_s(lam), st = sigma_a(lam) + sigma_s(lam);
            sLo = std::min(sLo, ss); sHi = std::max(sHi, ss);
            tLo = std::min(tLo, st); tHi = std::max(tHi, st);
        }
        // A coefficient that is zero across the whole band has no colour to get wrong.
        if (sHi > 0.0 && (sHi - sLo) > 1e-4 * sHi) return false;
        if (tHi > 0.0 && (tHi - tLo) > 1e-4 * tHi) return false;
        return true;
    }
    // Fill `achro` and `achroSigma`. Scene::build() does it for every medium it holds; anything
    // that adds a medium after build() (the built-in `-fog`) must call it, or the medium reads as
    // chromatic: classic monochromatic beams, and no hero bundle through it.
    void bakeAchromatic() {
        achroSigma = computeAchromaticSigma() ? 1 : 0;
        achro      = computeAchromatic()      ? 1 : 0;
    }

    // Phase value p(cos) at wavelength lambda (nm) — equals the solid-angle pdf when
    // the scatter direction is importance-sampled from the phase (both models below).
    double phaseValue(double cosTheta, double lambda) const {
        if (rainbowPhase) return rainbowPhase->eval(cosTheta, lambda);
        return hgPhase(cosTheta, g);
    }
    // Importance-sample a scattered direction about propagation `wi` at wavelength
    // lambda; sets pdfOut to the solid-angle pdf p(cos) of the chosen direction.
    Vec3 phaseSample(const Vec3& wi, double lambda, Pcg32& rng, double& pdfOut) const {
        if (rainbowPhase) return rainbowPhase->sample(wi, lambda, rng, pdfOut);
        Vec3 d = sampleHG(wi, g, rng);
        pdfOut = hgPhase(dot(wi, d), g);
        return d;
    }

    // --- Optional heterogeneous density field (fuzzy / bounded fog) ----------
    // When `density` is non-empty, the base coefficients sigma_a/sigma_s are
    // MULTIPLIED by a dimensionless scalar field density(x,y,z) >= 0 evaluated per
    // point (a compiled pattern program over x y z r, §6.1 of FTSL.md). This shapes
    // the haze into blobs with soft, formula-defined boundaries. Empty => density
    // is 1 everywhere (the classic homogeneous medium; unchanged behaviour).
    std::vector<PatNode> density;
    double densityMax = 1.0;   // majorant: sup of density over `bmin..bmax` (delta/ratio tracking)
    // FTSL-TIME (36a): densityMax was estimated from the field (no `density_max` authored), and
    // the implicit bound's inside sign was read off its field (boundInsideNeg): what a frame
    // whose `t` the medium reads makes again (Scene::refreshTimeProducts, estimateDensityMax).
    bool densityMaxEstimated = false;
    bool boundSignFromField = false;

    // Per-cell control + residual majorant over the bound AABB (majorant.h). Present for
    // any BOUNDED heterogeneous medium; null falls back to the single global `densityMax`,
    // which is what an unbounded density field still uses. Transmittance runs RESIDUAL
    // ratio tracking against it (the deterministic exp(-control) carries the bulk of the
    // attenuation, which is what makes an optically thick cloud converge at all — see the
    // header comment in majorant.h for the measured numbers), and collision sampling uses
    // the tight per-cell sup `ctrl + res` instead of the global majorant. Shared so Medium
    // copies stay cheap, like `vdb` / `boundGrid`.
    std::shared_ptr<MajorantGrid> majorant;

    // --- Optional gradient-index (GRIN) refractive field n(x,y,z) ------------
    // When `ior` is non-empty, this region is a GRADIENT-INDEX medium: light
    // rays do NOT travel straight through it — they bend continuously, obeying
    // the Eikonal ray equation d/ds(n · dr/ds) = ∇n. `ior` is a compiled pattern
    // program over world `x y z r` (same VM as `density`), giving the local
    // refractive index n(x,y,z) (≥ ~1). The tracer integrates the ray in small
    // steps of `iorStep` world units inside the region's bound (so a GRIN medium
    // needs a `bounds{}`), using central differences of n for ∇n. This produces
    // mirages, gradient lenses, hot-air shimmer, etc. A GRIN region may also be
    // absorbing/scattering, but the classic use is a clear bending field
    // (sigma_a = sigma_s = 0). The one canonical marcher lives in grin.h and is
    // shared by the CPU backward tracer (mode R), the CPU forward light tracer
    // (modes A/B/C), the photon-map / SPPM gathers (modes M/S) and the GPU twins
    // of all of them (dGrinMarch) — all bend rays identically. BDPT (mode D)
    // REFUSES GRIN scenes (its straight-line connection geometry / MIS would be
    // biased); use mode A/B/C, M/S or R instead.
    //
    // A GRIN region that ALSO scatters/absorbs has its medium integrated ALONG THE
    // CURVE since 0.198.0 (grin.h's per-sub-segment hook). Before that the marcher
    // advanced the ray over the whole bent span with no medium interaction and each
    // tracer sampled media only on the short straight remainder, which deleted
    // essentially all of such a medium's scattering.
    std::vector<PatNode> ior;   // compiled n(x,y,z) program; empty => not GRIN
    double iorStep = 0.0;       // Eikonal march step (world units); 0 => auto from bound

    // --- Optional imported .vdb/.nvdb sparse volume (baked to a dense grid) -----
    // When set, the density multiplier is TRILINEARLY sampled from a real NanoVDB
    // FloatGrid (`density vdb:"cloud.nvdb"`) instead of a formula. Shared so copies
    // of the Medium stay cheap. The grid's world AABB seeds the medium bound and
    // its peak value seeds densityMax. Takes precedence over the `density` formula.
    std::shared_ptr<VdbGrid> vdb;

    // --- Optional MESH containment lattice (boundShape == MediumBound::Mesh) ----
    // Occupancy (1 inside / 0 outside) baked from a named mesh's triangles by
    // meshvox::voxelizeSolid, sampled trilinearly so the 0.5 threshold lands on a
    // smooth interpolated isosurface rather than on voxel faces. Distinct from `vdb`
    // above on purpose: `vdb` REPLACES the density field, whereas this only decides
    // membership, so a `density` formula still multiplies on top and shapes the fog
    // WITHIN the mesh silhouette — the same semantics a named isosurface bound has.
    std::shared_ptr<VdbGrid> boundGrid;
    // A FEATHERED lattice (`feather`, meshvox::featherGrid) ramps from 0 on the silhouette's own
    // voxels to 1 that far inside, and the density follows it -- occupancy times the field --
    // rather than stepping at its 0.5 crossing, which would only move the hard edge inward. An
    // unfeathered one keeps the 0.5 isosurface. Set only when the lattice really ramps.
    bool boundRamp = false;
    // What the mesh bound makes of the density at p: the feathered occupancy, or 1 inside the
    // 0.5 isosurface of a binary lattice; 0 outside. The device's dMeshWeight is its twin, and
    // every reader of the lattice goes through one or the other.
    double meshWeight(const Vec3& p) const {
        if (!boundGrid) return 0.0;
        const double occ = boundGrid->sample(p);
        if (boundRamp) return occ > 0.0 ? std::min(1.0, occ) : 0.0;
        return occ >= 0.5 ? 1.0 : 0.0;
    }
    bool insideMesh(const Vec3& p) const { return meshWeight(p) > 0.0; }

    // --- Optional volumetric blackbody EMISSION (fire) ----------------------
    // When `temperature` is set (a second imported grid giving T in Kelvin per
    // voxel, e.g. the "temperature" grid of a multi-grid fire `.vdb`), the medium
    // EMITS thermal radiation: the local emission SOURCE radiance is
    //   L_e(x,λ) = emissionScale · blackbodyEmissionRadiance(T(x), λ)
    // added to the volume rendering equation as the emission term σ_a·L_e
    // (Kirchhoff's law: the same soot that absorbs also radiates), so hot dense
    // regions glow. This turns an imported fire `.vdb` into a self-illuminating
    // volumetric emitter. Null `temperature` => no emission (unchanged media).
    // Imported temperature grids typically store RELATIVE temperature in arbitrary
    // units (e.g. this OpenVDB fire sample peaks at ~46, not ~1500 K), so we map the
    // raw grid value to a physical Kelvin by peak-normalising: T(x) =
    // emitKelvin · grid(x)/tempPeak. `emitKelvin` (grammar `emission_kelvin`) is the
    // temperature of the HOTTEST voxel (default 1500 K — a yellow flame); cooler
    // voxels scale down linearly (redder + dimmer, Wien + Stefan-Boltzmann). This is
    // robust to whatever units the grid was authored in. `tempPeak` is the grid's raw
    // maxVal, captured at load.
    std::shared_ptr<VdbGrid> temperature;   // raw relative temperature grid (0 => cold)
    double tempPeak    = 1.0;               // raw grid peak (for peak-normalisation)
    double emitKelvin  = 1500.0;            // Kelvin of the hottest voxel
    double emissionScale = 1.0;             // brightness multiplier on the Planck term

    bool emissive() const { return (bool)temperature; }

    // Physical temperature (Kelvin) at a world point; 0 outside the grid / cold.
    double temperatureAt(const Vec3& p) const {
        if (!temperature) return 0.0;
        double raw = temperature->sample(p);
        if (raw <= 0.0) return 0.0;
        return emitKelvin * (raw / (tempPeak > 0.0 ? tempPeak : 1.0));
    }
    // Volumetric emission at a point (>= 0): the radiance a fire adds per unit length of a
    // ray, in every direction alike -- the RTE's emission coefficient as THIS renderer defines
    // it, with no sigma_a factor and no density: the forward tracer births fire photons at
    // exactly this density (render.h), and mode R's fireSegment integrates exactly this, so the
    // two agree by construction. `emission_scale` sets the brightness.
    double emissionAt(const Vec3& p, double lambda) const {
        return emissionAtKelvin(temperatureAt(p), lambda);
    }
    // ...from a temperature already looked up, so a bundle reads the grid once per point.
    double emissionAtKelvin(double kelvin, double lambda) const {
        if (kelvin <= 0.0) return 0.0;
        double Le = emissionScale * blackbodyEmissionRadiance(kelvin, lambda);
        return Le > 0.0 ? Le : 0.0;
    }

    // --- Optional spatial bound (localized / per-object fog) ----------------
    // When `bounded`, the medium exists only inside a region: an axis-aligned box
    // [bmin,bmax] (`boundShape == Box`) or a sphere centered `bcenter` radius
    // `bradius` (`boundShape == Sphere`, e.g. the interior of a glass sphere). A
    // photon's fog interaction and connect-transmittance are clipped to the ray's
    // overlap with the region. Unbounded => the medium fills the whole scene. For a
    // sphere bound, bmin/bmax hold the sphere's AABB (used by the density majorant
    // grid estimate) so heterogeneous density fields work inside a sphere too.
    bool bounded = false;
    MediumBound boundShape = MediumBound::Box;
    Vec3 bmin{0, 0, 0}, bmax{0, 0, 0};
    Vec3 bcenter{0, 0, 0};
    double bradius = 0.0;

    // --- Optional implicit/isosurface bound (fog shaped by a named field) ------
    // When `boundShape == Implicit`, the medium fills the region inside a compiled
    // scalar field program: a point p is INSIDE when fieldEval(p) < 0 (if
    // boundInsideNeg) or > 0 (otherwise). bmin/bmax hold the field's AABB (for the
    // majorant grid and ray clipping). This lets fog take the exact shape of a
    // metaball / SDF isosurface authored elsewhere in the scene by name.
    std::vector<FieldNode> boundField;      // compiled field nodes (world-space)
    std::vector<PatNode>   boundFieldExpr;  // shared expression pool for the field
    bool boundInsideNeg = true;             // inside test: fieldEval < 0 (true) or > 0

    double sigmaT(double lambda) const {
        return std::max(0.0, sigma_a(lambda) + sigma_s(lambda));
    }
    double albedo(double lambda) const {       // single-scattering albedo sigma_s/sigma_t
        double s = std::max(0.0, sigma_s(lambda));
        double t = s + std::max(0.0, sigma_a(lambda));
        return t > 0.0 ? s / t : 0.0;
    }
    // Does this medium absorb or scatter anywhere in the rendered band? False for a pure
    // index field (a GRIN lens with no extinction), which only bends rays.
    bool attenuates() const {
        for (double l = 360.0; l <= 830.0; l += 5.0)
            if (sigmaT(l) > 0.0) return true;
        return false;
    }

    // Inside-test for an implicit-shaped bound: is world point p within the field?
    bool insideField(const Vec3& p, const PatTables* tabs = nullptr) const {
        double f = fieldEval(boundField.data(), (int)boundField.size(), p,
                             boundFieldExpr.data(), tabs);
        return boundInsideNeg ? (f < 0.0) : (f > 0.0);
    }

    // A medium is "heterogeneous" (needs delta/ratio tracking rather than an exact
    // analytic free-flight) when it has a density field OR an implicit bound, since
    // an implicit membership makes the effective density spatially varying (1 inside,
    // 0 outside) even when the base coefficients are constant.
    bool heterogeneous() const {
        return !density.empty() || vdb || boundShape == MediumBound::Implicit ||
               boundShape == MediumBound::Mesh;
    }

    // Dimensionless density multiplier at a world point (>= 0). 1 for a homogeneous
    // medium. Evaluated by the shared pattern VM (x y z r live; f/normal/uv read 0).
    // For an implicit bound the multiplier is 0 outside the field (the medium simply
    // does not exist there), so delta/ratio tracking carves out the exact iso-shape.
    // `tabs` publishes the scene's `grid:`/`scatter:` tables, so a density field can be
    // a SAMPLED volume (`density "grid:rho(x, y, z)"`) rather than only a formula. It is
    // a parameter, not a member, because it points into Scene's vectors — see PatTables.
    double densityAt(const Vec3& p, const PatTables* tabs = nullptr) const {
        if (boundShape == MediumBound::Implicit && !insideField(p, tabs)) return 0.0;
        if (boundShape == MediumBound::Mesh) {
            const double w = meshWeight(p);   // exactly 1 inside an unfeathered bound
            return w > 0.0 ? w * densityFieldAt(p, tabs) : 0.0;
        }
        return densityFieldAt(p, tabs);
    }

    // The density FIELD alone, with no membership carve — i.e. what `densityAt` would
    // return if every point were inside the bound. This exists for majorant estimation:
    // an implicit/mesh membership multiplies the field by a weight in [0, 1] (0 or 1, but for
    // a feathered mesh), so the field's own
    // peak is always a valid (conservative) majorant, whereas sampling `densityAt` on a
    // coarse grid can miss a thin or low-volume-fraction shape entirely and majorise to
    // ~0, which would make delta/ratio tracking silently drop the medium.
    double densityFieldAt(const Vec3& p, const PatTables* tabs = nullptr) const {
        if (vdb) return vdb->sample(p);   // imported .nvdb volume (trilinear)
        if (density.empty()) return 1.0;
        PatCtx c = makePatCtx(p, 0.0, Vec3(0, 0, 0));
        patBindTables(c, tabs);
        double d = patternEval(density.data(), (int)density.size(), c);
        return d > 0.0 ? d : 0.0;
    }

    // The global majorant a density field with no authored `density_max` gets: 1.3 times the
    // uncarved field's peak (densityFieldAt: a carve only lowers it) over a 25^3 lattice of the
    // bound, or 1 where that peak is 0. The loader's estimate, and a frame's where the field
    // reads `t` (Scene::refreshTimeProducts).
    double estimateDensityMax(const PatTables* tabs) const {
        const Vec3& lo = bmin;
        const Vec3& hi = bmax;
        const int NS = 24;
        double peak = 0.0;
        for (int iz = 0; iz <= NS; ++iz)
        for (int iy = 0; iy <= NS; ++iy)
        for (int ix = 0; ix <= NS; ++ix) {
            Vec3 p{ lo.x + (hi.x - lo.x) * ix / NS,
                    lo.y + (hi.y - lo.y) * iy / NS,
                    lo.z + (hi.z - lo.z) * iz / NS };
            peak = std::max(peak, densityFieldAt(p, tabs));
        }
        const double dmax = 1.3 * peak;
        return (dmax > 0.0) ? dmax : 1.0;
    }
    // An implicit bound's inside sign read off its field: inside is f <= 0 where the field is not
    // positive at the bound's centre (an SDF or CSG of them), else f > 0.
    bool fieldInsideNegAtCentre(const PatTables* tabs) const {
        const Vec3 ctr = (bmin + bmax) * 0.5;
        return fieldEval(boundField.data(), (int)boundField.size(), ctr, boundFieldExpr.data(), tabs) <= 0.0;
    }
    // The local majorant grid (majorant.h) over the bound, from densityAt (the carved field: a
    // cell outside the bound really is vacuum), into `majorant` -- a new grid, as a copy of the
    // medium may hold the old -- or none where it would not be valid. False when a stop cut it
    // short. `log`: say its shape on stderr, as the loader does.
    bool buildMajorant(const PatTables* tabs, bool log) {
        auto grid = std::make_shared<MajorantGrid>();
        if (!buildMajorantGrid(*grid, bmin, bmax, [&](const Vec3& p) { return densityAt(p, tabs); }))
            return false;
        majorant.reset();
        if (!grid->valid()) return true;
        if (log) {
            double sumC = 0.0, sumR = 0.0, maxR = 0.0; size_t empty = 0;
            for (size_t k = 0; k < grid->cells(); ++k) {
                sumC += grid->ctrl[k]; sumR += grid->res[k];
                maxR = std::max(maxR, (double)grid->res[k]);
                if (grid->ctrl[k] + grid->res[k] <= 0.0f) ++empty;
            }
            const double inv = 1.0 / (double)grid->cells();
            std::fprintf(stderr,
                "[medium] majorant grid: %dx%dx%d cells (%.3g m), %.1f%% vacuum, "
                "mean control %.3f, mean residual %.4f (peak %.3f) vs global majorant %.3f\n",
                grid->nx, grid->ny, grid->nz, grid->cell.x,
                100.0 * (double)empty * inv, sumC * inv, sumR * inv, maxR, densityMax);
        }
        majorant = grid;
        return true;
    }
    // --- Gradient-index (GRIN) helpers ---------------------------------------
    bool grin() const { return !ior.empty(); }
    // Whether `ior` reads no variable of the point (patternIsUniform): a literal, an expression of
    // literals, or one of the frame's time `t` -- one index everywhere, whatever the time. Set by
    // Scene::refreshMediaFlags (at every build, and after a strip changes `ior`), so bends() costs
    // nothing on the shadow queries and march steps that ask it; false until then, which bends.
    bool iorUniform = false;
    // Whether the region bends a ray: a GRIN field that is not uniform (a uniform index has no
    // gradient, and the region's boundary refracts nothing -- grin.h), so a straight segment through
    // one is still a path.
    bool bends() const { return grin() && !iorUniform; }

    // Local refractive index n at a world point (>= a small floor). 1 when this
    // is not a GRIN medium. Evaluated by the shared pattern VM (x y z r live).
    double nAt(const Vec3& p, const PatTables* tabs = nullptr) const {
        if (ior.empty()) return 1.0;
        PatCtx c = makePatCtx(p, 0.0, Vec3(0, 0, 0));
        patBindTables(c, tabs);
        double n = patternEval(ior.data(), (int)ior.size(), c);
        return n > 1e-3 ? n : 1e-3;
    }
    // ∇n at a world point via central differences with step h (world units).
    Vec3 gradNAt(const Vec3& p, double h, const PatTables* tabs = nullptr) const {
        double inv = 0.5 / h;
        double gx = nAt(p + Vec3(h, 0, 0), tabs) - nAt(p - Vec3(h, 0, 0), tabs);
        double gy = nAt(p + Vec3(0, h, 0), tabs) - nAt(p - Vec3(0, h, 0), tabs);
        double gz = nAt(p + Vec3(0, 0, h), tabs) - nAt(p - Vec3(0, 0, h), tabs);
        return Vec3(gx, gy, gz) * inv;
    }
    // Point-in-bound test (a GRIN region must be bounded). Mirrors clipToBounds'
    // membership: sphere chord / AABB / implicit field. Unbounded => everywhere.
    bool insideBound(const Vec3& p, const PatTables* tabs = nullptr) const {
        if (!bounded) return true;
        if (boundShape == MediumBound::Sphere) {
            Vec3 d = p - bcenter;
            return dot(d, d) <= bradius * bradius;
        }
        if (boundShape == MediumBound::Implicit) return insideField(p, tabs);
        if (boundShape == MediumBound::Mesh) return insideMesh(p);
        return p.x >= bmin.x && p.x <= bmax.x && p.y >= bmin.y &&
               p.y <= bmax.y && p.z >= bmin.z && p.z <= bmax.z;
    }

    // An unbounded density field's far sphere (UNBOUNDED-FIELD-FAR, kFarTailSteps), about farC of radius
    // farR: the field is tracked inside it and coarse outside. It holds everything the scene holds -- its
    // geometry and bounded media, its movers' sweep and the discs a sky or sun photon starts on, its
    // spots and collimated lights (Scene::build), every camera (Scene::farCover) -- so a segment between
    // two of them is tracked whole.
    // farR 0: none (a bounded medium, or a homogeneous one, whose infinite extent is analytic).
    Vec3 farC{0, 0, 0};
    double farR = 0.0;
    // The part of the line o + t d (d unit) inside the far sphere, [tin, tout]; where the line misses it,
    // tin = tout, its closest approach to farC. Where there is no sphere, the whole line.
    void farSplit(const Vec3& o, const Vec3& d, double& tin, double& tout) const {
        if (!(farR > 0.0)) { tin = -1e300; tout = 1e300; return; }
        sphereChord(o - farC, d, farR * farR, tin, tout);
    }
    // Clip a ray (o + t*d, t in [t0,t1]) to the bound, returning the sub-interval
    // [ta,tb] that lies inside the medium. Returns false if the ray misses the box.
    // Unbounded media pass the interval through unchanged.
    bool clipToBounds(const Vec3& o, const Vec3& d, double t0, double t1,
                      double& ta, double& tb) const {
        if (!bounded) { ta = t0; tb = t1; return t1 > t0; }
        if (boundShape == MediumBound::Sphere) {
            // Ray (o + t*d) ∩ sphere → the [ta,tb] chord inside the sphere, intersected
            // with [t0,t1]. Origins inside the sphere give a negative near root (clamped
            // to t0). No hit / chord outside [t0,t1] => the ray never enters the fog.
            Vec3 oc = o - bcenter;
            double A = dot(d, d);
            double B = 2.0 * dot(oc, d);
            double C = dot(oc, oc) - bradius * bradius;
            double disc = B * B - 4.0 * A * C;
            if (disc <= 0.0 || A <= 0.0) return false;
            double sd = std::sqrt(disc);
            double s0 = (-B - sd) / (2.0 * A), s1 = (-B + sd) / (2.0 * A);
            double lo = std::max(t0, s0), hi = std::min(t1, s1);
            if (lo > hi) return false;
            ta = lo; tb = hi; return tb > ta;
        }
        return clipRayBox(bmin, bmax, o, d, t0, t1, ta, tb);
    }
};

// A flat rectangular contact sensor (model A) spanning origin + s*uAxis + t*vAxis.
struct Sensor {
    Vec3 origin, uAxis, vAxis; // uAxis/vAxis are full edge vectors
    Film film;
    void alloc() { film.alloc(); }
};

// Emitter surface shape. A Quad is the rectangle origin + s*u + t*v (s,t in
// [0,1]) with one-sided Lambertian emission along `normal`. A Sphere is a solid
// glowing ball of radius `radius` centred at `origin`, emitting Lambertian from
// every surface point about that point's outward normal (so exactly the
// hemisphere facing a receiver contributes — handled by the per-sample normal).
// A Spot is a point at `origin` radiating only into a cone about `beamDir`, with
// a smoothstep penumbra between the inner and outer half-angles (spotCosInner /
// spotCosOuter); it has no surface area, so its "geometric weight" is the
// falloff-weighted solid angle spotOmega instead of area*PI.
// An Env is an infinitely-distant environment: a constant radiance L_env(lambda)
// arriving from every direction. Its "geometric weight" is the emitted-power
// phase-space volume 4*PI^2*R^2 (R = scene bounding radius), so total power =
// emitIntegral*4*PI^2*R^2; forward photons are emitted from a disk of radius R on
// the bounding sphere and the backward tracer picks it up on ray misses.
// A Mesh emitter is an arbitrary emissive triangle soup sharing one SPD/material:
// samplePoint area-samples uniformly across all its triangles (pick a tri by a
// cumulative-area CDF, then barycentric point), so a glowing OBJ / tessellated shape
// acts as one area light. Its "geometric weight" is the same area*PI as a quad.
// A Sun emitter is a DISTANT DIRECTIONAL light: an infinitely-far disc of angular
// radius `theta` about `beamDir`, so every point of the scene sees it in the same
// direction and at the same radiance. It is the counterpart of Env for a *small*
// bright feature: forward emission fires PARALLEL photons across the scene's
// projected cross-section (every photon enters the scene — none are wasted aiming
// at a 6.8e-5 sr feature from a uniform sphere), and the backward/photon-map tracers
// next-event-estimate it inside its cone with pdf 1/Omega. That is what separates a
// ~1e5x-brighter-than-sky sun from the env importance sampler, which is why a daylight
// scene lit by `light sun` converges like any single-light scene while the same sun
// baked into an HDRI produces fireflies (see known-issues, K2 follow-up).
// Glow: an emissive analytic primitive -- an isosurface or CSG solid, or a sphere whose emission a
// pattern varies -- sampled by the lines through its box (Scene::glowSamplePoint, the Crofton draw).
// Append new shapes at the END: render_cuda.cu's DEmitter::shape is `(int)shape`.
enum class EmitterShape { Quad, Sphere, Spot, Env, Cylinder, Mesh, Sun, Glow };

// SPECTRAL FOLD QUADRATURE (Emitter::foldCie / foldLam; used by render.h's photon tracer
// and photonbeams.h's beam records). The achromatic fold replaces a beam's noisy
// CIE(lambda_hero) sample with the emitter's mean response cieMean = E_lam[CIE(lam)]; the
// SPECTRAL fold generalises it to E_lam[CIE(lam) * T(lam)], where T is the running ratio of
// the path's spectral throughput at lam versus at the hero wavelength. That expectation
// needs a QUADRATURE over lambda, and this is its bin count: the band is split into
// kFoldBins intervals of EQUAL SPD MASS, so every bin carries the same 1/K of the emission
// probability and the sum of the per-bin CIE means is exactly cieMean (the unweighted case
// therefore stays bit-identical to the plain achromatic fold).
//
// 12 is chosen because the thing being integrated is a product of two smooth curves — the
// CIE observer and a surface reflectance — over ~360 nm. Reflectance spectra in this engine
// are either constants, blackbody/measured curves, or RGB-upsampled Jakob-Hanika sigmoids,
// none of which carry structure narrower than ~30 nm, which is what 12 bins resolve. Going
// higher costs a per-bin reflectance evaluation on every diffuse bounce of every photon for
// no visible gain; going lower starts to alias the observer's sharp blue lobe.
static constexpr int kFoldBins = 12;

// Smoothstep spotlight falloff as a function of cos(angle-off-axis). 1 inside the
// inner cone, 0 outside the outer cone, cubic-smooth (3t^2-2t^3) in the penumbra.
inline double spotFalloff(double ct, double cosInner, double cosOuter) {
    if (ct >= cosInner) return 1.0;
    if (ct <= cosOuter) return 0.0;
    double t = (ct - cosOuter) / (cosInner - cosOuter);
    return t * t * (3.0 - 2.0 * t);
}

// A single emitter. Each carries its own SPD; `power` = emitIntegral * geomWeight
// is the emitter's total emitted power and doubles as the selection weight for the
// power-weighted CDF. The geometric weight is area*PI for area/sphere lights and
// the falloff-weighted solid angle spotOmega for a spot. For a collimated Quad
// every photon fires along `beamDir` from that quad (the prism demo).
// One triangle of a Mesh emitter, precomputed for uniform area sampling: v0 is a
// vertex, e1/e2 are the two edge vectors from it, nrm is the unit geometric normal,
// and cumArea is the running (inclusive) sum of triangle areas up to and including
// this one — so a binary search over cumArea picks a triangle in proportion to area.
struct EmitTri {
    Vec3 v0, e1, e2, nrm;
    double cumArea = 0.0;
    double reach = 0.0;   // triReach of its corners: a sampled point's pattern hair, as a hit's
    // The source triangle's texture coordinates, so a sampled point can report the SAME
    // (u,v) the ray-hit path interpolates (geometry.h: uv = b0*uv0 + b1*uv1 + b2*uv2).
    // Only read when an emission pattern is bound; stored as uv0 + the two uv edges to
    // mirror the v0/e1/e2 layout above.
    Vec3 uv0{0, 0, 0}, uvE1{1, 0, 0}, uvE2{1, 1, 0};
    // The source triangle (Scene::tris), whose vertex keys a deforming emitter's sample reads.
    int tri = -1;
};

struct Emitter {
    Vec3 origin, u, v, normal;
    // Quad only: the PATCH's own orientation, `normalize(cross(u,v))` turned to the side `normal`
    // points to, and whether the authored `normal` leans off it.
    //
    // A LEANING `normal` AIMS THE PANEL (0.384.0): the patch stays where it is, and throws the
    // light the same patch turned to face `normal` would throw, in every direction in front of
    // its own plane -- what an asymmetric wall-washer's optics do. With w the unit direction
    // leaving the patch, cos_a = w.normal and cos_g = w.nGeom:
    //
    //   radiance           Le * cos_a / cos_g     where cos_a > 0 and cos_g > 0, else 0
    //   intensity / area   Le * cos_a             (radiance times the patch's projected area)
    //   total flux         Le * area * aimNorm,   aimNorm = PI * (1 + cos t) / 2 for a tilt t
    //
    // Nothing leaves behind the plane: an aimed panel cannot reach there, so the turned panel's
    // light that would is not emitted, and aimNorm is that much under PI. The functions below are
    // the one definition every estimator reads (aimCos, aimRadiance, aimDirPdf, sampleAimDir);
    // `normalTilted` is false for every panel whose normal stands straight out of it, and the
    // readers keep their original float expressions then, so such a scene is bit-identical.
    Vec3 nGeom{0, 0, 0};
    bool normalTilted = false;
    double aimNorm = PI;
    double area = 0.0;
    EmitterShape shape = EmitterShape::Quad;
    // The pattern frame its emission pattern is read in (Scene::patFrames), or -1: world space --
    // the frame its triangles' hits read theirs in, so a light sampled and a light hit agree.
    int patFrame = -1;
    // Its motion set (Scene::motionSets), or -1: it holds still. A light moves only rigidly (the
    // loader keeps one its keys would scale or shear at the instant), so every length, area and
    // angle of it stands at every time (Scene::lightPointNow and its kin).
    int motion = -1;
    // Index into Scene::mats of the emissive material on this light's GEOMETRY
    // (area/sphere lights add both an emitter and a matching emissive surface), or
    // -1 for lights with no geometry (spot/env/collimated). BDPT needs this to map a
    // camera-ray hit on a light surface back to its emitter for the s=0 MIS term
    // (pdfLightOrigin = selection prob * 1/area). Set by the scene builders.
    int matId = -1;
    // The back face of a two-sided surface's light (Material::emitsBack): the emitter before it is
    // the front face's, alike but for the side it emits from (Scene::backFaceOf).
    bool backFace = false;
    double radius = 0.0;      // sphere radius (Sphere); tube radius (Cylinder)
    // Cylinder (fluorescent-tube) light: `origin` is the base-cap center, `v` is the
    // axis vector (its length = the tube length), and `u`/`normal` are an orthonormal
    // radial basis; the lateral surface is sampled uniformly (area = 2*PI*radius*|v|).
    // When `caps` is set the two circular end discs also emit (a closed glowing
    // capsule): area = 2*PI*r*|v| + 2*PI*r^2 and samplePoint draws all three regions.
    bool caps = false;        // Cylinder: also emit from the two end-cap discs
    bool collimated = false;
    Vec3 beamDir{1, 0, 0};    // collimated fire direction / spot axis
    double spotCosInner = 1.0, spotCosOuter = 1.0; // spot penumbra cosines (Spot)
    double spotOmega = 0.0;   // spot falloff-weighted solid angle = PI*(2-ci-co)
    // Env: phase-space weight 4*PI^2*R^2. Sun: the same quantity for a cone light,
    // Omega*PI*R^2 (cone solid angle x the scene's projected disc). Both set in build()
    // because both depend on the scene bounding sphere.
    double envGeom = 0.0;
    // Sun only: the radius of the disc a BDPT-family light subpath starts on (bdpt.h
    // sampleSunOrigin), perpendicular to beamDir one scene radius upstream of the centre. A
    // disc of radius R would do for a beam exactly along beamDir, but a ray tilted by up to the
    // cone's half-angle theta reaches a point of the bounding sphere from as far out as
    // R (1 + sin theta) / cos theta (the sphere's support in the direction (1, tan theta)), and a
    // point no subpath can start from has no light-tracing strategy for MIS to weigh against.
    // Set in build() with envGeom.
    double sunDiscR = 0.0;
    // Sun only: the directly-viewed XYZ of this light, integral(CIE(lam)*L(lam) dlam).
    // Precomputed in build() because the direct-view path (a camera/specular ray that
    // escapes into the sun's cone) is evaluated per pixel and must not re-integrate.
    Vec3 viewXYZ{0, 0, 0};
    // THE SPD-WEIGHTED MEAN CIE RESPONSE of this emitter:
    //
    //     cieMean = integral CIE(lam) * SPD(lam) dlam / integral SPD(lam) dlam
    //
    // i.e. the EXPECTED value of CIE(lambda) when lambda is drawn from this emitter's own
    // emission sampler, whose pdf is proportional to SPD. That expectation is the exact
    // colour a monochromatic estimator converges to along any path whose transport is
    // wavelength-INDEPENDENT, because such a path leaves the photon's carried power equal
    // for every wavelength in the band (spd(lam)/pdf(lam) is the SPD's integral for all of
    // them alike) — so the only per-wavelength factor left in the fold is CIE itself.
    //
    // Photon beams use it to replace a single noisy CIE(lambda_hero) sample with its own
    // mean, which is what removes the chromatic speckle from an achromatic medium outright
    // rather than merely averaging it down (photonbeams.h, ACHROMATIC-PATH BEAMS). Set for
    // EVERY emitter in finalizeEmitters(), unlike viewXYZ which only suns need.
    Vec3 cieMean{0, 0, 0};
    // sum over the 1 nm grid of spdFn -- cieMean's denominator, kept so SPD(lambda) / spdDen is
    // the emitter's spectral density per nm (JSPEC's dispersive window, jDispFoldColor).
    double spdDen = 0.0;
    // THE SPECTRAL FOLD TABLE (kFoldBins above). `foldCie[k]` is the CIE response integrated
    // over bin k against the emitter's own emission pdf,
    //
    //     foldCie[k] = integral_{bin k} CIE(lam) * SPD(lam) dlam / integral SPD(lam) dlam
    //
    // and `foldLam[k]` is that bin's SPD-weighted mean wavelength — the single lambda at
    // which a path factor is evaluated to stand for the whole bin. The bins are cut at
    // EQUAL SPD MASS, so each holds 1/K of the emission probability and, by construction,
    //
    //     sum_k foldCie[k] == cieMean
    //
    // exactly. That identity is what makes the generalisation free: a path with no spectral
    // factors folds to sum_k foldCie[k]*1 = cieMean, reproducing the achromatic fold
    // bit-for-bit, while a path that has picked up factors folds to sum_k foldCie[k]*T_k,
    // the quadrature of E_lam[CIE(lam)*T(lam)]. Filled for EVERY emitter in
    // finalizeEmitters(), on the same 1 nm grid as cieMean.
    // `foldN` is how many of the kFoldBins entries are LIVE, compacted to the front. A
    // broadband SPD fills all of them; a laser line fills one. Loops run to foldN, so a
    // narrow emitter pays only for the bins it actually occupies.
    Vec3   foldCie[kFoldBins] = {};
    double foldLam[kFoldBins] = {};
    int    foldN = 0;
    std::vector<EmitTri> meshTris; // Mesh: per-triangle area CDF for uniform sampling
    // Mesh: some of its triangles deform (Tri::vkeys), so a sample at a time is taken on the
    // triangle as its keys have it then (Scene::deformedEmitPoint).
    bool deforms = false;
    EmissionSampler spd;      // for forward per-emitter lambda importance sampling
    // Its emission's integral over each of the spectral carrier's cells (Scene::specCells, from `spd`;
    // buildSpecCells): the spectral NEE's quadrature weights (neeLightSpecGlossy), exact for a line
    // whatever cell it falls in, where a cell's width times the SPD at its wavelength is not.
    std::vector<double> cellEmit;
    // Its CIE response in each of those cells, over its emission: sum over the 1 nm grid's samples in cell k of
    // CIE(lam) * SPD(lam), over spdDen (each sample whole in the cell it falls in, so the cells sum to cieMean
    // exactly, as foldCie's bins do). What a deposit-folded beam's colour is under a chromatic camera carrier,
    // cell by cell (jSpecFoldColor; the device's DScene::emCellCie).
    std::vector<Vec3> cellCie;
    Spectrum spdFn = constantSpectrum(0.0); // raw SPD, for backward per-lambda eval
    double emitIntegral = 0.0;
    double power = 0.0;       // emitIntegral * geomWeight (which carries selW, the selection weight)
    // Its share of the selection, as a multiple of its unpatterned flux over `area`: 1 for every
    // emitter whose `area` is its surface's, and a Glow's the mean crossing count its lines find
    // (finalizeEmitters estimates it), so it is chosen in proportion to the light it emits. The
    // forward modes, whose photons carry the total power analog, divide it back out of a photon.
    double selW = 1.0;
    // Glow: the primitive it samples -- Scene::implicits' index (glowSphere false) or Scene::spheres'
    // -- and the box its lines are drawn through (Scene::glowSamplePoint): `area` is half the box's
    // surface, the inverse of the lines' crossing density 2 / S over any surface inside it.
    int glowPrim = -1;
    bool glowSphere = false;
    Vec3 glowLo{0, 0, 0}, glowHi{0, 0, 0};
    // Index into Scene::patterns of an emission profile over this emitter's surface,
    // copied from the emissive material's `emitPat` at registration; -1 = uniform.
    // In `power` only through selW, its mean -- see Material::emitPat.
    int emitPat = -1;

    // Per-emitter spectral/geometric weight fed into the combined backward
    // wavelength sampler and the power law: area*PI for surfaces, spotOmega for a
    // spot. (Area/sphere keep the exact area*PI expression for bit-identity.) A patterned
    // surface or a Glow's times selW, the mean of its draws' multipliers: its emitting area,
    // not its bare area or its box's (1 for every other, so the product is the same bits).
    double geomWeight() const {
        if (shape == EmitterShape::Spot) return spotOmega;
        if (shape == EmitterShape::Env || shape == EmitterShape::Sun) return envGeom;
        if (normalTilted) return area * aimNorm * selW;   // an aimed quad (see nGeom)
        return area * PI * selW;
    }

    // ---- an AIMED quad (normalTilted; see nGeom) ------------------------------------------
    // Each takes `w`, the unit direction LEAVING the patch. The readers call them only when
    // normalTilted; an untilted light keeps its own expressions.
    //
    // The emitter-side cosine of a light-sampling connection: a point sampled uniformly on the
    // patch contributes Le * aimCos * cosSurf * area / dist^2, and its solid-angle pdf stays
    // dist^2 / (area * w.nGeom) -- the patch's measure.
    double aimCos(const Vec3& w) const {
        const double cg = dot(nGeom, w), ca = dot(normal, w);
        return (cg > 0.0 && ca > 0.0) ? ca : 0.0;
    }
    // Radiance towards `w`, as a multiple of Le: what a ray hitting the patch from -w sees.
    // Unbounded as `w` nears the face's plane on the lean side (cos_g -> 0 while cos_a stays
    // positive): a finite intensity on a vanishing projected area. What an estimator reads of it
    // has a finite mean, but a sample that grazes the panel can be very large -- noise where
    // only a camera or mirror ray sees it edge-on (REFERENCE, aiming an area light).
    double aimRadiance(const Vec3& w) const {
        const double cg = dot(nGeom, w), ca = dot(normal, w);
        return (cg > 0.0 && ca > 0.0) ? ca / cg : 0.0;
    }
    // |cos| of the angle between an authored normal `n` and a quad's face u x v; 1 when either
    // is degenerate. The loader and addAreaLight both read the lean through these three, so a
    // `power` is normalised to the very flux the emitter then emits.
    static double leanCos(const Vec3& n, const Vec3& u, const Vec3& v) {
        const Vec3 cx = cross(u, v);
        const double lc = length(cx), ln = length(n);
        return (lc > 0.0 && ln > 0.0) ? std::fabs(dot(n / ln, cx / lc)) : 1.0;
    }
    // Whether that lean aims the light. 1e-6 on |cos| is ~0.08 deg: tight enough to catch a real
    // lean, loose enough that a hand-typed 0.707 against an exact 1/sqrt(2) stays flat.
    static bool leans(double cosLean) { return cosLean < 1.0 - 1e-6; }
    // aimNorm for that lean: the patch's flux per unit area and unit Le, PI (1 + cos t) / 2
    // (PI, a Lambertian panel's, when it does not lean).
    static double aimNormFor(double cosLean) {
        return leans(cosLean) ? PI * (1.0 + cosLean) / 2.0 : PI;
    }
    // Solid-angle pdf of sampleAimDir drawing `w` -- proportional to the emitted intensity.
    double aimDirPdf(const Vec3& w) const { return aimCos(w) / aimNorm; }
    // An emission direction for a photon or light subpath: cosine about `normal`, kept only in
    // front of the patch (rejection; the aim leans under 90 deg, so at least half the draws are
    // kept). The weight it implies, Le * aimCos / (pdfPos * aimDirPdf) = Le * area * aimNorm, is
    // the flux, as for a Lambertian panel. pdfW = 0 (and the direction is unusable) only after
    // 64 rejections in a row.
    Vec3 sampleAimDir(Pcg32& rng, double& pdfW) const {
        for (int k = 0; k < 64; ++k) {
            const Vec3 w = cosineHemisphere(normal, rng);
            if (dot(nGeom, w) > 0.0) { pdfW = aimDirPdf(w); return w; }
        }
        pdfW = 0.0;
        return normal;
    }

    // Sample a surface point `y` and its outward unit normal `nOut` from two
    // uniforms. Quad: the bilinear point with the constant face normal (identical
    // draws to the pre-sphere engine, so quad scenes stay bit-identical). Sphere:
    // a uniformly-distributed surface point (pdf = 1/area for both shapes). Not
    // used for Spot (a point light — see the forward/backward spot paths).
    //
    // `uuOut`/`vvOut` optionally report the sampled point's TEXTURE coordinates, which
    // an emission pattern needs (emitterPatMul). They are filled only for the two shapes
    // that can carry one — Quad (the bilinear parameters, which addAreaLight's two tris
    // are UV'd to match) and Mesh (the chosen EmitTri's barycentric UV, the same
    // interpolation geometry.h does at a hit) — and left at 0 elsewhere, since sphere /
    // tube / spot / env emitters reject `emit pattern:` at load. Passing null (the
    // default) keeps every existing caller's arithmetic untouched.
    // `reachOut`, when given, receives the reach of the patch the point lies on -- the scale a
    // hit there sizes its pattern hair by (Hit::pscale), so a sampled point reads an emission
    // pattern where a hit on it does.
    // `meshTriOut` / `baryOut` (a Mesh's): which of meshTris the point is on and its barycentrics
    // there (b1, b2), so it can be put on that triangle as it deforms (Scene::deformedEmitPoint).
    void samplePoint(double u1, double u2, Vec3& y, Vec3& nOut,
                     double* uuOut = nullptr, double* vvOut = nullptr, double* reachOut = nullptr,
                     int* meshTriOut = nullptr, double* baryOut = nullptr) const {
        if (meshTriOut) *meshTriOut = -1;
        if (uuOut) *uuOut = 0.0;
        if (vvOut) *vvOut = 0.0;
        if (reachOut) *reachOut = 0.0;
        if (shape == EmitterShape::Sphere) {
            const Vec3 d = uniformSphere(u1, u2);
            nOut = d;                                  // unit outward normal
            y = origin + d * radius;
            if (reachOut) *reachOut = std::sqrt(dot(origin, origin)) + std::fabs(radius);
        } else if (shape == EmitterShape::Cylinder) {
            // Uniform over the lateral surface: u1 slides along the axis (v), u2 picks
            // the angle around it. u/normal are the precomputed radial basis, so the
            // outward radial direction is rad = u*cos + normal*sin (a unit vector).
            double phi = 2.0 * PI * u2;
            Vec3 rad = u * std::cos(phi) + normal * std::sin(phi);
            if (reachOut) *reachOut = std::sqrt(dot(origin, origin)) + length(v) + std::fabs(radius);
            if (caps) {
                // Closed capsule: pick lateral wall or one of the two end discs with
                // probability proportional to area, then reuse u1 (remapped to [0,1))
                // within the chosen region so the combined density is uniform over the
                // whole surface (pdf = 1/area still holds for the caller's 1/area law).
                double len = length(v);
                Vec3 a = (len > 0.0) ? v / len : Vec3{0, 1, 0};
                double latA = 2.0 * PI * radius * len;     // lateral wall
                double capA = PI * radius * radius;        // one end disc
                double total = latA + 2.0 * capA;
                double pLat = latA / total, pCap = capA / total;
                if (u1 < pLat) {                            // lateral wall
                    double uu = u1 / pLat;
                    y = origin + v * uu + rad * radius;
                    nOut = rad;
                } else if (u1 < pLat + pCap) {              // base cap (normal -a)
                    double rr = radius * std::sqrt((u1 - pLat) / pCap);
                    y = origin + rad * rr;
                    nOut = a * -1.0;
                } else {                                    // top cap (normal +a)
                    double rr = radius * std::sqrt((u1 - pLat - pCap) / pCap);
                    y = origin + v + rad * rr;
                    nOut = a;
                }
            } else {
                y = origin + v * u1 + rad * radius;
                nOut = rad;                            // unit outward normal
            }
        } else if (shape == EmitterShape::Mesh) {
            // Uniform over the whole triangle soup: pick a triangle with probability
            // proportional to its area (binary-search u1*area over the cumulative-area
            // CDF), remap the leftover to a fresh [0,1) uniform, then sample the chosen
            // triangle barycentrically. Combined density is 1/area over the surface, so
            // the caller's pdf = 1/area law holds exactly as for a quad.
            double target = u1 * area;
            // Lower-bound: first triangle whose inclusive cumArea >= target.
            size_t lo = 0, hi = meshTris.size();
            while (lo < hi) {
                size_t mid = (lo + hi) >> 1;
                if (meshTris[mid].cumArea < target) lo = mid + 1;
                else hi = mid;
            }
            if (lo >= meshTris.size()) lo = meshTris.size() - 1;
            const EmitTri& t = meshTris[lo];
            double prev = (lo == 0) ? 0.0 : meshTris[lo - 1].cumArea;
            double span = t.cumArea - prev;
            double uu = (span > 0.0) ? (target - prev) / span : u1; // remap within tri
            double su = std::sqrt(std::max(0.0, uu));
            double b1 = 1.0 - su;
            double b2 = u2 * su;
            y = t.v0 + t.e1 * b1 + t.e2 * b2;
            nOut = t.nrm;
            if (reachOut) *reachOut = t.reach;
            if (meshTriOut) { *meshTriOut = (int)lo; baryOut[0] = b1; baryOut[1] = b2; }
            // Same barycentric weights the ray-hit path uses, so a bound emission
            // pattern reads identically from either side of the transport.
            if (uuOut) *uuOut = t.uv0.x + t.uvE1.x * b1 + t.uvE2.x * b2;
            if (vvOut) *vvOut = t.uv0.y + t.uvE1.y * b1 + t.uvE2.y * b2;
        } else {
            y = origin + u * u1 + v * u2;
            nOut = normal;
            if (uuOut) *uuOut = u1;
            if (vvOut) *vvOut = u2;
            // The half the point lies in, split as a quad's geometry is (addQuad):
            // (o, o+u, o+u+v) where u2 <= u1, else (o, o+u+v, o+v).
            if (reachOut) *reachOut = (u2 <= u1) ? triReach(origin, origin + u, origin + u + v)
                                                 : triReach(origin, origin + u + v, origin + v);
        }
    }

    // Sun: sample a direction uniformly inside the angular cone about `axis`
    // (solid-angle pdf 1/spotOmega, exact for any half-angle). Called with
    // axis = beamDir for forward emission (the direction a photon travels) and
    // axis = -beamDir for a next-event connection (the direction a shading point
    // looks toward the sun). A Sun stores spotCosInner == spotCosOuter == cos(theta),
    // which makes the shared spotOmega = PI*(2-ci-co) expression evaluate to exactly
    // the cone solid angle 2*PI*(1-cos theta) — so no extra field is needed.
    Vec3 sampleCone(const Vec3& axis, double u1, double u2) const {
        double ct = spotCosOuter + u1 * (1.0 - spotCosOuter);
        double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
        double phi = 2.0 * PI * u2;
        Vec3 t, b; onb(axis, t, b);
        return t * (st * std::cos(phi)) + b * (st * std::sin(phi)) + axis * ct;
    }
    // Sun: does the escaping ray direction `d` (unit) look back into the solar disc?
    bool inCone(const Vec3& d) const { return dot(d, beamDir) <= -spotCosOuter; }

    // Solid-angle (cone) importance sampling of a sphere emitter as seen from a
    // reference point `ref` (PBRT's Sphere::Sample_Li). Samples a direction `wi`
    // uniformly inside the cone the sphere subtends at `ref`, then finds the near
    // intersection point `y`/normal `nOut`; `pdfW` is the solid-angle-measure pdf.
    // Only the visible cap is sampled, so cosLight = dot(nOut,-wi) is always > 0 —
    // no draws are wasted on the far, self-occluded, back-facing hemisphere.
    // Returns false (and does not sample) when `ref` is inside the sphere, where the
    // subtended cone is the whole sphere; the caller then falls back to samplePoint.
    bool sampleSphereCone(const Vec3& ref, double u1, double u2,
                          Vec3& y, Vec3& nOut, Vec3& wi, double& dist,
                          double& pdfW) const {
        Vec3 toC = origin - ref;
        double dc2 = dot(toC, toC);
        double r2 = radius * radius;
        if (dc2 <= r2) return false;                   // ref inside sphere: use area sampling
        double dc = std::sqrt(dc2);
        Vec3 wc = toC / dc;                            // axis toward the sphere centre
        double sin2Max = r2 / dc2;
        double cosMax = std::sqrt(std::max(0.0, 1.0 - sin2Max));
        double cosT = 1.0 - u1 * (1.0 - cosMax);      // uniform cos in [cosMax, 1]
        double sinT = std::sqrt(std::max(0.0, 1.0 - cosT * cosT));
        double phi = 2.0 * PI * u2;
        Vec3 t, b; onb(wc, t, b);
        wi = t * (sinT * std::cos(phi)) + b * (sinT * std::sin(phi)) + wc * cosT;
        // Near intersection of the ray (ref, wi) with the sphere (guaranteed to hit).
        double tca = dot(toC, wi);
        double d2 = dc2 - tca * tca;
        double thc = std::sqrt(std::max(0.0, r2 - d2));
        dist = tca - thc;
        y = ref + wi * dist;
        nOut = (y - origin) / radius;
        pdfW = 1.0 / (2.0 * PI * (1.0 - cosMax));      // uniform over the cone
        return true;
    }

    // Area-measure importance sampling of a CYLINDER emitter's lateral surface as
    // seen from a reference point `ref`: draw only the front-facing (visible) part,
    // the analog of sampleSphereCone's visible cap. Because the lateral outward
    // normal N(phi) is perpendicular to the axis, the front-facing test
    //   dot(N, ref - Y) = rho*cos(phi) - r > 0   (rho = |ref's perpendicular offset|)
    // depends only on the azimuth phi, NOT the axial position z. So the visible
    // region is the simple strip z in [0,L], phi in (-phiMax, phiMax) with
    // cos(phiMax) = r/rho, of area 2*r*L*phiMax. We sample it uniformly in area:
    // z uniform along the axis, phi uniform in the visible arc, so every draw is
    // front-facing (no wasted back-side samples). `pdfArea` = 1/visibleArea.
    // Returns false when `ref` is within the tube radius (rho <= r), where the arc
    // is undefined; the caller then falls back to the uniform samplePoint().
    // The area `sampleCylinderVisible` samples over, as a function of the receiver alone --
    // its front-facing arc, `2*radius*len*phiMax`. Split out so the MIS partner can ask for the
    // density WITHOUT drawing a sample: GLOSSY-NEE's BSDF-sampling side meets this emitter as a
    // ray HIT and has to reconstruct the pdf the light-sampling side would have used. Returns 0
    // where that sampler declines (receiver inside the tube), which the caller reads as
    // "not MIS-covered, take the hit at full weight".
    double cylinderVisibleArea(const Vec3& ref) const {
        const double len = length(v);
        if (len <= 0.0) return 0.0;
        const Vec3 a = v / len;
        const Vec3 p = ref - origin;
        const Vec3 pPerp = p - a * dot(p, a);
        const double rho = length(pPerp);
        if (rho <= radius) return 0.0;                 // ref inside tube radius: sampler declines
        const double phiMax = std::acos(std::min(1.0, radius / rho));
        return 2.0 * radius * len * phiMax;
    }

    bool sampleCylinderVisible(const Vec3& ref, double u1, double u2,
                               Vec3& y, Vec3& nOut, double& pdfArea) const {
        double len = length(v);
        if (len <= 0.0) return false;
        Vec3 a = v / len;                              // axis unit
        Vec3 p = ref - origin;
        double pa = dot(p, a);
        Vec3 pPerp = p - a * pa;
        double rho = length(pPerp);
        if (rho <= radius) return false;               // ref inside tube radius
        Vec3 e1 = pPerp / rho;                          // toward ref's perpendicular projection
        Vec3 e2 = cross(a, e1);                         // completes the radial frame
        double phiMax = std::acos(std::min(1.0, radius / rho));
        double phi = (2.0 * u2 - 1.0) * phiMax;         // uniform in (-phiMax, phiMax)
        double z = u1 * len;                            // uniform along the axis
        Vec3 nrm = e1 * std::cos(phi) + e2 * std::sin(phi);  // outward radial (front-facing)
        y = origin + a * z + nrm * radius;
        nOut = nrm;
        double visibleArea = 2.0 * radius * len * phiMax;
        pdfArea = (visibleArea > 0.0) ? 1.0 / visibleArea : 0.0;
        return pdfArea > 0.0;
    }
};

// ---------------------------------------------------------------------------
// Instancing: a bottom-level acceleration structure (BLAS) is a mesh asset held
// ONCE in its own local (authored) space with its own BVH. A MeshInstance places
// that shared geometry into the world via an affine, WITHOUT baking a private
// copy of the triangles into Scene::tris — this is the memory win over group{}
// (which bakes every copy). The top-level BVH (Scene::bvh) carries one leaf box
// per instance; traversal transforms the ray into the BLAS's local space, walks
// the shared BLAS BVH, and transforms the hit back. The parametric ray distance
// `t` is PRESERVED by the affine ray transform because Affine::applyDir does NOT
// normalize the direction — so the local hit's t equals the world t directly and
// can be compared against the shared world tMax with no rescaling.
// ---------------------------------------------------------------------------
// Raise each of the n triangles' feature size (Tri::size) to the extent of the whole run, its
// mesh (Scene::bakeMeshSizes, Blas::build say why).
inline void raiseSizesToExtent(Tri* t, size_t n) {
    Aabb b;
    for (size_t i = 0; i < n; ++i) { b.expand(t[i].v0); b.expand(t[i].v1); b.expand(t[i].v2); }
    if (!(b.lo.x <= b.hi.x)) return;
    const float ext = (float)length(b.hi - b.lo);
    for (size_t i = 0; i < n; ++i) t[i].size = std::max(t[i].size, ext);
}

struct Blas {
    std::vector<Tri> tris;   // in local (authored) space
    Bvh bvh;                 // over the local tris
    Aabb localBounds;        // union of the local triangle boxes

    void build() {
        const double pad = 1e-6;
        std::vector<Aabb> boxes;
        boxes.reserve(tris.size());
        localBounds = Aabb{};
        for (auto& t : tris) {
            t.finalize();     // BLAS tris live outside Scene::tris, so finalize here
            Aabb b; b.expand(t.v0); b.expand(t.v1); b.expand(t.v2);
            b.lo = b.lo - Vec3{pad, pad, pad}; b.hi = b.hi + Vec3{pad, pad, pad};
            localBounds.expand(b);
            boxes.push_back(b);
        }
        raiseSizesToExtent(tris.data(), tris.size());   // a triangle's feature size is its asset's
        bvh.build(boxes);
    }
    // Closest hit in local space. `h.t` carries the running (world==local) tMax on
    // entry; intersectTri only accepts a closer hit. Returns true if `h` was updated.
    // `vcolTable` is the SCENE's Scene::vertColors. A BLAS keeps its own triangle array
    // but not its own colour table, and it does not need one: mesh_asset loads through
    // the ordinary loaders into Scene::tris first and only then copies the run into the
    // BLAS, so the Tri::vcol indices already point into the scene-wide table — and that
    // table is append-only, so slicing the triangles out cannot invalidate them. The
    // caller passes it down because a Blas has no back-pointer to its Scene.
    bool intersectLocal(const Ray& lr, double tmin, Hit& h,
                        const float* vcolTable = nullptr) const {
        bool found = false;
        double tMax = h.t;
        const TriShear sh = makeTriShear(lr.d);   // watertight shear: once per ray
        bvh.traverseClosest(lr, tmin, tMax, [&](int prim, double& tm) {
            if (intersectTri(sh, lr, tris[prim], tmin, h, vcolTable)) { tm = h.t; found = true; }
        });
        return found;
    }
    bool occludedLocal(const Ray& lr, double tmin, double maxDist,
                       const float* vcolTable = nullptr) const {
        return occludedLocalPast(lr, tmin, maxDist, vcolTable, [](int) { return false; }, nullptr);
    }
    // occludedLocal, but a triangle whose material `passes(matId)` does not block: one met sets *met.
    template <class Passes>
    bool occludedLocalPast(const Ray& lr, double tmin, double maxDist, const float* vcolTable, Passes&& passes,
                           bool* met) const {
        const TriShear sh = makeTriShear(lr.d);   // watertight shear: once per ray
        return bvh.traverseAny(lr, tmin, maxDist, [&](int prim) {
            Hit h; h.t = maxDist;
            if (!intersectTri(sh, lr, tris[prim], tmin, h, vcolTable)) return false;
            if (!passes(tris[prim].matId)) return true;
            if (met) *met = true;
            return false;
        });
    }
};

struct MeshInstance {
    int patFrame = -1;   // the pattern frame its patterns are read in (Scene::patFrames), or -1
    int motion = -1;     // its motion set (Scene::motionSets), or -1: it holds still
    int blasId = -1;
    Affine toWorld = Affine::identity();   // local -> world
    Affine toLocal = Affine::identity();   // world -> local (= toWorld.inverse())
    int matOverride = -1;                  // >=0 replaces the BLAS triangles' matId
    // Bit k: its asset's piece k a cap would close (watertight::CapCand, Tri::solidFace 5 + 2k) rests
    // where this places it, so capped for its probes (Scene::markSolidFaces; Hit::solid +-2).
    uint64_t capMask = 0;
    // A per-object render mode (ROUTE_D / ROUTE_J) on an instance without matOverride, or -1: its
    // hits shade with their materials' routed copies (Material::routeTo).
    int route = -1;
    // The lights its emissive triangles are part of: (the material a hit shades with, the emitter),
    // a pair per emissive material it places (registerGlows); empty for every other placement.
    std::vector<std::pair<int, int>> emitOf;
    // The emitter a hit on it shading with material `m` lies on (Hit::emitter), or -1.
    int emitterOf(int m) const {
        for (const auto& [mm, e] : emitOf) if (mm == m) return e;
        return -1;
    }
    // Derived from toWorld: the factor a LOCAL curvature (1/length) is multiplied by to
    // become a WORLD curvature (O3). Curvature is inverse-length, so it scales by
    // 1/|det(linear)|^(1/3) — the average linear scale. Cached rather than recomputed
    // per hit: instanceHitToWorld is on the shading hot path and this needs a cbrt.
    // Exact for a uniform scale; an approximation under a non-uniform one (see
    // instanceHitToWorld). 1.0 for any rigid transform.
    double curvScale = 1.0;
    // Derived from toWorld: a bound on how far from the world origin a local point at
    // distance r from the local origin lands, |toWorld p| <= reachMul * r + reachAdd (the
    // linear part's Frobenius norm and the translation's length). Carries a hit's
    // Hit::pscale into the world.
    double reachMul = 1.0, reachAdd = 0.0;
    // Derived from toWorld: -1 for a mirroring transform (det < 0), which reverses a tangent
    // frame's handedness -- a hit's Hit::bitangentSign is multiplied by it into the world.
    double handSign = 1.0;
    // The ONLY way to set the transform, so the derived curvScale (and toLocal) can
    // never silently go stale behind a direct `inst.toWorld = …` assignment.
    void setToWorld(const Affine& xf) {
        toWorld = xf;
        toLocal = xf.inverse();
        const double* m = xf.m;
        double det = m[0] * (m[4] * m[8] - m[5] * m[7])
                   - m[1] * (m[3] * m[8] - m[5] * m[6])
                   + m[2] * (m[3] * m[7] - m[4] * m[6]);
        double a = std::fabs(det);
        double s = (a > 1e-30) ? std::cbrt(a) : 1.0;   // average linear scale
        curvScale = 1.0 / s;
        handSign = (det < 0.0) ? -1.0 : 1.0;
        double f2 = 0.0;
        for (int k = 0; k < 9; ++k) f2 += m[k] * m[k];
        reachMul = std::sqrt(f2);
        reachAdd = std::sqrt(dot(xf.t, xf.t));
    }
};

// A named mesh object as authored (one `mesh` or `mesh_asset` block), kept so tools
// like `-check-watertight` can report per-object (which the flattened Scene::tris /
// blasList otherwise lose). Either a contiguous run of world triangles in Scene::tris
// (blasId < 0) or a shared BLAS asset (blasId >= 0).
struct MeshGroup {
    std::string name;
    size_t triStart = 0, triCount = 0;   // range into Scene::tris  (blasId < 0)
    int    blasId   = -1;                // >=0: geometry lives in Scene::blasList[blasId]
    int    matId    = 0;                 // representative material (dielectric emphasis)
    // `mesh { shape_only yes }`: the triangles were loaded only to DEFINE a shape (a
    // `medium { bounds { object … } }` containment lattice) and were removed from
    // Scene::tris before the BVH was built, so this group renders nothing and its
    // triStart/triCount are both 0. The entry survives so the object still has a name
    // and reports can say what happened to it rather than silently omitting it.
    bool   shapeOnly = false;
};

// A layered material's coat reflectance for light meeting it at incidence cosine `cosI` from outside,
// given its indices at `lambda`: `n2` the body's (Material::ior), `nf` the film's (filmIor; unread
// unless the coat is a thin film). `thickness`: a thin film's, in nm. For a caller that evaluates many
// angles at one wavelength (the T-bar table); coatRAtCos reads the indices itself.
inline double coatRAtIdx(const Material& m, double n2, double nf, double cosI, double thickness,
                         double lambda) {
    if (m.coatModel == 2) return clamp01(m.coatSpecular);
    if (m.coatModel == 1)                            // thin-film Airy coat over the body's index
        return clamp01(thinFilmReflectance(1.0, nf, n2, 0.0, thickness, cosI, lambda));
    const double n1 = 1.0;                           // Fresnel dielectric
    const double eta = n1 / n2;
    const double sin2t = eta * eta * (1.0 - cosI * cosI);
    if (sin2t >= 1.0) return 1.0;                     // TIR (only from inside)
    const double cosT = std::sqrt(1.0 - sin2t);
    const double rs = (n1 * cosI - n2 * cosT) / (n1 * cosI + n2 * cosT);
    const double rp = (n1 * cosT - n2 * cosI) / (n1 * cosT + n2 * cosI);
    return clamp01(0.5 * (rs * rs + rp * rp));
}
// The same at one hit's angle (render.h coatRDir, CoatEval, which find cosI and the film's thickness).
inline double coatRAtCos(const Material& m, double cosI, double thickness, double lambda) {
    if (m.coatModel == 2) return clamp01(m.coatSpecular);
    return coatRAtIdx(m, m.ior(lambda), m.coatModel == 1 ? m.filmIor(lambda) : 0.0, cosI, thickness,
                      lambda);
}
// T-bar, 2 int_0^1 (1 - R(mu)) mu dmu = int_0^1 (1 - R(sqrt s)) ds, by the midpoint rule in s, for the
// coat of `m` at `lambda` (its indices `n2`, `nf` there) and a film of `thickness`.
inline double coatTbarOf(const Material& m, double n2, double nf, double thickness, double lambda) {
    constexpr int kS = 256;
    double t = 0.0;
    for (int k = 0; k < kS; ++k) t += 1.0 - coatRAtIdx(m, n2, nf, std::sqrt((k + 0.5) / kS), thickness, lambda);
    return t / kS;
}

// A Lambertian body under a smooth coat does not return its own albedo: light that fails to
// escape the coat-to-air interface is thrown back onto it and scatters again, so the body is
// seen through a geometric series of internal passes. Summed:
//     a_eff = a (1 - F_dr) / (1 - a F_dr)
// Exactly 1 at a = 1 (a white body under a lossless coat loses nothing), and NONLINEAR in a, so
// a saturated body deepens -- the low channel makes more passes through the pigment. This is
// what makes lacquered red read deeper than bare red and varnished wood richer than raw.
inline double coatedAlbedo(double a, double fdr) {
    if (!(fdr > 0.0) || !(a > 0.0)) return a;
    const double den = 1.0 - a * fdr;
    return (den > 1e-9) ? a * (1.0 - fdr) / den : a;
}

// The same series when the LAYER ABSORBS (A2). `tIo` is the transmittance of getting in and back
// out once, `tRt` that of one internal round trip after a total internal reflection:
//     a_eff = a tIo (1 - F_dr) / (1 - a F_dr tRt)
// Reduces exactly to the clear case at tIo = tRt = 1. The trapped light is charged the round trip
// as well as the escape legs, which is why a tinted lacquer goes so much deeper than one pass
// through it would suggest -- it is the multiple passes that do the work, not the single crossing.
inline double coatedAlbedoAbsorb(double a, double fdr, double tIo, double tRt) {
    if (!(a > 0.0)) return a;
    if (!(fdr > 0.0)) return a * tIo;
    const double den = 1.0 - a * fdr * tRt;
    return (den > 1e-9) ? a * tIo * (1.0 - fdr) / den : a * tIo;
}

// The INTERNAL diffuse Fresnel reflectance of a dielectric of relative index n, i.e. the share
// of a cosine-weighted hemisphere INSIDE the denser medium that fails to escape. The standard
// Egan-Hilgeman polynomial (the same one the BSSRDF literature uses); 0.5967 at n = 1.5, which
// is the ~60 % of the hemisphere lying past the critical angle.
inline double internalFresnelDiffuse(double n) {
    if (!(n > 1.0)) return 0.0;
    return -1.440 / (n * n) + 0.710 / n + 0.668 + 0.0636 * n;
}

// Mean secant (1/cos, i.e. how much further than straight down the light travels) through a coat
// of relative index n, cosine-weighted, for the two populations that matter to an absorbing layer.
// Both are closed form:
//
//   ESCAPE CONE, theta < theta_c -- the light that gets in and the light that gets out.
//     mean = INT 1/cos * cos sin dtheta / INT cos sin dtheta = (1 - cos tc) / (sin^2 tc / 2)
//          = 2 n^2 (1 - cos tc)        [sin tc = 1/n]        = 1.1459 at n = 1.5.
//   BEYOND IT, theta > theta_c -- the light trapped by TIR, per leg.
//     mean = cos tc / (cos^2 tc / 2) = 2 / cos tc            = 2.6833 at n = 1.5.
//
// The trapped light travels more than twice as far, because the light beyond the critical angle is
// precisely the grazing light. That is what makes a tinted coat's internal series bite.
// The ONE place a coat's effect on a body albedo is applied. Both host albedo funnels
// (diffuseReflectance and reflectSlot) call this and nothing else, so a glossy body under a coat
// and a diffuse one cannot drift apart -- and neither can the host and the device, whose
// dCoatedAlbedoAt is a line-for-line twin. The clear case keeps its own branch only because it is
// the common one and skips two exps.
inline double coatedAlbedoAt(const Material& m, double a, double lambda) {
    // A3: when the stochastic model is on, the body copy carries the MEASURED distribution of
    // bounce counts and the analytic geometric series is bypassed entirely. Absorption folds in
    // exactly as before: one in-and-out traversal always, one round trip per extra bounce.
    if (m.coatMomN > 0) {
        double tIo = 1.0, tRt = 1.0;
        if (m.coatPathIo > 0.0 && m.coatAbsorb) {
            const double sa = m.coatAbsorb(lambda);
            if (sa > 0.0) { tIo = std::exp(-sa * m.coatPathIo); tRt = std::exp(-sa * m.coatPathRt); }
        }
        return layered::albedoFromMoments(a, m.coatMom, m.coatMomN, tIo, tRt);
    }
    // bare (no coat above it), or a `scatter none` body under a clear coat: albedo as authored.
    // A `scatter none` body under a TINTED coat (coatPathIo > 0) still takes one pass through it.
    if (!(m.coatFdr > 0.0) && !(m.coatPathIo > 0.0)) return a;
    if (m.coatPathIo > 0.0 && m.coatAbsorb) {
        const double sa = m.coatAbsorb(lambda);
        if (sa > 0.0)
            return coatedAlbedoAbsorb(a, m.coatFdr, std::exp(-sa * m.coatPathIo),
                                      std::exp(-sa * m.coatPathRt));
    }
    return coatedAlbedo(a, m.coatFdr);
}

inline double coatEscapeSecant(double n) {
    if (!(n > 1.0)) return 1.0;
    const double ct = std::sqrt(std::max(0.0, 1.0 - 1.0 / (n * n)));   // cos theta_c
    return 2.0 * n * n * (1.0 - ct);
}
inline double coatTirSecant(double n) {
    if (!(n > 1.0)) return 1.0;
    const double ct = std::sqrt(std::max(0.0, 1.0 - 1.0 / (n * n)));
    return (ct > 1e-6) ? 2.0 / ct : 1.0;
}

// Forward declaration: shadowTransmittance() below needs the pattern evaluator, which is
// defined far below this class.
struct Scene;
// Defined after the class; Scene::markSolidFaces and Scene::buildEnclosures read them.
inline bool passesLight(const Scene& scene, const Material& m);
inline bool glowSamplePoint(const Scene& scene, const Emitter& em, Pcg32& rng, Hit& h, int& k);

// `into` widened to hold box `b` carried by the affine `D`: its eight corners' images, whose box
// holds the image of every point of `b` (an affine map takes the box's hull to theirs).
inline void expandCarried(Aabb& into, const Aabb& b, const Affine& D) {
    for (int c = 0; c < 8; ++c)
        into.expand(D.apply(Vec3{(c & 1) ? b.hi.x : b.lo.x, (c & 2) ? b.hi.y : b.lo.y,
                                 (c & 4) ? b.hi.z : b.lo.z}));
}
inline double slotPatMul(const Scene& scene, int pat, const Hit& h);
inline double emitterSamplePoint(const Scene& scene, const Emitter& em, double u1, double u2,
                                 Vec3& y, Vec3& nOut, double* areaScaleOut = nullptr,
                                 Pcg32* rng = nullptr);

// Acceleration structures kept from one build to another by their INPUTS (a -serve server's frame cache, ftsl
// FrameCache, keys them by those inputs' content): Scene::build takes the world BVH, or the primitives' near data,
// from the store where it holds one made from exactly the inputs at hand, and builds and offers it otherwise.
// Each is a pure function of the inputs it is keyed by, so a scene built from the store is the scene built
// afresh. The hashing is the store's (the device code includes this header): a product's key is made from its
// inputs once, by the store, and handed back to take and keep; none where a stop cut the reading short, and then
// nothing is taken or kept.
struct AccelStore {
    virtual ~AccelStore() = default;
    // The world BVH over `boxes` (collectPrimBoxes').
    virtual std::optional<ContentKey> bvhKey(const std::vector<Aabb>& boxes) = 0;
    virtual bool takeBvh(const ContentKey& key, Bvh& out) = 0;   // copied into `out` where held, else false
    virtual void keepBvh(const ContentKey& key, const Bvh& bvh) = 0;
    // Everything buildPrimNear reads: `head` (the primitive counts and eps), then `chunks` runs of per-primitive
    // records (box and feature size), run `i` written to `sink` by `chunk(i, sink)` -- runs the store may read at
    // once, on as many threads, so that neither the inputs are held whole twice nor one thread reads them all.
    using NearSink = std::function<void(const void* bytes, size_t n)>;
    struct NearInputs {
        const void* head = nullptr;
        size_t headBytes = 0;
        size_t chunks = 0;
        std::function<void(size_t i, const NearSink& sink)> chunk;
    };
    virtual std::optional<ContentKey> nearKey(const NearInputs& in) = 0;
    virtual bool takePrimNear(const ContentKey& key, std::vector<float>& out) = 0;
    virtual void keepPrimNear(const ContentKey& key, const std::vector<float>& nearData) = 0;   // (`near`: a windows.h macro)
};

struct Scene {
    // Distinct for every Scene constructed in the process (copies share it, being the same
    // content): a key for per-scene caches that must not mistake one load for another just
    // because -serve built the next scene at the same address.
    // A time change gives a scene that reads `t` a new one (setTime): its content at the new time is
    // not its content at the old.
    static uint64_t newGeneration() { static std::atomic<uint64_t> next{1}; return next.fetch_add(1); }
    uint64_t generation = newGeneration();
    // The generation the scene was made with, which a time change keeps: the key for a note said once
    // per scene rather than once per frame.
    uint64_t loadGeneration = generation;
    // How many times build() has run on this object. A device copy of the scene (render_cuda.h
    // cudaHoldScene) is keyed on it as well as on `generation`, so geometry rebuilt in place is
    // not rendered from a copy of the old.
    uint64_t buildCount = 0;
    // Where the last build() spent its time, in ms: the instanced assets' BLASes, the world BVH, the
    // primitives' near data (buildPrimNear), and the whole (FTRACE_LOADSTATS's breakdown of `accel`).
    struct BuildTimes {
        double blas = 0.0, bvh = 0.0, primNear = 0.0, total = 0.0;
        BuildTimes& operator+=(const BuildTimes& o) {
            blas += o.blas; bvh += o.bvh; primNear += o.primNear; total += o.total;
            return *this;
        }
    } buildTimes;
    // Per material: whether a surface shows it, its compound's lobes included (surfaceMaterials). Derived by
    // build(), as the run's mode checks ask it for every camera of a flyby; read through materialsShown().
    std::vector<char> matOnSurface;
    // Where build() takes the world BVH and the near data from, and offers them to, by their inputs (AccelStore);
    // none outside a -serve server. Not owned.
    AccelStore* accelStore = nullptr;
    std::vector<Tri> tris;
    std::vector<Sphere> spheres;
    std::vector<Implicit> implicits;   // isosurfaces / metaballs / (smooth) CSG
    // Curve / fiber primitives (hair, fur, grass, wire). `curves` is one entry per
    // authored strand and exists for diagnostics and future per-strand data; the thing
    // actually traced — and the thing the BVH indexes — is the flat `curveSegs` pool of
    // round cones each strand was flattened into at load time (see curve.h).
    std::vector<Curve>    curves;
    std::vector<CurveSeg> curveSegs;
    std::vector<Blas> blasList;        // shared instanced mesh assets (local space)
    std::vector<MeshInstance> instances; // placements of blasList into the world
    std::vector<MeshGroup> meshGroups;   // named mesh objects (for -check-watertight)

    // ---- Motion (ROADMAP 11) ----
    // The interval, in frames relative to the frame's own instant, over which moving primitives'
    // keys are spread evenly (`scene { motion_interval a b }`); a == b when the scene has none.
    double motionA = 0.0, motionB = 0.0;
    // A moving group's keys, one set per group, shared by every primitive in it:
    // motionSets[Tri::motion or Sphere::motion] names `keys` consecutive transforms in motionXf,
    // at the times (fractions of the motion interval) in motionT, each taking the primitive from
    // where it sits at the frame's instant (its own fields) to where it is at that key. Between
    // keys the transform is blended entry by entry (keyedAffineAt), so every point moves in a
    // straight line from key to key -- which is what lets the union of a primitive's key boxes
    // over a stretch of time bound it there (buildMoveTrees). The loader places keys at every authored key of
    // the group and its moving ancestors and at the instant, and between them wherever blending
    // would stray from the exact motion (ftsl.h moveChildren).
    std::vector<MotionKeys> motionSets;
    std::vector<Affine>     motionXf;
    std::vector<double>     motionT;
    // Deforming triangles' shapes at their keys (Tri::vkeys): a deformer moves each vertex on a
    // path of its own, which no transform shared by a group can carry. Each triangle moves
    // linearly between its keys, corner by corner, so the keys' boxes over a stretch bound it.
    std::vector<Vec3>       vertexKeys;
    // Pattern frames (`group { pattern_space object }`): for each, the map from world space at
    // the frame's instant into the group's own space (authored units) its patterns are read in,
    // and its inverse, whose transpose carries a normal there. Tri::patFrame / Sphere::patFrame
    // index them.
    struct PatFrame { Affine toObj, toWorld; };
    std::vector<PatFrame> patFrames;
    // Whether any pattern is read in a pattern frame -- what the device paths cannot do yet.
    bool hasObjectSpacePatterns() const { return !patFrames.empty() && !patterns.empty(); }
    // Turned spheres' axes (Sphere::frame): three world-space unit vectors each.
    struct SphereAxes { Vec3 ax, ay, az; };
    std::vector<SphereAxes> sphereAxes;
    // By sphere, the light it is (Hit::emitter, set where a hit is accepted: intersectSphereNow),
    // or -1; empty when no sphere is one. A side table, as sphereAxes is, so the record every BVH
    // leaf test reads stays small.
    std::vector<int> sphereEmitter;
    int sphereEmitterOf(const Sphere& s) const {
        const size_t i = (size_t)(&s - spheres.data());
        return (i < sphereEmitter.size()) ? sphereEmitter[i] : -1;
    }
    const Vec3* sphereAxesOf(const Sphere& s) const {
        return s.frame >= 0 ? &sphereAxes[(size_t)s.frame].ax : nullptr;
    }
    bool hasMotion() const { return !motionSets.empty() || !vertexKeys.empty(); }
    // The world boxes of the closed solids (Hit::solid: every sphere, and the triangles
    // markSolidFaces marks), in a tree, so the footprint probe traces its segment from the gather
    // point (PROBE-PATH) only where a solid may lie near it. A box too large costs a segment, never
    // a result. `solidBoundsKnown` is false until markSolidFaces takes them, and stays false for a
    // scene that moves, whose boxes hold only for its frame's instant: every segment is traced then.
    // By box, a world piece's faces where it has few (watertight::PieceBox), which decide for it -- a
    // room's box holds every gather point inside it, its faces few of them: `solidNearSpan[box]` the
    // start and count of its triangles' indices (`tris`) in `solidNearIdx`, a count of 0 the box alone.
    Bvh solidBoundsBvh;
    std::vector<uint32_t> solidNearIdx;
    std::vector<std::pair<uint32_t, uint32_t>> solidNearSpan;
    bool solidBoundsKnown = false;
    // Whether a closed solid lies within `rad` of the gather point `c` (normal `n`): its box, or where
    // its faces are kept one of them, not counting a face lying in the plane through `c` -- a closed
    // room's floor under it, which the segment up from the gather point never crosses (always, when
    // the boxes are not known).
    bool solidNear(const Vec3& c, const Vec3& n, double rad) const {
        if (!solidBoundsKnown) return true;
        const double onPlane = 1e-6 * rad;
        return solidBoundsBvh.traverseSphereAny(c, rad, [&](int k) {
            if ((size_t)k >= solidNearSpan.size() || solidNearSpan[(size_t)k].second == 0) return true;
            const auto [at0, cnt] = solidNearSpan[(size_t)k];
            for (uint32_t j = at0; j < at0 + cnt; ++j) {
                if (solidNearIdx[j] >= tris.size()) return true;
                const Tri& t = tris[solidNearIdx[j]];
                if (std::fabs(dot(t.v0 - c, n)) <= onPlane && std::fabs(dot(t.v1 - c, n)) <= onPlane &&
                    std::fabs(dot(t.v2 - c, n)) <= onPlane)
                    continue;
                if (watertight::nearFace(t, c, rad)) return true;
            }
            return false;
        });
    }
    // A time in frames (relative to the frame's instant) as the fraction of the motion interval
    // g_motionU holds, clamped to it.
    double motionU(double frames) const {
        if (!(motionB > motionA)) return 0.0;
        const double u = (frames - motionA) / (motionB - motionA);
        return u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u);
    }
    // Motion set `set`'s transform at the current path's time (g_motionU), and its inverse: the
    // same (set, time) asks again and again -- every candidate a ray tests, every pattern of a
    // shading point -- so the last one is kept per thread, keyed by the scene's generation.
    struct MotionNow { uint64_t gen = ~0ull; int set = -1; double u = -1.0; Affine D, Dinv; bool inv = false; };
    MotionNow& motionCache(int set) const {
        thread_local MotionNow m;
        if (m.gen != generation || m.set != set || m.u != g_motionU) {
            m.gen = generation; m.set = set; m.u = g_motionU;
            m.D = motionAt(set, g_motionU);
            m.inv = false;
        }
        return m;
    }
    Affine motionNow(int set) const { return motionCache(set).D; }
    Affine motionNowInverse(int set) const {
        MotionNow& m = motionCache(set);
        if (!m.inv) { m.Dinv = m.D.inverse(); m.inv = true; }
        return m.Dinv;
    }
    // Motion set `set`'s transform at the fraction u of the motion interval.
    Affine motionAt(int set, double u) const {
        const MotionKeys& mk = motionSets[(size_t)set];
        return keyedAffineAt(&motionXf[(size_t)mk.first], &motionT[(size_t)mk.first], mk.keys, u);
    }
    // Triangle `t` carried by the transform D: vertices and normals moved, everything else (UVs,
    // material, colour) its own, and the derived fields (gn, tangent, curvature, reach)
    // recomputed from the moved vertices.
    static Tri movedTri(const Tri& t, const Affine& D) {
        Tri o = t;
        o.v0 = D.apply(t.v0);
        o.v1 = D.apply(t.v1);
        o.v2 = D.apply(t.v2);
        // Normals map by the inverse transpose. A normal of zero ("none supplied" -- only before
        // Scene::build has fallen it back to the face normal) stays zero for finalize to fill.
        const Affine inv = D.inverse();
        const auto nrm = [&inv](const Vec3& n) {
            if (dot(n, n) < 1e-24) return Vec3{};
            const Vec3 m = inv.applyDirTranspose(n);
            return m * (1.0 / std::sqrt(dot(m, m)));
        };
        o.n0 = nrm(t.n0);
        o.n1 = nrm(t.n1);
        o.n2 = nrm(t.n2);
        o.finalize();
        bool nonUniform = false;   // its mesh's extent (bakeMeshSizes), which finalize reset, moved
        o.size = std::max(o.size, (float)(t.size * D.uniformScale(nonUniform)));
        return o;
    }
    // intersectTri / intersectSphere against a primitive as the current path sees it: itself,
    // unless it moves and the path has a time (g_motionU >= 0), then it at that time. A static
    // primitive pays one integer compare. The moving case lives out of line (FT_NOINLINE), so
    // these stay small enough to inline into every BVH leaf as the plain tests did.
    bool intersectTriNow(const TriShear& sh, const Ray& r, const Tri& t, double tmin, Hit& h) const {
        if ((t.motion < 0 && t.vkeys < 0) || g_motionU < 0.0) return intersectTri(sh, r, t, tmin, h, vcolData());
        if (t.vkeys >= 0) return intersectDeformingTri(sh, r, t, tmin, h);
        return intersectMovingTri(sh, r, t, tmin, h);
    }
    // A deforming triangle's corners at fraction u of the motion interval, into p[0..2], and with
    // `n` its corner normals: blended between the keys about u, a blended normal renormalised
    // (zero, where a corner has none authored, stays zero for Tri::finalize's face normal), then
    // -- when it is in a moving group, and `carried` -- carried by its group's motion set at u:
    // the keys are the shape in the group as it stands at the instant.
    void deformedCorners(const Tri& t, double u, Vec3* p, Vec3* n = nullptr, bool carried = true) const {
        int i; double f;
        motionBracket(t.vkeyCount, u, i, f);
        const Vec3* a = &vertexKeys[(size_t)t.vkeys + (size_t)i * 6];
        for (int c = 0; c < 3; ++c) p[c] = a[c] + (a[c + 6] - a[c]) * f;
        if (n)
            for (int c = 0; c < 3; ++c) {
                const Vec3 m = a[c + 3] + (a[c + 9] - a[c + 3]) * f;
                const double l2 = dot(m, m);
                n[c] = l2 > 1e-24 ? m * (1.0 / std::sqrt(l2)) : Vec3{0, 0, 0};
            }
        if (!carried || t.motion < 0) return;
        const bool now = u == g_motionU;
        const Affine D = now ? motionNow(t.motion) : motionAt(t.motion, u);
        for (int c = 0; c < 3; ++c) p[c] = D.apply(p[c]);
        if (!n) return;
        const Affine inv = now ? motionNowInverse(t.motion) : D.inverse();
        for (int c = 0; c < 3; ++c)
            if (dot(n[c], n[c]) > 0.0) n[c] = normalize(inv.applyDirTranspose(n[c]));   // the inverse transpose
    }
    // A deforming triangle at the path's time: tested by its blended corners alone first, and
    // rebuilt in full -- normals blended too -- only when the ray meets it nearer than the hit.
    FT_NOINLINE bool intersectDeformingTri(const TriShear& sh, const Ray& r, const Tri& t, double tmin,
                                           Hit& h) const {
        Vec3 p[3];
        deformedCorners(t, g_motionU, p);
        TriCrossing x;
        if (!triCross(sh, r, p[0], p[1], p[2], tmin, h.t, x)) return false;
        Tri tt = t;
        Vec3 n[3];
        deformedCorners(t, g_motionU, p, n);
        tt.v0 = p[0]; tt.v1 = p[1]; tt.v2 = p[2];
        tt.n0 = n[0]; tt.n1 = n[1]; tt.n2 = n[2];
        tt.finalize();
        tt.size = std::max(tt.size, t.size);   // its mesh's extent (bakeMeshSizes), which finalize reset
        if (!intersectTri(sh, r, tt, tmin, h, vcolData())) return false;
        h.deformTri = (int)(&t - tris.data());
        h.deformB1 = x.b1;   // intersectTri's own: the same crossing of the same corners
        h.deformB2 = x.b2;
        return true;
    }
    bool intersectSphereNow(const Ray& r, const Sphere& s, double tmin, Hit& h) const {
        const bool got = (s.motion < 0 || g_motionU < 0.0) ? intersectSphere(r, s, tmin, h, sphereAxesOf(s))
                                                           : intersectMovingSphere(r, s, tmin, h);
        if (got && !sphereEmitter.empty()) h.emitter = sphereEmitterOf(s);
        return got;
    }
    // A moving triangle at the path's time: tested by its moved vertices alone first, and
    // rebuilt in full only when the ray meets it nearer than the hit so far.
    FT_NOINLINE bool intersectMovingTri(const TriShear& sh, const Ray& r, const Tri& t, double tmin,
                                        Hit& h) const {
        const Affine D = motionNow(t.motion);
        TriCrossing x;
        if (!triCross(sh, r, D.apply(t.v0), D.apply(t.v1), D.apply(t.v2), tmin, h.t, x)) return false;
        const Tri tt = movedTri(t, D);
        if (!intersectTri(sh, r, tt, tmin, h, vcolData())) return false;
        h.motionSet = t.motion;
        return true;
    }
    // Sphere `s` carried by D: its centre moved, its radius scaled by D's (uniform) scale -- the
    // loader builds a sphere its keys scale unevenly as a mesh.
    static Sphere movedSphere(const Sphere& s, const Affine& D) {
        bool nonUniform = false;
        Sphere o = s;
        o.c = D.apply(s.c);
        o.r = s.r * D.uniformScale(nonUniform);
        return o;
    }
    FT_NOINLINE bool intersectMovingSphere(const Ray& r, const Sphere& s, double tmin, Hit& h) const {
        const Affine D = motionNow(s.motion);
        const Sphere ss = movedSphere(s, D);
        if (!intersectSphere(r, ss, tmin, h)) return false;
        // Only now, on a hit: its axes turned with it, so its texture does (a blend of two
        // rotations is not quite one, so each is renormalised).
        const Vec3* base = sphereAxesOf(s);
        const Vec3 world[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        if (!base) base = world;
        const Vec3 turned[3] = {normalize(D.applyDir(base[0])), normalize(D.applyDir(base[1])),
                                normalize(D.applyDir(base[2]))};
        sphereSurfaceUV(h, h.ng, turned);
        h.motionSet = s.motion;
        return true;
    }

    // An isosurface, a curve segment or an instance as the current path sees it, as
    // intersectTriNow does a triangle. One that moves is met where it sits at the instant, by
    // the ray carried back there through the inverse of its motion at the path's time -- an
    // affine map keeps the ray's parameter t, so the hit's t stands -- and its hit is carried out
    // again (hitToMoved).
    bool intersectImplicitNow(const Ray& r, const Implicit& im, double tmin, Hit& h,
                              const PatTables* tabs, bool anyHit = false) const {
        if (im.motion < 0 || g_motionU < 0.0) return intersectImplicit(r, im, tmin, h, tabs, anyHit);
        return intersectMovingImplicit(r, im, tmin, h, tabs, anyHit);
    }
    bool intersectCurveNow(const CurveRay& cray, const Ray& r, const CurveSeg& cs, double tmin,
                           Hit& h, bool anyHit = false) const {
        if (cs.motion < 0 || g_motionU < 0.0) return intersectCurveSeg(cray, r, cs, tmin, h, anyHit);
        return intersectMovingCurve(r, cs, tmin, h, anyHit);
    }
    // An instance's nearest hit nearer than h.t, written to h in world space.
    bool intersectInstanceNow(const Ray& r, const MeshInstance& inst, double tmin, Hit& h,
                              const float* vcol) const {
        Hit lh; lh.t = h.t;                    // running world tMax == local tMax
        if (!blasList[inst.blasId].intersectLocal(instanceLocalRay(inst, r), tmin, lh, vcol)) return false;
        instanceHitOut(inst, lh);
        h = lh;
        return true;
    }
    bool occludedInstanceNow(const Ray& r, const MeshInstance& inst, double tmin, double seg,
                             const float* vcol) const {
        return occludedInstancePastNow(r, inst, tmin, seg, vcol, [](int) { return false; }, nullptr);
    }
    // occludedInstanceNow, but a triangle whose material `passes` (by matId) does not block: Blas::occludedLocalPast.
    template <class Passes>
    bool occludedInstancePastNow(const Ray& r, const MeshInstance& inst, double tmin, double seg, const float* vcol,
                                 Passes&& passes, bool* met) const {
        return blasList[inst.blasId].occludedLocalPast(instanceLocalRay(inst, r), tmin, seg, vcol, passes,
                                                       met);   // world seg == local seg
    }
    // Whether instance `inst` moves for the path's time.
    bool instanceMovesNow(const MeshInstance& inst) const { return inst.motion >= 0 && g_motionU >= 0.0; }
    // Ray `r` in `inst`'s local space as the path's time places it -- carried back to the instant first
    // where it moves -- on which the same t names the same point; and a hit `lh` found on it carried out
    // to world space, and on by the motion. Every query of an instance's triangles goes by these two.
    Ray instanceLocalRay(const MeshInstance& inst, const Ray& r) const {
        const Ray ri = instanceMovesNow(inst) ? rayToInstant(motionNowInverse(inst.motion), r) : r;
        return Ray{inst.toLocal.apply(ri.o), inst.toLocal.applyDir(ri.d)};
    }
    void instanceHitOut(const MeshInstance& inst, Hit& lh) const {
        instanceHitToWorld(inst, lh, mats.data());
        if (instanceMovesNow(inst)) hitToMoved(motionNow(inst.motion), motionNowInverse(inst.motion), inst.motion, lh);
    }
    // `r` carried back to the instant by Dinv: the same parameter t names the same point.
    static Ray rayToInstant(const Affine& Dinv, const Ray& r) {
        Ray lr = r;
        lr.o = Dinv.apply(r.o);
        lr.d = Dinv.applyDir(r.d);
        return lr;
    }
    // A hit found where a mover sits at the instant, carried out to where the motion D (Dinv its
    // inverse) has it at the path's time: the point, the normals by the inverse transpose, the
    // tangent, the frame's handedness, the curvature and fibre radius by D's mean scale, the
    // coordinate reach (Hit::pscale) by D's size; and the set, so patterns read the point back
    // at the instant (patCtxFromHit).
    static void hitToMoved(const Affine& D, const Affine& Dinv, int set, Hit& h) {
        h.p = D.apply(h.p);
        h.n = normalize(Dinv.applyDirTranspose(h.n));
        h.ng = normalize(Dinv.applyDirTranspose(h.ng));
        const Vec3 wt = D.applyDir(h.tangent);
        const double wl = std::sqrt(dot(wt, wt));
        if (wl > 1e-12) h.tangent = wt * (1.0 / wl);
        const double det = D.det();
        if (det < 0.0) h.bitangentSign = -h.bitangentSign;
        const double s = std::cbrt(std::fabs(det));
        if (s > 0.0) h.curv /= s;
        h.fiberRadius *= s;
        h.size *= s;
        double f2 = 0.0;
        for (double m : D.m) f2 += m * m;
        h.pscale = std::sqrt(f2) * h.pscale + length(D.t);
        h.motionSet = set;
    }
    // A light as the current path sees it. It moves only rigidly (Emitter::motion), so it is
    // sampled where it sits at the instant -- a shading point carried there first -- and the
    // sample carried out: points by its motion at the path's time, directions and normals by
    // that motion's rotation. Each is the identity for a still light or a path without a time.
    bool lightMoves(const Emitter& em) const { return em.motion >= 0 && g_motionU >= 0.0; }
    Vec3 lightPointNow(const Emitter& em, const Vec3& p) const {
        return lightMoves(em) ? motionNow(em.motion).apply(p) : p;
    }
    // `d` a unit direction or normal: between two keys the motion is their blend, which shrinks
    // what it turns, so the carried vector is made unit again.
    Vec3 lightDirNow(const Emitter& em, const Vec3& d) const {
        return lightMoves(em) ? normalize(motionNow(em.motion).applyDir(d)) : d;
    }
    Vec3 lightPointThen(const Emitter& em, const Vec3& p) const {   // into the instant
        return lightMoves(em) ? motionNowInverse(em.motion).apply(p) : p;
    }
    Vec3 lightDirThen(const Emitter& em, const Vec3& d) const {     // into the instant, made unit
        return lightMoves(em) ? normalize(motionNowInverse(em.motion).applyDir(d)) : d;
    }
    // A light whose keys scale it (MotionKeys::shape: a similarity, or for a flat light any affine)
    // keeps its radiance but not its size, so what its samplers measure at the instant is carried
    // by these. Each is the identity for a light that moves rigidly (bit for bit), holds still, or
    // a path without a time.
    bool lightScales(const Emitter& em) const {
        return lightMoves(em) && motionSets[(size_t)em.motion].shape != kMotionRigid;
    }
    // A surface normal of the light (unit, at the instant) carried out: as lightDirNow under a
    // similarity, by the inverse transpose under any other affine.
    Vec3 lightNormalNow(const Emitter& em, const Vec3& n) const {
        if (!lightMoves(em) || motionSets[(size_t)em.motion].shape != kMotionAffine) return lightDirNow(em, n);
        return normalize(motionNowInverse(em.motion).applyDirTranspose(n));
    }
    // How much the light's area grows at the path's time about a point whose normal there is
    // `nNow` (unit): |det D| / |D^T nNow|, s^2 under a similarity of scale s, 0 where the keys
    // flatten it in its own plane. Where D flattens space along the light's normal (D^T nNow = 0:
    // the light lies in the plane D keeps), |cof(D) nNow|, the area the light keeps there. An area
    // density at the instant divides by it, a photon's power multiplies by it (emitterSamplePoint
    // turns a 0 into no emission).
    double lightAreaScale(const Emitter& em, const Vec3& nNow) const {
        if (!lightScales(em)) return 1.0;
        const Affine& D = motionNow(em.motion);
        const double l = length(D.applyDirTranspose(nNow));
        return l > 0.0 ? std::fabs(D.det()) / l : length(D.applyCofactor(nNow));
    }
    // A sphere light's sample at the path's time (it moves), on the sphere its geometry is then
    // (movedSphere: the centre carried, the radius by the motion's mean scale): `n`, its unit
    // normal at the instant, carried, and the point of the moved sphere along it returned. The
    // sample's own point is not carried: carried, it would leave that sphere between keys, where a
    // blend of two turns shrinks what it turns, and a photon born there, or a shadow ray aimed at
    // it, would meet the light's own surface.
    Vec3 lightSpherePointNow(const Emitter& em, Vec3& n) const {
        const Affine D = motionNow(em.motion);
        bool nonUniform = false;
        n = normalize(D.applyDir(n));
        return D.apply(em.origin) + n * (em.radius * D.uniformScale(nonUniform));
    }
    // A deforming triangle's doubled area as a light chooses it when it has none at the instant:
    // its mean over the triangle's keys, unmoved (any positive weight serves, as long as the
    // sampler and the hit side measure a sample's area growth against the same one).
    double deformSelectArea2(const Tri& t) const {
        if (t.vkeys < 0 || t.vkeyCount < 1) return 0.0;
        double sum = 0.0;
        for (int k = 0; k < t.vkeyCount; ++k) {
            const Vec3* q = &vertexKeys[(size_t)t.vkeys + (size_t)k * 6];
            sum += length(cross(q[1] - q[0], q[2] - q[0]));
        }
        return sum / (double)t.vkeyCount;
    }
    // A deforming mesh light's sample at the path's time: triangle `k` of its meshTris as its
    // keys have it then (deformedCorners, carried by any group motion), the point at the sample's
    // barycentrics (b1, b2), its face normal turned to the side the instant's is, and how much the
    // triangle's area has grown (`areaScale`: 0 where it has collapsed then, its normal then the
    // instant's). One with no area at the instant has its growth measured against the area it is
    // chosen by (deformSelectArea2), its normal turned to its corner normals' side then. False,
    // `y` and `n` untouched, where it does not deform or the path has no time.
    bool deformedEmitPoint(const Emitter& em, int k, double b1, double b2, Vec3& y, Vec3& n,
                           double& areaScale) const {
        if (!em.deforms || g_motionU < 0.0 || k < 0) return false;
        const EmitTri& et = em.meshTris[(size_t)k];
        if (et.tri < 0 || tris[(size_t)et.tri].vkeys < 0) return false;
        const Tri& t = tris[(size_t)et.tri];
        Vec3 p[3], nk[3];
        const Vec3 c0 = cross(et.e1, et.e2);
        double l0 = length(c0);
        const bool flat = !(l0 > 0.0);   // no area at the instant: chosen by deformSelectArea2
        if (flat) {
            l0 = deformSelectArea2(t);
            if (!(l0 > 0.0)) return false;
            deformedCorners(t, g_motionU, p, nk);
        } else {
            deformedCorners(t, g_motionU, p);
        }
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
        const Vec3 c = cross(e1, e2);
        const double l = length(c);
        y = p[0] + e1 * b1 + e2 * b2;
        // The side it emits from: its normal's at the instant -- for a flat face, its corner normals'
        // then, turned as et.nrm turns from them (a two-sided surface's back face: Emitter::backFace).
        const double toward = flat ? dot(c, nk[0] + nk[1] + nk[2]) * (dot(et.nrm, t.n0 + t.n1 + t.n2) >= 0.0 ? 1.0 : -1.0)
                                   : dot(c0, et.nrm);
        n = (l > 0.0) ? c * ((toward >= 0.0 ? 1.0 : -1.0) / l) : et.nrm;
        areaScale = l / l0;
        return true;
    }
    // How much a light's area has grown about a hit on it at the path's time: its deforming
    // triangle's (Hit::deformTri, the triangle's area now over the instant's), else
    // lightAreaScale about the hit's normal. A light with no area then has no hit on it, so a 0
    // (rounding's) reads as 1, keeping the density finite.
    double lightAreaScaleAt(const Emitter& em, const Vec3& nNow, int deformTri) const {
        double J = 1.0;
        if (deformTri >= 0 && g_motionU >= 0.0) {
            const Tri& t = tris[(size_t)deformTri];
            Vec3 p[3];
            deformedCorners(t, g_motionU, p);
            const double l = length(cross(p[1] - p[0], p[2] - p[0]));
            double l0 = length(cross(t.v1 - t.v0, t.v2 - t.v0));
            if (!(l0 > 0.0)) l0 = deformSelectArea2(t);   // as the sampler chose it
            if (l0 > 0.0) J = l / l0;
        } else {
            J = lightAreaScale(em, nNow);
        }
        return J > 0.0 ? J : 1.0;
    }
    // An AIMED quad (Emitter::normalTilted) as the current path sees it: its face and its lean turn
    // with it, so each reading takes `w` (the unit direction leaving the patch, at the path's time)
    // back to the instant first, and a direction it draws is carried out. Emitter's own readings
    // for a still light or a path without a time.
    Vec3 aimFaceNow(const Emitter& em) const { return lightDirNow(em, em.nGeom); }
    double aimCosNow(const Emitter& em, const Vec3& w) const { return em.aimCos(lightDirThen(em, w)); }
    double aimRadianceNow(const Emitter& em, const Vec3& w) const {
        return em.aimRadiance(lightDirThen(em, w));
    }
    double aimDirPdfNow(const Emitter& em, const Vec3& w) const { return em.aimDirPdf(lightDirThen(em, w)); }
    Vec3 sampleAimDirNow(const Emitter& em, Pcg32& rng, double& pdfW) const {
        return lightDirNow(em, em.sampleAimDir(rng, pdfW));
    }

    // A moving isosurface (its march measures steps by the ray direction's own length, so the
    // carried ray needs no renormalising).
    FT_NOINLINE bool intersectMovingImplicit(const Ray& r, const Implicit& im, double tmin, Hit& h,
                                             const PatTables* tabs, bool anyHit) const {
        const Affine Dinv = motionNowInverse(im.motion);
        if (!intersectImplicit(rayToInstant(Dinv, r), im, tmin, h, tabs, anyHit)) return false;
        if (!anyHit) hitToMoved(motionNow(im.motion), Dinv, im.motion, h);
        return true;
    }
    FT_NOINLINE bool intersectMovingCurve(const Ray& r, const CurveSeg& cs, double tmin, Hit& h,
                                          bool anyHit) const {
        const Affine Dinv = motionNowInverse(cs.motion);
        const Ray lr = rayToInstant(Dinv, r);
        if (!intersectCurveSeg(makeCurveRay(lr.d), lr, cs, tmin, h, anyHit)) return false;
        if (!anyHit) hitToMoved(motionNow(cs.motion), Dinv, cs.motion, h);
        return true;
    }

    // Per-vertex COLOURS, three linear-RGB floats per entry, indexed by Tri::vcol (which
    // names the first of the triangle's three consecutive entries). Empty for the
    // overwhelming majority of scenes; see Tri::vcol for why this is a side table.
    std::vector<float> vertColors;
    const float* vcolData() const { return vertColors.empty() ? nullptr : vertColors.data(); }
    std::vector<Material> mats;
    std::vector<Texture> textures;   // image textures referenced by materials (Phase 3b)
    std::vector<Pattern> patterns;   // procedural scalar fields for math-driven material props (§4)
    std::vector<Record>  records;    // parametric records: named per-channel LUTs (§records)
    // N-D data tables, sampled from a pattern expression: regular lattices as
    // `grid:<name>(c0, …)` and scattered samples as `scatter:<name>(c0, …)`. Headers
    // and numbers are split so ALL of them share ONE flat pool: a table refers to its
    // run by offset (never by pointer, which would dangle when the pool grows), and
    // that is also the exact shape the GPU uploads — one array however many tables.
    std::vector<PatGrid>    grids;
    std::vector<PatScatter> scatters;
    std::vector<float>      dataPool;
    // Non-owning view of the three vectors above, for evaluators that only forward the
    // tables onward (implicit fields, medium density/ior programs). Cheap enough to
    // build once per ray/traversal, which is the ONLY correct lifetime: a Scene is
    // copied and moved (buildCornell returns by value), so a stored PatTables would
    // dangle. Never cache it in a member — pass it as a parameter.
    // The N-D slice `-nd` evaluates implicit fields on. `dims == 0` (the default) is the
    // ordinary 3-D case and every evaluator skips the transform, so a scene without -nd is
    // untouched. Unlike the mesh path, which has to be given extra-dimensional content by
    // `emboss`/`extrude`, a FIELD already exists everywhere in N-space: tilting the slice
    // is enough to make its cross-section genuinely change.
    PatSlice ndSlice;

    // ---- The frame's time, `t` (FTSL-TIME 36a) ------------------------------------------
    // A field or pattern expression may read `t`, the frame's time in seconds. The compiler
    // hoists each sub-expression of `t` alone into a TIME PROGRAM (pattern.h PatTimeScope),
    // kept here, and the programs the renderers run read its frame's value (PatOp::TimeVal)
    // out of `timeVals`, which setTime remakes once a frame along with whatever was made from
    // a field or pattern that reads `t` (refreshTimeProducts). A scene with no time program
    // reads no `t`, and none of this costs it anything.
    double time = 0.0;                 // the frame's time, seconds
    std::vector<PatNode> timePool;     // the time programs, back to back
    std::vector<int> timeOff, timeLen; // each one's run in timePool
    std::vector<double> timeVals;      // each one's value at `time`
    // Which time programs something RENDERED reads (markTimeLive, at every build: an isosurface's
    // field, a medium's programs, and the patterns, record drivers and stops of the materials a
    // surface shows). A pattern block nothing uses, or a record no material binds -- a library's,
    // `include`d whole -- registers programs but makes the scene no less still.
    std::vector<char> timeLive;
    bool timeLiveAny = false;
    bool hasTimePrograms() const { return !timeOff.empty(); }
    // Whether the scene reads `t`: some rendered expression reads a time program. What every
    // decision about time asks (the frames' grouping, the guards, the log), never hasTimePrograms.
    bool readsTime() const { return timeLiveAny; }
    void markTimeLive();
    // Every rendered expression that may read `t`, as fn(name, program): the walk markTimeLive and
    // timeReport share, so what makes the scene time-dependent and what the log names are one list.
    // `name` is a callable making the reader's description ("material 'gloss''s roughness pattern"),
    // so a caller that needs none -- markTimeLive, at every build -- makes none.
    template <class F> void forEachTimeReader(F&& fn) const;
    // An isosurface's name for the log: "isosurface 'gem'", or "isosurface #2" where it has none.
    std::string implicitLabel(size_t i) const {
        return implicits[i].name.empty() ? "isosurface #" + std::to_string(i) : "isosurface '" + implicits[i].name + "'";
    }
    // Whether emitter `e` draws from a program `reads` says yes to: its emission pattern, or the field a
    // Glow glows on -- the programs its selection weight is measured from (finalizeEmitters).
    template <class Pred> bool emitterReads(const Emitter& e, Pred&& reads) const {
        if (e.emitPat >= 0 && (size_t)e.emitPat < patterns.size() && reads(patterns[(size_t)e.emitPat].nodes))
            return true;
        return e.shape == EmitterShape::Glow && !e.glowSphere && e.glowPrim >= 0 &&
               (size_t)e.glowPrim < implicits.size() && reads(implicits[(size_t)e.glowPrim].exprNodes);
    }
    // What the last setTime that changed anything remade (refreshTimeProducts), for the log, and
    // whether it moved geometry -- an isosurface's field read a changed value -- which a preview made
    // of polygons must make again (main.cpp rasterAt); what else reads `t` reads it as it shades.
    std::string lastTimeRemade;
    bool lastTimeMovedGeometry = false;
    // Register a time program -- the same one twice is one -- and take its value at `time`; its
    // index, which the TimeVal nodes that stand for it name. Defined after bindPatScene.
    int addTimeProgram(const PatNode* p, int n);
    // Time program k's value at `time`: the host VM run over it, the scene's tables bound.
    double evalTimeProgram(size_t k) const;
    // Put the scene at time `t`: every time program's value, then every product made from a field
    // or pattern that reads `t`. True when that changed anything, and then the scene has a new
    // `generation`, so no cache keyed on it serves one frame's products to another. A scene that
    // reads no `t` only records the time.
    bool setTime(double t);
    // Remake, at `time`, what was made from a field or pattern reading a time program whose value
    // `changed` (a flag per time program): an isosurface's estimated Lipschitz bound, a medium's
    // estimated majorant and majorant grid (where its density or bound changed) and inside sign
    // (where its bound did), the emitters' selection weights where an emitter's pattern or glowing
    // field reads one, and the lights' enclosing solids where a field does. Everything else is
    // kept. Returns what it remade, for the log ("" for nothing).
    std::string refreshTimeProducts(const std::vector<char>& changed);
    // What reads `t` and what refreshTimeProducts remakes, for the log: "" when nothing does.
    std::string timeReport() const;

    PatTables patTables() const {
        PatTables t;
        t.slice = (ndSlice.dims > 3) ? &ndSlice : nullptr;
        t.grids     = grids.empty()    ? nullptr : grids.data();
        t.nGrids    = (int)grids.size();
        t.scatters  = scatters.empty() ? nullptr : scatters.data();
        t.nScatters = (int)scatters.size();
        t.dataPool  = dataPool.empty() ? nullptr : dataPool.data();
        t.dataPoolN = (int)dataPool.size();
        t.timeVals  = timeVals.empty() ? nullptr : timeVals.data();
        t.nTimeVals = (int)timeVals.size();
        return t;
    }
    // ---- `cavity` probe settings (O3 stage 2) --------------------------------------
    // How far a cavity probe ray reaches. Cavity is a NON-LOCAL measure, so unlike
    // `curv` it has no intrinsic scale — "is this enclosed?" is only meaningful
    // relative to a distance, and the same corner reads deeply enclosed at 1 cm and
    // wide open at 1 m. Authored as `scene { cavity_radius <len> }`; when left at 0 the
    // loader derives 2% of the scene's AABB diagonal, which is scale-robust (the same
    // model reads the same whether it was authored in metres or millimetres) and beats
    // any fixed default, since scenes here range from fibres to rooms.
    double cavityRadius = 0.0;
    // Probe ray count. Deliberately a fixed, DETERMINISTIC direction set (see cavityAt),
    // not a Monte-Carlo estimate: a mask that changed sample to sample would inject its
    // own variance into every material it drives and smear under MIS.
    int cavitySamples = 16;
    // Load-time gate: true only if some bound pattern actually reads `cavity`. Every
    // probe is skipped otherwise, so a scene that does not use the feature pays exactly
    // nothing — which matters, because this is the one pattern input that costs rays.
    // Set before build(), whose emitters' selection weights read emission patterns (Emitter::selW):
    // a cavity among them, with the radius build() derives where none was given.
    bool needsCavity = false;
    Sensor sensor;
    // Participating media. Zero or more independent regions (global haze, bounded
    // boxes/spheres, heterogeneous blobs) that may overlap. The forward tracer treats
    // them as superposed: extinction adds (sigma_t = sum over media containing the
    // point), so transmittance is the product of per-medium transmittances and a
    // collision is the earliest of the media's independent free-flight samples (with
    // the scattering medium chosen by the Poisson superposition theorem). Empty =>
    // vacuum. EVERY transport layer superposes the full vector: the forward tracer, BDPT
    // (mode D/J, both devices), both device megakernels, and — since 0.254.0 — the CPU
    // backward tracer, which until then collapsed it to a single unbounded homogeneous
    // haze via a `backwardMedium()` accessor that no longer exists.
    std::vector<Medium> media;

    bool anyMedium() const { return !media.empty(); }
    // Whether the hero-wavelength bundle can cross every medium here: each one's extinction is
    // flat in wavelength (Medium::achroSigma), so a free flight, its transmittance and the albedo
    // coin are the same for every member, and a rainbow phase -- the one direction left that
    // depends on wavelength -- is carried by spectral MIS. Modes R, W and D gate their bundle on
    // it, host and device.
    bool mediaKeepBundle() const {
        for (const Medium& m : media) if (!m.achroSigma) return false;
        return true;
    }

    // Emitters. Forward tracing selects one per photon with probability
    // proportional to power (so every photon carries beta = totalPower, keeping
    // the estimator unbiased); backward tracing samples wavelengths from the
    // combined emission distribution and sums NEE over all emitters.
    std::vector<Emitter> emitters;
    std::vector<double> emitterCdf;   // cumulative power, normalised to [0,1]
    double totalPower = 0.0;
    // Set true when at least one emitter authored an absolute flux (`power <watts>`
    // or `lumens <lm>`): the emitter SPDs are then scaled to real radiant power, so
    // the film's radiometric scale is physically meaningful and writeFilm uses a
    // fixed photographic exposure instead of the per-image auto-exposure anchor.
    bool absolute = false;
    // Combined emission wavelength sampler over g(lambda)=sum_k area_k*PI*SPD_k,
    // with emitG = its integral. invPdfLambda(lambda) = emitG / g(lambda) is the
    // per-lambda weight the backward reference needs (see backward.h).
    EmissionSampler emitSampler;
    double emitG = 0.0;
    // The cells mode M's and mode S's spectral carrier is read in (SpecCells): the uniform bins, split
    // at this scene's tables' steps and support edges; built with emitSampler, whose masses it holds.
    SpecCells specCells;
    // g(lambda) at emitSampler's bin centres, tabulated once by finalizeEmitters, so the samplers
    // finalizeCameraSpectrum builds on the same bins read it rather than every emitter's spectrum.
    std::vector<double> emitGTab;
    // The glows' share of g (finalizeEmitters): what emitSampler, and every wavelength density built
    // on it, gives the glows no emitter samples (isGlow), so a wavelength only a glow emits is drawn
    // too -- a camera path sees the glow, and no light's spectrum need cover it. A twentieth of g's
    // mass between them (all of it in a scene of glows alone), each in its own emission's shape;
    // tabulated per nm, read through glowG, and part of emitterG. Empty without a glow. Device twin
    // DScene::glowG.
    std::vector<double> glowGTab;
    double glowG(double lambda) const {
        if (glowGTab.empty()) return 0.0;
        const double t = lambda - LAMBDA_MIN;
        size_t i = (t > 0.0) ? (size_t)t : 0;
        if (i >= glowGTab.size()) i = glowGTab.size() - 1;
        return glowGTab[i];
    }
    // A Spectrum reading `tab` -- a function tabulated at the bin centres LAMBDA_MIN + (i + 0.5) *
    // step -- back at those centres, the points EmissionSampler::build evaluates. `tab` must
    // outlive it.
    static Spectrum binTable(const std::vector<double>& tab, double step) {
        return [&tab, step](double w) {
            const double t = (w - LAMBDA_MIN) / step;
            size_t i = (t > 0.0) ? (size_t)t : 0;
            if (i >= tab.size()) i = tab.size() - 1;
            return tab[i];
        };
    }
    // ...and the same with the fires' emission added (finalizeCameraSpectrum): what a backward
    // camera path samples its wavelengths from, invPdf = camG / (g(lambda) + fireG(lambda)).
    EmissionSampler camSampler;
    double camG = 0.0;
    // camSampler's mass in each carrier cell (specCells): what mode J's support rule weighs the cells a
    // walk left open by (JSpecRun::walkMass). Mode U's walk is drawn from emitSampler, whose masses the
    // cells hold themselves (SpecCells::mass).
    std::vector<double> camCellMass;
    // What a backward camera path actually DRAWS its wavelengths from: camSampler's g(lambda)
    // times a window over the visible band, so no draw is spent where the eye sees nothing --
    // for a 1500 K fire most of g lies in the near infrared. The radiance estimate keeps the
    // per-lambda weight camG / g; the film multiplies a draw by camFilmWeight, the ratio of the
    // two densities, so every caller below the camera sees the numbers it saw when the draw
    // came from camSampler (backward.h renderRows).
    EmissionSampler camVisSampler;   // mode R
    EmissionSampler camWSampler;     // mode W (`whitted`)
    const EmissionSampler& camDraw(bool whitted) const { return whitted ? camWSampler : camVisSampler; }
    // The film's weight for a camera wavelength drawn from camDraw(whitted): the illuminant's
    // density over the drawn one, both as the samplers' own binned densities on the same bin, so
    // the estimate's expectation is exactly what a draw from camSampler gave -- and the weight is
    // exactly 1 wherever the two samplers coincide (FTRACE_CAM_VIS=0).
    double camFilmWeight(double lambda, bool whitted) const {
        const double pv = camDraw(whitted).pdfAt(lambda);
        return (pv > 0.0) ? camSampler.pdfAt(lambda) / pv : 0.0;
    }

    // --- Volumetric blackbody emitters (fire) --------------------------------
    // Any medium carrying a `temperature` grid is ALSO a self-illuminating
    // isotropic volume emitter. Forward tracing treats each as a pseudo-emitter:
    // with probability totalEmissionPower/(totalPower+totalEmissionPower) a photon
    // is born inside the volume (uniform position in the box it emits in, uniform
    // wavelength, isotropic direction) carrying beta = grandTotal·κ_e(x,λ)/meanKe,
    // where κ_e = the medium's emissionAt(). The `power`/`meanKe` are estimated at
    // build() by Monte-Carlo sampling the emission field; `power` only tunes the
    // photon light-vs-fire split (it cancels in the physics), so the absolute fire
    // brightness is set purely by emissionAt (i.e. by `emission_scale`).
    struct EmissiveVolume {
        int    mediumIndex = -1;
        Vec3   bmin{0,0,0}, bmax{0,0,0};   // the box it emits in (Scene::vdbPositiveBox)
        double voxel = 0.0;                // its temperature grid's shortest voxel edge
        double meanKe = 0.0;               // mean emissionAt over bbox×band (β normaliser)
        double power  = 0.0;               // 4π·V·meanKe·Δλ (selection weight)
        // Blackbody wavelength importance sampler (at the medium's peak temperature,
        // emitKelvin). Sampling λ ~ Planck(emitKelvin) instead of uniformly makes the
        // per-photon β nearly constant across λ — collapsing the spectral colour
        // speckle a uniform draw leaves in the hot core (variance-only; unbiased).
        EmissionSampler lamSampler;
        Spectrum planck;                   // the curve lamSampler tabulates (Scene::fireG)
        // A coarse grid over [bmin, bmax] of the emitted power per volume, for drawing a point in
        // proportion to it (mode R's and mode D's fire light sampling; Scene::buildFireCells).
        // Cells of equal volume, x fastest; cellCdf is the normalised running sum of cellW. Never
        // empty once built: one uniform cell when the estimate found no power anywhere.
        int gres[3] = {0, 0, 0};
        std::vector<double> cellW, cellCdf;
        double cellSum = 0.0;
        // The cells' size along each axis, its reciprocal (gres over the box), and the point
        // density's scale, cellW[c] * pointNorm in cell c: what firePointPdf walks the grid with.
        double cellSize[3] = {0, 0, 0}, invCell[3] = {0, 0, 0}, pointNorm = 0.0;

        // A point drawn in proportion to the cell powers (a cell by cellCdf from u0, uniform inside
        // it from u1..u3), and the volume density of that draw at `x` (0 outside the box).
        Vec3 cellPoint(double u0, double u1, double u2, double u3) const {
            const size_t n = cellCdf.size();
            if (n == 0) throw std::logic_error("EmissiveVolume::cellPoint before buildFireCells");
            size_t ci = (size_t)(std::lower_bound(cellCdf.begin(), cellCdf.end(), u0) - cellCdf.begin());
            if (ci >= n) ci = n - 1;
            const int i = (int)(ci % (size_t)gres[0]);
            const int j = (int)((ci / (size_t)gres[0]) % (size_t)gres[1]);
            const int k = (int)(ci / ((size_t)gres[0] * (size_t)gres[1]));
            const Vec3 ext = bmax - bmin;
            return Vec3(bmin.x + ext.x * (i + u1) / gres[0], bmin.y + ext.y * (j + u2) / gres[1],
                        bmin.z + ext.z * (k + u3) / gres[2]);
        }
        double cellPdf(const Vec3& x) const {
            if (cellCdf.empty()) throw std::logic_error("EmissiveVolume::cellPdf before buildFireCells");
            const Vec3 ext = bmax - bmin;
            int c[3];
            for (int a = 0; a < 3; ++a) {
                const double t = ((&x.x)[a] - (&bmin.x)[a]) / (&ext.x)[a];
                if (!(t >= 0.0 && t <= 1.0)) return 0.0;
                c[a] = std::min((int)(t * gres[a]), gres[a] - 1);
            }
            const double cellVol = (ext.x / gres[0]) * (ext.y / gres[1]) * (ext.z / gres[2]);
            return cellW[((size_t)c[2] * gres[1] + c[1]) * gres[0] + c[0]] / (cellSum * cellVol);
        }

        // How many points a ray's stretch [ta, tb] through the box gets when its emission is
        // integrated (segmentPoints): about one per voxel of the temperature grid, 4 to 32 -- the
        // emission rises steeply with temperature, so a coarser rule leaves the hot core to luck.
        int strata(double ta, double tb) const {
            return (voxel > 0.0) ? std::clamp((int)std::ceil((tb - ta) / voxel), 4, 32) : 4;
        }

        // Jittered stratified points s, one per stratum of the stretch o + s d, s in [ta, tb]
        // (from clipRayBox), stopping at `tEnd` (the surface the ray reaches): visit(s, T, kelvin,
        // dt) at each point where the fire is hot, with `dt` the stratum length -- so the sum of
        // dt * T * j over the points estimates the integral of T j along the stretch -- and T an
        // unbiased estimate of the transmittance from o to the point: the product of the factors
        // step(T, a, len, s0) multiplies into it for the consecutive sub-segments a + d [0, len],
        // a = o + d s0, each an independent unbiased estimate (a 0 ends the walk), times the
        // Beer-Lambert exp(-absorb s) of a dielectric the ray runs inside (absorb 0 outside one).
        template <class Step, class Visit>
        void segmentPoints(const Medium& med, const Vec3& o, const Vec3& d, double ta, double tb,
                           double tEnd, double absorb, Pcg32& rng, Step&& step,
                           Visit&& visit) const {
            const int K = strata(ta, tb);
            const double dt = (tb - ta) / K;
            double T = 1.0, sPrev = 0.0;
            for (int k = 0; k < K; ++k) {
                const double s = ta + (k + rng.uniform()) * dt;
                if (s >= tEnd) break;
                step(T, o + d * sPrev, s - sPrev, sPrev);
                if (!(T > 0.0)) break;
                sPrev = s;
                const double kelvin = med.temperatureAt(o + d * s);
                if (!(kelvin > 0.0)) continue;
                visit(s, (absorb > 0.0) ? T * std::exp(-absorb * s) : T, kelvin, dt);
            }
        }
    };
    std::vector<EmissiveVolume> emissiveVolumes;
    double totalEmissionPower = 0.0;

    // ================= THE SPECTRAL BOW LUT (gather-time fold, 0.256.0) =====================
    //
    // The deposit-time fold (Emitter::cieMean, and the SPECTRAL FOLD that carries T(lambda)
    // through surfaces) can only fire when the beam's medium has a FLAT gather-time tail,
    // because folding throws the wavelength away and the gather then has nothing to evaluate
    // sigma_s / phase / CIE at. A `phase rainbow` medium fails that test, so every beam in
    // gallery_rain's rain curtain is stored monochromatic — and a beam is a LINE, so each one
    // paints a saturated streak down its whole length. Measured: 83.9% of the rain's beams sit
    // on a path that was wavelength-independent the whole way and are refused for this reason
    // alone.
    //
    // But look at what is actually left. For a medium whose sigma_s and sigma_t are flat and
    // whose ONLY chromatic term is the phase table, the gather's per-wavelength factor is
    //
    //     CIE(lambda) * p(cosTheta, lambda)
    //
    // and cosTheta is a scalar the gather already computed. So the fold does not have to
    // happen at deposit time at all: store the beam with its emitter's identity, and let the
    // GATHER integrate
    //
    //     Bow(cosTheta) = integral over lambda of  spd_e(lambda) * CIE(lambda)
    //                                              * p(cosTheta, lambda)  d lambda
    //                     / integral spd_e
    //
    // which is a function of ONE variable per (emitter, medium) pair and can be tabulated once
    // at build time. The beam then paints the ENTIRE spectral bow at its own scattering angle,
    // exactly, with no chromatic variance — instead of one sample of it. The bow gets sharper
    // and cleaner at the same time, because the tabulated integral is the answer the many
    // monochromatic beams were converging to.
    //
    // Two properties worth being explicit about:
    //   * It is NOT the 12-bin `Emitter::foldCie` quadrature. That grid exists to carry a
    //     smooth product of two smooth curves through a surface; a bow at a fixed angle is
    //     sharply peaked IN lambda (that is what makes it a bow), and 12 bins would alias it
    //     into visible colour steps. The table below integrates on the 1 nm grid, so the
    //     quadrature error is the same as everywhere else in the renderer.
    //   * It needs the path's spectral throughput to be flat, i.e. T(lambda) == 1. A beam that
    //     picked up a surface albedo carries per-bin weights that this table cannot know, so
    //     it does not qualify and falls back to the monochromatic record.
    //
    // `phaseLum` is the same integral against luminance alone, normalised by the emitter's
    // cieMean.y. It is what the gather uses as the SCALAR phase value — for the >0 guard and
    // for mode J's MIS weight — so that `cie * w` reproduces the spectral integral exactly
    // while every other factor in the chain stays where it was.
    struct BowLut {
        static constexpr int kBins = 8192;   // uniform in cosTheta over [-1, 1]
        std::vector<Vec3>   cie;             // Bow(cos) / phaseLum(cos): the effective colour
        std::vector<float>  phaseLum;        // the effective scalar phase
        bool valid() const { return !cie.empty(); }
        // Nearest-lower bin with linear interpolation; cosTheta is clamped, never wrapped.
        void eval(double cosTheta, Vec3& cieOut, double& phaseOut) const {
            double u = (cosTheta + 1.0) * 0.5 * (double)(kBins - 1);
            if (!(u > 0.0)) u = 0.0;
            if (u > (double)(kBins - 1)) u = (double)(kBins - 1);
            const int   i = (int)u;
            const int   j = (i + 1 < kBins) ? i + 1 : i;
            const double f = u - (double)i;
            cieOut   = cie[i] * (1.0 - f) + cie[j] * f;
            phaseOut = (double)phaseLum[i] * (1.0 - f) + (double)phaseLum[j] * f;
        }
    };
    // Row-major [emitter * media.size() + medium]. Entries for ineligible pairs are left
    // empty (`valid() == false`), so the lookup is a single bounds-checked index.
    std::vector<BowLut> bowLuts;
    const BowLut* bowLut(int em, int med) const {
        if (em < 0 || med < 0 || media.empty()) return nullptr;
        const size_t k = (size_t)em * media.size() + (size_t)med;
        if (k >= bowLuts.size() || !bowLuts[k].valid()) return nullptr;
        return &bowLuts[k];
    }
    // A medium qualifies when its coefficients are flat but its phase is not: that is exactly
    // the case the deposit-time fold must refuse and this table can serve.
    static bool bowLutEligible(const Medium& m) { return m.achroSigma != 0 && m.rainbow(); }

    // Give every LAYERED material's coat a material of its own: an uncoloured glossy lobe (a
    // dielectric coat's reflection carries no tint; the body supplies the colour) carrying the
    // coat's own roughness and maps. Appended once and idempotent -- build() runs more than
    // once on some paths, and a second pass must not grow a second coat. See Material::coatChild.
    void finalizeLayeredCoats() {
        const size_t n = mats.size();
        // A Fresnel coat's T-bar depends on its index alone: one per distinct index, over every
        // layered material and wavelength (a glTF import's hundreds of `ior 1.5` coats share one).
        std::unordered_map<double, double> fresnelTbar;
        const int nL = (int)(LAMBDA_MAX - LAMBDA_MIN) + 1;
        for (size_t i = 0; i < n; ++i) {
            if (mats[i].type != MatType::Layered || mats[i].coatChild >= 0) continue;
            // T-bar by nm (coatTbarOf). A manual coat has none: its factor is 1, and so neither its
            // coat nor its bodies are coated (coatParent, coatStack stay -1).
            mats[i].coatTbar.clear();
            mats[i].coatTbarNT = 1;
            const bool manual = (mats[i].coatModel == 2);
            if (mats[i].coatModel == 0) {
                const Material& L = mats[i];
                std::vector<double> tb((size_t)nL);
                for (int l = 0; l < nL; ++l) {
                    const double lam = LAMBDA_MIN + (double)l, n2 = L.ior(lam);
                    auto it = fresnelTbar.find(n2);
                    if (it == fresnelTbar.end()) it = fresnelTbar.emplace(n2, coatTbarOf(L, n2, 0.0, 0.0, lam)).first;
                    tb[(size_t)l] = it->second;
                }
                mats[i].coatTbar = std::move(tb);
            } else if (mats[i].coatModel == 1) {
                // A thin film: a row at its thickness, or, where a map or pattern varies it, rows across
                // that 0..1 profile of filmThickness, eight to the period the reflectance has in the
                // thickness at the shortest wavelength (lambda / (2 n_film)), which coatTbarAt
                // interpolates. The rows are independent: threaded.
                const Material& L = mats[i];
                std::vector<double> n2v((size_t)nL), nfv((size_t)nL);
                double nfMax = 1.0;
                for (int l = 0; l < nL; ++l) {
                    const double lam = LAMBDA_MIN + (double)l;
                    n2v[(size_t)l] = L.ior(lam);
                    nfv[(size_t)l] = L.filmIor(lam);
                    nfMax = std::max(nfMax, nfv[(size_t)l]);
                }
                const bool mapped = (L.filmThicknessTex >= 0 || L.filmThicknessPat >= 0) && L.filmThickness > 0.0;
                const int NT = mapped
                    ? std::clamp((int)std::ceil(8.0 * L.filmThickness * 2.0 * nfMax / LAMBDA_MIN) + 1, 9, 257)
                    : 1;
                std::vector<double> tb((size_t)NT * (size_t)nL);
                ft::parallelForAll(tb.size(), 64, [&](size_t idx) {
                    const int r = (int)(idx / (size_t)nL), l = (int)(idx % (size_t)nL);
                    const double th = (NT == 1) ? L.filmThickness : L.filmThickness * (double)r / (double)(NT - 1);
                    tb[idx] = coatTbarOf(L, n2v[(size_t)l], nfv[(size_t)l], th, LAMBDA_MIN + (double)l);
                });
                mats[i].coatTbar = std::move(tb);
                mats[i].coatTbarNT = NT;
            }
            Material coat = mats[i];          // inherit roughness / normal / pattern plumbing
            coat.type = MatType::Glossy;
            coat.reflect = constantSpectrum(1.0);
            coat.reflectTex = -1;
            coat.reflectPat = -1;
            coat.mixChildren.clear();
            coat.mixWeights.clear();
            coat.coatChild = -1;
            coat.coatTbar.clear();
            coat.coatTbarNT = 1;
            coat.coatParent = manual ? -1 : (int)i;
            coat.coatLobe = true;
            coat.routeBase = -1;              // a material of its own, not a routed copy
            coat.isLight = false;
            coat.reflectsNothing = false;
            mats[i].coatChild = (int)mats.size();
            mats.push_back(coat);
            // THE BODY needs a copy of its own, because being under a coat changes its albedo
            // (coatedAlbedo) and the same material may also be used bare elsewhere in the scene.
            // Copying is what keeps `material "paint"` meaning one thing on its own and another
            // under lacquer without the scene author having to author two.
            const double nCoat = mats[i].ior ? mats[i].ior(550.0) : 1.5;
            const double fdr = internalFresnelDiffuse(nCoat);
            // A2: fold the layer's depth and the cone geometry into two path lengths, so shading
            // pays two exps and no trigonometry. Zero unless the coat was given a depth.
            const double dep = mats[i].coatDepth;
            const double pIo = (dep > 0.0 && mats[i].coatAbsorb) ? dep * 2.0 * coatEscapeSecant(nCoat) : 0.0;
            const double pRt = (dep > 0.0 && mats[i].coatAbsorb) ? dep * 2.0 * coatTirSecant(nCoat) : 0.0;
            for (size_t k = 0; k < mats[i].mixChildren.size(); ++k) {
                const int cid = mats[i].mixChildren[k];
                if (cid < 0 || cid >= (int)mats.size()) continue;
                Material body = mats[(size_t)cid];
                body.routeBase = -1;          // a material of its own, not a routed copy
                if (body.coatFdr > 0.0) continue;          // already a body copy (idempotent)
                // `scatter none` (glTF's model): no internal bounce, so no exit series -- the
                // body keeps its authored albedo under the coat (coatedAlbedoAt returns it as is)
                body.coatFdr = (mats[i].coatScatter == 2) ? 0.0 : fdr;
                if (mats[i].coatScatter == 1) {
                    layered::Params LP; LP.eta = nCoat;
                    Lcg53 rg(0x9E3779B97F4A7C15ull + (unsigned long long)k * 1013904223ull);
                    if (body.type == MatType::Glossy) {
                        layered::GgxBody pb; pb.rough = body.roughness;
                        layered::escapeMomentsCosAvg(LP, pb, 8, body.coatMom, 131072, rg);
                    } else {
                        layered::LambertBody lb;
                        layered::escapeMomentsCosAvg(LP, lb, 8, body.coatMom, 131072, rg);
                    }
                    double sum = 0.0;
                    for (int q = 0; q < 8; ++q) sum += body.coatMom[q];
                    // condition on having entered: the entry Fresnel belongs to the resolver's
                    // selection probability, not to the albedo, exactly as for the analytic path
                    if (sum > 1e-9) { for (int q = 0; q < 8; ++q) body.coatMom[q] /= sum; body.coatMomN = 8; }
                }
                body.coatAbsorb = mats[i].coatAbsorb;
                body.coatPathIo = pIo;
                body.coatPathRt = pRt;
                // A fibre has no face for a coat to lie on (its lobes leave all round the strand),
                // so a `hair` layer keeps its own lobes bare: only the coin takes the coat there.
                body.coatStack = (body.type == MatType::Hair || manual) ? -1 : (int)i;
                mats[i].mixChildren[k] = (int)mats.size();
                mats.push_back(body);
            }
        }
    }

    void finalizeBowLuts() {
        bowLuts.clear();
        if (media.empty() || emitters.empty()) return;
        bool any = false;
        for (const auto& m : media) if (bowLutEligible(m)) { any = true; break; }
        if (!any) return;
        bowLuts.resize(emitters.size() * media.size());
        // Pre-tabulate each emitter's normalised SPD * CIE on the 1 nm grid once, so the
        // per-(emitter, medium) loop below is `kBins * nLam` phase lookups and nothing else.
        const int nLam = (int)(LAMBDA_MAX - LAMBDA_MIN) + 1;
        std::vector<double> lam((size_t)nLam);
        for (int i = 0; i < nLam; ++i) lam[(size_t)i] = LAMBDA_MIN + (double)i;
        for (size_t e = 0; e < emitters.size(); ++e) {
            const Emitter& em = emitters[e];
            std::vector<Vec3> wCie((size_t)nLam);
            double den = 0.0;
            for (int i = 0; i < nLam; ++i) {
                const double s = em.spdFn(lam[(size_t)i]);
                wCie[(size_t)i] = Vec3(cieX(lam[(size_t)i]), cieY(lam[(size_t)i]),
                                       cieZ(lam[(size_t)i])) * s;
                den += s;
            }
            if (!(den > 0.0)) continue;
            const double invDen = 1.0 / den;
            for (int i = 0; i < nLam; ++i) wCie[(size_t)i] = wCie[(size_t)i] * invDen;
            // cieMean.y is the normaliser that makes `cie * phaseLum` reproduce the integral;
            // an emitter with no luminous response has no bow to tabulate.
            const double yMean = em.cieMean.y;
            if (!(yMean > 0.0)) continue;
            for (size_t mi = 0; mi < media.size(); ++mi) {
                const Medium& md = media[mi];
                if (!bowLutEligible(md)) continue;
                BowLut& L = bowLuts[e * media.size() + mi];
                L.cie.assign((size_t)BowLut::kBins, Vec3{0, 0, 0});
                L.phaseLum.assign((size_t)BowLut::kBins, 0.0f);
                for (int b = 0; b < BowLut::kBins; ++b) {
                    const double c = -1.0 + 2.0 * (double)b / (double)(BowLut::kBins - 1);
                    Vec3 sum{0, 0, 0};
                    for (int i = 0; i < nLam; ++i) {
                        const double p = md.phaseValue(c, lam[(size_t)i]);
                        if (p > 0.0) sum += wCie[(size_t)i] * p;
                    }
                    const double pl = sum.y / yMean;
                    L.phaseLum[(size_t)b] = (float)pl;
                    // Factor the scalar back out so the gather's arithmetic chain is untouched:
                    // it multiplies `cie` by a `w` that already contains `phaseLum`.
                    L.cie[(size_t)b] = (pl > 0.0) ? sum * (1.0 / pl) : Vec3{0, 0, 0};
                }
            }
        }
    }

    // Estimate each emissive medium's mean emission and selection power. Called by
    // The world box outside which VdbGrid::sample of `g` is exactly 0 -- the positive voxels'
    // lattice box grown by one voxel, since the field is trilinear -- and the shortest world edge
    // of a voxel. False when no voxel is positive.
    // `idxLo` / `idxHi`, when given, receive the inclusive voxel index range of the positive voxels.
    static bool vdbPositiveBox(const VdbGrid& g, Vec3& lo, Vec3& hi, double& voxelMin,
                               int* idxLo = nullptr, int* idxHi = nullptr) {
        int i0 = g.nx, j0 = g.ny, k0 = g.nz, i1 = -1, j1 = -1, k1 = -1;
        for (int k = 0; k < g.nz; ++k)
            for (int j = 0; j < g.ny; ++j)
                for (int i = 0; i < g.nx; ++i) {
                    if (!(halfBitsToFloat(g.data[(size_t(k) * g.ny + j) * g.nx + i]) > 0.0f)) continue;
                    i0 = std::min(i0, i); i1 = std::max(i1, i);
                    j0 = std::min(j0, j); j1 = std::max(j1, j);
                    k0 = std::min(k0, k); k1 = std::max(k1, k);
                }
        if (i1 < 0) return false;
        if (idxLo) { idxLo[0] = i0; idxLo[1] = j0; idxLo[2] = k0; }
        if (idxHi) { idxHi[0] = i1; idxHi[1] = j1; idxHi[2] = k1; }
        // The lattice -> world map, the inverse of g.ainv (world = w0 + A (lattice + imin)).
        const double* m = g.ainv;
        const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                           m[2] * (m[3] * m[7] - m[4] * m[6]);
        if (!(std::fabs(det) > 0.0)) return false;
        const double A[9] = {(m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det,
                             (m[1] * m[5] - m[2] * m[4]) / det, (m[5] * m[6] - m[3] * m[8]) / det,
                             (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
                             (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det,
                             (m[0] * m[4] - m[1] * m[3]) / det};
        const double a[3] = {std::max(i0 - 1.0, -0.5), std::max(j0 - 1.0, -0.5), std::max(k0 - 1.0, -0.5)};
        const double b[3] = {std::min(i1 + 1.0, g.nx - 0.5), std::min(j1 + 1.0, g.ny - 0.5),
                             std::min(k1 + 1.0, g.nz - 0.5)};
        lo = Vec3(1e300, 1e300, 1e300); hi = Vec3(-1e300, -1e300, -1e300);
        for (int c = 0; c < 8; ++c) {
            const double l[3] = {((c & 1) ? b[0] : a[0]) + g.imin.x, ((c & 2) ? b[1] : a[1]) + g.imin.y,
                                 ((c & 4) ? b[2] : a[2]) + g.imin.z};
            const Vec3 w(g.w0.x + A[0] * l[0] + A[1] * l[1] + A[2] * l[2],
                         g.w0.y + A[3] * l[0] + A[4] * l[1] + A[5] * l[2],
                         g.w0.z + A[6] * l[0] + A[7] * l[1] + A[8] * l[2]);
            lo = Vec3(std::min(lo.x, w.x), std::min(lo.y, w.y), std::min(lo.z, w.z));
            hi = Vec3(std::max(hi.x, w.x), std::max(hi.y, w.y), std::max(hi.z, w.z));
        }
        voxelMin = 1e300;
        for (int col = 0; col < 3; ++col)
            voxelMin = std::min(voxelMin, std::sqrt(A[col] * A[col] + A[3 + col] * A[3 + col] +
                                                    A[6 + col] * A[6 + col]));
        return true;
    }

    // A fire medium's emission integrated over the band, as a function of temperature (it is a
    // function of temperature alone): tabulated once at 129 temperatures up to emitKelvin, linear
    // between them.
    struct BandPower {
        static constexpr int NT = 128;
        double emitKelvin = 0.0;
        double tab[NT + 1] = {};
        explicit BandPower(const Medium& m) : emitKelvin(m.emitKelvin) {
            for (int t = 0; t <= NT; ++t) {
                const double kelvin = m.emitKelvin * t / NT;
                double s = 0.0;
                for (double lam = LAMBDA_MIN + 2.5; lam < LAMBDA_MAX; lam += 5.0)
                    s += m.emissionAtKelvin(kelvin, lam) * 5.0;
                tab[t] = s;
            }
        }
        double operator()(double kelvin) const {
            if (!(kelvin > 0.0) || !(emitKelvin > 0.0)) return 0.0;
            const double f = std::min(kelvin / emitKelvin, 1.0) * NT;
            const int t = std::min((int)f, NT - 1);
            return tab[t] + (tab[t + 1] - tab[t]) * (f - t);
        }
    };

    // The band-averaged emission of a fire medium, averaged over its grid's voxels in the index
    // range [idxLo - 1, idxHi + 1] the positive box covers (vdbPositiveBox) -- the deterministic
    // stand-in for finalizeEmissiveVolumes' random estimate when a hot core too small for its
    // points leaves that at 0. A voxel's temperature is its value scaled as temperatureAt scales
    // it (the grid's trilinear lookup reads exactly that at a voxel centre).
    static double meanKeByVoxels(const Medium& m, const int idxLo[3], const int idxHi[3]) {
        const VdbGrid& g = *m.temperature;
        const BandPower power(m);
        const double peak = (m.tempPeak > 0.0) ? m.tempPeak : 1.0;
        const int n[3] = {g.nx, g.ny, g.nz};
        int a[3], z[3];
        for (int c = 0; c < 3; ++c) { a[c] = std::max(idxLo[c] - 1, 0); z[c] = std::min(idxHi[c] + 1, n[c] - 1); }
        double sum = 0.0;
        long long cnt = 0;
        for (int k = a[2]; k <= z[2]; ++k)
            for (int j = a[1]; j <= z[1]; ++j)
                for (int i = a[0]; i <= z[0]; ++i) {
                    const double raw = halfBitsToFloat(g.data[((size_t)k * g.ny + j) * g.nx + i]);
                    sum += power(m.emitKelvin * (raw > 0.0 ? raw : 0.0) / peak);
                    ++cnt;
                }
        return cnt ? sum / (double)cnt / (LAMBDA_MAX - LAMBDA_MIN) : 0.0;
    }

    // The coarse emission grid of a fire (EmissiveVolume::cellW): cells about two voxels wide (at
    // most 16 a side), each weighted by the mean, over a 3x3x3 lattice of points in it, of the
    // emission integrated over the band (BandPower).
    static void buildFireCells(const Medium& m, EmissiveVolume& ev) {
        const BandPower power(m);
        const Vec3 ext = ev.bmax - ev.bmin;
        const double cellTarget = (ev.voxel > 0.0) ? 2.0 * ev.voxel : 1e300;
        for (int a = 0; a < 3; ++a)
            ev.gres[a] = std::clamp((int)std::ceil((&ext.x)[a] / cellTarget), 1, 16);
        const int n = ev.gres[0] * ev.gres[1] * ev.gres[2];
        ev.cellW.assign((size_t)n, 0.0);
        ev.cellCdf.assign((size_t)n, 0.0);
        double acc = 0.0;
        for (int k = 0; k < ev.gres[2]; ++k)
            for (int j = 0; j < ev.gres[1]; ++j)
                for (int i = 0; i < ev.gres[0]; ++i) {
                    double w = 0.0;
                    for (int c = 0; c < 27; ++c) {
                        const Vec3 p(ev.bmin.x + ext.x * (i + (c % 3 + 0.5) / 3.0) / ev.gres[0],
                                     ev.bmin.y + ext.y * (j + (c / 3 % 3 + 0.5) / 3.0) / ev.gres[1],
                                     ev.bmin.z + ext.z * (k + (c / 9 + 0.5) / 3.0) / ev.gres[2]);
                        w += power(m.temperatureAt(p));
                    }
                    const size_t ci = ((size_t)k * ev.gres[1] + j) * ev.gres[0] + i;
                    ev.cellW[ci] = w / 27.0;
                    acc += ev.cellW[ci];
                    ev.cellCdf[ci] = acc;
                }
        if (acc > 0.0) {
            ev.cellSum = acc;
            for (double& c : ev.cellCdf) c /= acc;
        } else {
            // Every lattice point missed the hot voxels (a thin flame between them): one cell
            // over the whole box, drawn uniformly. The grid is never empty, so cellPoint,
            // cellPdf and their callers need no case for it.
            ev.gres[0] = ev.gres[1] = ev.gres[2] = 1;
            ev.cellW.assign(1, 1.0);
            ev.cellCdf.assign(1, 1.0);
            ev.cellSum = 1.0;
        }
        for (int a = 0; a < 3; ++a) {
            ev.cellSize[a] = (&ext.x)[a] / ev.gres[a];
            ev.invCell[a] = ev.gres[a] / (&ext.x)[a];
        }
        ev.pointNorm = 1.0 / (ev.cellSum * (ev.cellSize[0] * ev.cellSize[1] * ev.cellSize[2]));
    }

    // build() after finalizeEmitters(). Cheap Monte-Carlo over the emitting box × band.
    void finalizeEmissiveVolumes() {
        emissiveVolumes.clear();
        totalEmissionPower = 0.0;
        const double lamMin = LAMBDA_MIN, lamMax = LAMBDA_MAX, dLam = lamMax - lamMin;
        for (size_t mi = 0; mi < media.size(); ++mi) {
            Medium& m = media[mi];
            if (!m.emissive() || !m.temperature) continue;
            const VdbGrid& g = *m.temperature;
            // A medium whose grid emits nothing in the band (emission_scale 0, emission_kelvin 0,
            // no voxel above 0) stops claiming to be a fire: its temperature goes, so emissive()
            // -- which every mode's refusal and the device gates read -- agrees with the fires
            // registered here, and it renders as the smoke it is made of.
            auto cold = [&](const char* why) {
                std::fprintf(stderr, "[fire] medium %zu has a temperature grid but emits nothing "
                                     "(%s); rendering it as smoke\n", mi, why);
                m.temperature.reset();
            };
            // The box the fire can emit in: outside it the temperature, and so the emission, is
            // exactly 0. Births, the mean below, and mode R's light sampling all use it, so none
            // spends its samples on the grid's cold margins.
            Vec3 lo, hi;
            double voxel = 0.0;
            int idxLo[3], idxHi[3];
            if (!vdbPositiveBox(g, lo, hi, voxel, idxLo, idxHi)) { cold("no voxel above 0"); continue; }
            double V = (hi.x-lo.x) * (hi.y-lo.y) * (hi.z-lo.z);
            if (V <= 0.0) { cold("its hot voxels span no volume"); continue; }
            // Stratified-ish MC of emissionAt over the AABB × spectral band.
            Pcg32 rng(0x1234abcdu ^ (uint32_t)mi, 0x9e3779b9u);
            const int NS = 20000;
            double sum = 0.0;
            for (int s = 0; s < NS; ++s) {
                Vec3 p{ lo.x + (hi.x-lo.x)*rng.uniform(),
                        lo.y + (hi.y-lo.y)*rng.uniform(),
                        lo.z + (hi.z-lo.z)*rng.uniform() };
                double lam = lamMin + dLam * rng.uniform();
                sum += m.emissionAt(p, lam);
            }
            double meanKe = sum / NS;
            // A hot core too small for the random points: every voxel instead.
            if (!(meanKe > 0.0)) meanKe = meanKeByVoxels(m, idxLo, idxHi);
            if (!(meanKe > 0.0)) { cold("zero emission at every voxel -- emission_scale or emission_kelvin 0?"); continue; }
            EmissiveVolume ev;
            ev.mediumIndex = (int)mi;
            ev.bmin = lo; ev.bmax = hi;
            ev.voxel = voxel;
            ev.meanKe = meanKe;
            ev.power = 4.0 * PI * V * meanKe * dLam;
            // Build the λ importance sampler from a representative blackbody at the
            // medium's peak temperature. Sampling λ ~ Planck(emitKelvin) makes the
            // per-photon β nearly constant across the band (collapses colour speckle).
            ev.planck = blackbody(m.emitKelvin);
            ev.lamSampler.build(ev.planck, 1.0);
            buildFireCells(m, ev);
            totalEmissionPower += ev.power;
            emissiveVolumes.push_back(ev);
        }
        finalizeCameraSpectrum();
    }

    // Environment lighting. envIndex is the index into `emitters` of the single Env
    // emitter (or -1 if none). The scene bounding sphere (sceneCenter, sceneRadius,
    // from the BVH root) sizes forward env photon emission. `envMap` is non-null for
    // an image-based (lat-long) environment and null for a constant one; when present
    // it supplies the direction-dependent radiance/background/sampler. envXYZ is the
    // directly-viewed background colour for the CONSTANT case = integral of
    // L_env(lambda)*CIE(lambda) dlambda (the image case uses envMap->xyz(dir)).
    int envIndex = -1;
    Vec3 sceneCenter{0, 0, 0};
    double sceneRadius = 0.0;
    // The same box the sphere is the circumsphere of (lo > hi until build()). Kept since
    // 0.368.0 for the raster preview's box-projected reflections (raster::deriveLight).
    Vec3 sceneBoxLo{1, 1, 1}, sceneBoxHi{-1, -1, -1};
    // The bounding sphere of everything a path at a time of its own may meet: the scene's
    // widened by every moving primitive's whole motion (build()). Equal to sceneCenter /
    // sceneRadius in a scene where nothing moves.
    Vec3 sweptCenter{0, 0, 0};
    double sweptRadius = 0.0;
    // The radius of the sphere about sceneCenter that holds the swept one: what the sky's and the
    // suns' entry discs reach to for a path with a time (lightRadius).
    double sweptReach = 0.0;
    // Points an unbounded density field's far sphere must hold besides what build() bounds itself: every
    // authored camera's eye and motion keys, which the loader sets before build() (Medium::farR), and a
    // camera added after it (coverFar). Every one, rendered this run or not, so a frame's field is the
    // same whichever frames share its run -- and an exposure lock's meter or mode J's probe cameras,
    // which render through others, are held too.
    std::vector<Vec3> farCover;
    // Widen the far spheres to hold p, a camera added after build() (before the media reach the device).
    void coverFar(const Vec3& p) {
        farCover.push_back(p);
        for (Medium& md : media)
            if (md.farR > 0.0) md.farR = std::max(md.farR, length(p - md.farC));
    }
    // The scene's length scale for its self-intersection distances: min(1, S), S the farthest
    // coordinate of the swept bounding sphere (build()). A hit's error is a few ulps of its
    // primitive's coordinates, all under S, so a scene smaller than unit size can take
    // proportionally smaller distances -- and must, or a 1e-6 offset is real geometry in it: a
    // 12 um strand's twelfth (CPU-MINIATURE-SCALE). `eps` is the host's self-intersection distance,
    // 1e-6 at unit size: every ray's offset off its surface and its tmin, a connection's far-end
    // shortening (2 eps), a strand's near-side skip. The device scales its own floors by the same
    // lenScale (render_cuda.cu's c_lenScale).
    double lenScale = 1.0;
    double eps = 1e-6;
    // Whether any enabled medium bends rays (Medium::bends), for crossesGrin's early out.
    bool bendsAny = false;
    // Each medium's Medium::iorUniform, and bendsAny from them: at every build, and again where a
    // medium's index changes after one (`-on-unsupported strip`). The time does not change them: a
    // program of `t` alone is one value everywhere at any time.
    void refreshMediaFlags() {
        bendsAny = false;
        for (Medium& md : media) {
            md.iorUniform = patternIsUniform(md.ior);
            bendsAny = bendsAny || (md.enabled && md.bends());
        }
    }
    // A trace's tmin as a sentinel the trace resolves to `eps` (closestHit, occluded,
    // shadowTransmittance, occludedTo, occludedSkipHair, closestHitLinear default to it) -- or,
    // for a trace given a Ray, to the ray's own (Ray::tmin) where it has one.
    static constexpr double kTminEps = -1.0;
    double tminOr(double tmin) const { return tmin < 0.0 ? eps : tmin; }
    double tminOr(double tmin, const Ray& r) const { return tmin >= 0.0 ? tmin : r.tmin >= 0.0 ? r.tmin : eps; }
    // The self-intersection distance of a ray leaving hit h, for its origin's offset, its tmin
    // and a connection's shortening at that end: `eps`, but no more than a thousandth of the
    // feature the hit lies on (Hit::size) -- 1e-6 is a twelfth of a strand 12 um thick, which a
    // scene of unit size around it would otherwise step through (CPU-SMALL-IN-BIG) -- and no less
    // than 512 ulps of the coordinates the hit was computed from (its primitive's reach, or its
    // own distance), the rounding the offset is there to clear. Never more than `eps`: a scene
    // whose features are all a thousandth of its size or more takes `eps` everywhere.
    double hitEps(const Hit& h) const {
        return featureEps(h.size, std::max(h.pscale, std::max(std::fabs(h.p.x), std::max(std::fabs(h.p.y), std::fabs(h.p.z)))));
    }
    // hitEps for a feature of `size` (0 or less: unknown, so `eps`) whose coordinates reach `reach`.
    double featureEps(double size, double reach) const {
        if (!(size > 0.0)) return eps;
        return std::min(eps, std::max(1e-3 * size, reach * 0x1p-43));
    }
    // Per global primitive (tris, spheres, isosurfaces, curve segments, instances, in that order):
    // the smallest feature whose box overlaps its own, of those small enough for their hitEps to
    // fall below eps (a thousandth of their size under it); FLT_MAX where none does, and empty in a
    // scene with none (buildPrimNear). closestHit lowers a hit's Hit::size to its primitive's, so a
    // ray leaving a surface does not step over a smaller feature touching it: a strand rooted in the
    // skin it leaves, whose own size says nothing of the strands (CPU-SMALL-IN-BIG).
    std::vector<float> primNear;
    // Whether the current path has a time in a moving scene, and so may meet a mover outside the
    // instant's bounding sphere.
    bool sweptQuery() const { return g_motionU >= 0.0 && hasMotion(); }
    // The radius of the sphere about sceneCenter the sky's and the suns' light enters the scene
    // through, for the current path: the scene's own, or for a path with a time in a moving scene
    // one that holds the movers' sweep -- so a mover outside the instant's sphere is still lit.
    // A quantity sized by the scene's sphere (an entry disc, a phase-space weight) scales by
    // lightScale().
    double lightRadius() const { return sweptQuery() ? sweptReach : sceneRadius; }
    double lightScale() const {
        return (sweptQuery() && sceneRadius > 0.0) ? sweptReach / sceneRadius : 1.0;
    }
    // How far a ray from p must go to leave everything it could hit: to the scene's bounding
    // sphere, or -- for a path with a time (g_motionU), which may meet a mover outside it --
    // the swept one. The far end of shadow rays to the sun and the sky.
    double exitDistance(const Vec3& p) const {
        if (sweptQuery()) return length(sweptCenter - p) + sweptRadius;
        return mediaExitDistance(p);
    }
    // MODE J'S BEAM DOMAIN (J-BEAM-FARLIMIT). A beam in an unbounded medium needs an end -- an
    // escaping light subpath's would otherwise be 1e30 long -- and wherever it ends, the merges
    // past the end do not exist. The MIS weights must know that, or they give a merge that cannot
    // happen its share of every path through that haze, and the image is dark there by that share.
    // So the end is a region, not a length: a sphere about sceneCenter, kJBeamDomainScale times
    // sceneRadius, widened where movers stray further to sweptReach (the radius that holds
    // everything a path at any time may meet). Mode J clips an unbounded medium's beams to it
    // (Renderer::emitBeams, `jDomain`), and its weights count a beam merge in an unbounded medium
    // only inside it (jBeamMerges; device twin dJBeamMerges). One fixed region, the same at every
    // time and on both sides of the merge, so outside it the connections render the haze, as mode
    // D does, and its size moves the noise and the cost -- the expectation only within a merge
    // radius of its surface, where a merge at a point inside may need a beam clipped outside: the
    // kernel's own O(r) blur, which the radius's shrink removes with the rest. A region because
    // the weights see points, not beams: a limit on each beam's length ends beams wherever its
    // origin and heading put the end, and no point-wise weight can follow that.
    // FTRACE_JBEAMDOMAIN=<scale> overrides the scale.
    static constexpr double kJBeamDomainScale = 8.0;
    double jBeamDomainR2 = 0.0;   // the domain's radius, squared (build())
    // Can a mode J beam merge happen at p, a scattering point in medium `md`? Everywhere in a
    // bounded medium, whose beams are never clipped; in an unbounded one, inside the domain.
    bool jBeamMerges(const Medium& md, const Vec3& p) const {
        if (md.bounded) return true;
        const Vec3 q = p - sceneCenter;
        return dot(q, q) <= jBeamDomainR2;
    }
    // Clip [ta, tb] of the ray o + t d (d unit) to the domain; false if nothing is left.
    bool jBeamDomainClip(const Vec3& o, const Vec3& d, double& ta, double& tb) const {
        double t0, t1;
        if (!sphereChord(o - sceneCenter, d, jBeamDomainR2, t0, t1)) return false;
        ta = std::max(ta, t0);
        tb = std::min(tb, t1);
        return tb > ta;
    }
    // Where a sky or sun photon starting at `origin` on its entry disc, travelling `dir`, starts
    // meeting media; false to drop it. With a time in a moving scene that disc is the swept one
    // (lightRadius()), wider than the instant's and further out, and the haze the still scene's
    // photons never reach is not the scene's (see mediaExitDistance). A photon entering through
    // the instant's disc is carried to that disc's plane, sceneRadius upstream of the centre,
    // where a still scene's photon starts. One entering outside it is there only for movers that
    // stray out of the instant's sphere: it crosses no haze before the first thing it meets, and
    // is dropped when it meets nothing -- unless `mayDrop` is false (a BDPT subpath, which MIS
    // weighs as a strategy and so may not vanish), when it is left as it is. Either stops just
    // short of something in its way. Everywhere else `origin` is left as it is.
    bool skyEntryPastHaze(Vec3& origin, const Vec3& dir, bool mayDrop = true) const {
        if (media.empty() || !sweptQuery() || !(sweptReach > sceneRadius)) return true;
        const Vec3 off = origin - sceneCenter;
        const double along = dot(off, dir);
        const Vec3 lat = off - dir * along;
        const bool outside = dot(lat, lat) > sceneRadius * sceneRadius;
        const double toPlane = -along - sceneRadius;
        if (outside && !mayDrop) return true;
        if (!outside && !(toPlane > 0.0)) return true;
        if (!outside && !occludedGeometry(origin, dir, toPlane, 0.0)) {   // the usual case: nothing upstream
            origin = origin + dir * toPlane;
            return true;
        }
        const Hit h = closestHit(Ray{origin, dir}, 0.0);
        const double back = 1e-3 * sceneRadius;   // haze that short a way is none to speak of
        if (outside && !h.valid) return false;
        const double t = (h.valid && (outside || h.t < toPlane)) ? std::max(0.0, h.t - back) : toPlane;
        origin = origin + dir * t;
        return true;
    }
    // The far end of a medium's transmittance along a ray to the sun or the sky: the scene's own
    // bounding sphere at every time, since no medium moves -- integrating an unbounded haze out
    // to a mover's sweep would dim the whole frame the moment a shutter opens.
    double mediaExitDistance(const Vec3& p) const { return length(sceneCenter - p) + sceneRadius; }
    // Whether any medium is unbounded and attenuates: the media sunLegFactor (beamgather.h) counts.
    bool unboundedHaze() const {
        for (const Medium& m : media)
            if (!m.bounded && m.attenuates()) return true;
        return false;
    }

    Vec3 envXYZ{0, 0, 0};
    std::shared_ptr<EnvMap> envMap;   // image-based env (null => constant env)
    // Number of EmitterShape::Sun emitters, recounted by finalizeEmitters(). Every
    // sun-aware hot path (ray miss, background pass) tests this first so a scene
    // without a sun pays one integer compare.
    int sunCount = 0;
    // Does ANY material carry `hideCamera`? Recounted by finalizeEmitters() (and set
    // directly by the loader the moment the flag is authored, so it can never be missed
    // by a scene path that skips finalisation). Exists purely so the overwhelmingly
    // common scene — no hidden material anywhere — pays one bool test per camera ray
    // instead of a per-primitive material lookup inside the BVH leaf.
    bool camHiddenAny = false;
    // Whether a material passes light straight through it, unbent, with a factor (a `filter` gel, a
    // `halfmirror`): a camera leg that meets one is not blocked (camLegThrough). Counted with
    // camHiddenAny, so a scene without one pays one bool test per blocked leg.
    bool passThroughAny = false;
    // Whether a mix or layered material passes light straight on (Material::straight): mode P's blurred
    // split then draws the sky seen through one on its forward side (main.cpp addBlurredSkyRows).
    bool compoundStraightAny = false;
    // Whether a material is of a specular type (isSpecularType, BackwardRenderer::specularFirstSurface's
    // test): with a region that bends rays (bendsAny), what can mark a pixel of mode P's still composite
    // the backward layer's (main.cpp prepareSky).
    bool specularAny = false;
    // Per instanced mesh asset (blasList): whether a triangle of it passes light straight on, so a
    // placement of it may (instancePassesStraight). Rebuilt with passThroughAny.
    std::vector<char> blasPassThrough;
    bool instancePassesStraight(const MeshInstance& inst) const {
        if (inst.matOverride >= 0) return passesStraight(mats[(size_t)inst.matOverride]);
        return inst.blasId >= 0 && (size_t)inst.blasId < blasPassThrough.size() &&
               blasPassThrough[(size_t)inst.blasId] != 0;
    }
    // Whether a surface shows such a material -- a triangle, sphere, isosurface or curve in one, or a placement
    // that may (instancePassesStraight) -- where passThroughAny counts one declared and placed nowhere too: what
    // gates the camera legs' walk through them (camLegThrough, mirrorSeenThrough; the GPU's DScene::passThroughAny).
    // Rebuilt with passThroughAny.
    bool placesStraightAny = false;
    // The materials that glow with no emitter to sample them (isLight, and matHasEmitter finds
    // none): by material, the XYZ of the emission, sum over the 1 nm grid of CIE x emit -- the
    // directly viewed colour, as envXYZ is the sky's -- and {0, 0, 0} for every other material.
    // Such a glow lights nothing and is seen only through specular surfaces (isSpecularType); the
    // forward modes, which see by their emitters' photons, add what the camera sees of it
    // directly in their sky pass (main.cpp prepareSky). Empty when no material is one, which is
    // that pass's fast path (glowAny false). Filled by finalizeEmitters.
    std::vector<Vec3> glowXYZ;
    bool glowAny = false;
    // A mix or layered material one of whose children is such a glow: what a camera ray sees of it
    // is a draw (its child, its coat's coin), not a fixed colour (main.cpp prepareSky).
    bool glowCompound = false;
    bool isGlow(int matId) const {
        return matId >= 0 && matId < (int)glowXYZ.size() && mats[(size_t)matId].isLight &&
               !matHasEmitter(matId);
    }

    // Environment radiance from direction `d` at wavelength lambda (0 if no env).
    // Constant env ignores `d`; an image env samples the lat-long map.
    double envRadiance(const Vec3& d, double lambda) const {
        if (envIndex < 0) return 0.0;
        return envMap ? envMap->radiance(d, lambda) : emitters[envIndex].spdFn(lambda);
    }
    // The environment as SEEN -- by a camera ray, or a delta chain from one (mirror, clear
    // glass), that escapes: the map's bilinear lookup (EnvMap::radianceSeen, 0.370.0), so a
    // texel wider than a pixel is not a flat block. Only on the weight-1 branch of a miss;
    // anything that LIGHTS a surface keeps envRadiance above, whose nearest texel matches the
    // sampler. A constant env is the same either way.
    double envRadianceSeen(const Vec3& d, double lambda) const {
        if (envIndex < 0) return 0.0;
        return envMap ? envMap->radianceSeen(d, lambda) : emitters[envIndex].spdFn(lambda);
    }
    // Directly-viewed background XYZ in direction `d` (integral of CIE*L dlambda). Its only
    // callers are the forward modes' camera-ray background pass and mode P's sky pixels, both
    // pure viewing, so it is the bilinear lookup (0.370.0).
    Vec3 envXYZForDir(const Vec3& d) const {
        if (envIndex < 0) return Vec3{0, 0, 0};
        return envMap ? envMap->xyzSeen(d) : envXYZ;
    }
    // Radiance of every distant sun whose disc contains direction `d` (0 when the ray
    // escapes into empty sky). Added ONLY on a camera / specular arrival: at a diffuse
    // or volume vertex the sun is covered by NEE (emitterGeom / neeVolume) and the
    // continuation ray must not count it a second time — the same single-estimator split
    // the Spot light already uses, which is why no MIS weight appears anywhere for a sun.
    // (MIS'ing the two would be a pure variance win over a 6.8e-5 sr target, not a
    // correctness fix; logged as a follow-up rather than done here.)
    double sunRadiance(const Vec3& d, double lambda) const {
        if (sunCount == 0) return 0.0;
        double L = 0.0;
        for (const auto& e : emitters)
            if (e.shape == EmitterShape::Sun && e.inCone(d)) L += e.spdFn(lambda);
        return L;
    }
    // Directly-viewed sun XYZ in direction `d`, for the forward tracers' background
    // pass (which composites colour, not per-wavelength radiance).
    Vec3 sunXYZForDir(const Vec3& d) const {
        Vec3 s{0, 0, 0};
        if (sunCount == 0) return s;
        for (const auto& e : emitters)
            if (e.shape == EmitterShape::Sun && e.inCone(d)) s += e.viewXYZ;
        return s;
    }
    // Reciprocal of the sampled-wavelength pdf-weighted mean env radiance shape used
    // by the forward emission reweight (== the env emitter's spdFn).
    double envAvgSpd(double lambda) const {
        return (envIndex >= 0) ? emitters[envIndex].spdFn(lambda) : 0.0;
    }

    // Register one area (or collimated) light. Terse helper for the C++ builders
    // and the FTSL loader; call finalizeEmitters() (via build()) afterwards.
    void addAreaLight(const Vec3& o, const Vec3& U, const Vec3& V, const Vec3& n,
                      double area, const Spectrum& spd, double stepNm,
                      bool collimated = false, const Vec3& beamDir = {1, 0, 0},
                      int matId = -1) {
        Emitter e;
        e.origin = o; e.u = U; e.v = V; e.normal = n; e.area = area;
        e.collimated = collimated; e.beamDir = beamDir; e.matId = matId;
        // The patch's own orientation, and whether the authored normal left its plane. Computed
        // here rather than at the reader so the hot path is a bool test, and so every caller --
        // the FTSL loader and the built-in scenes alike -- gets it.
        {
            const Vec3 cx = cross(U, V);
            const double lc = length(cx);
            if (lc > 0.0 && length(n) > 0.0) {
                e.nGeom = (dot(n, cx) >= 0.0 ? cx : cx * -1.0) / lc;   // the emitting side
                // A collimated light's `n` is its beam, a single direction: no lobe to aim.
                const double c = collimated ? 1.0 : Emitter::leanCos(n, U, V);
                e.normalTilted = Emitter::leans(c);
                e.aimNorm = Emitter::aimNormFor(c);
            }
        }
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // The back face of a two-sided surface's front-face light `e` (Material::emitsBack): the same
    // surface emitting from its other side, a quad's normal or a mesh's triangle normals turned.
    static Emitter backFaceOf(const Emitter& e) {
        Emitter b = e;
        b.backFace = true;
        b.normal = e.normal * -1.0;
        b.nGeom = e.nGeom * -1.0;
        for (EmitTri& t : b.meshTris) t.nrm = t.nrm * -1.0;
        return b;
    }

    // The back face of the light just added (backFaceOf), after it: a two-sided surface's pair.
    void addBackFace() { emitters.push_back(backFaceOf(emitters.back())); }

    // Register a spherical area light: a glowing ball of radius r at center c.
    // area = 4*PI*r^2 feeds the same power law (power = emitIntegral*area*PI) and
    // the same 1/area point-sampling pdf as a quad. u/v/normal are unused.
    void addSphereLight(const Vec3& c, double r, const Spectrum& spd, double stepNm,
                        int matId = -1) {
        Emitter e;
        e.origin = c; e.radius = r; e.area = 4.0 * PI * r * r;
        e.shape = EmitterShape::Sphere; e.matId = matId;
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // Register a cylindrical area light: a glowing tube (fluorescent lamp) whose
    // LATERAL surface emits. `base` is the center of one end cap and `axis` points
    // to the other (|axis| = the tube length); `r` is the radius. area = 2*PI*r*|axis|
    // feeds the same power law (power = emitIntegral*area*PI) and the same 1/area
    // uniform-surface pdf as a quad. With `caps` the two end discs also emit (a closed
    // capsule): area += 2*PI*r^2, and samplePoint draws all three regions uniformly.
    // The default (caps=false) omits the caps from both the sampling area and the
    // emissive geometry the loader tessellates (a real fluorescent tube's ends are
    // non-emissive metal end-caps).
    void addCylinderLight(const Vec3& base, const Vec3& axis, double r,
                          const Spectrum& spd, double stepNm, int matId = -1,
                          bool caps = false) {
        Emitter e;
        double len = length(axis);
        Vec3 a = (len > 0.0) ? axis / len : Vec3{0, 1, 0};
        Vec3 t, b; onb(a, t, b);                 // orthonormal radial basis
        e.origin = base; e.v = axis; e.u = t; e.normal = b; e.radius = r;
        e.area = 2.0 * PI * r * len + (caps ? 2.0 * PI * r * r : 0.0);
        e.caps = caps;
        e.shape = EmitterShape::Cylinder; e.matId = matId;
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // Register a mesh area light over the triangles Scene::tris[triStart, triStart+
    // triCount): the whole emissive triangle soup acts as one area light with a shared
    // SPD. Builds a cumulative-area CDF from the triangles (skipping any degenerate
    // zero-area ones) so samplePoint draws uniformly over the total surface; area = sum
    // of triangle areas feeds the same power law (power = emitIntegral*area*PI) and the
    // same 1/area point-sampling pdf as a quad. Call after the triangles are appended
    // to Scene::tris. If every triangle is degenerate, registers nothing.
    void addMeshLight(size_t triStart, size_t triCount, const Spectrum& spd,
                      double stepNm, int matId = -1) {
        std::vector<MeshLightTri> list;
        size_t end = triStart + triCount;
        if (end > tris.size()) end = tris.size();
        for (size_t i = triStart; i < end; ++i) list.push_back({&tris[i], (int)i});
        addMeshLightOf(list, spd, stepNm, matId);
    }
    // One triangle of a mesh light: a world-space triangle, its index in Scene::tris or -1 for one
    // that is no scene triangle (an instanced asset's, placed in the world, which cannot deform),
    // and the reach a hit on it reports (Hit::pscale; below 0: its corners', as a scene
    // triangle's), which a sampled point's pattern is read with.
    struct MeshLightTri { const Tri* t; int src; double reach = -1.0; };
    // addMeshLight over any triangles. Registers nothing if every triangle is degenerate.
    void addMeshLightOf(const std::vector<MeshLightTri>& list, const Spectrum& spd,
                        double stepNm, int matId = -1) {
        Emitter e;
        e.shape = EmitterShape::Mesh; e.matId = matId;
        double total = 0.0;
        for (const MeshLightTri& mt : list) {
            const Tri& t = *mt.t;
            const int src = mt.src;
            Vec3 e1 = t.v1 - t.v0, e2 = t.v2 - t.v0;
            Vec3 nc = cross(e1, e2);
            double a = 0.5 * length(nc);
            // A triangle with no area at the instant: skipped, unless it deforms, when its keys
            // give it area at other times -- then chosen by its mean area over them
            // (deformSelectArea2), which its samples' area growth is measured against.
            const bool flat = !(a > 0.0);
            if (flat && src >= 0 && t.vkeys >= 0) a = 0.5 * deformSelectArea2(t);
            if (a <= 0.0) continue;               // skip degenerate triangles
            total += a;
            EmitTri et;
            et.v0 = t.v0; et.e1 = e1; et.e2 = e2;
            // The face normal turned to the vertex normals' side, as intersectTri turns a hit's
            // ng: one-sided emission is judged against it here (NEE, emission from a sample)
            // and against h.ng on a hit, so the two must agree on which side emits -- for a
            // mesh wound against its normals, the winding alone does not. (A flat one's is its
            // corner normals', a sample at the instant emitting nothing.)
            et.nrm = faceNormalToward(t.v0, t.v1, t.v2, t.n0 + t.n1 + t.n2);
            if (flat) {
                const Vec3 ns = t.n0 + t.n1 + t.n2;
                et.nrm = dot(ns, ns) > 0.0 ? normalize(ns) : Vec3{0, 1, 0};
            }
            et.reach = (mt.reach >= 0.0) ? mt.reach : triReach(t.v0, t.v1, t.v2);
            et.cumArea = total;
            // Carry the source triangle's UVs as uv0 + edges, so a sampled point can
            // report the same (u,v) the ray-hit path interpolates — required for an
            // emission pattern to agree across NEE and emission-on-hit.
            et.uv0 = t.uv0; et.uvE1 = t.uv1 - t.uv0; et.uvE2 = t.uv2 - t.uv0;
            et.tri = src;
            e.deforms = e.deforms || (src >= 0 && t.vkeys >= 0);
            e.meshTris.push_back(et);
        }
        if (e.meshTris.empty() || total <= 0.0) return; // nothing emissive
        e.area = total;
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // The emitter of the surface a hit `h` lies on, when it shades with material `matId` -- its own,
    // h.matId, or the part a mix or layered stack resolved it to: its primitive's (Hit::emitter),
    // where matId is the surface's own and the emitter is of matId's original (Material::routeBase),
    // else null. Every emitter's surfaces are tagged: registerGlows', and finalizeEmitters the rest
    // (tagLightSurfaces).
    const Emitter* emitterForHit(const Hit& h, int matId) const {
        // An emitter's surface is a light's material, always: a hit on any other is none, whatever
        // its record holds.
        if (matId < 0 || matId >= (int)mats.size() || !mats[(size_t)matId].isLight) return nullptr;
        if (matId == h.matId && h.emitter >= 0 && h.emitter < (int)emitters.size() &&
            emitters[(size_t)h.emitter].matId == matBase(matId))
            return &emitters[(size_t)h.emitter];
        return nullptr;
    }
    int emitterIndexForHit(const Hit& h, int matId) const {
        const Emitter* e = emitterForHit(h, matId);
        return e ? (int)(e - emitters.data()) : -1;
    }
    // Whether any emitter is registered under a material (or its original): its surfaces light the
    // scene, so it is no glow (isGlow).
    bool matHasEmitter(int matId) const {
        if (matId < 0) return false;
        const int id = matBase(matId);
        if (id >= 0 && id < (int)emitterOfMat.size()) return emitterOfMat[(size_t)id] != -1;
        for (const auto& e : emitters) if (e.matId == id) return true;
        return false;
    }
    // By material: the one emitter registered under it, kEmitterByPrim where there are several, -1
    // where there is none -- what matHasEmitter reads and tagLightSurfaces tags by. Filled by
    // finalizeEmitters; a material added after it (past the table's end) is looked up by a scan.
    static constexpr int kEmitterByPrim = -2;
    std::vector<int> emitterOfMat;
    // Tag the surfaces of each material with a single emitter that registerGlows did not (a light
    // block's own surface, a built-in scene's light) with it, so every emitter's surface knows its
    // light; and say so if a surface of a material several emitters share has none (nothing could
    // sample it there: registerGlows tags each it registers).
    void tagLightSurfaces() {
        const auto single = [&](int m) {
            const int b = matBase(m);
            return (b >= 0 && b < (int)emitterOfMat.size()) ? emitterOfMat[(size_t)b] : -1;
        };
        long long untagged = 0;
        const auto tag = [&](int m, int& e) {
            if (e >= 0 || m < 0 || m >= (int)mats.size() || !mats[(size_t)m].isLight) return;
            const int s = single(m);
            if (s >= 0) e = s;
            else if (s == kEmitterByPrim) ++untagged;
        };
        for (Tri& t : tris) tag(t.matId, t.emitter);
        for (Implicit& im : implicits) tag(im.matId, im.emitter);
        bool anySphere = false;
        for (const Sphere& sp : spheres) anySphere = anySphere || single(sp.matId) >= 0;
        if (anySphere && sphereEmitter.size() < spheres.size()) sphereEmitter.resize(spheres.size(), -1);
        for (size_t i = 0; i < spheres.size() && i < sphereEmitter.size(); ++i)
            tag(spheres[i].matId, sphereEmitter[i]);
        if (untagged > 0)
            std::fprintf(stderr, "[light] warning: %lld emissive primitives of materials several lights "
                                 "share know none of them: they glow, but light nothing\n", untagged);
    }
    // The material `matId` is a routed copy of, or itself (Material::solidId).
    int matBase(int matId) const {
        return (matId >= 0 && matId < (int)mats.size()) ? mats[(size_t)matId].solidId(matId) : matId;
    }

    // By matId, the index of the AIMED quad (Emitter::normalTilted) whose surface carries that
    // material, else -1; EMPTY when the scene has no aimed light, which is the readers' fast
    // path. Filled by finalizeEmitters.
    std::vector<int> aimOfMat;
    // What a ray leaving an emissive surface of material `matId` toward `w` carries, as a
    // multiple of the material's Le: the aimed quad's radiance (aimRadianceNow: at the path's
    // time) for an aimed quad's surface, 1 for every other. Readers call it only when aimOfMat is
    // non-empty.
    double aimedEmission(int matId, const Vec3& w) const {
        matId = matBase(matId);   // a routed copy's light is its original's (emitterForHit)
        if (matId < 0 || matId >= (int)aimOfMat.size() || aimOfMat[(size_t)matId] < 0) return 1.0;
        return aimRadianceNow(emitters[(size_t)aimOfMat[(size_t)matId]], w);
    }

    // Register a spotlight: a point at `pos` radiating into a cone about unit
    // `axis`, cubic-smooth falloff between the inner and outer half-angles.
    // geomWeight = spotOmega = PI*(2-cosInner-cosOuter) (the falloff-weighted solid
    // angle), so power = emitIntegral*spotOmega and peak intensity per unit SPD = 1.
    void addSpotLight(const Vec3& pos, const Vec3& axis, double cosInner,
                      double cosOuter, const Spectrum& spd, double stepNm) {
        Emitter e;
        e.origin = pos; e.beamDir = normalize(axis);
        e.shape = EmitterShape::Spot;
        e.spotCosInner = cosInner; e.spotCosOuter = cosOuter;
        e.spotOmega = PI * (2.0 - cosInner - cosOuter);
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // Register a distant directional sun. `toSun` points FROM the scene TOWARD the sun
    // (the natural authoring convention, matching sky::SunDisk::dir and the sky block's
    // `sun_dir`); it is negated into `beamDir`, which everywhere else in the engine is
    // the direction light TRAVELS. `halfAngle` is the angular radius of the solar
    // disc in radians (the real sun is 0.00465 rad = 0.53 deg across). `irradiance`
    // is the spectrum of the irradiance falling on a surface FACING the sun, in the
    // same per-nm units every other emitter's `spd` uses.
    //
    // The stored `spdFn` is the sun's RADIANCE, irradiance/Omega, because every
    // consumer (NEE, the direct view, the forward reweight) wants radiance. Dividing
    // here rather than at each site is also what makes the light's brightness
    // INDEPENDENT of `halfAngle`: widening the disc to soften shadows spreads the same
    // irradiance over a larger cone instead of scaling the scene's exposure.
    // geomWeight (envGeom = Omega*PI*R^2) depends on the scene bounds, so build()
    // fills it in — exactly like the env light.
    void addSunLight(const Vec3& toSun, double halfAngle, const Spectrum& irradiance,
                     double stepNm) {
        Emitter e;
        e.shape = EmitterShape::Sun;
        e.beamDir = normalize(toSun) * -1.0;
        double ct = std::cos(halfAngle);
        e.spotCosInner = e.spotCosOuter = ct;
        e.spotOmega = PI * (2.0 - ct - ct);          // == 2*PI*(1-cos theta), the cone
        const double invOmega = (e.spotOmega > 0.0) ? 1.0 / e.spotOmega : 0.0;
        Spectrum rad = [irradiance, invOmega](double lambda) {
            return irradiance(lambda) * invOmega;
        };
        e.spd.build(rad, stepNm); e.spdFn = rad; e.emitIntegral = e.spd.integral;
        emitters.push_back(std::move(e));
    }

    // Register a constant environment light: uniform radiance `spd` arriving from
    // every direction (an infinitely-distant sphere). geomWeight (envGeom) and the
    // background colour (envXYZ) depend on the scene bounds, so they are filled in
    // by build() once the BVH exists. Only one env emitter is supported (the last
    // one registered wins envIndex).
    void addEnvLight(const Spectrum& spd, double stepNm) {
        Emitter e;
        e.shape = EmitterShape::Env;
        e.spd.build(spd, stepNm); e.spdFn = spd; e.emitIntegral = e.spd.integral;
        envIndex = (int)emitters.size();
        emitters.push_back(std::move(e));
    }

    // Register an image-based environment. The emitter's SPD is the map's mean
    // radiance spectrum (sin(theta)-weighted average), which drives the power
    // (emitIntegral*envGeom) and the wavelength importance CDF exactly like a
    // constant env; the per-direction radiance comes from `map` at trace time.
    void addEnvLight(std::shared_ptr<EnvMap> map, double stepNm) {
        Emitter e;
        e.shape = EmitterShape::Env;
        Spectrum mean = [map](double lambda) { return map->avgSpd(lambda); };
        e.spd.build(mean, stepNm); e.spdFn = mean; e.emitIntegral = e.spd.integral;
        envIndex = (int)emitters.size();
        envMap = std::move(map);
        emitters.push_back(std::move(e));
    }

    // Importance-sample an env emission/NEE direction. For an image env this draws
    // from the map's luminance CDF (pdfW = solid-angle density); for a constant env
    // it is a uniform sphere direction (pdfW = 1/4pi).
    Vec3 sampleEnvDir(Pcg32& rng, double& pdfW) const {
        const double u1 = rng.uniform(), u2 = rng.uniform();   // named: argument order is unspecified
        if (envMap) return envMap->sample(u1, u2, pdfW);
        pdfW = 1.0 / (4.0 * PI);
        return uniformSphere(u1, u2);
    }
    double envPdfDir(const Vec3& d) const {
        return envMap ? envMap->pdf(d) : 1.0 / (4.0 * PI);
    }

    // Compute per-emitter power, the selection CDF, and the combined backward
    // wavelength sampler. Idempotent; called by build().
    void finalizeEmitters(double stepNm = 1.0) {
        totalPower = 0.0;
        emitterOfMat.assign(mats.size(), -1);
        for (size_t e = 0; e < emitters.size(); ++e) {
            const int m = emitters[e].matId;
            if (m >= 0 && m < (int)mats.size())
                emitterOfMat[(size_t)m] = (emitterOfMat[(size_t)m] == -1) ? (int)e : kEmitterByPrim;
        }
        tagLightSurfaces();
        // A two-sided surface's light is a pair: its front face's emitter, then its back face's
        // (Emitter::backFace). A hit from behind names the one after the front its surface names
        // (markBackFace), so each back face must follow a front of its surface, and each surface of a
        // two-sided material that has a light must name a front with its back after it.
        for (size_t e = 0; e < emitters.size(); ++e) {
            const Emitter& b = emitters[e];
            if (!b.backFace) continue;
            const bool ok = e > 0 && !emitters[e - 1].backFace && emitters[e - 1].shape == b.shape &&
                            emitters[e - 1].matId == b.matId &&
                            (b.shape == EmitterShape::Quad || b.shape == EmitterShape::Mesh);
            if (!ok) throw std::logic_error("finalizeEmitters: a back face's light follows no front of its surface");
        }
        const auto pairOk = [&](int matId, int e) {
            if (matId < 0 || (size_t)matId >= mats.size() || !mats[(size_t)matId].emitsBack || e < 0) return true;
            return (size_t)e + 1 < emitters.size() && !emitters[(size_t)e].backFace && emitters[(size_t)e + 1].backFace;
        };
        for (const Tri& t : tris)
            if (!pairOk(t.matId, t.emitter))
                throw std::logic_error("finalizeEmitters: a two-sided surface names no pair of faces");
        for (const MeshInstance& in : instances)
            for (const auto& [m, e] : in.emitOf)
                if (!pairOk(m, e)) throw std::logic_error("finalizeEmitters: a two-sided placement names no pair of faces");
        // Adopt each emitter's emission profile from the material on its geometry. Done
        // here — one place, after every registration path — rather than threading an
        // extra argument through addAreaLight / addMeshLight / the built-in scenes.
        // A post-multiplier on radiance, which no positional pdf reads; how often the emitter
        // is chosen follows its mean (selW, below).
        for (auto& e : emitters)
            e.emitPat = (e.matId >= 0 && e.matId < (int)mats.size()) ? mats[e.matId].emitPat : -1;
        // Each patterned or Glow emitter's selection weight (Emitter::selW): the mean multiplier its
        // draws carry -- its pattern, a Glow's crossing count -- over 4096 of them off a fixed
        // stream, so it is chosen by the light it emits, not by its bare area (a grid of glowing
        // lines on a 2000 m^2 ground, a wire frame in its box). Any positive weight leaves every
        // estimate unbiased; this one only spends the light samples where the light is. Floored at
        // half a draw's worth, so a light no draw found still emits; a draw that is not a number (a
        // pattern undefined somewhere) counts as none, so it cannot poison every light's choice.
        // First: the spectral weights below read it (geomWeight). Each emitter on its own stream, so
        // the emitters can be measured at once.
        std::vector<size_t> toMeasure;
        for (size_t i = 0; i < emitters.size(); ++i) {
            Emitter& e = emitters[i];
            e.selW = 1.0;
            const bool areaLike = e.shape == EmitterShape::Quad || e.shape == EmitterShape::Mesh ||
                                  e.shape == EmitterShape::Glow;
            if (areaLike && (e.emitPat >= 0 || e.shape == EmitterShape::Glow) && !e.collimated)
                toMeasure.push_back(i);
        }
        ft::parallelForAll(toMeasure.size(), 1, [&](size_t j) {
            const size_t i = toMeasure[j];
            Emitter& e = emitters[i];
            constexpr int kN = 4096;
            Pcg32 rng;
            seedUnit(rng, (uint64_t)i, 0x5E1EC7ED0CA5ULL);
            double s = 0.0;
            for (int k = 0; k < kN; ++k) {
                Vec3 y, n;
                const double w = rng.uniform(), u = (k + rng.uniform()) / kN;
                const double v = emitterSamplePoint(*this, e, u, w, y, n, nullptr, &rng);
                if (std::isfinite(v)) s += v;
            }
            e.selW = std::max(s / kN, 0.5 / kN);
        });
        // Recount the distant suns here (not in addSunLight) so the flag survives every
        // path that rebuilds the emitter list, including applyIgnoreFlags' filtering.
        sunCount = 0;
        for (const auto& e : emitters) if (e.shape == EmitterShape::Sun) ++sunCount;
        // Same reasoning for the camera-hidden flag: recount here so every path that
        // rebuilds materials/emitters leaves the fast-path gate consistent with `mats`.
        camHiddenAny = false;
        for (const auto& m : mats) if (m.hideCamera) { camHiddenAny = true; break; }
        passThroughAny = false;
        compoundStraightAny = false;
        specularAny = false;
        for (auto& m : mats) {
            specularAny = specularAny || isSpecularType(m.type);
            m.straight = passesStraightLeaf(m.type);
            if (m.type == MatType::Mix || m.type == MatType::Layered)   // a child that passes light (no nesting)
                for (int c : m.mixChildren)
                    if (c >= 0 && (size_t)c < mats.size() && passesStraightLeaf(mats[(size_t)c].type)) m.straight = true;
            passThroughAny = passThroughAny || m.straight;
            if (m.type == MatType::Mix || m.type == MatType::Layered)
                compoundStraightAny = compoundStraightAny || m.straight;
        }
        blasPassThrough.assign(blasList.size(), 0);
        for (size_t b = 0; passThroughAny && b < blasList.size(); ++b)
            for (const Tri& t : blasList[b].tris)
                if (t.matId >= 0 && (size_t)t.matId < mats.size() && passesStraight(mats[(size_t)t.matId])) {
                    blasPassThrough[b] = 1;
                    break;
                }
        const auto shows = [&](const auto& prim) {
            return prim.matId >= 0 && (size_t)prim.matId < mats.size() && passesStraight(mats[(size_t)prim.matId]);
        };
        placesStraightAny = passThroughAny &&
                            (std::any_of(tris.begin(), tris.end(), shows) ||
                             std::any_of(spheres.begin(), spheres.end(), shows) ||
                             std::any_of(implicits.begin(), implicits.end(), shows) ||
                             std::any_of(curveSegs.begin(), curveSegs.end(), shows) ||
                             std::any_of(instances.begin(), instances.end(),
                                         [&](const MeshInstance& in) { return instancePassesStraight(in); }));
        glowXYZ.clear();
        glowAny = false;
        for (size_t i = 0; i < mats.size(); ++i) {
            if (!mats[i].isLight || matHasEmitter((int)i)) continue;
            if (glowXYZ.empty()) glowXYZ.assign(mats.size(), Vec3{0, 0, 0});
            for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0)
                glowXYZ[i] += Vec3(cieX(lam), cieY(lam), cieZ(lam)) * mats[i].emit(lam);
            glowAny = true;
        }
        glowCompound = false;
        for (const auto& m : mats)
            for (int c : m.mixChildren) if (isGlow(c)) glowCompound = true;
        glowGTab.clear();
        if (glowAny) {
            const size_t nb = (size_t)(LAMBDA_MAX - LAMBDA_MIN);
            const auto at = [](size_t i) { return LAMBDA_MIN + (double)i + 0.5; };
            double gSum = 0.0;
            for (size_t i = 0; i < nb; ++i)
                for (const auto& e : emitters) gSum += e.geomWeight() * e.spdFn(at(i));
            std::vector<int> gm;
            for (size_t m = 0; m < mats.size(); ++m) if (isGlow((int)m)) gm.push_back((int)m);
            std::vector<double> tab(nb, 0.0);
            bool any = false;
            for (int m : gm) {
                double eSum = 0.0;
                for (size_t i = 0; i < nb; ++i) eSum += std::max(0.0, mats[(size_t)m].emit(at(i)));
                if (!(eSum > 0.0)) continue;
                const double c = (gSum > 0.0 ? 0.05 * gSum : 1.0) / ((double)gm.size() * eSum);
                for (size_t i = 0; i < nb; ++i) tab[i] += c * std::max(0.0, mats[(size_t)m].emit(at(i)));
                any = true;
            }
            if (any) glowGTab.swap(tab);
        }
        // The SPD-weighted mean CIE of every emitter (see Emitter::cieMean). Both integrals
        // run over the SAME 1 nm grid so the quadrature step cancels in the ratio and the
        // result does not depend on `stepNm` or on how `spd` was built. An emitter with no
        // energy in the visible band keeps {0,0,0}, which is the correct fold for it.
        for (auto& e : emitters) {
            Vec3 num{0, 0, 0};
            double den = 0.0;
            for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0) {
                const double s = e.spdFn(lam);
                if (!(s > 0.0)) continue;
                num += Vec3(cieX(lam), cieY(lam), cieZ(lam)) * s;
                den += s;
            }
            e.cieMean = (den > 0.0) ? num * (1.0 / den) : Vec3{0, 0, 0};
            e.spdDen = den;
            // THE SPECTRAL FOLD TABLE (Emitter::foldCie/foldLam). Same grid, second pass:
            // split the band into kFoldBins intervals of EQUAL SPD MASS and record each
            // one's CIE integral and its SPD-weighted mean wavelength.
            //
            // A grid sample is assigned WHOLE to the bin its own mass MIDPOINT falls into,
            // never split across two bins. That is what makes sum_k foldCie[k] == cieMean an
            // exact identity rather than an approximate one (every sample is counted once,
            // in exactly one bin), which in turn is what makes an unweighted spectral fold
            // reproduce the plain achromatic fold bit-for-bit. Equal-MASS rather than
            // equal-WIDTH bins are the right cut because the weight each bin carries in the
            // final sum is then uniform, so the quadrature spends its 12 reflectance
            // evaluations where the emitter actually emits — a 5800 K sun puts none of them
            // in the far red where the SPD has fallen off, and a narrow LED puts all of them
            // inside its line instead of 11 on empty band and 1 on the peak.
            for (int k = 0; k < kFoldBins; ++k) { e.foldCie[k] = Vec3{0, 0, 0}; e.foldLam[k] = 0.0; }
            e.foldN = 0;
            if (den > 0.0) {
                Vec3   bCie[kFoldBins] = {};
                double bMass[kFoldBins] = {}, bLam[kFoldBins] = {};
                double acc = 0.0;
                for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0) {
                    const double s = e.spdFn(lam);
                    if (!(s > 0.0)) continue;
                    int k = (int)(((acc + 0.5 * s) / den) * kFoldBins);
                    if (k < 0) k = 0;
                    if (k >= kFoldBins) k = kFoldBins - 1;
                    bCie[k] += Vec3(cieX(lam), cieY(lam), cieZ(lam)) * s;
                    bMass[k] += s;
                    bLam[k] += s * lam;
                    acc += s;
                }
                // Compact the live bins to the front. A well-behaved broadband SPD fills all
                // twelve (equal mass guarantees it whenever the band has at least kFoldBins
                // non-zero grid samples), but a laser line or a single-sample SPD leaves most
                // empty — and an empty bin would otherwise cost a reflectance evaluation at a
                // meaningless wavelength for a guaranteed-zero contribution.
                for (int k = 0; k < kFoldBins; ++k) {
                    if (!(bMass[k] > 0.0)) continue;
                    e.foldCie[e.foldN] = bCie[k] * (1.0 / den);
                    e.foldLam[e.foldN] = bLam[k] / bMass[k];
                    ++e.foldN;
                }
            }
        }
        emitterCdf.assign(emitters.size(), 0.0);
        for (size_t i = 0; i < emitters.size(); ++i) {
            // Area/sphere keep the exact emitIntegral*area*PI expression so those
            // scenes stay bit-identical; a spot uses its solid-angle weight.
            emitters[i].power =
                (emitters[i].shape == EmitterShape::Spot)
                    ? emitters[i].emitIntegral * emitters[i].spotOmega
                : (emitters[i].shape == EmitterShape::Env ||
                   emitters[i].shape == EmitterShape::Sun)
                    ? emitters[i].emitIntegral * emitters[i].envGeom
                : emitters[i].normalTilted                      // an aimed quad (see nGeom)
                    ? emitters[i].emitIntegral * emitters[i].area * emitters[i].aimNorm
                : emitters[i].emitIntegral * emitters[i].area * PI;
            if (emitters[i].selW != 1.0) emitters[i].power *= emitters[i].selW;   // a Glow's (Emitter::selW)
            totalPower += emitters[i].power;
            emitterCdf[i] = totalPower;
        }
        if (totalPower > 0) for (auto& c : emitterCdf) c /= totalPower;
        aimOfMat.clear();
        for (size_t i = 0; i < emitters.size(); ++i) {
            const Emitter& e = emitters[i];
            if (!e.normalTilted || e.matId < 0) continue;
            if (aimOfMat.empty()) aimOfMat.assign(std::max(mats.size(), (size_t)e.matId + 1), -1);
            aimOfMat[(size_t)e.matId] = (int)i;
        }
        buildSpdBases();
        // Combined g(lambda) = sum_k geomWeight_k*SPD_k(lambda), at the sampler's bin centres.
        const int nb = static_cast<int>((LAMBDA_MAX - LAMBDA_MIN) / stepNm);
        emitGTab.assign((size_t)std::max(nb, 0), 0.0);
        for (int i = 0; i < nb; ++i) {
            const double w = LAMBDA_MIN + (i + 0.5) * stepNm;
            double s = glowG(w);
            for (const auto& e : emitters) s += e.geomWeight() * e.spdFn(w);
            emitGTab[(size_t)i] = s;
        }
        emitSampler.build(binTable(emitGTab, stepNm), stepNm);
        emitG = emitSampler.integral;
        buildSpecCells();
        finalizeCameraSpectrum();
        // Emitter powers are now final, so the light BVH can be built off them. Last,
        // and inside finalizeEmitters, so every path that rebuilds the emitter list
        // (-ignoreenv, applyIgnoreFlags, the built-in scenes) gets a matching tree
        // rather than a stale one pointing at emitters that no longer exist.
        buildLightTree();
    }

    // The spectral carrier's cells (SpecCells): cut where a spectrum the camera walk folds is not near
    // linear across a bin (chooseSpecCuts, to 1 % of its range), kSpecCutsMax at most, the rest said. Folded: a specular material's (or a fiber's) reflectance and transmittance, whose zeros are
    // holes in the walk's support, and the coefficients -- an absorption, an index, a coat's, a film's
    // and a substrate's, a fiber's, a medium's. Not a diffuse or translucent surface's colour, which
    // the gather reads at each photon's own wavelength, nor emission, which shapes the photons'
    // wavelengths and is read where they fall.
    void buildSpecCells() {
        std::vector<SpecCutCurve> folded;
        for (const Material& m : mats) {
            if (isSpecularType(m.type) || m.type == MatType::Hair) {
                folded.push_back({&m.reflect, true});
                folded.push_back({&m.transmit, true});
            }
            if (m.type == MatType::Hair) folded.push_back({&m.hairSpecular, true});
            for (const Spectrum* sp : {&m.ior, &m.absorb, &m.filmIor, &m.substrateK, &m.coatAbsorb,
                                       &m.hairSigmaA, &m.hairMedullaSigmaS, &m.hairMedullaSigmaA})
                folded.push_back({sp, false});
        }
        for (const Medium& md : media) { folded.push_back({&md.sigma_a, false}); folded.push_back({&md.sigma_s, false}); }
        double left = 0.0;
        std::vector<char> smooth;
        specCells.build(chooseSpecCuts(folded, 0.01, left, &smooth));
        for (int k = 0; k < kBandProbeBins; ++k) specCells.smooth[k] = (unsigned char)smooth[(size_t)k];
        specCells.setMass(emitSampler);
        for (Emitter& e : emitters) {
            e.cellCie.assign((size_t)specCells.n, Vec3{0, 0, 0});
            if (e.spdDen > 0.0) {
                for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0) {   // foldCie's grid
                    const double s = e.spdFn(lam);
                    if (s > 0.0) e.cellCie[(size_t)specCells.cellOf(lam)] += Vec3(cieX(lam), cieY(lam), cieZ(lam)) * s;
                }
                for (Vec3& c : e.cellCie) c = c * (1.0 / e.spdDen);
            }
            e.cellEmit.assign((size_t)specCells.n, 0.0);
            for (int k = 0; k < specCells.n; ++k)
                e.cellEmit[(size_t)k] = e.spd.integral * (e.spd.cdfAt(specCells.hi[k]) - e.spd.cdfAt(specCells.lo[k]));
        }
        if (left > 0.0)
            std::fprintf(stderr, "[specgather] warning: the scene's spectra want more than %d cuts of the "
                                 "spectral carrier's bins; the worst left reads %.1f %% of its range off "
                                 "(modes M, S, J and U)\n", kSpecCutsMax, 100.0 * left);
    }

    // The wavelength densities of a BACKWARD camera path (backward.h renderRows) and the
    // fluorescent dyes' excitation samplers. camSampler: the emitters' g(lambda) = sum
    // geomWeight * SPD, plus each fire's power spread over its Planck spectrum (fireG) -- so a
    // fire is reached at every wavelength it emits, even where no emitter emits, and a scene lit
    // by a fire alone has wavelengths at all; without a fire it IS emitSampler. camVisSampler /
    // camWSampler: the same times a visible-band window, what modes R / W draw from. Run at the end of
    // both finalizeEmitters and finalizeEmissiveVolumes, so it follows whichever changed last.
    //
    // The excitation samplers: absorb(lambda) * g(lambda), built here rather than at parse time
    // because they need the finished illuminant, and rebuilt with it so -ignoreenv (which drops an
    // emitter and re-finalizes) keeps host and sampler consistent. See Material::fluoInSampler for
    // why the product and not g alone.
    void finalizeCameraSpectrum() {
        if (emitGTab.empty()) return;                 // the emitters are not finalized yet
        const double step = emitSampler.step;
        const bool fire = !emissiveVolumes.empty();
        // g at the bin centres every sampler below is built on: the emitters' and the fires'.
        std::vector<double> gTab = emitGTab;
        if (fire)
            for (size_t i = 0; i < gTab.size(); ++i) gTab[i] += fireG(LAMBDA_MIN + (i + 0.5) * step);
        const Spectrum g = binTable(gTab, step);
        if (fire) { camSampler.build(g, emitSampler.step); camG = camSampler.integral; }
        else      { camSampler = emitSampler; camG = emitG; }
        // The camera's draws: the illuminant times a window over the visible band (design.md, mode
        // R's camera wavelengths). Mode R: pbrt-v4's visible-wavelength density
        // 1/cosh^2(0.0072 (lambda - 538)). Mode W, whose fixed lattice is a colour quadrature: flat
        // over 400..700 nm with Gaussian shoulders (sigma 25 nm) and a 1 % floor, so inside the
        // band the illuminant alone spaces the wavelengths. FTRACE_CAM_VIS=0 draws both from the
        // illuminant alone, the A/B tools/check_cam_vis.py compares against.
        static const bool camVisOn = [] {
            const char* e = std::getenv("FTRACE_CAM_VIS");
            return !(e && e[0] == '0');
        }();
        if (!camVisOn) {
            camVisSampler = camSampler;
            camWSampler = camSampler;
        } else {
            camVisSampler.build([&g](double w) {
                const double c = std::cosh(0.0072 * (w - 538.0));
                return g(w) / (c * c);
            }, emitSampler.step);
            camWSampler.build([&g](double w) {
                const double d = (w < 400.0) ? (400.0 - w) : (w > 700.0 ? w - 700.0 : 0.0);
                return g(w) * std::max(0.01, std::exp(-0.5 * (d / 25.0) * (d / 25.0)));
            }, emitSampler.step);
        }
        for (auto& mm : mats) {
            if (mm.type != MatType::Fluorescent) continue;
            Spectrum prod = [&mm, &g](double w) {
                double e = mm.fluoAbsorb(w);            // clamp01 lives in render.h
                e = (e < 0.0) ? 0.0 : (e > 1.0 ? 1.0 : e);
                return e * g(w);
            };
            mm.fluoInSampler.build(prod, emitSampler.step);
        }
        camCellMass.assign((size_t)specCells.n, 0.0);
        for (int k = 0; k < specCells.n; ++k)
            camCellMass[(size_t)k] = camSampler.cdfAt(specCells.hi[k]) - camSampler.cdfAt(specCells.lo[k]);
    }

    // Fire `f`'s share of the fires' power, and the fire a uniform u in [0, 1) picks in proportion
    // to it (the first whose running share exceeds u). Every draw of a fire by power goes through
    // these: the forward tracer's births, mode R's fire light sampling, mode D's light pick.
    double fireShare(int f) const {
        return totalEmissionPower > 0.0
                   ? emissiveVolumes[(size_t)f].power / totalEmissionPower : 0.0;
    }
    int pickFire(double u) const {
        const int n = (int)emissiveVolumes.size();
        int f = 0;
        double acc = 0.0;
        for (; f < n - 1; ++f) { acc += fireShare(f); if (u < acc) break; }
        return f;
    }

    // The fires' emitted power per nm at `lambda`: each fire's power over its Planck shape
    // (the forward tracer's own wavelength sampler for its photons), in g(lambda)'s units.
    double fireG(double lambda) const {
        double s = 0.0;
        for (const auto& v : emissiveVolumes)
            if (v.lamSampler.integral > 0.0) s += v.power * v.planck(lambda) / v.lamSampler.integral;
        return s;
    }

    // ---- shared-SPD factorisation -------------------------------------------
    // Every emitter's SPD is written as base_g(lambda) * scale_e, with `spdBase` the
    // list of DISTINCT base curves, spdBaseIdx[e] the one emitter e uses, and
    // spdScale[e] its constant. The factorisation is exact, not approximate: it comes
    // from spectrumBase() (spectrum.h), which only reports a base when the loader
    // literally built the spectrum as a shared curve times a constant, and whose
    // contract is that base(lambda)*scale reproduces spdFn(lambda) BIT-FOR-BIT. An
    // emitter whose SPD is opaque simply becomes its own base with scale 1.
    //
    // What it buys: the backward renderer refills a table of SPD(lambda) over all
    // emitters for every sample. Factored, it evaluates one Planck (or one file curve,
    // or one measured table) per DISTINCT spectrum and multiplies out, so a room lit by
    // 256 panels of the same fixture costs one evaluation instead of 256. Once the
    // light BVH removed the O(N) shadow rays, THIS table was what remained of the
    // many-lights cost on the CPU.
    std::vector<Spectrum> spdBase;
    std::vector<int>      spdBaseIdx;
    std::vector<double>   spdScale;
    // Sum over the emitters sharing base g of geomWeight_e * spdScale_e, so the combined
    // emission g(lambda) = sum_e geomWeight_e*SPD_e(lambda) collapses to
    // sum_g spdBase[g](lambda) * spdBaseGeom[g] — O(distinct spectra), not O(lights).
    // That sum is exactly what invPdfLambda() is, and the backward reference needs it once
    // per SAMPLE, so with 256 identical panels it was the last O(N) term left after the
    // light BVH removed the shadow rays. Regrouping changes the summation ORDER, so the
    // result can differ from the emitter-by-emitter sum in the last bit; it is identical
    // whenever there is one emitter per base (i.e. every single-light scene), because the
    // scale is then exactly 1.0 and a*(b*1) == b*a.
    std::vector<double>   spdBaseGeom;

    void buildSpdBases() {
        const int n = (int)emitters.size();
        spdBase.clear();
        spdBaseIdx.assign((size_t)n, 0);
        spdScale.assign((size_t)n, 1.0);
        std::unordered_map<const void*, int> seen;
        for (int e = 0; e < n; ++e) {
            double k = 1.0;
            const Spectrum* b = spectrumBase(emitters[e].spdFn, k);
            if (!b) {                       // opaque: its own base, scale exactly 1
                spdBaseIdx[e] = (int)spdBase.size();
                spdBase.push_back(emitters[e].spdFn);
                spdScale[e] = 1.0;
                continue;
            }
            auto it = seen.find((const void*)b);
            if (it == seen.end()) {
                it = seen.emplace((const void*)b, (int)spdBase.size()).first;
                spdBase.push_back(*b);
            }
            spdBaseIdx[e] = it->second;
            spdScale[e] = k;
        }
        spdBaseGeom.assign(spdBase.size(), 0.0);
        for (int e = 0; e < n; ++e)
            spdBaseGeom[(size_t)spdBaseIdx[e]] += emitters[e].geomWeight() * spdScale[e];
    }

    // ---- planar specular reflectors (the forward-mode mirror connection) -----
    // Every set of COPLANAR mirror faces in `tris`, collapsed to the one thing the
    // forward tracer's camera connection actually needs: the plane. Unfolding the eye
    // across a plane turns the bent path  vertex -> mirror -> eye  into a straight
    // segment, so the reflection point is an intersection rather than a root solve and
    // the specular Jacobian is just 1/(unfolded distance)^2. That is per-PLANE work, not
    // per-triangle — a mirror split into two quads' worth of tris costs one entry, and
    // the per-photon-vertex loop stays O(#mirror surfaces) instead of O(#triangles).
    //
    // Empty for every scene without a flat mirror, and the connection code returns
    // immediately when it is empty, so nothing existing pays for this.
    struct MirrorPlane {
        Vec3   n{0, 0, 1};      // unit plane normal (canonically oriented, see build)
        double d = 0.0;         // plane equation: dot(n, x) == d
        Vec3   lo{0, 0, 0};     // AABB of the member faces — a cheap reject before the
        Vec3   hi{0, 0, 0};     // BVH query that confirms the mirror is really there
        double area = 0.0;      // total face area (used to rank when capping the list)
        // A member is a planar mirror (isPlanarMirrorMat), not a smooth coat: such a plane keeps its
        // place when the list is capped, ahead of any coat's.
        bool mirror = false;
        // The motion set its member faces share (-1: none moves), or `mixed` when they move
        // differently or deform -- then a path with a time uses its parts instead
        // (mirrorPlaneParts).
        int  motionSet = -1;
        bool mixed = false;
        // A part (mirrorPlaneParts): the members of a mixed plane that move as one -- those of
        // one motion set, or deforming faces that stay in one plane at every time (`deformTri`
        // one of them, whose corners give the plane; `partId` names them in mirrorDeformPart, and
        // `keyBoxes` their box at each key in mirrorPartBoxes). It claims a hit on its own
        // members alone (mirrorClaims), since its plane can coincide with another part's.
        bool part = false;
        int  deformTri = -1;
        int  partId = -1;
        int  keyBoxes = -1;
    };
    std::vector<MirrorPlane> mirrorPlanes;
    // The mixed planes' parts, which a path with a time uses in their place.
    std::vector<MirrorPlane> mirrorPlaneParts;
    // Each deforming mirror face's part (MirrorPlane::partId), or -1; empty without one.
    std::vector<int> mirrorDeformPart;
    std::vector<Aabb> mirrorPartBoxes;
    // Whether the eye-side hit `h` of a connection through `mp` is on `mp`'s own faces.
    bool mirrorClaims(const MirrorPlane& mp, const Hit& h) const {
        if (!mp.part) return true;
        if (mp.deformTri >= 0)
            return h.deformTri >= 0 && mirrorDeformPart[(size_t)h.deformTri] == mp.partId;
        return h.deformTri < 0 && h.motionSet == mp.motionSet;
    }
    // A mirror plane as a path at its own time (g_motionU) sees it: `mp` itself, or `tmp` filled
    // with it carried by its members' motion -- or null for a mixed plane (its parts serve) or a
    // deforming face collapsed at that time.
    const MirrorPlane* mirrorPlaneNow(const MirrorPlane& mp, MirrorPlane& tmp) const {
        if (g_motionU < 0.0) return mp.part ? nullptr : &mp;
        if (mp.mixed) return nullptr;
        if (mp.deformTri >= 0) {
            // The plane through its reference face at the path's time; the box, the members'
            // at the two keys about it (each vertex moves between its keys' places).
            const Tri& t = tris[(size_t)mp.deformTri];
            Vec3 c[3];
            deformedCorners(t, g_motionU, c);
            const Vec3 f = cross(c[1] - c[0], c[2] - c[0]);
            const double l = length(f);
            if (!(l > 0.0)) return nullptr;
            tmp = mp;
            tmp.n = f * (1.0 / l);
            tmp.d = dot(tmp.n, c[0]);
            int i; double fr;
            motionBracket(t.vkeyCount, g_motionU, i, fr);
            Aabb b = mirrorPartBoxes[(size_t)(mp.keyBoxes + i)];
            b.expand(mirrorPartBoxes[(size_t)(mp.keyBoxes + i + 1)].lo);
            b.expand(mirrorPartBoxes[(size_t)(mp.keyBoxes + i + 1)].hi);
            if (t.motion >= 0) {          // in a moving group: the box carried by its motion now
                Aabb m;
                expandCarried(m, b, motionNow(t.motion));
                b = m;
            }
            const double pad = 1e-6 * (1.0 + length(b.hi - b.lo));
            tmp.lo = b.lo - Vec3{pad, pad, pad};
            tmp.hi = b.hi + Vec3{pad, pad, pad};
            return &tmp;
        }
        if (mp.motionSet < 0) return &mp;
        const Affine D = motionNow(mp.motionSet);
        tmp = mp;
        tmp.n = normalize(motionNowInverse(mp.motionSet).applyDirTranspose(mp.n));
        tmp.d = dot(tmp.n, D.apply(mp.n * mp.d));
        Aabb box, b;
        box.lo = mp.lo; box.hi = mp.hi;
        expandCarried(b, box, D);
        tmp.lo = b.lo; tmp.hi = b.hi;
        return &tmp;
    }
    // A sphere as a path at its own time sees it: `s` itself, or `tmp` filled with it moved by
    // its keys.
    const Sphere& sphereNow(const Sphere& s, Sphere& tmp) const {
        if (s.motion < 0 || g_motionU < 0.0) return s;
        tmp = movedSphere(s, motionNow(s.motion));
        return tmp;
    }

    // Index lists over `spheres` for the per-vertex specular camera connections
    // (render.h camSpecularSplatAllVtxN): which spheres are smooth dielectrics (the
    // images of a vertex through and in them, isSmoothDielectricMat) and which are
    // mirrors (the reflected image).
    // Rebuilt together with the mirror planes, so they follow the same staleness
    // policy. Ascending, so iterating them visits spheres in exactly the order the
    // plain 0..nSph scans they replace did — film accumulation order is unchanged.
    std::vector<int> dielSphereIdx;
    std::vector<int> mirrorSphereIdx;

    // At most this many distinct mirror planes are tracked. A flat mirror is one or two
    // planes; a faceted "mirror" mesh (a disco ball, a tessellated chrome sphere) would
    // otherwise contribute thousands, and each one costs a BVH query per photon vertex.
    // Past the cap the largest-area planes win, which is exactly the set a viewer would
    // notice — and the rest keep the old behaviour (black in mode B) rather than making
    // the render unusably slow.
    static constexpr int kMaxMirrorPlanes = 64;

    // Group the mirror-material triangles by plane. Called from build(), after
    // Tri::finalize() has filled in the geometric normals. Also refreshes the
    // dielectric/mirror sphere index lists (same machinery, same staleness policy).
    void buildMirrorPlanes() {
        dielSphereIdx.clear();
        mirrorSphereIdx.clear();
        for (int i = 0; i < (int)spheres.size(); ++i) {
            const int m = spheres[i].matId;
            if (m < 0 || m >= (int)mats.size()) continue;
            if (isSmoothDielectricMat(mats[m]))      dielSphereIdx.push_back(i);
            if (mirrorConnectsMat(mats[m]))          mirrorSphereIdx.push_back(i);
        }
        mirrorPlanes.clear();
        mirrorDeformPart.clear();
        mirrorPartBoxes.clear();
        // Quantised plane key, so the two tris of a quad (identical gn and offset) and
        // any coplanar neighbours land in one bucket. The tolerance is deliberately
        // coarse relative to double precision: faces meant to be coplanar are authored
        // that way, and a tri that misses the bucket simply gets its own plane.
        struct Key { long long a, b, c, d; };
        struct KeyHash {
            size_t operator()(const Key& k) const {
                size_t h = 1469598103934665603ull;
                for (long long v : {k.a, k.b, k.c, k.d})
                    h = (h ^ (size_t)v) * 1099511628211ull;
                return h;
            }
        };
        struct KeyEq {
            bool operator()(const Key& x, const Key& y) const {
                return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d;
            }
        };
        std::unordered_map<Key, int, KeyHash, KeyEq> byPlane;
        mirrorPlaneParts.clear();
        std::vector<std::vector<int>> members;   // each plane's faces, for a mixed one's parts
        for (const Tri& t : tris) {
            if (t.matId < 0 || t.matId >= (int)mats.size()) continue;
            if (!mirrorConnectsMat(mats[t.matId])) continue;
            Vec3 n = t.gn;
            double nl = length(n);
            if (nl < 1e-12) continue;
            n = n * (1.0 / nl);
            // A face images the eye in its plane only where it is shaded flat: a smooth-shaded mesh's
            // walks reflect off its interpolated normals, which no facet's plane is, so it is left to
            // them -- a tessellated coated body is not 64 flat mirrors and a patchwork of black.
            bool flat = true;
            for (const Vec3& vn : {t.n0, t.n1, t.n2}) {
                const double l = length(vn);
                // Within ~0.08 degrees: what a file's rounded normals (4 decimals) leave a flat face.
                flat = flat && l > 0.0 && std::fabs(dot(vn, n)) >= (1.0 - 1e-6) * l;
            }
            if (!flat) continue;
            // Canonical orientation: a mirror reflects from either face, so the two
            // sides of one plane must not split into two entries. Flip so the first
            // significant component is positive.
            const double sx = std::fabs(n.x), sy = std::fabs(n.y), sz = std::fabs(n.z);
            const double lead = (sx >= sy && sx >= sz) ? n.x : ((sy >= sz) ? n.y : n.z);
            if (lead < 0.0) n = Vec3{-n.x, -n.y, -n.z};
            double d = dot(n, t.v0);
            const double qPos = 1e5, qDir = 1e6;   // 10 um in position, 1e-6 in direction
            Key k{(long long)std::llround(n.x * qDir), (long long)std::llround(n.y * qDir),
                  (long long)std::llround(n.z * qDir), (long long)std::llround(d * qPos)};
            auto it = byPlane.find(k);
            int idx;
            if (it == byPlane.end()) {
                idx = (int)mirrorPlanes.size();
                byPlane.emplace(k, idx);
                MirrorPlane mp;
                mp.n = n; mp.d = d;
                mp.lo = t.v0; mp.hi = t.v0;
                mp.motionSet = t.motion;
                mirrorPlanes.push_back(mp);
                members.emplace_back();
            } else {
                idx = it->second;
            }
            MirrorPlane& mp = mirrorPlanes[(size_t)idx];
            mp.mirror = mp.mirror || isPlanarMirrorMat(mats[t.matId]);
            if (t.motion != mp.motionSet || t.vkeys >= 0) mp.mixed = true;
            members[(size_t)idx].push_back((int)(&t - tris.data()));
            for (const Vec3& v : {t.v0, t.v1, t.v2}) {
                mp.lo.x = std::min(mp.lo.x, v.x); mp.hi.x = std::max(mp.hi.x, v.x);
                mp.lo.y = std::min(mp.lo.y, v.y); mp.hi.y = std::max(mp.hi.y, v.y);
                mp.lo.z = std::min(mp.lo.z, v.z); mp.hi.z = std::max(mp.hi.z, v.z);
            }
            mp.area += 0.5 * length(cross(t.v1 - t.v0, t.v2 - t.v0));
        }
        // A mixed plane's parts: its faces of each motion set (the still ones among them), and
        // its deforming faces in groups that stay in one plane at every time -- a sheet a
        // deformer slides or turns is one part, a sheet it bends a part a face.
        // A face joins a group when its corners lie in the plane of the group's first face at
        // four times across each stretch between keys: corners moving linearly between keys
        // leave four points out of a plane by a cubic in the time, which is then zero
        // throughout, so the group stays in one plane at every time.
        // (A group's motion is affine at each time, so it keeps a plane a plane: the keys alone
        // decide, and only faces moved by one group may share a part.)
        const auto inPlaneThroughout = [&](const Tri& ref, const Tri& t) {
            if (t.vkeyCount != ref.vkeyCount || t.motion != ref.motion) return false;
            for (int k = 0; k + 1 < ref.vkeyCount; ++k)
                for (int j = 0; j < 4; ++j) {
                    const double u = (k + j / 3.0) / (double)(ref.vkeyCount - 1);
                    Vec3 a[3], b[3];
                    deformedCorners(ref, u, a, nullptr, /*carried*/false);
                    deformedCorners(t, u, b, nullptr, /*carried*/false);
                    const Vec3 f = cross(a[1] - a[0], a[2] - a[0]);
                    const double l = length(f);
                    if (!(l > 0.0)) return false;
                    const double tol = 1e-9 * (1.0 + std::max(ref.reach, t.reach));
                    for (const Vec3& v : b)
                        if (std::fabs(dot(f, v - a[0])) / l > tol) return false;
                }
            return true;
        };
        int nextPart = 0;
        for (size_t idx = 0; idx < mirrorPlanes.size(); ++idx) {
            if (!mirrorPlanes[idx].mixed) continue;
            std::unordered_map<int, size_t> bySet;
            std::vector<size_t> bending;   // this plane's deforming parts
            for (int ti : members[idx]) {
                const Tri& t = tris[(size_t)ti];
                size_t pi = SIZE_MAX;
                if (t.vkeys < 0) {
                    if (const auto it = bySet.find(t.motion); it != bySet.end()) pi = it->second;
                } else {
                    // The last few groups only: a mesh's faces come in order, so a face's group is
                    // a recent one, and a mirror that truly bends (a group a face) stays linear.
                    for (size_t b = bending.size(); b-- > 0 && b + 8 >= bending.size();)
                        if (inPlaneThroughout(tris[(size_t)mirrorPlaneParts[bending[b]].deformTri], t)) {
                            pi = bending[b];
                            break;
                        }
                }
                if (pi == SIZE_MAX) {
                    MirrorPlane part = mirrorPlanes[idx];
                    part.mixed = false; part.part = true; part.area = 0.0;
                    part.motionSet = t.vkeys >= 0 ? -1 : t.motion;
                    part.lo = part.hi = t.v0;
                    if (t.vkeys >= 0) {
                        part.deformTri = ti;
                        part.partId = nextPart++;
                        part.keyBoxes = (int)mirrorPartBoxes.size();
                        mirrorPartBoxes.resize(mirrorPartBoxes.size() + (size_t)t.vkeyCount);
                    }
                    pi = mirrorPlaneParts.size();
                    mirrorPlaneParts.push_back(part);
                    if (t.vkeys < 0) bySet[t.motion] = pi; else bending.push_back(pi);
                }
                MirrorPlane& part = mirrorPlaneParts[pi];
                if (t.vkeys >= 0) {
                    if (mirrorDeformPart.empty()) mirrorDeformPart.assign(tris.size(), -1);
                    mirrorDeformPart[(size_t)ti] = part.partId;
                    for (int k = 0; k < t.vkeyCount; ++k)
                        for (int cnr = 0; cnr < 3; ++cnr)
                            mirrorPartBoxes[(size_t)(part.keyBoxes + k)].expand(
                                vertexKeys[(size_t)t.vkeys + (size_t)k * 6 + (size_t)cnr]);
                }
                for (const Vec3& v : {t.v0, t.v1, t.v2}) {
                    part.lo.x = std::min(part.lo.x, v.x); part.hi.x = std::max(part.hi.x, v.x);
                    part.lo.y = std::min(part.lo.y, v.y); part.hi.y = std::max(part.hi.y, v.y);
                    part.lo.z = std::min(part.lo.z, v.z); part.hi.z = std::max(part.hi.z, v.z);
                }
                part.area += 0.5 * length(cross(t.v1 - t.v0, t.v2 - t.v0));
            }
        }
        for (std::vector<MirrorPlane>* list : {&mirrorPlanes, &mirrorPlaneParts})
            if ((int)list->size() > kMaxMirrorPlanes) {
                std::sort(list->begin(), list->end(), [](const MirrorPlane& a, const MirrorPlane& b) {
                    return a.mirror != b.mirror ? a.mirror : a.area > b.area;
                });
                list->resize(kMaxMirrorPlanes);
            }
        // Pad the reject box by a hair so a reflection point landing exactly on an edge
        // is not thrown away by rounding (the BVH query is the authoritative test).
        for (std::vector<MirrorPlane>* list : {&mirrorPlanes, &mirrorPlaneParts})
            for (MirrorPlane& mp : *list) {
                const double pad = 1e-6 * (1.0 + length(mp.hi - mp.lo));
                mp.lo = mp.lo - Vec3{pad, pad, pad};
                mp.hi = mp.hi + Vec3{pad, pad, pad};
            }
    }

    // ---- light BVH (Conty & Kulla) ------------------------------------------
    // Built by finalizeEmitters() from the finished emitter list. `lightTree` is the
    // node array (root at lightTreeRoot); `lightTreeAlways` holds the emitters that
    // are NOT in the tree because they have no meaningful position for the spatial
    // bound — a distant sun, an env light, a collimated beam — and so are connected
    // unconditionally, as before. Empty tree => every consumer falls back to the old
    // loop-over-all-emitters, which is what keeps single-light scenes bit-identical.
    std::vector<LightTreeNode> lightTree;
    std::vector<int> lightTreeAlways;
    int lightTreeRoot = -1;
    // Reverse indices, for ltSelectPdf (GLOSSY-NEE's BSDF-sampling half, which knows an
    // emitter and needs the path back up to the root). Derived from `lightTree` by one
    // linear pass, so the builder is untouched and every selection pdf stays identical.
    std::vector<int> lightTreeParent;   // node -> parent node, root = -1
    std::vector<int> lightTreeLeaf;     // emitter -> its leaf node, or -1 if not in the tree

    // Describe one emitter to the builder: a box that contains its emitting surface,
    // a cone that contains every normal it can emit along, and its flux.
    //
    // Every bound here must be CONSERVATIVE — the traversal is allowed to give an
    // emitter probability zero exactly when these bounds prove it cannot contribute,
    // so a bound that is too tight is not an inefficiency, it is a black image.
    // Hence a sphere and a tube both declare a FULL cone of normals (cosThetaO = -1)
    // rather than anything cleverer.
    static bool lightTreeBoundOf(const Emitter& e, int index, LtEmitterBound& out) {
        if (e.collimated) return false;
        if (e.shape == EmitterShape::Env || e.shape == EmitterShape::Sun) return false;
        if (!(e.power > 0.0)) return false;
        auto setBox = [&](Vec3 lo, Vec3 hi) {
            out.bmin[0] = lo.x; out.bmin[1] = lo.y; out.bmin[2] = lo.z;
            out.bmax[0] = hi.x; out.bmax[1] = hi.y; out.bmax[2] = hi.z;
        };
        auto grow = [&](Vec3 p) {
            out.bmin[0] = std::min(out.bmin[0], p.x); out.bmax[0] = std::max(out.bmax[0], p.x);
            out.bmin[1] = std::min(out.bmin[1], p.y); out.bmax[1] = std::max(out.bmax[1], p.y);
            out.bmin[2] = std::min(out.bmin[2], p.z); out.bmax[2] = std::max(out.bmax[2], p.z);
        };
        out.emitter = index;
        out.power = e.power;
        out.cosThetaO = 1.0;    // a single flat normal unless overridden below
        out.cosThetaE = 0.0;    // Lambertian hemisphere
        Vec3 ax = e.normal;
        switch (e.shape) {
            case EmitterShape::Quad: {
                setBox(e.origin, e.origin);
                grow(e.origin + e.u); grow(e.origin + e.v); grow(e.origin + e.u + e.v);
                break;
            }
            case EmitterShape::Sphere: {
                const double r = e.radius;
                setBox(e.origin - Vec3{r, r, r}, e.origin + Vec3{r, r, r});
                out.cosThetaO = -1.0;                 // normals cover the whole sphere
                ax = Vec3{0, 0, 1};
                break;
            }
            case EmitterShape::Cylinder: {
                const double r = e.radius;
                setBox(e.origin - Vec3{r, r, r}, e.origin + Vec3{r, r, r});
                grow(e.origin + e.v - Vec3{r, r, r});
                grow(e.origin + e.v + Vec3{r, r, r});
                out.cosThetaO = -1.0;                 // lateral normals sweep a full circle
                ax = Vec3{0, 0, 1};
                break;
            }
            case EmitterShape::Spot: {
                setBox(e.origin, e.origin);
                ax = e.beamDir;
                out.cosThetaO = 1.0;
                // The spot's own penumbra IS its emission spread; nothing outside the
                // outer cone receives anything, which is exactly what theta_e encodes.
                out.cosThetaE = e.spotCosOuter;
                break;
            }
            case EmitterShape::Glow: {                // its lines' box holds every point of it
                setBox(e.glowLo, e.glowHi);
                out.cosThetaO = -1.0;
                ax = Vec3{0, 0, 1};
                break;
            }
            case EmitterShape::Mesh: {
                if (e.meshTris.empty()) return false;
                bool first = true;
                Vec3 nSum{0, 0, 0};
                double maxDev = 1.0;                  // running min of dot(mean, n_i)
                for (const auto& t : e.meshTris) {
                    if (first) { setBox(t.v0, t.v0); first = false; } else grow(t.v0);
                    grow(t.v0 + t.e1); grow(t.v0 + t.e2);
                    nSum = nSum + t.nrm;
                }
                const double L = length(nSum);
                if (L > 1e-12) {
                    ax = nSum / L;
                    for (const auto& t : e.meshTris) maxDev = std::min(maxDev, dot(ax, t.nrm));
                    out.cosThetaO = maxDev;
                } else {                              // normals cancel: a closed shell
                    ax = Vec3{0, 0, 1};
                    out.cosThetaO = -1.0;
                }
                break;
            }
            default: return false;
        }
        const double al = length(ax);
        if (!(al > 1e-12)) { ax = Vec3{0, 0, 1}; }
        else ax = ax / al;
        out.axis[0] = ax.x; out.axis[1] = ax.y; out.axis[2] = ax.z;
        return true;
    }

    // The light tree a path with a time walks when a light moves (ROADMAP 11): each moving light
    // bounded over its whole motion and its normals over every direction, since the traversal may
    // give a light probability zero exactly where its bounds prove it dark. `built` only when a
    // light moves; every other query walks the instant's tree above, so a render without a
    // shutter selects its lights exactly as the still scene does.
    struct LightTreeTimed {
        std::vector<LightTreeNode> nodes;
        std::vector<int> always, parent, leaf;
        int root = -1;
        bool built = false;
    };
    LightTreeTimed lightTreeTimed;

    void buildLightTree() {
        buildLightTreeInto(false, lightTree, lightTreeAlways, lightTreeParent, lightTreeLeaf, lightTreeRoot);
        lightTreeTimed = LightTreeTimed{};
        for (const Emitter& e : emitters) lightTreeTimed.built = lightTreeTimed.built || e.motion >= 0 || e.deforms;
        if (lightTreeTimed.built)
            buildLightTreeInto(true, lightTreeTimed.nodes, lightTreeTimed.always, lightTreeTimed.parent,
                               lightTreeTimed.leaf, lightTreeTimed.root);
    }
    // Build one light tree into the given arrays; `timed` bounds a moving light over its motion.
    void buildLightTreeInto(bool timed, std::vector<LightTreeNode>& tree, std::vector<int>& always,
                            std::vector<int>& parent, std::vector<int>& leaf, int& root) const {
        tree.clear();
        always.clear();
        parent.clear();
        leaf.clear();
        root = -1;
        std::vector<LtEmitterBound> items;
        items.reserve(emitters.size());
        for (size_t i = 0; i < emitters.size(); ++i) {
            LtEmitterBound b{};
            if (lightTreeBoundOf(emitters[i], (int)i, b)) {
                if (timed && (emitters[i].motion >= 0 || emitters[i].deforms)) sweepLightBound(emitters[i], b);
                items.push_back(b);
            } else if (emitters[i].shape != EmitterShape::Env)
                always.push_back((int)i);    // suns / beams: always connected
        }
        // One tree-eligible emitter is not worth a tree — the traversal would just
        // return it with pdf 1 after burning a stack push, and keeping the old path
        // there is what preserves bit-identical single-light images.
        if (items.size() < 2) {
            for (const auto& b : items) always.push_back(b.emitter);
            std::sort(always.begin(), always.end());
            return;
        }
        root = ltBuild(items, tree);
        std::sort(always.begin(), always.end());
        // The reverse indices. A leaf's `emitter` is its own key, so both fall out of one
        // pass with no extra bookkeeping in the recursive builder.
        parent.assign(tree.size(), -1);
        leaf.assign(emitters.size(), -1);
        for (size_t i = 0; i < tree.size(); ++i) {
            const LightTreeNode& nd = tree[i];
            if (nd.left  >= 0) parent[(size_t)nd.left]  = (int)i;
            if (nd.right >= 0) parent[(size_t)nd.right] = (int)i;
            if (nd.emitter >= 0 && (size_t)nd.emitter < leaf.size())
                leaf[(size_t)nd.emitter] = (int)i;
        }
    }
    // A moving light's bound over its whole motion: its box carried by every key (it moves
    // linearly between keys, so their boxes hold it) and normals that may point anywhere.
    void sweepLightBound(const Emitter& e, LtEmitterBound& b) const {
        Aabb box;
        if (e.motion >= 0) {
            const MotionKeys& mk = motionSets[(size_t)e.motion];
            for (int c = 0; c < 8; ++c) {
                const Vec3 p{(c & 1) ? b.bmax[0] : b.bmin[0], (c & 2) ? b.bmax[1] : b.bmin[1],
                             (c & 4) ? b.bmax[2] : b.bmin[2]};
                box.expand(p);
                for (int k = 0; k < mk.keys; ++k) box.expand(motionXf[(size_t)(mk.first + k)].apply(p));
            }
        } else {
            box.expand(Vec3{b.bmin[0], b.bmin[1], b.bmin[2]});
            box.expand(Vec3{b.bmax[0], b.bmax[1], b.bmax[2]});
        }
        // A deforming mesh light: every corner at every one of its triangles' keys, each carried by
        // every key of the triangle's group motion -- a point between keys is a convex blend of these.
        if (e.deforms)
            for (const EmitTri& et : e.meshTris) {
                if (et.tri < 0) continue;
                const Tri& t = tris[(size_t)et.tri];
                if (t.vkeys < 0) continue;
                for (int k = 0; k < t.vkeyCount; ++k)
                    for (int c = 0; c < 3; ++c) {
                        const Vec3& v = vertexKeys[(size_t)t.vkeys + (size_t)k * 6 + (size_t)c];
                        if (t.motion < 0) { box.expand(v); continue; }
                        const MotionKeys& mt = motionSets[(size_t)t.motion];
                        for (int j = 0; j < mt.keys; ++j) box.expand(motionXf[(size_t)(mt.first + j)].apply(v));
                    }
            }
        b.bmin[0] = box.lo.x; b.bmin[1] = box.lo.y; b.bmin[2] = box.lo.z;
        b.bmax[0] = box.hi.x; b.bmax[1] = box.hi.y; b.bmax[2] = box.hi.z;
        b.cosThetaO = -1.0;
        b.axis[0] = 0.0; b.axis[1] = 0.0; b.axis[2] = 1.0;
    }

    // Select an emitter index for the power-weighted CDF. For a single emitter
    // this consumes no randomness (index 0), preserving the RNG stream so
    // single-light scenes render bit-identically to the pre-multi-light engine.
    int selectEmitter(Pcg32& rng) const {
        if (emitters.size() <= 1) return 0;
        double u = rng.uniform();
        int lo = 0, hi = (int)emitterCdf.size() - 1;
        while (lo < hi) { int mid = (lo + hi) / 2; if (emitterCdf[mid] < u) lo = mid + 1; else hi = mid; }
        return lo;
    }

    // Reference radiance for the Whitted preview's flat ambient term (backward.h).
    // The geomWeight-weighted mean emitter radiance, expressed in exactly the units
    // an NEE connection carries (spd(lambda) * invPdfLambda(lambda)): for a single
    // light that product is emitG/geomWeight identically, independent of lambda, so
    // this is a wavelength-flat "one light's worth of radiance".
    //
    // Why it exists: this renderer works in absolute spectral radiance, where a
    // plausible fill level can be 1e13, so an ambient given as a raw radiance would
    // be unusable and scene-specific. Scaling by this makes `-ambient 0.1` mean
    // "fill the scene uniformly with a tenth of a light's own radiance" in ANY
    // scene. A key light usually subtends well under a steradian as seen from the
    // surfaces it lights, so useful values live in roughly 0.01 .. 0.3.
    //
    // A fire counts as a light of geometric weight 4 pi V^(2/3), V the box it emits in: its share of
    // camG (the camera's wavelength density, which includes the fires) is its power, 4 pi V meanKe
    // dLambda, so alone it gives meanKe dLambda V^(1/3) -- its glow seen across one chord of the box.
    double ambientRef() const {
        double wSum = 0.0;
        for (const auto& e : emitters) wSum += e.geomWeight();
        for (const auto& v : emissiveVolumes) {
            const Vec3 ext = v.bmax - v.bmin;
            const double s = std::cbrt(ext.x * ext.y * ext.z);
            wSum += 4.0 * PI * s * s;
        }
        return (wSum > 0.0) ? camG / wSum : 0.0;
    }

    // Per-lambda weight for the backward reference: emitG / g(lambda), i.e. the
    // reciprocal of the sampled wavelength pdf. Reduces to a single light's
    // emitIntegral once multiplied by that light's SPD(lambda).
    double invPdfLambda(double lambda) const {
        const double g = emitterG(lambda);
        return (g > 0.0) ? emitG / g : 0.0;
    }
    // The same for a draw from camSampler, the illuminant with the fires: camG / (g(lambda) +
    // fireG(lambda)). Without a fire it is invPdfLambda (camG is emitG, fireG 0).
    double camInvPdfLambda(double lambda) const {
        const double g = emitterG(lambda) + fireG(lambda);
        return (g > 0.0) ? camG / g : 0.0;
    }
    // The emitters' g(lambda) = sum geomWeight * SPD, with the glows' share (glowG): the density
    // emitSampler tabulates, evaluated directly (cheap: a few SPD evaluations).
    double emitterG(double lambda) const {
        double g = glowG(lambda);
        for (const auto& e : emitters) g += e.geomWeight() * e.spdFn(lambda);
        return g;
    }

    Bvh bvh;   // acceleration structure over tris (0..nTris) then spheres.

    // The same acceleration structure MINUS the hair fibers — the tree a `skipHair` query
    // traverses when a coat is being rendered as a medium (`-fur-volume` / the far `-fur-lod`
    // tier). Empty unless buildNoHairBvh() was called; `skipHair` then falls back to the leaf
    // test on `bvh`, which is correct but does not skip the traversal. `noHairPrim` maps a
    // leaf of this tree back to a GLOBAL prim index so both trees decode identically.
    Bvh bvhNoHair;
    std::vector<int> noHairPrim;

    // ---- Timed traversal (motion blur, ROADMAP 11) ----
    // `bvh` and `bvhNoHair` box every primitive where it sits at the frame's instant -- for a
    // moving scene exactly the tree the same scene held still would build -- so every query
    // without a time, and the GPU, walks them as before. A query WITH a time (g_motionU >= 0)
    // walks the same tree skipping the movers it holds at the instant, then the tree of the
    // moving ones for the path's time segment: each of motionSegments_ trees boxes a mover over
    // that stretch of the interval only, so a fast mover costs a ray near where it is then, not
    // along its whole sweep. movePrim maps their leaves back to global primitive numbers.
    static constexpr int kMaxMotionSegments = 16;
    int motionSegments_ = 0;
    std::vector<Bvh> bvhMove;
    std::vector<std::vector<int>> movePrim;
    bool timedQuery() const { return g_motionU >= 0.0 && !bvhMove.empty(); }
    int motionSegment() const {
        const int k = (int)(g_motionU * motionSegments_);
        return k < 0 ? 0 : (k >= motionSegments_ ? motionSegments_ - 1 : k);
    }
    // When the movers are most of the scene, walking `bvh` past their instant copies costs more
    // than a tree of the rest; then (only) a timed query walks bvhStill (and its no-hair twin).
    bool useStillTree_ = false;
    Bvh bvhStill, bvhStillNoHair;
    std::vector<int> stillPrim, stillNoHairPrim;
    void buildStillTree(bool noHair) {
        std::vector<Aabb> all, boxes;
        std::vector<int> allPrim;
        collectPrimBoxes(all, noHair, &allPrim);
        std::vector<int>& sp = noHair ? stillNoHairPrim : stillPrim;
        sp.clear();
        for (size_t i = 0; i < all.size(); ++i)
            if (!primMoves(allPrim[i])) { boxes.push_back(all[i]); sp.push_back(allPrim[i]); }
        Bvh& tree = noHair ? bvhStillNoHair : bvhStill;
        tree = Bvh{};
        tree.build(boxes);
    }
    // Whether global primitive `g` moves (has keys).
    bool primMoves(int g) const {
        return primMotion(g) >= 0 || (g < (int)tris.size() && tris[(size_t)g].vkeys >= 0);
    }
    // A deforming triangle's box over the stretch [ua, ub] of the interval: its corners at both
    // ends and at every key between (it moves linearly between keys), in its group as it stands at
    // the instant. In a moving group, `window` is the set's transforms bounding it over the stretch
    // (its blends at the ends and its keys between): at a time it is a blend of them applied to a
    // point of this box, so the box carried by each holds it (as an instance's box is carried).
    Aabb deformBox(const Tri& t, double ua, double ub, const std::vector<Affine>* window = nullptr) const {
        Aabb b;
        Vec3 p[3];
        for (double u : {ua, ub}) {
            deformedCorners(t, u, p, nullptr, /*carried*/false);
            for (const Vec3& v : p) b.expand(v);
        }
        for (int k = 1; k + 1 < t.vkeyCount; ++k) {
            const double tk = (double)k / (double)(t.vkeyCount - 1);
            if (tk > ua && tk < ub)
                for (int c = 0; c < 3; ++c) b.expand(vertexKeys[(size_t)t.vkeys + (size_t)k * 6 + (size_t)c]);
        }
        if (!window) return b;
        Aabb moved;
        for (const Affine& D : *window) expandCarried(moved, b, D);
        return moved;
    }
    // Global primitive `g`'s motion set, or -1.
    int primMotion(int g) const {
        if (g < (int)tris.size()) return tris[(size_t)g].motion;
        g -= (int)tris.size();
        if (g < (int)spheres.size()) return spheres[(size_t)g].motion;
        g -= (int)spheres.size();
        if (g < (int)implicits.size()) return implicits[(size_t)g].motion;
        g -= (int)implicits.size();
        if (g < (int)curveSegs.size()) return curveSegs[(size_t)g].motion;
        g -= (int)curveSegs.size();
        return g < (int)instances.size() ? instances[(size_t)g].motion : -1;
    }
    // The nearest-hit walk every world query makes: leaf(globalPrim, tMax&) as Bvh::traverseClosest.
    template <class LeafFn>
    void traverseWorldClosest(const Ray& r, double tmin, double& tMax, LeafFn&& leaf,
                              TraversalStats* stats, bool skipHair) const {
        if (timedQuery()) {
            const bool nh = skipHair && hasNoHairBvh();
            const auto still = [&](int g, double& tm) { if (!primMoves(g)) leaf(g, tm); };
            if (useStillTree_) {
                const Bvh& t = nh ? bvhStillNoHair : bvhStill;
                const std::vector<int>& sp = nh ? stillNoHairPrim : stillPrim;
                t.traverseClosest(r, tmin, tMax, [&](int lp, double& tm) { leaf(sp[lp], tm); }, stats);
            } else if (nh) {
                bvhNoHair.traverseClosest(r, tmin, tMax,
                    [&](int lp, double& tm) { still(noHairPrim[lp], tm); }, stats);
            } else {
                bvh.traverseClosest(r, tmin, tMax, still, stats);
            }
            const int k = motionSegment();
            const std::vector<int>& mp = movePrim[(size_t)k];
            bvhMove[(size_t)k].traverseClosest(r, tmin, tMax,
                                               [&](int lp, double& tm) { leaf(mp[lp], tm); }, stats);
            return;
        }
        if (skipHair && hasNoHairBvh())
            bvhNoHair.traverseClosest(r, tmin, tMax,
                [&](int lp, double& tm) { leaf(noHairPrim[lp], tm); }, stats);
        else
            bvh.traverseClosest(r, tmin, tMax, leaf, stats);
    }
    // The any-hit walk: leaf(globalPrim) -> blocked, as Bvh::traverseAny.
    template <class LeafFn>
    bool traverseWorldAny(const Ray& r, double tmin, double tMax, LeafFn&& leaf,
                          bool skipHair = false) const {
        if (timedQuery()) {
            const bool nh = skipHair && hasNoHairBvh();
            const auto still = [&](int g) { return !primMoves(g) && leaf(g); };
            bool hit;
            if (useStillTree_) {
                const Bvh& t = nh ? bvhStillNoHair : bvhStill;
                const std::vector<int>& sp = nh ? stillNoHairPrim : stillPrim;
                hit = t.traverseAny(r, tmin, tMax, [&](int lp) { return leaf(sp[lp]); });
            } else {
                hit = nh ? bvhNoHair.traverseAny(r, tmin, tMax, [&](int lp) { return still(noHairPrim[lp]); })
                         : bvh.traverseAny(r, tmin, tMax, still);
            }
            if (hit) return true;
            const int k = motionSegment();
            const std::vector<int>& mp = movePrim[(size_t)k];
            return bvhMove[(size_t)k].traverseAny(r, tmin, tMax, [&](int lp) { return leaf(mp[lp]); });
        }
        if (skipHair && hasNoHairBvh())
            return bvhNoHair.traverseAny(r, tmin, tMax, [&](int lp) { return leaf(noHairPrim[lp]); });
        return bvh.traverseAny(r, tmin, tMax, leaf);
    }
    // The moving isosurfaces, curve segments and instances: their global numbers and their boxes at the
    // instant, which moverBoxes carries by each transform (its eight corners: an affine image of the box
    // holds the moved shape).
    void movingOthers(std::vector<int>& others, std::vector<Aabb>& otherBox) const {
        others.clear();
        otherBox.clear();
        const int nTS = (int)(tris.size() + spheres.size());
        for (int g = nTS; g < (int)(tris.size() + spheres.size() + implicits.size() + curveSegs.size() +
                                    instances.size()); ++g)
            if (primMotion(g) >= 0) { others.push_back(g); otherBox.push_back(otherPrimBox(g)); }
    }
    // The movers' boxes over the stretch [ua, ub] of the interval -- each holding its primitive wherever it
    // is in that stretch -- in `boxes`, their global numbers in `prims`: the moving and deforming triangles,
    // the moving spheres, then `others` (movingOthers', with their instant boxes `otherBox`). Each set's
    // transforms over the stretch -- the blends at its two ends and the keys inside it, which bound it there
    // since it moves linearly between keys -- are gathered once, not per primitive. The segment trees'
    // (buildMoveTrees, a stretch each), and the OptiX render build's (the whole interval).
    void moverBoxes(double ua, double ub, const std::vector<int>& others, const std::vector<Aabb>& otherBox,
                    std::vector<Aabb>& boxes, std::vector<int>& prims) const {
        const int nT = (int)tris.size(), nS = (int)spheres.size();
        const double pad = 1e-6;   // as collectPrimBoxes pads a triangle
        std::vector<std::vector<Affine>> windows(motionSets.size());
        for (size_t set = 0; set < motionSets.size(); ++set) {
            std::vector<Affine>& w = windows[set];
            w.push_back(motionAt((int)set, ua));
            w.push_back(motionAt((int)set, ub));
            const MotionKeys& mk = motionSets[set];
            for (int j = 0; j < mk.keys; ++j) {
                const double t = motionT[(size_t)(mk.first + j)];
                if (t > ua && t < ub) w.push_back(motionXf[(size_t)(mk.first + j)]);
            }
        }
        boxes.clear();
        prims.clear();
        for (int i = 0; i < nT; ++i) {
            const Tri& t = tris[(size_t)i];
            if (t.motion < 0 && t.vkeys < 0) continue;
            Aabb b;
            if (t.vkeys >= 0) b = deformBox(t, ua, ub, t.motion >= 0 ? &windows[(size_t)t.motion] : nullptr);
            else
                for (const Affine& D : windows[(size_t)t.motion]) {
                    b.expand(D.apply(t.v0)); b.expand(D.apply(t.v1)); b.expand(D.apply(t.v2));
                }
            b.lo = b.lo - Vec3{pad, pad, pad}; b.hi = b.hi + Vec3{pad, pad, pad};
            boxes.push_back(b); prims.push_back(i);
        }
        for (int i = 0; i < nS; ++i) {
            const Sphere& sp = spheres[(size_t)i];
            if (sp.motion < 0) continue;
            Aabb b;
            for (const Affine& D : windows[(size_t)sp.motion]) {
                bool nonUniform = false;
                const Vec3 c = D.apply(sp.c);
                const double rr = sp.r * D.uniformScale(nonUniform);
                b.expand(c - Vec3{rr, rr, rr}); b.expand(c + Vec3{rr, rr, rr});
            }
            boxes.push_back(b); prims.push_back(nT + i);
        }
        for (size_t j = 0; j < others.size(); ++j) {
            Aabb b;
            for (const Affine& D : windows[(size_t)primMotion(others[j])]) expandCarried(b, otherBox[j], D);
            boxes.push_back(b); prims.push_back(others[j]);
        }
    }
    // The moving trees, a segment of the interval each, its movers boxed over it (moverBoxes). The segment count
    // follows how far the movers travel: a sample of them, each one's sweep against its own size, up to
    // kMaxMotionSegments (a slow drift needs one, a spinning wheel all of them).
    void buildMoveTrees() {
        const int nT = (int)tris.size(), nS = (int)spheres.size();
        std::vector<int> others;
        std::vector<Aabb> otherBox;
        movingOthers(others, otherBox);
        double ratio = 1.0;
        {
            int movT = 0, movS = 0;
            for (const Tri& t : tris) movT += (t.motion >= 0 || t.vkeys >= 0);
            for (const Sphere& sp : spheres) movS += (sp.motion >= 0);
            const int strideO = std::max(1, (int)others.size() / 2048);
            for (size_t j = 0; j < others.size(); j += (size_t)strideO) {
                const Aabb& still = otherBox[j];
                const MotionKeys& mk = motionSets[(size_t)primMotion(others[j])];
                Aabb sweep;
                for (int k = 0; k < mk.keys; ++k) expandCarried(sweep, still, motionXf[(size_t)(mk.first + k)]);
                const double size = length(still.hi - still.lo);
                if (size > 1e-9) ratio = std::max(ratio, std::min(length(sweep.hi - sweep.lo) / size, 1e6));
            }
            const int strideT = std::max(1, movT / 2048), strideS = std::max(1, movS / 2048);
            int seen = 0;
            for (int i = 0; i < nT; ++i) {
                const Tri& t = tris[(size_t)i];
                if ((t.motion < 0 && t.vkeys < 0) || (seen++ % strideT) != 0) continue;
                Aabb still, sweep;
                still.expand(t.v0); still.expand(t.v1); still.expand(t.v2);
                if (t.vkeys >= 0) {
                    std::vector<Affine> all;
                    if (t.motion >= 0) {
                        const MotionKeys& mk = motionSets[(size_t)t.motion];
                        all.assign(motionXf.begin() + mk.first, motionXf.begin() + mk.first + mk.keys);
                    }
                    sweep = deformBox(t, 0.0, 1.0, t.motion >= 0 ? &all : nullptr);
                } else {
                    const MotionKeys& mk = motionSets[(size_t)t.motion];
                    for (int k = 0; k < mk.keys; ++k) {
                        const Affine& D = motionXf[(size_t)(mk.first + k)];
                        sweep.expand(D.apply(t.v0)); sweep.expand(D.apply(t.v1)); sweep.expand(D.apply(t.v2));
                    }
                }
                const double size = length(still.hi - still.lo);
                if (size > 1e-9) ratio = std::max(ratio, std::min(length(sweep.hi - sweep.lo) / size, 1e6));
            }
            seen = 0;
            for (int i = 0; i < nS; ++i) {
                const Sphere& sp = spheres[(size_t)i];
                if (sp.motion < 0 || (seen++ % strideS) != 0) continue;
                const MotionKeys& mk = motionSets[(size_t)sp.motion];
                Aabb sweep;
                for (int k = 0; k < mk.keys; ++k) sweep.expand(motionXf[(size_t)(mk.first + k)].apply(sp.c));
                if (sp.r > 1e-9)
                    ratio = std::max(ratio, std::min((length(sweep.hi - sweep.lo) + 2.0 * sp.r) / (2.0 * sp.r), 1e6));
            }
            useStillTree_ = 2 * ((size_t)(movT + movS) + others.size()) >
                            tris.size() + spheres.size() + implicits.size() + curveSegs.size() +
                            instances.size();
        }
        motionSegments_ = (int)std::min(std::ceil(ratio), (double)kMaxMotionSegments);
        if (useStillTree_) buildStillTree(false);
        bvhMove.assign((size_t)motionSegments_, Bvh{});
        movePrim.assign((size_t)motionSegments_, {});
        std::vector<Aabb> boxes;
        for (int k = 0; k < motionSegments_; ++k) {
            const double ua = (double)k / motionSegments_, ub = (double)(k + 1) / motionSegments_;
            moverBoxes(ua, ub, others, otherBox, boxes, movePrim[(size_t)k]);
            bvhMove[(size_t)k].build(boxes);
        }
    }

    // World bounds of geometry that was DELETED before the tree was built (dropHairCurves).
    // The scene bounding sphere is derived from the BVH root box, which sizes environment
    // photon emission — so without this a coat replaced by a medium would shrink the sphere
    // to the shaved animal and change the image. Unioned back in by build(). Empty (lo>hi)
    // when nothing was dropped, which is the overwhelming majority of scenes.
    Aabb droppedBounds;

    // PROBE-SOLID-SIDE: mark the triangles that bound a closed solid (watertight::markSolidFaces), so a
    // ray can tell inside a solid from outside off the side it meets a face from (Hit::solid): the
    // footprint probes of modes M, S, J and U, and enclosureAt. Each mesh object by itself, an asset's
    // once however many instances place it; then the triangles no mesh object holds -- quads, a
    // light's own surface -- as pools, in which a box of six quads meeting edge to edge is a closed
    // piece as a mesh is: one per solid a walk can be inside (encSolidOf), so the faces of a water
    // volume or a glass box are a piece of their own whatever they touch, then one of all the rest
    // and of those that did not close alone. (A sphere's hit says it is solid itself.) Also each
    // isosurface's side, and the world boxes of the solids light does not pass (solidNear). The full
    // pass also closes a world mesh object or loose piece open along a planar rim that rests on another
    // face, for the probes alone (watertight's capOk; Tri::solidFace 3 and 4; PROBE-PARITY-LIMITS), and an
    // asset's such piece under each instance that places it resting (MeshInstance::capMask).
    // `enclosuresOnly`: only what enclosureAt reads -- the pieces holding a material a walk can be
    // inside, and the isosurfaces' sides -- which is what build() asks for, the rest left to the full
    // pass a footprint needs. Once a build each: a repeated call returns the first's counts.
    // `instCaps`: the asset pieces capped under an instance that places them resting (MeshInstance::capMask).
    struct SolidMarks { size_t seen = 0, solid = 0, isoSolid = 0, instCaps = 0; double ms = 0.0; };
    SolidMarks solidMarks;
    uint64_t solidMarksBuild = 0;       // the buildCount the full pass last ran at (0: never)
    uint64_t enclosureMarksBuild = 0;   // ... and the enclosuresOnly one
    const SolidMarks& markSolidFaces(bool enclosuresOnly = false) {
        if (buildCount != 0 && solidMarksBuild == buildCount) return solidMarks;
        if (buildCount != 0 && enclosuresOnly && enclosureMarksBuild == buildCount) return solidMarks;
        const auto t0 = std::chrono::steady_clock::now();
        SolidMarks sm;
        const auto solidOf = [&](int m) {
            return (m >= 0 && (size_t)m < encSolidOf.size()) ? encSolidOf[(size_t)m] : -1;
        };
        const auto holdsEnterable = [&](const Tri* t, size_t n) {
            for (size_t i = 0; i < n; ++i) if (solidOf(t[i].matId) >= 0) return true;
            return false;
        };
        std::vector<char> done(blasList.size(), 0), held(tris.size(), 0);
        // The assets an instance places with a material a walk can be inside, whatever their own.
        std::vector<char> placedEnterable(blasList.size(), 0);
        if (enclosuresOnly)
            for (const MeshInstance& in : instances)
                if (in.blasId >= 0 && in.blasId < (int)blasList.size() && solidOf(in.matOverride) >= 0)
                    placedEnterable[(size_t)in.blasId] = 1;
        // Each closed piece's bounds, for the boxes below: per asset, in its own frame, and in the world.
        std::vector<std::vector<watertight::PieceBox>> blasPieces(blasList.size());
        std::vector<watertight::PieceBox> worldPieces;
        // A closed piece holding an enterable solid's faces bounds that solid on all its faces
        // (Tri::boundsSolid): a pool's walls under a water surface of one quad bound the water too.
        // `faceAt(i)` the i-th face of the call that filled `pieceOf`.
        std::vector<int> pieceOf;
        std::unordered_map<int, int> pieceSolid;
        const auto bound = [&](const auto& faceAt, size_t nf) {
            pieceSolid.clear();
            for (size_t i = 0; i < nf; ++i) {
                Tri& t = faceAt(i);
                t.boundsSolid = -1;
                const int sid = solidOf(t.matId);
                if (pieceOf[i] >= 0 && sid >= 0) pieceSolid.emplace(pieceOf[i], sid);
            }
            if (pieceSolid.empty()) return;
            for (size_t i = 0; i < nf; ++i) {
                if (pieceOf[i] < 0) continue;
                const auto it = pieceSolid.find(pieceOf[i]);
                if (it != pieceSolid.end()) faceAt(i).boundsSolid = (short)(it->second <= 32767 ? it->second : -1);
            }
        };
        for (Tri& t : tris) t.boundsSolid = -1;   // (an asset's are its own, set where it is marked)
        // Whether faces other than the piece's own (`own`) hold up every loop of its rim (watertight::CapLoop)
        // placed by D (the loops' space to the world's; its inverse carries a hit back to be told the
        // piece's own): the identity for a world piece, an instance's toWorld for an asset's. At each of a
        // loop's points a short ray along its normal from either side, from d beyond its slack -- d a
        // thousandth of its reach, ten `eps` at least -- meets a face within 0.5 d + slack of the point (5e-4
        // of the reach for a planar loop), and at each of its touch points (`rim`) within 0.5 d + 0.02 slack,
        // the loop touching the face there: a base notched or rocking on uneven ground, hovering between
        // the corners it stands on, does not rest. The rays pass the piece's own faces, from both sides, so
        // of a coincident pair -- a statue's flange on the ground -- the side that meets the covering face
        // first finds it, whichever the other returns. Reach and slack are the world's:
        // the reach to the farthest corner's image, the slack along the normal's. A mover (`motion` its
        // set) rests where any of its keys places it, each asked at that key's time, D its transform from
        // the instant; the probes' low leg decides every other time.
        using OwnFn = std::function<bool(const Vec3&, double)>;
        const auto restsAt = [&](const std::vector<watertight::CapLoop>& loops, const OwnFn& own, const Affine& D) {
            const Affine Dinv = D.inverse();
            for (const watertight::CapLoop& L : loops) {
                const Vec3 nk = normalize(D.applyCofactor(L.nrm));
                const double reach = length(D.apply(L.farthest) - D.apply(L.c));
                const double slack = L.slack * std::fabs(dot(D.applyDir(L.nrm), nk));
                const double d = std::max(1e-3 * reach, 10.0 * eps), w = d + slack;
                const double onR = std::max(1e-6 * reach, 10.0 * eps);
                // Whether a face not the piece's lies within `win` of q0 (the loops' space).
                const auto meet = [&](const Vec3& q0, double win) {
                    const Vec3 q = D.apply(q0);
                    for (int side = 0; side < 2; ++side) {
                        const Vec3 dir = nk * (side ? 1.0 : -1.0);
                        double t0 = 0.0;   // from q - dir * w, how far the ray has come
                        for (int k = 0; k < 8; ++k) {
                            const Hit h = closestHit(Ray{q - dir * (w - t0), dir}, eps, nullptr, false, false, 2.0 * w - t0);
                            if (!h.valid) break;
                            t0 += h.t;
                            if (t0 > w + win) break;
                            if (t0 >= w - win && !own(Dinv.apply(h.p), onR)) return true;
                        }
                    }
                    return false;
                };
                // A point on the piece itself, to the world's rounding, asks nothing (watertight dropped
                // those within a millionth of the reach in the piece's own space).
                int asked = 0;
                for (const Vec3& q0 : L.pts) {
                    if (own(q0, onR)) continue;
                    if (!meet(q0, 0.5 * d + slack)) return false;
                    ++asked;
                }
                if (asked == 0) return false;   // all on the piece: nothing shows it rests on anything
                for (const Vec3& q0 : L.rim)
                    if (!own(q0, onR) && !meet(q0, 0.5 * d + 0.02 * slack)) return false;
            }
            return true;
        };
        // At the placement `place` (as restsAt's D), or for a mover each of its keys' composed with it.
        const auto restsMoving = [&](const std::vector<watertight::CapLoop>& loops, const OwnFn& own, int motion,
                                     const Affine& place) {
            if (motion < 0 || (size_t)motion >= motionSets.size()) return restsAt(loops, own, place);
            const MotionKeys& mk = motionSets[(size_t)motion];
            for (int k = 0; k < mk.keys; ++k) {
                const MotionTimeScope atKey(motionT[(size_t)(mk.first + k)]);
                if (restsAt(loops, own, motionXf[(size_t)(mk.first + k)].compose(place))) return true;
            }
            return false;
        };
        const watertight::CapOk capOk = [&](const std::vector<watertight::CapLoop>& loops, const OwnFn& own,
                                            int motion) {
            return restsMoving(loops, own, motion, Affine::identity());
        };
        // An asset's pieces a cap would close, by asset (its pass alone).
        std::vector<std::vector<watertight::CapCand>> blasCands(enclosuresOnly ? 0 : blasList.size());
        const watertight::CapOk* cap = enclosuresOnly ? nullptr : &capOk;
        for (const MeshGroup& g : meshGroups) {
            if (g.shapeOnly) continue;
            if (g.blasId >= 0 && g.blasId < (int)blasList.size()) {
                if (done[(size_t)g.blasId]) continue;
                std::vector<Tri>& tr = blasList[(size_t)g.blasId].tris;
                if (enclosuresOnly && !placedEnterable[(size_t)g.blasId] && !holdsEnterable(tr.data(), tr.size())) {
                    for (Tri& t : tr) t.boundsSolid = -1;     // (no solid now: a rebuild's earlier marks go)
                    continue;
                }
                done[(size_t)g.blasId] = 1;
                sm.solid += watertight::markSolidFaces(tr.data(), tr.size(), &blasPieces[(size_t)g.blasId], &pieceOf,
                                                       nullptr, enclosuresOnly ? nullptr : &blasCands[(size_t)g.blasId]);
                bound([&](size_t i) -> Tri& { return tr[i]; }, tr.size());
                sm.seen += tr.size();
            } else if (g.triStart + g.triCount <= tris.size()) {
                std::fill(held.begin() + (std::ptrdiff_t)g.triStart,
                          held.begin() + (std::ptrdiff_t)(g.triStart + g.triCount), (char)1);
                if (enclosuresOnly && !holdsEnterable(tris.data() + g.triStart, g.triCount)) continue;
                sm.solid += watertight::markSolidFaces(tris.data() + g.triStart, g.triCount, &worldPieces, &pieceOf, cap);
                bound([&](size_t i) -> Tri& { return tris[g.triStart + i]; }, g.triCount);
                sm.seen += g.triCount;
            }
        }
        // The loose faces: each enterable solid's as a pool of its own first, so they close whatever
        // quads they touch; then every face left -- the rest of the scene's, and a solid's that did
        // not close alone (a water surface closed by a pool's walls) -- as one pool.
        std::map<int, std::vector<Tri*>> looseBySolid;
        std::vector<Tri*> rest;
        for (size_t i = 0; i < tris.size(); ++i) {
            if (held[i]) continue;
            const int sid = solidOf(tris[i].matId);
            (sid >= 0 ? looseBySolid[sid] : rest).push_back(&tris[i]);
        }
        size_t openSolid = 0;   // an enterable solid's faces left open by their own pool
        for (auto& [sid, pool] : looseBySolid) {
            sm.solid += watertight::markSolidFaces(pool.data(), pool.size(), &worldPieces, &pieceOf);
            bound([&](size_t i) -> Tri& { return *pool[i]; }, pool.size());
            sm.seen += pool.size();
            for (Tri* t : pool)
                if (!t->solidFace) { rest.push_back(t); ++openSolid; }
        }
        if (!enclosuresOnly || openSolid) {
            sm.solid += watertight::markSolidFaces(rest.data(), rest.size(), &worldPieces, &pieceOf, cap);
            bound([&](size_t i) -> Tri& { return *rest[i]; }, rest.size());
            sm.seen += rest.size() - openSolid;
        }
        // An isosurface bounds a closed solid unless an `open` expression's surface may end at its
        // container (Implicit::solidSide).
        for (Implicit& im : implicits) {
            im.solidSide = im.capped || !fieldHasExpr(im.nodes);
            sm.isoSolid += im.solidSide ? 1 : 0;
        }
        if (enclosuresOnly) {
            enclosureMarksBuild = buildCount;
            return solidMarks;
        }
        // Each instance asks its asset's candidates where it places them, a moving one at each of its
        // keys -- the instances in parallel, each writing its own mask. `own`'s rounding radius goes into
        // the asset's space by the instance's mean linear scale.
        std::vector<uint64_t> masks(instances.size(), 0);   // set after: other workers' hits read capMask
        for (MeshInstance& inst : instances) inst.capMask = 0;
        ft::parallelForAll(instances.size(), 1, [&](size_t ii) {
            const MeshInstance& inst = instances[ii];
            if (inst.blasId < 0 || inst.blasId >= (int)blasCands.size()) return;
            const std::vector<watertight::CapCand>& cc = blasCands[(size_t)inst.blasId];
            const std::vector<Tri>& bt = blasList[(size_t)inst.blasId].tris;
            const double s = inst.curvScale > 0.0 ? 1.0 / inst.curvScale : 1.0;
            for (size_t k = 0; k < cc.size(); ++k) {
                const watertight::CapCand& c = cc[k];
                const OwnFn own = [&](const Vec3& x, double rad) {
                    return c.own.onPiece([&](size_t i) -> const Tri& { return bt[i]; }, x, rad / s);
                };
                if (restsMoving(c.loops, own, inst.motion, inst.toWorld)) masks[ii] |= 1ull << k;
            }
        });
        for (size_t ii = 0; ii < instances.size(); ++ii) {
            instances[ii].capMask = masks[ii];
            for (uint64_t m = masks[ii]; m; m &= m - 1) ++sm.instCaps;
        }
        // The solids' world boxes (solidNear), those a footprint's segment can meet: every sphere,
        // closed isosurface and closed piece light does not pass (a piece by one of its faces'
        // material) -- an asset's under each instance that places it.
        const auto opaqueMat = [&](int matId) {
            return !(matId >= 0 && matId < (int)mats.size() && passesLight(*this, mats[(size_t)matId]));
        };
        std::vector<Aabb> boxes;
        std::vector<uint32_t> nearIdx;                           // solidNearIdx and solidNearSpan, in step
        std::vector<std::pair<uint32_t, uint32_t>> nearSpan;
        // A box, and the faces that decide for it -- world triangles, by their index in `tris` -- or none.
        const auto addBox = [&](const Aabb& b, const std::vector<const Tri*>* faces) {
            boxes.push_back(b);
            const uint32_t at0 = (uint32_t)nearIdx.size();
            bool all = faces && !faces->empty();
            for (size_t f = 0; all && f < faces->size(); ++f)
                all = (*faces)[f] >= tris.data() && (*faces)[f] < tris.data() + tris.size();
            if (all)
                for (const Tri* t : *faces) nearIdx.push_back((uint32_t)(t - tris.data()));
            nearSpan.emplace_back(at0, (uint32_t)nearIdx.size() - at0);
        };
        for (const Implicit& im : implicits)
            if (im.solidSide && opaqueMat(im.matId)) addBox(im.bounds, nullptr);
        for (const Sphere& sp : spheres) {
            if (!opaqueMat(sp.matId)) continue;
            Aabb b;
            b.expand(sp.c - Vec3(sp.r, sp.r, sp.r));
            b.expand(sp.c + Vec3(sp.r, sp.r, sp.r));
            addBox(b, nullptr);
        }
        for (const watertight::PieceBox& pb : worldPieces) {
            if (!opaqueMat(pb.matId)) continue;
            Aabb b;
            b.expand(pb.lo);
            b.expand(pb.hi);
            addBox(b, &pb.faces);
        }
        for (const MeshInstance& inst : instances) {
            if (inst.blasId < 0 || inst.blasId >= (int)blasPieces.size()) continue;
            for (const watertight::PieceBox& lb : blasPieces[(size_t)inst.blasId]) {
                if (!opaqueMat(inst.matOverride >= 0 ? inst.matOverride : lb.matId)) continue;
                if (lb.cand >= 0 && !((inst.capMask >> lb.cand) & 1ull)) continue;   // not capped there
                Aabb b;
                for (int c = 0; c < 8; ++c)
                    b.expand(inst.toWorld.apply(Vec3((c & 1) ? lb.hi.x : lb.lo.x, (c & 2) ? lb.hi.y : lb.lo.y,
                                                     (c & 4) ? lb.hi.z : lb.lo.z)));
                addBox(b, nullptr);
            }
        }
        solidBoundsBvh.build(boxes);
        solidNearIdx = std::move(nearIdx);
        solidNearSpan = std::move(nearSpan);
        solidBoundsKnown = !hasMotion();
        sm.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        solidMarks = sm;
        solidMarksBuild = enclosureMarksBuild = buildCount;
        return solidMarks;
    }

    // ---- BIRTH-EMPTY-STACK: the solids a light's walks are born inside ----------------------------
    // A walk keeps the dielectric solids it is inside on a MediumStack, pushing a solid as it enters
    // and popping it as it leaves; one born inside a solid -- a lamp in a coloured glass globe, a fire
    // in a lantern, a light in a pool -- must start with it there, or it carries no absorption to the
    // first wall and refracts out into "air" whatever encloses the solid.
    //
    // enclosureAt(p): the solids containing p, outermost first (as a walk coming in would have pushed
    // them). Three rays from p, in fixed directions none of a scene's axes; along each, the faces of
    // every closed solid a walk goes inside (encSolidOf) say whether p is inside that solid, by the side
    // a walk reads at a face (interfaceStep's `entering`): met from behind, the ray leaves the solid
    // there, met from in front it enters. p is inside when the ray, on its way out of the scene, leaves
    // the solid more often than it enters it -- so a walk born at p starts with the stack one coming in
    // would have, a hollow shell's cavity is outside it, and a box wound inside out (whose faces the
    // walks read backwards) holds nothing, neither inside it nor in front of it. A ray that has not
    // left the scene after 64 surfaces reads the first face it met instead. A solid counts when two of
    // the three rays agree, so one ray grazing an edge cannot decide. An open sheet -- a pane of one
    // quad, a mesh with holes -- bounds no inside (markSolidFaces leaves its faces unmarked: Hit::solid
    // 0), so it encloses nothing, nor does a strand (the rays pass every curve). The first
    // kEnclosureMax solids a ray meets are kept. Order: by the distance at which the ray first meets
    // each, farthest (outermost) first. Device twin dEnclosureAt.
    static constexpr int kEnclosureMax = 8;
    MediumStack enclosureAt(const Vec3& p) const {
        static const Vec3 kDirs[3] = {normalize(Vec3{0.267261, 0.534522, 0.801784}),
                                      normalize(Vec3{-0.693889, 0.191741, -0.694108}),
                                      normalize(Vec3{0.401842, -0.887563, 0.225382})};
        // `net`: the times the ray left the solid less the times it entered it.
        struct Seen { int solid; int pri; double t; bool inside; int net; };
        Seen seen[3][kEnclosureMax];
        int nSeen[3] = {0, 0, 0};
        const double probeEps = 1e-7 * (1.0 + std::max(std::fabs(p.x), std::max(std::fabs(p.y), std::fabs(p.z))));
        for (int k = 0; k < 3; ++k) {
            Ray r{p, kDirs[k]};
            double tAcc = 0.0;
            bool left = false;   // the ray left the scene: the counts are complete
            for (int surfaces = 0; surfaces < 64; ++surfaces) {
                const Hit h = closestHit(r, probeEps, nullptr, false, false, DBL_MAX, /*skipCurves=*/true);
                if (!h.valid) { left = true; break; }
                tAcc += h.t;
                // The face's own material's solid, else the one its closed piece bounds (a pool's wall).
                int si = (h.matId >= 0 && (size_t)h.matId < encSolidOf.size()) ? encSolidOf[(size_t)h.matId] : -1;
                if (si < 0) si = h.boundsSolid;
                if (si >= 0 && (h.solid == 1 || h.solid == -1)) {   // a probe-only side (+-2) closes nothing
                    const bool behind = dot(kDirs[k], h.ng) > 0.0;
                    int at = -1;
                    for (int i = 0; i < nSeen[k]; ++i) if (seen[k][i].solid == si) at = i;
                    if (at < 0 && nSeen[k] < kEnclosureMax) {
                        at = nSeen[k]++;
                        seen[k][at] = Seen{si, mats[(size_t)si].priority, tAcc, behind, 0};
                    }
                    if (at >= 0) seen[k][at].net += behind ? 1 : -1;
                }
                r = Ray{h.p, kDirs[k]};
            }
            if (left)
                for (int i = 0; i < nSeen[k]; ++i) seen[k][i].inside = seen[k][i].net > 0;
        }
        Seen in[kEnclosureMax];
        int nIn = 0;
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < nSeen[k]; ++i) {
                const Seen& c = seen[k][i];
                if (!c.inside) continue;
                bool dup = false;
                for (int j = 0; j < nIn; ++j) dup = dup || in[j].solid == c.solid;
                if (dup) continue;
                int votes = 0;
                double tMax = 0.0;
                for (int kk = 0; kk < 3; ++kk)
                    for (int j = 0; j < nSeen[kk]; ++j)
                        if (seen[kk][j].solid == c.solid && seen[kk][j].inside) {
                            ++votes;
                            tMax = std::max(tMax, seen[kk][j].t);
                        }
                if (votes >= 2 && nIn < kEnclosureMax) in[nIn++] = Seen{c.solid, c.pri, tMax, true};
            }
        std::sort(in, in + nIn, [](const Seen& a, const Seen& b) { return a.t > b.t; });
        MediumStack stk;
        for (int i = 0; i < nIn; ++i) stk.push(in[i].solid, in[i].pri);
        return stk;
    }
    // By material: the solid a walk that went inside a surface of it holds on its stack -- the
    // material's original (Material::solidId) for a dielectric or a clear coating
    // (enterableSolidMat), a mix's first such part's for a mix (its walks enter the part it
    // resolves to) -- or -1. Filled by buildEnclosures; anyEnterable says whether any is not -1.
    std::vector<int> encSolidOf;
    // Per emitter (index into `emitters`) and per emissive volume: the stack their births start with
    // when it is the same over the whole light (`...Uniform`), probed at a few of its points just off
    // its emitting face; where it is not (a light straddling a solid's boundary), each birth asks
    // enclosureAt itself (birthStack). A sun or an environment is born outside everything.
    std::vector<MediumStack> emitterEnclosure, fireEnclosure;
    std::vector<char> emitterEnclosureUniform, fireEnclosureUniform;
    static bool sameStack(const MediumStack& a, const MediumStack& b) {
        if (a.n != b.n) return false;
        for (int i = 0; i < a.n; ++i)
            if (a.matIdx[i] != b.matIdx[i] || a.pri[i] != b.pri[i]) return false;
        return true;
    }
    void buildEnclosures() {
        emitterEnclosure.assign(emitters.size(), MediumStack{});
        emitterEnclosureUniform.assign(emitters.size(), 1);
        fireEnclosure.assign(emissiveVolumes.size(), MediumStack{});
        fireEnclosureUniform.assign(emissiveVolumes.size(), 1);
        encSolidOf.assign(mats.size(), -1);
        anyEnterable = false;
        for (size_t i = 0; i < mats.size(); ++i) {
            const Material& m = mats[i];
            if (enterableSolidMat(m)) encSolidOf[i] = m.solidId((int)i);
            else if (m.type == MatType::Mix)
                for (int c : m.mixChildren)
                    if (c >= 0 && (size_t)c < mats.size() && enterableSolidMat(mats[(size_t)c])) {
                        encSolidOf[i] = mats[(size_t)c].solidId(c);
                        break;
                    }
            anyEnterable = anyEnterable || encSolidOf[i] >= 0;
        }
        if (!anyEnterable) return;                  // nothing to be born inside: every stack empty
        markSolidFaces(/*enclosuresOnly=*/true);    // which faces bound a closed solid (Hit::solid)
        std::vector<Vec3> pts;
        auto settle = [&](MediumStack& out, char& uniform) {
            for (size_t i = 0; i < pts.size(); ++i) {
                const MediumStack e = enclosureAt(pts[i]);
                if (i == 0) out = e;
                else if (!sameStack(out, e)) { uniform = 0; return; }
            }
        };
        for (size_t ei = 0; ei < emitters.size(); ++ei) {
            const Emitter& e = emitters[ei];
            pts.clear();
            const double off = 1e-5 * (1.0 + std::max(std::fabs(e.origin.x),
                                                      std::max(std::fabs(e.origin.y), std::fabs(e.origin.z))));
            switch (e.shape) {
                case EmitterShape::Quad: {
                    // The emitting side: the patch's own orientation (a leaning `normal` aims it).
                    const Vec3 nrm = normalize(length(e.nGeom) > 0.0 ? e.nGeom : e.normal);
                    static const double kAB[5][2] = {{0.5, 0.5}, {0.1, 0.1}, {0.9, 0.1}, {0.1, 0.9}, {0.9, 0.9}};
                    for (const auto& ab : kAB) pts.push_back(e.origin + e.u * ab[0] + e.v * ab[1] + nrm * off);
                    break;
                }
                case EmitterShape::Sphere:
                    for (const Vec3& d : {Vec3{1, 0, 0}, Vec3{-1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, -1, 0},
                                          Vec3{0, 0, 1}, Vec3{0, 0, -1}})
                        pts.push_back(e.origin + d * (e.radius + off));
                    break;
                case EmitterShape::Mesh: {
                    const size_t n = e.meshTris.size();
                    for (size_t k : {(size_t)0, n / 4, n / 2, (3 * n) / 4, n ? n - 1 : 0}) {
                        if (k >= n) continue;
                        const EmitTri& t = e.meshTris[k];
                        pts.push_back(t.v0 + (t.e1 + t.e2) * (1.0 / 3.0) + normalize(t.nrm) * off);
                    }
                    break;
                }
                case EmitterShape::Cylinder: {
                    // Just off its wall, around it at three heights (`u` and `normal` are its radial
                    // frame, `v` its axis), and off each cap it has.
                    for (double a : {0.1, 0.5, 0.9})
                        for (int q = 0; q < 4; ++q) {
                            const double phi = 0.5 * PI * q;
                            const Vec3 rad = e.u * std::cos(phi) + e.normal * std::sin(phi);
                            pts.push_back(e.origin + e.v * a + rad * (e.radius + off));
                        }
                    if (e.caps) {
                        const double len = length(e.v);
                        const Vec3 ax = len > 0.0 ? e.v / len : Vec3{0, 1, 0};
                        pts.push_back(e.origin - ax * off);
                        pts.push_back(e.origin + e.v + ax * off);
                    }
                    break;
                }
                case EmitterShape::Spot:
                    pts.push_back(e.origin);
                    break;
                case EmitterShape::Env:
                case EmitterShape::Sun:
                    break;                          // born outside the scene's bounds
                case EmitterShape::Glow: {
                    // Points of its surface, drawn as its births are (glowSamplePoint) off a fixed
                    // stream, each just off its emitting side; its box's centre and corners where no
                    // draw finds it.
                    Pcg32 rng;
                    rng.seed(0x9e3779b97f4a7c15ull ^ (uint64_t)ei, 0x632be59bd9b4e019ull);
                    for (int d = 0; d < 16 && pts.size() < 6; ++d) {
                        Hit gh;
                        int k = 0;
                        if (glowSamplePoint(*this, e, rng, gh, k)) pts.push_back(gh.p + normalize(gh.ng) * off);
                    }
                    if (pts.empty()) {
                        pts.push_back((e.glowLo + e.glowHi) * 0.5);
                        pts.push_back(e.glowLo); pts.push_back(e.glowHi);
                    }
                    break;
                }
                default:
                    pts.push_back(e.origin);
                    break;
            }
            if (!pts.empty()) settle(emitterEnclosure[ei], emitterEnclosureUniform[ei]);
        }
        for (size_t fi = 0; fi < emissiveVolumes.size(); ++fi) {
            const EmissiveVolume& v = emissiveVolumes[fi];
            pts.clear();
            if (!v.cellCdf.empty()) {
                // Where it emits, drawn as its births are (cellPoint) off a fixed stream.
                Pcg32 rng;
                rng.seed(0x2545f4914f6cdd1dull ^ (uint64_t)fi, 0x9e3779b97f4a7c15ull);
                for (int d = 0; d < 9; ++d) {
                    const double u0 = rng.uniform(), u1 = rng.uniform(), u2 = rng.uniform(), u3 = rng.uniform();
                    pts.push_back(v.cellPoint(u0, u1, u2, u3));
                }
            } else {
                pts.push_back((v.bmin + v.bmax) * 0.5);
                for (int c = 0; c < 8; ++c)
                    pts.push_back(Vec3{(c & 1) ? v.bmax.x : v.bmin.x, (c & 2) ? v.bmax.y : v.bmin.y,
                                       (c & 4) ? v.bmax.z : v.bmin.z});
            }
            settle(fireEnclosure[fi], fireEnclosureUniform[fi]);
        }
    }
    // Whether some material is one a walk goes inside (enterableSolidMat): else every stack stays empty.
    bool anyEnterable = false;
    // The stack a camera walk from `eye` starts with (CAMERA-EMPTY-STACK): the solids around it, none
    // where the scene has nothing to be inside. Camera::enclosure holds it per camera.
    MediumStack eyeStack(const Vec3& eye) const { return anyEnterable ? enclosureAt(eye) : MediumStack{}; }
    // The stack a walk born at `origin`, of emitter `emitter` or emissive volume `fire` (-1: not), starts
    // with.
    MediumStack birthStack(int emitter, int fire, const Vec3& origin) const {
        if (emitter >= 0 && (size_t)emitter < emitterEnclosure.size() && emitterEnclosureUniform[(size_t)emitter])
            return emitterEnclosure[(size_t)emitter];
        if (fire >= 0 && (size_t)fire < fireEnclosure.size() && fireEnclosureUniform[(size_t)fire])
            return fireEnclosure[(size_t)fire];
        if (emitter < 0 && fire < 0) return MediumStack{};
        return enclosureAt(origin);
    }

    // Finalize triangle normals and build the BVH. Call after all geometry is
    // added. Primitive index i: i < tris.size() -> tris[i]; else spheres[i-nTris].
    // A mesh triangle's feature size (Tri::size, Hit::size) is its whole mesh's extent, not its own
    // longest edge: a dense mesh's tessellation says nothing of how near other geometry can lie,
    // and sizing its offsets by a 0.1 mm edge put them under the noise of an export's near-
    // coincident layers. Only a mesh small as a whole -- a bead in a big scene -- takes smaller
    // offsets; a lone triangle or quad keeps its own extent.
    void bakeMeshSizes() {
        for (const MeshGroup& g : meshGroups)
            if (g.blasId < 0 && g.triCount > 0 && g.triStart + g.triCount <= tris.size())
                raiseSizesToExtent(tris.data() + g.triStart, g.triCount);
    }

    void build() {
        using BuildClock = std::chrono::steady_clock;
        const auto msSince = [](BuildClock::time_point a) {
            return std::chrono::duration<double, std::milli>(BuildClock::now() - a).count();
        };
        const auto tBuild = BuildClock::now();
        ++buildCount;
        solidBoundsKnown = false;   // the solids' boxes and faces are the last marking's: until the next
        for (auto& t : tris) t.finalize();
        bakeMeshSizes();
        auto tPhase = BuildClock::now();
        for (auto& bl : blasList) bl.build();   // shared instanced assets (local space)
        buildTimes.blas = msSince(tPhase);
        tPhase = BuildClock::now();
        buildBvh();
        buildTimes.bvh = msSince(tPhase);
        buildMirrorPlanes();   // needs the finalized geometric normals
        // Scene bounding sphere from the BVH root AABB: center = box center, radius
        // = half the box diagonal (the box circumradius, guaranteed to enclose all
        // geometry). Sizes forward environment photon emission (disk radius) and
        // the env phase-space weight envGeom = 4*PI^2*R^2.
        {
            Aabb b;
            // A moving scene is bounded where it sits at the instant (`bvh` boxes it there), as the
            // same scene held still would be: bounds taken over the motion would move the scene's
            // centre and radius -- and with them the environment's emission disk, the default
            // cavity radius -- as soon as anything got keys.
            if (!bvh.nodes.empty()) b = bvh.nodes[0].box;
            // Geometry summarised into a medium and deleted (a `-fur-volume` coat) is still
            // physically there — it just isn't traced. Put its extent back so the bounding
            // sphere, and therefore environment emission, is the one the strands would have
            // produced. No-op when droppedBounds is empty.
            if (droppedBounds.lo.x <= droppedBounds.hi.x) b.expand(droppedBounds);
            // BOUNDED PARTICIPATING MEDIA COUNT AS EXTENT. A fog box is part of the scene even
            // though it is not in the geometry BVH: light has to reach it, photon beams have to
            // cross it, and a sun's emission disc has to cover it. Leaving it out made
            // `sceneRadius` a property of the *props* rather than of the world, which is wrong
            // in exactly the direction that is hardest to see — it under-reports. The failure
            // that found this: `scenes/_slab_ss.ftsl` is a 4x2x2 m fog box lit by one 2 cm
            // sphere and nothing else, so the BVH root was a 4 cm box, sceneRadius was 0.0346 m,
            // and `Renderer::emitBeams`' escape clamp (kBeamFarScale * sceneRadius) truncated
            // EVERY photon beam at 0.277 m. The beam map became a stub cloud around the emitter
            // that never reached the camera's view of the box, so mode J's merges returned
            // exactly zero while its MIS weights still divided the connections down by the
            // density those merges were supposed to have — a 44x too-dark image. bmin/bmax is
            // the region's AABB for every bound shape (box, sphere and implicit alike), so one
            // union covers all three.
            for (const Medium& md : media)
                if (md.bounded && md.bmin.x <= md.bmax.x) {
                    b.expand(md.bmin);
                    b.expand(md.bmax);
                }
            // What a path at a time of its own may still meet: the instant's bounds widened by the
            // BVH root, which boxes every moving primitive over its whole motion (exitDistance).
            Aabb swept = b;
            for (const Bvh& mv : bvhMove)
                if (!mv.nodes.empty()) swept.expand(mv.nodes[0].box);
            if (swept.lo.x <= swept.hi.x) {
                sweptCenter = swept.center();
                sweptRadius = length(swept.hi - swept.lo) * 0.5 * 1.0001;
            }
            if (b.lo.x <= b.hi.x) {
                sceneCenter = b.center();
                sceneRadius = length(b.hi - b.lo) * 0.5 * 1.0001; // tiny margin
                sceneBoxLo = b.lo; sceneBoxHi = b.hi;
                sweptReach = std::max(sceneRadius, length(sweptCenter - sceneCenter) + sweptRadius);
                const double S = std::max(std::fabs(sweptCenter.x),
                                          std::max(std::fabs(sweptCenter.y), std::fabs(sweptCenter.z))) +
                                 sweptRadius;
                lenScale = std::min(1.0, std::max(S, 1e-12));
            } else {
                // NOTHING to bound -- an environment (or a sun) and a camera, e.g. an HDR opened to
                // look at. R = 0 gave the env (and a sun) zero phase-space weight, hence zero power,
                // and modes R and W rendered the whole sky black with no warning (0.371.1). A
                // nominal 1 m sphere at the origin: nothing can be hit, so its size only has to
                // be positive for the emitters' power and the wavelength CDF built from it.
                sceneCenter = Vec3{0, 0, 0};
                sceneRadius = 1.0;
                sweptReach = 1.0;
                lenScale = 1.0;
            }
            eps = 1e-6 * lenScale;
            refreshMediaFlags();
        }
        tPhase = BuildClock::now();
        buildPrimNear();   // reads eps
        buildTimes.primNear = msSince(tPhase);
        {
            double k = kJBeamDomainScale;
            if (const char* e = std::getenv("FTRACE_JBEAMDOMAIN")) {
                char* end = nullptr;
                const double v = std::strtod(e, &end);
                if (end != e && *end == '\0' && v > 0.0) k = v;
                else {
                    static bool said = false;
                    if (!said) {
                        said = true;
                        std::fprintf(stderr, "[jbeams] FTRACE_JBEAMDOMAIN='%s' ignored: it wants a "
                                             "scale > 0; using %g\n", e, k);
                    }
                }
            }
            // Widened only where movers leave the scene's sphere: a still scene's sweptReach is its
            // sceneRadius, and the scale may be below 1 (check_haze_domain's `stilldom`).
            double r = k * std::max(sceneRadius, 1e-3);
            if (sweptReach > sceneRadius) r = std::max(r, sweptReach);
            jBeamDomainR2 = r * r;
        }
        // Distant suns are sized by the same bounding sphere: a photon is born on a
        // disc of radius R perpendicular to its (cone-sampled) travel direction, so the
        // phase-space weight is the cone solid angle times that disc's area.
        for (auto& e : emitters)
            if (e.shape == EmitterShape::Sun) {
                e.envGeom = e.spotOmega * PI * sceneRadius * sceneRadius;
                const double c = e.spotCosOuter;   // > 0: the parser keeps the cone under 90 deg
                e.sunDiscR = (c > 0.0) ? sceneRadius * (1.0 + std::sqrt(std::max(0.0, 1.0 - c * c))) / c
                                       : sceneRadius;
                e.viewXYZ = Vec3{0, 0, 0};
                for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0)
                    e.viewXYZ += Vec3(cieX(lam), cieY(lam), cieZ(lam)) * e.spdFn(lam);
            }
        {   // an unbounded density field's far sphere (Medium::farR), holding all the scene holds
            const double scale = sceneRadius > 0.0 ? sweptReach / sceneRadius : 1.0;   // lightScale()'s widest
            // A sky photon's entry disc, lightRadius() across as far upstream, reaches sqrt 2 times that.
            double fr = std::max(kFarFieldScale * std::max(sceneRadius, 1e-3), std::sqrt(2.0) * sweptReach);
            for (const Vec3& p : farCover) fr = std::max(fr, length(p - sceneCenter));
            for (const Emitter& e : emitters) {
                if (e.shape == EmitterShape::Sun) {   // BDPT's sun disc (bdpt.h sampleSunOrigin), its rim
                    const double rd = e.sunDiscR * scale;
                    fr = std::max(fr, std::sqrt(sweptReach * sweptReach + rd * rd));
                } else if (e.shape == EmitterShape::Spot || e.shape == EmitterShape::Quad) {
                    // its own corners: a spot's point, a collimated light's quad, neither in the BVH
                    for (const Vec3& p : {e.origin, e.origin + e.u, e.origin + e.v, e.origin + e.u + e.v})
                        fr = std::max(fr, length(p - sceneCenter));
                }
            }
            for (Medium& md : media) {
                md.farC = sceneCenter;
                md.farR = (!md.bounded && md.heterogeneous()) ? fr : 0.0;
            }
        }
        if (envIndex >= 0) {
            emitters[envIndex].envGeom = 4.0 * PI * PI * sceneRadius * sceneRadius;
            // Directly-viewed background colour: integral of L_env(lambda)*CIE dlambda.
            envXYZ = Vec3{0, 0, 0};
            for (double lam = LAMBDA_MIN; lam <= LAMBDA_MAX; lam += 1.0)
                envXYZ += Vec3(cieX(lam), cieY(lam), cieZ(lam))
                          * emitters[envIndex].spdFn(lam);
        }
        // Bake each medium's achromaticity (Medium::achro) once, here, because the forward
        // tracer reads it at every medium scatter and computing it honestly is a whole-band
        // scan of two Spectrum objects. Done for DISABLED media too: `enabled` is a render
        // flag that can be flipped by applyIgnoreFlags after build(), and a stale -1 would be
        // worse than a computed answer nobody reads.
        for (auto& m : media) m.bakeAchromatic();
        // The coats first: they append materials (a layered body's copy among them), which the
        // emitters' pass reads -- a glow under a coat is one (glowXYZ, isGlow).
        finalizeLayeredCoats();
        // After the coats, which append body copies, and before the emitters: a Glow's selection
        // weight reads its pattern off hits whose pattern side this decides (Emitter::selW).
        finalizePatternSides();
        // The cavity probe's reach where the scene gave none (needsCavity, set by the loader before
        // the build), before the emitters, which read cavity. Derived, not a constant: cavity is a
        // non-local measure with no scale of its own -- the same corner is "deeply enclosed" at a
        // 1 cm probe and "wide open" at 1 m -- so 2 % of the bounds' diagonal (4 % of sceneRadius)
        // reads a model the same however it was authored. An authored `cavity_radius` wins.
        if (needsCavity) {
            if (cavityRadius <= 0.0) cavityRadius = (sceneRadius > 0.0) ? 0.04 * sceneRadius : 0.1;
            if (cavitySamples < 1) cavitySamples = 1;
        }
        finalizeEmitters();
        finalizeEmissiveVolumes();
        finalizeBowLuts();
        buildEnclosures();   // after the lights and the BVH: their births' enclosing solids
        // After the coats, which append materials. A 1 nm scan, once, rather than a probe per walk:
        // a glass that absorbs only between the carriers' bin centres still absorbs.
        const int nm = (int)(LAMBDA_MAX - LAMBDA_MIN);
        for (auto& m : mats) m.absorbChroma = variesOverBand([&](double L) { return m.absorb(L); }, nm);
        matOnSurface = surfaceMaterials();   // after the coats, which append materials
        markTimeLive();                      // what reads `t` of what is rendered: after matOnSurface
        buildTimes.total = msSince(tBuild);
    }
    // Per material: whether a surface shows it -- a triangle, a sphere, an isosurface, a curve segment, an
    // instance's triangles or its override -- and, as a compound's lobes are reachable at runtime, a used mix's
    // children and a used layered stack's body lobes and coat (one level: a mix's children cannot themselves be
    // mixes).
    std::vector<char> surfaceMaterials() const {
        std::vector<char> used(mats.size(), 0);
        const auto mark = [&](int id) {
            if (id < 0 || id >= (int)mats.size() || used[(size_t)id]) return;
            used[(size_t)id] = 1;
            if (mats[(size_t)id].type == MatType::Mix || mats[(size_t)id].type == MatType::Layered) {
                for (int c : mats[(size_t)id].mixChildren)
                    if (c >= 0 && c < (int)mats.size()) used[(size_t)c] = 1;
                const int cc = mats[(size_t)id].coatChild;
                if (cc >= 0 && cc < (int)mats.size()) used[(size_t)cc] = 1;
            }
        };
        for (const auto& tr : tris) mark(tr.matId);
        for (const auto& sp : spheres) mark(sp.matId);
        for (const auto& im : implicits) mark(im.matId);
        for (const auto& c : curveSegs) mark(c.matId);
        std::vector<char> blasSeen(blasList.size(), 0);   // an asset's own materials, once however often placed
        for (const auto& inst : instances) {
            if (inst.matOverride >= 0) { mark(inst.matOverride); continue; }
            if (inst.blasId < 0 || inst.blasId >= (int)blasList.size() || blasSeen[(size_t)inst.blasId]) continue;
            blasSeen[(size_t)inst.blasId] = 1;
            for (const Tri& tr : blasList[(size_t)inst.blasId].tris) mark(tr.matId);
        }
        return used;
    }
    // surfaceMaterials, from build()'s record where it is current. Every change to the surfaces goes through
    // build(), which re-derives it (the BVH needs the build as well); materials appended since are scanned for.
    std::vector<char> materialsShown() const {
        return matOnSurface.size() == mats.size() ? matOnSurface : surfaceMaterials();
    }
    void finalizeTris() { build(); }   // kept for existing call sites

    // Material::patOwnSide for every material: light can cross it -- a dielectric, plain or
    // coated, a half mirror, a filter, a translucent, a thin film or multilayer stack that is
    // entered somewhere in the band (on an absorbing substrate, or with an absorbing layer, it
    // never is: Material::coatOpaque) -- or it is a mix or layered stack with such a part (a
    // layered stack whose bodies are opaque returns light on the side it came). A part is
    // never a mix or layered stack itself (the loader refuses one), so it decides alone.
    void finalizePatternSides() {
        for (auto& m : mats) m.bodyClear = m.firstClearNm() >= 0.0;
        auto crosses = [](const Material& m) {
            switch (m.type) {
                case MatType::Dielectric: case MatType::HalfMirror: case MatType::Filter:
                case MatType::DiffuseTransmit:
                    return true;
                case MatType::ThinFilm: case MatType::Multilayer:
                    return m.bodyClear;
                default:
                    return false;
            }
        };
        for (auto& m : mats) {
            bool own = crosses(m);
            if (m.type == MatType::Mix || m.type == MatType::Layered)
                for (int c : m.mixChildren)
                    if (c >= 0 && c < (int)mats.size() && crosses(mats[c])) own = true;
            m.patOwnSide = own;
        }
    }

    // Scene-ignore flags (Stage 3): cheaply strip expensive features from an
    // already-built scene so the previewer / -explore can trade physical
    // completeness for speed, "like the rasterizer does". Call AFTER build().
    // Pure scene mutation (maxBounce / directOnly are render params, threaded
    // separately). Returns a human-readable summary of what was removed (empty
    // if nothing changed) so the caller can log it.
    //   noMedia  — drop all participating media (haze/volumes) -> vacuum.
    //   noEnv    — remove the environment light (sky/IBL); scene keeps its
    //              local emitters only. Rebuilds the emitter CDF / sampler.
    //   noFluoro — demote fluorescent materials to plain diffuse (their elastic
    //              `reflect` albedo), dropping the Stokes-shift reradiation.
    std::string applyIgnoreFlags(bool noMedia, bool noEnv, bool noFluoro) {
        std::string summary;
        auto note = [&](const std::string& s) {
            if (!summary.empty()) summary += ", ";
            summary += s;
        };
        bool removed = false;
        if (noMedia && !media.empty()) {
            note(std::to_string(media.size()) + " medium/media");
            media.clear();
            // The fires index `media`, and the camera's wavelength density counts them.
            finalizeEmissiveVolumes();
            removed = true;
        }
        if (noEnv && envIndex >= 0) {
            note("environment light");
            eraseEmitter(envIndex);
            envIndex = -1;
            envMap.reset();
            envXYZ = Vec3{0, 0, 0};
            finalizeEmitters();   // rebuild CDF / emission sampler without the env
            removed = true;
        }
        // The rainbow tables are by emitter and medium, and so are the births' starting stacks.
        if (removed && !bowLuts.empty()) finalizeBowLuts();
        if (removed) buildEnclosures();
        if (noFluoro) {
            int n = 0;
            for (auto& m : mats)
                if (m.type == MatType::Fluorescent) { m.type = MatType::Diffuse; ++n; }
            if (n) note(std::to_string(n) + " fluorescent material" + (n > 1 ? "s" : ""));
        }
        return summary;
    }

    // Remove emitter `idx`, every primitive's light (Tri, Implicit::emitter, sphereEmitter,
    // MeshInstance::emitOf) still naming the emitter it named: those after `idx` move down one, the
    // removed one's surfaces have none. The caller finalizes the emitters again.
    void eraseEmitter(int idx) {
        if (idx < 0 || idx >= (int)emitters.size()) return;
        // A two-sided surface's faces are a pair (Emitter::backFace): removing one leaves none.
        if (emitters[(size_t)idx].backFace ||
            ((size_t)idx + 1 < emitters.size() && emitters[(size_t)idx + 1].backFace))
            throw std::logic_error("eraseEmitter: one face of a two-sided light");
        emitters.erase(emitters.begin() + idx);
        const auto fix = [idx](int& e) { if (e == idx) e = -1; else if (e > idx) --e; };
        for (Tri& t : tris) fix(t.emitter);
        for (Implicit& im : implicits) fix(im.emitter);
        for (int& e : sphereEmitter) fix(e);
        for (MeshInstance& in : instances)
            for (auto& [m, e] : in.emitOf) fix(e);
        // The per-emitter birth stacks (buildEnclosures) move down with their lights.
        if ((size_t)idx < emitterEnclosure.size()) emitterEnclosure.erase(emitterEnclosure.begin() + idx);
        if ((size_t)idx < emitterEnclosureUniform.size())
            emitterEnclosureUniform.erase(emitterEnclosureUniform.begin() + idx);
    }

    // Is this curve segment one of the fibers a fur grid summarises? Grass and wire are
    // curves too, and only `MatType::Hair` is ever replaced by a medium — so this one
    // predicate defines "hair" for the no-hair BVH, for `closestHit(skipHair)` and for
    // `occludedSkipHair` alike, and they must agree or a ray would find geometry the tree
    // it traversed does not contain.
    bool isHairCurve(const CurveSeg& cs) const {
        return cs.matId >= 0 && cs.matId < (int)mats.size() &&
               mats[cs.matId].type == MatType::Hair;
    }

    // Primitive bounds in THE canonical order — tris, spheres, implicits, curve segments,
    // instances — which is the order every `prim` index in this file decodes against.
    // Factored out because the no-hair BVH must lay its boxes out against exactly the same
    // numbering; two copies of this loop would be two chances for the trees to disagree.
    //
    // With `dropHair`, hair curve segments are omitted and `remap` (required) receives, for
    // each box kept, the GLOBAL prim index it came from — so the caller can decode a leaf
    // from the filtered tree with the unfiltered arithmetic.
    // A moving primitive is boxed where it sits at the frame's instant; the trees a query with a
    // time walks box it over its motion (buildTimedTrees).
    void collectPrimBoxes(std::vector<Aabb>& boxes, bool dropHair, std::vector<int>* remap) const {
        const double pad = 1e-6;       // avoid zero-thickness slabs on flat prims
        boxes.clear();
        boxes.reserve(tris.size() + spheres.size() + implicits.size() +
                      curveSegs.size() + instances.size());
        if (remap) { remap->clear(); remap->reserve(boxes.capacity()); }
        int g = 0;                     // running GLOBAL prim index
        const auto keep = [&](const Aabb& b) { boxes.push_back(b); if (remap) remap->push_back(g); };
        for (size_t i = 0; i < tris.size(); ++i) {
            Aabb b = primBox(i);
            b.lo = b.lo - Vec3{pad, pad, pad}; b.hi = b.hi + Vec3{pad, pad, pad};
            keep(b); ++g;
        }
        for (size_t i = 0; i < spheres.size(); ++i) { keep(primBox(tris.size() + i)); ++g; }
        for (const auto& im : implicits) { keep(im.bounds); ++g; }
        // One leaf per round cone, NOT per strand: a whole hair's box is mostly empty,
        // and a BVH over long thin near-collinear boxes is exactly the degeneracy
        // TODO §P1 warned about. Per-segment bounds are also exact for what is tested.
        for (const auto& cs : curveSegs) {
            if (!(dropHair && isHairCurve(cs))) keep(curveSegBounds(cs));
            ++g;
        }
        // One TLAS leaf per instance: the BLAS's local bounding box transformed into
        // world space (union of its 8 transformed corners — the tightest world AABB
        // of a rotated box short of re-bounding the actual triangles).
        for (const auto& inst : instances) { keep(instanceBox(inst)); ++g; }
    }
    // Global primitive g's box at the instant (tris, spheres, isosurfaces, curve segments, instances,
    // in that order), unpadded: what collectPrimBoxes boxes (it pads a triangle's) and buildPrimNear
    // compares.
    Aabb primBox(size_t g) const {
        if (g < tris.size()) {
            const Tri& t = tris[g];
            Aabb b; b.expand(t.v0); b.expand(t.v1); b.expand(t.v2);
            return b;
        }
        if (g < tris.size() + spheres.size()) {
            const Sphere& sp = spheres[g - tris.size()];
            Aabb b; b.expand(sp.c - Vec3{sp.r, sp.r, sp.r}); b.expand(sp.c + Vec3{sp.r, sp.r, sp.r});
            return b;
        }
        return otherPrimBox((int)g);
    }
    // An instance's world box at the instant: its asset's local box carried by toWorld (the union
    // of the 8 carried corners -- the tightest box of a turned box short of re-bounding its
    // triangles).
    Aabb instanceBox(const MeshInstance& inst) const {
        const Aabb& lb = blasList[(size_t)inst.blasId].localBounds;
        Aabb wb;
        for (int c = 0; c < 8; ++c)
            wb.expand(inst.toWorld.apply(Vec3{(c & 1) ? lb.hi.x : lb.lo.x, (c & 2) ? lb.hi.y : lb.lo.y,
                                              (c & 4) ? lb.hi.z : lb.lo.z}));
        return wb;
    }
    // Global primitive `g`'s box at the instant, for an isosurface, a curve segment or an instance
    // (as collectPrimBoxes boxes it).
    Aabb otherPrimBox(int g) const {
        g -= (int)(tris.size() + spheres.size());
        if (g < (int)implicits.size()) return implicits[(size_t)g].bounds;
        g -= (int)implicits.size();
        if (g < (int)curveSegs.size()) return curveSegBounds(curveSegs[(size_t)g]);
        g -= (int)curveSegs.size();
        return instanceBox(instances[(size_t)g]);
    }

    // primNear, from each primitive's box at the instant and its feature size (Hit::size's: a
    // triangle's Tri::size (its mesh's extent), a sphere's radius, an isosurface's bound's longest side, a curve
    // segment's larger radius, an instance's asset's smallest triangle by its mean scale; a size of
    // 0, a collapsed triangle or a strand's tip, says nothing). Each small feature asks the scene's
    // own tree which primitives' boxes overlap its own and lowers theirs to its size (an atomic
    // min over the float's bits: sizes are positive, so their bit patterns order as the floats
    // do). A stop leaves primNear empty: every distance is then eps, and the stopped run renders
    // nothing.
    void buildPrimNear() {
        primNear.clear();
        const size_t nT = tris.size(), nS = spheres.size(), nI = implicits.size(), nC = curveSegs.size();
        const size_t n = nT + nS + nI + nC + instances.size();
        if (n == 0 || bvh.nodes.empty() || ft::stopRequested()) return;
        std::vector<double> blasMin(blasList.size(), 0.0);
        for (size_t b = 0; b < blasList.size(); ++b) {
            double m = DBL_MAX;
            for (const Tri& t : blasList[b].tris)
                if (t.size > 0.0f) m = std::min(m, (double)t.size);
            blasMin[b] = (m < DBL_MAX) ? m : 0.0;
        }
        const auto sizeOf = [&](size_t g) -> double {
            if (g < nT) return tris[g].size;
            g -= nT;
            if (g < nS) return std::fabs(spheres[g].r);
            g -= nS;
            if (g < nI) return implicits[g].featureSize();
            g -= nI;
            if (g < nC) return std::max(curveSegs[g].r0, curveSegs[g].r1);
            const MeshInstance& inst = instances[g - nC];
            return blasMin[(size_t)inst.blasId] / inst.curvScale;
        };
        // Everything the near data is made from, for the store's key: the counts, eps, each primitive's box and size.
        struct NearHead { uint64_t nT, nS, nI, nC, nInst; double eps; } head{nT, nS, nI, nC, instances.size(), eps};
        static_assert(sizeof(NearHead) == 6 * 8, "the key's head is its fields, no padding");
        constexpr size_t kRun = size_t(1) << 14;
        AccelStore::NearInputs in;
        in.head = &head;
        in.headBytes = sizeof head;
        in.chunks = (n + kRun - 1) / kRun;
        in.chunk = [&](size_t i, const AccelStore::NearSink& sink) {
            struct Rec { Aabb box; double size; };
            static_assert(sizeof(Rec) == 7 * 8, "a record is its fields, no padding");
            const size_t g0 = i * kRun, g1 = std::min(n, g0 + kRun);
            std::vector<Rec> run;
            run.reserve(g1 - g0);
            for (size_t g = g0; g < g1; ++g) run.push_back({primBox(g), sizeOf(g)});
            sink(run.data(), run.size() * sizeof(Rec));
        };
        std::vector<int> smallFeat;   // (`small` is a macro in the Windows headers)
        for (size_t g = 0; g < n; ++g) {
            const double sz = sizeOf(g);
            if (sz > 0.0 && 1e-3 * sz < eps) smallFeat.push_back((int)g);
        }
        if (smallFeat.empty()) return;   // nothing to lower: empty whatever the boxes, so not worth a key
        const std::optional<ContentKey> key = accelStore ? accelStore->nearKey(in) : std::nullopt;
        if (key && accelStore->takePrimNear(*key, primNear)) return;
        const auto bitsOf = [](float f) { uint32_t u; std::memcpy(&u, &f, sizeof u); return u; };
        std::vector<std::atomic<uint32_t>> nearBits(n);
        const uint32_t none = bitsOf(FLT_MAX);
        for (auto& a : nearBits) a.store(none, std::memory_order_relaxed);
        const bool done = ft::parallelFor(smallFeat.size(), 256, [&](size_t k) {
            const size_t j = (size_t)smallFeat[k];
            // Padded by eps: a ray leaving a neighbour steps eps off it, so a feature that only
            // touches it to within rounding, or lies within eps of it, is one it must not step over.
            Aabb bj = primBox(j);
            bj.lo = bj.lo - Vec3{eps, eps, eps}; bj.hi = bj.hi + Vec3{eps, eps, eps};
            const double szj = sizeOf(j);
            const uint32_t sj = bitsOf((float)szj);
            bvh.traverseBox(bj, [&](int g) {
                const double szg = sizeOf((size_t)g);
                if (szg > 0.0 && szg <= szj) return;   // no smaller than this feature: nothing to lower
                if (!primBox((size_t)g).overlaps(bj)) return;
                std::atomic<uint32_t>& a = nearBits[(size_t)g];
                uint32_t cur = a.load(std::memory_order_relaxed);
                while (sj < cur && !a.compare_exchange_weak(cur, sj, std::memory_order_relaxed)) {}
            });
        });
        if (!done) return;
        primNear.resize(n);
        for (size_t g = 0; g < n; ++g) {
            const uint32_t u = nearBits[g].load(std::memory_order_relaxed);
            std::memcpy(&primNear[g], &u, sizeof u);
        }
        if (key) accelStore->keepPrimNear(*key, primNear);
    }

    void buildBvh() {
        std::vector<Aabb> boxes;
        collectPrimBoxes(boxes, /*dropHair=*/false, nullptr);
        const std::optional<ContentKey> key = accelStore ? accelStore->bvhKey(boxes) : std::nullopt;
        if (!key || !accelStore->takeBvh(*key, bvh)) {
            bvh.build(boxes);
            if (key && !bvh.stopped) accelStore->keepBvh(*key, bvh);   // a stopped build is coarse
        }
        bvhMove.clear(); movePrim.clear(); motionSegments_ = 0;
        useStillTree_ = false; bvhStill = Bvh{}; stillPrim.clear(); bvhStillNoHair = Bvh{}; stillNoHairPrim.clear();
        if (hasMotion()) buildMoveTrees();
    }

    // Build the second tree, the one `skipHair` queries traverse. Opt-in (main.cpp calls it
    // only when a coat is actually going to be rendered as a medium) because it costs a
    // second BVH build over nearly the whole scene.
    //
    // WHY A SECOND TREE AND NOT JUST THE LEAF TEST. Rejecting hair at the leaf — which is
    // what `skipHair` did before v0.179.0 — does not skip the *traversal*. The ray still
    // descends into every hair leaf its box overlaps, and, far worse, because no fiber ever
    // survives to shorten tMax the descent cannot PRUNE: a coat that the strand tier exits
    // at the first fiber is walked end to end by the aggregate tier. Measured on a 200x150
    // 200-spp render of the same coat at fixed optical density, that made the aggregate tier
    // ~3x SLOWER than the strands it replaced *and* left its cost scaling linearly with
    // fiber count — the exact property the aggregate representation exists to break:
    //
    //     strands   90k -> 300k -> 900k :  13.1s   30.5s   66.2s
    //     aggregate 90k -> 300k -> 900k :  44.2s   82.1s  195.2s   (3.4x, 2.7x, 3.0x)
    //
    // With the fibers absent from the tree instead of rejected in it, the far tier's
    // traversal is over the coat's SUPPORT (the ball, the room) and no longer sees the
    // fibers at all.
    void buildNoHairBvh() {
        bvhNoHair = Bvh{};
        noHairPrim.clear();
        size_t nHair = 0;
        for (const auto& cs : curveSegs) if (isHairCurve(cs)) ++nHair;
        if (!nHair) return;      // nothing to exclude: `bvh` already IS the no-hair tree
        std::vector<Aabb> boxes;
        collectPrimBoxes(boxes, /*dropHair=*/true, &noHairPrim);
        bvhNoHair.build(boxes);
        if (useStillTree_) buildStillTree(true);
    }
    bool hasNoHairBvh() const { return !noHairPrim.empty() && !bvhNoHair.nodes.empty(); }

    // Delete the hair fibers outright, keeping only their extent (droppedBounds). For the
    // caller that has already summarised them into something cheaper — `-fur-volume`'s
    // density grid + ODF table, which reproduce the coat without ever touching a fiber.
    //
    // WHY THIS IS NOT THE SAME AS buildNoHairBvh(). That one stops a ray *traversing* the
    // strands; this one stops the process *storing* them, and the two costs are separate.
    // The no-hair tree is built alongside the full one, so a 900k-strand coat still pays
    // for 9M CurveSegs (~720 MB) plus a BVH over them (nodes reserve 2N x 64 B = 1.15 GB,
    // plus the build's BuildPrim array and the transient box list) — 2.2 GB measured, and
    // an honest `bad allocation` at 3M strands on a machine with 5 GB of free commit.
    //
    // WHY IT MUST RUN BEFORE build(). Freeing the segments afterwards would fix only the
    // steady state; the peak — which is what actually fails the allocation — is the BVH
    // build itself, and the only way not to pay that is for the fibers to be absent when
    // the boxes are collected. Hence the ftsl::Loaded::beforeBvh hook: the one moment at
    // which a summary can replace the geometry it summarises.
    //
    // Returns the number of curve segments removed (0 if the scene has no hair).
    size_t dropHairCurves() {
        size_t nHair = 0;
        for (const auto& cs : curveSegs) if (isHairCurve(cs)) ++nHair;
        if (!nHair) return 0;
        // Compact in place, recording the new index of every survivor so the `curves`
        // records (which address the flat pool by firstSeg/segCount) stay meaningful.
        std::vector<int> newIndex(curveSegs.size(), -1);
        size_t w = 0;
        for (size_t i = 0; i < curveSegs.size(); ++i) {
            const CurveSeg& cs = curveSegs[i];
            if (isHairCurve(cs)) { droppedBounds.expand(curveSegBounds(cs)); continue; }
            newIndex[i] = (int)w;
            if (w != i) curveSegs[w] = cs;
            ++w;
        }
        curveSegs.resize(w);
        curveSegs.shrink_to_fit();       // hand the pages back; that is the point
        // Rewrite the strand records against the compacted pool. A strand whose segments
        // all went is kept as an empty record rather than erased, so nothing that holds a
        // curve index (fur.h's generator ran long ago, but diagnostics print these) shifts
        // underneath itself.
        for (auto& c : curves) {
            int first = -1, count = 0;
            for (int s = c.firstSeg; s < c.firstSeg + c.segCount; ++s) {
                if (s < 0 || s >= (int)newIndex.size() || newIndex[s] < 0) continue;
                if (first < 0) first = newIndex[s];
                ++count;
            }
            c.firstSeg = (first < 0) ? 0 : first;
            c.segCount = count;
        }
        return nHair;
    }

    // Transform a BLAS-local hit (from Blas::intersectLocal) back into world space for
    // instance `inst`. Positions map by toWorld; shading and
    // geometric normals map by the inverse-transpose (toWorld.applyNormal). The shading
    // normal keeps the orientation the local intersectTri gave it, which it decided from the
    // geometric normal: the transform preserves the sign of dot(d, n) (dot(M^-T n, d) =
    // dot(n, M^-1 d)), so this is the primitive path's orientation. Re-orienting it against
    // the world ray by the SHADING normal would negate it, and curvature with it, in the
    // silhouette band intersectTri's comment describes.
    // `mats`: the scene's materials, for a tagged instance's routed copies (MeshInstance::route);
    // null only for an instance known to be untagged (a self-test's).
    static void instanceHitToWorld(const MeshInstance& inst, Hit& lh, const Material* mats) {
        // An asset's piece only an instance closes: capped where this one rests it (MeshInstance::capMask).
        if (lh.solid >= 4 || lh.solid <= -4) {
            const int k = std::abs((int)lh.solid) - 4;
            lh.solid = (k < 64 && ((inst.capMask >> k) & 1ull)) ? (signed char)(lh.solid > 0 ? 2 : -2) : (signed char)0;
        }
        lh.p  = inst.toWorld.apply(lh.p);             // from the local point (intersectTri says why)
        lh.pscale = inst.reachMul * lh.pscale + inst.reachAdd;
        if (lh.patFrame < 0) lh.patFrame = inst.patFrame;
        // (toWorld^-1)^T n, with the inverse the instance already holds.
        lh.n  = normalize(inst.toLocal.applyDirTranspose(lh.n));
        lh.ng = normalize(inst.toLocal.applyDirTranspose(lh.ng));
        // Map the surface tangent through the instance transform too (C6 normal maps
        // on instanced meshes). The tangent is a direction, so it uses applyDir (not
        // applyNormal); a mirroring transform reverses the frame's handedness.
        Vec3 wt = inst.toWorld.applyDir(lh.tangent);
        double wtl = std::sqrt(dot(wt, wt));
        if (wtl > 1e-12) lh.tangent = wt * (1.0 / wtl);
        lh.bitangentSign *= inst.handSign;
        // Curvature is 1/LENGTH, so an instance that scales the mesh must scale it too:
        // blow a sphere up 10x and it gets ten times flatter. The factor is the average
        // linear scale |det(linear)|^(1/3), which is exact for a uniform scale (the case
        // that matters) and a reasonable mean under a mild non-uniform one — a genuinely
        // anisotropic scale changes the two principal curvatures by DIFFERENT amounts, so
        // no single scalar can be right and this is documented as an approximation.
        lh.curv *= inst.curvScale;
        lh.size /= inst.curvScale;   // 1 / the mean linear scale
        if (inst.matOverride >= 0) { lh.matId = inst.matOverride; lh.boundsSolid = -1; }
        else if (inst.route >= 0 && mats && lh.matId >= 0) {
            const int to = mats[lh.matId].routeTo[inst.route];
            if (to >= 0) lh.matId = to;
        }
        // Its own light, not the shared asset triangle's (which has none).
        lh.emitter = inst.emitOf.empty() ? -1 : inst.emitterOf(lh.matId);
    }

    // Perturb the shading normal by a bound tangent-space normal map (C6), and replace h.n.
    // The relief's slope lies along the surface's own frame -- T and B where u and v grow,
    // whichever side the ray came from (B about the shading normal on the surface's own
    // side, the side Tri::bitangentSign is taken on) -- and its height toward the viewer:
    // seen from behind an opaque surface, the relief faces the viewer as authored, as a
    // pattern does there (the winding, which two-sided shading hides, must not turn bumps
    // into dents). Seen from behind a surface light can cross, the same relief seen from its
    // back -- the slope negated too, so the normal is the front one negated and light
    // crossing either way meets one surface. (A frame built about the ray-facing normal
    // flipped B and not T from behind: the bump mirrored along T.) A no-op unless the hit's
    // material carries a valid normalTex. Applied at the single closestHit choke point so
    // every CPU renderer (backward, forward, BDPT, VCM, SPPM, photon map, GRIN) sees the
    // perturbed normal identically.
    void applyNormalMap(Hit& h) const {
        if (!h.valid || h.matId < 0 || h.matId >= (int)mats.size()) return;
        const Material& m = mats[h.matId];
        if (m.normalTex < 0 || m.normalTex >= (int)textures.size()) return;
        const Texture& tx = textures[m.normalTex];
        if (!tx.valid()) return;
        Vec3 tn = tx.sampleNormalTS(h.u, h.v);          // tangent-space normal
        const Vec3 No = h.back ? h.n * -1.0 : h.n;      // on the surface's own side
        Vec3 T = h.tangent - No * dot(No, h.tangent);   // re-orthogonalize per-hit
        double tl = std::sqrt(dot(T, T));
        if (tl < 1e-9) return;                          // degenerate frame: leave n as-is
        T = T * (1.0 / tl);
        Vec3 B = cross(No, T) * h.bitangentSign;
        const double slope = (h.back && h.patOwnSide) ? -m.normalStrength : m.normalStrength;
        Vec3 pert = T * (tn.x * slope) + B * (tn.y * slope) + h.n * tn.z;
        double pl = std::sqrt(dot(pert, pert));
        if (pl > 1e-12) h.n = pert * (1.0 / pl);
    }

    // `skipHair` makes fibers INVISIBLE to the closest-hit query, the same way
    // `occludedSkipHair` below makes them invisible to a shadow ray, and for the same
    // reason: when a coat is being rendered as a MEDIUM (`-fur-volume`, the far LOD tier)
    // the strands are summarised by the density grid, and hitting one as geometry would
    // count it twice — once as a surface and once as optical depth. As there, only
    // `MatType::Hair` curves are skipped: grass and wire are curves too and stay solid.
    //
    // `skipCamHidden` does the same for `Material::hideCamera` — see that field. Renderers
    // pass it as `bounce == 0` on the CAMERA path only, which is what makes it mean
    // "primary visibility off" rather than "invisible": a reflection or refraction spawned
    // at bounce 0 is traced at bounce 1 and sees the surface normally. `occluded()` has the
    // same switch under the name `camLeg`, for the forward/bidirectional modes whose camera
    // ray is a connection segment rather than a traced ray — but it is off by default there,
    // because an ordinary NEE shadow ray must still be blocked by a hidden flat or turning
    // off primary visibility would silently change the lighting.
    // `tMaxIn`: the nearest hit closer than this, or none -- a segment's end, so its traversal
    // stops there rather than searching the scene beyond it.
    // `skipCurves`: pass every curve segment, hair or not (enclosureAt, for which no strand bounds
    // anything).
    Hit closestHit(const Ray& r, double tmin = kTminEps, TraversalStats* stats = nullptr,
                   bool skipHair = false, bool skipCamHidden = false, double tMaxIn = DBL_MAX,
                   bool skipCurves = false) const {
        tmin = tminOr(tmin, r);
        ++raystats::tls;
        // Leaving a hair fiber the strand's own body is excluded by `curveTmin`, so the blanket
        // self-intersection tmin has nothing left to protect against and would only re-open the
        // window it exists to avoid -- through a dense coat those windows compound and the skin
        // under the fur gets tunnelled through. Device twin: render_cuda.cu bkRadiance.
        if (r.curveTmin > 0.0) tmin = 0.0;
        Hit h;
        h.t = tMaxIn;
        double tMax = tMaxIn;
        const size_t nT = tris.size();
        const size_t nS = spheres.size();
        const size_t nI = implicits.size();
        const size_t nC = curveSegs.size();
        const TriShear sh = makeTriShear(r.d);   // watertight shear for world tris: once per ray
        // Unit ray direction + 1/|d| for the round-cone algebra: once per ray, not once
        // per segment (a fur render tests thousands of segments per ray). See curve.h.
        // Guarded on nC so a curve-free scene does not pay a sqrt on every single ray —
        // verified bit-identical against the pre-curve binary on the sample scenes.
        const CurveRay cray = nC ? makeCurveRay(r.d) : CurveRay{};
        // Sampled tables, in case an implicit's field formula reads `grid:`/`scatter:`.
        // Built once per ray, not per implicit hit: three pointer copies either way, and
        // the lambda is called many times.
        const PatTables tabs = patTables();
        // One leaf body, indexed by GLOBAL prim, so both trees decode the same way. The
        // leaf-level hair rejection stays as the fallback for when no no-hair tree was
        // built; when there is one, the fibers are simply not in it and the test never fires.
        // Hoisted out of the leaf: a scene with no camera-hidden material (all but a
        // handful) collapses this to a compile-time-constant false and the per-prim test
        // below is never reached. `hidden()` is checked BEFORE the intersection, not after,
        // so a hidden primitive costs a matId load and a bool test rather than a full
        // ray-triangle test whose result is then thrown away.
        const bool camHide = skipCamHidden && camHiddenAny;
        const auto hidden = [&](int matId) {
            return camHide && matId >= 0 && matId < (int)mats.size() && mats[matId].hideCamera;
        };
        int win = -1;                          // the global prim of the nearest hit so far
        const auto leaf = [&](int prim, double& tm) {
            if (prim < (int)nT)            { const Tri& t = tris[prim];
                                             if (hidden(t.matId)) return;
                                             if (intersectTriNow(sh, r, t, tmin, h)) { tm = h.t; win = prim; } }
            else if (prim < (int)(nT + nS)){ const Sphere& s = spheres[prim - nT];
                                             if (hidden(s.matId)) return;
                                             if (intersectSphereNow(r, s, tmin, h)) { tm = h.t; win = prim; } }
            else if (prim < (int)(nT + nS + nI)) { const Implicit& im = implicits[prim - nT - nS];
                                             if (hidden(im.matId)) return;
                                             if (intersectImplicitNow(r, im, tmin, h, &tabs)) { tm = h.t; win = prim; } }
            else if (prim < (int)(nT + nS + nI + nC)) {
                const CurveSeg& cs = curveSegs[prim - nT - nS - nI];
                if (skipCurves || (skipHair && isHairCurve(cs))) return;
                if (hidden(cs.matId)) return;
                if (intersectCurveNow(cray, r, cs, curveMin(r, tmin), h)) { tm = h.t; win = prim; }
            }
            else {
                // Instanced meshes are NOT covered: their materials live per-BLAS-triangle,
                // below this decode, and nothing that can carry `hideCamera` today (an
                // `light area`'s two world tris) is ever instanced. If a future `hide_camera`
                // on a mesh block needs it, the test belongs inside Blas::intersectLocal.
                const MeshInstance& inst = instances[prim - nT - nS - nI - nC];
                if (intersectInstanceNow(r, inst, tmin, h, vcolData())) { tm = h.t; win = prim; }
            }
        };
        traverseWorldClosest(r, tmin, tMax, leaf, stats, skipHair || skipCurves);
        if (h.valid && win >= 0 && !primNear.empty()) h.size = std::min(h.size, (double)primNear[(size_t)win]);
        markBackFace(h);
        markPatSide(h);
        applyNormalMap(h);
        return h;
    }

    // A surface whose material emits from both faces (Material::emitsBack) met from behind is its back
    // face, turned to the ray: every field the intersectors keep relative to ng's side turns with it --
    // ng, `back` (which clears: n already faced the ray), the solid side and the tangent frame's sign
    // -- and its light is the back face's, the emitter after the front's its primitive names (a glow's
    // none). The one hit whose ng faces the ray (intersectTri's NB): such a material lets no light
    // through (the loader refuses it on one that does), so what reads ng there is the emission tests,
    // which pass and name that face. Device twin: closestHit's tail.
    void markBackFace(Hit& h) const {
        if (!h.valid || !h.back || h.matId < 0 || h.matId >= (int)mats.size() || !mats[(size_t)h.matId].emitsBack)
            return;
        h.ng = h.ng * -1.0;
        h.back = false;
        h.solid = (signed char)-h.solid;
        h.bitangentSign = -h.bitangentSign;
        if (h.emitter >= 0) h.emitter += 1;
    }

    // Hit::patOwnSide: the surface's own material (h.matId here, before any mix resolves) lets
    // light cross it.
    void markPatSide(Hit& h) const {
        h.patOwnSide = h.valid && h.matId >= 0 && h.matId < (int)mats.size() && mats[h.matId].patOwnSide;
    }

    // Is anything blocking the segment from o toward dir, before maxDist?
    // Used by model-B camera connections (shadow ray to the pinhole).
    // NOTE: dielectrics block connections (can't connect through specular) — the
    // SDS limitation. Glass therefore appears dark in model B; caustics it casts
    // onto diffuse surfaces still render, since those diffuse vertices connect.
    //
    // `camLeg` says this segment IS the camera leg of a connection — a photon-to-pinhole
    // or vertex-to-camera shadow ray in a forward / bidirectional mode. In those modes the
    // camera leg plays the part `closestHit`'s primary ray plays in a backward mode, so it
    // is where `Material::hideCamera` has to apply and the only place it may. Pass it false
    // (the default) for an NEE / light-connection segment: a hidden flat still shadows.
    bool occluded(const Vec3& o, const Vec3& dir, double maxDist, double tmin = kTminEps,
                  bool camLeg = false, double curveTmin = 0.0) const {
        // Geometry first: a blocked segment needs no look through the bending regions.
        return occludedGeometry(o, dir, maxDist, tmin, camLeg, curveTmin) || crossesGrin(o, dir, maxDist);
    }
    // Does the segment o + t dir, t in [0, maxDist], pass through a region that bends rays (a GRIN
    // medium, Medium::bends)? Every ray through one bends (grin.h), so a straight connection across
    // it -- a shadow ray, a camera leg -- is no path, as one through glass is none, and the transport
    // visibility queries (occluded, shadowTransmittance, occludedSkipHair, walkFibers) count it
    // blocked: light reaches through such a region only along a walk that marches it
    // (GRIN-STRAIGHT-CONNECT). A box or sphere bound is exact; an implicit or mesh one is looked
    // through at the marcher's own step, the resolution the march bends at. The callers test geometry
    // first, so a segment a wall already blocks pays nothing here.
    bool crossesGrin(const Vec3& o, const Vec3& dir, double maxDist) const {
        if (!bendsAny) return false;
        PatTables tabs{};
        bool tabsSet = false;
        for (const Medium& md : media) {
            if (!md.enabled || !md.bends()) continue;
            double ta, tb;
            if (!md.clipToBounds(o, dir, 0.0, maxDist, ta, tb)) continue;
            if (!md.bounded || md.boundShape == MediumBound::Sphere || md.boundShape == MediumBound::Box)
                return true;
            if (!tabsSet) { tabs = patTables(); tabsSet = true; }
            const double step = md.iorStep > 0.0 ? md.iorStep : (tb - ta) / 64.0;   // the march's own
            for (double t = ta; t <= tb; t += step)
                if (md.insideBound(o + dir * t, &tabs)) return true;
            if (md.insideBound(o + dir * tb, &tabs)) return true;
        }
        return false;
    }
    // occluded() less the GRIN rule: geometry alone, for the probes that ask what is THERE (the
    // cavity pattern, the gather footprint, the sky's entry past haze) rather than what light reaches.
    // `skipPassThrough`: a gel or half mirror, or an instance that may hold one (instancePassesStraight),
    // does not block; one the segment meets sets `*metPT` (where given), and camLegThrough then walks it.
    bool occludedGeometry(const Vec3& o, const Vec3& dir, double maxDist, double tmin = kTminEps,
                          bool camLeg = false, double curveTmin = 0.0, bool skipPassThrough = false,
                          bool* metPT = nullptr) const {
        tmin = tminOr(tmin);
        ++raystats::tls;
        Ray r{o, dir, curveTmin};
        const size_t nT = tris.size();
        const size_t nS = spheres.size();
        const size_t nI = implicits.size();
        const size_t nC = curveSegs.size();
        const double seg = maxDist - tmin;
        const TriShear sh = makeTriShear(r.d);   // watertight shear for world tris: once per ray
        const CurveRay cray = nC ? makeCurveRay(r.d) : CurveRay{};   // see closestHit
        const PatTables tabs = patTables();      // see closestHit
        const bool camHide = camLeg && camHiddenAny;      // see closestHit's `camHide`
        const bool skipPT = skipPassThrough && passThroughAny;
        const auto hidden = [&](int matId) {
            return camHide && matId >= 0 && matId < (int)mats.size() && mats[matId].hideCamera;
        };
        const auto passes = [&](int matId) {
            return skipPT && matId >= 0 && matId < (int)mats.size() && passesStraight(mats[(size_t)matId]);
        };
        const auto blocks = [&](bool hit, int matId) {   // a hit on what passes light is noted, not a block
            if (!hit) return false;
            if (!passes(matId)) return true;
            if (metPT) *metPT = true;
            return false;
        };
        return traverseWorldAny(r, tmin, seg, [&](int prim) {
            Hit h; h.t = seg;
            if (prim < (int)nT)             { const Tri& t = tris[prim];
                                              return !hidden(t.matId) &&
                                                     blocks(intersectTriNow(sh, r, t, tmin, h), t.matId); }
            if (prim < (int)(nT + nS))      { const Sphere& s = spheres[prim - nT];
                                              return !hidden(s.matId) &&
                                                     blocks(intersectSphereNow(r, s, tmin, h), s.matId); }
            if (prim < (int)(nT + nS + nI)) { const Implicit& im = implicits[prim - nT - nS];
                                              return !hidden(im.matId) &&
                                                     blocks(intersectImplicitNow(r, im, tmin, h, &tabs, /*anyHit=*/true),
                                                            im.matId); }
            if (prim < (int)(nT + nS + nI + nC)) {
                const CurveSeg& cs = curveSegs[prim - nT - nS - nI];
                return !hidden(cs.matId) &&
                       blocks(intersectCurveNow(cray, r, cs, curveMin(r, tmin), h, /*anyHit=*/true), cs.matId);
            }
            // An instance that may pass light straight on: what of it does is noted, triangle by triangle
            // (one material overriding the whole placement's), and left to camLegThrough's walk.
            const MeshInstance& inst = instances[prim - nT - nS - nI - nC];
            if (!(skipPT && instancePassesStraight(inst))) return occludedInstanceNow(r, inst, tmin, seg, vcolData());
            if (inst.matOverride >= 0) return blocks(occludedInstanceNow(r, inst, tmin, seg, vcolData()), inst.matOverride);
            return occludedInstancePastNow(r, inst, tmin, seg, vcolData(), passes, metPT);
        });
    }

    // Every face ray `r` crosses with t in [tmin, tMax), curves unseen, handed to leaf(h, tMax) one at a
    // time: each primitive's nearest crossing there, and every triangle of an instance on its own, so of
    // two faces lying on each other -- boxes touching, a mesh's two pieces -- both are seen, where a
    // nearest-hit query returns one. `h` is in world space, as closestHit would return it (less the
    // shading touches: no normal map, no back-face swap). The leaf may lower tMax, which prunes what
    // lies beyond. Device twin dForEachCrossing.
    template <class Leaf>
    void forEachCrossing(const Ray& r, double tmin, double& tMax, Leaf&& leaf) const {
        ++raystats::tls;
        const size_t nT = tris.size(), nS = spheres.size(), nI = implicits.size(), nC = curveSegs.size();
        const TriShear sh = makeTriShear(r.d);
        const PatTables tabs = patTables();
        traverseWorldClosest(r, tmin, tMax, [&](int prim, double& tm) {
            Hit h; h.t = tm;
            if (prim < (int)nT) {
                if (intersectTriNow(sh, r, tris[(size_t)prim], tmin, h)) leaf(h, tm);
            } else if (prim < (int)(nT + nS)) {
                if (intersectSphereNow(r, spheres[(size_t)prim - nT], tmin, h)) leaf(h, tm);
            } else if (prim < (int)(nT + nS + nI)) {
                if (intersectImplicitNow(r, implicits[(size_t)prim - nT - nS], tmin, h, &tabs)) leaf(h, tm);
            } else if (prim >= (int)(nT + nS + nI + nC)) {
                const MeshInstance& inst = instances[(size_t)prim - nT - nS - nI - nC];
                const Ray lr = instanceLocalRay(inst, r);
                const Blas& bl = blasList[(size_t)inst.blasId];
                const TriShear lsh = makeTriShear(lr.d);
                bl.bvh.traverseClosest(lr, tmin, tm, [&](int lp, double& tml) {
                    Hit lh; lh.t = tml;
                    if (!intersectTri(lsh, lr, bl.tris[(size_t)lp], tmin, lh, vcolData())) return;
                    instanceHitOut(inst, lh);
                    leaf(lh, tml);
                });
            }
        }, nullptr, /*skipHair=*/true);
    }

    // Fraction of a shadow ray that SURVIVES to `maxDist`: 1 clear, 0 blocked, and in between
    // when it crosses hair whose `opacity` is below 1. Opaque geometry still early-outs, so a
    // scene with no transparent fiber costs exactly what occluded() costs plus one branch per
    // fiber hit.
    //
    // Deterministic, not stochastic: the coverages MULTIPLY along the ray. A random accept /
    // reject per fiber would also be unbiased but would put noise into every shadow, and hair
    // shadows are exactly where noise is most visible.
    double shadowTransmittance(const Vec3& o, const Vec3& dir, double maxDist,
                               double tmin = kTminEps, double curveTmin = 0.0,
                               bool camLeg = false) const {
        tmin = tminOr(tmin);
        ++raystats::tls;
        Ray r{o, dir, curveTmin};
        const size_t nT = tris.size();
        const size_t nS = spheres.size();
        const size_t nI = implicits.size();
        const size_t nC = curveSegs.size();
        const double seg = maxDist - tmin;
        if (!(seg > 0.0)) return 1.0;
        const TriShear sh = makeTriShear(r.d);
        const CurveRay cray = nC ? makeCurveRay(r.d) : CurveRay{};
        const PatTables tabs = patTables();
        // `hide_camera` on a camera leg, exactly as occluded(): a hidden primitive is
        // skipped before it is intersected. Needed by the bidirectional t=1 splats.
        const bool camHide = camLeg && camHiddenAny;
        const auto hidden = [&](int matId) {
            return camHide && matId >= 0 && matId < (int)mats.size() && mats[matId].hideCamera;
        };
        double T = 1.0;
        const bool hardBlock = traverseWorldAny(r, tmin, seg, [&](int prim) -> bool {
            Hit h; h.t = seg;
            if (prim < (int)nT)             return !hidden(tris[prim].matId) && intersectTriNow(sh, r, tris[prim], tmin, h);
            if (prim < (int)(nT + nS))      return !hidden(spheres[prim - nT].matId) && intersectSphereNow(r, spheres[prim - nT], tmin, h);
            if (prim < (int)(nT + nS + nI)) return !hidden(implicits[prim - nT - nS].matId) && intersectImplicitNow(r, implicits[prim - nT - nS], tmin, h, &tabs, true);
            if (prim < (int)(nT + nS + nI + nC)) {
                const CurveSeg& cs = curveSegs[prim - nT - nS - nI];
                const Material& cm = mats[(size_t)cs.matId];
                const bool soft = (cm.type == MatType::Hair) &&
                                  (cm.hairOpacity < 1.0 || cm.hairOpacityPat >= 0);
                if (hidden(cs.matId)) return false;
                if (!soft) return intersectCurveNow(cray, r, cs, curveMin(r, tmin), h, true);
                // A transparent fiber: resolve the hit fully (anyHit skips the surface
                // parameters a bound opacity pattern needs) and attenuate rather than block.
                if (!intersectCurveNow(cray, r, cs, curveMin(r, tmin), h, false)) return false;
                double op = cm.hairOpacity;
                if (cm.hairOpacityPat >= 0) op *= slotPatMul(*this, cm.hairOpacityPat, h);
                op = op < 0.0 ? 0.0 : (op > 1.0 ? 1.0 : op);
                T *= (1.0 - op);
                return T <= 1e-4;          // effectively opaque: stop walking
            }
            return occludedInstanceNow(r, instances[prim - nT - nS - nI - nC], tmin, seg, vcolData());
        });
        if (hardBlock) return 0.0;
        return (T > 0.0 && crossesGrin(o, dir, maxDist)) ? 0.0 : T;   // after the geometry (occluded)
    }

    // How far a shadow ray of length `dist` that ENDS ON a sampled surface point may run: it
    // stops short, so it does not hit the surface it is aimed at and report itself occluded.
    // Relative (1e-5: 10 um at 1 m, 4 mm at 400 m), because a near-tangent hit on a sphere is
    // reached by the sampler and the intersector by different routes that disagree by
    // O(r * sqrt(eps)); `absEps` is the floor for near geometry, and 0 means "do not shorten"
    // (a distant sun's far end is the scene's exit, not a surface). The device's twin is
    // render_cuda.cu's connMaxT.
    static double connMaxT(double dist, double absEps) {
        if (absEps <= 0.0) return dist;
        const double e = dist * 1e-5;
        return dist - (e > absEps ? e : absEps);
    }

    // Visibility of a TARGET point from an origin `o` already moved off its own surface. The ray
    // is aimed from the moved origin (PBRT's SpawnRayTo). Aimed along the direction from the
    // unmoved point instead, a move of s carries the ray's end up to s / cos(a) past the
    // target's surface, a being the angle the ray meets it at, so a grazing connection strikes
    // the very light it samples and counts as shadowed, whatever the far-end shortening. `farClear`
    // stops it short of a fiber target's tube as well; the other arguments are occluded()'s.
    // Only the query is re-aimed: the estimator keeps its directions, distances and densities.
    // The device's twin is occludedTo.
    bool occludedTo(const Vec3& o, const Vec3& target, double absEps, double tmin = kTminEps,
                    bool camLeg = false, double curveTmin = 0.0, double farClear = 0.0) const {
        const Vec3 tv = target - o;
        const double td = length(tv);
        if (!(td > 0.0)) return false;
        return occluded(o, tv / td, connMaxT(td, absEps) - farClear, tmin, camLeg, curveTmin);
    }
    // shadowTransmittance() to a target point, aimed and shortened as occludedTo() does.
    double shadowTransmittanceTo(const Vec3& o, const Vec3& target, double absEps,
                                 double tmin = kTminEps) const {
        const Vec3 tv = target - o;
        const double td = length(tv);
        if (!(td > 0.0)) return 1.0;
        return shadowTransmittance(o, tv / td, connMaxT(td, absEps), tmin);
    }

    // Like occluded(), but fibers are INVISIBLE to it: only non-hair geometry blocks.
    //
    // This is the visibility half of the density-grid path (`-dual-grid`). When a coat's
    // attenuation is read off a `FurGrid` instead of by walking strands, something still has
    // to answer "is there a wall between this fiber and the light?", and `occluded` cannot:
    // it stops at the first strand and reports the coat itself as a blocker. Splitting the
    // question this way is also what makes the grid pay — unlike `walkFibers`, this one CAN
    // early-out on the first opaque hit, and in a coat's own shadow it almost always does.
    bool occludedSkipHair(const Vec3& o, const Vec3& dir, double maxDist, double tmin = kTminEps) const {
        tmin = tminOr(tmin);
        ++raystats::tls;
        Ray r{o, dir};
        const size_t nT = tris.size();
        const size_t nS = spheres.size();
        const size_t nI = implicits.size();
        const size_t nC = curveSegs.size();
        const double seg = maxDist - tmin;
        if (!(seg > 0.0)) return false;
        const TriShear sh = makeTriShear(r.d);
        const CurveRay cray = nC ? makeCurveRay(r.d) : CurveRay{};
        const PatTables tabs = patTables();
        const auto leaf = [&](int prim) {
            Hit h; h.t = seg;
            if (prim < (int)nT)             return intersectTriNow(sh, r, tris[prim], tmin, h);
            if (prim < (int)(nT + nS))      return intersectSphereNow(r, spheres[prim - nT], tmin, h);
            if (prim < (int)(nT + nS + nI)) return intersectImplicitNow(r, implicits[prim - nT - nS], tmin, h, &tabs, /*anyHit=*/true);
            if (prim < (int)(nT + nS + nI + nC)) {
                // A curve, but not necessarily a FIBER: grass and wire are curves too, and a
                // curve whose material is not Hair is ordinary opaque geometry that must
                // still block. Only the ones the grid summarises are skipped.
                const CurveSeg& cs = curveSegs[prim - nT - nS - nI];
                if (isHairCurve(cs)) return false;
                return intersectCurveNow(cray, r, cs, curveMin(r, tmin), h, /*anyHit=*/true);
            }
            return occludedInstanceNow(r, instances[prim - nT - nS - nI - nC], tmin, seg, nullptr);
        };
        // The no-hair tree matters MORE here than in closestHit: an any-hit query that
        // rejects every fiber it reaches can never early-out inside a coat, so on `bvh` this
        // walks the whole coat before concluding "not blocked". On the filtered tree it walks
        // only the geometry that can actually block.
        return traverseWorldAny(r, tmin, seg, leaf, /*skipHair=*/true) || crossesGrin(o, dir, maxDist);
    }

    // Like occluded(), but a shadow ray through a COAT does not stop at the first strand:
    // it reports every fiber it crosses and keeps going. This is the "ray shooting"
    // implementation of Zinke et al. 2008 §4.1.1 — the accurate one, as opposed to their
    // voxelised forward-scattering maps or deep-opacity-map GPU variant, both of which
    // exist to avoid retracing and neither of which a ray tracer needs.
    //
    // Returns false the moment anything that is not a fiber blocks the segment; otherwise
    // true, having called `onFiber(hit)` once per strand crossed.
    //
    // THIS IS ONE TRAVERSAL, NOT ONE PER STRAND. The obvious implementation — closestHit,
    // step past the strand, repeat — costs a full root-down BVH descent per crossing, and a
    // coat crosses dozens, so it made `-dual-scatter` about 3x SLOWER than the brute-force
    // path tracing it was meant to replace. Riding `traverseAny` instead visits every
    // primitive overlapping the segment exactly once (`primIdx` is a permutation, so no
    // primitive is reported twice) and costs one descent total.
    //
    // Order does not matter, which is what makes that legal: T_f is a product and sigma_f^2
    // a sum, both commutative, and if anything opaque overlaps the segment at all the whole
    // connection is dark no matter where along it the blocker sits. So the callback returns
    // "true = stop" only for a blocker, and fiber crossings accumulate as a side effect.
    //
    // The caller is expected to start the ray already clear of the strand it is standing on
    // (hairExitOffset), since nothing here excludes a self-hit.
    //
    // `maxCrossings` bounds the cost: a dense coat's transmittance is a product of numbers
    // below 1, so by the time this many strands have been crossed there is nothing left to
    // carry and stopping early is a rounding error, not a cutoff artefact. `tmin0`: as occluded()'s.
    template <class F>
    bool walkFibers(const Vec3& o, const Vec3& dir, double maxDist, F&& onFiber,
                    int maxCrossings = 64, double tmin0 = kTminEps) const {
        const Ray r{o, dir};
        const double tmin = tminOr(tmin0);
        const double seg  = maxDist - tmin;
        if (!(seg > 0.0)) return true;
        const size_t nT = tris.size();
        const size_t nS = spheres.size();
        const size_t nI = implicits.size();
        const size_t nC = curveSegs.size();
        const TriShear sh = makeTriShear(r.d);
        const CurveRay cray = nC ? makeCurveRay(r.d) : CurveRay{};
        const PatTables tabs = patTables();
        int crossed = 0;
        const bool blocked = traverseWorldAny(r, tmin, seg, [&](int prim) {
            Hit h; h.t = seg;
            if (prim < (int)nT)             return intersectTriNow(sh, r, tris[prim], tmin, h);
            if (prim < (int)(nT + nS))      return intersectSphereNow(r, spheres[prim - nT], tmin, h);
            if (prim < (int)(nT + nS + nI))
                return intersectImplicitNow(r, implicits[prim - nT - nS], tmin, h, &tabs, /*anyHit=*/true);
            if (prim < (int)(nT + nS + nI + nC)) {
                // A fiber: full hit data, since the model needs the axis and the impact
                // parameter, not just "something is there".
                if (!intersectCurveNow(cray, r, curveSegs[prim - nT - nS - nI], curveMin(r, tmin), h)) return false;
                if (h.matId < 0 || h.matId >= (int)mats.size()) return true;
                if (mats[h.matId].type != MatType::Hair || h.fiberRadius <= 0.0) return true;
                if (crossed < maxCrossings) { ++crossed; onFiber(h); }
                return false;                                  // keep going through the coat
            }
            return occludedInstanceNow(r, instances[prim - nT - nS - nI - nC], tmin, seg, nullptr);
        });
        return !blocked && !crossesGrin(o, dir, maxDist);   // a straight segment across a bending region
    }

    // --- deterministic sampling helpers for emitterSeal ---------------------------
    // Van der Corput radical inverse in base `b`: a low-discrepancy 1D sequence.
    static double vdc(int i, int b) {
        double f = 1.0 / b, r = 0.0;
        for (int n = i; n > 0; n /= b) { r += f * (n % b); f /= b; }
        return r;
    }
    // Uniform direction in the cone of half-angle acos(cosMin) about `axis`, given a
    // cosine already drawn in [cosMin, 1] and an azimuth uniform `u`.
    static Vec3 coneDir(const Vec3& axis, double cz, double u) {
        const double sz = std::sqrt(std::max(0.0, 1.0 - cz * cz)), phi = 2.0 * PI * u;
        Vec3 t, b; onb(axis, t, b);
        return t * (sz * std::cos(phi)) + b * (sz * std::sin(phi)) + axis * cz;
    }
    // Uniform over the hemisphere about `n` (cz uniform in [0,1] is the solid-angle
    // -uniform draw; we want directions, not a cosine-weighted estimator).
    static Vec3 hemiDir(const Vec3& n, double u1, double u2) { return coneDir(n, u1, u2); }

    // What a light-seal probe found (see emitterSeal below).
    struct EmitterSeal {
        double sealed = 0.0;   // fraction of probed directions blocked by a specular surface
        int    probes = 0;     // directions that produced evidence (self-hits excluded)
        int    blockMat = -1;  // the material that blocked the most of them, or -1
    };

    // Diagnostic: is this emitter SEALED inside specular geometry?
    //
    // Next-event estimation is the only way a surface is lit in the Whitted preview
    // (mode W), and NEE is performed at exactly the material types for which
    // isSpecularType() is false — backward.h calls neeLight() from the Diffuse,
    // DiffuseTransmit and Fluorescent cases and nowhere else. A shadow ray is
    // furthermore blocked by ANY geometry, dielectrics very much included (see
    // occluded() above — "can't connect through specular", the SDS limitation).
    //
    // So when every direction leaving a light lands immediately on a specular surface
    // — an arc lamp sealed in its quartz envelope, a filament inside a mirrored
    // reflector — there is no vertex anywhere in the scene that this light can reach by
    // NEE, and mode W renders the whole thing pure black. Nothing is physically wrong
    // with the scene: it simply needs a transport that can refract *out* of the
    // enclosure (modes D/B/M), which is why such scenes select those modes.
    //
    // Deterministic (a stratified/van-der-Corput lattice, no rng), so the answer is
    // reproducible run to run. Hits on the emitter's own surface yield no evidence and
    // are excluded — a concave mesh light seeing itself still lights a room perfectly
    // well. Env/Sun emitters have no enclosure to speak of and report 0.
    EmitterSeal emitterSeal(const Emitter& e, int nSamples = 256) const {
        EmitterSeal out;
        if (e.shape == EmitterShape::Env || e.shape == EmitterShape::Sun) return out;
        std::vector<int> blockCount(mats.size(), 0);
        int blocked = 0;
        for (int i = 0; i < nSamples; ++i) {
            const double s1 = (i + 0.5) / nSamples;      // stratified along the surface
            const double s2 = vdc(i, 2), s3 = vdc(i, 3), s4 = vdc(i, 5);
            Vec3 y, nOut;
            if (e.shape == EmitterShape::Spot) { y = e.origin; nOut = e.beamDir; }
            else if (e.shape == EmitterShape::Glow) {   // its draw off a stream seeded from (s1, s2)
                if (!(emitterSamplePoint(*this, e, s1, s2, y, nOut) > 0.0)) continue;
            } else                               e.samplePoint(s1, s2, y, nOut);
            Vec3 d;
            if (e.collimated) d = e.beamDir;
            else if (e.shape == EmitterShape::Spot) {
                // Uniform inside the spot's outer cone — outside it the light emits
                // nothing, so a blocker there is no evidence of a seal.
                const double cz = 1.0 - s3 * (1.0 - e.spotCosOuter);
                d = coneDir(nOut, cz, s4);
            } else d = hemiDir(nOut, s3, s4);            // uniform over the outgoing hemisphere
            const Hit h = closestHit(Ray{y + nOut * 1e-5, d});
            if (!h.valid) { ++out.probes; continue; }    // escapes into open space
            if (e.matId >= 0 && matBase(h.matId) == e.matId) continue;   // the light's own surface
            ++out.probes;
            if (h.matId >= 0 && h.matId < (int)mats.size() &&
                isSpecularType(mats[h.matId].type)) { ++blocked; ++blockCount[h.matId]; }
        }
        if (out.probes > 0) out.sealed = (double)blocked / out.probes;
        int best = 0;
        for (size_t m = 0; m < blockCount.size(); ++m)
            if (blockCount[m] > best) { best = blockCount[m]; out.blockMat = (int)m; }
        return out;
    }

    // The authored name of the mesh object carrying material `matId`, or nullptr. Only
    // meshes record a name (MeshGroup), which is enough for the seal diagnostic: an
    // enclosure is a shell, and shells are modelled as meshes.
    const char* meshNameForMat(int matId) const {
        for (const auto& g : meshGroups) if (g.matId == matId) return g.name.c_str();
        return nullptr;
    }

    // AUTHORED MATERIAL NAMES, indexed by matId; empty where the loader had none (a material
    // built by an importer rather than declared in FTSL). Filled once at load from the parser's
    // name->index map -- a `Material` itself carries no name, which is why this exists.
    //
    // `meshNameForMat` above only answers for geometry that came in as a MESH. Everything else --
    // isosurface, CSG, quad, sphere -- had no name at all, so per-material diagnostics printed
    // `mat45` for exactly the things worth naming (M-GATHERAREA's `cap_gyroid` is an isosurface).
    std::vector<std::string> matNames;
    const char* matNameFor(int matId) const {
        if (matId < 0 || matId >= (int)matNames.size() || matNames[matId].empty()) return nullptr;
        return matNames[matId].c_str();
    }

    // Linear-scan reference (pre-BVH), kept for the -checkbvh self-test.
    Hit closestHitLinear(const Ray& r, double tmin = kTminEps) const {
        tmin = tminOr(tmin, r);
        Hit h;
        const TriShear sh = makeTriShear(r.d);
        for (const auto& t : tris)     intersectTriNow(sh, r, t, tmin, h);
        for (const auto& s : spheres)  intersectSphereNow(r, s, tmin, h);
        const PatTables tabs = patTables();
        for (const auto& im : implicits) intersectImplicitNow(r, im, tmin, h, &tabs);
        // Curve segments are part of the reference too. Omitting them did not make
        // `-checkbvh` weaker, it made it WRONG: the BVH found every strand the linear
        // scan couldn't, so the cross-check reported thousands of "mismatches" on any
        // scene with fibers (curve_basics: 4390/2M) and a real BVH regression would
        // have been invisible in the noise.
        if (!curveSegs.empty()) {
            const CurveRay cray = makeCurveRay(r.d);
            for (const auto& cs : curveSegs) intersectCurveNow(cray, r, cs, curveMin(r, tmin), h);
        }
        for (const auto& inst : instances) intersectInstanceNow(r, inst, tmin, h, nullptr);
        markBackFace(h);
        markPatSide(h);
        applyNormalMap(h);
        return h;
    }
};

// COMPOUND-DOUBLE-PICK: whether a photon arriving at the compound `m` (a mix, or a layered stack's
// bodies) is gathered there: whether some lobe a camera walk can resolve it to takes a density
// estimate -- a diffuse lobe that is no gatherless strand, or a diffuse_transmit one. The photon pass
// deposits at such a surface BEFORE its own pick, at full power: the camera walk picks a lobe too,
// with the lobe's probability, so a deposit made after the photon's pick carried that probability a
// second time (a mix's diffuse weight squared; a coat's Fresnel taken on the way in and again on the
// way out). Device twin dCompoundGathers.
inline bool compoundGathers(const Scene& scene, const Material& m, double fiberRadius) {
    if (m.type != MatType::Mix && m.type != MatType::Layered) return false;
    for (int c : m.mixChildren) {
        if (c < 0 || c >= (int)scene.mats.size()) continue;
        const Material& k = scene.mats[(size_t)c];
        if (k.reflectsNothing) continue;
        if (k.type == MatType::DiffuseTransmit) return true;
        if (k.type == MatType::Diffuse && !gatherlessStrand(k, fiberRadius)) return true;
    }
    return false;
}

// Whether the photon gathers count a face of material `m` (unresolved; `fiberRadius` the hit's, 0
// off a curve) as one that holds photons: what the photon pass deposits on, and the fluorescent
// surface every gather treats as one. The coverage probes and -gageom's march pass through any
// other: a specular face (above the gather's plane), a strand, a compound none of whose lobes
// gathers. Device twin dHoldsPhotons.
inline bool holdsPhotons(const Scene& scene, const Material& m, double fiberRadius) {
    if (m.reflectsNothing) return false;
    switch (m.type) {
        case MatType::Diffuse:         return !gatherlessStrand(m, fiberRadius);
        case MatType::DiffuseTransmit:
        case MatType::Fluorescent:     return true;
        case MatType::Mix:
        case MatType::Layered:         return compoundGathers(scene, m, fiberRadius);
        default:                       return false;
    }
}

// Whether light crosses a face of material `m` (unresolved): glass, a filter, a half mirror, a thin
// film or stack clear at 550 nm, a diffuse transmitter, or a compound with such a lobe. The
// footprint's crossing count takes every other face it meets above the gather's plane: a solid
// standing on the surface shadows the floor under it, whether or not its own faces hold photons.
// Device twin dPassesLight.
inline bool passesLight(const Scene& scene, const Material& m) {
    const auto leaf = [](const Material& k) {
        switch (k.type) {
            case MatType::Dielectric: case MatType::Filter: case MatType::HalfMirror:
            case MatType::DiffuseTransmit:                   return true;
            case MatType::ThinFilm: case MatType::Multilayer: return !k.coatOpaque(550.0);
            default:                                         return false;
        }
    };
    if (m.type != MatType::Mix && m.type != MatType::Layered) return leaf(m);
    for (int c : m.mixChildren)   // a stack's bodies: the coat lets light into them
        if (c >= 0 && c < (int)scene.mats.size() && leaf(scene.mats[(size_t)c])) return true;
    return false;
}

// ---- Is a SPECTRAL BEAM BUNDLE valid in this scene? ---------------------------------------
// A photon beam that carries several wavelengths (photonbeams.h, `-beamspec`) shares ONE
// geometry and — decisively — ONE pair of transmittance marches between all of them, because
// those marches are the dominant cost of the beam gather. That sharing is exact only when
// every medium's EXTINCTION is wavelength-independent: Tr = exp(-integral sigma_t) is then the
// same number for the hero and for every secondary, and all that differs per wavelength is the
// cheap `sigma_s * phase * CIE` tail, which the gather does evaluate per wavelength.
//
// If some medium's sigma_t is chromatic — a coloured absorber, say — the shared march would
// hand a secondary the HERO's attenuation, which is simply the wrong number: a wavelength-
// dependent BIAS, not noise. There is no cheap repair (a per-wavelength march is exactly the
// cost the bundle exists to avoid), so the honest answer is to refuse the bundle in such a
// scene and deposit classic monochromatic beams, which are unbiased there and always were.
//
// The test SAMPLES sigma_t across the visible band rather than inspecting the spectra's
// representation, because a Medium's sigma_a/sigma_s can each be any Spectrum — constant, RGB,
// tabulated, blackbody — and only their SUM has to be flat; two chromatic halves that cancel
// are a perfectly good achromatic extinction. The tolerance is relative and generous: a
// rounding-level ripple in a tabulated grey spectrum must not disqualify a scene.
//
// Lives in scene.h, next to the Medium it interrogates, because BOTH deposit paths need it —
// the CPU one in photonmap_render.h and the CUDA one in render_cuda.cu, which cannot include
// the former.
// ---- Is THIS MEDIUM's gather-time spectral tail wavelength-independent? -------------------
// The beam gather's per-wavelength factors are exactly three: sigma_s at the gather point, the
// phase function at the scattering angle, and CIE. A medium for which the first two are FLAT
// across the band contributes nothing to the colour of a beam except through CIE — which means
// a beam lying in it, on a wavelength-independent path, can be folded at the emitter's mean CIE
// (Emitter::cieMean) instead of at one sampled wavelength, with NO chromatic variance at all.
// See photonbeams.h, ACHROMATIC-PATH BEAMS.
//
// Two things disqualify a medium, and both are real cases in the same scene:
//   * a RAINBOW phase table — the whole point of it is that the phase IS a function of
//     wavelength, so the bow only exists if each beam keeps its own lambda;
//   * a chromatic sigma_s — a medium that scatters blue more than red genuinely colours the
//     light it scatters, and the mean CIE would erase that.
// Extinction is NOT tested here: it enters through the two transmittance marches, which are
// shared across the whole segment (all media, not just this one), so the scene-wide
// beamSpectralOK below is what guards it.
//
// Per MEDIUM rather than per scene on purpose. gallery_rain holds an achromatic HG cloud and a
// chromatic rainbow rain curtain at once; the cloud must get the noise-free fold and the rain
// must not, and a scene-wide test would have to refuse both.
// Reader for the flag Scene::build() baked (Medium::achro). A free function so the two beam
// files can ask for it by the name the design talks about, without either of them having to
// know that the answer is cached rather than computed.
inline bool mediumAchromatic(const Medium& m) { return m.achro != 0; }


inline bool beamSpectralOK(const Scene& scene) {
    for (const Medium& m : scene.media) {
        double lo = 1e300, hi = -1e300;
        for (int i = 0; i <= 32; ++i) {
            const double lam = LAMBDA_MIN + (LAMBDA_MAX - LAMBDA_MIN) * (double)i / 32.0;
            const double st = m.sigmaT(lam);
            lo = std::min(lo, st); hi = std::max(hi, st);
        }
        if (hi <= 0.0) continue;                  // a medium that never extinguishes is fine
        if ((hi - lo) > 1e-4 * hi) return false;  // chromatic extinction: no bundle
    }
    return true;
}

// PatOp::Tex sampler: the LINEAR grayscale value of one of the Scene's image
// textures (Texture::scalarAt — the same sampler roughness / film-thickness maps
// use, and the exact twin of the device's dTexScalarAt). Installed into a PatCtx by
// bindPatTex so pattern.h itself never has to know what a Texture is.
inline double scenePatTexSample(const void* self, int idx, double u, double v) {
    const Scene& s = *static_cast<const Scene*>(self);
    if (idx < 0 || idx >= (int)s.textures.size()) return 0.0;
    return s.textures[idx].scalarAt(u, v);
}
inline void bindPatTex(PatCtx& c, const Scene& s) {
    c.texFn = &scenePatTexSample;
    c.texSelf = &s;
}

// PatOp::Grid / PatOp::Scatter tables. Unlike textures these need no callback: the
// samplers live in pattern.h and read plain POD (headers + one flat float pool), which
// is exactly the layout the GPU uploads, so host and device share one code path.
//
// Two shapes of the same three pointers, because there are two kinds of caller:
//  - `Scene::patTables()` for code that only forwards the tables onward — the field /
//    isosurface / medium evaluators, which take a `const PatTables*` and build their
//    PatCtx internally.
//  - `bindPatData(c, scene)` for code holding a PatCtx it built itself.
inline void bindPatData(PatCtx& c, const Scene& s) {
    PatTables t = s.patTables();
    patBindTables(c, &t);
}

// Publish every scene-owned pattern table into a context. Call this (not the
// individual binders) wherever a PatCtx is built by hand, so a newly added table
// can't be silently missed at one site.
inline void bindPatScene(PatCtx& c, const Scene& s) {
    bindPatTex(c, s);
    bindPatData(c, s);
}

// ---- The frame's time (FTSL-TIME 36a): Scene's time members, declared with `time` ----------
inline int Scene::addTimeProgram(const PatNode* p, int n) {
    if (!p || n <= 0) return -1;
    for (size_t k = 0; k < timeOff.size(); ++k) {
        if (timeLen[k] != n) continue;
        bool same = true;
        for (int i = 0; i < n && same; ++i) {
            const PatNode& a = timePool[(size_t)timeOff[k] + (size_t)i];
            same = a.op == p[i].op && std::memcmp(&a.a, &p[i].a, sizeof(double)) == 0;
        }
        if (same) return (int)k;
    }
    timeOff.push_back((int)timePool.size());
    timeLen.push_back(n);
    timePool.insert(timePool.end(), p, p + n);
    timeVals.push_back(0.0);
    const size_t k = timeOff.size() - 1;
    timeVals[k] = evalTimeProgram(k);
    return (int)k;
}

inline double Scene::evalTimeProgram(size_t k) const {
    PatCtx c;
    bindPatScene(c, *this);   // a time program may sample a table at a time (`grid:zoom(t)`)
    c.t = time;
    return patternEval(timePool.data() + timeOff[k], timeLen[k], c);
}

inline bool Scene::setTime(double t) {
    lastTimeMovedGeometry = false;
    if (!hasTimePrograms() || t == time) { time = t; return false; }
    time = t;
    // Every time program takes the new time's value. One whose value is the last frame's bit for bit
    // changed nothing, and nor does one nothing rendered reads (markTimeLive): what reads only such
    // programs is kept, and a frame on which no rendered value changed is the last frame's scene.
    std::vector<char> changed(timeVals.size(), 0);
    bool any = false;
    for (size_t k = 0; k < timeOff.size(); ++k) {
        const double v = evalTimeProgram(k);
        if (std::memcmp(&v, &timeVals[k], sizeof v) != 0 && k < timeLive.size() && timeLive[k]) {
            changed[k] = 1;
            any = true;
        }
        timeVals[k] = v;
    }
    if (!any) return false;
    lastTimeRemade = refreshTimeProducts(changed);
    generation = newGeneration();
    return true;
}

inline std::string Scene::refreshTimeProducts(const std::vector<char>& changed) {
    const auto readsChanged = [&](const std::vector<PatNode>& prog) {
        for (const PatNode& nd : prog)
            if (nd.op == PatOp::TimeVal) {
                const size_t k = (size_t)nd.a;
                if (k < changed.size() && changed[k]) return true;
            }
        return false;
    };
    std::string said;
    const auto say = [&](const std::string& part) { said += (said.empty() ? "" : "; ") + part; };
    const PatTables tabs = patTables();
    bool fieldChanged = false;
    for (size_t i = 0; i < implicits.size(); ++i) {
        Implicit& im = implicits[i];
        if (!readsChanged(im.exprNodes)) continue;
        fieldChanged = true;
        if (!im.lipEstimated) continue;
        im.lipschitz = im.estimateLipschitz(&tabs);
        say(implicitLabel(i) + "'s Lipschitz bound");
    }
    lastTimeMovedGeometry = fieldChanged;
    for (size_t i = 0; i < media.size(); ++i) {
        Medium& m = media[i];
        // The majorant and its grid are made from the carved density -- the density field and the
        // bound's -- and the inside sign from the bound's field alone; a changed index (`ior`) is
        // read where it is evaluated and makes nothing.
        const bool bound = readsChanged(m.boundFieldExpr);
        const bool dens = readsChanged(m.density);
        if (!bound && !dens) continue;
        std::string what;
        if (bound && m.boundSignFromField) {
            m.boundInsideNeg = m.fieldInsideNegAtCentre(&tabs);
            what += "inside sign, ";
        }
        if (m.densityMaxEstimated) {
            m.densityMax = m.estimateDensityMax(&tabs);
            what += "majorant, ";
        }
        if (m.heterogeneous() && m.bounded && m.densityMax > 0.0) {
            if (!m.buildMajorant(&tabs, /*log=*/false))
                return said;   // stopped: the render it was for is stopping too
            what += "majorant grid, ";
        }
        if (!what.empty()) say("medium #" + std::to_string(i) + "'s " + what.substr(0, what.size() - 2));
    }
    // A light chosen by the light it emits (Emitter::selW) where its emission pattern, or the field
    // a Glow glows on, reads `t`: finalizeEmitters measures them again, and remakes what follows
    // from their weights (the selection CDF, the wavelength samplers, the light tree).
    size_t lights = 0;
    for (const Emitter& e : emitters) lights += emitterReads(e, readsChanged) ? 1 : 0;
    if (lights) {
        finalizeEmitters();
        say(std::to_string(lights) + " light" + (lights == 1 ? "'s" : "s'") + " selection weight" +
            (lights == 1 ? "" : "s") + " (and the light tree)");
    }
    // The solids around each light's births, where a solid's field moved (buildEnclosures).
    if (fieldChanged && anyEnterable) {
        buildEnclosures();
        say("the lights' enclosing solids");
    }
    return said;
}

template <class F> inline void Scene::forEachTimeReader(F&& fn) const {
    for (size_t i = 0; i < implicits.size(); ++i)
        fn([&] { return implicitLabel(i); }, implicits[i].exprNodes);
    for (size_t i = 0; i < media.size(); ++i) {
        fn([i] { return "medium #" + std::to_string(i) + "'s density"; }, media[i].density);
        fn([i] { return "medium #" + std::to_string(i) + "'s index"; }, media[i].ior);
        fn([i] { return "medium #" + std::to_string(i) + "'s bound"; }, media[i].boundFieldExpr);
    }
    // The materials a surface shows (build's record: a used mix's children and a layered stack's parts
    // too): their pattern slots, and their record bindings -- each driver or `slot =` expression, and
    // the stops of the channel it samples.
    std::vector<char> computed;
    const std::vector<char>& shown =
        matOnSurface.size() == mats.size() ? matOnSurface : (computed = surfaceMaterials());
    for (size_t mi = 0; mi < mats.size() && mi < shown.size(); ++mi) {
        if (!shown[mi]) continue;
        const Material& mat = mats[mi];
        const auto who = [&, mi] {
            const char* nm = matNameFor((int)mi);
            return nm ? "material '" + std::string(nm) + "'" : "material #" + std::to_string(mi);
        };
        const auto slots = mat.patSlotValues();
        for (size_t k = 0; k < slots.size(); ++k)
            if (slots[k] >= 0 && (size_t)slots[k] < patterns.size())
                fn([&, k] { return who() + "'s " + Material::kPatSlotNames[k] + " pattern"; },
                   patterns[(size_t)slots[k]].nodes);
        for (const RecBinding& rb : mat.recBindings) {
            const char* slot = rb.slot == REC_SLOT_REFLECT ? "reflect" : rb.slot == REC_SLOT_ROUGHNESS ? "roughness" : "slot";
            fn([&] { return who() + "'s " + slot + (rb.recordIndex >= 0 ? " record driver" : " expression"); },
               rb.driver);
            if (rb.recordIndex < 0 || (size_t)rb.recordIndex >= records.size()) continue;
            const Record& rec = records[(size_t)rb.recordIndex];
            if (rb.channel < 0 || (size_t)rb.channel >= rec.channels.size()) continue;
            for (const RecStop& st : rec.channels[(size_t)rb.channel].stops)
                fn([&] { return who() + "'s " + slot + " record '" + rec.name + "' stops"; }, st.expr);
        }
    }
    // A light's emission profile (finalizeEmitters adopts it from its material) is read where the light
    // is drawn and in its selection weight, whether or not a surface shows that material: the profiles
    // of the lights whose material none shows (one that does was named above).
    for (size_t i = 0; i < emitters.size(); ++i) {
        const Emitter& e = emitters[i];
        if (e.emitPat < 0 || (size_t)e.emitPat >= patterns.size()) continue;
        if (e.matId >= 0 && (size_t)e.matId < shown.size() && shown[(size_t)e.matId]) continue;
        fn([i] { return "light #" + std::to_string(i) + "'s emission pattern"; }, patterns[(size_t)e.emitPat].nodes);
    }
}

inline void Scene::markTimeLive() {
    timeLive.assign(timeOff.size(), 0);
    timeLiveAny = false;
    if (timeOff.empty()) return;
    forEachTimeReader([&](const auto&, const std::vector<PatNode>& prog) {
        for (const PatNode& nd : prog)
            if (nd.op == PatOp::TimeVal && (size_t)nd.a < timeLive.size()) {
                timeLive[(size_t)nd.a] = 1;
                timeLiveAny = true;
            }
    });
}

inline std::string Scene::timeReport() const {
    if (!readsTime()) return "";
    std::string s;
    std::vector<std::string> seen;   // a record's stops, once however many bindings sample them
    forEachTimeReader([&](const auto& name, const std::vector<PatNode>& prog) {
        if (!patternReadsTime(prog)) return;
        const std::string who = name();
        if (std::find(seen.begin(), seen.end(), who) != seen.end()) return;
        seen.push_back(who);
        std::string part = who;
        for (size_t i = 0; i < implicits.size(); ++i)
            if (&prog == &implicits[i].exprNodes && implicits[i].lipEstimated)
                part += " (and the Lipschitz bound estimated from it)";
        for (size_t i = 0; i < media.size(); ++i)
            if ((&prog == &media[i].density || &prog == &media[i].boundFieldExpr) &&
                (media[i].densityMaxEstimated || media[i].majorant))
                part += " (and the majorant made from it)";
        s += (s.empty() ? "" : "; ") + part;
    });
    size_t lights = 0;
    for (const Emitter& e : emitters)
        lights += emitterReads(e, [](const std::vector<PatNode>& p) { return patternReadsTime(p); }) ? 1 : 0;
    if (lights) s += "; " + std::to_string(lights) + " light" + (lights == 1 ? "'s" : "s'") + " selection weight" +
                     (lights == 1 ? "" : "s");
    return s;
}

// ---------------------------------------------------------------------------
// `cavity` — the blocked fraction of a short hemispherical probe at a hit (O3 s2).
// ---------------------------------------------------------------------------
// Fires `scene.cavitySamples` short occlusion rays into the hemisphere around the
// shaded-side normal and returns the fraction blocked: 0 on a lone plane, ~0.5 in a
// right-angled interior corner, ->1 deep in a crevice.
//
// The direction set is a FIXED cosine-distributed Fibonacci spiral, not a random draw,
// and this is the load-bearing design decision rather than an optimisation. A pattern
// input is not a light-transport estimator: it is read many times per pixel by
// different tracers (a mix weight here, a roughness there, again on the light subpath),
// and every one of those reads must agree or the material itself becomes a source of
// variance that no amount of sampling averages away cleanly. A deterministic set makes
// `cavity` a true function of position — noise-free, identical on CPU and GPU, and
// stable frame to frame in an animation.
//
// The cost of determinism is BANDING: a fixed direction set can only produce
// cavitySamples+1 distinct values, so a smooth gradient becomes visible steps. That is
// why the count is authorable, and why the natural way to use `cavity` is through a
// `smoothstep` (which quantises anyway) or multiplied by a noise field (which hides the
// steps entirely) — exactly how the crevice-grime idiom already reads.
//
// Cosine weighting, not uniform: cavity stands in for how much ambient light reaches
// the point, and that is a cosine-weighted integral over the hemisphere. It also puts
// samples where the geometry actually occludes rather than wasting them near the
// grazing ring.
inline double cavityAt(const Scene& scene, const Hit& h) {
    const int N = scene.cavitySamples;
    if (N <= 0 || scene.cavityRadius <= 0.0) return 0.0;
    // Probe about the GEOMETRIC normal: using the shading normal would let an interpolated
    // normal tilt the hemisphere into the surface on a coarse mesh and self-report occlusion
    // that is not there. On the side being shaded -- the side the intersector decided, which
    // a normal map tipping n across the plane does not change -- except on a surface light
    // can cross, which is probed on its own side, ng's, from either side (patCtxFromHit).
    const Vec3 n = (h.back && !h.patOwnSide) ? h.ng * -1.0 : h.ng;
    Vec3 t, b;
    onb(n, t, b);
    // Offset along the normal by a hair to avoid re-hitting the surface we sit on.
    const double he = scene.hitEps(h);
    const Vec3 o = h.p + n * he;
    const double R = scene.cavityRadius;
    // Golden-angle spiral: the standard low-discrepancy hemisphere set, and the reason
    // a mere 16 rays already look even rather than clumped.
    const double golden = 3.14159265358979323846 * (3.0 - std::sqrt(5.0));
    int blocked = 0;
    for (int i = 0; i < N; ++i) {
        // Cosine-weighted: sin(theta) = sqrt(u) with u stratified at bin centres.
        const double u  = (i + 0.5) / (double)N;
        const double sr = std::sqrt(u);          // radius in the projected disc
        const double cz = std::sqrt(1.0 - u);    // cos(theta) — the cosine weight
        const double ph = golden * i;
        const Vec3 d = t * (sr * std::cos(ph)) + b * (sr * std::sin(ph)) + n * cz;
        if (scene.occludedGeometry(o, d, R, he)) ++blocked;
    }
    return (double)blocked / (double)N;
}

// Build a procedural-pattern evaluation context from a hit: world point (x,y,z) -- the hit
// moved a hair off the surface along h.ng (patNudgedPoint says why) --, implicit field
// value f (0 on non-implicit surfaces), normal, curvature, cavity, radius, and the scene's
// pattern tables (so `tex:<name>(u,v)` and `grid:<name>(…)` sampling inside a pattern work).
//
// The normal, curvature and cavity are those of the side being shaded -- the normal facing
// the ray, a bulge positive -- except on a surface light can cross (Material::patOwnSide),
// where they are the surface's own side's (the side ng faces) whichever way the ray came:
// light crossing it either way must read the same value (reciprocity: forward, backward and
// bidirectional estimators integrate the same thing). On an opaque surface light leaves on
// the side it arrived, so the shaded side is reciprocal already, and the winding -- which
// nothing else there shows, under two-sided shading -- does not decide what `ny` reads.
inline PatCtx patCtxFromHit(const Scene& scene, const Hit& h) {
    const bool own = h.back && h.patOwnSide;   // turn the normal and curvature to ng's side
    // `cavity` is filled here rather than by the intersector because it needs the whole
    // scene, and cached on the Hit because one shading point builds several PatCtxs.
    // Doubly gated — scene-wide (one compare for the overwhelming majority of scenes,
    // which never mention `cavity`) and then per-material, so a noise-textured surface
    // sitting next to a cavity-driven one is not charged cavitySamples occlusion rays
    // for a variable its own pattern never reads.
    if (scene.needsCavity && !h.cavityDone &&
        h.matId >= 0 && h.matId < (int)scene.mats.size() &&
        scene.mats[h.matId].readsCavity) {
        h.cavity = cavityAt(scene, h);
        h.cavityDone = true;
    }
    Vec3 q;
    patNudgedPoint(h.p.x, h.p.y, h.p.z, h.ng.x, h.ng.y, h.ng.z, h.pscale, q.x, q.y, q.z);
    Vec3 n = own ? h.n * -1.0 : h.n;
    double fw = h.fw, curv = own ? -h.curv : h.curv;
    // A moving primitive's patterns read the point carried back to the frame's instant, so the
    // texture travels with it through the shutter rather than the surface sliding through it.
    // One shading point builds several contexts, so the path's inverse is kept per thread.
    if (h.deformTri >= 0 && g_motionU >= 0.0) {
        // A deforming triangle: the point's barycentrics on the triangle where it is now, read on
        // the triangle where it sat at the instant; the normal carried from one face to the
        // other, and the footprint and curvature scaled by the change of the face's size.
        const Tri& t = scene.tris[(size_t)h.deformTri];
        Vec3 c[3];
        scene.deformedCorners(t, g_motionU, c);
        const Vec3 e1 = c[1] - c[0], e2 = c[2] - c[0], E1 = t.v1 - t.v0, E2 = t.v2 - t.v0;
        const Vec3 fNow = cross(e1, e2), fThen = cross(E1, E2);
        // The point: the hit's own barycentrics on the instant's triangle, by the same edge form
        // intersectTri takes a hit by, nudged off it as a hit there would be -- along its face
        // normal, on the side h.ng is on now.
        const Vec3 pThen = t.v0 + E1 * h.deformB1 + E2 * h.deformB2;
        const double aNow = length(fNow), aThen = length(fThen);
        // A face of no area at the instant has no normal there (t.gn is NaN): nudged along the
        // hit's own instead.
        const Vec3 ngThen = !(aThen > 0.0) ? h.ng : dot(h.ng, fNow) < 0.0 ? t.gn * -1.0 : t.gn;
        patNudgedPoint(pThen.x, pThen.y, pThen.z, ngThen.x, ngThen.y, ngThen.z, t.reach, q.x, q.y, q.z);
        if (aNow > 0.0 && aThen > 0.0) {
            // The normal by the inverse transpose of the linear map taking the face's edges now
            // to its edges then, and its unit normal now to its unit normal then: n's parts along
            // e1, e2 and the face normal, read against the dual basis of (E1, E2, the normal then).
            const Vec3 nNow = fNow * (1.0 / aNow), nThen = fThen * (1.0 / aThen);
            const Vec3 d1 = cross(E2, nThen) * (1.0 / aThen), d2 = cross(nThen, E1) * (1.0 / aThen);
            n = normalize(d1 * dot(n, e1) + d2 * dot(n, e2) + nThen * dot(n, nNow));
            const double k = std::sqrt(aThen / aNow);
            fw *= k;
            if (k > 0.0) curv /= k;
        }
    } else if (h.motionSet >= 0 && g_motionU >= 0.0) {
        const Affine D = scene.motionNow(h.motionSet), Dinv = scene.motionNowInverse(h.motionSet);
        q = Dinv.apply(q);
        n = normalize(D.applyDirTranspose(n));   // a normal maps by the inverse transpose
        bool nonUniform = false;   // and the footprint and curvature are lengths at the instant
        const double k = Dinv.uniformScale(nonUniform);
        fw *= k;
        if (k > 0.0) curv /= k;
    }
    // And a primitive in a `pattern_space object` group reads them in that group's own space,
    // so they stay on it however it is placed -- from frame to frame of an animation too. The
    // footprint and the curvature are lengths there too: in the group's units.
    if (h.patFrame >= 0) {
        const Scene::PatFrame& f = scene.patFrames[(size_t)h.patFrame];
        q = f.toObj.apply(q);
        n = normalize(f.toWorld.applyDirTranspose(n));
        bool nonUniform = false;
        const double k = f.toObj.uniformScale(nonUniform);   // group units per metre
        fw *= k;
        if (k > 0.0) curv /= k;
    }
    PatCtx c = makePatCtx(q, h.fieldVal, n, h.u, h.v, curv, h.cavity, fw);
    bindPatScene(c, scene);
    return c;
}

// Reflect-slot reflectance from a bound parametric record, if the material has a
// REC_SLOT_REFLECT binding. Returns true and sets `out` (constant-stop selector, or
// the driven sample at this hit); false when no record drives the reflect slot. The
// single point of truth so diffuse albedo AND specular tint (mirror/glossy/…) see
// identical record-driven reflectance.
inline bool recordReflectBound(const Scene& scene, const Material& m,
                               const Hit& h, double lambda, double& out) {
    const RecBinding* rb = m.recBindingFor(REC_SLOT_REFLECT);
    if (!rb || rb->recordIndex < 0 || rb->recordIndex >= (int)scene.records.size())
        return false;
    const Record& rec = scene.records[rb->recordIndex];
    const RecChannel& ch = rec.channels[rb->channel];
    if (rb->selStop >= 0 && rb->selStop < (int)ch.stops.size()) {
        out = ch.stops[rb->selStop].color(lambda);            // constant stop selector
    } else {
        double d = patternEval(rb->driver.data(), (int)rb->driver.size(),
                               patCtxFromHit(scene, h));
        out = recReflectanceAt(rec, ch, d, lambda);
    }
    return true;
}

// Per-hit multiplier from a scalar pattern bound to a SPECTRAL slot (`reflectPat` /
// `transmitPat`), clamped to [0,1] so a runaway formula can never manufacture energy.
// 1.0 when unbound, which is why the slot accessors can apply it unconditionally.
inline double slotPatMul(const Scene& scene, int pat, const Hit& h) {
    if (pat < 0 || pat >= (int)scene.patterns.size()) return 1.0;
    double p = scene.patterns[pat].eval(patCtxFromHit(scene, h));
    return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
}

inline double reflectPatMul(const Scene& scene, const Material& m, const Hit& h) {
    return slotPatMul(scene, m.reflectPat, h);
}

// Reflect-slot reflectance for the SPECULAR families (Mirror / Glossy / Grating /
// HalfMirror): the tint their lobe carries. Since 0.367.2 it is EXACTLY the albedo chain the
// diffuse lobe reads -- a bound record, else a bound texture, else the constant `reflect`
// spectrum; times the vertex colour and a bound reflect pattern; under a coat.
//
// It used to skip the texture and the vertex colour, on the grounds that these types never
// bind one. The glTF importer does: a metal's tint IS its base colour, texture and COLOR_0
// included (gltf.h -- a fully metallic material, and the metal lobe of `-import-metal mix`),
// and the importer folds the colour INTO the texture, leaving the constant white. So every
// textured glTF metal rendered untinted -- the blue metallic flakes of a glittered dress came
// out white. With no texture and no vertex colour the chain below does the same arithmetic in
// the same order the old body did (record|constant, pattern, coat), so an untextured specular
// material renders bit-identically.
inline double diffuseReflectance(const Scene& scene, const Material& m, const Hit& h, double lambda);
inline double reflectSlot(const Scene& scene, const Material& m,
                          const Hit& h, double lambda) {
    return diffuseReflectance(scene, m, h, lambda);
}

// Spectral reflectance of a hit's interpolated VERTEX COLOUR, at one wavelength.
//
// The file gave RGB and the tracer needs reflect(lambda), so this is the RGB -> spectrum
// lift every other colour in ftrace already goes through — the difference being that the
// colour here exists at no vertex and no texel. It is invented per hit by the barycentric
// blend, so the usual answer (fit it once at load, like an FTSL `rgb` or a texture's
// texels) has nothing to attach itself to.
//
// That is the same predicament stochastic tiling is in — it blends three crops and then
// owes the renderer a spectrum for a colour nobody authored — and it is already solved:
// upsample::coeffLut() tabulates the Jakob-Hanika sigmoid coefficients over the RGB cube
// on a sqrt-warped grid, and stochJhCoeff does the trilinear lookup. Reusing it means
//
//   * the COLOUR is what gets interpolated across the face, which is the quantity that
//     actually varies linearly there — interpolating pre-fitted coefficients instead
//     would be an approximation, and a worse one near black where they move fastest;
//   * nothing is fitted at load, so a 2 M-vertex scan costs no Gauss-Newton at all;
//   * the GPU tracer needs no separate path, since stochJhCoeff is STOCH_HD and the
//     device already carries the same table for tiling.
//
// Accuracy is the table's, measured in upsample.h: mean |dR| 1.4e-4, worst 4.3e-3.
inline double vertexColorReflectance(const Hit& h, double lambda) {
    double c[3];
    stochJhCoeff(upsample::coeffLut().data(), h.vcolR, h.vcolG, h.vcolB, c);
    const std::array<double, 3> cc{c[0], c[1], c[2]};
    return upsample::reflAt(cc, lambda);
}

// Diffuse albedo at a hit: a bound parametric record (highest priority), else the
// material's spatially-varying texture reflectance if one is bound (Phase 3b), else
// its constant `reflect` spectrum — and then scaled by a bound reflect pattern, which
// is what makes `reflect [0 1](u)` a greyscale ramp (its base spectrum is a flat 1.0).
// Shared by the forward tracer and the backward reference so both see identical albedo.
inline double diffuseReflectance(const Scene& scene, const Material& m,
                                 const Hit& h, double lambda) {
    double rv;
    if (!recordReflectBound(scene, m, h, lambda, rv)) {
        if (m.reflectTex >= 0 && m.reflectTex < (int)scene.textures.size()) {
            const Texture& tx = scene.textures[m.reflectTex];
            rv = (m.triplanarScale > 0.0)
                     ? tx.reflectanceTriplanar(h.p, h.ng, m.triplanarScale, lambda)
                     : tx.reflectanceAt(h.u, h.v, lambda);
        } else {
            rv = m.reflect(lambda);
        }
    }
    // Vertex colour MULTIPLIES the material's albedo, which is glTF's rule for COLOR_0
    // and degrades sensibly everywhere else: against a white material it IS the vertex
    // colour, and against a tinted one it tints further rather than overriding what the
    // scene asked for.
    if (h.hasVcol) rv *= vertexColorReflectance(h, lambda);
    rv = m.reflectPat < 0 ? rv : rv * reflectPatMul(scene, m, h);
    // UNDER A COAT: the albedo the rest of the renderer should see is the one the internal
    // multiple reflections leave, not the pigment's own. Applied last, so it acts on whatever
    // the texture / record / pattern / vertex-colour chain produced.
    return coatedAlbedoAt(m, rv, lambda);
}

// Transmit-slot value at a hit — the single point of truth for BOTH readings of the
// slot: a Filter's per-wavelength gel transmittance T(lambda), and a DiffuseTransmit's
// back-hemisphere Lambertian albedo rhoT. The constant `transmit` spectrum scaled by a
// bound transmit pattern (there is no record channel and no texture on this slot, so
// unlike diffuseReflectance there is only the one base path). Callers still clamp01 and,
// for the two-lobe case, still apply the rhoR+rhoT <= 1 energy guard afterwards.
inline double transmitSlot(const Scene& scene, const Material& m,
                           const Hit& h, double lambda) {
    double v = m.transmit(lambda);
    return m.transmitPat < 0 ? v : v * slotPatMul(scene, m.transmitPat, h);
}

constexpr int kCamLegThroughMax = 8;   // the most such surfaces a leg crosses; past them it is blocked
// What a camera leg may cross (camLegThrough, the device's dCamLegThrough): `room` surfaces that pass light
// straight on at most (the -max-bounce vertices its path has left, Renderer::legRoom / dLegRoom), and, in
// mode P's blurred split (`split`), none of a specular type nearest the camera: the split's camera side
// files a sample by its first surface's own type and draws what is seen through a gel or half mirror, a
// mix's or a stack's being the forward side's.
struct LegRule {
    int room = 0;
    bool split = false;
};
inline bool passesStraight(const Material& m) { return m.straight; }
// How walkStraight's walk ended: `Clear`, nothing else met before its end; `Met`, another surface met
// first, or one that passes light met with no room left to cross it (StraightWalk::met); `Stopped`, the
// light passes nothing more -- `cross` said so, or a region that bends rays (as nothing is seen straight
// through glass).
enum class StraightEnd { Clear, Met, Stopped };
// Where a walk's camera is (walkStraight's hide_camera rule): at its start, at its end, or nowhere on it
// (a leg from a photon vertex to a glass sphere or a mirror, on which a hidden surface is an ordinary one).
enum class CamAt { Start, End, None };
struct StraightWalk {
    StraightEnd end = StraightEnd::Clear;
    int crossings = 0;    // the surfaces it crossed
    Vec3 from;            // the last stretch's start: the walk's origin, or the last surface crossed
    double dist = 0.0;    // its distance from the origin
    Hit met;              // what `Met` met, its t from `from`
};
// A walk along o + t dir, t in [tmin, maxDist) (`curveTmin` as closestHit's), across the surfaces that pass
// light straight on (passesStraight; MODEB-PASSTHROUGH): `cross(from, h, m)` takes each in turn,
// nearest first -- `from` the stretch's start, `h` the hit, `m` its material -- and returns false where the
// light passes nothing more. `leg.room` of them at most (kCamLegThroughMax at most); under `leg.split` the
// crossing nearest the camera may not be of a specular type (LegRule): such a one stops the walk.
// `first`, where given, is the walk's first hit, traced already; `grinClear`: the caller found the whole
// segment clear of a region that bends rays (crossesGrin), which each stretch then need not ask.
//
// The camera is at the walk's start, at its end, or nowhere on it (`camAt`), and a camera-hidden surface
// (Material::hideCamera: a `light area`'s, which passes nothing) is hidden only on the stretch next to the
// camera: mode R's camera ray skips one, a ray that has crossed a surface does not, and on a leg with no
// camera it is an ordinary surface. From the camera, the walk skips them until it crosses one. Toward the
// camera, whether one met lies on that stretch is known only from what follows: it blocks where a crossing
// follows it.
template <class Cross>
inline StraightWalk walkStraight(const Scene& scene, const Vec3& o, const Vec3& dir, double maxDist,
                                 double tmin, double curveTmin, LegRule leg, CamAt camAt, Cross&& cross,
                                 const Hit* first = nullptr, bool grinClear = false) {
    constexpr int kStepsMax = 4 * kCamLegThroughMax;   // hidden surfaces skipped included
    const int room = std::min(leg.room, kCamLegThroughMax);
    const bool hideOn = scene.camHiddenAny && camAt != CamAt::None;
    const bool camAtStart = camAt == CamAt::Start;
    StraightWalk w;
    w.from = o;
    double left = maxDist, tq = tmin, cq = curveTmin;
    bool crossed = false, lastSpecular = false;
    bool hiddenBlocks = false;   // toward the camera: a hidden surface met since the last crossing
    int& k = w.crossings;
    for (int steps = 0; steps < kStepsMax; ++steps) {
        const Hit h = (first && steps == 0)
            ? *first
            : scene.closestHit(Ray{w.from, dir, cq}, tq, nullptr, false, hideOn && camAtStart && !crossed, left);
        if (!grinClear && scene.crossesGrin(w.from, dir, h.valid && h.t < left ? h.t : left)) {
            w.end = StraightEnd::Stopped;
            return w;
        }
        if (!h.valid || !(h.t < left)) {   // a hidden surface met since the last crossing was on the camera's stretch
            w.end = (leg.split && !camAtStart && lastSpecular) ? StraightEnd::Stopped : StraightEnd::Clear;
            return w;
        }
        const Material& m = scene.mats[(size_t)h.matId];
        if (hideOn && !camAtStart && m.hideCamera) {
            hiddenBlocks = true;
        } else {
            if (!passesStraight(m)) { w.end = StraightEnd::Met; w.met = h; return w; }
            if (hiddenBlocks || (leg.split && camAtStart && k == 0 && isSpecularType(m.type))) {
                w.end = StraightEnd::Stopped;
                return w;
            }
            // No room left to cross it: met, as mode R's last ray meets it -- its glow, nothing past it.
            if (k + 1 > room) { w.end = StraightEnd::Met; w.met = h; return w; }
            if (!cross(w.from, h, m)) { w.end = StraightEnd::Stopped; return w; }
            ++k;
            crossed = true;
            lastSpecular = isSpecularType(m.type);
        }
        w.from = h.p; w.dist += h.t; left -= h.t; tq = scene.hitEps(h); cq = 0.0;
    }
    w.end = StraightEnd::Stopped;
    return w;
}


// The wavelength-free factor on the radiance an emissive surface sends toward `wo` from a
// hit `h` on it: a bound emission pattern at the hit, times an aimed quad's Le cos_a / cos_g
// law (Emitter::aimRadiance; 1 for every other surface). `m` is the hit's resolved material,
// an element of scene.mats. A site that evaluates `emit` itself, wavelength by wavelength,
// multiplies by this; every other one calls emitSlot.
inline double emitHitScale(const Scene& scene, const Material& m, const Hit& h, const Vec3& wo) {
    double s = (m.emitPat < 0) ? 1.0 : slotPatMul(scene, m.emitPat, h);
    if (!scene.aimOfMat.empty()) s *= scene.aimedEmission((int)(&m - scene.mats.data()), wo);
    return s;
}

// Emitted radiance at a hit ON an emissive surface toward `wo`, i.e. emission-on-hit: the
// material's `emit` SPD times emitHitScale. The single point of truth for that half of the
// emission slot; the other half — Le at a point the emitter SAMPLER drew — goes through
// emitterSamplePoint() below, and the two are constructed to agree pointwise because MIS
// combines them (see Material::emitPat).
inline double emitSlot(const Scene& scene, const Material& m, const Hit& h, double lambda,
                       const Vec3& wo) {
    return m.emit(lambda) * emitHitScale(scene, m, h, wo);
}

// The emission-pattern multiplier at a point on `em`, given the point's own texture
// coordinates. Clamped to [0,1] like the reflect/transmit slot patterns, so a runaway
// formula can never manufacture light. Read a hair off the surface on the side it emits
// into (nOut), which is the side its geometric normal faces -- one-sided emission is tested
// against it -- so a hit there (patCtxFromHit) reads the same point: MIS adds the two.
inline double emitterPatMulAt(const Scene& scene, const Emitter& em,
                              const Vec3& y, const Vec3& nOut, double uu, double vv, double reach) {
    if (em.emitPat < 0 || em.emitPat >= (int)scene.patterns.size()) return 1.0;
    Vec3 q;
    patNudgedPoint(y.x, y.y, y.z, nOut.x, nOut.y, nOut.z, reach, q.x, q.y, q.z);
    Vec3 n = nOut;
    if (em.patFrame >= 0) {   // as patCtxFromHit reads the same surface's hits
        const Scene::PatFrame& f = scene.patFrames[(size_t)em.patFrame];
        q = f.toObj.apply(q);
        n = normalize(f.toWorld.applyDirTranspose(n));
    }
    PatCtx c = makePatCtx(q, 0.0, n, uu, vv);
    bindPatScene(c, scene);
    double p = scene.patterns[em.emitPat].eval(c);
    return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
}

// A point on a Glow emitter (EmitterShape::Glow), the Crofton draw. A line uniform over the lines
// that meet a convex box -- an entry point uniform over the box's surface, a direction cosine-
// distributed inward -- crosses every surface inside the box with the same density, 2 / S per unit
// area (S the box's surface), whatever the surface's shape and wherever it lies. Of the k crossings
// such a line through the emitter's box (Emitter::glowLo, glowHi) makes with its primitive, one
// taken uniformly (reservoir sampling, by `rng`) is therefore a point of density 1 / area
// (Emitter::area = S / 2) carrying weight k: k f(y) area has the mean of the integral of f over the
// surface. Exact for any primitive the intersector finds crossings on, its caps included, and
// costs a march along a chord of the box, whether or not it crosses anything (k = 0: no point).
//   `h`: the crossing, as a ray reaching it from its front sees it (its normal map and pattern side
// applied, as closestHit applies them), at the frame's instant; false when the line crossed nothing. The
// crossings are found by the primitive's own intersector, the one every ray meets it by.
inline bool glowSamplePoint(const Scene& scene, const Emitter& em, Pcg32& rng, Hit& h, int& k) {
    k = 0;
    const Vec3 lo = em.glowLo, ext = em.glowHi - em.glowLo;
    const double fa[3] = {ext.y * ext.z, ext.x * ext.z, ext.x * ext.y};   // a face's area, by axis
    const double tot = fa[0] + fa[1] + fa[2];
    if (!(tot > 0.0) || em.glowPrim < 0) return false;
    const double uf = rng.uniform() * tot;
    const int a = (uf < fa[0]) ? 0 : (uf < fa[0] + fa[1]) ? 1 : 2;
    const bool high = rng.uniform() < 0.5;
    const double s1 = rng.uniform(), s2 = rng.uniform();
    Vec3 o = lo, n{0, 0, 0};
    const auto at = [](Vec3& v, int i) -> double& { return i == 0 ? v.x : (i == 1 ? v.y : v.z); };
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    at(o, a) = high ? vget(em.glowHi, a) : vget(lo, a);   // the face itself, not lo + (hi - lo)
    at(o, b) = vget(lo, b) + s1 * vget(ext, b);
    at(o, c) = vget(lo, c) + s2 * vget(ext, c);
    at(n, a) = high ? -1.0 : 1.0;                        // into the box
    const Vec3 dir = cosineHemisphere(n, rng);
    // Started a hair outside the box, so the face it enters by -- a cap there -- lies ahead of it.
    const double back = 1e-9 * (1.0 + std::max({std::fabs(o.x), std::fabs(o.y), std::fabs(o.z)}));
    const Ray r{o - dir * back, dir};
    const PatTables tabs = scene.patTables();
    double tmin = 0.0;
    for (int guard = 0; guard < 1 << 20; ++guard) {
        Hit x;
        const bool got = em.glowSphere
            ? intersectSphere(r, scene.spheres[(size_t)em.glowPrim], tmin, x,
                              scene.sphereAxesOf(scene.spheres[(size_t)em.glowPrim]))
            : intersectImplicit(r, scene.implicits[(size_t)em.glowPrim], tmin, x, &tabs);
        if (!got) break;
        ++k;
        if (rng.uniform() * (double)k < 1.0) h = x;         // each crossing kept with chance 1 / k
        // On past it, by more than the march could read as the same root again and less than the
        // thinnest feature it resolves (Implicit::minStep).
        const double step = em.glowSphere ? 0.0 : 0.5 * scene.implicits[(size_t)em.glowPrim].minStep;
        tmin = x.t + std::max(step, 1e-6 * (1.0 + x.t));
    }
    if (k == 0) return false;
    // Seen from its front, as every ray that sees it emit sees it (emission is toward ng): a line
    // leaving the solid met the crossing from behind, which would read a pattern's normal, curvature
    // and cavity probe turned inward.
    if (h.back) h = otherSide(h);
    scene.markPatSide(h);
    scene.applyNormalMap(h);
    return true;
}

// Draw a point on `em` and return the emission-pattern multiplier there, so a caller can
// write `Le = em.spdFn(lambda) * invPdfLambda * pmul`. 1.0 whenever no pattern is bound,
// which is every scene that does not use the feature — those keep bit-identical draws
// (samplePoint's uv outputs are the only extra work and they do not touch the RNG).
// A moving light is sampled where it sits at the instant -- its pattern read there, where it
// travels with the light -- and the point carried out (Scene::lightPointNow); a deforming mesh
// light's on its triangle as the keys have it then (Scene::deformedEmitPoint). `areaScaleOut`,
// when given, receives how much the light's area has grown about the point at the path's time
// (1 for one that does not change size): what its area densities divide by, its photons' power
// multiplies by.
//   A Glow (an emissive isosurface, CSG solid or patterned sphere) is drawn by glowSamplePoint,
// which needs more dimensions than two: from `rng`, `u1` and `u2` unused. Its multiplier carries
// the crossing count that draw weighs its point by, so it may exceed 1, and is 0 where the line
// missed. (Without an `rng` the draw's stream is seeded from u1 and u2.)
inline double emitterSamplePoint(const Scene& scene, const Emitter& em,
                                 double u1, double u2, Vec3& y, Vec3& nOut,
                                 double* areaScaleOut, Pcg32* rng) {
    double pmul = 1.0;
    const bool deform = em.deforms;
    int mt = -1;
    double bary[2] = {0.0, 0.0};
    if (em.shape == EmitterShape::Glow) {
        Pcg32 own;
        if (!rng) {
            uint64_t b1, b2;
            std::memcpy(&b1, &u1, sizeof b1); std::memcpy(&b2, &u2, sizeof b2);
            seedUnit(own, b1 ^ (b2 * 0x9E3779B97F4A7C15ULL), 0xC0F70E5A11FEEDULL);
        }
        Hit h;
        int k = 0;
        if (!glowSamplePoint(scene, em, rng ? *rng : own, h, k)) {
            y = (em.glowLo + em.glowHi) * 0.5; nOut = Vec3{0, 0, 1};
            if (areaScaleOut) *areaScaleOut = 1.0;
            return 0.0;
        }
        y = h.p; nOut = h.ng;
        pmul = (double)k * ((em.emitPat >= 0) ? slotPatMul(scene, em.emitPat, h) : 1.0);
    } else if (em.emitPat < 0) {
        em.samplePoint(u1, u2, y, nOut, nullptr, nullptr, nullptr, deform ? &mt : nullptr, bary);
    } else {
        double uu = 0.0, vv = 0.0;
        double reach = 0.0;
        em.samplePoint(u1, u2, y, nOut, &uu, &vv, &reach, deform ? &mt : nullptr, bary);
        pmul = emitterPatMulAt(scene, em, y, nOut, uu, vv, reach);
    }
    double J = 1.0;
    if (deform && scene.deformedEmitPoint(em, mt, bary[0], bary[1], y, nOut, J)) {
        // on its triangle as it is at the path's time
    } else if (mt >= 0 && !(length(cross(em.meshTris[(size_t)mt].e1, em.meshTris[(size_t)mt].e2)) > 0.0)) {
        J = 0.0;   // a triangle with no area at the instant, drawn by a path without a time
    } else if (scene.lightMoves(em)) {
        if (em.shape == EmitterShape::Sphere) y = scene.lightSpherePointNow(em, nOut);   // on its moved surface
        else { y = scene.lightPointNow(em, y); nOut = scene.lightNormalNow(em, nOut); }
        J = scene.lightAreaScale(em, nOut);
    }
    // No area at the path's time (a triangle collapsed, keys that flatten it): it emits nothing
    // then, its densities left finite.
    if (!(J > 0.0)) { J = 1.0; pmul = 0.0; }
    if (areaScaleOut) *areaScaleOut = J;
    return pmul;
}

// Evaluate a bound scalar pattern at the hit (index checked). Returns the pattern
// value, or `dflt` if `pat` is out of range.
inline double patternScalarAt(const Scene& scene, int pat, const Hit& h, double dflt) {
    if (pat >= 0 && pat < (int)scene.patterns.size())
        return scene.patterns[pat].eval(patCtxFromHit(scene, h));
    return dflt;
}

// A roughness a pattern or a record evaluated, held to the lobe's range [0, kMaxRoughness]
// (ggx::alpha raises it to kMinRoughness), NaN to 0. Device twin dClampRoughness.
inline double clampRoughness(double r) {
    return !(r > 0.0) ? 0.0 : (r > ggx::kMaxRoughness ? ggx::kMaxRoughness : r);
}

// Per-hit glossy roughness: a bound roughness pattern (highest priority, for
// implicit surfaces) or roughnessTex's grayscale value at the hit, else the
// constant. Shared by every tracer so sampling and (in BDPT) the MIS pdf see the
// SAME roughness at a hit — otherwise the density and the sample diverge.
inline double materialRoughness(const Scene& scene, const Material& m, const Hit& h) {
    if (const RecBinding* rb = m.recBindingFor(REC_SLOT_ROUGHNESS)) {
        PatCtx c = patCtxFromHit(scene, h);
        double r = 0.0;
        if (rb->recordIndex < 0) {
            // direct scalar expression, e.g. `roughness = sin(v*3.14159)`
            r = patternEval(rb->driver.data(), (int)rb->driver.size(), c);
        } else if (rb->recordIndex < (int)scene.records.size()) {
            const Record& rec = scene.records[rb->recordIndex];
            const RecChannel& ch = rec.channels[rb->channel];
            if (rb->selStop >= 0 && rb->selStop < (int)ch.stops.size()) {
                const std::vector<PatNode>& e = ch.stops[rb->selStop].expr;   // constant stop selector
                r = e.empty() ? 0.0 : patternEval(e.data(), (int)e.size(), c);
            } else {
                double d = patternEval(rb->driver.data(), (int)rb->driver.size(), c);
                r = recSampleScalar(rec, ch, d, c);
            }
        }
        return clampRoughness(r);
    }
    if (m.roughnessPat >= 0 && m.roughnessPat < (int)scene.patterns.size())
        return clampRoughness(scene.patterns[m.roughnessPat].eval(patCtxFromHit(scene, h)));
    if (m.roughnessTex >= 0 && m.roughnessTex < (int)scene.textures.size())
        return scene.textures[m.roughnessTex].scalarAt(h.u, h.v);
    return m.roughness;
}

// Per-hit thin-film coating thickness (nm): a bound thickness pattern or
// filmThicknessTex's grayscale value (both scaled to nm by the constant
// `filmThickness`, so the map is a 0..1 profile of the authored thickness) at the
// hit, else the constant thickness. Spatially varies §3.2 iridescence.
inline double materialFilmThickness(const Scene& scene, const Material& m, const Hit& h) {
    if (m.filmThicknessPat >= 0 && m.filmThicknessPat < (int)scene.patterns.size())
        return scene.patterns[m.filmThicknessPat].eval(patCtxFromHit(scene, h)) * m.filmThickness;
    if (m.filmThicknessTex >= 0 && m.filmThicknessTex < (int)scene.textures.size())
        return scene.textures[m.filmThicknessTex].scalarAt(h.u, h.v) * m.filmThickness;
    return m.filmThickness;
}

// A two-way mix's (or stack's) weight map at `h`: the probability of child 0, in [0, 1] -- a value that is
// not a number picks child 1, as `u < t` does -- or -1 where it has none (its constant weights stand).
// mixResolveChild, mixResolveDominant and StraightCross read it; device twin dMixWeightAt.
inline double mixWeightAt(const Scene& scene, const Material& m, const Hit& h) {
    if (!(m.mixChildren.size() == 2 && (m.mixWeightPat >= 0 || m.mixWeightTex >= 0))) return -1.0;
    const double t = (m.mixWeightPat >= 0 && m.mixWeightPat < (int)scene.patterns.size())
                   ? scene.patterns[m.mixWeightPat].eval(patCtxFromHit(scene, h))
                   : scene.textures[m.mixWeightTex].scalarAt(h.u, h.v);
    return t > 0.0 ? (t < 1.0 ? t : 1.0) : 0.0;
}

// Resolve a stochastic Mix to a child index, honouring an optional per-hit blend
// mask. With a bound mixWeightPat or mixWeightTex (2 children), the value t at the
// hit is the probability of child 0 (child 1 = 1-t, no absorption) — a spatial A/B
// selection that lets colour AND material type vary across an implicit surface.
// Otherwise this is the constant-weight CDF pick (mixPickChild), with the leftover
// (1 - sum) slice absorbed. Mix weight is a stochastic (RR-style) selection that does
// not enter the BSDF pdf, so a per-hit weight stays unbiased in every tracer.
inline int mixResolveChild(const Scene& scene, const Material& m, const Hit& h, double u) {
    const double t = mixWeightAt(scene, m, h);
    if (t >= 0.0) return (u < t) ? m.mixChildren[0] : m.mixChildren[1];
    return mixPickChild(m, u);
}

// Whether some lobe of the compound `m` (a mix's children, a stack's coat) would hold a merge vertex
// (`keep`). Device twin: the `any` of dCompoundMergeStoreProb.
template <class Keep>
inline bool compoundAnyKeeps(const Scene& scene, const Material& m, const Keep& keep) {
    const auto valid = [&](int c) { return c >= 0 && c < (int)scene.mats.size(); };
    bool any = m.type == MatType::Layered && valid(m.coatChild) && keep(scene.mats[(size_t)m.coatChild]);
    for (int c : m.mixChildren) any = any || (valid(c) && keep(scene.mats[(size_t)c]));
    return any;
}
// COMPOUND-MERGE-PICK: a light walk's merge vertex at the compound `m`. The vertex a merge gathers
// stands for the flux arriving at the surface whichever lobe the walk's pick then takes (a merge
// evaluates the camera's lobe, never the light's), so the walk stores it whenever it goes on past the
// pick and some lobe of `m` could hold one (`keep`), the pick landing on a mirror or glass lobe
// included. Only the pick's leftover slice ends the walk with nothing stored, so the merges take the
// vertex at 1 over this: the probability the pick goes on -- a mix's weights summed (at most 1; a
// two-way weight map's children always sum to 1), a stack's coat with its reflectance `coatR` and its
// bodies with the rest. 0 when no lobe of `m` could hold a merge vertex; 1 off a compound. It reads
// no weight map, so it costs a sum. (The photon pass of modes M and S deposits before its pick for
// the same reason, COMPOUND-DOUBLE-PICK.) Device twin dCompoundMergeStoreProb.
template <class Keep>
inline double compoundMergeStoreProb(const Scene& scene, const Material& m, double coatR, const Keep& keep) {
    if (m.type != MatType::Mix && m.type != MatType::Layered) return 1.0;
    if (!compoundAnyKeeps(scene, m, keep)) return 0.0;
    const auto valid = [&](int c) { return c >= 0 && c < (int)scene.mats.size(); };
    const bool layered = m.type == MatType::Layered;
    // mixResolveChild's chance of a valid child: a slot naming none ends the walk as the leftover does.
    double body = 1.0;
    if (!(m.mixChildren.size() == 2 && (m.mixWeightPat >= 0 || m.mixWeightTex >= 0) &&
          valid(m.mixChildren[0]) && valid(m.mixChildren[1]))) {
        body = 0.0;
        for (size_t k = 0; k < m.mixChildren.size() && k < m.mixWeights.size(); ++k)
            if (valid(m.mixChildren[k])) body += m.mixWeights[k];
        if (body > 1.0) body = 1.0;
    }
    return layered ? (valid(m.coatChild) ? coatR : 0.0) + (1.0 - coatR) * body : body;
}

// Deterministic mixResolveChild for the Whitted preview (-mode W). A pattern/texture
// driven two-way mix picks whichever child dominates AT THIS POINT, so the blend
// becomes a hard threshold at t == 0.5 rather than a stochastic dither: the preview
// shows a crisp boundary where the render shows a smooth gradient. That is the honest
// cost of one deterministic sample per pixel, and it stays put frame to frame.
inline int mixResolveDominant(const Scene& scene, const Material& m, const Hit& h) {
    const double t = mixWeightAt(scene, m, h);
    if (t >= 0.0) return (t >= 0.5) ? m.mixChildren[0] : m.mixChildren[1];
    return mixDominantChild(m);
}
