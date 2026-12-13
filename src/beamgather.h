// The Beam x Ray 1D estimator (Jarosz et al. 2011), shared by mode M and mode J.
//
// WHY THIS IS ITS OWN HEADER. The estimator lived in photonmap_render.h until 0.215.0,
// which was the right place while mode M was its only caller. Mode J (UPBP) is the second
// caller, and it lives in bdpt.h — a header that has no business including the photon-map
// renderer, and could not do so without dragging in causticaim.h, photonmap_io.h and the
// deposit machinery to reach one function. Going the other way (bdpt.h's merge code moved
// into photonmap_render.h) is worse still: a UPBP merge weight is built from the *BDPT
// subpath densities*, so it belongs with them.
//
// So the primitive moves down to the level both callers already share. This header needs
// exactly what the estimator needs — `render.h` for Renderer::mediaTransmittance and
// `photonbeams.h` for the map — and nothing else.
//
// WHAT THE WEIGHT HOOK IS FOR. Mode M sums the estimator raw; mode J must scale EACH beam
// hit by its own multiple-importance-sampling weight, because the balance-heuristic ratio
// between "merge this beam" and "connect this vertex" depends on the merge geometry
// (sin(theta) above all) and so differs from hit to hit. A per-hit weight cannot be applied
// by the caller after the fact — by then the hits have been summed.
//
// The hook is a TEMPLATE parameter, not a std::function: this is the innermost loop of the
// mode-M gather, the two ratio-tracking transmittance marches inside it are already the
// dominant cost of a heterogeneous render, and an indirect call per hit would be paid on
// mode M's behalf for a feature mode M does not use. As a template with a
// return-1.0 default functor the constant folds away and mode M's generated code is what it
// was; `gatherPhotonBeams` below is that instantiation, under its old name, which also hands
// over mode M's camera carrier and glass (MODEM-BEAM-CARRIER).
#pragma once
#include <mutex>
#include <cstdlib>
#include <vector>
#include <cmath>
#include "render.h"
#include "photonbeams.h"
#include "volcache.h"   // VOLCACHE prototype (flag-gated; unused unless FTRACE_VOLCACHE)
#include "workcount.h"  // tlWork: a beam weighed, for the CPU refresh

// --- Mode J's camera-side spectral carrier (JSPEC, 0.386.1) ----------------------------
//
// A mode-J merge pairs a camera subpath walked at ONE wavelength, the camera sample's
// lambda_c, with a beam or photon that carries its OWN, lambda_b. Every spectral factor the
// camera walk met before the merge (a coloured wall's albedo, a rainbow's phase, a dielectric's
// Fresnel coin, coloured glass, a chromatic medium) sits in the scalar `beta` at lambda_c.
// Multiplying that scalar into a sum over beams of every wavelength computes
//     r(lambda_c) * sum_b L_b CIE(lambda_b)    where the estimator owes    sum_b r(lambda_b) L_b CIE(lambda_b).
// The two agree when r is flat. Otherwise the result is a colour error that washes colours toward grey,
// and moves brightness by however r correlates with the beams' spectrum. On `_fog_cornell` at
// max-bounce 8 the frame read 2.3 % dark against mode D, the red wall's side 4-10 % BRIGHT and the
// green wall's 10-14 % DARK; with every wall grey the pattern vanished (known-issues.md, JSPEC).
// Mode M had the same bug on its specular chains and fixed it with SPECGATHER
// (photonmap_render.h, SpecThr). This is that fix for a walk that also bounces diffusely and
// scatters in media.
//
// `r[k]` is prod_events f(lam_k) / f(lambda_c) over the scene's carrier cells (Scene::specCells,
// SpecCells: the uniform bins, cut where a factor the walk folds steps or bends -- a gel's edge -- as
// mode M's carrier is), so a merge that multiplies `beta * at(lambda_b)` gets the camera's factors
// evaluated at the beam's own wavelength. `any` stays false while every factor met so far was flat;
// at() is then exactly 1, so a camera path with no chromatic factor renders bit-for-bit as before.
struct JSpec {
    static constexpr int K = kSpecCellsMax;            // room for the most cells a scene's grid has
    const SpecCells* cells = nullptr;                  // the grid `r` is on (set wherever `any` is)
    float r[K];
    bool  any = false;
    // The carrier's magnitude, kept apart from `r`: the ratio is r * exp(logS). Inside coloured
    // glass that absorbs at lambda_c, `beta` can fall to 1e-218 while other wavelengths pass, and
    // the ratio then reaches 1e+217 -- beyond a float and, two such segments on, a double (the
    // first device build wrote NaN pixels in gallery_rain from exactly this). beta * ratio is
    // finite and is all a merge needs, so `r` stays normalised and the merge scales `beta` in log
    // space (beta()). 0 unless a factor needed it, so the common path multiplies nothing.
    double logS = 0.0;
    // THE DISPERSIVE WINDOW (0.386.2). A delta event whose DIRECTION is a function of wavelength --
    // a grating's non-zero order always; dispersive refraction and a real lens under `-jdispall`
    // -- leaves a camera path that exists only at lambda_c: at a beam's wavelength the same
    // sample would have gone elsewhere, so no ratio can re-express it. From then on a merge pairs
    // the path with light AT lambda_c only: a beam or photon within `g_jDispWinNm` of it counts,
    // coloured at lambda_c and scaled by invPdfC / window, and a flat-folded beam, whose spectrum
    // is its emitter's SPD, is read at lambda_c exactly (beamgather.h, jDispFold).
    // E over lambda_c of invPdfC * CIE(lambda_c) * (1/w) * integral over the window of the merge's
    // integrand is the pixel integral, so the estimate is consistent as the window narrows.
    bool  disp = false;
    float lamC = 0.0f, invPdfC = 0.0f;
    // `b` (a throughput carrying this carrier's lambda_c factors) re-expressed with its scale.
    double beta(double b) const {
        if (logS == 0.0 || !(b > 0.0)) return b;
        return std::exp(std::log(b) + logS);
    }
    // Anything a merge has to apply at all?
    bool on() const { return any || disp; }
    // The camera side AT lambda_c, in the units at() uses: a windowed merge (disp) needs no ratio
    // -- the path is evaluated at lambda_c and so is the light it takes -- but the caller scales
    // `beta` by exp(logS) (beta()), which this undoes.
    double atC() const { return (logS == 0.0) ? 1.0 : std::exp(-logS); }
    // The cell `lam` falls in, carried toward its neighbour across a smooth join (specCellsAt). Mode
    // M's walk reads the cell alone; a merge here may meet any wavelength in a cell, and carrying
    // follows a steep reflectance (a red wall's ~600 nm rise) across a join instead of stepping.
    double at(double lam) const;
};

// A table over the carrier cells `c` (value k read at c.lam[k]) read at `lam`: the value of the cell
// `lam` falls in, carried toward its neighbour on lam's side along the line between the two reads
// where they are cells of two bins whose common end the folded spectra are continuous across
// (SpecCells::smooth), and held at the cell's own read across a cut (which marks a step or a bend), at a
// rough join, and past the outer reads. Geometric between two live reads, because what these tables hold
// is largely exponential in wavelength (glass absorption over a path, a medium's transmittance), which a
// straight line overestimates by the convexity of exp; geometric is exact wherever the exponent is
// linear between the reads. A dead read keeps the straight line, which reaches 0 at that cell rather
// than everywhere next to it. Device twin dSpecCellsAt.
template <typename T>
inline double specCellsAt(const SpecCells& c, const T* r, double lam) {
    int b;
    const int i = c.cellOf(lam, &b);
    const double li = c.lam[i];
    const int o = lam < li ? i - 1 : i + 1;
    if (o < 0 || o >= c.n || !(std::fabs(c.lam[o] - li) > 0.0)) return (double)r[i];
    const int bo = o < c.first[b] ? b - 1 : (o >= c.first[b] + c.count[b] ? b + 1 : b);
    if (bo == b || !c.smooth[std::max(b, bo)]) return (double)r[i];
    const double f = (lam - li) / (c.lam[o] - li);
    const double a = (double)r[i], e = (double)r[o];
    if (a > 0.0 && e > 0.0) return a * std::pow(e / a, f);
    return a + (e - a) * f;
}
inline double JSpec::at(double lam) const { return any ? specCellsAt(*cells, r, lam) : 1.0; }

// The chromatic MIS tables' grid (UPBP-W-CHROMATIC: the merge weights' segSumM and etaKCoef rows at each
// bin, ChromaMis, the device's DChromaRun): the uniform bins, bin b at chromaBinLambda(b). A weight needs
// no finer grid than that -- any weight the strategies share is unbiased -- so it keeps this one whatever
// the carrier's cells. Read at `lam` between bin centres, held flat past the outer two, geometric between
// two live bins (specCellsAt's reason). Device twin dChromaBinAt.
constexpr int kChromaBins = kBandProbeBins;
inline double chromaBinLambda(int b) { return bandBinLambda(b); }
template <typename T>
inline double chromaBinAt(const T* r, double lam) {
    constexpr int K = kChromaBins;
    const double u = (lam - LAMBDA_MIN) / (LAMBDA_MAX - LAMBDA_MIN) * (double)K - 0.5;
    if (!(u > 0.0)) return (double)r[0];
    if (u >= (double)(K - 1)) return (double)r[K - 1];
    const int i = (int)u;
    const double f = u - (double)i;
    const double a = (double)r[i], b = (double)r[i + 1];
    if (a > 0.0 && b > 0.0) return a * std::pow(b / a, f);
    return a + (b - a) * f;
}

// The running product a camera walk accumulates (in double) and snapshots into JSpec, over the scene's
// carrier cells.
struct JSpecRun {
    static constexpr int K = JSpec::K;
    const SpecCells* cells;            // the scene's grid (Scene::specCells), never null
    int    n;                          // its cells: the arrays' first n entries are live
    double r[K];
    bool   any = false;
    double logS = 0.0;                 // see JSpec::logS
    bool   disp = false;               // see JSpec::disp
    double lamC = 0.0, invPdfC = 0.0;
    // THE SUPPORT (JSPEC-GAPS). Bit k is set once a factor this walk folded was exactly 0 at cell
    // k: a gel opaque there, a coin whose branch is impossible there, glass dark enough to
    // underflow. A walk drawn at such a wavelength dies at that event and makes no merge beyond
    // it, at any wavelength, so the walks that pass stand in for it: snap() divides every merge
    // past a hole by the share of the camera wavelength's density (`walkMass`) left open, as
    // SPECGATHER's support correction does (photonmap_render.h SpecThr::p). Which cells are holes
    // depends on the branches the walk took, never on its own wavelength, so the division stays
    // unbiased. The media term is not marked: a ratio-tracking estimate's zeros are one
    // realization's. `walkMass`: that density's mass in each of the n cells (Scene::camCellMass,
    // SpecCells::mass for a walk drawn from the emission sampler); null turns the correction off.
    uint64_t hole = 0;
    const double* walkMass = nullptr;
    static_assert(JSpec::K <= 64, "JSpecRun::hole holds one bit per cell");
    explicit JSpecRun(const SpecCells& c) : cells(&c), n(c.n < K ? c.n : K) {
        for (int k = 0; k < n; ++k) r[k] = 1.0;
    }
    JSpecRun() : JSpecRun(uniformSpecCells()) {}   // until a walk's reset gives it the scene's
    double lamOf(int k) const { return cells->lam[k]; }   // cell k's wavelength
    // The share of the camera wavelength's density whose walk could have taken every branch and
    // carried every weight this one did (1 with no hole): its mass in the cells left open.
    double supportShare() const {
        if (!hole || !walkMass) return 1.0;
        double open = 0.0;
        for (int k = 0; k < n; ++k)
            if (!(hole >> k & 1u)) open += walkMass[k];
        // Every cell a hole while the walk itself passed: the cells cannot resolve the support,
        // and the walk's own wavelength serves (SpecThr::rescale's fallback).
        return (open > 0.0) ? open : 1.0;
    }
    // The path is valid only at lambda_c from here on (JSpec::disp). The first event fixes it.
    void markDisp(double lam, double invPdf) {
        if (disp) return;
        disp = true; lamC = lam; invPdfC = invPdf;
    }
    // Fold one factor: `f(lambda)` at every bin, over `atCam`, the value the scalar `beta` took
    // at the walk's own wavelength. `atCam` comes from the caller rather than being re-evaluated
    // here, so the ratio's denominator is exactly the factor inside `beta`. SPECGATHER's first
    // attempt divided by the nearest bin centre instead and blew up where a spectrum falls
    // steeply at the band edge. A factor equal at three probe bins AND at the walk's
    // wavelength is taken as flat and cancels. `exhaustive` skips the probe, for slots that may
    // carry a notch between probes (a gel, a mirror coating).
    template <class F> void mul(const F& f, double atCam, bool exhaustive) {
        if (!(atCam > 0.0)) return;            // beta just went to 0: the walk ends here anyway
        if (!exhaustive) {
            const double a = f(lamOf(0)), b = f(lamOf(n / 2)), c = f(lamOf(n - 1));
            const double tol = 1e-12 * (1.0 + std::fabs(atCam));
            if (std::fabs(a - atCam) <= tol && std::fabs(b - atCam) <= tol &&
                std::fabs(c - atCam) <= tol) return;
        }
        double v[K];
        for (int k = 0; k < n; ++k) v[k] = f(lamOf(k));
        mulVec(v, atCam, true);
    }
    // The same fold from values already evaluated at the cells (`v[k]` at lamOf(k), k < n), for a
    // factor whose evaluation shares work across wavelengths (a fiber, a lens trace).
    // `support`: whether a zero in `v` is a hole in the walk's support (a weight or a coin, as from
    // mul), not one realization's (the media term).
    void mulVec(const double* v, double atCam, bool support = false) {
        if (!(atCam > 0.0)) return;
        if (support)
            for (int k = 0; k < n; ++k)
                if (!(v[k] > 0.0)) hole |= uint64_t(1) << k;
        // A factor all but zero at lambda_c (deep in a glass's absorption band) would overflow
        // 1/atCam; its magnitude goes to logS instead (JSpec::logS).
        double inv = 1.0;
        if (atCam < 1e-280) logS -= std::log(atCam); else inv = 1.0 / atCam;
        double q[K], qMax = 0.0;
        bool flat = true;
        for (int k = 0; k < n; ++k) {
            q[k] = v[k] * inv;
            if (!std::isfinite(q[k]) || q[k] < 0.0) q[k] = 0.0;   // never let one cell poison the rest
            if (std::fabs(q[k] - 1.0) > 1e-12) flat = false;
            qMax = std::max(qMax, q[k]);
        }
        if (qMax > 1e30) {                              // fold the magnitude first, then multiply
            for (int k = 0; k < n; ++k) q[k] /= qMax;
            logS += std::log(qMax);
        }
        double rMax = 0.0;
        for (int k = 0; k < n; ++k) { r[k] *= q[k]; rMax = std::max(rMax, r[k]); }
        if (rMax > 1e15 || (rMax > 0.0 && rMax < 1e-15)) {   // keep `r` well inside a float
            for (int k = 0; k < n; ++k) r[k] /= rMax;
            logS += std::log(rMax);
        }
        if (!flat) any = true;
    }
    void snap(JSpec& s) const {
        s.cells = cells;
        s.any = any;
        s.logS = logS - std::log(supportShare());   // the merges past a hole stand in for it
        s.disp = disp; s.lamC = (float)lamC; s.invPdfC = (float)invPdfC;
        for (int k = 0; k < n; ++k) s.r[k] = (float)r[k];
    }
};

// The dispersive window's full width in nm (`-jdispwin`), and whether dispersive refraction and a
// real lens open it too (`-jdispall`; a grating's non-zero order always does). See JSpec::disp.
inline double g_jDispWinNm = 10.0;
inline bool   g_jDispAll   = false;

// A flat-folded beam's colour READ AT ONE WAVELENGTH for a windowed merge (JSpec::disp): its
// spectrum is its emitter's SPD, so its spectral density at lambda_c is SPD(lambda_c) / sum SPD
// (per nm, the 1 nm sum cieMean uses: Emitter::spdDen). No window needed, and no window's noise.
inline Vec3 jDispFoldColor(const JSpec& cs, const Emitter& em) {
    if (!(em.spdDen > 0.0)) return Vec3{0, 0, 0};
    const double l = (double)cs.lamC;
    return Vec3(cieX(l), cieY(l), cieZ(l)) * (em.spdFn(l) / em.spdDen * (double)cs.invPdfC);
}
// The window's weight for a monochromatic member at `lam` (0 outside it).
inline double jDispWeight(const JSpec& cs, double lam) {
    const double hw = 0.5 * g_jDispWinNm;
    if (!(std::fabs(lam - (double)cs.lamC) <= hw)) return 0.0;
    return (double)cs.invPdfC / g_jDispWinNm;
}

// A DEPOSIT-folded beam (PhotonBeam::achro == 1) carries one colour, its emitter's cieMean,
// rather than a wavelength, so at() has nothing to evaluate. Mode J folds only beams whose
// light path met no chromatic factor (bdpt.h depositSeg), whose spectrum is exactly the
// emitter's SPD. The camera-corrected colour is then the emitter's CIE response reweighted cell
// by cell: sum_k cellCie[k] * r[k], the carrier's own cells (Emitter::cellCie), exact for the
// carrier as the cuts leave it, flat across a cell -- a gel stepping on a cell's end takes its
// cells whole on either side, where a quadrature read at points (foldLam) took a whole share of the
// emission on one side of a step it straddled. sum_k cellCie[k] == cieMean exactly (scene.h), so a
// flat carrier reproduces the stored colour.
inline Vec3 jSpecFoldColor(const JSpec& cs, const Emitter& em, const Vec3& fallback) {
    if (!cs.cells || em.cellCie.size() != (size_t)cs.cells->n) return fallback;
    Vec3 c{0, 0, 0};
    for (int k = 0; k < cs.cells->n; ++k) c += em.cellCie[(size_t)k] * (double)cs.r[k];
    return c;
}

// The default weight: every beam hit counts once, in full. This is mode M, where the beam
// map IS the estimator and there is no second technique to share with.
//
// `kFoldGatherTime` says whether this weight lets the GATHER-TIME SPECTRAL FOLD (0.256.0,
// Scene::BowLut, PhotonBeam::achro == 2) be taken. Folding integrates λ out of the
// contribution, which is an exact substitution only if NOTHING ELSE in the term depends on λ.
// A weight of exactly 1 satisfies that trivially, so mode M folds, unless its camera carrier is
// live: the carrier is a function of λ too, and the fold then falls back to the beam's own
// wavelength. A MIS weight does not — see the long note at the fold's use site below — so mode J
// does not. In mode J the practical reason is even simpler than the theoretical one, and it is
// measured: a folded beam cannot also be a `-beamspec` bundle, and in mode J the bundle is worth
// far more.
struct BeamWeightOne {
    static constexpr bool kFoldGatherTime = true;
    // Mode M's camera side, as the gather reads it (MODEM-BEAM-CARRIER): its walk's spectral
    // carrier at this segment (SpecThr::toJSpec), null while the walk has met nothing chromatic,
    // and the dielectric the segment runs through, null outside one.
    const JSpec*    spec  = nullptr;
    const Material* glass = nullptr;
    double operator()(const BeamHit&, const PhotonBeam&, double, double) const {
        ++bdpt::tlWork();   // a beam weighed (MODEM-CPU-NONDET)
        return 1.0;
    }
    const JSpec* camSpec() const { return spec; }
    const Material* glassCam() const { return glass; }
};

// --- Deterministic transmittance, for MIS WEIGHTS ONLY --------------------------------
//
// Renderer::mediaTransmittance is an unbiased ESTIMATOR: for a heterogeneous medium it
// ratio-tracks, so two calls on the same segment return two different numbers. That is
// exactly right inside a contribution and exactly wrong inside a weight.
//
// A balance heuristic is unbiased only if, for one fixed path, the weights of the competing
// techniques sum to 1. Every technique's weight is built from the same pool of per-edge
// densities, and an edge's transmittance appears in several of them; if each appearance is
// an independent random draw the sum is no longer 1 and the image is biased. So the weight
// needs a FUNCTION of the path, not an estimate of one.
//
// Note what that requirement does NOT demand: accuracy. Any deterministic function keeps
// the partition of unity — Tr == 1 everywhere would be unbiased too, merely a poor weight
// with more variance. So the rule here is "deterministic first, accurate second": exact for
// a homogeneous medium (a closed-form exponential, which is also the overwhelmingly common
// case), and a fixed midpoint quadrature of the optical depth for a heterogeneous one,
// where the only cost of the approximation is weight quality.
inline double trDetMedium(const Medium& med, const Vec3& o, const Vec3& dir, double dist,
                          double lambda, const PatTables* tabs, int kN = 4) {
    const double stBase = med.sigmaT(lambda);
    if (stBase <= 0.0) return 1.0;
    double ta, tb;
    if (!med.clipToBounds(o, dir, 0.0, dist, ta, tb)) return 1.0;
    const double L = tb - ta;
    if (!(L > 0.0)) return 1.0;
    if (!med.heterogeneous()) return std::exp(-stBase * L);
    // Midpoint rule. Four samples (`kN`'s default) is enough to track the large-scale shape of
    // a cloud, which is all a weight needs (-checksunleg asks for more, to show how far a
    // quadrature of exp(+tau) is from the Poisson estimator's).
    const double dt = L / (double)kN;
    double tau = 0.0;
    for (int i = 0; i < kN; ++i)
        tau += med.densityAt(o + dir * (ta + (i + 0.5) * dt), tabs);
    return std::exp(-stBase * tau * dt);
}

// HAZE-BLUR-DOMAIN, the user's option (a): the factor that brings a sun light subpath's haze to
// the NEE leg's at `y`. The walk crossed the unbounded media from `from` along `dir`; the NEE leg
// (mode R's, and modes D and J's own) counts them out to Scene::mediaExitDistance(y). The two lie
// on one line and differ by the stretch between `from` and from - dir * dl. Where the NEE leg
// reaches further (dl > 0: every still scene, and a blur's entry through the instant's disc) the
// factor is that stretch's transmittance, drawn by the medium's own unbiased estimator. Where the
// walk began further out (a blur's entry outside the instant's disc) it is the INVERSE of the
// stretch's transmittance, exp(+tau): exact for a homogeneous haze, and for a density field the
// Poisson estimator (invTransmittancePoisson), unbiased where a quadrature of tau is not. Bounded
// media lie inside the scene's sphere (their bounds are part of it), which both legs cross whole.
constexpr int kSunLegSteps = 32;   // the Poisson estimator's rate, a quadrature of tau (device twin's)
constexpr int kSunLegStrata = 8;   // ...and the jittered strata of each of its tau estimates

// exp(+tau) over medium `m`'s part of [o, o + dir * dist], tau = sigma_t * the density's integral,
// unbiased: the Poisson estimator, e^lam * prod_{i<=K} tau_i / lam with K ~ Poisson(lam) and tau_i
// independent unbiased estimates of tau, whose mean is sum_k e^-lam lam^k/k! (tau/lam)^k e^lam
// = e^tau. Each tau_i averages a point in each of kSunLegStrata strata of the segment, so it is
// never negative and its spread small. The relative variance is exp(lam + E[tau_i^2]/lam - 2 tau)
// - 1, with exact tau_i exp((lam - tau)^2 / lam) - 1: least at lam = tau, mild above it, and
// explosive below, which is why lam is a midpoint quadrature of tau floored at min(the majorant's
// optical depth, 1) -- 32 midpoints can miss a feature thinner than L/32, and with the floor a
// miss of up to one optical depth costs at most a factor e. Where e^lam would overflow
// (lam > 700) the walk crossed a stretch it could not have survived, and the factor is 0. Device
// twin dInvTransmittancePoisson.
inline double invTransmittancePoisson(const Medium& m, const Vec3& o, const Vec3& dir, double dist,
                                      double lambda, Pcg32& rng, const PatTables* tabs) {
    const double st = m.sigmaT(lambda);
    if (!(st > 0.0)) return 1.0;
    double ta, tb;
    if (!m.clipToBounds(o, dir, 0.0, dist, ta, tb)) return 1.0;
    const double L = tb - ta;
    if (!(L > 0.0)) return 1.0;
    if (!m.heterogeneous()) return std::exp(st * L);
    double q = 0.0;
    for (int i = 0; i < kSunLegSteps; ++i)
        q += m.densityAt(o + dir * (ta + L * (((double)i + 0.5) / (double)kSunLegSteps)), tabs);
    const double tauQ = st * L * q / (double)kSunLegSteps;
    // A NaN quadrature (a density formula NaN at a midpoint) leaves the floor, as the device
    // twin's fmax does.
    double lam = std::max(std::min(st * L * m.densityMax, 1.0), 1e-6);
    if (tauQ > lam) lam = tauQ;
    if (lam > 700.0) return 0.0;
    const double u = rng.uniform();
    double p = std::exp(-lam), c = p;
    int K = 0;
    while (u > c && K < 4096) { ++K; p *= lam / (double)K; c += p; }
    double F = std::exp(lam);
    for (int i = 0; i < K; ++i) {
        // A point of its own in each stratum: one jitter shared by all would put the points a
        // whole stratum apart, and a density periodic in a stratum's length (or a divisor of it)
        // would then be read all at one phase.
        double s = 0.0;
        for (int j = 0; j < kSunLegStrata; ++j)
            s += m.densityAt(o + dir * (ta + L * (((double)j + rng.uniform()) /
                                                   (double)kSunLegStrata)), tabs);
        F *= (st * L * s / (double)kSunLegStrata) / lam;
    }
    return F;
}

inline double sunLegFactor(const Scene& scene, const Vec3& from, const Vec3& dir, const Vec3& y,
                           double lambda, Pcg32& rng) {
    const double dl = scene.mediaExitDistance(y) - dot(y - from, dir);
    if (dl == 0.0) return 1.0;
    const PatTables tabs = scene.patTables();
    double F = 1.0;
    for (const Medium& m : scene.media) {
        if (m.bounded) continue;
        if (dl > 0.0) {
            F *= Renderer::mediumTransmittance(m, from - dir * dl, dir, dl, lambda, rng, &tabs);
        } else {
            F *= invTransmittancePoisson(m, from, dir, -dl, lambda, rng, &tabs);
        }
    }
    return F;
}

// trDetMedium's optical depth with sigma_t's wavelength part left out: a medium's extinction is
// sigma_t(lambda) * density(x), so over a fixed segment trDetMedium is exp(-sigma_t(lambda) * L)
// with L this, the density integrated over the medium's part of the segment by the same clip and
// quadrature. Taken once, it gives the segment's transmittance at any number of wavelengths
// (ChromaMis, bdpt.h). 0 where the segment misses the medium.
inline double trDetDepthMedium(const Medium& med, const Vec3& o, const Vec3& dir, double dist,
                               const PatTables* tabs) {
    double ta, tb;
    if (!med.clipToBounds(o, dir, 0.0, dist, ta, tb)) return 0.0;
    const double L = tb - ta;
    if (!(L > 0.0)) return 0.0;
    if (!med.heterogeneous()) return L;
    constexpr int kN = 4;   // trDetMedium's midpoint rule
    const double dt = L / (double)kN;
    double tau = 0.0;
    for (int i = 0; i < kN; ++i)
        tau += med.densityAt(o + dir * (ta + (i + 0.5) * dt), tabs);
    return tau * dt;
}

// Same, over every medium in the scene (extinction adds, so transmittance multiplies).
inline double trDet(const Scene& scene, const Vec3& o, const Vec3& dir, double dist,
                    double lambda, const PatTables& tabs) {
    double Tr = 1.0;
    for (const Medium& m : scene.media) {
        Tr *= trDetMedium(m, o, dir, dist, lambda, &tabs);
        if (Tr <= 0.0) return 0.0;
    }
    return Tr;
}
inline double trDet(const Scene& scene, const Vec3& o, const Vec3& dir, double dist,
                    double lambda) {
    const PatTables tabs = scene.patTables();
    return trDet(scene, o, dir, dist, lambda, tabs);
}

// --- The same transmittance, evaluated at MANY distances along ONE fixed ray -----------
//
// `trDet` re-derives, on every call, two things that depend only on the ray and not on the
// distance: which media it crosses (a ray/bounds clip per medium) and each one's sigma_t at
// the wavelength (a spectral curve evaluation). Mode `J`'s merge weight calls it once per
// beam HIT along a single camera segment, and a dense medium hands that segment hundreds of
// hits — 252 at the auto-tuned radius on `_fog_thick.ftsl` — so essentially all of that is
// per-ray work being paid per-hit. `TrRay` hoists it: build once, then each evaluation is
// one `exp` per crossed medium, which is all `trDet`'s own arithmetic reduces to.
//
// It is BIT-IDENTICAL to `trDet` rather than merely close, which matters because these are
// MIS weights: the clip is `[ta, min(tb, t)]` either way (`clipToBounds` intersects the
// medium's own interval with `[0, dist]`, so clipping to `tMax` and then to `t <= tMax` is
// the same interval), the surviving media are multiplied in scene order, and a medium that
// `trDet` would skip contributes exactly 1.0. Gate 1 checks this — mode `J` with an empty
// map must stay `cmp`-identical to mode `D`.
//
// A HETEROGENEOUS medium keeps the slow path. Its 4-point midpoint quadrature samples the
// density at positions that depend on the interval, so nothing about it can be hoisted;
// `slow` then routes every evaluation on this ray straight back to `trDet`.
struct TrRay {
    static constexpr int kMax = 8;
    struct Crossed { double sigT, ta, tb; int med; };
    Crossed xs[kMax];
    int n = 0;
    bool slow = false;                 // heterogeneous medium, or more than kMax media
    const Scene* scene = nullptr;
    const PatTables* tabs = nullptr;
    Vec3 o{0, 0, 0}, d{0, 0, 0};
    double lambda = 0.0;

    // `anyLam` keeps every crossed medium, even one with no extinction at `lam`, for atLam(),
    // which reads other wavelengths along the same intervals; at() is unchanged by it (such a
    // medium contributes exp(0)).
    void build(const Scene& sc, const Vec3& oo, const Vec3& dd, double tMax, double lam,
               const PatTables& tb, bool anyLam = false) {
        scene = &sc; tabs = &tb; o = oo; d = dd; lambda = lam;
        n = 0; slow = false;
        if ((int)sc.media.size() > kMax) { slow = true; return; }
        for (size_t mi = 0; mi < sc.media.size(); ++mi) {
            const Medium& m = sc.media[mi];
            if (m.heterogeneous()) { slow = true; n = 0; return; }
            const double st = m.sigmaT(lam);
            if (st <= 0.0 && !anyLam) continue;            // trDet's 1.0 factor
            double ta, tb2;
            if (!m.clipToBounds(oo, dd, 0.0, tMax, ta, tb2)) continue;
            if (!(tb2 - ta > 0.0)) continue;
            xs[n].sigT = st > 0.0 ? st : 0.0; xs[n].ta = ta; xs[n].tb = tb2; xs[n].med = (int)mi;
            ++n;
        }
    }
    // The same transmittance at another wavelength: trDet at `lam` (the intervals are
    // wavelength-free), for a ray built with anyLam.
    double atLam(double t, double lam) const {
        if (slow) return trDet(*scene, o, d, t, lam, *tabs);
        double Tr = 1.0;
        for (int i = 0; i < n; ++i) {
            const double st = scene->media[(size_t)xs[i].med].sigmaT(lam);
            if (st <= 0.0) continue;                       // trDet's 1.0 factor
            const double hi = t < xs[i].tb ? t : xs[i].tb;
            const double L = hi - xs[i].ta;
            if (!(L > 0.0)) continue;
            Tr *= std::exp(-st * L);
            if (Tr <= 0.0) return 0.0;
        }
        return Tr;
    }

    double at(double t) const {
        if (slow) return trDet(*scene, o, d, t, lambda, *tabs);
        double Tr = 1.0;
        for (int i = 0; i < n; ++i) {
            const double hi = t < xs[i].tb ? t : xs[i].tb;
            const double L = hi - xs[i].ta;
            if (!(L > 0.0)) continue;                      // trDet's 1.0 factor
            Tr *= std::exp(-xs[i].sigT * L);
            if (Tr <= 0.0) return 0.0;
        }
        return Tr;
    }
};

// ---- Volume gather: single-scatter radiance along one camera SEGMENT from the beam map ---
// The Beam x Ray 1D estimator (photonbeams.h). For every stored beam whose kernel cylinder
// the segment [oc, oc + dc*tMax] passes through, add
//
//   Phi_b * K1(d_perp)/sin(theta) * sigma_s(x) * f_p(cos theta)
//         * Tr_beam(0 -> s_b) * Tr_cam(0 -> t_c) / nEmitted
//
// weighted by the CIE response at the BEAM's wavelength — the same "estimate built directly
// in XYZ at the photon's own lambda" trick the surface density estimate uses, so a spectral
// rainbow comes out spectral without any monochromatic reconstruction.
//
// A beam may carry a stratified BUNDLE of wavelengths rather than one (`-beamspec`; see
// PhotonBeam in photonbeams.h for why a monochromatic *line* is so much worse than a
// monochromatic *point*). The bundle shares the chord, the kernel weight, the density
// evaluation and both transmittance marches — i.e. everything this estimator actually spends
// its time on — and differs only in sigma_s, the phase function and the CIE triple.
//
// `aGlassCam` is the absorption of the dielectric the CAMERA ray is currently inside; the
// caller applies it over the whole segment afterwards, so here it is applied only as far as
// each beam's own closest-approach point. `thr` is NOT applied here — the caller multiplies
// the returned XYZ by its specular-chain throughput.
//
// `w1` is the per-hit MIS weight (see the header comment). It is applied to the whole hit,
// primary wavelength and spectral bundle alike, which is correct because the weight is a
// property of the path GEOMETRY — the balance heuristic compares the densities with which
// competing techniques would have generated this vertex, and every wavelength in a beam
// bundle rode the same chord to the same place. It is applied BEFORE the `w > 0` rejection
// so that a technique the weight kills costs no transmittance marches.
//
// Note the two transmittance marches per surviving beam (one along the beam, one back along
// the camera ray). For a heterogeneous medium those are ratio-tracking walks, and they are
// the dominant cost of this estimator; see known-issues.md.
// Read once; a gather runs millions of times and getenv is not free in a loop.
// VOLCACHE PROTOTYPE, gather side. One cache per BeamMap, built on first use. The prototype
// is exact only where a scalar fluence cache can be: an ISOTROPIC (g == 0) and HOMOGENEOUS
// medium. `volCacheUsable` checks both and the cache stays off otherwise, so a scene it cannot
// serve renders normally rather than wrongly.
namespace vcstate {
inline std::vector<VolCache>& caches() { static std::vector<VolCache> v; return v; }
inline std::mutex&            mtx()    { static std::mutex m;            return m; }
// What the live caches were built from. Keyed on the map POINTER **and** its contents, because a
// pointer alone is not a key here: mode M rebuilds the light side into the SAME BeamMap object
// every epoch, so a pointer-only guard serves epoch 0's cache forever while the beams under it
// change. The v0.299.0 prototype had exactly that bug; it never showed because every measurement
// was a single-epoch plain render, which is precisely the regime where the bug is invisible.
struct Key { const BeamMap* p = nullptr; size_t n = 0; long long emitted = -1;
             // Set when the DEPOSIT SPLIT built these caches. The split owns them outright and
             // the content key CANNOT arbitrate afterwards: the split runs before
             // BeamMap::build, which then splits the surviving chords into sub-beams, so
             // `beams.size()` changes underneath the key. A content-keyed guard therefore sees a
             // "different" map at gather time and rebuilds from the order-1 remainder --
             // producing EMPTY caches and silently discarding the energy the split just routed
             // into them. That is what v0.300.0's first build did, and it read as a 62 %
             // speedup because the march was contributing nothing at all.
             bool fromSplit = false;
             // The scene's generation: a scene reading `t` has a new one at each time (Scene::setTime),
             // and its media's extinction with it, which every cache is built over.
             uint64_t gen = 0; };
inline Key& builtFor() { static Key k; return k; }
inline Key keyOf(const Scene& sc, const BeamMap& bm) {
    return Key{&bm, bm.beams.size(), (long long)bm.nEmitted, false, sc.generation};
}
inline bool same(const Key& a, const Key& b) {
    return a.p == b.p && a.n == b.n && a.emitted == b.emitted && a.gen == b.gen;
}
}  // namespace vcstate

// LEGENDRE MOMENTS OF THE BOW KERNEL, by quadrature over `Scene::BowLut`.
//
// The LUT already tabulates what is needed: `cie[i] * phaseLum[i]` is `Bow(cos)`, the full
// spectral integral `integral spd(l) CIE(l) p(cos, l) dl` as a CIE triple, over 8192 bins uniform
// in cos. So the moments are a trapezoid sum over a table the renderer already built -- no new
// tabulation, and no sampling of the Airy formula.
//
// SELF-CHECK WORTH KNOWING: the l = 0 moment of a NORMALISED phase is 1, so `kMom[0]` here must
// come out as the emitter's SPD-weighted mean CIE -- the same triple the achromatic fold stores
// as `cieA`. If it does not, the quadrature or the LUT convention is wrong.
inline void volBowMoments(const Scene::BowLut& lut, Vec3* mom3) {
    const int N = Scene::BowLut::kBins;
    Vec3 m0{0, 0, 0}, m1{0, 0, 0}, m2{0, 0, 0};
    const double dt = 2.0 / (double)(N - 1);
    for (int i = 0; i < N; ++i) {
        const double t = -1.0 + 2.0 * (double)i / (double)(N - 1);
        const Vec3 B = lut.cie[i] * (double)lut.phaseLum[i];
        const double w = (i == 0 || i == N - 1) ? 0.5 : 1.0;    // trapezoid endpoints
        m0 = m0 + B * (w * dt);
        m1 = m1 + B * (w * dt * t);
        m2 = m2 + B * (w * dt * 0.5 * (3.0 * t * t - 1.0));
    }
    const double twoPi = 6.283185307179586;
    mom3[0] = m0 * twoPi; mom3[1] = m1 * twoPi; mom3[2] = m2 * twoPi;
}

// The gate is now PER MEDIUM, which is what lets a scene be partially cached. Anisotropy and
// heterogeneity are both served (see volcache.h); a RAINBOW phase is not, because it is a
// wavelength-dependent Airy table whose Legendre moments are neither g^l nor achromatic.
inline bool volCacheMedOk(const Scene& sc, size_t mi, double& gOut) {
    if (mi >= sc.media.size()) return false;
    const Medium& m = sc.media[mi];
    if (!m.enabled || m.rainbow()) return false;
    gOut = m.g;
    return true;
}

// Build one grid per cacheable medium. `sigmaAt` sums EVERY enabled medium's extinction, not
// just this one's, because the transmittance a chord accrues is the transmittance of everything
// it passes through -- which is exactly what the gather's marched transmittance measures.
inline void volCacheBuildAll(const Scene& sc, const BeamMap& bm) {
    const PatTables tabs = sc.patTables();
    auto sigmaAt = [&sc, &tabs](const Vec3& p) {
        double t = 0.0;
        for (const Medium& m : sc.media) {
            if (!m.enabled) continue;
            t += (m.sigma_a(550.0) + m.sigma_s(550.0)) * m.densityAt(p, &tabs);
        }
        return t;
    };
    std::vector<VolCache>& cs = vcstate::caches();
    cs.assign(sc.media.size(), VolCache{});
    const bool vdiag = std::getenv("FTRACE_VOLCACHE_DIAG") != nullptr;
    if (vdiag) std::fprintf(stderr, "[vcdiag] buildAll: %zu media, %zu beams\n",
                            sc.media.size(), bm.beams.size());
    for (size_t mi = 0; mi < sc.media.size(); ++mi) {
        const Medium& m = sc.media[mi];
        if (vdiag) std::fprintf(stderr, "[vcdiag]   med %zu: enabled=%d rainbow=%d g=%.3f\n",
                                mi, (int)m.enabled, (int)m.rainbow(), m.g);
        if (!m.enabled) continue;
        if (m.rainbow()) {
            // Pick the emitter whose gather-time-fold beams this medium actually carries. One
            // bow LUT is per (emitter, medium), so a medium lit by two emitters would need two
            // grids; the eligibility predicate leaves the others as real beams rather than
            // serving them the wrong kernel.
            int em = -1;
            for (size_t i = 0; i < bm.beams.size(); ++i) {
                const PhotonBeam& pb = bm.beams[i];
                if (pb.med == (int)mi && pb.achro == 2 && pb.emIdx >= 0 &&
                    pb.order != kBeamOrderUnknown && (int)pb.order >= 2) { em = pb.emIdx; break; }
            }
            const Scene::BowLut* lut = (em >= 0) ? sc.bowLut(em, (int)mi) : nullptr;
            if (!lut || !lut->valid()) {
                if (vdiag) std::fprintf(stderr, "[vcdiag]   med %zu: no bow LUT (em=%d)\n", mi, em);
                continue;                             // no fold to cache: keep every beam
            }
            Vec3 mom[3];
            volBowMoments(*lut, mom);
            if (std::getenv("FTRACE_VOLCACHE_DIAG")) {
                // The l = 0 moment of a normalised phase is 1, so mom[0] must reproduce the
                // emitter's SPD-weighted mean CIE -- which is exactly what an achromatic-fold
                // beam already carries in cieA. Printing both turns the derivation into a test.
                Vec3 ref{0, 0, 0};
                for (size_t i = 0; i < bm.beams.size(); ++i) {
                    const PhotonBeam& pb = bm.beams[i];
                    if (pb.med == (int)mi && pb.achro == 2 && (int)pb.emIdx == em) {
                        ref = Vec3(pb.cieA[0], pb.cieA[1], pb.cieA[2]); break;
                    }
                }
                std::fprintf(stderr,
                    "[vcdiag] bow med %d em %d: kMom0 (%.5g %.5g %.5g) vs beam cieA "
"(%.5g %.5g %.5g)  ratioY %.4f\n",
                    (int)mi, em, mom[0].x, mom[0].y, mom[0].z, ref.x, ref.y, ref.z,
                    ref.y != 0.0 ? mom[0].y / ref.y : 0.0);
            }
            cs[mi].build(bm, volCacheRes(), 2, true, sigmaAt, 0.0, (int)mi, mom, em);
        } else {
            cs[mi].build(bm, volCacheRes(), 2, true, sigmaAt, m.g, (int)mi);
        }
    }
}

inline const std::vector<VolCache>& volCacheAll(const Scene& sc, const BeamMap& bm) {
    std::lock_guard<std::mutex> lk(vcstate::mtx());
    const vcstate::Key k = vcstate::keyOf(sc, bm);
    // The split is authoritative when it ran: never second-guess it from the map's contents,
    // because after BeamMap::build those contents no longer describe what the caches hold --
    // unless it ran on the scene at another time (gen), whose media were not this one's.
    const bool splitOwns = vcstate::builtFor().fromSplit && vcstate::builtFor().gen == k.gen;
    if (!splitOwns && !vcstate::same(vcstate::builtFor(), k)) {
        volCacheBuildAll(sc, bm);
        vcstate::builtFor() = k;
    }
    return vcstate::caches();
}

// THE DEPOSIT SPLIT. Build the caches from the raw chords, then ERASE the ones they now carry.
//
// Must run BEFORE BeamMap::build, and that ordering is the whole feature: everything expensive
// about a beam -- the SAH split, the CIE fold, the inflated box, the BVH node it occupies and the
// traversal that later walks it -- happens in or after that call. A chord removed here costs
// nothing anywhere downstream, whereas the v0.299.0 query-side skip removed only the last of
// those. Only chords whose OWN medium got a ready grid are erased, so a partially-cacheable
// scene keeps the rest as real beams. Returns the number of chords routed into the caches.
// -sunnee (0.312.0): erase the DIRECT-SUN chords -- order 1, born on a Sun, no surface interaction
// before the chord -- because sunNeeMarch / dSunNeeMarch estimate exactly that term along the
// camera ray. Everything else stays: an order-1 chord that bounced off the ground first is
// indirect light the march cannot see, and an env-lit chord is a different emitter. Returns the
// number erased and, through `powerFracOut`, their share of the map's chord power.
//
// REFUSES, loudly, and turns the flag off when any order-1 chord has UNKNOWN provenance: a map
// traced before 0.312.0 (`-loadmap` of an FTPMP08 file) or a depositor that does not track
// order. Erasing blind would either drop the bounced light or, by erasing nothing while the
// march runs, count the sun twice. The flag is cleared HERE, before the device map is uploaded
// (DBeamMap::sunNee is stamped at upload), so both backends see the same decision.
inline size_t sunNeeSplit(const Scene& sc, BeamMap& bm, double* powerFracOut = nullptr) {
    if (!pbeams::gSunNee || bm.beams.empty()) return 0;
    if (sc.sunCount <= 0) {
        std::fprintf(stderr, "[sunnee] the scene has no sun light: -sunnee has nothing to replace and is off.\n");
        pbeams::gSunNee = false;
        return 0;
    }
    const auto isDirectSun = [&](const PhotonBeam& b) {
        return b.order == 1 && b.surf == 0 && b.srcEm >= 0 &&
               (size_t)b.srcEm < sc.emitters.size() &&
               sc.emitters[(size_t)b.srcEm].shape == EmitterShape::Sun;
    };
    size_t unknown = 0, direct = 0;
    double pAll = 0.0, pDirect = 0.0;
    for (const PhotonBeam& b : bm.beams) {
        pAll += (double)b.power;
        // srcEm < 0 with a KNOWN surface count is a volume (fire) birth: not a sun, not unknown.
        if (b.order == kBeamOrderUnknown || (b.order == 1 && b.surf == 255)) { ++unknown; continue; }
        if (isDirectSun(b)) { ++direct; pDirect += (double)b.power; }
    }
    if (unknown) {
        std::fprintf(stderr,
            "[sunnee] %zu chord(s) carry no provenance (a map traced before 0.312.0, or a depositor that\n"
            "         does not track scattering order). Erasing blind would drop bounced light or count the\n"
            "         sun twice, so -sunnee is OFF for this map. Retrace it (drop the -loadmap file) to use it.\n",
            unknown);
        pbeams::gSunNee = false;
        return 0;
    }
    if (powerFracOut) *powerFracOut = pAll > 0.0 ? pDirect / pAll : 0.0;
    if (!direct) return 0;
    bm.beams.erase(std::remove_if(bm.beams.begin(), bm.beams.end(), isDirectSun), bm.beams.end());
    return direct;
}

// -sunnee (0.312.0): the sun's SINGLE-scatter term along a camera segment, by next-event
// estimation instead of stored beams (device twin: render_cuda.cu dSunNeeMarch -- same steps,
// same fold, same shadow-ray conventions as the volume-vertex sun connection in backward.h's
// neeVolume: cone-sampled direction, pdf 1/Omega, transmittance out to the scene sphere).
//
//   L_1 = integral_0^tMax  Tr_cam(t) * sigma_s(p_t) * phase(cos) * Tr_sun(p_t) * L_sun * Omega  dt
//
// evaluated with kSunNeeSteps JITTERED steps per medium span (one offset per segment, so the
// estimate is unbiased rather than a fixed quadrature), Tr_cam carried incrementally from step
// to step, Tr_sun by ratio tracking to the scene exit plus a shadow ray. The chords this replaces
// were erased by sunNeeSplit, so nothing is counted twice. An unbounded medium is cut at the
// deposit's own far limit (Renderer::kBeamFarScale) so the two estimators integrate one volume.
//
// COLOUR. Where the beams would have been folded, this term is folded the same way: a fully
// achromatic medium (Medium::achro) takes the sun's CIE integral `viewXYZ` outright; a bow
// medium with a table for this (emitter, medium) pair takes Bow(cos) * (integral SPD). Both are
// deterministic in colour -- a rainbow with no chromatic grain, which is the point. Anything
// else evaluates at the hero wavelength and scales by invPdfL like every other spectral term.
// Transmittances are at the hero wavelength in every branch, exactly as the folded beams' are.
inline Vec3 sunNeeMarch(const Scene& scene, const Renderer& mats, const Vec3& oc, const Vec3& dc,
                        double tMax, double aGlassCam, double lambda, double invPdfL, Pcg32& rng) {
    Vec3 acc{0, 0, 0};
    if (!pbeams::gSunNee || scene.sunCount <= 0 || scene.media.empty() || !(tMax > 0.0)) return acc;
    const PatTables tabs = scene.patTables();
    const Vec3 cie(cieX(lambda), cieY(lambda), cieZ(lambda));
    const double farLimit = 8.0 * std::max(scene.sceneRadius, 1e-3);
    for (size_t mi = 0; mi < scene.media.size(); ++mi) {
        const Medium& md = scene.media[mi];
        if (!md.enabled) continue;
        const double ssL = std::max(0.0, md.sigma_s(lambda));
        if (!(ssL > 0.0)) continue;
        double ta = 0.0, tb = 0.0;
        if (!md.clipToBounds(oc, dc, 0.0, tMax, ta, tb) || !(tb > ta)) continue;
        if (tb - ta > farLimit) tb = ta + farLimit;
        const int steps = pbeams::kSunNeeSteps;
        const double dt = (tb - ta) / (double)steps;
        const double jit = rng.uniform();
        double Tcam = mats.mediaTransmittance(scene, oc, dc, ta, lambda, rng);
        if (aGlassCam > 0.0) Tcam *= std::exp(-aGlassCam * ta);
        double tPrev = ta;
        for (int i = 0; i < steps && Tcam > 1e-6; ++i) {
            const double t = ta + dt * ((double)i + jit);
            const Vec3 p = oc + dc * t;
            Tcam *= mats.mediaTransmittance(scene, oc + dc * tPrev, dc, t - tPrev, lambda, rng);
            if (aGlassCam > 0.0) Tcam *= std::exp(-aGlassCam * (t - tPrev));
            tPrev = t;
            const double dens = md.densityAt(p, &tabs);
            if (!(dens > 0.0)) continue;
            for (size_t k = 0; k < scene.emitters.size(); ++k) {
                const Emitter& em = scene.emitters[k];
                if (em.shape != EmitterShape::Sun || !(em.spotOmega > 0.0)) continue;
                const double s1 = rng.uniform(), s2 = rng.uniform();
                const Vec3 wi = em.sampleCone(em.beamDir * -1.0, s1, s2);   // toward the sun
                const double dist = length(scene.sceneCenter - p) + scene.sceneRadius;
                if (scene.occluded(p + wi * scene.eps, wi, dist)) continue;
                const double Tsun = mats.mediaTransmittance(scene, p + wi * scene.eps, wi, dist, lambda, rng);
                if (!(Tsun > 0.0)) continue;
                // Light travels along -wi and leaves toward the camera along -dc: same argument
                // the beam gather hands phaseValue (dot(b.d, -dc)).
                const double cosT = dot(wi, dc);
                const double w = Tcam * Tsun * ssL * dens * dt * em.spotOmega;
                if (md.achro) {
                    acc += em.viewXYZ * (w * md.phaseValue(cosT, lambda));
                } else if (const Scene::BowLut* lut = scene.bowLut((int)k, (int)mi)) {
                    // Bow(cos) = cie * phaseLum = integral CIE*SPD*phase / integral SPD, and
                    // integral SPD = viewXYZ.y / cieMean.y (both per-nm sums, scene.h).
                    Vec3 c; double ph;
                    lut->eval(cosT, c, ph);
                    const double den = (em.cieMean.y > 0.0) ? em.viewXYZ.y / em.cieMean.y : 0.0;
                    acc += c * (w * ph * den);
                } else {
                    acc += cie * (w * md.phaseValue(cosT, lambda) * em.spdFn(lambda) * invPdfL);
                }
            }
        }
    }
    return acc;
}

inline size_t volCacheSplit(const Scene& sc, BeamMap& bm) {
    if (volCacheRes() <= 0 || !volCacheSplitEnabled()) {
        if (std::getenv("FTRACE_VOLCACHE_DIAG"))
            std::fprintf(stderr, "[vcdiag] split not attempted: res=%d splitEnabled=%d\n",
                         volCacheRes(), (int)volCacheSplitEnabled());
        return 0;
    }
    // Never erase beams the consuming gather cannot replace (see volCacheHostGather).
    // SAY SO. A flag that silently does nothing is indistinguishable from one that ran and had
    // no effect, and the difference costs real time to establish: this very guard was diagnosed
    // twice, the second time as a suspected new bug, because the refusal left no trace. The
    // shared mode-M path sets the same precedent for -checkpoint.
    if (!volCacheHostGather()) {
        static bool said = false;
        if (!said) {
            said = true;
            std::fprintf(stderr,
                "[volcache] the deposit split is on (-volcache / FTRACE_VOLCACHE_SPLIT) but the consuming gather cannot "
                "march the cache\n"
                "           (volCacheHostGather() is false: a path with no cache march, e.g. mode J's "
                "UPBP-conv wavefront queue, kWfBeamEval). Splitting\n"
                "           there would erase the order>=2 chords with nothing to add them "
                "back. Ignoring the split.\n"
                "           (Since 0.310.0 the device kGather path DOES march it -- "
                "render_cuda.cu dVolCacheMarch.)\n");
        }
        return 0;
    }
    std::lock_guard<std::mutex> lk(vcstate::mtx());
    volCacheBuildAll(sc, bm);
    vcstate::builtFor() = vcstate::keyOf(sc, bm);
    const std::vector<VolCache>& cs = vcstate::caches();
    bool anyReady = false;
    for (const VolCache& c : cs) if (c.ready) anyReady = true;
    if (!anyReady) return 0;              // every medium refused: keep every chord
    const size_t before = bm.beams.size();
    size_t w = 0;
    for (size_t i = 0; i < before; ++i) {
        const PhotonBeam& b = bm.beams[i];
        // Ask the cache itself whether it took this beam. Re-deriving the condition here is how
        // a beam gets erased that was never splatted, which deletes its energy outright.
        const bool cached = b.med >= 0 && (size_t)b.med < cs.size() && cs[b.med].ready &&
                            cs[b.med].eligible(b);
        if (cached) continue;
        bm.beams[w++] = bm.beams[i];
    }
    bm.beams.resize(w);
    // Re-taken AFTER the erase, then claimed, or the gather's content key rebuilds from the
    // remainder and replaces the caches with empty ones.
    vcstate::builtFor() = vcstate::keyOf(sc, bm);
    vcstate::builtFor().fromSplit = true;
    return before - w;
}

inline int volCacheStubSteps() {
    static const int n = [] {
        const char* e = std::getenv("FTRACE_VOLCACHE_STUB");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    return n;
}
inline double& volCacheSink() { static thread_local double s = 0.0; return s; }

template <class WeightFn>
inline Vec3 gatherPhotonBeamsW(const Scene& scene, const Renderer& mats, const BeamMap& bm,
                               const Vec3& oc, const Vec3& dc, double tMax,
                               double aGlassCam, Pcg32& rng, const WeightFn& w1) {
    Vec3 acc{0, 0, 0};
    if (bm.empty() || bm.nEmitted <= 0) return acc;
    // The camera-side spectral carrier (JSPEC: mode J's, or mode M's re-expressed), or null.
    // Constant over the segment.
    const JSpec* camSpec = w1.camSpec();
    const bool   specOn  = camSpec && camSpec->on();
    const bool   dispOn  = specOn && camSpec->disp;
    // VOLCACHE: replace the order >= 2 beam queries with a march of the cached fluence.
    // `phase` is the ISOTROPIC 1/(4 pi) -- see volcache.h for why a scalar cache admits no
    // other, and why the build refuses anisotropic media rather than pretending.
    const std::vector<VolCache>& vcs = volCacheAll(scene, bm);
    bool vcAny = false;
    for (const VolCache& c : vcs) if (c.ready) vcAny = true;
    if (volCacheRes() > 0 && vcAny) {
        const PatTables vcTabs = scene.patTables();
        const int steps = 64;
        // The direction the scattered light travels TOWARD THE CAMERA. The gather's phase
        // argument is dot(b.d, -dc) (see the note at the phaseValue call), so -dc is where the
        // SH convolution must be evaluated. Getting this sign wrong would mirror the phase lobe
        // -- forward scattering reading as backward -- and on an isotropic medium it would be
        // invisible, because l = 0 has no direction to mirror.
        const Vec3 wOut = dc * -1.0;
        for (size_t mi = 0; mi < vcs.size(); ++mi) {
            const VolCache& vc = vcs[mi];
            if (!vc.ready) continue;
            const Medium& md = scene.media[mi];
            // Bounded by the GRID, not by the ray: see VolCache::raySpan.
            double tA = 0.0, tB = 0.0;
            if (!vc.raySpan(oc, dc, 0.0, tMax, tA, tB)) continue;
            const double dt = (tB - tA) / (double)steps;
            for (int i = 0; i < steps; ++i) {
                const double t = tA + dt * (i + 0.5);
                const Vec3 p = oc + dc * t;
                Vec3 fl;
                if (!vc.inScatter(p, wOut, fl)) continue;
                const double ss = md.sigma_s(550.0) * md.densityAt(p, &vcTabs);
                if (!(ss > 0.0)) continue;
                const double T = mats.mediaTransmittance(scene, oc, dc, t, 550.0, rng);
                // phase already folded in by inScatter. A cached colour has no wavelength for the
                // carrier to be read at: atC() undoes the scale the caller's beta() puts back, so
                // this share takes the camera's own throughput, as it did before any carrier.
                acc += fl * (ss * T * dt * (specOn ? camSpec->atC() : 1.0));
            }
        }
    }
    // VOLCACHE COST STUB (FTRACE_VOLCACHE_STUB=<steps>, 0 = off). Marches the camera ray with
    // `steps` uniform samples, each doing one hashed 3D grid read, and throws the result away.
    // It renders nothing and answers one question: what would a cached-field march COST in place
    // of the beam queries VOLCACHE would remove? That term cannot come from instrumentation --
    // every counter in this file measures work that already happens -- and it is charged at every
    // optical depth while the saving shrinks with depth, so it decides the thin-media case.
    // A stub is enough because the cost is the memory traffic and the step count, not the values.
    if (const int vcSteps = volCacheStubSteps()) {
        static const std::vector<float> grid = [] {           // ~1 MB, sized like a real cache
            std::vector<float> g((size_t)64 * 64 * 64 * 4);
            for (size_t i = 0; i < g.size(); ++i) g[i] = (float)(i & 255) * (1.0f / 255.0f);
            return g;
        }();
        double sink = 0.0;
        const double dt = tMax / (double)vcSteps;
        for (int i = 0; i < vcSteps; ++i) {
            const Vec3 p = oc + dc * (dt * (i + 0.5));
            const int ix = (int)((p.x * 7.3 + 4096.0)) & 63;
            const int iy = (int)((p.y * 7.3 + 4096.0)) & 63;
            const int iz = (int)((p.z * 7.3 + 4096.0)) & 63;
            const size_t k = (((size_t)iz * 64 + iy) * 64 + ix) * 4;
            sink += grid[k] + grid[k + 1] + grid[k + 2] + grid[k + 3];
        }
        volCacheSink() += sink;      // keeps the loop from being optimised away
    }
    const double invN = 1.0 / (double)bm.nEmitted;
    const PatTables tabs = scene.patTables();
    // A beam's colour at its own wavelength: a folded record's colour belongs with its fold, and a
    // fold not taken leaves the single sample the beam was drawn as (the device's upload demotes a
    // gather-time fold's record the same way).
    const auto unfoldedCie = [&](const PhotonBeam& b, size_t i) {
        if (b.achro == 0) return bm.cie[i];
        const double l = (double)b.lambda;
        return Vec3(cieX(l), cieY(l), cieZ(l));
    };
    // The emitter a deposit-folded beam (achro == 1) can be recoloured from under a carrier, or
    // null. Only a path that met no chromatic factor stores its emitter's mean colour exactly (the
    // same float cast of em.cieMean the test below makes), and only its spectrum is that emitter's
    // SPD; mode M also folds a coloured bounce into the colour (Renderer foldT), whose spectrum the
    // carrier cannot be read against, so such a beam counts at its own wavelength instead. Mode J
    // folds only such flat paths. `-beamachro all` stores the mean on every chord it forces, and
    // they are recoloured too: that flag's approximation, the emitter's colour, kept under the carrier.
    const auto flatFoldEmitter = [&](const PhotonBeam& b) -> const Emitter* {
        if (b.achro != 1 || b.srcEm < 0 || b.srcEm >= (int)scene.emitters.size()) return nullptr;
        const Emitter& em = scene.emitters[(size_t)b.srcEm];
        return (b.cieA[0] == (float)em.cieMean.x && b.cieA[1] == (float)em.cieMean.y &&
                b.cieA[2] == (float)em.cieMean.z) ? &em : nullptr;
    };
    int  foldEm = -1;              // the emitter whose fold colour `foldCol` holds (JSPEC, below)
    Vec3 foldCol{0, 0, 0};
    bm.gather(oc, dc, tMax, [&](const BeamHit& bh) {
        const PhotonBeam& b = bm.beams[bh.idx];
        // Skip only if THIS beam's own medium has a ready grid -- a partially-cached scene
        // still gathers the uncached media's beams normally.
        if (vcAny && b.med >= 0 && (size_t)b.med < vcs.size() && vcs[b.med].ready &&
            vcs[b.med].eligible(b)) return;
        beamDiag().bump(beamDiag().pass);
        if (beamDiag().on && b.order >= 2 && b.order != kBeamOrderUnknown)
            beamDiag().passMS.fetch_add(1, std::memory_order_relaxed);
        if (b.med < 0 || b.med >= (int)scene.media.size()) {
            beamDiag().bump(beamDiag().rejMed); return;
        }
        const double lam = (double)b.lambda;
        const Medium& md = scene.media[b.med];
        const Vec3 xc = oc + dc * bh.tCam;
        // sigma_s AT the gather point — density field / imported volume included, so a
        // heterogeneous cloud shapes the bow instead of a uniform slab of it. The density
        // is wavelength-INDEPENDENT, so one evaluation serves the whole spectral bundle.
        const double dens = md.densityAt(xc, &tabs);
        const double ss = md.sigma_s(lam) * dens;
        if (!(ss > 0.0)) { beamDiag().bump(beamDiag().rejSS); return; }
        // Scattering angle. connectVolume's convention: phaseValue(dot(wIn, wToCamera)),
        // wIn = the photon's propagation direction (b.d), wToCamera = -dc.
        // THE GATHER-TIME SPECTRAL FOLD (scene.h, Scene::BowLut; PhotonBeam::achro == 2).
        // This beam's path was wavelength-independent, but its medium's phase is a rainbow
        // table, so the fold could not be taken at deposit time — the colour is not decidable
        // until the scattering angle is known, and it is known right here. Substitute the
        // whole spectral integral for the single sample: `bowCie * bowPhase` IS
        // integral of spd*CIE*p(cos,lambda) dlambda, so multiplying `bowCie` by a `w` built
        // from `bowPhase` reproduces it exactly while every other factor stays where it was.
        // sigma_s and both transmittance marches are evaluated at `lam` as before, which is
        // sound precisely because BowLut is only built for media with flat coefficients.
        //
        // WHY THIS IS GATED ON THE WEIGHT (WeightFn::kFoldGatherTime). Folding is a
        // Rao-Blackwellisation: it replaces CIE(lambda)*p(cos,lambda) by its conditional
        // expectation over lambda. That substitution is EXACT — unbiased and variance-reducing
        // — only if lambda appears NOWHERE ELSE in the term. Mode M satisfies that exactly: its
        // weight is the constant 1. Mode J does not: the merge's MIS weight is a ratio of path
        // densities and one of them carries the phase function, so w1 is itself a function of
        // lambda and E[w1(l)*CIE(l)*p(l)] != E[w1]*E[CIE*p]. The residual is Cov_lambda(w1,
        // CIE*p), and folding the weight too would not remove it: the connection techniques
        // evaluate their densities at the camera's hero wavelength, so a band-averaged merge
        // weight would stop summing to 1.
        //
        // HONEST ABOUT THE MAGNITUDE: that covariance term is NOT measurable here. Isolating it
        // (bundle suppressed in both arms, `-beamspec 1`) on gallery_rain's rain against the
        // 6212-spp mode-D reference, relative RMSE was 0.4157 folded vs 0.4263 unfolded at seed
        // 7, and 0.4875 vs 0.5033 at seed 11 — the fold is slightly BETTER on both seeds, so
        // whatever bias it carries is below the variance it removes. The gate is therefore
        // justified by a different fact, and that one IS decisive: BeamBank::push cannot store a
        // fold and a `-beamspec` bundle in the same record, and in mode J the bundle wins by a
        // mile (0.2587 / 0.2788 vs the numbers above). So mode J declines the fold at DEPOSIT
        // time and keeps its bundle; this gate is the belt to that braces, and it is what makes
        // the gather bit-identical to pre-0.256.0 should a folded bank reach it anyway (a
        // `-loadmap` of a map some other mode wrote). See known-issues.md, UPBP-BOWFOLD.
        //
        // Nor under a live camera carrier (mode M behind coloured glass, MODEM-BEAM-CARRIER): the
        // carrier is a function of lambda, so the fold would have to integrate it with the phase
        // table, which holds the integral without it. The beam then counts at its own wavelength,
        // unbiased and as noisy as an unfolded beam.
        const Scene::BowLut* bow =
            (WeightFn::kFoldGatherTime && b.achro == 2 && !specOn)
                ? scene.bowLut((int)b.emIdx, b.med) : nullptr;
        Vec3   bowCie{0, 0, 0};
        double phase;
        if (bow) bow->eval(-bh.cosT, bowCie, phase);
        else     phase = md.phaseValue(-bh.cosT, lam);
        if (!(phase > 0.0)) { beamDiag().bump(beamDiag().rejPh); return; }
        // Belt and braces: `bow` is null under any MIS weight by the gate above, so this is
        // just `phase`. It stays because the invariant it encodes is the important one — a
        // band-averaged phase belongs in the ESTIMATOR and nowhere else; every density a MIS
        // weight compares is the hero wavelength's. (Mode M's BeamWeightOne ignores the
        // argument entirely, so this costs nothing there and is bit-identical.)
        const double phaseMis = bow ? md.phaseValue(-bh.cosT, lam) : phase;
        // `invC` splits the chord's flux evenly over its spectral bundle (PhotonBeam: every
        // wavelength in a bundle carries the same power). It is exactly 1.0 for a
        // monochromatic beam, so the whole expression — and thus every pre-0.202.0 render —
        // is bit-for-bit unchanged.
        const double invC = 1.0 / (double)b.nLam();
        double w = (double)b.power * bm.kernel1D(bh.dPerp, b.med) / bh.sinT * ss * phase * invN * invC;
        // MIS (mode J); exactly 1.0 and folded away in mode M. `dens` and `phase` are handed
        // over rather than recomputed: the merge weight needs sigma_t(x) and the phase value
        // at the merge point, and both are one multiply away from what this line just built.
        w *= w1(bh, b, dens, phaseMis);
        if (!(w > 0.0)) { beamDiag().bump(beamDiag().rejW); return; }
        if (b.absorb > 0.0f) w *= std::exp(-(double)b.absorb * bh.sBeam);   // glass, beam side
        // Glass, camera side: at the beam's wavelength wherever JSPEC is on (the carrier `camSpec`
        // was snapshotted before this segment's absorption, so the partial segment is this
        // merge's to re-express), else at the camera sample's own. Not gated on the carrier
        // being live: a camera's first segment inside the glass carries a flat one.
        {
            const Material* gc = w1.glassCam();
            const double aC = gc ? gc->absorb(lam) : aGlassCam;
            if (aC > 0.0) w *= std::exp(-aC * bh.tCam);
        }
        if (bh.sBeam > 0.0)  w *= mats.mediaTransmittance(scene, b.o, b.d, bh.sBeam, lam, rng);
        if (bh.tCam  > 0.0)  w *= mats.mediaTransmittance(scene, oc, dc, bh.tCam, lam, rng);
        // A sun's first leg (BeamMis::sunLeg): the NEE leg's haze to this point, not the walk's,
        // the leg having begun `leadIn` before the beam's clipped origin.
        if (const BeamMis* lm = (w > 0.0) ? bm.misOf(bh.idx) : nullptr; lm && lm->sunLeg)
            w *= sunLegFactor(scene, b.o - b.d * (double)lm->leadIn, b.d, b.o + b.d * bh.sBeam,
                              lam, rng);
        if (!(w > 0.0)) { beamDiag().bump(beamDiag().rejTr); return; }
        if (beamDiag().on) {
            beamDiag().wAll.fetch_add(w, std::memory_order_relaxed);
            if (b.order >= 2 && b.order != kBeamOrderUnknown)
                beamDiag().wMS.fetch_add(w, std::memory_order_relaxed);
        }
        // JSPEC: the camera's spectral factors at THIS beam's wavelength (or, for a deposit-
        // folded beam, over its emitter's fold quadrature). Off, and bit-identical, unless the
        // camera path met a chromatic factor.
        if (dispOn) {
            // Windowed (JSpec::disp): only light at lambda_c counts, coloured there.
            const double lc = (double)camSpec->lamC;
            const Vec3 cieC(cieX(lc), cieY(lc), cieZ(lc));
            const Emitter* flat = flatFoldEmitter(b);
            if (flat) {
                acc += jDispFoldColor(*camSpec, *flat) * (w * camSpec->atC());
            } else {
                const double ww = jDispWeight(*camSpec, lam);
                if (ww > 0.0) acc += cieC * (w * ww * camSpec->atC());
            }
        } else if (specOn) {
            const Emitter* flat = flatFoldEmitter(b);
            if (flat && flat->foldN > 0) {
                // Constant over the segment for one emitter, and most beams in a frame share
                // one: computed once per run of them (a pass over the carrier's cells).
                if ((int)b.srcEm != foldEm) {
                    foldEm = (int)b.srcEm;
                    foldCol = jSpecFoldColor(*camSpec, *flat, bm.cie[bh.idx]);
                }
                acc += foldCol * w;
            } else {
                acc += unfoldedCie(b, bh.idx) * (w * camSpec->at(lam));
            }
        } else {
            acc += (bow ? bowCie : (b.achro == 1 ? bm.cie[bh.idx] : unfoldedCie(b, bh.idx))) * w;
        }
        // SECONDARY wavelengths of the bundle. They share this beam's geometry, its kernel
        // weight and BOTH transmittance marches — the bundle only exists on a path whose
        // extinction is achromatic (Renderer::beamSpecC), which is precisely the condition
        // that makes those marches wavelength-independent — so all that differs is
        // sigma_s * phase * CIE, and each member's own accumulated spectral weight `wS`.
        // `w / (ss * phase)` recovers the shared factor with one division instead of
        // rebuilding the chain, and both terms are known positive.
        //
        // `wS[i]` is T(lamS[i])/T(lambda) — what the path's spectral factors did to member i
        // RELATIVE to the hero (photonbeams.h; the tracer-side accumulator is render.h's
        // `specW`). It is exactly 1 on a path that never met such a factor, which is every
        // bundle a pre-0.257.0 build could deposit, so those renders are bit-identical.
        if (b.nSec > 0) {
            const double wShared = w / (ss * phase);
            for (int i = 0; i < b.nSec; ++i) {
                const double li = (double)b.lamS[i];
                const double ssi = md.sigma_s(li) * dens;
                if (!(ssi > 0.0)) continue;
                const double phi = md.phaseValue(-bh.cosT, li);
                if (!(phi > 0.0)) continue;
                if (dispOn) {
                    const double ww = jDispWeight(*camSpec, li);
                    if (!(ww > 0.0)) continue;
                    const double lc = (double)camSpec->lamC;
                    acc += Vec3(cieX(lc), cieY(lc), cieZ(lc)) *
                           (wShared * (double)b.wS[i] * ssi * phi * ww * camSpec->atC());
                    continue;
                }
                acc += Vec3(cieX(li), cieY(li), cieZ(li)) *
                       (wShared * (double)b.wS[i] * ssi * phi * (specOn ? camSpec->at(li) : 1.0));
            }
        }
    });
    return acc;
}

// Mode M's instantiation: the estimator with no MIS partner. `camSpec` and `glassCam` are the
// camera side BeamWeightOne describes; the caller scales the result by its throughput, through
// camSpec->beta() when it passes a carrier. Both null (no chromatic factor met, no glass around
// the segment) is the gather exactly as it was before either existed.
inline Vec3 gatherPhotonBeams(const Scene& scene, const Renderer& mats, const BeamMap& bm,
                              const Vec3& oc, const Vec3& dc, double tMax,
                              double aGlassCam, Pcg32& rng,
                              const JSpec* camSpec, const Material* glassCam) {
    BeamWeightOne w;
    w.spec = camSpec; w.glass = glassCam;
    return gatherPhotonBeamsW(scene, mats, bm, oc, dc, tMax, aGlassCam, rng, w);
}
