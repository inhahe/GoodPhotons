# ftrace — reference

The complete reference for ftrace's render modes, cameras, materials, spectra,
lights, geometry, textures, patterns, media, scene language and command line.
[`README.md`](README.md) is the short version — what ftrace is, how to build it,
and how to get a first image out of it.

Three neighbouring documents cover what this one only summarises:

| Document | Covers |
|---|---|
| [`FTSL.md`](FTSL.md) | The **authoritative** scene-language grammar: every block, every key, every value form, and exactly what the parser accepts. The [Scene language](#scene-language-ftsl) section below is a tour, not a spec. |
| [`tools/loom/README.md`](tools/loom/README.md) | Loom, the Python procedural-animation toolkit that generates scenes and drives frame sequences. |
| [`known-issues.md`](known-issues.md) | Unsolved bugs and tracked technical debt. |

---

## Contents

- [Render modes (`-mode`, or per-camera `mode`)](#render-modes--mode-or-per-camera-mode)
  - [Mode `W` — the deterministic (POV-Ray-style) preview](#mode-w--the-deterministic-pov-ray-style-preview)
  - [Per-object render modes (`mode D` / `mode J`)](#per-object-render-modes-mode-d--mode-j)
  - [Caustics seen through glass — which modes can render them](#caustics-seen-through-glass--which-modes-can-render-them)
  - [Speed / accuracy / ability tradeoffs](#speed--accuracy--ability-tradeoffs)
  - [Analytic specular connections — what mode `B` can image directly](#analytic-specular-connections--what-mode-b-can-image-directly)
  - [Radiance cache (`-radcache`) — mode `R`, CPU](#radiance-cache--radcache--mode-r-cpu)
  - [Backends & performance (`-device`, `-wavefront`)](#backends--performance--device--wavefront)
- [Cameras](#cameras)
  - [Motion blur (`shutter_open` / `shutter_close`, group `motion`)](#motion-blur-shutter_open--shutter_close-group-motion)
- [Materials](#materials)
  - [Hair and fur fibers (`hair`)](#hair-and-fur-fibers-hair)
    - [The medulla — what makes fur not hair](#the-medulla--what-makes-fur-not-hair)
    - [`preset` — measured species](#preset--measured-species)
    - [Dual scattering (`-dual-scatter`)](#dual-scattering--dual-scatter)
      - [The fiber-density grid (`-dual-grid`)](#the-fiber-density-grid--dual-grid)
      - [The coat as a medium (`-fur-volume`)](#the-coat-as-a-medium--fur-volume)
      - [Choosing a tier (`-fur-lod`)](#choosing-a-tier--fur-lod)
- [Spectra (SPDs, reflectances, indices)](#spectra-spds-reflectances-indices)
  - [Spectral representation vs. other renderers](#spectral-representation-vs-other-renderers)
- [Lights](#lights)
- [Geometry](#geometry)
  - [Deforming a mesh (`deform`)](#deforming-a-mesh-deform)
  - [Curves and fibers (`curve`)](#curves-and-fibers-curve)
  - [Grooms (`fur`)](#grooms-fur)
  - [Implicit surfaces (`isosurface`)](#implicit-surfaces-isosurface)
- [Textures](#textures)
  - [Stochastic tiling (`tiling stochastic`)](#stochastic-tiling-tiling-stochastic)
- [Procedural patterns (math-driven materials)](#procedural-patterns-math-driven-materials)
  - [Putting them together — non-stationary noise](#putting-them-together--non-stationary-noise)
- [Participating media / fog](#participating-media--fog)
- [Scene language (FTSL)](#scene-language-ftsl)
  - [Where asset paths are looked for](#where-asset-paths-are-looked-for)
  - [Conditional blocks (`prefer { … } else { … }`)](#conditional-blocks-prefer----else---)
  - [Curves of curves (recursive `curve`, 0.326.0)](#curves-of-curves-recursive-curve-0326-0)
  - [The groom tool (`-groom`)](#the-groom-tool--groom)
  - [Including files (`include "file.ftsl"`)](#including-files-include-fileftsl)
  - [Camera animation (`camera_path`, `camera_orbit`)](#camera-animation-camera_path-camera_orbit)
  - [Time in expressions (`t`, `-at`)](#time-in-expressions-t--at)
  - [Multi-camera shared photon pass (modes `A`, `B`, and `M`)](#multi-camera-shared-photon-pass-modes-a-b-and-m)
    - [Mode `M` and participating media — `-beams`](#mode-m-and-participating-media---beams)
  - [Stereoscopic 3-D (`-stereo`)](#stereoscopic-3-d--stereo)
  - [Animated geometry (OBJ sequences) → video](#animated-geometry-obj-sequences--video)
  - [The shared grammar](#the-shared-grammar)
  - [Importing Mitsuba scenes](#importing-mitsuba-scenes)
- [N-dimensional rotation (`-nd`)](#n-dimensional-rotation--nd)
  - [Why a zero-filled lift is only a 3x3 matrix](#why-a-zero-filled-lift-is-only-a-3x3-matrix)
  - [Implicit fields: the other N-D route](#implicit-fields-the-other-n-d-route)
  - [Filling the extra dimensions](#filling-the-extra-dimensions)
  - [The interactive slider bank](#the-interactive-slider-bank)
  - [Saving the projected model](#saving-the-projected-model)
- [Command-line reference](#command-line-reference)
- [Output](#output)
  - [How long output is kept](#how-long-output-is-kept)
  - [Elapsed times and ETAs](#elapsed-times-and-etas)
  - [Denoising (`-denoise`)](#denoising--denoise)
  - [Learned denoising (`-oidn`)](#learned-denoising--oidn)
  - [Temporal denoising of a shot (`-denoise-shot`)](#temporal-denoising-of-a-shot--denoise-shot)

---

## Render modes (`-mode`, or per-camera `mode`)

Modes `A`/`B`/`C`/`P` trace **identical forward physics** and differ only in how
the camera *measures* the light (splat vs. physical catch vs. composite). `R` and
`D` are separate backward / bidirectional estimators; `U` and `J` are `D` combined
under MIS with a photon estimator (surface merges and volume beams respectively).
All modes are unbiased and
converge to the same image; they trade **speed, noise character, and which light
paths they can capture at all**.

| Mode | Name | What it does | Backend |
|---|---|---|---|
| `A` | Finite-lens camera | Forward next-event splat through a finite aperture + thin lens, or through a physical `lens { }`'s real glass (true depth of field, efficient) | CPU + GPU |
| `B` | Pinhole splat *(default)* | Light-tracing splat to a pinhole camera (through a physical `lens { }`'s glass as in `A`, when the camera has one); independent photons | CPU + **GPU** |
| `C` | Finite-aperture catch | Forward photon catch through a thin lens or a physical lens (real depth of field) | CPU + GPU |
| `R` | Backward reference | Backward path-traced reference image; drives the physical-lens camera | CPU + **GPU** |
| `W` | Deterministic preview | Mode `R` with **every estimator replaced by a fixed quadrature** — a POV-Ray-style Whitted render that is noise-free at `-spp 1` and ~2 orders of magnitude faster than converging `R`. Trades multi-bounce GI (see `-ambient` for a flat fill, `-gi` for a real deterministic one-bounce gather) and unbiasedness for speed. **Caveat — media/GRIN need spp.** Mode `W` samples a participating medium's free flights (and a fire's light) at random, so any medium is grainy at 1 spp and converges with passes; below 64 spp ftrace prints a `[mode W] note` saying so. And "noise-free at 1 spp" holds only while the path stays in the hero *bundle*; a medium whose extinction varies with wavelength, a GRIN volume, or `-heroc 1` drop it onto a scalar path carrying **one wavelength per sample** (a grey fog, cloud or rain keeps the bundle: since 0.375.0 on the CPU, 0.379.0 on the GPU), and mode `W`'s wavelength lattice depends on the sample index *alone* (shared by every pixel), so an N-spp frame is the whole image rendered at N shared wavelengths. The error is a **uniform colour cast**, not noise — it does not average down per pixel. Measured on `gallery_rain` in 0.199, when its rain still dropped the bundle, frame-mean B/G vs. the converged answer 0.705: `1 spp → 0.000` (no blue at all), `8 → 1.243` (magenta), `16 → 0.691`, `64 → 0.694`. Use `-spp 64` or more on such a scene; ftrace prints a `[mode W] WARNING` below that. This is also why a live `-window` on such a render **changes hue between repaints** while it climbs through the first few dozen spp. Also drives the interactive viewer's live lit preview (`-explore`, `T`) | CPU + **GPU** (see below) |
| `V` | Validate | Runs `B` and `R`, scales one to the other by the ratio of their sums, and reports the residual | CPU (+GPU forward pass) |
| `P` | Composite | Forward `B` for diffuse/caustic pixels + a backward camera ray for specular/coated surfaces | CPU + **GPU** |
| `D` | BDPT | Bidirectional path tracing with MIS over every light×camera connection | CPU + **GPU** |
| `M` | Photon map | Builds a **view-independent** photon map once, then gathers the camera image from it — a direct radius density estimate at the first diffuse hit, or a Jensen final gather one bounce away with `-pmfg <K>` (reusable across cameras). The map is **surfaces only**: add `-beams` for the view-independent photon-beam volume cache, without which participating media render as nothing. Since 0.252.0 a single-camera render **redraws the whole light side each epoch and averages** (photon map, caustic map and beam map, `-beamfreeze` to opt out), so the map's own noise falls with render time instead of freezing on one realization — before that, mode `M` had a floor `-spp` could not touch, most visibly as coloured bars through wavelength-dependent media. (0.253.0 finished the job: a *plain* fixed-`-spp` single-camera render takes a different internal route — the shared/GPU one — which was still freezing.) Multi-camera renders still build the map **once**, which is the amortisation this mode exists for | CPU + **GPU** (both the direct estimate and `-beams`) With `-sunnee` (0.312.0) the sun's **single scatter in media** is marched by next-event estimation along the camera ray instead of gathered from stored beams -- the fix for beam streaks in backlit media; see the flag in the command-line reference. Since 0.317.0 its gather also takes a **layered material's coat lobe** (with probability R, the Fresnel reflectance at that angle) instead of always entering to the body, so a clearcoat shows its sheen and the two backends agree. Since 0.314.0 the gather's **hero wavelength is stratified across each pixel's samples** (since 0.434.24 the golden-ratio sequence over the emission CDF, by each sample's index, under a per-pixel rotation, so a resumed, stopped or still-converging image is as evenly spread over the spectrum as a finished one), which takes the spectral grain of every bright chromatic term -- the sun's disc through a cloud, a rainbow -- from the 1/sqrt(N) of independent draws to about 1/N; and a camera segment aimed at a `light sun`'s disc takes its media transmittance from 64 ratio-tracking samples instead of one, so the disc holds a steady brightness from frame to frame. |
| `S` | SPPM | Stochastic **progressive** photon mapping: repeated photon passes with a shrinking per-pixel radius — converges (unbiased in the limit), bounded memory, excels at caustics. **Surfaces only:** a scene with a medium that absorbs or scatters is refused, as in mode `U` (since 0.384.2; before, its fog rendered black while dimming what lay behind it); a pure gradient-index field (GRIN with no extinction) still renders | CPU + **GPU** |
| `U` | VCM/UPS | Vertex **connection and merging**: BDPT vertex connections **and** SPPM photon merging combined under one MIS weight — robust across diffuse GI, glossy, and caustics in a single estimator | CPU + **GPU** |
| `J` | UPBP | Mode `D` **plus** the mode-`M` photon-beam volume cache, combined under one MIS weight — the volumetric counterpart of `U`. Connections carry the paths beams are blind to (multiple scattering, surfaces); beam merges carry the deep-in-a-thick-medium paths the camera's distance sampling never reaches. **Since 0.387.0 it also renders caustics seen through glass** (a sunlit caustic viewed through a lens, a prism, a glass plate), which no mode-`D` strategy can reach: its merges now take photons and beams that arrived through a specular bounce, and modes `D`/`J` aim part of the sun's light at the scene's glass (`-sunaim`), so those caustics, and every caustic seen directly, converge much faster. Beams are **on by default** here (`-nobeams` to disable, which reduces it exactly to mode `D`) and are built from mode `J`'s **own light subpaths** since 0.216.0, so `-n` counts subpaths, not photons. Since 0.242.0 the map **sizes itself** (since 0.435.0 only under `-jbeams auto`; the default is a fixed map of 1000 beams, `-jbeams <N>`, and `-jbeams off` drops it — see the beam-budget box under **Mode `J`**) from the scene's `-beamk` knee via a discarded pilot, so **leave `-n` off** — giving it is read as an expert overriding the budget and switches the budget off; `-beamcount` (default 1e6) remains a resource ceiling on top of the knee. Since 0.247.0 the light side is **redrawn each epoch and averaged**, so the merge half's noise falls with render time instead of freezing on one realization (`-beamfreeze` opts out). **Correct as of 0.219.0** — both techniques are MIS-weighted and merged paths obey the same `-depth` cap the connections do, so mode `J` estimates the same image mode `D` does (`J/D` mean 1.0006 on `_fog_cornell` and 0.9973 on the thick `_fog_thick` when measured, against 2.0374 and 1.654 before the weights and the cap). Since 0.386.1 a merge reads the camera path's colours (wall albedos, a rainbow's phase, Fresnel, coloured glass) at the merged beam's or photon's own wavelength. Before that it read them at the camera's, which washed colours toward grey and moved brightness: on `_fog_cornell` at depth 8, J/D went from −2.3 % (red wall's side +4–10 %, green's −10–14 %) to −0.7 %, flat across the frame. That −0.7 % is the beam kernel's blur at the default `-beamblur`, and it shrinks with the radius. Correct, but not yet *faster* than `D` — see **Mode `J`** below. Since 0.386.0 its camera pass is **2.6x faster** on a deep media scene (`gallery_rain`'s still, `max_bounce 32`: 4.1 -> 1.6 s/spp against mode D's 0.67), from right-sized wavefront waves and a beam gather that walks each transmittance once per beam and per camera segment instead of once per hit; and a scene can now use it only where it pays, with **per-object modes** (below). Since 0.258.0 `-jsurf` adds a **second merge kind**, mode `U`'s surface point merges, under the same denominator — connections + beam merges + vertex merges in one mode; on by default since 0.260.0 (`-nojsurf` turns it off) and on the GPU since 0.263.0. (It was to retire mode `U`; measured head to head on mode `U`'s own workload, `U` won by 4-6x at equal time and stays.) | CPU + **GPU** (camera pass, 0.244.0; the beams' light pass stays on the CPU on both backends, the surface photons' runs on the device since 0.272.0 -- `-jhostlight` for the host's) |

### Mode `W` — the deterministic (POV-Ray-style) preview

Every other backward mode here is **Monte Carlo**, so its images are noisy until you
spend samples: mode `R` draws a random point on each area light, a random direction in
each glossy lobe, a random Russian-roulette coin at each specular vertex, a random
subpixel offset, and a random wavelength. That's why `-mode R` looks grainy even with
`-rgb` — `-rgb` only removes the *wavelength* dimension, not the other four.

The classic ray tracers (POV-Ray, and Whitted's original) are noise-free precisely
because they replace all of those draws with **fixed quadratures**, and `-mode W` does
the same on top of ftrace's mode-R walk:

| Mode `R` (random) | Mode `W` (fixed) |
|---|---|
| one random point per area light | an **N×N lattice** over the light (`-whitted-grid`, default 4 → 16 shadow rays) |
| random direction in the glossy lobe | a **fixed lattice** on the lobe, indexed by (sample, bounce): sample 0 is the **mirror direction**, weighted by the lobe's albedo (its reflectance; a Fresnel coat's lobe, which has no multiple scattering, that times its single scattering's share; a manual coat's, which has, its reflectance), and extra `-spp` spread the lobe |
| Russian roulette at specular vertices | **attenuate the throughput** instead, and stop below an `adc_bailout`-style 1/512 cutoff |
| random branch at half-mirrors / layers / mixes / thin films / multilayers | the **dominant** branch, weighted (mixes hard-threshold at ½) |
| random diffraction order at a `grating`; random Stokes-shift excitation λ at a `fluorescent` | the same weighted pick, but driven by a **low-discrepancy lattice** indexed by (sample, bounce) instead of the rng — one *fixed* choice per sample, not a coin. Sample 0 gives the grating's **specular order m = 0** and the **median** excitation λ; extra `-spp` fan the diffracted spectrum out into the higher orders |
| random wavelength per sample | a fixed lattice of **8 hero wavelengths** riding one BVH walk |
| random subpixel jitter | a progressive low-discrepancy pattern, **identical in every pixel** (sample 0 is the pixel centre) |
| stochastic diffuse indirect | dropped — implies `-direct-only`; see `-ambient` |

The last row is the point: neighbouring pixels differ only by their *geometry*, never by
their *luck*, so there is nothing to average out. On a 420² test scene, mode `R` on the
CPU needs ~625 spp (~80 min) to reach 4 % graininess; mode `W` produces a clean image in
**14.6 s at `-spp 1`** — about **300×**. In mode `W`, `-spp` stops meaning "less noise"
and starts meaning *finer antialiasing and a denser spectrum*; the picture gets sharper,
never less grainy, and the progress line reads `deterministic` instead of a noise figure.

**One exception: participating media.** The quadrature above covers the *surface* half of
mode `R`. The fog branch was never converted, so a scene with a `medium` still takes a
**random free flight** (`−ln(1−u)/σt`) and a **random** volume shadow connection at each
pixel. The result is bit-identical run to run (the rng is seeded from the pixel), but it is
*speckled*, not noise-free — at `-spp 1` each pixel either misses the light entirely or
connects and carries the whole `1/pdf` as a blown-out dot. Add `-no-media` for a genuinely
clean 1-spp preview, or spend `-spp 32..64` to converge the haze.

**And media are one of the few places the CPU and GPU backward tracers disagree.** The
**GPU** megakernel superposes the scene's **whole** `media` list — every `bounds` region,
every `density` field, every per-medium phase function, `phase rainbow` included — so
`-mode W` on the GPU renders bounded clouds and a real rainbow. The **CPU** backward tracer did the same until v0.254.0 — `Scene::backwardMedium()` collapsed everything to the **first authored medium** as a global homogeneous haze with `bounds`/`density` ignored — but **that limitation is gone**: `backward.h` now superposes the whole list through the same `Renderer` implementation the forward tracer uses (extinction adds, so transmittance is the product; the first collision in a union of Poisson processes is the earliest free flight). Verified on `scenes/_fog_st6.ftsl`, which carries two media: CPU and GPU agree to **5.6 %** in mean radiance and neither emits a `[medium]` warning, where a collapse to one unbounded haze would differ totally. *(The `phase rainbow` half of the old claim is NOT re-verified here — a mode-`W` probe of `_rainbow_test.ftsl` renders black on both backends, so that rig could not see the effect; that scene is validated with `-mode M -beams` in its own section.)* ftrace warns (`[medium] …`) when a render's backward layer
lands on the degraded CPU path. Both the noise and the divergence are logged in
`known-issues.md`.

This is **not** only a multi-medium problem — one `bounds`ed medium is enough. The CPU path
drops the bounds and fills the whole world with that fog, which is a *different scene* rather
than a rougher render of the same one, so the error is unbounded: on `scenes/_slab_ss.ftsl`
(a single bounded slab and nothing else) CPU mode `R` comes out **304×** the analytically
correct radiance. The one case the CPU backward tracer renders faithfully is a single
**unbounded homogeneous** haze; for anything else, `-device gpu`.

**`-ambient <v>` — the GI stand-in.** With the diffuse indirect bounce gone, a *closed*
room previews with black shadows, because everything not directly facing the light is lit
purely by bounce. `-ambient` adds POV-Ray's flat fill at every diffuse vertex; it is
dimensionless — a fraction of a light's own radiance — so a given value means the same
thing whatever the scene's absolute radiometric scale. That makes it *scale*-independent,
which is not the same as scene-independent: how much fill a room actually wants still
depends on how closed and how reflective it is. `0.02..0.2` is the useful band for a fairly
open room (on the gold-gyroid room, `0.05` roughly halves the error against the full-GI
reference), but a small closed bright box wants far less — nearer `0.01` (see `-gi` below).
Sweep it rather than trusting one number. It is physically a lie, and it is what makes the
mode usable indoors.

**`-gi <n>` — real one-bounce GI, and why it's safe on animation.**
`-gi <n>` replaces the flat term with an actual **deterministic single-bounce hemisphere
gather**: at every diffuse vertex it traces `n` rays along a fixed lattice and takes
whatever mode-`W` radiance each one finds. `16..64` is the useful band; cost scales
with `n`.

Measured on an all-diffuse Cornell box (`scraps/cor_gi.ftsl`, 240², **absolute exposure**,
against mode `R` converged to 0.8 % noise / 15636 spp), whole-frame mean |luminance error|
over the box interior, and a **colour-bleed** score — how much redder the floor is beside
the red wall than beside the green one, which cancels the light's own tint and the exposure
and so is the one thing a grey fill provably cannot buy:

| mode `W` variant | mean \|err\| | colour bleed |
|---|---|---|
| direct only | 33.32 | 13 % |
| best flat fill, `-ambient 0.01` | 7.01 | 18 % |
| gather only, `-gi 32` | 12.91 | 55 % |
| **`-ambient 0.01 -gi 32`** | **5.40** | **80 %** |

So the honest headline is **23 %** less luminance error than the best flat fill — not a
landslide — but **4.5× more of the colour bleeding** (80 % vs 18 %), and that gap is the
real point: the flat fill's bleed score never exceeds 43 % no matter how bright it is
driven, because a grey constant cannot carry a wall's colour. Contact darkening behaves the
same way: the gather's signed error in the darkest decile is +0.2 at `-ambient 0.005`,
i.e. essentially exact, where the flat fill has to trade the crevices against the open
faces with one knob.

Two limits worth knowing, both measured:

* **The gather saturates at about `-gi 32`.** 12.91 → 12.80 → 12.77 → 12.77 for
  `-gi 32/64/128/256`. Past that the residual is not the direction count, it is the
  *single bounce*: in a closed box of 0.75-albedo walls the interreflection series totals
  ~1/(1−0.75) = 4× the first bounce, so one bounce structurally cannot get there. This is
  why the combination wins — `-ambient 0.01 -gi 32` (5.40) beats `-gi 256` alone (12.77)
  at a fraction of the cost, because the flat tail is standing in for the *rest of the
  series* rather than for all of GI.
* **`-spp` is what removes the banding.** Residual blotchiness falls 6.57 → 2.41 → 1.65
  for `-spp 1/4/16` (and mean error 5.40 → 5.09 → 4.88). `-spp 4` buys most of it.

> **The useful `-ambient` value is scene-dependent — sweep it.** The `0.02..0.2` band
> above suits a fairly open room; on this *closed* box the optimum was **0.01**, and
> `0.05` already overshot the darkest decile by +28 luminance units. Because it is a
> fraction of a light's own radiance, a small closed bright box needs far less of it than
> the number alone suggests.

The design difference from POV-Ray matters if you are rendering a sequence. POV-Ray's
radiosity caches irradiance at an **adaptively chosen** sparse point set and interpolates.
Which points get sampled depends on render order and on the local geometry, so on animated
geometry the cache's low-frequency blotches pop in and out between frames — which is why
POV-Ray animations conventionally pre-bake one cache and reuse it, and why that only works
when nothing moves. This gather has **no cache and no adaptivity**: its direction set is a
pure function of (lattice index, sample index) and never of the scene, so two frames of a
rotating object are lit by the identical estimator and **a seamless loop cannot flicker**.
The price is that residual error appears as low-frequency *banding* rather than noise — but
banding is a smooth function of the surface normal, so it slides smoothly as geometry
turns, where cache splotches jump. Raise `-gi`, or raise `-spp` (which rotates the lattice
progressively), to push it down.

That is measured too, not just argued (`scraps/gi_temporal.py`): a box on a turntable
through a 12° arc, scored on the per-pixel discrete *second* difference in luminance — the
quantity that spikes when a value pops between frames even if the frame-to-frame difference
looks reasonable. Normalised against the first difference, `-gi 32` scores **1.907** against
a direct-only control of **1.851** — within 3 % of the smoothest thing this renderer can
produce — and at `-spp 4` it comes in *below* the control, at 1.369. (The test resolves
gross flicker, the multi-unit blotches a cache pops; 8-bit output puts a rounding floor
under the subtle end.)

`-ambient` still applies alongside `-gi`, now in its honest role: the **far-field** fill a
gather ray picks up when it escapes the geometry. In an empty scene every direction
escapes, so the gather collapses back to the flat term — switching `-gi` on never steps the
exposure. This is verified rather than asserted: on `scraps/gi_collapse.ftsl` (a lone
diffuse quad lit only by `ambient`) `-gi 32` and `-gi 0` render **pixel-identical** frames,
which is the check that the gather's cosine normalisation is right. The one legitimate
exception is a directly visible light: a gather ray that lands on an emitter contributes
nothing, because the vertex's own next-event estimation already counted that light, so the
solid angle the emitter subtends loses its share of the far-field fill. In effect the
luminaire occludes the ambient sky, which is what you want, but it does mean `-gi` and
`-ambient` are not bit-identical in an open scene with a visible lamp.

> **Watch the auto-exposure when judging `-ambient`.** By default the tone map anchors on
> the image's own 99th percentile, so raising `-ambient` raises the mean radiance and the
> anchor immediately divides it back out — the frame does not get brighter so much as
> **flatter**. Sweeping `-ambient 0 → 0.30` on a closed box moved the anchor by **5×**
> (3.57e-13 → 7.05e-14). If you are comparing fills, or matching a preview against a
> converged render, put the scene in **absolute mode** first (author `lumens`/`power` on a
> light — see *Absolute power*) so the gain is fixed and a brightness change is a real
> brightness change.

**On the GPU.** Since v0.110.0 mode `W` also runs on the **backward megakernel** (`-device
gpu`/`auto`), with the deterministic estimators ported rather than approximated — the light
grid, the throughput cutoff, the dominant branches and all three radical-inverse lattices
(subpixel / wavelength / glossy lobe) are the same quadratures the CPU uses, indexed by the
same absolute sample index. On the A/B test bed (`scraps/n3_gpu.ftsl`, 800×520, `-spp 16`,
absolute exposure) **99.4 % of channel samples are bit-identical** between `-device cpu` and
`-device gpu` and 99.96 % are within one 8-bit code; the residual is confined to
**single-pixel slivers on silhouettes and shadow edges** (zero pixels sit inside a ≥3 px-wide
disagreeing region), which is what the device's fp32 `Real` and its coarser `RAY_EPS` cost.
It is not bit-exact and cannot be — but it is not a different *image*. The same render is
**12.1 s → 0.3 s** (≈40×) on a 4090 versus 12 CPU threads.

Since v0.116.0 **the whole mode is on the device** — nothing mode-`W`-specific falls back to
the CPU any more. `-gi` (the deterministic one-bounce gather) was the last holdout and landed
in 0.116.0; the device runs the gather as a compile-time-bounded recursion, and it reproduces
the CPU image to the same fp32 tolerance as the rest of the mode (on a Cornell box at
`-gi 32`, 98.7 % of samples bit-identical, every 20 px block agreeing in luma *and* chroma to
under 0.4 of an 8-bit code). Diffuse, diffuse-transmit, mirror, glossy, filter, material
mixes, the full **split-at-dispersion** walk over glass / thin-film / multilayer / grating /
half-mirror / fluorescent (described below), `-gi`, `-ambient`,
area/sphere/cylinder/spot/sun/env lights and the physical lens all run on the GPU. (Mode `W`
can still fall back for reasons that are not mode-`W`-specific — a `layered` material, say,
gates the whole backward megakernel — and a `[device] … using CPU` line says so when it
happens.) `-rgb` is ignored in mode `W`: the fast RGB kernel is a separate reduced tracer with
no deterministic estimator, so it would hand back exactly the noise mode `W` exists to remove.

**Honest limits.** Mode `W` is a *preview*, not a reference: it is biased. **Rough glossy metal is the one
thing that wants `-spp` > 1**: at 1 spp the lobe is its single mirror direction, so a satin
metal previews crisper than it renders. It is not stuck there — the lobe direction comes off
a deterministic lattice indexed by the sample index, so extra passes resolve it (on gold at
roughness 0.35, mean error falls **19×** from 1 spp to 256 spp; before v0.109.0 it fell 6 %,
because every sample re-traced the *identical* direction and no budget could fix it). A
**`grating` wants `-spp` > 1 for the same reason**: at 1 spp it takes the specular order
`m = 0`, so it previews as a plain mirror with no rainbow, and extra passes fan the spectrum
out into the higher orders. A **`fluorescent` dye is free at 1 spp** since v0.115.0: its single
excitation wavelength is the median of that dye's *own* excitation distribution — absorption band ×
illuminant — rather than of the illuminant alone, so a dye that only absorbs blue is excited by the
one canonical sample instead of being sampled past its own absorption edge. (Under a 6500 K lamp a
`shortpass edge=480` dye lands at 422 nm, where its `aEff` is 0.83.) The same per-material
excitation CDF is a variance reduction in the stochastic modes, where draws used to be thrown at
the whole illuminant and mostly wasted; `-checkfluoro` estimates the reradiation weight both ways
and asserts they agree, so it is a pure importance-sampling change, not a re-tuning.
**A `-gi` gather over a *caustic* wants `-spp` > 1** — put a glass ball in a box and the floor
around it picks up thin, bright, dashed contour curves at 1–4 spp. They are real light: a
gather ray that refracts through the ball and lands on the lamp, which is a caustic path next-event
estimation structurally cannot sample (the lamp is behind a refracting surface), so the only
estimator for it is the emitter hit itself. They read as *curves* rather than as grain because
sharing one direction lattice across every pixel is the whole point of the mode: "does gather
direction #k reach the lamp through the ball?" flips at one coherent contour in the image instead
of dissolving into per-pixel noise. Three levers, cheapest last: they integrate away —
invisible by `-spp 64`; `-gi-bounce 1` removes them outright at 1 spp by denying a gather ray the
second bounce a caustic needs, keeping the colour bleed and losing only the caustic; or
**`-gi-clamp 0.1`** caps one gather ray's returned radiance and keeps the caustic as a *soft*
highlight for free. The clamp is the usual answer — measured on the repro scene at `-gi 32 -spp 1`
it costs **0.31 % of frame luminance** and, because it is applied per wavelength rather than per
bundle, cannot make the hero and single-λ paths disagree. Keep it above `-ambient`, though: an
escaping gather ray returns the flat `-ambient` far-field fill and the clamp caps that too, so the
gather's fill is effectively `min(-ambient, x)` and a smaller `x` simply darkens the whole scene.
A half-mirror or layered coat picks its dominant branch instead of forking, and a
pattern-driven material mix hard-thresholds instead of dithering. **Glass is free at 1 spp** — mode `W` always
**splits the hero bundle at a dispersive vertex** (see `-herosplit`), fanning it into one
monochromatic sub-path per wavelength so each λ refracts along its own direction and lands
in its own slot. It has to: the alternative policy (terminate the secondaries, boost the
hero) is fine for a stochastic mode, but mode `W`'s wavelength lattice is a function of the
sample index alone — that is what makes it noise-free — so at `-spp 1` *every pixel* would
collapse onto the *same* wavelength and the whole glass object would come out strongly
mistinted (a Cornell SF10 ball used to render flat green: **36.7 pp** of chroma error).
Splitting brings that to **0.80 pp** at 1 spp, better than 16 stochastic passes managed
(4.20 pp) and **7.9× faster**, and costs nothing on scenes without dispersive glass.
**A `layered` clearcoat is free at 1 spp too** since v0.115.1: the coat's reflectance is applied as
a per-λ *weight* with the bundle intact (it changes neither the direction nor the wavelength, so
there is nothing to collapse), and the bundle fans out into monochromatic sub-paths only where the
reflect-or-enter decision genuinely differs across λ — a high-contrast iridescent film, or a Fresnel
coat right at the dominant-branch threshold. Before that fix every coated surface de-hero'd
unconditionally and rendered *saturated green* at 1 spp; `scenes/layered.ftsl`'s chroma error against
a converged reference fell **17×** (190 → 11 codes), and keeping all eight channels alive instead of
boosting one ×8 also made the 64-spp image ~7× closer to that reference. `-gi` is one bounce only, terminated on
the `-ambient` tail — it is not a substitute for a converged render. All of these are
tracked in `known-issues.md`.

**A light sealed inside glass renders the scene black — and mode `W` now says so.** Mode
`W` lights a surface *only* by next-event estimation, and a shadow ray is blocked by any
geometry at all, dielectrics very much included (the SDS limitation: you cannot connect
through a refracting interface). So a lamp modelled the way a real one is built — an arc
sealed in a quartz envelope, a filament inside a closed reflector — can reach no vertex
anywhere in the scene, and the whole image comes out **pure black**. Nothing is wrong with
the scene; it needs a transport that can refract back *out* of the enclosure, which is why
`scenes/gallery_settled.ftsl` and `scenes/mirror_sphere_interior.ftsl` select mode `D`.
That used to fail silently — the only trace was `auto-exposure=1`, the "no signal at all to
scale" fallback, which reads like a normal number, and under `-explore` the window simply
went black the instant the camera settled and the mode-`W` stage took over. Since v0.119.0
ftrace probes every emitter at startup (a few hundred rays, free next to any render) and
reports the fraction of its outgoing directions that a specular surface blocks, naming the
blocking mesh:

```
[mode W] WARNING: light 1 of 1 is SEALED inside dielectric geometry (mesh 'lamp_xe')
                 -- 98.2% of the directions leaving it are blocked
```

The reported number is the share of the light's emitted power that no NEE connection can
ever collect. It warns past **95 %** rather than at a literal 100 % because a real lamp
assembly has hardware *inside* the envelope — the gallery's arc probes at 98.2 %, the
missing 1.8 % being its own socket and cord, which are diffuse but light nothing except
themselves. The check runs under `-explore` too, since the viewer's `T` preview *is* mode
`W`. Across all 98 scenes in `scenes/` exactly the three lamp-enclosure scenes trip it. The
workaround it suggests, `-ambient 0.15`, gives a flat-lit preview that is perfectly good
for navigating and framing.

Where extra `-spp` *does* buy convergence (the glossy lobe, the grating's orders, the dye's
excitation band), it now does so **from the second sample onward**. Each of those lattices uses its
own prime base so that two vertices on one path aren't driven by the same sequence, and those
bases (13…73) are larger than any sane preview budget — which used to mean the sequence only
explored a `spp / base` sliver of its range and the effect arrived in a lump once `-spp` passed
the base. Since v0.114.0 the sequences are **digit-scrambled** (Faure's fix for high-dimensional
Halton), so *N* samples spread over the whole range for any *N*, while sample 0 still lands on
exactly the same canonical value as before — so every `-spp 1` image is unchanged.
When you want the truth, that's what `R`/`D`/`U` are for.

```sh
# fast look preview
ftrace -in scenes/cornell.ftsl -mode W -spp 1 -ambient 0.05 -window -keepwindow -o png/preview.png
# ... with real bounce light (occlusion + colour bleeding), still deterministic
ftrace -in scenes/cornell.ftsl -mode W -spp 1 -ambient 0.05 -gi 32 -window -keepwindow -o png/preview_gi.png
```

> **Quick preview — `-raster` (not a transport mode).** To eyeball *composition*
> and *camera motion* before committing to a full render, `-raster` skips light
> transport entirely: it tessellates the whole scene once (analytic spheres →
> UV spheres, isosurfaces/CSG → marching-tetrahedra mesh, `curve` strands → a
> round-cone mesh per segment, instanced meshes baked
> to world space) and z-buffers each camera as solid shaded triangles — roughly
> **1 fps at 1280×720**. Since 0.368.0 it lights them with the scene's **own** lights —
> their real colours and relative strengths, falling off as 1/d² — plus the scene's
> environment and a one-time light probe of the surroundings, so a metal or a mirror
> reflects something (see **Preview specular** below). There is still **no**
> transparency, refraction, shadow or caustic, and GI is an approximation from one
> probe: a dielectric shows as a solid ghost. (Opt in to **see-through clear objects** with
> `-see-through` — see below — which drops the ghost for a dim + milky-haze pass
> that still refracts nothing.) But everything that gives a surface its look **at a
> single point** *is* shown, on both the CPU and GPU preview alike:
>
> * **Image skins** — a material whose albedo is a bound texture
>   (`reflect texture:<name>`) is sampled per pixel, so a skinned
>   globe/wallpaper/torus reads with its actual image rather than a flat colour. The
>   UVs come from the surface's per-vertex coords; from the material's world
>   **triplanar** projection for an un-UV'd mesh; or, for a marched
>   isosurface/CSG, from the primitive's own `uv planar|spherical|cylindrical`
>   projection (marching cubes produces no per-vertex UVs, so without this a skinned
>   implicit would preview bare).
> * **Palette (indexed-spectral) maps** — previewed as the colours their palette
>   spectra actually reflect, not as the raw index stored in the image.
> * **Procedural `pattern` drives** — `reflect pattern:` / `reflect_map pattern:`
>   modulate the albedo, and `emit pattern:` / `emit_map pattern:` modulate the
>   **emission**, both evaluated per pixel by the same expression VM the real
>   renderer uses. So a masked emitter (a glowing grid on a dark floor) previews as
>   the grid, not as one flat glowing slab.
> * **Normal maps** — `normal_map` perturbs the shading normal through the
>   triangle's UV-derived tangent frame, so surface relief shows.
> * **`mix` / layered materials** — previewed as their dominant child (the same
>   choice the deterministic `-mode W` viewer makes) rather than the parent's colour.
> * **`mix` blend masks** — a two-child `mix` carrying a `weight_map texture:` /
>   `weight_map pattern:` is instead resolved **per pixel**, hard-thresholded at ½
>   exactly as `-mode W` does, and the winning child's *whole* payload (albedo, skin,
>   normal map, pattern drives) is swapped in. So a wear mask, decal or painted A/B
>   blend previews as the spatial pattern it is, not as one flat winner.
>
> Roughness and film-thickness maps are deliberately *not* previewed: the preview
> has no glossy lobe for them to drive. Shading sums a diffuse term from **every**
> scene light using its real position/direction (spot cones included), so multi-
> light rooms read with their true key directions. It reuses the **same camera
> projection** as the real renderer, so the pinhole's off-axis stretch (spheres
> elongating toward the frame edge) and the fisheye/panoramic lenses reproduce
> faithfully. It **emulates the same auto-exposure as the real render**: the raw
> shaded image is anchored by a 99th-percentile tone map (lit surfaces → ~0.9,
> emitters above it, rolled off by the same highlight shoulder — see **Output**) exactly
> like `filmToRgb8`, then each camera's
> **photographic exposure** (film `iso`/`shutter`/`exposure` compensation) is
> applied on top as exact stops — so an ISO 200 camera previews one stop brighter
> than ISO 100, and the composition sits at the brightness it will render at
> instead of an arbitrary fixed level. Because that p99 anchor divides out any
> uniform scale, **aperture** is (correctly) invisible in the default pipeline;
> it feeds preview brightness only where the real renderer keeps it — an
> *absolute-EV* scene (a light with `power`/`lumens`), where a wider pupil is
> genuinely brighter (∝ 1/N²) and the auto-exposure is bypassed. This holds in the
> finite-lens catch modes (A/C), where the pupil area rides in the splat weight, and
> now in the pinhole splat (**mode B**) too: when an `fstop`/`lens` is authored, an
> absolute mode-B render applies the camera-equation light-gathering term `(π/4)/N²`
> as a pure exposure factor (f/2 renders exactly four stops brighter than f/8) while
> keeping the pinhole's zero depth of field. A `camera_curve`/`camera_path` with `exposure_lock` shares
> one anchor across all its frames, so a preview flyby doesn't flicker
> frame-to-frame just as the final render won't. It honours the `-camera`
> selection and the `-window` live view, and a `camera_curve` flyby selected with
> `-camera <path>` animates through every frame in the window. On a heavy scene the live window **pops up
> immediately** — before tessellation finishes — showing a dark placeholder and a
> **`tessellating (N/M, P%)`** progress readout in the title bar (and matching
> `[raster] tessellating implicit N/M` lines on stdout) as each isosurface/CSG
> implicit is marched, so you're never left staring at a blank screen wondering
> whether it hung. Control the
> isosurface mesh fineness with `-raster-iso <n>` (default 96 cells along the
> longest axis; `0` skips implicit surfaces). Example:
> `ftrace -in scenes/gallery_settled.ftsl -raster -window -o png/preview.png`.
>
> **Fur / curve strands are previewed under a triangle budget —
> `-raster-curve-budget <n>` (default 12000000).** Every curve segment is swept into a
> round-cone mesh so a furred subject doesn't preview bald, but a groomed pelt is
> *millions* of segments: `scenes/fur_creature.ftsl` and the creature in
> `scenes/gallery_rain.ftsl` carry ~1.79 M each, and at the full 80-triangles-per-segment
> cone that would be tens of gigabytes of preview geometry. So the sweep picks the
> coarsest tube that fits the budget — 10-sided capped → 6/4/3-sided → capless →
> a flat double-sided ribbon — and only if even the cheapest one busts the budget does it
> thin whole **strands** (kept strands stay continuous, never dashed). At the default
> those two pelts land on a 3-sided capless tube, ~6 triangles/segment, which is
> visually indistinguishable from the full cone at preview resolution. When the budget
> bites, ftrace says so:
> `[raster] 1786496 curve segments over the 12000000-triangle preview budget: 3-sided
> uncapped tube, 6 tris/segment (10718976 tris)`. Raise `-raster-curve-budget` for
> rounder strands if you have the RAM (each preview triangle is ~320 B), lower it on a
> small machine. This only affects the **preview**; the ray-traced modes intersect the
> analytic strands exactly and ignore the budget entirely.
>
> **GPU-accelerated preview — `-device gpu` (or `auto`).** When ftrace is built
> with CUDA, the preview rasterizer runs on the GPU: the tessellated world
> triangles are uploaded **once** and every camera is projected, depth-resolved
> (a 64-bit `atomicMax` visibility buffer) and shaded on the device, then the
> **same** 99th-percentile auto-exposure + sRGB tone map as the CPU path runs on
> the host — so a GPU frame matches a CPU frame (only sub-pixel float-vs-double
> differences at silhouette edges) and an exposure-locked flyby still shares one
> anchor with no flicker. It pays off on **heavy** scenes: a 4.5 M-triangle
> isosurface at 1600 px rasterizes in ~0.30 s/frame on the GPU vs ~1.6 s on the
> CPU (~5×), with the one-time tessellation unchanged; tiny scenes are launch-bound
> and roughly tie. **Scope:** the GPU path covers **all camera projections**
> (rectilinear **and** fisheye/panoramic — the device applies the same angular lens
> map the real camera uses), **opaque** geometry, **and** `-see-through` clear-glass
> compositing (a device clear-accumulation pass mirrors the CPU one). Its shading has
> **full parity with the CPU preview** — image skins, palette maps, normal maps and
> procedural `pattern` drives on albedo and emission all run on-device, the last through
> the very same expression VM the GPU path tracer uses. Only a device allocation failure
> falls back to the CPU rasterizer per camera (mixed camera lists just work), so
> `-device gpu` never fails a
> preview it can't accelerate. Example:
> `ftrace -in scenes/gallery_settled.ftsl -raster -device gpu -window -o png/preview.png`.
>
> **No-tessellation GPU isosurface preview — `-raster-gpu`.** The `-device gpu`
> preview above still *tessellates* the world (marching cubes) first, then rasterizes
> the triangles — so isosurface-heavy scenes pay a growing CPU tessellation cost every
> frame. `-raster-gpu` skips tessellation entirely: it casts **one primary ray per
> pixel** on the device and finds the nearest surface with the shared `closestHit`,
> which **sphere-traces implicit isosurfaces directly** (no mesh). It shades with the
> same preview model's diffuse half (per-material albedo — or a sampled **image/procedural
> skin**, at the hit UV or by world triplanar; a pattern- or texture-driven `mix` shows its
> child dominant at the hit and a `reflect pattern:` scales it, as in `-raster`; no normal
> map or glossy lobe — lit by the scene's calibrated lights, the
> surroundings' ambient and a faint headlight fill) and runs the **same** shared
> auto-exposure + sRGB tone map on the
> host, so the image matches `-raster` (surfaces are actually *cleaner* — no marching-
> cubes faceting) and an exposure-locked flyby still shares one anchor. It falls back
> to the CPU rasterizer automatically when the GPU can't handle the config (no CUDA
> device, `-see-through`/`-glass-clarity`, or a physical mesh-lens camera). Ideal for
> morphing-isosurface video (the `gyroid_nd` loom example routes frames through it with
> `--raster-gpu`). Example:
> `ftrace -in scenes/implicit.ftsl -raster-gpu -window -o png/preview.png`.
>
> **See-through clear objects — `-see-through`.** By default a clear material
> (dielectric / thin-film / filter / diffuse-transmit) previews as a solid pale
> ghost. Pass **`-see-through`** (aliases `-seethrough`, `-glass`) to instead render
> those surfaces as actually transparent — *without* refraction. Each clear surface
> between the camera and the opaque background **dims** what's behind it by a
> per-surface transmittance and adds a little **milky haze**, and both effects
> **accumulate with the number of clear surfaces crossed** (a closed glass ball =
> two crossings, front + back), so thicker/stacked glass reads progressively darker
> and hazier. A grazing-angle (Fresnel-like) term thickens the haze at silhouettes
> so glass edges still read. It's **order-independent** (the transmittance is a
> commutative sum), so overlapping transparent objects need no depth sort and
> the pass stays nearly free. Tune the absorption with
> **`-glass-clarity <0..1>`** (default `0.85`; higher = clearer/less dimming, and
> passing it implies `-see-through`).
>
> **Absorption follows Beer–Lambert over the PATH LENGTH through the glass, not once per
> crossed surface** (since 0.236.0). Each clear fragment contributes its depth with a sign
> — negative entering, positive leaving — so the signed sum over a closed surface is
> exactly the distance the ray spends inside it. That sum commutes just like the product it
> replaced, so it still needs no sorting. `-glass-clarity` is now read as the transmittance
> of one *reference length* (5 % of the geometry's half-diagonal, so it is scale-free), and
> a slab that thick looks exactly as one crossing used to.
>
> The point is that the result no longer depends on **how finely the glass is tessellated**.
> Two panes and one finely-diced pane are now the same picture; before, every extra triangle
> along the ray cost another full application of the transmittance. That was not a corner
> case — an `-nd extrude` on a closed mesh used to add a wall over every interior edge and
> drive the preview to a flat silhouette (see *N-dimensional rotation*).
>
> Single-sided glass — a `filter` gel, a one-quad window — has a front and no back, so there
> is no enclosed path to integrate. Those pixels fall back to the old per-crossing
> behaviour, ramped in over a thin sliver of the reference length rather than switched, so a
> grazing edge cannot flip between the two models. The front/back decision is taken from the
> **geometric** normal (the winding), never the shading normal, which may be flipped,
> creased or normal-mapped. This is a *look* preview only — there's still
> no bending or reflection. Example:
> `ftrace -in scenes/cornell.ftsl -raster -see-through -window -o png/preview.png`.
>
> **Both of these are live toggles in the viewer.** The interactive viewer's control
> strip carries a **See-through** button (the flag above) and a **Color** button, so a
> preview can be flipped between them without relaunching. `-see-through` and **`-flat`**
> (alias `-no-color`) set their starting state.
>
> **Neutral shading — `-flat`.** With **Color** off every surface is re-shaded as one
> neutral clay: no albedo, image skin, triplanar projection, pattern drive or normal map,
> per-vertex colour, or glass tint, and both children of a per-hit `mix` collapse to the
> same thing. (The glass tint matters more than it sounds: a clear surface never reaches
> the shade pass — see-through hands it to the clear-accumulation pass, which reads only
> that tint — so on an all-glass model it is the *only* thing the toggle can change.) What is left is **form
> and lighting alone**, which is what you want when the question is "what shape is this?"
> rather than "what does it look like?" — most of all under an [N-D warp](#n-dimensional-rotation--nd),
> where the shape *is* the question and a bright texture only hides it. It is applied to
> the baked preview geometry rather than as a flag in the shade pass, so the CPU and GPU
> rasterizers behave identically; the cost is that toggling it re-tessellates (and
> re-uploads, on the GPU path) rather than merely re-rendering.
> **Glass takes its colour from the material.** Each clear surface transmits its own RGB
> transmittance rather than one global scalar, so a red filter tints what is behind it red
> and a dense one darkens it more than a clear window does. Where that number comes from
> depends on what the material states:
>
> * **`filter` / `translucent`** carry `transmit`, a *dimensionless* T(λ) in [0,1] — a
>   transmittance already, so both its hue **and** its magnitude are used as-is.
> * **`dielectric` / `thinfilm`** colour their interior with `absorb`, a Beer-Lambert
>   coefficient per unit **length**. Turning that into a transmittance needs a thickness,
>   and an order-independent rasterizer never pairs a front face with the back face it
>   belongs to — so only the **hue** is taken and `-glass-clarity` goes on setting how much
>   each crossing dims. Glass with no absorption is exactly colourless.
>
> The **milk haze takes the glass's colour** too — it is light scattered inside the
> crossed surfaces, so it reaches the eye through the same tint the background does, and an
> untinted haze is white light arriving from nowhere. It is tinted by the *hue* of the
> accumulated transmittance rather than its magnitude, so dark glass keeps its frost
> instead of losing it to the same absorption twice; colourless glass is unaffected
> exactly (equal channels make the hue white by construction).
>
> **`-glass-haze <0..1>`** caps how much of a pixel the frost may take, however many clear
> surfaces the sight line crossed. The per-surface term is a product, so a sight line
> through a dozen faceted gems drives it to 1 and the cluster whites out whatever colour
> the glass is; capping it trades the frosted look for legibility. Default `1` = uncapped
> (the accumulated product, unchanged). `0.3` reads a dense pile of coloured glass well;
> `0` removes the haze entirely. It is deliberately **not** a new default: a genuinely
> six-deep stack of coloured glass really is muddy, so this is a legibility choice you make,
> not a correction being applied for you.
>
> `-glass-clarity` remains the master dial — now the transmittance of one reference
> length rather than of one crossing — so one control still sets overall transparency. The exponential is taken in wavelength space and converted
> afterwards (not the other way round), and the conversion is white-balanced against a flat
> spectrum — without that, an equal-energy stimulus lands at linear sRGB ≈ (1.198, 0.950,
> 0.908) and a perfectly colourless window would preview with a warm cast. The milk haze is
> deliberately **not** tinted: it is frosting, not glass colour.
> `scenes/_glass_tint.ftsl` is the worked example (clear / red / blue dielectrics beside a
> green gel).
>
> Because rasterizing is nearly free, a preview whose size you haven't pinned with
> `-r` is **upscaled so its long edge is at least 1440 px** (aspect preserved) —
> a scene that authored a small `film { res 256 256 }` still previews big and
> readable instead of a postage stamp; already-large cameras are left as-is, and a
> real light-transport render always keeps its authored resolution.
>
> **Interactive camera (raster + live window).** When a **single** camera is
> rasterized into a `-window` (a still preview, including the double-click default —
> a `camera_curve` flyby instead animates through its frames), the window becomes an
> interactive **fly-camera**: move the mouse over the window to look around, then fly
> around and read off the numbers to author a `.ftsl` camera. There is a single unified view
> — you always **travel where you look** (or the exact opposite when reversing), so
> there is no separate "aim the target" mode and no crosshair. The world up is fixed,
> so there is no roll. (To drop straight into this viewer **seeded at the first frame
> of a multi-frame flyby** — instead of animating through every frame — add
> `-explore` / `-fly` to `-camera <path>`; the flyby's frames become a **camera-path timeline** you can
> scrub, play and lock onto from the control panel below the image. See the flags table.)
>
> | input | does |
> |---|---|
> | **move the mouse over the window** | **steer** (joystick/rate look) — the cursor's offset from the window centre sets a **turn rate**: rest it near the centre (a neutral dead zone) and the view holds still so you can look at the scene; push it toward an edge and the view keeps turning that way (left/right = yaw, up/down = pitch, clamped just shy of straight up/down) for as long as you hold it there, so you can look a full circle. Where you look is where you fly. The pointer stays **visible** and free; steering only happens while the cursor is inside the window and stops the moment it leaves. |
> | **`Space`** or **`+`** (held) | **fly forward** continuously along the view direction — one fixed **step per rendered frame** (see note below) |
> | **`Shift`** or **`-`** (held) | **fly backward** — the exact opposite of where you're looking |
> | **mouse wheel** | **dolly** forward (up) / back (down) — a discrete, fully-rendered move per notch (can't overshoot into geometry). Each notch travels several fly-steps, so it's a quick reposition; the held-key travel is the fine cruise. The step **auto-scales to the distance ahead** (see note below), so a notch is about a sixth of the way to whatever is under the crosshair — roughly six clicks to arrive, from across a hall or from arm's length |
> | **`Ctrl` + mouse wheel** | **bias** the automatic step: up = bigger, down = smaller (×1.15 per notch, clamped to ×0.02 … ×50). It multiplies the auto-scaled step rather than replacing it, and the multiplier persists; the current bias and the resulting distance are printed to the console |
> | `C` | cycle **wall collision**: `slide` → `stop` → `noclip` (see note below) |
> | `0` (or `Home`) | reset to the authored camera |
> | `P` | print a paste-ready `camera "cam" { eye … look_at … up … fov_y … }` block |
> | **resize the window** | change the preview resolution: the raster renders at the window's **actual pixel dimensions**, so the picture **fills the window (no letterbox bars)** and **shrinking it renders fewer pixels (faster on a heavy scene) while growing it renders more (crisper)**, up to as many pixels as the authored film has, times the display scale squared. On a 150 % display the window's pixels are screen pixels, so it renders up to 2.25× the film's pixels and shows each one on one screen pixel — the old cap at the window's old apparent size, now at full resolution (since 0.367.0; the cap was the film's longest edge, which at the window's opening size, widened by the control strip, made it stretch the render by 7 %). The horizontal field of view widens/narrows with the window (like a game viewport — `fov_y` stays fixed, pixels stay square), so a wider window simply reveals more to the sides |
>
> **Motion is feedback-locked, not wall-clock-based.** Each held-key frame (and each
> wheel notch) moves the eye one `step`, and *one frame is rendered per
> move* — so travel rate automatically scales with render speed: a heavy scene dollies
> in a careful crawl, a light one moves briskly, and because every position you pass
> through is actually drawn you can **never skip through a wall into the void between two
> frames you didn't see**.
>
> **The step auto-scales to what you're looking at.** Before each move the viewer casts one
> ray along the view direction and takes **2 % of the distance to the first surface** as the
> step (clamped to a sane band relative to the scene radius); a wheel notch is several steps,
> so it covers roughly a sixth of the gap to whatever is under the crosshair. That makes the
> control behave the same when you're crossing a hall and when you're closing in on a small
> object on a plinth — always about six clicks to arrive — instead of being tied to the size
> of the scene's bounding box. *Why it isn't a fixed fraction of the scene radius:* the radius
> is half the diagonal of **all** geometry, so a small subject standing on a large floor (or
> inside a big backdrop) inherits the floor's scale and every notch overshoots the subject
> entirely. Use `Ctrl`+wheel to bias the automatic step up or down if you want coarser or
> finer travel than the default.
>
> **Wall collision keeps the camera out of solid geometry** (on by default). Each move is
> cast against the scene (the engine's own BVH), so you can't fly through a wall. `C`
> cycles the response: **`slide`** (the default) stops at the wall but lets the leftover
> motion slide along it, so holding forward against a wall carries you around a corner
> into open space; **`stop`** halts dead at the wall (no sideways drift); **`noclip`**
> turns collision off entirely, to place a camera *outside* the room or *inside* glass.
> Start with collision off via **`-noclip`** (`showcase_flyby.py --noclip`).
>
> **Control panel (below the image).** The live window reserves a strip under the
> preview for on-screen controls, so you don't have to remember key bindings. Two
> buttons are always present: **Clip** (cycles the same `slide` → `stop` → `noclip`
> collision modes as `C`, showing the current mode) and **Reset** (a dependable escape:
> **releases any path-lock and returns to the authored camera in free flight**, so
> mouse-look always works again afterwards — handy if you accidentally locked onto the
> path by clicking the timeline).
> When you entered via `-explore` / `-fly` on a **multi-frame flyby**, the panel also
> gains the flyby's **camera-path timeline** and its controls (the window is held wide
> enough for all of them — since 0.367.1; before, the cams/s box and the speed switch were
> cut off until you widened it — and grows if you author a path in a window already open):
>
> | control | does |
> |---|---|
> | **timeline slider** | **scrub / jump** to any camera on the path — dragging or clicking snaps the view to that frame's exact eye, orientation, up and fov, and **locks onto the path** (pausing playback) |
> | **Play / Pause** | auto-advance along the path (engages path-lock); it **stops at the end** of the timeline |
> | **Path** (toggle) | **lock to / release** the path: while locked, forward/back travel along the timeline and the view uses each frame's authored orientation/up/fov (mouse-look and free translation are suspended); release to fly freely again from wherever you are |
> | **cams/upd** | **stride** traversal speed: cameras advanced per **rendered frame** (feedback-locked, like the fly motion) |
> | **cams/s** | **rate** traversal speed: cameras per **wall-clock second** (may skip frames on a slow render to keep real-time pace); defaults to the scene's authored fps |
> | **per upd / per sec** switch | choose which of the two speeds above is in effect (they're mutually exclusive) |
>
> While locked to the path, `Space`/`+` and `Shift`/`-` move **forward/backward along
> the timeline** (instead of through free space) at the selected speed, the mouse wheel
> **nudges one camera per notch**, and the slider tracks your position live. Toggle
> **Path** off (or press Reset) to return to free flight.
>
> **Camera-curve editor (author a flyby by flying it).** An always-present editor row
> lets you build a real [`camera_curve`](#camera-animation-camera_path-camera_orbit) right in the
> viewer — fly the shot you want, then Save it. It works from a lone camera or on top of
> an existing flyby:
>
> | control | does |
> |---|---|
> | **Rec** | start/stop **recording** your free flight; while armed it samples the pose as you move, then (on Stop) turns those samples into control points — either every sample (**raw**) or a tolerance-simplified subset |
> | **+Pt** | append the **current pose** (eye + look direction + up + fov) as a control point |
> | **Ins** | **insert** a control point at the current scrub position (splits that segment) |
> | **Del** | delete the **selected** control point — the one highlighted red in the overlay (see below) |
> | **Save** | write the authored `camera_curve { … }` block to a file next to the scene (`<scene>_curve.ftsl`, non-clobbering) **and echo it to stdout** to paste into a scene |
> | **raw** (checkbox) | keep **every** recorded sample instead of simplifying |
> | **tol** | recording **simplify tolerance** in world units (Ramer–Douglas–Peucker on the eye path; `0` = keep raw) |
>
> As you author, a **live spline overlay** is drawn on the preview: the control points as
> yellow markers — with the **selected** one highlighted **red** (the Del target) — and the
> interpolated path as a green polyline, sampled with the **same centripetal Catmull-Rom**
> math the renderer uses for `camera_curve`, so the preview is WYSIWYG. **Selecting a point:**
> when you're locked to the path, the selection follows the timeline — the control point
> nearest the current scrub position — so you just **scrub to a point to select it** (then
> Del removes it); in free flight the selection is the point nearest the eye. The saved block
> records each control point as a `point` plus a `look curve` (a second spline of `look_point`
> targets, each placed one mean control-point spacing ahead along the view ray so the aim
> spline stays smooth) so the camera's orientation is authored too, and carries the current
> `up`, `fov_y`, render `mode`, `frames`, and scene `fps`.
>
> **Painting speed and orientation (Paint mode).** Two more controls sit at the right end
> of the timeline row: a **Paint** toggle and a **Flat** button, with a live speed readout.
> With **Paint** on and the view locked to the path, *fly the timeline* (Play or the
> throttle keys) while:
>
> - **rolling the mouse wheel** to paint the **local traversal speed** at the current point
>   — an *additive brush* (wheel up = faster there, down = slower), clamped, so you can
>   play a pass, speed up the boring stretches and slow down the money shot, then play
>   again to refine. Speed is the inverse of camera density, so it's exported as a
>   `density_at` track and **both** the live playback pace **and** the rendered flyby's
>   frame spacing follow it. The readout shows the multiplier (e.g. `1.35x`); **Flat**
>   resets the whole speed track to a uniform pace.
> - **moving the mouse** to **steer the orientation** at the current point — the nearest
>   control points' look directions bend toward where you aim, reshaping the `look curve`
>   live (WYSIWYG in the overlay and in the saved block).
>
> With Paint **off**, the wheel nudges one camera per notch and mouse-look is suspended
> (the normal path-lock behaviour).
>
> **Editing an existing curve in place (round-trip).** When you open a scene that already
> contains a `camera_curve` with `-explore` / `-fly`, the editor **seeds itself from that
> curve's control points** — each `point` becomes an editor control point (with its look
> direction taken from the curve's `look curve` / `look_at` / tangent, and its local speed
> from the `density` track). The control-point markers appear in the overlay immediately,
> so you can Del/Ins/steer/re-paint speed and Save a revised curve rather than starting
> from an empty editor. The loaded flyby still plays at full fidelity until you make the
> first edit. When a scene defines **several** `camera_curve`s, the editor seeds from the
> one you're actually flying (chosen with `-camera <name>`), not blindly the first.
>
> **Editing a loom animation drive (`-anim <file.json>`).** The same editor can reshape a
> loom **`CurveDrive`** — an N-dimensional curve whose dimensions ("channels") drive
> arbitrary *scene variables*, not just the camera. Pass `-anim <sidecar.json>` (it implies
> `-explore`) and the editor's control points become the drive's points: channels 0–2 are
> the point you see and move in 3-D (for a camera drive that *is* the eye position), while
> channels 3 and up are values no viewport can show, so they ride along with each point.
> **Save** then writes the reshaped curve back to the sidecar — atomically, keeping the
> drive's name, mode, dimension count and every **channel → scene-variable binding**
> exactly as they were, so an editing pass never drops associations loom authored. Pointing
> `-anim` at a file that doesn't exist yet is how you *start* a drive: whatever control
> points the scene seeded become a new 3-channel drive that the first Save creates. The
> sidecar is plain, human-diffable JSON that loom reads and writes with `loom.anim`
> (`python -m loom.anim <scene.py> --config <sidecar.json>`), so either side can author it.
>
> **Watching the drive actually drive the scene (`-anim … -loom <scene.py>`).** Add `-loom
> <scene.py>` and the editor stops previewing just a camera path: it starts a live loom
> session on that scene and, every time you scrub, asks loom for the scene **as of that
> point on the curve**. The bound scene variables move in the viewport — a radius breathes,
> a light dims, a material shifts — even if the camera never budges. ftrace deliberately
> does *not* sample the curve itself; it sends loom the control points and asks by
> parameter, so what you see while editing is what loom will render for the video. Scrubbing
> fast is safe: only the newest position is kept (stale ones are dropped, never queued),
> while edits to the points/bindings/channel count are queued losslessly ahead of it.
>
> With the live session up, the panel grows a **loom bind row**:
>
> | Control | What it does |
> |---|---|
> | `ch N` | Which drive channel you're inspecting or editing. |
> | slot list | The scene variables loom reports as bindable (`loom.anim`'s `slots`). Pick-only — no typing — plus `(none)`. |
> | **Bind** | Binds the chosen channel to the chosen slot (or to nothing, with `(none)`). |
> | **Unbind** | Drops the chosen channel's binding. |
> | `chans:` | The drive's channel count. Growing it widens every control point; shrinking it drops the bindings on the channels that no longer exist — the same thing loom does — rather than leaving a stale association behind. |
> | status | What the current channel does *right now*, plus link health: `ch 0 → ball_r  \|  live — 4 baked, 2 ms`. |
>
> Every edit takes effect immediately in the preview, and **Save** writes the channel count
> and the bindings back to the sidecar along with the points.
>
> **Reviewing a rendered flyby (`-review <base>`).** Once a flyby has actually been
> *rendered* to a directory of images, `ftrace -review <base>` plays that sequence back
> on the same live window + timeline — so you can watch the real rendered result (not the
> raster preview), scrub/Play it, and **re-time** it. `<base>` is a filename stem with an
> optional path; frames are the files named `<base><digits>.<ext>` (ftrace appends a
> zero-padded index), so `-review png/swoop/swoop` matches `swoop000.png`, `swoop001.png`,
> … (numeric-sorted). It reads `.png` / `.jpg` / `.bmp` / `.tga` and ftrace's own `.ppm`
> output. No scene is loaded — it's a pure playback utility. With **Paint** on, the wheel
> paints local speed exactly as in the editor (an additive brush, fast regions skimmed,
> slow regions dwelt on); **Flat** resets it. **Save** writes a re-paced copy of the
> sequence into `<dir>/retimed/` (each output frame is the source frame chosen by the
> painted speed profile) and prints an `ffmpeg` line to assemble it into a video. Close
> the window to finish.
>
> The controls are deliberately **keyboard-layout-independent** (`Space`/`Shift` and
> the `+`/`-` keys land in the same place on QWERTY, Dvorak, Colemak, etc.) — there
> are no letter-key bindings to relearn. The mouse pointer stays visible the whole
> time — nothing captures or hides the cursor. Steering is **rate-based**: the cursor
> acts like a joystick whose distance from the window centre sets how fast the view
> turns (centre = a dead zone that holds still so you can see the scene; toward an edge
> = keep turning that way), and moving the pointer off the window (to the title bar,
> another app, etc.) stops the turn entirely. The turn rate is **wall-clock-based**
> (radians per second, integrated by the frame time), so steering feels the same
> whether a scene raster-previews at 20 fps or 300 — a light model won't spin off-screen
> at the slightest cursor offset. (Free *translation* stays feedback-locked per frame so
> you can't fly through geometry between two frames you never saw.) The window title
> shows the live `eye(…) dir(…)` as you move. Frames re-rasterize at
> the live window's resolution — drag a corner to make the preview smaller (and
> snappier) or larger (and sharper); the aspect ratio and the readout are
> resolution-independent, so this only trades preview sharpness for speed while you
> navigate. Close the window to finish.
>
> **Double-click / bare invocation.** Running ftrace with just a scene file and
> nothing else — `ftrace scene.ftsl` (a positional path ending in `.ftsl`,
> `.scene`, or `.fts`, as produced by a file association or drag-and-drop) —
> defaults to exactly this quick preview: it turns on `-raster`, `-window`, **and**
> `-keepwindow` automatically and shows the room in a live window that **stays open
> after the raster finishes** (so a double-click preview doesn't flash-and-vanish —
> close the window yourself to exit), writing the preview PNG to a temp file (no
> stray output in the working directory). Passing any real-render
> control (`-mode`, `-n`, `-time`, `-noise`, `-forever`, `-device`, `-camera`,
> `-view`, an explicit `-o`/`-r`, etc.) opts out of the auto-preview and renders
> normally; `-in <path>` is likewise always an explicit render, never a preview.
>
> **A scene with no light or no camera still previews (0.369.0).** A file written to be
> `include`d — a groom, a prop — usually has neither; the scene that includes it supplies
> them. The preview (the bare invocation, or `-raster` / `-explore` / `-raster-gpu`) lights a
> scene that has no light with the mesh quick-view's photo studio (`light env { kind studio }`)
> and frames a scene that has no camera the way it frames a bare mesh, printing a `[viewer]`
> line for each; `-view` still wins. A light-transport render of the same file still refuses
> it — it could only render black — with `scene has no light`, which now names the preview as
> the way to look at such a file; so does `-parseonly`, which is there to make every
> diagnostic fire.
>
> **A bare *mesh* (`ftrace model.glb`) does the same thing, but yields less
> readily.** The mesh quick-viewer is *fundamentally* a preview — there is no
> authored scene to render "properly" — so presentation flags do **not** opt it
> out: `ftrace model.glb -window -o look.png -r 900` is still a raster preview.
> Only a genuine light-transport request does (`-mode`, `-n`, `-time`, `-noise`,
> `-forever`, `-preview`, `-spp`, `-device`, `-savemap`, `-loadmap`,
> `-wavefront`).
>
> When that happens ftrace **says so**, because the opt-out is otherwise silent and
> surprising — it has just announced `[viewer] quick-view scene for mesh …` and then
> shows nothing:
>
> ```
> [viewer] -n asks for a real render, so the quick preview window is off;
>          add -window-min -keepwindow to watch it converge
> ```
>
> The named flag is the one that actually triggered it, and the suggested flags work
> on the real-render path exactly as they do anywhere else. Such a render also names
> its output after the **input** (`compote_with_gems.ppm`) rather than falling back to
> `cornell.ppm`, the built-in Cornell box's default — a run with no Cornell box in it
> should not leave a file named after one.

### Per-object render modes (`mode D` / `mode J`)

Since 0.386.0 a scene can render **part of a frame in mode J and the rest in mode D**. Put
`mode J` (or `mode D`) on an object, a `group`, a `fur` block, a `material` or a `medium`, and the
camera's own mode covers everything untagged (syntax in FTSL.md §16.1):

```
material "glass" { type dielectric  ior glass:crystal  mode J }   # every glass object
sphere { center 0.5 0.32 0.4  radius 0.25  material glass }        # ...including this one
medium { sigma_t 0.35  albedo 0.99  mode J }                       # and the rain
```

Where tags disagree, the more specific one wins: an object's own tag over its group's, and either
over the tag in its material's block, which is only the default for every object using that
material (since 0.391.3; before, the material's tag silently won).

**Why only D and J.** They are one renderer: mode J is mode D plus its two merge kinds (photon
beams in media, surface photons). So a frame can switch between them path by path, and it stays a
single unbiased image with no seam to blend. Every other mode is a different algorithm over the
whole frame, ignores the tags, and prints that it does.

**What a tag catches.** A camera path takes mode J if anything along its leading run of mirror
and glass bounces is tagged J, up to and including the first surface or medium point that is
neither. So `mode J` on a glass object routes J for everything seen *through* it, including a
caustic on the stand behind it, which is a specular–diffuse–specular path that mode D's
connections cannot sample well. The same object's reflections route J too. Surfaces seen
directly stay in mode D. A camera in mode D with anything tagged J runs on mode J's renderer: it
builds J's light side as usual, but merges only on J-routed paths, and the D-routed rest of the
frame costs close to what mode D costs. The run says so, once per scene:

```
[mode] per-object modes: camera mode D; 16 material(s) and 0 medium(s) in mode J. Rendering on mode J's renderer, merging only on paths routed J.
```

**Correctness.** With every object tagged D the render equals mode D bit for bit, and with every
object tagged J it equals mode J bit for bit, on both backends. A mixed frame is checked against
both statistically (known-issues.md, PER-OBJECT-MODES).

**Separate sample counts per mode** (`render { mode_spp D=<x> J=<y> }`, or `-mode-spp D=<x>,J=<y>`
on the command line, which wins). `-spp` and the progress line count base samples, and a path
routed to a mode with multiplier m draws m samples per base sample on average, each weighted 1/m.
So the image is unchanged in expectation, and a sample that skips a mode skips that mode's work.
Spend samples where the noise is: `J=0.5` when mode J's region is already quiet, `J=2` when it is
the noisiest part of the frame. With both at 1 the render is bit-identical to one without the
key, and the run prints the multipliers when they are not.

**Limits.**
- A surface light (`light area`, sphere, tube or mesh, or any emissive object) takes a tag (since
  0.441.0); a spot, collimated, sun or sky (`env`) light has none to take.
- A `mesh_instance` takes a tag on its own placement, with or without a `material` override (since
  0.441.0).
- On the **CPU**, mode J with beams does not use the hero-wavelength bundle where mode D would,
  so the D-routed part of a mixed CPU render carries a little more colour noise than a pure
  mode-D one. The GPU gates the bundle off in any scene with a medium in both modes, so it is
  unaffected.

`scenes/gallery_rain.ftsl` uses it. Its transparent pieces (`glass`, `flint`, the compote's
`cp_*`) and both media are `mode J`, and the still's camera is mode D. That runs at 1.47 s/spp
against mode D's 0.67 and mode J's 1.6 (1280x720, RTX 4090, 0.386.1). For it, the media converge
2.7× faster per sample: noise × √spp 1.2 against 3.2 with the media in D. The caustics seen
through the glass are kept. The surfaces and the glass then set the time to a clean frame. With
the media left in D the frame ran at 0.91 s/spp and reached a 2 % median in ~10.5 h against ~15 h,
because most of mode J's beam work is on the camera's first segment through the rain. Tag them
where the media are what you are waiting for. The scene's header has the full table. `-no-modes`
ignores the tags, for an A/B against a plain render in the camera's mode.

### Caustics seen through glass — which modes can render them

A caustic seen *through* glass, such as sunlight focused by a prism onto a table and viewed
through the prism, follows the path light → glass → diffuse → glass → camera. With a sun or a spot
light (both have no surface the camera can hit), most estimators have no way to build that path.
Measured on a glass ball over a floor, sunlit, against mode `R` (`scraps/sds/`):

| mode | caustic seen through glass | how |
|---|---|---|
| `J`, `U` | yes | merging: photons that arrived through glass, MIS-weighted (`J` since 0.387.0) |
| `M`, `S` | yes | the camera ray passes through the glass and gathers photons at the diffuse surface |
| `R`, `P`, `C` | yes, but slowly | exact, but only when a path happens to hit the sun's 0.53° disc (`R`, `P`) or the lens aperture (`C`) after the glass |
| `B` | spheres and mirrors only | an analytic connection through a smooth glass **sphere** or a perfect mirror ([Analytic specular connections](#analytic-specular-connections--what-mode-b-can-image-directly)) |
| `D`, `A` | no | no strategy builds the path; tag the glass `mode J` (see above) and those paths get mode `J`'s merges |
| `W` | no | the deterministic preview has no caustics |

Modes `D`, `J` and `U` also aim part of the sun's light paths at the scene's glass (`-sunaim`,
default 0.25), so these caustics, and caustics seen directly, converge far faster. Mode `M` aims its
own extra caustic pass (`-causticn`).

### Speed / accuracy / ability tradeoffs

At a glance (the prose bullets below expand every row). The first row is the
`-raster` **preview** — not a light-transport mode, but included so you can weigh
"quick look" against a real render; everything below it is an unbiased estimator
that converges to the same physical image.

| Mode | Best for | Speed | Specular-first | Depth of field | Caustics | GPU | Main limitation |
|---|---|---|---|---|---|---|---|
| **`-raster`** *(preview)* | Composition & camera-motion preview | Instant | — *(flat ghost/tint)* | ✗ | ✗ | ✓ *(`-device gpu`; else threaded CPU)* | **No light transport at all** — no shadows, reflection, refraction or GI (`-see-through` fakes clear glass) |
| `B` *(default)* | Diffuse & caustic-heavy scenes | **Fastest** | ~ *(mirrors + glass spheres)* | ✗ *(✓ through a physical lens)* | ✓ | ✓ | Other specular-first pixels (mesh glass, rough specular, mirror-in-mirror) still black; no depth of field |
| `A` | Efficient depth of field / bokeh | Fast | ✗ | ✓ *(thin or physical lens)* | ✓ | ✓ | Thin lens rectilinear only; specular-first still black (the analytic connections are pinhole-only) |
| `C` | Ground-truth DoF oracle | Slow | ✗ | ✓ *(thin or physical lens)* | ✓ | ✓ | Catch-starved → far noisier than `A` for the same budget |
| `R` | Quiet reference; any first hit; **fluorescence** | Medium | ✓ | ✓ *(physical lens)* | ✗ *(noisy)* | ✓ | Noisy on caustics |
| `W` *(preview)* | **Noise-free look preview** — materials, shadows, reflections, at `-spp 1`; also the interactive viewer's lit preview (`-explore`, `T`) | ~300× `R` | ✓ | ✓ | ✗ | ✗ | Biased: GI is a flat `-ambient` fill or a one-bounce `-gi` gather, rough glossy needs `-spp` to resolve its lobe; fully on the GPU |
| `V` | Correctness check (`B` vs `R` residual) | ~2× *(runs both)* | ✓ *(via `R`)* | ✓ *(via `R`)* | ~ | forward pass | Diagnostic, not a production renderer |
| `P` | Mixed diffuse + mirrors/coatings | Medium | ✓ | ✓ *(routes to `D` w/ lens)* | ✓ | ✓ | Costs more than `B`; possible seam between layers |
| `D` | Specular-first + diffuse caustics + **participating media** in one pass | Slow / sample | ✓ | ✓ *(physical lens)* | ✓ | ✓ | Highest per-sample cost; no fluorescence / env / collimated lights |
| `M` | Many cameras sharing one lighting solution (flythroughs); reusable/persistable map | Fast per frame *(after one shared pass)* | ✓ *(walks to diffuse)* | — | ✓ | ✓ *(direct query)* | Direct query blurs contact shadows (use `-pmfg`); media need `-beams` (full multiple scattering since 0.199.0) |
| `S` | **Caustics / SDS**; progressive, bounded memory | Slow *(many passes)* | ✓ | ✓ | ✓✓ | ✓ *(resident session; pinhole only)* | Many passes to converge |
| `U` | Robust "have it all" (diffuse GI + caustics), no per-scene mode picking | Heaviest / pass | ✓ | ✓ | ✓ | ✓ *(resident session; pinhole only, no media)* | Heaviest per-pass cost |
| `J` | **Thick / deep participating media** — `D`'s paths plus `M`'s beams under one MIS weight | `D` + one shared beam pass | ✓ | ✓ *(physical lens)* | ✓ | ✓ *(camera pass on the GPU with the wavefront beam gather; both merge kinds, `-jsurf` included, since 0.263.0)* | Inherits `D`'s scope (no fluorescence / env / collimated); the beam pass is a fixed up-front cost |

- **`B` — pinhole splat (default, fastest).** Every photon that hits a
  camera-visible surface splats to the pinhole, so essentially no photons are
  wasted — **orders of magnitude faster** than physically catching photons through
  an aperture. GPU-accelerated. *Cost:* a pinhole has no depth of field, and a
  specular surface has no ordinary connection to it (a delta reflection/refraction has
  ~zero probability of aiming at a point), so **specular-first pixels are black unless
  the connection can be solved in closed form**. Two families now are — see
  **[Analytic specular connections](#analytic-specular-connections-what-mode-b-can-image-directly)**
  below: a **smooth mirror** (flat panel or sphere, including `halfmirror` and
  roughness-0 `glossy`) and a **smooth dielectric sphere**. A **rough** reflector —
  `glossy` with `roughness` above 0, a metal preset, a rough `thinfilm` / `multilayer`
  (below) — is no delta, so it is splatted like a diffuse vertex, through its own lobe
  (since 0.401.0; before that it was black here too). Everything else specular — a glass
  *mesh*, frosted glass, a mirror seen inside another mirror — still renders black; use
  `P`, `D`, or `R` for those. A `filter` gel and a `halfmirror` pass what they pass unbent, so
  since 0.451.3 a splat sees through them, taking the gel's transmittance or the mirror's
  1 − reflectance at each wavelength (before, the wall behind a gel rendered black, and what a
  half mirror lets through was missing). Each one crossed is a vertex of the path, so it counts
  against `-max-bounce` as it does in mode R. The sky, sun and glows seen directly behind one show
  through it too, and through a fog (since 0.451.5; before, black behind a gel and undimmed by a
  fog). A `mix` or `layered` surface with a gel or half-mirror child passes its share (since
  0.451.8), and the analytic connections through a glass sphere or off a mirror see through them
  too (since 0.451.10). Best default
  for diffuse and caustic-heavy scenes. In an *absolute-EV* scene an authored
  `fstop`/`lens` still sets exposure here — the pinhole has no depth of field, but it
  applies the camera-equation light-gathering term `(π/4)/N²`, so f/2 is exactly four
  stops brighter than f/8, matching a real sensor (and A/C, once their gain is fixed).
- **`A` — finite-lens camera (efficient depth of field).** A physical finite
  aperture + thin lens + film, but imaged by **next-event splatting** each photon to
  the lens pupil (like `B`'s splat, through a real aperture instead of a pinhole).
  This gives **true thin-lens depth of field and bokeh** at a fraction of `C`'s cost,
  because photons don't have to physically hit the aperture. `B` is the `aperture→0`
  pinhole limit of this camera; rectilinear only (a fisheye needs a wide-angle element
  the single thin lens can't form). Use when you want DoF without `C`'s noise. With a
  **physical `lens { }`** the splat goes through the real glass instead: each vertex is
  connected to a sampled point of the lens's front element and the ray is traced through
  every element onto the sensor, so the image carries that objective's distortion,
  vignetting, aberrations and colour fringing, on the same absolute scale as mode `R`
  through the same lens. Under a physical lens `A` and `B` are **one and the same
  estimator**: the glass takes the place of both the thin lens and the pinhole (its
  aperture is part of the prescription), so the two modes give identical images from the
  same seed. Render one of them, not both.
- **`C` — finite-aperture catch (brute-force DoF oracle, slow).** Photons must
  physically pass through the aperture to be counted, giving true thin-lens depth of
  field and bokeh — but it is **catch-starved** (most photons miss the aperture), so
  it is **much noisier / slower** than `A`/`B` for the same photon budget. Mainly the
  ground-truth `A` is validated against; use directly only when you want the
  unapproximated forward-catch. With a physical lens a photon counts when it enters the
  front element and comes out on the sensor; each wavelength of a hero bundle is traced
  through the dispersive glass to its own pixel.
- **`R` — backward reference (unbiased, general).** Traces from the camera, so it
  renders **any** first-hit surface including specular, and is the **quiet, reliable
  reference** for camera-visible lighting. It also renders **fluorescence** — the
  backward tracer is bispectral, sampling a separate excitation wavelength and
  reradiating with the material's emission colour (so `V` can validate the forward
  fluorescent tracer). GPU-accelerated (its own backward megakernel, which also drives
  the **physical multi-element lens** camera on the GPU). It gets **noisy on caustics**
  (light focused through glass/water is hard to find backward). *GPU scope:* the
  megakernel covers area/sphere/cylinder Lambertian **and point-spot** lights, all the
  specular/textured materials, **participating media** (homogeneous + heterogeneous),
  **fluorescence** and **both constant *and* image-based (lat-long HDR) environment
  lights** (env-NEE + MIS'd env-miss, at surface *and* fog vertices — the image env is
  importance-sampled on-device from its luminance CDF; **spectral rainbow-phase media**
  and **gradient-index (GRIN) media** — the same Eikonal marcher as the CPU — also run
  on-device now); scenes using collimated beams still fall back to the CPU tracer
  automatically. It renders **volumetric emission** (a `temperature` "fire" medium) as a
  light — sampled from every vertex, and the glow collected along every ray — on the CPU
  (since 0.376.0) and the GPU (since 0.381.0), with the camera's wavelengths drawn from the
  lights' spectra *and* the fire's, so a fire-lit scene is reached at every wavelength the
  fire emits. Add **`-rgb`** for a **fast RGB preview** (GPU only): instead of
  sampling one wavelength per sample it carries an RGB throughput triple and does one
  intersection walk per full-colour sample, so a clean colour image converges much
  faster. Materials bake to a per-material linear-RGB albedo and emitters/env to a
  linear-RGB radiance at scene build; achromatic specular uses a 550 nm representative
  wavelength. On spectrally-flat scenes it matches the spectral backward's absolute
  luminance to noise; colour scenes carry an Option-B approximation (no dispersion /
  thin-film / spectral fluorescence). `-rgb` falls back to the spectral backward (with a
  warning) on scenes outside its scope (media, image-env, textured/record albedo, exotic
  materials).
- **`V` — validate.** Runs `B` and `R` and reports their residual; a correctness
  check, not a production renderer (roughly twice the work).
- **`P` — composite (fills in what `B` misses).** Uses fast forward `B` for
  diffuse-first pixels and caustics, and a backward camera ray for
  specular/coated surfaces that `B` leaves black — a good "best of both" for scenes
  that mix diffuse lighting with mirrors/coatings. Both layers are GPU-accelerated
  (the forward layer via the `B` megakernel, the camera-side via `R`'s backward
  megakernel) when the scene is within the backward-GPU scope; otherwise the
  camera-side layer falls back to the CPU. The sky, and a sun's disc, that a pixel
  sees directly are drawn exactly, as mode `B` draws them, and through a fog with
  `bounds` the forward layer's photons hold the fog's glow; a pixel part of which
  shows a mirror, glass or a metal takes the camera-side layer's, so such an object
  has no dark rim against the sky or a wall (since 0.451.15; before 0.451.11 a still
  `P` drew no sun's disc and a dark rim around a fog with bounds).
  *Cost:* more expensive than plain `B`;
  there can be a subtle seam between the two layers. With a **physical lens** the
  pinhole-splat forward pass can't form the lens image, so `P` automatically routes
  to the lens-aware BDPT (`D`) — or, if the scene is outside BDPT scope (env /
  collimated lights, fluorescence, layered materials, GRIN media), falls back to the
  backward realistic camera (`R`).
- **`D` — BDPT (most general, slowest per sample).** One unbiased estimator that
  traces a light *and* a camera subpath and MIS-combines every connection, so it
  captures **specular-first pixels and diffuse caustics in a single pass** on the
  absolute-radiance scale (no composite seam). GPU-accelerated (its own megakernel).
  It also supports the **physical (realistic) lens on its camera subpath** — the
  camera ray is traced through the real glass, and the light-image strategy traces light
  *into* it through a sampled point of the front element, so caustics seen through the
  glass keep their forward efficiency (runs on the CPU **and GPU**). It renders
  **participating media of every kind** — global haze, multiple superposed media,
  box/sphere/object-bounded fog, and **heterogeneous `density`-field blobs** — with volume
  in-scatter vertices, HG-phase connections and transmittance-weighted edges (subpath
  medium vertices placed by delta tracking, connections weighted by ratio-tracking
  transmittance), so fog *inside a glass shell* images correctly here (a case the
  next-event modes leave dark). Since 0.124.0 it also renders **`spot` and `sun` lights** —
  delta emitters, so the strategies that would have to sample the Dirac (an eye path
  *landing* on the light) are dropped from the MIS weight, and a `sun` additionally gets an
  escaped-ray strategy so a mirror can throw its disc back at the lens. *Cost:* highest cost
  per sample; it **does not support fluorescence, layered materials, or env & collimated
  lights** (use `B`/`P` or `R` for those). Since 0.126.0 spot/sun scenes run on the **GPU**
  too — the device kernels do delta lights, so there is no CPU fallback for them any more.
  Since 0.378.0 it renders **volumetric emission** (a `temperature` "fire" medium) as one more
  light — light subpaths born inside it, connections to points of it, and the glow every camera
  ray passes through, weighted against those — on the CPU (a GPU render of a fire falls back to
  it).
- **`M` — photon map (view-independent, reusable).** Traces a forward photon pass
  **once** and stores every diffuse deposit in a **view-independent photon map** (a
  uniform hash grid), then forms the camera image by a backward camera pass. By default
  it uses a **direct density query**: each camera ray walks through specular surfaces
  until it lands on a diffuse one, where a radius density estimate over the nearby
  photons gives the radiance directly at that surface. Optionally, `-pmfg <K>` switches
  to a **Jensen final gather**: at the first diffuse hit it shoots `K` cosine-weighted
  hemisphere sub-rays, traces one bounce each, and queries the map at *those* points —
  so the density estimate's blur lives one bounce away instead of on the visible surface
  (direct light at the visible point is recovered by gather rays that strike an emitter
  directly). Because the map is independent of the camera, it can be **built once and
  reused across every frame of a flythrough** (or every camera of a multi-camera render)
  — the cost of the photon pass amortizes over all views. *Cost:* with the direct query
  the density estimate **blurs sharp contact shadows** at large gather radii (bias
  controlled by `-pmradius` / `-pmradiusfrac`); final gather (`-pmfg`) keeps those
  contact shadows and fine detail **sharp** while still smoothing indirect light, at
  roughly `K`× the per-sample cost (so pair it with fewer `-spp`). Directly-viewed
  emitters carry a little chromatic speckle at low spp. Best when many cameras share one
  lighting solution. **GPU-accelerated** for both the direct density query *and* the
  `-pmfg` Jensen final gather: the device deposits the photon pass, hands the hits to the
  same grid builder, then gathers every camera on the GPU from the one shared map — so a
  whole flythrough builds the map once and renders each frame in device time. Environment
  lights (constant **and** image-based lat-long HDR, M2) are handled on the GPU: the
  deposit emits env photons for the indirect bounces and the device gather adds env's
  direct term on gather-ray escape. The final gather (M4) runs its NEE direct term plus
  the `K` cosine-hemisphere sub-rays' one-bounce density queries entirely on the device.
  (Unsupported-material scenes and physical-lens cameras still fall back to the CPU.) The built map can also be
  **persisted to disk** with `-savemap <f>` and reloaded with `-loadmap <f>`: because it
  is view-independent, a reloaded map re-gathers new camera angles or a new gather radius
  **without re-tracing a single photon** (the expensive forward pass is skipped entirely).
  A scene-identity guard rejects a stale map built for a different scene, falling back to
  a fresh deposit. (Matches the forward splat modes `A`/`B`/`C` — same forward physics,
  just measured from a stored map.) The gather radius is **density-adaptive by default**:
  after the deposit ftrace measures how many photons a typical gather actually sees, then
  re-bins the grid at the radius that hits a target population — a target that grows only as
  the *cube root* of the stored photon count. Without this the radius came from the scene
  size alone, so photons-per-cell (and gather time) grew linearly with `-n`, and a high-`-n`
  render could look stalled when it was only grinding through a huge map. Measured on a
  Cornell-style test scene, cost per emitted photon used to **rise** with `-n`
  (54.9 → 67.3 µs/M going from 500k to 4M) and now **falls** (27.0 → 9.0 µs/M) — a 7.5×
  wall-clock win at `-n 4000000` (269 s → 36 s). Quality improves too, because the same wall clock now buys
  far more photons: scored against a converged BDPT reference at **matched render time**,
  RMSE drops ~20–24% overall and ~32–41% on flat wall areas where noise dominates. Controls:
  `-pmcount <k>` sets the target population at 1 M stored photons (default `200`, calibrated
  so ordinary renders keep the look they already had — raise for smoother/blurrier, lower
  for sharper/grainier); `-nopmauto` restores the old fixed-radius behaviour exactly
  (bit-identical), as does passing an explicit `-pmradius`.
  **A gather takes only its own surface's photons (0.431.0).** A mode-`M` or mode-`S` gather keeps
  a photon only if it lies near the gather point's tangent plane, with room for the surface's own
  curvature, so a table top no longer gathers the floor's light once the radius outgrows its
  height (in mode `M` the top of a sheet lit only from below used to read 21× its brightness lit
  from above). Since 0.440.13 however close the other surface is: a plate a few millimetres behind
  a translucent sheet, gathered at a large radius, no longer lends the sheet its light.
  Modes `U` and `J` merge as before: their radius shrinks as the render converges.
  **No gather on a `type diffuse` strand (0.433.3).** Modes `M` and `S` light a `type diffuse`
  strand (fur, grass, wire) by next-event estimation and walk on along its diffuse lobe to the
  surface that gathers, the final gather's rays (`-pmfg`) too since 0.433.6, and the photon pass
  stores nothing on one: the photons around a point on a strand lie on its neighbours, which no
  disc's area describes. So a strand lit only through glass or a mirror by a point or spot light
  shows no caustic in these modes (mode `R` cannot render that light either). A `diffuse_transmit`
  or fluorescent strand still gathers, keeping its neighbours' photons, as such a strand has no
  tangent plane at the radius's scale.
  **A low `-pmcount` now actually takes effect on a large scene (0.199.6).** The photon grid
  used to be a *dense* lattice — one int per cell — so a fine radius over a big scene asked for
  an array that grew as (scene size / radius)³, and the map defended itself by growing the
  radius back until the array fit. That guard silently overrode you: on `gallery_rain` (scene
  radius 32.7 m) `-pmcount 11` asked for 0.031 m and got 0.094 m, three times coarser, which is
  enough to smear a caustic into a colourless grey blur. The lattice is now hashed and sized
  from the photon count instead, so the radius you ask for is the radius you get.
  **Two maps, not one (0.199.7).** One radius cannot serve a scene that has both caustics and
  ordinary bounce light: `buildAuto` solves for the *majority* population, which is the broad
  ambient wash, and a caustic is a thin high-contrast concentration that such a radius convolves
  flat. Mode `M` therefore uses Jensen's **two-map partition** — a deposit reached by an L·S⁺·D
  path (at least one focusing vertex, no scattering one) goes to a separate **caustic map** with
  its own, smaller, adaptive radius, and the gather is the sum of the two density estimates. The
  partition is strict, and both maps divide by the same `nEmitted`, so nothing is double-counted
  and nothing is dropped. `-pmccount <k>` sets the caustic map's target population (default `50`
  against the global map's `200` — blur hurts a caustic more than noise does); `-nocaustics`
  turns the split off and restores the single-map behaviour. The caustic radius is never allowed
  to exceed the global one: on a scene where caustic photons are very sparse the adaptation would
  otherwise ask to *grow* it, which is worse than not splitting at all.
  The split is only the **storage** half of Jensen's scheme; the **sampling** half is
  `-causticn` (0.203.0 CPU, 0.204.0 GPU), which emits extra photons aimed at the scene's
  focusing geometry so that the sharp caustic map is also densely *populated*. It is on by
  default (`auto` = `-n`/4). With it off, a scene whose specular geometry subtends a small
  solid angle gets a caustic map that is sharp but nearly empty — and, because the caustic
  radius may not grow past the global one, one that gathers a handful of photons per pixel and
  reads as noise the denoiser then erases. If a caustic looks absent rather than merely noisy,
  the number to raise is `-causticn`; the `probe saw N; target K` line printed when the caustic
  map is built says how far short the population is. `-savemap`/`-loadmap` still lets
  the deposit be paid just once, on **CPU and GPU**, and the file carries **both halves of the
  trace** — surface photons *and* the `-beams` volume cache. (Before 0.195.0 the serialiser
  lived in the CUDA translation unit, so the flags were GPU-only by accident of placement and
  therefore unavailable in exactly the configuration that most wants them: `-beams` forces mode
  `M` onto the CPU, so the render whose forward pass is most worth banking was the one that
  could not bank it — silently, writing no file and printing nothing.)

  **Colour along the camera walk.** The camera walk runs at one wavelength and the map holds
  photons of every wavelength, so the walk carries the spectral factors it met (glass, gels,
  coloured mirrors, coats, media) over a grid of wavelengths and each photon reads the cell its
  own wavelength falls in. The grid is 24 bins of 19.6 nm, and since 0.451.0 they are split where a
  spectrum the walk folds is far from linear across a bin (up to 16 cuts) -- a step, a sharp bend, a
  narrow band, a soft edge, a point where it leaves zero, whether it is a `table { … }`, a `gaussian`,
  a `shortpass` or any other curve -- so a gel, filter or mirror whose spectrum steps inside a bin
  reads correctly on both sides of the step. A scene that wants more cuts says so
  (`[specgather] warning: …`). Before then such a step was read at the bin's centre, up to 28 % off in a channel
  (a gel opaque below 546.5 nm read mode R's green 0.72). Where a render's bins were split it
  says so: `[specgather] the spectral carrier's 24 bins split at … nm`. Mode `S` carries the same
  grid, and since 0.451.27 so do mode `M`'s beam gather (`-beams`) and modes `J` and `U`, whose
  camera walk also bounces off coloured walls and scatters in media: a fog seen through a gel whose
  ramp bends between two bins' centres read 15 % dark there before.
- **`S` — SPPM (progressive, caustic-strong).** Stochastic progressive photon mapping
  (Hachisuka 2008/2009): instead of one fixed-radius map, it runs **repeated bounded
  photon passes** and **shrinks each pixel's gather radius** over iterations, so the
  estimate is **unbiased in the limit** with **flat memory** (the map is rebuilt small
  each pass, never grown). Each pass also re-samples the camera subpaths, which
  anti-aliases and makes it robust for depth of field / glossy. Its stand-out strength is
  **caustics and SDS paths** — light focused through glass or off metal, which the
  backward tracer (`R`) and even BDPT (`D`) resolve slowly but a photon method captures
  directly. `-n` is photons **per pass**, `-spp` is the **number of passes** (or use a
  `-time`/`-noise`/`-forever` budget); the radius-shrink rate is `-sppmalpha` (default
  `0.7`) and the initial radius reuses `-pmradius`/`-pmradiusfrac`. A single pass reduces
  exactly to mode `M`. GPU-accelerated (`-device gpu`/`auto`): a resident device SPPM
  session keeps every pixel's progressive state (flux/radius/count + this pass's visible
  point) on the GPU across passes and reuses the mode-`M` deposit + an on-device
  gather/update — same scope as the GPU photon map (pinhole cameras); otherwise it runs on
  the CPU. *Cost:* many passes to converge; the running preview starts blurry (large
  radius) and sharpens as the radius shrinks.
- **`U` — VCM/UPS (the "have it all" estimator).** Vertex Connection and Merging
  (Georgiev et al. 2012, a.k.a. Unified Path Sampling): each pass traces a **light
  subpath and a camera subpath per pixel**, and combines **every** BDPT-style vertex
  **connection** (what `D` does — great for diffuse/glossy interreflection connected
  directly to the light) **and** every SPPM-style photon **merge** (what `S` does — great
  for caustics / SDS focusing) under **one multiple-importance-sampling (balance-
  heuristic) weight**. That single weighting makes it robust across the whole gamut: it
  matches the backward tracer on diffuse GI *and* resolves caustics like a photon method,
  with no per-scene mode picking. Like SPPM it is **progressive** and **unbiased in the
  limit**, shrinking the merge radius as `r_i = R0·i^((alpha-1)/2)` across passes. `-n` is
  **ignored** (light-path count follows the film resolution); `-spp` is the **number of
  passes** (or a `-time`/`-noise`/`-forever` budget); the radius-shrink rate is
  `-vcmalpha` (default `0.75`) and the initial radius reuses `-pmradius`/`-pmradiusfrac`.
  Since 0.125.0 it renders **`spot` and `sun` lights** on the same terms mode `D` does
  (delta emitters: the unsamplable strategies are dropped from the vc/vm MIS weights, and a
  `sun` gets the escaped-ray strategy so a mirror throws its disc back at the lens) — on the
  CPU, and since 0.127.0 on the **GPU** too (the device VCM session got the same port mode `D`
  got in 0.126.0, and is ~170× faster than the CPU on a spotlit Cornell box). *Cost:* the heaviest per-pass (both a full light pass and a full camera pass,
  plus a grid build), but the most consistent quality per pass — at equal time it beats
  SPPM on caustics *and* stays as clean as BDPT on diffuse GI. (Single-wavelength note:
  connections pair a camera path with its **own** light path so they share one wavelength
  and are exact; merges gather photons from other paths, so like modes `M`/`S` they use
  the standard spectral-photon-mapping XYZ estimate.)
  **The merge grid is hashed and sized from the light-vertex count (0.450.19)**, on the CPU and
  the GPU, so a fine `-pmradius` over a large scene costs no more memory than a coarse one and
  every merge keeps cells the radius wide. Before, the grid was a dense lattice over the light
  vertices' box: past 64 M cells (or, on the GPU, past the memory left) it widened its cells,
  every merge then weighing more candidates (`[mode U] the merges' grid coarsened ...`), and a
  sparse frame spent most of a pass clearing it (`-pmradius 1e-4` over a 10 m box: 1.55 s to
  0.28 s on the CPU, timed on an idle machine).

- **`J` — UPBP (mode `D` and mode `M`'s beams, under one weight).** Unifying Points,
  Beams and Paths (Křivánek et al. 2014) is to *volumes* what `U` is to surfaces. Mode `D`
  and mode `M -beams` each solve half of a thick-medium scene and each fails where the
  other succeeds: BDPT connects a camera vertex to a light vertex, which needs the camera's
  free-flight distance sampling to *reach* the scattering point — deep inside an optically
  thick medium it essentially never does, so `D`'s deep glow is pure noise. The beam×ray
  estimator does reach there (a photon beam is a whole *line* of deposited power, so a
  camera ray that passes anywhere within the kernel radius collects it), but beams are
  deposited **straight**, so a light path that scatters in the medium *before* the merge
  vertex has zero beam density and is invisible to it. Mode `J` runs both on the same
  camera sample and combines them with the multiple-sample **balance heuristic**, so each
  path is carried by whichever technique sampled it better and the pair is still one
  unbiased estimator of the same integral. The beam map is built **once**, before the first
  pixel, and is **on by default** — `-nobeams` turns it off, which makes mode `J` mode `D`
  bit-for-bit. Since 0.216.0 mode `J` builds that map from **its own light subpaths** rather
  than from a photon pass, which changes three things relative to mode `M`: **`-n` counts
  light subpaths** (the same physical quantity — each carries emitter power — so brightness
  is unaffected), **`-beamcount` is met by tracing fewer subpaths rather than by thinning**
  (mode `M` trims the map with Russian roulette, whose per-beam survival probability a MIS
  weight cannot read, so mode `J` keeps every beam it traces and instead traces the right
  number of them — see the beam-budget box below), and **`-beamachro` applies since 0.250.0,
  `-beamspec` since 0.251.0**. Those two are not the same requirement, and treating them as
  one is what left mode `J`'s cloud *and* rain iridescent until 0.250.0. The *bundle* stores
  wavelengths and no weights, so every wavelength in it must carry identical power, and a
  BDPT light subpath's does not **as sampled** (`Le` is `spd(λ)/pdf(λ)` off the **scene-wide**
  emission sampler, which is a function of λ the moment the scene holds more than one
  emitter). The *fold* needs only the estimator's **expectation** to be λ-independent, which
  holds for any sampling density — so 0.250.0 let mode `J` fold its cloud beams at the
  emitter's mean CIE exactly as mode `M` does. 0.251.0 then bought the bundle too, not by
  weakening its requirement but by **satisfying** it: the ratio `spd_em(λ)/p_comb(λ)` is the
  only λ-dependence in `Le`, so dividing it out analytically at the subpath's birth and
  redrawing the deposit's wavelengths from that emitter's own SPD makes the deposit
  arithmetically identical to a mode-`M` photon's. So a `phase rainbow` rain curtain — which
  structurally cannot fold, its scattering genuinely being chromatic — now gets the same
  `-beamspec 4` bundle mode `M` uses there. That conversion also removes the
  `spd_em/p_comb` weight-ratio variance, which is why it improves even beams that were
  already folding.
  The remaining `-beam*` knobs (`-beamblur`, `-beamk`,
  `-beamsplit*`, `-beams-order`) work as documented. Scope is mode `D`'s
  exactly (the connection half *is* BDPT), so no fluorescence, no GRIN, no env/collimated
  emitters; `spot`/`sun` and heterogeneous media are fine. *Cost:* mode `D`'s per-sample
  cost plus the merges, on top of one up-front beam pass — so on a media-free scene it is
  strictly mode `D` with extra words, and it only starts paying for itself where the medium
  is thick enough that `D` alone is starved.

  > **Correct as of 0.219.0, with three caveats.** The balance-heuristic weights described
  > above are implemented on both sides, and since 0.219.0 a merged path obeys the same
  > `-depth` cap the connections do, so a mode-`J` image is a correct estimate of the same
  > integral mode `D` estimates: the `J/D` scene-linear mean is **1.0006** on
  > `_fog_cornell.ftsl` and **0.9973** on the thick `_fog_thick.ftsl`, against **2.0374** and
  > **1.654** before the weights and the depth cap. The caveats: on an optically **thick,
  > multi-bounce** scene it reads up to **1.6×** an independent mode-`R` reference, and the
  > error is set by how many **light subpaths** the beam map was built from — not by `-spp`,
  > which cannot move the merge half at all. The auto-sizer's `-beamk` knee is a *cost*
  > heuristic, so it happily picks a map that renders ~15 % hot; if a thick-medium mode-`J`
  > image looks too bright, raise the subpath count (`-n 8192` was enough on `_fog_thick`,
  > against a knee-chosen 2527). See **UPBP-THICK** in `known-issues.md` — it predates 0.244.0
  > and both backends reproduce it to 0.1 %. Its beam
  > map has **no trim** and is sized by `-n` alone, which
  > is the resource that bites first — **pass a smaller `-n` before anything else** (see the
  > box below); and the weights carry two deliberate approximations
  > (one scene-wide kernel radius, and a merge dropped after a specular light bounce) — both
  > weight *quality*, not bias. See **UPBP-W** in `known-issues.md`. A third, a weight built from
  > two wavelengths, turned out to tilt the colour of a medium whose extinction varies with
  > wavelength by 1-2 %; since 0.434.19 such a scene's merge weights are read at the merged
  > light's wavelength (UPBP-W-CHROMATIC).
  >
  > **Two estimator errors were found later, and fixed in 0.386.0 and 0.386.1.** A merge on the sun's
  > first chord took its light density from the 0.53° cone instead of the planar density every
  > connection reads, so single-scattered sunlight counted twice (`gallery_rain`'s cloud +11 %;
  > RAIN-J-VS-D). And a merge read the camera path's colours at the camera's wavelength instead
  > of the beam's (JSPEC). Neither scene above has a sun. `_fog_cornell`'s coloured walls
  > should have shown the second error, and why the 0.219.0 figure did not is not known; it is not
  > reproducible today. Since 0.386.1 `-beamsinmin` is also off by default (it was biased). What
  > remains on `_fog_cornell` at depth 8 is −0.7 %, the same on both backends. That is the beam
  > kernel's own blur at the default `-beamblur`, and it falls with the radius: −1.76 % at 4×,
  > −0.14 % at ¼ (J-FOGCORNELL, UPBP-BEAM-RADIUS).
  >
  > **Where it does and does not pay.** `_fog_cornell` is a thin fog that BDPT connections
  > already sample well, and there mode `J` buys **no noise reduction at all** for ~25× mode
  > `D`'s cost (15.25 % noise at 43 spp, which is exactly mode `D`'s 4.42 % at 512 spp scaled
  > by `sqrt`). That is the expected result, not a defect: UPBP earns its keep only where the
  > medium is thick enough, or lit indirectly enough, that the camera's distance sampling
  > cannot reach the scattering points — which is the regime `-beams` exists for. Mode `J`
  > also inherits the beam×ray estimator's `1/sin(theta)` tail, so it produces brighter
  > fireflies than mode `D` on the same scene (peak pixel ~1.9× mode `D`'s here).
  >
  > **On a thick medium (0.219.1) the merges work — the estimator is too expensive.** Measured
  > on `scenes/_fog_thick.ftsl` (`sigma_t 20 / albedo 0.95`) against a converged mode-`D`
  > reference, mode `J`'s **per-sample** variance is **2.4–8.8× lower** than mode `D`'s, and
  > the margin *grows* with `-n` — the signature of the merges genuinely reaching paths the
  > connections cannot. It still loses at **equal time by ~19×**, purely because a sample
  > costs 45–250× more: the auto-tuned radius has a probe ray gather **252 beams** per camera
  > segment, and cost scales linearly with that count. The MIS weight is not the expense
  > (hoisting its per-ray work bought 1.5 %); it is the beam×ray estimator's own two
  > transmittance marches per surviving hit, which mode `M` pays identically. So the lever
  > that remains is the **GPU port**, not more CPU tuning — see **UPBP-CONV** in
  > `known-issues.md` for the tables.
  >
  > **The GPU port landed in 0.244.0.** `-device gpu` now runs mode `J`'s **camera** pass as
  > mode `D`'s BDPT megakernel with the merges switched on (`kBdptT<…, MERGE=true>`), with the
  > beam map, its BVH and its per-beam MIS partials uploaded once alongside. The **light** pass
  > — tracing the subpaths, splitting them into sub-beams, building the BVH — stays on the CPU
  > on both backends, because it is a one-off build whose cost does not scale with spp; the
  > startup banner says where each half runs rather than claiming one backend for the whole
  > render. Measured on `_fog_thick` at 128², equal 7-minute budgets: **2871 spp on the GPU vs
  > 1042 on the CPU (2.8×)** at the default `-beamk`, where the divergent beam gather
  > dominates, and **50767 vs 3354 (15×)** at `-beamk 1`, where it does not — the gather is the
  > part that parallelises worst, so the speedup is a function of how many beams a segment
  > collects. Agreement is verified three ways: mode `J` is **bit-for-bit** mode `D` on the GPU
  > both with no media and with media under `-nobeams`; against the closed-form single-scatter
  > slab the GPU reads **1.0029×** where the CPU reads 1.0030×; and CPU-vs-GPU whole-frame
  > energy on `_fog_thick` agrees to **0.1 %**. The VRAM preflight reports the larger of the
  > hero and merge kernels for mode `J`, since which of the two launches is not knowable before
  > the beam map exists.
  >
  > **Do not pass `-n` in mode `J` (0.242.0) — the map sizes itself, and passing `-n` turns
  > that off.** `-n` counts light subpaths, each depositing one beam per span, so the inherited
  > default `-n 2000000` at `-max-bounce 8` built **12 M beams / 1.2 GB** whether the image was
  > 4 K or 64×64, and a **64×64** frame with a `-time 30` budget spent over seven minutes inside
  > its first 1-spp chunk — indistinguishable, from outside, from a hang. Mode `J` now sizes the
  > map itself: a small **pilot** of light subpaths is traced, measured, and thrown away, and
  > from it the pass learns how many beams a subpath deposits *in this scene* and where the
  > scene's **`-beamk` knee** is — the beam count past which the floor stops holding the gathered
  > count at 32 and every further beam starts being paid for in full. It then traces the
  > subpaths that fit that knee.
  >
  > The knee is a property of the **scene**, not the frame, and that is measured rather than
  > assumed: at a fixed 120 s budget on `_fog_cornell`, 18 708 / 75 288 / 300 033 raw beams give
  > 15 / 15 / 4 spp at 0.426 / **0.410** / 0.887 relative RMSE at 128², and 4 / 4 / 1 spp at
  > **0.805** / 0.822 / 1.888 at 256² — four times the pixels, same knee. Across *scenes* it
  > moves 23× (`_fog_thick` is already past the floor at 16 428 beams, where `_fog_cornell`
  > needs ~300 000), which is why no fixed default and no frame formula could be right.
  >
  > Left to itself the budget lands where the sweep says it should: on `_fog_thick` it **beats
  > every hand-picked `-n`** in the grid above by 29 % (relative RMSE 1.942 against a best of
  > 2.741), by choosing a map smaller than the smallest one swept. On `_fog_cornell` it comes
  > out above the sweep's best (0.587 against 0.410), that scene's equal-time optimum being
  > nearer 0.66× its knee — see the paragraph below for why the knee is still the default.
  > Its pilots put the two scenes' knees **8.7× apart** (~114 000 beams against ~13 000), and
  > both runs are knee-bound rather than ceiling-bound. *(Both absolute figures are pre-0.272.5,
  > measured with the 96-chord probe that J-KNEE-NOISE found was biased about 2× low on a scene
  > with a dielectric; the corrected probe puts `_fog_cornell` near 220–270 k and `_fog_thick`
  > near 11 k. The ratio the sentence is making a point about survives.)*
  >
  > It aims **at** the knee, not below it (0.243.0 — it aimed at half the knee in 0.242.0, and
  > that was a measurable bias). Below the knee the `-beamk` floor *widens the kernel radius* to
  > keep the gathered count at 32, so the render silently uses a kernel wider than the
  > `-beamblur` you asked for: on the analytic gate scene the half-knee map came out **6.4 % off
  > the absolute radiance**, which falls to **0.34 %** at the knee. **The 6.4 % is contested and
  > its sign is wrong at least on `_fog_thick`** — a twelve-seed `-beamcount` sweep there, scored
  > against a 67 448-spp mode-`D` reference, puts a *quarter*-knee map (3.9x the gathered count,
  > i.e. twice the half-knee inflation) at **−3.8 %**, which is 8 sigma from +6.4 %, and the
  > paired quarter-knee-minus-knee difference at **−4.7 % ± 1.9**. So an undersized map reads
  > **low** on a fog box, not high. The analytic-gate figure has not been re-derived on its own
  > scene; until it is, treat the *magnitude* as the point ("a half-knee map is a few per cent
  > off") and not the direction. See `known-issues.md`, J-KNEE-NOISE. A smaller map does buy real
  > speed (the beam BVH is cheaper to traverse), but that trade is declined by default because
  > noise washes out with render time and a widened kernel does not. So read the knee as *the
  > smallest map that gets you the kernel width you asked for*, not as a ceiling. On scenes
  > where the gather is a small share of per-sample cost (very low `-max-bounce`), quality keeps
  > improving past it — raise `-beamcount` there; and where you would rather have the spp than
  > the exact kernel, lower `-beamcount` below the knee.
  >
  > **Since 0.435.0 all of the above is `-jbeams auto`, and the default is a fixed map:
  > `-jbeams <N>` (default 1000) takes about N raw beams a light-side realization from its first
  > subpaths and builds them at the plain `-beamblur` radii, with no knee and no `-beamk` floor
  > (the `-jsurf` surface map keeps one subpath per pixel); `-jbeams off` drops the beams (as
  > `-nobeams`).** Measured on the GPU against mode `D` references at equal time (known-issues
  > J-FIELD-SLOW, 2026-11-10, 128x96): on five fog scenes at the default depth 8 no beams wins,
  > beating 1000 beams by 25-80 %, which comes within 15 % of the best map, and the knee rule
  > trails 1000 beams by 1.5-3.5x; at `-max-bounce 32` 1000 beams is the best arm on both fogs tried
  > (`_fog_thick` 0.55 against no beams' 0.77). The knee rule still pays where a scene's bounded
  > media want dense maps: `gallery_rain`'s cloud and rain have ~20 % less noise under it (for
  > ~12 % more across the rest of the frame), and its flyby's frames each average a few dozen
  > realizations, so its render block says `jbeams auto`. Giving `-beamk`, `-beamcount` or `-n`
  > selects `auto`, which the text above describes, so a command line that names any of them
  > renders as it did before. **Since 0.436.8 `auto`'s probe follows the cameras for an unbounded
  > medium:** the gathered count the knee and the `-beamk` floor read is measured, for that
  > medium's beams, along about 8192 rays of the scene's cameras (all of them, every frame of a
  > flight, so a frame rendered alone sizes its map as its neighbours did), each to the first
  > surface it meets, rather than along random chords of the beams' bounding box -- which in an
  > unbounded haze is mostly empty space while the cameras look through its dense core, and put the
  > knee 6-9x too high. Unbounded hazes now land where the fixed map does (`still` 0.015 against
  > 0.027, `field` 0.020 against 0.036, the 1000-beam map 0.016 and 0.019); a bounded medium's
  > beams keep the chords, which measured better there.
  >
  > Overrides, most specific first: **`-n <count>` disables the budget entirely** and traces
  > exactly that many subpaths (which is what keeps the historical measurements above
  > reproducible); **`-beamcount <n>`** sets a resource ceiling, and the budget enforced is
  > `min(ceiling, knee)`; **`-beamk`** moves the knee itself. The pass prints all of it —
  > the pilot size, the measured beams/subpath, the knee, and which half was binding. Tracked
  > as **J-BEAMCOST** in `known-issues.md` (fixed).
  >
  > **`-jsurf` (0.258.0) adds a SECOND merge kind — mode `U`'s surface point merges — under the
  > same denominator.** Everything above describes mode `J`'s beam×ray merges, which live in the
  > *media*. `-jsurf` turns on the other half: the same light subpaths that deposit beams also
  > deposit **surface photons** at every non-delta surface vertex, and each camera surface vertex
  > gathers them within `-jsurf-radius` with the ordinary vertex-merging (photon-mapping) density
  > estimate. That is exactly what mode `U` (VCM) does — the difference is that here it is
  > MIS-combined with mode `J`'s BDPT connections **and** its beam merges in **one** balance
  > heuristic, where mode `U` combines only two techniques and refuses media outright. A camera
  > path that crosses a cloud and lands on a wall is competed for by all three, and only a single
  > weight can partition that unity, which is the whole reason to fold `U` in here rather than
  > ship two modes that each solve half the problem. The two kinds cannot share one normalisation
  > (`n_m·2r_b` for a beam, `n_m·π r_s²` for a point), so each gather scales the other kind by its
  > own constant and both denominators mention both. The two halves are independent in both
  > directions: a media-free scene gets surface merges and no beams, a pure-fog scene beams and no
  > surface photons.
  >
  > The surface map is binned in the same hashed grid mode `U` uses (0.450.19), sized from its
  > photon count, so a fine `-jsurf-radius` over a large scene neither takes gigabytes nor widens
  > the cells (before, `gallery_rain`'s 29 k surface photons took a 50 M-cell lattice).
  >
  > `-jsurf-radius <r>` is the **starting** gather disc in world units; left off it defaults to the
  > same `-pmradius` / `-pmradiusfrac` modes `M`/`S`/`U` use, deliberately, so that comparing
  > `-mode J -jsurf` against `-mode U` is a comparison of *estimators* rather than of radii. It
  > **shrinks per light-side epoch** on the same Georgiev/SmallVCM schedule mode `U` uses, under the
  > same `-vcmalpha` — mode `J`'s refresh epoch being its analogue of a VCM iteration. That is not
  > decoration: a merge estimator's bias is `O(r²)`, so a radius held still is a floor that no
  > amount of sampling gets under. Pinning `r` on `_cornell_diffuse` (1024 spp, against an 8192 spp
  > mode-`D` reference) gives **−0.11 %** energy bias at `r=0.005`, **−0.45 %** at `0.0173` and
  > **−0.52 %** at `0.035` — monotone in `r`, heading for zero, which is the `O(r²)` floor itself
  > and not a fault in the weight. Because the render reports the plain **mean** of its epochs, the
  > total bias is the Cesàro mean of the per-epoch biases and goes to zero with them, so plain
  > averaging suffices and no reweighting is needed. This is also precisely the property mode `U`
  > has that mode `J` had to acquire. (It has it now — but the measured head-to-head says `U` still wins its own workload by 4–6× at equal time, so `U` is not going anywhere; see UPBP-VM.)
  >
  > `-jsurf-count <n>` (default `4e6`) caps the **stored surface photons**, as `-beamcount` caps
  > beams. It is a memory bound, so it clamps the subpath count **downward only**, after the beam
  > knee: the beam radius *adapts* to its budget and undershooting it is a real bias, while the
  > surface radius follows its own schedule and a bigger map costs only RAM. A media-free scene has
  > no beam pilot to size it, so the light pass falls back to **one subpath per pixel** — mode `U`'s
  > convention — capped by this ceiling.
  >
   > **On by default, on both backends.** `-jsurf` has been the default since 0.260.0 (`-nojsurf` is
   > the opt-out, exactly as `-nobeams` is), and since **0.263.1 the GPU renders the same
   > three-technique estimator** — validated to −0.7 / −0.4 / +0.6 % against a 3.1 M-spp mode-`R`
   > reference, with the merge half matching the CPU's to a median ratio of 0.9998. It used to force the CPU, which was a correctness gate rather than a missing feature:
   > the device merge weight carried a single merge kind, so a GPU `-jsurf` run would not merely
   > have skipped the surface merges, it would have *under-weighted the beam ones* — whose
   > denominator has to include the point-merge terms to sum to one. Both halves landed together,
   > so the device now renders the same three-technique estimator the CPU does; the port is gated
   > bit-for-bit in both directions (merges off is still mode `D` exactly, and the beams-only path
   > is byte-identical to before it). Tracked as **UPBP-VM** in `known-issues.md`, which also
   > carries the head-to-head against mode `U`, which came out the other way: `U` is 4–6× better at equal time on diffuse GI, so it stays.

The **image-forming modes are all progressive** — the forward camera models
(`A`/`B`/`C`), the backward reference (`R`), the bidirectional tracer (`D`), UPBP (`J`),
and the composite (`P`) each refine an image whose brightness is fixed while only graininess
falls, so they share the same live progress and budget flags (`-time` / `-noise` /
`-forever` / `-preview` / `-interval`, and periodic crash-safe writes) on **both** the CPU
and the GPU. They're all GPU-eligible too: **`A`/`B`/`C` and the forward pass of `V`** via
the forward megakernel, **`D`** via its own GPU BDPT megakernel, **`R` (including the
physical-lens camera) and `W` (the deterministic preview, with the quadratures *and* the
split-at-dispersion walk ported — only `-gi` still falls back)** via the GPU backward megakernel
— which the **`P` composite
reuses for its camera-side layer**, so both of `P`'s layers run on the GPU when the scene
is within the backward-GPU scope — and the **`M` photon map** (direct density query
*and* `-pmfg` final gather), which builds one shared map on the device and gathers every camera from it. Outside that scope `P`'s camera-side layer, and `V`'s
backward reference (kept on the CPU as a stable ground truth), remain CPU-only. The
composite `P` classifies its pixels once, then alternates forward and backward batches
into two accumulating films, re-fitting the forward→backward scale and re-blending each
interval. **Disk `-resume`/`-checkpoint` now cover `A`/`B`/`C` (photon-count checkpoint),
`R`/`D`/`J` (spp-count checkpoint), and `P` (dual forward+backward film)** — a resumed render
continues the *absolute* sample sequence past whatever the checkpoint holds, so its added
samples genuinely reduce variance; in the deterministic mode `W` the continuation is exact,
and `-spp 3` followed by `-resume -spp 5` gives bit-for-bit the pixels of a plain `-spp 8`
(note that `-spp` under `-resume` means *additional* samples, not a total). A resumed mode `J`
goes on from the light-side realizations its film holds (0.434.5). Every map it draws is new,
under a seed past the loaded samples'. Under the wall-clock refresh its merge radii also carry
on down their shrink schedule, from the count the sidecar records, rather than starting again at
the full radius. Without that, a render resumed in pieces could never get under one piece's
kernel bias. It says so: `mode J: resuming after K light-side realizations: the merge radii go
on from there (beam kernel x…, surface radius x… of the first's)`. Under `-beamepochs` the epochs
are laid over the frame's absolute samples, so a resume draws the realizations a straight render
would. Since 0.190.3 the
sidecar also carries the `-radcache` table when there is one, as a sparse trailing section,
so a resumed run continues with a warm cache instead of relearning it. Only the
persistent-state photon modes `M`/`S`/`U` (whose per-pass state a film alone can't restore)
stay non-resumable.

### Analytic specular connections — what mode `B` can image directly

Forward light tracing images a surface by *connecting* each photon vertex to the
camera. A **specular** vertex has no such connection: a perfect mirror scatters into
exactly one direction, so the probability that it aims at a pinhole is zero. That is why
mode `B` (and `A`/`C`) historically rendered every directly-seen mirror or glass surface
**pure black** while mode `R` drew it correctly — the classic SDS gap.

Where the specular geometry is simple enough, the connection can be **solved in closed
form** instead of sampled, and then it is drawn exactly. Mode `B` does this for:

| Directly-seen surface | How the connection is solved | Since |
|---|---|---|
| **Flat mirror panel** — coplanar `mirror` / `halfmirror` / roughness-0 `glossy` triangles, and since 0.445.4 a `layered` material whose coat has roughness 0 (a mirror whose reflectance is the coat's own at the angle) | *Unfolding*: the eye is mirrored across the plane, so the bent path `p → R → eye` becomes a straight segment and the specular Jacobian is exactly `1/D²` along it | 0.188.0 |
| **Mirror sphere** — a `sphere` primitive with the same materials | 1-D root solve in the plane through (eye, vertex, centre) + ray-differential Jacobian | 0.188.0 |
| **Smooth dielectric sphere** — a `sphere` with `type dielectric`, seen from outside *or* flown through | Same root solve, along each way a ray from the eye goes on at its surfaces by Fresnel's split: from outside, refracted through it, reflected off its surface (a few percent face on, all the light at the rim) and reflected inside it once or many times (the rainbow's path, and by the rim, where the reflections inside near total, the light circling it); from inside, refracted out, and reflected inside first — an eye in a glass ball sees, faintly, what lies behind it. Dispersive: wavelengths that see different indices get their own images, which is what makes the glass-orb caustic image chromatic | 0.160.0; its reflections 0.448.0 |

So a mirrored wall, the room reflected in it, and lights that are only visible *in* the
reflection now render in mode `B` — on both the CPU and the GPU, which agree. The connections image
a mirror by its **geometry**: under a normal map, which every other mode reflects off, mode `B`
shows it flat (1.23x mode `R` over a strongly rippled mirror; no closed form exists for a delta
reflector under a varying normal), and a light seen in a mirror with nothing between (a sky in a
mirror ball) is beyond them. Mode `A`'s thin lens takes none of these connections.

A **rough** reflector needs no closed form: its lobe has a finite density toward any
direction, so every photon that reaches it is splatted to the camera through the lobe,
exactly as a diffuse vertex is through its `ρ/π` — `glossy` at `roughness` above 0, the
metal presets, and the rough interference reflectors (`thinfilm` / `multilayer` with a
`roughness`). Since 0.401.0, on the CPU and the GPU, in modes `A` and `B`; until then such
a surface was black there, which is why a scene with rough metal looked different in `B`
than in `R`. (A sharp lobe still converges slowly this way — the splat is a light-tracing
estimate of a highlight — so a near-mirror is better seen in `R` or `D`.) Since 0.434.8 it is
also seen **in a mirror or through a glass sphere**: the closed-form connections above, which a
diffuse vertex takes, evaluate the rough lobe toward the first specular point, where a diffuse
vertex gives `ρ/π`. A `layered` material's clearcoat **sheen** splats too, at every photon that
reaches the coat, whichever way the photon then goes: the coat's lobe toward the camera, times
the coat's reflectance at the camera's angle. A smooth coat (`roughness 0`) is a delta lobe, which
the mirror connections above image instead (since 0.445.4). A rough reflector seen in a mirror
*mesh* still shows nothing in `B`.

**Still black in `B`, by design:** a glass or mirror **mesh** (only world-space triangles
grouped into planes, and analytic spheres, are collected — an instanced/BLAS mirror is
not, and at most 64 distinct mirror planes are, largest-area first), **frosted** glass
(a rough dielectric: no longer a delta, so it needs a real estimator), the **transmitted** side
of a `halfmirror` (only its reflected leg is built, so whatever is behind a beamsplitter
stays black), and **more than one specular object** in a row — a mirror seen *inside*
another mirror, or glass in front of a mirror (a glass sphere's own reflections inside it are drawn,
to 128 of them). Fog *inside* a dielectric shell is the
same kind of gap, and so is a **GRIN region** whose index varies, seen directly: it bends every
ray through it, so no straight camera leg crosses it (0.449.0; before, the leg ran straight through
and drew the region as if it were not there). For any of those use `P`, `D`, `R`, or the
photon-map family (`R`, `M` or `S` for GRIN, which `D` refuses).

The connections are **pinhole-only**: `A` (finite lens) and `C` (forward catch) return
early, so their specular-first pixels stay black.

### Radiance cache (`-radcache`) — mode `R`, CPU

`-radcache` puts a **world-space cache of outgoing diffuse radiance** behind mode `R`.
At a diffuse vertex the path does its own next-event estimate as usual and then asks the
cache what the *rest* of the path is worth; if the cache can answer confidently, the path
adds that value and stops instead of tracing another handful of bounces. It is off by
default, CPU-only, and inert in mode `W` and under `-direct-only`, which terminate diffuse
paths themselves and so have no tail for a cached value to stand in for.

> **Pass `-device cpu`.** The GPU backward megakernel has no cache, and `-device auto`
> prefers the GPU for mode `R` on any machine that has one — so the obvious spelling
> `ftrace scene -mode R -radcache` uses no cache at all. The render is correct either way;
> it is simply not accelerated. ftrace now says so when it happens:
> `[radcache] IGNORED: the GPU backward megakernel has no cache -- pass -device cpu`,
> printed once, next to the `[device]` line. The same notice covers the other inert
> combinations (`-whitted`, `-direct-only`, a forward mode).

Two properties make it different from a classical irradiance cache:

- **Camera paths never write it.** A separate *update pass* between chunks shoots its own
  rays from the cells that camera paths marked, under a budget expressed as update samples
  *per cache consult the chunk actually made*. So a cache miss is free — the path just keeps
  tracing exactly as it would have without the flag — and an unresolved corner renders
  exactly rather than answering with noise.
- **The readers check its work.** A random `-radcache-validate` fraction of readable
  vertices do **not** terminate: they record what the cache offered, trace the tail to full
  length anyway, and report the pair back to the cell. A cell whose measured ratio is well
  determined is rescaled; one the readers prove wrong but cannot pin down is retired and
  stops answering. This is the only measurement that sees the cache's error *as the image
  actually uses it* — cell averaging, normal-cone spread and unsampled tails all included,
  weighted exactly as readers weight them.

Measured on `scenes/cornell.ftsl` and `scenes/_cornell_diffuse.ftsl` (the same box with the
dispersive sphere swapped for a grey lambertian — the control that separates "the cache is
wrong" from "the cache is being asked to average something that does not average"), 200²,
1024 spp, against a cache-off render of the same budget (`rel-RMS` is after an 8×8 box
downsample, so Monte-Carlo noise averages out and what is left is structure):

| Scene | validate | consults terminated | ray queries | vs. cache off | energy bias | rel-RMS |
|---|---|---|---|---|---|---|
| Cornell (dispersive SF10 sphere) | off | 45.6 % | 130.9 M | −10.4 % | −1.04 % | 2.85 % |
| Cornell (dispersive SF10 sphere) | **0.05** | 35.5 % | 135.0 M | −7.7 % | −0.27 % | 1.21 % |
| Cornell (dispersive SF10 sphere) | 0.15 | 32.1 % | 136.0 M | −7.0 % | −0.12 % | 1.14 % |
| Cornell, all diffuse | off | 87.7 % | 112.6 M | −13.7 % | +0.08 % | 0.99 % |
| Cornell, all diffuse | **0.05** | 76.6 % | 114.2 M | −12.5 % | −0.02 % | 0.65 % |

Verification costs roughly a third of the speedup and buys back roughly three quarters of
the error — which is why it is on by default. The residual is concentrated **specular and
caustic** transport: `-radcache-audit` on the glass Cornell measures the *raw* cache at
−18.76 % ± 0.31 % per read, against **+2.38 % ± 0.07 %** for the same scene with the sphere
made diffuse — eight times the magnitude, and the opposite sign.
A cell whose update rays never happen to find the caustic cannot know it is missing it,
which is precisely the failure verification exists to catch.

**Every number above is exactly reproducible**, and that took a fix (0.190.2). A CPU render
is normally independent of how the progressive driver splits the sample budget into chunks,
because each sample is seeded from its own `(pixel, sample index)` — so the split is
invisible. The cache breaks that: it *advances* between chunks, so the boundaries become
part of the result, and the driver was choosing them by wall clock. Two identical
invocations therefore disagreed (40.1 % vs 41.4 % of consults terminated, 0.45 % rel-RMS
apart), quietly voiding the `-device cpu` determinism guarantee for precisely the renders
someone would check against a reference. Since 0.439.3 the cache keeps a schedule of its own:
it advances only where the render's absolute sample count reaches a boundary derived from the
sample target (1, 10, then an even split of the rest into 62), however the chunks fall, and it
folds each batch in in a fixed order. So a render with `-radcache` is bit-identical run to run,
at any thread count (`-t`), and when stopped and resumed to the same total (the checkpoint
carries the batch under way) -- while its chunks follow the clock as any render's do, so the
periodic writes, the live window and `-stop` land as often as without the cache. Renders
*without* the flag are unaffected. Under `-time` or `-forever` there is no target to split: the
cache then advances at every chunk's end, and the clock decides the image; `-noise` is a sample
count, and keeps the schedule.

The number of advances matters more than it looks, because it *is* the number of update
passes the table receives: at 65 the cache terminates ~36 % of consults, at 16 it manages 2.3 %,
and at 5 it terminates nothing at all while still paying for the update pass — **slower than
not caching**. Hence the schedule's 64. (The chunks no longer set it: `FTRACE_CHUNK_SPP=<n>`
changes how a fixed budget is cut, not where its cache advances.)

**The table survives `-checkpoint` / `-resume`** (0.190.3). It is written into the `.ftbuf`
sidecar as a sparse trailing section — occupied cells only, ~330 bytes each, so a Cornell box
adds 11 KB to a 1.3 MB file rather than the 82 MB a whole 262 144-cell table would be — and a
resumed render therefore continues **warm**. Since 0.439.5 it also carries each cell's slot, the
update pass's place in its rotation and the batch under way, so a render resumed to the same
total is the uninterrupted one, byte for byte. Measured at 200², resuming +512 spp on top of
1024: **68.4 %** of consults terminated and 65.9 M ray queries, against **24.9 %** and 70.5 M
resuming the identical film with the section stripped off. Beyond the speed, it removes a
subtler wart: a cold resume blended never-terminating (unbiased) samples with terminating
(biased) ones in a ratio decided by wherever you happened to stop, so the finished image's
bias depended on its interruption history.

The section carries its own guard covering everything a stored cell's contents depend on —
cell size, clipmap centre, spectral range, and the confidence gate — separately from the
film's scene/mode/resolution guard, so resuming with a different `-radcache-cell` discards
the *table* (with a message) and still resumes the *image*. The table is rehomed by key on
load, so growing `-radcache-cells` between runs keeps it. Older sidecars, and those written
without `-radcache`, simply have no section and load exactly as before. What this does *not*
buy is resume-equals-single-shot: the chunk schedule restarts, so the update passes still
fall in different places.

**When it does not help.** The cache pays only once its cells are resolved, and a cell is
resolved by the update pass, not by the image. On a scene whose visible surface area dwarfs
the table — `scenes/fur_creature.ftsl`, where 8.7 k cells try to cover a fur coat — 0.3 %
of consults terminate and the cache is simply neutral (at a fixed 128 spp it costs 210 k
extra ray queries out of 23.9 M, or 0.9 %). It is not a general speed switch; it is a win
on well-behaved diffuse interiors at a coarse cell size.

**Cell size is the dominant knob, and coarser is faster.** Cells tile a *surface*, so
halving the edge multiplies the cell count ~4× while dividing the consults-per-cell — and
so the rate at which a cell resolves — by the same factor. The default is automatic and is
a **pixel footprint**, not a fraction of the scene: the world size of a ~32-pixel square at
the distance the camera is actually looking. That makes the economics resolution-invariant
(4× the resolution gives 4× the cells *and* 4× the paths to fill them). `-radcache-cell`
overrides it.

See the [command-line reference](#command-line-reference) for the full flag list, and
`known-issues.md` for the limits worth knowing before you switch it on (it is CPU/mode-`R`
only, it has no cache in the scalar `radiance()` path, and it is **not** safe for animation
— cell contents depend on render order, so the residual error flickers between frames).
To reproduce or extend the numbers above, `tools/rcrun.sh <outbase> <scene> [flags]` runs
one measurement (minimised live window, clean `ftrace -stop` release, `[raystats]` echoed)
and `tools/pfmcmp.py ref.pfm test.pfm` produces the last three columns. Compare ray
queries rather than wall clock — repeat runs of an identical render on the development
machine varied 18.5 s / 25.8 s / 27.2 s.

### Backends & performance (`-device`, `-wavefront`)

- **`-device auto` (default, recommended).** Uses the GPU when a supported CUDA
  device is present *and* the render is one it can handle (forward modes
  `A`/`B`/`C` on a non-fluorescent scene, mode `D`'s BDPT megakernel, mode `R`'s
  backward megakernel — including the physical-lens camera — both layers of the
  mode-`P` composite, or mode `M`'s shared photon map with the direct density query
  on a pinhole scene); otherwise the CPU. Prints its choice.
- **`-device gpu` / `cpu`.** Force the backend. The GPU **falls back to the CPU**
  for the mode-`P` camera-side layer and for `R`/`D` scenes outside their GPU scope
  (spot/sun/collimated lights; GRIN media in mode `D` BDPT — mode `R` now runs fog, spectral
  **rainbow-phase** media, **GRIN gradient-index bending**, fluorescence, and constant *and*
  image-based env lights on the device), and for
  fluorescent/oversized-mix forward scenes (mode `M`'s `-pmfg` final gather now runs
  on the GPU too). Mode `D`'s GPU BDPT megakernel renders
  **all** participating media — haze, superposed, bounded, and heterogeneous
  `density`-field fog — directly on the device. Implicit surfaces / `isosurface`, **procedural patterns**, and
  **dielectric translucency** (frosting + Beer–Lambert colored-glass tint) are all
  GPU-accelerated now — the device sphere-traces the same field expressions, runs the
  same pattern VM, and threads the interior-absorption medium through both the forward
  and backward tracers. GPU **BDPT** (mode `D`) now threads the **per-hit surface point**
  (texcoords stored on each path vertex, reconstructed into a `Hit` for the connection
  BSDF) so textured/patterned/record-driven diffuse albedo & glossy reflect, per-hit
  glossy roughness + thin-film maps, mix blend masks, Beer–Lambert **colored-glass**
  interior absorption, **diffuse-transmit** (two-sided Lambertian — both lobes +
  back-hemisphere connections), and **frosted (rough) glass** (stochastic-delta lobe jitter
  by per-hit roughness) all render **on-device** with MIS-consistent densities — the GPU
  BDPT scope now matches the CPU BDPT for every *material* (no per-material fallback).
  (Fluorescence, layered stacks, and env/collimated lights aren't a GPU limitation — BDPT
  can't render them on *any* backend, so mode `D` refuses or drops to mode `B` for those
  scenes on both CPU and GPU; use mode B/P/R for them. **Spot and sun lights** render
  on-device in mode `D` since 0.126.0 and in mode `U` since 0.127.0 — the delta-emitter light
  subpath, the per-shape NEE connection geometry and the escaped-ray solar disc are all in the
  kernels, so a spot/sun scene no longer falls back in either bidirectional mode. GRIN media
  likewise keep an in-scope
  mode-`D` scene on the CPU; spectral **rainbow-phase** media now render on-device in mode `D`.) **Parametric records** (a
  material's slots driven by a per-hit driver sampling a named LUT bank — see *Parametric
  records* below) run on the **GPU forward, backward, and BDPT (`D`) tracers for both the
  reflect/albedo and roughness slots** (constant stop selectors bake into the device
  material; per-hit driven reflect uploads the record's baked LUT + driver program, and a
  driven scalar/roughness slot uploads each stop's compiled expression + driver — both
  sampled on-device by exact twins of the CPU sampler; mode `D`'s connection BSDF
  reconstructs the per-hit point to sample the driver). The fallback is automatic. `cpu`
  is fully deterministic and is used for reference/validation baselines — including under
  [`-radcache`](#radiance-cache--radcache--mode-r-cpu), which needed its own fix to keep
  that promise (the cache advances between chunks, so the wall-clock-adaptive chunk split
  became visible in the image; with the flag on, the split is derived from the sample target
  instead).
- **`-wavefront` vs. the default megakernel** (GPU forward renders only). Both run
  identical, exactly energy-conserving physics. The **megakernel** runs each
  photon's whole path in one thread and is usually fastest on **shallow, uniform
  scenes on a big GPU**. The **wavefront** splits the trace into coherent
  extend/shade passes over a persistent photon pool and wins on **divergent /
  deep-path scenes and smaller GPUs**. Their RNG streams differ, so their images
  match only to within Monte-Carlo noise.
- **`FTRACE_CHUNK_DEBUG` / `FTRACE_CHUNK_SPP` (diagnostics).** Progressive renders split
  the sample budget into chunks sized by wall clock, and the normal progress line reports
  only at chunk boundaries *and* only on a ~30 s log cadence — so a chunk whose line is
  throttled away merges into its neighbour, and two very differently priced samples read as
  one. `FTRACE_CHUNK_DEBUG=1` prints every chunk's size and wall time to **stderr**
  (`[chunk] …`), which is what you want the moment a frame costs more than it should;
  `FTRACE_CHUNK_SPP=<n>` pins the split instead of adapting it, so a measurement isn't at
  the mercy of the clock. In **mode `M`**'s shared-photon-map GPU gather the same variable
  reports per-**spp** cost, and `FTRACE_CHUNK_DEBUG=2` additionally reports every internal
  *slice* (sample range + samples/s), which exposes the per-scanline-band cost structure
  inside a single spp — on a scene with a dense participating-medium band the sky and the
  cloud can differ by more than 10x, and only the slice trace shows it.
- **`FTRACE_BVH_THREADS` (build thread cap, measurement).** `FTRACE_BVH_THREADS=<n>` caps the BVH
  build at `n` threads; unset or `0` uses the hardware count. For measuring the scaling curve — on
  `gallery_rain` the scene tree goes 1.87 s / 1.19 / 0.79 / 0.72 at 1 / 2 / 4 / 8 threads, and the
  `_fog_thick` beam tree 2.92 / 1.45 / 1.20 / 1.12 at 1 / 4 / 8 / 12. Note the two callers disagree
  about whether 12 threads beats 8, by about the size of the run-to-run variation, which is why the
  cap is left at hardware rather than tuned.

- **`FTRACE_BVH_VERIFY` (parallel-build correctness, debugging).** `FTRACE_BVH_VERIFY=1` makes every
  BVH build re-run itself **serially** and compare the two node arrays element by element,
  printing `[bvh-verify] ok: <prims> prims, <nodes> nodes identical` or a FAIL naming how many
  nodes differ. It roughly triples build time, so it is for verifying a change to the builder, not
  for normal use. It exists because `-checkbvhparallel` builds *synthetic* primitives, which do not
  reproduce what real scenes contain (degenerate centroids, coincident boxes, hair segments, split
  beams); this switch checks the trees an actual scene builds. Verified identical on
  `gallery_rain` (2.47 M prims), `fur_creature` (1.79 M), `gallery` (0.46 M) and the `_fog_thick`
  **beam** BVH (3.71 M), plus a 13-prim auxiliary tree.

- **`FTRACE_BVH_TIME` (acceleration-structure build cost).** `FTRACE_BVH_TIME=1` prints one
  `[bvh] <prims> -> <nodes> in <t> s, 1 thread (<n> MB of BuildPrim)` line for every BVH build
  costing more than 0.1 s. Off by default: a scene builds many small trees and the noise buries the
  one that matters. It exists because this cost is otherwise **invisible** — the build runs before
  the first pixel and no other line reports it, so it can only be inferred from wall clock, which on
  this machine varied 4.5x across one session and 2x even idle whenever another render was
  competing. Pair it with `-parseonly`, which loads and builds without rendering, for a clean
  reading. Measured with it (idle, 2026-09-13): `gallery_rain` 2.47 M prims → **2.33 s**,
  `fur_creature` 1.79 M → **1.34 s**, `gallery` 0.46 M → **0.35 s** — roughly 0.9 µs per primitive,
  scaling linearly. **Parallelised in v0.292.0** (see `-checkbvhparallel`), for **~3.0x on both
  callers** with the node array proven identical to the serial one. Measured paired — alternating
  `FTRACE_BVH_THREADS=1` and `=12` within each repetition and discarding a warm-up run, because
  this machine drifts 10-20 % between sittings and absolute build times are not comparable across
  them: scene BVH **2.32 s -> 0.76 s (3.06x)**, beam BVH **3.50 s -> 1.16 s (3.01x)**, each the
  mean of three repetitions agreeing to within 8 %. The beam BVH is the caller that matters — it
  is rebuilt **every epoch** on any mode-M render that is not `-beamfreeze`, where the scene BVH
  is built once.

- **`FTRACE_RTCORES_*` (mode `R` on the RT cores, diagnostics).** `FTRACE_RTCORES_DEBUG=1` (or any word but
  a number) puts OptiX's log on stderr and prints the register budget, each direct callable's stack frame and the
  programs' own (raygen, hit, callables'), the pipeline's stack a thread and what its launches reserve a thread (the stack and, beside it, the module's
  largest frame), and what each family's first launch took of the card's memory, warning where that is more than
  it is weighed at; `=2` also raises OptiX's stack-overflow and trace-depth exceptions, which
  changes the compiled code; `=3` also turns on OptiX's validation mode, which checks every call and launch
  (slow) and may say why a module or pipeline is refused. `FTRACE_RTCORES_NOCACHE=1` skips the driver's disk cache (a compile timed, and
  OptiX's log then holds each program's own frame and spills); `FTRACE_RTCORES_ONETHREAD=1` runs the compile's
  tasks on one thread. `FTRACE_RTCORES_MAXREG=<n>` compiles the programs to `n` registers a thread (`0`:
  OptiX's own 128) in place of the budget, 176 (160 for the BDPT programs for motion; measured on an RTX 4090),
  to measure another card: the
  render's time steps sharply with it (on the 4090, 128 took 20 % more time than 176 on
  `scenes/rtbench_meshes.ftsl`, 160 12 %, 192 the same). A new budget compiles anew (about two minutes),
  once. `FTRACE_RTCORES_MOTION=1` renders any scene with the programs for motion, which a moving scene alone
  takes otherwise (on the 4090 they cost a still scene up to 2.5 %). `FTRACE_RTCORES_MOTION_SOFTWARE=1` leaves
  everything that moves to the movers' software test, as before 0.469.0, rather than OptiX's motion transforms, to
  measure what they gain; under `FTRACE_RTCORES_DEBUG` a build says how it carried the scene's motion (`[rtcores]
  motion: ...`). `FTRACE_RTCORES_JLIGHT=0` keeps mode `J`'s
  device light pass on its CUDA kernel where its samples take the RT cores, so the two routes merge against one
  surface map (`tools/check_rtcores.py` compares the samples' routes so).
- **`FTRACE_JDEVLIGHT` / `FTRACE_JBAND` (mode `J` light-side diagnostics).**
  The default is `FTRACE_JDEVLIGHT=3` — the device surface light pass, redrawn every few samples:
  each realization covers a block of the call's samples as long as keeps its light pass at about
  a tenth of their camera work, counted on the device from the call's first sample, so which
  samples meet which map repeats run to run (since 0.438.0; under `-beamepochs`, one a sample). `0` is `-jhostlight`; **`1`** traces the map on the device but
  redraws it only once per epoch, which is the arm every measurement in `known-issues.md` was
  taken against; **`2`** adds a `[jdevcmp]` dump comparing the host-traced and device-traced maps
  field by field (means, medians, p99.9, max, the `gateC1` fraction and the `vert` histogram),
  which is a far stronger test of the deposit than any image comparison — two ~49 000-sample
  draws of one distribution agree to ~1/sqrt(N), while a transcription error is gross there;
  **`4`** is the default arm (`3`) *plus* that dump, which exists so the dump's own cost can be
  A/B'd inside one binary. **These are named arms, not a verbosity ladder** — a higher number
  does not imply the ones below it, and 0.272.6 fixed a bug where the dump's `>= 2` gate swept
  the `3` default into the diagnostic arm the moment the default moved from `1` to `3`, so every
  shipped mode-`J` render was running the comparison once per light-side epoch.
  The tenth is about the share four redraws a chunk took when that split was measured best (k=16
  was worse than k=4: more realizations cost camera samples). `FTRACE_JBAND=1` redraws per wavefront
  band instead, which is the only axis left once a frame is down to one sample per chunk — it
  works and is free, but bought nothing measurable on the scene that motivated it, and it makes
  pixels within one frame gather from different realizations, so it is **off by default**.
- **`-tanglegate <pct>` (mode `M`, host and device; `FTRACE_GAREJECT` is the same channel).**
  Suppress the `-gatherarea` footprint correction for a gather whose probes **REJECT** at least
  `pct` percent of their hits on the 60-degree normal test. That is the dense-fur signature —
  geometry is present but facing every which way — and there the correction has the **wrong sign**,
  reading a packed coat too bright because the probe sees only the nearest layer while the query
  gathers from the whole ball. **ON BY DEFAULT AT 30 since v0.274.0**; `-tanglegate 0` restores the
  pre-0.274.0 estimator exactly.

  **`30` is the measured knee** — at the default `M = 8`, `15` and `25` are the *same* gate
  (`nRej >= 2`), and the distinct thresholds are ~30 (`>= 3`) and ~40 (`>= 4`). On `gallery_rain`
  it takes **17.7 ± 2.2 points** off the fur overfill (~8 sigma over four realizations) while its
  collateral on `alice_hair`, `alice_dress`, `cap_gyroid` and the flat-ground null each sits at or
  below ~1 point. Host and device agree on the fur to **0.4 points**. On pure truncation
  (`scenes/_ga_strip.ftsl`) it moves the frame **+0.047 %**, about a thousandth of the correction's
  own magnitude there, so it cannot quietly undo the case the correction exists for.

  **It is not a replacement for `-gatherarea 0` on a fur-dominated scene**, which reads +11.8 %
  against the gate's ~+45 %: the gate only declines to make the overfill worse, it does not measure
  the overfilled area. Its value is on **mixed** scenes, where cloth and hair need the correction
  and fur must not be wrecked by it.

  **Measuring these arms — the rig bites harder than the effect.** Put every arm in ONE batch on
  ONE binary at **fixed `-spp`**, and pass **`-beamfreeze`**. A `-time` budget varies the sample
  count by ~15 % run to run, which moves the 27-pixel `alice_hair` ROI by 17 points; the
  wall-clock-driven light-side refresh makes two identical `-spp 64` commands differ on ~57 % of
  their floats; and mode `M`'s realization diverges completely across builds, so arms from
  different binaries are never comparable.

- **`FTRACE_GADIAG=1` (diagnostic, mode `M`).** Per-material tally of *why* a `-gatherarea`
  footprint probe contributed nothing: **MISS** (the disc overhangs empty space — truncation) or
  **REJECT** (geometry is there but faces outside the 60 degree cone — a tangle). The shipped
  estimator adds zero in both cases and so cannot tell them apart, which is what makes the
  correction right on cloth and hair and wrong on dense fur. Measured on `gallery_rain`, the split
  separates the two by 5-10x — flat ground 0.0 % reject, fur 17-19 %, the truncation extreme 6 %
  against 76 % miss. Off by default and bit-identical when off. See `known-issues.md` →
  `M-GATHERAREA`.
- **`FTRACE_LOADSTATS=1` (diagnostic).** Prints one `[loadstats]` line after the scene loads,
  splitting the cost into **parse** (source text → block tree), **assets** (mesh files read and
  parsed from disk, with the part spent **decoding textures** for imported materials called out
  separately), **accel** (BVH construction), and **other** — the last being a *remainder*,
  not a measured phase, covering fur grooms, isosurface polygonisation, medium voxelisation and
  pattern/SDF bakes. `assets` and `accel` are timed where the work happens rather than by
  subtraction, so only `other` carries the error of the rest. Useful when a scene takes longer
  to open than to render. With it enabled each glTF asset also reports its own line, split into
  image decode and spectral fit, which is what localises a slow load to one file. A second
  line breaks those down further: **accel** into the scene build's instanced-asset BLASes, its
  world BVH, its primitives' **near data** (each small feature's neighbours, for the ray offset)
  and the rest of the build; **other** into fur growth, `texture` blocks, the deferred bakes (sdf
  fields, media) and the settle, with what is left. `FTRACE_LOADSTATS=2` also prints the time of
  every pass of the build. On `gallery_rain` (0.473.9, warm: some 22 s) the near data of its 16 M
  hair segments is the largest single part (9.3 s), then the mesh files, parsing an 8 MB included
  file of hair guides (3.1 s) and the world BVH (2.9 s). In a `-serve` server a third line reports
  its frame cache: the frame's hits and misses, and what the cache holds (see `-serve`).
- **`FTRACE_CACHE_VERIFY=1` (diagnostic, `-serve`).** Makes every product the frame cache holds
  afresh as well, and compares the two; a difference prints `[framecache] VERIFY FAILED: …` (a cache key
  that misses one of its inputs: a bug), and the `[loadstats]` frame-cache line adds `verified N hit(s),
  M FAILED`. The frame renders from what it made, so it costs the cache's savings and changes nothing.
- **`FTRACE_MSTATS=1` (diagnostic, mode `M`).** Prints one `[mstats]` line at the end of the render
  splitting the camera gather into the **surface density estimate** and the **beam gather**, with the
  call counts and the beam share. Thread-seconds, so on N threads the two sum to more than the wall
  clock. This is the measurement that sizes a volumetric cache: on `gallery_rain` 81 % of the gather
  is beams (see **VOLCACHE** in `known-issues.md`).
- **`FTRACE_NOBOWGPU=1` (diagnostic, mode `M` on the GPU).** Turns off the device's gather-time
  spectral fold, so a rainbow beam is demoted to its monochromatic `CIE(λ)` record the way it was
  before 0.264.0. The A/B control for that fold; on `gallery_rain` the fold changes 63 % of pixels and
  is ~10 % faster.
- **`-checklayered` (self-test, no scene).** Eight unit tests for the stochastic layered BSDF
  (`src/layered.h`), run as pure math with no scene, camera or film. `eta=1` must reduce to the
  bare body; a white body under a clear coat must return albedo exactly 1 (light can be delayed by
  total internal reflection, never destroyed); a MIRROR body has no TIR series at all and must hit
  the closed form `F + (1-F)^2 a / (1 - F a)`; the `f` estimator integrated against cosine must
  reproduce the albedo the sampler produces (this is what pins the refraction Jacobian); `f` must
  be reciprocal; and a LAMBERTIAN body must reproduce the shipped analytic `coatedAlbedo` to
  within noise, which is the control proving the new model generalises the old rather than
  replacing it. Measured: 0.000 %, 0.0000, 0.6362 vs 0.6364, 0.5520 vs 0.5511, 0.19911 vs 0.19955,
  0.3970 vs 0.3968. A GLOSSY (GGX) body's escape moments must reproduce its own walk's albedo at
  roughness 0.25 and 0.8 and three incidences, within 1 % (measured 0.24 %): they take the lobe's
  draw weights, which follow the exit angle (moments that counted each escape as 1 missed by up to
  24 %). The last builds a `Scene`, runs the loader's own `finalizeLayeredCoats`
  and reads back what shading would see, because the first six prove the model and none of them
  proves it is *reached* — which is exactly how this failed once, with a correct model, correct
  scene wiring, and a render that was byte-identical to the analytic one because only the host
  had been taught the new path.
- **`-checkggx` (self-test, no scene).** Six unit tests for the glossy lobe (`src/ggx.h`, GGX), as
  pure math about a tilted normal at three roughnesses and three arrivals, on the single-scattering
  lobe and on the lobe with its multiple scattering: `f(a, b) == f(b, a)` (reciprocity); a draw's
  weight equals `f cos / pdf` (the factor a walk takes is the one the evaluator and the density
  imply); the sampler draws its own pdf (three moments of the drawn direction against a quadrature of
  the pdf, within 5 standard errors -- what MIS rests on); the mean weight equals the quadrature of
  `f cos`, never above 1 for single scattering and within 1.5 % of 1 with the multiple scattering
  (the white furnace; measured 0.07 %), and so on polished lobes (roughness 0.01-0.06) met down to
  88.6 degrees, where their single scattering dips within a cosine of about alpha (measured 0.4 %);
  at the least roughness 99 % of the draws lie within 0.05 rad of the mirror, which `u1 = 1` returns
  exactly (mode W's sample 0), weighed by the lobe's albedo (1 with the multiple scattering, E(cos)
  without), and a roughness past 2 is held there; and the multiple scattering's own draw has a
  density that integrates to 1 and a weight whose mean is `1 - E` and whose relative second moment
  stays under 1.1 wherever that branch carries energy (measured 1.004; a cosine draw's weight reached
  20 on a near-mirror lobe met at grazing).
- **`FTRACE_SPECMEDIA=0` (diagnostic, participating media).** Forces the **scalar** transmittance
  tier on a coloured medium — one walk at one wavelength, applied to every wavelength — which is the
  pre-0.322.0 behaviour exactly, and so is the A/B control for the three-tier spectral
  transmittance. On a coloured heterogeneous blob in front of a lit wall it takes the channel spread
  against a converged mode `D` from 2.0 % to **110 %**. Note what it does *not* move: a directly
  viewed emitter seen through the same fog is unchanged, because that path samples one wavelength
  end to end and was never biased. The error is only visible where a camera segment's transmittance
  scales a sum over photons of many wavelengths, i.e. a surface gathered from the photon map. See
  `tools/specmedia_rig.py` and **SPECTRAL MEDIA** in `known-issues.md`.
- **`FTRACE_NOWAVEFRONT=1` (diagnostic, mode `J` on the GPU).** Since 0.261.0 mode `J`'s device
  camera pass runs its beam gather as a *wavefront* — segments are queued, candidates are
  enumerated one thread per segment, and evaluated one thread per candidate — instead of one
  thread per camera path doing everything inline, which was warp-divergent (measured 11× more
  spp at equal time on `_fog_thick`). Both paths are the same estimator summed in a different
  order. Setting this forces the old inline gather, which is the A/B control for any parity
  question; the render reports its queue use in a `[gpu] mode J wavefront gather:` line and where its
  seconds went — GPU time of the walk, the beam-hit search, the hit evaluation and the point merges' gather, and the host gaps
  between waves — in a `[gpu] mode J wave loop:` line. `FTRACE_WAVE_DEBUG=1` prints one `[wave]` line per
  wave (paths, segments, segments gathered inline, hits, resume passes, and the three kernel
  times) for finer diagnosis. `FTRACE_WFHITCAP=<n>` shrinks the hit queue (default 2^25 hits) so an
  ordinary scene takes resume passes; `tools/check_wf_resume.py` uses it to show they change nothing.
- **`FTRACE_NOSURFWF=1` (diagnostic, mode `J` on the GPU).** Since 0.437.0 the surface point merges
  (`-jsurf`) are queued too: each camera vertex's gather goes to a kernel that gathers it with a whole
  warp, its photons across the lanes, instead of one thread per path doing it inline -- where a warp
  kept 2.3 of its 32 threads busy. The film gets the same terms as from the inline gather, summed in
  another order. Measured on `_fog_cornell`'s surface merges at 640x480: 378 -> 219 ms of GPU time
  a sample (1.7x). Setting this forces the inline gather (the A/B control). The render reports the
  queue's use and the gather's GPU time in a `[gpu] mode J point merges:` line, and with beams the
  gather's time in the `[gpu] mode J wave loop:` line too; like the wavefront gather's lines, they
  cover the frame's first light-side epoch. `FTRACE_WAVE_DEBUG=1` prints a `[wave]` line a wave
  with its point-merge sites and how many the full queue turned away, with or without beams.
  `FTRACE_SURFWFCAP=<n>` shrinks the queue to `n` requests (at least 16) and lets a wave go down
  to 256 paths, so a small frame takes several waves, or with a tiny `n` turns sites away to the
  inline gather; `tools/check_surf_wavefront.py` uses both, and requires the same image every way
  and waves the queue holds.
- **`FTRACE_NOVCMWF=1` (diagnostic, mode `U` on the GPU).** Since 0.450.0 mode `U`'s merges are
  queued as mode `J`'s point merges are: each camera vertex's merge goes to a kernel that gathers it
  with a whole warp, its light vertices across the lanes, instead of the thread that reached it
  weighing them one after another while the warp's other paths waited at other depths; a site with
  at most 32 light vertices in reach is still merged where it was found. The image gets the same
  terms, summed in another order. Measured on `_merge_glossy_bowl` at `-max-bounce 24`: 64 passes
  at 96x72 at five times its merge radius (`-pmradius 0.05`) 62.5 -> 7.4 s (the CPU 9.5), and 8
  passes at 640x480 at its own radius 204 -> 50 s (the CPU 204). Setting this forces the inline
  merge (the A/B control). The render reports the queue's use and the gather's GPU time in a `mode U
  merges:` line at its end, `inline` there counting the sites the full queue turned away.
  `FTRACE_WAVE_DEBUG=1` prints a `[wave] U` line a wave, with its sites and how many the full queue
  turned away: a pass's pixels are split into waves whose sites the queue holds, sized by where the
  last pass found its sites. `FTRACE_VCMWFCAP=<n>` shrinks the queue to `n` requests (at least 16,
  and below what it would hold) and lets a wave go down to 256 paths, so a small frame takes several
  waves, or with a tiny `n` turns sites away to the inline merge; `tools/check_vcm_wavefront.py`
  uses both, and requires the same image every way and waves that hold their sites.
- **`FTRACE_NOSPHQ=1` (diagnostic, mode `B` on the GPU).** Since 0.450.44 mode `B`'s connections
  through a glass sphere are queued, and since 0.465.0 its connections off a mirror sphere and a mirror
  plane too: each photon vertex's connection goes to a kernel of its own that runs a warp's connections
  together, after each wave of photons, instead of the photon's thread making it while the warp's other
  photons waited (a camera that moves under a blur gives each request its own copy of the camera as posed).
  The image gets the same terms, summed in another order -- under per-photon seeding
  (`FTRACE_GPU_PHOTONSEED=1`) the same image, to rounding: a connection draws (a medium's
  transmittance) from a stream of its own, queued or not. A render that queues seeds each photon from
  its index, as `FTRACE_GPU_PHOTONSEED=1` does, so its image does not depend on how its photons were
  split into waves.
  Measured on check_ball_images' glass ball seen from outside, 5e6 photons: 9.2 -> 2.9 s (the CPU's 32
  threads 11.7 s). The queue holds up to 2^19 connections (an eighth of the memory free beside the
  photon kernel's stacks, if less), so a shared flight of dozens of cameras, which asks far more a
  photon, connects most of them inline. Setting this forces the inline connection on the CUDA kernel (the
  A/B control); the RT cores' route (`-rtcores`), whose programs connect nothing inline, always queues, and
  traces a wave whose queue turned connections away again for them.
  `FTRACE_WAVE_DEBUG=1` prints a `[wave] B connections` line a wave: its photons, the connections they
  asked for and those queued, and those the full queue turned away to the inline connection (the CUDA
  kernel) or the rounds of the wave's replay (the RT cores); `FTRACE_SPHQCAP=<n>` (at least 16, below the
  queue's own size; otherwise ignored) shrinks the queue to `n` requests, so a render takes many waves and
  turns some away. `tools/check_sphere_queue.py` uses all three, and `tools/check_rtcores.py` the last two.
- **`FTRACE_MERGE_TABLE=<k>` (diagnostic, modes `U`, `J`, `M`, `S`).** The merge maps -- mode
  `U`'s light vertices, mode `J`'s surface photons, the photon map of modes `M` and `S` -- bin their
  points in a hashed lattice whose table holds about two buckets a point; this holds its slots to
  at most `k` (`1` leaves one block of 27 buckets that every block shares). A merge
  never reads a bucket twice, so the merges are the same at any table size: the CPU's renders are
  byte-identical, the GPU's equal to rounding, and `tools/check_merge_table.py` requires both. Mode
  `M`'s automatic radius samples the map's cells, not its buckets, so it stays put too (since
  0.450.27); mode `J` paces its light-side redraws by the work it counts, which a small table's
  strays raise (hold it with `-beamfreeze`).
- **`FTRACE_JEPOCHKEEP=<k>` (diagnostic, mode `J` flights).** Keeps at most `k` of a batch's
  `-beamepochs` realizations, so its later frames re-trace the rest as a batch too large to keep
  them would; `tools/check_jbeams.py` uses it to show such an epoch is traced as epoch 0 was.
- **`FTRACE_JBEAMDOMAIN=<scale>` (diagnostic, mode `J`).** Mode `J`'s beams in an unbounded medium
  end at the scene's *beam domain*, a sphere about the scene's centre of 8 times its radius, widened
  where a blur's movers stray further to hold their sweep (0.434.40-41), and its MIS weights count a
  beam merge in such a medium only inside it, leaving the haze outside to the connections, as in
  mode `D`. This sets the 8 (a value it cannot read is reported and ignored). The image's
  expectation does not depend on it beyond the merges' own blur at the domain's surface, only its
  noise and its cost; `tools/check_haze_domain.py` renders a domain of half the scene's radius to
  show it.
- **`FTRACE_WFSTRAT=1` (diagnostic, mode `J` on the GPU).** Orders the wavefront gather’s waves as
  stratified samples of the whole image (32-pixel runs permuted by a golden-ratio stride) instead of
  horizontal bands. It makes the adaptive wave size exact — on `_fog_cornell` it cuts the
  hits that overflow the queue from 59 M to 8.4 M at 256² / 60 s — but it costs about 7 % of the paths on
  `_fog_thick`, because a stratified wave is as heterogeneous as the image allows and the beam-tree
  walk diverges across a warp, while an overflowing band costs only a resume pass, so bands
  are the default. The image is the same either way (per-pixel sample streams
  are seeded by pixel); this is the A/B for the ordering itself.
- **`FTRACE_ONLY_ST="s,t"` (GPU modes `D`/`J`, diagnostic, 0.385.0).** Accumulates only the one
  BDPT connection strategy `(s,t)` — its MIS-weighted contribution — so two builds or two
  backends can be compared strategy by strategy instead of frame by frame. A frame-level
  disagreement says *that* two estimators differ; this says *where*: it is how the FP32 device
  build's hair error was traced to the strategies that continue off a fiber (the first connection,
  which leaves no strand, agreed). The strategies sum to the full image. Prints a `[diag]` line.
- **`FTRACE_DEVICE_PROBE=1` (diagnostic, 0.385.0).** Before rendering, the GPU reports the
  `sizeof` of every struct the host uploads and the value of every math function the device code
  calls (float and double, edge inputs included), next to the host's own, and prints every
  disagreement. nvcc compiles the device half against the *host* compiler's headers, so a
  toolchain change can break the GPU alone with no CUDA error and a plausible image — VS 2026's
  `copysign` did exactly that. `python tools/check_device_probe.py` wraps it as a pass/fail
  check, and `build.bat` runs it after every build.
- **`FTRACE_EXIT_DEBUG=1` (diagnostic, 0.467.1).** Says at the end of a render how long the thread that
  watches for `ftrace -stop` took to end (`[exit] the -stop watcher ended in ... ms`): under a millisecond,
  where it once waited out up to a quarter second of sleep on every process. `python tools/check_exit_wait.py`
  wraps it as a pass/fail check.
- **`FTRACE_J_HALF` / `FTRACE_BEAM_DIAG` (mode-J diagnostics).** Mode `J` combines BDPT
  connections with the beam×ray merge, and when its image comes out at the wrong brightness
  the two halves are indistinguishable from the outside — a broken MIS weight and a beam map
  that simply isn't where the camera is looking both read as "uniformly too dark".
  `FTRACE_J_HALF=connections` / `=merges` renders **one half of the estimator, MIS weights
  and all**. Neither half is a correct image alone, but because the RNG is re-seeded per
  (pixel, sample) — so suppressing one half cannot perturb the other's stream — the two
  **sum to exactly the full mode-J image**, which attributes a whole-frame energy error to
  one half or the other in two renders. `=merges-raw` additionally forces the merge weight
  to 1, giving the unweighted BB1D estimator: if `merges` and `merges-raw` are *both* zero
  the weight is exonerated, and the beam map itself is the problem.
  `FTRACE_BEAM_DIAG=1` then says why, tallying to **stderr** what the beam×ray query
  actually saw — how many beams the BVH handed to `closestApproach`, which of its four
  geometric rejections (parallel / t-range / s-range / radius) consumed them, the closest
  approach ever seen as a multiple of the kernel radius, and which of the gather's own tests
  (bad medium, σ_s ≤ 0, phase ≤ 0, weight ≤ 0, transmittance ≤ 0) dropped the survivors.
  Since 0.278.2 it also reports **what share of those candidates are chords of scattering
  order ≥ 2** — the fraction of the beam gather's work a volume cache could displace. Measured:
  43.5 % on `gallery_rain`, 68.9 / 81.0 / 83.2 % across a σ_t 2 / 6 / 20 sweep, tracking the
  scattering-order histogram on the beam-map line to within ~3 points. See known-issues.md →
  VOLCACHE, which also explains why `-beams-order 1` cannot be used to measure this.
  Since 0.480.0 it also times, on stdout, the order a GPU mode-M beam pass puts its chords in, which
  `-beamcount`'s trim walks (`[beams] ordered N chords in X ms, then trimmed them to K`, or `kept all
  N` where nothing is trimmed).
  Both are off unless set, and cost nothing when off. This pair is what found the
  `sceneRadius` beam-truncation bug — see known-issues.md → J-SCENERADIUS.

---

## Cameras

Defined with a `camera "name" { … }` block (or the built-in scene camera).

**Basics:** `eye`, `look_at`, `up`, `fov_y`, `mode`, and a `film { res N M … }`
block. Film size can be a preset **format** — `full-frame`, `aps-c`,
`micro-four-thirds`, `super35`, `medium-format`, `6x6`, `6x7`, `large-format`,
`4x5`, `8x10` — or an explicit `size W H` in millimetres.

**Camera archetype presets** (`preset <name>`): one line that fills in a
physically-plausible **sensor size + focal length + f-number** for a real camera
*type*, exactly like `material { preset gold }`. It runs *before* the block's own
knobs, so any dial (`lens`, `fstop`, `film { size }`, …) written afterward
overrides it. A single preset serves both worlds — in the finite-lens catch modes
(`A`/`C`) the sensor + focal + f-stop give real depth of field, while in the
pinhole/backward modes (`R`/`B`/`U`) the same numbers set the correct field of view
and the aperture simply collapses to a point (no DOF). Available archetypes:

| `preset` | Sensor | Focal | f-stop | Character |
|---|---|---|---|---|
| `cinema` | Super35 (24.6×13.8 mm) | 35 mm | f/2.1 | Blackmagic-style cine; shallow, filmic |
| `pocket` | 1″ (13.2×8.8 mm) | 8.8 mm | f/4 | RX0-style compact; wide, deep DOF |
| `portable` | full-frame (36×24 mm) | 35 mm | f/1.8 | mirrorless with a bright prime |
| `vintage` | 35 mm film (36×24 mm) | 50 mm | f/3.5 | folding rangefinder normal |
| `vintage-slr` | 35 mm film (36×24 mm) | 50 mm | f/1.4 | classic fast fifty |

```ftsl
camera "cine" {
    preset cinema          # Super35, 35mm, T2.1 — DOF in mode A/C, right FOV in R/B/U
    eye 0 0.7 3   look_at 0 0.5 0   up 0 1 0
    focus 3
    # fstop 4              # ← would override the preset's f/2.1 if uncommented
    film { res 512 512 }
}
```

**Projections** (`projection …`): `rectilinear` (default perspective),
`equidistant` and `equisolid` fisheye, `stereographic` ("little planet"), and
`orthographic`. These are analytic remaps available in the forward pinhole mode.

**Analytic depth of field:** `aperture`, `focus`, `lens` (focal length, mm),
`fstop`, and `zoom` give a thin-lens camera with a real focus plane and bokeh.
This is the **fast, approximate** option: an ideal paraxial thin lens with a
circular aperture, evaluated analytically, so it runs in the forward modes (`B`
splat / `C` catch) with no per-element ray tracing. It gives correct focus-plane
placement and blur size but **no optical aberrations** (no spherical/chromatic
aberration, distortion, or field curvature) and a perfectly circular bokeh.

**Analytic projections** (fisheye/panoramic/orthographic, above) are likewise a
cheap closed-form remap in the forward pinhole mode — a true wide field of view
with none of the aberration or vignetting a real objective would add.

**Physical (realistic) lens** — `lens { … }`:

A camera can carry a real **lens prescription**: a stack of spherical/planar
glass interfaces plus an aperture stop. The backward tracer samples a film point
and a point on the rear element and traces the ray *through the actual glass*
(per-wavelength Snell refraction), so **depth of field, distortion, spherical &
chromatic aberration, field curvature and vignetting all emerge from the
geometry** — no thin-lens approximation. Light tracing goes the other way through the
same glass: from a scene point to a sampled point on the front element, then through
every element onto the sensor (Hanika & Dachsbacher 2014, "Efficient Monte Carlo rendering
with realistic lenses"). So a physical lens renders in mode `R` (backward), in the forward
modes `A` and `B` (one splat through the lens: the two give identical images, so render
either) and `C` (catches what flies through it), in
mode `D` and `J` (camera rays out through it, the light image into it), and in `V`; mode
`P` routes to `D` or `R`, and modes `M`, `S`, `U` render it in `R`: their photon gathers sum
light of every wavelength at the point one camera ray found, which is exact only while that
point is the same for every wavelength, and a dispersive lens puts each wavelength somewhere
else, so they would average its colour fringes into grey. A lens camera nobody
chose a mode for (no `-mode`, no camera `mode`, no scene `mode`/`default_mode`) renders in
`R`, since a forward splat cannot image a mirror seen directly through the glass. All of
these agree on the absolute image scale; `-checklens` checks the forward tracing against
the backward camera, and `python tools/check_physlens.py` renders the same lens scenes in
`R`, `A`, `B`, `C`, `D` and `J` on the CPU and GPU and compares them region by region
(`--only published,fog,...` runs some of its sections; a full run is about 50 minutes).

```ftsl
camera "real" {
    eye 0 0.55 -1.6   look_at 0 0.35 2.4   up 0 1 0
    focus 2.4
    film { res 512 512   format full-frame }
    lens {
        preset achromat   # singlet | biconvex | achromat | doublet | dgauss | telephoto | wide | fisheye
        focal 50          # mm (default: the fov_y's for singlet/achromat, the design's own for the rest)
        fstop 2.8         #    (default: 2.8 for singlet/achromat, the design's full opening for the rest)
    }
}
```

- **Presets** are physically derived (lensmaker equation for the singlet, Abbe-number
  power split for the achromatic doublet), so focal length and colour correction are
  correct by construction; render-time dispersion uses real Sellmeier glass indices. Each
  comes out at exactly the `focal` and `fstop` asked for: its elements are thick enough to
  keep a real edge at their clear aperture, the whole lens is scaled to the focal length
  (the lensmaker and power-split formulas are thin-lens ones), and the stop is sized so the
  widest beam parallel to the axis that gets through is exactly `focal / fstop` across. That
  beam is the real entrance pupil: the f-number lens designers quote, and the one exposure
  follows. The paraxial pupil, which ftrace sized the stop by before 0.398.0, misjudges it by
  the pupil's own aberration -- up to 4% for the published lenses below at full opening, 1.7%
  for a 50 mm f/2.8 achromat, which now lets in 3.4% more light. Before 0.397.1 the
  achromat's crown was thinner than its curves needed, its faces crossing inside the aperture
  (a 50 mm "f/2.8" worked at about f/3.35, and longer or faster ones worse), and focal
  lengths were off by about half a per cent. A fast simple lens may let in no f/`fstop` beam
  at any stop size (its own aberration bends the rim rays out); its stop then keeps the
  paraxial size, and when the beam that really gets through is more than 2% off the f-number
  asked for, the log says what it is. These two take their focal length from `focal`, else
  the camera's `fov_y`. Only the singlet takes `glass <name>` (BK7 by default); the log says
  so if another preset is given one.
- **Real prescriptions** -- `dgauss`, `telephoto`, `wide`, `fisheye` -- are published lens
  designs from pbrt's lens files (each from Smith, *Modern Lens Design*), as published:

  | preset | design | as published |
  |---|---|---|
  | `dgauss` (`doublegauss`) | Tronnier's double Gauss: two meniscus groups round a central stop, the classic normal lens | 50.4 mm, f/2.02 |
  | `telephoto` (`tele`) | Sigler's super-achromat telephoto: a positive front group, the stop, a negative rear group -- shorter than its focal length | 249.6 mm, f/5.59 |
  | `wide` (`wideangle`) | Nakamura's wide-angle: a negative front meniscus ahead of the stop, the retrofocus layout | 22.0 mm, f/2.79 |
  | `fisheye` | Muller's fisheye: two strong negative menisci bend in light from nearly 80 degrees off axis, a 156-degree field | 9.99 mm, f/3.99 |

  (The f-numbers are the real beams', as above, and match what the designs are labelled:
  f/2, f/5.6, f/4. Paraxially they would read f/2.03, f/5.42, f/2.68 and f/3.95.)
  Each keeps its published size and full opening unless `focal` or `fstop` says otherwise
  (the camera's `fov_y`, `zoom`, `lens <mm>` or archetype `preset` do not size it; the log
  says so when one asks for another focal length);
  then it is scaled so its focal length is exactly `focal` and stopped down so it lets in
  exactly an f/`fstop` beam, but it opens no wider than its design (the log says so when
  asked more than 2% wider). The published prescriptions give each glass a single
  index, so these lenses bring their distortion, field curvature, vignetting and bokeh but
  no colour fringing. `scenes/realcam_dgauss.ftsl` pastes the double Gauss's rows as
  `surface` lines, and `scenes/realcam_fisheye.ftsl` looks through the fisheye. Before
  0.398.0 `telephoto` and `wide` were achromats at 135 and 28 mm (`preset achromat focal
  135` is that lens), and `dgauss` given no `focal` or `fstop` took the camera's `fov_y`
  focal length and f/2.8, where it now keeps its own 50.4 mm and opens fully (f/2.02,
  about twice the light): give it `fstop 2.8` for the old exposure.
- Or paste an **arbitrary real prescription** as repeated
  `surface <radius_mm> <thickness_mm> <ior> <semi_aperture_mm> [stop]` lines, front
  (scene side) to rear, in the convention prescriptions are published in (pbrt lens files,
  Zemax tables, patents): a radius is positive when its centre of curvature lies on the
  sensor side, so a front element convex toward the scene has a positive radius, and 0 is
  planar. `thickness` is the gap to the next surface (the last one's to the sensor, which
  autofocus then moves); `ior` is a number, at least 1 (0 means air, as pbrt writes its stop rows), or a
  glass name in quotes (`"BK7"`: an unquoted word ends the line's values, so it would cut the
  surface short); `stop` marks the aperture stop. A pbrt lens file's rows paste in directly
  once its aperture *diameters* are halved. Before 0.394.3 radii were read with the opposite
  sign, which turned a pasted prescription into a different lens.

**Analytic vs. simulated — the tradeoff:** the physical lens is the **accurate but
slower** option. It captures real optical behaviour the thin lens cannot
(aberrations, distortion, field curvature, natural vignetting, dispersion-driven
colour fringing, and aperture-shaped bokeh), but it traces every camera ray
through the glass stack, so it is more expensive per sample than the analytic thin
lens. It **runs on the GPU** in every mode that forms its image (the device traces the
glass stack in double precision for light coming in, since a scene point metres away is
too far for single precision at the lens's millimetre scale), so within the GPU-supported
scope it is still fast. Reach for the
analytic lens/projection when you want speed and a clean ideal image, and the physical
lens when you want a specific real objective's look.

*Current limits:* a forward splat cannot image a mirror or glass seen directly through
the lens (as with the thin lens, those pixels need `R`, `D` or `P`), and the analytic mirror
and glass-sphere connections of mode `B` are pinhole-only, so they are skipped for a
physical lens. The directly seen sky and sun are imaged through the lens in `A` and `B`
too, by camera rays averaged over each pixel, the pupil and the visible band; their count
grows with the photon budget (a quarter of the photons per pixel, 64 to 4096), so the sky
converges with the render. Light entering the lens is aimed at the aperture stop: at startup
each lens camera traces a table (`[lens] ... pupil table ...` in the log, tens of
milliseconds) of where, on the plane of the stop's image, the rays that reach the film cross,
binned by how far off axis and how far away the scene point is. The forward modes then draw
each vertex's ray through that region instead of anywhere on the front element, so a lens
whose front element is much wider than the beam its stop admits (a fast wide-angle, or any
lens stopped down) wastes no samples on glass the beam never crosses, and a vertex outside the
field of view costs a table lookup instead of a trace through the glass (all but one time in
512: see below). Where aiming would
not pay (the stop already fills the front element, as in the presets near the axis) a bin
keeps the uniform front-element sampling. Camera rays are aimed the same way from the other
side: mode `R`, and the camera half of `D` and `J`, used to pick where each ray leaves the
film anywhere on the rear element, of which a stopped-down beam uses a few per cent (5% for a
50 mm double Gauss at f/8); a second table, binned by distance from the sensor's centre, holds
where on the exit pupil's plane the rays that get out of the lens cross, and camera rays are
drawn there (pbrt's exit-pupil bounds, built the same way as the light's table). Same image,
less noise: the tables only move samples to where light gets through. A table found by
tracing cannot be proven complete, so 2% of the samples where a table aims, and one in 512
where it rejects, still use the whole element (since 0.399.0): a ray the table missed is
drawn rarely, as noise, not lost, and no table can darken a render. `-checklens` checks how nearly the tables hold every
ray that gets through, and `FTRACE_LENS_FRONT=1` turns all aiming off (every
lens camera samples its whole front and rear elements) for comparing a render with and
without it. It maps the sensor across the film width, so a
film whose aspect matches the sensor (e.g. `res 360 240` for a 3:2 sensor) covers it
without cropping, while a mismatched aspect crops. It does not model inter-element
flare/ghosting or shaped-iris bokeh. On the GPU it inherits its mode's scope (no
env/collimated lights or fluorescence; any number of lens surfaces); outside that scope it falls
back to the CPU automatically.

### Motion blur (`shutter_open` / `shutter_close`, group `motion`)

A group can move over a frame — `motion { key { … } key { … } … }` in place of its transform,
the keys spread evenly over the scene's `motion_interval a b` (in frames, around the frame's
instant 0) — and a camera can hold its shutter open over part of that span:

```
scene { units meters  motion_interval -0.5 0.5 }
group { motion { key { translate -0.8 0.3 0 }  key { translate 0.8 0.3 0  rotate 0 90 0 } }
        mesh "car" { … } }
camera "c" { eye 0 1 4  look_at 0 0.4 0  shutter_open -0.25  shutter_close 0.25 }   # 180° at 24 fps
```

Each camera path (or, in a forward mode, each photon) then sees the scene at one time drawn evenly
over `[shutter_open, shutter_close]` (equal values: the scene sharp at that one time) — every
bounce, shadow ray and probe of that path at the same time — so whatever
moves in that span smears along its motion, exactly as the average of the frames at every time
in the shutter would. In mode `R` a pixel's samples spread their times evenly over the shutter (a
radical inverse, rotated per pixel), so a blur grains less than random times would (other modes
draw each path's or photon's time at random); mode `W` gives every
pixel the same times, and stays noise-free. Keys interpolate translate, rotate, scale and shear
as written, so a quarter turn arcs; nested groups compose. The full syntax and its limits are in
[FTSL.md §13.1](FTSL.md#131-motion--a-moving-group-motion-blur). **Loom writes the keys for an
animation:** `render_range(scene, …, motion=Motion((-0.5, 0.5), 5))` with a `Camera(…,
shutter=(-0.25, 0.25))` gives every moving transform and sphere of every frame its keys
([tools/loom/README.md](tools/loom/README.md), *Motion blur*), and `ftrace -shot shot.py -shutter
-0.25 0.25 -mp4 -spp 256` renders a loom file as a whole blurred shot (command-line reference,
`-shot`).

- **Without a shutter nothing changes:** the scene renders the groups at the frame's instant, byte
  for byte the static scene with those transforms written out, on every mode and device.
- **Every mode but `V` blurs, on the CPU: `R` (and `W`), `D`, `A`, `B`, `C`, `M`, `S`, `U`, `J`
  and `P` (since 0.415.0).** In mode
  `D` a sample's eye and light subpaths and every connection between them share one time; in
  modes `A`, `B` and `C` each photon, and its splat to the camera, has its own. `M`, `S`, `U` and
  `J` share photons, beams or merges across paths (since 0.414.0). In a moving scene each of
  their epochs (`M`, `J`) or passes (`S`, `U`) is therefore rendered at one time, spread evenly
  over the shutter, and their average is the blur. Modes `M` and `J` redraw their light side for
  this every 64th of a fixed `-spp` (every sample, below 64 spp), or every 4 samples under
  `-time`, `-noise` or `-forever`. Under `-time` or `-forever` (since 0.434.12) each epoch after
  the first draws only the photons (`J`: light subpaths) its light side can afford, its rebuild
  about as long as its 4 samples' gather, never fewer than a 1024th of `-n` (in mode `M` with the
  adaptive caustic gather, never so few that it keeps under 8 neighbours): a dear light side no
  longer takes most of the clock, each epoch noisier, the same estimator. On a test box at `-n
  8000000 -time 20` whose ball focuses a caustic (gather target 47, so at least 17 % of `-n`
  an epoch), mode `M` ran 73 epochs and 289 samples on the CPU against 15 and 57, and mode `J`
  (`-jsurf -n 2000000`) 322 and 3210 against 58 and 580.
  A fixed `-spp` and `-noise` (in mode `M` a sample count) draw the full `-n` every epoch. Either
  way `-beamfreeze` or not (mode `J` takes `-beamepochs` above 64,
  and says so when it raises one below), and a mode `J` camera shares no realization with
  another. A camera moving through a still scene leaves the `M` and `S` maps
  timeless, and each sample poses the camera at its own time; `U` and `J`, whose light paths are
  traced for the camera, still take one time a pass or an epoch. **On the GPU** modes `R` and
  `W` (since 0.418.0), `D` (since 0.419.0), `A`, `B` and `C` (since 0.420.0), `S`, `U` and `J`
  (since 0.421.0), `M` (since 0.422.0) and `P` (since 0.423.0: both layers, the backward one
  split by each sample's first event) blur, with every primitive kind moving (rigid keys and
  deformers), the
  camera and the lights too, each camera path (in mode `D`, each sample's two subpaths; in `A`,
  `B` and `C`, each photon and its splats, mirrors and glass met where they are) at its own time,
  and each pass of `S` and `U` and each epoch of `J` and `M` at one, as on the CPU (in a moving
  scene each blurred mode-`M` camera gathers on the device alone, its maps redrawn at times of
  its own shutter, several of them one after another since 0.429.0; a camera moving over a still
  scene gathers the run's one map on the device, each sample posed; several mode `A` or `B`
  cameras sharing one flight blur on the device too, since 0.430.0). One blurred render stays on
  the CPU and says why (`[device] …; using CPU`): a mode-`M` camera of a moving scene with
  `-savemap`, `-loadmap` or `-preview`, or under a budget beside other mode-`M` cameras. Under a blur the device's mode-`M` epochs, a few
  samples each, write the image on the `-interval` cadence and at the end. The exposure meter
  meters a blurred frame on the device when the device renders it; a mode-`M` group's batched
  meter gathers on the device in any case, from a map of the frame's instant, as the CPU's
  meter does. Mode `P` splits each backward sample by its own
  path's first event at its own time (a specular surface or the sky to the backward layer; a
  diffuse or composite surface, or a scatter in a medium before any surface, to the forward
  one), where the still render splits whole pixels by the instant. `V`, which runs `B` beside `R`, renders the frame's instant
  and prints `[motion] … renders the frame's instant`.
  `-radcache` is switched off under a blur (a cell would mix every time in the shutter). The sky
  a forward mode sees directly blurs behind a mover as mode `R`'s does: it is drawn into each
  batch of photons, a few samples a pixel at times of their own, so it converges with the
  render. Light from the sky and the sun reaches a mover even where its sweep leaves the
  scene's bounds at the instant. Several mode `A` or `B` cameras rendered together share one
  forward flight per shutter.
- **The camera can move too** (0.408.0): `camera { … motion { key { eye … look_at … up …
  fov_y … } key { … } } }` keys its pose over the `motion_interval` as a group's keys its
  transform, and a `camera_path`, `camera_orbit` or `camera_curve` with a shutter blurs each
  frame along the path, from a smooth curve through its frames' poses (no `motion_interval`
  needed). Without a shutter a keyed camera renders exactly the still camera at its keys'
  instant. Loom writes a moving `Camera`'s keys with the scene's (`render_range(motion=…)`).
  Since 0.424.0 the thin lens moves with the camera: a key may also set `focus`, `fstop` and
  `aperture`, and a zoom at a fixed `fstop` (a key's `fov_y`, or a `camera_curve`'s `fov_at` /
  `zoom_at`) widens and narrows the aperture with the focal length, so modes `A` and `C` defocus
  as the f-number says at every time in the shutter. A `camera_curve`'s `fstop_at` and
  `focus_at` rack the lens across each frame's shutter too, from frame to frame. A
  `camera_path` with an `fstop` or `lens <mm>` whose frames zoom (per-key `fov`, `dolly_zoom`)
  gives each frame the lens of its own focal length at the path's f-number, as a `camera_curve`
  does (since 0.426.1; it kept the path's lens at every frame).
- **What can move so far:** spheres (as a mesh where the keys stretch one), quads, triangles,
  meshes, and since 0.409.0 isosurfaces, curves and `mesh_instance`s. Since 0.410.0 lights move
  too — area panels, spheres, tubes, spots, collimated beams and emissive meshes, and since
  0.425.0 aimed area panels, whose lean turns with them. Since 0.426.0 a light also scales with
  its group: any light under a uniform scale, and a flat panel or an emissive mesh under an
  uneven stretch or a shear. It keeps its radiance, so a light that grows emits more (a `power`
  is its flux at the frame's instant). A ball or tube light its keys stretch unevenly is built as
  an emissive mesh, and moves as one (since 0.428.0). A spot, beam or aimed panel its keys stretch
  unevenly stays at the instant, as does a sun or sky, each with a warning. A procedural pattern on a moving
  surface travels with it (it is read where the point sits at the frame's instant), and a
  sphere's UV turns with its keys; `pattern_space object` on a group keeps its patterns on it
  from frame to frame too (FTSL §13).
- **Cost:** a path's rays walk the scene's tree past its moving geometry (or, when movers are most
  of the scene, a tree of the rest) and a tree of the moving geometry boxed over just its stretch
  of the shutter — 1 to 16 stretches, as many as the movers' travel calls for — so a fast mover
  (a spinning wheel) costs a ray only near where it is at that time; a render without a shutter
  walks the scene's ordinary tree. On the RT cores (`-rtcores`), a moving group's triangles and
  instances and a deforming mesh ride OptiX's own motion: the hardware test at the path's time,
  about as fast as the CUDA kernels' walk (since 0.469.0). Moving spheres, isosurfaces and curves
  are still tested one by one in software. So is a group whose keys fall at times no even grid of
  4096 steps holds, or whose keys flatten it along the way, which `[rtcores]` notes once a build.

---

## Materials

Declared with `material "name" { type <type> … }`.

| Type | Description | Key parameters |
|---|---|---|
| `diffuse` | Lambertian reflector | `reflect` (spectrum or `texture:<name>`) |
| `translucent` | Two-sided Lambertian (**diffuse transmission** / thin-subsurface look) — light diffuses THROUGH the surface, so a backlit sheet glows softly. Front hemisphere scatters `reflect`, back hemisphere scatters `transmit`; non-specular, so it connects/renders in every mode (A/B/C/R/V/D/P). Both lobes and the back-hemisphere connections run **on the GPU in mode D** (BDPT, M9). Alias `diffuse_transmit` | `reflect` (spectrum, `texture:<name>` or `pattern:`/`reflect_map`), `transmit` (spectrum or `pattern:`/`transmit_map`); the two are energy-clamped so `reflect+transmit ≤ 1` |
| `dielectric` | Refractive glass with dispersion, optional **frosting**, **colored-glass tint** and **nested-dielectric priority** | `ior` (Sellmeier glass or constant); `roughness` (constant or `pattern:`/`texture:` map) frosts the reflected & transmitted lobes; `absorb` (spectrum, σₐ per metre) tints via Beer–Lambert interior absorption; `priority <N>` (integer) disambiguates overlapping dielectrics — see below |
| `mirror` | Perfect specular reflector | `reflect` |
| `halfmirror` | Lossless beamsplitter; `reflect` is the reflect probability (default 0.5 = 50/50). A spectral `reflect` gives a wavelength-dependent (dichroic) split | `reflect` |
| `filter` | Colored **gel / Wratten filter**: a thin non-scattering absorber. Light passes straight through (no reflection or refraction), surviving with probability `transmit`(λ) — the per-wavelength transmittance T(λ) ∈ [0,1] — and is absorbed otherwise. Like clear glass it isn't lit directly; you see its effect on whatever is behind it | `transmit` (spectrum: `filter:<name>`, `file:<path>`, or a primitive like `gaussian`; also `pattern:<name>` / `transmit_map` for a transmittance that varies across the gel) |
| `glossy` | Rough microfacet reflector: since 0.445.0 a **GGX** lobe (visible-normal sampling, height-correlated Smith masking) with its **multiple scattering** (Kulla-Conty: the light the facets' masking keeps from leaving comes back out as a second, diffuse-like lobe), reciprocal, so every mode renders it alike and a light walk's weight stays bounded at grazing, where the Phong lobe before it had none. Its albedo is `reflect` at every roughness: a white one returns what it receives (`-checkggx`). `roughness` `r` is the lobe's **width** as it was under the Phong lobe (GGX α = 0.646 r), so a scene's highlights keep their width; GGX's longer tail gives them a softer glow. `roughness` is held to 0.001–2 (2 is α 1.29, the widest the multiple-scattering table holds). A rough interference reflector and a Fresnel or thin-film coat take the single-scattering lobe alone (their reflectance is read at the half vector); a `manual` coat keeps its multiple scattering | `reflect`, `roughness` (constant or `texture:<name>` map) |
| `thinfilm` | Single-layer interference (iridescence). With `roughness` on an opaque substrate, a **rough** interference reflector — see below | `ior`, `film_ior` (a number, or a dispersive index such as `glass:titania`), `film_thickness` (nm), `film_thickness_map pattern:<name>\|texture:<name>`, `substrate_k`, `roughness` |
| `multilayer` | N-layer Abelès transfer-matrix stack (right with absorption since 0.403.0: before, an absorbing layer amplified instead of absorbing, and a stack over an absorbing backing had its colours shifted). With `roughness` on an opaque stack, a **rough** interference reflector — see below | `ior`, `substrate_k`, repeated `layer <n> <k> <nm>`, `roughness` |
| `grating` | Reflective diffraction grating | `reflect`, `groove_spacing` (nm), `groove_dir`, `max_order` |
| `fluorescent` | Stokes-shifted fluorescence. **Note `emit` means something different here:** on a fluorescent it is the *reradiation* spectrum — the SHAPE of the Stokes-shifted emission band, normalised by its own integral — **not** self-emission, so a fluorescent surface is never a light. (`emit_map` is therefore rejected on a fluorescent: a reradiation profile isn't a surface pattern.) For a surface that both fluoresces and glows on its own, use a `mix` of a `fluorescent` and an emissive `diffuse` | `reflect` (elastic base lobe), `absorb` (excitation band), `emit` (reradiation band), `yield` (quantum yield ≤ 1) |
| `hair` | **Fiber BCSDF** for hair / fur strands (Marschner R + TT + TRT, Chiang importance-sampled form, plus Yan's scattering medulla) — a scattering model for a translucent dielectric *cylinder*, not a surface. Meant for `curve` / `fur` geometry. See [Hair and fur fibers](#hair-and-fur-fibers-hair) below | `preset <species>` (a measured fur — everything below defaults from it); `reflect` (the colour you want the coat to be — inverted into an absorption, **not** a Lambertian albedo), or `sigma_a` (the absorption directly, which wins if present); `eta`, `beta_m`, `beta_n` (longitudinal / azimuthal roughness), `alpha` (cuticle tilt, degrees); `medulla` (κ), `medulla_sigma_s`, `medulla_sigma_a`, `medulla_g` |
| `mix` | Stochastic blend of materials | repeated `layer <material> <weight>`; optional `weight_map texture:<name>` **or `weight_map pattern:<name>`** (2-child spatial blend mask — with a pattern this becomes a math-driven *per-point material selection*, see Procedural patterns) |
| `layered` | Physical coat over a weighted body: reflect off the coat with prob R, else enter and pick one body lobe (energy-consistent). **CPU + GPU** since 0.317.0. Since 0.323.0 the body is also seen through the coat's **exit** interface: its albedo becomes `a(1-F_dr)/(1-a F_dr)`, exactly 1 at a = 1 (so a white body under a lossless coat conserves energy) and nonlinear below it, so a coated colour **deepens** the way varnish does instead of being washed out by the white specular laid over it. 0.324.0 adds `absorb <spectrum>` (sigma_a, 1/m) + `depth <metres>` for a **tinted lacquer**: Beer-Lambert in, out, and on every internal round trip. `depth` is metres and is NOT `film_thickness`, which is the nanometre wave-optics film. Since 0.444.0 the coat is **reciprocal**, so every mode renders it alike: a diffuse body's light crosses the coat both ways, `T(in) T(out) / T-bar` (`T = 1 - R`, `T-bar` its cosine-weighted mean, the escape the albedo above already holds), a glossy or mirror body's `sqrt(T(in) T(out))`, and the coat's own reflection takes its Fresnel term at the half vector; the coat's angles are read at the shading normal, so it follows a normal map. Before, each mode took the coat only at its own walk's end and they disagreed by 1-10 % (FTSL.md §7.4). A `dielectric`, `thinfilm` or `multilayer` layer is refused (those types are the coated dielectrics) | `coat { reflectance fresnel\|thinfilm\|manual, ior, roughness[/roughness_map], film_ior, film_thickness[/film_thickness_map], specular }` + repeated body `layer <material> <weight>` |

**Whole-material presets** (`preset <name>`) fill a complete `Material` from a name:

- **Metals** (polished glossy lobe, override with `roughness`): `gold`/`Au`,
  `silver`/`Ag`, `copper`/`Cu`, `aluminium`/`aluminum`/`Al`,
  `chromium`/`chrome`/`Cr`, `brass`.
- **Glasses** (dispersive `dielectric`): `glass` (=BK7), plus every `glass:<name>`
  below (`BK7`/`crown`, `SF10`/`flint`, `crystal`, `tableware-crystal`, `silica`,
  `sapphire`, `diamond`, `cubic-zirconia`, `water`, `ice`, `acrylic`, `polycarbonate`,
  `titania`).
- **Gems** (the same glass presets, by name): `diamond`; `cubic-zirconia`/`cz`/`zirconia`,
  the fake diamond (measured: n_d 2.15, and fire 0.060 to diamond's 0.044, so it throws more
  colour than a diamond does); `sapphire`. Coated: `titania-cz` (below).
- **Iridescent / structural colour** (thin-film or multilayer stacks): `soap-bubble`,
  `oil-slick`, `anodized-ti`/`anodized-titanium`, `morpho`, `beetle`/`jewel-beetle`,
  `nacre`/`mother-of-pearl`; titania-coated stones `titania-coating` (a rhinestone) and
  `titania-cz` (a fake diamond), below; and `chameleon`/`colorshift`, colour-shift car paint:
  flakes of chromium (6 nm) / magnesium fluoride (380 nm) / aluminium, a rough reflector whose
  colour swings lime green → teal → blue → violet with the angle (its file lists other spacers).

Each iridescent preset is a **bundle file** (`data/material/<name>.material`) that
groups the material's several spectral envelopes (`ior`, `substrate_k`) and its tuned
film/stack geometry (`film_thickness`/`film_ior` or `layer <n> <k> <nm>` rows) under
one name — so new structural-colour materials drop in with **no rebuild**. Metals and
glasses need no file: a bare `metal:`/`glass:` name resolves by the generic convention
above. (The interference math stays native; only the parameters are data.)

**Rough interference reflectors (`roughness` on a `thinfilm` / `multilayer`, 0.401.0).**
A thin film or a stack is a perfect specular interface, which no forward camera can see
directly (above, *Analytic specular connections*). An **opaque** one — on an absorbing
substrate (`substrate_k` > 0) or with an absorbing layer — is in nature usually a rough
reflector instead: a beetle's elytra, anodized or heat-tinted metal, a pigeon's neck. Give
it a `roughness` and it becomes one: the `glossy` lobe of that roughness, weighted at each
wavelength by the coating's reflectance **at the half-vector's angle**, `R(λ, cos θh)`, so
the colour still shifts with angle the way the smooth coating's does. The lobe is a real
BSDF, so every mode renders it, mode `B` and `A` included, on the CPU and the GPU.

    material "beetle-rough" { preset beetle  roughness 0.2 }
    material "blue-ti" { type thinfilm  ior 2.5  substrate_k 3.0
                         film_ior 2.30  film_thickness 50  roughness 0.15 }
    material "paint" { preset chameleon }          # colour-shift car paint, rough already

`roughness 0` (or none) keeps the specular coating; a preset can carry a roughness of its own
(`chameleon` does), which a scene's `roughness` replaces, `roughness 0` included. Anodized
titanium's colour runs with the film, n 2.30 on the metal: about 20-30 nm bronze, 40 purple, 50
deep blue, 60-70 light blue, 85 silver-blue, 120 gold. A **clear** coating (a soap film, an
oil slick on water, a dichroic filter) refuses a `roughness` with an error, since what it
transmits has no rough form here. `roughness` takes a constant, a `pattern:` or a
`texture:`, as on `glossy`, and `reflect` (default 1) tints the lobe. Unlike the smooth
coating, the rough one is two-sided, as every `glossy` is: an open sheet shows its colour from
behind too, where the smooth, opaque coating is black from inside. Like the smooth one it
interferes against the medium it sits in where both carry a `priority` (a beetle in a `priority`
water body, say), and against air otherwise (since 0.439.6; before, the rough one always took
air). The raster preview
draws it in the colour the coating shows face-on, which does not shift with angle there.
Not on the GPU's fast `-rgb` path, which falls back to the spectral one.

**Titania coatings (0.402.0).** Titania, titanium dioxide, is the high-index film coated on
rhinestones and fake diamonds for extra sparkle and colour, and on iridescent art glass.
`glass:titania` (alias `tio2`) is its measured index as a thin film (amorphous TiO2, Siefke et
al. 2016), strongly dispersive: 2.92 at 360 nm, 2.44 at 550, 2.34 at 830. Since 0.402.0
`film_ior` takes a spectrum, so a film can be dispersive, and each wavelength then interferes
at its own index. A coated stone is a `thinfilm` whose `ior` is the stone's: it refracts
through the stone as any dielectric does, with the stone's own dispersion, and the film decides
what its surface reflects.

What the coating does, and what it does not: it raises the surface reflection (bare
rhinestone glass reflects 4.7 % face-on, under a 60 nm titania film 34 %) and, at most
thicknesses, colours it, the colour turning from facet to facet with the angle. It does not
make the stone refract more or throw more fire: those come from the stone's index and
dispersion, inside it, which a film a few hundred nanometres thick does not change.

    # 1. A titania-coated rhinestone (lead-crystal glass, 250 nm film: cyan, blue, violet)
    material "stone" { preset titania-coating }
    material "gold-stone" { preset titania-coating  film_thickness 80 }

    # 2. A coated fake diamond: cubic zirconia under 60 nm of titania (22 % instead of 13 %)
    material "cz" { preset titania-cz }

    # 3. Any stone, any thickness: a deep-blue coated quartz ("mystic" quartz)
    material "mystic-quartz" { type thinfilm  ior glass:quartz
                               film_ior glass:titania  film_thickness 130 }

    # 4. A titania coat over an opaque material: `layered`, with a thin-film coat
    material "coated-paint" { type layered
        coat { reflectance thinfilm  ior 1.5  film_ior glass:titania  film_thickness 250 }
        layer "red-paint" 1 }

Film thickness on glass, face-on: 60 nm a bright neutral mirror (the most sparkle, no colour),
80 nm gold, 100 nm pink, 130 nm deep blue, 160 nm green, 250 nm cyan turning violet. On cubic
zirconia (`glass:cubic-zirconia`, alias `cz`, measured: n_d 2.15, fire 0.060 against diamond's
0.044) the two indices are close, so the film brightens (13 % → 22 % at 60 nm) and only tints
(pink, pale cyan) at other thicknesses. On diamond (2.42) titania (2.44) does almost
nothing at all: a film shows only where its index differs from the stone's. The film's own absorption (k 0.03 at 360 nm, under
0.001 above 400 nm) is not carried. `layer` rows in a `multilayer` still take a constant
index, so a TiO2/SiO2 dichroic stack uses titania's index at one wavelength (2.44 at 550 nm).

**Translucency (dielectrics).** Beyond perfectly clear glass, a `dielectric` supports
two physically-motivated translucency controls (both compose with dispersion):

- **Frosted glass** — a `roughness` (0..1) puts a microfacet lobe on *both* the
  reflected and the refracted ray, so light scatters as it passes through. It accepts a
  constant, a `texture:<name>` map, or a `pattern:<name>` (so frosting can vary over the
  surface — see `scenes/procedural.ftsl`, whose height-banded glass sphere is clear at
  the bottom and frosted at the top).
- **Colored glass** — an `absorb` spectrum (absorption coefficient σₐ per metre)
  attenuates throughput by `exp(-σₐ(λ)·d)` over each in-glass path segment
  (Beer–Lambert), so thick regions tint more than thin edges. Authored like any
  spectrum (e.g. `absorb gaussian center=470 sigma=60 amp=14` for amber). Interior
  absorption is threaded through all three CPU transport loops (forward, backward,
  BDPT); see `scenes/translucency.ftsl`. *(GPU: forward + backward `R` accelerate both
  frosting and colored-glass tint; mode-`D` BDPT now runs colored glass **and** frosted
  (rough) glass on-device too (M9).)*

**Nested dielectrics (`priority`).** When two glass/liquid solids overlap — a glass
ice cube in a whisky, a lens cemented to another, a coating flush against a body — the
exterior index at the shared boundary is ambiguous: is the ray leaving *into air* or
*into the other medium*? Give each `dielectric` an integer `priority <N>` and the
higher priority wins wherever they overlap (Schmidt & Budge 2002). The winning medium's
surface refracts; the losing (lower-priority) surface inside it is *suppressed* — the
ray passes straight through it — and the exterior IOR at each real interface is taken
from the medium actually enclosing the ray (so glass-in-water refracts 1.33↔1.52, not
1.0↔1.52). Every render mode honours it (CPU forward/backward/BDPT/VCM/photon/SPPM and
the GPU forward/backward/BDPT/photon backends). A `thinfilm` or `multilayer` body with a clear
substrate is a dielectric body too, coated: it takes `priority` the same way, and its coating
interferes against the index of the medium around it (since 0.378.5). Like any refracting body
it should be closed -- a ray that refracts in through an open surface stays "inside" it.
A light inside a dielectric -- a lamp in a coloured glass globe, a fire in a glass jar, a glass
lamp under water -- starts its light walks inside it (since 0.445.5), in every mode on both
devices: ftrace finds the solids around each light at load, so its light is absorbed by the
glass on its way to the wall and leaves into the medium around it rather than air. A light
straddling a solid's surface is looked up per photon. A camera inside a dielectric -- under water,
inside a glass block -- sees from inside it the same way (since 0.445.8): its walks start inside the
solids around its eye, and every connection to it, and every light sample inside a coloured solid,
takes that solid's absorption over its length. (The eye's solids are found once per camera; a lens
aperture or front element straddling a surface takes the eye's. The interactive viewer's cameras
start in air.) Only a closed solid encloses anything (since 0.446.1): a window of one dielectric
quad, or a glass mesh with a hole, has no inside, so a lamp or camera behind it starts in air. A
`mix` with a glass part encloses as that glass. At load ftrace says which lights are born inside a
solid (`[light] light 2 (area at ...) is born inside 'amber'`, or that one straddles a solid's
surface) and which cameras start inside one (`[camera] 'c' starts inside 'glass' in 'water'`,
innermost first), so you can see that a lamp in a globe was found.

Priorities are **opt-in and safe to omit**: a scene that never writes `priority` renders
exactly as before (each dielectric treated against air). Because that flat model is
ambiguous precisely where dielectrics overlap, ftrace runs an **ahead-of-time audit** at
load and prints `[priority] WARNING: …` for every pair of overlapping *different*
dielectrics that don't both carry a disambiguating priority (spheres, meshes, and
isosurfaces alike — isosurface overlap is detected conservatively by comparing their
`contained_by` bounds). Add distinct priorities to the flagged materials to silence it.

```
material "water" { type dielectric ior 1.33  priority 1 }
material "glass" { type dielectric ior 1.52  priority 2 }   # wins where it overlaps water
```

### Hair and fur fibers (`hair`)

Every other material here shades a **surface**: it takes a normal, projects incoming light
by `cos(n, w)`, and scatters into a hemisphere. A hair or fur strand is not a surface. It
is a translucent dielectric **cylinder** a few tens of microns across, and most of the
light that meets it goes *through* it. Shading a strand with `diffuse` therefore gets the
two things that actually make hair look like hair exactly backwards: the coat has no
forward glow when it is backlit, and its highlight sits in the wrong place.

`type hair` implements the standard fiber BCSDF for that geometry — Marschner et al. 2003
("Light Scattering from Human Hair Fibers") for the lobe decomposition, Chiang et al. 2016
("A Practical and Controllable Hair and Fur Model for Production Path Tracing") for the
importance-sampled, energy-conserving form used here:

| Lobe | Path | What you see |
|---|---|---|
| **R** (p=0) | reflects off the cuticle | the white, unsaturated primary highlight — displaced toward the root by the tilted cuticle scales |
| **TT** (p=1) | in one side, out the other | the strong **forward** lobe. This is the rim of light on backlit hair, and it carries the strand's colour (one crossing of the absorbing interior) |
| **TRT** (p=2) | in, one internal bounce, out the same side | the **secondary** highlight: offset from R, and much more saturated (two crossings) |
| residual | p ≥ 3, folded into one term | makes the lobe weights sum to exactly 1, so a non-absorbing fiber passes a white furnace test |

**In mode M.** A camera walk through a hair mass scatters strand to strand (up to the bounce
limit) before it reaches a diffuse surface and gathers there; since 0.333.0 the fiber's
wavelength-dependent transmission along that walk is carried as a spectrum (SPECGATHER), so the
hair's multiple-scatter colour is right rather than a flat average, and since 0.334.0 the walk
connects to the lights at every fiber it scatters through (HAIR-NEE, the same split mode R uses),
so the mass's own lit glow is counted rather than only what the shadowed surface beneath it
gathers. Since 0.335.0 a hair scene stays on the GPU photon map (the device gather scatters
through fibers exactly as the host walk does; SPPM still falls back to the CPU), which is 2-3x
the CPU's speed on a frame full of hair. A small exhibit in a large hall also wants a bigger photon map than the hall's default
(`-n 20000000` brought Alice's molded hair to within noise of mode D where 2 M left it 20 % dark;
the map is built once and traces in seconds). What remains at 24 spp is a
coloured speckle from the walk's path variance (a blonde mass transmits red far more than blue,
so a pixel's colour is a few effective spectral samples) -- use `-denoise -fireflies 3`, which
removes it for ~1 % of the render time with the mean colour untouched (measured on Alice at flyby
scale: chroma speckle 8.7 -> 1.3 against a 0.9 floor). Fibers are not gathered on directly.

Parameters:

| Key | Default | Meaning |
|---|---|---|
| `reflect` | `0.3` | The colour you want the **coat** to be. This is *not* a Lambertian albedo — it is inverted (Chiang eq. 9) into the interior absorption that reproduces that colour under multiple scattering, so what you type is roughly what converges. |
| `sigma_a` | — | The absorption coefficient directly, in units of 1/(fiber radius). The physical spelling; when present it **wins** and `reflect` is not consulted. Real hair is roughly `rgb 0.42 0.63 1.19` (brown) to `rgb 3.3 5.2 7.6` (black). |
| `eta` | `1.55` | Cuticle index of refraction. 1.55 is keratin. |
| `beta_m` | `0.3` | **Longitudinal** roughness (0–1): how far the highlight smears *along* the strand. ~0.05 wet or glass fiber, ~0.3 normal hair, ~0.7 coarse animal fur. |
| `beta_n` | `0.3` | **Azimuthal** roughness (0–1): how far it smears *around* the strand. Low values give a hard, glinting TRT. |
| `alpha` | `2.0` | Cuticle scale tilt, in **degrees**. This is what separates R and TRT into two distinct bands; 2° is human hair. |

```
material "blonde" { type hair  reflect rgb 0.72 0.55 0.28  beta_m 0.30  beta_n 0.30 }
material "sleek"  { type hair  sigma_a rgb 0.42 0.63 1.19  beta_m 0.10  beta_n 0.12
                    alpha 3.0 }
fur "coat" { on "head"  material blonde  count 70000  length 0.055  radius 0.00005 }
```

#### The medulla — what makes fur not hair

A human hair is close to a solid rod. **Animal** fur is not: it has a **medulla**, a wide
scattering core running down the middle, and that core is most of the difference between
the two. Light that enters an animal fiber usually does not cross it cleanly — it hits the
core, bounces around inside, and leaves in a direction that has partly forgotten where it
came in. So a real coat's forward glow is soft and broad where a hair's TT lobe is a sharp
blade, and its secondary highlight is a wash rather than a glint.

`type hair` models this after Yan et al. 2017 ("A BSSRDF Model for Efficient Rendering of
Fur with Global Illumination"), which adds two **scattered** lobes, TT<sup>s</sup> and
TRT<sup>s</sup>, alongside the three specular ones. Its key simplification is to give the
cortex and the medulla the *same* index of refraction, so the interior ray does not bend at
the core boundary — the path topology stays exactly R / TT / TRT, and the medulla only
changes what happens *along* a chord.

| Key | Default | Meaning |
|---|---|---|
| `medulla` | `0` | **κ**, the medulla's radius as a fraction of the fiber's. `0` leaves a solid Marschner cylinder and makes the three keys below inert, so nothing changes for an existing `hair` material. Human hair is ≈ 0.36; every animal Yan measured is 0.65–0.91. |
| `medulla_sigma_s` | `0` | Scattering coefficient of the core, in 1/(fiber radius). This is the knob that turns a glint into a wash. |
| `medulla_sigma_a` | `0` | Absorption coefficient of the core. Usually small — the core mostly scatters. |
| `medulla_g` | `0` | Henyey–Greenstein anisotropy of the core, −1…1. Forward-peaked (positive) cores randomise the direction more slowly. |

Energy is still exact: the scattered lobes are built as the *difference* between the
specular chain with the medulla and the same chain with the core replaced by cortex, so all
six lobes sum to 1 in a white furnace as an algebraic identity, not a near-miss
(`-checkhair` §S1 asserts it at 1e-12, medullated and not).

> **Where the colour has to go.** `reflect` and `sigma_a` tint the **cortex** — and on a fur
> fiber there is barely any cortex left. κ = 0.87 means the core is 87 % of the radius, so a
> ray crosses a thin pigmented shell and then meets a strongly scattering, colourless core
> that sends it back out almost untinted. Tinting the cortex of a big-core species gives you
> a *pale* coat, not a coloured one. Use `medulla_sigma_a` — which is a spectrum, like every
> absorption here — to colour the core, and use `reflect` for the shell on top of it. On a
> small-κ fiber (human hair) the old intuition still holds and `reflect` is all you need.
>
> The same effect makes a medullated coat much **brighter** than the solid fiber with
> identical parameters: measured on one ball under one key light, a `preset cat` coat reads
> 82 against 34 for the same fiber with `medulla 0`. A solid cat fiber has `beta_n` 1.3°, so
> its TT lobe is a razor-thin forward spike that fires light straight through the coat into
> whatever is underneath; the core intercepts it a fraction of a radius in and scatters it
> broadly back out. `scenes/fur_species.ftsl` renders that A/B side by side.

#### `preset` — measured species

Yan et al. fitted their model to goniophotometer measurements of ten real fibers. Those
fits are shipped as named presets:

```
material "fox" { type hair  preset redfox }
```

`bobcat`, `cat`, `deer`, `dog`, `mouse`, `rabbit`, `raccoon`, `redfox`, `springbok`,
`human`. Spelling is forgiving — `red fox`, `red_fox`, `RedFox` all work.

A preset supplies **defaults only**, so any key you also write wins:
`preset redfox  beta_n 0.05` is a red fox with the glint sharpened, and
`preset rabbit  reflect rgb 0.9 0.9 0.9` is a white rabbit (an explicit `reflect` overrides
the preset's measured cortex absorption; without one, the measured value is used). A preset
sets `eta`, `alpha`, `beta_m`, `beta_n`, `sigma_a` and all four medulla keys at once — the
paper reports the roughnesses as Gaussian widths in degrees, and they are converted into
the perceptual 0–1 knobs on the way in, so the table in the source can be diffed against
the paper line by line.

Put it on [`curve`](#curves-and-fibers-curve) or [`fur`](#grooms-fur) geometry: those
intersectors report the fiber axis and the impact parameter, which is what the model needs.
On a triangle mesh it still shades (the surface tangent stands in for the axis) but the
result is not physically meaningful.

Two practical notes:

- **Light it broadly.** A fiber is thin, so a small or point-like source leaves most of
  each strand's circumference unlit and the whole coat reads as black felt. Area lights,
  and a back light to feed the TT lobe, are what make the model worth having.
- **Mode support.** Hair renders in `W`, `R`, `A`/`B`/`C`, `D` (BDPT) and `U` (VCM). Modes
  `M` (photon map) and `S` (SPPM) *scatter* through it correctly but never gather on it —
  their photon records store no incident direction, so a directional fiber lobe has nothing
  to evaluate against; a strand is treated like a glossy surface there. Hair runs **on the
  GPU** in the forward modes (`A`/`B`/`C`) and the backward tracer (`R`, `W`) — and the
  modes composed from them (`V`, `P`) — since 0.181.0: on `hair_basics`, GPU mode `R` is
  ~20× the CPU and mode `B` ~6×. Mode `U` (VCM) runs hair on the GPU too, since 0.364.0:
  its light and camera kernels carry the fiber BCSDF (scatter, connections, splats, NEE,
  the coverage pass-through), the exact tube clearance and the strand merge exclusion,
  exactly as `vcm.h` does; a 30 000-strand opaque groom renders on the GPU in about a
  fifth of the CPU time. Since 0.365.0 a bidirectional **light subpath stops at a strand**:
  the near-field fiber model is not reciprocal and its offset belongs to the camera ray, so no
  light-side value agrees with the camera side's pointwise for the same path, and MIS-combining
  the two is biased — up to 2.3× on dense fur even with the light-side value that agrees in
  integral (`known-issues.md`, HAIR-RECIPROCITY). Every path through a strand is therefore built
  from the camera side alone, exactly as mode `R` builds it, so `D`/`U`/`J` equal `R` on hair in
  expectation: on the fur of a 30 000-strand groom they read 0.9910 / 0.9947 / 0.9827 of `R`
  (whole frame 0.9979 / 0.9996 / 0.9839). What they give up is
  the light-side variance reduction for hair — caustic-like paths onto strands — which the
  camera side still covers. Mode `B`, pure light tracing with no camera-side technique, keeps the
  model's flux form and differs from `R` by the model's non-reciprocity: 1.0572 on that fur,
  1.0037 whole-frame. Mode `J` renders hair correctly since 0.365.0 as well (a strand is not a
  surface-merge site; it had been 2–6× too bright).
  **On the GPU since 0.385.0, modes `D`, `J` and `U` render hair and agree with the CPU.** On the fur of
  that groom, at the default 8 edges, GPU / CPU read 0.8927 / 0.8915 of `R` in `D`, 0.8838 / 0.8796 in `J`
  and 0.8849 / 0.8859 in `U`; on an area-lit fur patch every one of the six reads 0.986–0.993. (Before 0.385.0
  a hair scene sent `D` and `J` to the CPU, and GPU `U` read 4 % too bright on fur. The FP32 device build
  now starts each ray leaving a strand from the exact hit point, with an offset sized to the strand rather
  than the scene — see `design.md`.) Mode `M` has taken hair on the GPU since 0.335.0.
  **Dense hair needs a deeper walk in `D`/`J`/`U`.** Those modes default to 8 edges (`-max-bounce`) and `R`
  to 32. Light that crosses a coat takes more than 8 of them, so the 0.89 above is the walk being cut short,
  not an error. At `-max-bounce 32`, `D` reads 0.998 of `R` on that groom (0.991 on the fur). A scene built
  around a groom should say `render { max_bounce 32 }`.
  Renders that still fall back to the CPU tracer: `-dual-scatter` (the approximation is
  host-side), and hair scenes in mode `S`, whose SPPM gather shades every query point as Lambertian.

See `scenes/hair_basics.ftsl`.

#### Dual scattering (`-dual-scatter`)

A pale coat is *dominated* by multiple scattering. A single blonde fiber is nearly
transparent; a head of blonde hair is bright and soft, and essentially all of that
brightness is light that has crossed dozens of strands. A path tracer gets this right by
brute force, which means a hundred-plus bounces per path, and that is what makes white fur
the slowest thing in this renderer.

`-dual-scatter` replaces those bounces with the analytic approximation of Zinke et al. 2008
("Dual Scattering Approximation for Fast Multiple Scattering in Hair"). It splits the
multiply-scattered radiance in two:

- **Global** — light reaching the shading fiber *through* the coat. A shadow ray is walked
  strand by strand (Zinke's §4.1.1 "ray shooting"), and each crossing multiplies in that
  fiber's average forward attenuation `ā_f(θ)` and adds its forward spread `β̄_f(θ)²`. The
  light then arrives attenuated **and** blurred, not from a point.
- **Local** — light that scattered *backward* out of the strands behind the shading point
  and came back. That is a closed form in `ā_b`, an infinite sum over how many times the
  light bounced back and forth, which Zinke collapses into `Ā_b`, a mean shift `Δ̄_b` and a
  width `σ̄_b`.

| Flag | Default | Meaning |
|---|---|---|
| `-dual-scatter` | off | Enable the approximation. Backward modes (`R`, `W`) only. |
| `-dual-density <d>` | `0.7` | Zinke's `d_f` = `d_b`: "how enclosed is a strand", i.e. how much of the coat's own scattering the analytic terms should account for. The paper uses 0.7 throughout and suggests 0.6–0.8. Lower = a more open, darker coat. This is the knob to reach for if the coat reads dark — see the table below. |
| `-dual-db <d>` / `-dual-df <d>` | follow `-dual-density` | Override one density factor on its own — `d_b` weights the local backscatter lobe, `d_f` the light let through the coat. Mostly a diagnostic: `-dual-df 0` leaves only the directly-lit term. |
| `-dual-max-cross <n>` | `64` | How many strands one shadow ray counts before giving up. A dense coat can exceed this; the ray is then treated as reaching the light with whatever it accumulated. |
| `-dual-grid [cells]` | off (`2097152` = 128³ when given) | Count the crossings from a **fiber-density grid** instead of walking the strands — Zinke's §4.1.2 instead of §4.1.1. Much faster on a dense coat; see below. The optional argument is a cell *budget*, split into roughly cubic cells over the fur's bounding box. |

Two things here are deliberately *not* what the paper does:

- **The six averaged curves are measured from this renderer's own BCSDF**, not from
  Marschner's three lobes. `ā_f`, `ā_b`, `ᾱ_f`, `ᾱ_b`, `β̄_f`, `β̄_b` are built per material,
  per wavelength, by importance-sampling `hair::sample()` and splitting the result by
  azimuthal half. So the table inherits the model's energy conservation exactly (`ā_f + ā_b`
  is the furnace total, asserted to 1e-4 by `-checkhair` §S11) and picks up the medulla's
  TT<sup>s</sup> / TRT<sup>s</sup> lobes for free.
- **The exact series are summed, not Zinke's eq. 16/17 fits.** Those are expansions in
  `a_b²/(1−a_f²)²`, which is not small for any plausible coat, and eq. 16 also carries a
  sign error (it prints `1 − 2u` where the sum gives `1 + 2u`; `-checkhair` §S11 demonstrates
  this by showing the printed form is first-order wrong in `u` while the corrected one is
  second-order accurate). The sums have closed forms and cost nothing at table-build time,
  so they are used directly.

**This is biased, on purpose.** The analytic terms already carry the coat's multiple
scattering, so continuing the path from a fiber would double-count it: `-dual-scatter`
therefore **terminates the path at a fiber vertex**. Everything else in the scene keeps
full path tracing — only fur becomes one-bounce. Direct lights and the environment both go
through the approximation; what the coat loses is *indirect* illumination, i.e. light that
reached it by bouncing off the rest of the scene first.

##### The fiber-density grid (`-dual-grid`)

The global term only needs to know **how many** fibers a shadow ray crossed and at what
inclinations — never *which* ones. The default walk (§4.1.1) nevertheless pays for the
identities: it must find every strand along the ray in order, which means it cannot stop at
the first blocker the way an ordinary shadow ray can, and on a dense coat that is thousands
of curve intersections per shadow ray.

`-dual-grid` builds Zinke's §4.1.2 aggregate instead. Each cell stores two things summed
over the fiber pieces inside it:

- a scalar density `c = (2/V)·Σ rᵢℓᵢ`, and
- a normalised orientation tensor `T = Σ rᵢℓᵢ t̂ᵢt̂ᵢᵀ / Σ rᵢℓᵢ`.

A fiber of radius `r`, length `ℓ` and tangent `t̂` presents cross-section `2rℓ·sinθ` to a ray
travelling along `d`, with `sin²θ = 1 − (d·t̂)²`. Pulling the square root outside the sum
(Jensen) turns the per-strand sum into those two aggregates:

> `σ_t(d) ≈ c·√(1 − dᵀTd)`

and the same quadratic form `dᵀTd` **is** `⟨sin²θ⟩` in Marschner's longitudinal frame, so one
DDA march yields both the optical depth and the inclination the averaged tables want. The
key identity is that `∫σ_t dt` along a ray *is the expected number of fiber crossings* — the
walk's `n` — obtained with no primitive tests at all.

Two consequences worth knowing:

- **The count is sampled, not rounded.** `τ = ∫σ_t dt` is a *mean*; the walk returns a random
  draw, and the shader is not linear in it. So the grid draws `N ~ Poisson(τ)` from one extra
  uniform. That keeps `E[a_f^N] = e^{τ(a_f−1)}` correct rather than `a_f^τ` (a 26% error at
  `a_f = 0.8`, `τ = 10`), keeps the spread a distribution of widths, and — most visibly — keeps
  the `N = 0` *directly lit* case reachable, so a rim strand at `τ = 0.3` is still fully lit
  70% of the time instead of always being dimmed.
- **The Jensen step is biased high by at most +3.98%**, and one-signed, so the grid never
  under-attenuates. It is *exact* wherever the fibers in a cell are locally parallel (`T` is
  then rank-1 and the root factors out) and worst at full isotropy. `-checkfurgrid` measures
  this directly against the real curve intersector.

Since the grid only replaces the *counting*, an ordinary early-outing occlusion query
(`occludedSkipHair`) still runs first for everything that is not a hair fiber, so opaque
blockers shadow the coat exactly as before.

The grid is opt-in because it does lose two things: the shading point's own texture
coordinates are used for the crossed material's tables (the walk samples each crossed fiber),
and the tangent's *sign* is unrecoverable from `t̂t̂ᵀ`, so the tables are evaluated at ±θ and
averaged. Both are small — the dual tables are near-even in θ apart from the ~3° cuticle
tilt — but they are approximations on top of an approximation.

**What it actually costs and buys.** Measured against each scene's own 200-bounce path-traced
reference, on the fur alone (a centred crop, scene-linear mean luminance — the whole frame
would be diluted by the room):

| Scene | `-dual-scatter` (walk) | `+ -dual-grid` | speed vs reference |
|---|---|---|---|
| Pale coat, lit only by an area light (`scenes/_dual_pale_lamp.ftsl`) | **0.77×** in 18.2 s (0.99× at `-dual-density 0.9`) | **0.81×** in 14.1 s | **2.2× → 2.9× faster** |
| The same coat lit only by a constant sky (`scenes/_dual_pale_sky.ftsl`) | **0.89×** in 15.5 s | **0.89×** in 14.0 s | **2.4× → 2.6× faster** |
| `scenes/fur_species.ftsl` — medullated, absorbing, in a white room | **0.67×** in 84.8 s | **0.68×** in 57.4 s | **0.7× (slower) → 1.06× faster** |

Single scattering alone — no multiple-scattering term at all — reads 0.17×, 0.80× and 0.37×
on those three, which is what the approximation is being asked to close.

Read that as: on the case it exists for — a pale coat where the brute-force walk is long —
it recovers most of the multiple scattering at a third to a half of the cost, and
`-dual-density` closes the rest (0.7 is the paper's conservative default, not a fit to your
coat). On a *dark* coat there was little multiple scattering to approximate in the first
place, and the walk was slow enough to be a net loss; the grid is what makes that case pay
(1.5× faster than the walk on `fur_species`, at essentially unchanged accuracy). And in a
bright room the dropped indirect bounce is the dominant error, not the approximation itself.
Render the reference when the coat *is* the picture; use `-dual-scatter` for
look-development, for pale fur that is scenery rather than subject, and for flyby frames —
and add `-dual-grid` whenever the coat is dense.

Grid build cost is small and one-off: 187 ms / 64 MB at 128³ over the pale coat's 900k
segments, 423 ms / 64 MB over `fur_species`'s 2.48M.

The tables are cached per (material, wavelength bin, absorption bin) and built lazily on
first use, so the cost is paid once per render regardless of how many strands there are.

##### The coat as a medium (`-fur-volume`)

`-dual-grid` keeps the strands and reads only the *shadow* off the grid. `-fur-volume` goes
the whole way: with it on, **fibers are not geometry at all**. `Scene::closestHit` skips
every `MatType::Hair` curve, and the backward tracer instead samples a free flight against
the same field's `σ_t(d)`. This is the coat's **far LOD tier** — for fur that is small on
screen, where a strand is under a pixel and there is no silhouette left to resolve.

A collision is three steps, all of which `-checkfurvol` verifies independently:

1. **Free flight**, exact rather than delta-tracked. Along a *fixed* ray the direction
   argument of `σ_t(d)` never changes, so `σ_t` is piecewise constant on the DDA's own cell
   segments and `∫σ_t dt = −log(1−u)` inverts by running subtraction inside the march. No
   majorant, no null collisions — which matters, because a coat (a thin dense skin inside a
   mostly empty box) is exactly the case delta tracking handles worst.
2. **A tangent**, drawn from the cell's reconstructed orientation distribution. The grid
   stores only the second moment `T`, so the ODF is reconstructed as the **Bingham** —
   the maximum-entropy distribution on the sphere with that moment. (Two cheaper families
   were measured first: a Watson mixture turns a girdle into two orthogonal lobes and an ACG
   smears a combed clump.) The draw is importance-sampled **by cross-section**, since a ray
   meets a perpendicular fiber more often than a parallel one.
3. **The ordinary fiber BCSDF** at a *virtual* hit. There is no surface to measure the impact
   parameter `h` from, so `h` is drawn uniformly on `[−1, 1]` — as it is for a ray crossing a
   cylinder at a uniform offset — and the normal that *would* have produced it is
   reconstructed. Everything downstream is the same `hair::` code a real strand runs.

Next-event estimation changes with it. `scene.occluded` would report the very strands this
tier is pretending not to have as blockers, so a connection from a fur collision tests only
non-hair geometry for occlusion and multiplies in the coat's `exp(−τ)` transmittance as a
continuous factor instead. Direct lights and the environment both go through it.

| Flag | Default | Meaning |
|---|---|---|
| `-fur-volume [cells]` | off (`2097152` = 128³ when given) | Render every `type hair` coat as a participating medium. Backward modes (`R`, `W`) only. Shares the density field with `-dual-grid` — given both, it is built once at the larger budget — and adds 16 B/cell for the orientation table (32 MB at 128³). Once the field is built the fibers are **deleted**, before any BVH is built over them. |
| `-fur-keep-strands` | off | Opt out of that deletion: keep the fibers loaded and in the BVH even under `-fur-volume`. For A/B-ing the two tiers in one process, or if something in a scene still needs the geometry. |

**What it costs and buys.** It is faster than the strands it replaces, and — the point of the
whole tier — its cost barely moves with fiber count. Measured on the same coat at three fiber
counts at **fixed optical density** (strand count ×k with radius ÷k, so the picture and the
number of scattering events are unchanged and only geometric complexity grows), mode `R`,
200×150, 200 spp, `-max-bounce 32`, every run landing on the same 7.07 % noise:

| strands | curve segments | strands | `-fur-volume` | speed-up |
|---|---|---|---|---|
| 90 k | 900 k | 13.2 s | **7.7 s** | 1.7× |
| 300 k | 3.0 M | 28.2 s | **7.9 s** | 3.6× |
| 900 k | 9.0 M | 60.3 s | **8.6 s** | 7.0× |
| 3 M | 30 M | *does not load* | **8.1 s** | — |
| 9 M | 90 M | *does not load* | **9.2 s** | — |

Across that **100×** range in fiber count the aggregate grows **1.19×**, and over the 10× where
the strand tier can still be measured at all it grows **4.6×**. That is the property the tier
exists for. The last two rows are the other half of it: at 3 M strands and above the strand tier
dies with `error: bad allocation` (30 M `CurveSeg`s plus a BVH over them), while the aggregate —
which deletes the fibers as soon as it has summarised them — renders in about the same time as
the smallest coat in the table.

(Before v0.179.0 the tier was a 3.8× *loss* and scaled just like the strands, because making
fibers invisible was done at the BVH leaf rather than by removing them from the tree; before
v0.180.0 it kept them in memory. See `known-issues.md` for both.)

It is also **accurate**: developed through one shared `-exposure-anchor`, the aggregate's
scene-linear mean luminance over the coat lands **0.9 %** below the strand reference (0.9989 of
it over the whole frame). It composes with fog correctly (the first collision in a union of
independent media is the minimum of their independent free flights, which is exactly how the two
are sampled), and it deliberately does **not** combine with `-dual-scatter`: dual scattering is
an analytic stand-in for the very multiple scattering this path now simulates directly.

**It saves memory too, which is what makes the last two rows possible.** Since v0.180.0 the
fibers are *deleted* once the density field and the orientation table have been built from them —
and deleted **before** the BVH is built, not after, because the BVH build over the coat *is* the
memory peak (at 9 M segments it reserves 2 N nodes × 64 B = 1.15 GB on top of a `BuildPrim` and
an `Aabb` per primitive and the 720 MB of segments themselves). Freeing afterwards would have
returned the memory without ever letting a bigger coat load.

| coat | before | after |
|---|---|---|
| 900 k strands / 9 M segments | 2221 MB peak | **875 MB** |
| 3 M strands / 30 M segments | `error: bad allocation` | **2669 MB** |
| 9 M strands / 90 M segments | `error: bad allocation` | **7796 MB** |

The deletion is skipped automatically whenever something still needs the geometry — `-fur-lod`
(its near tier traces strands), `-dual-scatter`, `-raster` / `-explore` / `-anim` / `-loom`, or a
camera whose mode is not backward `R`/`W`, in which case the run says so:

```
[fur-volume] keeping the strands: mode B traces fiber geometry directly (only backward R/W
             renders the coat as a medium)
```

`-fur-keep-strands` forces that same behaviour by hand. The image is unaffected either way: the
dropped and kept renders are byte-for-byte identical, and both are byte-for-byte identical to
what v0.179.0 produced.

Two things are genuinely lost, both from the same cause — a collision knows its cell, not a
strand. There is no `u`/`v`, so a hair material whose colour comes from a texture or pattern
reads at the default hit's coordinates (the same class of approximation as `-dual-grid`'s
textured `σ_a`); and per-strand silhouette detail is gone by construction, which is the
point of a far tier and the reason it is opt-in rather than automatic.

##### Choosing a tier (`-fur-lod`)

`-fur-volume` on its own is a *mode*: every path goes through the medium, however close the
camera is. `-fur-lod` makes it a *decision*, and the decision is about what a pixel can see.

The ruler is the width of one pixel where the coat starts, measured in fiber diameters —
`Camera::footprintPerDist(1)` times the distance at which the camera ray enters the coat's
bounding box, over the grid's length-weighted mean fiber diameter. Below `d0` diameters a
strand still has a silhouette worth tracing and the path uses the strands; above `d1` it does
not and the path uses the medium.

| Flag | Default | Meaning |
|---|---|---|
| `-fur-lod [d0[:d1]]` | off; `1:4` when given | Trace strands while a pixel is narrower than `d0` fiber diameters at the coat, the aggregate once it is wider than `d1`, stochastic crossfade between. Implies `-fur-volume`. One number sets `d0` and puts `d1` two octaves up. |

Three things about it are deliberate.

**The ruler is the pixel, not the sample.** `footprintPerDist(1)`, never
`footprintPerDist(spp)` — which is the opposite of what the `fw` shading footprint does, and
the one part of this that is easy to get backwards. `fw` band-limits a sampler that cannot
average over its own pixel, so more samples must relax it. LOD is not that: if a fiber is
thinner than a pixel, *no* number of samples will put its silhouette into the final image —
the reconstruction filter averages it away, and the aggregate is precisely that average. A
ruler that shrank with `-spp` would make a converged render pick a different tier from its own
preview, which is exactly the pop the flag exists to prevent.

**The crossfade is stochastic, and per path.** Inside the band each path flips one coin
against a smoothstep of the footprint. Not a weighted sum of two renders, because a blend
needs *both* estimators evaluated — in the band that costs more than either tier alone, and it
would still have to reconcile two incompatible visibility conventions inside one path. A coin
costs nothing, is unbiased for the same blend, and mode `R` already averages hundreds of paths
per pixel, so what the image shows is the blend and not the coin. Smoothstep rather than a
linear ramp so that the derivative vanishes at both ends and neither edge of the band is
itself an edge.

**The choice is sticky.** A path decides once, on its first segment, and a gather ray or a
`-herosplit` re-entry inherits it rather than re-rolling. A path that half-believed in the
strands would test visibility against geometry its own vertices were not built from — the
aggregate vertex skips fibers and multiplies in `exp(−τ)`, the strand vertex tests them
directly, and mixing the two inside one path double-counts the coat.

**Outside the band it costs nothing, exactly.** No coin is flipped unless the footprint is
*inside* [`d0`, `d1`], so the random stream is untouched and a render below `d0` comes out
**byte-identical** to one with no `-fur-lod` at all, while one above `d1` is byte-identical to
plain `-fur-volume`. Measured on a 90 k-strand coat at 200×150, 400 spp, sweeping the
threshold so the same geometry walks the whole band (coat-only scene-linear mean luminance;
all seven renders landed on the same auto-exposure):

| threshold | coat mean Y | vs. strands | time |
|---|---|---|---|
| *(strands, no flag)* | 0.67641 | — | 28.5 s |
| `-fur-lod 100:200` | 0.67641 | byte-identical | 33.3 s |
| `-fur-lod 40:80` | 0.67641 | byte-identical | 32.0 s |
| `-fur-lod 24:48` | 0.67641 | byte-identical | 29.4 s |
| `-fur-lod 12:24` | 0.67620 | ×0.9997 — in the band | 36.5 s |
| `-fur-lod 4:8` | 0.67353 | ×0.9957 | 90.6 s |
| *(`-fur-volume`)* | 0.67353 | ×0.9957, byte-identical to `4:8` | 90.8 s |

The two endpoints are 0.43 % apart, which is the real reason the transition does not pop: the
tiers already agree on brightness, so the fade only has to hide a change in *noise character*.

`-checkfurvol` §9 covers both halves: that the entry distance leaves exactly zero optical
depth behind it (checked against the grid march, not against itself), and that the realised
aggregate fraction tracks the smoothstep it claims — monotonically, and *exactly* 0 and 1 at
the two ends, since a coat that is one-in-a-thousand aggregate at point-blank range is a coat
with sparkling holes in it.

**Parametric records.** A **record** is a named bank of per-channel look-up tables over
a shared scalar domain `[lo,hi]`. A single per-hit **driver** scalar samples every
channel at once, and each channel whose name matches a material slot fills that slot at
the driven value — so one expression coordinates a sweep across a material's slots
(`reflect` → diffuse albedo, `roughness` → glossy roughness). Colour channels list
prefixed spectrum refs and interpolate in linear RGB (then upsample back to a
reflectance); scalar channels list pattern expressions (the same math VM as procedural
patterns). `interp nearest|linear|smooth` selects the sampling mode — `smooth` is a
monotone Fritsch–Carlson cubic (no overshoot).

```
grad = range 0-1 [
    reflect  spectrum:steel  spectrum:gold  spectrum:copper   # steel -> gold -> copper
    interp   smooth
]
sphere { center 0 0 0  radius 1  material grad(u) }                   # sweep along u
sphere { center 2 0 0  radius 1  material grad(noise(9*x,9*y,9*z)) }  # mottled by noise
```

**Inline colour channels.** A colour channel doesn't have to name pre-declared spectra:
tag the channel with any colour head — `rgb`, `hsv`, `hsl`, any upsampler/emission
variant (`rgbmeng`, `rgbsmits`, `hsvillum`, `hslline`, …), or a user upsampler
(`rgb:<name>`) — and write the triples inline.
The tag fixes arity 3, so each group is one stop, and the components go through exactly
the same evaluator as a top-level `spectrum "x" = rgb …` declaration:

```
palette = range 0-1 [
    reflect  rgb 0.9 0.1 0.1, 0.1 0.9 0.1, 0.1 0.1 0.9   # red -> green -> blue
    tint     rgbmeng 0.15 0.65 0.85                       # a lone stop needs no comma
]
```

**Stop delimiters** form a **precedence ladder**: whitespace binds tightest (like `×`),
comma looser (like `+`), and `[ ]` are the parentheses. Structure comes from the
delimiters alone — a channel's arity only validates — so these are all the same channel:

```
reflect  rgb 0.9 0.1 0.1, 0.1 0.9 0.1        # comma-separated triples
reflect  rgb [0.9 0.1 0.1] [0.1 0.9 0.1]     # bracketed groups
reflect  rgb [0.9 0.1 0.1, 0.1 0.9 0.1]      # one bracketed comma list
```

Parens `( )` are *not* a rung — they're reserved for expressions, so a parenthesised run
is opaque and `0  clamp(u,0,1)  1` stays three stops. A channel line using none of
`,` `[` `]` and no colour tag reads exactly as it always did, so the ladder is a strict
addition: no existing scene reparses differently. Position pins are the orthogonal
`p:<pos>` prefix and work in either spelling.

Bind a record to geometry with the inline `material NAME(driver)` form, where `driver`
is any pattern expression evaluated per hit (`x y z nx ny nz r u v f`, `noise(…)`, …).
A record driving the **reflect/albedo** *or* **roughness** slot runs on the **GPU**
forward, backward, **and BDPT (`D`)** tracers (the LUT/stop programs + driver upload to
the device and are sampled by device twins of the CPU sampler; mode `D`'s connection BSDF
reconstructs the per-hit point to sample the driver). Fallback is automatic. See FTSL.md
§7.5 for the full grammar.

**Materials are parameterized bundles.** A material property is an expression over
*named inputs*, so a material is itself a function whose free-input set is the union of
its properties' free inputs. Applying it at a use site binds those inputs across the
whole bundle at once:

```
pattern "rough_ua" { expr "0.5*a*(0.2+0.8*u)" }        # free inputs: a, u
material "gold" { type glossy  reflect spectrum:gold
                  roughness pattern:rough_ua  albedo_default 0.5 }

sphere { center 0 0 0  radius 1  material gold(u=v,a=1) }  # bind u<-v, a<-1
sphere { center 2 0 0  radius 1  material gold(u=v a=1) }  # identical — same ladder
sphere { center 4 0 0  radius 1  material gold(u=v) }      # partial: a -> albedo_default
sphere { center 6 0 0  radius 1  material gold(0.5,a=1) }  # positional binds the last free input
```

Bindable inputs are the surface intrinsics `x y z nx ny nz r u v f` plus **`a`** —
albedo, the one input with no per-hit intrinsic, resolved at load time either to what a
use site binds or to the material's `albedo_default` (default `1.0`). Binding is pure
substitution into the postfix program, so an applied material is an *ordinary* material:
no environment, no runtime indirection, and a material nobody applies is bit-identical
to before. `ftrace -checkbind` pins the algebra (splice == inlining, simultaneity,
identity). See FTSL.md §7.6.

You can also read **one property** off an already-declared material and use it as a value
elsewhere — `reflect src.reflect`, `reflect src.reflect(u=v)`, `roughness other.roughness`.
The handle is the **slot keyword**, since FTSL properties are written with the slot keyword
and never carry a quoted name. The argument list is the same one above, so an unbound `a`
resolves against the **source** material's `albedo_default` — the property carries the
source's notion of albedo with it. A reference carries both the base spectrum *and* the
slot's per-hit pattern, and composes (multiplies) with the reader's own `<slot>_map` rather
than clobbering it; a record-driven, texture-bound, or un-appliable pattern slot is refused
rather than approximated. `ftrace -checkprop` pins it against hand-written twins. See
FTSL.md §7.7.

---

## Spectra (SPDs, reflectances, indices)

Anywhere a spectrum is expected (`spd`, `reflect`, `ior`, …) you can write:

- **`preset:<name>`** — illuminants and light sources:
  - **Blackbody / daylight:** `bb<K>` Planckian (e.g. `bb6500`), `sun`,
    `d65`/`daylight`, `a`/`incandescent`.
  - **White LED:** `led` (neutral), `led-warm`, and `led<K>k` phosphor LED at a colour
    temperature (e.g. `led4000k`).
  - **Colored LED:** single-die narrow-band emitters `led-violet`, `led-royal-blue`,
    `led-blue`, `led-cyan`, `led-green`, `led-amber`, `led-red`, `led-deep-red`
    (measured die SPDs, Brendel 2021, CC BY-SA 4.0).
  - **Fluorescent:** `fluorescent`/`cfl` (generic compact-fluorescent model) plus the
    measured CIE F-series `f2`/`cool-white`, `f7`/`daylight-fl`, `f11`/`triphosphor`.
  - **Gas-discharge lamps:** `hps`/`sodium` (high-pressure sodium),
    `lps`/`sodium-low` (low-pressure sodium), `mercury`/`hg` (mercury vapor),
    `metal-halide`/`mh` (analytic line model), plus measured ceramic-metal-halide
    SPDs `cmh`/`cmh-3000k` (warm white) and `cmh-4200k` (cool white), digitized from
    the GE ConstantColor CMH G12 datasheet and colour-matched to its published
    chromaticity.
- **`rgb r g b`** — Jakob–Hanika sigmoid upsampling to a reflectance spectrum
  (round-trips under D65).
- **`hsv h s v`** — an HSV colour (hue `h` in `[0,1]` turns and *wraps*, so a hue
  swept over a loop cycles the whole wheel seamlessly; `s`/`v` in `[0,1]`),
  converted to RGB and then upsampled exactly like `rgb`.
- **`hsl h s l`** — an HSL colour on the same wrapping hue wheel, but `l` is
  *lightness* (`l=0.5` is the pure hue, `l→1` white, `l→0` black; matches CSS);
  `s`/`l` in `[0,1]`. Converted to RGB and upsampled exactly like `rgb`.
- **`rgbline r g b [sigma]`** (also `hsvline …`, `hslline …`) — the
  *dominant-wavelength* form: instead of a broadband reflectance, map the colour to a
  single dominant wavelength (the standard spectral-locus construction — a ray from the
  D65 white point through the colour's chromaticity to the spectral horseshoe) and emit
  a **narrow Gaussian line** there. A near-monochromatic source, so glass disperses it
  correctly. Line width defaults to the colour's saturation (a vivid colour → tight
  spike; a pale one → a broad band tending back to white) or is forced by an explicit
  `sigma` in nm. Purples/magentas (no real dominant wavelength) become a two-line
  violet+red mix. Meant for **lights** (`spd rgbline 0 0 1`); a reflectance has no
  single wavelength, but the form is accepted anywhere a spectrum is.
- **`rgbillum r g b`** (also `hsvillum …`, `hslillum …`) — the Jakob–Hanika
  *illuminant* upsample: the **emitter analogue of `rgb`**. Where `rgb` fits a bounded
  (0,1) reflectance under D65, `rgbillum` fits a smooth, full-spectrum **emission** SPD
  — modelled as `A·sigmoid(quadratic)` so the magnitude is unbounded — whose integral
  under the *bare* CIE observer reproduces the colour exactly (round-trips to <0.001 for
  every colour, including saturated primaries and white). Unlike `rgbline` this is a
  broadband source, not a monochromatic spike, so it reads as a natural coloured light
  rather than a laser line. Meant for **lights** (`spd rgbillum 1 0.6 0.2`); accepted
  anywhere a spectrum is.
- **`rgbsmits r g b`** (also `hsvsmits …`, `hslsmits …`) — the classic **Smits 1999**
  RGB→reflectance upsampler: the colour is decomposed additively over seven tabulated
  basis reflectances (white / C M Y / R G B) sampled at 10 wavelengths. A **selectable,
  lower-fidelity alternative** to the default `rgb` (Jakob–Hanika) fit — cheaper and
  historically standard, but rounds sRGB back to within only ~0.07 (vs `rgb`'s <0.001).
  Produces a valid `[0,1]` reflectance, so it's a *material* upsampler like `rgb`; offered
  for comparison / when a scene wants the Smits basis specifically.
- **`rgbbox r g b`** (also `hsvbox …`, `hslbox …`) — the simplest RGB→reflectance
  upsampler: a **calibrated 3-box** spectrum, one flat step per band (blue 400–500,
  green 500–600, red 600–700 nm) whose three heights are solved from a fixed 3×3 matrix
  so the reflectance integrates back to the requested linear-sRGB colour *exactly*
  (round-trips to <0.02 — the tightest of the reflectance upsamplers). Cheap and analytic
  but blocky (hard band edges, no smoothness), so it's the baseline against which `rgb`
  (Jakob–Hanika) and `rgbsmits` trade fidelity for smoothness. A valid `[0,1]`-clamped
  *material* reflectance like the others.
- **`rgbmeng r g b`** (also `hsvmeng …`, `hslmeng …`) — the **Meng 2015** upsampler: of
  all physical reflectances that produce the requested colour, take the **smoothest** one
  (the minimum of `Σ(s[i+1]−s[i])²`), read from a baked table over the sRGB chromaticity
  triangle. This is the **highest-fidelity** of the four: it round-trips sRGB to <0.0001
  *and* is provably smoother than the `rgb` (Jakob–Hanika) fit for the same colour, since
  smoothness is exactly what it minimises. That matters whenever a reflectance is seen
  under a strongly **non-D65** light or **dispersed** — all four upsamplers agree under
  D65 by construction, but only the reconstructed *shape* decides the colour under a
  tungsten or sodium source, and a smooth shape is what real pigments have. Slightly more
  memory than the analytic fits (a ~140 KB table) and a table lookup instead of a solve.
  A valid `[0,1]`-clamped *material* reflectance like the others.
- **`rgb:<name> r g b`** (also `hsv:<name> …`, `hsl:<name> …`) — **your own upsampler**.
  The five heads above are a closed set of built-in fits; this one names an
  `upsample "<name>" { expr "f(r, g, b, w)" }` block declared in the scene, so a scene
  that needs a mapping none of them provides supplies the function itself rather than
  picking the least-wrong built-in:

  ```
  spectrum "prim_r" = gaussian center=620 sigma=40
  spectrum "prim_g" = gaussian center=540 sigma=40
  spectrum "prim_b" = gaussian center=460 sigma=40
  upsample "basis" { expr "r*spec:prim_r(w) + g*spec:prim_g(w) + b*spec:prim_b(w)" }
  material "m" { type diffuse  reflect rgb:basis 0.25 0.55 0.85 }
  ```

  The body is a pattern-VM expression over a **disjoint** vocabulary — there is no hit
  point here, so it sees only `r`, `g`, `b` (the colour, linear sRGB), `w` (wavelength
  in nm), `pi`, the usual functions, and **`spec:<spectrum>(w)`**, which samples a
  declared `spectrum` block at the queried wavelength. That last one is what makes a
  **measured basis** expressible (weight real primary curves by the three channels)
  rather than only closed-form arithmetic; it is in scope *only* inside an `upsample`
  body, since an ordinary pattern has a hit point but no wavelength. Because `r` means
  RED here and radius in the surface vocabulary, every surface/shading variable is
  rejected **by name** with a message saying so, rather than silently reinterpreted.
  The triple is converted to linear sRGB *before* the body runs, so all three heads
  feed identical `r, g, b`. Evaluated per queried wavelength, not pre-tabulated, so a
  narrow emission line isn't quietly band-limited. Blocks resolve lazily by name
  (declaration order is irrelevant). Usable everywhere a colour head is, including a
  record channel's inline-colour tag. See `scenes/_upsample.ftsl`; pinned by
  `-checkupsample`.
- **`table { 400:0.05 450:0.12 … }`** — a measured/tabulated spectrum. Interpolated
  **piecewise-linear** by default; add an **`interp=cubic`** flag among the entries
  (`table { interp=cubic  400:0.05 … }`) for a **monotone cubic (PCHIP)** curve —
  C¹-smooth yet shape-preserving, so it never overshoots (a value stays within its
  neighbouring samples, so a reflectance/absorption can't ring negative the way a plain
  spline would). Cubic is worth it for **sparse** control points where linear kinks
  show; for dense data it matches linear. Outside the sampled range the value is held
  flat at the nearest endpoint (no extrapolation).
- **`file:<path>`** — load a measured curve (SPD, reflectance, or n(λ)) from an
  external CSV/whitespace data file (`#` comments, a header row, `wavelength_nm,value`
  rows); the runtime ingestion point for the data under `data/`. E.g.
  `spd file:data/illuminant/f2.csv` (see `scenes/measured_spd.ftsl`). Same
  interpolation controls as `table`: append **`interp=cubic`** for monotone-cubic
  (`absorb file:data/absorb/red.csv interp=cubic`), else piecewise-linear. If the file
  doesn't span the render's spectral range a one-line **coverage warning** is printed
  (the tails are held flat, not extrapolated).
- **`glass:<name>`** — dispersive index via Sellmeier: `BK7`/crown, `SF10`/flint,
  `silica`/fused-silica, `sapphire`, `diamond`, two lead crystals, plus Cauchy fits
  for `water`, `ice`, `acrylic`/PMMA, `polycarbonate`, constant indices for
  xenon gas: `xenon`/`Xe` at STP, `xenon-lamp` for a running short-arc lamp's fill, and
  measured tables for `cubic-zirconia`/`cz`, the fake diamond, and `titania`/`TiO2`,
  titanium dioxide as a thin film, the coating (see *Titania coatings* under Materials).
  The lead crystals:
  - `tableware-crystal`/`lead-crystal`/`LLF1` matches cut-crystal glassware. EU "lead
    crystal" needs at least 24 % PbO and n_D ≥ 1.545, which lands near Schott LLF1
    (n_d 1.548, V_d 45.8). Use it to match a real decanter or wine glass.
  - `crystal`/`F2` is the denser Schott F2 (n_d 1.620, V_d 36.4), with
    1.4× LLF1's F-to-C spread, so its caustics carry more colour. The gallery's
    caustic pieces are cut from it.
- **`metal:<name>`** — measured metal reflectance: `Au`/`gold`, `Ag`/`silver`,
  `Cu`/`copper`, `Al`/`aluminium`, `Cr`/`chromium`, `brass`.
- **`reflectance:<name>`** — measured natural-material diffuse reflectances:
  `leaf`/`vegetation`, `skin`/`skin-light`, `skin-dark`, `snow`, `soil`/`dirt`,
  `brick`/`red-brick`, `concrete`.
- **`filter:<name>`** — gel/Wratten filter transmittances T(λ) (for a `filter`
  material's `transmit`): the **complete 84-filter Kodak Wratten set**, named
  `wratten-<n>` (e.g. `wratten-25`, `wratten-34a`, `wratten-47b`). Descriptive
  aliases resolve too: `red-25` (`red`), `deep-red-29`, `orange-21`, `yellow-12`,
  `green-58`, `blue-47`, `deep-blue-47b`, `magenta`, `cyan`, ….
- **`spectrum "name" { … }`** blocks to define and reuse a named SPD.

The `glass:`, `metal:`, `reflectance:`, `filter:` and `preset:` (illuminant) presets —
plus the whole-material `preset <name>` recipes and the named light presets — are a
**drop-in spectral asset library**: their data lives in external files under
`data/{glass,metal,reflectance,illuminant,filter,material,light}/`, loaded at runtime — add a
file to a category directory and it resolves by name with **no rebuild** (the
lowercased filename is the preset name; a `# aliases:` header line adds more). The
`material/` and `light/` files are *bundles* that group several envelopes plus scalars
into one named asset (a thin-film material owns an index curve, a substrate-extinction
curve and film thickness/index at once). Only the data is external; the dispersion
evaluators, interference/BSDF math and light models stay in the renderer. See
`data/README.md`.

### Spectral representation vs. other renderers

*How* a renderer carries colour along a light path decides whether it can split
dispersion correctly. There are three representations, and ftrace sits at the
physically-strictest end:

1. **RGB triple** — three channels ride every ray/photon. Cheap, but colour is
   already collapsed into R/G/B, so a dispersive interface (prism, lens, water)
   cannot fan wavelengths into different directions: no true dispersion.
2. **Co-sampled full spectrum** — one ray/photon carries *all* N spectral bins at
   once (a whole SPD per sample). Spectrally correct in energy, but because every
   wavelength rides the *same* photon it still physically cannot land in different
   places per wavelength — so **dispersive caustics through a photon map don't
   split** (they stay energy-correct but colour-averaged).
3. **One wavelength per photon** (ftrace) — each photon carries a single λ, refracts
   at *that* wavelength's index, and lands where *that* colour focuses. Dispersive
   caustics split into true spectral colour for free. The modern **hero-wavelength**
   schemes are the same idea softened: a few stratified wavelengths share one "hero"
   λ that drives the path (which is why they, too, can disperse).

**"Accurate" splits into two independent axes, and ftrace is only unique on the
second:**

- **Spectral energy accuracy** — right colour under odd illuminants, metamerism,
  saturated lights, fluorescence: everything RGB's three channels smear. *Every*
  full-spectrum renderer below is as accurate here as ftrace, and the hero-wavelength
  ones (PBRT-v4, Mitsuba 3) reach it with *less* noise by carrying four wavelengths
  per path. **We claim no edge on this axis** — and ftrace now closes the noise gap on
  the **CPU** tracers — the **backward reference tracer (`-mode R`)**, the
  **forward light tracers (`-mode A/B/C`)**, the **photon-mapping modes (`-mode M/S`)** and
  **BDPT (`-mode D`)** — plus the **GPU megakernel** (forward modes `A/B/C`, the `M`
  photon-map deposit, the backward reference `R`, and BDPT `D`)
  all use hero-wavelength sampling (a hero λ plus 3 stratified secondaries riding one
  shared BVH walk, secondaries de-hero'd at the first dispersive interface — Wilkie et
  al. 2014 / PBRT-v4 `TerminateSecondary`), so they reach a given colour-noise level in
  fewer samples (measured ~0.77× chroma-noise RMS at equal photons in the light tracers,
  ~0.87× in the photon map, ~0.77× in GPU mode `R`, ~0.80× in BDPT on a glass-sphere
  Cornell box — which de-heros at the glass — and as low as **0.38–0.49× chroma with
  0.55–0.63× luma** on saturated coloured interiors where the bundle rides the whole
  path) while dispersion stays bit-for-bit intact.
  For photon mapping each traced path deposits all its live wavelengths as per-λ photon
  records, so total stored energy is unchanged. In BDPT *both* subpaths carry the same
  bundle and every connection is evaluated per-λ with a single shared MIS weight (all the
  pdfs are hero-driven); glossy vertices are connectible there, so — unlike the
  unidirectional tracers — mode `D` keeps the bundle alive across glossy bounces, and it
  likewise rides straight through **mirrors** and **gel filters**, whose outgoing direction
  doesn't depend on λ either (worth **0.47× chroma / 0.57× luma** noise on a
  mirror-and-Wratten-gel box, where de-heroing at the first mirror had left hero buying
  almost nothing). Mode `D`
  is hero-capable on **both** backends, and the CPU and GPU BDPT agree to 0.03%.
  The **backward tracer (`-mode R`)** and the **forward tracers (`A/B/C`, and the `M`/`S`
  photon deposit)** do the same on both backends: mirrors, gel filters and glossy lobes
  keep the bundle, and — more importantly — every Russian
  roulette along the path survives on the *strongest* live wavelength rather than on the
  hero's own, so no wavelength is ever amplified by a `ρ(λᵢ)/ρ(λ_hero)` ratio. On
  saturated (strongly coloured) diffuse interiors that ratio used to cancel the whole
  benefit; mode `R` there went from "hero buys nothing in luma" to **0.42–0.52× noise
  RMS on luma *and* chroma** — a 4× variance cut for 1.35× the time, i.e. ~2.9× faster
  to a given noise level. The forward tracers gain less, because they share only the
  main path's BVH walk while the per-λ camera splat / photon deposit costs a full 4×:
  ~1.1× luma and 1.3–1.8× chroma at equal GPU time (1.3× / 2.1× on CPU). Before the
  fix hero was a net *loss* in both — up to 2.8× the luma noise of plain single-λ on a
  glossy/translucent interior.
  Hero collapses to a single continuous
  wavelength the instant dispersion matters, so it *keeps* the forward photon map's true
  caustic splitting (below) rather than trading it away. **VCM/UPS (`-mode U`)** carries the
  bundle too, on **CPU *and* GPU**: both subpaths of a path index are drawn from one bundle, so its
  vertex *connections* are exact per-λ like BDPT's, while its vertex *merges* — the one
  strategy that crosses paths — key off each stored light vertex's own wavelengths. Measured
  on a Wratten-58 gel + mirror box, **0.51× noise RMS** at equal passes, agreeing with the
  single-λ estimator to 0.02 %; on the GPU it is **0.72–0.82× chroma noise** for 1.5–1.7× the
  time across four stress scenes, and the two backends agree to 0.03 %. Still single-λ **by
  design or pending work**: the **GPU wavefront** backend (`-wavefront` — hero forces the
  megakernel). Scenes with a GRIN volume or a finite-lens camera stay single-λ everywhere.
  **Participating media** keep the bundle in **CPU modes `R` (0.375.0) and `D` (0.375.2)** and
  **GPU mode `R` (0.379.0)** when
  every medium's extinction is flat in λ — the common grey fog, cloud or rain, whose free flights
  are then the same for every wavelength (measured in mode `D`: 4.25× less chroma noise in fog,
  3.96× in rainbow rain, unbiased; on the GPU in mode `R`, 5.4× in fog and 5.0× in rain); in every
  other mode (mode `J` included, whose beam merges are single-λ, and GPU mode `D`), and for a
  medium whose extinction varies with λ, a scene with media is still single-λ. In mode `R` (on the GPU too since 0.380.0, rainbows since 0.379.0) a **hair fiber**
  and a **`phase rainbow`** scatter keep the bundle too, by *spectral MIS* (Wilkie et al. 2014): their lobes move with λ but
  smoothly, so the hero samples the direction, every wavelength carries its own value, and the
  path is weighted by the balance heuristic over which wavelength could have been the hero. On
  `gallery_rain` that turns the hair's rainbow speckle into ordinary grain: 3.65–4.31× less
  chroma noise on fur, fog and rain test scenes, for ~1.35× the time per sample on the CPU
  (on the GPU, fur: 3.95–4.4× less for ~1.17× the time). Mode `D` keeps
  the bundle through both as well, each wavelength carrying its own value over the hero's
  density, with BDPT's strategy weights taken at the hero: weighting those per wavelength too
  was measured to remove no noise on fur and ~5 % of the variance in rain, for ~17 % more time,
  so it is not done. The exception is fur whose `medulla` scatters at some of the bundle's
  wavelengths and not others (its `medulla_sigma_*` spectra vanish over part of the band): a solid
  fiber's narrow lobes are too poor a density for a medulla's wide ones, so there mode `D` goes on
  with the hero alone from that fiber (0.377.1; it read 5 % bright before). Mode `W` splits the
  bundle at a fiber, one sub-path per wavelength, as it
  does at glass. The built-in `-fog` keeps the bundle like any grey medium.
  **Modes `R` and `W` draw a camera path's wavelengths through a window over the visible band**
  (0.377.0, CPU and GPU): the density is the scene's emission spectrum (its lights, plus a fire's
  Planck spectrum) times a window, and the film divides out the difference, so the image is the
  same and only the noise moves. Drawn by the emission alone, as before, samples went wherever
  the lights put power, seen or not: a 1500 K fire puts most of its power in the near infrared.
  Mode `R`'s window is pbrt-v4's visible-wavelength density 1/cosh²(0.0072 (λ − 538)); against
  the old draw, at `-heroc 4`, it measured 0.61× the luminance and 0.73× the chroma variance on a
  Cornell box, about even under a spiky triphosphor lamp, and 0.07× / 0.11× on a fire-lit
  scene. Mode `W`'s is flat over 400–700 nm, so inside the band its fixed wavelengths stay
  spaced by the light as before (its 1-spp colour is unchanged under ordinary lights), and
  stop going to waste in the infrared. Weighting by the eye's response x̄ + ȳ + z̄ instead was
  measured and rejected: it costs chroma noise under spiky lights, and multiplied mode `W`'s
  1-spp colour error by five. `FTRACE_CAM_VIS=0` restores the old draw for comparison
  (`tools/check_cam_vis.py`).
  The bundle size is runtime-configurable with **`-heroc N`** (default 4, range 1–8);
  `-heroc 1` turns hero off, reducing every hero tracer (CPU and the GPU megakernel)
  bit-identically to the classic single-λ estimator. **Do not do that in mode `W`.** Mode
  `W` defaults to the widest bundle (`8`) because at 1 spp the `N` hero wavelengths *are*
  the whole spectral quadrature — there are no further samples to average a collapse away,
  so `-heroc 1` there does not make a dispersive surface noisier, it makes it **wrong**
  (a Cornell `glass:SF10` sphere renders a flat green ball: 46.85 pp of chroma error against
  0.82 pp at the default, measured in 0.138.0). It also buys almost nothing: mode `W` is traversal-bound, so its
  full 8-wavelength bundle measures at **2.7 %** of frame time over a single wavelength
  (versus 61 % in mode `R`). Passing `-heroc 1` to a batch mode-`W` render on a scene with a
  dispersive dielectric, thin film, grating, multilayer, layered coat or fluorescence now
  prints a warning naming the material.
  **`-herosplit`** changes the dispersive-event policy from terminate-secondaries to
  **split**: all `N` wavelengths carry on, each refracting along its *own* per-λ
  direction, so one bundle fans out into `N` monochromatic sub-paths through the glass.
  Both policies are unbiased and converge to the same image; splitting resolves the
  chromatic spread of a prism / rainbow / dispersive caustic *geometrically* instead of
  stochastically over many photons. On a dispersive `glass:SF10` flint-sphere Cornell box
  that is worth **0.70× the chroma noise and 0.89× the luma noise inside the caustic** (and
  0.80× / 0.92× over the whole frame) **at equal wall clock** — the extra traversal past
  the split is linear, not exponential (once monochromatic a sub-path never re-splits) and
  is paid only by the photons that actually reach the glass, so it costs just **1.11×** per
  photon there. It stays opt-in because that ratio is scene-dependent: a scene that is
  mostly glass pays much more of it. The backward tracer (`R` and `W`) honours the flag on
  **both the CPU and the GPU**; CPU forward modes `A`/`B`/`C` and the `M`/`S` photon deposit
  honour it too, while the GPU *forward* megakernel still de-heros and can adopt it later.
  **Mode `W` always splits, flag or no flag** — its λ lattice is shared by every
  pixel, so terminating the secondaries would mistint the *whole frame* rather than add
  noise. Splitting is what makes glass come out right at `-spp 1` there.
- **Dispersion — colours actually splitting** through a prism / lens / water. Only
  the single-λ (ours) and hero-wavelength (PBRT-v4, Mitsuba 3) schemes get this right;
  co-sampled spectral (PBRT-v3, Mitsuba 0.x) and every RGB pipeline cannot.

Where popular physically-based renderers fall (verified against their docs/source;
see sources below):

| Renderer (engine) | Default colour | Spectral mode | Per-path/photon carrier |
|---|---|---|---|
| **ftrace (this — forward photon)** | spectral | always | **hero wavelength, 4 λ/photon (CPU A/B/C, R, photon-map M/S, BDPT D & VCM U; GPU megakernel A/B/C, M, R, BDPT D & VCM U); 1 λ on the GPU wavefront only** — true dispersive caustics either way |
| PBRT-v3 (SPPM photon map) | RGB | compile-time (`SampledSpectrum`, ~30 bins @ 10 nm) | **co-sampled: all bins on one photon** — no split |
| Mitsuba 0.x (`ptracer`/`ppm`/`sppm`) | RGB | compile-time (`SPECTRUM_SAMPLES`, e.g. 15–30) | **co-sampled: all bins per sample** — no split |
| PBRT-v4 | spectral | always | hero wavelength, 4 λ/path (default, recompilable) |
| Mitsuba 3 (`*_spectral` variant) | RGB build variant | build variant | hero wavelength, 4 λ/ray |
| Maxwell Render | spectral | always | full-spectral transport¹ |
| Indigo Renderer | spectral | always | full-spectral transport¹ |
| LuxCoreRender | RGB (sRGB) | on-demand only (dispersion) | RGB; spectral only at a dispersive glass event |
| Blender Cycles | RGB | fork/experimental only | RGB |
| Arnold | RGB | — | RGB |

The **two forward light tracers that carry every wavelength on a single photon** are
the *spectral* builds of **PBRT-v3** (`SampledSpectrum`) and **Mitsuba 0.x**
(`SPECTRUM_SAMPLES` > 3): both are RGB by default and, even compiled spectral,
co-sample the whole SPD per photon — so neither reproduces colour-split dispersive
caustics in its photon map.

To be clear, **ftrace is not uniquely spectrally accurate** — Maxwell, Indigo and the
spectral builds of PBRT/Mitsuba integrate the true spectrum just as faithfully (and
PBRT-v4 / Mitsuba 3 do it with *less* colour noise). What is unique here is the
**pairing**: ftrace is the only renderer in this table that couples *accurate
single-wavelength photons* with a *forward photon map*, so true dispersive **caustics**
— focused, colour-split light, a rainbow thrown through a glass of water onto a table —
fall straight out of the forward pass. Pure path tracers (PBRT-v4, Mitsuba 3) disperse
a directly-seen ray correctly but struggle with *caustics* regardless of how good their
spectral model is; the fully-spectral bidirectional/MLT tracers (**Maxwell**, **Indigo**)
reach caustics by a different, costlier route; **LuxCoreRender**, **Cycles** and
**Arnold** are RGB pipelines (LuxCore invokes a single wavelength only at a dispersive
glass hit). ftrace pays for the combination with more photons for chromatic smoothness —
the price of one wavelength at a time.

¹ Maxwell and Indigo document spectral transport end-to-end, but do not publicly
specify whether a path samples one wavelength or co-samples many — so their
per-path carrier is left unqualified here.

*Sources:* [pbrt-v4 spectral representation](https://pbr-book.org/4ed/Radiometry,_Spectra,_and_Color/Representing_Spectral_Distributions),
[Wilkie et al. 2014, *Hero Wavelength Spectral Sampling*](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.12419),
[Mitsuba 3 spectral variants](https://mitsuba.readthedocs.io/en/latest/src/key_topics/variants.html),
[Indigo — spectral throughout](https://indigorenderer.com/features),
[Maxwell Render features](https://maxwellrender.com/features/),
[LuxCoreRender — spectral on demand](https://forums.luxcorerender.org/viewtopic.php?t=1728),
[Cycles — RGB (spectral is a fork)](https://devtalk.blender.org/t/thoughts-on-making-cycles-into-a-spectral-renderer/2192).

---

## Lights

`light <subtype> { … }`:

| Subtype | Description | Key parameters |
|---|---|---|
| *(default)* area | Rectangular area light | `origin`, `u`, `v`, `normal`, `spd`, `hide_camera`, `two_sided` |
| `sphere` | Spherical area light (an ellipsoid under an uneven scale: an emissive mesh) | `center`, `radius`, `spd` |
| `cylinder` | Cylindrical tube light (elliptic under an uneven scale: an emissive mesh) | `center`, `axis`, `length`, `radius`, `caps`, `spd` |
| `spot` | Cone spotlight with penumbra | `origin`, `dir`, `inner_angle`, `outer_angle`, `spd` |
| `collimated` | Parallel beam (3 cm pencil, ×enclosing group scale), centered on `origin` | `origin`, `dir`, `spd` |
| `sun` | Distant directional sun (parallel beam over the whole scene, soft-edged disc) | `elevation` + `azimuth` (or `dir`), `angle`, `spd`, `intensity` |
| `env` | Environment / IBL light | `file` (lat-long HDR) or `spd`, `rotate`, `intensity`, **or `sky`** (analytic sky, below) |

**An image environment, seen and lit (0.370.0).** Where the environment is only *looked at*, it
is filtered bilinearly between texel centres: the backdrop behind everything, and the sky in a
mirror or through clear glass. So a low-resolution map under a narrow camera reads as a smooth sky
rather than a staircase of flat texel blocks. Where it *lights* something it keeps the nearest
texel, which is what the importance sampler draws from, so the lighting is unchanged (verified
pixel-for-pixel on the lit surfaces). This holds in every mode, CPU and GPU. Mode C, whose sky is
photons physically caught by the lens, weights its directly-caught env photons to match. Also
fixed in 0.370.0: **the forward modes (A, B, C, and M's / S's photon passes) lit the scene with an
image environment point-mirrored** -- a window on one side of the sky lit the scene from the other
-- while showing the backdrop the right way round. Forward and backward modes now agree on which
side an environment lights. Constant (uniform) environments were never affected.

**A panel lit on both faces — `two_sided` (0.446.0).** `two_sided on` in an `area` block makes both faces of the rectangle emit, at one radiance: a hanging panel that lights the floor and the ceiling alike. `power` is the total over both faces, so each face gets half of it. Every mode on both backends sees it the same way: light sampling, a ray that meets it from either side, and the light walks born on either face. Two one-sided panels written back to back on one plane are **not** the same thing. A ray that meets them keeps whichever face its closest-hit test finds first, so mode R and the camera walks of D, J and U saw such a pair at about half its brightness from each side, while light sampling saw both. ftrace now warns at load when two area lights overlap on one plane, back to back or facing the same way, and names the remedy. A leaning `normal` (an aimed panel) cannot be two-sided: write two aimed panels a few millimetres apart instead.

**Invisible fill flats — `hide_camera`.** A rectangular `area` light is real,
opaque geometry (two triangles in the BVH), so it renders as a visible slab whenever
it falls in frame. `hide_camera on` inside an `area` block turns off **primary
visibility only**, the same narrow meaning the flag has in Cycles / Arnold / PBRT: the
bounce-0 camera ray passes straight through, and **every other ray sees the surface
unchanged** — it still emits at full power, keeps its share of the light-selection CDF,
is still sampled by NEE, still occludes, still casts shadows, and still shows up in a
specular reflection (a mirror ray is traced at bounce 1). Seen *through* glass it is
visible, since a refracted ray is not a camera ray. That is exactly what a studio fill
panel wants: it exists to be *seen in* a highlight, never to be seen directly, and
without the flag its out-of-frame-ness is a property of one particular camera that
breaks the moment the camera moves or widens its field of view. Works in every render
mode on both backends, and costs nothing when unused (a scene with no hidden material
pays one uniform compare per camera ray, and a hidden primitive is rejected *before*
it is intersected). The raster preview honours it too (since 0.368.2; before, it drew
every hidden flat as a solid white panel — a giant white square behind the subject that
no render shows); `-raster-hidden` draws them to see where they are. See FTSL.md §11.1.

**Aiming an area light: a `normal` that leans (0.384.0).** A rectangle's `normal` normally
stands straight out of it (it defaults to `u`×`v`), and the panel is then a plain Lambertian
emitter: brightest straight ahead, falling off as the cosine to its edges. Lean the `normal` out of
the rectangle's plane and the light **shines along it**, while the rectangle keeps the orientation
`u` and `v` give it. Its intensity per unit area is `Le·cos a`, where `a` is the angle from the
leaning normal, so the brightest direction is the normal's, and the lobe is cut off at the
rectangle's own plane: nothing leaves through the back, and nothing leaves at more than 90° from
the normal. A wall-wash fixture is the natural use: a panel flush with the ceiling, its normal
leaning toward the wall it washes. `power` (or `lumens`) is still the light's total flux, which a
lean of `t` spreads over `π(1 + cos t)/2` instead of `π`, so a lean concentrates the light rather
than dimming it. Seen directly, the panel's own brightness is `Le·cos a / cos g` (`g` the angle
from the rectangle's face): `Le/cos t` looking back along its normal, and higher still toward
grazing views on the side it leans to, where the rectangle that throws its light that way is
seen nearly edge-on. So an aimed panel caught almost edge-on looks very bright, and where only a
reflection can see it (a mirror in modes M or S, which do not weigh it against light sampling)
it is noisier there than a flat panel. Every mode honours it on both backends. ftrace names each aimed light at load, with its
lean. (Before 0.384.0 a leaning normal only picked the emitting side, and modes disagreed about how
much light it gave: the camera-side strategies measured the rectangle, the light-side ones the
normal.)

**Distant sun.** `light sun { … }` is a first-class **directional** emitter: an
infinitely-distant disc of angular diameter `angle` (degrees; default `0.53`, the real
sun) whose rays arrive parallel. Aim it with `elevation <deg>` + `azimuth <deg>`
(azimuth from +x toward +z, the same convention as the sky block) or a raw
`dir <x y z>` pointing *toward* the sun.

Its `spd` is the **perpendicular spectral irradiance** — the light falling on a surface
that faces the sun — so a grey Lambertian floor reads exactly `ρ/π · E⊥ · cos θ`, and
widening `angle` softens the shadow penumbra **without changing the exposure**
(verified: 0.53° → 8° shifts the lit-floor level by 0.02%). Because a distant light's
total flux depends on the scene's cross-section rather than the light, absolute
`power` / `lumens` is refused here; scale with `intensity <s>` instead.

Unlike every other light, the sun costs nothing in forward modes: photons are born on a
disc the size of the scene's own cross-section, aimed down the beam, so **every** photon
enters the scene instead of most missing it. Backward modes next-event-estimate it
inside its cone, and the disc itself is directly viewable (aim a camera at it). Runs on
both CPU and GPU in every mode: A/B/C/R/P/M/S all along, mode `D` (BDPT) since 0.124.0 on the
CPU and 0.126.0 on the GPU (together with `spot`), and mode `U` (VCM) since 0.125.0 on the CPU
and 0.127.0 on the GPU. No mode falls back to the CPU for a sun any more.
See `scenes/_sun_check.ftsl` and `scenes/_deltalight_mix.ftsl`, and `ftrace -checksun` for the deterministic self-test
(cone solid angle, exposure invariance, uniform-in-solid-angle cone sampling, and
NEE/direct-view rim agreement).

**Analytic physical sky.** An `env` light can synthesise a **Preetham daylight sky**
instead of loading an HDRI — write `sky preetham` (or just supply `turbidity` /
`sun_dir` / `sun_elevation`, which implies it). ftrace bakes an equirectangular sky
image from the [Preetham et al. 2002] analytic model — a blue dome that whitens toward
the horizon and the sun, plus a **spectrally attenuated solar disk** (a 5778 K blackbody
extinguished by Rayleigh + Ångström-aerosol optical depth over the sun's air mass, so a
low sun reddens into a proper orange sunset) — and feeds it through the same `EnvMap`
pipeline as an image env, so it importance-samples, upsamples to spectra, and runs on
both the CPU and GPU exactly like an HDRI. Parameters: `turbidity <t>` (≈2 clear
deep-blue … ≈10 hazy/milky, default 2.5), the sun via either `sun_dir <x y z>` or
`sun_elevation <deg>` + `sun_azimuth <deg>` (azimuth from +x toward +z), `ground_albedo
<a>` (tints the below-horizon hemisphere, default 0.3), `intensity <s>` (scales the
normalised mean sky luminance, default 1), `res <px>` (equirect width, height = res/2,
default 1024), and `rotate <deg>`. Because the solar disk is physically ~10⁵× brighter
than the sky (as in any real sunny HDRI), sun-lit diffuse surfaces are high-dynamic-range
and benefit from a generous photon budget / higher `-noise` target in forward modes; the
sky background itself is read directly: through a pinhole it is noise-free (each pixel averages
64 points over its area, so an edge against the sky is antialiased), through a physical lens it
converges with the photons per pixel, and a render stopped before its first write shows it from a
few samples a pixel (16 through a lens). See `scraps/sky_test.ftsl`
(daytime) and `scraps/sky_sunset.ftsl` (low-sun reddening).

**`sun_disk on | off | separate`** controls how that solar disk is delivered. The
default `on` bakes it into the equirect map (accurate but slow to converge in forward
modes, since a photon must randomly land on a disc covering ~10⁻⁵ of the sphere).
`separate` instead strips the disk out of the map and registers an equal-energy
`light sun` alongside the skylight dome — same picture, but the sun is now
parallel-emitted and cone-NEE'd, which is dramatically faster to converge. On
`scraps/sky_test.ftsl` (mode B, GPU): **baked** reached only 7.2% noise after 30 s /
2×10⁹ photons and the image still showed *no* warm sunlight and *no* cast shadows (the
sun had barely been hit at all), while **`separate`** hit the 4% target in **5.5 s /
3.0×10⁸ photons** with the sun fully formed — about **20× fewer photons** for the same
noise, and a qualitatively correct picture instead of a skylight-only one. `off` drops
the disk entirely (skylight only). The `separate` split is energy-matched to the baked
profile (measured agreement 0.12% once the map resolves the disc).

**Photo studio (`kind studio`, 0.368.0).** `light env { kind studio }` bakes a procedural
product-photography studio into the same `EnvMap` pipeline: a cyclorama (a dark floor rising to
a mid-grey horizon and a lighter ceiling) with four softboxes — a large, slightly warm **key**
high on the camera's left, a broad dim **fill** low on the right, a **rim** strip high behind
the subject and a soft **top** panel. It is what the mesh quick-view (`ftrace model.glb`) lights
a model with, because a metal is what it reflects: under a uniform environment a metal showed
nothing but a single highlight, in the path tracer as much as in the preview. The layout assumes
the quick-view's camera (up and to the right of the model, looking back at it); `rotate <deg>`
turns the studio about the vertical, `intensity <s>` scales it, `res <px>` sets the map width
(default 1024 — the map is read nearest-texel, so a sharp metal reflecting a softbox shows its
grain below that).

**Absolute power.** Any non-env light may author a real physical output —
`power <watts>` (radiometric radiant flux) or `lumens <lm>` (photometric luminous
flux, via `Φᵥ = 683·∫spd·V dλ`) — instead of relying on the per-image
auto-exposure. Authoring either on *any* light puts the whole scene in **absolute
mode**: the film is physically linear, the auto-exposure is replaced by a fixed
sensor gain, and `iso`/`shutter`/`exposure` become true absolute stops (doubling
`power` is exactly one stop brighter). See `scenes/absolute.ftsl`. A rating off by orders of
magnitude — picowatts where watts were meant — quantises the whole image to black with nothing
to say why, while a `-hdr` PFM (written before exposure) looks healthy. Since 0.366.0 ftrace
**warns once per run** when an absolute-exposure image comes out black (its brightest pixel at
or below 8/255), saying how many stops below the auto-exposure level it sits, and the live
preview shows such frames auto-exposed, flagged on its title bar. The written image is unchanged.

**Emissive meshes (mesh area lights).** Any material may carry an **`emit <spd>`**
spectrum (e.g. `material "glow" { type diffuse reflect rgb 0.02 0.02 0.02 emit
preset:bb6500 }`). A `mesh` bound to such a material becomes a real **area light**:
every triangle it appended radiates `emit(λ)` from its front face, and the whole
triangle soup is registered as one emitter that next-event estimation, forward
photon emission and BDPT all sample uniformly by triangle area (pick a triangle from
a cumulative-area CDF, then a barycentric point; pdf = 1/total-area, the same law as
a quad light). So an arbitrary glowing shape — a torus ring, a tessellated logo, an
imported OBJ — lights the scene like a physically-sized luminaire, on both CPU and
GPU. An optional `power`/`lumens` on the mesh block rescales the SPD to that flux
over the mesh's total area (cloning the material so a shared material isn't
disturbed). Emission is **one-sided** (front face only); a closed shell whose
triangles happen to be wound *inward* (common in imported OBJs) would otherwise
radiate into its own interior and look black, so such shells are auto-oriented
outward at load — the loader flips the winding of any emissive mesh that encloses a
volume with inward orientation, leaving flat/open sheets (which enclose no volume)
exactly as authored. Emissive meshes count as lights, so a scene lit *only* by one
needs no separate `light` block. Each `mesh` block is a light of its own; the bare quads, polygons
and instances bound to an emissive material form one more, sampled over all of their triangles
(one per motion, and per pattern frame for a patterned emission).

Because the sampling is uniform by area and takes no account of the shading point,
keep an emissive mesh **spatially compact** — one fixture per `mesh` block rather than
every sign in a building in one OBJ. Parts of an emitter that are shadowed from a given
receiver still consume their share of its shadow rays and return nothing, so a single
emitter spread across separate rooms is measurably noisier than the same panels split
into separate `mesh` blocks. A compact shape (a ring, a ball, a panel) costs nothing:
a tessellated emissive sphere is as clean as the analytic `light sphere`.

**Emissive non-mesh geometry (glowing solids).** `emit` is a property of the
*material*, not of the `mesh` block, so binding an emissive material to anything else —
a `sphere`, a bare `quad` or `polygon`, a CSG solid, a marched `isosurface`, a
`mesh_instance` — makes it a light too (since 0.442.0), on CPU and GPU and in every mode
alike: ftrace registers an emitter for it at load. Each `mesh` block keeps the light it registers;
the other triangles of each emissive material (bare quads and polygons, instances) form one mesh
light (one per motion, and per pattern frame for a patterned emission); each sphere is a sphere light; each isosurface or CSG solid — and a sphere under an emission
pattern — is
sampled by **random lines through its box**: such a line crosses any surface inside the box
with the same density everywhere (the Crofton formula), so one of its crossings, weighted by
how many there are, is an exact sample of the surface whatever its shape, a thin wire frame
included. Lines that miss the surface cost a march and add nothing, so a sparse solid in a
large box takes more samples to light the room cleanly than a mesh light of the same area
would. Each mesh block, emissive sphere and isosurface has its own emitter, so many glowing objects
are sampled where they are; they all keep their one material (since 0.443.0: each surface knows its
own light, where until then each after the first took a copy of the material, `glow [2]`, …, and an
instanced asset sharing its emissive material with a `mesh` block was refused). A line at load names what now lights the scene.
`emit` belongs on a material's layers, not on a `mix` or `layered` material itself (refused).
Until 0.442.0 only a `mesh` block registered one: the rest lit nothing in modes `R`, `W`, `M`
and `S`, nothing and were not even seen in the forward modes, and lit everything around them at
full weight in `D`, `J` and `U`.

**A glow that lights nothing: `glow_only on`.** On an emissive material, it keeps the surface
self-luminous **appearance**: seen by the camera, and in mirrors, through glass and in glossy
reflections, but lighting nothing — no surface and no medium, in any mode (every mode counts its
emission only along a camera path that met nothing but specular surfaces before it). Use it for
a glowing grid, a neon outline or a screen meant to read as light without casting any:

```ftsl
material "neon" { type diffuse  reflect 0.02  emit gaussian 528 34 0.5  glow_only on }
```

The forward modes see such a glow only where the camera sees it directly — `A`, `B` and `V` add
it as they add the sky (dimmed by any medium between, as every mode dims it), and mode `P`'s
forward layer likewise — and mode `C` not at all. A `mesh` block's `power` or `lumens` still sets
a `glow_only` mesh's radiance. An
emissive curve or `fur`, an emissive child of a `mix` or `layered` material, and an emissive
isosurface whose motion stretches it unevenly have no emitter to give the lighting, so they are
refused unless their material is `glow_only`.

**Emission is one-sided — mind a `quad`'s winding.** A surface shows its `emit` only to a
ray arriving on the *front* face, and a `quad`'s front face is the side `cross(u, v)`
points at. So

```ftsl
quad { origin -18 0 -19  u 46 0 0  v 0 0 45  material glowgrid }   # normal -y: dark from above
quad { origin -18 0 -19  u 0 0 45  v 46 0 0  material glowgrid }   # normal +y: glows
```

differ only in the order of `u` and `v`, and only the second one lights up. Every
*reflective* slot looks identical either way — direct lighting flips the normal toward the
light itself — so a mis-wound emissive quad shades perfectly normally and silently loses
just its glow. If a glowing panel or floor renders as a plain lit surface, swap `u` and `v`
first. For a surface meant to glow on **both** faces, give its material `emit_two_sided on`
(since 0.447.0; a diffuse, glossy or mirror surface, not a sphere or isosurface): both faces
then emit at the material's radiance and light the scene in every mode, a `mesh` block's
`power` being their total.

---

## Geometry

`sphere`, `quad` (parallelogram), `triangle`, `curve` (a hair/fur/wire strand — see
**Curves and fibers** below), and `mesh` (**OBJ, glTF 2.0 / GLB,
Autodesk FBX, Stanford PLY, STL, and `.ftmesh`** import — the loader dispatches on file
extension; an extension it does not recognise is parsed as OBJ, and a file that yields
**zero triangles is a hard load error**, never a silently empty scene). Which formats
carry a *material* differs, and `tools/mesh_format_matrix.py` renders one geometry
through all of them to prove it: **OBJ** (via `.mtl`), **glTF/GLB** and **FBX** import
colour and transmissive glass; **STL** has no material data in the format at all, and
**`.ftmesh`** is deliberately geometry-only, so for those two every face takes the
`material` the scene assigns.

**Rescaling an asset in place (`tools/glb_rescale.py`).** `python tools/glb_rescale.py <file.glb>
<factor>` or `--height <metres>` rewrites the GLB's *root node transforms* so the file loads at a
new size — the buffers are untouched and accessor bounds stay valid, because ftrace's loader bakes
the node hierarchy anyway. A `<file>.orig.glb` backup is made once. Used to put `meshes/alice.glb`
at her true 10 inches and the gem compote's bowl at 6 (both had been authored oversize; a scene
that shows them at a display scale then keeps their real proportion for free).

**Slimming an image-to-3D asset to its source's detail (`tools/downscale_glb.py`).** A Meshy or
Hyper3D mesh is made from one or a few photographs, so anything finer than their pixels is
invention, and these files carry a lot of it (the gallery's gnome was 43 MB from 250 x 440 px
photographs). `--sweep N1,N2,… --px <mesh units per source pixel>` decimates to each face count
and prints how far the result strays from the original in source pixels: the worst detail lost
and added, the share of the original's vertices more than half a pixel off, and the 99.9th
percentile. Then pick the fewest faces that keep every original vertex within half a pixel (the
docstring gives the relaxed rule for a mesh with a lone outlier), and
`--out OUT.glb --faces N [--tex 1024] [--crease 60]` writes the result. The vertices split
along UV seams are welded first, so the seams simplify like the rest of the surface, and the
collapse is texture-aware while the mesh keeps its texture. Normals are recomputed, smooth
except across edges sharper than `--crease` degrees. Every map of the material is carried with
its sampler, and so are the factors: each map is padded past the original's UV charts and
resized by Lanczos-3 so its longer side is `--tex` (never enlarged), colour maps in linear
light. The tool also prints the mean metalness and roughness ftrace's importer will derive, for
source and result. A source the tool cannot carry whole (several materials, material
extensions, vertex colours, a second UV set, external images) is refused rather than slimmed
lossily; use `--no-texture` to drop the material, textures and vertex colours and keep only the
geometry. `--out` may not name the source,
which is never written. It needs numpy, pillow, pymeshlab, pygltflib, scipy, opencv-python and
trimesh (`pip install pymeshlab pygltflib scipy opencv-python trimesh`).

**Per-vertex colour** is imported from every format that carries it — PLY's
`red`/`green`/`blue` (or `diffuse_red`/…), OBJ's extended `v x y z r g b`, glTF's
`COLOR_0`, and an FBX colour layer — and **multiplies** the material's albedo, which is
glTF's rule for `COLOR_0` and degrades sensibly elsewhere (against a white material it
*is* the vertex colour). PLY and OBJ colours are taken as display-space and linearised;
glTF and FBX state theirs as linear already. It works in the preview **and** in real
renders: the rasterizer is an RGB pipeline and uses the colour directly, while the
spectral tracer interpolates the colour across the face and turns it into a reflectance
per hit through the shared Jakob-Hanika coefficient table (the same one stochastic tiling
uses, and for the same reason — a colour that exists at no vertex still needs a spectrum).
It works on every backend — CPU and GPU rasterizer, CPU and GPU tracer — and through
`mesh_asset` instancing, since a BLAS indexes the same scene-wide colour table. The GPU
tracer resolves the spectrum with the same shared table and the same `stochJhCoeff`
lookup the host uses, so the two agree rather than approximate each other.
`tools/vertex_color_check.py` renders a hue-ramped sphere through every importer, every
backend and the instanced path to prove it.
glTF brings
its node transform hierarchy, per-vertex normals/UVs, and `pbrMetallicRoughness`
materials (base color upsampled to a reflectance spectrum, metallic → glossy tint,
roughness → lobe width, converted to ftrace's units, see below; `import_materials no` forces
the FTSL `material` instead), plus
the four KHR extensions that describe **glass** — without which a transmissive asset
arrives opaque and white, since that is literally what its core block says:
`KHR_materials_transmission` (≥ 0.5 → a `dielectric`, the same 0.5 cut `metallic` uses),
`KHR_materials_ior` → `ior`, `KHR_materials_volume` → `absorb` (its
`attenuationColor`/`attenuationDistance` are Beer-Lambert, so
σ = −ln(color)/distance, exactly ftrace's per-metre coefficient — and the distance is
kept as a preview hint, see *See-through*), and `KHR_materials_dispersion`, whose
strength is defined as 20/Abbe and so converts to a two-term Cauchy index reproducing
the same n_d and the same F-to-C spread. Clearcoat, sheen and the rest are still
ignored.
It also imports **textures**: `baseColorTexture` → the material's reflectance map (decoded
as sRGB, with the base-colour factor folded into its texels), `metallicRoughnessTexture` →
the roughness map (glTF packs occlusion/roughness/metalness into R/G/B, so the **green**
plane is broadcast to all three channels for ftrace's scalar sampler) and `normalTexture` →
the normal map, with glTF's `scale` as its strength. Images are decoded **in place** — from
a bufferView of the GLB's own BIN chunk, a base64 `data:` URI, or a sibling file — so a
single self-contained `.glb` needs nothing beside it. Things that happen on the way in and
are worth knowing about:
* **Big atlases are area-averaged down to 2048 px** in linear light. A texture is stored as
  `Vec3` doubles and a reflectance map carries a Jakob-Hanika coefficient table beside it,
  so the 8192² atlases AI mesh generators emit as a matter of course would cost gigabytes;
  2048 still leaves 4.2 M texels for an asset that covers tens of thousands of pixels.
* **Metalness is read from the map, not just the factor.** The mean of the map's blue
  channel multiplies `metallicFactor` before the ≥ 0.5 diffuse-vs-metal cut, because
  exporters routinely write `metallicFactor 1.0` and put the real (near-zero) metalness in
  the map — reading the factor alone turns a painted character into a mirror.
  **The map's means count only the surface** (0.434.7). Both the mean metalness and the mean
  roughness (the material's constant) weigh each texel by the area of surface mapped onto it.
  An atlas's gutters and background, which no hit samples, then weigh nothing. They had weighed
  a third of a Meshy gnome's map, and an atlas with metal-filled gutters could be typed a metal.
  A texel two surfaces share (mirrored UV islands) counts for both.
* **Roughness is converted to ftrace's units, so a highlight is as wide as the asset's author
  saw it** (0.434.4). glTF's roughness `r` is perceptual: its GGX α is `r²`. ftrace's
  `roughness` is a GGX lobe of α `0.646 r_t` (since 0.445.0; before, a Phong lobe of the same width).
  So the import takes `r_t = r² / 0.646` (up to 1.55 at glTF's `r` 1, inside the lobe's range): the factor when there is no map, and each
  texel of the map (with the map's mean as the material's constant). Before 0.434.4, `r` was
  copied raw, so every imported glossy surface was blurrier than glTF means: α 0.16 for a glTF
  0.25, where glTF means 0.0625. The two agree only near `r` 1. The least it is given is `r_t`
  0.001 (glTF 0.025), the tracers' own floor; from 0.434.4 to 0.434.8 a factor with no map was
  floored at `r_t` 0.02 after the conversion, so a constant under glTF 0.11 imported as 0.11 while a
  map's texels did not. The tracers' lobe and the raster preview's both come out at glTF's own α
  over its whole range. Frosted glass (`KHR_materials_transmission` with a roughness)
  uses the same conversion for its refracted lobe.
* **A metal is tinted by the base-colour texture, texel by texel** (0.367.2). glTF's metal F0
  *is* its base colour, so a textured metal — a whole-metal material, or the metal lobe of
  `-import-metal mix` — reflects in the texture's colour at every hit, and a vertex colour
  tints it too. Before 0.367.2 a specular material read only its constant reflectance, so
  a textured metal came out untinted: blue sequins rendered white. The raster preview
  matches.
* **The normal map reaches the tracers whatever form the material takes** (0.367.3). A
  dielectric's specular lobe (`-import-specular layered`, the default, or `mix`) and `-import-metal mix`
  both wrap the body in a compound material, and the tracers bend the shading normal once,
  from the material the ray hit, so the map has to sit on the wrapper. From 0.316.0 to
  0.367.2 it sat only on the lobes inside it: **every imported dielectric path-traced as if
  it had no normal map** (the raster preview, which reads the lobes, was unaffected). An
  asset with no `normalTexture` — every glTF in `meshes/` — renders bit-identically.
Only `TEXCOORD_0` is used (a map declared on texCoord 1 is sampled with set 0's UVs), there
is no `KHR_texture_transform`, and occlusion/emissive maps are ignored. Sampler `wrapS` and
`magFilter` are honoured; ftrace has one wrap mode per texture, so an S/T pair that
disagrees collapses to S. An image is known by its bytes: it is decoded once however many of
the file's texture objects, image entries and roles read it, and held as a texture once for each
role, factor and sampling (`wrapS`, `magFilter`) it is read with (since 0.474.13); one that does
not decode is reported once and ignored. With `FTRACE_LOADSTATS=1` each asset's line says how many
images it decoded. The load line reports what arrived —
`loadGltf: alice.glb -> 407792 tris [glTF materials, 2 textures]`.
`skip_material <substr>[,…]` (repeatable) drops glTF primitives whose material name
matches — the way to strip the ground plane / studio backdrop that asset-store models
bundle in with the subject, since geometry can't be subtracted after it loads.
**OBJ** reads its companion **`.mtl`** (named by `mtllib`, resolved beside the file):
`Kd` → albedo, `d`/`Tr` → dissolve (< 0.5, or `illum` 4/6/7/9, makes the material a
**dielectric**), `Ni` → `ior`, `Tf` → `absorb` as one scene unit of glass, and `Ks`/`Ns`
→ a glossy lobe **only** under a raytrace-reflection `illum` (3/5/8) — a high `Ns` alone
does not mean metal, since Blender writes `Ks 0.5 / Ns 250` for an ordinary diffuse
export. A scene's own `use_names` materials still win over the library, and a missing or
unreadable `.mtl` is silent (plenty of OBJs name one that was never shipped).

**FBX** (`.fbx`, via the vendored MIT/public-domain [`ufbx`](https://github.com/ufbx/ufbx)
library) imports its materials from ufbx's normalised PBR property set, falling back to
the legacy FBX one — base colour → albedo, `transmission_factor` ≥ 0.5 → dielectric with
`specular_ior`/`transmission_color`, `metalness` ≥ 0.5 → glossy — assigned **per face**
via `face_material`, so a multi-material FBX arrives as several materials. There is
deliberately no legacy-Phong → glossy rule, for the same reason OBJ requires `illum`.
It also imports baked triangle geometry — every mesh instance's faces are
triangulated and baked through ufbx's world transform, with generated-if-missing
per-vertex normals and the first UV set filling the same smooth-shading / texturing
slots the OBJ/glTF paths use; the scene is normalized to right-handed Y-up metres at
load. (FBX materials, skinning, blend shapes and animation are not yet consumed — see
known-issues.)
**PLY** (`.ply`, Stanford polygon format) reads all three encodings — `ascii`,
`binary_little_endian` and `binary_big_endian` (byte-swapped on read) — with
**arbitrary element and property layouts**: unknown elements and properties are
consumed by their declared type rather than assumed away, which is what lets a
photogrammetry or Gaussian-splat export carrying sixty-odd per-vertex scalars parse
instead of derailing on the first `f_rest_*` field. Positions come from `x`/`y`/`z`,
optional shading normals from `nx`/`ny`/`nz`, optional texture coordinates from
whichever name pair the exporter used (`u`/`v`, `s`/`t`, `texture_u`/`texture_v`,
`texture_s`/`texture_t`), and faces from `vertex_indices` (or the singular
`vertex_index` some writers emit), fan-triangulated exactly like an OBJ polygon so a
quad mesh loads identically through either format. A PLY holding **vertices but no
faces is a point cloud**, and is refused with a message saying so — it has no surface
to intersect, so meshify it first (e.g. Poisson reconstruction) and load the result.
**STL** (`.stl`) reads both the binary form (auto-detected by checking that the
80-byte header + `u32` count + 50 bytes/facet exactly accounts for the file size) and
the ascii `solid`/`facet normal`/`outer loop` form. STL stores no indices, no UVs and
no shared vertices, so every facet repeats its three corners; the per-facet normal is
deliberately **not** kept as a shading normal (it is just the geometric normal, and
keeping it would pin the mesh to flat shading) — which leaves `mesh { smooth [<deg>] }`
free to weld coincident positions and crease-smooth an STL exactly as it does a
low-poly OBJ. Both formats honour the same world transform, the same
authored-normals-win rule and the same finishing pass as OBJ, so moving a mesh between
`.obj`, `.ply` and `.stl` cannot change how it shades — `ftrace -checkmesh` asserts
that, loading one cube in six encodings and comparing the resulting triangle sets.
OBJ
supports `usemtl use_names` for per-face materials and `uv use_mesh` for mesh UVs.
OBJ **vertex normals (`vn`) are read as smooth shading normals** — a hit
barycentric-interpolates them (CPU and GPU) for smooth-shaded curved meshes, with
no visible faceting; a mesh with no `vn` stays exactly flat-shaded (geometric
normal). For low-poly OBJs that ship **no** `vn`, opt into **crease-angle
auto-smoothing** with `mesh { smooth [<deg>] }` (default `40°`, as `on`/`yes` give; `off`/`no` leave it
unsmoothed, and any other word is refused): the loader welds
coincident positions (so split-vertex exporters still smooth), then synthesizes a
per-corner shading normal as the **angle-weighted** average (Thürmer & Wüthrich) of
the adjacent faces whose dihedral angle is **below** the threshold — so a sphere's
gentle facets fuse into a smooth gradient while a cube's 90° edges stay crisp.
Only the shading normal is affected; the silhouette stays true to the geometry.
(Smooth shading of interpolated normals — both authored `vn` and crease-smoothing —
is faithful in **all** render modes: the backward reference `R`, and the forward
tracers `A/B/C/D/M/S/U` (CPU and GPU), which apply Veach's shading-normal adjoint
correction so the light/particle transport smooth-shades to match the reference.
Light connections are clamped to the geometric hemisphere so a smoothed normal never
leaks light through the true back face -- and so are bounces: a bounce drawn about a
smoothed or normal-mapped normal that leaves on the wrong side of the true surface (a
reflection that goes behind it, a mirror's at a grazing view included) is absorbed in every
mode, as Cycles does; modes `J` and `U` merge no photon from the far side, and modes `M` and
`S` gather none (since 0.400.5 and 0.400.7; before, a sheet lit only from below showed up to
40 % of its lit brightness on top in modes `D`, `J` and `U`, several times it in `M` and `S`
under a strongly tilted normal map, and a mirror seen at a grazing angle showed what lay
behind it; the cost is the energy of those few grazing samples) -- and the terminator where
light grazes off is softened (Chiang et al. 2019) so low-poly smooth meshes show a smooth shadow gradient
instead of hard facet slivers — applied where a surface sees its light directly, as mode `R`'s light
sampling does, in every mode. A point that a camera ray meets below its tilted shading normal (still
on the geometric front) is lit as mode `R` lights it, in every mode; before 0.439.9 (`D`, `J`, `U`)
and 0.439.10 (the photon modes) a strongly normal-mapped room read up to 16 % off mode `R` in
them. Flat meshes are unaffected — the correction, the softening and the rest are exactly a no-op
when the shading and geometric normals coincide.)
**`.ftmesh`** is ftrace's own compact binary mesh: a 24-byte header followed by
little-endian `f32` positions (plus optional normals and UVs) and `u32` triangle
indices. It exists for the **loom live viewer**, which re-derives and reloads a mesh
on every frame — parsing that as text was the single largest asset cost, and a binary
blob loads ~2.4× faster overall (~6.5× on read+decode alone) at about half the file
size. It is also *more* precise than the OBJ text it replaces, which went through
`%.6g` (6 significant digits, against `f32`'s ~7.2). Write one from Python with
`loom.ftmesh.write_ftmesh(path, verts, faces)`, or have any loom scene emit them by
passing `mesh_format="ftmesh"` to `Scene.emit` (the live viewer channel already
defaults to it — and now sends those bytes straight down its pipe rather than via a
file, so the format doubles as the live wire format). `Scene.emit` also takes a
`mesh_sink=` dict, which collects the encoded meshes in memory instead of writing
them while leaving the emitted scene text byte-for-byte identical — that is the hook
the live channel uses. `mesh { smooth … }`, `uv …`, transforms and materials all behave
identically to the OBJ path — both formats share the same normal-synthesis code.
Meshes without their own `vt` coordinates can be textured via a procedural
projection — `mesh { uv planar|spherical|cylindrical [x|y|z] }` synthesizes UVs
at load time from the mesh's world-space bounding box (the optional token is the
projection/up axis, default `y`).
`group { translate … rotate … scale … shear … <children> }` composes transform
hierarchies (baked to world space at load). Children may be `sphere`, `quad`,
`triangle`, `mesh`, `mesh_instance`, `isosurface`, `curve`, `light`, or nested `group`s —
so a physically-settled rest pose (e.g. from `tools/settle_scene.py`) can wrap an
isosurface CSG/implicit just as easily as a mesh. `shear <a> <b> <c>` adds a
unit-diagonal upper-triangular skew (`x' = x + a·y + b·z`, `y' = y + c·z`) to the
group's affine, applied in the group's local frame (innermost, before scale/rotate);
it lets quad/tri/mesh geometry be sheared into parallelograms. A `sphere` under a
**non-uniform scale or shear** (which the analytic ray-sphere can't represent) is
**automatically tessellated** into a smooth-normal ellipsoid / sheared quadric mesh
at load — so squashed and skewed spheres just work; a uniform-scaled sphere keeps
the fast analytic path.

**Instancing.** `mesh_asset "name" { file … material … }` loads a mesh once into
its local space; `mesh_instance { of "name"  translate … rotate … scale …
[material …] }` places that shared geometry through a per-copy affine. Instances
share one triangle set and one bottom-level BVH — a **two-level BVH** (TLAS over
instances → shared BLAS) — so N copies cost N affines instead of N triangle sets,
and a per-instance `material` can override the asset's own materials. Works in
every render mode, and the memory sharing holds on **both** the CPU and the GPU: the
device also uses a true two-level BVH (shared per-BLAS pools + an instance table that
transforms the ray into BLAS space), so device memory scales with unique geometry, not
with the instance count. Everything is accelerated by a BVH.

**Watertight ray–triangle test.** Triangles are intersected with the Woop/Benthin/Wald/Áfra
watertight test (JCGT 2013) rather than Möller–Trumbore. A ray through a shared edge is
claimed by *exactly one* of the two triangles that meet there, so closed meshes render with
**no grazing-edge cracks** (background pixels leaking through a silhouette) and no dropped
hits. This holds on both the CPU double path and — where it matters most, since floating-point
edge signs are what used to crack — the GPU float path. (v0.116.0 fixed a real crack on the
GPU: the guarantee needs the edge functions' two products to stay *unfused*, and nvcc's
default fused multiply-add was silently breaking the antisymmetry, so a mesh edge that landed
dead on a column of pixel centres let the background through. See `known-issues.md`.)

### Deforming a mesh (`deform`)

A `mesh` may carry `deform falloff`, `deform rbf` and `deform elastic` blocks (since 0.413.0;
grammar in [FTSL.md §8.4.1](FTSL.md)). Each moves the vertices it loaded by **handles**: points
on the rest mesh moved to targets, in the mesh's own coordinates (as its file gives them, before
its transform and its groups; since 0.417.0), so a bend travels with the mesh. They apply in
order, each to the last one's output. A deforming mesh may sit in any group, a moving one too: it
rides the group's motion, deformed.

- **`falloff`** moves the vertices within each handle's `radius` by its move, faded by a
  profile of the distance. It's local, cheap and predictable, but it stretches.
- **`rbf`** is the smooth field that takes every handle's point exactly to its target. Handles
  moved by one rotation or scale move the mesh exactly so. It's good for broad, smooth shape
  changes driven by a few points.
- **`elastic`** holds each handle's vertices at their targets and lets the rest follow like
  rubber, keeping every patch as rigid as the handles allow (as-rigid-as-possible). A bar bent
  by its tip curls rather than stretching: on `tools/check_deform.py`'s bar its worst edge strain
  is a third of falloff's for the same move.

**Animated and blurred.** A handle's `to` may be keyed (`motion { key { to … } … }` over the
scene's `motion_interval`). Every deformer is then evaluated at every key on the same rest
mesh, and each triangle carries its corners at each key, so a camera with a shutter blurs the
deformation exactly. A glowing mesh lights the scene from its shape at each time, on the CPU and
the GPU (since 0.427.0), its power following its area. The guide pass (`-write-aovs`) carries a
deforming surface's motion vectors. loom animates the handles: `DeformedMesh(file, [Elastic([Handle(at, to=signal,
radius=r)])])`.

**Dynamic elastic.** `deform elastic { dynamic { cache "…_%04d.ftec"  frame N  mass …  stiffness …
damping … } … }` adds inertia, so the surface lags, overshoots and settles. It is a simulation,
so a shot is baked once in frame order: `ftrace -bake-elastic <scene%04d.ftsl> <first> <last>`
writes a record per frame, and each frame renders from its own record. A bake keeps every
record already simulated from exactly its scene and the record before it, so baking the whole
shot again re-simulates only from the first frame that changed; a resumed bake writes byte for
byte what one bake writes, and `ftrace -stop` reaches it cleanly. A frame not yet baked, or
baked for another mesh, handle targets or settings, says so and does not render. Under a
`motion_interval` a dynamic elastic gets keys even when its handles hold still, since it rings
on after they stop. A mesh takes one, anywhere in its stack (since 0.440.0): the deformers before
it give the rest it is simulated on, so it follows them with inertia -- a falloff that swings a
tail, and a dynamic elastic after it that makes the tail jiggle as it goes. loom's shot runner
bakes the shot from its first frame before rendering when the scene has one
(`Elastic(…, dynamic=Dynamics(…))`).

`-export-tris <file.obj>` writes the scene's triangles as loaded (every transform and deformer
applied) and exits, and `-export-tris-at <frames>` writes them at another time in the shutter.
It's useful for checking a deformation, or for taking one into another tool.

### Curves and fibers (`curve`)

A `curve` is a **strand**: control points plus a radius, for hair, fur, grass, wire,
thread and cables. It exists because the alternative is untenable — a triangle ribbon
costs ~64 triangles per hair, so one furred animal (1–10 M hairs × 8–32 segments) is
**10⁸–10⁹ triangles**. A strand instead costs a handful of segments.

```
curve "guide_hair" {
    material gold
    basis      catmull_rom       # linear | catmull_rom | bezier | bspline
    radius     0.016             # root radius (default 0.001 = 1 mm)
    radius_tip 0.002             # tip radius (default = radius, i.e. untapered)
    segments   12                # round cones per span (default 4; linear forces 1)
    point 0.30 0.02 0.55
    point 0.36 0.24 0.48
    point 0.27 0.46 0.60  r=0.028   # `r=` overrides the taper at one point
    point 0.35 0.68 0.50
    point 0.29 0.88 0.56
}
```

**How it is traced.** ftrace **flattens the curve at load time** into a chain of
**round cones** — each the convex hull of a sphere at either end, i.e. a capsule whose
radius varies linearly (`src/curve.h`). The BVH indexes one leaf per *round cone*, not
per strand, because a whole hair's bounding box is mostly empty space. Flattening up
front rather than evaluating the basis per ray means exact leaf bounds ("bound what you
test"), no basis evaluation in the inner loop, and a POD segment record that a future
GPU port can upload directly.

Because adjacent round cones **share their end sphere**, the chain is watertight and
smooth at the joints with no mitre logic: a strand is a single closed surface however
sharply it bends. That is why the `linear` zig-zag in `scenes/curve_basics.ftsl` has
no cracks at its corners.

**Bases.** All four are affine-invariant, so a `group { translate … rotate … scale … }`
transforms the control points and the flattening is exact; the radius picks up the
group's uniform scale (a non-uniform scale warns and uses the volume-preserving
geometric mean, since a round fiber cannot become elliptical).

| `basis` | points needed | spans | behaviour |
|---|---|---|---|
| `linear` | ≥ 2 | `n−1` | the control points **are** the polyline; `segments` is forced to 1 |
| `catmull_rom` *(default)* | ≥ 2 | `n−1` | **interpolating** — the strand passes exactly through every point you author, so it is the right basis for a hand-placed guide hair. Ends are clamp-duplicated |
| `bezier` | `3k+1` | `(n−1)/3` | cubic chain, `P0 C C P1 C C P2 …` |
| `bspline` | ≥ 4 | `n−3` | **approximating** and C2 — smoother than its control polygon and does *not* pass through the points; the right basis for a groom solver's output |

Radius is interpolated **linearly** between a span's two endpoint control points, never
through the basis — a Catmull-Rom radius can overshoot, and a negative radius is not a
taper, it is a bug.

**Texture coordinates.** The hit's `u` runs `0` (root) → `1` (tip) along the strand and
`v` runs around its circumference, so a `pattern` or texture can vary along or around a
fiber (`scenes/curve_basics.ftsl` bands one strand with
`expr "0.5+0.5*sin(2*pi*9*u)"`). `tangent` is the strand's axis, Gram-Schmidt'd against
the shading normal — the frame an anisotropic or fiber BSDF wants.

**Correctness.** `ftrace -checkcurve` runs six sections: the round-cone intersector
against Inigo Quilez's exact analytic SDF (position, first-hit `t`, normal vs. the
numerical SDF gradient, `u`/`v` ranges, and AABB containment); the degenerate case where
one end sphere swallows the other, which must equal the analytic ray–sphere test
exactly; `anyHit` agreement with the full path including origins *inside* the fiber;
watertightness at chain joints; basis flattening (span counts, monotone `u`, chain
contiguity, and that interpolating bases hit their control points while `bspline` stays
off them); and the **fp32 conditioning** of the quadric at fiber scale, which the CUDA
path depends on (see below).

**Numerics.** The round-cone quadric's constant term is a difference of two large,
nearly equal products. At fiber scale — a 1 mm radius on a 1 cm segment viewed from 2 m
— those products are ~4·10⁻⁴ while their difference is ~10⁻¹⁰: **six decades**, i.e. the
entire fp32 mantissa. So before forming the quadric, both the host and the device slide
the ray origin along itself to its closest approach to the segment's root point, and undo
that shift on each accepted root. This is an exact re-parameterisation — it changes only
the *conditioning* — and it is what makes the intersector usable in the fp32 CUDA
megakernel. Without it, 12–36 % of fiber hits are lost outright and the rest land tens of
radii off (strands render as speckled holes on the GPU while looking perfect on the CPU);
with it, and the rest of its conditioning (offsets formed from the segment's own points,
each cap solved from its own closest approach, the lateral roots without cancellation), a
fp32 hit stays within 0.02 radii of the surface. `-checkcurve` §6 instantiates the real
intersector at `float`, on inputs rounded as the GPU holds them, and guards exactly this --
at the origin and 100 m from it, for rays from any direction and from within 0.2 rad of a
strand's axis (end-on), on tapering, thickening and swallowed segments: hits lost, a hit's
distance from the surface or the depth of fibre it passes, and hits off the surface on rays
the strand misses.

**Limits (v1).** Curves run on **both the CPU and the GPU** in the ray-traced modes as of
0.151.0 (measured 74× on a 96 000-segment fur patch), and the `-raster` / `-raster-gpu`
previews show strands too (each round cone is meshed at preview fidelity). What is still
missing is the *aggregate LOD*: every fiber is intersected individually, so a groom's cost
is linear in strand count and sub-pixel fibers are a variance sink. See `known-issues.md`,
which also covers the per-segment azimuthal `v` frame and `CurveSeg`'s memory footprint.

**Authoring one procedurally.** The bundled Loom toolkit emits `curve` blocks from an
animated spine: `Strand` / `strand()` / `hair()` (`tools/loom/loom/scene.py`). It samples
the spine per frame and picks the basis for you — `catmull_rom` for an open spine (it
interpolates, so the fiber passes through the samples), and for a *closed* spine a
**periodic** `bspline` whose control points are solved so the loop is C2 through the seam
*and* still on the spine. That is worth knowing even if you never use loom: it is the
general recipe for closing a loop with this primitive, since `catmull_rom`'s
clamp-duplicated ends cannot. See `tools/loom/DESIGN.md` §7a′ and
`tools/loom/examples/strand_loop.py`.

### Grooms (`fur`)

A `curve` is one strand, written out by hand. A coat is 10⁴–10⁶ strands, which nobody
authors as text — so a **`fur { }`** block generates them (`src/fur.h`), scattering roots
over a named surface and growing each one with a closed-form shape:

```
sphere "ball" { center 0.22 0.20 0.55  radius 0.13  material skin }

fur "ball_coat" {
    on "ball"                 # a named sphere, mesh, quad or triangle
    material brown
    count 60000               # or `density <n>` — strands per authored unit^2
    length 0.055  length_jitter 0.35
    radius 0.0006             # radius_tip defaults to 0.25*radius
    droop 0.55  jitter 0.25  seed 1
}
```

The full key list is in FTSL.md → **§8.7 `fur`**. The shaping controls are `lift` /
`jitter` (growth direction), `direction` + `comb` (combing and wind), `gravity` + `droop`
(sag), `curl` + `curl_freq` (a helix), and `clump` + `clump_size` (tufts).

**`bald` keeps features bare.** A coat is grown per body *part*, but an eye or a nose is a
separate little sphere sitting *on* that part, and the part's groom roots area-uniformly
over the ring of skin it overlaps — so every strand rooted around the eye grows straight
across the eyeball, and no `length`/`lift`/`comb` fixes it, because the problem is where
the roots are, not which way they point. `bald "eye_l" 0.001` (a named scene sphere plus an
optional margin, or an explicit `<x> <y> <z> <r>`; repeatable) culls any strand that
reaches into that volume. The test is span-wise over the *whole* strand and runs *after*
clumping, so a hair that merely arcs through under `droop`/`comb`/`clump` goes too;
survivors are untouched, so the coat outside a zone is bit-for-bit unchanged and only the
count drops. The load line reports the cull.

**It is not a new kind of geometry.** The generator emits exactly the `Curve`/`CurveSeg`
records a hand-written `curve` produces, so the BVH, the CPU tracer, the CUDA megakernel
and the raster preview need no new code — everything above about round cones, bases,
taper, watertight joints and the `u`/`v`/`tangent` frame applies to generated strands
unchanged, and a groom inherits the GPU speedup for free.

**Area-uniform roots.** Over a mesh, a triangle is picked proportional to its area and the
barycentrics are sqrt-warped, so a low-poly belly and a dense face grow the same hairs per
square centimetre and `density` is meaningful. A `sphere` target is not tessellated at all
— roots land on the analytic surface with the analytic normal, so a furred ball has no
faceting in its coat and no tessellation bias in its density.

**Deterministic and parallel.** A strand is a pure function of `(surface, parameters, seed,
index)` — no simulation, no solver, no neighbour queries — so the build is a lock-free
`parallelFor` whose result does not depend on how the work was scheduled, and the same seed
always rebuilds the same coat (which is what a checkpoint/resume, a flyby, or a CPU-vs-GPU
comparison all quietly depend on). Growth is linear in the arc parameter `t` and every bend
is quadratic in it, so the root leaves the skin along its growth direction while the tip
carries the full displacement.

**Clumping changes shape, never density.** Strands blend toward their **nearest** tuft
guide with weight `clump · t`: roots stay exactly where the area-uniform sampler put them
while tips converge. Guides are located through a CSR uniform grid rather than by hashing
the root cell — hashing produces cube-shaped tufts on a grid, nearest-guide produces
Voronoi tufts, which is what hair does.

**Correctness.** `ftrace -checkfur` runs eight sections: roots lying on the target surface
(off-plane distance, in-triangle containment, sphere radial error); area-uniformity (a 3:1
area split must produce a 3:1 strand split, the mean barycentric must be ⅓ rather than the
½ an unwarped map gives, and `density × area` must be the exact count); determinism, with
the **two** consumers of the seed checked separately — the per-strand rng with clumping off,
and the guide rng by forcing the guide count to one at full clump strength, so every tip *is*
that guide's tip; growth direction never pointing into the skin, with lengths inside the jitter window
and the shaped arc inside its analytic bound; clumping collapsing tip spacing while moving
no root; the emitted chain being well-formed (segment count, contiguity, monotone taper and
`u`, correct back-pointers); a regression section for the load-order trap below; and `bald`
zones — no surviving segment inside a zone, survivors bit-for-bit unchanged from the same
seed grown without one, and a zone covering the whole target leaving nothing. Each
section is mutation-tested — a deliberate break in `fur.h` must make the section that owns
it fail — and that mutation run has twice caught a test that could not fail. It is why the
determinism section splits the two seed paths (with clumping on, either path alone moving is
enough to pass, so a build that had stopped seeding the *strands* from `spec.seed` slipped
through), and why the `bald` section grows a second zone that **floats clear of the skin**,
containing no roots at all: the original zone sat on the surface and swallowed the roots of
everything crossing it, so culling by root alone — exactly the bug `bald` exists to prevent —
passed it.

**Load-order trap (fixed, and pinned).** The deferred `fur` sweep runs during scene
*loading*, but `Tri::finalize()` — which computes geometric normals and back-fills absent
shading normals — does not run until `Scene::build()`. So the generator sees zeroed normals
on every quad, triangle and mesh without authored `vn`. Normalizing that zero vector made
every strand NaN, and the NaN was then swallowed by the flattener's coincident-point guard,
so a groom emitted **zero strands with no error printed anywhere**. The generator now
derives the geometric normal from the vertices itself and uses shading normals only when
they are genuinely present; `-checkfur` §7 builds on deliberately un-finalized triangles to
keep it that way.

**Limits.** The generator's ceiling is deliberate: no collision, no styling curves, no
interactive brushing. It also inherits the curve limits above — most importantly the
missing aggregate LOD, which is what decides how large a groom stays affordable. A
`mesh_instance` cannot be a target (its triangles live in a BLAS, not in world space);
see `known-issues.md`.

Worked examples: `scenes/fur_basics.ftsl` isolates each parameter; `scenes/fur_creature.ftsl`
is the payoff — an animal built from overlapping analytic spheres wearing ~300 000 strands
from a dozen `fur` blocks at one shared `density`, which is also a demonstration that fur
hides the seams of the geometry underneath it.

**Replacing a sculpted hairdo with strands: `tools/alice2_hair.py`.** A doll model whose hair
is a sculpted shell (the Alice2 GLB's `root.1` primitive) gets a real groom: the tool writes
`alice2_real_hair.ftsl` into a `hair_opus5.5` folder beside the model's `model` folder (finding the
GLB by a relative path) — the doll loaded with `skip_material root.1`, ~1000
guide curves, three guided `fur` blocks on an invisible scalp (90 000 strands of 0.24 mm), stray
flyaway `curve`s, a satin headband mesh and an indoor-room `.hdr` — following the sculpt's
silhouette and, more closely, photographs of the actual doll. `python tools/alice2_hair.py`
regenerates everything in about a minute (numpy, scipy, numba, Pillow; its geometry kit is
`tools/hairgeo.py`). What it found, which applies to any guided groom:

- **A part needs separate `fur` blocks.** A strand rooted beside a centre part blends guides
  from both sides of it; left- and right-going offsets average to a strand that crosses the
  part, and the part vanishes. Grow each side from its own scalp piece and its own guides —
  and only as far back as the part runs: split the back too and the halves open a parting all
  the way down.
- **Separate locks need lock-level guides and ONE-guide strands.** Per-lock variation (a wave
  phase, an end curl, a length) survives `guide_blend 1`–`2`; at `3`–`4` the inverse-square
  blend averages it away and the coat reads as one felted curtain. The tool's second version
  goes further: guides are grouped into locks (10–17° sectors by where they leave the head)
  that share their wave, length and curl exactly and gather toward their own centre line by
  the tip, and each strand follows its ONE nearest guide (`guide_blend 1`). Any blend across
  a lock boundary averages two locks into a strand that fills the gap, and any per-guide
  jitter inside a lock shows as short crossing tufts.
- **Waves read at twice their frequency.** An S-wave shows a highlight band on each slope, so
  10–15 cm crests (at this 1.9 m model scale) read as crimping; the photos' two or three loose
  bends down a lock needed 22–32 cm.
- **Bare ears and a framed face at once.** Both profile photos show the ears bare. Sweeping
  the side hair behind them (an order-preserving remap of its azimuth onto the band just behind
  the ear, while level with it) is not enough on its own: from the front the face then looked
  bald, because the tucked hair hugged the head. On the doll it stands well out to the side,
  far enough to frame the face from the front and still clear the ear in profile, so the sides
  keep all of the sculpt's volume and ease out fast.
- **Calibrate a pale `reflect` against a reference under the scene's own light.** `reflect` is
  the colour the coat reads as under *uniform* light; under a window the white cuticle highlight
  and the deep scattering pull a pale coat toward neutral-green. Measured on fur balls in the
  room: `reflect rgb 0.97 0.78 0.42` reads (1 : 0.99 : 0.66) of white, `0.98 0.60 0.28` reads
  (1 : 0.82 : 0.43) — the photographed doll's (1 : 0.82 : 0.46).
- **Light a pale coat with something large.** A small bright panel sparkles spectrally in every
  fibre and noise dominates; a large soft environment (the generated room) converges.

**Filling the sculpted hairdo instead: `tools/alice2_hair3.py` (v3).** The same kind of scene, written
to `hair_opus5.5_v3` beside the model folder. Instead of a designed hairstyle fitted to the sculpt's
silhouette, the guides fill the sculpt's own hair VOLUME:
- **The flow.** The volume is voxelized, the lock tips are found where the distance through it from
  the part peaks, and hair is treated as an incompressible flow from the scalp to those tips
  (Laplace's equation).
- **Where the photos overrule the sculpt.** The hair over and in front of the ears is cut away, and
  so is the scalp there: the sculpt covers the ears, but the photos show them bare, with the hair
  tucked behind. The ledge the sculpt leaves over the forehead is cut away too. The headband is
  wider than v2's, as in the photos, sits on the hair, and ends at the tops of the ears.
- **The guides.** Its streamlines from evenly spaced scalp roots are the guides: ~4200 of them, 99%
  of their points inside the sculpt.
- **Running it.** `D:/python314/python.exe -u tools/alice2_hair3.py [--glb <alice2.glb>] [--cache <dir>]
  [--mirror-ears]` takes about 10 minutes, or 4 with the volume and flow cached. `--mirror-ears` is for
  the symmetric head below: her left ear is placed as her right one's mirror image. design.md has
  the method.

What it adds to the list above:
- **A guided coat follows guides only as closely as the guides follow each other.** A strand is its
  nearest guide translated to its own root, so a volume is filled only if the guides are a few mm
  apart through all of it (v3: 3.2 mm at the roots) — and `clump` must be off where neighbouring
  guides diverge: a clump guide is itself a copy of one guide, and pulling tips toward it drags
  strands across between locks (strays over the face, a stringy texture).
- **No short guides.** A guide that ends near its root grows a fringe of short wisps.
- **End guides before they converge.** Streamlines that run on into a lock's tip converge on it from
  the whole lock, and render as a broom. v3 trims a random 0.8–3 cm off each such guide's end, so
  the lock tapers out.

**A symmetric face: `tools/alice2_symmetrize.py`.** It writes a new copy of the Alice2 GLB,
`<glb>_sym.glb` beside the original. The Hyper3D head is skewed: her right cheek and jaw fuller
than her left, her left temple fuller than her right, the nose, mouth and chin up to 10 mm off to
her right, the jaw tilted.
- **What it does.** It re-centres the midline features, averages the two sides along the midline
  and in the chin, brings the mouth to the model's own width with a shallower smile, then cuts
  the head along its mirror plane and mirrors her right half (shape and paint) into her left half's
  place, and flattens the normal map that carved the painted eyebrows in. Her right side was
  chosen against the photos (cameras fitted to landmarks): it fits the profile and three-quarter
  photos better, and its outline follows the profile's.
- **Running it.** `D:/python314/python.exe -u tools/alice2_symmetrize.py [--glb <in.glb>] [--out
  <out.glb>]` takes about half a minute. Then `tools/alice2_eyes.py --glb <glb>_sym.glb --scale 1.3`
  for the eyes (at the real doll's size; unscaled they would be her smaller right eye's),
  and `tools/alice2_hair3.py --glb <glb>_sym.glb --mirror-ears` for hair that fits the new head.
  design.md has the method.

**Crisp, matching eyes: `tools/alice2_eyes.py`.** It writes a new copy of the Alice2 GLB,
`<glb>_eyes.glb` beside the original. The model's eyes were 8–30 texels across in its shared atlas,
blurry, ringed by a brown smear, and sculpted unequal: her left eyeball much wider and more tilted
than her right, each in a trenched socket with a ridge and a corner flap.
- **What it does.** One eye, the model's two outlines averaged, is painted crisp after the photos
  (blue iris, pupil, catch-light, whites, lash line with a wing, crease) into a fine texture of its
  own. The same painting goes on both sides, mirrored through the face's fitted mirror plane, with
  the catch-light kept on the same side. Both sculpted sockets are reshaped over one region, the
  same on both sides: a smooth surface through the face round them, with a gentle 2 mm dome. Outside
  that region the face is unchanged, vertex for vertex.
- **The model's look is carried across.** The colour, roughness and normal map round the eyes are
  moved into the new texture, so the face round them shades as before.
- **Running it.** `D:/python314/python.exe -u tools/alice2_eyes.py [--glb <in.glb>] [--out <out.glb>]
  [--scale k] [--check] [--debug <dir>]` takes about a minute. `--scale` enlarges the eye about its
  middle. `--check` makes a copy with only the texture move,
  which renders exactly like the original. design.md has the method.
- **Using it.** `hair_opus5.5_v3/alice2_real_hair_eyes.ftsl` is the v3 hair scene on the symmetric
  doll with these eyes (`base_basic_pbr_flat_sparkle_sym_eyes.glb`).

### Implicit surfaces (`isosurface`)

Besides the explicit primitives above, geometry can be defined *implicitly* as the
zero set of a signed-distance field and rendered by **sphere-tracing** (see
`src/implicit.h`). An `isosurface { material <m>  <one field element> }` block contains
exactly one root **field element**, which is either a **leaf** primitive or a **CSG
combinator** whose children are themselves field elements:

| Leaf | Parameters |
|---|---|
| `sphere` | `center`, `radius` |
| `ellipsoid` | `center`, `radius <rx> <ry> <rz>` (a non-uniformly scaled sphere) |
| `box` | `center`, `size <x> <y> <z>`, `round` (corner-rounding radius, 0 = sharp) |
| `torus` | `major`, `minor` (ring / tube radii; axis = local +y) |
| `cylinder` | `radius`, `height` (axis = local +y) |
| `cone` | `radius` (bottom), `radius2` (top, 0 = pointed), `height` |
| `plane` | `normal`, `offset` |
| `function` | `expr "f(x,y,z)"` — arbitrary formula leaf (see below) |

| Combinator | Meaning |
|---|---|
| `union` / `intersect` / `difference` | hard boolean CSG (min / max / subtract) |
| `smooth_union` / `smooth_intersect` / `smooth_difference` | filleted boolean; blend radius `k` softens the seam |
| `blob` | alias for `smooth_union` — with `k`, children fuse like **metaballs** |

Every element (leaf *or* combinator) may carry its own `translate` / `rotate` / `scale`.
To rotate a leaf **in place**, position it with `translate` (applied outside the
rotation) rather than `center` (applied inside — it would orbit the world origin).
Non-uniform scale is supported (the field stays a valid Lipschitz-1 SDF by de-rating
the step to the smallest axis scale), so an `ellipsoid`, a squashed `box`/`torus`, etc.
all work. Surface normals come from the analytic field gradient. A worked example with
metaballs, drilled CSG, and a tilted torus is in `scenes/implicit.ftsl`. Implicit
surfaces are sphere-traced on **both the CPU and the GPU** (the device port matches the
CPU to Monte-Carlo noise).

#### Arbitrary-formula isosurfaces (`function`)

The analytic leaves above are all built-in signed-distance fields. To render the
surface of an **arbitrary equation** `f(x,y,z) = 0` — a gyroid, a Goursat/heart shape,
any hand-typed formula — use a `function` leaf:

```
isosurface {
    material gold
    function {
        translate 0.5 0.5 0.45           # (optional) place / rotate / scale the field frame
        expr "sin(28*x)*cos(28*y) + sin(28*y)*cos(28*z) + sin(28*z)*cos(28*x)"
    }
    contained_by { min 0.3 0.3 0.25   max 0.7 0.7 0.65 }   # REQUIRED bound box
    max_gradient 48                       # (optional) Lipschitz bound; auto-estimated if omitted
    accuracy 1e-4                         # (optional) march-step floor, world units
}
```

The `expr` string is compiled by the **same math VM as procedural patterns** (variables
`x y z`, `r = |p|`, and — for a field evaluated on an
[N-D slice](#implicit-fields-the-other-n-d-route) — `d4` … `d12`, plus `sin cos tan exp log sqrt abs floor fract sign min max pow
atan2 clamp mix smoothstep noise`, the vector-noise components `dnoisex/y/z` /
`dturbx/y/z` for gradient-noise domain warping, cellular noise
`worley/worley2/worleyd/worleyid(x, y, z, metric)`, blue-noise placement
`bnoise/bnoise2/bnoised/bnoiseid(x, y, z, r)`, and the constant `pi`). Because an arbitrary field is
**not** a signed distance and has no analytic bound, a `function` isosurface **must**
supply a `contained_by { min <x y z>  max <x y z> }` box (the region the surface is
marched inside). Safe sphere-tracing needs a **Lipschitz bound** `L ≥ max|∇f|` so a step
of `|f|/L` never overshoots the first zero crossing; give it explicitly with
`max_gradient`, or omit it and the loader auto-estimates it by sampling `|∇f|` over the
box (padded ×1.3). `accuracy` overrides the march-step floor. A `function` leaf also
composes inside CSG combinators (`union`, `difference`, `blob`, …) like any other leaf.
The worked gyroid example is in `scenes/function.ftsl`; expression isosurfaces run on
**both the CPU and the GPU** (the device evaluates the identical formula VM — an
expression sphere matches the analytic `sphere` leaf to RMSE ≈ 0.15 % on the same
backend).

**Container shape and caps.** The container can be a box **or a sphere**, and you can
choose whether the container *seals* the solid it cuts:

```
isosurface {
    material gold
    function { expr "f_enneper(x, y, z, 1)"  scale 1.7  translate 0 1.2 0 }
    contained_by { sphere { center 0 1.2 0  radius 1.7 } }   # curved boundary
    max_gradient 20
    open                                                     # (optional) don't cap
}
```

`contained_by { sphere { center <x y z>  radius r } }` clips the ray along a **smooth
curved boundary** instead of the axis-aligned `min`/`max` box, so an *unbounded* surface
(e.g. `f_enneper`, or a solid that pokes out of the container) reads as a natural rounded
edge rather than hard box facets. The sphere `center`/`radius` are taken in the field's
frame and transformed to world (exact under uniform scale; a conservative bounding sphere
under rotation/shear). Where the container wall slices through **solid** material
(`f < 0`), it is **capped** by default — sealed with a flat/curved face of the isosurface
material (a cleanly sawn-off solid). The **`open`** keyword suppresses those caps, leaving
the surface's cut edge and a see-through opening into the interior (`open off` forces the
default). Caps only affect surfaces that actually reach the container wall; a fully
bounded surface never touches it, so the choice is moot. Both the container shape and the
cap policy run identically on CPU and GPU.

##### POV-Ray internal functions (`f_torus`, `f_heart`, …)

The formula VM also ships the **complete set of POV-Ray's built-in isosurface
functions** — the classic `functions.inc` library (`f_torus`, `f_heart`,
`f_klein_bottle`, `f_superellipsoid`, `f_dupin_cyclid`, `f_helix1`, `f_spiral`,
`f_kummer_surface_v1/v2`, `f_boy_surface`, `f_steiners_roman`, and ~60 more). They are
**exact ports of POV-Ray's own C++ source** (`source/vm/fnintern.cpp`), so a scene using
them evaluates to the same field POV-Ray computes — call them straight from any `expr`
string, no `#include` needed:

```
isosurface {
    material copper
    function {
        expr "f_torus(x, y, z, 0.28, 0.10)"    # major R = 0.28, minor r = 0.10
        translate 0.5 0.5 0.5   rotate 62 0 0
    }
    contained_by { min 0.05 0.05 0.05   max 0.95 0.95 0.95 }
    max_gradient 1.5
}
```

Exactly as in POV-Ray, the **first three arguments are the coordinates** (`x, y, z`,
which you may pre-transform) and the rest are the function's parameters — e.g.
`f_torus(x,y,z, majorR, minorR)`, `f_heart(x,y,z, strength)`,
`f_superellipsoid(x,y,z, e, n)`. Distance-like functions (`f_torus`, `f_sphere`,
`f_rounded_box`, `f_helix1`) are ~unit-Lipschitz and march robustly; the many
**polynomial** surfaces (`f_heart`, `f_klein_bottle`, `f_dupin_cyclid`, …) are not signed
distances, so give them a `max_gradient` (POV clamps most of them to ±10, so a bound in
the 5–50 range usually works).

The **noise-based** entries — `f_noise3d`, `f_noise_generator`, `f_ridge`, `f_ridged_mf`,
`f_hetero_mf` — are supported too, driven by an **exact host+device port of POV-Ray's
Perlin `Noise()`** (`src/pov_noise.h`, generated by `tools/pov_noise_gen.py`): POV's init
tables are re-derived and baked in, so a scene like
`sqrt(x*x+z*z) - 1 + 0.5*f_noise3d(3*x,3*y,3*z)` yields the same bumpy field POV produces,
identically on CPU and GPU (all three noise generators: 1=Original, 2=RangeCorrected
[default], 3=Perlin). Only `f_pattern` (which needs POV's full pattern/pigment engine)
remains unported — tracked in `known-issues.md`. The functions are generated by
`tools/pov_functions_gen.py` into `src/pov_functions.h` and evaluated by the same
host+device VM, so they render identically on CPU and GPU.

##### Ray-march strategy (`method`, `refine`)

Any `isosurface` (analytic *or* `function`) chooses how the ray finds the field's first
zero crossing:

| Key | Values | Meaning |
|---|---|---|
| `method` | `adaptive` (default) / `sample` | how the ray steps toward the surface |
| `samples` | `<n>` | *sample mode only* — number of fixed steps across the container's diagonal (default 256; or size the step with `accuracy`) |
| `refine` | `bisect` (default) / `regula_falsi` | how a bracketed sign change is refined to the root |

- **`adaptive`** steps by `max(|f|/max_gradient, accuracy)` — sphere-tracing for a true
  SDF (`max_gradient = 1`), or a Lipschitz-bounded march for a `function` field. With a
  correct `max_gradient` it **provably cannot skip** the first crossing (across one step
  `f` can change by at most the step size, so it can't dip through zero and back), and it
  slows down only near surfaces. This is the right choice almost always.
- **`sample`** ignores `|f|` and marches by a **fixed** world step (POV-Ray's sampling
  mode). It needs **no** Lipschitz bound, so it's the fallback when `max_gradient` can't be
  trusted (spiky/near-unbounded gradients where the auto-estimate is unreliable) — but a
  feature thinner than one step *between two samples* can be missed, so raise `samples`
  until the surface is clean.
- **`refine`** only changes root-polishing speed, not the result: `bisect` is
  unconditionally robust (linear); `regula_falsi` (secant with the Illinois safeguard)
  converges faster on smooth brackets. Both land on the same root to ~1e-12.

Validated: on a clean surface the `sample` and `adaptive` marchers agree to RMSE ≈ 0.4/255
(CPU) / 0.01/255 (GPU) — same geometry, both backends. `scenes/function.ftsl` uses the
adaptive default; `method sample` + `samples`/`refine` are shown in the scraps test
scenes.

##### Exporting an isosurface to a mesh (`-export-mesh`)

Any scene's isosurfaces can be **polygonised into a watertight triangle mesh** and written
as an OBJ (for import into Unreal, Blender, etc.) instead of being rendered:

```
ftrace -in scene.ftsl -export-mesh out.obj -mesh-res 192
ftrace -in scene.ftsl -export-mesh out.obj -mesh-res 256 -mesh-adaptive -mesh-decimate 0.35
```

| Flag | Meaning |
|---|---|
| `-export-mesh <file.obj>` | polygonise every `isosurface` in the scene (marching **tetrahedra**), write an OBJ, then exit (no render). Each isosurface becomes one OBJ object (`o isosurface_k`). |
| `-mesh-res <N>` | **fineness** — grid cells along the longest bounds axis (default 128). The other axes get proportional counts so cells stay ~cubic. Higher = more triangles / finer detail. |
| `-mesh-adaptive` | after marching, run a curvature-adaptive **quadric-error decimation** pass. |
| `-mesh-decimate <f>` | adaptive target: keep this fraction of triangles (default 0.5; implies `-mesh-adaptive`). |

The exporter reuses the **exact field the renderer sees** — `f(x,y,z)` for edge crossings and
`∇f` for normals — so the mesh matches the rendered surface. It uses **marching tetrahedra**
(Kuhn/Freudenthal 6-tet split of each cell) rather than marching cubes: tetrahedra have no
face-ambiguous cases, so the output is a guaranteed **watertight 2-manifold** (marching cubes
can leave holes / non-manifold edges). The field is **intersected with its `contained_by`
domain box** (a CSG `max(f, boxSDF)` over a lattice padded a couple cells beyond the box), so a
surface that reaches the boundary is sealed with a flat cap into a **closed solid** instead of
leaving an open rim. Vertices are welded by a canonical grid-edge id (adjacent cells reference
one vertex ⇒ **no cracks**), crossings are refined by bisection on the real field, per-vertex
normals come from the field gradient (box-face normals on caps), and each triangle is wound so
its geometric normal points outward.

**Watch the cap warning.** Capping is only correct when `f < 0` means *inside the shape you
want*. If the expression's sign is inverted, "solid" becomes everything **outside** the shape,
the container sits entirely within it, and the exporter faithfully returns the whole container
as a closed shell with the intended surface hollowed out invisibly inside — an export that
looks like a plain ball or box from every angle. Since v0.121.0 the exporter measures how many
output triangles lie on the cap and says so:

```
[export-mesh]   WARNING: 66% of these triangles are CONTAINER CAP, not surface.
```

If you see that, either add `open` to the `isosurface` (skip capping, keep the raw cut rim) or
negate the expression. This is not hypothetical — it is how `meshes/klein_a120_b060_c30_d127*.obj`
silently became featureless balls; see `known-issues.md`.

The **adaptive** pass collapses cheap edges first: the quadric error is near-zero on flat
regions (a vertex can slide freely) and large where the surface curves, so triangles thin out
on flat areas and stay dense on detailed ones — the requested curvature-driven tessellation. A
**link-condition** test plus foldover rejection keep the mesh a watertight 2-manifold through
the collapses. (The mesher runs on the CPU; it reads `Implicit::eval`/`gradient` from
`src/isomesh.h`.)

##### Auditing airtightness (`-check-watertight`)

Glass (`dielectric`) surfaces must be **watertight** — a closed 2-manifold where every edge
is shared by exactly two triangles. The renderer decides *entering vs exiting* from the
surface normal at each hit and carries the "which medium am I inside" state along the whole
photon path, so a **hole** (boundary edge) lets a ray reach the interior without a refraction
event and desyncs that bookkeeping, a **non-manifold** edge (3+ faces) is geometrically
ambiguous, and a **flipped** (inconsistently-wound) facet inverts the enter/exit test — any of
which bends light wrong for the rest of that path and can splash artifacts far from the object.

```
ftrace -in scene.ftsl -check-watertight      # or the -airtight alias
```

audits every named `mesh` and every `isosurface` (polygonised at `-mesh-res` first), prints a
per-object `[OK]`/`[WARN]` report with the offending edge counts, then exits without rendering.
Dielectric objects are flagged with `!` since a leak actively corrupts their refraction. The
process exit code is non-zero if any object is not airtight, so it doubles as a CI gate. (Marching
cubes output is watertight by construction; warnings there usually mean a `contained_by` box
clipped the surface open. Imported OBJ meshes are the common offender — self-intersections and
mouth openings show up as non-manifold or boundary edges.)

Note the renderer intersects an isosurface by **ray-marching the analytic field directly** at
render time — it never builds a mesh. Marching cubes runs only offline, for `-export-mesh` and
for the `-check-watertight` audit (which polygonises the field purely to reuse the same mesh
edge-checker). So the audit on an isosurface is a faithful *proxy* for the field's closedness,
not the exact geometry the renderer marches.

##### Auditing the *marched* field directly (`-check-airtight`)

Because `-check-watertight` audits a polygonised *copy* of an isosurface, it inherits marching
cubes' resolution blind spot: a leak, a thin wall, or a spike narrower than a grid cell can slip
through. `-check-airtight` instead probes the **exact zero level-set the renderer sphere-traces** —
it calls the same field marcher the camera rays use, so there is no proxy.

```
ftrace -in scene.ftsl -check-airtight              # 4000 chords/isosurface
ftrace -in scene.ftsl -check-airtight -check-airtight-rays 20000
```

The test is a Monte-Carlo **ray-parity** audit: it fires random chords that start and end
*outside* the container, so both endpoints are unambiguously outside the solid. A closed,
airtight solid crosses its boundary an **even** number of times along any such chord (every entry
is matched by an exit), so the renderer's marcher must report an even hit count. An **odd** count
means the interior connects to the exterior — a leak:

- on an **`open`** (uncapped) surface, the solid poking through a `contained_by` wall (an open
  cap) — the audit also directly samples the container boundary and reports the interior area and
  its worst `f`, and suggests `capped` / shrinking `contained_by`;
- on a **`capped`** surface, a crossing the marcher *skipped* — a wrong `max_gradient`/Lipschitz
  bound overshooting, or a feature thinner than the march step — which shows up as a real light
  leak at render time.

A dense reference sampling (finer than the march step) runs alongside; where the marcher finds
*fewer* crossings than the reference it flags **overshoot** even when parity stays even (two
missed crossings). Non-destructive, exits non-zero on any leak (so it too works as a CI gate).
An analytic isosurface, unlike a mesh, cannot self-intersect — it is a level set of a continuous
field, locally a smooth manifold at every regular point — so this audit only tests closedness,
not self-intersection.

##### Repairing a non-airtight mesh (`tools/repair_mesh.py`)

There are two philosophies for getting watertight geometry, and they are complementary, not
ranked:

- **Author it airtight** with **`manifold3d`** (Emmett Lalish's Manifold library). Its guarantee
  is a *closure property* — **manifold in ⇒ manifold out**: its boolean/offset operations, given
  valid 2-manifold inputs, are algorithmically guaranteed to produce a valid 2-manifold, so you
  never *introduce* a leak. It achieves that by **requiring clean input** — hand it a broken mesh
  and it reports a non-manifold error rather than fixing it. Reach for it when you build/combine
  geometry (CSG) and want to never produce a self-intersection or crack in the first place. It is
  *not* a repair tool.
- **Repair a broken mesh** after the fact with **`tools/repair_mesh.py`**, which wraps two
  engines (both `pip install`-able):
  - **pymeshlab** (default, `pip install pymeshlab`) — MeshLab's repair filters, run as an
    *ordered pipeline* (order matters): merge-close-vertices (welds coincident vertices so a
    pinch becomes a visible singularity) → remove-duplicate/null-faces → repair-non-manifold-edges
    (`method=0` removes the offending faces) → repair-non-manifold-vertices (splits pinched
    sheets apart) → close-holes (caps the openings that leaves). This is the **go-to engine for
    the "pinch vertex" defect** (N surface sheets snapped to one point) that AI mesh generators
    emit — a defect that is a valid 2-manifold in raw OBJ indexing but non-manifold once
    coincident vertices are welded, which is exactly the class MeshFix leaves untouched. It is
    the engine that took the Klein bottle to `[OK]`.
  - **pymeshfix** (`--engine meshfix`) — Marco Attene's MeshFix: best for genuine self-intersections
    and large holes; weaker on pure non-manifold pinches.

```
python tools/repair_mesh.py broken.obj fixed.obj            # MeshLab engine
python tools/repair_mesh.py broken.obj fixed.obj --engine meshfix
# repair a master mesh, then place the result exactly where a derived copy sat:
python tools/repair_mesh.py master.obj staged.obj --place-like staged_original.obj
```

Re-audit the output with `-check-watertight` to confirm `[OK]`. (Example: the `klein_hunyuan`
glass mesh had a single 3-sheet pinch vertex — invisible in raw OBJ indexing but a non-manifold
singularity once coincident vertices are welded; `repair_mesh.py` with the MeshLab engine removes
the pinch and closes the hole, taking it to `[OK]`.)

## Textures

`texture "name" { file <path> encoding srgb|linear filter nearest|bilinear wrap
repeat|clamp|mirror }` loads PNG / JPG / HDR / PPM / PFM images; bind one to a
diffuse albedo with `reflect texture:<name>`. Each texel is Jakob–Hanika
upsampled to a reflectance spectrum. UVs come from quad corners, OBJ `vt`
(`uv use_mesh`), a procedural `planar`/`spherical`/`cylindrical` projection, or
per-hit `triplanar` box projection for un-UV'd meshes (see Geometry). Besides
base-colour albedo, a texture can also drive a **scalar** parameter: a grayscale
**roughness map** on `glossy` (`roughness texture:<name>`) or a **film-thickness
map** on `thinfilm` (`film_thickness_map texture:<name>`, a 0..1 profile × the
nominal `film_thickness`). All of these run on both the CPU and GPU forward paths.
A texture can also be an **indexed-spectral palette** — `palette { 0 spectrum:navy
1 spectrum:crimson … }` maps red-channel indices (0..255) to named reflectance
spectra, looked up nearest (CPU only; GPU falls back). A 2-child `mix` can take a
**blend mask** (`weight_map texture:<name>`) that selects child 0 vs child 1 per hit.
A scalar map on `ior` remains future work.

Any material can also carry a **tangent-space normal map** — `normal_map
texture:<name> strength <s>` — that perturbs the shading normal per hit without adding
geometry, so a flat surface picks up per-texel highlights and self-shadowing. The map
must be declared `encoding linear` (it stores raw XYZ vectors, not sRGB colour; the
loader warns if it isn't). Per-triangle tangents are derived from the UV gradients
(with a stored handedness sign), the sampled `[0,1]` texel is remapped to a
`[-1,1]` vector, rotated through the surface TBN frame, and blended toward the
geometric normal by `strength` (1.0 = full). Tangents follow mesh instances, and the
perturbed normal is applied at the single intersection choke point so **every**
renderer — backward, forward, BDPT, VCM, SPPM, photon-map — and both the CPU and GPU
paths shade identically. Seen from behind, an opaque surface shows its relief toward the
viewer as authored -- bumps stay bumps whichever way it is wound, so a `quad` floor (which
faces down) reads the same from above -- and a surface light can cross shows the same relief
from its back, its normal the front one negated, so light crossing a normal-mapped pane meets
one surface either way (since 0.400.2, in the tracers and both previews; before, one of the
relief's two slopes came out mirrored from behind, and on a mesh wound against its `vn` the
slope along v from in front too -- as it did, until 0.400.4, under a mirroring
`mesh_instance` such as `scale -1 1 1`). See `scraps/ripple_test.ftsl` (a flat wall reading as
corrugated under grazing light).

A texture's albedo can also be **procedural in UV space**: in place of `file`, give
three quoted ftsl expressions of the surface UV — `rgb "r(u,v)" "g(u,v)" "b(u,v)"`
(the pattern infix grammar; variables `u v`, constant `pi`; each output clamped to
`[0,1]`, interpreted as linear RGB). ftrace bakes them once at load to a `res`×`res`
grid (default 512) and then treats it exactly like an image texture — the same
UV-wrap, Jakob–Hanika upsampling, triplanar, GPU and raster paths, and
`reflect texture:<name>` binding all apply unchanged. This completes the skin matrix
alongside image skins and 3-D-space procedural patterns: a **UV-space procedural**.
See `scenes/procskin.ftsl` (loom: `ProcTexture` / `func_skin`).

A texture can also be **grown rather than drawn**, by a
**Gray–Scott reaction–diffusion** simulation run once at load:

```
texture "hide" {
    reaction { preset spots      # spots | holes | maze | coral | worms | mitosis
               sim 256           # solve grid (see below — this is the density knob)
               steps 6000 }      # how long the reaction runs
    wrap repeat
}
```

Two chemicals diffuse and react — `du/dt = Du·∇²u − uv² + F(1−u)`,
`dv/dt = Dv·∇²v + uv² − (F+k)v` — and Turing's observation, which is the reason this
is here, is that the *uniform* solution of such a system can be unstable to spatial
perturbation while remaining stable in time. A featureless sheet therefore organises
itself into spots, labyrinths or dividing blobs with an intrinsic wavelength that
appears nowhere in the equations. That makes it categorically different from every
other source here: `noise`, `worley`, `gabor` and `bnoise` all place features *by
fiat*, whereas these are the **outcome of a process**, so their spacing, branch points
and defects are correlated the way a real coat pattern's are — and this is in fact the
standard model of exactly that (animal markings, coral, fingerprints, chemical Turing
patterns in a gel). It is a **bake** and not a pattern op because the value at a point
is the endpoint of a trajectory of the whole field: there is no local closed form to
evaluate per hit. Living in `texture` means the entire existing pipeline then applies
with no renderer changes at all — UV wrap, Jakob–Hanika upsampling, triplanar, GPU
upload, raster preview, `reflect texture:<name>`, and `tex:<name>(u, v)` as one term
inside a pattern formula.

Notes that matter in practice:

- **It tiles seamlessly.** The Laplacian wraps on both axes, so the solve runs on a
  torus. This cannot be retrofitted — blending the edges of a finished RD field would
  destroy precisely the long-range correlations that make it not-noise — so the
  topology is chosen up front, and the seed is periodic for the same reason.
- **`sim` is the density knob, not `res`.** A feature is a fixed number of *grid cells*
  wide, so doubling `sim` puts twice as many features across the texture; `res`
  (default `sim`) only sets the resolution the result is stored at.
- **Presets are load-bearing.** The (F, k) plane is mostly *not* interesting — outside
  a thin crescent every seed decays back to the uniform state — and the crescent is
  only about 0.01 wide in `k`, so plausible-looking hand-picked numbers usually give a
  blank texture. `feed`/`kill` are authorable for exploring it, and a solve that
  settles to a uniform state warns at load rather than silently baking a grey sheet.
- **The default diffusion is a rescale of the textbook one** (`Du` 1.0 / `Dv` 0.5 =
  0.16 / 0.08 × 2.5²). Multiplying both by s² is a pure spatial rescale of the same
  continuum problem, so published (F, k) values still mean what they say, but each
  feature becomes s× wider in cells; at the raw 0.16 a spot is only ~4 cells across
  and comes out visibly *square*, pixel-locked to the lattice.
- **Explicit Euler has a stability bound**, `dt·max(Du,Dv)·1.6 ≤ 2` (the 9-point
  stencil's Fourier symbol bottoms out at −1.6). Exceeding it does not degrade
  gracefully, it goes to NaN in a few dozen steps, so it is a **load error**, not a
  warning.
- **Not every regime converges.** Spot and blob regimes settle; the `maze` regime
  genuinely never does — its corridors keep reconnecting — so there `steps` is an
  aesthetic choice rather than a convergence criterion.

Worked example `scenes/pattern_reaction.ftsl` (a maze wall, spots gated by a noise, a
3×3 seamless tiling, pitted flooring, and a triplanar-projected leopard torus),
deterministic self-test `ftrace -checkreaction`.

### Stochastic tiling (`tiling stochastic`)

Any image texture can be tiled **without the lattice being visible**, by
**histogram-preserving blending** (Heitz & Neyret, HPG 2018):

```
texture "lichen" {
    file     scenes/lichen.ppm
    encoding srgb
    wrap     repeat
    tiling   stochastic     # default: none
    patch    1.0            # lattice cell size, in texture repeats (1 = the paper's)
    seed     3              # which realisation of the random crop offsets
}
```

The problem it solves is *not* seams — a seamlessly periodic source still fails, because
at six repeats per metre the eye locks onto the same feature marching in a grid, and no
wrap mode can fix that. The only cure is to stop showing the same crop twice.

At every shading point the operator draws **three randomly offset crops** of the source
on a triangle lattice and blends them with the barycentric weights. Done naively that
is *worse* than repeating: averaging three crops of a bimodal image yields the mean of
its two modes — a colour occurring nowhere in the source — and the texture turns to
soup. So instead each channel is **rank-transformed** at load onto `N(1/2, 1/6)`, the
three taps are blended there, the variance the average destroyed is restored by
dividing the centred blend by `sqrt(Σwᵢ²)`, and the result is inverted through a stored
1-D LUT. Every value emitted is therefore a value the source actually contains:
contrast, histogram and colour statistics survive, the lattice does not.
(`Σwᵢ²` averages `1/2` for Dirichlet(1,1,1) weights, so an unrestored blend would sit at
`0.707×` the source's standard deviation; `-checkstochtile` measures both.)

Notes that matter in practice:

- **`patch` is measured in texture repeats**, not metres or texels, so it composes with
  whatever UV scale the projection uses. `patch 1.0` is the paper's default; smaller
  values shuffle more aggressively at the cost of blurring features larger than a cell.
- **`seed` picks the realisation.** Two textures with the same file and different seeds
  decorrelate; the same seed reproduces exactly, on every backend.
- **The blend happens in linear RGB, not in spectral-coefficient space.** Jakob–Hanika
  coefficients are *not* a colour space — interpolating them channel-wise produces
  visible blue-cyan fringing — so the three taps are blended as RGB and the blended
  colour is then converted to a reflectance through one shared, texture-independent
  64³ coefficient LUT (built lazily, threaded, ~0.6 s, 3.1 MB, the first time a
  stochastic texture loads). This is also what lets the spectral CPU path, the CUDA
  path and the mode-`W` raster preview run the *identical* operator on the *identical*
  planes.
- **Cost is three taps instead of one**, plus a LUT lookup per channel; the
  rank-transform planes are built once at load and roughly double the texture's memory.
- Works with every UV source (including `triplanar`), on `reflect texture:<name>` albedo
  and inside `tex:<name>(u, v)` pattern terms, on CPU and GPU alike.

Worked A/B example `scenes/stochtile.ftsl` (one wall, two halves, one source image:
`tiling none` on the left, `tiling stochastic` on the right), deterministic self-test
`ftrace -checkstochtile`.

## Procedural patterns (math-driven materials)

A `pattern "name" { … }` block compiles a **scalar field** — a function of the hit
point evaluated per shading sample — that can drive any scalar material parameter
*procedurally*, without a texture image. The variables available to a pattern are the
world-space position `x y z`, the implicit field value `f` (the SDF value at the hit,
`~0` on an isosurface; `0` for explicit geometry), the surface normal `nx ny nz`, the
radius `r = √(x²+y²+z²)`, the **surface UV coordinates `u v`** (mesh-interpolated,
or a native-primitive wrap — see below), the **mean curvature `curv`** (see
*Curvature-driven, non-stationary patterns* below), the **enclosure `cavity`**
(see *Enclosure-driven patterns* below), and the **shading footprint `fw`** (see
`fnoise` below). Two authoring forms:

- **Free-form expression** — `expr "0.5 + 0.5*sin(40*y)"` (must be quoted). Compiled by
  a shunting-yard parser to a postfix scalar VM. Supports `+ - * / ^ %`, comparison-free
  math, `pi`, and functions `abs sqrt sin cos tan exp log floor fract sign saturate min
  max atan2 step pow clamp mix smoothstep noise gabor fnoise`. On top of the scalar `noise` there is
  **vector-valued gradient noise for domain warping**: `dnoisex/y/z(x, y, z)` are the
  three decorrelated components of POV-Ray's `DNoise` vector at a point, and
  `dturbx/y/z(x, y, z, octaves, lambda, omega)` the components of its octave sum
  `DTurbulence` (POV defaults 6, 2.0, 0.5; `octaves` clamps to [1, 10]; values signed,
  roughly `[-1, 1]`). Where scalar `noise()` can only modulate a value, these *displace
  the coordinate another pattern is sampled at* — `sin(6.2832*(3*x +
  1.1*dturbx(3*x,3*y,3*z, 6, 2, 0.5)))` is the classic POV marble; worked example
  `scenes/pattern_warp.ftsl`, deterministic self-test `ftrace -checkvnoise`.
  There is also **cellular (Worley / Voronoi) noise** — one jittered feature point
  per unit lattice cell, queried by `worley(x, y, z, metric)` (F1, the distance to
  the nearest point), `worley2` (F2), `worleyd` (F2−F1, `0` exactly on cell
  borders — crack networks), and `worleyid` (a flat per-cell random value in
  `[0,1)`), all under a runtime `metric` operand rounded and clamped to
  **0 Euclidean / 1 Manhattan / 2 Chebyshev**. Distances are raw at cell size 1
  (Euclidean F1 mean ≈ 0.65), F1/F2 are exact (adaptive ring search, not the
  common 3×3×3 approximation) and CPU/GPU bit-identical; worked example
  `scenes/pattern_worley.ftsl`, deterministic self-test `ftrace -checkworley`.
  And there is **anisotropic, band-limited Gabor noise** —
  `gabor(x, y, z, f, wx, wy, wz)`, returning `[0,1]` with mean `0.5` like `noise`.
  `f` is the frequency in **cycles per unit of the coordinates you hand it**, and
  `(wx, wy, wz)` is the **steering direction**: the field oscillates *along* that
  vector, so the visible streaks run perpendicular to it. A zero-length vector means
  **isotropic band-pass** noise. Both the direction and the frequency are ordinary
  sub-expressions, so they can vary from point to point — which is the reason the
  primitive exists. Steering a *lattice* noise means writing `noise(R(p)·p)`, whose
  Jacobian is `R + (dR/dp)·p`: the second term grows with distance from the origin, so
  the texture shears further and further out and never has quite the orientation you
  asked for (the same trap as spatially varying frequency — see *Putting them
  together* below). A Gabor kernel only sees the offset from **its own centre**, at
  most one cell, so a varying direction leaves a residual bounded by the local turning
  rate rather than by `|p|`. Being band-limited it is also the one noise here that
  minifies gracefully. Everything is analytic: the impulses are a genuinely
  homogeneous Poisson process (so the field is stationary under *arbitrary*, not just
  integer, translation), the compactly supported C² envelope makes the 3×3×3 search
  exact rather than the usual 95%-of-a-Gaussian, and the per-impulse random phase makes
  the variance independent of `f`. Worked example `scenes/pattern_gabor.ftsl`
  (isotropic speckle, brushed metal, wood rings round an off-screen trunk, flow-aligned
  fibre), deterministic self-test `ftrace -checkgabor`.
  Alongside Worley there is **blue-noise (Poisson-disk) placement** —
  `bnoise(x, y, z, r)` / `bnoise2` / `bnoised` / `bnoiseid`, the same four slots over a
  point set with a **guaranteed minimum separation** `r` (in cell units, clamped to
  `[0,1]`). This is the placement primitive for scattered features — freckles, pores,
  seeds, dimples, spatter. Worley's sites are a jittered lattice, so two of them can be
  arbitrarily close (both jitter to the shared cell wall) while elsewhere the lattice
  leaves holes; threshold F1 to draw spots and that clumping reads instantly as computer
  texture. Evenness is a property of *where the points are* and cannot be recovered
  downstream, which is why it needs its own primitive rather than a filter. `r` sweeps
  continuously: at `r = 0` nothing is excluded and the set is exactly the jittered
  lattice (so this is a strict generalisation of Worley's placement); at `r = 1` it is
  maximally blue, keeping 0.2661 points per cell. Pair `bnoiseid` with `bnoise` to give
  each spot its own radius — equal-sized dots read as polka dots, unequal ones as
  freckles. Classical dart-throwing is *sequential* and so cannot answer a per-hit query
  at all; instead acceptance here is one round of Luby's maximal-independent-set
  algorithm under a strict total order on candidates (equivalently a Matérn type-II
  thinning of a jittered lattice), which makes the separation a **theorem** and
  membership a purely **local** predicate — so an unbounded set is queryable in `O(1)`
  with no bake, no tiling and no repetition, at essentially Worley's cost (29 cells
  hashed per query against Worley's 27). Worked example
  `scenes/pattern_bluenoise.ftsl` (which puts Worley- and blue-noise-placed spots on the
  two halves of one wall at matched density), deterministic self-test
  `ftrace -checkbluenoise`.
  And there is **filtered (band-limited) fBm** — `fnoise(x, y, z, w, octaves)`, the sum
  of `octaves` octaves of the same lattice `noise` at lacunarity 2 and gain 0.5, again
  `[0,1]` with mean `0.5`, but with each octave weighted by how much of it a shading
  sample **of width `w` can actually resolve**. `w` is in the units of the coordinates
  you hand it (scale the coordinates, scale the width) and is the **diameter of the
  surface patch the sample stands for**; `w ≤ 0` means unfiltered and reproduces plain
  fBm exactly, so filtering is opt-in and free when off. This is the antialiasing
  primitive: every other noise here is evaluated at a *point*, which is a lie once the
  sample stands for an area — the finer detail does not merely vanish, it folds down
  into a moiré of the sampling lattice, and more samples do not fix it. The per-octave
  weight is the **linear-MMSE coefficient measured off this very lattice**
  (`scraps/fnoise_fit2.py`, pinned by the self-test) rather than a chosen falloff, and
  the measurement contradicts the intuitive design twice over: the optimal weight is
  still `0.95` **at** Nyquist and `0.81` where a naive cutoff would already have dropped
  the octave whole, and over-filtering is *not* the safe direction — it deletes
  low-frequency content the footprint genuinely contains and lands further from the
  truth than no filtering at all. (For the same reason `w` means a 2-D surface patch and
  not a solid ball: their weights differ by a whole power of `w` in the tail.) It is the
  **deterministic** samplers this is for — mode `W`, the raster preview, and low-spp
  backward renders; the forward photon modes already integrate each pixel's footprint
  stochastically, so there `w` buys nothing and costs detail. Deterministic self-test
  `ftrace -checkfnoise`, which measures the result against a brute-force footprint
  average rather than merely asserting that it blurs. Worked example
  `scenes/pattern_fnoise.ftsl`.
  You do not have to derive `w` yourself: the variable **`fw`** *is* it — the
  world-space diameter of the surface patch one shading sample stands for, computed by
  the renderer at the hit, so `fnoise(90*x, 90*y, 90*z, 90*fw, 3)` is the whole idiom
  (scale the width exactly as you scaled the coordinates; `fw` is always in world
  units). It is built from the solid angle one pixel subtends — via
  `Camera::pixelSolidAngle`, so fisheye and panoramic lenses need no special case —
  the hit distance, and the obliquity: the footprint on a slanted surface is an
  *ellipse* with minor axis `d` and major axis `d/|cos|`, and `fw` reports the
  geometric mean, i.e. the disc of equal area (clamped at `|cos| = 0.02`, or every
  silhouette would filter to a flat grey band). Supersampling divides it by `√spp`,
  since jittered samples already average over the footprint — so the filtering backs
  off on its own as a render converges and one scene serves both a 1-spp preview and a
  ground-truth render. **`fw` is 0 — meaning *unfiltered*, never a small blur —
  wherever the renderer cannot honestly answer**: the forward photon modes and
  stochastic mode `R` (both already area-average), secondary bounces (which would need
  ray differentials to know how far their footprint had spread), and implicit-field /
  medium formulas (evaluated at march samples, not at a surface). It is filled at
  primary hits in mode `W` and at every pixel of the raster preview, and — like `curv`
  and `cavity` — is rejected in an `emit` pattern, where it is doubly wrong because an
  emitter's radiance cannot depend on who is looking at it.
  It can also **sample a declared image
  as a term**: `tex:<name>(u, v)` returns the mean of the texel's three linear RGB
  channels (the same `Texture::scalarAt` sampler a `texture:<name>` slot binding uses,
  honouring that texture's `filter`/`wrap`), so a photo can be one *operand* of a formula
  — `expr "saturate(tex:grime(u,v) * (0.5 + 0.5*sin(28*u)) * 2)"` — instead of only being
  pasted over a slot. Its coordinates are ordinary sub-expressions, so the lookup can be
  warped. `tex:` needs a real surface, so it is a **compile error** in an isosurface
  `function { expr }`, in a medium `density`/`ior` program, and at load-time constant
  sites — never a silent zero. Worked example: `scenes/pattern_tex.ftsl`.
  It can equally **sample an N-D array of authored numbers**: a `grid "name" { shape …
  lo … hi … outside … data { … } }` block declares a **regular lattice in 1–4
  dimensions** (samples in C order, axis 0 outermost), and `grid:<name>(c0, …)` reads it
  back with separable **N-linear** interpolation — so a measured curve, a lookup table or
  a small height field becomes a term in a formula. The call's **arity is the grid's own
  dimensionality**, so a wrong argument count is a compile error rather than a silent
  zero. `lo` defaults to zeros and `hi` to the unit-spacing *index* lattice (coordinates
  are then literally indices); a single `hi` number gives an isotropic lattice. Outside
  the box, `outside` picks `clamp` (default), `wrap` (period `hi-lo`) or `extrapolate`.
  `data` can also be written **bracketed**, and then the **nesting is the shape**
  (`data [[0 1 2][3 4 5]]` is a 2×3 grid), so `shape` need not be written at all — the one
  shape you can't get wrong, because it isn't written down twice.
  Grids upload verbatim to the GPU and both backends run the *same* sampler, so a grid
  renders identically either way; `ftrace -checkgrid` is the deterministic self-test and
  `scenes/pattern_grid.ftsl` the worked example (one feature per wall strip).
  For data that never sat on a lattice there is the **ragged sibling**: a
  `scatter "name" { dim … power … data { … } }` block holds values at **arbitrary
  positions** in 1–4 dimensions (one interleaved `p0 … p_{n-1} value` run per sample),
  and `scatter:<name>(c0, …)` blends them by **Shepard inverse-distance weighting** —
  the interpolant for a handful of probe measurements, authored control points or
  samples along a path. Like `grid:`, the call's arity is the table's own `dim`. Every
  sample is reproduced *exactly* at its own position and with zero slope (the
  characteristic plateau), and `power` is the locality knob: low values blend broadly,
  high values approach a nearest-neighbour/Voronoi look. Self-test `ftrace -checkscatter`,
  worked example `scenes/pattern_scatter.ftsl`.
  Unlike `tex:`, a table sample needs no surface — only coordinates — so `grid:`/`scatter:`
  are legal in **scalar field formulas** too: an isosurface / CSG `function { expr }` leaf
  (`expr "grid:terrain(x, z) - y"` is a measured height field), a medium's `density`
  program (a measured volume without going through `vdb:`), a medium's `ior` program
  (`ior "1 + grid:n(x, y, z)"` — a measured refractive-index profile that bends rays, see
  GRIN media), and a `camera_curve` driver (`fov_from lens.fov(grid:zoom(progress))`). Everything
  downstream reads the same tables: the isosurface polygoniser, the sphere-trace Lipschitz
  bound, the medium's majorant scan and the GRIN marcher. Only a **load-time constant**
  site — evaluated before the tables are visible — remains a compile error. Worked example
  `scenes/grid_field.ftsl` (a 5×5 lattice as an isosurface height field, plus a 1-D
  profile as a medium's density).
  A table sample is finally legal **at a value site directly**, with no `pattern` wrapper
  to write: `reflect grid:ramp(u)`, `roughness scatter:probe(u,v)`. The slot takes the
  sample exactly as if you had written the one-line `pattern { expr "grid:ramp(u)" }` and
  pasted its name in, so every per-hit slot that accepts `pattern:<name>` accepts a table
  call too, and the coordinates are ordinary expressions — including a composed array
  literal, `reflect grid:ramp([0.2 0.8](u))`. The **scoped** spelling is the one that
  works: a bare `ramp(u)` at a value site already means "apply the material `ramp`, with
  `u` bound to its formal" (see material bundles), so only `grid:` / `scatter:` name a
  table unambiguously. The call is required — `reflect grid:ramp` says which table but
  not *where* to read it, and is a load error that shows you the `(u)` to add — and a
  **load-time constant** slot (`film_ior`, a fixed `ior`) still refuses a per-hit value,
  naming the slots that can take one.
- **Inline array literal** — a tiny table written *where it is used*, with no block, no
  name and no `pattern` wrapper: `roughness [0.05 0.4 0.05](u)`. The `[ … ]` is the data
  and **nesting is the shape** (axis 0 outermost, C order, as in a `grid`'s `data`), so a
  shape is never spelled and cannot disagree with the data; `[[0 0.5][0.5 1]](u,v)` is
  2-D. Commas take the value syntax's rule (0.475.1, groups 0.475.3): items side by side
  bind tighter, so between lone items a comma only separates (`[0.05, 0.4, 0.05](u)`),
  and between runs of items side by side it ends a row (`[0 0.5, 0.5 1](u,v)` is the 2-D
  one above, `[[0 1][1 0], [1 0][0 1]]` is 2 x 2 x 2). The trailing `(…)` is the
  **sample call** — one coordinate per nesting level, each
  a full pattern expression (`[0 1](0.5+0.5*sin(2*pi*3*u))` sweeps the ramp back and
  forth). A literal spans the **unit interval on every axis**, which is what makes `(u)` /
  `(u,v)` the natural coordinates. The call is required: an *unsaturated* array is a load
  error, as is a ragged one or a wrong coordinate count. Each literal desugars to an
  anonymous `grid` + `pattern`, so it works in **every slot that accepts `pattern:<name>`**
  and interpolates N-linearly exactly like a grid — including the `reflect` slot, where
  `reflect [0 1](u)` is a greyscale albedo ramp (see below). Worked example
  `scenes/pattern_array.ftsl`; reach for a named `grid`/`scatter` when the data is big,
  shared, or worth naming.
  A coordinate may also be **`a`**, the one input with no per-hit meaning of its own — that
  spends nothing and leaves the axis as a **formal** for whoever *uses* the material:
  `material "ramp" { reflect [0 1](a) }` is then bound at the use site by `ramp(a=u)`, at a
  property reference by `ramp.reflect(a=u)`, or positionally by `ramp.reflect(u)`, all three
  identical to `reflect [0 1](u)`. Multi-axis rebinds are simultaneous, so a 2-D literal
  transposes under `(u=v, v=u)`. A literal's *formals* are the driver names in its own tuple;
  it has no second, private namespace of axis names, so a `formal=driver` argument **inside**
  a literal's call (`[0 1](a=u)`) is a load error that names both spellings that work.
  Because a coordinate is a full expression, a literal may also be **composed** into
  another's call — `[0 1]([0.2 0.8](u))` reads the outer table at a coordinate the inner
  one produces, to any depth, on any single axis of a multi-axis call
  (`[[0 0.3][0.6 1]]([0.5 1](u), v)`), and as a term inside coordinate arithmetic. That is
  the general remapping idiom: an inner table becomes the transfer curve applied before the
  outer lookup. Pinned by `ftrace -checkarray`; per-tile scene `scenes/_array_formal.ftsl`.
- **Named generator** — `type <gen>` plus params (mirrors material syntax):

  | Generator | Parameters | Result |
  |---|---|---|
  | `axis`    | `axis <x\|y\|z>` `[scale]` `[offset]` | a coordinate ramp |
  | `radial`  | `[center <x y z>]` `[scale]` | distance from a point |
  | `bands`   | `axis <x\|y\|z>` `[freq]` `[phase]` | `0.5+0.5·sin(2π·freq·coord+phase)` stripes |
  | `checker` | `[size]` | 0/1 world-space checkerboard; a surface on a cell boundary (a floor at `y 0`) sits in one cell, on CPU and GPU alike (before 0.398.1 the GPU averaged it to grey) |
  | `noise`   | `[freq]` | deterministic value noise in [0,1] (CPU/GPU bit-identical) |
  | `field`   | `[scale]` | the raw implicit field value `f`, scaled |

Bind a pattern anywhere a scalar `texture:<name>` map is accepted, using
`pattern:<name>` instead: **roughness** (`dielectric`/`glossy`/preset/`layered` coat),
**film thickness** (`thinfilm`, preset), and a 2-child `mix` **`weight_map`**. The
`weight_map` case is the powerful one: because a `mix` blends whole materials, a pattern
weight makes the *material itself* — colour **and** BSDF type — vary from point to
point (checkerboard of red vs green diffuse, noise-selected metal vs glass, …). See
`scenes/procedural.ftsl`. *(GPU: patterns run on the device forward and backward
paths, including a roughness pattern on a `dielectric` (frosted glass). GPU BDPT
(mode `D`) now runs pattern-driven diffuse albedo / glossy reflect & roughness, thin-film
maps, mix `weight_map` masks, colored glass, and frosted (rough) glass on-device too
(per-hit point threaded through its MIS kernel).)*

A pattern that steps -- `floor`, `fract`, `%`, `step`, `sign` of a coordinate -- exactly
where a surface lies (a floor at `y 0` under `floor(4*y)`, a sphere of radius 0.5 under
`step(0.5, r)`, a checker floor on a cell wall) shows the value just outside the surface, on
every hit, from either side, on CPU and GPU, in renders and in the `-raster` preview alike:
a pattern reads a surface at a point a hair off it along the surface's own geometric normal
-- two millionths of the reach of the primitive it lies on (the distance from the origin of
that triangle's, sphere's or curve's farthest point -- through a `mesh_instance`, a bound on it;
for an isosurface, of the point itself),
and at least 2x10^-8 scene units. Sized so, it clears the float noise an exported mesh's
vertices carry, which grows with their size: a 100 m floor's is ~10^-6.
"Outside" is the side that normal faces: away from a sphere's, isosurface's or curve's
interior, and for a mesh, quad or triangle the side its vertex normals face (or, without
them, its winding's: a `quad`'s `u` x `v`). So a floor at `y 0` facing up reads
`floor(4*y)` = 0 from above and from below, and one facing down reads -1 -- which a `quad`
with `u` along x and `v` along z does; swap them, or `rotate`, to show the cells above. A
checker floor lying on a cell wall shows that side's phase (from 0.398.1 to 0.399.7 the
built-in checker's walls were shifted to show the cell above). A surface within that hair of a step -- an
exported floor whose heights are float noise either side of 0, a sphere hit at a radius
rounded either side of 0.5 -- reads it the same way. (Since 0.399.7; before, hit points
rounded to either side of the step from ray to ray, and such a surface came out grey or split
along a seam. 0.399.7 read the side the ray came from; since 0.399.8 the side is the
surface's, so light crossing a transmissive surface reads the pattern at the same point either
way -- and since 0.400.0 so do the normal (`nx`, `ny`, `nz`), curvature (`curv`) and `cavity`
it sees there, which on an opaque surface face the viewer.) A pattern varying along the normal
moves by up to that hair: 2 um on a primitive reaching
a metre from the origin, 0.1 mm on a 100 m floor, 2 mm at a kilometre.

**Pattern-driven reflectance.** The `reflect` slot takes a pattern as well, and a scalar in
a *spectral* slot is a per-hit **multiplier** on whatever the slot otherwise holds. Two
spellings, one mechanism: `reflect pattern:<name>` (or `reflect [0 1](u)`) leaves the
pattern alone in the slot, so the base spectrum is a flat 1.0 and the albedo is the
pattern's own value — a **greyscale reflectance**; `reflect_map pattern:<name>` written
beside a spectrum or a `reflect texture:<name>` **modulates that** instead (beside a
`reflect pattern:`, the two multiply, each clamped to [0,1] first, since 0.450.10). So colour always
comes from the spectrum or texture and variation from the pattern — a scalar can't invent a
hue — and the multiplier is clamped to [0,1] so a formula can't manufacture energy. Works
on `diffuse`, `translucent`, `mirror`, `halfmirror`, `glossy` and `grating`; on the families
that read their reflect spectrum directly (`fluorescent`, `thinfilm`, `dielectric`) the
loader **rejects** it rather than ignore it silently. Same code path on CPU and GPU. Worked
example `scenes/reflect_pattern.ftsl`.

**Pattern-driven transmittance.** The same two spellings on the `transmit` slot —
`transmit pattern:<name>` / `transmit [0 1](u)` alone in the slot, or `transmit_map
pattern:<name>` modulating an authored spectrum. That varies a `translucent` surface's
back-hemisphere albedo across its face (still energy-guarded so reflect + transmit ≤ 1), or
a `filter`'s per-wavelength gel transmittance — a colored gel whose density is painted by a
formula. Those two families are the only ones that read the slot at all, so a transmit
pattern anywhere else is a load error, same policy as `reflect`. Worked example
`scenes/transmit_pattern.ftsl`.

**Pattern-driven emission.** The same two spellings again, on the `emit` slot —
`emit pattern:<name>` alone (the pattern *is* the greyscale emission profile) or
`emit_map pattern:<name>` beside a spectrum (the lamp keeps its colour, the pattern meters
its brightness). A `light` block spells its emission slot `spd`, so there the pair reads
`spd pattern:<name>` / `spd_map pattern:<name>`. Paint a stained-glass window, a filament's
hot spot, an LED matrix or a gobo straight onto a lamp's surface.

Emission is stricter than the other two slots for a reason: the profile is read from **both
sides of transport** — once when a camera path lands on the emitter, once at the point NEE
or a light subpath samples on it — and MIS combines the two, so if the two readings ever
disagreed the render would be **biased**, not merely noisy. It is therefore only allowed on
the two emitter shapes whose sampled (u,v) provably equals the (u,v) a hit interpolates: a
rectangular **area** light and a **mesh** emitter. A sphere / cylinder / spot / env light is
refused at load. Two more consequences worth knowing: `power`/`lumens` normalise the
*unpatterned* spectrum (the pattern is a pure post-multiplier on radiance — which is exactly
what leaves every pdf untouched — so a profile averaging 0.5 emits about half the requested
flux), and since **0.82.0** the **GPU megakernel** implements *both* of those readings —
forward `A`/`B`/`C`, backward `R` (spectral, hero, and the fast RGB path), the photon-map
deposit and gather, BDPT `D` and VCM `U` — so a patterned lamp renders on-device in every
supported mode instead of falling back to the CPU. Worked example
`scenes/emit_pattern.ftsl`.

**UV on native primitives.** The `u v` pattern variables aren't limited to meshes.
A native `sphere {}` carries built-in equirectangular (lat/long) UVs, a `quad {}`
maps its `u`/`v` edges to (0,0)→(1,1), and an `isosurface` can request a procedural
wrap with `uv planar|spherical|cylindrical [axis=x|y|z]` — the **same projection used
for un-`vt`'d meshes**, referenced to the surface's world bounds. So a checker or
stripe authored in `(u,v)` space wraps *around* the object (a globe, tiles converging
at the poles, a grid on box faces) instead of slicing through world space. See
`scenes/uv_native.ftsl`.

**Curvature-driven, non-stationary patterns.** Every noise above is **stationary**: it
is a function of position, so its statistics are the same everywhere and translating an
object slides the pattern off it — the texture describes the *space*, not the shape in
it. Real surface ageing is the opposite. Paint wears where the form is **convex** and
something rubbed it; grime settles where the form is **concave** and nothing washes it
out. That is a property of the geometry, so no amount of position-driven noise can
express it. The `curv` variable closes the gap: it is the **mean curvature**
H = (k₁+k₂)/2 at the shading point, in 1/length units, so multiplying any noise by a
curvature mask makes it *non-stationary* — it follows the shape, and keeps following it
when the object moves.

`curv` is **signed toward the side being shaded**: convex is positive, concave negative,
flat 0. Every intersector negates it when it flips the normal to face the ray, so the
same sphere reads `+1/R` from outside and `−1/R` from within. On a surface light can
**cross** (a dielectric, half mirror, filter, translucent, a thin film or multilayer that
light enters -- not one on an absorbing substrate or with an absorbing layer throughout the
band -- or a mix or layered stack with one), `curv`, `nx ny nz` and
`cavity` are instead the surface's own
outside's, whichever way the ray came, so light crossing it either way sees the same pattern
-- every pattern on that surface, a mix's opaque part's included (since 0.400.0; FTSL.md
§6.1 has the rule). What each geometry reports:

| Geometry | `curv` |
|---|---|
| `sphere` | ±1/radius, analytic |
| `curve` / fiber | 1/(2·radius) at the hit's interpolated radius (fibers are thin, so this is a **large** number — which is exactly what lets a pattern tell fiber from body) |
| mesh **with** `vn` | per-face, from the interpolated shading-normal field |
| mesh **without** `vn` | `0` — a flat-shaded mesh has no normal field to differentiate, so it honestly reads zero rather than guessing |
| `quad` / flat facet | `0` |
| `isosurface` | from the field's Hessian at the hit (13 more field evaluations, paid only where the material reads `curv`); `0` on a container cap |

Two things to get right. First, **the mesh must carry vertex normals** — generate one
with `tools/make_mesh.py --smooth`, or the whole material collapses to a flat colour.
(The loader warns about exactly this: if every primitive using a curv-reading material
reports 0, it says so by name at load rather than letting you render a flat image and
wonder why.) Second, **curvature is 1/length, so an instance's scale changes it**: `scale 0.5` doubles
what the shader sees. Thresholds cut against the authored mesh will be wrong once it is
placed, which is the easiest way to end up with a flat-looking result — measure the
actual range rather than guessing.

```
# crevice grime: a noise field gated by the LEAST convex part of the form
pattern "grime" { expr "smoothstep(-5.0, -1.0, -curv) * (0.35 + 0.65*noise(11*x,11*y,11*z))" }
# edge wear: the mirror image, gated by the MOST convex band
pattern "wear"  { expr "smoothstep(5.8, 6.9, curv) * step(0.5, noise(16*x,16*y,16*z))" }
```

`smoothstep` requires `lo < hi`, so a mask that should *increase* as curvature falls is
written by negating the field (`-curv`) rather than by swapping the edges. Feeding either
mask to a `mix` `weight_map` gives the usual dirt / edge-wear pass, driven by actual
differential geometry instead of a painted or baked mask. Note that a dirt mask usually
wants "least convex", not strictly "negative" — grime collects wherever the form turns
away and nothing wipes it. Same values on CPU and GPU, including through the instance
rescale, and in the raster preview (`-explore`), which reads it per pixel from the
tessellation's vertex normals. Deterministic self-test `ftrace -checkcurv`, worked example
`scenes/pattern_curvature.ftsl`.

**Enclosure-driven patterns — `cavity`.** `curv` makes a pattern follow the shape of
the surface it sits on. `cavity` answers the question `curv` structurally cannot: how
**enclosed** is this point? It fires a short hemispherical probe of radius
`cavity_radius` and returns the blocked fraction, in `[0,1]` — `0` on an open plane,
`~0.5` in a right-angled interior corner, `→1` down a crevice. It works on every
primitive, isosurfaces included.

The two are complements:

| | `curv` | `cavity` |
|---|---|---|
| Corner between two **flat** faces | `0` on both — they really are flat | `~0.5`, the dirtiest place in the room |
| Contact between two **separate** objects | invisible; curvature is a property of one surface | a ring on **both** bodies — the probe hits whatever is there |
| A lone sphere in an empty room | `1/R` everywhere | `0` everywhere — nothing to be enclosed by |
| `isosurface` | `0` (not yet derived) | works normally |

So edge wear still wants `curv`, and contact grime wants `cavity`.

```
# grime that collects wherever the form encloses, and only as much as the noise says
pattern "crevice" { expr "smoothstep(0.06, 0.45, cavity) * noise(19*x, 19*y, 19*z)" }
```

Controlled by two `scene`-block keys. **`cavity_radius <len>`** is how far the probe
reaches, and it *is* the look: enclosure has no intrinsic scale, so the same corner is
"deeply enclosed" at a 1 cm probe and "wide open" at 1 m. Left unset it derives 2% of
the scene's AABB diagonal and prints a line saying so — a starting point, not an
answer. **`cavity_samples <n>`** (default 16) is the ray count.

The direction set is a **fixed** cosine-weighted Fibonacci spiral rather than a random
draw, and that is a design decision, not an optimisation: a pattern input is read many
times per pixel by different tracers, and every read must agree or the material itself
becomes a variance source that no amount of sampling averages away cleanly.
Deterministic makes `cavity` a true function of position — noise-free, identical on CPU
and GPU, stable frame to frame in an animation. The price is **banding** into at most
`cavity_samples + 1` levels, which is why the idiom above multiplies by noise (and why
a `smoothstep`, which quantises anyway, hides it too).

`cavity` is the only pattern input that spends **rays**, so it is gated twice: a scene
that never writes it fires none at all, and within a scene that does, only materials
whose own programs read it are charged (a `mix` inherits the flag from its layers). An
**emission** pattern may not read `cavity` or `curv` — an emitter's sampled point
carries neither, so the emitted profile would disagree with the one emission-on-hit
reads and MIS would bias the image; the loader rejects it with an explanation.

Deterministic self-test `ftrace -checkcavity`, worked example
`scenes/pattern_cavity.ftsl`.

**Distance-driven patterns — `sdf`.** `curv` reads the surface a point is *on* and
`cavity` reads how enclosed it is; neither can answer *"how far is this point from
**that** object?"* — the question behind moss creeping up from the ground, frost
thickening away from a heat source, or wear radiating out from a contact. An `sdf`
element bakes the **signed distance to one named mesh** onto a 3-D lattice and publishes
it under the ordinary `grid:` namespace:

```
mesh "ring" { file "scenes/torus.obj"  material steel  scale 0.75  translate 1 0.22 0.8 }
sdf  "halo" { object "ring"  res 128  pad 0.65 }     # res 8..512 (96); pad ⇒ ¼ longest axis

pattern "bloom" { expr "1 - smoothstep(0.12, 0.30, grid:halo(x, y, z))" }
```

Negative inside, positive outside, in world units. Because it *is* a grid it needs no new
syntax and works at every site a grid already works — a `pattern`, a material slot, an
`isosurface` leaf, and a **medium `density`/`ior` program**, which is the case the other
two cannot reach at all: a volume has no normal, no UV and no hit point to hang a surface
property off, so a spatial field is the only kind of input it can take.

`pad` is the range of the effect: outside the lattice the sampler clamps, so a
distance-keyed mask stops varying there. The default suits a band hugging the object;
reaching across a room means saying so. `res` buys spatial resolution, not accuracy —
distances are measured exactly (an exact point-triangle narrow band, then Bridson
closest-triangle sweeps), and the sign comes from the same generalized-winding
voxelization a `medium`'s `bounds { object … }` uses, so a model made of several
overlapping closed bodies reads as their **union** instead of hollowing out.

Because the bake needs the geometry, an `sdf` cannot be read by anything evaluated
*during* the load — a procedural `texture { rgb "…" }`, a `camera_curve` driver. The
loader refuses those rather than returning 0, which in a distance field would mean
"exactly on the surface".

| | `curv` | `cavity` | `sdf` |
|---|---|---|---|
| Kind | local (2nd derivative) | non-local, short probe | non-local, unbounded |
| About | the surface you are on | *everything* nearby | **one named object** |
| A ring hovering clear of a floor | `0` — the floor is flat | `~0` — nothing touches | the halo you wanted |
| Readable from a `medium` | no | no | **yes** |
| Cost | free | rays, gated per material | one load-time bake |

Deterministic self-test `ftrace -checksdf` (it bakes axis-aligned boxes, which carry no
tessellation error and whose signed distance is closed-form, and checks every lattice
sample against it exactly), worked example `scenes/pattern_sdf.ftsl`. Full syntax in
FTSL.md §6.

### Putting them together — non-stationary noise

**The problem all three solve.** Every noise primitive in the language — `noise`,
`dturb*`, `worley*` — is **stationary**: its statistics are the same everywhere. Turn
one loose on a room and every square metre gets the same grain, the same contrast, the
same feature size. Real surfaces are not like that. Wear is coarse where a hand grips
and fine where nothing touches it; frost is chunky near the cold and powdery away from
it. What changes across the object is not *how much* noise there is but *what kind*.

Nothing in the noise functions offers that, and nothing needs to: **every argument of a
noise call is an ordinary expression**, so a scene-aware field can drive it. `curv`,
`cavity` and `grid:<sdf>(x, y, z)` are those fields.

**Gate versus field — the division of labour.** The two jobs are different, and the
whole idiom is keeping them apart:

* a **gate** says *where* the effect may appear at all. `curv` and `cavity` are gates:
  cheap, about the surface's own situation, and naturally read through a `smoothstep`
  into `[0,1]`.
* a **field** says *what kind* of noise appears there. An `sdf` is the natural one — it
  is smooth, unbounded, and about a **named** object, so "coarse near the bead" is
  something you can actually write.

Multiplying a mask over noise is the *weakest* thing you can do with a field, because it
only changes **visibility** — the noise underneath is identical everywhere and the eye
reads it as a stencil. What sells non-stationarity is a change of *statistics* on a
surface that is fully covered.

| Modulate | How | Reads as |
|---|---|---|
| Amplitude | `t * noise(k*p)` | a stencil — weakest |
| Grain | `mix(noise(3*p), noise(16*p), t)` | coarse ⇄ fine |
| Detail | `noise(k*p) + t*0.30*(noise(4*k*p) - 0.5)` | plain ⇄ busy |
| Character | `noise(k*p + t*A*dturb*(…))` | regular ⇄ churned |
| Cell shape | `worley1(…, t)` with `t` a **step** | round ⇄ diamond ⇄ square |

**Trap 1 — do not vary frequency by scaling the coordinate.** The obvious way to make
noise finer in one place is `noise(k(p) * p)` with `k` driven by a field. It does not
work. The local frequency of that expression is the derivative of its argument,

```
d/dp [ k(p)·p ] = k(p) + p · dk/dp
```

so the pattern's actual frequency is **not** the `k` you asked for; it depends on how far
`p` happens to be from the *origin* (move the object and the texture changes); and
because the extra term points along `∇k`, the noise is **sheared into streaks** in the
direction the field varies. Crossfade two **fixed** frequencies instead —
`mix(noise(3*p), noise(16*p), t)`. Both operands are stationary and correct, and only the
blend moves.

**Making the crossfade actually read.** Two things sink it even when the maths is right.

First, a blend of two *independent* noises has **less contrast than either of them** — the
variance of `(a+b)/2` is half the variance of `a` — so the half-way band arrives as a flat
grey smear between two textures you can no longer see. Put the contrast stretch **after**
the blend rather than on each band before it: `smoothstep(0.38, 0.62, mix(a, b, t))`
re-normalises whatever the blend hands it, so the midpoint reads as an intermediate grain
at full strength.

Second, **match the ramp to the distances that actually occur** on the surface, and keep
it short enough that both ends own real area. Measure them, don't guess: in the worked
scene the bead hovers 0.30 m above the floor, so no floor point is nearer than 0.21 m and
the far corners of the room are only ~0.9 m away — the whole floor lives inside a single
2:1 span of distance. A `smoothstep(0.35, 0.85, …)` ramp therefore left almost the entire
visible floor between `t = 0.9` and `t = 1.0`: only the fine band was ever on screen, and
the render looked perfectly stationary even though the expression was correct.
`smoothstep(0.26, 0.58, …)` gives pure fine grain inside a 0.18 m circle under the bead,
pure coarse swell outside a 0.60 m one, and the crossfade in the annulus between.

**Trap 2 — do not vary `octaves`.** `dturb*`'s octave count is truncated to an integer
(`int oct = (int)octaves`), so a field-driven count does not fade an octave in: it
**pops** on the contour where the field crosses each whole number, leaving a visible
seam. Fade the extra octave's **amplitude** instead, centred on zero so it adds detail
without shifting the mean:

```
noise(16*x, 16*y, 16*z) + t * 0.30 * (noise(48*x, 48*y, 48*z) - 0.5)
```

The same applies to Worley's `metric`, which is rounded to `0..2`: drive it with a
**step**, never a ramp — a half-way value is not a half-way metric, it is one of the two
whole ones.

**Trap 3 — repeating the field is free, so repeat it.** The expression language has no
local variables (no `let`), and a pattern cannot reference another pattern, so a field
that gates one term and steers another has to be written out in full at every site. That
looks expensive and is not: the loader runs a common-subexpression pass over every
`pattern` program and every medium `density`/`ior` program, collapsing the repeats to one
evaluation — and, for an `sdf`, **one lattice fetch** per shading point. Set
`FTRACE_CSE_DEBUG=1` to watch it happen; on the worked example below it reports

```
[cse] pattern 2: 126 -> 71 nodes, 6 -> 1 table sample(s)
```

**Worked example: `scenes/pattern_nonstationary.ftsl`.** One `sdf` around a glowing bead
drives three surfaces, each giving the same field a different job:

```
sdf "bead" { object "bead"  res 128  pad 1.0 }

# FLOOR — no gate at all: a pure grain crossfade over the whole surface, plus a
# faded third octave. Nothing is hidden; only the statistics change.
pattern "grain" {
    expr "0.10 + 0.80 * (smoothstep(0.38, 0.62,
                             mix(noise( 4.0*x,  4.0*y,  4.0*z),
                                 noise(22.0*x, 22.0*y, 22.0*z),
                                 1 - smoothstep(0.26, 0.58, grid:bead(x, y, z))))
                         + (1 - smoothstep(0.26, 0.58, grid:bead(x, y, z)))
                           * 0.30 * (noise(60*x, 60*y, 60*z) - 0.5))"
}

# PLINTH — `cavity` gates WHERE crust may form; the field sets its grain.
pattern "crust" {
    expr "smoothstep(0.04, 0.34, cavity) *
          (0.25 + 0.75 * smoothstep(0.38, 0.62,
                             mix(noise( 4.5*x,  4.5*y,  4.5*z),
                                 noise(30.0*x, 30.0*y, 30.0*z),
                                 1 - smoothstep(0.26, 0.58, grid:bead(x, y, z)))))"
}
```

The third pattern (`wear`, on a ring) is gated by `curv` and spends the field on a
**domain warp** — nearness *squared*, so the warp stays near zero until the bead is close
and then rises fast — turning a regular pattern into a churned one without changing its
amplitude at all.

## Participating media / fog

`medium { sigma_t <v> albedo <v> g <v> rayleigh <bool> }`, or from the CLI with
`-fog <sigma_t> -fogalbedo <a> -fogg <g> [-fograyleigh]`. Henyey–Greenstein phase
function by default; Rayleigh optional.

**Rainbow (water-droplet) phase.** Add `phase rainbow { .. }` to a medium and its fog
scatters through a physically-tabulated Airy water-droplet phase instead of the smooth
HG lobe, so rain/mist actually shows a **primary bow (~42°) + secondary bow (~51°)**,
wavelength dispersion (red-outer/violet-inner on the primary, reversed on the
secondary), **Alexander's dark band**, and **supernumerary arcs**. Features are on by
default; block knobs (`droplet_um`, `dispersion`, `rain_mm_h`, `secondary`, `strength`,
`forward_g`, `secondary_ratio`) tune or disable them — small drops broaden toward a
white **fogbow**. **`dispersion` (0.199.0)** averages the Airy profile over a real
**gamma droplet-size distribution** (default `0.577` = Marshall-Palmer rain, `0` =
monodisperse): the bow *angle* is size-independent but the Airy fold scale goes as
`a^(2/3)`, so a size spread smears the supernumerary train into its envelope while leaving
the bow itself exactly in place — which is why a shower shows one clean bow. It replaces
the deprecated `supernumerary off` clamp, which held the Airy *peak* across the whole bow
interior and rendered a bright disc rather than an arc (measured 3.8×–14.9× too bright;
arc/interior contrast 1.01× against the correct 6.40×). `rain_mm_h <R>` sets `droplet_um`
*and* `dispersion` together from a rain rate instead, via Marshall-Palmer's
`Λ = 4.1·R^(−0.21)` mm⁻¹ (so `rain_mm_h 1` ≈ 366 µm, `25` ≈ 723 µm).
Point the camera at the antisolar point with a distant sun behind it
and keep the fog thin (single-scatter regime). Evaluated on **both CPU and GPU** across
forward A/B/C, backward R, and BDPT D — the λ×µ Airy phase table + per-λ CDF is uploaded
per-medium and importance-sampled on the device (no CPU fallback). See FTSL.md §12.

**Multiple, overlapping media.** Author as many `medium` blocks as you like — they
coexist as independent regions (e.g. two differently-tinted fog orbs plus a faint
global haze). The forward tracer superposes them physically: extinction adds (total
transmittance is the *product* of the per-medium transmittances) and each scatter is
drawn from the *earliest* of the media's independent free-flights. A single-`medium`
scene is bit-identical to before.

**A medium with no `bounds` under the sun or a sky** is lit differently by the forward modes.
Mode `R` lights the haze along every camera ray out to the horizon (the sun's light dimmed only
by the haze inside the scene's bounds), and so do modes `D` and `J` under a sun (they refuse a
sky). Forward emission sends the sun's and the sky's light in through a disc the size of the
scene, so the modes whose haze comes from forward photons -- `A`, `B` and `C`, `P` (its forward
film), `V` (which compares that film with mode `R`'s) and `M` (its beams under `-beams`, and with
or without them the photons that light its surfaces) -- light only the haze near the scene: haze
toward the horizon renders dark, and surfaces lose the light it would scatter onto them. On a
sunlit test haze, mode `B`'s haze reads 0.15 of mode `R`'s and its floor 0.9. Those modes say so
in a warning on stderr, once per scene file, when they render (since 0.434.15; `P`, `V` and `M`
since 0.434.16-18). To make every mode agree, give the medium `bounds`.

**Bounded, heterogeneous fog (blobs).** The medium isn't limited to a single global
haze. Add `bounds { min <x y z> max <x y z> }` to confine it to an axis-aligned box —
or `bounds { center <x y z> radius <r> }` to confine it to a **sphere** region, i.e.
simple *per-object* fog like **the whole inside of a glass sphere** (author the same
center/radius as the sphere). Or shape the fog to a **named object** with
`bounds { object "<name>" }`: a named `sphere` gives its exact analytic bound, a named
`isosurface` fills the field's interior (the fog takes the metaball/SDF silhouette
exactly, carved per-point during tracking), and a named `mesh` gives **true containment**
of the imported triangle mesh — the mesh is solid-voxelized at load into an occupancy
lattice and the fog fills its actual interior, so `mesh { file "cloud1.glb" }` shapes the
fog like a cloud rather than filling a box around it. `voxels <n>` (default 160) sets the
bake resolution on the longest axis; the fill uses generalized winding rather than parity,
so a model made of several closed bodies (or with self-intersecting shells) comes out as
their union instead of hollowing where they overlap, and 1.85 M triangles bake in about a
second. The lattice is the same dense volume format an imported `.nvdb` uses, so mesh
bounds run on the **GPU** too. Because that bake is binary and the sampler's trilinear
filter only ramps across one voxel, a mesh bound has a **hard edge** by default — right for
a body or a bottle, wrong for a cloud. `feather <metres>` fixes that: it replaces the 0/1
occupancy with a smoothstep of the **exact Euclidean distance** to the outside (Felzenszwalb
& Huttenlocher's separable transform, three linear-time sweeps — isotropic, no axis-aligned
banding), so density rises from zero at the surface to full that far in and the silhouette
becomes a falloff *zone* the way real cloud edges are. The ramp starts on the silhouette's own
voxels, so no fog reaches past the mesh, and a feather under one voxel has no ramp to resolve:
the edge stays hard, and the loader says so. A body thinner than about twice the feather never
reaches full density, and one a voxel or two thick keeps none: the loader warns when a feather
leaves a mesh bound under half its density. (Before 0.434.17 the density stepped at the ramp's
midpoint instead, so `feather` only moved a hard edge inward.) Pair it with
`mesh { … shape_only yes }`, which loads a mesh purely as a shape and strips its triangles
from the scene once the bound is baked, so the shell defining the fog isn't also drawn
around it. An *open* fog sphere is directly viewable in every mode.
Fog (and any diffuse surface) seen through a **glass sphere** *is* imaged directly by the
pinhole splat `B`, via the **analytic specular connection**: for each glowing haze in-scatter
(or Lambertian surface) vertex the renderer solves the refracted eye ray that reaches the
camera through the sphere in closed form (a planar reduction to a 1-D root solve, with a
ray-differential Jacobian for the splat weight), so a lantern glowing inside a fogged glass
orb — and the fly-through *through* that orb — renders correctly rather than black. The
solve evaluates the ior at the photon's own wavelength, so the refraction is dispersive for
free. It runs on both CPU and GPU. This currently covers **glass spheres in mode `B`** (both
surface and volume vertices); the finite-lens splat `A`, photon-catch `C`, and non-spherical
dielectric shells are not yet covered by the analytic path — for those, seeing the fog
through the curved glass is a refracted (specular↔volume) path that the straight camera
connection can't bend, so that direct view renders black (the fog still correctly **lights
the surrounding room** indirectly). **BDPT `D` images fog-through-glass for any shape**: its
camera subpath refracts through the shell (specular vertices) to a volume in-scatter vertex,
then MIS-connects bidirectionally to the light. Photon-catch `C` traces the same path but
far more slowly (the fog-scattered photon must refract out and hit the pupil).
Add `density "<expr>"` (or `density pattern:<name>`) —
a scalar field over world `x y z` (the same infix expression language as isosurface
`function` fields) that scales `sigma_t` per point — for **fog blobs with soft, formula-defined
boundaries**: e.g. a smooth radial falloff `pow(saturate(1 - dist/R), 2)` renders a
glowing sphere of haze whose edge fades gradually instead of a hard surface. Sampling is
unbiased **delta (Woodcock) tracking** for scattering and **ratio tracking** for shadow
transmittance — exact, no voxelization. A majorant `density_max` is auto-estimated over
`bounds` (or set explicitly). A `density` field with **no `bounds`** is tracked exactly within a
sphere about the scene's centre that holds everything in the scene -- eight times its radius at
least, every camera the scene has, and every point, spot or collimated light -- so the fog between
any two things in the scene
is exact. Outside that sphere the field is crossed coarsely: one sample of it on each stretch a ray
spends in one of a series of shells about the centre, each twice as far out as the last, out to about
seventeen million times the sphere's radius (since 0.451.11; a field that thins to nothing along a ray
escaping to the sky, a ground fog, has no end a tracker could reach). So a field with a floor hides the sky behind it, as a haze does, and one that thins out --
even exponentially, `exp(-y/20)` -- leaves the sky as clear as its own optical depth says. A
homogeneous haze with no bounds stays infinite, analytically. Heterogeneous/bounded fog is honored by the **forward**
modes (A/B/C) on **both the CPU and the GPU** (the device runs the identical density VM +
delta/ratio tracking). **BDPT `D`** renders media of **every kind** — global haze,
multiple superposed media, box/sphere/object-**bounded** fog, and **heterogeneous
`density`-field blobs** — unbiased on both the CPU and the GPU: subpath medium vertices are
placed by delta tracking (analog throughput) and connection edges weighted by ratio-tracking
transmittance, exactly as the forward tracer samples them. (The MIS weights omit the
heterogeneous distance-pdf / transmittance — a variance-only simplification per PBRT-v3;
the balance heuristic is a partition of unity so the estimator stays unbiased regardless.)
**Every other transport layer sees the same media too, since 0.254.0** — the backward reference
(`R`/`W`/`V`), the `P` composite's camera-side layer and mode `M`'s `-pmfg` final gather all
superpose the full `medium` list, each region with its own `bounds`, `density` field and phase
function, on both devices. (Before 0.254.0 the CPU backward tracer collapsed them to the *first*
authored medium treated as an unbounded homogeneous haze, and warned when it did.) See
`FTSL.md` §12.1.

**Imported volumes (`.nvdb` / `.vdb`).** Instead of a formula, point the density field at a
real sparse volume: `density vdb:<path>` imports either a NanoVDB **FloatGrid** (`.nvdb`, the
compact GPU-friendly form) **or a native OpenVDB `.vdb`** directly — the loader dispatches on
the file magic. The native `.vdb` path is a **self-contained reader** (no OpenVDB/NanoVDB
dependency): it parses the file container, tree topology (`float 5_4_3`) and
BLOSC+ACTIVE_MASK+HalfFloat leaf buffers by hand, decoding blosc's **LZ4** codec with a
vendored single-file LZ4. (Other blosc codecs — BloscLZ/Zlib/Zstd — and ZIP are reported with
a clear "re-export with LZ4" message; validated bit-for-bit against python-blosc on the
official OpenVDB smoke/sphere/cube samples.) On load the grid is **baked into a dense lattice**
(stored as **fp16 half-floats** to halve host RAM and GPU VRAM — density fields tolerate half
precision's ~0.05% error easily) plus a world→index affine,
so the *identical* trilinear sampler runs on the CPU and the GPU and any affine map
(translation/scale/rotation) is honored. On the **GPU the lattice is uploaded as a native
sparse brick grid** (8³ bricks; only bricks with a nonzero voxel reach the device, plus a small
int32 brick-index), so **VRAM scales with occupied volume, not the bounding box** — a mostly-empty
plume can drop to a fraction of the dense footprint (a startup line reports the ratio). The sparse
sampler is bit-for-bit identical to the dense one. The grid's
world AABB auto-seeds the medium bound and its peak value the delta-tracking majorant — so
`medium { sigma_t 40  albedo 0.9  density vdb:cloud.nvdb }` is all it takes to light an
imported cloud. Values are treated as a dimensionless density multiplier on `sigma_t`, so
you still dial the optical thickness with `sigma_t`. Only **float** grids are supported; the
host bake is **dense** (host RAM ~ the grid's index-space bounding box, bounded by a safety cap)
while the **GPU sampler is natively sparse** (bricked, see above). Works in the forward modes
(A/B/C) and BDPT `D` on CPU and GPU, exactly like a
`density` formula. Generate a test asset with `scraps/make_nvdb.cpp`.

**Gradient-index (GRIN) media — bending light.** Give a
medium an `ior "<expr over x y z r>"` field (or `ior pattern:<name>`) and it becomes a
**gradient-index region**: rays that enter its `bounds{}` no longer travel straight — they
**bend continuously**, integrating the Eikonal ray equation `d/ds(n·dr/ds)=∇n` with a
small symplectic march step (`ior_step <v>`, default 1/64 of the smallest bound extent).
This makes mirages, hot-air shimmer, and **gradient lenses that focus/warp with no glass
surface at all**. E.g. `medium { bounds { center 0 0 2 radius 0.9 } ior "1.6 - 0.6*(sqrt(x*x+y*y+(z-2)*(z-2))/0.9)" }`
is a radial index ball (n=1.6 core → 1.0 rim) that visibly lenses a checkerboard behind it
(`scenes/grin_lens.ftsl`). GRIN bending runs on the **forward light tracer (modes `A`/`B`/`C`),
the backward reference (mode `R`) and the photon-map modes (`M`/`S`), on both CPU and GPU** —
all share one symplectic
marcher (the GPU carries its running Eikonal state in double to match the CPU; a small
bent-region float-vs-double residual on the GPU is noted in `known-issues.md`). **GRIN is not
a backend question** — `-device gpu` is correct for a GRIN scene and is what you want. It is a
question of which *mode*:

| mode | GRIN |
|---|---|
| `C` (forward, aperture catch), `R` (backward reference) | **full** — photons and camera rays both bend, CPU and GPU alike; but in `R` the light a region bends reaches a surface only along a walk that marches the region and then meets the light, which no walk does for a **point, spot or collimated** light (a sun is a finite disc, which one can: noisily), and in `W`, whose walk ends at its first diffuse vertex, for **any** light: what a region bends from such a light renders black there, as a caustic through glass does, and ftrace says so (`[grin] note`). `B`, `M` and `S` render it |
| `A` / `B` (forward, splatting) | the light **bends in full**, but a camera connection is a straight segment, and a straight segment across a bending region is no path: a GRIN region **seen directly renders black**, as glass seen directly does in `B` (before 0.449.0 the connection ran straight through it, so the lens was drawn as if it were not there). What lies outside the region is lit correctly, the light the region bends included |
| `M` (photon map), `S` (SPPM) | **full** since 0.198.0 — the deposit bends the photons and the gather now bends the camera ray, including the final-gather rays and (for `M` with `-beams`) the volume estimator, which is fed the curve one Eikonal step at a time. Before 0.198.0 only the deposit marched, so a gradient lens rendered **dead flat** and nothing warned |
| `D` (BDPT) | **refused** — its connection geometry, area-measure pdf conversion and MIS weights all assume straight segments, so a GRIN region would bias the estimator; `-on-unsupported error\|fallback\|strip` picks the policy |

**No straight connection crosses a GRIN region** (0.449.0). Light sampling's shadow rays and the
forward modes' camera legs are straight, so one that would cross a region whose index varies counts
as blocked, exactly as one through glass does; the light the region bends arrives along the walks
that march it, at full weight. A constant `ior` bends nothing and blocks nothing -- one number,
an expression of numbers (`"4/3"`, since 0.480.0; before, it counted as varying and blocked the
connections through it, the same image with more noise), or one of the frame's time `t` alone. And along a march
a camera path carries **radiance over n²**: a walk that ends inside a region, or crosses one whose
index differs where it leaves from where it enters, takes `(n_in / n_out)²` -- a region's boundary
refracts nothing (a ray crosses it straight), so that is the whole of it.

**Participating media inside a GRIN region are integrated along the curve** (0.198.0). The
marcher hands each straight sub-segment of the bent path back to the tracer, which samples its
free flight / transmittance on it exactly as it would on any straight segment — the
decomposition is exact, because a spatial Poisson process is Markov in arc length. Before
0.198.0 the marched span was invisible to the media code (each tracer sampled only the short
straight remainder *after* the march), so **a medium that both scatters and carries `ior` lost
essentially all of its scattering** — in every mode, on both backends. Measured on a pair of
scenes differing by a single *constant* `ior "1.0"` (zero gradient: it bends nothing, it only
routes the medium through the marcher), the haze came out 22 % dark through its own centre
against a 2.2 % noise floor and visually vanished.

That pair is checked in, and is the reference-free way to test this yourself — a constant index
must render *identically* to no `ior` at all:

```
ftrace -in scenes/_grin_constior_a.ftsl -mode R -spp 2000 -o png/ci_a.png -hdr   # no ior
ftrace -in scenes/_grin_constior_b.ftsl -mode R -spp 2000 -o png/ci_b.png -hdr   # ior "1.0"
python tools/pfmcmp.py png/ci_a.pfm png/ci_b.pfm
```

At 0.198.0 that reports **energy bias +0.00 %, rel-RMS 1.86 % @8×8** — noise, against a 2.24 %
per-render floor. (Use `-device gpu`, the default. Mode `R` on the **CPU** can't judge this
scene: its backward tracer collapses all media to one global homogeneous haze and ignores
`bounds{}` — a long-standing limitation it warns about at startup.)

So reach for `A`/`B`/`C`, `R` or `M`/`S` when the point of the scene is the bending.

**Authoring media procedurally (loom).** The [loom toolkit](tools/loom/README.md) emits
these `medium {}` blocks from a `loom.Volume(...)`: `sigma_t` / `albedo` / `g` are
animatable `Signal`s, and a `density` is any loom `SpatialExpr` field (the same
`X Y Z T` DSL that drives its isosurfaces), so an animated procedural cloud/fog is emitted
as an inline `density "<expr>"`. Bound it with `box=` / `sphere=` / `obj=`, cap the majorant
with `density_max=`, or point `density="vdb:<path>"` at an existing NanoVDB grid (loom
references sparse volumes but doesn't generate them). E.g. a sphere-bounded procedural fog
blob: `Volume(sigma_t=8.0, albedo=0.9, g=0.4, density=0.6 + 0.4*sin(8*X)*sin(8*Y)*sin(8*Z),
sphere=((0.5, 0.45, 0.5), 0.32), density_max=1.2)`.

---

## Scene language (FTSL)

> **Full reference: [`FTSL.md`](FTSL.md)** — the complete grammar (every block, key,
> default, spectrum/pattern/material form, and parsing quirk). The overview below is a
> quick tour; `FTSL.md` is the authoritative spec.

**Comments are `#` or `//`, to end of line.** Both markers are equivalent and both stop
at the newline; `#` is the canonical one used throughout `scenes/`, and `//` is accepted
because it is what most people type by reflex. There is deliberately **no `/* … */`** —
newlines are significant in FTSL (they end statements), so a comment that could cross a
line would silently delete the statement separators it crossed; a scene containing a
stray `/*` gets a parse error that says exactly that. A marker only starts a comment at
the **beginning of a token**, so a `//` inside a bareword (or inside a quoted path, which
lexes as a string) is left alone.

An FTSL file is a list of blocks. Top-level block types: `scene` (the
`units …` / `spectral …` header), `material`, `texture`, `pattern` (procedural scalar
field), `spectrum`, `sphere`, `quad`, `triangle`, `mesh`, `curve` (a hair/fur/wire
strand), `isosurface` (implicit SDF
surface / CSG / metaballs / arbitrary `function` formulas), `light`, `group`, `medium`,
`camera`, `camera_path` (keyframed camera animation), `camera_orbit` (turntable /
fly-around: N frames on a circle around a `center`, for MP4 orbits), `camera_curve`
(spline fly-through with variable speed), and `render` (render-setting overrides). See the `scenes/` directory for worked examples
(`cornell.ftsl`, `fisheye.ftsl`, `spotlight.ftsl`, `envlight.ftsl`,
`material_presets.ftsl`, `realcam.ftsl`, `implicit.ftsl`, `function.ftsl`,
`procedural.ftsl`, `uv_native.ftsl`, `showcase_orbit.ftsl`, `translucency.ftsl`,
`gallery.ftsl` (a large room packed with varied materials around a gold gyroid),
`gallery_rain.ftsl` (the same exhibits on an open, glowing grid plane under a black sky,
with weather: a fog cloud whose *shape* is a mesh, a rain curtain under it using the
`rainbow` phase function, and a low 20° `light sun` sited so a real 42° primary bow lands
in frame; its glass pieces stand on caps placed where *that* sun's caustics land — the
orb sits in a raised plinth because a 20° sun focuses a ball lens above its own base),
…).

**Scene-header defaults (`default_mode`, `fps`).** The `scene { … }` header can set
two project-wide defaults alongside `units`/`spectral`:

- **`default_mode <letter>`** — the render mode to use when *nothing else* selects one:
  no `-mode` on the CLI, and the camera/render blocks don't author their own `mode`.
  It's the lowest-priority source, so the resolution order is `-mode` (CLI) → a camera's
  own `mode` → `default_mode` → the built-in `B`. Handy when several cameras would
  otherwise all repeat the same `mode M`.
- **`fps <n>`** — the default frame rate for flyby animations, read by the assembly
  tooling (e.g. `tools/showcase_flyby.py` when `--fps` is omitted). A `camera_curve`/
  `camera_path`/`camera_orbit` block can override it with its own `fps <n>`; the tool's
  resolution order is `--fps` → the flyby's `fps` → the scene-level `fps` → `30`. In a
  scene whose expressions read the time `t`, it also times the frames: frame *i* is at
  *i*/fps seconds (see [Time in expressions](#time-in-expressions-t--at)); otherwise it
  doesn't change what ftrace renders.

**Render-setting block (`render { … }`).** A top-level `render` block carries defaults for
settings that otherwise come from the CLI — `photons <n>`, `mode <letter>`, `res <px>`,
`device <name>`, `out <file>`, and **`max_bounce <n>`**. The matching CLI flag always wins;
the block is for settings a scene *needs* rather than ones an operator prefers.

`max_bounce` is the clearest case. Modes `D`/`U` run **8** path edges by default (see
`-max-bounce`), which is not enough for deeply nested dielectrics: `scenes/gallery.ftsl`'s
Klein bottle is a 2.4 mm-walled glass shell with another tube *inside* it, so one line of
sight crosses about eight interfaces and the innermost tube renders as a solid **black
plug** — truncated paths, not a material bug. That scene therefore declares
`render { max_bounce 32 }` and looks right without the operator having to know. When a scene
sets it, the run prints `[scene] max bounce = N (from the scene's render block)`.

### Where asset paths are looked for

Every path a scene names — `mesh { file "…" }`, `texture { file "…" }`, an SPD CSV, a
camera curve, a VDB grid, and the external buffers/images a `.gltf` refers to — is
looked for in this order, and the **first place it exists wins**:

| # | Directory | Why |
|---|---|---|
| 1 | the **current working directory** (i.e. the path exactly as authored) | so every scene that worked before 0.192.0 still resolves to the identical file |
| 2 | the **directory holding the `.ftsl` file** | the intuitive base: a scene and its assets travel together |
| 3 | that directory's **parents, up to 3 levels** | this repo's layout — `scenes/foo.ftsl` naming `textures/bar.png` means `<repo>/textures/bar.png`, a *sibling* of `scenes/`, not a child |
| 3b | for a block an **`include`d file** holds, **that file's directory** | a part kept in a directory of its own finds the assets it names beside itself; after rows 1-3, so a path that resolved before 0.449.11 still finds the same file |
| 4 | the directory containing **`ftrace.exe`** | engine data (`data/glass/…`, `data/metal/…`, `data/illuminants/…`) ships beside the binary |

An **absolute** path is used as-is. A path that exists in none of the four is passed
through unchanged, so the loader's own error message still quotes what you wrote.

The upshot is that **a scene loads from any working directory**:
`cd scenes && ..\ftrace gallery_rain.ftsl` works, and so does running it from the repo
root. Before 0.192.0 only the latter did — assets silently missed from anywhere else,
which (in a scene using `prefer`) could degrade into a successfully-loaded *empty*
scene. `ftrace -checkpaths` is the self-test that guards this.

When a file genuinely isn't found, the diagnostic names **every** directory that was
searched and suggests near-miss filenames from each:

```
no such file (did you mean 'marble_gold.png'?) [searched: D:\…\scenes\textures, D:\…\textures]
```

Engine data (the `glass:` / `metal:` / `illuminant:` spectral library) deliberately
uses only rows 1 and 4 — never the scene directory — because the library is indexed
once per process, so a scene-dependent answer would be frozen at whichever scene
happened to load first. A name the library cannot find where its directory is in neither
place (a copy of `ftrace.exe` run elsewhere) says so — `unknown glass 'BK7': the spectral
library's data/glass is in neither the working directory nor the executable's` — rather than
reading as a misspelling; so do `metal:`, `reflectance:`, `filter:`, `preset:` (data/light and
data/illuminant) and `-light` (since 0.450.15), and a material's `preset` (data/material) and a
library bundle's own references (since 0.450.17).

### Conditional blocks (`prefer { … } else { … }`)

Some features aren't renderable in every mode — most notably **gradient-index (GRIN)
media** and **non-rectilinear (fisheye/panoramic) cameras**, which the bidirectional
modes (`D` BDPT, `U` VCM) can't handle because their path-connection geometry assumes
straight edges. Rather than maintaining two separate scene files, wrap the
mode-sensitive blocks in a `prefer { … } else { … }` chain:

```
prefer {
    camera "cam" { … mode D … }      # fast, robust — but no GRIN
    medium  "lampgas" { … }           # (plain, non-GRIN)
} else {
    camera "cam" { … mode B … }      # slower, but renders everything
    medium  "lampgas" { … ior … }     # GRIN version
}
```

- Each **branch** is a complete set of top-level blocks (so it carries its own camera
  mode *and* its own media — the two travel together, dissolving the "which mode
  supports which medium" circularity).
- `else` chains **flat** — `prefer { A } else { B } else { C }` — and you may **not**
  nest a `prefer` inside a branch.
- At load time the resolver **trial-builds each branch in order and picks the first one
  that's renderable** under the active mode. If a branch builds but the mode can't render
  it, the resolver moves on and — if no branch qualifies — keeps the last branch that
  *built*. It prints `[prefer] branch N cannot be rendered (<reason>); trying the next`
  and `[prefer] using branch N of M` so you can see which won.
- A branch that **fails to build** (an authoring error: an unknown material, a missing
  texture, a mistyped glass name) is not a fallback — it produced no scene at all. Such a
  branch is reported as `[prefer] branch N FAILED TO BUILD (<reason>)`, and if *no* branch
  builds the **load fails** with that error rather than quietly yielding an empty scene.
  (Before 0.192.0 the commonest way to hit this was running a scene from another
  directory, because asset paths resolved only against the current working directory;
  they are now looked up relative to the scene file as well — see *Where asset paths are
  looked for* below.)
- Only **cameras** and **media** (the features with real mode gaps) participate in the
  support test; everything else always builds.

The showcase (`scenes/gallery_settled.ftsl`) uses this to render in mode D today while
keeping a mode-B "full-effects" branch (with the GRIN lamp gas) ready for the future.
See also `-on-unsupported` under the command-line reference, which controls what
happens when the *selected* mode still can't render a feature (error / fall back to
mode R / strip the feature).

### Curves of curves (recursive `curve`, 0.326.0)

A `curve`'s children may themselves be curves, to any depth: the node's path is the Catmull-Rom
through the children's roots, its shape at a parameter is the point-wise Catmull-Rom blend of
the children on root-relative offsets, and `count` / `density` / `density_at` place instances
along the path by arc length — the camera's evaluator, the camera's placement rule, the
camera's `spline` and `closed`. No `count`: the instances are the children, bit-for-bit. A named
curve without a material is a definition for later `curve "name"` children and for `fur guides`.
`-dumpcurves <file>` writes every emitted strand's polyline after the load. Full rule and the
exact rig (`tools/curve_rig.py`): FTSL.md §8.6. **`fur … guides "<curve>"` (0.327.0)** then
uses such curves as the *shape field* of a groom: each area-uniform root takes the
inverse-distance blend of its `guide_blend` nearest guides' root-relative offsets, so a dozen
authored curves shape a coat of hundreds of thousands (FTSL.md §8.7, `tools/guide_rig.py`). `spline` is also accepted on `fur` and on a
plain strand (`uniform` default, bit-identical to before).

### The groom tool (`-groom`)

`ftrace -groom scenes/alice_hair_test.ftsl` opens an interactive window on the scene (0.329.0): its
meshes, its curve hierarchy level-coloured (a strand red; a curve *of* strands green; a curve of
those blue; yellow, magenta, cyan above), control points as crosses, a group node's path through
its children's roots, and the generated hair on a toggle. The loader keeps `shape_only` meshes for
this tool -- the scalp a groom roots on is one -- and records every named curve with its level,
children, transform and world-space strands (`Loaded::hairCurves`) and every fur block's output
(`Loaded::furInfos`), so the tool draws exactly what the renderer would trace. Left panel: toggles,
`frame: groom | all` (the orbit centres on the curves and the fur's `on` mesh by default, so a
floor or a room does not push the head into a corner), `reset view`, a checkbox per level, the
**Edit** section, the curve tree (click a node to highlight it; untick it or its level to hide
it), the fur blocks, the files. Right pane: drag to orbit, wheel to zoom. The startup log lists
each mesh's bounds, what is being framed, and which mesh picks land on.

**Authoring (0.330.0).** The tool reads the scene's curve blocks a second time through the parser
and keeps them AS WRITTEN (`src/groom.h`): every `point` with its own tokens, every child in order,
every other statement verbatim. With a strand selected (click it in the tree, or one of its points
in the pane), a **click on the surface plots a point**: the pixel's ray is intersected with the
fur's `on` mesh (tick `any mesh` to pick elsewhere; a click through the face onto the back of the
scalp is refused), and the point goes after the selected one, or at the end. (Since 0.373.0 only
the root has to be on the surface; later points go where **place new points** says — see
*Placing points* below.) Hovering only ever
grabs a point the eye can see (one on the far side of the head that projects onto the same pixel
is left alone); a freshly made empty strand, or **Alt**, makes a click plot even next to an
existing point. **Drag a point** to slide it over the surface; **Shift-drag** lifts it along the surface normal (tips hang in the
air); **Ctrl-drag** moves it in the screen plane. The Edit section shows the selected point's
authored coordinates and an optional per-point radius (`r=`) for typing; **Del** deletes the
point, **N** starts a new strand (in the selected curve's file and group, else the first writable
file, else a new `<scene>_groom.ftsl` that is included from the scene), **Ctrl+Z** undoes,
**Ctrl+S** saves, `reload` re-runs the loader. Points are authored in the file's own frame: a pick
is mapped back through the enclosing `group`'s transform, so a groom placed with `translate` /
`rotate` / `scale` edits correctly.

**What save writes.** Every modified file, whole, in the tool's format: the file's opening
comment, a marker line, then its blocks -- untouched points character-for-character as authored,
edited ones as the shortest decimal that reads back to the same double, every other statement
verbatim. Only files whose every block is a `curve` or a `group` of curves are written (the
`Files` section says why one is not); keep hair in its own included file, which is what `include`
is for. Comments inside blocks do not survive. Until `reload`, the strands a `count` node places
and the fur are from before the edit and are drawn dimmed ("stale"). `ftrace -groom-rewrite <in>
<out>` is the same writer headless: `tools/groom_rig.py` rewrites nine curve scenes and Alice's
guides and checks `-dumpcurves` is byte-identical each time.

**Hierarchy (0.331.0).** **Ctrl-click** curves in the tree to select several (they show a `*`),
then **G** (or the button) groups them into a new curve of curves that references them by name
(`curve "curve_N" { curve "a"  curve "b" ... }`, appended to the file so every child is defined
above it), one level up, the next colour. **"One level up" is structural, not incremental** — a
level is a node's height in the tree, and the new node has no `count`, so it is a pass-through
group and your curves still render as themselves. Typing a `count` into it is what changes that,
and it is not additive: the children stop being output and become the control cage the count
samples along (FTSL §8.6). The node panel states which of the two a selected node is doing, in
those words, above the `count` field — because `count` is the field that switches it. With a curve of curves selected, the Edit section
edits what places instances along its path: `count`, `closed`, `spline`
(uniform / centripetal / chordal), a constant `density` (strands per metre) and `density_at t rho`
keys (each key is drawn as a tick on the path at its arc-length fraction, sized by its rho); the
children are listed in path order with up / down / remove, and the Ctrl-selection can be added as
children (the parent is then moved after them). The instances a `count` or density places are
previewed live as thinner polylines in the node's colour -- flattened through the loader's own
recursion (`ftsl::Builder::flattenCurveForTool`), so what you see is what a load builds; if a
change is something the loader would refuse (a child not defined above its parent, children with
different strand counts under a `count`), the Edit section says so in the loader's words. Any
depth works the same way: a curve of rings of guides is three colours and three levels of `count`.
`ftrace -in <scene> -groom-check` compares that preview with the loader's records for every named
curve of a scene (`tools/groom_rig.py` runs it per scene and for Alice).

**Curve shape in the pane (0.345.0).** A leaf curve is drawn as the polyline the renderer will
actually tessellate — through `tessellateCurve` itself, so the preview cannot drift from the
render — with its control polygon kept as a faint hint when `points` is on. It used to be drawn as
that polygon alone, i.e. straight segments between `point`s, which is the one shape no render
produces: the default basis is `catmull_rom` at `segments 4`, and on a 4-point curve with an
ordinary bend the rendered strand departs from its control polygon by **3.9 % of the curve's
span** (measured with `-dumpcurves`, which turns those 4 points into 13). A curve *of* curves drew
its path through `catmullRomAt` and so always looked right, which is why the straightness read as
a property of the level rather than of the drawing code.

**Fur and render (0.332.0).** The Fur section lists every `fur` block with the numbers of the
last load and its statements, each editable as text (`count 15000`, `radius 0.00005`, `guides
"alice_hair"` ...), removable, and addable (a key and a value); a `bald` zone gets a `pick centre`
button -- the next click on any surface writes the zone's centre (the face is not the scalp) --
and `+ bald zone` makes one and asks for its centre; bald zones draw as orange wire spheres.
Because a fur block lives beside the scalp mesh and its materials (a file the tool never
rewrites whole), an edited fur block is **patched into its own text span** on save: the block's
header line and matching `}` are found in the file and only that span is replaced, so the
comments around it survive (comments inside it do not). The fur itself regenerates on `reload`
(the Fur section says when it is stale). **save + render** hands the saved scene to a real
`ftrace -in <scene> -mode <M> -time <s> -view ... -r 640 <h> -window -keepwindow` from the pane's
framing (eye along the view axis, look-at the frame centre, fov fitted to the extent, the pane's
aspect at 640 px wide), with the live preview window and a log in `png/groom/`; the note names the
pid, and `ftrace -stop <pid>` closes it.

**Sections (0.372.0; per-part `grid` and `roots` 0.373.0).** The **Sections** panel lists every
part of every mesh: each glTF material within a mesh block by the name the file gives it (the
Alice2 doll's `root.0` … `root.6`), or a whole mesh from a format with no parts. Each row:
**show** / hide, an **opacity** slider, **grid**, **roots**, the name. A part below opacity 1 is
drawn see-through, and clicks and hovering **pass through it**: a root plotted under a translucent
hair shell lands on the scalp, and a guide point inside the shell can still be grabbed. The panel
also lists the parts the scene **skips** (`skip_material`), marked `[skipped by the scene]`: the
tool loads them as reference geometry that is never rendered. That is how the sculpted hairdo a
strand groom replaces (the Alice2 scene's `skip_material root.1`) appears in the editor as the
shape to match.

Nothing here is specific to one model — every default comes from the scene file, and every one can
be changed per part:
- **A skipped part** starts faint (opacity 0.12), its folds drawn by the **bright edges** below,
  and on a first load new points are placed inside it. (0.373.0 started it with a grid outline,
  which in use proved harder to read than the edges.)
- **`roots`** starts ticked on the meshes the scene's `fur` blocks grow on (`fur { on "…" }`), or
  the first mesh when there is no fur block. A strand's root is planted on any part ticked
  `roots`, so a groom split over several scalp pieces needs no `any mesh`.

A reload keeps each part's settings.

**Grid outline (0.373.0).** Ticking **grid** draws a part as contour lines: the lines where evenly
spaced planes `x`, `y`, `z` = constant cut its surface.
- **How they are made:** by slicing the part's triangles, rebuilt only when the grid settings
  change. A folded, see-through surface that is only a haze when filled reads clearly as contours.
- **Settings:** **lines** (how many fit across the framed extent) and which axes.
- **far side too** (called x-ray in 0.373.0): off by default, so only the near side's lines show.
  Off, the gridded parts get a depth-only pass pushed slightly back, so a line lying on a surface
  passes the depth test and one behind it does not. On, the far side's lines show too.
- **hue per line** (0.374.0): each contour line its own colour, six in turn — orange, yellow,
  green, cyan, blue, violet; never red, the guides' colour — so neighbouring lines never match and
  one line can be followed through a tangle. Clearest with one direction of lines only.
- **Outline alone:** set the part's opacity to 0 with grid on.
- **Drawn after the guides:** a guide inside a shell is not hidden by it; the shell's near
  contours cross over it.

**Reading a see-through part (0.374.0).** Four tools under the Sections list, each usable alone or
with the others:
- **bright edges** (on by default): a see-through part turns opaque and bright where its surface is
  seen edge-on and stays clear where it faces you — a Fresnel / x-ray look. Every fold, curl and
  lock edge becomes an outline while what is inside stays visible; at opacity 0, the edges alone.
- **hue by depth:** see-through parts and grid lines are coloured by distance from the eye —
  bright yellow near, then green, teal and blue, to a dim purple far — over the part's own depth
  range. Stacked layers separate, and a line that dives behind a lock changes colour on the way.
  With **hue per line** as well, each line keeps its own colour and dims with distance.
- **grid**, with **hue per line**: above.
- **slice:** only a **slab** of the see-through and gridded parts is drawn, with their
  cross-section at its centre as a 3-pixel white line.
  - **Where:** choose what the slab is thin across — `x`, `y`, `z`, or your view (a slab of depth,
    turning with the orbit) — where it is (**at**, or **Ctrl+wheel** in the view) and how
    **thick**.
  - **What it cuts:** **guides too** cuts the guides as well, but the selected strand is always
    drawn whole. **solid parts too** cuts every part, like a scan.
  - **look along it** turns the view to look straight through the slab; for `y`, from above.
  - **Clicks and hovering:** what the slab cuts away cannot be clicked or hovered. A point placed
    *inside a section* goes inside the slab — the first run of the ray inside the part that crosses
    the slab, clipped to it.
  - **A way to work:** slice across `y`, tick *solid parts too*, look along it, and Ctrl+wheel
    down through the hair. Each lock is a white outline around the head's; placing a strand's next
    point inside a lock's outline at each height builds it slice by slice.

**Placing points (0.373.0).** A strand is a chain of points from its root to its tip. After
**N**, the first click plants the root on a `roots` part (through see-through parts). Every later
click adds the next point — after the selected point, or at the end — placed as **place new
points** says:
- **In the air** (the default when the scene skips no part): where the click is, at the view depth
  of the point it follows. Draw the strand's outline as seen, then orbit and drag points to set
  their depth; such a point drags in the screen plane.
- **On surfaces:** on the roots parts, or any visible mesh with `any mesh`. This is the 0.330.0
  behaviour, for hair lying on a surface; a dragged point slides.
- **Inside a section:** inside a chosen part, `depth` of the way from where the pixel's ray enters
  it (0) to the next surface behind (1) — its own far side, or the scalp beneath it. This was
  0.372.0's "grow inside". A dragged point keeps its depth, and choosing a part makes it
  see-through if it was not.

In every mode the root slides on its roots part, Shift-drag moves a point along the normal and
Ctrl-drag in the screen plane.

**Sketch** (a checkbox) draws a whole strand in one stroke: press on a roots part and drag. The new
strand gets its root there and a point every `spacing` pixels of the drag, each placed by the same
rule — so *inside a section* sketches a strand through the inside of the hairdo.

Right-drag orbits in every mode. The line above the pane says what the next click will do.

**Selecting and deleting (0.373.0).**
- **Selecting points:** Shift-drag on empty space selects the points in the box that the eye can
  see; Ctrl+Shift adds to them.
- **Selecting curves:** Ctrl-click in the Curves tree (highlighted, `*`). The tree's checkboxes are
  show / hide only.
- **Del** deletes the selected points if there are any, else the selected curves, else the
  selected point.
  - A strand left with under 2 points (which the loader refuses) goes with them.
  - Deleting a guide also removes it from every curve of curves that lists it by name. The single
    `delete strand` button does the same; it used to refuse.
- `select all strands` (Ctrl+A); `select their strands` turns points into their whole strands; Esc
  clears.
- **Help** (F1) opens a window explaining all of this.

`ftrace -groom-sections <scene>` prints, headless:
- the same sections, with opacity, `[grid]` and `[roots]`;
- the default placement;
- each grid outline's segment count;
- probes through each skipped part: the depth interval each finds, where depth 0.5 puts a point,
  and whether a root click there reaches the scalp;
- a strand placed from above through the tool's own click code: the root at the frame's centre,
  then the next point in each of the three modes.
- with a slab across `y` (0.374.0): how many clicks from above land inside the part, and whether
  every one lands inside the slab; the slab's cross-section segment count.

To edit a generated groom, its curves have to be in a file of **curves only**, since the tool
rewrites nothing else. `tools/alice2_hair.py` therefore writes the Alice2 guides to
`alice2_hair_guides.ftsl`, included by the groom file that holds the fur, the scalps and the
fibre.

It is a long-lived ftrace process, so `ftrace -stop <pid>` closes it like a viewer. The four
phases of TODO.md 0.6 are built; what remains there is polish.

### Including files (`include "file.ftsl"`)

Since 0.325.0 a scene can be split across files: a top-level `include "part.ftsl"` statement
(no braces) splices that file's blocks in at that line, exactly as if pasted, so names cross the
boundary both ways — a `fur` in the main scene can grow `on` a mesh the part defines. The path is
looked for **beside the including file** first, then on the ordinary asset search path above.
Includes nest and may sit inside a `prefer` branch; a cycle is refused naming the whole chain, and
a missing file is refused naming the *including* file and line. Asset paths *inside* an included
file are also looked for beside the part (row 3b of the table above), so a part kept in a directory
of its own carries its meshes, textures and CSVs with it. Grammar and examples: FTSL.md §1.5;
regression rigs `tools/include_rig.py`, `tools/check_include_assets.py`.

### Camera animation (`camera_path`, `camera_orbit`)

Both expand into a sequence of frames sharing look_at/up/fov/mode/film/lens; a
multi-camera render writes one file per frame (`_<name>` inserted before the
extension), which ffmpeg concatenates into a video. Any flyby block may carry an
`fps <n>` frame rate (read by the assembly tooling, and timing the frames of a scene that
reads `t`; overrides the scene-level `fps` default — see *Scene-header defaults* above).

**Where the frames land.** A path/orbit/curve of more than one frame is written into
its **own subdirectory**, named from the output stem and the block, rather than loose
beside `-o`: `-o png/rain.png` with a `camera_path "fly"` writes
`png/rain_fly/rain_fly000.png`, `…_fly001.png`, and so on (the directory is created if
needed). Standalone `camera` blocks in the same scene still write beside `-o` as
`png/rain_<name>.png`. This keeps a 600-frame flyby from burying the stills — and any
unrelated images — in its output directory. To render just one image from a scene that
also declares a path, pass `-camera <name>`.

- **`camera_path "name" { … key <t> <ex ey ez> [<lx ly lz>] [<fov>] … frames N }`** —
  keyframed fly-through: the eye (and optionally look_at / fov) is linearly
  interpolated across `key` frames. Optional `dolly_zoom` holds the subject's
  on-screen size (Vertigo effect); optional `exposure_lock [selector]` shares one
  auto-exposure across all frames (metered from a selectable viewpoint, default the
  path average — see below).
- **`camera_orbit "name" { center <x y z> radius <m> [height <m>] [axis x|y|z] frames N
  [start_deg <d>] [sweep_deg <d>] [look_at <x y z>] [exposure_lock [selector]] }`** — a turntable /
  fly-around whose eye rides a circle around `center` (the default look_at). The circle
  lies in the plane perpendicular to `axis` (default y); `height` offsets the eye along
  the axis. A full 360° sweep is sampled so frame N == frame 0 (seamless loop); a
  partial sweep spans its endpoints. See `scenes/showcase_orbit.ftsl` (an orbit tuned
  to fly straight *through* a glass sphere).
- **`camera_curve "name" { point <x y z> … [frames N] [density <ρ> | density_at <t> <ρ> …]
  [spline uniform|centripetal|chordal|<alpha>] [look tangent [min_reach <f>] [look_smooth <n>] |
  look_at <x y z> | look curve + look_point <x y z> …] [closed] }`** — a
  fly-through along a **Catmull-Rom spline** that passes through the `point` control
  points. `spline` selects the parameterization: `uniform` (α=0, the default — simple but
  can **overshoot** and swing wide between unevenly-spaced control points), `centripetal`
  (α=0.5 — the recommended choice; provably no cusps or self-intersections, stays tight to
  the control polygon, so an irregularly-spaced fly path reads smooth instead of lurching),
  or `chordal` (α=1.0); a bare number sets α directly. Camera placement is either a fixed
  `frames` count (uniform arc length) or a
  **density** (cameras per unit length) that can vary along the curve via `density_at`
  keyframes — this is the camera's *speed*: high density = many closely-spaced frames =
  slow dwell, low density = fast. `density_at`'s `t` is the normalized **arc-length**
  position along the curve (`t=0.5` is half-way *by distance*, **not** the middle control
  point), so a dwell stays on the beat it was measured for even when the waypoints around
  it are unevenly spaced — which on a real flight path they always are.
  Aim along the travel tangent (default), at a fixed
  `look_at`, or at a second `look curve`. The **travel tangent is fold-robust**: where the
  path makes a sharp horizontal U-turn its look-ahead chord loses horizontal reach and would
  otherwise rake the view steeply up into the ceiling / down at the floor, so `min_reach <f>`
  (default `0.5`, `0` = legacy) floors that reach for the pitch calculation and `look_smooth
  <n>` (default `0`; a Gaussian sigma in frames) temporally smooths the look direction so a
  fold reads as a bounded near-level pan instead of a flick. **Orientation and lens can also be animated**
  per frame over the normalized timeline `t ∈ [0,1]` (`t=0` first frame, `t=1` last),
  each keyframed by `<name>_at <t> <value>` (piecewise-linear and flat-clamped at the ends,
  like `density_at` — but note these tracks run on the **frame** timeline `i/N`, not on
  `density_at`'s arc length) or held constant by the bare keyword: **`roll[_at]`** banks the
  camera about its view axis (the third orientation degree of freedom), and
  **`fov_at` / `zoom_at` / `fstop_at` / `focus_at`** animate the vertical field of view,
  focal-length multiplier, f-number, and focus distance. (`fstop`/`focus` change depth of
  field only in the physical catch modes `A`/`C`; in the pinhole splat `B` the aperture is
  virtual, so there `roll`/`fov`/`zoom` are the visible ones. Lens *projection*/fisheye is
  a discrete whole-flight mode, not a continuous track — set it once with `projection`.)
  Any of these scalars can instead be driven by a **parametric record** (see *Parametric
  records* below) with **`<name>_from RECORD.channel[(driver)]`** — the channel is sampled
  over the flyby, the optional driver defaults to the path's position `progress` (0 at the
  first frame, 1 at the last) and may be any expression in it (`fov_from
  zoom.fov(progress*progress)` eases in), and the record's `interp` (nearest/linear/smooth)
  shapes the curve. A record track overrides an `_at` track, which overrides the constant; a
  linear record reproduces the matching linear `_at` keyframes frame-for-frame. (The driver
  sees **only** `progress` here — surface variables like `u`/`x` are out of scope and error,
  and so is `t`, which was this position's name before 0.479.0 and is now the frame's time in
  seconds: an old driver writing `t` is refused with a message naming `progress`.)

- **Two-axis camera orientation — `fwd_at` / `up_at` / `frame` / `fwd_frame` / `up_frame`.**
  The camera basis is set by a **forward** axis and an **up** axis (`right` is always
  derived, never authored). Each axis is read in a **reference frame** — `frame world|travel`
  sets the default for both and `fwd_frame`/`up_frame` override it per axis. `world` is the
  fixed world axes (classic behavior); `travel` is the curve's **rotation-minimizing frame**
  (RMF), a twist-free moving basis parallel-transported along the path (double-reflection
  method, *not* the flip-prone Frenet frame) so the shot **banks into turns** — and on a
  `closed` loop the residual twist is distributed so the frame closes seamlessly. Forward
  (2 DOF) comes from `fwd_at <t> <x y z>` direction keyframes, else the **`aim_at` aim-point
  spline** blended by `aim_weight_at` over the default look (`look_at`/`look curve`, else the
  tangent); up (1 DOF) comes from `up_at <t> <x y z>`, else `roll`/`roll_at`, else the
  reference up. **`aim_at` (since 0.308.0) is the curve-based view control**: the eye is a
  spline, so motion is smooth by construction, but the tangent look is *constant* along a
  straight leg and swings at each corner — on a path built from straight legs that reads as
  rotate–stop–rotate — while `fwd_at` keys interpolate linearly and hold outside their range.
  `aim_at <t> <x y z>` keys (≥ 2) are control points of a Catmull-Rom spline in world space,
  knotted on their own `t` so it is C¹ in time however unevenly spaced; `aim_weight_at <t>
  <w>` says how much of it to use, smoothstepped between keys (continuous angular velocity)
  and held outside, so `0 → 1 → 1 → 0` eases onto the aim and back onto the path and leaves
  every other frame byte-identical. Grammar and an example in `FTSL.md` §15.3. A `fwd_at`/`up_at` vector is read **in its axis's frame**: under `travel` its
  components are `(right, up, forward)` in the RMF basis, under `world` a plain world
  direction. Authoring none of these keywords reproduces the legacy world-up framing exactly.

**`exposure_lock` — one shared auto-exposure across a whole path.** On any
`camera_path`/`camera_orbit`/`camera_curve`, `exposure_lock` freezes a single
auto-exposure anchor and applies it to *every* frame of that path, so a fly-through
doesn't pump brighter/darker as the framing changes (the flicker you'd get if each
frame metered itself). A **selector** chooses which viewpoint the whole path meters
from — before any frame renders, a quick reduced-sample **meter pre-pass** renders
just that viewpoint, computes its exposure, and locks the path to it (the same happens
in the `-raster` preview, so preview and final agree):

  - **`exposure_lock`** (bare, or `on`) — meter the **average** across *all* frames of the path (the **default**: a robust compromise that won't expose the whole flythrough for one possibly-atypical opening frame). Aliases `average`/`avg`/`mean`.
  - **`exposure_lock first`** — meter the **first** frame (deliberately "expose for the establishing shot").
  - **`exposure_lock index <i>`** (alias `frame`) — meter frame **`i`** (0-based; negative counts from the end, so `-1` = last frame).
  - **`exposure_lock near <x> <y> <z>`** — meter whichever frame's **eye is nearest** the world point `x y z`.
  - **`exposure_lock camera "name"`** (or just **`exposure_lock "name"`**) — meter a **separately-defined `camera "name"`** — a purpose-built metering viewpoint that need not be on the path at all.
  - **`exposure_lock off`** (alias `false`/`0`) — disable; each frame meters itself.

  The selector is **always honoured** — the meter pre-pass renders the chosen viewpoint
  in its own render mode (`A`/`B`/`C` forward, `R` backward, `D` BDPT, `M` photon map,
  `P` composite; anything else falls back to a general forward light-trace), all of which
  converge to the same scene brightness, so there is **no silent "just use frame 0"**
  fallback for any mode. Absolute-EV scenes have no auto-exposure to lock, so
  `exposure_lock` is a no-op there. The global `-exposure-lock` CLI flag instead locks
  *all* rendered cameras to one anchor. When every rendered camera is a frame of one path
  with an `exposure_lock`, that anchor is metered by the path's own selector (so
  `-exposure-lock -camera fly0010` over a path with `exposure_lock index 40` meters frame
  40). Otherwise the anchor comes from the first frame rendered, and the selectors of the
  paths it spans are not used.

  **Both are process-local.** A scene `exposure_lock` and `-exposure-lock` can only
  share an anchor between frames rendered by the *same* `ftrace` invocation — they hold
  the anchor in memory and it dies with the process. A sequence rendered **one frame per
  invocation** (loom's `render_range`, a batch loop, or a single frame re-rendered
  later) therefore still meters every frame independently, and can still flicker. For
  that case use **`-exposure-anchor <value|file>`**, which carries the anchor across
  processes: given a *number* it locks to it outright; given a *path*, the first run
  meters, writes its anchor there, and every later run pointed at the same file loads
  and reuses it. It implies `-exposure-lock`. A first run rendering frames of one path
  with an `exposure_lock` meters by that path's selector, as `-exposure-lock` does, so
  frames rendered one an invocation share the anchor the whole path would have locked to.
  That run saves the file as soon as its meter has the anchor, before the frames render,
  so a run stopped later still leaves it for the next. A raster preview (`-raster`,
  `-explore`) neither reads nor writes the file: its shading is not on the film's radiance
  scale, so it locks to its own meter instead.

  **Why per-frame metering can jump at all.** The auto-exposure anchors on a single
  fixed-rank order statistic — the 99th percentile of per-pixel `max(r,g,b)` — and that
  statistic solves `area(L) = 1%` for the level `L`. On a scene with a bright, compact
  specular population the density up there is very thin (measured on `pastel_jack_ring`:
  ~**0.25% of frame per octave** above p95), so the inversion is ill-conditioned —
  roughly **5 octaves of level per 1% of area**. A rotating highlight changes that area
  by a few hundredths of a point, and the anchor moves a third of an octave even though
  nothing about the picture's brightness did. Measured over that flyby (432 frames,
  static camera, rotating gold ring): the worst single-frame step was **36.2% in the
  anchor** while the static background moved **2.2%**, p95 **0.7%**, the median **0.6%**
  and the whole-frame log-average **1.0%**. A shared anchor removes the jump (worst
  full-frame step after repair: **0.8%**).

  **A shared anchor is the fix, not a workaround.** Nine studies measured six replacement families — other ranks, rank-band
  blends, a `min(p99, C·p95)` clamp, power means, energy quantiles, and the Reinhard
  log-average key — against *stability* on the sequence and *fidelity* to today's exposure
  across 186 ordinary renders. None satisfies both, and not by a tuning margin: the stable
  candidates land **1.5–7.7 stops** adrift. The reason is structural — where p99
  misbehaves its value is genuinely arbitrary, so there is nothing to be faithful to. Nor
  can the bad case be *detected* and specially handled: by local density at the anchor,
  `pastel_jack_ring` is denser than a quarter of ordinary renders. A single frame contains
  no evidence distinguishing "the highlight rotated" from "the scene got brighter"; that
  information exists only across frames, which is exactly what a shared anchor uses. The
  residual caveat is narrow: a **single still** is still metered by p99 and can anchor on
  an atypical glint, with no neighbour to reveal it — use `-ev` or `-exposure-anchor
  <value>` if it does. See `known-issues.md` for the full measurements.

  **Repairing an already-rendered sequence.** If the frames were rendered with `-hdr`, no
  re-render is needed: each frame's `.pfm` is its final linear image -- denoised, its directly
  seen sky in it, before any exposure -- so `ftrace -topng <frame>.pfm <frame>.png
  -exposure-anchor <value>` re-tones it at a shared gain in milliseconds, exactly, with the
  compensation, knee and absolute flag its tone note records, and writes the note again to
  record that level (the PFM itself is not rewritten). loom's `loom.stabilize_exposure(pngs)`
  automates exactly that — it meters each frame's PFM once, into a scratch image, by ftrace's own
  auto-exposure (`-exposure-anchor <scratch file>` saves the level the frame *would* have chosen,
  at full precision; the frame's own PNG is not touched until the shared level is known), takes
  the **median** across the sequence (not the first frame, which on `pastel_jack_ring` sat at the
  93rd percentile — a full stop off), then re-tones every frame at that median over its own PNG.
  Each frame is then what a render of it with `-exposure-anchor <the median>` writes -- to the
  float precision the PFM keeps (the render tones doubles, so now and then a channel lands a level
  apart: none in `tools/check_shoulder.py`'s sequence, one in 2073600 in a 960x720 mode-B frame) --
  and its note says so, so a later `-topng` of the PFM, `-denoise-shot` or
  `tools/grade_hdr.py` with no flags develops the frame as it now is. A sequence is stabilized
  **whole or not at all** (since 0.478.0): if any frame lacks the PFM its PNG was developed from --
  none, a note before 0.478.0 that names no image, or a PNG a later render wrote without `-hdr` --
  no frame is re-toned, and the frames and why are printed, `quiet` or not; so is a frame that cannot
  be metered. A frame at a fixed exposure (its note says absolute exposure, or a gain) keeps it,
  and a sequence of only those, or of frames too dark to meter, has nothing to share, which it says.
  `-topng`'s warnings are printed, each once. `render_range(..., stabilize=True)` (the default)
  renders the frames with `-hdr` and runs it after the last frame; with `skip_existing=True` it
  renders again a finished frame that lacks its PFM. *(Before 0.477.0 it re-developed each frame's `.ftbuf`
  checkpoint, whose record had to repeat the render's denoisers, guides and sky to come out the
  same; the PFM already is the result.)*

### Time in expressions (`t`, `-at`)

Since 0.479.0 a scene file can animate itself: an isosurface's `function`, a `pattern` (and the
material slots that take one), a record's per-hit expressions and a medium's `density` / `ior` may
read **`t`, the frame's time in seconds** ([FTSL.md §6.2](FTSL.md#62-t--the-frames-time-04790)),
and one process renders the whole animated flyby:

```
ftrace -in scenes/turning_gem.ftsl -camera fly -mode M -window-min -keepwindow   # 144 frames at 24 fps
ftrace -in scenes/turning_gem.ftsl -camera cam -at 2.5 -mode R -o png/gem_2p5.png -window-min -keepwindow
```

- **A frame's time.** A camera path's frame *i* is at *i* / fps — the path's `fps`, else the
  scene's — whichever of its frames a run renders, so `-camera fly0042` renders exactly the frame
  `-camera fly` renders as its 43rd. A still camera is at `t = 0`, or at **`-at <seconds>`**.
  A scene that reads `t` with a path that has no fps is refused.
- **Exactly the literal.** A frame renders, byte for byte in its HDR output, what the same scene
  with `t` written in as that frame's time renders (`tools/check_ftsl_time.py`; GPU modes M and J
  to their atomic sums' last bits, as any two of their renders). A scene that reads no `t`
  renders exactly as before on the CPU, and on the GPU to the last bits its recompiled kernels
  move (against 0.478.0, check_bitid saw one pixel of 6912 change, at a curve's silhouette, in
  modes D and J) -- but for a medium whose `ior` is an expression of numbers (`"4/3"`): since
  0.480.0 it bends nothing, as one number never did, so its connections go straight through it --
  the same image to noise, the same mean, not bit for bit.
- **What reads `t`** is what is rendered: an isosurface, a medium, a pattern or record that a
  material a surface shows takes, a light's emission pattern. A pattern, record or material nothing
  rendered uses leaves the scene still (it needs no fps, and its flyby shares its light side), and
  so does an `ior` that `-on-unsupported strip` removes for a mode that renders no GRIN.
- **Per frame.** What the load made from a field or pattern that reads `t` is made again at each
  frame's time — an isosurface's estimated Lipschitz bound (`max_gradient` skips it), a medium's
  estimated majorant and majorant grid where its density or bound reads `t` (an `ior` reading `t`
  remakes nothing, and one that reads no point, `"1.33 + 0.05*sin(t)"`, bends nothing), a light's
  selection weight when its emission pattern or glowing field reads `t` — and the rest is kept. The
  light side is not shared across frames at different times: mode M's photon map, the A/B shared
  flight (so `-beams`, which needs one of several cameras, is dropped, with a warning saying the
  scene reads `t`), mode J's realizations (whose automatic count, `-beamepochs spp`, is priced by
  the frames that keep one), `-radcache`'s table and the exposure meter's map are made for each
  frame's time; the meter meters each frame at its own (`[meter] metered '<frame>' at t = … s:
  anchor …`), on the GPU one batched call a time. The log's `[time]` lines say what reads `t` and,
  a frame, what it remade (`[time] t = 0.333 s: remade …`). `-savemap` / `-loadmap` over frames at
  several times are refused before the meter runs (one map cannot serve them), and a map or a
  `-checkpoint` saved at one time is refused at another (`[loadmap] … built for a different
  scene`, `[resume] … does not match`). Two cameras at one time (two stills) share what one
  draws, as any two cameras of a scene that reads no `t` do.
- **Previews and reports.** `-raster` draws each frame at its own time: where `t` moves an
  isosurface it is polygonised again, and what else reads `t` (a pattern) takes the frame's values
  as it shades, the polygons kept. `-explore` shows the scene at its first frame's time: its timeline
  moves the camera, not `t`, and says so. `-roiboxes`, `-roi-audit`, `-roi-mask`, `-gafootprint`,
  `-gafparea` and `-rtbench` read the scene at their camera's time, and print it.
- `t` in a number (a transform, a light's power, a camera value) is the next step (TODO.md 36b);
  out of scope it is a load error that says so. A `camera_curve` record-track driver reads the
  path's position as `progress` (it was `t` before 0.479.0; an old driver writing `t` is refused
  with a message naming `progress`).

### Multi-camera shared photon pass (modes `A`, `B`, and `M`)

When several cameras render at once (multiple `camera` blocks, or the frames a
`camera_path`/`orbit`/`curve` expands into) in a **forward next-event** mode, the
tracer flies **one** photon set and splats every vertex to **all** cameras of that
mode at once, instead of re-flying the photons per camera. This is the "many cameras
for one photon set" win — emission, BVH traversal, and scattering are paid once. It
runs on **both the CPU and the GPU** (`-device gpu`), and applies to the two forward
splat models:

- **`B` (pinhole splat)** — `connect()` draws no random numbers, so the shared pass is
  **bit-identical** to rendering each camera on its own.
- **`A` (finite-lens camera)** — each camera samples its own aperture pupil (draws
  RNG), so the shared photon flight is **unbiased per camera** but matches a standalone
  render **in distribution**, not bit-for-bit. Rectilinear cameras only.

**Mode `M` (photon map) shares even more cheaply.** Because the photon map is
**view-independent**, a multi-camera mode-`M` render builds the map **once** and runs
each camera's backward density gather against that one shared map — the whole forward
photon flight amortizes across every frame. Unlike `A`/`B` (which reuse a photon
*flight*, so every camera inherits the *same* fixed noise), each mode-`M` camera gathers
with its **own** independent backward samples, so frames share only the underlying
radiance solution, **not** the noise. That makes `M` safe to share across
**exposure-locked** `camera_path` frames too (it isn't restricted to per-frame
auto-exposed cameras the way `A`/`B` sharing is) — the ideal mode for a flythrough of a
static scene.

The `A`, `B`, and `M` cameras form **separate** shared passes (`A` perturbs the RNG
stream during the trace, `B` doesn't, and `M` gathers backward instead of splatting).
`A`/`B` sharing applies to any per-frame-auto-exposed group; `M` sharing applies to any
group (including exposure-locked paths).

The `A`/`B` shared pass is **crash-safe and resumable** just like the single-camera
forward path: it traces the group's one photon flight in accumulation chunks (each
seeded off the cumulative photon count so successive chunks draw independent photons),
drives the live `-window`, and every chunk writes each camera's image plus a per-camera
`<out>.ftbuf` checkpoint. So `-checkpoint`, `-resume`, `-time`, `-noise`, and `-forever`
all work **while still sharing** the flight — a crash or Ctrl-C loses at most one
interval, and `-resume` reloads every camera's film and continues (the whole group
resumes together; a half-written or mismatched sidecar set falls back to a fresh start).
(`-resume`/budget flags still render per camera for mode `M`, whose per-camera gather is
independent anyway.)

#### Mode `M` and participating media — `-beams`

The photon map stores **surface** records only, so on its own mode `M` is blind to
participating media: a `medium` renders as **nothing**, which for a fog / rain / cloud /
rainbow scene silently deletes the subject. (ftrace warns when it sees a media scene under
plain mode `M`.) The reason is structural rather than an oversight — a photon deposit is a
point on a surface, and a photon *crossing* a fog bank interacts everywhere along its path.

`-beams` adds the missing half: a **view-independent beam map**. Each photon's straight
crossing of each medium is stored as a **segment** — origin, direction, length, power,
wavelength — and the camera evaluates the Beam × Ray single-scatter estimator against a BVH
over those segments. Two things follow that matter:

- **The phase function is evaluated per frame at the true viewing angle.** A rainbow is
  entirely a function of the angle between the photon direction and the eye direction, and a
  beam is the only record in the engine that keeps a photon direction (`Photon` deliberately
  does not — the surface estimate is Lambertian and does not need it). So a bow moves
  correctly with the camera across a flyby, from one stored map.
- **The forward trace amortizes across every frame**, exactly like the surface map. This is
  the whole point: a volumetric flythrough that would otherwise need mode `D` (camera-anchored,
  re-traced per frame) instead pays one photon pass and then a cheap gather per frame.

**Multiple scattering (0.199.0).** Through 0.198.0 the mode-`M` beam map carried exactly **one**
scattering order. The depositing photon crossed every medium in a straight line, the extinction
it suffered was booked as *absorbed*, and the stored beam paid back only the unscattered
in-scatter — so anything that scattered twice was simply deleted. In an optically thick,
high-albedo medium that is most of the light, which made a cloud far too dark and far too
saturated (multiple scattering is what makes a cloud *white*).

The photon now goes back to plain **analog** transport under `-beams` and deposits **one long
beam per chord between scattering events**, chord *k+1* carrying *k*-times-scattered flux. The
chords tile the photon's whole walk with no overlap, so the gather is an unbiased estimator of
the **full** volumetric transport, not of its first term.

The subtlety that makes it a small change rather than a rewrite is that ftrace's beams are
**long** beams (`src/photonbeams.h`): the stored segment runs to the next *surface* and the
gather applies `Tr_beam(0→s_b)` **analytically**. Truncating the beam at the sampled collision
instead would be a *short*-beam estimator and would double-charge transmittance. For the same
reason the analog in-scatter splat is suppressed for any medium a beam chord already covered —
otherwise the same order is counted twice. GRIN collisions, which no beam can represent, still
splat as before.

`-beams-order 1` (alias `-beams-single`) restores the old single-scatter behaviour
**bit-identically**, which is worth keeping: dropping the multiply-scattered veil really does
make a rainbow crisper, and it doubles as a regression lever. `-beams-order n` caps at orders
`1..n`; the default `0` is unlimited (bounded only by `-bounces`).

Sizing (**changed in 0.201.0**): `-beamblur <frac>` (default `0.01`) sets the kernel half-width
as a fraction of **each medium's own measured mean free path**; `-beamk <K>` (default 32) is a
*floor* on the gathered count for sparse maps; `-beamareaslack <f>` (default 1.0) is the cost
ceiling; `-beamcount <n>` (default 1e6) caps stored beams by unbiased adaptive thinning;
`-beamradius <r>` overrides the radius outright with one value for every medium. See the flag
table for why the beam radius is **much** smaller than the photon-map gather radius.

**Reading the noise.** Beam noise does not look like ordinary sample noise — it appears as
**coloured streaks radiating through the volume**, and in a thick medium as full-saturation
colour speckle, because each stored beam is *monochromatic* and a thin kernel over too few of
them lets individual beams be resolved. More `-spp` barely touches it: `-spp` averages the same
beams again.

Before 0.201.0 **more `-n` did not touch it either**, and that was a design fault rather than a
fact of the estimator: the radius was solved to hit `-beamk` beams per gather, total beam length
grows with the photon count, so `r ∝ 1/n` and every extra photon bought a smaller kernel instead
of more samples. Measured on `gallery_rain`'s cloud, `-n 40M → 160M` moved chroma saturation
0.1157 → 0.1078 (nothing) while the radius shrank 2.83e-4 → 1.65e-4 to keep the count pinned.
The radius is now a physical scale (a fixed fraction of the medium's mean free path) that does
not move with `n` at all, so the knobs that reduce beam noise are the ones you would expect:
**`-n`** (more stored beams under the same kernel), **`-beamcount`** (keep more of them), and
**`-beamblur`** (a wider kernel blurs the same beams together — cheaper, at the price of a softer
bow). Same scene, same photons, `-beamblur 0.01` against the old `-beamk 32` rule: cloud chroma
saturation **0.1157 → 0.0533**.

**Validated against the `A`/`B` estimator.** On `scenes/_rainbow_test.ftsl`, `-mode M -beams`
and the established mode-`B` beam splat (forced on with a second camera, since the `A`/`B`
form needs ≥2) agree across the frame to a few percent — lit backdrop 182 vs 186 sRGB, the bow
arc 150 vs 155, the unlit floor and walls identically near-black — with the bow at the same
angular radius and the same colour order, primary and secondary both present. Plain `-mode M`
on the same scene renders the room correctly and the bow and the fog **not at all**, which is
the failure this flag exists to remove.

**Runs on CPU and GPU (0.197.0).** The device does both halves — it deposits the beams during
the forward pass (`-beams` changes the *transport*, so the surface map and the beam map must
come from the same trace) and gathers them against an uploaded beam BVH. Measured on
`_fog_cornell` at 128²×8spp: **3m42s CPU → well under a minute**, now dominated by the host-side
beam-BVH build. GPU and CPU agree to within Monte-Carlo noise (mean ratios 0.9996 gather-only,
0.9997 deposit-only, 0.9945 on the spectral rainbow). There is **no backend carve-out** — both
paths deposit and gather the same beams.

**What a beam cannot represent: a gradient-index medium.** A beam is a *straight chord*, so a
scattering medium that also carries an `ior` field bends the photon travelling through it and
leaves no segment to store. Both backends refuse that deposit on identical terms, **per medium**
— a photon curves only *inside* a GRIN region, so its crossing of an ordinary fog elsewhere in
the same scene is still a perfectly good beam. (Through 0.197.0 this gate was scene-*wide*, so
merely putting a GRIN lens in a foggy room silently threw away every beam in the scene; fixed in
0.197.1.)

**Since 0.198.0 a GRIN medium keeps its analog transport under `-beams`** instead of being
crossed straight and booked as absorbed. The two halves of a scene's media are now transported
by different rules and sampled separately: **non-GRIN media** are crossed straight and
deposited/gathered as beams, exactly as before; **GRIN media** are excluded from that crossing
and keep full analog scattering — the same transport they get without `-beams` — sampled along
the marched curve one Eikonal step at a time. Nothing is double-counted: because the straight
crossing is clipped at the analog collision, the probability that a beam covers depth *s* is
already the GRIN transmittance to *s*, so the stored beam charges only the straight media.
Through 0.197.x a scattering GRIN medium instead behaved as **purely absorbing** under `-beams`
— its volume rendered as nothing *and* the light it would have scattered was removed rather
than redistributed, so surfaces lit through it came out dimmer than under plain `-mode M`, and
ftrace warned about it. That warning is gone with the behaviour. What remains is a real
limitation, and it is the one a beam genuinely cannot express: a scattering GRIN medium has no
volumetric **in-scatter** representation in the mode-`M` beam map (there is no straight chord
inside a bending region to store), though it now correctly attenuates the camera ray and
correctly scatters the photons that pass through it.

The check that pins this down is that `-beams` must now change *only* the volumetric glow, not
the surface illumination — so a scene whose media are all GRIN must render the **same** with and
without it. `scenes/_grin_scatfog.ftsl` (a gradient lens plus a scattering GRIN haze) is that
scene:

```
ftrace -in scenes/_grin_scatfog.ftsl -mode M -beams -n 20000000 -o png/gs_beams.png -hdr
ftrace -in scenes/_grin_scatfog.ftsl -mode M        -n 20000000 -o png/gs_plain.png -hdr
python tools/pfmcmp.py png/gs_plain.pfm png/gs_beams.pfm
```

At 0.198.0: **energy bias −0.07 %, rel-RMS 1.09 % @8×8**, against a ~4 % per-pixel photon-map
noise floor. (`0 beams stored` in the `-beams` log is correct here — every medium in the scene
is GRIN, so there is nothing to deposit.)

**What actually costs time, and the split rule (0.196.0).** Not the number of beams gathered —
a 16× change in the gathered count moves the gather 3%. The cost is how many beam AABBs a ray has
to *enter*, which by Cauchy's formula is proportional to their total **surface area**. So beams
are split into sub-segments to tighten those boxes, and each beam is split at its own optimum
rather than at one length for the whole scene: minimising the area of a beam of length `L` split
into pieces of length `p` gives `p* = 2r·sqrt(3/Q)` with `Q = |dx||dy|+|dy||dz|+|dz||dx|`. Two
things follow — `p*` is proportional to the **kernel radius** with no scene-scale term (so it
tightens automatically as the radius shrinks), and an axis-aligned beam (`Q = 0`) is never split,
because its box is already tight. The BVH build is not free, though, and is amortised over every
camera sharing the map, so the rule carries a work term: `p_opt = sqrt(3/Q)·sqrt(4r² + κ/W)`,
where `W` is the total pixel-samples the sharing cameras will gather. A 600-frame flythrough
therefore splits far finer than a single still of the same scene. Measured on `_fog_cornell`
(128×128×4spp): total wall **156 s → 92 s**, total box area tightened **25×**, output
bit-identical. See `-beamsplitmax` / `-beamsplit`, and `known-issues.md` for the full table.

**The beam map persists.** `-savemap <f>` / `-loadmap <f>` store and reload the volume cache
alongside the surface photons, so the forward pass can be paid once and re-gathered forever.
A saved cache holds the **raw** crossings, not the split sub-beams, so a reload
re-solves the kernel from scratch and a later `-beamblur` / `-beamk` / `-beamradius` still applies. Measured
on `_rainbow_test` (1e7 photons): 53.3 s to trace and build, **2.6 s** to reload and build, for
a bit-identical image.

**Shared vs. independent randomness across cameras (matters for video and for
side-by-side cameras).** This is the key per-mode difference in how randomness is
distributed *between* cameras. Note that **a "frame" here is simply a camera in the same
scene**: a `camera_path`/`orbit`/`curve` expands into one `camera` per frame, and they all
render together in a single scene exactly like several hand-authored `camera` blocks — so
everything below applies identically whether you wrote the cameras out by hand or generated
them as animation frames:

- **`B`** — every camera is splatted from the *same* photon set, so they share identical
  random paths: a camera's noise is **correlated** with every other camera's (and a camera
  rendered in the group is bit-identical to rendering it alone). Across an animation the
  grain drifts coherently frame-to-frame rather than reshuffling.
- **`A`** — cameras share the photon *flight* but each draws its own aperture-pupil
  samples, so each carries **independent** randomness on top of the shared paths (unbiased
  per camera; correlated only through the shared flight).
- **`M`** — cameras share the photon *map* (the radiance solution) but each runs its own
  backward density gather, so each frame's noise is **independent** — the best of both:
  the expensive forward pass is paid once, yet frames don't inherit a shared grain.
- **`C`/`R`/`D`/`P`/`V`** — each camera is traced **fully independently** with its own
  sample budget, so their randomness (and noise) is **uncorrelated** by construction.
- **`J`** — independent per camera like `D`, and **currently that includes the beam map**:
  each frame traces its own photon pass and builds its own map. The map is view-independent
  and mode `M` already shares one across a whole flythrough, so this is a real (and purely
  mechanical) inefficiency rather than a design choice — tracked in `known-issues.md`.

Mode `B`'s correlation is usually invisible (and cheaper), but if you want independent,
film-grain-like noise per camera/frame, render them separately (e.g. via a budget flag,
which falls back to per-camera passes) so each draws its own photons.

> **Other modes do NOT save time with multiple cameras.** `C` (finite-aperture catch)
> consumes each photon at the first aperture it hits, so it can't share a photon set; and
> `R`, `D`, `P`, and `V` are camera-anchored estimators that trace **from** each camera —
> a multi-camera render of those modes simply renders **each camera independently**
> (re-tracing the full sample budget per camera), so it costs the same as running them
> one at a time. Only `A`, `B`, and `M` amortise the forward trace across cameras.

### Stereoscopic 3-D (`-stereo`)

`-stereo <mode>` turns any render — a still *or* every frame of a `camera_path` movie —
into **3-D stereoscopic output**. Each selected camera is rendered **twice** (a Left and a
Right eye) and the two images are fused into the `-o` file:

- **`-stereo sbs`** — side-by-side **wall-eyed** (Left\|Right), for free-viewing or a
  parallel-view stereoscope. Output is `2·resX` wide.
- **`-stereo cross`** — side-by-side **cross-eyed** (Right\|Left), for the cross-your-eyes
  free-viewing technique.
- **`-stereo anaglyph`** — **red-cyan** glasses. Uses the **Dubois** least-squares colour
  matrices (far less ghosting / retinal rivalry than a naïve channel split). Same
  resolution as a mono render.
- **`-stereo anaglyph-gm`** — **green-magenta** Dubois anaglyph.

**Off-axis rig (why it's comfortable).** The two eyes are *parallel* cameras offset along
the camera **right axis**, each with an **asymmetric (sheared) frustum** that shares a
single **convergence plane**. This is the correct method: the naïve "toe-in" (rotating the
two cameras to cross) introduces **vertical parallax** that causes eye strain, which the
off-axis shear avoids entirely. The convergence plane is the depth that appears *at the
screen* (zero parallax); objects nearer than it pop out toward you, farther objects recede
behind the screen.

**Physical geometry.** The baseline (eye separation in the scene) and convergence are
derived from the real viewing setup, so the depth reads naturally:

- **`-eye-sep <m>`** — your interocular distance (default `0.063` m).
- **`-view-dist <m>`** — how far you sit from the screen (default `0.6` m).
- **`-dpi <n|auto>`** — screen pixel density. Given a number, the screen's physical width
  is `resX·0.0254/dpi`. `auto` reads the Windows *logical* system DPI (a rough hint). If
  you omit `-dpi` (the default), the screen width is taken as the camera's horizontal field
  seen at `-view-dist` (`W = 2·view-dist·tan(½·fovX)`).
- **`-convergence <m>`** — the convergence-plane distance in **scene units** (default: the
  camera's look-at target distance).

From these the frustum shear is `S = eye-sep / screen-width` (so a point at **infinity**
lands exactly one interocular apart on screen — parallel gaze, the comfortable far limit),
and the baseline is `b = 2·convergence·tan(½·fovX)·S`. Equivalently `b/convergence =
eye-sep/screen-width`: **the camera's separation relative to its subject equals your eyes'
separation relative to the screen.** Because it's expressed as that ratio, the same flags
give sensible depth at any scene scale.

Both eyes share a single auto-exposure anchor, so Left and Right — and, for an
**exposure-locked** `camera_path`, *every frame* — tone-map identically (no L/R brightness
mismatch or stereo shimmer). Each eye rides the full render pipeline (checkpoints, budgets,
GPU, the live `-window`), so nothing else about how you render changes. The intermediate
per-eye PNGs and their checkpoints are deleted after compositing unless you pass
**`-stereo-keep-eyes`**. The composite has no `-hdr` PFM of its own, so with `-hdr` each eye's PFM,
tone note, guides and AOVs are its HDR output, and stay (since 0.478.0, which prints where they are);
without `-hdr` they are deleted with the eye, as anything an earlier run left beside it.
Rectilinear cameras only — a fisheye/panoramic camera renders mono with a warning.

```
# red-cyan anaglyph still, physical defaults, convergence on the look-at target
ftrace -in scene.ftsl -mode B -n 2e8 -stereo anaglyph -o png/scene3d.png -keepwindow

# wall-eyed side-by-side, wider baseline via an explicit near convergence plane
ftrace -in scene.ftsl -mode B -n 2e8 -stereo sbs -convergence 1.5 -o png/scene_sbs.png -keepwindow

# a whole exposure-locked flyby in green-magenta 3-D (one composite per frame)
ftrace -in scene.ftsl -camera fly -stereo anaglyph-gm -o png/fly/fly.png
```

### Animated geometry (OBJ sequences) → video

Camera animation (above) moves the camera over **one static scene**. To animate the
*geometry* itself — a cloth/fluid sim, a growing crystal, a Blender/Houdini point-cache
baked to one OBJ per frame — use **`tools/obj_sequence_to_video.py`**, a self-contained
driver that renders each OBJ frame with ftrace and encodes the frames into an MP4 with
ffmpeg (no new renderer dependencies).

You supply a **template** scene (camera, lights, materials, render mode) with a `{obj}`
placeholder where the animated mesh goes; the driver substitutes each frame's OBJ, renders
`frame_NNNNN.png`, then ffmpeg concatenates them:

```
# make a starter template, then edit its camera/lights/materials
python tools/obj_sequence_to_video.py --write-template anim.ftsl

# render the sequence to a 24fps clip (~4s/frame, mode B, on the GPU)
python tools/obj_sequence_to_video.py "cache/*.obj" --template anim.ftsl \
    -o png/growth.mp4 --mode B --device gpu -r 960 --time 4 --fps 24
```

The template's mesh block just references the placeholder: `mesh { file "{obj}" … }`
(other tokens: `{frame}`, `{frame1}`, `{obj_stem}`). `FRAMES` is a directory of `*.obj` or
a quoted glob, naturally sorted. Per-frame budget is `--time`/`--spp`/`--noise`; other
useful flags: `--resume` (skip already-rendered frames), `--start/--end/--step` (sub-range),
`--encode-only` (re-encode existing PNGs at a new `--fps` without re-rendering),
`--no-encode`, `--keep-frames`, `--crf`/`--codec`/`--pix-fmt`, and `--dry-run`. Run with
`--help` for the full list.

### The shared grammar

FTSL's syntax is written **once**, as a formal grammar:
`tools/loom/loom/grammar/ftsl_scene.epeg`. It is compiled to a parser graph that both
loom (in Python) and ftrace (as generated C++, `src/gpda/ftsl_scene.gen.cpp`) consume,
so the language has exactly one definition and the two tools cannot drift apart.
**As of 0.68 the shared grammar is ftrace's front end** — it parses every scene you
load, and the `.epeg` file is the single source of truth for what FTSL accepts. As of
**0.79 it is the *only* front end**: the hand-written parser it replaced is gone from
the source tree entirely.

Besides removing the drift risk, the grammar parser gives much better errors. Because
it walks a graph of cursors and expands only to *terminals*, at a failure the live
cursor set is exactly the set of continuations the grammar would have accepted, and
the cursor stacks name the enclosing rules:

```
scene.ftsl:1:15: unexpected NEWLINE '\n'; expected '{'
    (in brace_body < plain_header < top_block < item)
```

where the retired hand-written parser could only manage `line 1: expected '{' after
material`.

**The transition is over.** Two flags covered it while the two parsers ran side by
side — `-legacy-parser` (parse with the old hand-written parser instead) and
`-validate-grammar` (parse *both* ways and structurally diff the block trees). The
differ is what earned the flip: the two parsers agreed on **all 2595 `.ftsl` files in
the tree**, structurally identical down to per-statement line numbers, and held there
for ten releases with `-legacy-parser` available and unused. **0.79.0 deleted the old
parser, the escape hatch and the differ.** Both flags (and the `FTRACE_LEGACY_PARSER` /
`FTRACE_VALIDATE_GRAMMAR` environment variables) are retired: the flags are still
*accepted* on the command line so an existing script doesn't break, but they print a
one-line "retired … ignoring" notice and do nothing.

### Importing Mitsuba scenes

`tools/mitsuba_to_ftsl.py` converts a Mitsuba (0.6 / 2 / 3) XML scene to FTSL:

```
python tools/mitsuba_to_ftsl.py scene.xml scene.ftsl
ftrace -in scene.ftsl -o out.png
```

A `perspective` sensor becomes a mode `R` camera (backward path tracing, as Mitsuba
renders), so leave `-mode` off: it overrides every camera's mode. A `thinlens` sensor
becomes a mode `A` camera with its aperture and focus, since only the forward modes
render that depth of field; they show glass and mirrors seen directly as black, so the
converter flags a thin lens beside them, and `-mode R` shows them, in focus everywhere.
(Mode `D` refuses an import with a `constant` or `envmap` emitter, which become
environment lights.) A 0.6 scene's camelCase names (`toWorld`, `intIOR`,
`diffuseReflectance`) are read the way Mitsuba's own parser upgrades them, and its
conductor defaults to copper, as 0.6's did.

Mitsuba is also a spectral, physically-based renderer, so most constructs map
almost 1:1: the `perspective`/`thinlens` sensor → an FTSL `camera`;
`diffuse`/`conductor`/`roughconductor`/`dielectric`/`roughdielectric`/`plastic` BSDFs →
`diffuse`/`mirror`/`glossy`/`dielectric` materials, and a `thindielectric` → a
`halfmirror` reflecting the sheet's normal-incidence reflectance. A reflection's microfacet
`alpha` becomes the glossy GGX lobe of the same alpha, `roughness` = `alpha` / 0.646 for GGX
(exact), and for a Beckmann `alpha` (Mitsuba's default distribution) the GGX lobe of the same
half-vector width, 2 `alpha`; held to 2. A rough dielectric frosts with a cone of the
roughness's width, matched to its transmitted lobe, which carries most of its light and is
far narrower (0.42 `alpha` at n 1.5), capped at 1, so its reflection comes out the sharper.

Emitters become FTSL lights at Mitsuba's own magnitude, so lights keep their brightness
relative to one another: an RGB value becomes `rgbillum`, a bare number (or `d65`
scale) the white `rgbillum v v v` Mitsuba makes of it, and a blackbody its Planck curve
tabulated per nanometre, Mitsuba's unit (FTSL's own `blackbody` is per metre).
`point` becomes an all-round `light spot` (an exact point light), `spot` a `light spot`
of its cutoff and beam width, and `directional` a `light sun` 0.53° across. An
`envmap`'s `to_world` is flagged rather than carried, since an FTSL env turns only about
+y. `rectangle`, `cube`, `sphere`, `obj` and `ply` shapes are supported with their
`to_world` transforms: a mesh's scale, rotation and translation become its `scale`,
Euler `rotate` and `translate` exactly, and a shear or mirror is flagged. An area
emitter on any shape becomes a light: on a mesh, an emissive copy of its material, so it
lights the scene as a mesh light. RGB reflectances ride FTSL's Jakob–Hanika upsampling
(a 0.6 `srgb` colour, `#rrggbb` or not, decoded to linear first), and measured spectra pass
through losslessly. A dielectric's `int_ior` may be a number or any of
Mitsuba's named materials: `bk7`, `water`, `water ice`, `fused quartz`, `acrylic
glass` and `diamond` become the matching dispersive `glass:`, and the rest (`pyrex`,
`amber`, `pet`, `ethanol`, the gases, …) keep Mitsuba's own constant index.
`ext_ior` is not carried over, since FTSL takes the index outside a dielectric from the
dielectric enclosing it; one other than air is flagged, to model that medium instead.
What the converter does not translate (bump/normal maps, `.serialized` meshes, a
dielectric's `specular_transmittance` tint, a conductor `material` FTSL has no `metal:`
for, …) degrades to a documented approximation flagged with a `# WARN:` comment in the
output.
Since **Blender can export directly to Mitsuba XML** (via the `mitsuba-blender`
add-on), this doubles as a Blender → FTSL path.

---

## N-dimensional rotation (`-nd`)

Load any model ftrace can read, treat its vertices as points of **N-dimensional space**,
rotate them with the `n(n-1)/2` independent plane rotations such a space has, and project
orthographically back to three dimensions. The projected mesh **replaces the scene's own**,
so it previews in the rasterizer, path-traces in every render mode, and can be written back
out as a model in its own right.

```
ftrace model.glb -nd 5                      # 5-D: 10 sliders, in the interactive viewer
ftrace model.glb -nd 4 -nd-angle xw=45      # seed a plane and look at it
ftrace model.glb -nd 4 -nd-fill w=extrude:0.5 -nd-angle zw=35 \
                 -nd-export png/prism.obj   # write the projection out, headless
```

`-nd <n>` **implies the interactive viewer** (as `-explore` does) unless a genuine
light-transport request is on the command line — so `-nd 4 -mode D -n 1e8 -o png/x.png`
path-traces the warped model once, headless, with no window.

Only **authored mesh objects** are warped. Native primitives (a floor quad, a box, an
analytic sphere) stay where they are, because `-nd` is a tool for looking at a *model*, not
for folding up the room around it; `-nd-object <name>` narrows it further to one mesh.
Emissive meshes are skipped, since a mesh light copies its triangles into the emitter at
load time and moving the surface without rebuilding the light would leave the two
disagreeing about where the light is.

### Why a zero-filled lift is only a 3x3 matrix

Worth knowing before you reach for a large `n`, because it decides whether you need a
**fill**. Lift a 3-D model by putting **zeros** in dimensions 4…n and the rotation only
ever reads `R`'s first three *columns*; dropping the extra rows on the way back leaves

```
p' = M p,   M = R[0:3, 0:3]
```

— the *same* 3x3 matrix for every vertex. `M` is the top-left block of an orthogonal
matrix, so its singular values are all ≤ 1: the model can be rotated and **squashed**,
never stretched. Concretely, a rotation by θ in the **x–w** plane is literally

```
x' = x·cos θ      y' = y      z' = z
```

At 90° the model is a flat sheet; at 180° it is `x → −x`, its own **mirror image**. That
mirror flip (`det M < 0`) is genuinely unreachable by any 3-D rotation, and passing
continuously through the flat state to get there is the one thing the zero-filled lift
buys you. Everything else it can do, a `transform` block could do too. ftrace says so out
loud rather than letting you wonder:

```
[nd] this warp is LINEAR — every extra dimension is `zero`, so the result is the
     source model under a single 3x3 matrix (det -0.8134, MIRRORED). Use -nd-fill
     <dim>=emboss:... or extrude:... for a warp that is not affine.
```

How much freedom `M` has depends on `n`: at `n = 4` exactly one axis is squashed (the other
two are preserved), at `n = 5` two are, and from `n = 6` up the sliders can reach **any**
3x3 contraction. (loom's `mathnd.py` states the same result for *fields* — a 3-input field
rotated in N-D and sliced back only ever sees an affine remap.)

### Implicit fields: the other N-D route

Everything above is about a **mesh**, and the fills exist because a mesh is a 2-manifold
sitting in a 3-flat: rotate it in N-D, project back orthographically, and you provably get
an affine squash unless something puts content in the extra coordinates.

An **implicit field** is not like that. It is defined *everywhere* in N-space, so `-nd`
does something completely different with one: it tilts the **3-D slice** the field is
evaluated on. The N-D sample point of a 3-D position `p` is `R · (p, 0, …, 0)`; its first
three components feed the field's `x`/`y`/`z` and the rest feed **`d4` … `d12`**, nine new
field variables. Rotating changes which 3-flat of N-space you are looking at, so the
cross-section genuinely changes — channels reconnect, handles open and close, the topology
changes. No `emboss`, no `extrude`, no re-tessellation of a source mesh.

The one condition is that the field must actually **read** `d4`. A three-input field
sliced in N-D only ever sees an affine remap of `(x, y, z)` — the same result, for the same
reason, as the mesh case — so ftrace says so when it loads one:

```
[nd] 1 implicit field(s) evaluated on a 4-D slice — but no field reads d4..,
     so the slice can only remap (x,y,z) affinely; add a d4 term to get a real morph
```

`scenes/_nd_gyroid.ftsl` is the worked example: the Schoen gyroid's cyclic
`sin(u)·cos(next u)` sum extended to run `x → y → z → d4 → x`, so it is a genuinely
four-dimensional field. Rotating `zw` morphs it; rotating `xy` — a rotation entirely inside
the visible 3-space — merely turns the same solid, which is the control that shows the
fourth dimension is doing the work.

Both routes share one rotation, so a scene with a mesh *and* an isosurface gets the mesh
projected and the field sliced by the same sliders. It works in the interactive viewer, in
the rasterizer (which marches the sliced field) and in the path tracer, on CPU and GPU.

### Filling the extra dimensions

The projection is affine only because the extra coordinates are *constant*. `-nd-fill`
gives them content, per dimension and independently — dimension 4 can extrude while
dimension 5 embosses curvature and dimension 6 stays zero.

`-nd-fill <k>=<spec>`, where `k` is the 1-based dimension number (`4`, `5`, …) or its axis
letter (`w`, `v`, `u`, …). Repeatable.

| Spec | What it does |
|---|---|
| `zero` | The classic lift (default). Affine, per above. |
| `emboss:<src>[:amp[:freq]]` | `x_k = amp · f(vertex)` for a per-vertex scalar `f`. Now `x_k` **varies over the surface**, so `p' = M p + Σ col_k · f_k(p)` is genuinely non-linear and the projection reveals shape that was not in the original. **Topology is untouched** — every vertex and every edge connection survives exactly. |
| `extrude[:depth]` | Sweeps the mesh into a **real N-D prism** along that axis, keeping its **boundary**. |
| `skeleton[:depth]` | The same sweep keeping the full CW **2-skeleton** — every edge swept, not just the rim. Aliases: `tesseract`, `2skeleton`, `extrude-skeleton`. |

`amp` and `depth` are fractions of the **model radius**, so the same number means the same
visual amount whether the model is a 2 cm ring or a 40 m building.

Emboss sources: `curvature` (discrete mean curvature, signed — a bulge positive, a pit
negative), `radius` (distance from the model centre), `height` (the y coordinate), `noise`
(the renderer's own solid noise; `freq` is cycles across the model), `u` / `v` (texture
coordinates). Every source is centred to zero mean and normalised to unit peak before `amp`
scales it, so an embossed model stays put rather than drifting off-origin.

**What `extrude` actually builds.** The boundary of a 4-D prism is a 3-manifold, which no
triangle rasterizer can draw, so what is built is the **boundary surface** of the sweep: the
original triangles at one end, their copy at the other, and each **boundary** edge swept into
a quad. It is a genuine N-D solid whose 3-D projection changes qualitatively as it turns.

*Boundary* edges only, meaning those with exactly one incident face. The boundary of `S × [0,h]`
is `S ∪ (S+h) ∪ (∂S × [0,h])`, so an edge that already has two faces contributes nothing to it,
and a **closed** mesh (`∂S = ∅`) simply doubles: `F → 2F`, no side walls. An open mesh — a plane,
a shell with a hole — does get walls along its rim, which is what closes the prism.

> Until 0.235.0 a wall was swept over *every* edge, which builds the CW **2-skeleton** rather
> than the boundary. That is a different object: correct as a complex, wrong as a surface,
> because every wall over an interior edge is a partition buried inside the solid. Opaque
> renders never showed it (the z-buffer discards those walls) but `-see-through` charges a
> transmittance per crossed surface, so a closed model — where *every* edge is interior, i.e.
> `V+F−2` phantom walls — saturated to a flat silhouette. It also made the mesh far larger
> than it needed to be.

Cost is therefore `V → 2V`, `E → 2E + V`, and `F → 2F + 2B` for `extrude` with `B` the
boundary-edge count, or `F → 2F + 2E` for `skeleton`: a closed mesh **doubles** under `extrude`
and grows about **3.5x** under `skeleton`. `-nd-budget <n>` (default 8 000 000) refuses a
configuration past a triangle ceiling instead of trying to build it.

**Which to use.** `skeleton` is the classic depiction and the one that makes an extrusion read as
a single 4-D object — a tesseract is drawn as its 24 squares, 12 of them swept cube edges — so it
is right for a coarse polytope. `extrude` is right for a dense scanned or sculpted surface, where
every edge is an artefact of triangulation rather than real structure: there the swept interior
quads are invisible to an opaque render (the z-buffer discards them) but ruinous to
`-see-through`, which charges a transmittance per crossed surface and saturates to a flat
silhouette. A closed mesh under `extrude` simply doubles, so you see the two copies separate as
you rotate with nothing between them, which is honest — for a closed surface there is genuinely
nothing there.

> **An extruded axis is invisible until you turn it into view.** An extra dimension reaches
> the image only through column `k` of the rotation matrix's first three rows; until some
> rotated plane contains axis `k`, that column is zero, the prism's side walls project to
> zero area, and they are culled — the triangle count drops straight back to the two lids
> and it looks like nothing happened. It is the correct picture of a solid seen exactly
> edge-on. ftrace names the axis and suggests a plane:
> `[nd] v is filled but edge-on to the projection (turn a plane containing it, e.g. zv, to see it)`

### The interactive slider bank

**A `Help` button in the control strip** opens a written page — every button, key, slider
and field, and what each `emboss`/`extrude` fill actually does to a model — in your default
browser. It is generated by the binary itself and written to the temp directory, so it always
describes the build you are running and needs no repo, no assets and no network.

The live window's control strip grows a **slider per rotation plane**, labelled with the
plane it turns and its current angle (`xw +25`), wrapped into as many rows as the window
width allows — 6 sliders at `n = 4`, 21 at `n = 7`, 45 at `n = 10`. Dragging one re-warps
the model from the pristine captured copy (angles are absolute, never composed), re-shades
it and re-renders, live. The fly camera, `-see-through` glass and every other viewer control
keep working throughout.

Above them sits one **fill cell per extra dimension** — the same `zero` / `emboss:<src>` /
`extrude` choice `-nd-fill` takes, as a pick-list plus an amount slider reading in the same
model-radius units. This is the control that decides whether the viewer can do anything
beyond rotate and squash: leave every dimension at `zero` and the whole bank is one 3x3
matrix, which is why the readout says so — and says what to do about it. While every
dimension is `zero` the panel's status line reads

```
250744 tris  |  w=zero v=zero  |  linear: rotating can only squash - set a FILL below (+ raise its amount) to morph
```

naming the control rather than only the symptom. (It used to stop at
`linear (a 3x3 squash)`, which correctly described the state and left you no idea that the
dropdown two rows down was the cure.) The same is true on the console: a linear warp prints
copy-pasteable `-nd-fill` lines rather than an abstract summary of the syntax.

Two things the cells do for you. Picking a fill while its amount is still 0 starts it at a
visible default (0.25 emboss, 0.5 extrude), since an emboss at zero is indistinguishable
from `zero`. And switching one on while its axis is **completely edge-on** turns the
`z`-*axis* plane to 30° so you can see what you just asked for — the slider visibly moves
and the reason is printed, rather than leaving you looking at an unchanged model.

Beside them: an **N-D dims** box that changes `n` on the fly (the bank is rebuilt, and
angles are carried across by **plane identity**, so `xw` stays `xw` rather than being
re-indexed), a **Reset** that zeroes every angle, **Save model**, and a readout of the
triangle count, the fills in force, and the linear/edge-on warnings above.

Rebuilding the acceleration structure is deliberately *skipped* while you drag — the
rasterizer does not need one, and rebuilding a 2 M-triangle extrusion's BVH per slider tick
would cost seconds. It is rebuilt lazily, once, if you press `T` for a traced preview.

### Saving the projected model

The projection is a real mesh, not a view transform, so it can be kept:

* **`-nd-export <file>`** writes it and exits. `.obj` (welded positions, per-corner normals
  and UVs, one `o` object per source mesh and `usemtl` per material) or `.ftmesh` (the
  binary indexed format — see *Geometry*).
* **Save model** in the viewer writes the configuration you have dialled in, to the
  `-nd-export` path if you gave one, else to a `<model>_nd.obj` sibling of the source.
  (Passing both `-nd-export` and `-explore` makes the path the button's target instead of
  exiting immediately.)

Either way the result reloads as an ordinary model — `ftrace out.obj` — and renders in any
mode.

`-nd-crease <deg>` (default 30) sets the crease angle used when normals have to be
re-derived, which happens for any non-linear fill. A purely linear warp instead carries the
model's *authored* normals through the inverse transpose, so its original smoothing groups
survive exactly.

`-checknd` runs the algebra and combinatorics as a self-test.

---

## Command-line reference

**Core**

| Flag | Meaning |
|---|---|
| `-in <path>` | Load an FTSL scene file |
| `-scene <name>` | Built-in scene (e.g. `cornell`) |
| `-n <photons>` | Trace exactly this many photons/samples. In mode `J`, the light subpaths of a light-side realization: it selects the `-jbeams auto` rule and turns its budget off, unless an explicit `-jbeams <N>` is given, whose pass it then only caps (0.435.0) |
| `-r <res>` / `-r <W> <H>` | Output resolution (overrides scene default); one value = square, two = non-square film |
| `-o <path>` | Output image (`.png` / `.jpg` / `.ppm` by extension). Missing parent directories are created before the render starts (reported as `[out] created output directory …`), so a render aimed at a fresh `png/<series>/` subdir can't be traced to completion and then lost at write time. Mode `V` produces a *pair* of images (the two independent estimates it cross-checks) and writes them as `<out>_forward` / `<out>_backward` beside the given path |
| `-topng <in> <out.png> [-ev <c>] [-shoulder <k\|off>] [-exposure-anchor <v\|file>] [-remeter] [-hdr] [-denoise …] [-oidn … [-oidn-guides <stem>]]` | Convert an existing `.ppm`, `.ftbuf` or `-hdr` `.pfm` to a 24-bit PNG (no rendering); a `.ftbuf`'s raw film is developed with the tone it records (the exposure compensation, highlight knee and absolute exposure, since 0.475.2; the aperture factor and a lock's auto-exposure level, since 0.475.4), `-ev` replaces that compensation to re-develop it brighter/darker (`0` or below keeps it) and `-shoulder` its knee, `-exposure-anchor` develops it at a **shared** gain, `-remeter` at the frame's own auto-exposure instead of a recorded lock's. A denoiser runs only when asked (`-denoise` / `-oidn`, OIDN guided only by `-oidn-guides`' guides; see **Learned denoising**), and the sky a mode A/B/C camera saw is not in a checkpoint, which `-topng` says. `-hdr` writes the developed linear image as a PFM, with its tone note; without it no PFM or note is written. A `.pfm` is the render's final image, developed with its tone note, which follows the PNG beside it when `-topng` writes over it (0.477.0: how loom's `stabilize_exposure` re-tones a sequence) -- only if that PNG is the one the note names (0.478.0). Refused (exit 2): an output that is the input, `-hdr` over a PFM already there, `-oidn-guides` with `-oidn-noguides`. Any other flag is an error. See **Output** |
| `-bake-elastic <scene%04d.ftsl> <first> <last>` | Simulate a shot's dynamic elastics (`deform elastic { dynamic { … } }`) in frame order, writing each frame's cache record; no rendering. See **Deforming a mesh** under **Geometry** |
| `-export-tris <file.obj>` (and `-export-tris-at <frames>`) | Write the scene's triangles as loaded — every transform and deformer applied — as an OBJ, at the frame's instant or at a time in frames from it, then exit (no render). Instanced assets' triangles are not included |
| `-denoise-shot <svgf\|optix\|oidn\|none> <in%04d.pfm> <out%04d.png> <first> <last> [-exposure <e>] [-shoulder <k\|off>] [-passes <n>] [-alpha <a>] [-clamp <g>] [-unrecorded-aovs]` | Denoise a shot's frames in order, each against the history of those before it (no rendering): frames rendered with `-hdr -write-aovs`, whose notes name the guides and AOVs that are theirs (`-unrecorded-aovs` uses the ones beside a frame whose note names none, as before 0.476.1). See **Temporal denoising of a shot** under **Output** |
| `-review <base>` | Play a directory of already-rendered frames (`<base><digits>.<ext>`, e.g. `png/swoop/swoop`) on the live window/timeline — scrub/Play, re-time by painting speed, and Save a re-paced copy (no rendering); see the fly-viewer section |
| `-shot <scene.py>` | **Render a loom file as a shot** (ROADMAP 11). Hands the timeline to loom's shot runner (`python -m loom.shot`, [tools/loom/README.md](tools/loom/README.md) → *Shots*), which builds each frame's scene from the file's `build` contract — with motion keys when there is a shutter — and renders it with this binary into `png/<name>/` (the frame's `.ftsl` beside its image), skipping a frame whose checkpoint already holds the requested `-spp`, so rerunning the command resumes the shot. Shot flags: `-frames A B` (render only those frames), `-shot-length N` (frames in the timeline; else the file's `FRAMES`), `-fps F`, `-open` / `-loop`, `-shutter O C` (the camera's shutter, frames; else the file's `SHUTTER`), `-motion A B KEYS` (else keys spanning the shutter), `-no-motion`, `-name`, `-outdir`, `-mp4` (assemble `<name>.mp4`), `-func NAME` (another build callable), `-no-window`. Every other flag goes to each frame's render (`-spp`, `-mode`, …); each frame also gets `-window-min`. `ftrace -stop <pid>` on the shot stops the frame in progress cleanly (it keeps its image and checkpoint) and starts no other. The frames render in one ftrace (`-serve`'s `frame` requests, since 0.473.0), which keeps its contexts, compiled programs and live window from frame to frame; loom.shot's `--process-per-frame` starts one a frame instead, the frames the same. |
| `-serve` | **Resident preview server.** With `-serve -in <scene.ftsl> [flags…]`, ftrace does *not* exit after one render: it keeps the process — and with it the live window, CUDA context, and spectral/spectral-upsampling tables — resident, and re-renders whenever a new scene path arrives on **stdin** (one path per line), reusing all the other flags (`-mode`/`-n`/`-r`/`-window`/`-o`/…) with only `-in` swapped per frame. Line protocol: prints `[serve] ready` once, then `[serve] done <path>` after each frame; `quit`/`exit`/EOF ends the loop (`[serve] shutdown`). This skips the per-frame cost of process spawn + window/CUDA/table init — the dominant fixed overhead for cheap preview frames — so an external driver (e.g. loom's `PreviewServer`) can stream an animation into a single window that updates in place. Scope: each frame is a full independent render, but its load takes from the frame cache what is made from identical inputs -- an included file's parse (same path and bytes), the world BVH (same primitive boxes), the primitives' near data (same boxes, sizes and `eps`), a glTF image's decode (same bytes) -- each copied, so the image is the one its own process would make. The cache holds what the last frame that rendered used, and what a failed or stopped frame made after it (so a fix or a retry finds it); `-frame-cache off` turns it off (since 0.474.0). The window keeps the first frame's resolution for the session. **A shot's frames** (loom.shot, since 0.473.0): a line `frame<TAB>arg<TAB>…` renders with the command line's flags (its own `-in` dropped) followed by these, the frame's own (`-in`, `-o`, `-frame-label`, a resume's `-spp` and `-resume`; a later flag overrides an earlier one), and `-serve-status <file>` appends `<exit code><TAB><stopped 0|1><TAB><its -in>` to that file as each such frame ends -- the exit code its own process would have returned (`-stop-exit`'s for a stop). A stop from outside (`ftrace -stop`) ends the process after the frame in progress, or at once when it is waiting for a request, with `-stop-exit`'s code; so does closing its live window, and a Ctrl-C or Ctrl-Break while it waits, whereas one during a frame stops only that frame. Every request already received when the stop is heeded is answered as stopped, not rendered: `[serve] skipped <path>: stopped` on stdout, and a `frame` request in the status file too, with `-stop-exit`'s code; a driver should take the process's end as the stop of any request it has not had answered. Requests may be queued: each is answered in turn whatever is still to come, and a line may be of any length. `ftrace -stop`'s listing names the frame being rendered, or says the server is waiting. |
| `-frame-cache <on\|off>` | With `-serve`: whether a frame's load takes the cache's include parses, world BVH, near data and glTF image decodes where their inputs are identical (default `on`; see `-serve`). `off` makes every frame's load whole, as its own process would. The server's flag: refused in a `frame` request's own arguments (the frame is answered with exit 2) and in a run that is no `-serve` (as is `-serve-status`) |
| `-mode <A..D,J,M,S,U,P,R,V>` | Render mode (default `B`) |
| `-on-unsupported error\|fallback\|strip` | What to do when the selected mode can't render a scene feature (GRIN media, or a fisheye camera in mode `A`/`C`/`D`/`J`/`U`, or volumetric emission -- a `temperature` "fire" medium -- in any mode but `A`/`B`/`C`/`R`/`D`, or in `R` alongside `-dual-scatter` fur or a GRIN medium). `error` (default) prints a diagnostic naming the modes that would render it, and aborts; `fallback` renders that camera in mode `R` (backward reference) where that renders everything the camera needs, a physical `lens` included, and otherwise in mode `B` (forward), which renders every feature, though it leaves some specular surfaces seen directly black (a glass or mirror mesh, a rough specular surface; through a physical lens every mirror and glass, and a GRIN region seen directly — see *Still black in `B`*), which the notice says; `strip` removes the offending feature (drops the GRIN `ior`, turning the medium into a plain one, or a fire's `temperature`, leaving cold smoke) and renders in the requested mode anyway -- but only what that mode lacks, and never what another camera of the same run renders (the scene is shared), in which case that camera falls back instead. Strips are decided for the whole run at once, a camera that falls back counting as rendering what its fallback renders, so the outcome does not depend on the order of the cameras (0.377.1). The exposure meter of an `exposure_lock` path meters in the mode the camera ends up rendering in. Complements `prefer { … } else { … }` in the scene file, which resolves the mode/feature mismatch *before* this policy is consulted |
| `-pmradius <r>` / `-pmradiusfrac <f>` | Mode `M`/`S`/`U` photon-map/merge gather radius (initial radius for `S`/`U`): absolute world units, or a fraction of the scene radius (default `0.02`). Smaller = sharper contact shadows but noisier. In mode `M` this is the *starting* radius the density adaptation refines from — except `-pmradius`, which pins it exactly (implies `-nopmauto`) |
| `-pmcount <k>` | Mode `M` density-adaptive gather radius: target number of photons a typical gather should see, at 1 M stored photons (default `200`; the target grows as the cube root of the stored count). Implies `-pmauto`. Higher = smoother/blurrier and slower, lower = sharper/grainier and faster |
| `-pmauto` / `-nopmauto` | Turn the mode-`M` density-adaptive gather radius on (default) or off. `-nopmauto` reproduces the old fixed-radius output bit-for-bit |
| `-caustics` / `-nocaustics` | Mode `M` **two-map caustic split** (Jensen), on by default. Deposits reached by an L·S⁺·D path — focused by ≥1 specular / near-specular vertex and never scattered since the light — go to a separate caustic map with its own smaller adaptive radius, and the gather sums the two density estimates. The partition is strict and both maps share `nEmitted`, so the split neither double-counts nor drops anything; a scene with no caustics simply builds an empty second map. `-nocaustics` restores the single-map behaviour |
| `-pmccount <k>` | Caustic map's `-pmcount`: target gather population at 1 M stored *caustic* photons (default `50`, against the global map's `200` — a caustic is a high-contrast feature where blur is more objectionable than noise). Implies `-caustics` and `-pmauto`. The chosen radius is capped at the global map's, so a sparse caustic population can never end up blurrier than not splitting at all — and, with `-pmadaptive` on by default, that radius is a *maximum* every gather tightens from |
| `-pmadaptive` / `-nopmadaptive` | Gather the caustic map at one radius **per query** rather than one per map (default **on**). Each gather solves for the radius that holds `k` photons *locally* — capped at the map's own radius, floored at 1/256 of it — and normalises by the radius it actually used. This is what keeps a focused filament sharp while the sparse specular wash around it keeps the wide kernel it needs; a single map-wide radius cannot serve both even after the two-map split, because the map-wide density probe is decided by the wash. `-nopmadaptive` restores the fixed-radius gather |
| `-pmadaptivek <k>` | Override `-pmadaptive`'s target population. Default (`0`) uses the same target the caustic map's own radius was solved for, i.e. `-pmccount × ∛(stored / 1 M)`. Lower = sharper and grainier, higher = smoother and blurrier. Implies `-pmadaptive` |
| `-causticn <n>\|auto\|off` | Mode `M` **aimed caustic emission** (Jensen's projection-map half; CPU **and** GPU): after the ordinary photon pass, emit `n` *additional* photons whose emission is importance-sampled towards the scene's focusing geometry, depositing into the caustic map only. Default `auto` = `-n`/4; `off` (or `0`) disables it, giving bit-for-bit the pre-0.203.0 result. Any other value implies `-caustics`. Ignored with `-loadmap` (there is no emission pass to join). This is a pure **variance reduction** — both passes' caustic deposits carry the same balance-heuristic MIS weight and the caustic map's `nEmitted` stays at the main pass's count, so aiming harder changes the noise and never the answer. On `gallery_rain` it raises the caustic population ~74× at a 25 % larger budget. Aiming is possible only where the emitter has a free variable to aim (a local emitter's *direction*, a sun/env emitter's *origin*); a collimated emitter has neither and is emitted normally |
| `-causticaimk <k>` | Number of bounding spheres the focusing geometry is clustered into for `-causticn`, and for `-sunaim` (default `64`; the GPU holds at most 64). The clustering minimises Σr², which is exactly the expected fraction of aimed photons that miss. Higher = tighter aim and a slightly longer build; the value only affects efficiency, never correctness |
| `-sunaim <f>` | Modes `D`, `J` (0.387.0) and `U` (0.388.0): the share of the sun's light paths whose starting point is **aimed at the scene's focusing pieces** (dielectrics, mirrors, tight gloss: the same bounding spheres `-causticn` uses), default `0.25`; `0` turns it off, bit for bit the uniform sampling. A sun light path otherwise starts uniformly on a disc as wide as the whole scene, so a small glass piece in a big scene is reached by very few of them (on `gallery_rain`, whose ground plane makes that disc 33 m across, about 3 in 100 000 reach the prism), and its caustics, seen directly or through the glass, converge slowly. The aimed share is one mixture sample whose density every MIS weight reads (the walk's throughput, the light's origin density, NEE to the sun, the beam map), so it changes the noise, never the answer. Only the sun is aimed; other lights are sampled as before. The render prints a `[sun aim]` line saying what it found. |
| `-pmfg <K>` | Mode `M` final gather: `K` cosine-weighted hemisphere sub-rays per sample, querying the map one bounce away for sharp contact shadows / fine detail (default `0` = off, direct density query). ~`K`× per-sample cost — pair with fewer `-spp` |
| `-savemap <f>` / `-loadmap <f>` | Mode `M` view-independent photon-map cache, on **CPU and GPU**. `-savemap` writes the trace to `<f>`; `-loadmap` reloads it and **skips the forward pass entirely**, re-gathering any camera / radius for free. **Carries the `-beams` volume cache too**, so a rain / fog / rainbow scene can bank its volume as well as its surfaces — save with `-beams` and the beams go in the file. Only *derived* structures are left out (the photon grid, the beam BVH, the beam split), so **one file serves any later `-pmradius` / `-pmcount` / `-pmccount` / `-beamblur` / `-beamk` / `-beamradius`** — reload the same cache with `-beamblur 0.03` and the kernel is re-solved from scratch. Since 0.199.7 (`FTPMP04`) the file also carries the **caustic map** as its own population, so a reload reproduces the split without re-tracing; since 0.202.0 (`FTPMP05`) each beam additionally carries its spectral bundle (see `-beamspec`); since 0.400.7 (**`FTPMP10`**, the current generation) each surface photon carries the true normal on the side it arrived from and none lies on a light's own surface — an older file still loads, but its shading-normal photons meet the new gather and its lamp photons stay, so it says so: re-save it; since 0.257.0 (`FTPMP08`) a beam's bundle carries a per-member weight, and an `FTPMP07` file widens to weight 1 on every member — which is *exact*, since equal weights is precisely what an `FTPMP07` bundle meant. A scene-identity guard falls back to a fresh deposit if the file was built for a different scene; a pre-0.202.0 (`FTPMP04`) file loads with monochromatic beams, a pre-0.199.7 (`FTPMP03`) file loads with every photon in the global map (the pre-split behaviour), a pre-0.195.0 (`FTPMP02`) file additionally reports no beams, and asking for `-beams` against one warns rather than quietly rendering a volumeless image. Like `-o`, a missing parent directory for `-savemap` is created up front rather than discovered after the deposit |
| `-dumpcurves <f>` | After the scene loads, write every strand — hand-written `curve`s, curves of curves, and every `fur` hair — as a polyline to `<f>` (`strand N mat M name "…" points K`, then one `x y z r` line per point) and **exit without rendering**. The debugging tool for a groom, and the exact oracle for `tools/curve_rig.py`: with `basis linear  segments 1` the polyline *is* the control polygon (0.326.0) |
| `-groom <scene.ftsl>` | **The hair-authoring tool** (0.329.0, Phase 1: view). Opens the viewer shell on a plain scene and shows, in one orbitable pane, the scene's meshes (solid / wireframe; shape-only scalps are kept, not stripped), every named `curve` in **its level's colour** -- red strands, green curves of strands, blue curves of those, then yellow, magenta, cyan -- with control points as crosses; a group node (no `count` / density) draws its PATH through its children's roots; and, on a toggle because they hide the curves, the strands every `fur` block generated plus their roots. A tree panel lists the hierarchy with each node's `count` / density / `closed`; click a node to highlight it, untick it or its level to hide it. Authoring, sections, placement, grid outlines and the rest came in later versions -- see *The groom tool* above; its Help button (F1) explains all of it. With `-window-min` the window opens minimized without taking the focus (0.373.0) |
| `-groom-rewrite <in> <out>` | Rewrite one scene file through the groom tool's curve model and exit (0.330.0): curve and group blocks through the model (untouched points verbatim), everything else through the general block writer. The round-trip check `tools/groom_rig.py` runs: `-dumpcurves` of the rewrite must match the original byte for byte |
| `-groom-check` | After the scene loads, compare the groom tool's live preview (its model of every `curve` block flattened through `flattenCurveForTool`) with the loader's own records for every named curve, print `[groom-check] PASS/FAIL ...` and exit 0/1 (0.331.0) |
| `-groom-sections <scene.ftsl>` | The groom tool's **sections**, headless (0.372.0): load the scene as the tool does, list every section (a glTF part by its material name, or a whole mesh; its opacity, `[grid]`, `[roots]`; the parts `skip_material` drops as `reference`) and the default placement, the segment count of each grid outline (0.373.0), then probe rays along the axes through each skipped part (the depth interval "inside a section" finds, where depth 0.5 puts a point, whether a root click at that pixel reaches the roots mesh), and place a strand from above through the tool's click code in each of the three placement modes (0.373.0); then, with a slab across y through the middle of the part points go inside (0.374.0), click a grid of pixels from above and check every point that lands lies inside the slab, and count the slab's cross-section segments |
| `-sppmalpha <a>` | Mode `S` radius-shrink rate (default `0.7`; smaller shrinks faster) |
| `-vcmalpha <a>` | Radius-shrink rate (default `0.75`; smaller shrinks faster; `1` holds the radii still): mode `U`'s merge radius per pass, and mode `J`'s per light-side epoch, its surface merges' (`-jsurf`) as `(e+1)^((a−1)/2)` and since 0.434.0 its beam kernel as `(e+1)^(a−1)` |
| `-heroc <N>` | Hero-wavelength bundle size on the spectral tracers — **CPU** modes `A`/`B`/`C`, `R`, photon-map `M`/`S`, BDPT `D` and VCM `U`, plus the **GPU megakernel** (forward `A`/`B`/`C`, the `M` deposit, backward `R`, BDPT `D`, and VCM `U`): each path carries `N` wavelengths (a hero + `N-1` stratified secondaries) down one shared BVH walk, cutting colour noise at a given sample count for free. In BDPT both subpaths carry the bundle and each connection is evaluated per-λ under one shared MIS weight — on **both** backends, which agree to 0.03%. VCM (`U`) does the same on **both** backends: one bundle per path index feeds both its light and camera subpath, so its *connections* are exact per-λ while its *merges* key off each stored light vertex's own wavelengths — **0.51× noise RMS** at equal passes on a gel + mirror box (CPU), **0.72–0.82× chroma noise** for 1.5–1.7× the time on the GPU, matching the single-λ estimator to 0.02 % and each other to 0.03 %. In modes `R` and `A`/`B`/`C` (and the `M`/`S` deposit) the bundle also rides through mirrors/gels/glossy lobes and every Russian roulette survives on the strongest live λ (no per-λ ratio amplification), worth ~0.42–0.52× noise RMS on coloured interiors in `R` and ~1.1× luma / 1.3–1.8× chroma at equal time in the forward modes. Default `4`; clamped to `1..8`. **Mode `W` defaults to `8` instead** — at 1 spp the bundle *is* the spectral quadrature, and it is nearly free there (measured 2.7 % of frame time versus a single wavelength, because mode `W` is traversal-bound; the same step costs 61 % in mode `R`). `-heroc 1` turns hero **off** (bit-identical to the classic single-λ estimator) — fine in the sampled modes, but in mode `W` it renders dispersive surfaces flatly **wrong** rather than merely noisy, and a batch mode-`W` render now warns and names the offending material. Ignored (still single-λ) by the GPU **wavefront** backend (`-wavefront`) and by any scene with participating media, a GRIN volume, or a finite-lens camera |
| `-herosplit` | **Split-at-dispersion** instead of the default de-hero policy. Normally a dispersive event (dielectric refraction, grating order, fluorescent Stokes shift) *terminates* the `N-1` secondary wavelengths and boosts the hero ×`N`, because they can no longer follow one shared direction. With `-herosplit` all `N` wavelengths **continue**, each running the same interaction with its own λ — refracting along its own Snell direction, diffracting into its own grating order — so the bundle fans out into `N` independent monochromatic sub-paths. Same mean (both estimators are unbiased; verified `sum/emitted = 1.000000` and converged luminance matching a 200 M-photon reference to 0.03 %), but the chromatic spread of a prism / rainbow / dispersive caustic is resolved **geometrically per photon** instead of stochastically across many. Measured on a dispersive `glass:SF10` flint-sphere Cornell box, **at equal wall clock**: **0.70× chroma / 0.89× luma noise RMS inside the caustic**, 0.80× / 0.92× over the whole frame. The extra traversal past the split is linear, not exponential (a monochromatic sub-path never re-splits) and is paid only by photons that actually reach the glass — **1.11×** per photon there — but that ratio is scene-dependent, which is why it stays opt-in. No-op with `-heroc 1`. **CPU forward modes `A`/`B`/`C` + the `M`/`S` photon deposit** only — ignored by the GPU backends, the backward tracer (`R`), BDPT (`D`) and VCM (`U`). |
| `-beams` / `-photonbeams` | **Photon-beam volumetrics** — two different mechanisms, picked by mode. **Modes `A`/`B` (shared multi-camera / flyby pass):** normally that pass splats one photon realisation to every camera, so a view-dependent single-scatter effect (rainbow / fogbow / glory) has the *same* frozen speckle in every frame. `-beams` switches to a **single-scattering long-beam** estimator: the photon crosses the medium straight (deposited once), and **each camera independently samples its own in-scatter point** toward its own eye — so all cameras share the same mean bow but get **independent per-frame noise** (≈1× photon cost across the flyby, correct per-view angle, non-frozen grain). Runs on **CPU and GPU** (spectral-rainbow-phase media stay CPU-tabulated and fall back to CPU); **needs ≥2 shared cameras** + a scattering `medium` — with one camera the ordinary analog path is strictly better (it keeps the multiple scattering `-beams` trades away), so `-beams` is ignored and ftrace says so. Mind that when comparing against mode `M`: a single-camera `-mode B -beams` is *not* a beams render. **Mode `M` (photon map):** stores a **view-independent BEAM MAP**, which is the *only* way mode `M` sees media **at all** — the photon map holds surface records only, so without `-beams` a fog / rain / cloud / rainbow scene renders its volume as **nothing** under `M` (ftrace now warns when it sees that combination). Each photon's straight crossing of each medium is stored as a segment *with its direction*, and the camera gathers them with the Beam × Ray 1D estimator, so the phase function is evaluated at the true per-frame viewing angle and **one forward trace serves every frame of a flyby** instead of mode `D` re-tracing per frame. Tune with `-beamblur` / `-beamk` / `-beamcount`. Runs on **CPU and GPU** (0.197.0) — the device both deposits and gathers the beams, with no backend carve-out. A scattering **gradient-index** medium is the one thing a beam cannot represent (a bent photon has no straight chord); that is refused per medium on *both* backends, with a warning, so an ordinary fog elsewhere in a GRIN scene is unaffected. **Mode `M` carries FULL MULTIPLE SCATTERING since 0.199.0** (see `-beams-order`); the `A`/`B` form is still single-scatter by construction. **Mode `J` (UPBP) has a beam map ON by default**, since a UPBP render with no beam map is just mode `D` — pass `-nobeams` there to turn it off. Since 0.216.0 mode `J` fills that map from its own **BDPT light subpaths** rather than from a photon pass, so there `-n` counts light subpaths and `-beamcount` caps only the `-jbeams auto` rule's map (see `-jbeams`; since 0.435.0 the default map is a fixed one, and giving `-n`, `-beamk` or `-beamcount` selects `auto`). `-beamachro` applies there since 0.250.0 (what keeps mode `J`'s clouds from streaking) and `-beamspec` since 0.251.0 (what keeps a `phase rainbow` curtain, which structurally cannot fold, from streaking). No effect without a scattering medium. |
| `-nobeams` / `-no-beams` | Turn the beam map **off**. The opt-out half of `-beams`, and meaningful only in **mode `J`**, the one mode where the map is on by default: everywhere else the map is already off unless asked for. `-mode J -nobeams` is mode `D` **bit-for-bit** (no merge path is entered at all, not merely skipped per-ray), which is what makes the UPBP degenerate-reduction test a property of the code rather than of floating-point luck. Later flags win, so `-beams -nobeams` is off and `-nobeams -beams` is on. |
| `-jbeams off\|auto\|<N>` | **Mode `J`'s beam map** (0.435.0). `<N>` (the default, 1000; 1 to 1e12): a **fixed** map of about N raw beams a light-side realization (from as many subpaths as the pilot's measured rate says deposit N), at the plain `-beamblur` radii — no knee, no `-beamk` floor. The beams come from the realization's first subpaths only; the `-jsurf` surface map keeps its own count, one subpath per pixel (0.435.1). With `-n` the pass traces at most that many. `auto`: the map sized by the scene's `-beamk` knee up to `-beamcount`, its radii widened by the floor (the rule until 0.435.0; giving `-beamk`, `-beamcount` or `-n` selects it). `off`: no beams, as `-nobeams`; the light pass then serves the surface map alone. A scene may name its own (`render { jbeams auto }`, as `gallery_rain` does): the command line's `-jbeams` or `-nobeams` still wins, while `-beamk`, `-beamcount` and `-n` pick `auto` only where neither the command line nor the scene names a rule. A resume refuses to mix a fixed map's realizations into a film made under another rule, or the reverse. On the GPU the device draws the surface map itself and the host traces only what the beams need, under any rule (0.436.0-2). The `-jsurf-count` ceiling lowers the surface map's subpaths, never the beams', in every epoch. Measured on fog scenes at equal time: 1000 beams is within 15 % of the best map at the default depth, no beams beating it by 25-80 % there, and the best arm at `-max-bounce 32`; the knee rule trailed it by 1.5-3.5x, but wins in dense bounded media such as `gallery_rain`'s rain — see the beam-budget box under **Mode `J`**. Since 0.436.8 `auto` measures its knee along the scene's cameras' own rays for an unbounded medium's beams (chords of the beams' box for a bounded medium's, where they do better), which lands an unbounded haze's map where the fixed one is: check_haze_domain's `still` 19 k beams and relRMSE 0.015, against 125 k and 0.027 by the chords and 0.016 at 1000 beams. |
| `-jsurf` / `-jmerge-surf` | **Mode `J` only: turn on the SECOND merge kind — the surface point×point merges mode `U` (VCM) exists to provide.** With it, one mode runs BDPT connections, beam×ray merges in the media *and* vertex merges on the surfaces, all under a single balance heuristic — a strict superset of what mode `D`, mode `J` alone or mode `U` does. The same light subpaths that deposit the beam map also deposit surface photons at every non-delta surface vertex; each camera surface vertex then gathers them within `-jsurf-radius`. Independent of the beams in both directions: a **media-free** scene gets surface merges and no beams (mode `J` says so and carries on), a pure-fog scene beams and no surface photons, and a scene with both gets both under one denominator — which is the point, since a camera path that crosses a cloud and lands on a wall is competed for by all three techniques. **On by default on the CPU since 0.260.0** (`-nojsurf` is the opt-out; gate 3 green: X −0.86 % / Y −0.27 % / Z +0.12 % mean, per-pixel medians within 0.1 %). **On the GPU too since 0.263.1**: the device gathers point merges per camera vertex (`dSurfMergeAt`), its weight carries both merge kinds, and the merging kernel is selected for either kind — so both backends render the same three-technique estimator. Validated against a 3.1 M-spp mode-`R` reference: the merge half matches the CPU's to a median ratio of 0.9998, the full render to −0.7 / −0.4 / +0.6 % of ground truth. See **UPBP-VM**. |
| `-nojsurf` / `-no-jsurf` | Turn mode `J`'s surface point merges off — the opt-out since 0.260.0 (they are on by default). Since 0.263.0 they run on the GPU too, so this no longer has anything to do with picking a backend: both render the same three-technique estimator, and this flag simply drops the third one. |
| `-jsurf-radius <r>` | **Starting** gather-disc radius `r_s` for `-jsurf`, in world units. **Implies `-jsurf`.** A scene can set its own with `render { jsurf_radius <r> }` (0.386.0), which this flag overrides; an open scene needs one, because the default below scales with the whole scene (`gallery_rain`: 0.65 m, which at 320x180 ran mode J at 2.5 s/spp and blurred the gold gyroid's interior +40 % against mode R). Default (`0` / omitted) is the same `-pmradius` / `-pmradiusfrac` radius modes `M`/`S`/`U` use, deliberately, so that `-mode J -jsurf` against `-mode U` compares *estimators* and not radii. **Shrinks per light-side epoch** (0.258.0) on Georgiev/SmallVCM's schedule `r_e = r · (e+1)^((alpha−1)/2)` under the same **`-vcmalpha`** mode `U` uses — mode `J`'s refresh epoch is its analogue of a VCM iteration. That schedule is what makes the point merges **consistent**: a merge estimator's bias is `O(r²)`, so a radius held still is a bias floor no amount of sampling gets under. Measured on `_cornell_diffuse` at 1024 spp against an 8192 spp mode-`D` reference, with `r` pinned: **−0.11 %** energy bias at `r=0.005`, **−0.45 %** at `0.0173`, **−0.52 %** at `0.035` — monotone in `r` and heading for zero, i.e. the `O(r²)` floor and not an error in the weight. Since the render reports the plain **mean** of its epochs, the total bias is the Cesàro mean of the per-epoch biases and vanishes with them; consistency needs no weighted average. Epoch 0 uses `r` exactly, so a single-epoch render is unchanged. **Light trapped in a gap under a slab** (a lamp or glowing face a few millimetres under it) leaks through the merges: a merge on the slab's top takes the photons of the floor a millimetre under it, and one on the floor at the gap's mouth reaches under the slab, so `scenes/_gap_leak.ftsl` reads mode J a hundred times and more over mode B (mode U alike; known-issues J-THIN-GAP-LEAK). Render such a scene in mode D, or B. |
| `-jsurf-count <n>` | Ceiling on the number of **stored surface photons** for `-jsurf` — the point-merge counterpart of `-beamcount`, and a *memory* bound rather than a quality target. Default **`4e6`** (~510 MB; a surface photon plus its MIS record is 128 B). Takes scientific notation the way `-beamcount` does. **Implies `-jsurf`.** Applied as a **downward-only** clamp on the light-subpath count, *after* the beam knee has had its say — the asymmetry is deliberate: the beam map's radius **adapts** to its budget, so undershooting it is a measured bias (a few per cent; the analytic slab gave +6.4 % but a twelve-seed sweep on `_fog_thick` gives −3.8 %, so take the size and not the sign — see the `-beamk` note), whereas the surface radius follows its own schedule and a larger map costs only memory. On a **media-free** scene, where the beam pilot measures nothing and so never lowers the subpath count, the light pass is instead sized at **one subpath per pixel** (mode `U`'s convention) and this ceiling caps the result; without it the inert `-n` default asked for 7.3 M photons / 930 MB and failed the allocation. `0` = unbounded, at your own risk. |
| `-jhostlight` (alias `-jhost-light`) | Mode `J`, **GPU only**: keep the surface light side on the **host**, redrawn once per epoch, which is what it did before 0.272.0. The default since then is to trace and grid `-jsurf`'s surface photon map **on the device**, redrawn **every few samples** (`FTRACE_JDEVLIGHT` below) — measured at **11.2x less whole-frame variance at equal wall clock** on a surfaces-only scene (`scenes/_caustic_box.ftsl`, 6 seeds, interleaved, sample counts matched by measurement), with the bias unmoved. It is the *frequency* that buys this, not speed: the light pass is only ~4 % of a mode-`J` render, but on the host it costs 27 ms a realization, which caps a 90 s render long before mode `U`'s ~8500. On the device it is free — a media scene fits 88 rebuilds inside a 25 s frame with `host gaps 0.0 s`. **Where it does nothing:** a scene with participating media, because there the *beam* merges dominate and the beam map is still host-traced per epoch (measured 0.96x, i.e. no change). **Since 0.272.3 it also restores the host BEAM BVH.** Mode `J` on the GPU now builds the photon-beam tree on the device as an LBVH and the host skips its own SAH build entirely — measured on `scenes/_fog_thick.ftsl` at **4.3 ms against ~220 ms**, which makes a light-side realization 2.7x cheaper and buys **1.85x more realizations at unchanged samples** (8–9 -> 14–17 in 25 s) for **0.719x the whole-frame variance**, exactly the 0.735x the measured `N^-0.51` fit predicts. It scales: 7 667 722 sub-beams in **27.7 ms**, where the host SAH builder needs seconds. Unbiased — with `-beamfreeze` pinning both arms to the same beams the means agree to **-0.028 % +- 0.017 %** and the median per-pixel difference is **exactly zero**. The two halves of the light side share one flag because they are one decision; there is no way to move only one of them. Use this to reproduce pre-0.272.x output or to measure what the device light side is worth. |
| `-beamfreeze` (alias `-lightfreeze`) | Modes `J` and `M`: build the light-side cache **once** for the whole render, which is how mode `J` behaved before 0.247.0 and mode `M` before 0.252.0. By default neither does, and the reason is worth stating because it changes what "converged" means. Their error has two halves: a camera-side half that `-spp` averages away, and a light-side half **frozen into the cache** — every camera sample gathers from that same realization, so no amount of `-spp` touches it. A frozen render therefore stops at a **noise floor** that gets *more* conspicuous as the render proceeds, because the camera grain that had been masking it falls away and leaves the frozen pattern standing as apparent structure. Mode `J` freezes its **beam map**; mode `M` freezes its **photon map, caustic map and beam map**. Measured, mode `J`, on `scenes/_fog_thick.ftsl` (`-r 64 -max-bounce 8 -n 256 -beamk 1 -time 60`, whole-frame energy vs a converged mode-`R` reference, eight independent `-seed`s): frozen gives **s.d. 31.6 %**, spanning 0.75–1.63; refreshing gives **s.d. 2.4 %**, spanning 0.96–1.03 — a **13× tighter** result at the same `-n` and the same wall clock, for ~10 % fewer samples. Measured, mode `M`, on `scenes/gallery_rain.ftsl`: frozen, the scene's `phase rainbow` rain lays **saturated coloured bars** down the rain shaft and across the cloud (half the rain's chords are unavoidably monochromatic — a rainbow scatter is wavelength-dependent, so the beam must drop its spectral bundle, and a beam is a *line*, so one single-λ deposit is a streak rather than a speck); refreshed, they land somewhere new each realization and average back to white, beating the frozen render's chroma on every metric at **1/5 the samples**. Use this flag to reproduce pre-refresh output (it is bit-identical to it, verified by md5 against the 0.252.0 binary on the shared/GPU route) or to measure what the refresh is worth. It is not otherwise a good idea. **One case where it *is* a good idea: a mode-`J` flyby.** Since 0.271.0 a multi-camera mode-`J` batch under this flag traces the light side **once** and every later camera reuses it — the map is view-independent, and because the light pass seeds per absolute subpath index under a fixed salt, retracing it per camera would reproduce it bit-for-bit anyway. So the frames are **identical** to what they were (verified with `cmp` on `scenes/_jfly.ftsl` at two map sizes), and a 3-camera batch of that scene ran **86.2 s → 58.0 s**; the saving per skipped frame is exactly the *"N beams from M light subpaths in T"* time mode `J` prints. Without the flag each camera keeps its own refreshing light side, since there is then no one realization to share. |
| `-beamrefresh <frac>` (alias `-lightrefresh`) | Share of a mode-`J`/`M` render's wall clock spent rebuilding the light side (default `0.10`; **`0.30` since 0.272.4 for a mode-`J` render whose light side is on the device**, because a realization there costs about a third of what it did — measured 1.56x less whole-frame variance at 0.30 than 0.10 on `scenes/_fog_thick.ftsl`, with 0.60 *worse* than 0.30, so the optimum is interior. Mode `M` and CPU mode `J` keep 0.10: neither gets the device beam tree, so a realization still costs them the full host SAH build and their balance point has not moved. An explicit value always wins). `0` means `-beamfreeze`. **Modes `J` and `M` at a fixed `-spp` measure the share in work counts instead of seconds** (CPU mode `J` since 0.434.21, mode `M` since 0.434.23, GPU mode `J` since 0.438.0: vertices traced, connections, beams, photons and photon-map candidates weighed, each map's build; on the GPU the camera pass counts its own and each device call adds a fixed cost to the light side, and under `-jsurf` each device surface realization covers a block of samples the counts set), so their epochs, and their images, are the same on every run and at any `-t`; a `-time`/`-noise`/`-forever` budget keeps the clock. The render is split into epochs; between them the light side is re-traced under a fresh salt and the epochs' films are averaged, so the light-side noise falls as `1/√epochs` alongside the camera noise instead of standing still. It is affordable because of an asymmetry measured under UPBP-CONV — the *gather* dominates both modes, while the whole light side is only ~2.6 % of a mode-`J` render and ~0.35 % of a mode-`M` one — so decorrelation is nearly free (mode `M` on `gallery_rain` averages 3 realizations in 180 s, ~15 in 900 s). The epoch length adapts to the **measured** per-epoch overhead rather than a fixed time, which matters because that overhead — the light trace, the beam map, the device call's setup — differs by orders of magnitude between scenes: one whose realizations are dear stretches its epochs out (degrading gracefully toward `-beamfreeze`) while a cheap one refreshes every second or so. (The scene itself stays on the GPU for all of a frame's epochs since 0.392.0; before, it was re-uploaded every epoch, 1.6 s on `gallery_rain`.) Camera samples continue across epoch boundaries via the same absolute-sample-index mechanism `-resume` uses, so nothing is re-drawn and the reported spp is the true total. Mode `M` additionally **pins its gather radii** to what epoch 0 chose, so every epoch is the same (finite-radius, therefore biased) estimator and averaging them is plain variance reduction rather than a mixture of slightly different estimators. Since 0.253.0 that applies on the **GPU** route as well, which is the one a plain fixed-`-spp` single-camera render takes. Two things never refresh: the **multi-camera / flyby** path, where the whole point is to amortise one map across many frames (and where refreshing would also hand consecutive frames different realizations, i.e. flicker rather than convergence); and any render using **`-savemap` / `-loadmap`**, since a saved map has to be the one that was actually gathered from and a loaded one is a stored realization with nothing left to re-trace. Since 0.271.1 a mode-`J` render that actually refreshed prints a **`[jstats]`** line itemising where the light-side budget went — subpath trace, beam BVH, surface grid, gather, and an upper bound on per-epoch setup — which is how you tell whether raising this knob can still buy realizations on your scene. (It usually cannot: an epoch cannot be shorter than one GPU chunk, and those retarget to ~0.15 s.) |
| `-beamepochs <K>`, `spp` or `off` (alias `-lightepochs`) | Mode `J`: run the light-side refresh in **K epochs of a fixed share of the samples** (the `-spp` split K ways), epoch *e* drawing the realization of salt *e*, instead of in epochs paced by the wall clock. The light side is view-independent, so **every frame of a flyby then averages the same K realizations**: the light-side noise (mode `J`'s beam streaks, its caustic photons) holds still in the world from frame to frame instead of flickering, while each frame still averages K of them. The wall-clock refresh cannot do this — how many epochs fit, and so which realizations a frame gets, depends on how fast that frame rendered — and `-beamfreeze`, which can, is K = 1: on `gallery_rain` one realization of the rain shaft is a few thousand saturated single-wavelength streaks, a static rainbow-barred curtain. Measured there at 64 spp after `-oidn -denoise` (RMS difference between two independent renders of one frame, display 0–255, 4×4 downsample): the curtain moves **7.4** with the wall-clock refresh, **4.6** at 256 spp, and **2.3** with the light side held still. While it is on, the device redraws its surface photons every sample, salted by the sample's absolute index, so they land on the same samples in every frame. Needs a fixed `-spp` (ignored, with a note, under `-time`/`-noise`/`-forever` or `-beamfreeze`). **`spp` asks for one realization per sample, and it is what every frame of a flight (a `camera_path`/`curve`/orbit flyby) gets when the flag is absent** — also a frame re-rendered alone with `-frames`, so it matches its neighbours; `off` keeps the refresh by `-beamrefresh`'s share (of the render's counted work at a fixed `-spp`; of the wall clock under a budget). One per sample is the right K: a realization is the scene's knee-sized beam map, about 14 000 beams on `gallery_rain`, so a frame that averages only a few of them shows every beam as its own streak — on `gallery_rain`'s `fly` frame 9 (64 spp, 1280×720, `-oidn -denoise`) the cloud and rain are criss-crossed with coloured streaks at K = 8 and smooth at K = 64 (luma RMSE over the cloud against a render with 16× the beams: 0.236 at K = 8, 0.071 at K = 64). A flight frame given an explicit K below its sample count gets a note saying so. **Each realization is traced and built once and kept for the whole batch** (while an eighth of physical memory holds them: ~47 MB each on `gallery_rain`, so its 64 take ~3 GB), since every frame renders the same ones — a frame rendered inside the batch is bit-identical to the same frame rendered alone, wherever the cap below does not bind — and the scene stays on the GPU for the whole batch too, so after the first frame an epoch costs only the device call's setup (~0.2 s there). **`spp` is capped** so the light side stays within `-beamrefresh`'s share of the frame: what an epoch and a sample cost is counted on the first frame's first sample (work units, as `-beamrefresh` counts them; the one-time budget pilot left out), each realization's build is spread over the whole flight, the largest K within the share is settled once for the batch, and a line says when it binds (K = 8 of 16 on a 64×36 test frame, none at 1280×720) — pass the K it prints to keep a resumed run, which starts part-way and cannot count that first sample, on the same realizations. On the CPU (or with `-jhostlight`) a realization also carries the host SAH beam tree, which runs from a fifth of a second to seconds to build on a large map and is what the cap then weighs. The epochs are laid over the frame's **absolute** samples — with T the frame's total (what `-resume` loaded plus what it adds), sample *n* belongs to epoch ⌊*n* / ⌈T/K⌉⌋ — so a frame stopped and resumed to the same total draws the same light-side realizations as a straight render of it, and as every other frame (its pixels are not bit-identical to the straight render's, as a resumed mode `R`, `W` or `D` render's are) |
| `-beams-order <n>` / `-beamorder <n>` | Cap the **scattering order** the mode-`M` beam map carries. `0` (default) = unlimited, bounded only by `-bounces`. Before 0.199.0 there was no choice: the depositing photon crossed every medium straight, its extinction was booked as absorbed and only the *unscattered* in-scatter was ever paid back, so anything that scattered twice was deleted — in an optically thick, high-albedo medium that is most of the light, and the volume came out far too dark and far too saturated (multiple scattering is what makes a cloud white). The photon now runs plain **analog** transport under `-beams` and deposits one long beam **per chord between scattering events**, chord *k+1* carrying *k*-times-scattered flux, which makes the gather an unbiased estimator of the *full* volumetric transport. `-beams-order 1` (alias `-beams-single` / `-beams-ss`) restores the pre-0.199.0 single-scatter path **bit-identically** — worth having, because dropping the multiply-scattered veil does make a rainbow crisper, and because it is a free regression lever. |
| `-import-specular layered\|mix\|off` | How an imported **glTF dielectric** (`metallic < 0.5`) carries the specular lobe glTF gives it (F0 = `((n-1)/(n+1))^2`, 4 % at the default ior 1.5, modulated by the material's roughness map). **`layered`** (default since 0.371.0) is glTF's own dielectric: a Fresnel interface over the diffuse body, so the lobe **ramps toward grazing incidence**, with no light bouncing back down under the coat (`scatter none`), so the base colour renders as authored. Measured on the Alice2 GLB: 1.005 × the brightness of `mix` over the frame, at the same render time. **`mix`** is the 0.316.0 form: an uncoloured glossy lobe at constant weight F0 over the body, the same energy at normal incidence but no angular ramp. **`off`** is the pre-0.316.0 flat `diffuse` import. Metals are unaffected by all three. History: 0.317.0 documented `layered` as the default but a boolean folded it into `mix` until 0.367.3, whose `layered` then rendered a third darker because it used the varnish model (an internal bounce glTF does not have); see `known-issues.md`, GLTF-LAYERED-DEFAULT. |
| `-import-metal mix\|mean` | How an imported glTF material reads a **metallicRoughness map's metalness**, which glTF defines PER TEXEL while a material here is one BSDF, for every mesh that does not choose for itself: a mesh block's `import_metal mix\|mean` (FTSL, 0.382.0) wins over this flag. **`mean`** (default) types the whole material by the map's mean, as every version before 0.339.0 did. **`mix`** honours the map: the body becomes two lobes -- a glossy metal tinted by the base colour (by the base-colour *texture*, per texel, since 0.367.2; before that the metal lobe of a textured material rendered white), and the dielectric -- chosen per texel by the metalness. Under the default `-import-specular layered` the pair sits inside the coat -- so a metal texel also wears the coat's 4 % white film, which glTF's metal does not have (a few percent of saturation; one level of compound is all the resolvers unwrap); under `-import-specular mix` the pair takes the place of the dielectric's 4 % lobe (a two-child mix has one weight slot, and metal-vs-dielectric is the bigger error). Either way it stays one level of compound and still runs on the GPU. It is opt-in because the exports it changes are AI-generator assets whose metalness is a mid-grey nobody intended physically: Alice's map has a mean of 0.281 and a **maximum of 0.612**, so nothing in it is metal, yet honouring it to the letter makes her dress visibly metallic. When a map is part metal and the flag is off, the loader says so -- once per map -- explains the trade-off, and gives a verdict for that model from a heuristic on the map itself (0.368.1): a **clean** map (under 10 % of its texels between 0.15 and 0.85, the rest clearly metal or clearly not -- an intentional mask such as sequins or trim) means you probably want `mix`; a **murky** one (30 % or more -- generator noise) means the default is probably right; anything between says to compare both. The verdict only advises: the default does not change. With the flag on, the same verdict is printed beside the confirmation |
| `-sunnee` (alias `-sun-nee`) | Mode `M` with `-beams`: estimate the sun's **single-scatter** (order-1) contribution in every medium by **next-event estimation along the camera ray** instead of gathering it from stored photon beams. The direct-sun chords (order 1, born on a `light sun`, no surface interaction before the chord) are **erased from the beam map** at build time so nothing is counted twice; everything else -- bounced order-1 light, env-lit chords, order >= 2 -- stays as beams. This is the fix for **beam streaks / shafts in backlit media**: a collimated light through a thin medium is a handful of long coherent beams per pixel, and no realization count smooths that below the kernel's own bias, while the march is a per-pixel integral with no beams in it (64 jittered steps per medium span, a shadow ray and ratio-tracked transmittance to the sun from each). Colour is folded exactly as the beams' would have been (an achromatic medium takes the sun's CIE integral, a `phase rainbow` medium its bow table), so the rain's rainbow is deterministic in colour. **Refuses a `-loadmap` file traced before 0.312.0** (its chords carry no provenance) and says so; retrace the map. Works on both backends. Measured on gallery_rain's backlit frame (320x180, spp 32): energy parity within 1 % per ROI, the frame **faster** (142 s against 163 s -- the erased chords were 44.6 % of the map and every probe walked them), the cloud's structure error 14.05 -> 10.50; combined with the volcache (order >= 2 cached) 76 s and 8.61, and at 128 spp the shafts fanning through the rain are simply gone (`known-issues.md`, "-sunnee"). What remains as beams is the sky-lit order-1 population. |
| `-volcache [res\|off]` | Mode `M` with `-beams` (0.315.0; the FTRACE_VOLCACHE* environment variables it replaces are still honoured): route every **order >= 2** photon-beam chord into a per-medium **spherical-harmonic fluence grid** (`res`^3 per medium, default `48`) at map-build time and erase it from the beam map, so the gather walks only the order-1 remainder and marches the cached field instead -- on both backends. Measured 64 % faster and energy-correct to 0.2-0.4 % on thick media; on gallery_rain the cache holds the multiply-scattered cloud light as a smooth field where the beams painted it as streaks. With `-sunnee` the two together leave only sky-lit order-1 chords as beams. Directional bins (l <= 2) are on for any `g != 0` medium since 0.311.0 -- a scalar cache is 7 % dark on a backlit cloud -- and a `phase rainbow` medium caches through its bow kernel. |
| `-volcache-sh auto\|on\|off` | The cache's angular reconstruction: `auto` (default) uses the l <= 2 bins whenever the medium's `g != 0`, `on` forces them, `off` forces the scalar l = 0 reconstruction (9x smaller, and adequate only for diffusely lit enclosures -- see known-issues, "ANISOTROPIC MEDIA"). |
| `-beams-minorder <n>` | Discard beam chords **below** scattering order `n` at deposit time (default `0` = keep all). Unlike `-beams-order`, which caps further scattering and therefore changes the photon paths, this changes only what is **stored**, so transport is untouched and the omitted energy is simply absent. **Thick media only:** on `_fog_thick` (`sigma_t 20`) order-1 carries 0.4 % of the gathered energy while costing ~17 % of the gather work, and `-beams-minorder 2` measures a **0.24 %** drop in mean radiance; but at `sigma_t 0.6` order-1 carries **50.8 %** and the same flag would halve the image. Check `FTRACE_BEAM_DIAG=1`'s energy line for your scene before using it. |
| `-beams-single` / `-beams-ss` | Shorthand for `-beams-order 1`. |
| `-beamblur <frac>` | Mode-`M` beam kernel half-width, as a fraction of **each medium's own measured mean free path** (default `0.01`). This is the volume estimate's quality knob: larger blurs more beams together (smoother, softer, and slower, since it inflates every sub-beam AABB), smaller keeps the volume crisp at more noise. Per medium, because a scene can hold a dense cloud and a thin rain curtain at once and one radius is simultaneously too blurry for one and too noisy for the other. The mean free path is *measured off the beam map itself* — every stored beam is a sampled free-flight chord, so `mfp = total chord length / chord count` needs no scene access, no wavelength choice, and handles a heterogeneous cloud exactly. **Why the radius is not chosen to hit a sample count (it was, before 0.201.0):** the old rule solved `r = K·A/(2πS)` for a fixed `-beamk`, and total beam length `S` grows with the photon count, so `r ∝ 1/n` — every extra photon bought a *smaller kernel* rather than more samples, and the gather averaged the same `K` monochromatic beams however much you spent. That is a hard colour-noise floor neither `-n` nor `-spp` can move, and it was the cause of the "iridescent" `gallery_rain` cloud. The bias it was buying does not exist either: the `_beams_ms` mode-M-vs-mode-D invariant moves by under one point across a **1000×** radius sweep. **Do not reach for this as a speed knob** — measured on `gallery_rain` at 0.210.0 (one banked `-savemap` re-gathered at four radii through `-loadmap`, so only the kernel moves): gathered beams is **linear** in the radius, not quadratic (8534.6 / 4263.2 / 2125.8 / 1080.1 at `0.01` / `0.005` / `0.0025` / `0.00125`), and gather time falls only *sub*-linearly in that (8× fewer beams bought 4.3× less time) because the split is `-beamsplitmax`-saturated at every radius, so the BVH barely shrinks and you pay near-full traversal for fewer samples. Worse, the noise a small radius adds is **not** `-spp`-reducible: `0.00125` at `-spp 16` finished in *less* wall time than `0.01` at `-spp 4` and was still much grainier (cloud speckle 1.925 vs 1.094), and fitting `speckle² = s₀² + k/spp` gives an **irreducible floor `s₀ ≈ 1.67`**. The beam map is traced once and is view-independent, so extra spp re-gather the *same* beams; the radius fixes how many beams are averaged per gather point, which makes that error a fixed function of the beam set rather than something resampled per sample. Nor is there a free lunch in trading it against `-n`: gathered beams `G` sets *both* the cost (`t ≈ 0.73 + 6.21e-4·G` min/spp on that scene, the beam BVH being pinned identical by `-beamsplitmax`) and the floor (`∝ 1/√G`), so raising `-n` while cutting `-beamblur` to hold `G` constant holds the *cost* constant too — measured at `-n 800M`, `G = 6325.7`, within 1.5% of prediction. What extra `-n` does buy, at equal cost, is **decorrelation**: many more, much shorter, independent chords, which attacks the long *streaks* (neighbouring pixels re-gathering one long chord) rather than the per-gather-point floor. **Per medium (since 0.309.0):** a medium block may carry `beam_blur <frac>` to override this fraction for that medium alone — a soft haze can take a kernel several times wider than a crisp cloud, and the extra gather cost lands only there; see `FTSL.md` §medium. **Mode `J` is different (measured 0.386.2):** it redraws its light side every realization, sized to the `-beamk` knee, so a smaller radius traces proportionally more light subpaths instead of gathering fewer beams. On `gallery_rain`, `0.0025` against `0.01` cost 7 % more time and left the cloud and rain *less* noisy (media noise × √spp 1.11 against 1.24 per pixel, 0.24 against 0.42 over 8 px blocks), and it shrinks mode `J`'s O(r) boundary bias with the radius (known-issues.md, UPBP-BEAM-RADIUS). `-n` sets the floor: once it caps the light subpaths, `-beamk` widens the radius again. **Since 0.434.0 mode `J`'s kernel only *starts* at this radius:** each light-side epoch `e` shrinks it to `r·(e+1)^(α−1)` under `-vcmalpha` (progressive photon beams' schedule for a 1D kernel), so the O(r) bias falls as the render's epochs accumulate instead of staying a floor; `-vcmalpha 1` holds it still. |
| `-beamk <K>` | Mode-`M` **floor** on the beam gather population: the minimum number of photon beams a camera segment should collect (default `32`). Not a target — `buildAuto` probes the count at the `-beamblur` radii and scales them **up only** if a segment would gather fewer, which is what stops a very sparse map rendering as individual resolvable streaks. It never scales them down; see `-beamblur` for why that direction is the trap. In mode `J` the same floor belongs to the `-jbeams auto` rule, and giving `-beamk` selects that rule (0.435.0; the default fixed map has no floor). |
| `-beamsinmin <v>` | Lower bound on the `sin θ` of a mode-`J` beam × ray merge — the angle between the camera ray and the beam (default `0`, the literal, unbounded estimator, since 0.386.1; it was `0.3`). The merge kernel carries a `1/sin θ` Jacobian that is unbounded as the two become parallel, and a bound caps those contributions. **The bound is biased low**: wherever it binds, the estimate is scaled by `sin θ / v`, and no other technique picks up the difference. Measured with paired seeds on the GPU at equal samples, `0.3` cost **−0.54 %** of the image mean on `_fog_cornell` (depth 8) for no noise gain, and **−1.0 %** on `_fog_thick` for ~6 % less variance. Its original measurement put the bias below resolution, under a larger error since fixed (known-issues.md, J-FOGCORNELL). Use it only when a few grazing-merge fireflies matter more than that bias. Values approaching `1` remove the Jacobian altogether and darken badly (`1.0` reads −12 %).
| `-jdispwin <nm>` | Modes `J` (0.386.2) and `U` (0.433.0): the **spectral window** a merge uses after the camera path met an event whose *direction* depends on wavelength, so the path exists only at the camera's wavelength λ_c. That means a grating's non-zero diffraction order, and, with `-jdispall`, dispersive refraction and a real lens. A beam or photon within the window of λ_c counts, coloured at λ_c; a beam folded to its emitter's spectrum is read at λ_c exactly. Default `10` nm: narrower is less biased (the error is O(width)) and noisier (the windowed beams' noise grows as the band over the width). Merges seen through a grating resolve its spectrum this way instead of reading the light at the beams' own wavelengths along a direction only λ_c took. |
| `-jdispall` | Modes `J` (0.386.2) and `U` (0.433.0): open that window after **dispersive refraction** (glass whose index varies over the band) and for a **real lens** too, so merges seen through them resolve chromatic dispersion exactly. Off by default. Their dispersion is small, so without it a merge keeps the λ_c direction and re-expresses only their colour (Fresnel, the lens weight), a chromatic blur of a pixel or so. With it, every merge through such glass pays the window's noise. |
| `-beamareaslack <f>` | Mode-`M` cost ceiling on the beam kernel (default `1.0`). The kernel inflates every sub-beam's AABB, and a camera ray's cost is proportional to the total box area it must enter, so the per-medium radii are capped at the largest uniform scale whose inflation grows that area by at most `f` over the tight (`r = 0`) area — solved in closed form, since the area is exactly quadratic in the scale. Applied after the `-beamk` floor, so it wins. |
| `-beamradius <r>` | Mode-`M` beam kernel half-width in world units, one value for **every** medium, overriding `-beamblur` / `-beamk` / `-beamareaslack`. Default is automatic (per medium). **Do not set this to the photon-map gather radius**: a beam is a 1-D object blurred in 1-D, so the gathered population grows *linearly* in `r` (and in total stored beam length) rather than as `r²` — at the surface map's radius an ordinary fog box collects tens of thousands of beams per ray and the render never finishes. The automatic size is smaller by orders of magnitude. |
| `-beamcount <n>` | **Ceiling** on stored beams (default `1000000`; `0` = unlimited; accepts `2e6` form). **The two modes meet it differently.** Mode `M` meets it by *thinning* with the Russian roulette described below. Mode `J` cannot — the roulette rescales power correctly but leaves each beam a survival probability that mode `J`'s MIS weights would have to divide by and cannot recover — so since 0.242.0 mode `J` meets it by tracing **fewer light subpaths**, sized by a discarded pilot, and there the enforced budget is `min(this ceiling, ½ × the scene's -beamk knee)`; an explicit `-n` turns the whole budget off. (Before 0.242.0 it had no effect in mode `J` at all, and the map was sized by `-n` alone.) A ceiling, not a quota: the pass keeps every beam it generates until it reaches this number, so a scene whose media are small and bounded (a rain box inside a large hall) legitimately stores far fewer, and that is not a fault. Beams past the ceiling are dropped by Russian roulette with the survivors' power rescaled, so the estimate is unbiased either way. A beam lights a whole chord rather than a point, so far fewer beams than photons are needed — and beams are additionally split for BVH quality (see `-beamsplitmax`). Raising it buys **lower noise, at unchanged sharpness** — since 0.201.0 the kernel radius is a physical scale that does not move with the stored count, so more beams means more samples under the same kernel. (Before 0.201.0 it was the other way round: the radius shrank to keep `-beamk` on target, so `-beamcount` traded sharpness against time and did nothing for noise.) Since 0.196.0 the cost of raising it is much flatter than it was: the split now shrinks with the radius, so a denser map no longer means proportionally slower traversal. Since 0.199.1, if the map does not fit in RAM ftrace says so by name — `out of memory allocating the photon-beam map: N x B B = X GiB. Lower -beamcount` — instead of the old bare `error: bad allocation` that left you bisecting `-n` by hand. In mode `J` this is the `-jbeams auto` rule's ceiling, and giving it selects that rule (0.435.0). |
 **Fireflies in media on the GPU? Whether `-beamcount` or `-spp` is the better spend is SCENE-DEPENDENT — measure, do not assume.** Two media scenes, each at matched wall clock, two seeds, scene-linear percentiles: on `_fog_thick` (sigma_t 20) raising `-beamcount` wins, p99 **1.20** against `-spp`'s **3.44**; on `_beams_ms` (sigma_t 6) it is the reverse and by a wider margin, `-beamcount` leaving the tail untouched at p99 **10.56** while `-spp` halves it to **4.26**. Optical depth does not predict which — `_beams_ms` is the thinner medium and has the heavier baseline tail — and neither does beams-gathered-per-probe, which rises comparably on both (7.6x and 16x). The distinction is where the fireflies come from: if the beam estimate is starved, beams help; if the variance is camera-side, only samples do. **Diagnose it** by rendering two seeds at each setting and comparing the p99 of their difference — see `known-issues.md` -> GPU-BEAM-TAIL for the rig. |
| `-beamsplitmax <n>` | Ceiling on **sub-beams after the BVH split** (default `8000000`). It was lowered to `4000000` in 0.290.x on a measured 6.7-15.3 % timing win, then **restored to `8000000` in 0.293.0** when v0.292.x parallelised the BVH build and inverted the trade: the 4 M cap existed only to dodge a build cost that then fell ~3x, and dodging it now costs more traversal than it saves. Paired, same seed: at beamcount 1 M, 8 M wins by 0.42 and 0.59 s; at beamcount 2 M it wins by ~2.7-4.1 s (8-12 %), the gap growing with beam density because a denser beam set makes the cap bind harder. Accuracy is unaffected either way (paired three-seed test, none significant against a 5.3 % seed-to-seed spread). See `known-issues.md` for the full arc. |
| `-beamsplit <len>` | Pin a **uniform** split length instead of the per-beam rule (expert). Only for measuring the rule against a fixed baseline — the per-beam rule beats any single length, because an axis-aligned beam has a tight box already and wants no split at all while a diagonal one wants many. |
| `-beamspec <n>` | Wavelengths carried by **one stored beam**, `1..4` (default `4`; `1` = the classic monochromatic beam, bit-for-bit). New in 0.202.0. A surface photon is a *point*, so a single spectral sample there reads as grain; a beam is a *line*, so a single sample lays a **saturated coloured streak** down its whole length, which the eye reads as structure. With `-beamspec 4` the beam stores its hero wavelength plus 3 stratified secondaries (`u + i/C` through the same emission CDF) and the gather folds all four into XYZ **from the same chord**. It is nearly free because the gather's cost is almost entirely wavelength-*independent* — geometry, `densityAt`, and the two ratio-tracking transmittance marches are shared; only `sigma_s(λ)`, the phase function and the CIE lookups repeat, measured at ~1.1× gather time. Through 0.256.0 it needed no per-wavelength weight: emission samples with `p(λ) = SPD(λ)/∫SPD`, so `spd/pdf` is independent of λ and every wavelength in the bundle carried identical power — which is also exactly what limited it, since the bundle then survived exactly **one** transport iteration and collapsed to a plain monochromatic beam at any wavelength-dependent event. **Since 0.257.0 the record carries a per-member weight** (`float wS[3]`), so the members may differ in power and the bundle *survives* a λ-dependent event instead of dying at it: the running ratio `f(λ_i)/f(λ_hero)` is multiplied into `wS[i]` exactly as the achromatic fold multiplies its 12 quadrature bins — one evaluation loop fills both, because they are the same quantity on two grids — and the gather scales member `i` by `wS[i]`. What still retires the bundle is only wavelength-**divergence**: dispersion, gratings, thin film / multilayer, fluorescence, hair, GRIN, glass absorption (whose `absorb` is a single scalar the gather re-applies to every member) and a scatter in a chromatic medium. Mere wavelength-*dependence* — a diffuse albedo, the case that used to kill nearly all of them — no longer does. Coverage on `gallery_rain`'s rain curtain rose **36.2 % → 75.1 %** under mode `J`; see `-beamachro` for the shared verdict function and the measured error table. This widened the on-disk record, so a `-savemap` file written by 0.257.0 or later is `FTPMP08`; an older bundle reads back with every `wS` at 1, which is exactly what it meant. The whole feature still switches off in any scene where a medium's extinction is chromatic, since the shared transmittance march would otherwise hand a secondary the hero's attenuation. Measured on the isolated rain scene: **−8.5 % chroma texture, −4.1 % luma texture** with the mode-M-vs-mode-D invariant unmoved. **Applies to mode `J` since 0.251.0**, which needs one extra step to earn it: mode `J` draws λ from the **scene-wide** emission sampler before it picks an emitter, so its `β` carries `spd_em(λ)/p_comb(λ)` and its wavelengths would *not* carry equal power. That ratio is the only λ-dependence in `Le`, so it is divided out in closed form at the subpath's birth and all `C` deposit wavelengths are redrawn from the chosen emitter's own SPD — after which the deposit is arithmetically a mode-`M` photon's and the equal-power bundle is legal unchanged. The subpath's hero wavelength is **replaced**, not kept as a member: it came from the wrong density, and giving it weight `1/C` alongside the others would bias the estimate. In mode `J` the mechanism therefore does something for the beam's *power* as well as its colour, and so helps even at `-beamspec 1`. Set `1` only to reproduce pre-0.202.0 output. |
| `-beamachro on\|off\|all` | Fold a provably **wavelength-independent** stored beam at its emitter's *mean* CIE response instead of at one sampled `CIE(λ)` (default `on`; new in 0.210.0). This is the real fix for the coloured streaking `-beamspec` only dented, and unlike `-beamspec` it *removes* the chromatic variance rather than reducing it — at **zero** gather cost and zero extra record bytes, because the colour folds into the beam's stored XYZ power at map-build time. The argument: emission samples `λ` with `p(λ) ∝ SPD(λ)`, so `spd/pdf` is the same for every `λ`; if nothing since birth depended on `λ`, the estimator's expected colour is exactly `∫CIE·SPD / ∫SPD`, a per-emitter constant. Substituting the constant for the sample is therefore unbiased *and* noiseless. It applies when **three** things hold: the scene's extinction is achromatic (as for `-beamspec`), the path has hit no λ-dependent event since birth, and the beam's own medium has a flat `sigma_s` and a non-rainbow phase. The middle test is where it beats `-beamspec`: a bundle is retired after **one** transport step, but "nothing has diverged" survives every event that is *itself* λ-independent — including a scatter in an achromatic medium — so the fold rides through the hundreds of scatters a bright cloud puts a photon through, where the bundle reached about 1 beam in 278. The third test is per **medium**, not per scene, so a scene holding an achromatic cloud *and* a `phase rainbow` rain curtain folds the cloud and leaves the bow's per-wavelength beams alone. The render log reports the coverage it achieved **per medium**, by count and by power (`NN% folded achromatically`, or `achromatic fold n/a` for a medium the fold structurally cannot serve — beside which `NN% spectrally bundled` reports what `-beamspec` picked up instead, so a two-medium scene shows its cloud folding and its rain bundling on adjacent lines). Measured on `gallery_rain`'s cloud (`albedo 0.9964`, plain HG, scalar density — so every colour in it was noise): 89 % of the cloud's beams fold, and the crop's mean chroma saturation falls **0.0740 → 0.0365** at the same 4 spp. Beams loaded from a `-loadmap` cache written before 0.210.0 do not fold — their emitter is not recoverable from the file, so they re-gather exactly as traced; re-trace to get the fold. **Applies to mode `J` as well since 0.250.0**, and the reasoning that had kept it out is worth stating because it is the tempting wrong answer: a BDPT light subpath's `Le` is `spd(λ)/pdf(λ)` off the **scene-wide** emission sampler, so unlike a photon's it is *not* the same for every `λ` — which appears to rule out `-beamspec` (whose record stores no per-wavelength weight, so its members must carry equal power) but **not** this fold, which needs only `E[β(λ)·CIE(λ)] = E[β(λ)]·cieMean`, an identity that holds for any sampling density. (0.251.0 then got `-beamspec` into mode `J` too, by *converting* `β` to the emitter's own density rather than by weakening the equal-power requirement — see that flag.) Nor does anything on the camera side have to be achromatic: mode `J`'s merge already pairs a camera-λ throughput with a beam-λ colour, so the fold changes only the beam-λ factor and leaves that pairing exactly as it was. Set `off` to reproduce pre-0.210.0 output. **Since 0.255.0 the fold also SURVIVES A DIFFUSE SURFACE** (the *spectral fold*, mode `M`'s CPU tracer; mode `J`'s BDPT light subpaths got the identical rule in 0.257.0 — see the end of this entry), which is what finally cleared the residual coloured bars: instrumenting `gallery_rain` showed **87.8 %** of the beams that failed to fold had lost it to a surface event and only 12.2 % to the chromatic rain, and a diagnostic build that folded 100 % of beams measured the floor at cloud-chroma p99 **560 → 182**. A diffuse albedo is wavelength-*dependent* but not wavelength-*divergent* — every λ still travels the same chord — so instead of surrendering, the fold now carries the running ratio `T(λ) = Πf(λ)/Πf(λ_hero)` and stores `E_λ[CIE(λ)·T(λ)]`, evaluated on a 12-bin **equal-SPD-mass** quadrature per emitter. `T(λ_hero) ≡ 1` and the bin sum is exactly `cieMean`, so a path with no spectral factor is bit-for-bit what it was. It folds only where it *reduces* variance: both second moments are computable in closed form from that quadrature, and the fold is taken only when the folded one is smaller — automatic for a neutral surface (Cauchy–Schwarz), and correctly declined for a saturated one, where the `1/ρ(λ_hero)` it would introduce is a firefly generator. Dispersion, gratings, thin film / multilayer, fluorescence, hair, a `Layered` coat, glass absorption and GRIN still retire it, since there the wavelengths stop sharing a chord at all. **Where the ceiling is (0.255.1):** with the surface case absorbed, an attribution build (`FTRACE_FOLDDIAG=1`, which prints a `[folddiag]` line breaking the non-folding beams down by the event that retired them) measures the cloud at `folded 90.10%, chroma-medium 8.53%, specular 1.35%, decline-diffuse 0.02%`. The variance test is therefore **not** what limits it — it declines 0.02 % of the opportunities — and the residual is transport whose wavelengths genuinely take different directions (a `phase rainbow` scatter, a dispersive surface), where a fold is undefined rather than unprofitable. Those beams are correct single-λ samples whose variance falls with photon count, not a bug. **Since 0.256.0 the fold ALSO HAPPENS AT GATHER TIME** when the beam's own medium has flat coefficients but a chromatic *phase* — the `phase rainbow` rain, which the deposit-time fold structurally cannot serve, because the colour of such a beam is undecidable until the scattering angle is known. Widening the same attribution to that medium showed **83.89 %** of its beams were on a perfectly wavelength-independent path and refused purely for want of an angle. A camera ray crossing the beam *does* know `cosθ`, and if `σ_s`/`σ_t` are flat the phase is the only λ-dependent factor left, so the whole spectral integral ∫ spd(λ)·CIE(λ)·p(cosθ,λ)dλ collapses to a function of one scalar and is tabulated per (emitter, medium) at scene-build time, on the 1 nm grid (**not** the 12-bin quadrature above, which would alias a sharply λ-peaked bow into visible colour steps). The beam then paints the entire bow at its own angle, exactly, with no chromatic variance — the bow gets *sharper* as well as cleaner, because the tabulated integral is what the many monochromatic beams were converging to. Measured on `gallery_rain` at 300 s, high-pass chroma energy in the rain (×1000, the streak-only metric — an ordinary hue-spread metric is meaningless in a ROI that is *supposed* to be multi-hued): **385.12 → 298.12**, and in the cloud 846.45 → 219.55 with both folds on; frame luminance unchanged to <0.5 %. It beats even a *hypothetical* 100 %-successful deposit-time fold on the rain (414.77), which is the point — no deposit-time fold can resolve a rainbow phase at all. Scattering *inside* such a medium still retires the fold (there the wavelengths really do go different ways); only crossing one is folded. **Mode `J` deliberately does NOT get this one**, and the reason is not the tempting theoretical one. The theoretical objection is real — the fold is a Rao-Blackwellisation, exact only when λ appears nowhere else in the term, and mode `J`’s merge carries an MIS weight that is a ratio of path densities, one of which contains the phase function, so the weight is itself a function of λ and leaves a residual Cov(w, CIE·p) — but isolating that residual (bundle suppressed in both arms with `-beamspec 1`, so the fold is the only difference) shows it is below the noise floor: against a 6212-spp mode-`D` reference the folded arm is slightly *better*, rain relative RMSE 0.4157 against 0.4263 at seed 7 and 0.4875 against 0.5033 at seed 11. What actually decides it is that a stored beam cannot be BOTH folded and a `-beamspec` bundle — one record cannot carry an emitter-folded colour and a set of secondary wavelengths — so requesting the fold silently destroys the bundle, and in mode `J` the bundle is worth about four times what the fold is worth (rain 0.2587 / 0.2788 with it, against the numbers above). Mode `M` orders those two the other way round, because there the beam map IS the whole volumetric estimate and removing *all* chromatic variance beats sampling four wavelengths of it, whereas in mode `J` the merge is one MIS-weighted technique among several and its weight stays λ-dependent whatever the colour does. So mode `J` declines the fold at deposit time and keeps its bundles; nothing about its output changed in 0.256.0. Not yet on the **device**: a `-device gpu` mode-`M` render still runs the 0.210.0 all-or-nothing rule, so it folds less and is grainier — the same image in the limit, more variance getting there — and a GPU gather of a CPU-traced map demotes gather-time-folded beams back to `CIE(λ)`, which is unbiased and simply as noisy as pre-0.256.0. **`all` (0.313.0) folds EVERY chord at its emitter's mean, including the wavelength-dependent paths `on` refuses** (a bow scatter, dispersive glass). Why you would: such a chord stored at one hero wavelength is a saturated coloured streak, and because a flyby's map is fixed, that colour is noise no seed count averages away -- on gallery_rain's cloud the chroma noise measured 17.6 levels of which only 4.6 were per-seed; the rest was per-map, from the ~3 % of chords by power that were chromatic, and the chroma denoiser turns it into 10-20 px colour blotches. `all` trades it for a small bias (the tint those few chords really carried, e.g. rainbow light re-scattered by the cloud). The fold happens at map-build time, before the volcache split, so the cache is built from folded colours too; a bow-eligible pair folds through its bow table like any other achromatic chord. Recommended together with `-sunnee` for a flyby. |
| `-camera <sel>` | Pick which camera(s) to render (and thus what `-window`/`-preview` shows). **Without it, a scene renders its still cameras** and not its `camera_path` / `camera_curve` / `orbit` frames: each skipped path is named with its frame count and the flag that renders it (0.383.0; before, every frame of every path rendered too). A scene with no still camera renders its paths. One camera rendered writes `-o` itself, so a plain render of a one-still scene with a flyby now writes `out.png` where it used to write `out_<still>.png` beside the frames. `<sel>` is `all` (every camera, paths included), an exact name (`hero`, `fly137`), a **path base name** (`fly` selects every frame of `camera_curve "fly"` — `fly000..fly143` — while excluding unrelated stills), an index `#N` into the declared cameras (0-based, `#-1` = last), or `near=X,Y,Z` (the camera whose eye is closest to that point). The path-base form renders one whole flyby from a scene that also declares one-off stills; the index / nearest forms aim the live view at one frame of a long `camera_curve` without hunting for its frame name. |
| `-at <seconds>` | The scene time `t` the **still** cameras render at (default 0): what a field or pattern expression reading `t` sees ([Time in expressions](#time-in-expressions-t--at)). A camera path's frame *i* is at *i* / its fps whatever `-at` says. Not `-time`, which is the wall-clock budget. Also the time `-export-mesh` polygonises at (0.479.0) |
| `-frames <A> <B>` | With `-camera <pathbase>`: only the path's frames numbered A..B inclusive, by the number in each frame's name (`-camera fly -frames 642 699` renders fly0642..fly0699), so a stopped flyby resumes at the frame it died on and a long run splits across sessions or machines (0.337.0). A path selected by its base name writes every frame under the frame's own name in the path's directory (`<stem>_<path>/<leaf>_<frame>.png`) **even when only one frame is selected** (0.389.6; before, a one-frame range such as `-frames 1207 1207` wrote `-o` itself, so resuming at a path's last frame missed that frame's checkpoint and could overwrite an unrelated still). To render one frame to `-o` itself, name the frame: `-camera fly1207`. Stills whose names merely share a prefix (`-camera cam` finding `cam1`) also keep `-o`. Selecting nothing is an error naming the path's range, and so is `-frames` without a path named by `-camera`, or on a scene with no cameras (0.383.0; before, it was silently ignored) |
| `-frame-label <text>` | Replaces the frame field of the live window's title (see `-window`), which otherwise reads `frame 556/1208 (fly0555)` for a flight frame (0.389.0). For a tool that renders a sequence one ftrace process per frame and alone knows the frame's place in it: loom's `render_range` passes `frame 12/90` to each frame it renders. |
| `-view EX,EY,EZ/LX,LY,LZ[/FOV]` | Render a brand-new ad-hoc camera (eye → look, optional vertical FOV; `,` and `/` are interchangeable separators) instead of the scene's cameras — a quick way to preview a scene from an arbitrary angle. Works with `-in` scenes and built-in `-scene`s. |
| `-t <threads>` | CPU thread count: the renderers', and since 0.450.30 the scene load's and the photon maps' threaded builds too (`parallel.h`'s `workerCount`) |
| `-rtcores auto\|on\|off` | Mode `R` on the GPU, modes `D` and `J` on the GPU (mode `J`'s camera samples and, since 0.467.7, its device light pass), mode `U`'s light and camera passes (since 0.468.0), the photon passes of modes `M` and `S`, mode `M`'s gather, mode `S`'s visible points and gathers, modes `A`, `B` and `C` (their photons with the splats to the camera) and mode `W` (since 0.472.0, its `-gi` gathers too) trace their rays on an RTX card's **RT cores**, through OptiX, instead of the CUDA BVH walk (GPU-RT-CORES). `auto` (the default) does so for a scene OptiX traces whole -- triangles and instances (`mesh`, `quad`, `mesh_instance`, glTF/OBJ assets, area lights), spheres, isosurfaces, curves and `fur` (tested by the CUDA walk's own intersectors in an intersection program, so they agree with it), hair materials (`opacity` below 1 too), `hide_camera`, gels and half mirrors, moving and deforming geometry under a shutter, patterns reading `cavity` (since 0.470.0; not a hair fibre's opacity or a glowing primitive's emission), gradient-index (GRIN) media bending the rays (since 0.471.0) -- and renders any other scene with the CUDA walk; `on` makes such a scene an error instead; `off` always takes the CUDA walk. The samples are the same and so is the image, but for the odd ray whose hit the hardware's triangle test puts a rounding apart; hair, whose paths bounce off dozens of fibres, agrees in the mean but not sample by sample (`tools/check_rtcores.py`). A run says which it took (`[rtcores] ...`), again whenever that changes; where the card cannot hold the RT cores' stack beside a render but holds its CUDA kernels' smaller local memory (mode `D`'s launches reserve 46 KB a thread against its CUDA kernel's 15, mode `B`'s photon programs 53 against 18: a launch reserves its programs' largest frame beside their stack), `auto` takes the CUDA kernels, saying so (`[vram] the RT cores' stack ... does not fit beside this render`); a failure on the RT cores after the choice renders with the CUDA walk and warns (under `on`, fails). A run that takes the CUDA walk names every reason (`` [rtcores] mode R takes the CUDA walk: a glowing primitive's emission reads `cavity`; a hair material's opacity reads `cavity` ``). The first such render after a new build waits while the driver compiles the programs (about two minutes and up to 9 GB of memory on a 32-thread machine for mode `R`'s, some 20 s each for the photon passes' and the gathers' -- a mode `M` or `S` render, which needs both, about 40 s; it caches them); the first render of a moving scene compiles a second set, for motion, as long again. 3.2 times as fast on `scenes/rtbench_meshes.ftsl` (256 spp at 640x360: 2.26 s against 7.14), and more where the shading is heavier (a glass box in fog 2.0x, at one wavelength 2.3x the speed of 0.453.8). The photon passes (mode `M`'s deposits, the main and the caustic one, and mode `S`'s; `[rtcores] photon passes trace on the RT cores (OptiX)`) run 5.7 times as fast on `rtbench_meshes` (8 M photons: 0.32 s against 1.80 of GPU time), mode `S`'s 4.6 times, `gallery_rain`'s 1.6 (its hair is tested in software); mode `M`'s gather (`[rtcores] gathers trace on the RT cores (OptiX)`), its footprint's probes too, 2.6 times on `gallery_rain` and 1.7 on `rtbench_meshes`. Mode `S`'s visible points and gathers (`[rtcores] visible points and gathers trace on the RT cores (OptiX)`): a session on `rtbench_meshes` 2.3 times as fast with its photon passes (1.08 s of GPU time against 2.45 at 320x180, 8 passes), its gathers 1.3 times (their photon density loop stays on the shader cores). Modes `A`, `B` and `C` (`[rtcores] photon passes trace on the RT cores (OptiX)`): mode `B` 4.9 times as fast on `rtbench_meshes` (4 M photons at 320x180: 0.10 s of GPU time against 0.52). A moving camera under its shutter and the cameras' photon-beam gather (`-beams` in a shared flight) take them too. Their legs through a gel or a half mirror, in a scene that moves under the shutter too, trace there as well, and so do mode `B`'s images of the scene through a glass sphere and in a mirror sphere or a mirror (a half mirror too): each such connection is queued and made on the shader cores after each batch of photons, as the CUDA walk's are. Where a batch's connections would overflow the queue several times over however small the batch (dozens of cameras through glass, say), `auto` takes the CUDA walk for them, saying so, which makes the overflow inline. They stay on the CUDA cores, saying why, on the wavefront backend (`-wavefront` at one wavelength); mode `V`'s and `P`'s forward layers stay there too. Mode `D` (`[rtcores] mode-D samples trace on the RT cores (OptiX)`): its samples, the hero bundle's and the deep stack's (`-max-bounce` past 8) too, a moving scene, a moving camera and the aimed sun (`-sunaim`) among them; at 256 spp and 320x180 3.0 times as fast on the glass box (1.65 s against 5.02), 3.6 times in fog, 2.6 times on `rtbench_meshes` (4.99 s against 12.9), its samples alone 3.1-3.8 times; the first launch in a process waits ~0.25 s, which a short render feels; its programs compile in some 16 s, a deep render's deep samples another 16, mode `J`'s merges some 23 and its deep merges 19, each the first time a render reaches them, and as long again for motion. Mode `J` (`[rtcores] mode-J samples trace on the RT cores (OptiX)`): its camera samples and their merges, and since 0.467.7 its device light pass (the glass box 2.01 s against 2.21 at 64 spp and 320x180), the beam queue's and the surface gather's kernels staying the CUDA cores'; the samples 2.6-4.6 times as fast (64 spp at 320x180: the glass box, fog, `rtbench_meshes`), the whole render 1.03-1.22 times, the surface gather and the epochs' redraws of the light side being most of a mode-`J` render; past `-max-bounce 8` its programs reserve 24 GB, more than a 24 GB card holds beside a render, so `auto` takes the CUDA kernel there. Mode `U` (`[rtcores] mode-U passes trace on the RT cores (OptiX)`, since 0.468.0): its light and camera passes, the merges' gather staying the CUDA cores'; the whole render 1.5 times as fast on the glass box and 1.28 times on `rtbench_meshes` (64 spp at 320x180), whose merges' gather is most of its time. Needs an ftrace built with the OptiX headers (and Python 3 at build time) and an R590 or later driver. Mode `W` (`[rtcores] mode W traces on the RT cores (OptiX)`): the box at 512x512, 16 spp and `-gi 8` 2.6 times as fast, `rtbench_meshes` 1.16 times with `-gi 8` and alike without; a small render, OptiX's setup most of it, is slower. Mode `V` not yet. |
| `-device auto\|cpu\|gpu` | Hardware backend (default `auto`: the GPU where the mode runs this scene there). Before a mode takes the card, a `[vram]` line reports its free memory against what the mode's kernels reserve, plus its films; a card that cannot hold them (another program holding it) sends `auto` to the CPU, saying so, since a GPU launch there would spill to host memory and look hung. `gpu` takes the card anyway, with a warning. Every GPU mode asks (modes U and S since 0.450.6 / 0.450.7, mode M, one camera or a flight, since 0.450.8; the forward modes A, B and C weighed by their own kernels, a shared forward flight and the exposure meter's frames since 0.450.10; modes V and P weighed by theirs, the meter by the kernel its frame launches, and a blurred flight's posed cameras counted, since 0.450.14; a render that alone needs more than the whole card says so rather than blaming another program, and the meter counts a blurred frame's posed cameras, since 0.450.15; each mode weighs the kernels it will really launch -- mode P its forward walk alone where its camera-side layers stay on the CPU, mode R under `-rgb` the RGB previewer's -- since 0.450.16). |
| `-wavefront` | Streaming GPU backend instead of megakernel |

**Camera / physics overrides**

| Flag | Meaning |
|---|---|
| `-light <preset>` | Override light SPD by preset |
| `-aperture <r>` / `-focus <d>` | Thin-lens aperture radius / focus distance |
| `-mesh <path>` / `-meshscale <s>` | Load & scale an OBJ into the built-in scene |
| `-export-mesh <out.obj>` | Polygonise the scene's isosurfaces into a watertight OBJ mesh (marching tetrahedra, box-capped) and exit, instead of rendering — for Unreal / Blender import (see **Exporting an isosurface to a mesh**) |
| `-mesh-res <N>` | Mesh export fineness: grid cells along the longest bounds axis (default 128) |
| `-mesh-adaptive` / `-mesh-decimate <f>` | Curvature-adaptive QEM decimation of the exported mesh; `<f>` = triangle fraction to keep (default 0.5) |
| `-check-watertight` / `-airtight` | Audit every named `mesh` and every `isosurface` in the scene for a closed, consistently-oriented surface, print a per-object `[OK]`/`[WARN]` report, then exit (no render). Warns per object about **boundary edges** (holes / open border), **non-manifold edges** (3+ faces share an edge), and **flipped** (inconsistently-wound) facets; a dielectric object is flagged with `!` because a leak breaks its refraction / interior-medium tracking. Isosurfaces are polygonised at `-mesh-res` first. Exit code is non-zero if any object is not airtight. |
| `-check-airtight` | Audit every `isosurface` by **ray-parity on the marched field** (not a polygonised proxy): fire chords from outside the container and flag any that cross the boundary an odd number of times (a leak — an open cap on an `open` surface, or a `max_gradient`/thin-feature overshoot the marcher skips), plus a dense-reference **overshoot** check. Prints `[OK]`/`[WARN]` and exits non-zero on any leak. See **Auditing the marched field directly**. |
| `-check-airtight-rays <N>` | Chord count per isosurface for `-check-airtight` (default 4000). |
| `-photon-bounce <N>` | Cap the **light** path's bounce count in the photon pass (modes `M`/`S`, default 32). Distinct from `-max-bounce`, which caps the **camera** path — and in mode `M` the camera path stops at the first diffuse hit, so `-max-bounce` cannot change a mode-`M` image at all (`2`, `32` and `64` are byte-identical) and cannot answer any question about how far light travels before it is deposited. This flag can: `-photon-bounce 2` darkens `fur_creature` by 20 %. Both backends take it (the device since 0.440.3). |
| `-gageom <0|1>` | Take the gather's coverage from the **geometric footprint** instead of from probe rays (host only, mode `M`/`S`, off by default). Inert on flat geometry by construction — the footprint is exactly 1.0 there, and `_ga_null` renders byte-identical with it on. Does NOT apply at gather points on a fiber: a coat's footprint measures ~2.9x pi r^2, so dividing by it would make fur about three times darker. Measured against the probe on floor beside a wall, the two agree to within 0.4 %, so the gain (if any) is confined to multi-layer surface geometry rather than simple clipped discs. |
| `-gafparea <r>` / `-gafp-disc <n>` / `-gafp-curve <n>` | Measure the **geometric footprint** — the same-facing surface area actually inside a gather ball of radius `<r>` — and report it per material as a multiple of pi r^2, then exit (no render). That multiple is the factor the photon gather currently assumes is 1. Triangles are sampled by casting `-gafp-disc` stratified rays (default 64) through the tangent disc, so cost per primitive is independent of its size and all layers are counted rather than only the nearest; curve segments are sampled on their own surface at `-gafp-curve` squared points (default 4). Verified: exactly **1.0000** on a flat plane and **0.5986** on floor within 0.25 m of a wall, against an analytic half-disc of 0.5. |
| `-gafootprint <r>` / `-gafootprint-stride <n>` | Census of what is actually inside a gather ball of radius `<r>`, per material, then exit (no render). Fires a primary ray every `<n>`th pixel (default 4), runs `Bvh::traverseSphere` at each hit, and reports the mean number of **curve segments, triangles, spheres, implicits and instances** in the ball. Measured on `fur_creature` at its own adaptive radius: ~2-4 primitives on the unfurred wall and floor against **556-645 curve segments** on the coats — the size of the problem M-GATHERAREA's 8-ray nearest-hit probe is being asked to estimate. Counts are BVH candidates and so a superset of true overlaps (a leaf box can meet the ball when its primitives do not). |
| `-checksunleg` | Self-test of HAZE-BLUR-DOMAIN's sun-leg factor where it inverts a transmittance (a blurred sun walk that began further out than the NEE leg reaches), then exit: in an in-memory haze whose density `0.5 + 0.5 sin(40x)` aliases a 32-step quadrature, the mean of 400 000 draws must match `exp(tau)` from 200 000 midpoints within four standard errors, the quadrature's own error printed alongside (0.436.4). A second haze of thin dense layers set between the quadrature's midpoints, about 0.8 of optical depth it cannot see, must also keep a draw's spread under 3x the mean (0.436.7). Exit code non-zero on a miss. |
| `-checkboxquery` | Brute-force self-test of the BVH's box-overlap traversal (`Bvh::traverseBox`), then exit. Deterministic and needs no scene: 20000 random boxes, half of them long and thin like hair segments, and 2000 query boxes (a primitive's own, a point, one touching a primitive's face, an arbitrary one); checks that **every primitive whose own box meets the query box is reported**, the invariant the primitives' near data rests on, against a truth written out axis by axis, with `Aabb::overlaps` held to known answers (faces, edges and corners touching meet; a box 1e-12 past a face does not). Then 1000 primitives at x = -2^(500-k), over which SAH alone builds a tree 135 deep: the build must split its root by SAH and keep the tree within the 46 levels every traversal's stack holds, and a query over all of it must report every primitive. Exit code is non-zero on any failure. |
| `-checkframecache` | Self-test of `-serve`'s frame cache, then exit. Needs no scene: a parse taken from the cache shares nothing with the frame that kept it or an earlier taker (their reads of it stay theirs), hits and misses follow the content (path and bytes, boxes, near-data inputs), a frame that rendered drops what it did not use, one that failed keeps the last good frame's and its own (dropping what an earlier failed frame left) and one that asked for nothing keeps everything, and `FTRACE_CACHE_VERIFY` reports a product that differs from the one held. Exit code is non-zero on any failure. |
| `-checkbeamorder [n]` | Self-test of the order in which GPU mode M's `-beamcount` trim walks its deposited beams (`canonicalOrder`, since 0.480.0), then exit. Needs no scene: two shufflings of `n` synthetic beams (default 2 000 000; some exact duplicates, some one field apart) must come out in the same order, put in it in place (an untrimmed map's way) alike, and their trims to half must keep the same beams in the same order -- where, its control, the trims walking the stored orders differ. It also times order-and-trim against 0.479.1's way (the records sorted whole under the field-by-field comparison, then trimmed), alternated, the first pair discarded. `n` is 1000 to 4294967295; another is refused (exit 2). Exit 0 on success, 1 on any failure. |
| `-checkrastertone` | Self-test of the tone map's highlight shoulder, then exit (since 0.475.0). Needs no scene: the curve leaves a pixel at or below the knee bit for bit, puts the brightest channel above it on `k + (1-k)(m-k)/((m-k)+(1-k))`, below the pixel's own value and below 1, rising with it, with the channels' ratios kept, and `off` leaves everything; the brightest channel is the one it takes, whichever it is, with ties, zero, negative, infinite and NaN channels (since 0.475.2); then the CUDA rasterizer's tone kernel and the CPU rasterizer's tone tail must write the same bytes from one HDR buffer (knees 0.6, 0.9, 0.95 and off, three exposures, the see-through composite on and off, infinite channels). Exit 0 on success, 1 on any failure, 2 when the first half passes and there is no CUDA device (or no CUDA in the build) for the second. |
| `-checklexer` | Self-test of the .ftsl lexer's compiled patterns, then exit. Every rule that is not a plain string must compile (else it would run on `std::regex` without a word); each pattern that compiles -- FTSL's rules and patterns that tell an engine preferring the longest match from ECMAScript's order -- is run against `std::regex` (the matcher it stands in for) on 40,000 strings, half random bytes FTSL's rules care about and half runs of nested parentheses, and must match where it matches, as far, and fail where it fails; and what the machine must leave to `std::regex` (a `]` first in a class, a POSIX class, a quantifier over a body that can match nothing, `{n}`, `.`, anchors) must not compile. Exit code is non-zero on any failure. |
| `-checkspherequery` | Brute-force self-test of the BVH's sphere-overlap traversal (`Bvh::traverseSphere`), then exit. Deterministic and needs no scene: builds 2000 random boxes, fires 500 random query balls (including a degenerate r = 0), and checks the one invariant a footprint measurement depends on — **every primitive whose own box meets the ball is reported**. Exit code is non-zero on any miss. |
| `-roiboxes` | Print a ready-to-use `.rois` file for the selected camera, then exit (no render). Fires one pixel-centre camera ray per pixel, records which material each pixel actually sees, splits each material's mask into connected regions and reports the bounding box of the **largest** one — so a material used in several places does not get a box spanning all of them. Because the boxes come from the renderer's own visibility, at the camera and resolution the render would use, they cannot land on the object next door the way a hand-projected box can. Each line carries `px`, **purity** (fraction of pixels inside the box that really show the material) and **share** (fraction of the material's pixels inside this one region); a box failing either gate is emitted commented-out with the reason, so an untrustworthy ROI can't be copied out by accident. Pair with `-camera <name>` and `-r <w> <h>` to match the renders you intend to score. |
| `-roi-audit <file.rois>` | Audit an **existing** `.rois` file against the same primary-visibility pass, then exit (no render). For each box, prints its pixel count, its dominant material and that material's share, plus the next three contributors — i.e. what the box is *actually* looking at, as opposed to what it is named after. A box whose dominant material holds under half its pixels is flagged. Use it before trusting any per-ROI campaign, and note two blind spots it has by construction: it classifies by first **surface** hit, so an ROI over participating media reports 100 % "sky/escaped" and is simply not assessed, and materials with no name in the scene report `(unnamed)`. |
| `-roi-mask <out.pfm>` | Write the per-pixel **material id** for the selected camera as a `.pfm`, plus an `<out.pfm>.materials.txt` legend mapping id to name, then exit (no render). Written through the same PFM writer the renders use, so its row order cannot drift from the images it indexes. This is the ROI that always exists: a rectangle cannot represent fur, foliage or any thin structure (measured: a fur coat scores purity 0.44 over 28 disjoint regions), and a mask is also the only region definition that transfers between scenes unchanged. Consume it with `python tools/roi_score.py <dir> --arms ... --mask <out.pfm>`, which then scores every material on the pixels that actually show it. Generate it with the same `-r` and `-camera` as the renders being scored. |
| `-roi-minpurity <f>` / `-roi-minshare <f>` / `-roi-minpx <N>` | Gates for `-roiboxes` (defaults 0.60 / 0.50 / 24). Note a sphere inscribed in its own bounding box has purity π/4 ≈ 0.785, so 0.60 already admits fairly round objects; raise it to demand near-rectangular ones. |
| `-parseonly` | Load the scene, print a one-line contents summary (materials / records / emitters / spheres / tris / implicits / textures / patterns / cameras), then exit without rendering. A fast syntax + semantic check — every `.ftsl` diagnostic still fires, so it's the cheap way to sweep a whole scene directory for load errors. It checks the scene as a render would load it, so a part written to be `include`d fails here with `scene has no light` even though the preview opens it (0.369.0). |
| `-fog <σt>` / `-fogalbedo <a>` / `-fogg <g>` / `-fograyleigh` | Fog controls |
| `-filmthickness <nm>` / `-filmior <n>` | Thin-film iridescence demo params |
| `-diffraction <mode>` / `-nodiffraction` | Enable/disable grating & thin-film diffraction |
| `-spp <n>` | Samples per pixel for modes `R`, `D`, `M`, `W` and `V`; **number of passes** for SPPM (`S`) and VCM (`U`). Default `256`, but `16` in mode `W`, whose deterministic estimators converge at 1 and spend more samples only on antialiasing and spectral resolution -- unless the run renders cameras in other modes beside mode W, when all take `256` (one run-wide value; ftrace says so) |
| `-seed <n>` | **Draw a different realization of the same render** (new in 0.246.0). Everything else about ftrace is deterministic: a fixed set of flags produces one image *bit-for-bit*, across thread counts, `-window`/`-time` chunking and resume boundaries. That is the property every `cmp`-verified refactor and every regression gate in the repo leans on, and it has one cost — with a single realization available there is **no way to separate a systematic bias from the luck of one draw**. Render the same frame at `-seed 1`, `-seed 2`, `-seed 3` and the *spread* between them is the estimator's variance at that sample count; anything they all agree on that an independent reference does not is bias. (This is step 1 of the **UPBP-THICK** diagnosis in `known-issues.md`: mode `J`'s beam map is built once, so an error that shrinks as you add light subpaths could be either.) Implemented as a salt XORed into every seed derivation on **both backends and in every mode** — the CPU's single `seedUnit` funnel, mode `M`'s beam-trim roulette, mode `U`/`S`'s per-pass seeds, and each of the GPU's kernel seed origins. **`-seed 0` is the default and is the historical stream**, bit-for-bit, because XOR by zero is the identity — so adding this flag did not invalidate a single existing reference image, and there is no "default seed that happens to differ from the old one". `n` is run through the SplitMix64 finalizer, so consecutive seeds (the natural way to draw a handful of realizations) give streams differing in every bit rather than in one. A seed is **not** a substitute for `-spp`: two seeds at the same sample count are equally noisy, just differently noisy |
| `-n <photons>` (mode `S`) | Photons traced **per pass** (SPPM rebuilds a bounded map each pass). *(Mode `U` ignores `-n` — its light-path count follows the film resolution.)* |

**Radiance cache** (mode `R`, CPU) — see [Radiance cache](#radiance-cache--radcache--mode-r-cpu)
above for what it is and when it pays. Every `-radcache-*` flag implies `-radcache`, so the
knob alone is enough to turn the feature on.

| Flag | Meaning |
|---|---|
| `-radcache` / `-no-radcache` | Turn the world-space diffuse-radiance cache on / back off. Off by default. Mode `R` on the **CPU** only; ignored in mode `W` and under `-direct-only`, which have no path tail to cache |
| `-radcache-cell <w>` | Level-0 cell edge in world units. Default: automatic — the world size of a ~32-pixel square at the camera's viewing distance, which keeps the economics resolution-invariant. **The dominant knob, and coarser is faster**: cells tile a surface, so halving the edge multiplies the cell count ~4× and quarters the consults each cell gets to resolve itself with |
| `-radcache-validate <f>` | Fraction of cache reads that trace their tail to full length anyway and report back what the cache *should* have said (default `0.05`). This is what bounds the error — a cell the readers prove wrong is rescaled or retired. `0` disables it and trusts the update pass alone (measured: 4× the energy bias and 2.5× the structural error on a dispersive Cornell). **And `1` disables the cache's *benefit*, which is less obvious than it sounds**: a validating read takes nothing from the cell and traces its tail to full length, so at `1` every read verifies and none terminates — measured, 0 of 1 182 517 consults. The render is still correct, just no faster, and the status line reports `100% of reads verified`. Values near 1 are for auditing a cell's accuracy, never for rendering. |
| `-radcache-tol <f>` | Required relative standard error per spectral bin before a cell may answer (default `0.2`). A cell that can't reach it within `-radcache-max` is retired and those paths just trace exactly |
| `-radcache-budget <f>` | Update samples a chunk may spend **per cache consult it made** — the overhead ceiling, expressed against the work the cache is being asked to do rather than the size of the table (default `0.25`) |
| `-radcache-warm <n>` | Multiplier on that budget for the **first** chunk (default `8`), where the multi-bounce propagation happens and every later chunk's saving comes from |
| `-radcache-rays <n>` | Update rays per cell per round (default `16` = one per spectral bin, so a round sweeps the whole spectrum) |
| `-radcache-samples <n>` | Samples per bin before a cell's measured error is believed at all (default `8`; old name `-radcache-passes` still works) |
| `-radcache-max <n>` | Samples per bin a cell may be *projected* to need before it is written off as too noisy to cache (default `4096`) |
| `-radcache-cells <n>` | Table capacity in cells, rounded up to a power of two (default `262144`, ~98 MB). The status line warns when cells start being dropped |
| `-radcache-jitter <f>` | Dither the lookup position by `f` cell widths (default `0`), turning cell boundaries into noise instead of a visible edge. Off by default because dithering also widens the set of cells a pixel reads from — measured *worse* (1.5 % → 6.4 % RMS) on a Cornell box, since a neighbour cell's error is frozen and cross-surface cells get sampled |
| `-radcache-train <f>` | Fraction of camera paths that ignore the cache entirely and trace fully (default `0`). A quality/preview blend, not a correctness knob — the table is fed by the update pass, so nothing depends on it |
| `-radcache-audit` | **Diagnostic.** Read the cache but never terminate on it, and report what it *offered* against what the traced tail actually delivered, together with the audit's own standard error. The image is a cache-off image; the extra line is the cache's systematic error per read, measured free of render noise. Disables the verification feedback, so it measures the *raw* table |

**Scene-ignore (speed knobs)** — rasterizer-style flags that strip or cap expensive
scene features so a render (especially the backward camera modes `R`/`P`, and the fast
`-rgb` path) runs faster. The three strip flags mutate the scene once at load and print an
`[ignore] stripped: …` summary; `-max-bounce` / `-direct-only` are render parameters.

| Flag | Meaning |
|---|---|
| `-no-media` / `-nomedia` | Drop all participating-media volumes (fog / homogeneous / heterogeneous). Also un-gates the fast `-rgb` backward, which otherwise falls back to spectral on any medium. |
| `-no-env` / `-noenv` | Remove the environment light (constant or image-based): the scene renders against black, and the emitter CDF is rebuilt without it. |
| `-no-fluoro` / `-nofluoro` | Demote every fluorescent material to a plain diffuse (using its elastic reflectance albedo) — skips the wavelength-shifting re-emission. |
| `-mode-spp D=<x>,J=<y>` | **Per-mode sample multipliers** for per-object render modes (either or both, each > 0; default 1). A path routed to a mode with multiplier m draws m samples per base sample on average (floor(m), plus one with probability frac(m)), each weighted 1/m, so the image is unchanged in expectation. `-spp`, `-time` and `-noise` count base samples. Overrides the scene's `render { mode_spp … }`. Read only when the scene tags objects and the camera is mode D or J. |
| `-no-modes` / `-nomodes` | Ignore every per-object `mode D` / `mode J` tag (see **Per-object render modes**): the camera's mode renders the whole frame, so a tagged scene can be A/B'd against a plain mode-D or mode-J render without editing it. Prints `[ignore] per-object modes (-no-modes) …`. |
| `-max-bounce <N>` | Set path depth to `N` bounces (applies to forward `A`/`B`/`C`, backward `R`, the composite `P`, the photon modes `M` (**on the CPU**) and `S`, and the bidirectional `D`/`U`). Default is the tracer's own cap: **32** for the unidirectional tracers, **8** for `D`/`U`, whose connection cost grows ~depth². For `D`/`U` the flag therefore *raises* the depth as often as it caps it — a specular-only cavity (a mirror-lined sphere, a kaleidoscope, deeply nested dielectrics) truncates its recursive images to black at 8 bounces and wants `-max-bounce 24`–`48` before the hall of mirrors fills in. Every mode counts the same thing, the scattering vertices on a path (mode `B`'s analytic connections through a glass or mirror sphere and a flat mirror among them, since 0.448.3) -- and renders the light the last of them reaches, by its light sampling or by its own lobe (mode `R` traces the ray its last vertex samples, for that light alone): mode `U`, which counts its paths in edges internally, takes `N + 1` of them (before 0.379.2 it took `N`, so it rendered one bounce fewer than the others at the same flag — at `-max-bounce 1`, 0.41× mode `R`). Specular vertices are cheap there: a delta BSDF has no connection to make. A scene that always needs the deeper walk can say so itself with `render { max_bounce <n> }` (see **Render-setting block**); this flag overrides that. **Because the two defaults differ, any cross-mode comparison must pass `-max-bounce` explicitly to both renders** — in a high-albedo participating medium bounces 9–32 carry most of the light, so an unmatched mode-`R` reference reads ~**8×** a mode-`D` render of the same scene and looks like a catastrophic bug in whichever mode you were testing. (`J` defaults to 8 as well.) **Mode `M` on the GPU cannot honour this flag at all** — `renderPhotonMapSharedCuda` takes no bounce-limit parameter, so the device render uses its built-in cap; ftrace prints a `[warn]` line saying so rather than accepting the flag and dropping it. Use `-device cpu` for a bounce-limited mode-`M` render. (Before 0.282.0 modes `M` and `S` ignored it *silently* on every device — five call sites passed a hardcoded 32 — so a sweep over the flag returned a clean, stable and entirely meaningless null.) |
| `-direct-only` / `-directonly` | **Whitted mode:** after a non-specular vertex (diffuse / diffuse-transmit / elastic-fluorescent / fog single-scatter) does its direct-lighting NEE, stop — no diffuse indirect (no colour bleeding, black shadows). Specular chains (mirror / glass / glossy / filter) still recurse. Scoped to the **camera** path tracers (`R` spectral + `-rgb`, and `P`'s backward layer); forward `B` and the photon/BDPT modes honour `-max-bounce` but ignore this. |
| `-whitted-grid <n>` | **Mode `W` only.** Fire an `n`×`n` fixed lattice of shadow rays at every area light instead of one random point (default `4` → 16 rays). This is the single knob that decides how smooth a soft shadow is; a point/spot/collimated light is a deterministic connection already and ignores it. |
| `-ambient <v>` / `-amb <v>` | **Mode `W` only.** Flat ambient fill added at every diffuse vertex (POV-Ray's `ambient`) — the cheap stand-in for the diffuse GI mode `W` drops, without which a **closed** room previews with black shadows. **Dimensionless:** `v` is a fraction of a light's own radiance (internally scaled by `Scene::ambientRef()`), so the same value behaves the same in any scene whatever its absolute radiometric scale; a fire counts as a light whose radiance is its glow seen across its own depth. Default `0`; `0.02..0.2` is the useful band. With `-gi` it keeps applying, as the **far-field** term a gather ray picks up when it escapes the geometry. |
| `-gi <n>` / `-radiosity <n>` | **Mode `W` only.** Replace the flat `-ambient` term with a real **deterministic one-bounce hemisphere gather**: `n` rays per diffuse vertex along a fixed world-space lattice, each carrying whatever mode-`W` radiance it finds. Brings back the two things a constant cannot — **contact darkening** in crevices and **colour bleeding** (a gold object actually tints the room). Default `0` (off); `16..64` is the useful band. Unlike POV-Ray's radiosity there is **no irradiance cache**, so nothing depends on render order or on which sample points the geometry happened to trigger — which is what makes it safe for a **seamless animated loop**. Residual error shows as low-frequency banding rather than noise; `-spp` rotates the lattice, so it refines progressively. |
| `-gi-grid <n>` | **Mode `W` only.** `n`×`n` shadow rays at a *gather* vertex (default `1`). Separate from `-whitted-grid` because a gather vertex's soft-shadow detail is averaged over `-gi` directions anyway, so paying the full grid there multiplies the gather's cost for almost no visible return. |
| `-gi-bounce <n>` | **Mode `W` only.** Max bounces along one gather ray (default `4`). Bounds the cost of a specular chain: gold is ~0.9 reflective, so the `adc_bailout` cutoff alone would let a single gather direction ricochet ~60 times inside a gold lattice. |
| `-gi-clamp <x>` | **Mode `W` only.** Firefly ceiling on the radiance **one** gather ray may return, as a multiple of one light's own radiance — same dimensionless units as `-ambient`, so the same number works at any scene scale. `0` (default) is off and bit-for-bit inert. Fixes the thin bright dashed curves a glass ball or mirror casts onto nearby diffuse surfaces at low `-spp`: those are gather rays reaching the lamp *through* the specular surface, carrying its full radiance, and the shared direction lattice turns the on/off boundary into an image-space contour instead of noise (see "Honest limits"). Try `0.05`–`0.2`; keep it above `-ambient`, which the clamp also caps. Clamped per wavelength, not per bundle, so the hero and single-λ paths cannot drift apart; the weight of a clamped direction is left alone, so the gather still normalises by the realised sum of cosines. |
| `-dual-scatter` | Backward modes only. Approximate a **coat's multiple scattering** analytically (Zinke et al. 2008) instead of path-tracing it. Terminates the path at a `hair` vertex, so it is biased by construction — fast look-development for fur, not a reference. Full description under [Dual scattering](#dual-scattering--dual-scatter). |
| `-dual-density <d>` | Zinke's density factor `d_f` = `d_b`, "how enclosed is a strand" (default `0.7`, sensible range 0.6–0.8). Lower reads as a more open, darker coat; raising it toward `0.9` is what brings a dense pale coat up to its own reference. |
| `-dual-db <d>` / `-dual-df <d>` | Override `d_b` (the local backscatter lobe) or `d_f` (the light let through the coat) on its own; either unset follows `-dual-density`. `-dual-df 0` leaves only the directly-lit term, which is how a brightness error gets attributed to one branch. |
| `-dual-max-cross <n>` | Strands one dual-scattering shadow ray counts before it stops (default `64`). |
| `-dual-grid [cells]` | Count dual-scattering crossings by marching a **fiber-density grid** (Zinke §4.1.2) instead of walking the strands one by one — the crossing count comes from `∫σ_t dt` with no curve intersections, and is drawn as a Poisson variate so it stays a drop-in for the walk. 1.5× faster than the walk on a dense coat, which is what turns `-dual-scatter` from a net loss into a win there. Optional argument is a cell **budget** (default `2097152` = 128³), split into roughly cubic cells over the fur's bounds; ~64 MB at the default. Needs `-dual-scatter`. See [The fiber-density grid](#the-fiber-density-grid--dual-grid). |
| `-fur-volume [cells]` | Render `type hair` coats as a **participating medium** instead of as strands — the coat's far LOD tier. Fibers leave the BVH entirely; a ray free-flights against the same grid's `σ_t(d)` (exact inverse-CDF, not delta tracking) and each collision invents one virtual fiber, drawing its tangent from the cell's reconstructed Bingham orientation distribution and shading it with the ordinary BCSDF. Cost stops scaling with fiber count; per-strand silhouette and texture coordinates are lost, so this is for fur that is small on screen. Backward modes only. Shares the field (and the `cells` budget) with `-dual-grid`, plus 16 B/cell. Once the field is built the strands are **deleted before the BVH is built over them**, so the summary replaces the thing it summarises in memory as well as in the render — a coat that used to die with `bad allocation` now loads. Suppressed automatically when something else still needs the geometry (`-fur-lod`, `-dual-scatter`, the raster paths, a forward mode). See [The coat as a medium](#the-coat-as-a-medium--fur-volume). |
| `-fur-lod [d0[:d1]]` | Turn that far tier from a mode into a **LOD decision**: trace strands while one pixel is narrower than `d0` fiber diameters where the coat begins, the aggregate once it is wider than `d1`, and cross-fade stochastically between (one coin per path against a smoothstep, so the switch dissolves into the sampling instead of drawing a line across the image). Implies `-fur-volume`. One number sets `d0` and puts `d1` two octaves up; default `1:4`. The ruler is the **pixel** footprint and does not shrink with `-spp`. See [Choosing a tier](#choosing-a-tier--fur-lod). |
| `-fur-keep-strands` | Opt out of `-fur-volume`'s deletion of the strands: the fibers stay loaded and in the BVH (still invisible to the far tier's rays, which free-flight against the grid either way). For A/B-ing the two tiers in one process, or if something in a scene still needs the curve geometry. Inert without `-fur-volume`. |

**Many lights (the light tree)** — the backward tracers (`R`, `P`, `-rgb`, and the camera
connections of `D`/`U`) used to cast a shadow ray to **every** emitter at every
non-specular vertex. That is unbiased, but it costs O(N_lights) per bounce and buys
nothing once the lights are redundant: the same room at the same total flux split across
256 ceiling panels took **75.9 s** instead of 0.4 s for an identical image at identical
noise. A **Conty–Kulla adaptive light BVH** now picks a handful of importance-weighted
emitters per vertex, each carried with its `1/pdf`, so the estimator keeps the same
expectation at bounded cost — that render is now **2.7 s** (and the CPU, which had a
second O(N) term in its per-sample spectral table, went from 524.7 s to 7.0 s at 64 spp).
It is **on by default and needs no flags**; these exist to turn it off or to trade noise
against speed. A scene with one light never builds a tree and is bit-for-bit what it
always was, as is mode `W`, whose deterministic shadow grid always connects to every
light.

| Flag | Meaning |
|---|---|
| `-no-lighttree` | Go back to the exact all-emitters splitting estimator. This is the reference for any "is the tree biased?" question, and the first thing to try if a many-light scene looks wrong. O(N) per bounce. |
| `-lighttree` | Force it back on (it already is — useful for overriding an earlier `-no-lighttree` in a shared argument list). |
| `-light-samples <n>` | Cap on how many emitters one vertex may connect to (default `8`). `1` is the cheapest, pure importance-sampled selection; raising it trades time for less selection noise. Emitters with no usable spatial bound (a distant sun, an environment light) sit outside the tree and are always connected, on top of this budget. |
| `-light-split <v>` | Adaptive-splitting threshold, as `(node radius / distance)²` (default `1.0`). A node subtending more than this is traversed into **both** children instead of choosing one, which is what stops a nearby cluster of lights from being resolved by a single random pick. Raising it selects more aggressively (faster, noisier); `0` disables splitting; a very large value degenerates back to the all-emitters estimator. |

**Glossy next-event estimation** — a rough metal is the one common material whose light the
renderer used to find only *by accident*. A `glossy` lobe is a GGX lobe about the mirror
direction whose core is as wide as a power cosine's of solid angle `≈ 2π/(e+1)`, `e = 2/roughness² − 2`
— 0.104 sr at `roughness 0.18`, 0.0079 sr at the metal presets' default 0.05 — and until 0.266.0 no unidirectional mode
connected such a vertex to a light: it multiplied by the reflectance and walked on, so a
`light sun { angle 0.53 }` (a disc of **6.8e-5 sr**) was collected only when a lobe sample
happened to land inside it. Odds of about 1 in 1500 for the gold case, 1 in 115 for chrome, with
every hit arriving as a spike that many times the mean. On `gallery_rain` that cost the gold
gyroid **64 %** of its energy and the chrome ring **91 %** at ~120 spp — in mode `R` exactly as
much as in mode `M`, since both used the same estimator. (Modes `D`/`J`/`U` were never affected;
BDPT has always connected glossy vertices.)

Glossy vertices now connect, weighted against the lobe-sampling strategy by the **balance
heuristic** rather than replaced by it — because unlike a diffuse vertex a glossy lobe can be
much *narrower* than the light (the same scene's 20 m × 14 m sky panel), so neither strategy
wins everywhere. Measured on `scenes/_spec_repro_sun.ftsl` (four spheres under a real solar
disc, anchored to mode `D`, which has connected glossy vertices all along), the gold sphere's
band moves from

| | mode `R` | mode `M` | mode `S` | GPU (`R`) |
|---|---|---|---|---|
| glossy gold, estimator off | −6.2 % | −3.8 % | −4.0 % | — |
| glossy gold, estimator **on** | **−0.3 %** | **−1.1 %** | **−1.1 %** | **+6.7 % vs its own off** |

with the diffuse control unmoved in all of them, and mode `M`'s worst firefly dropping from
1302× the image mean to 807×. **CPU and GPU agree to ±0.11 %** on every band of both rigs, and
on the *area*-light rig — where both strategies can reach the light, so a wrong weight would
show — turning the estimator on moves nothing (±0.04 %), which is the property MIS is supposed
to have: it changes variance, not the mean.

It is close to free: on `gallery_rain` at 240 s mode `R` went from 348–410 spp to 366–461, i.e.
inside the run-to-run spread; on the small rig it costs a few percent.

On `gallery_rain` itself the difference is not subtle. At 1015 spp on a GPU, with the estimator
**off** the gold gyroid renders a dull olive-brown speckled with black holes and the chrome ring
behind it is barely visible; with it **on**, at the same sample count, the gyroid is saturated
gold with clean highlights across every lobe and the ring reads as metal. Nothing about the
scene changed — that is the whole of what a 6.8e-5 sr sun costs a lobe that has to find it by
chance.

| Flag | Meaning |
|---|---|
| `-fibergate <0\|1>` | The **fiber gate** (on by default since 0.277.0). Modes `M`/`S` divide a photon gather by the fraction of a tangent-plane disc that is real surface (`-gatherarea`), which is meaningful on a mesh and meaningless on a **strand**: a gather point sitting on a 0.6 mm fiber has no surface footprint for a disc to be clipped against. The gate skips the correction wherever the gather point is on curve geometry, which separates fur from mesh **100 % to 0 %** where the reject-rate and depth statistics could not. Measured on `gallery_rain` over four seeds, mean absolute error on the fur ROI **48.6 % → 13.0 %**, an improvement at 4/4 seeds, with the other four ROIs reading the same value in both arms at every seed. `-fibergate 0` restores the previous estimator exactly. Both backends read the same channel, so they cannot disagree about whether it is on. |
| `-gabias <0\|1>` | **On by default since 0.278.0.** Uses the pseudo-counted coverage `(area+1)/(M+1)` in place of `area/M`. The footprint correction divides by measured coverage, so it evaluates `1/c-hat` of a noisy `c-hat`, and `E[1/c-hat] > 1/E[c-hat]` by Jensen — the correction reads too **bright**, the more so the fewer probes. The pseudo-count removes that: it is exactly 1.0 at full coverage (so flat ground is untouched by construction), is bounded by `M+1`, and is the textbook near-unbiased estimator of `1/p`. Alone it makes total error *worse* (10.8 → 15.0) because it exposes an under-correction the brightening was cancelling; with `-gagate` and `-gaball` the package reaches **8.0**. `-gabias 0` restores `area/M`. |
| `-gagate <n>` | **Default `-1` (no early-out) since 0.278.0.** Holds `-gatherarea`'s flat-interior early-out at a fixed **n** probes instead of `M/4`; `-1` disables it, `0` restores the `M/4` behaviour. The gate returns coverage 1.0 — no correction — when its first `probe0` probes all land on flat-on surface, and `probe0 = M/4` demands 2-of-2 at `M = 8` but 8-of-8 at `M = 32`, so the same disc passes the same test at two different rates purely because the sampling budget changed. Disabling it collapses `cap_gyroid`'s `-gatherarea 8` vs `32` disagreement **17×**. Cost is **scene-dependent, and the earlier "free" claim was measured only where beams dominate**: on `gallery_rain` with `-beams` all arms report 98 % of the camera gather at 1:00, because `-mstats` puts 81 % of that gather in beams — but on the *same scene without* `-beams`, where the surface estimate is 100 % of the gather, disabling the early-out costs **+24 % of surface-gather thread time and ~5 % of frame wall time** (n = 3). Worth it for an unbiased estimator, but not free. |
| `-gaball <0\|1>` | **On by default since 0.278.0.** Accepts a footprint probe only where its hit lies inside the same **ball** the photon query uses. The probe starts `r` above the tangent plane and accepts `h.t <= 2r`, i.e. a **cylinder** of radius `r` and height `2r`, while the estimate's numerator is `queryR(p, r)` — photons within 3D distance `r`. A surface point at tangent offset `rr` and height `dz` sits at `sqrt(rr² + dz²) >= rr`, so on anything non-flat the probe counts rim surface the query can never reach: the divisor comes out too big and the estimate too dark. Worth **+5.5** points on `alice_hair` and **+8.2** on `alice_dress`, while `grid_ground` and `cap_gyroid` — both flat, where `dz = 0` makes the test algebraically inert — read identically at every seed. `-gaball 0` restores the cylinder. |
| `-no-glossy-nee` | Restore the pre-0.266 estimator exactly — rng draw order included, so it is a valid same-binary A/B arm. Use it to measure what the connection is buying, or to check that a difference you are chasing is not this. In mode `W` it restores the pre-0.275.0 preview bit-identically. |
| `-no-spec-nee` / `-spec-nee-hair` | Mode M's gather adds a **glossy** vertex's direct light over the spectral grid rather than at the camera's single sampled wavelength (0.341.0 host, 0.342.0 device) — one shadow ray either way, since a light connection's geometry is wavelength-free. On gallery_rain's gold gyroid it halves the colour noise and moves the mean from 0.79 to 0.91 of a converged mode D, for +16 % (host) / +23 % (device) of the camera pass; `-no-spec-nee` restores the single-wavelength term. `-spec-nee-hair` extends it to **fiber** vertices, and is OFF by default: measured -1.7 % chroma for +26 % cost on Alice, because hair's colour noise is the walk's path variance through the mass, not the connection's wavelength |
| `-glossy-nee` | Force it back on (it already is — for overriding an earlier `-no-glossy-nee` in a shared argument list). |

The connection is made only for emitters whose light-tree **selection probability is exactly 1**
— the all-emitters draw (one light, `-no-lighttree`, mode `W`) and the emitters that sit outside
the tree because they have no usable spatial bound, which is where a distant `light sun` lives.
Both halves of the MIS weight consult the same predicate, so they cannot disagree; a
tree-selected emitter keeps exactly the old estimator, which is unbiased, just as slow as it was.
Reversing `ltSample`'s adaptive splitting into a selection *density* is what would lift that, and
is logged in `known-issues.md` → **GLOSSY-NEE**.

**The bidirectional modes (`D`, `U`, `J`) evaluate a glossy lobe correctly since 0.276.0.** They
traverse each vertex in both directions, and the BSDF convention (pre-dividing by the sampled
direction's cosine) is not reciprocal for a glossy lobe, so a path built from the light side
disagreed with the same path built from the camera side by `cos(wo)/cos(wcam)`. Mode `D` measured
**15 % too dim** with the camera near the surface normal and up to **20 % too bright** where a
connection dominated; it is now within **0.02 %** of mode `R` across roughness 0.2–0.9. Diffuse and
`mirror` output is bit-identical across that fix, and CPU/GPU agree to 0.04 %.

**Mode `W` takes the connection too, since 0.275.0.** It is the same estimator as mode `R` with
quadrature substituted for sampling — a `lightGrid`×`lightGrid` walk over each light instead of
one random point, and the lobe's own lattice direction carrying the other half of the MIS weight —
which is what mode `W` is defined to be. Before 0.275.0 the glossy case returned *before* the
connection, so a glossy surface could only reach a light by its lobe lattice landing on one; at
`-spp 1`, where that lattice **is** the mirror direction, any glossy surface whose mirror ray
missed the light rendered **pure black**. Since `-spp 1` is mode `W`'s headline configuration and
what `-explore`'s lit preview runs, this is the difference between a glossy floor previewing as
shaded and previewing as a hole — `scenes/gallery_rain.ftsl`'s ground had to be authored `type
diffuse` for exactly this reason. Measured over one tile: 0.000000 → 0.87–0.97× of mode `R`
across roughness 0.2–0.9, with mode `R` itself bit-identical across the change.

The same guard was hiding the opposite error at the other end: where the lobe's lattice direction
*did* land on a light, it took that light's raw radiance at **full weight**, with no MIS partner to
halve it. A glossy highlight in mode `W` was therefore **independent of roughness** — the pre-fix
peak measures identically (to four decimals) at roughness 0.05, 0.3 and 0.6, which is **59×** mode
`R`'s peak at 0.6 and 14.5× at 0.3. With the connection in place the tile mean lands within 0.8-2.8 %
of mode `R` there, from +163 % and +24 %.

**It is not a strict improvement, though.** At **near-mirror** roughness (≈0.05), where the lattice
direction already lands on the light unaided, the connection makes the mean *worse* — 1.13× → 1.30×
of mode `R`, and 1.07× → 1.23× at the peak. Mode `W` integrates the emitter with a
`lightGrid`×`lightGrid` deterministic quadrature, and a ~2° lobe covers only a few percent of a
typical light's solid angle, so too few grid points land inside a very sharp BRDF spike. Raising
`-whitted-grid` mitigates it. Logged in `known-issues.md`; a glossy floor or a satin metal (the
common case, and the one that previewed black) is unaffected.

**Preview specular (`-raster` / `-explore`)** — the preview rasterizer used to shade diffuse
only: its own header said "glossy lobes do not exist here either, so roughness/film-thickness
maps are ignored by design", so an asset whose look depends on its specular lobe — a satin
fabric, any metal — previewed flat, and a browser glTF viewer showed it better than we did.

Since 0.269.1 `glossy` materials shade through the **split-sum** approximation that real-time
viewers use: a normalised GGX lobe with Smith masking and Schlick Fresnel for each light, plus
the environment term with Karis' analytic BRDF fit (no lookup texture ships — though until
0.368.0 the function in that slot was not Karis' fit, and dimmed a rough reflection by up to
10×). `roughness pattern:` and `roughness texture:` are honoured (by the GPU rasterizer too
since 0.368.0; before, only the CPU one read them). The highlight is tinted by the material's
own normal-incidence reflectance, so gold looks like gold rather than white-hot.

**Preview lighting (0.368.0) — the scene's own lights.** The preview used fixed presets: an
ambient level, a key scale and a camera headlight, with every light power-normalised and
colourless. It now lights with what the scene actually contains:

* **Calibrated lights.** Each emitter keeps its colour and relative strength (its XYZ through
  the renderer's own XYZ→sRGB matrix) and falls off as 1/d²; an area light emits one-sided
  with a cosine, a spot keeps its cone, a sun its irradiance, and a light's size widens its
  highlight, so a softbox makes a soft one. Diffuse and specular share physical units (the
  highlight used to be a factor π too weak beside the diffuse), normalised so the brightest
  side of a white surface at the scene centre reads 1.
* **The environment.** An `env` light (constant, image or sky) becomes a small pre-blurred
  map: its order-2 spherical harmonics are the diffuse ambient and its roughness levels the
  reflections. It is also drawn **behind the scene** and metered with it, exactly as the path
  tracer does — otherwise a model that is all metal meters on its own highlights and goes
  dark. With no `env` light the preview keeps its slate backdrop.
* **Light probes** (scenes, not the mesh quick-view): once at load, ~2,000 rays from where the
  camera looks find the scene's surfaces, lit as the preview lights them over three bounces,
  for the ambient (its brightness; the colour stays the env's, since one probe overweights
  whatever it stands beside); and ~2,000 from the camera's eye, in full colour, for the
  reflections, which are box-projected against the scene's bounds (the standard parallax
  correction) so a mirror by a wall shows that wall.
* **Glossy and mirror surfaces are all reflection.** No diffuse term (the tracers give them
  none), tinted by their true reflectance, with roughness mapped to the tracers' glossy lobe
  width (the preview's highlights were ~2× too narrow).

All of it is built once per scene load (about 0.1–0.3 s); per pixel it is two small lookups,
and the GPU preview's frame time is unchanged (+<0.1 ms at 960×540). The CPU fallback costs up to
~20 % more in a glossy-heavy scene. Both rasterizer backends agree to within ~0.1 of a level.
It is still a *preview*: no shadows, no refraction, and one probe position — see the mode
table for what renders those.

**Gather footprint (mode `M`)** — photon mapping's density estimate divides the photons it finds
by the area of the gather disc, `πr²`. On a flat wall that is exactly right. On anything the disc
*overhangs* — the edge of a tabletop, a fold of cloth, a strand of hair — the photons only land on
the part of the disc that is real surface, while the divisor still assumes the whole thing, so the
estimate comes out dark in proportion to how much of the disc missed. Measured on
`scenes/gallery_rain.ftsl` against a 34 781-spp mode-`R` reference: flat ground 0 %, a cap edge
**−32 %**, a fold of cloth **−40 %**, hair **−68 %**.

Since 0.268.0 the estimate divides by the area it actually gathered from. The footprint is
measured geometrically, by probing points of the disc and asking what same-facing surface lies
under them — which works for triangles, isosurfaces, CSG solids and fur alike, where clipping
primitives analytically would only work for triangles. Same scene, same reference:

| element | before | after |
|---|---|---|
| `alice_hair` | −68.2 % | **−7.1 %** |
| `alice_dress` | −40.0 % | **−12.7 %** |
| `cap_gyroid` | −32.0 % | **−6.1 %** |
| `grid_ground` (flat — nothing to correct) | −0.6 % | +0.5 % |

CPU and GPU agree. The remaining error on cloth is a fold hiding surface behind it from the
probe; see `known-issues.md` → **M-GATHERAREA**.

| Flag | Meaning |
|---|---|
| `-gatherarea <M>` | Probe samples per gather (default `8`), for mode `M`'s and `S`'s density estimates and, since 0.445.3, for mode `J`'s surface merges and mode `U`'s vertex merges, which keep only their own surface's photons with it (a millimetre gap's light stays off the slab over it) and divide by that surface's share of the disc; `0` gives those the whole disc over every photon again. **Its cost is strongly scene-dependent and the 1.30x quoted below does NOT generalise:** on a beam-dominated scene the correction is effectively free. Measured on `gallery_rain` (`-mode M -beams`, 1280x720, 20 M photons, 883.8 beams gathered per probe) the per-spp cost is **42.0 s with `-gatherarea 8` and 42.0 s with `-gatherarea 0`** — the beam traversal swamps the footprint probe entirely. The 1.30x figure is from a surface-dominated configuration; measure your own scene before budgeting for it. `0` restores the pre-0.267 estimator exactly. **Applies to modes `M`, `S`, `J` and `U`, host and device** — every one dispatches to CUDA by default, so a host-only edit to any of them is inert. In mode `S` it is also **free**: the probe runs once per pixel per *pass* rather than once per camera *sample*, so it amortises into the 2 M-photon trace (measured 457 spp against 456 at 40 s) where mode `M` pays 1.30x. **`M` is not a quality dial in either direction** (measured 2026-09-10 on `gallery_rain` against a 34781-spp mode-`R` reference): raising it makes hair and cloth *worse*, not better — `alice_hair` −11.4 % at `M = 8` against −22.1 % at `M = 64`, `alice_dress` −11.0 % against −17.8 % — because the default's apparent accuracy is partly Jensen's upward bias at low `M` offsetting a residual dark bias, and more probes remove the offset without removing the residual. **Pass `-gatherarea 0` for fur-dominated scenes:** the correction is right on cloth, hair and marble (it turns −40 %/−69 %/−33 % into −11 %/−11 %/−6 %) but *creates* a large error on dense fur, which is accurate without it — the `creature` coat measures −3.9 % uncorrected and **+48 %** corrected. See `known-issues.md` → `M-GATHERAREA` for why a tangle inverts the correction and why no coverage threshold separates the two cases. **The probes pass through the faces that hold none of the gather's photons**: glass, clear coats, filters and half mirrors (since 0.381.6), and for modes `M` and `S` glossy faces too, which hold no photon of theirs but do hold the merge vertices of `J` and `U`. A face of one lying within the radius above a surface had read as missing surface, a floor under a glass slab 1 cm up rendering x1.29 too bright. A negative `M` counts as `0`. |

It costs 1.3–1.7× the gather on `gallery_rain`, which is nearly all complex geometry, and ~4 %
on a scene of flat surfaces: a cheap early-out skips the probe entirely wherever the first few
samples land flat-on, which is most of a typical frame.

**Long-running / output** — `-time` / `-noise` / `-forever` / `-preview` / `-window` /
`-interval` apply to every image-forming mode (forward `A`/`B`/`C`, the spp modes `R`/`D`,
the composite `P`, and the photon modes `M`/`S`/`U`), on both CPU and GPU. `-resume` /
`-checkpoint` cover `A`/`B`/`C` (photon-count checkpoint), `R`/`D` (spp-count checkpoint),
and `P` (dual forward+backward film) — `M`/`S`/`U` keep persistent per-pass state a film
alone can't restore, so they are not disk-resumable.

| Flag | Meaning |
|---|---|
| `-time <s>` | Render until a wall-clock budget. **On the GPU in modes `D` and `J` the budget ends the sample in flight** (0.436.6): one sample of the whole frame can take minutes on a costly scene, so once the session has rendered a sample, the one the clock interrupts is dropped and the render ends at the budget. A session's first sample always completes -- a render would have no image, and a `-resume` session given less time than a sample would never add one -- and ftrace says so when the budget runs out inside it (`-stop` ends it at once, adding nothing). **In mode `M`, `-time`, `-forever` and `-noise` run on the GPU as of 0.295.0.** They drive the device's light-side refresh loop, so each epoch redraws the photon map under a fresh salt at epoch 0's pinned radii and the realizations average -- the map noise falls with the render, not just the gather noise. (`-noise` needs no convergence test: the reported figure is `100/sqrt(spp)`, so `-noise X` is exactly `-spp (100/X)^2`.) `-preview` works there too as of 0.297.0. Lens cameras and multi-camera groups still use the CPU as do lens cameras and any multi-camera group (a flythrough's one shared map is the point; refreshing it would give consecutive frames different realizations rather than convergence). Since 0.290.1 ftrace says so on startup rather than silently falling back. Note the two paths do not mean the same thing by a budget: the progressive driver **rebuilds the photon map under a fresh salt each epoch** and averages the realizations (a `1/sqrt(epochs)` decay), whereas a fixed `-spp` gathers one photon realization, so raising `-spp` averages gather noise but leaves the map's own streaks and blur in place. **Which of `-n` and `-spp` binds is regime-dependent, so measure it rather than guessing.** Seed-to-seed spread at matched spp (two seeds differenced, which cancels everything except what actually varies) gives ratio **1.940** on `_cornell_diffuse` at spp 8 vs 32 — gather noise dominates, so `-spp` converges essentially perfectly — against **1.026** on `_fog_thick`, where the photon realization dominates so completely that quadrupling the samples moves the image 2.6 % and only `-n` converges it (gather noise alone would predict 2.000, a pinned map floor ~1.0). The corollary for the device: on surface scenes its per-sample throughput really is image quality, but in thick media it buys samples that barely change the picture. See `known-issues.md` → `M-TIME-CPU`. |
| `-noise <pct>` | Render until the noise floor drops below `pct` %. In the sample-count modes (R, D, J, M; not W) the floor is 100/sqrt(spp), so this is exactly `-spp ceil((100/pct)^2)` counting a resume's loaded samples, with a fixed target's chunking (since 0.434.27; before, it rendered on until a clock-sized chunk passed it) |
| `-forever` | Refine indefinitely (Ctrl-C stops gracefully) |
| `-preview` | Live ANSI thumbnail while rendering |
| `-window` | Open a real OS window (Win32; no-op off Windows) showing the actual tone-mapped pixels, refreshed every `-window-interval` (default 0.2 s, independent of the `-interval` disk-write cadence — so the image builds up on screen while it renders rather than appearing only when it's finished). The image is **presented by Direct3D 11** (a flip-model swap chain; the control strip below it stays GDI), which is what keeps a fast renderer fast: the previous CPU present — a per-pixel RGB→BGRA repack plus a `HALFTONE` `StretchDIBits` — cost **9 ms/frame** at 1920², more than the render it was displaying, and charged it to the render thread; it is now **~1.3 ms**. In the GPU-rasterized interactive explorer (`-raster -explore -device gpu`) the frame skips host memory **entirely**: CUDA is handed the window's own D3D11 texture and the tone-map kernel writes the finished pixels straight into it, so there is no device→host download, no re-upload, and no host touch of the image at all (measured at 3840²: **26.1 ms → 9.7 ms** per displayed frame). ftrace prints one line saying which way it's presenting; the copy path is used automatically whenever the fast one can't be (notably when D3D picks a different adapter than the CUDA device, as on hybrid iGPU/dGPU laptops, or when a flypath overlay has to be drawn into the pixels). `FTRACE_LIVE_GDI=1` forces the old GDI path (and ftrace falls back to it automatically if D3D can't start). The window is put on screen **before the render starts** — as soon as the scene has loaded and the frame size is known — showing a near-black placeholder with the current stage in the title bar (`preparing…`, `mode W — starting…`), then the first rendered chunk replaces it. Previously it was created lazily by the first repaint, so in the ray-traced modes no window existed until the render was already over and the finished image appeared to flash up for a split second as the process exited. **Every phase that runs before the first pixel now names itself**, so a long silent setup reads as progress instead of a hang: an `exposure_lock` meter pre-pass (on a locked `camera_curve` this is a real reduced render of up to dozens of frames, and it used to complete with no window on screen at all) reports `metering exposure k/N`, and a **mode M** pass reports every phase of its long pre-pixel run *with a measure*: `tracing photons — 1.0M / 80.0M (1%), 7.00s, 150.5k/s, ~8:45 left` → `building photon map… 12.0s` → `building beam map… 9.00s` → the gather itself, `mode M (photon map)  —  frame 7/601 (fly0006)  —  [gather] 16:57  ·  80.0M photons  ·  107 / 160 spp  ·  0.105 spp/s  ·  ~9.67% noise`. Durations are `[[[dd:]hh:]mm:]ss` throughout — see **Elapsed times and ETAs** under **Output**. This matters more in mode M than anywhere else, because a showcase photon-map render spends most of its wall clock *before* there is an image to show — the deposit of tens of millions of photons alone can run for many minutes, and it used to sit on a single frozen caption for all of it, which is indistinguishable from a wedged render. The photons/second rate and the estimated time remaining are measured from the run in progress over a **trailing ~60 s window** rather than cumulatively from the start of the phase, and the same lines are echoed to stdout on a slower (30 s) cadence so a headless or backgrounded render is legible in its log too. The trailing window matters because these phases are not uniform: a mode-`M` gather opens on a 1/16-spp probe slice which — samples being laid out in scanline order — covers the top of frame, so on a scene whose sky is empty it clocks a rate tens of times the real one. A cumulative average carries that opening lie for many minutes (measured on `gallery_rain` with `-beams`: still reporting 677/s against a true 280/s six minutes in, its ETA having climbed 986 s → 17974 s without ever converging), whereas the trailing window settles on the true figure in about a minute. The window is sampled **when the work advances, not on a timer**, and is kept wide enough to span several updates: a gather advances once per slice, tens of seconds apart, so a time-driven 15 s window kept measuring intervals with no progress in them and reported whichever scanline band it happened to catch — 5.3k/s, 1.0k/s, 280/s, 916/s across four consecutive lines of one steady gather. Until two samples exist the line reads `measuring…` rather than inventing a figure from the probe. **The gather also draws the frame as it fills** instead of holding the dark placeholder for it: one chunk is a whole spp, which with `-beams` at delivery resolution can be half an hour, and because the samples run in scanline order a partial chunk shows as the image arriving top-to-bottom. That preview is **duty-cycle limited to ~10 % of wall clock**, because assembling it costs a device→host copy of the film plus a full-frame tone-map and the gather's slice loop is synchronous — a repaint is *inserted into* the render, not run alongside it. At a fixed 4 Hz that cost the first spp (the only one the partial preview runs during) **129.5 s against ~3 s headless, a 40× penalty on the phase**. Each repaint is now timed and the next held off for nine times what it cost, so cheap frames still refresh at the full 4 Hz and expensive ones back off by themselves; `-window-min` and headless renders of the same scene now finish within a second of each other (105 s vs 106 s). `FTRACE_PAINT_DEBUG=1` prints each repaint's cost and the gap it bought. Full-resolution, unlike `-preview`'s terminal thumbnail; runs on its own UI thread. A plain fixed-`-n` forward render is auto-chunked so the view converges live — as is the shared mode-`M` multi-camera gather, so a flythrough both flips through its frames *and* shows each individual frame converging (which matters at delivery resolution, where one frame's gather far outlasts a repaint interval) — and closing the window stops the render (final image is still written). The title bar has **one fixed layout for every mode and every stage** (since 0.307.0): `ftrace — <scene> → <output>  —  <mode>  —  <frame>  —  <progress>  —  <backend>`. The mode is the transport mode driving that frame (`mode B (pinhole)`, `mode D (BDPT)`, `mode M (photon map)`, `mode W (deterministic preview)`, …, or `raster preview` / `explore (raster)` / `explore (path-trace)` for the windows no transport mode drives); the frame says which frame of a flight is on screen, counted from 1 over the flight's whole length, then the camera's name (which counts from 0, as the frame files do): `frame 556/1208 (fly0555)`, the same in every mode that renders flights, and in the raster flyby preview (since 0.389.0); when the run is not exactly that flight (a `-frames` subset, or several paths at once) its place in the run follows (`frame 556/1208 (fly0555; 57/101 this run)`); the shared forward flight of modes `A`/`B`, which renders every frame at once and shows the first, says so (`frame 1/600 (fly0000) shown; all 600 render at once`); a standalone camera in a multi-camera run reads `'cam' (2/3)`, a single still just its name; `-frame-label <text>` replaces the field (loom passes `frame 12/90` to each of its one-frame renders); the progress is **the same set of fields in the same order whatever the estimator** — `[<budget>] <elapsed>[ / <budget>]  ·  <photons>[ / total]  ·  <spp>[ / total]  ·  <batches>  ·  <throughput over the last minute>  ·  ~<noise>% noise [(target)]  ·  <reason>`, e.g. `[time] 0:58 / 1:00  ·  12.3M / 40.0M photons  ·  8 / 32 spp  ·  245.1k/s  ·  ~8.84% noise (target 2%)`, leaving out only fields the driver has no value for (a backward mode has no photons, a whitted preview no noise) and never one it does know; and last the **compute backend** actually in use — `GPU (NVIDIA GeForce RTX 4090)` (the real device name, so a multi-GPU box says *which* one) or `CPU (12 threads)` — so you can tell at a glance which scene/file the window is showing, how it's being rendered, how far along it is, and what's doing the work. The backend is reported from where the device is *resolved*, not from what `-device` asked for, so a `-device gpu` that fell back (no CUDA build, no free VRAM, an unsupported feature) reads `CPU` and says so; in the interactive explorer, where the raster preview and a `mode W` refinement run on the CPU while a path-trace refinement runs on the GPU, the label follows whichever pass produced the frame on screen. **The preview is pixel for pixel** (since 0.366.0): its window is per-monitor DPI-aware, so Windows' display scaling no longer stretches it — a 640×480 render covers exactly 640×480 screen pixels, where at 150 % scaling Windows used to draw it 960×720 and smooth it. It opens at the render's own size, fitted into a 1600×900 box measured at 100 % scaling (so 2400×1350 screen pixels at 150 %, and never past the monitor's work area — only a render bigger than that is shown reduced), except that a **small render opens magnified by a whole number** to at least 512 pixels on its long side at 100 % scaling (768 at 150 %: a 64×64 test render opens 12× larger, at 768×768), each image pixel an exact block of identical screen pixels — from 2× up the preview point-samples instead of smoothing, which would look more converged than the render is. (Before 0.366.0 a 64-pixel render got a window no wider than Windows' minimum, the image a postage stamp in it and no room for the title.) The picture is aspect-fit and letterboxed inside whatever size the window is dragged to, and moving it to a monitor with a different scale keeps its size in screen pixels. `-explore` and `-review` are pixel for pixel too (since 0.367.0): their control strips are laid out at the display's scale — the same apparent size as before, now drawn at full resolution — and `-explore` renders its view at the window's own screen resolution (see **resize the window** under `-explore`). `FTRACE_LIVE_SCALED=1` puts every window back the way it was before 0.366.0, stretched by Windows' display scaling, as an escape hatch. In an **absolute-exposure** scene (lights rated with `power`/`lumens`) a frame that would show as black is shown auto-exposed instead, and the title says `preview AUTO-EXPOSED: the absolute exposure is black (N stops under)`; the written image keeps the scene's own exposure (see **Absolute power**).<br><br>**When the render finishes the title says so**, leading with `✔ DONE — <why>` before everything else: `✔ DONE — noise target met  —  ftrace — scene.ftsl → png/out.png  —  mode R (backward ref)  —  [noise] 49.1s  ·  40133 spp  ·  817 spp/s  ·  ~0.50% noise (target 0.5%)  —  GPU (NVIDIA GeForce RTX 4090)`. `<why>` names the budget that ended it — `noise target met`, `time budget reached`, `photon target reached`, `sample target reached`, `stopped early` (Ctrl-C or `-stop`), or `stopped by an error`. Without this the only signal that a render had finished was that the progress text *stopped changing*, which looks exactly like a render still grinding through a long chunk between repaints; it matters most under `-keepwindow`, where the window deliberately outlives the render. The marker is a prefix rather than a suffix so it survives the left-anchored truncation of the taskbar button and a narrow title bar. |
| `-window-min` / `-minimized` | Like `-window`, but the window **opens minimized to the taskbar** instead of on the desktop. It is a fully live preview — frames are presented to it exactly as with `-window`, the title bar tracks progress, closing it still stops the render — you just restore it from the taskbar when you want to look, rather than having it put in front of whatever you were doing. It never takes keyboard focus even momentarily (`SW_SHOWMINNOACTIVE`, not `SW_MINIMIZE`, which activates the window first and would swallow a keystroke). The reason to want it: when several renders are launched in sequence — a parameter sweep, a flyby, a batch of validation stills — each one popping a window to the foreground makes the machine unusable for anything else, and the obvious workaround (drop `-window` entirely) throws the live preview away instead of just relocating it. Purely a display choice: the render and its output are unaffected. While the window *is* minimized (opened that way or minimized later) no frame is prepared for it — the title still tracks progress in the taskbar, and a restored window is redrawn at the next update and always gets the final frame — so a minimized preview costs nothing; with `-oidn -denoise` at 960×540 a repaint is ~0.2 s, up to 8 % of the wall clock otherwise (since 0.391.1). Combines with `-keepwindow`, which then holds the finished image in the still-minimized window. Implies `-window`. Also honoured by `-groom` (0.373.0): the tool opens minimized, unfocused. |
| `-keepwindow` / `-hold` | Like `-window`, but **don't auto-close** the live window when the render finishes — normally the window is torn down at process exit the instant the last frame completes, so a finished image only flashes on screen. With this set, ftrace keeps the final image up and blocks until you close the window yourself (handy for inspecting a quick `-raster` preview or a completed still), and the title bar switches to `✔ DONE — <why>` (see `-window`) so a held window can't be mistaken for one that is still converging. The held process gives the GPU back as the render ends (0.442.3): it keeps only the image it shows, so another GPU render can run beside it at full speed. Implies `-window`. |
| `-interval <s>` | Periodic image write / status line / ANSI `-preview` refresh (default 15 s). This is the **crash-safety** cadence — how often the PNG and the `.ftbuf` checkpoint are rewritten — and is deliberately *not* what drives the live window (see `-window-interval`). |
| `-window-interval <s>` | How often the `-window` live view repaints (default 0.2 s), independent of `-interval`. The two used to share one timer, which meant any render finishing inside one interval never showed a single live frame — a 5 s `-mode W` frame under `-interval 8` painted once, as the process was exiting, so the finished image just flashed and vanished. They are separate now because they want opposite cadences: rewriting a PNG and a multi-megabyte checkpoint five times a second is pointless disk churn, while repainting a window every 15 s defeats the point of having one. Repaint granularity is bounded below by the renderer's own chunk size (one chunk ≈ 0.15 s of GPU work, minimum 1 spp), so on a 480² `-mode W -spp 8` frame you get one repaint per spp — the first complete image lands after ~0.6 s instead of after 5 s. Measured cost of the extra repaints there: **+3.9 %** of render time (a repaint tone-maps and presents the whole frame, ~25 ms at 480²). The floor is adaptive — never less than the larger of this value and 12× what the last repaint actually cost — so a 4K film backs itself off instead of spending all its time painting. `0` means "every chunk, subject only to that budget". `FTRACE_WINDOW_DEBUG=1` logs each repaint and its cost. |
| `-raster` | Fast solid-shaded **preview** (no light transport): z-buffer the whole scene as flat-shaded triangles, one image per selected camera. Honours `-camera` and `-window` (a `camera_curve` flyby animates in the window; a single still becomes an **interactive fly camera** — Space/`+` fly forward, Shift/`-` back, move the mouse off-centre to steer (rate/joystick look, cursor stays visible), wheel = dolly (the step auto-scales to the distance ahead), Ctrl+wheel = bias that step, `C` = wall collision, `0` resets, `P` prints a paste-ready camera, plus **Clip/Reset buttons** in a panel below the image). See the preview note under **Render modes**, and `-explore` below to drop straight into this viewer at a flyby's first frame. **Viewing a bare mesh navigates differently (0.319.0):** when the thing opened is a model file rather than a scene (`ftrace model.glb`), holding the **left mouse button and dragging turns the model** — a turntable about its own centre, which stays framed as it turns. Walking a scene keeps the fly camera unchanged. The two gestures do not collide, so in object view all three are live at once: drag to rotate, Space/Shift to move in and out, and the off-centre hover to steer. Dragging never steers (the hover rate is held at zero while a button is down), which also makes a held button a way to park the cursor anywhere in the image without turning. Implemented as an orbit of the camera, not a transform of the geometry — identical on screen, and free. |
| `-raster-iso <n>` | Isosurface mesh fineness for `-raster` (cells along the longest bounds axis; default 96, `0` skips implicits) |
| `-raster-hidden` | Also draw `hide_camera` light panels in the preview (`-raster`, the bare `ftrace scene.ftsl` viewer, `-raster-gpu`). Off by default since 0.368.2: the preview leaves them out exactly as the render does, and says how many triangles it left out; this flag is for seeing where the studio flats are. Lighting is the same either way. |
| `-raster-curve-budget <n>` | Cap on the preview triangles spent tessellating **curve / fur strands** (default `12000000`, ~3.8 GB of preview geometry). Past it the round-cone tubes coarsen (10-sided capped → 6/4/3-sided → capless → flat ribbon), and only if the cheapest tube still busts the budget are whole **strands** thinned out. A groomed pelt is millions of segments, so without this a `-raster`/`-explore` on one would allocate tens of GB and appear to hang. Preview-only — the ray-traced modes intersect the analytic strands and ignore it. |
| `-raster-bench <n>` | Raster **frame-rate benchmark**: after the scene is built (and uploaded, on the GPU), re-render the first selected camera `n` times and report steady-state **ms/frame** (min/median/mean + fps) — the interactive explorer's per-move cost, measured independently of startup. With `-device gpu` also prints a per-pass breakdown (clearvis/project/raster/shade/clear/expose+encode/download, timed with CUDA events on the GPU timeline). Add `-window` and it also reports the **live-window present tail** — what handing each finished frame to the preview costs the render thread — because that tail used to be larger than the render itself and a backend speedup is only real if it stays small. With `-device gpu -window` it then runs a **second, zero-copy phase**: the same `n` frames rendered directly into the window's D3D11 texture, reported as one combined `render+present` figure (there is no separate tail to report — there is no handoff) plus its own per-pass breakdown, so the two presentation paths can be compared pass by pass on one run. Note that the zero-copy *median* pins at the display refresh (16.67 ms / 60.0 fps) because presenting blocks on vblank once both back buffers are queued — read **min** for the true pipeline cost. Writes the last frame to `-o` so backends/builds can be byte-compared. |
| `-see-through` / `-seethrough` / `-glass` | In `-raster`, render **clear** materials (dielectric / thin-film / filter / diffuse-transmit) as actually see-through instead of solid ghosts: each clear surface between the camera and the opaque background **dims** and **milkily hazes** what's behind it, cumulative with the number of clear surfaces crossed (no refraction, no coloured absorption). Order-independent, so overlapping glass needs no sort. See the preview note under **Render modes**. |
| `-glass-clarity <0..1>` | Per-surface transmittance for `-see-through` (default `0.85`; higher = clearer / less dimming). Passing it implies `-see-through`. |
| `-explore` / `-fly` | **Interactive fly-through** of a multi-frame flyby without rendering it. Seeds the interactive raster viewer at the **first frame** of the selected `-camera` path (e.g. `-camera fly`) and hands control to you: Space/`+` fly forward, Shift/`-` back, move the mouse off-centre to steer (rate/joystick look, cursor stays visible), wheel = dolly (the step auto-scales to the distance ahead), Ctrl+wheel = bias that step, `C` = wall collision, `T` = cycle the lit preview (see below), `0` resets the view, `P` prints a paste-ready camera block, close the window to finish. The flyby's frames are kept as a **camera-path timeline** in the panel below the image: **scrub/play/pause** across them, **lock** the camera onto the path (travel forward/back along it at a **cams/update** or **cams/second** speed), or release to fly freely — see **Interactive camera** for the full panel. Implies `-raster -window -keepwindow -no-meter`. Use it to preview/author a flyby camera without watching or writing every frame. **`T` — cycle the lit preview:** the still view cycles **raster → mode `W` → path-traced → raster**. The flat raster (default) is instant and is what you navigate with; the other two render the pose you are actually standing at. Whichever is active, the instant you move the camera it drops back to the responsive raster and re-renders once you settle, so navigation stays fluid. The scene-ignore flags (`-no-media`/`-no-env`/`-no-fluoro`, `-max-bounce`, `-direct-only`) apply to both, so you can strip/cap the scene for a faster preview.<br><br>**mode `W`** is the deterministic Whitted preview (see **Render modes**) on the **CPU**, so unlike the path-traced stage it works on **any scene** and needs no GPU — full spectral walk, all materials, media, environment, and the `-gi` one-bounce gather if you asked for one. It is **noise-free**, so it does not need to converge: the pose renders **once**. Because a mode-`W` frame costs anywhere from ~0.4 s (a Cornell box) to ~26 s (a gyroid labyrinth at 960×600), it is delivered progressively — a **coarse full-frame pass lands immediately**, then full-resolution **row bands** sweep down over it, with the band height continuously retuned from the measured cost of the previous band to keep the viewer responsive on fast and slow scenes alike. The title bar shows the percentage complete. Moving the camera simply abandons the unfinished rows. If the scene contains something that **de-heroes** the path onto one wavelength — a medium whose extinction varies with wavelength, a GRIN volume, or `-heroc 1` — or any participating medium at all (mode `W` samples a medium's free flights at random, so one pass of fog is grainy), the preview keeps adding passes up to 64 spp to resolve its colour (it was 16, which is still ~18% off the converged hue on a rain volume; movement abandons the refinement outright, so the extra passes only run while you hold still); on any other scene 1 spp is already exact and it stops there. Dispersive materials (glass, thin film, multilayer, grating, half-mirror, fluorescence) used to be on that list and no longer are: mode `W` splits the bundle at a dispersive vertex, so they are colour-correct in the very first pass — see the glass note under **Render modes**. **`-explore -mode W` opens straight into this preview** instead of the raster.<br><br>**path-traced** progressively traces the pose with the fast **RGB backward** tracer (the Stage-2 `-rgb` walk) into a resident GPU session: while the camera holds still the image **converges in place** (the title shows accumulated `spp`), so it ends up more correct than mode `W` — real multi-bounce GI — but it starts noisy, needs a CUDA GPU, and only works when the scene+camera are inside the fast-RGB scope (same scope as `-rgb`). When it isn't available the cycle **skips it**, so `T` becomes a plain raster ↔ mode `W` toggle. |
| `-no-meter` / `-nometer` | Skip the **exposure-lock metering pre-pass**. Normally a locked `camera_curve`/`camera_path`/`camera_orbit` group meters (up to 64 of) its frames up front to compute one shared exposure anchor, so the flyby doesn't flicker. With this flag that pre-pass is skipped and each frame **auto-exposes on its own** — faster startup (no metering the whole path), at the cost of possible frame-to-frame brightness flicker on an animated flyby. Implied by `-explore` (the interactive viewer auto-exposes per frame, so metering a whole flyby just to fly one frame is wasted work). |
| `-noclip` / `-nocollide` | Start the interactive fly-viewer with **wall collision off** (fly through geometry) — for placing a camera *outside* the room or *inside* glass. Collision is **on by default** (you can't fly through walls); press `C` in the viewer to cycle `slide` → `stop` → `noclip` live. See the fly-camera controls under **Interactive fly camera**. |
| `-anim <file.json>` | Edit a **loom `CurveDrive` sidecar** in the interactive fly editor (implies `-explore`). The editor's control points become the drive's N-dimensional points: channels 0–2 are the point you see and move in 3-D, channels 3+ are non-spatial values carried along per point. **Save** writes the reshaped curve back to the sidecar atomically, preserving the drive's name/mode/dims and every channel → scene-variable **binding**. A sidecar that doesn't exist yet is created on the first Save (from whatever control points the scene seeded), so this is also how you start a drive. See **Editing a loom animation drive** under **Interactive fly camera**. |
| `-loom <scene.py>` | Keep a **live loom process** alongside the window so the scene can be *re-derived*, not merely re-viewed. With `-anim` it turns the fly editor into a real animation editor: scrubbing asks loom for the scene as of that point on the drive, so the **bound scene variables** move in the viewport (loom does the curve sampling, so the preview can't drift from the final render), and the panel grows a **loom bind row** for editing channel → variable bindings and the channel count live. With `-viewer` it drives the loom sidecar viewer's **Live (loom)** panel instead (one control per `build()` parameter, plus the sweep axis). See **Editing a loom animation drive** and **Live re-derivation**. |
| `-viewer <sidecar.json>` | Open the **loom native viewer** on a scene-introspection sidecar (written by `loom.viewer.ViewerModel.save_sidecar`) instead of rendering — a Dear ImGui / Direct3D 11 window with the object list, dataset table, N-D curve pane, strip charts, modulator-DAG graph, Fields / Meshes tabs and (when the sidecar carries a `source` key) a Render tab that raymarches the real field in-process. Add `-loom <scene.py>` to make it **live**. See **Native viewer** in the README. |
| `-play` | With `-viewer`: open with the clock **already playing**, so a loop can be watched — or its per-frame cost read off the `[play]` breakdown printed to stdout — without clicking into the window. Ignored (with a printed reason) when there is no live loom channel or the sidecar advertises `frames = 1`. |
| `-prebake` | With `-viewer`: walk the clock **once** on open and keep every frame's adopted state in memory, then play out of that cache on a wall clock at the panel's `fps` rather than at loom's bake rate. Costs ~0.01 ms a frame to show, so the requested rate is actually delivered, and it makes scrubbing the frame slider instant too. The cache is dropped whenever a build parameter or `frames` changes — a cache built at other values is not a cache of what you are looking at. Same thing as the panel's **prebake** button; the flag exists so a played frame rate can be measured from a script. |
| `-prebake-cap <MB>` | Memory budget for `-prebake` (default `1024`, also settable live as the panel's **cap MB**). A walk that reaches the cap stops there and says where: the **prefix** it did fill still plays from memory and the remaining frames fall back to bake-paced play, so a long clock degrades instead of failing. Because that degradation is otherwise invisible until you hit it — a loop that runs at the target rate for its first half and stutters through the rest — the walk projects the whole clock's cost after 4 frames and prints it **before** committing: either `~19.4 MB/frame x 96 frames = ~1863 MB, fits the 1024 MB cap` or the shortfall together with the exact `-prebake-cap` value that would cache everything. The same suggestion is repeated on the cap-reached line. |
| `-resume` / `-checkpoint` | Resume from / always write a `<out>.ftbuf` checkpoint (modes `A`/`B`/`C`, `R`/`D`/`J`, `P`, and `M` when a single camera renders on the CPU; on the GPU, and for several cameras, mode `M` takes its shared photon-map path, which needs no sidecar, ignores both flags and says so). Under `-resume`, `-n` and `-spp` **add** that many to what the checkpoint holds, in every one of these modes (since 0.389.2 also mode `P`'s fixed budget and a fixed `-n` with a live window, which used to treat them as totals and so added nothing). **Modes `R`, `W` and `D` resumed to a total are byte-identical to one render of that total**, on the CPU and (since 0.473.2) the GPU: every sample's random stream is keyed by its pixel and its absolute index, however the render was split (`tools/check_resume.py`). Not under `-radcache`, whose schedule a resume draws anew, nor in the other modes (mode `J`'s light side, for one, is salted by where each call starts). A checkpoint that fails to load (wrong scene, mode or resolution, or truncated) is reported and the render starts from nothing. Under `-radcache` the sidecar also carries the radiance-cache table (sparse — occupied cells only), so a resumed render continues warm; see **The radiance cache**. The sidecar records the ftrace version that wrote it, and resuming one written by another version prints a warning: the two builds' samples are averaged, so if a fix between them changed how the render is estimated, delete the `.ftbuf` and start again. The checkpoint holds the film alone: a camera of mode `A`, `B` or `C` that sees a sky draws it over a copy at each write, so a resumed render has it as the first did, while `-topng` of the checkpoint does not (it says so; see **Converting existing artifacts to PNG**) |
| `-stop [<pid>\|all]` | **Stop a running render cleanly, from another shell.** `ftrace -stop <pid>` asks that render to do exactly what Ctrl-C does — end the current chunk (cut short and dropped where the mode can: modes D, J and M on the GPU and the CPU's sample-per-pixel modes, so the image holds only whole samples), write the final image **and** `.ftbuf` checkpoint, release the CUDA context through the graceful-shutdown path — then waits for it to actually exit, so it's safe to script a rebuild right after. `-stop all` targets every running render; a bare `-stop` just **lists** them (pid + scene → output). This exists because a render launched detached has no console to Ctrl-C into, and **force-killing ftrace mid-CUDA is a known way to wedge the NVIDIA driver into a TDR/bugcheck** — so never `taskkill /F` a render, use this. It also releases a window being held open by `-keepwindow`. Implemented as a sentinel file under `<temp>/ftrace/` (a `<pid>.run` entry per live render, a `<pid>.stop` to signal it, and a `<pid>.ack` the target writes back), which — unlike a named kernel event — crosses the session / window-station boundary between a detached render and the shell signalling it. Stale channel files are reaped by the next `-stop`: a `<pid>.run` left by a hard kill, a `<pid>.stop` nobody was left to consume, and an orphaned `<pid>.ack`, in each case only once the owning pid is gone.<br><br>**The wait is two-phase (since 0.205.1), because "nothing is listening" and "listening but busy" need different budgets.** The target writes `<pid>.ack` the moment its watcher consumes the sentinel — before it reaches a seam — so `-stop` allows **120 s to be acknowledged**, then **900 s** once it has been, printing `[stop] pid N acknowledged — finishing its current chunk…` and a 30 s heartbeat listing who it is still waiting on (unacknowledged pids are marked `?`). Before this, a mode-`M` GPU render was routinely reported as a *failed* stop while stopping perfectly correctly: its shortest seam was a whole frame's gather, which at delivery resolution with `-beams` runs for minutes. That is fixed at the root as well — the gather is now cut into ~0.25 s sub-launches that poll the stop flag between them (the sampling is unchanged; seeds depend only on the global sample index), and a chunk abandoned part-way is discarded whole rather than committed half-done, so a mid-gather stop writes exactly the image a stop at the previous chunk boundary would have. **The bidirectional camera pass (modes `D` and `J`) got the same treatment in 0.241.0**, and for the same reason: it polled the stop flag nowhere at all, so a stop could only land *between* spp chunks — fine while chunks are short, but mode `J`'s first 1-spp chunk on a scene whose beam map is large runs for tens of minutes, and such a render ignored three separate `-stop` invocations across half an hour and could not be ended without the force-kill this whole mechanism exists to avoid. It now polls per pixel, and (as with the mode-`M` gather) a chunk cut short is discarded rather than merged half-done — merging it while crediting a full spp would have baked a permanent dark band into the image. If the stop lands before the very first sample completes there is no image at all, and ftrace now says so (`[stop] interrupted before the first sample completed — nothing was written.`) instead of claiming one was saved. A stop that arrives while the process is still **loading the scene** aborts the load rather than being waited out: it prints `[stop] scene load stopped before rendering — nothing was rendered or written.` and exits **1** (no scene was built, so nothing could be rendered — the non-zero exit is the correct outcome, not an error in your `.ftsl`). Since **0.182.0** it covers every long-lived ftrace process, not just renders: a `-viewer` (loom native viewer) or `-explore` GUI is listed by a bare `-stop` and shuts down cleanly when targeted, its event loop polling the same flag a render polls and then leaving through its normal teardown (D3D11, the loom python child, the window). Also since 0.182.0 the **exit code is honest**: `0` only when every target is genuinely gone (a pid that was already dead counts, and reports `nothing to stop`), and `2` with `[stop] FAILED — still running after <n>s: <pids>` when one outlives the wait — previously it printed `stopped cleanly` and exited 0 regardless, so a stop that did nothing looked like a success. The failure text now distinguishes the two cases it used to conflate: an *acknowledged* pid is reported as having heard the request and still winding down (re-run `-stop` to keep waiting), while an unacknowledged one gets the old list of explanations. Nothing is ever force-killed either way. |
| `-stop-exit <code>` | Exit with `<code>` instead of 0 when `-stop` or Ctrl-C ends this render before its budget, so a driver can tell a part-rendered image from a finished one. loom's `render_range` passes `-stop-exit 75` to every frame and treats a frame that exits so as stopped (it leaves `<png>.stopped`, and a rerun resumes the frame). Separately, a mode J or M render whose light-side refresh traced nothing (something broke: an empty map from a pass that traced subpaths is an ordinary realization) stops there, writes the samples it has, says `stopped short: a light-side refresh traced nothing`, and exits **1** (since 0.434.31), so a batch does not take its frame for a finished one. |
| `-exposure-lock` | Share one auto-exposure anchor across all rendered cameras (no `camera_path` flicker); a per-path `exposure_lock [selector]` keyword instead locks just that path, metered from a chosen viewpoint (default the path `average`; also `first`/`index i`/`near x y z`/`camera "name"`). When every rendered camera is a frame of one path with an `exposure_lock`, the shared anchor is metered by that path's selector (since 0.474.18); otherwise it comes from the first frame rendered. **Process-local** — it can only share an anchor between frames rendered by *this* invocation; for a frame-per-invocation sequence use `-exposure-anchor` |
| `-exposure-anchor <v\|file>` | **Share one auto-exposure anchor across separate `ftrace` invocations** — the missing piece for a sequence whose frames are each rendered by their own process (loom's `render_range`, a batch script, a re-render of one frame). Implies `-exposure-lock`. With a **number** the anchor is used directly (no metering). With a **path**: if the file exists and holds a number that anchor is loaded and reused; otherwise this run meters and **writes** its resolved anchor there, so every later frame pointed at the same file develops at the identical gain. A run whose cameras are all frames of one path with an `exposure_lock` (one frame of a flyby, `-camera fly0042`) meters by that path's selector -- the average over its frames by default -- so the anchor is the one a render of the whole path in one process would lock to (since 0.474.16), with or without `-exposure-lock` given too; a run over cameras of no single locked path meters its first frame, as `-exposure-lock` does. A stop during that meter writes no anchor (since 0.474.17), so the next run meters afresh; once the meter has the anchor it is written at once, before the frames render (since 0.474.18). A raster preview (`-raster`, `-explore`) neither reads nor writes the file (since 0.474.18): its shading is not on the film's radiance scale. Also accepted by **`-topng`**, which is how a *finished* sequence is repaired from its `-hdr` PFMs with no re-render (see **Output**). Without it, per-frame metering can jump — the p99 anchor solves `area(L) = 1%` for a level, and on a scene with a bright compact highlight population the tail density is so thin (~0.25% of frame per octave) that the inversion is ill-conditioned, so a rotating highlight swings the anchor by a third of an octave (measured on `pastel_jack_ring`: 36% single-frame anchor step while every honest brightness measure moved ≤ 2.3%). This is not fixable in the statistic — see the `exposure_lock` notes and `known-issues.md` |
| `-hdr` | Also write a **32-bit float PFM** beside `-o` (`<out>.pfm`) holding the **scene-linear** image — the exact buffer the tone map consumes, with no exposure, no gamma and **no clamp**. Written on every periodic in-progress write too, so a still-converging render can be metered. Use it whenever you intend to *measure* rather than look: an 8-bit PNG tops out at white, and a caustic is by definition the brightest thing in frame — the highlight shoulder (see **Output**) keeps its hue a few times over white, but its core still saturates toward `#FFFFFF` and its peak-to-screen ratio is compressed away before any analysis can see it. (With `-shoulder off` the core prints as `#FFFFFF` with all three channels **equal**.) (Values are radiance in the film's own scale; peak/median ratios and chromaticity are exposure-invariant, so two renders shot at different stops stay comparable.) PFM is a 3-line ASCII header + raw little-endian `float32` RGB triples, raster order left-to-right **bottom-to-top**. Beside it goes `<out>.tone.txt`, a note of how the image was developed from it (the exposure compensation, the knee, absolute exposure, an aperture factor, a lock's auto-exposure level), which image file that is (its SHA-256, since 0.478.0) and which guide and AOV PFMs beside it are the render's (since 0.476.1), which `-topng`, `-denoise-shot` and `tools/grade_hdr.py` read: since 0.477.0 with every PFM, the default tone's too (0.475.2 to 0.476.1 wrote it only for another tone or for guides and AOVs, so a PFM with no note is an older build's); a PFM that could not be written leaves its note as it was. **`-o out.pfm` is not a way to get one** — `.pfm` is not a recognised output extension, so that writes a tone-mapped 8-bit PPM under a `.pfm` name, which looks like a PFM to everything except a reader that checks the header. `-hdr` is the only way. Develop a rendered PFM sequence with `tools/grade_hdr.py`, which reproduces this table's own exposure, highlight shoulder (`--shoulder`) and sRGB transfer exactly (verified pixel-identical to 1 level), develops each frame as its tone note says unless a flag replaces that part (`--absolute`/`--no-absolute`, `--exp-comp`, `--anchor`, `--per-frame-auto`, `--shoulder`; `--no-note` reads none; since 0.475.4) -- a frame whose note records no lock's level at its own level, as its render metered it, so a flagless run reproduces a locked sequence, one metered frame by frame, or a directory of both (since 0.476.0), and frames with no note (before 0.477.0, whose lock nothing records) at the level of the first of them with light in it, which it says (one under 1 % lit before it shows at exposure 1 and sets none, as the render's lock passes over a near-black frame; since 0.478.0) -- skips the guide and AOV PFMs beside the frames, and adds a keyframed EV ramp -- so a flythrough whose shots differ by several stops can be graded after the render instead of being locked to frame 0's anchor. **ftrace warns when you do it** (since 0.300.0) — the failure is otherwise silent and the file looks right, and it has already cost a measurement in this repo: an A/B scored on auto-exposed 8-bit, where the exposure normalises away the very mean-radiance difference being measured. |
| `-oidn` (and `-oidn-noguides`, `-oidn-guide-spp <n>`, `-oidn-write-guides`, `-oidn-quality <q>`, `-oidn-device <d>`) | Denoise every written image and the live window with Intel Open Image Denoise, guided by albedo and normal images ftrace traces for each camera. Needs OIDN's DLLs (not bundled); see **Learned denoising (`-oidn`)** under **Output** |
| `-exposure <c>` / `-ev <c>` | Override the exposure **compensation** for every rendered camera (a relative stop multiplied on top of the p99 auto-exposure; `1.0` = neutral), replacing the per-camera film `exposure`; `0` or below leaves each camera its own. Applies to both the real render and the `-raster` preview — handy when a scene's authored `exposure` (tuned for the physical integrator's bright highlights/caustics) blows out the flat-shaded raster. Its value must be one number: `-ev 2,5` is an error, not `2` (since 0.476.0; `-topng -ev` reads it the same way) |
| `-shoulder <k\|off>` | The tone map's **highlight shoulder** for every rendered camera, replacing each film's `shoulder` (since 0.475.0). Above the knee `k` a pixel's brightest exposed channel rolls off smoothly toward white instead of clipping, the whole pixel scaled so it keeps its hue; at or below it nothing changes. `k` is above 0 and below 1 (the default, when neither the film nor this flag says, is **0.9**: where the auto-exposure puts the 99th percentile, so ~99 % of an image's pixels are untouched); `off` (or `1`) is the plain per-channel clip of the versions before. Applies to the written image, the live window, `-preview` and the `-raster` preview alike; the `-hdr` PFM and the `.ftbuf` are scene-linear and never see it, but record it (the `.ftbuf` in itself, the PFM in a `.tone.txt` note beside it), so `-topng` and `-denoise-shot` develop them with it. Also accepted by `-topng` and `-denoise-shot`, where it replaces the recorded knee. See **Output** |
| `-stereo <mode>` | **3-D stereoscopic output** (stills *and* movies). Renders each camera **twice** — a Left/Right eye pair — and composites them into the `-o` image. `mode` picks the fusion: `sbs` (side-by-side **wall-eyed**, L\|R), `cross` (side-by-side **cross-eyed**, R\|L), `anaglyph` (**red-cyan** Dubois glasses, the default kind), or `anaglyph-gm` (**green-magenta** Dubois). Uses the correct **off-axis** rig — two *parallel* cameras offset along the camera right axis with **asymmetric (sheared) frusta** sharing a convergence plane, so there's **no vertical parallax** (toe-in's eye-strain cause). Both eyes share one auto-exposure anchor, so L/R — and every frame of an exposure-locked `camera_path` — tone-map identically. Rectilinear cameras only (a fisheye camera renders mono, with a warning). See **Stereoscopic 3-D** below. |
| `-eye-sep <m>` | Interocular (eye-to-eye) distance for `-stereo`, in metres. Default `0.063` (63 mm, average human). |
| `-view-dist <m>` | Viewing distance (eye-to-screen) for `-stereo`, in metres. Default `0.6`. Used to derive the screen width (screen shows the camera's horizontal field at this distance) when `-dpi` isn't given. |
| `-dpi <n\|auto>` | Screen pixel density for `-stereo`. With a number, screen width `= resX·0.0254/dpi`. `auto` reads the Windows **logical** system DPI (a rough hint — often 96; not the panel's physical pitch). Omit it (the default) to instead derive screen width from `-view-dist` × the camera FOV. |
| `-convergence <m>` | Convergence-plane distance for `-stereo`, in **scene units** — the depth that lands at the screen (zero parallax); nearer objects pop out, farther recede. Default: the camera's **look-at target** distance. |
| `-stereo-keep-eyes` | Keep the intermediate per-eye PNGs (`<out>_<cam>__eyeL/​R.png`) that `-stereo` writes before compositing, and the files beside them (checkpoint, `-hdr` PFM and tone note, guides and AOVs). By default each eye's PNG and checkpoint are deleted once the composite is done; with `-hdr` each eye's PFM, tone note, guides and AOVs stay (they are the HDR output: the composite has no PFM), and their paths are printed (since 0.478.0), and without it they go too. |

**Diagnostics / self-tests:** `-checkbvh`, `-bvhstats`, `-checkimplicit`,
`-checkcurve`, `-checkfur`, `-checkfurgrid`, `-checkfurvol`, `-checkcellwalk`, `-checkpmgrid`, `-checkcontainer`, `-checklens`, `-checkfluoro`, `-checkfog`,
`-checkthinfilm`,
`-checkmultilayer`, `-thinfilmswatch`, `-checkgrating`, `-checkupsample`,
`-checkgrid`, `-checkscatter`, `-checkvnoise`, `-checkworley`, `-checkgabor`,
`-checkbluenoise`, `-checkfnoise`, `-checkstochtile`, `-checkreaction`, `-checkcurv`,
`-checkcavity`, `-checktrinormal`, `-checkmesh`, `-checkprefer`, `-checkpaths`,
`-checksdf`, `-checksun`, `-checkbind`, `-checkprop`, `-checkhair`,
`-checkarray`, `-checklattice`, `-checknd`, `-checkpatops`, `-checkdevhits`. Each runs deterministically without a scene and prints
`PASS`/`FAIL`. (`-misaudit` / `-misaudit-poison` and `-checkjsurfw`, described at the end of
this section, are also diagnostics but need a scene — they instrument a live render's MIS weights;
so does `-rtbench`, a benchmark, below.)

`-checkpatops` guards **the pattern VM against itself**. The VM is implemented three
times — `patternEval` on the host, the fp64 device template `dPatternEval`, and
`dPatternEvalF`, an FP32 twin that is what the sphere-trace march actually runs — and none
of the three switches has a `default:` case. So an opcode that one of them has never heard
of is not a compile error and not a crash: the node is skipped, the operand stack is left
one short, and the program returns the wrong slot. When that happened to an isosurface
field the field read `0` everywhere, never crossed the isolevel, and the surface simply was
not there — which looks like an empty scene rather than a broken shader, and took a bisect
across four backends to localise. The check builds one minimal well-formed program per
opcode (operand count from `patOpStackEffect`, the VM's own arity table), evaluates each on
all three, and compares. Inputs are deliberately non-zero, *including* the `d4`…`d12`
extra-dimension bank, because a skipped opcode returns `0` and zero inputs would make
"skipped" and "evaluated" indistinguishable. Opcodes with an arity that cannot be read from
the node alone (`grid:`, `scatter:`, whose arity is the named table's dimensionality) are
reported as skipped rather than silently passed. Three opcodes are **exempt by
declaration**, printed with their reason on every run: `spec:` is host-only (the compiler
accepts it only inside an `upsample` body, which the loader evaluates at load time), and
`curv` / `cavity` / `fw` are absent from the FP32 VM because a field march has no surface to
measure them on. That table is half the check — a VM that silently drops an opcode and one
that was never meant to have it are indistinguishable from the outside, so the only thing
that separates them is a written-down decision. It also checks that a hit within rounding of a
pattern's step reads the outside of the surface (a floor at `y 0` under `floor(4*y)` and the
built-in checker's cell walls, facing up and down, seen from both sides; a sphere under
`step(0.5, r)`, including one hit from 100 km), and that a light sample reads an emission
pattern as a hit there does. `tools/check_pattern_seam.py` renders the same on both devices.

`-checkdevhits` holds **the GPU's intersectors to the CPU's**. The device traces in float with
its own twins of every intersector, kept in step by hand. The check builds one small scene
(spheres, quads and isosurfaces, opaque and glass, a curve, and an instanced smooth mesh),
traces the same rays on both -- from either side of every surface, from 3 km, and into the
instance's silhouettes -- and compares every field of every hit: material, t, point (within
the float ray's own precision), normals, which side the ray came from, the pattern hair's
scale, curvature, strand radius, vertex colour, and the height above the surface and the side
a pattern reads there. It also hands each device intersector alone a hit record full of another
primitive's values, which every field it owns must overwrite as its host twin does. Prints the
first mismatch of each kind. Skips (and passes) without a CUDA device.
`-rtbench` (with a scene) times **OptiX's ray traversal on the RT cores against the CUDA walk the
renderer traces by** (GPU-RT-CORES in known-issues.md), on the same rays through the same scene: one
through each pixel's centre of the first camera, a cosine bounce from each surface those meet, and a
shadow ray from each such surface to a point drawn in the scene's box. Each set is traced by three
arms: **CUDA** (the renderer's own walk, with the hit record it fills), **OptiX** (traversal alone)
and **+fill** (OptiX, then the same hit record made from its hit: what a port would pay). It prints
the median time of a launch over 20 repetitions of 10 launches an arm (the arms' order rotating,
after a warm-up), the speedups of traversal alone and with the fill, and how far the two agree: hits
only one of them found, a `t` more than 1e-4 apart (relative), a different material. A shadow ray
has no record, so no fill. It traces only scenes of triangles and instances that
hold still, which is all OptiX traces yet; `scenes/rtbench_meshes.ftsl` (2.4 M triangles, 15
instances) is made for it. Needs an RTX-era card and an R590 or later driver, and an ftrace built
with the OptiX headers.
`-checkpaths` guards **asset path resolution** (see *Where asset paths
are looked for*): it builds a throwaway project tree in the temp directory, `cd`s
somewhere unrelated, and asserts that a scene loads from there with its texture found
via the scene's *parent* directory, that an absolute path is returned unchanged, that an
unresolvable path is returned unchanged (so the loader's own error still quotes it),
that the working directory still wins over the scene directory, that the scene-directory
scope is popped on the way out, and that engine data (`data/glass`) resolves relative to
the executable. `-checkprefer` guards **`prefer { … } else { … }` resolution**: it loads
seven in-memory scenes covering the three outcomes a trial build can have (didn't build /
built but unrenderable in this mode / renderable), and asserts the distinction that matters
— a branch that failed to build is never a usable fallback, so a scene whose every branch
fails must fail to *load* rather than quietly resolve to an empty scene. It also pins the
single-node fast path (which keeps the resolving trial as the final scene), the multi-node
rebuild, and the ordering rule that a later node's unbuildable branch must not sink an
earlier node. `-checkmesh` guards the **mesh importers**: it writes one unit cube in
six encodings (OBJ quads, PLY ascii / binary-LE / binary-BE, a "noisy" splat-shaped PLY
whose vertices carry unknown scalar and list properties around an entirely ignored
extra element, and STL binary / ascii), loads each, and asserts the six produce an
identical set of triangles — so a format can never quietly disagree with the others
about what a file means. It also pins authored-normal preservation and the four ways a
load is *supposed* to fail loudly: a face-less point-cloud PLY (refused, and told it is
a point cloud), a file whose contents aren't the format its extension claims, a
truncated body (the recoverable prefix is kept and reported), and out-of-range face
indices (dropped and reported). `-checkcurve` guards the `curve` primitive: it cross-checks the
round-cone intersector against the exact analytic SDF, the degenerate
one-sphere-swallows-the-other case against the analytic ray–sphere test, `anyHit`
against the full path (with half the origins *inside* the fiber), watertightness at
chain joints, the four bases' flattening, and the **fp32 conditioning** of the quadric at
fiber scale (the same code instantiated at `float`, as the CUDA megakernel runs it) —
see **Curves and fibers** above. `-checkfur` guards the `fur` generator on top of that,
in seven sections: roots on the surface, area-uniform root distribution, determinism
across seeds, growth never pointing into the skin, clumping that collapses tips without
moving roots, a well-formed segment chain, and a regression on the loader-ordering trap
that once made a whole groom generate zero strands silently — see **Grooms** above.
`-checkcellwalk` guards the **lattice walk** every grid march shares (a medium's majorant grid,
the fur coat's, a fire's emission grid; `cell_walk.h`), in five sections: on random lattices and
rays (axis-aligned and a hair off an axis among them) the stretches tile the ray's clip to the box
in order, each in the cell it names; a ray leaving a cell plane a hair off its axis, whose crossing
rounds to behind the walk, never steps back; a zero direction hands back one stretch and a NaN
direction at most one; the fire's t² integral matches a fine midpoint sum; and a NaN end hands back
none (last, as a walk that missed it would hang there).
`-checkfurgrid` guards the **fiber-density grid** behind `-dual-grid`, in five sections, and
is unusual in that it validates a mean-field model against the *shipping* curve intersector
rather than against another closed form: mass conservation (`Σ rℓ` deposited equals `Σ rℓ`
built, exactly), the orientation tensor's rank-1 and isotropic limits, `σ_t` against a brute
force sum over every segment, the **expected crossing count** `∫σ_t dt` against the number of
strands 200k real rays actually hit (which is where the +3.98% Jensen bias is measured — it
comes out at +0.81% ± 0.65% where the fibers are locally parallel), and the DDA march against
a 400k-step Riemann sum through the same field. Two of its sections exist because earlier
drafts got a *wrong* answer that looked right: capsule end caps are 5% of an isolated
segment's cross-section (and correctly zero for a chained strand), and a coarse grid straddling
a density taper dilutes σ_t along exactly the rays being measured, by almost exactly enough
to cancel the Jensen bias.
`-checkfurvol` guards the **aggregate scattering model** that turns those grid cells into a
participating medium, in ten sections: the symmetric eigensolver; the startup table that
inverts the **Bingham** distribution's second moment (worst error 1.2e-3 over the whole space
of eigenvalue triples); the reconstructed orientation distribution's own second moment against
the cell's `T`, plus its *first* moment where the sign rule is exact; the round trip from an
offset `h` to a virtual fiber normal and back; the Jensen factor against its 1.0398 bound; and
— the section that decides whether the far tier is worth having — the aggregate's directional
response against **explicit fiber populations**, as L1 error over the whole outgoing sphere.
That last one is what rejected two cheaper orientation distributions: a Watson mixture turns a
girdle into two orthogonal lobes (0.43) and an ACG smears a combed clump (0.26), where the
shipping Bingham measures 0.006 / 0.080 / 0.040 / 0.023 on parallel / combed / isotropic /
girdle. Its tolerances sit just above those numbers on purpose, so a regression in the ODF
family is caught rather than tolerated. The last two sections cover the medium itself: the
16-byte-per-cell ODF cache the far tier reads instead of re-running an eigendecomposition per
collision, and the **free flight**, which is sampled by exact inverse-CDF inside the DDA
rather than by delta tracking (`σ_t` is piecewise constant along a fixed ray, so no majorant
is needed — and a coat, a thin skin of dense cells in a mostly empty box, is the case delta
tracking handles worst). That one is falsifiable and so worth having: the survival probability
over a segment must be exactly `exp(−τ)` for the same `τ` `-checkfurgrid` §4 already tied to
the number of strands real rays hit. The last two sections guard the machinery *around* the
medium rather than the medium itself: §9 the near/far transition (`-fur-lod`), and §10 the
**hair-free BVH** — the second acceleration structure a skip-hair query traverses. §10 is a
pure-optimisation check, and the two ways such a thing can go wrong are the two it tests: the
filtered tree numbers its primitives differently, so a bad remap would decode a leaf as the
wrong primitive and silently lose a wall; and it must agree with `isHairCurve` about what a
fiber *is*, since grass and wire are curves too and have to keep blocking. Both queries are
run over 20 000 rays on a scene mixing all four populations, once on the filtered tree and once
with the remap swapped out so the old leaf-rejection path runs, and any disagreement fails.
`-checkhair` guards the **fiber BCSDF** (Marschner's R / TT / TRT lobes in Chiang's
energy-conserving form, plus Yan's medulla and Zinke's dual scattering) in eleven sections. A hair BCSDF that is subtly wrong still looks
like hair, so every claim is a number rather than a picture — and wherever the physics
allows it, an *exact* number rather than a Monte-Carlo estimate. Because the lobes
separate into a longitudinal `M_p`, an azimuthal `N_p` and an attenuation `A_p`, and each
of the three is normalised on its own domain, the white-furnace test reduces to the
algebraic identity `Σ_p A_p = 1` — which telescopes exactly, and is asserted to `1e-12`
instead of the ~3 % a sphere-uniform estimator could manage against a lobe this narrow.
The rest: the two `M_p` branches agree beyond their analytic `exp(-2/v)` gap; `M_p` and
`N_p` integrate to one under deterministic quadrature; the trimmed-logistic sampler
inverts its own CDF; `sample()` returns exactly the `f` and pdf that `f()` and `pdf()`
report, and its empirical density matches; absorption darkens monotonically while the R
lobe — which never enters the fiber — survives an opaque one; the three lobes peak within
0.02° of the azimuths Snell predicts at impact parameter `h = 0.6`, and a 3° cuticle tilt
moves the R highlight by 2.97°; and `h` is recovered from the hit geometry to 5e-14.
The medulla adds two of its own: the six-lobe furnace still closes to `2e-16` over 405
(κ, σ_s, g, h, θ) combinations, and the one piece of the model that is *not* Yan's — the
analytic stand-in for their unpublished `C^M` / `C^N` tables — is pinned against a
brute-force Henyey-Greenstein random walk through the core, which it tracks to 0.003.
[Dual scattering](#dual-scattering--dual-scatter) adds a section of pure algebra: the
forward/backward split reproduces the furnace total exactly (`ā_f + ā_b = 1` to four
decimals at every inclination, medullated or not) and falls with absorption; Zinke's
triple sum over `(i, j, k)` collapses to a single sum weighted by `n(n+1)/2`, which
reproduces his own closed form to `6e-16`; and `Δ̄_b`'s two coefficients, summed in closed
form, show that eq. 16 as printed is *first-order* wrong in `u = a_b²/(1−a_f²)²` while the
same expression with one sign flipped is second-order accurate — a sign typo in the paper,
demonstrated rather than asserted.
`-checkcontainer` guards the isosurface container clip: rotating an
isosurface must not change what a ray sees, so it builds the same solid twice
(axis-aligned and rigidly rotated) and checks that correspondingly rotated rays
return identical hit distances. `-checklattice` guards **mode W**'s deterministic
sample lattices: first the structural contracts (the digit scramble is a bijection,
`radicalInverseScr(b, 0) == 0` exactly so sample 0 stays the mirror direction /
specular order / median λ, the first *b* points are a permutation of the *b*-point
grid, and 16 samples span at least half the unit interval in every base), then a
**bit-exact** CPU-vs-GPU sweep over every lattice helper. Mode W has no Monte-Carlo
noise for a device mismatch to hide behind, and these helpers are pure
integer-and-`double` arithmetic on both sides, so unlike a rendered image they must
agree to the last bit — a CUDA build compares them directly, a CPU-only build reports
that half as `SKIPPED`.

**`-misaudit` / `-misaudit-poison`** are different in kind from the `-check*` family: they
need a scene, because they instrument a real render. `-misaudit` cross-checks **every CPU
bidirectional MIS weight** (mode `D -device cpu`, and mode `J`) against a second,
independently written implementation of the balance heuristic. The shipping one is PBRT's
*relative* form — it never builds a path density, only ratios, telescoped one vertex at a
time — so an off-by-one in a ratio loop yields a plausible weight rather than a crash. The
reference computes each strategy's path density **outright** and divides, summing in logs
because the products overflow doubles in both directions. At the end of the run ftrace
prints how many weights were checked, how many disagreed by more than `1e-9`, and the worst
relative difference with the `(s, t)` it occurred at. It changes no pixel; it only costs
time. **`-misaudit-poison`** is the negative control: it breaks the reference on purpose
(omitting the density swap that the eye half needs, since a camera-side subpath is walked
against the unified path's direction), so the run **must** report disagreements — if it
does not, the audit is vacuous and ftrace says so in as many words. Run it whenever you
have reason to doubt that the clean runs mean anything.

**`-checkjsurfw`** also instruments a real render: mode `J` on the GPU with `-jsurf`. It holds
**the device's point-merge MIS weights to the CPU's**, including the per-wavelength tables a
weight carries where a medium's extinction varies with wavelength. The render's first call
records the camera subpaths of its first 4096 samples in key order (every pixel's first sample before any pixel's second), and the weight's camera half at every
point-merge site on them. The CPU then rebuilds the same halves from those same vertices with
its own code and requires every field, every table bin, which vertices are merge sites, and the
weight itself at a spread of photon states and wavelengths to agree (to `1e-4` of themselves: the
GPU traces in fp32). The merge constants it derives from the render's own maps. Where the tables
are on, its negative control is built in: read one bin off, the CPU's weight must move away
from the GPU's somewhere, or the scene had nothing chromatic to hold, and the run fails; a scene
whose extinction is flat holds the weight's single-wavelength terms instead. It prints its
verdict at the end, as `-misaudit` does, and a run that never reached a mode-`J` device call
fails too. `tools/check_jsurfw.py` runs it on three scenes.

**Scene front end:** the shared grammar parses every `.ftsl`, with no flag to
configure. `-legacy-parser` and `-validate-grammar` were retired in 0.79.0; they are
still accepted but print a notice and do nothing. See **The shared grammar** above.

---

## Output

Images are written as **PNG** (24-bit RGB, 8 bits/channel — no alpha), **JPEG**
(q95), or binary **PPM (P6)**, chosen by the output file extension, tone-mapped from
the internal linear spectral film to 8-bit sRGB. Long renders can checkpoint to
`<out>.ftbuf` and resume deterministically.

**The tone map.** Each pixel's linear colour is multiplied by the exposure (the auto-exposure,
which puts the 99th percentile of the pixels' brightest channel at 0.9, times the camera's
compensation; or the absolute gain), then passed through a **highlight shoulder**, then encoded
with the sRGB transfer curve and rounded to 8 bits. The shoulder (since 0.475.0) is a knee `k` on
the pixel's brightest channel `m`: at or below it the pixel is left exactly as it is; above it the
whole pixel is scaled by one factor, so that `m` lands on

```
k + (1-k)(m-k) / ((m-k) + (1-k))
```

which leaves the knee with slope 1 and approaches 1 (white) as `m` grows. A highlight that a plain
clip would flatten to `#FFFFFF` therefore rolls off and **keeps its hue**, and a caustic's or a
lamp's colour survives into the PNG until it is several times over white. The default knee, 0.9,
sits where the auto-exposure puts the 99th percentile, so ~99 % of an image's pixels encode
exactly as they did with no shoulder; measured on 167 ordinary renders before it shipped, 99.4 %
of pixels were bit-identical and the pure-white pixels were 10x fewer. Set it per camera with the
film's `shoulder <k|off>` (FTSL.md §14.2) or for every camera with **`-shoulder <k|off>`**, which
wins; `off` is the plain per-channel clip of the versions before, byte for byte. The live window,
`-preview` and the `-raster` preview (CPU and GPU alike, byte-identical) use the same curve as the
written image. The `-hdr` PFM and the `.ftbuf` checkpoint are scene-linear and never see it, but
they record it, with the camera's exposure compensation and whether its exposure is absolute (since
0.475.2), and the auto-exposure level a lock developed the image at (since 0.475.4): the checkpoint in
itself, the PFM in a `<out>.tone.txt` note beside it -- written with every PFM since 0.477.0, the
default tone's too (before, only for another tone or, from 0.476.1, a render that wrote guides or
AOVs), so a PFM with no note is one an older build wrote. The note's lines are `exposure`,
`shoulder` and `absolute`, `aperture`, `anchor` and `gain` where they are not the default, `image
<sha256>` (from 0.478.0) -- the SHA-256 of the image file beside the PFM that the note describes, so
an image a later render wrote there without `-hdr` is told from it -- and (from 0.476.1) `aovs <n>`
with an `aov.<name> <content key>` line for each guide or AOV PFM beside the image that is the
render's own, `aovs 0` saying none is. So `-topng` develops a checkpoint or a PFM, and
`-denoise-shot` and `tools/grade_hdr.py` a PFM, the way the render developed it. A note line or a
checkpoint field from a later build is passed over, with a warning, and the rest still read; a note
`-topng` rewrites in place (below) keeps such lines as they were (since 0.478.0).

The files a render writes and rewrites -- the image (the periodic writes included), the `-hdr`
PFM, the `.ftbuf` checkpoint, the `-savemap` photon map and the `-exposure-anchor` file -- go to
`<file>.tmp` first and are then moved over `<file>`: a viewer or a script polling the output never
reads a half-written file, and a crash or a full disk mid-write leaves the last good one. If
something holds the file (a backup program or virus scanner on a just-written image), the move is
retried for up to 10 s; a viewer that keeps the file open while sharing writes gets it rewritten
in place after 2.5 s. A read-only target fails at once.

**Converting existing artifacts to PNG** — `ftrace -topng <in> <out.png>` re-encodes
an artifact to a 24-bit PNG *without re-rendering*:

- a **`.ppm`** (binary P6, 8-bit) is copied to PNG losslessly;
- a **`.ftbuf`** resume-checkpoint has its **raw film developed with the tone its render
  recorded**. The checkpoint records the camera's exposure compensation (its film's
  `exposure`/`iso`/`shutter`, or `-ev`) and, apart from it, the camera equation's aperture factor
  an absolute-exposure mode-B camera with an `fstop` takes; its highlight knee; whether the scene's
  exposure is absolute (`power`/`lumens`); and the auto-exposure level the image was developed at
  when a lock set it rather than the frame's own meter (`exposure_lock`, `-exposure-lock`,
  `-exposure-anchor`, a stereo pair). A checkpoint written before 0.475.2 records none and develops
  at the defaults (p99 auto-exposure, knee 0.9); a record that cannot be read is said and passed
  over. It is the raw film and only that: **no denoiser runs unless this command line asks for
  one** (`-denoise`, `-oidn`, below), and for modes A, B and C **the sky the camera sees directly
  is not in it** -- each write of the render draws it over a copy of the photon film, from the
  scene, which `-topng` does not have. The checkpoint records that the camera saw a sky (since
  0.477.0; one from 0.475.4 to 0.476.1 says so too), and `-topng` warns that the image is without
  it: the render's own PNG and `-hdr` PFM have it. So with no flags the PNG is the render's own,
  byte for byte, for a render that ran no denoiser and saw no sky; the render's `-hdr` PFM is
  always its final image, which **`tools/grade_hdr.py`**, **`-denoise-shot none`** and loom's
  `stabilize_exposure` develop (see **`exposure_lock`** under **Cameras**). A `-resume` is not
  affected: a resumed render draws the sky from its scene at each write, as the first run did. A
  mode-P checkpoint (`FTPCM0x`) cannot be developed this way at all: composing its two films needs
  the scene. *(0.475.4 to 0.476.1 recorded the denoisers, the guides and the sky's own sums too,
  and repeated them unasked, rewriting the record when `-topng` wrote over the render's image; this
  build passes over those entries, and a `<out>.png.ftbuf.sky` sidecar 0.476.x wrote is dead,
  removed by `tools/clean_outputs.py`.)*
- a **`.pfm`** a render wrote with `-hdr` (since 0.477.0) is its **final linear image** -- denoised,
  the directly seen sky in it, before any exposure -- developed with the tone note beside it (one
  written before 0.477.0 at the default tone has none, and develops at the defaults), the flags below
  replacing their part; so with no flags the PNG is the render's own, to the PFM's float precision (now
  and then a channel a level apart: the render tones doubles). Developed **into the PNG beside
  it** (`-topng x.pfm x.png ...`), the note is written again to describe that PNG -- its level, its
  compensation, its knee, and the record of the AOVs beside it as it was -- and the PFM, which is the
  image and has not changed, is not; a later `-topng`, `-denoise-shot` or `tools/grade_hdr.py` with no
  flags develops that PNG again. This is how loom's `stabilize_exposure` re-tones a sequence. Since
  0.478.0 only over the image the note describes (its `image` line): a PNG written there since -- a
  render to the same `-o` without `-hdr`, or `-topng` of the checkpoint -- is newer than the PFM, and
  re-toning would put the older image in its place, so it is **refused** (exit 2) and both stay as
  they are; develop the PFM into another output to look at it, or delete the PNG first if it is to go.
  A note written before 0.478.0 names no image and is taken at its word. The denoiser flags are
  ignored for a PFM, with a warning: its render's denoisers ran already (`-denoise-shot` denoises a
  shot's PFMs).
- **`-hdr`** writes the developed linear image as a PFM beside the PNG, with its tone note
  (above); without it `-topng` writes no PFM and no note. It **never writes over a PFM already
  there** (since 0.478.0; refused, exit 2, before anything is written): that is a render's final image
  -- denoised, the sky it saw in it, which a checkpoint's raw film lacks -- or some other image. So
  `-topng x.png.ftbuf x.png -hdr` over a render's own image is refused, and without `-hdr` the PNG
  changes and the render's PFM and note stay as they were. Give the output another name, or delete the
  PFM first if it is to go. The note of a PFM developed from a checkpoint says nothing of the guides
  and AOVs beside it (no `aovs` line: a checkpoint does not record which its render wrote), so
  `-denoise-shot` uses them only with `-unrecorded-aovs`.
- **Nothing is written over the input itself**: `-topng x.pfm x.pfm` (a typo for `x.png`), or a
  checkpoint named as its own output, is refused (exit 2) -- the PFM is the render's only final
  linear image.

A trailing **`-ev <c>`** replaces the recorded compensation — the aperture factor stays, so
`-topng -ev 2` writes what a render with `-ev 2` writes; `0` or below keeps the recorded one, as a
render's `-ev 0` keeps the camera's, and anything that is not one number is refused (since 0.476.0:
the render's flag is read by the same rule, so a render's flags can be handed to `-topng` as they
are) — so you can **re-develop a finished render brighter or darker without paying to render it again** —
useful when a scene's p99 anchor is dominated by a small very bright source (an arc, a filament)
and leaves the rest of the frame too dark:

```
ftrace -topng out.png.ftbuf out_bright.png -ev 3
```

`-ev` applies only to a `.ftbuf` or a `.pfm` (which still hold linear images); on a `.ppm`
input it warns and is ignored, since that file is already 8-bit sRGB. *(Before 0.102.1 `-ev` was
silently dropped on this path — `-topng` runs before the main argument loop.)*

A trailing **`-shoulder <k|off>`** develops it with another highlight knee than the one it records
(see **The tone map** above). Like `-ev`, it applies only to a `.ftbuf` or a `.pfm`.

A trailing **`-exposure-anchor <value|file>`** instead replaces the per-image p99
auto-exposure with a **shared** anchor, which is how a finished *sequence* is repaired
without re-rendering a single photon: develop every frame's `-hdr` PFM at one gain and
the frame-to-frame brightness flicker of independent metering disappears (each frame's note then
records the level).

```
ftrace -topng frame000.pfm frame000.png -exposure-anchor anchor.txt   # meters, saves
ftrace -topng frame001.pfm frame001.png -exposure-anchor anchor.txt   # loads, reuses
```

Like the render-side flag, a bare number is used as-is and a path is
load-if-present / meter-and-save otherwise; it replaces a level the checkpoint or note records. A
level `-topng` metered and cannot save to the file is an error, and exit 1 (since 0.478.0; a render
only warns, its images being written); a frame under 1 % lit asks for no level and saves none.
`-exposure-anchor` also applies only to a `.ftbuf` or a `.pfm`. See **`exposure_lock`** under
**Cameras** for why per-frame metering jumps and for loom's `stabilize_exposure()`, which
repairs a whole sequence this way from its frames' `-hdr` PFMs.

A trailing **`-remeter`** develops a checkpoint or a PFM at the frame's *own* auto-exposure
instead of the level a lock exposed it at (a locked frame's checkpoint and note record that level,
and with no flags `-topng` develops at it). Under absolute exposure or a note's fixed gain, which
read no level, it and `-exposure-anchor` are said to be unused.

The **denoiser's flags** (`-denoise [amount]` and its knobs, `-oidn` and its, see
**Denoising** below) work on this path too, so a finished render can be developed through a
denoiser without rendering it again:

```
ftrace -topng out.png.ftbuf out_denoised.png -denoise
```

They run what they say on the raw film, at their defaults where they say nothing, as in a render:
a checkpoint does not record a render's denoisers, and `-topng` runs none unasked. OIDN guided by
the camera's albedo and normal needs those guides, which `-topng` has no camera to trace:
**`-oidn-guides <stem>`** names the ones a render saved (`-oidn-write-guides` or `-write-aovs`:
`<stem>.albedo.pfm`, `<stem>.normal.pfm`), used as given, and implies `-oidn`; a
`<stem>.guides-noisy.txt` beside them marks them as traced through a lens. Guides that cannot be read
are an error whatever the input (a `.pfm` or `.ppm`, which ignores them, too), and `-oidn-guides`
with `-oidn-noguides` anywhere on the line is an error (since 0.478.0; before, `-oidn-noguides`
silently dropped the guides named): say which is meant. Without it `-oidn` denoises the colour alone,
and says so. A mode A or C render images through the finite lens and its
own `-oidn` ran without guides; guides given for one are a pinhole's, used as given with a warning.
OIDN reproduces a render's denoise when it runs on the same kind of device with the same guides:
OIDN 2.5.1 here gave the same bytes on every repeat on the CPU and on the GPU (CUDA), at 96x96,
640x640 and 1600x1600, but the CPU and the GPU disagree with each other (83600 of 409600 pixels by
one level at 640x640), and OIDN's own documentation promises no determinism.

They apply only to a `.ftbuf`. Any other flag is refused with an error.
*(Before 0.374.4 `-topng` ignored every flag but `-ev` and `-exposure-anchor` without a
word.)*

A `.ftsl` is a *scene*, not an image, and `-topng` refuses it: render it with
`-in scene.ftsl -o out.png`.

### How long output is kept

ftrace itself deletes nothing it writes. **`tools/clean_outputs.py`** prunes what has outlived
its use: run it for a dry run of what would go, and with `--delete` to delete it. Running it
with every build keeps the output directories from growing (this repository's maintainer
does, from a local build script). It keeps what each source in the tree names in the git
directory (`clean_cites.json`), by the file's size and modification time and under the script's
own hash, so a run reads only the sources that changed.

| Goes | When |
|---|---|
| a `.ftbuf` checkpoint under `png/` or `gallery/` — not a numbered sequence's | a week after it was written (`--days`) |
| a sky sidecar (`.ftbuf.sky`, which 0.476.0 and 0.476.1 wrote beside a checkpoint and no build reads now) | at any age |
| a `-hdr` `.pfm` sidecar under `png/` or `gallery/` (one beside an image of the same name), with its `.tone.txt` note — not a numbered sequence's | a week after it was written |
| the guides and AOVs beside an image (`.albedo.pfm`, `.normal.pfm`, `.depth.pfm`, …, `.guides-noisy.txt`) — not a numbered sequence's | a week after they were written, once the image's `.pfm`, which `-denoise-shot` reads them with, is not kept (a checkpoint keeps none: `-topng` takes guides only as `-oidn-guides` names them) |
| the numbered frames of a sequence (`name000.png` …), with their `.ftbuf`, `.pfm`, `.tone.txt`, guides and AOVs, `.ppm` and `.jpg` | once a `.gif` or `.mp4` beside them was modified after every frame and either is named for them (`name.mp4`) and holds at least as many frames, or is beside no other sequence and holds exactly as many |
| a `-savemap` photon map | once its format is older than any the loader still reads |
| anything in `scraps/` but scripts, scenes and notes (a `.txt`, `.csv`, `.json` or `.html` over 1 MB is a dump, and goes) | a week after it was written |

"Written" is the later of a file's modification and creation times, so a file copied in today
is new whatever date it carries. What stays, whatever its age:

- a file git tracks;
- a file something cites, or that a cited file cites in turn. The citers are every script,
  scene and note outside `png/`, `scraps/` and `gallery/` — tracked or not, local ignored notes
  included, virtual environments and build directories not. A citation is a path into those
  directories (a file; a directory, meaning its own scripts and scenes and so what they load; a
  glob such as `png/b/groom{1,2}_*.pfm`, whose `*` stays within one directory), or a quoted
  file name, read beside the citing file, from the repo root or from the top of an output
  directory. An OBJ's material library and its textures count, through the OBJ. On Windows a
  citation matches whatever its case;
- everything under the output directory of a live render;
- a numbered sequence's checkpoints and HDR frames, until its video is made: loom resumes a
  sequence by its checkpoints (`render_range(skip_existing=True)`) and re-tones its exposure
  from its `.pfm`s, from which `tools/grade_hdr.py` grades it too;
- a `.pfm` with no image of the same name beside it — an input, such as an environment map;
- a `.tone.txt` note whose `.pfm` stays, for any of these reasons: a note goes only with its PFM;
- a sequence's per-frame scenes, its logs and its unnumbered stills (`_cam`, `_meter`);
- anything reached through a junction or symlink inside those directories.

So a sequence keeps its frames until it is assembled, and a gif that keeps one frame in three
does not release them. To keep frames past their video, or a still's checkpoint you mean to
`-resume` or re-develop with `-topng` after a week, cite them, or move them out of `png/`,
`gallery/` and `scraps/`.

### Elapsed times and ETAs

Every duration ftrace prints — elapsed time, time remaining, a `-time` budget, a build
time — is formatted **`[[[dd:]hh:]mm:]ss`**: the most significant unit that is non-zero
comes first unpadded, and each unit after it is zero-padded to two digits. Below a
minute the figure keeps its fraction and its `s` suffix, because that is the regime
where tenths and hundredths are the information.

```
0.30s        9.5s        42.3s          under a minute — a slice, a BVH build
1:45         9:59                       minutes and seconds
3:19:45      23:59:59                   hours
1:07:00:12   2:11:40:11                 days
```

This replaces the raw second counts printed before 0.208.0. It is not cosmetic: a
`gallery_rain` gather at delivery resolution honestly reports `~111612s left`, and
nobody reads that as *a day and seven hours*. The renders this program is for are
routinely hours or days long, so a format that is only readable for the first sixty
seconds makes the user do the arithmetic on every line.

Above a minute there is no unit suffix — the colons carry that meaning, and appending
`s` would wrongly suggest that `1:45` is a number of seconds. Anything that parses
ftrace's progress output should read both spellings; the two are trivially
distinguished by the presence of a colon.

### Denoising (`-denoise`)

`-denoise` runs an edge-aware à-trous (SVGF-style) filter on the linear image just before
tone-mapping. Because it sits in the one function that feeds both the file and the live
window, the preview shows exactly what you'll get.

**It filters chroma only, and leaves luma bit-identical.** That is the point rather than a
timid default. A spectral path carries a *single* wavelength, so wherever the
hero-wavelength bundle can't be used — participating media, or any dispersive refraction —
every sample deposits a fully saturated colour, and the pixel only turns white once enough
different wavelengths have averaged in. The variance is therefore concentrated in *chroma*,
while luma is already converging at the usual 1/spp. Since the eye resolves chroma detail
at roughly a third the acuity of luma (the reason every video codec subsamples it), chroma
can be blurred hard at no visible cost. Turning it on cannot lose you an edge, a wire, a
caustic rim or a speck of geometric detail, so there is no tradeoff to weigh.

Measured on `gallery_rain` at 120 spp against an 8000 spp reference of the same frame:

| | chroma RMSE | PSNR | cost |
|---|---|---|---|
| no denoise | 23.8 | 20.4 dB | — |
| `-denoise` | **13.8** (58 %) | **22.2 dB** (+1.8) | ~1 % of render time |

Use it on anything with dispersive caustics or fog. `ftrace -checkdenoise` runs the
filter's self-test (exact energy conservation, constant-image fixed point, bit-identical
luma).

| flag | meaning |
|---|---|
| `-denoise [amount]` | enable; `amount` scales the chroma tolerance (default 1) |
| `-denoise-chroma <x>` | chroma edge-stop tolerance in local sigma (default 2 — a flat knob, barely sensitive across a factor of 8) |
| `-denoise-levels <n>` | à-trous levels, support 2ⁿ wide (default 3). Swept against the reference, the optimum is a plateau at 2–3, *not* SVGF's 5: with no luma term holding the edges a very wide chroma support bleeds gold into white and caustic into floor, and by 7 levels it is a net loss |
| `-denoise-luma <x>` | **also** filter luma (default 0 = off). Measured, this makes the image *worse* — −2.4 dB at `0.45`, because the filter cannot tell a wire or a caustic rim from a noise spike. Available for stills you want *smoothed*, not *truer* |
| `-fireflies <k>` | clamp isolated outliers to `k`× the 2nd-brightest neighbour, hue preserved. Deliberately not energy-preserving. Implies `-denoise`; try 2–4 |

### Learned denoising (`-oidn`)

`-oidn` runs [Intel Open Image Denoise](https://www.openimagedenoise.org/)'s `RT` filter on the
linear image, at the same point as `-denoise`, so the PNG, the `-hdr` PFM and the live window all
get it. Where `-denoise` deliberately touches only chroma, OIDN cleans **luma** too, which is what a
low-sample frame needs: a flyby rendered at 64 spp rather than thousands.

**It is guided.** Before each camera renders, ftrace traces an **albedo** and a **normal** image of
it (16 stratified rays a pixel on the CPU, 0.6–2.8 s for a 960×540 `gallery_rain` frame), and OIDN
uses them to tell a real edge — the floor grid, marble veining, a silhouette — from noise. A guide
ray looks *through* clear glass, mirrors and gels to the first surface with a texture of its own,
so the scene refracted in a glass orb keeps its edges too. The guides are deterministic, so OIDN is
told they are clean and trusts them fully; normals are in world space, so a static surface's guide
holds still across a flyby. Measured on `gallery_rain`'s frame 100 at 64 spp, scored in display
space after a 4×4 downsample against an independent 484 spp render: luma error 4.41 raw, 3.85
denoised without guides, **2.81 with them**.

**The checkpoint keeps the raw film.** A `.ftbuf` written under `-oidn` is the un-denoised sum, so
`-resume` adds samples and denoises the larger total afresh, and `-topng` can re-develop it:

```
ftrace -in scene.ftsl -camera fly -spp 64 -oidn -oidn-write-guides -checkpoint -o png/s/s.png
    # frames land in png/s/s_fly/: s_fly0100.png, .png.ftbuf, .albedo.pfm, .normal.pfm, ...
ftrace -topng png/s/s_fly/s_fly0100.png.ftbuf again.png -oidn -oidn-guides png/s/s_fly/s_fly0100
```

`-topng` denoises only when asked, and has no camera to trace guides from: `-oidn-guides <stem>`
names the ones `-oidn-write-guides` saved, else it denoises the colour alone and says so. Which runs
of OIDN reproduce the render's bytes is under **Converting existing artifacts to PNG**. The render's
`-hdr` PFM holds its denoised image already, and needs no second denoise to be developed again.

**Installing it.** OIDN is not built into `ftrace.exe` (it is ~70 MB of DLLs, one device module
per GPU vendor); the first denoise loads `OpenImageDenoise.dll` from, in order: `FTRACE_OIDN` (the
DLL or its directory), the directory `ftrace.exe` is in, `<that>/oidn`, and
`external/oidn/<release>/bin` in that directory or up to three above it. So unpacking a
[release](https://github.com/RenderKit/oidn/releases) (the `x64.windows` zip) into `external/oidn/`
of a checkout serves both the repo-root `ftrace.exe` and `build*/bin/ftrace.exe`. ftrace loads it
before building the scene, so a machine without it stops at once, listing where it looked, rather
than writing undenoised frames for hours. Without `-oidn` nothing is loaded. It runs on the GPU when
OIDN supports it (about 10 ms a 960×540 frame on an RTX 4090), else on the CPU.

| flag | meaning |
|---|---|
| `-oidn` | denoise every written image and the live window with OIDN, guided |
| `-oidn-noguides` | denoise the colour alone (implies `-oidn`) |
| `-oidn-guide-spp <n>` | guide rays per pixel, rounded to a square (default 16) |
| `-oidn-write-guides` | also write each camera's guides beside `-o`: `<out>.albedo.pfm`, `<out>.normal.pfm` (normals in −1…1); with `-write-aovs`, the AOVs below too. Implies `-oidn`. Guides traced through a physical lens are not noise-free, and get a `<out>.guides-noisy.txt` beside them so `-topng` does not treat them as clean |
| `-write-aovs` | write the guide pass's images beside `-o` whether or not anything is denoised (since 0.411.0), for a temporal denoiser or a compositor: `.albedo.pfm`, `.normal.pfm`, and from one ray through each pixel's centre at the frame's instant `.depth.pfm` (distance along the camera's axis, in all three channels; 0 where nothing is met), `.position.pfm` (world position), `.prevposition.pfm` (where that point sat a frame earlier, carried by its motion keys), `.motion.pfm` and `.motionfwd.pfm` (in pixels, where the point sits a frame earlier / later in this image minus where it sits: x right, y up, z 0). With `-hdr` the note beside the PFM names each of them by content (since 0.476.1), and `-denoise-shot` uses only those. A point moves by its keys, carried a frame out from the motion interval's end on that side -- its motion there repeated (or undone) as many times as a frame holds of it, exact for a steady motion, a turn included, and linear past it otherwise; the camera a frame away is a camera path's neighbouring frame, or a keyed camera's keys carried a frame out; a pixel that meets nothing moves with the sky as the camera turns. Through a physical lens these come from a pinhole at the same pose |
| `-oidn-guides <stem>` | `-topng` only: denoise with OIDN guided by the guides in `<stem>.albedo.pfm` / `<stem>.normal.pfm` (implies `-oidn`); ones that cannot be read are an error, whatever the input, and so is `-oidn-noguides` beside it (0.478.0). Without it `-topng`'s OIDN denoises the colour alone |
| `-oidn-quality high\|balanced\|fast` | OIDN's quality mode (default `high`) |
| `-oidn-device auto\|cpu\|cuda` | which OIDN device (default `auto`: the GPU if OIDN supports it — but the CPU under `-device cpu`, which is often chosen to keep off a busy GPU) |

Things to know:

- **Modes A and C are denoised unguided.** Their film images through the finite lens, blurred out
  of focus where a pinhole guide would be sharp. So is the exposure meter. Mode `M`'s shared
  flyby pass traces each frame's guides as it gathers it; the forward modes' shared pass guides
  its final write only, camera by camera, since its interim writes rewrite every camera at every
  `-interval`.
- **OIDN clamps negative input to 0.** A single-wavelength sample often has a negative channel in
  linear sRGB; on `gallery_rain` at 64 spp that is ~5 % of the absolute energy, and the denoised
  frame's mean lands within ~1–2 % of the raw one.
- **With `-denoise` as well**, the order is: firefly clamp, OIDN, chroma filter. The chroma filter
  after OIDN tames single-wavelength streaks a learned denoiser keeps as detail (the coloured photon
  beams of mode `J` at low samples); elsewhere it changes little.

### Temporal denoising of a shot (`-denoise-shot`)

A frame denoised alone keeps its own residual noise, which differs from the next frame's: the
shot flickers. A temporal denoiser denoises each frame against the history of the frames before
it, reprojected through motion vectors (since 0.412.0). Render the shot's frames with `-hdr
-write-aovs` (the scene-linear PFM and the guide pass beside it: albedo, normal, depth, position,
the position a frame earlier, motion vectors — see `-write-aovs`), then:

```
ftrace -denoise-shot svgf png/shot/f%04d.pfm png/shot_svgf/f%04d.png 0 47
```

It reads frame k's `<in>`, with the guides beside it, for every k from first to last in order. It
writes `<out>` as a PNG, with its PFM beside it. Each pattern holds one printf integer (`%04d`).
Methods:

| method | what it is |
|---|---|
| `svgf` | ftrace's own SVGF-style temporal accumulator (Schied et al. 2017; `src/temporal.h`). It filters the illumination, with the albedo divided out and multiplied back. Each pixel's history is the previous frame's at the place its surface sat a frame earlier, read only from taps that *are* that surface (their world position and normal agree); a disocclusion starts afresh. The history is clamped to this frame's local spread of light, so a still surface a shadow crosses keeps no ghost of the light it had, and what the clamp took off shortens the history. Colour and luminance moments are blended with the new frame's share at least 0.2. An à-trous filter then follows, stopping at depth, normal and luminance edges, the last scaled by the local variance. Runs on the CPU |
| `optix` | NVIDIA OptiX's temporal denoiser (`OPTIX_DENOISER_MODEL_KIND_TEMPORAL_AOV`), guided by albedo, normal and the motion vectors, each frame denoised against the previous result. It needs an NVIDIA GPU and a driver with OptiX, and an ftrace built against the OptiX headers. The build finds them in `external/optix-dev` ([NVIDIA/optix-dev](https://github.com/NVIDIA/optix-dev), cloned there; not part of the repository), and without them this method says so |
| `oidn` | Open Image Denoise, each frame alone: the spatial baseline (`-oidn`'s denoiser, guided) |
| `none` | the frames as they are, developed alike |

Every frame's PNG is developed at one exposure: `-exposure <e>` (the multiplier its sRGB encoding
sees), or else the first frame's recorded lock level or auto-exposure. The shot therefore cannot
flicker through its exposure. Each frame is developed with the tone its render recorded in the
`.tone.txt` note beside its PFM (since 0.475.2; see **The tone map** under **Output**): its
highlight knee, and, without `-exposure`, its exposure compensation on that level or its absolute
exposure (or the fixed gain an earlier `-denoise-shot -exposure` developed it at). With no note the
defaults apply. `-shoulder <k|off>` replaces the recorded knee. The output's PFM gets a note of how
its PNG was developed: the input's, with `-exposure`'s fixed gain beside it (a `gain` line, since
0.475.4), or with the shot's one level where it was not the frame's own, so developing the output
again with no `-exposure` writes the same PNG.

**Only a frame's own guides and AOVs** (since 0.476.1). A render records in its note, by content,
each guide and AOV it writes beside its image (`aov.<name>` lines), or that it wrote none (`aovs 0`),
and `-denoise-shot` uses a guide or AOV beside a frame only when the frame's note names it with that
content. One it does not name, or whose content differs -- an earlier render's, left beside a later
one's frame that wrote none or other ones -- is said and taken as missing, which stops the shot as a
missing one does. Beside a frame with no record -- no note (a render before 0.477.0 at the default
tone, which wrote none), or one from before 0.476.1 -- nothing says whose they are: they are not used
either, said once a shot, unless **`-unrecorded-aovs`** asks to use them as before. A note that
records them (`aovs`) is never overridden. `-topng` of a checkpoint leaves the note alone, and
`-topng` of the PFM into its own PNG keeps the note's record.

`svgf` takes three more options, for a shot unlike the one it was tuned on:

| option | default | what it sets |
|---|---|---|
| `-passes <n>` | 3 | à-trous passes (0–10). Each doubles the filter's reach: more for noisier frames or a larger image, fewer to keep detail |
| `-alpha <a>` | 0.2 | the new frame's least share of a converged history (0.01–1). Lower converges further and lags more; 1 keeps no history |
| `-clamp <g>` | 0.75 | how far, in local standard deviations, the history may stray from the frame's own light before it is pulled in; `0` turns the clamp off |

The `-oidn-quality` and `-oidn-device` options set `oidn`'s denoiser, and `-unrecorded-aovs` (above) uses the
guides and AOVs beside frames whose notes record none. Any other option is an
error, and so is anything before `-denoise-shot` on the command line. It makes the output's
directory, refuses an output whose PNG or PFM would overwrite the render it denoises, and, when
stopped part-way through a frame (`ftrace -stop`), writes nothing of that frame. A shot rendered
through a physical lens has noisy guides (the `.guides-noisy.txt` beside them says so), and
`oidn` then does not treat them as clean. OIDN 3's temporal model, announced for the second half of 2026, is not released yet
(its latest is 2.5.1); it will join as a method when it is.

`tools/temporal_compare.py` scores the methods on one shot: a striped ball rolling across a
checkered floor while the camera dollies past, rendered noisy and as a converged reference. It
reports each method's error (relMSE against the reference) and flicker (how far its frame-to-frame
change strays from the reference's), and writes the side-by-side `compare.mp4`. Its default shot
(24 frames, 160x120, 8 spp; 0.412.0):

| method | error | flicker |
|---|---|---|
| none | 0.086 | 0.270 |
| `oidn` | 0.0031 | 0.039 |
| `optix` | 0.0055 | 0.039 |
| `svgf` | 0.0082 | 0.032 |

So OIDN frame by frame has the least error, and `svgf` the steadiest shot. Which one to use depends
on whether a frame's detail or the shot's steadiness shows more.
