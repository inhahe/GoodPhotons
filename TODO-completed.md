# TODO — completed

Finished work moved out of `TODO.md`, kept verbatim so its reasoning and measurements stay
findable (the measurements themselves live in `known-issues.md`, the architecture in `design.md`).
When an item in `TODO.md` is finished, move it here rather than leaving it there marked DONE.

Moved 2026-10-16: the Alice hair work (§0 — its open remainder is restated in `TODO.md`), the
flyby's pre-launch check (§1), `-import-metal mix` (§2), §3-§7, mode D's characterised noise tail
(§9, now listed in `TODO.md` with the other known-issues items), and the "Recently finished" list.

**Read the "Recently finished" list at the end before starting anything.** On 2026-09-17 VOLCACHE's
deposit split, GPU-VARIANCE and GPU-BEAM-TAIL were reported as outstanding when all three were
already closed. Checking status costs one `grep`; chasing finished work costs a session.

---

## 0. IN PROGRESS — real hair for Alice: `include`, curves of curves, guide-driven fur

Asked 2026-09-17: convert the hair in `meshes/alice.glb` to real strands, matching the sculpted
flow by eye, without authoring every strand — via a general "curves of curves" structure. Four
pieces, built in this order because each is testable on its own and the later ones depend on it.

(2026-10-12: gallery_rain now shows Alice2, the Hyper3D doll, with her v3 hair
(`tools/alice2_gallery.py`), and `scenes/alice_hair_gallery.ftsl` (item 12) is gone. This groom
lives on in `scenes/alice_hair.ftsl` only.)

**What was found first (all measured, none guessed):**
- Alice is ONE fused mesh, one material, 407 792 tris. There is no hair mesh; the hair is sculpted
  into the same shell as the head. So step one is segmentation.
- **Colour cannot segment it**: forehead and hair are painted the same (hue 34 vs 36 deg, sat 0.49
  vs 0.52, val 0.91 vs 0.92). **Surface roughness cannot either**: the sculpted hair is smoother
  (5.3 deg mean dihedral) than the face (6.7 forehead, 15 cheeks). The roughness map is flat.
- What worked: warm-coloured triangles above the dress, minus a face ellipsoid placed off the nose
  tip (0, 0.723, 0.221), minus the throat, then the LARGEST CONNECTED COMPONENT — after **welding
  vertices by position** (Meshy duplicates every vertex along every UV seam; index connectivity
  shatters into 53 pieces, welded it is 8 with the hair mass at 91 634 tris). Verified from five
  angles. `scraps/alice_scalp.obj`, 0.775 m^2; the segmentation lives in session scratch and
  must be promoted to `tools/` when the groom is committed (see the standing constraint).
- She faces +z; +x is HER right. Crown / bow at (0.053, 0.894, -0.018). Hair spans y 0.41..0.90.
- The flow, read off the sculpt: everything radiates from the crown; back falls straight; sides
  fall down and slightly back over the ears, flaring at the tips; the fringe sweeps across the
  forehead from her right to her left; ends curl outward. Estimate: 4-5 curves-of-curves, ~15
  guides, 150-300k strands ~0.48 m long.
- **glTF has no curve primitive**, so the deliverable is an FTSL scene, not a GLB.

**Design decisions (agreed 2026-09-17):**
- Curves use the CAMERA's evaluator (`ftsl.h catmullRomAt`: Catmull-Rom, `spline
  uniform|centripetal|chordal`, `closed`, arc-length placement with `count`/`density`/`density_at`)
  and `camera_curve`'s syntax. The three curve implementations in the codebase are all
  Catmull-Rom family (camera: alpha-parameterised; `curve.h` strands and loom: uniform); the
  camera's is the superset. `spline` is also to be exposed on `curve`/`fur`, defaulting to
  `uniform` so nothing existing changes.
- **One recursive rule, any depth:** a `curve` is a sequence of children; a child is a `point` or a
  `curve` (inline, or by name). Children are points -> a strand (today's `curve`, unchanged).
  Children are curves -> the path is the Catmull-Rom through the children's ROOTS, the shape at a
  parameter is the point-wise Catmull-Rom blend of the children's control points on ROOT-RELATIVE
  offsets, and `count`/`density`/`density_at` place instances along the path by arc length.
  Children with different point counts are resampled by arc length to a common count at load.
  Two levels is as simple as one because a leaf is just `point x y z`. The grammar is already
  generic and recursive, so this costs no grammar change.
- A recursive `curve` with a `material` renders directly (rows of grass, a braid). Referenced from
  `fur ... guides "<name>"` it is the SHAPE FIELD that area-uniform roots on the scalp interpolate
  (k nearest guides, inverse-distance, on root-relative offsets), with the existing
  jitter/clump/curl/length_jitter applied on top.
- `include "file.ftsl"`: paths resolve relative to the INCLUDING file, then the root scene's
  directory, then cwd (the existing asset order); cycles are an error naming the chain; blocks
  splice in place so names cross files (a `fur` in the main scene can grow on a scalp defined in
  the included one). Needs one grammar rule (there is no brace-less top-level form today),
  regenerating `src/gpda/ftsl_scene.gen.cpp` via `python -m loom.grammar.emit_cpp`, a reducer
  case, and a post-parse splice in `loadSource`.

### 0.1 `include` — **DONE (v0.325.0)**
Grammar rule + reducer case + post-parse splice (`expandIncludes` in `ftsl.h`), regenerated
`ftsl_scene.gen.cpp`. `tools/include_rig.py`: split, nested-through-a-subdirectory and
inside-`prefer` all render **byte-identical** to the one-file scene; a cycle fails naming the full
chain; a missing file fails naming the including file and line. Two limits recorded in
`known-issues.md` (an included file's own asset paths resolve via the root scene; loom's reader
does not know the keyword). FTSL §1.5.

### 0.2 Recursive `curve` + `spline` on strands — **DONE (v0.326.0)**
`flattenCurveNode` in `ftsl.h`; `splineArcParams` / `resampleStrandCR` / `parseSplineAlpha`
shared helpers; `tessellateCurve` takes the knot alpha; `fur` takes `spline`; named curves
register in `curveByName_` (material-less = definition). `-dumpcurves <file>` is the exact
oracle. `tools/curve_rig.py` passes all seven checks: midpoint = average, identity bit-for-bit
(and render byte-identical), resample ends exact, level-3 product, by-name = inline, closed
spacing, spline knob wired with `uniform` byte-identical. FTSL §8.6.

### 0.3 `fur ... guides` — **DONE (v0.327.0)**
`FurSpec::Guide` + `furBuildStrandGuided` (fur.h), `guides` / `guide_blend` / `guide_falloff`
parsed in `addFur` against `curveByName_`. `tools/guide_rig.py` (deterministic roots on a 2-µm
quad, read back with `-dumpcurves`): reproduce-at-root, midpoint = average, nearest-only, and the
unguided path untouched. FTSL §8.7 "Guided grooms".

### 0.4 Alice's groom — IN PROGRESS (v0.327.0 lands the inputs; the look is not yet judged)
- `tools/alice_scalp.py` -> `meshes/alice_scalp.obj` (91 634 tris, 0.775 m^2). `meshes/` is an
  UNTRACKED asset store (`*.obj` and the `.glb`s are git-ignored — even `alice.glb`), so the OBJ
  is regenerated, not committed; the scene header says so.
- `tools/alice_guides.py` -> `scenes/alice_guides.ftsl`: guides are STREAMLINES traced down the
  sculpted hair surface (gravity on the tangent plane, re-projected onto the scalp each step), from
  four horizontal rings of roots, the last at the hairline (a root on the face snaps to the scalp's
  rim, which is the hairline). 63 guides in 4 closed rings, as curves of curves. Visualised over a
  ghost body in `png/alicehair/guides_*.png`: back and sides hug the sculpt; the first version had
  almost nothing at the front, which is why the hairline ring exists.
- `scenes/alice_hair.ftsl`: doll + `shape_only` scalp + `include "alice_guides.ftsl"` +
  `fur { guides "alice_hair" ... }`, ~190k strands. Harness: `scraps/alice_hair_test.ftsl`.
- Three real-use catches on the way, all now fixed: the emitter wrote `closed  spline centripetal`
  on one line (the strict `closed` refused it -- the check paid for itself on its first scene); a
  count-less curve of rings with 10/14/18/21 guides was refused by the equal-strand-count rule,
  which only belongs to BLENDING (fixed: a group takes any); the glb mesh block needs a fallback
  `material` even though the glb carries its own.
- **Iterations so far** (`png/alicehair/groom{1,2,3,4}_*.png`):
  1. groom1: rainbow speckle pinned to a 1e15 maximum -- NOT the hair, NOT the guides: the
     harness sun was `preset:d65 intensity 90`, a Planckian 1e14 times the real sun, hidden by
     auto-exposure in every earlier render. Five probes cleared the fibers before the one that
     mattered (no fur at all: floor at 4.7e14 in R and D). Fixed in 0.328.0/0.328.1 with a load
     guard; the quick-view key had the same fault. Written up in known-issues.
  2. groom2 (sane sun): the strands follow the sculpt's flow and hang like hair -- but the CROWN
     WAS BALD: `root_offset -0.002` buried roots, and blending surface-hugging guides on a convex
     head puts the chord INSIDE the surface. Fix: guides floated off the sculpt along the normal
     (4 mm at the root -> 16 mm at the tip), `root_offset +0.001`.
  3. groom3: crown covered, radial flow from the bow reads well on the back. Still: the fringe
     drapes over the face (hairline streamlines run downhill, the sculpt sweeps them sideways);
     fibers read grey; spectral speckle persists at 96 spp with 0.6 mm fibers (sub-pixel at this
     framing -- the documented aggregate-LOD gap). `-fur-volume` is smoother but far too coarse
     for a close-up (128^3 voxels over the head); fine for distance.
  4. groom4 (rendering): sideways sweep 2.5 on front roots, hairline ring traced as SHORT BANGS
     (~0.14 m), brighter blonde `reflect rgb 0.96 0.82 0.52  beta_m 0.2`, `-denoise`, 128 spp.
  5. groom5/6: the sparkle survives mode R's `-rgb` path (byte-identical on a fiber ball), so it is
     hair-lobe Monte Carlo variance, not spectral noise: 8x spp cuts chroma noise by the expected
     sqrt(8); softer lobes and the denoiser help; NOT a reason to fatten fibers.
  6. Machinery verified VISUALLY on toy scenes (`png/curvevis/`): nine strands morph straight ->
     curled; a level-3 node blends rows; a fur ball rendered puffball / comb-over / whorl from
     hand-placed guides. Alice's look is the groom's problem, not the tools'.
  7. The dome diagnosis: roots were spread over the WHOLE sculpted hair mass (0.775 m^2), so hair
     grew out of hair. Rebuilt (groom7): roots on a SCALP CAP (the mass within 16 cm of the skull
     centre, above the nape, ~0.1 m^2 -- `tools/alice_scalp.py` now writes
     `meshes/alice_scalp_cap.obj`); doll numbers, since she is a ~7-inch doll at 10.5x life:
     15 000 strands, radius 0.5 mm (rooted doll fiber ~0.1 mm at 1:1), rooted rows as locks
     (`clump 0.7  clump_size 0.012`), `count` not `density` so a later true-size `group { scale }`
     keeps the groom; wide framing (whole hair to the shoulders).
  8. groom7 (four wide views, `png/alicehair/groom7_*.png`): the first result that reads as a
     DOLL -- face clear, hair rooted on the cap and hanging as a fine wig over the molded base, the
     sculpt's flared curls showing through as the underlayer. 12 683 strands after the face cull,
     ~40 s a view. Faults left: the face zone reached y 0.87 and ate the bangs (forehead bare);
     the fiber reads silver (white R lobe over a pale `reflect`); 1.2 cm locks invisible.
  9. groom8: face zone lowered to a top of y 0.82 (bangs may cover the forehead, not the eyes),
     `reflect rgb 0.88 0.60 0.25`, 2.5 cm locks, `curl 0.04 curl_freq 1.5`.
  10. TRUE SIZE (2026-09-17, user's numbers): she is a 10-inch doll and the compote's bowl is
      6 inches. `tools/glb_rescale.py` rewrote both GLBs' root-node transforms (binary untouched,
      `.orig.glb` backups beside each): alice.glb 1.8988 -> 0.2540 m (x0.13377); compote 0.1697 m
      bowl -> 0.1524 m (x0.898, both copies -- the redcup original and meshes/ were byte-identical).
      gallery_rain shows both at the hall's display scale 3.0, so 0.762 m of doll beside 0.457 m
      of bowl (10:6); Alice's block went from scale 0.85 / 1.614 m to 3.0 / 0.762 m, seated at
      translate y 1.281363; the compote's thirteen `absorb` sigmas x1.1136 so the authored optical
      depth survives the 10 % smaller bowl. TRADE-OFF recorded in the scene: her head used to clear
      every exhibit (the siting notes' reason she was visible at all); at 0.762 m it no longer does.
  11. The hair follows the frame: alice_scalp.py applies the GLB's node transform at output, the
      guide tool measures the frame scale from the OBJ and scales its constants, the fur numbers are
      true size (radius 0.05 mm, 3.3 mm locks), the fiber is the SCULPT'S colour (linear 0.79 0.44
      0.155), the part is at her right with the fringe swept to her left (like the doll). groom9.
  12. For the hall: `tools/alice_guides.py --place TX TY TZ RY S` wraps the guides in a group with
      the doll's placement; `scenes/alice_hair_gallery.ftsl` carries the placed scalp mesh, those
      guides, and the fur at x3 (face zone transformed into hall coordinates); gallery_rain includes
      it right after its `mesh "alice"` block.
  13. MODE M test frame (true size, 30M photons, 720^2): the fibers render, but the photon gather
      lands on them as violet speckle (few photons per hair, spectral bins), and the frame cost
      510 s against ~40 s in mode R. For the flyby the hair is a small region of a 960x540 frame
      under `-denoise`; whether that is acceptable needs a real gallery frame.
  14. The gallery placement check found a real loader bug (v0.328.2): a by-name curve reference
      inside a group re-applied the group's transform once per reference level, so the chained
      guide -> ring -> hair definitions landed at (122, 20, -24). Fixed by flattening in the
      authored frame and applying a node's transform once (`curveApplyXf`); both reference cases
      are now in `tools/curve_rig.py` (11 checks). Also measured: `rotate 0 20 0` swings +z toward
      +x, the opposite of the gallery's siting note; the face zone uses the measured sign. After
      the fix the gallery culls 1703 strands to the harness's 1720, and the close-up shows the
      hair on her head, face clear, side part, blonde matching (`gallery_alice_check2.png`).
  15. The gallery still in mode M at flyby settings (`gallery_still_modeM.png`): she IS visible at
      0.762 m -- far right on her plinth, ~45 px tall, a blonde doll with no visible speckle after
      the denoiser; the compote below her at the right proportion. COST, paired on the same frame:
      **522 s with the hair vs 112 s without (4.7x)**. Not the photon trace (both ~1 s a chunk):
      the camera pass runs ~17 s/spp against ~4, because a camera path that enters the hair mass
      bounces strand to strand (the fiber BCSDF is glossy, so the gather does not land) before it
      reaches a diffuse surface. On a 1147-frame flyby that is ~33 h -> ~166 h.
- NEXT (the user's call): accept the cost; or cut it -- `points 5  segments 1` (a third of the
  segments), fewer strands, a mode-M cap on strand-to-strand bounces (a renderer change), or hair
  only in the frames that come near her. And the look itself.

---

### 0.5 THE PLAN for hair that looks real AND a flyby that renders in reasonable time

Everything below was measured on the current groom; each step says what it fixes and how it is
judged. Order matters: the look at DISTANCE is what most flyby frames see, so it comes first.

**A. The distant look (what 1147 frames mostly see).** At the flyby's scale (~45 px of doll) the
strand version reads OLIVE-GREEN and sparkly while the molded base reads warm blonde
(`png/alicehair/gallery_alice_with_vs_without.png`): the fiber lobes forward-scatter the hall's
green grid light through the mass, and rare strand-to-strand paths make fireflies.
  1. Diagnose the green: render her in the hall over a grey floor; if the cast goes, it is the
     grid's light through the fibers and the fix is the fiber material (more absorption in the
     green -- the TT lobe's colour is the `reflect` inverted), not the lighting.
     **MEASURED (2026-09-17, `scraps/_a1/`, `png/alicehair/a1_compare.png`)**: the same still with
     the grid floor swapped for grey diffuse 0.5 (everything else the same: mode M, 2 M photons,
     24 spp, 960x540; ROI = her hair, x 852..879 y 281..307). Over the GRID: strands mean RGB
     (63, 72, 46), hue 79 deg, vs the molded base (95, 76, 60), hue 27 deg -- olive and a third
     darker. Over GREY: strands (111, 113, 88), hue 64 deg, vs base (115, 108, 91), hue 43 deg --
     the same brightness, a 21 deg residual toward yellow-green.
     **RETRACTED the same day -- this comparison was confounded and its conclusion was wrong.**
     Every WITH-strands frame ran mode M on the CPU and every WITHOUT frame on the GPU (a hair
     scene was refused the GPU photon map until 0.335.0), and the two devices disagree on the
     molded base by as much as the effect being measured (known-issues, "Mode M renders Alice ...
     far from mode D"). So "the grid's green light" was credited with a gap that was mostly
     DEVICE, and the darkness was not the floor at all: it was the starved photon map (2 M over a
     45 m hall) plus the fibers' own direct light, which the walk never took (HAIR-NEE, 0.334.0).
     What the grey test does still show, device held fixed, is a real residual hue difference
     between strands and base -- ~11 deg -- which is the fiber material and belongs to B.
     The lesson is the file's own header: hold the confound fixed BY CONSTRUCTION. Swapping an
     EMISSIVE floor for a bright diffuse one also changes two things at once (removes a green
     source, adds a neutral bounce card); a black non-emissive floor would have been the clean
     single-variable test. The grey-floor scenes (`scraps/_a1/grey_*.ftsl`, frames
     `png/alicehair/a1_grey_*.png`) are kept only as that diagnostic -- their off-white ground is
     the substitution, not a render of the gallery; every frame of the REAL scene
     (`a3_grid_*`, `gallery_still_*`, `png/flyframes/*`) has the green grid.
  2. Fireflies: Russian roulette after N strand-to-strand bounces (continue with probability p,
     weight 1/p). UNBIASED, so no darkening; expected cost falls; variance rises. A hard cap is
     NOT acceptable: light hair IS multiple scattering, and a cap darkens the body of the mass
     while leaving the sheen, i.e. it changes the character, not the exposure.
     **SUPERSEDED (2026-09-17):** the "fireflies" were chroma variance of the monochromatic walk
     and few-sample colour, not rare long chains -- the fold, HAIR-NEE, 20 M photons and the
     chroma filter removed them (C). Roulette would have added variance to a walk whose cost is
     now dominated by the GPU gather; not built.
  3. Judge by the same with/without pair at flyby scale: the aggregate must match the base to
     within the frame noise (mean |diff| ~11/255 is the floor) AND look the same to the eye.
     Only then is an LOD switch (hair off at distance) invisible.

**B. The close-up look (the user's eye, in the live window).** Pending feedback. Levers: guide
placement (the tool below), lock size, fringe/part, colour calibration on a fiber ball under the
HALL's light rather than the harness suns, `beta_m`/`beta_n`.

**C. Mode M on fibers.** The photon gather lands on strands as violet speckle (few photons per
hair, spectral bins); the harness frame cost 510 s vs ~40 s in mode R. Candidates, in order of
cost: more photons + the denoiser (cheap, may suffice at flyby scale); gather AT the fiber hit
instead of continuing through it (a change to mode M's rule for hair hits -- read that path
first); the aggregate-medium tier is backward-only today and would need a mode-M twin.
  **READ AND MEASURED (2026-09-17).** Mode M never gathers at a fiber: the Hair case of
  `photonGather` samples the BCSDF and continues (up to 32 bounces) until a diffuse hit gathers.
  Two things followed. (1) The walk is MONOCHROMATIC and the hair factor was folded into the
  scalar `thr` only -- the SPECGATHER bias at its worst. Fixed in 0.333.0 (the Hair case folds
  into `SpecThr`): hue 64 -> 54 deg vs the base's 43 over grey; the speckle did not move (8.95 ->
  8.74 chroma-speckle, base floor 5.1) so it is not the camera wavelength. (2) The speckle is
  therefore the density estimate at the surfaces UNDER the mass, which few photons reach: the
  next test is photons x10 (`-n 20000000`, the photon pass costs ~1 s per 2 M) -- if the speckle
  falls toward the floor, C's answer is "more photons", and the map is built once per flyby.
  **x10 photons: no** (8.74 -> 8.10; and the mean shifted +11 % brighter, hue 54 -> 33 deg: the
  per-query gather sharpens its radius with population, a kernel bias that moves with `-n` --
  not a speckle lever). What is left is the walk's own path variance: every camera sample exits
  the mass somewhere else and gathers a different surface, and the multiple-scatter transmission
  is steep across wavelength, so a pixel's colour at 24 spp is a few effective spectral samples.
  Levers that address THAT: spp, and the chroma denoiser (`-denoise`, made for single-lambda
  speckle) with `-fireflies k` for the isolated dots. Both being measured on the grey still.
  **DENOISE: yes.** `-denoise -fireflies 3` at the same 24 spp: chroma-speckle 8.74 -> 1.34
  (the base's own denoised floor is 0.90), luma high-frequency 13.7 -> 10.3 (base 9.9 -> 8.0),
  the mean colour untouched (hue 54.7 vs 53.5) -- for ~1 % of the render time. THIS is C's
  answer for the flyby: the map once, 24 spp, the chroma filter. **96 spp without it**: 6.08
  (from 8.74 -- 1.4x for 4x the cost; pure variance would have given 2x, so part of the speckle
  is systematic per pixel and only the filter reaches the floor). Next: A.3, the with/without
  pair over the real grid floor with the fold and the filter -- the aggregate must match the
  molded base to within the frame noise before an LOD switch can be invisible.
  **A.3 MEASURED, and a confound found (2026-09-17, `scraps/_a1/compare_a3.py`).** A scene with
  `type hair` is refused by `cudaPhotonMapSupported` (the device gather shades every query as
  Lambertian), so every WITH-strands frame ran mode M on the CPU while every WITHOUT frame ran
  on the GPU -- and the two paths DISAGREE on the molded base itself: the same no-strand scene
  renders her hair ORANGE on the GPU (hue 27 deg, RGB 95/76/60) and YELLOW-GREEN on the CPU (hue
  81 deg, RGB 79/95/51), mean|diff| 22 in the hair ROI, 16 over the doll. The "olive strands vs
  orange base" that opened A.1 was mostly device, not hair. On ONE device (CPU, no filter):
  strands hue 70 deg vs base 81 deg, luminance 0.79 of the base, doll-level mean|diff| 5.9 (the
  filter's own bias on the base is 10-13, so that floor is an upper bound). A mode-D reference
  of the base is rendering to say which device is right; the loser gets a known-issues entry.
  The chroma filter at this scale bleeds the surrounding green into a 45-px doll (the base's hue
  moved 27 -> 74 deg under it on the GPU frame) -- `-denoise-levels 2` / a lower chroma
  tolerance need measuring before the filter goes into the flyby recipe.
  **THE REFERENCE (mode D, 1786 spp, `png/alicehair/a3_reference.png`)** says BOTH mode-M paths
  are wrong on the doll, hair or no hair: D has her hair warm (hue 48 deg, luminance 95) and the
  apron white; M-GPU is too orange and 19 % dark, M-CPU too green and 21 % dark, the apron
  grey-pink / green. Logged in known-issues ("Mode M renders Alice ... far from mode D"). The
  hair question therefore has two halves: (i) strands vs base WITHIN the flyby's own path
  (M-CPU): hue within 11 deg, luminance 0.79, doll mean|diff| 5.9 -- close; (ii) mode M's own
  fidelity at a small exhibit, which x10 photons may largely fix (the map is built once per
  flyby, and 20 M photons trace in ~10 s) -- measuring now on both devices. A mode-D render WITH
  strands (CPU BDPT, 15 min budget) is the true target for how the hair should look in the hall.
  **MEASURED (`scraps/_a1/compare_ref.py`, `png/alicehair/a3_photons.png`): 20 M photons is the
  fix.** M-CPU base at 20 M: hair RGB 111/103/63, hue 50 deg, luminance 92.5 -- against D's
  112/104/70, 48 deg, 95.4: the mean matches to within the frame noise (at 2 M it was 79/95/51,
  hue 81, luminance 75). M-GPU at 20 M: hue 54, luminance 86 (closer; still 9 % dark). And mode D
  WITH strands (97 spp): hair 109/108/75, hue 58 deg, luminance 97 -- the real mass is as bright
  as the molded base and a little yellower, so the 21 % darkening of the strands in M-CPU-2M was
  the starved gather, not the hair. Cost: the 20 M map traces in ~10 s and the 24-spp frame took
  no longer (4:48 vs 5:09 on the grey scene). Decisive check running: strands in M-CPU at 20 M,
  with and without the chroma filter, against D-with-strands.
  **Strands at 20 M: hair 79/75/49, hue 51 deg, luminance 68 -- still 30 % under D's strands
  (97), while the base at 20 M matches D.** So with strands mode M lacks something the base does
  not need. Diagnosis from the code: mode M's walk collects radiance ONLY at the diffuse surface a
  chain finally lands on (fibers are never gathered on, and no light is connected at a fiber),
  whereas mode D's camera paths take direct light at every fiber vertex -- the mass's own lit glow.
  Mode M already does exactly that for glossy continuations (GLOSSY-NEE: `bwNee.neeLight` at the
  vertex, the continuation MIS-weighted through `gmis` when it reaches an emitter). The fix is the
  same at a fiber: NEE with the hair BCSDF at each hair hit, the sampled continuation weighted.
  Target: D-with-strands, hair luminance 97, hue 58 deg (`png/alicehair/a3_final.png`).
  BUILT as HAIR-NEE (0.334.0, `scraps/hair_nee.py`): both mode-M walks connect to the lights at
  every fiber vertex (`neeLight` with `hs`, mode R's split: an emitter the continuation then
  hits is not counted again; env escapes stay with the continuation). **Validated** on the grid
  still at 20 M photons, 24 spp: strands hair RGB 98/95/63, hue 55 deg, luminance 85 -- from 68
  without it, against D-with-strands' 97 / 58 deg (`png/alicehair/a3_nee.png`): 60 % of the
  gap closed, 12 % still under D. Candidates for the rest: the walk's 32-bounce cap on a deep
  chain, and NEE's single light sample per fiber vertex on a hall whose largest emitter is a
  45 m quad lit only along its gridlines. Cost, paired -- CORRECTED as for the fold: on the
  head-filling view the camera pass is 1:25 without HAIR-NEE and 1:41-1:58 with it (+20-40 %;
  two shadow rays per fiber vertex through the mass); the earlier "within noise" was a frame with
  almost no hair in it. The NEE
  term is monochromatic (camera wavelength), so it adds coloured speckle the chroma filter
  removes; a SPECTRAL NEE at fibers (shared shadow ray, BCSDF x spd at the SpecThr grid) is the
  clean follow-up and would let the flyby drop the filter's chroma bleed at small exhibits.
  **The GLOSSY half is built on BOTH backends** (host 0.341.0, device 0.342.0) -- one shadow ray,
  evaluated over the SpecThr grid. `tools/specnee_rig.py`: no bias against mode D, chroma halved,
  GPU and CPU agree. On gallery_rain's gyroid the chroma fell 19.5 -> 13.8 and the mean went 0.79 ->
  0.91 of mode D, with the two backends 0.6 % apart. Cost +16 % host / +23 % device.
  **The FIBER half is built too (0.343.0) but DEFAULT OFF** (`-spec-nee-hair`): measured -1.7 %
  chroma and +5 % mean on Alice's hair for +26 % of the camera pass, and indistinguishable from the
  scalar form on the rig's fiber ball. Hair's colour noise is path variance through the mass (0.333.0
  measured that: x10 photons did not move it), not the connection's wavelength -- so it is kept
  behind a flag rather than charged to the flyby. The DEVICE fiber half was not written, for the
  same reason.
  (Machine note: CUDA 13.4 was installed on this box at 14:53-15:03 today -- that is what filled
  D: -- and a shell older than the install lacks `CUDA_PATH_V13_4`, which the regenerated
  project's `CUDA 13.4.props` needs: "The CUDA Toolkit directory '' does not exist". Set it, or
  open a new shell.)
  **The fold's cost, paired -- CORRECTED.** The first measurement ("+15 %") used the harness's
  default camera, which shows the whole floor with a 60-px doll: barely any hair pixels. On a
  HEAD-FILLING view (`-view 0.25,0.14,0.30/0,0.09,0/20`, 960x540, 24 spp, 1 M photons, CPU) the
  camera pass is 1:03 without the fold and 1:41-1:58 with it (+60-85 %): 27 BCSDF builds per
  fiber bounce is expensive where the frame is all hair. The angular terms of the BCSDF do not
  depend on wavelength -- only the lobe attenuations do -- so a per-lobe fold (angular terms
  once, attenuations per bin) should cut that to a few percent. At flyby scale (hair a few % of
  the frame) it is still negligible.

**D. Flyby cost.** Paired on the still: 522 s with hair vs 112 s without (4.7x); the camera pass
(~17 s/spp vs ~4) because a path entering the mass bounces strand to strand before it lands on a
diffuse surface. 1147 frames: ~33 h -> ~166 h. Levers, cheapest first, each MEASURED PAIRED:
  1. `segments 1  points 5` (a third of the segments) and fewer strands -- geometry only.
  2. Russian roulette (A.2) -- fewer bounces on average.
  3. Gather at the fiber (C) -- turns a long path into one gather.
  4. LOD: hair off beyond a distance, with a CAMERA-SIDE stochastic fade (a per-frame
     probability that a camera ray ignores a strand hit) so the switch is seamless -- NOT a
     per-frame `count` ramp, which would force a photon-map rebuild per frame and cost more
     than the hair (the flyby's whole economy is one map, 1147 gathers). Only valid once A.3
     holds, or the fade itself is a visible colour shift.
  5. The flyby's own blockers still stand (item 1 below): COMMIT limit, silent launch failure,
     no `-frames` range.
  **MEASURED 2026-09-17 (after 0.334.0).** The flyby frame with hair is mode M on the CPU
  (`sceneUsesHairMaterial` refuses the GPU photon map): 960x540, 24 spp, 20 M photons, NEE ->
  5:04 alone on the machine, i.e. ~97 h for 1147 frames. The SAME frame without hair gathers on
  the GPU in ~67 s (5.7 M of 12.4 M samples in 31 s), 4.5x faster. So lever 0, ahead of the four
  above: a device Hair case for mode M's GPU gather (sample the device BCSDF and continue, the
  DSpecThr fold, NEE at the fiber), then drop the gate for mode M and prove GPU == CPU on a hair
  scene. The device forward tracer already runs hair (the deposit pass), so the sampler exists.
  **BUILT (0.335.0, `scraps/gpu_hair.py`).** GPU vs CPU on a head-filling view: luminance ratio
  1.05-1.09, hue within 5-7 deg, per-pixel diff at the frames' noise level -- the device offset the
  base shows too, nothing hair-specific. **The filter for the flyby, measured on the GPU base at
  20 M** (`scraps/_a1/compare_dn.py`): `-denoise -fireflies 3 -denoise-levels 2` keeps the hue
  (54.0 -> 53.2 deg), +4 % luminance, chroma speckle 10.4 -> 4.7; `-denoise-levels 1` and
  `-denoise-chroma 1` shift the hue to 33 deg (worse) -- so the recipe is levels 2, not the default
  3 (the earlier "bleed to 74 deg" was the 2 M map's own colour as much as the filter). The
  gallery still with strands at 20 M photons: 5.75 s per
  spp on the GPU -> ~2.3 min a 24-spp frame -> **~44 h for 1147 frames** (was ~97 h on the CPU).
  Its hair reads luminance 81, hue 71 deg (CPU+NEE 85 / 55, D 97 / 58).
  **The fold's per-lobe form -- BUILT (0.336.0)** in three steps, each proven equal to the last
  (GPU bit-identical, CPU within rounding): the BCSDF rebuild replaced by one exp + Ap() per bin
  (no gain -- the rebuild was not the cost), the colour inversion's three pow() hoisted and its
  24-bin table cached per material (no gain on a busy machine), then the angular products taken
  from the sample's own f() and the Fresnel term hoisted so a bin is one exp and a four-lobe
  recurrence: OFF 1:12 / 1:28 vs ON 1:47 / 1:47 on the head view, i.e. +20-50 % against the earlier
  +60-85 % -- load-limited numbers (the machine was in use); a quiet re-measure is owed.

**E. The hair-authoring GUI tool** (agreed 2026-09-17; design in 0.6 below).

### 0.6 THE HAIR-AUTHORING GUI (agreed 2026-09-17) -- design, on what already exists

**Why it is feasible.** ftrace already has: an imgui + Direct3D 11 viewer shell (`src/viewer_gui.cpp`,
`-viewer`) with tabs, orbit/zoom 3-D panes, SOLID and WIREFRAME rasterizer states, mesh vertex
buffers, a strand -> display-mesh converter (`strandToMesh`), click-to-inspect in its Fields pane,
and a Render pane that path-traces the loaded scene in-process; a raster preview with a host z-buffer
(`-explore`, `raster.h`); the fur generator (`generateFur`) and the recursive curve flattener as
plain functions; a `camera_curve` editor that already round-trips authored control points through
`Loaded::authoredCurves`. The tool is those pieces pointed at `curve` / `fur` blocks.

**What is NEW:** (a) surface picking -- a ray from the clicked pixel against the target mesh (its
BVH), so a plotted point lands ON the scalp; (b) a curve-hierarchy editor (curves of curves to any
level, each level its own colour); (c) an FTSL writer/reader for nested `curve` blocks and the
`fur` block, keeping the AUTHORED points (the loader flattens them away; retain them the way
`authoredCurves` does for cameras).

**Entry:** `ftrace -groom <scene.ftsl>` (or a bare mesh: auto-scalp = the whole object) opens the
viewer shell with a Groom tab. Everything in the scene renders in the 3-D pane; the target of the
`fur` block is what you pick on.

**Phase 1 -- VIEW (read-only, immediately useful) -- BUILT 0.329.0, `ftrace -groom <scene>`:** load a scene; draw the target object solid or
wireframe; draw every `curve` as a polyline, LEVEL-COLOURED (leaf guides / rings / the curve of rings
...), control points as dots; a tree panel of the hierarchy (name, level, count/density, closed,
spline); a toggle "generate hair" that runs the real `generateFur` on the fur block and shows the
strands (as tubes, via strandToMesh) -- and hides them again, because the hair hides the curves.
Judge: open `scenes/alice_hair.ftsl` and see her scalp, the four rings in four colours, and the
groom on demand.

**Phase 2 -- AUTHOR points -- BUILT 0.330.0 (`src/groom.h`; the round trip proven by `tools/groom_rig.py`):** Verified by driving the GUI (`tools/gui_drive.ps1`): N, two plotted points on the cap, an off-cap click refused, a surface drag, Ctrl+S -> the guides file rewritten with only the new strand added (rest byte-identical), the scene reloads with 70 curves and the same 13 280 fur strands. click the surface to plot a control point (picked on the mesh, so the
root is on the skin); drag to move along the surface; a modifier to pull a point OFF the surface
along the normal (tips hang in the air) or in the screen plane; Del; N for a new leaf curve; radius
per point; undo. Save writes the hair file (curves + fur) and reload round-trips it exactly.

**Phase 3 -- HIERARCHY -- BUILT 0.331.0 (live preview through `flattenCurveForTool`; `-groom-check` in the rig). Verified by driving the GUI: Ctrl-click two guides, G -> `curve_1 [L1]` with both as children; `+` on count four times -> four blended instances previewed; Ctrl+S -> `curve "curve_1" { count 4 curve "g_0_0" curve "g_0_1" }` appended, `-groom-check` PASS on all 71 curves:** select curves -> "group into a curve of curves" (a new node with them as
children, next level up, next colour); node parameters: `count` / `density` / `density_at t rho`
keyframes (drawn as ticks along the node's path), `closed`, `spline`; the node's PATH (through the
children's roots) drawn in the node's colour; the blended instances previewed live as thin polylines
when `count` is set, so you see the interpolation before any hair exists. Any depth: a curve of
rings of guides is three colours.

**Phase 4 -- FUR + RENDER -- BUILT 0.332.0 (statements edited as text; bald zones picked and drawn; the fur block patched into its span in a mixed file; `save + render` spawns a real ftrace with the live window). Verified by driving the GUI: `count` retyped to 12000 and a bald centre picked on the forehead -> only the fur block's lines changed in the copy of alice_hair.ftsl (its inline comments lost, everything around it byte-identical), the patched scene loads (12 664 strands, 2 336 culled by the moved zone), and `save + render` produced a real mode-M frame from the pane's framing (`png/groom/scene_groom.png`):** the `fur` block's parameters in a panel (count, radius, guide_blend,
clump, curl, jitter, spline, seed); `bald` zones placed by clicking a centre and dragging a radius,
drawn as wire spheres; follicles are automatic and area-uniform over the `on` object (existing
behaviour) with an option to show the root dots; "Render" hands the saved scene to the viewer's
in-process path tracer so the real hair can be judged without leaving the tool.

**Order and cost:** Phase 1 first (a day: it is display + the tree, no editing), then 2, 3, 4. The
mode-M / flyby-cost work (0.5) is independent of the tool and can interleave.

**All four phases are built (0.329.0 -- 0.332.0).** Left for polish: a live fur regenerate
without a reload (needs the parse half of `addFur` split out so a scratch Builder can run it),
named-sphere `bald "name"` zones drawn, the `on` mesh chosen from a list, per-point radius
dragging, and a `-groom` on a bare mesh with no scene (auto-scalp).

**Phase 5 -- SECTIONS + GROW INSIDE -- BUILT 0.372.0.** Every mesh part (a glTF material by name,
or a whole mesh) is listed with show/hide and an opacity slider; see-through parts are drawn
blended and clicked / hovered through; the parts a scene skips (`skip_material`) are loaded as
reference geometry, so a sculpted hairdo can be groomed inside; "grow inside" puts a strand's root
on the scalp and its later points inside the part at a chosen depth, and drags keep a point's
depth. Picks root on every fur block's `on` mesh. Headless check: `-groom-sections`.

**Phase 6 -- PLACEMENT + GRID + MULTI-SELECT + HELP -- BUILT 0.373.0** (asked for after the first
real use of Phase 5: points only ever landed on the scalp, the see-through shell was unreadable,
the tree's checkboxes looked like a selection that nothing could delete, and nothing explained the
tool). `roots` is a per-section tick (default: the fur blocks' `on` meshes); "place new points" is
on surfaces / in the air (at the view depth of the point followed) / inside a section; `sketch`
draws a strand along a drag; `grid` draws a part as hidden-line contour lines; Shift-drag
box-selects points, Del deletes points / Ctrl-selected curves / the point (a deleted guide leaves
the groups that list it); a Help window (F1) explains everything, and the line above the pane says
what the next click does. Still to do: a depth pre-pass so a closed see-through shell does not
blend twice, snapping a whole existing strand inside a part, and moving a box selection together.

**Phase 7 -- READING THE SHELL -- BUILT 0.374.0** (the grid did not make the hair readable in use):
bright edges (a Fresnel / x-ray alpha on see-through parts, now the default look of a skipped
part instead of the grid), hue by depth and a colour per grid line (no red: the guides' colour),
and a SLICE -- a slab across x / y / z / the view, moved with Ctrl+wheel, its cross-section drawn
in white, optionally cutting the guides and the solid parts ("look along it" turns the view to
face it: from above it reads like a scan). What a slab cuts away is gone for clicks and hovering,
and "inside a section" places inside the slab. Still to do: the drags (sketch, box select, point
drags) have no automated test (known-issues GROOM-DRAG-UNTESTED).

## 1. The `gallery_rain` 960x540 flyby — THE DELIVERABLE, and it has never been launched

1147 frames, `camera_curve "fly"`, mode M. Everything below it (`-sunnee`, VOLCACHE, the spectral
fixes, the beam work) exists to make this frame cost and this image quality possible. The single
frame currently renders in ~96 s.

**Three known blockers, all already logged — read them before launching, not after:**

- **The machine's COMMIT limit, not its RAM, is the ceiling** (`known-issues.md`, "the `gallery_rain`
  600-frame mode-M flyby cannot start"). The verified showcase command died in the film allocation.
  That entry has the exact command and the diagnosis; the flyby is now *1147* frames rather than
  600, so the allocation is larger, not smaller.
  **Re-read 2026-09-17: the film allocation it died in no longer exists on the GPU path** -- the
  shared mode-M device render hands each frame to the host through `onFrame` and releases it
  (main.cpp ~24725: "a flythrough runs in one frame of host RAM"), so the run holds one 960x540
  film plus the photon map (~1 GB at 20 M photons), not 1147 films. The commit charge of other
  processes on the machine is still what it is; check `commit available` before launching.
- **A mode-M GPU gather can die with `unspecified launch failure` under concurrent GPU load — and
  the batch carries on as if it had not** (logged 2026-09-16). On a 1147-frame run that silently
  produces a hole in the sequence. Decide how the run detects this *before* starting it.
- ~~There is no `-frames A B`~~ **Built (0.337.0)**: `-camera fly -frames A B` resumes at any frame.
- The "batch carried on" half of the launch-failure entry is the chain's, not ftrace's: a failed
  kernel exits 1 with `[cuda] ... kernel failed: ...` as the last line (`cudaCheckKernel`); a
  chain that checks exit codes and re-runs `-frames N end` recovers the sequence.

**Before launching:** render a handful of scattered frames (`-camera fly0000`, `fly0400`, `fly0555`,
`fly1146`) at final settings and look at them. Cheap insurance against discovering a framing or
exposure problem 900 frames in.
**DONE 2026-09-17, then REDONE after 0.340.0 (`png/flyframes2/sheet.png`; the first set is stale --
it predates GLOSSY-NEE, so its gyroid was 44 % dark).** The four frames at the final recipe --
`-mode M -device gpu -n 20000000 -spp 24 -r 960 540 -denoise -fireflies 3 -denoise-levels 2`
(with hair on the GPU since 0.335.0) -- render clean: the hall, the gyroid, the compote, the grid
all as in the stills; Alice is at the frame's right edge in fly0000/fly1146 and a 30-50 px blonde
figure in fly0400/fly0555. Gathering one frame alone takes ~2 min (5.75 s/spp), so the whole
flyby is ~40-45 h of GPU time; `-frames A B` resumes a stopped run. After the GLOSSY-NEE fix the
two gyroid-facing frames brightened 5.5 % overall (fly0000 33.8 -> 35.7 mean luma, fly1146 33.6 ->
35.4) and the gyroid reads gold rather than dull; the two distant frames moved 0.3-0.5 %. **One
honest caveat carried in from the fix:** the glossy NEE term is monochromatic (one wavelength per
connection, as every direct term in this walk is), so the gyroid now carries visible chroma speckle
that `-denoise-levels 2` thins but does not remove. The CPU gather has always looked like this --
the GPU now matches it -- so this is parity achieved, not a new defect. A SPECTRAL glossy NEE
(the shadow ray shared, the BSDF and the emitter spd evaluated on the `SpecThr` grid) is the clean
fix, and is the same follow-up already recorded for HAIR-NEE. **Decisions that are the
user's:** launching the run (it owns the GPU for two days; other GPU jobs alongside a long
mode-M gather are what killed the cloud-circuit run), and whether to LOD the hair -- on the GPU
the strands read luminance 81 / hue 71 deg against the molded base's 86 / 54 deg, so a switch
would show a small step; without one the cost is as above.

## 2. BUILT opt-in (0.339.0) — and the premise it was written on was WRONG

glTF's metalness is **per texel**; ftrace's material type is **per material**, so the importer
typed the whole material by the map's mean.

**The mechanism is built** (`-import-metal mix`): the body of the `layered` dielectric becomes TWO
lobes -- a glossy metal tinted by the base colour, and the diffuse -- chosen per texel by the
metalness map through `mixWeightTex`. It stays ONE level of compound, which is what both resolvers
unwrap (host `mixResolveChild`, device `dResolveCompound`), so the scene still renders on the GPU;
wrapping the layered stack in a mix instead would have nested two compounds and silently shaded the
dielectric through the `default:` branch.

**But the premise was wrong, and the measurement says so.** This entry claimed "p90 0.53 -- parts of
that one material are properly metallic". They are not. Alice's metalness channel (the GLB's 4096^2
metallicRoughness B plane, histogrammed): **max 0.612**, mean 0.281, median 0.251 --
13.9 % near zero, 45.5 % in 0.2-0.3, 20 % in 0.3-0.4, and a 15.5 % lump at 0.5-0.6. **Nothing in the
asset is metal.** It is the AI-generator house style: a mid-grey metalness that is not a physical
statement about anything. Honouring it to the letter is defensible glTF compliance and makes her
dress visibly metallic (`png/alicehair/mm_dress.png`) -- a change to the look of the user's
deliverable, decided by an artifact of the generator.

So the flag defaults to `mean` and **the default import is byte-identical** to 0.338.0 (verified:
mean |diff| 0.00 on a 960x540 mode-M frame). Whether Alice should use `-import-metal mix` is the
user's call, and the flyby is the thing it would change.

## 3. DONE (0.338.0): `emit_orient auto|keep|flip` — an emissive enclosure can glow inward

So an emissive **enclosure** — a furnace, a cove, the inside of a softbox or a lampshade — renders
black, with no diagnostic. Found while building the coat validation rig, where it cost two wrong
measurements before it was understood.

Cause: an emissive mesh's signed volume about its centroid is measured and, if negative past
`-1e-6 * area^1.5`, every triangle's winding is reversed so emission points outward. The intent is
right (an inward-wound import like `torus.obj` would otherwise glow into its own hollow) but an
enclosure is indistinguishable from that case. **The real rule is planarity, not closure**: any
emissive mesh with triangles in more than one plane is at risk.

**Built as scoped:** `emit_orient auto|keep|flip` — an opt-out, not a cleverer heuristic. `auto`
also stopped being silent: it prints what it decided and names the opt-out. `tools/emit_orient_rig.py`
(6 checks): inward cube black under `auto`, lit under `keep`, `keep` == the six-planar-mesh
workaround to 0.64 %, `flip` == `keep` to 0.29 %, a bad value refused by name. FTSL §8.4.

## 4. DONE (0.340.0): the device mode-M gather now does GLOSSY-NEE — the backends agree

Root-caused and fixed. Re-measured media-free with masks from an independent mode-D reference (the
first attempt masked on one of the two frames under test, which is a selection bias that
manufactured a result): **the floor grid was never the problem** -- grid lines agree to 0.7 %,
plinths to 1 %, fur to 0.2 %. The whole gap sat on the **gold gyroid** (CPU/GPU 1.437, GPU dark).
Four hypotheses eliminated with controls (gather-footprint probe, bounce truncation, caustic map,
material shading via mode R), then found: the host gather does next-event estimation at a glossy
vertex and the device gather did not. Fixed; gyroid CPU/GPU **1.437 -> 0.975**, the CPU bit-identical.
Full chain in `known-issues.md`. **Both backends are still ~21 % under mode D on the gyroid and
~47 % on glass** -- mode M vs BDPT on specular objects, a different question, now recorded there.

## 5. DONE (0.354.0): A3 — the stochastic layered model, `coat { scatter stochastic }`

The analytic coated body is built and validated (A1 0.323.0, A2 0.324.0). What is missing is a
**directional** body under a coat, and it is no longer a judgement call — the deferred trigger's
condition 2 has fired with numbers:

- Up to **-37 % in directional albedo and -34 % in lobe width** on a glossy body under a smooth
  coat, against the "a few percent" bar the trigger itself set. `tools/a3_snell.py`.
- Both controls pass, so that number means what it says: no coat -> 0.13 %, Lambertian body ->
  0.23 % (which independently reconfirms A1's derivation).
- **No cheap fudge exists**: the lobe-width error *changes sign* with roughness, so no roughness
  rescale fixes both ends.

**An exact result worth keeping in mind:** Snell in-and-out of a *smooth* body is the **identity**
(`sin t_out = n sin t_t = sin t_i`). So this is not "the coat bends the light" — it is only about the
body's MICROFACET normal disagreeing with the coat's, which exists only for a rough body, which is
exactly where TIR traps part of the lobe and no closed form survives. The two are inseparable.

**Why not built:** `f(wi,wo)` and `pdf(wo|wi)` have no closed form; NEE needs the first at every
shading point and BDPT/VCM need both at every vertex. That is the stochastic-evaluation BSDF
(Guo/Hasan/Zhao 2018) the trigger already names — real architecture, with an MIS decision to make up
front rather than halfway through.

**Next, if picked up:** build the brute-force reference IN THE RENDERER (mode R or A/B/C with the
coat traced explicitly, which needs no MIS pdf), in an enclosure, and confirm the Python numbers end
to end before committing to the architecture.

**PRECONDITION NOW MET (0.349.0) — the end-to-end number exists, and it is a different SHAPE from
the prediction.** `tools/a3_reference.py` traces the coat explicitly (a rough glossy sphere
concentric inside a smooth dielectric sphere, gap 0.0005, so entry and exit share a normal with the
body and TIR and the multi-bounce series happen for real) and measures directional albedo in a
**furnace** — a uniform `light env` dome, where there is no delta source and therefore no firefly
tail, and where sphere radiance / background radiance *is* the directional albedo.

| body roughness | true (explicit) | analytic `layered` | error |
|---|---|---|---|
| 0.02 | 0.6288 | 0.4283 | **−31.9 %** |
| 0.10 | 0.6218 | 0.4283 | −31.1 % |
| 0.25 | 0.5760 | 0.4283 | −25.6 % |
| 0.45 | 0.4954 | 0.4236 | −14.5 % |

**The analytic albedo is essentially flat in roughness while the true one falls**, so the model is
worst for a SMOOTH body and converges as the body roughens. That is the *opposite* ordering to what
`a3_snell.py`'s lobe/TIR argument implied, and the reason is clear once seen: the model applies the
Lambertian recycling series `a(1−F_dr)/(1−a·F_dr)` whatever the body's directionality. A smooth body
has **no** TIR series at all — its light leaves at the mirror angle, inside the critical cone — so
the correction should not be applied to it; as the body roughens, more of its lobe genuinely lands
beyond the critical angle and the Lambertian assumption becomes appropriate. Magnitude agrees with
the Python (−32 % measured against −37 % predicted).

**The control that makes this believable, and the one it replaced.** The rig's first control said
"the coat is the exact identity for a smooth body, so the two must agree at roughness 0.02" — and it
failed at 31.9 %. That premise was wrong: the identity is a fact about the *physics*, and the
model's defect is precisely that it does not reproduce it, so the control was measuring the effect
under test and calling it a rig failure. The control now sets the coat's index to **1.0**: with no
index contrast there is no refraction, Fresnel or TIR, so both constructions must collapse to the
bare body's albedo. They do — 0.6210 vs 0.6197, −0.2 % — which tests the instrument rather than the
claim. *A control has to be something the rig must satisfy even when the hypothesis is true.*

Two earlier rig bugs, both caught the same way: a 0.03 shell gap is a ball LENS rather than a coat
(the refracted ray lands on a different part of the body with a different normal), and the disc ROI
was sized by eye at more than twice the sphere's projected radius, so most of it was background the
glass refracts into.

**BUILT AND MEASURED (0.354.0).** `src/layered.h` simulates the stack position-free and uses the
**measured** bounce distribution in place of the analytic model's assumed geometric one. Enabled
with `coat { scatter stochastic }`, off by default. End to end on the furnace:

| body roughness | true | analytic | stochastic |
|---|---|---|---|
| 0.02 | 0.6288 | 0.4283 (−31.9 %) | **0.6191 (−1.5 %)** |
| 0.10 | 0.6218 | 0.4283 (−31.1 %) | **0.6106 (−1.8 %)** |
| 0.25 | 0.5760 | 0.4283 (−25.6 %) | 0.5892 (+2.3 %) |
| 0.45 | 0.4954 | 0.4236 (−14.5 %) | 0.5503 (+11.1 %) |

Worst error 31.9 % → 11.1 %. **It needed none of the architecture this item feared.** The concern
was that `f` and `pdf` have no closed form and that NEE/BDPT/VCM need both at ~40 call sites. But
`layered` is not a BSDF in this renderer — it is a *resolver*: every tracer turns it into a child
material index before the material switch, so no `f`/`pdf` anywhere has a Layered case, and the
coat survives only as a selection probability plus an albedo remap. The whole −32 % lives in that
remap. Replacing it touched no MIS call site at all, and the Guo/Hasan/Zhao stochastic-evaluation
BSDF — with its up-front MIS decision — turned out not to be needed for the defect that was
actually measured.

Residual: the moments are averaged over a cosine-weighted incidence, since the albedo accessor has
no incident direction, which is why the error grows with roughness. Fixing that means giving the
accessor an incidence, not a different model.

**The LOBE-WIDTH half is NOT measurable with this rig, and now has a control saying so.** Each claim
is gated by its own `ior 1.0` control, and they disagree:

| control (coat index 1.0, i.e. *no coat*) | explicit | analytic | diff |
|---|---|---|---|
| directional albedo (furnace) | 0.6210 | 0.6197 | **−0.2 %** — PASS |
| lobe width r50 (sun scene) | 0.322 | 0.355 | **+10.2 %** — FAIL |

With no coat present at all the two constructions differ in lobe width by 10.2 %, which is *larger
than several of the differences the sweep attributes to the coat* (−5.5 % at roughness 0.02). So the
r50 column is dominated by a systematic difference between the two geometries — the explicit scene
carries a second sphere the analytic one does not — and cannot be attributed to the layered model.
**Those numbers must not be cited.** Measuring the lobe claim needs a rig whose two sides are
geometrically identical: an explicit direction sweep against a BSDF evaluation, not two renders of
different scenes.

Splitting the gate per claim mattered: a single combined gate would have let the lobe control's
failure suppress the energy result, whose own control passes on its own terms. **The energy claim is
established; the lobe claim is untested.**

## 6. DONE (0.344.0): the heterogeneous spectral-media tier's end-to-end number

`tools/specmedia_rig.py`: **110.1 % channel spread against mode D -> 2.0 %**, with the flat control
on the same scene at 3.3 % (so the residual is the beam estimator's noise floor, not a spectral
error). `FTRACE_SPECMEDIA=0` forces the scalar tier on a coloured medium and is what supplies the
"before". The tier was never the thing that was slow — the abandoned scene was spending a flyby's
beam budget (4235 beams per probe) on a validation; cutting `-beamcount` scales that estimator's
noise, not its mean.

**The lesson worth keeping is check 1.** The rig's first scene measured a glowing panel seen
directly through the fog, and `FTRACE_SPECMEDIA=0` came back *identical* to the fixed build. That is
right: a directly-viewed emitter samples one wavelength end to end and was never biased. The bug
only exists where a camera segment's transmittance multiplies a sum over photons of many
wavelengths — a surface **gathered from the photon map**. Without the sensitivity control the rig
would have reported a confident number from an instrument pointed at the wrong path.

## 7. DONE (0.337.0): `-frames A B` renders a RANGE of a `camera_curve`

**Correction found 2026-09-17:** a single frame *can* be selected — the curve's frames are ordinary
named cameras, so `-camera fly0555` works. (`-frame N`, `-camera fly#555` and `-res` do not exist;
the flag is `-r W H`.) The range is built: `-camera fly -frames 642 699` keeps only the frames
whose number lies in 642..699 (an empty selection is an error naming the path's range). Tested on
gallery_rain's `fly`: frames 5..7 render three files; 2000..2100 refuses.

## 9. Characterised, no action decided: mode D's heavy noise tail

Mode D's per-frame noise falls as roughly `spp^-0.15`. The firefly framing was largely retired
(2026-09-12) — both modes peak at the same pixel at every seed — leaving a 4 %-energy, 1669x-peaked
**connection** residual that is shared BDPT machinery rather than anything mode-specific. Recorded
in `known-issues.md`; no fix proposed, and it is not blocking anything.

## 10. Retired plans (moved 2026-12-13)

`TODO.md` is the project's only plan (the user's decision, 2026-12-13). The five planning files that ran
beside it are kept here verbatim, their headings two levels down. What was still open in them, checked
against the code that day, became entries in `TODO.md`, or its section 4.8 where the user had decided
against it; the rest had shipped or been superseded. A reference elsewhere to one of them means its
section here:

- "ROADMAP (N)", "ROADMAP N", "ROADMAP item N" or "ROADMAP.md" item (N): section 10.1's item (N). So
  "ROADMAP 11" is 10.1's "(11) Animation in the renderer", and its stages A-E are under "Decided
  (2026-11-03)" there.
- "ROADMAP_records" section X: section 10.3's section X.
- open-work's IDs (C9, J3b, E4, F7, G3, G4, D1-D3): section 10.5.

### 10.1 `ROADMAP.md` (the feature roadmap, last updated 2026-11-04)

**Roadmap**

Planned rendering features, ordered by how they build on each other. This file is
forward-looking (what we intend to build); `known-issues.md` tracks bugs/tech-debt and
`README.md` documents what already ships. Mark items **DONE** (with a date) as they land
and migrate the user-facing description into `README.md`.

---

#### What exists today (the baseline these build on)

Being precise, because the names overlap and it's easy to assume we have more than we do:

- **Forward light tracing / photon *splatting*** — modes A/B/C. Photons are shot from the
  lights; at each surface/emitter/volume vertex the path is **next-event connected to the
  camera(s) and splatted** onto the film. A photon's flight is camera-independent until the
  splat, so one photon flight can splat to **all cameras at once** (the shared multi-camera
  pass, `main.cpp:1145`). **There is no stored photon map** — nothing is deposited into a
  queryable spatial structure; energy goes straight onto the sensor. This is the
  light-tracing half of BDPT, *not* Jensen-style photon mapping.
- **Backward path tracer** — mode R. Camera-origin rays, unbiased, best specular/GI quality;
  **shares no work across cameras** (each frame re-traces from scratch).
- **BDPT** — mode D (`bdpt.h`). Full bidirectional **vertex connection** with balance-heuristic
  MIS (Veach / PBRT-v3 structure). Has the connection strategies and the MIS machinery, but
  **no vertex merging** (no density-estimation sampling technique).
- **Composite** — mode P (forward light tracing + a camera-side path).
- **Participating media** — homogeneous + heterogeneous (procedural `density` expression /
  pattern fields), Henyey–Greenstein phase, delta/ratio tracking, box/sphere/implicit bounds,
  multi-medium superposition. Full on forward (A/B/C) + BDPT (D); **global-homogeneous only**
  on backward (R). Plus Beer–Lambert absorption inside dielectrics.

**Triangle meshes already exist** (correction): `src/mesh.h` + `src/bvh.h` + `Tri` (geometry.h)
give a working OBJ loader, a binned-SAH BVH, Möller–Trumbore intersection on **both CPU and GPU**,
per-vertex UVs, per-face `usemtl` materials, and transforms — meshes render in **all** modes
(A/B/C/R/D/P). What the mesh path *lacks* is **smooth per-vertex normals** (OBJ `vn` is dropped, so
everything is flat-shaded — the biggest quality gap), plus glTF, instancing, emissive triangles,
and normal maps. Item (5) is therefore scoped to those gaps, not a from-scratch primitive.

**So we do NOT yet have:** a stored photon map, progressive photon mapping (PPM/SPPM), VCM/UPS
merging, external volume-asset (VDB) import, or **smooth-shaded / glTF meshes**. Those are the
items below.

##### Dependency graph

```
        ┌──────────────────────────────────────────┐
        │  (1) Photon map / view-independent cache   │   ← keystone
        └──────────────────────────────────────────┘
             │                         │
             ▼                         ▼
   (2) Progressive PM (PPM/SPPM)   (3) VCM / UPS
                                   (needs BDPT ✔ + merging from (1))

   (4) .vdb / NanoVDB volumes    ── independent, can land anytime
   (5) Triangle-mesh primitive   ── independent, can land anytime
```

Item **(1) is the keystone**: it's the data structure that unlocks both progressive photon
mapping and VCM's merging term, *and* it's the direct answer to "share GI work across hundreds
of cameras while keeping backward-tracer quality." Build it first.

---

#### (1) Photon map / view-independent radiance cache — DONE (mode `M`)

**Status.** Shipped as `-mode M` (`src/photonmap_render.h`): a forward photon pass deposits
records into a uniform hash grid (`src/photonmap.h`), and a backward camera pass gathers by
radius with optional one-bounce final gather (`-pmfg`). All five design steps are covered,
including **step 5 — cross-camera reuse:** `runSharedPhotonMap` (`main.cpp`) builds the map
**once** and calls `renderPhotonCamera` per camera, so a flythrough of a static scene pays the
forward trace once and only re-gathers per frame (each frame's gather noise is independent).
Runs on CPU and GPU (`dPhotonGather` in `render_cuda.cu`). This structure is also the base
that PPM/SPPM (item 2, mode `S`) and VCM (item 3, mode `U`) build on. Original design below.

**Goal.** A stored, **view-independent** spatial structure of photon records that a backward
camera pass can query by radius (density estimation) — so light transport is computed once and
reused, both across pixels within a frame and **across many camera frames of a static scene**
(exactly the flythrough case: scene fixed, only the camera moves).

**Why.** Three payoffs from one structure:
1. **Share work across cameras with R-grade quality.** Build the map once; each camera does a
   cheap backward **final-gather** pass against it instead of re-tracing full GI. This is the
   "sharing *plus* backward specular quality" combination that plain photon splatting (A/B)
   can't give and mode R doesn't share.
2. Foundation for **PPM/SPPM** (item 2).
3. Foundation for **VCM merging** (item 3).

**Builds on.** The forward photon tracer already *generates* the photon flights — today it
splats them; here it **also (or instead) deposits a record at each diffuse/volume vertex**.
The backward tracer (R) already provides the camera pass we'll bolt final-gather onto.

**Design sketch.**
- **Photon record:** world position, power/throughput (spectral — single-wavelength per photon
  in this renderer, so store λ + monochromatic power), incident direction, surface/volume flag.
- **Acceleration structure:** a **uniform hash grid** (cell size ≈ query radius), *not* a
  kd-tree — the hash grid is far friendlier to the CUDA backend (flat arrays, sortable by cell,
  no pointer chasing) and is the standard choice for GPU PPM/VCM. Build = bin photons into cells,
  sort/counting-sort by cell id, prefix-sum offsets.
- **Radiance estimate:** at a camera-ray diffuse hit, gather photons within radius *r*, weight by
  the BSDF and a kernel (constant or a smoothing kernel), divide by π r² × N_photons.
- **Volumes:** a beam/point density estimate for the medium (photon-in-volume records) gives
  volumetric caustics later; can be a follow-up.
- **New mode:** e.g. `-mode M` ("photon-mapped final gather"): forward photon pass → backward
  camera pass with one-bounce final gather into the map.

**Steps.**
1. Photon-record struct + a "deposit" path in `tracePhoton` (gated so A/B/C splat behavior is
   unchanged when the map is off).
2. Hash-grid build on CPU; then mirror to CUDA (`render_cuda.cu`).
3. Range query + radiance estimate; validate against mode R on a diffuse Cornell box (equal-time
   / equal-quality RMSE).
4. Backward final-gather camera pass; wire `-mode M`.
5. **Cross-camera reuse:** keep the built map resident and run the shared multi-camera final-gather
   over all flythrough frames (build once, gather per frame). This is the concrete flythrough win.

**Open questions.** Spectral density estimation (photons are monochromatic here — gather across a
wavelength band or per-λ maps?); radius selection (fixed vs adaptive); how to keep the direct +
specular components sharp (final gather only the *indirect* diffuse, trace direct + specular normally).

---

#### (2) Progressive photon mapping (PPM / SPPM) — **DONE 2026-07-12** (mode `S`)

**Shipped** as `-mode S` (`src/sppm_render.h`): repeated bounded photon passes with a
per-pixel shrinking gather radius (Hachisuka 2008/2009 shared-statistics form). Per-pixel
`SPPMPixel` state (tau/radius/nAcc/directSum + a re-sampled visible point) lives across
passes; each pass re-traces camera visible points (stochastic PPM), traces `-n` photons
into a fresh bounded `PhotonMap`, gathers at the current radius, and applies the
`R'² = R²(N+αM)/(N+M)` / flux-rescale update. `-n` = photons per pass, `-spp` = pass
count (or a `-time`/`-noise`/`-forever` budget), `-sppmalpha` = shrink rate (default 0.7),
initial radius from `-pmradius`/`-pmradiusfrac`. A single pass reduces algebraically to
mode `M` (verified). Plugs into the existing progressive driver (`runSppProgressive`) by
reporting `L·passes` so the divide-by-sppDone recovers the resolved radiance. CPU only.

**Original plan below.**

**Goal.** Converge the photon estimate without unbounded memory and without the bias of a fixed
radius: run repeated photon passes and **shrink the density-estimation radius** over iterations
(Hachisuka et al. 2008). **SPPM** (stochastic PPM) also draws fresh camera samples each pass, so
it's robust for distributed effects (DOF, motion, glossy) and converges to the correct result.

**Why.** Unbiased-in-the-limit convergence with bounded memory, and it **nails caustics and
SDS paths** — the specular gold / glass focusing that pure path tracing (R) and even BDPT
resolve slowly. Progressive = usable preview that keeps refining.

**Builds on.** Item (1)'s photon map + a **progressive radius schedule** and **per-pixel
statistics** (accumulated flux, current radius R_i, accumulated photon count N_i; the classic
R_{i+1}² = R_i² (N_i + αM)/(N_i + M) update).

**Steps.**
1. Per-pixel PPM state buffers (flux, radius, photon count).
2. Iteration loop: photon pass → gather → radius/flux update → repeat, with live progressive
   output (fits the existing `-window` / `-interval` progressive infra).
3. SPPM variant: re-sample camera subpaths each pass (shares the item-1 gather).
4. Validate caustic convergence on a glass-sphere / metal scene vs a long mode-R reference.

**Open questions.** α (radius-shrink rate) default; shared vs per-pixel radius; interaction with
the checkpoint/resume system (forward modes only today).

---

#### (3) VCM / UPS (Vertex Connection and Merging / Unified Path Sampling) — ✅ DONE (mode `U`)

**Status.** Implemented as render mode `U` in `src/vcm.h` (wired into `main.cpp`; CLI `-vcmalpha`,
default `0.75`). Each pass traces a light subpath + a camera subpath per pixel and combines all
BDPT connection strategies (emission, NEE, camera↔paired-light-vertex connection, connect-to-camera
splat) with SPPM photon **merging** under one SmallVCM-style balance-heuristic weight (dVCM/dVC/dVM
partial-MIS recursion). Progressive merge-radius shrink `r_i = R0·i^((alpha-1)/2)`; unbiased in the
limit; CPU-threaded (per-thread light-vertex/splat buffers, a counting-sort hash grid rebuilt each
pass). Single-wavelength handling: connections pair a camera path with its **own** light path
(shared λ → exact); merges use the standard spectral-photon-mapping XYZ estimate (MIS pdfs are
wavelength-independent so the balance weights stay a valid partition of unity).

**Validated.** Absolute-exposure Cornell boxes (`scraps/cornell_diffuse_abs.ftsl`,
`scraps/cornell_caustic_abs.ftsl`): mode `U` matches the mode `R` ground truth in absolute scale
(diffuse mean ratio ≈1.009; caustic mean ratio ≈1.003 — unbiased) and, at equal wall-clock time,
has **lower** RMSE-vs-`R` than SPPM both overall (3.93 vs 5.97) and in the caustic region
(3.26 vs 5.31). Fixed a latent bug found during validation: built-in (`-scene`, non-`-in`) scenes
never built a camera for modes `M`/`S`/`U` (they were absent from the `useCamera` list), leaving a
zero camera — now included.

**Goal.** Combine **BDPT vertex connections** (we have these — mode D) with **photon-map vertex
merging** (density estimation reinterpreted as an extra *sampling technique*), all weighted
together under **MIS** (Georgiev et al. 2012 "Light Transport Simulation with Vertex Connection
and Merging"; Hachisuka et al. "Unifying Points, Beams, and Paths in Volumetric Light Transport"
/ UPS). The single most robust unbiased estimator: connections handle what merging is bad at
(and vice-versa), MIS picks the best per path.

**Why.** Each technique covers the others' weak spots — diffuse GI, glossy interreflection,
caustics, and SDS all in one estimator. This is the "have it all" mode.

**Builds on.** **We already have the connection half** (BDPT + its MIS `MISWeight`) and **item (1)
gives the merging half** (the photon map). VCM is largely *gluing these together*: add merging
vertices as a strategy and extend the MIS weights to include the **merge densities** alongside the
connection densities (the delicate part — the "vertex merging as sampling technique with its own
pdf" accounting, including the acceptance-radius → pdf conversion and the number-of-photons factor).

**Steps.**
1. Reuse item (1)'s hash grid to store the light-subpath vertices per iteration.
2. Add the **merge** strategy: for each camera-subpath vertex, gather nearby light-subpath
   vertices and merge.
3. Extend `MISWeight` (in `bdpt.h`) to fold the merge pdfs into the balance heuristic so
   connections and merges are combined without double counting.
4. Progressive radius (shared with item 2).
5. Validate: VCM should match/beat both BDPT and SPPM on a scene with mixed caustics + diffuse GI
   (e.g. the gallery's gold gyroid + glass) at equal time.

**Open questions.** Full MIS derivation for this renderer's cosine-free volumetric phase densities
(the BDPT notes already flag these — merging must stay consistent with them); CPU-first then GPU,
or GPU from the start; memory budget for storing light vertices each pass.

---

#### (4) `.vdb` / external volume-asset support — ✅ DONE (`density vdb:<file>`)

**Status.** Implemented. `medium { density vdb:cloud.nvdb  sigma_t … }` imports a NanoVDB
FloatGrid as the heterogeneous density field. The single self-contained `NanoVDB.h` is vendored
into `src/third_party/nanovdb/` and confined to ONE loader TU (`src/vdbgrid.cpp`); everywhere
else sees only the NanoVDB-free `VdbGrid` POD (`src/vdbgrid.h`). On load the sparse grid is baked
into a **dense float lattice** + a world→index affine (recovered by probing `indexToWorld`), so
the *identical* trilinear sampler runs on CPU (`VdbGrid::sample`) and GPU (`dMedDensityAt` over an
uploaded lattice). The grid's world AABB auto-seeds the medium bound and its peak the
delta-tracking majorant. Validated: CPU and GPU renders of the imported fog sphere give
**bit-identical energy balance** (absorbed 0.9454 / escaped 0.0542 / residual 0.0004). Test asset
generator: `scraps/make_nvdb.cpp` → `scraps/cloud.nvdb`; probe scene `scraps/vdb_cloud.ftsl`.
Only float grids; dense bake (safety-capped) — a native sparse device sampler and fp16/emission
grids remain as follow-ups (see `known-issues.md`).

**Goal.** Load external VDB volumes into the existing heterogeneous `medium` path so authored
clouds/smoke/explosions (Houdini/Blender/EmberGen) can be rendered, not just procedural
`density "expr"` fields.

**Approach (decided).** Use **NanoVDB** — a single, header-only, **zero-dependency, CPU+CUDA
-native** VDB reader (the standard renderer-side VDB path). It reads `.nvdb`; `.vdb → .nvdb` is a
one-step conversion (Houdini / Blender / the `nanovdb`/`vdb_tool` CLIs). Chosen over (a) linking
full **OpenVDB** — a heavy TBB/Blosc/zlib/boost dependency chain we don't want in the CUDA build —
and (b) a from-scratch native `.vdb` parser, which is large *and un-validatable here* (no OpenVDB
and no sample `.vdb` files in this environment, so I couldn't verify it). NanoVDB volumes can be
generated with the same header, so the whole pipeline is testable end-to-end. A native `.vdb`
front-end (validated against a downloaded official OpenVDB sample) can be added later if raw `.vdb`
ingestion is ever required.

**Builds on.** `Medium` already has the heterogeneous machinery: a density multiplier
(`densityAt`, `scene.h:272`), a majorant (`densityMax`) for delta/ratio tracking, and box/sphere
bounds. This slots a **grid-backed density sampler** in beside the existing pattern-program one.

**Steps.**
1. Vendor `NanoVDB.h` (+ its minimal headers) into `src/third_party/`.
2. Add a grid-backed density to `Medium` (a NanoVDB grid handle, or a dense float grid sampled
   trilinearly) + its world transform; `densityAt` samples the grid when present.
3. FTSL grammar: `medium { density vdb:"cloud.nvdb"  sigma_t … albedo … g … }`; derive the medium
   bounds and `densityMax` from the grid's active AABB + max value.
4. CUDA: upload the grid buffer; sample on device (NanoVDB is CUDA-native).
5. Test: generate a fog-sphere `.nvdb` with NanoVDB's own tools, render it (mode D for the general
   case; mode B for a fast preview), verify against a matching procedural `density` field.

**Open questions.** Dense-grid (simple, memory-heavy) vs NanoVDB sparse tree (native, GPU sampler)
for the on-device representation; float vs fp16 grids; temperature/emission grids for fire (a
follow-up); level-set vs fog-volume grid types.

---

#### (5) Triangle-mesh gaps: smooth normals, glTF, instancing

**Already done** (don't rebuild): OBJ loading (`src/mesh.h`), a binned-SAH BVH (`src/bvh.h`),
Möller–Trumbore intersection on **CPU and GPU**, per-vertex UVs, per-face `usemtl` materials, mesh
transforms (translate/rotate/scale, composed through `group{}`), and rendering in **every** mode
(A/B/C/R/D/P). The `mesh { file "asset.obj" … }` grammar exists. So a Fab/Megascans/Blender OBJ
already drops into a scene, scaled/rotated as a transform. This item is the **remaining gaps**.

**Goal.** Close the quality/format gaps so authored models look right and more formats load:
1. **Smooth per-vertex normals** — ✅ **DONE** (2026-07-12). The OBJ loader now reads `vn`, `Tri`
   stores three per-vertex shading normals (`n0/n1/n2`), and both the CPU and GPU `intersectTri`
   barycentric-interpolate a shading normal at the hit (geometric normal kept as `hit.ng`). Normals
   transform by the inverse-transpose of the mesh transform (`Affine::applyNormal`). A mesh without
   `vn` falls each per-vertex normal back to the geometric normal in `Tri::finalize()`, so untouched
   meshes stay exactly flat-shaded (bit-identical). ✅ **Forward-mode smooth shading FIXED
   2026-07-15:** an earlier caveat noted the interpolated normal only smooth-shaded in the backward
   reference mode `R`. Veach's shading-normal **adjoint correction** (`shadingAdjointCorr` in
   `geometry.h`) is now applied to the light/particle throughput across the forward modes — `A/B/C`
   (`render.h`), `D` (`bdpt.h`), and `U` (`vcm.h`), plus the GPU twins (`render_cuda.cu`) — so they
   smooth-shade to match mode R. Modes `M`/`S` (photon-density gathers) needed **no** correction
   (they already smooth-shade); the one gather-side patch was the VCM vertex-merge (`vmGatherCorr`).
   Exactly 1 when `Ns==Ng`, so flat/analytic scenes stay bit-identical. See `known-issues.md`.
   **Crease-angle auto-smoothing** is also ✅ **DONE**
   (2026-07-15): `mesh { smooth [<deg>] }` (default `40°`) welds coincident positions and synthesizes
   angle-weighted per-corner shading normals (Thürmer & Wüthrich) from adjacent faces under the
   dihedral threshold — so a low-poly OBJ with no `vn` smooths its gentle facets while hard edges stay
   crisp. Opt-in (flat by default). Validated visually: a 280-tri UV sphere's facet panels collapse to
   a smooth gradient (mode R) with `smooth 60`, silhouette unchanged.
2. **glTF/GLB** — ✅ **DONE** (2026-07-12). A second loader (`src/gltf.h` + a self-contained JSON
   parser `src/third_party/json.h`) handles `.gltf` (embedded/external/base64 buffers) and `.glb`
   (binary container), bakes the node transform hierarchy (matrix or TRS quaternion), reads
   POSITION/NORMAL/TEXCOORD_0 + indexed or non-indexed triangles, and maps `pbrMetallicRoughness`
   onto the spectral BSDFs (baseColor→upsampled reflectance, metallic→glossy tint, roughness→lobe).
   Dispatched by extension in `addMesh`; `import_materials no` forces the FTSL material. *Not yet:*
   textures, KHR extensions, skinning/morph, sparse accessors, animation.
3. **Instancing** — ✅ **DONE** (2026-07-12). A two-level BVH (TLAS over instances → shared BLAS).
   `mesh_asset "name" { file … }` loads a mesh once into local space as a `Blas` (its own tris + BVH,
   `scene.h`); `mesh_instance { of "name"  translate/rotate/scale  [material …] }` adds a `MeshInstance`
   (toWorld/toLocal affine + optional material override) as an extra leaf of `Scene::bvh`. `closestHit`/
   `occluded` transform the ray into BLAS-local space and traverse the shared BLAS — the parametric `t`
   is preserved because `Affine::applyDir` doesn't normalize, so local `t` == world `t` and the shared
   `tMax` needs no rescaling. CPU shares geometry (N copies = N affines); the GPU expands instances to
   world tris and rebuilds a flat BVH at upload (identical images, flat device memory — a follow-up).
4. Follow-ups: emissive triangles (mesh area lights), tangent-space **normal maps**, and a watertight
   ray–triangle test to kill grazing-edge cracks.

**Why.** Smooth normals are the single biggest visual win — flat-shaded organic/curved meshes and
faceted glass are the obvious "this looks CG" tell. glTF unlocks the bulk of freely-available assets
(most Fab/Sketchfab/Blender exports). Instancing makes "shrink/enlarge/duplicate an asset" the cheap
transform it should be.

**Builds on.** The whole existing mesh path — `Tri` (geometry.h:15), `loadObj` (mesh.h:112),
`intersectTri` (geometry.h:42, CPU) and its GPU mirror (`DTri` / device `intersectTri` in
render_cuda.cu), and `addMesh` in ftsl.h.

**Steps.**
1. ✅ **DONE** — Added `Vec3 n0,n1,n2` to `Tri` (geometry.h) and `DVec3 n0,n1,n2` to `DTri`
   (render_cuda.cu); parse OBJ `vn` in `loadObj` (index via the 3rd face field),
   transform each by `Affine::applyNormal` (inverse-transpose), and fill the three `Tri` normals.
   Both `intersectTri` (CPU + GPU) interpolate `hit.n = normalize(w0*n0+u*n1+v*n2)` and orient it
   against the ray, keeping `hit.ng` geometric. `Tri::finalize()` falls absent normals back to `gn`
   so non-`vn` meshes stay flat-shaded. ✅ **Forward modes now smooth-shade (2026-07-15):** Veach's
   shading-normal **adjoint correction** (`shadingAdjointCorr`, `geometry.h`) is applied to the
   light/particle throughput at every non-specular continuation and camera connection of the forward
   modes — `A/B/C` (`render.h`), `D` (`bdpt.h`), `U` (`vcm.h`) + GPU twins (`render_cuda.cu`) — so
   the forward tracer smooth-shades to match mode R (validated on `scraps/_smooth_on.ftsl` and
   `scraps/_iso_sphere.ftsl`). Modes `M`/`S` needed no gather-side correction (already smooth); the
   VCM vertex-merge needed a scoped `vmGatherCorr` (see `known-issues.md` tech-debt note). ✅ **Crease-angle
   auto-smoothing DONE** (2026-07-15) — `mesh { smooth [<deg>] }` in `loadObj` (position-weld +
   angle-weighted per-corner normals under the dihedral threshold); host-only, so the GPU `DTri`
   picks it up for free. **Shading-normal geometric-hemisphere clamp + shadow-terminator
   softening** — ✅ DONE (2026-07-15): `orientedGeoN()` (`geometry.h`) + the hemisphere gate now
   wired into **every** NEE/connection site: the backward reference (`backward.h`
   `neeLight`/`neeEnv`), the forward tracer's camera connection (`render.h` `connect`/`connectLens`),
   `bdpt.h` (mode D), `vcm.h` (mode U), and the GPU twins (`render_cuda.cu` `connect`/`connectLens`,
   `dConnectBDPT`, `bkNeeLight`) — stopping smoothed normals from leaking light through the geometric
   back face (guarded by `!isTwoSidedMat` so glass transmission isn't killed). The hard cutoff is
   replaced by **Chiang et al. 2019 softening** (`shadowTerminatorG` / `dShadowTerminatorG`), a smooth
   [0,1] ramp that stays leak-free (exactly 0 behind the true geometry) but eliminates the terminator
   facet slivers on low-poly smooth meshes — applied **uniformly to all modes including R** so they
   stay mutually consistent. A `dot(Ng,Ns) >= 1-1e-7` short-circuit keeps flat/analytic scenes
   bit-identical. Modes M/S need nothing (M reuses `neeLight`; SPPM does no NEE). Also fixed a
   pre-existing **GPU mode-R** back-face light leak (its `bkNeeLight` lacked the gate its CPU twin
   had). ✅ **DONE 2026-07-15** (see `known-issues.md`).
2. ✅ **DONE** — glTF loader (`src/gltf.h`) + minimal JSON parser (`src/third_party/json.h`): parses
   nodes/meshes/accessors/bufferViews/buffers (GLB BIN chunk, external `.bin`, base64 data URIs),
   bakes node transforms (matrix or TRS), maps metallic-roughness → spectral BSDFs; `addMesh`
   dispatches `.gltf`/`.glb` by extension. Validated: a metallic sphere + rotated diffuse cube scene
   (both `.gltf` embedded-buffer and `.glb`) renders correctly on CPU (mode R) and GPU (mode B),
   node transforms + materials + smooth normals all correct.
3. Two-level BVH for instancing: keep per-mesh BLAS, add a TLAS over `{blasId, Affine}` instances;
   `mesh_instance { of "name" translate … }` grammar; transform the ray into BLAS space at traversal.
4. Validate: render a smooth sphere-mesh vs the analytic sphere (should match), a glass Stanford
   bunny (smooth refraction, no facets), and an instanced grid (memory stays flat).

**Open questions.** Whether to reuse an existing scene BVH/accel or give meshes their own two-level
structure; shading-normal vs geometric-normal handling for transmission and shadow terminators;
texture-format scope (PNG/EXR/JPG) and sRGB handling; how much glTF material model to map onto this
renderer's spectral materials (metallic-roughness → the existing BSDFs); mesh memory budget on GPU.

---

#### Suggested build order

1. **(4) `.vdb`/NanoVDB** — independent, self-contained, immediately useful, and a good warm-up
   that touches the volume path without the MIS complexity.
2. **(1) Photon map / radiance cache** — the keystone; also delivers the cross-camera flythrough
   win on its own.
3. **(2) PPM/SPPM** — progressive convergence + caustics on top of (1).
4. **(3) VCM/UPS** — glue (1)'s merging to the existing BDPT connections under MIS; the capstone.

**(5) Triangle mesh** is independent of the photon chain and can slot in wherever it's wanted — it's
the enabler for using external/authored assets (Fab, Megascans, Blender), so prioritize it whenever
polygon geometry is needed rather than treating it as part of the (1)→(3) sequence.

GPU note for (1)–(3): prefer a **uniform hash grid** over a kd-tree throughout — it's the
CUDA-friendly structure the shared photon/light-vertex passes all reuse.

---

#### User requests — 2026-07-14

Five requests captured from a planning conversation. Status: **IN PROGRESS** /
**TODO** / **NEEDS DECISION** (blocked on a question) / **DONE**.

#### (6) Isosurface airtightness audit — ray-parity test — DONE 2026-07-14

**Shipped** as `-check-airtight` (`src/airtight.h`, wired in `main.cpp`; chord count via
`-check-airtight-rays`, default 4000). Fires random exterior→exterior chords through
each isosurface's container and counts the boundary crossings the renderer's *own*
marcher (`intersectImplicit`) reports — odd parity ⇒ leak. Also samples the container
boundary for interior (f<0) area (the definitive open-cap signature on `open` surfaces)
and runs a dense reference sampling to flag marcher overshoot even when parity stays
even. Validated: a `capped` box-clipped gyroid and the CSG sphere-clipped showcase ball
report `[OK]`; the same gyroid marked `open` is correctly flagged (≈49% odd-parity
chords, 50% of boundary inside the solid). Documented in README under *Auditing the
marched field directly*. Original request/analysis below.



**Request.** A tool that detects whether an isosurface is air-tight *as the renderer
actually marches it* (the analytic field), not just via a polygonised proxy like
`-check-watertight`. Proposed method: shoot chords across the container bbox/sphere and
flag any chord whose inside/outside **parity** is inconsistent (crosses the zero
level-set an odd number of times between two exterior endpoints, or is inside the solid
at a container face).

**Answers to the questions raised:**
- *Can an isosurface self-intersect?* No. The rendered surface is a level set {f = 0} of
  a continuous scalar field; at every regular point (grad f ≠ 0) it is locally a smooth
  manifold and cannot cross itself. Self-intersection is a *mesh* pathology (two
  triangles passing through each other) — an analytic level set has no triangles to
  cross. (grad f = 0 points can pinch/degenerate, but that's not self-intersection.)
- *Would marching cubes catch everything?* No. MC samples the field on a finite grid, so
  any leak/thin-wall/spike narrower than a cell is missed or mis-resolved — it audits a
  *resampled copy*, not the marched field.
- *Analytic test?* Not for arbitrary `expr` fields — no closed form for closedness of the
  zero set. Monte-Carlo ray parity probes the exact field the renderer marches, so it's
  the right pragmatic tool.

**Leak risks it must catch:** (a) `contained_by` clipping the solid into an open cap
(solid region touches a container face); (b) march overshoot from a wrong
Lipschitz/`max_gradient` bound; (c) features thinner than the marcher step.

**Plan.** New read-only `-check-airtight` audit in C++ (reuses the field evaluator so it
probes the true marched field). For N random exterior→exterior chords across the
container: densely sample f, count zero-crossings, compare crossing parity against the
sign of f at both boundary endpoints; separately sample f on the container faces to
catch the cap-clipping case. Report leak fraction + worst offenders. Non-destructive.

#### (7) Nested / overlapping dielectrics (medium stack) — LEVEL 0 DONE

**Request.** Replace the hardcoded exterior IOR 1.0 so glass-in-water and intersecting
dielectrics are modeled correctly, for **all** modes.

**Status.** Level 0 (priority field) is **implemented and validated across every
integrator**: CPU modes R/A/B/C/D/M/S/U (`backward.h`, `render.h`, `bdpt.h`,
`photonmap_render.h`, `sppm_render.h`, `vcm.h`) and the GPU forward/backward/BDPT/photon
backends (`render_cuda.cu`). Each path now carries a tiny LIFO medium stack
(`medium_stack.h`, device `DMediumStack`); at every dielectric hit the exterior IOR is
taken from the enclosing (highest-priority) medium instead of hardcoded 1.0, and the
lower-priority surface inside an overlap is suppressed (ray passes straight through).
**Safe fallback:** the priority rule only fires when *both* sides of an interface carry an
explicit priority (air/empty stack is always valid at IOR 1.0), so priority-free scenes
render bit-identically to before. Validation: mode-R priority vs no-priority scenes differ
across 33.6% of pixels; GPU matches the CPU reference to mean 1.3/255; modes C/M stay
energy-conserving. The ahead-of-time missing-priority warning (below) is also implemented.

Levels 1/2 (true physical stacking of co-located media / interpenetrating volumes) remain
future opt-in tiers; Level 0 already fixes the common nested/overlap cases "for all modes"
at essentially zero cost.

**Decision (tiered — expose all three as options).** A convenience/speed/ability ladder:
- **Level 0 — priority field (Schmidt & Budge 2002).** Integer `priority` per dielectric;
  where solids overlap the highest priority wins that region, so each boundary hit deduces
  the true from/to IOR from the two sides' priorities — no per-ray state. **Essentially
  free** (a couple of int compares per hit). Covers nested gem-in-water + coatings. This is
  the **default** fix. *Limitation:* can't stack genuinely co-located media (resolves
  overlap by ranking, not physical stacking).
- **Level 1 — per-path medium stack, nested only.** Each ray/photon path carries a tiny
  LIFO of the media it is inside (push on entry, pop on exit). Trivial on CPU; on GPU the
  cost is register/local-mem pressure → **low single-digit %** on scenes that use it.
- **Level 2 — per-path stack with overlap support.** Same stack but allows interpenetrating
  volumes, so each crossing must be resolved against all active media → GPU divergence →
  **~5–15%** on affected scenes only.

Default Level 0 (fixes the common cases "for all modes" at zero cost); scenes opt into
Level 1/2 when they need true nesting/overlap. Only paths touching dielectrics pay anything.

**Missing-priority warning (required).** If a place needs a priority definition and none is
given, warn — both ahead-of-time and at render time:
- *Ahead-of-time (scene analysis, cheap, primary UX):* pairwise-test dielectric bounding
  volumes for overlap; if two overlap and either lacks an explicit `priority`, warn naming
  both materials ("exterior IOR is ambiguous — add `priority N`"). Conservative
  (bounds-overlap ⊇ surface-overlap) so it's a warning, not an error.
- *At render time (definitive safety net):* when a refraction crosses an ambiguous overlap
  (equal/undefined priorities), accumulate a per-material-pair counter and print one summary
  at the end ("N rays hit ambiguous dielectric overlap X↔Y — set priorities").

**Isosurface overlap detection (for the same warning).** Isosurfaces don't have plain box
bounds — they're clipped to a `contained_by` container (box or sphere). Two ways to detect
that two isosurfaces overlap / nest:
- **Bounding-volume comparison (chosen for the warning):** compare the `contained_by`
  boxes/spheres. Cheap, and *conservative in the right direction* — because each field is
  clipped to its container, the surfaces can only overlap where the **containers** overlap,
  so container-overlap never misses a real function-overlap. If one container sits inside
  another, the functions almost certainly overlap somewhere, so warn. May over-warn
  (containers overlap but the zero-sets happen not to), which is acceptable for a warning.
- **Marching cubes (rejected for the warning):** mesh both fields and test mesh
  intersection. More precise on false positives but expensive *and itself resolution-limited*
  (can miss a thin overlap between grid cells) — the wrong trade for a cheap conservative
  warning. Bounding-volume wins here.

#### (8) Mesh/animation formats + OBJ-sequence → video — PARTIALLY DECIDED

**Already shipped (correction):** `.obj` **and** `.gltf`/`.glb` import already work
(roadmap item 5.2, done 2026-07-12) — static-mesh loading with node transforms,
smooth normals, and PBR material mapping. So the new asks are the animation/video
pipeline and the two heavy formats.
- **OBJ-sequence → MP4 driver** — ✅ **DONE 2026-07-15** (`tools/obj_sequence_to_video.py`).
  Self-contained Python: renders a sequence of per-frame OBJ files with ftrace (a template
  scene with a `{obj}` placeholder substituted per frame) and encodes the frames to MP4 with
  ffmpeg — no new C++ deps. Supports directory/glob frame input (natural sort), per-frame
  `--time`/`--spp`/`--noise` budgets, `--resume`, `--start/--end/--step` sub-ranges,
  `--encode-only`/`--no-encode`, `--write-template`, `--dry-run`, and `--crf/--codec/--pix-fmt`
  encode controls. Validated end-to-end on a 5-frame rotating/growing-cube sequence (frames
  differ as expected; H.264 yuv420p MP4 produced; resume + encode-only paths confirmed).
  Documented in README ("Animated geometry (OBJ sequences) → video").
- **FBX — DECIDED: vendor ufbx (MIT).** For a *renderer's import path* the proprietary
  Autodesk FBX SDK offers nothing we'd use: its exclusive strengths are FBX *writing*,
  evaluating **authored constraint rigs** (artist-built IK/aim/parent-constraint control
  networks), and DCC round-tripping — all authoring concerns. An importer consumes the
  **baked** result (geometry, normals/UVs, materials, skinning/blend-shapes, animation
  curves), which **ufbx** (MIT, single-file, zero-dep) reads and samples itself. So vendor
  ufbx into `src/third_party/` like the glTF/JSON headers — no Autodesk EULA, no manual
  install. (Optional future: an SDK-backed build behind a compile flag only if ftrace ever
  needs to *write* FBX or evaluate live rigs. Low priority.)
- **Alembic (.abc)** — heavy SDK (Imath + HDF5/Ogawa). **Still open:** worth the build
  weight, or is an OBJ/glTF/FBX sequence enough for animation? Defer until asked.

**Start order:** OBJ-sequence → MP4 driver first, then ufbx FBX import. Alembic deferred.

#### (9) Camera archetype presets — DONE 2026-07-14

**Shipped.** `resolveCameraPreset()` (`src/ftsl.h`) + `preset <name>` in the camera-block
parser (`readFilmExposure`, applies to `camera`/`camera_path`/`camera_orbit`/`camera_curve`
alike). The preset pre-fills the `CamSpec` film size / focal length / f-stop **before** the
block's own lines, so any dial can still be overridden after `preset <name>`, and the same
preset serves a finite-lens sim (mode A/C) or a correct-FOV pinhole (R/B/U — aperture
collapses to a point). Five archetypes ship (sensor mm / focal mm / f-stop): **cinema**
(Super35 24.6×13.8, 35mm, f/2.1), **pocket** (1″ 13.2×8.8, 8.8mm, f/4), **portable**
(full-frame 36×24, 35mm, f/1.8), **vintage** (35mm film, 50mm, f/3.5), **vintage-slr**
(35mm film, 50mm, f/1.4). Aliases accepted (cine/compact/mirrorless/rangefinder/slr).
Documented in README. Original decision below.

**Request (clarified).** NOT props in the scene. Make **named camera preset objects**
users can reference (like `material { preset gold }`), one per archetype in `cameras/`,
each supplying physically-plausible optics. One preset serves both worlds: a finite-lens
simulation in **mode A/C** and a correct-FOV **pinhole** in the backward modes (R/B/U) —
same preset, aperture just collapses to a point where there's no DOF.

**Mechanism (no new format needed).** The camera grammar already exposes the "knobs":
`film { format|size }` (sensor mm), `lens <mm>` (focal length → fov), `fstop <N>`
(aperture), `focus`, `zoom`, `film { iso shutter exposure }`, `projection`. A preset is
pure shorthand — a `resolveCameraPreset(name, CamSpec&)` (mirroring the existing
`resolveMaterialPreset` / `resolveLensPreset`) that pre-fills those same `CamSpec` fields
from a table, *before* the user's own lines, so any dial can still be overridden after
`preset <name>`.

**Archetypes (specs confirmed from the reference photos in `cameras/`):**
- **cinema** — lens reads "35 T2.1", body "4K" (Blackmagic-style cine): Super35 sensor,
  35mm, ~T2.1 (f/2.1). Shallow, cinematic.
- **pocket** — "RX0818" (Sony RX0-style rugged compact): 1" sensor (13.2×8.8mm), fixed
  ~24mm-equiv wide, ~f/4 → deep DOF.
- **portable** — white mirrorless w/ bright prime: full-frame 36×24, ~35mm, f/1.8.
- **vintage** — purple folding rangefinder (FED/Zorki lineage): 35mm film 36×24, ~50mm,
  f/3.5 collapsible.
- **vintage-slr** — silver/black classic w/ big fast lens: 35mm film 36×24, ~50mm, ~f/1.4.

**Plan.** Add `resolveCameraPreset`, wire `preset <name>` into the camera-block parser,
ship the five archetypes, document in README. Self-contained; doesn't touch the meshes.

#### (10) Re-render golden gyroid hero (`scenes/showcase.ftsl`) — DONE (2026-07-14)

**Request.** Re-render the non-flyby golden gyroid hero, which previously read dark at
the front because the fourth wall was blank (wall + front fill light have since been
added).

**Status.** Confirmed `scenes/showcase.ftsl` already has the closed front wall
(`front (behind camera)`) and front fill light. Re-rendering with the live window to
confirm the gold reads correctly head-on.

---

#### User requests — 2026-10-22

Captured from a planning conversation that began "how do studios animate?" and ended with "we
should start thinking about adding animation to our renderer". Status: **PLANNED** — nothing
built yet.

#### (11) Animation in the renderer: time samples, motion blur, motion vectors, temporal denoising — PLANNED

**What already animates** (so this is not "add animation" from scratch):

- **Camera**: `camera_path` (linear keyframes), `camera_orbit`, `camera_curve` (a Catmull-Rom path
  whose `density` sets speed), with per-channel `<name>_at <t> <value>` tracks for fov, focus,
  f-stop and orientation (FTSL.md). The `_at` tracks are **piecewise-linear**, so speed jumps at
  every key.
- **Moving geometry**: loom emits **one `.ftsl` per frame** — the RenderMan-RIB pattern studios
  used for decades — with transforms, materials and fields driven by its signals;
  `tools/obj_sequence_to_video.py` renders baked OBJ sequences; `-anim`/`-loom` scrub a drive live.
- **Cross-frame reuse for camera-only motion**: mode M/J flybys build one photon map, or share
  one light side, across all of a flyby's frames.
- **Denoising**: `-denoise` (edge-aware à-trous chroma filter, SVGF-style but spatial only) and
  `-oidn` (Intel OIDN 2.5.1 with albedo/normal guides). Both work **one frame at a time**, so
  residual noise flickers in an animation.

**What is missing**, in the order it should be built — each step needs the one before it:

1. **Motion samples in the scene description.** Today nothing in a frame's scene says where an
   object was a moment earlier, and motion blur and motion vectors both need exactly that. Let a
   frame's FTSL carry **N samples across the shutter interval** — at least shutter-open and
   shutter-close — for group transforms, cameras, lights and mesh/curve vertex positions. This
   keeps ftrace's load-time baking and bit-reproducibility: the samples are static data loaded
   with the frame, not simulation state flowing through the renderer, so the creature layer stays
   "emit only" (creature/todo.md P0) and frames stay independently renderable. Loom emits the
   extra sample(s) per frame. Whole-shot time-sampled curves in FTSL (USD-style, one file per
   shot) are a later option, worth it only if per-frame emission becomes a bottleneck.
2. **Real keyframe curves for the `_at` tracks** — and for any new animated channel. Each key: time,
   value, in/out tangents, and an interpolation type: step, linear, auto/spline, clamped (no
   overshoot past neighbouring keys), flat (ease in/out), broken (different in and out slopes).
   Between keys a cubic Bézier in the (time, value) plane, evaluated by solving its time cubic for
   the curve parameter (tangent handles constrained so time stays monotonic). Extrapolation before
   the first and after the last key: constant, linear, cycle, cycle-with-offset, oscillate.
   Rotations need an Euler filter, or quaternion tracks, or they flip at ±180°. Independent of 1,
   and can land in parallel. Grammar goes in FTSL.md when built.
3. **Motion blur.** Each light/camera path gets **one time** in the shutter interval, shared by all
   its vertices and by its camera connection; time becomes one more dimension of the sampler,
   beside wavelength. Geometry moves linearly per primitive between its motion samples, and the
   BVH bounds each primitive's swept box — the standard approach, and the one that fits load-time
   baking. Meshes, curves (fur) and spheres first; isosurfaces and volumes later. Exposure versus
   blur: film `shutter` today is an exposure multiplier, and physically the exposure time *is* the
   blur interval, but blur must be **opt-in** (e.g. a camera `shutter_open`/`shutter_close` as
   fractions of a frame) so every existing scene that sets `shutter` for exposure renders
   bit-identically. **Cross-frame reuse breaks with moving geometry**: the mode M/J shared light
   side is valid only while nothing moves, so the shared route must refuse (or rebuild per frame)
   when a scene carries motion samples, and light paths must carry their time into the maps.
   CPU and GPU together, as every other feature.
4. **Motion vectors and depth** as outputs of the guide pass `-oidn` already traces (albedo,
   normal). Velocity from the shutter samples, scaled to a frame interval, is the standard
   approximation; exact vectors need the neighbouring frames' positions. Every temporal denoiser
   needs them, so this gates step 5.
5. **Temporal denoising.**
   - **OptiX's temporal denoiser** — available now, NVIDIA-only (fine on the 4090): needs the flow
     image and the previous denoised frame; needs only OptiX's headers, the runtime ships with the
     driver.
   - **OIDN 3** — kernel-prediction temporal model with a real-time mode (previous denoised frame,
     backward motion vectors, depth) and a final-quality mode (adds future frames and forward
     motion vectors); scheduled for the second half of 2026 and not released as of 2026-10-22. It
     would drop into the existing `-oidn` path.
   - **Make `-denoise` temporal**: SVGF's own temporal half (reprojecting accumulated history
     through the motion vectors) is the part our spatial-only chroma filter lacks, and it would tame
     the frame-to-frame chroma flicker of single-wavelength samples that RGB-trained denoisers
     treat as detail.
   RenderMan's denoiser (Disney Research's kernel-predicting network, which reads two frames either
   side) is closed and its weights proprietary; the published architecture is reproducible, but
   its training data — terabytes of production frames — is the asset, so it is not a realistic
   target to copy.

**Later, for animated characters** (ties to creature/todo.md P7 and P13): subdivision surfaces with
render-time displacement; **wrinkle maps** — displacement or normal maps faded in by the same
weights that drive blendshapes; and native blendshapes in FTSL, whose weighted sum can be
evaluated exactly at any time in the shutter, making them the easiest deforming motion blur.

**Start order:** 1 and 2 in parallel → 3 → 4 → 5 (OptiX first; OIDN 3 when it ships; temporal
`-denoise` alongside).

##### Decided (2026-11-03): loom as a first-class shot source, native deformers

The user asked for motion blur, an optional temporal ("motion") denoiser offering every strategy,
true animation with loom first class, and mesh deformation by distance falloff, radial basis
functions and an elastic surface. Decisions taken with the user:

- **Loom runs beside ftrace, not inside it.** ftrace renders a whole shot from a loom `.py`
  (`ftrace -shot shot.py -frames A B`), holding one loom process over the `loomlink::Link`
  transport the viewer and `-anim` already use (newline JSON, binary `ftmesh` blobs), and asking
  it for each frame's scene *with its motion keys*. One ftrace process for the shot: one GPU
  context and upload cache, and the frame-to-frame state a temporal denoiser needs. Embedding
  CPython was rejected: it ties ftrace.exe to one Python and NumPy build and lets a Python crash
  take the render down, for gains (latency, zero-copy) that do not matter — loom emits a frame in
  0.4 ms and 2.8 KB (`jumping_jack`, measured). fastpy is not a dependency: there is nothing to
  speed up, and a fastpy-compiled loom would be an executable the same pipe can talk to.
- **Deformers are native to ftrace** (FTSL operators on a mesh, CPU and later GPU), with loom
  animating their handles: they must be evaluated at every motion key on the same base mesh (motion
  blur needs vertex correspondence) and on 100k+-vertex meshes.
- **Elastic comes in both forms.** *Quasi-static* (as-rigid-as-possible: the surface follows its
  handles like rubber, no momentum) is a pure function of the handles at a time, so frames stay
  independent and blur stays exact. *Dynamic* (inertia, jiggle, overshoot) is a simulation stepped
  through time; it is baked once, in frame order, into a cache the frames then read, so a frame
  stays independently renderable once the cache exists.
- **Temporal denoising offers every available strategy**, chosen by flag: OptiX's temporal model
  (now), our own SVGF-style temporal accumulation in front of `-denoise`, and OIDN 3's temporal
  model when it ships (still unreleased 2026-11-03: GitHub's latest is 2.5.1, the one ftrace
  uses). A comparison shot scores each against a converged reference, on error and on
  frame-to-frame flicker.

**The time model.** Times are in *frames*, relative to the frame's own instant (0). A scene's
moving objects carry **motion keys** spread evenly over the scene's `motion_interval a b`
(Arnold's convention: each object chooses its own key count, at least 2), and geometry moves
linearly between adjacent keys. A camera's opt-in `shutter_open` / `shutter_close` (default: no
blur; `film { shutter }` stays an exposure multiplier, so every existing scene renders
bit-identically) sets the times paths are drawn from. Each path — camera path, light path, BDPT
subpath pair — draws **one time**, from its own salted stream so a scene without motion draws
nothing and is unchanged, and every vertex and connection of the path is evaluated at it.

**FTSL** (grammar to FTSL.md when built): a `motion { key { … } key { … } }` block on a `group`,
a `mesh_instance` or a `camera`, each `key` holding what that block's keys vary — a transform for a
group or an instance, a pose for a camera — and on a `mesh`, keys naming same-topology vertex
sources (`file`, or a loom `blob`). Baked group children (triangles, spheres, curves, lights) turn
into per-vertex motion; an instance keeps one BLAS and interpolates its transform per ray.

**Build order:** (A) motion keys in the scene core, swept bounds in the BVH, CPU closest-hit /
occlusion at a path's time, the camera shutter, and the loom shot protocol emitting keys; (B)
motion blur through every estimator, CPU then GPU, with the routes that share light-side data
across paths of different times (photon maps, beams, VCM merges, shared multi-camera passes)
either carrying time or refusing; (C) motion vectors and depth in the guide pass; (D) the
temporal denoisers and their comparison; (E) the deformers: falloff, RBF, quasi-static elastic,
dynamic elastic with its cache.

**Stage A, scene core (0.404.0, done):** `scene { motion_interval a b }`, a group's
`motion { key { … } … }`, a camera's `shutter_open` / `shutter_close`, and blur in mode R and W on
the CPU (design.md → *Motion keys and the shutter*; `tools/check_motion.py`). Two departures from
the plan above, both for the better: a group's keys are **one shared transform set** per group
rather than per-vertex copies (memory per group, not per vertex × key), and the authored keys are
interpolated as translate/rotate/scale/shear and resampled every 5° of turn, so a rotation arcs.
Per-vertex motion remains the route for deforming meshes (stage E, and mesh keys). **Loom emits
keys (done):** `Motion` / `Scene.emit(motion=)` / `render_range(motion=)` sample every moving
transform and sphere at the keys around each frame (rotations unwrapped), and `Camera(shutter=)`
writes the shutter. **`ftrace -shot` (0.405.0, done):** it hands a loom file's timeline to
`python -m loom.shot`, which renders each frame with the same binary (resumable, stoppable with
`ftrace -stop`). Each frame is its own process, about 0.6 s of start-up measured; rendering a
shot in one process (extending `-serve` with a per-frame output and resume, keeping the GPU
context, the asset cache and one live window) is open — the temporal denoiser of stage D can
work either way, from each frame's saved guides.

**Stage B, in progress.** *Modes D, A, B and C (0.407.0, done):* each BDPT sample and each forward
photon draws one time, the analytic specular connections follow their sphere or plane, shared
multi-camera flights group cameras by shutter, and the exposure meter blurs as the render does.
*Modes M, S, U and J (0.414.0, done):* they share photons, beams or merges across paths, so
each of their passes (S, U) or epochs (M, J) takes one time spread over the shutter
(`g_passMotionU`, `passTime`). M and J take an epoch a 64th of a fixed -spp (or a sample,
under 64), or a few samples under a clock. A camera moving over a still
scene keeps M's and S's maps timeless and poses each gather sample. *Mode P (0.415.0,
done):* each backward sample is split by its own first hit at its own time, and no pixel is
classified. Only V renders the instant now, and the GPU. *Camera motion (0.408.0, done):* a camera's
`motion { key { eye look_at up fov_y } }`, and every frame of a camera path with a shutter
keyed from a Catmull-Rom through the path's frames; loom writes a moving `Camera`'s keys. *The camera's lens (0.424.0, done):* a zoom at a fixed f-number keeps its f-number across the shutter, and keys rack the focus, f-number and aperture.
*Moving isosurfaces, curves and mesh instances (0.409.0, done):* the ray carried back to the
instant, the hit carried out. *Moving lights and emissive meshes (0.410.0, done):* rigid only,
sampled at the instant and carried out, with a timed light tree. *The GPU, modes R and W
(0.418.0, done):* every primitive kind moving (rigid keys, deformers, riding groups), the camera
and the lights too, each path at its own time; agrees with the CPU block for block. *Mode D on the
GPU (0.419.0, done):* each sample's subpaths at one time, a moving light's subpath carried out,
the sun's disc widened to the swept bounds and its walk started at the scene's haze; the device's
haze now ends at the instant's sphere, as the host's does. *Modes A, B and C on the GPU (0.420.0,
done):* each photon and its splats at one time, a moving camera posed per splat, moving mirrors
and glass met where they are (a mixed mirror plane by its parts), the blurred sky drawn on the
host meanwhile. *Modes S, U and J on the GPU (0.421.0, done):* each pass (S, U) or epoch (J) at
one time, carried to the device in the scene (`DMotion::passU`), the camera posed there; a still
scene's moving camera in S posed per pixel. *Mode M on the GPU (0.422.0, done):* a moving scene's
lone camera in the device refresh loop's timed epochs; a camera moving over a still scene gathers
the one map, each sample posed. *Mode P on the GPU (0.423.0, done):* the backward layer files each
sample by its own first event into two films, the forward layer makes no splat the camera side
draws. *Aimed area lights (0.425.0, done):* an aimed panel moves, its face and lean turning with
it in every estimator. *Lights that scale (0.426.0, done):* under a similarity every light, under
any affine a flat panel or an emissive mesh, its area carried in every density. *Deforming glowing
meshes (0.427.0, done):* each light sample taken on its triangle as the keys have it at the path's
time, the triangle's area then in every density, on both devices. *Stretched balls and tubes
(0.428.0, done):* a sphere or tube light an uneven scale or its keys stretch is an emissive mesh.
*Several mode-M cameras of a moving scene on the GPU (0.429.0, done):* each gathers alone, its
maps redrawn at times of its own shutter. *A blurred shared forward flight on the GPU (0.430.0,
done):* every camera posed at each photon's time, each one's sky drawn on the host meanwhile.
Open: an uneven stretch of a spot, beam or aimed light.

**Stage C, motion vectors and depth (0.411.0, done):** `-write-aovs` writes the guide pass's
albedo and normal and, from one ray through each pixel's centre at the frame's instant, depth,
world position, the point's position a frame earlier, and its motion vectors a frame back and
forward (each point carried by its own keys, seen by the camera a frame away: a path's
neighbouring frame or a keyed camera's keys carried out). `tools/check_aovs.py`.

**Stage D, temporal denoisers (0.412.0, done):** `-denoise-shot svgf|optix|oidn|none` over a shot
rendered with `-hdr -write-aovs`. The methods are an SVGF-style accumulator (`temporal.h`),
OptiX's TEMPORAL_AOV model (built in when the OptiX headers are in `external/optix-dev`), and OIDN
frame by frame. `tools/temporal_compare.py` is the comparison shot (error and flicker against a
converged reference): on its 24 frames at 8 spp, OIDN 0.0031 / 0.039, OptiX 0.0055 / 0.039, SVGF
0.0082 / 0.032, the noisy shot 0.086 / 0.270. SVGF needed two things the paper does not have: a
history clamp, so a still floor kept no ghost of the light it had before a rolling ball's contact
shadow reached it, and three à-trous passes where real time takes five. Without them it scored
0.0206. OIDN 3's temporal model is still unreleased (2.5.1 is the latest, checked 2026-11-03); it
joins as a method when it ships.

**Stage E, deformers (0.413.0, done):** a mesh's `deform falloff | rbf | elastic { handle { … } }`
blocks (FTSL.md §8.4.1; `deform.h`, `ftsl.h applyDeformers`), evaluated at every motion key on the
same rest mesh, so each triangle carries its corners at each key (`Tri::vkeys`,
`Scene::vertexKeys`) and the shutter blurs the deformation exactly. The guide pass and
`-export-tris` carry it too. The rbf's affine part spans the handles' own principal axes, so
handles on a flat sheet are well posed. The dynamic elastic (ARAP with inertia, `elastic_cache.h`)
is baked through a shot by `-bake-elastic`, frame by frame into a cache each frame reads. A
resumed bake writes byte for byte what one bake writes. loom's `DeformedMesh` / `Falloff` / `Rbf`
/ `Elastic(dynamic=Dynamics(…))` animate the handles, and its shot runner bakes before it
renders. `tools/check_deform.py`. Since 0.417.0 handles are in the mesh's own coordinates, and a
deforming mesh rides any group, a moving one too. Since 0.418.0 the GPU renders them, and since
0.427.0 a glowing one lights the scene from its shape at each time.

### 10.2 `ROADMAP_heroroom.md` (the hero-room showcase build, 2026-07)

**Hero Room / Showcase scene — build roadmap**

The showcase **still** *and* **flyby** scene (`scenes/gallery.ftsl` → settled →
`scenes/gallery_settled.ftsl`). Check items off (`[x]`) as they land. Source of truth
for requirements: `heroroom.txt`.

#### Asset audit (done first, per "tell me if you can't find any element")
- [x] `klein_staged.obj` — exists (`scraps/klein_staged.obj`).
- [x] Brass CSG cluster / algebraic heart / brass dumbbell-ring — inline defs exist in the old `gallery.ftsl`; reused.
- [x] Golden gyroid — the existing k=10 lattice def; reused.
- [x] Glass sphere — native sphere.
- [x] Mirror material — `preset chrome` (Cr).
- [x] Iridescent materials — `morpho`, `oil-slick`, `beetle`, `nacre`, `soap-bubble`, `anodized-ti`.
- [x] Arc-lamp spectrum — **no literal xenon CSV**; project's own conclusion (`data/README.md`)
      is that `blackbody 6000` (`preset:bb6000`) is a faithful visible-range xenon short-arc
      model (verified vs Osram XBO / Ushio UXL). Using `spd blackbody 6000`.
- [x] **MISSING: `gyref_gyroid_adaptive` mesh** — does not exist anywhere (only stale
      rendered PNGs in `png/gyref/`). Substituting a **native isosurface gyroid** (cleaner
      refraction than a mesh) in clear high-IOR `diamond` for real coloured caustics.
- [x] `Xenon_short_arc_1.jpg` — present, reference only (user may Meshy a 3D bulb later).

#### Room
- [x] Rebuild **wider than long** (10 m wide x 7 m deep x 3.4 m tall).
- [x] Keep every object in a **central x band** (x≈3.5–6.2) so the pinhole lens doesn't
      elongate anything near the side walls.
- [x] Closed box: floor / ceiling / back(teal) + two coloured side walls (terracotta/sage)
      + front wall behind camera.

#### Lighting
- [x] **One** small bulb only — no area light. A single **sphere light** r=0.05 in a socket.
- [x] Give it the **xenon-arc spectrum** (`spd blackbody 6000`).

#### Objects (each on a museum stand; all pybullet-settled EXCEPT the cloud)
- [x] Gold gyroid — the existing one; **close-up, plain view**, front-centre (NOT settled: threaded).
- [x] Clear high-IOR gyroid (gyref substitute, `diamond`) — throws **coloured caustics** (NOT settled: lattice).
- [x] Glass sphere — the fly-through orb (NOT settled: analytic rest).
- [x] Klein bottle (`klein_staged.obj`) — **clear glass** (settled).
- [x] Algebraic heart — **tilted**, iridescent (`morpho`) (settled).
- [x] Brass CSG cluster (settled).
- [x] Brass dumbbell-ring (settled).
- [x] At least one **mirrored** object (chrome ring, `preset chrome`).
- [x] A **second iridescent** object — `oil-slick` thin-film (different model/colour than the morpho heart).
- [x] **Museum stands**: 9 isosurface stands, each with varied part dimensions AND material/colour
      (marble/granite/walnut/slate/sandstone/basalt/travertine/socketmat).

#### Cloud
- [x] Isosurface-fog cloud (3-lobe noise medium), hanging near the ceiling in the
      **back-left** of the room.

#### Flyby (30 fps, smooth, self-closing)
- [x] Camera path is a **closed loop** (centripetal Catmull-Rom, `closed`); the closure joint
      is as smooth as the rest (approach point moved outside the clip sphere).
- [x] Path **threads the gold gyroid** channel — validated by dense spline sampling (0 strut
      hits, worst |g|=0.550 > 0.45) and raster fly-through frames.
- [x] Path **passes through the glass sphere** (control point 6.20 1.40 3.50, dead-centre).
- [x] Enough frames for **30 fps, a few seconds** (144 frames, smooth tangent-look motion).
- [~] Use **photon mapping / stored map** — GPU shared photon-map path (build once, gather all
      144 frames), `-savemap gallery/hero_map.ftpmap`. (Render in progress.)

#### Verification
- [ ] Still: raster + a real photon-mapped render frame — confirm all pieces read.
- [ ] Flyby: render frames + assemble; confirm the gyroid thread + glass pass + seamless loop.

### 10.3 `ROADMAP_records.md` (parametric records, design and build plan, 2026-07)

**Parametric records — design & build plan**

A new FTSL data structure: a **named record over a scalar domain** whose channels
are named after real material slots, sampled by a per-hit driver scalar, with
nearest / linear / smooth interpolation, and composed into materials via ordered
last-write-wins `from` imports plus dot-style overrides.

Status: **design locked (2026-07-18), not yet implemented.** This file is the
authoritative spec until the feature lands; fold any change here first, then build.

---

#### 1. Motivation

Materials today are static: one `material "steel" { … }` fixes every slot. To vary
a slot across a surface you reach for a `pattern` (a scalar field) bound to a single
property, or a `type mix` blend of two whole materials. There is no way to say
"as this scalar sweeps 0→1, walk this material through a *curated sequence* of slot
values" — e.g. a mirror whose tint and roughness ramp along a hand-picked palette.

A **parametric record** is that curve bank: a bundle of per-channel LUTs over a
shared 1-D domain. A driver scalar (any per-hit expression) indexes all channels at
once; each channel's sampled value fills the like-named material slot. It doubles as
the "1-D colormap / lookup table" idea (channels can be spectra) and as a general
named array whose dimensions are addressable by name.

Key philosophy the user set:
- **Name by destination.** Channels are named after the real slot they'll fill
  (`reflect`, `roughness`, `ior`, …). No alias table — the user names things after
  the actual keywords.
- **Everything lenient.** A channel name that matches no slot is not an error — it's
  just not auto-bound (still addressable by dot). A slot with no matching channel is
  left at default. Extra data is ignored, missing data is ignored.
- **Driver is a pure expression.** No `pattern:`/`texture:`/`vdb:` prefixes and no
  bare pattern-name references in the driver. The driver is an ordinary pattern-VM
  expression over intrinsics `x y z nx ny nz r u v f` plus functions (incl.
  `noise(x,y,z)`, POV funcs). If you want noise you write `noise(4*x,4*y,4*z)`
  explicitly — the coords are visible, never hidden.

---

#### 2. Locked syntax

##### 2.1 Declaration (top-level, same scope as `material` / `spectrum`)

```
funny_mirror = range 0-1 [
    reflect    spectrum:steel  spectrum:gold  spectrum:copper
    roughness  0.0  p:0.7 0.4  1.0
    mirror     spectrum:silver spectrum:chrome        # a non-slot channel: legal, just not auto-bound
    interp     smooth
]
```

- **Header:** `NAME = range LO-HI [ … ]`. `NAME` is a new top-level identifier;
  `range LO-HI` is the driver domain `[LO,HI]`. (Grammar note: reuse the existing
  `NAME = …` top-level statement path — the same one `spectrum NAME = …` uses — with
  a `range` keyword after `=` selecting the record form, and `[ … ]` as the body.)
- **Channels:** one per line, `channelname stop stop stop …`. Channel names are
  arbitrary identifiers; auto-binding later is by exact match to a real slot keyword.
- **Stops:** constants **or** expressions (v1) **or** `spectrum:<ref>` colours.
  - Uniform spacing across `[LO,HI]` is assumed.
  - A `p:<pos>` prefix pins the following stop to domain position `<pos>`.
  - Unspecified stops redistribute evenly: the first/last anchor to `LO`/`HI`, and
    each interior run of unpinned stops spreads evenly between its pinned neighbours.
  - Colours (`spectrum:` refs / rgb) interpolate in **linear RGB**, then
    Jakob–Hanika upsample the interpolated RGB back to a reflectance spectrum.
- **`interp nearest|linear|smooth`** (per record; default `linear`).
  `smooth` = monotone cubic Hermite (Fritsch–Carlson) — no overshoot.

##### 2.2 Direct use (inline, in a geometry block's material field)

Extend the geometry `material <name>` field to also accept `<record>(<driver>)`:

```
sphere { center 0 0 0  radius 1  material funny_mirror(u) }
sphere { center 2 0 0  radius 1  material funny_mirror(noise(4*x,4*y,4*z)) }
```

The driver is a **pure pattern expression** (intrinsics + functions). Every channel
whose name matches a real slot fills that slot at the driven scalar; non-matching
channels and unfilled slots are ignored.

##### 2.3 Named instance + overrides (a real `material "name" { … }` block)

Overrides live in a normal material block, as an **ordered statement list**:

```
material "m" {
    from funny_mirror(u)              # bulk import: fill every slot matching a channel, driver = u
    from other_rec(r)                 # a second import; on conflict the LATER from wins
    reflect   = transmit              # single slot <- another of THIS material's channels
    roughness = sin(v*3.14159)        # single slot <- an expression
    reflect   = funny_mirror.mirror   # single slot <- a named channel of any record (incl. non-slot names)
}
sphere { center 0 0 0  radius 1  material m }
```

**Semantics — ordered, last-write-wins:**
- The block is a list of statements evaluated top→bottom.
- `from R(driver)` bulk-assigns every slot whose name matches one of `R`'s channels,
  sampled with that `from`'s own driver. Multiple `from`s are allowed; a later `from`
  re-assigning a slot overrides an earlier one.
- `slot = <expr | channelref>` assigns one slot; overrides any preceding `from` or
  assignment to that slot.
- **Last write to a slot wins**, regardless of whether the writer was a `from` or an
  explicit assignment. Each `from` may carry a different driver, so different channel
  groups can be driven by different scalars.
- Right-hand side forms: an expression; a bare slot/channel name = "this material's
  <name> channel"; `RECORD.channel` = a named channel of any record; `RECORD.channel[i]`
  or `self.channel[i]` = the i-th stop selector.

---

#### 3. Data model (C++)

A record compiles to a POD-friendly bank of per-channel LUTs, GPU-portable like
`pattern`/`ProcTexture`.

**General model (the spec).** A record is a driver domain `[LO,HI]` crossed with a
list of named **channels**; each channel outputs a value of arbitrary **arity**
`D≥1`, so a single record freely mixes per-row output dimensionality — an arity-1
roughness curve and an arity-3 rgb curve live side by side, each named, each
interpolated along the shared driver. A stop is therefore a `D`-tuple of component
programs, and interpolation (Nearest/Linear/Smooth) runs **per-component**. The
current `scalar` and `spectrum`/`rgb` channels are just the `D==1` and `D==3`
instances of this one thing; a `spectrum`/`rgb` channel is the `D==3` case tagged
for **colour-space** interpolation (linear-RGB lerp + Jakob–Hanika upsample) instead
of raw per-component lerp.

```
enum class RecInterp { Nearest, Linear, Smooth };
enum class RecSpace  { Linear, Colour };  // per-component lerp vs colour-correct(3)

struct RecStop {
    double pos;                            // domain position in [LO,HI] after redistribution
    // D component programs (constant or expression), one per output dimension;
    // each is evaluated per-hit, then components interpolate independently.
    std::vector<std::vector<PatNode>> comp;
    // colour fast-path: a stop authored `spectrum:<name>` / `rgb r g b` caches its
    // scene spectrum-table index (or an upsampled rgb); -1 = plain component stop.
    int    spectrum = -1;
};
struct RecChannel {
    std::string name;                      // arbitrary; matched to a slot keyword at bind time
    int         arity;                     // D: output dimensionality (1 scalar, 3 rgb/spectrum, …)
    RecSpace    space;                     // Linear (raw lerp) or Colour (D==3 colour-correct)
    std::vector<RecStop> stops;            // sorted by pos
    // precomputed monotone-cubic tangents (Fritsch–Carlson) when interp==Smooth,
    // one tangent series per component.
    std::vector<std::vector<double>> mTangent;
};
struct Record {
    std::string name;
    double lo = 0.0, hi = 1.0;
    RecInterp interp = RecInterp::Linear;
    std::vector<RecChannel> channels;
};
```

**What ftrace materializes today.** ftrace implements exactly two arities — the
scalar channel (`arity==1`, `space==Linear`) and the colour channel
(`arity==3`, `space==Colour`) — which is why the shipped C++ carries the narrower
`enum ChanKind { Scalar, Spectrum }` with a single `expr` / `int spectrum` per stop.
That is the concrete v1 realisation of the general model above, not a different
model: `Scalar` ≡ `(arity 1, Linear)`, `Spectrum` ≡ `(arity 3, Colour)`. Other
arities (a 2-vector, a 4-tuple) are valid in the spec and are where **loom** — the
authoring superset — carries the fully-general form (loom channels already hold
scalar-or-vector-of-any-dim values; see §J3 in `TODO.md`). If a real ftrace need for
a non-{1,3} arity appears, widen `ChanKind` toward the general `struct` above.

- Stored in `Scene` alongside `patterns` (a `std::vector<Record>` + name→index map).
- A **channel sample** at driver value `d`: clamp `d` to `[lo,hi]`, locate the stop
  interval, then Nearest/Linear/Smooth-interpolate **per component**. Component
  programs evaluate against the per-hit `PatCtx` first, then interpolate. A
  `Colour`-space (rgb/spectrum) channel interpolates in linear RGB then Jakob–Hanika
  upsamples the result.
- A **material driven by a record** carries: the record index, the compiled driver
  program (`std::vector<PatNode>`), and a slot→channel binding table (built by
  name-match, overridable). At shade time each bound slot = channel-sample(driver).

##### 3.0 The type lattice (values · channels · records) — *target, not v1*

The whole authoring model reduces to **three value kinds and two containers**, with
one-way promotions between adjacent levels. This is the canonical vocabulary the rest
of §3 uses; the C++ `Record`/`RecChannel`/`RecStop` above are its concrete v1 slice.

**Values** (a value has no driver — it's a fixed quantity):

- **`number`** — a scalar. Its own type, *not* a degenerate spectrum: most quantities
  (roughness, IOR magnitude, blend weights, exponents, the `.5`/`a` in `.5*a`) are
  inherently scalar and would be meaningless as a colour.
- **`vector`** — a fixed-arity tuple of numbers (`1 1 1` = a position/scale/normal).
  Just numbers; **no** colour meaning on its own.
- **`spectrum`** — a colour: a curve over **wavelength λ**. `rgb .5 .5 .6`,
  `blackbody 6500`, `preset:D65`, `file:steel.csv` are all just ways of *writing one*.
  A spectrum has **no driver** — it is a value, not a mapping. (`rgb .5 .5 .6` is
  already "an array over λ"; that internal λ-axis is orthogonal to any driver axis and
  is never flattened into it.)

**Containers:**

- **`channel`** — a mapping **from a driver input to any type in the system**: a value
  (number/vector/spectrum), *or another channel*, *or a record*. A channel→channel
  (`u → (v → spectrum)`) is exactly a **multi-input** function by currying, so
  "several named inputs" (§3.2) is not a separate feature — it falls out of a channel
  containing a channel. The only fixed part is "it maps *from* a driver"; the result
  is unrestricted. (This is the same "channel" as `RecChannel` above — a record column
  *is* a driver→value mapping; the name is deliberately shared.)
- **`record`** — a bundle of **co-driven** channels: one declared `range`/driver
  sweeps every channel at once. The shared driver is the point of bundling (one `u`
  walks colour, roughness and displacement together), so a record is not "any channels
  in a bag" but "channels over a common input."

**Promotions are one-way, adjacent-level, and are what make the simple form typecheck
in the richer slot:**

- `number` → `spectrum`: a scalar in a colour slot lifts to a flat grey SPD, so
  `reflect = .5` is legal. The reverse never holds — a `spectrum` is **not** a
  `number` and can't fill a roughness slot. (A `vector` lifts to a `spectrum` only via
  an explicit colour keyword: `rgb 1 1 1` / `hsv …` — bare `1 1 1` stays a vector.)
- any value → **constant `channel`**: a value in a channel slot lifts to the
  zero-variation channel that ignores its driver (the §3.2 "bare constant is the
  degenerate curve").
- a single `channel` → **one-channel `record`**.

So every simpler thing is the degenerate/constant member of the next container up,
which is precisely why you can write the plain form and have it validate where the
richer one was expected.

**Slot-type vs value-expression are distinct.** A material property has two separable
parts: the **slot** (named by the leading type/slot keyword — `reflect`, `spectrum`,
`roughness`) declares *what type must come out*; the **value** is an **expression over
named inputs** that produces it. The value is *always* an expression — a constant
(`rgb …`), an open array (`[…]`), an applied channel (`[…](u)`), or a formula
(`a*.5`) are all one tier, never distinct "kinds" of property. Consequences:

- A bare array `[…]` is **driver-*open*, not implicitly-`u`**: its driver is unbound,
  filled by the slot's default input or by the consumer (§3.2). Sealing it as
  `[…](u)` is a *different* object (a function of `u`); leaving it bare hands the
  driver to the consumer. There is no hidden default driver.
- Because the value is just an expression over named inputs, both `spectrum = u*.5`
  and `spectrum = a*.5` are legal and mean different, sensible things (half the
  surface-`u` coord vs half the albedo). Allowing one *does* imply allowing the other
  — and that's the intended §3.2 "nothing is closed," not a problem to forbid.
- The value never needs to self-describe its destination: the **LHS slot keyword**
  names the output (`reflect = […]` vs `color = […]`). A standalone array is therefore
  **polymorphic data** — a bare list of stops — that the *assignment* pins to a slot,
  so the same array is reusable across colour/scalar/displacement slots.

##### 3.1 Generalized stop grammar (arbitrary-arity, flexible delimiters) — *target, not v1*

Once a channel outputs an arbitrary-arity `D`-tuple (§3), each **stop** is itself a
`D`-tuple of components, and the channel is a *list* of stops — a small nested-array
structure. The general grammar descends that hierarchy (channel → stops → components)
with three delimiters that form a **precedence ladder**, not a free-order set:

> **whitespace binds like `×` (tightest), comma binds like `+` (looser), brackets
> `[ ]` are parentheses (explicit override).**

So `1 1 1, 2 2 2` parses exactly like `(1·1·1) + (2·2·2)` → two groups of three. At
every level, the *weakest separator present* defines that level's split, and the next
level down uses the next-weakest; brackets force an explicit level anywhere. This makes
**structure fully recoverable from the delimiters alone** — the channel's declared arity
is used only to *validate* the parsed shape (and to allow the bare-scalar `D=1` case
with no delimiters). All of these equivalences fall straight out of the ladder:

```
1 1 1                 ≡  [1 1 1]                         # 3-vector; bracketing one level is idempotent
1 1 1, 2 2 2, 3 3 3   ≡  [1 1 1] [2 2 2] [3 3 3]         # 3 stops of 3 components each
tint  [rgb 0 0 0, 0 1 0, 1 1 1]                          # tagged rgb channel, 3 stops
tint  rgb [0 0 0] [0 1 0] [1 1 1]                        # same, explicit per-stop brackets
```

The three ladder delimiters are exactly **`[ ]`, comma, and whitespace** — *parens `( )`
are not a grouping delimiter here*; they are reserved for expression grouping and the
function-application / rebinding surface of §3.2 (`prop(2)`, `gold.color(u=x)`,
`sin(v)`).

The subtlety that keeps it consistent: **whitespace separates *siblings* at the current
level** — when the siblings are scalars you get a vector; when they are already-bracketed
groups, whitespace concatenates them as a list of groups. Comma is just a *weaker*
sibling separator that opens a new outer level. An optional leading tag
(`rgb`/`spectrum`/…) fixes the channel's colour space and arity for validation; without
a tag the arity is whatever the delimiters produced.

**Position pins stay orthogonal to the ladder.** A stop may carry a leading
`POS:` prefix (`.2:0 0 0` = the group `0 0 0` pinned at driver position 0.2). `POS:` is
recognised as a prefix on a comma-group *before* the `+`/`×` split, so the colon never
competes with whitespace/comma/bracket.

**An additive superset, not a breaking change — and not yet in ftrace.** The generalized
ladder grammar is a *strict backward-compatible superset* of the current whitespace form:
a channel line is dispatched on whether it contains a top-level comma, so every existing
comma-free line keeps its exact current meaning (`reflect spectrum:steel spectrum:gold
spectrum:copper` = three colour stops, `rough 0 0 0` = three scalar stops), and only a
line that *introduces* a top-level comma opts into ladder parsing (`tint 0 0 0, 1 1 1` =
two arity-3 vector stops; a lone vector stop takes a trailing comma, `tint 0 0 0,`). No
existing record reparses differently. ftrace's *own* tokenizer (`src/ftsl.h`) still does
*not* treat `,` as a delimiter (a comma accretes into the preceding bareword) and makes
**every whitespace-word its own stop**, so today an rgb curve inside a record is written
as `reflect spectrum:steel spectrum:gold spectrum:copper` (one `:`-ref per stop), **never**
as inline `rgb r g b` triples. Teaching ftrace the superset requires only (a) a
comma-aware tokenizer pass and (b) the per-line comma dispatch above — purely additive.
Until then it lives in **loom** (the authoring superset, §J3b in `TODO.md`), which
parses/emits the unified grammar (`loom/record.py` — one `parse`/`emit` pair, comma
dispatch). Inline-colour channels are authored with a leading `rgb`/`hsv`/`hsl` **tag**
(`reflect  rgb 0.55 0.57 0.60, 0.90 0.75 0.30`), and `Record.lower_colours()` /
`lower_ftsl()` **lower** them down to the `spectrum:`-ref form ftrace understands —
synthesising one deduped `spectrum "<name>" = rgb r g b` decl per unique colour
(`hsv`/`hsl` converted to rgb) and rewriting the channel to `spectrum:<name>` refs.

##### 3.2 Binding, access, and override — *target, not v1*

A material property is an **expression over named inputs**, and access is *always
continuous* — there is no separate discrete stop-selector operator. (An array
`[0 0 0, 1 1 1]`, a pinned array `[0 0 0, .5:1 1 1]`, a formula `a*.5`, and a bare
constant `.5` are all just expressions that resolve to a value over the driver domain; a
constant "index" is simply a constant argument, `color(2)`, so the shipped discrete
`R.chan[i]` form is subsumed.)

A **bare constant is the degenerate curve** — a zero-variation function over the whole
domain: `reflect "reflect" = .5` ≡ `[.5]` ≡ `[.5 .5]`, so `gold.reflect(u)` is legal and
returns `.5` for every `u` (it simply ignores its driver). The consequence: **sampling
never fails on type grounds** — a consumer may always write `gold.prop(x)` without knowing
whether the author wrote a constant, an array, or a formula. "Constant vs array vs
function" is purely an *authoring* convenience, never a *usage* wall.

An **input** is one of:

- **system-provided, with a default at the shading point** — `a` (albedo), `u`/`v`
  (surface coords), the per-hit intrinsics, etc.; or
- **unbound** — no default; the consumer must supply it at access time.

**Nothing is ever closed.** Any named input can be rebound where the property is used —
`gold.reflectance(a=x)` rebinds a *system* input exactly the way `gold.color(u=x)`
rebinds an author-named one. The only difference between the property forms is **whether
the driver is bound to a defaultable input or left for the consumer**:

```
spectrum "color"   = [0 0 0, 1 1 1]      # driver UNBOUND. `gold.color` alone is underdetermined;
                                          #   consumer must drive it: gold.color(x)
spectrum "color"   = [0 0 0, 1 1 1](u)   # bound to u (defaults from geometry).
                                          #   gold.color works; gold.color(u=x) rebinds
reflect "reflect"  = .5*a                 # bound to a (defaults from albedo).
                                          #   gold.reflect works; gold.reflect(a=x) rebinds
```

The last two are the **same mechanism** — a different bound input and an array-vs-formula
body. Access is uniform:

- `gold.prop` — evaluate with every referenced input at its default *(valid only if all
  referenced inputs have defaults; a property with an unbound driver requires an
  argument)*.
- `gold.prop(x)` — bind the property's driver positionally.
- `gold.prop(name=x)` — rebind a specific named input.

**Purity note.** Writing `(u)` seals the array *inside* a function of `u`: the array is a
black box reachable only through the input, so `[…](u)` is genuinely a different object
from the bare `[…]`, not "data with a default binding." To let the consumer reach the
array you omit `(u)` (they drive it with `gold.color(x)`); to give a default *and* still
allow indexing you include `(u)` and they reach it via `gold.color(u=x)`.

**Naming is optional.** The **leading type/slot keyword identifies the property**; the
quoted name is only an external dot-handle. Write `spectrum "color" = …` to get
`gold.color` access, or just `spectrum = …` anonymously (still bound to its slot by the
keyword). You name a property only when you want to refer to it; omitting the name never
affects input binding (below), since input variables and property dot-handles are
different namespaces.

*(This whole section is the loom/J3b authoring superset. Shipped ftrace exposes the two
constant accessors `R.chan[i]` / `R(const)` from Stage 5a and drives records by the fixed
per-hit/`t` scope model; the uniform named-input rebinding surface above is the
generalized target, not v1.)*

##### 3.3 Materials as parameterized bundles — *target, not v1*

A **material is a bundle of slot→expression bindings**, and it is itself a function: its
**free-input set is the union of its properties' free inputs**. Given

```
material "gold" = [ spectrum "color"    = [0 0 0, 1 1 1](u),
                    reflect  "reflect"  = .5*a ]
```

`gold` exposes the inputs `{u, a}`. **Applying** the material binds those inputs across
the whole bundle at once, at the use site:

```
material = gold(u=v, a=1)      # bind u<-v, a<-1
material = gold(u=v a=1)       # identical — the argument list uses the same ladder (comma == space)
material = gold(u=v)           # partial: a stays at its system default (albedo)
```

This is §3.2's per-property rebinding (`gold.color(u=x)`) lifted to **bundle granularity**
— several inputs bound in one call. Each `name=expr` RHS is evaluated in the *consumer's*
scope (so `u=v` feeds the consumer's surface coord `v` into gold's `u`), under the same
scope-check shipped in Stage 5a. Unbound inputs fall back to their system defaults;
inputs with no default and no binding are an error at the use site.

**Positional application** follows the per-property rule but guards the multi-input case:
`gold(v)` is allowed **only when the material has exactly one free input** (matching the
shipped `material NAME(driver)` inline form); a material with several free inputs
**requires named arguments** (`gold(u=v, a=1)`), since positional order is fragile. The
argument — positional or the RHS of a `name=…` binding — is an **arbitrary expression**
in the consumer's scope, not just a bare variable: `gold(v*2)` ≡ `gold(u=v*2)` binds the
sole free input to `v*2`, exactly as a per-property `gold.prop(v*2)` (§3.2) would.

*(Loom/J3b authoring superset — shipped ftrace has only the single-driver
`material NAME(driver)` inline form.)*

---

#### 4. Build stages

1. **Tokenizer `[` `]` + declaration parse & data model.** Add `LBracket`/`RBracket`
   tokens. Parse `NAME = range LO-HI [ … ]` into `Record` (channels, stops, stop
   position redistribution, `interp`). No shading yet — just load, validate, and a
   round-trip unit test. Reject only structural errors (bad `range`, empty body);
   unknown channel names are NOT errors.
2. **Channel eval → material slots.** Implement channel-sample (Nearest/Linear/Smooth
   incl. Fritsch–Carlson tangents; scalar-expr stops; spectrum RGB-lerp + Jakob–Hanika).
   Wire a record into a material's slots by name-match. CPU only.
3. **Driver binding.** Compile the driver expression (reuse `compilePatternExpr`), add
   the inline `material NAME(driver)` form to the geometry material field. End-to-end
   CPU render of §2.2.
4. **`from` / override block.** Parse the ordered statement list in `material "m" { … }`
   (`from R(d)`, `slot = expr/channelref`, selectors `R.chan[i]`), apply last-write-wins.
5. **All-scope value sites.** Allow record-driven values anywhere a value is read
   (not just material slots) where it makes sense. Split into two sub-stages:
   - **5a — record refs as values (scope-checked).** Accept record references
     anywhere the value parser reads a spectrum or a scalar, in two *constant* forms:
     `R.chan[i]` (i-th stop selector) and `R(const)` (sample at a constant driver).
     Plus a **free-variable scope check**: every value site publishes the set of
     driver variables that are *in scope* there (a per-hit surface site publishes
     `x y z nx ny nz r u v f`; a load-time constant site — a light SPD, a camera
     scalar, a top-level spectrum — publishes the empty set). A driver expression is
     validated against that set and it is an **error** to reference an out-of-scope
     variable (e.g. `R(u)` in a light's SPD, where `u` has no meaning). This is the
     general rule that answers "can a light have a `from`?" — a light *may* carry a
     record ref, but only a constant one; a per-hit driver there is rejected because
     its variables aren't in scope, not because lights are special-cased.
   - **5b — camera-curve `t`-driver (DONE).** A second varying context besides
     per-hit surface intrinsics: a `camera_curve` / `camera_path` sweeps a flyby
     parameter `t`∈[0,1] as it expands into discrete `CamSpec` frames at load time
     (paralleling the existing `ScalarTrack` keyframe mechanism for roll/fov/zoom/
     fstop/focus). 5b publishes `t` as the in-scope driver variable for camera-scalar
     sites so a record can drive fov/roll/zoom/fstop/focus along the flyby
     (records-as-keyframe-tracks). Syntax: `<scalar>_from RECORD.channel[(driver)]`
     where `<scalar>` ∈ {`fov`,`roll`,`zoom`,`fstop`,`focus`}; the driver defaults to
     the raw timeline `t` and may be any expression in `t` (e.g. `zoom.fov(t*t)` for
     ease-in). A record track wins over an `_at` keyframe track, which wins over the
     authored base constant. **Scope model (leak-free, one flag + `patternHasFreeVars`
     reuse):** `t` is gated behind an `allowT` parameter that only camera `_from`
     sites pass to `tokenize`/`compilePatternExpr`; surface/constant sites leave it
     false so `t` hard-errors ("only in scope inside a camera_curve record track"),
     and the driver is additionally checked with `patternHasFreeVars` to reject
     surface vars ("only the flyby timeline `t` is in scope here"). The record stops
     themselves must be constant (no surface vars). Camera scalars are consumed at
     load time (baked into `CamSpec`), so this is CPU-only by construction — no GPU
     path needed (`dPatternEval` carries a `VarT`→0 case only for exhaustiveness).
     Validated frame-for-frame identical: `scenes/_cam5b_rec.ftsl` (`fov_from
     zoom.fov`, a `60→30` linear record) vs `scenes/_cam5b_trk.ftsl` (`fov_at 0 60 /
     fov_at 1 30` keyframe track) render bit-identical across all 5 flyby frames
     (0.000%, max 0.0). Everything outside these two varying contexts (per-hit
     surface; per-frame curve `t`) is load-time constant and admits only the constant
     record forms from 5a.
6. **GPU parity.** Upload the record LUTs + driver programs; device channel-sample
   mirroring the CPU path (bake like `ProcTexture`). Verify CPU/GPU bit/visual parity.
   Split into 6a/6b mirroring the 5a reflect/scalar split:
   - **6a — reflect slot (DONE).** Constant `selStop` bindings bake into the device
     material's `reflect[]`; per-hit driven bindings upload the baked JH coeff LUT
     (`DScene::recCoeff`) + driver program (`DScene::recDrivers`) and sample on-device
     via `dRecordReflect`/`dReflectSlot`/`dDiffuseRho` (twins of `recordReflectBound`).
     Forward-only: `cudaForwardSupported` accepts reflect records; `cudaBdptSupported`
     rejects *all* record bindings because the BDPT connection BSDF (`dBsdfF`) has no
     per-hit `DHit` to evaluate a driver. Validated on `scenes/_record_bind.ftsl`.
   - **6b — scalar slot (roughness) (DONE).** Scalar stops evaluate per-hit (they may
     reference hit vars), so they are NOT baked to a LUT: each stop's compiled `expr`
     program uploads via `DScene::recScalarStops` (`DRecScalarStop{pos,exprOff,exprN}`)
     + the shared `recDrivers` program pool, and `dRecSampleScalar` mirrors `recSampleScalar`
     exactly (recLocate → nearest/linear/monotone-cubic Fritsch–Carlson, evaluating each
     bounding stop at the hit first). `DMaterial.recRoughMode` (−1/0/1/2) routes
     `dMatRoughness` → `dRecordRoughness`; `cudaForwardSupported` now accepts roughness
     records. Validated on `scenes/_record_rough.ftsl` (driven `rough(u)`/`rough(noise)`)
     and `scenes/_record_override.ftsl` (mode-0 direct-expr roughness). This change also
     completed 6a's routing in the backward-reference megakernel (mirror/grating/
     halfmirror/glossy reflect reads → `dReflectSlot`). BDPT still CPU-only.

Each stage: build (`cmake --build build_cuda2 --config Release --target ftrace`, then
`cp build_cuda2/bin/ftrace.exe ftrace.exe`), add tests, validate with a windowed
render, commit at green. Update `FTSL.md` (grammar), `README.md` (feature), and
`docs/scene-language.md` as the observable surface grows.

---

#### 5. Open / deferred

- Using channel names directly inside expressions (so an expression could reference
  another channel's sampled value) — desired "in the future", not v1.
- **Multi-dimensional *input* domain** (non-scalar drivers — a single array
  addressed by several named driver *axes*, not one `range` scalar) — still deferred;
  ftrace v1 keeps one `range` domain / one driver. This is the loom-side superset
  (§J3b in `TODO.md`); revisit for ftrace only if a real need appears.
  - *Note — distinct from output arity, which is NOT deferred:* per-channel output
    dimensionality is fully general in the spec (§3) — each channel outputs an
    arbitrary-arity `D`-tuple, and records already mix arities (scalar curve beside
    rgb curve). ftrace materializes `D∈{1,3}` today; loom carries all arities. The
    only thing still 1-D is the driver *input* domain above.
- **Generalized stop grammar** (arbitrary-arity `D`-tuple stops with interchangeable
  `[ ]` / `,` / whitespace delimiters down the channel → stops → components hierarchy;
  §3.1) — *the spec's target form, deferred in ftrace.* Today ftrace's tokenizer isn't
  comma-aware and every whitespace-word is its own stop, so inline `rgb r g b` triples
  inside a record aren't parseable — colour stops must be `spectrum:<name>` refs.
  Enabling the general grammar is a real tokenizer + parser change; until then it lives
  in loom (§J3b), which may author the flexible form and lower `D=3` channels to the
  `spectrum:`-ref form ftrace understands. The delimiter **precedence ladder**
  (whitespace `×` < comma `+` < brackets = parens) that makes stop structure recoverable
  from delimiters alone is specified in §3.1.
- **Uniform named-input binding / rebinding surface** (§3.2) — properties as expressions
  over named inputs (system-provided-with-default like `a`/`u`/`v`, or unbound),
  continuous-only access (`prop`, `prop(x)`, `prop(name=x)`), any input rebindable at the
  use site — *deferred, loom-side (§J3b).* Shipped ftrace exposes only the two constant
  accessors `R.chan[i]` / `R(const)` (Stage 5a) under the fixed per-hit / camera-`t`
  scope model; the generalized rebinding surface is the target, not v1.

### 10.4 `sprint-roadmap.md` (the autonomous sprint of 2026-07-13)

**Sprint Roadmap — autonomous work batch (started 2026-07-13)**

Four prioritized items pulled from `known-issues.md` / `ROADMAP.md`, to be worked
top-to-bottom autonomously. This file tracks status and, importantly, any **decisions
the user needs to make** (see the log at the bottom) so work can continue on other
items while a decision is pending.

Status legend: ⬜ not started · 🔨 in progress · ✅ done · ⏸ blocked (see decisions log)

---

#### 0. `light cylinder` emits no illumination — ✅ NOT A BUG (misdiagnosis), 2026-07-13
**Source:** `known-issues.md` → Open bugs (now moved to Resolved).
Re-tested: the cylinder light **does** illuminate, on both CPU (mode R) and GPU (mode B).
The original report misread the normal ~1e-14 auto-exposure (the stock Cornell box is
8.87e-14) as "zero light." With no explicit `power` the raw blackbody emitter surface is
astronomically bright and dominates the content-based auto-exposure, crushing the
genuinely-lit wall to near-black — and a `light sphere` in the same scene does exactly the
same. Controlled absolute-`power` test: cylinder vs sphere wall-region means match
(21.33 vs 19.65 at power 4000; CPU 21.33 ≈ GPU 21.60). Fix applied: `known-issues.md`
entry moved to Resolved with the explanation; `scraps/cyl_test.ftsl` updated to use
`power 4000` so it demonstrates the (correct) lit wall.

#### 1. GPU instancing expands instances to world tris — ✅ DONE 2026-07-13
**Source:** `known-issues.md` → Tech debt.
CPU has a true two-level BVH (`mesh_asset`/`mesh_instance` share one BLAS). The GPU
`buildUploadScene` (`render_cuda.cu`) expands every instance into world-space triangles
and rebuilds one flat BVH → device memory scales with total instanced tris; a scene that
fits on CPU can OOM on GPU. Images are correct today; this is a memory/scaling fix.
**Proper fix:** device two-level BVH — per-BLAS node/tri/primIdx pools + an instance
table (toLocal affine + blasId + matOverride) + an instance-leaf branch in device
`traverseClosest`/`traverseAny` that transforms the ray into BLAS space (parametric `t`
preserved). Touches the hottest device kernel.
**Done when:** an instanced scene renders bit-identical to today with device memory flat
in instance count, validated CPU↔GPU.

#### 2. Mode P not progressive; R/D no disk resume — ✅ DONE 2026-07-13
**Source:** `known-issues.md` → Tech debt.
Mode `P` (composite) doesn't do progressive output; modes `R`/`D` have no `.ftbuf`-style
disk resume (forward modes A/B/C already checkpoint/resume). 
**Done when:** `P` produces periodic progressive writes like A/B/C, and `R`/`D` write a
resumable checkpoint sidecar honored by `-resume`.
**Done:** `runCompositeProgressive` (`main.cpp`) makes `P` progressive — classify pixels
once, alternate forward/backward batches into two SUM films, re-fit the scale and re-blend
every `-interval`, with a dual-film `FTPCM02` checkpoint. `R`/`D` disk-resume via
`runSppProgressive` reusing the single-film `Checkpoint` keyed on spp (mode byte in the
guard blocks cross-mode loads). `SppProgress::sampleBase` decorrelates resumed samples
(CPU seed offset / GPU seed-base XOR). Validated: `R` 58 196→116 545 spp and `D`
1016→2052 spp both track 100/√spp exactly; `P` 36.2 M/4636 spp→56.5 M/7228 spp with the
diffuse residual falling 0.0281→0.0226. `-resume`/`-checkpoint`/`-time`/`-noise`/`-forever`
gates extended to `P`; dead `renderComposite` wrapper removed; docs updated.

#### 3. Photon map / view-independent radiance cache (keystone) — ✅ DONE 2026-07-13
**Source:** `ROADMAP.md` item (1).
Stored, view-independent spatial structure of photon records queried by a backward
camera pass — computes light transport once and reuses it across pixels and across many
camera frames of a static scene. Uniform hash grid (CUDA-friendly). New mode `-mode M`.
Unlocks PPM/VCM's merging term (already built as S/U, but those bake their own maps; this
is the shared reusable cache) and the cross-camera flythrough win.
**Note:** modes `S` (SPPM) and `U` (VCM) already exist and internally build hash grids.
**Done when:** `-mode M` matches mode `R` on a diffuse Cornell box (equal-quality RMSE),
and the built map is reused across a multi-camera flythrough (build once, gather per frame).
**Done:** Mode `M` and its cross-camera shared-map path already existed in the codebase
(`tracePhotonPass`/`renderPhotonCamera`/`photonGather` in `photonmap_render.h`;
`runSharedPhotonMap` in `main.cpp`); this item **validated both done-criteria**.
(a) *Radiance match:* on the pure-diffuse Cornell box (`scraps/cornell_diffuse.ftsl`,
both auto-exposed identically to 2.43e-13), un-tone-mapping both images to raw radiance
gives **M/R = 0.990 global**, diffuse-mask (both-unclipped) **relRMSE 4.7%**, **Pearson
r = 0.9980**, thirds top 0.989 / mid 0.996 / bot 0.980 — mode M reproduces mode R's
radiance solution. (b) *Cross-camera reuse:* `runSharedPhotonMap` built **one** map
(11.4 M photons from 8 M emitted, ~2.3 s) and gathered all 3 frames of a dolly flythrough
(`scraps/m3_fly.ftsl`), with dolly0 ≈ dolly2 by symmetry — build-once/gather-per-frame
confirmed. **Caveat logged as tech debt:** mode M does a *direct density query* at the
first diffuse hit, not a true secondary-hemisphere final gather (README/roadmap wording
corrected; a real final-gather pass noted as a future enhancement in `known-issues.md`).

---

#### Decisions needed from the user
_(none yet — will append here if a fork needs a human call; work continues on other items meanwhile)_

#### Progress log
- 2026-07-13: roadmap created; starting item 0.
- 2026-07-13: item 0 closed as NOT-A-BUG (see above). Cylinder light verified correct on
  CPU (R) and GPU (B) via controlled absolute-power tests. Docs + repro scene updated.
  Starting item 1 (GPU two-level BVH for instancing).
- 2026-07-13: item 1 DONE. Implemented a device two-level BVH in `render_cuda.cu`
  (`DBlas`/`DInstance` + shared `blasTris`/`blasNodes`/`blasPrim` pools, `blasClosest`/
  `blasOccluded`, instance-leaf branch in `closestHit`/`occluded`, `Scene::bvh` uploaded
  verbatim). Validated with `scraps/instance_test.ftsl` (4 tori, one shared 16 384-tri
  BLAS): GPU (B) ≈ CPU (R) at Pearson r=0.996; implicit scene unregressed. Device geometry
  memory now flat in instance count. known-issues.md entry marked DONE. Starting item 2
  (mode P progressive + R/D disk resume).
- 2026-07-13: item 2 DONE. Mode `P` is now progressive (`runCompositeProgressive`): classify
  once, alternate forward/backward batches into two persistent SUM films, re-fit scale + re-
  blend every interval, dual-film `FTPCM02` checkpoint. `R`/`D` disk-resume via
  `runSppProgressive` (single-film spp-keyed `Checkpoint`, mode byte in guard). Resume seed
  decorrelation via `SppProgress::sampleBase`. Validated on GPU (cornell): R/D noise tracks
  100/√spp exactly across resume, P residual falls 0.0281→0.0226; cross-mode guard rejects a
  mismatched checkpoint. Clean build, no warnings. Starting item 3 (photon map / radiance
  cache — mode M already exists; verifying against done-criteria).
- 2026-07-13: item 3 DONE. Mode M and its cross-camera shared-map reuse already existed;
  this item validated both done-criteria. Radiance match on the diffuse Cornell box:
  M/R=0.990 global, diffuse-mask relRMSE 4.7%, Pearson r=0.9980 (thirds 0.989/0.996/0.980),
  auto-exposures identical (2.43e-13). Cross-camera reuse: `runSharedPhotonMap` builds one
  map (11.4 M photons, ~2.3 s) and gathers a 3-frame flythrough. Discovered mid-validation
  that the scene must be passed with `-in <file>` (a positional arg is silently ignored and
  the built-in cornell — with a dispersive glass sphere — is used instead), which had
  contaminated an earlier M-vs-R compare; redone on the true diffuse box. Docs corrected to
  describe mode M as a direct density query (not a secondary final gather); the true final
  gather logged as a future enhancement in known-issues.md. **All four sprint items done.**

### 10.5 `open-work.md` (the short list of open work, 2026-08)

**Open work — the short list**

`TODO.md` is ~4000 lines and is now mostly a *record of what shipped*: entries there are
long prose blocks whose opening paragraph reads like a plan but whose later
`**STATUS (date) … DONE**` sub-paragraph says it landed. That makes "what's actually left?"
expensive to answer.

**This file is the actionable extract, as of 2026-08-15 (ftrace v0.186.0).** It carries only
work that is genuinely undone *and* not explicitly ruled out. `TODO.md` remains the
authoritative design text — every item below names its section/item ID there, and the full
rationale, prior art and scoping live in that entry, not here.

> **Status, 2026-08-15: section 1 is empty — nothing is both unblocked and undone.**
> The O (procedural noise), P2/P3 (fur), C (mesh/VDB), E, K, F and B batches have all
> landed; §J3b's only remaining item is the one the user excluded. What is left is
> section 2 (waiting on *you*, not on code) and the standing exclusions at the bottom.
> The one piece of *new* work identified since is not a TODO.md item at all but a
> `known-issues.md` entry: **many-lights importance sampling** (a light BVH / Conty–Kulla
> tree, optionally ReSTIR DI on top), logged when mesh area lights shipped in v0.186.0.
>
> **Update 2026-08-16 (v0.187.0):** the emitter-level light tree has landed on both
> devices (75.9 s → 2.7 s GPU / 524.7 s → 7.0 s CPU on the 256-light benchmark, unbiased).
> What remains of that entry is the *mesh-triangle* level, using the tree for
> forward/BDPT/VCM emitter selection, and ReSTIR DI — see section 1.
>
> **Update 2026-08-16 (v0.188.0):** forward mode `B`'s black-mirror gap is now partly
> closed — flat mirror panels and mirror spheres image via analytic specular camera
> connections. Mirrored *meshes*, mirror-in-mirror, the 64-plane cap and the finite-lens
> modes `A`/`C` remain; they are the second entry in section 1.
>
> **Update 2026-08-16 (v0.190.0):** the world-space diffuse radiance cache (`-radcache`,
> `src/radcache.h`) shipped for mode `R` on the CPU. It is opt-in and approximate — see the
> first `known-issues.md` entry for the measured bias. What it leaves open is the third
> entry in section 1: the GPU kernel and the scalar `radiance()` path have no cache, and a
> `-radcache` run on the GPU is a silent no-op that should at minimum become an error.

Keep the two in sync: when an item below lands, mark it DONE in **both** files (or delete it
here and record the DONE in `TODO.md`). When a new open item appears in `TODO.md`, add it here.

Excluded by explicit decision — see the bottom of this file, and don't re-litigate them
without asking.

---

#### 1. Unblocked — nothing external is stopping these

##### Many-lights importance sampling — a light BVH, then optionally ReSTIR DI  *(ftrace)*
*Not a TODO.md item — logged in `known-issues.md` (first Open entry) when mesh area lights
shipped in v0.186.0. The only genuinely open, unblocked engineering work as of 2026-08-15.*

> **PARTLY DONE 2026-08-16 (v0.187.0): the emitter-level tree shipped, on both devices.**
> `src/lighttree.h` + `src/lighttree_build.h` + `Scene::buildLightTree`, consumed by
> `BackwardRenderer::pickEmitters` and `dPickEmitters`. The 256-panel benchmark below went
> **75.9 s → 2.7 s** on the GPU and **524.7 s → 7.0 s** on the CPU (which needed a second
> fix: the per-sample emitter-SPD table, now factored over distinct spectra — see the
> `lighttree.h` module entry in `design.md`). Unbiased: `-no-lighttree` reproduces the old
> binary bit-for-bit on a 10-scene corpus, and the deliberately hard 40 m-corridor case
> lands within 0.07 % of its reference. Flags: `-no-lighttree` / `-lighttree` /
> `-light-split` / `-light-samples`.
>
> **Still open, which is why this entry stays in section 1:** (a) forward/BDPT/VCM still
> select an emitter from the power CDF (`selectEmitter`, `render_cuda.cu`) — the tree is
> already built and uploaded, so this is a small change; (b) a **mesh** emitter's own
> triangles are still sampled uniformly by area, which is the occlusion problem the
> paragraph below measures, and is the phase the tree was designed to extend into (descend
> from an emitter leaf into that emitter's triangle tree); (c) ReSTIR DI, unstarted.

Emitter selection is a **power CDF** and, within an emitter, the draw is **uniform** (by area
for `Mesh`, by surface for quad/cylinder). Neither consults the shading point, so any part of
a light that is backfacing or shadowed still spends its share of the NEE budget and returns
zero. Measured in a controlled A/B (`scraps/occl_one.ftsl` vs `scraps/occl_two.ftsl`): an
emitter half of which is permanently occluded costs **1.31× the noise at equal spp**, and the
factor grows with the number of independently-visible patches. A compact convex emitter is
fine — a 2304-tri emissive sphere matches the analytic cone-sampled `light sphere` exactly —
so this is specifically about occlusion and orientation diversity.

**Bigger, and separately measured (2026-08-15):** the backward renderer does not *select* an
emitter at all — `BackwardRenderer::neeLight` (`src/backward.h:709`) and its CUDA mirrors
(`src/render_cuda.cu:7419/7466/7506`) **split over every emitter at every non-specular
vertex**. Same room, same total 20 000 lm, mode R 256 spp 256² (`scraps/gen_manylights.py`):
1 light 0.4 s, 16 lights 3.3 s, 64 lights 15.1 s, 256 lights **75.9 s** — all at an identical
6.25 % noise. 190× the cost for the same image. That is the largest known avoidable cost in
mode R, and the same light tree fixes it (select one importance-weighted emitter, or a few
via adaptive splitting, instead of all N).

Fix: a Conty–Kulla adaptive light tree (Arnold / Cycles / PBRT-v4) built to serve **both**
levels — a tree over emitters whose mesh-emitter leaves descend into that emitter's own
triangle tree — returning a selection pdf so `emitterGeom`'s `pdf_area` becomes
`pdfSelect / triArea`. Self-contained: `samplePoint` + the pdf in `emitterGeom`/BDPT, not the
transport; needs a device mirror. ReSTIR DI is the larger follow-on. See the known-issues
entry for the full write-up and the measurement scenes.

##### Analytic specular camera connections — the rest of the mirrors  *(ftrace)*
*Not a TODO.md item — the remainder of the `known-issues.md` entry opened when the flat-panel
and mirror-sphere connectors shipped in v0.188.0.*

> **PARTLY DONE 2026-08-16 (v0.188.0).** Forward mode `B` used to render **every** mirror pure
> black: a specular vertex has a delta BSDF, so its pinhole connection pdf is zero and
> `tracePhoton` skipped the camera connect. Two analytic connectors now construct that vertex
> deterministically — `connectSpecularPlane` (exact eye-unfolding across a plane) and
> `connectSpecularSphereMirror` (Alhazen scan + bisection, ray-differential geometry factor),
> both with CUDA twins. Mirror-box agreement with the mode-`R` reference went 0.00028 → 1.0078
> against a 1.0060 outside-box control, GPU matching CPU. See `design.md`, *Analytic specular
> camera connections*.

**Still open, in rough order of value:**
* **Mirrored meshes.** `Scene::buildMirrorPlanes()` collects only *coplanar* world-space mirror
  triangles, so a curved or faceted mirrored mesh — `gallery_rain`'s chrome ring is the
  standing example — is not collected and still renders black. Wants either a per-triangle
  connector or a curved-mesh Alhazen solve generalising the sphere's. Instanced / BLAS mirrors
  are likewise skipped.
* **Lift the 64-plane cap.** `kMaxMirrorPlanes = 64` exists because the per-photon-vertex loop
  is O(#mirror surfaces) with no spatial index. The planes already carry AABBs; indexing them
  removes both the cap and the linear scan.
* **Mirror-in-mirror.** One specular vertex per connection today; a chain of two unfoldings
  would cover the common hall-of-mirrors case.
* **A `halfmirror`'s transmitted side.** Only the reflected leg is built, so whatever is
  behind a beamsplitter stays black — measured at a 19 % deficit on
  `scenes/_mirror_mats_fwd.ftsl` before that scene grew its black backing. The fix is the
  mirror-image of the plane connector: unfold *through* the plane rather than across it.
* **Modes `A`/`C`.** Pinhole-only — `lensMode`/`forwardCatch` return early, so the finite-lens
  physical camera still shows black mirrors. Needs the connection integrated over the aperture
  rather than through a point.

##### `-radcache` reaches only one code path — the GPU kernel and the scalar `radiance()` have no cache  *(ftrace)*
*Not a TODO.md item — logged when the radiance cache shipped in v0.190.0. See the first
`known-issues.md` entry for the measured accuracy picture and the reasons it is opt-in.*

The world-space diffuse radiance cache (`src/radcache.h`) is read from exactly one place:
`BackwardRenderer::radianceHeroLoop` in `src/backward.h`, on the CPU, in mode `R`. Everything
else silently ignores `-radcache`. Two of those gaps are worth closing; the third is a
statement to make, not code to write.

* **The GPU backward kernel.** `bkRadianceHeroLoop` (`src/render_cuda.cu`, ~8637 / 8661 /
  8822) is the device twin of the loop that reads the cache, and it has no read site. This is
  why `-device cpu` is currently mandatory (a `-radcache` run on the GPU renders correctly and
  reports nothing, which is the worst kind of no-op — it looks like it worked). The table
  itself ports cleanly: it is a flat open-addressed array of POD cells with a 64-bit key, so
  the natural shape is upload-after-update / read-only-during-chunk, with the update pass
  staying on the host between chunks. What does *not* port trivially is reader verification —
  `radBank->vals.push_back` is a per-thread `std::vector`, and the device needs either a
  bump-allocated append buffer or an atomic-counter slab, drained back to the host each chunk.
  **The silence is fixed (v0.190.1); the port is not.** `runRender` now prints
  `[radcache] IGNORED: the GPU backward megakernel has no cache -- pass -device cpu` at the
  point the device is resolved, alongside the existing `[medium]` warning. This mattered more
  than it sounds: `-device auto` picks the GPU for mode `R` on any machine that has one, so
  the natural spelling `ftrace scene -mode R -radcache` was doing *nothing at all* on the
  development machine, correctly and without complaint. The warning is the feature's device
  story until the kernel gains a read site.
* **The scalar `radiance()` path** in `src/backward.h`. Taken whenever `heroC == 1`, and
  whenever a path enters participating media, a GRIN medium, or the finite-lens camera. The
  read placement is the same (after this vertex's NEE, before the continuation roulette) and
  the partition argument is identical, so this is mostly a transcription — but the media case
  needs thought: a cell records radiance leaving a *surface*, and a path that terminates into
  it from inside a medium must still carry the medium's transmittance along the tail it did
  not trace, which the cell does not know about. Simplest correct answer is to keep the cache
  read disabled while `inMedium` and enable it only on the surface-to-surface segments.
* **Modes other than `R`.** Forward `A`/`B`/`C`, BDPT, VCM and SPPM have no cache and are not
  obviously improved by one (their vertices are light-side, so the "what lies beyond this
  vertex" quantity a cell stores is the wrong quantity). No work planned; recorded so the
  absence reads as a decision rather than an oversight.

##### ~~K1 remainder — user-supplied named RGB→spectral mapping~~  **DONE 2026-07-28 (v0.90.0)**
*TODO.md §K, item K1 — now closed.*

Shipped as `upsample "<name>" { expr "f(r, g, b, w)" }`, named by the colon head
`rgb:<name> r g b` (also `hsv:`/`hsl:`). The body is a pattern-VM expression over a vocabulary
disjoint from the surface one (`r` is RED here, not radius — surface names are rejected by
name), plus `spec:<spectrum>(w)`, which is what makes a *measured basis* expressible rather
than only closed-form arithmetic. Pinned by `-checkupsample` section (h); scene
`scenes/_upsample.ftsl`; loom twins `NamedSpectrum`/`Upsample`/`UserSpec`/`is_colour_space`.

##### ~~Array-literal formals + keyword rebind — `[0 1](a)` … `(a=u)`~~  **DONE 2026-07-28 (v0.91.0)**
*TODO.md "DECISION — color-vector / array syntax" — now closed; see the increment-2 remainder
STATUS there.*

The v0.73.0 deferral was stale in both directions. The feature itself had already arrived with
the §3.3 material bundles (v0.87.0) and §3.2 per-property access (v0.89.0) — `[0 1](a)` compiled
to a program with a free `a`, and `mat(a=u)` / `src.reflect(a=u)` / `src.reflect(u)` rebound it —
but nothing pinned it, and the one genuinely open spelling was still a raw lexer error.

Pinned semantics: a literal's axes are anonymous and bind by **position**, so its "formals" are
just the driver names in its own tuple (which is what a rebind substitutes; hence the simultaneous
2-D swap `(u=v, v=u)` transposes). `formal=driver` *inside* a literal's own call is refused with
both working spellings named, generated `__arrN` blocks are re-attributed to the authoring site,
the unsaturated message now names the `(a)` deferral route, loom's `values.py` refuses the same
spelling, and `-checkarray` + `scenes/_array_formal.ftsl` pin the identities (with explicit
non-vacuity checks).

##### ~~Composing array literals — `[0 1]([0.2 0.8](u))`~~  **DONE 2026-07-28 (v0.100.0)**
*TODO.md "DECISION — color-vector / array syntax", composition STATUS — now closed. This was
the last unimplemented arm of that section's grammar sketch (`coord = NAME | NUMBER | value`).*

The blocker was the **lexer**, not the loader: `splitCallArgs` already tracked bracket depth, but
`PARENWORD`'s interior class excluded `[` / `]`, so the inner literal's brackets split the token.
Widening the class is safe because the terminal's balance guarantee rests entirely on `(` / `)`
staying excluded. Composition nests to any depth, works on one axis of a multi-axis call, and works
as a term inside coordinate arithmetic; a composed literal emits only a `grid` (no `pattern`
wrapper), since `grid:__arrN(coords)` is already a legal expression term. Brackets inside a call are
captured but not balance-checked by the lexer, so the loader re-parses the argument text and reports
a malformed inner literal against the author's source. Pinned by `-checkarray` section (h).

##### ~~`NAME axistuple` at a value site — `reflect grid:ramp(u)`~~  **DONE 2026-07-28 (v0.101.0)**
*Corrected a wrong claim in TODO.md's increment-2 `Deferred:` clause — now closed by that
section's table-call STATUS block.*

A **value site is not an expression site**: the slot readers only recognised `pattern:<name>`, so
`reflect grid:ramp(u)` was "unrecognized spectrum expression". The two per-hit readers
(`bindScalarPattern`, `patternedSpectrumParam`) now route a `grid:` / `scatter:` head through
`Builder::tableCallPattern`, which compiles it with the ordinary `compilePatternExpr` and appends
to `scene.patterns` — the slot holds exactly the index a hand-written one-line `pattern` wrapper
would have produced. The two load-time-constant readers (`dblParam`, `evalSpectrum`) refuse,
naming the slots that can take a per-hit value. Only the **scoped** spelling is accepted, since a
bare `ramp(u)` already means a material-bundle application; a call-less `grid:ramp` is refused with
the `(u)` to add. A composed array literal works inside a table call too
(`grid:ramp([0.2 0.8](u))`), which needed `WORD`'s balanced-group alternative widened to match
`PARENWORD`'s body. Pinned by `-checkarray` section (i).

##### ~~N4a — bit-exact host-vs-device sweep of the mode-W sample lattices~~  **DONE 2026-08-05 (v0.137.0)**
*TODO.md §N item N4 — now closed, both parts.*

Shipped as `ftrace -checklattice`: structural contracts for the digit-scrambled radical inverse
(bijectivity, `π(0)=0`, grid-permutation, low-spp coverage, `rot05`, `gridUV` tiling, "sample 0 is
the canonical outcome"), then a bit-pattern comparison of **2 169 156** values — 65 732 sample
indices × 33 lattice columns — host against device. It found a real divergence on its first run:
nvcc contracts `r += digit * f` into an FMA and MSVC doesn't, so 1.6 % of values differed by 1 ULP.
Fixed with `__dmul_rn` / `__dadd_rn`; logged in `known-issues.md`.

##### ~~N5 — re-measure spectral vs `-rgb` at mode W's 1 spp, then judge an RGB mode W~~  **DONE 2026-08-05 (v0.138.0)**
*TODO.md §N item N5 — measured and declined.*

The verdict is **no**, by a much wider margin than the recorded 1.27–1.7× reasoning suggested —
because that figure is a **mode-R** number and does not transfer to mode W. Re-measured on the
RTX 4090: mode R's spectral penalty has actually *widened* (1.61× Cornell, 2.30× gyroids), but a
`-heroc` sweep shows it is entirely **bundle width** — a spectral render at C=1 costs exactly what
the RGB kernel costs on Cornell, so the fixed cost of being spectral measures as zero. Mode W,
being traversal-bound (4×4 shadow rays per light per hit), is nearly flat in bundle width: on a
15-second frame the full 8-wavelength default costs **2.7%** over one wavelength, versus 61%/46%
in mode R. So a second hand-written RGB megakernel could win ~1–2%, in exchange for a permanent
bit-exactness obligation (now *tested*, via `-checklattice`) and `cudaBackwardRGBSupported`'s scope
gate blanking the deterministic preview on media / thin-film / gratings / multilayer / layered /
fluorescence / textured albedo. Not built.

Also confirmed `-rgb`'s one structural edge is closed: spectral mode W is 1-spp-clean on the
Cornell SF10 sphere at **0.82 pp** chroma error (reproducing N1's 0.80 pp). And it turned up a real
bug — see below.

##### ~~`-mode W -heroc 1` silently reproduced the de-hero collapse~~  **DONE 2026-08-05 (v0.138.0)**
*Found while measuring N5.*

`-heroc 1` turns the hero bundle off, so mode W's fixed spectral quadrature collapses to one
wavelength — and on a dispersive scene that isn't approximate, it's flatly wrong: the Cornell SF10
sphere renders **46.85 pp** off in chroma (a flat green ball), with nothing printed. The viewer
absorbs this by accumulating passes (`wNeedSpp`); a batch `-spp 1` render has nothing to average.
`warnWhittedHeroCollapse` now names the offending material class. `whittedNeedsBundle` scans only
materials attached to geometry, and calls a dielectric dispersive only if its `ior` Spectrum
actually varies over 400–700 nm, so a constant-IOR dielectric doesn't nag. Print-only; the mode-W
image is byte-identical to 0.137.0.

##### ~~O — procedural-texture / noise roadmap~~  **DONE 2026-08-10 (O1–O8 complete)**
*TODO.md §O (the "third bullet point" batch, user-greenlit 2026-08-07) — now closed.*

- **O2** vector noise for domain warping — v0.158.0 (`dnoisex/y/z`, `dturbx/y/z`).
- **O1** cellular / Worley / Voronoi — v0.159.0 (`worley`/`worley2`/`worleyd`/`worleyid`).
- **O3** non-stationary randomness — 2026-08-10, all four sub-items.
- **O4** anisotropic / flow-aligned noise — v0.165.0 (`gabor(...)`).
- **O5** blue noise / sparse-convolution placement — v0.166.0.
- **O6** reaction–diffusion — v0.167.0 (`texture "n" { reaction { … } }`).
- **O7** by-example synthesis / stochastic tiling — v0.170.0 (Heitz–Neyret).
- **O8** band-limiting / antialiasing — v0.168.0 (stage 1) + v0.169.0 (stage 2).

##### ~~P2 / P3 — fur follow-ons~~  **DONE (P3 v0.174.0, P2 v0.178.0)**
*TODO.md §P (P1 shipped v0.150.0: the native `curve` primitive; the `fur` groom generator
shipped v0.152.0) — now closed.*

- **P3** fiber BCSDF — v0.174.0, all four stages: Marschner R/TT/TRT core (v0.171.0), scene +
  renderer wiring (v0.172.0), Yan's double-cylinder medulla (v0.173.0), Zinke dual
  scattering (v0.174.0).
- **P2** sub-pixel variance + aggregate-BSDF LOD — v0.178.0: the fiber density/orientation
  grid (v0.175.0) then the aggregate volumetric far tier, incl. `-fur-volume`.

##### ~~J3b — loom N-D / generalized-grammar superset~~  **effectively closed**
*TODO.md §J3b.* Items 1 (arbitrary channel arity), 2 (generalized stop grammar / delimiter
ladder) and 3 (uniform named-input binding, parts a–d) all shipped, in ftrace as well as
loom (v0.86.0 / v0.87.0 / v0.57.0). The checkbox stays open only because of **item 4**
(N-D record *input* domain), which the user put out of scope on 2026-07-25 — see the
exclusions table. Nothing here is actionable without reversing that decision.

---

#### 2. Blocked on a user decision, not on code

##### D1 / D2 / D3 — hero-room showcase renders  *(ftrace)*
*TODO.md §D.*

Gated on **your sign-off**, by design: D2/D3 don't proceed until you've personally verified — in
the interactive rasterizer flyby-definition tool (the camera_curve editor) — that you like the
room composition and the camera path. That's a human aesthetic call, and the point of the gate
is not to burn expensive photon-map renders on a room/flyby that hasn't been approved.

- **D1** *(in progress)* — flyby photon-map render: GPU shared photon-map path (build once,
  gather all 144 frames), `-savemap gallery/hero_map.ftpmap`.
- **D2** — verify still: raster + one real photon-mapped frame; confirm all pieces read.
- **D3** — verify flyby: render frames + assemble; confirm the gyroid thread, the glass pass and
  a seamless loop.

Once you say "I like it", D2/D3 unblock.

##### E4 — Vec3 volume grids  *(loom)*
*TODO.md §E4, "Still open".*

Blocked on **validation data**: none of the four real OpenVDB sample files on hand carry a Vec3
grid, so there's nothing to check a decoder against. Compounding it, there's **no downstream
consumer** — ftrace supports scalar float grids only, so a Vec3 read would serve loom-internal
use alone. Everything else in E4 shipped (write side, read codecs incl. half/ZIP/blosc, rotated
`AffineMap`, NanoVDB `.nvdb` ingest, and the read→transform→write capability the item was
actually about).

Also listed there as still open: sparse *storage* (sparse-source *reads* already work).

---

#### 3. Open but with no current driver

##### ~~E2 slice 3b — the editor's LIVE channel + binding panel~~  **DONE 2026-07-28 (v0.95.0)**
*TODO.md §E2 — E2 is now closed end to end.*

Slices 1–2 landed 2026-07-24 (config model + the live-value channel: `collect_slots`,
`SceneDriver`, `LiveSession`/`serve_live`). Slice 3a landed 2026-07-28 (v0.94.0): `ftrace
-anim <sidecar.json>` makes the fly editor edit loom's N-D *drive*.

Slice 3b closed the interactive half:
- **live values** — `ftrace -anim <sidecar> -loom <scene.py>` spawns
  `python -X utf8 -u -m loom.anim <scene.py> --config <sidecar>` and pushes a `frame` message per
  scrub position (frames latest-wins on one slot; `points`/`bindings`/`dims` on a FIFO that is
  drained first and never drops). Loom samples the curve — ftrace sends control points and asks by
  parameter `t` — so the preview cannot drift from the video loom renders. The returned `.ftsl`
  replaces the scene wholesale, so the viewport shows the *bound scene variables* moving, not just
  the camera. Verified with a deliberately static camera: identical eye/dir at every scrub point,
  and the ball still breathes (`ball_r` 0.20 → 0.95 → 0.20).
- **binding panel** — a fourth panel row: channel combo → slot combo (fed by `slots`, pick-only,
  `(none)` first), Bind / Unbind, a `chans:` grow/shrink box, and a live status readout
  (`ch 0 → ball_r | live — 4 baked, 2 ms`). Save writes the edited dims *and* bindings back to the
  sidecar; shrinking dims drops the bindings on the vanished channels, matching what loom does.

Name-keyed incremental re-tessellation (instead of the wholesale scene swap) is a later,
*measured* optimization — a cost/continuity question about derived state (`plight`, `prims`, GPU
baked triangles, the resident RGB session), not a semantics one.

##### ~~J3c second half — `.ftsl` → loom Element tree~~  **DONE 2026-07-28 (v0.93.0)**
*TODO.md §J3c — now closed, both halves.*

The **emitter-reconciliation** half shipped 2026-07-26: the unused-key warning
(`Stmt::used` → `collectUnusedKeys` → an `[ftsl] warning` from `loadSource`) turned a silent
drift into a loud one, and the audit came back clean on all 11 element kinds and all 78
checked-in scenes, fixing real drift on the way (`Isosurface` couldn't emit
`samples`/`accuracy`/`refine`/`uv`; a misplaced `priority`; 6 dead `contained_by` lines).

The **reader** half shipped 2026-07-28. It is not emit's inverse — it can't be, since loom
bakes Signals at a clock — so the property proven instead is **round-trip fidelity**:
`parse_document(src).emit(ctx)` reproduces the source byte for byte (layout, alignment,
comments, blank lines, and the text *between* elements), which is what an editor actually
needs. Faithful kinds build their real class; baked kinds fall back to the new
layout-preserving `loom/block.py` (`Block`/`Stmt`/`Document`). All 11 loom-emitted kinds
round-trip byte-identically, 65 of 97 corpus files parse and 64 of those re-emit exactly (the
other 32 are full-ftrace-language forms `ftsl.epeg` deliberately doesn't model — see the
scope-boundary note in TODO.md §J3c and loom's `design.md` §8b), 1243 loom tests green.

##### ~~loom `Grid` has no `.ftsl` emitter — grids can only be sampled in Python~~  **DONE 2026-08-05 (loom-only, no `VERSION` bump)**
*Noticed 2026-07-28 while auditing the loom element emitters.*

ftsl has first-class **`grid { shape / lo / hi / outside / data }`** and
**`scatter { dim / power / eps / data }`** dataset blocks (loaded in Pass 1a, `src/ftsl.h`
`addGrid`/`addScatter`) sampled from any pattern expression as `grid:<name>(c0, …)` /
`scatter:<name>(c0, …)` (`PatOp::Grid`/`PatOp::Scatter`, `src/pattern.h`). loom had the
datasets and the interpolators but **no path from one to the other**: `grid(X, Y)` raised,
and a grid-driven field could only reach `.ftsl` fully baked per frame.

Fixed as designed, and extended to `Scatter` — leaving one dataset renderable and its sibling
not would have been exactly the asymmetry that becomes debt later:

- **`GridSample` / `ScatterSample`** (`loom/spatial.py`) — new `SpatialExpr` leaves.
  `Grid.__call__`/`Scatter.__call__` are now dual-tier: a temporal query still builds the
  `GridField`/`ScatterField` Signal, a query containing any `SpatialExpr` builds the
  renderable leaf. `emit()` writes the table call; `eval_np()` is a vectorised port of
  `patGridSample`/`patScatterSample`, so the raster preview, the temporal field and the
  render all agree (checked to ~1e-15 against loom's own interpolators).
- **`GridDecl` / `ScatterDecl`** (`loom/scene.py`) — the companion blocks, values (and a
  scatter's positions) baked at `ctx.clock`. `Scene.add` collects them automatically via
  `SpatialExpr.table_decls()`, deduped by name, explicit declaration wins — the same
  mechanism `Image` → `Texture` already used.
- **Placement folds into the query.** ftsl's `grid` block has no transform, so a
  `.transformed()` dataset inverse-maps the *coordinates* instead. `Transform.inverse_apply`
  and the new `inverse_apply_spatial` now share one body (`_inverse_map(c, d, wrap)`), so the
  two tiers cannot drift.
- **Honest refusals** where ftrace cannot follow: vector-valued datasets (`PatGrid` stores
  scalar floats), `interp="cubic"` (`patGridSample` is N-linear only), `on_outside="raise"`
  (a renderer cannot throw per-sample) and > 4 axes (`PAT_ND_MAX_DIM`).

Verified: 48 new tests in `tools/loom/tests/test_grid_term.py` (1328 loom tests green), and
ftrace loads and renders the emitted `.ftsl` with no warnings — an A/B render against an
all-constant grid moves the two table-driven channels while the deliberately-constant channel
stays at ratio exactly 1.000.  The rendered image also carries the field itself: dividing each
grid-driven channel by the constant one cancels the cosine shading that otherwise dominates the
eye, leaving R/B spanning 1.00–1.77 and G/B spanning 1.10–1.57 across the sphere — the wider
red spread is exactly what the narrower green albedo range (`0.15 + 0.6*g`) predicts.

##### FUTURE — loom full `.ftsl` read support  *(loom; large)*
*TODO.md, the `FUTURE` bullet under §J3c.*

The bigger version of the above: a complete `.ftsl` → `Scene` reader (not just per-element
round-trip) — the whole-file `scene { … }` wrapper rule plus a `Scene` builder that reassembles
textures/patterns/records/materials/geometry/lights/camera into a live `Scene`, plus the lossy
cases (`mesh { file … }` → a lightweight `MeshRef` that re-emits the same block; `medium`,
`pattern`, `camera_curve`).

Explicitly parked: *"the grammar's real job is ftrace's parser — so this waits until a concrete
editor need exists."* The motivating consumer would be an editor/GUI (load an existing `.ftsl`,
manipulate in loom's object model, re-emit).

##### ~~F4 item 2 — re-tessellation when rotating into a parameter dimension~~  **DONE 2026-07-28 (v0.92.0)**
*TODO.md §F4 item (2) — now closed, which closes §F4 entirely.*

The loom half had been done since 2026-07-24 (`ViewerSession`/`serve_viewer` + the
`python -m loom.viewer <scene.py>` CLI). The C++ half shipped as `-loom <scene.py>` alongside
`-viewer`: `LoomLink` holds the child process, `LoomBridge` is one worker thread with a
**one-slot** pending job so `post()` overwrites anything unstarted (latest-wins — a fast drag
costs one bake of the final value, and the UI never blocks). A **Live (loom)** panel exposes
the clock, one typed control per declared keyword param, `auto` / `re-derive now`, and
`posted / baked` counters; marking a continuous param the **sweep axis** makes a right-drag on
any 3-D pane rotate into that dimension. Each bake returns a sidecar *and* an `.ftsl`, so
Curves/Fields/Meshes and F7's Render pane all refresh, preserving orbit/zoom/tab/DAG layout.

Two real bugs surfaced during validation and were fixed (written up in `known-issues.md`): the
imgui #7543 `EndGroup()` change corrupting imnodes node rects into a multi-gigabyte
`PrimReserve`, and the DAG pane re-packing itself from degenerate measurements when clipped to
zero height.

---

#### Excluded — explicitly ruled out, listed so they aren't rediscovered

Full reasoning in `TODO.md` at each item. Don't pick these up without asking.

| Item | Status |
|---|---|
| **C9** Alembic (`.abc`) import | ~~**DON'T DO FOR NOW** (user, 2026-07-24). Heavy SDK; OBJ/glTF/FBX/STL/PLY suffice.~~ Back in the plan 2026-12-13 as TODO.md 37e (ANIM-ASSETS), the user leaving it to Claude: animation import makes the sim-cache format worth an Ogawa-only build, after USD. |
| **J3b item 4** N-D record *input* domain | ~~**NOT SCHEDULED** (user, 2026-07-25). Also entangled with the axis-labelled-array work — doing it first would build a competing spelling.~~ Asked for 2026-12-13: TODO.md 38 (RECORD-ND), in the axis-labelled arrays' spelling, which now exists. |
| **G3** `PatOp::MatMulAdd` intrinsic | Skip for now (2026-07-18). Deferred on **Amdahl**, not opcode mix: field eval is only 7–12% of end-to-end. Revisit past ~800 pattern nodes. |
| **G4** GPU marching cubes | Deferred. Measured 2026-07-27: a res-160 export was 55% *ASCII OBJ write*, not marching — so a free GPU march capped at 1.8×. G4b fixed the writer instead (2.5×). Revisit only for repeated/batch export or res ≥ 384. |
| **F7** `-serve` streaming path | Only needed if the raymarch is ever pushed to a separate process. |
| Mode-R / hero wavefront scheduler | Hero forces the megakernel there; single-λ by design. |
| GPU SPPM / GPU photon paths | No current demand. |

---

## 11. DONE (2026-12-13, loom only): LOOM-GRID-STRING, moved from TODO.md 35

35. **LOOM-GRID-STRING** (4.6) — loom takes FTSL's array spelling as a string, its entries live expressions
    (2026-12-13, at the user's word; QUESTIONS.md 11, answered (a)). `Grid("[[a  b*2  3] [4  sin(t)  6]]",
    a=amp, b=speed)`, and so too loom's other value inputs that take a number or a table.
    - **The parse** is `loom.grammar.values`, the reference implementation of FTSL's array syntax that loom
      already uses to read `.ftsl` back. Its rules hold: the nesting is the shape (rectangular, C order),
      and a space separates entries except inside parentheses, so `b*2` or `(b * 2)`.
    - **An entry** is an expression: numbers, names, `+ - * / ^`, parentheses, and the functions loom's
      signals have (`sin`, `cos`, `clamp`, `mix`, ...). It is built into the Signal DAG nodes that writing
      it in Python would build (`Add`, `Mul`, `Sin`, ...), so a grid of them animates like one written
      with Signals.
    - **A name** is a keyword argument first, then the calling code's variable of that name, as an
      f-string sees them. An unknown name is an error naming the entry and the name.
    - **Never `eval()`.** Inside a loom file it would add no risk (the file is Python, and can already do
      anything). But loom also reads `.ftsl` files, which people treat as data: a string read from one
      must never run code. The expression is parsed by Python's `ast` and walked by a short evaluator that
      accepts only numbers, known names, arithmetic and calls to the listed functions. It refuses
      attribute access, subscripts, imports and lambdas, which also shuts out the `__class__` route
      around a "safe" eval.
    - **Tests:** the string and the Python-list spellings build equal grids; names come from keyword
      arguments and from the caller's scope; an expression entry follows its Signals over the clock; and
      `x.__class__`, `__import__('os')`, a lambda and an unknown name are each refused with an error
      naming the entry.
    - `Grid`'s docstring, which shows the string spelling, is then true.

**As built (2026-12-13, loom only; ftrace unchanged).** `loom/textvalue.py`: `expr(text)`, `arr(text)` and
`TextValueError`; `Grid(text, names=...)`. Three things differ from the plan above.
- Names given explicitly come as `names={...}`, not as keyword arguments, which would collide with Grid's own
  `shape`, `lo`, `hi` and `channels`. Otherwise a name is the caller's local, then its module's global (an
  enclosing function's variables are not visible from its frame). `t` and `pi` are reserved, so a caller's
  own `t = k / frames` cannot freeze the animation.
- The array is not parsed by `loom.grammar.values`, whose entries are numbers only (`b*2` is a parse error
  there); a small tokenizer follows FTSL's rules instead: nesting is the shape, a space or comma separates
  entries outside parentheses, and groups side by side are one more axis.
- An entry is read by FTSL's own expression grammar (pattern.h: unary minus binds tightest, `^` right to
  left, then `* / %`, then `+ -`) and FTSL's functions with their definitions, not by Python's `ast` as
  first built. The Opus review of 8d5e402 found that `-2^2` was -4 there but 4 in ftrace. FTSL's functions
  without a loom Signal node of their own are `FtslFn` nodes. A whole power of a Signal is repeated
  multiplication, exact for either sign at any size.
`tests/test_textvalue.py` (52 tests): the text and list spellings agree; names resolve from `names=`, then
the caller's locals, then globals, with `t` and `pi` unshadowed; expression entries follow their Signals;
FTSL's precedence and definitions on numbers and Signals; numpy scalars and axis nodes as values; eighteen
refusals and a nesting limit, every one a `TextValueError`; the structural errors name the entry.

**After the second review (Fable, xhigh, of a767690..17dfff5).** A comma between runs of space-separated
entries separates rows, as FTSL's value grammar reads it (`[0 1 2, 3 4 5]` is 2 x 3); `/` is FTSL's (`x / 0`
is 0, a Signal divisor an `FtslFn`); a given `names=`, even `{}`, is the only source of names; every malformed
text ends in a `TextValueError` (an overflowing `%`, a huge int, nested calls, a stack exhausted before the
depth guard); an entry's error label is built only when it is raised and quotes at most 60 characters of the
array, so a 256 x 256 table of float reprs parses in 0.06 s rather than 12.8 s. The test file now has 64
tests, nineteen of them refusals.

---

## 12. DONE (2026-12-13): three entries of TODO.md's lists, moved verbatim

From 4.5 (the tone shoulder) and 4.4 (loom's function table, ftrace's array commas).

- [x] **"the tone map hard-clips with no shoulder"** — done in 0.475.0 (`-shoulder`, `film { shoulder }`,
  tools/check_shoulder.py, -checkrastertone). Decided 2026-12-13 (QUESTIONS 2 (a)): the k = 0.90
  shoulder (the identity below k, a smooth rolloff above) becomes the default at all four tone sites (the PNG
  writer, the ANSI preview, both rasterizers), and both a scene and the command line can set another k or
  none: FTSL `film { shoulder <k|off> }` per camera, beside its `exposure`, and `-shoulder <k|off>`, which
  wins over every camera's (the user's addition, 2026-12-13).
  Measured before: 99.4 % of pixels of 167 renders bit-identical, blown-white pixels 10x fewer.
- [x] **FTSL-ARRAY-COMMA** (0.475.1, `tools/check_array_commas.py`; the one corner where FTSL's two comma
  rules still differ is known-issues COMMA-RULES) — ftrace read an inline array literal (`roughness [0 0.5 1](u)`) and a grid's
  bracketed `data [ … ]` splitting only at spaces and brackets, so a comma sticks to its number and is
  refused (`[0, 0.5, 1](u)`: "non-numeric entry '0,'"). The locked value syntax (2026-07-19,
  `loom/grammar/values.py`) gives the comma a role there too, as FTSL's record stops and loom's `Grid` text
  already have it: between lone entries only a separator (`[0, 0.5, 1]` is `[0 0.5 1]`), between runs of
  space-joined entries a row break (`[0 0.5, 1 0.2]` is 2 x 2). Make ftsl.h's array reader (the grammar's
  bracket groups and `parseArrayText`) follow it, so a table pasted between loom and a `.ftsl` means the
  same. Found 2026-12-13 answering the user.
- [x] **LOOM-FN-TABLES** (de3b917) — loom's two tables of FTSL's functions (textvalue's scalar one, spatial's
  numpy twins) disagreed at the edges (`sqrt(-4)`, `log(0)`, `smoothstep(e, e, x)`); one table now,
  `loom/ftslmath.py`, both forms tested against each other edge by edge; known-issues.

## 13. DONE: the ticked items of TODO.md's lists, moved verbatim (2026-12-13)

Every `- [x]` item TODO.md still held when the user agreed to move them, under the headings it sat
under there (TODO.md's numbering), in TODO.md's order.

### (TODO.md) 4. Everything open in `known-issues.md` that should be fixed

#### (TODO.md) 4.1 Decisions the user owes (each blocks its fix)

- [x] **HAZE-BLUR-DOMAIN** — decided 2026-11-06: (a), done in 0.434.29 (`tools/check_haze_domain.py`).
  (Measured on 0.434.24.) In an unbounded sunlit haze, modes
  D and J's sun subpaths walk the haze from the entry disc's plane while their NEE legs, and mode
  R's, count it out to `|centre - p| + sceneRadius`. So D reads 1-2 % brighter than R in a still
  scene (1.0175 on a sunlit ball, 1.011 on the haze), and more for a mover far past the instant's
  sphere under a blur (1.0275 at 32 m). (a) Weigh the subpaths' first leg by the NEE leg's haze:
  R stays, D and J move 1-2 % dimmer to meet it. (b) End every NEE leg at the entry plane's slab,
  the domain the subpaths and the forward photons already use: R (and D and J's NEE strategies)
  move 1-2 % brighter. Recommended: (a), since R is the reference and HAZE-SUN-B kept its domain.
- [x] **J-CPU-NONDET** — decided 2026-11-06: (b), done in 0.434.21 (`tools/check_jdeterminism.py`).
  CPU mode J is not repeatable at a fixed `-spp`, because its light-side
  epochs end on the clock (renderChunked: an epoch lasts its rebuild time over `-beamrefresh`'s
  share). (a) Keep that, document that a deterministic render needs `-beamepochs K`, and pass it in
  the validation tools; (b) on the CPU at a fixed `-spp`, end epochs on work counts (subpaths and
  beams against camera samples) instead of seconds -- adaptive and repeatable; or (c) fixed epochs
  by default there -- repeatable, no longer adaptive. Recommended: (b).
- [x] **TILTED-LIGHT-EMIT** (0.384.0) — a tilted quad light was measured by its patch on the camera
  side and by its authored normal on the light side. The user's decision (2026-10-16), instead of
  the proposed snap: a leaning normal AIMS the light and the rectangle keeps its orientation. Every
  strategy on both backends now reads one model (`Emitter::aimCos`); `check_tilted_light.py`.
- [x] **`scenes/gallery_settled.ftsl` has diverged from `scenes/gallery.ftsl`** — closed by the
  user's answer (2026-10-16): the scene in use is `gallery_rain.ftsl`; no back-port.
- [x] **`textures/marble_dumbbell.png` derives from a WATERMARKED stock preview** — and so did four
  more caps: sources 1 (Vecteezy) and 2 (pngtree) carry tiled watermarks, legible in the shipped
  textures. All five re-quarried from the clean sheets 7 and 8 (2026-10-16, `make_marble_caps.py`
  now refuses the three).
- [x] **Rendering a scene without `-camera` also renders its 600-frame flyby** — left to judgement;
  stills by default, paths by name (0.383.0).
- [x] **COMPOTE-NO-CAUSTIC** — decided 2026-11-14: accepted. Under the 20° sun the gem compote's
  ruby bowl absorbs the light that made its caustic under the old 45° sun; the compote stays a
  piece to look at, not a caustic source.
- [x] **LAYERED-MODES** — decided 2026-11-14: (b). A `layered` material's coin is taken at the
  camera's angle in mode R and the light's elsewhere, so the modes read it 1-9 % apart. (a) Keep R's
  integrand and re-weight every light-side walk; (b) make the coat physical, (1 - R(in)) (1 - R(out))
  on every body scattering in every mode: reciprocal, and a layered body renders about 8 % darker
  at normal incidence for ior 1.5.
- [x] **GLOSSY-ADJ-VARIANCE** — decided 2026-11-14: a GGX microfacet lobe. The glossy lobe divides
  by the light side's cosine, so its adjoint is unbounded at grazing arrival; a reciprocal lobe has
  no such tail, and changes how every glossy material renders.
- [x] **JSPEC-CARRIER-SIZE** — decided 2026-11-14: (1), a template parameter that sizes mode J's
  device spectral carrier to nothing where it is off (achromatic scene, `FTRACE_JSPEC=0`). Kept for
  if VRAM gets tight: (2), the carrier's bins as `__half` normalised by their maximum (48 B instead
  of 96). The two combine -- (1) removes the carrier where it is off, (2) halves it where it is on,
  which is the only help for a chromatic scene like `gallery_rain` -- and (2) costs precision
  (about 5e-4 a bin, to be measured on `_lay_chroma` and `gallery_rain` against the float carrier
  before it replaces it) and a conversion at every read and write.
- [x] **HAZE-SUN-B** — decided 2026-11-05: (b), done in 0.434.15 (`tools/check_haze_warning.py`).
  Which haze does an unbounded medium under a sun hold? A forward mode starts
  its sun photons on the disc the scene's bounding sphere casts, so mode B lights only the haze in
  that cylinder, while modes R, D and J light it all the way out along each camera ray. On
  `scenes/_haze_sun_b_vs_r.ftsl` (0.431.0, against mode R): haze over the floor D 1.008, J 0.981,
  B 0.144; the floor D 1.015, J 1.025, B 0.910. (a) Clip an unbounded medium to a sphere around
  the scene and its cameras in every mode: all agree, but R, D and J lose the haze glow wherever
  the camera looks past the scene. (b) Keep R, D and J as they are, and have the forward modes
  warn at load that they light an unbounded haze only near the scene. Recommended: (b), since the
  three that agree are the modes scenes are rendered with.
- [x] **GLOW-LIGHT-MODES** — decided 2026-11-14 and done in 0.442.0: every emissive surface has an
  emitter (an isosurface's sampled by the lines through its box), `glow_only on` keeps one a glow
  that lights nothing, the same way in every mode. The user's choice for `gallery_rain`'s grid and
  stands (`gridground`, `wirecage`), made 2026-12-13 from `png/glow_compare/`: **lit** (QUESTIONS 3). A glow with no emitter lights nothing in
  R/M/S/B, all of itself in D/J/U; mode P runs away on it (x368).
#### (TODO.md) 4.2 Wrong, missing or silent output

- [x] **BUMP-MODES** (0.440.10) — on a strongly normal-mapped room mode U read 0.844 of R, M 1.148,
  D/J/B 1-2 % off: a vertex below its shading hemisphere was lit in R and not consistently elsewhere.
  Diffuse (0.439.9, 0.439.10), glossy and sky (0.440.2 - 0.440.6), translucent (0.440.8), the mirror /
  glass-sphere splat's camera side (0.440.10).
- [x] **TRANSLUCENT-MS** (0.440.1) — modes M and S read a backlit translucent panel 10 % dark (the
  gathers dropped its transmitted light).
- [x] **GLOSSY-FLAT-DJU** (0.440.2) — modes D, J and U read a flat glossy room about 1 % bright (a
  light walk's glossy bounce took r, not the adjoint's r cos(out)/cos(in)).
- [x] **GLOSSY-ROOM-M** — mode M reads a room of glossy walls 0.5 % bright on the host. Closed: no
  bias beyond 0.2 % (twelve seeds, 1.0017 +- 0.0007).
- [x] **LAYERED-MODES** (0.444.0) — a `layered` material read 1-9 % off mode R elsewhere, even flat
  (the coat's coin was non-reciprocal): the coat is reciprocal now, (b).
- [x] **S-GPU-GLOSSY-BUMP** (0.440.6) — device mode S read normal-mapped glossy walls 1.043 of R:
  R's own lobe and light sampling weighed different integrands (contSoftening).
- [x] **B-ENV-WALLS** (0.440.11) — mode B read walls lit by a sky about 1 % bright: the sky the
  forward modes see directly took one ray through each pixel's centre.
- [x] **THIN-GAP-GATHER** (0.440.13) — mode M at a forced large radius gathered a lit surface
  millimetres behind: the gather band's flat allowance is gone.
- [x] **GLOSSY-ADJ-VARIANCE** (0.445.0) — the glossy lobe's adjoint was unbounded at grazing
  arrival: the lobe is GGX with its multiple scattering (reciprocal; roughness keeps its width).
- [x] **GLOSSY-DEPTH-CAP** (0.440.4) — at the bounce cap mode R's glossy NEE kept only its MIS share;
  R now traces the ray its last vertex samples, for the light it reaches.
- [x] **B-GPU-MAXBOUNCE** (0.439.9) — GPU mode B ignored `-max-bounce` (a literal 32 reached its
  kernels).
- [x] **REVIEW-0444-FABLE** (0.444.2) -- a mapped thin film's T-bar at the hit's thickness; a coated
  fluorescent body normalised at its re-emitted wavelength in mode R; device mode W's layered weight;
  manual coats uncoated; the coat factor prepared once per pair (CoatEval) and one continuation helper.
- [x] **REVIEW-0442-FABLE** (0.442.4, 0.443.0) -- a hit finds its emitter by its primitive (`Hit::emitter`),
  not its material: no glow material copies (their solid identity, the instancing refusal, the
  retag, the degenerate group, the spectrum wrap, the load cost); the docs' "one light per material".
- [x] **GLOW-MIS-J-HOST** — closed 0.443.2: two high seeds of a noisy estimator (eleven seeds:
  host J 1.0009 +- 0.0023 of mode D).
- [x] **KEEPWINDOW-VRAM** (0.442.3) — a finished render held open by `-keepwindow` kept all its device
  memory, so the next GPU render paged (~45x slower); it gives the device back as the render ends.
- [x] **J-THIN-GAP-LEAK** (0.445.3) — J's and U's merges keep their own surface's photons over its
  share of the disc (the footprint): the gap's light stays off the plate, and object bases read true.
- [x] **GAGEOM-COINCIDENT** (0.451.18) — `-gageom`'s march counted one of two coincident faces facing apart
  by the traversal's choice: on the plane it takes either; known-issues.
- [x] **REVIEW-0463** (0.451.26) — the Opus (xhigh) review of 0.451.24-0.451.25: every face at a place counts
  (flush overlapping boxes), the climb's `pairIn` gone, no gap between a place and the next query, the
  instance tests; known-issues REVIEW-0463.
- [x] **PROBE-STACKED** (0.451.25) — the probe's descent and -gageom's climb met one of two faces lying on each
  other: the floor under two boxes stacked read 0.76 of mode R; a crossing takes every face lying at it; known-issues.
- [x] **CAP-TOUCH-ROOM** (0.451.24) — two capped boxes touching inside a room lower than the radius read the
  floor under the second covered: walkSegment goes window by window and sees every face in each
  (Scene::forEachCrossing), so the leg's counts are exact and the `solids` / `inRoomOf` rule is gone; known-issues.
- [x] **REVIEW-0462** (0.451.23) — the Opus (xhigh) review of 0.451.22: the depth rule (leg net/low, the chain
  over the top), the capMask race, the cap pass's order and costs; known-issues REVIEW-0462.
- [x] **REVIEW-0461** (0.451.22) — the Opus (xhigh) review of 0.451.18-0.451.21: a cap per rim loop, a rim that
  touches, the pillar in a low room (the leg's `net` where the gather point lies in a room), costs;
  known-issues REVIEW-0461.
- [x] **REVIEW-0460** (0.451.19) — the Opus (xhigh) review of 0.451.17: the low leg counts every closed
  solid's face it crosses, capOk skips the piece's own points and faces, a mover's render check, a room's
  cost (solidNear by faces); known-issues REVIEW-0460.
- [x] **REVIEW-0459** (0.451.17) — the Fable (xhigh) review of 0.451.11-0.451.16: the low leg decides a
  solid's side (a room the gather point lies in), capOk takes no piece's own faces, the sky pass's marks
  stop early; known-issues REVIEW-0459.
- [x] **REVIEW-0458** (0.451.16) — the Opus (max) review of 0.451.14-0.451.15: the cap closed a room and a
  mover, the bin-centre line crossed a step on a bin's edge, a lost parity test, the sky pass's idle draws;
  known-issues REVIEW-0458.
- [x] **REVIEW-0445B** (0.446.1) — the Opus (max) and Fable (xhigh) reviews of 0.445.4-0.445.9:
  where walks start (tube lights, `-no-env`, open sheets, mixes, strands, the device's cap), the
  legs left unabsorbed (mode C, M's glossy NEE, `-rgb`, a glow seen, a camera in a glass ball,
  `-radcache`, `-herosplit`), flat mirror planes; known-issues REVIEW-0445B.
- [x] **REVIEW-0448C** (0.448.5) — the Opus (xhigh) review of 0.448.4; known-issues REVIEW-0448C.
- [x] **REVIEW-0448B** (0.448.4) — the Opus (max) and Fable (xhigh) reviews of 0.448.1-0.448.3;
  known-issues REVIEW-0448B.
- [x] **REVIEW-0448** (0.448.1) — the Opus (max) and Fable (xhigh) reviews of 0.447.2-0.448.0;
  known-issues REVIEW-0448.
- [x] **BALL-EYE-HALO** (0.448.0) — mode B's glass-sphere connection draws every chain of surface
  events (reflections outside and inside, to 16; 128 since 0.448.1), its rim and its folds
  (known-issues).
- [x] **GPU-SPHERE-CONNECT-SLOW** (0.450.42-0.450.44) — the connection closes on its roots and splats after its
  scan, and the connections are queued into a kernel of their own: 17.5 -> 2.9 s on the outside view at
  5e6 photons (the CPU's 32 threads 11.7); known-issues.
- [x] **SPH-SCAN-FP32** (measured, not taken) — the glass-sphere connection's scan in fp32, its candidates
  refined in fp64: 9.5 -> 9.3 s on the outside view at 20 M photons, 2 %; the splats and the refinement
  hold the FP64 pipe now, not the scan (known-issues GPU-SPHERE-CONNECT-SLOW).
- [x] **MODEB-SPHERE-ROOM** (0.448.1) — the check's depth cap, which mode R counts the ball's events
  against and mode B's connection did not (known-issues).
- [x] **MODEM-BALL-LAMP** (no change) — the lamp's edge pixels' coverage noise at 64 spp, the same
  two seeds' camera samples in every run (known-issues).
- [x] **GPU-TIR-DRIFT** (0.448.2) — on the GPU a ray held inside a glass ball by total internal
  reflection drifted out, its origin pushed inward at each reflection (known-issues).
- [x] **MODEB-DEPTH-CONNECT** (0.448.3) — mode B's specular connections count their vertices against
  -max-bounce (known-issues).
- [x] **REVIEW-0447R** (0.447.2) — the Opus (xhigh) review of 0.447.1's fixes; known-issues REVIEW-0447R.
- [x] **LEG-TRANSMITTANCE** — one call for a leg's whole transmittance (media and its solid's
  absorption) at every connection site, host and device, and a walk's starting stack a required
  argument rather than GiCtx::stk0's pointer (REVIEW-0445B's last two findings).
- [x] **REVIEW-0446** (0.447.1) — the Opus (max) and Fable (xhigh) reviews of 0.446.0-0.447.0;
  known-issues REVIEW-0446.
- [x] **EMIT-TWO-SIDED** (0.447.0) — `emit_two_sided on` for emissive materials (a glowing quad or mesh sheet
  lit both ways), the back face decided by material at the hit's finalizer rather than by triangle,
  so instances take it too; known-issues "a quad's emission is invisible from the side its winding
  faces away from".
- [x] **COINCIDENT-LAMP-FACES** (0.446.0) — `light area { two_sided on }`, and a load-time warning
  for area lights overlapping on one plane; `tools/check_two_sided.py`.
- [x] **GAP-MERGE-RADIUS** — won't-fix, the user's answer (2026-12-13, QUESTIONS 4 (b)). Beside a millimetre
  gap's mouth a merge's disc averages in the gap's trapped light at the default radius (J 2-3.6x mode B): the
  kernel's blur across a 1000x step, a bias that converges as E^(-1/4). `-pmradius` is the workaround.
- [x] **MODEM-GPU-CORNER** (no change) — the corner and `flat`'s red residual were noise: at new
  seeds GPU over CPU mode M reads 1.0001 in red (known-issues).
- [x] **CURVE-GATHER**, mode U's half (VCM-THIN-CURVES) — 0.439.2: mode U merges at no curve
  vertex (`vcmMergeAt` / `dVcmMergeAt`); its coat 2.10 / 2.36 -> 1.000 / 1.014 of mode R.
- [x] **PROBE-PARITY-LIMITS** (reopened at 0.451.16, done 0.451.21) — the non-planar hole (0.451.19, the fan
  cap), a mover asked at its keys (0.451.20), an asset's open piece capped per instance (0.451.21). 0.451.17 (REVIEW-0459): the low leg decides a
  solid's side too, so a room and a mover are capped again. 0.451.14: an open solid taller than the radius, its planar rim closed by
  the face it rests on, is closed there for the probes alone (Tri::solidFace 3/4); was: the footprint probe's
  crossing count misreads a photon-holding open
  surface hovering within the radius, and an open solid taller than it. Closed solids (analytic
  spheres, closed meshes) say their own side (0.434.5, PROBE-SOLID-SIDE); since 0.434.9 so do
  inward-wound meshes and quads closing a box, and open sheets that hold no photon count for
  nothing; since 0.434.10 a closed solid taller than the radius is known from the path to each
  probe's top (PROBE-PATH); since 0.434.11 a closed isosurface says its side too; since 0.434.13 a
  sheet hovering over the floor leaves its floor covered and an open shell's stays a miss (the low
  leg). Left: an open solid taller than the radius.
- [x] **PROBE-UNDERSIDE** (0.434.10) — beside a ball resting on the floor the probe ended on the
  ball's tilted underside, seen from inside, where `-gageom`'s march counts the floor under it. It
  passes that face to the floor now; the diffuse ball's mode S 1.08-1.11 -> 1.00.
- [x] **MODEM-CPU-DARKGLASS-BLUE** (no change) — seeds 1 and 2's noise in mode M and in the mode R
  reference alike (known-issues); check_dark_glass judges six seeds now.
- [x] **MODEM-COMPOTE-NAN** (0.433.1) — the spectral carrier's ratio overflowed a float in the
  device's gather (and mode S's per-pixel copy); the float side now takes ratio / peak.
- [x] **VCOL-BDPT-GPU** (0.433.4) — `DVertex` and `DVcmLV` carry the hit's vertex colour; GPU
  modes D, J and U had read a vertex-coloured sphere near grey.
- [x] **COMPOUND-MERGE-PICK** (0.434.3) — modes U and J's merges took a compound's lobe probability
  twice (a half-weight mix wall 0.71-0.75 of mode R in mode U, 0.63 in mode J); each stored vertex now
  carries the merges' share of it.
- [x] **COMPOUND-DOUBLE-PICK** (0.433.10) — modes M and S took a mix's or a layered coat's lobe
  probability on the photon's side and again on the camera's (a half-weight mix 0.50 of mode R, a
  clearcoat 0.89); found testing the review's coat-coin finding.
- [x] **MODEM-BEAM-CARRIER** (0.433.5) — mode M's beam gather reads its walk's spectral carrier and
  the glass around the segment at each beam's wavelength (fog through tinted glass: R 0.54, G 2.63
  of mode R before).
- [x] **JSPEC-GAPS**' support (0.433.11) — modes J and U divide the merges past a factor that is 0
  somewhere by the share of the camera wavelength's density left open (a fog through a gel read
  0.64 of mode R in mode J, a wall behind one 0.71 in mode U). Left by design: dispersive
  refraction and a real lens keep the camera's direction unless `-jdispall`.
- [x] **MODEM-REDPASS** — not reproduced on 0.433.10 (scenes/_redpass.ftsl recreates it; green
  within 1.4 % of mode R in modes M and J on both backends).
- [x] **FWD-GLOSSY-INDIRECT** — modes A and B splat a rough reflector only where it is seen directly
  (and a layered clearcoat's sheen on neither backend). 0.434.8.
- [x] **LAYERED-BODY-COIN** (0.444.0) — a forward mode weighed a coated body by the photon's coin, at
  the light's angle (5 % on the car paint): closed by LAYERED-MODES (mode B 0.987-1.000 of R now).
- [x] **FWD-SMOOTH-COAT** (0.445.4) — mode B's mirror connections take a smooth coat as a mirror of
  its own reflectance R(theta): the smooth-coat rooms read 0.997-0.999 of R (0.90 before).
- [x] **GLTF-MAP-MEAN-GUTTERS** — the importer's mean metalness and roughness count the atlas's
  gutters.
- [x] **FEATHER-IS-A-THRESHOLD** (0.434.17) — a mesh-bound medium's `feather` shrinks the silhouette
  instead of ramping the density (`tools/check_feather.py`).
- [x] **BLACK-PIXELS-ONCE** (closed 2026-11-13) — one GPU mode-R render's black pixels: not
  reproduced in 24 more runs (28 in all); reopen if seen, with the image.
- [x] **S-IRID-SPHERES** (0.445.1) — no bias: the studies scored two seeds through a `stats()` that
  read only its first two images; over every seed S holds R within 2 sigma. check_rough_irid's
  `stats()` takes every seed, and mode S runs eight.
- [x] **POV-FMOD-INT** (0.445.2) — `f_hex_x` / `f_hex_y` were flat on the GPU (MSVC's host-only
  `fmod<double, int>` in device code); `3.0` takes the double overload on both.
- [x] **SPECGATHER-BIN-RESOLUTION** (0.451.0) — mode M's and mode S's carrier bins split where the scene's
  tables step, bend or leave zero (SpecCells); the ramp's excess was its bend inside bin 11; known-issues.
- [x] **SPPM-SPECTRAL** (0.432.0) — mode S's visible point carries its walk's spectral factors per
  bin (SpecThr), and each gathered photon is weighted at its own wavelength.
- [x] **BIRTH-EMPTY-STACK** (0.445.5) — every light walk starts inside the solids enclosing its
  birth (Scene::birthStack, dBirthStack); `tools/check_birth_stack.py`.
- [x] **SPPM-GPU-LAMP** (no change) — one fluke at seeds 1-8, measured again at the same seeds:
  1.006 +- 0.008 over 16 GPU seeds (known-issues).
- [x] **GPU-U-GLOSSY-SLOW** (0.450.0) — GPU mode U's merges are queued for a warp each
  (VCM-WAVEFRONT): at -pmradius 0.05 62.5 -> 7.4 s (the CPU 9.5), at 640x480 204 -> 50 s;
  `tools/check_vcm_wavefront.py`.
- [x] **VCM-MERGE-LOCALITY** (0.450.1) — the merges read the light vertices in cell order, a copy
  in the light slab's memory (`DVcmGrid::byCell`); bit-identical. On an idle GPU it moved the
  640x480 gather little (44.6 -> 43.8 s), the gather being bound elsewhere (VCM-GATHER-SPILLS).
- [x] **REVIEW-0450** (0.450.1) — the Opus (max) review of 0.450.0: the merge's coat read at the
  walk's hit, waves sized by the last pass's per-block profile (check_vcm_wavefront's sky case), the
  grid's worst kept free beside the queue, the shared helpers; known-issues REVIEW-0450.
- [x] **VCM-GATHER-SPILLS** (0.450.5) — a merge site's lobe (DMergeLobe): the hit and roughness once a
  site, one GGX pair a light direction for its value and both pdfs, the reflectance alone a
  wavelength; byte for byte 0.450.4's images. 640x480 bowl: gather 43.4 -> 15.7 s; Nsight 10.5 -> 1.5
  G local requests, 26.6 -> 15.6 G FP64. Its four pattern readers forced inline, which made mode D
  1.75x faster too (0.450.4 had dGlossyF out of line at 168 registers).
- [x] **REVIEW-0450H** (0.450.18) — the Opus (max) and Fable (xhigh) reviews of 0.450.17: the wavefront
  pool by the batch traced and one list, mode J's plain merge kernel kept, the noise tables in ggx.h's
  layout, the library note's reach and cost; known-issues REVIEW-0450H.
- [x] **REVIEW-0450G** (0.450.17) — the Opus (max) and Fable (xhigh) reviews of 0.450.15-0.450.16:
  `FT_UNIT_INLINE` keyed by the unit again (separate compilation forbids `__CUDA_ARCH__` there),
  renderBdptCuda launching through the route's own kernel pointer, mode J's fallback weighed, the
  wavefront pool counted, the lattice's float rounding, and the gates' and messages' slips;
  known-issues REVIEW-0450G.
- [x] **PREFLIGHT-ROUTE-PLAN** (0.450.16) — the preflight weighs routes, each the kernels its launcher
  will run from the launcher's own decision (render_cuda.h `GpuRoute`); mode P's camera-side layers
  and `-rgb` weighed as they run; known-issues.
- [x] **VCM-SPARSE-LATTICE** (0.450.19) — modes U and J bin their merges in a hashed lattice sized
  from the point count (merge_grid.h), on both devices; the CPU's merges bit-identical to the dense
  lattice's; tools/check_merge_table.py.
- [x] **PM-BUCKET-TWICE** (0.450.21) — mode M's and SPPM's gathers could read a bucket twice when two
  of their cells shared it: the photon map takes merge_grid.h's bucket, host and device.
- [x] **GATHER-BASE-MIRROR-M** — the check's CPU mode M ring was noise at 4 samples: they take 16.
- [x] **MIRROR-BASE-GPU** — not the renderer: the check's mirror ring held the pixels straddling the
  box top's edge (the lamp in the mirror, 14x the floor), whose 16-sample noise 8 seeds did not
  average away; the box rings leave them out (`box_floor`), and the devices agree to 0.1 %.
- [x] **PM-BUILD-NOINIT** (0.450.28) — the photon map's bulk arrays are `ftalloc::BulkVec`s, whose
  resize constructs nothing; known-issues. The entry as logged: the photon map's arrays (`pos`, `photons`, `cie`, the binning's
  destination) are `std::vector`s of types whose members zero themselves, so each resize zero-fills
  on one thread what the next pass overwrites: 0.8 s for the first binning's 7 GB destination and
  0.3 s for the CIE table at 129 M photons. An allocator that leaves elements unconstructed (the
  storage written before it is read) lets the parallel passes take the pages themselves.
- [x] **PM-PROBE-GEOMETRY** (0.450.27) — the radius probe samples the cells the geometry picks (the
  lowest-hashed 4096), not the table's buckets, on every core; check_merge_table renders mode M
  unpinned; known-issues. The entry as logged: mode M's automatic radius samples the map by occupied BUCKET
  (`medianNeighborCount`), so every change to the table's size or hash moves it and every unpinned
  mode M render with it (0.450.23 and 0.450.24 did; `FTRACE_MERGE_TABLE` does, so
  check_merge_table pins the radius). Sample by CELL instead, with a set the geometry alone
  decides -- the cells whose coordinates hash lowest (a bottom-k sample), each represented by its
  lexicographically smallest photon -- which keeps the order-independence `-loadmap` needs and
  drops the table from the radius (the review of 0.450.22-0.450.24).
- [x] **GPU-MERGE-FLOAT-LATTICE** (0.450.22) — the device's merge maps carry their lattice in double
  (`MergeLattice`), as their points were binned; the device probe holds it.
- [x] **REVIEW-0450F** (0.450.15) — the Opus (max) and Fable (xhigh) reviews of 0.450.12-0.450.14, and
  0.450.14's mode-U slowdown (+18 %) found by timing and bisected: one albedo slot, the merge's own
  lobe; the scanner's levels and headers, the gates in CMake, FT_UNIT_INLINE per device pass in
  twelve headers and the POV generators, four more unit-local structs, the lattice shared, the
  library hint everywhere; known-issues REVIEW-0450F.
- [x] **REVIEW-0450E** (0.450.14) — the Opus (max) and Fable (xhigh) reviews of 0.450.10-0.450.11: the
  last unsequenced draws (selW's among them) and a scanner that sees them, modes V and P and the
  meter weighed by the kernels they launch, a flight's posed cameras, one reservation rule, the
  linkage check over every GPU object and twenty more structs unit-local, mode U's lobes shared;
  known-issues REVIEW-0450E.
- [x] **REVIEW-0450D** (0.450.10) — the Opus (max) and Fable (xhigh) reviews of 0.450.7-0.450.9: the
  split's linkage rule (static helpers, tools/check_device_linkage.py in build.bat), the preflight for
  shared flights and the meter, modes A/B/C weighed, mode S charged its session, the M/S deposits and
  mode U's store and cell table kept off the stacks' memory, a composed slot clamped per factor;
  known-issues REVIEW-0450D.
- [x] **REVIEW-0450C** (0.450.9) — the Opus (max) and Fable (xhigh) reviews of 0.450.5-0.450.6: a
  spectral property refused as a scalar map, a slot's pattern composed with its map, tryDevCap's
  growth, the cell table and the store kept off the sort's and the stacks' memory, FTSL.md's map
  rule, stale words; known-issues REVIEW-0450C.
- [x] **REVIEW-0450B** (0.450.6) — the Opus (max) and Fable (xhigh) reviews of 0.450.1-0.450.4: mode U's VRAM preflight,
  the beam seed's draws sequenced, the checks' GPU and history fixes, an empty site skipped first;
  DVertHitState stays 16 B and three of Fable's camera-kernel edits were declined, each breaking the
  device link (GPU-LINK-FRAGILITY); known-issues REVIEW-0450B.
- [x] **VRAM-PREFLIGHT-MS** (0.450.7 mode S, 0.450.8 mode M) — the preflight is a free function
  (`vramPreflight`: the mode, the render's device buffers, the batch's held scene). Mode M asks it
  once in run() for its largest camera's films (`mGpuOk`), and the seven sites that route a mode-M
  camera to the device (the meter, the budget and blur tests, two notes, the shared path) read it.
- [x] **GPU-LINK-FRAGILITY** (0.450.9) — kBdptT (`render_cuda_bdpt.cu`) and kJSurfLightT
  (`render_cuda_jsurf.cu`) compile in units of their own under `-maxrregcount` at their launch
  bounds (168, 128), the device code they share in `render_cuda_dev.cuh` / `render_cuda_dev2.cuh`
  (design.md, Build & release). Under `-rdc` ptxas compiles an out-of-line helper to its own count,
  not its callers' bounds, and an edit anywhere in the one unit -- a host-only one at the end --
  could put one out at 238; now every function in a capped unit fits it (cuobjdump: none over 168).
  Whole-program compilation also linked, but in 77 minutes of ptxas, and no faster. Next: land the
  declined edits (known-issues REVIEW-0450B) and the two below.
- [x] **MERGE-LOBE-SHARED** (0.450.11) — DVertexLobe is the one connectible-BSDF implementation:
  dBsdfF and dBsdfPdf a lobe for one direction, the hair case in it, the glossy reflectance shared
  with dGlossyF (dGlossyR), the hit read at its first need; mode U's camera kernel keeps a camera
  lobe for NEE and every connection, and one a light vertex for its two pdfs (design.md).
- [x] **DVERTHITSTATE-8B** (0.450.32) — the deform barycentrics restored from the vertex's own `vb0q/vb1q`:
  DVertHitState 8 B, DVertex 152 B; no speed moved (register-bound), 35-211 MB of reserved local
  memory freed; known-issues.
- [x] **MERGE-LAZY-TIMING** (no change) — eager against lazy at HEAD, paired: 0.998-1.004 on every mode J
  case; the lazy lobe stays; known-issues.
- [x] **MERGE-HASH-TIMING** (0.450.24) — the hashed merge lattice paired against the dense one on an
  idle machine: no dense case slower by more than GPU U's 1.3 %, the sparse box 5.5x faster on the
  CPU; on the way, modes U and J tag each point's block (the strays out of the counts), exact
  slots, the key forced inline and the radius probe counted in a register; known-issues.
- [x] **PM-BUILD-PARALLEL** (0.450.26) — from a million points the host's binning runs on every core in
  the one-thread sort's order exactly, and the photon map's second binning reuses the first's
  destination; known-issues. The entry as logged: a large photon map is built on one thread: at 129 M photons (mode M,
  _caustic_box at -n 20M) buildAuto's two binnings, probe and CIE pass take about 6.5 s of an 11 s
  map phase whose tracing takes 3.5 s on 32 threads. Each binning zero-fills two fresh scatter
  buffers (7 GB, 0.8 s: Vec3's member initialisers), counts its keys (0.7 s) and scatters (0.75 s
  to 1.25 s) serially, and the second allocates all of it again. Make it parallel and keep its
  order -- keys computed in parallel, then a two-level counting sort (each thread's range split by
  the bucket's high bits, each part sorted on its own), which is the serial sort's order, so no
  render moves -- and let the second binning reuse the first's buffers unfilled. The same helps
  mode U's CPU passes, which bin their light vertices every pass.
- [x] **RNG-ARG-ORDER** (0.450.11) — every call that took two or more RNG draws as arguments (89,
  the renderers' camera, lens and hair draws, the layered body's, the caustic aim's twins, the
  self-tests') draws them first into a declaration list or a braced initializer, which C++
  sequences; hair::sampleWith draws a fiber's four (design.md, "The draws a render takes"). Every
  render's noise realization moved once.
- [x] **VCM-GATHER-DIVERGENCE** (0.450.33) — the queued gather's lanes test their entries, and the warp
  weighs the ones that pass 32 at a time (dSiteListWarp): 16.8 -> 28.5 active lanes, the 640x480
  bowl's gather 11.55 -> 8.49 s, its render 21 % faster; known-issues.
- [x] **REVIEW-0450N** (0.450.35-0.450.36) — the Opus (max) and Fable (xhigh) reviews of 0.450.31-0.450.33;
  known-issues REVIEW-0450N.
- [x] **J-SURF-GATHER-DIVERGENCE** (0.450.37) — mode J's queued surface gather tests a photon a lane and weighs
  32 at a time (dSiteListWarp): at five times the radius its gather 33 % faster, at its own unchanged
  (its sites hold a warp's worth of photons or fewer); known-issues.
- [x] **BUILD-LOCK** — build.bat now and then failed on a locked output (LNK1104 / C1083): the holder is
  LithicBackup's continuous backup copying the tree's fresh files; the local build.bat builds again on a
  held file (twice at most) and ends every failure on `[build] NOT UPDATED`; known-issues BUILD-LOCK.
- [x] **BUILD-PARALLEL** (2026-12-12, at the user's question) — MSBuild ran the 22 OptiX nvcc runs and the 4 CUDA
  units one at a time, and any header change rebuilt all of them: 15.3 min. Ninja, nvcc's depfiles and the OptiX
  programs in a target of their own: a device-header change 2:54, a host header 54 s, nothing 6.4 s (design.md,
  *Every step at once*). What is left: the steps slow each other (some 25 nvcc runs at once on 16 cores), so
  the longest -- render_cuda.cu 2:05, a call graph 1:54, render_cuda_bdpt.cu 1:54 -- are close; the call graphs'
  5 `nvcc -ptx` runs compile the motion modules a second time, to PTX, for their calls -- reading those from the
  OptiX-IR, or building the modules from PTX, would save that work; neither will do (BUILD-GRAPH-PTX).
- [x] **REVIEW-0451** (0.451.1) — the Opus (max) and Fable (xhigh) reviews of 0.451.0; known-issues REVIEW-0451.
- [x] **MODEB-PASSTHROUGH**, the direct legs (0.451.3) — modes A and B's camera legs cross gels and half
  mirrors (camLegThrough / dCamLegThrough); check_passthrough.
- [x] **REVIEW-0457** (0.451.15) — the Opus (max) review of 0.451.12-0.451.13: mode P's specular silhouettes
  from the backward layer, its sky unscaled by the fit, a sun's disc out of the fit by geometry, every camera
  in the far sphere again, the beam gather's carrier at its bins' centres; known-issues REVIEW-0457.
- [x] **REVIEW-0456** (0.451.13) — the Opus (max) review of 0.451.11: mode P's sky the forward layer's again,
  out of the fit (exact, no seam), a sun's disc out of the fit; the far sphere sized by the cameras a run
  renders; known-issues REVIEW-0456.
- [x] **REVIEW-0455** (0.451.11) — the Opus (max) review of 0.451.9-0.451.10 and the Fable (xhigh) review of
  0.451.7-0.451.10: an unbounded density field's far end redone (an exact sphere holding the scene, a coarse
  field outside), mode P's composite over the sky, a gel at a mirror, the walk's budget, one device walk;
  known-issues REVIEW-0455.
- [x] **REVIEW-0454** (0.451.9) — the Opus (max) review of 0.451.7-0.451.8 (Fable's share spent): an unbounded
  density field's far end (UNBOUNDED-FIELD-FAR), a mix's glow, mode P's composite over an unbounded haze,
  the weight map once, wasted work; known-issues REVIEW-0454.
- [x] **REVIEW-0453** (0.451.7) — the Opus (max) and Fable (xhigh) reviews of 0.451.4-0.451.6: instanced gels,
  hide_camera past a gel, mode P's composite sky through fog, unbounded media in the sky pass and mode M,
  one traversal a blocked leg; known-issues REVIEW-0453.
- [x] **REVIEW-0452** (0.451.4) — the Opus (max) and Fable (xhigh) reviews of 0.451.2-0.451.3: mode P's split,
  the device's fiber legs, crossings charged to -max-bounce, the cumulative kCoinRare, `tile_verdict` live where
  either image is lit; known-issues REVIEW-0452.
- [x] **MODEB-PASSTHROUGH, the sky** (0.451.5) — the sky, sun and glows modes A and B see directly, through a gel
  or half mirror (skySeenThroughXYZ); known-issues.
- [x] **MODEB-PASSTHROUGH, compounds** (0.451.8) — a `mix` / `layered` surface whose child is a gel or half
  mirror, on the camera legs and in the sky pass (StraightCross); known-issues.
- [x] **MODEB-PASSTHROUGH, the specular connections** (0.451.10) — their legs (glass sphere, mirrors) through a
  gel or half mirror (legThrough, mirrorSeenThrough); known-issues.
- [x] **SKY-THROUGH-FOG** (0.451.5) — modes A and B showed the sky through a fog undimmed (1.000 where mode R
  and Beer-Lambert read 0.341); known-issues.
- [x] **M-BEAMS-ABSORBER** (0.451.6) — mode M `-beams` dropped a camera ray's extinction through a medium that
  stores no beams (a pure absorber); check_sky_fog; known-issues.
- [x] **HOST-HALFMIRROR-ANALYTIC** (0.451.2) — a coin far rarer at some cell than at its peak turns mode M's
  and S's walk partial (`kCoinRare`): a half mirror falling to 1e-123 read half bright on the CPU; known-issues.
- [x] **SPECGATHER-CELL-CENTROID** (0.451.12) — each carrier cell read at the emission's centroid in it, not its
  middle (a line behind a ramp read 0.83 in modes M and S), and the spectral NEE weighted by each light's own
  emission in a cell (SPECNEE-LINE-LIGHT: a glossy wall under the line read 0.58); known-issues.
- [x] **REVIEW-0464** (0.451.28) — the Opus (xhigh) review of 0.451.27: the fiber table's cache, the device
  code's float log2, the cells' own masses for the support, J and U told of the cuts; known-issues REVIEW-0464.
- [x] **JSPEC-BIN-RESOLUTION** (0.451.27) — the beam gather's carrier and mode J's on the scene's cells too,
  each cell a 16-bit log code on the device (104 B a carrier); check_jfog_glass's `gelkink` (a bend between two
  bins' centres) J 0.84 and M 0.85 of mode R before, 1.00 / 1.00-1.015 now; known-issues.
- [x] **REVIEW-0450R** (0.450.45) — the Opus (max) and Fable (xhigh) reviews of 0.450.43-0.450.44;
  known-issues REVIEW-0450R.
- [x] **REVIEW-0450Q** (0.450.43) — the Opus (max) and Fable (xhigh) reviews of 0.450.42; known-issues REVIEW-0450Q.
- [x] **REVIEW-0450P** (0.450.41) — the Opus (xhigh) review of 0.450.38-0.450.40; known-issues REVIEW-0450P.
- [x] **REVIEW-0450O** (0.450.40) — the Opus (max) and Fable (xhigh) reviews of 0.450.34-0.450.37;
  known-issues REVIEW-0450O.
- [x] **SHADOW-WARNINGS** (0.450.39) — 34 hidden names renamed or removed, 3 dead parameters, the narrowings
  explicit; hiding (C4456-C4459) and C4701 are errors; a full build prints only nvcc's stub's four
  warnings; known-issues.
- [x] **VCM-LOBE-FP32** (0.450.34) — the merges' lobe takes its GGX pair in the device's precision
  (DMergeLobe), connections keep double: the gather's FP64 pipe 69 -> 24 % busy, the 640x480 bowl's
  render 12 % faster, its images double's to 4e-5 a pixel; known-issues.
- [x] **REVIEW-0450-FABLE** (0.450.3) — the Fable (xhigh) review of 0.450.0: the queue sized to its
  smallest wave, mode U in the local-memory preflight, one warp-gather tail, the seed's draws
  sequenced, check_bitid's floor for GPU J and U; known-issues REVIEW-0450-FABLE.
- [x] **LAYERED-FILM-PATTERN** (0.450.2) — a layered coat's `film_thickness_map pattern:` was dropped,
  and a map naming neither a pattern nor a texture loaded; `tools/check_layered_film_map.py`.
- [x] **GPU-DVERTEX-HIT-STATE** (0.450.4) — a GPU connection's rebuilt hit carries the walk's
  time and cavity (DVertHitState): patterns on movers stay put, the cavity is probed once;
  `tools/check_vertex_hit_state.py`.
- [x] **CAMERA-EMPTY-STACK** (0.445.8) — every camera walk starts inside the solids around the eye,
  and every connection leg takes its medium's absorption; `tools/check_camera_in_water.py`.
- [x] **REVIEW-0445** (0.445.6, 0.445.7) — the Opus (max) and Fable (xhigh) reviews of
  2613698..b004c3b: the J/U probe stops on glossy faces (check_merge_glossy), solid faces marked for
  J/U (check_merge_base's tower), roughness patterns reach 2 (check_rough_range), and the cleanups;
  known-issues REVIEW-0445. The lane-0 probes: WARP-PROBES (0.445.9), 2.0-2.2x -> 1.16-1.24x.
- [x] **REVIEW-0449** (0.449.2) — the Fable (xhigh) and Opus (xhigh) reviews of 0.448.6-0.449.1: the
  GRIN rule's gaps, BDPT big-primitive offsets, mode S's coverage argument, sessions' scale (known-issues).
- [x] **REVIEW-0448D** (0.449.1) — the Opus (max) review of 0.448.6-0.448.7: big primitives near the
  origin (check_big_primitive), per-primitive offsets, probe tmins, tool gates (known-issues).
- [x] **CPU-SMALL-IN-BIG** (0.449.6) — a host ray's offset and tmin come from the feature it leaves
  (Scene::hitEps over Hit::size; Ray::tmin carries it): the stubble ball 100x smaller on a 400 m
  ground reads x1.0001 of itself in mode W on the CPU, was x1.129 (check_scale_invariance; known-issues).
- [x] **REVIEW-0449B** (0.449.4) — the Opus (xhigh) review of 0.449.2-0.449.3 (known-issues).
- [x] **ROUTE-TAG-SOLIDS** (0.449.5) — a mode-D camera with objects tagged J merged without the
  solids' sides marked; check_route_tags had failed since 0.445.6 (known-issues).
- [x] **The 0.449 sweep's long checks** — check_ball_images, check_motion, check_rough_irid and
  check_two_sided pass on 0.449.6 (1.6, 1.6, 2.0 and 1.2 hours), run detached from the harness.
- [x] **GRIN-RADIANCE-SCALE** (0.449.0) — radiance over n² along a camera walk's march.
- [x] **GRIN-STRAIGHT-CONNECT** (0.449.0) — no straight connection crosses a bending region; mode R
  matches mode B outside the lens and mode C through it (check_grin_connect).
- [x] **GPU-TMIN-SCALE** (0.448.6) — a device trace's tmin is 32 ulps of its origin, not an absolute
  1e-4; fixed STUBBLE-DEVICE-UNDERSIDE (check_modew_fiber's stubble case).
- [x] **GPU-MINIATURE-SCALE** (0.448.7) — every absolute floor on the device scales with the scene
  (`c_lenScale`); the stubble ball 100x smaller renders at x1.0001 of itself (check_scale_invariance).
- [x] **CPU-MINIATURE-SCALE** (0.448.8) — the host's distances read `Scene::eps` (1e-6 x lenScale);
  the ball 100x smaller reads x1.0022 of itself on the CPU (check_scale_invariance).
- [x] **SPPM-LOWPASS-DEVHOST** (closed 2026-11-13) — mode S's device read check_coat_modes' coated
  balls 16 % bluer than its host at 16 passes: noise in one tile seen through the thin-film bubble;
  sixteen seeds a backend agree within 0.5 sigma.
- [x] **GLTF-ROUGHNESS-MAP** — a glTF roughness is fed to the Phong lobe raw, so imports render
  rougher than glTF means. 0.434.4.
- [x] **"a quad's emission is invisible from the side its winding faces away from"** — done in 0.447.0
  (EMIT-TWO-SIDED, `emit_two_sided on`; check_two_sided).
- [x] **"`curv` reads 0 on an ISOSURFACE"** (0.449.8) — from the field's Hessian, where the material reads it.
- [x] **"`curv` reads 0 in the PREVIEW rasterizer"** (0.449.8) — per pixel from the vertex normals, both previews.
- [x] **"freshly CMake-configured build dirs produce a GPU-silently-dead ftrace.exe"** (0.385.0) —
  the host STL's float `copysign` compiled to a device function returning 0; `build.bat` runs the
  device probe after every build.
- [x] **"Forward modes render ~5% brighter than the backward reference (`R`)"** — re-measured
  2026-11-19: B / R x1.0001, M / R x1.0005; D's 0.2 % is its default 8-bounce depth (x1.0003 at 32).
- [x] **"native `-viewer` Meshes tab ignores a skin's `clamp`/`mirror` wrap mode"** (0.449.12) — a sampler per
  wrap/filter; built, still to be seen in a live viewer.
- [x] **"`settle.drop()` falls back to the surface's TOP PLANE when the footprint 'misses'"** — the piece
  started under its stand; drop() lifts it clear first (check_settle_drop).
- [x] **"an `include`d file's own asset paths resolve through the ROOT scene"** (0.449.11) — beside the included file.
- [x] **"`tools/_gemsweep.py` — `spread` is not resolution-stable"** — metered on a fixed-world cell
  (`GEMCELL`); the orb's caustic reads alike at 480 and 960 px.
- [x] **"`tools/_capchroma.py` scores marble VEINS as a caustic"** — meters over the frame's albedo
  and position passes; refuses a textured cap without them.
- [x] **"`python -m loom.viewer` prints a runpy double-import RuntimeWarning"** (cosmetic): the
  package re-exports the viewer and anim names lazily.
#### (TODO.md) 4.3 Estimator approximations and accuracy debt

- [x] **UPBP-BEAM-RADIUS** (0.434.0) — mode J's beam kernel shrinks per light-side epoch under
  -vcmalpha (_fog_cornell -0.70 % of mode D fixed, -0.43 % at 256 epochs, -0.07 % per sample).
- [x] **J-FOG-REALCAM**, what is left — CPU mode J read realcam's fog below GPU mode J: its counted
  epochs are a third of the GPU's, its kernel shrinks less; at equal epochs they agree (2026-11-12).
- [x] **UPBP-W-CHROMATIC** (0.434.19) — in a chromatic medium a beam merge's weight mixed two
  wavelengths and the frame tilted in colour (`tools/check_jchroma.py`).
- [x] **UPBP-W-RAINBOW** — the same mix in a rainbow-phase medium, through the camera side's phase
  densities: measured at +0.05-0.07 % of the frame, too small to fix.
- [x] **P-HEROSPLIT-FIRST** (0.439.4) — blurred mode P under `-herosplit` filed a sample by the hero's first
  event alone.
- [x] **ROUGH-IRID-AIR** (0.439.6) — a rough interference reflector always interfered against air.
- [x] **J-FIELD-SLOW's 2 000-beam brightness** — not a bias: with eight seeds an arm, disjoint
  across arms (`scraps/probe/biascheck.py`, 0.435.1, 1024 spp), `_fog_thick`'s mean against the
  mode D reference is 0.998 +- 0.018 at 250 beams, 0.990 +- 0.007 at 1000, 0.994 +- 0.013 at
  2000, 1.000 +- 0.011 at 4000, 0.990 +- 0.008 under the knee rule and 0.999 +- 0.002 with no
  beams. The 0.434.39 reading shared its seeds between arms.
- [x] **HAZE-BLUR-INVERSE-TR** (0.436.4: the Poisson estimator, `invTransmittancePoisson` and its
  device twin; `-checksunleg`) — HAZE-BLUR-DOMAIN's remaining approximation: where a blur's sun
  subpath begins further out than the NEE leg reaches (a mover outside the instant's disc), the
  first leg's factor is the INVERSE of a transmittance, exact in a homogeneous haze but taken by
  the deterministic quadrature (trDetMedium) in a density field, so biased by the quadrature's
  error. Known-issues calls it undrawable unbiased; it is not: the Poisson estimator,
  exp(tau) = E[e^lambda * prod_{i<=K} tau_i / lambda] with K ~ Poisson(lambda) and tau_i
  independent unbiased estimates of the optical depth (each >= 0 here, so the estimate stays
  positive), is unbiased, its variance moderate for lambda near tau. Host `sunLegFactor` and
  device `dSunLegFactor`; check_haze_domain's `farfield` is the test. Watch: on 0.434.41, six GPU
  seeds each, farfield's haze read mode D 0.9976 +- 0.0031 of R but mode J 0.9895 +- 0.0058 (the
  ball 0.999 and 0.997) -- within J's noise, but recheck J there with more seeds when this is
  worked.
- [x] **"BDPT connection edges through colored glass are not absorption-weighted"**, and mode U's
  connections (0.445.8, with CAMERA-EMPTY-STACK: every connection leg takes its medium's absorption).
#### (TODO.md) 4.4 Tech debt

- [x] **CPU-ONLY-BUILD** — a build without CUDA did not compile (`main.cpp` named device-only types
  outside `#ifdef HAVE_CUDA`). The two device headers are included in every build now.
- [x] **J-CPU-NONDET** (0.434.21) — CPU mode J rendered a heterogeneous medium 2 % differently run
  to run: its epochs ended on the clock; they end on work counts now.
- [x] **MODEM-CPU-NONDET** (0.434.23) — CPU mode M's light-side refresh ended on the clock, and its
  camera pass stratified wavelengths per clock-sized call; both deterministic now. 0.434.24: the
  wavelengths follow a golden-ratio sequence by absolute sample, which no resume or stop tilts.
- [x] **GLOSSY-SAMPLE-SITES** — the interference factor is applied by hand at every glossy sampler.
  Done 2026-11-06: one draw helper per backend carries it.
- [x] **REMAP0-IMPOSSIBLE** (0.439.7) — the MIS sums read a zero density as a delta's, whatever
  made it zero (only the sun's was special-cased).
- [x] **GPU-STACK-DRIFT** (0.450.17) — `--split-compile` made the device build nondeterministic (mode D 11 %
  between two builds of one source); dropped: repeatable builds, R/D/U 12-24 % faster.
- [x] **J-NOSPLIT** (0.450.31) — not inlining: the L1. Every route kernel but mode D's prefers the
  largest L1 (`preferL1`): mode J through a medium 36 % faster, mode R 17 %, the rest unchanged; known-issues.
- [x] **REVIEW-0450M** (0.450.30) — the Opus (max) and Fable (xhigh) reviews of 0.450.29: `-t` read
  before the load and held by every threaded build, the CIE table in the scratch's storage, one
  joined releaser thread, BandPool exceptions rethrown, a test of every table entry; known-issues.
- [x] **REVIEW-0450L** (0.450.29) — the Opus (max) and Fable (xhigh) reviews of 8851601..0.450.28: the
  radius probe's upside-down heap and the binning scratch never freed (both this batch's), a test
  that holds the probe's sample itself, parallel.h's passes exception-safe and held to `-t`, the
  photon map's table unfilled; known-issues.
- [x] **REVIEW-0450K** (0.450.25) — the Opus (max) and Fable (xhigh) reviews of 0.450.22-0.450.24: mode
  U's budget counting its table and tags, SurfMap's accounting, the capped site count, a bin with no
  copy of its table, the host's 27 keys in the caller's array (a shared device tag filter measured
  and declined: GPU U 20 % slower); known-issues.
- [x] **REVIEW-0450I** (0.450.20) — the Opus (max) and Fable (xhigh) reviews of SLAB-DDA-COPIES: the
  volume caches' clips, a NaN-safe and monotone walk, `-checkcellwalk`, one fire pdf integral; known-issues.
- [x] **SLAB-DDA-COPIES** — the box clip and the grid walk were written out several times: one
  `cell_walk.h` for host and device (eight clips, six walks), renders byte-identical.
- [x] **GMIS-NULL-BY-HAND** (0.450.15) — one pass-through restore a walk: the scalar walks' interaction
  functions, one `passedThrough` per hero loop (the device's three sites folded), each mode-M walk's
  coverage test; the clear-on-real-vertex inversion declined (known-issues).
- [x] **"mode `U` (VCM) still uses a dense cell grid with the same `(int)(nCells + 1)` overflow"**
  (0.450.12) — the device capped since 0.381.7; the host's VcmGrid takes the same cap now (a fine
  radius over a large box had CPU mode U exit 1 silently); tools/check_vcm_grid_cap.py.
- [x] **RASTER-GPU-ISO-FLAT** (0.449.9) — `-raster-gpu` resolves pattern-driven mixes and reflect patterns.
- [x] ~~**BUILD-GRAPH-PTX**~~ (known-issues, declined) — the OptiX call graphs compile each family's programs for
  motion a second time, to PTX. Modules built from PTX would make one compile of the two, but OptiX renders them
  wrong (the single-wavelength photon walk 40 % dark); the call graph from the OptiX-IR needs an undocumented
  format read.
#### (TODO.md) 4.5 Performance

- [x] **BLUR-EPOCH-COST** (0.434.12) — a blurred clock epoch of mode M or J rebuilt its whole
  light side every 4 samples; it draws what its light side can afford against its gather now, the
  caustic neighbour count scaled with it.
- [x] **J-FIELD-SLOW** (0.434.33-0.435.0) — mode J in an unbounded density field: the wavefront
  no longer spills, the beams end at the scene's beam domain, and the default map is a fixed 1000
  beams (`-jbeams`), the knee rule trailing it 1.5-3.5x on the fog scenes.
- [x] **J-AUTO-PROBE** (done, 0.436.8: camera rays where a medium is unbounded, which lands an
  unbounded haze's `auto` on the fixed map; known-issues has the measurements) — what is left of
  J-FIELD-SLOW under `-jbeams auto`: `probeGatherCount`'s
  random chords of the beams' box gather 32 beams where a camera segment in an unbounded haze
  gathers far more, so the knee overshoots. A probe drawn as the camera draws its rays would say
  whether `auto` can land where the fixed map does; measure with the beam domain's scale (and
  whether the domain should hold the camera), on `scraps/probe/sweep4.sh`'s scenes. (Every
  campaign scene's camera sits inside its domain, so that last question did not arise.)
- [x] **RT-STACK** (GPU-RT-CORES' first step; order 29; 0.453.2-0.453.4) — mode R's OptiX stack 70.0 ->
  20.5 KB a thread (13.8 -> 4.0 GB over the card's threads), under the CUDA kernel's 23 KB; 30.6 KB under
  `-herosplit`. The pattern VM's environment was a 456-byte copy at every pattern site, each inlined site a
  slot of its own (now the scene's, by reference); the record sampler kept arrays of every stop (a window of
  four, which also fixed RECORD-SMOOTH-64); the split loops' nesting is sized only for a render that
  splits. Every GPU mode 0-8 % faster besides (the CUDA kernels shed the same copies). The premise was
  half right: below the card's memory the stack's size costs ~3 %, past it the render pages (3.7x slower
  at 90 KB), so it decided which scenes fit, not the shading's speed -- that is RT-SHADE.
- [x] ~~**RT-SPLIT-FLAT** (order 29b)~~ — declined, 2026-12-07. The sub-paths' starts (~200 bytes each, up
  to three: origin, direction, medium stack, wavelength, weights, the glossy record, the gather context) must
  outlive the split loop, so they would live in `bkRadianceHero`'s frame -- inlined into the raygen, on every
  chain: +0.7 KB (3 %) on every render to take 10 KB off a `-herosplit` render, which since REVIEW-0453S is the
  only one that pays the nesting (`prepare` sizes a render that cannot split without it). A per-thread buffer
  in global memory instead would have to reach both kBackward and the raygen, more plumbing than the
  stack-sizing it would retire; and in the CUDA build the nesting is ~1.8 KB of kBackward's 19.5. Revisit if
  `-herosplit` becomes a default, or mode W moves to the RT cores (it forces the split). The original plan:
  under `-herosplit` a hero bundle that splits at a dispersive vertex
  runs each secondary's sub-path as `bkRadianceHeroLoop<false>` inside the split loop's own frame, the deepest
  chain on the RT cores (30.6 KB a thread against 20.5) and in kBackward. The split could instead record each
  sub-path's start (its interaction done, as now) and leave it to `bkRadianceHero`, which already runs the
  start-of-path split as siblings, to run after the hero: no loop nested in a loop, one stack for every render,
  and the stack's two sizes, the launch flag and the trap gone. Keep: each wavelength's radiance in its own
  slot, the first-event slots (`dFirstSecSlot`), the pass-through refund, GiDepth inherited; check_rtcores'
  split case and a -herosplit CPU/GPU comparison as the measure (the order of the random numbers changes).
- [x] **RT-SHADE** (order 29c; 0.453.7-0.453.9) — the local memory had streamed to DRAM (3.3 GB written in an
  8.6 ms launch): the register budget (176 against OptiX's 128) took 13-23 % off the four RT-core scenes
  measured, and inlining what the walks call at every vertex (each direct call saved the caller's live
  registers through local memory) 25-57 % more; rtbench_meshes 3.16x the CUDA walk (1.85x at 0.453.1), the
  stack 12.8 KB, the module ~130 s to compile. Left (known-issues, GPU-RT-CORES): the walks' own frames, and
  divergence (~10 of 32 lanes). Was: mode R on the RT cores is 2x the CUDA walk where the walk is 85 % of the
  CUDA kernel's time. Nsight Compute on the OptiX launch (before RT-STACK): 72 % of stalls wait on memory,
  22 % on instruction fetch (22 k instructions in one radiance loop, a direct call per NEE or interaction),
  ~17 % call and convergence overhead, ~13 % local loads and stores. Profile again on 0.453.4, then: the
  common path's programs fused (a diffuse vertex's NEE inline in the loop), the scene's data through the
  read-only path, fewer by-value structs across direct calls; each step timed paired, check_rtcores passing.
- [x] **RT-MODES** (order 30; 0.458.0-0.468.0, every stage below done) — the other modes' kernels as raygens, as kBackward's is (design.md, *The OptiX
  render build*): M first (its photon pass and its gather; gallery_rain's flyby is mode M), then D and J
  (BDPT's heavier call tree), U, S and B. Each needs its own direct-callable list and stack; the footprint
  walk (`dForEachCrossing`, modes M and S) an any-hit program enumerating faces.
  Measured 2026-12-08 (Nsight Compute, one kTrace launch of mode M on rtbench_meshes): the walks are most of
  it -- the box test, closestHit's loop, the triangle test and the vector arithmetic inlined into them; the
  aimed caustic cones ~6 %. The plan, stage by stage, each its own commit and check:
  1. Program families: optix_render_dev.cu compiled per family (FT_OT_FAMILY: backward, forward) and
     variant (still, motion), each family its own raygens, direct-callable list and call graph, its module
     compiled only when a render first wants it -- mode R's compile stays what it is.
  2. kTrace's body shared (as bkSamples is): the CUDA kernel's and `__raygen__forward`'s, thread g of G; the
     photon walks (the scalar one, traceHeroPhoton) as direct callables, shadeStep inlined into them.
  3. launchForward on the RT cores for the photon passes without cameras (modes M and S: nCam 0), one
     decision as mode R's (forwardOnRtCores, the VRAM preflight's route asking it); the megakernel route
     alone (the wavefront backend stays CUDA). Refused first: a moving camera (DCamSet's per-thread copies
     read threadIdx, which OptiX inlines everywhere), pass-through surfaces (the camera legs' walk), GRIN,
     `cavity`.
  4. check_rtcores' forward cases (the photon map and the image, RT cores against CUDA), timings.
  Stages 1-4 done (0.458.0; design.md, *The photon passes*): the photon pass 5.7x the CUDA kernel's speed on
  rtbench_meshes, mode S's 4.6x, gallery_rain's 1.6x. The camera splats became direct callables (inlined at
  a dozen sites they made the walks 15.8 M PTX lines), the specular splat compiled out.
  5. kGather on the RT cores (mode M's camera side: 469 ms of a gallery_rain frame at 1 spp, to the photon
     pass's 276), with the footprint walk (`dForEachCrossing`) as an any-hit program enumerating faces; mode
     S's visible points and gathers. Measured 2026-12-08 (Nsight Compute, one kGather launch on gallery_rain,
     by compiled function): traversal ~14 % (closestHit, shadowTransmittance), the footprint walk ~17 %
     (dForEachCrossing under dWalkSegment, dFaceKindsAt, dCoverageProbe), pattern and isosurface-field
     evaluation ~25 % (which stays on the shader cores) -- so ~1.3-1.5x there, more on a mesh scene. The
     gather reads two device globals the OptiX unit must provide or take through its launch (g_dGatherStop,
     the retire counter).
     5a done (0.459.0): kGather on the RT cores, a third family; 1.57x on gallery_rain, 1.47x on
     rtbench_meshes. On rtbench_meshes the footprint walk was a third of the CUDA gather -- about half of the
     OptiX one, still walking the CUDA tree in software.
     5b done (0.460.0; design.md, *The footprint's crossing queries*): the footprint walk's two queries on the
     RT cores (dWalkSegment's nearest face light does not pass; dFaceKindsAt's every face within a tie,
     counted by any-hit programs into the payload); with the coverage a direct callable (0.460.1), the
     gather 2.61x the CUDA kernel on gallery_rain, 1.72x on rtbench_meshes.
     5c done (0.461.0; design.md, *Mode S's visible points and gathers*): kSppmVisiblePoint and kSppmGather
     as the gather family's raygens; on rtbench_meshes the visible points 3.7x, the gathers 1.33x (their
     photon density loop stays on the shader cores), the session's kernels 2.3x with its photon passes.
  6. The camera connections (modes A, B, C: nCam > 0): the splats are programs already; the specular splat
     (the glass spheres' and mirrors' images, 0.7 M PTX lines inlined) needs another shape -- kSphConnect's
     queue for every connection, say -- and a moving camera's posed copies read threadIdx.
     6a done (0.462.0; design.md, *The camera passes*): modes A, B and C on the RT cores where no camera moves,
     no beams are gathered by cameras and mode B has nothing to connect through; mode B on rtbench_meshes 4.9x.
     6b done (0.463.0-0.465.0): a moving camera's posed copies by the launch index (the raygen's own offset copy
     of the set), the cameras' beam gather (0.463.0); the camera legs' pass-through walk (a gel, a half mirror),
     0.464.0, and in a moving scene too, 0.464.2 (the movers' program: a mover of one material its own test's, a
     moving instance's crossings each its own); mode B's specular splat, 0.465.0 (design.md, *The camera
     passes*): every connection -- a glass sphere's, a mirror sphere's, a plane's -- queued for kSphConnect after
     each launch, a wave whose queue turned requests away traced again for them (its photons alone, seeded per
     photon, their splats muted). Its body compiled into the programs instead was measured 2026-12-09: 266 k PTX
     lines against 210 k, which OptiX compiled single-threaded for over 15 minutes (the programs without it:
     ~20 s).
  7. Modes D, J and U, the bidirectional ones: kBdptT's body (render_cuda_bdpt.cu, a unit of its own for its
     register cap) as a fourth family's raygen, `__raygen__bdpt`, the same samples as the CUDA kernel's thread g
     of G. Its vertex stacks are the thread's (~8 KB at BDPT_MAXDEPTH, more at BDPT_DEEPDEPTH), so the frames and
     the stack OptiX reserves are measured first, and the walks and the connection loop are direct callables
     as the other families' are; the connections' shadow rays are any-hit queries.
     7a. Mode D (MERGE false): the scalar and the hero variants, both depths.
     7a done (0.466.0; design.md, *Mode D's samples*): kBdptT's work is render_cuda_bdpt.cuh's `bdSamples`, the
     CUDA kernel's and `__raygen__bdpt`'s; each instantiation's `bdSample` a direct callable (its frame the
     vertex stacks, the connections inlined), the subpaths' walk one more; the deep stacks' frames only in a deep
     render's stack. 3.0x the CUDA kernel on the glass box, 2.6x on rtbench_meshes. The stratified waves are
     mode J's (MERGE), so they go with 7b.
     7b. Mode J (MERGE true): the beam and surface merges, kJSurfLightT's light side. What it needs beside
     7a's: the MERGE instantiations as programs (NS 0 alone, both depths; STRAT is the loop's, so the raygen
     picks it); the merge constants in the launch (c_jSpecOn, c_jChroma, c_route*, and c_surfTap or a refusal of
     -checkjsurfw), and the work count (g_dWork, dAddWork's blockIdx) through a pointer the launch carries; the
     queues (DWfQueue, DSurfQueue) written as the CUDA kernel writes them, kWfBeamHits, kWfBeamEval and
     kWfSurfGather staying CUDA's; the point merges' footprint (dSurfFootprint: dCoverageProbe's crossing
     queries) a direct callable, and the family answering crossing queries (FT_OT_FAMILY_CROSSINGS); then
     kJSurfLightT as a raygen of its own.
     7b's camera samples done (0.467.0; design.md, *Mode J's samples*): bdSampleJ and bdSampleJDeep callables,
     the merge constants and the work count in DBdptKnobs, the maps and queues behind the launch's pointers, the
     footprint a callable; the queues' kernels and kJSurfLightT stay CUDA's. On the way: every launch reserves
     its module's largest frame beside its stack, which nothing weighed (known-issues RT-STACK-BASE: counted now;
     deep mode J steps down to CUDA on a 24 GB card).
     7b2 done (0.467.3): BDPT's modules split by reach (RT-STACK-BASE): mode D on the box 7.5 GB, not 15.1.
     7b3 done (0.467.7; design.md, *Mode J's samples*): kJSurfLightT's loop shared with `__raygen__jsLight`
     (jsLightSamples, jsLightPath a callable at each depth, its frame the vertex stack); the routes' first maps
     agree to a few photons at one seed (check_rtcores). 64 spp at 320x180 on an RTX 4090: the glass box 2.01 s
     against 2.21, rtbench_meshes 7.77 against 8.02. Mode J's larger costs are not the RT cores': the queued
     surface gather (kWfSurfGather, 4.1 s of rtbench_meshes' render on either route; a hash-grid walk, no rays)
     and the host's work between the epochs, of which the buffers each epoch made and freed are gone
     (J-EPOCH-HOST, 0.467.5-0.467.6: the box 2.30 s against 3.04).
     7c done (0.468.0; design.md, *Mode U's passes*): the VCM family, its light pass a raygen's work and its
     camera paths a callable's (inlined into a raygen they ran 1.5x the CUDA kernel's time); the merges'
     gather stays CUDA's. 64 spp at 320x180: the glass box 1.67 s against 2.51, rtbench_meshes 5.27 against
     6.72.
     Each its check_rtcores cases (the box, fog, glass, motion) and timings.
- [x] **RT-SCENES** (order 31) — what sent a scene to the CUDA walk: done with mode W (0.472.0: its gathers and
  their rays' walks direct callables at reach GI; design.md *Mode W*). Before it: spheres and isosurfaces
  (0.454.0), curves and hair
  (0.455.0) -- custom primitives running the CUDA walk's own intersectors -- camera-hidden and
  light-passing materials (0.456.0: an any-hit program on the hidden triangles' own record), and motion
  (0.457.0: the movers in a geometry of their own, tested by the CUDA walk's timed intersectors).
  `cavity` done (0.470.0; design.md, *`cavity`*), as planned: the probe traces from inside pattern evaluation,
  so a lazy fill there makes OptiX copy every shading helper into each walk. Instead the OptiX build fills
  `DHit::cavity` where a walk gets its hit: closestHit, after dFinishHit, calls a direct callable that runs dCavityAt where the hit's material
  reads cavity. closestHit traces already, so it is inlined already and a direct call adds no copying. A new
  reach bit keeps that callable's frame out of every stack but a cavity scene's. The audit of what else reaches
  dPatternScalarAt, with what hit:
  * light samples read their emission pattern with cavity 0 (dEmitterPatMulAt), as the host does;
  * vertex records carry the walk's reading (DVertex::cavity);
  * a composite material reads cavity where a layer does (the lifted Material::readsCavity), and its hits are
    filled so: a straight crossing of a mix reads every layer's transmission at once, which a fill at the
    layer a compound picks (0.470.1) missed (0.471.1);
  * a Glow emitter's sample point (dGlowSamplePoint) is a hit no walk made: its emission pattern reading cavity
    keeps the scene off (supports), as filling it there would force the out-of-line sampler inline everywhere;
    a soft fibre's opacity pattern, read in the intersection program, likewise;
  * the specular connections' hits are kSphConnect's, a CUDA kernel's, which fills cavity lazily as it does now.
  dCavityOf in the OptiX build then reads the filled value; one unfilled (a path the audit missed) reads 0 and
  raises the launch's fault, and the host stops the render saying so (0.470.1: a trap would have ended the
  process unexplained). Only a pattern that reads cavity asks for it (DPattern::readsCavity, 0.470.1).
  check_rtcores gets a cavity scene in each family's modes, and a mix whose minor layer reads it.
  GRIN done (0.471.0; design.md, *GRIN*): the march (dGrinMarch), which traces a ray a step, a direct callable of
  each family whose walks bend rays (bkGrin, fwGrin, gaGrin) at a reach of its own; modes D, J and U refuse GRIN
  on every device. check_rtcores' GRIN ball, clear and a haze, in modes R, M, S and B: mode R 2x the CUDA walk.
- [x] **RT-MOTION-NATIVE** (0.469.0) — the RT cores' moving triangles, instances and deforming meshes on OptiX's
  own motion (known-issues RT-MOTION-LIGHTS, DONE). The planned design -- a 2-key transform an interval between
  a set's keys, each vanishing outside it -- would have had a ray through a spinning group (up to 1025 keys) visit
  every interval's transform, as their boxes all overlap. Built instead: a set is one matrix motion transform
  whose evenly spaced keys are its poses on the coarsest even grid holding every key time (optix_trace.cpp
  evenSteps), exact, as the set moves linearly between grid times; over the set's instant geometry AS, or an
  instance AS of its own holding its deforming meshes' motion GASes and its moving instances. Every set in
  check_motion's scenes finds a grid (513 keys at most); a set that does not stays a mover, said once a build.
  design.md *Motion* (GPU-RT-CORES) has it.
- [x] **RT-CURVES** (declined, 2026-12-12) — hair through OptiX's built-in curves
  (`OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR`) instead of our intersection program. Built and measured (the local branch
  `rt-curves-prototype` holds it, with the experiments' scripts): the still segments on OptiX's curves, OptiX's
  test choosing the segment and ours making the hit's record, `curveTmin`, the camera-hidden, the crossing
  queries and the soft fibres in an any-hit program. On the RTX 4090 (mode R, 640x360) 10-11 % faster on
  hair_basics and fur_basics, gallery_rain the same, nothing lost without curves -- but biased against the CUDA
  walk: +0.07..0.09 % light in check_rtcores' hair cases, +0.19 % (5 standard errors) in the new `far` case
  100 m out, 1-3 % where rays run along the strands. OptiX's test misses hits ours makes on rays near a
  segment's axis (end-on fibres, now check_rtcores' `endon` case: 1.4 % more light through a single 1 m
  segment), and culls the exit of a ray starting inside a curve, which crossing strands make common and which
  cannot be turned off. Confirming each candidate with our test from inflated radii cured the end-on fibres
  but not the coat (+0.09 % near, +0.43 % far, the inflation reordering hits) and kept 2.5-6.5 % of the gain.
  Worth trying again only on hardware that tests swept spheres itself (the RTX 50 series, understood but
  unverified), and then measured the same way: check_rtcores' hair cases (`far` among them) and its `endon`
  case, all on main.
- [x] **DSCENE-GRID-CONSTANT** (0.452.2) — every kernel copied `DScene` to each thread's stack: it takes
  it `const __grid_constant__` now; J, S, U and M 5-8 % faster, R and D 2-4 % (tools/time_gpu_modes.py).
- [x] **JSPEC-CARRIER-SIZE** (0.451.27) — every mode-J GPU thread reserves a 120-byte spectral carrier per
  segment and per eye vertex, chromatic scene or not: VRAM (~0.5 GB, ~3.2 GB on the deep kernel),
  not speed. The slow camera pass measured against it was the MIS weights' per-connection
  transmittances, computed once a sample since 0.436.5 (known-issues). Left: the template
  parameter that sizes the carrier to nothing in an achromatic render costs two more variants of
  the largest kernel -- decided (1) (4.1), with (2)'s half-precision bins kept for if VRAM gets
  tight. Done as (2) with JSPEC-BIN-RESOLUTION: 16-bit log codes, 104 B a carrier.
- [x] **RADCACHE-BATCHES** — 0.439.3: the cache advances at its own schedule's boundaries over
  absolute samples, its merge canonical; the chunks follow the clock, and the image is the same
  at any thread count, chunking or stop and resume (`tools/check_radcache_det.py`).
- [x] **BEAMEPOCHS-CHUNK-PIN** — `-beamepochs` pinned the GPU chunks to 1 spp, which cost a cheap
  scene. Done, 0.438.2: the surface realizations follow sample blocks, one a sample under the flag,
  and the chunks stay on the clock.
- [x] **J-FIELD-SLOW's "A `-time` budget cannot end a GPU chunk"** — a GPU mode D/J chunk is at least
  one sample of the whole frame and the budget is read between chunks, so a slow sample overran it
  (the field at 512x384 ran one chunk over 55 minutes against `-time 120`). Done, 0.436.6: the
  budget's deadline cuts the chunk in flight once the film holds a sample (known-issues says why
  the part-sample chunk proposed here was not the fix).
- [x] **J-FIELD-SLOW's resume passes re-walk from the root** — closed by measurement, 2026-11-10
  (0.436.3): across `_fog_cornell`, `_fog_thick`, the still haze, the density field and `_slab_ss`,
  each at 128x96 and 512x384 under the fixed map and the knee rule (20 s each), and `gallery_rain`
  at 640x360 (120 s), one render took one resume pass (`_fog_cornell`, knee rule, 512x384: 67 942
  segments, well under a second); the beam domain and the smaller maps ended the overflows, so the
  saved-stack resume would not repay its code. Was: a segment the full hit queue turned
  away is walked again from the beam tree's root in a resume pass (~0.8 s a pass on the field; at
  96x72 every one of its 51 waves overflowed once). Saving each deferred segment's traversal stack
  in a double-buffered side store, the re-walk kept as the fallback when it fills, removes that.
  After the beam-map fixes (0.434.40's domain, 0.435.0's `-jbeams`), measure overflow on the
  reference scenes and build it if any still overflow.
- [x] **"`-mode W` inherits mode R's `-spp 256` default"** (0.449.7) — mode W defaults to 16.
#### (TODO.md) 4.6 Missing features and scoped follow-ups

- [x] **DEFORM-LIMITS** (0.440.0) — a dynamic elastic had to be first in its mesh's stack.
- [x] **An emissive `quad` / isosurface / CSG solid glows but does not illuminate** — done,
  0.442.0: every emissive surface gets an emitter at load (an isosurface's sampled by the lines
  through its box), `glow_only on` keeps one a glow that lights nothing (GLOW-LIGHT-MODES).
- [x] **KEYFRAME-CURVES** — folded into FTSL-TIME (36 (c)), the user's answer (2026-12-13, QUESTIONS 10):
  smooth curves become FTSL functions of `t` for any number, so the `_at` tracks need no curves of their own.
#### (TODO.md) 4.7 Bookkeeping: entries whose heading still says OPEN for finished work

- [x] Both **`camera_curve` frame-range** entries in "Open bugs" — `-frames A B` shipped in 0.337.0.
- [x] **"`-savemap` / `-loadmap` are silently ignored on the CPU"** — `photonmap_io.h` serves both.
- [x] **"an emissive mesh that is not PLANAR is silently re-oriented OUTWARD"** — its own body says
  FIXED (0.338.0, `emit_orient`).
- [x] **VOLCACHE** (2026-09-06) — the deposit split shipped in 0.300.0.
- [x] **"a mesh area light is sampled UNIFORMLY BY AREA"** — the penalty no longer reproduces; the
  emitter-level tree shipped in 0.270.0; measured ~1 % at 90 % waste, retitled not worth the fix.
- [x] **BVH-BUILD** — its heading says not worth parallelising; its body says done in 0.292.0.
- [x] **UPBP-CONV** (claims overturned), **FURDIM** (dissolved), and the **PLANNED UPBP** entry (first
  half done in 0.214.0 — check what is left of the second).

## Recently finished (one line each; measurements in `known-issues.md`, architecture in `design.md`)

- **The tone shoulder (0.475.0).** A k = 0.9 highlight roll-off at all four tone sites, hue kept;
  `film { shoulder <k|off> }` per camera, `-shoulder` over all. `tools/check_shoulder.py`.
- **FTSL-ARRAY-COMMA (0.475.1).** Commas in an inline array literal and a bracketed `data` take the
  value syntax's rule, as loom's `Grid` text does. `tools/check_array_commas.py`.
- **LOOM-FN-TABLES (loom, de3b917).** One table of FTSL's functions for loom's text values and its
  numpy fields, `loom/ftslmath.py`, each form held to the other edge by edge.
- **LOOM-GRID-STRING (loom, 2026-12-13).** `Grid("[[a  b*2  3] [4  sin(t)  6]]")`, `expr`, `arr`: FTSL's array
  spelling in loom, its entries expressions building Signal nodes, parsed by FTSL's own grammar, never `eval()`.
- **A1 — the coat's exit interface (v0.323.0).** A coated body's albedo becomes
  `a(1-F_dr)/(1-a F_dr)`, so a coated colour deepens like varnish instead of being washed out.
  White body 0.9998 vs 1.0000 predicted; grey 0.5 -> 0.3159 vs 0.3159. `tools/furnace_rig.py`.
- **A2 — absorption in the coat layer (v0.324.0).** New FTSL `coat { absorb <spd> depth <m> }`;
  Beer-Lambert in, out, and on every internal round trip. Measured 0.3475 vs 0.3476 analytic.
  Also fixed a host/device disagreement shipped in 0.323.0 (glossy body under a coat, ~1.6x) by
  giving the coat exactly one funnel.
- **B — mode M mis-coloured coloured speculars (v0.321.0).**
- **C — mode M mis-rendered coloured media (v0.322.0).** 113 % channel spread -> 1.0 %.
- **VOLCACHE deposit split — BUILT AND MEASURED (v0.300.0)**, 64 % faster and energy-correct.
  *Not outstanding.*
- **GPU-VARIANCE — ROOT CAUSE FOUND AND PROVEN (v0.300.2):** the two backends average a different
  number of light-side realizations at the same spp. Not a noisier deposit. *Not outstanding.*
- **GPU-BEAM-TAIL — CLOSED (2026-09-14)** as a narrow edge case: needs `-beams` *and* `sigma_t`
  between 6 and 20, one scene in the repo. *Not outstanding.*
