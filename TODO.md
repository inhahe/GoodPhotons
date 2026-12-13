# TODO — in flight

Live working plan: only what is still to do. Each item says what, why, and where it stands, so an
interruption costs the work in progress and not the plan. **Finished work moves to
`TODO-completed.md`** (verbatim, with its reasoning); its measurements stay in `known-issues.md` and
its architecture in `design.md`.

**Read `TODO-completed.md`'s "Recently finished" list before starting anything.** On 2026-09-17 I
reported VOLCACHE's deposit split, GPU-VARIANCE and GPU-BEAM-TAIL as outstanding. **All three were
already closed** — I had carried them forward from a stale task list without re-reading their
entries. Checking status costs one `grep`; chasing finished work costs a session.

---

## 1. Alice's hair — what is left (the history is `TODO-completed.md` §0)

The groom tools are built (`include`, curves of curves, guided `fur`, the groom GUI's seven phases),
Alice2 carries her v3 hair in `gallery_rain`, and her hair renders on the GPU in mode M. Open:

- **The look is the user's call**: lock size, fringe/part, colour, `beta_m`/`beta_n`. A close-up in
  gallery_rain's own light was rendered for it on 2026-12-13 (`scraps/_alice_closeup.ftsl`, mode R on the
  GPU, at the flyby's `exposure 0.25`, `png/alice_closeup/`). The user found the hair too shiny, "make it
  more like a real doll's hair": `beta_m 0.11 -> 0.30`, `beta_n 0.28 -> 0.40` (`alice_closeup_matte.png`;
  the glitter of narrow glints gone, a broad soft sheen). Pending the user's word on that look.
- **HAIR-SHELL-MATCH, then the LOD** (decided 2026-12-13, QUESTIONS 5). Not fewer segments or strands:
  the user wants every one, and accepts the ~44 h. Instead the molded hair shell under the strands is
  recoloured to match them at flyby scale (GPU strands luminance 81 / hue 71 deg against the shell's 86 /
  54, measured with the old `beta_m 0.11`: re-measure with the strands as they now are), and then the strands fade with distance by a CAMERA-SIDE stochastic LOD, never a per-frame
  `count` ramp, which rebuilds the map per frame. Judge it by a with/without pair at flyby scale: the
  aggregate must match the shell within the frame noise (mean |diff| ~11/255 is the floor) and to the eye.
- **A quiet re-measure of the per-lobe fold's cost** (0.336.0's +20-50 % was taken on a busy machine).
- **Groom tool polish**: a live fur regenerate without a reload (split the parse half of `addFur` out
  so a scratch Builder can run it); named-sphere `bald "name"` zones drawn; the `on` mesh chosen from
  a list; per-point radius dragging; `-groom` on a bare mesh (auto-scalp); a depth pre-pass so a
  closed see-through shell does not blend twice; snapping a whole strand inside a part; moving a box
  selection together. (Its untested drags are GROOM-DRAG-UNTESTED, in §4.)

## 2. The `gallery_rain` 960x540 flyby — the deliverable, waiting on the user

1208 frames, `camera_curve "fly"`, mode M at the final recipe (`-mode M -device gpu -n 20000000
-spp 24 -r 960 540 -denoise -fireflies 3 -denoise-levels 2`); four scattered frames render clean
(`png/flyframes2/sheet.png`). Decided 2026-10-16: the flight path stays as it is, Alice keeps her
`rotate 0 20 0` turn, and she wears the sparkle dress (`import_metal mix`, 0.382.0).
**Launch when the user says** (2026-12-13, QUESTIONS 5): it owns the GPU for about two days, and another
GPU job beside a long mode-M gather is what killed an earlier run. The hair LOD is decided (§1,
HAIR-SHELL-MATCH). It is now 1208 frames at 30 fps, and RAIN-GYROID-4D (34) will animate a piece of it.
The command must now name the path (`-camera fly`, since 0.383.0 a plain render is the still).
Before launching, re-read the two run hazards in `known-issues.md`: the
machine's COMMIT limit (the GPU path now holds one frame of host film, so check `commit available`
rather than assume), and a gather that dies with `unspecified launch failure` under concurrent GPU
load — ftrace exits 1 with a `[cuda] ... kernel failed` line, so the chain must check exit codes
and re-run `-frames N end`.

## 3. The A3 LOBE-WIDTH claim is untested — the rig's two sides are not geometrically identical

**The lobe-width claim is untested — its own control fails at +10.2 % with no coat present, so those
numbers can't be cited. Measuring it needs a rig whose two sides are geometrically identical (a
direction sweep against a BSDF evaluation, not two renders of different scenes).**

The detail, from `tools/a3_reference.py`. Each A3 claim is gated by its own `coat ior 1.0` control —
with no index contrast there is no coat, so both constructions must agree. The energy claim passes
that control at **−0.2 %** (explicit 0.6210 vs analytic 0.6197) and is established. The lobe claim
fails it at **+10.2 %** (r50 0.322 vs 0.355), which is *larger than several of the differences the
sweep attributes to the coat* (−5.5 % at roughness 0.02). The cause is structural: the explicit
scene carries a second sphere that the analytic scene does not, so `r50` measures that geometric
difference as much as the layered model.

Two renders of different scenes can never settle this. The replacement rig evaluates **one**
geometry: sweep the incident direction explicitly and compare a brute-force layered simulation with
the analytic BSDF at the same (wi, wo) pairs, with no scene, no camera and no fireflies.

*(Keeping the failing control is deliberate — deleting it would restore the appearance of a
measurement. A test that says "this instrument cannot answer this question" is the useful output.)*

## 4. Everything open in `known-issues.md` that should be fixed

Listed 2026-10-16 from an entry-by-entry read of `known-issues.md` (its 2026-09-10 audit is the last
time every entry was checked against the code); the entries opened since, to 2026-11-04, added then.
Re-checked 2026-11-11: each of the 42 `## OPEN` entries is listed here, and no older-style `###`
entry has opened since.
Each line names its entry by ID or by a phrase of its heading, so `grep` finds it; the entry has the
detail. Mark a line `[x]` with the version when it is fixed, and mark the entry DONE in the same
commit.

### 4.0 Order of work (2026-11-04: the user asked for them most important first)

Wrong images in the modes most used come first, then the build, then speed, then debt and scope.
Each names the section its line is in.

1. ~~**MERGE-PROXIMITY** (4.2) — every photon gather (M, S, U, J) takes photons from any surface in
   its radius: a table top gathers the floor's light.~~ Done, 0.431.0.
2. ~~**HAZE-SUN-B** (4.2) — mode B lights an unbounded sunlit haze at 0.16 of mode R.~~ Decided
   (2026-11-05): R, D and J stay, and the modes whose haze comes from forward photons warn. Done,
   0.434.15 (A, B, C) and 0.434.16-18 (P, V, M); D and J's own 1-2 % is HAZE-BLUR-DOMAIN (18).
3. ~~**VCM-SPEC** and **SPPM-SPECTRAL** (4.2) — modes U and S merge at the camera's wavelength, so
   a coloured surface seen before a merge washes out (the fix mode J got in 0.386.1, JSPEC).~~ Done:
   mode S 0.432.0, mode U 0.433.0.
4. ~~**MODEM-GPU-CORNER** and **MODEM-COMPOTE-NAN** (4.2)~~ — the NaN done 0.433.1; the corner was
   noise (0.433.2), and what is left of the entry, a 1 % red residual on `flat`, moves to the end.
5. ~~**CURVE-GATHER** (4.2) — modes M, S and U read a coat of diffuse fur at 0.7-2.4 of mode R; never
   gather at a curve vertex, as mode J does.~~ Modes M and S done, 0.433.3; mode U 0.439.2
   (VCM-THIN-CURVES).
6. ~~**VCOL-BDPT-GPU** (4.2) — GPU modes D and J connect to a vertex-coloured mesh without its colours.~~
   Done, 0.433.4.
7. ~~**MODEM-BEAM-CARRIER**~~ (0.433.5), ~~**JSPEC-GAPS**' support~~ (0.433.11) and
   ~~**MODEM-REDPASS**~~ (not reproduced) (4.2) — mode M's beams, and mode J's last camera-side
   factors, at the camera's wavelength. Done.
8. ~~**UPBP-BEAM-RADIUS**~~ (0.434.0) with ~~**J-FOG-REALCAM**~~ (4.3) — mode J's beam kernel shrinks
   per epoch now; J-FOG-REALCAM's CPU-only extra deficit was the CPU's fewer counted epochs
   (closed 2026-11-12: at equal epochs the devices agree).
9. ~~**GLTF-ROUGHNESS-MAP**~~ (0.434.4) and ~~**GLTF-MAP-MEAN-GUTTERS**~~ (0.434.7) (4.2) — glTF
   imports rougher than glTF means, and their mean metalness and roughness counting the atlas
   gutters. Done.
10. ~~**FWD-GLOSSY-INDIRECT**~~ (0.434.8) (4.2) — modes A and B leave a rough reflector black in a
    mirror or through glass, and splat no clearcoat sheen. Done; LAYERED-BODY-COIN and
    FWD-SMOOTH-COAT logged.
11. ~~**CPU-ONLY-BUILD** (4.4) — a build without CUDA does not compile.~~ Done.
12. ~~**BLUR-EPOCH-COST** (4.5) — a blurred clock-budgeted mode M or J spends its clock rebuilding.~~
    Done, 0.434.12.
13. ~~**UPBP-W-CHROMATIC** (4.3) — mode J's beam weight mixes two wavelengths in a chromatic medium.~~
    Done, 0.434.19.
14. ~~**FEATHER-IS-A-THRESHOLD** (4.2) — `feather` shrinks a cloud instead of ramping it; the fix
    changes `gallery_rain`'s cloud edges, so show the user before it lands.~~ Shown, approved
    (2026-11-05), done 0.434.17.
15. ~~**UPBP-W-RAINBOW** (4.3) — mode J's merge weights read a rainbow phase's camera-side
    densities at the camera's wavelength (`gallery_rain`'s rain).~~ Measured paired on the now
    deterministic CPU: +0.05-0.07 % of the frame, 0.04 % in colour. Too small to fix (WONTFIX).
16. ~~**J-CPU-NONDET** (4.4) — CPU mode J renders a heterogeneous medium differently run to run
    (found validating UPBP-W-CHROMATIC); the CPU is the validation baseline.~~ Its epochs ended on
    the clock; they end on work counts since 0.434.21 (the user's option b).
17. ~~**MODEM-CPU-NONDET** (4.4) — CPU mode M's refresh still ends on the clock; mode J's work
    counts, for its loop (found in review of 0.434.21).~~ Done, 0.434.23 (and its camera pass's
    per-call wavelength strata, a second clock dependence); its review's follow-ups 0.434.24 (a
    golden-ratio wavelength sequence in place of the strata, a resume's fresh first light side).
18. ~~**HAZE-BLUR-DOMAIN** (4.2) — modes D and J weigh together strategies that take different
    unbounded haze (first found under a blur, for a mover outside the instant's sphere).~~ Done
    0.434.29, the user's option (a); with it J-BEAM-FARLIMIT and REFRESH-EMPTY-STOP.
19. ~~**GLOSSY-SAMPLE-SITES** (4.4) — the interference factor applied by hand at two dozen sites.~~
    Done 2026-11-06: `drawGlossy` / `dDrawGlossy` return the direction with its factor.
19a. ~~**J-FIELD-SLOW** (4.5) — mode J in an unbounded density field (found in HAZE-BLUR-DOMAIN's
    check).~~ Done: the GPU hit queue no longer spills (0.434.33-36), 0.434.40's beam domain ended
    the outward ratchet of 0.434.31's beam limit (J-BEAM-FARLIMIT) and made the field fast, and
    0.435.0's `-jbeams` made a fixed 1000-beam map the default, and 0.436.8's camera probe
    (J-AUTO-PROBE) put `auto` on it in unbounded hazes.
19b. ~~**J-FIELD-SLOW's open ends** (4.5), found measuring it 2026-11-09/10: a `-time` budget cannot
    end a GPU mode D/J chunk.~~ Done, 0.436.6. (The 2 000-beam brightness it also found was the
    shared seeds' noise, 4.3; the resume passes' re-walk no longer costs anything measurable, 4.5.)
20. ~~**JSPEC-CARRIER-SIZE** (4.5) — every mode-J GPU thread reserves the spectral carrier.~~
    Deferred 2026-11-14: option (1) (decided that morning, the agent's pick) turned out to reach
    only all-grey scenes -- the carrier folds every coloured reflectance of the camera prefix -- so
    it is not worth the compile time; (2), half-precision bins, is the step if VRAM gets tight
    (4.1), and helps scenes with colour. (The ~3x camera pass measured against it was the MIS
    weights' transmittances, 0.436.5.)
21. ~~**RADCACHE-BATCHES** (4.5) — `-radcache`'s fixed batches outlast `-stop` and the interval.~~
    Done, 0.439.3: the cache's own schedule over absolute samples, a canonical merge, the chunks
    on the clock.
22. ~~**P-HEROSPLIT-FIRST**~~ (0.439.4), ~~**ROUGH-IRID-AIR**~~ (0.439.6) (4.3) — narrow estimator gaps.
23. ~~**REMAP0-IMPOSSIBLE** (4.4) — the MIS sums read every zero density as a delta's.~~ Done,
    0.439.7 (which also counts a glow at full weight in D and J, GLOW-LIGHT-MODES).
23b. ~~**BUMP-MODES** (4.2) — on a normal-mapped surface U reads 16 % under R, M 12 % over, D/J/B
    1-2 %: one inconsistency at a vertex below its shading hemisphere.~~ Done in three stages
    (D, J and U in 0.439.9; the photon modes in 0.439.10; glossy and sky 0.440.6, translucent
    0.440.8, the analytic mirror / glass-sphere splat 0.440.10).
23d. ~~**TRANSLUCENT-MS** (4.2) — modes M and S read a backlit translucent panel 10 % dark: their
    gathers drop the light it transmits.~~ Done, 0.440.1.
23e. ~~**GLOSSY-FLAT-DJU** (4.3) — D, J and U read a flat glossy room about 1 % bright.~~ Done,
    0.440.2: a light walk's glossy bounce now carries the lobe's adjoint.
23f. ~~**GLOSSY-ROOM-M** (4.3) — mode M reads a room of glossy walls 0.5 % bright on the host.~~
    Closed: twelve seeds read 1.0017 +- 0.0007, the 1.0050 was three high seeds.
23g. ~~**LAYERED-MODES** (4.2) — a `layered` material reads 1-9 % off mode R in the other modes, even
    flat: the coat's coin is taken at the camera's angle in R and the light's elsewhere.~~ Done,
    0.444.0: (b), the coat reciprocal in every mode -- the body takes it both ways, the coat's
    reflection its Fresnel term at the half vector (tools/check_layered_modes.py).
23i. ~~**GLOSSY-DEPTH-CAP** (4.3) — at `-max-bounce`, mode R's glossy NEE keeps only its MIS share:
    the last vertex's lobe-sampled emitter hit is never traced.~~ Done, 0.440.4 (the tail).
23j. ~~**THIN-GAP-GATHER** (4.2) — mode M at a forced large radius gathers a lit surface a few
    millimetres behind as the same surface (MERGE-PROXIMITY's flat allowance).~~ Done, 0.440.13:
    no allowance, and a slack for the device's float rounding.
23k. ~~**GLOSSY-ADJ-VARIANCE** (4.3) — the glossy lobe's adjoint is unbounded at grazing arrival.
    Decided 2026-11-14: a GGX microfacet lobe.~~ Done, 0.445.0: GGX with its multiple scattering.
23h. ~~**S-GPU-GLOSSY-BUMP** (4.3) — device mode S reads normal-mapped glossy walls 1.043 of R (host
    0.997); see BUMP-MODES.~~ Done, 0.440.6: R's own glossy strategies disagreed (contSoftening).
23l. ~~**B-ENV-WALLS** (4.2) — mode B reads walls lit by a sky about 1 % bright, flat or bumped.~~
    Done, 0.440.11: the sky it sees directly took one ray per pixel's centre.
23c. ~~**B-GPU-MAXBOUNCE** (4.2) — GPU mode B ignores `-max-bounce` (its kernels get a literal 32).~~
    Done, 0.439.9.
24. ~~**BEAMEPOCHS-CHUNK-PIN** (4.5) — `-beamepochs` pins cheap scenes' GPU chunks to 1 spp.~~ Done,
    0.438.2.
25. ~~**DEFORM-LIMITS**~~ (0.440.0), **MOTION-LIGHT-RIGID**, **PER-OBJECT-MODES** (4.6) — what is left of them.
26. ~~**BLACK-PIXELS-ONCE** (4.2) — one render's black pixels, never reproduced.~~ Closed:
    28 clean renders of its scene (scraps/_black_pixels.py).
27. ~~**SPPM-LOWPASS-DEVHOST** (4.2) — mode S's device and host differ at low pass counts.~~
    Closed: noise in one high-variance tile (16 seeds a backend agree).
28. ~~**HAZE-BLUR-INVERSE-TR** (4.3) — a blurred mover far out in a density-field haze: modes D and
    J weigh its sun subpaths by a quadrature, not an unbiased estimate.~~ Done, 0.436.4.
29. ~~**RT-STACK** (4.5) — the OptiX render build's stack: mode R gains 2x on the RT cores where its traversal
    share allows ~5x; every frame is several times its CUDA twin's (2026-12-07: the user asked for the
    GPU-RT-CORES steps by importance, then on with the list).~~ Done, 0.453.2-0.453.4: 70.0 -> 20.5 KB.
29a. ~~**FTSL-DBLOF-SILENT** (4.2) — most numeric fields read a stray word as 0 (a light's `power` given a
    record ref loads at 0 W); found by RT-STACK's record check.~~ Done, 0.453.6.
29b. ~~**RT-SPLIT-FLAT** (4.5) — the split loops nest a whole single-wavelength loop in their frame (30.6 KB
    a thread on the RT cores against 20.5); a split could hand its sub-paths back to `bkRadianceHero` as
    siblings, one stack for every render (REVIEW-0453S, finding 11).~~ Declined: it costs every render to
    save a `-herosplit` render (4.5).
29c. ~~**RT-SHADE** (4.5) — the rest of the way to ~5x: the stack was not what the shading pays; memory waits,
    instruction misses and call overhead are.~~ Done, 0.453.7-0.453.9: 3.16x the CUDA walk.
30. ~~**RT-MODES** (4.5) — the other GPU modes on the RT cores, M first (the flyby's), then D and J, U, S, B.~~
    Done, 0.458.0-0.468.0: every GPU mode's kernels on the RT cores (stages 1-7c in 4.5).
    Measured 2026-12-07: mode M on rtbench_meshes spends 2/3 of its GPU time in kTrace (the photon pass,
    which modes A, B, C and S share through launchForward) and 1/3 in kGather -- kTrace first serves five
    modes. The flyby's scene, gallery_rain (19 spheres, 41 isosurfaces, 16 M hair segments, a camera-hidden
    light), renders on the RT cores in mode R since 0.456.0 (RT-SCENES). The photon passes without a camera
    (modes M and S) done, 0.458.0: 5.7x on rtbench_meshes, 1.6x on gallery_rain; kGather next.
31. **RT-SCENES** (4.5) — what keeps a scene off the RT cores. (2026-12-08: first, at the user's word.)
    Spheres and isosurfaces done (0.454.0), curves and hair (0.455.0), camera-hidden and light-passing
    materials (0.456.0), motion (0.457.0): the user's list; `cavity` (0.470.0), GRIN (0.471.0), mode W (0.472.0).
    Done: no scene is kept off but for `cavity` read where no walk makes the hit.
32. ~~**RT-CURVES**~~ (4.5) — hair through OptiX's built-in curves rather than our intersection program
    (2026-12-08, at the user's word). Measured and declined 2026-12-12: 10 % faster but biased, and the
    exact version neither exact nor much faster (below; design.md *OptiX's own curves were tried and declined*).
33. **ANIM-UNIFY** (4.6) — one notion of animation instead of two (2026-12-12, at the user's word). Today a
    still scene's flyby (`camera_path` / `camera_orbit` / `camera_curve`: many cameras, one process) is a mode
    of its own, sharing the scene's load and acceleration structures, mode M's photon map and modes A, B and C's
    forward flight across its frames; a scene that moves is loom's per-frame scenes, rendered by `-shot` a process
    a frame (0.6 s of start-up and a whole load each), sharing nothing. The user found the camera array hardly
    faster. The agenda:
    1. ~~**Measure** what the sharing buys~~ (2026-12-12, `scraps/_anim/anim_cmp.py`): 12 frames at 640x360,
       the same per-frame budget, one camera array against a process a frame as `-shot` runs them --
       rtbench_meshes R 3.7x, M 6.2x, J 2.0x, B 8.0x; gallery_rain R 3.0x, M 2.1x, J 3.7x faster as an array. Even
       mode R, which shares no light side, pays a process a frame 4 s (rtbench_meshes) to 29 s (gallery_rain) of
       load, context and modules; the shared light side adds the rest. A long frame hides the overhead (a
       3-minute gallery_rain frame: some 16 %), which is likely what made the array look no faster.
    2. So the sharing stays, and animation joins it: one animation path whose frames reuse what has not changed
       since the last -- the scene, its acceleration structures and the GPU context within the process always
       (refit or rebuilt where the scene moved), the light side where nothing moves -- the still flyby the
       special case of it, not a mode of its own.
    3. (Decided 2026-12-13, QUESTIONS.md 12: time becomes an FTSL value, and loom a generator writing one
       file a shot. The plan is item 36, FTSL-TIME.)
       FTSL keys the scene over a whole shot (frames as times), so a moving scene's animation renders in one
       process too, rather than loom's scene a frame.
    Camera paths' authoring (the curve editor, the timeline, `exposure_lock`, `-review`) stays: it animates the
    camera in either design.
    **What a frame's load costs** (2026-12-12, `FTRACE_LOADSTATS=1`): gallery_rain 34.8 s -- accel (the BVH
    builds) 22.3 s, other (fur growth for 16 M segments, polygonisation, bakes) 9.2 s, assets 3.3 s, parse
    35 ms; rtbench_meshes 3.7 s, nearly all assets (a textured glTF's decode and spectral fit). The CUDA and
    OptiX contexts and the compiled programs are under a second. So a process a shot alone buys little: the win
    is not rebuilding what did not change. **And what loom's frames change** is broad, not transforms alone
    (tools/loom/examples: patterns and roughness, an isosurface's field, curve control points, a re-tessellated
    mesh), which no key carries -- so step 3's keys cover part of animation, and the rest must stay a scene a
    frame, made cheap. The stages, each measured on gallery_rain and a loom shot as it lands:
    a. ~~**A shot in one process**~~ (0.473.0): loom.shot feeds its frames to one ftrace (`-serve`'s `frame`
       requests and `-serve-status`; drive.py `_ShotServer`) instead of a process each. motion_shot.py's first
       6 frames at 16 spp on the GPU: 2.58 s against 4.72 s, the frames byte-identical;
       tools/check_serve_shot.py holds the frames to their own processes'. Left: a frame from source text,
       no file (loomlink), when a stage needs it.
    b. **Caches across frames, by content**: the parsed assets (meshes, textures, spectral fits; 3.3 s and
       2.9 s above), fur grooms (keyed by their inputs and the skin they grow on), and each asset's BLAS.
       The plan (2026-12-12): gallery_rain's load measured 49.7 s = assets 5.9 + accel 24.6 + other 19.2 (fur:
       24 grooms, 16.1 M segments). A `framecache::FrameCache` owned by `runServe` (none outside -serve), threaded
       `run` -> `ftsl::load` -> `Builder` as `assets` is; each product a pure function of a content key (a
       128-bit hash; a file's identity the hash of its bytes, which the assetbytes Warmer can compute as it
       reads, secondary files recorded as a producer reads them), captured right after its producer returns
       and, on a hit, COPIED into the new scene with its indices rebased (curves' firstSeg/curveId, tris'
       matId and vcol, materials' texture/material ids through a visitor) -- copy, not share, as later passes
       write these in place. Eviction: a slot's old entry dropped when it misses, everything a successful load
       did not use dropped after it, so at most one frame's products are held (gallery_rain: some 2 GB, to be
       reported per load). `FTRACE_CACHE_VERIFY=1` runs the producer on every hit and compares. Order: 0
       measure (timers for fur, texture blocks, bakes; Scene::build split into BVH / primNear / the rest; each
       mesh_asset BLAS is built twice today, in addMeshAsset and again in Scene::build); 1 fur; 2 file identity
       and FTSL texture blocks; 3 mesh files (one loader dispatch, not addMesh's and addMeshAsset's two) and the
       mesh_asset BLAS; 4 glTF images; 5 bakes if step 0 shows them. gallery_rain's accel is mostly the world
       BVH: stage c's.
       **Step 0 done (0.473.8-0.473.10)**, and it reorders the rest. Its measurement found and fixed 28 s of
       gallery_rain's 49.7 s outright (known-issues LOAD-TIME, PARSE-SLOW): the near data by box (21.6 -> 9 s),
       the prefer check off build()'s record (7.9 s -> ms), the parser 2.2x (6.1 -> 3.1 s for the guides), each
       BLAS built once. Warm, a frame's load is now some 22 s: the near data 9-10, the mesh files 3.3-3.8, the
       included 8 MB of hair guides' parse 3.1, the world BVH 2.9, fur 0.7 (not the 19 s the remainder
       suggested), texture blocks 0.4-0.8, bakes 0.45, the rest about 4. So: **1 the cache itself and an
       include's parsed Blocks** (keyed by the file's content), **2 mesh files and their textures**, then fur
       and texture blocks; and stage c (the near data and the BVH kept for the still part, some 12 s) is
       worth more than all of stage b together. Test: a `cache` part in check_serve_shot -- frames that hit, rebase (a material, texture
       and mesh inserted before the cached ones), miss (the skin moved), and a same-size rewrite of an asset
       with its mtime restored -- each byte-identical to its own process, with the hits asserted from
       `[loadstats] cache` lines.
       **Step 1 done (0.474.0):** the cache (framecache.h, design.md *The frame cache*), keyed by XXH3-128 of the
       inputs: an include's parsed Blocks (path and bytes), and -- moved here from stage c, as a key of the
       primitive boxes is cheap -- the world BVH and the near data. FTRACE_CACHE_VERIFY remakes every hit and
       compares; `-checkframecache` and check_serve_shot's `cache` part test it. gallery_rain's second frame in
       one -serve loads in 9.1 s against 22-25 s (scene build 2.0 s against 13.6: the BVH 0.5, the near data
       0.4; the guides' parse taken), every hit verified identical; the cache holds 911 MB. Left of that frame:
       geometry 5.2 s (the mesh files 3.6 of it), the scene build's rest 1.1, fur 0.65, media 0.55, texture
       blocks 0.3. Next: **2 mesh files and their textures** (file identity by bytes), then fur and texture
       blocks; a frame where anything moves misses the BVH and near data, which is stage c's.
       **Step 2a done (0.474.6):** a glTF image's decode by its bytes (TextureStore, texture.h), kept as stb's
       8-bit pixels: gallery_rain's doll decodes in 0.45 s rather than 1.35-1.6 in a second frame, and in 0.7 s
       in the first (8 images for 27 textures). **0.474.12-0.474.13** bind a glTF texture by its image's
       bytes, not by the texture object naming it (known-issues GLTF-TEX-DUP): the doll's 24 objects over 6
       images had decoded, fitted and held each body image seven times. Its load is 0.63-0.70 s in
       gallery_rain (decode 0.24-0.27, fit 0.08-0.09) in every frame, the first included, against 2.65 s;
       gallery_rain's peak commit is 16.40 GB against 20.44, the render byte-identical. So the colour maps'
       spectral fit is some 0.2 s a frame now (the doll 0.1, the gnome 0.1), and a cache of it ranks below
       the rest of step 2: the mesh files' geometry (some 1.4 s of a served frame's 5.9), FTSL texture
       blocks (0.3 s), then the fit (its coefficients 24 bytes a texel, so held compact: a texel's index
       into its image's distinct colours' coefficients).
    c. **The still part built once**: a frame's scene split into what matches the last frame's and what does
       not, the still part's BVH, device upload and OptiX GAS kept and the rest rebuilt (rigid movers as
       instances: a transform and the top level a frame). The still flyby is this with nothing moving.
    d. **The light side kept where nothing it depends on moved** (mode M's map, the A/B flight, mode J's
       realizations -- today's flyby sharing, keyed by what moved rather than by being a flyby).
    e. **Step 3's keys** where they serve (transforms over the shot: a key a frame, the instant each frame's).
       With them, **a camera path's place on the scene's time line**. A scene may already hold several flybys
       (named `camera_path` / `camera_orbit` / `camera_curve` blocks, `-camera <name>` or `-camera all`),
       but a path counts frames (`frames N`, a timeline i/N), not seconds. In a still scene that is enough;
       in one that moves, nothing says at what scene time a path's frame i stands. A path needs a time base,
       a rate and a start on the shot's time line, so that several flybys can film one animation, the same
       stretch from different paths or successive stretches (asked 2026-12-13, with RAIN-GYROID-4D).
    Then the flyby's own paths (main.cpp's A/B and M groups, BatchCache) fold into stages c and d. Known
    hazards from the map (2026-12-12): BatchCache::matches keys on the Scene address alone; prepareSunAim on the
    generation without buildCount; several statics keyed by address (vcstate::builtFor, g_medBeamBlur,
    reportedVdb, c_lenScale) -- each must key on content or be reset when a frame's scene replaces the last.
34. **RAIN-GYROID-4D** (4.6) — `gallery_rain`'s glass gyroid plate turning constantly in a higher dimension,
    so the scene is animated (2026-12-13, at the user's word). The piece is `gyroid_gem`: the solid k=10
    gyroid (`G < 0`) in `material glass`, clipped to a 0.625 x 0.625 x 0.195 m box at (3.5, 1.30, 3.6) and
    standing on three wire pins (`stand_gem_mount`). Turn it as loom's `gold_gyroids.py` turns two gyroids in
    4-D and 5-D, and as `gyroid_nd.py` drifts and blooms an N-D gyroid's hidden axes: `loom.iso.SliceField`
    reads an N-D field through an N-D rotation and slices it back to 3-D, baking the rotation into an
    ordinary `expr` each frame. A rotation plane must touch a hidden axis, or the slice is only a 3-D turn of
    the same lattice. A whole number of turns per plane over the shot closes the loop.
    **How (decided 2026-12-13: through FTSL-TIME, item 36, not a loom shot).** `gyroid_gem`'s
    `function { expr }` is written once, in gallery_rain.ftsl itself: the 4-D slice `SliceField` would bake
    a frame at a time, with its rotation angle, drift and breathing left as expressions in the frame's
    time `t` (36a). `-camera fly` then renders the animated flyby in one process. Keep the box clip and
    `contained_by`: the plate's flat underside is that face, so the pins meet it whatever the lattice
    does. Keep the k=10 scale and the solid, not a `|G| < T` shell: the shell measured as a diffuser
    rather than a caustic thrower (the scene's CRYSTAL GYROID note). Give a `max_gradient` that bounds the
    rotated field at every `t` (`nd_grad_bound`: a rotation keeps the slice's singular values).
    **Why it serves ANIM-UNIFY (33).** Everything in the scene holds still but one small piece, and that
    piece's box is constant. With `t` in the file, ftrace knows that the gem alone moves: the world BVH
    and every other product stay, and a frame changes only the gem's field and what is made from it. The
    gem's caustic moves, so mode M's one photon map for the whole flyby cannot be kept; that is stage d's
    "keyed by what moved".
    **Decided (2026-12-13):** the motion is the one done before, `gold_gyroids.py`'s cuboid gyroid A: 4-D,
    the isoclinic double rotation in the (x,z) and (y,w) planes (a visible turn about y while y sweeps
    through w), one whole turn of each plane every 6 s (150 frames at 25 fps there). Also its lattice's
    phase drift, one 2*pi a period, and its threshold breathing, a sine of amplitude 0.30 a period, with
    its hidden-axis offset w = 1.15 and `nd_grad_bound` for `max_gradient`. The camera keeps flying §2's
    `fly` curve (now 1208 frames at its `fps 30`, 40.3 s), so the scene's time for its frame i is i / 30 s.
    The photon map is then rebuilt in every one of the 1208 frames, beyond §2's two-day estimate, unless
    stage d can key it by what moved.
    (The loom-shot route was worked out first and set aside. It found that `-exposure-anchor <file>`, which a
    flyby rendered one frame an invocation needs, locked to whichever frame rendered first rather than to
    the path's own `exposure_lock` selector; 0.474.16 fixes that for any such shot.)
36. **FTSL-TIME** (4.6; ANIM-UNIFY step 3) — time as an FTSL value (decided 2026-12-13, QUESTIONS.md 12).
    A scene file describes its whole shot. ftrace evaluates it a frame at a time, and knows from the file
    what depends on time, where today a moving scene reaches it as one file a frame, whose unchanged
    parts it must find by hashing. loom stays the Python library for what a scene language should not do,
    and writes one file a shot. In order:
    a. **`t` in field and pattern expressions** (RAIN-GYROID-4D's need):
       - A variable `t`, the frame's time in seconds: a camera path's frame i at i over the path's `fps`
         (else the scene's), a still camera's at 0 or at a CLI time. That flag cannot be `-time`, which is
         the render's wall-clock budget.
       - A sub-expression of `t` alone is folded to a constant once a frame, so a march step pays nothing
         for it. On the GPU `t` is a per-launch constant.
       - What is made from a field (its isosurface's near data, any lattice or majorant baked from it) is
         remade in a frame when its expression reads `t`, and kept otherwise.
       - A flyby's shared light side (mode M's one map, the A/B flight, mode J's realizations) is not
         shared across frames when anything it reaches reads `t`, until stage d keys it by what moved.
    b. **`t` in every number**: transforms, material values, light power, the camera's values. A block is
       rebuilt in a frame only if it reads `t`: stage c by dependency, not by hashing.
    c. **loom's signal vocabulary as FTSL functions of `t`**: ramp, sine, noise, eased curves, with loom's
       names and meanings. Record tracks (`_from`) exist already.
    d. **loom writes one file a shot.** A Signal emits itself as an FTSL expression in `t` rather than its
       value at the frame (`SliceField`'s rotation, `phase_drift`, `Sine`). What FTSL cannot express (a
       simulation stepped in Python) becomes a per-frame cache the one file reads, as `-bake-elastic`'s
       already does.
       loom's `t` is the loop's phase in [0, 1), FTSL's is seconds: a Signal emits its phase as `t` over
       the shot's length.
    e. **Under a shutter** a sample's time is its `t`, so an expression of `t` blurs exactly, as motion
       keys approximate today.
    The frame cache stays for loom's file-a-frame shots until (d) retires them.

Then the rest of 4.2-4.6 in their order, 4.7's bookkeeping alongside whatever touches its entries.

### 4.1 Decisions the user owes (each blocks its fix)

Every decision still open across this file (this section's, §1's, §2's, §5's and 4.2's), each with its
choices and a recommendation, is collected in `QUESTIONS.md`.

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

### 4.2 Wrong, missing or silent output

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
- [ ] **GPU-PHOTON-LAUNCH-FAIL** — the forward photon kernel died with "unspecified launch failure"
  three times (modes M and B, 0.433.10, 0.434.8, 0.450.0), each beside another process's GPU
  renders; reruns alone clean, memcheck clean. Reproduce under the same load, then memcheck it there.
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
- [ ] **D-SILENT-EXIT** — one host mode-D render ended with no output and no image during a CUDA
  build; 13 reruns clean. The checks now print the exit code; reproduce under memory pressure.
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
- [ ] **THINLENS-VIGNETTING** (decided 2026-12-13, QUESTIONS 1 (a)) — every mode's thin lens takes the camera
  equation with natural vignetting (cos^4 falloff, `(pi/4)/N^2`), as mode A and the physical lens already do;
  the other modes' thin-lens renders darken toward the corners. known-issues.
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
- [ ] **GATHERAREA-TRANSPARENT's remaining limits** — an opaque, photon-holding surface hovering
  within the radius above another; Mix compounds.
- [ ] **EMISSIVE-VOLUME-SILENT, what is left** — GPU mode D falls back to the CPU on a fire; modes J
  and U refuse a fire (their light passes need fire-born subpaths, J's beams their own births); mode
  P refused until its composite is checked with a fire.
- [ ] **SPECTRAL-BUNDLE, what is left** — the other modes' media gates (the device's mode D among
  them); a fiber with a dispersive index (`hair.h` takes one `eta`).
- [ ] **ALICE2-CHEEK-DOT** — a pinprick dark dot on the Alice2 face in front of each ear.
- [x] **GLTF-ROUGHNESS-MAP** — a glTF roughness is fed to the Phong lobe raw, so imports render
  rougher than glTF means. 0.434.4.
- [x] **"a quad's emission is invisible from the side its winding faces away from"** — done in 0.447.0
  (EMIT-TWO-SIDED, `emit_two_sided on`; check_two_sided).
- [ ] **"`-dual-scatter` drops the coat's indirect illumination"** (its part 2).
- [x] **"`curv` reads 0 on an ISOSURFACE"** (0.449.8) — from the field's Hessian, where the material reads it.
- [x] **"`curv` reads 0 in the PREVIEW rasterizer"** (0.449.8) — per pixel from the vertex normals, both previews.
- [ ] **"`cavity` reads 0 in BOTH preview rasterizers"** — not mechanical.
- [ ] **"mode `W` is NOT noise-free at `-spp 1` when the scene has a medium"** — the fog term is
  still a Monte-Carlo free flight.
- [x] **"freshly CMake-configured build dirs produce a GPU-silently-dead ftrace.exe"** (0.385.0) —
  the host STL's float `copysign` compiled to a device function returning 0; `build.bat` runs the
  device probe after every build.
- [ ] **"Headless-spawned `-window` render on gallery.ftsl hangs with no output"** — to investigate
  (compare CLAUDE.md's note on the sandbox's non-interactive window station).
- [ ] **"`scenes/gallery_settled.ftsl` OOMs — but ONLY when the 600-frame flyby is in the camera
  selection"** — re-test: the GPU path now renders a frame at a time; the CPU path may not.
- [x] **"Forward modes render ~5% brighter than the backward reference (`R`)"** — re-measured
  2026-11-19: B / R x1.0001, M / R x1.0005; D's 0.2 % is its default 8-bounce depth (x1.0003 at 32).
- [ ] **"rainbow phase — `SpecVtx::term` ... is HG-only"**.
- [ ] **"`phase rainbow` — the 2048-bin uniform-in-mu table under-resolves large droplets"**, and
  monodisperse supernumeraries read as a white arc.
- [ ] **"forward mode B barely converges the water-droplet rainbow"**.
- [ ] **"interactive raster fly-viewer can peg all cores / grow RAM when orphaned"**.
- [x] **"native `-viewer` Meshes tab ignores a skin's `clamp`/`mirror` wrap mode"** (0.449.12) — a sampler per
  wrap/filter; built, still to be seen in a live viewer.
- [ ] **"Mode M renders Alice ... far from mode D, differently on each device"** — 20 M photons
  closed most of it (the GPU still ~9 % dark): re-measure, then fix or close.
- [ ] **"Residual: hue lost at true underflow"** — see-through on a very deep stack (minor).
- [ ] **"a `curve`'s azimuthal `v` is a PER-SEGMENT frame, not parallel-transported"**.
- [ ] **"an `sdf` over a self-overlapping mesh is exact outside but not inside"**.
- [x] **"`settle.drop()` falls back to the surface's TOP PLANE when the footprint 'misses'"** — the piece
  started under its stand; drop() lifts it clear first (check_settle_drop).
- [x] **"an `include`d file's own asset paths resolve through the ROOT scene"** (0.449.11) — beside the included file.
- [ ] **loom's reader does not parse `include`** — `tools/loom/loom/grammar/reader.py` parses its own typed
  `ftsl.epeg`, so a hand-authored scene with an `include` cannot round-trip through loom's editor.
- [x] **"`tools/_gemsweep.py` — `spread` is not resolution-stable"** — metered on a fixed-world cell
  (`GEMCELL`); the orb's caustic reads alike at 480 and 960 px.
- [x] **"`tools/_capchroma.py` scores marble VEINS as a caustic"** — meters over the frame's albedo
  and position passes; refuses a textured cap without them.
- [x] **"`python -m loom.viewer` prints a runpy double-import RuntimeWarning"** (cosmetic): the
  package re-exports the viewer and anim names lazily.

### 4.3 Estimator approximations and accuracy debt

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

- [ ] **BDPT-MIS-TR** — mode D's MIS weights take every connection edge's transmittance as 1 in a
  medium.
- [ ] **UPBP-W** — three approximations in mode J's merge weight (variance only).
- [x] **"BDPT connection edges through colored glass are not absorption-weighted"**, and mode U's
  connections (0.445.8, with CAMERA-EMPTY-STACK: every connection leg takes its medium's absorption).
- [ ] **"VCM vertex-merge needs a gather-side shading-normal reweight that M/S don't"** — the
  asymmetry is not understood.
- [ ] **"`-radcache` is opt-in because it is *approximate*"** — residual on caustics/specular; not
  deterministic across frames. Also its item 4: the cache reaches one code path, not the GPU kernel nor the
  scalar `radiance()` (a warning since 0.190.1; TODO-completed 10.5).
- [ ] **"mode-R GPU GRIN has a small bent-region float-vs-double residual"**.
- [ ] **"GRIN tech debt (Phase-1 semantics carried forward)"** — only primary rays bend, and the
  rest of that entry's list.
- [ ] **"mode `W` picks a dielectric's dominant branch, it does not fork"**.
- [x] **"the tone map hard-clips with no shoulder"** — done in 0.475.0 (`-shoulder`, `film { shoulder }`,
  tools/check_shoulder.py, -checkrastertone). Decided 2026-12-13 (QUESTIONS 2 (a)): the k = 0.90
  shoulder (the identity below k, a smooth rolloff above) becomes the default at all four tone sites (the PNG
  writer, the ANSI preview, both rasterizers), and both a scene and the command line can set another k or
  none: FTSL `film { shoulder <k|off> }` per camera, beside its `exposure`, and `-shoulder <k|off>`, which
  wins over every camera's (the user's addition, 2026-12-13).
  Measured before: 99.4 % of pixels of 167 renders bit-identical, blown-white pixels 10x fewer.
- [ ] **EXR-OUTPUT** (asked 2026-12-13) — OpenEXR beside or instead of `-hdr`'s PFM: the HDR format other
  tools read (compositors, viewers, Blender), half or float, compressed, with the AOVs as layers.
- [ ] **HDR-DISPLAY** (asked 2026-12-13) — output an HDR monitor shows without clipping: HDR10 (PQ, Rec.2020)
  video from a shot's scene-linear frames, and HDR AVIF stills. The tone curve then maps to the display's
  peak rather than to 1.0.
- [ ] **"the sigmoid upsampling model itself is ~0.019 off at pure white"**.
- [ ] **"`fw` is 0 at every secondary bounce"** — `fnoise` does not band-limit in a reflection.
- [ ] **"a non-uniformly scaled instance's `curv` is approximated by |det|^(1/3)"**.
- [ ] **"GPU photon mapping isn't run-to-run bit-stable"** (~3 % under `-beams`), and **"GPU raster
  see-through output isn't run-to-run bit-stable"**.
- [ ] **"a `hair` coat is very noisy in the stochastic modes"** — path variance through the mass;
  the denoiser is today's answer.
- [ ] **"`type hair` cannot be gathered on in modes M / S"** — the photon record has no incident
  direction.
- [ ] **Mode D's heavy noise tail** — per-frame noise falls as ~`spp^-0.15`; a 4 %-energy,
  1669x-peaked connection residual in shared BDPT machinery. Characterised, no fix proposed yet.

### 4.4 Tech debt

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
- [ ] **GROOM-SILENT-OOM** — the groom tool can exit without a word when memory is short.
- [ ] **GROOM-DRAG-UNTESTED** — the groom tool's drags have no automated test.
- [x] **"mode `U` (VCM) still uses a dense cell grid with the same `(int)(nCells + 1)` overflow"**
  (0.450.12) — the device capped since 0.381.7; the host's VcmGrid takes the same cap now (a fine
  radius over a large box had CPU mode U exit 1 silently); tools/check_vcm_grid_cap.py.
- [ ] **"The 12 render modes are 5 estimators wearing 12 letters"** — thin aliases over five entry
  points, and close the U/J gap that costs image quality.
- [ ] **"Checked-in scenes cite ~22 derivation scripts that live in gitignored `scraps/`"** — a fresh
  clone has none of them (the output cleaner keeps them locally, nothing more).
- [ ] **"a 'render every scene at a uniform budget' sweep cannot distinguish correct from broken"**
  — needs stored per-scene references.
- [ ] **"`isomesh.h` caps a *rotated* container against its world AABB"**.
- [ ] **"`fieldLeafSDF` computes `c.r` ... unconditionally"** (2-4 % of `patternEval`).
- [ ] **"loom's `Isosurface` cannot emit a CSG field tree"**.
- [ ] **"`grid:<name>(…)` / `scatter:<name>(…)` are *surface-pattern* samplers only"**.
- [ ] **"`fur` cannot grow on a `mesh_instance`"**, and a huge groom peaks at 2x its final memory.
- [ ] **"`CurveSeg` is 80 bytes"** — a real groom is ~1.3 GB of segments.
- [ ] **"the loom viewer's prebake cache costs ~6.4 MB per frame"**.
- [ ] **"Fast RGB backward (`-rgb`) omits media + textured/record albedo"**.
- [ ] **"GPU BDPT (mode D) can't texture"**.
- [ ] **"GPU preview rasterizer — feature parity with the CPU rasterizer"** — what that entry lists
  as left.
- [x] **RASTER-GPU-ISO-FLAT** (0.449.9) — `-raster-gpu` resolves pattern-driven mixes and reflect patterns.
- [ ] **"loom preview server (`-serve`) is resident-process only"**.
- [ ] **"HIP alias block deliberately omits `__shfl_sync`"** (HIP is untested anyway).
- [ ] **FTSL-ARRAY-COMMA** — ftrace reads an inline array literal (`roughness [0 0.5 1](u)`) and a grid's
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
- [x] ~~**BUILD-GRAPH-PTX**~~ (known-issues, declined) — the OptiX call graphs compile each family's programs for
  motion a second time, to PTX. Modules built from PTX would make one compile of the two, but OptiX renders them
  wrong (the single-wavelength photon walk 40 % dark); the call graph from the OptiX-IR needs an undocumented
  format read.

### 4.5 Performance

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
- [ ] **AUTO-BEAMK** — what J-AUTO-PROBE left between `-jbeams auto` and the fixed map: the knee
  is where a probe gathers `-beamk` beams, 32 by default, but the best arms of every campaign
  scene gather 1-20 a camera segment, and in bounded media `auto` still trails 1000 beams by
  ~2x. Sweep `-beamk` (4, 8, 16) under each scene's probe with `scraps/probe/sweep6.sh`'s scenes
  and `gallery_rain` (whose cloud and rain are what `auto` is for), and move the default if one
  target serves them all.
- [ ] **GPU-BDPT-LOCALMEM** — Nsight Compute (2026-11-10): the GPU camera pass of modes D and J is
  bound by its threads' local memory (94 % of L1 traffic, mostly the vertex stacks, not spills; 5-6
  of 32 threads busy a warp), and mode J's surface merges by divergence (2.3 of 32 on
  `_fog_cornell`, 3.5x mode D's instructions). The surface gather is queued since 0.437.0 (1.7x
  on `_fog_cornell`'s surface merges). Left: a smaller SoA vertex record, then `__launch_bounds__`
  again.
- [ ] **GPU-RT-CORES** — the bigger untapped hardware win: the GPU walks its own BVH in CUDA
  (`closestHit`, the any-hit walks, `dForEachCrossing`, the movers' trees), so an RTX card's RT cores sit
  idle. Moving ray traversal onto OptiX could speed up every GPU mode a lot. A large change, though,
  because the device code has its own traversal everywhere; known-issues has what the port must keep.
  Measured first (0.452.1, `-rtbench`): on rtbench_meshes OptiX traverses 50-127x as fast as the CUDA
  walk (18-38x with the hit record made after it), hits agreeing, and mode R spends 85 % of its time
  walking there (9 % on gallery.ftsl, whose time is its isosurfaces). Mode R ported (0.453.0, `-rtcores`):
  2.0x on rtbench_meshes. Next (known-issues): the OptiX build's stack (64.8 KB a thread against CUDA's 23),
  then the other modes, then spheres, curves, isosurfaces, hidden and light-passing materials, motion.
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

- [ ] **FIRE-NEE-STRATA-COST** — one fire light sample costs up to 32 traversals.
- [ ] **Fire births** (EMISSIVE-VOLUME-SILENT's efficiency debt) — drawn uniformly over the box;
  drawing them from mode R's emission grid (`EmissiveVolume::cellW`) makes beta nearly constant.
- [ ] **"mode `D` has no resident multi-camera session"** — a flyby re-uploads the scene per frame.
- [ ] **"the beam-map build is host-only and single-threaded"**.
- [ ] **"a mesh-bound medium's voxelisation is 86 % of `gallery_rain`'s load"** — its triangle pass
  is serial.
- [x] **"`-mode W` inherits mode R's `-spp 256` default"** (0.449.7) — mode W defaults to 16.
- [ ] **"a GPU render can be starved to a standstill by ANOTHER process"** (and its RECURRENCE entry,
  which has the detector) — no way to yield today.
- [ ] **"on `gallery_rain` the aimed caustic pass cannot concentrate"**.
- [ ] **"the preview re-marshals every texel of every texture, every frame"**.
- [ ] **"gallery GPU configs are now dominated by the ~8.4 s fixed CPU-side setup"**.
- [ ] **"preview rasterizer much slower than an equivalent WebGL renderer"** — profile first.
- [ ] **"`-export-mesh` QEM decimation is pathologically slow"** on huge or self-intersecting meshes.
- [ ] **"scene loading is down 5×, but the graph walk ... is what's left"** — only if load shows up
  again.

### 4.6 Missing features and scoped follow-ups

- [ ] **ANIM-UNIFY** (order 33) — one notion of animation: a still scene's flyby the special case of an animation
  whose frames reuse what has not changed, and FTSL keying a scene over a shot. Measured first: the camera array's
  sharing pays 2-8x over a process a frame, so it stays (4.0 has the agenda and the numbers).
- [ ] **RAIN-GYROID-4D** (order 34) — `gallery_rain`'s glass gyroid plate (`gyroid_gem`) turning in 4-D or 5-D
  through loom's `SliceField`, a loom shot over the scene, so the scene animates; ANIM-UNIFY's proving shot
  (everything still but one piece of constant bounds). 4.0 has the plan; its motion and camera are decided.
- [ ] **FTSL-TIME** (order 36) — time as an FTSL value: `t` in field and pattern expressions first, then in
  every number, loom's signals as FTSL functions, and loom writing one file a shot (QUESTIONS.md 12, (c)).
- [ ] **CURVE-CAUSTIC** — modes M and S miss a point or spot light's caustic on a `type diffuse`
  strand (0.433.3 stopped depositing there); the fix is a strand-shaped estimate on the caustic map.
- [x] **DEFORM-LIMITS** (0.440.0) — a dynamic elastic had to be first in its mesh's stack.
- [ ] **MOTION-LIGHT-RIGID** — a spot, beam or aimed light its keys stretch unevenly, and a sun or
  sky in a moving group, stay at the instant.
- [ ] **ROUTE-D-GPU-STREAM** — on the GPU, mode J's renderer with every path routed D draws other
  random streams than mode D in a scene without media (unbiased; the host is byte-identical).
- [ ] **PER-OBJECT-MODES** — ~~emissive surfaces and bare mesh instances cannot be tagged~~ (done,
  0.441.0); only D and
  J route (U and the unidirectional modes are separate renderers).

- [x] **An emissive `quad` / isosurface / CSG solid glows but does not illuminate** — done,
  0.442.0: every emissive surface gets an emitter at load (an isosurface's sampled by the lines
  through its box), `glow_only on` keeps one a glow that lights nothing (GLOW-LIGHT-MODES).
- [ ] **Emission-pattern importance sampling** — a patterned emitter (gallery_rain's 2000 m^2
  ground, whose grid lines are 3 % of it) is chosen by the light its pattern lets out since
  0.442.0, but sampled uniformly over its area, so most of its samples land where it is dark.
  Sampling the pattern itself needs its density at a hit: the hit's triangle and barycentrics in
  every mode, host and device.
- [ ] **Mode S in participating media** — refused since 0.384.2 (SPPM-LIGHT-SIDE); a volume
  estimator (photon beams, as mode M's `-beams`) would lift it.
- [ ] **"the live window cannot repaint mid-image"**.
- [ ] **"cache ftrace's per-scene preprocessing before rasterizing"** (feature request).
- [ ] **"option for curve-editor curve to be occluded by geometry"** (feature request).
- [ ] **"FBX import (C8) consumes geometry only"**.
- [ ] **"glTF/GLB loader is a static-geometry subset"** — what that entry lists as left.
- [ ] **"`.nvdb` / `.vdb` volume import: dense bake, float-only"**.
- [ ] **"Fisheye/panoramic lenses"** — unsupported by mode D and the finite-lens modes A/C.
- [ ] **"Absolute-EV film sensitivity, non-square films, shared multi-camera pass"** — its open items.
- [ ] **"Texturing is base-color only"** — only the `ior` map is left.
- [ ] **"Light shapes"** — spot penumbra CDF sampling is left.
- [ ] **"POV-Ray pattern/pigment/spline internal functions not ported"** — the remainder.
- [ ] **"the ~11 % of cloud beams that a dispersive event disqualifies"** — check first: 0.257.0's
  per-member bundle weights may be this (then it is 5.7).

Carried over 2026-12-13 from the retired planning files (`TODO-completed.md` section 10), checked against the
code that day:
- [ ] **MEDIUM-STACK-LEVELS** — nested and overlapping dielectrics stop at level 0 (and its warning before the
  render, `priority_audit.h`). Left: levels 1 and 2, deferred at known-issues.md's ROADMAP section 7 entry,
  and a count, per run, of the rays that crossed an ambiguous overlap (10.1 item (7)).
- [x] **KEYFRAME-CURVES** — folded into FTSL-TIME (36 (c)), the user's answer (2026-12-13, QUESTIONS 10):
  smooth curves become FTSL functions of `t` for any number, so the `_at` tracks need no curves of their own.
- [ ] **MOVING-MEDIA** — media and volumes hold still under a shutter, and mode V renders only the frame's
  instant (10.1 (11), what its step 3 left open).
- [ ] **MESH-VERTEX-KEYS** — `mesh` motion keys naming same-topology vertex sources (a file a key, or a loom
  blob), so a vertex-animated mesh moves within the shutter; today it stays at the instant
  (tools/loom/DESIGN.md). With it, `movingRefused` (ftsl.h): `fur { on }`, `bald`, settle `collide` and a
  medium's `bounds { object }` refuse a moving object (10.1 (11), "Decided 2026-11-03").
- [ ] **CHARACTER-ANIM** — for animated characters: subdivision with displacement at render time, wrinkle
  maps, native FTSL blendshapes (10.1 (11), "Later"; creature/todo.md P7 is their user).
- [ ] **OIDN3-TEMPORAL** — OIDN 3's temporal model as a `-denoise-shot` strategy, once Intel releases it
  (10.1 (11)).
- [ ] **RECORD-CHANNEL-EXPR** — a record slot's right-hand side is an expression or a channel reference,
  never a mix of the two: channel names inside expressions (10.3 section 5).
- [ ] **EMITTER-PICK-TREE** — modes B, D and U (forward, BDPT, VCM) pick emitters from the power CDF
  (bdpt.h, vcm.h, render_cuda_dev.cuh), where mode R walks the light tree; BDPT's and VCM's direct-light
  connections could too. It is noted only inside a closed known-issues entry (many-lights, 10.5).
- [ ] **SPEC-CONNECT-REST** — analytic specular camera connections cover planes and mirror spheres (0.188.0)
  and a half mirror's transmitted side (0.451.3). Left: mirrored curved, smooth or instanced meshes, more
  than `kMaxMirrorPlanes` (64) planes, mirror-in-mirror, modes A and C (known-issues, PARTLY FIXED; 10.5).
  design.md still says only the reflected leg is built, stale since MODEB-PASSTHROUGH.
- [ ] **VEC3-GRIDS** — Vec3 volume grids and sparse grid storage (known-issues, inside a MOSTLY DONE entry),
  waiting on a Vec3 sample file and a use in the renderer (10.5, E4).
- [ ] **LOOM-FTSL-READ** (parked) — loom reads a `.ftsl` back element by element (`parse_document`, a
  round trip), not as a whole scene model (10.5); tools/loom/DESIGN.md's pointer to "§TODO J3c" now
  leads nowhere.

### 4.7 Bookkeeping: entries whose heading still says OPEN for finished work

Verify each against the code, then mark it DONE (or retitle it) in `known-issues.md`.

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
- [ ] **"the `gallery_rain` 600-frame mode-M flyby cannot start — the machine's COMMIT limit"** —
  re-test on the frame-at-a-time GPU path; it may be closed.

### 4.8 Not listed, on purpose

Notes and by-design entries (the GitHub `<video>` NOTE, the p99 anchor BY-DESIGN, `SetWindowTextW`,
`-gi-clamp`, the CIE side-table "don't retry", the timed-out-shell NOTE), work deliberately not
done (`PatOp::MatMulAdd`, GPU marching cubes, sweeps as an FTSL primitive), the environment (Nsight's
admin-locked counters, the one-off `build.bat` failure, the nvlddmkm teardown BSOD — a driver bug,
mitigated — and BUGCHECK-INTSTEER, two blue screens from a driver corrupting kernel memory, ftrace
ruled out; the MediaTek drivers updated and full kernel dumps on, should it recur), and data whose entries call it acceptable (the F-series SPDs, the material presets).

Decided against by the user, from the retired `open-work.md` (`TODO-completed.md` 10.5, its Excluded list): **C9**
Alembic (`.abc`) import, "don't do for now" (2026-07-24; a heavy SDK, and OBJ, glTF, FBX, STL and PLY
suffice); **J3b item 4**, an N-D input domain for records, not scheduled (2026-07-25; entangled with the
axis-labelled arrays, so doing it first would build a competing spelling). And not needed: **F7**, a
`-serve` streaming path, only if the raymarch ever moves to a process of its own.

## 5. ~~The paired-timing rule into `CLAUDE.md`~~ — done 2026-12-13 (QUESTIONS 7: yes)

`CLAUDE.md`'s Performance section now says to time paired, A B A B within one run, with each side's
warm-up discarded.

---

## Standing constraints (so a fresh session does not have to be told)

- Bump `VERSION` in the same commit as any observable change; no rebuild → no bump. Commit freely,
  **never `git push`**.
- Every render passes `-window-min` (never bare `-window`) and launches with
  `dangerouslyDisableSandbox`. Stop a render with `ftrace -stop <pid>`, **never** `taskkill /F`.
  Never blanket-kill a shared runtime by image name (python/node/dotnet/java) — only the exact PID.
- Scratch in `scraps/`, PNGs in `png/`; a flyby series gets its own `png/<setname>/`. What outlives
  its use there is pruned by `tools/clean_outputs.py` after every build (REFERENCE.md, *How long
  output is kept*).
- **A rig that is cited as evidence does not belong in git-ignored `scraps/`** — promote it to
  `tools/` and rewrite the references in the same commit, or the table is not re-derivable from a
  clean clone.
- `CLAUDE.md` is the user's (and local-only): change it only when asked.

## Measurement discipline (each of these cost something to learn)

- **Run the controls first, and let them veto the result.** A rig that cannot see the effect
  produces confident numbers that are pure artefact: a furnace built from `light area {}` renders a
  MIRROR as exactly 0.0000, and I nearly reported that blindness as a 4 % energy bug in a material.
  `tools/furnace_rig.py` prints its three known answers before it prints anything else.
- **Never measure reflection in an open scene** — use an enclosure. This is what made the
  "mode M renders glossy 2.7x darker" claim wrong, and it had the same tell (a mirror reading 0).
- **Run the baseline control before attributing a difference**, especially before concluding that
  something new is slow (see `TODO-completed.md` §6).
- Score per-ROI, never whole-frame; separate variance from systematic; hold confounds fixed by
  construction; time paired within a repetition with the warm-up discarded.
- When a quantity must be applied at N sites, **N > 1 is the bug** — build the funnel. The 0.323.0
  host/device slip was a four-site change made at three sites.
