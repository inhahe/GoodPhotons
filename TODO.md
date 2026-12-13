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
    **First, FTSL-ND-SLICE (2026-12-13).** FTSL fields already read `d4`..`d12`, and ftrace slices N-space
    through a rotation on the CPU and the GPU (`PatSlice`, `patApplySlice`, ndwarp.h `sliceOf`), but that
    rotation comes only from `-nd` / the viewer's sliders, one per scene, not from the file and not a function
    of `t`; FTSL has no N-D values of its own (loom keeps them: `mathnd.py`, `iso.SliceField`). Give an
    implicit (and any field site) its own slice block, written in the file, its angles and offsets
    expressions that may read `t` (folded once a frame as 36a's time programs are):
    `slice { dims 4  rotate xz 2*pi*t/6  rotate yw 2*pi*t/6  offset w 1.15 }` -- the Givens planes of
    `mathnd.py`, composed in the order written, `-nd` still overriding for the viewer. Then the gem's field
    is the 4-D gyroid in x, y, z, d4 under that slice, not a hand-expanded rotation, and loom's SliceField
    can emit the block instead of baking numbers (36d). Check: a slice block at a fixed angle renders byte
    for byte as the same rotation given by `-nd`, and as loom's baked expression.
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
    a. **DONE (0.479.0): `t` in field and pattern expressions** (RAIN-GYROID-4D's need). `t`, the frame's
       time in seconds, in an isosurface's `function`, patterns and the slots that take them, record
       expressions and a medium's density/ior; a path's frame i at i / its fps (else the scene's), a still
       at `-at <s>` (0 without). Each sub-expression of `t` alone is a time program, folded once a frame
       (on the device by each VM, `kTimeFold`), so a frame renders byte for byte its literal twin
       (`tools/check_ftsl_time.py`). A frame remakes what was made from what reads `t` (a Lipschitz
       estimate, a medium's majorant and grid, emitter weights, enclosures) and keeps the rest; the light
       side is not shared across times. Record-track drivers read the path's position as `progress`
       (`t` there is refused, naming it). design.md "The frame's time `t`". What remains of 36: b-e below,
       and RAIN-GYROID-4D (34), which can now be written.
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
37. **ANIM-ASSETS** (asked 2026-12-13) — import animated assets, in as many formats as can be done well, with
    their animation evaluated at the frame's `t` (36). Today ftrace reads OBJ, PLY, STL, glTF/GLB and FBX (ufbx)
    as STATIC geometry only: gltf.h skips skins, morph targets and animations, and the FBX bridge bakes the
    rest pose. USD/USDZ, Alembic and Collada are not read at all. An animated OBJ is a file a frame
    (`tools/obj_sequence_to_video.py`). (`.flx` is Autodesk Animator's 2-D FLIC variant, images and not
    geometry, so it has nothing to import.) In order:
    a. **The FTSL side, shared by every format.** A mesh block names its animation and maps the shot's time
       onto the clip's: `mesh { file "x.glb"  animation "Walk"  time (t - 2) * 1.5  loop }` (the clip's own
       time an expression of `t`; default: the first clip, `time t`, held at its ends; `loop`/`pingpong`).
       A mesh whose clip time reads `t` is re-evaluated every frame (positions, normals, its BVH refit, not
       rebuilt) and keeps the rest of the scene (36b's dependency rule); one that does not stays static.
       Under a shutter (36e) the clip is sampled at each sample's time, so deformation blurs exactly.
       Instancing: one animated asset drawn many times evaluates once a frame.
    b. **glTF/GLB animation**: node TRS channels (translation, rotation, scale; STEP/LINEAR/CUBICSPLINE
       samplers, quaternion slerp), skinning (JOINTS_n/WEIGHTS_n, inverseBindMatrices, skeleton root),
       morph targets (POSITION/NORMAL deltas, mesh and animated `weights`), several clips by name. The
       Khronos sample models (CesiumMan, RiggedFigure, AnimatedMorphCube, Fox) are the test set: each frame
       against a reference evaluator (e.g. Blender's or three.js's export of the posed mesh, or
       `pygltflib` + numpy) to a tolerance.
    c. **FBX animation** through ufbx, which already evaluates it: `ufbx_evaluate_scene` at the clip time,
       skin deformers and blend shapes, animation stacks by name. Same tests on FBX exports of the same
       rigs.
    d. **USD / USDZ**: vendor a reader rather than OpenUSD itself (a large build: TBB, its plugin system).
       Candidate: tinyusdz (Apache-2.0; USDA, USDC, USDZ; UsdGeomMesh, xforms, time samples, UsdSkel
       partly). Static meshes and materials (UsdPreviewSurface -> the spectral BSDFs, as glTF's PBR is
       mapped), then time-sampled points and xforms, then UsdSkel skinning. Decide by trying tinyusdz on
       Apple's USDZ samples and a Blender USD export; fall back to OpenUSD behind a build flag only if it
       cannot do what is needed.
    e. **Alembic (.abc)**: the format of baked vertex caches (cloth, fluid, rigid sims), so it suits a
       renderer well: per-frame points, no rig to evaluate. The official library (BSD) with the Ogawa
       backend only (no HDF5), plus Imath. Read PolyMesh/SubD with their time samples, xforms, UVs and
       normals. (Excluded 2026-07-24 for the SDK's weight, when static formats were the need; back in
       2026-12-13, the user leaving it to me: animation makes the sim-cache format worth its build, Ogawa-only
       keeps that moderate. After USD (d): if USD's time-sampled points already carry the user's caches,
       ask before building it.)
    f. **Collada (.dae) and the long tail** (3DS, older formats): only if asked, or through Assimp (BSD) as
       one catch-all importer for formats with no dedicated loader, its animation through the same (a).
    Each format: REFERENCE.md and FTSL.md document what is read and what is not (as gltf.h's header does
    now), and a check renders a posed frame of each test asset against its reference.

38. **RECORD-ND** (asked 2026-12-13; reverses the 2026-07-25 exclusion of J3b item 4) — multi-axis record
    inputs in FTSL. A record today (FTSL.md 7.5) is a bank of channels over ONE scalar domain
    (`grad = range 0-1 [ … ]`), sampled by one driver. Let a record span several named axes, each with
    its own domain, so one table varies with two or more drivers at once: a palette over (height,
    wetness), a material over (u, t), a lens table over (zoom, focus).
    - **One spelling with arrays.** The July note warned that doing this apart from the axis-labelled
      arrays would build a competing spelling. Those arrays exist now: an inline literal's nesting is its
      shape and its sample call takes one coordinate per axis (`[[a b][c d]](u, v)`), a named formal leaves an
      axis for the user (`[0 1](a)` … `mat(a=u)`), and commas follow one rule (0.475.3). A multi-axis
      record uses the same: its axes declared in order with their domains (e.g.
      `wear = range height 0-2, wetness 0-1 [ … ]`), each channel's stops nested one level per axis as
      an inline array's are, pins (`p:`) per axis, `interp` per axis or for all, and a call that names
      or orders its drivers as an array's does (`wear(height=y, wetness=f)`, `wear.reflect(y, f)`).
      A one-axis record is exactly today's.
    - **Sampling:** separable per axis (N-linear for `linear`, the monotone cubic per axis for `smooth`,
      `nearest` per axis), the same code a `grid` uses where it can be; colour channels interpolate
      in linear RGB as now. CPU and GPU, byte-identical to a `grid` of the same samples for `linear`.
    - **Everywhere a record is read:** material slot bindings, `from REC(driver)` bindings, record
      tracks on a `camera_curve` (several drivers, e.g. `progress` and `t`), patterns.
    - **loom:** `loom/record.py` parses and emits the same form (it already holds the generalized
      stop grammar), so a multi-axis record round-trips.
    - **Checks:** a 2-axis record against the equivalent `grid` and inline array (byte for byte,
      `linear`), against a hand-computed bilinear/bicubic value at chosen points, every existing record
      scene unchanged (`tools/parse_all_scenes.py`, `tools/check_bitid.py`), and the errors (a stop count
      that does not match the axes' shape, a driver for an axis that does not exist) named.

Then the rest of 4.2-4.6 in their order, 4.7's bookkeeping alongside whatever touches its entries.

### 4.1 Decisions the user owes (each blocks its fix)

Every decision still open across this file (this section's, §1's, §2's, §5's and 4.2's), each with its
choices and a recommendation, is collected in `QUESTIONS.md`.

### 4.2 Wrong, missing or silent output

- [ ] **GPU-PHOTON-LAUNCH-FAIL** — the forward photon kernel died with "unspecified launch failure"
  three times (modes M and B, 0.433.10, 0.434.8, 0.450.0), each beside another process's GPU
  renders; reruns alone clean, memcheck clean. Reproduce under the same load, then memcheck it there.
- [ ] **D-SILENT-EXIT** — one host mode-D render ended with no output and no image during a CUDA
  build; 13 reruns clean. The checks now print the exit code; reproduce under memory pressure.
- [ ] **THINLENS-VIGNETTING** (decided 2026-12-13, QUESTIONS 1 (a)) — every mode's thin lens takes the camera
  equation with natural vignetting (cos^4 falloff, `(pi/4)/N^2`), as mode A and the physical lens already do;
  the other modes' thin-lens renders darken toward the corners. known-issues.
- [ ] **GATHERAREA-TRANSPARENT's remaining limits** — an opaque, photon-holding surface hovering
  within the radius above another; Mix compounds.
- [ ] **EMISSIVE-VOLUME-SILENT, what is left** — GPU mode D falls back to the CPU on a fire; modes J
  and U refuse a fire (their light passes need fire-born subpaths, J's beams their own births); mode
  P refused until its composite is checked with a fire.
- [ ] **SPECTRAL-BUNDLE, what is left** — the other modes' media gates (the device's mode D among
  them); a fiber with a dispersive index (`hair.h` takes one `eta`).
- [ ] **ALICE2-CHEEK-DOT** — a pinprick dark dot on the Alice2 face in front of each ear.
- [ ] **"`-dual-scatter` drops the coat's indirect illumination"** (its part 2).
- [ ] **"`cavity` reads 0 in BOTH preview rasterizers"** — not mechanical.
- [ ] **"mode `W` is NOT noise-free at `-spp 1` when the scene has a medium"** — the fog term is
  still a Monte-Carlo free flight.
- [ ] **"Headless-spawned `-window` render on gallery.ftsl hangs with no output"** — to investigate
  (compare CLAUDE.md's note on the sandbox's non-interactive window station).
- [ ] **"`scenes/gallery_settled.ftsl` OOMs — but ONLY when the 600-frame flyby is in the camera
  selection"** — re-test: the GPU path now renders a frame at a time; the CPU path may not.
- [ ] **"rainbow phase — `SpecVtx::term` ... is HG-only"**.
- [ ] **"`phase rainbow` — the 2048-bin uniform-in-mu table under-resolves large droplets"**, and
  monodisperse supernumeraries read as a white arc.
- [ ] **"forward mode B barely converges the water-droplet rainbow"**.
- [ ] **"interactive raster fly-viewer can peg all cores / grow RAM when orphaned"**.
- [ ] **"Mode M renders Alice ... far from mode D, differently on each device"** — 20 M photons
  closed most of it (the GPU still ~9 % dark): re-measure, then fix or close.
- [ ] **"Residual: hue lost at true underflow"** — see-through on a very deep stack (minor).
- [ ] **"a `curve`'s azimuthal `v` is a PER-SEGMENT frame, not parallel-transported"**.
- [ ] **"an `sdf` over a self-overlapping mesh is exact outside but not inside"**.
- [ ] **loom's reader does not parse `include`** — `tools/loom/loom/grammar/reader.py` parses its own typed
  `ftsl.epeg`, so a hand-authored scene with an `include` cannot round-trip through loom's editor.

### 4.3 Estimator approximations and accuracy debt

- [ ] **BDPT-MIS-TR** — mode D's MIS weights take every connection edge's transmittance as 1 in a
  medium.
- [ ] **UPBP-W** — three approximations in mode J's merge weight (variance only).
- [ ] **"VCM vertex-merge needs a gather-side shading-normal reweight that M/S don't"** — the
  asymmetry is not understood.
- [ ] **"`-radcache` is opt-in because it is *approximate*"** — residual on caustics/specular; not
  deterministic across frames. Also its item 4: the cache reaches one code path, not the GPU kernel nor the
  scalar `radiance()` (a warning since 0.190.1; TODO-completed 10.5).
- [ ] **"mode-R GPU GRIN has a small bent-region float-vs-double residual"**.
- [ ] **"GRIN tech debt (Phase-1 semantics carried forward)"** — only primary rays bend, and the
  rest of that entry's list.
- [ ] **"mode `W` picks a dielectric's dominant branch, it does not fork"**.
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

- [ ] **GROOM-SILENT-OOM** — the groom tool can exit without a word when memory is short.
- [ ] **GROOM-DRAG-UNTESTED** — the groom tool's drags have no automated test.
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
- [ ] **"loom preview server (`-serve`) is resident-process only"**.
- [ ] **"HIP alias block deliberately omits `__shfl_sync`"** (HIP is untested anyway).

### 4.5 Performance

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

- [ ] **FIRE-NEE-STRATA-COST** — one fire light sample costs up to 32 traversals.
- [ ] **Fire births** (EMISSIVE-VOLUME-SILENT's efficiency debt) — drawn uniformly over the box;
  drawing them from mode R's emission grid (`EmissiveVolume::cellW`) makes beta nearly constant.
- [ ] **"mode `D` has no resident multi-camera session"** — a flyby re-uploads the scene per frame.
- [ ] **"the beam-map build is host-only and single-threaded"**.
- [ ] **"a mesh-bound medium's voxelisation is 86 % of `gallery_rain`'s load"** — its triangle pass
  is serial.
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
- [ ] **MOTION-LIGHT-RIGID** — a spot, beam or aimed light its keys stretch unevenly, and a sun or
  sky in a moving group, stay at the instant.
- [ ] **ROUTE-D-GPU-STREAM** — on the GPU, mode J's renderer with every path routed D draws other
  random streams than mode D in a scene without media (unbiased; the host is byte-identical).
- [ ] **PER-OBJECT-MODES** — ~~emissive surfaces and bare mesh instances cannot be tagged~~ (done,
  0.441.0); only D and
  J route (U and the unidirectional modes are separate renderers).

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
