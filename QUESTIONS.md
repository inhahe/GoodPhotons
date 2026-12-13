# Questions for you, from TODO.md

Every open item in `TODO.md` that waits on your decision, as of 0.451.28 (2026-11-25). Each says what it
is, the choices, and what I'd recommend. Write your answer under each (or just tell me), and I'll act on
it and move the item along in `TODO.md`. The detail behind each is in `known-issues.md` under the ID given.

---

## 1. THINLENS-VIGNETTING: one camera equation for a thin lens, or not?

Through a **thin** lens (`aperture`, or `lens <mm>` with `fstop`), mode A records the lens image's
*irradiance*: its corners fall off as a real lens's natural vignetting does, and its absolute scale is the
camera equation's `(pi/4)/N^2`. Every other mode's thin lens records *radiance*: flat to the corners, on a
different scale. (A physical `lens { }` already agrees between modes A and R.) Measured on a 35 mm f/4
lens: mode A / mode R about 0.038 overall, varying 0.86-1.14 of that between corners and middle.
Auto-exposure hides the scale, so what you see is mode A's darker corners.

- **(a)** Every mode's thin lens takes the camera equation with natural vignetting (cos^4 falloff), as
  the physical lens already does. Physically right; darkens the corners of every existing thin-lens
  render outside mode A.
- **(b)** Mode A's thin lens drops its falloff and records radiance like the rest. Every existing mode-A
  thin-lens render brightens toward the corners.

My recommendation: **(a)**: it is what a camera does, and it makes the thin lens match the physical one.

Your answer: **(a)** (2026-12-13).

---

## 2. The tone map's hard clip: add the highlight shoulder?

`filmToRgb8` maps linear light to 8-bit by `clamp(sRGB(x * exposure))`, a hard clip with no rolloff, so
highlights blow out to pure white and the auto-exposure is forced to act as a clipping control (the root
of the exposure flicker the anchor studies chased). The measured fix is a knee that is exactly the identity
below `k = 0.90` and rolls off smoothly above it. On 167 ordinary renders, exposure untouched, 99.4 % of
pixels stay bit-identical (the worst render 99.0 %), blown-white pixels drop 10x (0.32 % -> 0.03 %), and
worst-case flyby flicker improves another 9 %. It is a small but real look change, applied at all four tone
sites (the PNG writer, the ANSI preview, and both rasterizers).

- **(a)** Make the k = 0.90 shoulder the default.
- **(b)** Add it as an option (say `-shoulder 0.9`), default off.
- **(c)** Leave it.

My recommendation: **(a)**.

Your answer: **(a), with an override** (2026-12-13): the k = 0.90 shoulder by default, and a parameter to set
another k (or none). Asked first which is truer to life: a raw digital sensor clips hard, but film
and every camera's JPEG roll the highlights off, so a photograph has a shoulder. HDR output is
unaffected (`-hdr`'s PFM is scene-linear, unclipped). Also asked for, as TODO entries: OpenEXR
output and HDR display output (HDR10 video, HDR AVIF stills).

---

## 3. GLOW-LIGHT-MODES: gallery_rain's grid and stands, lit or glow-only?

Since 0.442.0 every emissive surface is a light in every mode, unless it says `glow_only on` (then it
glows but lights nothing). `gallery_rain`'s `gridground` and `wirecage` emissive pieces need a choice:
**lit** (they light the scene around them) or **`glow_only`** (they just glow). You wanted to choose from a
frame rendered each way. I can render that pair whenever you like; say the word.

Your answer (lit / glow_only, for each, or "render the comparison first"): **lit** (2026-12-13), after the comparison in `png/glow_compare/` (rendered 2026-11-14, not shown
until then).

---

## 4. GAP-MERGE-RADIUS: build an adaptive merge radius for modes J and U?

Beside a millimetre gap whose inside is lit (a plate 1 mm over a floor, emitting down into the gap), a
mode J/U merge's disc at the default radius reaches into the gap's trapped light, about a thousand times
denser, and reads the plate 2-3.6x too bright. It is a consistent estimator's radius bias: it falls as the
radius shrinks over a render (slowly), and `-pmradius 0.02` brings it to 1.005-1.016. The only full fix
is a per-query adaptive radius, which VCM's MIS weights don't support cleanly: either the weights stop
summing to one (a bias of its own), or they must be evaluated over every path vertex (far slower). Every
merge would also pay a nearest-neighbour search, and small radii are noisier.

- **(a)** Build it anyway.
- **(b)** Close it as won't-fix (documented; `-pmradius` is the workaround).

My recommendation: **(b)**: only a lamp shining into a slit shows it.

Your answer: **(b)** (2026-12-13): won't-fix, `-pmradius` the workaround.

---

## 5. The gallery_rain 960x540 flyby: launch it, and with hair LOD or not?

1147 frames, mode M at the final recipe. Four scattered frames render clean. Two decisions:

- **When to launch.** It owns the GPU for about two days, and another GPU job beside a long mode-M gather
  is what killed an earlier run, so nothing else can use the GPU meanwhile.
- **Whether to LOD Alice's hair.** About 44 h of the GPU time is the hair (5.75 s/spp at 20 M photons).
  An LOD (camera-side stochastic fade, plus fewer segments and strands) would cut that, but only once the
  strands match the molded base at flyby scale; otherwise the fade is a visible colour step.

Your answer (launch now / later / when I say; LOD yes / no): **Launch when the user says** (2026-12-13); 44 h is acceptable. No fewer segments or strands.
**LOD yes, once the molded hair shell is recoloured to match the strands** (the shell's
luminance 86 / hue 54 deg against the strands' 81 / 71 deg is what made a fade visible).

---

## 6. Alice's hair: the look

The groom tools are built and her v3 hair renders, but the look is yours to call: **lock size,
fringe/part, colour** (calibrated under the hall's light rather than the test suns), and the
**`beta_m` / `beta_n`** roughness values. I need your feedback on a render to adjust these; I can make a
close-up under the hall's light first.

Your answer (or "render a close-up first"): "Render the close-up" (2026-12-13): `scraps/_alice_closeup.ftsl`, gallery_rain's own light, mode R
on the GPU, into `png/alice_closeup/`. (Asked too whether the hair's definition depends on its
light: it does not -- pigment and fibre roughness are physical; the look is a matter of taste.)

---

## 7. May I add the paired-timing rule to CLAUDE.md?

"Time paired within a repetition, with the warm-up discarded" is a standing measurement rule that today
lives only in `TODO.md`'s last section. It belongs in the project's `CLAUDE.md`, which is your file, so I
haven't touched it.

Your answer (yes / no): **yes** (2026-12-13).

---

## 8. RTCORES-FALLBACK-ROOM: set aside room for the CUDA fallback of a render on the RT cores?

A render on the RT cores (`-rtcores auto`) whose launch fails partway goes to the CUDA kernel for the rest
-- a gather launch, a photon pass's first, mode R's. The VRAM budget weighs each route at its OptiX stack
alone, and the CUDA kernel can need more local memory than that (mode R: 23 KB a thread against 12.8), so on
a card the render has filled, the fallback's first launch can find no room and fail the render instead of
finishing it. Measured on an RTX 4090 (the preflight's figures): mode R on the RT cores budgets 2.37 GB of
local memory, 3.76 GB with its fallback; mode M 3.70 against 3.98.

- **(a)** Keep it as is: every render on the RT cores keeps that room for its scene, and the rare launch that
  fails on a full card ends the render (as under `-rtcores on`).
- **(b)** Weigh both: the fallback always has room, and every render on the RT cores loses that much
  (1.4 GB in mode R) -- mode R's smaller stack would no longer let a larger scene fit.

My recommendation: **(a)**: a launch failing on the RT cores is itself the rare case (a driver fault, the
card out of memory already), and (b) would give up for it the room the smaller stack bought every render.

Your answer: **(a)** (2026-12-13).

---

## 9. May I force-kill ftrace pid 56672 (a stuck OptiX compile)? -- only if it is still running

At 03:47 on 2026-12-09 I started an experiment: mode B's specular splat compiled into the OptiX forward
programs, to see how long the driver takes to compile them (TODO 6b). It is still inside that compile, now
running as `ftrace.locked.144512007.exe`, because build.bat moved the old binary aside. At 05:25 it held
**77 GB of committed memory**. That leaves only 8 GB of the machine's 128 GB of commit free, so other
renders fail to reserve their GPU stacks (`cblCudaReconfigureLocalMemory failed with out of memory`) and
check_rtcores can't run. A `ftrace -stop 56672` is pending, but it can only take effect once the compile
returns. CLAUDE.md forbids `taskkill /F` on any ftrace, so I have left it running. The process holds no
kernels in flight (it is in the host-side compile), which is the case CLAUDE.md's rule guards against.

Your answer (yes, kill it / no, wait): **yes** (2026-12-10). By then it had exited on its own; nothing was killed.
**yes** again (2026-12-13); moot, the process had exited on its own.

---

## 10. KEYFRAME-CURVES: does FTSL still need smooth keyframe curves?

FTSL's `_at` tracks (a camera's fov, focus, f-stop and orientation, keyed by time) are piecewise-linear: the
speed jumps at every key, and there are no tangents, interpolation types, extrapolation or Euler filter. The
retired roadmap planned them (its item 11, step 2), before loom became the way to animate a scene: loom's
signals are smooth curves of any shape, emitted into each frame's scene, and `camera_curve` already flies a
smooth (Catmull-Rom) path.

- **(a)** Build them: `_at` tracks gain an interpolation per track (linear, smooth, stepped) with
  tangents, so a scene written by hand animates smoothly without loom.
- **(b)** Leave FTSL's tracks linear: smooth animation is loom's job, and `_from` record tracks already
  offer `interp smooth` for a camera scalar.

My recommendation: **(b)**: a record track's `smooth` and loom cover it, and a second curve system in FTSL
would be one more thing to keep in step with loom's.

Your answer: Not a question any more (2026-12-13): with FTSL-TIME (QUESTIONS 12, (c)), smooth curves become
FTSL functions of `t` for any number, so KEYFRAME-CURVES folds into TODO 36 (c).

---

## 11. LOOM-GRID-STRING: let loom take FTSL's array spelling as a string?

FTSL writes an N-D table as nested brackets, `[[1 2 3][4 5 6]](u,v)` (the nesting is the shape). Python cannot
parse `[1 2 3]` (it needs commas), so loom writes the same table as `Grid([[1, 2, 3], [4, 5, 6]])`. loom
already holds FTSL's parser for these values (`loom.grammar.values.parse_value`, which reads `.ftsl` files
back), but `Grid` does not use it: its docstring shows `[[0 1 2][3 4 5]]`, and passing that string raises
`could not convert string to float: '['`.

- **(a)** `Grid`, and loom's other value inputs, accept the FTSL spelling as a string through that parser:
  `Grid("[[1 2 3][4 5 6]]")`.
- **(b)** Keep loom to Python lists, and correct the docstring.

My recommendation: **(a)**: the parser exists, it is one spelling across the two, and a table copied out of a
`.ftsl` file then works in loom as it stands.

Your answer: **(a)** (2026-12-13), and its entries should be able to be variables, DAG nodes and
expressions: done (loom, 2026-12-13; TODO-completed.md 11), parsed without eval().

---

## 12. LOOM-FTSL-UNIFY: one language for a scene and its motion?

Today a moving scene is written in Python (loom), which writes one `.ftsl` file a frame. ftrace reads each
frame as a fresh scene, and must find what is unchanged by hashing what it builds (the frame cache), where a
scene that said how it moves would tell it outright. You asked whether loom and FTSL should become one.

- **(a)** FTSL absorbs loom: functions, loops, modules and numerics in ftrace. That means rebuilding
  Python and its libraries (numpy, PIL, pybullet for `settle`, the audio analysis) inside the renderer.
- **(b)** FTSL as a template with Python inside (Jinja-like tags, or escapes to Python code). ftrace
  would have to run Python: embedding it was rejected on 2026-11-03 (it ties ftrace.exe to one Python
  and NumPy build, and a Python crash takes the render down). Expanding a template a frame still makes
  a text a frame, and adds a third syntax.
- **(c)** Time in FTSL; Python for generation. A number anywhere in FTSL may be an expression in the
  shot's time `t`: transforms, material values, light power, a field's `expr`. loom's signal
  vocabulary (ramps, sines, noise, eased curves; record tracks already exist) becomes FTSL functions.
  - One file describes the whole shot, and ftrace evaluates it a frame at a time. It knows from the
    file which blocks depend on `t`, so it builds the rest once (ANIM-UNIFY stage c, exactly rather than
    by hashing). It keeps the light side when nothing the light depends on moves (stage d).
  - loom stays the Python library for what a scene language should not do (procedural meshes,
    simulations, audio and data analysis, generative layouts, the live viewer). It writes one `.ftsl`
    a shot, its Signals emitted as expressions in `t` rather than baked a frame, plus assets.
  - What cannot be an expression (a simulation stepped in Python) becomes a per-frame cache the one
    file reads, as `-bake-elastic` already does.

My recommendation: **(c)**. It removes the awkward part, the text a frame, without rebuilding Python in
ftrace or running Python inside it. Its first step is small and is what RAIN-GYROID-4D needs anyway: `t`
in field and pattern expressions, with each frame's `t` taken from the camera path (frame i / fps). The
gyroid then turns inside gallery_rain.ftsl itself, rendered by `-camera fly` in one process.

Your answer: **(c)** (2026-12-13). Planned as TODO.md 36, FTSL-TIME; RAIN-GYROID-4D (34) is its first use.
