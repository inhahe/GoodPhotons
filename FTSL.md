# FTSL — the Forward-Tracer Scene Language

FTSL is the block-structured text format the raytracer loads with `-in scene.ftsl`.
It populates the in-memory `Scene` + `Camera(s)` instead of a hand-written C++ builder.
This is the complete reference; the loader lives in `src/ftsl.h`.

> **Scope note.** This documents what the parser in `src/ftsl.h` actually accepts.
> Where a keyword is easy to get subtly wrong (value continuations, `key=val` vs
> bareword, `mod` not being a function, …) it is called out explicitly.

---

## 1. Lexical structure

- **Comments**: `#` **or** `//`, to end of line (anywhere). There is no `/* … */`:
  newlines are significant here (they end statements), so a comment able to cross a
  line would delete the separators it crossed. A `/*` in a scene that fails to parse
  is diagnosed by name rather than left as a mystery syntax error.
  A marker is only recognised at the **start of a token**, so `a//b` stays one
  bareword — quote paths (`"…"`) as everything in the corpus already does and `//`
  inside them is untouched.
- **Whitespace**: spaces / tabs / newlines separate tokens. Newlines terminate
  statements, but several `key value` pairs may share one line.
- **Strings**: `"double quoted"` — used for block names and quoted expressions.
- **Braces**: `{ … }` open a block body or a nested sub-block.
- **Barewords**: any run of non-space, non-brace, non-quote, non-`#` characters (a
  `//` *inside* one does not split it — only a `//` that begins a token starts a
  comment). A
  bareword is a *number* iff `strtod` consumes all of it (`-1`, `0.999`, `1e30`).

### 1.1 Statements and value continuations

A statement is `key value…`. The parser reads the **first** value token
unconditionally, then keeps consuming *continuation* tokens — a token that is a
**number** or contains an `=` (a `key=val` named param) — and stops at the next
bareword, which begins the next statement's key.

Consequences you must know:

- Vectors work because they are numbers: `origin 0 0 0  u 1 0 0` parses as two
  statements on one line.
- A trailing option that is a **bareword** starts a *new* statement and will NOT be
  folded back into the previous one. This is why axis/scale options use `key=val`
  form: `uv planar axis=y` (correct) vs `uv planar y` (the `y` becomes a stray
  statement). See §9. The stray no longer passes unnoticed — nothing in the loader
  reads a key called `y`, so the unknown-key check (§1.3) reports it.
- A `{` after a value opens a nested block whose *type* is the preceding word (or the
  statement key if none): `film { … }`, `table { … }`, `coat { … }`, `lens { … }`.
- A slot that takes ONE number (`eta`, `opacity`, `beta_m`, …) refuses anything else that is
  not a record or material property it can read (`gold.roughness`, §7): until 0.377.1 a stray
  word read as 0 there, or as its leading digits (`3x` as 3), and 0 is a quiet, plausible
  value -- `opacity` made the fur vanish.

### 1.2 Top-level block syntax

```
blocktype ["name"] [subtype] { … }
```

- `spectrum` is special: `spectrum "name" = <spectrum-expr>` (needs the `=`, no braces).
- `light` takes a **subtype** bareword: `light area { … }`, `light spot { … }`, etc.
- All other blocks are `type ["name"] { … }`.

### 1.3 Unknown keys are reported

The loader tracks which statements a builder actually read. Once the scene is built,
anything nobody looked at is reported to stderr:

```
[ftsl] warning: myscene.ftsl: sphere: unknown key 'priority' on line 42
[ftsl] warning: myscene.ftsl: material "gold" > coat: unknown key 'thicknes' on line 51
```

This is a **warning, not an error** — the scene still renders, so an older file
carrying a stale property keeps working. But it is worth heeding, because the
alternative failure mode is the bad one: an unread property does *nothing*, so a
typo, a property written on the wrong block (`priority` is a **material** slot, not a
geometry one), or a generator that has drifted from the grammar quietly produces a
**wrong image** rather than a complaint.

The report names the enclosing block and nests with `>` for inner bodies. When a
statement itself is unread the loader reports only that line and does not descend into
its body — the body is unread by construction, and listing every child would bury the
one line you actually have to fix.

A few bodies are consumed as a flat token dump rather than as key/value statements —
`data { … }`, `palette { … }`, a spectrum `table { … }`, and a `record` body (whose
channel names the author invents) — so no key inside them can be "unknown".

### 1.4 Conditional blocks (`prefer { … } else { … }`)

A top-level `prefer` node holds ordered **branches**, each a complete list of top-level
blocks. The loader trial-builds them in order and keeps the first branch that is
**renderable under the active render mode**, splicing its blocks into the scene as if
they'd been written inline; if none qualify, the last branch is used as the fallback.

```
prefer {
    camera "cam" { … mode D … }
    medium  "gas" { … }            # plain (non-GRIN)
} else {
    camera "cam" { … mode B … }
    medium  "gas" { … ior … }      # GRIN version
}
```

Rules:

- `else` chains **flat**: `prefer { A } else { B } else { C }`. A branch may **not**
  contain a nested `prefer` (the parser errors).
- Each branch must have at least one block.
- Only **cameras** and **media** carry mode-support constraints today: GRIN media
  (`medium … { ior … }`), which the bidirectional modes (`D`, `J`, `U`) refuse;
  non-rectilinear cameras (`projection fisheye/…`), which `A`, `C`, `D`, `J` and `U` refuse;
  and volumetric emission (a `temperature` medium, "fire"), which only `A`, `B`, `C`, `R` and `D`
  render (REFERENCE.md, `-on-unsupported`, has the whole table). A camera with a physical
  `lens` is judged in the mode it will render in -- `R`, `D` or `J`, as the run routes it.
  Everything else always builds.
- Resolution distinguishes a branch that **builds but can't be rendered** by the active
  mode from one that **fails to build** (an authoring error — unknown material, missing
  texture, mistyped glass). Only the former is a usable fallback: when no branch is
  renderable the last branch that *built* is kept, and if **no** branch builds the load
  **fails** with the builder's error instead of yielding an empty scene.
- Resolution logs `[prefer] branch N cannot be rendered (<reason>); trying the next`,
  `[prefer] branch N FAILED TO BUILD (<reason>)` and `[prefer] using branch N of M`.
- With more than one `prefer` node, resolution repeats until the choices stop changing,
  so a later node's unbuildable branch can't mis-attribute a failure to an earlier node.

The CLI flag `-on-unsupported error|fallback|strip` is a separate, lower-priority
safety net applied *after* prefer resolution, for when the finally-selected mode still
can't render a feature (see the command-line reference).

---

### 1.5 `include "file.ftsl"` — split a scene across files

```
include "alice_hair.ftsl"          # this file's top-level blocks are spliced in here
```

A top-level statement (no braces) naming another `.ftsl` file. Its top-level blocks are
**spliced in place**, exactly as if the file had been pasted at that line, so names cross the
boundary in both directions: a `fur` in the main scene can grow `on` a mesh defined in the
included file, and the included file can use a `material` the main scene declared earlier.
Includes nest, and one may sit inside a `prefer { … } else { … }` branch.

**Where the path is looked for**, in order: (1) beside the **including** file — so a scene and
its parts move together, and a part in a subdirectory can say `include "../shared.ftsl"`;
(2) the scene's ordinary asset search path (cwd, the root scene's directory and its ancestors,
the exe directory), so a scene can include from wherever its meshes and textures already live.

**Errors name the including file and line.** A missing file:
`scene.ftsl:5: include "no_such.ftsl": cannot open the file (looked beside scenes and on the
asset search path)`. A cycle is refused with the whole chain:
`b.ftsl:1: include cycle: a.ftsl -> b.ftsl -> a.ftsl` (on the resolved, normalised path, so
`./x.ftsl` and `x.ftsl` are the same file).

**Assets an included file names** (a `mesh { file … }`, a `texture`, a `file:` spectrum, a
medium's grid) are also looked for **beside the included file**, after the root scene's own
search path (since 0.449.11) -- after it, so no path that resolved before now finds another
file. So a part kept in a directory of its own, with its meshes and curves beside it, loads from
anywhere, blocks inside its `prefer` branches included; a part beside the scene naming
`meshes/…` resolves as it always did. `tools/check_include_assets.py` holds it.

**Opening a part on its own.** A file written to be included usually has no light and no
camera, because the including scene supplies both. Since 0.369.0 the preview opens it anyway
(`ftrace alice_hair.ftsl`, or `-raster` / `-explore`): it lights the part with the model
viewer's photo studio (`light env { kind studio }`) and frames it the way it frames a bare
mesh, and says it did both. A render of the part on its own still fails with `scene has no
light` (§11); include it from a scene that has lights for that.

Validated by `tools/include_rig.py`: a scene split across two files, nested through a
subdirectory, and included from inside a `prefer` branch all render **byte-identical** to the
same scene in one file; the cycle and the missing file fail with the messages above.

## 2. Units and the `scene` block

```
scene { units meters  spectral 360 830 1 }
```

| key | values | default | meaning |
|---|---|---|---|
| `units` | `meters`/`m`, `centimeters`/`cm`, `millimeters`/`mm`, `inches`/`in`, `feet`/`ft` | `meters` | all authored **lengths/positions** are scaled to internal metres at load time |
| `spectral` | `<lo> <hi> <binWidth>` | `360 830 1` | only the **bin width** is applied; the engine range is fixed at 360–830 nm (a warning prints if `lo/hi` differ) |
| `default_mode` | a mode letter (`A`/`B`/`C`/`D`/`U`/`M`/`R`/`W`/`P`/…) | *(none)* | the render mode used when nothing else picks one. Resolution order: `-mode` (CLI) → a camera's own `mode` → `default_mode` → built-in `B`. `W` is not a transport mode of its own — the loader rewrites it to `R` and switches on the deterministic Whitted estimators for the whole run (a CLI `-mode` still overrides it) |
| `fps` | `<n>` | *(none)* | default frame rate for flyby animations, read by assembly tooling (e.g. `showcase_flyby.py` when `--fps` is omitted). Overridable per-flyby with `fps <n>` on the `camera_curve`/`camera_path`/`camera_orbit` block. It also times the frames for a scene that reads `t` (frame *i* at *i*/fps seconds, §6.2); in a scene that does not, it does not affect rendering |
| `motion_interval` | `<a> <b>` (frames) | *(none)* | the span, in frames relative to the frame's own instant (0), over which every group's `motion` keys are spread evenly (§13.1). Must contain 0, with `b > a`: `-0.5 0.5` centres the keys on the frame, `0 1` starts them there. Required by any `motion` block |
| `cavity_radius` | `<len>` | 2% of the scene's AABB diagonal | reach of the `cavity` pattern probe (§6.1). Enclosure has no intrinsic scale, so this *is* the look; the derived default is a starting point and prints a line saying so. Ignored unless some material reads `cavity` |
| `cavity_samples` | `<n>` | `16` | probe rays per shading point for `cavity`. The direction set is deterministic, so this also caps the number of distinct values the variable can take |

Directions (`up`, `normal`, `dir`, `axis`) are **not** unit-scaled — only points and
lengths are. There is one `scene` block (extra ones are also scanned but the last
`units`/`spectral` win).

---

## 3. Spectrum expressions

A spectrum expression appears after `spd`, `reflect`, `ior`, `absorb`, `emit`,
`substrate_k`, `sigma_a`, `sigma_s`, and in `spectrum "name" = …`.

| form | meaning |
|---|---|
| `<number>` | constant (flat) spectrum |
| `blackbody <K>` | Planckian radiator at K kelvin (default 6500) |
| `ior <n>` | constant index of refraction (default 1.5) |
| `whitewall [r]` | neutral diffuse reflectance (default 0.75) |
| `redwall` / `greenwall` | the Cornell-box side-wall reflectances |
| `gaussian center=<nm> sigma=<nm> amp=<a>` | a Gaussian emission/reflectance band |
| `shortpass edge=<nm> slope=<nm> amp=<a>` | a soft short-pass edge |
| `rgb <r> <g> <b>` | sRGB-linear triple → reflectance via Jakob-Hanika upsampling (see §3.5 for the other heads) |
| `rgb:<name> <r> <g> <b>` | the triple through a scene-declared `upsample "<name>"` (see §3.6) |
| `glass:<name>` | dispersive glass IOR curve (see §3.1) |
| `metal:<name>` | measured metal reflectance (see §3.2) |
| `reflectance:<name>` | measured natural diffuse reflectance (see §3.3) |
| `preset:<illuminant>` | a named light SPD (see §3.4) |
| `spectrum:<name>` | reference to a previously declared `spectrum "name"` |
| `file:<path>` | a measured CSV curve `wavelength_nm,value` (comma or whitespace, `#` comments, header rows skipped) |
| `table { <λ>:<v> <λ>:<v> … }` | inline piecewise-linear tabulated curve |

`gaussian`/`shortpass` use `key=val` params (their values are continuations). The
`table` body is a flat list of `λ:value` tokens.

### 3.1 `glass:<name>` IOR curves

`BK7`/`crown`, `SF10`/`flint`, `crystal`/`F2`/`leadglass` (dense lead crystal),
`tableware-crystal`/`lead-crystal`/`LLF1` (glassware lead crystal),
`silica`/`fused-silica`/`quartz`, `sapphire`, `diamond`, `water`, `ice`,
`acrylic`/`pmma`, `polycarbonate`/`pc`, `xenon`/`Xe` (gas at STP),
`xenon-lamp`/`xenon-arc`/`xenon-operating` (a running short-arc lamp's fill),
`cubic-zirconia`/`cz`/`zirconia` (the fake diamond, measured: n_d 2.15, fire 0.060),
`titania`/`tio2` (titanium dioxide as a thin film, measured: 2.92 at 360 nm, 2.44 at 550 --
the index for a titania coating's `film_ior`).

### 3.2 `metal:<name>` reflectances

`Au`/`gold`, `Ag`/`silver`, `Cu`/`copper`, `Al`/`aluminium`/`aluminum`,
`Cr`/`chromium`/`chrome`, `brass`.

### 3.3 `reflectance:<name>` natural diffuse

`leaf`/`vegetation`, `skin`/`skin-light`, `skin-dark`, `snow`, `soil`/`dirt`,
`brick`/`red-brick`, `concrete`.

### 3.4 `preset:<illuminant>` light SPDs

- Parametric: `bb<K>` (e.g. `bb6500`, Planckian), `led<K>k` / `led-<K>k` (phosphor LED
  at a colour temperature, e.g. `led4000k`).
- Named: `sun`, `daylight`/`d65`, `a`/`incandescent`, `led`, `led-warm`,
  `fluorescent`/`cfl`, `f2`/`cool-white`, `f7`/`daylight-fl`, `f11`/`triphosphor`,
  `hps`/`sodium`, `lps`/`sodium-low`, `mercury`/`hg`, `metal-halide`/`mh`.

### 3.5 Colour heads — picking an upsampler

A colour is three numbers; a spectrum is a curve. Turning one into the other is
**upsampling**, and there is no single right answer — so the head you write picks the
method. Each comes in all three colour spaces (`rgb…` / `hsv…` / `hsl…`; hue is in
turns and wraps, s/v/l in `[0,1]`).

| head | method | reach for it when |
|---|---|---|
| `rgb` | Jakob-Hanika sigmoid fit | the default; smooth, physical, accurate |
| `rgbmeng` | Meng 2015 smoothest metamer | the reflectance will be re-lit by a strongly non-D65 source, or dispersed — it is the *smoothest* spectrum of that colour, so it has the fewest features to exaggerate |
| `rgbsmits` | Smits 1999 tabulated basis | matching a classic renderer's look; lower fidelity by design |
| `rgbbox` | calibrated 3-box | cheapest; three rectangular bands |
| `rgbillum` | Jakob-Hanika illuminant | the colour is an **emitter**, not a reflectance — unbounded magnitude, integrates under the bare observer |
| `rgbline` | dominant-wavelength line | near-monochromatic emission, so glass will disperse it into a spectrum (`rgbline r g b [sigma]`) |
| `rgb:<name>` | your own — see §3.6 | none of the above is what the scene means |

The first five are reflectances; `rgbillum` and `rgbline` are emission forms. Every head
is accepted everywhere a spectrum expression is, *and* as a record channel's inline-colour
tag (§9.2) — one shared list, so the two can't drift.

**A component may exceed 1.** The five reflectance heads model a curve that is bounded by
1 by definition, but the `rgb` head is not reserved for reflectances — the same head fills
spectral slots that are physically **unbounded coefficients**: a dielectric's `absorb`
(Beer-Lambert σₐ in 1/m), a `medium`'s `sigma_a`/`sigma_s`, a `hair`'s `sigma_a`, a metal's
`substrate_k`, an `ior`. So an over-unity triple is **factored**, not clamped: the largest
component is divided out as a scalar magnitude, the remaining in-gamut colour is upsampled
by whichever method the head names, and the magnitude multiplies the result. Hue and the
relative depth between channels — the whole content of the number — survive, and a triple
already inside `[0,1]` is untouched (bit for bit). Negative components still floor to 0.

> Through 0.199.4 these were **clamped to `[0,1]`**, silently. `absorb rgb 22.3 79.3 70.6`
> became `(1,1,1)`, i.e. a flat, colourless 1/m absorption — 95% transmittance across a
> 5 cm stone — so a deeply saturated gem rendered as *clear glass*. If a scene of yours
> leaned on that clamp (wrote a value above 1 and expected white), divide it down.

### 3.6 `upsample` — supplying your own

```
spectrum "prim_r" = gaussian center=620 sigma=40
spectrum "prim_g" = gaussian center=540 sigma=40
spectrum "prim_b" = gaussian center=460 sigma=40

upsample "basis" { expr "r*spec:prim_r(w) + g*spec:prim_g(w) + b*spec:prim_b(w)" }

material "m" { type diffuse  reflect rgb:basis 0.25 0.55 0.85 }
```

`expr` is a §6.1 pattern expression, but over a **disjoint vocabulary** — there is no
hit point here:

| name | meaning |
|---|---|
| `r`, `g`, `b` | the colour, **linear sRGB** |
| `w` | the wavelength being asked about, in **nm** |
| `spec:<name>(w)` | sample a declared `spectrum "<name>"` at `w` |
| `pi`, the usual functions | as everywhere else |

Two consequences worth stating plainly:

- **`r` means RED here, not radius.** Every surface/shading variable (`x`, `y`, `z`,
  `u`, `v`, `f`, `nx`…, and `r` in its surface sense) is rejected *by name* with a
  message saying so, rather than silently meaning something else.
- **The space conversion happens first.** `hsv:basis 0.58 0.71 0.85` and the equivalent
  `rgb:basis …` feed the body identical `r, g, b`, so an upsampler never has to know
  which head was written.

`spec:` is the reason this is more than syntax sugar: it makes a **measured basis**
expressible (weight real primary curves by the three channels), not just closed-form
arithmetic. Conversely `spec:` is *only* in scope inside an `upsample` body — an
ordinary pattern has a hit point but no wavelength, and asking there is an error, not a
guess. `tex:` / `grid:` / `scatter:` are correspondingly out of scope inside a body.

The result is evaluated at each queried wavelength, not pre-tabulated, so an upsampler
is free to be a narrow emission line without being quietly band-limited. Blocks resolve
lazily by name (declaration order is irrelevant), and an unreferenced one is legal.

See `scenes/_upsample.ftsl`; numerically pinned by `ftrace -checkupsample`.

---

## 4. `spectrum` — named reusable curves

```
spectrum "warm" = blackbody 3200
spectrum "leafy" = reflectance:leaf
```

Reference it anywhere a spectrum is expected with `spectrum:warm`. References resolve
lazily (a spectrum may be declared after its use); cycles up to depth 16 are caught.

---

## 5. `texture` — image maps

```
texture "wood" {
    file "maps/wood.png"
    encoding srgb            # srgb (default) | linear
    filter bilinear          # bilinear (default) | nearest
    wrap repeat              # repeat (default) | clamp | mirror
    palette { 0 spectrum:navy  1 metal:gold  2 rgb 0.8 0.1 0.1 }   # optional §9.3
}
```

- `file` is required (unless `rgb` is given, below). A relative path is looked for in
  the working directory, then next to the `.ftsl` file, then in that file's parent
  directories (up to 3 levels), then beside `ftrace.exe` — first hit wins, so a scene
  loads from any working directory. Same rule for every other path a scene names
  (meshes, SPD CSVs, camera curves, VDB grids). See *Where asset paths are looked for*
  in [`REFERENCE.md`](REFERENCE.md#where-asset-paths-are-looked-for).
- Reflectance coefficients (Jakob-Hanika) are precomputed at load.
- `palette { <index> <spectrum-expr> … }` turns the texture's red channel into an
  indexed spectral lookup (nearest, no upsampling). Indices 0–255. (File textures only.)

Bind a texture to a material with `reflect texture:wood` (albedo), or to a scalar
parameter with `roughness texture:<name>` / `film_thickness_map texture:<name>` /
`weight_map texture:<name>`.

### 5.1 Procedural (function-defined) UV skins

Instead of a bitmap `file`, a texture's albedo may be defined by **three ftsl
expressions** of the surface UV coordinates — a UV-space procedural:

```
texture "grad" {
    rgb "u" "v" "0.5+0.5*sin(2*pi*4*u)"   # r(u,v)  g(u,v)  b(u,v), each quoted
    res 512                                # bake resolution (default 512, 1–8192)
    filter bilinear                        # bilinear (default) | nearest
    wrap clamp                             # repeat | clamp (default) | mirror
}
```

- The three expressions use the [`pattern`](#6-pattern--procedural-scalar-fields)
  infix grammar (`sin cos sqrt min max clamp mix step smoothstep …`, the constant
  `pi`); their variables are the surface `u, v` (world-space `x y z` carry no value
  in UV space). Each output is clamped to `[0,1]` and interpreted as **linear** RGB.
- The skin is baked **once at load** to a `res`×`res` linear grid, then flows through
  the *exact same* pipeline as an image texture — UV-wrap, Jakob-Hanika spectral
  upsampling, triplanar, GPU and raster paths all apply, and a material binds it
  unchanged with `reflect texture:<name>`.
- `res`, `filter`, `wrap` behave as for file textures. `palette` and `encoding` do
  not apply (the grid is already linear RGB). loom: `loom.ProcTexture` /
  `loom.func_skin(name, r, g, b, …)`.

### 5.2 Reaction–diffusion textures (Gray–Scott)

Instead of a bitmap `file` or an `rgb` skin, a texture may be **grown by a
simulation**: a Gray–Scott reaction–diffusion system solved once at load on a periodic
grid.

```
texture "hide" {
    reaction {
        preset spots     # spots | holes | maze | coral | worms | mitosis
        sim    256       # solve grid, default 256 (8–4096) — the DENSITY knob
        steps  6000      # iterations, default 6000 (0–2000000)
        seed   1         # which realisation
      # feed 0.038  kill 0.065     # raw (F, k), overriding/instead of `preset`
      # du 1.0  dv 0.5  dt 1.0     # diffusion + timestep (see stability, below)
    }
    res  512             # store resolution (default = sim, 1–8192)
    wrap repeat
}
```

The two chemicals obey

```
du/dt = Du ∇²u − u v² + F (1 − u)
dv/dt = Dv ∇²v + u v² − (F + k) v
```

and Turing's point — the whole reason the block exists — is that the **uniform**
solution of such a system can be unstable to spatial perturbation while remaining
stable in time. A blank sheet therefore organises *itself* into spots, labyrinths or
dividing blobs, with an intrinsic wavelength that appears nowhere in the equations.
Every other generator in this language places features by fiat; these are the outcome
of a process, so their spacing, branch points and defects are correlated the way a
real coat pattern's are.

It is a **bake** rather than a `pattern` op because the value at a point is the
endpoint of a trajectory of the entire field — there is no local closed form to
evaluate per hit. Being a `texture` means the result then flows through the unmodified
pipeline: UV wrap, Jakob–Hanika upsampling, triplanar, GPU upload, raster preview,
`reflect texture:<name>`, and [`tex:<name>(u, v)`](#61-expression-language) as one
*term* inside a pattern formula. The bake is grey (the V concentration in all three
channels), so `tex:` and the scalar maps read the concentration exactly.

- **Seamless by construction.** The Laplacian wraps on both axes, so the solve is on a
  torus and the image tiles under `wrap repeat` — `tex:hide(3*u, 3*v)` shows no joins.
  This is not deferrable: blending the edges of a finished RD field destroys exactly
  the long-range correlations that distinguish it from noise, so the topology (and the
  seed, which uses an exact `x·nb/N` block partition) has to be periodic up front.
- **`sim` sets density, `res` only sets storage.** A feature is a fixed number of grid
  *cells* wide, so doubling `sim` puts twice as many features across the texture. Most
  presets sit at 16–18 cells per feature; `mitosis` is much coarser and seed-dependent
  (21–64), so it wants a larger `sim` than the rest for a comparable feature count.
- **Presets are load-bearing.** Most of the (F, k) plane decays back to the uniform
  state; the pattern-forming crescent is only ~0.01 wide in `k`, so hand-picked numbers
  usually bake a blank sheet. `feed`/`kill` are exposed for exploring it, and a solve
  that washes out prints a warning naming the presets.
- **Default diffusion is the textbook 0.16 / 0.08 rescaled by 2.5².** That is a pure
  spatial rescale — published (F, k) values transfer unchanged — but each feature
  becomes 2.5× wider in cells. At the raw 0.16 a spot is only ~4 cells across and
  comes out visibly square, pixel-locked to the lattice.
- **Stability is checked, not hoped for.** Explicit Euler on the 9-point stencil needs
  `dt · max(Du, Dv) · 1.6 ≤ 2`; past that the field reaches NaN within a few dozen
  steps, so violating it is a **load error** with the arithmetic printed, not a
  warning. (This caps the rescale at s ≈ 2.79; the defaults leave 20% margin.)
- **`maze` never converges** — its corridors keep reconnecting — so for that regime
  `steps` is an aesthetic choice, not a convergence criterion. The spot and blob
  regimes do settle (per-step change ~4e-5 by 24000 steps).
- A `-stop` lands during the bake: the solve polls the stop flag and aborts the load.

Worked example `scenes/pattern_reaction.ftsl`; self-test `ftrace -checkreaction`.

### 5.3 Stochastic tiling (`tiling stochastic`)

Any image texture may be tiled so the **repeat lattice is invisible**, by
histogram-preserving blending (Heitz & Neyret 2018):

```
texture "lichen" {
    file   scenes/lichen.ppm
    wrap   repeat
    tiling stochastic      # none (default) | stochastic
    patch  1.0             # lattice cell size, in texture repeats (default 1.0, > 0)
    seed   3               # which realisation of the crop offsets (default 0)
}
```

- `patch` is in **texture repeats**, so it composes with whatever UV scale the
  projection applies; `1.0` is the paper's default. Smaller cells shuffle harder but
  blur features bigger than a cell.
- `seed` selects the realisation and reproduces exactly across backends.
- `tiling`/`patch`/`seed` are only meaningful on `file` textures (an `rgb` skin or a
  `reaction` bake is already procedural / seamless). `patch` and `seed` are ignored
  when `tiling` is `none`.

What it does per shading point: sample **three** randomly offset crops on a triangle
lattice and blend them with the barycentric weights. Because a plain average of three
crops of a bimodal image produces the mean of its two modes — a colour the source never
contains — the blend runs in a **rank-transformed** space instead: each channel is
mapped at load onto `N(1/2, 1/6)`, the taps are blended there, the variance the average
destroyed is restored by dividing the centred blend by `sqrt(Σwᵢ²)`, and the result is
inverted through a stored 1-D LUT. Histogram, contrast and colour statistics survive.

The blend is in **linear RGB**, then converted to a reflectance through one shared 64³
Jakob–Hanika coefficient LUT (built lazily on first use). Blending the coefficients
themselves would be wrong — coefficient space is not a colour space, and doing so
fringes blue-cyan. Because all three backends (spectral CPU, CUDA, mode-`W` raster) run
that same operator on the same planes, they agree.

Costs three texture taps instead of one and roughly doubles the texture's memory (the
rank-transform planes). Works with every UV source including `triplanar`, with
`reflect texture:<name>`, and inside `tex:<name>(u, v)` pattern terms.

Worked A/B example `scenes/stochtile.ftsl`; self-test `ftrace -checkstochtile`.

---

## 6. `pattern` — procedural scalar fields

Two authoring forms:

**Infix formula (must be quoted):**
```
pattern "waves" { expr "0.5 + 0.5*sin(20*x)" }
```

**Named generator:**
```
pattern "stripes" { type bands axis x freq 8 phase 0 }
```

| `type` | params (defaults) |
|---|---|
| `axis` | `axis <x\|y\|z>` `scale`(1) `offset`(0) |
| `radial` | `center <x y z>`(0,0,0) `scale`(1) |
| `bands` | `axis <x\|y\|z>` `freq`(1) `phase`(0) |
| `checker` | `size`(1) |
| `noise` | `freq`(1) |
| `field` | `scale`(1) |

### 6.1 Expression language

Bind a pattern to a scalar material parameter with `pattern:<name>` (roughness,
film thickness, mix weight). Patterns are evaluated per hit.

**Variables:** `x y z` (world position), `f` (field value, for isosurfaces),
`nx ny nz` (surface normal), `r` (`|p|`), `u v` (surface texture coordinates — on
meshes and on native primitives that declare a `uv` wrap, see §9), `curv` (mean
curvature — see below), `cavity` (enclosure — see below), `fw` (shading footprint —
see `fnoise` below), `t` (the frame's time in seconds — §6.2). Constant `pi`.

**Which side a pattern sees.** `x y z` is a point just outside the surface, on the side its
geometric normal faces, whichever side the ray came from (so a pattern stepping exactly at
the surface shows one value). `nx ny nz`, `curv` and `cavity` are those of the side being
shaded — the normal facing the viewer, a bulge positive, the hemisphere in front of it — on
an opaque surface, where light leaves on the side it arrived and the triangles' winding,
which shading two-sided hides, does not matter. On a surface light can **cross** — a
`dielectric` (plain or coated), `halfmirror`, `filter`, `translucent`, a `thinfilm` or
`multilayer` that light enters somewhere in the band (not one on an absorbing substrate or
with an absorbing layer throughout), or a `mix` / `layered` with such a part — they are the
surface's own side's,
whichever way the ray came, so light crossing it either way sees the same pattern (otherwise
the forward, backward and bidirectional modes integrate different things there). The rule is
the surface's material's: in such a mix the patterns of its opaque parts read the own side
too. There the winding decides which side that is: the normals' side on a mesh with `vn`,
`u` × `v` on a `quad`, the outside of a sphere or isosurface (since 0.400.0).

**Functions:** `abs sqrt sin cos tan exp log floor fract sign saturate` (1 arg);
`min max pow atan2 step` (2 args); `clamp mix smoothstep noise` (3 args).

**Surface curvature — `curv` (non-stationary texturing):** the **mean curvature**
H = (k₁ + k₂)/2 at the shading point, in **1/length** units — a sphere of radius R
reads `1/R`, a plane reads `0`. It is signed **relative to the side being shaded**:
convex (bulging toward the viewer) is positive, concave is negative, so the same
sphere reads `+1/R` from outside and `−1/R` from within -- on an opaque surface; on one
light can cross it is signed from its own outside, `+1/R` from within too (see above).

Every other noise in the VM is *stationary* — a function of position, with the same
statistics everywhere. Translate the object and the pattern slides off it, because
the texture describes the space rather than the shape sitting in it. Surface ageing
is the opposite: paint wears where the form is convex, grime settles where it is
concave. `curv` is what lets a pattern follow the geometry instead of the space:

```
# grime that can only exist in the crevices, and only as much as the noise says
pattern "grime" { expr "smoothstep(-1.6, 1.2, -curv) * noise(9*x, 9*y, 9*z)" }

# the mirror image: a coat that rubs through along convex edges
pattern "wear"  { expr "smoothstep(1.6, 3.3, curv) * noise(14*x, 14*y, 14*z)" }
```

`smoothstep` needs `lo < hi`, so negate the field (as in `grime` above) rather than
swapping the edges to select the concave side.

Where it reads what:

| geometry | `curv` |
|---|---|
| `sphere` | exactly `±1/radius` (analytic) |
| mesh **with** vertex normals (`vn`) | mean curvature of the interpolated normal field, constant per face |
| mesh **without** `vn` (flat-shaded) | `0` — a facet really is flat |
| `curve` strand of radius r | `1/(2r)` — a tube's two principal curvatures are `1/r` and `0` |
| `isosurface` | `0` (not yet derived; see known-issues) |

The flat-shaded row is the one that surprises people: curvature is read off the
*shading-normal* field, so an OBJ with no `vn` makes every curvature-driven pattern
collapse to a constant. `tools/make_mesh.py --smooth` emits analytic normals for the
test meshes. Under `mesh_instance`, curvature is rescaled by the placement's linear
scale (curvature is 1/length, so a 2× instance halves it) — exact for a uniform
scale, approximated by `|det|^(1/3)` for a non-uniform one.

Validated by `-checkcurv`. Worked example: `scenes/pattern_curvature.ftsl` (a raw
curvature ramp, crevice grime, and edge wear on the same torus).

**Enclosure — `cavity`:** the fraction, in `[0,1]`, of a short hemispherical probe of
radius `cavity_radius` around the shading point that is **blocked** — `0` on an open
plane, `~0.5` in a right-angled interior corner, `→1` down a crevice. Works on every
primitive, including isosurfaces.

`cavity` is the complement of `curv`, not an alternative to it, and the difference is
what each one *can* see:

- A corner where two **flat** faces meet reads `curv == 0` on both of them — they
  genuinely are flat, and curvature is local, living in the second derivative of the
  normal field. Only a non-local measure finds the corner.
- `cavity` sees geometry that is not part of the surface at all. The dirt ring where a
  ball rests on the floor depends on the *ball* and appears on the *floor*; no
  property of the floor could produce it.
- Conversely, `cavity` is blind to gentle convexity — a lone sphere in an empty room
  reads `0` everywhere however curved it is. Edge wear still wants `curv`.

```
# grime that collects wherever the form encloses, and only as much as the noise says
pattern "crevice" { expr "smoothstep(0.06, 0.45, cavity) * noise(19*x, 19*y, 19*z)" }
```

Two `scene`-block keys control it (§2): `cavity_radius <len>` — how far the probe
reaches, which *is* the look, since enclosure has no intrinsic scale (the same corner
is "deeply enclosed" at a 1 cm probe and "wide open" at 1 m); and
`cavity_samples <n>` — the ray count, default 16.

The direction set is a **fixed** cosine-weighted Fibonacci spiral, not a random draw.
A pattern input is read many times per pixel by different tracers, and every read must
agree or the material itself becomes a source of variance no amount of sampling
averages away; deterministic makes `cavity` a true function of position — noise-free,
identical on CPU and GPU, and stable frame to frame. The price is **banding** into at
most `cavity_samples + 1` levels, which is why the natural idiom multiplies by noise
(as above) or pushes the value through a `smoothstep`.

`cavity` is the only pattern input that spends **rays**, so it is gated twice: a scene
that never writes it fires none at all, and within a scene that does, only the
materials whose own programs read it are charged. An **emission** pattern may not read
it (nor `curv`): an emitter's sampled point carries no such value, so the emitted
profile would disagree with the one emission-on-hit reads and MIS would bias the image
— the loader rejects it.

Validated by `-checkcavity`. Worked example: `scenes/pattern_cavity.ftsl` (stacked
hard-edged blocks and spheres resting on a floor, with grime at every contact).

**Vector noise — `dnoisex/y/z`, `dturbx/y/z` (domain warping):** exact ports of
POV-Ray's gradient-vector noise `DNoise` and its octave sum `DTurbulence`, one
component per function. `dnoisex(x, y, z)` / `dnoisey(…)` / `dnoisez(…)` are the three
decorrelated components of one gradient-noise vector at a point;
`dturbx(x, y, z, octaves, lambda, omega)` (and `dturby` / `dturbz`) sum `octaves`
copies at frequency `lambda^(i-1)` and amplitude `omega^(i-1)` (POV's defaults are
6, 2.0, 0.5; `octaves` clamps to [1, 10]). Values are signed raw POV sums (roughly
`[-1, 1]`, no normalisation), identical bit-for-bit on CPU and GPU. Their point is
*displacing the coordinate another pattern is sampled at*: scalar `noise()` can only
modulate a value, but a vector noise can push the lookup point around, which is where
marble veins, agate banding and fluid-looking swirls come from:

```
# classic POV marble: sine bands whose band coordinate is displaced by turbulence
pattern "marble" { expr "0.5 + 0.5*sin(6.2832*(3*x + 1.1*dturbx(3*x, 3*y, 3*z, 6, 2, 0.5)))" }
```

Identical calls (same component, same arguments) are merged by the expression
optimizer; different components of the same point are separate evaluations. Worked
example: `scenes/pattern_warp.ftsl` (marble, agate, and fBm-warped value noise).

**Cellular noise — `worley`, `worley2`, `worleyd`, `worleyid`:** 3-D Worley /
Voronoi noise: one deterministically-jittered feature point per unit lattice cell,
queried under a selectable distance metric. All four take the same arguments
`(x, y, z, metric)` and read the same point set:

| function | value |
|---|---|
| `worley` | **F1** — distance to the nearest feature point (bubbly cells) |
| `worley2` | **F2** — distance to the second-nearest |
| `worleyd` | **F2 − F1** — 0 exactly on the borders between cells (crack networks) |
| `worleyid` | flat random value in `[0,1)` owned by the F1 cell (per-cell randomisation) |

`metric` is an ordinary runtime operand (any expression), rounded to nearest and
clamped: **0 Euclidean** (round organic cells — stone, cobble), **1 Manhattan**
(diamond facets), **2 Chebyshev** (square techy panels). Distances are raw at cell
size 1 — Euclidean F1 spans about `[0, 1.1]` with mean ≈ 0.65 — so scale the input
coordinates to set the cell density and `smoothstep` the output into `[0,1]`:

```
# dark crack network on the Voronoi cell borders, 7 cells per unit
pattern "crackle" { expr "smoothstep(0.015, 0.14, worleyd(7*x, 7*y, 7*z, 0))" }
```

F1/F2 are mathematically exact (adaptive ring search, not the common fixed
3×3×3 approximation), identical bit-for-bit on CPU and GPU, and validated by
`-checkworley`. Worked example: `scenes/pattern_worley.ftsl` (all four outputs,
all three metrics).

**Blue-noise placement — `bnoise`, `bnoise2`, `bnoised`, `bnoiseid`:** the same four
slots as `worley`, over a **different point set** — one with a guaranteed **minimum
separation**. All four take `(x, y, z, r)`:

| function | value |
|---|---|
| `bnoise` | **F1** — distance to the nearest point of the set |
| `bnoise2` | **F2** — distance to the second-nearest |
| `bnoised` | **F2 − F1** — the crack network of *its* Voronoi diagram |
| `bnoiseid` | flat random value in `[0,1)` owned by the F1 point |

`r` is the separation radius in cell units, clamped to `[0,1]`. **No two points of the
set are closer than `r`**, and that is a theorem about the construction, not a
statistical tendency. Worley's sites are a jittered lattice, so two of them can be
arbitrarily close (both jitter to the shared cell wall) while elsewhere the lattice
leaves holes; threshold F1 to draw spots and the clumping is instantly legible as
computer texture — fused pairs beside bald patches. Evenness is a property of *where
the points are* and no amount of downstream filtering puts it back, which is why this
is a separate primitive rather than a mode of `worley`.

`r` sweeps continuously between the two: `r = 0` vetoes nothing and reproduces the
jittered lattice exactly (density 1 point per cell), `r = 1` is maximally blue and keeps
0.2661 of the candidates, with F1 spanning about `[0, 1.6]`. Matching a `worley`
texture's spot *density* therefore needs a smaller worley cell — `0.2661^(1/3) = 0.6432`
times the size at `r = 1`.

```
# evenly spread discs, 24 per unit, no two able to touch
pattern "dots" { expr "1 - smoothstep(0.36, 0.42, bnoise(24*x, 24*y, 24*z, 1))" }

# ...with a per-point random radius, which only the id makes possible
pattern "freckle" {
    expr "1 - smoothstep(0.09, 0.16 + 0.30*bnoiseid(26*x, 26*y, 26*z, 1),
                         bnoise(26*x, 26*y, 26*z, 1))"
}
```

Two authoring notes. Keep the largest radius below `0.5` cells if discs on adjacent
sites must never touch. And remember the set is **solid**: a surface cuts the spheres at
assorted depths and sees discs of radius `sqrt(R² − h²)`, so a uniform `R` already gives
a spread of spot sizes on any surface, with a few near-tangential ones very small.

Classical Poisson-disk sampling (dart throwing) cannot be used here: acceptance of a
dart depends on every dart accepted before it, so answering "nearest point to `p`" would
mean simulating the whole plane. Instead each cell holds one candidate carrying a random
rank, and a candidate is kept iff no candidate within `r` outranks it — one round of
Luby's MIS, i.e. a Matérn type-II thinning of a stratified parent. That predicate is
**local**, so a query is O(1) at an arbitrary point of an unbounded domain with no bake,
and the ordering is a strict *total* order (rank, then cell coordinates) so colliding
ranks cannot let an overlapping pair through. Cost is Worley's: ~29 cells hashed per
query against 27, thanks to a per-cell geometric bound and a rank test that runs before
any position is computed. Bit-identical on CPU and GPU, validated by `-checkbluenoise`.
Worked example: `scenes/pattern_bluenoise.ftsl` (a matched-density side-by-side against
`worley`, freckles, cobbles, lichen, golf-ball dimples).

**Anisotropic noise — `gabor(x, y, z, f, wx, wy, wz)`:** band-limited Gabor noise,
returning `[0,1]` with mean `0.5` like `noise`. `f` is the frequency in **cycles per
unit of the coordinates you pass in**, and `(wx, wy, wz)` is the **steering
direction** — the field oscillates *along* that vector, so the visible streaks run
**perpendicular** to it. The vector need not be normalised; a zero-length one selects
**isotropic band-pass** noise (each impulse then picks its own direction).

Both `f` and the direction are ordinary sub-expressions, so they may vary from point
to point, and that is the reason this function exists. Every other noise here is a
*lattice* noise, whose orientation is baked into its grid; the only way to steer one is
to warp the coordinates, `noise(R(p)·p)`, whose Jacobian is `R + (dR/dp)·p`. The second
term grows with distance from the (arbitrary) origin, so a warped lattice noise shears
further and further out and never has quite the orientation asked for — the same trap
as spatially varying frequency (§6, *Using `curv`, `cavity` and `sdf` together*). A
Gabor kernel only ever sees the offset from **its own centre**, at most one cell, so a
varying direction leaves a residual bounded by the local turning rate instead of by
`|p|`:

```
# wood end grain: oscillate RADIALLY about a vertical axis and the bands close
# into growth rings — one expression, no polar remap
pattern "wood" { expr "smoothstep(0.34, 0.66, gabor(8*x, 8*y, 8*z, 2.2, x - 0.35, 0, z - 0.35))" }

# brushed metal: oscillate across the surface, and squash one axis so the kernels
# stretch into long scratches along it
pattern "brushed" { expr "smoothstep(0.26, 0.74, gabor(30*x, 3*y, 30*z, 1.6, 0, 0, 1))" }
```

Anisotropy has two independent knobs: the **direction** sets which way the field
oscillates, and **scaling the input coordinates unevenly** stretches the kernels
themselves (`3*y` against `30*x` above makes each one ten times taller than it is
wide). Because the impulses are a genuinely homogeneous Poisson process the noise is
stationary under *arbitrary* translation, not merely integer ones; because each impulse
carries a random phase the variance is exactly independent of `f`; and because the
spectrum is a narrow band rather than everything up to the lattice Nyquist, this is the
one noise here that minifies gracefully. Bit-identical on CPU and GPU (including its
own cosine — libm's is not), validated by `-checkgabor`. Worked example:
`scenes/pattern_gabor.ftsl` (isotropic speckle, brushed metal, wood end grain,
flow-aligned fibre, latitude striation on a sphere).

**Filtered fBm — `fnoise(x, y, z, w, octaves)`:** the sum of `octaves` octaves of the
same lattice `noise` (lacunarity 2, gain 0.5), returning `[0,1]` with mean `0.5` — but
with each octave weighted by how much of it a shading sample **of width `w` can
actually resolve**. `w` is in the same coordinate units you pass in, and is the
**diameter of the surface patch the sample stands for**. `w = 0` (or negative) means
"unfiltered" and reproduces plain fBm exactly, so the filtering is opt-in and costs
nothing when it is off. `octaves` is truncated and clamped to `[1, 10]`, like `dturb`.

```
# a floor that stays crisp underfoot and goes smooth in the distance instead of
# turning into a shimmering mess -- `fw` is the renderer's own footprint at this hit
pattern "floorgrain" { expr "fnoise(6*x, 6*y, 6*z, 6*fw, 7)" }
```

Note the idiom there: the coordinates are scaled by 6, so **the width is scaled by 6
too**. `w` lives in the same space as the point, and `fw` is always in **world units**,
so scaling it is your job. Getting that wrong is the easiest mistake to make with
`fnoise` — the filter is then off by that factor and either does nothing or erases the
texture.

**The footprint variable — `fw`:** the world-space **diameter of the surface patch one
shading sample stands for**, computed by the renderer at the hit and handed to the
pattern. It is exactly what `fnoise`'s `w` wants (scaled to your coordinates), and it
follows the camera: move it, change `fov_y`, change the film resolution, raise `-spp`,
and the filtering adjusts itself. A hand-written expression in terms of `r` cannot do
that.

`fw` is derived from three things: the solid angle one pixel subtends (so fisheye and
panoramic lenses need no special case), the hit distance, and the obliquity. A pixel's
footprint on a slanted surface is an **ellipse** with minor axis `d` and major axis
`d/|cos|`; `fw` reports their geometric mean, the diameter of the disc of equal area.
At `|cos| < 0.02` the stretch is clamped, or every silhouette would filter to a flat
grey band. Supersampling divides it by `sqrt(spp)`: jittered samples already average
over the footprint, so the filter backs off on its own as a render converges, and one
scene can serve both a 1-spp preview and a ground-truth render.

**`fw` is 0 wherever the renderer cannot honestly answer**, and 0 means *unfiltered* —
never a small blur. It is 0 in the forward photon modes and in stochastic mode `R`
(which already area-average, see below), at **secondary bounces** (a reflection would
need ray differentials to know how much its footprint spread), and inside implicit
field / medium formulas (which are evaluated at march samples, not at a surface). It
is filled at primary hits in mode `W` and at every pixel of the raster preview. For
the same reason it is **rejected in `emit` patterns**: an emitter's radiance is a
property of the surface, not of who is looking at it.

The reason this exists is what a texture does when it is *not* resolved. Every other
noise here is evaluated at a point, which is a lie as soon as the sample stands for an
area: once a feature is smaller than the footprint, point-sampling reports one arbitrary
member of the population instead of the population's mean, and the image gets a moiré of
the sampling lattice rather than the texture. More samples do not fix that; not
generating the detail does.

Two things about the weighting are worth knowing, because both are the opposite of the
obvious design and both were **measured** rather than chosen (`-checkfnoise` pins the
code to the measurement). First, the right weight is *not* "keep everything coarser than
Nyquist, drop everything finer": the optimal weight is still `0.95` **at** Nyquist and
`0.81` at the width where the naive rule would already have dropped the octave whole.
Second, over-filtering is **not** the safe direction — it deletes low-frequency content
the footprint genuinely contains, and ends up further from the truth than not filtering
at all. That is also why `w` means a surface patch and not a solid ball: for a fixed
size the two disagree by a whole power of `w`, so filtering a surface as though it were
a volume over-blurs it past the point of being worth doing.

Where this bites is the **deterministic** samplers — mode `W`, the raster preview, and
low-sample-count backward renders. The forward photon modes already integrate the
footprint stochastically (millions of photons land all over each pixel, so the texture
is area-averaged for free), and there `w` only costs detail; that is why `fw` reads 0
there and the expression filters nothing without you having to write a special case.

Validated by `-checkfnoise`. Worked example: `scenes/pattern_fnoise.ftsl` (a floor
running to the horizon, split down the frame: plain fBm on one side, the identical
field through `fnoise(…, 90*fw, 3)` on the other).

**Image samples — `tex:<name>(u, v)`:** samples a declared `texture` as a *scalar term
inside the formula*, so a photograph can be one operand of an expression rather than
only bound wholesale to a slot:

```
texture "grime" { file maps/grime.png  encoding linear }

# the photo AND-ed with a procedural ripple — not expressible by binding the image
pattern "worn" { expr "saturate(tex:grime(u,v) * (0.5 + 0.5*sin(28*u)) * 2)" }

material "wall" { type mix  layer "clean" 0.5  layer "dirty" 0.5  weight_map pattern:worn }
```

The two arguments are ordinary sub-expressions, so the lookup can be warped
(`tex:grime(u*2 + 0.1*sin(10*v), v)`). The value is the **mean of the three linear RGB
channels** at that texel — exactly the sampler a `texture:<name>` scalar-slot binding
uses (`Texture::scalarAt`) — honouring the texture's own `filter` and `wrap`; prefer
`encoding linear` when the image is meant as *data* rather than as colour. Any texture
declared anywhere in the file may be sampled (declaration order does not matter), with
one exception: a **procedural** `texture { rgb "…" }` is baked while textures are being
built, so it can only sample images declared *above* it.

Worked example: `scenes/pattern_tex.ftsl` (a photo AND-ed with a sine ripple, a photo
blended against a world-space band and thresholded, and a warped lookup).

`tex:` is accepted only where a shading context actually exists: `pattern` blocks,
record scalar-stop and driver expressions, record-override scalar expressions, and
procedural texture channels. In an isosurface `function { expr }`, a medium
`density`/`ior` program, or a load-time constant there is no surface to sample, and
`tex:` is a **compile error** rather than a silent zero.

**Sampled arrays — `grid:<name>(c0, …)`:** a `grid` element declares an **N-dimensional
regular lattice of numbers** (1-D through 4-D) that any expression can interpolate. Where
`tex:` reads an *image* in UV space, `grid:` reads *authored data* over an arbitrary
domain — a measured curve, a lookup table, a small height field, a tabulated response:

```
grid "ramp" {
    lo   0
    hi   1
    data { 0 0.15 0.55 0.8 1 }         # 5 samples over [0,1]
}

grid "tile" {
    shape 3 3                          # axis 0 is the OUTERMOST axis (C order)
    lo    0 0
    hi    1 1
    data {
        0.02 0.98 0.02
        0.98 0.02 0.98
        0.02 0.98 0.02
    }
}

pattern "p" { expr "grid:ramp(u) * grid:tile(v, u)" }
```

| Key | Meaning |
|---|---|
| `data { … }` | The samples, in **C order** (axis 0 outermost / slowest). Required. Newlines and grouping inside the body are pure formatting. May instead be written **bracketed** — `data [[0 1 2][3 4 5]]` — and then the **nesting is the shape**, so `shape` becomes unnecessary (see below). |
| `shape a b …` | Sample count per axis; the number of entries is the dimensionality (max 4). Omitted ⇒ **1-D**, as long as `data`. `product(shape)` must equal the sample count. Redundant when `data` is *nested*: it is then accepted only if it agrees, and the mismatch is reported with both shapes. |
| `lo` | The box's low corner. Omitted ⇒ **zeros**; one number ⇒ broadcast to every axis; `ndim` numbers ⇒ exact. |
| `hi` | The high corner. Omitted ⇒ the **unit-spacing index lattice** (`hi[a] = lo[a] + shape[a] - 1`, i.e. coordinates *are* indices); one number ⇒ an **isotropic** lattice whose spacing is set by axis 0; `ndim` numbers ⇒ the exact box. |
| `outside` | Behaviour beyond the box: `clamp` (default — edge-extend), `wrap` (periodic with period `hi-lo`, so sample `n-1` aliases sample 0), `extrapolate` (the boundary cell's slope continues). |

`data` may also be written **bracketed**, and then the nesting carries the shape — the same
rule the inline array literal below uses, and the one shape you cannot get wrong, because
it is not written down twice:

```
grid "tile" {                          # exactly the grid above, with nothing repeated
    lo   0 0
    hi   1 1
    data [[0.02 0.98 0.02]
          [0.98 0.02 0.98]
          [0.02 0.98 0.02]]
}
```

A *flat* bracket group (`data [0 1 2 3]`) is just the bracketed spelling of the flat list,
so an explicit `shape` still folds it; only real nesting infers a shape. Commas take the
inline literal's rule (below): `data [0.02 0.98 0.02, 0.98 0.02 0.98, 0.02 0.98 0.02]` is
the same 3 x 3, while `data [0, 1, 2, 3]` is the flat list. A ragged array is
an error, and a grid's `data` takes no `(…)` sample call — that belongs at a value site
that *reads* the grid.

The call's **arity is the grid's own dimensionality** — a 2-D grid takes two coordinates,
in axis order — so `grid:tile(u)` is a compile error, not a silent zero. Interpolation is
separable **N-linear** (linear / bilinear / trilinear / quadrilinear), so a grid whose
samples come from a multilinear function reproduces it exactly. Coordinates are in the
grid's **own units** and are *not* rescaled by the scene's `units` setting (like a
`pattern`'s `scale`, a grid is unit-agnostic).

`ftrace -checkgrid` runs the deterministic sampler self-test (exact sample recovery,
C-order flattening, 1-D…4-D multilinear exactness, the three `outside` policies, and the
compile/arity rules), and `scenes/pattern_grid.ftsl` renders one feature per wall strip
(plain ramp, 2-D C order, `wrap`, the default index lattice, `extrapolate`) as a direct
albedo read-out.

**Scattered samples — `scatter:<name>(c0, …)`:** the **ragged sibling** of a grid. A
`scatter` holds values at *arbitrary* positions — no lattice — and blends them by
**Shepard inverse-distance weighting**. Reach for it when the data never sat on a grid in
the first place: a few probe measurements, samples along a path, a handful of authored
control points.

```
scatter "pts" {
    dim   2                            # coordinates per sample (1..4); omitted ⇒ 1
    power 2                            # inverse-distance exponent; omitted ⇒ 2
    data {                             # (dim + 1) numbers per sample: position…, value
        0.15 0.20   0.95
        0.80 0.25   0.10
        0.50 0.55   0.70
    }
}

pattern "p" { expr "scatter:pts(u, v)" }
```

| Key | Meaning |
|---|---|
| `data { … }` | The samples, each as its **position then its value** — `dim + 1` numbers, repeated. One interleaved list, because a scatter's position and value are not separable the way a lattice's are. Required. May also be written **bracketed**, either flat or with **one group per sample** — `data [[0.15 0.20 0.95][0.80 0.25 0.10]]`, or with commas ending the groups, `data [0.15 0.20 0.95, 0.80 0.25 0.10]` — in which case the `dim + 1` stride is checked per group, so a miscount names the offending sample instead of failing on the total. |
| `dim` | Coordinates per sample, i.e. the call's arity. Omitted ⇒ **1** (so `data` is position/value pairs). Max 4. |
| `power` | The exponent on distance: weight of a sample is `|q − p|^-power`. Omitted ⇒ **2** (also the fastest path). Higher ⇒ each sample dominates its own neighbourhood, approaching nearest-neighbour / Voronoi; lower ⇒ broader, softer, more global. |
| `eps` | Squared-distance threshold for "the query **is** this sample". Omitted ⇒ `1e-9`. |

Two behaviours distinguish this from `grid:`'s linear interpolation, and both are
deliberate: a sample is reproduced **exactly** at its own position and the field arrives
there with **zero slope** (hence a visible plateau at each sample), and outside the
samples the field **flattens toward their weighted mean** rather than diverging — the
scatter counterpart of a grid's `clamp`. Being normalised, it also reproduces a constant
field exactly, everywhere.

A scatter costs O(count) per sample against a grid's O(2^ndim), and stores a position per
value — so where data genuinely is regular, a `grid` is both smaller and faster. Use a
scatter for the data a grid *cannot* represent.

`ftrace -checkscatter` is the deterministic self-test (exact reproduction, 1-D…4-D
partition of unity, symmetry, the closed-form two-sample weight for several exponents,
far-field flattening, and the compile/arity/namespace rules), and
`scenes/pattern_scatter.ftsl` renders one feature per wall strip.

**Distance to an object — `sdf "<name>" { object "<mesh>" }`:** an `sdf` element bakes the
**signed distance to a named mesh** onto a 3-D lattice and registers it under the ordinary
`grid:` namespace, so it is read as `grid:<name>(x, y, z)` — negative inside the object,
positive outside, in world units. There is no new expression syntax and no new opcode: an
`sdf` *is* a `grid`, just one whose samples are measured off the scene instead of typed
out, so it works unchanged at **every** site a grid already works — a `pattern`, a material
slot, an `isosurface` leaf, a medium `density`/`ior` program.

```
mesh "ring" { file "scenes/torus.obj"  material steel  scale 0.75  translate 1 0.22 0.8 }

sdf "halo" { object "ring"  res 128  pad 0.65 }

# frost on the floor, keyed on how near the (hovering, untouching) ring is
pattern "bloom" { expr "1 - smoothstep(0.12, 0.40, grid:halo(x, y, z))" }

# …and the same field driving a volume, which has no surface to hang a property off
medium "glow" { sigma_t 1.6  albedo 0.85  density_max 1
                density "max(0, 1 - smoothstep(0, 0.30, grid:halo(x, y, z)))"
                bounds { min 0.32 0 0.12   max 1.68 0.62 1.48 } }
```

| Key | Meaning |
|---|---|
| `object "<name>"` | The `mesh` block to measure distance to. **Required.** Must be a plain `mesh`: a `mesh_asset` keeps its triangles in object space behind a BLAS, so there are no world triangles to measure, and the loader says so rather than baking nonsense. |
| `res` | Samples along the **longest** padded axis; the other two get however many cubic voxels that implies. `8..512`, omitted ⇒ **96**. Buys spatial resolution, not accuracy — the distances themselves are measured exactly. |
| `pad` | How far **outside** the object's bounding box the lattice reaches, in scene units. Omitted ⇒ **a quarter of the object's longest axis**. This is the control that matters — see below. |
| `outside` | The same three policies as a `grid` (`clamp` default, `wrap`, `extrapolate`). `clamp` is nearly always right here: past the padding the field simply stops changing. |

`pad` **is the range of the effect.** Outside the lattice the sampler clamps, so a mask
keyed on distance stops varying there; the default is sized for a band hugging the object,
and anything meant to reach across a room has to say so. The bake reports itself at load:

```
[sdf] "halo": 127 x 97 x 128 samples over 0.01555 m voxels (16384 tris, 0.65 m pad,
      deepest interior -0.09634 m)
```

Two ordering rules follow from *when* the bake can happen — the name has to exist before
patterns compile, the geometry has to exist before any distance can be measured:

* An `sdf` may name a mesh declared **anywhere** in the file; declaration order does not
  matter.
* An `sdf` **cannot** be read by anything that is itself evaluated *while the scene loads*
  — a procedural `texture { rgb "…" }`, a `camera_curve` driver. Those are load errors
  rather than silent zeros, because 0 in a distance field means "exactly on the surface":
  the one wrong answer that looks entirely reasonable.

A mesh made of several **overlapping or self-intersecting** closed bodies reads as their
**union** (generalized winding — the same signed-crossing voxelization a `medium`'s
`bounds { object … }` uses) instead of hollowing out where they overlap. Distances
*outside* such a union are exact; distances *inside* it are measured to the nearest
triangle, which may be a buried one — see `known-issues.md`.

`ftrace -checksdf` is the deterministic self-test: it bakes axis-aligned **boxes**, whose
12 triangles carry no tessellation error and whose signed distance is closed-form, and
checks every lattice sample against it exactly. `scenes/pattern_sdf.ftsl` renders the case
that isolates the feature — a ring hovering clear of the floor, so `curv` (the floor is
flat) and `cavity` (nothing touches it) both read 0 and only a distance field can see it.

**Using `curv`, `cavity` and `sdf` together.** Each one on its own is a mask; the reason
they exist is that every argument of a noise call is an ordinary expression, so a
scene-aware field can change *what kind* of noise appears where — not merely how much of
it shows. `curv` and `cavity` are natural **gates** (where the effect may appear at all);
an `sdf` is a natural **field** (what the noise there should look like). Two approaches
look obvious and are wrong: driving a frequency by scaling the coordinate (it shears the
pattern into streaks, and the resulting frequency is not the one you asked for), and
driving `octaves` or Worley's `metric` with a ramp (both are truncated to integers, so
they pop at contours instead of fading). Both have a correct idiom, written up with the
calculus in **REFERENCE.md → "Putting them together — non-stationary noise"**; the worked
scene is `scenes/pattern_nonstationary.ftsl`.

Repeating a field costs nothing. The expression language has no local variables and a
pattern cannot name another pattern, so a field driving several terms must be spelled out
at each one — but the loader runs a common-subexpression pass over every compiled
`pattern` and every medium `density`/`ior` program, so the repeats collapse to a single
evaluation, and a repeated `grid:`/`sdf` read to a single lattice fetch.
`FTRACE_CSE_DEBUG=1` prints what it collapsed.

**Inline array literals — `[0 1](u)`:** most of the tables an author actually writes are
three numbers long and used exactly once, and giving each of those a name, a block and a
`pattern` wrapper is more ceremony than content. So an array may be written **where it is
used**, at any value site that accepts a `pattern:<name>`:

```
material "m" {
    type      diffuse
    reflect   whitewall 0.8
    roughness [0.05 0.4 0.05](u)                 # 1-D: 3 taps across u
}

material "n" {
    type       mix   layer "a" 0.5   layer "b" 0.5
    weight_map [[0 0.5][0.5 1]](u,v)             # 2-D: one nesting level per axis
}
```

Two halves. `[ … ]` is the data and **nesting is the shape** — axis 0 outermost, C order,
exactly as in a `grid`'s `data { … }` — so a shape is never spelled and cannot disagree
with the data; the array must be **rectangular** (for irregular data, use a `scatter`).
`(…)` is the **sample call**: it says at which coordinates the array is read, **one
coordinate per nesting level**, and each coordinate is a full pattern expression — so
`[0 1](0.5+0.5*sin(2*pi*3*u))` sweeps the ramp back and forth three times. A literal spans
the **unit interval on every axis** (0 at the first entry, 1 at the last), which is what
makes `(u)` / `(u,v)` the natural things to write, and is deliberately *different* from a
`grid` element's index-lattice default: an inline literal has no domain of its own, whereas
a standalone grid is a data container whose sample spacing is the meaningful thing.

**Commas** (since 0.475.1; groups since 0.475.3) follow the value syntax's rule, the one a
record's stops and loom's `Grid` text use: items side by side bind tighter than a comma. At
one bracket level, a comma between *lone* items (entries or groups) only separates them; a
comma between *runs* of items side by side ends a row, each run becoming one group. So
these are the same 1-D array, these the same 2 x 2, and these the same 2 x 2 x 2:

```
roughness [0.05 0.4 0.05](u)      roughness [0.05, 0.4, 0.05](u)
weight_map [[0 0.5][0.5 1]](u,v)   weight_map [0 0.5, 0.5 1](u,v)   weight_map [[0 0.5], [0.5 1]](u,v)
[[[0 1][1 0]][[1 0][0 1]]](u,v,w)   [[0 1][1 0], [1 0][0 1]](u,v,w)
```

Rows of unequal length are ragged, and a comma with no entry before or after it is an
error. A comma inside parentheses belongs to its entry.

The call **may contain spaces** — `[0 1](0.5*u + 0.5*v)`, `[[0 1][1 0]](u, v)` — because
the tokenizer treats a *balanced paren group* as part of one token: a space only ends a
value while no parens are open. (Keeping an unquoted expression a single token is what
makes `0.5+0.5*sin(2*pi*3*u)` legal as a coordinate in the first place; the balanced rule
is what lets you put a space in one without splitting the call in two.) A space *before*
the `(` is fine as well, and the array itself may be laid out over several lines.

The call is **not optional**: an array with no call is *unsaturated* and is rejected at
load time, because an uncalled array has no value. A ragged array, a non-numeric entry and
a coordinate count that disagrees with the nesting are all load errors too, each naming
what the author wrote — never the anonymous `__arrN` the desugar mints, which is a symbol
you could not find by searching your own file.

**Leaving an axis for the material's user — `[0 1](a)` … `mat(a=u)`.** A coordinate does
not have to be a surface intrinsic. Naming **`a`** — the one input with no per-hit meaning
of its own (§7.6) — spends nothing and turns the axis into a *formal*: the material becomes
a 1-D lookup whose coordinate whoever **uses** it chooses.

```
material "ramp" { type diffuse  reflect [0 1](a) }        # 1-D table, axis left open

quad { … material ramp(a=u) }                             # bound at the use site
material "m" { type diffuse  reflect ramp.reflect(a=u) }  # ...or at a property reference
material "n" { type diffuse  reflect ramp.reflect(u) }    # ...positionally (sole free input)
```

All three are exactly `reflect [0 1](u)` — the identity is pinned by `ftrace -checkarray`
and shown per-tile by `scenes/_array_formal.ftsl`. The binding is the ordinary §7.6 /
§7.7 argument list, so the driver may be any expression (`ramp(a=0.25+0.5*v)`), several
axes take one argument each, and a multi-axis rebind is **simultaneous** — a 2-D literal
`[[0 0.3][0.6 1]](u,v)` transposes under `(u=v, v=u)` rather than collapsing.

That last example is also the answer to "what are a literal's *formals*?": they are the
driver names written in its own tuple, because that is what a rebind substitutes. An
inline literal has no second, private namespace of axis names — its axes are anonymous and
bind by position — so a `formal=driver` argument **inside a literal's own call** is a load
error, not a silent approximation:

```
reflect [0 1](a=u)          # error: no formal to bind. Write `[0 1](u)` to spend the
                            #   axis here, or `[0 1](a)` + `material mat(a=u)` to defer it.
```

(Accepting it would have to invent a per-material default for `a`, which two literals in
one material could contradict.) `formal=driver` stays meaningful where the callee really
does have names of its own: a material, a material property, or a named pattern.

Each literal desugars to an anonymous `grid` plus a one-line `pattern` and the value site
is rewritten to reference it — which is exactly why a literal works in every slot that
takes a pattern without any of those slots knowing the syntax exists, and why it
interpolates **N-linearly** just like a grid. The sugar is exact: `scenes/pattern_array.ftsl`
and a hand-written `grid` + `pattern` twin render bit-for-bit identically. Reach for a
named `grid`/`scatter` instead when the data is big, shared, or worth naming.

Because the desugared form is a `pattern:`, a literal reaches wherever a pattern reaches —
including the **`reflect` slot** (§7.2), where `reflect [0 1](u)` is a greyscale albedo ramp.

**Scope and loading (both datatypes).** Grids and scatters load before textures, patterns
and records, so declaration order never matters — including inside a procedural
`texture { rgb "…" }`, which may sample either. Scope is **wider than `tex:`'s**: on top of
`pattern` blocks, procedural texture channels and record driver/stop/override expressions,
both reach every scalar **field** formula —

* an isosurface / CSG `function { expr }` leaf, so a field can *be* measured data:
  `expr "grid:terrain(x, z) - y"` is a height field, `expr "grid:rho(x,y,z) - 0.5"` an
  isosurface of a measured volume;
* a medium's `density` program — `density "grid:rho(x, y, z)"` — a measured volume without
  going through `vdb:`;
* a medium's `ior` program — `ior "1 + grid:n(x, y, z)"` — a measured refractive-index
  profile driving GRIN bending (§ media);
* a `camera_curve` driver, so an authored table can steer a flyby: `fov_from lens.fov(grid:zoom(progress))`.

Unlike `tex:`, which needs a *surface* (a hit's `u`,`v`) and so stays a compile error at
those sites, a table sample needs nothing but coordinates. Everything that consumes such a
field uses the same tables the renderer does: the isosurface polygoniser, the sphere-trace
Lipschitz estimate, the medium's majorant-density scan and the GRIN marcher. The one
remaining exception is a **load-time constant** site, which is evaluated before any table
view exists, and there a sample is a compile error. Worked example:
`scenes/grid_field.ftsl` (a 5×5 lattice read as an isosurface height field, plus a 1-D
profile read as a medium's density). The two names live in **separate namespaces**: a grid
called `foo` is not reachable as `scatter:foo`.

The whole path is shared with the GPU: the `PatGrid` / `PatScatter` headers and the one
flat number pool they share upload verbatim and the device runs the *same* sampler
functions, so either table renders identically on either backend.

**POV-Ray internal functions:** the whole classic `functions.inc` isosurface library is
built in — `f_torus`, `f_heart`, `f_klein_bottle`, `f_superellipsoid`, `f_dupin_cyclid`,
`f_helix1`, `f_spiral`, `f_boy_surface`, `f_kummer_surface_v1/v2`, … (~73 functions, exact
ports of POV-Ray's `source/vm/fnintern.cpp`). As in POV-Ray, the **first three arguments
are the coordinates** and the rest are parameters: `f_torus(x,y,z, majorR, minorR)`,
`f_heart(x,y,z, strength)`, `f_superellipsoid(x,y,z, e, n)`. They shine as `isosurface`
`function { expr "…" }` leaves (§ isosurface / README) but work in any pattern `expr`.
The ~5 noise-/pattern-based entries (`f_noise3d`, `f_ridged_mf`, `f_hetero_mf`, `f_ridge`,
`f_pattern`) are not yet available. Regenerate via `tools/pov_functions_gen.py`.

**Operators:** `+ - * / % ^` and unary `-`. `%` is floating-point modulo.

> **There is no `mod()` function** — use the `%` operator: `(floor(u*8)+floor(v*4)) % 2`.
> Unknown identifiers are a hard error ("unknown identifier '…'").

### 6.2 `t` — the frame's time (0.479.0)

A scene file can describe a whole shot: an expression the render evaluates may read **`t`, the
frame's time in seconds**, and ftrace renders each frame at its own `t`. A glass gyroid that
turns, a pattern that flows, a fog that drifts — written once, in the file:

```
isosurface "gem" {
    function { expr "sin(9*x + 2*pi*t/6)*cos(9*y) + sin(9*y)*cos(9*z + 0.7*sin(t)) + sin(9*z)*cos(9*x)" }
    contained_by { min -0.3 0.05 -0.3  max 0.3 0.65 0.3 }
    material glass
}
pattern "flow" { expr "0.5 + 0.5*sin(12*x + 2*pi*t/1.5)" }
medium { sigma_s 1.2  bounds { min -1 0.6 -1  max 1 1.4 1 }  density "0.2 + 0.8*saturate(0.5 + 0.5*sin(7*x + 3*t))" }
```

**A frame's time.** A camera path's (`camera_path`, `camera_orbit`, `camera_curve`) frame *i*
is at **`t = i / fps`**, the path's own `fps`, else the scene's (`scene { fps 30 }`). That is
the frame's place in its path, whichever frames a run renders: `-camera fly` renders `fly007`
at the same `t` as `-camera fly007` alone, or `-camera fly -frames 7 7`. A scene that reads `t`
and has a path with no fps anywhere is an error — nothing says when its frames are. A **still**
camera is at `t = 0`, or at the command line's **`-at <seconds>`** (not `-time`, which is the
render's wall-clock budget). `-at` times the stills only.

**Where `t` is in scope** — every expression the render evaluates, at a hit, a march step or a
point in a volume:

| site | `t` |
|---|---|
| an isosurface's `function { expr }` (§10.1) | yes |
| a `pattern` block's `expr`, and the material slots that take one (`roughness pattern:…`, `weight_map`, `emit_map`, an inline array literal's coordinate, …) | yes |
| a record's scalar stops, a `from REC(driver)` driver, a `slot = <expr>` override (§7.5) | yes |
| a material application's argument, `gold(u=0.2*t)` (§7.6) | yes |
| a medium's `density` and `ior` (§12) | yes |
| a number in a block — a transform, a light's power, a camera's values | not yet (FTSL-TIME 36b) |
| a procedural `texture { rgb … }` (baked once, at load), an `upsample` body, a record ref at a constant value site (`palette.fov[2]`) | no: evaluated once, while the scene loads |
| a `camera_curve` record-track driver | no: it reads the path's position `progress` (§15.3) |

Out of scope, `t` is an error that says so. A record whose stops read `t` is not a constant, so a
constant site that would sample it refuses it as it refuses one whose stops read `u`.

**A scene reads `t` where something rendered does** (0.480.0): an isosurface, a medium, or a pattern,
record binding or record's stops that a material a surface shows takes (a used mix's or layered
stack's parts count), or a light's emission pattern. A `pattern` no slot takes, a record no material
binds, a material no surface shows — a library's, `include`d whole — make no scene time-dependent: it
renders as a still scene does, shares its light side across a flyby's frames, and needs no `fps`.

**What it costs.** Each sub-expression of `t` alone — `2*pi*t/6`, `0.7*sin(t)`, `0.3*cos(1.3*t)`
above — is evaluated **once a frame** and stands in the program as that frame's value (on the GPU,
a launch constant), so a march step pays one load for it however long it is. A scene that reads
no `t` compiles to exactly what it did before and renders bit for bit as before on the CPU; on the
GPU, whose kernels the feature recompiled, to their last bits (`tools/check_bitid.py` against
0.478.0: one pixel of 6912, at a curve's silhouette, in modes D and J). One exception, from 0.480.0:
a medium whose `ior` is an expression of literals (`ior "4/3"`), not one number, bends nothing --
it is one index everywhere, as a lone number always was -- so its light connections go straight
through the region instead of avoiding it. The image is the same to noise (the same mean,
`tools/check_ftsl_time.py` 22), not bit for bit.

**A frame renders exactly as its time written in.** Frame *i* of the gyroid above renders the same
image, byte for byte in its HDR output, as the scene with `t` replaced by the literal *i/fps* — on
the CPU and the GPU, in every mode (`tools/check_ftsl_time.py`; on the GPU, modes M and J only to
their atomic sums' last bits, as any two renders there). Each sub-expression is evaluated by the
same arithmetic, in the same precision, that would evaluate the literal.

**What is remade a frame.** Whatever the load makes from a field or pattern that reads `t` is made
again at each frame's time, and everything else is kept: an isosurface's Lipschitz bound where no
`max_gradient` is given (give one that holds at every `t` and nothing is estimated), a medium's
majorant (where no `density_max` is given) and its majorant grid where its density or bound reads
`t`, an implicit bound's inside sign, and the selection weight of a light whose `emit_map`
pattern, or whose glowing field, reads `t`. A medium's `ior` that reads `t` but no point (`ior
"1.33 + 0.05*sin(t)"`: one index everywhere, a frame) remakes nothing and bends nothing, as a
literal index does not. A sub-expression whose value has not changed since the last frame changes
nothing; each frame's log line says what it remade (`[time] t = 0.333 s: remade …`).
Anything rendered once for several cameras — mode M's photon map, a mode-A/B shared flight, mode
J's light-side realizations, the exposure meter's map, `-radcache`'s table — serves only cameras at
one time: a flyby of a scene that reads `t` builds one per frame, and the log says so (`[time] …`).
A mode-A/B `-beams` flight, which needs several cameras, is then a camera's own, without beams
(a warning says the scene reads `t`). A photon map (`-savemap`) or a checkpoint saved at one time is
refused at another.

**loom's `t`.** loom's shots have a `t` of their own, a loop's phase in [0, 1), which loom bakes
into the numbers of the file it writes a frame; it writes no `t` into FTSL, so nothing changes
for it.

---

## 7. `material` — surfaces

```
material "name" { type <kind>  <params> }
material "name" { preset <recipe>  [overrides] }
```

### 7.1 `preset <recipe>` (whole-material recipes)

Fills a complete material; a few knobs may be overridden afterward
(`roughness`, `film_ior`, `film_thickness`, `film_thickness_map`, `reflect`, `ior`).

- **Metals** (glossy, roughness 0.05): every `metal:` name — `gold`, `silver`,
  `copper`, `aluminium`, `chromium`/`chrome`, `brass` (also `Au`/`Ag`/`Cu`/… ).
- **Glass** (dielectric): `glass` (=BK7) and every `glass:` name (`BK7`, `SF10`,
  `diamond`, `water`, …) -- among them the gems `diamond`, `cubic-zirconia`/`cz` (the fake
  diamond) and `sapphire`.
- **Structural colour**: `soap-bubble`/`bubble`, `oil-slick`/`oil`,
  `anodized-ti`/`anodized-titanium`, `morpho`, `beetle`/`jewel-beetle`,
  `nacre`/`mother-of-pearl`.
- **Colour-shift paint**: `chameleon`/`colorshift` (Cr / MgF2 / Al flakes as a rough reflector:
  lime green → teal → blue → violet with the angle).
- **Titania-coated stones**: `titania-coating`/`titania-rhinestone` (lead-crystal glass under
  a 250 nm titania film: cyan to violet with the angle) and `titania-cz` (a cubic-zirconia
  fake diamond under 60 nm, for surface sparkle). Set `film_thickness` for another colour.

### 7.2 `type <kind>`

| type | key params (defaults) |
|---|---|
| `diffuse` | `reflect <spec>`(whitewall 0.75); `reflect texture:<n>` for a spatially-varying albedo; `reflect pattern:<n>` for a procedural greyscale one, `reflect_map` to modulate either |
| `translucent` | `reflect <spec>`(0.4); `transmit <spec>`(0.4) — two-sided Lambertian (diffuse transmission / thin-SSS look). Front hemisphere scatters `reflect`, back hemisphere scatters `transmit`; light diffuses THROUGH the surface. `reflect texture:<n>` allowed, and both slots take a pattern (`reflect`/`transmit pattern:<n>`, `reflect_map`/`transmit_map`). Alias: `diffuse_transmit`. `reflect`+`transmit` are energy-clamped to ≤1. |
| `mirror` | `reflect <spec>`(0.95) |
| `halfmirror` | `reflect <spec>`(0.5) |
| `glossy` | `reflect <spec>`(0.9) or `reflect pattern:<n>`/`reflect_map`; `roughness <r>`(0.2) or `roughness pattern:/texture:<n>`. A GGX microfacet lobe with its multiple scattering (since 0.445.0); `roughness` is its width, GGX alpha 0.646 r (the width the Phong lobe it replaced had), held to 0.001–2, and `reflect` its albedo at every roughness |
| `filter` | `transmit <spec>`(0.5) — a colored gel / Wratten filter: a thin non-scattering absorber. A ray passes straight through (no reflection, no refraction) and survives with probability T(λ). Feed T from a measured curve (`transmit filter:red-25`, `transmit file:…csv`) or a primitive (`transmit gaussian center=630 sigma=25`); `transmit pattern:<n>` / `transmit_map` vary it across the surface. |
| `dielectric` | `ior <spec>`(BK7); `roughness`(0)/map; `absorb <spec>`(0) Beer-Lambert tint per metre |
| `thinfilm` | `ior`(1.5); `film_ior <spec>`(1.30) -- a number, or a dispersive index such as `glass:titania`; `film_thickness <nm>`(300)/`film_thickness_map`; `substrate_k <spec>`(0). With a clear substrate (`substrate_k` 0) this is the surface of a body of index `ior`, coated: the ray refracts in and is then inside that body, as with `dielectric`, so give it a closed shape. A free-standing film (a soap film, a bubble's wall) has air on both sides: `ior 1`. `roughness <r>`(none) or `roughness pattern:/texture:<n>` on an **opaque** film (`substrate_k` > 0 at every wavelength) makes a rough interference reflector: the `glossy` lobe of that roughness, weighted by the film's reflectance at the half-vector's angle, which every mode renders, the forward ones included; `reflect`(1) tints it. A clear film with a `roughness` is an error. |
| `grating` | `reflect`(0.9); `groove_spacing <nm>`(1000); `groove_dir <x y z>`(0,1,0); `max_order`(3) |
| `fluorescent` | `reflect`(0.1); `absorb <spec>`; `emit <spec>`; `yield`(1) |
| `hair` | fiber BCSDF for `curve`/`fur` strands (Marschner R/TT/TRT, Chiang form). `reflect <spec>`(0.3) — the colour you want the *coat* to be, inverted into an interior absorption, **not** a Lambertian albedo; `sigma_a <spec>` — that absorption directly, in 1/(fiber radius), and it **wins** over `reflect` when present; `eta`(1.55); `beta_m`(0.3) longitudinal roughness; `beta_n`(0.3) azimuthal roughness; `alpha`(2.0) cuticle scale tilt in **degrees**. The scattering **medulla** (Yan et al. 2017), which is what makes fur read as fur rather than hair: `medulla`(0) is κ, the core radius as a fraction of the fiber's, and 0 leaves a solid cylinder and makes the rest inert; `medulla_sigma_s`(0); `medulla_sigma_a`(0); `medulla_g`(0) core anisotropy. `preset <species>` loads a measured fiber — `bobcat cat deer dog mouse rabbit raccoon redfox springbok human` — as **defaults**, so any key written alongside it still wins. See REFERENCE.md § Hair and fur fibers. |
| `multilayer` | `ior`(1.5); `substrate_k`(0); ordered `layer <n> <k> <thickness_nm>` list (outermost first). With a clear substrate and no absorbing layer, the surface of a coated body of index `ior`, as `thinfilm`: close it. `roughness` on an opaque stack (an absorbing substrate or layer): a rough interference reflector, as `thinfilm`. |
| `mix` | stochastic blend of children — see §7.3 |
| `layered` | specular coat over a weighted body — see §7.4 |

Scalar-parameter maps: `roughness` / `film_thickness_map` / `weight_map` accept
`pattern:<name>` (math over x,y,z,normal,u,v) or `texture:<name>` (grayscale UV map); a
`film_thickness_map` or `weight_map` that names neither is an error, and so is a `reflect_map`,
`transmit_map`, `emit_map` or a light's `spd_map` that names no pattern (they take no texture).
A map may also name another material's scalar property (`film_thickness_map gold.film_thickness`,
§3.2): its pattern, or no map where it holds a constant. A spectral property (`gold.reflect`) is
no scalar map, and is refused.

**Pattern-driven reflectance, transmittance and emission.** The `reflect`, `transmit` and
`emit` slots take a pattern too, and a scalar in a spectral slot is a per-hit **multiplier**
on whatever the slot otherwise holds:

```
material "ramp"  { type diffuse reflect [0 1](u) }                     # greyscale ramp
material "rings" { type diffuse reflect pattern:p_rings }              # the same, named
material "tint"  { type diffuse reflect rgb 0.9 0.22 0.12             # colour from here…
                                 reflect_map pattern:p_rings }         # …variation from here
material "skin"  { type diffuse reflect texture:wood                   # an image albedo…
                                 reflect_map pattern:wear }            # …weathered per hit
material "panel" { type translucent reflect 0.15 transmit [0 1](u) }   # opaque -> clear ramp
material "gel"   { type filter  transmit gaussian center=630 sigma=40  # colour from here…
                                transmit_map pattern:p_rings }         # …strength from here
material "strip" { type diffuse reflect 0.0 emit blackbody 5200        # a lamp's colour…
                                emit_map pattern:p_rings }             # …brightness profile
```

A pattern written *into* `reflect` is alone in the slot, so the base spectrum becomes a flat
1.0 and the albedo is the pattern's own value — a greyscale reflectance, and the reason
`reflect [0 1](u)` (§6.1) means what it looks like. `reflect_map` instead modulates an
authored spectrum or texture, or a pattern written into `reflect` (the two multiply, each clamped to
[0,1] first, as every slot multiplier is). Because the pattern is a scalar it can only ever darken or
brighten: **colour comes from the spectrum/texture, never from the pattern.** The multiplier
is clamped to [0,1], so a runaway formula cannot manufacture energy.

`transmit` / `transmit_map` work identically on the transmit slot — a `translucent`'s
back-hemisphere albedo (still energy-guarded so reflect + transmit ≤ 1) or a `filter`'s
per-wavelength gel transmittance.

Reflect patterns are supported on `diffuse`, `translucent`, `mirror`, `halfmirror`, `glossy`,
`grating` and `hair` (on a fiber the pattern modulates the colour that is inverted into
`sigma_a`, so it varies the strand's absorption per hit); transmit patterns on `translucent`
and `filter` — the families whose slot goes
through the shared per-hit accessor. Elsewhere the spectrum is read directly (or not at all)
and a pattern would be dropped in silence, so the loader **refuses** it there instead.

**`emit` / `emit_map` — emission profiles.** Same two spellings, same clamped scalar
multiplier, on the emission slot; a `light` block spells its slot `spd`, so there the pair is
`spd pattern:<n>` / `spd_map pattern:<n>`. Three things make emission different from the other
two slots:

* **A `light` block's profile: on `area` lights only.** An emission profile is read from *both*
  sides of transport — once when a camera path lands on the emitter, once at the point NEE / a
  light subpath samples on it — and MIS combines the two, so if they disagreed the image would be
  **biased**, not merely noisy. A rectangular area light (bilinear parameters) and a mesh emitter
  (barycentric UVs) report a sampled (u,v) that provably equals the one a hit interpolates; an
  emissive sphere or isosurface is sampled through a real hit on it (since 0.442.0), so it may
  carry one too. A `sphere` / `cylinder` / `spot` / `sun` / `env` *light block* is **refused**.
* **`power` / `lumens` normalise the *unpatterned* spectrum.** The pattern is a pure
  post-multiplier on radiance, so a profile averaging 0.5 emits about half the requested flux.
  Scale `power` up to hold total output fixed. (Since 0.442.0 the light is *chosen* for sampling
  by the light the pattern lets out, measured at load, so a mostly dark profile no longer takes
  light samples from the scene's other lights; what it emits is unchanged.)
* **CPU *and* GPU** (ported in 0.82.0). `DMaterial::emitPat` / `DEmitter::emitPat` mirror the
  host pair, so an emission pattern no longer forces a CPU fallback.

**Every emissive surface is a light** (since 0.442.0). A material with `emit` lights the scene
wherever it is bound — a `mesh`, a bare `quad` or `polygon`, a `sphere`, an `isosurface` or CSG
solid, a `mesh_instance` — in every mode alike: ftrace registers an emitter for it at load (one per
`mesh` block, one for the material's other triangles -- per motion, and per pattern frame for a
patterned emission -- and one per sphere or isosurface; an isosurface's is sampled by the lines
through its box, which find its surface wherever it is, so even a thin wire frame lights the
scene exactly). Before 0.442.0 only a `mesh` block's did, and the rest glowed and lit nothing in
some modes and all of themselves in others. `emit` goes on a `mix`'s or `layered`'s layers, not on
the compound itself, which is refused (every hit on it takes one of its layers).

**`glow_only on` — a glow that lights nothing.** On a material with `emit`, it keeps the surface a
glow: seen by the camera, and through the mirrors, glass and glossy reflections after it, and
lighting nothing — no surface, no medium, in any mode. Use it for a glowing grid or a neon outline
meant to read as light without casting any. The forward modes (`A`, `B`, `V`, and mode `P`'s
forward layer) see such a glow only where the camera sees it directly, as they see the sky; mode
`C` does not see it at all.

```
material "neon" { type diffuse  reflect 0.02  emit gaussian 528 34 0.5  glow_only on }
```

**`emit_two_sided on` — a surface that glows on both faces** (since 0.447.0). Emission is
one-sided: a surface emits toward its front, the side its winding (a `quad`'s `u`×`v`) or its normals
face. `emit_two_sided on`, on a material with `emit`, makes both faces emit at one radiance -- a sheet
lit both ways, a glowing sign seen from either side, an emissive panel hung in a room -- and lights the
scene from both in every mode (its light is two emitters, a face each); a `mesh` block's `power` is
then the two faces' total. It is for sheets -- a quad, a polygon, an open mesh, a `mesh_instance` of
one -- on a `diffuse`, `glossy` or `mirror` material, and is refused on a sphere, an isosurface or a
mesh (or box of quads) that closes a solid (which have an inside), on a material light crosses (whose
faces tell which way a ray goes), and on a layer of a `mix` or `layered` material (which face a ray
meets is settled before the compound picks its layer). With `glow_only on` it is a glow seen from both
sides. A `light area`'s `two_sided on` is the same, and is refused on any other kind of light. Both
take `on` or `off` (or true/false, yes/no, 1/0), or the key alone for on, as `glow_only`,
`hide_camera`, a tube's `caps` and a medium's `rayleigh` do: any other word is an error.

```
material "sign" { type diffuse  reflect 0.05  emit blackbody 3200  emit_two_sided on }
```

Refused, unless the material is `glow_only`: an emissive material on a curve or `fur` (nothing
samples a strand), as the child of a `mix` or `layered` material (the share of the surface it
covers varies), on an isosurface whose motion stretches it unevenly, and on `mesh_instance`
placements that move differently from the material's other surfaces without a `material`
override of their own.

Worked examples: `scenes/reflect_pattern.ftsl`, `scenes/transmit_pattern.ftsl`,
`scenes/emit_pattern.ftsl`.

### 7.3 `mix` — stochastic material blend

```
material "speckle" {
    type mix
    layer "gold" 0.5
    layer "ink"  0.5
    weight_map pattern:uvcheck    # optional, requires exactly 2 layers
}
```

- Each `layer "child" weight` names another material and its selection probability;
  weights must be ≥ 0 and sum to ≤ 1.
- Children may be declared before or after the mix (resolved in a second pass).
  **Nesting is not allowed** (a layer may not itself be a mix/layered).
- `weight_map pattern:/texture:<n>` drives child-0's probability per hit (child 1 =
  1 − map); requires **exactly two** layers.

### 7.4 `layered` — physical coat + body

```
material "carpaint" {
    type layered
    ior 1.5                       # body / effective index
    coat {
        reflectance fresnel       # fresnel (default) | thinfilm | manual
        scatter analytic          # analytic (default) | stochastic — see A3 below | none (glTF's model)
        roughness 0.05            # glossy coat lobe; map allowed
        ior glass:BK7             # coat index (fresnel/thinfilm)
        film_ior 1.30  film_thickness 300  film_thickness_map texture:t   # thinfilm coat
                                  # (film_ior a spectrum too: glass:titania is a titania coat;
                                  # the map, pattern:<n> or texture:<n>, is a 0..1 profile of
                                  # film_thickness, held to 0..1)
        specular 0.05             # flat reflectance (manual model)
        absorb rgb 400 2600 5200  # TINTED lacquer: sigma_a inside the layer, 1/m
        depth 0.0001              # layer thickness in METRES (needed by `absorb`)
    }
    layer "base" 1.0              # body lobes, resolved like a mix
}
```

**`scatter none` — glTF's coat (0.371.0; alias `gltf`).** No internal bounce at all: every bit of
light the body sends back up leaves through the coat, and none of it is reflected back down. The body
keeps the albedo it was given, and the surface's albedo is `F + (1 - F) a`, the coat's Fresnel
reflectance plus the rest of the body. That is glTF's dielectric exactly (`fresnel_mix`: the base
colour is the diffuse lobe's albedo, weighted by `1 - F`). It is what a glTF import's
`-import-specular layered` uses, because an asset's base colour was authored for that model; the
varnish series below would darken it. A `scatter none` body under a tinted coat (`absorb` + `depth`)
still takes one pass through the tint, in and out.

**`scatter stochastic` — the directional fix (A3, 0.354.0).** Expanding the analytic series shows
what it assumes:

```
a (1 - F) / (1 - a F)  ==  SUM_k  a^(k+1) F^k (1 - F)
```

— the number of body bounces before escape is **geometric**, every bounce escaping with the same
probability. That is exactly right for a Lambertian body and exactly wrong for a directional one: a
near-smooth body returns light at the mirror angle, *inside* the critical cone, so it escapes on the
first attempt and the higher terms vanish. Measured against an explicitly traced coat, the analytic
albedo is flat in roughness while the truth falls, giving errors up to **−32 %**.

`scatter stochastic` keeps the expansion and drops the assumption: it simulates the layer stack
position-free (`src/layered.h`) and uses the **measured** distribution of bounce counts. That
distribution depends on the coat index and the body's lobe shape but **not** on its albedo, so it is
computed once per body at scene build and then serves every wavelength and every albedo for free —
which is what makes it affordable. Measured on a furnace (with the Phong glossy body before 0.445.0;
the body is the GGX lobe with its multiple scattering since, as every glossy lobe is):

| body roughness | true | `analytic` | `stochastic` |
|---|---|---|---|
| 0.02 | 0.6288 | 0.4283 (−31.9 %) | **0.6191 (−1.5 %)** |
| 0.10 | 0.6218 | 0.4283 (−31.1 %) | **0.6106 (−1.8 %)** |
| 0.25 | 0.5760 | 0.4283 (−25.6 %) | 0.5892 (+2.3 %) |
| 0.45 | 0.4954 | 0.4236 (−14.5 %) | 0.5503 (+11.1 %) |

Worst error 31.9 % → 11.1 %, and near-exact at the smooth end where the analytic model was worst.
The residual at high roughness is the known limitation: the moments are averaged over a
cosine-weighted **incidence**, because the albedo accessor they feed has no incident direction, and
the escape statistics vary with incidence more as the body roughens. It stays off by default so no
existing scene changes appearance without being asked. A GGX body's moments take its draws' weights
(f cos / pdf, which follow the exit angle), so they are the lobe's and not its sampler's; the table above
predates that and the GGX body both. Verified by `ftrace -checklayered` (eight
tests, including that a Lambertian body reproduces the analytic form it generalises, and a glossy one
its own walk) and identical
on both backends to 0.49 %.

**The body is seen THROUGH the coat, both ways** (0.323.0). Light that leaves the body meets the
coat from inside and, past the critical angle (~41.8 deg at n = 1.5 -- most of a cosine-weighted
hemisphere), is thrown back down to scatter again. Summing that series replaces the body's albedo
`a` with `a (1 - F_dr) / (1 - a F_dr)`, which is exactly 1 at `a = 1` (a white body under a clear
coat conserves energy) and nonlinear below it. So **a coated colour deepens** the way varnish does,
instead of being washed out by the white specular laid over it. Nothing to author -- it follows from
`ior`.

**The coat works the same both ways** (0.444.0). Light the body scatters crosses the coat twice, in
and out, and a clear coat transmits `T = 1 - R` each way. A diffuse (or translucent, or fluorescent)
body sends its light out in every direction, and its albedo above already holds the coat's AVERAGE
escape (`1 - F_dr` is exactly `T-bar / n^2`, `T-bar` being `T`'s cosine-weighted mean), so it passes
`T(in) T(out) / T-bar` of what that albedo says: light and view near the normal read a few per cent
brighter than the average, grazing ones darker, and the energy is the same. A glossy or mirror body
sends its light back near the mirror of its arrival, whose escape its albedo holds, so it passes
`sqrt(T(in) T(out))` -- exactly the coat's `T` for a mirror, which keeps a white mirror under a clear
coat at exactly the light it receives. The coat's own reflection takes its Fresnel (or thin-film)
term at the half vector of the two directions, as a microfacet coat's does, and the coat's angles are
read at the shading normal, so it follows a normal map. All of it is symmetric in the two
directions, so every mode -- R, B, D, J, U, M, S -- renders the same material: before 0.444.0 each
took the coat's transmission only at the end its own walk started from, and on a room of coated
walls lit at a grazing angle they read 1-10 % apart. `reflectance manual` (a constant R) is
unchanged, and a `hair` layer keeps its own lobes bare: a fibre has no face for a coat to lie on.

**A coat lies over a surface, not a solid.** A `dielectric`, `thinfilm` or `multilayer` layer is
refused at load: its light goes on into the solid's interior, where the coat's coin and transmission
mean nothing, and `thinfilm` and `multilayer` are themselves the coated dielectrics.

**`absorb` + `depth` make it a TINTED lacquer** (0.324.0). `absorb` is the layer's absorption
coefficient sigma_a in **1/m** (any spectrum form: a number, `rgb`, a named `spectrum:`), and
`depth` its thickness in **METRES**. Beer-Lambert applies on the way in, on the way out, *and* on
every internal round trip the series above takes -- which is why a tinted coat goes far deeper than
one crossing of it would suggest.

> **`depth` is not `film_thickness`.** `film_thickness` is the **nanometre** wave-optics film of an
> iridescent (`reflectance thinfilm`) coat -- a different physical quantity, eight orders of
> magnitude away. They are deliberately separate keywords so the units cannot be confused.
> **Both `absorb` and `depth` are required** for absorption to do anything: sigma_a with no
> thickness is not an optical depth, and a thickness with no sigma_a is a clear coat.

### 7.5 `record` — parametric slot LUTs

A **record** is a named bank of per-channel look-up tables over a shared scalar
domain `[lo,hi]`. A per-hit **driver** scalar samples every channel at once; each
channel whose name matches a real material slot fills that slot at the driven value.
This turns a single expression into a coordinated sweep across a material's slots.

```
# palette that ramps a diffuse albedo steel -> gold -> copper across the domain 0..1
grad = range 0-1 [
    reflect   spectrum:steel  spectrum:gold  spectrum:copper
    roughness 0.05  p:0.7 0.4  0.6
    interp    smooth
]
```

- **Declaration:** `NAME = range LO-HI [ … ]` (top-level, like `spectrum`/`pattern`).
  The domain is `LO-HI` or `LO HI` with `HI > LO`.
- **Channels** are one line each, `name stop stop …`. The channel **name is matched
  to a material slot by destination** — `reflect` drives the diffuse albedo,
  `roughness` drives the glossy roughness. A name that matches no slot is simply not
  auto-bound (reserved for later stages); a slot with no channel keeps its constant.
- **Stops** are laid out evenly across the domain. Prefix any stop with `p:<pos>` to
  **pin** it to an explicit domain position; unpinned runs redistribute between the
  pinned anchors. Positions must stay in `[lo,hi]` and be non-decreasing.
- A channel is a **colour** LUT if it carries an **inline colour tag** (below) or its
  stops are prefixed spectrum refs (they contain `:`, e.g. `spectrum:steel`,
  `metal:copper`); otherwise it is a **scalar** LUT whose stops are pattern expressions
  (a literal, or math over `x y z nx ny nz r u v f` and functions like `noise(…)` — the
  §6.1 language). A channel may not mix the two.
- **`interp nearest|linear|smooth`** selects the sampling mode (default `linear`).
  `smooth` is a monotone (Fritsch–Carlson) cubic — no overshoot. Colour channels
  interpolate in linear RGB, then upsample back to a reflectance spectrum.

#### Inline colour channels

A colour channel doesn't have to name pre-declared spectra. Prefix the stop list with
any **colour head** — `rgb`, `hsv`, `hsl`, any of their upsampler / emission variants
(`…line`, `…illum`, `…smits`, `…box`, `…meng`), or a user upsampler `rgb:<name>` (§3.6)
— and write the triples inline. The tag
applies to the whole channel and fixes each stop's arity at 3, so a *lone* stop needs no
disambiguating comma. Components go through exactly the same evaluator as a top-level
`spectrum "x" = rgb …` declaration, so every colour head is available here:

```
palette = range 0-1 [
    reflect  rgb 0.9 0.1 0.1, 0.1 0.9 0.1, 0.1 0.1 0.9   # red -> green -> blue
    tint     rgbmeng 0.15 0.65 0.85                       # one stop, smoothest-metamer
    glow     hslline 0.55 0.9 0.5, 0.10 0.9 0.5           # line-emission head
]
```

#### Stop delimiters — the precedence ladder

The three stop delimiters form a fixed **precedence ladder**, not an interchangeable
set:

| delimiter | binds | analogy |
|---|---|---|
| whitespace | tightest | `×` — juxtaposition builds one group |
| `,` | looser | `+` — opens a new outer level |
| `[ ]` | anywhere | parentheses — an explicit level |

So `1 1 1, 2 2 2` reads as `(1·1·1) + (2·2·2)`: two groups of three. Because the
precedence is fixed, **structure comes from the delimiters alone** and a channel's arity
only *validates* what they already said — which is why these are all the same channel:

```
reflect  rgb 0.9 0.1 0.1, 0.1 0.9 0.1        # comma-separated triples
reflect  rgb [0.9 0.1 0.1] [0.1 0.9 0.1]     # bracketed groups
reflect  rgb [0.9 0.1 0.1, 0.1 0.9 0.1]      # one bracketed comma list
```

and bracketing one level is idempotent, so `rough 0 0.5 1`, `rough [0 0.5 1]` and
`rough 0, 0.5, 1` are all the same three scalar stops.

Parens `( )` are **not** a rung — they belong to expressions (§6.1) — so a parenthesised
run is opaque and its inner commas split nothing: `0  clamp(u,0,1)  1` is three stops.
`p:<pos>` pins are orthogonal and work in either spelling (`p:0 0, p:0.25 0.5, p:1 1`).

A channel line that uses **none** of `,` `[` `]` and has **no colour tag** is read
exactly as it always was, so the ladder is a strict addition — no pre-existing scene
reparses differently. One consequence worth knowing: an *untagged* multi-component stop
(`tint 0 0 0,`) has no destination slot in ftrace and is an error; tag it
(`tint rgb 0 0 0`) to say what those three numbers mean.

**Binding a record to geometry** uses the inline `material NAME(driver)` form in any
primitive's `material` field, where `driver` is a pattern expression evaluated per
hit:

```
sphere { center 0 0 0  radius 1  material grad(u) }              # sweep along u
sphere { center 2 0 0  radius 1  material grad(noise(9*x,9*y,9*z)) }  # mottled by noise
```

**Override blocks** — a named `material "m" { … }` block can *import* a record in
bulk with `from R(driver)` and then override individual slots. Statements resolve in
written order, **last-write-wins** per slot:

```
material "swept" {
    from palette(u)                     # bulk import: every matching channel binds,
}                                        #   all driven by u
material "mixed" {
    type glossy
    from palette(noise(7*x,7*y,7*z))    # record drives reflect (mottled by noise)…
    roughness = 0.5*(1+sin(v*12.56))    # …but roughness comes from a direct expression
}
material "picked" {
    from palette(u)
    reflect = palette.reflect[2]        # constant stop selector: pin to the 3rd stop
}
```

A slot RHS after `=` may be:
- a **math expression** (scalar slots only) — `roughness = 0.5*(1+sin(v*12.56))`;
- a **bare imported channel name** — binds that channel using the driver it was
  imported with;
- **`RECORD.channel`** — the channel of a record, driven by the `from RECORD(…)`
  driver in the same block (error if that record was never imported);
- **`RECORD.channel[i]`** (or **`self.channel[i]`**) — a **constant stop selector**
  that pins the slot to the channel's `i`-th stop (0-based), ignoring the driver.

A later `from` re-imports and its driver wins for the slots it covers. Type rules
still apply: `reflect` needs a colour channel, `roughness` a scalar; assigning a
scalar expression to `reflect` is an error.

**Record refs as plain values** — a record channel can also be read *anywhere a value
is read*, not just inside an override block, as long as the reference resolves to a
**constant** (a record is a curve, so a value site needs one point on it). Every field that
reads a number refuses anything that is not one, naming the field and its line, and a field of
three numbers (`origin`, `center`, `translate`, …) written with fewer, or a `scale` of two;
one read after the scene's records and materials -- a material's, an object's, a light's, a
camera's -- also takes such a ref or a material property (`gold.roughness`). `scene { }`, a
`pattern`, a `grid`, a `scatter` and a `texture` are read before them. Two forms:

```
spectrum "cu" = palette.reflect[2]              # top-level spectrum = the 3rd reflect stop
material "pick" { type diffuse reflect palette.reflect[2] }   # colour slot = a stop, verbatim
material "samp" { type diffuse reflect palette.reflect(0.0) } # colour slot = sample at driver 0.0
material "frost" { type glossy reflect steel roughness palette.gloss(0.5) }  # scalar slot = sample
```

- **`RECORD.channel[i]`** — the channel's `i`-th stop (0-based), used verbatim.
- **`RECORD.channel(c)`** — the channel sampled at a **constant** driver `c`
  (interpolated per the record's `interp`). The channel must be explicit here — the
  bare-`RECORD(c)` shorthand only exists inside a material where the destination slot
  names the channel.

A colour site (a `spectrum`, a `reflect`/`transmit`/`emit` slot) needs a **spectrum**
channel; a scalar site needs a **scalar** channel — a type mismatch is an error, as is
a stop index out of range.

**Scope check.** The driver in `RECORD.channel(c)` is an ordinary pattern expression,
but a value site only permits the driver *variables that are in scope there*. A material
slot is a per-hit surface site, so surface intrinsics (`x y z nx ny nz r u v f`) are in
scope — but a **standalone value** (a top-level `spectrum`, a light SPD, a camera scalar)
is evaluated once at load time, so **no** per-hit variable is in scope. Writing
`palette.reflect(u)` at such a site is a **scope error** (`u` has no meaning there); only
a constant driver like `palette.reflect(0.3)` is allowed. This is the general rule behind
"can a light carry a `from`?" — yes, but only a constant one.

> **GPU note:** record-driven `reflect` and `roughness` slots render on the GPU as on the
> CPU, a channel of any number of stops (`tools/check_record_smooth.py` holds the two to
> each other).

### 7.6 Named inputs — materials as parameterized bundles

A material property is an **expression over named inputs**, and a material is a bundle
of those properties — so the material is itself a **function**, whose free-input set is
the union of its properties' free inputs. **Applying** it at a use site binds those
inputs across the whole bundle at once:

```
pattern "rough_ua" { expr "0.5*a*(0.2+0.8*u)" }        # free inputs: a, u

material "gold" {
    type glossy
    reflect spectrum:gold
    roughness pattern:rough_ua
    albedo_default 0.5                                  # fallback for an unbound `a`
}

sphere { center 0 0 0  radius 1  material gold(u=v,a=1) }   # bind u<-v, a<-1
sphere { center 2 0 0  radius 1  material gold(u=v a=1) }   # identical — same §7.5 ladder
sphere { center 4 0 0  radius 1  material gold(u=v) }       # partial: a -> albedo_default
```

The bindable inputs are the surface intrinsics `x y z nx ny nz r u v f` plus **`a`**.

**`a` (albedo)** is the one named input with **no per-hit intrinsic**, so it must be
resolved at *load* time: either to whatever a use site binds it to, or — unbound — to
the material's **`albedo_default`** (default `1.0`). It is therefore in scope only where
a material can resolve it: a `pattern` block's `expr`, a record material driver, a
`from` driver, and a material override block's slot RHS. Writing `a` anywhere else (an
implicit field formula, a load-time constant) is a scope error.

**Unbound inputs keep their system defaults** — `u` left unbound is still the surface
`u`. Only `a` has a load-time fallback rather than a per-hit meaning.

**Positional application** binds the sole *still-free* input, so it needs exactly one to
remain after the named arguments are taken:

```
material gold(0.5*u+0.5*v)      # OK only if the bundle has exactly one free input
material gold(0.5,a=1)          # OK — `a` goes by name, leaving one input for the positional
material gold(0.5)              # error if two inputs are still free — bind by name
```

At most one positional argument is allowed, and an argument — positional or the RHS of
`name=…` — is an **arbitrary expression** evaluated in the *consumer's* scope (so `u=v`
feeds the consumer's surface `v` into the material's `u`). `a` is **not** in scope in an
argument, since the consumer is geometry and has no albedo to offer.

> **Syntax note:** the argument list **may contain spaces** — `gold(a=1, u=v)` and
> `gold(0.5*u + 0.5*v)` are both fine. A space normally ends a value, but the tokenizer
> matches a *balanced paren group* as part of the token, so a space is only a delimiter
> while no parens are open. (The group must close on the same line; an unbalanced `(` is
> an error, not a silent run-on.) The `RECORD(driver)` form gets the same freedom.

Binding is **substitution**: the argument's compiled program is spliced in place of
every read of the bound input. Because the programs are postfix, a variable node and a
well-formed program both push exactly one value, so the splice cannot disturb the
surrounding stack — an applied material is an *ordinary* material, with no environment
and no runtime indirection. Substitution is **simultaneous**, so `gold(u=v,v=u)` swaps
the two inputs rather than collapsing both onto one. A material nobody applies is
bit-identical to before, and identical applications are shared (one material, not one
per object). `ftrace -checkbind` pins all of this.

### 7.7 Per-property access — `MATERIAL.slot`

§7.6 applies a *whole* bundle at a geometry `material` field. You can also read **one
property** of an already-declared material and use it as a value anywhere that property's
type is accepted:

```
material "src"  { type diffuse  reflect pattern:grad  albedo_default 0.4 }

material "a" { type diffuse  reflect src.reflect          }   # every input at its default
material "b" { type diffuse  reflect src.reflect(u=v)     }   # ...rebound first
material "c" { type diffuse  reflect src.reflect(a=1)     }   # ...including `a`
material "d" { type glossy   roughness other.roughness    }   # a scalar property
```

The handle is the **slot keyword**. FTSL properties are written with the slot keyword and
never carry a quoted name (`reflect …`, `roughness …`), so the keyword is the only thing
that identifies a property — and it is what goes after the dot.

The argument list is the §7.6 argument list, verbatim: same named/positional rules, same
simultaneous substitution, same memoisation, and the same `a` fallback — with one thing
worth being explicit about. **An unbound `a` resolves against the SOURCE material's
`albedo_default`, not the consumer's.** The property carries the source's notion of albedo
with it, which is what makes `src.reflect` a *value* rather than a fragment that needs the
reader's context.

| kind | properties |
|---|---|
| spectral | `reflect`, `transmit`, `emit`, `ior`, `absorb`, `film_ior` |
| scalar | `roughness`, `film_thickness`, `groove_spacing`, `yield` |

Cross-slot reads are legal within a kind — `reflect src.transmit` is fine, since what has
to match is the property's *type*, not its name. Mixing kinds (`reflect src.roughness`) is
a load error naming both. One exception: `film_ior`, a scalar slot until 0.402.0, still
takes a scalar (a property or a record's scalar channel) as a constant index.

A property reference carries **both halves** of the slot it reads: the base spectrum *and*
its per-hit pattern. If the reading material also writes its own `<slot>_map`, the two are
**composed** (multiplied) rather than one silently overwriting the other — both spellings
mean "a multiplier on whatever the slot otherwise evaluates to", so their composition is
their product.

Three things are refused rather than quietly approximated, because each would otherwise
hand you a value the source material does not actually use:

* a **record-driven** slot (`reflect` / `roughness` under a `RECORD(driver)`) — the number
  in the field is a placeholder the per-hit record sampler overwrites;
* a **texture-bound** slot — a property reference carries a spectrum plus a pattern, and
  has nowhere to put an image binding;
* a **pattern-carrying** property read at a slot that cannot apply a per-hit multiplier
  (e.g. `ior src.reflect`, or a scalar slot with no `_map` sibling).

Records win a name clash: `R.chan` keeps meaning the §5 record reference even if a
material is also named `R`. `ftrace -checkprop` pins the whole surface — every assert
compares a reference against the hand-written twin, so nothing is anchored to a literal
that could drift with the defaults.

---

## 8. Geometry primitives

Positions are unit-scaled; direction/edge vectors (`u`, `v`, `normal`) are scaled as
directions. Every primitive needs a `material "name"` (declared earlier or later).

### 8.1 `sphere`
```
sphere { center 0 0 0  radius 1  material white }
```
Only translate + rotation + **uniform** scale is allowed on a sphere (a non-uniform
scale would need an ellipsoid — use an `isosurface { ellipsoid … }` or a mesh).

### 8.2 `quad`
```
quad { origin 0 0 0  u 1 0 0  v 0 0 1  material white }
```
A parallelogram from `origin` spanning edge vectors `u`, `v`. Emits two triangles with
UVs origin=(0,0), +u=(1,0), +v=(0,1).

### 8.3 `triangle`
```
triangle { v0 0 0 0  v1 1 0 0  v2 0 1 0  material white }
```

### 8.4 `mesh`
```
mesh "bunny" {
    file "meshes/bunny.obj"
    material white
    translate 0 0 0   rotate 0 45 0   scale 1        # scale: uniform value or `sx sy sz`
    uv use_mesh            # use OBJ vt coords; or planar|spherical|cylindrical|triplanar (§9)
    usemtl use_names       # switch material per OBJ usemtl group by name match
}
```

OBJ **vertex normals (`vn`) are read automatically** as smooth shading normals:
if the OBJ supplies `vn` (face tokens like `f v//vn` or `v/vt/vn`), the hit
barycentric-interpolates them for smooth shading (no per-facet look), transformed
by the mesh transform's inverse-transpose. A mesh with **no `vn` stays exactly
flat-shaded** (geometric normal), so it's a no-op for older assets. No FTSL key is
needed — it's driven entirely by the OBJ contents.

**glTF 2.0 / GLB.** `file` may point at a `.gltf` (JSON, embedded/external/base64
buffers) or a `.glb` (binary container); the loader dispatches on the extension.
It bakes the glTF node transform hierarchy (matrix or TRS) under the mesh block's
own `translate/rotate/scale`, reads `POSITION` / `NORMAL` / `TEXCOORD_0` +
indices, and imports `pbrMetallicRoughness` materials — `baseColorFactor` is
upsampled to a reflectance spectrum, a metal (metalness ≥ 0.5) → a glossy BSDF
tinted by the base color (by the base-color *texture*, texel by texel, when there
is one — since 0.367.2), else diffuse under glTF's 4 % specular lobe
(`-import-specular`), with the roughness map or `roughnessFactor` as the lobe
width and the normal map bending the shading normal. The command-line reference
(`REFERENCE.md`, the glTF import notes and `-import-metal` / `-import-specular`)
has the details. Add `import_materials no` to ignore glTF's materials and paint every
primitive with the block's FTSL `material` instead. The block `material` is always
the fallback for primitives that carry no material.

`import_metal mix|mean` (glTF/GLB only, since 0.382.0) chooses, for this mesh, how a
material whose **metalness map is part metal** is read. glTF defines metalness per texel,
and a material here is one BSDF. **`mean`** types the whole material by the map's mean,
which is right for the murky mid-grey maps AI generators emit. **`mix`** honours the map
texel by texel: the body becomes a metal lobe and a dielectric one, chosen by the map,
which is right for a clean mask (sequins, trim, inlay). Without the keyword the
`-import-metal` flag decides, and its default is `mean`; with it, the mesh's choice wins
over the flag. The loader prints, once per such map, which kind it looks like. Any other
value, or the keyword on a non-glTF mesh, is an error.

```
mesh "alice2" { file "meshes/alice2_doll.glb"  material alice_unpainted
    import_metal mix          # her dress's sequins are a clean metal mask: glint as metal
    translate 9.15 0.9 3.55  scale 0.46 }
```

`skip_material <substr>[,<substr>…]` **drops** every primitive whose glTF material
*name* contains one of the given substrings (case-insensitive). Asset-store models
routinely bundle a backdrop into the same file as the subject — a ground plane, a
studio sweep, a display pedestal — and there is no way to subtract geometry after
it is loaded, so the filter has to run at load time. The loader prints
`(skip_material dropped N prims)` so you can confirm it matched something.

To list several substrings, **comma-join them or repeat the statement** — the two
forms are unioned. A *space*-separated list does not work: the parser starts a new
statement at the second bareword, so `skip_material ground backdrop` would filter on
`ground` only and warn about an unknown key `backdrop`.

```
mesh "cam" {
    file "cameras/cinema_camera.glb"
    material fallback
    skip_material ground,backdrop   # this asset ships its own floor plane
    # equivalently:
    #   skip_material ground
    #   skip_material backdrop
}
```

Works in `mesh_asset` too. *Not supported* (see
known-issues): textures, KHR extensions (transmission/clearcoat/…), skinning,
morph targets, sparse accessors, animation, and non-triangle primitives (skipped).

**`shape_only yes` — load the mesh as a shape, not as geometry.** The triangles are
read and handed to whatever references the mesh **by name** — today that means a
`medium { bounds { object "<name>" } }` containment bake (§12.1) — and are then
**removed from the scene before the BVH is built**. Nothing renders, nothing is
intersected, and the triangles cost nothing at render time.

```
mesh "cloud" { file "cloud1.glb"  material fog_shape  shape_only yes }
medium { sigma_t 3.0 albedo 0.9 bounds { object "cloud" } }   # fog IS the cloud
```

This is what you want whenever the mesh's job is to *define* a volume: without it the
imported shell renders as a solid surface wrapped around the fog it was supposed to
shape, and drags its full triangle count through the BVH forever. There is no material
that means "not there" — a `filter` with `transmit 1` is invisible but still consumes a
bounce at every crossing — so this is a property of the mesh, applied once its shape has
been consumed. The loader says what it did:

```
[mesh] shape_only "cloud": geometry consumed as a shape and removed from the scene (not rendered)
[mesh] shape_only: 1852454 triangle(s) stripped, 4 remain
```

`shape_only` requires a `"name"` (nothing could reference it otherwise) and is refused
on an **emissive** material, where it would silently delete a light. `-check-watertight`
reports such a mesh as skipped, since its geometry is gone by the time the audit runs —
drop `shape_only` for one run to check it.

**`emit_orient auto|keep|flip` — which way an emissive mesh radiates** (0.338.0). Emission is
one-sided: a triangle radiates along its geometric normal turned to its vertex normals' side
(its winding's, where it has none; 0.399.9 -- before, the winding's alone, while a ray hitting it
saw the normals' side). An imported shell facing *inward* — `torus.obj` is the classic — would
therefore glow into its own hollow and look black from outside, so `auto` (the default) measures
the shell's signed volume about its centroid, each face taken on the side it emits, and, if it is
negative and large enough to be a real enclosed volume, reverses every winding and normal so the
emission points outward. It prints what it did:

```
[ftsl] mesh 'shade': emissive shell wound inward (signed volume -8 over 24 m^2) -- reversing it
       so the emission points OUTWARD. If this is an enclosure meant to glow inward (a furnace, a
       cove, a lampshade), add `emit_orient keep`.
```

That message exists because **an enclosure is geometrically indistinguishable from the torus
case** — both are closed shells whose faces point inward — and the difference is what the author
meant, which no test can recover. So:

| value | effect |
|---|---|
| `auto` (default) | the volume test above, and it says so |
| `keep` | never reorient: the authored side (the normals', else the winding's) **is** the emission side — what a furnace, a cove or a lampshade interior needs |
| `flip` | always reverse — an inward-wound **open** sheet, which the volume test cannot detect at all (V ≈ 0) |

```ftsl
mesh "furnace" { file "box.obj"  material glow  emit_orient keep }   # glows INWARD
```

A **planar** emissive mesh is never touched by `auto` (its signed volume is ~0), which is why
splitting an enclosure into one `mesh` block per flat face also works — `tools/furnace_rig.py`
does that — though `emit_orient keep` is now the direct way to say it.

#### 8.4.1 `deform` — moving a mesh's vertices by handles (since 0.413.0)

A `mesh` may carry `deform` blocks. Each moves the vertices the block loaded, in order, each one
working on the last one's output. A **handle** is a point `at` on the rest mesh moved `to` a
target. Both, and a handle's `radius` and an rbf's `eps`, are in the mesh's own coordinates: as
its file gives them, before its `translate` / `rotate` / `scale`, its groups and the scene's
`units` (since 0.417.0; before, they were in scene coordinates). So a deformation travels with
its mesh wherever it is placed, and a copy put elsewhere keeps its bend. A handle with no `to`
holds still.

```
mesh "bar" { file "meshes/bar.obj"  material rubber
    deform falloff { profile smooth                      # smooth (default) | linear | gaussian
        handle { at 1 0 0  to 1 0.4 0  radius 0.6 } }
    deform rbf { kernel biharmonic                       # | triharmonic | gaussian | multiquadric
        handle { at 0 0 0 }  handle { at 2 0 0  to 2.1 0.2 0 } }
    deform elastic { iterations 30
        handle { at 0 0 0  radius 0.12 }                 # the root, held
        handle { at 2 0 0  to 1.7 0.8 0  radius 0.12 } } # the tip, bent up
}
```

| deformer | what it does |
|---|---|
| `falloff` | each handle moves the vertices within its `radius` (required, above 0) by its own move, weighted by `profile` of the distance (1 at the handle, 0 at the rim, smooth there for `smooth` and `gaussian`); the handles' moves add |
| `rbf` | the smooth displacement field that takes every handle's point exactly to its target: a radial-basis interpolant (`kernel`; `eps` is the width of `gaussian` and `multiquadric`) plus an affine part over the space the handles span. So handles moved by one rotation, scale or shear move the mesh exactly so, on a flat sheet too |
| `elastic` | as-rigid-as-possible (Sorkine & Alexa 2007): each handle holds the vertices within its `radius` at its move, and the rest of the surface follows like rubber, every vertex's neighbourhood kept as close to a rotation of its rest shape as the handles allow. `iterations` (default 30) rounds of local rotations and a global solve |

The mesh's corners are welded by position first, so a seam with split normals or UVs moves as
one. Each corner's authored normal turns with its vertex's normal.

**Motion blur.** A handle whose target changes across the frame gives `to` in `motion { key { to
x y z } … }`, spread evenly over the scene's `motion_interval` (§2) with one key at the frame's
instant. Every keyed handle of a mesh needs the same number of keys; keys that all agree are a
handle holding still, so they make nothing move. Each deformer is then
evaluated at every key on the same rest mesh, so every vertex has a path of its own through the
shutter, and a camera with a shutter blurs the deformation exactly (§13.1). A deforming mesh in
a moving `group` (§13.1) rides the group's motion: at each time its deformed shape is carried by
the group's transform at that time. A glowing mesh lights the scene from its shape at each time:
a light path, a photon or a shadow ray aimed at it finds it where the keys have it then, and
its power grows and shrinks with its area (its radiance is the material's).

**Dynamic elastic.** `deform elastic { dynamic { … } … }` gives the surface inertia: it lags
behind its handles, overshoots and settles. That is a simulation stepped through time, so it is
baked once, in frame order, into a cache each frame then reads. Each frame is still renderable on
its own once the cache exists.

```
deform elastic {
    dynamic { cache "png/shot/jelly_%04d.ftec"  frame 12        # this scene is frame 12 of the shot
              mass 1  stiffness 20000  damping 0.9  fps 24  substeps 8  iterations 8 }
    handle { at 0 0 0  to 0 0.3 0  radius 0.12 } }
```

| key | default | meaning |
|---|---|---|
| `cache` | *(required)* | where the frames' records go, with one frame number in it (`%04d`) |
| `frame` | *(required)* | which frame of the shot this scene is |
| `mass` | 1 | per unit area |
| `stiffness` | 20000 | how firmly the surface keeps its shape. The wobble's frequency grows as √(stiffness / mass) and falls with the mesh's size: at the defaults a 2 m bar rings at about 2 Hz, and 2e5 makes it about 6 Hz |
| `damping` | 0.9 | the share of its velocity it loses per second (0–1): 0.9 settles in a second or two, lower rings on |
| `fps` | 24 | frames per second, so the simulation steps in seconds. A larger mesh of the same material wobbles more slowly, as a real one does |
| `substeps` | 8 | simulation steps per frame |
| `iterations` | 8 | as-rigid-as-possible rounds per step (the elastic's own `iterations` is refused beside `dynamic`) |

A dynamic elastic moves through its frame even when its handles hold still -- it rings on after
they stop -- so under a `motion_interval` it is given keys anyway, about one a substep, and blurs
and carries its motion into the guide pass (§13.1) without a keyed handle. It is simulated in the
mesh's own coordinates and units, like every deformer: its `stiffness` and `mass` are of the mesh
as its file gives it, and a group carrying it (moving or not) carries the wobble rigidly, without
shaking it.

`ftrace -bake-elastic <scene%04d.ftsl> <first> <last>` loads each frame's scene in order. At each
dynamic elastic it continues the simulation from the frame before's record, or from rest when
there is none, through the frame's motion keys, and writes the frame's record -- or keeps the one
there, when it was simulated from exactly this: the record before it, and this frame's mesh,
handles, targets, settings and keys. So a bake over the whole shot re-simulates from the first
frame that changed, and only from there. A bake resumed part-way writes byte for byte what one
bake writes. `ftrace -stop` reaches the frame being baked (its record is not written), and the
bake exits as a stopped render does (0, or `-stop-exit <code>`).

A frame with no record, or one baked for another mesh, handles, targets, settings or keys of its
own, refuses to load and says so. A render cannot see a change to an earlier frame's scene: bake
the shot again after one. A mesh takes one dynamic elastic, anywhere in its stack (since
0.440.0; before, it had to come first): the deformers before it give the rest it is simulated on
at each key, so it follows them with inertia -- a falloff that bends a tail over the shot, and a
dynamic elastic after it that makes the tail jiggle as it goes -- and those after it work on its
output. Its handles pick their vertices on the mesh as loaded, and hold them at their place on
that moving rest plus the handle's move: a handle with no `to` keeps its vertices where the
deformers before put them. A change to those deformers' motion makes the frame's record stale, as
a handle's target does. A frame's motion interval may span at most one frame (`-0.5 0.5`, say). loom's `DeformedMesh` /
`Elastic(dynamic=Dynamics(…))` writes all this, and its shot runner bakes the shot from its first
frame before it renders any (`-frames` or not).

### 8.5 `mesh_asset` + `mesh_instance` — instancing (two-level BVH)

A `mesh` bakes its triangles into the scene, so ten copies cost ten triangle
sets. **Instancing** loads the geometry once and places it many times through
per-placement affines — the copies share one set of triangles and one
bottom-level BVH (a two-level / TLAS-over-BLAS acceleration structure).

```
mesh_asset "ball" {           # load ONCE into local space (no world transform)
    file "meshes/sphere.obj"  # .obj / .gltf / .glb (same loaders as `mesh`)
    material ivory            # fallback material for primitives without one
    uv use_mesh               # optional: read OBJ vt
    usemtl use_names          # optional: per-usemtl-group material by name
    import_materials no       # optional (glTF): ignore glTF materials
    import_metal mix          # optional (glTF): read a metalness map per texel (see `mesh`)
    skip_material ground      # optional (glTF): drop prims by material name
}

mesh_instance {               # cheap placement of a named asset
    of "ball"                 # references the mesh_asset by name
    translate 0.5 0.3 0.5     # placement transform (like `mesh`); composes with
    rotate 0 45 0             #   an enclosing group{} and the scene unit scale
    scale 0.22                # uniform value or `sx sy sz`
    material gold             # optional: override the asset's materials for THIS
}                             #   placement (omit to keep the asset's own materials)
```

- The asset is stored in its **authored (local) space** — no transform is baked
  in, so one asset serves differently scaled/rotated placements.
- A `mesh_instance` may appear at top level or inside a `group{}` (its transform
  composes with the group's, exactly like `mesh`).
- True instancing on **both** backends — instances share the BLAS triangles, so N
  copies add only N affines to memory. All render modes (A/B/C/R/D/P and the photon
  modes) traverse the two-level BVH. The GPU has its own device twin of the same
  structure (`DBlas` / `DInstance`): the asset is uploaded **once** in local space,
  the TLAS gets one leaf per instance, and that leaf transforms the ray into
  BLAS-local space and walks the shared sub-BVH — so the memory win is a device win
  too. (This paragraph used to claim the GPU expanded instances to world-space
  triangles at upload; that was true of an earlier build and is no longer.)
- Because the instance transform is applied to the *ray* rather than baked into the
  geometry, per-hit quantities are mapped back out on the way home: normals through
  the inverse-transpose, the tangent frame through the linear part, and **`curv`
  through `1/|det|^(1/3)`** — mean curvature is 1/length, so `scale 0.5` doubles what
  a pattern sees (see §6.1).

### 8.6 `curve` — hair, fur, grass, wire, thread

A **strand**: control points plus a radius, flattened at load time into a chain of
**round cones** (each the convex hull of a sphere at either end). Adjacent cones share
their end sphere, so the chain is watertight and smooth at the joints with no mitre
logic — a strand is one closed surface however sharply it bends.

```
curve "guide_hair" {
    material gold
    basis      catmull_rom      # linear | catmull_rom | bezier | bspline
    radius     0.016            # ROOT radius, default 0.001 (1 mm)
    radius_tip 0.002            # TIP radius, default = radius (untapered tube)
    segments   12               # round cones per span, default 4, capped 256
    point 0.30 0.02 0.55        # repeated, at least 2, in root -> tip order
    point 0.36 0.24 0.48
    point 0.27 0.46 0.60  r=0.028
    point 0.35 0.68 0.50
    point 0.29 0.88 0.56
}
```

| key | meaning |
|---|---|
| `material <m>` | required, like every primitive |
| `basis <b>` | `linear`, `catmull_rom` (default; `catmull-rom`/`catmullrom` also accepted), `bezier`, `bspline` (`b-spline` too) |
| `radius <r>` | root radius. Default `0.001` |
| `radius_tip <r>` | tip radius. Default = `radius` |
| `segments <n>` | round cones per span. Default `4`, clamped to `[1, 256]`; `linear` forces `1` because the polyline is already exact |
| `point x y z [r=<r>]` | **repeated**, at least 2. `r=` pins the radius at that control point, overriding the taper |

> The per-point radius **must be `key=val`**: `point 0 0.1 0 r=0.002`. Written as a
> bareword (`point 0 0.1 0 r 0.002`) the value continuation would stop at `r` and start
> a new statement — the same rule as `uv planar axis=x` (§1.1).

**Control-point counts per basis.** `linear` and `catmull_rom` take any `n ≥ 2` and give
`n−1` spans; `bezier` is a cubic chain `P0 C C P1 C C P2 …` so it needs `3k+1` points
(4, 7, 10, …) and gives `(n−1)/3` spans; `bspline` needs `n ≥ 4` and gives `n−3` spans.
A count the basis can't accept is a load error naming the requirement.

**Interpolating vs approximating.** `linear` and `catmull_rom` pass exactly through
every point you author — use them for a hand-placed guide hair. `bspline` is
approximating and C2: smoother than its control polygon, and it does *not* touch the
points — the right basis for a groom solver's output. `bezier`'s spans meet at every
third point.

**Radius interpolation** is always **linear** between a span's two endpoint control
points, never through the basis — a Catmull-Rom radius can overshoot, and a negative
radius is not a taper, it is a bug.

**Under a `group`.** A `curve` may appear at top level or inside a `group{}`. Every
basis is affine-invariant, so the loader transforms the *control points* and flattens
afterwards, which is exactly equal to the other order. The radius picks up the group's
uniform scale; a **non-uniform** scale prints a `[ftsl] warning:` and uses the
volume-preserving geometric mean of the three axis scales, because a round fiber cannot
become elliptical.

**`opacity <value>` — true transparency (0.356.0).** Coverage: the fraction of a ray the fiber
actually intercepts. Below 1, a ray passes STRAIGHT THROUGH with probability `1 - opacity`,
unattenuated. Takes a number or `pattern:<name>` -- not a colour: the fraction of rays a fiber
intercepts is geometry, the same at every wavelength, so tint a fiber with `reflect` (a colour
here is refused). Default 1 is the solid fiber every scene before this had, bit-for-bit.

**Absorption cannot do this, and that is why the slot exists.** A fiber's BCSDF has no
pass-through lobe -- every ray it intercepts is scattered into R/TT/TRT -- so a background is only
ever seen through the blur of the TT lobe however low `hair_sigma_a` goes. Measured by correlating
a through-fur render against a no-fur render of the same backdrop: solid hair r = +0.565, and
low-absorption "glassy" hair only r = +0.655. Index-matching does not rescue it either; `eta 1.0`
is degenerate and scores r = +0.239, the worst of the three. With `opacity`, r rises monotonically
-- 0.565 -> 0.613 -> 0.698 at opacity 1.0 / 0.5 / 0.15 (CPU; the GPU agrees, 0.609 / 0.652 /
0.748).

It is a **coverage mixture**, so it is unbiased by construction rather than an approximation: with
probability `1 - opacity` the ray continues straight at weight 1, otherwise the fiber scatters
exactly as it always did. The scatter branch is untouched.

**Cost.** Not used: one comparison per fiber scatter, short-circuited before any random draw. Used:
measured at **within the noise floor** (+1.5 % and +0.6 % at opacity 0.5 and 0.15 against an
opaque baseline, on a test whose repetitions scatter by more than that). In principle the cost
grows with transparency, because a ray crosses more fibers before terminating; in practice it did
not register here.

**Shadows agree (0.357.0).** Transparent hair casts a correspondingly lighter shadow, on both
backends. Measured on a fur ball over a white floor, mean luminance in its shadow:

| `opacity` | CPU | GPU |
|---|---|---|
| 1.0 (and no key at all) | 2.158 | 2.103 |
| 0.5 | 2.686 | 2.459 |
| 0.15 | 3.281 | 2.905 |

This needed far less surgery than the 48 boolean `occluded()` call sites suggested, because every
NEE visibility test funnels through one lambda inside `emitterGeom` -- which is also where the
geometric weight is computed, so folding the transmittance into that weight reaches the scalar,
hero, spectral-glossy and fiber connections at once. `occluded()` itself is untouched: its other
callers (camera visibility, caustic aiming, the dual-grid walk) want a hard yes/no, and a fiber
that stopped blocking those would be a new bug rather than a fix.

The transmittances MULTIPLY along the ray rather than being sampled stochastically -- a random
accept/reject per fiber would be equally unbiased but would put noise into every hair shadow,
which is where noise shows most.

**Coverage reaches the whole light transport (0.359.0).** 0.356.0 added the pass-through to
SAMPLING only, so for two versions everything that EVALUATED the fiber still treated it as
solid. Three paths had to learn about it, each found by the same null -- at `opacity 0` fur must
be invisible, so it must reproduce a render with no fur at all:

* `f()` and `pdf()` (0.358.0), which NEE and MIS go through. A see-through fiber was scattering
  a full light connection out of nothing: +19 % on the coat and +25 % in its shadow.
* Environment NEE, which still hard-blocked on the first fiber -- `emitterGeom` had been taught
  transmittance in 0.357.0 but `envGeom` had not, so a sun-lit scene was right and a sky-lit one
  was not.
* `-dual-scatter`, which ended the path at any fiber vertex before the pass-through could
  happen, so transparent fur absorbed everything behind it (the null read 0.59). It now ends the
  path only when the fiber actually intercepted, and its coat model treats a crossing as an
  interception with probability `opacity` -- exact Poisson thinning under `-dual-grid`.

**Two more at the pass-through itself (0.360.0), both found by counting rather than guessing.**
A coverage pass-through is a NULL interaction -- the ray was never intercepted -- and the tracer
was treating it as an ordinary bounce in two ways:

* It **overwrote the MIS state**. The continuation is a delta (exactly `-wo`), which NEE cannot
  sample and whose `f` is 0, so reporting a finite pdf made the sky seen straight THROUGH a
  transparent fiber balance-heuristic weighted against a strategy that pays nothing back. A null
  interaction has to be *transparent* to MIS: it inherits the last real vertex's bookkeeping.
  Assigning the nominally-correct delta values instead of inheriting overshoots by +0.5 %,
  because an earlier vertex may already have claimed that direction's NEE share.
* It **spent a path-length bounce**, so invisible fur truncated paths: the null read 0.73 at
  `-max-bounce 2` against 0.98 at 64. GRIN marching in the same loop already follows the rule.

A third followed on the device (0.360.1): 0.359.0 taught the HOST's env NEE that hair attenuates
a sky shadow ray rather than blocking it, and never wrote the device half, so `bkEnvGeom` still
stopped at the first fiber. Invisible under a sun, total in a furnace.

The `opacity 0` null -- fur that must be invisible -- now reads **0.9981 on CPU** (from 0.9833)
and **0.9978 on GPU** (from 0.9759), is flat across bounce budgets on both (0.9984 / 0.9983 at
`-max-bounce 2`, from 0.7255), and the two backends agree to **0.9995** at `opacity 0.15`. The
first and third defects only bite under an ENV light, which is why the same fur nulled at 0.998
under a sun and 0.983 in a furnace for two versions. See HAIRTRANS-NULL in `known-issues.md` for
the ~0.2 % that remains on both backends.

**And the exit step itself, after all (0.360.2).** A ray leaving a fiber on its far side resumed
`2.5r` along to clear the strand's own body, which also skips any NON-fiber surface in the gap --
the skin the coat grows from. Through a dense coat the skips compound and rays tunnel out. The
distance is now a CURVE-ONLY tmin (`Ray::curveTmin`): same fibers skipped, nothing else hidden.
At 50000 strands the `opacity 0` null goes **1.0663 -> 1.0010** at r = 2e-4; opaque hair moves
+0.021 %, inside run-to-run noise.

**The device needed one more (0.360.3).** `RAY_EPS` is `1e-4f` in the FP32 GPU build against the
host's `1e-6`, so leaving a fiber by that step skipped a hundred times more ray -- about 5e-3 of
unsampled path through a dense coat, enough to tunnel through the skin under the fur. The device
now leaves by the ULP-scaled offset and drops `tmin` for that hop, safe because the strand is
excluded by `curveTmin` rather than by distance. GPU null 1.0663 -> **1.0010**, matching the CPU.

**And in the bidirectional integrators (0.361.0 / 0.362.0).** Modes D and U (and W) had never
received any of this: a pass-through was not a delta vertex, the spectral bundle collapsed at
every strand, and VCM merged photons stored on strands into the skin beneath them -- which
over-lit OPAQUE hair by 2.79x against mode R, now 1.029x. One thing deliberately does NOT
change there: connections still hard-block on fibers, because in a bidirectional integrator a
pass-through is a delta vertex of the sampled path and a connection through the same fiber
would double-count it (letting them through measured D 0.9450 -> 1.4123). The invisibility
null now readsW 1.0000, D 0.9583, U 1.2526. See HAIR-MODES in `known-issues.md`.

*An honest note on 0.359.0:* that version named the exit offset as the mechanism, was corrected
in 0.360.0 for naming it as the ONLY one, and it turns out to have been a real cause after all --
just the smallest of four, and invisible until the larger three were gone.

*A correction to what this section used to say:* it reported the two backends disagreeing on
shadow lightening, 1.52x on CPU against 1.38x on GPU, and blamed the GPU running `Real` as
float. That was wrong. BOTH backends were wrong, the CPU by more, and comparing them to each
other could never have revealed it -- only comparing each against a case with a known answer
did. They now agree to 0.03 % in a furnace.

**`specular <value>` — a coloured cuticle (0.355.0).** Tints the fiber's R lobe, i.e. the light
reflected off the outside of the cuticle, and *only* that lobe. Default 1 is the plain dielectric
Fresnel every scene before this got. Takes a scalar, an `rgb`, a spectrum, or `pattern:<name>` to
vary it over the fiber, and is clamped to [0,1] so it can only absorb.

It exists because **absorption cannot colour a specular**. `reflect` is inverted into the fiber's
interior absorption (`sigma_a`), so it tints light that went *through* the hair; the cuticle's
surface reflection stays near-neutral whatever you do to it. A silver, gold or otherwise metallic
fiber needs the reflection itself tinted, which is what this is.

Deliberately **not** tinted: the transmitted lobes keep the untinted `(1-f)` that physically enters
the fiber, the internal Fresnel events stay untinted because they are not the outer surface, and
the medulla-scattered lobes are untouched because they describe light that already got inside. What
the tint removes is absorbed by the cuticle and simply gone, so the fiber stays energy-conserving
and `ftrace -checkhair`'s white-furnace identity still closes at 2e-12.

Measured on a dark fiber where R dominates, `specular 0` -> `specular 1` moves the highlight
+12.8 % (CPU) / +10.1 % (GPU), the two backends agreeing to 1.38 %.

**What you did NOT need this for**, checked before it was built: `reflect 0.97` already gives
unpigmented white/grey hair (measured mean RGB 79/77/73 against brown's 86/79/64); `hair_sigma_a 0`
with a tight `beta_n` gives near-clear hair; and `eta` has always been authorable, so the cuticle
could already be made more or less reflective. Only the *colour* of the sheen was missing.

| `spline <s>` | `uniform` (default) \| `centripetal` \| `chordal` \| a raw alpha — the Catmull-Rom knot rule, the same key `camera_curve` takes. `uniform` is bit-identical to before; `centripetal` stops the overshoot uneven control points produce (0.326.0) |

#### Curves of curves — the recursive form (0.326.0)

**One rule, applied at any depth: a `curve` is a sequence of children, and a child is either a
`point` or a `curve`.** Children that are points make a strand — everything above. Children
that are curves make a **curve of curves**:

```
curve "g_temple_l" { point -0.11 0.86 0.12   point -0.14 0.72 0.10   point -0.13 0.52 0.14 }

curve "fringe" {                      # a curve OF curves: 9 strands swept between three guides
    material hair   spline centripetal   count 9
    curve "g_temple_l"                # a child by NAME (defined above), or inline:
    curve { point 0 0.88 0.15   point 0.03 0.78 0.19   point 0.07 0.60 0.20 }
    curve "g_temple_r"
}

curve "hair" {                        # a curve of curves of curves: 5 rows, crown -> nape
    material hair   count 5
    curve "fringe"   curve "row_2"   curve "row_3"   curve "nape"
}
```

- The node's **path** is the Catmull-Rom through its children's **roots** (first points),
  evaluated by the same `catmullRomAt` as a `camera_curve`, with the same `spline` knot rule
  and the same `closed`.
- Its **shape** at a parameter is the point-wise Catmull-Rom blend of the children's control
  points on **root-relative offsets** — a spline *in the space of curves*. Radii interpolate
  **linearly** between the two bracketing children (the rule for radii everywhere: a spline
  radius can overshoot, and a negative radius is a bug, not a taper).
- **`count N`**, or **`density <ρ>`** / **`density_at <t> <ρ>`**, place N instances along the
  path by **arc length** — exactly `camera_curve`'s `frames` / `density` rule (`density` is
  instances per unit length; `density_at` keyframes it over the normalised arc-length position).
  An open path spans both ends; `closed` spaces `i/N` so the last instance is not the first.
- **No `count` and no density: the instances *are* the children, bit-for-bit.** A node is then
  just a group — which is what keeps two levels as simple as one.
- **A level is not an incremental refinement of the level below it — a placing level REPLACES it.**
  This is the one thing about the recursive form that does not work the way the word "level"
  suggests, so it is worth stating flatly. A node with no `count` / density is a pass-through
  group and adds nothing but organisation. The moment it *places*, its `C` children stop being
  output at all and become the **control cage**: the path is the spline through their roots, and
  the output is `count` positions sampled along that path (times `M`, the strands each child
  makes). Wrap twenty hand-drawn strands in a node with `count 9` and the render has **nine**
  strands, blended from your twenty — the twenty are keys now, not hair.

  So the authoring depth is a decision to make **before** drawing, not one to add afterwards: the
  same `curve` block means "a strand" or "a guide" depending only on how many placing nodes end
  up above it, and adding one retroactively reinterprets everything below. The groom tool's
  **G**-to-group makes a node with *no* `count`, so grouping alone is always safe; typing a
  `count` into it is the step that consumes the children, and the tool says so at that moment.
- A level-*k* node blends level-(*k*−1) *objects*: when it **places** (`count` / a density),
  every child must produce the **same number of strands** (an error names the mismatch), and
  siblings with different point counts are **resampled by arc length** to the largest count
  first (ends exact). A level-3 node with `count 5` over children with `count 9` emits 45
  strands. A node with **no** `count` / density is a plain group and accepts any children —
  four rings of 10, 14, 18 and 21 guides is a fine group and a wrong blend.
- Children **inherit** `radius` / `radius_tip` / `basis` / `segments` / `spline` from their
  parent unless they set their own; `basis`, `segments` and `spline` used for tessellation are
  the **outermost** node's (a strand is flattened once, at the top).
- A node may hold points **or** curves, not both — refused with a message.
- `closed` is a bareword flag and must stand alone on its line: `closed  count 4` on one line
  would make `count` its *value* (§1.1) and lose the count, so the curve parser **refuses**
  `closed <anything but on/off>` naming the line.
- A **named curve without a `material` is a definition**: registered for later `curve "name"`
  children and for `fur … guides` (§8.7), not rendered (the load log says so). An *unnamed*
  curve still needs a material.
- **Transforms apply once, at the node that renders or registers.** A node flattens in the frame
  its points were authored in; a `curve "name"` reference brings the referenced curve *as
  authored*; and the enclosing `group`'s transform is applied exactly once at the end. So a
  top-level definition instanced inside a `group` moves with the group, and a definition made
  *inside* that group is not moved twice when the group also references it — a chain of
  references (guide → ring → hair) inside one placed group lands where the group says, not
  three transforms away (which is what 0.326.0–0.328.1 did; fixed 0.328.2, `tools/curve_rig.py`
  checks both cases). The corollary: a reference is a *shape*, so referencing a definition made
  inside a placed group from *outside* it gives the shape unplaced — place it where you reference
  it. `fur … guides` always sees the world-space strands.

**Reading the emitted strands back:** `ftrace -in scene.ftsl -dumpcurves out.txt` writes every
strand's polyline (`x y z r` per point) after the load and exits — the debugging tool for a
groom, and with `basis linear  segments 1` it is *exact*, which is what `tools/curve_rig.py`
uses to prove the rule: the middle of `count 3` over two straight guides is their average point
for point; a `count`-less node emits its children bit-for-bit and renders byte-identical to
writing them out; a level-3 node's first instances equal its first child's; a name reference
equals inline; `closed` lands instance 2 of 4 on child 1; `spline uniform` is byte-identical to
no `spline` and `centripetal` differs.

Worked example: `scenes/curve_basics.ftsl` (all four bases, a taper, an `r=` bulge, a
`u`-banded pattern, and a strand inside a transformed group). See REFERENCE.md →
**Curves and fibers** for how it is traced and for the v1 limits (both CPU and CUDA
trace strands as of 0.151.0; `-raster` previews them too — what is missing is an
aggregate LOD for sub-pixel fibers).

---

### 8.7 `fur` — scatter strands over a surface

`curve` is **one** strand, written out by hand. A coat is 10⁴–10⁶ strands, which nobody
authors as text — so `fur { }` generates them. It samples roots **area-uniformly** over a
named surface and grows each one with a closed-form shape (lift, comb, gravity droop,
curl, clump).

What it emits is **not a new kind of geometry**: it is exactly the same strand records a
hand-written `curve` produces, so the BVH, the CPU tracer, the CUDA megakernel and the
raster preview all already know how to draw it, and everything in §8.6 (bases, taper,
watertight joints, `u` along the strand) applies unchanged.

```
sphere "ball" { center 0.22 0.20 0.55  radius 0.13  material skin }

fur "ball_coat" {
    on "ball"                   # required — a named sphere, mesh, quad or triangle
    material brown
    count 60000
    length 0.055   length_jitter 0.35
    radius 0.0006               # radius_tip defaults to 0.25*radius — fur tapers
    droop 0.55                  # sag under `gravity`
    jitter 0.25
    seed 1
}
```

| key | meaning |
|---|---|
| `on "<object>"` | **required**. The named `sphere`, `mesh`, `quad` or `triangle` to grow on |
| `material <m>` | required |
| `count <n>` | exact strand count |
| `density <n>` | strands per **authored** unit² — used when `count` is absent. Survives rescaling the model, which `count` does not |
| `seed <n>` | which realisation of the groom. Default `0` |
| `points <n>` | control points per strand. Default `5`, minimum 2 |
| `segments <n>` | round cones per span. Default `2`, clamped `[1, 256]`; `linear` forces 1 |
| `basis <b>` | as §8.6. Default `catmull_rom` |
| `spline <s>` | as §8.6: `uniform` (default) \| `centripetal` \| `chordal` \| alpha — the strands' Catmull-Rom knot rule (0.326.0) |
| `length <l>` | root→tip length. Default `0.05` |
| `length_jitter <0..1>` | ± fraction of `length`, uniform. Default `0.2` |
| `radius <r>` | root radius. Default `0.0008` |
| `radius_tip <r>` | tip radius. Default **`0.25 * radius`** — unlike `curve`, which defaults to no taper, because an untapered fiber reads as wire rather than hair |
| `lift <0..1>` | `1` grows straight along the normal, `0` lies flat along the surface. Default `1` |
| `jitter <0..1>` | random tilt of the growth direction. Default `0.15` |
| `root_offset <l>` | push the root along the normal, to bed the strand into the skin. Default `0` |
| `direction <x y z>` | world combing direction (zero = no comb) |
| `comb <0..1>` | tip displacement along `direction`, as a fraction of `length`. Default `0.35` |
| `gravity <x y z>` | world "down". Default `0 -1 0` |
| `droop <0..1>` | tip sag along `gravity`, as a fraction of `length`. Default `0.25` |
| `curl <0..1>` | helix radius, as a fraction of `length`. Default `0` (off) |
| `curl_freq <n>` | turns over the strand's length. Default `3` |
| `clump <0..1>` | blend toward the nearest tuft guide. Default `0` (off) |
| `clump_size <l>` | tuft **radius** — one guide per `π·clump_size²` of surface. Default `0.02` |
| `guides "<curve>" …` | **shape the coat from authored curves** (0.327.0): the named curves' strands (a `curve`, or a curve of curves — §8.6) become guides, and each hair is the blend of the `guide_blend` nearest guides' root-relative offsets. See *Guided grooms* below |
| `guide_blend <k>` | how many nearest guides blend into one hair, inverse-square-distance weighted. Default `3`; `1` = nearest guide only |
| `guide_falloff <l>` | optional Gaussian taper on those weights (metres): a guide's pull falls to 1/e² at this distance. Default `0` = pure inverse-square |
| `bald "<sphere>" [margin]` | a **named sphere already in the scene** that no strand may enter, optionally grown by `margin`. Repeatable |
| `bald <x> <y> <z> <r>` | the same as an explicit centre + radius, for a zone that isn't an authored sphere |

**Guided grooms (`guides`).** The closed-form shape above has one comb direction for the whole
coat, which cannot say "forward at the fringe, down at the sides, back over the crown". With
`guides`, each hair's shape is instead taken from **authored curves**: name any curves (a hand-
written strand, or a curve of curves that sweeps a handful of guides along the hairline — §8.6),
and every root finds its `guide_blend` nearest guide roots, weights them by inverse-square
distance (optionally Gaussian-tapered by `guide_falloff`), and lays the blended **root-relative**
offsets down from its own root. Guides are resampled to `points` control points at load, so the
blend is point-for-point. **Roots stay area-uniform on the surface** — guides say which way a
hair goes, never where it starts — so a dozen curves shape a coat of hundreds of thousands.

```
curve "hair" { count 5  curve "fringe"  curve "row_2"  curve "row_3"  curve "nape" }   # a definition
fur "alice_hair" { on "alice_scalp"  material hair  density 250000  points 6
                   guides "hair"  guide_blend 3  length_jitter 0.25  jitter 0.08  clump 0.3 }
```

What still applies on top of a guided shape: `length_jitter` (scales the whole strand), `jitter`
(a tip displacement, quadratic in `t`), `curl`, `clump`, `bald`, `root_offset`, `radius` and the
taper, `spline`. What is **ignored, with a load-log line saying so**: `length`, `lift`,
`direction`/`comb`, `droop` — the guides *are* the shape. The "never grow into the surface" lift
is skipped too: a guide authored to hug the skin is the author's intent. `seed` means the same
hair with or without guides (the random draws are taken in the same order).

Proved by `tools/guide_rig.py`, which roots hairs deterministically on a 2-µm quad and reads
them back with `-dumpcurves`: a hair rooted at a guide's own root with `guide_blend 1` **is** that
guide point for point; a root midway between two parallel guides with `guide_blend 2` is their
average; `guide_blend 1` at a root nearer guide B reproduces B; the same block without `guides`
still builds its closed-form hair.

**`bald` is how features stay bare.** A coat is grown per body *part*, but the things that
must not be furred — an eye, a nose leather, a scar — are separate little spheres sitting
*on* that part, and the part's groom does not know they are there. It roots area-uniformly
over the whole target, including the ring of skin the eye overlaps, and every strand rooted
around that ring then grows straight across the eyeball. Making the eye stand *proud* of
the coat does not help: that only stops it being buried. `bald` culls the hairs instead:

```
sphere "eye_l" { center 0.4731 0.2026 0.8037  radius 0.014  material eye }

fur "coat_head" {
    on "head"   material coat   density 450000
    length 0.014
    bald "eye_l" 0.001   bald "eye_r" 0.001    # 1 mm margin stops hairs grazing the rim
}
```

Naming the sphere (rather than repeating its coordinates) is the point: the bare patch
stays welded to the feature instead of becoming a second copy that rots when the face
moves. Three properties worth knowing:

- **The whole strand is tested, not just its root** — and span-wise, not point-wise, so a
  zone smaller than the gap between two control points can't be skewered. A hair rooted
  outside the zone that arcs through it under `droop`/`comb`/`clump` is exactly the hair
  that shows on an eyeball, so culling only by root would defeat the parameter.
- **It is tested after clumping**, because clumping is what drags a tip sideways into a
  zone its own root pointed clear of.
- **It cannot bias the coat.** Roots are still drawn area-uniformly and every survivor is
  untouched, so the fur outside a zone is bit-for-bit what it was without one — the count
  simply drops. The load line reports how many went, so a zone that ate the whole groom is
  visible rather than inferred.

**Roots are area-uniform, always.** Over a mesh the generator samples a triangle
proportional to its area and then warps the barycentrics, so a low-poly belly and a dense
face grow the same hairs per square centimetre — the model's tessellation never leaks into
the look, and `density` means what it says. A `sphere` target is **not** tessellated: roots
land on the analytic surface with the analytic normal, so a furred ball has no faceting in
its coat.

**Every bend is quadratic in `t`, growth is linear.** That is what makes a strand leave the
skin cleanly along its growth direction while the tip carries the full droop/comb/curl
displacement — a strand that bends at its root reads as broken. It also makes every strand
independent of every other, hence deterministic and parallel: the groom is a pure function
of `(surface, parameters, seed)`, so the same seed always rebuilds the same coat.

**Clumping changes shape, never density.** Each strand blends toward its **nearest** clump
guide with weight `clump · t`, so roots stay exactly where the area-uniform sampler put
them while tips converge into tufts. Guides are found by a real spatial lookup rather than
by hashing the root cell — hashing gives cube-shaped tufts on a grid, nearest-guide gives
Voronoi tufts, which is what hair does.

**Growth never points into the surface.** A direction below the tangent plane is lifted
back to a shallow grazing angle rather than being rejected, because rejection would
silently bias the root distribution.

**Ordering doesn't matter.** A `fur` block is resolved in a **deferred pass**, so it may
sit anywhere in the file and name a surface authored later. The pass runs *before*
`shape_only` meshes are stripped, so a groom can grow on an invisible scalp that then
vanishes. An instanced `mesh_instance` cannot be a target — its triangles live in a BLAS,
not in world space — and that is a load error, not a silent empty coat.

Each block reports what it made:

```
[fur] "lawn_grass" on "lawn": 1622 strands, 3244 segments (mesh 0.1352 m^2)
[fur] "coat_head" on "head": 21126 strands, 126756 segments (sphere 0.04831 m^2), 611 culled by 2 bald zones
```

Worked examples: `scenes/fur_basics.ftsl` (a furred ball, a clumped one, a curled one,
and a `density`-driven grass patch — the parameters one at a time) and
`scenes/fur_creature.ftsl` (an animal built from overlapping spheres wearing ~300 000
strands from a dozen `fur` blocks, all at one shared `density`). Guarded by
`ftrace -checkfur`.

---

### 8.8 `settle` — relax the groom so strands stop passing through each other

A top-level `settle { }` block runs a **load-time relaxation over every flattened strand** — every
`curve`, every curve of curves, every `fur` hair, in one pass, because by the time it runs they are
all the same pool of segments. There is at most one per scene (the last wins).

```
settle {
    iterations 60          # projection sweeps (default 60)
    stiffness  0.05        # hold to the AUTHORED shape, at the root (default 0.05)
    stiffness_tip 0.01     # ... and at the tip (default: stiffness / 4)
    droop      0.5         # gravity injected per sweep (default 0.5; 0 = no gravity)
    separation 1.8         # target (r_i + r_j) x this apart (default 1.8; 0 = off)
    refresh    10          # rebuild the contact list every N sweeps (default 10; 0 = once)
    max_step   1.0         # per-sweep separation cap, in fiber radii (default 1)
    collide    "head"      # optional: a named mesh group to stay outside of, repeatable
    margin     0.0002      # extra clearance held against colliders (authored units)
    volume     0           # collective density push (default 0 = off; see known-issues)
    packing    0.30        # ... the volume fraction above which it expands
    cell       0           # ... its grid cell in metres (0 = 8 x mean fiber radius)
    cache      off         # or a path; default is <this file>.settlecache
    shape      global      # global (default) | local | rigid -- see the note below
}
```

**Why this is not a `curve` key and not a groom-tool operation.** The file carries curve
*definitions*, and a settled groom is not expressible as one: `count N` spaces its instances by
**arc length** along the path through its children's roots, and no arc-length rule can say "except
where another strand already is". Settled positions therefore do not exist until the definitions
have been flattened, which happens at load. Baking them back as explicit `point`s would work and
would also destroy the procedural groom and add 1.2 M points to the file.

**What it is for, with the measurement that motivated it.** 72.67 % of Alice's 1.2 M hair segments
lie inside another strand — against 0.97 % for `fur` scattered at the *same* 20 000 strands, so the
cause is the blend, not density (`tools/hair_penetration.py`, and **HAIR-PENETRATION** in
`known-issues.md`). The median overlap is only 66 µm, i.e. 4.7 % of one segment, so this is a local
de-overlap rather than a simulation: each sweep injects a small gravity displacement and then
projects inextensibility, the **stiffness** pull back toward the authored position, strand-strand
separation, and any colliders, with the follicles pinned. The fixed point is where gravity balances
stiffness and contact.

- **`stiffness` is the knob that protects your groom.** It is the pull back toward the shape you
  authored, strongest at the root. Raise it and the sculpt is preserved but less of the overlap is
  removed; lower it and the hair relaxes further and drapes more. The equilibrium is
  `sep/(sep + stiffness)` of each overlap, which is why the root is stiffer than the tip by default.
- **Determinism is guaranteed, not incidental.** The separation pass is one-sided — a segment reads
  every neighbour and writes only itself — so there are no atomics and no thread-count dependence.
  The CPU and CUDA backends must trace identical geometry, and a flyby re-loads the scene once per
  frame; `tools/settle_rig.py` checks byte-identity of two runs as a standing test.
- **`settle { iterations 0 }` is byte-identical to no block at all**, which is the control the rig
  uses to tell the solver's effect from the scene merely reloading.
- **Gravity is optional, and turning it off is usually the better choice.** `droop 0` disables it
  entirely while separation still runs. Measured on Alice: with gravity the settle leaves 55.33 % of
  segments overlapping for a mean displacement of 1.582 mm; **without it, 55.74 % for 0.426 mm** —
  statistically the same de-overlap for **3.7x less disturbance** to the shape you authored. If the
  curves *are* the intended look rather than a rest pose to be draped, author with `droop 0`.
  Note that `droop` is not a gravitational constant and is not in m/s^2: this is a velocity-free
  quasi-static relaxation with no mass and no time step, so `droop` is a displacement injected per
  sweep, scaled by the groom's diagonal to stay resolution- and scale-independent.
- **It is cached, and has to be.** The settle costs ~2 minutes on Alice's 1.2 M segments, a
  `camera_curve` flyby re-loads the scene once per frame, and the CPU and CUDA backends each load it
  too — so without a cache the same deterministic answer would be recomputed hundreds of times. The
  settled positions are written to `<file>.settlecache` beside the file the `settle` block was
  written in (so a groom in its own `include` caches next to itself), keyed on a hash of **every
  solver parameter and the authored geometry**: change a parameter, edit a strand or change the
  strand count and it re-solves. `cache off` disables it, `cache "<path>"` redirects it. The file is
  written to a temporary name and renamed, because the key hashes the *inputs* and so could not
  detect a payload truncated by an interrupted write. Verified: a hit is byte-identical to the solve
  it replaces, and both a parameter change and a geometry change miss. The key covers parameters and
  geometry but **not the solver's own code**, so a sidecar written by an older `ftrace` is rejected
  by a version stamp in its header, bumped whenever the solver's behaviour changes — without it, an
  algorithm change would silently serve the previous implementation's result, which nearly happened
  when the rigid fit's polar decomposition was replaced.
- `ftrace -stop` is honoured mid-settle (it aborts the load rather than leaving half a groom).

**Status, measured, so this is not oversold (`tools/settle_rig.py` on Alice, shipped defaults).**
The pass *reduces* interpenetration substantially but does not eliminate it: the share of segments
with *any* overlap goes **72.67 % -> 55.33 %**, median overlap depth 66.4 -> 51.8 µm, and median
clearance -0.053 -> -0.010 mm, for a mean displacement of 1.58 mm against a 1.47 mm segment. The
rig's headline check is written to demand better than that and is **left failing**.

**`stiffness` is the whole trade, and the defaults sit at the measured knee** (baseline 72.67 %):

| `stiffness` | overlapping | depth | groom moved, mean / max |
|---|---|---|---|
| 0.40 | 63.12 % | 57.1 µm | 0.250 / 1.361 mm |
| 0.20 | 60.04 % | 55.4 µm | 0.518 / 2.774 mm |
| **0.05** (default) | **55.11 %** | 51.6 µm | 1.629 / 6.316 mm |
| 0.00 | 52.24 % | 50.9 µm | 3.463 / 9.048 mm |

Raise it to protect a sculpted silhouette and accept more overlap; lower it to relax further. 0.00
scores best and is *not* the default because its displacement (over two segment lengths) is a
visibly different groom. Two more things the sweeps settled: **`iterations` is not the limiter** —
150 sweeps gains 0.2 points over 60, so the solver converges and what remains is a constraint
conflict, not a budget; and **`separation` slack past ~1.8 is a false economy** — 2.5 reaches
58.62 % but drives the *depth* statistic from 55.4 to 63.5 µm, because a larger target puts more
pairs in violation and spreads the effort thinner. See **HAIR-PENETRATION** in `known-issues.md`
for the four hypotheses this cost, three of which were wrong.

## 9. UV wraps on native primitives and meshes

Pattern/texture expressions can see surface texture coordinates `u`, `v`. Where they
come from:

- **`quad` / `triangle`**: built-in UVs (parallelogram / barycentric).
- **native `sphere`**: built-in equirectangular (lat/long) UV.
- **`mesh`**: `uv use_mesh` (OBJ `vt`), or a synthesized projection
  `uv planar|spherical|cylindrical [axis=x|y|z]`, or `uv triplanar [scale=<s>]`.
- **`isosurface`**: `uv planar|spherical|cylindrical [axis=x|y|z]` — the SAME
  projection meshes use, referenced to the primitive's world AABB. Default axis `y`.
- **`curve`**: built-in and not configurable — `u` runs `0` (root) → `1` (tip) *along*
  the strand and `v` runs `0`→`1` *around* its circumference, so a pattern can band a
  fiber lengthwise or ring it. (`tangent` is the strand axis, for anisotropic lobes.)

> The projection **axis must be `key=val`**: `uv planar axis=z`. A bareword
> (`uv planar z`) would be parsed as a separate statement and the axis silently
> ignored (§1.1). Likewise `uv triplanar scale=4` (or a bare number `uv triplanar 4`).

---

## 10. `isosurface` — analytic SDFs, CSG, and functions

An `isosurface { material <m>  <one root field element> }` builds an implicit surface.
The root is **exactly one** leaf or CSG combinator (wrap multiple shapes in a
`union { … }`). Every element may carry `translate`/`rotate`/`scale` that composes
down the tree.

### 10.1 Leaves

`center <x y z>` is accepted on **every** leaf (it is folded into the leaf transform), as
are `translate` / `rotate` / `scale`. Note `center` is applied *inside* the rotation and
`translate` *outside* it, so to rotate a leaf in place, position it with `translate`.

| leaf | params |
|---|---|
| `sphere` | `radius`(1) |
| `ellipsoid` | `radius <rx ry rz>` |
| `box` | `size <x y z>`(1,1,1) `round`(0 corner radius) |
| `torus` | `major`(1) `minor`(0.25) |
| `cylinder` | `radius`(0.5) `height`(1) — axis = local y |
| `cone` | `radius`(0.5 bottom) `radius2`(0 top) `height`(1) |
| `plane` | `normal <x y z>`(0,1,0) `offset`(0) |
| `function` | `expr "f(x,y,z)"` — needs `contained_by` (see §10.3) |

#### The `function` expression language

`expr "…"` is compiled by the **same** math parser as material patterns (§6.1) — a
full infix expression compiler (`src/pattern.h`, shunting-yard → a flat postfix VM that
runs identically on CPU and GPU). The surface is the zero set `f = 0`; the value is a
raw field (not necessarily a true distance), so a `function` leaf needs `contained_by`
and a Lipschitz bound (`max_gradient`, see §10.3).

- **Variables (live in a field expression):** `x y z` (leaf-local position, after any
  `translate`/`rotate`/`scale`), `r` = `sqrt(x²+y²+z²)`, `t` (the frame's time in
  seconds, §6.2 — a field that reads it moves; its Lipschitz bound is estimated again at
  each frame's time unless `max_gradient` bounds it at every `t`), and the constant `pi`.
  The other pattern variables (`f`, the normal `nx ny nz`, and UV `u v`) are meaningless
  when *defining* a surface and read `0`.
- **Functions:** `abs sqrt sin cos tan exp log floor fract sign saturate` (1 arg);
  `min max pow atan2 step` (2 args); `clamp mix smoothstep noise` (3 args). `noise` is
  deterministic 3-D value noise in `[0,1]` (same on CPU/GPU). The vector-noise
  components `dnoisex/y/z(x,y,z)` and `dturbx/y/z(x,y,z,octaves,lambda,omega)` (§6.1)
  work here too — they need only coordinates — so a field can be domain-warped by
  gradient noise, and so does cellular noise
  `worley/worley2/worleyd/worleyid(x,y,z,metric)` (§6.1) for crystal/stone-like
  fields, blue-noise placement `bnoise/bnoise2/bnoised/bnoiseid(x,y,z,r)` (§6.1) for
  evenly-spread blobs, and `gabor(x,y,z,f,wx,wy,wz)` (§6.1) for directional ones —
  though a field
  driven by Gabor noise needs a generous `max_gradient`, since its slope scales with
  `f`. Filtered fBm `fnoise(x,y,z,w,octaves)` (§6.1) is accepted too, but its point is
  antialiasing a *shading* sample and a field expression has no footprint to speak of,
  so in practice it is only useful here with `w = 0` (where it is plain fBm) or with a
  constant `w` used as a deliberate smoothing knob on the surface itself. The image
  sample
  `tex:<name>(u, v)` (§6.1) is **not** available here — a field expression *defines* a
  surface, so there is no surface to sample yet; using it is a compile error.
- **Operators:** `+ - * / % ^` and unary `-`. `^` is `pow` (right-assoc), `%` is
  floating-point modulo. There is **no** `mod()` function — use `%`. Unknown
  identifiers are a hard error.

```
# a gyroid shell, and a noise-warped sphere
isosurface { material gold
    function { expr "abs(sin(6*x)*cos(6*y)+sin(6*y)*cos(6*z)+sin(6*z)*cos(6*x)) - 0.4" }
    contained_by { min -1 -1 -1  max 1 1 1 }  max_gradient 12 }
isosurface { material wax
    function { expr "r - 0.8 - 0.15*noise(3*x, 3*y, 3*z)" }
    contained_by { min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }  max_gradient 3 }
```

### 10.2 Combinators
`union`, `intersect`/`intersection`, `difference`/`subtract`, and the smooth
variants `smooth_union`, `smooth_intersect`, `smooth_difference` (each takes a blend
radius `k <len>`), plus `blob` (= smooth union). Children are nested blocks; they fold
pairwise in order.

```
isosurface {
    material gold
    intersect {
        function { translate 0.4 0.37 0.45
                   expr "abs(sin(40*x)*cos(40*y)+sin(40*y)*cos(40*z)+sin(40*z)*cos(40*x)) - 0.5" }
        sphere { center 0.4 0.37 0.45  radius 0.32 }
    }
    contained_by { min 0.06 0.03 0.11  max 0.74 0.71 0.79 }
    max_gradient 80
}
```

### 10.3 Marching controls
| key | values | notes |
|---|---|---|
| `contained_by` | `{ min <x y z>  max <x y z> }` | **required** for any `function` field (marched only inside it) |
| `max_gradient` | `<L>` | Lipschitz bound for a function field (else auto-estimated ×1.3) |
| `accuracy` | `<len>` | min march step (function fields) / fixed step (sample method) |
| `method` | `adaptive`(default) / `sample`(=`fixed`) | POV-Ray-style fixed marching for untrusted bounds |
| `samples` | `<n>` | intervals across the box diagonal (sample method) |
| `refine` | `bisect`(default) / `regula_falsi`(=`falsi`/`secant`) | root refinement once bracketed |
| `uv` | `planar\|spherical\|cylindrical [axis=…]` | §9 UV wrap |

Analytic SDF leaves + CSG stay unit-Lipschitz; only `function` fields need
`contained_by` + a gradient bound.

### 10.4 Exporting an isosurface to a mesh (CLI, not FTSL)

An isosurface scene can be **polygonised to a watertight OBJ** instead of rendered, for
import into Unreal / Blender. This is a command-line action, not scene syntax:

```
ftrace -in scene.ftsl -export-mesh out.obj -mesh-res 192
ftrace -in scene.ftsl -export-mesh out.obj -mesh-res 256 -mesh-adaptive -mesh-decimate 0.35
```

- `-export-mesh <out.obj>` — polygonise every `isosurface` in the scene (each becomes one OBJ
  object) with **marching tetrahedra** (no ambiguous cases ⇒ guaranteed watertight 2-manifold),
  then exit. Uses the exact `f(x,y,z)` for crossings and `∇f` for normals, intersects the field
  with its `contained_by` box so boundary-reaching surfaces seal into closed solids (flat caps),
  welds vertices by a canonical grid-edge id (no cracks), and winds triangles outward.
- `-mesh-res <N>` — fineness: cells along the longest bounds axis (default 128); other axes
  scale proportionally so cells stay ~cubic.
- `-mesh-adaptive` / `-mesh-decimate <f>` — curvature-adaptive quadric-error decimation:
  triangles thin out on flat regions and stay dense where the surface curves. `<f>` is the
  triangle fraction to keep (default 0.5; passing `-mesh-decimate` implies `-mesh-adaptive`).

See README → **Exporting an isosurface to a mesh** for details; the code is `src/isomesh.h`.

---

## 11. `light` — emitters

Every scene needs at least one `light` (an emissive surface or an emissive volume counts). The
one exception is the preview (0.369.0): a scene opened with nothing to render — `ftrace
part.ftsl`, `-raster`, `-explore` — that has no light is lit by the model viewer's photo
studio instead of being refused, so a part written to be `include`d can be looked at on its
own (§1.5). A light-transport render and `-parseonly` still refuse it.

All lights take `spd <spectrum-expr>`
(default `blackbody 6500`). Surface/tube/spot emitters can be given an absolute flux
with `power <watts>` (radiant) or `lumens <lm>` (photometric) — this flips the whole
scene to fixed-exposure output (`power` wins if both given). Env lights reject
`power`/`lumens`.

| subtype | keys (defaults) |
|---|---|
| `area` (default) | `origin` `u` `v` `normal`(from u×v) `spd`, `spd_map`, `hide_camera`(off), `two_sided`(off) — a rectangle. **`two_sided on` makes both faces emit** at one radiance, `power` being their total (since 0.446.0); it takes no leaning `normal`. Two panels back to back on one plane are not the same: a ray keeps either face, so ftrace warns at load when area lights overlap on one plane. **`normal` picks the side that emits, and a `normal` that leans AIMS the light.** It defaults to `u`×`v`; a normal against `u`×`v` makes the other side emit, for light sampling and for everything that sees or hits the panel alike (before 0.377.2 the panel was black to the latter). A normal that leans out of the rectangle's plane (since 0.384.0) makes the light shine along it while the rectangle stays as `u` and `v` place it: intensity per unit area `Le·cos a`, `a` the angle from the normal, cut off at the rectangle's own plane, so a ceiling panel whose normal leans toward a wall washes that wall. `power` stays the total flux. ftrace names each aimed light at load, with its lean. A normal written perpendicular that a non-uniform `scale` or shear would lean stays perpendicular: only an authored lean aims. See REFERENCE.md → *Lights* → *Aiming an area light*. (Before 0.384.0 a lean only picked the side, and the camera-side and light-side strategies measured the light differently.) |
| `collimated` | `dir`(0,0,-1) `origin`(0.5,0.5,0.95) `spd` — a thin pencil beam |
| `sphere` | `center` `radius`(0.1) `spd` — a glowing ball (also dropped into geometry) |
| `cylinder` | `center` `axis`(0,1,0) `length`(0.5) `radius`(0.05) `segments`(48) `caps`(off) `spd` — a tube/fluorescent |
| `spot` | `origin`(0.5,0.99,0.5) `dir`(0,-1,0) `inner_angle`(20°) `outer_angle`(30°) `spd` |
| `sun` | `elevation`(45°) `azimuth`(0°) *or* `dir`(toward the sun) `angle`(0.53°) `spd` `intensity`(1) |
| `env` | constant: `spd`. Image-based: `file "sky.hdr"` `rotate`(0°) `intensity`(1) — seen directly (the backdrop, a mirror, clear glass) it is filtered bilinearly; it lights with the nearest texel, as its sampler draws (0.370.0). Analytic sky: `sky preetham` (see the command-line reference). Photo studio: `kind studio` `rotate`(0°) `intensity`(1) `res`(1024) — a cyclorama with key / fill / rim / top softboxes, what the mesh quick-view lights a model with (0.368.0) |

`caps on`/`true`/`yes` closes the cylinder (emissive end discs). `spot` angles are
half-angles in degrees with a smoothstep penumbra between inner and outer.

A `sphere` or `cylinder` light under an uneven `scale` or a shear is an ellipsoid or an elliptic
tube (since 0.428.0; it was refused): it is built as an emissive mesh, the sphere tessellated as
§8.1's is and the tube from its `segments`, and `power` or `lumens` is its flux over that surface.
So is one in a moving `group` whose keys stretch it so at some time (§13.1), which then moves as
an emissive mesh does.

`sun` is an infinitely-distant directional light — a disc of angular **diameter**
`angle` degrees whose rays arrive parallel. `spd` is the **perpendicular spectral
irradiance** (the light hitting a surface facing the sun), so widening `angle` softens
the penumbra without changing the exposure. `power`/`lumens` are refused (a distant
light's flux depends on the scene's cross-section, not the light) — use `intensity`.
Modes `D`, `U` and `J` connect it (and a `spot`) like any other light; the lights they
refuse are `env` and `collimated`.

The default rectangular `area` light also accepts an **emission profile** over its
surface — `spd pattern:<n>` (the pattern *is* the profile, greyscale) or
`spd_map pattern:<n>` (modulate the authored SPD). Only this subtype and mesh emitters
can carry one; see §7.2 for why, and for the `power`/`lumens` interaction.

### 11.1 `hide_camera` — primary visibility off

An `area` light is **real geometry**: the loader pushes two opaque, black-reflectance
triangles into the BVH, so the rectangle occludes, casts shadows, and *renders as a
visible slab* whenever it falls inside the frame. That is fine for a practical light
you meant to see, and wrong for a studio fill flat — a panel placed off to one side to
put a highlight on something, whose out-of-frame-ness is a property of one particular
camera and silently breaks the moment the camera moves or widens.

```
light area {
    origin -7 0 2   u 0 0 8   v 0 6 0   normal 1 0 0
    spd preset:d65   power 900
    hide_camera on           # emits and reflects; never seen directly
}
```

`hide_camera on` (also `true` / `yes` / `1`) turns off **primary visibility only** —
the deliberately narrow meaning it has in Cycles, Arnold and PBRT:

- The **bounce-0 camera ray** passes straight through. The panel is not drawn.
- **Everything else sees it unchanged.** It still emits at full power and keeps the
  same share of the light-selection CDF; NEE still samples it; it still **occludes**
  and still **casts shadows**; and it still appears in a **specular reflection**, which
  is normally the whole reason a fill flat exists — a mirror or glossy rim ray is
  traced at bounce 1, so it hits the rectangle and reflects it as before.
- Seen **through glass** it is visible, because a refracted ray is not a camera ray.

The flag costs nothing when unused: a scene with no `hide_camera` anywhere takes one
uniform compare per camera ray, and a hidden primitive is rejected *before* it is
intersected, so it is strictly cheaper than a visible one.

Supported on every render mode and on both the CPU and CUDA backends, and — since
0.368.2 — by the raster preview too (`-raster`, the positional-scene viewport, the GPU
isosurface preview), which previews what the render will show. Before, the preview drew
every hidden flat as a solid white panel, which in a studio scene put a giant white square
behind the subject that no render ever shows. Add `-raster-hidden` to draw them anyway,
to see where the flats are; the preview's lighting is unaffected either way.

---

### 11.x A sun's `spd` is ABSOLUTE — mind the Planckian presets

A `light sun` takes its `spd` as perpendicular irradiance, and `blackbody <K>` / `preset:bb<K>` /
`preset:d65` (which *is* `blackbody 6504`) are absolute Planck radiance **per metre of
wavelength**: `blackbody 5800` integrates to ~1.1 × 10¹⁶ over 360–830 nm, `blackbody 6504` to
~1.8 × 10¹⁶ — so `spd preset:d65 intensity 90` is a sun 10¹⁵ times the real one. (Per-nanometre
textbook figures are 10⁹ smaller; the loader's warning prints the integral in *its* units, and
that number is the one to trust.) Auto-exposure hides a
uniform scale completely (every render looks normal), which is exactly why it went unnoticed; an
absolute exposure, a `-hdr` readout, or thin fibers (spectral speckle pinned to the maximum) show
it at once. Author it the way `scenes/gallery_rain.ftsl` does:

```
light sun { dir -0.2 0.34 0.92   angle 0.53   spd blackbody 5800   intensity 9.2649e-14 }   # ~1000 W/m²
```

Since 0.328.0 the loader integrates the irradiance over the band and prints
`[ftsl] warning: sun light's irradiance integrates to … W/m^2 -- N times the real sun` above
10⁵ W/m² (a hundred suns), naming the fix. `power`/`lumens` lights are unaffected: their SPD is
renormalised by the power law.

**The same scale applies to every light, not just a sun.** An `area` (or `env`, `sphere`, …)
light whose `spd` is `blackbody <K>` / `preset:bb<K>` is also ~10¹⁶ in these units, so beside a
light with a *flat* spd — `light env { spd 0.3 }` — the flat one is ~10⁻¹⁶ of the scene and
simply vanishes under auto-exposure: a black sky, no error. Give lights you mean to balance
against each other the same kind of spd (flat values, or Planckians with a matching scale), or
set `power` on the surface lights — which switches the whole scene to fixed exposure, so an
environment beside them must then be authored in absolute units too.

## 12. `medium` — participating volume

```
medium { sigma_t 0.5  albedo 0.9  g 0  rayleigh false }
medium { sigma_a <spec>  sigma_s <spec>  g 0 }     # spectral form
```

- `sigma_t` + `albedo` splits into scattering/absorption; or give spectral
  `sigma_a`/`sigma_s` directly (per authored-unit length; converted to 1/metre).
- `g` is the Henyey-Greenstein anisotropy; `rayleigh true` (or `on`) gives a λ⁻⁴ scattering
  tilt (blue-sky falloff). It takes on or off (true/false, yes/no, 1/0), or `rayleigh` alone for on;
  any other word is an error (before 0.447.2 anything but `true` or `1`, `on` included, was
  silently off, and before 0.448.1 so was the key alone).
- `beam_blur <frac>` (since 0.309.0) sets **this medium's** mode-`M` beam-kernel half-width
  as a fraction of its own measured mean free path, overriding the global `-beamblur` for
  it alone. A soft haze that cannot show detail can take a kernel several times wider than
  a cloud whose silhouette must stay crisp, and the gather cost (which grows with the
  radius) is then paid only where the smoothing is wanted. Omit it (or give a value ≤ 0)
  to use the global. Applies to mode M's shared beam map; mode J's per-frame map still
  uses the global.

**Angular scattering model — `phase`.** By default a medium scatters through the
smooth single-parameter Henyey-Greenstein lobe (`g` above). A `phase` statement swaps
in a different angular model:

```
medium {
    sigma_t 0.0012  albedo 0.99
    bounds { min -260 -260 12   max 260 260 190 }
    phase rainbow {
        droplet_um    500      # scattering-weighted MEAN drop RADIUS in microns
                               #   (default 500 = 0.5 mm rain)
        dispersion    0.577    # relative width of the drop SIZE DISTRIBUTION; alias `spread`.
                               #   0 = monodisperse, 0.577 = Marshall-Palmer (default), max 0.70
        secondary     on       # p=3 secondary bow            (default on)
        strength      1.0      # weight of the bows over the smooth forward haze (default 1)
        forward_g     0.55     # HG anisotropy of the smooth forward-scatter background
        secondary_ratio 0.43   # secondary brightness relative to primary
    }
}
```

`rain_mm_h <R>` is a convenience alternative to the first two: it sets `droplet_um` and
`dispersion` from the Marshall-Palmer drop-size distribution at rain rate `R` mm/h
(`Λ = 4.1·R^-0.21` per mm of diameter → scattering-weighted mean radius `1.5/Λ` mm, and
`dispersion 0.577`). Either may still be overridden by naming it explicitly in the same
block. `rain_mm_h 1` ≈ 366 µm (drizzle), `5` ≈ 514 µm, `25` ≈ 723 µm (downpour).

- `phase hg` (or no `phase` statement) is the default Henyey-Greenstein lobe — nothing
  changes; a bare `phase hg` is only for making the choice explicit. Its one parameter is
  the anisotropy `g`, which may be written **either** as a medium-level key **or** inside
  the block, so both of these are the same medium:

  ```
  medium { sigma_t 2  g 0.46 }
  medium { sigma_t 2  phase hg { g 0.46 } }
  ```

  (Before 0.259.0 only the first form worked: the second warned `unknown key 'g'` and then
  rendered isotropic. A `g` in the block now overrides a medium-level one.)
- **`phase rainbow { .. }`** replaces the lobe with a physically-tabulated **water-droplet
  phase** (Airy theory of the rainbow, `rainbow.h`). A fog/rain medium then shows a real
  **primary bow (~42°) + secondary bow (~51°)**, wavelength dispersion (red outer / violet
  inner on the primary, *reversed* on the secondary), **Alexander's dark band** between
  them, and **supernumerary arcs**. Its physical features are **on by default**; the block
  knobs are overrides (turn a feature off or retune it). When set, the rainbow phase
  **overrides `g`** for this medium.
- Smaller drops broaden and desaturate the bow toward a white **fogbow** (try
  `droplet_um 10`); 0.5–1 mm rain drops give the crispest bows and supernumeraries.
- **`dispersion` — real rain is not one drop size (0.199.0).** The bow's *angle* is
  geometric and size-independent, but the Airy fold scale goes as `a^(2/3)`, so a spread of
  sizes smears the supernumerary train toward its envelope while leaving the bow itself
  exactly where it is. That is why a shower shows one clean bow and a fog shows rings.
  `dispersion` is the relative standard deviation of the scattering-weighted size
  distribution (a gamma DSD; `0.577` is exactly Marshall-Palmer's exponential, and is the
  **default**, because that is what rain is). Set `dispersion 0` for the laboratory
  monodisperse case and the full supernumerary train.
- **`supernumerary on|off` is DEPRECATED (0.199.0)** and now maps onto `dispersion`
  (`on` → `0`, `off` → `0.577`), with a one-time note. It was a flat clamp that held the
  Airy *peak* for the whole bow interior rather than any kind of size average — measured at
  3.8×–14.9× too bright, collapsing arc/interior contrast from 6.4× to 1.01×, i.e. it
  rendered a bright disc with a coloured rim, not a bow. Use `dispersion` instead.
- **Geometry that shows a bow:** the sun must be *behind the camera* and effectively far
  away (parallel rays → sharp bow); aim the camera at the **antisolar point** (the shadow
  of your head) and the bow appears as a ring at ~42° radius around it. Keep the fog
  **thin** (optical depth ≲ 0.3) so single scattering — which carries the bow — dominates
  over the multiply-scattered veil.
- **Mode support:** the tabulated rainbow phase runs on **both CPU and GPU** — forward
  A/B/C, backward R and BDPT D — since **M10** (0.113.0). The `(λ × μ)` phase table and
  its per-λ CDF are uploaded per medium and sampled by the identical code on the device,
  so `-device gpu` keeps the bow instead of falling back or degrading it to a smooth
  haze. (This paragraph previously claimed a CPU-only fallback; that was stale.)

**Multiple media.** You may author several `medium` blocks; they coexist as
independent, possibly overlapping regions (e.g. two differently-tinted fog orbs plus
a faint global haze). The forward tracer superposes them physically: extinction adds,
so total transmittance is the *product* of the per-medium transmittances, and each
collision is drawn from the *earliest* of the media's independent free-flights (with
the winning medium's albedo/`g` driving the scatter). A scene with a single `medium`
is bit-identical to before. *(Since 0.254.0 every render mode superposes — see the mode
note at the end of §12.1.)*

### 12.1 Bounded and heterogeneous fog (blobs)

By default the medium is a single global homogeneous haze filling the whole scene.
Two optional sub-parts localize it and give it internal structure, so the fog forms
discrete **blobs with soft, formula-defined boundaries**:

```
medium {
    sigma_t 4.0   albedo 0.95   g 0.0
    bounds  { min 0.7 0.1 1.9   max 3.3 2.7 4.5 }        # (alias: contained_by)
    density "pow( saturate( 1 - sqrt((x-2)^2+(y-1.4)^2+(z-3.2)^2)/1.2 ), 2 )"
}
```

- **`bounds { min <x y z>  max <x y z> }`** — an axis-aligned box (authored units →
  metres) that the fog is confined to. A ray's fog interaction is clipped to its
  overlap with the box, so nothing scatters outside it. (Alias: `contained_by`.)
- **`bounds { center <x y z>  radius <r> }`** — a **sphere** region instead of a box:
  the fog fills exactly a ball, e.g. **the whole inside of a glass sphere**. Author the
  same `center`/`radius` as your sphere geometry and the fog is clipped precisely to
  that sphere (round silhouette). This is the simple *per-object* fog: co-locate the
  region with an object to fill it. (A `density` field works inside a sphere bound too —
  its majorant grid uses the sphere's AABB.) *Note (accuracy limitation):* fog inside an
  actual `dielectric` shell is **not imaged directly** by the next-event modes — the
  pinhole splat (`B`) *and* the finite-lens splat (`A`) connect the fog to the camera with a
  **straight** ray, which the glass occludes (and could not refract anyway), so seeing the
  fog *through* the glass renders black. The fog still correctly **lights the surrounding
  room** in those modes. **BDPT (`D`) images fog-through-glass correctly** — its camera
  subpath refracts through the shell to a volume vertex and MIS-connects to the light, so a
  lantern glowing inside a fogged glass sphere renders as a bright disc; photon-catch (`C`)
  traces the same path but far more slowly. An *open* fog sphere (no glass shell) is
  directly viewable in every mode.
- **`bounds { object "<name>" }`** — shape the fog to a **named scene object** instead
  of authoring a box/sphere by hand. Give any `sphere`, `isosurface`, or `mesh` a
  `"name"` and reference it here:
  - a named **sphere** → the exact analytic sphere bound (its world center/radius);
  - a named **isosurface** → **field membership** — the fog fills the field's interior
    (a point is inside when the field is negative, auto-detected from the field's
    sign at its bounding-box center), so the fog takes the metaball/SDF silhouette
    exactly (carved per-point during delta/ratio tracking over the field's AABB). A
    `density` field still multiplies on top, shaping the fog *within* the iso-shape.
  - a named **mesh** → **true containment** of the triangle mesh. The mesh is
    solid-voxelized at load into an occupancy lattice and the fog fills the interior,
    so an imported cloud/body/silhouette really shapes the fog rather than filling a
    box around it. `voxels <n>` (default **160**, range 8…1024) sets the lattice
    resolution along the mesh's **longest** axis; the voxels are cubic, so the other
    two axes get however many that implies. Like an isosurface bound, a `density`
    field still multiplies on top, shaping the fog *within* the mesh silhouette.

    ```
    mesh "cloud" { file "cloud1.glb" material fog_shape shape_only yes }
    medium {
        sigma_t 3.0  albedo 0.9  g 0.4
        bounds { object "cloud"  voxels 200 }
    }
    ```

    The bake uses **signed-crossing (generalized winding)** scanlines, not parity, so a
    model built from several closed bodies — or with self-intersecting shells — comes
    out as their **union** instead of hollowing where they overlap. That is what the
    imported meshes people actually reach for look like (`cloud1.glb` is two bodies).
    Cost is linear in triangles: a 1.85 M-triangle cloud bakes in about a second. The
    loader reports the lattice and how much of it came out solid —

    ```
    [medium] mesh bound "cloud": 163 x 102 x 153 lattice, 31.2% solid (1852454 tris)
    ```

    — and warns when that is ~0%, which means the mesh is open, inside-out, or thinner
    than one voxel (raise `voxels`). The result is carried as the same dense fp16
    lattice an imported `.nvdb` uses, so it is sampled by identical CPU/GPU code and
    uploaded to the device as a sparse brick grid: **mesh bounds work on the GPU**.

    A mesh used only to *define* a shape usually should not also be drawn — see
    `shape_only` (§8.4), which strips its triangles once the bound has been baked.

    **`feather <metres>`** (mesh bounds only, default **0** = off) softens that
    silhouette. The bake is **binary** — a voxel is in or out — and the sampler's
    trilinear filter ramps 0→1 across exactly **one voxel**, so by default a mesh bound
    has a hard edge: fine for a body or a bottle, wrong for a cloud, smoke or a dust
    volume, whose real edge is a *zone* where concentration falls off over a metre or
    more. `feather` replaces the 0/1 occupancy with `smoothstep(distance-to-the-
    outside / feather)`, so density climbs from 0 at the surface to full that far in:

    ```
    bounds { object "cloud"  voxels 192  feather 0.13 }
    ```

    The distance is an **exact Euclidean distance transform** (Felzenszwalb &
    Huttenlocher's separable lower-envelope algorithm — three linear-time sweeps, one
    per axis), not a chamfer approximation, so the falloff is isotropic and shows no
    axis-aligned banding. The value is in **world metres** and is converted to voxels
    for you; the loader reports both, and warns if you ask for less than one voxel
    (which the trilinear filter already gives you for free):

    ```
    [medium] mesh bound "cloud": feathered 0.13 m (9.1 voxels) inward
    ```

    Feathering only ever *removes* density, so it thins the object slightly overall —
    raise `sigma_t` a little if you want the core to hold its previous opacity. It is
    rejected on a sphere or isosurface bound, which are carved analytically and have no
    lattice to soften; shape those edges with the `density` field instead.

  The object may be authored anywhere in the file (media are resolved after all
  geometry). The named object's own material/visibility is unaffected — only its
  *shape* is borrowed for the fog bound.
- **`density <expr>`** or **`density pattern:<name>`** — a scalar field, ≥ 0, that
  multiplies `sigma_t` (and hence both `sigma_a` and `sigma_s`) at each point. Uses
  the same infix expression language as isosurface `function` fields and `pattern`
  leaves (§6.1 / §10.1): variables `x y z` (world position, metres), `r` (distance
  from the world origin), `t` (the frame's time in seconds, §6.2: a fog that drifts or
  breathes; its estimated majorant and majorant grid are made again at each frame's time),
  and the constant `pi` are live; `f`, the normals, and `u v`
  read 0. A smooth radial falloff like the example above gives a blob whose edge fades
  gradually rather than a hard surface. Albedo stays spatially constant (density scales
  absorption and scattering together), so only the *amount* of fog varies in space,
  not its color.
- **`density vdb:<path>`** — instead of a formula, sample the density from an imported
  volume. `<path>` is an **unquoted** bareword path to either a native **OpenVDB** `.vdb`
  file (read directly by the built-in reader — see §C4/known-issues for the supported blosc
  codecs) **or** a **NanoVDB** `.nvdb` file (uncompressed, float grid): e.g.
  `density vdb:scraps/cloud.nvdb` or `density vdb:scraps/_fire.vdb`. The loader dispatches on
  the file magic, so no manual conversion is needed; `nanovdb_convert` (or `scraps/make_nvdb.cpp`)
  still produces a `.nvdb` if you prefer. When a file holds **several** grids, the one whose
  name matches the field is selected — `density vdb:fire.vdb` pulls the grid named `density`.
  On load the grid is baked into a dense fp16 lattice + world→index transform and sampled
  trilinearly — the *same* sampler on CPU and GPU. The grid's world AABB auto-seeds the medium
  **bound** and its peak value the **majorant**, so no `bounds` or `density_max` is needed
  (either still overrides). Values scale `sigma_t` just like the formula form, so dial optical
  thickness with `sigma_t`. Only float grids; the dense bake is memory-capped (see `known-issues.md`).
- **`density_max <v>`** — the delta/ratio-tracking majorant (an upper bound on the
  density over the region). If omitted it is auto-estimated on a 24³ grid over
  `bounds` (×1.3 safety), so a heterogeneous medium needs either a `bounds` box or an
  explicit `density_max`. Set it explicitly if your field can spike between grid
  samples.

The sampler uses unbiased **delta (Woodcock) tracking** for scattering and **ratio
tracking** for shadow-ray transmittance, so the result is exact (no voxelization). A
plain homogeneous `medium` (no `density`, no `bounds`) is unchanged and bit-identical
to before.

> **Mode support:** *heterogeneous* (`density`-field) fog is honored by the **forward**
> light tracer — modes **A/B/C** (and the forward layers of V/P) — **and by BDPT (D)**, on
> **both the CPU and the GPU** (`-device gpu` runs the identical density VM + delta/ratio
> tracking). **BDPT (D)** renders every kind of medium — global haze, superposed media,
> box/sphere/object-**bounded** fog, and **heterogeneous `density`-field blobs** — unbiased
> on both the CPU and the GPU: subpath medium vertices are placed by delta tracking and
> connections weighted by ratio-tracking transmittance, exactly as the forward tracer
> samples them. (The MIS weights omit the heterogeneous transmittance — a variance-only
> PBRT-v3 simplification; the balance heuristic is a partition of unity, so the estimator
> stays unbiased regardless.) **Since 0.254.0 the backward reference (R/W/V), the camera-side
> layer of the P composite and mode M's `-pmfg` final gather superpose the media too**, each
> region with its own `bounds`, `density` field and phase function, on both devices — so every
> mode now renders the fog you authored. (Before 0.254.0 the CPU backward tracer collapsed the
> list to the *first* medium as an unbounded homogeneous haze and warned when it did; there is
> no longer any reason to prefer a forward mode or `-device gpu` for heterogeneous fog.)

### Volumetric blackbody emission ("fire")

A medium can also **emit** light: give it a `temperature` grid and an `emission` model and
its hot voxels self-illuminate, so a flame glows with *no external light at all*.

- **`temperature vdb:<path>`** — a second grid (same `.vdb`/`.nvdb` reader as `density`)
  whose values drive the emission. A multi-grid `.vdb` (the official OpenVDB *fire* sample
  carries both a `density` soot field and a `temperature` field in one file) is selected
  **by grid name**: `temperature vdb:fire.vdb` pulls the grid literally named `temperature`
  while `density vdb:fire.vdb` pulls `density`. The grid's own world AABB auto-seeds the
  medium bound if none is set.
- **`emission blackbody`** — make the hot voxels radiate as a Planckian blackbody,
  hue-shifted by temperature (Wien) at the physical T⁴ magnitude (Stefan–Boltzmann),
  normalised to a 6500 K / 560 nm reference so magnitudes stay tame. Requires a
  `temperature` grid (else the loader errors).
- **`emission_kelvin <K>`** — the temperature (Kelvin) assigned to the *hottest* voxel; the
  grid is peak-normalised so every voxel's colour scales from this (default **1500**, a warm
  orange flame). Fire `.vdb` temperature grids store arbitrary *relative* units, so this is
  what sets the absolute colour temperature.
- **`emission_scale <s>`** — a plain brightness multiplier on the emitted radiance
  (default **1**). Dial the flame's overall glow with this.

```
# Self-illuminating fire — the emissive volume is the only light in the scene.
medium {
    sigma_t 8   albedo 0.5   g 0.3
    density     vdb:fire.vdb        # soot: absorbs / scatters
    temperature vdb:fire.vdb        # hot field: drives the glow
    emission    blackbody
    emission_kelvin 1500
    emission_scale  4
}
```

> **Mode support:** volumetric emission renders in the **forward** modes **A/B/C** (CPU and GPU),
> and in modes **R** (and **W**, which runs on it) and **D** on the CPU. Each emissive medium emits
> its local Planck radiance, `emission_scale` times blackbody(T), per unit length of a ray and in
> every direction alike, so the fire both shows directly *and lights the rest of the scene*
> (soot self-scatter, nearby walls). The forward modes birth photons inside it (position-sampled
> over the temperature grid's box, wavelength-sampled from its blackbody); mode R samples it as a
> light from every vertex -- a direction toward the grid's box, and the emission integrated along
> it -- and collects the emission along every ray it traces, so a fire seen through glass or in a
> mirror shows too. Mode D (BDPT) treats it as one more light: light subpaths start at points
> inside it, eye vertices connect to points of it, and every camera ray collects the emission
> along it, weighted against those connections. An emissive volume counts as the scene's light,
> so a fire needs no separate `light` block. A `temperature` grid with no voxel above 0 is refused
> at load, whichever file format it comes in; one that emits nothing for another reason
> (`emission_scale 0`, `emission_kelvin 0`) is reported at load and rendered as the smoke it is
> made of, in every mode. Mode R renders a fire on the GPU too; a GPU mode-D render of one falls
> back to the CPU. Mode W renders it with mode R's estimators, whose light sampling of a fire is
> random, so like a medium it needs passes rather than one. The other
> modes (V, P, U, J, M, S) do not render volumetric emission and **refuse** a scene with a fire, like any other
> feature a mode can't render; so does mode R alongside `-dual-scatter` fur or a GRIN medium.
> `-on-unsupported fallback` switches such a camera to mode **R** (or **B** where R refuses), and
> `-on-unsupported strip` renders the fire as cold smoke unless another camera of the same run
> renders it (then that camera falls back instead).

---

## 13. `group` — transform hierarchy

```
group {
    translate 0 0.5 0   rotate 0 30 0   scale 2      # scale: uniform or `sx sy sz`
    sphere { center 0 0 0  radius 0.2  material gold }
    group { translate 0.5 0 0   mesh "m" { … } }     # nesting recurses
    light area { … }
}
```

**`pattern_space object`** (or `world`, the default; inherited by nested groups) reads the
procedural patterns of the group's children in the group's own space — authored units, at the
frame's instant — instead of in world space, so a pattern stays on its object however the group
is placed: a marble ball keeps its veins as it rolls from frame to frame. Emission patterns on
its emitters are read the same way, so a light sampled and a light seen agree; it reaches every
kind of child — meshes, spheres, isosurfaces, curves, instances, lights — and the footprint `fw`
and the curvature `curv` a pattern reads are in the group's units too. CPU only so far (the
preview too): a scene that uses it renders on the CPU when asked for the GPU, and says so.

An analytic `sphere` in a rotated group wears its lat-long UV turned with the group (since
0.406.0; before, the map stayed in world orientation).

A group's transform composes with its parent's (parent applied last) and is baked
into every child at load time (no runtime scene graph). Allowed children: `sphere`,
`quad`, `triangle`, `mesh`, `mesh_instance`, `isosurface`, `curve`, `light`, nested `group`. A light anywhere in the tree
satisfies the "scene needs a light" check. A group's `mode D` / `mode J` applies to every child
that has no `mode` of its own (§16.1).

### 13.1 `motion` — a moving group (motion blur)

```
scene { units meters  motion_interval -0.5 0.5 }     # keys spread over half a frame either side
group {
    motion {
        key { translate -0.8 0.3 0 }                   # at -0.5 frames
        key { translate  0   0.3 0  rotate 0 45 0 }    # at  0
        key { translate  0.8 0.3 0  rotate 0 90 0 }    # at +0.5
    }
    mesh "car" { … }
}
camera "c" { …  shutter_open -0.25  shutter_close 0.25 }   # §14.1: what the frame blurs over
```

A `motion` block in place of the group's `translate`/`rotate`/`scale`/`shear` gives its transform
at two or more `key`s, spread evenly over the scene's `motion_interval` (§2); each `key` takes the
same four statements a group does. Between keys the transform is interpolated **as written** —
translate, rotate (degrees), scale and shear each linearly — so a key turning 90° turns through
the arc rather than cutting across it, and `rotate 0 0 0` → `rotate 0 720 0` is two whole turns.
Before the first key and after the last, the group holds still. (ftrace keeps every authored key,
every key of a moving parent and the instant as keys of its own, and adds keys in between wherever
blending two of them would stray from the motion as written by more than 0.1% of the group's
size.)

- **The scene a render sees is the group at the frame's instant (time 0).** A camera without a
  shutter renders exactly that — byte for byte the scene with each group's transform at 0 written
  out — on every mode and device. Blur comes only from a camera's shutter (§14.1).
- **Nested groups compose:** a group inside a moving group moves with it, and may have keys of its
  own.
- **What may move (so far):** `sphere`, `quad`, `triangle`, `mesh`, `isosurface`, `curve` and
  `mesh_instance` children (the last three since 0.409.0). A sphere the keys scale unevenly is
  built as a smooth mesh, as an uneven static `scale` builds it. **Lights move too** (since
  0.410.0): a `light` of any kind but `sun` and `env`, and an emissive mesh, moves and turns
  with its group, lit and lighting as it goes, in every mode that blurs. A light moves only
  rigidly, or (since 0.426.0) under keys that scale it: any light under a uniform scale, and a
  flat panel or an emissive mesh under an uneven stretch or a shear, each keeping its radiance (a
  `power` is its flux at the frame's instant, so a light that grows emits more). A sphere or tube
  light its keys stretch unevenly is built as an emissive mesh (§11) and moves as one (since
  0.428.0). A spot, beam or aimed panel its keys stretch unevenly stays at the instant, its surface with it,
  and so does a sun or sky in a moving group — each with one warning. An aimed area light (one
  whose `normal` leans) moves since 0.425.0, its lean turning with it. What finds an object by name — `fur { on }` and `bald`, a
  medium's `bounds { object }`, `settle { collide }` — refuses one in a moving group, which it
  could not follow. **Textures travel with what moves:** a procedural `pattern` on a moving
  surface is read where that surface point sits at the frame's instant, so it smears with the
  object through the shutter; UV textures, vertex colours and per-vertex data move with the
  surface, and an analytic `sphere`'s UV map turns with its keys. For a pattern that also stays on
  its object from one frame of an animation to the next, give the group `pattern_space object`
  (§13).
- **Which modes blur:** every mode but V, on the CPU: R (and W), D, A, B and C, M, S, U and J
  since 0.414.0, and P since 0.415.0. On the GPU modes R and W (since 0.418.0), D (since
  0.419.0), A, B and C (since 0.420.0, one camera at a time: a shared flight that blurs flies
  on the CPU), S, U and J (since 0.421.0), M (since 0.422.0: a moving scene's lone camera in
  timed epochs, a camera moving over a still scene in any group), and P (since 0.423.0), with
  every primitive kind,
  the camera and the lights moving; any other blurred render stays on the CPU and says why. M, S, U and J share light data across paths, so in a moving scene each of their epochs (M, J) or passes (S, U) is
  rendered at one time, spread evenly over the shutter, and their average is the blur. Modes M
  and J then redraw their light side for every 64th of a fixed `-spp` (every sample, under 64),
  or every few samples under `-time`, `-noise` or `-forever`, even under `-beamfreeze`, and a
  mode J camera shares no realization with another camera. A camera moving
  through a still scene keeps the maps of M and S timeless, and each sample poses the camera at
  its own time. Modes U and J still take one time a pass or an epoch, since their light paths are
  traced for the camera. Mode P splits each backward sample by its own path's first event at
  its own time (a specular surface or the sky to the backward layer; a diffuse surface, or a
  scatter in a medium before any surface, to the forward one), instead of splitting pixels by
  the instant. V, which compares B against R, renders the frame's instant and prints one note
  (ROADMAP 11 lists the rest). In mode B a connection through a glass or mirror sphere follows
  the sphere, and one through a mirror plane follows the plane; a plane whose faces move
  differently, or deform, is taken by its parts that move as one (since 0.416.0). Several mode A or B
  cameras rendered together share one forward flight per shutter.

---

## 14. Cameras

Any number of `camera` blocks accumulate. The CLI selects one (or renders all).
Multi-camera renders write one file per camera, inserting `_<camname>` before the
output extension (`-o png/out.png` → `png/out_<name>.png`).

### 14.1 `camera`
```
camera "cam" {
    eye 0.8 0.62 2.35   look_at 0.8 0.28 0.55   up 0 1 0
    fov_y 42            # vertical field of view (degrees)
    aperture 0.02       # thin-lens aperture radius (legacy DoF)
    focus 2.3           # focus distance (0 = infinity)
    mode R              # A|B|C|R|D — per-camera measurement model
    lens 50  fstop 2.8  zoom 1    # photographic authoring (overrides fov_y/aperture)
    projection rectilinear        # or `fisheye [type]` (§14.4)
    film { res 1200 800  format full-frame  iso 100 shutter 1 exposure 1  shoulder 0.9 }
    lens { … }          # optional physical multi-element lens (§14.5)
}
```

| key | default | notes |
|---|---|---|
| `eye` / `look_at` / `up` | (0,1,3)/(0,1,0)/(0,1,0) | `up` is a direction (unscaled) |
| `fov_y` | 40 | vertical FOV in degrees |
| `aperture` | 0.02 | thin-lens radius (metres) |
| `focus` | 0 (∞) | focus distance |
| `mode` | inherit CLI | `A` finite-lens forward splat, `B` pinhole splat, `C` finite-aperture catch, `R` backward reference, `W` deterministic (POV-Ray-style) preview — mode `R` with fixed quadratures instead of random draws, noise-free at 1 spp, `D` BDPT |
| `lens <mm>` | — | focal length; sets fov_y = 2·atan(filmH/2f); overrides `fov_y` |
| `fstop <N>` | — | aperture radius = focal/2N; seats film at image distance for A/C DoF |
| `zoom <x>` | 1 | multiplies focal length (x>1 tele/narrower) |
| `shutter_open <t>` / `shutter_close <t>` | 0 / 0 | the shutter, in frames relative to the frame's instant: each camera path sees the scene at one time drawn evenly from `[open, close]`, so whatever moves in that span (§13.1) blurs. Equal values are an instantaneous shutter at that time: both 0 (the default) is the frame's instant, `shutter_open 0.3  shutter_close 0.3` the scene sharp 0.3 frames later. `close` before `open` is an error. A 180° shutter at 24 fps is `-0.25 0.25`. Not the film's `shutter`, which only scales exposure |
| `motion { key { … } key { … } … }` | — | the camera's own motion (since 0.408.0): its pose at two or more keys spread evenly over the scene's `motion_interval` (§2), each `key` taking `eye`, `look_at`, `up` and `fov_y`, and the lens's `focus`, `fstop` and `aperture` (since 0.424.0); what a key leaves out is the camera's own statement. Between keys each blends linearly. The camera's pose at the frame's instant is the keys' there, so without a shutter it renders exactly the still camera at that pose; with one it blurs its own motion (and the scene's), in the modes that blur (§13.1). A key's `fov_y` zooms the view, so it is refused on a camera whose `lens <mm>`, `zoom`, preset or `lens { }` block sets the view. The thin lens follows the keys (since 0.424.0): a zoom at a fixed `fstop` widens and narrows the aperture with the focal length, and its film distance with it, so depth of field in modes `A` and `C` matches the f-number at every time; a key's `focus` racks the focal plane (blended in diopters, so a rack to infinity sweeps the planes between; on a camera with no `fstop` or `lens <mm>`, where a focus of 0 is no lens at all, every key needs one), its `fstop` the f-number (on a camera with an `fstop` of its own, which a key that leaves it out keeps) and its `aperture` the radius (on one no `fstop` sets); none of the three may key a camera with a `lens { }` block. Keys that all agree on a lens give the camera theirs. Keys that all agree are a camera standing still |

### 14.2 `film { … }`

| key | notes |
|---|---|
| `res W [H]` | resolution; `res W` is square (H=W). CLI `-r` can override |
| `format <name>` | named sensor → physical mm (see §14.3); `size` overrides it |
| `size <Wmm> <Hmm>` | explicit physical sensor in millimetres |
| `iso` / `shutter` / `exposure` | exposure *compensation* on top of auto-exposure: `comp = exposure·(iso/100)·shutter` |
| `shoulder <k\|off>` | the tone map's highlight knee (since 0.475.0): above `k` a pixel's brightest exposed channel rolls off toward white, the whole pixel scaled so it keeps its hue, instead of clipping; at or below it nothing changes. `k` is above 0 and below 1; `off` (or `1`) is the plain clip. Default 0.9. The command line's `-shoulder` wins over every camera's. Only the 8-bit image sees it, not `-hdr`'s PFM, but the `.ftbuf` checkpoint and a note beside the PFM record it, with the film's `exposure`, so `-topng` and `-denoise-shot` re-develop the camera's frames with it (since 0.475.2; REFERENCE.md, *Output*) |

### 14.3 Film formats
`full-frame`/`35mm`/`135`/`ff`, `half-frame`, `super35`/`s35`, `academy`,
`aps-c`, `aps-h`, `micro-four-thirds`/`mft`/`m43`/`four-thirds`, `1-inch`/`1in`,
`medium-format`/`645`/`6x45`, `6x6`, `6x7`, `6x9`, `digital-medium-format`/`gfx`,
`large-format`/`4x5`/`5x4`, `8x10`. (Case/space/underscore/hyphen-insensitive.)

### 14.4 Lens projection
`projection <name>` or the `fisheye [type]` shorthand (bare `fisheye` = equisolid).
Names: `rectilinear`/`perspective`/`normal`/`pinhole`, `equidistant`/`fisheye`,
`equisolid`/`equal-area`, `stereographic`, `orthographic`/`ortho`. The fisheye modes
allow `fov_y ≥ 180`.

### 14.5 Physical `lens { … }` block

Images through real glass interfaces (radii/thicknesses/apertures in **millimetres**):
mode R traces camera rays out through it, the forward modes A, B and C trace light into it,
and modes D and J do both (REFERENCE.md, *Physical (realistic) lens*).

```
lens { preset achromat  focal 50  fstop 2.8 }     # `glass <name>` too, for the singlet
lens { surface <radius_mm> <thickness_mm> <ior> <semi_aperture_mm> [stop]  … }
```

- Explicit `surface` lines take priority (paste a real prescription, front to rear; `ior` = a
  number of at least 1 (0 meaning air, as in pbrt's stop rows), or a quoted glass name such as `"BK7"`, since an
  unquoted word ends the value; `stop` marks the aperture stop). Radii follow the published
  convention (pbrt lens files, Zemax, patents): positive when the centre of curvature is on
  the sensor side, 0 for a plane.
- Otherwise a `preset`: built from formulas, `singlet`/`biconvex`/`simple` and
  `achromat`/`doublet` (the default: an achromatic doublet at the derived focal/f-number); or
  a real published prescription (REFERENCE.md, *Physical (realistic) lens*):
  `dgauss`/`doublegauss` (50 mm f/2 double Gauss), `telephoto`/`tele` (250 mm f/5.6),
  `wide`/`wideangle` (22 mm f/2.8 retrofocus), `fisheye` (10 mm f/4, 156 degrees). A real one
  keeps its own size and full opening unless `focal` / `fstop` are given, opens no wider than
  its design, and has no dispersion (the published prescriptions give one index per glass).
- Sensor size comes from the camera `film` (default full-frame); autofocuses at `focus`.

---

## 15. Camera animation

Both expand into N `CamSpec` frames sharing `look_at`/`up`/`fov_y`/`mode`/`film`/
`lens`. Each frame's output file is `<base><zero-padded index>`, so a multi-camera
render writes one PNG per frame ready for ffmpeg.

A path's frames render when the path is selected: `-camera <base>` (all its frames,
`-frames A B` for a range) or `-camera all`. A plain render of a scene that also has a
still camera renders the stills and names each path it skipped (0.383.0); a scene with
no still camera renders its paths.

**A path's shutter blurs along the path** (since 0.408.0). Give a `camera_path`,
`camera_orbit` or `camera_curve` a `shutter_open` / `shutter_close` (§14.1) and each frame
sees the camera move over its shutter as the path moves it: frame i at time t stands where the
path would put frame i + t, read off a smooth (Catmull-Rom) curve through the frames' own poses
— eye, look-at point, up and fov — held at an open path's ends and wrapped round a closed one.
So a flyby smears as a real camera's would, with no `motion_interval` needed; in a scene whose
objects move too, both blur.

### 15.1 `camera_path` — keyframed dolly
```
camera_path "dolly" {
    look_at 0 1 0   up 0 1 0   fov_y 40   mode B   frames 60
    film { res 256 256 }
    key <t> <ex ey ez> [<lx ly lz>] [<fov>]      # >= 2 keys, t in [0,1]
    dolly_zoom            # optional: hold subject size (Vertigo), trade fov vs distance
    exposure_lock         # optional: share frame-0 auto-exposure anchor (no flicker)
}
```
Keyframe field count disambiguates: `4`=t,eye · `5`=t,eye,fov · `7`=t,eye,look ·
`8`=t,eye,look,fov. Frame i samples t = i/(frames−1) with piecewise-linear
interpolation between bracketing keys.

### 15.2 `camera_orbit` — turntable / fly-around
```
camera_orbit "spin" {
    center 0.40 0.37 0.45   radius 0.45   height -0.20   axis y
    up 0 1 0   fov_y 78   mode R   frames 120
    look_at 0.40 0.37 0.45      # optional (defaults to center)
    start_deg 0   sweep_deg 360 # optional
    exposure_lock               # optional
    film { res 900 900 }
}
```
The eye rides a circle of `radius` in the plane perpendicular to `axis` (`x|y|z`,
default y), offset `height` along the axis from `center`. A full 360° sweep is sampled
at i/frames (frame N == frame 0, not duplicated → seamless loop); a partial sweep
spans its endpoints via i/(frames−1). `center` and `radius > 0` are required.

### 15.3 `camera_curve` — spline fly-through with variable speed
```
camera_curve "fly" {
    point 0.3 0.6 2.2   point 0.8 0.6 1.6   point 1.3 0.6 2.2   point 0.8 0.6 2.6
    up 0 1 0   fov_y 45   mode R
    frames 90                   # fixed count (uniform arc length if no density)
    density 20                  # OR: cameras per unit length (constant)
    density_at 0 6   density_at 0.5 30   density_at 1 6    # OR: variable density
    look_at 0.8 0.3 0.6         # orientation: fixed target
    up_frame travel             # optional: bank the up axis into the curve's RMF
    closed                      # optional: loop the curve seamlessly
    exposure_lock               # optional
    film { res 900 600 }
}
```
The eye rides a **Catmull-Rom spline** that passes through every `point` control point
(≥ 2 required). Where cameras sit is set by:

- **`frames N`** — a fixed count. With no density, they are spaced at **uniform arc
  length** (constant speed). With a density, `frames` still fixes the count but the
  density **distributes** those N cameras (more where density is high).
- **`density <ρ>`** / **`density_at <t> <ρ>`** — cameras per unit length. `density`
  is constant; `density_at` keyframes it (piecewise-linear over the normalized
  **arc-length** position `t ∈ [0,1]`: t=0 the first point, t=1 the last, t=0.5 the
  half-way mark **by distance** — *not* by control-point index, so unevenly spaced
  waypoints don't slide your dwells off their beats). Without `frames`, the count is the
  integral of ρ over the curve. **High density = many closely-spaced frames = slow dwell**
  through that stretch; low density = fast. This is the camera's "speed" curve.
  (The `<name>_at` lens/orientation tracks further down run on a *different* clock — the
  frame timeline `i/N` — because by the time frames exist the density has already placed
  them.) Every `_at <t>` key's `<t>` in this section is such a **position in [0,1] on the
  path** — the value a record track's driver reads as `progress` — not the scene time `t` in
  seconds that expressions read (§6.2).

**Orientation** (`look …`):

| mode | how |
|---|---|
| `look tangent` (default) | aim along the direction of travel (curve tangent) |
| `look_at <x y z>` | a fixed target for every frame |
| `look curve` + `look_point <x y z> …` | aim at a **second** Catmull-Rom spline (≥ 2 `look_point`s), sampled in step with the eye |
| `aim_at <t> <x y z> …` (+ `aim_weight_at <t> <w> …`) | **aim-point spline over the frame timeline**, blended over whichever of the above is the default look — see below |

**`aim_at` — turning the camera as smoothly as it moves (since 0.308.0).** The eye is a
spline, so motion is smooth by construction; the view direction had no equivalent. The
tangent is *constant* along a straight leg and swings at each corner, so a path built from
straight legs joined by corners reads as rotate–stop–rotate; `look_at` is rigid; `look curve`
replaces the tangent for the *whole* flight; and `fwd_at` keys interpolate linearly and are
**held** outside their range, so they cannot hand the view back to the tangent. `aim_at <t>
<x y z>` keys (≥ 2, repeatable, `t ∈ [0,1]` on the frame timeline like every other `_at`
track) are the control points of a **Catmull-Rom spline in world space**, knotted on the keys'
own `t` values so it is C¹ in time however unevenly they are spaced; the camera looks at that
moving point. `aim_weight_at <t> <w>` (repeatable) says how much: `0` = the default look
(tangent / `look_at` / `look curve`) untouched, `1` = the aim point, **smoothstepped** between
keys and held outside them — so a ramp `0 → 1 → 1 → 0` eases the view onto the aim and back
onto the path with continuous angular velocity, and every frame outside the ramp is
byte-identical to what it was. Omit the weight track and the aim applies in full wherever
`aim_at` is keyed. The blend is a great-circle slerp, so a weight moving at a constant rate
turns the view at a constant rate. `fwd_at`, if present, still overrides the result.

```
# hold the cloud through the turn, ease back to the path afterwards
aim_at 0.228 8.0 2.0 2.0    aim_at 0.366 8.0 2.2 2.0    aim_at 0.488 8.0 1.7 2.0
aim_at 0.558 8.1 1.3 1.9    aim_at 0.610 7.3 1.35 3.2   aim_at 0.663 6.9 1.6 4.3
aim_weight_at 0.228 0   aim_weight_at 0.262 1   aim_weight_at 0.610 1   aim_weight_at 0.663 0
```

`closed` loops the curve (wrap-around Catmull-Rom, sampled i/N so frame N == frame 0);
an open curve spans both endpoints via i/(N−1). All frames share
up/mode/film; `exposure_lock` shares the frame-0 exposure anchor. Note it can only share
that anchor among frames rendered by the **same `ftrace` process** — a sequence rendered
one frame per invocation needs the CLI's `-exposure-anchor <file>` to carry the anchor
across processes (see `REFERENCE.md`).

**Two-axis orientation (forward + up).** The camera basis is fixed by two authored
axes; `right` is always derived from them, so you never set it. Each axis can be read
in one of two **reference frames**:

- **`frame world|travel`** — default for *both* axes. `world` = the fixed world axes
  (the classic behavior). `travel` = the curve's **rotation-minimizing frame** (RMF), a
  twist-free moving basis carried along the path by parallel transport (double-reflection
  method), so the shot banks naturally into turns instead of the Frenet frame's abrupt
  flips. On a `closed` loop the RMF's residual holonomy is distributed evenly so the
  frame closes seamlessly (frame N == frame 0).
- **`fwd_frame world|travel`** / **`up_frame world|travel`** — override the reference
  frame for the forward and up axes independently (each defaults to `frame`).

The **forward** axis (2 DOF — where the camera points) is, in precedence order:
`fwd_at <t> <x y z>` direction keyframes (piecewise-linear, `t ∈ [0,1]`), else
`look_at`/`look curve` aim, else the path tangent. The **up** axis (1 DOF — roll about
forward) is `up_at <t> <x y z>` vector keyframes, else `roll`/`roll_at` an angle
(degrees) about the reference up, else the reference up itself.

A `fwd_at`/`up_at` vector is interpreted **in the reference frame of its axis**: under
`travel` its components are `(x=right, y=up, z=forward)` in the RMF basis (so a constant
`up_at 0 0 1 0 … up_at 1 0 0 1` tips the camera from RMF-up toward RMF-forward relative
to the moving path); under `world` it is a plain world-space direction. Omitting all of
`fwd_at`/`up_at`/`frame`/`fwd_frame`/`up_frame` reproduces the legacy world-up behavior
byte-for-byte.

**Animated camera scalars.** `fov`, `roll`, `zoom`, `fstop` and `focus` may vary along
the flyby as a function of the path's position **`progress` ∈ [0,1]** (0 at the first
frame, 1 at the last). Two mechanisms, both keyed on it:

- **Keyframe track — `<scalar>_at <p> <value>`** (repeatable): piecewise-linear
  interpolation between keyframes at positions `p`, e.g. `fov_at 0 60   fov_at 1 30` sweeps
  the field of view 60°→30° across the flyby. Also `roll_at`, `zoom_at`, `fstop_at`, `focus_at`.
- **Record track — `<scalar>_from RECORD.channel[(driver)]`**: drive the scalar from a
  parametric [`record`](#75-record--parametric-slot-luts) channel (records-as-keyframe-
  tracks). The channel is sampled at the driver, which defaults to the bare `progress`
  and may be any expression **in `progress`** — e.g. `fov_from zoom.fov` (linear over the
  path) or `fov_from zoom.fov(progress*progress)` (ease-in). The record's own `interp`
  (nearest/linear/smooth) controls the curve shape, so `smooth` gives eased motion for free.
  The record's stops must be constant (no per-hit surface variables, no `t`), and the driver
  may reference **only** `progress` — surface variables like `u`/`x`/`noise` are out of
  scope here and error.

  **`t` is not the position (0.479.0).** Until 0.479.0 the driver spelled this position `t`.
  `t` is now the frame's time in seconds everywhere (§6.2), which a camera scalar does not read
  yet, so a driver that says `t` is refused with a message naming `progress` — an old
  `zoom.fov(t*t)` is `zoom.fov(progress*progress)`, and renders exactly as it did. A driver left
  at its default (`fov_from zoom.fov`) never said `t` and is unchanged.

Precedence per scalar: a `_from` record track wins over an `_at` keyframe track, which
wins over the authored base constant (`fov_y`, `roll`, etc.). A linear record track is
exactly equivalent to the matching linear `_at` keyframes — e.g. `fov_from zoom.fov`
with

```
zoom = range 0-1 [
    fov 60 30
    interp linear
]
```

renders frame-for-frame identical to `fov_at 0 60   fov_at 1 30`. These camera scalars
are baked into each frame at load time, so record camera tracks work in every render
mode (no GPU restriction).

---

## 16. `render` — defaults (CLI overrides)

```
render { photons 1000000  device gpu  mode R  out png/out.png  res 900  max_bounce 32 }
```

| key | meaning |
|---|---|
| `photons` | photon budget (forward modes) |
| `device` | `cpu` / `gpu` / `auto` |
| `mode` | global measurement mode (per-camera `mode` still wins for that camera) |
| `out` | output path (`.png` → `png/`, `.ppm` → `ppm/` per repo convention) |
| `res` | global resolution |
| `max_bounce` | path-depth cap (≥ 1); same meaning as `-max-bounce` |
| `mode_spp` | per-mode sample multipliers for per-object render modes, `mode_spp D=1 J=0.5` (§16.1); same meaning as `-mode-spp` |
| `jsurf_radius` | mode J's starting surface-merge radius (authored length, > 0); same meaning as `-jsurf-radius`. The default is a fraction of the scene's radius (`-pmradiusfrac`, 2 %), which an open scene makes far too wide for the caustics the merges are for: `gallery_rain`'s 33 m hall gets 0.65 m, slow and visibly blurred, so it says `jsurf_radius 0.01` |
| `jbeams` | mode J's beam map: `off`, `auto` or a beam count; same meaning as `-jbeams` (0.435.1). For a scene that knows the fixed default (1000 beams) is wrong for it: `gallery_rain`'s dense rain and cloud want the knee-sized map, `jbeams auto`. The command line's `-jbeams` or `-nobeams` still win; `-beamk`, `-beamcount` and `-n`, which pick `auto` only where nothing else names a rule, do not override it (`-n` then caps a fixed map's pass) |

Any of these are overridden by the matching CLI flag.

`max_bounce` is here because path depth is sometimes a property of the **geometry**
rather than of the operator's taste. Modes D/U walk 8 path edges by default, and a
thin-walled glass shell with another tube inside it presents about that many
dielectric interfaces along one line of sight — so at the default the innermost
surface's paths are truncated and it renders as a solid **black plug**, which looks
exactly like a material or winding bug. A scene shaped like that (e.g. the gallery's
Klein bottle) should declare the depth it needs itself. Pickup is announced with
`[scene] max bounce = N (from the scene's render block)` so the setting never applies
invisibly; deeper paths are not free (≈35% of the sample rate on the gallery), which
is why this stays per-scene rather than a raised global default.

### 16.1 Per-object render modes (`mode D` / `mode J`)

```
sphere { center 7.7 1.70 3.95  radius 0.5  material glass  mode J }   # one object
group  { mode J   mesh "gem" { … }   sphere { … } }                     # a group: every child
material "crystal" { type dielectric  ior glass:crystal  mode J }       # every object using it
medium { sigma_t 0.6  albedo 0.85  mode J }                            # a medium
```

`mode D` or `mode J` on an object, a `group`, a `fur` block, a `material` or a `medium` picks the
render mode **for that part of the frame**. Everything untagged keeps the camera's mode. Only
these two modes can be given per object, and only a camera in mode D or J honours the tags:
J is D plus its merges, so the two are one renderer and can be switched path by path. Any other
mode renders the frame with one estimator and prints that it is ignoring the tags.

**What a tag decides.** Each camera path is routed by what its camera end meets: the surfaces
and media along its leading run of mirror and glass bounces, up to and including the first
surface or medium point that is neither. If any of them is tagged J (or untagged under a mode-J
camera), the path gets mode J's estimator. Otherwise it gets mode D's. So `mode J` on a glass
sphere routes J for:
- everything seen *through* the sphere, including a caustic on the floor behind it (a
  specular–diffuse–specular path, which only J's merges render well);
- the sphere's own reflections.

The floor seen directly stays in mode D, and costs what mode D costs. A camera in mode D with
anything tagged J runs on mode J's renderer, which builds its light side (photon beams and
surface photons) as usual but merges only on J-routed paths. The run says so:
`[mode] per-object modes: camera mode D; 3 material(s) and 0 medium(s) in mode J. …`

**It stays one unbiased image.** Every way of building a given path routes it the same way, so
each part of path space is covered by exactly one complete estimator, D's or J's, and there is
no seam to blend. With every object tagged D the render matches mode D bit for bit, and with
every object tagged J it matches mode J bit for bit (`scraps/_rt_*.ftsl`, 0.386.0).

**Rules and limits.**
- The more specific tag wins. A child's own `mode` wins over its group's, and either wins over
  the `mode` in the block of a material it uses, which is only the default for every object
  using that material. A tagged mix passes its mode to those of its children that have none.
- A tagged object gets its own copies of the materials it uses, named `glass [mode J]` in
  `-roi-mask` legends. A tagged mix's children are copied too, because the renderer shades
  the child.
- An emissive surface takes a tag as any object does, and so does a surface `light` block
  (`light area { ... mode J }`, a sphere or cylinder light). A spot, collimated, sun or sky light has
  no surface a camera path meets: a `mode` on one is an error -- tag the objects it lights.
- A `mesh_instance` takes a tag with or without a `material` override: the placement's hits shade
  with tagged copies of its asset's materials, and the asset's other placements keep theirs.
- **Each mode can have its own sample count**: `render { mode_spp D=1 J=0.5 }`, or
  `-mode-spp D=1,J=0.5` on the command line (which wins). `-spp`, `-time`, `-noise` and the
  progress line count base samples. A path routed to a mode with multiplier m gets m samples per
  base sample on average: floor(m), plus one more with probability frac(m), each weighted 1/m.
  So the image is unchanged in expectation for any multipliers, including below 1. A sample that
  does not draw a mode skips that mode's work: J's merges in a D-only sample, and a D-routed path's
  connections in a J-only one. Use it to spend samples where the noise is. If mode J's region is
  already quiet (a medium under its beams), `J=0.5` halves what it costs. If it is the noisiest
  part, `J=2` doubles its samples without doubling the frame. With both at 1 the render is
  bit-identical to one without the key.

---

## 17. Load order and validation

The loader runs in passes: scene units/spectral → spectra → textures → patterns →
materials (+ mix/layered resolve) → geometry/lights/medium/cameras/render → **`sdf`
bakes** → `Scene::build()`. (`sdf` is split across two of those: it reserves its name
before patterns compile — so `grid:<name>(…)` resolves and type-checks — and fills in the
measured samples after the geometry it measures exists.) Notable hard errors: unknown
block/material/type/preset, a scene
with **no light** (outside the preview, which stands the photo studio in for one — §11), a `mix` with nested children or weights summing > 1, a `function`
isosurface without `contained_by`, an isosurface without exactly one root element, and
any unknown spectrum/preset/identifier.

---

## 18. Worked example

```
scene { units meters  spectral 360 830 1 }

material "white" { type diffuse reflect whitewall 0.75 }
material "gold"  { preset gold }
material "glass" { type dielectric ior 1.5 }

quad { origin -0.4 0 -0.4  u 1.8 0 0  v 0 0 2.4  material white }   # floor
# … remaining Cornell walls …

isosurface { material glass  sphere { center 0.77 0.17 0.70  radius 0.17 } }

light area { origin 0.22 1.199 0.22  u 0.56 0 0  v 0 0 0.56  normal 0 -1 0  spd preset:bb6500 }

camera "cam" {
    eye 0.8 0.62 2.35  look_at 0.8 0.28 0.55  up 0 1 0  fov_y 42
    mode R  film { res 900 600 }
}
```

See `scenes/` for complete examples (`showcase.ftsl`, `uv_native.ftsl`,
`showcase_orbit.ftsl`, `mirror_selfie.ftsl`, and many feature demos).
