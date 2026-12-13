"""Bit-identity check: render a fixed set of scenes with two ftrace builds and compare the HDR
output byte for byte -- the proof that a change meant to alter nothing alters nothing.

    python tools/check_bitid.py run --before <old ftrace.exe> [--after ftrace.exe] [--tol <rel>]
    python tools/check_bitid.py render <label> [--exe ftrace.exe]
    python tools/check_bitid.py compare <labelA> <labelB> [--tol <rel>]
    (all take [--out png/check_bitid] [--devices cpu,gpu]; run and render [--rtcores auto|on|off])

`run` renders every case with both executables and compares them; build.bat replaces
ftrace.exe, so copy the old binary aside before rebuilding (e.g. to scraps/ftrace_before.exe).
`render` and `compare` do the halves, for a change that is easier to stage that way. Under the
first executable `run` renders every case twice: a case whose two renders differ is not
deterministic and proves nothing, and is reported so.

The cases are scenes this script writes into <out>/scenes, each rendered on the CPU and the GPU
in modes R and D, B (forward), J and U (the bidirectional merges), M and S (the photon maps), at
a few samples:
  flat     quads and analytic spheres -- diffuse, glossy, mirror, glass, translucent, a mix --
           whose shading and geometric normals coincide;
  mapped   a normal-mapped wall and a normal-mapped translucent panel, lit at a grazing angle;
  smooth   a smooth-normalled sphere mesh, and the same tilted and squashed to a tenth of its
           height by mesh_instance (its interpolated normals turned across its faces' planes),
           lit from above and from below;
  shapes   curve tubes and an isosurface under a pattern.
And scenes with modes of their own (SCENE_MODES):
  coated   `layered` spheres: a rough Fresnel coat over a diffuse body, a rough thin-film coat over a
           glossy one, a manual coat, and a stochastic coat over a glossy body -- the coat's sheen
           draws, its factors on the body and the compound deposits -- in MODES and mode W, whose
           Whitted walk takes the coat its own way.
  fog      a heterogeneous coloured fog in a grey box, in mode J only. On the CPU at 256 spp and
           -beamrefresh 0.5: several light-side epochs, whose layout on the CPU follows work
           counts (workcount.h), with the merges' transmittance estimates drawing from the
           camera's stream -- the case a single sample cannot show. On the GPU at 32 spp, a
           1000-beam map and the surface merges over 4 fixed epochs: the device's beam merge
           weights, which no media-free case reaches.
  motion   under a shutter: a moving group that grows as it goes (a glossy sphere, a quad under a pattern,
           an instance, an area light, whose area -- and so its light density -- changes with the time) and
           a deforming mesh under a pattern, in MODES and in mode R's single-wavelength walk (R1, -heroc 1),
           every GPU mode by its CUDA kernels (-rtcores off: the RT cores' is check_rtcores'). Every motion
           path the renderer has: the movers' trees, the hits' times the patterns read, the lights carried
           to the path's time, the glossy MIS weight's light density at the bounce's time.

--rtcores pins every GPU case to that route (`-rtcores`, replacing a case's own): `off` compares the CUDA
kernels across a change that moves a mode onto the RT cores, which the old build renders with the CUDA ones
(check_rtcores compares the two routes).

`compare` prints, per case, "identical", or how it differs: the pixels that changed, the
largest change relative to the pixel, and the change of the image's mean -- and whether the PNG
beside the PFM is byte-identical too, which it must be wherever the PFM is (the tone map's output).
--devices cpu (or gpu) runs only the cases on that device (each case's own -device, which every case must name): the
halves of a run, when the GPU is lent out. --tol <rel> passes
a GPU case whose every pixel is within that relative tolerance: a GPU kernel the change only
re-compiled can differ in the last bits (instruction scheduling, fused multiply-adds) -- 1e-3,
say. The CPU cases are always held to bit identity. GPU modes M and S are not bit-deterministic
at all (atomic deposits), so they are always judged at a floor of 1e-4 (NONDET_FLOOR; 3e-4 for the
coated and flat scenes' M, NONDET_CASE), and GPU modes J and U, whose queued merges are summed by atomics,
at a rounding (1e-5), the determinism pass included. A change meant to alter some renders shows up here as differing
cases, with the mean change to judge them by. Exits 0 when every case is identical (or within
its tolerance), 1 otherwise.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
from pfm import read_pfm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
MODES = [  # (tag, ftrace arguments)
    ("R_cpu", ["-mode", "R", "-spp", "4", "-device", "cpu"]),
    ("R_gpu", ["-mode", "R", "-spp", "16", "-device", "gpu"]),
    ("D_cpu", ["-mode", "D", "-spp", "2", "-device", "cpu"]),
    ("D_gpu", ["-mode", "D", "-spp", "8", "-device", "gpu"]),
    ("B_cpu", ["-mode", "B", "-n", "200000", "-device", "cpu"]),
    ("B_gpu", ["-mode", "B", "-n", "1000000", "-device", "gpu"]),
    ("J_cpu", ["-mode", "J", "-spp", "1", "-device", "cpu"]),
    ("J_gpu", ["-mode", "J", "-spp", "2", "-device", "gpu"]),
    ("U_cpu", ["-mode", "U", "-spp", "2", "-device", "cpu"]),
    ("U_gpu", ["-mode", "U", "-spp", "4", "-device", "gpu"]),
    ("M_cpu", ["-mode", "M", "-n", "200000", "-spp", "2", "-device", "cpu"]),
    ("M_gpu", ["-mode", "M", "-n", "200000", "-spp", "2", "-device", "gpu"]),
    ("S_cpu", ["-mode", "S", "-spp", "2", "-device", "cpu"]),
    ("S_gpu", ["-mode", "S", "-spp", "2", "-device", "gpu"]),
]
# Scenes rendered in modes of their own rather than in MODES.
SCENE_MODES = {
    # Every GPU mode by its CUDA kernels: whether the RT cores take a moving scene depends on the build
    # (mode R's from 0.457.0, mode D's from 0.466.0), and check_rtcores compares the two routes.
    "motion": [(t, a + ["-rtcores", "off"] if t.endswith("_gpu") else a) for t, a in MODES] +
              [("R1_gpu", ["-mode", "R", "-spp", "16", "-device", "gpu", "-heroc", "1", "-rtcores", "off"])],
    "coated": MODES + [("W_cpu", ["-mode", "W", "-spp", "4", "-device", "cpu"]),
                       ("W_gpu", ["-mode", "W", "-spp", "4", "-device", "gpu"])],
    "fog": [("J_cpu", ["-mode", "J", "-spp", "256", "-device", "cpu", "-nojsurf",
                       "-beamcount", "100000", "-beamk", "2", "-beamrefresh", "0.5",
                       "-max-bounce", "8"]),
            # Both merge kinds on the device, at fixed epochs (and so fixed 1-spp chunks, which
            # the device's surface map is drawn per): the GPU's beam merge weights, which no
            # surface-only case reaches.
            ("J_gpu", ["-mode", "J", "-spp", "32", "-device", "gpu", "-jbeams", "1000",
                       "-beamepochs", "4", "-max-bounce", "8"])],
}
# GPU modes M and S deposit their photons through atomics, so their order -- and the last bits of
# every sum over them -- varies from run to run: one build differs from itself there by a few 1e-5 of
# a pixel. Those cases are judged at this relative floor, in the determinism pass too; a case that
# strays further keeps its own (NONDET_CASE: the coated scene's M reached 1.1e-4, the flat scene's 1.66e-4 once
# in a dozen runs on 2026-12-09, against its usual 2-6e-5), so the floor of
# every other stays tight. GPU modes J and U add their queued merges to the film by atomics too
# (SURF-WAVEFRONT, VCM-WAVEFRONT), in doubles, which a float32 pixel almost always hides: a rounding
# (ORDER_TOL in tools/pfm.py).
NONDET_FLOOR = {"M_gpu": 1e-4, "S_gpu": 1e-4, "J_gpu": 1e-5, "U_gpu": 1e-5}
NONDET_CASE = {"coated_M_gpu": 3e-4, "flat_M_gpu": 3e-4}


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def uv_sphere(path, nu=24, nv=16, tilt=0.0):
    """A unit sphere with outward vertex normals, tilted about x by `tilt` radians."""
    c, s = np.cos(tilt), np.sin(tilt)
    out = []
    for j in range(nv + 1):
        for i in range(nu):
            th, ph = np.pi * j / nv, 2 * np.pi * i / nu
            x, y0, z0 = np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)
            y, z = c * y0 - s * z0, s * y0 + c * z0
            out += ["v %.17g %.17g %.17g" % (x, y, z), "vn %.17g %.17g %.17g" % (x, y, z)]

    def idx(j, i):
        return j * nu + (i % nu) + 1
    for j in range(nv):
        for i in range(nu):
            a, b, cc, d = idx(j, i), idx(j, i + 1), idx(j + 1, i + 1), idx(j + 1, i)
            if j > 0:
                out.append("f %d//%d %d//%d %d//%d" % (a, a, cc, cc, b, b))
            if j < nv - 1:
                out.append("f %d//%d %d//%d %d//%d" % (a, a, d, d, cc, cc))
    write(path, NL.join(out) + NL)


def ripple_map(path, w=64):
    """A tangent-space normal map of ripples along u, as a binary PPM."""
    u = (np.arange(w) + 0.5) / w
    slope = 0.6 * np.sin(2 * np.pi * 4 * u)
    n = np.stack([slope, np.zeros(w), np.ones(w)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rgb = np.round((n * 0.5 + 0.5) * 255).astype(np.uint8)
    img = np.broadcast_to(rgb[None, :, :], (w, w, 3))
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, w))
        f.write(np.ascontiguousarray(img).tobytes())


def scenes(out):
    d = os.path.join(out, "scenes")
    os.makedirs(d, exist_ok=True)
    p = d.replace(chr(92), "/")
    uv_sphere(os.path.join(d, "sphere.obj"))
    uv_sphere(os.path.join(d, "tilted.obj"), tilt=0.7)
    ripple_map(os.path.join(d, "ripple.ppm"))
    cam = 'camera "c" { eye 0 1.2 4  look_at 0 0.6 0  up 0 1 0  fov_y 45  film { res 96 72 } }\n'
    room = ('quad { origin -2 0 -2  u 0 0 4  v 4 0 0  material white }\n'
            'quad { origin -2 0 -2  u 4 0 0  v 0 3 0  material white }\n'
            'quad { origin -2 0 -2  u 0 3 0  v 0 0 4  material red }\n'
            'quad { origin 2 0 -2  u 0 0 4  v 0 3 0  material green }\n')
    mats = ('material "white" { type diffuse reflect 0.7 }\n'
            'material "red"   { type diffuse reflect rgb 0.7 0.1 0.1 }\n'
            'material "green" { type diffuse reflect rgb 0.1 0.7 0.1 }\n')
    lamp = 'light area { origin -0.4 2.9 -0.4  u 0.8 0 0  v 0 0 0.8  normal 0 -1 0  spd preset:bb6500  power 60 }\n'
    text = {
        "flat": "scene { units meters }\n" + mats + (
            'material "gloss" { type glossy reflect 0.8  roughness 0.2 }\n'
            'material "mirror" { type mirror reflect 0.9 }\n'
            'material "glass" { type dielectric ior glass:BK7 }\n'
            'material "trans" { type translucent reflect 0.3  transmit 0.4 }\n'
            'material "mixed" { type mix  layer "white" 0.5  layer "gloss" 0.5 }\n'
            'sphere { center -1 0.4 -0.5  radius 0.4  material gloss }\n'
            'sphere { center 0 0.4 0  radius 0.4  material glass }\n'
            'sphere { center 1 0.4 -0.5  radius 0.4  material mirror }\n'
            'sphere { center 0.6 0.25 0.8  radius 0.25  material mixed }\n'
            'quad { origin -1.4 0 0.6  u 0.6 0 0  v 0 1 0  material trans }\n') + room + lamp + cam,
        "mapped": "scene { units meters }\n" + mats + (
            'texture "rip" { file "%s/ripple.ppm"  encoding linear  filter bilinear  wrap repeat }\n'
            'material "wall" { type diffuse reflect 0.7  normal_map texture:rip }\n'
            'material "panel" { type translucent reflect 0.3  transmit 0.4  normal_map texture:rip }\n'
            'quad { origin -1.5 0.1 -1.9  u 3 0 0  v 0 2.5 0  material wall }\n'
            'quad { origin -0.5 0 0  u 1 0 0.3  v 0 1.2 0  material panel }\n'
            'light area { origin -1.9 0.2 -1.5  u 0 0 0.6  v 0 2.4 0  normal 1 0 0.2  spd preset:bb6500  power 40 }\n'
            % p) + room + cam,
        "smooth": "scene { units meters }\n" + mats + (
            'material "clay" { type diffuse reflect 0.7 }\n'
            'material "gloss" { type glossy reflect 0.8  roughness 0.3 }\n'
            'mesh_asset "ball" { file "%s/sphere.obj"  material gloss }\n'
            'mesh_asset "dome" { file "%s/tilted.obj"  material clay }\n'
            'mesh_instance { of "ball"  scale 0.45  translate -0.8 0.45 0 }\n'
            'mesh_instance { of "dome"  scale 0.9 0.09 0.9  translate 0.7 0.8 0 }\n'
            'quad { origin -2 0 -2  u 0 0 4  v 4 0 0  material white }\n'
            'light area { origin -0.4 2.9 -0.4  u 0.8 0 0  v 0 0 0.8  normal 0 -1 0  spd preset:bb6500  power 60 }\n'
            'light area { origin 0.4 0.3 -0.3  u 0 0 0.6  v 0.6 0 0  normal 0 1 0  spd preset:bb6500  power 20 }\n'
            % (p, p)) + cam,
        "shapes": "scene { units meters }\n" + mats + (
            'pattern "stripes" { expr "step(0.5, fract(4*y))" }\n'
            'material "tube" { type diffuse reflect rgb 0.8 0.6 0.2 }\n'
            'material "iso" { type mix  layer "white" 0.5  layer "red" 0.5  weight_map pattern:stripes }\n'
            'curve { material tube  basis linear  radius 0.06  point -1.2 0.1 0  point -0.6 1.2 -0.4  point 0 0.3 -0.8 }\n'
            'curve { material tube  basis linear  radius 0.04  point 0.2 0.1 0.6  point 0.8 1.0 0.2 }\n'
            'isosurface { material iso  sphere { center 0.9 0.5 -0.6  radius 0.45 } }\n') + room + lamp + cam,
        "coated": "scene { units meters }\n" + mats + (
            'material "gloss" { type glossy reflect 0.8  roughness 0.25 }\n'
            'material "paint" { type layered  ior 1.5  coat { roughness 0.2 }  layer "red" 1.0 }\n'
            'material "film"  { type layered  ior 1.5  coat { reflectance thinfilm  film_ior 1.33'
            '  film_thickness 380  roughness 0.1 }  layer "gloss" 1.0 }\n'
            'material "manual" { type layered  ior 1.5  coat { reflectance manual  specular 0.3'
            '  roughness 0.3 }  layer "white" 1.0 }\n'
            'material "stoch" { type layered  ior 1.5  coat { scatter stochastic  roughness 0.05 }'
            '  layer "gloss" 1.0 }\n'
            'sphere { center -1.1 0.4 -0.4  radius 0.4  material paint }\n'
            'sphere { center -0.2 0.4 -0.6  radius 0.4  material film }\n'
            'sphere { center 0.7 0.4 -0.4  radius 0.4  material manual }\n'
            'sphere { center 0.3 0.3 0.6  radius 0.3  material stoch }\n') + room + lamp + cam,
        "fog": (
            'scene { units meters  spectral 360 830 1 }\n'
            'material "grey" { type diffuse reflect 0.6 }\n'
            'quad { origin 0 0 0   u 1 0 0   v 0 0 1   material grey }\n'
            'quad { origin 0 1 0   u 0 0 1   v 1 0 0   material grey }\n'
            'quad { origin 0 0 0   u 0 1 0   v 1 0 0   material grey }\n'
            'quad { origin 0 0 0   u 0 0 1   v 0 1 0   material grey }\n'
            'quad { origin 1 0 0   u 0 1 0   v 0 0 1   material grey }\n'
            'medium { sigma_a rgb 0.15 0.45 0.9  sigma_s 0.5  g 0.0  bounds { min 0 0 0  max 1 1 1 }\n'
            '  density "0.4 + 0.6*saturate(1.2 - 2.0*sqrt((x-0.5)^2 + (y-0.5)^2 + (z-0.5)^2))" }\n'
            'light area { origin 0.35 0.999 0.35  u 0.3 0 0  v 0 0 0.3  normal 0 -1 0  spd preset:bb6500 }\n'
            'camera "cam" { eye 0.5 0.5 2.7  look_at 0.5 0.5 0.5  up 0 1 0  fov_y 40  film { res 32 32 } }\n'),
        "motion": "scene { units meters  motion_interval -0.5 0.5 }\n" + mats + (
            'pattern "stripes" { expr "step(0.5, fract(6*x))" }\n'
            'material "striped" { type mix  layer "white" 0.5  layer "red" 0.5  weight_map pattern:stripes }\n'
            'material "gloss" { type glossy reflect 0.8  roughness 0.2 }\n'
            'mesh_asset "ball" { file "%s/sphere.obj"  material gloss }\n'
            'group { motion { key { translate -0.5 0 0 }  key { translate 0.5 0.2 0  rotate 0 40 0  scale 1.25 } }\n'
            '  sphere { center -0.8 0.4 -0.4  radius 0.35  material gloss }\n'
            '  quad { origin -0.2 0.1 -0.6  u 0.7 0 0  v 0 0.7 0  material striped }\n'
            '  mesh_instance { of "ball"  scale 0.3  translate 0.9 0.4 0.2 }\n'
            '  light area { origin -0.3 2.4 -0.3  u 0.6 0 0  v 0 0 0.6  normal 0 -1 0  spd preset:bb6500'
            '  power 30 } }\n'
            'mesh "bend" { file "%s/sphere.obj"  translate 0 0.3 0.8  scale 0.25  material striped\n'
            '  deform falloff { handle { at 1 0 0  radius 0.9'
            '  motion { key { to 1 0 0 }  key { to 1 0.3 0 }  key { to 1 0.6 0 } } } } }\n'
            % (p, p)) + room + lamp + cam.replace("fov_y 45", "fov_y 45  shutter_open -0.5  shutter_close 0.5"),
    }
    paths = {}
    for name, t in text.items():
        paths[name] = os.path.join(d, name + ".ftsl")
        write(paths[name], t)
    return paths


def with_rtcores(args, rt):
    """A case's arguments `args`, a GPU case's -rtcores set to `rt` (None: the case's own)."""
    if rt is None or "-device" not in args or args[args.index("-device") + 1] != "gpu":
        return args
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
        elif x == "-rtcores":
            skip = True
        else:
            out.append(x)
    return out + ["-rtcores", rt]


DEVICES = ("cpu", "gpu")   # the cases' devices to run (--devices)


def device_of(case):
    """The device a case's arguments render on: its `-device`, which every case names (checked by cases_without_device,
    so that no case is left out of every selection)."""
    return case[case.index("-device") + 1] if "-device" in case else None


def cases_without_device():
    """The cases ("<scene> <tag>") that name no `-device cpu` or `-device gpu`: cases() selects by it, so such a case
    would run under no --devices and vanish from the comparison. Empty when every case names one."""
    return ["%s %s" % (name, tag) for name, modes in [("(the default)", MODES)] + sorted(SCENE_MODES.items())
            for tag, case in modes if device_of(case) not in ("cpu", "gpu")]


def cases(name):
    """Scene `name`'s cases (tag, ftrace arguments), those whose device (device_of) is in DEVICES."""
    return [(tag, case) for tag, case in SCENE_MODES.get(name, MODES) if device_of(case) in DEVICES]


def render_all(exe, out, label, paths, log, rtcores=None):
    dest = os.path.join(out, label)
    os.makedirs(dest, exist_ok=True)
    ok = True
    for name, scene in paths.items():
        for tag, case in cases(name):
            args = with_rtcores(case, rtcores)
            png = os.path.join(dest, "%s_%s.png" % (name, tag))
            for stale in (png, png[:-4] + ".pfm"):
                if os.path.exists(stale):
                    os.remove(stale)
            cmd = [exe, "-in", scene, "-hdr", "-no-meter", "-seed", "7", "-o", png] + args
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
                log("  %s %s: render failed (exit %d)%s%s" % (name, tag, r.returncode, NL,
                                                             (r.stdout + r.stderr)[-500:]))
                ok = False
    return ok


def expected(paths):
    """The images render_all makes of the scenes `paths` names, in order, each with its case: (file, tag, arguments)."""
    return [("%s_%s.pfm" % (name, tag), tag, case) for name in sorted(paths) for tag, case in cases(name)]


def compare(out, a, b, tol, log, paths):
    """Compares the images of the scenes `paths` names under labels a and b, and only those: a label's
    directory may still hold another selection's images from an earlier run."""
    da, db = os.path.join(out, a), os.path.join(out, b)
    ok = True
    for n, tag, case in expected(paths):
        pa, pb = os.path.join(da, n), os.path.join(db, n)
        missing = [lab for lab, f in ((a, pa), (b, pb)) if not os.path.exists(f)]
        if missing:
            log("  %-22s missing under %s FAIL" % (n[:-4], " and ".join(missing)))
            ok = False
            continue
        # The PNG beside the PFM: the tone map's output, which an identical PFM must give byte for byte.
        qa, qb = pa[:-4] + ".png", pb[:-4] + ".png"
        png_same = (os.path.exists(qa) and os.path.exists(qb) and
                    open(qa, "rb").read() == open(qb, "rb").read())
        if open(pa, "rb").read() == open(pb, "rb").read():
            if png_same:
                log("  %-22s identical, the PNG too" % n[:-4])
            else:
                log("  %-22s identical, but the PNG differs FAIL" % n[:-4])
                ok = False
            continue
        x, y = read_pfm(pa, top_down=False), read_pfm(pb, top_down=False)
        if x.shape != y.shape:
            log("  %-22s differs in size FAIL" % n[:-4])
            ok = False
            continue
        px = np.any(x != y, axis=-1)
        rel = float((np.abs(y - x) / np.maximum(np.abs(x), 1e-6)).max())
        mean = (y.sum() - x.sum()) / max(abs(x.sum()), 1e-30)
        allowed = max(tol if device_of(case) == "gpu" else 0.0,
                      NONDET_CASE.get(n[:-4], NONDET_FLOOR.get(tag, 0.0)))
        if rel <= allowed:
            log("  %-22s within %.0e: %d of %d pixels, largest change %.3g of the pixel; the PNG %s"
                % (n[:-4], allowed, int(px.sum()), px.size, rel, "identical" if png_same else "differs"))
            continue
        ok = False
        log("  %-22s differs: %d of %d pixels, largest change %.3g of the pixel, mean %+.3f%% FAIL"
            % (n[:-4], int(px.sum()), px.size, rel, 100.0 * mean))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("what", choices=["run", "render", "compare"])
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_bitid"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--before")
    ap.add_argument("--after", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--tol", type=float, default=0.0)
    ap.add_argument("--scenes", default="", help="comma-separated scene names: only these")
    ap.add_argument("--rtcores", choices=["auto", "on", "off"], help="every GPU case's -rtcores")
    ap.add_argument("--devices", default="cpu,gpu",
                    help="comma-separated devices whose cases run (cpu, gpu): one half, when the other is busy")
    a = ap.parse_args()
    global DEVICES
    DEVICES = tuple(x for x in a.devices.split(",") if x)
    if not DEVICES or any(x not in ("cpu", "gpu") for x in DEVICES):
        ap.error("--devices takes cpu, gpu or cpu,gpu")
    unnamed = cases_without_device()
    if unnamed:
        ap.error("these cases name no -device cpu or gpu, so no --devices would run them: " + ", ".join(unnamed))
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)

    def log(s):
        print(s, flush=True)
    paths = scenes(out)
    if a.scenes:
        want = a.scenes.split(",")
        unknown = [w for w in want if w not in paths]
        if unknown:
            ap.error("no such scene: " + ", ".join(unknown))
        paths = {k: v for k, v in paths.items() if k in want}
    if a.what == "render":
        if len(a.labels) != 1:
            ap.error("render takes one label")
        ok = render_all(os.path.abspath(a.exe), out, a.labels[0], paths, log, a.rtcores)
    elif a.what == "compare":
        if len(a.labels) != 2:
            ap.error("compare takes two labels")
        ok = compare(out, a.labels[0], a.labels[1], a.tol, log, paths)
    else:
        if not a.before:
            ap.error("run needs --before <the old ftrace.exe>")
        ok = render_all(os.path.abspath(a.before), out, "before", paths, log, a.rtcores)
        ok &= render_all(os.path.abspath(a.before), out, "before_again", paths, log, a.rtcores)
        log("determinism (the old build against itself):")
        det = compare(out, "before", "before_again", 0.0, log, paths)
        if not det:
            log("  a case above is not deterministic: its comparison below proves nothing")
        ok &= render_all(os.path.abspath(a.after), out, "after", paths, log, a.rtcores)
        log("the new build against the old:")
        ok &= compare(out, "before", "after", a.tol, log, paths) and det
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
