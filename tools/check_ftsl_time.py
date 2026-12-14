"""FTSL-TIME 36a: the frame's time `t` in field and pattern expressions.

    python tools/check_ftsl_time.py [--exe ftrace.exe] [--before scraps/ftrace_before.exe]
                                    [--out png/check_ftsl_time] [--devices cpu,gpu] [--modes R,M,B,J,D,A]
                                    [--checks 1,3,4,...]

A scene reads `t` (seconds) in an isosurface's `function`, a pattern and the material slot that takes it,
and a medium's density. Its frame at time T must render exactly as the same scene with `t` written in as the
literal T -- the property the time programs exist for (pattern.h PatTimeScope): every frame here is held to
that, byte for byte in the HDR output.

  1. field: an isosurface (glass, no `max_gradient`, so its Lipschitz bound is estimated a frame) whose
     field reads `t` through several sub-expressions, flown as a 4-frame camera_curve at 3 fps in ONE
     process (`-camera fly`): frame i equals the literal scene's frame i (t -> i/3). In each mode and on
     each device of --modes / --devices; and frame 1 differs from the scene at t = 0 seen by the same
     camera (it animates).
  2. the same frames rendered one invocation each (`-camera flyNNN`) equal them too.
  3. a still camera at `-at 1.25` equals the literal scene at 1.25, and without -at the literal at 0.
  4. a pattern (a mix's weight_map) and a medium's density (bounded, its majorant estimated) reading `t`:
     the flight's frames animate and equal their literals (modes R, B, M with -beams).
  5. a flight whose scene reads no `t` says so, and still shares its light side: one mode-M map and one
     model-B flight for all four frames -- where the scene reading `t` builds one a frame, and says that.
  6. record tracks: `fov_from zoom.fov` (the default driver, `progress`) equals the `fov_at 0 60 fov_at 1 30`
     track frame for frame; `zoom.fov(progress*progress)` equals what --before rendered for `zoom.fov(t*t)`,
     and the default driver what --before rendered for it (both skipped without --before); and `t` in a
     driver is refused, the message naming `progress`.

The review of 0.479.x (1ed27f2..095063f) added, each failing on the build before its fix:

  7. -radcache (mode R, CPU) carries no cells across times: the flight's frames equal each frame alone.
  8. the exposure meter (mode M, a path with exposure_lock) meters each frame at its own time -- its own
     photon map, its camera starting in the solids around it then (a water blob that grows over the eye)
     -- on the CPU, and on the GPU as batched runs of one time each: every frame's anchor equals the
     literal scene's for that frame, and the lock their mean.
  9. the aimed sun's targets are built once a scene, not once a frame (mode D), and frame 1 still equals
     its literal.
 10. a pattern and a material reading `t` that nothing rendered uses leave the scene still: a path with no
     fps renders, and the log says the scene reads no `t`.
 11. the log names what reads `t`: a material's roughness pattern, a material's record driver.
 12. a medium whose index is uniform but reads `t` (`ior "1.3 + 0.1*t"`) bends nothing, as its literal
     does: the frames equal their literals, and an index-only change remakes no majorant.
 13. -savemap in a flight at several times is refused before the meter runs.
 14. a checkpoint saved at one -at is refused at another (and resumed at its own).
 15. a photon map saved at one -at is refused at another (and loaded at its own).
 16. an exposure_lock frame that has no time (a path with no fps) refuses the run.
 17. the -raster preview draws each frame at its own time: frame i equals the literal scene's frame i.
 18. -roi-mask at a path frame reads the scene at that frame's time.
 19. -beams in a flight at several times warns that the scene reads `t`, not about shutters.
 20. mode J's auto epochs price a light side by the frames that keep it: fewer realizations a frame for a
     flight at several times than for one sharing its light side.
 21. (GPU) OptiX's acceleration structures are built once for a flight at several times, not a frame.

The review of 0.480.0 (095063f..2779d89) added, each failing on 0.480.0 (22 on a build whose uniform-index
test is 0.479.1's, a lone literal):

 22. a medium whose index is an expression of literals (`ior "4/3"`) bends nothing: it renders exactly as
     the lone literal of its value, and to noise as the same index written to read the point (`4/3 + 0*x`,
     which bends, as `4/3` did until 0.480.0) -- the same mean, a straight path.
 23. an index stripped for a mode that cannot render it (`-on-unsupported strip`) reads `t` no longer: a
     scene whose only reader it was renders a path with no fps, reading no `t`.
 24. a raster preview whose scene reads `t` only in a pattern polygonises once, and each frame still
     equals the literal scene's flight's.
 25. -beams over flights apart by their shutters, where another camera shares each one's time, warns about
     shutters, not times.
 26. -checkbeamorder refuses a count too small to test, and passes at the smallest it takes.
 27. mode J: the last of two cameras at one time renders the realizations the first kept.

GPU modes M and J sum through atomics, so two renders of one scene differ in the last bits: those cases are
held to check_bitid's floors (NONDET_FLOOR), and everything else to identity. (GPU mode M with -beams kept a
different beam map each run until 0.479.1 -- known-issues GPU-M-BEAMS-NONDET, which this check found.)
Renders are headless (-hdr -seed 7, -no-meter but where a check meters). Exits 0 when every check passes, 1
otherwise.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image
from pfm import read_pfm  # noqa: E402
from check_bitid import NONDET_FLOOR  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
FPS = 3
NFRAMES = 4
# (mode, device, arguments).
MODES = {
    ("R", "cpu"): ["-mode", "R", "-spp", "4"],
    ("R", "gpu"): ["-mode", "R", "-spp", "8"],
    ("M", "cpu"): ["-mode", "M", "-n", "200000", "-spp", "2"],
    ("M", "gpu"): ["-mode", "M", "-n", "200000", "-spp", "2"],
    ("B", "cpu"): ["-mode", "B", "-n", "200000"],
    ("B", "gpu"): ["-mode", "B", "-n", "1000000"],
    ("J", "cpu"): ["-mode", "J", "-spp", "1"],
    ("J", "gpu"): ["-mode", "J", "-spp", "2"],
    ("D", "cpu"): ["-mode", "D", "-spp", "2"],
    ("D", "gpu"): ["-mode", "D", "-spp", "4"],
    ("A", "cpu"): ["-mode", "A", "-n", "200000"],
    ("A", "gpu"): ["-mode", "A", "-n", "1000000"],
}


def floor_of(mode, dev):
    """The difference two renders of one scene may show (check_bitid's NONDET_FLOOR): 0 but where the
    device sums through atomics."""
    return NONDET_FLOOR.get("%s_%s" % (mode, dev), 0.0)


# ---- scenes ------------------------------------------------------------------------------------------
# {T} is the time: `t` in the scene that reads it, a literal in its twin.
ROOM = (
    'material "white" { type diffuse reflect 0.7 }\n'
    'material "red"   { type diffuse reflect rgb 0.7 0.12 0.1 }\n'
    'material "green" { type diffuse reflect rgb 0.12 0.6 0.15 }\n'
    'quad { origin -1 0 -1  u 0 0 2  v 2 0 0  material white }\n'
    'quad { origin -1 0 -1  u 2 0 0  v 0 1.6 0  material white }\n'
    'quad { origin -1 0 -1  u 0 1.6 0  v 0 0 2  material red }\n'
    'quad { origin 1 0 -1  u 0 0 2  v 0 1.6 0  material green }\n'
    'light area { origin -0.25 1.59 -0.25  u 0.5 0 0  v 0 0 0.5  normal 0 -1 0  spd preset:bb6500  power 40 }\n')
# The room with its light unrated: a scene rated in watts is exposed absolutely and never metered.
ROOM_REL = ROOM.replace("  power 40", "")
assert ROOM_REL != ROOM


def cams(lock="", fps=True):
    """The flight `fly` (frames i at i / FPS, unless `fps` is False) and the still camera `still`; `lock`
    is the path's exposure_lock selector ("" for none)."""
    return ('camera_curve "fly" {\n'
            '    point -0.5 0.7 2.4\n    point 0 0.6 2.2\n    point 0.5 0.7 2.4\n'
            '    up 0 1 0  frames %d%s\n    look_at 0 0.35 0\n    film { res 64 48 }\n%s}\n'
            % (NFRAMES, ("  fps %d" % FPS) if fps else "", ("    exposure_lock %s\n" % lock) if lock else "")
            + 'camera "still" { eye 0.2 0.6 2.3  look_at 0 0.35 0  up 0 1 0  fov_y 40  film { res 64 48 } }\n')


CAMS = cams()
FIELD_BODY = (
    'scene { units meters }\n' + ROOM +
    'material "glass" { type dielectric ior glass:BK7 }\n'
    # Several sub-expressions of `t`: a phase, a nested sin, a threshold -- each one time program.
    'isosurface "gem" {\n'
    '    function { expr "sin(9*x + 2*pi*{T}/6)*cos(9*y) + sin(9*y)*cos(9*z + 0.7*sin({T})) + '
    'sin(9*z)*cos(9*x) - 0.3*cos(1.3*{T})" }\n'
    '    contained_by { min -0.3 0.05 -0.3  max 0.3 0.65 0.3 }\n'
    '    material glass\n}\n')
FIELD = FIELD_BODY + CAMS
PATTERN_SURF = (
    'scene { units meters }\n' + ROOM +
    'pattern "wave" { expr "0.5 + 0.5*sin(12*x + 2*pi*{T}/1.5)" }\n'
    'material "bands" { type mix  layer "white" 0.5  layer "red" 0.5  weight_map pattern:wave }\n'
    'sphere { center 0 0.3 0  radius 0.3  material bands }\n'
    'quad { origin -0.9 0.01 -0.9  u 0 0 1.8  v 1.8 0 0  material bands }\n')
PATTERN = (
    PATTERN_SURF +
    'medium { sigma_a 0.08  sigma_s 1.2  g 0.2  bounds { min -0.9 0.6 -0.9  max 0.9 1.4 0.9 }\n'
    '  density "0.2 + 0.8*saturate(0.5 + 0.5*sin(7*x + 3*{T}))" }\n' + CAMS)
# A blob of tinted water in front of the room that grows over the flight's eyes: none is inside it at
# t = 0, frames 1 to 3 are at their own times -- where a camera that did not know it started in the water
# would see the room untinted on its way out.
METER = (
    'scene { units meters }\n' + ROOM_REL +
    'material "water" { type dielectric ior 1.33  absorb rgb 3 1 0.3 }\n'
    'sphere { center 0 0.3 0  radius 0.3  material white }\n'
    'isosurface "blob" {\n'
    '    function { expr "sqrt(x*x + (y-0.65)*(y-0.65) + (z-2.3)*(z-2.3)) - (0.05 + 0.6*{T})" }\n'
    '    contained_by { min -0.7 -0.05 1.6  max 0.7 1.35 3.0 }\n'
    '    material water\n}\n' + cams(lock="on"))
SUN = (FIELD_BODY + 'light sun { dir -0.2 0.9 0.3  angle 0.53  spd blackbody 5800 }\n' + CAMS)
# Reads `t` only where nothing rendered looks: a pattern no slot takes, and a material no surface shows.
UNUSED = (
    FIELD_BODY.replace("{T}", "(0.0)") +
    'pattern "spare" { expr "0.5 + 0.5*sin(t)" }\n'
    'pattern "spare2" { expr "0.5 + 0.5*cos(3*t)" }\n'
    'material "unused" { type mix  layer "white" 0.5  layer "red" 0.5  weight_map pattern:spare2 }\n'
    + cams(fps=False))
REPORT = (
    'scene { units meters }\n' + ROOM +
    'pattern "rough" { expr "0.3+0.1*sin(t)" }\n'
    'material "gloss" { type glossy  reflect 0.7  roughness pattern:rough }\n'
    'sweeper = range 0-1 [\n    roughness  0.02  0.9\n    interp     smooth\n]\n'
    'material "sweep" { type glossy  from sweeper(0.5+0.5*sin(2*t)) }\n'
    'sphere { center -0.4 0.25 0  radius 0.2  material gloss }\n'
    'sphere { center 0.4 0.25 0  radius 0.2  material sweep }\n' + CAMS)
# A bounded haze whose index is one value everywhere, at any time: {IOR} its program.
GRIN = (
    'scene { units meters }\n' + ROOM +
    'medium { bounds { center 0 0.45 0  radius 0.3 }  sigma_t 2.0  albedo 0.9  g 0.0\n'
    '  density "0.5 + 0.5*noise(6*x, 6*y, 6*z)"  ior "{IOR}" }\n' + CAMS)
NOTIME = (
    FIELD_BODY.replace(ROOM, ROOM_REL) +
    'camera_curve "other" {\n    point -0.4 0.8 2.0\n    point 0.4 0.8 2.0\n    up 0 1 0  frames 2\n'
    '    look_at 0 0.35 0\n    film { res 64 48 }\n}\n' + cams(lock='camera "other1"'))
# A homogeneous haze with an index {IOR}, seen by the still camera.
HAZE = (
    'scene { units meters }\n' + ROOM +
    'sphere { center 0.45 0.25 -0.2  radius 0.25  material red }\n'
    'medium { bounds { center -0.1 0.45 0  radius 0.35 }  sigma_t 2.0  albedo 0.9  g 0.0  ior "{IOR}" }\n'
    + CAMS)
# The scene's only reader of `t` an index a mode that renders no GRIN strips; its path has no fps.
STRIPPED = (
    'scene { units meters }\n' + ROOM +
    'medium { bounds { center 0 0.45 0  radius 0.3 }  sigma_t 2.0  albedo 0.9  g 0.0\n'
    '  ior "1.3 + 0.1*sin(4*x + t)" }\n' + cams(fps=False))
# Two flights at the same two times, with shutters of their own over a moving path.
SHUTTERS = (
    PATTERN.replace(CAMS, "") +
    'camera_curve "fly" {\n    point -0.5 0.7 2.4\n    point 0.5 0.7 2.4\n    up 0 1 0  frames 2  fps %d\n'
    '    look_at 0 0.35 0\n    film { res 64 48 }\n    shutter_open -0.25  shutter_close 0.25\n}\n'
    'camera_curve "other" {\n    point -0.4 0.8 2.2\n    point 0.4 0.8 2.2\n    up 0 1 0  frames 2  fps %d\n'
    '    look_at 0 0.35 0\n    film { res 64 48 }\n    shutter_open 0  shutter_close 0.5\n}\n' % (FPS, FPS))
# Two still cameras, so at one time.
TWO_STILLS = (
    PATTERN.replace(CAMS, "") +
    'camera "still" { eye 0.2 0.6 2.3  look_at 0 0.35 0  up 0 1 0  fov_y 40  film { res 64 48 } }\n'
    'camera "still2" { eye -0.3 0.7 2.2  look_at 0 0.35 0  up 0 1 0  fov_y 40  film { res 64 48 } }\n')


def literal(v):
    """`v` written so the loader reads back exactly the double the flight computes (i / fps)."""
    return "(%r)" % float(v)


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


class Checker:
    def __init__(self, exe, out):
        self.exe, self.out = exe, out
        self.fails, self.passes = [], 0

    def log(self, s):
        print(s, flush=True)

    def check(self, ok, what):
        if ok:
            self.passes += 1
            self.log("  ok    " + what)
        else:
            self.fails.append(what)
            self.log("  FAIL  " + what)
        return ok

    def run(self, args, exe=None, env=None):
        """ftrace with `args`: (exit code, stdout+stderr)."""
        cmd = [exe or self.exe] + args
        e = None
        if env:
            e = dict(os.environ)
            e.update(env)
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT, env=e)
        return r.returncode, r.stdout + r.stderr

    def render(self, scene, out_png, args, camera, extra=(), exe=None, meter=False, fresh=True, env=None):
        """Render `camera` of `scene` into `out_png` (-hdr): (exit code, log). `meter`: run the exposure
        meter; `fresh`: first delete what an earlier run left (not for a -resume or -loadmap)."""
        if fresh:
            # The image and what -hdr writes beside it, and a flight's frames, in its own directory
            # (<stem>_<path>/). Not the .ftsl scenes, which share the stem's prefix.
            stem = out_png[:-4]
            stale = [f for f in glob.glob(stem + ".*") if not f.endswith(".ftsl")]
            for sub in glob.glob(stem + "_*"):
                if os.path.isdir(sub):
                    stale += glob.glob(os.path.join(sub, "*"))
            for f in stale:
                if os.path.isfile(f):
                    os.remove(f)
        cmd = (["-in", scene, "-hdr"] + ([] if meter else ["-no-meter"]) +
               ["-seed", "7", "-o", out_png, "-camera", camera] + list(args) + list(extra))
        return self.run(cmd, exe, env)


def same(pa, pb, floor):
    """Whether two PFMs agree: byte for byte, or (floor > 0) within `floor` of a pixel. (ok, how)."""
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return False, "missing %s" % (pa if not os.path.exists(pa) else pb)
    if open(pa, "rb").read() == open(pb, "rb").read():
        return True, "identical"
    x, y = read_pfm(pa, top_down=False), read_pfm(pb, top_down=False)
    if x.shape != y.shape:
        return False, "differ in size"
    rel = float((np.abs(y - x) / np.maximum(np.abs(x), 1e-6)).max())
    n = int(np.any(x != y, axis=-1).sum())
    if floor > 0 and rel <= floor:
        return True, "within %.0e (%d pixels, largest %.2g of the pixel)" % (floor, n, rel)
    return False, "differ: %d pixels, largest %.3g of the pixel" % (n, rel)


def same_png(pa, pb):
    """Whether two PNGs hold the same pixels. (ok, how)."""
    if not (os.path.exists(pa) and os.path.exists(pb)):
        return False, "missing %s" % (pa if not os.path.exists(pa) else pb)
    x = np.asarray(Image.open(pa).convert("RGB"), dtype=np.int32)
    y = np.asarray(Image.open(pb).convert("RGB"), dtype=np.int32)
    if x.shape != y.shape:
        return False, "differ in size"
    n = int(np.any(x != y, axis=-1).sum())
    return (n == 0), ("identical pixels" if n == 0 else "differ: %d pixels" % n)


def flight_frames(out_png, ext=".pfm", path="fly"):
    """The files a `-camera <path>` render into `out_png` wrote, in frame order."""
    stem = out_png[:-4]
    leaf = os.path.basename(stem)
    return sorted(glob.glob(os.path.join(stem + "_" + path, leaf + "_" + path + "*" + ext)))


def frame_names(n):
    """The frames' camera names, as the loader pads them: to the digits of the last frame's index."""
    pad = len(str(max(n - 1, 0)))
    return ["fly%0*d" % (pad, i) for i in range(n)]


def write_scenes(d, name, text):
    """The scene reading `t` and its literal twins at the flight's times: (t scene, [literal i])."""
    tscene = os.path.join(d, name + "_t.ftsl")
    write(tscene, text.replace("{T}", "t"))
    lits = []
    for i in range(NFRAMES):
        p = os.path.join(d, "%s_lit%d.ftsl" % (name, i))
        write(p, text.replace("{T}", literal(i / FPS)))
        lits.append(p)
    return tscene, lits


def check_flight(ck, name, text, cases, d, singles=True, extra=()):
    """Checks 1 and 2 (and 4's part) for scene `text`: per case, the flight in one process against the literal
    scene's frames, then (singles) each frame rendered alone against them. True when every frame matched."""
    tscene, lits = write_scenes(d, name, text)
    ok_all = True
    names = frame_names(NFRAMES)
    for (mode, dev) in cases:
        args = MODES[(mode, dev)] + ["-device", dev] + list(extra)
        floor = floor_of(mode, dev)
        tag = "%s %s %s" % (name, mode, dev)
        fl = os.path.join(d, "%s_%s_%s_flight.png" % (name, mode, dev))
        rc, out = ck.render(tscene, fl, args, "fly")
        frames = flight_frames(fl)
        if not ck.check(rc == 0 and len(frames) == NFRAMES,
                        "%s: the flight renders %d frames in one process (exit %d)%s"
                        % (tag, len(frames), rc, "" if rc == 0 else NL + out[-600:])):
            ok_all = False
            continue
        ck.check("[time] the scene reads `t`" in out and "not shared across frames" in out,
                 "%s: the flight's log says it reads `t` and shares no light side across times" % tag)
        # It animates: frame 1 differs from the scene at t = 0 through the same camera -- the camera
        # held still, so only the time moved.
        still0 = os.path.join(d, "%s_%s_%s_lit0_f1.png" % (name, mode, dev))
        rc0, out0 = ck.render(lits[0], still0, args, names[1])
        if rc0 == 0:
            moved, how = same(frames[1], still0[:-4] + ".pfm", floor)
            ck.check(not moved, "%s: frame 1 differs from the scene at t = 0 seen by the same camera "
                                "(it animates): %s" % (tag, how))
        else:
            ck.check(False, "%s: the scene at t = 0 renders through frame 1's camera (exit %d)%s"
                     % (tag, rc0, NL + out0[-600:]))
        for i in range(NFRAMES):
            lp = os.path.join(d, "%s_%s_%s_lit%d.png" % (name, mode, dev, i))
            rc2, out2 = ck.render(lits[i], lp, args, names[i])
            if rc2 != 0:
                ck.check(False, "%s: the literal scene's frame %d renders (exit %d)%s" % (tag, i, rc2, NL + out2[-600:]))
                ok_all = False
                continue
            good, how = same(frames[i], lp[:-4] + ".pfm", floor)
            ok_all &= ck.check(good, "%s: flight frame %d (t = %s) == the literal scene: %s"
                               % (tag, i, literal(i / FPS), how))
            if singles:
                sp = os.path.join(d, "%s_%s_%s_one%d.png" % (name, mode, dev, i))
                rc3, out3 = ck.render(tscene, sp, args, names[i])
                if rc3 != 0:
                    ck.check(False, "%s: frame %d alone renders (exit %d)%s" % (tag, i, rc3, NL + out3[-600:]))
                    ok_all = False
                    continue
                good, how = same(sp[:-4] + ".pfm", lp[:-4] + ".pfm", floor)
                ok_all &= ck.check(good, "%s: frame %d alone (-camera %s) == the literal scene: %s"
                                   % (tag, i, names[i], how))
    return ok_all


def check_still(ck, d, cases):
    """Check 3: the still camera at -at 1.25, and at 0 without it."""
    tscene = os.path.join(d, "field_t.ftsl")
    for at in (1.25, None):
        lit = os.path.join(d, "field_at%s.ftsl" % ("0" if at is None else "125"))
        write(lit, FIELD.replace("{T}", literal(0.0 if at is None else at)))
        for (mode, dev) in cases:
            args = MODES[(mode, dev)] + ["-device", dev]
            floor = floor_of(mode, dev)
            a = os.path.join(d, "still_%s_%s_%s_t.png" % (mode, dev, "0" if at is None else "125"))
            b = os.path.join(d, "still_%s_%s_%s_lit.png" % (mode, dev, "0" if at is None else "125"))
            extra = [] if at is None else ["-at", "1.25"]
            rc, out = ck.render(tscene, a, args, "still", extra)
            rc2, out2 = ck.render(lit, b, args, "still")
            if rc != 0 or rc2 != 0:
                ck.check(False, "still %s %s: renders (exit %d, %d)%s" % (mode, dev, rc, rc2, NL + (out + out2)[-600:]))
                continue
            good, how = same(a[:-4] + ".pfm", b[:-4] + ".pfm", floor)
            ck.check(good, "still %s %s %s == the literal scene at %s: %s"
                     % (mode, dev, "at -at 1.25" if at is not None else "without -at", "1.25" if at else "0", how))


def check_shared(ck, d, devices):
    """Check 5: a flight reading no `t` shares its light side and says so; one reading it builds one a time."""
    lit = os.path.join(d, "field_lit0.ftsl")
    tscene = os.path.join(d, "field_t.ftsl")
    for dev in devices:
        for mode, pats in (("M", [r"shared photon map \(mode M\)[^.]*?: (\d+) cameras", r"gathering (\d+) cameras"]),
                           ("B", [r"shared model-B pass: (\d+) cameras"])):
            args = MODES[(mode, dev)] + ["-device", dev]
            p = os.path.join(d, "shared_%s_%s.png" % (mode, dev))
            rc, out = ck.render(lit, p, args, "fly")
            counts = [int(x) for pat in pats for x in re.findall(pat, out)]
            ck.check(rc == 0 and "[time] the scene reads no `t`" in out,
                     "no-t flight %s %s: the log says the scene reads no `t`" % (mode, dev))
            ck.check(rc == 0 and NFRAMES in counts,
                     "no-t flight %s %s: one light side serves all %d frames (%s)" % (mode, dev, NFRAMES, counts))
            p2 = os.path.join(d, "shared_%s_%s_t.png" % (mode, dev))
            rc2, out2 = ck.render(tscene, p2, args, "fly")
            counts2 = [int(x) for pat in pats for x in re.findall(pat, out2)]
            ck.check(rc2 == 0 and NFRAMES not in counts2 and "not shared across frames" in out2,
                     "t flight %s %s: no light side serves several times (%s)" % (mode, dev, counts2))


def check_record(ck, d, before):
    """Check 6: record tracks under `progress`."""
    rec = open(os.path.join(ROOT, "scenes", "_cam5b_rec.ftsl"), encoding="utf-8").read()
    trk = os.path.join(ROOT, "scenes", "_cam5b_trk.ftsl")
    base = ["-mode", "R", "-spp", "2", "-device", "cpu"]
    a = os.path.join(d, "rec_default.png")
    b = os.path.join(d, "rec_track.png")
    rec_path = os.path.join(d, "rec_default.ftsl")
    write(rec_path, rec)
    rc, out = ck.render(rec_path, a, base, "flyrec")
    rc2, out2 = ck.render(trk, b, base, "flytrk")
    fa = sorted(glob.glob(os.path.join(a[:-4] + "_flyrec", "*.pfm")))
    fb = sorted(glob.glob(os.path.join(b[:-4] + "_flytrk", "*.pfm")))
    if ck.check(rc == 0 and rc2 == 0 and len(fa) == 5 and len(fb) == 5,
                "record track: both flights render 5 frames (exit %d, %d)%s" % (rc, rc2, "" if rc == 0 and rc2 == 0
                                                                               else NL + (out + out2)[-600:])):
        for i in range(5):
            good, how = same(fa[i], fb[i], 0.0)
            ck.check(good, "record track: `fov_from zoom.fov` frame %d == `fov_at 0 60 fov_at 1 30`: %s" % (i, how))
    # `t` in a driver: refused, naming `progress`.
    tt = rec.replace("fov_from zoom.fov ", "fov_from zoom.fov(t*t) ")
    if tt == rec:
        ck.check(False, "record track: could not write the t*t variant")
        return
    pp = rec.replace("fov_from zoom.fov ", "fov_from zoom.fov(progress*progress) ")
    tt_path, pp_path = os.path.join(d, "rec_tt.ftsl"), os.path.join(d, "rec_pp.ftsl")
    write(tt_path, tt)
    write(pp_path, pp)
    rc, out = ck.run([tt_path, "-parseonly"])
    ck.check(rc != 0 and "progress" in out and "seconds" in out,
             "record track: `t` in a driver is refused, the message naming `progress`%s"
             % ("" if rc != 0 else " (it loaded)"))
    c = os.path.join(d, "rec_pp.png")
    rc, out = ck.render(pp_path, c, base, "flyrec")
    fc = sorted(glob.glob(os.path.join(c[:-4] + "_flyrec", "*.pfm")))
    ck.check(rc == 0 and len(fc) == 5, "record track: `zoom.fov(progress*progress)` renders (exit %d)%s"
             % (rc, "" if rc == 0 else NL + out[-400:]))
    if not before:
        ck.log("  skip  record track against the old build: no --before")
        return
    e = os.path.join(d, "rec_tt_before.png")
    rc, out = ck.render(tt_path, e, base, "flyrec", exe=before)
    fe = sorted(glob.glob(os.path.join(e[:-4] + "_flyrec", "*.pfm")))
    if ck.check(rc == 0 and len(fe) == 5 and len(fc) == 5, "record track: --before renders `zoom.fov(t*t)` (exit %d)" % rc):
        for i in range(5):
            good, how = same(fc[i], fe[i], 0.0)
            ck.check(good, "record track: frame %d of `progress*progress` == --before's `t*t`: %s" % (i, how))
    g = os.path.join(d, "rec_default_before.png")
    rc, out = ck.render(rec_path, g, base, "flyrec", exe=before)
    fg = sorted(glob.glob(os.path.join(g[:-4] + "_flyrec", "*.pfm")))
    if ck.check(rc == 0 and len(fg) == 5, "record track: --before renders the default driver (exit %d)" % rc):
        for i in range(5):
            good, how = same(fa[i], fg[i], 0.0) if i < len(fa) else (False, "missing")
            ck.check(good, "record track: default driver frame %d == --before's: %s" % (i, how))


# ---- the review's checks -------------------------------------------------------------------------------

def tail(out, n=600):
    return NL + out[-n:]


def check_radcache(ck, d):
    """Check 7: -radcache keeps no cell of one time for another. The cache's cell is fixed (-radcache-cell),
    so only the scene's time tells the frames apart: frame i of the flight equals frame i alone, which starts
    its cache afresh."""
    tscene, _ = write_scenes(d, "radc", PATTERN_SURF + CAMS)
    # Coarse cells believed early, so some answer within a frame of 64x48 (0.479.1, carrying the table:
    # frame 1 differed in some 20 pixels).
    args = ["-mode", "R", "-spp", "32", "-device", "cpu", "-radcache", "-radcache-cell", "0.5",
            "-radcache-tol", "0.6", "-radcache-samples", "2"]
    fl = os.path.join(d, "radc_flight.png")
    rc, out = ck.render(tscene, fl, args, "fly")
    frames = flight_frames(fl)
    if not ck.check(rc == 0 and len(frames) == NFRAMES, "radcache: the flight renders (exit %d)%s"
                    % (rc, "" if rc == 0 else tail(out))):
        return
    names = frame_names(NFRAMES)
    for i in range(NFRAMES):
        sp = os.path.join(d, "radc_one%d.png" % i)
        rc2, out2 = ck.render(tscene, sp, args, names[i])
        if rc2 != 0:
            ck.check(False, "radcache: frame %d alone renders (exit %d)%s" % (i, rc2, tail(out2)))
            continue
        good, how = same(frames[i], sp[:-4] + ".pfm", 0.0)
        ck.check(good, "radcache: flight frame %d == frame %d alone, its cache fresh: %s" % (i, i, how))


ANCHOR_RE = re.compile(r"\[meter\] metered '([^']+)'(?: at t = ([-0-9.eE+]+) s)?: anchor ([-0-9.eE+naif]+)")
LOCK_RE = re.compile(r"\[meter\] exposure lock: group 0 meters the average of (\d+)/(\d+) frame\(s\) \(anchor ([-0-9.eE+]+)\)")


def anchors_of(out):
    """The per-frame anchors a run's meter printed: {frame name: anchor}."""
    return {m.group(1): float(m.group(3)) for m in ANCHOR_RE.finditer(out)}


def check_meter(ck, d, devices):
    """Check 8: the mode-M exposure meter of a flight at several times meters each frame at its own time:
    frame i's anchor equals frame i's in the literal scene at i / fps, and the lock is their mean. On the
    GPU the frames are metered in batched runs of one time each -- here a frame a run -- and a batched call
    sizes its gather radius from its first camera, so the literal scene meters frame i alone
    (`exposure_lock index i`), as the flight's run does."""
    tscene, _ = write_scenes(d, "meter", METER)
    lits = []
    for i in range(NFRAMES):
        p = os.path.join(d, "meter_lit%d.ftsl" % i)
        text = METER.replace("exposure_lock on", "exposure_lock index %d" % i)
        assert text != METER
        write(p, text.replace("{T}", literal(i / FPS)))
        lits.append(p)
    names = frame_names(NFRAMES)
    for dev in devices:
        args = MODES[("M", dev)] + ["-device", dev]
        floor = floor_of("M", dev)
        fl = os.path.join(d, "meter_%s_flight.png" % dev)
        rc, out = ck.render(tscene, fl, args, "fly", meter=True)
        got = anchors_of(out)
        if not ck.check(rc == 0 and len(got) == NFRAMES,
                        "meter %s: the flight meters its %d frames, each said (%d said; exit %d)%s"
                        % (dev, NFRAMES, len(got), rc, "" if rc == 0 else tail(out))):
            continue
        if dev == "gpu":
            ck.check("one map a scene time" in out and "metering on" in out,
                     "meter gpu: the frames are metered on the device, one map a scene time")
        want = []
        for i in range(NFRAMES):
            lp = os.path.join(d, "meter_%s_lit%d.png" % (dev, i))
            rc2, out2 = ck.render(lits[i], lp, args, names[i], meter=True)
            ref = anchors_of(out2)
            if rc2 != 0 or names[i] not in ref:
                ck.check(False, "meter %s: the literal scene at t = %s meters frame %d (exit %d)%s"
                         % (dev, literal(i / FPS), i, rc2, tail(out2)))
                continue
            want.append(ref[names[i]])
            a, b = got.get(names[i], float("nan")), ref[names[i]]
            rel = abs(a - b) / max(abs(b), 1e-300)
            ck.check(rel <= floor, "meter %s: frame %d's anchor %.17g == the literal scene's %.17g (%s)"
                     % (dev, i, a, b, "identical" if rel == 0 else "%.2g apart, floor %.0e" % (rel, floor)))
        m = LOCK_RE.search(out)
        if len(want) == NFRAMES and m:
            mean = sum(want) / len(want)
            lock = float(m.group(3))
            ck.check(abs(lock - mean) <= max(5e-4 * abs(mean), floor * abs(mean)),
                     "meter %s: the lock %s is the mean of the frames' own anchors, %.4g" % (dev, m.group(3), mean))
        else:
            ck.check(False, "meter %s: the lock is said and every frame's literal metered" % dev)


def check_sun(ck, d, devices):
    """Check 9: the aimed sun's targets once a scene, not once a frame; frame 1 still equals its literal."""
    tscene, lits = write_scenes(d, "sun", SUN)
    for dev in devices:
        args = MODES[("D", dev)] + ["-device", dev]
        fl = os.path.join(d, "sun_%s_flight.png" % dev)
        rc, out = ck.render(tscene, fl, args, "fly")
        frames = flight_frames(fl)
        n = out.count("[sun aim]")
        ck.check(rc == 0 and len(frames) == NFRAMES and n == 1,
                 "sun %s: a flight at %d times aims the sun once (%d '[sun aim]' lines; exit %d)%s"
                 % (dev, NFRAMES, n, rc, "" if rc == 0 else tail(out)))
        lp = os.path.join(d, "sun_%s_lit1.png" % dev)
        rc2, out2 = ck.render(lits[1], lp, args, frame_names(NFRAMES)[1])
        if rc == 0 and rc2 == 0 and len(frames) == NFRAMES:
            good, how = same(frames[1], lp[:-4] + ".pfm", floor_of("D", dev))
            ck.check(good, "sun %s: flight frame 1 == the literal scene: %s" % (dev, how))
        else:
            ck.check(False, "sun %s: the literal frame renders (exit %d)%s" % (dev, rc2, tail(out2)))


def check_unused(ck, d):
    """Check 10: what reads `t` where nothing rendered looks leaves the scene still."""
    p = os.path.join(d, "unused.ftsl")
    write(p, UNUSED)
    fl = os.path.join(d, "unused_flight.png")
    rc, out = ck.render(p, fl, ["-mode", "R", "-spp", "1", "-device", "cpu"], "fly")
    ck.check(rc == 0 and len(flight_frames(fl)) == NFRAMES and "[time] the scene reads no `t`" in out,
             "unused: a pattern and a material reading `t` that nothing shows leave a path with no fps "
             "rendering, the scene reading no `t` (exit %d)%s" % (rc, "" if rc == 0 else tail(out)))


def check_report(ck, d):
    """Check 11: the log names each place that reads `t`."""
    p = os.path.join(d, "report.ftsl")
    write(p, REPORT)
    a = os.path.join(d, "report.png")
    rc, out = ck.render(p, a, ["-mode", "R", "-spp", "1", "-device", "cpu"], "still")
    line = next((ln for ln in out.splitlines() if ln.startswith("[time] the scene reads `t`")), "")
    for what in ("material 'gloss''s roughness pattern", "material 'sweep''s roughness record driver"):
        ck.check(rc == 0 and what in line, "report: the log names %s%s"
                 % (what, "" if rc == 0 and what in line else ": " + (line or "no line") + (tail(out) if rc else "")))


def check_grin(ck, d, devices):
    """Check 12: a medium whose index is uniform but reads `t` bends nothing; its frames equal their literals
    (an index written as the number it is at i / fps), and an index-only change remakes no majorant."""
    tscene = os.path.join(d, "grin_t.ftsl")
    write(tscene, GRIN.replace("{IOR}", "1.3 + 0.1*t"))
    lits = []
    for i in range(NFRAMES):
        lp = os.path.join(d, "grin_lit%d.ftsl" % i)
        write(lp, GRIN.replace("{IOR}", literal(1.3 + 0.1 * (i / FPS))))
        lits.append(lp)
    names = frame_names(NFRAMES)
    for dev in devices:
        args = MODES[("R", dev)] + ["-device", dev]
        floor = floor_of("R", dev)
        fl = os.path.join(d, "grin_%s_flight.png" % dev)
        rc, out = ck.render(tscene, fl, args, "fly")
        frames = flight_frames(fl)
        if not ck.check(rc == 0 and len(frames) == NFRAMES, "grin %s: the flight renders (exit %d)%s"
                        % (dev, rc, "" if rc == 0 else tail(out))):
            continue
        per = [ln for ln in out.splitlines() if ln.startswith("[time] t = ")]
        ck.check(len(per) == NFRAMES - 1 and not any("majorant" in ln for ln in per),
                 "grin %s: each later frame says what it remade, no majorant among it (%s)"
                 % (dev, " | ".join(per) or "no per-frame lines"))
        ck.check("medium #0's index" in out, "grin %s: the log names the medium's index as reading `t`" % dev)
        for i in range(NFRAMES):
            lp = os.path.join(d, "grin_%s_lit%d.png" % (dev, i))
            rc2, out2 = ck.render(lits[i], lp, args, names[i])
            if rc2 != 0:
                ck.check(False, "grin %s: the literal frame %d renders (exit %d)%s" % (dev, i, rc2, tail(out2)))
                continue
            good, how = same(frames[i], lp[:-4] + ".pfm", floor)
            ck.check(good, "grin %s: flight frame %d == the literal scene (ior %s): %s"
                     % (dev, i, literal(1.3 + 0.1 * (i / FPS)), how))


def check_savemap(ck, d):
    """Check 13: -savemap in a flight at several times is refused before the meter spends anything."""
    p = os.path.join(d, "savemap_t.ftsl")
    write(p, (PATTERN_SURF.replace(ROOM, ROOM_REL) + cams(lock="on")).replace("{T}", "t"))
    pm = os.path.join(d, "savemap.pmap")
    if os.path.exists(pm):
        os.remove(pm)
    a = os.path.join(d, "savemap.png")
    rc, out = ck.render(p, a, MODES[("M", "cpu")] + ["-device", "cpu", "-savemap", pm], "fly", meter=True)
    ck.check(rc != 0 and "keep one photon map" in out and "[meter] exposure lock" not in out
             and not os.path.exists(pm),
             "savemap: refused before the meter runs (exit %d; %s)"
             % (rc, "metered first" if "[meter] exposure lock" in out else "nothing metered"))


def check_checkpoint(ck, d):
    """Check 14: a checkpoint of one scene time is refused at another, and resumed at its own."""
    p = os.path.join(d, "field_t.ftsl")
    a = os.path.join(d, "ckpt.png")
    args = MODES[("A", "cpu")] + ["-device", "cpu", "-checkpoint"]
    rc, out = ck.render(p, a, args, "still", ["-at", "1"])
    if not ck.check(rc == 0 and os.path.exists(a + ".ftbuf"), "checkpoint: written at -at 1 (exit %d)%s"
                    % (rc, "" if rc == 0 else tail(out))):
        return
    rc, out = ck.render(p, a, args, "still", ["-at", "2.5", "-resume"], fresh=False)
    ck.check(rc == 0 and "does not match" in out and "[resume] loaded" not in out,
             "checkpoint: refused at -at 2.5 (%s)" % ("resumed" if "[resume] loaded" in out else "exit %d" % rc))
    rc, out = ck.render(p, a, args, "still", ["-at", "2.5", "-resume"], fresh=False)
    ck.check(rc == 0 and "[resume] loaded" in out, "checkpoint: resumed at its own time, -at 2.5 (exit %d)" % rc)


def check_loadmap(ck, d, devices):
    """Check 15: a photon map saved at one scene time is refused at another, and loaded at its own."""
    p = os.path.join(d, "field_t.ftsl")
    for dev in devices:
        pm = os.path.join(d, "lmap_%s.pmap" % dev)   # not under the image's stem, which render() clears
        if os.path.exists(pm):
            os.remove(pm)
        args = MODES[("M", dev)] + ["-device", dev]
        a = os.path.join(d, "loadmap_%s.png" % dev)
        rc, out = ck.render(p, a, args, "still", ["-at", "1", "-savemap", pm])
        if not ck.check(rc == 0 and os.path.exists(pm), "loadmap %s: saved at -at 1 (exit %d)%s"
                        % (dev, rc, "" if rc == 0 else tail(out))):
            continue
        rc, out = ck.render(p, a, args, "still", ["-at", "2.5", "-loadmap", pm])
        ck.check(rc == 0 and "built for a different scene" in out,
                 "loadmap %s: refused at -at 2.5 (exit %d%s)" % (dev, rc, "" if "different scene" in out else ", loaded"))
        rc, out = ck.render(p, a, args, "still", ["-at", "1", "-loadmap", pm])
        ck.check(rc == 0 and "different scene" not in out, "loadmap %s: loaded at its own time, -at 1 (exit %d)" % (dev, rc))
        if os.path.exists(pm):
            os.remove(pm)


def check_notime(ck, d):
    """Check 16: an exposure_lock frame on a path with no fps, in a scene that reads `t`, refuses the run."""
    p = os.path.join(d, "notime_t.ftsl")
    write(p, NOTIME.replace("{T}", "t"))
    a = os.path.join(d, "notime.png")
    rc, out = ck.render(p, a, ["-mode", "R", "-spp", "1", "-device", "cpu"], "fly", meter=True)
    ck.check(rc != 0 and "has no fps" in out and "'other'" in out,
             "notime: metering a frame of a path with no fps refuses the run (exit %d)" % rc)


def check_raster(ck, d, devices):
    """Check 17: the -raster preview draws each frame at its own time. A flight's preview is lit from where
    its first camera looks (a frame alone is lit from where it looks), so frame i is held against frame i
    of the literal scene's flight."""
    tscene = os.path.join(d, "field_t.ftsl")

    def preview(scene, out_png, dev):
        for f in flight_frames(out_png, ".png"):
            os.remove(f)
        rc, out = ck.run(["-in", scene, "-raster", "-device", dev, "-o", out_png, "-camera", "fly"])
        return rc, out, flight_frames(out_png, ".png")

    for dev in devices:
        rc, out, frames = preview(tscene, os.path.join(d, "raster_%s_flight.png" % dev), dev)
        if not ck.check(rc == 0 and len(frames) == NFRAMES, "raster %s: the flight previews %d frames (exit %d)%s"
                        % (dev, len(frames), rc, "" if rc == 0 else tail(out))):
            continue
        for i in range(NFRAMES):
            lit = os.path.join(d, "field_lit%d.ftsl" % i)
            rc2, out2, lframes = preview(lit, os.path.join(d, "raster_%s_lit%d.png" % (dev, i)), dev)
            if rc2 != 0 or len(lframes) != NFRAMES:
                ck.check(False, "raster %s: the literal scene's flight %d previews (exit %d)%s" % (dev, i, rc2, tail(out2)))
                continue
            good, how = same_png(frames[i], lframes[i])
            ck.check(good, "raster %s: preview frame %d == the literal scene's frame %d: %s" % (dev, i, i, how))


def check_roimask(ck, d):
    """Check 18: -roi-mask at a path frame reads the scene at that frame's time (the mask is the material
    each pixel sees, which the gem's moving surface changes: the control shows it does)."""
    names = frame_names(NFRAMES)
    a = os.path.join(d, "roimask_t.pfm")
    b = os.path.join(d, "roimask_lit2.pfm")
    c = os.path.join(d, "roimask_lit0.pfm")
    runs = [(os.path.join(d, "field_t.ftsl"), a), (os.path.join(d, "field_lit2.ftsl"), b),
            (os.path.join(d, "field_lit0.ftsl"), c)]
    for scene, out_pfm in runs:
        if os.path.exists(out_pfm):
            os.remove(out_pfm)
        rc, out = ck.run(["-in", scene, "-device", "cpu", "-camera", names[2], "-roi-mask", out_pfm])
        if rc != 0:
            ck.check(False, "roi-mask: %s renders its mask (exit %d)%s" % (os.path.basename(scene), rc, tail(out)))
            return
    control, _ = same(b, c, 0.0)
    ck.check(not control, "roi-mask: the control -- the mask at t = 2/3 differs from the mask at t = 0")
    good, how = same(a, b, 0.0)
    ck.check(good, "roi-mask: frame 2's mask == the literal scene's at its time: %s" % how)


def check_beams_warning(ck, d):
    """Check 19: -beams over a flight at several times says why it drops the beams: the scene reads `t`."""
    p = os.path.join(d, "pattern_t.ftsl")
    write(p, PATTERN.replace("{T}", "t"))
    a = os.path.join(d, "beamswarn.png")
    rc, out = ck.render(p, a, MODES[("B", "cpu")] + ["-device", "cpu", "-beams"], "fly")
    warn = [ln for ln in out.splitlines() if "-beams needs cameras" in ln]
    ck.check(rc == 0 and any("reads `t`" in ln for ln in warn) and "same shutter" not in out,
             "beams: the warning names `t`, not shutters (%s)" % (" | ".join(warn) or "no warning"))


K_RE = re.compile(r"K = (\d+) for this batch")


def check_jepochs(ck, d):
    """Check 20: mode J prices a light side by the frames that keep it. A flight at several times keeps each
    for one frame, so it draws fewer realizations a frame than the same flight at one time, which shares
    each with all its frames."""
    spp = 16
    # At 192x144 a realization costs about half a sample, so sharing it over 4 frames buys more of them
    # (0.479.1 priced both flights alike: K 8).
    args = ["-mode", "J", "-spp", str(spp), "-r", "192", "144", "-device", "cpu"]
    p_t = os.path.join(d, "pattern_t.ftsl")
    write(p_t, PATTERN.replace("{T}", "t"))
    p_l = os.path.join(d, "pattern_lit0.ftsl")
    write(p_l, PATTERN.replace("{T}", literal(0.0)))
    ks = []
    for p, tag in ((p_t, "t"), (p_l, "lit0")):
        a = os.path.join(d, "jk_%s.png" % tag)
        rc, out = ck.render(p, a, args, "fly")
        if rc != 0:
            ck.check(False, "jepochs: the %s flight renders (exit %d)%s" % (tag, rc, tail(out)))
            return
        m = K_RE.search(out)
        ks.append(int(m.group(1)) if m else spp)
    ck.check(ks[0] < ks[1], "jepochs: K %d for the flight at %d times < K %d for the flight at one" % (ks[0], NFRAMES, ks[1]))


def check_accel(ck, d):
    """Check 21 (GPU): OptiX's acceleration structures, which hold the primitives' boxes, are built once for a
    flight at several times."""
    p = os.path.join(d, "field_t.ftsl")
    a = os.path.join(d, "accel.png")
    rc, out = ck.render(p, a, MODES[("R", "gpu")] + ["-device", "gpu"], "fly", env={"FTRACE_RTCORES_DEBUG": "1"})
    n = out.count("acceleration structures built")
    if rc == 0 and n == 0:
        ck.log("  skip  accel: the flight used no RT cores")
        return
    ck.check(rc == 0 and n == 1, "accel: built once for %d frames at %d times (%d builds; exit %d)" % (NFRAMES, NFRAMES, n, rc))


def image_mean(pfm):
    return float(read_pfm(pfm, top_down=False).mean())


def check_uniform_ior(ck, d, devices):
    """Check 22: an index written as an expression of literals bends nothing. It renders exactly as the lone
    literal of its value; and the same index written to read the point (`+ 0*x`), which bends -- the path
    `4/3` took until 0.480.0 -- renders the same mean to noise (the two seeds of the bending one bound
    what noise is)."""
    lone = literal(4.0 / 3.0)
    variants = {"expr": "4/3", "lone": lone, "bends": "4/3 + 0*x"}
    paths = {}
    for k, ior in variants.items():
        paths[k] = os.path.join(d, "haze_%s.ftsl" % k)
        write(paths[k], HAZE.replace("{IOR}", ior).replace("{T}", "0"))
    for dev in devices:
        args = ["-mode", "R", "-spp", "64" if dev == "cpu" else "256", "-device", dev]
        out = {}
        for k in variants:
            p = os.path.join(d, "haze_%s_%s.png" % (k, dev))
            rc, log = ck.render(paths[k], p, args, "still")
            if rc != 0:
                ck.check(False, "uniform ior %s: `ior \"%s\"` renders (exit %d)%s" % (dev, variants[k], rc, tail(log)))
                return
            out[k] = p[:-4] + ".pfm"
        p2 = os.path.join(d, "haze_bends2_%s.png" % dev)
        rc, log = ck.render(paths["bends"], p2, args, "still", ["-seed", "8"])
        good, how = same(out["expr"], out["lone"], floor_of("R", dev))
        ck.check(good, "uniform ior %s: `ior \"4/3\"` renders exactly as `ior \"%s\"`: %s" % (dev, lone, how))
        m_expr, m_b1 = image_mean(out["expr"]), image_mean(out["bends"])
        m_b2 = image_mean(p2[:-4] + ".pfm") if rc == 0 else float("nan")
        noise = abs(m_b1 - m_b2)
        diff = abs(m_expr - 0.5 * (m_b1 + m_b2))
        ck.check(rc == 0 and diff <= max(3.0 * noise, 0.01 * abs(m_b1)),
                 "uniform ior %s: its mean %.5g is the bending index's, %.5g and %.5g at two seeds (apart %.2g, "
                 "the noise %.2g)" % (dev, m_expr, m_b1, m_b2, diff, noise))


def check_stripped(ck, d):
    """Check 23: a stripped index reads `t` no longer."""
    p = os.path.join(d, "stripped.ftsl")
    write(p, STRIPPED)
    a = os.path.join(d, "stripped.png")
    rc, out = ck.render(p, a, ["-mode", "D", "-spp", "1", "-device", "cpu", "-on-unsupported", "strip"], "fly")
    ck.check(rc == 0 and len(flight_frames(a)) == NFRAMES and "[time] the scene reads no `t`" in out,
             "stripped: mode D strips the index that was the scene's only reader of `t`, and its path with no "
             "fps renders, reading no `t` (exit %d)%s" % (rc, "" if rc == 0 else tail(out)))


def check_raster_pattern(ck, d, devices):
    """Check 24: a preview whose scene reads `t` only in a pattern polygonises once; its frames still equal
    the literal scene's flight's."""
    tscene, lits = write_scenes(d, "rpat", PATTERN_SURF + CAMS)

    def preview(scene, out_png, dev):
        for f in flight_frames(out_png, ".png"):
            os.remove(f)
        rc, out = ck.run(["-in", scene, "-raster", "-device", dev, "-o", out_png, "-camera", "fly"])
        return rc, out, flight_frames(out_png, ".png")

    for dev in devices:
        rc, out, frames = preview(tscene, os.path.join(d, "rpat_%s_flight.png" % dev), dev)
        n = len(re.findall(r"\[raster\] \d+ triangles in", out))
        if not ck.check(rc == 0 and len(frames) == NFRAMES and n == 1,
                        "raster pattern %s: the flight polygonises once for %d frames (%d times; exit %d)%s"
                        % (dev, NFRAMES, n, rc, "" if rc == 0 else tail(out))):
            continue
        for i in (1, NFRAMES - 1):
            rc2, out2, lframes = preview(lits[i], os.path.join(d, "rpat_%s_lit%d.png" % (dev, i)), dev)
            if rc2 != 0 or len(lframes) != NFRAMES:
                ck.check(False, "raster pattern %s: the literal flight %d previews (exit %d)%s" % (dev, i, rc2, tail(out2)))
                continue
            good, how = same_png(frames[i], lframes[i])
            ck.check(good, "raster pattern %s: frame %d == the literal scene's frame %d: %s" % (dev, i, i, how))


def check_shutters(ck, d):
    """Check 25: -beams over lone flights apart by their shutters -- each time has two cameras -- warns about
    shutters, not times."""
    p = os.path.join(d, "shutters_t.ftsl")
    write(p, SHUTTERS.replace("{T}", "t"))
    a = os.path.join(d, "shutters.png")
    # No -camera: a scene with no still camera renders every path.
    rc, out = ck.run(["-in", p, "-hdr", "-no-meter", "-seed", "7", "-o", a,
                      "-mode", "B", "-n", "100000", "-device", "cpu", "-beams"])
    lines = [ln for ln in out.splitlines() if "-beams needs cameras" in ln]
    shutter = "only with the same shutter: 4 camera(s)" in out
    ck.check(rc == 0 and shutter and not any("reads `t`" in ln for ln in lines),
             "shutters: the warning names the four cameras' shutters, not times (%s%s; exit %d)%s"
             % (" | ".join(lines) or "no warning", "" if shutter else ", no shutter warning for 4", rc,
                "" if rc == 0 else tail(out)))


def check_beamorder_args(ck, d):
    """Check 26: -checkbeamorder refuses a count too small to test, and passes at the smallest it takes."""
    # With a scene and a cheap render after it: a build that takes the 0 for "no test" renders it.
    p = os.path.join(d, "field_t.ftsl")
    rc, out = ck.run(["-checkbeamorder", "0", "-in", p, "-camera", "still", "-mode", "R", "-spp", "1",
                      "-device", "cpu", "-no-meter", "-o", os.path.join(d, "beamorder0.png")])
    ck.check(rc != 0 and "-checkbeamorder 0" in out, "beamorder: `-checkbeamorder 0` is refused (exit %d)" % rc)
    rc, out = ck.run(["-checkbeamorder", "999"])
    ck.check(rc != 0 and "-checkbeamorder 999" in out, "beamorder: `-checkbeamorder 999` is refused (exit %d)" % rc)
    rc, out = ck.run(["-checkbeamorder", "1000"])
    ck.check(rc == 0 and "PASS" in out, "beamorder: `-checkbeamorder 1000` passes (exit %d)%s"
             % (rc, "" if rc == 0 else tail(out)))


JSTATS_RE = re.compile(r"\[jstats\] (\d+) epochs \((\d+) kept from earlier in the batch\)")


def check_j_share(ck, d):
    """Check 27: mode J -- the last of two cameras at one time renders the realizations the first kept."""
    p = os.path.join(d, "twostills_t.ftsl")
    write(p, TWO_STILLS.replace("{T}", "t"))
    a = os.path.join(d, "twostills.png")
    rc, out = ck.run(["-in", p, "-hdr", "-no-meter", "-seed", "7", "-o", a, "-mode", "J", "-spp", "4",
                      "-beamepochs", "4", "-device", "cpu"])
    stats = [(int(x), int(y)) for x, y in JSTATS_RE.findall(out)]
    ck.check(rc == 0 and len(stats) == 2 and stats[1][1] > 0,
             "j share: the second camera at the first's time takes the realizations it kept (%s; exit %d)%s"
             % (stats, rc, "" if rc == 0 else tail(out)))


ALL = "1,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--before", default=os.path.join(ROOT, "scraps", "ftrace_before.exe"),
                    help="an ftrace from before FTSL-TIME (0.478.x), for check 6's comparisons; skipped if absent")
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_ftsl_time"))
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--modes", default="R,M,B,J,D,A", help="check 1's modes (check 3 uses R and M of them)")
    ap.add_argument("--checks", default=ALL, help="which checks to run (2 runs with 1)")
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    before = os.path.abspath(a.before) if a.before and os.path.exists(a.before) else None
    devices = [x for x in a.devices.split(",") if x]
    modes = [m for m in a.modes.split(",") if m]
    d = os.path.abspath(a.out)
    os.makedirs(d, exist_ok=True)
    ck = Checker(exe, d)
    cases = [(m, dv) for m in modes for dv in devices if (m, dv) in MODES]
    rm = [(m, dv) for (m, dv) in cases if m in ("R", "M")]
    which = set(a.checks.split(","))
    cpu = ["cpu"] if "cpu" in devices else []
    # Several checks read the scenes check 1 writes, so they are written whichever checks run.
    for i in range(NFRAMES):
        write(os.path.join(d, "field_lit%d.ftsl" % i), FIELD.replace("{T}", literal(i / FPS)))
    write(os.path.join(d, "field_t.ftsl"), FIELD.replace("{T}", "t"))
    steps = [
        ("1", "[1, 2] an isosurface whose field reads t, flown and rendered a frame at a time",
         lambda: check_flight(ck, "field", FIELD, cases, d)),
        ("3", "[3] a still camera at -at 1.25, and without -at", lambda: check_still(ck, d, rm)),
        ("4", "[4] a pattern and a medium density reading t", lambda: (
            check_flight(ck, "pattern", PATTERN, [(m, dv) for m in ("R", "B") for dv in devices], d, singles=False),
            check_flight(ck, "patternM", PATTERN, [("M", dv) for dv in devices], d, singles=False, extra=["-beams"]))),
        ("5", "[5] a flight reading no t shares its light side", lambda: check_shared(ck, d, devices)),
        ("6", "[6] record tracks", lambda: check_record(ck, d, before)),
        ("7", "[7] -radcache keeps no cell across times", lambda: cpu and check_radcache(ck, d)),
        ("8", "[8] the exposure meter meters each frame at its own time", lambda: check_meter(ck, d, devices)),
        ("9", "[9] the aimed sun once a scene", lambda: check_sun(ck, d, devices)),
        ("10", "[10] what nothing rendered reads leaves the scene still", lambda: cpu and check_unused(ck, d)),
        ("11", "[11] the log names what reads t", lambda: cpu and check_report(ck, d)),
        ("12", "[12] a uniform index reading t bends nothing", lambda: check_grin(ck, d, devices)),
        ("13", "[13] -savemap refused before the meter", lambda: cpu and check_savemap(ck, d)),
        ("14", "[14] a checkpoint keeps its time", lambda: cpu and check_checkpoint(ck, d)),
        ("15", "[15] a photon map keeps its time", lambda: check_loadmap(ck, d, devices)),
        ("16", "[16] a meter frame with no time refuses the run", lambda: cpu and check_notime(ck, d)),
        ("17", "[17] -raster draws each frame at its time", lambda: check_raster(ck, d, devices)),
        ("18", "[18] -roi-mask at a frame's time", lambda: cpu and check_roimask(ck, d)),
        ("19", "[19] -beams apart by time says so", lambda: cpu and check_beams_warning(ck, d)),
        ("20", "[20] mode J prices a light side by the frames that keep it", lambda: cpu and check_jepochs(ck, d)),
        ("21", "[21] OptiX's structures once a flight", lambda: "gpu" in devices and check_accel(ck, d)),
        ("22", "[22] an index of literals bends nothing", lambda: check_uniform_ior(ck, d, devices)),
        ("23", "[23] a stripped index reads `t` no longer", lambda: cpu and check_stripped(ck, d)),
        ("24", "[24] a preview whose patterns alone read t polygonises once",
         lambda: check_raster_pattern(ck, d, devices)),
        ("25", "[25] -beams apart by shutters says so", lambda: cpu and check_shutters(ck, d)),
        ("26", "[26] -checkbeamorder's count", lambda: check_beamorder_args(ck, d)),
        ("27", "[27] mode J shares a light side at one time", lambda: cpu and check_j_share(ck, d)),
    ]
    for key, title, fn in steps:
        if key in which:
            ck.log(title)
            fn()
    ck.log("")
    if ck.fails:
        ck.log("FAIL: %d of %d checks" % (len(ck.fails), len(ck.fails) + ck.passes))
        for f in ck.fails:
            ck.log("  " + f.split(NL)[0])
        return 1
    ck.log("PASS: all %d checks" % ck.passes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
