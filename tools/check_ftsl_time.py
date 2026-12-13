"""FTSL-TIME 36a: the frame's time `t` in field and pattern expressions.

    python tools/check_ftsl_time.py [--exe ftrace.exe] [--before scraps/ftrace_before.exe]
                                    [--out png/check_ftsl_time] [--devices cpu,gpu] [--modes R,M,B,J,D,A]

A scene reads `t` (seconds) in an isosurface's `function`, a pattern and the material slot that takes it,
and a medium's density. Its frame at time T must render exactly as the same scene with `t` written in as the
literal T -- the property the time programs exist for (pattern.h PatTimeScope): every frame here is held to
that, byte for byte in the HDR output.

  1. field: an isosurface (glass, no `max_gradient`, so its Lipschitz bound is estimated a frame) whose
     field reads `t` through several sub-expressions, flown as a 4-frame camera_curve at 3 fps in ONE
     process (`-camera fly`): frame i equals the literal scene's frame i (t -> i/3). In each mode and on
     each device of --modes / --devices; the frames must differ from each other (it animates).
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

GPU modes M and J sum through atomics, so two renders of one scene differ in the last bits (check_bitid's
NONDET_FLOOR): those cases are held to its floors, 1e-4 and 1e-5 of a pixel, and everything else to identity.
(GPU mode M with -beams kept a different beam map each run until 0.479.1 -- known-issues
GPU-M-BEAMS-NONDET, which this check found.)
Renders are headless (-hdr -no-meter -seed 7). Exits 0 when every check passes, 1 otherwise.
"""
import argparse
import glob
import os
import re
import subprocess
import sys

import numpy as np
from pfm import read_pfm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
FPS = 3
NFRAMES = 4
# (mode, device, arguments). GPU M and J sum through atomics: held to check_bitid's floors (NONDET).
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
NONDET = {("M", "gpu"): 1e-4, ("J", "gpu"): 1e-5}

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
CAMS = (
    'camera_curve "fly" {\n'
    '    point -0.5 0.7 2.4\n    point 0 0.6 2.2\n    point 0.5 0.7 2.4\n'
    '    up 0 1 0  frames %d  fps %d\n    look_at 0 0.35 0\n    film { res 64 48 }\n}\n'
    'camera "still" { eye 0.2 0.6 2.3  look_at 0 0.35 0  up 0 1 0  fov_y 40  film { res 64 48 } }\n'
    % (NFRAMES, FPS))
FIELD = (
    'scene { units meters }\n' + ROOM +
    'material "glass" { type dielectric ior glass:BK7 }\n'
    # Several sub-expressions of `t`: a phase, a nested sin, a threshold -- each one time program.
    'isosurface "gem" {\n'
    '    function { expr "sin(9*x + 2*pi*{T}/6)*cos(9*y) + sin(9*y)*cos(9*z + 0.7*sin({T})) + '
    'sin(9*z)*cos(9*x) - 0.3*cos(1.3*{T})" }\n'
    '    contained_by { min -0.3 0.05 -0.3  max 0.3 0.65 0.3 }\n'
    '    material glass\n}\n' + CAMS)
PATTERN = (
    'scene { units meters }\n' + ROOM +
    'pattern "wave" { expr "0.5 + 0.5*sin(12*x + 2*pi*{T}/1.5)" }\n'
    'material "bands" { type mix  layer "white" 0.5  layer "red" 0.5  weight_map pattern:wave }\n'
    'sphere { center 0 0.3 0  radius 0.3  material bands }\n'
    'quad { origin -0.9 0.01 -0.9  u 0 0 1.8  v 1.8 0 0  material bands }\n'
    'medium { sigma_a 0.08  sigma_s 1.2  g 0.2  bounds { min -0.9 0.6 -0.9  max 0.9 1.4 0.9 }\n'
    '  density "0.2 + 0.8*saturate(0.5 + 0.5*sin(7*x + 3*{T}))" }\n' + CAMS)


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

    def run(self, args, exe=None):
        """ftrace with `args`: (exit code, stdout+stderr)."""
        cmd = [exe or self.exe] + args
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        return r.returncode, r.stdout + r.stderr

    def render(self, scene, out_png, args, camera, extra=(), exe=None):
        """Render `camera` of `scene` into `out_png` (-hdr): (exit code, log)."""
        # What an earlier run left: the image and what -hdr writes beside it, and a flight's frames, in
        # its own directory (<stem>_<path>/). Not the .ftsl scenes, which share the stem's prefix.
        stem = out_png[:-4]
        stale = [f for f in glob.glob(stem + ".*") if not f.endswith(".ftsl")]
        for sub in glob.glob(stem + "_*"):
            if os.path.isdir(sub):
                stale += glob.glob(os.path.join(sub, "*"))
        for f in stale:
            if os.path.isfile(f):
                os.remove(f)
        cmd = ["-in", scene, "-hdr", "-no-meter", "-seed", "7", "-o", out_png, "-camera", camera] + list(args) + list(extra)
        return self.run(cmd, exe)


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


def flight_frames(out_png):
    """The PFMs a `-camera fly` render into `out_png` wrote, in frame order."""
    stem = out_png[:-4]
    leaf = os.path.basename(stem)
    return sorted(glob.glob(os.path.join(stem + "_fly", leaf + "_fly*.pfm")))


def frame_names(n):
    """The frames' camera names, as the loader pads them: to the digits of the last frame's index."""
    pad = len(str(max(n - 1, 0)))
    return ["fly%0*d" % (pad, i) for i in range(n)]


def check_flight(ck, name, text, cases, d, singles=True, extra=()):
    """Checks 1 and 2 (and 4's part) for scene `text`: per case, the flight in one process against the literal
    scene's frames, then (singles) each frame rendered alone against them. True when every frame matched."""
    tscene = os.path.join(d, name + "_t.ftsl")
    write(tscene, text.replace("{T}", "t"))
    lits = []
    for i in range(NFRAMES):
        p = os.path.join(d, "%s_lit%d.ftsl" % (name, i))
        write(p, text.replace("{T}", literal(i / FPS)))
        lits.append(p)
    ok_all = True
    for (mode, dev) in cases:
        args = MODES[(mode, dev)] + ["-device", dev] + list(extra)
        floor = NONDET.get((mode, dev), 0.0)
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
        # It animates: two frames that differ.
        moved, _ = same(frames[0], frames[1], 0.0)
        ck.check(not moved, "%s: frames 0 and 1 differ (the scene animates)" % tag)
        names = frame_names(NFRAMES)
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
            floor = NONDET.get((mode, dev), 0.0)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--before", default=os.path.join(ROOT, "scraps", "ftrace_before.exe"),
                    help="an ftrace from before FTSL-TIME (0.478.x), for check 6's comparisons; skipped if absent")
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_ftsl_time"))
    ap.add_argument("--devices", default="cpu,gpu")
    ap.add_argument("--modes", default="R,M,B,J,D,A", help="check 1's modes (check 3 uses R and M of them)")
    ap.add_argument("--checks", default="1,3,4,5,6", help="which checks to run (2 runs with 1)")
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
    # Checks 3 and 5 read the scenes check 1 writes, so they are written whichever checks run.
    for i in range(NFRAMES):
        write(os.path.join(d, "field_lit%d.ftsl" % i), FIELD.replace("{T}", literal(i / FPS)))
    write(os.path.join(d, "field_t.ftsl"), FIELD.replace("{T}", "t"))
    if "1" in which:
        ck.log("[1, 2] an isosurface whose field reads t, flown and rendered a frame at a time")
        check_flight(ck, "field", FIELD, cases, d)
    if "3" in which:
        ck.log("[3] a still camera at -at 1.25, and without -at")
        check_still(ck, d, rm)
    if "4" in which:
        ck.log("[4] a pattern and a medium density reading t")
        pm = [(m, dv) for m in ("R", "B") for dv in devices]
        check_flight(ck, "pattern", PATTERN, pm, d, singles=False)
        check_flight(ck, "patternM", PATTERN, [("M", dv) for dv in devices], d, singles=False, extra=["-beams"])
    if "5" in which:
        ck.log("[5] a flight reading no t shares its light side")
        check_shared(ck, d, devices)
    if "6" in which:
        ck.log("[6] record tracks")
        check_record(ck, d, before)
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
