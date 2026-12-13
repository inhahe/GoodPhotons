"""Regression check: a forced exposure lock over frames of an `exposure_lock` path meters by the path's selector.

    D:/python314/python.exe -u tools/check_exposure_anchor.py [--out <dir>] [--exe ftrace.exe]

A flyby rendered a frame an invocation (loom.shot over a camera path, `-camera fly4`) shares one exposure
through `-exposure-anchor <file>`: the first invocation meters and saves the anchor, every later one loads it.
The anchor it saves must be the one the path's `exposure_lock` gives the whole path rendered in one process
(its selector, here the default: the average over its frames), not the first rendered frame's own. The scene
is a dim floor flown past a bright lamp, so a frame's own anchor and the path's average differ widely.

  - the whole path in one process meters the average of its frames;
  - one frame with a fresh anchor file meters the same average, and saves it -- before the frame renders,
    and once;
  - a later frame with the same file loads it, meters nothing, and leaves the file as it was;
  - with `-exposure-lock` given too, which the anchor implies, the same;
  - plain `-exposure-lock` (no anchor file) over frames of a second path, `exposure_lock index 6`, meters
    frame 6, as the whole path in one process does;
  - a `-raster` run neither writes a fresh anchor file nor reads a saved one: raster shading's anchor is not
    on the film's scale (0.79 against 4e-13 here);
  - with `-no-meter`, the frame anchors itself, to an anchor that differs from the average -- which is
    what makes the checks above able to fail.

Exits 1 on any failure.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)

SCENE = NL.join([
    'material "floor" { type diffuse  reflect 0.5 }',
    'material "ball"  { type diffuse  reflect 0.7 }',
    'quad { origin -4 0 -4  u 8 0 0  v 0 0 8  material floor }',
    'sphere { center 0 0.5 0  radius 0.5  material ball }',
    # A small bright lamp near the path's far end: frames there see it, the near ones do not. No `power`
    # or `lumens`: either would make the scene absolute-EV, which has no auto-exposure to lock. The lamp is
    # hot (radiance grows as T^4), the room's light dim.
    'light sphere { center 3 1.2 0  radius 0.15  spd preset:bb9000 }',
    'light area { origin -4 3 -4  u 8 0 0  v 0 0 8  normal 0 -1 0  spd preset:bb3500 }',
    'camera_curve "fly" {',
    '    point -3 1 3   point 0 1 3   point 2.5 1 1.5   point 3.5 1 0.5',
    '    up 0 1 0   fov_y 50   mode R   frames 9',
    '    look_at 1.5 0.6 0',
    '    exposure_lock',
    '    film { res 40 40 }',
    '}',
    # The same flight, locked to one frame of it.
    'camera_curve "idx" {',
    '    point -3 1 3   point 0 1 3   point 2.5 1 1.5   point 3.5 1 0.5',
    '    up 0 1 0   fov_y 50   mode R   frames 9',
    '    look_at 1.5 0.6 0',
    '    exposure_lock index 6',
    '    film { res 40 40 }',
    '}',
]) + NL

METER = re.compile(r"\[meter\] exposure lock: group (-?\d+) meters the average of (\d+)/(\d+) frame\(s\) "
                   r"\(anchor ([0-9.eE+-]+)\)")
SELF = re.compile(r"\[meter\] exposure lock: group (-?\d+) meters '([^']+)' \(anchor ([0-9.eE+-]+)\)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_exposure_anchor"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe, d = os.path.abspath(a.exe), os.path.abspath(a.out)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "fly.ftsl"), "w", encoding="utf-8", newline="") as f:
        f.write(SCENE)
    for name in ("anchor.txt", "anchor_both.txt", "anchor_own.txt", "anchor_raster.txt"):
        if os.path.exists(os.path.join(d, name)):
            os.remove(os.path.join(d, name))

    def run(*args):
        cmd = [exe, "-in", "fly.ftsl", "-device", "cpu", "-spp", "2", "-seed", "1"] + list(args)
        p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = p.stdout + p.stderr
        if p.returncode != 0:
            print(log[-2000:])
            raise SystemExit("render failed: " + " ".join(cmd))
        return log

    fails = []

    def check(name, ok, detail=""):
        print("%-66s %s  %s" % (name, "ok  " if ok else "FAIL", detail))
        if not ok:
            fails.append(name)

    def anchor_file(name):
        p = os.path.join(d, name)
        return float(open(p, encoding="utf-8").read().strip()) if os.path.exists(p) else None

    whole = run("-camera", "fly", "-o", "whole.png")
    m = METER.search(whole)
    check("the whole path in one process meters the average of its frames", m is not None,
          m.group(0) if m else whole[-400:])
    if not m:
        return 1
    avg = float(m.group(4))
    frames = re.search(r"\[camera\] path 'fly' -> (\d+) frames \((\S+)\.\.(\S+)\)", whole)
    first, last = frames.group(2), frames.group(3)
    digits = len(first) - len("fly")
    mid, late = "fly%0*d" % (digits, 4), "fly%0*d" % (digits, 7)

    one = run("-camera", mid, "-exposure-anchor", "anchor.txt", "-o", "one.png")
    m1 = METER.search(one)
    saved = anchor_file("anchor.txt")
    check("one frame with a fresh anchor file meters the path's average", m1 is not None and
          (m1.group(2), m1.group(3)) == (m.group(2), m.group(3)),
          m1.group(0) if m1 else "no average metered: " + (SELF.search(one).group(0) if SELF.search(one) else ""))
    check("  ... and saves the anchor the whole path locks to", saved is not None and
          abs(saved - avg) <= 5e-4 * avg, "saved %s, the path's %g" % (saved, avg))
    lines = one.splitlines()
    at_save = [i for i, l in enumerate(lines) if "saved to anchor.txt" in l]
    at_wrote = [i for i, l in enumerate(lines) if l.startswith("wrote one.png")]
    check("  ... as soon as the meter has it, before the frame renders, and once",
          len(at_save) == 1 and at_wrote and at_save[0] < at_wrote[0],
          "saved at line(s) %s, the frame written at %s" % (at_save, at_wrote))

    later = run("-camera", late, "-exposure-anchor", "anchor.txt", "-o", "later.png")
    check("a later frame with the same file meters nothing", "[meter] exposure lock" not in later,
          ([l for l in later.splitlines() if "[meter] exposure lock" in l] or [""])[0])
    check("  ... and leaves the file as it was", anchor_file("anchor.txt") == saved,
          "%s, was %s" % (anchor_file("anchor.txt"), saved))

    both = run("-camera", mid, "-exposure-anchor", "anchor_both.txt", "-exposure-lock", "-o", "both.png")
    mb = METER.search(both)
    both_anchor = anchor_file("anchor_both.txt")
    check("with -exposure-lock given too (which the anchor implies), the same", mb is not None and
          both_anchor is not None and abs(both_anchor - avg) <= 5e-4 * avg,
          "saved %s, the path's %g" % (both_anchor, avg))

    idx_whole = SELF.search(run("-camera", "idx", "-o", "idx_whole.png"))
    idx_one = run("-camera", mid.replace("fly", "idx"), "-exposure-lock", "-o", "idx_one.png")
    mi = SELF.search(idx_one)
    want = "idx%0*d" % (digits, 6)
    check("plain -exposure-lock over frames of an `exposure_lock index 6` path meters frame 6",
          mi is not None and mi.group(1) == "0" and mi.group(2) == want,
          mi.group(0) if mi else "no single frame metered")
    check("  ... to the anchor the whole path in one process locks to",
          mi is not None and idx_whole is not None and idx_whole.group(2) == want and
          abs(float(mi.group(3)) - float(idx_whole.group(3))) <= 5e-4 * float(idx_whole.group(3)),
          "%s; the whole path: %s" % (mi.group(0) if mi else None, idx_whole.group(0) if idx_whole else None))

    raster_fresh = run("-camera", mid, "-exposure-anchor", "anchor_raster.txt", "-raster", "-o", "raster.png")
    check("a -raster run does not write a fresh anchor file", anchor_file("anchor_raster.txt") is None,
          "it wrote %s" % anchor_file("anchor_raster.txt"))
    raster_saved = run("-camera", mid, "-exposure-anchor", "anchor.txt", "-raster", "-o", "raster2.png")
    check("  ... nor reads a saved one: it meters its own",
          "loaded from anchor.txt" not in raster_saved and
          re.search(r"\[raster\] exposure lock: group 0 meters", raster_saved) is not None and
          anchor_file("anchor.txt") == saved,
          ([l for l in raster_saved.splitlines() if "anchor" in l] or [""])[0])

    own = run("-camera", mid, "-exposure-anchor", "anchor_own.txt", "-no-meter", "-o", "own.png")
    own_anchor = anchor_file("anchor_own.txt")
    check("with -no-meter the frame anchors itself, off the path's average",
          own_anchor is not None and abs(own_anchor - avg) > 0.05 * avg and METER.search(own) is None,
          "its own %s, the path's %g" % (own_anchor, avg))

    if fails:
        print("FAILED: " + ", ".join(fails))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
