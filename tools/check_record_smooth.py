"""Regression check: a record's `interp smooth` scalar channel samples the right segment, however many stops it
has -- on the host (recSampleScalar) and on the GPU (dRecSampleScalar), which agree.

    D:/python314/python.exe -u tools/check_record_smooth.py [--out png/check_record_smooth] [--exe ftrace.exe]

The monotone cubic on segment [i, i+1] reads the stops either side of it (its Fritsch-Carlson tangents). Both
twins used to fill arrays of every stop's value, capped at 64: past stop 63 they interpolated stop 62's segment
at the true segment's t, and the GPU sent such a channel to the CPU.

  host    a glossy quad's `roughness` is `rec.gain(c)`, a record sampled at a constant driver at load: the
          render must equal (every pixel within 1e-6 relative) one whose roughness is the value this script
          computes, the whole cubic over every stop (Fritsch-Carlson, no cap) -- the CPU renders the same
          image from the same number, and the highlight changes with it. Drivers in the first, an interior, a
          past-64 and the last segment of an 80-stop channel; and channels of 2 and 3 stops (the window at
          both ends at once). CPU, mode R, 24x24, 2 spp.
  device  a glossy quad's roughness is driven per hit by an 80-stop smooth channel (`rough(79*u)`): rough up
          to stop 63, a near mirror from stop 64. Mode R on the GPU must run on the GPU and agree with the CPU
          band by band across the quad (each band's light within 4 % at 96x24, 256 spp).

Exits 1 on any failure; skips the device half (and passes) without a CUDA device.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pfm import read_pfm  # noqa: E402

N = 80
VALS = [0.05 + ((k * k) % 13) * 0.04 for k in range(N)]   # roughnesses 0.05 .. 0.53, far from monotone


def cubic(vals, d):
    """recSampleScalar's `interp smooth` over stops at 0, 1, .., n-1 (the scene's `range 0-(n-1)`), the whole
    channel: the value at driver d."""
    n = len(vals)
    ps = [float(k) for k in range(n)]
    d = min(max(d, ps[0]), ps[-1])
    i = 0
    while i < n - 2 and d > ps[i + 1]:
        i += 1
    span = ps[i + 1] - ps[i]
    t = (d - ps[i]) / span if span > 1e-12 else 0.0
    t = min(max(t, 0.0), 1.0)
    sec = [(vals[k + 1] - vals[k]) / (ps[k + 1] - ps[k]) if ps[k + 1] - ps[k] > 1e-12 else 0.0
           for k in range(n - 1)]

    def tangent(k):
        if k == 0:
            return sec[0]
        if k == n - 1:
            return sec[n - 2]
        s0, s1 = sec[k - 1], sec[k]
        if s0 * s1 <= 0.0:
            return 0.0
        h0, h1 = ps[k] - ps[k - 1], ps[k + 1] - ps[k]
        w0, w1 = 2.0 * h1 + h0, h1 + 2.0 * h0
        return (w0 + w1) / (w0 / s0 + w1 / s1)

    mk, mk1, h = tangent(i), tangent(i + 1), ps[i + 1] - ps[i]
    t2 = t * t
    t3 = t2 * t
    return ((2 * t3 - 3 * t2 + 1) * vals[i] + (t3 - 2 * t2 + t) * h * mk + (-2 * t3 + 3 * t2) * vals[i + 1]
            + (t3 - t2) * h * mk1)


def record(name, chan, vals):
    stops = " ".join(repr(v) for v in vals)
    return "%s = range 0-%d [%s    %s %s%s    interp smooth%s]%s" % (name, len(vals) - 1, NL, chan, stops, NL, NL,
                                                                        NL)


# A glossy quad seen square on, and behind the camera (out of its view) a strip of light it sees only in the
# quad: a line whose width is the roughness.
LIT = """scene {{ units meters }}
{rec}
material "m" {{ type glossy  roughness {rough} }}
quad {{ origin 0 0 0  u 1 0 0  v 0 1 0  material m }}
light area {{ origin -1 0.45 2.0  u 3 0 0  v 0 0.1 0  normal 0 0 -1  spd preset:bb6500  power 40 }}
camera "cam" {{ eye 0.5 0.5 1.6  look_at 0.5 0.5 0  up 0 1 0  fov_y 30  mode R  film {{ res 24 24 }} }}
"""

GLOSS = """scene {{ units meters }}
{rec}
material "sweep" {{ type glossy  from rough(79*u) }}
quad {{ origin 0 0 0  u 1 0 0  v 0 0.25 0  material sweep }}
light area {{ origin -1 0.1 2.0  u 3 0 0  v 0 0.05 0  normal 0 0 -1  spd preset:bb6500  power 40 }}
camera "cam" {{ eye 0.5 0.125 1.6  look_at 0.5 0.125 0  up 0 1 0  fov_y 9.5  mode R  film {{ res 96 24 }} }}
"""


def render(exe, scene_text, path, extra):
    open(path, "w", encoding="utf-8").write(scene_text)
    png = path[:-5] + ".png"
    r = subprocess.run([exe, path, "-mode", "R", "-hdr", "-no-meter", "-seed", "5", "-o", png] + extra,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    out = r.stdout + r.stderr
    if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
        return None, out
    return read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64), out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_record_smooth"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    ok = True

    print("host:")
    cpu = ["-device", "cpu", "-spp", "2"]
    cases = [("80 stops, segment 0", VALS, 0.5), ("80 stops, segment 10", VALS, 10.25),
             ("80 stops, segment 70", VALS, 70.5), ("80 stops, segment 78", VALS, 78.75),
             ("2 stops", [0.08, 0.45], 0.375), ("3 stops", [0.3, 0.06, 0.5], 1.5)]
    for k, (label, vals, c) in enumerate(cases):
        want = cubic(vals, c)
        rec = record("gainrec", "gain", vals)
        got, out1 = render(exe, LIT.format(rec=rec, rough="gainrec.gain(%r)" % c),
                           os.path.join(a.out, "host%d_rec.ftsl" % k), cpu)
        ref, out2 = render(exe, LIT.format(rec="", rough=repr(want)), os.path.join(a.out, "host%d_lit.ftsl" % k), cpu)
        if got is None or ref is None:
            print("  %-22s render failed:%s%s" % (label, NL, (out1 if got is None else out2)[-600:]))
            ok = False
            continue
        floor = 1e-6 * max(float(np.abs(ref).max()), 1e-30)
        worst = float((np.abs(got - ref) / np.maximum(np.abs(ref), floor)).max())
        good = worst <= 1e-6 and float(ref.sum()) > 0.0
        ok &= good
        print("  %-22s driver %6.2f  roughness %.6f: worst pixel off by %.2g  %s" % (label, c, want, worst,
                                                                                  "ok" if good else "FAIL"))

    print("device:")
    rough = [0.55] * 64 + [0.02] * 16
    scene = GLOSS.format(rec=record("rough", "roughness", rough))
    gpu, outg = render(exe, scene, os.path.join(a.out, "dev_gpu.ftsl"), ["-device", "gpu", "-spp", "256"])
    if "no cuda" in outg.lower() or "-> cpu (no" in outg.lower():
        print("  skipped: no CUDA device")
    else:
        cpuimg, outc = render(exe, scene, os.path.join(a.out, "dev_cpu.ftsl"), ["-device", "cpu", "-spp", "256"])
        ran = "[device] gpu -> GPU" in outg
        if not ran:
            print("  the GPU run did not render on the GPU:%s%s" % (NL, outg[-600:]))
        if gpu is None or cpuimg is None:
            print("  render failed:%s%s" % (NL, (outg if gpu is None else outc)[-600:]))
            ok = False
        else:
            lum = lambda im: im.sum(axis=-1)   # noqa: E731
            gb, cb = lum(gpu), lum(cpuimg)
            worst = 0.0
            rows = []
            for b0 in range(0, 96, 12):   # bands across the quad (u), the last two past stop 64
                g, c = float(gb[:, b0:b0 + 12].sum()), float(cb[:, b0:b0 + 12].sum())
                rel = abs(g - c) / max(abs(c), 1e-30)
                worst = max(worst, rel)
                rows.append("%+.1f%%" % (100.0 * (g - c) / max(abs(c), 1e-30)))
            good = ran and worst <= 0.04
            ok &= good
            print("  GPU against CPU by band: %s  %s" % (" ".join(rows), "ok" if good else "FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
