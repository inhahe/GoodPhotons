"""Regression check: a render's first device light pass reads the render's own mode-J switches (J-SWITCH-ORDER).

    python tools/check_jswitch_order.py [--exe ftrace.exe]

renderBdptCuda draws mode J's first surface map on the device (kJSurfLightT, or __raygen__jsLight on the RT cores),
which reads mode J's switches -- c_jDeltaMerge among them (dMergeLightDensity), which FTRACE_JDELTA=0 turns off:
a photon that arrived through glass (pdfFwd 0 after a delta bounce) is then not stored. Drawn before the render set
the switches, as it once was, a process's first map read their initial values, the delta reading on whatever the
render asked. So check_rtcores' glass box (two glass spheres) is rendered in mode J on the GPU at one sample with
FTRACE_JDELTA=0 and without, on each route, and the first map's photons ([jdevlight]) must be fewer under
FTRACE_JDELTA=0.

Needs a CUDA device; says so and passes without one. Exits 1 on any failure.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import check_rtcores  # noqa: E402  (its scenes)

MAP = re.compile(r"\[jdevlight\] device light pass: \d+ subpaths -> (\d+) surface photons")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    out = os.path.join(ROOT, "png", "check_jswitch_order")
    os.makedirs(out, exist_ok=True)
    scene = os.path.join(out, "box.ftsl")
    torus = os.path.join(ROOT, "scenes", "torus_fat.obj").replace(chr(92), "/")
    with open(scene, "w", encoding="utf-8", newline="") as f:
        f.write(check_rtcores.BOX.format(torus=torus, medium=""))
    exe = os.path.abspath(a.exe)
    ok = True
    for rt in ("off", "on"):
        got = {}
        for delta in ("1", "0"):
            cmd = [exe, "-in", scene, "-mode", "J", "-device", "gpu", "-spp", "1", "-beamepochs", "1", "-hdr",
                   "-no-meter", "-seed", "7", "-rtcores", rt, "-o", os.path.join(out, "delta%s_%s.png" % (delta, rt))]
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                               env=dict(os.environ, FTRACE_JDELTA=delta))
            text = r.stdout + r.stderr
            if "no cuda" in text.lower() or "without the OptiX render build" in text:
                print("skipped: no CUDA device, or an ftrace built without OptiX" + NL + "PASS")
                return 0
            m = MAP.search(text)
            if r.returncode != 0 or not m:
                print("-rtcores %s, FTRACE_JDELTA=%s: exit %d, %s%s%s"
                      % (rt, delta, r.returncode, "no first map" if not m else "", NL, text[-600:]))
                ok = False
                break
            got[delta] = int(m.group(1))
        if len(got) == 2:
            fewer = got["0"] < got["1"]
            ok &= fewer
            print("-rtcores %-3s the first map: %d photons, %d under FTRACE_JDELTA=0   %s"
                  % (rt, got["1"], got["0"], "ok" if fewer else "FAIL (the switch was not read)"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
