"""Wall time of every GPU mode, two builds paired and interleaved: what a change to the device code
costs or buys each mode.

    python -u tools/time_gpu_modes.py --old <exe> [--new ftrace.exe] [--rounds 6] [--only <substring>]

The cases: modes R, D, B, J, U, M and S on scenes/cornell.ftsl at fixed budgets, mode J also on
scenes/_fog_cornell.ftsl (a medium), and mode R on scenes/rtbench_meshes.ftsl (2.4 M triangles, its
time nearly all ray traversal) and scenes/gallery.ftsl (its time nearly all isosurfaces) -- the two
ends of where a render's GPU time goes (design.md, *OptiX ray traversal on the RT cores*). Each
budget is a few seconds of rendering on an RTX 4090, beside the scene's load.

A case runs its rounds before the next case begins, each round once with each build, the order
alternating (old first in the even rounds, new first in the odd; an odd --rounds is taken up to the
next even one), so whatever the second of two runs gains or loses falls on both builds alike; prints
each case's median per build and the ratio new / old, with every run's time. Run it on an idle
machine, as tools/time_merge.py says.
"""
import argparse
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORNELL = os.path.join(ROOT, "scenes", "cornell.ftsl")
FOG = os.path.join(ROOT, "scenes", "_fog_cornell.ftsl")
MESHES = os.path.join(ROOT, "scenes", "rtbench_meshes.ftsl")
GALLERY = os.path.join(ROOT, "scenes", "gallery.ftsl")
GPU = ["-device", "gpu"]
CASES = [
    ("cornell_R", CORNELL, GPU + ["-mode", "R", "-spp", "8192"]),
    ("cornell_D", CORNELL, GPU + ["-mode", "D", "-spp", "256"]),
    ("cornell_B", CORNELL, GPU + ["-mode", "B", "-n", "10000000"]),
    ("cornell_J", CORNELL, GPU + ["-mode", "J", "-spp", "128", "-beamfreeze"]),
    ("cornell_U", CORNELL, GPU + ["-mode", "U", "-spp", "256"]),
    ("cornell_M", CORNELL, GPU + ["-mode", "M", "-n", "20000000", "-spp", "32", "-beamfreeze"]),
    ("cornell_S", CORNELL, GPU + ["-mode", "S", "-spp", "64"]),
    ("fog_J", FOG, GPU + ["-mode", "J", "-spp", "64", "-beamfreeze"]),
    ("meshes_R", MESHES, GPU + ["-mode", "R", "-spp", "32"]),
    ("gallery_R", GALLERY, GPU + ["-mode", "R", "-spp", "16", "-r", "640", "360"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True, help="the build to time against")
    ap.add_argument("--new", default=os.path.join(ROOT, "ftrace.exe"), help="the build to time")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--only", default="", help="run only the cases whose name holds this")
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "time_gpu_modes"))
    a = ap.parse_args()
    exe = {"old": os.path.abspath(a.old), "new": os.path.abspath(a.new)}
    for lab, path in exe.items():
        if not os.path.exists(path):
            print("no %s build at %s" % (lab, path))
            return 2
    os.makedirs(a.out, exist_ok=True)
    for tag, scene, args in CASES:
        if a.only not in tag:
            continue
        t = {"old": [], "new": []}
        for rnd in range(a.rounds + a.rounds % 2):   # as many old-first rounds as new-first
            for lab in (("old", "new") if rnd % 2 == 0 else ("new", "old")):
                png = os.path.join(a.out, "%s_%s.png" % (tag, lab))
                cmd = [exe[lab], "-in", scene, "-no-meter", "-seed", "7", "-window-min", "-o", png] + args
                t0 = time.perf_counter()
                r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
                t[lab].append(time.perf_counter() - t0)
                if r.returncode != 0:
                    print("%s %s failed: %s" % (tag, lab, (r.stdout + r.stderr)[-400:]), flush=True)
                    return 1
        mo, mn = statistics.median(t["old"]), statistics.median(t["new"])
        print("%-12s old %.2f s  new %.2f s  new/old %.3f  (old %s; new %s)"
              % (tag, mo, mn, mn / mo, " ".join("%.2f" % x for x in t["old"]),
                 " ".join("%.2f" % x for x in t["new"])), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
