"""Regression check: a render stopped and resumed is the render that was never stopped.

    D:/python314/python.exe -u tools/check_resume.py [--out png/check_resume] [--exe ftrace.exe] [--only LABELS]

A render with -checkpoint that is stopped keeps its samples in its .ftbuf, and `-resume` with the budget's rest
continues it; loom.shot resumes a stopped frame so, asking for exactly its shortfall, on the promise that the
two halves are the whole. That holds where every sample's random stream is keyed by its pixel and its ABSOLUTE
index, whatever the calls (render_progress.h kSampleStride; the host's always were): before 0.473.2 the GPU keyed
a sample by the call's own total and mixed the loaded count into the seed, so a resumed GPU frame was another
realization of the image, not it (known-issues.md GPU-R-RESUME).

Each case renders a small box (a diffuse sphere and a glass one, an area light) once to its whole budget and
once in two halves -- the first half, then `-resume` with the second -- and requires the two HDR images identical
byte for byte: modes R and W on the CPU and the GPU (the CUDA walk and the RT cores), and mode D on both.
A control renders the whole twice: a case whose two whole renders differ is not deterministic and proves
nothing, and fails as such. Exits 1 on any failure.
"""
import argparse
import filecmp
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
SCENE = """scene { units meters  spectral 360 830 1 }
material "white" { type diffuse  reflect 0.75 }
material "red"   { type diffuse  reflect rgb 0.7 0.15 0.1 }
material "ball"  { type diffuse  reflect rgb 0.3 0.5 0.3 }
material "glass" { type dielectric  ior 1.5 }
quad { origin 0 0 0   u 1 0 0   v 0 0 1   material white }
quad { origin 0 1 0   u 0 0 1   v 1 0 0   material white }
quad { origin 0 0 0   u 0 1 0   v 1 0 0   material white }
quad { origin 0 0 0   u 0 0 1   v 0 1 0   material red }
quad { origin 1 0 0   u 0 1 0   v 0 0 1   material white }
light area { origin 0.35 0.985 0.35   u 0.3 0 0   v 0 0 0.3   normal 0 -1 0   power 60   spd preset:d65 }
sphere { center 0.38 0.22 0.5  radius 0.18  material ball }
sphere { center 0.72 0.15 0.35  radius 0.12  material glass }
camera "cam" {
    eye 0.5 0.5 1.9   look_at 0.5 0.4 0.5   up 0 1 0   fov_y 40
    mode R
    film { res 96 72 }
}
"""
# (label, flags, the whole -spp): each case.
CASES = [("R_cpu", ["-mode", "R", "-device", "cpu"], 8),
         ("R_gpu", ["-mode", "R", "-device", "gpu", "-rtcores", "off"], 16),
         ("R_rt", ["-mode", "R", "-device", "gpu", "-rtcores", "on"], 16),
         ("W_cpu", ["-mode", "W", "-device", "cpu"], 4),
         ("W_gpu", ["-mode", "W", "-device", "gpu"], 4),
         ("D_cpu", ["-mode", "D", "-device", "cpu"], 4),
         ("D_gpu", ["-mode", "D", "-device", "gpu", "-rtcores", "off"], 8),
         ("D_rt", ["-mode", "D", "-device", "gpu", "-rtcores", "on"], 8)]
COMMON = ["-hdr", "-checkpoint", "-no-meter", "-seed", "5"]


def render(exe, scene, png, flags, spp, resume=False):
    if not resume:
        for p in (png, png + ".ftbuf", png[:-4] + ".pfm"):
            if os.path.exists(p):
                os.remove(p)
    r = subprocess.run([exe, "-in", scene, "-o", png, "-spp", str(spp)] + flags + COMMON +
                       (["-resume"] if resume else []),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_resume"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--only", default="", help="the cases to run, comma-separated (default: all)")
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    scene = os.path.join(a.out, "box.ftsl")
    open(scene, "w", encoding="utf-8").write(SCENE)
    only = {s for s in a.only.split(",") if s}
    ok = True
    for label, flags, spp in CASES:
        if only and label not in only:
            continue
        whole = os.path.join(a.out, label + "_whole.png")
        again = os.path.join(a.out, label + "_again.png")
        halves = os.path.join(a.out, label + "_halves.png")
        failed = []
        for png, parts in ((whole, [(spp, False)]), (again, [(spp, False)]),
                           (halves, [(spp // 2, False), (spp - spp // 2, True)])):
            for part, resume in parts:
                rc, text = render(exe, scene, png, flags, part, resume)
                if rc != 0:
                    failed.append("%s exit %d: %s" % (os.path.basename(png), rc, text[-400:]))
        if failed:
            print("  %-6s FAIL: %s" % (label, NL.join(failed)))
            ok = False
            continue
        same = lambda x, y: filecmp.cmp(x[:-4] + ".pfm", y[:-4] + ".pfm", shallow=False)
        det, res = same(whole, again), same(whole, halves)
        good = det and res
        ok &= good
        print("  %-6s whole twice identical: %s; %d + %d spp resumed identical to %d: %s   %s"
              % (label, "yes" if det else "NO (not deterministic)", spp // 2, spp - spp // 2, spp,
                 "yes" if res else "NO", "ok" if good else "FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
