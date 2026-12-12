"""Regression check: a render stopped and resumed is the render that was never stopped.

    D:/python314/python.exe -u tools/check_resume.py [--out png/check_resume] [--exe ftrace.exe] [--only LABELS]

A render with -checkpoint that is stopped keeps its samples in its .ftbuf, and `-resume` with the budget's rest
continues it; loom.shot resumes a stopped frame so, asking for exactly its shortfall, on the promise that the
two halves are the whole. That holds where every sample's random stream is keyed by its pixel and its ABSOLUTE
index, whatever the calls (render_progress.h sampleKey; the host's always were): before 0.473.2 the GPU keyed a
sample by the call's own total and mixed the loaded count into the seed, so a resumed GPU frame was another
realization of the image, not it (known-issues.md GPU-R-RESUME).

Each case renders check_serve_shot's box (a diffuse sphere and a glass one, an area light) once to its whole
budget and once in two halves -- the first half, then `-resume` with the second -- and requires the two HDR
images identical byte for byte: modes R and W on the CPU and on the GPU's two routes (the CUDA walk and the RT
cores), mode R's fast RGB tracer (`-rgb`, GPU only), and mode D on the CPU and both GPU routes. A control
renders the whole twice: a case whose two whole renders differ is not deterministic and proves nothing, and
fails as such. A render that has not ended after TIMEOUT s is stopped (`ftrace -stop`) and fails its case.
Exits 1 on any failure.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from check_serve_shot import SCENE, clear, same_pfm  # noqa: E402

NL = chr(10)
TIMEOUT = 300.0
# (label, flags, the whole -spp): each case.
CASES = [("R_cpu", ["-mode", "R", "-device", "cpu"], 8),
         ("R_gpu", ["-mode", "R", "-device", "gpu", "-rtcores", "off"], 16),
         ("R_rt", ["-mode", "R", "-device", "gpu", "-rtcores", "on"], 16),
         ("R_rgb", ["-mode", "R", "-device", "gpu", "-rgb"], 16),
         ("W_cpu", ["-mode", "W", "-device", "cpu"], 4),
         ("W_gpu", ["-mode", "W", "-device", "gpu", "-rtcores", "off"], 4),
         ("W_rt", ["-mode", "W", "-device", "gpu", "-rtcores", "on"], 4),
         ("D_cpu", ["-mode", "D", "-device", "cpu"], 4),
         ("D_gpu", ["-mode", "D", "-device", "gpu", "-rtcores", "off"], 8),
         ("D_rt", ["-mode", "D", "-device", "gpu", "-rtcores", "on"], 8)]
COMMON = ["-hdr", "-checkpoint", "-no-meter", "-seed", "5"]


def render(exe, scene, png, flags, spp, resume=False):
    """One render: (exit code, its output's tail); exit None where it outlived TIMEOUT and was stopped."""
    if not resume:
        clear(png)
    p = subprocess.Popen([exe, "-in", scene, "-o", png, "-spp", str(spp)] + flags + COMMON +
                         (["-resume"] if resume else []),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", cwd=ROOT)
    try:
        out, _ = p.communicate(timeout=TIMEOUT)
        return p.returncode, out[-400:]
    except subprocess.TimeoutExpired:
        subprocess.run([exe, "-stop", str(p.pid)], capture_output=True, cwd=ROOT)
        out, _ = p.communicate()
        return None, "timed out after %.0f s (stopped)" % TIMEOUT + NL + out[-400:]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_resume"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--only", default="", help="the cases to run, comma-separated (default: all): "
                                               + ", ".join(c[0] for c in CASES))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    out = os.path.abspath(a.out)
    only = {s for s in a.only.split(",") if s}
    unknown = only - {c[0] for c in CASES}
    if unknown:
        ap.error("no such case: " + ", ".join(sorted(unknown)))
    os.makedirs(out, exist_ok=True)
    scene = os.path.join(out, "box.ftsl")
    open(scene, "w", encoding="utf-8").write(SCENE.format(x=0.38, r=0.3, g=0.5, b=0.3))
    ok = True
    for label, flags, spp in CASES:
        if only and label not in only:
            continue
        t0 = time.perf_counter()
        whole = os.path.join(out, label + "_whole.png")
        again = os.path.join(out, label + "_again.png")
        halves = os.path.join(out, label + "_halves.png")
        failed = []
        for png, parts in ((whole, [(spp, False)]), (again, [(spp, False)]),
                           (halves, [(spp // 2, False), (spp - spp // 2, True)])):
            for part, resume in parts:
                rc, text = render(exe, scene, png, flags, part, resume)
                if rc != 0:
                    failed.append("%s: exit %s: %s" % (os.path.basename(png), rc, text))
            if not failed and not os.path.exists(png[:-4] + ".pfm"):
                failed.append("%s: no HDR output (%s)" % (os.path.basename(png), png[:-4] + ".pfm"))
        if failed:
            print("  %-6s FAIL: %s" % (label, NL.join(failed)))
            ok = False
            continue
        det, res = same_pfm(whole, again), same_pfm(whole, halves)
        good = det and res
        ok &= good
        print("  %-6s whole twice identical: %s; %d + %d spp resumed identical to %d: %s   %.1f s   %s"
              % (label, "yes" if det else "NO (not deterministic)", spp // 2, spp - spp // 2, spp,
                 "yes" if res else "NO", time.perf_counter() - t0, "ok" if good else "FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
