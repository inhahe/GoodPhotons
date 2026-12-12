"""Regression check: a shot's frames rendered in one `-serve` process are the frames separate processes render.

    D:/python314/python.exe -u tools/check_serve_shot.py [--out png/check_serve_shot] [--exe ftrace.exe]

loom.shot renders a shot's frames in one ftrace (`-serve`'s `frame` requests, drive.py _ShotServer), each frame a
scene of its own with arguments of its own (-in, -o, -frame-label, a resume's -spp and -resume). Whatever a frame
leaves behind in the process -- a global a flag or a scene set, a cache keyed by an address the next frame's scene
reuses -- shows as a frame that differs from its own process's. So: FRAMES frames, each the box with its sphere
moved and its colour changed, rendered once a process each and once through one -serve process, in deterministic
configurations (modes R and D on the CPU, mode R on the GPU through the CUDA walk and the RT cores), the HDR
outputs required identical byte for byte. The third frame is rendered in two halves in both, the second a -resume
with -spp for the rest (a stopped frame's resume, as loom's). And the -serve-status file must hold one line a
request, each `0<TAB>0<TAB><its -in>`. (That a resumed frame is the uninterrupted one is not this check's: on the
GPU it is not, known-issues.md GPU-R-RESUME.) Exits 1 on any failure.
"""
import argparse
import filecmp
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
TAB = chr(9)
FRAMES = 4
SCENE = """scene {{ units meters  spectral 360 830 1 }}
material "white" {{ type diffuse  reflect 0.75 }}
material "red"   {{ type diffuse  reflect rgb 0.7 0.15 0.1 }}
material "ball"  {{ type diffuse  reflect rgb {r} {g} {b} }}
material "glass" {{ type dielectric  ior 1.5 }}
quad {{ origin 0 0 0   u 1 0 0   v 0 0 1   material white }}
quad {{ origin 0 1 0   u 0 0 1   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 1 0   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 0 1   v 0 1 0   material red }}
quad {{ origin 1 0 0   u 0 1 0   v 0 0 1   material white }}
light area {{ origin 0.35 0.985 0.35   u 0.3 0 0   v 0 0 0.3   normal 0 -1 0   power 60   spd preset:d65 }}
sphere {{ center {x} 0.22 0.5  radius 0.18  material ball }}
sphere {{ center 0.72 0.15 0.35  radius 0.12  material glass }}
camera "cam" {{
    eye 0.5 0.5 1.9   look_at 0.5 0.4 0.5   up 0 1 0   fov_y 40
    mode R
    film {{ res 96 72 }}
}}
"""
# (label, flags): each configuration's render flags, every frame the same.
CONFIGS = [("R_cpu", ["-mode", "R", "-device", "cpu", "-spp", "8"]),
           ("D_cpu", ["-mode", "D", "-device", "cpu", "-spp", "4"]),
           ("R_gpu", ["-mode", "R", "-device", "gpu", "-rtcores", "off", "-spp", "16"]),
           ("R_rt", ["-mode", "R", "-device", "gpu", "-rtcores", "on", "-spp", "16"])]
HALF = 2   # the resumed frame: rendered to its -spp in two halves


def frame_scenes(out):
    paths = []
    for k in range(FRAMES):
        p = os.path.join(out, "frame%d.ftsl" % k)
        open(p, "w", encoding="utf-8").write(SCENE.format(x=0.3 + 0.08 * k, r=0.2 + 0.15 * k, g=0.6 - 0.1 * k,
                                                          b=0.3))
        paths.append(p)
    return paths


def own_args(scene, png, k, spp, resume):
    """Frame k's own flags: its scene, output and label; for the resumed frame's halves, its -spp (and -resume)."""
    a = ["-in", scene, "-o", png, "-frame-label", "frame %d/%d" % (k + 1, FRAMES)]
    if k == HALF:
        a += ["-spp", str(spp // 2)] + (["-resume"] if resume else [])
    return a


def run(exe, args):
    r = subprocess.run([exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_serve_shot"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    scenes = frame_scenes(a.out)
    ok = True
    for label, flags in CONFIGS:
        spp = int(flags[flags.index("-spp") + 1])
        common = flags + ["-hdr", "-checkpoint", "-no-meter", "-seed", "5", "-stop-exit", "75"]
        sep, srv = [], []
        for k in range(FRAMES):
            sep.append(os.path.join(a.out, "%s_sep%d.png" % (label, k)))
            srv.append(os.path.join(a.out, "%s_srv%d.png" % (label, k)))
            for p in (sep[k], srv[k]):
                for ext in ("", ".ftbuf"):
                    if os.path.exists(p + ext):
                        os.remove(p + ext)
        # A process a frame (the resumed frame twice: its first half, then -resume for the rest).
        for k in range(FRAMES):
            for resume in ((False, True) if k == HALF else (False,)):
                rc, text = run(exe, common + own_args(scenes[k], sep[k], k, spp, resume))
                if rc != 0:
                    print("  %-6s frame %d's own process failed (exit %d):%s%s" % (label, k, rc, NL, text[-600:]))
                    ok = False
        # One -serve process, the frames as `frame` requests in the same order.
        status = os.path.join(a.out, "%s_status.txt" % label)
        if os.path.exists(status):
            os.remove(status)
        reqs = []
        for k in range(FRAMES):
            for resume in ((False, True) if k == HALF else (False,)):
                reqs.append("frame" + TAB + TAB.join(own_args(scenes[k], srv[k], k, spp, resume)))
        p = subprocess.run([exe, "-serve", "-serve-status", status] + common, input=NL.join(reqs) + NL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
        if p.returncode != 0:
            print("  %-6s the -serve process failed (exit %d):%s%s" % (label, p.returncode, NL,
                                                                       (p.stdout + p.stderr)[-600:]))
            ok = False
        lines = open(status, encoding="utf-8").read().split(NL)[:-1] if os.path.exists(status) else []
        want = [("0", "0", scenes[k]) for k in range(FRAMES) for _ in ((0, 1) if k == HALF else (0,))]
        if [tuple(ln.split(TAB, 2)) for ln in lines] != want:
            print("  %-6s -serve-status holds %r, not one '0 0 <scene>' line a request" % (label, lines))
            ok = False
        same = [filecmp.cmp(sep[k][:-4] + ".pfm", srv[k][:-4] + ".pfm", shallow=False)
                if os.path.exists(sep[k][:-4] + ".pfm") and os.path.exists(srv[k][:-4] + ".pfm") else False
                for k in range(FRAMES)]
        good = all(same)
        ok &= good
        print("  %-6s frames identical to their own processes' (the third resumed in both): %s   %s"
              % (label, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
