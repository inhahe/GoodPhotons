"""Regression check: a shot's frames rendered in one `-serve` process are the frames separate processes render,
and loom's shot server stops as a frame process does.

    D:/python314/python.exe -u tools/check_serve_shot.py [--out png/check_serve_shot] [--exe ftrace.exe]

loom.shot renders a shot's frames in one ftrace (`-serve`'s `frame` requests, drive.py _ShotServer), each frame a
scene of its own with arguments of its own (-in, -o, -frame-label, a resume's budget and -resume). Whatever a frame
leaves behind in the process -- a global a flag or a scene set, a cache keyed by an address the next frame's scene
reuses -- shows as a frame that differs from its own process's. So:

  frames    FRAMES frames, each the box with its sphere moved and its colour changed, rendered once a process each
            and once through one -serve process, in deterministic configurations (modes R, D and B on the CPU,
            mode R on the GPU through the CUDA walk and the RT cores, mode W on the GPU), the HDR outputs required
            identical byte for byte. The third frame is rendered in two halves in both, the second a -resume for
            the rest (a stopped frame's resume, as loom's). The -serve-status file must hold one line a request,
            each `0<TAB>0<TAB><its -in>`. (That a resumed frame is the uninterrupted one is not this check's: on the
            GPU it is not, known-issues.md GPU-R-RESUME.)
  loom      mode R's frames through loom's own _ShotServer, identical to their own processes'.
  stop      a long frame through _ShotServer stopped by its stop file: it ends within STOP_LIMIT s, says it was
            stopped, and the process is gone; and an idle `-serve` (waiting for a request) answers `ftrace -stop`
            within STOP_LIMIT s with -stop-exit's code.

Exits 1 on any failure.
"""
import argparse
import filecmp
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "loom"))
from loom.drive import _ShotServer  # noqa: E402

NL = chr(10)
TAB = chr(9)
FRAMES = 4
STOP_LIMIT = 20.0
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
# (label, flags, budget): each configuration's render flags, every frame the same, and the flag of its budget,
# which the resumed frame's halves split.
CONFIGS = [("R_cpu", ["-mode", "R", "-device", "cpu", "-spp", "8"], "-spp"),
           ("D_cpu", ["-mode", "D", "-device", "cpu", "-spp", "4"], "-spp"),
           ("B_cpu", ["-mode", "B", "-device", "cpu", "-n", "200000"], "-n"),
           ("R_gpu", ["-mode", "R", "-device", "gpu", "-rtcores", "off", "-spp", "16"], "-spp"),
           ("R_rt", ["-mode", "R", "-device", "gpu", "-rtcores", "on", "-spp", "16"], "-spp"),
           ("W_gpu", ["-mode", "W", "-device", "gpu", "-spp", "4"], "-spp")]
HALF = 2   # the resumed frame: rendered to its budget in two halves
EXTRA = ["-hdr", "-checkpoint", "-no-meter", "-seed", "5", "-stop-exit", "75"]


def frame_scenes(out):
    paths = []
    for k in range(FRAMES):
        p = os.path.join(out, "frame%d.ftsl" % k)
        open(p, "w", encoding="utf-8").write(SCENE.format(x=0.3 + 0.08 * k, r=0.2 + 0.15 * k, g=0.6 - 0.1 * k,
                                                          b=0.3))
        paths.append(p)
    return paths


def own_args(scene, png, k, budget, amount, resume):
    """Frame k's own flags: its scene, output and label; for the resumed frame's halves, its budget's half (and
    -resume)."""
    a = ["-in", scene, "-o", png, "-frame-label", "frame %d/%d" % (k + 1, FRAMES)]
    if k == HALF:
        a += [budget, str(amount // 2)] + (["-resume"] if resume else [])
    return a


def clear(png):
    for p in (png, png + ".ftbuf", png[:-4] + ".pfm"):
        if os.path.exists(p):
            os.remove(p)


def run(exe, args):
    r = subprocess.run([exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def same_pfm(a, b):
    a, b = a[:-4] + ".pfm", b[:-4] + ".pfm"
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)


def requests(scenes, pngs, budget, amount):
    """Each frame's own flags, in order: the resumed frame twice."""
    return [own_args(scenes[k], pngs[k], k, budget, amount, resume)
            for k in range(FRAMES) for resume in ((False, True) if k == HALF else (False,))]


def check_frames(exe, out, scenes, label, flags, budget):
    """One configuration: its frames once a process each and once in one -serve; the separate ones' paths."""
    amount = int(flags[flags.index(budget) + 1])
    common = flags + EXTRA
    sep = [os.path.join(out, "%s_sep%d.png" % (label, k)) for k in range(FRAMES)]
    srv = [os.path.join(out, "%s_srv%d.png" % (label, k)) for k in range(FRAMES)]
    for p in sep + srv:
        clear(p)
    ok = True
    for own in requests(scenes, sep, budget, amount):
        rc, text = run(exe, common + own)
        if rc != 0:
            print("  %-6s a frame's own process failed (exit %d):%s%s" % (label, rc, NL, text[-600:]))
            ok = False
    status = os.path.join(out, "%s_status.txt" % label)
    if os.path.exists(status):
        os.remove(status)
    reqs = ["frame" + TAB + TAB.join(own) for own in requests(scenes, srv, budget, amount)]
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
    same = [same_pfm(sep[k], srv[k]) for k in range(FRAMES)]
    good = ok and all(same)
    print("  %-6s frames identical to their own processes' (the third resumed in both): %s   %s"
          % (label, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))
    return good, sep, common, amount


def check_loom(exe, out, scenes, sep, common, budget, amount):
    """Mode R's frames through loom's _ShotServer, against their own processes'."""
    ldr = [os.path.join(out, "R_cpu_loom%d.png" % k) for k in range(FRAMES)]
    for p in ldr:
        clear(p)
    results = []
    with _ShotServer(Path(exe), common) as server:
        for own in requests(scenes, ldr, budget, amount):
            results.append(server.frame(own, None))
    same = [same_pfm(sep[k], ldr[k]) for k in range(FRAMES)]
    good = all(r == (0, False) for r in results) and all(same)
    print("  loom   _ShotServer's frames %s, identical to their own processes': %s   %s"
          % (results, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))
    return good


def check_stop(exe, out, scenes):
    """A long frame stopped by the stop file through _ShotServer; and an idle -serve stopped by ftrace -stop."""
    stop = Path(out) / "stop_request"
    if stop.exists():
        stop.unlink()
    png = os.path.join(out, "stop_long.png")
    clear(png)
    common = ["-mode", "R", "-device", "cpu", "-spp", "1000000"] + EXTRA
    threading.Timer(2.0, lambda: stop.write_text("stop", encoding="utf-8")).start()
    t0 = time.perf_counter()
    with _ShotServer(Path(exe), common) as server:
        rc, stopped = server.frame(["-in", scenes[0], "-o", png, "-frame-label", "long"], stop)
        took = time.perf_counter() - t0
        gone = server.p is None or server.p.poll() is not None
    stop.unlink()
    good = stopped and rc == 75 and gone and took < STOP_LIMIT and os.path.exists(png + ".ftbuf")
    print("  stop   a long frame by the stop file: exit %d, stopped %s, process gone %s, %.1f s, checkpoint %s   %s"
          % (rc, stopped, gone, took, os.path.exists(png + ".ftbuf"), "ok" if good else "FAIL"))
    # Idle: nothing requested; `ftrace -stop` must end it.
    p = subprocess.Popen([exe, "-serve", "-stop-exit", "75"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    for line in p.stdout:
        if line.startswith("[serve] ready"):
            break
    time.sleep(0.5)   # the stop channel is joined before the loop starts; give the watcher a beat
    t0 = time.perf_counter()
    subprocess.run([exe, "-stop", str(p.pid)], capture_output=True, text=True, cwd=ROOT)
    try:
        code = p.wait(timeout=STOP_LIMIT)
    except subprocess.TimeoutExpired:
        code = None
        p.stdin.close()   # its way out: EOF
        p.wait()
    took = time.perf_counter() - t0
    idle = code == 75 and took < STOP_LIMIT
    print("  stop   an idle -serve by ftrace -stop: exit %s in %.1f s   %s" % (code, took, "ok" if idle else "FAIL"))
    return good and idle


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_serve_shot"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    scenes = frame_scenes(a.out)
    ok = True
    print("frames:")
    r_cpu = None
    for label, flags, budget in CONFIGS:
        good, sep, common, amount = check_frames(exe, a.out, scenes, label, flags, budget)
        ok &= good
        if label == "R_cpu":
            r_cpu = (sep, common, budget, amount)
    ok &= check_loom(exe, a.out, scenes, *r_cpu)
    ok &= check_stop(exe, a.out, scenes)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
