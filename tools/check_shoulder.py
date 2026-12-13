"""Regression check: the tone map's highlight shoulder (0.475.0) -- `-shoulder`, `film { shoulder }`.

    D:/python314/python.exe -u tools/check_shoulder.py [--exe ftrace.exe]
        [--before scraps/ftrace_before.exe] [--out png/check_shoulder]

The 8-bit tone map used to be `clamp(srgbGamma(lin * exposure))`, a hard clip. It now rolls off
above a knee k (color.h toneShoulder: a pixel whose brightest exposed channel m exceeds k is scaled,
all three channels alike, so m lands on k + (1-k)(m-k)/((m-k)+(1-k))), k = 0.9 by default. Checked:

  1. OFF IS THE OLD TONE MAP. `-shoulder off` reproduces `--before` (the binary before the shoulder)
     byte for byte: modes R and D on the CPU and the GPU, mode B on the CPU, and the raster preview
     on both. (Skipped when no --before is given.)
  2. THE DEFAULT TOUCHES ONLY HIGHLIGHTS. Against `-shoulder off` on the same render: the `-hdr` PFM
     is byte-identical (the scene-linear outputs do not see the shoulder); every pixel whose exposed
     brightest channel is at or below the knee is unchanged (the exposure is the auto-exposure
     filmToRgb8 computes, re-derived from the PFM); no channel of any pixel is brighter; and fewer
     pixels are pure white. It prints the share of pixels left identical and of pure white ones.
  3. PER CAMERA, AND THE COMMAND LINE WINS. A scene whose two cameras (one view) say `film {
     shoulder 0.95 }` and `film { shoulder off }` renders each with its own: in mode R (one camera
     at a time), each matches a render of that camera alone with the same knee given as
     `-shoulder`; in mode B's shared flight (one pass, the writes looping over the cameras), on the
     CPU and the GPU, each camera's PNG is its own checkpoint developed by `-topng -shoulder` with its
     knee, and not with the other's; in the raster preview, each matches that camera alone. Then
     `-shoulder 0.8` on the command line overrides both films, the same three ways. A knee outside
     (0, 1) or a word other than `off` is refused, in the film and on both command lines.
  4. THE GPU RASTER'S TONE TAIL IS THE CPU'S. `ftrace -checkrastertone` checks the curve itself and
     runs the CUDA rasterizer's tone kernel and the host's tone tail on one HDR buffer (knees 0.6,
     0.9, 0.95 and off, three exposures, the see-through composite on and off): the bytes must be
     the same. Whole raster frames from the two backends never were byte-identical -- their geometry
     is float on the GPU and double on the CPU, so a few edge pixels go to different triangles
     (known-issues.md, 0.98.x) -- so the frames' differing pixel counts are only printed, with the
     shoulder off, at the default and at 0.6, on this check's scene and two of the repository's.

Renders are run with the live window minimized (the repo's rule); a raster preview of one camera
stays in its viewer once written, so it is stopped with `ftrace -stop <pid>`, never killed.
Exits 1 on any failure.
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfm import read_pfm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
KNEE = 0.9

BOX = """
scene { units meters  spectral 360 830 1 }
material "white" { type diffuse reflect whitewall 0.75 }
material "red"   { type diffuse reflect redwall }
material "green" { type diffuse reflect greenwall }
material "gold"  { type glossy reflect rgb 0.9 0.7 0.25 roughness 0.08 }
material "hot"   { type diffuse reflect rgb 0.02 0.02 0.02 emit preset:bb2800 }
quad { origin 0 0 0   u 1 0 0   v 0 0 1   material white }
quad { origin 0 1 0   u 0 0 1   v 1 0 0   material white }
quad { origin 0 0 0   u 0 1 0   v 1 0 0   material white }
quad { origin 0 0 0   u 0 0 1   v 0 1 0   material red }
quad { origin 1 0 0   u 0 1 0   v 0 0 1   material green }
sphere { center 0.3 0.2 0.45   radius 0.2    material gold }
sphere { center 0.72 0.12 0.6  radius 0.12   material hot }
light area { origin 0.35 0.999 0.35   u 0.3 0 0   v 0 0 0.3   spd preset:bb6500 }
"""
VIEW = "eye 0.5 0.55 2.2   look_at 0.5 0.45 0.5   up 0 1 0   fov_y 40"


def camera(name, film_extra=""):
    return 'camera "%s" { %s  film { res 128 96 %s } }' % (name, VIEW, film_extra)


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text.strip() + NL)


def run(exe, args, out=None, wait_png=None):
    """Run `exe args`, its output in `<out>.log` (or `<wait_png>.log`). With `wait_png`, a raster
    preview that stays in its viewer once `[raster] done` is logged is stopped with -stop. Returns
    (exit code, log text)."""
    log = (wait_png or out or os.path.join(ROOT, "scraps", "_check_shoulder")) + ".log"
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([exe] + args, stdout=lf, stderr=subprocess.STDOUT)
    t0 = time.time()
    while p.poll() is None:
        if wait_png:
            text = open(log, encoding="utf-8", errors="replace").read()
            if "[raster] done" in text and os.path.exists(wait_png):
                subprocess.run([exe, "-stop", str(p.pid)], capture_output=True, timeout=200)
                p.wait(timeout=200)
                break
        if time.time() - t0 > 900:
            subprocess.run([exe, "-stop", str(p.pid)], capture_output=True, timeout=200)
            p.wait(timeout=200)
            break
        time.sleep(0.25)
    return p.returncode, open(log, encoding="utf-8", errors="replace").read()


def png(path):
    return np.asarray(Image.open(path).convert("RGB")) if os.path.exists(path) else None


def fresh(*paths):
    for p in paths:
        for q in (p, p + ".ftbuf", os.path.splitext(p)[0] + ".pfm"):
            if os.path.exists(q):
                os.remove(q)


class Check:
    def __init__(self):
        self.ok = True

    def say(self, good, text):
        self.ok &= bool(good)
        print("%s: %s" % ("ok" if good else "FAIL", text))
        sys.stdout.flush()


def render(exe, scene, out, args):
    """A real render of `scene` to `out` (live window minimized). Returns (image or None, log)."""
    fresh(out)
    rc, log = run(exe, ["-in", scene, "-o", out, "-window-min"] + args, out=out)
    return (png(out) if rc == 0 else None), log


def raster(exe, scene, out, args):
    """A raster preview of `scene` to `out`. Returns (image or None, log)."""
    fresh(out)
    rc, log = run(exe, ["-in", scene, "-o", out, "-raster", "-window-min"] + args, wait_png=out)
    return png(out), log


def same(a, b):
    return a is not None and b is not None and a.shape == b.shape and np.array_equal(a, b)


def describe(a, b):
    if a is None or b is None:
        return "missing image"
    if a.shape != b.shape:
        return "shapes %s vs %s" % (a.shape, b.shape)
    d = np.abs(a.astype(int) - b.astype(int))
    return "%d of %d pixels differ, by up to %d levels" % (int((d.max(axis=2) > 0).sum()),
                                                          d.shape[0] * d.shape[1], int(d.max()))


def white(img):
    return float((img == 255).all(axis=2).mean())


def auto_exposure(lin):
    """filmToRgb8's auto-exposure: 0.9 over the 99th percentile of max(r, g, b, 0)."""
    lum = np.maximum(lin.max(axis=2), 0.0).ravel()
    k = int(0.99 * (lum.size - 1))
    p99 = float(np.partition(lum, k)[k])
    return 0.9 / p99 if p99 > 0 else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_shoulder"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--before", default=os.path.join(ROOT, "scraps", "ftrace_before.exe"))
    a = ap.parse_args()
    a.exe = os.path.abspath(a.exe)          # CreateProcess wants a full path for a relative one
    d = os.path.abspath(a.out).replace(chr(92), "/")
    os.makedirs(d, exist_ok=True)
    one = d + "/one.ftsl"
    two = d + "/two.ftsl"
    write(one, BOX + camera("cam"))
    write(two, BOX + camera("a", "shoulder 0.95") + NL + camera("b", "shoulder off"))
    ck = Check()

    real = [("R_cpu", ["-mode", "R", "-device", "cpu", "-spp", "16"]),
            ("R_gpu", ["-mode", "R", "-device", "gpu", "-spp", "16"]),
            ("D_cpu", ["-mode", "D", "-device", "cpu", "-spp", "8"]),
            ("D_gpu", ["-mode", "D", "-device", "gpu", "-spp", "8"]),
            ("B_cpu", ["-mode", "B", "-device", "cpu", "-n", "2000000"])]
    rast = [("raster_cpu", ["-device", "cpu"]), ("raster_gpu", ["-device", "gpu"])]

    # --- 1. -shoulder off is the binary before the shoulder ------------------------------------
    print("== 1. -shoulder off reproduces the binary before the shoulder ==")
    if a.before and os.path.exists(a.before):
        before = os.path.abspath(a.before)
        for tag, args in real + rast:
            f = raster if tag.startswith("raster") else render
            old, _ = f(before, one, "%s/before_%s.png" % (d, tag), args)
            new, log = f(a.exe, one, "%s/off_%s.png" % (d, tag), args + ["-shoulder", "off"])
            good = same(old, new)
            if not good and old is not None and new is not None:
                again, _ = f(before, one, "%s/before2_%s.png" % (d, tag), args)
                if not same(old, again):
                    ck.say(False, "%s: the binary before is not deterministic here (%s), so this "
                                  "comparison cannot be made" % (tag, describe(old, again)))
                    continue
            ck.say(good, "%s: -shoulder off against the binary before: %s" % (
                tag, "byte-identical" if good else describe(old, new)))
    else:
        print("(skipped: no --before binary at %s)" % a.before)

    # --- 2. the default touches only highlights --------------------------------------------------
    # At the scene's own exposure, and two stops over it (-ev 4), where every mode has pure white
    # to take back -- at its own exposure mode R's frame has none to begin with.
    print("== 2. the default knee touches only what lies above it ==")
    stats = []

    def whites(tag, off, dflt):
        wo, wd = white(off), white(dflt)
        ck.say(wd < wo if wo > 0 else wd == 0,
               "%s: pure white %.3f%% of pixels without the shoulder, %.3f%% with it" % (tag, 100 * wo, 100 * wd))
        return wo, wd

    for ev in ("1", "4"):
        for tag, args in real:
            tag = "%s_ev%s" % (tag, ev)
            offp, defp = "%s/hdr_off_%s.png" % (d, tag), "%s/hdr_def_%s.png" % (d, tag)
            off, _ = render(a.exe, one, offp, args + ["-ev", ev, "-hdr", "-shoulder", "off"])
            dflt, log = render(a.exe, one, defp, args + ["-ev", ev, "-hdr"])
            pfo, pfd = offp[:-4] + ".pfm", defp[:-4] + ".pfm"
            if off is None or dflt is None or not os.path.exists(pfo) or not os.path.exists(pfd):
                ck.say(False, "%s: a render failed%s%s" % (tag, NL, log[-1500:]))
                continue
            with open(pfo, "rb") as f1, open(pfd, "rb") as f2:
                ck.say(f1.read() == f2.read(), "%s: the -hdr PFM is the same with and without the shoulder" % tag)
            lin = read_pfm(pfd, top_down=True)
            m = lin.max(axis=2) * auto_exposure(lin) * float(ev)
            below = m <= KNEE * (1 - 1e-5)        # float32 PFM: a hair of margin at the knee itself
            diff = (dflt != off).any(axis=2)
            ck.say(not diff[below].any(), "%s: every pixel at or below the knee is unchanged (%d of %d "
                   "pixels below it; %d of those differ)" % (tag, int(below.sum()), below.size,
                                                             int(diff[below].sum())))
            ck.say(bool((dflt <= off).all()), "%s: no channel is brighter than without the shoulder" % tag)
            wo, wd = whites(tag, off, dflt)
            stats.append((tag, 1.0 - float(diff.mean()), wo, wd))
    for tag, args in rast:
        off, _ = raster(a.exe, one, "%s/r_off_%s.png" % (d, tag), args + ["-shoulder", "off"])
        dflt, _ = raster(a.exe, one, "%s/r_def_%s.png" % (d, tag), args)
        if off is None or dflt is None:
            ck.say(False, "%s: a raster preview failed" % tag)
            continue
        diff = (dflt != off).any(axis=2)
        ck.say(bool((dflt <= off).all()), "%s: no channel is brighter than without the shoulder" % tag)
        wo, wd = whites(tag, off, dflt)
        stats.append((tag, 1.0 - float(diff.mean()), wo, wd))
    if stats:
        print("   %-12s %14s %14s %14s" % ("case", "px identical", "white (off)", "white (0.9)"))
        for tag, ident, wo, wd in stats:
            print("   %-12s %13.3f%% %13.3f%% %13.3f%%" % (tag, 100 * ident, 100 * wo, 100 * wd))

    # --- 3. per camera, and the command line wins ------------------------------------------------
    print("== 3. each camera's film knee, and -shoulder over them all ==")
    for cli, ka, kb in ((None, "0.95", "off"), ("0.8", "0.8", "0.8")):
        extra = ["-shoulder", cli] if cli else []
        lab = "-shoulder %s" % cli if cli else "the films' own"
        # mode R: one camera at a time (runRender)
        base = "%s/two_R%s.png" % (d, cli or "")
        fresh(base[:-4] + "_a.png", base[:-4] + "_b.png")
        rc, log = run(a.exe, ["-in", two, "-o", base, "-camera", "all", "-window-min", "-mode", "R",
                              "-device", "cpu", "-spp", "16"] + extra, out=base)
        ia, ib = png(base[:-4] + "_a.png"), png(base[:-4] + "_b.png")
        sa, _ = render(a.exe, two, "%s/solo_R_a%s.png" % (d, ka), ["-camera", "a", "-mode", "R", "-device",
                                                                   "cpu", "-spp", "16", "-shoulder", ka])
        sb, _ = render(a.exe, two, "%s/solo_R_b%s.png" % (d, kb), ["-camera", "b", "-mode", "R", "-device",
                                                                   "cpu", "-spp", "16", "-shoulder", kb])
        ck.say(same(ia, sa), "mode R, %s: camera a is camera a alone at -shoulder %s (%s)" % (
            lab, ka, "byte-identical" if same(ia, sa) else describe(ia, sa)))
        ck.say(same(ib, sb), "mode R, %s: camera b is camera b alone at -shoulder %s (%s)" % (
            lab, kb, "byte-identical" if same(ib, sb) else describe(ib, sb)))
        if not cli:
            ck.say(ia is not None and ib is not None and not np.array_equal(ia, ib),
                   "mode R: the two cameras' images differ (one view, two knees)")
        # mode B's shared flight: each camera's PNG is its checkpoint developed at its own knee
        for dev in ("cpu", "gpu"):
            base = "%s/two_B%s_%s.png" % (d, cli or "", dev)
            fresh(base[:-4] + "_a.png", base[:-4] + "_b.png")
            rc, log = run(a.exe, ["-in", two, "-o", base, "-camera", "all", "-window-min", "-mode", "B",
                                  "-device", dev, "-n", "2000000", "-checkpoint"] + extra, out=base)
            ck.say("shared model-B pass" in log, "mode B %s, %s: the two cameras rode one shared flight"
                   % (dev, lab))
            for cam, k, other in (("a", ka, kb), ("b", kb, ka)):
                img = png("%s_%s.png" % (base[:-4], cam))
                own = "%s/dev_B%s_%s_%s.png" % (d, cli or "", dev, cam)
                wrong = "%s/devx_B%s_%s_%s.png" % (d, cli or "", dev, cam)
                fresh(own, wrong)
                run(a.exe, ["-topng", "%s_%s.png.ftbuf" % (base[:-4], cam), own, "-shoulder", k], out=own)
                ck.say(same(img, png(own)), "mode B %s, %s: camera %s's PNG is its checkpoint at -shoulder %s"
                       " (%s)" % (dev, lab, cam, k, "byte-identical" if same(img, png(own)) else describe(img, png(own))))
                if k != other:
                    run(a.exe, ["-topng", "%s_%s.png.ftbuf" % (base[:-4], cam), wrong, "-shoulder", other],
                        out=wrong)
                    ck.say(png(wrong) is not None and not same(img, png(wrong)),
                           "mode B %s, %s: ... and not at the other camera's %s" % (dev, lab, other))
        # the raster preview, both backends
        for dev in ("cpu", "gpu"):
            base = "%s/two_raster%s_%s.png" % (d, cli or "", dev)
            fresh(base[:-4] + "_a.png", base[:-4] + "_b.png")
            run(a.exe, ["-in", two, "-o", base, "-camera", "all", "-raster", "-window-min", "-device", dev]
                + extra, out=base)
            for cam, k in (("a", ka), ("b", kb)):
                img = png("%s_%s.png" % (base[:-4], cam))
                solo, _ = raster(a.exe, two, "%s/solo_raster_%s_%s%s.png" % (d, dev, cam, k),
                                 ["-camera", cam, "-device", dev, "-shoulder", k])
                ck.say(same(img, solo), "raster %s, %s: camera %s is camera %s alone at -shoulder %s (%s)" % (
                    dev, lab, cam, cam, k, "byte-identical" if same(img, solo) else describe(img, solo)))
    # refusals
    for bad in ("1.5", "0", "-0.2", "soft"):
        p = "%s/bad.ftsl" % d
        write(p, BOX + camera("c", "shoulder %s" % bad))
        out = "%s/bad.png" % d
        fresh(out)
        rc, log = run(a.exe, ["-in", p, "-o", out, "-window-min", "-mode", "R", "-spp", "1"], out=out)
        ck.say(rc != 0 and not os.path.exists(out) and "shoulder" in log,
               "film { shoulder %s } is refused (exit %d)" % (bad, rc))
        rc, log = run(a.exe, ["-in", one, "-o", out, "-window-min", "-mode", "R", "-spp", "1",
                              "-shoulder", bad], out=out)
        ck.say(rc != 0 and not os.path.exists(out) and "-shoulder" in log,
               "-shoulder %s is refused (exit %d)" % (bad, rc))
    ftbuf = "%s/two_B_cpu_a.png.ftbuf" % d
    out = "%s/bad_topng.png" % d
    fresh(out)
    rc, log = run(a.exe, ["-topng", ftbuf, out, "-shoulder", "2"], out=out)
    ck.say(rc == 2 and not os.path.exists(out), "-topng -shoulder 2 is refused (exit %d)" % rc)

    # --- 4. the GPU raster's tone tail is the CPU's ---------------------------------------------
    # Whole frames from the two rasterizers were never byte-identical: their geometry runs in float
    # and double, so a few edge pixels go to different triangles (known-issues, 0.98.x). What IS an
    # exact twin is the tone tail, so -checkrastertone feeds both the same HDR buffer and compares
    # bytes. The whole-frame CPU/GPU differences are printed beside it, with and without the
    # shoulder, to show the shoulder adds none worth the name.
    print("== 4. the GPU rasterizer's tone tail writes the CPU's bytes ==")
    rc, log = run(a.exe, ["-checkrastertone"], out="%s/checkrastertone" % d)
    for line in log.splitlines():
        if line.startswith("[checkrastertone]"):
            print("   " + line)
    ck.say(rc == 0, "-checkrastertone: the shoulder's curve, and the GPU tone tail against the host's "
                    "on one HDR buffer (exit %d)" % rc)
    scenes = [("check", one), ("cornell", os.path.join(ROOT, "scenes", "cornell.ftsl")),
              ("raster_bench", os.path.join(ROOT, "scenes", "_raster_bench.ftsl"))]
    for name, sc in scenes:
        if not os.path.exists(sc):
            print("(no %s)" % sc)
            continue
        counts = []
        for knee in ("off", None, "0.6"):
            extra = ["-shoulder", knee] if knee else []
            tag = "%s_%s" % (name, knee or "default")
            cpu, _ = raster(a.exe, sc, "%s/r4_cpu_%s.png" % (d, tag), ["-device", "cpu"] + extra)
            gpu, glog = raster(a.exe, sc, "%s/r4_gpu_%s.png" % (d, tag), ["-device", "gpu"] + extra)
            ck.say("GPU rasterizer" in glog, "%s: the GPU frame came from the GPU rasterizer" % tag)
            n = int((cpu != gpu).any(axis=2).sum()) if cpu is not None and gpu is not None else -1
            counts.append("%s %d" % (knee or "0.9", n))
        print("   %s: pixels where the CPU and GPU frames differ, by knee: %s (of %d)" % (
            name, ", ".join(counts), cpu.shape[0] * cpu.shape[1] if cpu is not None else 0))

    print("PASS" if ck.ok else "FAILED")
    return 0 if ck.ok else 1


if __name__ == "__main__":
    sys.exit(main())
