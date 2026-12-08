"""Regression check: mode R on the RT cores (-rtcores; GPU-RT-CORES) renders what the CUDA walk renders.

    D:/python314/python.exe -u tools/check_rtcores.py [--out png/check_rtcores] [--exe ftrace.exe]

The OptiX render build (optix_render.h) runs the renderer's own device code with its walks traced on the RT
cores. The samples draw the same random numbers, so the two images differ only where a ray's hit came out
of the hardware's triangle test a rounding apart from the CUDA walk's -- a grazing ray, an edge -- and the
path went on differently: a few pixels, never the image's level.

  match     each scene below, mode R on the GPU with -rtcores on and with -rtcores off (same seed): the on
            run says it traced on the RT cores with the stack its case can reach (the split loops' for
            split alone: FTRACE_RTCORES_DEBUG=1 prints it), and the two HDR images agree -- the whole image's light
            within 0.2 %, and all but 0.5 % of the pixels within 1 % of the pixel -- at 64 spp. Times
            both (the render's own report), for the record.
              box    a quad cornell box, an area light, a glass torus mesh and instanced tori (an asset
                     under three placements, one glossy), with -heroc 4
              split  the box with -herosplit: a hero bundle splits at the glass (the split loops, which a
                     render without -herosplit sizes its stack without)
              split1 the same with -heroc 1: no bundle, so no split loop, and the smaller stack
              fog    the same box filled with a homogeneous scattering medium
              curv   scenes/pattern_curvature.ftsl: patterns of curvature on instanced tori
              meshes scenes/rtbench_meshes.ftsl at 320x180: 2.4 M triangles, glass, a textured glTF asset
              sphere the box with a glass sphere for the torus, and a turned diffuse one (custom primitives:
                     the CUDA walk's own sphere test in the intersection program)
              iso    the box with an isosurface (a noisy blob) for the torus (its record kept from the
                     intersection program, not traced again)
              gallery scenes/gallery.ftsl at 320x180: spheres, isosurfaces, glass, a mirror
  refuse    a scene with a curve: -rtcores on fails and names it; -rtcores auto renders it with the
            CUDA walk and says so.

Exits 1 on any failure; skips (and passes) without a CUDA device or a build without OptiX.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pfm import read_pfm  # noqa: E402

BOX = """scene {{ units meters  spectral 360 830 1 }}
material "white" {{ type diffuse reflect whitewall 0.75 }}
material "red"   {{ type diffuse reflect redwall }}
material "green" {{ type diffuse reflect greenwall }}
material "glass" {{ type dielectric ior glass:SF10 }}
material "steel" {{ type glossy reflect rgb 0.86 0.86 0.88 roughness 0.3 }}
quad {{ origin 0 0 0   u 1 0 0   v 0 0 1   material white }}
quad {{ origin 0 1 0   u 0 0 1   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 1 0   v 1 0 0   material white }}
quad {{ origin 0 0 0   u 0 0 1   v 0 1 0   material red   }}
quad {{ origin 1 0 0   u 0 1 0   v 0 0 1   material green }}
mesh "glass_torus" {{ file "{torus}"  translate 0.5 0.3 0.45  rotate -60 0 0  scale 0.55  material glass }}
mesh_asset "torus" {{ file "{torus}"  material white }}
mesh_instance {{ of "torus"  translate 0.2 0.12 0.75  rotate -80 0 0  scale 0.3 }}
mesh_instance {{ of "torus"  translate 0.8 0.12 0.75  rotate -80 0 0  scale 0.3  material steel }}
mesh_instance {{ of "torus"  translate 0.5 0.7 0.3   rotate 0 0 30   scale 0.25 }}
{medium}
light area {{
    origin 0.35 0.999 0.35   u 0.3 0 0   v 0 0 0.3   normal 0 -1 0
    spd preset:bb6500
}}
camera "cam" {{
    eye 0.5 0.5 2.7   look_at 0.5 0.5 0.5   up 0 1 0   fov_y 40
    mode R
    film {{ res 192 192 }}
}}
"""
SPHERE = BOX.replace('mesh "glass_torus"', 'sphere {{ center 0.5 0.3 0.45  radius 0.2  material glass }}\n'
                     'sphere {{ center 0.2 0.5 0.3  radius 0.12  rotate 30 40 0  material white }}\n# mesh "glass_torus"')
ISO = BOX.replace('mesh "glass_torus"', 'isosurface {{ material steel  translate 0.5 0.3 0.45  scale 0.2\n'
                  '    function {{ expr "r - 0.8 - 0.15*noise(3*x, 3*y, 3*z)" }}\n'
                  '    contained_by {{ min -1.2 -1.2 -1.2  max 1.2 1.2 1.2 }}  max_gradient 3 }}\n# mesh "glass_torus"')
CURVE = BOX.replace('mesh "glass_torus"', 'curve {{ material white  radius 0.01  point 0.3 0.1 0.4  point 0.5 0.4 0.5'
                    '  point 0.7 0.2 0.6 }}\n# mesh "glass_torus"')


def run(exe, scene, png, extra, env=None):
    cmd = [exe, "-in", scene, "-device", "gpu", "-mode", "R", "-hdr", "-no-meter", "-seed", "7", "-o", png] + extra
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                          env=dict(os.environ, **(env or {})))


def seconds(out):
    """The render's own time, from its last `[spp] n / n, <time>` line, in seconds."""
    m = re.findall(r"\[spp\] \d+ / \d+, (?:(\d+):)?(\d+(?:\.\d+)?)s?", out)
    if not m:
        return float("nan")
    mins, secs = m[-1]
    return (float(mins) * 60.0 if mins else 0.0) + float(secs)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_rtcores"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    torus = os.path.join(ROOT, "scenes", "torus_fat.obj").replace(chr(92), "/")
    scenes = {}
    for name, medium in (("box", ""), ("fog", "medium { sigma_t 0.6  albedo 0.85  g 0.0 }")):
        p = os.path.join(a.out, name + ".ftsl")
        open(p, "w", encoding="utf-8").write(BOX.format(torus=torus, medium=medium))
        scenes[name] = (p, ["-spp", "64"] + (["-heroc", "4"] if name == "box" else []))
        if name == "box":
            scenes["split"] = (p, ["-spp", "64", "-heroc", "4", "-herosplit"])
            scenes["split1"] = (p, ["-spp", "64", "-heroc", "1", "-herosplit"])
    scenes["curv"] = (os.path.join(ROOT, "scenes", "pattern_curvature.ftsl"), ["-spp", "64", "-r", "360", "200"])
    scenes["meshes"] = (os.path.join(ROOT, "scenes", "rtbench_meshes.ftsl"), ["-spp", "64", "-r", "320", "180"])
    for name, text in (("sphere", SPHERE), ("iso", ISO)):
        p = os.path.join(a.out, name + ".ftsl")
        open(p, "w", encoding="utf-8").write(text.format(torus=torus, medium=""))
        scenes[name] = (p, ["-spp", "64", "-heroc", "4"])
    scenes["gallery"] = (os.path.join(ROOT, "scenes", "gallery.ftsl"), ["-spp", "64", "-r", "320", "180"])

    probe = run(exe, scenes["box"][0], os.path.join(a.out, "probe.png"), ["-spp", "1", "-rtcores", "on"])
    text = probe.stdout + probe.stderr
    low = text.lower()
    if "without the optix render build" in low or "no cuda" in low or "-> cpu" in low:
        print("skipped: no CUDA device, or an ftrace built without OptiX" + NL + "PASS")
        return 0

    ok = True
    rows = []
    for name, (scene, extra) in scenes.items():
        imgs, times = {}, {}
        for mode in ("on", "off"):
            png = os.path.join(a.out, "%s_%s.png" % (name, mode))
            r = run(exe, scene, png, extra + ["-rtcores", mode], {"FTRACE_RTCORES_DEBUG": "1"} if mode == "on" else None)
            out = r.stdout + r.stderr
            if r.returncode != 0 or not os.path.exists(png[:-4] + ".pfm"):
                print("%-7s -rtcores %s failed (exit %d)%s%s" % (name, mode, r.returncode, NL, out[-600:]))
                ok = False
                break
            if mode == "on" and "[rtcores] mode R traces on the RT cores" not in out:
                print("%-7s -rtcores on did not trace on the RT cores:%s%s" % (name, NL, out[-600:]))
                ok = False
            if mode == "on":
                # The stack it rendered with: the last one set (the decision sizes it for -herosplit, the render
                # then for what it can reach).
                sized = re.findall(r"\[rtcores\] stack a thread [\d.]+ KB \((with|without) the split loops\)", out)
                want = "with" if name == "split" else "without"
                if not sized or sized[-1] != want:
                    print("%-7s rendered with the stack %s the split loops, not %s" % (
                        name, sized[-1] if sized else "(none printed)", want))
                    ok = False
            imgs[mode] = read_pfm(png[:-4] + ".pfm", top_down=False).astype(np.float64)
            times[mode] = seconds(out)
        if len(imgs) < 2:
            continue
        x, y = imgs["off"], imgs["on"]
        lum = lambda im: im.sum(axis=-1)   # a pixel's light, its channels together
        total = abs(lum(y).sum() - lum(x).sum()) / max(abs(lum(x).sum()), 1e-30)
        ref = np.maximum(np.abs(lum(x)), 1e-3 * max(float(np.abs(lum(x)).max()), 1e-30))
        frac = float((np.abs(lum(y) - lum(x)) / ref > 0.01).mean())
        good = total <= 0.002 and frac <= 0.005
        ok &= good
        rows.append("%-7s light %+.4f%%, pixels off by >1%% %.3f%%   CUDA %.2f s, RT cores %.2f s   %s"
                    % (name, 100.0 * (lum(y).sum() - lum(x).sum()) / max(abs(lum(x).sum()), 1e-30),
                       100.0 * frac, times["off"], times["on"], "ok" if good else "FAIL"))
    print("match:")
    for r in rows:
        print("  " + r)

    crv = os.path.join(a.out, "curve.ftsl")
    open(crv, "w", encoding="utf-8").write(CURVE.format(torus=torus, medium=""))
    on = run(exe, crv, os.path.join(a.out, "curve_on.png"), ["-spp", "1", "-rtcores", "on"])
    auto = run(exe, crv, os.path.join(a.out, "curve_auto.png"), ["-spp", "1", "-rtcores", "auto"])
    refused = on.returncode != 0 and "curves" in (on.stdout + on.stderr)
    fell = auto.returncode == 0 and "takes the CUDA walk: it holds curves" in (auto.stdout + auto.stderr)
    print("refuse:  -rtcores on %s, -rtcores auto %s" % ("refused" if refused else "DID NOT REFUSE",
                                                         "took the CUDA walk" if fell else "DID NOT FALL BACK"))
    ok &= refused and fell
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
