"""Regression check: mode D refuses a fluorescent material on every kind of surface, not only a triangle's or a sphere's.

    D:/python314/python.exe -u tools/check_fluo_modes.py [--out <dir>] [--exe ftrace.exe]

Modes D, J and U render a fluorescent material as its elastic base only, so they refuse a scene a surface of which
shows one (main.cpp bdptUnsupportedFeature, from Scene::materialsShown). Through 0.474.0 the materials it counted
were the triangles' and spheres' alone, so fluorescence on an isosurface, a curve or a mesh instance (its asset's
material, or the instance's override) vanished from a mode-D image without a word. Renders a small box, lit by an
area light, with a fluorescent dye on one surface of each kind, in mode D under the default `-on-unsupported
error`, and requires each run refused (non-zero exit, the reason naming fluorescent materials); the same dye on a
sphere is the control. Then the dye defined but shown by nothing: mode D renders that scene (exit 0).
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NL = "\n"

HEAD = """scene { units meters  spectral 360 830 1 }
material "white" { type diffuse  reflect 0.75 }
material "dye"   { type fluorescent  reflect 0.05  absorb shortpass edge=480 slope=0.2 amp=1  emit gaussian center=560 sigma=25 amp=1  yield 0.9 }
quad { origin 0 0 0   u 1 0 0   v 0 0 1   material white }
light area { origin 0.35 0.985 0.35   u 0.3 0 0   v 0 0 0.3   normal 0 -1 0   power 60   spd preset:d65 }
camera "cam" {
    eye 0.5 0.5 1.9   look_at 0.5 0.3 0.5   up 0 1 0   fov_y 40
    film { res 32 24 }
}
"""

# An octahedron, the instance's asset.
OCTA = """v 1 0 0
v -1 0 0
v 0 1 0
v 0 -1 0
v 0 0 1
v 0 0 -1
f 1 3 5
f 3 2 5
f 2 4 5
f 4 1 5
f 3 1 6
f 2 3 6
f 4 2 6
f 1 4 6
"""

SURFACES = [
    ("sphere (the control)", 'sphere { center 0.5 0.2 0.5  radius 0.12  material dye }'),
    ("isosurface", """isosurface {
    material dye
    intersect {
        sphere { center 0.5 0.2 0.5  radius 0.12 }
        sphere { center 0.5 0.2 0.5  radius 0.15 }
    }
}"""),
    ("curve", 'curve "strand" { material dye  radius 0.01  point 0.5 0.05 0.5  point 0.5 0.4 0.5 }'),
    ("mesh instance, the asset's material", """mesh_asset "octa" { file "OCTA"  material dye }
mesh_instance { of "octa"  translate 0.5 0.2 0.5  scale 0.12 }"""),
    ("mesh instance, its override", """mesh_asset "octa" { file "OCTA"  material white }
mesh_instance { of "octa"  translate 0.5 0.2 0.5  scale 0.12  material dye }"""),
]


LIMIT = 120.0   # seconds a 32x24, 1-spp render may take before it is stopped


def render(exe, scene, out):
    """The render's (exit code, output); a render past LIMIT is stopped (`ftrace -stop`, never killed) and its exit
    code is None."""
    p = subprocess.Popen([exe, "-in", scene, "-o", out, "-mode", "D", "-device", "cpu", "-spp", "1"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                         errors="replace", cwd=ROOT)
    try:
        text, _ = p.communicate(timeout=LIMIT)
        return p.returncode, text
    except subprocess.TimeoutExpired:
        subprocess.run([exe, "-stop", str(p.pid)], capture_output=True, cwd=ROOT)
        try:
            text, _ = p.communicate(timeout=LIMIT)
        except subprocess.TimeoutExpired:   # it ignores the stop too: left running, named, never killed
            return None, "ftrace pid %d did not end after `ftrace -stop`; left running" % p.pid
        return None, text + "\n(stopped after %.0f s)" % LIMIT


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_fluo_modes"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    obj = os.path.join(a.out, "octa.obj")
    with open(obj, "w", encoding="utf-8", newline="") as f:
        f.write(OCTA)
    ok = True
    cases = SURFACES + [("nothing (the dye unused)", 'sphere { center 0.5 0.2 0.5  radius 0.12  material white }')]
    for k, (what, body) in enumerate(cases):
        scene = os.path.join(a.out, "fluo%d.ftsl" % k)
        with open(scene, "w", encoding="utf-8", newline="") as f:
            f.write(HEAD + body.replace("OCTA", obj.replace(os.sep, "/")) + NL)
        rc, text = render(exe, scene, os.path.join(a.out, "fluo%d.png" % k))
        refused = rc != 0 and "fluorescent materials" in text
        want = k < len(SURFACES)
        good = refused == want and (want or rc == 0)
        ok &= good
        print("  dye on %-38s mode D %s (exit %s)   %s"
              % (what + ":", "refused" if refused else "rendered", rc, "ok" if good else "FAIL"))
        if not good:
            print("    " + text[-600:].replace(NL, NL + "    "))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
