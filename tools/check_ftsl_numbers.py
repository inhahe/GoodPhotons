"""Regression check: a scene's numeric fields read a number, a constant record ref or a material property, and
refuse anything else -- never a stray word read as 0 (FTSL-DBLOF-SILENT).

    D:/python314/python.exe -u tools/check_ftsl_numbers.py [--out png/check_ftsl_numbers] [--exe ftrace.exe]

  refuse  a word that is no number, put in a field of each of the loader's readers -- a light's `power`
          (dblOf), a quad's `origin` (vec3Of), a film's `res` (a word read directly) -- fails the load
          (`-parseonly`), and the message names the field, the word and its line; so does a vector field
          written with fewer than three numbers; so do a `settle` field (read after the loader's last check
          of its errors), a `photons` count, a `scale` of two numbers, a mesh's `smooth` given a word (`off`
          turns smoothing off), `mode_spp D=fast` (with its own message), and a record ref in a field read
          before the records (a `pattern`'s), saying so.
  honour  a light's `power` given a record ref (`gainrec.gain(0.5)`) renders as the same light given the
          number it samples (CPU, mode R, bit for bit), and not black.

Exits 1 on any failure.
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

SCENE = """scene {{ units meters }}
gainrec = range 0-1 [
    gain 1 3
    interp linear
]
material "white" {{ type diffuse reflect whitewall 0.75 }}
quad {{ origin {origin}  u 1 0 0  v 0 1 0  material white }}
light area {{ origin 0.3 0.3 1.4  u 0.4 0 0  v 0 0.4 0  normal 0 0 -1  spd preset:bb6500  power {power} }}
camera "cam" {{ eye 0.5 0.5 3.0  look_at 0.5 0.5 0  up 0 1 0  fov_y 30  mode R  film {{ res {res} }} }}
"""
GOOD = {"origin": "0 0 0", "power": "10", "res": "24 24"}


def run(exe, text, path, extra):
    open(path, "w", encoding="utf-8").write(text)
    r = subprocess.run([exe, path] + extra, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_ftsl_numbers"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    ok = True

    code, out = run(exe, SCENE.format(**GOOD), os.path.join(a.out, "good.ftsl"), ["-parseonly"])
    if code != 0:
        print("the well-formed scene does not load:" + NL + out[-600:])
        return 1
    print("refuse:")
    # (field, what it is given, what the refusal quotes, its line). A word that is no number starts a new
    # statement unless quoted, so `origin 0 0 zero` is `origin 0 0` and a stray key: a vector field written
    # short is refused as such.
    for k, (field, bad, quoted, line) in enumerate((("power", "banana", "power banana", 8),
                                                    ("origin", '0 0 "z"', "origin z", 7),
                                                    ("origin", "0 0 zero", "origin 0 0", 7),
                                                    ("res", "24x24 24", "res 24x24", 9))):
        fields = dict(GOOD)
        fields[field] = bad
        code, out = run(exe, SCENE.format(**fields), os.path.join(a.out, "bad_%d.ftsl" % k), ["-parseonly"])
        said = "`%s` on line %d" % (quoted, line)
        good = code != 0 and said in out
        ok &= good
        print("  %-7s %-10s %s" % (field, bad, "refused, naming it" if good else "NOT REFUSED AS IT SHOULD BE:" + NL +
                                    out[-400:]))

    # A block added to the well-formed scene, and what the refusal must say (or None: it must load).
    torus = os.path.join(ROOT, "scenes", "torus_fat.obj").replace(chr(92), "/")
    mesh = 'mesh {{ file "%s"  material white  %s }}' % (torus, "{}")
    for label, extra, said in (
            ("a settle field", "settle {\n    iterations banana\n}", "`iterations banana`"),
            ("render photons", "render { photons lots }", "`photons lots`"),
            ("mesh scale 1 2", mesh.format("scale 1 2"), "takes one number (uniform) or three"),
            ("mesh smooth word", mesh.format('smooth "fourty"'), "`smooth fourty`"),
            ("mesh smooth off", mesh.format("smooth off"), None),
            ("mode_spp D=fast", "render { mode_spp D=fast }", "mode_spp takes D=<x> and/or J=<y>"),
            ("ref before records", 'pattern "s" { type bands axis x freq gainrec.gain(0.5) }',
             "read before the scene's records and materials")):
        code, out = run(exe, SCENE.format(**GOOD) + extra + NL, os.path.join(a.out, "extra.ftsl"), ["-parseonly"])
        good = (code == 0) if said is None else (code != 0 and said in out)
        ok &= good
        print("  %-19s %s" % (label, ("loads" if said is None else "refused, saying so") if good else
                                  "WRONG:" + NL + out[-400:]))

    print("honour:")
    imgs = {}
    for tag, power in (("ref", "gainrec.gain(0.5)"), ("num", "2")):
        fields = dict(GOOD)
        fields["power"] = power
        png = os.path.join(a.out, "power_%s.png" % tag)
        code, out = run(exe, SCENE.format(**fields), os.path.join(a.out, "power_%s.ftsl" % tag),
                        ["-device", "cpu", "-mode", "R", "-spp", "2", "-hdr", "-no-meter", "-seed", "3", "-o", png])
        if code != 0 or not os.path.exists(png[:-4] + ".pfm"):
            print("  power %s failed:%s%s" % (power, NL, out[-400:]))
            ok = False
            continue
        imgs[tag] = read_pfm(png[:-4] + ".pfm", top_down=False)
    if len(imgs) == 2:
        same = bool(np.array_equal(imgs["ref"], imgs["num"]))
        lit = float(imgs["num"].sum()) > 0.0
        ok &= same and lit
        print("  power gainrec.gain(0.5) against power 2: %s" % ("the same image" if same and lit else
                                                               "DIFFERENT (light %g against %g)" % (
                                                                   float(imgs["ref"].sum()), float(imgs["num"].sum()))))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
