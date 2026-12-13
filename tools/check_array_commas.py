"""Regression check: a comma in an array literal or a bracketed `data` takes the value syntax's role (FTSL-ARRAY-COMMA).

    D:/python314/python.exe -u tools/check_array_commas.py [--out png/check_array_commas] [--exe ftrace.exe]

The locked value syntax (loom/grammar/values.py, and loom's Grid text) gives a comma in `[ ... ]` a role
decided by its neighbours: between lone entries it only separates them, between runs of space-joined entries
it ends a row, and beside nested groups it only separates. ftrace's lexer leaves a comma glued to its number,
so before 0.475.1 every comma there was refused ("non-numeric entry '0,'").

  same     each comma spelling renders bit for bit as its comma-free twin (CPU, mode R, the -hdr PFM): a 1-D
           literal (`[0.2, 0.8](u)`, `[0.2,0.8](u)`, a comma standing alone), a 2-D one whose commas end rows
           (`[0.1 0.5, 0.9 0.3](u,v)`), one whose commas separate groups (`[[0.1 0.5], [0.9 0.3]](u,v)`), a 3-D
           one whose comma parts runs of groups side by side (`[[a][b], [c][d]]` is `[[[a][b]][[c][d]]]`, as a
           record's stop ladder reads it: COMMA-RULES, the user's call), and a literal composed into another's
           sample call (`[0.2 0.8]([0, 1](u))`).
  shape    a grid's bracketed `data [0 1 2, 3 4 5]` is 2 x 3 (a `shape 3 2` beside it is refused, naming 2 3;
           `shape 2 3` loads), and a scatter's `data [0 0 1, 1 1 2]` is two samples of three (`dim 2` loads,
           `dim 1` is refused for its groups of 3).
  refuse   a ragged row (`[0 0.5, 1](u)`), a comma with no entry before it (`[, 0 1]`, `[0,, 1]`) or after it
           (`[0 1,]`), each with its own message; a comma inside parentheses stays in its entry, so
           `[clamp(u,0,1) 1](u)` is refused whole, as a non-number; and an unsaturated `roughness [0, 1]` asks
           for its sample call, as `roughness [0 1]` does, rather than being dropped.

Exits 1 on any failure.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from pfm import read_pfm  # noqa: E402

SCENE = """material "m" {{ type diffuse  reflect {reflect} }}
quad {{ origin -1 -1 0  u 2 0 0  v 0 2 0  material m }}
light sphere {{ center 0 1.2 1.5  radius 0.2  spd preset:bb5000  power 20 }}   # out of the camera's view
camera "cam" {{ eye 0 0 3  look_at 0 0 0  up 0 1 0  fov_y 45  mode R  film {{ res 24 24 }} }}
{extra}"""

# (what, comma spelling, comma-free twin) of a `reflect` value.
SAME = [
    ("a 1-D literal, commas after entries", "[0.2, 0.8](u)", "[0.2 0.8](u)"),
    ("a 1-D literal, commas joining entries", "[0.2,0.5,0.8](u)", "[0.2 0.5 0.8](u)"),
    ("a 1-D literal, a comma standing alone", "[0.2 , 0.8](u)", "[0.2 0.8](u)"),
    ("a 2-D literal whose commas end rows", "[0.1 0.5, 0.9 0.3](u,v)", "[[0.1 0.5][0.9 0.3]](u,v)"),
    ("a 2-D literal whose commas separate groups", "[[0.1 0.5], [0.9 0.3]](u,v)", "[[0.1 0.5][0.9 0.3]](u,v)"),
    ("a 3-D literal: groups side by side bind tighter than a comma",
     "[[0.1 0.5][0.9 0.3], [0.2 0.8][0.6 0.4]](u,v,0.5+0.5*x)",
     "[[[0.1 0.5][0.9 0.3]][[0.2 0.8][0.6 0.4]]](u,v,0.5+0.5*x)"),
    ("a literal composed into another's sample call", "[0.2 0.8]([0, 1](u))", "[0.2 0.8]([0 1](u))"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_array_commas"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe, d = os.path.abspath(a.exe), os.path.abspath(a.out)
    os.makedirs(d, exist_ok=True)
    fails = []

    def check(name, ok, detail=""):
        print("%-70s %s  %s" % (name, "ok  " if ok else "FAIL", detail))
        if not ok:
            fails.append(name)

    def run(tag, reflect="0.5", extra="", args=("-parseonly",)):
        path = os.path.join(d, tag + ".ftsl")
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(SCENE.format(reflect=reflect, extra=extra))
        r = subprocess.run([exe, path] + list(args), capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=d)
        return r.returncode, r.stdout + r.stderr

    def render(tag, reflect):
        png = os.path.join(d, tag + ".png")
        code, out = run(tag, reflect, args=["-device", "cpu", "-spp", "2", "-hdr", "-no-meter", "-seed", "3",
                                            "-window-min", "-o", png])   # the repo's rule: a watchable preview
        if code != 0 or not os.path.exists(png[:-4] + ".pfm"):
            return None, out
        with open(png[:-4] + ".pfm", "rb") as f:
            return f.read(), out

    def said(out, *needles):
        return all(n in out for n in needles)

    def first_error(out):
        return next((ln.strip() for ln in out.splitlines() if "[ftsl]" in ln or "error" in ln.lower()), "")

    for k, (what, comma, plain) in enumerate(SAME):
        got, out_c = render("same%d_comma" % k, comma)
        want, out_p = render("same%d_plain" % k, plain)
        check("same: " + what, got is not None and got == want,
              "%s vs %s%s" % (comma, plain, "" if got is not None else ": " + first_error(out_c)))
        if k == 0 and want is not None:
            flat, _ = render("same_flat", "0.5")
            check("  ... and the array is read (it renders unlike a flat 0.5)", flat != want)

    grid = 'grid "g" {{ data [0 1 2, 3 4 5]  {shape} }}'
    code, out = run("grid_wrong", extra=grid.format(shape="shape 3 2"))
    check("shape: a grid's data [0 1 2, 3 4 5] is 2 x 3 (shape 3 2 refused)",
          code != 0 and said(out, "2 3", "3 2"), first_error(out))
    code, out = run("grid_right", extra=grid.format(shape="shape 2 3"))
    check("  ... and shape 2 3 agrees", code == 0, first_error(out))
    code, out = run("scatter", extra='scatter "s" { dim 2  data [0 0 1, 1 1 2] }')
    check("shape: a scatter's data [0 0 1, 1 1 2] is two samples of three", code == 0, first_error(out))
    code, out = run("scatter_dim1", extra='scatter "s" { dim 1  data [0 0 1, 1 1 2] }')
    check("  ... so with dim 1 (two numbers a sample) it is refused, its groups being of 3",
          code != 0 and said(out, "each `data` group has 3 numbers"), first_error(out))

    for what, reflect, needles in [
        ("a ragged row", "[0 0.5, 1](u)", ["ragged"]),
        ("a comma with no entry before it (leading)", "[, 0 1](u)", ["a comma with no entry before it"]),
        ("a comma with no entry before it (doubled)", "[0,, 1](u)", ["a comma with no entry before it"]),
        ("a comma with no entry after it", "[0 1,](u)", ["a comma with no entry after it"]),
        ("a comma inside parentheses stays in its entry", "[clamp(u,0,1) 1](u)",
         ["non-numeric entry 'clamp(u,0,1)'"]),
        ("an unsaturated literal with commas asks for its call", "[0, 1]", ["sample call"]),
        ("  ... as one without commas does", "[0 1]", ["sample call"]),
    ]:
        code, out = run("refuse", reflect)
        check("refuse: " + what, code != 0 and said(out, *needles), first_error(out))

    if fails:
        print("FAILED: " + ", ".join(fails))
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
