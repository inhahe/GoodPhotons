"""The small box scene several checks render (tools/check_serve_shot.py, tools/check_resume.py), and the helpers they
share for its outputs. Imports nothing of loom or ftrace's other tools, so a check that uses it starts whatever is
broken elsewhere.

SCENE is a template: `x` the diffuse sphere's centre along x, `r g b` its colour. A 96x72 mode-R camera looks into a
unit box (one red wall, an area light in the ceiling) at a diffuse sphere and a glass one.
"""
import filecmp
import os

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


def clear(png):
    """Remove a render's image, its checkpoint and its HDR sidecar, so the next render starts fresh."""
    for p in (png, png + ".ftbuf", png[:-4] + ".pfm"):
        if os.path.exists(p):
            os.remove(p)


def same_pfm(a, b):
    """Whether the HDR sidecars of images `a` and `b` both exist and are byte for byte the same."""
    a, b = a[:-4] + ".pfm", b[:-4] + ".pfm"
    return os.path.exists(a) and os.path.exists(b) and filecmp.cmp(a, b, shallow=False)
