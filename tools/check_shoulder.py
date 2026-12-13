"""Regression check: the tone map's highlight shoulder (0.475.0) -- `-shoulder`, `film { shoulder }`.

    D:/python314/python.exe -u tools/check_shoulder.py [--exe ftrace.exe]
        [--before scraps/ftrace_before.exe] [--out png/check_shoulder] [--sections 1,2,3,4,5]

The 8-bit tone map used to be `clamp(srgbGamma(lin * exposure))`, a hard clip. It now rolls off
above a knee k (color.h toneShoulder: a pixel whose brightest exposed channel m exceeds k is scaled,
all three channels alike, so m lands on k + (1-k)(m-k)/((m-k)+(1-k))), k = 0.9 by default. Checked:

  1. OFF IS THE OLD TONE MAP. `-shoulder off` reproduces `--before` byte for byte: modes R and D on
     the CPU and the GPU, mode B on the CPU, and the raster preview on both. A `--before` from before
     the shoulder (0.475.0) is run as it is; a later one with `-shoulder off` too, which makes this a
     check that the off path has not moved. (Skipped when no --before is given.)
  2. THE DEFAULT TOUCHES ONLY HIGHLIGHTS. Against `-shoulder off` on the same render: the `-hdr` PFM
     is byte-identical (the scene-linear outputs do not see the shoulder); every pixel whose exposed
     brightest channel is at or below the knee is unchanged (the exposure is the auto-exposure
     filmToRgb8 computes, re-derived from the PFM); no channel of any pixel is brighter; and fewer
     pixels are pure white. It prints the share of pixels left identical and of pure white ones.
     The default render writes no tone note beside its PFM; `-shoulder off`'s does.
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
  5. A RE-DEVELOP IS THE RENDER'S OWN (0.475.2). The checkpoint records the tone its render developed
     the film with (main.cpp kToneTag: the exposure compensation, the knee, absolute exposure), and
     a -hdr PFM a note beside it (`<stem>.tone.txt`). Cameras with `film { shoulder off }`,
     `film { shoulder 0.95 }` and `film { exposure 2 }`, and one with `exposure 2` in a scene that
     rates its light in watts (absolute exposure), are rendered with -checkpoint in mode R on the
     CPU; `-topng` of each checkpoint with no flags must write the render's own PNG byte for byte.
     `-topng -shoulder 0.8` and `-topng -ev 3` must write what a render with that flag writes. A
     checkpoint from a `--before` older than 0.475.2 has no record, and develops at the defaults.
     `-denoise-shot none` develops a frame with its note's knee (as `-shoulder off` does, not as
     0.9 does) and its compensation (twice the exposure of the same film without one); with
     `-exposure`, the output's note records that gain beside the input's compensation, and
     developing the output again writes the same PNG. Since 0.475.4 (every camera's checkpoint is
     rendered afresh each run): `-topng -ev` with a typo or 0 is refused; an absolute mode-B camera
     with `fstop 8` reproduces, and `-topng -ev` there is a render with that `-ev` (the aperture
     factor kept apart); each frame of an `exposure_lock` path reproduces (the lock's level is
     recorded) and `-remeter` does not; renders with `-denoise` and with `-oidn -oidn-write-guides`
     reproduce (the denoisers are recorded) and `-no-denoise` does not; the sky a camera sees
     directly reproduces in modes B and A and in the shared model-B flight (it is recorded apart
     from the photon film); a note key, a tone flag bit and a record entry from a later build are
     passed over; a PFM that cannot be written leaves no note; tools/grade_hdr.py develops a frame
     by its note (compensation, gain) and with `--no-note` does not. Since 0.476.0: `-ev` is one
     parser for the render and -topng (a typo refused by both, 0 or below the camera's own
     compensation in both); guides beside an image are used only when its checkpoint names them
     (a truncated one is a warning, an earlier render's or another view's are not used, a mode A
     film takes none, a path that is not ASCII reads them); each denoise flag replaces only what it
     names (`-fireflies 3` keeps a recorded chroma, `-oidn-device cpu` a recorded quality); a write
     whose OIDN failed (FTRACE_OIDN_FAIL) records none; crafted records (a sky, inline or in its
     sidecar, of a size whose sums' byte count wraps in 64 bits, or of 2^31 x 2^31 pixels; a sidecar
     cut short, or whose sums are not the ones the checkpoint names; an inline sky with zero sample
     counts; an entry or a record that runs past the file; an oversized film header) are passed over
     or refused, never a crash; the `-preview`
     thumbnail of an absolute fstop-8 camera takes the aperture factor; a
     pinhole's sky sidecar is written once over many checkpoint writes; -topng over a checkpoint's
     own image rewrites its record and note, so a flagless -topng, grade_hdr.py and -denoise-shot
     develop the new image; grade_hdr.py with no flags reproduces a directory of self-metered and
     locked frames; loom's stabilize_exposure leaves every frame's record describing its PNG. Since
     0.476.1 (DSHOT-STALE-AOVS): a default-tone render with -write-aovs writes a note naming its AOVs by
     content, which -denoise-shot uses; an earlier render's AOVs left beside a frame whose note records
     none are refused (said once) unless -unrecorded-aovs, and beside one whose note records `aovs 0`, or
     replaced by another view's, refused even with it; -topng over the image keeps the record; a frame
     rendered by a `--before` older than 0.476.1 is "unknown" (refused; -unrecorded-aovs uses it), and
     that build reads the new note; grade_hdr.py reads it without a word about the AOV keys.

Renders are run with the live window minimized (the repo's rule); a raster preview of one camera
stays in its viewer once written, so it is stopped with `ftrace -stop <pid>`, never killed.
Exits 1 on any failure.
"""
import argparse
import os
import re
import shutil
import struct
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


def run(exe, args, out=None, wait_png=None, env=None):
    """Run `exe args`, its output in `<out>.log` (or `<wait_png>.log`). With `wait_png`, a raster
    preview that stays in its viewer once `[raster] done` is logged is stopped with -stop. `env`: its
    environment, if not this one's. Returns (exit code, log text)."""
    log = (wait_png or out or os.path.join(ROOT, "scraps", "_check_shoulder")) + ".log"
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen([exe] + args, stdout=lf, stderr=subprocess.STDOUT, env=env)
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
        for q in (p, p + ".ftbuf", p + ".ftbuf.sky", os.path.splitext(p)[0] + ".pfm",
                  os.path.splitext(p)[0] + ".tone.txt"):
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
    return 0.9 / p99 if p99 > 0 else 1.0   # 0.9: color.h's kAutoExposureTarget


def version_of(exe):
    """`exe -version` as a tuple of ints, or None."""
    try:
        r = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=60)
        return tuple(int(x) for x in r.stdout.split()[-1].split("."))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def tone_note(png_path):
    """The tone note a -hdr render writes beside its PFM (main.cpp writeToneNote)."""
    return os.path.splitext(png_path)[0] + ".tone.txt"


def copy_set(src, dst, sfxs):
    """`src` + each suffix to `dst` + it (the files that are there)."""
    for s in sfxs:
        if os.path.exists(src + s):
            shutil.copyfile(src + s, dst + s)


def develop_record(blob):
    """A checkpoint's develop record (main.cpp writeDevelopSections): (where its entries begin, [(tag, body)],
    where FTTONE01 begins)."""
    t = blob.rfind(b"FTTONE01")
    if blob[t - 8:t] != b"FTDEVEL1":
        return t, [], t
    total = int.from_bytes(blob[t - 16:t - 8], "little")
    start = pos = t - 16 - total
    entries = []
    while pos + 16 <= t - 16:
        n = int.from_bytes(blob[pos + 8:pos + 16], "little")
        entries.append((bytes(blob[pos:pos + 8]), bytes(blob[pos + 16:pos + 16 + n])))
        pos += 16 + n
    return start, entries, t


def with_record(blob, entries, total=None):
    """`blob` with its develop record's entries replaced: (tag, body) or (tag, length field, body), the
    container's byte count `total` if given (else the true one)."""
    start, _, t = develop_record(blob)
    body = b"".join(e[0] + (e[1] if len(e) == 3 else len(e[-1])).to_bytes(8, "little") + e[-1] for e in entries)
    cont = (body + (len(body) if total is None else total).to_bytes(8, "little") + b"FTDEVEL1") if entries else b""
    return blob[:start] + cont + blob[t:]


THUMB_RE = re.compile(r"\x1b\[38;2;(\d+);(\d+);(\d+)m\x1b\[48;2;(\d+);(\d+);(\d+)m")


def last_thumbnail(log, rows):
    """The last `-preview` thumbnail in a log (main.cpp ansiPreview): its pixels, top row first, h x w x 3."""
    lines = [THUMB_RE.findall(l) for l in log.splitlines()]
    lines = [l for l in lines if l][-rows:]
    if len(lines) < rows:
        return None
    img = []
    for cells in lines:
        img.append([[int(c) for c in cell[:3]] for cell in cells])
        img.append([[int(c) for c in cell[3:]] for cell in cells])
    return np.array(img, dtype=np.int64)


def expected_thumbnail(lin, comp, knee=KNEE):
    """ansiPreview's thumbnail of the film whose -hdr PFM is `lin` (film rows, bottom first), auto-exposed
    and times `comp` (FilmTone::compensation): h x w x 3 bytes, top row first."""
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from grade_hdr import srgb_gamma, tone_shoulder
    H, W = lin.shape[:2]
    gw = min(W, 72)
    gh = max(2, int(round(H / W * gw)))
    gh += gh % 2
    grid = np.zeros((gh, gw, 3))
    for gy in range(gh):
        for gx in range(gw):
            x0, x1 = gx * W // gw, max(gx * W // gw + 1, (gx + 1) * W // gw)
            y0, y1 = gy * H // gh, max(gy * H // gh + 1, (gy + 1) * H // gh)
            grid[gy, gx] = lin[y0:y1, x0:x1].reshape(-1, 3).mean(axis=0)
    lum = np.sort(np.maximum(grid.max(axis=2), 0.0).ravel())
    p99 = lum[int(0.99 * (lum.size - 1))]
    e = (0.9 / p99 if p99 > 0 else 1.0) * comp
    v = tone_shoulder(grid[::-1] * e, knee)
    return np.clip(srgb_gamma(v) * 255.0 + 0.5, 0, 255).astype(np.int64)


def note_keys(png_path):
    """The `key value` lines of the tone note beside `png_path`'s PFM, as a dict of strings."""
    p = tone_note(png_path)
    if not os.path.exists(p):
        return {}
    return dict(l.split("#")[0].split()[:2] for l in open(p, encoding="utf-8").read().splitlines()
                if len(l.split("#")[0].split()) >= 2)


def section5_0476(a, d, ck, four, sky, ldir, frames, modeR, modeB):
    """Section 5's checks of 0.476.0 (the review of 737fd3a..21ee8be): guides tied to their render, each
    denoise flag on top of the record, a damaged record passed over, an OIDN that failed recorded so, the
    -preview thumbnail's compensation, the sky's sidecar, -topng over a frame's own image keeping its record,
    and grade_hdr.py's and loom's development of a sequence as rendered."""
    print("-- 0.476.0 --")
    tools = os.path.join(ROOT, "tools")
    grade = os.path.join(tools, "grade_hdr.py")

    def worst(x, y):
        return int(np.abs(x.astype(int) - y.astype(int)).max()) if x is not None and y is not None else 999

    def topng(ckpt, out, *flags, env=None):
        fresh(out)
        return run(a.exe, ["-topng", ckpt, out] + list(flags), out=out, env=env)

    # --- guides: used by -topng only when they are the ones the render wrote (their key, GUIDEKEY), never for
    # a mode A or C film; a guide file it cannot read is a warning, the image then developed without guides.
    moved = d + "/moved.ftsl"
    write(moved, BOX + NL + 'camera "moved" { eye 0.2 0.6 2.0   look_at 0.5 0.4 0.5   up 0 1 0   fov_y 45  '
                            'film { res 128 96 } }')
    src = "%s/re_dn_oidn" % d                      # rendered above: -oidn -oidn-write-guides -checkpoint
    have_oidn = png(src + ".png") is not None
    guides = (".albedo.pfm", ".normal.pfm")
    if not have_oidn:
        print("(no OIDN here: the guide checks are skipped)")
    else:
        cut = d + "/re_cut"
        copy_set(src, cut, (".png", ".png.ftbuf") + guides)
        with open(cut + ".albedo.pfm", "r+b") as fh:
            fh.truncate(100)
        rc, log = topng(cut + ".png.ftbuf", cut + "_topng.png")
        topng(cut + ".png.ftbuf", cut + "_colour.png", "-oidn-noguides")
        ck.say(rc == 0 and "error" not in log and "will not be the render's" in log and
               same(png(cut + "_topng.png"), png(cut + "_colour.png")),
               "a saved guide file -topng cannot read: a warning, and the colour alone (exit %d)" % rc)
        # A later render to the same -o, with -oidn and no -oidn-write-guides: the first one's guides stay beside
        # it, and are not this render's.
        st = d + "/re_stale.png"
        render(a.exe, four, st, ["-camera", "plain", "-checkpoint", "-oidn", "-oidn-write-guides"] + modeR)
        render(a.exe, moved, st, ["-camera", "moved", "-checkpoint", "-oidn"] + modeR)
        rc, log = topng(st + ".ftbuf", st[:-4] + "_topng.png")
        ck.say(rc == 0 and "guided by the guides the render saved" not in log and "names no guides" in log,
               "guides an earlier render left beside a later one's image are not used (exit %d)" % rc)
        # Guide files replaced by another render's: their key is not the one recorded.
        sw = d + "/re_swap.png"
        render(a.exe, moved, sw, ["-camera", "moved", "-checkpoint", "-oidn", "-oidn-write-guides"] + modeR)
        copy_set(src, sw[:-4], guides)
        rc, log = topng(sw + ".ftbuf", sw[:-4] + "_topng.png")
        topng(sw + ".ftbuf", sw[:-4] + "_colour.png", "-oidn-noguides")
        ck.say(rc == 0 and "not the guides the render wrote" in log and
               same(png(sw[:-4] + "_topng.png"), png(sw[:-4] + "_colour.png")),
               "guide files that are not the render's (another view's): not used, and said (exit %d)" % rc)
        # Mode A: its film images through the finite lens, and -write-aovs' pinhole guides beside it are not used.
        ma = d + "/re_modeA.png"
        render(a.exe, four, ma, ["-camera", "plain", "-mode", "A", "-device", "cpu", "-n", "400000",
                                 "-checkpoint", "-write-aovs"])
        rc, log = topng(ma + ".ftbuf", ma[:-4] + "_oidn.png", "-oidn", "-oidn-device", "cpu")
        topng(ma + ".ftbuf", ma[:-4] + "_colour.png", "-oidn", "-oidn-device", "cpu", "-oidn-noguides")
        ck.say(os.path.exists(ma[:-4] + ".albedo.pfm") and rc == 0 and "guided by" not in log and
               same(png(ma[:-4] + "_oidn.png"), png(ma[:-4] + "_colour.png")),
               "a mode A checkpoint: -topng -oidn does not take the pinhole guides beside it (exit %d)" % rc)
        # A path that is not ASCII: the guides found and read through the same path form.
        u = os.path.join(d, "guïdes")
        os.makedirs(u, exist_ok=True)
        copy_set(src, u + "/f", (".png", ".png.ftbuf") + guides)
        rc, log = topng(u + "/f.png.ftbuf", u + "/f_topng.png")
        ck.say(rc == 0 and "guided by the guides the render saved" in log and same(png(u + "/f_topng.png"), png(src + ".png")),
               "under a directory that is not ASCII, -topng reads the saved guides and reproduces the render (exit %d)" % rc)

    # --- each denoise flag replaces what it names, on top of the record.
    c5 = d + "/re_chroma5.png"
    img, _ = render(a.exe, four, c5, ["-camera", "plain", "-checkpoint", "-denoise-chroma", "5"] + modeR)
    ref, _ = render(a.exe, four, d + "/re_chroma5_ff3.png", ["-camera", "plain", "-denoise-chroma", "5",
                                                              "-fireflies", "3"] + modeR)
    topng(c5 + ".ftbuf", c5[:-4] + "_ff3.png", "-fireflies", "3")
    got = png(c5[:-4] + "_ff3.png")
    ck.say(same(ref, got) and not same(ref, img), "-topng -fireflies 3 of a -denoise-chroma 5 render is a render "
           "with both (%s)" % ("byte-identical" if same(ref, got) else describe(ref, got)))
    if have_oidn:
        q = d + "/re_oidn_fast.png"
        img, _ = render(a.exe, four, q, ["-camera", "plain", "-checkpoint", "-oidn", "-oidn-write-guides",
                                         "-oidn-quality", "fast", "-oidn-device", "cpu"] + modeR)
        topng(q + ".ftbuf", q[:-4] + "_cpu.png", "-oidn-device", "cpu")
        topng(q + ".ftbuf", q[:-4] + "_high.png", "-oidn-quality", "high")
        ck.say(same(img, png(q[:-4] + "_cpu.png")) and not same(img, png(q[:-4] + "_high.png")),
               "-topng -oidn-device cpu of an -oidn-quality fast render keeps the quality: its PNG (%s)" % (
                   "byte-identical" if same(img, png(q[:-4] + "_cpu.png")) else describe(img, png(q[:-4] + "_cpu.png"))))
        # An OIDN call that failed (FTRACE_OIDN_FAIL: every one) leaves the image undenoised, and the record says
        # so: -topng with no flags is the render's PNG, which -no-denoise's is too.
        ff = d + "/re_oidnfail.png"
        fresh(ff)
        rc, log = run(a.exe, ["-in", four, "-o", ff, "-window-min", "-camera", "plain", "-checkpoint", "-oidn",
                              "-oidn-write-guides"] + modeR, out=ff, env=dict(os.environ, FTRACE_OIDN_FAIL="1"))
        topng(ff + ".ftbuf", ff[:-4] + "_topng.png")
        topng(ff + ".ftbuf", ff[:-4] + "_raw.png", "-no-denoise")
        mine, raw = png(ff[:-4] + "_topng.png"), png(ff[:-4] + "_raw.png")
        ck.say("NOT denoised" in log and same(png(ff), raw) and same(png(ff), mine),
               "a write whose OIDN call failed records no OIDN: -topng is its undenoised PNG (%s)" % (
                   "byte-identical" if same(png(ff), mine) else describe(png(ff), mine)))

    # --- a damaged or crafted record is passed over, never a crash (every count held to the bytes left).
    base = d + "/re_sky_B.png.ftbuf"
    blob = open(base, "rb").read()
    start, entries, t = develop_record(blob)
    sky_e = [e for e in entries if e[0] == b"SKY_FILE"]
    rest = [e for e in entries if e[0] != b"SKY_FILE"]
    W, H = struct.unpack("<ii", blob[8:16])
    crafted = d + "/crafted.png.ftbuf"

    def develop(data, sidecar=None):
        with open(crafted, "wb") as f:
            f.write(data)
        if os.path.exists(crafted + ".sky"):
            os.remove(crafted + ".sky")
        if sidecar is not None:
            with open(crafted + ".sky", "wb") as f:
                f.write(sidecar)
        rc, log = topng(crafted, d + "/crafted_topng.png")
        return rc, log, png(d + "/crafted_topng.png")

    have_side = len(sky_e) == 1 and os.path.exists(base + ".sky")
    ck.say(have_side, "the sky camera's checkpoint names its sky sidecar (SKY_FILE) and the sidecar is beside it")
    _, _, nosky = develop(with_record(blob, rest))
    side = open(base + ".sky", "rb").read() if have_side else b""
    _, _, withsky = develop(blob, side)
    ck.say(nosky is not None and same(withsky, png(d + "/re_sky_B.png")) and not same(nosky, withsky),
           "a copy of it with its sidecar develops the render's PNG, and without its sky entry another")
    huge = 0x7FFFFFFF
    # A size whose sums' byte count, 12 a pixel, wraps in 64 bits to `wrap` (found by search): the 0.475.4
    # reader held only that wrapped count to the bytes there, then sized the sums from the true one.
    wx, wy, wrap = 2147437316, 715843327, 3132368
    cases = [
        ("an inline SKY_VIEW of %d x %d pixels, whose sums' size wraps" % (wx, wy), with_record(blob, rest + [
            (b"SKY_VIEW", struct.pack("<iiqqqII", wx, wy, 400000, 64, 64, 0, 0) + b"\0" * wrap)]), None),
        ("an inline SKY_VIEW of 2^31 x 2^31 pixels", with_record(blob, rest + [
            (b"SKY_VIEW", struct.pack("<iiqqqII", huge, huge, 400000, 64, 64, 0, 0))]), None),
        ("an inline SKY_VIEW shorter than its sums", with_record(blob, rest + [
            (b"SKY_VIEW", struct.pack("<iiqqqII", W, H, 400000, 64, 64, 0, 0) + b"\0" * 12)]), None),
        ("an entry whose length runs past the record", with_record(blob, rest + [(b"EXPOSURE", 1 << 62, b"")]), None),
        ("a record whose byte count runs past the file", with_record(blob, rest, total=(1 << 64) - 1), None),
    ]
    if have_side:
        cases += [
            ("a SKY_FILE whose sidecar claims %d x %d pixels, whose sums' size wraps" % (wx, wy), blob,
             side[:8] + struct.pack("<iiqqII", wx, wy, 64, 64, 0, 0) + b"\0" * wrap),
            ("a SKY_FILE whose sidecar claims 2^31 x 2^31 pixels", blob,
             side[:8] + struct.pack("<ii", huge, huge) + side[16:]),
            ("a SKY_FILE whose sidecar is cut short", blob, side[:len(side) // 2]),
            ("a SKY_FILE whose sidecar's sums are not the ones it names", blob,
             side[:40] + (np.frombuffer(side[40:40 + W * H * 12], dtype="<f4") * 2).astype("<f4").tobytes() +
             side[40 + W * H * 12:]),
            ("an inline SKY_VIEW whose sample counts are 0", with_record(blob, rest + [
                (b"SKY_VIEW", struct.pack("<iiqqqII", W, H, 400000, 0, 0, 0, 0) + side[40:40 + W * H * 12])]), None),
        ]
    for what, data, sidecar in cases:
        rc, log, got = develop(data, sidecar)
        ck.say(rc == 0 and same(got, nosky), "%s: passed over, the film developed without its sky (exit %d%s)" % (
            what, rc, "" if same(got, nosky) else ", " + describe(got, nosky)))
    rc, log, got = develop(blob[:8] + struct.pack("<ii", huge, huge) + blob[16:], side)
    ck.say(rc == 1 and "truncated" in log, "a film header of 2^31 x 2^31 pixels: refused as truncated (exit %d)" % rc)

    # --- the -preview thumbnail takes the whole compensation, the aperture factor's included.
    pv = d + "/preview.ftsl"
    write(pv, BOX.replace("spd preset:bb6500 }", "spd preset:bb6500  power 100 }") + NL +
          'camera "f8p" { %s  lens 50  fstop 8  film { res 128 96  exposure 40 } }' % VIEW)
    out = d + "/re_preview.png"
    fresh(out)
    rc, log = run(a.exe, ["-in", pv, "-o", out, "-window-min", "-preview", "-hdr"] + modeB, out=out)
    keys = note_keys(out)
    thumb = last_thumbnail(log, 27)
    if rc == 0 and thumb is not None and "aperture" in keys:
        comp = float(keys.get("exposure", "0")) or 1.0
        want = expected_thumbnail(read_pfm(out[:-4] + ".pfm", top_down=False), comp * float(keys["aperture"]))
        diff = np.abs(thumb - want) if thumb.shape == want.shape else None
        ck.say(diff is not None and diff.max() <= 2, "the -preview thumbnail of an absolute mode-B camera at fstop 8 "
               "is auto-exposed times its compensation and aperture factor (aperture %s; worst %s levels off)" % (
                   keys["aperture"], diff.max() if diff is not None else "?"))
    else:
        ck.say(False, "the -preview render of camera f8p (exit %d) gave no thumbnail or no aperture in its note" % rc)

    # --- the sky's sums are a sidecar, written when they change: a pinhole's once, however many checkpoints.
    sk = d + "/re_sky_side.png"
    fresh(sk)
    rc, log = run(a.exe, ["-in", sky, "-o", sk, "-window-min", "-device", "cpu", "-camera", "s1", "-mode", "B",
                          "-time", "6", "-interval", "1", "-n", "200000", "-checkpoint"], out=sk)
    film = W * H * 32
    writes = log.count("wrote %s" % sk.replace("/", os.sep)) + log.count("wrote %s" % sk)
    ok = os.path.exists(sk + ".ftbuf.sky") and os.path.exists(sk + ".ftbuf")
    ck.say(ok and os.path.getsize(sk + ".ftbuf") < film + 4096 and
           os.path.getmtime(sk + ".ftbuf.sky") < os.path.getmtime(sk + ".ftbuf") - 1.5,
           "a pinhole's sky is written once beside its checkpoint, not with each of its %d writes (checkpoint %d "
           "bytes, the film %d; sidecar %d bytes)" % (writes, os.path.getsize(sk + ".ftbuf") if ok else -1, film,
                                                      os.path.getsize(sk + ".ftbuf.sky") if ok else -1))
    rc, _ = topng(sk + ".ftbuf", sk[:-4] + "_topng.png")
    ck.say(same(png(sk), png(sk[:-4] + "_topng.png")), "... and -topng of the last checkpoint is its PNG, the sky drawn")

    # --- -topng over a checkpoint's own image rewrites its record (and the -hdr PFM's note) to match.
    if frames:
        lk = os.path.join(ldir, frames[-1])[:-4]
        od = d + "/own_lock"
        os.makedirs(od, exist_ok=True)
        own = od + "/f0000"
        copy_set(lk, own, (".png", ".png.ftbuf", ".pfm", ".tone.txt"))
        rc, log = run(a.exe, ["-topng", own + ".png.ftbuf", own + ".png", "-exposure-anchor", "0.0123"], out=own + "_a")
        ck.say(rc == 0 and note_keys(own + ".png").get("anchor") == "0.0123" and "records how" in log,
               "-topng -exposure-anchor over a locked frame's own image: its note says the new level (exit %d)" % rc)
        rc, _ = topng(own + ".png.ftbuf", od + "/again.png")
        ck.say(same(png(own + ".png"), png(od + "/again.png")) and not same(png(own + ".png"), png(lk + ".png")),
               "... and -topng of its checkpoint with no flags develops that image again (%s)" % (
                   "byte-identical" if same(png(own + ".png"), png(od + "/again.png"))
                   else describe(png(own + ".png"), png(od + "/again.png"))))
        subprocess.run([sys.executable, grade, own + ".pfm", "--out", od + "/graded"], capture_output=True, text=True)
        ck.say(worst(png(od + "/graded/f0000.png"), png(own + ".png")) <= 1,
               "... and grade_hdr.py with no flags (%d level off)" % worst(png(od + "/graded/f0000.png"), png(own + ".png")))
        os.makedirs(od + "_shot", exist_ok=True)
        run(a.exe, ["-denoise-shot", "none", od + "/f%04d.pfm", od + "_shot/f%04d.png", "0", "0"], out=od + "_shot/f")
        ck.say(worst(png(od + "_shot/f0000.png"), png(own + ".png")) <= 1,
               "... and -denoise-shot none (%d level off)" % worst(png(od + "_shot/f0000.png"), png(own + ".png")))
        run(a.exe, ["-topng", own + ".png.ftbuf", own + ".png", "-remeter"], out=own + "_r")
        topng(own + ".png.ftbuf", od + "/again_r.png")
        ck.say(same(png(own + ".png"), png(od + "/again_r.png")) and "anchor" not in note_keys(own + ".png"),
               "... and after -remeter over it, its own level, which the record and note then say")
    so = d + "/own_sky"
    copy_set(d + "/re_sky_B", so, (".png", ".png.ftbuf", ".png.ftbuf.sky"))
    side0 = open(so + ".png.ftbuf.sky", "rb").read() if os.path.exists(so + ".png.ftbuf.sky") else None
    run(a.exe, ["-topng", so + ".png.ftbuf", so + ".png", "-ev", "2"], out=so + "_a")
    topng(so + ".png.ftbuf", so + "_again.png")
    ck.say(same(png(so + ".png"), png(so + "_again.png")) and not same(png(so + ".png"), png(d + "/re_sky_B.png")) and
           side0 is not None and open(so + ".png.ftbuf.sky", "rb").read() == side0,
           "-topng -ev 2 over a sky frame's own image: the record follows, its sky (the sidecar) kept as it was")

    # --- grade_hdr.py develops each frame at the level its render did: a lock's, else its own; a directory of
    # both reproduces. And loom's stabilize_exposure leaves every frame's record describing its PNG.
    unl = d + "/unlock.ftsl"
    write(unl, BOX + NL + 'camera_path "free" { look_at 0.5 0.45 0.5  up 0 1 0  fov_y 40  frames 3\n'
          '  film { res 128 96 }\n  key 0 0.5 0.55 2.2\n  key 1 0.1 0.8 1.4\n}')
    udir = d + "/unlock_free"
    if os.path.isdir(udir):
        shutil.rmtree(udir)
    rc, _ = run(a.exe, ["-in", unl, "-o", d + "/unlock.png", "-camera", "free", "-window-min", "-checkpoint",
                        "-hdr"] + modeR, out=d + "/unlock")
    uframes = sorted(f[:-4] for f in os.listdir(udir) if f.endswith(".png")) if os.path.isdir(udir) else []
    mixed = d + "/grade_mixed"
    if os.path.isdir(mixed):
        shutil.rmtree(mixed)
    os.makedirs(mixed)
    pairs = [(os.path.join(udir, f), "u%d" % k) for k, f in enumerate(uframes)] + \
            [(os.path.join(ldir, f[:-4]), "l%d" % k) for k, f in enumerate(frames)]
    for s, n in pairs:
        copy_set(s, mixed + "/" + n, (".png", ".pfm", ".tone.txt"))
    subprocess.run([sys.executable, grade, mixed, "--out", mixed + "_out"], capture_output=True, text=True)
    errs = [worst(png("%s_out/%s.png" % (mixed, n)), png("%s/%s.png" % (mixed, n))) for _, n in pairs]
    ck.say(len(uframes) == 3 and len(errs) == 6 and max(errs) <= 1, "grade_hdr.py with no flags develops a "
           "directory of frames that metered themselves and locked ones as their renders did (worst levels "
           "off, frame by frame: %s)" % errs)
    sys.path.insert(0, os.path.join(tools, "loom"))
    from loom import drive
    stab = d + "/stab"
    if os.path.isdir(stab):
        shutil.rmtree(stab)
    os.makedirs(stab)
    spngs = []
    for k, f in enumerate(uframes):
        copy_set(os.path.join(udir, f), "%s/s%d" % (stab, k), (".png", ".png.ftbuf", ".pfm", ".tone.txt"))
        spngs.append("%s/s%d.png" % (stab, k))
    shared = drive.stabilize_exposure(spngs, quiet=True, ftrace=a.exe, anchor_file=stab + "/anchor.txt")
    agree = []
    for k, p in enumerate(spngs):
        topng(p + ".ftbuf", "%s/again%d.png" % (stab, k))
        agree.append(same(png(p), png("%s/again%d.png" % (stab, k))))
    subprocess.run([sys.executable, grade, stab, "--out", stab + "_graded"], capture_output=True, text=True)
    gerr = [worst(png("%s_graded/s%d.png" % (stab, k)), png(p)) for k, p in enumerate(spngs)]
    ck.say(shared is not None and all(agree) and len(agree) == 3 and max(gerr) <= 1,
           "loom's stabilize_exposure: afterwards each frame's checkpoint and note describe its PNG -- -topng with "
           "no flags develops it again (%s), grade_hdr.py too (worst %s levels off)" % (agree, gerr))


def section5_0476_1(a, d, ck, four, modeR, before_version):
    """DSHOT-STALE-AOVS (0.476.1): the tone note records which guide and AOV PFMs beside a frame are its
    render's, and -denoise-shot uses no other."""
    print("-- 0.476.1: the guides and AOVs a frame's note vouches for --")
    moved = d + "/moved.ftsl"
    write(moved, BOX + NL + 'camera "moved" { eye 0.2 0.6 2.0   look_at 0.5 0.4 0.5   up 0 1 0   fov_y 45  '
                            'film { res 128 96 } }')
    aovs = ("albedo", "normal", "depth", "position", "prevposition", "motion", "motionfwd")

    def frame(dirname, scene, cam, extra, exe=None):
        """Render frame 0 of a shot into `d/dirname` (its PNG, PFM, note; its guides with -write-aovs)."""
        sd = "%s/%s" % (d, dirname)
        os.makedirs(sd, exist_ok=True)
        render(exe or a.exe, scene, sd + "/f0000.png", ["-camera", cam, "-hdr"] + extra + modeR)
        return sd

    def shot(sd, *flags):
        """-denoise-shot svgf over frame 0 of `sd`: (exit code, log)."""
        od = sd + "_svgf"
        os.makedirs(od, exist_ok=True)
        fresh(od + "/f0000.png")
        return run(a.exe, ["-denoise-shot", "svgf", sd + "/f%04d.pfm", od + "/f%04d.png", "0", "0"] + list(flags),
                   out=od + "/f0000")

    def wipe(sd):
        if os.path.isdir(sd):
            shutil.rmtree(sd)

    # A frame rendered with its AOVs, at the default tone: its note is written for them, naming each.
    wipe(d + "/aov_own")
    own = frame("aov_own", four, "plain", ["-write-aovs"])
    keys = note_keys(own + "/f0000.png")
    ck.say(keys.get("aovs") == "7" and all("aov." + n in keys for n in aovs),
           "a default-tone render with -write-aovs writes a note naming its 7 guides and AOVs (%s)" % (
               ", ".join(sorted(k for k in keys if k.startswith("aov"))) or "no note"))
    rc, log = shot(own)
    ck.say(rc == 0 and "not used" not in log, "-denoise-shot svgf uses a frame's own AOVs (exit %d)" % rc)
    # The same -o rendered again from another view without -write-aovs, at the default tone: no note, so
    # nothing vouches for the AOVs left beside it. Not used unless -unrecorded-aovs asks.
    wipe(d + "/aov_stale")
    stale = frame("aov_stale", four, "plain", ["-write-aovs"])
    frame("aov_stale", moved, "moved", [])
    rc, log = shot(stale)
    ck.say(rc == 2 and "records no guides or AOVs" in log and log.count("records no guides") == 1,
           "an earlier render's AOVs beside a frame whose note records none: said once, not used (exit %d)" % rc)
    rc, log = shot(stale, "-unrecorded-aovs")
    ck.say(rc == 0, "... and -unrecorded-aovs uses them, as before 0.476.1 (exit %d)" % rc)
    # Again, at another tone: the note now says none of those beside it are the frame's (`aovs 0`), and
    # -unrecorded-aovs does not override a record.
    frame("aov_stale", moved, "moved", ["-shoulder", "off"])
    keys = note_keys(stale + "/f0000.png")
    rc, log = shot(stale, "-unrecorded-aovs")
    ck.say(keys.get("aovs") == "0" and rc == 2 and "is not the albedo its render wrote" in log,
           "a note recording no AOVs (aovs 0): those beside it are not used, -unrecorded-aovs or not (exit %d)" % rc)
    # A frame with its own AOVs, one of which another view's has replaced: its content is not the one named.
    wipe(d + "/aov_swap")
    sw = frame("aov_swap", moved, "moved", ["-write-aovs"])
    shutil.copyfile(own + "/f0000.normal.pfm", sw + "/f0000.normal.pfm")
    rc, log = shot(sw, "-unrecorded-aovs")
    ck.say(rc == 2 and "is not the normal its render wrote" in log,
           "an AOV replaced by another render's: its content is not the one recorded, so it is not used (exit %d)" % rc)
    # -topng written over a checkpoint's own image keeps the note's record of the AOVs beside it.
    wipe(d + "/aov_topng")
    tp = frame("aov_topng", four, "plain", ["-write-aovs", "-checkpoint"])
    run(a.exe, ["-topng", tp + "/f0000.png.ftbuf", tp + "/f0000.png", "-ev", "2"], out=tp + "/topng")
    keys = note_keys(tp + "/f0000.png")
    rc, log = shot(tp)
    ck.say(keys.get("exposure") == "2" and keys.get("aovs") == "7" and rc == 0,
           "-topng -ev 2 over a frame's own image keeps its note's record of its AOVs (exit %d)" % rc)
    # A note from before 0.476.1 records none: its frame's AOVs are not used, nor after -topng over it.
    if before_version and before_version < (0, 476, 1):
        wipe(d + "/aov_old")
        old = frame("aov_old", four, "plain", ["-write-aovs", "-checkpoint", "-shoulder", "off"],
                    exe=os.path.abspath(a.before))
        rc, log = shot(old)
        rc2, _ = shot(old, "-unrecorded-aovs")
        ck.say(rc == 2 and "records no guides or AOVs" in log and rc2 == 0,
               "a frame %s rendered (its note names no AOVs): its AOVs are not used, and are with "
               "-unrecorded-aovs (exit %d, %d)" % (".".join(map(str, before_version)), rc, rc2))
        run(a.exe, ["-topng", old + "/f0000.png.ftbuf", old + "/f0000.png", "-ev", "2"], out=old + "/topng")
        rc, _ = shot(old)
        ck.say(rc == 2 and "aovs" not in note_keys(old + "/f0000.png"),
               "... and -topng over its image does not make them its own (exit %d)" % rc)
        # The other way: that build reads a 0.476.1 note, passing over the keys it does not know.
        od = own + "_old"
        os.makedirs(od, exist_ok=True)
        fresh(od + "/f0000.png")
        rc, log = run(os.path.abspath(a.before), ["-denoise-shot", "none", own + "/f%04d.pfm", od + "/f%04d.png",
                                                  "0", "0"], out=od + "/f0000")
        ck.say(rc == 0 and "unknown key 'aovs'" in log,
               "%s develops a frame whose note names its AOVs, passing over the keys it does not know (exit %d)" % (
                   ".".join(map(str, before_version)), rc))
    else:
        print("(no --before older than 0.476.1: a note without the record is not checked)")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "grade_hdr.py"), own + "/f0000.pfm", "--out",
                        own + "_graded"], capture_output=True, text=True)
    ck.say(r.returncode == 0 and "unknown key" not in r.stderr,
           "grade_hdr.py reads a note naming AOVs without a word about them (exit %d)" % r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_shoulder"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--before", default=os.path.join(ROOT, "scraps", "ftrace_before.exe"))
    ap.add_argument("--sections", default="1,2,3,4,5", help="which of the checks to run (1-5)")
    a = ap.parse_args()
    secs = {int(x) for x in a.sections.split(",") if x.strip()}
    a.exe = os.path.abspath(a.exe)          # CreateProcess wants a full path for a relative one
    d = os.path.abspath(a.out).replace(chr(92), "/")
    os.makedirs(d, exist_ok=True)
    one = d + "/one.ftsl"
    two = d + "/two.ftsl"
    write(one, BOX + camera("cam"))
    write(two, BOX + camera("a", "shoulder 0.95") + NL + camera("b", "shoulder off"))
    ck = Check()
    before_version = version_of(os.path.abspath(a.before)) if a.before and os.path.exists(a.before) else None

    real = [("R_cpu", ["-mode", "R", "-device", "cpu", "-spp", "16"]),
            ("R_gpu", ["-mode", "R", "-device", "gpu", "-spp", "16"]),
            ("D_cpu", ["-mode", "D", "-device", "cpu", "-spp", "8"]),
            ("D_gpu", ["-mode", "D", "-device", "gpu", "-spp", "8"]),
            ("B_cpu", ["-mode", "B", "-device", "cpu", "-n", "2000000"])]
    rast = [("raster_cpu", ["-device", "cpu"]), ("raster_gpu", ["-device", "gpu"])]

    if 1 in secs:
        # --- 1. -shoulder off is the binary before the shoulder ------------------------------------
        print("== 1. -shoulder off reproduces the binary before the shoulder ==")
        if a.before and os.path.exists(a.before):
            before = os.path.abspath(a.before)
            # A before binary with the shoulder renders at its default knee: give it `off` as well.
            bargs = ["-shoulder", "off"] if before_version and before_version >= (0, 475, 0) else []
            if bargs:
                print("(%s is %s, which has the shoulder: it renders with -shoulder off too)" % (
                    a.before, ".".join(map(str, before_version))))
            for tag, args in real + rast:
                f = raster if tag.startswith("raster") else render
                old, _ = f(before, one, "%s/before_%s.png" % (d, tag), args + bargs)
                new, log = f(a.exe, one, "%s/off_%s.png" % (d, tag), args + ["-shoulder", "off"])
                good = same(old, new)
                if not good and old is not None and new is not None:
                    again, _ = f(before, one, "%s/before2_%s.png" % (d, tag), args + bargs)
                    if not same(old, again):
                        ck.say(False, "%s: the binary before is not deterministic here (%s), so this "
                                      "comparison cannot be made" % (tag, describe(old, again)))
                        continue
                ck.say(good, "%s: -shoulder off against the binary before: %s" % (
                    tag, "byte-identical" if good else describe(old, new)))
        else:
            print("(skipped: no --before binary at %s)" % a.before)

    if 2 in secs:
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
                # The note says what the defaults do not: -shoulder off always, -ev 4 too, -ev 1 nothing.
                ck.say(os.path.exists(tone_note(defp)) == (ev != "1") and os.path.exists(tone_note(offp)),
                       "%s: a tone note beside the PFM of -shoulder off's render, %s the default's" % (
                           tag, "and" if ev != "1" else "none beside"))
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

    if 3 in secs:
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

    if 4 in secs:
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

    # --- 5. a re-develop is the render's own ---------------------------------------------------
    # The checkpoint records the tone (main.cpp kToneTag), the -hdr PFM a note beside it; -topng and
    # -denoise-shot develop with them, and their own -shoulder/-ev replace their part.
    if 5 in secs:
        print("== 5. -topng and -denoise-shot develop a film as its render did ==")
        four = d + "/four.ftsl"
        write(four, BOX + camera("off", "shoulder off") + NL + camera("k95", "shoulder 0.95") + NL +
              camera("ev", "exposure 2") + NL + camera("plain"))
        absl = d + "/absolute.ftsl"
        write(absl, BOX.replace("spd preset:bb6500 }", "spd preset:bb6500  power 100 }") + NL +
              camera("abs", "exposure 2"))
        modeR = ["-mode", "R", "-device", "cpu", "-spp", "16"]
        # Every camera's checkpoint is rendered afresh, `plain`'s too: a re-run must not develop one an
        # earlier binary wrote.
        cams = (("off", four), ("k95", four), ("ev", four), ("abs", absl), ("plain", four))
        for cam, sc in cams:
            out = "%s/re_%s.png" % (d, cam)
            img, log = render(a.exe, sc, out, ["-camera", cam, "-checkpoint", "-hdr"] + modeR)
            own = "%s/re_%s_topng.png" % (d, cam)
            fresh(own)
            rc, tlog = run(a.exe, ["-topng", out + ".ftbuf", own], out=own)
            mine = png(own)
            ck.say(rc == 0 and same(img, mine), "camera %s: -topng of its checkpoint, no flags, is its render's "
                   "PNG (%s)" % (cam, "byte-identical" if same(img, mine) else describe(img, mine)))
            if cam == "abs":
                ck.say("absolute" in tlog, "camera abs: -topng says the render's exposure is absolute")
        # The command line replaces the recorded part: -shoulder the knee, -ev the compensation. Mode R
        # on the CPU renders one film whatever the tone, so a render with the flag is the reference.
        for cam, flag in (("off", ["-shoulder", "0.8"]), ("k95", ["-shoulder", "0.8"]), ("ev", ["-ev", "3"]),
                          ("plain", ["-shoulder", "off"])):
            ref, _ = render(a.exe, four, "%s/re_%s_ref%s.png" % (d, cam, flag[1]), ["-camera", cam] + flag + modeR)
            base = "%s/re_%s.png" % (d, cam)
            dev = "%s/re_%s_topng%s.png" % (d, cam, flag[1])
            fresh(dev)
            run(a.exe, ["-topng", base + ".ftbuf", dev] + flag, out=dev)
            got = png(dev)
            ck.say(same(ref, got), "camera %s: -topng %s is a render with %s (%s)" % (
                cam, " ".join(flag), " ".join(flag), "byte-identical" if same(ref, got) else describe(ref, got)))
            ck.say(got is not None and not same(got, png(base)), "camera %s: ... and not the render's own PNG" % cam)
        # A checkpoint written before the record develops at the defaults.
        if before_version and before_version < (0, 475, 2):
            old = "%s/re_old_off.png" % d
            oimg, _ = render(os.path.abspath(a.before), four, old, ["-camera", "off", "-checkpoint"] + modeR)
            dflt, at09 = "%s/re_old_off_topng.png" % d, "%s/re_old_off_topng09.png" % d
            fresh(dflt, at09)
            run(a.exe, ["-topng", old + ".ftbuf", dflt], out=dflt)
            run(a.exe, ["-topng", old + ".ftbuf", at09, "-shoulder", "0.9"], out=at09)
            ck.say(same(png(dflt), png(at09)) and not same(png(dflt), oimg),
                   "a checkpoint from %s (no record) develops at the default knee, not its film's `off`" %
                   ".".join(map(str, before_version)))
        else:
            print("(no --before older than 0.475.2: the record-less checkpoint is not checked)")
        # -denoise-shot `none`: one frame each of `off`, `ev` and `plain` (one view, one film).
        shot = {}
        for cam in ("off", "ev", "plain"):
            sdir = "%s/dshot_%s" % (d, cam)
            os.makedirs(sdir, exist_ok=True)
            render(a.exe, four, sdir + "/f0000.png", ["-camera", cam, "-hdr"] + modeR)
            for tag, extra in (("rec", []), ("off", ["-shoulder", "off"]), ("k09", ["-shoulder", "0.9"])):
                odir = "%s/dshot_%s_%s" % (d, cam, tag)
                os.makedirs(odir, exist_ok=True)
                fresh(odir + "/f0000.png")
                rc, log = run(a.exe, ["-denoise-shot", "none", sdir + "/f%04d.pfm", odir + "/f%04d.png", "0", "0"]
                              + extra, out=odir + "/f0000")
                m = [l for l in log.splitlines() if l.startswith("[denoise-shot]") and "(exposure " in l]
                shot[(cam, tag)] = (png(odir + "/f0000.png"),
                                    float(m[-1].rsplit("(exposure ", 1)[1].rstrip(")")) if m else None)
        rec, off, k09 = shot[("off", "rec")][0], shot[("off", "off")][0], shot[("off", "k09")][0]
        ck.say(same(rec, off) and not same(rec, k09), "-denoise-shot: the `off` camera's frame is developed "
               "with its note's knee, as -shoulder off develops it and not as 0.9 does")
        ck.say(os.path.exists("%s/dshot_off_rec/f0000.tone.txt" % d) and
               not os.path.exists("%s/dshot_plain_rec/f0000.tone.txt" % d),
               "-denoise-shot: its output's PFM carries the note it developed with (none for the defaults)")
        e_ev, e_plain = shot[("ev", "rec")][1], shot[("plain", "rec")][1]
        ck.say(e_ev is not None and e_plain and abs(e_ev / e_plain - 2.0) < 2e-3,
               "-denoise-shot: the `exposure 2` camera's frame at twice the exposure of the same film "
               "without it (%s against %s)" % (e_ev, e_plain))
        # -exposure: the output's note records the fixed gain, keeping the input's compensation, so the
        # output's PFM developed again (no -exposure) is that PNG.
        odir, rdir = "%s/dshot_ev_gain" % d, "%s/dshot_ev_gain_again" % d
        for x in (odir, rdir):
            os.makedirs(x, exist_ok=True)
            fresh(x + "/f0000.png")
        run(a.exe, ["-denoise-shot", "none", "%s/dshot_ev/f%%04d.pfm" % d, odir + "/f%04d.png", "0", "0",
                    "-exposure", "0.05"], out=odir + "/f0000")
        note = open(odir + "/f0000.tone.txt", encoding="utf-8").read() if os.path.exists(odir + "/f0000.tone.txt") else ""
        keys = dict(l.split("#")[0].split()[:2] for l in note.splitlines() if l.split("#")[0].split())
        ck.say(keys.get("gain") == "0.05" and keys.get("exposure") == "2",
               "-denoise-shot -exposure 0.05: the output's note records the gain and keeps the input's "
               "compensation (%s)" % ", ".join("%s %s" % kv for kv in sorted(keys.items())))
        run(a.exe, ["-denoise-shot", "none", odir + "/f%04d.pfm", rdir + "/f%04d.png", "0", "0"], out=rdir + "/f0000")
        g1, g2 = png(odir + "/f0000.png"), png(rdir + "/f0000.png")
        ck.say(same(g1, g2), "-denoise-shot of that output, no -exposure, develops it at the recorded gain (%s)" % (
            "byte-identical" if same(g1, g2) else describe(g1, g2)))

        # tools/grade_hdr.py develops each frame as its note says: the `ev` camera's frame (exposure 2) is its
        # render's PNG, to the level its docstring promises, and with --no-note it is not; the gain note too.
        gdir = "%s/grade_ev" % d
        for src, out, extra in (("%s/dshot_ev" % d, gdir, []), ("%s/dshot_ev" % d, gdir + "_nonote", ["--no-note"]),
                                (odir + "/f0000.pfm", gdir + "_gain", [])):
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "grade_hdr.py"), src, "--out", out] + extra,
                           capture_output=True, text=True)

        def worst(x, y):
            return int(np.abs(x.astype(int) - y.astype(int)).max()) if x is not None and y is not None else 999
        ref = png("%s/dshot_ev/f0000.png" % d)
        ck.say(worst(png(gdir + "/f0000.png"), ref) <= 1 and worst(png(gdir + "_nonote/f0000.png"), ref) > 1,
               "grade_hdr.py develops the `exposure 2` frame by its note, as its render did (up to %d level off; "
               "%d with --no-note)" % (worst(png(gdir + "/f0000.png"), ref), worst(png(gdir + "_nonote/f0000.png"), ref)))
        ck.say(worst(png(gdir + "_gain/f0000.png"), g1) <= 1,
               "grade_hdr.py develops -denoise-shot's output at its note's gain (up to %d level off)" %
               worst(png(gdir + "_gain/f0000.png"), g1))

        # -ev, the render's and -topng's: one checked parser (a typo is refused, not read as the number it
        # starts with) and one meaning (0 or below: the camera's own compensation, the render's authored one,
        # -topng's recorded one), so a render's flags can be handed to -topng as they are (0.476.0).
        bad = "%s/re_bad_ev.png" % d
        for v in ("2x", "abc", "2,5"):
            fresh(bad)
            rc, _ = run(a.exe, ["-topng", "%s/re_ev.png.ftbuf" % d, bad, "-ev", v], out=bad)
            ck.say(rc == 2 and not os.path.exists(bad), "-topng -ev %s is refused (exit %s)" % (v, rc))
        for v in ("0", "-1"):
            o = "%s/re_ev_topng_ev%s.png" % (d, v)
            fresh(o)
            rc, _ = run(a.exe, ["-topng", "%s/re_ev.png.ftbuf" % d, o, "-ev", v], out=o)
            ck.say(rc == 0 and same(png(o), png("%s/re_ev.png" % d)), "-topng -ev %s develops at the recorded "
                   "compensation: the render's own PNG (exit %s)" % (v, rc))
        img, _ = render(a.exe, four, "%s/re_ev_render0.png" % d, ["-camera", "ev", "-ev", "0"] + modeR)
        ck.say(same(img, png("%s/re_ev.png" % d)), "a render's -ev 0 is the camera's own compensation (%s)" % (
            "byte-identical" if same(img, png("%s/re_ev.png" % d)) else describe(img, png("%s/re_ev.png" % d))))
        img, log = render(a.exe, four, "%s/re_ev_render_typo.png" % d, ["-camera", "ev", "-ev", "2,5"] + modeR)
        ck.say(img is None and "-ev takes a number" in log, "a render's -ev 2,5 is refused, not read as 2")

        # The camera equation's aperture factor (absolute exposure, mode B, an f-number) is recorded apart
        # from the compensation: -topng -ev replaces the compensation alone, as a render's -ev does. (Mode B's
        # absolute film here is ~1e11 over mode R's, so the compensations are small enough to leave the image
        # unclipped: a clipped one looks the same at every exposure and would prove nothing.)
        aper = d + "/aperture.ftsl"
        write(aper, BOX.replace("spd preset:bb6500 }", "spd preset:bb6500  power 100 }") + NL +
              'camera "f8" { %s  lens 50  fstop 8  film { res 128 96  exposure 8e-11 } }' % VIEW)
        modeB = ["-mode", "B", "-device", "cpu", "-n", "400000"]
        out = "%s/re_f8.png" % d
        img, log = render(a.exe, aper, out, ["-checkpoint"] + modeB)
        own = "%s/re_f8_topng.png" % d
        fresh(own)
        run(a.exe, ["-topng", out + ".ftbuf", own], out=own)
        ck.say(img is not None and same(img, png(own)), "camera f8 (fstop 8, absolute, mode B): -topng of its "
               "checkpoint is its render's PNG (%s)" % ("byte-identical" if same(img, png(own)) else describe(img, png(own))))
        ck.say(img is not None and 0.0 < float(img.mean()) < 128.0 and white(img) < 0.01,
               "camera f8's image is neither black nor clipped (mean %.1f)" % (img.mean() if img is not None else -1))
        ref, _ = render(a.exe, aper, "%s/re_f8_ref3.png" % d, ["-ev", "2.4e-10"] + modeB)
        dev = "%s/re_f8_topng3.png" % d
        fresh(dev)
        run(a.exe, ["-topng", out + ".ftbuf", dev, "-ev", "2.4e-10"], out=dev)
        ck.say(ref is not None and same(ref, png(dev)) and not same(ref, img), "camera f8: -topng -ev 2.4e-10 is a "
               "render with -ev 2.4e-10, the aperture factor kept (%s)" % (
                   "byte-identical" if same(ref, png(dev)) else describe(ref, png(dev))))

        # A locked path's frame (exposure_lock): each records the level it was developed at.
        lockf = d + "/lock.ftsl"
        write(lockf, BOX + NL + 'camera_path "dolly" { look_at 0.5 0.45 0.5  up 0 1 0  fov_y 40  frames 3\n'
              '  film { res 128 96 }\n  key 0 0.5 0.55 2.2\n  key 1 0.1 0.8 1.4\n  exposure_lock\n}')
        ldir = d + "/lock_dolly"
        if os.path.isdir(ldir):
            for f in os.listdir(ldir):
                os.remove(os.path.join(ldir, f))
        rc, log = run(a.exe, ["-in", lockf, "-o", d + "/lock.png", "-camera", "dolly", "-window-min",
                              "-checkpoint", "-hdr"] + modeR, out=d + "/lock")
        frames = sorted(f for f in os.listdir(ldir) if f.endswith(".png")) if os.path.isdir(ldir) else []
        ck.say(rc == 0 and len(frames) == 3, "the locked path rendered its 3 frames (%s)" % ", ".join(frames))
        for k, f in enumerate(frames):
            src = os.path.join(ldir, f)
            own = "%s/re_lock%d_topng.png" % (d, k)
            fresh(own)
            run(a.exe, ["-topng", src + ".ftbuf", own], out=own)
            ck.say(same(png(src), png(own)), "locked frame %d: -topng of its checkpoint, no flags, is its "
                   "render's PNG (%s)" % (k, "byte-identical" if same(png(src), png(own)) else describe(png(src), png(own))))
        if frames:
            src = os.path.join(ldir, frames[-1])
            mine = "%s/re_lock_remeter.png" % d
            fresh(mine)
            rc, tlog = run(a.exe, ["-topng", src + ".ftbuf", mine, "-remeter"], out=mine)
            m = [l for l in tlog.splitlines() if "auto-exposure=" in l]
            ck.say(rc == 0 and png(mine) is not None and not same(png(src), png(mine)),
                   "the last locked frame with -remeter: its own auto-exposure, not the lock's (%s)" %
                   (m[-1].split("auto-exposure=")[-1] if m else "?"))

        # Denoised renders: -topng applies the denoisers the render recorded; -no-denoise drops them.
        for tag, extra in (("filter", ["-denoise"]), ("oidn", ["-oidn", "-oidn-write-guides"])):
            out = "%s/re_dn_%s.png" % (d, tag)
            img, log = render(a.exe, four, out, ["-camera", "plain", "-checkpoint"] + extra + modeR)
            if img is None and "-oidn" in log:
                print("(no OIDN here: %s)" % log.strip().splitlines()[-1][:200])
                continue
            own, raw = "%s/re_dn_%s_topng.png" % (d, tag), "%s/re_dn_%s_raw.png" % (d, tag)
            fresh(own, raw)
            rc, tlog = run(a.exe, ["-topng", out + ".ftbuf", own], out=own)
            ck.say(rc == 0 and same(img, png(own)), "a render with %s: -topng of its checkpoint, no flags, is its "
                   "PNG (%s)" % (" ".join(extra), "byte-identical" if same(img, png(own)) else describe(img, png(own))))
            run(a.exe, ["-topng", out + ".ftbuf", raw, "-no-denoise"], out=raw)
            ck.say(png(raw) is not None and not same(img, png(raw)), "... and with -no-denoise it is not")

        # The sky a forward camera sees, which its checkpoint holds apart from the photon film: modes A and B
        # on one camera (runRender) and the shared model-B flight of two.
        sky = d + "/sky.ftsl"
        cam_s = 'camera "%s" { eye %s  look_at 0 0.5 0  up 0 1 0  fov_y 45  film { res 96 72 } }'
        write(sky, open(os.path.join(ROOT, "scenes", "envlight.ftsl"), encoding="utf-8").read()
              .split("# --- camera")[0] + NL + cam_s % ("s1", "0 1.1 3.4") + NL + cam_s % ("s2", "0.6 1.4 3.0"))
        for tag, args in (("B", ["-camera", "s1", "-mode", "B"]), ("A", ["-camera", "s1", "-mode", "A"]),
                          ("Bshared", ["-camera", "all", "-mode", "B"])):
            out = "%s/re_sky_%s.png" % (d, tag)
            outs = [out] if tag != "Bshared" else ["%s_s1.png" % out[:-4], "%s_s2.png" % out[:-4]]
            fresh(*outs)
            rc, log = run(a.exe, ["-in", sky, "-o", out, "-window-min", "-device", "cpu", "-n", "400000",
                                  "-checkpoint"] + args, out=out)
            if tag == "Bshared":
                ck.say("shared model-B pass" in log, "the sky scene's two cameras rode one shared flight")
            for o in outs:
                own = o[:-4] + "_topng.png"
                fresh(own)
                run(a.exe, ["-topng", o + ".ftbuf", own], out=own)
                ck.say(png(o) is not None and same(png(o), png(own)), "sky, mode %s: -topng of %s's checkpoint is "
                       "its render's PNG, the sky drawn back (%s)" % (tag, os.path.basename(o),
                                                                  "byte-identical" if same(png(o), png(own))
                                                                  else describe(png(o), png(own))))

        # Forward compatibility: a later build's additions are passed over, the known part still read.
        # A note with a key this build does not know:
        src, fut = "%s/dshot_off" % d, "%s/dshot_future" % d
        os.makedirs(fut, exist_ok=True)
        for sfx in (".pfm", ".tone.txt"):
            with open(src + "/f0000" + sfx, "rb") as f1, open(fut + "/f0000" + sfx, "wb") as f2:
                f2.write(f1.read())
        with open(fut + "/f0000.tone.txt", "a", encoding="utf-8", newline="") as f:
            f.write("future 3    # a key from a later build" + NL)
        odir = fut + "_out"
        os.makedirs(odir, exist_ok=True)
        fresh(odir + "/f0000.png")
        rc, log = run(a.exe, ["-denoise-shot", "none", fut + "/f%04d.pfm", odir + "/f%04d.png", "0", "0"],
                      out=odir + "/f0000")
        ck.say(rc == 0 and "unknown key 'future'" in log and same(png(odir + "/f0000.png"), shot[("off", "rec")][0]),
               "a note with an unknown key: warned of, and the frame developed with the keys known (exit %d)" % rc)
        # ... and a checkpoint with a FTTONE01 flag bit and a FTDEVEL1 entry this build does not know.
        with open("%s/re_f8.png.ftbuf" % d, "rb") as f:
            blob = bytearray(f.read())
        t = blob.rfind(b"FTTONE01")
        ck.say(t > 0 and blob[t - 8:t] == b"FTDEVEL1", "camera f8's checkpoint holds a develop record "
               "(FTDEVEL1) before its tone section")
        flags = int.from_bytes(blob[t + 24:t + 32], "little") | 2
        blob[t + 24:t + 32] = flags.to_bytes(8, "little")
        total = int.from_bytes(blob[t - 16:t - 8], "little")
        entry = b"FUTURE01" + (8).to_bytes(8, "little") + b"\x01" * 8
        blob[t - 16:t - 8] = (total + len(entry)).to_bytes(8, "little")
        blob[t - 16:t - 16] = entry
        fut_ck = "%s/re_f8_future.png.ftbuf" % d
        with open(fut_ck, "wb") as f:
            f.write(bytes(blob))
        own = "%s/re_f8_future_topng.png" % d
        fresh(own)
        rc, log = run(a.exe, ["-topng", fut_ck, own], out=own)
        ck.say(rc == 0 and "flags this build does not know" in log and same(png(own), png("%s/re_f8.png" % d)),
               "a checkpoint with an unknown tone flag and an unknown record entry: developed with the known "
               "part, the render's PNG (exit %d)" % rc)

        # The note describes the PFM beside it: when that PFM cannot be written, the note is not touched.
        out = "%s/re_nopfm.png" % d
        blocker = out[:-4] + ".pfm"
        if os.path.isdir(blocker):
            os.rmdir(blocker)
        fresh(out)
        os.makedirs(blocker)                         # a directory where the PFM would go
        rc, log = run(a.exe, ["-in", four, "-o", out, "-window-min", "-camera", "off", "-hdr"] + modeR, out=out)
        ck.say("could not write" in log and not os.path.exists(tone_note(out)),
               "a -hdr render whose PFM cannot be written writes no tone note beside it")
        os.rmdir(blocker)

        section5_0476(a, d, ck, four, sky, ldir, frames, modeR, modeB)
        section5_0476_1(a, d, ck, four, modeR, before_version)


    print("PASS" if ck.ok else "FAILED")
    return 0 if ck.ok else 1


if __name__ == "__main__":
    sys.exit(main())
