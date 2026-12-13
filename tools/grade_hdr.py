#!/usr/bin/env python3
"""Develop a rendered PFM sequence to PNG with a keyframed exposure ramp.

WHY THIS EXISTS
---------------
`-hdr` writes a scene-linear PFM beside every frame: no exposure, no transfer curve, no
clamp. The PNG beside it is ONE development of that data, and for a flythrough it is
deliberately a rigid one -- `exposure_lock` shares frame 0's anchor across every frame so the
sequence cannot flicker.

That is the right default and the wrong final answer for a shot with range in it. Measured on
`gallery_rain`: a front-lit gallery frame and a sun-facing frame are **4.7 stops** apart, and
against a frame-0 anchor 22.2 % of the backlit frame clips. No single exposure serves both.
The PFMs hold it all -- the brightest pixel in that frame is ~50000x the anchor -- so the fix
is to choose exposure AFTER the render, per frame, and ramp it smoothly. That is what a real
pipeline does: render linear, grade later. No re-render, and `exposure_lock` keeps doing its
job for the preview PNGs.

IT MATCHES THE RENDERER'S DEVELOPMENT EXACTLY, which is the whole point of it living in
`tools/` rather than being a scratch script. main.cpp's film->image path is:

    v   = linear * exposure                       # exposure = gain * expComp
    v   = toneShoulder(v, k)                      # the highlight knee (default 0.9)
    out = clamp(srgbGamma(v) * 255 + 0.5, 0, 255) # TRUE sRGB, not a 2.2 power

with `srgbGamma` from color.h (12.92*c below 0.0031308, else 1.055*c^(1/2.4) - 0.055), the
shoulder `toneShoulder` from color.h too (a pixel whose brightest channel m exceeds the knee k
is scaled, all three channels alike, to bring m to k + (1-k)(m-k)/((m-k)+(1-k)); `--shoulder
off` is the plain clip), and two exposure modes:

  * absolute  -- exposure = ABS_EXPOSURE_GAIN (6.0) * expComp. Scene power flows straight
                 through; the anchor and the path lock are bypassed. `gallery_rain` is this.
  * auto      -- eAuto = 0.9 / p99, where p99 is the 99th percentile of max(R,G,B) over the
                 linear frame: each frame's own, unless a lock set it (its note's `anchor`).
                 A frame under 1 % lit (p99 0) asks for no level and shows at eAuto 1.
                 `--anchor` reuses one value for all of them, which is what `exposure_lock`
                 does inside the renderer.

where expComp is the camera's compensation (its film's exposure/iso/shutter, or -ev) times the
camera equation's aperture factor an absolute mode-B camera with an f-number takes.

An approximation here (a 2.2 power, or a different percentile) would make graded frames
subtly mismatch the renderer's own PNGs, which is worse than not having the tool.

EACH FRAME'S TONE NOTE IS READ BY DEFAULT. A -hdr render writes `<stem>.tone.txt` beside every
PFM (main.cpp writeToneNote; since 0.477.0 at the default tone too, before it only otherwise): the
compensation, the knee, absolute exposure, the aperture factor, the auto-exposure level a lock (or
loom's stabilize_exposure) developed it at, a fixed gain (-denoise-shot -exposure). Each is the
default for that frame; a flag given on the command line replaces it (`--absolute` /
`--no-absolute`, `--exp-comp`, `--anchor`, `--per-frame-auto`, `--shoulder`; any of the exposure
ones drops a recorded fixed gain), and `--no-note` reads none. A frame whose note records no level
metered itself in the render, and is developed at its own level here too. So a flat development with
no flags reproduces the renderer's PNGs, frame by frame, for every frame with a note, whether its
sequence was locked, metered frame by frame, or both (a directory of the two).

A frame with NO note was written before 0.477.0, and nothing says whether a lock developed it. Such
frames are held at the level of the first of them with light in it, as `exposure_lock` holds a
sequence (and as this tool held every frame before 0.476), which it says; one under 1 % lit before
it sets no level and shows at exposure 1, as the renderer's lock passes over a near-black frame. That
reproduces a note-less sequence locked at its first lit frame's level; note-less frames that metered
themselves (stills, or a sequence rendered unlocked) come out at that frame's level, not each at its
own as rendered -- `--per-frame-auto` develops each at its own.

USAGE
-----
    # gallery_rain: absolute mode, its film block's exposure 0.25, dim the sun-facing section
    python tools/grade_hdr.py png/rain_fly --absolute --exp-comp 0.25 \
           --ev 0:0 240:0 280:-4.5 330:-4.5 370:0 --out png/rain_graded

    # flat development, no ramp (reproduces the renderer's PNG: the notes say absolute, 0.25)
    python tools/grade_hdr.py png/rain_fly --out png/check

`--ev` takes `frame:stops` pairs; stops are EV offsets applied on top of the base exposure
(negative = darker). Between keys the ramp is SMOOTHSTEP, not linear: a linear ramp has a
corner in its derivative at each key, and a visible exposure kink is exactly what grading is
supposed to avoid. Before the first key and after the last, the nearest key is held.
"""
import argparse
import os
import re
import struct
import sys
import zlib

import numpy as np
from pfm import read_pfm as _read_pfm  # noqa: E402
from sidecars import AOV_SUFFIXES  # noqa: E402

ABS_EXPOSURE_GAIN = 6.0          # main.cpp: constexpr double ABS_EXPOSURE_GAIN


def read_pfm(path):
    """A PFM as h x w x 3 float64, row 0 the image's top, a grey one widened to three
    channels (what this module's importers read)."""
    img = _read_pfm(path, top_down=True)
    return np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img


def srgb_gamma(c):
    """color.h srgbGamma, vectorised. NOT a 2.2 power."""
    c = np.maximum(c, 0.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def tone_shoulder(v, k):
    """color.h toneShoulder, vectorised over an h x w x 3 exposed image. k >= 1 is none."""
    if k >= 1.0:
        return v
    m = v.max(axis=2, keepdims=True)
    hit = (m > k) & np.isfinite(m)
    d = m - k
    w = 1.0 - k
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        s = (k + w * d / (d + w)) / m        # NaN where m is 0: not used there
        return np.where(hit, v * s, v)


def shoulder_arg(s):
    """`--shoulder`: `off`, or a knee in (0, 1) (1 is off too) -- ftrace's own rule."""
    if s == "off":
        return 1.0
    try:
        k = float(s)
    except ValueError:
        k = -1.0
    if not (0.0 < k <= 1.0):
        raise argparse.ArgumentTypeError("a knee above 0 and below 1, or `off`, not %r" % s)
    return k


def write_png(path, rgb8):
    h, w, _ = rgb8.shape
    raw = b"".join(b"\x00" + rgb8[j].tobytes() for j in range(h))

    def chunk(tag, data):
        head = struct.pack(">I", len(data)) + tag + data
        return head + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def auto_level(lin):
    """main.cpp autoExposureOf: the auto-exposure level a frame asks for, 0.9 / p99 with p99 over max(R,G,B),
    or 0 when it asks for none (under 1 % of it lit), which shows at exposure 1 and sets no lock's level."""
    lum = np.maximum(lin.max(axis=2), 0.0).ravel()
    k = int(0.99 * (lum.size - 1))
    p99 = np.partition(lum, k)[k]
    return (0.9 / p99) if p99 > 0 else 0.0   # 0.9: color.h's kAutoExposureTarget


# The keys of a tone note (main.cpp writeToneNote / readToneNote) and their defaults.
NOTE_DEFAULTS = {"exposure": 0.0, "shoulder": 0.9, "absolute": 0.0, "aperture": 1.0, "anchor": 0.0, "gain": 0.0}
_said_unknown = set()


def tone_note_path(pfm_path):
    return os.path.splitext(pfm_path)[0] + ".tone.txt"


def read_tone_note(pfm_path):
    """The tone note beside a PFM, as a dict of NOTE_DEFAULTS' keys, or None when there is none (the
    render developed it at the defaults). Read as ftrace reads it: `key value` lines, `#` comments; a
    key it does not know (a newer build's) is passed over with a warning; a known one that is not a
    number, or a note without exposure, shoulder and absolute, is an error (ValueError)."""
    path = tone_note_path(pfm_path)
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return None
    note, seen = dict(NOTE_DEFAULTS), set()
    for line in lines:
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        key = words[0]
        if key in ("aovs", "image") or key.startswith("aov."):
            continue                            # which guide/AOV PFMs (0.476.1) and image file (0.478.0) are the
                                                # frame's: not ours to read
        if key not in NOTE_DEFAULTS:
            if key not in _said_unknown:
                _said_unknown.add(key)
                print("warning: %s: unknown key %r (a newer build's?) passed over" % (path, key),
                      file=sys.stderr)
            continue
        try:
            if len(words) != 2:
                raise ValueError
            v = float(words[1])
        except ValueError:
            raise ValueError("%s: %r is not a key and a number" % (path, line))
        if not np.isfinite(v):
            raise ValueError("%s: %r is not a key and a number" % (path, line))
        note[key] = v
        seen.add(key)
    if not {"exposure", "shoulder", "absolute"} <= seen:
        raise ValueError("%s lacks one of exposure, shoulder, absolute" % path)
    return note


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ev_at(frame, keys):
    """Smoothstep-interpolated EV offset at `frame`; nearest key held outside the range."""
    if not keys:
        return 0.0
    if frame <= keys[0][0]:
        return keys[0][1]
    if frame >= keys[-1][0]:
        return keys[-1][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f0 <= frame <= f1:
            if f1 == f0:
                return v1
            return v0 + (v1 - v0) * smoothstep((frame - f0) / float(f1 - f0))
    return keys[-1][1]


def frame_index(path):
    m = re.search(r"(\d+)(?!.*\d)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="directory of .pfm frames, or a single .pfm")
    ap.add_argument("--out", required=True, help="output directory for PNGs")
    ap.add_argument("--absolute", action=argparse.BooleanOptionalAction, default=None,
                    help="absolute EV: exposure = 6.0 * --exp-comp (bypasses any anchor); "
                         "--no-absolute auto-exposes. Default: the frame's note, else auto")
    ap.add_argument("--exp-comp", type=float, default=None,
                    help="the camera's exposure compensation (film block `exposure`); default: "
                         "the frame's note, else 1")
    ap.add_argument("--anchor", type=float, default=None,
                    help="auto mode: reuse this anchor for every frame (what exposure_lock "
                         "does). 0 = derive it from the first frame with light in it and hold it. "
                         "Default: the level the frame's note records (a lock's), else the frame's "
                         "own, as the render developed it; frames with no note (before 0.477.0), "
                         "the first lit such frame's")
    ap.add_argument("--per-frame-auto", action="store_true",
                    help="auto mode: every frame at its own level, a lock's recorded one too. "
                         "Flickers where a lock held it still; for stills.")
    ap.add_argument("--ev", nargs="*", default=[], metavar="FRAME:STOPS",
                    help="keyframed EV offsets, e.g. 0:0 280:-4.5 370:0")
    ap.add_argument("--shoulder", type=shoulder_arg, default=None, metavar="K|off",
                    help="the tone map's highlight knee, as ftrace's -shoulder / film `shoulder` "
                         "(default: the frame's note, else 0.9; off = the plain clip)")
    ap.add_argument("--no-note", action="store_true",
                    help="read no frame's tone note: develop at the flags and the defaults alone")
    args = ap.parse_args(argv)

    keys = []
    for spec in args.ev:
        try:
            f, v = spec.split(":")
            keys.append((int(f), float(v)))
        except ValueError:
            ap.error("--ev takes FRAME:STOPS pairs, got %r" % spec)
    keys.sort()

    if os.path.isdir(args.src):
        # The frames' own PFMs, not the guides and AOVs beside them (-oidn-write-guides, -write-aovs).
        files = sorted(os.path.join(args.src, n) for n in os.listdir(args.src)
                       if n.lower().endswith(".pfm") and not n.lower().endswith(AOV_SUFFIXES))
    else:
        files = [args.src]
    if not files:
        print("no .pfm files in %s -- did the render pass -hdr?" % args.src, file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)

    held = args.anchor if args.anchor is not None and args.anchor > 0 else 0.0
    unnoted = 0.0                       # the level frames with no note are held at: the first lit one's
    # Any exposure flag says how to expose: a gain a note records (-denoise-shot -exposure) then goes.
    exposure_flags = (args.absolute is not None or args.exp_comp is not None or args.anchor is not None
                      or args.per_frame_auto)
    said_note = False
    for path in files:
        lin = read_pfm(path)
        idx = frame_index(path)
        try:
            note = None if args.no_note else read_tone_note(path)
        except ValueError as e:
            print("error: %s" % e, file=sys.stderr)
            return 1
        if note is not None and not said_note:
            said_note = True
            print("reading each frame's tone note (%s ...); the flags given replace its part"
                  % os.path.basename(tone_note_path(path)))
        rec = note or NOTE_DEFAULTS
        knee = args.shoulder if args.shoulder is not None else rec["shoulder"]
        absolute = args.absolute if args.absolute is not None else rec["absolute"] != 0.0
        c = args.exp_comp if args.exp_comp is not None else rec["exposure"]
        comp = (c if c > 0 else 1.0) * rec["aperture"]     # FilmTone::compensation
        if rec["gain"] > 0 and not exposure_flags:
            base = rec["gain"]                  # a fixed gain, in place of all the rest
        elif absolute:
            base = ABS_EXPOSURE_GAIN * comp
        else:
            # A frame that asks for no level (auto_level 0) shows at 1, and sets none of the levels held below.
            if args.per_frame_auto:
                e_auto = auto_level(lin) or 1.0
            elif args.anchor is None and note is None and not args.no_note:
                # Written before 0.477.0: nothing says whether a lock developed it. Held at the level of the first
                # such frame with light in it, as a lock holds a sequence.
                if unnoted <= 0.0:
                    unnoted = auto_level(lin)
                    if unnoted > 0.0:
                        print("%s has no tone note (a render before 0.477.0): nothing says whether a lock developed "
                              "it, so the frames without one are held at its level, %.6g, as exposure_lock holds a "
                              "sequence (--per-frame-auto develops each at its own)"
                              % (os.path.basename(path), unnoted))
                e_auto = unnoted or 1.0
            elif args.anchor is None:
                # As the render developed it: at the level a lock exposed it at, else at its own.
                e_auto = rec["anchor"] if rec["anchor"] > 0 else (auto_level(lin) or 1.0)
            else:
                if held <= 0.0:
                    held = auto_level(lin)      # --anchor 0: the first lit frame sets it, as exposure_lock does
                e_auto = held or 1.0
            base = e_auto * comp
        ev = ev_at(idx, keys)
        exposure = base * (2.0 ** ev)
        rgb8 = np.clip(srgb_gamma(tone_shoulder(lin * exposure, knee)) * 255.0 + 0.5,
                       0, 255).astype(np.uint8)
        out = os.path.join(args.out,
                           os.path.splitext(os.path.basename(path))[0] + ".png")
        write_png(out, rgb8)
        clipped = 100.0 * float((lin * exposure > 1.0).mean())
        print("%s  frame %5d  EV %+.2f  exposure %.4g  clipped %.2f%%"
              % (os.path.basename(out), idx, ev, exposure, clipped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
