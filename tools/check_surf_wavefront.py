"""Regression check: GPU mode J's queued point merges render what the inline gather renders, in
waves the queue holds.

    python tools/check_surf_wavefront.py [--out png/check_surf_wavefront] [--exe ftrace.exe]

kBdptT queues each camera vertex's surface gather (DSurfQueue) for kWfSurfGather, which gathers a
site with a whole warp and adds it to the film (render_cuda.cu, SURF-WAVEFRONT). The photons,
their weights and the film's terms are the inline gather's (FTRACE_NOSURFWF=1); only the order of
the film's atomic sums differs, which moves a float32 pixel by a rounding at most
(ORDER_TOL). So it requires, against the inline gather's image of the same scene:

  - on _fog_cornell's surface merges (`-jbeams off`, 4 spp at 160x120): every site through the
    queue (the run's point-merge line, none inline) and the inline gather's image; the inline run
    itself printing no point-merge line, i.e. bypassing the queue;
  - the same image with the queue shrunk to 32 requests (FTRACE_SURFWFCAP), which turns sites
    away to the inline gather every wave;
  - in tools/check_jchroma.py's box of chromatic fog (beams and point merges, 8 spp at 64x64),
    where a site carries a JSPEC carrier and chromatic weights' bins in the queue's side tables:
    every site through the queue -- a site whose table the queue lacked would be counted inline --
    and the inline gather's image;
  - in scenes/_caustic_box.ftsl at five times its surface radius (`-jsurf-radius 0.087`), where a
    site holds hundreds of photons and the warp's queue (dSiteListWarp) runs full rounds and carries
    remainders, which the scenes' own radii seldom reach: every site through the queue, some whose
    queue carried past a warp (the point-merge line's count), and the inline gather's image.

These render one light-side epoch (`-beamepochs 1`): the point-merge line reports the frame's
first. The images are compared on the CUDA kernels (-rtcores off): on the RT cores the inline
gather is the OptiX programs' compile, whose roundings part from kWfSurfGather's by more than a
sum's order (0.00045 of a pixel on the fog), which check_rtcores' J_box and J_inline hold as they
hold every RT route. The queue's own checks (every site through it, sites turned away, the waves)
run on both routes (-rtcores off and on), the queue being the same CUDA kernel's beside either.
And the waves' sizes (renderBdptCuda's surfWave): with the queue shrunk to 2048 requests
and FTRACE_WAVE_DEBUG's line a wave, over two epochs, the chunks split into several waves, and no
wave past the first chunk turns a site away -- each is sized by the band profile the chunk before
left, the next epoch's first chunk by the last epoch's. Only the first chunk, with no profile, may.
The two epochs share the frame's queue (CudaBdptBuffers), so the second renders through the queue
the first made.

Exits 1 on any failure.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import fogbox  # noqa: E402
from pfm import ORDER_TOL, image_diff, read_pfm  # noqa: E402
from check_jchroma import SCENE as CHROMA_SCENE  # noqa: E402

LINE = re.compile(r"mode J point merges: (\d+) sites gathered a warp each \(([\d.]+) a path\) "
                  r"in [\d.]+ s of GPU time, (\d+) inline")
CARRIED = re.compile(r"mode J point merges: .*?, (\d+) past a warp")   # sites whose queue carried
WAVE = re.compile(r"\[wave\] c=\d+ paths (\d+)\.\.(\d+) \(\d+\), (\d+) point-merge sites "
                  r"\((\d+) turned away\)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_surf_wavefront"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    exe, d = os.path.abspath(a.exe), os.path.abspath(a.out)
    os.makedirs(d, exist_ok=True)
    fog = os.path.join(ROOT, "scenes", "_fog_cornell.ftsl")
    chroma = os.path.join(d, "chroma.ftsl")
    with open(chroma, "w", encoding="utf-8", newline="") as f:
        f.write(CHROMA_SCENE)
    FOG = [fog, "-r", "160", "120", "-spp", "4", "-jbeams", "off"]
    CHROMA = [chroma, "-r", "64", "64", "-spp", "8", "-max-bounce", "8", "-jsurf"]
    WIDE = [os.path.join(ROOT, "scenes", "_caustic_box.ftsl"), "-r", "64", "64", "-spp", "4",
            "-jsurf-radius", "0.087"]
    check = fogbox.Checks(62)
    logs = []

    def run(tag, args, env, epochs=1, rt="off"):
        png = os.path.join(d, tag + ".png")
        for stale in (png, png[:-4] + ".pfm"):
            if os.path.exists(stale):
                os.remove(stale)
        cmd = [exe, "-in"] + args + ["-mode", "J", "-device", "gpu", "-rtcores", rt, "-seed", "3",
                                     "-beamepochs", str(epochs), "-hdr", "-no-meter",
                                     "-window-min", "-o", png]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=dict(os.environ, **env))
        log = p.stdout + p.stderr
        logs.append("--- " + tag + NL + log[-600:])
        pfm = png[:-4] + ".pfm"
        return p.returncode, log, (read_pfm(pfm, top_down=False) if os.path.exists(pfm) else None)

    def through_queue(name, rc, log, img, carries):
        """Checks a queued run rendered, every site through the queue, and with `carries` that some
        site's queue held more than a warp's photons and carried the rest."""
        m = LINE.search(log)
        if carries:
            c = CARRIED.search(log)
            check(name + ": some site's queue carries past a warp", c is not None and int(c.group(1)) > 0,
                  ("%s sites" % c.group(1)) if c else "no count in the point-merge line")
        check(name + ": the queue renders, every site through it",
              rc == 0 and img is not None and m is not None and int(m.group(1)) > 0 and m.group(3) == "0",
              ("%s sites, %s a path, %s inline" % m.groups()) if m else "rc %d, no point-merge line" % rc)

    def pair(name, args, carries=False):
        """The inline gather's image and the queue's on the CUDA kernels; checks both ran as asked, and
        the queue on the RT cores too. Returns the inline image."""
        rc0, log0, inline = run(name + "_inline", args, {"FTRACE_NOSURFWF": "1"})
        rc1, log1, queued = run(name + "_queued", args, {})
        check(name + ": the inline gather renders, bypassing the queue",
              rc0 == 0 and inline is not None and LINE.search(log0) is None,
              "rc %d%s" % (rc0, ", a point-merge line" if LINE.search(log0) else ""))
        through_queue(name, rc1, log1, queued, carries)
        if inline is not None and queued is not None:
            r, n = image_diff(inline, queued)
            check(name + ": ...the image the inline gather's", r < ORDER_TOL,
                  "largest change %.2g of the pixel, %d values differ" % (r, n))
        through_queue(name + " on the RT cores", *run(name + "_queued_rt", args, {}, rt="on"), carries)
        return inline

    inline = pair("fog", FOG)
    for rt in ("off", "on"):
        where, sfx = (" on the RT cores", "_rt") if rt == "on" else ("", "")
        rc2, log2, tiny = run("fog_tiny" + sfx, FOG, {"FTRACE_SURFWFCAP": "32"}, rt=rt)
        m2 = LINE.search(log2)
        check("fog%s: a 32-request queue turns sites away inline" % where,
              rc2 == 0 and m2 is not None and int(m2.group(3)) > 0,
              ("%s sites, %s inline" % (m2.group(1), m2.group(3))) if m2 else "rc %d" % rc2)
        if rt == "off" and inline is not None and tiny is not None:
            r, n = image_diff(inline, tiny)
            check("fog: ...and renders the same image", r < ORDER_TOL,
                  "largest change %.2g of the pixel, %d values differ" % (r, n))

        rc3, log3, _ = run("fog_sized" + sfx, FOG,
                           {"FTRACE_SURFWFCAP": "2048", "FTRACE_WAVE_DEBUG": "1"}, epochs=2, rt=rt)
        waves = [tuple(int(g) for g in m.groups()) for m in WAVE.finditer(log3)]
        starts = [i for i, w in enumerate(waves) if w[0] == 0]   # a chunk's first wave
        later = waves[starts[1]:] if len(starts) > 1 else []
        check("fog%s: a 2048-request queue splits the chunks into waves" % where,
              rc3 == 0 and len(starts) >= 2 and len(waves) >= 2 * len(starts),
              "rc %d, %d waves in %d chunks" % (rc3, len(waves), len(starts)))
        away = sum(w[3] for w in later)
        check("...none past the first chunk turning a site away",
              len(later) > 0 and away == 0,
              "%d sites turned away in %d waves (the first chunk: %d)"
              % (away, len(later), sum(w[3] for w in waves[:len(waves) - len(later)])))

    pair("chroma", CHROMA)
    pair("wide", WIDE, carries=True)
    return check.verdict(NL.join(logs[-3:]))


if __name__ == "__main__":
    sys.exit(main())
