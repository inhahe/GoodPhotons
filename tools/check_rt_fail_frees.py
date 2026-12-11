"""Regression check: a mode-J frame whose launch on the RT cores fails under -rtcores on frees what it holds.

    python tools/check_rt_fail_frees.py [--exe ftrace.exe]

Under -rtcores on a failed launch throws out of the render (otRouteFailed), which -serve catches before the next
frame. Mode J's beam queue (some 0.9 GB: its segments, hits and resume slots) and point-merge queue, their counters
and events, are the frame's buffers (CudaBdptBuffers), freed on every way out by their owner (the epoch loop's, or
the call's own); freed only at the render's end, as they once were, a failed frame left them on the card for the
rest of the session. One -serve process renders check_rtcores'
fog box three times in mode J at one sample (three launches a frame: its surface map's light pass, then two of its
samples'), the second frame's first samples' launch -- its queues made by then -- made to fail
(FTRACE_RTCORES_FAIL_BDPT_LAUNCH=5, which counts the light passes too), and the VRAM preflight's free memory before
the third frame must be what it was before the second -- within 0.1 GB, where a leaked beam queue takes 0.9.

Needs a CUDA device and an ftrace built with the OptiX render build; says so and passes where either is missing.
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
import check_rtcores  # noqa: E402  (its scenes)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    a = ap.parse_args()
    out = os.path.join(ROOT, "png", "check_rt_fail_frees")
    os.makedirs(out, exist_ok=True)
    scene = os.path.join(out, "fog.ftsl")
    torus = os.path.join(ROOT, "scenes", "torus_fat.obj").replace(chr(92), "/")
    with open(scene, "w", encoding="utf-8", newline="") as f:
        f.write(check_rtcores.BOX.format(torus=torus, medium="medium { sigma_t 0.6  albedo 0.85  g 0.0 }"))
    cmd = [a.exe, "-serve", "-in", scene, "-mode", "J", "-device", "gpu", "-spp", "1", "-beamepochs", "1",
           "-jbeams", "20000", "-hdr", "-no-meter", "-seed", "7", "-rtcores", "on", "-o",
           os.path.join(out, "frame.png")]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", cwd=ROOT,
                         env=dict(os.environ, FTRACE_RTCORES_FAIL_BDPT_LAUNCH="5"))
    frees, failed, text = [], [], []
    try:
        for k in range(3):
            got_free, frame_failed = None, False
            for line in p.stdout:
                text.append(line)
                m = re.search(r"\[vram\] ([\d.]+) GB free of", line)
                if m and got_free is None:
                    got_free = float(m.group(1))
                if "a mode-J launch failed on the RT cores: its launch:" in line:   # its samples', not its light pass
                    frame_failed = True
                if line.startswith("[serve] done"):
                    break
            else:
                raise RuntimeError("ftrace -serve ended before frame %d" % (k + 1))
            frees.append(got_free)
            failed.append(frame_failed)
            if k < 2:
                p.stdin.write(scene + NL)
                p.stdin.flush()
        p.stdin.write("quit" + NL)
        p.stdin.flush()
        p.wait(timeout=120)
    except Exception as e:   # noqa: BLE001 -- say what the process printed, whatever went wrong
        p.kill()   # a -serve process of our own, idle at its prompt: no render to wedge
        print("%s%s%s" % (e, NL, "".join(text[-30:])))
        print("FAIL")
        return 1
    whole = "".join(text)
    if "without the OptiX render build" in whole or "no cuda" in whole.lower():
        print("skipped: no CUDA device, or an ftrace built without OptiX" + NL + "PASS")
        return 0
    ok = (None not in frees and failed == [False, True, False] and abs(frees[2] - frees[1]) <= 0.1)
    print("free before each frame: %s GB; the second frame's launch failed: %s; the third frame found %s"
          % (", ".join("%.2f" % f if f is not None else "?" for f in frees), "yes" if failed[1] else "NO",
             "the card as the second did" if ok else "LESS (%.2f GB held by the failed frame)"
             % ((frees[1] or 0) - (frees[2] or 0))))
    if not ok:
        print("".join(text[-40:]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
