"""A sampling profiler from cdb: run a command, attach cdb to it non-invasively again and again, and count the
functions on its main thread's stack -- on top, and anywhere in it.

    D:/python314/python.exe tools/cdb_sample.py [--samples 40] [--warmup 2] [--pdb DIR] -- <program> [args ...]

Each attach suspends the process for a moment, prints thread 0's stack and detaches (`cdb -pv`), so a run of a few
seconds of steady work gives a few dozen samples. Frames are named only where the program has a .pdb (`--pdb` its
directory, else the program's own): ftrace's Release build has none, a bench built with /Zi does (tools/ftslbench.bat).
The program is never killed: once the samples are taken it is waited for, so give it a bounded workload.
"""
import argparse
import collections
import os
import re
import subprocess
import sys
import time

CDB = "C:/utils/dbg/cdb.exe"   # the real debugger; the `cdb` on Git Bash's PATH is a shim Windows Python cannot run
FRAME = re.compile(r"^\s*(?:[0-9a-f`]+|\(Inline Function\))\s+[0-9a-f`-]+\s+(\S+)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--warmup", type=float, default=2.0, help="seconds before the first sample")
    ap.add_argument("--pdb", default="", help="directory of the program's .pdb (default: the program's own)")
    ap.add_argument("--top", type=int, default=25, help="functions listed")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- program [args ...]")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no program given")
    if os.path.exists(cmd[0]):   # CreateProcess does not resolve a relative path with directories in it
        cmd[0] = os.path.abspath(cmd[0])
    pdb = a.pdb or os.path.dirname(cmd[0])
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(a.warmup)
    top, anywhere, done = collections.Counter(), collections.Counter(), 0
    for _ in range(a.samples):
        if p.poll() is not None:
            break
        r = subprocess.run([CDB, "-pv", "-p", str(p.pid), "-y", pdb, "-c", "~0 k 60;qd"],
                           capture_output=True, text=True, errors="replace")
        frames = [m.group(1).split("+0x")[0] for m in map(FRAME.match, r.stdout.splitlines())
                  if m and "!" in m.group(1)]
        if frames:
            done += 1
            top[frames[0]] += 1
            for f in set(frames):
                anywhere[f] += 1
    print("%d samples%s" % (done, "" if p.poll() is not None else "; waiting for the program to end"))
    p.wait()
    print("== on top")
    for f, c in top.most_common(a.top):
        print("%4d  %s" % (c, f))
    print("== anywhere in the stack")
    for f, c in anywhere.most_common(a.top):
        print("%4d  %s" % (c, f))
    return 0


if __name__ == "__main__":
    sys.exit(main())
