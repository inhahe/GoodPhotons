"""Regression check (EXIT-WAIT): an ftrace render ends without waiting out its -stop watcher's sleep.

    python tools/check_exit_wait.py [--exe ftrace.exe] [--runs 8]

Every render publishes itself for `ftrace -stop` and starts a thread that looks for a stop request a few times a
second; at its end it joins that thread. A watcher that sleeps between its looks makes the join wait out the rest of
the sleep -- up to a quarter second on every process, which whole runs' wall times showed in steps (known-issues
EXIT-WAIT). Under FTRACE_EXIT_DEBUG=1 the process says how long the watcher took to end. The check renders a tiny
image of scenes/cornell.ftsl on the CPU `--runs` times and requires every end under 50 ms: a sleeping watcher's is
spread evenly over its 250 ms interval, so eight runs all under 50 ms would be chance at 0.2^8.

Exits 1 on any failure.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NL = chr(10)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--runs", type=int, default=8)
    a = ap.parse_args()
    out = os.path.join(ROOT, "png", "check_exit_wait")
    os.makedirs(out, exist_ok=True)
    ends = []
    for i in range(a.runs):
        r = subprocess.run([a.exe, "-in", os.path.join(ROOT, "scenes", "cornell.ftsl"), "-device", "cpu", "-spp", "1",
                            "-r", "32", "32", "-no-meter", "-o", os.path.join(out, "exit.png")],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                           env=dict(os.environ, FTRACE_EXIT_DEBUG="1"))
        m = re.search(r"\[exit\] the -stop watcher ended in ([\d.]+) ms", r.stdout + r.stderr)
        if r.returncode != 0 or not m:
            print("run %d: exit %d, %s%s%s" % (i + 1, r.returncode, "no [exit] line" if not m else "", NL,
                                               (r.stdout + r.stderr)[-600:]))
            print("FAIL")
            return 1
        ends.append(float(m.group(1)))
    ok = max(ends) < 50.0
    print("the -stop watcher ended in %s ms (the most %.1f, under 50: %s)"
          % (", ".join("%.1f" % e for e in ends), max(ends), "yes" if ok else "NO"))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
