"""The last build's time and its longest steps, from Ninja's log: the line build.bat prints after a build.

    python tools/build_times.py [BUILD_DIR] [--top N] [--prefix TEXT] [--after BYTES]

Ninja appends a line to BUILD_DIR/.ninja_log as each step ends, its start and end in milliseconds from the
start of that run, so the last run is the log's tail whose ends do not go back. The steps overlap (Ninja runs
them all at once), so the run's time is the span from its first start to its last end, not their sum; the
longest step bounds it from below, which is what a split of that unit would buy. --after takes the log's size
before the build (build.bat's), so that a build that did nothing, which appends nothing, prints nothing rather
than the build before it; where Ninja has rewritten the log shorter since (it compacts it now and then), the
whole log's last run counts. Prints nothing (and exits 0) where there is no log or the run did nothing.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def last_run(path, after=0):
    """[(start ms, end ms, output)] of the log's last run, in the order they ended: of what follows byte `after`."""
    with open(path, "rb") as f:
        f.seek(after if after <= os.path.getsize(path) else 0)
        text = f.read().decode("utf-8", errors="replace")
    rows = []
    for line in text.splitlines():
        p = line.split("\t")
        if len(p) >= 4 and p[0].isdigit() and p[1].isdigit():   # not the "# ninja log" header
            rows.append((int(p[0]), int(p[1]), p[3]))
    run = []
    for r in reversed(rows):
        if run and r[1] > run[-1][1]:
            break
        run.append(r)
    run.reverse()
    return run


def mmss(ms):
    s = int(round(ms / 1000.0))
    return "%d:%02d" % (s // 60, s % 60)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("build_dir", nargs="?", default=os.path.join(ROOT, "build_cuda3"))
    ap.add_argument("--top", type=int, default=3, help="how many of the longest steps to name")
    ap.add_argument("--prefix", default="", help="text to print before the line (build.bat's \"[build] built in \")")
    ap.add_argument("--after", type=int, default=0, help="the log's size in bytes before the build")
    a = ap.parse_args()
    log = os.path.join(a.build_dir, ".ninja_log")
    if not os.path.exists(log):
        return 0
    run = last_run(log, a.after)
    if not run:
        return 0
    span = max(e for _, e, _ in run) - min(s for s, _, _ in run)
    # Ninja logs a custom command's output twice, by its path relative to the build directory and by its absolute
    # one: one step, the same times and the same file name.
    steps = sorted({(s, e, os.path.basename(out)) for s, e, out in run}, key=lambda st: (st[0] - st[1], st[2]))
    longest = steps[:a.top]
    names = ", ".join("%s %s" % (name, mmss(e - s)) for s, e, name in longest)
    print("%s%s for %d step%s; the longest: %s" % (a.prefix, mmss(span), len(steps), "" if len(steps) == 1 else "s",
                                                   names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
