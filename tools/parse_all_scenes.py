"""Load every scene under scenes/ with `-parseonly` and record which load and what each says: a baseline to
hold a parser change to (no scene that loaded stops loading, and what changed in the messages).

    D:/python314/python.exe -u tools/parse_all_scenes.py --out scraps/_parse_before.json [--exe ftrace.exe]
    D:/python314/python.exe -u tools/parse_all_scenes.py --out scraps/_parse_after.json --against scraps/_parse_before.json

With --against, prints every scene whose outcome (loaded or not) or whose warnings and errors differ, and exits
1 if a scene that loaded no longer does. The scenes load six at a time; one that fails is loaded again alone, so
the machine's memory at the time (the heaviest take gigabytes) does not decide whether it loads -- and one that
loads alone after failing beside the others is its own category, listed with the first error its parallel load
said (in the JSON, its `parallel_fail`), since that is also how a race between loads (a cache file two loads
write) shows. Such a scene counts as loading; --against lists the ones that joined or left the category.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAID_RE = re.compile(r"warning|error|refus|unknown key|needs|takes a number", re.I)


def parse(exe, path):
    """`exe` loading `path` with -parseonly: {"ok": loaded, "said": its warnings and errors, sorted}, and "first":
    the first of them in the order said (or how it ended, if it said none), which a failed load is reported by."""
    try:
        r = subprocess.run([exe, path, "-parseonly"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=ROOT, timeout=600)
    except subprocess.TimeoutExpired:
        return {"ok": False, "said": ["(did not load within 600 s)"], "first": "(did not load within 600 s)"}
    text = r.stdout + r.stderr
    lines = [ln.strip() for ln in text.splitlines() if SAID_RE.search(ln)]
    first = lines[0] if lines else "(exit %d, no warning or error said)" % r.returncode
    return {"ok": r.returncode == 0 and "[parseonly] ok" in text, "said": sorted(set(lines)), "first": first}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--against", default="")
    a = ap.parse_args()
    scenes = sorted(glob.glob(os.path.join(ROOT, "scenes", "*.ftsl")))
    exe = os.path.abspath(a.exe)
    keys = [os.path.relpath(s, ROOT).replace(chr(92), "/") for s in scenes]
    with ThreadPoolExecutor(max_workers=6) as pool:
        res = dict(zip(keys, pool.map(lambda s: parse(exe, s), scenes)))
    # Six loads at once can run the machine out of memory on the heaviest scenes (gallery_rain's variants take
    # gigabytes each, beside whatever else is running), which reads as a scene that does not load -- in either run
    # of a comparison. So each scene that failed is loaded again alone, and that result stands; one that loads then
    # keeps what its parallel load said first, as `parallel_fail`.
    for k, s in zip(keys, scenes):
        if not res[k]["ok"]:
            first = res[k]["first"]
            res[k] = parse(exe, s)
            if res[k]["ok"]:
                res[k]["parallel_fail"] = first
    for v in res.values():
        del v["first"]
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    flaky = sorted(k for k, v in res.items() if "parallel_fail" in v)
    print("%d scenes, %d load" % (len(res), sum(v["ok"] for v in res.values())))
    print("%d scene(s) failed beside the others and loaded alone (memory, or a race between loads)%s"
          % (len(flaky), ":" if flaky else ""))
    for k in flaky:
        print("   %s: %s" % (k, res[k]["parallel_fail"][:200]))
    if not a.against:
        return 0
    old = json.load(open(a.against, encoding="utf-8"))
    broke = 0
    for k in sorted(res):
        o, n = old.get(k), res[k]
        if o is None or (o["ok"], o["said"]) == (n["ok"], n["said"]):
            continue
        if o["ok"] and not n["ok"]:
            broke += 1
        print("%s: %s -> %s" % (k, "loads" if o["ok"] else "fails", "loads" if n["ok"] else "FAILS"))
        for ln in sorted(set(o["said"]) - set(n["said"])):
            print("   - " + ln[:200])
        for ln in sorted(set(n["said"]) - set(o["said"])):
            print("   + " + ln[:200])
    # The scenes that failed only beside the others, against the baseline's: a new one is worth a look (a race a
    # change brought in shows so), though memory at the time can put one there too.
    was = {k for k, v in old.items() if "parallel_fail" in v}
    for k in sorted(set(flaky) - was):
        print("%s: now fails beside the others, loads alone: %s" % (k, res[k]["parallel_fail"][:200]))
    for k in sorted((was & set(res)) - set(flaky)):
        print("%s: no longer fails beside the others" % k)
    print("%d scene(s) that loaded no longer load" % broke)
    return 1 if broke else 0


if __name__ == "__main__":
    sys.exit(main())
