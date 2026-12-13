"""Load every scene under scenes/ with `-parseonly` and record which load and what each says: a baseline to
hold a parser change to (no scene that loaded stops loading, and what changed in the messages).

    D:/python314/python.exe -u tools/parse_all_scenes.py --out scraps/_parse_before.json [--exe ftrace.exe]
    D:/python314/python.exe -u tools/parse_all_scenes.py --out scraps/_parse_after.json --against scraps/_parse_before.json

With --against, prints every scene whose outcome (loaded or not) or whose warnings and errors differ, and exits
1 if a scene that loaded no longer does. The scenes load six at a time; one that fails is loaded again alone, so
the machine's memory at the time (the heaviest take gigabytes) does not decide whether it loads.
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


def parse(exe, path):
    try:
        r = subprocess.run([exe, path, "-parseonly"], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=ROOT, timeout=600)
    except subprocess.TimeoutExpired:
        return {"ok": False, "said": ["(did not load within 600 s)"]}
    text = r.stdout + r.stderr
    said = sorted(set(ln.strip() for ln in text.splitlines()
                      if re.search(r"warning|error|refus|unknown key|needs|takes a number", ln, re.I)))
    return {"ok": r.returncode == 0 and "[parseonly] ok" in text, "said": said}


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
    # of a comparison. So each scene that failed is loaded again alone, and that result stands.
    for k, s in zip(keys, scenes):
        if not res[k]["ok"]:
            res[k] = parse(exe, s)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1)
    print("%d scenes, %d load" % (len(res), sum(v["ok"] for v in res.values())))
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
    print("%d scene(s) that loaded no longer load" % broke)
    return 1 if broke else 0


if __name__ == "__main__":
    sys.exit(main())
