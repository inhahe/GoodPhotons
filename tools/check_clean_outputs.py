"""Regression check: tools/clean_outputs.py deletes what its rules name and nothing else.

    D:/python314/python.exe -u tools/check_clean_outputs.py

Builds a throwaway repository with one file per rule and per exception -- stale and fresh
checkpoints, an unassembled sequence's checkpoints, frame sets with a complete video, a
subsampled gif, a video older than its frames, a video named for another set, photon maps
older, current and newer than the loader, scraps/ data and sources, citations direct, by bare
name, through a cited script, an OBJ's material library, a directory, a glob and braces, from an
ignored note and from a virtual environment, a junction, a copy with an old modification time,
and a live render's directory -- runs the cleaner's finder over it, and compares the result
with the list it should give; then deletes through its main() and looks at what is left. Then the
citation cache (cache_cases): a source edited between runs is read again, a cache of another
code's is ignored, a malformed one is survived, a source rewritten at the size and time of the
run that read it, within its settling time, is not trusted, a second run reads no settled source
again, and a source that cannot be read stops --delete. Exits 1 on any difference.
"""
import json
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import clean_outputs as co  # noqa: E402

DAY = 86400.0


def set_created(path, when):
    """Back-date a file's creation time (Windows; elsewhere the cleaner reads no birth time)."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                              wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    k.SetFileTime.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.FILETIME), wintypes.LPVOID,
                              wintypes.LPVOID)
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k.CreateFileW(path, 0x100, 7, None, 3, 0x02000000, None)   # write attributes, existing
    if h is None or h == wintypes.HANDLE(-1).value:
        raise OSError(ctypes.get_last_error(), "cannot open to set its creation time", path)
    ft = int(when * 10 ** 7) + 116444736000000000
    ok = k.SetFileTime(h, ctypes.byref(wintypes.FILETIME(ft & 0xFFFFFFFF, ft >> 32)), None, None)
    k.CloseHandle(h)
    if not ok:
        raise OSError(ctypes.get_last_error(), "SetFileTime failed", path)


def build(t, procs):
    """Lay out the test tree under `t`; return (files a rule must take, files that must stay). The processes it
    starts to stand for live renders go in `procs`, for the caller to end."""
    gone, kept = set(), set()

    def put(rel, data=b"x", age_days=0.0, created_now=False):
        p = os.path.join(t, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        when = time.time() - age_days * DAY
        os.utime(p, (when, when))
        if not created_now:
            set_created(p, when)
        return p

    def gif(rel, n, age_days=0.0, created_now=False):
        from PIL import Image
        p = os.path.join(t, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        frames = [Image.new("RGB", (4, 4), (k * 20, 0, 0)) for k in range(n)]
        frames[0].save(p, save_all=True, append_images=frames[1:], duration=40, loop=0)
        when = time.time() - age_days * DAY
        os.utime(p, (when, when))
        if not created_now:
            set_created(p, when)

    def frames(d, stem, n, age_days=0.5, sib=(".png.ftbuf", ".pfm")):
        names = []
        for k in range(n):
            names.append("%s/%s%03d.png" % (d, stem, k))
            put(names[-1], age_days=age_days)
            for s in sib:
                names.append("%s/%s%03d%s" % (d, stem, k, s))
                put(names[-1], age_days=age_days)
        return names

    os.makedirs(os.path.join(t, "src"))
    with open(os.path.join(co.ROOT, "src", "photonmap_io.h"), "rb") as f:
        hdr = f.read()
    with open(os.path.join(t, "src", "photonmap_io.h"), "wb") as f:
        f.write(hdr)

    # ftbuf / pfm: by age -- the later of written and created
    put("png/a/old.png.ftbuf", age_days=10); gone.add("png/a/old.png.ftbuf")
    put("png/a/new.png.ftbuf", age_days=1); kept.add("png/a/new.png.ftbuf")
    put("png/a/copied.png.ftbuf", age_days=10, created_now=True)     # copied in today: new where
    (kept if os.name == "nt" else gone).add("png/a/copied.png.ftbuf")  # a birth time is kept
    put("png/a/old.pfm", age_days=10); gone.add("png/a/old.pfm")            # beside old.png
    put("png/a/old.tone.txt", age_days=10); gone.add("png/a/old.tone.txt")  # ... and its tone note
    put("png/a/new.pfm", age_days=1); kept.add("png/a/new.pfm")
    put("png/a/new.tone.txt", age_days=1); kept.add("png/a/new.tone.txt")
    # ... but a note goes only with its PFM: a cited PFM keeps its uncited note
    put("png/c/ref.pfm", age_days=10); kept.add("png/c/ref.pfm")
    put("png/c/ref.png", age_days=10); kept.add("png/c/ref.png")
    put("png/c/ref.tone.txt", age_days=10); kept.add("png/c/ref.tone.txt")
    put("png/a/old.png", age_days=10); kept.add("png/a/old.png")            # a still: no rule
    put("png/a/studio_env.pfm", age_days=10); kept.add("png/a/studio_env.pfm")   # an input
    # a sky sidecar (0.476.0-0.476.1) is a dead format: it goes at any age, beside a checkpoint that stays or
    # none, a sequence's frame's too -- unless something cites it
    put("png/a/old.png.ftbuf.sky", age_days=30); gone.add("png/a/old.png.ftbuf.sky")
    put("png/a/new.png.ftbuf.sky", age_days=0.1); gone.add("png/a/new.png.ftbuf.sky")
    put("png/a/orphan.png.ftbuf.sky", age_days=1); gone.add("png/a/orphan.png.ftbuf.sky")
    put("gallery/a/shot.jpg.ftbuf.sky", age_days=1); gone.add("gallery/a/shot.jpg.ftbuf.sky")
    put("png/seq/seq004.png.ftbuf.sky", age_days=0.5); gone.add("png/seq/seq004.png.ftbuf.sky")
    put("png/c/cited.png.ftbuf.sky", age_days=30); kept.add("png/c/cited.png.ftbuf.sky")
    # the guides and AOVs beside an image go, when old, once its PFM is not kept: -denoise-shot reads them with
    # it, and nothing with a checkpoint (0.477.0)
    for stem, ext, ck_age, pfm_age, aov_age, go in (
            ("x", ".png", 1, None, 10, True),       # its checkpoint stays, which reads no guides
            ("y", ".png", 10, None, 10, True),      # its checkpoint goes
            ("z", ".png", None, 1, 10, False),      # its PFM stays
            ("u", ".png", 1, 10, 10, True),         # its PFM goes, its checkpoint stays
            ("v", ".png", 10, 10, 10, True),        # both go
            ("w", ".png", None, None, 1, False),    # young itself
            ("j", ".jpg", None, 1, 10, False),      # a .jpg's PFM stays
            ("k", ".jpg", 1, None, 10, True)):      # a .jpg's checkpoint stays, which reads no guides
        put("png/g/%s%s" % (stem, ext), age_days=10); kept.add("png/g/%s%s" % (stem, ext))
        for sfx, age in ((ext + ".ftbuf", ck_age), (".pfm", pfm_age)):
            if age is not None:
                put("png/g/%s%s" % (stem, sfx), age_days=age)
                (gone if age > 7 else kept).add("png/g/%s%s" % (stem, sfx))
        for sfx in (".albedo.pfm", ".normal.pfm", ".depth.pfm", ".motionfwd.pfm", ".guides-noisy.txt"):
            put("png/g/%s%s" % (stem, sfx), age_days=aov_age)
            (gone if go else kept).add("png/g/%s%s" % (stem, sfx))
    put("png/g/alone.albedo.pfm", age_days=10); kept.add("png/g/alone.albedo.pfm")   # beside no image: an input
    for f in ("png/g/lone.pfm", "png/g/lone.albedo.pfm"):    # beside a PFM alone (an input), which stays: so do they
        put(f, age_days=10); kept.add(f)
    # an unassembled sequence keeps its checkpoints (loom resumes and re-develops by them) and
    # its HDR frames (graded from them)
    kept.update(frames("png/seq", "seq", 9, age_days=10))

    # frames: a video beside no other set, holding exactly as many, takes the set at any age
    gone.update(frames("png/fly", "fly", 10, sib=(".png.ftbuf", ".png.ftbuf.sky", ".pfm", ".tone.txt",
                                                    ".albedo.pfm", ".normal.pfm")))
    fly_cited = {"png/fly/fly003.pfm", "png/fly/fly003.tone.txt"}   # a cited frame's PFM keeps its note
    gone.difference_update(fly_cited); kept.update(fly_cited)
    for k in range(10):
        put("png/fly/fly%03d.ftsl" % k, age_days=0.5); kept.add("png/fly/fly%03d.ftsl" % k)
    put("png/fly/fly_cam.png", age_days=0.5); kept.add("png/fly/fly_cam.png")
    gif("png/fly/flyby30.gif", 10); kept.add("png/fly/flyby30.gif")
    # ... but not a video of another length there
    kept.update(frames("png/one", "shot", 9))
    gif("png/one/clip.gif", 20); kept.add("png/one/clip.gif")
    # ... nor a gif holding a third of the set, though named for it
    kept.update(frames("png/thin", "thin", 9))
    gif("png/thin/thin.gif", 3); kept.add("png/thin/thin.gif")
    # ... nor a video older than a frame (the set was re-rendered after it)
    kept.update(frames("png/redo", "redo", 9, age_days=0.0))
    gif("png/redo/redo.gif", 9, age_days=1); kept.add("png/redo/redo.gif")
    # beside other sets, only the video named for a set takes it -- not one sharing a prefix
    gone.update(frames("png/rain", "rain_fly", 9))
    kept.update(frames("png/rain", "rain_axicon_fly", 9))
    gif("png/rain/rain_fly.gif", 9); kept.add("png/rain/rain_fly.gif")
    gif("png/rain/rain.gif", 20); kept.add("png/rain/rain.gif")
    # an old video copied back in after the frames were re-rendered is as old as its content
    kept.update(frames("png/copyv", "cv", 9, age_days=0.0))
    gif("png/copyv/cv.gif", 9, age_days=1, created_now=True); kept.add("png/copyv/cv.gif")

    # pmap: only a format older than the oldest the loader reads
    put("gallery/old.ftpmap", b"FTPMP01\n" + b"\0" * 64, age_days=0.5); gone.add("gallery/old.ftpmap")
    put("gallery/cur.ftpmap", b"FTPMP09\n" + b"\0" * 64, age_days=30); kept.add("gallery/cur.ftpmap")
    put("gallery/future.ftpmap", b"FTPMP99\n" + b"\0" * 64, age_days=30); kept.add("gallery/future.ftpmap")

    # scraps: old data goes, sources stay
    put("scraps/arr.npy", age_days=10); gone.add("scraps/arr.npy")
    put("scraps/new.npy", age_days=1); kept.add("scraps/new.npy")
    put("scraps/try.py", age_days=10); kept.add("scraps/try.py")
    put("scraps/dump.txt", b"y" * (co.SCRAPS_DATA_SIZE + 1), age_days=10); gone.add("scraps/dump.txt")
    put("scraps/strands.ftsl", b"y" * (co.SCRAPS_DATA_SIZE + 1), age_days=10)   # a big scene
    kept.add("scraps/strands.ftsl")
    put("scraps/sub/a.log", age_days=10); gone.add("scraps/sub/a.log")
    put("scraps/.settle_cache/iso_1_ab.obj", age_days=60); kept.add("scraps/.settle_cache/iso_1_ab.obj")

    # citations, and what they protect
    put("scraps/cited.npy", age_days=10); kept.add("scraps/cited.npy")
    put("scraps/repro.py", b"load('scraps/repro_mesh.obj'); open(\"near.vdb\")", age_days=10)
    kept.add("scraps/repro.py")
    put("scraps/repro_mesh.obj", age_days=10); kept.add("scraps/repro_mesh.obj")  # via repro.py
    put("scraps/near.vdb", age_days=10); kept.add("scraps/near.vdb")              # relative name
    put("scraps/bare.vdb", age_days=10); kept.add("scraps/bare.vdb")              # bare, joined on
    put("scraps/model.obj", b"mtllib model.mtl\nv 0 0 0\n", age_days=10); kept.add("scraps/model.obj")
    put("scraps/model.mtl", b"newmtl a\nmap_Kd -s 1 1 1 tex.png\n", age_days=10)
    kept.add("scraps/model.mtl")
    put("scraps/tex.png", age_days=10); kept.add("scraps/tex.png")                # via the .mtl
    put("png/cited_frames/c000.pfm", age_days=10); kept.add("png/cited_frames/c000.pfm")
    put("scraps/rig/run.ftsl", b'env "env.exr"', age_days=10); kept.add("scraps/rig/run.ftsl")
    put("scraps/rig/env.exr", age_days=10); kept.add("scraps/rig/env.exr")        # dir -> scene
    put("scraps/rig/other.npy", age_days=10); gone.add("scraps/rig/other.npy")    # not loaded
    put("scraps/rig/dump.txt", b"y" * (co.SCRAPS_DATA_SIZE + 1), age_days=10)    # a dump, not a
    gone.add("scraps/rig/dump.txt")                                                # source of it
    put("scraps/rig/sub/deep.ftsl", b'env "deep.exr"', age_days=10); kept.add("scraps/rig/sub/deep.ftsl")
    put("scraps/rig/sub/deep.exr", age_days=10); gone.add("scraps/rig/sub/deep.exr")  # not the rig's
    put("scraps/g/grey_a.ftsl", b'env "grey_a.exr"', age_days=10); kept.add("scraps/g/grey_a.ftsl")
    put("scraps/g/grey_a.exr", age_days=10); kept.add("scraps/g/grey_a.exr")      # glob -> scene
    for k in (1, 2, 3):
        put("png/b/groom%d_x.pfm" % k, age_days=10)
        put("png/b/groom%d_x.png" % k, age_days=10); kept.add("png/b/groom%d_x.png" % k)
    kept.update({"png/b/groom1_x.pfm", "png/b/groom2_x.pfm"}); gone.add("png/b/groom3_x.pfm")
    put("scraps/rig2/a.npy", age_days=10); kept.add("scraps/rig2/a.npy")          # rig2/*
    put("scraps/rig2/sub/b.npy", age_days=10); gone.add("scraps/rig2/sub/b.npy")  # * stops at /
    put("scraps/esc/cloud.vdb", age_days=10); kept.add("scraps/esc/cloud.vdb")    # escaped \\
    put("scraps/esc2/x.npy", age_days=10); kept.add("scraps/esc2/x.npy")          # ... unquoted
    put("scraps/casecited.npy", age_days=10)                                       # cited as
    (kept if os.name == "nt" else gone).add("scraps/casecited.npy")                # CaseCited
    put("scraps/big_cited.npy", age_days=10); kept.add("scraps/big_cited.npy")
    put("scraps/ign_cited.npy", age_days=10); kept.add("scraps/ign_cited.npy")
    put("scraps/venv_cited.npy", age_days=10); gone.add("scraps/venv_cited.npy")

    put("png/tracked.pfm", age_days=10); kept.add("png/tracked.pfm")       # a sidecar, of
    put("png/tracked.png", age_days=10); kept.add("png/tracked.png")       # this image
    put("png/tracked.tone.txt", age_days=10); kept.add("png/tracked.tone.txt")   # its note, untracked
    put("notes.md", b"Repro: scraps/repro.py, data scraps/cited.npy, and `png/cited_frames/c000.pfm`."
                    b" References: png/c/ref.pfm and png/fly/fly003.pfm. An old sky: png/c/cited.png.ftbuf.sky."
                    b" Rig: `scraps/rig/`. Greys: scraps/g/grey_*.ftsl. Grooms: png/b/groom{1,2}_*.pfm."
                    b" Model: scraps/model.obj. Rig 2: scraps/rig2/* -- and scraps/CaseCited.npy."
                    b" A repr: scraps\\\\esc2\\\\x.npy is the input.")
    put("tests/test_x.py", b'SCRAPS = "../scraps"\npath = os.path.join(SCRAPS, "bare.vdb")\n'
                           b'cloud = "scraps\\\\esc\\\\cloud.vdb"\n')
    # a source past the dump-size cap still counts (known-issues.md is megabytes)
    put("big.md", b"x " * (co.SCAN_CAP // 2 + 1) + b"see scraps/big_cited.npy")
    put("scenes/untracked.ftsl", b'mesh "../scraps/scene_mesh.glb"')       # untracked source
    put("scraps/scene_mesh.glb", age_days=10); kept.add("scraps/scene_mesh.glb")
    put("local/plan.txt", b"re-check scraps/ign_cited.npy")                 # an ignored note
    put("proj/.venv/lib/mod.py", b"scraps/venv_cited.npy")                  # an environment
    put("png/live/old.png.ftbuf", age_days=10); kept.add("png/live/old.png.ftbuf")

    if os.name == "nt":                             # a junction out of an output root
        import _winapi
        put("outside/old.png.ftbuf", age_days=10)
        _winapi.CreateJunction(os.path.join(t, "outside"), os.path.join(t, "png", "link"))
        kept.add("png/link/old.png.ftbuf")

    with open(os.path.join(t, ".gitignore"), "w", encoding="utf-8", newline="") as f:
        f.write("/scraps/\npng/\n!png/tracked.pfm\ngallery/\nlocal/\n.venv/\noutside/\n")
    git = ["git", "-C", t, "-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.autocrlf=false"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "notes.md", "big.md", "tests/test_x.py", ".gitignore",
                          "src/photonmap_io.h"], check=True)
    subprocess.run(git + ["add", "-f", "png/tracked.pfm"], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "t"], check=True)

    chan = os.path.join(t, "_channel")              # live renders' .run files (stopChannelDescribe)
    os.makedirs(chan)

    def run_file(pid, text):
        with open(os.path.join(chan, "%d.run" % pid), "w", encoding="utf-8") as f:
            f.write(text)

    def sleeper():
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        procs.append(p)
        return p

    # This process as a render writing png/live/: its `out` line, absolute, names it; the description's arrow,
    # which names png/decoy, is not read when there is an `out` line.
    run_file(os.getpid(), "x.ftsl -> png/decoy/out.png\nstart %d\nout %s\n"
             % (co.pid_start_ticks(os.getpid()), os.path.join(t, "png", "live", "out.png")))
    put("png/decoy/old.png.ftbuf", age_days=10); gone.add("png/decoy/old.png.ftbuf")
    # A render that names no output (`out -`): nothing kept for it, whatever its description says.
    quiet = sleeper()
    run_file(quiet.pid, "y.ftsl -> png/quiet/out.png\nstart %d\nout -\n" % co.pid_start_ticks(quiet.pid))
    put("png/quiet/old.png.ftbuf", age_days=10); gone.add("png/quiet/old.png.ftbuf")
    # An older build's .run, without the `out` line: its description's output is taken (from the root).
    older = sleeper()
    run_file(older.pid, "z.ftsl -> png/older/out.png\nstart %d\n" % co.pid_start_ticks(older.pid))
    put("png/older/old.png.ftbuf", age_days=10); kept.add("png/older/old.png.ftbuf")
    with open(os.path.join(chan, "999999.run"), "w", encoding="utf-8") as f:   # long gone
        f.write("x.ftsl -> png/a/out.png\n")
    # A dead render's .run whose pid a live process has since inherited: its start time is not
    # the one recorded, so png/a is not protected by it.
    with open(os.path.join(chan, "%d.run" % os.getppid()), "w", encoding="utf-8") as f:
        f.write("x.ftsl -> png/a/out.png\nstart 1\n")
    return gone, kept, chan


def restat_case(t):
    """A file a rule takes, then the same file rewritten after the walk listed it (as one still being written can
    be, its listing lagging): taken the first time, left the second. A list of problems."""
    p = os.path.join(t, "scraps", "growing.npy")
    with open(p, "wb") as fh:
        fh.write(b"x")
    old = time.time() - 10 * DAY
    os.utime(p, (old, old))
    set_created(p, old)

    def doomed():
        return "scraps/growing.npy" in {co.rel(full) for _, full, _ in co.find({"scraps"}, 7.0)}

    problems = []
    if not doomed():
        problems.append("restat: scraps/growing.npy, a week old and cited by nothing, was not taken")
    real = co.Tree

    class Late(real):
        def __init__(self):
            super().__init__()
            with open(p, "ab") as fh:
                fh.write(b"more")

    co.Tree = Late
    try:
        if doomed():
            problems.append("restat: would delete scraps/growing.npy, which changed after the walk listed it")
    finally:
        co.Tree = real
    return problems


def cache_cases(t):
    """The citation cache's cases, on the tree `t` main() has cleaned (co.ROOT pointing at it): a list of
    problems. A note cites one of two week-old scraps files of the same name length; each case rewrites it to cite
    the other, or spoils the cache, and asks which of the two the finder would delete."""
    problems = []
    note = os.path.join(t, "cachenote.md")
    for f in ("scraps/cache_a.npy", "scraps/cache_b.npy"):
        p = os.path.join(t, f)
        with open(p, "wb") as fh:
            fh.write(b"x")
        old = time.time() - 10 * DAY
        os.utime(p, (old, old))
        set_created(p, old)

    def cite(which, mtime=None):
        with open(note, "w", encoding="utf-8", newline="") as fh:
            fh.write("data: scraps/cache_%s.npy" % which)
        if mtime is not None:
            os.utime(note, ns=(mtime, mtime))

    def doomed():
        return {co.rel(full) for _, full, _ in co.find({"scraps"}, 7.0)} & {"scraps/cache_a.npy", "scraps/cache_b.npy"}

    def expect(case, which):
        other = "b" if which == "a" else "a"
        got = doomed()
        if got != {"scraps/cache_%s.npy" % other}:
            problems.append("cache, %s: would delete %s, where only scraps/cache_%s.npy should go"
                            % (case, sorted(got) or "nothing", other))

    # Every source in the tree settled (a minute old: past the settling time, so cached), then two runs: the second
    # must read none of them again, and find what the first found.
    settled = time.time_ns() - 60 * 10**9
    for d, subs, files in os.walk(t):
        subs[:] = [x for x in subs if x not in (".git", "png", "scraps", "gallery", "_channel")]
        for f in files:
            os.utime(os.path.join(d, f), ns=(settled, settled))
    cite("a", settled)
    expect("first read", "a")
    first = {co.rel(full) for _, full, _ in co.find(set(co.RULES), 7.0)}
    reads = []
    real = co.cite_strings
    co.cite_strings = lambda path, text: reads.append(path) or real(path, text)
    try:
        second = {co.rel(full) for _, full, _ in co.find(set(co.RULES), 7.0)}
    finally:
        co.cite_strings = real
    if reads:
        problems.append("cache: a second run read %d settled source(s) again, e.g. %s" % (len(reads), co.rel(reads[0])))
    if second != first:
        problems.append("cache: a second run found %s, where the first found %s" % (sorted(second ^ first)[:4], "the rest"))
    expect("from the cache", "a")
    cite("b", settled + 10**9)                # an edit: the same size, a new time
    expect("an edited source", "b")
    path, _ = co.load_cite_cache()
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    entry = data["files"].get("cachenote.md")
    if not entry:
        problems.append("cache: holds no entry for a settled source")
    else:
        # The note's entry made to name cache_a again, under another code's hash: it must not be believed.
        entry[1]["cite"] = ["scraps/cache_a.npy"]
        data["code"] = "another script's"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)
        expect("another code's cache", "b")
    sig = co.source_sig(note, None)
    inner = [{"cite": 5}, {"cite": "scraps/cache_a.npy"}, {"cite": [5]}, {"other": []}]
    for bad in ["[]", '{"code": "x"}', "not json", json.dumps({"code": co.CODE_HASH, "files": {"cachenote.md": 5}})] + \
               [json.dumps({"code": co.CODE_HASH, "files": {"cachenote.md": [sig, v]}}) for v in inner]:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(bad)
        expect("a malformed cache (%s)" % bad[:60], "b")
    # Rewritten within the settling time (its time ahead of the run's, whatever the machine's load), then again at the
    # same size and time: the first read is not kept, and the second is read afresh.
    soon = time.time_ns() + 60 * 10**9
    cite("a", soon)
    expect("a fresh source", "a")
    cite("b", soon)
    expect("a fresh source rewritten in the same tick", "b")
    # UTF-16 sources, as Windows PowerShell 5.1 writes them -- with a byte-order mark, and without -- cite as UTF-8 do.
    for which, data in (("e", "\ufeffdata: scraps/cache_e.npy".encode("utf-16-le")),
                        ("f", "data: scraps/cache_f.npy".encode("utf-16-le"))):
        p = os.path.join(t, "scraps", "cache_%s.npy" % which)
        with open(p, "wb") as fh:
            fh.write(b"x")
        old = time.time() - 10 * DAY
        os.utime(p, (old, old))
        set_created(p, old)
        with open(os.path.join(t, "u16note_%s.txt" % which), "wb") as fh:
            fh.write(data)
    got = {co.rel(full) for _, full, _ in co.find({"scraps"}, 7.0)} & {"scraps/cache_e.npy", "scraps/cache_f.npy"}
    if got:
        problems.append("a UTF-16 source's citation: would delete %s" % sorted(got))
    # A file renamed onto a cached path, with the size and time of the one before it: its own text, not the cache's.
    for f in ("scraps/cache_c.npy", "scraps/cache_d.npy"):
        p = os.path.join(t, f)
        with open(p, "wb") as fh:
            fh.write(b"x")
        old = time.time() - 10 * DAY
        os.utime(p, (old, old))
        set_created(p, old)
    x1, x2 = os.path.join(t, "renote1.md"), os.path.join(t, "renote2.md")
    for p, which in ((x1, "c"), (x2, "d")):
        with open(p, "w", encoding="utf-8", newline="") as fh:
            fh.write("data: scraps/cache_%s.npy" % which)
        os.utime(p, ns=(settled, settled))
    co.find({"scraps"}, 7.0)                  # both cached
    os.remove(x2)
    os.rename(x1, x2)                         # renote2.md now holds renote1's text, at renote2's size and time
    got = {co.rel(full) for _, full, _ in co.find({"scraps"}, 7.0)} & {"scraps/cache_c.npy", "scraps/cache_d.npy"}
    if got != {"scraps/cache_d.npy"}:
        problems.append("cache, a file renamed onto a cached path: would delete %s, where only scraps/cache_d.npy "
                        "should go" % (sorted(got) or "nothing"))
    os.remove(x2)
    if os.name == "nt":
        # A source held open exclusively cannot be read: what it cites is unknown, so --delete deletes nothing.
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateFileW.restype = wintypes.HANDLE
        k.CreateFileW.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
        cite("a", settled - 10**9)
        h = k.CreateFileW(note, 0x80000000, 0, None, 3, 0, None)   # GENERIC_READ, no sharing, OPEN_EXISTING
        try:
            sys.argv = ["clean_outputs.py", "--delete"]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = co.main()
            if rc == 0:
                problems.append("cache: --delete ran with a source it could not read")
            if not all(os.path.exists(os.path.join(t, f)) for f in ("scraps/cache_a.npy", "scraps/cache_b.npy")):
                problems.append("cache: --delete deleted with a source it could not read")
        finally:
            k.CloseHandle(h)
    return problems


def main():
    if os.name != "nt" and hasattr(os.stat(__file__), "st_birthtime"):
        # macOS and the BSDs keep a birth time this check cannot back-date, so every file it
        # builds would read as new and no rule could be tested.
        print("SKIPPED: this platform's birth times cannot be back-dated")
        return 0
    real_root, real_chan, real_argv = co.ROOT, co.stop_channel_dir, sys.argv
    problems, procs = [], []
    with tempfile.TemporaryDirectory(prefix="clean_outputs_") as t:
        try:
            gone, kept, chan = build(t, procs)
            co.ROOT = t
            co.stop_channel_dir = lambda: chan
            found = {co.rel(full) for _, full, _ in co.find(set(co.RULES), 7.0)}
            problems += ["kept %s, which a rule names" % f for f in sorted(gone - found)]
            problems += ["would delete %s, which must stay" % f for f in sorted(found & kept)]
            problems += ["would delete %s, which the check did not expect" % f
                         for f in sorted(found - gone - kept)]
            # Then delete for real, through main(), and look at what is left on disk.
            sys.argv = ["clean_outputs.py", "--delete"]
            with contextlib.redirect_stdout(io.StringIO()):
                rc = co.main()
            if rc != 0:
                problems.append("--delete exited %d" % rc)
            problems += ["--delete left %s" % f for f in sorted(found)
                         if os.path.exists(os.path.join(t, f))]
            problems += ["--delete removed %s" % f for f in sorted(kept)
                         if not os.path.exists(os.path.join(t, f))]
            if os.path.isdir(os.path.join(t, "scraps", "sub")):
                problems.append("--delete left the directory it emptied, scraps/sub")
            problems += cache_cases(t)
            problems += restat_case(t)
        finally:
            co.ROOT, co.stop_channel_dir, sys.argv = real_root, real_chan, real_argv
            for p in procs:                         # the live renders' stand-ins, this check's own
                p.kill()
                p.wait()
            link = os.path.join(t, "png", "link")
            if os.path.isdir(link):
                os.rmdir(link)                      # the junction itself, never its target's files

    for p in problems:
        print("FAIL: " + p)
    print("FAILED" if problems else "PASS (%d deleted, %d kept)" % (len(gone), len(kept)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
