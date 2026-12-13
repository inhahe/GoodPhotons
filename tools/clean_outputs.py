"""Prune the regenerable render output that nothing will read again.

    D:/python314/python.exe tools/clean_outputs.py            # dry run: what would go, and why
    D:/python314/python.exe tools/clean_outputs.py --delete   # delete it
        [--days N]        the age at which the checkpoint, HDR and scraps rules take a file
                          (default 7); the frames and pmap rules do not look at age
        [--only R[,R..]]  run only these rules: ftbuf, pfm, frames, pmap, scraps
        [--list]          name every file, not only each directory's total
        [--timing]        print each phase's time

Renders and checks leave files whose use ends soon after they are written, and nothing else
removes them. The rules, each reported on its own ("age" is the time since the file was last
written or created, whichever is later, so a file copied in today is new whatever its
modification time says):

  ftbuf   A `-checkpoint` sidecar under png/ or gallery/ older than --days. It resumes an
          interrupted render, extends a finished one, or re-develops it (`-topng`) -- all within
          hours of the render, not weeks. A numbered sequence's checkpoints are the exception:
          loom resumes a sequence by them (`render_range(skip_existing=True)`) and re-develops
          its exposure from them, so they stay until the frames rule takes the sequence. The sky
          sidecar a checkpoint names (`.png.ftbuf.sky`) goes only with it, whatever its own age
          (it is written when the sky changes, often once, at a render's start); one whose
          checkpoint is gone goes by its age.
  pfm     A `-hdr` sidecar under png/ or gallery/ older than --days: a .pfm beside the image (or
          checkpoint) of the same stem, written for a comparison that has since been made, with
          the `.tone.txt` note beside it (how the image was developed from it). A .pfm alone is
          an input (an environment map, a reference) and stays; a numbered sequence's go with its
          frames, since a sequence is graded from them (tools/grade_hdr.py) until its video is
          made. The guides and AOVs beside an image (`.albedo.pfm`, `.normal.pfm`, `.depth.pfm`,
          ..., `.guides-noisy.txt`), older than --days themselves, go once neither the image's
          checkpoint (`-topng` denoises with them) nor its PFM (`-denoise-shot` does) is kept.
  frames  The numbered frames under png/ (`<name>000.png` ..., at least 8 of them) of a set
          already assembled into a video beside them, with each frame's .ftbuf (and its sky
          sidecar), .pfm (and its .tone.txt note), guides and AOVs, .ppm and .jpg -- at any age.
          The video must have been modified after every frame was written
          (its modification time: a copy of an old video is as old as its content) and either be named for
          the set (`<name>.mp4` for `<name>000.png`) and hold at least as many frames, or be
          beside no other set and hold exactly as many (a flyby's own directory, whose video
          is often named for its frame rate). Frames are counted with PIL for a gif, ffprobe
          for the rest, so a gif that keeps one frame in three releases nothing. The video
          stays, and so do the per-frame scenes, the logs and every unnumbered still.
  pmap    A photon map (`-savemap`) whose format is older than the oldest one the loader in
          src/photonmap_io.h still reads. A newer or unrecognised format is left alone.
  scraps  A file in scraps/ older than --days that is data rather than a script, scene or note:
          anything not source text, and a text dump (.txt, .csv, .json, .html) over 1 MB.
          scraps/.settle_cache is left to tools/settle_scene.py, which prunes its own.

Never touched, by any rule:
  - a file git tracks;
  - a file that something outside the output roots cites, or that a cited file cites in turn.
    The citers are every text source in the tree -- tracked, untracked, and ignored local notes
    and scripts (CLAUDE.md, notes/, the root .bat files), but not virtual environments, build
    directories or vendored code. A citation is a path into png/, scraps/ or gallery/ (a file;
    a directory, standing for the scripts, scenes and notes directly in it; a glob, braces
    included, whose `*` stops at a `/`), or a quoted file name resolved beside the citing file,
    from the repo root, or from the top of an output root (a test that joins "_sphere.vdb" onto
    its scraps path). On Windows a citation matches whatever its case.
    Cited sources, OBJ/MTL files and glTF files are read in turn, so a repro script keeps the
    mesh it loads and the mesh its textures;
  - anything under the output directory of a live ftrace process (its stop-channel registration
    in %TEMP%/ftrace, which `ftrace -stop` lists);
  - anything reached through a directory junction or symlink inside an output root.
"""
import argparse
import bisect
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRUNED = ("png", "scraps", "gallery")          # the output roots the rules delete from
RULES = ("ftbuf", "pfm", "frames", "pmap", "scraps")
MB = 1 << 20

# Text a person writes: what citations are read from, and (up to SCRAPS_DATA_SIZE, see
# is_source) what scraps/ keeps whatever its age.
SOURCE_EXT = {".md", ".py", ".ftsl", ".txt", ".bat", ".cmd", ".ps1", ".sh", ".json", ".c", ".cc",
              ".cpp", ".h", ".hpp", ".cu", ".cuh", ".toml", ".yaml", ".yml", ".ini", ".cfg",
              ".csv", ".html", ".js", ".ts"}
# Also read when cited, for what they name in turn: an OBJ's material libraries, an MTL's
# textures, a glTF's buffers and images.
ASSET_REF_EXT = {".obj", ".mtl", ".gltf"}
SCAN_CAP = 4 * MB          # how much of an output file or an ignored file is read for citations
# What each source names (cite_strings) is cached by its size and modification time, so that a run reads only the
# sources that changed: build.bat runs this after every build, when a device build has left the sources out of the
# file cache, and reading all of them cold from D: (a hard disk) took 46 s where they took 1.5 warm. The cache is
# in the repository's git directory (CITE_CACHE_NAME, per worktree: `git rev-parse --git-path`), which the cleaner
# neither scans nor prunes, and is stamped with this script's own hash: what cite_strings extracts is this code's,
# so any change to it reads every source again.
CITE_CACHE_NAME = "clean_cites.json"
# A source modified within this long of a run is read and not cached: file times move in clock ticks of up to 16 ms,
# so a rewrite of the same size in the tick of the read would keep the size and time the cache holds.
CITE_CACHE_SETTLE_NS = 2 * 10**9
# This script's own hash, read once as it is loaded: the code that extracts a run's strings is the code loaded then,
# whatever the file holds by the time the cache is checked or stamped.
with open(os.path.abspath(__file__), "rb") as _fh:
    CODE_HASH = hashlib.sha256(_fh.read()).hexdigest()
CITE_KINDS = ("obj", "cite", "quoted")   # cite_strings' keys
# The sources protected_files could not read this run: citations it cannot know, so main deletes nothing.
UNREADABLE = []
# Text formats tools dump into: over SCRAPS_DATA_SIZE one is data, not a note. A scene or a
# script is source at any size (a groom scene with explicit strands runs to megabytes).
DUMP_EXT = {".txt", ".csv", ".json", ".html"}
SCRAPS_DATA_SIZE = 1 * MB
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".ppm")   # what `-o` writes, beside which `-hdr` puts a .pfm
VIDEO_EXT = {".gif", ".mp4", ".webm", ".mov", ".avi", ".mkv"}
# The guide and AOV images a render writes beside an image (-oidn-write-guides, -write-aovs: main.cpp
# GuideScope::writeGuideFiles), and the marker that says its guides are noisy.
AOV_SIBLINGS = (".albedo.pfm", ".normal.pfm", ".depth.pfm", ".position.pfm", ".prevposition.pfm",
                ".motion.pfm", ".motionfwd.pfm", ".guides-noisy.txt")
SKY_SIDECAR = ".png.ftbuf.sky"   # the sky a checkpoint's write drew (main.cpp saveSkySidecar)
FRAME_SIBLINGS = (".png.ftbuf", SKY_SIDECAR, ".pfm", ".tone.txt", ".ppm", ".jpg") + AOV_SIBLINGS
MIN_FRAMES = 8
FRAME_RE = re.compile(r"^(?P<stem>.*?)(?P<num>\d{2,})\.png$", re.IGNORECASE)
# Directories whose files cite nothing of ours: environments, caches, CMake output, vendored code.
NOT_SOURCE_DIRS = {".git", ".venv", "venv", "node_modules", "site-packages", "__pycache__",
                   ".pytest_cache", ".mypy_cache", ".vs", ".claude", "third_party", "out"}
# A path into an output root, as a script, scene or document writes it: either slash, any
# leading ../ dropped (which resolves it from the repo root, where every such path points), and
# glob and brace characters kept.
CITE_RE = re.compile(r"(?<![A-Za-z0-9_.])(?:\.\.?[\\/])*((?:%s)[\\/][^\s\"'`<>|;()\[\]]+)"
                     % "|".join(PRUNED))
QUOTED_RE = re.compile(r"[\"']([^\"'\r\n*?]{1,260}\.[A-Za-z0-9]{1,8})[\"']")
# An OBJ's material libraries and an MTL's maps: the file names follow the keyword unquoted.
OBJ_REF_RE = re.compile(r"^[ \t]*(?:mtllib|map_\w+|bump|disp|decal|norm|refl)[ \t]+(.+?)[ \t]*$",
                        re.MULTILINE)


def rel(p):
    """`p` as a repo-relative path with forward slashes."""
    return os.path.relpath(p, ROOT).replace("\\", "/")


def git_files(*args):
    try:
        r = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", *args], capture_output=True)
    except FileNotFoundError:
        # Not every shell that runs build.bat has git on PATH (a PowerShell session did not, on
        # 2026-10-18). Without the tracked-file list nothing can be judged safe, so stop.
        sys.exit("[clean] git is not on PATH -- cannot tell tracked files from output; nothing deleted.")
    if r.returncode != 0:
        sys.exit("[clean] git ls-files failed: " + r.stderr.decode("utf-8", "replace"))
    return [f for f in r.stdout.decode("utf-8", "replace").split("\0") if f]


def key(r):
    """The lookup form of a repo-relative path: Windows paths are case-insensitive, so a citation
    spelled `Scraps/Mesh.obj` names `scraps/mesh.obj`."""
    return r.lower() if os.name == "nt" else r


def under_pruned(r):
    return r.split("/", 1)[0].lower() in PRUNED


def is_source(name, size):
    """Whether a file under an output root is a script, scene or note rather than data: source
    text, and if it is in a dump format, no larger than SCRAPS_DATA_SIZE."""
    ext = os.path.splitext(name)[1].lower()
    return ext in SOURCE_EXT and (ext not in DUMP_EXT or size <= SCRAPS_DATA_SIZE)


def glob_re(pat):
    """A glob as a regex whose `*` and `?` stop at a `/`, so `scraps/rig/*` names the files in
    scraps/rig and not those in its subdirectories, as a directory citation does."""
    return re.compile("".join("[^/]*" if c == "*" else "[^/]" if c == "?" else re.escape(c)
                              for c in pat) + r"\Z")


def is_link(full):
    """A symlink or an NTFS junction: os.walk descends a junction, so it is pruned by hand."""
    return os.path.islink(full) or (hasattr(os.path, "isjunction") and os.path.isjunction(full))


def age_stamp(st):
    """When a file was last written or created, whichever is later: a copy keeps its source's
    modification time but is created now."""
    return max(st.st_mtime, getattr(st, "st_birthtime", 0.0))


class Tree:
    """Every file under the output roots, listed once: key(repo-relative path) -> its stat as its directory's
    listing gives it, the files of each directory, and a sorted list for directory and glob lookups.

    On Windows a directory's listing carries each file's size and times, so the walk reads each directory once
    rather than each file's own record. A listing's copy of a file still open for writing can lag the file's own,
    so find() stats what it would delete afresh."""

    def __init__(self):
        self.stat = {}
        self.dirs = collections.defaultdict(list)          # full directory path -> file names
        for top in PRUNED:
            stack = [os.path.join(ROOT, top)]
            while stack:
                d = stack.pop()
                try:
                    with os.scandir(d) as it:
                        entries = list(it)
                except OSError:
                    continue
                for e in entries:
                    try:
                        if e.is_dir():
                            # A symlink or an NTFS junction is not descended (is_link), read off the listing.
                            link = e.is_symlink() or (hasattr(e, "is_junction") and e.is_junction())
                            if e.name != ".settle_cache" and not link:
                                stack.append(e.path)
                            continue
                        st = e.stat()
                    except OSError:
                        continue
                    self.stat[key(rel(e.path))] = st
                    self.dirs[d].append(e.name)
        self.sorted = sorted(self.stat)

    def of(self, full):
        """The stat of the file at the full path `full`, which the walk found."""
        return self.stat[key(rel(full))]

    def under(self, prefix):
        """The files whose repo-relative path starts with `prefix`."""
        i = bisect.bisect_left(self.sorted, prefix)
        while i < len(self.sorted) and self.sorted[i].startswith(prefix):
            yield self.sorted[i]
            i += 1

    def match(self, r, wide):
        """The files (as keys) the repo-relative path `r` names: itself; with `wide`, also every
        match when it is a glob, and the scripts, scenes and notes directly in it when it is a
        directory below a root. A cited directory is a rig, and what its scripts and scenes
        load is protected through them; protecting all of it would keep a tool's whole default
        output directory -- every checkpoint and sidecar in it -- for good."""
        r = key(r)
        if r in self.stat:
            return {r}
        if not wide:
            return set()
        if "*" in r or "?" in r:
            lit = r[:min(i for i in (r.find("*"), r.find("?")) if i >= 0)]
            pat = glob_re(r)
            return {f for f in self.under(lit.rsplit("/", 1)[0] + "/") if pat.match(f)}
        d = r.rstrip("/")
        if d in PRUNED or "/" not in d:
            return set()                      # a whole output root is no citation
        return {f for f in self.under(d + "/") if "/" not in f[len(d) + 1:]
                and (is_source(f, self.stat[f].st_size) or f.lower().endswith(".gltf"))}


def expand_braces(s):
    """`groom{1,2}_*.png` -> [`groom1_*.png`, `groom2_*.png`]."""
    m = re.search(r"\{([^{}]*,[^{}]*)\}", s)
    if not m:
        return [s]
    return [x for alt in m.group(1).split(",")
            for x in expand_braces(s[:m.start()] + alt + s[m.end():])]


def cite_strings(path, text):
    """What `text`, the file at `path`, names that may be an output file, before it is matched against the tree:
    {"obj": an OBJ/MTL file's references, "cite": paths into the output roots (braces expanded), "quoted": quoted
    file names}, each once. Of the text and this code alone, so it is cached by the file's size and modification
    time under the code's hash (protected_files)."""
    if os.path.splitext(path)[1].lower() in (".obj", ".mtl"):
        return {"obj": list(dict.fromkeys(tok for m in OBJ_REF_RE.finditer(text) for tok in m.group(1).split()))}
    # A run of slashes is one separator: a string literal writes scraps\\x\\y.npy.
    return {"cite": list(dict.fromkeys(c for m in CITE_RE.finditer(text)
                                       for c in expand_braces(re.sub(r"[\\/]+", "/", m.group(1)).rstrip(".,:;")))),
            "quoted": list(dict.fromkeys(m.group(1).replace("\\", "/") for m in QUOTED_RE.finditer(text)))}


def citations(path, strings, tree):
    """The repo-relative output files that the file at `path` names, from its cite_strings."""
    here = os.path.dirname(path)
    out = set()
    root = os.path.normcase(os.path.join(ROOT, ""))

    def named(c, wide, bases):
        for base in bases:
            full = os.path.normcase(os.path.normpath(os.path.join(base, c)))
            if full.startswith(root):
                r = full[len(root):].replace(os.sep, "/")
                if under_pruned(r):
                    out.update(tree.match(r, wide))

    for tok in strings.get("obj", ()):
        named(tok, False, (here,))
    for c in strings.get("cite", ()):
        out.update(tree.match(c, True))
    roots = tuple(os.path.join(ROOT, r) for r in PRUNED)
    for q in strings.get("quoted", ()):
        named(q, False, (here, ROOT) + roots)
    return out


def ignored_sources():
    """Ignored text sources outside the output roots: local notes and scripts such as CLAUDE.md,
    notes/ and the root .bat files -- not environments, caches or build directories."""
    def skipped(seg):
        return seg.lower() in NOT_SOURCE_DIRS or seg.lower().startswith("build")

    out = []
    for e in git_files("--others", "--ignored", "--exclude-standard", "--directory"):
        segs = e.rstrip("/").split("/")
        if segs[0].lower() in PRUNED or any(skipped(s) for s in (segs if e.endswith("/") else segs[:-1])):
            continue
        if not e.endswith("/"):
            if os.path.splitext(e)[1].lower() in SOURCE_EXT:
                out.append(e)
            continue
        for d, subs, files in os.walk(os.path.join(ROOT, e)):
            subs[:] = [s for s in subs if not skipped(s) and not is_link(os.path.join(d, s))]
            out += [rel(os.path.join(d, f)) for f in files
                    if os.path.splitext(f)[1].lower() in SOURCE_EXT]
    return out


def protected_files(tracked, tree):
    """Every output-root file that a source cites, closed over the cited files' own citations:
    a doc cites scraps/repro.py, which loads scraps/repro_mesh.obj, which names its .mtl."""
    t = time.perf_counter()
    curated = set(tracked) | set(git_files("--others", "--exclude-standard"))
    todo = [(f, None) for f in curated if os.path.splitext(f)[1].lower() in SOURCE_EXT
            and not NOT_SOURCE_DIRS.intersection(f.lower().split("/")[:-1])]
    todo += [(f, SCAN_CAP) for f in ignored_sources()]
    t = phase("listing the sources", t)
    seen, cited = {f for f, _ in todo}, set()
    cache_path, cache = load_cite_cache()
    settled = time.time_ns() - CITE_CACHE_SETTLE_NS
    kept = {}
    del UNREADABLE[:]
    while todo:
        f, cap = todo.pop()
        full = os.path.join(ROOT, f)
        sig = source_sig(full, cap)
        if sig is None:
            continue   # gone since it was listed: it cites nothing
        entry = cache.get(f)
        if isinstance(entry, list) and len(entry) == 2 and entry[0] == sig and valid_strings(entry[1]):
            strings = entry[1]
        else:
            text = read_source(full, cap)
            if text is None:
                UNREADABLE.append(f)
                continue
            strings = cite_strings(full, text)
            # Kept where settled and unchanged by the read: content written between the stat and the read would
            # otherwise be cached under the signature before it.
            if sig[1] >= settled or source_sig(full, cap) != sig:
                sig = None
        if sig is not None:   # settled: a fresh read's was cleared above
            kept[f] = [sig, strings]
        for c in citations(full, strings, tree):
            cited.add(c)
            ext = os.path.splitext(c)[1].lower()
            if c not in seen and (ext in SOURCE_EXT or ext in ASSET_REF_EXT):
                seen.add(c)
                todo.append((c, SCAN_CAP))
    if cache_path and kept != cache:
        tmp = "%s.%d.tmp" % (cache_path, os.getpid())   # a cleaner's own: two at once write two
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                json.dump({"code": CODE_HASH, "files": kept}, fh, separators=(",", ":"))
            os.replace(tmp, cache_path)
        except OSError:
            pass   # the next run reads the sources again
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    phase("reading them", t)
    return cited


def source_sig(full, cap):
    """What the citation cache knows a source's text by: [size, modification time, file identity, cap] -- identity, as
    a file renamed into a path may hold the size and time of the one before it. None where it cannot be stat'ed."""
    try:
        st = os.stat(full)
    except OSError:
        return None
    return [st.st_size, st.st_mtime_ns, st.st_ino, cap or 0]


def valid_strings(v):
    """Whether `v` has cite_strings' shape: lists of strings under its keys alone."""
    return (isinstance(v, dict) and set(v) <= set(CITE_KINDS) and
            all(isinstance(x, list) and all(isinstance(y, str) for y in x) for x in v.values()))


def read_source(full, cap):
    """The text of the source at `full` (its first `cap` bytes where given), or None where it cannot be read: UTF-16
    where it says so -- a byte-order mark, or the NULs between the characters of UTF-16LE text written without one, as
    Windows PowerShell 5.1's redirection writes -- else UTF-8."""
    try:
        with open(full, "rb") as fh:
            raw = fh.read(cap) if cap else fh.read()
    except OSError:
        return None
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", "replace")
    head = raw[:4096]
    if len(head) >= 8 and head[1::2].count(0) > len(head) // 4 and head[0::2].count(0) < len(head) // 16:
        return raw.decode("utf-16-le", "replace")
    return raw.decode("utf-8", "replace")


def load_cite_cache():
    """(where the citation cache lives, {repo-relative source: [source_sig, cite_strings]}): the cache in
    the git directory (CITE_CACHE_NAME), empty where it is missing, unreadable, of another shape or another code's.
    The path is None where git cannot name one; nothing is cached then."""
    r = subprocess.run(["git", "-C", ROOT, "rev-parse", "--git-path", CITE_CACHE_NAME], capture_output=True)
    if r.returncode != 0:
        return None, {}
    path = r.stdout.decode("utf-8", "replace").strip()
    path = path if os.path.isabs(path) else os.path.join(ROOT, path)
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return path, {}
    if not (isinstance(data, dict) and data.get("code") == CODE_HASH and isinstance(data.get("files"), dict)):
        return path, {}
    return path, data["files"]


def pid_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)                      # signal 0 is an existence test on POSIX only
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return ctypes.get_last_error() == 5      # access denied: it exists
    code = wintypes.DWORD()
    ok = k.GetExitCodeProcess(h, ctypes.byref(code))
    k.CloseHandle(h)
    return not ok or code.value == 259           # STILL_ACTIVE


def pid_start_ticks(pid):
    """When process `pid` started (100 ns ticks since 1601, GetProcessTimes), or 0 where that cannot
    be read: what ftrace's processStartTicks writes on the second line of each .run, so a pid an
    unrelated process inherited from a render that died without unregistering can be told apart."""
    if os.name != "nt":
        return 0
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k.GetProcessTimes.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.FILETIME),) * 4
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    h = k.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return 0
    t = [wintypes.FILETIME() for _ in range(4)]
    ok = k.GetProcessTimes(h, *(ctypes.byref(x) for x in t))
    k.CloseHandle(h)
    return (t[0].dwHighDateTime << 32 | t[0].dwLowDateTime) if ok else 0


def stop_channel_dir():
    """Where every ftrace process registers itself (stopChannelDir in src/main.cpp:
    std::filesystem::temp_directory_path, i.e. GetTempPath on Windows, whose TMP-first order
    differs from Python's TMPDIR-first one)."""
    if os.name == "nt":
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        if ctypes.WinDLL("kernel32").GetTempPathW(len(buf), buf):
            return os.path.join(buf.value, "ftrace")
    return os.path.join(tempfile.gettempdir(), "ftrace")


def live_output_dirs():
    """Output directories of the ftrace processes alive now, from their stop-channel
    registrations: <pid>.run, whose lines are its listing ("<scene> -> <output>"), "start <ticks>",
    when the process started, and "out <path>", the output it writes now, absolute, or "out -" for
    none (stopChannelDescribe in src/main.cpp). A .run whose pid is alive under another start time
    is a dead render's, the pid reused; one with no start line is taken at its word. One with no
    out line (an older build's) names its output in its listing line, a relative one taken from
    the repo root."""
    d = stop_channel_dir()
    dirs = []
    for f in (os.listdir(d) if os.path.isdir(d) else []):
        if not f.endswith(".run") or not f[:-4].isdigit() or not pid_alive(int(f[:-4])):
            continue
        try:
            with open(os.path.join(d, f), encoding="utf-8", errors="replace") as fh:
                what = fh.readline().strip()
                start = fh.readline().strip()
                out_line = fh.readline().strip()
        except OSError:
            continue
        recorded = int(start[6:]) if start.startswith("start ") and start[6:].isdigit() else 0
        if recorded:
            now = pid_start_ticks(int(f[:-4]))
            if now and now != recorded:
                continue
        if out_line.startswith("out "):
            out = out_line[4:].strip()
            if out == "-":                     # it names no output
                continue
        else:                                  # an older build's .run: its listing line, "<scene> -> <output>"
            out = what.rsplit(" -> ", 1)[-1].strip() if " -> " in what else ""
            if not out or out.startswith("("):     # "(default output)", "(loom viewer)"
                continue
        full = out if os.path.isabs(out) else os.path.join(ROOT, out)
        dirs.append(os.path.normcase(os.path.dirname(os.path.abspath(full))))
        print("[clean] live render (pid %s) writing %s: its directory is left alone" % (f[:-4], out))
    return dirs


def pmap_oldest_read():
    """The oldest photon-map format loadPhotonMap reads, off its `const bool vN = ...` lines."""
    with open(os.path.join(ROOT, "src", "photonmap_io.h"), encoding="utf-8") as fh:
        text = fh.read()
    vs = [int(m.group(1)) for m in re.finditer(r'const bool v\d+\s*=.*?"FTPMP(\d\d)\\n"', text)]
    return min(vs) if vs else None


def video_frames(path):
    """How many frames the video at `path` holds; 0 when that cannot be told, which keeps the
    frames it might hold."""
    if path.lower().endswith(".gif"):
        try:
            from PIL import Image
            with Image.open(path) as im:
                return im.n_frames
        except Exception:
            return 0
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        return int(r.stdout.strip()) if r.returncode == 0 else 0
    except (OSError, ValueError):
        return 0


def frame_sets(files):
    """{stem: [file names]} of the numbered sequences among `files` (at least MIN_FRAMES)."""
    sets = collections.defaultdict(list)
    for f in files:
        m = FRAME_RE.match(f)
        if m:
            sets[m.group("stem")].append(f)
    return {k: v for k, v in sets.items() if len(v) >= MIN_FRAMES}


PHASES = []   # (what, seconds) of the last find(), for --timing


def phase(what, t0):
    """Record phase `what`, begun at perf_counter() `t0`, in PHASES; the time it ended."""
    t = time.perf_counter()
    PHASES.append((what, t - t0))
    return t


def find(rules, days):
    """[(rule, full path, size)] of everything the rules would delete."""
    del PHASES[:]
    t = time.perf_counter()
    tracked = {key(f) for f in git_files()}
    t = phase("tracked files", t)
    tree = Tree()
    t = phase("the output roots' walk", t)
    keep = protected_files(tracked, tree)   # its own phases: listing the sources, reading them
    t = time.perf_counter()
    live = live_output_dirs()
    t = phase("live renders", t)
    cutoff = time.time() - days * 86400
    out, taken = [], set()

    def take(rule, full):
        """Take `full` under `rule`, unless it is tracked, cited, live, already taken, not listed, or changed
        since it was listed. Returns whether it was taken: a file that belongs with another (a PFM's tone note)
        is taken only with it."""
        r = key(rel(full))
        if r in tracked or r in keep or r in taken or r not in tree.stat:
            return False
        nd = os.path.normcase(os.path.abspath(full))
        if any(nd.startswith(d + os.sep) for d in live):
            return False
        # The rules read the listing (Tree), whose copy of a file still open for writing can lag the file's own:
        # what one takes is stat'ed afresh, and left for another run if it has changed since it was listed.
        try:
            st = os.stat(full)
        except OSError:
            return False
        listed = tree.stat[r]
        if (st.st_size, st.st_mtime) != (listed.st_size, listed.st_mtime):
            return False
        taken.add(r)
        out.append((rule, full, st.st_size))
        return True

    def old(full):
        return age_stamp(tree.of(full)) < cutoff

    def in_root(d, *tops):
        return rel(d).split("/", 1)[0].lower() in tops

    sequence_frames = set()                       # normcase'd full paths of every numbered frame
    for d, files in tree.dirs.items():
        if not in_root(d, "png", "gallery"):
            continue
        sets = frame_sets(files)
        for frames in sets.values():
            sequence_frames.update(os.path.normcase(os.path.join(d, f)) for f in frames)
        if "frames" not in rules or not in_root(d, "png"):
            continue
        vids = [f for f in files if os.path.splitext(f)[1].lower() in VIDEO_EXT]
        for stem, frames in sets.items():
            skey = stem.lower().rstrip("_-. ")
            newest = max(age_stamp(tree.of(os.path.join(d, f))) for f in frames)
            covered = False
            for v in vids:
                vfull = os.path.join(d, v)
                # The video's own modification time: a copy of an old video made after the
                # frames were re-rendered is as old as its content, not as new as the copy.
                if tree.of(vfull).st_mtime < newest - 2.0:
                    continue                      # older than a frame: may not show it
                named = os.path.splitext(v)[0].lower().rstrip("_-. ") == skey
                if not named and len(sets) != 1:
                    continue
                n = video_frames(vfull)
                if (named and n >= len(frames)) or n == len(frames):
                    covered = True
                    break
            if not covered:
                continue
            for f in frames:
                full = os.path.join(d, f)
                take("frames", full)
                for sfx in FRAME_SIBLINGS:
                    # A PFM's tone note says how its image was developed from it: it goes only with its PFM.
                    if sfx == ".tone.txt" and key(rel(full[:-4] + ".pfm")) not in taken:
                        continue
                    take("frames", full[:-4] + sfx)

    for d, files in tree.dirs.items():
        if not in_root(d, "png", "gallery"):
            continue
        names = {f.lower() for f in files}
        for f in files:
            low = f.lower()
            full = os.path.join(d, f)
            if "ftbuf" in rules and low.endswith(".ftbuf") and old(full) \
                    and os.path.normcase(full[:-len(".ftbuf")]) not in sequence_frames:
                # The sky its writes drew, which it names: only with it. Written when the sky changed,
                # so it is often far older than the checkpoint, which still reads it.
                if take("ftbuf", full):
                    take("ftbuf", full + ".sky")
            elif "ftbuf" in rules and low.endswith(".ftbuf.sky") and old(full) \
                    and low[:-len(".sky")] not in names \
                    and os.path.normcase(full[:-len(".ftbuf.sky")]) not in sequence_frames:
                take("ftbuf", full)                         # its checkpoint is gone: nothing reads it
            # A `-hdr` sidecar: a .pfm beside the image (or checkpoint) of the same stem. A .pfm
            # alone is an input (an environment map, a reference), and a sequence's frames go
            # with the sequence, for grading (tools/grade_hdr.py) until its video is made.
            elif "pfm" in rules and low.endswith(".pfm") and not low.endswith(AOV_SIBLINGS) and old(full) \
                    and any(low[:-4] + e in names for e in IMAGE_EXT + (".png.ftbuf",)) \
                    and os.path.normcase(full[:-4] + ".png") not in sequence_frames:
                if take("pfm", full):                       # the note of how its image was developed from
                    take("pfm", full[:-4] + ".tone.txt")   # it, only with it: a kept PFM keeps its note
        # A render's guides and AOVs beside an image: read by -topng with its checkpoint and by -denoise-shot with
        # its PFM, so they go with the last of the two (by the pfm rule), when old themselves -- and a sequence's
        # with its frames.
        if "pfm" not in rules:
            continue
        for f in files:
            low = f.lower()
            sfx = next((s for s in AOV_SIBLINGS if low.endswith(s)), None)
            if sfx is None:
                continue
            full = os.path.join(d, f)
            stem, lstem = full[:-len(sfx)], low[:-len(sfx)]
            if not old(full) or not any(lstem + e in names for e in IMAGE_EXT + (".png.ftbuf",)) \
                    or os.path.normcase(stem + ".png") in sequence_frames:
                continue
            # A checkpoint or PFM the rules above kept still reads them.
            if any(lstem + e in names and key(rel(stem + e)) not in taken for e in (".png.ftbuf", ".pfm")):
                continue
            take("pfm", full)

    if "pmap" in rules:
        oldest = pmap_oldest_read()
        if oldest is None:
            print("[clean] could not read the photon-map formats the loader accepts; "
                  "skipping the pmap rule")
        else:
            for d, files in tree.dirs.items():
                for f in files:
                    if os.path.splitext(f)[1].lower() not in (".ftpmap", ".ftpm", ".pmap", ".map"):
                        continue
                    full = os.path.join(d, f)
                    try:
                        with open(full, "rb") as fh:
                            m = re.match(rb"FTPMP(\d\d)\n", fh.read(8))
                    except OSError as e:
                        print("[clean] cannot read %s (%s); left alone" % (rel(full), e.strerror))
                        continue
                    if m and int(m.group(1)) < oldest:
                        take("pmap", full)

    if "scraps" in rules:
        for d, files in tree.dirs.items():
            if not in_root(d, "scraps"):
                continue
            for f in files:
                full = os.path.join(d, f)
                if old(full) and not is_source(f, tree.of(full).st_size):
                    take("scraps", full)
    phase("the rules", t)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--delete", action="store_true", help="delete (default: only report)")
    ap.add_argument("--days", type=float, default=7.0,
                    help="age at which the ftbuf, pfm and scraps rules take a file (default 7)")
    ap.add_argument("--only", default=",".join(RULES), help="comma-separated rules to run")
    ap.add_argument("--list", action="store_true", help="name every file")
    ap.add_argument("--timing", action="store_true", help="print each phase's time (build.bat's log keeps it)")
    a = ap.parse_args()
    rules = set(a.only.split(","))
    if rules - set(RULES):
        ap.error("unknown rule(s): " + ", ".join(sorted(rules - set(RULES))))
    t0 = time.perf_counter()
    found = find(rules, a.days)
    if a.timing:
        print("timing: %s; %.1f s in all" % (", ".join("%s %.1f s" % p for p in PHASES), time.perf_counter() - t0))

    per = collections.defaultdict(lambda: [0, 0])
    for rule, full, size in found:
        r = rel(full)
        parts = r.split("/")
        group = "/".join(parts[:2]) if len(parts) > 2 else parts[0]
        per[(rule, group)][0] += 1
        per[(rule, group)][1] += size
        if a.list:
            print("  %-6s %9.1f MB  %s" % (rule, size / MB, r))
    for rule in RULES:
        rows = sorted(((k[1], v) for k, v in per.items() if k[0] == rule), key=lambda kv: -kv[1][1])
        if not rows:
            continue
        n = sum(v[0] for _, v in rows)
        s = sum(v[1] for _, v in rows)
        print("%-6s %7d files %10.1f MB" % (rule, n, s / MB))
        for g, (gn, gs) in rows[:12]:
            print("         %6d %10.1f MB  %s" % (gn, gs / MB, g))
        if len(rows) > 12:
            print("         ... and %d more directories" % (len(rows) - 12))
    total = sum(s for _, _, s in found)
    if UNREADABLE:
        # What such a source cites is unknown, and the cleaner deletes nothing it cannot rule out being cited.
        print("could not read %d source(s), so nothing is deleted this run: %s" % (
            len(UNREADABLE), ", ".join(sorted(UNREADABLE)[:10]) + (" ..." if len(UNREADABLE) > 10 else "")))
        if a.delete:
            return 1
    if not a.delete:
        print("would free %.2f GB in %d files (dry run: pass --delete)" % (total / (1 << 30), len(found)))
        return 0
    freed, failed, dirs = 0, [], set()
    for _, full, size in found:
        try:
            os.remove(full)
            freed += size
            dirs.add(os.path.dirname(full))
        except OSError as e:
            failed.append("%s: %s" % (rel(full), e.strerror))
    for d in sorted(dirs, key=len, reverse=True):           # directories the rules emptied,
        try:                                                 # never a root itself
            while "/" in rel(d) and os.path.isdir(d) and not os.listdir(d):
                os.rmdir(d)
                d = os.path.dirname(d)
        except OSError:
            pass                       # held open (Explorer, a viewer's cwd): an empty dir stays
    print("freed %.2f GB in %d files" % (freed / (1 << 30), len(found) - len(failed)))
    for f in failed:
        print("  could not delete " + f)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
