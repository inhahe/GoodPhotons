"""Regression check: a shot's frames rendered in one `-serve` process are the frames separate processes render,
and loom's shot server stops as a frame process does.

    D:/python314/python.exe -u tools/check_serve_shot.py [--out png/check_serve_shot] [--exe ftrace.exe]

loom.shot renders a shot's frames in one ftrace (`-serve`'s `frame` requests, drive.py _ShotServer), each frame a
scene of its own with arguments of its own (-in, -o, -frame-label, a resume's budget and -resume). Whatever a frame
leaves behind in the process -- a global a flag or a scene set, a cache keyed by an address the next frame's scene
reuses -- shows as a frame that differs from its own process's. So:

  frames    FRAMES frames, each the box with its sphere moved and its colour changed, rendered once a process each
            and once through one -serve process, in deterministic configurations (modes R, D and B on the CPU,
            mode R on the GPU through the CUDA walk and the RT cores, mode W on the GPU), the HDR outputs required
            identical byte for byte. The third frame is rendered in two halves in both, the second a -resume for
            the rest (a stopped frame's resume, as loom's). The -serve-status file must hold one line a request,
            each `0<TAB>0<TAB><its -in>`. (That a resumed frame is the uninterrupted one is tools/check_resume.py's.)
  loom      mode R's frames through loom's own _ShotServer, identical to their own processes'.
  queue     three requests in one write, stdin left open: each answered within STOP_LIMIT s, none held back until
            more input comes, and each rendered. Twice: three short ones, which arrive in one read; and with the
            first longer than any fixed read buffer, which must arrive whole.
  stop      a long frame through _ShotServer stopped by its stop file: it ends within STOP_LIMIT s, says it was
            stopped, and the process is gone; an idle `-serve` (waiting for a request) answers `ftrace -stop`
            within STOP_LIMIT s with -stop-exit's code; _ShotServer's process stopped between two frames answers the
            second as stopped rather than start another process for it; a stop during a long frame with two
            requests queued behind it answers all three as stopped (in the status file and on stdout), renders
            neither queued one, and ends the process with -stop-exit's code; the same with two plain paths queued,
            each said skipped; and Ctrl-Break at an idle server (sent to its own process group) ends it cleanly with
            -stop-exit's code. Each stop waits for the frame's render to have begun.
  cache     the frame cache: its contract without a scene (-checkframecache), then four frames of the box scene, its
            glass sphere in an included file, through one -serve with FTRACE_LOADSTATS on -- the include, the world
            BVH and the near data taken from the last frame where their inputs are its, made again where not (f1 a
            colour changed: 3 hits; f2 a sphere moved: the include only; f3 f1's geometry again, which f2 dropped) --
            each frame identical to its own process's, with the cache, under FTRACE_CACHE_VERIFY (every hit made
            again and found the same) and with `-frame-cache off`; and -frame-cache refused where it would do
            nothing, in a frame's own arguments and in a run with no -serve.
  eof       a -serve whose stdin is the NUL device renders its initial frame and ends within STOP_LIMIT s; one whose
            stdin is a request file with ^Z (DOS's end-of-file mark), on a line of its own or ending the last line,
            renders the requests before it and stops there; and so does one sent ^Z with no newline, its pipe left
            open.
  channel   a -serve's stop-channel .run: before any frame it names no output (`out -`), so tools/clean_outputs.py
            protects no directory for it (the repo root least of all); after a frame, waiting, it still names that
            frame's output, whose directory the cleaner keeps.
  window    a -serve whose live window is closed during a long frame, two requests queued: all three answered as
            stopped, the process ended with -stop-exit's code (skipped where no window can appear).

--only takes a comma-separated list of these parts to run (default: all).

Exits 1 on any failure.
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools", "loom"))
from loom.drive import _ShotServer  # noqa: E402

NL = chr(10)
TAB = chr(9)
FRAMES = 4
STOP_LIMIT = 20.0
PARTS = ("frames", "loom", "queue", "cache", "eof", "channel", "stop", "window")   # what --only names
sys.path.insert(0, os.path.join(ROOT, "tools"))
from boxscene import SCENE, clear, same_pfm  # noqa: E402
# (label, flags, budget): each configuration's render flags, every frame the same, and the flag of its budget,
# which the resumed frame's halves split.
CONFIGS = [("R_cpu", ["-mode", "R", "-device", "cpu", "-spp", "8"], "-spp"),
           ("D_cpu", ["-mode", "D", "-device", "cpu", "-spp", "4"], "-spp"),
           ("B_cpu", ["-mode", "B", "-device", "cpu", "-n", "200000"], "-n"),
           ("R_gpu", ["-mode", "R", "-device", "gpu", "-rtcores", "off", "-spp", "16"], "-spp"),
           ("R_rt", ["-mode", "R", "-device", "gpu", "-rtcores", "on", "-spp", "16"], "-spp"),
           ("W_gpu", ["-mode", "W", "-device", "gpu", "-spp", "4"], "-spp")]
HALF = 2   # the resumed frame: rendered to its budget in two halves
EXTRA = ["-hdr", "-checkpoint", "-no-meter", "-seed", "5", "-stop-exit", "75"]


def frame_scenes(out):
    paths = []
    for k in range(FRAMES):
        p = os.path.join(out, "frame%d.ftsl" % k)
        open(p, "w", encoding="utf-8").write(SCENE.format(x=0.3 + 0.08 * k, r=0.2 + 0.15 * k, g=0.6 - 0.1 * k,
                                                          b=0.3))
        paths.append(p)
    return paths


def own_args(scene, png, k, budget, amount, resume):
    """Frame k's own flags: its scene, output and label; for the resumed frame's halves, its budget's half (and
    -resume)."""
    a = ["-in", scene, "-o", png, "-frame-label", "frame %d/%d" % (k + 1, FRAMES)]
    if k == HALF:
        a += [budget, str(amount // 2)] + (["-resume"] if resume else [])
    return a


def run(exe, args):
    r = subprocess.run([exe] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    return r.returncode, r.stdout + r.stderr


def requests(scenes, pngs, budget, amount):
    """Each frame's own flags, in order: the resumed frame twice."""
    return [own_args(scenes[k], pngs[k], k, budget, amount, resume)
            for k in range(FRAMES) for resume in ((False, True) if k == HALF else (False,))]


def check_frames(exe, out, scenes, label, flags, budget):
    """One configuration: its frames once a process each and once in one -serve; the separate ones' paths."""
    amount = int(flags[flags.index(budget) + 1])
    common = flags + EXTRA
    sep = [os.path.join(out, "%s_sep%d.png" % (label, k)) for k in range(FRAMES)]
    srv = [os.path.join(out, "%s_srv%d.png" % (label, k)) for k in range(FRAMES)]
    for p in sep + srv:
        clear(p)
    ok = True
    for own in requests(scenes, sep, budget, amount):
        rc, text = run(exe, common + own)
        if rc != 0:
            print("  %-6s a frame's own process failed (exit %d):%s%s" % (label, rc, NL, text[-600:]))
            ok = False
    status = os.path.join(out, "%s_status.txt" % label)
    if os.path.exists(status):
        os.remove(status)
    reqs = ["frame" + TAB + TAB.join(own) for own in requests(scenes, srv, budget, amount)]
    p = subprocess.run([exe, "-serve", "-serve-status", status] + common, input=NL.join(reqs) + NL,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    if p.returncode != 0:
        print("  %-6s the -serve process failed (exit %d):%s%s" % (label, p.returncode, NL,
                                                                   (p.stdout + p.stderr)[-600:]))
        ok = False
    lines = open(status, encoding="utf-8").read().split(NL)[:-1] if os.path.exists(status) else []
    want = [("0", "0", scenes[k]) for k in range(FRAMES) for _ in ((0, 1) if k == HALF else (0,))]
    if [tuple(ln.split(TAB, 2)) for ln in lines] != want:
        print("  %-6s -serve-status holds %r, not one '0 0 <scene>' line a request" % (label, lines))
        ok = False
    same = [same_pfm(sep[k], srv[k]) for k in range(FRAMES)]
    good = ok and all(same)
    print("  %-6s frames identical to their own processes' (the third resumed in both): %s   %s"
          % (label, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))
    return good, sep, common, amount


def check_loom(exe, out, scenes, sep, common, budget, amount):
    """Mode R's frames through loom's _ShotServer, against their own processes'."""
    ldr = [os.path.join(out, "R_cpu_loom%d.png" % k) for k in range(FRAMES)]
    for p in ldr:
        clear(p)
    results = []
    with _ShotServer(Path(exe), common) as server:
        for own in requests(scenes, ldr, budget, amount):
            results.append(server.frame(own, None))
    same = [same_pfm(sep[k], ldr[k]) for k in range(FRAMES)]
    good = all(r == (0, False) for r in results) and all(same)
    print("  loom   _ShotServer's frames %s, identical to their own processes': %s   %s"
          % (results, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))
    return good


def serve(exe, args, flags=0):
    """A -serve process (`flags` its creation flags) with a pipe for stdin, its output drained (and kept) by a
    thread, and ready: after its `[serve] ready`. (process, its output lines: all of them once p.drained is
    set, which its end sets)."""
    p = subprocess.Popen([exe, "-serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", cwd=ROOT,
                         creationflags=flags)
    lines, ready = [], threading.Event()
    p.drained = threading.Event()

    def drain():
        for ln in p.stdout:
            lines.append(ln)
            if ln.startswith("[serve] ready"):
                ready.set()
        ready.set()
        p.drained.set()
    threading.Thread(target=drain, daemon=True).start()
    ready.wait(STOP_LIMIT)
    return p, lines


def rendering(lines, limit):
    """Wait up to `limit` s for a server's frame to be past its scene load: its render's first line ("mode X:
    ..."). Whether it came."""
    end = time.perf_counter() + limit
    while time.perf_counter() < end:
        if any(ln.startswith("mode ") for ln in lines):
            return True
        time.sleep(0.05)
    return False


def bounded(args, stdin, env=None):
    """ftrace `args` run to its end with `stdin`, given up to 3 STOP_LIMIT s, then stopped (`ftrace -stop`, never
    killed): (exit code, None where it had to be stopped; its output)."""
    p = subprocess.Popen(args, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", cwd=ROOT, env=env)
    try:
        text, _ = p.communicate(timeout=STOP_LIMIT * 3)
        return p.returncode, text
    except subprocess.TimeoutExpired:
        ftrace_stop(args[0], p.pid).wait()
        try:
            text, _ = p.communicate(timeout=STOP_LIMIT * 3)
        except subprocess.TimeoutExpired:   # it ignores the stop too: left running, named, never killed
            print("  ftrace pid %d did not end after `ftrace -stop`; left running" % p.pid)
            return None, ""
        return None, text


def status_lines(path, count, limit):
    """The status file's first `count` whole lines, as (rc, stopped, in) tuples, waited for up to `limit` s: fewer if
    they do not come."""
    end = time.perf_counter() + limit
    while True:
        got = open(path, encoding="utf-8").read().split(NL)[:-1] if os.path.exists(path) else []
        if len(got) >= count or time.perf_counter() > end:
            return [tuple(ln.split(TAB, 2)) for ln in got]
        time.sleep(0.05)


def ftrace_stop(exe, pid):
    """`ftrace -stop <pid>`, sent without waiting: its own wait is up to the 120 s it gives a busy target, and the
    checks time the target themselves."""
    return subprocess.Popen([exe, "-stop", str(pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=ROOT)


def end(p, exe, stopper=None):
    """Wait up to STOP_LIMIT s for `p` to end; then end it by EOF if it has not, and if that does not end it within
    3 STOP_LIMIT s either (a frame still rendering reads no EOF), by `ftrace -stop` (`exe`'s; never a kill). Its exit
    code if it ended in time, else None. `stopper` (an ftrace -stop, which bounds its own wait) is reaped as well."""
    try:
        code = p.wait(timeout=STOP_LIMIT)
    except subprocess.TimeoutExpired:
        code = None
        p.stdin.close()   # its way out: EOF
        try:
            p.wait(timeout=STOP_LIMIT * 3)
        except subprocess.TimeoutExpired:
            ftrace_stop(exe, p.pid).wait()
            try:
                p.wait(timeout=STOP_LIMIT * 3)
            except subprocess.TimeoutExpired:   # it ignores the stop too: left running, named, never killed
                print("  ftrace pid %d did not end after EOF and `ftrace -stop`; left running" % p.pid)
    if stopper is not None:
        stopper.wait()
    return code


def check_stop(exe, out, scenes):
    """A long frame stopped by the stop file through _ShotServer; an idle -serve stopped by ftrace -stop; a stop with
    requests queued behind a long frame, every one of them answered as stopped."""
    stop = Path(out) / "stop_request"
    if stop.exists():
        stop.unlink()
    png = os.path.join(out, "stop_long.png")
    clear(png)
    common = ["-mode", "R", "-device", "cpu", "-spp", "1000000"] + EXTRA
    timer = threading.Timer(2.0, lambda: stop.write_text("stop", encoding="utf-8"))
    timer.daemon = True
    timer.start()
    t0 = time.perf_counter()
    with _ShotServer(Path(exe), common) as server:
        rc, stopped = server.frame(["-in", scenes[0], "-o", png, "-frame-label", "long"], stop)
        took = time.perf_counter() - t0
        gone = server.p is None or server.p.poll() is not None
    timer.cancel()
    if stop.exists():
        stop.unlink()
    good = stopped and rc == 75 and gone and took < STOP_LIMIT and os.path.exists(png + ".ftbuf")
    print("  stop   a long frame by the stop file: exit %d, stopped %s, process gone %s, %.1f s, checkpoint %s   %s"
          % (rc, stopped, gone, took, os.path.exists(png + ".ftbuf"), "ok" if good else "FAIL"))

    # Idle: nothing requested; `ftrace -stop` must end it.
    p, _ = serve(exe, ["-stop-exit", "75"])
    time.sleep(0.5)   # give the stop watcher a beat to start
    t0 = time.perf_counter()
    code = end(p, exe, ftrace_stop(exe, p.pid))
    took = time.perf_counter() - t0
    idle = code == 75 and took < STOP_LIMIT
    print("  stop   an idle -serve by ftrace -stop: exit %s in %.1f s   %s" % (code, took, "ok" if idle else "FAIL"))

    # Between frames: _ShotServer's process stopped after a frame, while it waits; the next frame must be answered
    # as stopped -- the shot is over -- not rendered by a new process.
    quick = ["-mode", "R", "-device", "cpu", "-spp", "1"] + EXTRA
    pngs = [os.path.join(out, "stop_between%d.png" % k) for k in range(2)]
    for q in pngs:
        clear(q)
    with _ShotServer(Path(exe), quick) as server:
        first = server.frame(["-in", scenes[0], "-o", pngs[0]], None)
        end(server.p, ftrace_stop(exe, server.p.pid))
        second = server.frame(["-in", scenes[1], "-o", pngs[1]], None)
        restarted = server.p is not None
    between = first == (0, False) and second == (75, True) and not restarted and not os.path.exists(pngs[1])
    print("  stop   _ShotServer stopped between frames: first %s, the next %s, a new process started %s   %s"
          % (first, second, restarted, "ok" if between else "FAIL"))

    # Queued: a long frame and two quick ones behind it in one write, stdin left open. The stop lands in the long
    # one; it and both requests queued behind it must be answered as stopped, none rendered, and the process end
    # with -stop-exit's code.
    status = os.path.join(out, "stop_queued_status.txt")
    if os.path.exists(status):
        os.remove(status)
    pngs = [os.path.join(out, "stop_queued%d.png" % k) for k in range(3)]
    for q in pngs:
        clear(q)
    p, lines = serve(exe, ["-serve-status", status] + common)
    reqs = [["-in", scenes[k], "-o", pngs[k]] + (["-spp", "1"] if k else []) for k in range(3)]
    p.stdin.write("".join("frame" + TAB + TAB.join(r) + NL for r in reqs))
    p.stdin.flush()
    began = rendering(lines, STOP_LIMIT)
    time.sleep(0.5)
    code = end(p, exe, ftrace_stop(exe, p.pid))
    p.drained.wait(STOP_LIMIT)
    got = status_lines(status, 3, 0)
    want = [("75", "1", scenes[k]) for k in range(3)]
    said = [ln.strip() for ln in lines if ln.startswith("[serve] skipped")]   # on stdout too
    queued = (began and code == 75 and got == want and not any(os.path.exists(q) for q in pngs[1:]) and
              said == ["[serve] skipped %s: stopped" % scenes[k] for k in (1, 2)])
    print("  stop   a stop with two requests queued behind a long frame (render begun %s): exit %s, answers %s, "
          "%d said skipped   %s" % (began, code, got, len(said), "ok" if queued else "FAIL"))

    # Paths: the plain protocol (a path a line, the command line's flags), a long initial frame and two paths
    # queued behind it. Stopped in the long one, each path is said skipped, not left unanswered.
    png = os.path.join(out, "stop_paths.png")
    clear(png)
    p, lines = serve(exe, ["-in", scenes[0], "-o", png] + common)
    p.stdin.write(scenes[1] + NL + scenes[2] + NL)
    p.stdin.flush()
    began = rendering(lines, STOP_LIMIT)
    time.sleep(0.5)
    code = end(p, exe, ftrace_stop(exe, p.pid))
    p.drained.wait(STOP_LIMIT)
    skipped = [ln.strip() for ln in lines if ln.startswith("[serve] skipped")]
    want = ["[serve] skipped %s: stopped" % s for s in scenes[1:3]]
    paths = began and code == 75 and skipped == want
    print("  stop   a stop with two paths queued behind a long frame (render begun %s): exit %s, %d of 2 said "
          "skipped   %s" % (began, code, len(skipped), "ok" if paths else "FAIL"))

    # Ctrl-Break at an idle server (a console's, or a driver's GenerateConsoleCtrlEvent to its own process group):
    # a clean stop, as Ctrl-C's, not the default action's kill.
    brk = True
    if os.name == "nt":
        p, lines = serve(exe, ["-stop-exit", "75"], flags=subprocess.CREATE_NEW_PROCESS_GROUP)
        time.sleep(0.5)
        try:
            p.send_signal(signal.CTRL_BREAK_EVENT)
            sent = True
        except OSError as e:
            sent = False
            print("  stop   Ctrl-Break: cannot send one here (%s); skipped" % e)
        code = end(p, exe)
        p.drained.wait(STOP_LIMIT)
        if sent:
            shut = any(ln.startswith("[serve] shutdown") for ln in lines)
            brk = code == 75 and shut
            print("  stop   Ctrl-Break at an idle -serve: exit %s, shut down %s   %s"
                  % (code, shut, "ok" if brk else "FAIL"))
    return good and idle and between and queued and paths and brk


def queue_case(exe, out, scenes, label, long_first):
    """Three requests written at once, stdin left open, each required answered within STOP_LIMIT s (a request held
    back until more input came would never be) and rendered. With `long_first` the first carries some 200 KB of
    repeated -no-meter flags ahead of its -in and -o, more than the server reads at once (64 KB), so it must be
    joined whole across its reads; without, all three are short, so they arrive in one read and two of them wait in
    whatever buffer the server reads through."""
    status = os.path.join(out, "queue_%s_status.txt" % label)
    if os.path.exists(status):
        os.remove(status)
    pngs = [os.path.join(out, "queue_%s%d.png" % (label, k)) for k in range(3)]
    for q in pngs:
        clear(q)
    p, _ = serve(exe, ["-serve-status", status, "-mode", "R", "-device", "cpu", "-spp", "1"] + EXTRA)
    reqs = [(["-no-meter"] * 20000 if long_first and k == 0 else []) + ["-in", scenes[k], "-o", pngs[k]]
            for k in range(3)]
    p.stdin.write("".join("frame" + TAB + TAB.join(r) + NL for r in reqs))
    p.stdin.flush()
    got = status_lines(status, 3, STOP_LIMIT)
    p.stdin.close()
    code = end(p, exe)
    want = [("0", "0", scenes[k]) for k in range(3)]
    good = got == want and code == 0 and all(os.path.exists(q) for q in pngs)
    print("  queue  three requests in one write, the first %d bytes long: %d of 3 answered, exit %s   %s"
          % (len(TAB.join(reqs[0])), len(got), code, "ok" if good else "FAIL"))
    if not good:
        print("         answers: %r" % (got,))
    return good


def check_queue(exe, out, scenes):
    """Requests that arrive together, stdin left open: short ones, each answered without waiting for more input; and
    a line longer than any fixed read buffer, which arrives whole."""
    return queue_case(exe, out, scenes, "short", False) & queue_case(exe, out, scenes, "long", True)


def live_windows(pid, limit):
    """The live preview windows (class FtraceLiveWindow) of process `pid`, waited for up to `limit` s: [] where none
    appears -- a session with no desktop to make one on."""
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        name = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(hwnd, name, 64)
        if owner.value == pid and name.value == "FtraceLiveWindow":
            found.append(hwnd)
        return True

    end = time.perf_counter() + limit
    while time.perf_counter() < end:
        del found[:]
        user32.EnumWindows(each, 0)
        if found:
            return list(found)
        time.sleep(0.2)
    return []


def check_window(exe, out, scenes):
    """A -serve whose live window is closed during a long frame, two requests queued behind it: the frame stops, both
    queued requests are answered as stopped (a closed window is a stop), and the process ends with -stop-exit's code."""
    if os.name != "nt":
        print("  window not Windows: skipped")
        return True
    status = os.path.join(out, "window_status.txt")
    if os.path.exists(status):
        os.remove(status)
    pngs = [os.path.join(out, "window%d.png" % k) for k in range(3)]
    for q in pngs:
        clear(q)
    common = ["-mode", "R", "-device", "cpu", "-spp", "1000000", "-window-min"] + EXTRA
    p, lines = serve(exe, ["-serve-status", status] + common)
    reqs = [["-in", scenes[k], "-o", pngs[k]] + (["-spp", "1"] if k else []) for k in range(3)]
    p.stdin.write("".join("frame" + TAB + TAB.join(r) + NL for r in reqs))
    p.stdin.flush()
    began = rendering(lines, STOP_LIMIT)
    wins = live_windows(p.pid, STOP_LIMIT)
    if not wins:
        end(p, exe, ftrace_stop(exe, p.pid))
        print("  window no live window appeared (no desktop here?): skipped")
        return True
    import ctypes
    for w in wins:
        ctypes.WinDLL("user32").PostMessageW(w, 0x0010, 0, 0)   # WM_CLOSE
    code = end(p, exe)
    got = status_lines(status, 3, 0)
    want = [("75", "1", scenes[k]) for k in range(3)]
    good = began and code == 75 and got == want and not any(os.path.exists(q) for q in pngs[1:])
    print("  window closed during a long frame (render begun %s), two requests queued: exit %s, answers %s   %s"
          % (began, code, got, "ok" if good else "FAIL"))
    return good


def check_cache(exe, out):
    """The frame cache (framecache.h). Its contract without a scene (`-checkframecache`: copies that share nothing,
    hits by content, eviction, FTRACE_CACHE_VERIFY's report). Then frames of the box scene, its glass sphere in an
    included file and a bead small enough that the near data is made, rendered by one -serve with FTRACE_LOADSTATS
    on -- f0 fresh, f1 only a colour changed (the
    include, the world BVH and the near data all taken from f0's load), f2 the diffuse sphere moved (the include
    taken, the BVH and near data made again), f3 f1's geometry again (made again: f2's load dropped what it did not
    use) -- each frame byte-identical to its own process, the hits and misses as stated, the include's unread
    nested key warned of in every frame (the cache keeps a parse as parsed, before a load reads it); the same under
    FTRACE_CACHE_VERIFY=1, every hit made again and found the same; and with `-frame-cache off`, no cache. Last,
    -frame-cache refused in a frame's own arguments (the frame answered with exit 2) and in a run with no -serve."""
    rc, text = run(exe, ["-checkframecache"])
    ok = rc == 0 and "[checkframecache] PASS" in text
    print("  cache  -checkframecache   %s" % ("ok" if ok else "FAIL" + NL + text[-1500:]))
    inc = os.path.join(out, "cache_inc.ftsl")
    with open(inc, "w", encoding="utf-8", newline="") as f:
        f.write('material "incmat" {' + NL + "    type layered" + NL + "    ior 1.5" + NL +
                "    coat { roughness 0.05  bogus_nested 1 }" + NL + '    layer "white" 1.0' + NL + "}" + NL +
                "sphere { center 0.72 0.15 0.35  radius 0.12  material glass }" + NL)
    glass = "sphere {{ center 0.72 0.15 0.35  radius 0.12  material glass }}" + NL
    assert SCENE.count(glass) == 1, "boxscene's glass sphere changed: rebuild this case"
    # A bead under 1000 eps across, a small feature: the near data is made (and cached) only where there is one.
    template = SCENE.replace(glass, 'include "cache_inc.ftsl"' + NL +
                             "sphere {{ center 0.2 0.0006 0.8  radius 0.0005  material white }}" + NL)
    frames = [dict(x=0.3, r=0.2, g=0.6, b=0.3), dict(x=0.3, r=0.7, g=0.2, b=0.3), dict(x=0.5, r=0.7, g=0.2, b=0.3),
              dict(x=0.3, r=0.2, g=0.6, b=0.3)]
    want_hits = [(0, 3), (3, 0), (1, 2), (1, 2)]   # (hits, misses) a frame
    scenes = []
    for k, v in enumerate(frames):
        p = os.path.join(out, "cache%d.ftsl" % k)
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(template.format(**v))
        scenes.append(p)
    common = ["-mode", "R", "-device", "cpu", "-spp", "4"] + EXTRA
    outs = {}
    runs = (("on", [], {}), ("verify", [], {"FTRACE_CACHE_VERIFY": "1"}), ("off", ["-frame-cache", "off"], {}))
    for label, extra, env in runs:
        status = os.path.join(out, "cache_%s_status.txt" % label)
        if os.path.exists(status):
            os.remove(status)
        pngs = [os.path.join(out, "cache_%s%d.png" % (label, k)) for k in range(len(scenes))]
        for q in pngs:
            clear(q)
        reqs = os.path.join(out, "cache_%s_requests.txt" % label)
        with open(reqs, "w", encoding="utf-8", newline="") as f:
            f.write("".join("frame" + TAB + TAB.join(["-in", s, "-o", q]) + NL for s, q in zip(scenes, pngs)))
        run_env = {k: v for k, v in os.environ.items() if k != "FTRACE_CACHE_VERIFY"}   # each run's own
        run_env.update(FTRACE_LOADSTATS="1", **env)
        with open(reqs, "rb") as fin:
            code, text = bounded([exe, "-serve", "-serve-status", status] + common + extra, fin, env=run_env)
        got = [tuple(int(n) for n in m) for m in re.findall(r"frame cache: (\d+) hit\(s\), (\d+) miss\(es\)", text)]
        outs[label] = pngs
        if code != 0:
            ok = False
            print("  cache  -serve (frame cache %s) exit %s   FAIL" % (label, code))
        warned = text.count("unknown key 'bogus_nested'")
        good = warned == len(scenes)
        ok &= good
        print("  cache  frame cache %s: the include's unread nested key warned %d time(s) in %d frames   %s"
              % (label, warned, len(scenes), "ok" if good else "FAIL"))
        if label == "off":
            if got:
                ok = False
                print("  cache  -frame-cache off still reports a cache: %s   FAIL" % got)
            continue
        good = got == want_hits
        ok &= good
        print("  cache  frame cache %s: hits and misses a frame %s (want %s)   %s"
              % (label, got, want_hits, "ok" if good else "FAIL"))
        if label == "verify":
            checked = [tuple(int(n) for n in m) for m in re.findall(r"verified (\d+) hit\(s\), (\d+) FAILED", text)]
            want = [(h, 0) for h, _ in want_hits]
            good = checked == want and "VERIFY FAILED" not in text
            ok &= good
            print("  cache  FTRACE_CACHE_VERIFY: (hits made again, differing) a frame %s (want %s)   %s"
                  % (checked, want, "ok" if good else "FAIL"))
    sep = [os.path.join(out, "cache_sep%d.png" % k) for k in range(len(scenes))]
    for s, q in zip(scenes, sep):
        clear(q)
        rc, text = run(exe, common + ["-in", s, "-o", q])
        if rc != 0:
            ok = False
            print("  cache  a frame's own process failed (exit %d):%s%s" % (rc, NL, text[-400:]))
    for label, _, _ in runs:
        same = [same_pfm(a, b) for a, b in zip(outs[label], sep)]
        good = all(same)
        ok &= good
        print("  cache  frame cache %s: frames identical to their own processes' %s   %s"
              % (label, " ".join("yes" if s else "NO" for s in same), "ok" if good else "FAIL"))

    # -frame-cache where it would do nothing: in a frame's own arguments (the cache is the server's) the frame is
    # refused, exit 2 in the status file; in a run that is no -serve, the run.
    status = os.path.join(out, "cache_flag_status.txt")
    if os.path.exists(status):
        os.remove(status)
    reqs = os.path.join(out, "cache_flag_requests.txt")
    with open(reqs, "w", encoding="utf-8", newline="") as f:
        f.write("frame" + TAB + TAB.join(["-in", scenes[0], "-o", os.path.join(out, "cache_flag.png"),
                                          "-frame-cache", "off"]) + NL)
    with open(reqs, "rb") as fin:
        code, text = bounded([exe, "-serve", "-serve-status", status] + common, fin)
    answers = status_lines(status, 1, 1.0)
    # The server's exit code is its last frame's: the refused frame's 2.
    good = code == 2 and [a[0] for a in answers] == ["2"] and "-frame-cache is the server's" in text
    ok &= good
    print("  cache  a frame's own -frame-cache: answered %s, exit %s   %s"
          % ([a[0] for a in answers], code, "ok" if good else "FAIL"))
    rc, text = run(exe, common + ["-in", scenes[0], "-o", os.path.join(out, "cache_flag.png"), "-frame-cache", "off"])
    good = rc == 2 and "is -serve's" in text
    ok &= good
    print("  cache  -frame-cache with no -serve: exit %d   %s" % (rc, "ok" if good else "FAIL"))
    return ok


def check_eof(exe, out, scenes):
    """A -serve whose stdin is the NUL device (a driver's DEVNULL): its initial frame rendered, it ends at once. Then
    DOS's end-of-file mark (^Z): in a request file, and on an open pipe with no newline after it."""
    png = os.path.join(out, "eof.png")
    clear(png)
    t0 = time.perf_counter()
    code, text = bounded([exe, "-serve", "-in", scenes[0], "-o", png, "-mode", "R", "-device", "cpu", "-spp", "1"]
                         + EXTRA, subprocess.DEVNULL)
    took = time.perf_counter() - t0
    good = code == 0 and took < STOP_LIMIT and "[serve] shutdown" in text and os.path.exists(png)
    print("  eof    stdin the NUL device: exit %s in %.1f s, shut down %s   %s"
          % (code, took, "[serve] shutdown" in text, "ok" if good else "FAIL"))

    # ^Z with no newline after it, the pipe left open: the request before the mark is rendered and the input ends
    # there, without waiting for the writer to close it.
    p, lines = serve(exe, ["-in", scenes[0], "-o", png, "-mode", "R", "-device", "cpu", "-spp", "1"] + EXTRA)
    p.stdin.write(scenes[1] + chr(26))
    p.stdin.flush()
    code = end(p, exe)   # its own end, the pipe still open; else EOF and a stop
    p.drained.wait(STOP_LIMIT)
    dones = [ln.strip() for ln in lines if ln.startswith("[serve] done")]
    open_z = code == 0 and dones == ["[serve] done " + s for s in scenes[:2]]
    good &= open_z
    print("  eof    ^Z with no newline, the pipe left open: exit %s, %d request(s) rendered of 2   %s"
          % (code, len(dones), "ok" if open_z else "FAIL"))

    # A request file with DOS's end-of-file mark (`copy /a` writes one) and a stray line after it: the requests
    # before the mark are rendered, and the input ends there -- the mark on a line of its own, and at the end of
    # the last line, where `copy /a` leaves it when that line had no newline.
    ctrl_z = True
    for label, body in (("on its own line", scenes[1] + NL + chr(26) + NL),
                        ("ending the last line", scenes[1] + chr(26))):
        reqs = os.path.join(out, "eof_requests.txt")
        with open(reqs, "w", encoding="utf-8", newline="") as f:
            f.write(body + os.path.join(out, "no_such_scene.ftsl") + NL)
        with open(reqs, "rb") as fin:
            code, text = bounded([exe, "-serve", "-in", scenes[0], "-o", png, "-mode", "R", "-device", "cpu",
                                  "-spp", "1"] + EXTRA, fin)
        dones = [ln.strip() for ln in text.splitlines() if ln.startswith("[serve] done")]
        ok = code == 0 and dones == ["[serve] done " + s for s in scenes[:2]]
        ctrl_z &= ok
        print("  eof    a request file with ^Z %s, a line after it: exit %s, %d request(s) rendered of 2 before "
              "it, the line after %s   %s" % (label, code, len(dones), "taken" if len(dones) > 2 else "left",
                                              "ok" if ok else "FAIL"))
    return good and ctrl_z


def check_channel(exe, out, scenes):
    """A -serve's stop-channel .run: idle before any frame, `out -` (no output, and the cleaner, tools/clean_outputs.py,
    protects no directory for it -- the repo root least of all); after a frame with its own -o, waiting again, still
    naming that output, which the cleaner keeps (a resumed shot's checkpoints there are not taken between frames)."""
    import clean_outputs
    status = os.path.join(out, "channel_status.txt")
    if os.path.exists(status):
        os.remove(status)
    png = os.path.join(out, "channel.png")
    clear(png)
    p, _ = serve(exe, ["-serve-status", status, "-mode", "R", "-device", "cpu", "-spp", "1"] + EXTRA)
    time.sleep(0.5)
    run_file = os.path.join(clean_outputs.stop_channel_dir(), "%d.run" % p.pid)

    def look():
        lines = open(run_file, encoding="utf-8").read().splitlines() if os.path.exists(run_file) else []
        return lines, clean_outputs.live_output_dirs()

    before, dirs0 = look()
    p.stdin.write("frame" + TAB + TAB.join(["-in", scenes[0], "-o", png]) + NL)
    p.stdin.flush()
    status_lines(status, 1, STOP_LIMIT)
    time.sleep(0.3)
    after, dirs1 = look()
    p.stdin.close()
    code = end(p, exe)
    root = os.path.normcase(ROOT)
    here = os.path.normcase(os.path.dirname(os.path.abspath(png)))
    named = len(after) == 3 and after[2].startswith("out ") and \
        os.path.normcase(os.path.normpath(after[2][4:])) == os.path.normcase(os.path.abspath(png))
    good = (len(before) == 3 and before[2] == "out -" and root not in dirs0 and
            after[:1] == ["-serve -> (waiting for a request)"] and named and here in dirs1 and root not in dirs1 and
            code == 0)
    print("  channel before a frame %r; after one, waiting, %r; the cleaner keeps its directory %s, the repo "
          "root %s; exit %s   %s" % (before[2:], after[2:], here in dirs1, root in dirs0 or root in dirs1, code,
                                    "ok" if good else "FAIL"))
    return good

def main():
    ap = argparse.ArgumentParser(description=__doc__.split(NL)[0])
    ap.add_argument("--out", default=os.path.join(ROOT, "png", "check_serve_shot"))
    ap.add_argument("--exe", default=os.path.join(ROOT, "ftrace.exe"))
    ap.add_argument("--only", default="", help="the parts to run, comma-separated: " + ", ".join(PARTS))
    a = ap.parse_args()
    parts = {s.strip() for s in a.only.split(",") if s.strip()} or set(PARTS)
    if parts - set(PARTS):
        ap.error("no such part: " + ", ".join(sorted(parts - set(PARTS))))
    exe = os.path.abspath(a.exe)
    os.makedirs(a.out, exist_ok=True)
    scenes = frame_scenes(a.out)
    ok = True
    if parts & {"frames", "loom"}:
        print("frames:")
        r_cpu = None
        for label, flags, budget in CONFIGS:
            if "frames" not in parts and label != "R_cpu":
                continue
            good, sep, common, amount = check_frames(exe, a.out, scenes, label, flags, budget)
            ok &= good
            if label == "R_cpu":
                r_cpu = (sep, common, budget, amount)
        if "loom" in parts:
            ok &= check_loom(exe, a.out, scenes, *r_cpu)
    if "queue" in parts:
        ok &= check_queue(exe, a.out, scenes)
    if "cache" in parts:
        ok &= check_cache(exe, a.out)
    if "eof" in parts:
        ok &= check_eof(exe, a.out, scenes)
    if "channel" in parts:
        ok &= check_channel(exe, a.out, scenes)
    if "stop" in parts:
        ok &= check_stop(exe, a.out, scenes)
    if "window" in parts:
        ok &= check_window(exe, a.out, scenes)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
