"""
Loom drivers / IO — turn an animated :class:`~loom.scene.Scene` into a frame
range of ``.ftsl`` files, render each with ftrace, and assemble a seamless loop.

Design notes:
- Loom animates *geometry*, which ftrace cannot do internally (its own animation
  is a moving *camera* via ``camera_curve``), so we emit one scene per frame and
  render them in one ftrace process (``-serve``'s frame requests, :class:`_ShotServer`),
  or one a frame (``render_range(..., one_process=False)``).
- Per the project render rules every ftrace call passes ``-window`` (a live,
  watchable preview) plus a crash-safe ``-interval`` and ``-checkpoint``.  We do
  NOT pass ``-keepwindow`` on a batch (it blocks until the user closes the
  window, which would stall a multi-frame loop); the per-frame window flashing by
  *is* the animation preview.  A single still (``render_still``) does hold.
- When you launch these from a shell, run ftrace in the interactive Console
  session (Claude: ``dangerouslyDisableSandbox: true``) or the GDI window is
  created invisibly.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from .signals.core import Clock, Cache
from .scene import Scene
from .ftsl_emit import Motion


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def find_ftrace() -> Path:
    """The repo-root ftrace.exe, which build.bat installs after every build; else the newest
    build*/bin/ftrace.exe. A fixed list of build directories goes stale whenever build.bat moves
    to a new one, and then silently renders with an old binary."""
    root = repo_root()
    if (root / "ftrace.exe").is_file():
        return root / "ftrace.exe"
    cands = [p for p in root.glob("build*/bin/ftrace.exe") if p.is_file()]
    if not cands:
        raise FileNotFoundError("ftrace.exe not found; build the renderer first (build.bat)")
    return max(cands, key=lambda p: p.stat().st_mtime)


def default_outdir(name: str) -> Path:
    return repo_root() / "png" / name


def _budget_args(noise: Optional[float], time_s: Optional[float],
                 n: Optional[int]) -> List[str]:
    if noise is not None:
        return ["-noise", f"{noise:g}"]
    if time_s is not None:
        return ["-time", f"{time_s:g}"]
    if n is not None:
        return ["-n", str(int(n))]
    return ["-noise", "3"]  # sensible default: stop at 3% graininess


# The ftrace flags that set a render's budget themselves: given one, a caller that chose no
# budget of its own gets none added (render_range's `-noise 3` default would ride beside it).
_BUDGET_FLAGS = {"-spp", "-noise", "-time", "-n", "-forever"}


# ---------------------------------------------------------------------------
# Telling a finished frame from an interrupted one
# ---------------------------------------------------------------------------
# ftrace writes the output PNG at EVERY `-interval` tick, not just at the end — that is
# the whole point of the crash-safety rule.  So "the PNG exists" says nothing about
# whether the frame converged, and a `skip_existing` resume that trusts it will silently
# adopt a frame that was interrupted at 1 of 8 spp.  In a loop that is a visible noise
# pop, and it is invisible in the logs because the resume cheerfully prints "skipping".
# (Observed for real: a render killed by memory pressure at frame 244 left a 3-spp frame
# that the next run skipped.)
#
# The `-checkpoint` sidecar is the honest record.  Its header is packed little-endian:
#
#     magic "FTBUF01\n" (8)  resX (i32)  resY (i32)  mode (i32)  N (i64)  ...
#
# and for a deterministic `-spp` render `N` is the accumulated sample count
# (`src/main.cpp` ~4099 prints it as "holds %lld spp").  So a frame is finished iff its
# sidecar reports at least the requested spp.
_FTBUF_MAGIC = b"FTBUF01\n"


def checkpoint_spp(png: os.PathLike) -> Optional[int]:
    """Samples-per-pixel recorded in ``png``'s ``.ftbuf`` sidecar, or ``None``.

    ``None`` means "cannot tell" — no sidecar, or one that is truncated or not a
    checkpoint at all — and callers must treat that as *not known to be finished*
    rather than assuming either answer.
    """
    fb = Path(str(png) + ".ftbuf")
    try:
        with open(fb, "rb") as f:
            head = f.read(28)
    except OSError:
        return None
    if len(head) < 28 or head[:8] != _FTBUF_MAGIC:
        return None
    return int.from_bytes(head[20:28], "little", signed=True)


def _target_spp(extra_args: Sequence[str]) -> Optional[int]:
    """The spp a finished frame must reach, read off the caller's own ``-spp``.

    ``None`` when the budget is not spp-based (``-noise`` / ``-time`` have no fixed
    target), in which case completeness cannot be checked and we say so out loud.
    """
    a = list(extra_args)
    if "-spp" not in a:
        return None
    try:
        return int(a[a.index("-spp") + 1])
    except (IndexError, ValueError):
        return None


def _flag(a: str) -> str:
    """A command-line token as ftrace reads it: ``--x`` is ``-x``."""
    return a[1:] if a.startswith("--") and len(a) > 2 else a


def emit_frames(scene: Scene, frames: int, outdir: os.PathLike, name: str,
                *, fps: float = 30.0, loop: bool = True,
                motion: Optional[Motion] = None,
                frame_range: Optional[Tuple[int, int]] = None) -> List[Path]:
    """Emit ``frames`` ``.ftsl`` files; return their paths.

    ``loop=True`` (default) maps frames onto a closed loop (``t=(k % frames)/
    frames``) so frame ``frames`` would equal frame 0 — a seamless cycle.
    ``loop=False`` maps them onto an **open** timeline (``t=k/(frames-1)``,
    endpoints distinct) — a one-shot animation (DESIGN.md §11.6).

    ``motion`` gives each frame motion keys (:meth:`Scene.emit`), for a camera ``shutter``
    to blur. ``frame_range=(first, last)`` (inclusive) emits only those frames of the
    ``frames``-long timeline.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    scene.check_cycles()
    width = max(3, len(str(frames - 1)))
    paths: List[Path] = []
    first, last = frame_range if frame_range is not None else (0, frames - 1)
    if not (0 <= first <= last < frames):
        raise ValueError(f"frame_range {frame_range} is outside the {frames}-frame timeline")
    for k in range(first, last + 1):
        clock = Clock.at_frame(k, frames, fps, loop=loop)
        tag = f"{k:0{width}d}"
        text = scene.emit(clock, Cache(), assets_dir=outdir, tag=tag, motion=motion)
        p = outdir / f"{name}{k:0{width}d}.ftsl"
        p.write_text(text, encoding="utf-8")
        paths.append(p)
    return paths


def render_range(scene: Scene, frames: int, *, name: str = "loom",
                 outdir: Optional[os.PathLike] = None, fps: float = 30.0,
                 window: bool = True, interval: float = 5.0,
                 noise: Optional[float] = None, time_s: Optional[float] = None,
                 n: Optional[int] = None, loop: bool = True,
                 skip_existing: bool = False, retries: int = 2,
                 stabilize: bool = True, motion: Optional[Motion] = None,
                 frame_range: Optional[Tuple[int, int]] = None,
                 ftrace: Optional[os.PathLike] = None,
                 stop_file: Optional[os.PathLike] = None,
                 extra_args: Sequence[str] = (),
                 one_process: bool = True) -> List[Path]:
    """Emit and render a frame range; return the rendered PNG paths.

    ``one_process=True`` (default) renders every frame in one ftrace (``-serve``'s ``frame`` requests:
    :class:`_ShotServer`), which keeps its contexts, compiled programs and live window from frame to frame;
    ``False`` starts a process a frame, as before 0.473.0. The frames are the same either way.

    ``motion`` (a :class:`~loom.ftsl_emit.Motion`) writes each frame with motion keys, so a
    camera given a ``shutter`` renders it motion-blurred — in mode R, the mode that blurs.
    ``frame_range=(first, last)`` renders only those frames (inclusive) of the timeline;
    ``ftrace`` names the binary (default :func:`find_ftrace`). When no budget is given
    (``noise``/``time_s``/``n``) and ``extra_args`` sets one (``-spp``, ``-noise``, …), none
    is added beside it.

    ``stop_file``: when that file appears, the frame being rendered is stopped cleanly
    (``ftrace -stop``: it writes its image and checkpoint) and no further frame starts; the
    frames finished so far are returned. ``python -m loom.shot`` uses it to let
    ``ftrace -stop`` reach a whole shot.

    ``loop=True`` (default) renders a **seamless closed loop**; ``loop=False``
    renders an **open** one-shot timeline with distinct endpoints (§11.6).
    ``noise``/``time_s``/``n`` pick the per-frame stop budget (default: 3% noise).

    ``stabilize=True`` (default) runs :func:`stabilize_exposure` at the end, which
    re-tones the finished frames through one shared auto-exposure anchor.  Without
    it every frame auto-exposes independently and a scene with a moving specular
    highlight flickers — see that function for the measurement.  It costs no
    re-rendering -- it works off each frame's ``-hdr`` PFM, its final linear image, which
    ``-hdr`` (added to ``extra_args`` when they lack it) writes beside the frame -- so it is
    on by default.

    ``skip_existing=True`` resumes a long sequence that was interrupted by a crash
    or a Ctrl-C instead of starting over.  A frame counts as done only when its
    ``-checkpoint`` sidecar reports the full requested spp — **not** merely because
    a PNG is there, since ftrace writes the PNG at every interval tick and an
    interrupted frame would otherwise be adopted at whatever spp it reached.  A
    partial frame is *continued* with ``-resume``, so the samples it already has are
    kept.  When the budget is not spp-based there is no completeness test available,
    so existence is all we have and the fact is logged rather than hidden.

    With ``stabilize``, a finished frame is done only with the ``-hdr`` PFM its PNG was
    developed from beside it (:func:`_hdr_source`): one rendered without it (with an
    ftrace before 0.478.0, or with ``stabilize=False``) is rendered again, since a sequence
    is stabilized whole or not at all.

    ``skip_existing`` still cannot tell a *stale* frame from a fresh one — clear the
    directory when the scene changes.

    ``retries`` re-attempts a frame that exits non-zero (default 2 extra tries).
    A long unattended sequence is exactly where a transient failure — the machine
    briefly running out of commit, say — should cost one frame's time rather than
    the whole run; each attempt resumes from the checkpoint, so nothing is redone.
    A frame that fails every attempt still raises.
    """
    # Absolute: the scenes are written from this process's cwd, and each frame's ftrace runs in
    # the repo root, so a relative directory would name two different places.
    outdir = (Path(outdir) if outdir is not None else default_outdir(name)).resolve()
    ftrace = Path(ftrace) if ftrace is not None else find_ftrace()
    ftsl_paths = emit_frames(scene, frames, outdir, name, fps=fps, loop=loop, motion=motion,
                             frame_range=frame_range)
    stop = Path(stop_file) if stop_file is not None else None
    # A dynamic elastic is simulated through the shot in frame order before any frame renders
    # (ftrace -bake-elastic writes each frame's cache record; the frames read them). Always from
    # the shot's first frame, whatever range renders, since a frame continues the one before it;
    # the bake keeps every record already simulated from exactly its scene, so a rerun costs
    # only the frames from the first that changed (and a scene load each for the rest).
    from .deform import needs_elastic_bake
    if needs_elastic_bake(scene.elements):
        first, last = frame_range if frame_range is not None else (0, frames - 1)
        if first > 0:
            emit_frames(scene, frames, outdir, name, fps=fps, loop=loop, motion=motion,
                        frame_range=(0, first - 1))
        width = max(3, len(str(frames - 1)))
        pattern = (outdir / f"{name}%0{width}d.ftsl").as_posix()
        print(f"[loom] baking the dynamic elastics over frames 0..{last}", flush=True)
        try:
            rc, stopped = _run_frame([str(ftrace), "-bake-elastic", pattern, "0", str(last),
                                      "-stop-exit", str(_STOPPED)], ftrace, stop)
        except KeyboardInterrupt:
            print("[loom] Ctrl-C during the bake: no frame rendered", flush=True)
            raise
        if stopped or rc == _STOPPED:
            print("[loom] stop requested during the bake -- no frame rendered", flush=True)
            return []
        if rc != 0:
            raise RuntimeError("ftrace -bake-elastic failed (see its output above)")
    own = noise is None and time_s is None and n is None
    budget = ([] if own and any(a in _BUDGET_FLAGS for a in extra_args)
              else _budget_args(noise, time_s, n))
    want = _target_spp(extra_args)
    if skip_existing and want is None:
        print("[loom] note: budget is not -spp based, so a resume cannot verify that an "
              "existing frame finished; falling back to existence alone", flush=True)
    # The flags every frame shares, and (per frame) its own: -in, -o, -frame-label, a resume's.
    # -frame-label: each frame is its own scene file, so only this loop knows the frame's place in the sequence;
    # the live window's title shows it. -stop-exit: a frame ended early by -stop or Ctrl-C -- the shot's stop, or a
    # stop aimed at the frame itself -- exits with _STOPPED rather than 0, so it is never taken for done.
    common = ["-interval", f"{interval:g}", "-checkpoint", *budget, "-stop-exit", str(_STOPPED)]
    if window:
        common.append("-window")
    common.extend(extra_args)
    if stabilize and "-hdr" not in (_flag(str(t)) for t in extra_args):
        common.append("-hdr")      # the frames' final linear images, which stabilize_exposure re-tones
    pngs: List[Path] = []
    with (_ShotServer(ftrace, common) if one_process else _FrameProcesses(ftrace, common)) as runner:
        for i, fp in enumerate(ftsl_paths):
            png = fp.with_suffix(".png")
            k = (frame_range[0] if frame_range is not None else 0) + i   # its place on the timeline
            tag = f"[loom] frame {k + 1}/{frames}"
            if stop is not None and stop.exists():
                print(f"{tag}: stop requested -- not starting it", flush=True)
                return pngs
            have = checkpoint_spp(png) if want is not None else None
            # Left by a stop or a Ctrl-C: the frame is not done. An -spp budget does not need it --
            # the checkpoint's own count says whether the frame finished -- but a -noise or -time
            # one has nothing else to go by.
            stopped_mark = Path(str(png) + ".stopped")
            if skip_existing and png.is_file() and png.stat().st_size > 0:
                finished = (have is not None and have >= want) if want is not None else not stopped_mark.exists()
                # A finished frame without the PFM its PNG was developed from cannot be stabilized, and a sequence
                # is stabilized whole or not at all: rendered again, with -hdr.
                lacks = _hdr_source(png)[1] if finished and stabilize else ""
                if finished and not lacks:
                    if stopped_mark.exists():
                        stopped_mark.unlink()
                    print(f"{tag}: {png.name} done, skipping", flush=True)
                    pngs.append(png)
                    continue
                if lacks:
                    print(f"{tag}: {png.name} is finished, but stabilizing needs its -hdr PFM ({lacks}): "
                          f"re-rendering", flush=True)
                else:
                    print(f"{tag}: {png.name} is INCOMPLETE "
                          f"({'no checkpoint' if have is None else f'{have}/{want} spp'}), "
                          f"re-rendering", flush=True)
            own0 = ["-in", str(fp), "-o", str(png), "-frame-label", f"frame {k + 1}/{frames}"]
            for attempt in range(retries + 1):
                # Continue from whatever the sidecar holds rather than discarding it.  A
                # mismatched (stale-scene) checkpoint is rejected by ftrace's own identity
                # guard, which restarts the frame and says so, so this is safe to pass
                # whenever a usable sidecar exists.
                #
                # Note `-spp` is ADDITIONAL samples under `-resume`, not a total: resuming a
                # 3-spp frame with `-spp 8` renders it to 11.  So ask for exactly the
                # shortfall, which lands every frame on the same spp -- in modes R, W and D
                # without -radcache the same image as one render of it (every sample's random
                # stream is keyed by its absolute index; tools/check_resume.py), elsewhere
                # another realization of it.
                have_now = checkpoint_spp(png) or 0
                own = list(own0)   # after the common flags, so its -spp is the one taken
                if have_now > 0 and want is not None and have_now < want:
                    own += ["-spp", str(want - have_now), "-resume"]
                elif have_now > 0 and want is None:
                    own.append("-resume")
                print(f"{tag}{f' (attempt {attempt + 1}/{retries + 1})' if attempt else ''}: "
                      f"{runner.describe(own)}", flush=True)
                try:
                    rc, stopped = runner.frame(own, stop)
                except KeyboardInterrupt:
                    stopped_mark.write_text("interrupted before it finished; a rerun resumes it\n",
                                            encoding="utf-8")
                    raise
                if stopped or rc == _STOPPED:
                    stopped_mark.write_text("stopped before it finished; a rerun resumes it\n",
                                            encoding="utf-8")
                    print(f"{tag}: stop requested -- {png.name} keeps what it rendered; "
                          f"no further frames", flush=True)
                    return pngs
                if rc == 0:
                    if stopped_mark.exists():
                        stopped_mark.unlink()
                    break
                runner.failed()   # the retry in a fresh process, whatever this one's failure left behind
                if attempt == retries:
                    raise RuntimeError(f"ftrace failed on {fp} (exit {rc}) after "
                                       f"{retries + 1} attempts")
                print(f"{tag}: exit {rc}, retrying", flush=True)
            pngs.append(png)
    # After the renderer has ended: it would hold its device memory and window beside the re-develops.
    if stabilize:
        stabilize_exposure(pngs, anchor_file=outdir / f"{name}_exposure_anchor.txt", ftrace=ftrace)
    return pngs


# The exit code render_range asks a frame's ftrace to use when it is stopped early (-stop-exit).
_STOPPED = 75


# A -serve server's flags (each with its value), which configure the server for its whole life: ftrace refuses
# them in a run that is no -serve, so a frame's own process is not given them.
SERVER_FLAGS = ("-frame-cache", "-serve-status")


def without_server_flags(args: Sequence[str]) -> List[str]:
    """`args` less every SERVER_FLAGS flag and the value after it."""
    out: List[str] = []
    skip = False
    for a in args:
        if skip:
            skip = False
        elif str(a) in SERVER_FLAGS:
            skip = True
        else:
            out.append(str(a))
    return out


class _FrameProcesses:
    """render_range's frames a process each (``one_process=False``): a frame's ftrace has the shot's common flags
    (less a server's own, :data:`SERVER_FLAGS`) and the frame's own, and is run by :func:`_run_frame`. The same
    interface as :class:`_ShotServer`."""

    def __init__(self, ftrace: Path, common: Sequence[str]):
        self.ftrace, self.common = ftrace, without_server_flags(common)

    def __enter__(self) -> "_FrameProcesses":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def describe(self, args: Sequence[str]) -> str:
        return " ".join([str(self.ftrace), *self.common, *(str(a) for a in args)])

    def frame(self, args: Sequence[str], stop: Optional[Path]) -> Tuple[int, bool]:
        return _run_frame([str(self.ftrace), *self.common, *(str(a) for a in args)], self.ftrace, stop)

    def failed(self) -> None:
        """A frame failed: its retry is a new process anyway."""


class _ShotServer:
    """One ftrace rendering a shot's frames in turn (render_range's ``one_process``): ``ftrace -serve`` with the
    shot's common flags on its command line, each frame's own (``-in``, ``-o``, ``-frame-label``, a resume's
    ``-spp`` and ``-resume``) sent as a ``frame`` request on its stdin, and each frame's end read from the
    ``-serve-status`` file it appends to (a temp file of its own, removed when it ends). Its output is the
    console's, as a frame process's was, and it keeps the CUDA and OptiX contexts, the compiled programs and the
    live window from frame to frame. A context manager: it ends with the ``with``.

    Never killed: a stop is ``ftrace -stop`` (the frame writes its image and checkpoint, and the process ends after
    it -- or at once if it is waiting for a request); on Ctrl-C, which the console hands ftrace too, :meth:`frame`
    waits for the frame to end, then ends the process and passes the Ctrl-C on. After a failed frame
    (:meth:`failed`) or a process that died, the next request starts a new one; a process stopped between frames
    answers the next request as stopped instead, as a frame process would have."""

    _POLL = 0.02   # seconds between looks at the status file: a frame's end is seen within it

    def __init__(self, ftrace: Path, common: Sequence[str]):
        self.ftrace, self.common = ftrace, list(common)
        fd, path = tempfile.mkstemp(prefix="ftrace_serve_", suffix=".txt")
        os.close(fd)
        self.status = Path(path)
        self.p: Optional[subprocess.Popen] = None
        self.read_to = 0   # the status file's bytes already read (whole lines)

    def __enter__(self) -> "_ShotServer":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        try:
            self.status.unlink()
        except OSError:
            pass
        return False

    def describe(self, args: Sequence[str]) -> str:
        return "frame " + " ".join(str(a) for a in args)

    def _start(self) -> None:
        """A new server. Its own -serve-status and -stop-exit last, so that they win whatever the common flags say
        (the server takes the last of each): the status file is the one :meth:`frame` reads, and a stop ends it
        with _STOPPED, the code :meth:`frame` tells a stop from a death by."""
        self.status.write_text("", encoding="utf-8")
        self.read_to = 0
        self.p = subprocess.Popen([str(self.ftrace), "-serve", *self.common, "-serve-status", str(self.status),
                                   "-stop-exit", str(_STOPPED)],
                                  cwd=str(repo_root()), stdin=subprocess.PIPE, text=True, encoding="utf-8",
                                  errors="replace")

    def _ended(self) -> int:
        """The server, which has ended, let go: its exit code."""
        rc = self.p.wait()
        try:
            self.p.stdin.close()
        except (OSError, ValueError):   # the pipe is broken, or already closed
            pass
        self.p = None
        return rc

    def _send(self, args: Sequence[str]) -> Optional[int]:
        """Write the frame's request: None, or the exit code of a server found to have ended (between frames, or
        as the request went), which is then let go."""
        if self.p.poll() is not None:
            return self._ended()
        try:
            self.p.stdin.write("frame\t" + "\t".join(str(a) for a in args) + "\n")
            self.p.stdin.flush()
        except OSError:   # it ended after the poll above
            return self._ended()
        return None

    def _status(self) -> Optional[Tuple[int, bool]]:
        """The next frame's (exit code, stopped) once its line is whole in the status file, else None. Reads only
        what the file gained since the last whole line."""
        try:
            with open(self.status, "rb") as f:
                f.seek(self.read_to)
                new = f.read()
        except OSError:
            return None
        end = new.find(b"\n")
        if end < 0:
            return None
        self.read_to += end + 1
        rc, stopped, _ = new[:end].decode("utf-8").split("\t", 2)
        return int(rc), stopped == "1"

    def frame(self, args: Sequence[str], stop: Optional[Path]) -> Tuple[int, bool]:
        """Render one frame with its own ``args``; (exit code, whether it was stopped), as :func:`_run_frame`."""
        if self.p is not None:
            # A server that ended between frames: a stop (`ftrace -stop` on it) is the shot's, not a cue to start
            # another; any other end is a death, and the frame gets a new server.
            if self._send(args) == _STOPPED:
                return _STOPPED, True
        if self.p is None:
            self._start()
            rc = self._send(args)
            if rc is not None:   # a new server that ended at once
                return (rc if rc != 0 else 1), rc == _STOPPED
        stop_sent = False
        try:
            while True:
                got = self._status()
                if got is not None:
                    return got[0], got[1] or stop_sent
                if self.p.poll() is not None:   # it ended: its last word may still be in the file
                    got = self._status()
                    rc = self.p.returncode
                    self.p = None
                    if got is not None:
                        return got[0], got[1] or stop_sent
                    return (rc if rc != 0 else 1), stop_sent or rc == _STOPPED
                if stop is not None and stop.exists() and not stop_sent:
                    subprocess.run([str(self.ftrace), "-stop", str(self.p.pid)], cwd=str(repo_root()))
                    stop_sent = True
                time.sleep(self._POLL)
        except KeyboardInterrupt:
            print("[loom] Ctrl-C: waiting for ftrace to write its image and checkpoint", flush=True)
            while True:
                try:
                    while self._status() is None and self.p is not None and self.p.poll() is None:
                        time.sleep(self._POLL)
                    break
                except KeyboardInterrupt:
                    continue
            self.close()
            raise

    def failed(self) -> None:
        """A frame failed (not stopped): the process is ended, so a retry starts afresh."""
        self.close()

    def close(self) -> None:
        """Ends the process once its frame is done (EOF on its stdin), and waits for it."""
        if self.p is None:
            return
        try:
            if self.p.poll() is None:
                self.p.stdin.write("quit\n")
            self.p.stdin.close()
        except (OSError, ValueError):   # a broken pipe, or a stdin a first close() already closed
            pass
        while True:
            try:
                self.p.wait()
                break
            except KeyboardInterrupt:   # never leave it mid-checkpoint
                continue
        self.p = None


def _run_frame(cmd: Sequence[str], ftrace: Path,
               stop: Optional[Path]) -> Tuple[int, bool]:
    """Run one frame's ftrace (or the shot's elastic bake) and wait for it; returns (exit code,
    whether it was stopped). It runs in the repo root, as every frame does, so a relative path
    in a scene names the same file for each.

    It is never killed. When ``stop`` appears it is asked to stop cleanly (``ftrace -stop``:
    it writes its image and checkpoint, then exits). On Ctrl-C -- which the console hands
    ftrace too, and which it answers the same way -- this waits for it to finish rather than
    letting :func:`subprocess.run` terminate it a quarter second later, mid-way through its
    CUDA teardown and checkpoint, then passes the Ctrl-C on (the caller marks the frame).
    """
    p = subprocess.Popen(list(cmd), cwd=str(repo_root()))
    try:
        while True:
            try:
                return p.wait(timeout=0.25), False
            except subprocess.TimeoutExpired:
                pass
            if stop is not None and stop.exists():
                subprocess.run([str(ftrace), "-stop", str(p.pid)], cwd=str(repo_root()))
                return p.wait(), True
    except KeyboardInterrupt:
        print("[loom] Ctrl-C: waiting for ftrace to write its image and checkpoint", flush=True)
        while True:
            try:
                p.wait()
                break
            except KeyboardInterrupt:
                continue
        raise


class _Warnings:
    """What the ``-topng`` runs of :func:`stabilize_exposure` say on stderr -- ftrace's warnings and errors (a tone
    note it cannot read, say) -- printed as they come, each once: a line that differs between frames only by the
    frame's own paths is the same warning, and the frames that said it are counted and summed up at the end
    (:meth:`close`). Printed even under ``quiet``: they say a frame on disk is not what the caller expects."""

    def __init__(self) -> None:
        self.frames: dict = {}       # a warning, its frame paths masked -> the frames that said it

    def add(self, png: Path, stderr: str, paths: Sequence[os.PathLike] = ()) -> None:
        """``stderr`` of a ``-topng`` of the frame ``png``; ``paths``, the run's other paths of its own (a scratch
        image) to mask beside the frame's."""
        own = sorted({str(p) for p in (*paths, png.with_suffix(".pfm"), png, png.with_suffix(""))},
                     key=len, reverse=True)      # the longest first: a frame's stem is a prefix of its paths
        for line in (stderr or "").splitlines():
            line = line.rstrip()
            if not line:
                continue
            key = line
            for p in own:
                key = key.replace(p, "<frame>")
            said = self.frames.setdefault(key, set())
            if not said:
                print(f"[loom] exposure: {png.name}: {line}", flush=True)
            said.add(png)

    def close(self) -> None:
        for key, said in self.frames.items():
            if len(said) > 1:
                print(f"[loom] exposure: ... and {len(said) - 1} more frame(s) said the same: {key}", flush=True)


def _run_ftrace(cmd: Sequence[str]) -> subprocess.CompletedProcess:
    """Run an ftrace utility command (a ``-topng``) to its end in the repo root, its output captured and read as the
    UTF-8 ftrace writes it -- a byte that is not UTF-8 replaced, never an error that ends the caller."""
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          cwd=str(repo_root()))


def _tone_note(pfm: os.PathLike) -> Optional[dict]:
    """The tone note ftrace writes beside a ``-hdr`` PFM (``<stem>.tone.txt``; main.cpp writeToneNote), as a dict of
    its ``key value`` lines (strings, ``#`` starting a comment), or ``None`` when there is none. Among its keys:
    ``absolute`` (1: a fixed sensor gain, no auto-exposure), ``gain`` (a fixed multiplier), ``anchor`` (the level a
    lock developed the image at) and ``image`` (0.478.0: the SHA-256 of the image file it was developed into)."""
    try:
        text = Path(pfm).with_suffix(".tone.txt").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    note = {}
    for line in text.splitlines():
        words = line.split("#", 1)[0].split()
        if len(words) >= 2:
            note[words[0]] = words[1]
    return note


def _note_number(note: dict, key: str) -> float:
    """``key``'s number in a tone note, 0 when it has none (ftrace writes a default key only where it is not 0)."""
    try:
        return float(note.get(key, 0))
    except ValueError:
        return 0.0


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _hdr_source(png: os.PathLike) -> Tuple[Optional[Path], str]:
    """The ``-hdr`` PFM a frame's image was developed from: ``(its path, "")`` when the PFM beside ``png`` belongs to
    it -- the tone note beside the PFM records the SHA-256 of the very image file on disk (0.478.0) -- else
    ``(None, why not)``. A PFM that does not belong is an earlier render's: a later render without ``-hdr`` (or
    ``-topng`` of a checkpoint) wrote the image and left the PFM, and re-toning it would put that older image in the
    frame's place."""
    png = Path(png)
    pfm = png.with_suffix(".pfm")
    if not pfm.is_file():
        return None, "no -hdr PFM beside it"
    try:
        note = _tone_note(pfm)
    except OSError as e:
        return None, f"its PFM's tone note cannot be read ({e})"
    if note is None:
        return None, "its PFM has no tone note (a render before 0.477.0)"
    if "image" not in note:
        return None, "its PFM's tone note does not say which image it describes (a render before 0.478.0)"
    try:
        have = _sha256(png)
    except FileNotFoundError:
        return None, "the frame's image is missing"
    except OSError as e:
        return None, f"its image cannot be read ({e})"
    if have != note["image"].lower():
        return None, ("it is not the image its PFM's tone note describes: something wrote it since (a render "
                      "without -hdr, say), so the PFM is an older image")
    return pfm, ""


def _frame_list(pngs: Sequence[Path], most: int = 6) -> str:
    """Frames by name, the first ``most`` of them and how many more."""
    names = [p.name for p in pngs]
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def _frame_level(ftrace: Path, pfm: Path, png: Path, warnings: _Warnings) -> Tuple[str, Optional[float]]:
    """Meter one frame from its ``-hdr`` PFM: the auto-exposure level its image asks for, by ftrace's own
    auto-exposure (``-topng <pfm> <scratch ppm> -exposure-anchor <scratch file>``, which meters the image and saves
    the level it chose, at full precision, to the file, and fails when it cannot save it). Into a scratch image in a
    temporary directory, deleted at once: the frame's own PNG and note are not touched until the shared level is
    known. A PPM, which is written as it is: the image is not looked at, and a PNG's compression would cost the pass
    half its time (0.25 s against 0.13 s a 1080p frame, measured).

    Returns ``("level", v)``; ``("fixed", None)`` for a frame its tone note says was developed at a fixed exposure --
    absolute exposure (the scene rates its lights in watts or lumens) or a fixed gain -- which reads no level, and is
    not metered; ``("dark", None)`` for one with too little of it lit to ask for a level (under 1 %: ftrace shows such
    a frame at exposure 1 and saves none); ``("failed", None)`` when ``-topng`` failed (its say is in ``warnings``)."""
    note = _tone_note(pfm) or {}
    if _note_number(note, "gain") > 0 or _note_number(note, "absolute") != 0:
        return "fixed", None
    with tempfile.TemporaryDirectory(prefix="loom_meter_") as tmp:
        scratch, level = Path(tmp) / (png.stem + ".ppm"), Path(tmp) / "level.txt"
        r = _run_ftrace([ftrace, "-topng", pfm, scratch, "-exposure-anchor", level])
        text = level.read_text(encoding="utf-8") if level.is_file() else ""
        warnings.add(png, r.stderr, (scratch, level, tmp))
    if r.returncode != 0:
        return "failed", None
    try:
        v = float(text.split()[0])
    except (IndexError, ValueError):
        v = 0.0
    if v > 0.0 and math.isfinite(v):
        return "level", v
    return "dark", None


def stabilize_exposure(pngs: Sequence[os.PathLike], *,
                       anchor_file: Optional[os.PathLike] = None,
                       quiet: bool = False,
                       ftrace: Optional[os.PathLike] = None) -> Optional[float]:
    """Re-tone a rendered sequence through ONE shared auto-exposure anchor.

    A loom sequence is rendered one ftrace process per frame, so every frame picks its
    own auto-exposure — and that anchor is a single order statistic (the 99th luminance
    percentile).  When a scene has a bright, compact specular or emitter population the
    luminance histogram is *bimodal*: ordinary shading in a low mode, the highlight in a
    far brighter one, with almost no mass between them.  As the highlight's **area**
    sweeps across 1% of the frame the p99 rank falls off the cliff from one mode to the
    other and the anchor jumps discontinuously.  Measured on ``png/pastel_jack_ring``:
    up to **42% between adjacent frames**, while every measure of the actual picture
    (the static background, p95, the median) moved less than 2.3% over the same step.
    Each frame is individually defensible; the assembled movie visibly flickers.

    The fix is one anchor for the whole sequence, and it costs no re-rendering: each
    frame's ``-hdr`` PFM is its final linear image -- denoised, its directly seen sky in it,
    before any exposure -- so only the tone map has to be redone, with no denoiser run again.
    Two cheap passes over the PFMs, both through ftrace (``-topng`` of a PFM, so the arithmetic
    is its own): measure every frame's own level (:func:`_frame_level`), then re-tone each into
    its PNG at the **median** of those, keeping each frame's own exposure compensation, knee and
    absolute flag from its tone note. Each frame is then what a render of it at that level
    writes, to the float precision the PFM keeps (now and then a channel a level apart), and its
    note is rewritten to record the shared level, so it describes the PNG on disk (the PFM,
    unchanged, is not written again): a later ``-topng`` of the PFM, ``-denoise-shot`` or
    ``tools/grade_hdr.py`` with no flags develops the frame as it now is.

    The median specifically, not the first frame's: "first frame wins" is what ftrace's
    ``-exposure-lock`` does *within* one process, but frame 0 of a loop is an arbitrary
    phase of it.  On pastel_jack_ring frame 0 lands at the 93rd percentile of the
    sequence's anchors, so anchoring there would have left the whole movie a full stop
    dark.  The median leaves the typical frame's exposure exactly where it already was
    and pulls only the outliers into line.

    A sequence is stabilized whole or not at all: part of it moved to the shared level beside
    the rest at its own would flicker where they meet, which is what this is for. So every frame
    needs the PFM its PNG was developed from (:func:`_hdr_source`: the PFM's tone note names the
    very PNG on disk), and when one has none -- rendered without ``-hdr``, by a build before
    0.478.0, or its PNG written since by a render without ``-hdr`` -- nothing is re-toned, and
    the frames and the reason are printed, ``quiet`` or not; so is a frame that cannot be
    metered. ``render_range`` renders with ``-hdr`` when it stabilizes, and with
    ``skip_existing=True`` renders again just the frames that lack their PFM. A frame developed
    at a fixed exposure (absolute exposure, or a fixed gain; its note says) keeps it, and a
    frame too dark to meter takes the shared level; a sequence of those alone has nothing to
    share, which is said, not warned of. ``ftrace`` is the binary to develop with (default
    :func:`find_ftrace`): one from 0.478.0 on. The paths are made absolute first: ftrace runs
    in the repo root. What ``-topng`` says on stderr is printed, each warning once
    (``_Warnings``), ``quiet`` or not.

    Returns the shared anchor, or ``None`` if there was none to share.
    """
    ftrace = Path(ftrace) if ftrace is not None else find_ftrace()
    warn = _Warnings()
    frames = [Path(os.path.abspath(p)) for p in pngs]
    usable, lacking = [], {}
    for png in frames:
        pfm, why = _hdr_source(png)
        if pfm is None:
            lacking.setdefault(why, []).append(png)
        else:
            usable.append((png, pfm))
    if lacking:
        n = sum(len(v) for v in lacking.values())
        print(f"[loom] exposure: WARNING not stabilizing: {n} of {len(frames)} frame(s) have no -hdr PFM of their "
              f"own to re-tone from, and a sequence is stabilized whole or not at all (part of it at the shared "
              f"level beside the rest at its own would flicker where they meet). Every frame is left as rendered.",
              flush=True)
        for why, which in lacking.items():
            print(f"[loom] exposure:   {_frame_list(which)}: {why}", flush=True)
        print("[loom] exposure:   render_range renders a frame with -hdr when it stabilizes, and with "
              "skip_existing=True renders again just the frames without their PFM", flush=True)
        return None

    if not quiet:
        print(f"[loom] exposure: metering {len(usable)} frames…", flush=True)
    kinds: dict = {"level": [], "fixed": [], "dark": [], "failed": []}
    for png, pfm in usable:
        kind, v = _frame_level(ftrace, pfm, png, warn)
        kinds[kind].append((png, pfm, v))
    if kinds["failed"]:
        warn.close()
        print(f"[loom] exposure: WARNING could not meter {_frame_list([p for p, _, _ in kinds['failed']])} "
              f"(ftrace's say above), and a sequence is stabilized whole or not at all: every frame is left as "
              f"rendered", flush=True)
        return None
    if not kinds["level"]:
        warn.close()
        if not quiet:
            if kinds["dark"]:
                print(f"[loom] exposure: {_frame_list([p for p, _, _ in kinds['dark']])}: too dark to meter (under 1 % "
                      f"of the image lit){', the rest at a fixed exposure' if kinds['fixed'] else ''}, so there is no "
                      f"level to share: the frames are left as rendered", flush=True)
            else:
                print("[loom] exposure: the frames are developed at a fixed exposure (absolute exposure: the "
                      "scene rates its lights in watts or lumens), which they share already: nothing to "
                      "stabilize", flush=True)
        return None
    if kinds["fixed"] and not quiet:
        print(f"[loom] exposure: {len(kinds['fixed'])} frame(s) are developed at a fixed exposure and keep it",
              flush=True)

    vals = sorted(v for _, _, v in kinds["level"])
    shared = vals[len(vals) // 2]
    if not quiet:
        spread = vals[-1] / vals[0]
        print(f"[loom] exposure: per-frame anchors span {spread:.2f}x "
              f"({math.log2(spread):.2f} stops); sharing the median {shared:.6g}",
              flush=True)
    if anchor_file is not None:
        Path(anchor_file).write_text(f"{shared!r}\n", encoding="utf-8")

    # Every frame that reads a level, the median's own included (its PNG was made from the render's doubles, the
    # PFM's floats are what the others are made from), and a dark one too, which then shows at the shared level.
    n_re = 0
    for png, pfm, _ in kinds["level"] + kinds["dark"]:
        r = _run_ftrace([ftrace, "-topng", pfm, png, "-exposure-anchor", repr(shared)])
        warn.add(png, r.stderr)
        if r.returncode != 0:
            print(f"[loom] exposure: WARNING re-tone failed for {png.name} "
                  f"(exit {r.returncode}; ftrace's say above)", flush=True)
            continue
        n_re += 1
    warn.close()
    if not quiet:
        print(f"[loom] exposure: re-toned {n_re} frames at the shared anchor", flush=True)
    return shared


def render_still(scene: Scene, *, t: float = 0.0, name: str = "loom_still",
                 outdir: Optional[os.PathLike] = None,
                 interval: float = 5.0, noise: Optional[float] = None,
                 time_s: Optional[float] = None, n: Optional[int] = None,
                 hold: bool = True, motion: Optional[Motion] = None,
                 frames: Optional[int] = None, loop: bool = True,
                 extra_args: Sequence[str] = ()) -> Path:
    """Render a single frame at phase ``t`` with a held live window (per rules).

    ``motion`` gives it motion keys (see :func:`render_range`); a key's distance from the
    instant is in frames, so it needs the animation's ``frames`` (and ``loop``) to know how far
    one frame moves the phase."""
    outdir = Path(outdir) if outdir is not None else default_outdir(name)
    outdir.mkdir(parents=True, exist_ok=True)
    scene.check_cycles()
    ftrace = find_ftrace()
    if motion is not None and frames is None:
        raise ValueError("render_still(motion=...) needs frames=: a motion key's offset is in "
                         "frames, and one frame's step in phase depends on the frame count")
    clock = (Clock(t=t, frame=0, frames=1, fps=30.0) if frames is None else
             Clock(t=t, frame=int(round(t * (frames if loop else frames - 1))), frames=frames,
                   fps=30.0, loop=loop))
    fp = outdir / f"{name}.ftsl"
    fp.write_text(scene.emit(clock, Cache(), assets_dir=outdir, tag="", motion=motion),
                  encoding="utf-8")
    png = fp.with_suffix(".png")
    cmd = [str(ftrace), "-in", str(fp), "-o", str(png),
           "-interval", f"{interval:g}", "-checkpoint",
           *_budget_args(noise, time_s, n)]
    cmd.append("-keepwindow" if hold else "-window")
    cmd.extend(extra_args)
    print(f"[loom] still: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=str(repo_root()))
    if r.returncode != 0:
        raise RuntimeError(f"ftrace failed (exit {r.returncode})")
    return png


def _find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff is None:
        raise RuntimeError("ffmpeg not found on PATH (needed for video assembly)")
    return ff


def find_gifski() -> Optional[str]:
    """Locate the ``gifski`` encoder, or ``None`` if it isn't installed.

    Checked in order: ``PATH``; then the npm global package, whose shipped binary is
    NOT put on ``PATH`` by ``npm install -g gifski`` on Windows (the package has no
    ``bin`` entry — it exposes a JS API and drops the platform executables under
    ``node_modules/gifski/bin/<platform>/``), which is exactly the trap that makes a
    freshly installed gifski look missing.

    Install with ``npm install -g gifski`` (or ``cargo install gifski``).
    """
    exe = shutil.which("gifski")
    if exe:
        return exe
    plat = {"win32": ("windows", "gifski.exe"),
            "darwin": ("macos", "gifski"),
            "linux": ("debian", "gifski")}.get(sys.platform)
    if plat is None:
        return None
    roots = []
    appdata = os.environ.get("APPDATA")
    if appdata:
        roots.append(Path(appdata) / "npm" / "node_modules")
    npm_prefix = os.environ.get("NPM_CONFIG_PREFIX")
    if npm_prefix:
        roots.append(Path(npm_prefix) / "node_modules")
    roots += [Path.home() / ".npm-global" / "lib" / "node_modules",
              Path("/usr/local/lib/node_modules"),
              Path("/usr/lib/node_modules")]
    for root in roots:
        cand = root / "gifski" / "bin" / plat[0] / plat[1]
        if cand.is_file():
            return str(cand)
    return None


_FRAME_PATTERN = "f%06d.png"


def _stage_frames(pngs: Sequence[os.PathLike], stage: Path) -> str:
    """Link an arbitrary frame list into ``stage`` as ``f000000.png`` … and return the
    ``-i`` pattern for it.

    ffmpeg's ``image2`` demuxer only reads a contiguously numbered ``%0Nd`` *pattern*,
    which would force every caller to have already named its frames that way in one
    directory; staging decouples the two.  It is **not** done with the ``concat``
    demuxer, which looks like the general answer and is a trap here: concat needs the
    last entry repeated for its ``duration`` to apply, and that repeat is a real extra
    frame — on a *closed loop* it duplicates the frame before the seam and shows up as
    a visible hitch every cycle (caught by ``tests/test_drive.py``).

    Staging costs no copy in the normal case: frames are hard-linked, falling back to a
    copy only when the link fails (a different volume, or a filesystem without them).
    """
    stage.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(pngs):
        src, dst = Path(p).resolve(), stage / (_FRAME_PATTERN % i)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
    return str(stage / _FRAME_PATTERN)


def assemble_gif_ffmpeg(pngs: Sequence[os.PathLike], out_gif: os.PathLike,
                        *, fps: float = 30.0, loop: int = 0,
                        max_colors: int = 256,
                        dither: str = "sierra2_4a") -> Path:
    """Assemble a looping GIF through ffmpeg's ``palettegen``/``paletteuse``.

    Prefer this over :func:`assemble_gif` for anything with real shading: Pillow
    quantizes each frame independently against a fixed web-ish palette, which bands
    gradients and makes the banding *crawl* between frames.  ``palettegen`` with
    ``stats_mode=diff`` instead derives one 256-colour palette weighted toward the
    pixels that actually *change* across the sequence, so a loop's moving parts get the
    colour budget and the static background doesn't shimmer.

    ``loop=0`` repeats forever (the GIF convention), ``loop=-1`` plays once.

    Note the frame *delay* a GIF stores is an integer number of centiseconds, so an
    ``fps`` that doesn't divide 100 gets rounded and plays back at the wrong rate —
    prefer 25 / 20 / 10 (and 50 if the viewer honours 2 cs).
    """
    ff = _find_ffmpeg()
    out_gif = Path(out_gif)
    pngs = [Path(p) for p in pngs]
    if not pngs:
        raise ValueError("no frames to assemble")
    vf = (f"split[a][b];"
          f"[a]palettegen=max_colors={int(max_colors)}:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
    with tempfile.TemporaryDirectory(prefix="loom_gif_") as tmp:
        pat = _stage_frames(pngs, Path(tmp) / "frames")
        cmd = [ff, "-y", "-framerate", f"{fps:g}", "-i", pat,
               "-filter_complex", vf, "-loop", str(int(loop)), str(out_gif)]
        print(f"[loom] {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + r.stderr.decode("utf-8", "replace")[-2000:])
    print(f"[loom] wrote {out_gif} ({len(pngs)} frames @ {fps} fps)", flush=True)
    return out_gif


def assemble_gif_gifski(pngs: Sequence[os.PathLike], out_gif: os.PathLike,
                        *, fps: float = 20.0, width: Optional[int] = None,
                        quality: int = 65, loop: int = 0,
                        fallback: bool = True) -> Path:
    """Assemble a looping GIF with **gifski**, falling back to ffmpeg if it's absent.

    Use this for anything that has to be *small* as well as clean — a README embed,
    where GitHub is the only viewer that matters.  gifski quantizes across the whole
    sequence with per-frame dithering tuned to the shared palette; ffmpeg's
    ``palettegen``/``paletteuse`` (:func:`assemble_gif_ffmpeg`) is a fine general
    encoder but is measurably worse per byte on smooth shading.  Measured on the
    ``pastel_jack_ring`` loop (144 frames, 320², 20 fps): ffmpeg bottomed out at
    **5.3 MB** for acceptable quality, gifski 1.7.1 at ``--quality 65`` produced
    **2.7 MB** with visibly less banding on the gyroid glass.

    ``width`` downscales (gifski's own Lanczos), ``loop=0`` repeats forever.

    Frames are passed in the order given — gifski does *not* sort or renumber them —
    so a caller applying a stride just slices its own list.

    Raises if gifski is missing and ``fallback`` is False; otherwise degrades to
    :func:`assemble_gif_ffmpeg` with a printed notice (which ignores ``width``, so a
    fallback GIF comes out at the source resolution and will be bigger).
    """
    out_gif = Path(out_gif)
    pngs = [Path(p) for p in pngs]
    if not pngs:
        raise ValueError("no frames to assemble")
    exe = find_gifski()
    if exe is None:
        if not fallback:
            raise RuntimeError("gifski not found (npm install -g gifski / cargo install gifski)")
        print("[loom] gifski not found — falling back to ffmpeg palettegen "
              "(bigger file; `npm install -g gifski` for the small one)", flush=True)
        return assemble_gif_ffmpeg(pngs, out_gif, fps=fps, loop=loop)
    cmd = [exe, "-o", str(out_gif), "--fps", f"{fps:g}", "--quality", str(int(quality))]
    if width:
        cmd += ["--width", str(int(width))]
    if loop != 0:
        cmd += ["--repeat", str(int(loop) if loop > 0 else -1)]
    cmd += [str(p) for p in pngs]
    print(f"[loom] {exe} -o {out_gif} --fps {fps:g} "
          f"{'--width ' + str(width) + ' ' if width else ''}--quality {quality} "
          f"({len(pngs)} frames)", flush=True)
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError("gifski failed:\n" + r.stderr.decode("utf-8", "replace")[-2000:])
    size = out_gif.stat().st_size
    print(f"[loom] wrote {out_gif} ({len(pngs)} frames @ {fps} fps, "
          f"{size / 1e6:.2f} MB)", flush=True)
    return out_gif


def assemble_mp4(pngs: Sequence[os.PathLike], out_mp4: os.PathLike,
                 *, fps: float = 30.0, crf: int = 17, preset: str = "slow",
                 codec: str = "libx264") -> Path:
    """Assemble an MP4 from rendered frames (needs ffmpeg).

    The companion to :func:`assemble_gif_ffmpeg` for anything a GIF handles badly:
    full colour instead of 256 entries, and roughly an order of magnitude smaller for
    a long or highly detailed sequence.  A *loop* is a player-side property here (an
    MP4 has no loop flag), so the file is simply the closed cycle's frames — play it
    with ``loop`` set and the seam is still exactly the one loom built.

    ``crf`` is x264's quality knob (lower = better; 17 is near-visually-lossless and
    the right default for render output, which has none of the camera noise that
    normally hides compression).  The frames are padded to even dimensions because
    ``yuv420p`` — the profile every player accepts — cannot represent an odd width or
    height, and the pad is *after* the render rather than a resolution constraint on it.
    """
    ff = _find_ffmpeg()
    out_mp4 = Path(out_mp4)
    pngs = [Path(p) for p in pngs]
    if not pngs:
        raise ValueError("no frames to assemble")
    with tempfile.TemporaryDirectory(prefix="loom_mp4_") as tmp:
        pat = _stage_frames(pngs, Path(tmp) / "frames")
        cmd = [ff, "-y", "-framerate", f"{fps:g}", "-i", pat,
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-c:v", codec, "-crf", str(int(crf)), "-preset", preset,
               "-pix_fmt", "yuv420p", "-r", f"{fps:g}",
               "-movflags", "+faststart", str(out_mp4)]
        print(f"[loom] {' '.join(cmd)}", flush=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + r.stderr.decode("utf-8", "replace")[-2000:])
    print(f"[loom] wrote {out_mp4} ({len(pngs)} frames @ {fps} fps)", flush=True)
    return out_mp4


def assemble_gif(pngs: Sequence[os.PathLike], out_gif: os.PathLike,
                 *, fps: float = 30.0, loop: int = 0) -> Path:
    """Assemble a seamless looping GIF from rendered frames (needs Pillow).

    Dependency-light but quality-limited — see :func:`assemble_gif_ffmpeg`, which
    derives a change-weighted shared palette and is the better default when ffmpeg
    is available.
    """
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("assemble_gif needs Pillow (pip install pillow)") from e
    out_gif = Path(out_gif)
    imgs = [Image.open(str(p)).convert("RGB") for p in pngs]
    if not imgs:
        raise ValueError("no frames to assemble")
    duration_ms = max(1, int(round(1000.0 / fps)))
    imgs[0].save(str(out_gif), save_all=True, append_images=imgs[1:],
                 duration=duration_ms, loop=loop, optimize=True)
    print(f"[loom] wrote {out_gif} ({len(imgs)} frames @ {fps} fps)", flush=True)
    return out_gif
