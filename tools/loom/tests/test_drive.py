"""Driver / IO layer: frame emission and video assembly.

Everything here avoids invoking ftrace (the render calls need a built binary and a
GPU); what's covered is the pure-Python half — how a frame range maps onto the loop,
and the ffmpeg/Pillow assembly of those frames into a GIF / MP4.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

from loom import (  # noqa: E402
    Scene, Camera, Sphere, phase_drift, emit_frames, assemble_gif,
    assemble_gif_ffmpeg, assemble_mp4,
)
from loom.drive import _stage_frames  # noqa: E402

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
try:
    from PIL import Image
    HAVE_PIL = True
except ImportError:  # pragma: no cover
    HAVE_PIL = False


def _scene() -> Scene:
    # a monotone ramp, not a Sine: a sine is symmetric about its peak, so several
    # frames of a short loop would emit the identical radius and the "no frame
    # repeats" assertions below would be about the *signal*, not about emit_frames
    s = Scene(camera=Camera(eye=(0, 0, 3), look_at=(0, 0, 0)))
    s.add(Sphere(center=(0, 0, 0), radius=0.5 + 0.25 * phase_drift(1.0), material="m"))
    return s


def _frames(tmp: Path, n: int = 4, size: int = 8) -> list:
    """n tiny PNGs whose colour walks, so a palette/codec has something to encode."""
    out = []
    for k in range(n):
        img = Image.new("RGB", (size, size))
        img.putdata([((k * 37 + i) % 256, (i * 11) % 256, (k * 91) % 256)
                     for i in range(size * size)])
        p = tmp / f"f{k:03d}.png"
        img.save(p)
        out.append(p)
    return out


# --- emit_frames ------------------------------------------------------------

def test_emit_frames_closed_loop_wraps(tmp_path):
    paths = emit_frames(_scene(), 6, tmp_path, "loop", loop=True)
    assert [p.name for p in paths] == [f"loop{k:03d}.ftsl" for k in range(6)]
    # a closed loop maps t = k/frames, so frame 0 is the seam and no frame repeats it
    texts = [p.read_text(encoding="utf-8") for p in paths]
    assert len(set(texts)) == 6
    # emitting one extra frame lands exactly back on frame 0
    wrap = emit_frames(_scene(), 6, tmp_path / "w", "loop", loop=True)
    assert wrap[0].read_text(encoding="utf-8") == texts[0]


def test_emit_frames_open_timeline_has_distinct_endpoints(tmp_path):
    a = [p.read_text(encoding="utf-8")
         for p in emit_frames(_scene(), 5, tmp_path / "a", "shot", loop=False)]
    b = [p.read_text(encoding="utf-8")
         for p in emit_frames(_scene(), 5, tmp_path / "b", "shot", loop=True)]
    # open spans [0,1] inclusive: 5 distinct frames, first != last
    assert len(set(a)) == 5 and a[0] != a[-1]
    # ... and it must NOT collapse onto the closed mapping.  The last open frame sits
    # at t=1, which a periodic wrap would fold to t=0 -- i.e. back onto frame 0 (the
    # TimeFn-wraps-an-open-clock bug).  Only frame 0 may agree between the two.
    assert a[0] == b[0]
    assert all(x != y for x, y in zip(a[1:], b[1:]))


def test_emit_frames_pads_index_width_to_the_frame_count(tmp_path):
    assert emit_frames(_scene(), 1200, tmp_path, "big")[0].name == "big0000.ftsl"


# --- the concat script ------------------------------------------------------

def test_stage_frames_renumbers_without_adding_or_dropping_any(tmp_path):
    src = tmp_path / "dir with space"       # ffmpeg-hostile name, deliberately
    src.mkdir()
    files = []
    for i, name in enumerate(("z.png", "a.png", "m.png")):
        f = src / name
        f.write_bytes(bytes([i]))
        files.append(f)
    stage = tmp_path / "stage"
    pat = _stage_frames(files, stage)
    staged = sorted(stage.iterdir())
    assert [p.name for p in staged] == ["f000000.png", "f000001.png", "f000002.png"]
    # exactly one staged frame per input, in the *given* order (not sorted by name)
    assert [p.read_bytes() for p in staged] == [f.read_bytes() for f in files]
    assert pat.endswith("f%06d.png")


def test_assemblers_reject_an_empty_frame_list(tmp_path):
    for fn, name in ((assemble_gif_ffmpeg, "x.gif"), (assemble_mp4, "x.mp4")):
        with pytest.raises(ValueError):
            fn([], tmp_path / name)


# --- real assembly ----------------------------------------------------------

@pytest.mark.skipif(not (HAVE_FFMPEG and HAVE_PIL), reason="needs ffmpeg + Pillow")
def test_assemble_gif_ffmpeg_writes_a_looping_gif(tmp_path):
    frames = _frames(tmp_path)
    out = assemble_gif_ffmpeg(frames, tmp_path / "o.gif", fps=25.0)
    assert out.is_file() and out.stat().st_size > 0
    with Image.open(out) as im:
        assert im.format == "GIF"
        assert im.n_frames == len(frames)
        assert im.info.get("loop") == 0            # loop=0 == forever
        # 25 fps must land on an exact 4-centisecond delay
        assert im.info["duration"] == 40


@pytest.mark.skipif(not (HAVE_FFMPEG and HAVE_PIL), reason="needs ffmpeg + Pillow")
def test_assemble_gif_ffmpeg_play_once(tmp_path):
    out = assemble_gif_ffmpeg(_frames(tmp_path), tmp_path / "once.gif", fps=25.0, loop=-1)
    with Image.open(out) as im:
        # GIF has no "play once" *value*: it's the absence of the NETSCAPE application
        # block, which ffmpeg omits for loop=-1.  Pillow only sets info["loop"] when
        # that block exists, so "no key" is exactly what play-once looks like.
        assert "loop" not in im.info


@pytest.mark.skipif(not (HAVE_FFMPEG and HAVE_PIL), reason="needs ffmpeg + Pillow")
def test_assemble_mp4_pads_odd_dimensions_and_keeps_every_frame(tmp_path):
    # 7x7 is odd on both axes, which yuv420p cannot represent unless padded
    frames = _frames(tmp_path, n=5, size=7)
    out = assemble_mp4(frames, tmp_path / "o.mp4", fps=25.0, preset="ultrafast")
    assert out.is_file() and out.stat().st_size > 0
    probe = shutil.which("ffprobe")
    if probe is None:  # pragma: no cover - ffmpeg without ffprobe is unusual
        return
    r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0",
                        "-count_frames", "-show_entries",
                        "stream=width,height,pix_fmt,nb_read_frames",
                        "-of", "default=nw=1:nk=1", str(out)],
                       capture_output=True, text=True)
    w, h, pix, n = r.stdout.split()
    assert (int(w), int(h)) == (8, 8)      # padded up to even
    assert pix == "yuv420p"
    assert int(n) == len(frames)           # no dropped or duplicated frame


@pytest.mark.skipif(not HAVE_PIL, reason="needs Pillow")
def test_assemble_gif_pillow_still_works(tmp_path):
    out = assemble_gif(_frames(tmp_path), tmp_path / "p.gif", fps=25.0)
    with Image.open(out) as im:
        assert im.n_frames == 4 and im.info.get("loop") == 0


def test_a_frames_own_process_is_not_given_a_servers_flags():
    from loom.drive import _FrameProcesses, without_server_flags
    common = ["-spp", "16", "-frame-cache", "off", "-mode", "R", "-serve-status", "s.txt", "-window-min"]
    assert without_server_flags(common) == ["-spp", "16", "-mode", "R", "-window-min"]
    runner = _FrameProcesses(Path("ftrace.exe"), common)
    assert "-frame-cache" not in runner.describe(["-in", "f.ftsl"])


def test_a_shot_servers_own_status_file_wins_over_the_shots_flags(monkeypatch):
    import loom.drive as drive
    seen = {}

    class FakePopen:
        def __init__(self, args, **kw):
            seen["args"] = list(args)

    monkeypatch.setattr(drive.subprocess, "Popen", FakePopen)
    server = drive._ShotServer(Path("ftrace.exe"), ["-spp", "4", "-serve-status", "theirs.txt"])
    try:
        server._start()
        args = seen["args"]
        last = len(args) - 1 - args[::-1].index("-serve-status")
        assert args[last + 1] == str(server.status)
    finally:
        server.status.unlink()


def _fake_sequence(tmp_path, n=3, pfm=True):
    """`n` frames, each with a -hdr PFM beside it when `pfm`, and a stand-in ftrace.exe; returns (pngs, ftrace)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i in range(n):
        p = tmp_path / f"f{i}.png"
        p.write_bytes(b"rendered")
        if pfm:
            p.with_suffix(".pfm").write_bytes(b"PF")
        pngs.append(p)
    exe = tmp_path / "ftrace.exe"
    exe.write_bytes(b"")
    return pngs, exe


def _fake_topng(levels, *, retone=None, metered=None, stderr=""):
    """A stand-in for `ftrace -topng <pfm> <png> -exposure-anchor <file|value>`: metering (a path) saves the
    frame's level from `levels` (by its PFM; None: a fixed exposure, which saves none and says so) to the file at
    full precision, as ExposureAnchorFile::save does; re-toning (a number) is recorded in `retone` as
    (png name, value). `metered` collects the meter pass's output paths; `stderr` (with `{stem}` for the frame's
    stem) is what every run says there."""
    def run(cmd, **kw):
        pfm, out, arg = Path(cmd[2]), Path(cmd[3]), cmd[cmd.index("-exposure-anchor") + 1]
        err = stderr.format(stem=str(pfm.with_suffix("")))
        try:
            v = float(arg)
        except ValueError:
            v = None
        if v is not None:
            if retone is not None:
                retone.append((out.name, arg))
            return subprocess.CompletedProcess(cmd, 0, "", err)
        if metered is not None:
            metered.append(out)
        out.write_bytes(b"metered")
        level = levels[pfm.stem]
        if level is None:
            return subprocess.CompletedProcess(cmd, 0, "[topng] -exposure-anchor is not used: the render's "
                                                        "exposure is absolute, a fixed gain\n", err)
        Path(arg).write_text("%.17g\n" % level, encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, "", err)
    return run


def test_stabilize_exposure_retones_every_frame_from_its_pfm_at_the_median(tmp_path, monkeypatch):
    """Each frame is metered from its -hdr PFM by ftrace's own auto-exposure, at full precision (the anchor file
    -topng saves), and every frame -- the median's own too -- is re-toned from its PFM into its PNG at the median,
    passed as the exact double."""
    from loom import drive
    levels = {"f0": 0.012345678901234, "f1": 0.0101, "f2": 0.015}
    pngs, exe = _fake_sequence(tmp_path)
    retone = []
    monkeypatch.setattr(drive.subprocess, "run", _fake_topng(levels, retone=retone))
    shared = drive.stabilize_exposure(pngs, quiet=True, ftrace=exe, anchor_file=tmp_path / "anchor.txt")
    assert shared == 0.012345678901234
    assert sorted(retone) == [(f"f{i}.png", repr(shared)) for i in range(3)]
    assert float((tmp_path / "anchor.txt").read_text(encoding="utf-8")) == shared


def test_stabilize_meters_into_a_scratch_png_never_the_frames_own(tmp_path, monkeypatch):
    """The meter pass develops each frame at its own level into a scratch PNG, deleted at once: a re-tone that then
    fails leaves the frame's PNG as its render wrote it."""
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)
    metered = []
    fake = _fake_topng({"f0": 0.01, "f1": 0.01, "f2": 0.01}, metered=metered)

    def run(cmd, **kw):
        r = fake(cmd, **kw)
        if Path(cmd[3]) in pngs:                 # the re-tone fails for every frame
            return subprocess.CompletedProcess(cmd, 1, "", "error: could not write\n")
        return r

    monkeypatch.setattr(drive.subprocess, "run", run)
    drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    assert len(metered) == 3
    assert all(m not in pngs and not m.exists() for m in metered)
    assert all(p.read_bytes() == b"rendered" for p in pngs)


def test_frames_without_a_pfm_keep_their_own_exposure(tmp_path, monkeypatch, capsys):
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path / "none", pfm=False)
    monkeypatch.setattr(drive.subprocess, "run", lambda *a, **k: pytest.fail("nothing to run"))
    assert drive.stabilize_exposure(pngs, ftrace=exe) is None
    assert "no -hdr PFMs" in capsys.readouterr().out
    pngs, exe = _fake_sequence(tmp_path / "some")
    pngs[1].with_suffix(".pfm").unlink()
    retone = []
    monkeypatch.setattr(drive.subprocess, "run", _fake_topng({"f0": 0.01, "f2": 0.02}, retone=retone))
    drive.stabilize_exposure(pngs, ftrace=exe)
    assert "1 of 3 frames have no -hdr PFM" in capsys.readouterr().out
    assert sorted(n for n, _ in retone) == ["f0.png", "f2.png"]


def test_an_absolute_exposure_sequence_has_nothing_to_stabilize(tmp_path, monkeypatch, capsys):
    """Absolute exposure reads no level: its frames share one fixed gain already. That is said, not warned of, and
    under `quiet` not at all; nothing is re-toned."""
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)
    retone = []
    monkeypatch.setattr(drive.subprocess, "run", _fake_topng({"f0": None, "f1": None, "f2": None}, retone=retone))
    assert drive.stabilize_exposure(pngs, ftrace=exe) is None
    out = capsys.readouterr().out
    assert "nothing to stabilize" in out and "WARNING" not in out and not retone
    assert drive.stabilize_exposure(pngs, ftrace=exe, quiet=True) is None
    assert capsys.readouterr().out == ""


def test_stabilize_warns_when_no_frame_could_be_metered(tmp_path, monkeypatch, capsys):
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)
    monkeypatch.setattr(drive.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 1, "", "error: -topng converts .ppm and .ftbuf inputs; got 'x.pfm'.\n"))
    assert drive.stabilize_exposure(pngs, quiet=True, ftrace=exe) is None
    out = capsys.readouterr().out
    assert "WARNING could not meter any frame" in out and out.count("-topng converts") == 2   # and summed up
    assert "2 more frame(s) said the same" in out


def test_stabilize_prints_what_topng_says_once_with_the_frames_that_said_it(tmp_path, monkeypatch, capsys):
    """-topng's warnings are printed, quiet or not, each once, with a count of the OTHER frames that said the same --
    frames, not runs: each frame runs -topng twice (its meter and its re-tone)."""
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)
    monkeypatch.setattr(drive.subprocess, "run", _fake_topng(
        {"f0": 0.01, "f1": 0.01, "f2": 0.01}, stderr="warning: {stem}.tone.txt: unknown key 'future' passed over\n"))
    drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    out = capsys.readouterr().out
    assert out.count("unknown key 'future'") == 2                    # once, and once summed up
    assert "2 more frame(s) said the same" in out


def test_render_range_renders_the_frames_with_hdr_when_it_stabilizes(tmp_path, monkeypatch):
    """stabilize_exposure re-tones the frames from their -hdr PFMs, so render_range asks for them -- once, whether or
    not the caller did -- and not when it does not stabilize."""
    from loom import drive
    seen = []

    class Runner:
        def __init__(self, ftrace, common):
            seen.append(list(common))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def describe(self, args):
            return " ".join(args)

        def frame(self, args, stop):
            return 0, False

        def failed(self):
            pass

    monkeypatch.setattr(drive, "_ShotServer", Runner)
    monkeypatch.setattr(drive, "stabilize_exposure", lambda *a, **k: None)
    for k, (stab, extra) in enumerate(((True, ["-spp", "1"]), (True, ["-spp", "1", "--hdr"]),
                                       (False, ["-spp", "1"]))):
        drive.render_range(_scene(), 2, outdir=tmp_path / str(k), ftrace=tmp_path / "f.exe", window=False,
                           stabilize=stab, extra_args=extra)
    assert seen[0].count("-hdr") == 1
    assert seen[1].count("-hdr") == 0 and seen[1].count("--hdr") == 1
    assert "-hdr" not in seen[2]
