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
from loom.drive import _anchor_of, _develop_args, _stage_frames  # noqa: E402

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


# --- the develop flags a re-develop must repeat -------------------------------

def test_develop_args_keeps_denoise_and_exposure_and_drops_the_rest():
    args = ["-spp", "64", "-denoise", "-denoise-luma", "0.4", "-window",
            "-ev", "1.5", "-fireflies", "3", "-mode", "R"]
    assert _develop_args(args) == ["-denoise", "-denoise-luma", "0.4", "-ev", "1.5",
                                   "-fireflies", "3"]


def test_develop_args_reads_an_optional_denoise_amount_only_when_it_is_a_number():
    assert _develop_args(["-denoise", "2"]) == ["-denoise", "2"]
    assert _develop_args(["-denoise", "-o", "x.png"]) == ["-denoise"]
    assert _develop_args(["--denoise", "0.5", "--exposure", "2"]) == ["-denoise", "0.5",
                                                                     "-exposure", "2"]
    assert _develop_args(["-denoise-chroma"]) == []          # no value: not a flag pair


def test_develop_args_keeps_the_tone_shoulder():
    assert _develop_args(["-spp", "8", "-shoulder", "off", "-mode", "D"]) == ["-shoulder", "off"]
    assert _develop_args(["--shoulder", "0.95"]) == ["-shoulder", "0.95"]


def test_anchor_is_read_with_and_without_an_exposure_compensation():
    # writeFilm's lines (main.cpp): plain auto-exposure, auto-exposure with a compensation (-ev,
    # or since 0.475.2 the one a checkpoint records), and absolute exposure, which has no anchor.
    assert _anchor_of("wrote f.png (64x48), auto-exposure=0.0123\n") == 0.0123
    assert _anchor_of("[topng] the render's tone: exposure compensation 2, shoulder off\n"
                      "wrote f.png (64x48), exposure=0.0246 (auto 0.0123 x 2EV-comp)\n") == 0.0123
    assert _anchor_of("wrote f.png (64x48), exposure=12 (absolute: gain 6 x 2 comp)\n") is None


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


def _fake_sequence(tmp_path, n=3, version="0.476.0"):
    """`n` frames with checkpoints, and a stand-in ftrace.exe of `version` (None: it says no version);
    returns (pngs, ftrace)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    pngs = []
    for i in range(n):
        p = tmp_path / f"f{i}.png"
        p.write_bytes(b"rendered")
        Path(str(p) + ".ftbuf").write_bytes(b"")
        pngs.append(p)
    exe = tmp_path / f"ftrace_{version}.exe"
    exe.write_bytes(b"")
    return pngs, exe


def _version_of(cmd, version):
    """A fake `ftrace -version`'s answer, or None when `cmd` is no version query."""
    if "-version" not in cmd:
        return None
    return subprocess.CompletedProcess(cmd, 0, f"ftrace {version}\n" if version else "", "")


def test_stabilize_exposure_develops_every_frame_at_the_shared_gain(tmp_path, monkeypatch):
    """The median frame too: its meter pass developed it at its own full-precision gain, which the
    three-digit `auto-exposure=` line only rounds to the shared anchor (STABILIZE-DIGITS)."""
    from loom import drive
    gains = [0.0123457, 0.0101, 0.0150]          # the line prints each to three digits
    pngs, exe = _fake_sequence(tmp_path)
    developed = []

    def fake_run(cmd, **kw):
        if (v := _version_of(cmd, "0.476.0")) is not None:
            return v
        png = Path(cmd[3])
        if "-exposure-anchor" in cmd:
            developed.append((png.name, cmd[cmd.index("-exposure-anchor") + 1]))
            return subprocess.CompletedProcess(cmd, 0, "", "")
        own = gains[pngs.index(Path(cmd[2][:-len(".ftbuf")]))]
        return subprocess.CompletedProcess(cmd, 0, f"wrote {png.name}, auto-exposure={own:.3g}\n", "")

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    shared = drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    assert shared == 0.0123
    assert sorted(developed) == [(f"f{i}.png", repr(shared)) for i in range(3)]


def test_stabilize_exposure_meters_each_frames_own_gain_not_a_recorded_lock(tmp_path, monkeypatch):
    """A checkpoint whose render locked its exposure records the locked level, and `-topng` develops
    at it unless told `-remeter` (0.475.4): the meter pass must ask for each frame's own gain, or the
    shared anchor is the lock and the sequence's own exposures are never looked at."""
    from loom import drive
    own = [0.0101, 0.0123, 0.0150]
    lock = 0.0456                                 # what each checkpoint records
    pngs, exe = _fake_sequence(tmp_path)

    def fake_run(cmd, **kw):
        if (v := _version_of(cmd, "0.476.0")) is not None:
            return v
        if "-exposure-anchor" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        gain = own[pngs.index(Path(cmd[2][:-len(".ftbuf")]))] if "-remeter" in cmd else lock
        return subprocess.CompletedProcess(cmd, 0, f"wrote x.png, auto-exposure={gain:.3g}\n", "")

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    shared = drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    assert shared == 0.0123


def test_stabilize_meters_into_a_scratch_png_never_the_frames_own(tmp_path, monkeypatch):
    """The meter pass develops each frame at its own level, which for a locked frame is not the image
    its render wrote: into the frame's own PNG, a re-develop that then failed would leave the frame at
    neither the lock's level nor the shared one. It writes a scratch PNG, deleted at once."""
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)
    metered = []

    def fake_run(cmd, **kw):
        if (v := _version_of(cmd, "0.476.0")) is not None:
            return v
        out = Path(cmd[3])
        if "-exposure-anchor" in cmd:          # the re-develop fails for every frame
            return subprocess.CompletedProcess(cmd, 1, "", "error: could not write\n")
        out.write_bytes(b"metered")            # what ftrace would write
        metered.append(out)
        return subprocess.CompletedProcess(cmd, 0, "wrote x, auto-exposure=0.01\n", "")

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    assert len(metered) == 3
    assert all(m not in pngs and not m.exists() for m in metered)
    assert all(p.read_bytes() == b"rendered" for p in pngs)


def test_stabilize_with_an_ftrace_before_remeter_meters_without_it(tmp_path, monkeypatch, capsys):
    """An ftrace before 0.475.4 refuses -remeter: it is not passed (none is needed: such a checkpoint records
    no lock's level), and the render's develop flags are, since its checkpoints do not record the denoisers.
    From 0.475.4 on, the develop flags are not passed: -topng applies them on top of the record."""
    from loom import drive
    seen = {}
    for version in ("0.475.3", "0.475.4", "0.476.0"):
        pngs, exe = _fake_sequence(tmp_path / version.replace(".", "_"), version=version)

        def fake_run(cmd, **kw):
            if (v := _version_of(cmd, version)) is not None:
                return v
            if "-remeter" in cmd and version == "0.475.3":
                return subprocess.CompletedProcess(cmd, 2, "", "error: -topng: '-remeter' is not one of its flags\n")
            seen.setdefault(version, []).append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "wrote x, auto-exposure=0.01\n", "")

        monkeypatch.setattr(drive.subprocess, "run", fake_run)
        assert drive.stabilize_exposure(pngs, quiet=True, ftrace=exe, develop_args=["-denoise", "2"]) == 0.01
    meter = {v: [c for c in cmds if "-exposure-anchor" not in c] for v, cmds in seen.items()}
    assert len(meter["0.475.3"]) == 3
    assert all("-remeter" not in c and c[-2:] == ["-denoise", "2"] for c in seen["0.475.3"])
    for v in ("0.475.4", "0.476.0"):
        assert len(meter[v]) == 3 and all("-remeter" in c for c in meter[v])
        assert all("-denoise" not in c for c in seen[v])
    out = capsys.readouterr().out
    assert "predates 0.476.0" in out          # 0.475.4's records are not brought in line with the PNGs


def test_stabilize_says_when_ftrace_has_no_version(tmp_path, monkeypatch, capsys):
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path, version=None)

    def fake_run(cmd, **kw):
        if (v := _version_of(cmd, None)) is not None:
            return v
        return subprocess.CompletedProcess(cmd, 0, "wrote x, auto-exposure=0.01\n", "")

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    assert "could not read" in capsys.readouterr().out


def test_stabilize_prints_what_topng_warns_of_once(tmp_path, monkeypatch, capsys):
    """-topng's warnings (a frame developed without the guides its render used, so not as rendered) were
    swallowed with the rest of its output. They are printed, quiet or not, each once, with a count of the
    frames that said the same."""
    from loom import drive
    pngs, exe = _fake_sequence(tmp_path)

    def fake_run(cmd, **kw):
        if (v := _version_of(cmd, "0.476.0")) is not None:
            return v
        ck = cmd[2]
        err = f"warning: {ck[:-len('.png.ftbuf')]}.albedo/.normal.pfm are not the guides the render wrote\n"
        return subprocess.CompletedProcess(cmd, 0, "wrote x, auto-exposure=0.01\n", err)

    monkeypatch.setattr(drive.subprocess, "run", fake_run)
    drive.stabilize_exposure(pngs, quiet=True, ftrace=exe)
    out = capsys.readouterr().out
    assert out.count("are not the guides the render wrote") == 2      # once, and once summed up
    assert "5 more frame(s) said the same" in out                    # 3 meters + 3 re-develops


def test_a_guided_oidn_render_saves_its_guides_for_the_re_develop():
    from loom.drive import _with_oidn_guides
    assert _with_oidn_guides(["-spp", "8", "-oidn"]) == ["-spp", "8", "-oidn", "-oidn-write-guides"]
    assert _with_oidn_guides(["--oidn-quality", "fast"])[-1] == "-oidn-write-guides"
    for args in (["-spp", "8"], ["-oidn", "-oidn-noguides"], ["-oidn", "-oidn-write-guides"],
                 ["-oidn", "-write-aovs"], ["-denoise"]):
        assert _with_oidn_guides(args) == args
