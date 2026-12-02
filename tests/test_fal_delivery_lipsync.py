"""Delivery size is resolved at call time, and visible dialogue lip-syncs through fal.

No test here reaches fal.ai: ``generate_fal_video`` is always a local fake.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from anime_factory.compose import SCALE_PAD_FILTER, build_compose_plan, scale_pad_filter
from anime_factory.models import VIDEO_HEIGHT, VIDEO_WIDTH, delivery_size, is_fal_render_path
from anime_factory.qc import deterministic_check
from anime_factory.tts import encode_pcm16_mono
from gpu_worker import session

FAL_ENV = ("AF_WORKER_MODE", "AF_IMAGE_CAPABILITY", "AF_START_COMFY", "AF_DELIVERY_WIDTH", "AF_DELIVERY_HEIGHT")


@pytest.fixture(autouse=True)
def _clean_render_env(monkeypatch):
    """conftest clears VIDEO_BACKEND / AF_VIDEO_BACKEND / the lock; clear the rest."""
    for name in FAL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FAL_DRY_RUN", "1")


def _make_clip(path: Path, width: int, height: int, *, seconds: float = 1.0, audio: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=s={width}x{height}:r=24:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-c:a", "aac", "-shortest"]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


def _streams(path: Path) -> list[dict]:
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,width,height,pix_fmt", "-of", "json", str(path),
        ]
    )
    return json.loads(raw.decode())["streams"]


def _size(path: Path) -> tuple[int, int]:
    video = next(s for s in _streams(path) if s["codec_type"] == "video")
    return int(video["width"]), int(video["height"])


def _has_audio(path: Path) -> bool:
    return any(s["codec_type"] == "audio" for s in _streams(path))


# ---------------------------------------------------------------------------
# Lip-sync on the fal path
# ---------------------------------------------------------------------------

LIPSYNC_MODEL = "test/lipsync-endpoint"


def _lipsync_episode(tmp_path: Path, langs: tuple[str, ...] = ("zh", "en")):
    """Two visible-dialogue shots and one thought shot, with approved clips and line wavs."""
    root = tmp_path / "story"
    work = root / "episodes" / "EP001"
    shots = [
        {
            "id": "s001", "character_id": "ke", "delivery_mode": "dialogue", "on_camera": True,
            "h3_prompt": "ke answers the clerk", "seed": 7, "duration": 2.0,
        },
        {
            "id": "s002", "character_id": "ke", "delivery_mode": "thought", "on_camera": False,
            "h3_prompt": "ke looks away", "seed": 8, "duration": 2.0,
        },
        {
            "id": "s003", "character_id": "mo", "delivery_mode": "dialogue", "on_camera": True,
            "h3_prompt": "mo laughs", "seed": 9, "duration": 2.0,
        },
    ]
    sources = [_make_clip(root / "shots" / s["id"] / "generation-001.mp4", 854, 480) for s in shots]
    for shot in shots:
        for lang in langs:
            wav = work / "audio" / "lines" / f"{shot['id']}.{lang}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            wav.write_bytes(encode_pcm16_mono([1200] * 24_000, 24_000))
    durations = {s["id"]: 2.0 for s in shots}
    return root, work, shots, sources, durations


def _fake_fal(monkeypatch, tmp_path: Path, *, size: tuple[int, int] = (832, 480), audio: bool = True):
    """Replace the fal renderer with one that writes a small real mp4 and records the call."""
    calls: list[dict] = []
    template = _make_clip(tmp_path / "fal-template.mp4", size[0], size[1], seconds=2.0, audio=audio)

    def fake_generate(mode, prompt, **kwargs):
        first = kwargs.get("first_frame_png")
        first_bytes = first if isinstance(first, (bytes, bytearray)) else Path(str(first)).read_bytes()
        audio_ref = Path(str(kwargs.get("target_audio")))
        calls.append(
            {
                **kwargs,
                "mode": mode,
                "prompt": prompt,
                "first_bytes": bytes(first_bytes),
                "audio_exists": audio_ref.is_file(),
                "audio_bytes": audio_ref.read_bytes() if audio_ref.is_file() else b"",
            }
        )
        out = Path(kwargs["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(template.read_bytes())
        return out

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_video", fake_generate)
    monkeypatch.setattr(
        "anime_factory.fal_models.resolve_fal_value",
        lambda key, **_k: LIPSYNC_MODEL if key == "video_lipsync_model" else "",
    )
    return calls


def test_fal_lipsync_renders_each_visible_dialogue_shot_per_language(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path / "no-comfy"))
    root, work, shots, sources, durations = _lipsync_episode(tmp_path)
    calls = _fake_fal(monkeypatch, tmp_path)

    outputs, manifest = session._condition_visible_dialogue_clips(
        root, work, shots, sources, durations, ("zh", "en"), None, None,
    )

    # One render per eligible shot per language; the thought shot is never sent.
    assert [(Path(c["out_path"]).parent.name, Path(c["out_path"]).stem) for c in calls] == [
        ("zh", "s001"), ("en", "s001"), ("zh", "s003"), ("en", "s003"),
    ]
    for call in calls:
        sid = Path(call["out_path"]).stem
        lang = Path(call["out_path"]).parent.name
        assert call["mode"] == "i2v"
        assert call["model"] == LIPSYNC_MODEL
        assert call["duration_s"] == pytest.approx(2.0)
        assert call["prompt"] == session._fal_picture_prompt(next(s for s in shots if s["id"] == sid))
        assert call["seed"] == next(s for s in shots if s["id"] == sid)["seed"]
        assert call["negative_prompt"]
        # The reference wav is the padded 32 kHz file for exactly this shot and language.
        assert Path(str(call["target_audio"])) == work / "lipsync" / "audio" / f"{sid}.{lang}.wav"
        assert call["audio_exists"] and call["audio_bytes"][:4] == b"RIFF"
        # The first frame is a real PNG taken from the approved clip.
        assert call["first_bytes"][:8] == b"\x89PNG\r\n\x1a\n"
        assert Path(call["out_path"]) == work / "lipsync" / lang / f"{sid}.mp4"

    for lang in ("zh", "en"):
        assert outputs[lang][0] == work / "lipsync" / lang / "s001.mp4"
        assert outputs[lang][1] == sources[1]
        assert outputs[lang][2] == work / "lipsync" / lang / "s003.mp4"
        for index in (0, 2):
            # 832x480 with audio came back; the delivered clip is 854x480 and silent.
            assert _size(outputs[lang][index]) == (854, 480)
            assert not _has_audio(outputs[lang][index])

    expected = [
        {"shot_id": sid, "lang": lang, "path": f"episodes/EP001/lipsync/{lang}/{sid}.mp4"}
        for sid in ("s001", "s003")
        for lang in ("zh", "en")
    ]
    assert manifest == expected
    written = json.loads((work / "audio" / "lip_sync_manifest.json").read_text(encoding="utf-8"))
    assert written["clips"] == expected
    assert set(written) == {"backend", "clips"}
    assert written["backend"] == "fal_reference_audio"
    # A CPU worker has no Comfy input directory to stage into.
    assert not (tmp_path / "no-comfy").exists()


def test_fal_lipsync_follows_an_episode_render_mode(tmp_path, monkeypatch):
    """A process that is not the CPU worker, serving one fal episode."""
    _apply_fal_render_mode(monkeypatch)
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))
    calls = _fake_fal(monkeypatch, tmp_path)
    _outputs, manifest = session._condition_visible_dialogue_clips(
        root, work, shots, sources, durations, ("zh",), None, None,
    )
    assert len(calls) == 2 and len(manifest) == 2


def test_no_router_off_the_fal_path_still_blocks(tmp_path, monkeypatch):
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))
    calls = _fake_fal(monkeypatch, tmp_path)
    for env in ({}, {"VIDEO_BACKEND": "h3", "AF_VIDEO_BACKEND": "h3", "AF_IMAGE_CAPABILITY": "h3"}):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        with pytest.raises(RuntimeError, match="lip-sync blocked: visible dialogue needs the H3 audio-conditioning router"):
            session._condition_visible_dialogue_clips(
                root, work, shots, sources, durations, ("zh",), None, None,
            )
    assert calls == []
    assert not (work / "audio" / "lip_sync_manifest.json").exists()


def test_fal_lipsync_budget_error_propagates(tmp_path, monkeypatch):
    from anime_factory.fal_client import FalBudgetExceeded

    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))

    def over_budget(*_a, **_k):
        raise FalBudgetExceeded("episode budget exceeded")

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_video", over_budget)
    monkeypatch.setattr("anime_factory.fal_models.resolve_fal_value", lambda key, **_k: LIPSYNC_MODEL)
    with pytest.raises(FalBudgetExceeded):
        session._condition_visible_dialogue_clips(
            root, work, shots, sources, durations, ("zh",), None, None,
        )
    assert not (work / "audio" / "lip_sync_manifest.json").exists()


def test_fal_lipsync_render_failure_fails_the_compose(tmp_path, monkeypatch):
    """Same contract as the GPU branch: one failed lip-sync render raises."""
    from anime_factory.fal_client import FalApiError

    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))

    def broken(*_a, **_k):
        raise FalApiError("endpoint returned 500")

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_video", broken)
    monkeypatch.setattr("anime_factory.fal_models.resolve_fal_value", lambda key, **_k: LIPSYNC_MODEL)
    with pytest.raises(FalApiError):
        session._condition_visible_dialogue_clips(
            root, work, shots, sources, durations, ("zh",), None, None,
        )
    assert not (work / "audio" / "lip_sync_manifest.json").exists()


def test_fal_lipsync_rejects_an_unusable_clip(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))

    def tiny(_mode, _prompt, **kwargs):
        out = Path(kwargs["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32)
        return out

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_video", tiny)
    monkeypatch.setattr("anime_factory.fal_models.resolve_fal_value", lambda key, **_k: LIPSYNC_MODEL)
    with pytest.raises(RuntimeError, match="fal lip-sync did not produce a usable clip for s001.zh"):
        session._condition_visible_dialogue_clips(
            root, work, shots, sources, durations, ("zh",), None, None,
        )
    assert not (work / "audio" / "lip_sync_manifest.json").exists()


def test_fal_lipsync_retry_reuses_clips_rendered_from_the_same_inputs(tmp_path, monkeypatch):
    """A compose retry must not buy an identical clip again; a changed line is re-rendered."""
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    root, work, shots, sources, durations = _lipsync_episode(tmp_path)
    calls = _fake_fal(monkeypatch, tmp_path)
    args = (root, work, shots, sources, durations, ("zh", "en"), None, None)

    _first_outputs, first = session._condition_visible_dialogue_clips(*args)
    assert len(calls) == 4

    outputs, second = session._condition_visible_dialogue_clips(*args)
    assert len(calls) == 4
    assert second == first
    assert outputs["zh"][0] == work / "lipsync" / "zh" / "s001.mp4"

    # A new take of one line changes that reference wav only.
    (work / "audio" / "lines" / "s003.en.wav").write_bytes(encode_pcm16_mono([900] * 30_000, 24_000))
    _outputs, third = session._condition_visible_dialogue_clips(*args)
    assert [(Path(c["out_path"]).parent.name, Path(c["out_path"]).stem) for c in calls[4:]] == [("en", "s003")]
    assert third == first

    # A different delivery size invalidates every clip.
    monkeypatch.setenv("AF_DELIVERY_WIDTH", "640")
    monkeypatch.setenv("AF_DELIVERY_HEIGHT", "360")
    outputs, _manifest = session._condition_visible_dialogue_clips(*args)
    assert len(calls) == 9
    assert _size(outputs["en"][2]) == (640, 360)


def test_gpu_lipsync_branch_is_untouched_by_fal_mode(tmp_path, monkeypatch):
    """A router wins even when the process is on the fal path: H3 renders, fal is never called."""
    from gpu_worker import weights

    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path / "ComfyUI"))
    root, work, shots, sources, durations = _lipsync_episode(tmp_path, ("zh",))
    calls = _fake_fal(monkeypatch, tmp_path)
    monkeypatch.setattr(weights, "ensure_h3_dits_for_shots", lambda *_a, **_k: {"ok": True})
    sampled = []

    def sample(_router, shot, _root, dest, _progress, mode, _latched):
        sampled.append((shot["id"], shot["lip_sync_audio"], shot["h3_mode"], mode))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"rendered" * 1024)

    monkeypatch.setattr(session, "_sample_h3_with_oom_policy", sample)
    outputs, manifest = session._condition_visible_dialogue_clips(
        root, work, shots, sources, durations, ("zh",), object(), None,
    )
    assert calls == []
    assert sampled == [
        ("s001", "s001_lipsync_zh.wav", "ref2va", "ref2va"),
        ("s003", "s003_lipsync_zh.wav", "ref2va", "ref2va"),
    ]
    # The reference wav is still staged into the Comfy input directory.
    assert (tmp_path / "ComfyUI" / "input" / "s001_lipsync_zh.wav").is_file()
    assert outputs["zh"][0].read_bytes() == b"rendered" * 1024
    written = json.loads((work / "audio" / "lip_sync_manifest.json").read_text(encoding="utf-8"))
    assert written == {"backend": "minimax_h3_reference_audio", "clips": manifest}


# ---------------------------------------------------------------------------
# delivery_size()
# ---------------------------------------------------------------------------


def _apply_fal_render_mode(monkeypatch) -> None:
    """_apply_render_mode writes os.environ itself; register the keys so teardown removes them."""
    monkeypatch.setenv("VIDEO_BACKEND", "")
    monkeypatch.setenv("AF_VIDEO_BACKEND", "")
    session._apply_render_mode("fal")


def test_delivery_size_defaults_to_the_gpu_line_when_nothing_is_set():
    assert delivery_size() == (1280, 720) == (VIDEO_WIDTH, VIDEO_HEIGHT)
    assert delivery_size({}) == (1280, 720)
    assert not is_fal_render_path({})


@pytest.mark.parametrize(
    "env",
    [
        {"AF_WORKER_MODE": "fal"},
        {"AF_WORKER_MODE": "FAL"},
        {"VIDEO_BACKEND": "fal"},
        {"AF_VIDEO_BACKEND": "fal"},
        {"VIDEO_BACKEND": "fal-ai", "AF_IMAGE_CAPABILITY": "fal"},
        {"AF_VIDEO_BACKEND_LOCKED": "fal"},
        # The CPU worker is fal whatever else is exported.
        {"AF_WORKER_MODE": "fal", "VIDEO_BACKEND": "h3"},
        # The lock is what run_anim dispatched on; it outranks the request env.
        {"AF_VIDEO_BACKEND_LOCKED": "fal", "VIDEO_BACKEND": "h3"},
    ],
)
def test_delivery_size_is_480p_on_the_fal_render_path(env):
    assert is_fal_render_path(env)
    assert delivery_size(env) == (854, 480)


@pytest.mark.parametrize(
    "env",
    [
        {"VIDEO_BACKEND": "h3", "AF_VIDEO_BACKEND": "h3"},
        {"AF_IMAGE_CAPABILITY": "h3"},
        # A GPU image never becomes fal because of a stray backend variable.
        {"AF_IMAGE_CAPABILITY": "h3", "VIDEO_BACKEND": "fal", "AF_VIDEO_BACKEND": "fal"},
        {"AF_VIDEO_BACKEND_LOCKED": "h3", "VIDEO_BACKEND": "fal"},
        {"VIDEO_BACKEND": "h3", "AF_VIDEO_BACKEND": "fal"},
        {"AF_WORKER_MODE": "gpu"},
        {"VIDEO_BACKEND": "longlive"},
    ],
)
def test_delivery_size_stays_720p_on_the_gpu_line(env):
    assert not is_fal_render_path(env)
    assert delivery_size(env) == (1280, 720)


def test_delivery_size_env_override_wins_on_both_lines():
    override = {"AF_DELIVERY_WIDTH": "960", "AF_DELIVERY_HEIGHT": "540"}
    assert delivery_size(override) == (960, 540)
    assert delivery_size({**override, "AF_WORKER_MODE": "fal"}) == (960, 540)
    assert delivery_size({**override, "VIDEO_BACKEND": "h3"}) == (960, 540)
    assert delivery_size({"AF_DELIVERY_WIDTH": " 854 ", "AF_DELIVERY_HEIGHT": "480"}) == (854, 480)


@pytest.mark.parametrize(
    "width,height",
    [
        ("853", "480"),  # odd
        ("854", "481"),
        ("0", "480"),
        ("-854", "480"),
        ("854.0", "480"),
        ("854px", "480"),
        ("", "480"),
        ("854", ""),
        ("abc", "def"),
        ("1e3", "480"),
    ],
)
def test_invalid_delivery_env_is_ignored_as_a_pair(width, height):
    env = {"AF_DELIVERY_WIDTH": width, "AF_DELIVERY_HEIGHT": height}
    assert delivery_size(env) == (1280, 720)
    assert delivery_size({**env, "AF_WORKER_MODE": "fal"}) == (854, 480)


def test_half_set_delivery_env_is_ignored():
    assert delivery_size({"AF_DELIVERY_WIDTH": "854"}) == (1280, 720)
    assert delivery_size({"AF_DELIVERY_HEIGHT": "480", "AF_WORKER_MODE": "fal"}) == (854, 480)


def test_delivery_size_is_read_at_call_time(monkeypatch):
    assert delivery_size() == (1280, 720)
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    assert delivery_size() == (854, 480)
    monkeypatch.setenv("AF_DELIVERY_WIDTH", "640")
    monkeypatch.setenv("AF_DELIVERY_HEIGHT", "360")
    assert delivery_size() == (640, 360)
    monkeypatch.delenv("AF_WORKER_MODE")
    monkeypatch.delenv("AF_DELIVERY_WIDTH")
    assert delivery_size() == (1280, 720)


def test_an_episode_render_mode_switches_the_delivery_size(monkeypatch):
    assert delivery_size() == (1280, 720)
    _apply_fal_render_mode(monkeypatch)
    assert session._episode_uses_fal("fal")
    assert delivery_size() == (854, 480)


def test_a_gpu_image_ignores_a_fal_render_mode(monkeypatch):
    monkeypatch.setenv("AF_IMAGE_CAPABILITY", "h3")
    monkeypatch.setenv("VIDEO_BACKEND", "h3")
    session._apply_render_mode("fal")
    assert delivery_size() == (1280, 720)


# ---------------------------------------------------------------------------
# Consumers follow delivery_size()
# ---------------------------------------------------------------------------


def _encode_filter(tmp_path: Path) -> str:
    plan = build_compose_plan(tmp_path, "EP001", [tmp_path / "a.mp4"], langs=("zh",))
    return plan.encode[plan.encode.index("-vf") + 1]


def test_compose_filter_follows_the_delivery_size(tmp_path, monkeypatch):
    gpu = _encode_filter(tmp_path)
    assert gpu == SCALE_PAD_FILTER == scale_pad_filter()
    assert gpu == (
        "scale=1280:720:force_original_aspect_ratio=decrease,"
        "pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24"
    )
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    fal = _encode_filter(tmp_path)
    assert fal == (
        "scale=854:480:force_original_aspect_ratio=decrease,"
        "pad=854:480:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24"
    )
    monkeypatch.setenv("AF_DELIVERY_WIDTH", "640")
    monkeypatch.setenv("AF_DELIVERY_HEIGHT", "360")
    assert "scale=640:360:" in _encode_filter(tmp_path) and "pad=640:360:" in _encode_filter(tmp_path)


def test_compose_encode_delivers_480p_from_mixed_size_clips(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    clips = [
        _make_clip(tmp_path / "a.mp4", 854, 480, seconds=0.5),
        _make_clip(tmp_path / "b.mp4", 832, 480, seconds=0.5),
    ]
    (tmp_path / "concat.txt").write_text("".join(f"file '{p}'\n" for p in clips), encoding="utf-8")
    plan = build_compose_plan(tmp_path, "EP001", clips, langs=("zh",))
    subprocess.run([*plan.encode[:1], "-v", "error", *plan.encode[1:]], check=True)
    assert _size(tmp_path / "EP001.video.mp4") == (854, 480)


def test_qc_on_fal_expects_the_shot_length_not_the_h3_frame_grid(monkeypatch):
    """5s is 120 frames at 24fps, but the H3 grid wants 124, which would fail a fal clip."""
    meta = {"width": 854, "height": 480, "frames": 120, "duration": 5.0, "size_bytes": 50_000}
    assert "frames" in deterministic_check(meta, 5.0)[1]["issues"]
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    assert deterministic_check(meta, 5.0)[1]["issues"] == []
    short = {**meta, "frames": 96, "duration": 4.0}
    assert deterministic_check(short, 5.0)[1]["issues"] == ["frames", "duration"]


def test_qc_expected_size_follows_the_delivery_size(monkeypatch):
    def issues(width, height):
        meta = {"width": width, "height": height, "frames": 192, "duration": 8.0, "size_bytes": 50_000}
        return deterministic_check(meta, 8.0)[1]["issues"]

    assert issues(1280, 720) == []
    assert issues(854, 480) == ["resolution"]
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    assert issues(854, 480) == []
    assert issues(1280, 720) == ["resolution"]
    assert issues(832, 480) == ["resolution"]
    monkeypatch.setenv("AF_DELIVERY_WIDTH", "640")
    monkeypatch.setenv("AF_DELIVERY_HEIGHT", "360")
    assert issues(640, 360) == []


def test_h3_profile_and_probe_defaults_follow_the_delivery_size(tmp_path, monkeypatch):
    from gpu_worker.entrypoint import _default_qc_meta
    from gpu_worker.h3 import h3_resolution_profile

    missing = tmp_path / "missing.mp4"
    profile = h3_resolution_profile({}, detected_vram_mb=32_000)
    assert (profile["gen_width"], profile["gen_height"]) == (1024, 576)
    assert (profile["delivery_width"], profile["delivery_height"]) == (1280, 720)
    assert (session._probe_video(missing)["width"], session._probe_video(missing)["height"]) == (1280, 720)
    assert (_default_qc_meta("s1", {})["width"], _default_qc_meta("s1", {})["height"]) == (1280, 720)

    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    profile = h3_resolution_profile({}, detected_vram_mb=32_000)
    assert (profile["delivery_width"], profile["delivery_height"]) == (854, 480)
    assert (session._probe_video(missing)["width"], session._probe_video(missing)["height"]) == (854, 480)
    assert (_default_qc_meta("s1", {})["width"], _default_qc_meta("s1", {})["height"]) == (854, 480)


def test_gpu_normalize_command_is_unchanged(tmp_path, monkeypatch):
    """The rented-GPU path still does a bare lanczos upscale to 1280x720 into the same x264 pass."""
    from gpu_worker.h3 import h3_resolution_profile

    shot = tmp_path / "generation-001.mp4"
    shot.write_bytes(b"native")
    seen = {}

    def transcode(command, progress=None, stage="compose"):
        seen["command"], seen["stage"] = command, stage
        Path(command[-1]).write_bytes(b"delivery")

    monkeypatch.setattr(session, "_run_checked", transcode)
    session._normalize_h3_for_qc(shot, h3_resolution_profile({}, detected_vram_mb=32_000))
    assert seen["stage"] == "anim"
    assert seen["command"] == [
        "ffmpeg", "-y", "-i", str(shot), "-map", "0:v:0", "-vf", "scale=1280:720:flags=lanczos", "-an",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(tmp_path / "generation-001.delivery.mp4"),
    ]
    assert shot.read_bytes() == b"delivery"


# ---------------------------------------------------------------------------
# fal per-shot normalize
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("size", [(832, 480), (848, 480), (864, 480), (1280, 720), (480, 854)])
def test_fal_normalize_brings_an_off_ratio_clip_to_delivery_without_audio(tmp_path, monkeypatch, size):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    clip = _make_clip(tmp_path / "generation-001.mp4", *size, seconds=0.5, audio=True)
    assert _has_audio(clip)
    assert session._normalize_fal_for_qc(clip) == (854, 480)
    assert _size(clip) == (854, 480)
    assert not _has_audio(clip)
    assert list(tmp_path.glob("*.delivery.mp4")) == []


def test_fal_normalize_pads_instead_of_stretching(tmp_path, monkeypatch):
    """832x480 keeps its pixels 1:1 and gains 11 px of black on each side."""
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    clip = tmp_path / "white.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=white:s=832x480:r=24:d=0.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip),
        ],
        check=True,
    )
    session._normalize_fal_for_qc(clip)
    row = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(clip), "-frames:v", "1",
            "-vf", "format=gray,crop=854:1:0:240", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
    )
    assert len(row) == 854
    lit = [x for x, value in enumerate(row) if value > 128]
    assert 9 <= lit[0] <= 12 and 841 <= lit[-1] <= 844
    assert len(lit) == lit[-1] - lit[0] + 1
    assert 830 <= len(lit) <= 833


def test_fal_normalize_trims_a_long_clip_to_the_shot(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    clip = _make_clip(tmp_path / "long.mp4", 832, 480, seconds=1.5)
    session._normalize_fal_for_qc(clip, duration=1.0)
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries", "stream=nb_read_frames:format=duration",
         "-of", "json", str(clip)]
    )
    doc = json.loads(raw.decode())
    assert abs(float(doc["format"]["duration"]) - 1.0) < 0.05
    assert int(doc["streams"][0]["nb_read_frames"]) == 24
    assert _size(clip) == (854, 480)


def test_fal_normalize_skips_the_scaler_at_the_delivery_size(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    exact = _make_clip(tmp_path / "exact.mp4", 854, 480, seconds=0.5, audio=True)
    off = _make_clip(tmp_path / "off.mp4", 832, 480, seconds=0.5, audio=True)
    real = session._run_checked
    filters = []

    def spy(command, progress=None, stage="compose"):
        filters.append((command[command.index("-vf") + 1], "-an" in command, stage))
        return real(command, progress=progress, stage=stage)

    monkeypatch.setattr(session, "_run_checked", spy)
    session._normalize_fal_for_qc(exact)
    session._normalize_fal_for_qc(off)
    assert filters == [
        ("null", True, "anim"),
        (
            "scale=854:480:force_original_aspect_ratio=decrease:flags=lanczos,"
            "pad=854:480:(ow-iw)/2:(oh-ih)/2,setsar=1",
            True,
            "anim",
        ),
    ]
    assert _size(exact) == (854, 480) and not _has_audio(exact)
    assert _size(off) == (854, 480) and not _has_audio(off)


def test_fal_normalize_scales_when_the_size_cannot_be_probed(tmp_path, monkeypatch):
    """An unreadable probe must not be taken for "already at delivery size"."""
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    clip = _make_clip(tmp_path / "clip.mp4", 832, 480, seconds=0.5)
    monkeypatch.setattr(session, "_probe_frame_size", lambda _path: None)
    session._normalize_fal_for_qc(clip)
    monkeypatch.undo()
    assert _size(clip) == (854, 480)


def test_fal_normalize_honors_the_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    monkeypatch.setenv("AF_DELIVERY_WIDTH", "1280")
    monkeypatch.setenv("AF_DELIVERY_HEIGHT", "720")
    clip = _make_clip(tmp_path / "clip.mp4", 832, 480, seconds=0.5)
    assert session._normalize_fal_for_qc(clip) == (1280, 720)
    assert _size(clip) == (1280, 720)


def test_fal_anim_delivers_480p_clips_that_pass_qc(tmp_path, monkeypatch):
    """_run_anim_fal end to end with a fake endpoint that returns 832x480 with a sound track."""
    from anime_factory.db import migrate, open_db

    monkeypatch.setenv("AF_WORKER_MODE", "fal")
    monkeypatch.setenv("FAL_MAX_CONCURRENCY", "1")
    ep = tmp_path / "episodes" / "EP001"
    ep.mkdir(parents=True)
    (ep / "board.json").write_text(
        json.dumps({"segments": [{"id": "s1", "duration": 8, "h3_mode": "fl2va_first", "h3_prompt": "clerk turns"}]}),
        encoding="utf-8",
    )
    conn = open_db(tmp_path / "story.sqlite")
    migrate(conn)
    template = _make_clip(tmp_path / "endpoint.mp4", 832, 480, seconds=8.0, audio=True)
    profiles = []

    def fake_generate(_mode, _prompt, **kwargs):
        out = Path(kwargs["out_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(template.read_bytes())
        return out

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_video", fake_generate)
    monkeypatch.setattr(session, "_normalize_h3_for_qc", lambda *a, **_k: profiles.append(a))
    monkeypatch.setattr(session, "put_file", lambda *_a, **_k: {"ok": True})
    monkeypatch.setattr(session, "_h3_commit_passing", lambda *_a, **_k: _a[3]["sid"])

    result = session._run_anim_fal("story", tmp_path, conn)

    assert result["failed"] == []
    assert result["generated"] == ["s1"]
    assert result["resolution"] == {
        "width": 854, "height": 480, "fps": 24,
        "delivery_width": 854, "delivery_height": 480, "video_backend": "fal",
    }
    # The H3 canvas profile (1024x576 -> bare scale) is never applied to a fal clip.
    assert profiles == []
    clip = tmp_path / "shots" / "s1" / "generation-001.mp4"
    assert _size(clip) == (854, 480)
    assert not _has_audio(clip)


def test_cpu_worker_deploy_defaults_to_480p_delivery():
    deploy = Path(__file__).resolve().parents[1] / "deploy" / "cpu-worker"
    start = (deploy / "start-fal.sh").read_text(encoding="utf-8")
    assert 'export AF_DELIVERY_WIDTH="${AF_DELIVERY_WIDTH:-854}"' in start
    assert 'export AF_DELIVERY_HEIGHT="${AF_DELIVERY_HEIGHT:-480}"' in start
    dockerfile = (deploy / "Dockerfile.fal").read_text(encoding="utf-8")
    assert "AF_DELIVERY_WIDTH=854 \\" in dockerfile
    assert "AF_DELIVERY_HEIGHT=480 \\" in dockerfile
