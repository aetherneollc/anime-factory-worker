"""fal payload adapters for MiniMax H3, Grok, Z-Image and FLUX.2 klein, prices, and fallback."""

from __future__ import annotations

import json

import pytest

from anime_factory import fal_models
from anime_factory.fal_client import (
    QUEUE_BASE,
    FalApiError,
    FalBudgetExceeded,
    FalClient,
    clear_upload_cache,
    episode_budget,
    estimate_image_usd,
    estimate_video_usd,
    reset_episode_budget,
)
from anime_factory.fal_models import (
    DEFAULT_FAL_IMAGE_EDIT_MODEL,
    DEFAULT_FAL_IMAGE_T2I_MODEL,
    DEFAULT_FAL_VIDEO_I2V_MODEL,
    DEFAULT_FAL_VIDEO_R2V_MODEL,
    build_edit_payload,
    build_i2v_payload,
    build_r2v_payload,
    build_t2i_payload,
    edit_fal_image,
    fal_video_request_seconds,
    generate_fal_image_t2i,
    generate_fal_video,
    resolve_fal_value,
    set_active_fal_config,
)

H3_I2V = "minimax/h3/image-to-video"
H3_R2V = "minimax/h3/reference-to-video"
H3_MAX_I2V = "minimax/h3-max/image-to-video"
H3_TURBO_I2V = "minimax/h3-max-turbo/image-to-video"
H3_TURBO_R2V = "minimax/h3-max-turbo/reference-to-video"
GROK_I2V = "xai/grok-imagine-video/v1.5/image-to-video"
GROK_R2V = "xai/grok-imagine-video/v1.5/reference-to-video"
HAILUO = "fal-ai/minimax/hailuo-02/standard/image-to-video"
KLING_R2V = "fal-ai/kling-video/o1/reference-to-video"
Z_IMAGE = "fal-ai/z-image/turbo"
KLEIN_EDIT = "fal-ai/flux-2/klein/9b/edit"
QWEN_EDIT = "fal-ai/qwen-image-edit-2511"

FIRST = "https://cdn.example/first.png"
LAST = "https://cdn.example/last.png"
AUDIO = "https://cdn.example/line.wav"
OUT_MP4 = "https://cdn.example/out.mp4"
OUT_PNG = "https://cdn.example/out.png"
MP4_BYTES = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32
PNG_BYTES = b"\x89PNG\r\n\x1a\nstill"

_FAL_ENV = (
    "FAL_KEY",
    "FAL_DRY_RUN",
    "FAL_UPLOAD_MODE",
    "FAL_OVERRIDE_CONTROL_PLANE",
    "FAL_HTTP_RETRIES",
    "FAL_IMAGE_T2I_MODEL",
    "FAL_IMAGE_EDIT_MODEL",
    "FAL_VIDEO_I2V_MODEL",
    "FAL_VIDEO_R2V_MODEL",
    "FAL_VIDEO_LIPSYNC_MODEL",
    "FAL_VIDEO_FALLBACK_MODEL",
    "FAL_VIDEO_R2V_FALLBACK_MODEL",
    "FAL_VIDEO_RESOLUTION",
    "FAL_PRICE_VIDEO_PER_SEC_USD",
    "FAL_PRICE_IMAGE_USD",
    "FAL_MAX_EPISODE_USD",
)


@pytest.fixture(autouse=True)
def _reset_fal_state(monkeypatch):
    for name in _FAL_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FAL_RETRY_BASE_S", "0")
    monkeypatch.setenv("FAL_POLL_INTERVAL_S", "0")

    def _no_network(*_a, **_k):
        raise AssertionError("real network call in a fal test")

    monkeypatch.setattr("anime_factory.fal_client.urllib.request.urlopen", _no_network)
    set_active_fal_config(None)
    clear_upload_cache()
    reset_episode_budget(20.0)
    yield
    set_active_fal_config(None)
    clear_upload_cache()
    reset_episode_budget(20.0)


class FakeFal:
    """Queue + storage transport. Endpoints listed in ``fail`` answer HTTP 422."""

    def __init__(self, fail: tuple[str, ...] = (), result: dict | None = None) -> None:
        self.fail = set(fail)
        self.result = result if result is not None else {"video": {"url": OUT_MP4}}
        self.submits: list[tuple[str, dict]] = []
        self.uploads: list[dict] = []

    def __call__(self, method, url, body, headers, timeout):
        if "storage/upload/initiate" in url:
            doc = json.loads(body)
            self.uploads.append(doc)
            number = len(self.uploads)
            return 200, json.dumps(
                {
                    "upload_url": f"https://upload.example/put/{number}",
                    "file_url": f"https://cdn.example/up/{number}-{doc['file_name']}",
                }
            ).encode()
        if url.startswith("https://upload.example/put/"):
            return 200, b""
        if method == "POST" and url.startswith(QUEUE_BASE + "/"):
            endpoint = url[len(QUEUE_BASE) + 1 :]
            self.submits.append((endpoint, json.loads(body)))
            if endpoint in self.fail:
                return 422, b'{"detail": "unprocessable"}'
            base = f"{QUEUE_BASE}/{endpoint}/requests/r{len(self.submits)}"
            return 200, json.dumps(
                {"request_id": f"r{len(self.submits)}", "status_url": base + "/status", "response_url": base}
            ).encode()
        if method == "GET" and url.endswith("/status"):
            return 200, json.dumps({"status": "COMPLETED"}).encode()
        if method == "GET" and "/requests/" in url:
            return 200, json.dumps(self.result).encode()
        if url == OUT_MP4:
            return 200, MP4_BYTES
        if url == OUT_PNG:
            return 200, PNG_BYTES
        raise AssertionError(f"unexpected {method} {url}")

    @property
    def endpoints(self) -> list[str]:
        return [endpoint for endpoint, _payload in self.submits]


@pytest.fixture
def fake_fal(monkeypatch):
    def install(**kwargs) -> FakeFal:
        fake = FakeFal(**kwargs)
        monkeypatch.setattr(fal_models, "_client", lambda _dry: FalClient("test-key", transport=fake))
        return fake

    return install


# --- config ---------------------------------------------------------------


def test_new_defaults_and_config_keys(monkeypatch):
    assert DEFAULT_FAL_IMAGE_T2I_MODEL == Z_IMAGE
    assert DEFAULT_FAL_IMAGE_EDIT_MODEL == KLEIN_EDIT
    assert DEFAULT_FAL_VIDEO_I2V_MODEL == H3_TURBO_I2V
    assert DEFAULT_FAL_VIDEO_R2V_MODEL == GROK_R2V
    assert resolve_fal_value("image_t2i_model") == Z_IMAGE
    assert resolve_fal_value("image_edit_model") == KLEIN_EDIT
    assert resolve_fal_value("video_i2v_model") == H3_TURBO_I2V
    assert resolve_fal_value("video_r2v_model") == GROK_R2V
    assert resolve_fal_value("video_lipsync_model") == H3_TURBO_I2V
    assert resolve_fal_value("video_fallback_model") == H3_I2V
    assert resolve_fal_value("video_r2v_fallback_model") == H3_R2V
    assert resolve_fal_value("video_resolution") == "480p"


@pytest.mark.parametrize(
    ("key", "env_name"),
    [
        ("video_lipsync_model", "FAL_VIDEO_LIPSYNC_MODEL"),
        ("video_fallback_model", "FAL_VIDEO_FALLBACK_MODEL"),
        ("video_r2v_fallback_model", "FAL_VIDEO_R2V_FALLBACK_MODEL"),
        ("video_resolution", "FAL_VIDEO_RESOLUTION"),
    ],
)
def test_new_keys_keep_the_precedence_rules(monkeypatch, key, env_name):
    default = resolve_fal_value(key)
    monkeypatch.setenv(env_name, "env/value")
    assert resolve_fal_value(key) == "env/value"
    assert resolve_fal_value(key, fal_config={key: "plane/value"}) == "plane/value"
    assert resolve_fal_value(key, fal_config={key: "  "}) == "env/value"
    set_active_fal_config({key: "active/value"})
    assert resolve_fal_value(key) == "active/value"
    monkeypatch.setenv("FAL_OVERRIDE_CONTROL_PLANE", "1")
    assert resolve_fal_value(key, fal_config={key: "plane/value"}) == "env/value"
    monkeypatch.delenv(env_name)
    assert resolve_fal_value(key, fal_config={key: "plane/value"}) == default


# --- image-to-video -------------------------------------------------------


def test_h3_i2v_payload_is_exact():
    payload = build_i2v_payload(
        model=H3_I2V,
        prompt="pan right",
        image_url=FIRST,
        end_image_url=LAST,
        duration_s=3.2,
        negative_prompt="text, watermark",
        seed=7,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert payload == {
        "prompt": "pan right",
        "image_url": FIRST,
        "resolution": "480P",
        "duration": 5,
        "prompt_expansion_mode": "disabled",
        "end_image_url": LAST,
        "target_audio_url": AUDIO,
        "seed": 7,
    }
    bare = build_i2v_payload(model=H3_I2V, prompt="hold", image_url=FIRST, duration_s=6.5)
    assert bare == {
        "prompt": "hold",
        "image_url": FIRST,
        "resolution": "480P",
        "duration": 7,
        "prompt_expansion_mode": "disabled",
    }


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [(0.5, 5), (5.0, 5), (5.01, 6), (6.5, 7), (15.0, 15), (22, 15), ("bad", 5)],
)
def test_h3_duration_is_an_integer_rounded_up_within_5_to_15(duration_s, expected):
    for model in (H3_I2V, H3_MAX_I2V):
        value = build_i2v_payload(model=model, prompt="p", image_url=FIRST, duration_s=duration_s)["duration"]
        assert value == expected
        assert type(value) is int
    value = build_r2v_payload(
        model=H3_R2V, prompt="p", char_urls=[FIRST], scene_urls=[], duration_s=duration_s
    )["duration"]
    assert value == expected and type(value) is int


def test_h3_max_turbo_i2v_payload_is_exact():
    payload = build_i2v_payload(
        model=H3_TURBO_I2V,
        prompt="she speaks",
        image_url=FIRST,
        duration_s=3.2,
        negative_prompt="text",
        seed="11",
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert payload == {
        "prompt": "she speaks",
        "image_url": FIRST,
        "resolution": "480P",
        "duration": 3.2,
        "prompt_expansion_mode": "disabled",
        "target_audio_url": AUDIO,
        "seed": 11,
    }
    assert type(payload["duration"]) is float


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [(0.3, 0.92), (0.92, 0.92), (2.341, 2.35), (3.2, 3.2), (6, 6.0), (15.5, 15.0)],
)
def test_h3_max_turbo_duration_is_fractional_within_092_to_15(duration_s, expected):
    for build in (
        lambda: build_i2v_payload(model=H3_TURBO_I2V, prompt="p", image_url=FIRST, duration_s=duration_s),
        lambda: build_r2v_payload(
            model=H3_TURBO_R2V, prompt="p", char_urls=[FIRST], scene_urls=[], duration_s=duration_s
        ),
    ):
        value = build()["duration"]
        assert value == pytest.approx(expected)
        assert type(value) is float
        assert value >= min(float(duration_s), 15.0)


def test_grok_i2v_payload_is_exact():
    payload = build_i2v_payload(
        model=GROK_I2V,
        prompt="push in",
        image_url=FIRST,
        end_image_url=LAST,
        duration_s=3.2,
        negative_prompt="text, watermark",
        seed=7,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert payload == {
        "prompt": "push in",
        "image_url": FIRST,
        "duration": 4,
        "resolution": "480p",
        "generate_audio": False,
        "end_image_url": LAST,
    }
    assert payload["generate_audio"] is False
    assert type(payload["duration"]) is int
    long = build_i2v_payload(model=GROK_I2V, prompt="x" * 5000, image_url=FIRST)
    assert len(long["prompt"]) == 4096
    assert "end_image_url" not in long


@pytest.mark.parametrize(
    ("duration_s", "expected"),
    [(0.2, 1), (1.0, 1), (3.2, 4), (6.0, 6), (6.5, 7), (40, 15)],
)
def test_grok_duration_is_an_integer_rounded_up_within_1_to_15(duration_s, expected):
    i2v = build_i2v_payload(model=GROK_I2V, prompt="p", image_url=FIRST, duration_s=duration_s)
    r2v = build_r2v_payload(model=GROK_R2V, prompt="p", char_urls=[FIRST], scene_urls=[], duration_s=duration_s)
    for payload in (i2v, r2v):
        assert payload["duration"] == expected
        assert type(payload["duration"]) is int


@pytest.mark.parametrize(
    ("model", "requested", "expected"),
    [
        (H3_I2V, None, "480P"),
        (H3_I2V, "480p", "480P"),
        (H3_I2V, "768P", "768P"),
        (H3_I2V, "720p", "768P"),
        (H3_I2V, "1080p", "768P"),
        (H3_I2V, "2k", "2K"),
        (H3_I2V, "4K", "4K"),
        (H3_I2V, "360p", "480P"),
        (H3_I2V, "garbage", "480P"),
        (H3_MAX_I2V, "2K", "2K"),
        (H3_TURBO_I2V, "480p", "480P"),
        (H3_TURBO_I2V, "720p", "768P"),
        (H3_TURBO_I2V, "1080p", "1080P"),
        (H3_TURBO_I2V, "2K", "1080P"),
        (GROK_I2V, None, "480p"),
        (GROK_I2V, "480P", "480p"),
        (GROK_I2V, "768P", "720p"),
        (GROK_I2V, "1080p", "1080p"),
        (GROK_I2V, "4K", "1080p"),
        (GROK_I2V, "1280x720", "720p"),
    ],
)
def test_i2v_resolution_is_formatted_per_family(model, requested, expected):
    payload = build_i2v_payload(model=model, prompt="p", image_url=FIRST, resolution=requested)
    assert payload["resolution"] == expected


@pytest.mark.parametrize(
    ("model", "requested", "expected"),
    [
        (H3_R2V, "480p", "480P"),
        (H3_R2V, "1080p", "768P"),
        (H3_TURBO_R2V, "2K", "2K"),
        (GROK_R2V, "480p", "480p"),
        (GROK_R2V, "768P", "720p"),
        (GROK_R2V, "1080p", "720p"),
    ],
)
def test_r2v_resolution_is_formatted_per_family(model, requested, expected):
    payload = build_r2v_payload(model=model, prompt="p", char_urls=[FIRST], scene_urls=[], resolution=requested)
    assert payload["resolution"] == expected


def test_hailuo_kling_and_unknown_models_are_unchanged_by_the_new_arguments():
    hailuo = build_i2v_payload(
        model=HAILUO,
        prompt="pan",
        image_url=FIRST,
        end_image_url=LAST,
        duration_s=6.0,
        seed=3,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert hailuo == {
        "prompt": "pan",
        "image_url": FIRST,
        "duration": "6",
        "resolution": "768P",
        "prompt_optimizer": False,
        "end_image_url": LAST,
        "seed": 3,
    }
    kling = build_i2v_payload(
        model="fal-ai/kling-video/v3/pro/image-to-video",
        prompt="push",
        image_url=FIRST,
        duration_s=6.4,
        negative_prompt="text",
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert kling == {
        "prompt": "push",
        "start_image_url": FIRST,
        "duration": "6",
        "generate_audio": False,
        "negative_prompt": "text",
    }
    generic = build_i2v_payload(
        model="fal-ai/wan/v2.2/image-to-video",
        prompt="drift",
        image_url=FIRST,
        duration_s=4,
        negative_prompt="text",
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert generic == {"prompt": "drift", "image_url": FIRST, "duration": 4, "negative_prompt": "text"}
    generic_r2v = build_r2v_payload(
        model="fal-ai/wan/reference-to-video",
        prompt="<<<image_1>>> waves",
        char_urls=["https://cdn.example/hero.png"],
        scene_urls=["https://cdn.example/plate.png"],
        duration_s=5,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert generic_r2v == {
        "prompt": "<<<image_1>>> waves",
        "duration": 5,
        "aspect_ratio": "16:9",
        "image_urls": ["https://cdn.example/hero.png", "https://cdn.example/plate.png"],
    }
    kling_r2v = build_r2v_payload(
        model=KLING_R2V,
        prompt="<<<image_1>>> enters <<<image_2>>>",
        char_urls=["https://cdn.example/hero.png"],
        scene_urls=["https://cdn.example/plate.png"],
        duration_s=2.2,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert kling_r2v["prompt"] == "@Element1 enters @Image1"
    assert kling_r2v["duration"] == "3"
    assert "resolution" not in kling_r2v and "target_audio_url" not in kling_r2v


def test_family_checks_do_not_overlap():
    assert fal_models._is_hailuo(HAILUO)
    assert not fal_models._is_minimax_h3(HAILUO)
    assert not fal_models._is_grok_video(HAILUO)
    for model in (H3_I2V, H3_R2V, H3_MAX_I2V, H3_TURBO_I2V, H3_TURBO_R2V):
        assert fal_models._is_minimax_h3(model)
        assert not fal_models._is_hailuo(model)
        assert not fal_models._is_grok_video(model)
    for model in (GROK_I2V, GROK_R2V):
        assert fal_models._is_grok_video(model)
        assert not fal_models._is_minimax_h3(model)
        assert not fal_models._is_hailuo(model)


# --- reference-to-video ---------------------------------------------------


def test_h3_r2v_payload_is_exact_and_rewrites_markers():
    payload = build_r2v_payload(
        model=H3_R2V,
        prompt="<<<image_1>>> greets <<<IMAGE_2>>> in <<<image_3>>>, not <<<image_4>>> or <<<image_0>>>",
        char_urls=["https://cdn.example/a.png", "https://cdn.example/b.png"],
        scene_urls=["https://cdn.example/plate.png"],
        duration_s=6.5,
        negative_prompt="text",
        seed=9,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert payload == {
        "prompt": "Image 1 greets Image 2 in Image 3, not <<<image_4>>> or <<<image_0>>>",
        "resolution": "480P",
        "aspect_ratio": "16:9",
        "duration": 7,
        "prompt_expansion_mode": "disabled",
        "reference_image_urls": [
            "https://cdn.example/a.png",
            "https://cdn.example/b.png",
            "https://cdn.example/plate.png",
        ],
        "target_audio_url": AUDIO,
        "seed": 9,
    }
    empty = build_r2v_payload(model=H3_R2V, prompt="<<<image_1>>> alone", char_urls=[], scene_urls=[])
    assert "reference_image_urls" not in empty
    assert empty["prompt"] == "<<<image_1>>> alone"
    assert empty["prompt_expansion_mode"] == "disabled"


def test_grok_r2v_payload_is_exact_and_uses_zero_based_tags():
    payload = build_r2v_payload(
        model=GROK_R2V,
        prompt="<<<image_1>>> greets <<<image_2>>> in <<<image_3>>>, not <<<image_4>>>",
        char_urls=["https://cdn.example/a.png", "https://cdn.example/b.png"],
        scene_urls=["https://cdn.example/plate.png"],
        duration_s=6.5,
        negative_prompt="text",
        seed=9,
        resolution="480p",
        target_audio_url=AUDIO,
    )
    assert payload == {
        "prompt": "<IMAGE_0> greets <IMAGE_1> in <IMAGE_2>, not <<<image_4>>>",
        "reference_image_urls": [
            "https://cdn.example/a.png",
            "https://cdn.example/b.png",
            "https://cdn.example/plate.png",
        ],
        "duration": 7,
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "generate_audio": False,
    }
    assert payload["generate_audio"] is False


def test_reference_caps_are_enforced_and_markers_past_the_cap_stay():
    chars = [f"https://cdn.example/char{i}.png" for i in range(1, 9)]
    scenes = [f"https://cdn.example/plate{i}.png" for i in range(1, 4)]
    prompt = "<<<image_7>>> <<<image_8>>> <<<image_9>>> <<<image_10>>>"
    h3 = build_r2v_payload(model=H3_R2V, prompt=prompt, char_urls=chars, scene_urls=scenes)
    assert h3["reference_image_urls"] == [*chars, scenes[0]]
    assert len(h3["reference_image_urls"]) == 9
    assert h3["prompt"] == "Image 7 Image 8 Image 9 <<<image_10>>>"
    turbo = build_r2v_payload(model=H3_TURBO_R2V, prompt=prompt, char_urls=chars, scene_urls=scenes)
    assert len(turbo["reference_image_urls"]) == 9
    grok = build_r2v_payload(model=GROK_R2V, prompt=prompt, char_urls=chars, scene_urls=scenes)
    assert grok["reference_image_urls"] == chars[:7]
    assert grok["prompt"] == "<IMAGE_6> <<<image_8>>> <<<image_9>>> <<<image_10>>>"


def test_character_angles_do_not_shift_marker_positions():
    chars = [
        ("https://cdn.example/a-front.png", ["https://cdn.example/a-side.png"]),
        {
            "frontal_image_url": "https://cdn.example/b-front.png",
            "reference_image_urls": ["https://cdn.example/b-side.png"],
        },
    ]
    scenes = ["https://cdn.example/plate.png"]
    prompt = "<<<image_1>>> and <<<image_2>>> in <<<image_3>>>, <<<image_4>>>"
    h3 = build_r2v_payload(model=H3_R2V, prompt=prompt, char_urls=chars, scene_urls=scenes)
    assert h3["reference_image_urls"] == [
        "https://cdn.example/a-front.png",
        "https://cdn.example/b-front.png",
        "https://cdn.example/plate.png",
        "https://cdn.example/a-side.png",
        "https://cdn.example/b-side.png",
    ]
    # Position 4 is an extra angle, not a reference the prompt can name.
    assert h3["prompt"] == "Image 1 and Image 2 in Image 3, <<<image_4>>>"
    grok = build_r2v_payload(model=GROK_R2V, prompt=prompt, char_urls=chars, scene_urls=scenes)
    assert grok["reference_image_urls"][:3] == h3["reference_image_urls"][:3]
    assert grok["prompt"] == "<IMAGE_0> and <IMAGE_1> in <IMAGE_2>, <<<image_4>>>"


def test_target_audio_url_only_reaches_minimax_h3():
    for model in (H3_I2V, H3_MAX_I2V, H3_TURBO_I2V):
        payload = build_i2v_payload(model=model, prompt="p", image_url=FIRST, target_audio_url=AUDIO)
        assert payload["target_audio_url"] == AUDIO
        assert "target_audio_url" not in build_i2v_payload(model=model, prompt="p", image_url=FIRST)
    for model in (H3_R2V, H3_TURBO_R2V):
        payload = build_r2v_payload(
            model=model, prompt="p", char_urls=[FIRST], scene_urls=[], target_audio_url=AUDIO
        )
        assert payload["target_audio_url"] == AUDIO
    for model in (GROK_I2V, HAILUO, "fal-ai/kling-video/v3/pro/image-to-video", "fal-ai/wan/v2.2/image-to-video"):
        payload = build_i2v_payload(model=model, prompt="p", image_url=FIRST, target_audio_url=AUDIO)
        assert "target_audio_url" not in payload
    for model in (GROK_R2V, KLING_R2V, "fal-ai/wan/reference-to-video"):
        payload = build_r2v_payload(
            model=model, prompt="p", char_urls=[FIRST], scene_urls=[], target_audio_url=AUDIO
        )
        assert "target_audio_url" not in payload


# --- stills ---------------------------------------------------------------


def test_t2i_payload_omits_negative_prompt_for_z_image_and_klein():
    z_image = build_t2i_payload("a street", 1344, 768, model=Z_IMAGE, negative_prompt="blurry", seed=5)
    assert z_image == {
        "prompt": "a street",
        "image_size": {"width": 1344, "height": 768},
        "num_images": 1,
        "output_format": "png",
        "seed": 5,
    }
    klein = build_t2i_payload("a street", 1344, 768, model="fal-ai/flux-2/klein/9b", negative_prompt="blurry")
    assert "negative_prompt" not in klein
    qwen = build_t2i_payload(
        "a street", 1344, 768, model="alibaba/qwen-image-2.1/text-to-image", negative_prompt="blurry", seed=5
    )
    assert qwen == {
        "prompt": "a street",
        "negative_prompt": "blurry",
        "image_size": {"width": 1344, "height": 768},
        "num_images": 1,
        "output_format": "png",
        "seed": 5,
    }
    assert build_t2i_payload("a street", 1344, 768, negative_prompt="blurry", seed=5) == qwen
    assert build_t2i_payload("a street", 64, 64, model="other/model")["negative_prompt"] == ""


def test_edit_payload_omits_negative_prompt_and_caps_images_for_klein():
    urls = [f"https://cdn.example/ref{i}.png" for i in range(1, 7)]
    klein = build_edit_payload("side view", urls, 768, 1344, model=KLEIN_EDIT, negative_prompt="blurry", seed=2)
    assert klein == {
        "prompt": "side view",
        "image_urls": urls[:4],
        "image_size": {"width": 768, "height": 1344},
        "num_images": 1,
        "output_format": "png",
        "seed": 2,
    }
    qwen = build_edit_payload("side view", urls, 768, 1344, model=QWEN_EDIT, negative_prompt="blurry", seed=2)
    assert qwen == {
        "prompt": "side view",
        "image_urls": urls,
        "negative_prompt": "blurry",
        "image_size": {"width": 768, "height": 1344},
        "num_images": 1,
        "output_format": "png",
        "seed": 2,
    }
    assert build_edit_payload("side view", urls, 768, 1344, negative_prompt="blurry", seed=2) == qwen


def test_image_generators_send_the_model_schema_and_reserve_its_price(fake_fal):
    fake = fake_fal(result={"images": [{"url": OUT_PNG}]})
    png = generate_fal_image_t2i("a street", 1000, 1000, negative_prompt="blurry", seed=1)
    assert png == PNG_BYTES
    endpoint, payload = fake.submits[0]
    assert endpoint == Z_IMAGE
    assert "negative_prompt" not in payload
    assert payload["image_size"] == {"width": 1000, "height": 1000}
    assert episode_budget().spent == pytest.approx(0.005)

    refs = [b"ref-%d" % i for i in range(6)]
    edit_fal_image("turn", refs, 1000, 2000, negative_prompt="blurry", seed=1)
    endpoint, payload = fake.submits[1]
    assert endpoint == KLEIN_EDIT
    assert "negative_prompt" not in payload
    assert len(payload["image_urls"]) == 4
    assert len(fake.uploads) == 4
    assert episode_budget().spent == pytest.approx(0.005 + 0.022)

    generate_fal_image_t2i("a street", 1000, 1000, negative_prompt="blurry", model="alibaba/qwen-image-2.1/text-to-image")
    endpoint, payload = fake.submits[2]
    assert endpoint == "alibaba/qwen-image-2.1/text-to-image"
    assert payload["negative_prompt"] == "blurry"
    assert episode_budget().spent == pytest.approx(0.005 + 0.022 + 0.03)


# --- prices ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "per_second"),
    [
        (None, 0.05),
        ("", 0.05),
        ("some/unknown-video", 0.05),
        (GROK_I2V, 0.01),
        (GROK_R2V, 0.01),
        (H3_TURBO_I2V, 0.025),
        (H3_TURBO_R2V, 0.05),
        (H3_I2V, 0.05),
        (H3_R2V, 0.05),
        (H3_MAX_I2V, 0.05),
        ("minimax/h3-max/reference-to-video", 0.05),
        (HAILUO, 0.045),
        (KLING_R2V, 0.112),
        ("fal-ai/kling-video/o1/standard/reference-to-video", 0.084),
    ],
)
def test_video_price_lookup(model, per_second):
    assert estimate_video_usd(10, model) == pytest.approx(per_second * 10)
    assert estimate_video_usd(10, model=model) == pytest.approx(per_second * 10)


def test_video_price_keeps_the_legacy_call_and_env_override(monkeypatch):
    assert estimate_video_usd(6) == pytest.approx(0.30)
    assert estimate_video_usd(0.5, GROK_I2V) == pytest.approx(0.01)
    assert estimate_video_usd(6, " /XAI/Grok-Imagine-Video/v1.5/image-to-video/ ") == pytest.approx(0.06)
    monkeypatch.setenv("FAL_PRICE_VIDEO_PER_SEC_USD", "0.2")
    assert estimate_video_usd(6) == pytest.approx(1.2)
    assert estimate_video_usd(6, GROK_I2V) == pytest.approx(1.2)
    monkeypatch.setenv("FAL_PRICE_VIDEO_PER_SEC_USD", "not-a-number")
    assert estimate_video_usd(6, GROK_I2V) == pytest.approx(0.06)
    assert estimate_video_usd(6) == pytest.approx(0.30)


def test_image_price_lookup_and_env_override(monkeypatch):
    assert estimate_image_usd() == pytest.approx(0.03)
    assert estimate_image_usd("some/unknown-image", 2000, 2000) == pytest.approx(0.03)
    assert estimate_image_usd(Z_IMAGE) == pytest.approx(0.005)
    assert estimate_image_usd(Z_IMAGE, 2000, 1000) == pytest.approx(0.01)
    assert estimate_image_usd(Z_IMAGE, 1344, 768) == pytest.approx(0.005 * 1344 * 768 / 1e6)
    assert estimate_image_usd("fal-ai/flux-2/klein/9b", 1000, 1000) == pytest.approx(0.006)
    assert estimate_image_usd(KLEIN_EDIT, 1000, 1000) == pytest.approx(0.011)
    assert estimate_image_usd(model=KLEIN_EDIT, width=1000, height=None) == pytest.approx(0.011)
    assert estimate_image_usd(QWEN_EDIT, 1000, 1000) == pytest.approx(0.03)
    monkeypatch.setenv("FAL_PRICE_IMAGE_USD", "0.5")
    assert estimate_image_usd() == pytest.approx(0.5)
    assert estimate_image_usd(Z_IMAGE, 2000, 1000) == pytest.approx(0.5)


def test_billed_seconds_follow_the_requested_duration():
    assert fal_video_request_seconds(GROK_I2V, 3.2) == 4.0
    assert fal_video_request_seconds(GROK_R2V, 3.2, "r2v") == 4.0
    assert fal_video_request_seconds(H3_I2V, 3.2, "fl2v") == 5.0
    assert fal_video_request_seconds(H3_TURBO_I2V, 3.2) == pytest.approx(3.2)
    assert fal_video_request_seconds(HAILUO, 3.2) == 6.0
    assert fal_video_request_seconds(HAILUO, 8) == 10.0
    assert fal_video_request_seconds(KLING_R2V, 2.2, "r2v") == 3.0


# --- generate_fal_video ---------------------------------------------------


def test_video_uses_the_default_i2v_model_and_bills_the_requested_seconds(fake_fal, tmp_path):
    fake = fake_fal()
    dest = generate_fal_video(
        "fl2v",
        "pan right",
        duration_s=3.2,
        first_frame_png=b"first-frame",
        last_frame_png=b"last-frame",
        negative_prompt="text",
        seed=4,
        out_path=tmp_path / "clip.mp4",
    )
    assert dest.read_bytes() == MP4_BYTES
    assert fake.endpoints == [H3_TURBO_I2V]
    payload = fake.submits[0][1]
    assert payload == {
        "prompt": "pan right",
        "image_url": "https://cdn.example/up/1-first.png",
        "resolution": "480P",
        "duration": 3.2,
        "prompt_expansion_mode": "disabled",
        "end_image_url": "https://cdn.example/up/2-last.png",
        "seed": 4,
    }
    assert episode_budget().spent == pytest.approx(3.2 * 0.025)


def test_video_resolution_comes_from_config_or_the_argument(fake_fal, tmp_path, monkeypatch):
    fake = fake_fal()
    monkeypatch.setenv("FAL_VIDEO_RESOLUTION", "720p")
    generate_fal_video("i2v", "p", first_frame_png=b"first-frame", out_path=tmp_path / "a.mp4")
    generate_fal_video(
        "i2v",
        "p",
        first_frame_png=b"first-frame",
        out_path=tmp_path / "b.mp4",
        fal_config={"video_resolution": "1080p"},
    )
    generate_fal_video(
        "i2v",
        "p",
        first_frame_png=b"first-frame",
        out_path=tmp_path / "c.mp4",
        fal_config={"video_resolution": "1080p"},
        resolution="480p",
    )
    assert [payload["resolution"] for _endpoint, payload in fake.submits] == ["768P", "1080P", "480P"]


def test_i2v_falls_back_to_minimax_h3_with_its_own_payload(fake_fal, tmp_path, capsys):
    fake = fake_fal(fail=(H3_TURBO_I2V,))
    dest = generate_fal_video(
        "fl2v",
        "pan right",
        duration_s=3.2,
        first_frame_png=b"first-frame",
        last_frame_png=b"last-frame",
        negative_prompt="text",
        seed=4,
        out_path=tmp_path / "clip.mp4",
    )
    assert dest.read_bytes() == MP4_BYTES
    assert fake.endpoints == [H3_TURBO_I2V, H3_I2V]
    assert fake.submits[0][1]["duration"] == pytest.approx(3.2)
    assert fake.submits[1][1] == {
        "prompt": "pan right",
        "image_url": "https://cdn.example/up/1-first.png",
        "resolution": "480P",
        "duration": 5,
        "prompt_expansion_mode": "disabled",
        "end_image_url": "https://cdn.example/up/2-last.png",
        "seed": 4,
    }
    assert len(fake.uploads) == 2
    # 3.2 s of H3 Max Turbo at 0.025 plus 5 s of H3 standard at 0.05.
    assert episode_budget().spent == pytest.approx(3.2 * 0.025 + 0.25)
    lines = [line for line in capsys.readouterr().out.splitlines() if "fal_fallback" in line]
    assert len(lines) == 1
    assert H3_TURBO_I2V in lines[0] and H3_I2V in lines[0] and "422" in lines[0]


def test_r2v_fallback_reuses_the_uploaded_references(fake_fal, tmp_path):
    fake = fake_fal(fail=(GROK_R2V,))
    generate_fal_video(
        "ref2va",
        "<<<image_1>>> walks through <<<image_2>>> toward <<<image_3>>>, <<<image_4>>>",
        duration_s=6.5,
        first_frame_png=b"first-frame",
        char_ref_pngs=[b"hero-sheet"],
        scene_ref_pngs=[b"plate"],
        seed=8,
        out_path=tmp_path / "clip.mp4",
    )
    assert fake.endpoints == [GROK_R2V, H3_R2V]
    urls = [
        "https://cdn.example/up/1-char-1.png",
        "https://cdn.example/up/2-scene-1.png",
        "https://cdn.example/up/3-scene-2.png",
    ]
    assert fake.submits[0][1] == {
        "prompt": "<IMAGE_0> walks through <IMAGE_1> toward <IMAGE_2>, <<<image_4>>>",
        "reference_image_urls": urls,
        "duration": 7,
        "aspect_ratio": "16:9",
        "resolution": "480p",
        "generate_audio": False,
    }
    assert fake.submits[1][1] == {
        "prompt": "Image 1 walks through Image 2 toward Image 3, <<<image_4>>>",
        "resolution": "480P",
        "aspect_ratio": "16:9",
        "duration": 7,
        "prompt_expansion_mode": "disabled",
        "reference_image_urls": urls,
        "seed": 8,
    }
    assert len(fake.uploads) == 3
    assert episode_budget().spent == pytest.approx(7 * 0.01 + 7 * 0.05)


def test_fallback_failure_surfaces_the_fallback_error(fake_fal, tmp_path):
    fake = fake_fal(fail=(H3_TURBO_I2V, H3_I2V))
    with pytest.raises(FalApiError, match="minimax/h3/image-to-video"):
        generate_fal_video("i2v", "p", first_frame_png=b"first-frame", out_path=tmp_path / "clip.mp4")
    assert fake.endpoints == [H3_TURBO_I2V, H3_I2V]


def test_budget_errors_are_never_retried_on_the_fallback(fake_fal, tmp_path, monkeypatch):
    # The cap is already spent: nothing is submitted.
    fake = fake_fal()
    reset_episode_budget(0.01)
    with pytest.raises(FalBudgetExceeded):
        generate_fal_video("i2v", "p", duration_s=6, first_frame_png=b"first-frame", out_path=tmp_path / "a.mp4")
    assert fake.submits == []
    assert fake.uploads == []

    # A budget error raised while the primary runs does not reach the fallback.
    reset_episode_budget(20.0)
    seen: list[str] = []

    def submit(self, endpoint_id, payload, *, timeout=None):
        seen.append(endpoint_id)
        raise FalBudgetExceeded("fal episode budget exceeded")

    monkeypatch.setattr(FalClient, "submit", submit)
    with pytest.raises(FalBudgetExceeded):
        generate_fal_video("i2v", "p", duration_s=6, first_frame_png=b"first-frame", out_path=tmp_path / "b.mp4")
    assert seen == [H3_TURBO_I2V]


def test_fallback_is_reserved_at_its_own_price_before_it_runs(fake_fal, tmp_path):
    # 6 s of H3 Max Turbo (0.15) fits in 0.20; 6 s of H3 standard (0.30) does not.
    fake = fake_fal(fail=(H3_TURBO_I2V,))
    reset_episode_budget(0.20)
    with pytest.raises(FalBudgetExceeded):
        generate_fal_video("i2v", "p", duration_s=6, first_frame_png=b"first-frame", out_path=tmp_path / "a.mp4")
    assert fake.endpoints == [H3_TURBO_I2V]
    assert episode_budget().spent == pytest.approx(0.15)


def test_explicit_model_is_not_retried(fake_fal, tmp_path):
    fake = fake_fal(fail=(H3_TURBO_I2V,))
    with pytest.raises(FalApiError, match="422"):
        generate_fal_video(
            "i2v",
            "she speaks",
            duration_s=3.2,
            first_frame_png=b"first-frame",
            model=H3_TURBO_I2V,
            out_path=tmp_path / "clip.mp4",
        )
    assert fake.endpoints == [H3_TURBO_I2V]
    assert episode_budget().spent == pytest.approx(3.2 * 0.025)


@pytest.mark.parametrize(
    ("mode", "config", "primary"),
    [
        ("i2v", {"video_fallback_model": H3_TURBO_I2V}, H3_TURBO_I2V),
        ("i2v", {"video_fallback_model": " minimax/h3-max-turbo/image-to-video/ "}, H3_TURBO_I2V),
        ("i2v", {"video_i2v_model": H3_I2V}, H3_I2V),
        ("r2v", {"video_r2v_fallback_model": GROK_R2V}, GROK_R2V),
        ("r2v", {"video_r2v_model": H3_R2V}, H3_R2V),
    ],
)
def test_fallback_is_skipped_when_equal_to_the_primary(fake_fal, tmp_path, mode, config, primary):
    fake = fake_fal(fail=(primary,))
    with pytest.raises(FalApiError, match="422"):
        generate_fal_video(
            mode,
            "p",
            first_frame_png=b"first-frame",
            char_ref_pngs=[b"hero-sheet"],
            out_path=tmp_path / "clip.mp4",
            fal_config=config,
        )
    assert fake.endpoints == [primary]


def test_fallback_is_skipped_when_empty(fake_fal, tmp_path, monkeypatch):
    # Config and env never resolve to an empty id today, so blank the default itself.
    monkeypatch.setitem(fal_models._CONFIG_FIELDS, "video_fallback_model", ("FAL_VIDEO_FALLBACK_MODEL", ""))
    assert resolve_fal_value("video_fallback_model") == ""
    fake = fake_fal(fail=(H3_TURBO_I2V,))
    with pytest.raises(FalApiError, match="422"):
        generate_fal_video("i2v", "p", first_frame_png=b"first-frame", out_path=tmp_path / "clip.mp4")
    assert fake.endpoints == [H3_TURBO_I2V]


def test_missing_first_frame_is_not_billed_or_retried(fake_fal, tmp_path):
    fake = fake_fal()
    with pytest.raises(FalApiError, match="requires a first frame"):
        generate_fal_video("i2v", "p", out_path=tmp_path / "clip.mp4")
    assert fake.submits == []
    assert episode_budget().spent == 0.0


def test_target_audio_is_uploaded_as_wav_for_the_lipsync_model(fake_fal, tmp_path):
    fake = fake_fal()
    wav = tmp_path / "line.wav"
    wav.write_bytes(b"RIFF....WAVEfmt ")
    lipsync = resolve_fal_value("video_lipsync_model")
    generate_fal_video(
        "i2v",
        "she speaks",
        duration_s=2.41,
        first_frame_png=b"first-frame",
        target_audio=wav,
        model=lipsync,
        seed=5,
        out_path=tmp_path / "clip.mp4",
    )
    audio_upload = next(doc for doc in fake.uploads if doc["content_type"] == "audio/wav")
    assert audio_upload["file_name"].endswith(".wav")
    endpoint, payload = fake.submits[0]
    assert endpoint == H3_TURBO_I2V
    assert payload["target_audio_url"].startswith("https://cdn.example/up/")
    assert payload["target_audio_url"].endswith(".wav")
    assert payload["duration"] == pytest.approx(2.41)
    assert payload["prompt_expansion_mode"] == "disabled"
    assert payload["resolution"] == "480P"
    assert payload["seed"] == 5
    assert episode_budget().spent == pytest.approx(2.41 * 0.025)


def test_target_audio_reaches_only_the_fallback_when_the_primary_has_no_field(fake_fal, tmp_path):
    fake = fake_fal(fail=(GROK_I2V,))
    generate_fal_video(
        "i2v",
        "she speaks",
        duration_s=5,
        first_frame_png=b"first-frame",
        target_audio=b"RIFF-wav-bytes",
        out_path=tmp_path / "clip.mp4",
        fal_config={"video_i2v_model": GROK_I2V},
    )
    assert fake.endpoints == [GROK_I2V, H3_I2V]
    assert "target_audio_url" not in fake.submits[0][1]
    assert fake.submits[1][1]["target_audio_url"].endswith("target-audio.wav")
    assert [doc["content_type"] for doc in fake.uploads].count("audio/wav") == 1


def test_target_audio_is_refused_when_no_endpoint_accepts_it(fake_fal, tmp_path):
    fake = fake_fal()
    with pytest.raises(FalApiError, match="no target_audio input"):
        generate_fal_video(
            "i2v",
            "p",
            first_frame_png=b"first-frame",
            target_audio=b"RIFF-wav-bytes",
            model=GROK_I2V,
            out_path=tmp_path / "clip.mp4",
        )
    assert fake.submits == []
    assert fake.uploads == []
    assert episode_budget().spent == 0.0


def test_dry_run_ignores_the_new_arguments_and_spends_nothing(fake_fal, tmp_path, monkeypatch):
    fake = fake_fal()
    monkeypatch.setenv("FAL_DRY_RUN", "1")
    dest = generate_fal_video(
        "i2v",
        "p",
        duration_s=1.0,
        target_audio=b"RIFF-wav-bytes",
        model=H3_TURBO_I2V,
        resolution="480p",
        out_path=tmp_path / "clip.mp4",
    )
    assert b"ftyp" in dest.read_bytes()[:32]
    assert fake.submits == [] and fake.uploads == []
    assert episode_budget().spent == 0.0
