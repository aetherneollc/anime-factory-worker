"""A SiliconFlow key that is out of credit must not fail a line while other keys work."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from anime_factory import tts  # noqa: E402
from anime_factory.tts import CosyVoiceClient, voiced_dummy_wav  # noqa: E402


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(status_by_key: dict[str, int], seen: list[str]):
    def urlopen(req, timeout=None):
        key = req.get_header("Authorization").removeprefix("Bearer ")
        seen.append(key)
        status = status_by_key.get(key, 200)
        if status != 200:
            raise HTTPError(req.full_url, status, "refused", {}, None)
        return _Response(voiced_dummy_wav(0.8))

    return urlopen


def test_speech_moves_to_the_next_key_when_one_is_out_of_credit(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(tts, "urlopen", _fake_urlopen({"k1": 402, "k2": 429}, seen))
    client = CosyVoiceClient(["k1", "k2", "k3"], live=True)

    wav = client.speech("雨停了。", "FunAudioLLM/CosyVoice2-0.5B:anna")

    assert wav[:4] == b"RIFF"
    assert seen == ["k1", "k2", "k3"]


def test_speech_raises_when_every_key_is_refused(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(tts, "urlopen", _fake_urlopen({"k1": 402, "k2": 402}, seen))
    client = CosyVoiceClient(["k1", "k2"], live=True)

    with pytest.raises(HTTPError) as caught:
        client.speech("雨停了。", "FunAudioLLM/CosyVoice2-0.5B:anna")

    assert caught.value.code == 402
    assert seen == ["k1", "k2"]


def test_speech_does_not_retry_a_request_error(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(tts, "urlopen", _fake_urlopen({"k1": 400}, seen))
    client = CosyVoiceClient(["k1", "k2"], live=True)

    with pytest.raises(HTTPError) as caught:
        client.speech("雨停了。", "FunAudioLLM/CosyVoice2-0.5B:anna")

    assert caught.value.code == 400
    assert seen == ["k1"]
