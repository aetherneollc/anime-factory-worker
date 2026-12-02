"""fal scene plates: the style block must not name people, since Z-Image has no negative prompt."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from anime_factory.models import STYLE_PREFIX_LOCATION  # noqa: E402
from gpu_worker import stills  # noqa: E402
from gpu_worker.stills import fal_scene_plate_prompt  # noqa: E402


def test_plate_prompt_drops_the_character_clauses_and_keeps_the_rest():
    prompt = f"{STYLE_PREFIX_LOCATION}, hillside coast road at blue hour, wet asphalt, no people, no text"

    out = fal_scene_plate_prompt(prompt)

    for clause in ("cel-shaded characters", "clean skin", "clear pupil highlights", "hair with volume",
                   "clothing with a soft sheen", "illustrated fabric"):
        assert clause not in out
    assert out.startswith("Shinkai-like animated film frame, detailed painted backgrounds, painterly background, ")
    assert "volumetric light" in out
    assert "hillside coast road at blue hour, wet asphalt, no people, no text" in out
    assert out.endswith("deserted empty scenery with nobody in frame")


def test_plate_prompt_is_stable_when_applied_twice():
    once = fal_scene_plate_prompt(f"{STYLE_PREFIX_LOCATION}, seaside station after rain")

    assert fal_scene_plate_prompt(once) == once


def test_fal_still_sends_the_people_free_prompt_for_a_scene_plate(monkeypatch):
    sent: dict[str, str] = {}

    def fake_t2i(prompt, width, height, **kwargs):
        sent["prompt"] = prompt
        return b"png"

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_image_t2i", fake_t2i)

    stills._fal_still({"prompt": "seaside station after rain, no people", "_kind": "scene_plate", "image_size": "1280x720", "seed": 7})

    assert "cel-shaded characters" not in sent["prompt"]
    assert "hair with volume" not in sent["prompt"]
    assert "seaside station after rain, no people" in sent["prompt"]
    assert sent["prompt"].endswith("deserted empty scenery with nobody in frame")


def test_fal_still_leaves_a_character_prompt_alone(monkeypatch):
    sent: dict[str, str] = {}

    def fake_t2i(prompt, width, height, **kwargs):
        sent["prompt"] = prompt
        return b"png"

    monkeypatch.setattr("anime_factory.fal_models.generate_fal_image_t2i", fake_t2i)

    stills._fal_still({"prompt": "a girl with a black bob", "_kind": "character_sheet", "image_size": "1024x1024", "seed": 7})

    assert "cel-shaded characters" in sent["prompt"]
    assert "nobody in frame" not in sent["prompt"]
