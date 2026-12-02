#!/usr/bin/env python3
"""Render one short film on fal.ai from a hand-written storyboard.

No control plane, no R2, no rented GPU. Stages are resumable: a file that
already exists is not paid for again.

    python tools/fal_demo_short.py stills
    python tools/fal_demo_short.py voice
    python tools/fal_demo_short.py video --line grok --shots s02,s04
    python tools/fal_demo_short.py review --line grok
    python tools/fal_demo_short.py compose

Every paid call is written to ``ledger.json`` with its endpoint and estimated
cost. A call that would pass ``--max-usd`` is refused before it is sent.
``FAL_KEY`` and ``SILICONFLOW_API_KEYS`` come from the environment or ``.env``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_ROOT / "python"))

from anime_factory.config import load_dotenv, siliconflow_keys  # noqa: E402
from anime_factory.fal_client import (  # noqa: E402
    FalClient,
    estimate_image_usd,
    estimate_video_usd,
    media_url_from_result,
)
from anime_factory.fal_models import (  # noqa: E402
    build_edit_payload,
    build_i2v_payload,
    build_t2i_payload,
    fal_video_request_seconds,
)
from anime_factory.models import SHINKAI_LIGHTING_SCENE, STYLE_PREFIX_CHARACTER, TTS_MODEL  # noqa: E402

T2I_MODEL = "fal-ai/z-image/turbo"
EDIT_MODEL = "fal-ai/flux-2/klein/9b/edit"
VIDEO_LINES = {
    "grok": "xai/grok-imagine-video/v1.5/image-to-video",
    "h3turbo": "minimax/h3-max-turbo/image-to-video",
    "h3": "minimax/h3/image-to-video",
}
LIPSYNC_LINE = "h3turbo"
VIDEO_RESOLUTION = "480p"
MASTER_SIZE = (1344, 768)
FRAME_SIZE = (1280, 720)
VOICE_LEAD_S = 0.5
DIALOGUE_LEAD_S = 0.35
VOICE_TAIL_S = 0.6
VOICE_GAIN_DB = 9  # CosyVoice peaks near -15 dBFS; lift the lines to about -6
AMBIENCE_GAIN_DB = 4  # the clips' own ambience sits around -40 dBFS mean
BORROWED_AMBIENCE_CUT_DB = 6
NO_TEXT = "no text, no letters, no watermark, no logo"
# Z-Image Turbo takes no negative prompt, and the production location prefix names
# "cel-shaded characters", skin and hair, so it draws a person into every empty plate.
# Scenery stills use this character-free block instead.
SCENERY_STYLE = (
    "Shinkai-like animated film background art, detailed hand-painted scenery, painterly background, "
    f"{SHINKAI_LIGHTING_SCENE}, deserted empty scenery with nobody in frame"
)


class BudgetStop(RuntimeError):
    """The next call would pass the spend cap."""


class Ledger:
    def __init__(self, path: Path, cap: float) -> None:
        self.path = path
        self.cap = float(cap)
        self.rows: list[dict[str, Any]] = []
        if path.is_file():
            self.rows = json.loads(path.read_text(encoding="utf-8"))

    @property
    def spent(self) -> float:
        return round(sum(float(row.get("usd") or 0.0) for row in self.rows), 6)

    def check(self, usd: float, label: str) -> None:
        if self.spent + usd > self.cap + 1e-9:
            raise BudgetStop(f"{label}: {self.spent:.3f} spent + {usd:.3f} next > cap {self.cap:.2f} USD")

    def add(self, **row: Any) -> None:
        self.rows.append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **row})
        self.path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=1), encoding="utf-8")


def run(cmd: list[str]) -> None:
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {done.stderr[-1200:]}")


def probe(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    doc = json.loads(out.stdout)
    video = next((s for s in doc.get("streams", []) if s.get("codec_type") == "video"), {})
    return {
        "duration": float(doc.get("format", {}).get("duration") or 0.0),
        "width": int(video.get("width") or 0),
        "height": int(video.get("height") or 0),
        "fps": str(video.get("r_frame_rate") or ""),
        "has_audio": any(s.get("codec_type") == "audio" for s in doc.get("streams", [])),
    }


# --- payloads come from the worker adapters in anime_factory.fal_models ---

def t2i_payload(prompt: str, size: tuple[int, int], seed: int) -> dict[str, Any]:
    return build_t2i_payload(prompt, size[0], size[1], model=T2I_MODEL, seed=seed)


def edit_payload(prompt: str, urls: list[str], size: tuple[int, int], seed: int) -> dict[str, Any]:
    return build_edit_payload(prompt, urls, size[0], size[1], model=EDIT_MODEL, seed=seed)


def h3_prompt(shot: dict[str, Any]) -> str:
    """MiniMax H3 three-field prompt for a single-shot image-to-video clip."""
    body = shot["motion"]
    if shot.get("delivery") == "dialogue" and shot.get("line"):
        body += f' A teenage girl with a soft, clear, unhurried voice (S1) says: <d>[Chinese] {shot["line"]}</d>'
    return (
        "integrated_multimodal_description: For the target video, at 0.00 seconds into the target video, "
        f"<Picture 1> (from [Shot 1]) is fully referenced. [Shot 1] Hand-drawn 2D anime film, cinematic, {body}\n"
        f"overall_soundscape: {shot.get('sound') or 'Quiet ambient air.'}\n"
        "non_diegetic_music: N/A"
    )


def video_payload(line: str, shot: dict[str, Any], image_url: str, duration: float, audio_url: str | None, seed: int) -> dict[str, Any]:
    if line == "grok":
        prompt = f"{shot['motion']} Hand-drawn 2D anime film look matching the first frame. {NO_TEXT}."
    else:
        prompt = h3_prompt(shot)
    return build_i2v_payload(
        model=VIDEO_LINES[line],
        prompt=prompt,
        image_url=image_url,
        duration_s=duration,
        seed=seed,
        resolution=VIDEO_RESOLUTION,
        target_audio_url=audio_url,
    )


class Demo:
    def __init__(self, board_path: Path, out: Path, cap: float) -> None:
        self.board = json.loads(board_path.read_text(encoding="utf-8"))
        self.out = out
        for sub in ("assets", "keyframes", "voice", "clips", "review", "final"):
            (out / sub).mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(out / "ledger.json", cap)
        self.client = FalClient()
        self.shots: list[dict[str, Any]] = self.board["shots"]

    # --- fal calls ---

    def _image(self, model: str, payload: dict[str, Any], dest: Path, label: str) -> Path:
        if dest.is_file() and dest.stat().st_size > 10000:
            return dest
        size = payload["image_size"]
        usd = estimate_image_usd(model, size["width"], size["height"])
        self.ledger.check(usd, label)
        started = time.time()
        result = self.client.submit(model, payload, timeout=240)
        url = media_url_from_result(result)
        dest.write_bytes(self.client.download(url))
        self.ledger.add(kind="image", label=label, model=model, usd=round(usd, 5), seconds=round(time.time() - started, 1), url=url, file=str(dest.relative_to(self.out)))
        print(json.dumps({"image": label, "model": model, "usd": round(usd, 5), "spent": self.ledger.spent}), flush=True)
        return dest

    def _upload(self, path: Path, content_type: str) -> str:
        return self.client.upload_bytes(path.read_bytes(), content_type=content_type, filename=path.name)

    # --- stages ---

    def stills(self, seed: int, redo: set[str], only: set[str]) -> None:
        """Master, plates, then one keyframe per shot. ``only`` limits the names drawn."""
        char = self.board["character"]
        assets = self.out / "assets"
        master = assets / "master.png"
        if "master" in redo:
            master.unlink(missing_ok=True)

        def want(name: str) -> bool:
            return not only or name in only

        if want("master"):
            self._draw_master(master, char, seed)
        for loc_id, text in self.board["locations"].items():
            plate = assets / f"plate_{loc_id}.png"
            if not want(f"plate_{loc_id}"):
                continue
            if f"plate_{loc_id}" in redo:
                plate.unlink(missing_ok=True)
            self._image(T2I_MODEL, t2i_payload(f"{SCENERY_STYLE}, {text}, {NO_TEXT}", FRAME_SIZE, seed), plate, f"plate_{loc_id}")
        for shot in self.shots:
            sid = shot["id"]
            if not want(sid):
                continue
            key = self.out / "keyframes" / f"{sid}.png"
            if sid in redo:
                key.unlink(missing_ok=True)
            spec = shot["keyframe"]
            plate = assets / f"plate_{shot['location']}.png"
            if spec["mode"] == "plate":
                if not key.is_file():
                    shutil.copyfile(plate, key)
            elif spec["mode"] == "t2i":
                self._image(T2I_MODEL, t2i_payload(f"{SCENERY_STYLE}, {spec['prompt']}, {NO_TEXT}", FRAME_SIZE, seed), key, f"key_{sid}")
            else:
                if key.is_file() and key.stat().st_size > 10000:
                    continue
                urls = [self._upload(master, "image/png"), self._upload(plate, "image/png")]
                prompt = (
                    f"{spec['prompt']} Keep her face, hair and outfit exactly as in image 1. "
                    f"One girl only. Hand-drawn 2D anime film frame, cel-shaded character on a painted background. {NO_TEXT}."
                )
                self._image(EDIT_MODEL, edit_payload(prompt, urls, FRAME_SIZE, seed + int(sid[1:]) + (1000 if sid in redo else 0)), key, f"key_{sid}")

    def _draw_master(self, master: Path, char: dict[str, Any], seed: int) -> None:
        self._image(
            T2I_MODEL,
            t2i_payload(
                f"{STYLE_PREFIX_CHARACTER}, character reference sheet on a plain off-white background, "
                f"left side a head-and-shoulders portrait, right side the same girl standing full body front view, "
                f"{char['identity']}, calm neutral expression, {NO_TEXT}",
                MASTER_SIZE,
                seed,
            ),
            master,
            "master",
        )

    def voice(self) -> dict[str, float]:
        from anime_factory.tts import CosyVoiceClient, wav_duration_seconds

        spec = self.board["voice"]
        tts = CosyVoiceClient(siliconflow_keys(), live=True)
        durations: dict[str, float] = {}
        for shot in self.shots:
            if not shot.get("line"):
                continue
            wav = self.out / "voice" / f"{shot['id']}.wav"
            if not wav.is_file():
                wav.write_bytes(tts.speech(shot["line"], f"{TTS_MODEL}:{spec['speaker']}", speed=float(spec.get("speed") or 1.0)))
            durations[shot["id"]] = round(wav_duration_seconds(wav.read_bytes()), 3)
            lead = DIALOGUE_LEAD_S if shot.get("delivery") == "dialogue" else VOICE_LEAD_S
            need = lead + durations[shot["id"]] + VOICE_TAIL_S
            if need > float(shot["duration"]):
                raise RuntimeError(f"{shot['id']}: line needs {need:.2f}s but the shot is {shot['duration']}s")
        (self.out / "voice" / "durations.json").write_text(json.dumps(durations, indent=1), encoding="utf-8")
        print(json.dumps({"voice": durations}), flush=True)
        return durations

    def _lipsync_wav(self, shot: dict[str, Any]) -> Path:
        """Full-shot WAV: lead-in silence, the line, then silence to the shot length."""
        src = self.out / "voice" / f"{shot['id']}.wav"
        dest = self.out / "voice" / f"{shot['id']}_lipsync.wav"
        if not dest.is_file():
            run(["ffmpeg", "-y", "-i", str(src), "-af", f"adelay={int(DIALOGUE_LEAD_S * 1000)}:all=1,apad",
                 "-t", f"{float(shot['duration']):.3f}", "-ar", "32000", "-ac", "1", str(dest)])
        return dest

    def video(self, line: str, only: set[str], seed: int, redo: bool) -> None:
        for shot in self.shots:
            sid = shot["id"]
            if only and sid not in only:
                continue
            use = LIPSYNC_LINE if shot.get("delivery") == "dialogue" and line == "auto" else line
            if use == "auto":
                raise RuntimeError("--line auto only decides dialogue shots; pass a line for the rest via selection.json")
            model = VIDEO_LINES[use]
            dest = self.out / "clips" / use / f"{sid}.mp4"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file() and not redo:
                continue
            duration = float(shot["duration"])
            audio_url = None
            if shot.get("delivery") == "dialogue" and use != "grok":
                audio_url = self._upload(self._lipsync_wav(shot), "audio/wav")
            image_url = self._upload(self.out / "keyframes" / f"{sid}.png", "image/png")
            payload = video_payload(use, shot, image_url, duration, audio_url, seed + int(sid[1:]) + (100 if redo else 0))
            billed = fal_video_request_seconds(model, duration, "i2v")
            usd = estimate_video_usd(billed, model)
            self.ledger.check(usd, f"{use}:{sid}")
            started = time.time()
            result = self.client.submit(model, payload, timeout=900)
            url = media_url_from_result(result)
            dest.write_bytes(self.client.download(url))
            meta = probe(dest)
            self.ledger.add(kind="video", label=f"{use}:{sid}", model=model, usd=round(usd, 5), billed_seconds=billed,
                            seconds=round(time.time() - started, 1), url=url, file=str(dest.relative_to(self.out)), probe=meta,
                            seed=result.get("seed"))
            print(json.dumps({"video": sid, "line": use, "usd": round(usd, 4), "spent": self.ledger.spent, **meta}), flush=True)

    def review(self, line: str) -> None:
        """One 2x2 contact sheet per clip: frames at 2%, 35%, 68% and 97%."""
        for clip in sorted((self.out / "clips" / line).glob("*.mp4")):
            meta = probe(clip)
            frames = []
            for index, at in enumerate((0.02, 0.35, 0.68, 0.97)):
                frame = self.out / "review" / f"{line}_{clip.stem}_{index}.jpg"
                run(["ffmpeg", "-y", "-ss", f"{meta['duration'] * at:.3f}", "-i", str(clip), "-frames:v", "1", "-q:v", "3", str(frame)])
                frames.append(frame)
            sheet = self.out / "review" / f"{line}_{clip.stem}.jpg"
            cmd = ["ffmpeg", "-y"]
            for frame in frames:
                cmd += ["-i", str(frame)]
            cmd += ["-filter_complex", "[0][1]hstack[a];[2][3]hstack[b];[a][b]vstack", "-q:v", "3", str(sheet)]
            run(cmd)
            for frame in frames:
                frame.unlink(missing_ok=True)
            print(json.dumps({"review": str(sheet), **meta}), flush=True)

    def _selected(self) -> dict[str, Path]:
        """``selection.json`` maps shot id to a line name. It must cover every shot."""
        path = self.out / "selection.json"
        if not path.is_file():
            raise RuntimeError(f"missing {path}: write {{\"s01\": \"grok\", ...}} after reviewing the clips")
        picks = json.loads(path.read_text(encoding="utf-8"))
        chosen: dict[str, Path] = {}
        for shot in self.shots:
            clip = self.out / "clips" / str(picks.get(shot["id"]) or "") / f"{shot['id']}.mp4"
            if not clip.is_file():
                raise RuntimeError(f"{shot['id']}: selected clip missing: {clip}")
            chosen[shot["id"]] = clip
        return chosen

    def _ambience(self, chosen: dict[str, Path], dest: Path) -> tuple[Path, dict[str, str]]:
        """Ambience bed cut from the clips' own generated sound, one piece per shot.

        A dialogue clip's track is the spoken line itself, so that shot borrows the bed of the
        nearest voice-over shot in the same location, a little quieter.
        """
        sources: dict[str, str] = {}
        for index, shot in enumerate(self.shots):
            sid = shot["id"]
            if shot.get("delivery") != "dialogue" and probe(chosen[sid]).get("has_audio"):
                sources[sid] = sid
                continue
            near = sorted(
                (other for other in self.shots
                 if other.get("delivery") != "dialogue" and other.get("location") == shot.get("location")
                 and probe(chosen[other["id"]]).get("has_audio")),
                key=lambda other: abs(self.shots.index(other) - index),
            )
            sources[sid] = near[0]["id"] if near else ""
        inputs: list[str] = []
        chains: list[str] = []
        for index, shot in enumerate(self.shots):
            dur = float(shot["duration"])
            source = sources[shot["id"]]
            if not source:
                inputs += ["-f", "lavfi", "-t", f"{dur:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
                chains.append(f"[{index}:a]atrim=duration={dur:.3f},asetpts=PTS-STARTPTS[b{index}]")
                continue
            inputs += ["-i", str(chosen[source])]
            gain = AMBIENCE_GAIN_DB - (0 if source == shot["id"] else BORROWED_AMBIENCE_CUT_DB)
            chains.append(
                f"[{index}:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=duration={dur:.3f},"
                f"asetpts=PTS-STARTPTS,volume={gain}dB,afade=t=in:st=0:d=0.15,"
                f"afade=t=out:st={dur - 0.15:.3f}:d=0.15[b{index}]"
            )
        joined = "".join(f"[b{i}]" for i in range(len(self.shots)))
        chains.append(f"{joined}concat=n={len(self.shots)}:v=0:a=1[bed]")
        run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "[bed]", str(dest)])
        return dest, sources

    def compose(self) -> Path:
        width, height, fps = int(self.board["width"]), int(self.board["height"]), int(self.board["fps"])
        chosen = self._selected()
        final = self.out / "final"
        slug = self.board["slug"]
        durations = json.loads((self.out / "voice" / "durations.json").read_text(encoding="utf-8"))
        total = sum(float(shot["duration"]) for shot in self.shots)

        # Picture: cover-scale, center-crop, constant fps, exact shot length (hold the last frame if short).
        inputs: list[str] = []
        chains: list[str] = []
        for index, shot in enumerate(self.shots):
            inputs += ["-i", str(chosen[shot["id"]])]
            dur = float(shot["duration"])
            chains.append(
                f"[{index}:v]scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                f"crop={width}:{height},setsar=1,fps={fps},tpad=stop_mode=clone:stop_duration=2,"
                f"trim=duration={dur:.3f},setpts=PTS-STARTPTS[v{index}]"
            )
        joined = "".join(f"[v{i}]" for i in range(len(self.shots)))
        chains.append(
            f"{joined}concat=n={len(self.shots)}:v=1:a=0,fade=t=in:st=0:d=0.5,"
            f"fade=t=out:st={total - 0.8:.3f}:d=0.8,format=yuv420p[vout]"
        )
        clean = final / f"{slug}.clean.mp4"
        run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(chains), "-map", "[vout]", "-an",
             "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-r", str(fps), str(clean)])

        # Voice stem: every line at its shot start plus the lead-in.
        cues: list[tuple[float, float, str]] = []
        audio_inputs = ["-f", "lavfi", "-t", f"{total:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
        audio_chains: list[str] = []
        cursor = 0.0
        voiced = 0
        for shot in self.shots:
            if shot.get("line"):
                lead = DIALOGUE_LEAD_S if shot.get("delivery") == "dialogue" else VOICE_LEAD_S
                start = cursor + lead
                voiced += 1
                audio_inputs += ["-i", str(self.out / "voice" / f"{shot['id']}.wav")]
                audio_chains.append(
                    f"[{voiced}:a]aresample=48000,aformat=channel_layouts=stereo,adelay={int(start * 1000)}:all=1[a{voiced}]"
                )
                cues.append((start, start + float(durations[shot["id"]]) + 0.25, shot["line"]))
            cursor += float(shot["duration"])
        mix = "[0:a]" + "".join(f"[a{i}]" for i in range(1, voiced + 1))
        audio_chains.append(
            f"{mix}amix=inputs={voiced + 1}:normalize=0:duration=first,volume={VOICE_GAIN_DB}dB,alimiter=limit=0.89[aout]"
        )
        stem = final / f"{slug}.voice.wav"
        run(["ffmpeg", "-y", *audio_inputs, "-filter_complex", ";".join(audio_chains), "-map", "[aout]", str(stem)])
        bed, bed_sources = self._ambience(chosen, final / f"{slug}.ambience.wav")

        ass = final / f"{slug}.zh.ass"
        ass.write_text(_ass(width, height, cues), encoding="utf-8")
        out = final / f"{slug}.mp4"
        escaped = str(ass).replace("\\", "/").replace(":", "\\:")
        run(["ffmpeg", "-y", "-i", str(clean), "-i", str(stem), "-i", str(bed), "-filter_complex",
             f"[0:v]ass='{escaped}'[v];[1:a][2:a]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.89[a]",
             "-map", "[v]", "-map", "[a]", "-c:v", "libx264",
             "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
             "-movflags", "+faststart", "-shortest", str(out)])
        manifest = {
            "title": self.board["title"],
            "final": str(out),
            "clean_picture": str(clean),
            "voice_stem": str(stem),
            "subtitles": str(ass),
            "ambience_stem": str(bed),
            "ambience_sources": bed_sources,
            "probe": probe(out),
            "planned_seconds": total,
            "shots": [
                {"id": s["id"], "duration": s["duration"], "clip": str(chosen[s["id"]].relative_to(self.out)),
                 "line": s.get("line") or "", "delivery": s.get("delivery")}
                for s in self.shots
            ],
            "spent_usd_estimate": self.ledger.spent,
        }
        (final / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"final": str(out), **manifest["probe"], "spent": self.ledger.spent}, ensure_ascii=False), flush=True)
        return out


def _ass_time(seconds: float) -> str:
    cs = int(round(max(0.0, seconds) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _ass(width: int, height: int, cues: list[tuple[float, float, str]]) -> str:
    head = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {width}\nPlayResY: {height}\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Noto Sans CJK SC,27,&H00FFFFFF,&H00FFFFFF,&H00202020,&H80000000,0,0,0,0,100,100,1,0,1,2,0.6,2,30,30,26,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    rows = [f"Dialogue: 0,{_ass_time(a)},{_ass_time(b)},Default,,0,0,0,,{text}" for a, b, text in cues]
    return head + "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("stage", choices=["stills", "voice", "video", "review", "compose"])
    parser.add_argument("--storyboard", default=str(_ROOT / "tools" / "fal_demo_storyboard.json"))
    parser.add_argument("--out", default=str(_ROOT / "work" / "fal-demo"))
    parser.add_argument("--max-usd", type=float, default=5.0)
    parser.add_argument("--line", default="grok", choices=[*VIDEO_LINES, "auto"])
    parser.add_argument("--shots", default="", help="comma-separated shot ids; empty means all")
    parser.add_argument("--redo", default="", help="stills: comma-separated ids to redraw (master, plate_<id>, s02); video: any value re-renders")
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args(argv)

    load_dotenv()
    demo = Demo(Path(args.storyboard), Path(args.out), args.max_usd)
    only = {item.strip() for item in args.shots.split(",") if item.strip()}
    redo = {item.strip() for item in args.redo.split(",") if item.strip()}
    try:
        if args.stage == "stills":
            demo.stills(args.seed, redo, only)
        elif args.stage == "voice":
            demo.voice()
        elif args.stage == "video":
            demo.video(args.line, only, args.seed, bool(redo))
        elif args.stage == "review":
            demo.review(args.line)
        else:
            demo.compose()
    except BudgetStop as exc:
        print(json.dumps({"budget_stop": str(exc)}), flush=True)
        return 3
    print(json.dumps({"stage": args.stage, "spent_usd_estimate": demo.ledger.spent, "cap": args.max_usd}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
