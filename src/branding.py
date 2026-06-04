from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .utils.ffmpeg import has_audio_stream, require_tool

logger = logging.getLogger(__name__)


def extract_gdrive_id(url_or_id: str) -> str | None:
    s = (url_or_id or "").strip()
    m = re.search(r"/file/d/([^/]+)/", s)
    if m:
        return m.group(1)
    m = re.search(r"[?&]id=([^&]+)", s)
    if m:
        return m.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{20,}", s):
        return s
    return None


@dataclass(frozen=True)
class BrandingAssets:
    intro: Path | None
    outro: Path | None
    transitions: list[Path]

    @property
    def enabled(self) -> bool:
        return bool(self.intro or self.outro or self.transitions)


class BrandingPresetStore:
    """
    Preset registry. Only M1 is wired with assets right now.
    Other presets are placeholders to fill later.
    """

    def __init__(self) -> None:
        # Active presets exposed in localhost dropdowns: QS, GD, CL, CB, none.
        # Each preset has two variants:
        # - recap60 (16:9)
        # - 30s (9:16; user wrote "6:19")
        self._data: dict[str, dict[str, dict[str, list[str] | str | None]]] = {
            "qs": {
                "recap60": {
                    "intro": "https://drive.google.com/file/d/1ymUdf5WK9G_AaWpYJ7a5zz53PxII5Fua/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1jFGRhNJ7W258v5RW4VPZY0QKRiPWTyO3/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1uErICBOZBtiQ3BV1anniL_B6zp4Q8gId/view?usp=sharing"],
                },
                "30s": {
                    "intro": "https://drive.google.com/file/d/1t3szs_Z-xuR_2pF-poU8yHA9N3CYFm_H/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1He0LPx582jA-0jKl9fmtUenCQv5saUdU/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1iYc2vbsezSgNVM125u0Wkxh1X-8XHqAY/view?usp=sharing"],
                },
            },
            "gd": {
                "recap60": {
                    "intro": "https://drive.google.com/file/d/1U1Slv2QePq3mt6nV6foDsFoG-arss-dE/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/16i_KIrYRTXZmU8FJxNC7wHHXuDCiKtBz/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1S7FNb0cGknA3k7KVLufwDKUYB6ducrdj/view?usp=sharing"],
                },
                "30s": {
                    "intro": "https://drive.google.com/file/d/1aJ4yD5J6qvwMkArOqKQVTYgRUd-ixZzm/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1n8NDUpvTO-GM5qnV4eIpPrMOqNjuPlSx/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1SJXjqYe7Egx1OzjSgeEcA4lScJuHtezI/view?usp=sharing"],
                },
            },
            "cl": {
                "recap60": {
                    "intro": "https://drive.google.com/file/d/1-q2NqiuY0KH69AOPsRmlLzd07CZg_ZEg/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1YwAQkfhxGq2HTod9C3JTRF8k54sHeASH/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1j4PHwxU1KLOcgFRA9eAK9pfivtGLe56s/view?usp=sharing"],
                },
                "30s": {
                    "intro": "https://drive.google.com/file/d/1zRrf8LWlm1h_Z67ieBflGchdLAXqMzF6/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1HAq_PJQ4dL1Q-XMg1N3XtRf42r9hrTEn/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/14BpZPp1fcPxmO6WY4WfVUQ_f32uHR63X/view?usp=sharing"],
                },
            },
            "cb": {
                "recap60": {
                    "intro": "https://drive.google.com/file/d/1vi-s0vt17O6QUg4gGH9Urrxp2C6krJf7/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1AV9KvaLHquTwyDIUVGPSk5bkx-skjoE9/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1GwXTafK3ZGM_jJO9NRVo4YJqqFo-rkKq/view?usp=sharing"],
                },
                "30s": {
                    "intro": "https://drive.google.com/file/d/1px0gQo-GlqZvSPsFsjv7aOgHE-hRV32t/view?usp=sharing",
                    "outro": "https://drive.google.com/file/d/1b7joyvbnDJZUKwSoasLT8yP8Z-xfEpHE/view?usp=sharing",
                    "transitions": ["https://drive.google.com/file/d/1p7jOxyoRccdH8rl5TcTKR5md11ms64jh/view?usp=sharing"],
                },
            },
            # Backward-compatible aliases (not shown in UI anymore).
            "m1": {},  # alias to qs
            "gdd": {},  # alias to gd
            "none": {"recap60": {"intro": None, "outro": None, "transitions": []}, "30s": {"intro": None, "outro": None, "transitions": []}},
        }

    def resolve_urls(self, *, preset: str, kind: str) -> tuple[str | None, str | None, list[str]]:
        p = (preset or "none").strip().lower()
        k = "recap60" if kind == "recap60" else "30s"
        # aliases
        if p == "m1":
            p = "qs"
        if p == "gdd":
            p = "gd"
        bucket = self._data.get(p) or self._data["none"]
        spec = bucket.get(k) or {"intro": None, "outro": None, "transitions": []}
        intro = spec.get("intro") if isinstance(spec.get("intro"), str) else None
        outro = spec.get("outro") if isinstance(spec.get("outro"), str) else None
        trans = spec.get("transitions") if isinstance(spec.get("transitions"), list) else []
        trans = [t for t in trans if isinstance(t, str) and t.strip()]
        return intro, outro, trans

    def resolve_component_urls(self, *, preset: str, kind: str, component: str) -> str | list[str] | None:
        intro, outro, trans = self.resolve_urls(preset=preset, kind=kind)
        c = (component or "").strip().lower()
        if c == "intro":
            return intro
        if c == "outro":
            return outro
        if c == "transitions":
            return trans
        raise ValueError(f"Unknown component: {component}")


PRESETS = BrandingPresetStore()


def _download_gdrive(file_id: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "gdown", file_id, "-O", str(out_path)]
    subprocess.check_call(cmd)


def _pick_ext(path: Path) -> str:
    suffix = path.suffix.lower().lstrip(".")
    if suffix in {"mp4", "mov", "mkv", "webm"}:
        return suffix
    return "mp4"


def download_branding_assets(
    *,
    opening_preset: str,
    closing_preset: str,
    transition_preset: str,
    kind: str,
    cache_dir: str | Path,
) -> BrandingAssets:
    """
    Downloads branding assets into cache_dir. If a download fails, falls back to no-branding.
    kind: recap60 | 30s
    """
    cache_dir = Path(cache_dir)
    opening_preset = (opening_preset or "none").strip().lower()
    closing_preset = (closing_preset or "none").strip().lower()
    transition_preset = (transition_preset or "none").strip().lower()

    intro_url = PRESETS.resolve_component_urls(preset=opening_preset, kind=kind, component="intro")
    outro_url = PRESETS.resolve_component_urls(preset=closing_preset, kind=kind, component="outro")
    transition_urls = PRESETS.resolve_component_urls(preset=transition_preset, kind=kind, component="transitions")
    if not isinstance(transition_urls, list):
        transition_urls = []

    if opening_preset == "none" and closing_preset == "none" and transition_preset == "none":
        return BrandingAssets(intro=None, outro=None, transitions=[])

    def fetch(u: str | None, name: str) -> Path | None:
        if not u:
            return None
        file_id = extract_gdrive_id(u)
        if not file_id:
            logger.warning("Branding asset URL parse failed (%s): %s", name, u)
            return None
        out_path = cache_dir / f"{file_id}.mp4"
        if out_path.exists() and out_path.stat().st_size > 1024:
            return out_path
        try:
            _download_gdrive(file_id, out_path)
            return out_path if out_path.exists() else None
        except Exception as e:
            logger.warning("Branding asset download failed (%s): %s", name, e)
            return None

    intro_p = fetch(intro_url, "intro")
    outro_p = fetch(outro_url, "outro")
    trans_ps: list[Path] = []
    for idx, u in enumerate(list(transition_urls)):
        p = fetch(u, f"transition_{idx+1}")
        if p:
            trans_ps.append(p)

    # If any required bits are missing, degrade gracefully (still allow partial).
    return BrandingAssets(intro=intro_p, outro=outro_p, transitions=trans_ps)


def asset_has_audio(path: str | Path) -> bool:
    try:
        return bool(has_audio_stream(path))
    except Exception:
        return True


def validate_ffmpeg_available() -> None:
    require_tool("ffmpeg")


def normalize_branding_asset(
    *,
    src_path: str | Path,
    cache_dir: str | Path,
    target_w: int,
    target_h: int,
    kind: str,
    enable_deband: bool,
    enable_dither: bool,
) -> tuple[Path, int]:
    """
    Create a single high-quality normalized intermediate for a branding asset, to avoid repeated lossy re-encodes.
    Uses ProRes 422 HQ + PCM audio in a .mov container (large but visually robust for gradients).
    """
    ffmpeg = require_tool("ffmpeg")
    src_path = Path(src_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Include normalization parameters in the cache key so changes take effect.
    mode = (os.environ.get("RENDER_QUALITY_MODE") or "final").strip().lower()
    if mode == "preview":
        out_path = cache_dir / f"norm_{kind}_{target_w}x{target_h}_25fps_48k_{src_path.stem}.mp4"
    else:
        out_path = cache_dir / f"norm_{kind}_{target_w}x{target_h}_25fps_48k_{src_path.stem}.mov"
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path, 0

    # Force consistent fps and SAR so ffmpeg concat can join branding + match footage reliably.
    vf = f"scale={int(target_w)}:{int(target_h)}:flags=lanczos:force_original_aspect_ratio=decrease,pad={int(target_w)}:{int(target_h)}:(ow-iw)/2:(oh-ih)/2,fps=25,setsar=1"
    # Branding-only gradient fix.
    if enable_deband:
        vf += ",deband=1thr=0.02:2thr=0.02:3thr=0.02:4thr=0.02"
    if enable_dither:
        vf += ",noise=alls=2:allf=t"

    if mode == "preview":
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_path),
            "-vf",
            vf,
            "-c:v",
            "prores_ks",
            "-profile:v",
            "3",
            "-pix_fmt",
            "yuv422p10le",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    logger.info("Normalize branding asset: %s", " ".join(cmd))
    subprocess.check_call(cmd)
    return out_path, 1
