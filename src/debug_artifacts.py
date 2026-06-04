from __future__ import annotations

import json
import logging
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .utils.ffmpeg import require_tool

logger = logging.getLogger(__name__)


@dataclass
class DebugArtifacts:
    out_dir: Path
    transition_intervals: list[dict[str, Any]] = field(default_factory=list)
    removed_segments: list[dict[str, Any]] = field(default_factory=list)
    transition_usage: list[dict[str, Any]] = field(default_factory=list)
    scoring: list[dict[str, Any]] = field(default_factory=list)
    quality_report: dict[str, Any] = field(default_factory=dict)

    def write_all(self) -> None:
        d = self.out_dir
        d.mkdir(parents=True, exist_ok=True)
        (d / "transition_intervals.json").write_text(json.dumps(self.transition_intervals, indent=2), encoding="utf-8")
        (d / "removed_segments_report.json").write_text(json.dumps(self.removed_segments, indent=2), encoding="utf-8")
        (d / "transition_usage_report.json").write_text(json.dumps(self.transition_usage, indent=2), encoding="utf-8")
        (d / "scoring_report.json").write_text(json.dumps(self.scoring, indent=2), encoding="utf-8")
        (d / "quality_report.json").write_text(json.dumps(self.quality_report, indent=2), encoding="utf-8")


def ffprobe_info(path: str | Path) -> dict[str, Any]:
    ffprobe = require_tool("ffprobe")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(path),
    ]
    out = subprocess.check_output(cmd)
    data = json.loads(out.decode("utf-8"))
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    a = next((s for s in streams if s.get("codec_type") == "audio"), {})
    def fps_of(s: dict) -> float | None:
        r = s.get("r_frame_rate") or s.get("avg_frame_rate") or ""
        try:
            if isinstance(r, str) and "/" in r:
                num, den = r.split("/", 1)
                return float(num) / max(1.0, float(den))
        except Exception:
            return None
        return None
    return {
        "path": str(path),
        "format": {
            "duration": fmt.get("duration"),
            "bit_rate": fmt.get("bit_rate"),
            "size": fmt.get("size"),
        },
        "video": {
            "codec_name": v.get("codec_name"),
            "width": v.get("width"),
            "height": v.get("height"),
            "pix_fmt": v.get("pix_fmt"),
            "color_space": v.get("colorspace"),
            "color_transfer": v.get("color_transfer"),
            "color_primaries": v.get("color_primaries"),
            "r_frame_rate": v.get("r_frame_rate"),
            "avg_frame_rate": v.get("avg_frame_rate"),
            "fps": fps_of(v),
        },
        "audio": {
            "codec_name": a.get("codec_name"),
            "sample_rate": a.get("sample_rate"),
            "channels": a.get("channels"),
            "bit_rate": a.get("bit_rate"),
        },
    }


def _fmt_ts(t: float) -> str:
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def extract_frame_jpg(video_path: str | Path, *, t: float, out_path: str | Path, width: int = 480) -> None:
    ffmpeg = require_tool("ffmpeg")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Use fast seek + single frame.
    cmd = [
        ffmpeg,
        "-y",
        "-ss",
        f"{float(t):.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-update",
        "1",
        "-vf",
        f"scale={int(width)}:-2",
        "-f",
        "image2",
        str(out_path),
    ]
    subprocess.check_call(cmd)


def make_contact_sheet(
    *,
    video_path: str | Path,
    items: list[dict[str, Any]],
    out_path: str | Path,
    title: str,
    cols: int = 4,
    thumb_w: int = 480,
) -> None:
    """
    items: [{"t": float, "label": str}]
    Writes a JPG contact sheet with timestamp labels.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not items:
        img = Image.new("RGB", (thumb_w * 2, 200), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        draw.text((12, 12), f"{title}\n(no items)", fill=(240, 240, 240))
        img.save(out_path, quality=92)
        return

    tmp_dir = out_path.parent / (out_path.stem + "_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    frames: list[Path] = []
    for i, it in enumerate(items):
        t = float(it.get("t", 0.0))
        p = tmp_dir / f"{i:03d}.jpg"
        try:
            extract_frame_jpg(video_path, t=t, out_path=p, width=thumb_w)
            frames.append(p)
        except Exception as e:
            logger.warning("Frame extract failed t=%.2f: %s", t, e)

    if not frames:
        img = Image.new("RGB", (thumb_w * 2, 200), (20, 20, 20))
        ImageDraw.Draw(img).text((12, 12), f"{title}\n(frame extract failed)", fill=(240, 240, 240))
        img.save(out_path, quality=92)
        return

    thumbs = [Image.open(p).convert("RGB") for p in frames]
    th = max(im.height for im in thumbs)
    n = len(thumbs)
    cols = max(1, int(cols))
    rows = int(math.ceil(n / cols))
    header_h = 52
    pad = 10
    w = cols * thumb_w + (cols + 1) * pad
    h = header_h + rows * th + (rows + 1) * pad
    sheet = Image.new("RGB", (w, h), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    draw.text((pad, 10), title, fill=(245, 245, 245), font=font)

    for idx, im in enumerate(thumbs):
        r = idx // cols
        c = idx % cols
        x = pad + c * (thumb_w + pad)
        y = header_h + pad + r * (th + pad)
        sheet.paste(im, (x, y))
        it = items[idx]
        label = str(it.get("label", "") or "")
        ts = _fmt_ts(float(it.get("t", 0.0)))
        txt = f"{idx+1:02d} {ts} {label}".strip()
        draw.rectangle((x, y, x + thumb_w, y + 22), fill=(0, 0, 0))
        draw.text((x + 6, y + 4), txt[:80], fill=(240, 240, 240), font=font)

    sheet.save(out_path, quality=92)
