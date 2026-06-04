from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cv2  # type: ignore
import numpy as np
import pytesseract  # type: ignore
import json

from .models import OCRSample

logger = logging.getLogger(__name__)

_CLOCK_RE = re.compile(r"(?P<m>\d{1,3})\s*[:.]\s*(?P<s>\d{2})")
_SCORE_RE = re.compile(r"(?P<h>\d{1,2})\s*[-–]\s*(?P<a>\d{1,2})")


@dataclass(frozen=True)
class OCRConfigRuntime:
    roi: tuple[int, int, int, int]  # x,y,w,h
    psm: int = 7
    upscale: float = 2.0
    whitelist: str | None = None
    tesseract_cmd: str | None = None


def _prep_img(img_bgr: np.ndarray, *, upscale: float) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if upscale and upscale != 1.0:
        gray = cv2.resize(gray, dsize=None, fx=float(upscale), fy=float(upscale), interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return th


def _prep_steps(img_bgr: np.ndarray, *, upscale: float) -> dict[str, np.ndarray]:
    """
    Return intermediate preprocessing steps for OCR debugging.
    Keys:
      - raw_bgr: original crop
      - gray: grayscale (possibly upscaled)
      - thresh: Otsu thresholded
      - morph: morphology-opened (used for OCR)
      - sharpen: sharpened grayscale (for comparison)
      - sharpen_thresh: thresholded sharpen
    """
    raw = img_bgr
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
    if upscale and upscale != 1.0:
        gray = cv2.resize(gray, dsize=None, fx=float(upscale), fy=float(upscale), interpolation=cv2.INTER_CUBIC)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    morph = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Unsharp mask-ish sharpening.
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(gray, -1, kernel)
    sharp_blur = cv2.GaussianBlur(sharp, (3, 3), 0)
    _, sharp_th = cv2.threshold(sharp_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return {
        "raw_bgr": raw,
        "gray": gray,
        "thresh": th,
        "morph": morph,
        "sharpen": sharp,
        "sharpen_thresh": sharp_th,
    }


def _tesseract_text_and_conf(img: np.ndarray, *, psm: int, whitelist: str | None) -> tuple[str, float | None, dict]:
    """
    Run Tesseract on a prepared (single-channel) image and return (text, avg_conf_0_1, debug_dict).
    """
    config = f"--psm {int(psm)}"
    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"

    text = pytesseract.image_to_string(img, config=config)
    text = " ".join(text.split())

    conf: float | None = None
    token_confs: list[float] = []
    token_texts: list[str] = []
    try:
        data = pytesseract.image_to_data(img, config=config, output_type=pytesseract.Output.DICT)
        for txt, c in zip(data.get("text", []), data.get("conf", []), strict=False):
            if not txt or not str(txt).strip():
                continue
            token_texts.append(str(txt))
            try:
                cf = float(c)
            except Exception:
                continue
            if cf < 0:
                continue
            token_confs.append(cf)
        if token_confs:
            conf = float(sum(token_confs) / len(token_confs) / 100.0)
    except Exception:
        conf = None
    return text, conf, {"tokens": token_texts, "token_confs": token_confs}


def _parse_clock(text: str) -> tuple[int | None, int | None]:
    m = _CLOCK_RE.search(text)
    if not m:
        return None, None
    return int(m.group("m")), int(m.group("s"))


def _parse_score(text: str) -> tuple[int | None, int | None]:
    m = _SCORE_RE.search(text)
    if not m:
        return None, None
    return int(m.group("h")), int(m.group("a"))


def extract_ocr_samples(
    video_path: str | Path,
    times_sec: list[float],
    cfg: OCRConfigRuntime,
) -> list[OCRSample]:
    video_path = Path(video_path)
    if cfg.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_cmd

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for OCR: {video_path}")

    x, y, w, h = cfg.roi
    samples: list[OCRSample] = []
    try:
        for t in times_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                samples.append(OCRSample(t=t, raw_text=""))
                continue
            crop = frame[y : y + h, x : x + w]
            prep = _prep_img(crop, upscale=float(cfg.upscale))
            text, conf, _ = _tesseract_text_and_conf(prep, psm=int(cfg.psm), whitelist=cfg.whitelist)
            mm, ss = _parse_clock(text)
            hs, as_ = _parse_score(text)
            samples.append(
                OCRSample(
                    t=t,
                    raw_text=text,
                    match_minute=mm,
                    match_second=ss,
                    home_score=hs,
                    away_score=as_,
                    confidence=conf,
                )
            )
    finally:
        cap.release()

    logger.info("OCR samples=%d (roi=%s, psm=%d).", len(samples), cfg.roi, cfg.psm)
    return samples


def export_ocr_debug_gallery(
    video_path: str | Path,
    *,
    times_sec: list[float],
    cfg: OCRConfigRuntime,
    out_dir: str | Path,
) -> dict:
    """
    Export OCR ROI crops and preprocessing stages for debugging.
    Writes:
      out_dir/index.html
      out_dir/meta.json
      out_dir/t_<secs>/{raw.png,gray.png,thresh.png,morph.png,sharpen.png,sharpen_thresh.png}
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_cmd

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for OCR debug: {video_path}")

    x, y, w, h = cfg.roi
    items: list[dict] = []
    try:
        for t in times_sec:
            t_int = int(round(float(t)))
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                items.append({"t": float(t), "error": "frame_read_failed"})
                continue
            crop = frame[y : y + h, x : x + w]
            steps = _prep_steps(crop, upscale=float(cfg.upscale))
            sub = out_dir / f"t_{t_int:06d}s"
            sub.mkdir(parents=True, exist_ok=True)

            # Save images
            cv2.imwrite(str(sub / "raw.png"), steps["raw_bgr"])
            cv2.imwrite(str(sub / "gray.png"), steps["gray"])
            cv2.imwrite(str(sub / "thresh.png"), steps["thresh"])
            cv2.imwrite(str(sub / "morph.png"), steps["morph"])
            cv2.imwrite(str(sub / "sharpen.png"), steps["sharpen"])
            cv2.imwrite(str(sub / "sharpen_thresh.png"), steps["sharpen_thresh"])

            text_morph, conf_morph, dbg_morph = _tesseract_text_and_conf(steps["morph"], psm=int(cfg.psm), whitelist=cfg.whitelist)
            mm, ss = _parse_clock(text_morph)
            hs, as_ = _parse_score(text_morph)
            items.append(
                {
                    "t": float(t),
                    "dir": str(sub.name),
                    "text": text_morph,
                    "confidence": conf_morph,
                    "clock": {"m": mm, "s": ss, "parsed": bool(mm is not None and ss is not None)},
                    "score": {"home": hs, "away": as_, "parsed": bool(hs is not None and as_ is not None)},
                    "tesseract": dbg_morph,
                }
            )
    finally:
        cap.release()

    # Build a tiny HTML gallery.
    rows: list[str] = []
    for it in items:
        if "error" in it:
            rows.append(f"<tr><td>{it.get('t')}</td><td colspan='8'>ERROR: {it.get('error')}</td></tr>")
            continue
        d = it["dir"]
        t = it["t"]
        rows.append(
            "<tr>"
            f"<td>{t:.1f}</td>"
            f"<td><a href='{d}/raw.png'>raw</a></td>"
            f"<td><a href='{d}/gray.png'>gray</a></td>"
            f"<td><a href='{d}/thresh.png'>thresh</a></td>"
            f"<td><a href='{d}/morph.png'>morph</a></td>"
            f"<td><a href='{d}/sharpen.png'>sharpen</a></td>"
            f"<td><a href='{d}/sharpen_thresh.png'>sharp_th</a></td>"
            f"<td>{it.get('confidence')}</td>"
            f"<td><pre style='margin:0;white-space:pre-wrap'>{it.get('text','')}</pre></td>"
            "</tr>"
        )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>OCR Debug Gallery</title>
<style>
body {{ font-family: -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 6px; vertical-align: top; }}
th {{ background: #f6f6f6; text-align: left; }}
</style>
</head><body>
<h1>OCR Debug Gallery</h1>
<p>ROI={cfg.roi}, psm={cfg.psm}, upscale={cfg.upscale}</p>
<table>
<thead><tr><th>t(s)</th><th colspan="6">Images</th><th>conf</th><th>OCR text</th></tr></thead>
<tbody>
{''.join(rows)}
</tbody>
</table>
</body></html>
"""
    (out_dir / "index.html").write_text(html_doc, encoding="utf-8")

    meta = {"video_path": str(video_path), "roi": list(cfg.roi), "psm": int(cfg.psm), "upscale": float(cfg.upscale), "items": items}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def save_roi_previews(
    video_path: str | Path,
    *,
    times_sec: list[float],
    cfg: OCRConfigRuntime,
    out_dir: str | Path,
    run_ocr: bool = True,
) -> list[dict]:
    """
    Save cropped ROI preview PNGs for debugging/tuning `ocr.roi`.
    Returns metadata including the saved path and optional OCR text.
    """
    video_path = Path(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_cmd

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for ROI preview: {video_path}")

    x, y, w, h = cfg.roi
    results: list[dict] = []
    try:
        for t in times_sec:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                results.append({"t": t, "path": None, "ocr_text": "", "note": "frame_read_failed"})
                continue
            crop = frame[y : y + h, x : x + w]
            path = out_dir / f"roi_{t:.0f}s.png"
            cv2.imwrite(str(path), crop)
            text = ""
            if run_ocr:
                prep = _prep_img(crop, upscale=float(cfg.upscale))
                text, _, _ = _tesseract_text_and_conf(prep, psm=int(cfg.psm), whitelist=cfg.whitelist)
            results.append({"t": t, "path": str(path), "ocr_text": text})
    finally:
        cap.release()

    return results


def _score_roi_text(text: str) -> tuple[int, int]:
    mm, ss = _parse_clock(text)
    hs, as_ = _parse_score(text)
    return (1 if mm is not None and ss is not None else 0, 1 if hs is not None and as_ is not None else 0)


def suggest_roi(
    video_path: str | Path,
    *,
    times_sec: list[float],
    candidates: list[tuple[int, int, int, int]],
    psm: int,
    upscale: float,
    whitelist: str | None,
    tesseract_cmd: str | None,
) -> dict:
    """
    Try multiple ROI candidates and return the best one by clock/score parse counts.
    """
    best = None
    best_score = (-1, -1, -1.0)
    for roi in candidates:
        cfg = OCRConfigRuntime(roi=roi, psm=psm, upscale=upscale, whitelist=whitelist, tesseract_cmd=tesseract_cmd)
        samples = extract_ocr_samples(video_path, times_sec, cfg)
        clock_hits = 0
        score_hits = 0
        confs: list[float] = []
        for s in samples:
            c, sc = _score_roi_text(s.raw_text)
            clock_hits += c
            score_hits += sc
            if s.confidence is not None:
                confs.append(float(s.confidence))
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        score_tuple = (clock_hits, score_hits, avg_conf)
        if score_tuple > best_score:
            best_score = score_tuple
            best = {"roi": roi, "clock_hits": clock_hits, "score_hits": score_hits, "avg_conf": avg_conf}
    return best or {"roi": candidates[0] if candidates else None, "clock_hits": 0, "score_hits": 0, "avg_conf": 0.0}
